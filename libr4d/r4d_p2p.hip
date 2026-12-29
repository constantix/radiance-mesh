// r4d_p2p.hip -- a pipeline stage's handoff: p2p_send on the sending stage's rank, p2p_recv on
// the next stage's rank of equal tensor-parallel rank (core/rad_core.h, comm_of).
//
// The two ends are a communicator of two (world_size 2; the sender is rank 0). The receiver owns
// two landing slots in its own VRAM (fine-grained, written by the sender over PCIe P2P), indexed by
// the launch's parity, so the sender may push handoff k + 1 while the receiver still reads k. A
// launch on either end runs one protocol over the same block partition (both compute it from the
// launch's bytes):
//
//   sender    block b waits for the receiver's acknowledgement of handoff seq - 2 (the last user of
//             the slot it is about to fill), pushes its share of x into the peer's slot, sums
//             r4d_archk_mix over every dword it pushed and stores that sum, salted with seq, into
//             the peer's check word for (slot, b), then releases its flag word b = seq.
//   receiver  block b waits for flag b to reach seq, then reads its share of the slot into y while
//             summing the same mix, and reads again until the sum agrees with the check word
//             (r4d_archk_wait): a push that lands after its flag (AMD PCIe P2P late landing,
//             r4d_ar_seq.h) or a stale check word from an older handoff both disagree, so y only
//             ever holds the landed bytes. The last block to finish acknowledges seq into the
//             sender's ack word.
//
// Each end counts its launches in a device word (one per instance), so a captured graph replays.
// Every block reads the count at its start; the last block to finish (a second word counts them)
// advances it, which is after every block of the launch has read it.
//
// A block a kBlockBytes of message, up to kLaunchCap blocks: one block at one decode row, several
// at verify heights (one block pushes ~8 GB/s, the link takes ~28), and the cap for prefill chunks.
// More blocks than the cap slowed a 16 MiB handoff threefold on 4x R9700 (the receivers' polls and
// the pushes share the receiving card's memory path).
#include "r4d_args.h"
#include "r4d.h"
#include "r4d_ar_seq.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <stdexcept>
#include <string>

namespace {

constexpr int  kMaxBlocks  = 64;              // flag words a side (the capacity)
constexpr int  kLaunchCap  = 16;              // blocks a launch uses at most
constexpr long kBlockBytes = 32L << 10;       // a block's least share past one block
constexpr int  kThreads    = 512;
// Receiver's flags: [0, nbw) flags, [nbw, 3 nbw) check words (two parity slots), then spare.
constexpr long kFlagWords  = 4L * kMaxBlocks;
// wall_clock64 ticks (100 MHz). A stage may legitimately wait for the other stage's whole pass
// (a long prefill chunk on the sender, or a whole serial pass of the receiver), so the wait for a
// peer is long; past it the pipeline is wedged and the kernel traps rather than hang the card.
constexpr unsigned long long kPeerDeadline = 12000000000ull;   // 120 s

struct P2pInst {
  int  rank = 0;             // 0 sender, 1 receiver
  long long group = 0;
  long slot_bytes = 0;       // a slot's capacity, 16-byte aligned
  // Receiver: its slots and flags; sender: its ack word block. Both: the launch counter pair.
  long my_slots = 0, my_flags = 0, my_ctr = 0;
  // The peer's: receiver's slots and flags (sender), sender's flags (receiver).
  long peer_slots = 0, peer_flags = 0;
};

struct P2pRv {
  std::mutex m;
  std::condition_variable cv;
  int arrived = 0;
  unsigned epoch = 0;
  long slots[2] = {}, flags[2] = {};
  int dev[2] = {};
};

std::mutex g_mu;
std::map<std::pair<long long, long>, std::unique_ptr<P2pRv>> g_rv;

P2pRv& rv_for(long long group, long slot_bytes) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto& p = g_rv[{ group, slot_bytes }];
  if (!p) p.reset(new P2pRv());
  return *p;
}

int rv_barrier(P2pRv& rv) {
  std::unique_lock<std::mutex> lk(rv.m);
  const unsigned e = rv.epoch;
  if (++rv.arrived == 2) {
    rv.arrived = 0;
    ++rv.epoch;
    rv.cv.notify_all();
    return RAD_OK;
  }
  if (!rv.cv.wait_for(lk, std::chrono::seconds(60), [&] { return rv.epoch != e; })) {
    --rv.arrived;
    return RAD_E_STATE;
  }
  return RAD_OK;
}

long pget(const RadParam* p, int n_p, const char* k, long dflt) {
  for (int i = 0; i < n_p; ++i) {
    if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
    if (p[i].kind == RAD_P_INT) return (long)p[i].ival;
    if (p[i].kind == RAD_P_RANGE) return (long)p[i].ihi;
  }
  return dflt;
}
const char* pgets(const RadParam* p, int n_p, const char* k) {
  for (int i = 0; i < n_p; ++i)
    if (p[i].key && std::strcmp(p[i].key, k) == 0 && p[i].kind == RAD_P_STR) return p[i].sval;
  return nullptr;
}
long dtype_bytes(const char* s) {
  if (!s) return 0;
  if (!std::strcmp(s, "i8") || !std::strcmp(s, "u8") || !std::strcmp(s, "e4m3") ||
      !std::strcmp(s, "fp8")) return 1;
  if (!std::strcmp(s, "bf16") || !std::strcmp(s, "fp16") || !std::strcmp(s, "f16")) return 2;
  if (!std::strcmp(s, "fp32") || !std::strcmp(s, "f32") || !std::strcmp(s, "i32")) return 4;
  return 0;
}

// The launch's block count and each block's share, in 16-byte words. Both ends call this.
__host__ __device__ inline int p2p_blocks(long w16) {
  const long per = kBlockBytes / 16;
  long nb = (w16 + per - 1) / per;
  if (nb < 1) nb = 1;
  if (nb > kLaunchCap) nb = kLaunchCap;
  return (int)nb;
}
__device__ inline void p2p_share(long w16, int nb, int b, long* w0, long* w1) {
  const long q = w16 / nb, r = w16 % nb;
  *w0 = b * q + (b < r ? b : r);
  *w1 = *w0 + q + (b < r ? 1 : 0);
}

__device__ inline unsigned int p2p_seq(unsigned int* ctr) {
  __shared__ unsigned int s_seq;
  if (threadIdx.x == 0) s_seq = __hip_atomic_load(&ctr[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
  r4d_lds_barrier();
  return s_seq;
}
// The last block of the launch to get here advances the count (and, on the receiver, acks).
__device__ inline bool p2p_last_block(unsigned int* ctr, unsigned int seq) {
  if (threadIdx.x != 0) return false;
  __threadfence();
  const unsigned int prev = __hip_atomic_fetch_add(&ctr[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  if (prev + 1u != gridDim.x) return false;
  __hip_atomic_store(&ctr[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&ctr[0], seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  return true;
}

__device__ inline void p2p_wait_at_least(const unsigned int* w, unsigned int want) {
  const unsigned long long t0 = wall_clock64();
  while (r4d_ar_seq_behind(__hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), want)) {
    if (wall_clock64() - t0 > kPeerDeadline) __builtin_trap();
    __builtin_amdgcn_s_sleep(1);
  }
}

__global__ __launch_bounds__(kThreads) void p2p_send_k(const uint4* __restrict__ x, long w16,
                                                       uint4* peer_slots, long slot_w16,
                                                       unsigned int* peer_flags,
                                                       const unsigned int* my_ack,
                                                       unsigned int* ctr) {
  const unsigned int seq = p2p_seq(ctr);
  const unsigned int slot = seq & 1u;
  const int b = blockIdx.x;
  /* The slot's last user was seq - 2: wait until the receiver has read it. */
  if (threadIdx.x == 0 && seq > 2u) p2p_wait_at_least(my_ack, seq - 2u);
  r4d_lds_barrier();
  long w0, w1;
  p2p_share(w16, gridDim.x, b, &w0, &w1);
  uint4* dst = peer_slots + (long)slot * slot_w16;
  unsigned int h = 0u;
  for (long i = w0 + threadIdx.x; i < w1; i += blockDim.x) {
    const uint4 v = x[i];
    dst[i] = v;
    h += r4d_archk_u4(v, (unsigned int)(i * 4));
  }
  r4d_archk_put(h, peer_flags, kMaxBlocks, slot, (unsigned int)b, seq);
  if (threadIdx.x == 0)
    __hip_atomic_store(&peer_flags[b], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  (void)p2p_last_block(ctr, seq);
}

__global__ __launch_bounds__(kThreads) void p2p_recv_k(uint4* __restrict__ y, long w16,
                                                       const uint4* my_slots, long slot_w16,
                                                       unsigned int* my_flags,
                                                       unsigned int* peer_ack,
                                                       unsigned int* ctr) {
  const unsigned int seq = p2p_seq(ctr);
  const unsigned int slot = seq & 1u;
  const int b = blockIdx.x;
  if (threadIdx.x == 0) p2p_wait_at_least(&my_flags[b], seq);
  r4d_lds_barrier();
  long w0, w1;
  p2p_share(w16, gridDim.x, b, &w0, &w1);
  const uint4* src = my_slots + (long)slot * slot_w16;
  /* Read into y while hashing: the try that agrees with the check word left y holding the landed
   * bytes, and the slot is read once in the common case. */
  r4d_archk_wait(my_flags, kMaxBlocks, slot, (unsigned int)b, seq, [&](unsigned int& hh) {
    for (long i = w0 + threadIdx.x; i < w1; i += blockDim.x) {
      const uint4 v = src[i];
      y[i] = v;
      hh += r4d_archk_u4(v, (unsigned int)(i * 4));
    }
  });
  if (p2p_last_block(ctr, seq))
    __hip_atomic_store(peer_ack, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

void free_inst(P2pInst* in) {
  if (!in) return;
  r4d_ar_ipc_free(in->my_slots);
  r4d_ar_ipc_free(in->my_flags);
  r4d_ar_ipc_free(in->my_ctr);
  delete in;
}

}  // namespace

extern "C" int r4d_rad_p2p_init(const RadParam* p, int n_p, int rank, int world, void** out) {
  if (out) *out = nullptr;
  if (world != 2 || rank < 0 || rank > 1) return RAD_E_INVAL;
  const long M = pget(p, n_p, "M", 0), n = pget(p, n_p, "n", 0);
  const long esz = dtype_bytes(pgets(p, n_p, "dtype"));
  if (M <= 0 || n <= 0 || esz <= 0) return RAD_E_INVAL;
  const long long group = pget(p, n_p, "tp_group", 0);
  P2pInst* in = new P2pInst();
  in->rank = rank;
  in->group = group;
  in->slot_bytes = (M * n * esz + 255) & ~255L;
  char handle[R4D_AR_HANDLE_BYTES];
  int hlen = 0, dev = 0;
  try {
    if (hipGetDevice(&dev) != hipSuccess) { delete in; return RAD_E_DEVICE; }
    /* Fine-grained: the peer writes them and this rank reads them past its L2. */
    if (rank == 1) in->my_slots = r4d_ar_ipc_alloc(2 * in->slot_bytes, 1, handle, &hlen);
    in->my_flags = r4d_ar_ipc_alloc(kFlagWords * 4, 1, handle, &hlen);
    in->my_ctr = r4d_ar_ipc_alloc(64, 0, handle, &hlen);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[r4d] p2p: allocation failed: %s\n", e.what());
    free_inst(in);
    return RAD_E_NOMEM;
  }
  P2pRv& rv = rv_for(group, in->slot_bytes);
  {
    std::lock_guard<std::mutex> lk(rv.m);
    rv.slots[rank] = in->my_slots;
    rv.flags[rank] = in->my_flags;
    rv.dev[rank] = dev;
  }
  int rc = rv_barrier(rv);
  if (rc == RAD_OK) {
    const int peer = 1 - rank;
    in->peer_slots = rv.slots[peer];
    in->peer_flags = rv.flags[peer];
    try {
      if (rv.dev[peer] != dev) r4d_ar_ipc_enable_peer((long)rv.dev[peer]);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[r4d] p2p: %s\n", e.what());
      rc = RAD_E_DEVICE;
    }
    /* Neither end launches before both have opened the other's memory. */
    if (rc == RAD_OK) rc = rv_barrier(rv);
  }
  if (rc != RAD_OK || !in->peer_flags || (rank == 0 && !in->peer_slots)) {
    free_inst(in);
    return rc != RAD_OK ? rc : RAD_E_STATE;
  }
  if (rank == 0)
    std::fprintf(stderr, "[r4d] p2p link: group=%lld slot_MiB=%.2f (two slots on the receiver)\n",
                 group, in->slot_bytes / 1048576.0);
  *out = in;
  return RAD_OK;
}

extern "C" void r4d_rad_p2p_fini(void* inst) { free_inst(static_cast<P2pInst*>(inst)); }

static int p2p_launch(const RadArgs* a, RadStream s, bool send) {
  if (!a || a->n_t < 1 || !a->instance) return RAD_E_INVAL;
  const P2pInst* in = static_cast<const P2pInst*>(a->instance);
  if ((in->rank == 0) != send) return RAD_E_STATE;
  const RadTensor* t = &a->t[0];
  long M = 0, n = 0;
  for (int i = 0; i < a->n_p; ++i) {
    if (!a->p[i].key) continue;
    if (!std::strcmp(a->p[i].key, "M")) M = (long)a->p[i].ival;
    if (!std::strcmp(a->p[i].key, "n")) n = (long)a->p[i].ival;
  }
  /* The rows this launch moves are the view's (brows(b, T)), not the param's: a ranged param
   * arrives collapsed to its bucket's bound, which would move the whole slot every decode step. */
  if (t->rank >= 1 && t->shape[0] > 0 && t->shape[0] < M) M = (long)t->shape[0];
  const long esz = rad_dtype_bytes(t->dtype, 1);
  if (M <= 0 || n <= 0 || esz <= 0) return RAD_E_SHAPE;
  const long bytes = M * n * esz;
  if (bytes > in->slot_bytes || (bytes & 15L) || ((uintptr_t)t->data & 15u)) return RAD_E_SHAPE;
  const long w16 = bytes / 16;
  const int nb = p2p_blocks(w16);
  hipStream_t st = (hipStream_t)s;
  if (send)
    hipLaunchKernelGGL(p2p_send_k, dim3(nb), dim3(kThreads), 0, st, (const uint4*)t->data, w16,
                       (uint4*)in->peer_slots, in->slot_bytes / 16, (unsigned int*)in->peer_flags,
                       (const unsigned int*)in->my_flags, (unsigned int*)in->my_ctr);
  else
    hipLaunchKernelGGL(p2p_recv_k, dim3(nb), dim3(kThreads), 0, st, (uint4*)t->data, w16,
                       (const uint4*)in->my_slots, in->slot_bytes / 16, (unsigned int*)in->my_flags,
                       (unsigned int*)in->peer_flags, (unsigned int*)in->my_ctr);
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_p2p_send(const RadArgs* a, RadStream s) { return p2p_launch(a, s, true); }
extern "C" int r4d_rad_p2p_recv(const RadArgs* a, RadStream s) { return p2p_launch(a, s, false); }

// host_wait: one thread waits for a host-written flag in device-visible host memory.
__global__ __launch_bounds__(32) void host_wait_k(int32_t* flag) {
  if (threadIdx.x == 0) {
    const unsigned long long t0 = wall_clock64();
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
      if (wall_clock64() - t0 > kPeerDeadline) __builtin_trap();
      __builtin_amdgcn_s_sleep(2);
    }
  }
}
extern "C" int r4d_rad_host_wait(const RadArgs* a, RadStream s) {
  if (!a || a->n_t < 1 || !a->t[0].data) return RAD_E_INVAL;
  hipLaunchKernelGGL(host_wait_k, dim3(1), dim3(32), 0, (hipStream_t)s,
                     const_cast<int32_t*>(static_cast<const int32_t*>(a->t[0].data)));
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
