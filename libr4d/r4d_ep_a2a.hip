// r4d_ep_a2a.hip -- P2P push All-to-All dispatch & combine for Expert Parallelism + TBO.
//
// Deduplicates token activations (q, scale) once per unique (token, destination rank) pair in
// dispatch, counting-sorts incoming slots into local CSR offsets [0..n_expert), and pre-reduces
// weighted expert outputs per unique token before pushing BF16 partials back over P2P in combine.
// Reuses libr4d's fine-grained IPC/host mailbox helpers, wrap-safe r4d_ar_seq_take, and
// r4d_ar_handshake<WS> (+ r4d_ar_link_landed when the engine holds the link).
#include "r4d_args.h"
#include "r4d.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_hc.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace {

constexpr int kMaxRanks  = R4D_AR_WIDE_MAX_PEERS + 1;  // 8
constexpr int kMaxBlocks = R4D_AR_WIDE_MAX_BLOCKS;     // 64
constexpr int kMetaHdr   = 32;
constexpr int kSlotHdrB  = 64;
constexpr int kMaxExpertPrep = 4096;

struct alignas(16) EpSlotMeta {
  int32_t u;
  int32_t slot;
  int32_t le;
  float   w;
};
static_assert(sizeof(EpSlotMeta) == 16, "EpSlotMeta must be 16B");

inline long align_up(long v, long a) { return ((v + a - 1) / a) * a; }

inline float f_from_i(int x) { float f; std::memcpy(&f, &x, 4); return f; }

// ---- Rendezvous & Instance Management ------------------------------------------------------------

struct EpKey {
  long tp_group;
  int  rank;
  int  ws;
  int  host;
  long slot_tok;
  long n_embd;
  long n_expert;
  long top_k;
  long group;
  long esz;
  long lane;
  bool operator<(const EpKey& o) const {
    return std::tie(tp_group, rank, ws, host, slot_tok, n_embd, n_expert, top_k, group, esz, lane) <
           std::tie(o.tp_group, o.rank, o.ws, o.host, o.slot_tok, o.n_embd, o.n_expert, o.top_k, o.group, o.esz, o.lane);
  }
};

struct EpRvKey {
  long tp_group;
  long lane;
  long slot_tok;
  long slot_bytes;
  int  host;
  bool operator<(const EpRvKey& o) const {
    return std::tie(tp_group, lane, slot_tok, slot_bytes, host) <
           std::tie(o.tp_group, o.lane, o.slot_tok, o.slot_bytes, o.host);
  }
};

struct EpRv {
  std::mutex              m;
  std::condition_variable cv;
  int arrived = 0;
  unsigned gen = 0;
  int read_done = 0;
  unsigned read_gen = 0;
  int dev[kMaxRanks] = {};
  long scratch[kMaxRanks] = {};
  long flags[kMaxRanks] = {};
};

static std::mutex g_ep_rv_mu;
static std::map<EpRvKey, std::unique_ptr<EpRv>> g_ep_rv;

static EpRv& ep_rv_for(const EpRvKey& k) {
  std::lock_guard<std::mutex> lk(g_ep_rv_mu);
  auto& p = g_ep_rv[k];
  if (!p) p = std::make_unique<EpRv>();
  return *p;
}

struct EpA2aInst {
  EpKey key{};
  int   rank = 0;
  int   ws = 1;
  int   host = 0;
  long  slot_tok = 0;
  long  n_embd = 0;
  long  n_expert = 0;
  long  top_k = 0;
  long  group = 0;
  long  esz = 1;
  long  lane = 0;
  long  disp_tok_stride_b = 0;
  long  disp_meta_off_b = 0;
  long  comb_row_stride_b = 0;
  long  slot_bytes = 0;
  long  slot_stride16 = 0;

  long  my_scratch = 0;
  long  my_flags = 0;
  long  my_seq = 0;
  long  peer_scratch[kMaxRanks - 1] = {};
  long  peer_flags[kMaxRanks - 1] = {};

  // Local workspace owned by this rank/lane (no inter-rank sharing needed).
  int32_t*    d_send_tok_id = nullptr;   // [kMaxRanks * slot_tok]
  EpSlotMeta* d_send_meta   = nullptr;   // [kMaxRanks * slot_tok * top_k]
  int32_t*    d_send_counts = nullptr;   // [16]: [0..7] n_u, [8..15] n_slots
  uint32_t*   d_tok_mask    = nullptr;   // [slot_tok]
};

struct EpCacheEntry {
  EpKey      key;
  EpA2aInst* in = nullptr;
  int        refs = 0;
};
static std::mutex g_ep_cache_mu;
static std::vector<EpCacheEntry> g_ep_cache;

static void free_inst(EpA2aInst* in) {
  if (!in) return;
  if (in->host) {
    if (in->my_scratch) r4d_ar_host_free(in->my_scratch);
    if (in->my_flags)   r4d_ar_host_free(in->my_flags);
  } else {
    if (in->my_scratch) r4d_ar_ipc_free(in->my_scratch);
    if (in->my_flags)   r4d_ar_ipc_free(in->my_flags);
  }
  if (in->my_seq) r4d_ar_ipc_free(in->my_seq);
  if (in->d_send_tok_id) (void)hipFree(in->d_send_tok_id);
  if (in->d_send_meta)   (void)hipFree(in->d_send_meta);
  if (in->d_send_counts) (void)hipFree(in->d_send_counts);
  if (in->d_tok_mask)    (void)hipFree(in->d_tok_mask);
  delete in;
}

static long pgeti_or(const RadParam* p, int n_p, const char* key, long dflt) {
  for (int i = 0; i < n_p; ++i) {
    if (p[i].key && std::strcmp(p[i].key, key) == 0 && p[i].kind == RAD_P_INT)
      return p[i].kind == RAD_P_RANGE ? (long)p[i].ihi : (long)p[i].ival;
  }
  return dflt;
}

static const char* pgets_or(const RadParam* p, int n_p, const char* key, const char* dflt) {
  for (int i = 0; i < n_p; ++i) {
    if (p[i].key && std::strcmp(p[i].key, key) == 0 && p[i].kind == RAD_P_STR && p[i].sval)
      return p[i].sval;
  }
  return dflt;
}

static long dtype_bytes(const char* s) {
  if (!s) return 0;
  if (!std::strcmp(s, "i8") || !std::strcmp(s, "e4m3") || !std::strcmp(s, "fp8") ||
      !std::strcmp(s, "e5m2")) return 1;
  if (!std::strcmp(s, "bf16") || !std::strcmp(s, "fp16") || !std::strcmp(s, "f16")) return 2;
  if (!std::strcmp(s, "fp32") || !std::strcmp(s, "f32")) return 4;
  return 0;
}

// ---- GPU Kernels ---------------------------------------------------------------------------------

__device__ __forceinline__ int2 ep_load_hdr(const void* slot_base) {
  return *reinterpret_cast<const int2*>(slot_base);
}
__device__ __forceinline__ void ep_store_hdr(void* slot_base, int n_u, int n_slots) {
  *reinterpret_cast<int2*>(slot_base) = make_int2(n_u, n_slots);
}

// One block prepares send deduplication bitmasks, peer unique token lists, and packed slot metas.
__global__ void ep_a2a_disp_prep_kernel(
    const int32_t* __restrict__ ids,
    const void* __restrict__ ew, int ew_is_f32,
    int local_M, int ws, int n_expert, int top_k, long cap_tok,
    int32_t* __restrict__ send_tok_id,
    EpSlotMeta* __restrict__ send_meta,
    int32_t* __restrict__ send_counts,
    uint32_t* __restrict__ tok_mask,
    int32_t* __restrict__ meta) {
  const int tid = threadIdx.x;
  const int nt  = blockDim.x;
  const int lane = tid & (warpSize - 1);
  const int wid  = tid / warpSize;

  if (local_M <= 0) {
    if (tid < ws) {
      send_counts[tid] = 0;
      send_counts[8 + tid] = 0;
      meta[16 + tid] = 0;
    }
    return;
  }

  for (int t = tid; t < local_M; t += nt) {
    uint32_t mask = 0u;
    const int32_t* row_ids = ids + (long)t * top_k;
    for (int j = 0; j < top_k; ++j) {
      const int32_t gid = row_ids[j];
      if (gid >= 0 && gid < ws * n_expert) {
        const int p = gid / n_expert;
        mask |= (1u << p);
      }
    }
    tok_mask[t] = mask;
  }
  __syncthreads();

  // One warp per destination rank p in [0, ws). Supports both wave32 and wave64 since blockDim=512
  // yields >= 8 warps on both architectures.
  if (wid < ws) {
    const int p = wid;
    const int e_lo = p * n_expert;
    const int e_hi = e_lo + n_expert;
    int base_u = 0;
    int base_sl = 0;
    int32_t* const my_toks = send_tok_id + (long)p * cap_tok;
    EpSlotMeta* const my_metas = send_meta + (long)p * cap_tok * top_k;
    int32_t* const tok_u_out = meta + kMetaHdr;

    const unsigned long long lane_lt_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
    for (int t0 = 0; t0 < local_M; t0 += warpSize) {
      const int t = t0 + lane;
      const bool hit = (t < local_M) && (((tok_mask[t] >> p) & 1u) != 0u);
      const unsigned long long bm = (unsigned long long)__ballot(hit);
      const int u_off = __popcll(bm & lane_lt_mask);
      const int u = hit ? (base_u + u_off) : -1;
      if (t < local_M) tok_u_out[(long)t * ws + p] = u;
      if (hit) my_toks[u] = t;

      // Count how many slots token `t` routes to rank `p`, then wave-scan for contiguous meta write.
      int cnt = 0;
      if (hit) {
        const int32_t* row_ids = ids + (long)t * top_k;
        for (int j = 0; j < top_k; ++j) {
          const int32_t gid = row_ids[j];
          if (gid >= e_lo && gid < e_hi) ++cnt;
        }
      }
      int scan = cnt;
#pragma unroll
      for (int d = 1; d < 64; d <<= 1) {
        if (d < warpSize) {
          const int up = __shfl_up(scan, d);
          if (lane >= d) scan += up;
        }
      }
      const int sl_base = base_sl + (scan - cnt);
      if (hit) {
        int cur = sl_base;
        const int32_t* row_ids = ids + (long)t * top_k;
        for (int j = 0; j < top_k; ++j) {
          const int32_t gid = row_ids[j];
          if (gid >= e_lo && gid < e_hi) {
            float w = 0.0f;
            if (ew_is_f32) {
              w = reinterpret_cast<const float*>(ew)[(long)t * top_k + j];
            } else {
              w = (float)reinterpret_cast<const __hip_bfloat16*>(ew)[(long)t * top_k + j];
            }
            my_metas[cur++] = EpSlotMeta{ u, j, gid - e_lo, w };
          }
        }
      }

      base_u += __popcll(bm);
      const int wave_sl = __shfl(scan, warpSize - 1);
      base_sl += wave_sl;
    }

    if (lane == 0) {
      send_counts[p] = base_u;
      send_counts[8 + p] = base_sl;
      meta[16 + p] = base_u;
    }
  }
}

template <int WS>
__global__ void ep_a2a_disp_push_recv_kernel(
    const char* __restrict__ src_x,
    const float* __restrict__ src_scale,
    int has_scale, int local_M, long Mw, int top_k,
    long n_embd, long n_grp, long esz,
    long tok_stride_b, long meta_off_b, long slot_stride_b,
    const int32_t* __restrict__ send_tok_id,
    const EpSlotMeta* __restrict__ send_meta,
    const int32_t* __restrict__ send_counts,
    long cap_tok,
    R4DArWidePeers<char, WS - 1> peers,
    char* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr,
    char* __restrict__ recv_x,
    float* __restrict__ recv_scale,
    int32_t* __restrict__ meta) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  if (b == 0 && tid == 0) {
    meta[26] = local_M;
    meta[27] = (int32_t)Mw;
    meta[28] = WS;
    meta[29] = top_k;
    meta[30] = parity;
  }

  const int x_n16 = (int)((n_embd * esz) >> 4);
  const int s_f4  = (int)(n_grp >> 2);
  const long x_bytes_aligned = (n_embd * esz + 15L) & ~15L;

  // Push phase to every destination `p` (peer or self).
  for (int p = 0; p < WS; ++p) {
    char* dst_slot = nullptr;
    if (p == rank) {
      dst_slot = my_scratch + ((size_t)parity * WS + (size_t)rank) * (size_t)slot_stride_b;
    } else {
      const int pi = (p < rank) ? p : (p - 1);
      dst_slot = peers.scratch[pi] + ((size_t)parity * WS + (size_t)rank) * (size_t)slot_stride_b;
    }
    const int n_u  = send_counts[p];
    const int n_sl = send_counts[8 + p];
    if (b == 0 && tid == 0) ep_store_hdr(dst_slot, n_u, n_sl);

    if (n_u > 0 && src_x) {
      const int32_t* tok_ids = send_tok_id + (long)p * cap_tok;
      char* dst_tok_base = dst_slot + kSlotHdrB;
      const long total_x16 = (long)n_u * x_n16;
      for (long idx = (long)b * nt + tid; idx < total_x16; idx += (long)nb * nt) {
        const long u = idx / x_n16;
        const int  k = (int)(idx - u * x_n16);
        const int  t = tok_ids[u];
        const int4 v = reinterpret_cast<const int4*>(src_x + (long)t * n_embd * esz)[k];
        reinterpret_cast<int4*>(dst_tok_base + u * tok_stride_b)[k] = v;
      }
      if (has_scale && src_scale) {
        const long total_sf4 = (long)n_u * s_f4;
        for (long idx = (long)b * nt + tid; idx < total_sf4; idx += (long)nb * nt) {
          const long u = idx / s_f4;
          const int  k = (int)(idx - u * s_f4);
          const int  t = tok_ids[u];
          const float4 v = reinterpret_cast<const float4*>(src_scale + (long)t * n_grp)[k];
          reinterpret_cast<float4*>(dst_tok_base + u * tok_stride_b + x_bytes_aligned)[k] = v;
        }
      }
    }
    if (n_sl > 0) {
      const EpSlotMeta* sm = send_meta + (long)p * cap_tok * top_k;
      EpSlotMeta* dst_sm = reinterpret_cast<EpSlotMeta*>(dst_slot + meta_off_b);
      for (int idx = b * nt + tid; idx < n_sl; idx += nb * nt) {
        dst_sm[idx] = sm[idx];
      }
    }
  }

  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // Unpack incoming unique tokens into dense recv_x / recv_scale ordered by sender rank r.
  int base_u = 0;
  for (int r = 0; r < WS; ++r) {
    const char* src_slot = my_scratch + ((size_t)parity * WS + (size_t)r) * (size_t)slot_stride_b;
    const int2 hdr = ep_load_hdr(src_slot);
    const int n_u = hdr.x;
    if (n_u > 0) {
      const char* src_tok_base = src_slot + kSlotHdrB;
      const long total_x16 = (long)n_u * x_n16;
      for (long idx = (long)b * nt + tid; idx < total_x16; idx += (long)nb * nt) {
        const long u = idx / x_n16;
        const int  k = (int)(idx - u * x_n16);
        const int4 v = reinterpret_cast<const int4*>(src_tok_base + u * tok_stride_b)[k];
        reinterpret_cast<int4*>(recv_x + ((long)base_u + u) * n_embd * esz)[k] = v;
      }
      if (has_scale && recv_scale) {
        const long total_sf4 = (long)n_u * s_f4;
        for (long idx = (long)b * nt + tid; idx < total_sf4; idx += (long)nb * nt) {
          const long u = idx / s_f4;
          const int  k = (int)(idx - u * s_f4);
          const float4 v = reinterpret_cast<const float4*>(src_tok_base + u * tok_stride_b + x_bytes_aligned)[k];
          reinterpret_cast<float4*>(recv_scale + ((long)base_u + u) * n_grp)[k] = v;
        }
      }
    }
    base_u += n_u;
  }
}

// Single-block counting sort & CSR / u_slots builder after push_recv_kernel.
__global__ void ep_a2a_disp_sort_kernel(
    const char* __restrict__ my_scratch,
    long meta_off_b, long slot_stride_b,
    int ws, int n_expert, int top_k, long Mw,
    int32_t* __restrict__ sorted,
    int32_t* __restrict__ eoff,
    int32_t* __restrict__ ecnt,
    void* __restrict__ recv_ew, int recv_ew_is_f32,
    int32_t* __restrict__ meta) {
  const int tid = threadIdx.x;
  const int nt  = blockDim.x;
  const int parity = meta[30];

  __shared__ int s_recv_u[kMaxRanks];
  __shared__ int s_recv_base[kMaxRanks];
  __shared__ int s_recv_sl[kMaxRanks];
  __shared__ int s_cur[kMaxExpertPrep];

  if (tid == 0) {
    int bu = 0, bsl = 0;
    for (int r = 0; r < ws; ++r) {
      const char* src_slot = my_scratch + ((size_t)parity * ws + (size_t)r) * (size_t)slot_stride_b;
      const int2 hdr = ep_load_hdr(src_slot);
      s_recv_u[r] = hdr.x;
      s_recv_base[r] = bu;
      s_recv_sl[r] = hdr.y;
      meta[r] = hdr.x;
      meta[8 + r] = bu;
      bu += hdr.x;
      bsl += hdr.y;
    }
    meta[24] = bu;
    meta[25] = bsl;
  }
  for (int e = tid; e < n_expert; e += nt) {
    ecnt[e] = 0;
    if (e < kMaxExpertPrep) s_cur[e] = 0;
  }
  __syncthreads();

  const int total_u  = meta[24];
  const int total_sl = meta[25];

  // Clear u_slots to -1.
  int32_t* const u_slots = meta + kMetaHdr + Mw * ws;
  for (long idx = tid; idx < (long)total_u * top_k; idx += nt) u_slots[idx] = -1;

  // Count slots per expert.
  for (int r = 0; r < ws; ++r) {
    const int n_sl = s_recv_sl[r];
    if (n_sl <= 0) continue;
    const char* src_slot = my_scratch + ((size_t)parity * ws + (size_t)r) * (size_t)slot_stride_b;
    const EpSlotMeta* sm = reinterpret_cast<const EpSlotMeta*>(src_slot + meta_off_b);
    for (int idx = tid; idx < n_sl; idx += nt) {
      const int le = sm[idx].le;
      if (le >= 0 && le < n_expert) atomicAdd(&ecnt[le], 1);
    }
  }
  __syncthreads();

  // Compute prefix sum eoff[0..n_expert]. Thread 0 scans (n_expert <= ~512 is tiny, < 1 us).
  if (tid == 0) {
    int acc = 0;
    eoff[0] = 0;
    for (int e = 0; e < n_expert; ++e) {
      if (e < kMaxExpertPrep) s_cur[e] = acc;
      acc += ecnt[e];
      eoff[e + 1] = acc;
    }
  }
  __syncthreads();

  // Scatter into sorted, recv_ew, u_slots. If n_expert > kMaxExpertPrep fallback to eoff-scratch;
  // for all current MoEs n_expert <= 512.
  for (int r = 0; r < ws; ++r) {
    const int n_sl = s_recv_sl[r];
    if (n_sl <= 0) continue;
    const int bu = s_recv_base[r];
    const char* src_slot = my_scratch + ((size_t)parity * ws + (size_t)r) * (size_t)slot_stride_b;
    const EpSlotMeta* sm = reinterpret_cast<const EpSlotMeta*>(src_slot + meta_off_b);
    for (int idx = tid; idx < n_sl; idx += nt) {
      const EpSlotMeta m = sm[idx];
      if (m.le < 0 || m.le >= n_expert || m.le >= kMaxExpertPrep) continue;
      const int pos = atomicAdd(&s_cur[m.le], 1);
      const int g_u = bu + m.u;
      sorted[pos] = g_u * top_k + m.slot;
      if (recv_ew_is_f32) {
        reinterpret_cast<float*>(recv_ew)[pos] = m.w;
      } else {
        reinterpret_cast<__hip_bfloat16*>(recv_ew)[pos] = (__hip_bfloat16)m.w;
      }
      u_slots[(long)g_u * top_k + m.slot] = pos;
    }
  }

  for (long idx = (long)total_sl + tid; idx < Mw * top_k; idx += nt) {
    sorted[idx] = -1;
  }
}

template <typename T, int LANES, int WS>
__global__ void ep_a2a_comb_kernel(
    const int4* __restrict__ edn,
    const void* __restrict__ recv_ew, int recv_ew_is_f32,
    const int32_t* __restrict__ meta,
    const int4* __restrict__ shared,
    const void* __restrict__ sgate,
    int has_shared, int has_sgate, int sgate_is_f32, int sgate_sig,
    long Mw, long n_embd, int top_k,
    long slot_stride_b,
    R4DArWidePeers<char, WS - 1> peers,
    char* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs,
    int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr,
    int4* __restrict__ y) {
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  const int total_u = meta[24];
  const int local_M = meta[26];
  const int32_t* const tok_u_out = meta + kMetaHdr;
  const int32_t* const u_slots   = tok_u_out + Mw * WS;
  const int ne16 = (int)((n_embd * (long)sizeof(T)) >> 4);
  const long row_stride16 = (n_embd * (long)sizeof(T)) >> 4;

  // Phase 1: pre-reduce weighted expert outputs per unique received token `gu`, push directly over
  // P2P to the sender rank's combine mailbox slot `(parity, my_rank)`.
  for (int gu = b; gu < total_u; gu += nb) {
    int sender_r = 0;
    for (int r = 0; r < WS; ++r) {
      const int rb = meta[8 + r];
      const int rn = meta[r];
      if (gu >= rb && gu < rb + rn) { sender_r = r; break; }
    }
    const int u = gu - meta[8 + sender_r];
    char* dst_slot = nullptr;
    if (sender_r == rank) {
      dst_slot = my_scratch + ((size_t)parity * WS + (size_t)rank) * (size_t)slot_stride_b;
    } else {
      const int pi = (sender_r < rank) ? sender_r : (sender_r - 1);
      dst_slot = peers.scratch[pi] + ((size_t)parity * WS + (size_t)rank) * (size_t)slot_stride_b;
    }
    int4* dst_row = reinterpret_cast<int4*>(dst_slot) + (long)u * row_stride16;

    const int32_t* us = u_slots + (long)gu * top_k;
    for (int k = tid; k < ne16; k += nt) {
      float acc[LANES];
#pragma unroll
      for (int e = 0; e < LANES; ++e) acc[e] = 0.0f;
      for (int j = 0; j < top_k; ++j) {
        const int m = us[j];
        if (m < 0) continue;
        const float w = recv_ew_is_f32
            ? reinterpret_cast<const float*>(recv_ew)[m]
            : (float)reinterpret_cast<const __hip_bfloat16*>(recv_ew)[m];
        const int4 v = edn[(long)m * ne16 + k];
        const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
        for (int e = 0; e < LANES; ++e) acc[e] += w * r4d_ar_to_f(pv[e]);
      }
      int4 o;
      T* po = reinterpret_cast<T*>(&o);
#pragma unroll
      for (int e = 0; e < LANES; ++e) r4d_ar_from_f(acc[e], po[e]);
      dst_row[k] = o;
    }
  }

  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // Phase 2: sum pre-reduced partials in ascending peer rank order, fold shared arm, store to y.
  if (local_M > 0 && y) {
    for (int t = b; t < local_M; t += nb) {
      float sh_gate = 1.0f;
      if (has_shared && has_sgate && sgate) {
        const float v0 = sgate_is_f32
            ? reinterpret_cast<const float*>(sgate)[t]
            : r4d_ar_to_f(reinterpret_cast<const T*>(sgate)[t]);
        sh_gate = sgate_sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
      const int4* sh_row = (has_shared && shared) ? (shared + (long)t * ne16) : nullptr;
      int4* y_row = y + (long)t * ne16;
      const int32_t* tu = tok_u_out + (long)t * WS;

      for (int k = tid; k < ne16; k += nt) {
        float acc[LANES];
#pragma unroll
        for (int e = 0; e < LANES; ++e) acc[e] = 0.0f;
#pragma unroll
        for (int p = 0; p < WS; ++p) {
          const int u = tu[p];
          if (u < 0) continue;
          const char* p_slot = my_scratch + ((size_t)parity * WS + (size_t)p) * (size_t)slot_stride_b;
          const int4* p_row = reinterpret_cast<const int4*>(p_slot) + (long)u * row_stride16;
          const int4 v = p_row[k];
          const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
          for (int e = 0; e < LANES; ++e) acc[e] += r4d_ar_to_f(pv[e]);
        }
        int4 o;
        T* po = reinterpret_cast<T*>(&o);
        if (sh_row) {
          const int4 sv = sh_row[k];
          const T* psv = reinterpret_cast<const T*>(&sv);
          if constexpr (sizeof(T) == 2) {
            T routed_t, sh_t;
#pragma unroll
            for (int e = 0; e < LANES; ++e) {
              r4d_ar_from_f(acc[e], routed_t);
              r4d_ar_from_f(r4d_ar_to_f(psv[e]) * sh_gate, sh_t);
              r4d_ar_from_f(r4d_ar_to_f(routed_t) + r4d_ar_to_f(sh_t), po[e]);
            }
          } else {
#pragma unroll
            for (int e = 0; e < LANES; ++e) r4d_ar_from_f(acc[e] + r4d_ar_to_f(psv[e]) * sh_gate, po[e]);
          }
        } else {
#pragma unroll
          for (int e = 0; e < LANES; ++e) r4d_ar_from_f(acc[e], po[e]);
        }
        y_row[k] = o;
      }
    }
  }
}

template <int WS>
static void fill_peers(const EpA2aInst* in, R4DArWidePeers<char, WS - 1>* out) {
  constexpr int NP = WS - 1;
  for (int i = 0; i < NP; ++i) {
    out->scratch[i] = reinterpret_cast<char*>(in->peer_scratch[i]);
    out->flags[i]   = reinterpret_cast<unsigned int*>(in->peer_flags[i]);
    out->rank[i]    = (i < in->rank) ? i : (i + 1);
  }
}

static int ep_init_impl(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
  if (!out) return RAD_E_INVAL;
  *out = nullptr;
  const int ws = (int)pgeti_or(p, n_p, "world_size", world);
  if (ws != world || (ws != 2 && ws != 3 && ws != 4 && ws != 8)) return RAD_E_SHAPE;
  if (rank < 0 || rank >= ws) return RAD_E_INVAL;

  const long Mw       = pgeti_or(p, n_p, "M", 0);
  const long slot_tok = pgeti_or(p, n_p, "slot_tok", Mw);
  const long ne       = pgeti_or(p, n_p, "n_embd", 0);
  const long nexp     = pgeti_or(p, n_p, "n_expert", 0);
  const long K        = pgeti_or(p, n_p, "top_k", 0);
  const long grp      = pgeti_or(p, n_p, "group", 0);
  const long lane     = pgeti_or(p, n_p, "lane", 0);
  const long tp_group = pgeti_or(p, n_p, "tp_group", 0);
  const long esz      = dtype_bytes(pgets_or(p, n_p, "dtype", "i8"));
  if (slot_tok <= 0 || ne <= 0 || K <= 0 || esz <= 0) return RAD_E_SHAPE;

  const EpKey key{ tp_group, rank, ws, host, slot_tok, ne, nexp, K, grp, esz, lane };
  {
    std::lock_guard<std::mutex> lk(g_ep_cache_mu);
    for (EpCacheEntry& c : g_ep_cache) {
      if (!(c.key < key) && !(key < c.key)) {
        ++c.refs;
        *out = c.in;
        return RAD_OK;
      }
    }
  }

  auto* in = new EpA2aInst();
  in->key = key;
  in->rank = rank;
  in->ws = ws;
  in->host = host;
  in->slot_tok = slot_tok;
  in->n_embd = ne;
  in->n_expert = nexp;
  in->top_k = K;
  in->group = grp;
  in->esz = esz;
  in->lane = lane;

  const long ngrp = grp > 0 ? (ne / grp) : 0;
  in->disp_tok_stride_b = align_up(ne * esz, 16) + align_up(ngrp * 4, 16);
  in->comb_row_stride_b = align_up(ne * esz, 16);
  if (nexp > 0) {
    in->disp_meta_off_b = kSlotHdrB + align_up(slot_tok * in->disp_tok_stride_b, 64);
    in->slot_bytes = align_up(in->disp_meta_off_b + slot_tok * K * (long)sizeof(EpSlotMeta), 256);
  } else {
    in->disp_meta_off_b = 0;
    in->slot_bytes = align_up(slot_tok * in->comb_row_stride_b, 256);
  }
  in->slot_stride16 = in->slot_bytes / 16;

  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) { delete in; return RAD_E_DEVICE; }

  const long scratch_bytes = 2L * ws * in->slot_bytes;
  const long flag_bytes = (long)kMaxBlocks * ws * (long)sizeof(unsigned int);
  const long seq_bytes  = (2L * kMaxBlocks + 1L) * (long)sizeof(unsigned int);
  char handle[R4D_AR_HANDLE_BYTES];
  int hlen = 0;
  try {
    if (host) {
      in->my_scratch = r4d_ar_host_alloc(scratch_bytes);
      in->my_flags   = r4d_ar_host_alloc(flag_bytes);
    } else {
      in->my_scratch = r4d_ar_ipc_alloc(scratch_bytes, 1, handle, &hlen);
      in->my_flags   = r4d_ar_ipc_alloc(flag_bytes, 1, handle, &hlen);
    }
    in->my_seq = r4d_ar_ipc_alloc(seq_bytes, 0, handle, &hlen);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[r4d] ep_a2a alloc failed: %s\n", e.what());
    free_inst(in);
    return RAD_E_NOMEM;
  }

  if (nexp > 0) {
    if (hipMalloc(&in->d_send_tok_id, (size_t)ws * (size_t)slot_tok * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&in->d_send_meta, (size_t)ws * (size_t)slot_tok * (size_t)K * sizeof(EpSlotMeta)) != hipSuccess ||
        hipMalloc(&in->d_send_counts, 16 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&in->d_tok_mask, (size_t)slot_tok * sizeof(uint32_t)) != hipSuccess) {
      free_inst(in);
      return RAD_E_NOMEM;
    }
  }

  EpRv& rv = ep_rv_for(EpRvKey{ tp_group, lane, slot_tok, in->slot_bytes, host });
  {
    std::unique_lock<std::mutex> lk(rv.m);
    const unsigned my_gen = rv.gen;
    rv.dev[rank]     = dev;
    rv.scratch[rank] = in->my_scratch;
    rv.flags[rank]   = in->my_flags;
    if (++rv.arrived == ws) {
      rv.arrived = 0;
      ++rv.gen;
      rv.cv.notify_all();
    } else {
      if (!rv.cv.wait_for(lk, std::chrono::seconds(30), [&] { return rv.gen != my_gen; })) {
        --rv.arrived;
        free_inst(in);
        return RAD_E_DEVICE;
      }
    }
    int pi = 0;
    for (int r = 0; r < ws; ++r) {
      if (r == rank) continue;
      if (!host) r4d_ar_ipc_enable_peer((long)rv.dev[r]);
      in->peer_scratch[pi] = rv.scratch[r];
      in->peer_flags[pi]   = rv.flags[r];
      ++pi;
    }
    const unsigned my_rgen = rv.read_gen;
    if (++rv.read_done == ws) {
      rv.read_done = 0;
      ++rv.read_gen;
      rv.cv.notify_all();
    } else {
      if (!rv.cv.wait_for(lk, std::chrono::seconds(30), [&] { return rv.read_gen != my_rgen; })) {
        --rv.read_done;
        free_inst(in);
        return RAD_E_DEVICE;
      }
    }
  }

  {
    std::lock_guard<std::mutex> lk(g_ep_cache_mu);
    for (EpCacheEntry& c : g_ep_cache) {
      if (!(c.key < key) && !(key < c.key)) {
        ++c.refs;
        free_inst(in);
        *out = c.in;
        return RAD_OK;
      }
    }
    g_ep_cache.push_back(EpCacheEntry{ key, in, 1 });
  }
  *out = in;
  return RAD_OK;
}

}  // namespace

extern "C" int r4d_rad_ep_a2a_init(const RadParam* p, int n_p, int rank, int world, void** out) {
  return ep_init_impl(p, n_p, rank, world, 0, out);
}

extern "C" int r4d_rad_ep_a2a_host_init(const RadParam* p, int n_p, int rank, int world, void** out) {
  return ep_init_impl(p, n_p, rank, world, 1, out);
}

extern "C" void r4d_rad_ep_a2a_fini(void* inst) {
  if (!inst) return;
  EpA2aInst* in = static_cast<EpA2aInst*>(inst);
  {
    std::lock_guard<std::mutex> lk(g_ep_cache_mu);
    for (size_t i = 0; i < g_ep_cache.size(); ++i) {
      if (g_ep_cache[i].in != in) continue;
      if (--g_ep_cache[i].refs > 0) return;
      g_ep_cache.erase(g_ep_cache.begin() + (long)i);
      break;
    }
  }
  free_inst(in);
}

extern "C" int r4d_rad_ep_a2a_dispatch(const RadArgs* a, RadStream stream) {
  if (!a || !a->instance || a->n_t < 11) return RAD_E_INVAL;
  const EpA2aInst* in = static_cast<const EpA2aInst*>(a->instance);
  const RadTensor* x          = a->t[0].data ? &a->t[0] : nullptr;
  const RadTensor* scale      = a->t[1].data ? &a->t[1] : nullptr;
  const RadTensor* ids        = a->t[2].data ? &a->t[2] : nullptr;
  const RadTensor* ew         = a->t[3].data ? &a->t[3] : nullptr;
  const RadTensor* recv_x     = a->t[4].data ? &a->t[4] : nullptr;
  const RadTensor* recv_scale = a->t[5].data ? &a->t[5] : nullptr;
  const RadTensor* sorted     = a->t[6].data ? &a->t[6] : nullptr;
  const RadTensor* eoff       = a->t[7].data ? &a->t[7] : nullptr;
  const RadTensor* ecnt       = a->t[8].data ? &a->t[8] : nullptr;
  const RadTensor* recv_ew    = a->t[9].data ? &a->t[9] : nullptr;
  const RadTensor* meta_t     = a->t[10].data ? &a->t[10] : nullptr;
  if (!recv_x || !sorted || !eoff || !ecnt || !recv_ew || !meta_t) return RAD_E_INVAL;

  const long Mw = pgeti_or(a->p, a->n_p, "M", 0);
  if (Mw <= 0) return RAD_E_SHAPE;
  const int local_M = x ? (int)x->shape[0] : 0;
  if (local_M < 0 || local_M > in->slot_tok) return RAD_E_SHAPE;
  if (local_M > 0 && (!ids || !ew || (in->group > 0 && !scale))) return RAD_E_INVAL;
  if ((in->n_embd * in->esz) % 16 != 0) return RAD_E_SHAPE;
  if (in->group > 0 && ((in->n_embd / in->group) % 4 != 0 || !recv_scale)) return RAD_E_SHAPE;

  const int ew_is_f32  = (ew && ew->dtype == RAD_F32) ? 1 : 0;
  const int rew_is_f32 = (recv_ew->dtype == RAD_F32) ? 1 : 0;
  const int overlap = pgeti_or(a->p, a->n_p, "overlap", 0) != 0 ? 1 : 0;
  const int nb = overlap ? 8 : 32;
  const int nt = 256;
  const int drain = (in->ws >= 4) ? 1 : 3;
  const int acq   = 0;
  const int pub   = 1;

  long long lg_val = 0;
  rad_args_geti(a, "link_gate", &lg_val);
  long long* gate = (!in->host && lg_val) ? reinterpret_cast<long long*>((long)lg_val) : nullptr;
  unsigned int* gate_ctr = gate ? (reinterpret_cast<unsigned int*>(in->my_seq) + 2 * kMaxBlocks) : nullptr;
  hipStream_t st = reinterpret_cast<hipStream_t>(stream);

  ep_a2a_disp_prep_kernel<<<1, 512, 0, st>>>(
      ids ? reinterpret_cast<const int32_t*>(ids->data) : nullptr,
      ew ? ew->data : nullptr, ew_is_f32,
      local_M, in->ws, (int)in->n_expert, (int)in->top_k, in->slot_tok,
      in->d_send_tok_id, in->d_send_meta, in->d_send_counts, in->d_tok_mask,
      reinterpret_cast<int32_t*>(meta_t->data));

#define EP_LAUNCH_DISP(WSV)                                                                        \
  do {                                                                                             \
    R4DArWidePeers<char, WSV - 1> peers{};                                                         \
    fill_peers<WSV>(in, &peers);                                                                   \
    ep_a2a_disp_push_recv_kernel<WSV><<<nb, nt, 0, st>>>(                                          \
        x ? reinterpret_cast<const char*>(x->data) : nullptr,                                      \
        scale ? reinterpret_cast<const float*>(scale->data) : nullptr,                             \
        in->group > 0 ? 1 : 0, local_M, Mw, (int)in->top_k,                                        \
        in->n_embd, in->group > 0 ? (in->n_embd / in->group) : 0, in->esz,                         \
        in->disp_tok_stride_b, in->disp_meta_off_b, in->slot_bytes,                                \
        in->d_send_tok_id, in->d_send_meta, in->d_send_counts, in->slot_tok,                       \
        peers, reinterpret_cast<char*>(in->my_scratch),                                            \
        reinterpret_cast<unsigned int*>(in->my_flags),                                             \
        reinterpret_cast<unsigned int*>(in->my_seq),                                               \
        in->rank, drain, acq, pub, gate, gate_ctr,                                                 \
        reinterpret_cast<char*>(recv_x->data),                                                     \
        recv_scale ? reinterpret_cast<float*>(recv_scale->data) : nullptr,                         \
        reinterpret_cast<int32_t*>(meta_t->data));                                                 \
  } while (0)
  if (in->ws == 2) EP_LAUNCH_DISP(2);
  else if (in->ws == 3) EP_LAUNCH_DISP(3);
  else if (in->ws == 4) EP_LAUNCH_DISP(4);
  else if (in->ws == 8) EP_LAUNCH_DISP(8);
  else return RAD_E_SHAPE;
#undef EP_LAUNCH_DISP

  ep_a2a_disp_sort_kernel<<<1, 256, 0, st>>>(
      reinterpret_cast<const char*>(in->my_scratch),
      in->disp_meta_off_b, in->slot_bytes,
      in->ws, (int)in->n_expert, (int)in->top_k, Mw,
      reinterpret_cast<int32_t*>(sorted->data),
      reinterpret_cast<int32_t*>(eoff->data),
      reinterpret_cast<int32_t*>(ecnt->data),
      recv_ew->data, rew_is_f32,
      reinterpret_cast<int32_t*>(meta_t->data));

  if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
  return gate ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ep_a2a_combine(const RadArgs* a, RadStream stream) {
  if (!a || !a->instance || a->n_t < 3) return RAD_E_INVAL;
  const EpA2aInst* in = static_cast<const EpA2aInst*>(a->instance);
  const RadTensor* edn     = a->t[0].data ? &a->t[0] : nullptr;
  const RadTensor* recv_ew = a->t[1].data ? &a->t[1] : nullptr;
  const RadTensor* meta_t  = a->t[2].data ? &a->t[2] : nullptr;
  const RadTensor* shared  = (a->n_t > 3 && a->t[3].data) ? &a->t[3] : nullptr;
  const RadTensor* sgate   = (a->n_t > 4 && a->t[4].data) ? &a->t[4] : nullptr;
  const RadTensor* y       = (a->n_t > 5 && a->t[5].data) ? &a->t[5] : nullptr;
  if (!edn || !recv_ew || !meta_t) return RAD_E_INVAL;

  const long Mw = pgeti_or(a->p, a->n_p, "M", 0);
  if (Mw <= 0) return RAD_E_SHAPE;
  if ((in->n_embd * in->esz) % 16 != 0) return RAD_E_SHAPE;

  const char* act = pgets_or(a->p, a->n_p, "act", "sigmoid");
  const int sig = (act && std::strcmp(act, "none") != 0) ? 1 : 0;
  const int rew_is_f32 = (recv_ew->dtype == RAD_F32) ? 1 : 0;
  const int sg_is_f32  = (sgate && sgate->dtype == RAD_F32) ? 1 : 0;
  const int overlap = pgeti_or(a->p, a->n_p, "overlap", 0) != 0 ? 1 : 0;
  const int nb = overlap ? 8 : 32;
  const int nt = 256;
  const int drain = (in->ws >= 4) ? 1 : 3;
  const int acq   = 0;
  const int pub   = 1;

  long long lg_val = 0;
  rad_args_geti(a, "link_gate", &lg_val);
  long long* gate = (!in->host && lg_val) ? reinterpret_cast<long long*>((long)lg_val) : nullptr;
  unsigned int* gate_ctr = gate ? (reinterpret_cast<unsigned int*>(in->my_seq) + 2 * kMaxBlocks) : nullptr;
  hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define EP_LAUNCH_COMB(T, LN, WSV)                                                                 \
  do {                                                                                             \
    R4DArWidePeers<char, WSV - 1> peers{};                                                         \
    fill_peers<WSV>(in, &peers);                                                                   \
    ep_a2a_comb_kernel<T, LN, WSV><<<nb, nt, 0, st>>>(                                             \
        reinterpret_cast<const int4*>(edn->data),                                                  \
        recv_ew->data, rew_is_f32,                                                                 \
        reinterpret_cast<const int32_t*>(meta_t->data),                                            \
        shared ? reinterpret_cast<const int4*>(shared->data) : nullptr,                            \
        sgate ? sgate->data : nullptr,                                                             \
        shared ? 1 : 0, sgate ? 1 : 0, sg_is_f32, sig,                                             \
        Mw, in->n_embd, (int)in->top_k, in->slot_bytes,                                            \
        peers, reinterpret_cast<char*>(in->my_scratch),                                            \
        reinterpret_cast<unsigned int*>(in->my_flags),                                             \
        reinterpret_cast<unsigned int*>(in->my_seq),                                               \
        in->rank, drain, acq, pub, gate, gate_ctr,                                                 \
        y ? reinterpret_cast<int4*>(y->data) : nullptr);                                           \
  } while (0)

#define EP_LAUNCH_COMB_T(T, LN)                                                                    \
  do {                                                                                             \
    if (in->ws == 2) EP_LAUNCH_COMB(T, LN, 2);                                                     \
    else if (in->ws == 3) EP_LAUNCH_COMB(T, LN, 3);                                                \
    else if (in->ws == 4) EP_LAUNCH_COMB(T, LN, 4);                                                \
    else if (in->ws == 8) EP_LAUNCH_COMB(T, LN, 8);                                                \
    else return RAD_E_SHAPE;                                                                       \
  } while (0)

  if (edn->dtype == RAD_BF16) EP_LAUNCH_COMB_T(__hip_bfloat16, 8);
  else if (edn->dtype == RAD_F16) EP_LAUNCH_COMB_T(__half, 8);
  else if (edn->dtype == RAD_F32) EP_LAUNCH_COMB_T(float, 4);
  else return RAD_E_DTYPE;

#undef EP_LAUNCH_COMB_T
#undef EP_LAUNCH_COMB

  if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
  return gate ? RAD_LINK_ENDED : RAD_OK;
}
