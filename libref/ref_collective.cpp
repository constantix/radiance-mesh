/* ref_collective.cpp -- all_reduce and all_gather on the host backend.
 *
 * At world_size 1 all_reduce is a no-op (inout) and all_gather a copy. Above 1 they rely on the
 * engine's shape: one process, one thread per rank, one address space (spec §1). A peer's buffer is
 * a pointer, so a collective is a rendezvous, a read of every rank's pointer, and a second
 * rendezvous before anyone overwrites theirs.
 *
 * This makes the host backend a fake multi-device backend, so tensor-parallel paths (sharded
 * declare, collective placement, distributed top-k) can run without an accelerator. It does not
 * test a device all-reduce's numerics.
 *
 * Reduction order is ascending rank, in f32, on every rank (libr4d's rule). Tensor-parallel ranks
 * hold replicated state that must stay bit-identical; different summation orders would drift apart
 * over a generation. -ffp-contract=off is part of the same rule (docs/OPS.md).
 *
 * exact=0 (caller accepts a lossy quantised wire) also gets the exact sum, since there is no wire;
 * the constraint only forbids handing a lossy result to a caller that asked for exact. `hops` is
 * ignored: one-shot and two-shot are the same walk when peers are pointers.
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <atomic>
#include <cmath>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <vector>

using namespace ref;

namespace {

enum { REF_MAX_RANKS = 8 };

/* One group per world size (1..REF_MAX_RANKS) so a multi-model fleet process can keep models
 * with different TP sizes (e.g. TP4 and TP2) resident at once without rejecting host collectives. */
struct Group {
    std::mutex              m;
    std::condition_variable cv;
    int          world   = 0;
    int          members = 0;   /* initialised instances not yet finalised (see join) */
    int          arrived = 0;
    unsigned     gen     = 0;
    const void*  slot[REF_MAX_RANKS] = {};
    int64_t      nel [REF_MAX_RANKS] = {};
    uint32_t     dt  [REF_MAX_RANKS] = {};
    struct EpDispSlot {
        const RadTensor* x = nullptr;
        const RadTensor* scale = nullptr;
        const RadTensor* ids = nullptr;
        const RadTensor* ew = nullptr;
        int64_t local_M = 0;
        std::vector<int32_t> tok_to_u; /* [local_M * REF_MAX_RANKS] */
    };
    EpDispSlot ep_disp[REF_MAX_RANKS];
    struct EpCombSlot {
        std::vector<uint32_t> packed; /* [total_recv_u * n_embd] raw bits (u16 bf16/f16 or u32 f32) */
        int32_t recv_n_u[REF_MAX_RANKS] = {};
        int32_t recv_base_u[REF_MAX_RANKS] = {};
    };
    EpCombSlot ep_comb[REF_MAX_RANKS];
};

/* One group per world size (1..REF_MAX_RANKS) so a multi-model fleet process can keep models
 * with different TP sizes (e.g. TP4 and TP2) resident at once without rejecting host collectives.
 * A communicator key (`tp_group` at init, which the engine gives a pipeline stage's sub-group its
 * own value of) names a group of its own, so ranks of two sub-groups never meet. An instance is
 * its group; a launch without one (a direct caller) takes the world's default. */
static Group& group(int world) {
    static Group gs[REF_MAX_RANKS + 1];
    return gs[world];
}
/* A communicator key (`tp_group` at init, which the engine gives a mesh's sub-groups their own
 * value of) names a group of its own, so ranks of two sub-groups never meet. An instance is its
 * group; a launch without one (a direct caller) takes the world's default group. */
static Group& keyed_group(long long key, int world) {
    static std::mutex mu;
    static std::map<long long, std::unique_ptr<Group>> groups;
    if (key < 0) return group(world);
    std::lock_guard<std::mutex> lk(mu);
    std::unique_ptr<Group>& p = groups[key];
    if (!p) p = std::make_unique<Group>();
    return *p;
}
static Group& group_of(const RadArgs* a, int world) {
    return a && a->instance ? *static_cast<Group*>(a->instance) : group(world);
}

/* How long a rank waits for its peers. A collective must block, but an unbounded wait would turn a
 * mismatched call sequence into a silent hang; the engine exits non-zero instead (spec §17). The
 * 30 s default is far longer than any correct step and shorter than a CI timeout.
 * ref_collective_timeout_ms sets it for a test. */
static std::atomic<int> g_timeout_ms{ 30000 };

/* Returns false on timeout. A rank that gives up withdraws its arrival, so the group's count is
 * again that of the ranks still waiting and the next collective pairs from a clean start. */
static bool barrier(Group& g) {
    std::unique_lock<std::mutex> lk(g.m);
    const unsigned mygen = g.gen;
    if (++g.arrived == g.world) {
        g.arrived = 0;
        ++g.gen;
        g.cv.notify_all();
        return true;
    }
    const bool met = g.cv.wait_for(lk, std::chrono::milliseconds(g_timeout_ms.load()),
                                   [&] { return g.gen != mygen; });
    if (!met) --g.arrived;
    return met;
}

/* The world size is fixed while it is in use: while an initialised instance is alive or a rank is
 * mid-collective. Otherwise the next join may state another one, so a process can run one group
 * after another (a re-initialised engine, a test). `member` counts an init, which fini releases. */
static int join(Group& g, int rank, int world, bool member) {
    if (world <= 0 || world > REF_MAX_RANKS) return RAD_E_UNSUPPORTED;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(g.m);
    g.world = world;
    if (member) ++g.members;
    return RAD_OK;
}

/* Publishes this rank's input and waits until every rank has published a matching one. Peers read
 * each other's input as `nel` contiguous elements, since only the pointer is published. */
static int publish(Group& g, int rank, int world, const RadTensor* x, int64_t nel) {
    if (!rad_tensor_is_contiguous(x)) return RAD_E_STRIDE;
    RAD_REF_TRY(join(g, rank, world, false));
    {
        std::lock_guard<std::mutex> lk(g.m);
        g.slot[rank] = x->data;
        g.nel [rank] = nel;
        g.dt  [rank] = x->dtype;
    }
    if (!barrier(g)) return RAD_E_DEVICE;
    for (int r = 0; r < world; ++r) {
        if (!g.slot[r] || g.nel[r] != nel) return RAD_E_SHAPE;
        if (g.dt[r] != x->dtype) return RAD_E_DTYPE;
    }
    return RAD_OK;
}

/* Staging, so a rank does not overwrite its buffer while a peer still reads it. Uses the arena's
 * scratch when large enough, else the per-thread workspace (for direct callers that pass none). */
static float* staging(const RadArgs* a, int64_t nel) {
    if (a->scratch && a->scratch_bytes >= nel * (int64_t)sizeof(float))
        return (float*)a->scratch;
    return ws_get((size_t)nel);
}

}  /* namespace */

int ref_collective_init(const RadParam* p, int n_p, int rank, int world_size,
                        void** out) {
    /* The geometry's world size wins: declare states it and RadBuildCtx divided the model by it
     * (spec §9). */
    int ws = world_size;
    long long key = -1;
    for (int i = 0; i < n_p; ++i) {
        if (p[i].key && std::strcmp(p[i].key, "world_size") == 0 && p[i].kind == RAD_P_INT)
            ws = (int)p[i].ival;
        if (p[i].key && std::strcmp(p[i].key, "tp_group") == 0 && p[i].kind == RAD_P_INT)
            key = p[i].ival;
    }
    if (out) *out = nullptr;
    if (ws <= 1) return RAD_OK;
    Group& g = keyed_group(key, ws);
    RAD_REF_TRY(join(g, rank, ws, true));
    if (out) *out = &g;
    return RAD_OK;
}

/* Pairs with an init that joined (its instance is the group); one that did not has none. */
void ref_collective_fini(void* inst) {
    if (!inst) return;
    Group& g = *static_cast<Group*>(inst);
    std::lock_guard<std::mutex> lk(g.m);
    if (g.members > 0) --g.members;
}

/* Test hook, exported beside the ABI entry points: how long a rank waits for its peers before
 * the collective returns RAD_E_DEVICE. A non-positive value restores the default. */
extern "C" void ref_collective_timeout_ms(int ms) { g_timeout_ms.store(ms > 0 ? ms : 30000); }

int64_t ref_all_reduce_scratch(const RadArgs* a) {
    if (!a) return 0;
    const int64_t ws = p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (ws <= 1) return 0;
    const int64_t nel = p_int(a, "numel", (a->t && a->n_t > 0) ? numel(&a->t[0]) : 0);
    return nel > 0 ? nel * (int64_t)sizeof(float) : 0;
}

/* The first `nel` elements of x, summed over the ranks into dst (x itself, or a destination). */
static int reduce_into(const RadArgs* a, const RadTensor* x, const RadTensor* dst, int64_t nel) {
    const int world = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    const RadTensor* y = dst != x ? dst : nullptr;
    if (world <= 1) {
        /* x already holds the answer; copy it to a separate destination if one was given. */
        if (y) for (int64_t i = 0; i < nel; ++i) stt(y, offlin(y, i), ldt(x, offlin(x, i)));
        return RAD_OK;
    }
    Group& g = group_of(a, world);
    RAD_REF_TRY(publish(g, a->rank, world, x, nel));
    float* acc = staging(a, nel);
    for (int64_t i = 0; i < nel; ++i) {
        float s = 0.0f;
        for (int r = 0; r < world; ++r) s += ld_dt(g.dt[r], g.slot[r], i);
        acc[i] = s;
    }

    /* Every rank finishes reading before any writes; otherwise a fast rank overwrites input a
     * slower peer has not consumed, giving rank-dependent answers under load. */
    if (!barrier(g)) return RAD_E_DEVICE;
    for (int64_t i = 0; i < nel; ++i) stt(dst, offlin(dst, i), acc[i]);
    return RAD_OK;
}

/* ------------------------------------------------------------------ all_reduce */
/* `y` is optional; absent means in place (docs/OPS.md's form, all the one-shot kernels need).
 * libr4d's two-shot rows are not safe in place, since a rank gathers into the output while its
 * input is still read for the scatter, so a separate destination must be expressible. */
int ref_all_reduce(const RadArgs* a, RadStream) {
    if (!have(a, 1)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* y = t_in(a, 1);
    /* The message is the operand; `numel` is the band. See band_rows in ref_common.h. */
    const int64_t nel = band_rows(numel(x), p_int(a, "numel", 0));
    if (nel <= 0) return RAD_E_SHAPE;
    if (y && numel(y) < nel) return RAD_E_SHAPE;
    return reduce_into(a, x, y ? y : x, nel);
}

/* ------------------------------------------------------------------ all_reduce2 */
/* Two messages, each reduced in place as all_reduce reduces it: x [rows, n1], then x2 [rows, n2]. */
int ref_all_reduce2(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* x2 = &a->t[1];
    const int64_t n1 = p_int(a, "n1", 0), n2 = p_int(a, "n2", 0);
    if (n1 <= 0 || n2 <= 0 || numel(x) % n1) return RAD_E_SHAPE;
    const int64_t rows = numel(x) / n1;
    if (rows <= 0 || numel(x2) != rows * n2) return RAD_E_SHAPE;
    RAD_REF_TRY(reduce_into(a, x, x, rows * n1));
    return reduce_into(a, x2, x2, rows * n2);
}

/* ------------------------------------------------------------------ all_gather */
/* y is [world_size * numel] with rank r's contribution at offset r * numel.
 *
 * A gather moves bytes, not numbers. The vocab-parallel candidate merge gathers (id, score) pairs
 * as an opaque u32 payload of i32 ids and f32 bit patterns. Through float, the -1 empty-candidate
 * id (0xFFFFFFFF) becomes 4294967296.0f, which stores back as zero (undefined), and ids above 2^24
 * round. */
int ref_all_gather(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    /* The contribution is the operand; `numel` is the band. See band_rows in ref_common.h. */
    const int64_t nel = band_rows(numel(x), p_int(a, "numel", 0));
    const int world = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (world < 1) return RAD_E_INVAL;
    if (nel <= 0 || numel(y) < nel * world) return RAD_E_SHAPE;
    /* A byte copy needs whole-byte elements; sub-byte codes are refused (no caller gathers packed
     * weights). */
    const int64_t esz = rad_dtype_bytes(x->dtype, 1);
    if (esz <= 0 || y->dtype != x->dtype) return RAD_E_DTYPE;

    /* Validate row-interleaving before any barrier so peers cannot deadlock on a bad geometry. */
    const int64_t row = p_int(a, "row", 0);
    if (row < 0 || (row > 0 && nel % row)) return RAD_E_SHAPE;

    if (world == 1) {
        if (y->data == x->data) return RAD_OK;
        for (int64_t i = 0; i < nel; ++i)
            std::memcpy((char*)y->data + offlin(y, i) * esz,
                        (const char*)x->data + offlin(x, i) * esz, (size_t)esz);
        return RAD_OK;
    }

    Group& g = group_of(a, world);
    RAD_REF_TRY(publish(g, a->rank, world, x, nel));
    /* Stage peer bytes before the second barrier so y aliasing x cannot corrupt peer reads. */
    static thread_local std::vector<char> stage;
    stage.resize((size_t)((int64_t)world * nel * esz));
    for (int r = 0; r < world; ++r)
        std::memcpy(stage.data() + (size_t)((int64_t)r * nel * esz), g.slot[r],
                    (size_t)(nel * esz));

    /* Every rank finishes reading before any writes to y or starts the next collective. */
    if (!barrier(g)) return RAD_E_DEVICE;
    /* Placement. `row` absent (or the whole message) is plain concatenation; present, it is
     * row-interleaved, x [rows][row] into y [rows][world][row], the form the vocab-parallel
     * candidate merge reads (one row of candidates per sampled position at one stride). */
    for (int r = 0; r < world; ++r)
        for (int64_t i = 0; i < nel; ++i) {
            const int64_t o = (row > 0 && row < nel)
                                  ? (i / row) * (world * row) + (int64_t)r * row + (i % row)
                                  : (int64_t)r * nel + i;
            std::memcpy((char*)y->data + offlin(y, o) * esz,
                        stage.data() + (size_t)(((int64_t)r * nel + i) * esz), (size_t)esz);
        }
    return RAD_OK;
}

/* ------------------------------------------------------------------ ep_a2a_dispatch / combine */
/* Meta layout (int32, shared with libr4d/r4d_ep_a2a.hip):
 *   [0..7]   recv_n_u[r]
 *   [8..15]  recv_base_u[r]
 *   [16..23] send_n_u[p]
 *   [24]     total_recv_u
 *   [25]     recv_M
 *   [26]     local_M
 *   [27]     M_cap
 *   [28]     WS
 *   [29]     top_k
 *   [32 .. 32 + M_cap * WS)                 token_u[t * WS + p]
 *   [32 + M_cap * WS .. + M_cap * (K + 1))  u_slots[g_u * (K + 1) + 0..K]
 */
static constexpr int kEpMetaHdr = 32;

int ref_ep_a2a_dispatch(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 11) return RAD_E_INVAL;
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

    const int world   = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    const int64_t Mw  = p_int(a, "M", 0);
    const int64_t ne  = p_int(a, "n_embd", 0);
    const int64_t nexp = p_int(a, "n_expert", 0);
    const int64_t K   = p_int(a, "top_k", 0);
    const int64_t grp = p_int(a, "group", 0);
    if (world <= 0 || world > REF_MAX_RANKS || Mw <= 0 || ne <= 0 || nexp <= 0 || K <= 0)
        return RAD_E_SHAPE;
    if (a->rank < 0 || a->rank >= world) return RAD_E_INVAL;

    const int64_t esz = rad_dtype_bytes(recv_x->dtype, 1);
    if (esz <= 0) return RAD_E_DTYPE;
    const int64_t ngrp = grp > 0 ? ne / grp : 0;
    if (grp > 0 && (!recv_scale || ne % grp != 0)) return RAD_E_SHAPE;

    const int64_t local_M = x ? x->shape[0] : 0;
    if (local_M > Mw) return RAD_E_SHAPE;
    if (local_M > 0 && (!ids || !ew || (grp > 0 && !scale))) return RAD_E_INVAL;

    Group& g = group_of(a, world);
    RAD_REF_TRY(join(g, a->rank, world, false));

    /* Sender deduplicates local tokens -> peer ranks. */
    std::vector<int32_t> tok_to_u((size_t)(local_M * REF_MAX_RANKS), -1);
    int32_t send_n_u[REF_MAX_RANKS] = {};
    for (int64_t t = 0; t < local_M; ++t) {
        for (int64_t j = 0; j < K; ++j) {
            const int32_t gid = static_cast<const int32_t*>(ids->data)[offlin(ids, t * K + j)];
            if (gid < 0 || gid >= world * nexp) continue;
            const int p = (int)(gid / nexp);
            if (tok_to_u[(size_t)(t * REF_MAX_RANKS + p)] < 0)
                tok_to_u[(size_t)(t * REF_MAX_RANKS + p)] = send_n_u[p]++;
        }
    }

    {
        std::lock_guard<std::mutex> lk(g.m);
        g.ep_disp[a->rank].x = x;
        g.ep_disp[a->rank].scale = scale;
        g.ep_disp[a->rank].ids = ids;
        g.ep_disp[a->rank].ew = ew;
        g.ep_disp[a->rank].local_M = local_M;
        g.ep_disp[a->rank].tok_to_u = tok_to_u;
    }
    if (!barrier(g)) return RAD_E_DEVICE;

    /* Count unique tokens & slots arriving from each sender rank r -> my rank. */
    const int my = a->rank;
    const int64_t e_lo = (int64_t)my * nexp;
    const int64_t e_hi = e_lo + nexp;
    int32_t recv_n_u[REF_MAX_RANKS] = {};
    int32_t recv_base_u[REF_MAX_RANKS] = {};
    int64_t total_recv_u = 0;
    for (int s = 0; s < world; ++s) {
        const auto& src = g.ep_disp[s];
        recv_base_u[s] = (int32_t)total_recv_u;
        int32_t cnt = 0;
        for (int64_t t = 0; t < src.local_M; ++t) {
            if (src.tok_to_u[(size_t)(t * REF_MAX_RANKS + my)] >= 0) ++cnt;
        }
        recv_n_u[s] = cnt;
        total_recv_u += cnt;
    }
    if (total_recv_u > recv_x->shape[0]) return RAD_E_SHAPE;

    /* Gather unique tokens into recv_x / recv_scale and collect slots per local expert. */
    struct RecSlot { int32_t g_u; int32_t slot; int32_t le; float w; };
    std::vector<std::vector<RecSlot>> by_exp((size_t)nexp);
    int64_t recv_M = 0;
    for (int s = 0; s < world; ++s) {
        const auto& src = g.ep_disp[s];
        for (int64_t t = 0; t < src.local_M; ++t) {
            const int32_t u = src.tok_to_u[(size_t)(t * REF_MAX_RANKS + my)];
            if (u < 0) continue;
            const int32_t g_u = recv_base_u[s] + u;
            std::memcpy((char*)recv_x->data + offlin(recv_x, (int64_t)g_u * ne) * esz,
                        (const char*)src.x->data + offlin(src.x, t * ne) * esz,
                        (size_t)(ne * esz));
            if (grp > 0 && recv_scale && src.scale) {
                for (int64_t i = 0; i < ngrp; ++i)
                    stt(recv_scale, offlin(recv_scale, (int64_t)g_u * ngrp + i),
                        ld_dt(src.scale->dtype, src.scale->data, offlin(src.scale, t * ngrp + i)));
            }
            for (int64_t j = 0; j < K; ++j) {
                const int32_t gid = static_cast<const int32_t*>(src.ids->data)[offlin(src.ids, t * K + j)];
                if (gid < e_lo || gid >= e_hi) continue;
                const int32_t le = (int32_t)(gid - e_lo);
                const float w = ld_dt(src.ew->dtype, src.ew->data, offlin(src.ew, t * K + j));
                by_exp[(size_t)le].push_back({ g_u, (int32_t)j, le, w });
                ++recv_M;
            }
        }
    }

    int32_t* meta = static_cast<int32_t*>(meta_t->data);
    const int64_t need_meta = kEpMetaHdr + Mw * (world + K + 1);
    if (numel(meta_t) < need_meta) return RAD_E_SHAPE;
    std::memset(meta, 0, (size_t)kEpMetaHdr * sizeof(int32_t));
    for (int r = 0; r < world; ++r) {
        meta[r] = recv_n_u[r];
        meta[8 + r] = recv_base_u[r];
        meta[16 + r] = send_n_u[r];
    }
    meta[24] = (int32_t)total_recv_u;
    meta[25] = (int32_t)recv_M;
    meta[26] = (int32_t)local_M;
    meta[27] = (int32_t)Mw;
    meta[28] = (int32_t)world;
    meta[29] = (int32_t)K;

    int32_t* m_tok_u = meta + kEpMetaHdr;
    for (int64_t t = 0; t < local_M; ++t)
        for (int p = 0; p < world; ++p)
            m_tok_u[t * world + p] = tok_to_u[(size_t)(t * REF_MAX_RANKS + p)];

    int32_t* m_u_slots = m_tok_u + Mw * world;
    for (int64_t u = 0; u < total_recv_u * K; ++u) m_u_slots[u] = -1;

    int32_t* p_eoff = static_cast<int32_t*>(eoff->data);
    int32_t* p_ecnt = static_cast<int32_t*>(ecnt->data);
    int32_t* p_sort = static_cast<int32_t*>(sorted->data);
    int64_t cur = 0;
    p_eoff[0] = 0;
    for (int64_t e = 0; e < nexp; ++e) {
        const auto& v = by_exp[(size_t)e];
        p_ecnt[e] = (int32_t)v.size();
        for (const RecSlot& rs : v) {
            p_sort[cur] = rs.g_u * (int32_t)K + rs.slot;
            stt(recv_ew, offlin(recv_ew, cur), rs.w);
            m_u_slots[(int64_t)rs.g_u * K + rs.slot] = (int32_t)cur;
            ++cur;
        }
        p_eoff[e + 1] = (int32_t)cur;
    }
    const int64_t s_cap = numel(sorted);
    for (; cur < s_cap; ++cur) p_sort[cur] = -1;

    if (!barrier(g)) return RAD_E_DEVICE;
    return RAD_OK;
}

int ref_ep_a2a_combine(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* edn     = a->t[0].data ? &a->t[0] : nullptr;
    const RadTensor* recv_ew = a->t[1].data ? &a->t[1] : nullptr;
    const RadTensor* meta_t  = a->t[2].data ? &a->t[2] : nullptr;
    const RadTensor* shared  = (a->n_t > 3 && a->t[3].data) ? &a->t[3] : nullptr;
    const RadTensor* sgate   = (a->n_t > 4 && a->t[4].data) ? &a->t[4] : nullptr;
    const RadTensor* y       = (a->n_t > 5 && a->t[5].data) ? &a->t[5] : nullptr;
    if (!edn || !recv_ew || !meta_t) return RAD_E_INVAL;

    const int world   = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    const int64_t Mw  = p_int(a, "M", 0);
    const int64_t ne  = p_int(a, "n_embd", 0);
    const int64_t K   = p_int(a, "top_k", 0);
    const char* act   = p_str(a, "act", "sigmoid");
    const bool sig    = act && std::strcmp(act, "none") != 0;
    if (world <= 0 || world > REF_MAX_RANKS || Mw <= 0 || ne <= 0 || K <= 0) return RAD_E_SHAPE;
    if (a->rank < 0 || a->rank >= world) return RAD_E_INVAL;

    const int32_t* meta = static_cast<const int32_t*>(meta_t->data);
    const int32_t total_recv_u = meta[24];
    const int32_t local_M      = meta[26];
    const int32_t M_cap        = meta[27];
    if (total_recv_u < 0 || total_recv_u > M_cap || local_M < 0 || local_M > M_cap || M_cap > Mw)
        return RAD_E_SHAPE;
    const int32_t* m_tok_u     = meta + kEpMetaHdr;
    const int32_t* m_u_slots   = m_tok_u + M_cap * world;

    Group& g = group_of(a, world);
    RAD_REF_TRY(join(g, a->rank, world, false));

    /* Local pre-reduce per received unique token g_u across its sorted slots, rounded once to
     * edn->dtype (matching libr4d's P2P combine push payload). */
    const uint32_t dt = edn->dtype;
    std::vector<uint32_t> packed((size_t)total_recv_u * (size_t)ne, 0);
    for (int32_t gu = 0; gu < total_recv_u; ++gu) {
        const int32_t* us = &m_u_slots[(int64_t)gu * K];
        for (int64_t c = 0; c < ne; ++c) {
            float acc = 0.0f;
            for (int64_t s = 0; s < K; ++s) {
                const int32_t m = us[s];
                if (m < 0) continue;
                const float w = ld_dt(recv_ew->dtype, recv_ew->data, offlin(recv_ew, m));
                const float v = ld_dt(dt, edn->data, offlin(edn, (int64_t)m * ne + c));
                acc += w * v;
            }
            /* Store rounded bits via narrow_val / dt roundtrip. */
            uint32_t bits = 0;
            if (dt == RAD_BF16) bits = rad_f32_to_bf16(acc);
            else if (dt == RAD_F16) bits = rad_f32_to_f16(acc);
            else { std::memcpy(&bits, &acc, 4); }
            packed[(size_t)gu * (size_t)ne + (size_t)c] = bits;
        }
    }

    {
        std::lock_guard<std::mutex> lk(g.m);
        auto& sl = g.ep_comb[a->rank];
        sl.packed = std::move(packed);
        for (int r = 0; r < world; ++r) {
            sl.recv_n_u[r]    = meta[r];
            sl.recv_base_u[r] = meta[8 + r];
        }
    }
    if (!barrier(g)) return RAD_E_DEVICE;

    if (local_M > 0 && y) {
        const int my = a->rank;
        for (int32_t t = 0; t < local_M; ++t) {
            float gate = 1.0f;
            if (shared && sgate) {
                const float v0 = ld_dt(sgate->dtype, sgate->data, offlin(sgate, t));
                gate = sig ? (1.0f / (1.0f + std::exp(-v0))) : v0;
            }
            for (int64_t c = 0; c < ne; ++c) {
                float acc = 0.0f;
                for (int p = 0; p < world; ++p) {
                    const int32_t u = m_tok_u[(int64_t)t * world + p];
                    if (u < 0) continue;
                    const auto& psl = g.ep_comb[p];
                    const int32_t gu = psl.recv_base_u[my] + u;
                    const uint32_t bits = psl.packed[(size_t)gu * (size_t)ne + (size_t)c];
                    float v = 0.0f;
                    if (dt == RAD_BF16) v = rad_bf16_to_f32((uint16_t)bits);
                    else if (dt == RAD_F16) v = rad_f16_to_f32((uint16_t)bits);
                    else std::memcpy(&v, &bits, 4);
                    acc += v;
                }
                if (shared) {
                    const uint16_t sh_u16 = (y->dtype == RAD_BF16) ? rad_f32_to_bf16(
                        ld_dt(shared->dtype, shared->data, offlin(shared, (int64_t)t * ne + c)) * gate) : 0;
                    const float sh_v = (y->dtype == RAD_BF16)
                        ? rad_bf16_to_f32(sh_u16)
                        : ld_dt(shared->dtype, shared->data, offlin(shared, (int64_t)t * ne + c)) * gate;
                    const float r_v = (y->dtype == RAD_BF16) ? rad_bf16_to_f32(rad_f32_to_bf16(acc)) : acc;
                    stt(y, offlin(y, (int64_t)t * ne + c), r_v + sh_v);
                } else {
                    stt(y, offlin(y, (int64_t)t * ne + c), acc);
                }
            }
        }
    }

    if (!barrier(g)) return RAD_E_DEVICE;
    return RAD_OK;
}

/* ------------------------------------------------------------------ p2p_send / p2p_recv
 *
 * A pipeline stage's handoff on the host backend. The two ends are a communicator of two keyed by
 * `tp_group` (the engine gives each stage link its own): the sender (rank 0) copies its rows into
 * one of two landing slots and the receiver (rank 1) copies them out, in launch order. Two slots,
 * as libr4d keeps on the card, so a sender may run one handoff ahead of its receiver; a third
 * waits for the receiver to free the oldest. Bytes only: the rows arrive bit for bit. */
namespace {
struct P2pLink {
    std::mutex              m;
    std::condition_variable cv;
    std::deque<std::vector<char>> full;   /* landed, not yet received, oldest first */
};
P2pLink& p2p_link(long long key) {
    static std::mutex mu;
    static std::map<long long, std::unique_ptr<P2pLink>> links;
    std::lock_guard<std::mutex> lk(mu);
    std::unique_ptr<P2pLink>& p = links[key];
    if (!p) p = std::make_unique<P2pLink>();
    return *p;
}
int64_t p2p_bytes(const RadArgs* a, const RadTensor* t) {
    /* The view's rows: a ranged param arrives as its bucket's bound (r4d_p2p.hip). */
    int64_t M = p_int(a, "M", t->rank > 0 ? t->shape[0] : 0);
    if (t->rank > 0 && t->shape[0] > 0 && t->shape[0] < M) M = t->shape[0];
    const int64_t n = p_int(a, "n", t->rank > 1 ? t->shape[1] : 0);
    const int64_t esz = rad_dtype_bytes(t->dtype, 1);
    if (M < 0 || n <= 0 || esz <= 0 || M * n > numel(t)) return -1;
    return M * n * esz;
}
}  // namespace

int ref_p2p_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    long long key = 0;
    for (int i = 0; i < n_p; ++i)
        if (p[i].key && std::strcmp(p[i].key, "tp_group") == 0 && p[i].kind == RAD_P_INT)
            key = p[i].ival;
    if (world_size != 2 || rank < 0 || rank > 1) return RAD_E_INVAL;
    if (out) *out = &p2p_link(key);
    return RAD_OK;
}
void ref_p2p_fini(void*) {}

int ref_p2p_send(const RadArgs* a, RadStream) {
    if (!have(a, 1) || !a->instance) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    if (!rad_tensor_is_contiguous(x)) return RAD_E_STRIDE;
    const int64_t bytes = p2p_bytes(a, x);
    if (bytes < 0) return RAD_E_SHAPE;
    P2pLink& l = *static_cast<P2pLink*>(a->instance);
    std::unique_lock<std::mutex> lk(l.m);
    if (!l.cv.wait_for(lk, std::chrono::milliseconds(g_timeout_ms.load()),
                       [&] { return l.full.size() < 2; }))
        return RAD_E_DEVICE;
    l.full.emplace_back((const char*)x->data, (const char*)x->data + bytes);
    l.cv.notify_all();
    return RAD_OK;
}

int ref_p2p_recv(const RadArgs* a, RadStream) {
    if (!have(a, 1) || !a->instance) return RAD_E_INVAL;
    const RadTensor* y = &a->t[0];
    if (!rad_tensor_is_contiguous(y)) return RAD_E_STRIDE;
    const int64_t bytes = p2p_bytes(a, y);
    if (bytes < 0) return RAD_E_SHAPE;
    P2pLink& l = *static_cast<P2pLink*>(a->instance);
    std::unique_lock<std::mutex> lk(l.m);
    if (!l.cv.wait_for(lk, std::chrono::milliseconds(g_timeout_ms.load()),
                       [&] { return !l.full.empty(); }))
        return RAD_E_DEVICE;
    std::vector<char> v = std::move(l.full.front());
    l.full.pop_front();
    l.cv.notify_all();
    lk.unlock();
    if ((int64_t)v.size() != bytes) return RAD_E_SHAPE;   /* the two ends disagree on the rows */
    std::memcpy(y->data, v.data(), (size_t)bytes);
    return RAD_OK;
}
