/* r4d_attn_qsa_pair_nvfp4.hip -- Zero-LDS multi-row sparse QSA prefill fast path with fused
 * sigmoid output gate, 128-wide FWHT, and symmetric int8 quantisation (attn_paged_gate_had_quant)
 * for RDNA 4 (gfx12xx): head_dim=256, gqa in {4, 8}, block_size=4, q_len=1, kv_dtype=nvfp4,
 * group=128.
 *
 * Mirrors r4d_attn_qsa_pair_i8.hip with the NVFP4 layout (abi/rad_kv_nvfp4.h: 288 B/row =
 * 128 B E2M1 K, 128 B E2M1 V, 16 B E4M3 K scales, 16 B E4M3 V scales):
 *   - gqa=8 (TP1/TP2): BQ=2 (2 query rows x 8 GQA heads = 16 Q rows/wave32).
 *   - gqa=4 (TP4):     BQ=4 (4 query rows x 4 GQA heads = 16 Q rows/wave32).
 *   - Zero-LDS K/V path: K loads 16 E4M3 scales in one uint4 and widens each 16-dim block to
 *     exact f16 via nvfp4x8_to_16x4w<DT16<1>>; V uses just 4x global_load_tr_b128 (each loads
 *     32 dims x 8 keys directly transposed) with E2M1 hi-byte gathers and packed f16 scaling.
 *   - Single-launch fused epilogue writes gated bf16 `out`, unnormalised 128-wide FWHT int8
 *     codes `q8`, and per-group f32 scales `q8_scale` directly from registers.
 *
 * Decode and low-batch calls (num_seqs < 32, or chained) fall through to
 * r4d_attn_paged_gqa8.hip unchanged.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

constexpr int kHeadDim     = 256;
constexpr int kGqa         = 8;
constexpr int kBlockSize   = 4;
constexpr int kRowBytes    = kHeadDim + kHeadDim / 8;  /* 288 B: 128 K, 128 V, 16 ks, 16 vs */
constexpr int kVOff        = kHeadDim / 2;             /* 128 */
constexpr int kKsOff       = kHeadDim;                 /* 256 */
constexpr int kVsOff       = kHeadDim + kHeadDim / 16; /* 272 */
constexpr int kGqGroup     = 128;
constexpr int kPairMinSeqs = 32;
constexpr int kPairWaves   = 4;                        /* 4 waves = 128 threads */
constexpr float kLog2E     = 1.4426950408889634f;
constexpr float kVBoost    = 128.0f;                   /* keeps p * 128 in normal f16 range */

struct QsaAttnArgs {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  bt;
    const int32_t*  seqused;
    const float*    k_descale;
    const float*    v_descale;
    uint16_t*       out;
    const uint16_t* gate;
    uint8_t*        q8;
    float*          q8_s;
    void*           scratch;
    long            kv_block_stride;
    long            kv_head_stride;
    int             n_blocks;
    int             num_seqs;
    int             q_heads;
    int             kv_heads;
    int             gqa;
    int             max_blocks;
    int             max_ctx;
    unsigned        g_ld;
    unsigned        q_ld;
    unsigned        s_ld;
    float           scale;
};

/* Unpack a load_tr_b128 result on NVFP4 V codes (16 B = 32 E2M1 dims per key, 8 keys) and
 * accumulate directly into acc[4*p + 0..3], keeping only one f16x8 fragment live at a time.
 *
 * After global_load_tr_b128 across 8 keys (v_key = 8*h + (c & 7)), lane (c, h) receives
 * 8 uint16_t halfwords in u.w[0..3]: halfword k (k=0..7) holds 4 consecutive dims
 * (64*p + 4*c + {0,1,2,3}) of key 8*h + k (nibbles 0,1 in lo byte; 2,3 in hi byte).
 * Every E2M1 level has a zero f16 lo byte, and E4M3fn * E2M1 is exact in f16. */
__device__ __forceinline__ void pv_vtr_nvfp4(
    v8s tr, const uint32_t (&vs_h2)[4], v8hf pf,
    v8f& a0, v8f& a1, v8f& a2, v8f& a3)
{
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    constexpr uint32_t HA = 0x3E3C3800u, HB = 0x46444240u;
    union { v8s v; uint32_t w[4]; } u;
    u.v = tr;
    auto do_frag = [&](int hi_nib, int hi_byte, v8f& acc) {
        uint32_t wf[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t x  = u.w[q];
            const uint32_t idx = hi_nib ? ((x >> 4) & 0x07070707u) : (x & 0x07070707u);
            const uint32_t sgn = hi_nib ? (x & 0x80808080u) : ((x << 4) & 0x80808080u);
            const uint32_t pH  = __builtin_amdgcn_perm(HB, HA, idx) ^ sgn;
            const uint32_t sel = hi_byte ? 0x030c010cu : 0x020c000cu;
            const uint32_t r   = __builtin_amdgcn_perm(0u, pH, sel);
            const h2 s         = __builtin_bit_cast(h2, vs_h2[q]);
            wf[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, r) * s);
        }
        acc = DT16<1>::wmma(DT16<1>::mk(make_uint2(wf[0], wf[1]), make_uint2(wf[2], wf[3])), pf, acc);
    };
    do_frag(0, 0, a0);
    do_frag(0, 1, a2);
    do_frag(1, 0, a1);
    do_frag(1, 1, a3);
}

/* Exact sigmoid gate matching libr4d's r4d_gq_gate (gate_had_quant_i8g). */
__device__ __forceinline__ uint16_t qsa_gq_gate(uint16_t gb, uint16_t xb) {
    const float gv = bf16_to_f32(gb);
    const uint16_t ab = f32_to_bf16(1.0f / (1.0f + expf(-gv)));
    return f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xb));
}

/* Guard uninitialized E4M3fn NaN bytes (0x7F / 0xFF) in masked tail slots. */
__device__ __forceinline__ uint32_t qsa_fp8_finite(uint32_t sb) {
    const uint32_t b = sb & 0xFFu;
    return ((b & 0x7Fu) == 0x7Fu) ? 0u : b;
}

/* Load one 16-key step (4 physical pages in blk_id[0..3], per-query validity mask my_mask)
 * and accumulate QK -> online softmax -> PV into acc[16], m_ref, l_i.
 * No LDS, no barriers. CheckTailNan=false skips per-byte NaN checks on complete 4-tok pages
 * (whose scales rad_kvn_block_scale saturates at 0x7E). */
template<bool CheckTailNan>
__device__ __forceinline__ void qsa_step_16keys_nvfp4(
    const uint8_t* __restrict__ kv_head, long kv_block_stride, int n_blocks,
    const int (&blk_id)[4], uint32_t my_mask,
    float mul, float vboost,
    const v8hf (&qf)[16], v8f (&acc)[16], float& m_ref, float& l_i,
    int c, int h)
{
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint32_t valid_blks = 0u;
    if (blk_id[0] >= 0 && blk_id[0] < n_blocks) { s0 = blk_id[0]; valid_blks |= 0x000Fu; }
    if (blk_id[1] >= 0 && blk_id[1] < n_blocks) { s1 = blk_id[1]; valid_blks |= 0x00F0u; }
    if (blk_id[2] >= 0 && blk_id[2] < n_blocks) { s2 = blk_id[2]; valid_blks |= 0x0F00u; }
    if (blk_id[3] >= 0 && blk_id[3] < n_blocks) { s3 = blk_id[3]; valid_blks |= 0xF000u; }
    my_mask &= valid_blks;

    /* Branchless 4-way select so LLVM never spills safe_blk[] to LDS/private memory. */
    auto pick_blk = [&](int idx) -> int {
        const int lo = (idx & 1) ? s1 : s0;
        const int hi = (idx & 1) ? s3 : s2;
        return (idx & 2) ? hi : lo;
    };

    /* Key pointer for QK and scales: lane (c, h) reads key c, dims 16*t + 8*h .. +7. */
    const uint8_t* kptr = kv_head + (size_t)pick_blk(c >> 2) * kv_block_stride
                        + (size_t)(c & 3) * kRowBytes;
    const bool ok_c = ((valid_blks >> c) & 1u) != 0u;

    /* Load all 16 E4M3 K scales of key c in one b128 load (V scales load after QK). */
    const uint4 ksc = ok_c ? *(const uint4*)(kptr + kKsOff) : make_uint4(0u, 0u, 0u, 0u);

    /* QK: 2-ahead E2M1 prefetch (32-bit each) -> exact scaled f16 unpack -> 16x16x16 f16 WMMA. */
    v8f s = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t k_pre[2];
    k_pre[0] = *(const uint32_t*)(kptr + 4 * h);
    k_pre[1] = *(const uint32_t*)(kptr + 8 + 4 * h);

    const uint32_t ksw[4] = { ksc.x, ksc.y, ksc.z, ksc.w };
#pragma unroll
    for (int g = 0; g < 16; g += 2) {
        uint32_t k_nxt[2];
        if (g + 2 < 16) {
            k_nxt[0] = *(const uint32_t*)(kptr + 8 * (g + 2) + 4 * h);
            k_nxt[1] = *(const uint32_t*)(kptr + 8 * (g + 3) + 4 * h);
        }
        v8hf kb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = g + j;
            const uint32_t sb = (ksw[t >> 2] >> (8 * (t & 3))) & 0xFFu;
            uint32_t w4[4];
            nvfp4x8_to_16x4w<DT16<1>>(k_pre[j], sb, w4);
            kb[j] = DT16<1>::mk(make_uint2(w4[0], w4[1]), make_uint2(w4[2], w4[3]));
        }
        sched_barrier();
        s = DT16<1>::wmma(kb[0], qf[g + 0], s);
        s = DT16<1>::wmma(kb[1], qf[g + 1], s);
        if (g + 2 < 16) {
            k_pre[0] = k_nxt[0];
            k_pre[1] = k_nxt[1];
        }
    }

    /* Issue V-scale load now (ksc is dead; latency hides under softmax + ex2). */
    const uint4 vsc = ok_c ? *(const uint4*)(kptr + kVsOff) : make_uint4(0u, 0u, 0u, 0u);

    /* Apply scale * k_descale * log2e and per-query validity mask (K block scales already in f16). */
    const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
    float sc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e)
        sc[e] = ((half_mask >> e) & 1u) ? (s[e] * mul) : -INFINITY;

    /* Online softmax (exact rescale whenever smax > m_ref so p_raw <= 1.0f always). */
    float smax = sc[0];
#pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, swap16(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        l_i *= alpha;
        m_ref = mnew;
    }

    /* Compute p_raw -> l_i, and fold vboost (128 * v_descale) into f16 P fragment for PV WMMA. */
    float pv[8];
    float lsum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok = ((half_mask >> e) & 1u) != 0u;
        const float p = ok ? ex2(sc[e] - m_ref) : 0.0f;
        lsum += p;
        pv[e] = ok ? (p * vboost) : 0.0f;
    }
    l_i += lsum;

    uint32_t pw[4];
#pragma unroll
    for (int e = 0; e < 8; e += 2) pw[e >> 1] = DT16<1>::pk(pv[e], pv[e + 1]);
    const v8hf pf = DT16<1>::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

    /* PV: 4x load_tr_b128 directly from global NVFP4 V cache (ZERO LDS).
     * Each p covers 64 dims: c<8 loads +0..+15 B (dims 0..31), c>=8 loads +16..+31 B (dims 32..63).
     * Lane (c, h) always belongs to 16-dim scale block t = 4*p + (c >> 2) across all 4 dims. */
    const int v_key = 8 * h + (c & 7);
    const uint8_t* vptr = kv_head + (size_t)pick_blk(v_key >> 2) * kv_block_stride
                        + (size_t)(v_key & 3) * kRowBytes
                        + kVOff + ((c & 8) ? 16 : 0);
    const uint32_t vsw[4] = { vsc.x, vsc.y, vsc.z, vsc.w };
    const uint32_t bsh = (uint32_t)(c >> 2) * 8u;

    v8s tr0 = load_tr_b128(vptr);
    v8s tr1 = load_tr_b128(vptr + 32);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 4) {
            if (p & 1) tr1 = load_tr_b128(vptr + 32 * (p + 2));
            else       tr0 = load_tr_b128(vptr + 32 * (p + 2));
        }
        /* Broadcast the 16 keys' packed E4M3 V-scale words into SGPRs (no ds_bpermute/LDS). */
        const int vw = (int)vsw[p];
        uint32_t vs_h2[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t lo0 = (uint32_t)__builtin_amdgcn_readlane(vw, 2 * q + 0);
            const uint32_t hi0 = (uint32_t)__builtin_amdgcn_readlane(vw, 8 + 2 * q + 0);
            const uint32_t lo1 = (uint32_t)__builtin_amdgcn_readlane(vw, 2 * q + 1);
            const uint32_t hi1 = (uint32_t)__builtin_amdgcn_readlane(vw, 8 + 2 * q + 1);
            const uint32_t w0  = (h ? hi0 : lo0) >> bsh;
            const uint32_t w1  = (h ? hi1 : lo1) >> bsh;
            const uint32_t sb0 = CheckTailNan ? qsa_fp8_finite(w0) : (w0 & 0xFFu);
            const uint32_t sb1 = CheckTailNan ? qsa_fp8_finite(w1) : (w1 & 0xFFu);
            vs_h2[q] = DT16<1>::pk(__builtin_amdgcn_cvt_f32_fp8(sb0, 0),
                                   __builtin_amdgcn_cvt_f32_fp8(sb1, 0));
        }
        pv_vtr_nvfp4(tr_cur, vs_h2, pf,
                     acc[4 * p + 0], acc[4 * p + 1], acc[4 * p + 2], acc[4 * p + 3]);
    }
}

/* Fused epilogue on the NVFP4 WMMA register layout:
 * acc[4*p + d][e] holds dim 64*p + 32*h + 4*e + d.
 * Applies inv_l, sigmoid gate, writes bf16 out, runs unnormalized 128-wide FWHT in registers
 * (only 1 cross-lane swap16 stage at stride 32), computes group scale, and writes int8 q8 + q8_s. */
__device__ __forceinline__ void qsa_pair_epilogue_nvfp4(
    const QsaAttnArgs& a, const v8f (&acc)[16], float l_i,
    int tok, int qhead, bool valid_row, int h)
{
    const float l_tot = l_i + swap16(l_i);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / (kVBoost * l_tot)) : 0.0f;
    const size_t job  = (size_t)tok * a.q_heads + qhead;

#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const int d0 = grp * 128;
        float v[4][16];

        /* 1. Normalize, round to bf16, apply sigmoid gate, store bf16 out (32-dim chunks). */
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            const int d_sub = d0 + 64 * pr + 32 * h;
            uint16_t gw[32];
            if (valid_row) {
                const uint16_t* gp = a.gate + job * a.g_ld + d_sub;
                *(uint4*)(gw + 0)  = *(const uint4*)(gp + 0);
                *(uint4*)(gw + 8)  = *(const uint4*)(gp + 8);
                *(uint4*)(gw + 16) = *(const uint4*)(gp + 16);
                *(uint4*)(gw + 24) = *(const uint4*)(gp + 24);
            } else {
#pragma unroll
                for (int k = 0; k < 32; ++k) gw[k] = 0;
            }

            uint16_t ow[32];
            const int base_acc = grp * 8 + pr * 4;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int vh = 2 * pr + (e >> 2);
                const int vo = (e & 3) * 4;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const uint16_t bv = f32_to_bf16(acc[base_acc + d][e] * inv_l);
                    const uint16_t gv = qsa_gq_gate(gw[4 * e + d], bv);
                    ow[4 * e + d]     = gv;
                    v[vh][vo + d]     = bf16_to_f32(gv);
                }
            }
            if (valid_row) {
                uint16_t* op = a.out + job * kHeadDim + d_sub;
                *(uint4*)(op + 0)  = *(const uint4*)(ow + 0);
                *(uint4*)(op + 8)  = *(const uint4*)(ow + 8);
                *(uint4*)(op + 16) = *(const uint4*)(ow + 16);
                *(uint4*)(op + 24) = *(const uint4*)(ow + 24);
            }
        }

        /* 2. Exact unnormalized 128-wide FWHT across dims d0..d0+127.
         *    v[0]: +0..15, v[1]: +16..31, v[2]: +64..79, v[3]: +80..95 (shifted +32 for h=1). */
        /* Stages 1, 2, 4, 8: local within each v[r][0..15]. */
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int st = 1; st <= 8; st <<= 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = v[r][j], x1 = v[r][j + st];
                        v[r][j]      = x0 + x1;
                        v[r][j + st] = x0 - x1;
                    }
                }
            }
        }
        /* Stage 16: local between v[0]<->v[1] and v[2]<->v[3]. */
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a1 = v[1][k];
            v[0][k] = a0 + a1; v[1][k] = a0 - a1;
            const float b0 = v[2][k], b1 = v[3][k];
            v[2][k] = b0 + b1; v[3][k] = b0 - b1;
        }
        /* Stage 32: cross-half butterfly between h=0 and h=1 (all 32 lanes unconditional). */
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float o = r4d_xor_lane<16>(v[r][k]);
                    v[r][k] = __uint_as_float(__float_as_uint(v[r][k]) ^ sm) + o;
                }
            }
        }
        /* Stage 64: local between v[0]<->v[2] and v[1]<->v[3]. */
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a2 = v[2][k];
            v[0][k] = a0 + a2; v[2][k] = a0 - a2;
            const float a1 = v[1][k], a3 = v[3][k];
            v[1][k] = a1 + a3; v[3][k] = a1 - a3;
        }

        /* 3. Group absmax across all 128 dims (local max + 1x swap16). */
        float m = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(v[r][k]));
        m = fmaxf(m, r4d_xor_lane<16>(m));

        const float sc  = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;

        /* 4. Store f32 scale (once per group) and coalesced 16-byte int8 codes. */
        if (valid_row) {
            if (h == 0) a.q8_s[job * a.s_ld + grp] = sc;
#pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                const int d_sub = d0 + 64 * pr + 32 * h;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int r = 2 * pr + sub;
                    const uint32_t p0 = q8_pack4<true>(v[r][0],  v[r][1],  v[r][2],  v[r][3],  inv);
                    const uint32_t p1 = q8_pack4<true>(v[r][4],  v[r][5],  v[r][6],  v[r][7],  inv);
                    const uint32_t p2 = q8_pack4<true>(v[r][8],  v[r][9],  v[r][10], v[r][11], inv);
                    const uint32_t p3 = q8_pack4<true>(v[r][12], v[r][13], v[r][14], v[r][15], inv);
                    uint8_t* qp = a.q8 + job * a.q_ld + d_sub + 16 * sub;
                    *(uint2*)(qp + 0) = make_uint2(p0, p1);
                    *(uint2*)(qp + 8) = make_uint2(p2, p3);
                }
            }
        }
    }
}

/* ============================================================================
 * Kernel 1: Zero-LDS BQ=2 paired-row sparse QSA prefill kernel (gqa=8, num_seqs >= 32)
 * ============================================================================ */
__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_pair_ghq_nvfp4_kernel(const QsaAttnArgs a) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c     = lane & 15;
    const int h     = lane >> 4;
    const int kvh   = __builtin_amdgcn_readfirstlane((int)blockIdx.y);
    const int pair  = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kPairWaves + warp);
    const int r0    = 2 * pair;
    const int r1    = r0 + 1;
    if (r0 >= a.num_seqs) return;

    const bool has1 = (r1 < a.num_seqs);
    const int max_seq = a.max_blocks * kBlockSize;
    const int raw0  = __builtin_amdgcn_readfirstlane(a.seqused[r0]);
    const int raw1  = has1 ? __builtin_amdgcn_readfirstlane(a.seqused[r1]) : 0;
    const int ctx0  = raw0 < 0 ? 0 : (raw0 > max_seq ? max_seq : raw0);
    const int ctx1  = raw1 < 0 ? 0 : (raw1 > max_seq ? max_seq : raw1);

    const int qi    = c >> 3;
    const int hi    = c & 7;
    const int qhead = kvh * kGqa + hi;
    const int tok   = (qi == 0) ? r0 : (has1 ? r1 : r0);
    const bool valid_row = (qi == 0) ? true : has1;

    v8hf qf[16];
    {
        const uint16_t* qp = a.q + ((size_t)tok * a.q_heads + qhead) * kHeadDim;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            qf[t] = DT16<1>::mk(
                make_uint2(DT16<1>::from_bf16w(u.x), DT16<1>::from_bf16w(u.y)),
                make_uint2(DT16<1>::from_bf16w(u.z), DT16<1>::from_bf16w(u.w)));
        }
    }

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
        acc[dt] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    const int nb0   = (ctx0 > 0) ? (ctx0 >> 2) : 0;
    const int tail0 = (ctx0 > 0) ? (ctx0 & 3)  : 0;
    const int nb1   = (ctx1 > 0) ? (ctx1 >> 2) : 0;
    const int tail1 = (ctx1 > 0) ? (ctx1 & 3)  : 0;

    if (nb0 > 0 || nb1 > 0 || tail0 > 0 || tail1 > 0) {
        const int32_t* bt0 = a.bt + (size_t)r0 * a.max_blocks;
        const int32_t* bt1 = has1 ? (a.bt + (size_t)r1 * a.max_blocks) : bt0;
        const uint8_t* kv_head = a.kv + (size_t)kvh * a.kv_head_stride;

        const float kdesc = a.k_descale ? a.k_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float vdesc = a.v_descale ? a.v_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float mul    = a.scale * kdesc * kLog2E;
        const float vboost = kVBoost * vdesc;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = (lane < nb0) ? bt0[lane] : -1;
        int w1 = (lane < nb1) ? bt1[lane] : -2;
        while (i0 < nb0 || i1 < nb1) {
            if (i0 - base0 >= 16 && i0 < nb0) {
                base0 = i0;
                w0 = (base0 + lane < nb0) ? bt0[base0 + lane] : -1;
            }
            if (i1 - base1 >= 16 && i1 < nb1) {
                base1 = i1;
                w1 = (base1 + lane < nb1) ? bt1[base1 + lane] : -2;
            }
            int blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < nb0 && i1 < nb1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= (0xFu << (4 * b));
                        m1 |= (0xFu << (4 * b));
                        ++i0; ++i1;
                    } else {
                        const uint32_t hit1 = (uint32_t)__ballot(
                            lane > off1 && (base1 + lane) < nb1 && w1 == p0);
                        const uint32_t hit0 = (uint32_t)__ballot(
                            lane > off0 && (base0 + lane) < nb0 && w0 == p1);
                        const int d1 = hit1 ? (__ffs((int)hit1) - 1 - off1) : 64;
                        const int d0 = hit0 ? (__ffs((int)hit0) - 1 - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= (0xFu << (4 * b));
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= (0xFu << (4 * b));
                            ++i0;
                        }
                    }
                } else if (i0 < nb0) {
                    blk_id[b] = __builtin_amdgcn_readlane(w0, i0 - base0);
                    m0 |= (0xFu << (4 * b));
                    ++i0;
                } else if (i1 < nb1) {
                    blk_id[b] = __builtin_amdgcn_readlane(w1, i1 - base1);
                    m1 |= (0xFu << (4 * b));
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0) ? m0 : m1;
            qsa_step_16keys_nvfp4<false>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                         mul, vboost, qf, acc, m_ref, l_i, c, h);
        }

        if (tail0 > 0 || tail1 > 0) {
            int blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            if (tail0 > 0 && tail1 > 0) {
                const int tp0 = bt0[nb0];
                const int tp1 = bt1[nb1];
                if (tp0 == tp1) {
                    blk_id[0] = tp0; blk_id[1] = tp0; blk_id[2] = tp0; blk_id[3] = tp0;
                    m0 = (1u << tail0) - 1u;
                    m1 = (1u << tail1) - 1u;
                } else {
                    blk_id[0] = tp0; blk_id[1] = tp1; blk_id[2] = tp0; blk_id[3] = tp0;
                    m0 = (1u << tail0) - 1u;
                    m1 = ((1u << tail1) - 1u) << 4;
                }
            } else if (tail0 > 0) {
                const int tp0 = bt0[nb0];
                blk_id[0] = tp0; blk_id[1] = tp0; blk_id[2] = tp0; blk_id[3] = tp0;
                m0 = (1u << tail0) - 1u;
            } else {
                const int tp1 = bt1[nb1];
                blk_id[0] = tp1; blk_id[1] = tp1; blk_id[2] = tp1; blk_id[3] = tp1;
                m1 = (1u << tail1) - 1u;
            }
            const uint32_t my_mask = (qi == 0) ? m0 : m1;
            qsa_step_16keys_nvfp4<true>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                        mul, vboost, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue_nvfp4(a, acc, l_i, tok, qhead, valid_row, h);
}

/* ============================================================================
 * Kernel 1b: Zero-LDS BQ=4 quad-row sparse QSA prefill kernel (gqa=4, num_seqs >= 32)
 * ============================================================================ */
__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_quad_ghq_nvfp4_kernel(const QsaAttnArgs a) {
    constexpr int kGqa4 = 4;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c     = lane & 15;
    const int h     = lane >> 4;
    const int kvh   = __builtin_amdgcn_readfirstlane((int)blockIdx.y);
    const int quad  = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kPairWaves + warp);
    const int r0    = 4 * quad;
    if (r0 >= a.num_seqs) return;

    const int rem_seqs = a.num_seqs - r0;
    const bool has1 = (rem_seqs > 1);
    const bool has2 = (rem_seqs > 2);
    const bool has3 = (rem_seqs > 3);
    const int max_seq = a.max_blocks * kBlockSize;
    const int raw0  = __builtin_amdgcn_readfirstlane(a.seqused[r0]);
    const int raw1  = has1 ? __builtin_amdgcn_readfirstlane(a.seqused[r0 + 1]) : 0;
    const int raw2  = has2 ? __builtin_amdgcn_readfirstlane(a.seqused[r0 + 2]) : 0;
    const int raw3  = has3 ? __builtin_amdgcn_readfirstlane(a.seqused[r0 + 3]) : 0;
    const int ctx0  = raw0 < 0 ? 0 : (raw0 > max_seq ? max_seq : raw0);
    const int ctx1  = raw1 < 0 ? 0 : (raw1 > max_seq ? max_seq : raw1);
    const int ctx2  = raw2 < 0 ? 0 : (raw2 > max_seq ? max_seq : raw2);
    const int ctx3  = raw3 < 0 ? 0 : (raw3 > max_seq ? max_seq : raw3);

    const int qi    = c >> 2;
    const int hi    = c & 3;
    const int qhead = kvh * kGqa4 + hi;
    const bool valid_row = (qi < rem_seqs);
    const int tok   = valid_row ? (r0 + qi) : r0;

    v8hf qf[16];
    {
        const uint16_t* qp = a.q + ((size_t)tok * a.q_heads + qhead) * kHeadDim;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            qf[t] = DT16<1>::mk(
                make_uint2(DT16<1>::from_bf16w(u.x), DT16<1>::from_bf16w(u.y)),
                make_uint2(DT16<1>::from_bf16w(u.z), DT16<1>::from_bf16w(u.w)));
        }
    }

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
        acc[dt] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    const int nb0   = (ctx0 > 0) ? (ctx0 >> 2) : 0;
    const int tail0 = (ctx0 > 0) ? (ctx0 & 3)  : 0;
    const int nb1   = (ctx1 > 0) ? (ctx1 >> 2) : 0;
    const int tail1 = (ctx1 > 0) ? (ctx1 & 3)  : 0;
    const int nb2   = (ctx2 > 0) ? (ctx2 >> 2) : 0;
    const int tail2 = (ctx2 > 0) ? (ctx2 & 3)  : 0;
    const int nb3   = (ctx3 > 0) ? (ctx3 >> 2) : 0;
    const int tail3 = (ctx3 > 0) ? (ctx3 & 3)  : 0;

    if (nb0 > 0 || nb1 > 0 || nb2 > 0 || nb3 > 0 ||
        tail0 > 0 || tail1 > 0 || tail2 > 0 || tail3 > 0) {
        const int32_t* bt0 = a.bt + (size_t)r0 * a.max_blocks;
        const int32_t* bt1 = has1 ? (a.bt + (size_t)(r0 + 1) * a.max_blocks) : bt0;
        const int32_t* bt2 = has2 ? (a.bt + (size_t)(r0 + 2) * a.max_blocks) : bt0;
        const int32_t* bt3 = has3 ? (a.bt + (size_t)(r0 + 3) * a.max_blocks) : bt0;
        const uint8_t* kv_head = a.kv + (size_t)kvh * a.kv_head_stride;

        const float kdesc = a.k_descale ? a.k_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float vdesc = a.v_descale ? a.v_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float mul    = a.scale * kdesc * kLog2E;
        const float vboost = kVBoost * vdesc;

        int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        int base0 = 0, base1 = 0, base2 = 0, base3 = 0;
        int w0 = (lane < nb0) ? bt0[lane] : -1;
        int w1 = (lane < nb1) ? bt1[lane] : -2;
        int w2 = (lane < nb2) ? bt2[lane] : -3;
        int w3 = (lane < nb3) ? bt3[lane] : -4;

        while (i0 < nb0 || i1 < nb1 || i2 < nb2 || i3 < nb3) {
            if (i0 - base0 >= 16 && i0 < nb0) {
                base0 = i0;
                w0 = (base0 + lane < nb0) ? bt0[base0 + lane] : -1;
            }
            if (i1 - base1 >= 16 && i1 < nb1) {
                base1 = i1;
                w1 = (base1 + lane < nb1) ? bt1[base1 + lane] : -2;
            }
            if (i2 - base2 >= 16 && i2 < nb2) {
                base2 = i2;
                w2 = (base2 + lane < nb2) ? bt2[base2 + lane] : -3;
            }
            if (i3 - base3 >= 16 && i3 < nb3) {
                base3 = i3;
                w3 = (base3 + lane < nb3) ? bt3[base3 + lane] : -4;
            }

            int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
#pragma nounroll
            for (int b = 0; b < 4; ++b) {
                const bool a0 = (i0 < nb0);
                const bool a1 = (i1 < nb1);
                const bool a2 = (i2 < nb2);
                const bool a3 = (i3 < nb3);
                int chosen = b0;
                if (a0 || a1 || a2 || a3) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int off2 = i2 - base2;
                    const int off3 = i3 - base3;
                    const int p0 = a0 ? __builtin_amdgcn_readlane(w0, off0) : -1;
                    const int p1 = a1 ? __builtin_amdgcn_readlane(w1, off1) : -2;
                    const int p2 = a2 ? __builtin_amdgcn_readlane(w2, off2) : -3;
                    const int p3 = a3 ? __builtin_amdgcn_readlane(w3, off3) : -4;
                    const uint32_t mb = 0xFu << (4 * b);

                    if (a0 && a1 && a2 && a3 && p0 == p1 && p0 == p2 && p0 == p3) {
                        chosen = p0;
                        m0 |= mb; m1 |= mb; m2 |= mb; m3 |= mb;
                        ++i0; ++i1; ++i2; ++i3;
                    } else {
                        const int cnt0 = a0 ? (1 + (a1 && p1 == p0) + (a2 && p2 == p0) + (a3 && p3 == p0)) : 0;
                        const int cnt1 = (a1 && (!a0 || p1 != p0)) ? (1 + (a2 && p2 == p1) + (a3 && p3 == p1)) : 0;
                        const int cnt2 = (a2 && (!a0 || p2 != p0) && (!a1 || p2 != p1)) ? (1 + (a3 && p3 == p2)) : 0;
                        const int cnt3 = (a3 && (!a0 || p3 != p0) && (!a1 || p3 != p1) && (!a2 || p3 != p2)) ? 1 : 0;
                        const int n_uniq = (cnt0 > 0) + (cnt1 > 0) + (cnt2 > 0) + (cnt3 > 0);

                        if (n_uniq == 1) {
                            chosen = (cnt0 > 0) ? p0 : (cnt1 > 0) ? p1 : (cnt2 > 0) ? p2 : p3;
                        } else {
                            auto is_blocked = [&](int cand) -> bool {
                                const bool hit =
                                    (a0 && p0 != cand && lane > off0 && (base0 + lane) < nb0 && w0 == cand) ||
                                    (a1 && p1 != cand && lane > off1 && (base1 + lane) < nb1 && w1 == cand) ||
                                    (a2 && p2 != cand && lane > off2 && (base2 + lane) < nb2 && w2 == cand) ||
                                    (a3 && p3 != cand && lane > off3 && (base3 + lane) < nb3 && w3 == cand);
                                return __ballot(hit) != 0;
                            };
                            bool found = false;
                            if (!found && cnt0 == 1 && !is_blocked(p0)) { chosen = p0; found = true; }
                            if (!found && cnt1 == 1 && !is_blocked(p1)) { chosen = p1; found = true; }
                            if (!found && cnt2 == 1 && !is_blocked(p2)) { chosen = p2; found = true; }
                            if (!found && cnt3 == 1 && !is_blocked(p3)) { chosen = p3; found = true; }
                            if (!found && cnt0 > 1  && !is_blocked(p0)) { chosen = p0; found = true; }
                            if (!found && cnt1 > 1  && !is_blocked(p1)) { chosen = p1; found = true; }
                            if (!found && cnt2 > 1  && !is_blocked(p2)) { chosen = p2; found = true; }
                            if (!found) {
                                int best_idx = 0x7fffffff;
                                if (a0 && i0 < best_idx) { best_idx = i0; chosen = p0; }
                                if (a1 && i1 < best_idx) { best_idx = i1; chosen = p1; }
                                if (a2 && i2 < best_idx) { best_idx = i2; chosen = p2; }
                                if (a3 && i3 < best_idx) { best_idx = i3; chosen = p3; }
                            }
                        }
                        if (a0 && p0 == chosen) { m0 |= mb; ++i0; }
                        if (a1 && p1 == chosen) { m1 |= mb; ++i1; }
                        if (a2 && p2 == chosen) { m2 |= mb; ++i2; }
                        if (a3 && p3 == chosen) { m3 |= mb; ++i3; }
                    }
                }
                if (b == 0)      b0 = chosen;
                else if (b == 1) b1 = chosen;
                else if (b == 2) b2 = chosen;
                else             b3 = chosen;
            }
            const int blk_id[4] = { b0, b1, b2, b3 };

            const uint32_t my_mask = (qi == 0) ? m0 : (qi == 1) ? m1 : (qi == 2) ? m2 : m3;
            qsa_step_16keys_nvfp4<false>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                         mul, vboost, qf, acc, m_ref, l_i, c, h);
        }

        if (tail0 > 0 || tail1 > 0 || tail2 > 0 || tail3 > 0) {
            int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            int u_cnt = 0;
            uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
            auto add_tail = [&](int tail, const int32_t* bt, int nb, uint32_t& mq) {
                if (tail <= 0) return;
                const int tp = __builtin_amdgcn_readfirstlane(bt[nb]);
                int slot;
                if (u_cnt > 0 && b0 == tp)      slot = 0;
                else if (u_cnt > 1 && b1 == tp) slot = 1;
                else if (u_cnt > 2 && b2 == tp) slot = 2;
                else if (u_cnt > 3 && b3 == tp) slot = 3;
                else {
                    slot = u_cnt++;
                    if (slot == 0)      b0 = tp;
                    else if (slot == 1) b1 = tp;
                    else if (slot == 2) b2 = tp;
                    else                b3 = tp;
                }
                mq = ((1u << tail) - 1u) << (4 * slot);
            };
            add_tail(tail0, bt0, nb0, m0);
            add_tail(tail1, bt1, nb1, m1);
            add_tail(tail2, bt2, nb2, m2);
            add_tail(tail3, bt3, nb3, m3);
            const int blk_id[4] = {
                b0,
                (u_cnt > 1) ? b1 : b0,
                (u_cnt > 2) ? b2 : b0,
                (u_cnt > 3) ? b3 : b0,
            };
            const uint32_t my_mask = (qi == 0) ? m0 : (qi == 1) ? m1 : (qi == 2) ? m2 : m3;
            qsa_step_16keys_nvfp4<true>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                        mul, vboost, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue_nvfp4(a, acc, l_i, tok, qhead, valid_row, h);
}

/* ============================================================================
 * Host ABI parsing
 * ============================================================================ */
enum {
    AP_Q = 0, AP_KV, AP_BT, AP_SEQ, AP_KDS, AP_VDS, AP_CU, AP_OUT,
    AP_GQ_G, AP_GQ_Q, AP_GQ_S
};

static long long gq_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r4d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

static int parse_qsa_args(const RadArgs* a, QsaAttnArgs* out) {
    const RadTensor* q   = r4d_opt(a, AP_Q);
    const RadTensor* kv  = r4d_opt(a, AP_KV);
    const RadTensor* bt  = r4d_opt(a, AP_BT);
    const RadTensor* su  = r4d_opt(a, AP_SEQ);
    const RadTensor* cu  = r4d_opt(a, AP_CU);
    const RadTensor* o   = r4d_opt(a, AP_OUT);
    const RadTensor* g   = r4d_opt(a, AP_GQ_G);
    const RadTensor* q8  = r4d_opt(a, AP_GQ_Q);
    const RadTensor* q8s = r4d_opt(a, AP_GQ_S);
    if (!q || !kv || !bt || !su || !o || !g || !q8 || !q8s) return RAD_E_INVAL;
    if (cu && cu->data) return RAD_E_UNSUPPORTED;

    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16 || g->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (kv->dtype != RAD_NVFP4) return RAD_E_DTYPE;
    if (q8->dtype != RAD_I8 || q8s->dtype != RAD_F32) return RAD_E_DTYPE;
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32) return RAD_E_DTYPE;

    const char* act = r4d_gets(a, "act");
    if (!act || std::strcmp(act, "sigmoid") != 0) return RAD_E_UNSUPPORTED;
    if (r4d_geti_or(a, "group", kGqGroup) != kGqGroup) return RAD_E_SHAPE;
    if (r4d_geti_or(a, "window", 0) != 0) return RAD_E_UNSUPPORTED;

    if (q->rank < 2 || o->rank < 2 || bt->rank != 2 || su->rank < 1 || kv->rank != 4)
        return RAD_E_SHAPE;

    const long long total_q  = q->shape[0];
    const long long num_seqs = bt->shape[0];
    if (num_seqs <= 0 || total_q != num_seqs) return RAD_E_SHAPE;
    if (r4d_numel(q) % (total_q * kHeadDim) != 0) return RAD_E_SHAPE;
    const long long q_heads  = r4d_numel(q) / (total_q * kHeadDim);
    const long long kv_heads = kv->shape[1];
    if (kv_heads <= 0 || q_heads <= 0 || (q_heads % kv_heads) != 0) return RAD_E_SHAPE;
    const long long gqa = q_heads / kv_heads;
    if (gqa != 4 && gqa != 8) return RAD_E_SHAPE;
    const long long gqa_p = r4d_geti_or(a, "gqa", 0);
    if (gqa_p > 0 && gqa_p != gqa) return RAD_E_SHAPE;
    if (kv->shape[0] <= 0 || kv->shape[0] > 0x7FFFFFFFLL) return RAD_E_SHAPE;
    if (kv->shape[2] != kBlockSize || kv->shape[3] != kRowBytes) return RAD_E_SHAPE;
    if (kv->stride[3] != 1 || kv->stride[2] != kRowBytes) return RAD_E_STRIDE;
    if (!r4d_contig(q) || !r4d_contig(o) || !r4d_contig(bt) || !r4d_contig(su))
        return RAD_E_STRIDE;
    if (o->shape[0] != total_q || r4d_numel(o) != total_q * q_heads * kHeadDim)
        return RAD_E_SHAPE;
    if (su->shape[0] != num_seqs) return RAD_E_SHAPE;

    const long long rows = total_q * q_heads;
    const long long nkb  = kHeadDim / kGqGroup;
    if (r4d_numel(g) < rows * kHeadDim || r4d_numel(q8) < rows * kHeadDim ||
        r4d_numel(q8s) < rows * nkb)
        return RAD_E_SHAPE;

    const long long gp = gq_row_pitch(g, kHeadDim);
    const long long qp = gq_row_pitch(q8, kHeadDim);
    const long long sp = gq_row_pitch(q8s, nkb);
    if (gp < 0 || qp < 0 || sp < 0) return RAD_E_STRIDE;

    if (!r4d_aligned(q->data, 16) || !r4d_aligned(o->data, 16) || !r4d_aligned(kv->data, 16))
        return RAD_E_ALIGN;
    if ((r4d_addr(g) & 15) || (gp % 8) || (r4d_addr(q8) & 7) || (qp % 8))
        return RAD_E_STRIDE;
    if ((kv->stride[0] & 15) || (kv->stride[1] & 15)) return RAD_E_STRIDE;

    const RadTensor* kds = r4d_opt(a, AP_KDS);
    const RadTensor* vds = r4d_opt(a, AP_VDS);
    if (kds && kds->data) {
        if (kds->dtype != RAD_F32) return RAD_E_DTYPE;
        if (!r4d_contig(kds)) return RAD_E_STRIDE;
        if (r4d_numel(kds) < num_seqs * kv_heads) return RAD_E_SHAPE;
    }
    if (vds && vds->data) {
        if (vds->dtype != RAD_F32) return RAD_E_DTYPE;
        if (!r4d_contig(vds)) return RAD_E_STRIDE;
        if (r4d_numel(vds) < num_seqs * kv_heads) return RAD_E_SHAPE;
    }

    std::memset(out, 0, sizeof(*out));
    out->q               = (const uint16_t*)q->data;
    out->kv              = (const uint8_t*)kv->data;
    out->bt              = (const int32_t*)bt->data;
    out->seqused         = (const int32_t*)su->data;
    out->k_descale       = (kds && kds->data) ? (const float*)kds->data : nullptr;
    out->v_descale       = (vds && vds->data) ? (const float*)vds->data : nullptr;
    out->out             = (uint16_t*)o->data;
    out->gate            = (const uint16_t*)r4d_addr(g);
    out->q8              = (uint8_t*)r4d_addr(q8);
    out->q8_s            = (float*)r4d_addr(q8s);
    out->scratch         = a->scratch;
    out->kv_block_stride = (long)kv->stride[0];
    out->kv_head_stride  = (long)kv->stride[1];
    out->n_blocks        = (int)kv->shape[0];
    out->num_seqs        = (int)num_seqs;
    out->q_heads         = (int)q_heads;
    out->kv_heads        = (int)kv_heads;
    out->gqa             = (int)gqa;
    out->max_blocks      = (int)bt->shape[1];
    const long long mc   = r4d_geti_or(a, "max_ctx", 0);
    out->max_ctx         = (int)(mc > 0 ? mc : (long long)out->max_blocks * kBlockSize);
    out->g_ld            = (unsigned)gp;
    out->q_ld            = (unsigned)qp;
    out->s_ld            = (unsigned)sp;
    out->scale           = (float)r4d_getf(a, "scale", 1.0 / std::sqrt((double)kHeadDim));
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_try_attn_qsa_pair_ghq_nvfp4(const RadArgs* a, RadStream stream) {
    QsaAttnArgs r;
    const int rc = parse_qsa_args(a, &r);
    if (rc != RAD_OK) return RAD_E_UNSUPPORTED;
    if (r.num_seqs < kPairMinSeqs) return RAD_E_UNSUPPORTED;

    if (r.gqa == 4) {
        const unsigned quads = (unsigned)((r.num_seqs + 3) / 4);
        const unsigned gx    = (quads + kPairWaves - 1) / kPairWaves;
        hipLaunchKernelGGL(r4d_attn_qsa_quad_ghq_nvfp4_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    } else {
        const unsigned pairs = (unsigned)((r.num_seqs + 1) / 2);
        const unsigned gx    = (pairs + kPairWaves - 1) / kPairWaves;
        hipLaunchKernelGGL(r4d_attn_qsa_pair_ghq_nvfp4_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
