/* r4d_attn_qsa_pair_fp8.hip -- Zero-LDS multi-row sparse QSA prefill fast path with fused
 * sigmoid output gate, 128-wide FWHT, and symmetric int8 quantisation (attn_paged_gate_had_quant)
 * for RDNA 4 (gfx12xx): head_dim=256, gqa in {4, 8}, block_size=4, q_len=1, kv_dtype=fp8_e4m3,
 * group=128.
 *
 * Mirrors r4d_attn_qsa_pair_i8.hip for the E4M3 cache (512 B/row: 256 B K, 256 B V, no scales):
 *   - gqa=8 (TP1/TP2): BQ=2 (2 query rows x 8 GQA heads = 16 Q rows/wave32).
 *   - gqa=4 (TP4):     BQ=4 (4 query rows x 4 GQA heads = 16 Q rows/wave32).
 *   - Zero-LDS K/V path: K widens with hardware cvt_pk_f32_fp8 + cvt_pkrtz (zero perms, zero
 *     scales); V uses 8x global_load_tr_b128 unpacked directly with cvt_pk_f32_fp8 + cvt_pkrtz
 *     (zero perms, zero per-block scales, zero readlanes).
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
constexpr int kRowBytes    = 2 * kHeadDim;   /* 512 B: 256 E4M3 K, 256 E4M3 V */
constexpr int kGqGroup     = 128;
constexpr int kPairMinSeqs = 32;
constexpr int kPairWaves   = 4;
constexpr float kLog2E     = 1.4426950408889634f;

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

/* Unpack a load_tr_b128 result on E4M3 V bytes and accumulate even then odd fragments
 * directly, keeping peak VGPRs low (zero spills). Uses hardware cvt_pk_f32_fp8 + cvt_pkrtz
 * (zero v_perm_b32, zero scales). */
__device__ __forceinline__ void pv_vtr_fp8(v8s tr, v8hf pf, v8f& a_even, v8f& a_odd) {
    union { v8s v; uint32_t w[4]; } u;
    u.v = tr;
    {
        uint32_t we[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int x = (int)u.w[q];
            const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(x, false);
            const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(x, true);
            we[q] = DT16<1>::pk(lo[0], hi[0]);
        }
        a_even = DT16<1>::wmma(DT16<1>::mk(make_uint2(we[0], we[1]), make_uint2(we[2], we[3])), pf, a_even);
    }
    {
        uint32_t wo[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int x = (int)u.w[q];
            const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(x, false);
            const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(x, true);
            wo[q] = DT16<1>::pk(lo[1], hi[1]);
        }
        a_odd = DT16<1>::wmma(DT16<1>::mk(make_uint2(wo[0], wo[1]), make_uint2(wo[2], wo[3])), pf, a_odd);
    }
}

/* Exact sigmoid gate matching libr4d's r4d_gq_gate (gate_had_quant_i8g). */
__device__ __forceinline__ uint16_t qsa_gq_gate(uint16_t gb, uint16_t xb) {
    const float gv = bf16_to_f32(gb);
    const uint16_t ab = f32_to_bf16(1.0f / (1.0f + expf(-gv)));
    return f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xb));
}

__device__ __forceinline__ void qsa_step_16keys_fp8(
    const uint8_t* __restrict__ kv_head, long kv_block_stride, int n_blocks,
    const int (&blk_id)[4], uint32_t my_mask,
    float mul, float vdesc,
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

    auto pick_blk = [&](int idx) -> int {
        const int lo = (idx & 1) ? s1 : s0;
        const int hi = (idx & 1) ? s3 : s2;
        return (idx & 2) ? hi : lo;
    };

    const uint8_t* kptr = kv_head + (size_t)pick_blk(c >> 2) * kv_block_stride
                        + (size_t)(c & 3) * kRowBytes;

    /* QK: 2-ahead E4M3 prefetch in registers -> hardware fp8->f16 -> 16x16x16 f16 WMMA. */
    v8f s = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre[2];
    k_pre[0] = *(const uint2*)(kptr + 8 * h);
    k_pre[1] = *(const uint2*)(kptr + 16 + 8 * h);

#pragma unroll
    for (int g = 0; g < 16; g += 2) {
        uint2 k_nxt[2];
        if (g + 2 < 16) {
            k_nxt[0] = *(const uint2*)(kptr + 16 * (g + 2) + 8 * h);
            k_nxt[1] = *(const uint2*)(kptr + 16 * (g + 3) + 8 * h);
        }
        v8hf kb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t w4[4];
            fp8x8_to_16x4w<DT16<1>>(k_pre[j], w4);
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

    const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
    float sc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e)
        sc[e] = ((half_mask >> e) & 1u) ? (s[e] * mul) : -INFINITY;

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

    float pv[8];
    float lsum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok = ((half_mask >> e) & 1u) != 0u;
        const float p = ok ? ex2(sc[e] - m_ref) : 0.0f;
        lsum += p;
        pv[e] = ok ? (p * vdesc) : 0.0f;
    }
    l_i += lsum;

    uint32_t pw[4];
#pragma unroll
    for (int e = 0; e < 8; e += 2) pw[e >> 1] = DT16<1>::pk(pv[e], pv[e + 1]);
    const v8hf pf = DT16<1>::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

    /* PV: 8x load_tr_b128 directly from global E4M3 V cache (ZERO LDS, ZERO perms). */
    const int v_key = 8 * h + (c & 7);
    const uint8_t* vptr = kv_head + (size_t)pick_blk(v_key >> 2) * kv_block_stride
                        + (size_t)(v_key & 3) * kRowBytes
                        + kHeadDim + ((c & 8) ? 16 : 0);

    v8s tr0 = load_tr_b128(vptr);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        v8s tr_cur = tr0;
        if (p + 1 < 8) tr0 = load_tr_b128(vptr + 32 * (p + 1));
        sched_barrier();
        pv_vtr_fp8(tr_cur, pf, acc[2 * p + 0], acc[2 * p + 1]);
    }
}

__device__ __forceinline__ void qsa_pair_epilogue_fp8(
    const QsaAttnArgs& a, const v8f (&acc)[16], float l_i,
    int tok, int qhead, bool valid_row, int h)
{
    const float l_tot = l_i + swap16(l_i);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const size_t job  = (size_t)tok * a.q_heads + qhead;

#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const int d0 = grp * 128;
        float v[4][16];

#pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const int d_sub = d0 + 32 * pr + 16 * h;
            uint16_t gw[16];
            if (valid_row) {
                const uint16_t* gp = a.gate + job * a.g_ld + d_sub;
                *(uint4*)(gw + 0) = *(const uint4*)(gp + 0);
                *(uint4*)(gw + 8) = *(const uint4*)(gp + 8);
            } else {
#pragma unroll
                for (int k = 0; k < 16; ++k) gw[k] = 0;
            }

            uint16_t ow[16];
            const v8f ae = acc[grp * 8 + 2 * pr + 0];
            const v8f ao = acc[grp * 8 + 2 * pr + 1];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t be = f32_to_bf16(ae[e] * inv_l);
                const uint16_t bo = f32_to_bf16(ao[e] * inv_l);
                const uint16_t ge = qsa_gq_gate(gw[2 * e + 0], be);
                const uint16_t go = qsa_gq_gate(gw[2 * e + 1], bo);
                ow[2 * e + 0] = ge;
                ow[2 * e + 1] = go;
                v[pr][2 * e + 0] = bf16_to_f32(ge);
                v[pr][2 * e + 1] = bf16_to_f32(go);
            }
            if (valid_row) {
                uint16_t* op = a.out + job * kHeadDim + d_sub;
                *(uint4*)(op + 0) = *(const uint4*)(ow + 0);
                *(uint4*)(op + 8) = *(const uint4*)(ow + 8);
            }
        }

#pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
#pragma unroll
            for (int st = 1; st <= 8; st <<= 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = v[pr][j], x1 = v[pr][j + st];
                        v[pr][j]      = x0 + x1;
                        v[pr][j + st] = x0 - x1;
                    }
                }
            }
        }
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
#pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float o = r4d_xor_lane<16>(v[pr][k]);
                    v[pr][k] = __uint_as_float(__float_as_uint(v[pr][k]) ^ sm) + o;
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a1 = v[1][k];
            v[0][k] = a0 + a1; v[1][k] = a0 - a1;
            const float b0 = v[2][k], b1 = v[3][k];
            v[2][k] = b0 + b1; v[3][k] = b0 - b1;
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a2 = v[2][k];
            v[0][k] = a0 + a2; v[2][k] = a0 - a2;
            const float a1 = v[1][k], a3 = v[3][k];
            v[1][k] = a1 + a3; v[3][k] = a1 - a3;
        }

        float m = 0.0f;
#pragma unroll
        for (int pr = 0; pr < 4; ++pr)
#pragma unroll
            for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(v[pr][k]));
        m = fmaxf(m, r4d_xor_lane<16>(m));

        const float sc  = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;

        if (valid_row) {
            if (h == 0) a.q8_s[job * a.s_ld + grp] = sc;
#pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const int d_sub = d0 + 32 * pr + 16 * h;
                const uint32_t p0 = q8_pack4<true>(v[pr][0],  v[pr][1],  v[pr][2],  v[pr][3],  inv);
                const uint32_t p1 = q8_pack4<true>(v[pr][4],  v[pr][5],  v[pr][6],  v[pr][7],  inv);
                const uint32_t p2 = q8_pack4<true>(v[pr][8],  v[pr][9],  v[pr][10], v[pr][11], inv);
                const uint32_t p3 = q8_pack4<true>(v[pr][12], v[pr][13], v[pr][14], v[pr][15], inv);
                uint8_t* qp = a.q8 + job * a.q_ld + d_sub;
                *(uint2*)(qp + 0) = make_uint2(p0, p1);
                *(uint2*)(qp + 8) = make_uint2(p2, p3);
            }
        }
    }
}

__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_pair_ghq_fp8_kernel(const QsaAttnArgs a) {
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
        const float mul   = a.scale * kdesc * kLog2E;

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
            qsa_step_16keys_fp8(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                mul, vdesc, qf, acc, m_ref, l_i, c, h);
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
            qsa_step_16keys_fp8(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                mul, vdesc, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue_fp8(a, acc, l_i, tok, qhead, valid_row, h);
}

__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_quad_ghq_fp8_kernel(const QsaAttnArgs a) {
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
        const float mul   = a.scale * kdesc * kLog2E;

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
            qsa_step_16keys_fp8(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                mul, vdesc, qf, acc, m_ref, l_i, c, h);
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
            qsa_step_16keys_fp8(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                mul, vdesc, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue_fp8(a, acc, l_i, tok, qhead, valid_row, h);
}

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
    if (kv->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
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

extern "C" int r4d_try_attn_qsa_pair_ghq_fp8(const RadArgs* a, RadStream stream) {
    QsaAttnArgs r;
    const int rc = parse_qsa_args(a, &r);
    if (rc != RAD_OK) return RAD_E_UNSUPPORTED;
    if (r.num_seqs < kPairMinSeqs) return RAD_E_UNSUPPORTED;

    if (r.gqa == 4) {
        const unsigned quads = (unsigned)((r.num_seqs + 3) / 4);
        const unsigned gx    = (quads + kPairWaves - 1) / kPairWaves;
        hipLaunchKernelGGL(r4d_attn_qsa_quad_ghq_fp8_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    } else {
        const unsigned pairs = (unsigned)((r.num_seqs + 1) / 2);
        const unsigned gx    = (pairs + kPairWaves - 1) / kPairWaves;
        hipLaunchKernelGGL(r4d_attn_qsa_pair_ghq_fp8_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
