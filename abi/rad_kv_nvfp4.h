#ifndef RAD_KV_NVFP4_H
#define RAD_KV_NVFP4_H

/* The NVFP4 KV cache (kv-cache-dtype nvfp4): per token and head, K then V, each as head_dim
 * FP4 codes packed two a byte (element 2j in bits 0-3 of byte j; bit 3 is the sign, bits 0-2
 * the magnitude index for 0, .5, 1, 1.5, 2, 3, 4, 6 -- OCP E2M1), followed by head_dim / 16
 * E4M3 block scales, one a 16-dim block. A value is its code's level times its block's scale
 * widened to f32. A row is head_dim + head_dim / 8 bytes (288 at head_dim 256): K codes at 0,
 * V codes at head_dim / 2, K's scales at head_dim, V's at head_dim + head_dim / 16. There is
 * no global scale and no rotation: the per-block E4M3 scales carry the range. Plain C,
 * host-and-device under HIP, so the store and every reader share this code. */
#include <stdint.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define RAD_KVN_HD __host__ __device__
#else
#define RAD_KVN_HD
#endif

static inline RAD_KVN_HD int64_t rad_kvn_row_bytes(int64_t head_dim) { return head_dim + head_dim / 8; }
static inline RAD_KVN_HD int64_t rad_kvn_voff(int64_t head_dim) { return head_dim / 2; }
static inline RAD_KVN_HD int64_t rad_kvn_ksoff(int64_t head_dim) { return head_dim; }
static inline RAD_KVN_HD int64_t rad_kvn_vsoff(int64_t head_dim) { return head_dim + head_dim / 16; }

/* An E2M1 code's level, signed. */
static inline RAD_KVN_HD float rad_kvn_level(uint32_t nib) {
    float mag;
    switch (nib & 7u) {
        case 0:  mag = 0.0f; break;
        case 1:  mag = 0.5f; break;
        case 2:  mag = 1.0f; break;
        case 3:  mag = 1.5f; break;
        case 4:  mag = 2.0f; break;
        case 5:  mag = 3.0f; break;
        case 6:  mag = 4.0f; break;
        default: mag = 6.0f; break;
    }
    return (nib & 8u) ? -mag : mag;
}

/* The block scale for a 16-dim block with absolute max amax: RN E4M3fn of amax / 6,
 * saturating at 448 (0x7e) -- FlashInfer's fp4 KV kernel with a unit global scale
 * (its quantize_fp16_to_e2m1_with_scaling: no bump-up above amax / 6, so a block's
 * largest element may saturate at code 6 after the E4M3 rounding). amax <= 0 (or NaN)
 * scales to 0. Positive finite amax only, which is all a block max can be. */
static inline RAD_KVN_HD uint32_t rad_kvn_f32_bits(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}
static inline RAD_KVN_HD uint8_t rad_kvn_block_scale(float amax) {
    if (!(amax > 0.0f)) return 0;
    const uint32_t a = rad_kvn_f32_bits(amax / 6.0f) & 0x7FFFFFFFu;
    if (a >= 0x43E00000u) return 0x7Eu;   /* at/over 448: saturate */
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7FFFFFu;
    if (e < -10) return 0;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint8_t)q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xFFFFFu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return 0x7Eu;
    return (uint8_t)(((uint32_t)ee << 3) | q);
}

/* The E2M1 code for v at the given block scale: round-to-nearest-even of v / scale to the
 * levels, saturating at +-6 (cvt.rn.satfinite.e2m1), sign in bit 3 -- FlashInfer's fp4 KV
 * kernel again, whose scaled values use an approximate reciprocal where this divides.
 * scale <= 0 (a block whose scale rounded to zero) encodes 0, as its zero-scale guard does. */
static inline RAD_KVN_HD uint32_t rad_kvn_encode(float v, float scale) {
    if (!(scale > 0.0f)) return 0;
    const float a = (v < 0.0f ? -v : v) / scale;
    const uint32_t hi  = a >= 1.75f;
    const uint32_t mid = hi ? (a >= 3.5f) : (a >= 0.75f);
    const uint32_t lo  = a > (hi ? (mid ? 5.0f : 2.5f) : (mid ? 1.25f : 0.25f));
    return (v < 0.0f ? 8u : 0u) | (hi << 2) | (mid << 1) | lo;
}

/* Reciprocal-multiply form for GPU stores: pass rcp = (scale > 0) ? (1.0f / scale) : 0.0f
 * computed once per 16-dim block. Matches FlashInfer's rcp.approx * v form (<=1 ulp vs divide,
 * flips a code only within 1 ulp of a midpoint). */
static inline RAD_KVN_HD uint32_t rad_kvn_encode_rcp(float v, float rcp) {
    if (!(rcp > 0.0f)) return 0;
    const float a = (v < 0.0f ? -v : v) * rcp;
    const uint32_t hi  = a >= 1.75f;
    const uint32_t mid = hi ? (a >= 3.5f) : (a >= 0.75f);
    const uint32_t lo  = a > (hi ? (mid ? 5.0f : 2.5f) : (mid ? 1.25f : 0.25f));
    return (v < 0.0f ? 8u : 0u) | (hi << 2) | (mid << 1) | lo;
}

#endif
