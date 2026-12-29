// 16-bit operand traits. The QK and PV matmuls take a 16-bit A/B pair, and both sources are exact
// in either format: an fp8 e4m3 K/V has 3 mantissa bits (bf16 has 7, f16 10), and a bf16 query's
// 7 bits are exact in f16 for |q| in [6.1e-5, 65504].
// The costs differ. gfx1201 has no bf16 convert, so each f32->bf16 is ~6 VALU of software RTNE,
// while v_cvt_pkrtz_f16_f32 converts two f32 in one; on the softmax path that is 24 VALU per
// 8-element P fragment against 4. f16 also has 3 more mantissa bits; it gives up exponent range,
// which GROW below accounts for.
#pragma once
#include "r4d_common.h"

/* AMDGPU builtins that take 16-bit vectors name their operand element type, and a vector of
 * another element type is not converted to it: upstream LLVM 22 accepted any, LLVM 23 and later
 * (llvm/llvm-project#176033) do not. Under a compiler that rejects them, RAD_HIP_STRICT_BUILTINS
 * (CMake probes for it) declares each fragment as what its builtin names -- `short` for a bf16 WMMA
 * operand, `_Float16` for an f16 one -- which is the same 16 bits: a fragment is only ever made by
 * a union or a bit-cast and handed to the builtin. The other declarations of such operands in
 * libr4d and libr2d are guarded the same way. */
#if defined(RAD_HIP_STRICT_BUILTINS)
typedef short    v8bf __attribute__((ext_vector_type(8)));
typedef _Float16 v8hf __attribute__((ext_vector_type(8)));  // what the f16 WMMA builtin takes
typedef _Float16 v2hf __attribute__((ext_vector_type(2)));  // what fdot2 takes
#else
typedef __bf16   v8bf __attribute__((ext_vector_type(8)));
typedef __fp16   v8hf __attribute__((ext_vector_type(8)));  // what the f16 WMMA builtin takes
typedef __fp16   v2hf __attribute__((ext_vector_type(2)));  // what cvt_pkrtz returns
#endif

// GROW = how many octaves the running row max may exceed the reference max before the accumulator
// must be rescaled. p = 2^(s - m_ref) must stay inside the format, so GROW is log2(format max) with
// margin. Eager online softmax pays 128 multiplies every m-tile; with a reference max they are paid
// only when the max moves by more than GROW, which at long context is rare.
template<int F16> struct DT16;

template<> struct DT16<0> {                       // bf16: exponent range of f32
    typedef v8bf frag;
    static constexpr int ISF16 = 0;
    static constexpr float SHIFT = 0.0f;
    static constexpr float GROW  = 60.0f;         // 2^60 * |v| * n stays far under f32 max
    __device__ __forceinline__ static frag mk(uint2 lo, uint2 hi) {
        union { uint32_t w[4]; frag f; } u;       // union, never a pointer cast
        u.w[0] = lo.x; u.w[1] = lo.y; u.w[2] = hi.x; u.w[3] = hi.y; return u.f;
    }
    __device__ __forceinline__ static v8f wmma(frag a, frag b, v8f c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    }
    /* Element e of a fragment holds one value's bits. Store through this: the element type is the
     * builtin's, and where it is short (RAD_HIP_STRICT_BUILTINS) a direct store would convert the
     * value to an integer instead of keeping its bits. */
    __device__ __forceinline__ static void set(frag& f, int e, __bf16 x) {
#if defined(RAD_HIP_STRICT_BUILTINS)
        f[e] = __builtin_bit_cast(short, x);
#else
        f[e] = x;
#endif
    }
    __device__ __forceinline__ static uint32_t pk(float x, float y) {
        return (uint32_t)f32_to_bf16(x) | ((uint32_t)f32_to_bf16(y) << 16);
    }
    __device__ __forceinline__ static uint32_t pkv(v2f x) {   // what cvt_pk_f32_fp8 returns
        union { v2f f; uint32_t u[2]; } q; q.f = x;
        return __builtin_amdgcn_perm(q.u[1], q.u[0], 0x07060302u);
    }
    __device__ __forceinline__ static uint32_t from_bf16w(uint32_t w) { return w; }  // identity
};

template<> struct DT16<1> {                       // f16: 3 more mantissa bits, 1 convert instead of 6
    typedef v8hf frag;
    static constexpr int ISF16 = 1;
    static constexpr float SHIFT = 0.0f;
    static constexpr float GROW  = 14.0f;         // p <= 2^14 = 16384 < 65504
    __device__ __forceinline__ static frag mk(uint2 lo, uint2 hi) {
        union { uint32_t w[4]; frag f; } u;
        u.w[0] = lo.x; u.w[1] = lo.y; u.w[2] = hi.x; u.w[3] = hi.y; return u.f;
    }
    __device__ __forceinline__ static v8f wmma(frag a, frag b, v8f c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
    __device__ __forceinline__ static uint32_t pk(float x, float y) {
        union { v2hf h; uint32_t u; } q;
        q.u = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(x, y)); return q.u;
    }
    __device__ __forceinline__ static uint32_t pkv(v2f x) {
        union { v2f f; float e[2]; } s; s.f = x;
        union { v2hf h; uint32_t u; } q;
        q.u = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(s.e[0], s.e[1])); return q.u;
    }
    // two bf16 in a dword -> two f16 in a dword. bf16->f32 is a shift, so this is 3 VALU.
    __device__ __forceinline__ static uint32_t from_bf16w(uint32_t w) {
        union { v2hf h; uint32_t u; } q;
        q.u = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(__builtin_bit_cast(float, w << 16),
                                                                    __builtin_bit_cast(float, w & 0xffff0000u)));
        return q.u;
    }
};

// Widen 8 fp8 (2 dwords) to 8 16-bit values (4 dwords) in element order.
// Eight K dims of the k6_v4 cache as four f16 dwords, dims (2i, 2i+1) in dword i. `lo` holds
// their low nibbles (dim 2i in bits 8i..8i+3, 2i+1 in 8i+4..8i+7) and `hb` their 16-dim chunk's
// high-bit word (byte j: bits 0-1 dim 2j, 2-3 dim 2j+1, 4-5 dim 8+2j, 6-7 dim 9+2j); `half` says
// which eight of the sixteen these are. One mask and shift put the high bits beside the low
// nibbles, a byte a dim. Codes are 6-bit two's complement: ^ 32 makes them offset binary u,
// 0x6400 | u is the f16 1024 + u, and (x - 1056) * s is the value times the group scale `s2` (the
// f16 in both halves), rounded once.
__device__ __forceinline__ void k6x8_to_f16x4w(uint32_t lo, uint32_t hb, int half, uint32_t s2,
                                               uint32_t* w4) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const uint32_t ev = ((lo & 0x0F0F0F0Fu) | ((half ? hb : hb << 4) & 0x30303030u)) ^ 0x20202020u;
    const uint32_t od = (((lo >> 4) & 0x0F0F0F0Fu) | ((half ? hb >> 2 : hb << 2) & 0x30303030u))
                      ^ 0x20202020u;
    const h2 s = __builtin_bit_cast(h2, s2);
    const h2 bias = { (_Float16)1056.0f, (_Float16)1056.0f };
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        // Byte b of the even dims low, of the odd dims high; perm takes bytes 0-3 from its second
        // operand, 4-7 from its first, and 0x0c is a zero byte.
        const uint32_t sel = (uint32_t)b | 0x0c00u | ((uint32_t)(4 + b) << 16) | 0x0c000000u;
        const uint32_t x = __builtin_amdgcn_perm(od, ev, sel) | 0x64006400u;
        w4[b] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, x) - bias) * s);
    }
}

// Eight int8 codes (two dwords, element order) as four f16 dwords, dims (2i, 2i+1) in dword i,
// each the code times the scale `s2` (the f16 in both halves): the i8 cache's K and V
// (a RAD_I8 group). ^ 0x80 makes a code offset binary u, 0x6400 | u is the f16 1024 + u, and
// (x - 1152) * s is the value times the scale, rounded once.
__device__ __forceinline__ void i8x8_to_f16x4w(uint2 raw, uint32_t s2, uint32_t* w4) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const uint32_t lo = raw.x ^ 0x80808080u, hi = raw.y ^ 0x80808080u;
    const h2 s = __builtin_bit_cast(h2, s2);
    const h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        // Bytes 2b and 2b+1 of the eight, each into the low byte of a half; perm takes bytes 0-3
        // from its second operand, 4-7 from its first, and 0x0c is a zero byte.
        const uint32_t sel = (uint32_t)(2 * b) | 0x0c00u | ((uint32_t)(2 * b + 1) << 16) | 0x0c000000u;
        const uint32_t x = __builtin_amdgcn_perm(hi, lo, sel) | 0x64006400u;
        w4[b] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, x) - bias) * s);
    }
}

// Eight 4-bit codes of the rotated int4 cache (kv-cache-dtype i4r, abi/rad_kv_i4r.h) as four f16
// dwords, dims (2i, 2i+1) in dword i: `c` holds element 2i in bits 8i..8i+3 and 2i+1 in 8i+4..8i+7
// (two's complement), and a code c stands for (c + 0.5) * scale. ^ 8 makes a code offset binary
// u = c + 8; the f16 with bits 0x6000 | (2u + 1) is 512 + u + 0.5 (f16's spacing there is a half),
// so (x - 520) is c + 0.5 exactly and times the scale `s2` (the f16 in both halves) is the level,
// rounded once.
__device__ __forceinline__ void i4x8_to_f16x4w_mr(uint32_t c, uint32_t s2, uint32_t* w4) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const uint32_t u  = c ^ 0x88888888u;
    const uint32_t ev = u & 0x0F0F0F0Fu, od = (u >> 4) & 0x0F0F0F0Fu;
    const h2 s = __builtin_bit_cast(h2, s2);
    const h2 bias = { (_Float16)520.0f, (_Float16)520.0f };
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        // Byte b of the even dims low, of the odd dims high (perm: bytes 0-3 from its second
        // operand, 4-7 from its first, 0x0c a zero byte), then 2u + 1 under the exponent.
        const uint32_t sel = (uint32_t)b | 0x0c00u | ((uint32_t)(4 + b) << 16) | 0x0c000000u;
        const uint32_t x = (__builtin_amdgcn_perm(od, ev, sel) << 1) | 0x60016001u;
        w4[b] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, x) - bias) * s);
    }
}

// Eight 6-bit codes of the rotated int6 cache (kv-cache-dtype i6r, abi/rad_kv_i4r.h) as four f16
// dwords, dims (2i, 2i+1) in dword i: `lo` holds their low nibbles as i4x8_to_f16x4w_mr's `c` does
// and `hb` their sixteen-element chunk's high-pair word (k6x8_to_f16x4w's layout, `half` which eight
// of the sixteen these are). As k6x8_to_f16x4w, one mask and shift put each high pair beside its
// nibble, a byte a dim, and ^ 32 makes the code offset binary u = c + 32; as the int4 form, the f16
// with bits 0x6000 | (2u + 1) is 512 + u + 0.5, so (x - 544) is c + 0.5 exactly and times the scale
// `s2` (the f16 in both halves) is the level, rounded once.
__device__ __forceinline__ void i6x8_to_f16x4w_mr(uint32_t lo, uint32_t hb, int half, uint32_t s2,
                                                  uint32_t* w4) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const uint32_t ev = ((lo & 0x0F0F0F0Fu) | ((half ? hb : hb << 4) & 0x30303030u)) ^ 0x20202020u;
    const uint32_t od = (((lo >> 4) & 0x0F0F0F0Fu) | ((half ? hb >> 2 : hb << 2) & 0x30303030u))
                      ^ 0x20202020u;
    const h2 s = __builtin_bit_cast(h2, s2);
    const h2 bias = { (_Float16)544.0f, (_Float16)544.0f };
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t sel = (uint32_t)b | 0x0c00u | ((uint32_t)(4 + b) << 16) | 0x0c000000u;
        const uint32_t x = (__builtin_amdgcn_perm(od, ev, sel) << 1) | 0x60016001u;
        w4[b] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, x) - bias) * s);
    }
}
// A lane's eight dims of a rotated cache's code plane at either width (BITS 4: `hb` and `half`
// unused).
template <int BITS>
__device__ __forceinline__ void rq_x8_to_f16x4w_mr(uint32_t lo, uint32_t hb, int half, uint32_t s2,
                                                   uint32_t* w4) {
    if constexpr (BITS == 6) i6x8_to_f16x4w_mr(lo, hb, half, s2, w4);
    else                     i4x8_to_f16x4w_mr(lo, s2, w4);
}

// An E2M1 FP4 code's signed level (abi/rad_kv_nvfp4.h's magnitudes).
__device__ __forceinline__ float r4d_e2m1_level(uint32_t nib) {
    const uint32_t idx = nib & 7u;
    const float mag = idx == 0u ? 0.0f : idx == 1u ? 0.5f : idx == 2u ? 1.0f : idx == 3u ? 1.5f
                    : idx == 4u ? 2.0f : idx == 5u ? 3.0f : idx == 6u ? 4.0f : 6.0f;
    return (nib & 8u) ? -mag : mag;
}

// Eight NVFP4 codes (one dword, element 2i in bits 8i..8i+3 and 2i+1 in 8i+4..8i+7) as four
// bf16x2 levels, dims (2i, 2i+1) in dword i, by permuted table gathers: the levels are exact
// in bf16, so their hi/lo bytes for idx 0..7 (0, .5, 1, 1.5, 2, 3, 4, 6) ride in two perm
// sources each and one dword's nibbles gather a byte lane apiece -- twelve perms against eight
// select chains. Signs fold into the hi bytes before the interleaves: element 2i's sign sits
// at c bit 8i+3, so <<4 lands it on byte i's bit 7; the odd elements' at 8i+7, already there.
__device__ __forceinline__ void nvfp4x8_to_bf16x4w(uint32_t c, uint32_t* w4) {
    constexpr uint32_t HA = 0x3F3F3F00u, HB = 0x40404040u;   /* hi bytes, idx 0..3 / 4..7 */
    constexpr uint32_t LA = 0xC0800000u, LB = 0xC0804000u;   /* lo bytes, idx 0..3 / 4..7 */
    const uint32_t e  = c & 0x07070707u;                     /* even elements' idx, a byte lane each */
    const uint32_t o  = (c >> 4) & 0x07070707u;              /* odd elements' idx */
    const uint32_t pHe = __builtin_amdgcn_perm(HB, HA, e) ^ ((c << 4) & 0x80808080u);
    const uint32_t pHo = __builtin_amdgcn_perm(HB, HA, o) ^ (c & 0x80808080u);
    const uint32_t pLe = __builtin_amdgcn_perm(LB, LA, e);
    const uint32_t pLo = __builtin_amdgcn_perm(LB, LA, o);
    const uint32_t e01 = __builtin_amdgcn_perm(pHe, pLe, 0x05010400u);  /* elements 0, 2 */
    const uint32_t e23 = __builtin_amdgcn_perm(pHe, pLe, 0x07030602u);  /* elements 4, 6 */
    const uint32_t o01 = __builtin_amdgcn_perm(pHo, pLo, 0x05010400u);  /* elements 1, 3 */
    const uint32_t o23 = __builtin_amdgcn_perm(pHo, pLo, 0x07030602u);  /* elements 5, 7 */
    w4[0] = __builtin_amdgcn_perm(o01, e01, 0x05040100u);
    w4[1] = __builtin_amdgcn_perm(o01, e01, 0x07060302u);
    w4[2] = __builtin_amdgcn_perm(o23, e23, 0x05040100u);
    w4[3] = __builtin_amdgcn_perm(o23, e23, 0x07060302u);
}

// Eight NVFP4 codes as four f16x2 levels, dims (2i, 2i+1) in dword i. Every E2M1 level has a
// zero f16 lo byte (0, .5, 1, 1.5, 2, 3, 4, 6 need at most two mantissa bits), so only the hi
// bytes ride the permuted tables -- six perms against the bf16 form's twelve, and no lo-byte
// interleaves. Signs fold into the hi bytes as there. An E4M3 scale times a level is exact in
// f16 (a <=6-bit significand, no subnormal or overflow at these ranges), so a packed f16
// multiply rounds exactly as the f32 product and narrowing do.
__device__ __forceinline__ void nvfp4x8_f16hi(uint32_t c, uint32_t& pHe, uint32_t& pHo) {
    constexpr uint32_t HA = 0x3E3C3800u, HB = 0x46444240u;   /* f16 hi bytes, idx 0..3 / 4..7 */
    const uint32_t e = c & 0x07070707u;                     /* even elements' idx, a byte lane each */
    const uint32_t o = (c >> 4) & 0x07070707u;              /* odd elements' idx */
    pHe = __builtin_amdgcn_perm(HB, HA, e) ^ ((c << 4) & 0x80808080u);
    pHo = __builtin_amdgcn_perm(HB, HA, o) ^ (c & 0x80808080u);
}

__device__ __forceinline__ void nvfp4x8_to_f16x4w(uint32_t c, uint32_t* w4) {
    uint32_t pHe, pHo;
    nvfp4x8_f16hi(c, pHe, pHo);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        // Bytes 1 and 3 take the pair's hi bytes; 0x0c is a zero byte (the f16 lo byte).
        const uint32_t sel = 0x000c000cu | ((uint32_t)(4 + b) << 24) | ((uint32_t)b << 8);
        w4[b] = __builtin_amdgcn_perm(pHo, pHe, sel);
    }
}

// Eight NVFP4 codes as four 16-bit dwords, dims (2i, 2i+1) in dword i, each level times the
// block's E4M3 scale byte. The levels are bf16-exact, so a pair widens by shifting its halves
// up into f32 (the lo half's shift drops the hi half away); at f16 the levels gather directly
// and scale by a packed multiply (exact, as above).
template<class D>
__device__ __forceinline__ void nvfp4x8_to_16x4w(uint32_t c, uint32_t scale_byte, uint32_t* w4) {
    if constexpr (D::ISF16) {
        typedef _Float16 h2 __attribute__((ext_vector_type(2)));
        const float sc = __builtin_amdgcn_cvt_f32_fp8(scale_byte, 0);
        const h2 s = { (_Float16)sc, (_Float16)sc };
        uint32_t lv[4];
        nvfp4x8_to_f16x4w(c, lv);
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            w4[b] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, lv[b]) * s);
    } else {
        const float scale = __builtin_amdgcn_cvt_f32_fp8(scale_byte, 0);
        uint32_t lv[4];
        nvfp4x8_to_bf16x4w(c, lv);
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            w4[b] = D::pk(__builtin_bit_cast(float, lv[b] << 16) * scale,
                          __builtin_bit_cast(float, lv[b] & 0xFFFF0000u) * scale);
    }
}

template<class D>
__device__ __forceinline__ void fp8x8_to_16x4w(uint2 raw, uint32_t* w4) {
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int wv = (q == 0) ? (int)raw.x : (int)raw.y;
        w4[q * 2 + 0] = D::pkv(__builtin_amdgcn_cvt_pk_f32_fp8(wv, false));
        w4[q * 2 + 1] = D::pkv(__builtin_amdgcn_cvt_pk_f32_fp8(wv, true));
    }
}

__device__ __forceinline__ int wave_any(bool c) {
    return (int)__builtin_amdgcn_ballot_w32(c);
}
