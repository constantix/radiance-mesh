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

/* The E2M1 code nearest v / scale (ties to the larger level), sign in bit 3. scale <= 0 (an
 * all-zero block) encodes 0. */
static inline RAD_KVN_HD uint32_t rad_kvn_encode(float v, float scale) {
    if (!(scale > 0.0f)) return 0;
    const float a = (v < 0.0f ? -v : v) / scale;
    const uint32_t idx = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3
                         : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
    return (v < 0.0f ? 8u : 0u) | idx;
}

#endif
