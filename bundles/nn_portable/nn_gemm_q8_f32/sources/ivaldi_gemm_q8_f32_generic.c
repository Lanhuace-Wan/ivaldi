
#include <stdint.h>
#include <stddef.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline int32_t ivaldi_dot_i8_generic(const int8_t* a, const int8_t* b, int32_t K) {
    int32_t k = 0;
    int32_t acc = 0;
#if defined(__aarch64__)
    int32x4_t v0 = vdupq_n_s32(0);
    int32x4_t v1 = vdupq_n_s32(0);
    for (; k + 16 <= K; k += 16) {
        int8x16_t va = vld1q_s8(a + k);
        int8x16_t vb = vld1q_s8(b + k);
        v0 = vpadalq_s16(v0, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
        v1 = vpadalq_s16(v1, vmull_high_s8(va, vb));
    }
    acc = vaddvq_s32(vaddq_s32(v0, v1));
#endif
    for (; k < K; ++k) {
        acc += (int32_t)a[k] * (int32_t)b[k];
    }
    return acc;
}

IVALDI_EXPORT int32_t ivaldi_gemm_q8_f32(
    const int8_t* a_q,
    const float* a_scale,
    const int8_t* b_q,
    const float* b_scale,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t out_stride
) {
    if (M < 0 || M > 4096 || N < 0 || N > 4096 || K < 0 || K > 4096 || out_stride < N || out_stride > 4096) return -1;
    if (M == 0 || N == 0 || K == 0) return 0;
    if (!a_q || !a_scale || !b_q || !b_scale || !out) return -1;

    int32_t m = 0;
#if defined(__aarch64__)
    for (; m + 2 <= M; m += 2) {
        const int8_t* pa0 = a_q + (size_t)m * (size_t)K;
        const int8_t* pa1 = a_q + (size_t)(m + 1) * (size_t)K;
        const float sa0 = a_scale[m];
        const float sa1 = a_scale[m + 1];
        float* po0 = out + (size_t)m * (size_t)out_stride;
        float* po1 = out + (size_t)(m + 1) * (size_t)out_stride;
        int32_t n = 0;
        for (; n + 4 <= N; n += 4) {
            const int8_t* pb0 = b_q + (size_t)n * (size_t)K;
            const int8_t* pb1 = b_q + (size_t)(n + 1) * (size_t)K;
            const int8_t* pb2 = b_q + (size_t)(n + 2) * (size_t)K;
            const int8_t* pb3 = b_q + (size_t)(n + 3) * (size_t)K;
            int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
            int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                int8x16_t va0 = vld1q_s8(pa0 + k);
                int8x16_t va1 = vld1q_s8(pa1 + k);
                int8x8_t va0l = vget_low_s8(va0), va1l = vget_low_s8(va1);

                int8x16_t vb0 = vld1q_s8(pb0 + k);
                c00 = vpadalq_s16(c00, vmull_s8(va0l, vget_low_s8(vb0)));
                c00 = vpadalq_s16(c00, vmull_high_s8(va0, vb0));
                c10 = vpadalq_s16(c10, vmull_s8(va1l, vget_low_s8(vb0)));
                c10 = vpadalq_s16(c10, vmull_high_s8(va1, vb0));

                int8x16_t vb1 = vld1q_s8(pb1 + k);
                c01 = vpadalq_s16(c01, vmull_s8(va0l, vget_low_s8(vb1)));
                c01 = vpadalq_s16(c01, vmull_high_s8(va0, vb1));
                c11 = vpadalq_s16(c11, vmull_s8(va1l, vget_low_s8(vb1)));
                c11 = vpadalq_s16(c11, vmull_high_s8(va1, vb1));

                int8x16_t vb2 = vld1q_s8(pb2 + k);
                c02 = vpadalq_s16(c02, vmull_s8(va0l, vget_low_s8(vb2)));
                c02 = vpadalq_s16(c02, vmull_high_s8(va0, vb2));
                c12 = vpadalq_s16(c12, vmull_s8(va1l, vget_low_s8(vb2)));
                c12 = vpadalq_s16(c12, vmull_high_s8(va1, vb2));

                int8x16_t vb3 = vld1q_s8(pb3 + k);
                c03 = vpadalq_s16(c03, vmull_s8(va0l, vget_low_s8(vb3)));
                c03 = vpadalq_s16(c03, vmull_high_s8(va0, vb3));
                c13 = vpadalq_s16(c13, vmull_s8(va1l, vget_low_s8(vb3)));
                c13 = vpadalq_s16(c13, vmull_high_s8(va1, vb3));
            }
            int32_t s00 = vaddvq_s32(c00), s01 = vaddvq_s32(c01), s02 = vaddvq_s32(c02), s03 = vaddvq_s32(c03);
            int32_t s10 = vaddvq_s32(c10), s11 = vaddvq_s32(c11), s12 = vaddvq_s32(c12), s13 = vaddvq_s32(c13);
            for (; k < K; ++k) {
                int32_t a0 = pa0[k], a1 = pa1[k];
                int32_t b0 = pb0[k], b1 = pb1[k], b2 = pb2[k], b3 = pb3[k];
                s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
            }
            po0[n + 0] += (float)s00 * (sa0 * b_scale[n + 0]);
            po0[n + 1] += (float)s01 * (sa0 * b_scale[n + 1]);
            po0[n + 2] += (float)s02 * (sa0 * b_scale[n + 2]);
            po0[n + 3] += (float)s03 * (sa0 * b_scale[n + 3]);
            po1[n + 0] += (float)s10 * (sa1 * b_scale[n + 0]);
            po1[n + 1] += (float)s11 * (sa1 * b_scale[n + 1]);
            po1[n + 2] += (float)s12 * (sa1 * b_scale[n + 2]);
            po1[n + 3] += (float)s13 * (sa1 * b_scale[n + 3]);
        }
        for (; n < N; ++n) {
            const int8_t* pb = b_q + (size_t)n * (size_t)K;
            po0[n] += (float)ivaldi_dot_i8_generic(pa0, pb, K) * (sa0 * b_scale[n]);
            po1[n] += (float)ivaldi_dot_i8_generic(pa1, pb, K) * (sa1 * b_scale[n]);
        }
    }
#endif
    for (; m < M; ++m) {
        const int8_t* pa = a_q + (size_t)m * (size_t)K;
        const float sa = a_scale[m];
        float* po = out + (size_t)m * (size_t)out_stride;
        for (int32_t n = 0; n < N; ++n) {
            const int8_t* pb = b_q + (size_t)n * (size_t)K;
            po[n] += (float)ivaldi_dot_i8_generic(pa, pb, K) * (sa * b_scale[n]);
        }
    }
    return 0;
}
