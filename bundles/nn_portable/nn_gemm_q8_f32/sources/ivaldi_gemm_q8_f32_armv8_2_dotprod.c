
#include <stdint.h>
#include <stddef.h>
#include <arm_neon.h>

static inline int32_t ivaldi_dot_i8_dp(const int8_t* a, const int8_t* b, int32_t K) {
    int32x4_t v = vdupq_n_s32(0);
    int32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        v = vdotq_s32(v, vld1q_s8(a + k), vld1q_s8(b + k));
    }
    int32_t acc = vaddvq_s32(v);
    for (; k < K; ++k) acc += (int32_t)a[k] * (int32_t)b[k];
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
    /* 4x4 register-blocked SDOT microkernel: 16 accumulators + 8 vector loads = 24/32 NEON regs (zero spills) */
    for (; m + 4 <= M; m += 4) {
        const int8_t* pa0 = a_q + (size_t)(m + 0) * (size_t)K;
        const int8_t* pa1 = a_q + (size_t)(m + 1) * (size_t)K;
        const int8_t* pa2 = a_q + (size_t)(m + 2) * (size_t)K;
        const int8_t* pa3 = a_q + (size_t)(m + 3) * (size_t)K;
        const float sa0 = a_scale[m + 0], sa1 = a_scale[m + 1], sa2 = a_scale[m + 2], sa3 = a_scale[m + 3];
        float* po0 = out + (size_t)(m + 0) * (size_t)out_stride;
        float* po1 = out + (size_t)(m + 1) * (size_t)out_stride;
        float* po2 = out + (size_t)(m + 2) * (size_t)out_stride;
        float* po3 = out + (size_t)(m + 3) * (size_t)out_stride;

        int32_t n = 0;
        for (; n + 4 <= N; n += 4) {
            const int8_t* pb0 = b_q + (size_t)(n + 0) * (size_t)K;
            const int8_t* pb1 = b_q + (size_t)(n + 1) * (size_t)K;
            const int8_t* pb2 = b_q + (size_t)(n + 2) * (size_t)K;
            const int8_t* pb3 = b_q + (size_t)(n + 3) * (size_t)K;

            int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
            int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
            int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
            int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);

            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                int8x16_t va0 = vld1q_s8(pa0 + k);
                int8x16_t va1 = vld1q_s8(pa1 + k);
                int8x16_t va2 = vld1q_s8(pa2 + k);
                int8x16_t va3 = vld1q_s8(pa3 + k);

                int8x16_t vb0 = vld1q_s8(pb0 + k);
                c00 = vdotq_s32(c00, va0, vb0);
                c10 = vdotq_s32(c10, va1, vb0);
                c20 = vdotq_s32(c20, va2, vb0);
                c30 = vdotq_s32(c30, va3, vb0);

                int8x16_t vb1 = vld1q_s8(pb1 + k);
                c01 = vdotq_s32(c01, va0, vb1);
                c11 = vdotq_s32(c11, va1, vb1);
                c21 = vdotq_s32(c21, va2, vb1);
                c31 = vdotq_s32(c31, va3, vb1);

                int8x16_t vb2 = vld1q_s8(pb2 + k);
                c02 = vdotq_s32(c02, va0, vb2);
                c12 = vdotq_s32(c12, va1, vb2);
                c22 = vdotq_s32(c22, va2, vb2);
                c32 = vdotq_s32(c32, va3, vb2);

                int8x16_t vb3 = vld1q_s8(pb3 + k);
                c03 = vdotq_s32(c03, va0, vb3);
                c13 = vdotq_s32(c13, va1, vb3);
                c23 = vdotq_s32(c23, va2, vb3);
                c33 = vdotq_s32(c33, va3, vb3);
            }

            /* Pairwise horizontal sum into 4-wide float32x4_t rows */
            int32x4_t r0 = vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c02, c03));
            int32x4_t r1 = vpaddq_s32(vpaddq_s32(c10, c11), vpaddq_s32(c12, c13));
            int32x4_t r2 = vpaddq_s32(vpaddq_s32(c20, c21), vpaddq_s32(c22, c23));
            int32x4_t r3 = vpaddq_s32(vpaddq_s32(c30, c31), vpaddq_s32(c32, c33));

            if (k < K) {
                int32_t t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0}, t2[4] = {0, 0, 0, 0}, t3[4] = {0, 0, 0, 0};
                for (; k < K; ++k) {
                    int32_t a0 = pa0[k], a1 = pa1[k], a2 = pa2[k], a3 = pa3[k];
                    int32_t b0 = pb0[k], b1 = pb1[k], b2 = pb2[k], b3 = pb3[k];
                    t0[0] += a0 * b0; t0[1] += a0 * b1; t0[2] += a0 * b2; t0[3] += a0 * b3;
                    t1[0] += a1 * b0; t1[1] += a1 * b1; t1[2] += a1 * b2; t1[3] += a1 * b3;
                    t2[0] += a2 * b0; t2[1] += a2 * b1; t2[2] += a2 * b2; t2[3] += a2 * b3;
                    t3[0] += a3 * b0; t3[1] += a3 * b1; t3[2] += a3 * b2; t3[3] += a3 * b3;
                }
                r0 = vaddq_s32(r0, vld1q_s32(t0));
                r1 = vaddq_s32(r1, vld1q_s32(t1));
                r2 = vaddq_s32(r2, vld1q_s32(t2));
                r3 = vaddq_s32(r3, vld1q_s32(t3));
            }

            float32x4_t vbs = vld1q_f32(b_scale + n);
            vst1q_f32(po0 + n, vfmaq_f32(vld1q_f32(po0 + n), vcvtq_f32_s32(r0), vmulq_n_f32(vbs, sa0)));
            vst1q_f32(po1 + n, vfmaq_f32(vld1q_f32(po1 + n), vcvtq_f32_s32(r1), vmulq_n_f32(vbs, sa1)));
            vst1q_f32(po2 + n, vfmaq_f32(vld1q_f32(po2 + n), vcvtq_f32_s32(r2), vmulq_n_f32(vbs, sa2)));
            vst1q_f32(po3 + n, vfmaq_f32(vld1q_f32(po3 + n), vcvtq_f32_s32(r3), vmulq_n_f32(vbs, sa3)));
        }
        for (; n < N; ++n) {
            const int8_t* pb = b_q + (size_t)n * (size_t)K;
            const float bs = b_scale[n];
            po0[n] += (float)ivaldi_dot_i8_dp(pa0, pb, K) * (sa0 * bs);
            po1[n] += (float)ivaldi_dot_i8_dp(pa1, pb, K) * (sa1 * bs);
            po2[n] += (float)ivaldi_dot_i8_dp(pa2, pb, K) * (sa2 * bs);
            po3[n] += (float)ivaldi_dot_i8_dp(pa3, pb, K) * (sa3 * bs);
        }
    }

    for (; m < M; ++m) {
        const int8_t* pa = a_q + (size_t)m * (size_t)K;
        const float sa = a_scale[m];
        float* po = out + (size_t)m * (size_t)out_stride;
        int32_t n = 0;
        for (; n + 4 <= N; n += 4) {
            const int8_t* pb0 = b_q + (size_t)(n + 0) * (size_t)K;
            const int8_t* pb1 = b_q + (size_t)(n + 1) * (size_t)K;
            const int8_t* pb2 = b_q + (size_t)(n + 2) * (size_t)K;
            const int8_t* pb3 = b_q + (size_t)(n + 3) * (size_t)K;
            int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0), c2 = vdupq_n_s32(0), c3 = vdupq_n_s32(0);
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                int8x16_t va = vld1q_s8(pa + k);
                c0 = vdotq_s32(c0, va, vld1q_s8(pb0 + k));
                c1 = vdotq_s32(c1, va, vld1q_s8(pb1 + k));
                c2 = vdotq_s32(c2, va, vld1q_s8(pb2 + k));
                c3 = vdotq_s32(c3, va, vld1q_s8(pb3 + k));
            }
            int32x4_t r = vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3));
            if (k < K) {
                int32_t t[4] = {0, 0, 0, 0};
                for (; k < K; ++k) {
                    int32_t av = pa[k];
                    t[0] += av * pb0[k]; t[1] += av * pb1[k]; t[2] += av * pb2[k]; t[3] += av * pb3[k];
                }
                r = vaddq_s32(r, vld1q_s32(t));
            }
            float32x4_t vbs = vmulq_n_f32(vld1q_f32(b_scale + n), sa);
            vst1q_f32(po + n, vfmaq_f32(vld1q_f32(po + n), vcvtq_f32_s32(r), vbs));
        }
        for (; n < N; ++n) {
            po[n] += (float)ivaldi_dot_i8_dp(pa, b_q + (size_t)n * (size_t)K, K) * (sa * b_scale[n]);
        }
    }
    return 0;
}
