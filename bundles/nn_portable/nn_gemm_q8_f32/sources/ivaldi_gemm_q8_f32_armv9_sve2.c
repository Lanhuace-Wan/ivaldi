
#include <stdint.h>
#include <stddef.h>
#include <arm_neon.h>
#include <arm_sve.h>

static inline int32_t ivaldi_dot_i8_sve2(const int8_t* a, const int8_t* b, int32_t K) {
    svint32_t acc = svdup_s32(0);
    int32_t k = 0;
    int32_t vl = (int32_t)svcntb();
    for (; k < K; k += vl) {
        svbool_t pg = svwhilelt_b8_s32(k, K);
        acc = svdot_s32(acc, svld1_s8(pg, a + k), svld1_s8(pg, b + k));
    }
    return (int32_t)svaddv_s32(svptrue_b32(), acc);
}

static inline void ivaldi_accum_2x2_tile(
    float* po0, float* po1, int32_t n,
    int32x4_t c, float sa0, float sa1, const float* b_scale
) {
    /* c lanes: [c00, c01, c10, c11] */
    float32x4_t cf = vcvtq_f32_s32(c);
    float32x2_t bs = vld1_f32(b_scale + n);
    float32x2_t r0 = vfma_f32(vld1_f32(po0 + n), vget_low_f32(cf), vmul_n_f32(bs, sa0));
    float32x2_t r1 = vfma_f32(vld1_f32(po1 + n), vget_high_f32(cf), vmul_n_f32(bs, sa1));
    vst1_f32(po0 + n, r0);
    vst1_f32(po1 + n, r1);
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
    /* 4x8 I8MM SMMLA microkernel: 8 accumulators = 32 outputs, 16 SMMLA = 512 int8 MACs per 16B K-step, ZERO horizontal reductions! */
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
        for (; n + 8 <= N; n += 8) {
            const int8_t* pb0 = b_q + (size_t)(n + 0) * (size_t)K;
            const int8_t* pb1 = b_q + (size_t)(n + 1) * (size_t)K;
            const int8_t* pb2 = b_q + (size_t)(n + 2) * (size_t)K;
            const int8_t* pb3 = b_q + (size_t)(n + 3) * (size_t)K;
            const int8_t* pb4 = b_q + (size_t)(n + 4) * (size_t)K;
            const int8_t* pb5 = b_q + (size_t)(n + 5) * (size_t)K;
            const int8_t* pb6 = b_q + (size_t)(n + 6) * (size_t)K;
            const int8_t* pb7 = b_q + (size_t)(n + 7) * (size_t)K;

            int32x4_t t00 = vdupq_n_s32(0), t01 = vdupq_n_s32(0), t02 = vdupq_n_s32(0), t03 = vdupq_n_s32(0);
            int32x4_t t10 = vdupq_n_s32(0), t11 = vdupq_n_s32(0), t12 = vdupq_n_s32(0), t13 = vdupq_n_s32(0);

            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                uint64x2_t ua0 = vreinterpretq_u64_s8(vld1q_s8(pa0 + k));
                uint64x2_t ua1 = vreinterpretq_u64_s8(vld1q_s8(pa1 + k));
                int8x16_t a01_lo = vreinterpretq_s8_u64(vtrn1q_u64(ua0, ua1));
                int8x16_t a01_hi = vreinterpretq_s8_u64(vtrn2q_u64(ua0, ua1));

                uint64x2_t ua2 = vreinterpretq_u64_s8(vld1q_s8(pa2 + k));
                uint64x2_t ua3 = vreinterpretq_u64_s8(vld1q_s8(pa3 + k));
                int8x16_t a23_lo = vreinterpretq_s8_u64(vtrn1q_u64(ua2, ua3));
                int8x16_t a23_hi = vreinterpretq_s8_u64(vtrn2q_u64(ua2, ua3));

                uint64x2_t ub0 = vreinterpretq_u64_s8(vld1q_s8(pb0 + k));
                uint64x2_t ub1 = vreinterpretq_u64_s8(vld1q_s8(pb1 + k));
                int8x16_t b01_lo = vreinterpretq_s8_u64(vtrn1q_u64(ub0, ub1));
                int8x16_t b01_hi = vreinterpretq_s8_u64(vtrn2q_u64(ub0, ub1));
                t00 = vmmlaq_s32(t00, a01_lo, b01_lo); t00 = vmmlaq_s32(t00, a01_hi, b01_hi);
                t10 = vmmlaq_s32(t10, a23_lo, b01_lo); t10 = vmmlaq_s32(t10, a23_hi, b01_hi);

                uint64x2_t ub2 = vreinterpretq_u64_s8(vld1q_s8(pb2 + k));
                uint64x2_t ub3 = vreinterpretq_u64_s8(vld1q_s8(pb3 + k));
                int8x16_t b23_lo = vreinterpretq_s8_u64(vtrn1q_u64(ub2, ub3));
                int8x16_t b23_hi = vreinterpretq_s8_u64(vtrn2q_u64(ub2, ub3));
                t01 = vmmlaq_s32(t01, a01_lo, b23_lo); t01 = vmmlaq_s32(t01, a01_hi, b23_hi);
                t11 = vmmlaq_s32(t11, a23_lo, b23_lo); t11 = vmmlaq_s32(t11, a23_hi, b23_hi);

                uint64x2_t ub4 = vreinterpretq_u64_s8(vld1q_s8(pb4 + k));
                uint64x2_t ub5 = vreinterpretq_u64_s8(vld1q_s8(pb5 + k));
                int8x16_t b45_lo = vreinterpretq_s8_u64(vtrn1q_u64(ub4, ub5));
                int8x16_t b45_hi = vreinterpretq_s8_u64(vtrn2q_u64(ub4, ub5));
                t02 = vmmlaq_s32(t02, a01_lo, b45_lo); t02 = vmmlaq_s32(t02, a01_hi, b45_hi);
                t12 = vmmlaq_s32(t12, a23_lo, b45_lo); t12 = vmmlaq_s32(t12, a23_hi, b45_hi);

                uint64x2_t ub6 = vreinterpretq_u64_s8(vld1q_s8(pb6 + k));
                uint64x2_t ub7 = vreinterpretq_u64_s8(vld1q_s8(pb7 + k));
                int8x16_t b67_lo = vreinterpretq_s8_u64(vtrn1q_u64(ub6, ub7));
                int8x16_t b67_hi = vreinterpretq_s8_u64(vtrn2q_u64(ub6, ub7));
                t03 = vmmlaq_s32(t03, a01_lo, b67_lo); t03 = vmmlaq_s32(t03, a01_hi, b67_hi);
                t13 = vmmlaq_s32(t13, a23_lo, b67_lo); t13 = vmmlaq_s32(t13, a23_hi, b67_hi);
            }

            if (k < K) {
                int32_t s[4][8];
                for (int r = 0; r < 4; ++r) for (int c = 0; c < 8; ++c) s[r][c] = 0;
                const int8_t* pbs[8] = {pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7};
                for (; k < K; ++k) {
                    int32_t av[4] = {pa0[k], pa1[k], pa2[k], pa3[k]};
                    for (int c = 0; c < 8; ++c) {
                        int32_t bv = pbs[c][k];
                        s[0][c] += av[0] * bv; s[1][c] += av[1] * bv;
                        s[2][c] += av[2] * bv; s[3][c] += av[3] * bv;
                    }
                }
                int32_t x00[4] = {s[0][0], s[0][1], s[1][0], s[1][1]};
                int32_t x01[4] = {s[0][2], s[0][3], s[1][2], s[1][3]};
                int32_t x02[4] = {s[0][4], s[0][5], s[1][4], s[1][5]};
                int32_t x03[4] = {s[0][6], s[0][7], s[1][6], s[1][7]};
                int32_t x10[4] = {s[2][0], s[2][1], s[3][0], s[3][1]};
                int32_t x11[4] = {s[2][2], s[2][3], s[3][2], s[3][3]};
                int32_t x12[4] = {s[2][4], s[2][5], s[3][4], s[3][5]};
                int32_t x13[4] = {s[2][6], s[2][7], s[3][6], s[3][7]};
                t00 = vaddq_s32(t00, vld1q_s32(x00)); t01 = vaddq_s32(t01, vld1q_s32(x01));
                t02 = vaddq_s32(t02, vld1q_s32(x02)); t03 = vaddq_s32(t03, vld1q_s32(x03));
                t10 = vaddq_s32(t10, vld1q_s32(x10)); t11 = vaddq_s32(t11, vld1q_s32(x11));
                t12 = vaddq_s32(t12, vld1q_s32(x12)); t13 = vaddq_s32(t13, vld1q_s32(x13));
            }

            ivaldi_accum_2x2_tile(po0, po1, n + 0, t00, sa0, sa1, b_scale);
            ivaldi_accum_2x2_tile(po0, po1, n + 2, t01, sa0, sa1, b_scale);
            ivaldi_accum_2x2_tile(po0, po1, n + 4, t02, sa0, sa1, b_scale);
            ivaldi_accum_2x2_tile(po0, po1, n + 6, t03, sa0, sa1, b_scale);
            ivaldi_accum_2x2_tile(po2, po3, n + 0, t10, sa2, sa3, b_scale);
            ivaldi_accum_2x2_tile(po2, po3, n + 2, t11, sa2, sa3, b_scale);
            ivaldi_accum_2x2_tile(po2, po3, n + 4, t12, sa2, sa3, b_scale);
            ivaldi_accum_2x2_tile(po2, po3, n + 6, t13, sa2, sa3, b_scale);
        }
        for (; n < N; ++n) {
            const int8_t* pb = b_q + (size_t)n * (size_t)K;
            const float bs = b_scale[n];
            po0[n] += (float)ivaldi_dot_i8_sve2(pa0, pb, K) * (sa0 * bs);
            po1[n] += (float)ivaldi_dot_i8_sve2(pa1, pb, K) * (sa1 * bs);
            po2[n] += (float)ivaldi_dot_i8_sve2(pa2, pb, K) * (sa2 * bs);
            po3[n] += (float)ivaldi_dot_i8_sve2(pa3, pb, K) * (sa3 * bs);
        }
    }

    /* Remaining rows (including M == 1 GEMV): 4-col unrolled SVE2 svdot_s32 */
    for (; m < M; ++m) {
        const int8_t* pa = a_q + (size_t)m * (size_t)K;
        const float sa = a_scale[m];
        float* po = out + (size_t)m * (size_t)out_stride;
        int32_t vl = (int32_t)svcntb();
        int32_t n = 0;
        for (; n + 4 <= N; n += 4) {
            const int8_t* pb0 = b_q + (size_t)(n + 0) * (size_t)K;
            const int8_t* pb1 = b_q + (size_t)(n + 1) * (size_t)K;
            const int8_t* pb2 = b_q + (size_t)(n + 2) * (size_t)K;
            const int8_t* pb3 = b_q + (size_t)(n + 3) * (size_t)K;
            svint32_t c0 = svdup_s32(0), c1 = svdup_s32(0), c2 = svdup_s32(0), c3 = svdup_s32(0);
            for (int32_t k = 0; k < K; k += vl) {
                svbool_t pg = svwhilelt_b8_s32(k, K);
                svint8_t va = svld1_s8(pg, pa + k);
                c0 = svdot_s32(c0, va, svld1_s8(pg, pb0 + k));
                c1 = svdot_s32(c1, va, svld1_s8(pg, pb1 + k));
                c2 = svdot_s32(c2, va, svld1_s8(pg, pb2 + k));
                c3 = svdot_s32(c3, va, svld1_s8(pg, pb3 + k));
            }
            svbool_t p32 = svptrue_b32();
            po[n + 0] += (float)svaddv_s32(p32, c0) * (sa * b_scale[n + 0]);
            po[n + 1] += (float)svaddv_s32(p32, c1) * (sa * b_scale[n + 1]);
            po[n + 2] += (float)svaddv_s32(p32, c2) * (sa * b_scale[n + 2]);
            po[n + 3] += (float)svaddv_s32(p32, c3) * (sa * b_scale[n + 3]);
        }
        for (; n < N; ++n) {
            po[n] += (float)ivaldi_dot_i8_sve2(pa, b_q + (size_t)n * (size_t)K, K) * (sa * b_scale[n]);
        }
    }
    return 0;
}
