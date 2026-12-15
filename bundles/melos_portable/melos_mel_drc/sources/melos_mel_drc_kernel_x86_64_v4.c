#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* Vectorized finiteness, max-abs, and negativity scan for weights (zero over-read). */
static inline int check_weights_finite_range(
    const float* ptr,
    size_t n,
    float* out_max_abs,
    int* out_has_neg
) {
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 abs_mask_f = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax0 = v_zero;
    __m512 vmax1 = v_zero;
    __m512 vmax2 = v_zero;
    __m512 vmax3 = v_zero;
    __mmask16 bad = 0;
    __mmask16 neg = 0;

    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512 a0 = _mm512_loadu_ps(ptr + i);
        __m512 a1 = _mm512_loadu_ps(ptr + i + 16);
        __m512 a2 = _mm512_loadu_ps(ptr + i + 32);
        __m512 a3 = _mm512_loadu_ps(ptr + i + 48);

        /* 0x99 = QNaN (0x01) | +Inf (0x08) | -Inf (0x10) | SNaN (0x80) */
        bad |= _mm512_fpclass_ps_mask(a0, 0x99);
        bad |= _mm512_fpclass_ps_mask(a1, 0x99);
        bad |= _mm512_fpclass_ps_mask(a2, 0x99);
        bad |= _mm512_fpclass_ps_mask(a3, 0x99);

        neg |= _mm512_cmp_ps_mask(a0, v_zero, _CMP_LT_OQ);
        neg |= _mm512_cmp_ps_mask(a1, v_zero, _CMP_LT_OQ);
        neg |= _mm512_cmp_ps_mask(a2, v_zero, _CMP_LT_OQ);
        neg |= _mm512_cmp_ps_mask(a3, v_zero, _CMP_LT_OQ);

        vmax0 = _mm512_max_ps(vmax0, _mm512_and_ps(a0, abs_mask_f));
        vmax1 = _mm512_max_ps(vmax1, _mm512_and_ps(a1, abs_mask_f));
        vmax2 = _mm512_max_ps(vmax2, _mm512_and_ps(a2, abs_mask_f));
        vmax3 = _mm512_max_ps(vmax3, _mm512_and_ps(a3, abs_mask_f));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 a0 = _mm512_loadu_ps(ptr + i);
        bad |= _mm512_fpclass_ps_mask(a0, 0x99);
        neg |= _mm512_cmp_ps_mask(a0, v_zero, _CMP_LT_OQ);
        vmax0 = _mm512_max_ps(vmax0, _mm512_and_ps(a0, abs_mask_f));
    }
    if (bad != 0) {
        return 0;
    }

    vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
    float max_abs = _mm512_reduce_max_ps(vmax0);
    int has_neg = (neg != 0);

    for (; i < n; ++i) {
        float v = ptr[i];
        if (!isfinite(v)) {
            return 0;
        }
        if (v < 0.0f) {
            has_neg = 1;
        }
        float av = fabsf(v);
        if (av > max_abs) {
            max_abs = av;
        }
    }
    *out_max_abs = max_abs;
    *out_has_neg = has_neg;
    return 1;
}

/* 4x-unrolled AVX-512DQ finiteness + max-abs scan (exact, zero over-read). */
static int check_finite_and_maxabs(const float* ptr, size_t n, float* out_max_abs) {
    const __m512 abs_mask_f = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax0 = _mm512_setzero_ps();
    __m512 vmax1 = _mm512_setzero_ps();
    __m512 vmax2 = _mm512_setzero_ps();
    __m512 vmax3 = _mm512_setzero_ps();
    __mmask16 bad = 0;

    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512 a0 = _mm512_loadu_ps(ptr + i);
        __m512 a1 = _mm512_loadu_ps(ptr + i + 16);
        __m512 a2 = _mm512_loadu_ps(ptr + i + 32);
        __m512 a3 = _mm512_loadu_ps(ptr + i + 48);

        bad |= _mm512_fpclass_ps_mask(a0, 0x99);
        bad |= _mm512_fpclass_ps_mask(a1, 0x99);
        bad |= _mm512_fpclass_ps_mask(a2, 0x99);
        bad |= _mm512_fpclass_ps_mask(a3, 0x99);

        vmax0 = _mm512_max_ps(vmax0, _mm512_and_ps(a0, abs_mask_f));
        vmax1 = _mm512_max_ps(vmax1, _mm512_and_ps(a1, abs_mask_f));
        vmax2 = _mm512_max_ps(vmax2, _mm512_and_ps(a2, abs_mask_f));
        vmax3 = _mm512_max_ps(vmax3, _mm512_and_ps(a3, abs_mask_f));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 a0 = _mm512_loadu_ps(ptr + i);
        bad |= _mm512_fpclass_ps_mask(a0, 0x99);
        vmax0 = _mm512_max_ps(vmax0, _mm512_and_ps(a0, abs_mask_f));
    }
    if (bad != 0) {
        return 0;
    }

    vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
    float max_abs = _mm512_reduce_max_ps(vmax0);

    for (; i < n; ++i) {
        float v = ptr[i];
        if (!isfinite(v)) {
            return 0;
        }
        float av = fabsf(v);
        if (av > max_abs) {
            max_abs = av;
        }
    }
    *out_max_abs = max_abs;
    return 1;
}

/* Scale-folded rsqrt14 + 1 Newton-Raphson complex magnitude (~27-bit accuracy, zero NaN on x==0). */
static inline __m512 avx512_fast_hypot_scale_ps(
    __m512 re,
    __m512 im,
    __m512 v_zero,
    __m512 v_half_scale,
    __m512 v_1p5_scale
) {
    __m512 x = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
    __mmask16 nz = _mm512_cmp_ps_mask(x, v_zero, _CMP_GT_OQ);
    __m512 r0 = _mm512_maskz_rsqrt14_ps(nz, x);
    __m512 xr0 = _mm512_mul_ps(x, r0);
    __m512 xr0_r0 = _mm512_mul_ps(xr0, r0);
    __m512 t = _mm512_fnmadd_ps(xr0_r0, v_half_scale, v_1p5_scale);
    return _mm512_mul_ps(xr0, t);
}

/* In-register 16x16 AVX-512 float transpose. */
static inline void transpose_16x16_ps(__m512 r[16]) {
    __m512 t0  = _mm512_unpacklo_ps(r[0],  r[1]);
    __m512 t1  = _mm512_unpackhi_ps(r[0],  r[1]);
    __m512 t2  = _mm512_unpacklo_ps(r[2],  r[3]);
    __m512 t3  = _mm512_unpackhi_ps(r[2],  r[3]);
    __m512 t4  = _mm512_unpacklo_ps(r[4],  r[5]);
    __m512 t5  = _mm512_unpackhi_ps(r[4],  r[5]);
    __m512 t6  = _mm512_unpacklo_ps(r[6],  r[7]);
    __m512 t7  = _mm512_unpackhi_ps(r[6],  r[7]);
    __m512 t8  = _mm512_unpacklo_ps(r[8],  r[9]);
    __m512 t9  = _mm512_unpackhi_ps(r[8],  r[9]);
    __m512 t10 = _mm512_unpacklo_ps(r[10], r[11]);
    __m512 t11 = _mm512_unpackhi_ps(r[10], r[11]);
    __m512 t12 = _mm512_unpacklo_ps(r[12], r[13]);
    __m512 t13 = _mm512_unpackhi_ps(r[12], r[13]);
    __m512 t14 = _mm512_unpacklo_ps(r[14], r[15]);
    __m512 t15 = _mm512_unpackhi_ps(r[14], r[15]);

    __m512 u0  = _mm512_shuffle_ps(t0,  t2,  0x44);
    __m512 u1  = _mm512_shuffle_ps(t0,  t2,  0xEE);
    __m512 u2  = _mm512_shuffle_ps(t1,  t3,  0x44);
    __m512 u3  = _mm512_shuffle_ps(t1,  t3,  0xEE);
    __m512 u4  = _mm512_shuffle_ps(t4,  t6,  0x44);
    __m512 u5  = _mm512_shuffle_ps(t4,  t6,  0xEE);
    __m512 u6  = _mm512_shuffle_ps(t5,  t7,  0x44);
    __m512 u7  = _mm512_shuffle_ps(t5,  t7,  0xEE);
    __m512 u8  = _mm512_shuffle_ps(t8,  t10, 0x44);
    __m512 u9  = _mm512_shuffle_ps(t8,  t10, 0xEE);
    __m512 u10 = _mm512_shuffle_ps(t9,  t11, 0x44);
    __m512 u11 = _mm512_shuffle_ps(t9,  t11, 0xEE);
    __m512 u12 = _mm512_shuffle_ps(t12, t14, 0x44);
    __m512 u13 = _mm512_shuffle_ps(t12, t14, 0xEE);
    __m512 u14 = _mm512_shuffle_ps(t13, t15, 0x44);
    __m512 u15 = _mm512_shuffle_ps(t13, t15, 0xEE);

    __m512 v0  = _mm512_shuffle_f32x4(u0,  u4,  0x88);
    __m512 v1  = _mm512_shuffle_f32x4(u0,  u4,  0xDD);
    __m512 v2  = _mm512_shuffle_f32x4(u1,  u5,  0x88);
    __m512 v3  = _mm512_shuffle_f32x4(u1,  u5,  0xDD);
    __m512 v4  = _mm512_shuffle_f32x4(u2,  u6,  0x88);
    __m512 v5  = _mm512_shuffle_f32x4(u2,  u6,  0xDD);
    __m512 v6  = _mm512_shuffle_f32x4(u3,  u7,  0x88);
    __m512 v7  = _mm512_shuffle_f32x4(u3,  u7,  0xDD);
    __m512 v8  = _mm512_shuffle_f32x4(u8,  u12, 0x88);
    __m512 v9  = _mm512_shuffle_f32x4(u8,  u12, 0xDD);
    __m512 v10 = _mm512_shuffle_f32x4(u9,  u13, 0x88);
    __m512 v11 = _mm512_shuffle_f32x4(u9,  u13, 0xDD);
    __m512 v12 = _mm512_shuffle_f32x4(u10, u14, 0x88);
    __m512 v13 = _mm512_shuffle_f32x4(u10, u14, 0xDD);
    __m512 v14 = _mm512_shuffle_f32x4(u11, u15, 0x88);
    __m512 v15 = _mm512_shuffle_f32x4(u11, u15, 0xDD);

    r[0]  = _mm512_shuffle_f32x4(v0, v8,  0x88);
    r[8]  = _mm512_shuffle_f32x4(v0, v8,  0xDD);
    r[4]  = _mm512_shuffle_f32x4(v1, v9,  0x88);
    r[12] = _mm512_shuffle_f32x4(v1, v9,  0xDD);
    r[1]  = _mm512_shuffle_f32x4(v2, v10, 0x88);
    r[9]  = _mm512_shuffle_f32x4(v2, v10, 0xDD);
    r[5]  = _mm512_shuffle_f32x4(v3, v11, 0x88);
    r[13] = _mm512_shuffle_f32x4(v3, v11, 0xDD);
    r[2]  = _mm512_shuffle_f32x4(v4, v12, 0x88);
    r[10] = _mm512_shuffle_f32x4(v4, v12, 0xDD);
    r[6]  = _mm512_shuffle_f32x4(v5, v13, 0x88);
    r[14] = _mm512_shuffle_f32x4(v5, v13, 0xDD);
    r[3]  = _mm512_shuffle_f32x4(v6, v14, 0x88);
    r[11] = _mm512_shuffle_f32x4(v6, v14, 0xDD);
    r[7]  = _mm512_shuffle_f32x4(v7, v15, 0x88);
    r[15] = _mm512_shuffle_f32x4(v7, v15, 0xDD);
}

/* Accurate (<1 ULP) AVX-512 natural log + log(drc_c) with Estrin evaluation. */
static inline __m512 avx512_fast_log_add_ps(__m512 x, __m512 v_log_drc_c) {
    const __m512i offset = _mm512_set1_epi32(0x3F3504F3); /* sqrt(0.5) */
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_c3 = _mm512_set1_ps(0.333333343f);
    const __m512 v_c5 = _mm512_set1_ps(0.200000003f);
    const __m512 v_c7 = _mm512_set1_ps(0.142857149f);
    const __m512 v_c9 = _mm512_set1_ps(0.111111112f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);

    __m512i ix_adj = _mm512_sub_epi32(_mm512_castps_si512(x), offset);
    __m512 fe = _mm512_cvtepi32_ps(_mm512_srai_epi32(ix_adj, 23));
    __m512 m = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(ix_adj, mant_mask), offset));

    __m512 m_minus_1 = _mm512_sub_ps(m, v_one);
    __m512 m_plus_1 = _mm512_add_ps(m, v_one);
    __m512 inv = _mm512_rcp14_ps(m_plus_1);
    inv = _mm512_mul_ps(inv, _mm512_fnmadd_ps(m_plus_1, inv, v_two));
    __m512 u = _mm512_mul_ps(m_minus_1, inv);
    __m512 two_u = _mm512_add_ps(u, u);
    __m512 s = _mm512_mul_ps(u, u);
    __m512 s2 = _mm512_mul_ps(s, s);

    __m512 p0 = _mm512_fmadd_ps(s, v_c5, v_c3);
    __m512 p1 = _mm512_fmadd_ps(s, v_c9, v_c7);
    __m512 p = _mm512_fmadd_ps(s2, p1, p0);
    __m512 log_m = _mm512_fmadd_ps(_mm512_mul_ps(two_u, s), p, two_u);

    __m512 res = _mm512_fmadd_ps(fe, v_ln2_lo, log_m);
    res = _mm512_fmadd_ps(fe, v_ln2_hi, res);
    return _mm512_add_ps(res, v_log_drc_c);
}

/* Dual-vector interleaved (<1 ULP) logf + log(drc_c) with Estrin evaluation and low register pressure. */
static inline void avx512_fast_log_add_x2_ps(
    __m512 x0,
    __m512 x1,
    __m512 v_log_drc_c,
    __m512* out0,
    __m512* out1
) {
    const __m512i offset = _mm512_set1_epi32(0x3F3504F3);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_c3 = _mm512_set1_ps(0.333333343f);
    const __m512 v_c5 = _mm512_set1_ps(0.200000003f);
    const __m512 v_c7 = _mm512_set1_ps(0.142857149f);
    const __m512 v_c9 = _mm512_set1_ps(0.111111112f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);

    __m512i ix_adj0 = _mm512_sub_epi32(_mm512_castps_si512(x0), offset);
    __m512i ix_adj1 = _mm512_sub_epi32(_mm512_castps_si512(x1), offset);

    __m512 fe0 = _mm512_cvtepi32_ps(_mm512_srai_epi32(ix_adj0, 23));
    __m512 fe1 = _mm512_cvtepi32_ps(_mm512_srai_epi32(ix_adj1, 23));

    __m512 m0 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(ix_adj0, mant_mask), offset));
    __m512 m1 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(ix_adj1, mant_mask), offset));

    __m512 m0_m1 = _mm512_sub_ps(m0, v_one);
    __m512 m1_m1 = _mm512_sub_ps(m1, v_one);
    __m512 m0_p1 = _mm512_add_ps(m0, v_one);
    __m512 m1_p1 = _mm512_add_ps(m1, v_one);

    __m512 inv0 = _mm512_rcp14_ps(m0_p1);
    __m512 inv1 = _mm512_rcp14_ps(m1_p1);
    inv0 = _mm512_mul_ps(inv0, _mm512_fnmadd_ps(m0_p1, inv0, v_two));
    inv1 = _mm512_mul_ps(inv1, _mm512_fnmadd_ps(m1_p1, inv1, v_two));

    __m512 u0 = _mm512_mul_ps(m0_m1, inv0);
    __m512 u1 = _mm512_mul_ps(m1_m1, inv1);
    __m512 two_u0 = _mm512_add_ps(u0, u0);
    __m512 two_u1 = _mm512_add_ps(u1, u1);
    __m512 s0 = _mm512_mul_ps(u0, u0);
    __m512 s1 = _mm512_mul_ps(u1, u1);
    __m512 s2_0 = _mm512_mul_ps(s0, s0);
    __m512 s2_1 = _mm512_mul_ps(s1, s1);

    __m512 p0_0 = _mm512_fmadd_ps(s0, v_c5, v_c3);
    __m512 p0_1 = _mm512_fmadd_ps(s1, v_c5, v_c3);
    __m512 p1_0 = _mm512_fmadd_ps(s0, v_c9, v_c7);
    __m512 p1_1 = _mm512_fmadd_ps(s1, v_c9, v_c7);

    __m512 p0 = _mm512_fmadd_ps(s2_0, p1_0, p0_0);
    __m512 p1 = _mm512_fmadd_ps(s2_1, p1_1, p0_1);

    __m512 log_m0 = _mm512_fmadd_ps(_mm512_mul_ps(two_u0, s0), p0, two_u0);
    __m512 log_m1 = _mm512_fmadd_ps(_mm512_mul_ps(two_u1, s1), p1, two_u1);

    __m512 res0 = _mm512_fmadd_ps(fe0, v_ln2_lo, log_m0);
    __m512 res1 = _mm512_fmadd_ps(fe1, v_ln2_lo, log_m1);
    res0 = _mm512_fmadd_ps(fe0, v_ln2_hi, res0);
    res1 = _mm512_fmadd_ps(fe1, v_ln2_hi, res1);

    *out0 = _mm512_add_ps(res0, v_log_drc_c);
    *out1 = _mm512_add_ps(res1, v_log_drc_c);
}

/* Exact double-precision fallback for extreme dynamic range, subnormal scale, or signed-weight cancellation. */
static __attribute__((noinline)) int32_t melos_mel_drc_double_fallback(
    const float* spec_re,
    const float* spec_im,
    int32_t n_frames,
    int32_t n_bins,
    const int32_t* row_k_start,
    const int32_t* row_offset,
    const int32_t* row_len,
    int32_t n_mels,
    const float* weights,
    float mag_scale,
    float clip_val,
    float drc_c,
    float* out_mel,
    int32_t k_min,
    int32_t k_max
) {
    const int32_t k_span = k_max - k_min;
    __attribute__((aligned(64))) double stack_mag_dbl[2048]; /* 16 KB */
    double* heap_mag_dbl = NULL;
    double* mag_dbl = stack_mag_dbl;

    if (k_span > (int32_t)(sizeof(stack_mag_dbl) / sizeof(stack_mag_dbl[0]))) {
        heap_mag_dbl = (double*)malloc((size_t)k_span * sizeof(double));
        if (heap_mag_dbl == NULL) {
            return -1;
        }
        mag_dbl = heap_mag_dbl;
    }

    const double d_mag_scale = (double)mag_scale;
    const double d_clip_val  = (double)clip_val;
    const double d_drc_c     = (double)drc_c;

    for (int32_t t = 0; t < n_frames; ++t) {
        size_t base = (size_t)t * (size_t)n_bins;
        for (int32_t k = k_min; k < k_max; ++k) {
            mag_dbl[k - k_min] = hypot((double)spec_re[base + (size_t)k], (double)spec_im[base + (size_t)k]) * d_mag_scale;
        }
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            double acc = 0.0;
            if (rl > 0) {
                int32_t ks = row_k_start[m] - k_min;
                int32_t ro = row_offset[m];
                for (int32_t j = 0; j < rl; ++j) {
                    acc += (double)weights[ro + j] * mag_dbl[ks + j];
                }
            }
            double clamped = (acc > d_clip_val) ? acc : d_clip_val;
            out_mel[(size_t)m * (size_t)n_frames + (size_t)t] = (float)log(clamped * d_drc_c);
        }
    }

    if (heap_mag_dbl != NULL) {
        free(heap_mag_dbl);
    }
    return 0;
}

/* Compute magnitudes for 16 full frames and transpose into dst[k_rel * dst_stride + dst_col_offset]. */
static inline void compute_transpose_16frames(
    const float* re_base,
    const float* im_base,
    size_t stride_bins,
    int32_t k_span,
    float* dst_slab,
    size_t dst_stride,
    size_t dst_col_offset,
    __m512 v_zero,
    __m512 v_half_scale,
    __m512 v_1p5_scale
) {
    int32_t k = 0;
    for (; k + 16 <= k_span; k += 16) {
        __m512 reg[16];
        for (int32_t r = 0; r < 16; ++r) {
            size_t off = (size_t)r * stride_bins + (size_t)k;
            __m512 vre = _mm512_loadu_ps(re_base + off);
            __m512 vim = _mm512_loadu_ps(im_base + off);
            reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
        }
        transpose_16x16_ps(reg);
        float* dst = dst_slab + (size_t)k * dst_stride + dst_col_offset;
        for (int32_t c = 0; c < 16; ++c) {
            _mm512_store_ps(dst + (size_t)c * dst_stride, reg[c]);
        }
    }
    if (k < k_span) {
        int32_t rem_k = k_span - k;
        __mmask16 k_mask = (__mmask16)((1u << rem_k) - 1u);
        __m512 reg[16];
        for (int32_t r = 0; r < 16; ++r) {
            size_t off = (size_t)r * stride_bins + (size_t)k;
            __m512 vre = _mm512_maskz_loadu_ps(k_mask, re_base + off);
            __m512 vim = _mm512_maskz_loadu_ps(k_mask, im_base + off);
            reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
        }
        transpose_16x16_ps(reg);
        float* dst = dst_slab + (size_t)k * dst_stride + dst_col_offset;
        for (int32_t c = 0; c < rem_k; ++c) {
            _mm512_store_ps(dst + (size_t)c * dst_stride, reg[c]);
        }
    }
}

__declspec(dllexport) int32_t melos_mel_drc_kernel(
    const float* spec_re,
    const float* spec_im,
    int32_t n_frames,
    int32_t n_bins,
    const int32_t* row_k_start,
    const int32_t* row_offset,
    const int32_t* row_len,
    int32_t n_mels,
    const float* weights,
    int32_t n_weights,
    float mag_scale,
    float clip_val,
    float drc_c,
    float* out_mel
) {
    /* 1. Scalar contract & range guards (NaN fails comparisons -> -1). */
    if (n_frames < 0 || n_frames > 65536) return -1;
    if (n_bins < 1 || n_bins > 8192) return -1;
    if (n_mels < 1 || n_mels > 512) return -1;
    if (n_weights < 0 || n_weights > 262144) return -1;
    if (!(mag_scale >= 0.0f && mag_scale <= 1000.0f)) return -1;
    if (!(clip_val >= 1e-12f && clip_val <= 10.0f)) return -1;
    if (!(drc_c >= 1e-6f && drc_c <= 1000.0f)) return -1;

    /* 2. Pointer non-NULL guards when length > 0. */
    if (row_k_start == NULL || row_offset == NULL || row_len == NULL) return -1;
    if (n_weights > 0 && weights == NULL) return -1;
    if (n_frames > 0) {
        if (spec_re == NULL || spec_im == NULL || out_mel == NULL) return -1;
    }

    /* 3. Sparse row interval bounds validation + active bin span [k_min, k_max). */
    int32_t k_min = n_bins;
    int32_t k_max = 0;
    for (int32_t m = 0; m < n_mels; ++m) {
        int32_t rl = row_len[m];
        if (rl < 0) return -1;
        if (rl > 0) {
            int32_t ks = row_k_start[m];
            int32_t ro = row_offset[m];
            if (rl > n_bins || ks < 0 || ks > n_bins - rl) return -1;
            if (rl > n_weights || ro < 0 || ro > n_weights - rl) return -1;
            if (ks < k_min) k_min = ks;
            if (ks + rl > k_max) k_max = ks + rl;
        }
    }

    /* 4. Finiteness, range, and sign validation of weights. */
    float max_abs_w = 0.0f;
    int has_neg_w = 0;
    if (n_weights > 0) {
        if (!check_weights_finite_range(weights, (size_t)n_weights, &max_abs_w, &has_neg_w)) {
            return -1;
        }
    }

    if (n_frames == 0) {
        return 0;
    }

    /* 5. Finiteness & max-abs validation of spec_re and spec_im before writing out_mel. */
    const size_t spec_len = (size_t)n_frames * (size_t)n_bins;
    float max_abs_re = 0.0f;
    float max_abs_im = 0.0f;
    if (!check_finite_and_maxabs(spec_re, spec_len, &max_abs_re)) return -1;
    if (!check_finite_and_maxabs(spec_im, spec_len, &max_abs_im)) return -1;

    /* 6. Fast constant fill if no Mel band uses any bin or mag_scale == 0. */
    const int32_t k_span = (k_max > k_min) ? (k_max - k_min) : 0;
    if (k_span == 0 || mag_scale == 0.0f) {
        const float fill_val = (float)log((double)clip_val * (double)drc_c);
        const __m512 v_fill = _mm512_set1_ps(fill_val);
        const size_t out_len = (size_t)n_mels * (size_t)n_frames;
        size_t i = 0;
        for (; i + 16 <= out_len; i += 16) {
            _mm512_storeu_ps(out_mel + i, v_fill);
        }
        if (i < out_len) {
            __mmask16 tail_mask = (__mmask16)((1u << (out_len - i)) - 1u);
            _mm512_mask_storeu_ps(out_mel + i, tail_mask, v_fill);
        }
        return 0;
    }

    /* 7. Dynamic range, subnormal scale, & cancellation guard -> exact double-precision fallback. */
    const float max_abs_spec = (max_abs_re > max_abs_im) ? max_abs_re : max_abs_im;
    const double d_max_mag = (double)max_abs_spec * 1.4142135623730951 * (double)mag_scale;
    const double weight_scale_bound = (double)max_abs_w * (double)mag_scale * (double)n_bins;
    const double d_max_acc = d_max_mag * (double)max_abs_w * (double)n_bins;
    if (has_neg_w
        || mag_scale < 1e-35f
        || max_abs_spec >= 1e18f
        || d_max_mag >= 1e30
        || d_max_acc >= 1e34
        || (weight_scale_bound * 1e-18 > (double)clip_val * 1e-5)) {
        return melos_mel_drc_double_fallback(
            spec_re, spec_im, n_frames, n_bins,
            row_k_start, row_offset, row_len, n_mels,
            weights, mag_scale, clip_val, drc_c, out_mel,
            k_min, k_max
        );
    }

    /* 8. Thread-safe 64-byte aligned L2 scratch slab (160 KB stack + aligned heap fallback). */
    __attribute__((aligned(64))) float stack_mag_tile[1280 * 32];
    const size_t tile_cols = (n_frames >= 32) ? 32u : 16u;
    const size_t need_floats = (size_t)k_span * tile_cols;
    void* heap_mag_raw = NULL;
    float* mag_tile = stack_mag_tile;
    if (need_floats > (sizeof(stack_mag_tile) / sizeof(stack_mag_tile[0]))) {
        heap_mag_raw = malloc(need_floats * sizeof(float) + 64u);
        if (heap_mag_raw == NULL) {
            return -1;
        }
        mag_tile = (float*)(((uintptr_t)heap_mag_raw + 63u) & ~(uintptr_t)63u);
    }

    /* Main AVX-512 tiled path: T_TILE = 32 frames. */
    const __m512 v_zero       = _mm512_setzero_ps();
    const __m512 v_half_scale = _mm512_set1_ps(0.5f * mag_scale);
    const __m512 v_1p5_scale  = _mm512_set1_ps(1.5f * mag_scale);
    const __m512 v_clip_val   = _mm512_set1_ps(clip_val);
    const __m512 v_log_drc_c  = _mm512_set1_ps((float)log((double)drc_c));
    const size_t stride_bins   = (size_t)n_bins;
    const size_t stride_frames = (size_t)n_frames;

    int32_t t0 = 0;
    for (; t0 + 32 <= n_frames; t0 += 32) {
        const float* re_base0 = spec_re + (size_t)t0 * stride_bins + (size_t)k_min;
        const float* im_base0 = spec_im + (size_t)t0 * stride_bins + (size_t)k_min;

        /* Split 16-frame passes keep active strided streams at 32 (within Tiger Lake 64-entry L1 DTLB). */
        compute_transpose_16frames(
            re_base0, im_base0, stride_bins, k_span,
            mag_tile, 32u, 0u, v_zero, v_half_scale, v_1p5_scale
        );
        compute_transpose_16frames(
            re_base0 + 16u * stride_bins, im_base0 + 16u * stride_bins, stride_bins, k_span,
            mag_tile, 32u, 16u, v_zero, v_half_scale, v_1p5_scale
        );

        /* Sparse Mel projection (4-accumulator FMA) + dual-vector logf + 128-byte contiguous store. */
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc_lo = v_zero;
            __m512 acc_hi = v_zero;
            if (rl > 0) {
                const float* w_ptr = weights + (size_t)row_offset[m];
                const float* m_ptr = mag_tile + (size_t)(row_k_start[m] - k_min) * 32u;
                __m512 a0_lo = v_zero;
                __m512 a0_hi = v_zero;
                __m512 a1_lo = v_zero;
                __m512 a1_hi = v_zero;
                int32_t j = 0;
                for (; j + 2 <= rl; j += 2) {
                    __m512 w0 = _mm512_set1_ps(w_ptr[j]);
                    __m512 w1 = _mm512_set1_ps(w_ptr[j + 1]);
                    const float* mp0 = m_ptr + (size_t)j * 32u;
                    a0_lo = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0), a0_lo);
                    a0_hi = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0 + 16), a0_hi);
                    a1_lo = _mm512_fmadd_ps(w1, _mm512_load_ps(mp0 + 32), a1_lo);
                    a1_hi = _mm512_fmadd_ps(w1, _mm512_load_ps(mp0 + 48), a1_hi);
                }
                if (j < rl) {
                    __m512 w0 = _mm512_set1_ps(w_ptr[j]);
                    const float* mp0 = m_ptr + (size_t)j * 32u;
                    a0_lo = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0), a0_lo);
                    a0_hi = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0 + 16), a0_hi);
                }
                acc_lo = _mm512_add_ps(a0_lo, a1_lo);
                acc_hi = _mm512_add_ps(a0_hi, a1_hi);
            }

            acc_lo = _mm512_max_ps(acc_lo, v_clip_val);
            acc_hi = _mm512_max_ps(acc_hi, v_clip_val);

            __m512 res_lo, res_hi;
            avx512_fast_log_add_x2_ps(acc_lo, acc_hi, v_log_drc_c, &res_lo, &res_hi);

            float* out_row = out_mel + (size_t)m * stride_frames + (size_t)t0;
            _mm512_storeu_ps(out_row, res_lo);
            _mm512_storeu_ps(out_row + 16, res_hi);
        }
    }

    /* 9. Remaining 16-frame tile (if n_frames - t0 >= 16). */
    if (t0 + 16 <= n_frames) {
        const float* re_base = spec_re + (size_t)t0 * stride_bins + (size_t)k_min;
        const float* im_base = spec_im + (size_t)t0 * stride_bins + (size_t)k_min;
        compute_transpose_16frames(
            re_base, im_base, stride_bins, k_span,
            mag_tile, 16u, 0u, v_zero, v_half_scale, v_1p5_scale
        );

        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc = v_zero;
            if (rl > 0) {
                const float* w_ptr = weights + (size_t)row_offset[m];
                const float* m_ptr = mag_tile + (size_t)(row_k_start[m] - k_min) * 16u;
                __m512 a0 = v_zero;
                __m512 a1 = v_zero;
                __m512 a2 = v_zero;
                __m512 a3 = v_zero;
                int32_t j = 0;
                for (; j + 4 <= rl; j += 4) {
                    const float* mp = m_ptr + (size_t)j * 16u;
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(mp +  0), a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(mp + 16), a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(mp + 32), a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(mp + 48), a3);
                }
                for (; j < rl; ++j) {
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), a0);
                }
                acc = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            }
            acc = _mm512_max_ps(acc, v_clip_val);
            __m512 res = avx512_fast_log_add_ps(acc, v_log_drc_c);
            _mm512_storeu_ps(out_mel + (size_t)m * stride_frames + (size_t)t0, res);
        }
        t0 += 16;
    }

    /* 10. Final tail frames (1..15 frames), zero-padded in mag_tile[k_rel * 16] with masked store. */
    if (t0 < n_frames) {
        const int32_t cur_t = n_frames - t0;
        const __mmask16 t_mask = (__mmask16)((1u << cur_t) - 1u);
        const float* re_base = spec_re + (size_t)t0 * stride_bins + (size_t)k_min;
        const float* im_base = spec_im + (size_t)t0 * stride_bins + (size_t)k_min;

        int32_t k = 0;
        for (; k + 16 <= k_span; k += 16) {
            __m512 reg[16];
            for (int32_t r = 0; r < cur_t; ++r) {
                size_t off = (size_t)r * stride_bins + (size_t)k;
                __m512 vre = _mm512_loadu_ps(re_base + off);
                __m512 vim = _mm512_loadu_ps(im_base + off);
                reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
            }
            for (int32_t r = cur_t; r < 16; ++r) {
                reg[r] = v_zero;
            }
            transpose_16x16_ps(reg);
            float* dst = mag_tile + (size_t)k * 16u;
            for (int32_t c = 0; c < 16; ++c) {
                _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
            }
        }
        if (k < k_span) {
            int32_t rem_k = k_span - k;
            __mmask16 k_mask = (__mmask16)((1u << rem_k) - 1u);
            __m512 reg[16];
            for (int32_t r = 0; r < cur_t; ++r) {
                size_t off = (size_t)r * stride_bins + (size_t)k;
                __m512 vre = _mm512_maskz_loadu_ps(k_mask, re_base + off);
                __m512 vim = _mm512_maskz_loadu_ps(k_mask, im_base + off);
                reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
            }
            for (int32_t r = cur_t; r < 16; ++r) {
                reg[r] = v_zero;
            }
            transpose_16x16_ps(reg);
            float* dst = mag_tile + (size_t)k * 16u;
            for (int32_t c = 0; c < rem_k; ++c) {
                _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
            }
        }

        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc = v_zero;
            if (rl > 0) {
                const float* w_ptr = weights + (size_t)row_offset[m];
                const float* m_ptr = mag_tile + (size_t)(row_k_start[m] - k_min) * 16u;
                __m512 a0 = v_zero;
                __m512 a1 = v_zero;
                __m512 a2 = v_zero;
                __m512 a3 = v_zero;
                int32_t j = 0;
                for (; j + 4 <= rl; j += 4) {
                    const float* mp = m_ptr + (size_t)j * 16u;
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(mp +  0), a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(mp + 16), a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(mp + 32), a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(mp + 48), a3);
                }
                for (; j < rl; ++j) {
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), a0);
                }
                acc = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            }
            acc = _mm512_max_ps(acc, v_clip_val);
            __m512 res = avx512_fast_log_add_ps(acc, v_log_drc_c);
            _mm512_mask_storeu_ps(out_mel + (size_t)m * stride_frames + (size_t)t0, t_mask, res);
        }
    }

    if (heap_mag_raw != NULL) {
        free(heap_mag_raw);
    }
    return 0;
}
