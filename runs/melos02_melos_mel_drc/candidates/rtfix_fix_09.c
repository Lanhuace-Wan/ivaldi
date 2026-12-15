#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f32_to_u32(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline int check_weights_f32(
    const float* data,
    size_t n,
    float* out_max_abs,
    int* out_has_neg
) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 v_zero = _mm512_setzero_ps();
    __m512i vmax0 = _mm512_setzero_si512();
    __m512i vmax1 = _mm512_setzero_si512();
    __mmask16 neg_mask = 0;

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 f0 = _mm512_loadu_ps(data + i);
        __m512 f1 = _mm512_loadu_ps(data + i + 16);
        __m512i a0 = _mm512_and_si512(_mm512_castps_si512(f0), abs_mask);
        __m512i a1 = _mm512_and_si512(_mm512_castps_si512(f1), abs_mask);
        vmax0 = _mm512_max_epu32(vmax0, a0);
        vmax1 = _mm512_max_epu32(vmax1, a1);
        neg_mask |= _mm512_cmp_ps_mask(f0, v_zero, _CMP_LT_OQ);
        neg_mask |= _mm512_cmp_ps_mask(f1, v_zero, _CMP_LT_OQ);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 f0 = _mm512_loadu_ps(data + i);
        __m512i a0 = _mm512_and_si512(_mm512_castps_si512(f0), abs_mask);
        vmax0 = _mm512_max_epu32(vmax0, a0);
        neg_mask |= _mm512_cmp_ps_mask(f0, v_zero, _CMP_LT_OQ);
    }

    uint32_t max_u = _mm512_reduce_max_epu32(_mm512_max_epu32(vmax0, vmax1));
    int has_neg = (neg_mask != 0);
    for (; i < n; ++i) {
        float v = data[i];
        uint32_t au = f32_to_u32(v) & 0x7FFFFFFFu;
        if (au > max_u) {
            max_u = au;
        }
        if (v < 0.0f) {
            has_neg = 1;
        }
    }
    if (max_u >= 0x7F800000u) {
        return 0;
    }
    *out_max_abs = u32_to_f32(max_u);
    *out_has_neg = has_neg;
    return 1;
}

static inline int check_spec_finite_and_range(
    const float* spec_re,
    const float* spec_im,
    size_t n,
    int* out_has_huge
) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512i vmax0 = _mm512_setzero_si512();
    __m512i vmax1 = _mm512_setzero_si512();
    __m512i vmax2 = _mm512_setzero_si512();
    __m512i vmax3 = _mm512_setzero_si512();

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i r0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(spec_re + i)), abs_mask);
        __m512i r1 = _mm512_and_si512(_mm512_loadu_si512((const void*)(spec_re + i + 16)), abs_mask);
        __m512i m0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(spec_im + i)), abs_mask);
        __m512i m1 = _mm512_and_si512(_mm512_loadu_si512((const void*)(spec_im + i + 16)), abs_mask);
        vmax0 = _mm512_max_epu32(vmax0, r0);
        vmax1 = _mm512_max_epu32(vmax1, r1);
        vmax2 = _mm512_max_epu32(vmax2, m0);
        vmax3 = _mm512_max_epu32(vmax3, m1);
    }
    for (; i + 16 <= n; i += 16) {
        __m512i r0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(spec_re + i)), abs_mask);
        __m512i m0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(spec_im + i)), abs_mask);
        vmax0 = _mm512_max_epu32(vmax0, r0);
        vmax2 = _mm512_max_epu32(vmax2, m0);
    }

    __m512i vmax = _mm512_max_epu32(_mm512_max_epu32(vmax0, vmax1), _mm512_max_epu32(vmax2, vmax3));
    uint32_t max_u = _mm512_reduce_max_epu32(vmax);
    for (; i < n; ++i) {
        uint32_t ru = f32_to_u32(spec_re[i]) & 0x7FFFFFFFu;
        uint32_t mu = f32_to_u32(spec_im[i]) & 0x7FFFFFFFu;
        if (ru > max_u) max_u = ru;
        if (mu > max_u) max_u = mu;
    }
    if (max_u >= 0x7F800000u) {
        return 0;
    }
    *out_has_huge = (max_u >= 0x5D800000u);
    return 1;
}

static inline uint32_t scan_slice_max_abs_u32(
    const float* re_p,
    const float* im_p,
    int32_t len
) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    uint32_t max_u = 0;
    int32_t i = 0;
    if (len >= 16) {
        __m512i vmax0 = _mm512_setzero_si512();
        __m512i vmax1 = _mm512_setzero_si512();
        for (; i + 16 <= len; i += 16) {
            vmax0 = _mm512_max_epu32(vmax0, _mm512_and_si512(_mm512_loadu_si512((const void*)(re_p + i)), abs_mask));
            vmax1 = _mm512_max_epu32(vmax1, _mm512_and_si512(_mm512_loadu_si512((const void*)(im_p + i)), abs_mask));
        }
        max_u = _mm512_reduce_max_epu32(_mm512_max_epu32(vmax0, vmax1));
    }
    for (; i < len; ++i) {
        uint32_t ru = f32_to_u32(re_p[i]) & 0x7FFFFFFFu;
        uint32_t mu = f32_to_u32(im_p[i]) & 0x7FFFFFFFu;
        if (ru > max_u) max_u = ru;
        if (mu > max_u) max_u = mu;
    }
    return max_u;
}

static inline __m512 avx512_fast_hypot_scale_ps(
    __m512 re,
    __m512 im,
    __m512 v_zero,
    __m512 v_half_scale,
    __m512 v_1p5_scale
) {
    __m512 x = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
    __mmask16 nz = _mm512_cmp_ps_mask(x, v_zero, _CMP_GT_OQ);
    __m512 r0 = _mm512_rsqrt14_ps(x);
    __m512 xr0 = _mm512_mul_ps(x, r0);
    __m512 half_s_xr0 = _mm512_mul_ps(xr0, v_half_scale);
    __m512 t = _mm512_fnmadd_ps(half_s_xr0, r0, v_1p5_scale);
    return _mm512_maskz_mul_ps(nz, xr0, t);
}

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

static inline __m512 avx512_fast_log_add_ps(__m512 x, __m512 v_log_drc_c) {
    const __m512i offset = _mm512_set1_epi32(0x3F3504F3);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_c3 = _mm512_set1_ps(0.333333343f);
    const __m512 v_c5 = _mm512_set1_ps(0.200000003f);
    const __m512 v_c7 = _mm512_set1_ps(0.142857149f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);

    __m512i ix = _mm512_castps_si512(x);
    __m512i ix_adj = _mm512_sub_epi32(ix, offset);
    __m512i e_i = _mm512_srai_epi32(ix_adj, 23);
    __m512 m = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(ix_adj, mant_mask), offset));

    __m512 m_minus_1 = _mm512_sub_ps(m, v_one);
    __m512 m_plus_1 = _mm512_add_ps(m, v_one);
    __m512 inv = _mm512_rcp14_ps(m_plus_1);
    inv = _mm512_mul_ps(inv, _mm512_fnmadd_ps(m_plus_1, inv, v_two));
    __m512 u = _mm512_mul_ps(m_minus_1, inv);
    __m512 two_u = _mm512_add_ps(u, u);
    __m512 s = _mm512_mul_ps(u, u);

    __m512 p = _mm512_fmadd_ps(s, v_c7, v_c5);
    p = _mm512_fmadd_ps(s, p, v_c3);
    __m512 log_m = _mm512_fmadd_ps(_mm512_mul_ps(two_u, s), p, two_u);

    __m512 fe = _mm512_cvtepi32_ps(e_i);
    __m512 res = _mm512_fmadd_ps(fe, v_ln2_lo, log_m);
    res = _mm512_fmadd_ps(fe, v_ln2_hi, res);
    return _mm512_add_ps(res, v_log_drc_c);
}

static inline void avx512_fast_log_add_ps_x2(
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
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);

    __m512i ix_adj0 = _mm512_sub_epi32(_mm512_castps_si512(x0), offset);
    __m512i ix_adj1 = _mm512_sub_epi32(_mm512_castps_si512(x1), offset);
    __m512i e_i0 = _mm512_srai_epi32(ix_adj0, 23);
    __m512i e_i1 = _mm512_srai_epi32(ix_adj1, 23);
    __m512 m0 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(ix_adj0, mant_mask), offset));
    __m512 m1 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(ix_adj1, mant_mask), offset));

    __m512 m_minus_1_0 = _mm512_sub_ps(m0, v_one);
    __m512 m_minus_1_1 = _mm512_sub_ps(m1, v_one);
    __m512 m_plus_1_0 = _mm512_add_ps(m0, v_one);
    __m512 m_plus_1_1 = _mm512_add_ps(m1, v_one);

    __m512 inv0 = _mm512_rcp14_ps(m_plus_1_0);
    __m512 inv1 = _mm512_rcp14_ps(m_plus_1_1);
    inv0 = _mm512_mul_ps(inv0, _mm512_fnmadd_ps(m_plus_1_0, inv0, v_two));
    inv1 = _mm512_mul_ps(inv1, _mm512_fnmadd_ps(m_plus_1_1, inv1, v_two));

    __m512 u0 = _mm512_mul_ps(m_minus_1_0, inv0);
    __m512 u1 = _mm512_mul_ps(m_minus_1_1, inv1);
    __m512 two_u0 = _mm512_add_ps(u0, u0);
    __m512 two_u1 = _mm512_add_ps(u1, u1);
    __m512 s0 = _mm512_mul_ps(u0, u0);
    __m512 s1 = _mm512_mul_ps(u1, u1);

    __m512 p0 = _mm512_fmadd_ps(s0, v_c7, v_c5);
    __m512 p1 = _mm512_fmadd_ps(s1, v_c7, v_c5);
    p0 = _mm512_fmadd_ps(s0, p0, v_c3);
    p1 = _mm512_fmadd_ps(s1, p1, v_c3);

    __m512 log_m0 = _mm512_fmadd_ps(_mm512_mul_ps(two_u0, s0), p0, two_u0);
    __m512 log_m1 = _mm512_fmadd_ps(_mm512_mul_ps(two_u1, s1), p1, two_u1);

    __m512 fe0 = _mm512_cvtepi32_ps(e_i0);
    __m512 fe1 = _mm512_cvtepi32_ps(e_i1);
    __m512 res0 = _mm512_fmadd_ps(fe0, v_ln2_lo, log_m0);
    __m512 res1 = _mm512_fmadd_ps(fe1, v_ln2_lo, log_m1);
    res0 = _mm512_fmadd_ps(fe0, v_ln2_hi, res0);
    res1 = _mm512_fmadd_ps(fe1, v_ln2_hi, res1);
    *out0 = _mm512_add_ps(res0, v_log_drc_c);
    *out1 = _mm512_add_ps(res1, v_log_drc_c);
}

static inline __m512 dot_mel_band_16(
    const float* w_ptr,
    const float* m_ptr,
    int32_t rl,
    __m512 v_zero
) {
    if (rl <= 0) {
        return v_zero;
    }
    if (rl < 4) {
        __m512 acc = _mm512_mul_ps(_mm512_set1_ps(w_ptr[0]), _mm512_load_ps(m_ptr));
        for (int32_t j = 1; j < rl; ++j) {
            acc = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), acc);
        }
        return acc;
    }
    __m512 acc0 = _mm512_mul_ps(_mm512_set1_ps(w_ptr[0]), _mm512_load_ps(m_ptr + 0u));
    __m512 acc1 = _mm512_mul_ps(_mm512_set1_ps(w_ptr[1]), _mm512_load_ps(m_ptr + 16u));
    __m512 acc2 = _mm512_mul_ps(_mm512_set1_ps(w_ptr[2]), _mm512_load_ps(m_ptr + 32u));
    __m512 acc3 = _mm512_mul_ps(_mm512_set1_ps(w_ptr[3]), _mm512_load_ps(m_ptr + 48u));
    int32_t j = 4;
    for (; j + 4 <= rl; j += 4) {
        acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(m_ptr + (size_t)(j + 0) * 16u), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(m_ptr + (size_t)(j + 1) * 16u), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(m_ptr + (size_t)(j + 2) * 16u), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(m_ptr + (size_t)(j + 3) * 16u), acc3);
    }
    if (j + 2 <= rl) {
        acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(m_ptr + (size_t)(j + 0) * 16u), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(m_ptr + (size_t)(j + 1) * 16u), acc1);
        j += 2;
    }
    if (j < rl) {
        acc2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), acc2);
    }
    return _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
}

static int compute_frames_safe_double(
    const float* spec_re,
    const float* spec_im,
    int32_t t_start,
    int32_t t_end,
    int32_t n_frames,
    int32_t n_bins,
    int32_t k_min,
    int32_t k_span,
    const int32_t* row_k_start,
    const int32_t* row_offset,
    const int32_t* row_len,
    int32_t n_mels,
    const float* weights,
    float mag_scale,
    float clip_val,
    float drc_c,
    float* out_dst
) {
    double* mag_d = (double*)malloc((size_t)k_span * sizeof(double));
    if (mag_d == NULL) {
        return 0;
    }
    double d_scale = (double)mag_scale;
    __m512d v_scale_d = _mm512_set1_pd(d_scale);
    double d_clip = (double)clip_val;
    double d_drc_c = (double)drc_c;

    for (int32_t t = t_start; t < t_end; ++t) {
        const float* re_row = spec_re + (size_t)t * (size_t)n_bins + (size_t)k_min;
        const float* im_row = spec_im + (size_t)t * (size_t)n_bins + (size_t)k_min;
        int32_t k = 0;
        for (; k + 8 <= k_span; k += 8) {
            __m512d re_d = _mm512_cvtps_pd(_mm256_loadu_ps(re_row + k));
            __m512d im_d = _mm512_cvtps_pd(_mm256_loadu_ps(im_row + k));
            __m512d sq = _mm512_fmadd_pd(re_d, re_d, _mm512_mul_pd(im_d, im_d));
            _mm512_storeu_pd(mag_d + k, _mm512_mul_pd(_mm512_sqrt_pd(sq), v_scale_d));
        }
        for (; k < k_span; ++k) {
            double re_d = (double)re_row[k];
            double im_d = (double)im_row[k];
            mag_d[k] = sqrt(re_d * re_d + im_d * im_d) * d_scale;
        }
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            double acc = 0.0;
            if (rl > 0) {
                int32_t ks = row_k_start[m] - k_min;
                int32_t ro = row_offset[m];
                for (int32_t j = 0; j < rl; ++j) {
                    acc += (double)weights[ro + j] * mag_d[ks + j];
                }
            }
            double clamped = (acc > d_clip) ? acc : d_clip;
            out_dst[(size_t)m * (size_t)n_frames + (size_t)t] = (float)log(clamped * d_drc_c);
        }
    }
    free(mag_d);
    return 1;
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
    // 1. Scalar contract guards
    if (n_frames < 0 || n_frames > 65536) return -1;
    if (n_bins < 1 || n_bins > 8192) return -1;
    if (n_mels < 1 || n_mels > 512) return -1;
    if (n_weights < 0 || n_weights > 262144) return -1;
    if (!(mag_scale >= 0.0f && mag_scale <= 1000.0f)) return -1;
    if (!(clip_val >= 1e-12f && clip_val <= 10.0f)) return -1;
    if (!(drc_c >= 1e-6f && drc_c <= 1000.0f)) return -1;

    // 2. Pointer non-NULL guards
    size_t spec_len = (size_t)n_frames * (size_t)n_bins;
    size_t out_len = (size_t)n_mels * (size_t)n_frames;
    if (spec_len > 0 && (spec_re == NULL || spec_im == NULL)) return -1;
    if (row_k_start == NULL || row_offset == NULL || row_len == NULL) return -1;
    if (n_weights > 0 && weights == NULL) return -1;
    if (out_len > 0 && out_mel == NULL) return -1;

    // 3. Validate sparse row intervals and compute active bin range [k_min, k_max)
    int32_t k_min = n_bins;
    int32_t k_max = 0;
    for (int32_t m = 0; m < n_mels; ++m) {
        int32_t rl = row_len[m];
        if (rl < 0) return -1;
        if (rl > 0) {
            int32_t ks = row_k_start[m];
            int32_t ro = row_offset[m];
            if (ks < 0 || rl > n_bins || ks > n_bins - rl) return -1;
            if (ro < 0 || rl > n_weights || ro > n_weights - rl) return -1;
            if (ks < k_min) k_min = ks;
            if (ks + rl > k_max) k_max = ks + rl;
        }
    }

    // 4. Validate weights finiteness, max_abs, and sign
    float max_abs_weight = 0.0f;
    int has_neg_weight = 0;
    if (n_weights > 0) {
        if (!check_weights_f32(weights, (size_t)n_weights, &max_abs_weight, &has_neg_weight)) {
            return -1;
        }
    }

    if (n_frames == 0) {
        return 0;
    }

    int32_t k_span = (k_max > k_min) ? (k_max - k_min) : 0;

    // 5. Degenerate constant-output fast path (must still validate spec finiteness)
    if (k_span == 0 || mag_scale == 0.0f) {
        int dummy_huge = 0;
        if (!check_spec_finite_and_range(spec_re, spec_im, spec_len, &dummy_huge)) {
            return -1;
        }
        float const_val = (float)log((double)clip_val * (double)drc_c);
        __m512 v_const = _mm512_set1_ps(const_val);
        size_t i = 0;
        for (; i + 16 <= out_len; i += 16) {
            _mm512_storeu_ps(out_mel + i, v_const);
        }
        if (i < out_len) {
            __mmask16 tail_mask = (__mmask16)((1u << (out_len - i)) - 1u);
            _mm512_mask_storeu_ps(out_mel + i, tail_mask, v_const);
        }
        return 0;
    }

    // 6. Global safe double-precision path for tiny/subnormal mag_scale, extreme weights, or negative weights
    double weight_scale_bound = (double)max_abs_weight * (double)mag_scale * (double)n_bins;
    int force_safe_double = has_neg_weight
        || (mag_scale < 1e-18f)
        || (weight_scale_bound > 1e15)
        || (weight_scale_bound * 1e-18 > (double)clip_val * 1e-6);

    if (force_safe_double) {
        int dummy_huge = 0;
        if (!check_spec_finite_and_range(spec_re, spec_im, spec_len, &dummy_huge)) {
            return -1;
        }
        if (!compute_frames_safe_double(
                spec_re, spec_im, 0, n_frames, n_frames, n_bins, k_min, k_span,
                row_k_start, row_offset, row_len, n_mels, weights,
                mag_scale, clip_val, drc_c, out_mel)) {
            return -1;
        }
        return 0;
    }

    // 7. Decide whether to fuse spec validation into the single pass via L2-staged out_tmp
    int use_fused_staging = (out_len <= 1048576u) && (out_len < spec_len);
    int prechecked_has_huge = 0;
    if (!use_fused_staging) {
        if (!check_spec_finite_and_range(spec_re, spec_im, spec_len, &prechecked_has_huge)) {
            return -1;
        }
        if (prechecked_has_huge) {
            if (!compute_frames_safe_double(
                    spec_re, spec_im, 0, n_frames, n_frames, n_bins, k_min, k_span,
                    row_k_start, row_offset, row_len, n_mels, weights,
                    mag_scale, clip_val, drc_c, out_mel)) {
                return -1;
            }
            return 0;
        }
    }

    // 8. Allocate aligned mag_slab, L1D staging tmp_mag, and optional out_tmp
    _Alignas(64) float stack_slab[1040 * 16];
    _Alignas(64) float stack_out[24576];
    _Alignas(64) float tmp_mag[16][64];

    void* raw_slab_heap = NULL;
    float* mag_slab = stack_slab;
    if (k_span > 1040) {
        raw_slab_heap = malloc((size_t)k_span * 16u * sizeof(float) + 64u);
        if (raw_slab_heap == NULL) {
            return -1;
        }
        mag_slab = (float*)(((uintptr_t)raw_slab_heap + 63u) & ~(uintptr_t)63u);
    }

    float* out_heap = NULL;
    float* out_dst = out_mel;
    if (use_fused_staging) {
        if (out_len <= 24576u) {
            out_dst = stack_out;
        } else {
            out_heap = (float*)malloc(out_len * sizeof(float));
            if (out_heap == NULL) {
                if (raw_slab_heap != NULL) free(raw_slab_heap);
                return -1;
            }
            out_dst = out_heap;
        }
    }

    const __m512 v_zero = _mm512_setzero_ps();
    const __m512i v_abs_i = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 v_half_scale = _mm512_set1_ps(0.5f * mag_scale);
    const __m512 v_1p5_scale = _mm512_set1_ps(1.5f * mag_scale);
    const __m512 v_clip = _mm512_set1_ps(clip_val);
    const __m512 v_log_drc_c = _mm512_set1_ps((float)log((double)drc_c));
    const size_t stride_bins = (size_t)n_bins;
    const size_t stride_frames = (size_t)n_frames;
    const int32_t tail_bins = n_bins - k_max;

    for (int32_t t0 = 0; t0 < n_frames; t0 += 16) {
        int32_t rem_t = n_frames - t0;
        int32_t cur_t = (rem_t >= 16) ? 16 : rem_t;
        __mmask16 t_mask = (cur_t == 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << cur_t) - 1u);

        const float* re_frame_base = spec_re + (size_t)t0 * stride_bins;
        const float* im_frame_base = spec_im + (size_t)t0 * stride_bins;
        const float* re_base = re_frame_base + (size_t)k_min;
        const float* im_base = im_frame_base + (size_t)k_min;

        __m512i vmax0 = _mm512_setzero_si512();
        __m512i vmax1 = _mm512_setzero_si512();
        uint32_t unused_max_u = 0;

        if (use_fused_staging && (k_min > 0 || tail_bins > 0)) {
            for (int32_t r = 0; r < cur_t; ++r) {
                const float* rf = re_frame_base + (size_t)r * stride_bins;
                const float* imf = im_frame_base + (size_t)r * stride_bins;
                if (k_min > 0) {
                    uint32_t u = scan_slice_max_abs_u32(rf, imf, k_min);
                    if (u > unused_max_u) unused_max_u = u;
                }
                if (tail_bins > 0) {
                    uint32_t u = scan_slice_max_abs_u32(rf + k_max, imf + k_max, tail_bins);
                    if (u > unused_max_u) unused_max_u = u;
                }
            }
            if (unused_max_u >= 0x7F800000u) {
                if (out_heap != NULL) free(out_heap);
                if (raw_slab_heap != NULL) free(raw_slab_heap);
                return -1;
            }
        }

        // Step A: L1D-buffered linear-burst magnitude + fused finiteness/range check + 16x16 transpose
        int32_t k = 0;
        if (cur_t == 16) {
            for (; k + 64 <= k_span; k += 64) {
                for (int32_t r = 0; r < 16; ++r) {
                    const float* re_p = re_base + (size_t)r * stride_bins + (size_t)k;
                    const float* im_p = im_base + (size_t)r * stride_bins + (size_t)k;

                    __m512 re0 = _mm512_loadu_ps(re_p + 0);
                    __m512 im0 = _mm512_loadu_ps(im_p + 0);
                    __m512 re1 = _mm512_loadu_ps(re_p + 16);
                    __m512 im1 = _mm512_loadu_ps(im_p + 16);
                    if (use_fused_staging) {
                        __m512i a0 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re0), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im0), v_abs_i));
                        __m512i a1 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re1), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im1), v_abs_i));
                        vmax0 = _mm512_max_epu32(vmax0, a0);
                        vmax1 = _mm512_max_epu32(vmax1, a1);
                    }
                    _mm512_store_ps(tmp_mag[r] + 0,  avx512_fast_hypot_scale_ps(re0, im0, v_zero, v_half_scale, v_1p5_scale));
                    _mm512_store_ps(tmp_mag[r] + 16, avx512_fast_hypot_scale_ps(re1, im1, v_zero, v_half_scale, v_1p5_scale));

                    __m512 re2 = _mm512_loadu_ps(re_p + 32);
                    __m512 im2 = _mm512_loadu_ps(im_p + 32);
                    __m512 re3 = _mm512_loadu_ps(re_p + 48);
                    __m512 im3 = _mm512_loadu_ps(im_p + 48);
                    if (use_fused_staging) {
                        __m512i a2 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re2), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im2), v_abs_i));
                        __m512i a3 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re3), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im3), v_abs_i));
                        vmax0 = _mm512_max_epu32(vmax0, a2);
                        vmax1 = _mm512_max_epu32(vmax1, a3);
                    }
                    _mm512_store_ps(tmp_mag[r] + 32, avx512_fast_hypot_scale_ps(re2, im2, v_zero, v_half_scale, v_1p5_scale));
                    _mm512_store_ps(tmp_mag[r] + 48, avx512_fast_hypot_scale_ps(re3, im3, v_zero, v_half_scale, v_1p5_scale));
                }
                for (int32_t b = 0; b < 4; ++b) {
                    __m512 reg[16];
                    for (int32_t r = 0; r < 16; ++r) {
                        reg[r] = _mm512_load_ps(tmp_mag[r] + (size_t)b * 16u);
                    }
                    transpose_16x16_ps(reg);
                    float* dst = mag_slab + (size_t)(k + b * 16) * 16u;
                    for (int32_t c = 0; c < 16; ++c) {
                        _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
                    }
                }
            }
            for (; k + 16 <= k_span; k += 16) {
                __m512 reg[16];
                for (int32_t r = 0; r < 16; ++r) {
                    size_t off = (size_t)r * stride_bins + (size_t)k;
                    __m512 vre = _mm512_loadu_ps(re_base + off);
                    __m512 vim = _mm512_loadu_ps(im_base + off);
                    if (use_fused_staging) {
                        vmax0 = _mm512_max_epu32(vmax0, _mm512_and_si512(_mm512_castps_si512(vre), v_abs_i));
                        vmax1 = _mm512_max_epu32(vmax1, _mm512_and_si512(_mm512_castps_si512(vim), v_abs_i));
                    }
                    reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
                }
                transpose_16x16_ps(reg);
                float* dst = mag_slab + (size_t)k * 16u;
                for (int32_t c = 0; c < 16; ++c) {
                    _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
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
                    if (use_fused_staging) {
                        vmax0 = _mm512_max_epu32(vmax0, _mm512_and_si512(_mm512_castps_si512(vre), v_abs_i));
                        vmax1 = _mm512_max_epu32(vmax1, _mm512_and_si512(_mm512_castps_si512(vim), v_abs_i));
                    }
                    reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
                }
                transpose_16x16_ps(reg);
                float* dst = mag_slab + (size_t)k * 16u;
                for (int32_t c = 0; c < rem_k; ++c) {
                    _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
                }
            }
        } else {
            for (; k + 64 <= k_span; k += 64) {
                for (int32_t r = 0; r < cur_t; ++r) {
                    const float* re_p = re_base + (size_t)r * stride_bins + (size_t)k;
                    const float* im_p = im_base + (size_t)r * stride_bins + (size_t)k;

                    __m512 re0 = _mm512_loadu_ps(re_p + 0);
                    __m512 im0 = _mm512_loadu_ps(im_p + 0);
                    __m512 re1 = _mm512_loadu_ps(re_p + 16);
                    __m512 im1 = _mm512_loadu_ps(im_p + 16);
                    if (use_fused_staging) {
                        __m512i a0 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re0), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im0), v_abs_i));
                        __m512i a1 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re1), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im1), v_abs_i));
                        vmax0 = _mm512_max_epu32(vmax0, a0);
                        vmax1 = _mm512_max_epu32(vmax1, a1);
                    }
                    _mm512_store_ps(tmp_mag[r] + 0,  avx512_fast_hypot_scale_ps(re0, im0, v_zero, v_half_scale, v_1p5_scale));
                    _mm512_store_ps(tmp_mag[r] + 16, avx512_fast_hypot_scale_ps(re1, im1, v_zero, v_half_scale, v_1p5_scale));

                    __m512 re2 = _mm512_loadu_ps(re_p + 32);
                    __m512 im2 = _mm512_loadu_ps(im_p + 32);
                    __m512 re3 = _mm512_loadu_ps(re_p + 48);
                    __m512 im3 = _mm512_loadu_ps(im_p + 48);
                    if (use_fused_staging) {
                        __m512i a2 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re2), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im2), v_abs_i));
                        __m512i a3 = _mm512_max_epu32(_mm512_and_si512(_mm512_castps_si512(re3), v_abs_i),
                                                      _mm512_and_si512(_mm512_castps_si512(im3), v_abs_i));
                        vmax0 = _mm512_max_epu32(vmax0, a2);
                        vmax1 = _mm512_max_epu32(vmax1, a3);
                    }
                    _mm512_store_ps(tmp_mag[r] + 32, avx512_fast_hypot_scale_ps(re2, im2, v_zero, v_half_scale, v_1p5_scale));
                    _mm512_store_ps(tmp_mag[r] + 48, avx512_fast_hypot_scale_ps(re3, im3, v_zero, v_half_scale, v_1p5_scale));
                }
                for (int32_t b = 0; b < 4; ++b) {
                    __m512 reg[16];
                    for (int32_t r = 0; r < cur_t; ++r) {
                        reg[r] = _mm512_load_ps(tmp_mag[r] + (size_t)b * 16u);
                    }
                    for (int32_t r = cur_t; r < 16; ++r) {
                        reg[r] = v_zero;
                    }
                    transpose_16x16_ps(reg);
                    float* dst = mag_slab + (size_t)(k + b * 16) * 16u;
                    for (int32_t c = 0; c < 16; ++c) {
                        _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
                    }
                }
            }
            for (; k + 16 <= k_span; k += 16) {
                __m512 reg[16];
                for (int32_t r = 0; r < cur_t; ++r) {
                    size_t off = (size_t)r * stride_bins + (size_t)k;
                    __m512 vre = _mm512_loadu_ps(re_base + off);
                    __m512 vim = _mm512_loadu_ps(im_base + off);
                    if (use_fused_staging) {
                        vmax0 = _mm512_max_epu32(vmax0, _mm512_and_si512(_mm512_castps_si512(vre), v_abs_i));
                        vmax1 = _mm512_max_epu32(vmax1, _mm512_and_si512(_mm512_castps_si512(vim), v_abs_i));
                    }
                    reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
                }
                for (int32_t r = cur_t; r < 16; ++r) {
                    reg[r] = v_zero;
                }
                transpose_16x16_ps(reg);
                float* dst = mag_slab + (size_t)k * 16u;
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
                    if (use_fused_staging) {
                        vmax0 = _mm512_max_epu32(vmax0, _mm512_and_si512(_mm512_castps_si512(vre), v_abs_i));
                        vmax1 = _mm512_max_epu32(vmax1, _mm512_and_si512(_mm512_castps_si512(vim), v_abs_i));
                    }
                    reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
                }
                for (int32_t r = cur_t; r < 16; ++r) {
                    reg[r] = v_zero;
                }
                transpose_16x16_ps(reg);
                float* dst = mag_slab + (size_t)k * 16u;
                for (int32_t c = 0; c < rem_k; ++c) {
                    _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
                }
            }
        }

        if (use_fused_staging) {
            uint32_t tile_max_u = _mm512_reduce_max_epu32(_mm512_max_epu32(vmax0, vmax1));
            if (tile_max_u >= 0x7F800000u) {
                if (out_heap != NULL) free(out_heap);
                if (raw_slab_heap != NULL) free(raw_slab_heap);
                return -1;
            }
            if (tile_max_u >= 0x5D800000u) {
                if (!compute_frames_safe_double(
                        spec_re, spec_im, t0, t0 + cur_t, n_frames, n_bins, k_min, k_span,
                        row_k_start, row_offset, row_len, n_mels, weights,
                        mag_scale, clip_val, drc_c, out_dst)) {
                    if (out_heap != NULL) free(out_heap);
                    if (raw_slab_heap != NULL) free(raw_slab_heap);
                    return -1;
                }
                continue;
            }
        }

        // Step B: 2x-band-unrolled sparse Mel projection + interleaved minimax logf + store
        int32_t m = 0;
        if (cur_t == 16) {
            for (; m + 2 <= n_mels; m += 2) {
                int32_t rl0 = row_len[m + 0];
                int32_t rl1 = row_len[m + 1];
                __m512 lin0 = (rl0 > 0)
                    ? dot_mel_band_16(weights + (size_t)row_offset[m + 0],
                                      mag_slab + (size_t)(row_k_start[m + 0] - k_min) * 16u,
                                      rl0, v_zero)
                    : v_zero;
                __m512 lin1 = (rl1 > 0)
                    ? dot_mel_band_16(weights + (size_t)row_offset[m + 1],
                                      mag_slab + (size_t)(row_k_start[m + 1] - k_min) * 16u,
                                      rl1, v_zero)
                    : v_zero;

                __m512 c0 = _mm512_max_ps(lin0, v_clip);
                __m512 c1 = _mm512_max_ps(lin1, v_clip);
                __m512 log0, log1;
                avx512_fast_log_add_ps_x2(c0, c1, v_log_drc_c, &log0, &log1);
                _mm512_storeu_ps(out_dst + (size_t)(m + 0) * stride_frames + (size_t)t0, log0);
                _mm512_storeu_ps(out_dst + (size_t)(m + 1) * stride_frames + (size_t)t0, log1);
            }
            for (; m < n_mels; ++m) {
                int32_t rl = row_len[m];
                __m512 lin = (rl > 0)
                    ? dot_mel_band_16(weights + (size_t)row_offset[m],
                                      mag_slab + (size_t)(row_k_start[m] - k_min) * 16u,
                                      rl, v_zero)
                    : v_zero;
                __m512 log_out = avx512_fast_log_add_ps(_mm512_max_ps(lin, v_clip), v_log_drc_c);
                _mm512_storeu_ps(out_dst + (size_t)m * stride_frames + (size_t)t0, log_out);
            }
        } else {
            for (; m + 2 <= n_mels; m += 2) {
                int32_t rl0 = row_len[m + 0];
                int32_t rl1 = row_len[m + 1];
                __m512 lin0 = (rl0 > 0)
                    ? dot_mel_band_16(weights + (size_t)row_offset[m + 0],
                                      mag_slab + (size_t)(row_k_start[m + 0] - k_min) * 16u,
                                      rl0, v_zero)
                    : v_zero;
                __m512 lin1 = (rl1 > 0)
                    ? dot_mel_band_16(weights + (size_t)row_offset[m + 1],
                                      mag_slab + (size_t)(row_k_start[m + 1] - k_min) * 16u,
                                      rl1, v_zero)
                    : v_zero;

                __m512 c0 = _mm512_max_ps(lin0, v_clip);
                __m512 c1 = _mm512_max_ps(lin1, v_clip);
                __m512 log0, log1;
                avx512_fast_log_add_ps_x2(c0, c1, v_log_drc_c, &log0, &log1);
                _mm512_mask_storeu_ps(out_dst + (size_t)(m + 0) * stride_frames + (size_t)t0, t_mask, log0);
                _mm512_mask_storeu_ps(out_dst + (size_t)(m + 1) * stride_frames + (size_t)t0, t_mask, log1);
            }
            for (; m < n_mels; ++m) {
                int32_t rl = row_len[m];
                __m512 lin = (rl > 0)
                    ? dot_mel_band_16(weights + (size_t)row_offset[m],
                                      mag_slab + (size_t)(row_k_start[m] - k_min) * 16u,
                                      rl, v_zero)
                    : v_zero;
                __m512 log_out = avx512_fast_log_add_ps(_mm512_max_ps(lin, v_clip), v_log_drc_c);
                _mm512_mask_storeu_ps(out_dst + (size_t)m * stride_frames + (size_t)t0, t_mask, log_out);
            }
        }
    }

    if (use_fused_staging) {
        memcpy(out_mel, out_dst, out_len * sizeof(float));
    }

    if (out_heap != NULL) {
        free(out_heap);
    }
    if (raw_slab_heap != NULL) {
        free(raw_slab_heap);
    }
    return 0;
}