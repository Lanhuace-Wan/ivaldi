#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static inline int check_finite_and_max_abs_f32(
    const float* data,
    size_t n,
    float* out_max_abs
) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512 abs_mask_f = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 v_max0 = _mm512_setzero_ps();
    __m512 v_max1 = _mm512_setzero_ps();
    __mmask16 bad = 0;

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 f0 = _mm512_loadu_ps(data + i);
        __m512 f1 = _mm512_loadu_ps(data + i + 16);
        __m512i i0 = _mm512_castps_si512(f0);
        __m512i i1 = _mm512_castps_si512(f1);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(i0, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(i1, exp_mask), exp_mask);
        v_max0 = _mm512_max_ps(v_max0, _mm512_and_ps(f0, abs_mask_f));
        v_max1 = _mm512_max_ps(v_max1, _mm512_and_ps(f1, abs_mask_f));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 f0 = _mm512_loadu_ps(data + i);
        __m512i i0 = _mm512_castps_si512(f0);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(i0, exp_mask), exp_mask);
        v_max0 = _mm512_max_ps(v_max0, _mm512_and_ps(f0, abs_mask_f));
    }
    if (bad != 0) {
        return 0;
    }

    float max_abs = _mm512_reduce_max_ps(_mm512_max_ps(v_max0, v_max1));
    for (; i < n; ++i) {
        float v = data[i];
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

static inline int check_spec_finite_and_range(
    const float* spec_re,
    const float* spec_im,
    size_t n,
    int* out_has_huge
) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    // 0x5D800000 = 2^60 (~1.15e18f); below this, re*re + im*im cannot overflow float32.
    const __m512i huge_thresh = _mm512_set1_epi32(0x5D800000);
    __mmask16 bad = 0;
    __mmask16 huge = 0;

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i r0 = _mm512_loadu_si512((const void*)(spec_re + i));
        __m512i r1 = _mm512_loadu_si512((const void*)(spec_re + i + 16));
        __m512i m0 = _mm512_loadu_si512((const void*)(spec_im + i));
        __m512i m1 = _mm512_loadu_si512((const void*)(spec_im + i + 16));

        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(r0, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(r1, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(m0, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(m1, exp_mask), exp_mask);

        huge |= _mm512_cmpge_epu32_mask(_mm512_and_si512(r0, abs_mask), huge_thresh);
        huge |= _mm512_cmpge_epu32_mask(_mm512_and_si512(r1, abs_mask), huge_thresh);
        huge |= _mm512_cmpge_epu32_mask(_mm512_and_si512(m0, abs_mask), huge_thresh);
        huge |= _mm512_cmpge_epu32_mask(_mm512_and_si512(m1, abs_mask), huge_thresh);
    }
    for (; i + 16 <= n; i += 16) {
        __m512i r0 = _mm512_loadu_si512((const void*)(spec_re + i));
        __m512i m0 = _mm512_loadu_si512((const void*)(spec_im + i));
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(r0, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(m0, exp_mask), exp_mask);
        huge |= _mm512_cmpge_epu32_mask(_mm512_and_si512(r0, abs_mask), huge_thresh);
        huge |= _mm512_cmpge_epu32_mask(_mm512_and_si512(m0, abs_mask), huge_thresh);
    }
    if (bad != 0) {
        return 0;
    }

    int has_huge = (huge != 0);
    for (; i < n; ++i) {
        float re = spec_re[i];
        float im = spec_im[i];
        if (!isfinite(re) || !isfinite(im)) {
            return 0;
        }
        if (fabsf(re) >= 1.1529215e18f || fabsf(im) >= 1.1529215e18f) {
            has_huge = 1;
        }
    }
    *out_has_huge = has_huge;
    return 1;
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

// Accurate (<1 ULP) AVX-512 natural log for positive normal float32 values.
static inline __m512 avx512_fast_log_add_ps(__m512 x, __m512 v_log_drc_c) {
    const __m512i offset = _mm512_set1_epi32(0x3F3504F3); // sqrt(0.5)
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_c3 = _mm512_set1_ps(0.333333343f);
    const __m512 v_c5 = _mm512_set1_ps(0.200000003f);
    const __m512 v_c7 = _mm512_set1_ps(0.142857149f);
    const __m512 v_c9 = _mm512_set1_ps(0.111111112f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);

    __m512i ix = _mm512_castps_si512(x);
    __m512i ix_adj = _mm512_sub_epi32(ix, offset);
    __m512i e_i = _mm512_srai_epi32(ix_adj, 23);
    __m512i m_i = _mm512_add_epi32(_mm512_and_si512(ix_adj, mant_mask), offset);
    __m512 m = _mm512_castsi512_ps(m_i);

    // u = (m - 1) / (m + 1), |u| <= 0.171572875
    __m512 m_minus_1 = _mm512_sub_ps(m, v_one);
    __m512 m_plus_1 = _mm512_add_ps(m, v_one);
    __m512 inv = _mm512_rcp14_ps(m_plus_1);
    inv = _mm512_mul_ps(inv, _mm512_fnmadd_ps(m_plus_1, inv, v_two));
    __m512 u = _mm512_mul_ps(m_minus_1, inv);
    __m512 two_u = _mm512_add_ps(u, u);
    __m512 s = _mm512_mul_ps(u, u);

    __m512 p = _mm512_fmadd_ps(s, v_c9, v_c7);
    p = _mm512_fmadd_ps(s, p, v_c5);
    p = _mm512_fmadd_ps(s, p, v_c3);
    __m512 log_m = _mm512_fmadd_ps(_mm512_mul_ps(two_u, s), p, two_u);

    __m512 fe = _mm512_cvtepi32_ps(e_i);
    __m512 res = _mm512_fmadd_ps(fe, v_ln2_lo, log_m);
    res = _mm512_fmadd_ps(fe, v_ln2_hi, res);
    return _mm512_add_ps(res, v_log_drc_c);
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

    // 4. Validate finiteness of all weights and spec buffers before writing out_mel
    float max_abs_weight = 0.0f;
    if (n_weights > 0) {
        if (!check_finite_and_max_abs_f32(weights, (size_t)n_weights, &max_abs_weight)) {
            return -1;
        }
    }

    int has_huge_spec = 0;
    if (spec_len > 0) {
        if (!check_spec_finite_and_range(spec_re, spec_im, spec_len, &has_huge_spec)) {
            return -1;
        }
    }

    if (n_frames == 0) {
        return 0;
    }

    // 5. Degenerate constant-output fast path (no active bins or mag_scale == 0)
    int32_t k_span = (k_max > k_min) ? (k_max - k_min) : 0;
    if (k_span == 0 || mag_scale == 0.0f) {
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

    // 6. Overflow/underflow-safe double-precision fallback for extreme dynamic range
    double weight_scale_bound = (double)max_abs_weight * (double)mag_scale * (double)n_bins;
    int use_safe_hypot = has_huge_spec
        || (weight_scale_bound > 1e15)
        || (weight_scale_bound * 1e-18 > (double)clip_val * 1e-5);

    if (use_safe_hypot) {
        double* mag_d = (double*)malloc((size_t)k_span * sizeof(double));
        if (mag_d == NULL) return -1;
        __m512d v_scale_d = _mm512_set1_pd((double)mag_scale);
        double d_clip = (double)clip_val;
        double d_drc_c = (double)drc_c;

        for (int32_t t = 0; t < n_frames; ++t) {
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
                mag_d[k] = sqrt(re_d * re_d + im_d * im_d) * (double)mag_scale;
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
                out_mel[(size_t)m * (size_t)n_frames + (size_t)t] = (float)log(clamped * d_drc_c);
            }
        }
        free(mag_d);
        return 0;
    }

    // 7. Primary AVX-512F 16-frame tiled fast path
    _Alignas(64) float stack_slab[2056 * 16];
    void* raw_heap = NULL;
    float* mag_slab = stack_slab;
    if (k_span > 2056) {
        raw_heap = malloc((size_t)k_span * 16u * sizeof(float) + 64u);
        if (raw_heap == NULL) return -1;
        mag_slab = (float*)(((uintptr_t)raw_heap + 63u) & ~(uintptr_t)63u);
    }

    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_half_scale = _mm512_set1_ps(0.5f * mag_scale);
    const __m512 v_1p5_scale = _mm512_set1_ps(1.5f * mag_scale);
    const __m512 v_clip = _mm512_set1_ps(clip_val);
    const __m512 v_log_drc_c = _mm512_set1_ps((float)log((double)drc_c));
    const size_t stride_bins = (size_t)n_bins;
    const size_t stride_frames = (size_t)n_frames;

    for (int32_t t0 = 0; t0 < n_frames; t0 += 16) {
        int32_t rem_t = n_frames - t0;
        int32_t cur_t = (rem_t >= 16) ? 16 : rem_t;
        __mmask16 t_mask = (cur_t == 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << cur_t) - 1u);

        const float* re_base = spec_re + (size_t)t0 * stride_bins + (size_t)k_min;
        const float* im_base = spec_im + (size_t)t0 * stride_bins + (size_t)k_min;

        // Step A: Compute magnitudes for 16 frames and transpose into mag_slab[k_rel * 16 + r]
        int32_t k = 0;
        if (cur_t == 16) {
            for (; k + 16 <= k_span; k += 16) {
                __m512 reg[16];
                for (int32_t r = 0; r < 16; ++r) {
                    size_t off = (size_t)r * stride_bins + (size_t)k;
                    __m512 vre = _mm512_loadu_ps(re_base + off);
                    __m512 vim = _mm512_loadu_ps(im_base + off);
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
                    reg[r] = avx512_fast_hypot_scale_ps(vre, vim, v_zero, v_half_scale, v_1p5_scale);
                }
                transpose_16x16_ps(reg);
                float* dst = mag_slab + (size_t)k * 16u;
                for (int32_t c = 0; c < rem_k; ++c) {
                    _mm512_store_ps(dst + (size_t)c * 16u, reg[c]);
                }
            }
        } else {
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

        // Step B: Sparse Mel projection (4x-unrolled FMA) + vectorized log DRC + contiguous store
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 lin = v_zero;
            if (rl > 0) {
                const float* w_ptr = weights + (size_t)row_offset[m];
                const float* m_ptr = mag_slab + (size_t)(row_k_start[m] - k_min) * 16u;

                __m512 acc0 = v_zero;
                __m512 acc1 = v_zero;
                __m512 acc2 = v_zero;
                __m512 acc3 = v_zero;
                int32_t j = 0;
                for (; j + 4 <= rl; j += 4) {
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(m_ptr + (size_t)(j + 0) * 16u), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(m_ptr + (size_t)(j + 1) * 16u), acc1);
                    acc2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(m_ptr + (size_t)(j + 2) * 16u), acc2);
                    acc3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(m_ptr + (size_t)(j + 3) * 16u), acc3);
                }
                for (; j < rl; ++j) {
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), acc0);
                }
                lin = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
            }

            __m512 clamped = _mm512_max_ps(lin, v_clip);
            __m512 log_out = avx512_fast_log_add_ps(clamped, v_log_drc_c);
            float* out_ptr = out_mel + (size_t)m * stride_frames + (size_t)t0;
            if (cur_t == 16) {
                _mm512_storeu_ps(out_ptr, log_out);
            } else {
                _mm512_mask_storeu_ps(out_ptr, t_mask, log_out);
            }
        }
    }

    if (raw_heap != NULL) {
        free(raw_heap);
    }
    return 0;
}