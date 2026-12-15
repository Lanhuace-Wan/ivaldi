#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static inline int check_all_finite_f32(const float* p, int64_t n) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    int64_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __m512i e0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(p + i)), exp_mask);
        __m512i e1 = _mm512_and_si512(_mm512_loadu_si512((const void*)(p + i + 16)), exp_mask);
        __m512i e2 = _mm512_and_si512(_mm512_loadu_si512((const void*)(p + i + 32)), exp_mask);
        __m512i e3 = _mm512_and_si512(_mm512_loadu_si512((const void*)(p + i + 48)), exp_mask);
        __mmask16 bad = _mm512_cmpeq_epi32_mask(e0, exp_mask) |
                        _mm512_cmpeq_epi32_mask(e1, exp_mask) |
                        _mm512_cmpeq_epi32_mask(e2, exp_mask) |
                        _mm512_cmpeq_epi32_mask(e3, exp_mask);
        if (__builtin_expect(bad != 0, 0)) {
            return 0;
        }
    }
    for (; i + 16 <= n; i += 16) {
        __m512i e0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(p + i)), exp_mask);
        if (__builtin_expect(_mm512_cmpeq_epi32_mask(e0, exp_mask) != 0, 0)) {
            return 0;
        }
    }
    for (; i < n; ++i) {
        if (__builtin_expect(!isfinite(p[i]), 0)) {
            return 0;
        }
    }
    return 1;
}

static inline __m512 compute_mag16_avx512(__m512 vre, __m512 vim, __m512 v_mag_scale, double mag_scale_d) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v_hi = _mm512_set1_ps(1.0e18f);
    const __m512 v_lo = _mm512_set1_ps(1.0e-18f);
    const __m512 v_zero = _mm512_setzero_ps();

    __m512 are = _mm512_and_ps(vre, abs_mask);
    __m512 aim = _mm512_and_ps(vim, abs_mask);
    __m512 mx = _mm512_max_ps(are, aim);

    __mmask16 hi_mask = _mm512_cmp_ps_mask(mx, v_hi, _CMP_GT_OQ);
    __mmask16 lo_mask = _mm512_cmp_ps_mask(mx, v_lo, _CMP_LT_OQ) &
                        _mm512_cmp_ps_mask(mx, v_zero, _CMP_GT_OQ);

    if (__builtin_expect((hi_mask | lo_mask) == 0, 1)) {
        const __m512 v_half = _mm512_set1_ps(0.5f);
        const __m512 v_1p5 = _mm512_set1_ps(1.5f);

        __m512 sq = _mm512_fmadd_ps(vre, vre, _mm512_mul_ps(vim, vim));
        __mmask16 nz = _mm512_cmp_ps_mask(sq, v_zero, _CMP_GT_OQ);
        __m512 y = _mm512_rsqrt14_ps(sq);
        __m512 half_sq = _mm512_mul_ps(v_half, sq);
        __m512 y2 = _mm512_mul_ps(y, y);
        __m512 nr = _mm512_fnmadd_ps(half_sq, y2, v_1p5);
        y = _mm512_mul_ps(y, nr);
        __m512 mag = _mm512_maskz_mul_ps(nz, sq, y);
        return _mm512_mul_ps(mag, v_mag_scale);
    } else {
        _Alignas(64) float re_arr[16];
        _Alignas(64) float im_arr[16];
        _Alignas(64) float out_arr[16];
        _mm512_store_ps(re_arr, vre);
        _mm512_store_ps(im_arr, vim);
        for (int i = 0; i < 16; ++i) {
            out_arr[i] = (float)(hypot((double)re_arr[i], (double)im_arr[i]) * mag_scale_d);
        }
        return _mm512_load_ps(out_arr);
    }
}

static inline void transpose_16x16_store(__m512 r[16], float* dst, int32_t store_rows) {
    __m512 t[16];
    for (int i = 0; i < 16; i += 2) {
        t[i]     = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }

    __m512 u[16];
    for (int g = 0; g < 16; g += 4) {
        u[g + 0] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[g + 0]), _mm512_castps_pd(t[g + 2])));
        u[g + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[g + 0]), _mm512_castps_pd(t[g + 2])));
        u[g + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[g + 1]), _mm512_castps_pd(t[g + 3])));
        u[g + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[g + 1]), _mm512_castps_pd(t[g + 3])));
    }

    __m512 v[16];
    for (int c = 0; c < 4; ++c) {
        v[0 + c]  = _mm512_shuffle_f32x4(u[0 + c],  u[4 + c],  0x88);
        v[4 + c]  = _mm512_shuffle_f32x4(u[0 + c],  u[4 + c],  0xDD);
        v[8 + c]  = _mm512_shuffle_f32x4(u[8 + c],  u[12 + c], 0x88);
        v[12 + c] = _mm512_shuffle_f32x4(u[8 + c],  u[12 + c], 0xDD);
    }

    __m512 out[16];
    for (int c = 0; c < 4; ++c) {
        out[0 + c]  = _mm512_shuffle_f32x4(v[0 + c], v[8 + c],  0x88);
        out[4 + c]  = _mm512_shuffle_f32x4(v[4 + c], v[12 + c], 0x88);
        out[8 + c]  = _mm512_shuffle_f32x4(v[0 + c], v[8 + c],  0xDD);
        out[12 + c] = _mm512_shuffle_f32x4(v[4 + c], v[12 + c], 0xDD);
    }

    for (int c = 0; c < store_rows; ++c) {
        _mm512_store_ps(dst + (size_t)c * 16, out[c]);
    }
}

static inline __m512 fast_log_ps_avx512(__m512 x) {
    const __m512i v_magic = _mm512_set1_epi32(0x3f3504f3);
    const __m512i v_mant_mask = _mm512_set1_epi32(0x007fffff);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 v_ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    const __m512 p0 = _mm512_set1_ps( 7.0376836292e-2f);
    const __m512 p1 = _mm512_set1_ps(-1.1514610310e-1f);
    const __m512 p2 = _mm512_set1_ps( 1.1676998740e-1f);
    const __m512 p3 = _mm512_set1_ps(-1.2420140846e-1f);
    const __m512 p4 = _mm512_set1_ps( 1.4249322787e-1f);
    const __m512 p5 = _mm512_set1_ps(-1.6668057665e-1f);
    const __m512 p6 = _mm512_set1_ps( 2.0000714765e-1f);
    const __m512 p7 = _mm512_set1_ps(-2.4999993993e-1f);
    const __m512 p8 = _mm512_set1_ps( 3.3333331174e-1f);

    __m512i xi = _mm512_castps_si512(x);
    __m512i diff = _mm512_sub_epi32(xi, v_magic);
    __m512i ei = _mm512_srai_epi32(diff, 23);
    __m512 ef = _mm512_cvtepi32_ps(ei);

    __m512i mi = _mm512_add_epi32(_mm512_and_si512(diff, v_mant_mask), v_magic);
    __m512 m = _mm512_castsi512_ps(mi);
    __m512 f = _mm512_sub_ps(m, v_one);

    __m512 f2 = _mm512_mul_ps(f, f);
    __m512 f3 = _mm512_mul_ps(f2, f);
    __m512 f4 = _mm512_mul_ps(f2, f2);

    __m512 c01 = _mm512_fmadd_ps(p0, f, p1);
    __m512 c23 = _mm512_fmadd_ps(p2, f, p3);
    __m512 c45 = _mm512_fmadd_ps(p4, f, p5);
    __m512 c67 = _mm512_fmadd_ps(p6, f, p7);

    __m512 q01 = _mm512_fmadd_ps(c01, f2, c23);
    __m512 q23 = _mm512_fmadd_ps(c45, f2, c67);
    __m512 q = _mm512_fmadd_ps(q01, f4, q23);
    __m512 p = _mm512_fmadd_ps(q, f, p8);

    __m512 res = _mm512_fmadd_ps(p, f3, _mm512_mul_ps(ef, v_ln2_lo));
    res = _mm512_fnmadd_ps(v_half, f2, res);
    res = _mm512_add_ps(res, f);
    return _mm512_fmadd_ps(ef, v_ln2_hi, res);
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
    /* 1. Scalar domain guards */
    if (n_frames < 0 || n_frames > 65536) return -1;
    if (n_bins < 1 || n_bins > 8192) return -1;
    if (n_mels < 1 || n_mels > 512) return -1;
    if (n_weights < 0 || n_weights > 262144) return -1;
    if (!isfinite(mag_scale) || mag_scale < 0.0f || mag_scale > 1000.0f) return -1;
    if (!isfinite(clip_val) || clip_val < 1.0e-12f || clip_val > 10.0f) return -1;
    if (!isfinite(drc_c) || drc_c < 1.0e-6f || drc_c > 1000.0f) return -1;

    /* 2. Pointer non-NULL guards */
    const int64_t total_spec = (int64_t)n_frames * (int64_t)n_bins;
    const int64_t total_out = (int64_t)n_mels * (int64_t)n_frames;
    if (row_k_start == NULL || row_offset == NULL || row_len == NULL) return -1;
    if (n_weights > 0 && weights == NULL) return -1;
    if (total_spec > 0 && (spec_re == NULL || spec_im == NULL)) return -1;
    if (total_out > 0 && out_mel == NULL) return -1;

    /* 3. Sparse Mel row interval guards & active bin span */
    int32_t k_min = n_bins;
    int32_t k_max = 0;
    for (int32_t m = 0; m < n_mels; ++m) {
        int32_t rl = row_len[m];
        if (rl < 0) return -1;
        if (rl > 0) {
            int32_t ks = row_k_start[m];
            int32_t ro = row_offset[m];
            if (ks < 0 || (int64_t)ks + (int64_t)rl > (int64_t)n_bins) return -1;
            if (ro < 0 || (int64_t)ro + (int64_t)rl > (int64_t)n_weights) return -1;
            if (ks < k_min) k_min = ks;
            if (ks + rl > k_max) k_max = ks + rl;
        }
    }

    /* 4. Finiteness guards (before any write to out_mel) */
    if (n_weights > 0 && !check_all_finite_f32(weights, (int64_t)n_weights)) return -1;
    if (total_spec > 0) {
        if (!check_all_finite_f32(spec_re, total_spec)) return -1;
        if (!check_all_finite_f32(spec_im, total_spec)) return -1;
    }

    if (n_frames == 0) {
        return 0;
    }

    const double mag_scale_d = (double)mag_scale;
    const double clip_val_d = (double)clip_val;
    const double drc_c_d = (double)drc_c;
    const float floor_log = (float)log(clip_val_d * drc_c_d);

    /* Fast path when no Mel band has active weights */
    if (k_min >= k_max) {
        const __m512 v_floor = _mm512_set1_ps(floor_log);
        int64_t i = 0;
        for (; i + 16 <= total_out; i += 16) {
            _mm512_storeu_ps(out_mel + i, v_floor);
        }
        for (; i < total_out; ++i) {
            out_mel[i] = floor_log;
        }
        return 0;
    }

    /* 5. Cache-resident transposed magnitude slab [k_span, 16] */
    const int32_t k_span = k_max - k_min;
    _Alignas(64) float mag_T_stack[2048 * 16];
    void* heap_raw = NULL;
    float* mag_T = mag_T_stack;
    if (k_span > 2048) {
        heap_raw = malloc((size_t)k_span * 16u * sizeof(float) + 64u);
        if (heap_raw == NULL) return -1;
        uintptr_t addr = (uintptr_t)heap_raw;
        mag_T = (float*)((addr + 63u) & ~(uintptr_t)63u);
    }

    const __m512 v_mag_scale = _mm512_set1_ps(mag_scale);
    const __m512 v_clip_val = _mm512_set1_ps(clip_val);
    const __m512 v_log_drc_c = _mm512_set1_ps((float)log(drc_c_d));
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512i v_exp_mask = _mm512_set1_epi32(0x7F800000);

    /* 6. Main tiled loop: 16 frames per tile */
    for (int32_t t = 0; t < n_frames; t += 16) {
        const int32_t t_count = (t + 16 <= n_frames) ? 16 : (n_frames - t);
        const __mmask16 t_mask = (t_count == 16) ? (__mmask16)0xFFFFu
                                                 : (__mmask16)((1u << t_count) - 1u);

        /* 6a. Compute magnitudes and transpose [t_count, k_span] -> [k_span, 16] */
        int32_t k = k_min;
        for (; k + 16 <= k_max; k += 16) {
            __m512 rows[16];
            for (int32_t r = 0; r < t_count; ++r) {
                const size_t base = (size_t)(t + r) * (size_t)n_bins + (size_t)k;
                __m512 vre = _mm512_loadu_ps(spec_re + base);
                __m512 vim = _mm512_loadu_ps(spec_im + base);
                rows[r] = compute_mag16_avx512(vre, vim, v_mag_scale, mag_scale_d);
            }
            for (int32_t r = t_count; r < 16; ++r) {
                rows[r] = v_zero;
            }
            transpose_16x16_store(rows, mag_T + (size_t)(k - k_min) * 16u, 16);
        }
        if (k < k_max) {
            const int32_t k_rem = k_max - k;
            const __mmask16 k_mask = (__mmask16)((1u << k_rem) - 1u);
            __m512 rows[16];
            for (int32_t r = 0; r < t_count; ++r) {
                const size_t base = (size_t)(t + r) * (size_t)n_bins + (size_t)k;
                __m512 vre = _mm512_maskz_loadu_ps(k_mask, spec_re + base);
                __m512 vim = _mm512_maskz_loadu_ps(k_mask, spec_im + base);
                rows[r] = compute_mag16_avx512(vre, vim, v_mag_scale, mag_scale_d);
            }
            for (int32_t r = t_count; r < 16; ++r) {
                rows[r] = v_zero;
            }
            transpose_16x16_store(rows, mag_T + (size_t)(k - k_min) * 16u, k_rem);
        }

        /* 6b. Sparse Mel projection (4x unrolled broadcast FMA) + vectorized log DRC */
        for (int32_t m = 0; m < n_mels; ++m) {
            const int32_t rl = row_len[m];
            float* out_ptr = out_mel + (size_t)m * (size_t)n_frames + (size_t)t;

            if (rl == 0) {
                __m512 v_floor = _mm512_set1_ps(floor_log);
                if (t_count == 16) {
                    _mm512_storeu_ps(out_ptr, v_floor);
                } else {
                    _mm512_mask_storeu_ps(out_ptr, t_mask, v_floor);
                }
                continue;
            }

            const int32_t ks = row_k_start[m];
            const int32_t ro = row_offset[m];
            const float* w = weights + ro;
            const float* mp = mag_T + (size_t)(ks - k_min) * 16u;

            __m512 acc0 = v_zero;
            __m512 acc1 = v_zero;
            __m512 acc2 = v_zero;
            __m512 acc3 = v_zero;

            int32_t j = 0;
            for (; j + 3 < rl; j += 4) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w[j + 0]), _mm512_load_ps(mp + (size_t)(j + 0) * 16u), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w[j + 1]), _mm512_load_ps(mp + (size_t)(j + 1) * 16u), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(w[j + 2]), _mm512_load_ps(mp + (size_t)(j + 2) * 16u), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(w[j + 3]), _mm512_load_ps(mp + (size_t)(j + 3) * 16u), acc3);
            }
            acc0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
            for (; j < rl; ++j) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w[j]), _mm512_load_ps(mp + (size_t)j * 16u), acc0);
            }

            __m512 clamped = _mm512_max_ps(acc0, v_clip_val);
            __mmask16 nonfin = _mm512_cmpeq_epi32_mask(
                _mm512_and_si512(_mm512_castps_si512(clamped), v_exp_mask),
                v_exp_mask
            );

            if (__builtin_expect((nonfin & t_mask) == 0, 1)) {
                __m512 out_vec = _mm512_add_ps(fast_log_ps_avx512(clamped), v_log_drc_c);
                if (t_count == 16) {
                    _mm512_storeu_ps(out_ptr, out_vec);
                } else {
                    _mm512_mask_storeu_ps(out_ptr, t_mask, out_vec);
                }
            } else {
                /* Exact double-precision fallback if float32 accumulation overflowed */
                for (int32_t r = 0; r < t_count; ++r) {
                    const size_t base = (size_t)(t + r) * (size_t)n_bins + (size_t)ks;
                    double acc_d = 0.0;
                    for (int32_t jj = 0; jj < rl; ++jj) {
                        double mag_d = hypot((double)spec_re[base + (size_t)jj],
                                             (double)spec_im[base + (size_t)jj]) * mag_scale_d;
                        acc_d += (double)w[jj] * mag_d;
                    }
                    double c_d = (acc_d > clip_val_d) ? acc_d : clip_val_d;
                    out_ptr[r] = (float)log(c_d * drc_c_d);
                }
            }
        }
    }

    if (heap_raw != NULL) {
        free(heap_raw);
    }
    return 0;
}