#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define STACK_MAX_BINS 1040

static inline int validate_weights_avx512(const float* weights, int32_t n_weights) {
    int32_t i = 0;
    __mmask16 bad = 0;
    for (; i + 15 < n_weights; i += 16) {
        __m512 w = _mm512_loadu_ps(weights + i);
        bad |= _mm512_fpclass_ps_mask(w, 0x99); /* QNaN | +Inf | -Inf | SNaN */
    }
    if (bad != 0) {
        return -1;
    }
    for (; i < n_weights; ++i) {
        if (!isfinite(weights[i])) {
            return -1;
        }
    }
    return 0;
}

static inline int validate_spec_all_finite_avx512(
    const float* spec_re,
    const float* spec_im,
    size_t total_spec
) {
    size_t i = 0;
    __mmask16 bad = 0;
    for (; i + 15 < total_spec; i += 16) {
        __m512 re = _mm512_loadu_ps(spec_re + i);
        __m512 im = _mm512_loadu_ps(spec_im + i);
        bad |= _mm512_fpclass_ps_mask(re, 0x99);
        bad |= _mm512_fpclass_ps_mask(im, 0x99);
    }
    if (bad != 0) {
        return -1;
    }
    for (; i < total_spec; ++i) {
        if (!isfinite(spec_re[i]) || !isfinite(spec_im[i])) {
            return -1;
        }
    }
    return 0;
}

static inline int compute_mag_vec16(
    const float* re_ptr,
    const float* im_ptr,
    __m512 v_mag_scale,
    float mag_scale,
    __m512* out_mag
) {
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_lo = _mm512_set1_epi32(0x22000000); /* ~1.73e-18 */
    const __m512i v_hi = _mm512_set1_epi32(0x5D000000); /* ~5.76e+17 */

    __m512 re = _mm512_loadu_ps(re_ptr);
    __m512 im = _mm512_loadu_ps(im_ptr);

    __m512i a_i = _mm512_and_epi32(_mm512_castps_si512(re), v_abs_mask);
    __m512i b_i = _mm512_and_epi32(_mm512_castps_si512(im), v_abs_mask);
    __m512i mx_i = _mm512_max_epu32(a_i, b_i);

    __mmask16 hi_mask = _mm512_cmpgt_epu32_mask(mx_i, v_hi);
    __mmask16 nz_mask = _mm512_test_epi32_mask(mx_i, mx_i);
    __mmask16 lo_mask = _mm512_mask_cmpgt_epu32_mask(nz_mask, v_lo, mx_i);
    __mmask16 extreme = (__mmask16)(hi_mask | lo_mask);

    __m512 sq = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
    __m512 mag = _mm512_mul_ps(_mm512_sqrt_ps(sq), v_mag_scale);

    if (__builtin_expect(extreme != 0, 0)) {
        __mmask16 nonfin = _mm512_cmpgt_epu32_mask(mx_i, _mm512_set1_epi32(0x7F7FFFFF));
        if (nonfin != 0) {
            return -1;
        }
        __attribute__((aligned(64))) float mag_arr[16];
        _mm512_store_ps(mag_arr, mag);
        double scale_d = (double)mag_scale;
        uint32_t m = (uint32_t)extreme;
        while (m != 0u) {
            int idx = __builtin_ctz(m);
            m &= (m - 1u);
            mag_arr[idx] = (float)(hypot((double)re_ptr[idx], (double)im_ptr[idx]) * scale_d);
        }
        mag = _mm512_load_ps(mag_arr);
    }

    *out_mag = mag;
    return 0;
}

static inline int compute_mag_scalar(float re, float im, float mag_scale, float* out_val) {
    if (__builtin_expect(!isfinite(re) || !isfinite(im), 0)) {
        return -1;
    }
    float are = fabsf(re);
    float aim = fabsf(im);
    float mx = (are > aim) ? are : aim;
    if (__builtin_expect(mx == 0.0f, 0)) {
        *out_val = 0.0f;
        return 0;
    }
    if (__builtin_expect(mx >= 1.73e-18f && mx <= 5.76e17f, 1)) {
        *out_val = sqrtf(re * re + im * im) * mag_scale;
    } else {
        *out_val = (float)(hypot((double)re, (double)im) * (double)mag_scale);
    }
    return 0;
}

static inline void transpose_16x16_store_avx512(const __m512 r[16], float* dst) {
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
    __m512 v2  = _mm512_shuffle_f32x4(u8,  u12, 0x88);
    __m512 v3  = _mm512_shuffle_f32x4(u8,  u12, 0xDD);
    _mm512_store_ps(dst + 0  * 16, _mm512_shuffle_f32x4(v0, v2, 0x88));
    _mm512_store_ps(dst + 4  * 16, _mm512_shuffle_f32x4(v1, v3, 0x88));
    _mm512_store_ps(dst + 8  * 16, _mm512_shuffle_f32x4(v0, v2, 0xDD));
    _mm512_store_ps(dst + 12 * 16, _mm512_shuffle_f32x4(v1, v3, 0xDD));

    __m512 v4  = _mm512_shuffle_f32x4(u1,  u5,  0x88);
    __m512 v5  = _mm512_shuffle_f32x4(u1,  u5,  0xDD);
    __m512 v6  = _mm512_shuffle_f32x4(u9,  u13, 0x88);
    __m512 v7  = _mm512_shuffle_f32x4(u9,  u13, 0xDD);
    _mm512_store_ps(dst + 1  * 16, _mm512_shuffle_f32x4(v4, v6, 0x88));
    _mm512_store_ps(dst + 5  * 16, _mm512_shuffle_f32x4(v5, v7, 0x88));
    _mm512_store_ps(dst + 9  * 16, _mm512_shuffle_f32x4(v4, v6, 0xDD));
    _mm512_store_ps(dst + 13 * 16, _mm512_shuffle_f32x4(v5, v7, 0xDD));

    __m512 v8  = _mm512_shuffle_f32x4(u2,  u6,  0x88);
    __m512 v9  = _mm512_shuffle_f32x4(u2,  u6,  0xDD);
    __m512 v10 = _mm512_shuffle_f32x4(u10, u14, 0x88);
    __m512 v11 = _mm512_shuffle_f32x4(u10, u14, 0xDD);
    _mm512_store_ps(dst + 2  * 16, _mm512_shuffle_f32x4(v8, v10, 0x88));
    _mm512_store_ps(dst + 6  * 16, _mm512_shuffle_f32x4(v9, v11, 0x88));
    _mm512_store_ps(dst + 10 * 16, _mm512_shuffle_f32x4(v8, v10, 0xDD));
    _mm512_store_ps(dst + 14 * 16, _mm512_shuffle_f32x4(v9, v11, 0xDD));

    __m512 v12 = _mm512_shuffle_f32x4(u3,  u7,  0x88);
    __m512 v13 = _mm512_shuffle_f32x4(u3,  u7,  0xDD);
    __m512 v14 = _mm512_shuffle_f32x4(u11, u15, 0x88);
    __m512 v15 = _mm512_shuffle_f32x4(u11, u15, 0xDD);
    _mm512_store_ps(dst + 3  * 16, _mm512_shuffle_f32x4(v12, v14, 0x88));
    _mm512_store_ps(dst + 7  * 16, _mm512_shuffle_f32x4(v13, v15, 0x88));
    _mm512_store_ps(dst + 11 * 16, _mm512_shuffle_f32x4(v12, v14, 0xDD));
    _mm512_store_ps(dst + 15 * 16, _mm512_shuffle_f32x4(v13, v15, 0xDD));
}

static inline __m512 fast_log_ps_avx512(__m512 x) {
    const __m512i v_magic = _mm512_set1_epi32(0x3F3504F3); /* sqrt(0.5) */
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_c3 = _mm512_set1_ps(0.6666666666666666f);
    const __m512 v_c5 = _mm512_set1_ps(0.4000000000000000f);
    const __m512 v_c7 = _mm512_set1_ps(0.2857142857142857f);
    const __m512 v_c9 = _mm512_set1_ps(0.2222222222222222f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);

    __m512i xi = _mm512_castps_si512(x);
    __m512i e_i = _mm512_srai_epi32(_mm512_sub_epi32(xi, v_magic), 23);
    __m512i mi = _mm512_sub_epi32(xi, _mm512_slli_epi32(e_i, 23));
    __m512 m = _mm512_castsi512_ps(mi);
    __m512 e = _mm512_cvtepi32_ps(e_i);

    __m512 z = _mm512_div_ps(_mm512_sub_ps(m, v_one), _mm512_add_ps(m, v_one));
    __m512 z2 = _mm512_mul_ps(z, z);

    __m512 p = _mm512_fmadd_ps(v_c9, z2, v_c7);
    p = _mm512_fmadd_ps(p, z2, v_c5);
    p = _mm512_fmadd_ps(p, z2, v_c3);

    __m512 ln_m = _mm512_fmadd_ps(_mm512_mul_ps(z, z2), p, _mm512_mul_ps(v_two, z));
    return _mm512_fmadd_ps(e, v_ln2_hi, _mm512_fmadd_ps(e, v_ln2_lo, ln_m));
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
    /* 1. Domain contract & runtime deopt guards */
    if (n_frames < 0 || n_frames > 65536 ||
        n_bins < 1 || n_bins > 8192 ||
        n_mels < 1 || n_mels > 512 ||
        n_weights < 0 || n_weights > 262144) {
        return -1;
    }
    if (!isfinite(mag_scale) || mag_scale < 0.0f || mag_scale > 1000.0f ||
        !isfinite(clip_val) || clip_val < 1e-12f || clip_val > 10.0f ||
        !isfinite(drc_c) || drc_c < 1e-6f || drc_c > 1000.0f) {
        return -1;
    }

    size_t total_spec = (size_t)n_frames * (size_t)n_bins;
    size_t total_out = (size_t)n_mels * (size_t)n_frames;

    if (!row_k_start || !row_offset || !row_len) {
        return -1;
    }
    if (n_weights > 0 && !weights) {
        return -1;
    }
    if (total_spec > 0 && (!spec_re || !spec_im)) {
        return -1;
    }
    if (total_out > 0 && !out_mel) {
        return -1;
    }

    /* 2. Validate sparse filterbank intervals */
    for (int32_t m = 0; m < n_mels; ++m) {
        int32_t rl = row_len[m];
        if (rl < 0) {
            return -1;
        }
        if (rl > 0) {
            int32_t ks = row_k_start[m];
            int32_t ro = row_offset[m];
            if (ks < 0 || rl > n_bins || ks > n_bins - rl) {
                return -1;
            }
            if (ro < 0 || rl > n_weights || ro > n_weights - rl) {
                return -1;
            }
        }
    }

    /* 3. Validate weights finiteness */
    if (n_weights > 0 && validate_weights_avx512(weights, n_weights) != 0) {
        return -1;
    }

    if (n_frames == 0) {
        return 0;
    }

    /* 4. Fast path when mag_scale == 0.0f */
    if (mag_scale == 0.0f) {
        if (validate_spec_all_finite_avx512(spec_re, spec_im, total_spec) != 0) {
            return -1;
        }
        float cval = (float)log((double)clip_val * (double)drc_c);
        __m512 vc = _mm512_set1_ps(cval);
        size_t i = 0;
        for (; i + 15 < total_out; i += 16) {
            _mm512_storeu_ps(out_mel + i, vc);
        }
        for (; i < total_out; ++i) {
            out_mel[i] = cval;
        }
        return 0;
    }

    /* 5. Allocate cache-aligned [n_bins, 16] magnitude scratch slab */
    __attribute__((aligned(64))) float stack_mag[STACK_MAX_BINS * 16];
    void* heap_raw = NULL;
    float* mag_tile = stack_mag;
    if (n_bins > STACK_MAX_BINS) {
        heap_raw = malloc((size_t)n_bins * 16u * sizeof(float) + 64u);
        if (!heap_raw) {
            return -1;
        }
        mag_tile = (float*)(((uintptr_t)heap_raw + 63u) & ~(uintptr_t)63u);
    }

    const __m512 v_mag_scale = _mm512_set1_ps(mag_scale);
    const __m512 v_clip_val = _mm512_set1_ps(clip_val);
    const __m512 v_log_drc_c = _mm512_set1_ps((float)log((double)drc_c));
    const int32_t k_vec_end = n_bins & ~15;

    /* 6. Process full 16-frame tiles */
    int32_t t0 = 0;
    for (; t0 + 15 < n_frames; t0 += 16) {
        /* 6a. Fused hypot + 16x16 transpose for k in [0, k_vec_end) */
        for (int32_t k = 0; k < k_vec_end; k += 16) {
            __m512 rows[16];
            for (int32_t i = 0; i < 16; ++i) {
                size_t off = (size_t)(t0 + i) * (size_t)n_bins + (size_t)k;
                if (__builtin_expect(
                        compute_mag_vec16(spec_re + off, spec_im + off, v_mag_scale, mag_scale, &rows[i]) != 0,
                        0)) {
                    free(heap_raw);
                    return -1;
                }
            }
            transpose_16x16_store_avx512(rows, mag_tile + (size_t)k * 16u);
        }

        /* 6b. Scalar tail bins k in [k_vec_end, n_bins) */
        for (int32_t k = k_vec_end; k < n_bins; ++k) {
            float* dst = mag_tile + (size_t)k * 16u;
            for (int32_t i = 0; i < 16; ++i) {
                size_t off = (size_t)(t0 + i) * (size_t)n_bins + (size_t)k;
                if (__builtin_expect(
                        compute_mag_scalar(spec_re[off], spec_im[off], mag_scale, &dst[i]) != 0,
                        0)) {
                    free(heap_raw);
                    return -1;
                }
            }
        }

        /* 6c. Sparse Slaney Mel projection + Log DRC -> contiguous 64B stores */
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc = _mm512_setzero_ps();
            if (rl > 0) {
                const float* w_ptr = weights + row_offset[m];
                const float* m_ptr = mag_tile + (size_t)row_k_start[m] * 16u;
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                int32_t j = 0;
                for (; j + 3 < rl; j += 4) {
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(m_ptr + (size_t)(j + 0) * 16u), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(m_ptr + (size_t)(j + 1) * 16u), acc1);
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(m_ptr + (size_t)(j + 2) * 16u), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(m_ptr + (size_t)(j + 3) * 16u), acc1);
                }
                acc = _mm512_add_ps(acc0, acc1);
                for (; j < rl; ++j) {
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), acc);
                }
            }
            __m512 clamped = _mm512_max_ps(acc, v_clip_val);
            __m512 log_val = _mm512_add_ps(fast_log_ps_avx512(clamped), v_log_drc_c);
            _mm512_storeu_ps(out_mel + (size_t)m * (size_t)n_frames + (size_t)t0, log_val);
        }
    }

    /* 7. Tail tile for remaining 1..15 frames */
    if (t0 < n_frames) {
        int32_t rem_t = n_frames - t0;
        __mmask16 tmask = (__mmask16)((1u << (uint32_t)rem_t) - 1u);

        for (int32_t k = 0; k < k_vec_end; k += 16) {
            __m512 rows[16];
            for (int32_t i = 0; i < rem_t; ++i) {
                size_t off = (size_t)(t0 + i) * (size_t)n_bins + (size_t)k;
                if (__builtin_expect(
                        compute_mag_vec16(spec_re + off, spec_im + off, v_mag_scale, mag_scale, &rows[i]) != 0,
                        0)) {
                    free(heap_raw);
                    return -1;
                }
            }
            for (int32_t i = rem_t; i < 16; ++i) {
                rows[i] = _mm512_setzero_ps();
            }
            transpose_16x16_store_avx512(rows, mag_tile + (size_t)k * 16u);
        }

        for (int32_t k = k_vec_end; k < n_bins; ++k) {
            float* dst = mag_tile + (size_t)k * 16u;
            for (int32_t i = 0; i < rem_t; ++i) {
                size_t off = (size_t)(t0 + i) * (size_t)n_bins + (size_t)k;
                if (__builtin_expect(
                        compute_mag_scalar(spec_re[off], spec_im[off], mag_scale, &dst[i]) != 0,
                        0)) {
                    free(heap_raw);
                    return -1;
                }
            }
            for (int32_t i = rem_t; i < 16; ++i) {
                dst[i] = 0.0f;
            }
        }

        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc = _mm512_setzero_ps();
            if (rl > 0) {
                const float* w_ptr = weights + row_offset[m];
                const float* m_ptr = mag_tile + (size_t)row_k_start[m] * 16u;
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                int32_t j = 0;
                for (; j + 3 < rl; j += 4) {
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(m_ptr + (size_t)(j + 0) * 16u), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(m_ptr + (size_t)(j + 1) * 16u), acc1);
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(m_ptr + (size_t)(j + 2) * 16u), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(m_ptr + (size_t)(j + 3) * 16u), acc1);
                }
                acc = _mm512_add_ps(acc0, acc1);
                for (; j < rl; ++j) {
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), acc);
                }
            }
            __m512 clamped = _mm512_max_ps(acc, v_clip_val);
            __m512 log_val = _mm512_add_ps(fast_log_ps_avx512(clamped), v_log_drc_c);
            _mm512_mask_storeu_ps(out_mel + (size_t)m * (size_t)n_frames + (size_t)t0, tmask, log_val);
        }
    }

    free(heap_raw);
    return 0;
}