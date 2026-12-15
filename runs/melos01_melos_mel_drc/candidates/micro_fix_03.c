#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <immintrin.h>

#define T_TILE 16
#define STACK_BINS_LIMIT 1024

static inline int check_all_finite_f32(const float* ptr, int64_t len) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    for (; i + 16 <= len; i += 16) {
        __m512i v = _mm512_loadu_si512((const void*)(ptr + i));
        __m512i e = _mm512_and_si512(v, exp_mask);
        if (_mm512_cmpeq_epi32_mask(e, exp_mask) != 0) {
            return 0;
        }
    }
#endif
    for (; i < len; ++i) {
        if (!isfinite(ptr[i])) {
            return 0;
        }
    }
    return 1;
}

#if defined(__AVX512F__)
static inline __m512 fast_log_ps_avx512(__m512 x) {
    const __m512i c_sqrt05 = _mm512_set1_epi32(0x3F3504F3);
    const __m512i c_mant_mask = _mm512_set1_epi32(0x007FFFFF);
    const __m512 c_one = _mm512_set1_ps(1.0f);
    const __m512 c_two = _mm512_set1_ps(2.0f);
    const __m512 c_ln2 = _mm512_set1_ps(0.6931471805599453f);

    const __m512 c_p3 = _mm512_set1_ps(1.0f / 3.0f);
    const __m512 c_p5 = _mm512_set1_ps(1.0f / 5.0f);
    const __m512 c_p7 = _mm512_set1_ps(1.0f / 7.0f);
    const __m512 c_p9 = _mm512_set1_ps(1.0f / 9.0f);

    __m512i xi = _mm512_castps_si512(x);
    __m512i j = _mm512_sub_epi32(xi, c_sqrt05);
    __m512i ei = _mm512_srai_epi32(j, 23);
    __m512 ef = _mm512_cvtepi32_ps(ei);

    __m512i mi = _mm512_add_epi32(_mm512_and_si512(j, c_mant_mask), c_sqrt05);
    __m512 m = _mm512_castsi512_ps(mi);

    __m512 y = _mm512_div_ps(_mm512_sub_ps(m, c_one), _mm512_add_ps(m, c_one));
    __m512 y2 = _mm512_mul_ps(y, y);

    __m512 poly = _mm512_fmadd_ps(y2, c_p9, c_p7);
    poly = _mm512_fmadd_ps(y2, poly, c_p5);
    poly = _mm512_fmadd_ps(y2, poly, c_p3);
    poly = _mm512_fmadd_ps(y2, poly, c_one);

    __m512 log_m = _mm512_mul_ps(_mm512_mul_ps(c_two, y), poly);
    return _mm512_fmadd_ps(ef, c_ln2, log_m);
}
#endif

static inline float safe_mag_f32(float re, float im, float mag_scale) {
    float ar = fabsf(re);
    float ai = fabsf(im);
    if (ar > 1e18f || ai > 1e18f) {
        double dr = (double)re;
        double di = (double)im;
        return (float)(sqrt(dr * dr + di * di) * (double)mag_scale);
    }
    return sqrtf(re * re + im * im) * mag_scale;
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
    if (!isfinite(clip_val) || clip_val < 1e-12f || clip_val > 10.0f) return -1;
    if (!isfinite(drc_c) || drc_c < 1e-6f || drc_c > 1000.0f) return -1;

    /* 2. Pointer non-NULL guards when length > 0 */
    int64_t spec_len = (int64_t)n_frames * (int64_t)n_bins;
    int64_t out_len = (int64_t)n_mels * (int64_t)n_frames;

    if (spec_len > 0 && (spec_re == NULL || spec_im == NULL)) return -1;
    if (n_mels > 0 && (row_k_start == NULL || row_offset == NULL || row_len == NULL)) return -1;
    if (n_weights > 0 && weights == NULL) return -1;
    if (out_len > 0 && out_mel == NULL) return -1;

    /* 3. Validate sparse Mel filterbank intervals */
    for (int32_t m = 0; m < n_mels; ++m) {
        int64_t ks = (int64_t)row_k_start[m];
        int64_t ro = (int64_t)row_offset[m];
        int64_t rl = (int64_t)row_len[m];
        if (rl < 0) return -1;
        if (rl > 0 && (ks < 0 || ks + rl > (int64_t)n_bins || ro < 0 || ro + rl > (int64_t)n_weights)) {
            return -1;
        }
    }

    /* 4. Validate all weights and STFT inputs are finite before writing out_mel */
    if (n_weights > 0 && !check_all_finite_f32(weights, (int64_t)n_weights)) return -1;
    if (spec_len > 0) {
        if (!check_all_finite_f32(spec_re, spec_len)) return -1;
        if (!check_all_finite_f32(spec_im, spec_len)) return -1;
    }

    if (n_frames == 0 || n_mels == 0) {
        return 0;
    }

    /* 5. Allocate 64-byte aligned [n_bins, T_TILE] scratchpad */
    _Alignas(64) float stack_slab[STACK_BINS_LIMIT * T_TILE];
    void* heap_raw = NULL;
    float* mag_slab = stack_slab;

    if (n_bins > STACK_BINS_LIMIT) {
        size_t bytes = (size_t)n_bins * (size_t)T_TILE * sizeof(float) + 64u;
        heap_raw = malloc(bytes);
        if (heap_raw == NULL) return -1;
        uintptr_t addr = (uintptr_t)heap_raw;
        uintptr_t aligned = (addr + 63u) & ~(uintptr_t)63u;
        mag_slab = (float*)aligned;
    }

#if defined(__AVX512F__)
    const __m512 v_mag_scale = _mm512_set1_ps(mag_scale);
    const __m512 v_clip = _mm512_set1_ps(clip_val);
    const __m512 v_drc_c = _mm512_set1_ps(drc_c);
    const __m512 v_huge = _mm512_set1_ps(1e18f);
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
#endif

    for (int32_t t0 = 0; t0 < n_frames; t0 += T_TILE) {
        int32_t t_rem = n_frames - t0;
        if (t_rem > T_TILE) t_rem = T_TILE;

        /* Step A: Compute magnitude and transpose into mag_slab[k * 16 + dt] */
        for (int32_t dt = 0; dt < t_rem; ++dt) {
            const float* re_row = spec_re + (int64_t)(t0 + dt) * (int64_t)n_bins;
            const float* im_row = spec_im + (int64_t)(t0 + dt) * (int64_t)n_bins;
            int32_t k = 0;
#if defined(__AVX512F__)
            for (; k + 16 <= n_bins; k += 16) {
                __m512 re = _mm512_loadu_ps(re_row + k);
                __m512 im = _mm512_loadu_ps(im_row + k);
                __m512 are = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(re), v_abs_mask));
                __m512 aim = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(im), v_abs_mask));
                __mmask16 ovf = _mm512_cmp_ps_mask(are, v_huge, _CMP_GT_OQ) |
                                _mm512_cmp_ps_mask(aim, v_huge, _CMP_GT_OQ);

                _Alignas(64) float tmp[16];
                if (__builtin_expect(ovf == 0, 1)) {
                    __m512 sq = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
                    __m512 mg = _mm512_mul_ps(_mm512_sqrt_ps(sq), v_mag_scale);
                    _mm512_store_ps(tmp, mg);
                } else {
                    for (int32_t j = 0; j < 16; ++j) {
                        tmp[j] = safe_mag_f32(re_row[k + j], im_row[k + j], mag_scale);
                    }
                }
                for (int32_t j = 0; j < 16; ++j) {
                    mag_slab[(int64_t)(k + j) * T_TILE + dt] = tmp[j];
                }
            }
#endif
            for (; k < n_bins; ++k) {
                mag_slab[(int64_t)k * T_TILE + dt] = safe_mag_f32(re_row[k], im_row[k], mag_scale);
            }
        }

        /* Zero-pad unused lanes in tail tile to keep SIMD lanes clean */
        if (t_rem < T_TILE) {
            for (int32_t k = 0; k < n_bins; ++k) {
                float* dst = mag_slab + (int64_t)k * T_TILE;
                for (int32_t dt = t_rem; dt < T_TILE; ++dt) {
                    dst[dt] = 0.0f;
                }
            }
        }

        /* Step B: Sparse Mel filterbank accumulation + vectorized DRC logf */
#if defined(__AVX512F__)
        __mmask16 store_mask = (t_rem == T_TILE) ? (__mmask16)0xFFFFu : (__mmask16)((1u << (unsigned)t_rem) - 1u);
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t ks = row_k_start[m];
            int32_t ro = row_offset[m];
            int32_t rl = row_len[m];

            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            int32_t j = 0;
            for (; j + 2 <= rl; j += 2) {
                __m512 w0 = _mm512_set1_ps(weights[ro + j]);
                __m512 w1 = _mm512_set1_ps(weights[ro + j + 1]);
                __m512 m0 = _mm512_load_ps(mag_slab + (int64_t)(ks + j) * T_TILE);
                __m512 m1 = _mm512_load_ps(mag_slab + (int64_t)(ks + j + 1) * T_TILE);
                acc0 = _mm512_fmadd_ps(w0, m0, acc0);
                acc1 = _mm512_fmadd_ps(w1, m1, acc1);
            }
            __m512 acc = _mm512_add_ps(acc0, acc1);
            if (j < rl) {
                __m512 w = _mm512_set1_ps(weights[ro + j]);
                __m512 mv = _mm512_load_ps(mag_slab + (int64_t)(ks + j) * T_TILE);
                acc = _mm512_fmadd_ps(w, mv, acc);
            }

            __m512 clamped = _mm512_max_ps(acc, v_clip);
            __m512 scaled = _mm512_mul_ps(clamped, v_drc_c);
            __m512 res = fast_log_ps_avx512(scaled);

            float* out_ptr = out_mel + (int64_t)m * (int64_t)n_frames + (int64_t)t0;
            if (t_rem == T_TILE) {
                _mm512_storeu_ps(out_ptr, res);
            } else {
                _mm512_mask_storeu_ps(out_ptr, store_mask, res);
            }
        }
#else
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t ks = row_k_start[m];
            int32_t ro = row_offset[m];
            int32_t rl = row_len[m];
            float* out_ptr = out_mel + (int64_t)m * (int64_t)n_frames + (int64_t)t0;
            for (int32_t dt = 0; dt < t_rem; ++dt) {
                float acc = 0.0f;
                for (int32_t j = 0; j < rl; ++j) {
                    acc += weights[ro + j] * mag_slab[(int64_t)(ks + j) * T_TILE + dt];
                }
                float clamped = acc > clip_val ? acc : clip_val;
                out_ptr[dt] = logf(clamped * drc_c);
            }
        }
#endif
    }

    if (heap_raw != NULL) {
        free(heap_raw);
    }

    return 0;
}