#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* Vectorized ln(x) for positive normal float32 inputs using exact sqrt(0.5)
 * range reduction to [sqrt(0.5), sqrt(2)] and u=(m-1)/(m+1) odd polynomial
 * (truncation error < 1e-9, overall accuracy ~0.5-1 ULP). */
static inline __m512 fast_log_ps_avx512(__m512 x) {
    const __m512i v_offset    = _mm512_set1_epi32(0x3f3504f3); /* sqrt(0.5) */
    const __m512i v_mant_mask = _mm512_set1_epi32(0x007fffff);
    const __m512  v_one       = _mm512_set1_ps(1.0f);
    const __m512  v_c3        = _mm512_set1_ps(0.3333333432674408f);
    const __m512  v_c5        = _mm512_set1_ps(0.20000000298023224f);
    const __m512  v_c7        = _mm512_set1_ps(0.1428571492433548f);
    const __m512  v_c9        = _mm512_set1_ps(0.1111111119389534f);
    const __m512  v_ln2_hi    = _mm512_set1_ps(0.693145751953125f);
    const __m512  v_ln2_lo    = _mm512_set1_ps(1.428606765330187e-6f);

    __m512i xi   = _mm512_castps_si512(x);
    __m512i diff = _mm512_sub_epi32(xi, v_offset);
    __m512i ei   = _mm512_srai_epi32(diff, 23);
    __m512i mi   = _mm512_add_epi32(_mm512_and_epi32(diff, v_mant_mask), v_offset);

    __m512 m   = _mm512_castsi512_ps(mi);
    __m512 e   = _mm512_cvtepi32_ps(ei);
    __m512 u   = _mm512_div_ps(_mm512_sub_ps(m, v_one), _mm512_add_ps(m, v_one));
    __m512 s   = _mm512_mul_ps(u, u);
    __m512 t2u = _mm512_add_ps(u, u);

    __m512 p = _mm512_fmadd_ps(v_c9, s, v_c7);
    p = _mm512_fmadd_ps(p, s, v_c5);
    p = _mm512_fmadd_ps(p, s, v_c3);

    __m512 log_m = _mm512_fmadd_ps(_mm512_mul_ps(t2u, s), p, t2u);
    return _mm512_fmadd_ps(e, v_ln2_hi, _mm512_fmadd_ps(e, v_ln2_lo, log_m));
}

/* In-register 16x16 float32 transpose: stores 16 transposed ZMM rows into dst[0..255]. */
static inline void transpose_16x16_store_ps(float* dst, const __m512 r[16]) {
    __m512 t0[16];
    for (int i = 0; i < 8; ++i) {
        t0[2 * i + 0] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t0[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }

    __m512 t1[16];
    for (int q = 0; q < 4; ++q) {
        t1[4 * q + 0] = _mm512_shuffle_ps(t0[4 * q + 0], t0[4 * q + 2], 0x44);
        t1[4 * q + 1] = _mm512_shuffle_ps(t0[4 * q + 0], t0[4 * q + 2], 0xEE);
        t1[4 * q + 2] = _mm512_shuffle_ps(t0[4 * q + 1], t0[4 * q + 3], 0x44);
        t1[4 * q + 3] = _mm512_shuffle_ps(t0[4 * q + 1], t0[4 * q + 3], 0xEE);
    }

    for (int s = 0; s < 4; ++s) {
        __m512 u0 = _mm512_shuffle_f32x4(t1[0 + s],  t1[4 + s],  0x44);
        __m512 u1 = _mm512_shuffle_f32x4(t1[0 + s],  t1[4 + s],  0xEE);
        __m512 u2 = _mm512_shuffle_f32x4(t1[8 + s],  t1[12 + s], 0x44);
        __m512 u3 = _mm512_shuffle_f32x4(t1[8 + s],  t1[12 + s], 0xEE);

        _mm512_store_ps(dst + (size_t)(0  + s) * 16, _mm512_shuffle_f32x4(u0, u2, 0x88));
        _mm512_store_ps(dst + (size_t)(4  + s) * 16, _mm512_shuffle_f32x4(u0, u2, 0xDD));
        _mm512_store_ps(dst + (size_t)(8  + s) * 16, _mm512_shuffle_f32x4(u1, u3, 0x88));
        _mm512_store_ps(dst + (size_t)(12 + s) * 16, _mm512_shuffle_f32x4(u1, u3, 0xDD));
    }
}

/* Exact double-precision fallback for extreme-magnitude spectra (>1e18 or extreme weights). */
static int32_t melos_mel_drc_safe_double_fallback(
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
    double stack_mag[2048];
    double* mag_buf = stack_mag;
    double* heap_mag = NULL;
    int32_t active_bins = k_max - k_min;
    if (active_bins > 2048) {
        heap_mag = (double*)malloc((size_t)active_bins * sizeof(double));
        if (!heap_mag) {
            return -1;
        }
        mag_buf = heap_mag;
    }

    const double d_mag_scale = (double)mag_scale;
    const double d_clip_val  = (double)clip_val;
    const double d_drc_c     = (double)drc_c;

    for (int32_t t = 0; t < n_frames; ++t) {
        size_t base = (size_t)t * (size_t)n_bins;
        for (int32_t k = k_min; k < k_max; ++k) {
            double re = (double)spec_re[base + (size_t)k];
            double im = (double)spec_im[base + (size_t)k];
            mag_buf[k - k_min] = hypot(re, im) * d_mag_scale;
        }
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            double acc = 0.0;
            if (rl > 0) {
                int32_t ks = row_k_start[m] - k_min;
                int32_t ro = row_offset[m];
                for (int32_t j = 0; j < rl; ++j) {
                    acc += (double)weights[ro + j] * mag_buf[ks + j];
                }
            }
            double clamped = acc > d_clip_val ? acc : d_clip_val;
            out_mel[(size_t)m * (size_t)n_frames + (size_t)t] = (float)log(clamped * d_drc_c);
        }
    }

    free(heap_mag);
    return 0;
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
    /* 1. Scalar domain & contract guards */
    if (n_frames < 0 || n_frames > 65536) return -1;
    if (n_bins < 1 || n_bins > 8192) return -1;
    if (n_mels < 1 || n_mels > 512) return -1;
    if (n_weights < 0 || n_weights > 262144) return -1;

    if (!isfinite(mag_scale) || mag_scale < 0.0f || mag_scale > 1000.0f) return -1;
    if (!isfinite(clip_val)  || clip_val < 1e-12f || clip_val > 10.0f) return -1;
    if (!isfinite(drc_c)     || drc_c < 1e-6f || drc_c > 1000.0f) return -1;

    /* 2. Pointer NULL guards (non-NULL whenever logical length > 0) */
    const size_t n_spec = (size_t)n_frames * (size_t)n_bins;
    const size_t n_out  = (size_t)n_mels * (size_t)n_frames;

    if (row_k_start == NULL || row_offset == NULL || row_len == NULL) return -1;
    if (n_weights > 0 && weights == NULL) return -1;
    if (n_spec > 0 && (spec_re == NULL || spec_im == NULL)) return -1;
    if (n_out > 0 && out_mel == NULL) return -1;

    /* 3. Validate sparse row intervals and compute active bin range [k_min, k_max) */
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

    /* 4. Vectorized finiteness check + max-abs tracking for weights */
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7fffffff);
    __mmask16 bad_w = 0;
    __m512 v_max_w = _mm512_setzero_ps();
    int32_t wi = 0;
    for (; wi + 16 <= n_weights; wi += 16) {
        __m512 vw = _mm512_loadu_ps(weights + wi);
        bad_w |= _mm512_fpclass_ps_mask(vw, 0x99);
        __m512 vaw = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(vw), v_abs_mask));
        v_max_w = _mm512_max_ps(v_max_w, vaw);
    }
    if (bad_w != 0) return -1;
    float max_abs_w = _mm512_reduce_max_ps(v_max_w);
    for (; wi < n_weights; ++wi) {
        float w = weights[wi];
        if (!isfinite(w)) return -1;
        float aw = fabsf(w);
        if (aw > max_abs_w) max_abs_w = aw;
    }

    /* 5. Early exit for zero frames (after validating scalars, rows, and weights) */
    if (n_frames == 0) return 0;

    /* 6. Vectorized finiteness check + overflow-range scan for spec_re and spec_im */
    __mmask16 bad_spec = 0;
    __m512 v_max_spec = _mm512_setzero_ps();
    size_t idx = 0;
    for (; idx + 64 <= n_spec; idx += 64) {
        __m512 r0 = _mm512_loadu_ps(spec_re + idx + 0);
        __m512 i0 = _mm512_loadu_ps(spec_im + idx + 0);
        __m512 r1 = _mm512_loadu_ps(spec_re + idx + 16);
        __m512 i1 = _mm512_loadu_ps(spec_im + idx + 16);
        __m512 r2 = _mm512_loadu_ps(spec_re + idx + 32);
        __m512 i2 = _mm512_loadu_ps(spec_im + idx + 32);
        __m512 r3 = _mm512_loadu_ps(spec_re + idx + 48);
        __m512 i3 = _mm512_loadu_ps(spec_im + idx + 48);

        bad_spec |= _mm512_fpclass_ps_mask(r0, 0x99) | _mm512_fpclass_ps_mask(i0, 0x99);
        bad_spec |= _mm512_fpclass_ps_mask(r1, 0x99) | _mm512_fpclass_ps_mask(i1, 0x99);
        bad_spec |= _mm512_fpclass_ps_mask(r2, 0x99) | _mm512_fpclass_ps_mask(i2, 0x99);
        bad_spec |= _mm512_fpclass_ps_mask(r3, 0x99) | _mm512_fpclass_ps_mask(i3, 0x99);

        __m512 m0 = _mm512_max_ps(
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(r0), v_abs_mask)),
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(i0), v_abs_mask)));
        __m512 m1 = _mm512_max_ps(
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(r1), v_abs_mask)),
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(i1), v_abs_mask)));
        __m512 m2 = _mm512_max_ps(
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(r2), v_abs_mask)),
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(i2), v_abs_mask)));
        __m512 m3 = _mm512_max_ps(
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(r3), v_abs_mask)),
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(i3), v_abs_mask)));

        v_max_spec = _mm512_max_ps(v_max_spec, _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
    }
    for (; idx + 16 <= n_spec; idx += 16) {
        __m512 r0 = _mm512_loadu_ps(spec_re + idx);
        __m512 i0 = _mm512_loadu_ps(spec_im + idx);
        bad_spec |= _mm512_fpclass_ps_mask(r0, 0x99) | _mm512_fpclass_ps_mask(i0, 0x99);
        __m512 m0 = _mm512_max_ps(
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(r0), v_abs_mask)),
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(i0), v_abs_mask)));
        v_max_spec = _mm512_max_ps(v_max_spec, m0);
    }
    if (bad_spec != 0) return -1;
    float max_abs_spec = _mm512_reduce_max_ps(v_max_spec);
    for (; idx < n_spec; ++idx) {
        float re = spec_re[idx];
        float im = spec_im[idx];
        if (!isfinite(re) || !isfinite(im)) return -1;
        float ar = fabsf(re);
        float ai = fabsf(im);
        if (ar > max_abs_spec) max_abs_spec = ar;
        if (ai > max_abs_spec) max_abs_spec = ai;
    }

    const float log_floor = (float)log((double)clip_val * (double)drc_c);

    /* 7. Degenerate all-empty Mel filterbank or zero mag_scale fast path */
    if (k_min >= k_max || mag_scale == 0.0f) {
        __m512 v_floor = _mm512_set1_ps(log_floor);
        size_t o = 0;
        for (; o + 16 <= n_out; o += 16) {
            _mm512_storeu_ps(out_mel + o, v_floor);
        }
        if (o < n_out) {
            __mmask16 mask = (__mmask16)((1u << (n_out - o)) - 1u);
            _mm512_mask_storeu_ps(out_mel + o, mask, v_floor);
        }
        return 0;
    }

    /* 8. Check if double-precision fallback is needed for extreme scales */
    double underflow_bound = (double)max_abs_w * (double)n_bins * (double)mag_scale * 1e-18;
    double overflow_bound  = (double)max_abs_spec * (double)mag_scale * (double)max_abs_w * (double)n_bins;
    if (max_abs_spec > 1e18f || overflow_bound > 1e35 || underflow_bound > (double)clip_val * 1e-5) {
        return melos_mel_drc_safe_double_fallback(
            spec_re, spec_im, n_frames, n_bins,
            row_k_start, row_offset, row_len, n_mels,
            weights, mag_scale, clip_val, drc_c, out_mel, k_min, k_max
        );
    }

    /* 9. Allocate 64-byte-aligned transposed magnitude slab [active_bins, 16] */
    const int32_t active_bins = k_max - k_min;
    _Alignas(64) float stack_slab[2048 * 16];
    float* mag_slab = stack_slab;
    void* raw_heap = NULL;
    if (active_bins > 2048) {
        raw_heap = malloc((size_t)active_bins * 16u * sizeof(float) + 64u);
        if (!raw_heap) return -1;
        mag_slab = (float*)(((uintptr_t)raw_heap + 63u) & ~(uintptr_t)63u);
    }

    const __m512 v_mag_scale = _mm512_set1_ps(mag_scale);
    const __m512 v_clip_val  = _mm512_set1_ps(clip_val);
    const __m512 v_drc_c     = _mm512_set1_ps(drc_c);
    const __m512 v_log_floor = _mm512_set1_ps(log_floor);
    const size_t stride_bins = (size_t)n_bins;
    const size_t stride_out  = (size_t)n_frames;

    /* 10. Main fast interior loop: tiles of 16 frames */
    int32_t t0 = 0;
    for (; t0 + 16 <= n_frames; t0 += 16) {
        const float* re_rows[16];
        const float* im_rows[16];
        for (int dt = 0; dt < 16; ++dt) {
            size_t base = (size_t)(t0 + dt) * stride_bins + (size_t)k_min;
            re_rows[dt] = spec_re + base;
            im_rows[dt] = spec_im + base;
        }

        /* Phase A: Fused complex magnitude + 16x16 in-register transpose */
        int32_t k = 0;
        for (; k + 16 <= active_bins; k += 16) {
            __m512 r[16];
            for (int dt = 0; dt < 16; ++dt) {
                __m512 vre = _mm512_loadu_ps(re_rows[dt] + k);
                __m512 vim = _mm512_loadu_ps(im_rows[dt] + k);
                __m512 sq  = _mm512_fmadd_ps(vre, vre, _mm512_mul_ps(vim, vim));
                r[dt] = _mm512_mul_ps(_mm512_sqrt_ps(sq), v_mag_scale);
            }
            transpose_16x16_store_ps(mag_slab + (size_t)k * 16u, r);
        }
        /* Clean scalar suffix for remaining <16 bins */
        for (; k < active_bins; ++k) {
            float* dst = mag_slab + (size_t)k * 16u;
            for (int dt = 0; dt < 16; ++dt) {
                float re = re_rows[dt][k];
                float im = im_rows[dt][k];
                dst[dt] = sqrtf(re * re + im * im) * mag_scale;
            }
        }

        /* Phase B: 4x-unrolled sparse Mel broadcast-FMA + fused AVX-512 log DRC */
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            float* out_ptr = out_mel + (size_t)m * stride_out + (size_t)t0;
            if (rl == 0) {
                _mm512_storeu_ps(out_ptr, v_log_floor);
                continue;
            }
            const float* w_ptr = weights + row_offset[m];
            const float* m_ptr = mag_slab + (size_t)(row_k_start[m] - k_min) * 16u;

            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            int32_t j = 0;
            for (; j + 4 <= rl; j += 4) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(m_ptr + (size_t)(j + 0) * 16u), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(m_ptr + (size_t)(j + 1) * 16u), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(m_ptr + (size_t)(j + 2) * 16u), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(m_ptr + (size_t)(j + 3) * 16u), acc3);
            }
            __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
            for (; j < rl; ++j) {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), acc);
            }

            __m512 clamped = _mm512_max_ps(acc, v_clip_val);
            __m512 res     = fast_log_ps_avx512(_mm512_mul_ps(clamped, v_drc_c));
            _mm512_storeu_ps(out_ptr, res);
        }
    }

    /* 11. Suffix boundary tile for remaining 1..15 frames */
    const int32_t rem_frames = n_frames - t0;
    if (rem_frames > 0) {
        const float* re_rows[16];
        const float* im_rows[16];
        for (int dt = 0; dt < rem_frames; ++dt) {
            size_t base = (size_t)(t0 + dt) * stride_bins + (size_t)k_min;
            re_rows[dt] = spec_re + base;
            im_rows[dt] = spec_im + base;
        }

        int32_t k = 0;
        for (; k + 16 <= active_bins; k += 16) {
            __m512 r[16];
            for (int dt = 0; dt < rem_frames; ++dt) {
                __m512 vre = _mm512_loadu_ps(re_rows[dt] + k);
                __m512 vim = _mm512_loadu_ps(im_rows[dt] + k);
                __m512 sq  = _mm512_fmadd_ps(vre, vre, _mm512_mul_ps(vim, vim));
                r[dt] = _mm512_mul_ps(_mm512_sqrt_ps(sq), v_mag_scale);
            }
            for (int dt = rem_frames; dt < 16; ++dt) {
                r[dt] = _mm512_setzero_ps();
            }
            transpose_16x16_store_ps(mag_slab + (size_t)k * 16u, r);
        }
        for (; k < active_bins; ++k) {
            float* dst = mag_slab + (size_t)k * 16u;
            for (int dt = 0; dt < rem_frames; ++dt) {
                float re = re_rows[dt][k];
                float im = im_rows[dt][k];
                dst[dt] = sqrtf(re * re + im * im) * mag_scale;
            }
            for (int dt = rem_frames; dt < 16; ++dt) {
                dst[dt] = 0.0f;
            }
        }

        const __mmask16 tail_mask = (__mmask16)((1u << rem_frames) - 1u);
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            float* out_ptr = out_mel + (size_t)m * stride_out + (size_t)t0;
            if (rl == 0) {
                _mm512_mask_storeu_ps(out_ptr, tail_mask, v_log_floor);
                continue;
            }
            const float* w_ptr = weights + row_offset[m];
            const float* m_ptr = mag_slab + (size_t)(row_k_start[m] - k_min) * 16u;

            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            int32_t j = 0;
            for (; j + 4 <= rl; j += 4) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(m_ptr + (size_t)(j + 0) * 16u), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(m_ptr + (size_t)(j + 1) * 16u), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(m_ptr + (size_t)(j + 2) * 16u), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(m_ptr + (size_t)(j + 3) * 16u), acc3);
            }
            __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
            for (; j < rl; ++j) {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16u), acc);
            }

            __m512 clamped = _mm512_max_ps(acc, v_clip_val);
            __m512 res     = fast_log_ps_avx512(_mm512_mul_ps(clamped, v_drc_c));
            _mm512_mask_storeu_ps(out_ptr, tail_mask, res);
        }
    }

    free(raw_heap);
    return 0;
}