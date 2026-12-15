#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* 64-byte aligned scratch slab for up to 8192 bins x 32 frames (1 MB, fits in Tiger Lake L2). */
static __attribute__((aligned(64))) float s_mag_tile[8192 * 32];

/* In-register 16x16 AVX-512 float transpose: r[f] (bins 0..15) -> o[b] (frames 0..15). */
static inline void transpose_16x16_ps(const __m512 r[16], __m512 o[16]) {
    __m512 t[16], u[16], v[16];

    /* Stage 1: 32-bit interleave within 128-bit lanes */
    for (int i = 0; i < 16; i += 2) {
        t[i]     = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }

    /* Stage 2: 64-bit shuffle within 128-bit lanes */
    for (int g = 0; g < 16; g += 4) {
        u[g + 0] = _mm512_shuffle_ps(t[g + 0], t[g + 2], 0x44);
        u[g + 1] = _mm512_shuffle_ps(t[g + 0], t[g + 2], 0xEE);
        u[g + 2] = _mm512_shuffle_ps(t[g + 1], t[g + 3], 0x44);
        u[g + 3] = _mm512_shuffle_ps(t[g + 1], t[g + 3], 0xEE);
    }

    /* Stage 3: 128-bit lane shuffle */
    for (int j = 0; j < 4; ++j) {
        v[0 + j]  = _mm512_shuffle_f32x4(u[0 + j], u[4 + j], 0x44);
        v[4 + j]  = _mm512_shuffle_f32x4(u[0 + j], u[4 + j], 0xEE);
        v[8 + j]  = _mm512_shuffle_f32x4(u[8 + j], u[12 + j], 0x44);
        v[12 + j] = _mm512_shuffle_f32x4(u[8 + j], u[12 + j], 0xEE);
    }

    /* Stage 4: final 128-bit lane shuffle */
    for (int j = 0; j < 4; ++j) {
        o[j + 0]  = _mm512_shuffle_f32x4(v[0 + j], v[8 + j], 0x88);
        o[j + 4]  = _mm512_shuffle_f32x4(v[0 + j], v[8 + j], 0xDD);
        o[j + 8]  = _mm512_shuffle_f32x4(v[4 + j], v[12 + j], 0x88);
        o[j + 12] = _mm512_shuffle_f32x4(v[4 + j], v[12 + j], 0xDD);
    }
}

/* Vectorized ln(x) + log_drc_c for positive normal float32 x using Cephes minimax polynomial (Estrin). */
static inline __m512 logf_add_avx512(__m512 x, __m512 v_log_drc_c) {
    const __m512i v_sqrt_half_i = _mm512_set1_epi32(0x3f3504f3);
    const __m512i v_mant_mask   = _mm512_set1_epi32(0x007fffff);
    const __m512  v_one         = _mm512_set1_ps(1.0f);
    const __m512  v_neg_half    = _mm512_set1_ps(-0.5f);
    const __m512  v_ln2_hi      = _mm512_set1_ps(0.693359375f);
    const __m512  v_ln2_lo      = _mm512_set1_ps(-2.12194440e-4f);

    const __m512 c1 = _mm512_set1_ps( 3.3333331174e-1f);
    const __m512 c2 = _mm512_set1_ps(-2.4999993993e-1f);
    const __m512 c3 = _mm512_set1_ps( 2.0000714765e-1f);
    const __m512 c4 = _mm512_set1_ps(-1.6668057665e-1f);
    const __m512 c5 = _mm512_set1_ps( 1.4249322787e-1f);
    const __m512 c6 = _mm512_set1_ps(-1.2420140846e-1f);
    const __m512 c7 = _mm512_set1_ps( 1.1676998740e-1f);
    const __m512 c8 = _mm512_set1_ps(-1.1514610310e-1f);
    const __m512 c9 = _mm512_set1_ps( 7.0376836292e-2f);

    __m512i xi   = _mm512_castps_si512(x);
    __m512i xadj = _mm512_sub_epi32(xi, v_sqrt_half_i);
    __m512  ef   = _mm512_cvtepi32_ps(_mm512_srai_epi32(xadj, 23));
    __m512  m    = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(xadj, v_mant_mask), v_sqrt_half_i));

    __m512 f  = _mm512_sub_ps(m, v_one);
    __m512 f2 = _mm512_mul_ps(f, f);
    __m512 f4 = _mm512_mul_ps(f2, f2);
    __m512 f3 = _mm512_mul_ps(f2, f);

    __m512 p01 = _mm512_fmadd_ps(c2, f, c1);
    __m512 p23 = _mm512_fmadd_ps(c4, f, c3);
    __m512 p45 = _mm512_fmadd_ps(c6, f, c5);
    __m512 p67 = _mm512_fmadd_ps(c8, f, c7);

    __m512 q0 = _mm512_fmadd_ps(p23, f2, p01);
    __m512 q1 = _mm512_fmadd_ps(p67, f2, p45);
    q1        = _mm512_fmadd_ps(c9, f4, q1);
    __m512 p  = _mm512_fmadd_ps(q1, f4, q0);

    __m512 y = _mm512_fmadd_ps(p, f3, _mm512_mul_ps(v_neg_half, f2));
    y        = _mm512_fmadd_ps(ef, v_ln2_lo, y);
    y        = _mm512_add_ps(y, f);
    y        = _mm512_fmadd_ps(ef, v_ln2_hi, y);
    return _mm512_add_ps(y, v_log_drc_c);
}

/* Dual-vector interleaved logf to hide FMA latency across 32 frames simultaneously. */
static inline void logf_add_avx512_x2(
    __m512 x0,
    __m512 x1,
    __m512 v_log_drc_c,
    __m512* out0,
    __m512* out1
) {
    const __m512i v_sqrt_half_i = _mm512_set1_epi32(0x3f3504f3);
    const __m512i v_mant_mask   = _mm512_set1_epi32(0x007fffff);
    const __m512  v_one         = _mm512_set1_ps(1.0f);
    const __m512  v_neg_half    = _mm512_set1_ps(-0.5f);
    const __m512  v_ln2_hi      = _mm512_set1_ps(0.693359375f);
    const __m512  v_ln2_lo      = _mm512_set1_ps(-2.12194440e-4f);

    const __m512 c1 = _mm512_set1_ps( 3.3333331174e-1f);
    const __m512 c2 = _mm512_set1_ps(-2.4999993993e-1f);
    const __m512 c3 = _mm512_set1_ps( 2.0000714765e-1f);
    const __m512 c4 = _mm512_set1_ps(-1.6668057665e-1f);
    const __m512 c5 = _mm512_set1_ps( 1.4249322787e-1f);
    const __m512 c6 = _mm512_set1_ps(-1.2420140846e-1f);
    const __m512 c7 = _mm512_set1_ps( 1.1676998740e-1f);
    const __m512 c8 = _mm512_set1_ps(-1.1514610310e-1f);
    const __m512 c9 = _mm512_set1_ps( 7.0376836292e-2f);

    __m512i xadj0 = _mm512_sub_epi32(_mm512_castps_si512(x0), v_sqrt_half_i);
    __m512i xadj1 = _mm512_sub_epi32(_mm512_castps_si512(x1), v_sqrt_half_i);

    __m512 ef0 = _mm512_cvtepi32_ps(_mm512_srai_epi32(xadj0, 23));
    __m512 ef1 = _mm512_cvtepi32_ps(_mm512_srai_epi32(xadj1, 23));

    __m512 m0 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(xadj0, v_mant_mask), v_sqrt_half_i));
    __m512 m1 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(xadj1, v_mant_mask), v_sqrt_half_i));

    __m512 f0  = _mm512_sub_ps(m0, v_one);
    __m512 f1  = _mm512_sub_ps(m1, v_one);
    __m512 f20 = _mm512_mul_ps(f0, f0);
    __m512 f21 = _mm512_mul_ps(f1, f1);
    __m512 f40 = _mm512_mul_ps(f20, f20);
    __m512 f41 = _mm512_mul_ps(f21, f21);
    __m512 f30 = _mm512_mul_ps(f20, f0);
    __m512 f31 = _mm512_mul_ps(f21, f1);

    __m512 p01_0 = _mm512_fmadd_ps(c2, f0, c1);
    __m512 p01_1 = _mm512_fmadd_ps(c2, f1, c1);
    __m512 p23_0 = _mm512_fmadd_ps(c4, f0, c3);
    __m512 p23_1 = _mm512_fmadd_ps(c4, f1, c3);
    __m512 p45_0 = _mm512_fmadd_ps(c6, f0, c5);
    __m512 p45_1 = _mm512_fmadd_ps(c6, f1, c5);
    __m512 p67_0 = _mm512_fmadd_ps(c8, f0, c7);
    __m512 p67_1 = _mm512_fmadd_ps(c8, f1, c7);

    __m512 q0_0 = _mm512_fmadd_ps(p23_0, f20, p01_0);
    __m512 q0_1 = _mm512_fmadd_ps(p23_1, f21, p01_1);
    __m512 q1_0 = _mm512_fmadd_ps(p67_0, f20, p45_0);
    __m512 q1_1 = _mm512_fmadd_ps(p67_1, f21, p45_1);

    q1_0 = _mm512_fmadd_ps(c9, f40, q1_0);
    q1_1 = _mm512_fmadd_ps(c9, f41, q1_1);

    __m512 p0 = _mm512_fmadd_ps(q1_0, f40, q0_0);
    __m512 p1 = _mm512_fmadd_ps(q1_1, f41, q0_1);

    __m512 y0 = _mm512_fmadd_ps(p0, f30, _mm512_mul_ps(v_neg_half, f20));
    __m512 y1 = _mm512_fmadd_ps(p1, f31, _mm512_mul_ps(v_neg_half, f21));
    y0        = _mm512_fmadd_ps(ef0, v_ln2_lo, y0);
    y1        = _mm512_fmadd_ps(ef1, v_ln2_lo, y1);
    y0        = _mm512_add_ps(y0, f0);
    y1        = _mm512_add_ps(y1, f1);
    y0        = _mm512_fmadd_ps(ef0, v_ln2_hi, y0);
    y1        = _mm512_fmadd_ps(ef1, v_ln2_hi, y1);

    *out0 = _mm512_add_ps(y0, v_log_drc_c);
    *out1 = _mm512_add_ps(y1, v_log_drc_c);
}

/* Vectorized finiteness check + max-abs scan (exact, zero over-read). Returns 1 if all finite, 0 otherwise. */
static int check_finite_and_maxabs(const float* ptr, size_t n, float* out_max_abs) {
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7fffffff);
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

        /* 0x99 = QNaN (0x01) | +Inf (0x08) | -Inf (0x10) | SNaN (0x80) */
        bad |= _mm512_fpclass_ps_mask(a0, 0x99);
        bad |= _mm512_fpclass_ps_mask(a1, 0x99);
        bad |= _mm512_fpclass_ps_mask(a2, 0x99);
        bad |= _mm512_fpclass_ps_mask(a3, 0x99);

        vmax0 = _mm512_max_ps(vmax0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a0), v_abs_mask)));
        vmax1 = _mm512_max_ps(vmax1, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a1), v_abs_mask)));
        vmax2 = _mm512_max_ps(vmax2, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a2), v_abs_mask)));
        vmax3 = _mm512_max_ps(vmax3, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a3), v_abs_mask)));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 a0 = _mm512_loadu_ps(ptr + i);
        bad |= _mm512_fpclass_ps_mask(a0, 0x99);
        vmax0 = _mm512_max_ps(vmax0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a0), v_abs_mask)));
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

/* Exact double-precision fallback for extreme dynamic range inputs (overflow/underflow safe). */
static void melos_mel_drc_double_fallback(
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
    static double s_mag_dbl[8192];
    const double d_mag_scale = (double)mag_scale;
    const double d_clip_val  = (double)clip_val;
    const double d_drc_c     = (double)drc_c;

    for (int32_t t = 0; t < n_frames; ++t) {
        size_t base = (size_t)t * (size_t)n_bins;
        for (int32_t k = k_min; k < k_max; ++k) {
            s_mag_dbl[k] = hypot((double)spec_re[base + (size_t)k], (double)spec_im[base + (size_t)k]) * d_mag_scale;
        }
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            double acc = 0.0;
            if (rl > 0) {
                int32_t ks = row_k_start[m];
                int32_t ro = row_offset[m];
                for (int32_t j = 0; j < rl; ++j) {
                    acc += (double)weights[ro + j] * s_mag_dbl[ks + j];
                }
            }
            double clamped = (acc > d_clip_val) ? acc : d_clip_val;
            out_mel[(size_t)m * (size_t)n_frames + (size_t)t] = (float)log(clamped * d_drc_c);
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
    /* 1. Scalar contract & range guards */
    if (n_frames < 0 || n_frames > 65536) return -1;
    if (n_bins < 1 || n_bins > 8192) return -1;
    if (n_mels < 1 || n_mels > 512) return -1;
    if (n_weights < 0 || n_weights > 262144) return -1;
    if (!isfinite(mag_scale) || mag_scale < 0.0f || mag_scale > 1000.0f) return -1;
    if (!isfinite(clip_val) || clip_val < 1e-12f || clip_val > 10.0f) return -1;
    if (!isfinite(drc_c) || drc_c < 1e-6f || drc_c > 1000.0f) return -1;

    /* 2. Pointer non-NULL guards when length > 0 */
    if (row_k_start == NULL || row_offset == NULL || row_len == NULL) return -1;
    if (n_weights > 0 && weights == NULL) return -1;
    if (n_frames > 0) {
        if (spec_re == NULL || spec_im == NULL || out_mel == NULL) return -1;
    }

    /* 3. Sparse row interval bounds validation + active bin span [k_min, k_max) */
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

    /* 4. Finiteness validation of weights */
    float max_abs_w = 0.0f;
    if (n_weights > 0) {
        if (!check_finite_and_maxabs(weights, (size_t)n_weights, &max_abs_w)) {
            return -1;
        }
    }

    if (n_frames == 0) {
        return 0;
    }

    /* 5. Finiteness validation of spec_re and spec_im before writing out_mel */
    const size_t spec_len = (size_t)n_frames * (size_t)n_bins;
    float max_abs_re = 0.0f;
    float max_abs_im = 0.0f;
    if (!check_finite_and_maxabs(spec_re, spec_len, &max_abs_re)) return -1;
    if (!check_finite_and_maxabs(spec_im, spec_len, &max_abs_im)) return -1;

    /* Fast constant fill if no Mel band uses any bin or mag_scale == 0 */
    if (k_min >= k_max || mag_scale == 0.0f) {
        const float fill_val = (float)log((double)clip_val * (double)drc_c);
        const __m512 v_fill = _mm512_set1_ps(fill_val);
        const size_t out_len = (size_t)n_mels * (size_t)n_frames;
        size_t i = 0;
        for (; i + 16 <= out_len; i += 16) {
            _mm512_storeu_ps(out_mel + i, v_fill);
        }
        for (; i < out_len; ++i) {
            out_mel[i] = fill_val;
        }
        return 0;
    }

    /* 6. Check dynamic range safety for float32 hypot + accumulation */
    const float max_abs_spec = (max_abs_re > max_abs_im) ? max_abs_re : max_abs_im;
    const double d_max_mag = (double)max_abs_spec * 1.4142135623730951 * (double)mag_scale;
    const double d_max_acc = d_max_mag * (double)max_abs_w * (double)n_bins;
    const double d_subnorm_bound = (double)max_abs_w * (double)mag_scale;
    if (max_abs_spec >= 1e18f || d_max_mag >= 1e30 || d_max_acc >= 1e35 || d_subnorm_bound >= 1e3) {
        melos_mel_drc_double_fallback(
            spec_re, spec_im, n_frames, n_bins,
            row_k_start, row_offset, row_len, n_mels,
            weights, mag_scale, clip_val, drc_c, out_mel,
            k_min, k_max
        );
        return 0;
    }

    /* 7. Main AVX-512 tiled path: T_TILE = 32 frames */
    const __m512 v_mag_scale = _mm512_set1_ps(mag_scale);
    const __m512 v_clip_val  = _mm512_set1_ps(clip_val);
    const __m512 v_log_drc_c = _mm512_set1_ps((float)log((double)drc_c));
    const size_t stride_bins = (size_t)n_bins;

    int32_t t0 = 0;
    for (; t0 + 32 <= n_frames; t0 += 32) {
        /* 7a. Compute mag and 16x16 in-register transpose into s_mag_tile[k * 32 + 0..31] */
        int32_t k = k_min;
        for (; k + 16 <= k_max; k += 16) {
            __m512 r[16], o[16];

            /* First 16 frames: t0 .. t0 + 15 */
            for (int f = 0; f < 16; ++f) {
                size_t idx = (size_t)(t0 + f) * stride_bins + (size_t)k;
                __m512 re = _mm512_loadu_ps(spec_re + idx);
                __m512 im = _mm512_loadu_ps(spec_im + idx);
                __m512 mag2 = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
                r[f] = _mm512_mul_ps(_mm512_sqrt_ps(mag2), v_mag_scale);
            }
            transpose_16x16_ps(r, o);
            for (int b = 0; b < 16; ++b) {
                _mm512_store_ps(s_mag_tile + (size_t)(k + b) * 32, o[b]);
            }

            /* Next 16 frames: t0 + 16 .. t0 + 31 */
            for (int f = 0; f < 16; ++f) {
                size_t idx = (size_t)(t0 + 16 + f) * stride_bins + (size_t)k;
                __m512 re = _mm512_loadu_ps(spec_re + idx);
                __m512 im = _mm512_loadu_ps(spec_im + idx);
                __m512 mag2 = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
                r[f] = _mm512_mul_ps(_mm512_sqrt_ps(mag2), v_mag_scale);
            }
            transpose_16x16_ps(r, o);
            for (int b = 0; b < 16; ++b) {
                _mm512_store_ps(s_mag_tile + (size_t)(k + b) * 32 + 16, o[b]);
            }
        }
        /* Tail bins (< 16) for 32 frames */
        for (; k < k_max; ++k) {
            float* dst = s_mag_tile + (size_t)k * 32;
            for (int f = 0; f < 32; ++f) {
                size_t idx = (size_t)(t0 + f) * stride_bins + (size_t)k;
                float re = spec_re[idx];
                float im = spec_im[idx];
                dst[f] = sqrtf(re * re + im * im) * mag_scale;
            }
        }

        /* 7b. Sparse Mel projection (4-accumulator FMA) + dual-vector logf + contiguous store */
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc_lo, acc_hi;
            if (rl > 0) {
                const float* w_ptr = weights + row_offset[m];
                const float* m_ptr = s_mag_tile + (size_t)row_k_start[m] * 32;
                __m512 a0_lo = _mm512_setzero_ps();
                __m512 a0_hi = _mm512_setzero_ps();
                __m512 a1_lo = _mm512_setzero_ps();
                __m512 a1_hi = _mm512_setzero_ps();
                int32_t j = 0;
                for (; j + 2 <= rl; j += 2) {
                    __m512 w0 = _mm512_set1_ps(w_ptr[j]);
                    __m512 w1 = _mm512_set1_ps(w_ptr[j + 1]);
                    const float* mp0 = m_ptr + (size_t)j * 32;
                    a0_lo = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0), a0_lo);
                    a0_hi = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0 + 16), a0_hi);
                    a1_lo = _mm512_fmadd_ps(w1, _mm512_load_ps(mp0 + 32), a1_lo);
                    a1_hi = _mm512_fmadd_ps(w1, _mm512_load_ps(mp0 + 48), a1_hi);
                }
                if (j < rl) {
                    __m512 w0 = _mm512_set1_ps(w_ptr[j]);
                    const float* mp0 = m_ptr + (size_t)j * 32;
                    a0_lo = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0), a0_lo);
                    a0_hi = _mm512_fmadd_ps(w0, _mm512_load_ps(mp0 + 16), a0_hi);
                }
                acc_lo = _mm512_add_ps(a0_lo, a1_lo);
                acc_hi = _mm512_add_ps(a0_hi, a1_hi);
            } else {
                acc_lo = _mm512_setzero_ps();
                acc_hi = _mm512_setzero_ps();
            }

            acc_lo = _mm512_max_ps(acc_lo, v_clip_val);
            acc_hi = _mm512_max_ps(acc_hi, v_clip_val);

            __m512 res_lo, res_hi;
            logf_add_avx512_x2(acc_lo, acc_hi, v_log_drc_c, &res_lo, &res_hi);

            float* out_row = out_mel + (size_t)m * (size_t)n_frames + (size_t)t0;
            _mm512_storeu_ps(out_row, res_lo);
            _mm512_storeu_ps(out_row + 16, res_hi);
        }
    }

    /* 8. Remaining 16-frame tile (if n_frames - t0 >= 16) */
    if (t0 + 16 <= n_frames) {
        int32_t k = k_min;
        for (; k + 16 <= k_max; k += 16) {
            __m512 r[16], o[16];
            for (int f = 0; f < 16; ++f) {
                size_t idx = (size_t)(t0 + f) * stride_bins + (size_t)k;
                __m512 re = _mm512_loadu_ps(spec_re + idx);
                __m512 im = _mm512_loadu_ps(spec_im + idx);
                __m512 mag2 = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
                r[f] = _mm512_mul_ps(_mm512_sqrt_ps(mag2), v_mag_scale);
            }
            transpose_16x16_ps(r, o);
            for (int b = 0; b < 16; ++b) {
                _mm512_store_ps(s_mag_tile + (size_t)(k + b) * 16, o[b]);
            }
        }
        for (; k < k_max; ++k) {
            float* dst = s_mag_tile + (size_t)k * 16;
            for (int f = 0; f < 16; ++f) {
                size_t idx = (size_t)(t0 + f) * stride_bins + (size_t)k;
                float re = spec_re[idx];
                float im = spec_im[idx];
                dst[f] = sqrtf(re * re + im * im) * mag_scale;
            }
        }

        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc;
            if (rl > 0) {
                const float* w_ptr = weights + row_offset[m];
                const float* m_ptr = s_mag_tile + (size_t)row_k_start[m] * 16;
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                int32_t j = 0;
                for (; j + 4 <= rl; j += 4) {
                    const float* mp = m_ptr + (size_t)j * 16;
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(mp +  0), a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(mp + 16), a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(mp + 32), a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(mp + 48), a3);
                }
                for (; j < rl; ++j) {
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16), a0);
                }
                acc = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            } else {
                acc = _mm512_setzero_ps();
            }
            acc = _mm512_max_ps(acc, v_clip_val);
            __m512 res = logf_add_avx512(acc, v_log_drc_c);
            _mm512_storeu_ps(out_mel + (size_t)m * (size_t)n_frames + (size_t)t0, res);
        }
        t0 += 16;
    }

    /* 9. Final tail frames (1..15 frames), zero-padded in s_mag_tile[k * 16] */
    if (t0 < n_frames) {
        const int32_t rem = n_frames - t0;
        int32_t k = k_min;
        for (; k + 16 <= k_max; k += 16) {
            __m512 r[16], o[16];
            for (int f = 0; f < rem; ++f) {
                size_t idx = (size_t)(t0 + f) * stride_bins + (size_t)k;
                __m512 re = _mm512_loadu_ps(spec_re + idx);
                __m512 im = _mm512_loadu_ps(spec_im + idx);
                __m512 mag2 = _mm512_fmadd_ps(re, re, _mm512_mul_ps(im, im));
                r[f] = _mm512_mul_ps(_mm512_sqrt_ps(mag2), v_mag_scale);
            }
            for (int f = rem; f < 16; ++f) {
                r[f] = _mm512_setzero_ps();
            }
            transpose_16x16_ps(r, o);
            for (int b = 0; b < 16; ++b) {
                _mm512_store_ps(s_mag_tile + (size_t)(k + b) * 16, o[b]);
            }
        }
        for (; k < k_max; ++k) {
            float* dst = s_mag_tile + (size_t)k * 16;
            for (int f = 0; f < rem; ++f) {
                size_t idx = (size_t)(t0 + f) * stride_bins + (size_t)k;
                float re = spec_re[idx];
                float im = spec_im[idx];
                dst[f] = sqrtf(re * re + im * im) * mag_scale;
            }
            for (int f = rem; f < 16; ++f) {
                dst[f] = 0.0f;
            }
        }

        __attribute__((aligned(64))) float tmp_out[16];
        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            __m512 acc;
            if (rl > 0) {
                const float* w_ptr = weights + row_offset[m];
                const float* m_ptr = s_mag_tile + (size_t)row_k_start[m] * 16;
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                int32_t j = 0;
                for (; j + 4 <= rl; j += 4) {
                    const float* mp = m_ptr + (size_t)j * 16;
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 0]), _mm512_load_ps(mp +  0), a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 1]), _mm512_load_ps(mp + 16), a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 2]), _mm512_load_ps(mp + 32), a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j + 3]), _mm512_load_ps(mp + 48), a3);
                }
                for (; j < rl; ++j) {
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(w_ptr[j]), _mm512_load_ps(m_ptr + (size_t)j * 16), a0);
                }
                acc = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            } else {
                acc = _mm512_setzero_ps();
            }
            acc = _mm512_max_ps(acc, v_clip_val);
            __m512 res = logf_add_avx512(acc, v_log_drc_c);
            _mm512_store_ps(tmp_out, res);
            memcpy(out_mel + (size_t)m * (size_t)n_frames + (size_t)t0, tmp_out, (size_t)rem * sizeof(float));
        }
    }

    return 0;
}