#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#include <immintrin.h>

typedef struct {
    double b0_0, b1_0, b2_0, a1_0, a2_0;
    double b0_1, b1_1, b2_1, a1_1, a2_1;
    double z0_0, z1_0, z0_1, z1_1;
    int use_simd;
    double h[8];
    double P[4][8];
    double g[8][4];
    double ak_col[4][4];
} KWeightFilter;

static inline int is_bounded_finite(double v) {
    return isfinite(v) && fabs(v) < 1e100;
}

static void init_kweight_filter(KWeightFilter* f, const double* sos) {
    double inv0 = (sos[3] == 1.0) ? 1.0 : (1.0 / sos[3]);
    double inv1 = (sos[9] == 1.0) ? 1.0 : (1.0 / sos[9]);

    f->b0_0 = sos[0] * inv0;
    f->b1_0 = sos[1] * inv0;
    f->b2_0 = sos[2] * inv0;
    f->a1_0 = sos[4] * inv0;
    f->a2_0 = sos[5] * inv0;

    f->b0_1 = sos[6] * inv1;
    f->b1_1 = sos[7] * inv1;
    f->b2_1 = sos[8] * inv1;
    f->a1_1 = sos[10] * inv1;
    f->a2_1 = sos[11] * inv1;

    f->z0_0 = 0.0;
    f->z1_0 = 0.0;
    f->z0_1 = 0.0;
    f->z1_1 = 0.0;

    double c0 = f->b1_0 - f->a1_0 * f->b0_0;
    double c1 = f->b2_0 - f->a2_0 * f->b0_0;
    double d0 = f->b1_1 - f->a1_1 * f->b0_1;
    double d1 = f->b2_1 - f->a2_1 * f->b0_1;

    double A[4][4] = {
        { -f->a1_0, 1.0,  0.0,      0.0 },
        { -f->a2_0, 0.0,  0.0,      0.0 },
        {  d0,      0.0, -f->a1_1,  1.0 },
        {  d1,      0.0, -f->a2_1,  0.0 }
    };
    double B[4] = { c0, c1, d0 * f->b0_0, d1 * f->b0_0 };
    double D = f->b0_1 * f->b0_0;

    int ok = 1;
    double vec_b[8][4];
    for (int r = 0; r < 4; ++r) {
        vec_b[0][r] = B[r];
    }
    for (int m = 1; m < 8; ++m) {
        for (int r = 0; r < 4; ++r) {
            double s = 0.0;
            for (int c = 0; c < 4; ++c) {
                s += A[r][c] * vec_b[m - 1][c];
            }
            vec_b[m][r] = s;
        }
    }

    f->h[0] = D;
    if (!is_bounded_finite(D)) ok = 0;
    for (int m = 1; m < 8; ++m) {
        double hm = f->b0_1 * vec_b[m - 1][0] + vec_b[m - 1][2];
        f->h[m] = hm;
        if (!is_bounded_finite(hm)) ok = 0;
    }

    for (int j = 0; j < 8; ++j) {
        for (int r = 0; r < 4; ++r) {
            double v = vec_b[7 - j][r];
            f->g[j][r] = v;
            if (!is_bounded_finite(v)) ok = 0;
        }
    }

    double Ak[4][4] = {
        { 1.0, 0.0, 0.0, 0.0 },
        { 0.0, 1.0, 0.0, 0.0 },
        { 0.0, 0.0, 1.0, 0.0 },
        { 0.0, 0.0, 0.0, 1.0 }
    };
    for (int k = 0; k < 8; ++k) {
        for (int m = 0; m < 4; ++m) {
            double p = f->b0_1 * Ak[0][m] + Ak[2][m];
            f->P[m][k] = p;
            if (!is_bounded_finite(p)) ok = 0;
        }
        double next_Ak[4][4];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                double s = 0.0;
                for (int t = 0; t < 4; ++t) {
                    s += A[r][t] * Ak[t][c];
                }
                next_Ak[r][c] = s;
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                Ak[r][c] = next_Ak[r][c];
            }
        }
    }

    for (int m = 0; m < 4; ++m) {
        for (int r = 0; r < 4; ++r) {
            double v = Ak[r][m];
            f->ak_col[m][r] = v;
            if (!is_bounded_finite(v)) ok = 0;
        }
    }

    f->use_simd = ok;
}

static inline double process_chunk_scalar(
    KWeightFilter* f,
    const float* audio,
    int32_t start,
    int32_t end
) {
    double b0_0 = f->b0_0, b1_0 = f->b1_0, b2_0 = f->b2_0, a1_0 = f->a1_0, a2_0 = f->a2_0;
    double b0_1 = f->b0_1, b1_1 = f->b1_1, b2_1 = f->b2_1, a1_1 = f->a1_1, a2_1 = f->a2_1;
    double z0_0 = f->z0_0, z1_0 = f->z1_0, z0_1 = f->z0_1, z1_1 = f->z1_1;
    double sum_sq = 0.0;

    for (int32_t i = start; i < end; ++i) {
        double raw = (double)audio[i];
        double x0 = isfinite(raw) ? raw : 0.0;

        double y0 = b0_0 * x0 + z0_0;
        z0_0 = b1_0 * x0 - a1_0 * y0 + z1_0;
        z1_0 = b2_0 * x0 - a2_0 * y0;

        double y1 = b0_1 * y0 + z0_1;
        z0_1 = b1_1 * y0 - a1_1 * y1 + z1_1;
        z1_1 = b2_1 * y0 - a2_1 * y1;

        sum_sq += y1 * y1;
    }

    f->z0_0 = z0_0;
    f->z1_0 = z1_0;
    f->z0_1 = z0_1;
    f->z1_1 = z1_1;
    return sum_sq;
}

static inline double process_chunk(
    KWeightFilter* f,
    const float* audio,
    int32_t start,
    int32_t end
) {
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
    if (!f->use_simd || (end - start) < 8) {
        return process_chunk_scalar(f, audio, start, end);
    }

    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m512i zero_i = _mm512_setzero_si512();

    const __m512d P0 = _mm512_loadu_pd(f->P[0]);
    const __m512d P1 = _mm512_loadu_pd(f->P[1]);
    const __m512d P2 = _mm512_loadu_pd(f->P[2]);
    const __m512d P3 = _mm512_loadu_pd(f->P[3]);

    const __m512d G01 = _mm512_insertf64x4(
        _mm512_castpd256_pd512(_mm256_loadu_pd(f->g[0])),
        _mm256_loadu_pd(f->g[1]), 1);
    const __m512d G23 = _mm512_insertf64x4(
        _mm512_castpd256_pd512(_mm256_loadu_pd(f->g[2])),
        _mm256_loadu_pd(f->g[3]), 1);
    const __m512d G45 = _mm512_insertf64x4(
        _mm512_castpd256_pd512(_mm256_loadu_pd(f->g[4])),
        _mm256_loadu_pd(f->g[5]), 1);
    const __m512d G67 = _mm512_insertf64x4(
        _mm512_castpd256_pd512(_mm256_loadu_pd(f->g[6])),
        _mm256_loadu_pd(f->g[7]), 1);

    const __m512i idx_01 = _mm512_set_epi64(1, 1, 1, 1, 0, 0, 0, 0);
    const __m512i idx_23 = _mm512_set_epi64(3, 3, 3, 3, 2, 2, 2, 2);
    const __m512i idx_45 = _mm512_set_epi64(5, 5, 5, 5, 4, 4, 4, 4);
    const __m512i idx_67 = _mm512_set_epi64(7, 7, 7, 7, 6, 6, 6, 6);

    const __m256d ak0 = _mm256_loadu_pd(f->ak_col[0]);
    const __m256d ak1 = _mm256_loadu_pd(f->ak_col[1]);
    const __m256d ak2 = _mm256_loadu_pd(f->ak_col[2]);
    const __m256d ak3 = _mm256_loadu_pd(f->ak_col[3]);

    const double* h = f->h;

    __m256d s_vec = _mm256_set_pd(f->z1_1, f->z0_1, f->z1_0, f->z0_0);
    __m512d acc_sq = _mm512_setzero_pd();

    int32_t i = start;
    for (; i + 8 <= end; i += 8) {
        __m256 vf = _mm256_loadu_ps(audio + i);
        __m256i vi = _mm256_castps_si256(vf);
        __mmask8 fin_mask = _mm256_cmpneq_epi32_mask(_mm256_and_si256(vi, exp_mask), exp_mask);
        __m512d vx = _mm512_maskz_cvtps_pd(fin_mask, vf);
        __m512i vxi = _mm512_castpd_si512(vx);

        /* Zero-state output y_zs = sum_{k=0}^{7} h[k] * shift_right_zero(vx, k) */
        __m512d y = _mm512_mul_pd(vx, _mm512_set1_pd(h[0]));
        y = _mm512_fmadd_pd(_mm512_castsi512_pd(_mm512_alignr_epi64(vxi, zero_i, 7)), _mm512_set1_pd(h[1]), y);
        y = _mm512_fmadd_pd(_mm512_castsi512_pd(_mm512_alignr_epi64(vxi, zero_i, 6)), _mm512_set1_pd(h[2]), y);
        y = _mm512_fmadd_pd(_mm512_castsi512_pd(_mm512_alignr_epi64(vxi, zero_i, 5)), _mm512_set1_pd(h[3]), y);
        y = _mm512_fmadd_pd(_mm512_castsi512_pd(_mm512_alignr_epi64(vxi, zero_i, 4)), _mm512_set1_pd(h[4]), y);
        y = _mm512_fmadd_pd(_mm512_castsi512_pd(_mm512_alignr_epi64(vxi, zero_i, 3)), _mm512_set1_pd(h[5]), y);
        y = _mm512_fmadd_pd(_mm512_castsi512_pd(_mm512_alignr_epi64(vxi, zero_i, 2)), _mm512_set1_pd(h[6]), y);
        y = _mm512_fmadd_pd(_mm512_castsi512_pd(_mm512_alignr_epi64(vxi, zero_i, 1)), _mm512_set1_pd(h[7]), y);

        /* Input contribution to next state: delta_s = sum_{j=0}^{7} x_j * g_j */
        __m512d ds = _mm512_mul_pd(_mm512_permutexvar_pd(idx_01, vx), G01);
        ds = _mm512_fmadd_pd(_mm512_permutexvar_pd(idx_23, vx), G23, ds);
        ds = _mm512_fmadd_pd(_mm512_permutexvar_pd(idx_45, vx), G45, ds);
        ds = _mm512_fmadd_pd(_mm512_permutexvar_pd(idx_67, vx), G67, ds);
        __m256d delta_s = _mm256_add_pd(_mm512_castpd512_pd256(ds), _mm512_extractf64x4_pd(ds, 1));

        /* Broadcast current state lanes */
        __m256d s0 = _mm256_permute4x64_pd(s_vec, 0x00);
        __m256d s1 = _mm256_permute4x64_pd(s_vec, 0x55);
        __m256d s2 = _mm256_permute4x64_pd(s_vec, 0xAA);
        __m256d s3 = _mm256_permute4x64_pd(s_vec, 0xFF);

        /* Update state: s_{t+8} = delta_s + A^8 * s_t (tree-reduced critical path) */
        __m256d t0 = _mm256_fmadd_pd(s0, ak0, delta_s);
        __m256d t2 = _mm256_mul_pd(s2, ak2);
        t0 = _mm256_fmadd_pd(s1, ak1, t0);
        t2 = _mm256_fmadd_pd(s3, ak3, t2);
        s_vec = _mm256_add_pd(t0, t2);

        /* Add state contribution to outputs and accumulate squared power */
        y = _mm512_fmadd_pd(_mm512_broadcast_f64x4(s0), P0, y);
        y = _mm512_fmadd_pd(_mm512_broadcast_f64x4(s1), P1, y);
        y = _mm512_fmadd_pd(_mm512_broadcast_f64x4(s2), P2, y);
        y = _mm512_fmadd_pd(_mm512_broadcast_f64x4(s3), P3, y);
        acc_sq = _mm512_fmadd_pd(y, y, acc_sq);
    }

    double s_out[4];
    _mm256_storeu_pd(s_out, s_vec);
    f->z0_0 = s_out[0];
    f->z1_0 = s_out[1];
    f->z0_1 = s_out[2];
    f->z1_1 = s_out[3];

    double sum_sq = _mm512_reduce_add_pd(acc_sq);
    if (i < end) {
        sum_sq += process_chunk_scalar(f, audio, i, end);
    }
    return sum_sq;
#else
    return process_chunk_scalar(f, audio, start, end);
#endif
}

__declspec(dllexport) int32_t melos_lufs_kweight_kernel(
    const float* audio,
    int32_t n,
    const double* sos,
    int32_t block_samples,
    int32_t hop_samples,
    double* out_lufs,
    int32_t* out_gated_blocks
) {
    /* Runtime domain contract guards */
    if (n < 0 || n > 4000000) return -1;
    if (n > 0 && audio == NULL) return -1;
    if (sos == NULL) return -1;
    if (block_samples < 4 || block_samples > 200000) return -1;
    if (hop_samples < 1 || hop_samples > 200000) return -1;
    if (out_lufs == NULL || out_gated_blocks == NULL) return -1;

    /* Validate all 12 SOS coefficients */
    for (int k = 0; k < 12; ++k) {
        if (!isfinite(sos[k])) return -1;
    }
    if (sos[3] == 0.0 || sos[9] == 0.0) return -1;

    if (n == 0) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    KWeightFilter filter;
    init_kweight_filter(&filter, sos);

    /* Short-signal path: n < block_samples (zero heap allocations) */
    if (n < block_samples) {
        double total_sq = process_chunk(&filter, audio, 0, n);
        double mean_sq = total_sq / (double)n;
        if (mean_sq < 1e-20) {
            *out_lufs = -120.0;
            *out_gated_blocks = 0;
        } else {
            *out_lufs = -0.691 + 10.0 * log10(mean_sq);
            *out_gated_blocks = 1;
        }
        return 0;
    }

    /* Streaming dual-gated LUFS path: n >= block_samples */
    int32_t num_blocks = (n - block_samples) / hop_samples + 1;
    int32_t ring_cap = (block_samples + hop_samples - 1) / hop_samples + 1;

    double stack_start_cs[512];
    double stack_passed[1024];
    double* start_cs = stack_start_cs;
    double* passed_powers = stack_passed;

    if (ring_cap > 512) {
        start_cs = (double*)malloc((size_t)ring_cap * sizeof(double));
        if (start_cs == NULL) return -1;
    }
    if (num_blocks > 1024) {
        passed_powers = (double*)malloc((size_t)num_blocks * sizeof(double));
        if (passed_powers == NULL) {
            if (start_cs != stack_start_cs) free(start_cs);
            return -1;
        }
    }

    const double abs_gate = pow(10.0, (-70.0 + 0.691) / 10.0);
    const double inv_block = 1.0 / (double)block_samples;

    double running_sq = 0.0;
    double abs_sum = 0.0;
    int32_t abs_count = 0;

    int32_t pos = 0;
    int32_t s_idx = 0;
    int32_t e_idx = 0;
    int64_t next_s = 0;
    int64_t next_e = (int64_t)block_samples;

    while (e_idx < num_blocks) {
        int32_t next_stop;
        if (s_idx < num_blocks && next_s < next_e) {
            next_stop = (int32_t)next_s;
        } else {
            next_stop = (int32_t)next_e;
        }

        if (next_stop > pos) {
            running_sq += process_chunk(&filter, audio, pos, next_stop);
            pos = next_stop;
        }

        if ((int64_t)pos == next_e) {
            double p = (running_sq - start_cs[e_idx % ring_cap]) * inv_block;
            if (p >= abs_gate) {
                abs_sum += p;
                passed_powers[abs_count++] = p;
            }
            e_idx++;
            next_e += (int64_t)hop_samples;
        }

        if (s_idx < num_blocks && (int64_t)pos == next_s) {
            start_cs[s_idx % ring_cap] = running_sq;
            s_idx++;
            next_s += (int64_t)hop_samples;
        }
    }

    if (abs_count == 0) {
        if (start_cs != stack_start_cs) free(start_cs);
        if (passed_powers != stack_passed) free(passed_powers);
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    double rel_gate = (abs_sum / (double)abs_count) * 0.1;
    double rel_sum = 0.0;
    int32_t rel_count = 0;
    for (int32_t k = 0; k < abs_count; ++k) {
        double p = passed_powers[k];
        if (p > rel_gate) {
            rel_sum += p;
            rel_count++;
        }
    }

    if (start_cs != stack_start_cs) free(start_cs);
    if (passed_powers != stack_passed) free(passed_powers);

    if (rel_count == 0) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    double mean_rel = rel_sum / (double)rel_count;
    if (mean_rel < 1e-20) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    *out_lufs = -0.691 + 10.0 * log10(mean_rel);
    *out_gated_blocks = rel_count;
    return 0;
}