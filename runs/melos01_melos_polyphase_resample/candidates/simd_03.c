#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define X_BUF_CAP 2048
#define REV_STACK_CAP 4096

static inline int32_t gcd_i32(int32_t a, int32_t b) {
    while (b != 0) {
        int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline int check_all_finite_f32(const float* ptr, int32_t n) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    int32_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __m512i v0 = _mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(ptr + i)), exp_mask);
        __m512i v1 = _mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(ptr + i + 16)), exp_mask);
        __m512i v2 = _mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(ptr + i + 32)), exp_mask);
        __m512i v3 = _mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(ptr + i + 48)), exp_mask);
        __mmask16 bad = _mm512_cmpeq_epi32_mask(v0, exp_mask) |
                        _mm512_cmpeq_epi32_mask(v1, exp_mask) |
                        _mm512_cmpeq_epi32_mask(v2, exp_mask) |
                        _mm512_cmpeq_epi32_mask(v3, exp_mask);
        if (bad != 0) {
            return 0;
        }
    }
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(ptr + i)), exp_mask);
        if (_mm512_cmpeq_epi32_mask(v, exp_mask) != 0) {
            return 0;
        }
    }
    for (; i < n; ++i) {
        if (!isfinite(ptr[i])) {
            return 0;
        }
    }
    return 1;
}

static inline void convert_f32_to_f64_avx512(const float* src, double* dst, int32_t n) {
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_store_pd(dst + i, _mm512_cvtps_pd(_mm256_loadu_ps(src + i)));
        _mm512_store_pd(dst + i + 8, _mm512_cvtps_pd(_mm256_loadu_ps(src + i + 8)));
        _mm512_store_pd(dst + i + 16, _mm512_cvtps_pd(_mm256_loadu_ps(src + i + 16)));
        _mm512_store_pd(dst + i + 24, _mm512_cvtps_pd(_mm256_loadu_ps(src + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm512_store_pd(dst + i, _mm512_cvtps_pd(_mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) {
        dst[i] = (double)src[i];
    }
}

/* Reduce 8 __m512d accumulators into 8 floats: [sum(a0), sum(a1), ..., sum(a7)]. */
static inline __m256 reduce8_zmm_to_ps(
    __m512d a0, __m512d a1, __m512d a2, __m512d a3,
    __m512d a4, __m512d a5, __m512d a6, __m512d a7
) {
    __m512d s01 = _mm512_add_pd(_mm512_unpacklo_pd(a0, a1), _mm512_unpackhi_pd(a0, a1));
    __m512d s23 = _mm512_add_pd(_mm512_unpacklo_pd(a2, a3), _mm512_unpackhi_pd(a2, a3));
    __m512d s45 = _mm512_add_pd(_mm512_unpacklo_pd(a4, a5), _mm512_unpackhi_pd(a4, a5));
    __m512d s67 = _mm512_add_pd(_mm512_unpacklo_pd(a6, a7), _mm512_unpackhi_pd(a6, a7));

    __m512d s0123 = _mm512_add_pd(
        _mm512_shuffle_f64x2(s01, s23, 0x88),
        _mm512_shuffle_f64x2(s01, s23, 0xDD)
    );
    __m512d s4567 = _mm512_add_pd(
        _mm512_shuffle_f64x2(s45, s67, 0x88),
        _mm512_shuffle_f64x2(s45, s67, 0xDD)
    );

    __m512d sums = _mm512_add_pd(
        _mm512_shuffle_f64x2(s0123, s4567, 0x88),
        _mm512_shuffle_f64x2(s0123, s4567, 0xDD)
    );
    return _mm512_cvtpd_ps(sums);
}

static inline void store_strided_8f(float* dst, int32_t stride, __m256 vf) {
    if (stride == 1) {
        _mm256_storeu_ps(dst, vf);
        return;
    }
    __m128 lo = _mm256_castps256_ps128(vf);
    __m128 hi = _mm256_extractf128_ps(vf, 1);
    __m128 lo_hi = _mm_movehl_ps(lo, lo);
    __m128 hi_hi = _mm_movehl_ps(hi, hi);

    _mm_store_ss(dst, lo);
    _mm_store_ss(dst + stride, _mm_movehdup_ps(lo));
    _mm_store_ss(dst + 2 * stride, lo_hi);
    _mm_store_ss(dst + 3 * stride, _mm_movehdup_ps(lo_hi));
    _mm_store_ss(dst + 4 * stride, hi);
    _mm_store_ss(dst + 5 * stride, _mm_movehdup_ps(hi));
    _mm_store_ss(dst + 6 * stride, hi_hi);
    _mm_store_ss(dst + 7 * stride, _mm_movehdup_ps(hi_hi));
}

static void compute_boundary_range(
    const float* x,
    int32_t n_in,
    const float* branches,
    int32_t up,
    int32_t down,
    int32_t branch_len,
    int32_t half_len,
    int32_t k_start,
    int32_t k_end,
    double x_first,
    double x_last,
    double slope,
    float* y
) {
    for (int32_t k = k_start; k < k_end; ++k) {
        int64_t t = (int64_t)k * down + half_len;
        int32_t phase = (int32_t)(t % up);
        int64_t p_start = (t - phase) / up;
        const float* row = branches + (int64_t)phase * branch_len;
        double acc = 0.0;
        for (int32_t j = 0; j < branch_len; ++j) {
            int64_t p = p_start - j;
            double xv;
            if (p < 0) {
                xv = x_first + (double)p * slope;
            } else if (p >= n_in) {
                xv = x_last + (double)(p - (n_in - 1)) * slope;
            } else {
                xv = (double)x[p];
            }
            acc += (double)row[j] * xv;
        }
        y[k] = (float)acc;
    }
}

__declspec(dllexport) int32_t melos_polyphase_fir_kernel(
    const float* x,
    int32_t n_in,
    const float* branches,
    int32_t up,
    int32_t down,
    int32_t branch_len,
    int32_t half_len,
    int32_t n_out,
    float* y
) {
    /* Explicit domain guards */
    if (n_in < 1 || n_in > 2000000) return -1;
    if (up < 1 || up > 256) return -1;
    if (down < 1 || down > 256) return -1;
    if (branch_len < 1 || branch_len > 512) return -1;
    if (half_len < 0 || half_len > 65536) return -1;
    if (n_out < 0 || n_out > 2000000) return -1;
    if (x == NULL || branches == NULL) return -1;
    if (n_out > 0 && y == NULL) return -1;

    /* Finiteness validation on full inputs before any output work */
    if (!check_all_finite_f32(x, n_in)) return -1;
    if (!check_all_finite_f32(branches, up * branch_len)) return -1;

    if (n_out == 0) return 0;

    const double x_first = (double)x[0];
    const double x_last = (double)x[n_in - 1];
    const double slope = (n_in > 1) ? (x_last - x_first) / (double)(n_in - 1) : 0.0;

    const int32_t padded_len = (branch_len + 7) & ~7;
    const int32_t n_vecs = padded_len >> 3;
    const int32_t pad_extra = padded_len - branch_len;

    /* Interior range [k_int_start, k_int_end) where [p_end, p_end + padded_len - 1] is in [0, n_in - 1] */
    int64_t need = (int64_t)(branch_len - 1) * up - half_len;
    int32_t k_int_start = (need <= 0) ? 0 : (int32_t)((need + down - 1) / down);
    if (k_int_start > n_out) k_int_start = n_out;

    int64_t max_num = (int64_t)(n_in - pad_extra) * up - 1 - half_len;
    int32_t k_int_end = (max_num < 0) ? 0 : (int32_t)(max_num / down + 1);
    if (k_int_end > n_out) k_int_end = n_out;

    if (k_int_end <= k_int_start) {
        compute_boundary_range(
            x, n_in, branches, up, down, branch_len, half_len,
            0, n_out, x_first, x_last, slope, y
        );
        return 0;
    }

    /* Left boundary */
    if (k_int_start > 0) {
        compute_boundary_range(
            x, n_in, branches, up, down, branch_len, half_len,
            0, k_int_start, x_first, x_last, slope, y
        );
    }

    /* Build 64-byte-aligned reversed & zero-padded double branch table */
    __attribute__((aligned(64))) double rev_stack[REV_STACK_CAP];
    void* rev_heap_raw = NULL;
    double* rev_branches = rev_stack;
    const int32_t rev_elems = up * padded_len;
    if (rev_elems > REV_STACK_CAP) {
        rev_heap_raw = malloc((size_t)rev_elems * sizeof(double) + 64u);
        if (rev_heap_raw == NULL) {
            compute_boundary_range(
                x, n_in, branches, up, down, branch_len, half_len,
                k_int_start, n_out, x_first, x_last, slope, y
            );
            return 0;
        }
        rev_branches = (double*)(((uintptr_t)rev_heap_raw + 63u) & ~(uintptr_t)63u);
    }

    for (int32_t ph = 0; ph < up; ++ph) {
        const float* src_row = branches + (int64_t)ph * branch_len;
        double* dst_row = rev_branches + (int64_t)ph * padded_len;
        for (int32_t j = 0; j < branch_len; ++j) {
            dst_row[j] = (double)src_row[branch_len - 1 - j];
        }
        for (int32_t j = branch_len; j < padded_len; ++j) {
            dst_row[j] = 0.0;
        }
    }

    const int32_t g = gcd_i32(up, down);
    const int32_t step_k = up / g;
    const int32_t step_p = down / g;
    const int32_t step_k8 = step_k * 8;
    const int32_t step_p8 = step_p * 8;

    __attribute__((aligned(64))) double x_block[X_BUF_CAP];

    /* Process interior in L1-resident input blocks */
    int32_t k_blk = k_int_start;
    while (k_blk < k_int_end) {
        int64_t t_blk = (int64_t)k_blk * down + half_len;
        int64_t p_min = t_blk / up - (branch_len - 1);
        int64_t max_p_end = p_min + (X_BUF_CAP - padded_len);
        int64_t max_t = (max_p_end + branch_len) * up - 1;
        int64_t k_blk_end_64 = (max_t - half_len) / down + 1;
        int32_t k_blk_end = (k_blk_end_64 > k_int_end) ? k_int_end : (int32_t)k_blk_end_64;
        if (k_blk_end <= k_blk) k_blk_end = k_blk + 1;

        int64_t t_last = (int64_t)(k_blk_end - 1) * down + half_len;
        int64_t p_last_end = t_last / up - (branch_len - 1);
        int32_t x_len = (int32_t)((p_last_end + padded_len) - p_min);

        convert_f32_to_f64_avx512(x + p_min, x_block, x_len);

        int32_t r_limit = k_blk_end - k_blk;
        if (r_limit > step_k) r_limit = step_k;

        for (int32_t r = 0; r < r_limit; ++r) {
            int32_t k = k_blk + r;
            int64_t t0 = (int64_t)k * down + half_len;
            int32_t phase = (int32_t)(t0 % up);
            int32_t rel_p = (int32_t)((t0 - phase) / up - (branch_len - 1) - p_min);
            const double* rev_row = rev_branches + (int64_t)phase * padded_len;
            const double* xp = x_block + rel_p;

            if (n_vecs == 1) {
                __m512d b0 = _mm512_load_pd(rev_row);
                for (; k + 7 * step_k < k_blk_end; k += step_k8, xp += step_p8) {
                    __m512d a0 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp));
                    __m512d a1 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp + step_p));
                    __m512d a2 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp + 2 * step_p));
                    __m512d a3 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp + 3 * step_p));
                    __m512d a4 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp + 4 * step_p));
                    __m512d a5 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp + 5 * step_p));
                    __m512d a6 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp + 6 * step_p));
                    __m512d a7 = _mm512_mul_pd(b0, _mm512_loadu_pd(xp + 7 * step_p));
                    store_strided_8f(y + k, step_k, reduce8_zmm_to_ps(a0, a1, a2, a3, a4, a5, a6, a7));
                }
                for (; k < k_blk_end; k += step_k, xp += step_p) {
                    y[k] = (float)_mm512_reduce_add_pd(_mm512_mul_pd(b0, _mm512_loadu_pd(xp)));
                }
            } else if (n_vecs == 2) {
                __m512d b0 = _mm512_load_pd(rev_row);
                __m512d b1 = _mm512_load_pd(rev_row + 8);
                for (; k + 7 * step_k < k_blk_end; k += step_k8, xp += step_p8) {
                    const double* p0 = xp;
                    const double* p1 = xp + step_p;
                    const double* p2 = xp + 2 * step_p;
                    const double* p3 = xp + 3 * step_p;
                    const double* p4 = xp + 4 * step_p;
                    const double* p5 = xp + 5 * step_p;
                    const double* p6 = xp + 6 * step_p;
                    const double* p7 = xp + 7 * step_p;

                    __m512d a0 = _mm512_mul_pd(b0, _mm512_loadu_pd(p0));
                    __m512d a1 = _mm512_mul_pd(b0, _mm512_loadu_pd(p1));
                    __m512d a2 = _mm512_mul_pd(b0, _mm512_loadu_pd(p2));
                    __m512d a3 = _mm512_mul_pd(b0, _mm512_loadu_pd(p3));
                    __m512d a4 = _mm512_mul_pd(b0, _mm512_loadu_pd(p4));
                    __m512d a5 = _mm512_mul_pd(b0, _mm512_loadu_pd(p5));
                    __m512d a6 = _mm512_mul_pd(b0, _mm512_loadu_pd(p6));
                    __m512d a7 = _mm512_mul_pd(b0, _mm512_loadu_pd(p7));

                    a0 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p0 + 8), a0);
                    a1 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p1 + 8), a1);
                    a2 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p2 + 8), a2);
                    a3 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p3 + 8), a3);
                    a4 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p4 + 8), a4);
                    a5 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p5 + 8), a5);
                    a6 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p6 + 8), a6);
                    a7 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p7 + 8), a7);

                    store_strided_8f(y + k, step_k, reduce8_zmm_to_ps(a0, a1, a2, a3, a4, a5, a6, a7));
                }
                for (; k < k_blk_end; k += step_k, xp += step_p) {
                    __m512d acc = _mm512_mul_pd(b0, _mm512_loadu_pd(xp));
                    acc = _mm512_fmadd_pd(b1, _mm512_loadu_pd(xp + 8), acc);
                    y[k] = (float)_mm512_reduce_add_pd(acc);
                }
            } else if (n_vecs == 3) {
                __m512d b0 = _mm512_load_pd(rev_row);
                __m512d b1 = _mm512_load_pd(rev_row + 8);
                __m512d b2 = _mm512_load_pd(rev_row + 16);
                for (; k + 7 * step_k < k_blk_end; k += step_k8, xp += step_p8) {
                    const double* p0 = xp;
                    const double* p1 = xp + step_p;
                    const double* p2 = xp + 2 * step_p;
                    const double* p3 = xp + 3 * step_p;
                    const double* p4 = xp + 4 * step_p;
                    const double* p5 = xp + 5 * step_p;
                    const double* p6 = xp + 6 * step_p;
                    const double* p7 = xp + 7 * step_p;

                    __m512d a0 = _mm512_mul_pd(b0, _mm512_loadu_pd(p0));
                    __m512d a1 = _mm512_mul_pd(b0, _mm512_loadu_pd(p1));
                    __m512d a2 = _mm512_mul_pd(b0, _mm512_loadu_pd(p2));
                    __m512d a3 = _mm512_mul_pd(b0, _mm512_loadu_pd(p3));
                    __m512d a4 = _mm512_mul_pd(b0, _mm512_loadu_pd(p4));
                    __m512d a5 = _mm512_mul_pd(b0, _mm512_loadu_pd(p5));
                    __m512d a6 = _mm512_mul_pd(b0, _mm512_loadu_pd(p6));
                    __m512d a7 = _mm512_mul_pd(b0, _mm512_loadu_pd(p7));

                    a0 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p0 + 8), a0);
                    a1 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p1 + 8), a1);
                    a2 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p2 + 8), a2);
                    a3 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p3 + 8), a3);
                    a4 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p4 + 8), a4);
                    a5 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p5 + 8), a5);
                    a6 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p6 + 8), a6);
                    a7 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p7 + 8), a7);

                    a0 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p0 + 16), a0);
                    a1 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p1 + 16), a1);
                    a2 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p2 + 16), a2);
                    a3 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p3 + 16), a3);
                    a4 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p4 + 16), a4);
                    a5 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p5 + 16), a5);
                    a6 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p6 + 16), a6);
                    a7 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p7 + 16), a7);

                    store_strided_8f(y + k, step_k, reduce8_zmm_to_ps(a0, a1, a2, a3, a4, a5, a6, a7));
                }
                for (; k < k_blk_end; k += step_k, xp += step_p) {
                    __m512d acc = _mm512_mul_pd(b0, _mm512_loadu_pd(xp));
                    acc = _mm512_fmadd_pd(b1, _mm512_loadu_pd(xp + 8), acc);
                    acc = _mm512_fmadd_pd(b2, _mm512_loadu_pd(xp + 16), acc);
                    y[k] = (float)_mm512_reduce_add_pd(acc);
                }
            } else if (n_vecs == 4) {
                __m512d b0 = _mm512_load_pd(rev_row);
                __m512d b1 = _mm512_load_pd(rev_row + 8);
                __m512d b2 = _mm512_load_pd(rev_row + 16);
                __m512d b3 = _mm512_load_pd(rev_row + 24);
                for (; k + 7 * step_k < k_blk_end; k += step_k8, xp += step_p8) {
                    const double* p0 = xp;
                    const double* p1 = xp + step_p;
                    const double* p2 = xp + 2 * step_p;
                    const double* p3 = xp + 3 * step_p;
                    const double* p4 = xp + 4 * step_p;
                    const double* p5 = xp + 5 * step_p;
                    const double* p6 = xp + 6 * step_p;
                    const double* p7 = xp + 7 * step_p;

                    __m512d a0 = _mm512_mul_pd(b0, _mm512_loadu_pd(p0));
                    __m512d a1 = _mm512_mul_pd(b0, _mm512_loadu_pd(p1));
                    __m512d a2 = _mm512_mul_pd(b0, _mm512_loadu_pd(p2));
                    __m512d a3 = _mm512_mul_pd(b0, _mm512_loadu_pd(p3));
                    __m512d a4 = _mm512_mul_pd(b0, _mm512_loadu_pd(p4));
                    __m512d a5 = _mm512_mul_pd(b0, _mm512_loadu_pd(p5));
                    __m512d a6 = _mm512_mul_pd(b0, _mm512_loadu_pd(p6));
                    __m512d a7 = _mm512_mul_pd(b0, _mm512_loadu_pd(p7));

                    a0 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p0 + 8), a0);
                    a1 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p1 + 8), a1);
                    a2 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p2 + 8), a2);
                    a3 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p3 + 8), a3);
                    a4 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p4 + 8), a4);
                    a5 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p5 + 8), a5);
                    a6 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p6 + 8), a6);
                    a7 = _mm512_fmadd_pd(b1, _mm512_loadu_pd(p7 + 8), a7);

                    a0 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p0 + 16), a0);
                    a1 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p1 + 16), a1);
                    a2 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p2 + 16), a2);
                    a3 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p3 + 16), a3);
                    a4 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p4 + 16), a4);
                    a5 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p5 + 16), a5);
                    a6 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p6 + 16), a6);
                    a7 = _mm512_fmadd_pd(b2, _mm512_loadu_pd(p7 + 16), a7);

                    a0 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p0 + 24), a0);
                    a1 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p1 + 24), a1);
                    a2 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p2 + 24), a2);
                    a3 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p3 + 24), a3);
                    a4 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p4 + 24), a4);
                    a5 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p5 + 24), a5);
                    a6 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p6 + 24), a6);
                    a7 = _mm512_fmadd_pd(b3, _mm512_loadu_pd(p7 + 24), a7);

                    store_strided_8f(y + k, step_k, reduce8_zmm_to_ps(a0, a1, a2, a3, a4, a5, a6, a7));
                }
                for (; k < k_blk_end; k += step_k, xp += step_p) {
                    __m512d acc = _mm512_mul_pd(b0, _mm512_loadu_pd(xp));
                    acc = _mm512_fmadd_pd(b1, _mm512_loadu_pd(xp + 8), acc);
                    acc = _mm512_fmadd_pd(b2, _mm512_loadu_pd(xp + 16), acc);
                    acc = _mm512_fmadd_pd(b3, _mm512_loadu_pd(xp + 24), acc);
                    y[k] = (float)_mm512_reduce_add_pd(acc);
                }
            } else {
                for (; k + 7 * step_k < k_blk_end; k += step_k8, xp += step_p8) {
                    const double* p0 = xp;
                    const double* p1 = xp + step_p;
                    const double* p2 = xp + 2 * step_p;
                    const double* p3 = xp + 3 * step_p;
                    const double* p4 = xp + 4 * step_p;
                    const double* p5 = xp + 5 * step_p;
                    const double* p6 = xp + 6 * step_p;
                    const double* p7 = xp + 7 * step_p;

                    __m512d b0 = _mm512_load_pd(rev_row);
                    __m512d a0 = _mm512_mul_pd(b0, _mm512_loadu_pd(p0));
                    __m512d a1 = _mm512_mul_pd(b0, _mm512_loadu_pd(p1));
                    __m512d a2 = _mm512_mul_pd(b0, _mm512_loadu_pd(p2));
                    __m512d a3 = _mm512_mul_pd(b0, _mm512_loadu_pd(p3));
                    __m512d a4 = _mm512_mul_pd(b0, _mm512_loadu_pd(p4));
                    __m512d a5 = _mm512_mul_pd(b0, _mm512_loadu_pd(p5));
                    __m512d a6 = _mm512_mul_pd(b0, _mm512_loadu_pd(p6));
                    __m512d a7 = _mm512_mul_pd(b0, _mm512_loadu_pd(p7));

                    for (int32_t j = 8; j < padded_len; j += 8) {
                        __m512d bj = _mm512_load_pd(rev_row + j);
                        a0 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p0 + j), a0);
                        a1 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p1 + j), a1);
                        a2 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p2 + j), a2);
                        a3 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p3 + j), a3);
                        a4 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p4 + j), a4);
                        a5 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p5 + j), a5);
                        a6 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p6 + j), a6);
                        a7 = _mm512_fmadd_pd(bj, _mm512_loadu_pd(p7 + j), a7);
                    }
                    store_strided_8f(y + k, step_k, reduce8_zmm_to_ps(a0, a1, a2, a3, a4, a5, a6, a7));
                }
                for (; k < k_blk_end; k += step_k, xp += step_p) {
                    __m512d acc0 = _mm512_setzero_pd();
                    __m512d acc1 = _mm512_setzero_pd();
                    int32_t j = 0;
                    for (; j + 16 <= padded_len; j += 16) {
                        acc0 = _mm512_fmadd_pd(_mm512_load_pd(rev_row + j), _mm512_loadu_pd(xp + j), acc0);
                        acc1 = _mm512_fmadd_pd(_mm512_load_pd(rev_row + j + 8), _mm512_loadu_pd(xp + j + 8), acc1);
                    }
                    if (j < padded_len) {
                        acc0 = _mm512_fmadd_pd(_mm512_load_pd(rev_row + j), _mm512_loadu_pd(xp + j), acc0);
                    }
                    y[k] = (float)_mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
                }
            }
        }

        k_blk = k_blk_end;
    }

    if (rev_heap_raw != NULL) {
        free(rev_heap_raw);
    }

    /* Right boundary */
    if (k_int_end < n_out) {
        compute_boundary_range(
            x, n_in, branches, up, down, branch_len, half_len,
            k_int_end, n_out, x_first, x_last, slope, y
        );
    }

    return 0;
}