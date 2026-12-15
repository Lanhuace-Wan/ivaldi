#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    double c0;
    double c1;
    double c2;
    double c3;
} AkimaSeg;

static inline __m256 fast_f0_avx512(__m512d v_midi) {
    const __m512d v_69 = _mm512_set1_pd(69.0);
    const __m512d v_inv12 = _mm512_set1_pd(1.0 / 12.0);
    const __m512d v_ln2 = _mm512_set1_pd(0.693147180559945309417232121458176568);

    const __m512d c0 = _mm512_set1_pd(440.0);
    const __m512d c1 = _mm512_set1_pd(440.0);
    const __m512d c2 = _mm512_set1_pd(220.0);
    const __m512d c3 = _mm512_set1_pd(440.0 / 6.0);
    const __m512d c4 = _mm512_set1_pd(440.0 / 24.0);
    const __m512d c5 = _mm512_set1_pd(440.0 / 120.0);
    const __m512d c6 = _mm512_set1_pd(440.0 / 720.0);
    const __m512d c7 = _mm512_set1_pd(440.0 / 5040.0);
    const __m512d c8 = _mm512_set1_pd(440.0 / 40320.0);

    __m512d z = _mm512_mul_pd(_mm512_sub_pd(v_midi, v_69), v_inv12);
    __m512d k = _mm512_roundscale_pd(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d f = _mm512_sub_pd(z, k);
    __m512d u = _mm512_mul_pd(f, v_ln2);
    __m512d u2 = _mm512_mul_pd(u, u);
    __m512d u4 = _mm512_mul_pd(u2, u2);

    __m512d p01 = _mm512_fmadd_pd(u, c1, c0);
    __m512d p23 = _mm512_fmadd_pd(u, c3, c2);
    __m512d p45 = _mm512_fmadd_pd(u, c5, c4);
    __m512d p67 = _mm512_fmadd_pd(u, c7, c6);

    __m512d p03 = _mm512_fmadd_pd(u2, p23, p01);
    __m512d p678 = _mm512_fmadd_pd(u2, c8, p67);
    __m512d p48 = _mm512_fmadd_pd(u2, p678, p45);
    __m512d poly = _mm512_fmadd_pd(u4, p48, p03);

    __m512d f0_d = _mm512_scalef_pd(poly, k);
    return _mm512_cvtpd_ps(f0_d);
}

static inline float scalar_f0(double midi) {
    return (float)(440.0 * exp2((midi - 69.0) * (1.0 / 12.0)));
}

static inline int32_t find_seg(const double* x, int32_t lo, int32_t hi, double tc) {
    while (lo + 1 < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (x[mid] <= tc) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static inline int validate_xy_only(const double* x, const double* y, int32_t n_knots) {
    __mmask8 bad = 0;
    int32_t i = 0;
    for (; i + 8 < n_knots; i += 8) {
        __m512d vx0 = _mm512_loadu_pd(x + i);
        __m512d vx1 = _mm512_loadu_pd(x + i + 1);
        __m512d vy0 = _mm512_loadu_pd(y + i);
        bad |= _mm512_fpclass_pd_mask(vx0, 0x99);
        bad |= _mm512_fpclass_pd_mask(vy0, 0x99);
        bad |= _mm512_cmp_pd_mask(vx1, vx0, _CMP_NGT_UQ);
    }
    if (bad) {
        return 0;
    }
    for (; i < n_knots - 1; ++i) {
        double xi = x[i];
        double yi = y[i];
        if (!isfinite(xi) || !isfinite(yi) || !(x[i + 1] > xi)) {
            return 0;
        }
    }
    if (!isfinite(x[n_knots - 1]) || !isfinite(y[n_knots - 1])) {
        return 0;
    }
    return 1;
}

__declspec(dllexport) int32_t melos_akima_pitch_kernel(
    const double* x,
    const double* y,
    int32_t n_knots,
    const double* xq,
    int32_t n_query,
    double* out_midi,
    float* out_f0_hz
) {
    if (n_knots < 2 || n_knots > 262144) {
        return -1;
    }
    if (n_query < 0 || n_query > 2000000) {
        return -1;
    }
    if (x == NULL || y == NULL) {
        return -1;
    }
    if (n_query > 0 && (xq == NULL || out_midi == NULL || out_f0_hz == NULL)) {
        return -1;
    }

    if (n_query == 0) {
        return validate_xy_only(x, y, n_knots) ? 0 : -1;
    }

    /* Fast dedicated path for 2-knot linear spline */
    if (n_knots == 2) {
        double x0 = x[0], x1 = x[1];
        double y0 = y[0], y1 = y[1];
        if (!isfinite(x0) || !isfinite(x1) || !isfinite(y0) || !isfinite(y1) || !(x1 > x0)) {
            return -1;
        }
        __mmask8 bad_q = 0;
        int32_t q = 0;
        for (; q + 8 <= n_query; q += 8) {
            __m512d vq = _mm512_loadu_pd(xq + q);
            bad_q |= _mm512_fpclass_pd_mask(vq, 0x99);
        }
        if (bad_q) {
            return -1;
        }
        for (; q < n_query; ++q) {
            if (!isfinite(xq[q])) {
                return -1;
            }
        }

        double slope = (y1 - y0) / (x1 - x0);
        __m512d v_xlo = _mm512_set1_pd(x0);
        __m512d v_xhi = _mm512_set1_pd(x1);
        __m512d v_y0 = _mm512_set1_pd(y0);
        __m512d v_slope = _mm512_set1_pd(slope);

        q = 0;
        for (; q + 8 <= n_query; q += 8) {
            __m512d v_xq = _mm512_loadu_pd(xq + q);
            __m512d v_tc = _mm512_min_pd(_mm512_max_pd(v_xq, v_xlo), v_xhi);
            __m512d v_u = _mm512_sub_pd(v_tc, v_xlo);
            __m512d v_midi = _mm512_fmadd_pd(v_slope, v_u, v_y0);
            _mm512_storeu_pd(out_midi + q, v_midi);
            _mm256_storeu_ps(out_f0_hz + q, fast_f0_avx512(v_midi));
        }
        for (; q < n_query; ++q) {
            double tc = xq[q];
            if (tc < x0) tc = x0;
            else if (tc > x1) tc = x1;
            double midi = y0 + slope * (tc - x0);
            out_midi[q] = midi;
            out_f0_hz[q] = scalar_f0(midi);
        }
        return 0;
    }

    /* Validate xq finiteness and detect monotonic non-decreasing queries in one AVX-512 pass */
    __mmask8 bad_q = 0;
    __mmask8 non_mono = 0;
    int32_t q_chk = 0;
    for (; q_chk + 8 < n_query; q_chk += 8) {
        __m512d vq0 = _mm512_loadu_pd(xq + q_chk);
        __m512d vq1 = _mm512_loadu_pd(xq + q_chk + 1);
        bad_q |= _mm512_fpclass_pd_mask(vq0, 0x99);
        non_mono |= _mm512_cmp_pd_mask(vq1, vq0, _CMP_LT_OQ);
    }
    if (bad_q) {
        return -1;
    }
    for (; q_chk < n_query - 1; ++q_chk) {
        double a = xq[q_chk];
        double b = xq[q_chk + 1];
        if (!isfinite(a)) {
            return -1;
        }
        if (b < a) {
            non_mono |= 1;
        }
    }
    if (!isfinite(xq[n_query - 1])) {
        return -1;
    }
    int is_monotone = (non_mono == 0);

    /* Stack workspace for n_knots <= 1024; single heap allocation otherwise */
    __attribute__((aligned(64))) double stack_buf[6160];
    double* heap_buf = NULL;
    double* work_buf = stack_buf;

    size_t m_len = (size_t)n_knots + 4;
    size_t dm_len = (size_t)n_knots + 4;
    size_t seg_doubles = (size_t)(n_knots - 1) * 4;
    size_t total_doubles = m_len + dm_len + seg_doubles;

    if (n_knots > 1024) {
        heap_buf = (double*)malloc(total_doubles * sizeof(double));
        if (heap_buf == NULL) {
            return -1;
        }
        work_buf = heap_buf;
    }

    double* m = work_buf;
    double* dm = work_buf + m_len;
    AkimaSeg* segs = (AkimaSeg*)(work_buf + m_len + dm_len);

    /* Pass 1: Validate x/y finiteness & strict monotonicity, fused with secant slopes m[2..n_knots] */
    __mmask8 bad_xy = 0;
    int32_t i = 0;
    for (; i + 8 < n_knots; i += 8) {
        __m512d vx0 = _mm512_loadu_pd(x + i);
        __m512d vx1 = _mm512_loadu_pd(x + i + 1);
        __m512d vy0 = _mm512_loadu_pd(y + i);
        __m512d vy1 = _mm512_loadu_pd(y + i + 1);
        bad_xy |= _mm512_fpclass_pd_mask(vx0, 0x99);
        bad_xy |= _mm512_fpclass_pd_mask(vy0, 0x99);
        bad_xy |= _mm512_cmp_pd_mask(vx1, vx0, _CMP_NGT_UQ);
        __m512d v_dx = _mm512_sub_pd(vx1, vx0);
        __m512d v_dy = _mm512_sub_pd(vy1, vy0);
        _mm512_storeu_pd(m + i + 2, _mm512_div_pd(v_dy, v_dx));
    }
    if (bad_xy) {
        free(heap_buf);
        return -1;
    }
    for (; i < n_knots - 1; ++i) {
        double xi = x[i];
        double xi1 = x[i + 1];
        double yi = y[i];
        double yi1 = y[i + 1];
        if (!isfinite(xi) || !isfinite(yi) || !(xi1 > xi)) {
            free(heap_buf);
            return -1;
        }
        m[i + 2] = (yi1 - yi) / (xi1 - xi);
    }
    if (!isfinite(x[n_knots - 1]) || !isfinite(y[n_knots - 1])) {
        free(heap_buf);
        return -1;
    }

    /* Extrapolate boundary secant slopes */
    m[1] = 2.0 * m[2] - m[3];
    m[0] = 2.0 * m[1] - m[2];
    m[n_knots + 1] = 2.0 * m[n_knots] - m[n_knots - 1];
    m[n_knots + 2] = 2.0 * m[n_knots + 1] - m[n_knots];

    /* Pass 2: Compute dm[j] = |m[j+1] - m[j]| for j = 0..n_knots+1 */
    int32_t dm_count = n_knots + 2;
    int32_t j = 0;
    for (; j + 8 <= dm_count; j += 8) {
        __m512d vm0 = _mm512_loadu_pd(m + j);
        __m512d vm1 = _mm512_loadu_pd(m + j + 1);
        _mm512_storeu_pd(dm + j, _mm512_abs_pd(_mm512_sub_pd(vm1, vm0)));
    }
    for (; j < dm_count; ++j) {
        dm[j] = fabs(m[j + 1] - m[j]);
    }

    /* Pass 3: Compute mmax = max_i (dm[i+2] + dm[i]) */
    __m512d v_mmax = _mm512_setzero_pd();
    i = 0;
    for (; i + 8 <= n_knots; i += 8) {
        __m512d v_d0 = _mm512_loadu_pd(dm + i);
        __m512d v_d2 = _mm512_loadu_pd(dm + i + 2);
        v_mmax = _mm512_max_pd(v_mmax, _mm512_add_pd(v_d2, v_d0));
    }
    double mmax = _mm512_reduce_max_pd(v_mmax);
    for (; i < n_knots; ++i) {
        double s = dm[i + 2] + dm[i];
        if (s > mmax) {
            mmax = s;
        }
    }
    double cutoff = 1.0e-9 * mmax;

    /* Pass 4: Compute Akima local slopes t[i] in-place into dm[0..n_knots-1] */
    __m512d v_cutoff = _mm512_set1_pd(cutoff);
    __m512d v_half = _mm512_set1_pd(0.5);
    __m512d v_one = _mm512_set1_pd(1.0);
    i = 0;
    for (; i + 8 <= n_knots; i += 8) {
        __m512d v_d0 = _mm512_loadu_pd(dm + i);
        __m512d v_d2 = _mm512_loadu_pd(dm + i + 2);
        __m512d v_m0 = _mm512_loadu_pd(m + i);
        __m512d v_m1 = _mm512_loadu_pd(m + i + 1);
        __m512d v_m2 = _mm512_loadu_pd(m + i + 2);
        __m512d v_m3 = _mm512_loadu_pd(m + i + 3);

        __m512d v_f12 = _mm512_add_pd(v_d2, v_d0);
        __mmask8 gt = _mm512_cmp_pd_mask(v_f12, v_cutoff, _CMP_GT_OQ);
        __m512d v_t_def = _mm512_mul_pd(v_half, _mm512_add_pd(v_m3, v_m0));
        __m512d v_safe_f12 = _mm512_mask_blend_pd(gt, v_one, v_f12);
        __m512d v_w = _mm512_div_pd(v_d0, v_safe_f12);
        __m512d v_t_w = _mm512_fmadd_pd(v_w, _mm512_sub_pd(v_m2, v_m1), v_m1);
        __m512d v_t = _mm512_mask_blend_pd(gt, v_t_def, v_t_w);
        _mm512_storeu_pd(dm + i, v_t);
    }
    for (; i < n_knots; ++i) {
        double d0 = dm[i];
        double f12 = dm[i + 2] + d0;
        if (f12 > cutoff) {
            dm[i] = m[i + 1] + (d0 / f12) * (m[i + 2] - m[i + 1]);
        } else {
            dm[i] = 0.5 * (m[i + 3] + m[i]);
        }
    }

    /* Pass 5: Build AoS cubic segment coefficients reusing precomputed slope m[i+2] */
    int32_t n_segs = n_knots - 1;
    for (i = 0; i < n_segs; ++i) {
        double inv_dx = 1.0 / (x[i + 1] - x[i]);
        double slope = m[i + 2];
        double ti = dm[i];
        double ti1 = dm[i + 1];
        double tt = (ti + ti1 - 2.0 * slope) * inv_dx;
        segs[i].c0 = tt * inv_dx;
        segs[i].c1 = (slope - ti) * inv_dx - tt;
        segs[i].c2 = ti;
        segs[i].c3 = y[i];
    }

    double x_lo = x[0];
    double x_hi = x[n_knots - 1];

    if (is_monotone) {
        /* 1. Prefix boundary: xq[q] <= x_lo */
        int32_t q = 0;
        if (xq[0] <= x_lo) {
            double midi_lo = segs[0].c3;
            float f0_lo = scalar_f0(midi_lo);
            __m512d v_midi_lo = _mm512_set1_pd(midi_lo);
            __m256 v_f0_lo = _mm256_set1_ps(f0_lo);
            while (q + 8 <= n_query && xq[q + 7] <= x_lo) {
                _mm512_storeu_pd(out_midi + q, v_midi_lo);
                _mm256_storeu_ps(out_f0_hz + q, v_f0_lo);
                q += 8;
            }
            while (q < n_query && xq[q] <= x_lo) {
                out_midi[q] = midi_lo;
                out_f0_hz[q] = f0_lo;
                ++q;
            }
        }

        /* 2. Suffix boundary: xq[q_end .. n_query-1] >= x_hi */
        int32_t q_end = n_query;
        if (q < q_end && xq[q_end - 1] >= x_hi) {
            int32_t last_seg = n_knots - 2;
            double u_hi = x_hi - x[last_seg];
            double midi_hi = ((segs[last_seg].c0 * u_hi + segs[last_seg].c1) * u_hi + segs[last_seg].c2) * u_hi + segs[last_seg].c3;
            float f0_hi = scalar_f0(midi_hi);
            __m512d v_midi_hi = _mm512_set1_pd(midi_hi);
            __m256 v_f0_hi = _mm256_set1_ps(f0_hi);

            while (q_end - 8 >= q && xq[q_end - 8] >= x_hi) {
                q_end -= 8;
                _mm512_storeu_pd(out_midi + q_end, v_midi_hi);
                _mm256_storeu_ps(out_f0_hz + q_end, v_f0_hi);
            }
            while (q_end > q && xq[q_end - 1] >= x_hi) {
                --q_end;
                out_midi[q_end] = midi_hi;
                out_f0_hz[q_end] = f0_hi;
            }
        }

        /* 3. Fast interior: x_lo < xq[q..q_end-1] < x_hi, monotonically non-decreasing */
        if (q < q_end) {
            double first_tc = xq[q];
            int32_t seg = (first_tc < x[1]) ? 0 : find_seg(x, 1, n_knots - 1, first_tc);

            double x_seg = x[seg];
            double x_next = x[seg + 1];
            __m512d v_xseg = _mm512_set1_pd(x_seg);
            __m512d v_c0 = _mm512_set1_pd(segs[seg].c0);
            __m512d v_c1 = _mm512_set1_pd(segs[seg].c1);
            __m512d v_c2 = _mm512_set1_pd(segs[seg].c2);
            __m512d v_c3 = _mm512_set1_pd(segs[seg].c3);

            while (q + 8 <= q_end) {
                double q_last = xq[q + 7];
                if (q_last < x_next) {
                    /* All 8 queries reside in the current segment */
                    __m512d v_xq = _mm512_loadu_pd(xq + q);
                    __m512d v_u = _mm512_sub_pd(v_xq, v_xseg);
                    __m512d v_midi = _mm512_fmadd_pd(v_c0, v_u, v_c1);
                    v_midi = _mm512_fmadd_pd(v_midi, v_u, v_c2);
                    v_midi = _mm512_fmadd_pd(v_midi, v_u, v_c3);
                    _mm512_storeu_pd(out_midi + q, v_midi);
                    _mm256_storeu_ps(out_f0_hz + q, fast_f0_avx512(v_midi));
                    q += 8;
                } else if (seg + 2 < n_knots && q_last < x[seg + 2]) {
                    /* The 8 queries straddle seg and seg + 1: branchless masked blend */
                    int32_t seg1 = seg + 1;
                    __m512d v_xq = _mm512_loadu_pd(xq + q);
                    __m512d v_xseg1 = _mm512_set1_pd(x_next);
                    __mmask8 k = _mm512_cmp_pd_mask(v_xq, v_xseg1, _CMP_GE_OQ);

                    __m512d v_c0_1 = _mm512_set1_pd(segs[seg1].c0);
                    __m512d v_c1_1 = _mm512_set1_pd(segs[seg1].c1);
                    __m512d v_c2_1 = _mm512_set1_pd(segs[seg1].c2);
                    __m512d v_c3_1 = _mm512_set1_pd(segs[seg1].c3);

                    __m512d b_xseg = _mm512_mask_blend_pd(k, v_xseg, v_xseg1);
                    __m512d b_c0 = _mm512_mask_blend_pd(k, v_c0, v_c0_1);
                    __m512d b_c1 = _mm512_mask_blend_pd(k, v_c1, v_c1_1);
                    __m512d b_c2 = _mm512_mask_blend_pd(k, v_c2, v_c2_1);
                    __m512d b_c3 = _mm512_mask_blend_pd(k, v_c3, v_c3_1);

                    __m512d v_u = _mm512_sub_pd(v_xq, b_xseg);
                    __m512d v_midi = _mm512_fmadd_pd(b_c0, v_u, b_c1);
                    v_midi = _mm512_fmadd_pd(v_midi, v_u, b_c2);
                    v_midi = _mm512_fmadd_pd(v_midi, v_u, b_c3);
                    _mm512_storeu_pd(out_midi + q, v_midi);
                    _mm256_storeu_ps(out_f0_hz + q, fast_f0_avx512(v_midi));

                    seg = seg1;
                    x_seg = x_next;
                    x_next = x[seg + 1];
                    v_xseg = v_xseg1;
                    v_c0 = v_c0_1;
                    v_c1 = v_c1_1;
                    v_c2 = v_c2_1;
                    v_c3 = v_c3_1;
                    q += 8;
                } else {
                    /* Queries span >= 2 segments: O(1)-amortized cursor advance + AVX-512 F0 */
                    for (int32_t lane = 0; lane < 8; ++lane) {
                        double tc = xq[q + lane];
                        if (tc >= x_next) {
                            int32_t lim = seg + 4;
                            if (lim > n_knots - 2) lim = n_knots - 2;
                            while (seg < lim && tc >= x[seg + 1]) {
                                ++seg;
                            }
                            if (seg < n_knots - 2 && tc >= x[seg + 1]) {
                                seg = find_seg(x, seg + 1, n_knots - 1, tc);
                            }
                            x_seg = x[seg];
                            x_next = x[seg + 1];
                        }
                        double u = tc - x_seg;
                        const AkimaSeg* s = &segs[seg];
                        out_midi[q + lane] = ((s->c0 * u + s->c1) * u + s->c2) * u + s->c3;
                    }
                    __m512d v_midi = _mm512_loadu_pd(out_midi + q);
                    _mm256_storeu_ps(out_f0_hz + q, fast_f0_avx512(v_midi));

                    v_xseg = _mm512_set1_pd(x_seg);
                    v_c0 = _mm512_set1_pd(segs[seg].c0);
                    v_c1 = _mm512_set1_pd(segs[seg].c1);
                    v_c2 = _mm512_set1_pd(segs[seg].c2);
                    v_c3 = _mm512_set1_pd(segs[seg].c3);
                    q += 8;
                }
            }

            /* Interior scalar tail (< 8 queries) */
            while (q < q_end) {
                double tc = xq[q];
                if (tc >= x_next) {
                    int32_t lim = seg + 4;
                    if (lim > n_knots - 2) lim = n_knots - 2;
                    while (seg < lim && tc >= x[seg + 1]) {
                        ++seg;
                    }
                    if (seg < n_knots - 2 && tc >= x[seg + 1]) {
                        seg = find_seg(x, seg + 1, n_knots - 1, tc);
                    }
                    x_seg = x[seg];
                    x_next = x[seg + 1];
                }
                double u = tc - x_seg;
                const AkimaSeg* s = &segs[seg];
                double midi = ((s->c0 * u + s->c1) * u + s->c2) * u + s->c3;
                out_midi[q] = midi;
                out_f0_hz[q] = scalar_f0(midi);
                ++q;
            }
        }
    } else {
        /* General (unsorted) query path: hint cursor + binary search + 8-wide AVX-512 F0 */
        int32_t hint_seg = 0;
        int32_t last_seg = n_knots - 2;
        int32_t q = 0;
        for (; q + 8 <= n_query; q += 8) {
            for (int32_t lane = 0; lane < 8; ++lane) {
                double tc = xq[q + lane];
                int32_t seg;
                if (tc <= x_lo) {
                    tc = x_lo;
                    seg = 0;
                } else if (tc >= x_hi) {
                    tc = x_hi;
                    seg = last_seg;
                } else if (tc >= x[hint_seg] && tc < x[hint_seg + 1]) {
                    seg = hint_seg;
                } else if (hint_seg < last_seg && tc >= x[hint_seg + 1] && tc < x[hint_seg + 2]) {
                    seg = ++hint_seg;
                } else {
                    seg = find_seg(x, 0, n_knots - 1, tc);
                    hint_seg = seg;
                }
                double u = tc - x[seg];
                const AkimaSeg* s = &segs[seg];
                out_midi[q + lane] = ((s->c0 * u + s->c1) * u + s->c2) * u + s->c3;
            }
            __m512d v_midi = _mm512_loadu_pd(out_midi + q);
            _mm256_storeu_ps(out_f0_hz + q, fast_f0_avx512(v_midi));
        }
        for (; q < n_query; ++q) {
            double tc = xq[q];
            int32_t seg;
            if (tc <= x_lo) {
                tc = x_lo;
                seg = 0;
            } else if (tc >= x_hi) {
                tc = x_hi;
                seg = last_seg;
            } else if (tc >= x[hint_seg] && tc < x[hint_seg + 1]) {
                seg = hint_seg;
            } else {
                seg = find_seg(x, 0, n_knots - 1, tc);
                hint_seg = seg;
            }
            double u = tc - x[seg];
            const AkimaSeg* s = &segs[seg];
            double midi = ((s->c0 * u + s->c1) * u + s->c2) * u + s->c3;
            out_midi[q] = midi;
            out_f0_hz[q] = scalar_f0(midi);
        }
    }

    free(heap_buf);
    return 0;
}