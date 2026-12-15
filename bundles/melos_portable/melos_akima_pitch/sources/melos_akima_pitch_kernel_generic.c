#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#endif

typedef struct {
    double c0;
    double c1;
    double c2;
    double c3;
} AkimaSeg;

static inline int32_t find_segment(const double* x, int32_t n_seg, int32_t seg, double tc) {
    if (tc >= x[seg]) {
        if (tc < x[seg + 1] || seg == n_seg - 1) {
            return seg;
        }
        /* Fast linear probe for monotone/nearly-monotone queries */
        int32_t limit = seg + 8;
        if (limit > n_seg - 1) limit = n_seg - 1;
        for (int32_t s = seg + 1; s <= limit; ++s) {
            if (tc < x[s + 1] || s == n_seg - 1) {
                return s;
            }
        }
        /* Binary search in [limit + 1, n_seg - 1] */
        int32_t lo = limit + 1;
        int32_t hi = n_seg - 1;
        while (lo < hi) {
            int32_t mid = lo + ((hi - lo) >> 1);
            if (x[mid + 1] <= tc) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    } else {
        /* Binary search in [0, seg - 1] */
        int32_t lo = 0;
        int32_t hi = seg - 1;
        while (lo < hi) {
            int32_t mid = lo + ((hi - lo) >> 1);
            if (x[mid + 1] <= tc) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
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
    /* 1. Explicit Domain Contract & Runtime Deopt Guards */
    if (n_knots < 2 || n_knots > 262144) return -1;
    if (n_query < 0 || n_query > 2000000) return -1;
    if (!x || !y) return -1;
    if (n_query > 0 && (!xq || !out_midi || !out_f0_hz)) return -1;

    /* Validate x, y are finite and x is strictly increasing */
    if (!isfinite(x[0]) || !isfinite(y[0])) return -1;
    for (int32_t i = 1; i < n_knots; ++i) {
        double xi = x[i];
        double yi = y[i];
        if (!isfinite(xi) || !isfinite(yi) || !(xi > x[i - 1])) {
            return -1;
        }
    }

    if (n_query == 0) return 0;

    /* Validate all query points xq are finite */
    for (int32_t q = 0; q < n_query; ++q) {
        if (!isfinite(xq[q])) return -1;
    }

    /* 2. Build Akima 1D Cubic Hermite Spline Coefficients */
    const int32_t n_seg = n_knots - 1;
    AkimaSeg stack_segs[1024];
    double stack_scratch[1024 * 3 + 16];

    AkimaSeg* segs = stack_segs;
    double* scratch = stack_scratch;
    int heap_alloc = 0;

    if (n_knots > 1024) {
        segs = (AkimaSeg*)malloc((size_t)n_seg * sizeof(AkimaSeg));
        scratch = (double*)malloc((size_t)(3 * n_knots + 8) * sizeof(double));
        if (!segs || !scratch) {
            free(segs);
            free(scratch);
            return -1;
        }
        heap_alloc = 1;
    }

    if (n_knots == 2) {
        double dx = x[1] - x[0];
        double mk = (y[1] - y[0]) / dx;
        segs[0].c0 = 0.0;
        segs[0].c1 = 0.0;
        segs[0].c2 = mk;
        segs[0].c3 = y[0];
    } else {
        double* m  = scratch;                         /* size n_knots + 3 */
        double* dm = m + (n_knots + 3);               /* size n_knots + 2 */
        double* t  = dm + (n_knots + 2);              /* size n_knots     */

        for (int32_t i = 0; i < n_seg; ++i) {
            m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }
        m[1] = 2.0 * m[2] - m[3];
        m[0] = 2.0 * m[1] - m[2];
        m[n_knots + 1] = 2.0 * m[n_knots] - m[n_knots - 1];
        m[n_knots + 2] = 2.0 * m[n_knots + 1] - m[n_knots];

        for (int32_t j = 0; j < n_knots + 2; ++j) {
            dm[j] = fabs(m[j + 1] - m[j]);
        }

        double mmax = 0.0;
        for (int32_t i = 0; i < n_knots; ++i) {
            double f12 = dm[i + 2] + dm[i];
            if (f12 > mmax) mmax = f12;
        }
        double cutoff = 1e-9 * mmax;

        for (int32_t i = 0; i < n_knots; ++i) {
            double f12 = dm[i + 2] + dm[i];
            if (f12 > cutoff) {
                t[i] = m[i + 1] + (dm[i] / f12) * (m[i + 2] - m[i + 1]);
            } else {
                t[i] = 0.5 * (m[i + 3] + m[i]);
            }
        }

        for (int32_t i = 0; i < n_seg; ++i) {
            double dx = x[i + 1] - x[i];
            double slope = m[i + 2];
            double ti = t[i];
            double tt = (ti + t[i + 1] - 2.0 * slope) / dx;
            segs[i].c0 = tt / dx;
            segs[i].c1 = (slope - ti) / dx - tt;
            segs[i].c2 = ti;
            segs[i].c3 = y[i];
        }
    }

    /* 3. Query Evaluation with Monotone Cursor + AVX-512 Same-Segment Fast Path */
    const double x_min = x[0];
    const double x_max = x[n_seg];
    int32_t seg = 0;
    int32_t q = 0;

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512d v_xmin   = _mm512_set1_pd(x_min);
    const __m512d v_xmax   = _mm512_set1_pd(x_max);
    const __m512d v_69     = _mm512_set1_pd(69.0);
    const __m512d v_inv12  = _mm512_set1_pd(1.0 / 12.0);
    const __m512d v_ln2    = _mm512_set1_pd(0.693147180559945309417232121458176568);
    const __m512d v_440    = _mm512_set1_pd(440.0);
    const __m512d v_one    = _mm512_set1_pd(1.0);
    const __m512d v_c2_exp = _mm512_set1_pd(0.5);
    const __m512d v_c3_exp = _mm512_set1_pd(1.0 / 6.0);
    const __m512d v_c4_exp = _mm512_set1_pd(1.0 / 24.0);
    const __m512d v_c5_exp = _mm512_set1_pd(1.0 / 120.0);
    const __m512d v_c6_exp = _mm512_set1_pd(1.0 / 720.0);
    const __m512d v_c7_exp = _mm512_set1_pd(1.0 / 5040.0);
    const __m512d v_c8_exp = _mm512_set1_pd(1.0 / 40320.0);

    while (q + 8 <= n_query) {
        double tc0 = xq[q];
        if (tc0 < x_min) tc0 = x_min;
        else if (tc0 > x_max) tc0 = x_max;

        seg = find_segment(x, n_seg, seg, tc0);

        __m512d v_xq = _mm512_loadu_pd(xq + q);
        __m512d v_tc = _mm512_min_pd(_mm512_max_pd(v_xq, v_xmin), v_xmax);

        __m512d v_xlo = _mm512_set1_pd(x[seg]);
        __m512d v_xhi = _mm512_set1_pd(x[seg + 1]);

        __mmask8 ge_lo = _mm512_cmp_pd_mask(v_tc, v_xlo, _CMP_GE_OQ);
        __mmask8 in_hi = (seg == n_seg - 1)
            ? _mm512_cmp_pd_mask(v_tc, v_xhi, _CMP_LE_OQ)
            : _mm512_cmp_pd_mask(v_tc, v_xhi, _CMP_LT_OQ);

        if ((ge_lo & in_hi) == 0xFF) {
            const AkimaSeg s = segs[seg];
            __m512d v_u  = _mm512_sub_pd(v_tc, v_xlo);
            __m512d v_m  = _mm512_fmadd_pd(_mm512_set1_pd(s.c0), v_u, _mm512_set1_pd(s.c1));
            v_m          = _mm512_fmadd_pd(v_m, v_u, _mm512_set1_pd(s.c2));
            v_m          = _mm512_fmadd_pd(v_m, v_u, _mm512_set1_pd(s.c3));
            _mm512_storeu_pd(out_midi + q, v_m);

            /* High-accuracy 8-wide exp2 via range reduction + deg-8 Taylor + vscalefpd */
            __m512d v_e  = _mm512_mul_pd(_mm512_sub_pd(v_m, v_69), v_inv12);
            __m512d v_k  = _mm512_roundscale_pd(v_e, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m512d v_z  = _mm512_mul_pd(_mm512_sub_pd(v_e, v_k), v_ln2);

            __m512d v_p  = _mm512_fmadd_pd(v_c8_exp, v_z, v_c7_exp);
            v_p          = _mm512_fmadd_pd(v_p, v_z, v_c6_exp);
            v_p          = _mm512_fmadd_pd(v_p, v_z, v_c5_exp);
            v_p          = _mm512_fmadd_pd(v_p, v_z, v_c4_exp);
            v_p          = _mm512_fmadd_pd(v_p, v_z, v_c3_exp);
            v_p          = _mm512_fmadd_pd(v_p, v_z, v_c2_exp);
            v_p          = _mm512_fmadd_pd(v_p, v_z, v_one);
            v_p          = _mm512_fmadd_pd(v_p, v_z, v_one);

            __m512d v_hz = _mm512_mul_pd(v_440, _mm512_scalef_pd(v_p, v_k));
            _mm256_storeu_ps(out_f0_hz + q, _mm512_cvtpd_ps(v_hz));
            q += 8;
        } else {
            /* Scalar fallback for mixed-segment 8-element block */
            for (int32_t k = 0; k < 8; ++k) {
                double tc = xq[q];
                if (tc < x_min) tc = x_min;
                else if (tc > x_max) tc = x_max;
                seg = find_segment(x, n_seg, seg, tc);
                const AkimaSeg s = segs[seg];
                double u = tc - x[seg];
                double midi = ((s.c0 * u + s.c1) * u + s.c2) * u + s.c3;
                out_midi[q] = midi;
                out_f0_hz[q] = (float)(440.0 * exp2((midi - 69.0) * (1.0 / 12.0)));
                ++q;
            }
        }
    }
#endif

    /* Scalar tail */
    for (; q < n_query; ++q) {
        double tc = xq[q];
        if (tc < x_min) tc = x_min;
        else if (tc > x_max) tc = x_max;

        seg = find_segment(x, n_seg, seg, tc);
        const AkimaSeg s = segs[seg];
        double u = tc - x[seg];
        double midi = ((s.c0 * u + s.c1) * u + s.c2) * u + s.c3;
        out_midi[q] = midi;
        out_f0_hz[q] = (float)(440.0 * exp2((midi - 69.0) * (1.0 / 12.0)));
    }

    if (heap_alloc) {
        free(segs);
        free(scratch);
    }
    return 0;
}
