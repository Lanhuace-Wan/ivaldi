#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static int32_t bisect_right_f64(const double* arr, int32_t n, double val) {
    int32_t lo = 0;
    int32_t hi = n;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= val) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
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

    for (int32_t i = 0; i < n_knots; ++i) {
        if (!isfinite(x[i]) || !isfinite(y[i])) {
            return -1;
        }
        if (i > 0 && x[i] <= x[i - 1]) {
            return -1;
        }
    }
    for (int32_t q = 0; q < n_query; ++q) {
        if (!isfinite(xq[q])) {
            return -1;
        }
    }

    if (n_query == 0) {
        return 0;
    }

    size_t nk = (size_t)n_knots;
    size_t n_seg = nk - 1;

    double* t_slopes = (double*)malloc(nk * sizeof(double));
    double* c0_arr = (double*)malloc(n_seg * sizeof(double));
    double* c1_arr = (double*)malloc(n_seg * sizeof(double));
    double* c2_arr = (double*)malloc(n_seg * sizeof(double));
    double* c3_arr = (double*)malloc(n_seg * sizeof(double));
    if (t_slopes == NULL || c0_arr == NULL || c1_arr == NULL || c2_arr == NULL || c3_arr == NULL) {
        free(t_slopes);
        free(c0_arr);
        free(c1_arr);
        free(c2_arr);
        free(c3_arr);
        return -1;
    }

    if (n_knots == 2) {
        double mk = (y[1] - y[0]) / (x[1] - x[0]);
        t_slopes[0] = mk;
        t_slopes[1] = mk;
    } else {
        double* m = (double*)malloc((nk + 3) * sizeof(double));
        double* dm = (double*)malloc((nk + 2) * sizeof(double));
        double* f12 = (double*)malloc(nk * sizeof(double));
        if (m == NULL || dm == NULL || f12 == NULL) {
            free(m);
            free(dm);
            free(f12);
            free(t_slopes);
            free(c0_arr);
            free(c1_arr);
            free(c2_arr);
            free(c3_arr);
            return -1;
        }

        for (int32_t i = 0; i < n_knots - 1; ++i) {
            m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }
        m[1] = 2.0 * m[2] - m[3];
        m[0] = 2.0 * m[1] - m[2];
        m[n_knots + 1] = 2.0 * m[n_knots] - m[n_knots - 1];
        m[n_knots + 2] = 2.0 * m[n_knots + 1] - m[n_knots];

        for (int32_t i = 0; i < n_knots; ++i) {
            t_slopes[i] = 0.5 * (m[i + 3] + m[i]);
        }
        for (int32_t j = 0; j < n_knots + 2; ++j) {
            dm[j] = fabs(m[j + 1] - m[j]);
        }

        double mmax = -INFINITY;
        for (int32_t i = 0; i < n_knots; ++i) {
            double s = dm[i + 2] + dm[i];
            f12[i] = s;
            if (s > mmax) {
                mmax = s;
            }
        }

        double cutoff = 1.0e-9 * mmax;
        for (int32_t i = 0; i < n_knots; ++i) {
            if (f12[i] > cutoff) {
                t_slopes[i] = m[i + 1] + (dm[i] / f12[i]) * (m[i + 2] - m[i + 1]);
            }
        }

        free(m);
        free(dm);
        free(f12);
    }

    for (int32_t i = 0; i < n_knots - 1; ++i) {
        double dx = x[i + 1] - x[i];
        double slope = (y[i + 1] - y[i]) / dx;
        double tt = (t_slopes[i] + t_slopes[i + 1] - 2.0 * slope) / dx;
        c0_arr[i] = tt / dx;
        c1_arr[i] = (slope - t_slopes[i]) / dx - tt;
        c2_arr[i] = t_slopes[i];
        c3_arr[i] = y[i];
    }

    double x_lo = x[0];
    double x_hi = x[n_knots - 1];
    int32_t last_seg = n_knots - 2;

    for (int32_t q = 0; q < n_query; ++q) {
        double tc = xq[q];
        int32_t seg;
        if (tc <= x_lo) {
            tc = x_lo;
            seg = 0;
        } else if (tc >= x_hi) {
            tc = x_hi;
            seg = last_seg;
        } else {
            int32_t idx = bisect_right_f64(x, n_knots, tc) - 1;
            if (idx < 0) {
                idx = 0;
            } else if (idx > last_seg) {
                idx = last_seg;
            }
            seg = idx;
        }

        double u = tc - x[seg];
        double midi = ((c0_arr[seg] * u + c1_arr[seg]) * u + c2_arr[seg]) * u + c3_arr[seg];
        out_midi[q] = midi;
        out_f0_hz[q] = (float)(440.0 * exp2((midi - 69.0) / 12.0));
    }

    free(t_slopes);
    free(c0_arr);
    free(c1_arr);
    free(c2_arr);
    free(c3_arr);

    return 0;
}