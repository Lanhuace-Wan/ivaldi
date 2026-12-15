#include <math.h>
#include <stddef.h>
#include <stdint.h>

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
    if (n_in < 1 || n_in > 2000000) {
        return -1;
    }
    if (up < 1 || up > 256) {
        return -1;
    }
    if (down < 1 || down > 256) {
        return -1;
    }
    if (branch_len < 1 || branch_len > 512) {
        return -1;
    }
    if (half_len < 0 || half_len > 65536) {
        return -1;
    }
    if (n_out < 0 || n_out > 2000000) {
        return -1;
    }
    if (x == NULL || branches == NULL) {
        return -1;
    }
    if (n_out > 0 && y == NULL) {
        return -1;
    }

    for (int32_t i = 0; i < n_in; ++i) {
        if (!isfinite(x[i])) {
            return -1;
        }
    }

    const int32_t total_branches = up * branch_len;
    for (int32_t i = 0; i < total_branches; ++i) {
        if (!isfinite(branches[i])) {
            return -1;
        }
    }

    if (n_out == 0) {
        return 0;
    }

    const double x_first = (double)x[0];
    const double x_last = (double)x[n_in - 1];
    const double slope = (n_in > 1) ? ((x_last - x_first) / (double)(n_in - 1)) : 0.0;
    const int64_t n_in_64 = (int64_t)n_in;
    const int64_t last_idx = n_in_64 - 1;

    for (int32_t k = 0; k < n_out; ++k) {
        const int64_t t = (int64_t)k * (int64_t)down + (int64_t)half_len;
        const int32_t phase = (int32_t)(t % (int64_t)up);
        const int64_t p_start = (t - (int64_t)phase) / (int64_t)up;
        const int32_t row_base = phase * branch_len;

        double acc = 0.0;
        for (int32_t j = 0; j < branch_len; ++j) {
            const int64_t p = p_start - (int64_t)j;
            double xv;
            if (p < 0) {
                xv = x_first + (double)p * slope;
            } else if (p >= n_in_64) {
                xv = x_last + (double)(p - last_idx) * slope;
            } else {
                xv = (double)x[p];
            }
            acc += (double)branches[row_base + j] * xv;
        }
        y[k] = (float)acc;
    }

    return 0;
}