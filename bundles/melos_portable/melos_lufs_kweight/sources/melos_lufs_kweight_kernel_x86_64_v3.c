#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

__declspec(dllexport) int32_t melos_lufs_kweight_kernel(
    const float* audio,
    int32_t n,
    const double* sos,
    int32_t block_samples,
    int32_t hop_samples,
    double* out_lufs,
    int32_t* out_gated_blocks
) {
    if (out_lufs == NULL || out_gated_blocks == NULL) {
        return -1;
    }
    if (sos == NULL) {
        return -1;
    }
    if (n < 0 || n > 4000000) {
        return -1;
    }
    if (n > 0 && audio == NULL) {
        return -1;
    }
    if (block_samples < 4 || block_samples > 200000) {
        return -1;
    }
    if (hop_samples < 1 || hop_samples > 200000) {
        return -1;
    }

    for (int32_t i = 0; i < 12; ++i) {
        if (!isfinite(sos[i])) {
            return -1;
        }
    }
    if (sos[3] == 0.0 || sos[9] == 0.0) {
        return -1;
    }

    if (n == 0) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    const double inv0 = (sos[3] == 1.0) ? 1.0 : (1.0 / sos[3]);
    const double b0_0 = sos[0] * inv0;
    const double b1_0 = sos[1] * inv0;
    const double b2_0 = sos[2] * inv0;
    const double a1_0 = sos[4] * inv0;
    const double a2_0 = sos[5] * inv0;

    const double inv1 = (sos[9] == 1.0) ? 1.0 : (1.0 / sos[9]);
    const double b0_1 = sos[6] * inv1;
    const double b1_1 = sos[7] * inv1;
    const double b2_1 = sos[8] * inv1;
    const double a1_1 = sos[10] * inv1;
    const double a2_1 = sos[11] * inv1;

    double z0_0 = 0.0;
    double z1_0 = 0.0;
    double z0_1 = 0.0;
    double z1_1 = 0.0;

    if (n < block_samples) {
        double sum_sq = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const double raw = (double)audio[i];
            const double x0 = isfinite(raw) ? raw : 0.0;

            const double y0 = b0_0 * x0 + z0_0;
            z0_0 = b1_0 * x0 - a1_0 * y0 + z1_0;
            z1_0 = b2_0 * x0 - a2_0 * y0;

            const double y1 = b0_1 * y0 + z0_1;
            z0_1 = b1_1 * y0 - a1_1 * y1 + z1_1;
            z1_1 = b2_1 * y0 - a2_1 * y1;

            sum_sq += y1 * y1;
        }

        const double mean_sq = sum_sq / (double)n;
        if (mean_sq < 1e-20) {
            *out_lufs = -120.0;
            *out_gated_blocks = 0;
            return 0;
        }
        *out_lufs = -0.691 + 10.0 * log10(mean_sq);
        *out_gated_blocks = 1;
        return 0;
    }

    double* cs = (double*)malloc((size_t)(n + 1) * sizeof(double));
    if (cs == NULL) {
        return -1;
    }

    cs[0] = 0.0;
    double running = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double raw = (double)audio[i];
        const double x0 = isfinite(raw) ? raw : 0.0;

        const double y0 = b0_0 * x0 + z0_0;
        z0_0 = b1_0 * x0 - a1_0 * y0 + z1_0;
        z1_0 = b2_0 * x0 - a2_0 * y0;

        const double y1 = b0_1 * y0 + z0_1;
        z0_1 = b1_1 * y0 - a1_1 * y1 + z1_1;
        z1_1 = b2_1 * y0 - a2_1 * y1;

        running += y1 * y1;
        cs[i + 1] = running;
    }

    const int32_t num_blocks = (n - block_samples) / hop_samples + 1;
    double* block_powers = (double*)malloc((size_t)num_blocks * sizeof(double));
    if (block_powers == NULL) {
        free(cs);
        return -1;
    }

    const double abs_gate = pow(10.0, (-70.0 + 0.691) / 10.0);
    const double inv_block = 1.0 / (double)block_samples;
    double abs_sum = 0.0;
    int32_t abs_count = 0;

    int32_t b = 0;
    for (int32_t start = 0; start + block_samples <= n; start += hop_samples) {
        const double p = (cs[start + block_samples] - cs[start]) * inv_block;
        block_powers[b++] = p;
        if (p >= abs_gate) {
            abs_sum += p;
            abs_count += 1;
        }
    }

    free(cs);

    if (abs_count == 0) {
        free(block_powers);
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    const double rel_gate = (abs_sum / (double)abs_count) * 0.1;
    double rel_sum = 0.0;
    int32_t rel_count = 0;

    for (int32_t i = 0; i < b; ++i) {
        const double p = block_powers[i];
        if (p >= abs_gate && p > rel_gate) {
            rel_sum += p;
            rel_count += 1;
        }
    }

    free(block_powers);

    if (rel_count == 0) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    const double mean_rel = rel_sum / (double)rel_count;
    if (mean_rel < 1e-20) {
        *out_lufs = -120.0;
        *out_gated_blocks = 0;
        return 0;
    }

    *out_lufs = -0.691 + 10.0 * log10(mean_rel);
    *out_gated_blocks = rel_count;
    return 0;
}
