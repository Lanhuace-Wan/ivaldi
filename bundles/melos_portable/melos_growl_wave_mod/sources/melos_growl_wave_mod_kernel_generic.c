#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void sosfilt_section_f64_inplace(const double* sos, double* data, int32_t n) {
    double inv_a0 = 1.0 / sos[3];
    double b0 = sos[0] * inv_a0;
    double b1 = sos[1] * inv_a0;
    double b2 = sos[2] * inv_a0;
    double a1 = sos[4] * inv_a0;
    double a2 = sos[5] * inv_a0;
    double z1 = 0.0;
    double z2 = 0.0;

    for (int32_t i = 0; i < n; i++) {
        double x = data[i];
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        data[i] = y;
    }
}

__declspec(dllexport) int32_t melos_growl_wave_mod_kernel(
    const float* audio,
    int32_t n,
    int32_t sample_rate,
    double lfo_freq,
    double strength,
    const double* hp4_sos,
    const double* hp2_sos,
    float* out_audio
) {
    if (n < 0 || n > 2000000) {
        return -1;
    }
    if (sample_rate < 8000 || sample_rate > 192000) {
        return -1;
    }
    if (!isfinite(lfo_freq) || lfo_freq < 1.0 || lfo_freq > 1000.0) {
        return -1;
    }
    if (!isfinite(strength) || strength < 0.0 || strength > 2.0) {
        return -1;
    }
    if (hp4_sos == NULL || hp2_sos == NULL) {
        return -1;
    }
    if (n > 0 && (audio == NULL || out_audio == NULL)) {
        return -1;
    }

    for (int32_t i = 0; i < 12; i++) {
        if (!isfinite(hp4_sos[i])) {
            return -1;
        }
    }
    for (int32_t i = 0; i < 6; i++) {
        if (!isfinite(hp2_sos[i])) {
            return -1;
        }
    }
    if (fabs(hp4_sos[3]) < 1e-300 || fabs(hp4_sos[9]) < 1e-300 || fabs(hp2_sos[3]) < 1e-300) {
        return -1;
    }
    for (int32_t i = 0; i < n; i++) {
        if (!isfinite(audio[i])) {
            return -1;
        }
    }

    if (n == 0) {
        return 0;
    }
    if (strength == 0.0) {
        memcpy(out_audio, audio, (size_t)n * sizeof(float));
        return 0;
    }

    float* band = (float*)malloc((size_t)n * sizeof(float));
    float* comp = (float*)malloc((size_t)n * sizeof(float));
    float* lfo = (float*)malloc((size_t)n * sizeof(float));
    double* drift = (double*)malloc((size_t)n * sizeof(double));
    float* modulated = (float*)malloc((size_t)n * sizeof(float));

    if (band == NULL || comp == NULL || lfo == NULL || drift == NULL || modulated == NULL) {
        free(band);
        free(comp);
        free(lfo);
        free(drift);
        free(modulated);
        return -1;
    }

    /* 1. 4th-order highpass split (2-section DF-II Transposed in f64) */
    {
        double inv_a0_0 = 1.0 / hp4_sos[3];
        double b0_0 = hp4_sos[0] * inv_a0_0;
        double b1_0 = hp4_sos[1] * inv_a0_0;
        double b2_0 = hp4_sos[2] * inv_a0_0;
        double a1_0 = hp4_sos[4] * inv_a0_0;
        double a2_0 = hp4_sos[5] * inv_a0_0;
        double z1_0 = 0.0;
        double z2_0 = 0.0;

        double inv_a0_1 = 1.0 / hp4_sos[9];
        double b0_1 = hp4_sos[6] * inv_a0_1;
        double b1_1 = hp4_sos[7] * inv_a0_1;
        double b2_1 = hp4_sos[8] * inv_a0_1;
        double a1_1 = hp4_sos[10] * inv_a0_1;
        double a2_1 = hp4_sos[11] * inv_a0_1;
        double z1_1 = 0.0;
        double z2_1 = 0.0;

        for (int32_t i = 0; i < n; i++) {
            double x0 = (double)audio[i];
            double y0 = b0_0 * x0 + z1_0;
            z1_0 = b1_0 * x0 - a1_0 * y0 + z2_0;
            z2_0 = b2_0 * x0 - a2_0 * y0;

            double y1 = b0_1 * y0 + z1_1;
            z1_1 = b1_1 * y0 - a1_1 * y1 + z2_1;
            z2_1 = b2_1 * y0 - a2_1 * y1;

            float hf = (float)y1;
            band[i] = hf;
            comp[i] = audio[i] - hf;
        }
    }

    /* 2. Square LFO */
    float step_f32 = (float)(2.0 * lfo_freq / (double)sample_rate);
    double sum_lfo = 0.0;
    for (int32_t i = 0; i < n; i++) {
        float prod = (float)i * step_f32;
        int32_t bit = ((int32_t)prod) & 1;
        float lv = 1.0f - 2.0f * (float)bit;
        lfo[i] = lv;
        sum_lfo += (double)lv;
    }

    /* 3. Zero-mean drift integration + optional 20Hz highpass */
    double exp_arg = strength * 100.0 / 1200.0;
    double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));
    double lfo0 = (double)lfo[0];
    double mean_lfo = sum_lfo / (double)n;
    double cumsum = 0.0;
    for (int32_t i = 0; i < n; i++) {
        cumsum += (double)lfo[i];
        double d = cumsum - lfo0;
        if (mean_lfo != 0.0) {
            d -= (double)i * mean_lfo;
        }
        drift[i] = d * half_diff;
    }

    if (n > 100) {
        sosfilt_section_f64_inplace(hp2_sos, drift, n);
    }

    /* 4. Clamped fractional gather + RMS preservation + complement mix */
    double max_idx = (double)(n - 1);
    double sq_orig = 0.0;
    double sq_new = 0.0;
    for (int32_t i = 0; i < n; i++) {
        double idx = (double)i + drift[i];
        if (idx < 0.0) {
            idx = 0.0;
        } else if (idx > max_idx) {
            idx = max_idx;
        }
        int32_t i0 = (int32_t)idx;
        float frac = (float)(idx - (double)i0);
        int32_t i1 = (i0 + 1 < n) ? (i0 + 1) : (n - 1);
        float b0 = band[i0];
        float b1 = band[i1];
        float mv = b0 + (b1 - b0) * frac;
        modulated[i] = mv;

        double bo = (double)band[i];
        sq_orig += bo * bo;
        sq_new += (double)mv * (double)mv;
    }

    double rms_orig = sqrt(sq_orig / (double)n);
    double rms_new = sqrt(sq_new / (double)n);
    if (rms_new > 1e-10) {
        float scale = (float)(rms_orig / rms_new);
        for (int32_t i = 0; i < n; i++) {
            out_audio[i] = comp[i] + modulated[i] * scale;
        }
    } else {
        for (int32_t i = 0; i < n; i++) {
            out_audio[i] = comp[i] + modulated[i];
        }
    }

    free(band);
    free(comp);
    free(lfo);
    free(drift);
    free(modulated);
    return 0;
}
