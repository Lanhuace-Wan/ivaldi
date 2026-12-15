#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void sosfilt_2sec_f32_to_band_comp(
    const double* hp4_sos,
    const float* audio,
    int32_t n,
    float* band,
    float* comp
) {
    const double a0_0 = hp4_sos[3];
    const double b0_0 = hp4_sos[0] / a0_0;
    const double b1_0 = hp4_sos[1] / a0_0;
    const double b2_0 = hp4_sos[2] / a0_0;
    const double a1_0 = hp4_sos[4] / a0_0;
    const double a2_0 = hp4_sos[5] / a0_0;

    const double a0_1 = hp4_sos[9];
    const double b0_1 = hp4_sos[6] / a0_1;
    const double b1_1 = hp4_sos[7] / a0_1;
    const double b2_1 = hp4_sos[8] / a0_1;
    const double a1_1 = hp4_sos[10] / a0_1;
    const double a2_1 = hp4_sos[11] / a0_1;

    double z0_0 = 0.0, z1_0 = 0.0;
    double z0_1 = 0.0, z1_1 = 0.0;

    for (int32_t i = 0; i < n; ++i) {
        const float in_f32 = audio[i];
        const double x0 = (double)in_f32;

        const double y0 = b0_0 * x0 + z0_0;
        z0_0 = b1_0 * x0 - a1_0 * y0 + z1_0;
        z1_0 = b2_0 * x0 - a2_0 * y0;

        const double y1 = b0_1 * y0 + z0_1;
        z0_1 = b1_1 * y0 - a1_1 * y1 + z1_1;
        z1_1 = b2_1 * y0 - a2_1 * y1;

        const float hf = (float)y1;
        band[i] = hf;
        comp[i] = in_f32 - hf;
    }
}

static void sosfilt_1sec_inplace_f64(
    const double* hp2_sos,
    double* data,
    int32_t n
) {
    const double a0 = hp2_sos[3];
    const double b0 = hp2_sos[0] / a0;
    const double b1 = hp2_sos[1] / a0;
    const double b2 = hp2_sos[2] / a0;
    const double a1 = hp2_sos[4] / a0;
    const double a2 = hp2_sos[5] / a0;

    double z0 = 0.0;
    double z1 = 0.0;

    for (int32_t i = 0; i < n; ++i) {
        const double x = data[i];
        const double y = b0 * x + z0;
        z0 = b1 * x - a1 * y + z1;
        z1 = b2 * x - a2 * y;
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
    /* Domain contract & pointer guards */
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

    for (int32_t i = 0; i < 12; ++i) {
        if (!isfinite(hp4_sos[i])) {
            return -1;
        }
    }
    for (int32_t i = 0; i < 6; ++i) {
        if (!isfinite(hp2_sos[i])) {
            return -1;
        }
    }
    if (hp4_sos[3] == 0.0 || hp4_sos[9] == 0.0 || hp2_sos[3] == 0.0) {
        return -1;
    }

    for (int32_t i = 0; i < n; ++i) {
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

    const size_t count = (size_t)n;
    float* band = (float*)malloc(count * sizeof(float));
    float* comp = (float*)malloc(count * sizeof(float));
    float* lfo = (float*)malloc(count * sizeof(float));
    double* drift = (double*)malloc(count * sizeof(double));
    float* modulated = (float*)malloc(count * sizeof(float));

    if (band == NULL || comp == NULL || lfo == NULL || drift == NULL || modulated == NULL) {
        free(band);
        free(comp);
        free(lfo);
        free(drift);
        free(modulated);
        return -1;
    }

    /* 1. 4th-order highpass split */
    sosfilt_2sec_f32_to_band_comp(hp4_sos, audio, n, band, comp);

    /* 2. Square LFO (exact f32 step arithmetic) */
    const float step_f32 = (float)(2.0 * lfo_freq / (double)sample_rate);
    double sum_lfo = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const float prod = (float)i * step_f32;
        const int32_t bit = ((int32_t)prod) & 1;
        const float lv = 1.0f - 2.0f * (float)bit;
        lfo[i] = lv;
        sum_lfo += (double)lv;
    }

    /* 3. Drift integration + optional 20Hz highpass */
    const double exp_arg = strength * 100.0 / 1200.0;
    const double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));
    const double lfo0 = (double)lfo[0];
    const double mean_lfo = sum_lfo / (double)n;
    double cumsum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        cumsum += (double)lfo[i];
        double d = cumsum - lfo0;
        if (mean_lfo != 0.0) {
            d -= (double)i * mean_lfo;
        }
        drift[i] = d * half_diff;
    }

    if (n > 100) {
        sosfilt_1sec_inplace_f64(hp2_sos, drift, n);
    }

    /* 4. Clamped fractional gather + RMS preservation + complement mix */
    const double max_idx = (double)(n - 1);
    double sq_orig = 0.0;
    double sq_new = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double idx = (double)i + drift[i];
        if (idx < 0.0) {
            idx = 0.0;
        } else if (idx > max_idx) {
            idx = max_idx;
        }
        const int32_t i0 = (int32_t)idx;
        const float frac = (float)(idx - (double)i0);
        const int32_t i1 = (i0 + 1 < n) ? (i0 + 1) : (n - 1);
        const float b0 = band[i0];
        const float b1 = band[i1];
        const float mv = b0 + (b1 - b0) * frac;
        modulated[i] = mv;
        const double bo = (double)band[i];
        sq_orig += bo * bo;
        sq_new += (double)mv * (double)mv;
    }

    const double rms_orig = sqrt(sq_orig / (double)n);
    const double rms_new = sqrt(sq_new / (double)n);
    const int apply_scale = (rms_new > 1e-10);
    const float scale = apply_scale ? (float)(rms_orig / rms_new) : 1.0f;

    for (int32_t i = 0; i < n; ++i) {
        const float m_scaled = apply_scale ? (modulated[i] * scale) : modulated[i];
        out_audio[i] = comp[i] + m_scaled;
    }

    free(band);
    free(comp);
    free(lfo);
    free(drift);
    free(modulated);

    return 0;
}