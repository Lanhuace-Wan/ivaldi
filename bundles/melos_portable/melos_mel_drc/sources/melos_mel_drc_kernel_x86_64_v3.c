#include <math.h>
#include <stddef.h>
#include <stdint.h>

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
    /* Domain contract: scalar range and finiteness guards */
    if (n_frames < 0 || n_frames > 65536) {
        return -1;
    }
    if (n_bins < 1 || n_bins > 8192) {
        return -1;
    }
    if (n_mels < 1 || n_mels > 512) {
        return -1;
    }
    if (n_weights < 0 || n_weights > 262144) {
        return -1;
    }
    if (!isfinite(mag_scale) || mag_scale < 0.0f || mag_scale > 1000.0f) {
        return -1;
    }
    if (!isfinite(clip_val) || clip_val < 1e-12f || clip_val > 10.0f) {
        return -1;
    }
    if (!isfinite(drc_c) || drc_c < 1e-6f || drc_c > 1000.0f) {
        return -1;
    }

    /* Domain contract: non-NULL buffer guards when length > 0 */
    int64_t spec_len = (int64_t)n_frames * (int64_t)n_bins;
    int64_t out_len = (int64_t)n_mels * (int64_t)n_frames;

    if (spec_len > 0 && (spec_re == NULL || spec_im == NULL)) {
        return -1;
    }
    if (row_k_start == NULL || row_offset == NULL || row_len == NULL) {
        return -1;
    }
    if (n_weights > 0 && weights == NULL) {
        return -1;
    }
    if (out_len > 0 && out_mel == NULL) {
        return -1;
    }

    /* Validate sparse Mel row intervals */
    for (int32_t m = 0; m < n_mels; ++m) {
        int32_t ks = row_k_start[m];
        int32_t ro = row_offset[m];
        int32_t rl = row_len[m];
        if (rl < 0) {
            return -1;
        }
        if (rl > 0) {
            if (ks < 0 || (int64_t)ks + (int64_t)rl > (int64_t)n_bins) {
                return -1;
            }
            if (ro < 0 || (int64_t)ro + (int64_t)rl > (int64_t)n_weights) {
                return -1;
            }
        }
    }

    /* Validate finiteness of all weights and spectrum inputs */
    for (int32_t i = 0; i < n_weights; ++i) {
        if (!isfinite(weights[i])) {
            return -1;
        }
    }
    for (int64_t idx = 0; idx < spec_len; ++idx) {
        if (!isfinite(spec_re[idx]) || !isfinite(spec_im[idx])) {
            return -1;
        }
    }

    if (n_frames == 0 || n_mels == 0) {
        return 0;
    }

    double mag_buf[8192];
    const double d_mag_scale = (double)mag_scale;
    const double d_clip_val = (double)clip_val;
    const double d_drc_c = (double)drc_c;

    for (int32_t t = 0; t < n_frames; ++t) {
        int64_t base = (int64_t)t * (int64_t)n_bins;
        for (int32_t k = 0; k < n_bins; ++k) {
            double re = (double)spec_re[base + k];
            double im = (double)spec_im[base + k];
            mag_buf[k] = hypot(re, im) * d_mag_scale;
        }

        for (int32_t m = 0; m < n_mels; ++m) {
            int32_t rl = row_len[m];
            double acc = 0.0;
            if (rl > 0) {
                int32_t ks = row_k_start[m];
                int32_t ro = row_offset[m];
                for (int32_t j = 0; j < rl; ++j) {
                    acc += (double)weights[ro + j] * mag_buf[ks + j];
                }
            }
            double clamped = (acc > d_clip_val) ? acc : d_clip_val;
            out_mel[(int64_t)m * (int64_t)n_frames + (int64_t)t] =
                (float)log(clamped * d_drc_c);
        }
    }

    return 0;
}
