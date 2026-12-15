
#include <stdint.h>
#include <stddef.h>
#include <arm_neon.h>

static inline float32x4_t ivaldi_fast_expf_dp(float32x4_t x) {
    x = vmaxq_f32(vdupq_n_f32(-20.0f), vminq_f32(vdupq_n_f32(20.0f), x));
    float32x4_t fx = vmulq_n_f32(x, 1.4426950408889634f);
    int32x4_t ki = vcvtnq_s32_f32(fx);
    float32x4_t kf = vcvtq_f32_s32(ki);
    float32x4_t r = vfmsq_n_f32(x, kf, 0.693145751953125f);
    r = vfmsq_n_f32(r, kf, 1.428606765330187e-6f);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.0416666679f), r, vdupq_n_f32(0.0083333338f));
    p = vfmaq_f32(vdupq_n_f32(0.1666666716f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
}

static inline float32x4_t ivaldi_fast_sigmoid_dp(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, ivaldi_fast_expf_dp(vnegq_f32(x))));
}

static inline float32x4_t ivaldi_fast_tanh_dp(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t e = ivaldi_fast_expf_dp(vaddq_f32(x, x));
    return vdivq_f32(vsubq_f32(e, one), vaddq_f32(e, one));
}

static inline float ivaldi_fast_expf_s(float x) {
    return vgetq_lane_f32(ivaldi_fast_expf_dp(vdupq_n_f32(x)), 0);
}

static inline int8_t ivaldi_quant_i8_dp_tail(float v, float inv_scale) {
    float sc = v * inv_scale;
    if (sc >= 127.0f) return 127;
    if (sc <= -127.0f) return -127;
    if (!(sc == sc)) return 0;
    return (int8_t)(int32_t)(sc >= 0.0f ? (sc + 0.5f) : (sc - 0.5f));
}

IVALDI_EXPORT int32_t ivaldi_gru_step_q8_f32(
    const float* x_proj,
    const float* h_prev,
    const int8_t* r_q,
    const float* r_scale,
    const float* b_h,
    float* h_out,
    int32_t H
) {
    if (H < 0 || H > 2048) return -1;
    if (H == 0) return 0;
    if (!x_proj || !h_prev || !r_q || !r_scale || !b_h || !h_out) return -1;

    int8_t h_q[2048];
    float32x4_t vmaxv = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 4 <= H; i += 4) {
        vmaxv = vmaxnmq_f32(vmaxv, vabsq_f32(vld1q_f32(h_prev + i)));
    }
    float amax = vmaxnmvq_f32(vmaxv);
    for (; i < H; ++i) {
        float v = h_prev[i] < 0.0f ? -h_prev[i] : h_prev[i];
        if (v > amax && v <= 3.4028234e+38f) amax = v;
    }
    float h_scale = (amax > 1e-12f && amax <= 3.4028234e+38f) ? (amax / 127.0f) : 1.0f;
    float inv_scale = 1.0f / h_scale;
    float32x4_t vinv = vdupq_n_f32(inv_scale);
    float32x4_t vminq = vdupq_n_f32(-127.0f);
    float32x4_t vmaxq = vdupq_n_f32(127.0f);
    i = 0;
    for (; i + 16 <= H; i += 16) {
        int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vminq, vminq_f32(vmaxq, vmulq_f32(vld1q_f32(h_prev + i + 0), vinv))));
        int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vminq, vminq_f32(vmaxq, vmulq_f32(vld1q_f32(h_prev + i + 4), vinv))));
        int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vminq, vminq_f32(vmaxq, vmulq_f32(vld1q_f32(h_prev + i + 8), vinv))));
        int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vminq, vminq_f32(vmaxq, vmulq_f32(vld1q_f32(h_prev + i + 12), vinv))));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(h_q + i, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
    for (; i < H; ++i) {
        h_q[i] = ivaldi_quant_i8_dp_tail(h_prev[i], inv_scale);
    }

    const float32x4_t vone = vdupq_n_f32(1.0f);
    i = 0;
    /* Fused 12-row SDOT loop: loads h_q ONCE across z[0..3], r[0..3], n[0..3] (17/32 NEON regs, zero spills) */
    for (; i + 4 <= H; i += 4) {
        const int8_t* pz0 = r_q + (size_t)(i + 0) * (size_t)H;
        const int8_t* pz1 = r_q + (size_t)(i + 1) * (size_t)H;
        const int8_t* pz2 = r_q + (size_t)(i + 2) * (size_t)H;
        const int8_t* pz3 = r_q + (size_t)(i + 3) * (size_t)H;
        const int8_t* pr0 = r_q + (size_t)(H + i + 0) * (size_t)H;
        const int8_t* pr1 = r_q + (size_t)(H + i + 1) * (size_t)H;
        const int8_t* pr2 = r_q + (size_t)(H + i + 2) * (size_t)H;
        const int8_t* pr3 = r_q + (size_t)(H + i + 3) * (size_t)H;
        const int8_t* pn0 = r_q + (size_t)(2 * H + i + 0) * (size_t)H;
        const int8_t* pn1 = r_q + (size_t)(2 * H + i + 1) * (size_t)H;
        const int8_t* pn2 = r_q + (size_t)(2 * H + i + 2) * (size_t)H;
        const int8_t* pn3 = r_q + (size_t)(2 * H + i + 3) * (size_t)H;

        int32x4_t cz0 = vdupq_n_s32(0), cz1 = vdupq_n_s32(0), cz2 = vdupq_n_s32(0), cz3 = vdupq_n_s32(0);
        int32x4_t cr0 = vdupq_n_s32(0), cr1 = vdupq_n_s32(0), cr2 = vdupq_n_s32(0), cr3 = vdupq_n_s32(0);
        int32x4_t cn0 = vdupq_n_s32(0), cn1 = vdupq_n_s32(0), cn2 = vdupq_n_s32(0), cn3 = vdupq_n_s32(0);

        int32_t k = 0;
        for (; k + 16 <= H; k += 16) {
            int8x16_t vh = vld1q_s8(h_q + k);
            cz0 = vdotq_s32(cz0, vh, vld1q_s8(pz0 + k));
            cz1 = vdotq_s32(cz1, vh, vld1q_s8(pz1 + k));
            cz2 = vdotq_s32(cz2, vh, vld1q_s8(pz2 + k));
            cz3 = vdotq_s32(cz3, vh, vld1q_s8(pz3 + k));
            cr0 = vdotq_s32(cr0, vh, vld1q_s8(pr0 + k));
            cr1 = vdotq_s32(cr1, vh, vld1q_s8(pr1 + k));
            cr2 = vdotq_s32(cr2, vh, vld1q_s8(pr2 + k));
            cr3 = vdotq_s32(cr3, vh, vld1q_s8(pr3 + k));
            cn0 = vdotq_s32(cn0, vh, vld1q_s8(pn0 + k));
            cn1 = vdotq_s32(cn1, vh, vld1q_s8(pn1 + k));
            cn2 = vdotq_s32(cn2, vh, vld1q_s8(pn2 + k));
            cn3 = vdotq_s32(cn3, vh, vld1q_s8(pn3 + k));
        }

        int32x4_t sz = vpaddq_s32(vpaddq_s32(cz0, cz1), vpaddq_s32(cz2, cz3));
        int32x4_t sr = vpaddq_s32(vpaddq_s32(cr0, cr1), vpaddq_s32(cr2, cr3));
        int32x4_t sn = vpaddq_s32(vpaddq_s32(cn0, cn1), vpaddq_s32(cn2, cn3));
        if (k < H) {
            int32_t tz[4] = {0, 0, 0, 0}, tr[4] = {0, 0, 0, 0}, tn[4] = {0, 0, 0, 0};
            for (; k < H; ++k) {
                int32_t hv = h_q[k];
                tz[0] += hv * pz0[k]; tz[1] += hv * pz1[k]; tz[2] += hv * pz2[k]; tz[3] += hv * pz3[k];
                tr[0] += hv * pr0[k]; tr[1] += hv * pr1[k]; tr[2] += hv * pr2[k]; tr[3] += hv * pr3[k];
                tn[0] += hv * pn0[k]; tn[1] += hv * pn1[k]; tn[2] += hv * pn2[k]; tn[3] += hv * pn3[k];
            }
            sz = vaddq_s32(sz, vld1q_s32(tz));
            sr = vaddq_s32(sr, vld1q_s32(tr));
            sn = vaddq_s32(sn, vld1q_s32(tn));
        }

        float32x4_t rz = vfmaq_f32(vld1q_f32(b_h + i), vcvtq_f32_s32(sz), vmulq_n_f32(vld1q_f32(r_scale + i), h_scale));
        float32x4_t rr = vfmaq_f32(vld1q_f32(b_h + H + i), vcvtq_f32_s32(sr), vmulq_n_f32(vld1q_f32(r_scale + H + i), h_scale));
        float32x4_t rn = vfmaq_f32(vld1q_f32(b_h + 2 * H + i), vcvtq_f32_s32(sn), vmulq_n_f32(vld1q_f32(r_scale + 2 * H + i), h_scale));

        float32x4_t z = ivaldi_fast_sigmoid_dp(vaddq_f32(vld1q_f32(x_proj + i), rz));
        float32x4_t r = ivaldi_fast_sigmoid_dp(vaddq_f32(vld1q_f32(x_proj + H + i), rr));
        float32x4_t n = ivaldi_fast_tanh_dp(vfmaq_f32(vld1q_f32(x_proj + 2 * H + i), r, rn));
        float32x4_t hp = vld1q_f32(h_prev + i);
        vst1q_f32(h_out + i, vfmaq_f32(vmulq_f32(vsubq_f32(vone, z), n), z, hp));
    }
    for (; i < H; ++i) {
        int32_t az = 0, ar = 0, an = 0;
        const int8_t* pz = r_q + (size_t)i * (size_t)H;
        const int8_t* pr = r_q + (size_t)(H + i) * (size_t)H;
        const int8_t* pn = r_q + (size_t)(2 * H + i) * (size_t)H;
        for (int32_t k = 0; k < H; ++k) {
            int32_t hv = h_q[k];
            az += hv * pz[k]; ar += hv * pr[k]; an += hv * pn[k];
        }
        float rz = (float)az * (h_scale * r_scale[i]) + b_h[i];
        float rr = (float)ar * (h_scale * r_scale[H + i]) + b_h[H + i];
        float rn = (float)an * (h_scale * r_scale[2 * H + i]) + b_h[2 * H + i];
        float z = 1.0f / (1.0f + ivaldi_fast_expf_s(-(x_proj[i] + rz)));
        float r = 1.0f / (1.0f + ivaldi_fast_expf_s(-(x_proj[H + i] + rr)));
        float en = ivaldi_fast_expf_s(2.0f * (x_proj[2 * H + i] + r * rn));
        float n = (en - 1.0f) / (en + 1.0f);
        h_out[i] = (1.0f - z) * n + z * h_prev[i];
    }
    return 0;
}
