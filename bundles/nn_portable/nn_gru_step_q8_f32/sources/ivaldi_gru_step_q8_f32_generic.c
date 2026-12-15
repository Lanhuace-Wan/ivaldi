
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline float ivaldi_fast_expf_scalar(float x) {
    if (!(x == x)) return x; /* NaN-safe for UBSan */
    if (x > 20.0f) x = 20.0f;
    if (x < -20.0f) x = -20.0f;
    float fx = x * 1.4426950408889634f;
    int32_t k = (int32_t)(fx >= 0.0f ? (fx + 0.5f) : (fx - 0.5f));
    float kf = (float)k;
    float r = x - kf * 0.693145751953125f - kf * 1.428606765330187e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716f + r * (0.0416666679f + r * 0.0083333338f))));
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

static inline float ivaldi_fast_sigmoid_scalar(float x) {
    return 1.0f / (1.0f + ivaldi_fast_expf_scalar(-x));
}

static inline float ivaldi_fast_tanh_scalar(float x) {
    float e = ivaldi_fast_expf_scalar(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

static inline int8_t ivaldi_quant_i8_scalar(float v, float inv_scale) {
    float sc = v * inv_scale;
    if (sc >= 127.0f) return 127;
    if (sc <= -127.0f) return -127;
    if (!(sc == sc)) return 0;
    return (int8_t)(int32_t)(sc >= 0.0f ? (sc + 0.5f) : (sc - 0.5f));
}

#if defined(__aarch64__)
static inline float32x4_t ivaldi_fast_expf_neon(float32x4_t x) {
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

static inline float32x4_t ivaldi_fast_sigmoid_neon(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, ivaldi_fast_expf_neon(vnegq_f32(x))));
}

static inline float32x4_t ivaldi_fast_tanh_neon(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t e = ivaldi_fast_expf_neon(vaddq_f32(x, x));
    return vdivq_f32(vsubq_f32(e, one), vaddq_f32(e, one));
}

static inline void ivaldi_gemv4_neon_generic(
    const int8_t* r_base, const int8_t* hq, int32_t H,
    const float* r_scale, const float* b_h, float h_scale, float32x4_t* out_v
) {
    const int8_t* p0 = r_base + (size_t)0 * (size_t)H;
    const int8_t* p1 = r_base + (size_t)1 * (size_t)H;
    const int8_t* p2 = r_base + (size_t)2 * (size_t)H;
    const int8_t* p3 = r_base + (size_t)3 * (size_t)H;
    int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0), c2 = vdupq_n_s32(0), c3 = vdupq_n_s32(0);
    int32_t k = 0;
    for (; k + 16 <= H; k += 16) {
        int8x16_t vh = vld1q_s8(hq + k);
        int8x8_t vhl = vget_low_s8(vh);
        int8x16_t v0 = vld1q_s8(p0 + k);
        c0 = vpadalq_s16(c0, vmull_s8(vhl, vget_low_s8(v0)));
        c0 = vpadalq_s16(c0, vmull_high_s8(vh, v0));
        int8x16_t v1 = vld1q_s8(p1 + k);
        c1 = vpadalq_s16(c1, vmull_s8(vhl, vget_low_s8(v1)));
        c1 = vpadalq_s16(c1, vmull_high_s8(vh, v1));
        int8x16_t v2 = vld1q_s8(p2 + k);
        c2 = vpadalq_s16(c2, vmull_s8(vhl, vget_low_s8(v2)));
        c2 = vpadalq_s16(c2, vmull_high_s8(vh, v2));
        int8x16_t v3 = vld1q_s8(p3 + k);
        c3 = vpadalq_s16(c3, vmull_s8(vhl, vget_low_s8(v3)));
        c3 = vpadalq_s16(c3, vmull_high_s8(vh, v3));
    }
    int32x4_t sum4 = vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3));
    if (k < H) {
        int32_t t[4] = {0, 0, 0, 0};
        for (; k < H; ++k) {
            int32_t hv = hq[k];
            t[0] += hv * p0[k]; t[1] += hv * p1[k]; t[2] += hv * p2[k]; t[3] += hv * p3[k];
        }
        sum4 = vaddq_s32(sum4, vld1q_s32(t));
    }
    *out_v = vfmaq_f32(vld1q_f32(b_h), vcvtq_f32_s32(sum4), vmulq_n_f32(vld1q_f32(r_scale), h_scale));
}
#endif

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
    float amax = 0.0f;
    for (int32_t i = 0; i < H; ++i) {
        float v = h_prev[i];
        if (v < 0.0f) v = -v;
        if (v > amax && v <= 3.4028234e+38f) amax = v;
    }
    float h_scale = (amax > 1e-12f && amax <= 3.4028234e+38f) ? (amax / 127.0f) : 1.0f;
    float inv_scale = 1.0f / h_scale;
    for (int32_t i = 0; i < H; ++i) {
        h_q[i] = ivaldi_quant_i8_scalar(h_prev[i], inv_scale);
    }

    int32_t i = 0;
#if defined(__aarch64__)
    const float32x4_t vone = vdupq_n_f32(1.0f);
    for (; i + 4 <= H; i += 4) {
        float32x4_t rz, rr, rn;
        ivaldi_gemv4_neon_generic(r_q + (size_t)i * (size_t)H, h_q, H, r_scale + i, b_h + i, h_scale, &rz);
        ivaldi_gemv4_neon_generic(r_q + (size_t)(H + i) * (size_t)H, h_q, H, r_scale + H + i, b_h + H + i, h_scale, &rr);
        ivaldi_gemv4_neon_generic(r_q + (size_t)(2 * H + i) * (size_t)H, h_q, H, r_scale + 2 * H + i, b_h + 2 * H + i, h_scale, &rn);

        float32x4_t z = ivaldi_fast_sigmoid_neon(vaddq_f32(vld1q_f32(x_proj + i), rz));
        float32x4_t r = ivaldi_fast_sigmoid_neon(vaddq_f32(vld1q_f32(x_proj + H + i), rr));
        float32x4_t n = ivaldi_fast_tanh_neon(vfmaq_f32(vld1q_f32(x_proj + 2 * H + i), r, rn));
        float32x4_t hp = vld1q_f32(h_prev + i);
        float32x4_t hn = vfmaq_f32(vmulq_f32(vsubq_f32(vone, z), n), z, hp);
        vst1q_f32(h_out + i, hn);
    }
#endif
    for (; i < H; ++i) {
        int32_t az = 0, ar = 0, an = 0;
        const int8_t* pz = r_q + (size_t)i * (size_t)H;
        const int8_t* pr = r_q + (size_t)(H + i) * (size_t)H;
        const int8_t* pn = r_q + (size_t)(2 * H + i) * (size_t)H;
        for (int32_t k = 0; k < H; ++k) {
            int32_t hv = h_q[k];
            az += hv * pz[k];
            ar += hv * pr[k];
            an += hv * pn[k];
        }
        float rz = (float)az * (h_scale * r_scale[i]) + b_h[i];
        float rr = (float)ar * (h_scale * r_scale[H + i]) + b_h[H + i];
        float rn = (float)an * (h_scale * r_scale[2 * H + i]) + b_h[2 * H + i];
        float z = ivaldi_fast_sigmoid_scalar(x_proj[i] + rz);
        float r = ivaldi_fast_sigmoid_scalar(x_proj[H + i] + rr);
        float n = ivaldi_fast_tanh_scalar(x_proj[2 * H + i] + r * rn);
        h_out[i] = (1.0f - z) * n + z * h_prev[i];
    }
    return 0;
}
