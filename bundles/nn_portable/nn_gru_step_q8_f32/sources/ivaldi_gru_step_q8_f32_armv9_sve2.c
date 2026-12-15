
#include <stdint.h>
#include <stddef.h>
#include <arm_neon.h>
#include <arm_sve.h>

static inline float32x4_t ivaldi_fast_expf_sv(float32x4_t x) {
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

static inline float32x4_t ivaldi_fast_sigmoid_sv(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, ivaldi_fast_expf_sv(vnegq_f32(x))));
}

static inline float32x4_t ivaldi_fast_tanh_sv(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t e = ivaldi_fast_expf_sv(vaddq_f32(x, x));
    return vdivq_f32(vsubq_f32(e, one), vaddq_f32(e, one));
}

static inline float ivaldi_fast_expf_s1(float x) {
    return vgetq_lane_f32(ivaldi_fast_expf_sv(vdupq_n_f32(x)), 0);
}

static inline int8_t ivaldi_quant_i8_sv_tail(float v, float inv_scale) {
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
        h_q[i] = ivaldi_quant_i8_sv_tail(h_prev[i], inv_scale);
    }

    const float32x4_t vone = vdupq_n_f32(1.0f);
    const int32_t vl = (int32_t)svcntb();
    const svbool_t ptrue8 = svptrue_b8();
    const svbool_t ptrue32 = svptrue_b32();
    i = 0;
    /* Fused 12-row SVE2 loop: full-vector unpredicated hot path + single predicated tail (scales across 128b/256b/512b SVE2) */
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

        svint32_t cz0 = svdup_s32(0), cz1 = svdup_s32(0), cz2 = svdup_s32(0), cz3 = svdup_s32(0);
        svint32_t cr0 = svdup_s32(0), cr1 = svdup_s32(0), cr2 = svdup_s32(0), cr3 = svdup_s32(0);
        svint32_t cn0 = svdup_s32(0), cn1 = svdup_s32(0), cn2 = svdup_s32(0), cn3 = svdup_s32(0);

        int32_t k = 0;
        for (; k + vl <= H; k += vl) {
            svint8_t vh = svld1_s8(ptrue8, h_q + k);
            cz0 = svdot_s32(cz0, vh, svld1_s8(ptrue8, pz0 + k));
            cz1 = svdot_s32(cz1, vh, svld1_s8(ptrue8, pz1 + k));
            cz2 = svdot_s32(cz2, vh, svld1_s8(ptrue8, pz2 + k));
            cz3 = svdot_s32(cz3, vh, svld1_s8(ptrue8, pz3 + k));
            cr0 = svdot_s32(cr0, vh, svld1_s8(ptrue8, pr0 + k));
            cr1 = svdot_s32(cr1, vh, svld1_s8(ptrue8, pr1 + k));
            cr2 = svdot_s32(cr2, vh, svld1_s8(ptrue8, pr2 + k));
            cr3 = svdot_s32(cr3, vh, svld1_s8(ptrue8, pr3 + k));
            cn0 = svdot_s32(cn0, vh, svld1_s8(ptrue8, pn0 + k));
            cn1 = svdot_s32(cn1, vh, svld1_s8(ptrue8, pn1 + k));
            cn2 = svdot_s32(cn2, vh, svld1_s8(ptrue8, pn2 + k));
            cn3 = svdot_s32(cn3, vh, svld1_s8(ptrue8, pn3 + k));
        }
        if (k < H) {
            svbool_t pg = svwhilelt_b8_s32(k, H);
            svint8_t vh = svld1_s8(pg, h_q + k);
            cz0 = svdot_s32(cz0, vh, svld1_s8(pg, pz0 + k));
            cz1 = svdot_s32(cz1, vh, svld1_s8(pg, pz1 + k));
            cz2 = svdot_s32(cz2, vh, svld1_s8(pg, pz2 + k));
            cz3 = svdot_s32(cz3, vh, svld1_s8(pg, pz3 + k));
            cr0 = svdot_s32(cr0, vh, svld1_s8(pg, pr0 + k));
            cr1 = svdot_s32(cr1, vh, svld1_s8(pg, pr1 + k));
            cr2 = svdot_s32(cr2, vh, svld1_s8(pg, pr2 + k));
            cr3 = svdot_s32(cr3, vh, svld1_s8(pg, pr3 + k));
            cn0 = svdot_s32(cn0, vh, svld1_s8(pg, pn0 + k));
            cn1 = svdot_s32(cn1, vh, svld1_s8(pg, pn1 + k));
            cn2 = svdot_s32(cn2, vh, svld1_s8(pg, pn2 + k));
            cn3 = svdot_s32(cn3, vh, svld1_s8(pg, pn3 + k));
        }

        int32_t sz_arr[4] = {(int32_t)svaddv_s32(ptrue32, cz0), (int32_t)svaddv_s32(ptrue32, cz1), (int32_t)svaddv_s32(ptrue32, cz2), (int32_t)svaddv_s32(ptrue32, cz3)};
        int32_t sr_arr[4] = {(int32_t)svaddv_s32(ptrue32, cr0), (int32_t)svaddv_s32(ptrue32, cr1), (int32_t)svaddv_s32(ptrue32, cr2), (int32_t)svaddv_s32(ptrue32, cr3)};
        int32_t sn_arr[4] = {(int32_t)svaddv_s32(ptrue32, cn0), (int32_t)svaddv_s32(ptrue32, cn1), (int32_t)svaddv_s32(ptrue32, cn2), (int32_t)svaddv_s32(ptrue32, cn3)};

        float32x4_t rz = vfmaq_f32(vld1q_f32(b_h + i), vcvtq_f32_s32(vld1q_s32(sz_arr)), vmulq_n_f32(vld1q_f32(r_scale + i), h_scale));
        float32x4_t rr = vfmaq_f32(vld1q_f32(b_h + H + i), vcvtq_f32_s32(vld1q_s32(sr_arr)), vmulq_n_f32(vld1q_f32(r_scale + H + i), h_scale));
        float32x4_t rn = vfmaq_f32(vld1q_f32(b_h + 2 * H + i), vcvtq_f32_s32(vld1q_s32(sn_arr)), vmulq_n_f32(vld1q_f32(r_scale + 2 * H + i), h_scale));

        float32x4_t z = ivaldi_fast_sigmoid_sv(vaddq_f32(vld1q_f32(x_proj + i), rz));
        float32x4_t r = ivaldi_fast_sigmoid_sv(vaddq_f32(vld1q_f32(x_proj + H + i), rr));
        float32x4_t n = ivaldi_fast_tanh_sv(vfmaq_f32(vld1q_f32(x_proj + 2 * H + i), r, rn));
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
        float z = 1.0f / (1.0f + ivaldi_fast_expf_s1(-(x_proj[i] + rz)));
        float r = 1.0f / (1.0f + ivaldi_fast_expf_s1(-(x_proj[H + i] + rr)));
        float en = ivaldi_fast_expf_s1(2.0f * (x_proj[2 * H + i] + r * rn));
        float n = (en - 1.0f) / (en + 1.0f);
        h_out[i] = (1.0f - z) * n + z * h_prev[i];
    }
    return 0;
}
