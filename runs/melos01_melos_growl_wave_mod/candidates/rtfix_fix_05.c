#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    double b0, b1, b2;
    double p1, p2;       /* p1 = -a1, p2 = -a2 */
    double h[8];         /* impulse response h[0..7] */
    __m512d vb0, vb1, vb2;
    __m512d vh[8];       /* broadcast h[1..7] */
    __m512d vg1, vg2;    /* zero-input state transition vectors for y_m1, y_m2 */
} BiquadBlock8;

static inline void biquad_block8_init(BiquadBlock8* q,
                                      double b0, double b1, double b2,
                                      double a1, double a2) {
    double p1 = -a1;
    double p2 = -a2;
    q->b0 = b0;
    q->b1 = b1;
    q->b2 = b2;
    q->p1 = p1;
    q->p2 = p2;

    double h[9];
    h[0] = 1.0;
    h[1] = p1;
    for (int j = 2; j <= 8; ++j) {
        h[j] = p1 * h[j - 1] + p2 * h[j - 2];
    }
    for (int j = 0; j < 8; ++j) {
        q->h[j] = h[j];
        q->vh[j] = _mm512_set1_pd(h[j]);
    }
    q->vb0 = _mm512_set1_pd(b0);
    q->vb1 = _mm512_set1_pd(b1);
    q->vb2 = _mm512_set1_pd(b2);
    q->vg1 = _mm512_setr_pd(h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]);
    q->vg2 = _mm512_setr_pd(p2 * h[0], p2 * h[1], p2 * h[2], p2 * h[3],
                            p2 * h[4], p2 * h[5], p2 * h[6], p2 * h[7]);
}

static inline __m512d alignr_pd_7(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(
        _mm512_alignr_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b), 7));
}
static inline __m512d alignr_pd_6(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(
        _mm512_alignr_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b), 6));
}
static inline __m512d alignr_pd_5(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(
        _mm512_alignr_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b), 5));
}
static inline __m512d alignr_pd_4(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(
        _mm512_alignr_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b), 4));
}
static inline __m512d alignr_pd_3(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(
        _mm512_alignr_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b), 3));
}
static inline __m512d alignr_pd_2(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(
        _mm512_alignr_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b), 2));
}
static inline __m512d alignr_pd_1(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(
        _mm512_alignr_epi64(_mm512_castpd_si512(a), _mm512_castpd_si512(b), 1));
}

static inline __m512d biquad_block8_step(const BiquadBlock8* q,
                                         __m512d vx,
                                         __m512d vx_prev,
                                         __m512d vy_prev,
                                         __m512d vzero,
                                         __m512i vidx6,
                                         __m512i vidx7) {
    __m512d vx_m1 = alignr_pd_7(vx, vx_prev);
    __m512d vx_m2 = alignr_pd_6(vx, vx_prev);
    __m512d vu = _mm512_fmadd_pd(q->vb0, vx,
                 _mm512_fmadd_pd(q->vb1, vx_m1,
                                 _mm512_mul_pd(q->vb2, vx_m2)));

    /* Zero-state block response w[j] = sum_{m=0..j} h[j-m] * u[m] */
    __m512d vw = vu;
    vw = _mm512_fmadd_pd(alignr_pd_7(vu, vzero), q->vh[1], vw);
    vw = _mm512_fmadd_pd(alignr_pd_6(vu, vzero), q->vh[2], vw);
    vw = _mm512_fmadd_pd(alignr_pd_5(vu, vzero), q->vh[3], vw);
    vw = _mm512_fmadd_pd(alignr_pd_4(vu, vzero), q->vh[4], vw);
    vw = _mm512_fmadd_pd(alignr_pd_3(vu, vzero), q->vh[5], vw);
    vw = _mm512_fmadd_pd(alignr_pd_2(vu, vzero), q->vh[6], vw);
    vw = _mm512_fmadd_pd(alignr_pd_1(vu, vzero), q->vh[7], vw);

    /* Add zero-input response from (y[-1], y[-2]) */
    __m512d vy_m1 = _mm512_permutexvar_pd(vidx7, vy_prev);
    __m512d vy_m2 = _mm512_permutexvar_pd(vidx6, vy_prev);
    __m512d part1 = _mm512_fmadd_pd(vy_m1, q->vg1, vw);
    __m512d part2 = _mm512_mul_pd(vy_m2, q->vg2);
    return _mm512_add_pd(part1, part2);
}

static float* g_scratch_buf = NULL;
static size_t g_scratch_cap = 0;

static float* acquire_scratch(size_t count) {
    if (count > g_scratch_cap) {
        float* new_buf = (float*)realloc(g_scratch_buf, count * sizeof(float));
        if (!new_buf) {
            return NULL;
        }
        g_scratch_buf = new_buf;
        g_scratch_cap = count;
    }
    return g_scratch_buf;
}

static int check_all_finite_f32(const float* src, int32_t n) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7f800000);
    int32_t i = 0;
    for (; i <= n - 16; i += 16) {
        __m512i v = _mm512_castps_si512(_mm512_loadu_ps(src + i));
        __mmask16 m = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v, exp_mask), exp_mask);
        if (m != 0) {
            return 0;
        }
    }
    for (; i < n; ++i) {
        if (!isfinite(src[i])) {
            return 0;
        }
    }
    return 1;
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
    /* 1. Strict Domain & Pointer Guards */
    if (n < 0 || n > 2000000) return -1;
    if (sample_rate < 8000 || sample_rate > 192000) return -1;
    if (!isfinite(lfo_freq) || lfo_freq < 1.0 || lfo_freq > 1000.0) return -1;
    if (!isfinite(strength) || strength < 0.0 || strength > 2.0) return -1;
    if (hp4_sos == NULL || hp2_sos == NULL) return -1;
    if (n > 0 && (audio == NULL || out_audio == NULL)) return -1;

    for (int i = 0; i < 12; ++i) {
        if (!isfinite(hp4_sos[i])) return -1;
    }
    for (int i = 0; i < 6; ++i) {
        if (!isfinite(hp2_sos[i])) return -1;
    }
    if (hp4_sos[3] == 0.0 || hp4_sos[9] == 0.0 || hp2_sos[3] == 0.0) return -1;

    if (n == 0) return 0;

    /* Special case: strength == 0.0 */
    if (strength == 0.0) {
        if (!check_all_finite_f32(audio, n)) return -1;
        if (audio != out_audio) {
            memcpy(out_audio, audio, (size_t)n * sizeof(float));
        }
        return 0;
    }

    /* Check buffer aliasing to decide whether out_audio can stage mod[] in-place */
    uintptr_t a_addr = (uintptr_t)audio;
    uintptr_t o_addr = (uintptr_t)out_audio;
    size_t byte_len = (size_t)n * sizeof(float);
    int overlap = (a_addr < o_addr + byte_len) && (o_addr < a_addr + byte_len);

    float* scratch = acquire_scratch(overlap ? (size_t)n * 2u : (size_t)n);
    if (!scratch) return -1;

    float* band = scratch;
    float* mod_buf = overlap ? (scratch + n) : out_audio;

    /* Normalize SOS coefficients via reciprocal multiplication (matches reference semantics) */
    const double inv_a0_0 = 1.0 / hp4_sos[3];
    const double b0_0 = hp4_sos[0] * inv_a0_0;
    const double b1_0 = hp4_sos[1] * inv_a0_0;
    const double b2_0 = hp4_sos[2] * inv_a0_0;
    const double a1_0 = hp4_sos[4] * inv_a0_0;
    const double a2_0 = hp4_sos[5] * inv_a0_0;

    const double inv_a0_1 = 1.0 / hp4_sos[9];
    const double b0_1 = hp4_sos[6] * inv_a0_1;
    const double b1_1 = hp4_sos[7] * inv_a0_1;
    const double b2_1 = hp4_sos[8] * inv_a0_1;
    const double a1_1 = hp4_sos[10] * inv_a0_1;
    const double a2_1 = hp4_sos[11] * inv_a0_1;

    const double inv_ha0 = 1.0 / hp2_sos[3];
    const double hb0 = hp2_sos[0] * inv_ha0;
    const double hb1 = hp2_sos[1] * inv_ha0;
    const double hb2 = hp2_sos[2] * inv_ha0;
    const double ha1 = hp2_sos[4] * inv_ha0;
    const double ha2 = hp2_sos[5] * inv_ha0;

    /* 2. Stage 1: Fused Finiteness Check + 4th-Order Highpass (hp4_sos) -> band[] + sq_orig */
    double sq_orig = 0.0;
    const int hp4_stable = (isfinite(b0_0) && isfinite(b1_0) && isfinite(b2_0) &&
                            isfinite(a1_0) && isfinite(a2_0) &&
                            isfinite(b0_1) && isfinite(b1_1) && isfinite(b2_1) &&
                            isfinite(a1_1) && isfinite(a2_1) &&
                            fabs(a1_0) <= 2.1 && fabs(a2_0) <= 1.1 &&
                            fabs(a1_1) <= 2.1 && fabs(a2_1) <= 1.1);

    if (hp4_stable && n >= 8) {
        BiquadBlock8 s0, s1;
        biquad_block8_init(&s0, b0_0, b1_0, b2_0, a1_0, a2_0);
        biquad_block8_init(&s1, b0_1, b1_1, b2_1, a1_1, a2_1);

        const __m512d vzero = _mm512_setzero_pd();
        const __m512i vidx6 = _mm512_set1_epi64(6);
        const __m512i vidx7 = _mm512_set1_epi64(7);
        const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);

        __m512d vx0_prev = vzero;
        __m512d vy0_prev = vzero;
        __m512d vy1_prev = vzero;
        __m512d vsq_orig = vzero;
        __m256i vbad = _mm256_setzero_si256();

        int32_t i = 0;
        for (; i <= n - 8; i += 8) {
            __m256 va_f = _mm256_loadu_ps(audio + i);
            __m256i va_i = _mm256_castps_si256(va_f);
            vbad = _mm256_or_si256(
                vbad,
                _mm256_cmpeq_epi32(_mm256_and_si256(va_i, exp_mask), exp_mask));

            __m512d vx0 = _mm512_cvtps_pd(va_f);
            __m512d vy0 = biquad_block8_step(&s0, vx0, vx0_prev, vy0_prev, vzero, vidx6, vidx7);
            __m512d vy1 = biquad_block8_step(&s1, vy0, vy0_prev, vy1_prev, vzero, vidx6, vidx7);

            vx0_prev = vx0;
            vy0_prev = vy0;
            vy1_prev = vy1;

            __m256 vhf = _mm512_cvtpd_ps(vy1);
            _mm256_storeu_ps(band + i, vhf);

            __m512d vhf_d = _mm512_cvtps_pd(vhf);
            vsq_orig = _mm512_fmadd_pd(vhf_d, vhf_d, vsq_orig);
        }

        if (!_mm256_testz_si256(vbad, vbad)) {
            return -1;
        }
        sq_orig = _mm512_reduce_add_pd(vsq_orig);

        if (i < n) {
            double tx0[8], ty0[8], ty1[8];
            _mm512_storeu_pd(tx0, vx0_prev);
            _mm512_storeu_pd(ty0, vy0_prev);
            _mm512_storeu_pd(ty1, vy1_prev);

            double x0_m1 = tx0[7], x0_m2 = tx0[6];
            double y0_m1 = ty0[7], y0_m2 = ty0[6];
            double y1_m1 = ty1[7], y1_m2 = ty1[6];
            const double p1_0 = -a1_0, p2_0 = -a2_0;
            const double p1_1 = -a1_1, p2_1 = -a2_1;

            for (; i < n; ++i) {
                float af = audio[i];
                if (!isfinite(af)) return -1;
                double x0 = (double)af;
                double y0 = b0_0 * x0 + b1_0 * x0_m1 + b2_0 * x0_m2 + p1_0 * y0_m1 + p2_0 * y0_m2;
                double y1 = b0_1 * y0 + b1_1 * y0_m1 + b2_1 * y0_m2 + p1_1 * y1_m1 + p2_1 * y1_m2;
                x0_m2 = x0_m1; x0_m1 = x0;
                y0_m2 = y0_m1; y0_m1 = y0;
                y1_m2 = y1_m1; y1_m1 = y1;

                float hf = (float)y1;
                band[i] = hf;
                double hd = (double)hf;
                sq_orig += hd * hd;
            }
        }
    } else {
        /* Exact scalar DF-II Transposed fallback for small n or unusual poles */
        double z0_0 = 0.0, z1_0 = 0.0;
        double z0_1 = 0.0, z1_1 = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            float af = audio[i];
            if (!isfinite(af)) return -1;
            double x = (double)af;
            double y0 = b0_0 * x + z0_0;
            z0_0 = b1_0 * x - a1_0 * y0 + z1_0;
            z1_0 = b2_0 * x - a2_0 * y0;

            double y1 = b0_1 * y0 + z0_1;
            z0_1 = b1_1 * y0 - a1_1 * y1 + z1_1;
            z1_1 = b2_1 * y0 - a2_1 * y1;

            float hf = (float)y1;
            band[i] = hf;
            double hd = (double)hf;
            sq_orig += hd * hd;
        }
    }

    /* All guards and audio finiteness checks have now passed! Safe to write out_audio. */

    /* 3. Stage 2: Allocation-Free 16-wide AVX-512 Square LFO Sum */
    const float step = (float)(2.0 * lfo_freq / (double)sample_rate);
    int64_t ones_count = 0;
    {
        const __m512 vstep = _mm512_set1_ps(step);
        const __m512 v16 = _mm512_set1_ps(16.0f);
        const __m512i vone = _mm512_set1_epi32(1);
        __m512 vi = _mm512_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
                                   8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f);
        __m512i vacc = _mm512_setzero_si512();
        int32_t i = 0;
        for (; i <= n - 16; i += 16) {
            __m512 prod = _mm512_mul_ps(vi, vstep);
            __m512i bits = _mm512_and_si512(_mm512_cvttps_epi32(prod), vone);
            vacc = _mm512_add_epi32(vacc, bits);
            vi = _mm512_add_ps(vi, v16);
        }
        ones_count = (int64_t)_mm512_reduce_add_epi32(vacc);
        for (; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            ones_count += bit;
        }
    }

    const double sum_lfo = (double)((int64_t)n - 2 * ones_count);
    const double mean_lfo = sum_lfo / (double)n;
    const double exp_arg = strength * (100.0 / 1200.0);
    const double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));
    const double max_idx = (double)(n - 1);
    const double lfo0 = 1.0;

    /* 4. Stage 3: Fused Drift Integration + 20Hz HP (hp2_sos) + Clamped Gather + sq_new */
    double sq_new = 0.0;
    const int hp2_stable = (isfinite(hb0) && isfinite(hb1) && isfinite(hb2) &&
                            isfinite(ha1) && isfinite(ha2) &&
                            fabs(ha1) <= 2.1 && fabs(ha2) <= 1.1);

    if (n > 100 && hp2_stable) {
        BiquadBlock8 sh;
        biquad_block8_init(&sh, hb0, hb1, hb2, ha1, ha2);

        const __m512d vzero = _mm512_setzero_pd();
        const __m512i vidx6 = _mm512_set1_epi64(6);
        const __m512i vidx7 = _mm512_set1_epi64(7);

        const __m256 vstep8 = _mm256_set1_ps(step);
        const __m256 v8_f = _mm256_set1_ps(8.0f);
        const __m256i vi_one = _mm256_set1_epi32(1);
        const __m256i vi_two = _mm256_set1_epi32(2);
        const __m256i vi_n_minus_1 = _mm256_set1_epi32(n - 1);

        const __m512d v8_d = _mm512_set1_pd(8.0);
        const __m512d vlfo0 = _mm512_set1_pd(lfo0);
        const __m512d vneg_mean = _mm512_set1_pd(-mean_lfo);
        const __m512d vhalf_diff = _mm512_set1_pd(half_diff);
        const __m512d vmax_idx = _mm512_set1_pd(max_idx);

        __m256 vi_f = _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
        __m512d vi_d = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        __m512d vrunning_sum = vzero;
        __m512d vraw_prev = vzero;
        __m512d vdrift_prev = vzero;
        __m512d vsq_new = vzero;

        int32_t i = 0;
        for (; i <= n - 8; i += 8) {
            /* Square LFO 8 samples -> exact +1 / -1 in f64 */
            __m256i bits = _mm256_and_si256(_mm256_cvttps_epi32(_mm256_mul_ps(vi_f, vstep8)), vi_one);
            __m256i lfo_i32 = _mm256_sub_epi32(vi_one, _mm256_mullo_epi32(bits, vi_two));
            __m512d vlfo = _mm512_cvtepi32_pd(lfo_i32);

            /* 8-wide inclusive prefix sum for cumsum */
            __m512d s1 = _mm512_add_pd(vlfo, alignr_pd_7(vlfo, vzero));
            __m512d s2 = _mm512_add_pd(s1,   alignr_pd_6(s1,   vzero));
            __m512d s4 = _mm512_add_pd(s2,   alignr_pd_4(s2,   vzero));
            __m512d vcumsum = _mm512_add_pd(s4, vrunning_sum);
            vrunning_sum = _mm512_permutexvar_pd(vidx7, vcumsum);

            /* Zero-mean raw drift */
            __m512d vd = _mm512_sub_pd(vcumsum, vlfo0);
            vd = _mm512_fmadd_pd(vi_d, vneg_mean, vd);
            __m512d vraw = _mm512_mul_pd(vd, vhalf_diff);

            /* 20Hz 2nd-order HP filter (hp2_sos) */
            __m512d vdrift = biquad_block8_step(&sh, vraw, vraw_prev, vdrift_prev, vzero, vidx6, vidx7);
            vraw_prev = vraw;
            vdrift_prev = vdrift;

            /* Clamped fractional gather from band[] */
            __m512d vidx = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(vi_d, vdrift), vzero), vmax_idx);
            __m256i vi0 = _mm512_cvttpd_epi32(vidx);
            __m512d vi0_d = _mm512_cvtepi32_pd(vi0);
            __m256 vfrac = _mm512_cvtpd_ps(_mm512_sub_pd(vidx, vi0_d));
            __m256i vi1 = _mm256_min_epi32(_mm256_add_epi32(vi0, vi_one), vi_n_minus_1);

            __m256 vb0 = _mm256_i32gather_ps(band, vi0, 4);
            __m256 vb1 = _mm256_i32gather_ps(band, vi1, 4);
            __m256 vmod = _mm256_fmadd_ps(_mm256_sub_ps(vb1, vb0), vfrac, vb0);

            _mm256_storeu_ps(mod_buf + i, vmod);

            __m512d vmod_d = _mm512_cvtps_pd(vmod);
            vsq_new = _mm512_fmadd_pd(vmod_d, vmod_d, vsq_new);

            vi_f = _mm256_add_ps(vi_f, v8_f);
            vi_d = _mm512_add_pd(vi_d, v8_d);
        }

        sq_new = _mm512_reduce_add_pd(vsq_new);

        if (i < n) {
            double traw[8], tdrift[8], tsum[8];
            _mm512_storeu_pd(traw, vraw_prev);
            _mm512_storeu_pd(tdrift, vdrift_prev);
            _mm512_storeu_pd(tsum, vrunning_sum);

            double cumsum = tsum[7];
            double rx_m1 = traw[7], rx_m2 = traw[6];
            double dy_m1 = tdrift[7], dy_m2 = tdrift[6];
            const double hp1 = -ha1, hp2 = -ha2;

            for (; i < n; ++i) {
                int32_t bit = ((int32_t)((float)i * step)) & 1;
                double lv = 1.0 - 2.0 * (double)bit;
                cumsum += lv;
                double raw = (cumsum - lfo0 - (double)i * mean_lfo) * half_diff;
                double dr = hb0 * raw + hb1 * rx_m1 + hb2 * rx_m2 + hp1 * dy_m1 + hp2 * dy_m2;
                rx_m2 = rx_m1; rx_m1 = raw;
                dy_m2 = dy_m1; dy_m1 = dr;

                double idx = (double)i + dr;
                if (!(idx >= 0.0)) idx = 0.0;
                else if (idx > max_idx) idx = max_idx;
                int32_t i0 = (int32_t)idx;
                float frac = (float)(idx - (double)i0);
                int32_t i1 = (i0 + 1 < n) ? (i0 + 1) : (n - 1);
                float b0 = band[i0];
                float mv = b0 + (band[i1] - b0) * frac;
                mod_buf[i] = mv;
                double md = (double)mv;
                sq_new += md * md;
            }
        }
    } else {
        /* Scalar path for n <= 100 (no hp2_sos) or unusual hp2_sos poles */
        double cumsum = 0.0;
        double hz0 = 0.0, hz1 = 0.0;
        const int apply_hp2 = (n > 100);
        for (int32_t i = 0; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            double lv = 1.0 - 2.0 * (double)bit;
            cumsum += lv;
            double dr = (cumsum - lfo0 - (double)i * mean_lfo) * half_diff;
            if (apply_hp2) {
                double y = hb0 * dr + hz0;
                hz0 = hb1 * dr - ha1 * y + hz1;
                hz1 = hb2 * dr - ha2 * y;
                dr = y;
            }
            double idx = (double)i + dr;
            if (!(idx >= 0.0)) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            int32_t i1 = (i0 + 1 < n) ? (i0 + 1) : (n - 1);
            float b0 = band[i0];
            float mv = b0 + (band[i1] - b0) * frac;
            mod_buf[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
    }

    /* 5. Stage 4: Fused Complement + RMS-Scaled Mix in 16-wide AVX-512 FMA */
    const double rms_orig = sqrt(sq_orig / (double)n);
    const double rms_new = sqrt(sq_new / (double)n);

    if (rms_new > 1e-10) {
        const float scale = (float)(rms_orig / rms_new);
        const __m512 vscale = _mm512_set1_ps(scale);
        int32_t i = 0;
        for (; i <= n - 32; i += 32) {
            __m512 va0 = _mm512_loadu_ps(audio + i);
            __m512 vb0 = _mm512_loadu_ps(band + i);
            __m512 vm0 = _mm512_loadu_ps(mod_buf + i);
            __m512 va1 = _mm512_loadu_ps(audio + i + 16);
            __m512 vb1 = _mm512_loadu_ps(band + i + 16);
            __m512 vm1 = _mm512_loadu_ps(mod_buf + i + 16);

            __m512 vc0 = _mm512_sub_ps(va0, vb0);
            __m512 vc1 = _mm512_sub_ps(va1, vb1);
            _mm512_storeu_ps(out_audio + i,      _mm512_fmadd_ps(vm0, vscale, vc0));
            _mm512_storeu_ps(out_audio + i + 16, _mm512_fmadd_ps(vm1, vscale, vc1));
        }
        for (; i <= n - 16; i += 16) {
            __m512 va = _mm512_loadu_ps(audio + i);
            __m512 vb = _mm512_loadu_ps(band + i);
            __m512 vm = _mm512_loadu_ps(mod_buf + i);
            _mm512_storeu_ps(out_audio + i, _mm512_fmadd_ps(vm, vscale, _mm512_sub_ps(va, vb)));
        }
        for (; i < n; ++i) {
            out_audio[i] = (audio[i] - band[i]) + mod_buf[i] * scale;
        }
    } else {
        int32_t i = 0;
        for (; i <= n - 16; i += 16) {
            __m512 va = _mm512_loadu_ps(audio + i);
            __m512 vb = _mm512_loadu_ps(band + i);
            __m512 vm = _mm512_loadu_ps(mod_buf + i);
            _mm512_storeu_ps(out_audio + i, _mm512_add_ps(_mm512_sub_ps(va, vb), vm));
        }
        for (; i < n; ++i) {
            out_audio[i] = (audio[i] - band[i]) + mod_buf[i];
        }
    }

    return 0;
}