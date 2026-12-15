#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    __m512d H[8];
    __m512d P;
    __m512d Q;
    __m128d C[8];
    __m128d M0; /* [p8, r8] */
    __m128d M1; /* [q8, t8] */
    double b0, b1, b2, a1, a2;
    int fast;
} Biquad8;

static inline void biquad8_init(Biquad8* bq, const double* sos) {
    double inv_a0 = 1.0 / sos[3];
    double b0 = sos[0] * inv_a0;
    double b1 = sos[1] * inv_a0;
    double b2 = sos[2] * inv_a0;
    double a1 = sos[4] * inv_a0;
    double a2 = sos[5] * inv_a0;
    bq->b0 = b0;
    bq->b1 = b1;
    bq->b2 = b2;
    bq->a1 = a1;
    bq->a2 = a2;

    if (!isfinite(b0) || !isfinite(b1) || !isfinite(b2) ||
        !isfinite(a1) || !isfinite(a2) ||
        fabs(a1) > 4.0 || fabs(a2) > 4.0 ||
        fabs(b0) > 1e6 || fabs(b1) > 1e6 || fabs(b2) > 1e6) {
        bq->fast = 0;
        return;
    }
    bq->fast = 1;

    double p[8], q[8], h[8];
    double s1_imp[9], s2_imp[9];
    double tz1, tz2;

    /* Basis 1: (z1, z2) = (1, 0), x = 0 */
    tz1 = 1.0;
    tz2 = 0.0;
    for (int m = 0; m < 8; ++m) {
        p[m] = tz1;
        double ny = tz1;
        tz1 = -a1 * ny + tz2;
        tz2 = -a2 * ny;
    }
    double p8 = tz1, r8 = tz2;

    /* Basis 2: (z1, z2) = (0, 1), x = 0 */
    tz1 = 0.0;
    tz2 = 1.0;
    for (int m = 0; m < 8; ++m) {
        q[m] = tz1;
        double ny = tz1;
        tz1 = -a1 * ny + tz2;
        tz2 = -a2 * ny;
    }
    double q8 = tz1, t8 = tz2;

    /* Impulse response: (z1, z2) = (0, 0), x[0] = 1, x[1..7] = 0 */
    tz1 = 0.0;
    tz2 = 0.0;
    for (int m = 0; m < 8; ++m) {
        double xm = (m == 0) ? 1.0 : 0.0;
        double ny = b0 * xm + tz1;
        h[m] = ny;
        tz1 = b1 * xm - a1 * ny + tz2;
        tz2 = b2 * xm - a2 * ny;
        s1_imp[m + 1] = tz1;
        s2_imp[m + 1] = tz2;
    }

    bq->P = _mm512_loadu_pd(p);
    bq->Q = _mm512_loadu_pd(q);
    bq->M0 = _mm_set_pd(r8, p8);
    bq->M1 = _mm_set_pd(t8, q8);

    for (int j = 0; j < 8; ++j) {
        double hj[8];
        for (int m = 0; m < 8; ++m) {
            hj[m] = (m >= j) ? h[m - j] : 0.0;
        }
        bq->H[j] = _mm512_loadu_pd(hj);
        bq->C[j] = _mm_set_pd(s2_imp[8 - j], s1_imp[8 - j]);
    }
}

static inline __m512d biquad8_step(const Biquad8* bq, const double xbuf[8], __m128d* state) {
    __m128d s = *state;

    __m512d y0 = _mm512_mul_pd(_mm512_set1_pd(xbuf[0]), bq->H[0]);
    __m512d y1 = _mm512_mul_pd(_mm512_set1_pd(xbuf[1]), bq->H[1]);
    y0 = _mm512_fmadd_pd(_mm512_set1_pd(xbuf[2]), bq->H[2], y0);
    y1 = _mm512_fmadd_pd(_mm512_set1_pd(xbuf[3]), bq->H[3], y1);
    y0 = _mm512_fmadd_pd(_mm512_set1_pd(xbuf[4]), bq->H[4], y0);
    y1 = _mm512_fmadd_pd(_mm512_set1_pd(xbuf[5]), bq->H[5], y1);
    y0 = _mm512_fmadd_pd(_mm512_set1_pd(xbuf[6]), bq->H[6], y0);
    y1 = _mm512_fmadd_pd(_mm512_set1_pd(xbuf[7]), bq->H[7], y1);
    __m512d y_zsr = _mm512_add_pd(y0, y1);

    double z1 = _mm_cvtsd_f64(s);
    double z2 = _mm_cvtsd_f64(_mm_unpackhi_pd(s, s));
    __m512d y = _mm512_fmadd_pd(
        _mm512_set1_pd(z1), bq->P,
        _mm512_fmadd_pd(_mm512_set1_pd(z2), bq->Q, y_zsr)
    );

    __m128d c0 = _mm_mul_pd(_mm_set1_pd(xbuf[0]), bq->C[0]);
    __m128d c1 = _mm_mul_pd(_mm_set1_pd(xbuf[1]), bq->C[1]);
    c0 = _mm_fmadd_pd(_mm_set1_pd(xbuf[2]), bq->C[2], c0);
    c1 = _mm_fmadd_pd(_mm_set1_pd(xbuf[3]), bq->C[3], c1);
    c0 = _mm_fmadd_pd(_mm_set1_pd(xbuf[4]), bq->C[4], c0);
    c1 = _mm_fmadd_pd(_mm_set1_pd(xbuf[5]), bq->C[5], c1);
    c0 = _mm_fmadd_pd(_mm_set1_pd(xbuf[6]), bq->C[6], c0);
    c1 = _mm_fmadd_pd(_mm_set1_pd(xbuf[7]), bq->C[7], c1);
    __m128d in_s = _mm_add_pd(c0, c1);

    __m128d vz1 = _mm_unpacklo_pd(s, s);
    __m128d vz2 = _mm_unpackhi_pd(s, s);
    *state = _mm_fmadd_pd(vz1, bq->M0, _mm_fmadd_pd(vz2, bq->M1, in_s));

    return y;
}

static inline int check_all_finite_f32(const float* buf, int32_t n) {
    int32_t i = 0;
    __m512i vexp = _mm512_set1_epi32(0x7F800000);
    for (; i + 16 <= n; i += 16) {
        __m512i bits = _mm512_castps_si512(_mm512_loadu_ps(buf + i));
        __mmask16 bad = _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, vexp), vexp);
        if (bad) return 0;
    }
    for (; i < n; ++i) {
        if (!isfinite(buf[i])) return 0;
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
    /* 1. Explicit Domain Contract & Runtime Deopt Guard */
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
    if (fabs(hp4_sos[3]) < 1e-300 || fabs(hp4_sos[9]) < 1e-300 || fabs(hp2_sos[3]) < 1e-300) {
        return -1;
    }

    if (n == 0) return 0;

    if (strength == 0.0) {
        if (!check_all_finite_f32(audio, n)) return -1;
        if (out_audio != audio) {
            memcpy(out_audio, audio, (size_t)n * sizeof(float));
        }
        return 0;
    }

    /* Allocate band[n + 1] (stack-resident for n <= 48000 to avoid heap overhead).
     * Reuse out_audio as modulated[] when out_audio != audio (safe since we only write
     * out_audio after Stage 1 finishes validating all audio[0..n-1]). */
    float stack_band[48004];
    float* heap_buf = NULL;
    float* band = NULL;
    float* modulated = NULL;
    int alias = (out_audio == audio);

    if (!alias && n <= 48000) {
        band = stack_band;
        modulated = out_audio;
    } else {
        size_t alloc_floats = alias ? ((size_t)n * 2u + 1u) : ((size_t)n + 1u);
        heap_buf = (float*)malloc(alloc_floats * sizeof(float));
        if (heap_buf == NULL) return -1;
        band = heap_buf;
        modulated = alias ? (heap_buf + (size_t)n + 1u) : out_audio;
    }

    /* =========================================================================
     * PASS 1: Validate audio[0..n-1] finite + 4th-Order Highpass (2-section SOS)
     *         -> band[0..n-1] + sq_orig (in f64)
     * ========================================================================= */
    Biquad8 hp4_s1, hp4_s2;
    biquad8_init(&hp4_s1, hp4_sos);
    biquad8_init(&hp4_s2, hp4_sos + 6);

    double sq_orig = 0.0;
    int all_audio_finite = 1;

    if (hp4_s1.fast && hp4_s2.fast) {
        __m128d st1 = _mm_setzero_pd();
        __m128d st2 = _mm_setzero_pd();
        __m512d vsq_orig = _mm512_setzero_pd();
        __m256i vexp_mask = _mm256_set1_epi32(0x7F800000);
        __m256i vany_bad = _mm256_setzero_si256();

        _Alignas(64) double xbuf[8];
        _Alignas(64) double y1buf[8];

        int32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 va = _mm256_loadu_ps(audio + i);
            __m256i vbits = _mm256_castps_si256(va);
            __m256i vbad = _mm256_cmpeq_epi32(_mm256_and_si256(vbits, vexp_mask), vexp_mask);
            vany_bad = _mm256_or_si256(vany_bad, vbad);

            __m512d vx = _mm512_cvtps_pd(va);
            _mm512_store_pd(xbuf, vx);
            __m512d vy1 = biquad8_step(&hp4_s1, xbuf, &st1);
            _mm512_store_pd(y1buf, vy1);
            __m512d vy2 = biquad8_step(&hp4_s2, y1buf, &st2);

            __m256 vband = _mm512_cvtpd_ps(vy2);
            _mm256_storeu_ps(band + i, vband);

            __m512d vband_d = _mm512_cvtps_pd(vband);
            vsq_orig = _mm512_fmadd_pd(vband_d, vband_d, vsq_orig);
        }

        if (!_mm256_testz_si256(vany_bad, vany_bad)) {
            all_audio_finite = 0;
        }
        sq_orig = _mm512_reduce_add_pd(vsq_orig);

        double z1_1 = _mm_cvtsd_f64(st1);
        double z2_1 = _mm_cvtsd_f64(_mm_unpackhi_pd(st1, st1));
        double z1_2 = _mm_cvtsd_f64(st2);
        double z2_2 = _mm_cvtsd_f64(_mm_unpackhi_pd(st2, st2));

        for (; i < n; ++i) {
            float af = audio[i];
            if (!isfinite(af)) {
                all_audio_finite = 0;
                break;
            }
            double x = (double)af;
            double y1 = hp4_s1.b0 * x + z1_1;
            z1_1 = hp4_s1.b1 * x - hp4_s1.a1 * y1 + z2_1;
            z2_1 = hp4_s1.b2 * x - hp4_s1.a2 * y1;

            double y2 = hp4_s2.b0 * y1 + z1_2;
            z1_2 = hp4_s2.b1 * y1 - hp4_s2.a1 * y2 + z2_2;
            z2_2 = hp4_s2.b2 * y1 - hp4_s2.a2 * y2;

            float hf = (float)y2;
            band[i] = hf;
            double hd = (double)hf;
            sq_orig += hd * hd;
        }
    } else {
        double z1_1 = 0.0, z2_1 = 0.0;
        double z1_2 = 0.0, z2_2 = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            float af = audio[i];
            if (!isfinite(af)) {
                all_audio_finite = 0;
                break;
            }
            double x = (double)af;
            double y1 = hp4_s1.b0 * x + z1_1;
            z1_1 = hp4_s1.b1 * x - hp4_s1.a1 * y1 + z2_1;
            z2_1 = hp4_s1.b2 * x - hp4_s1.a2 * y1;

            double y2 = hp4_s2.b0 * y1 + z1_2;
            z1_2 = hp4_s2.b1 * y1 - hp4_s2.a1 * y2 + z2_2;
            z2_2 = hp4_s2.b2 * y1 - hp4_s2.a2 * y2;

            float hf = (float)y2;
            band[i] = hf;
            double hd = (double)hf;
            sq_orig += hd * hd;
        }
    }

    if (!all_audio_finite) {
        free(heap_buf);
        return -1;
    }

    /* Padding sentinel so band[i0 + 1] == band[min(i0 + 1, n - 1)] for all i0 in [0, n-1] */
    band[n] = band[n - 1];

    /* =========================================================================
     * PASS 2: Fast AVX-512 Square LFO sum_lfo (zero memory traffic!)
     * ========================================================================= */
    float step = (float)(2.0 * lfo_freq / (double)sample_rate);
    int64_t ones_count = 0;
    {
        int32_t i = 0;
        __m512i vi = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512i v16 = _mm512_set1_epi32(16);
        __m512 vstep = _mm512_set1_ps(step);
        __m512i vone = _mm512_set1_epi32(1);
        __m512i vacc = _mm512_setzero_si512();
        for (; i + 16 <= n; i += 16) {
            __m512 vf = _mm512_cvtepi32_ps(vi);
            __m512i vbit = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(vf, vstep)), vone);
            vacc = _mm512_add_epi32(vacc, vbit);
            vi = _mm512_add_epi32(vi, v16);
        }
        ones_count = (int64_t)_mm512_reduce_add_epi32(vacc);
        for (; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            ones_count += (int64_t)bit;
        }
    }

    double sum_lfo = (double)((int64_t)n - 2 * ones_count);
    double mean_lfo = sum_lfo / (double)n;
    double exp_arg = strength * (100.0 / 1200.0);
    double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));
    double max_idx = (double)(n - 1);

    /* =========================================================================
     * PASS 3: Fused Zero-Mean Drift + 20Hz HP2 + Clamped Linear Gather + sq_new
     * ========================================================================= */
    Biquad8 hp2_bq;
    if (n > 100) {
        biquad8_init(&hp2_bq, hp2_sos);
    } else {
        hp2_bq.fast = 0;
    }

    double sq_new = 0.0;

    if (n > 100 && hp2_bq.fast) {
        __m128d st_hp2 = _mm_setzero_pd();
        __m512d vsq_new = _mm512_setzero_pd();

        __m256i vi8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i v8 = _mm256_set1_epi32(8);
        __m256i v1_8 = _mm256_set1_epi32(1);
        __m256 vstep8 = _mm256_set1_ps(step);

        __m512d vone_d = _mm512_set1_pd(1.0);
        __m512d vzero_d = _mm512_setzero_pd();
        __m512d vmax_idx_d = _mm512_set1_pd(max_idx);
        __m512d vmean_lfo = _mm512_set1_pd(mean_lfo);
        __m512d vhalf_diff = _mm512_set1_pd(half_diff);

        _Alignas(64) double drbuf[8];
        int32_t running_cumsum = 0;
        int32_t i = 0;

        for (; i + 8 <= n; i += 8) {
            /* Synthesize 8 square LFO samples in {-1, +1} */
            __m256 vf = _mm256_cvtepi32_ps(vi8);
            __m256i vbit = _mm256_and_si256(_mm256_cvttps_epi32(_mm256_mul_ps(vf, vstep8)), v1_8);
            __m256i vlfo = _mm256_sub_epi32(v1_8, _mm256_slli_epi32(vbit, 1));

            /* Exact 8-wide inclusive prefix sum in int32 */
            __m256i ps = _mm256_add_epi32(vlfo, _mm256_slli_si256(vlfo, 4));
            ps = _mm256_add_epi32(ps, _mm256_slli_si256(ps, 8));
            __m128i lo = _mm256_castsi256_si128(ps);
            __m128i s3_bcast = _mm_shuffle_epi32(lo, _MM_SHUFFLE(3, 3, 3, 3));
            __m256i carry = _mm256_set_m128i(s3_bcast, _mm_setzero_si128());
            ps = _mm256_add_epi32(ps, carry);
            __m256i vcumsum = _mm256_add_epi32(ps, _mm256_set1_epi32(running_cumsum));
            running_cumsum = _mm_extract_epi32(_mm256_extracti128_si256(vcumsum, 1), 3);

            /* raw_drift = (cumsum - 1.0 - i * mean_lfo) * half_diff */
            __m512d vi_d = _mm512_cvtepi32_pd(vi8);
            __m512d vcumsum_d = _mm512_cvtepi32_pd(vcumsum);
            __m512d vd = _mm512_fnmadd_pd(vi_d, vmean_lfo, _mm512_sub_pd(vcumsum_d, vone_d));
            __m512d vraw = _mm512_mul_pd(vd, vhalf_diff);

            /* 1-section 20Hz highpass via k=8 block biquad */
            _mm512_store_pd(drbuf, vraw);
            __m512d vdrift = biquad8_step(&hp2_bq, drbuf, &st_hp2);

            /* Clamped linear gather on band[] (using sentinel band[n] == band[n-1]) */
            __m512d vidx = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(vi_d, vdrift), vzero_d), vmax_idx_d);
            __m256i vi0 = _mm512_cvttpd_epi32(vidx);
            __m512d vfrac_d = _mm512_sub_pd(vidx, _mm512_cvtepi32_pd(vi0));
            __m256 vfrac = _mm512_cvtpd_ps(vfrac_d);

            __m256 vb0 = _mm256_i32gather_ps(band, vi0, 4);
            __m256 vb1 = _mm256_i32gather_ps(band + 1, vi0, 4);
            __m256 vmod = _mm256_fmadd_ps(_mm256_sub_ps(vb1, vb0), vfrac, vb0);

            _mm256_storeu_ps(modulated + i, vmod);

            __m512d vmod_d = _mm512_cvtps_pd(vmod);
            vsq_new = _mm512_fmadd_pd(vmod_d, vmod_d, vsq_new);

            vi8 = _mm256_add_epi32(vi8, v8);
        }

        sq_new = _mm512_reduce_add_pd(vsq_new);
        double z1 = _mm_cvtsd_f64(st_hp2);
        double z2 = _mm_cvtsd_f64(_mm_unpackhi_pd(st_hp2, st_hp2));
        double cumsum = (double)running_cumsum;

        for (; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            double lfo_i = 1.0 - 2.0 * (double)bit;
            cumsum += lfo_i;
            double raw = (cumsum - 1.0 - (double)i * mean_lfo) * half_diff;

            double drift = hp2_bq.b0 * raw + z1;
            z1 = hp2_bq.b1 * raw - hp2_bq.a1 * drift + z2;
            z2 = hp2_bq.b2 * raw - hp2_bq.a2 * drift;

            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float b0 = band[i0];
            float b1 = band[i0 + 1];
            float mv = b0 + (b1 - b0) * frac;
            modulated[i] = mv;
            double mvd = (double)mv;
            sq_new += mvd * mvd;
        }
    } else {
        double z1 = 0.0, z2 = 0.0;
        double cumsum = 0.0;
        int do_hp2 = (n > 100);
        for (int32_t i = 0; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            double lfo_i = 1.0 - 2.0 * (double)bit;
            cumsum += lfo_i;
            double raw = (cumsum - 1.0 - (double)i * mean_lfo) * half_diff;
            double drift = raw;
            if (do_hp2) {
                drift = hp2_bq.b0 * raw + z1;
                z1 = hp2_bq.b1 * raw - hp2_bq.a1 * drift + z2;
                z2 = hp2_bq.b2 * raw - hp2_bq.a2 * drift;
            }
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float b0 = band[i0];
            float b1 = band[i0 + 1];
            float mv = b0 + (b1 - b0) * frac;
            modulated[i] = mv;
            double mvd = (double)mv;
            sq_new += mvd * mvd;
        }
    }

    /* =========================================================================
     * PASS 4: Fused RMS Scale + Complement Mix (AVX-512, 16 floats/iter)
     *         out_audio[i] = (audio[i] - band[i]) + modulated[i] * scale
     * ========================================================================= */
    double rms_orig = sqrt(sq_orig / (double)n);
    double rms_new = sqrt(sq_new / (double)n);

    if (rms_new > 1e-10) {
        float scale = (float)(rms_orig / rms_new);
        __m512 vscale = _mm512_set1_ps(scale);
        int32_t i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 va = _mm512_loadu_ps(audio + i);
            __m512 vb = _mm512_loadu_ps(band + i);
            __m512 vm = _mm512_loadu_ps(modulated + i);
            __m512 vcomp = _mm512_sub_ps(va, vb);
            __m512 vout = _mm512_fmadd_ps(vm, vscale, vcomp);
            _mm512_storeu_ps(out_audio + i, vout);
        }
        for (; i < n; ++i) {
            out_audio[i] = (audio[i] - band[i]) + modulated[i] * scale;
        }
    } else {
        int32_t i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 va = _mm512_loadu_ps(audio + i);
            __m512 vb = _mm512_loadu_ps(band + i);
            __m512 vm = _mm512_loadu_ps(modulated + i);
            __m512 vout = _mm512_add_ps(_mm512_sub_ps(va, vb), vm);
            _mm512_storeu_ps(out_audio + i, vout);
        }
        for (; i < n; ++i) {
            out_audio[i] = (audio[i] - band[i]) + modulated[i];
        }
    }

    free(heap_buf);
    return 0;
}