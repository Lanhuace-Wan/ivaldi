#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

typedef struct __attribute__((aligned(64))) {
    __m256d p0;
    __m256d p1;
    __m256d H0;
    __m256d H1;
    __m256d H2;
    __m256d H3;
    __m256d G02;
    __m256d G13;
    double m00_4, m01_4, m10_4, m11_4;
    double b0, b1, b2, a1, a2;
    int fast_ok;
} Biquad4;

static inline void biquad4_init(Biquad4* q, const double* sos) {
    double inv_a0 = 1.0 / sos[3];
    double b0 = sos[0] * inv_a0;
    double b1 = sos[1] * inv_a0;
    double b2 = sos[2] * inv_a0;
    double a1 = sos[4] * inv_a0;
    double a2 = sos[5] * inv_a0;

    q->b0 = b0;
    q->b1 = b1;
    q->b2 = b2;
    q->a1 = a1;
    q->a2 = a2;

    if (!(isfinite(b0) && isfinite(b1) && isfinite(b2) && isfinite(a1) && isfinite(a2) &&
          fabs(a1) <= 4.0 && fabs(a2) <= 4.0 &&
          fabs(b0) <= 1e6 && fabs(b1) <= 1e6 && fabs(b2) <= 1e6)) {
        q->fast_ok = 0;
        return;
    }

    double c1 = b1 - a1 * b0;
    double c2 = b2 - a2 * b0;

    double m00[5], m01[5], m10[5], m11[5];
    m00[0] = 1.0; m01[0] = 0.0;
    m10[0] = 0.0; m11[0] = 1.0;
    for (int k = 0; k < 4; ++k) {
        m00[k + 1] = -a1 * m00[k] + m10[k];
        m01[k + 1] = -a1 * m01[k] + m11[k];
        m10[k + 1] = -a2 * m00[k];
        m11[k + 1] = -a2 * m01[k];
    }

    double g0[4], g1[4];
    g0[0] = c1; g1[0] = c2;
    for (int k = 0; k < 3; ++k) {
        g0[k + 1] = -a1 * g0[k] + g1[k];
        g1[k + 1] = -a2 * g0[k];
    }

    q->p0  = _mm256_setr_pd(m00[0], m00[1], m00[2], m00[3]);
    q->p1  = _mm256_setr_pd(m01[0], m01[1], m01[2], m01[3]);
    q->H0  = _mm256_setr_pd(b0,     g0[0],  g0[1],  g0[2]);
    q->H1  = _mm256_setr_pd(0.0,    b0,     g0[0],  g0[1]);
    q->H2  = _mm256_setr_pd(0.0,    0.0,    b0,     g0[0]);
    q->H3  = _mm256_setr_pd(0.0,    0.0,    0.0,    b0);
    q->G02 = _mm256_setr_pd(g0[3],  g1[3],  g0[1],  g1[1]);
    q->G13 = _mm256_setr_pd(g0[2],  g1[2],  g0[0],  g1[0]);
    q->m00_4 = m00[4];
    q->m01_4 = m01[4];
    q->m10_4 = m10[4];
    q->m11_4 = m11[4];
    q->fast_ok = 1;
}

static inline __m256d biquad4_step(const Biquad4* q, __m256d vx, double* pz0, double* pz1) {
    double z0 = *pz0;
    double z1 = *pz1;

    __m256d bx0 = _mm256_permute4x64_pd(vx, 0x00);
    __m256d bx1 = _mm256_permute4x64_pd(vx, 0x55);
    __m256d bx2 = _mm256_permute4x64_pd(vx, 0xAA);
    __m256d bx3 = _mm256_permute4x64_pd(vx, 0xFF);

    __m256d t01 = _mm256_fmadd_pd(q->H0, bx0, _mm256_mul_pd(q->H1, bx1));
    __m256d t23 = _mm256_fmadd_pd(q->H2, bx2, _mm256_mul_pd(q->H3, bx3));
    __m256d vy_fir = _mm256_add_pd(t01, t23);

    __m256d vy = _mm256_fmadd_pd(q->p0, _mm256_set1_pd(z0),
                 _mm256_fmadd_pd(q->p1, _mm256_set1_pd(z1), vy_fir));

    __m256d vx02 = _mm256_unpacklo_pd(vx, vx);
    __m256d vx13 = _mm256_unpackhi_pd(vx, vx);
    __m256d vu_pair = _mm256_fmadd_pd(q->G02, vx02, _mm256_mul_pd(q->G13, vx13));
    __m128d vu = _mm_add_pd(_mm256_castpd256_pd128(vu_pair),
                            _mm256_extractf128_pd(vu_pair, 1));
    double u0 = _mm_cvtsd_f64(vu);
    double u1 = _mm_cvtsd_f64(_mm_unpackhi_pd(vu, vu));

    double nz0 = fma(q->m00_4, z0, fma(q->m01_4, z1, u0));
    double nz1 = fma(q->m10_4, z0, fma(q->m11_4, z1, u1));
    *pz0 = nz0;
    *pz1 = nz1;

    return vy;
}

static inline double biquad1_step(const Biquad4* q, double x, double* pz0, double* pz1) {
    double z0 = *pz0;
    double z1 = *pz1;
    double y = q->b0 * x + z0;
    *pz0 = q->b1 * x - q->a1 * y + z1;
    *pz1 = q->b2 * x - q->a2 * y;
    return y;
}

static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}

static inline int64_t hsum512_epi32(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i s256 = _mm256_add_epi32(lo, hi);
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256),
                                 _mm256_extracti128_si256(s256, 1));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    return (int64_t)_mm_cvtsi128_si32(s128);
}

static inline int check_all_finite_f32(const float* audio, int32_t n) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __mmask16 bad0 = 0, bad1 = 0, bad2 = 0, bad3 = 0;
    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i a0 = _mm512_castps_si512(_mm512_loadu_ps(audio + i));
        __m512i a1 = _mm512_castps_si512(_mm512_loadu_ps(audio + i + 16));
        __m512i a2 = _mm512_castps_si512(_mm512_loadu_ps(audio + i + 32));
        __m512i a3 = _mm512_castps_si512(_mm512_loadu_ps(audio + i + 48));
        bad0 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a0, exp_mask), exp_mask);
        bad1 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a1, exp_mask), exp_mask);
        bad2 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a2, exp_mask), exp_mask);
        bad3 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a3, exp_mask), exp_mask);
    }
    __mmask16 bad = bad0 | bad1 | bad2 | bad3;
    for (; i + 16 <= n; i += 16) {
        __m512i a0 = _mm512_castps_si512(_mm512_loadu_ps(audio + i));
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a0, exp_mask), exp_mask);
    }
    if (bad != 0) return 0;
    for (; i < n; ++i) {
        if (!isfinite(audio[i])) return 0;
    }
    return 1;
}

static float g_band_static[65536 + 16] __attribute__((aligned(64)));
static void* g_band_raw = NULL;
static float* g_band_dyn = NULL;
static int32_t g_band_cap = 0;

static void* g_mod_raw = NULL;
static float* g_mod_dyn = NULL;
static int32_t g_mod_cap = 0;

static inline float* get_band_scratch(int32_t n) {
    if (n <= 65536) return g_band_static;
    if (n > g_band_cap) {
        size_t bytes = ((size_t)n + 16u) * sizeof(float) + 64u;
        void* raw = malloc(bytes);
        if (!raw) return NULL;
        free(g_band_raw);
        g_band_raw = raw;
        g_band_dyn = (float*)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
        g_band_cap = n;
    }
    return g_band_dyn;
}

static inline float* get_mod_scratch(int32_t n) {
    if (n > g_mod_cap) {
        size_t bytes = ((size_t)n + 16u) * sizeof(float) + 64u;
        void* raw = malloc(bytes);
        if (!raw) return NULL;
        free(g_mod_raw);
        g_mod_raw = raw;
        g_mod_dyn = (float*)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
        g_mod_cap = n;
    }
    return g_mod_dyn;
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
    if (n < 0 || n > 2000000) return -1;
    if (sample_rate < 8000 || sample_rate > 192000) return -1;
    if (!isfinite(lfo_freq) || lfo_freq < 1.0 || lfo_freq > 1000.0) return -1;
    if (!isfinite(strength) || strength < 0.0 || strength > 2.0) return -1;
    if (hp4_sos == NULL || hp2_sos == NULL) return -1;
    if (n > 0 && (audio == NULL || out_audio == NULL)) return -1;

    for (int k = 0; k < 12; ++k) {
        if (!isfinite(hp4_sos[k])) return -1;
    }
    for (int k = 0; k < 6; ++k) {
        if (!isfinite(hp2_sos[k])) return -1;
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

    float step_f32 = (float)(2.0 * lfo_freq / (double)sample_rate);

    /* Pass 0: Fused 4x-unrolled AVX-512 finite validation + exact square LFO bit sum */
    int64_t sum_bits = 0;
    {
        const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
        const __m512i vone = _mm512_set1_epi32(1);
        const __m512i v64 = _mm512_set1_epi32(64);
        const __m512 vstep = _mm512_set1_ps(step_f32);

        __m512i vi0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512i vi1 = _mm512_add_epi32(vi0, _mm512_set1_epi32(16));
        __m512i vi2 = _mm512_add_epi32(vi0, _mm512_set1_epi32(32));
        __m512i vi3 = _mm512_add_epi32(vi0, _mm512_set1_epi32(48));

        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();

        __mmask16 bad0 = 0, bad1 = 0, bad2 = 0, bad3 = 0;
        int32_t i = 0;
        for (; i + 64 <= n; i += 64) {
            __m512i a0 = _mm512_castps_si512(_mm512_loadu_ps(audio + i));
            __m512i a1 = _mm512_castps_si512(_mm512_loadu_ps(audio + i + 16));
            __m512i a2 = _mm512_castps_si512(_mm512_loadu_ps(audio + i + 32));
            __m512i a3 = _mm512_castps_si512(_mm512_loadu_ps(audio + i + 48));

            bad0 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a0, exp_mask), exp_mask);
            bad1 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a1, exp_mask), exp_mask);
            bad2 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a2, exp_mask), exp_mask);
            bad3 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a3, exp_mask), exp_mask);

            __m512i b0 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi0), vstep)), vone);
            __m512i b1 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi1), vstep)), vone);
            __m512i b2 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi2), vstep)), vone);
            __m512i b3 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi3), vstep)), vone);

            acc0 = _mm512_add_epi32(acc0, b0);
            acc1 = _mm512_add_epi32(acc1, b1);
            acc2 = _mm512_add_epi32(acc2, b2);
            acc3 = _mm512_add_epi32(acc3, b3);

            vi0 = _mm512_add_epi32(vi0, v64);
            vi1 = _mm512_add_epi32(vi1, v64);
            vi2 = _mm512_add_epi32(vi2, v64);
            vi3 = _mm512_add_epi32(vi3, v64);
        }

        __mmask16 bad = bad0 | bad1 | bad2 | bad3;
        __m512i acc = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
        const __m512i v16 = _mm512_set1_epi32(16);

        for (; i + 16 <= n; i += 16) {
            __m512i a0 = _mm512_castps_si512(_mm512_loadu_ps(audio + i));
            bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(a0, exp_mask), exp_mask);
            __m512i b0 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi0), vstep)), vone);
            acc = _mm512_add_epi32(acc, b0);
            vi0 = _mm512_add_epi32(vi0, v16);
        }

        if (bad != 0) return -1;
        sum_bits = hsum512_epi32(acc);

        for (; i < n; ++i) {
            if (!isfinite(audio[i])) return -1;
            int32_t bit = ((int32_t)((float)i * step_f32)) & 1;
            sum_bits += (int64_t)bit;
        }
    }

    float* band = get_band_scratch(n);
    if (!band) return -1;

    float* mod_dst = (out_audio != audio) ? out_audio : get_mod_scratch(n);
    if (!mod_dst) return -1;

    Biquad4 hp4_s0, hp4_s1, hp2_s0;
    biquad4_init(&hp4_s0, hp4_sos);
    biquad4_init(&hp4_s1, hp4_sos + 6);
    biquad4_init(&hp2_s0, hp2_sos);

    /* Pass 1: 4th-Order Highpass Split (K=4 Block State-Space Cascade) + f64 sq_orig */
    double sq_orig = 0.0;
    {
        double z0_0 = 0.0, z1_0 = 0.0;
        double z0_1 = 0.0, z1_1 = 0.0;
        int32_t i = 0;

        if (hp4_s0.fast_ok && hp4_s1.fast_ok) {
            __m256d vsq = _mm256_setzero_pd();
            for (; i + 4 <= n; i += 4) {
                __m256d vx = _mm256_cvtps_pd(_mm_loadu_ps(audio + i));
                __m256d vy0 = biquad4_step(&hp4_s0, vx, &z0_0, &z1_0);
                __m256d vy1 = biquad4_step(&hp4_s1, vy0, &z0_1, &z1_1);
                __m128 vb = _mm256_cvtpd_ps(vy1);
                _mm_store_ps(band + i, vb);
                __m256d vbd = _mm256_cvtps_pd(vb);
                vsq = _mm256_fmadd_pd(vbd, vbd, vsq);
            }
            sq_orig = hsum256_pd(vsq);
        }

        for (; i < n; ++i) {
            double y0 = biquad1_step(&hp4_s0, (double)audio[i], &z0_0, &z1_0);
            double y1 = biquad1_step(&hp4_s1, y0, &z0_1, &z1_1);
            float hf = (float)y1;
            band[i] = hf;
            double bd = (double)hf;
            sq_orig += bd * bd;
        }
        /* Pad 1 extra element so band[i0 + 1] == band[min(i0 + 1, n - 1)] branchlessly */
        band[n] = band[n - 1];
    }

    /* Pass 2: Fused LFO + Zero-Mean Drift + HP2 (K=4 Block State-Space) + 64-bit Pair Gather + sq_new */
    double sum_lfo = (double)((int64_t)n - 2 * sum_bits);
    double mean_lfo = sum_lfo / (double)n;
    double exp_arg = (strength * 100.0) / 1200.0;
    double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));
    double lfo0 = 1.0;
    double max_idx = (double)(n - 1);
    int use_hp2 = (n > 100);

    double sq_new = 0.0;
    {
        double z0_2 = 0.0, z1_2 = 0.0;
        double cumsum = 0.0;
        int32_t i = 0;

        if (!use_hp2 || hp2_s0.fast_ok) {
            const __m128 vstep_128 = _mm_set1_ps(step_f32);
            const __m128i vone_128 = _mm_set1_epi32(1);
            const __m128i v4_128 = _mm_set1_epi32(4);
            const __m256d vzero_d = _mm256_setzero_pd();
            const __m256d vone_d = _mm256_set1_pd(1.0);
            const __m256d vtwo_d = _mm256_set1_pd(2.0);
            const __m256d vlfo0_d = _mm256_set1_pd(lfo0);
            const __m256d vmean_d = _mm256_set1_pd(mean_lfo);
            const __m256d vhalf_d = _mm256_set1_pd(half_diff);
            const __m256d vmax_idx_d = _mm256_set1_pd(max_idx);

            __m128i vi = _mm_setr_epi32(0, 1, 2, 3);
            __m256d vcumsum = _mm256_setzero_pd();
            __m256d vsq = _mm256_setzero_pd();

            for (; i + 4 <= n; i += 4) {
                __m128 vf = _mm_cvtepi32_ps(vi);
                __m128i vbit = _mm_and_si128(_mm_cvttps_epi32(_mm_mul_ps(vf, vstep_128)), vone_128);
                __m256d vlfo = _mm256_fnmadd_pd(vtwo_d, _mm256_cvtepi32_pd(vbit), vone_d);

                /* 4-lane prefix sum of vlfo */
                __m256d t1 = _mm256_unpacklo_pd(vzero_d, vlfo);
                __m256d p1 = _mm256_add_pd(vlfo, t1);
                __m256d t2 = _mm256_blend_pd(vzero_d, _mm256_permute4x64_pd(p1, 0x55), 0xC);
                __m256d vcum = _mm256_add_pd(_mm256_add_pd(p1, t2), vcumsum);
                vcumsum = _mm256_permute4x64_pd(vcum, 0xFF);

                __m256d vi_d = _mm256_cvtepi32_pd(vi);
                __m256d vd = _mm256_fnmadd_pd(vi_d, vmean_d, _mm256_sub_pd(vcum, vlfo0_d));
                __m256d vdrift = _mm256_mul_pd(vd, vhalf_d);

                if (use_hp2) {
                    vdrift = biquad4_step(&hp2_s0, vdrift, &z0_2, &z1_2);
                }

                __m256d vidx = _mm256_min_pd(_mm256_max_pd(_mm256_add_pd(vi_d, vdrift), vzero_d), vmax_idx_d);
                __m128i vi0 = _mm256_cvttpd_epi32(vidx);
                __m128 vfrac = _mm256_cvtpd_ps(_mm256_sub_pd(vidx, _mm256_cvtepi32_pd(vi0)));

                int32_t idx0 = _mm_cvtsi128_si32(vi0);
                int32_t idx1 = _mm_extract_epi32(vi0, 1);
                int32_t idx2 = _mm_extract_epi32(vi0, 2);
                int32_t idx3 = _mm_extract_epi32(vi0, 3);

                __m128 p0 = _mm_castsi128_ps(_mm_loadu_si64(band + idx0));
                __m128 p1_b = _mm_castsi128_ps(_mm_loadu_si64(band + idx1));
                __m128 p2_b = _mm_castsi128_ps(_mm_loadu_si64(band + idx2));
                __m128 p3_b = _mm_castsi128_ps(_mm_loadu_si64(band + idx3));

                __m128 p01 = _mm_movelh_ps(p0, p1_b);
                __m128 p23 = _mm_movelh_ps(p2_b, p3_b);
                __m128 vb0 = _mm_shuffle_ps(p01, p23, _MM_SHUFFLE(2, 0, 2, 0));
                __m128 vb1 = _mm_shuffle_ps(p01, p23, _MM_SHUFFLE(3, 1, 3, 1));

                __m128 vmod = _mm_fmadd_ps(_mm_sub_ps(vb1, vb0), vfrac, vb0);
                _mm_storeu_ps(mod_dst + i, vmod);

                __m256d vmod_d = _mm256_cvtps_pd(vmod);
                vsq = _mm256_fmadd_pd(vmod_d, vmod_d, vsq);

                vi = _mm_add_epi32(vi, v4_128);
            }

            cumsum = _mm256_cvtsd_f64(vcumsum);
            sq_new = hsum256_pd(vsq);
        }

        for (; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step_f32)) & 1;
            double lfo_i = 1.0 - 2.0 * (double)bit;
            cumsum += lfo_i;
            double d = cumsum - lfo0 - (double)i * mean_lfo;
            double drift_i = d * half_diff;
            if (use_hp2) {
                drift_i = biquad1_step(&hp2_s0, drift_i, &z0_2, &z1_2);
            }
            double idx = (double)i + drift_i;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float b0 = band[i0];
            float b1 = band[i0 + 1];
            float mv = b0 + (b1 - b0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
    }

    /* Pass 3: 4x-unrolled AVX-512 FMA RMS Preservation + Complement Mix */
    double rms_orig = sqrt(sq_orig / (double)n);
    double rms_new = sqrt(sq_new / (double)n);
    float scale = (rms_new > 1e-10) ? (float)(rms_orig / rms_new) : 1.0f;

    {
        const __m512 vscale = _mm512_set1_ps(scale);
        int32_t i = 0;
        for (; i + 64 <= n; i += 64) {
            __m512 va0 = _mm512_loadu_ps(audio + i);
            __m512 va1 = _mm512_loadu_ps(audio + i + 16);
            __m512 va2 = _mm512_loadu_ps(audio + i + 32);
            __m512 va3 = _mm512_loadu_ps(audio + i + 48);

            __m512 vb0 = _mm512_load_ps(band + i);
            __m512 vb1 = _mm512_load_ps(band + i + 16);
            __m512 vb2 = _mm512_load_ps(band + i + 32);
            __m512 vb3 = _mm512_load_ps(band + i + 48);

            __m512 vm0 = _mm512_loadu_ps(mod_dst + i);
            __m512 vm1 = _mm512_loadu_ps(mod_dst + i + 16);
            __m512 vm2 = _mm512_loadu_ps(mod_dst + i + 32);
            __m512 vm3 = _mm512_loadu_ps(mod_dst + i + 48);

            __m512 vo0 = _mm512_fmadd_ps(vm0, vscale, _mm512_sub_ps(va0, vb0));
            __m512 vo1 = _mm512_fmadd_ps(vm1, vscale, _mm512_sub_ps(va1, vb1));
            __m512 vo2 = _mm512_fmadd_ps(vm2, vscale, _mm512_sub_ps(va2, vb2));
            __m512 vo3 = _mm512_fmadd_ps(vm3, vscale, _mm512_sub_ps(va3, vb3));

            _mm512_storeu_ps(out_audio + i, vo0);
            _mm512_storeu_ps(out_audio + i + 16, vo1);
            _mm512_storeu_ps(out_audio + i + 32, vo2);
            _mm512_storeu_ps(out_audio + i + 48, vo3);
        }
        for (; i + 16 <= n; i += 16) {
            __m512 va0 = _mm512_loadu_ps(audio + i);
            __m512 vb0 = _mm512_load_ps(band + i);
            __m512 vm0 = _mm512_loadu_ps(mod_dst + i);
            _mm512_storeu_ps(out_audio + i, _mm512_fmadd_ps(vm0, vscale, _mm512_sub_ps(va0, vb0)));
        }
        for (; i < n; ++i) {
            out_audio[i] = (audio[i] - band[i]) + mod_dst[i] * scale;
        }
    }

    return 0;
}