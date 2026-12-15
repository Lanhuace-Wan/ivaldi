#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

#define SMALL_BAND_CAP 65536

static float g_band_small[SMALL_BAND_CAP] __attribute__((aligned(64)));
static float* g_band_heap = NULL;
static int32_t g_band_heap_cap = 0;

static float* g_mod_heap = NULL;
static int32_t g_mod_heap_cap = 0;

static float* get_band_buffer(int32_t n) {
    if (n <= SMALL_BAND_CAP) {
        return g_band_small;
    }
    if (n > g_band_heap_cap) {
        float* next = (float*)realloc(g_band_heap, (size_t)n * sizeof(float));
        if (!next) {
            return NULL;
        }
        g_band_heap = next;
        g_band_heap_cap = n;
    }
    return g_band_heap;
}

static float* get_mod_buffer(int32_t n) {
    if (n > g_mod_heap_cap) {
        float* next = (float*)realloc(g_mod_heap, (size_t)n * sizeof(float));
        if (!next) {
            return NULL;
        }
        g_mod_heap = next;
        g_mod_heap_cap = n;
    }
    return g_mod_heap;
}

typedef struct {
    double b0, b1, b2, a1, a2;
    double h[8];
    double p1[8] __attribute__((aligned(64)));
    double p2[8] __attribute__((aligned(64)));
    double g1[8] __attribute__((aligned(64)));
    double g2[8] __attribute__((aligned(64)));
    double a00, a01, a10, a11;
    int valid_block8;
} SosBlock8;

static void sos_block8_init(SosBlock8* s, const double* sos) {
    double inv_a0 = 1.0 / sos[3];
    double b0 = sos[0] * inv_a0;
    double b1 = sos[1] * inv_a0;
    double b2 = sos[2] * inv_a0;
    double a1 = sos[4] * inv_a0;
    double a2 = sos[5] * inv_a0;

    s->b0 = b0;
    s->b1 = b1;
    s->b2 = b2;
    s->a1 = a1;
    s->a2 = a2;

    double z1 = 0.0, z2 = 0.0;
    double z1_hist[8], z2_hist[8];
    for (int m = 0; m < 8; ++m) {
        double x = (m == 0) ? 1.0 : 0.0;
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        s->h[m] = y;
        z1_hist[m] = z1;
        z2_hist[m] = z2;
    }
    for (int j = 0; j < 8; ++j) {
        s->g1[j] = z1_hist[7 - j];
        s->g2[j] = z2_hist[7 - j];
    }

    z1 = 1.0; z2 = 0.0;
    for (int m = 0; m < 8; ++m) {
        double y = z1;
        z1 = -a1 * y + z2;
        z2 = -a2 * y;
        s->p1[m] = y;
    }
    s->a00 = z1;
    s->a10 = z2;

    z1 = 0.0; z2 = 1.0;
    for (int m = 0; m < 8; ++m) {
        double y = z1;
        z1 = -a1 * y + z2;
        z2 = -a2 * y;
        s->p2[m] = y;
    }
    s->a01 = z1;
    s->a11 = z2;

    int ok = isfinite(s->a00) && isfinite(s->a01) && isfinite(s->a10) && isfinite(s->a11) &&
             fabs(s->a00) < 1e100 && fabs(s->a01) < 1e100 &&
             fabs(s->a10) < 1e100 && fabs(s->a11) < 1e100;
    for (int m = 0; m < 8 && ok; ++m) {
        if (!isfinite(s->h[m]) || !isfinite(s->p1[m]) || !isfinite(s->p2[m]) ||
            !isfinite(s->g1[m]) || !isfinite(s->g2[m]) ||
            fabs(s->h[m]) > 1e100 || fabs(s->p1[m]) > 1e100 || fabs(s->p2[m]) > 1e100 ||
            fabs(s->g1[m]) > 1e100 || fabs(s->g2[m]) > 1e100) {
            ok = 0;
        }
    }
    s->valid_block8 = ok;
}

static inline __m128d hsum_pair_pd(__m512d v1, __m512d v2) {
    __m256d a1 = _mm256_add_pd(_mm512_castpd512_pd256(v1), _mm512_extractf64x4_pd(v1, 1));
    __m256d a2 = _mm256_add_pd(_mm512_castpd512_pd256(v2), _mm512_extractf64x4_pd(v2, 1));
    __m128d b1 = _mm_add_pd(_mm256_castpd256_pd128(a1), _mm256_extractf128_pd(a1, 1));
    __m128d b2 = _mm_add_pd(_mm256_castpd256_pd128(a2), _mm256_extractf128_pd(a2, 1));
    return _mm_hadd_pd(b1, b2);
}

static inline double hsum512_pd(__m512d v) {
    __m256d a = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
    __m128d b = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1));
    __m128d c = _mm_add_sd(b, _mm_unpackhi_pd(b, b));
    return _mm_cvtsd_f64(c);
}

static inline __m512d sos_block8_step(
    __m512d x,
    __m128d* state,
    const SosBlock8* sec,
    __m512d vp1,
    __m512d vp2,
    __m512d vg1,
    __m512d vg2,
    __m128d col0,
    __m128d col1,
    __m512i zero_i
) {
    __m128d st = *state;
    __m128d z1_dup = _mm_unpacklo_pd(st, st);
    __m128d z2_dup = _mm_unpackhi_pd(st, st);
    __m512d vz1 = _mm512_broadcastsd_pd(st);
    __m512d vz2 = _mm512_broadcastsd_pd(z2_dup);

    __m512i xi = _mm512_castpd_si512(x);
    __m512d s1 = _mm512_castsi512_pd(_mm512_alignr_epi64(xi, zero_i, 7));
    __m512d s2 = _mm512_castsi512_pd(_mm512_alignr_epi64(xi, zero_i, 6));
    __m512d s3 = _mm512_castsi512_pd(_mm512_alignr_epi64(xi, zero_i, 5));
    __m512d s4 = _mm512_castsi512_pd(_mm512_alignr_epi64(xi, zero_i, 4));
    __m512d s5 = _mm512_castsi512_pd(_mm512_alignr_epi64(xi, zero_i, 3));
    __m512d s6 = _mm512_castsi512_pd(_mm512_alignr_epi64(xi, zero_i, 2));
    __m512d s7 = _mm512_castsi512_pd(_mm512_alignr_epi64(xi, zero_i, 1));

    __m512d y0 = _mm512_fmadd_pd(vp1, vz1, _mm512_mul_pd(_mm512_set1_pd(sec->h[0]), x));
    __m512d y1 = _mm512_fmadd_pd(vp2, vz2, _mm512_mul_pd(_mm512_set1_pd(sec->h[1]), s1));
    y0 = _mm512_fmadd_pd(_mm512_set1_pd(sec->h[2]), s2, y0);
    y1 = _mm512_fmadd_pd(_mm512_set1_pd(sec->h[3]), s3, y1);
    y0 = _mm512_fmadd_pd(_mm512_set1_pd(sec->h[4]), s4, y0);
    y1 = _mm512_fmadd_pd(_mm512_set1_pd(sec->h[5]), s5, y1);
    y0 = _mm512_fmadd_pd(_mm512_set1_pd(sec->h[6]), s6, y0);
    y1 = _mm512_fmadd_pd(_mm512_set1_pd(sec->h[7]), s7, y1);

    __m128d dot_g = hsum_pair_pd(_mm512_mul_pd(vg1, x), _mm512_mul_pd(vg2, x));
    *state = _mm_fmadd_pd(z1_dup, col0, _mm_fmadd_pd(z2_dup, col1, dot_g));

    return _mm512_add_pd(y0, y1);
}

static int check_audio_finite_avx512(const float* audio, int32_t n) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    int32_t i = 0;
    __mmask16 bad = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i v0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(audio + i)), exp_mask);
        __m512i v1 = _mm512_and_si512(_mm512_loadu_si512((const void*)(audio + i + 16)), exp_mask);
        __m512i v2 = _mm512_and_si512(_mm512_loadu_si512((const void*)(audio + i + 32)), exp_mask);
        __m512i v3 = _mm512_and_si512(_mm512_loadu_si512((const void*)(audio + i + 48)), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(v0, exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(v1, exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(v2, exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(v3, exp_mask);
        if (bad) return 0;
    }
    for (; i + 16 <= n; i += 16) {
        __m512i v0 = _mm512_and_si512(_mm512_loadu_si512((const void*)(audio + i)), exp_mask);
        if (_mm512_cmpeq_epi32_mask(v0, exp_mask)) return 0;
    }
    for (; i < n; ++i) {
        if (!isfinite(audio[i])) return 0;
    }
    return 1;
}

static double compute_sum_lfo_avx512(int32_t n, float step) {
    const __m512 vstep = _mm512_set1_ps(step);
    const __m512i vone = _mm512_set1_epi32(1);
    const __m512 vinc16 = _mm512_set1_ps(16.0f);
    const __m512 vinc64 = _mm512_set1_ps(64.0f);

    __m512 vi0 = _mm512_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
                                8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f);
    __m512 vi1 = _mm512_add_ps(vi0, vinc16);
    __m512 vi2 = _mm512_add_ps(vi1, vinc16);
    __m512 vi3 = _mm512_add_ps(vi2, vinc16);

    int64_t ones = 0;
    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i c0 = _mm512_cvttps_epi32(_mm512_mul_ps(vi0, vstep));
        __m512i c1 = _mm512_cvttps_epi32(_mm512_mul_ps(vi1, vstep));
        __m512i c2 = _mm512_cvttps_epi32(_mm512_mul_ps(vi2, vstep));
        __m512i c3 = _mm512_cvttps_epi32(_mm512_mul_ps(vi3, vstep));
        __mmask16 m0 = _mm512_test_epi32_mask(c0, vone);
        __mmask16 m1 = _mm512_test_epi32_mask(c1, vone);
        __mmask16 m2 = _mm512_test_epi32_mask(c2, vone);
        __mmask16 m3 = _mm512_test_epi32_mask(c3, vone);
        ones += (int64_t)(__builtin_popcount((unsigned int)m0) +
                          __builtin_popcount((unsigned int)m1) +
                          __builtin_popcount((unsigned int)m2) +
                          __builtin_popcount((unsigned int)m3));
        vi0 = _mm512_add_ps(vi0, vinc64);
        vi1 = _mm512_add_ps(vi1, vinc64);
        vi2 = _mm512_add_ps(vi2, vinc64);
        vi3 = _mm512_add_ps(vi3, vinc64);
    }
    for (; i + 16 <= n; i += 16) {
        __m512i c0 = _mm512_cvttps_epi32(_mm512_mul_ps(vi0, vstep));
        __mmask16 m0 = _mm512_test_epi32_mask(c0, vone);
        ones += (int64_t)__builtin_popcount((unsigned int)m0);
        vi0 = _mm512_add_ps(vi0, vinc16);
    }
    for (; i < n; ++i) {
        int32_t bit = ((int32_t)((float)i * step)) & 1;
        ones += bit;
    }
    return (double)((int64_t)n - 2 * ones);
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
    /* Domain & guard checks */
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
    if (hp4_sos[3] == 0.0 || hp4_sos[9] == 0.0 || hp2_sos[3] == 0.0) return -1;

    if (n == 0) return 0;

    if (!check_audio_finite_avx512(audio, n)) return -1;

    if (strength == 0.0) {
        if (out_audio != audio) {
            memcpy(out_audio, audio, (size_t)n * sizeof(float));
        }
        return 0;
    }

    float* band = get_band_buffer(n);
    if (!band) return -1;
    float* mod_buf = (out_audio != audio) ? out_audio : get_mod_buffer(n);
    if (!mod_buf) return -1;

    /* Initialize Block-State L=8 representations for SOS filters */
    SosBlock8 hp4_s0, hp4_s1, hp2_s0;
    sos_block8_init(&hp4_s0, hp4_sos);
    sos_block8_init(&hp4_s1, hp4_sos + 6);
    sos_block8_init(&hp2_s0, hp2_sos);

    /* Stage 1: 4th-order HP split (2 cascaded DF-II Transposed SOS in f64) + sq_orig */
    double sq_orig = 0.0;
    {
        double z1_0 = 0.0, z2_0 = 0.0;
        double z1_1 = 0.0, z2_1 = 0.0;
        int32_t i = 0;

        if (hp4_s0.valid_block8 && hp4_s1.valid_block8 && n >= 8) {
            const __m512i zero_i = _mm512_setzero_si512();
            const __m512d s0_p1 = _mm512_load_pd(hp4_s0.p1);
            const __m512d s0_p2 = _mm512_load_pd(hp4_s0.p2);
            const __m512d s0_g1 = _mm512_load_pd(hp4_s0.g1);
            const __m512d s0_g2 = _mm512_load_pd(hp4_s0.g2);
            const __m128d s0_c0 = _mm_set_pd(hp4_s0.a10, hp4_s0.a00);
            const __m128d s0_c1 = _mm_set_pd(hp4_s0.a11, hp4_s0.a01);

            const __m512d s1_p1 = _mm512_load_pd(hp4_s1.p1);
            const __m512d s1_p2 = _mm512_load_pd(hp4_s1.p2);
            const __m512d s1_g1 = _mm512_load_pd(hp4_s1.g1);
            const __m512d s1_g2 = _mm512_load_pd(hp4_s1.g2);
            const __m128d s1_c0 = _mm_set_pd(hp4_s1.a10, hp4_s1.a00);
            const __m128d s1_c1 = _mm_set_pd(hp4_s1.a11, hp4_s1.a01);

            __m128d st0 = _mm_setzero_pd();
            __m128d st1 = _mm_setzero_pd();
            __m512d vsq0 = _mm512_setzero_pd();

            int32_t n8 = n & ~7;
            for (; i < n8; i += 8) {
                __m512d x = _mm512_cvtps_pd(_mm256_loadu_ps(audio + i));
                __m512d y1 = sos_block8_step(x, &st0, &hp4_s0, s0_p1, s0_p2, s0_g1, s0_g2, s0_c0, s0_c1, zero_i);
                __m512d y2 = sos_block8_step(y1, &st1, &hp4_s1, s1_p1, s1_p2, s1_g1, s1_g2, s1_c0, s1_c1, zero_i);
                __m256 hf = _mm512_cvtpd_ps(y2);
                _mm256_storeu_ps(band + i, hf);
                __m512d hfd = _mm512_cvtps_pd(hf);
                vsq0 = _mm512_fmadd_pd(hfd, hfd, vsq0);
            }

            sq_orig = hsum512_pd(vsq0);
            z1_0 = _mm_cvtsd_f64(st0);
            z2_0 = _mm_cvtsd_f64(_mm_unpackhi_pd(st0, st0));
            z1_1 = _mm_cvtsd_f64(st1);
            z2_1 = _mm_cvtsd_f64(_mm_unpackhi_pd(st1, st1));
        }

        const double b0_0 = hp4_s0.b0, b1_0 = hp4_s0.b1, b2_0 = hp4_s0.b2, a1_0 = hp4_s0.a1, a2_0 = hp4_s0.a2;
        const double b0_1 = hp4_s1.b0, b1_1 = hp4_s1.b1, b2_1 = hp4_s1.b2, a1_1 = hp4_s1.a1, a2_1 = hp4_s1.a2;
        for (; i < n; ++i) {
            double x = (double)audio[i];
            double y1 = fma(b0_0, x, z1_0);
            z1_0 = fma(b1_0, x, fma(-a1_0, y1, z2_0));
            z2_0 = fma(b2_0, x, -a2_0 * y1);

            double y2 = fma(b0_1, y1, z1_1);
            z1_1 = fma(b1_1, y1, fma(-a1_1, y2, z2_1));
            z2_1 = fma(b2_1, y1, -a2_1 * y2);

            float hf = (float)y2;
            band[i] = hf;
            double hfd = (double)hf;
            sq_orig = fma(hfd, hfd, sq_orig);
        }
    }

    /* Stage 2: Square LFO mean */
    const float step = (float)(2.0 * lfo_freq / (double)sample_rate);
    const double sum_lfo = compute_sum_lfo_avx512(n, step);
    const double mean_lfo = sum_lfo / (double)n;
    const double lfo0 = 1.0 - 2.0 * (double)(((int32_t)(0.0f * step)) & 1);
    const double exp_arg = strength * (100.0 / 1200.0);
    const double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));

    /* Stage 3 + Stage 4a: Fused LFO + Zero-Mean Drift + 20Hz HP + Clamped Linear Gather + sq_new */
    double sq_new = 0.0;
    const double max_idx = (double)(n - 1);
    const int32_t n_minus_1 = n - 1;

    if (n > 100 && hp2_s0.valid_block8) {
        const __m512i zero_i = _mm512_setzero_si512();
        const __m512i idx_all7 = _mm512_set1_epi64(7);
        const __m256 vstep256 = _mm256_set1_ps(step);
        const __m256 vinc8_f = _mm256_set1_ps(8.0f);
        const __m256i vone256 = _mm256_set1_epi32(1);
        const __m256i vnm1_256 = _mm256_set1_epi32(n_minus_1);

        const __m512d vinc8_d = _mm512_set1_pd(8.0);
        const __m512d vone_d = _mm512_set1_pd(1.0);
        const __m512d vtwo_d = _mm512_set1_pd(2.0);
        const __m512d vlfo0 = _mm512_set1_pd(lfo0);
        const __m512d vmean_lfo = _mm512_set1_pd(mean_lfo);
        const __m512d vhalf_diff = _mm512_set1_pd(half_diff);
        const __m512d vzero_d = _mm512_setzero_pd();
        const __m512d vmax_idx_d = _mm512_set1_pd(max_idx);

        const __m512d h2_p1 = _mm512_load_pd(hp2_s0.p1);
        const __m512d h2_p2 = _mm512_load_pd(hp2_s0.p2);
        const __m512d h2_g1 = _mm512_load_pd(hp2_s0.g1);
        const __m512d h2_g2 = _mm512_load_pd(hp2_s0.g2);
        const __m128d h2_c0 = _mm_set_pd(hp2_s0.a10, hp2_s0.a00);
        const __m128d h2_c1 = _mm_set_pd(hp2_s0.a11, hp2_s0.a01);

        __m256 vi_f = _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
        __m512d vi_d = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        __m512d vcumsum_prev = _mm512_setzero_pd();
        __m128d st_hp2 = _mm_setzero_pd();
        __m512d vsq_new = _mm512_setzero_pd();

        int32_t n8 = n & ~7;
        int32_t i = 0;
        for (; i < n8; i += 8) {
            __m256i vbit = _mm256_and_si256(_mm256_cvttps_epi32(_mm256_mul_ps(vi_f, vstep256)), vone256);
            __m512d vlfo = _mm512_fnmadd_pd(vtwo_d, _mm512_cvtepi32_pd(vbit), vone_d);

            /* 8-lane prefix sum of vlfo */
            __m512d vc = vlfo;
            vc = _mm512_add_pd(vc, _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(vc), zero_i, 7)));
            vc = _mm512_add_pd(vc, _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(vc), zero_i, 6)));
            vc = _mm512_add_pd(vc, _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(vc), zero_i, 4)));
            __m512d vcumsum = _mm512_add_pd(vc, vcumsum_prev);
            vcumsum_prev = _mm512_permutexvar_pd(idx_all7, vcumsum);

            __m512d vd = _mm512_fnmadd_pd(vi_d, vmean_lfo, _mm512_sub_pd(vcumsum, vlfo0));
            __m512d vraw_drift = _mm512_mul_pd(vd, vhalf_diff);

            __m512d vdrift = sos_block8_step(
                vraw_drift, &st_hp2, &hp2_s0, h2_p1, h2_p2, h2_g1, h2_g2, h2_c0, h2_c1, zero_i
            );

            __m512d vidx = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(vi_d, vdrift), vzero_d), vmax_idx_d);
            __m256i vi0 = _mm512_cvttpd_epi32(vidx);
            __m256 vfrac = _mm512_cvtpd_ps(_mm512_sub_pd(vidx, _mm512_cvtepi32_pd(vi0)));
            __m256i vi1 = _mm256_min_epi32(_mm256_add_epi32(vi0, vone256), vnm1_256);

            __m256 vb0 = _mm256_i32gather_ps(band, vi0, 4);
            __m256 vb1 = _mm256_i32gather_ps(band, vi1, 4);
            __m256 vmod = _mm256_fmadd_ps(_mm256_sub_ps(vb1, vb0), vfrac, vb0);
            _mm256_storeu_ps(mod_buf + i, vmod);

            __m512d vmod_d = _mm512_cvtps_pd(vmod);
            vsq_new = _mm512_fmadd_pd(vmod_d, vmod_d, vsq_new);

            vi_f = _mm256_add_ps(vi_f, vinc8_f);
            vi_d = _mm512_add_pd(vi_d, vinc8_d);
        }

        sq_new = hsum512_pd(vsq_new);
        double cumsum = _mm_cvtsd_f64(_mm512_castpd512_pd128(vcumsum_prev));
        double z1 = _mm_cvtsd_f64(st_hp2);
        double z2 = _mm_cvtsd_f64(_mm_unpackhi_pd(st_hp2, st_hp2));
        const double b0 = hp2_s0.b0, b1 = hp2_s0.b1, b2 = hp2_s0.b2, a1 = hp2_s0.a1, a2 = hp2_s0.a2;

        for (; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            double lfo_i = 1.0 - 2.0 * (double)bit;
            cumsum += lfo_i;
            double raw_drift = (cumsum - lfo0 - (double)i * mean_lfo) * half_diff;
            double drift = fma(b0, raw_drift, z1);
            z1 = fma(b1, raw_drift, fma(-a1, drift, z2));
            z2 = fma(b2, raw_drift, -a2 * drift);

            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            int32_t i1 = (i0 + 1 < n) ? (i0 + 1) : n_minus_1;
            float b0v = band[i0];
            float b1v = band[i1];
            float mv = fmaf(b1v - b0v, frac, b0v);
            mod_buf[i] = mv;
            double mvd = (double)mv;
            sq_new = fma(mvd, mvd, sq_new);
        }
    } else {
        double cumsum = 0.0;
        double z1 = 0.0, z2 = 0.0;
        const int apply_hp2 = (n > 100);
        const double b0 = hp2_s0.b0, b1 = hp2_s0.b1, b2 = hp2_s0.b2, a1 = hp2_s0.a1, a2 = hp2_s0.a2;

        for (int32_t i = 0; i < n; ++i) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            double lfo_i = 1.0 - 2.0 * (double)bit;
            cumsum += lfo_i;
            double drift = (cumsum - lfo0 - (double)i * mean_lfo) * half_diff;
            if (apply_hp2) {
                double y = fma(b0, drift, z1);
                z1 = fma(b1, drift, fma(-a1, y, z2));
                z2 = fma(b2, drift, -a2 * y);
                drift = y;
            }
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            int32_t i1 = (i0 + 1 < n) ? (i0 + 1) : n_minus_1;
            float b0v = band[i0];
            float b1v = band[i1];
            float mv = fmaf(b1v - b0v, frac, b0v);
            mod_buf[i] = mv;
            double mvd = (double)mv;
            sq_new = fma(mvd, mvd, sq_new);
        }
    }

    /* Stage 4b: Fused Complement + RMS Preservation + Mix in 4x-unrolled AVX-512 FMA */
    const double inv_n = 1.0 / (double)n;
    const double rms_orig = sqrt(sq_orig * inv_n);
    const double rms_new = sqrt(sq_new * inv_n);
    const float scale = (rms_new > 1e-10) ? (float)(rms_orig / rms_new) : 1.0f;

    const __m512 vscale = _mm512_set1_ps(scale);
    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512 c0 = _mm512_sub_ps(_mm512_loadu_ps(audio + i),      _mm512_loadu_ps(band + i));
        __m512 c1 = _mm512_sub_ps(_mm512_loadu_ps(audio + i + 16), _mm512_loadu_ps(band + i + 16));
        __m512 c2 = _mm512_sub_ps(_mm512_loadu_ps(audio + i + 32), _mm512_loadu_ps(band + i + 32));
        __m512 c3 = _mm512_sub_ps(_mm512_loadu_ps(audio + i + 48), _mm512_loadu_ps(band + i + 48));

        __m512 m0 = _mm512_loadu_ps(mod_buf + i);
        __m512 m1 = _mm512_loadu_ps(mod_buf + i + 16);
        __m512 m2 = _mm512_loadu_ps(mod_buf + i + 32);
        __m512 m3 = _mm512_loadu_ps(mod_buf + i + 48);

        _mm512_storeu_ps(out_audio + i,      _mm512_fmadd_ps(m0, vscale, c0));
        _mm512_storeu_ps(out_audio + i + 16, _mm512_fmadd_ps(m1, vscale, c1));
        _mm512_storeu_ps(out_audio + i + 32, _mm512_fmadd_ps(m2, vscale, c2));
        _mm512_storeu_ps(out_audio + i + 48, _mm512_fmadd_ps(m3, vscale, c3));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 c0 = _mm512_sub_ps(_mm512_loadu_ps(audio + i), _mm512_loadu_ps(band + i));
        __m512 m0 = _mm512_loadu_ps(mod_buf + i);
        _mm512_storeu_ps(out_audio + i, _mm512_fmadd_ps(m0, vscale, c0));
    }
    for (; i < n; ++i) {
        float comp = audio[i] - band[i];
        out_audio[i] = fmaf(mod_buf[i], scale, comp);
    }

    return 0;
}