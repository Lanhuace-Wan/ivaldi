#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float g_band_static[65536 + 16] __attribute__((aligned(64)));
static void* g_band_raw = NULL;
static float* g_band_dyn = NULL;
static size_t g_band_cap = 0;

static void* g_mod_raw = NULL;
static float* g_mod_dyn = NULL;
static size_t g_mod_cap = 0;

static inline float* get_band_scratch(int32_t n) {
    if (n <= 65536) {
        return g_band_static;
    }
    size_t needed = (size_t)n + 16u;
    if (needed > g_band_cap || g_band_dyn == NULL) {
        size_t alloc_floats = needed + 64u;
        void* raw = malloc(alloc_floats * sizeof(float) + 64u);
        if (!raw) {
            return NULL;
        }
        free(g_band_raw);
        g_band_raw = raw;
        g_band_dyn = (float*)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
        g_band_cap = alloc_floats;
    }
    return g_band_dyn;
}

static inline float* get_mod_scratch(int32_t n) {
    size_t needed = (size_t)n + 16u;
    if (needed > g_mod_cap || g_mod_dyn == NULL) {
        size_t alloc_floats = needed + 64u;
        void* raw = malloc(alloc_floats * sizeof(float) + 64u);
        if (!raw) {
            return NULL;
        }
        free(g_mod_raw);
        g_mod_raw = raw;
        g_mod_dyn = (float*)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
        g_mod_cap = alloc_floats;
    }
    return g_mod_dyn;
}

static inline int check_audio_finite_avx512(const float* audio, int32_t n) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __mmask16 bad0 = 0, bad1 = 0, bad2 = 0, bad3 = 0;
    int32_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __m512i v0 = _mm512_loadu_si512((const void*)(audio + i));
        __m512i v1 = _mm512_loadu_si512((const void*)(audio + i + 16));
        __m512i v2 = _mm512_loadu_si512((const void*)(audio + i + 32));
        __m512i v3 = _mm512_loadu_si512((const void*)(audio + i + 48));
        bad0 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v0, exp_mask), exp_mask);
        bad1 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v1, exp_mask), exp_mask);
        bad2 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v2, exp_mask), exp_mask);
        bad3 |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v3, exp_mask), exp_mask);
    }
    __mmask16 bad = bad0 | bad1 | bad2 | bad3;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512((const void*)(audio + i));
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v, exp_mask), exp_mask);
    }
    if (i < n) {
        int32_t rem = n - i;
        __mmask16 k = (__mmask16)((1u << (unsigned)rem) - 1u);
        __m512i v = _mm512_maskz_loadu_epi32(k, (const void*)(audio + i));
        bad |= _mm512_mask_cmpeq_epi32_mask(k, _mm512_and_si512(v, exp_mask), exp_mask);
    }
    return bad == 0;
}

static inline double biquad1_step(
    double x,
    double b0, double b1, double b2, double a1, double a2,
    double* s0, double* s1)
{
    double y = b0 * x + *s0;
    *s0 = b1 * x - a1 * y + *s1;
    *s1 = b2 * x - a2 * y;
    return y;
}

static inline double biquad2_step(
    double x,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double s[4])
{
    double y1 = b0_1 * x + s[0];
    s[0] = b1_1 * x - a1_1 * y1 + s[1];
    s[1] = b2_1 * x - a2_1 * y1;
    double y2 = b0_2 * y1 + s[2];
    s[2] = b1_2 * y1 - a1_2 * y2 + s[3];
    s[3] = b2_2 * y1 - a2_2 * y2;
    return y2;
}

static inline int arr_stable(const double* a, int len) {
    for (int i = 0; i < len; i++) {
        if (!isfinite(a[i]) || fabs(a[i]) > 1e6) {
            return 0;
        }
    }
    return 1;
}

static inline __m512d shift_up_pd(__m512d x, __m512i zero, int k) {
    switch (k) {
        case 1: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 7));
        case 2: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 6));
        case 3: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 5));
        case 4: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 4));
        case 5: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 3));
        case 6: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 2));
        default: return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(x), zero, 1));
    }
}

/* Pass 1: Fused audio finite-check + exact f32-step LFO bit-count +
 * 2x-unrolled block-8 AVX-512F 4th-order hp4_sos + f64 sq_orig accumulation.
 * Returns 1 if all audio[0..n-1] are finite, 0 otherwise (never touches out_audio). */
static int run_hp4_fused_avx512(
    const float* audio,
    float* band,
    int32_t n,
    float step,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double* out_sq_orig,
    int32_t* out_total_ones)
{
    double Z[4][8];
    double A[4][4];
    double h[8];
    double B[4][8];

    for (int m = 0; m < 4; m++) {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        s[m] = 1.0;
        for (int k = 0; k < 8; k++) {
            Z[m][k] = biquad2_step(0.0, b0_1, b1_1, b2_1, a1_1, a2_1,
                                   b0_2, b1_2, b2_2, a1_2, a2_2, s);
        }
        for (int r = 0; r < 4; r++) {
            A[m][r] = s[r];
        }
    }
    {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < 8; k++) {
            double x = (k == 0) ? 1.0 : 0.0;
            h[k] = biquad2_step(x, b0_1, b1_1, b2_1, a1_1, a2_1,
                                b0_2, b1_2, b2_2, a1_2, a2_2, s);
            B[0][7 - k] = s[0];
            B[1][7 - k] = s[1];
            B[2][7 - k] = s[2];
            B[3][7 - k] = s[3];
        }
    }

    int stable = (n >= 16) &&
                 arr_stable(&Z[0][0], 32) &&
                 arr_stable(&A[0][0], 16) &&
                 arr_stable(h, 8) &&
                 arr_stable(&B[0][0], 32);

    if (!stable) {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        double sq_orig = 0.0;
        int32_t total_ones = 0;
        for (int32_t i = 0; i < n; i++) {
            float a = audio[i];
            if (!isfinite(a)) {
                return 0;
            }
            total_ones += ((int32_t)((float)i * step)) & 1;
            double y = biquad2_step((double)a, b0_1, b1_1, b2_1, a1_1, a2_1,
                                    b0_2, b1_2, b2_2, a1_2, a2_2, s);
            float hf = (float)y;
            band[i] = hf;
            double d = (double)hf;
            sq_orig += d * d;
        }
        *out_sq_orig = sq_orig;
        *out_total_ones = total_ones;
        return 1;
    }

    const __m512i vzero_i = _mm512_setzero_si512();
    const __m512i exp_mask16 = _mm512_set1_epi32(0x7F800000);
    const __m512i vone16 = _mm512_set1_epi32(1);
    const __m512i v16 = _mm512_set1_epi32(16);
    const __m512 vstep16 = _mm512_set1_ps(step);

    const __m512i vidx1 = _mm512_set1_epi64(1);
    const __m512i vidx2 = _mm512_set1_epi64(2);
    const __m512i vidx3 = _mm512_set1_epi64(3);

    const __m512d vh0 = _mm512_set1_pd(h[0]);
    const __m512d vh1 = _mm512_set1_pd(h[1]);
    const __m512d vh2 = _mm512_set1_pd(h[2]);
    const __m512d vh3 = _mm512_set1_pd(h[3]);
    const __m512d vh4 = _mm512_set1_pd(h[4]);
    const __m512d vh5 = _mm512_set1_pd(h[5]);
    const __m512d vh6 = _mm512_set1_pd(h[6]);
    const __m512d vh7 = _mm512_set1_pd(h[7]);

    const __m512d vZ0 = _mm512_loadu_pd(Z[0]);
    const __m512d vZ1 = _mm512_loadu_pd(Z[1]);
    const __m512d vZ2 = _mm512_loadu_pd(Z[2]);
    const __m512d vZ3 = _mm512_loadu_pd(Z[3]);

    const __m512d vB0 = _mm512_loadu_pd(B[0]);
    const __m512d vB1 = _mm512_loadu_pd(B[1]);
    const __m512d vB2 = _mm512_loadu_pd(B[2]);
    const __m512d vB3 = _mm512_loadu_pd(B[3]);

    const __m256d vA0 = _mm256_loadu_pd(A[0]);
    const __m256d vA1 = _mm256_loadu_pd(A[1]);
    const __m256d vA2 = _mm256_loadu_pd(A[2]);
    const __m256d vA3 = _mm256_loadu_pd(A[3]);

    __m512i vi16 = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i vacc_ones = _mm512_setzero_si512();
    __mmask16 bad_mask = 0;

    __m256d vS = _mm256_setzero_pd();
    __m512d vsq0 = _mm512_setzero_pd();
    __m512d vsq1 = _mm512_setzero_pd();

    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 va16 = _mm512_loadu_ps(audio + i);

        /* Fused 16-wide finite check */
        bad_mask |= _mm512_cmpeq_epi32_mask(
            _mm512_and_si512(_mm512_castps_si512(va16), exp_mask16), exp_mask16);

        /* Fused 16-wide exact IEEE f32-step LFO bit count */
        __m512i b16 = _mm512_and_si512(
            _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi16), vstep16)), vone16);
        vacc_ones = _mm512_add_epi32(vacc_ones, b16);
        vi16 = _mm512_add_epi32(vi16, v16);

        /* First 8 samples */
        {
            __m512d vx = _mm512_cvtps_pd(_mm512_castps512_ps256(va16));

            __m512d vy = _mm512_mul_pd(vh0, vx);
            vy = _mm512_fmadd_pd(vh1, shift_up_pd(vx, vzero_i, 1), vy);
            vy = _mm512_fmadd_pd(vh2, shift_up_pd(vx, vzero_i, 2), vy);
            vy = _mm512_fmadd_pd(vh3, shift_up_pd(vx, vzero_i, 3), vy);
            vy = _mm512_fmadd_pd(vh4, shift_up_pd(vx, vzero_i, 4), vy);
            vy = _mm512_fmadd_pd(vh5, shift_up_pd(vx, vzero_i, 5), vy);
            vy = _mm512_fmadd_pd(vh6, shift_up_pd(vx, vzero_i, 6), vy);
            vy = _mm512_fmadd_pd(vh7, shift_up_pd(vx, vzero_i, 7), vy);

            __m512d p0 = _mm512_mul_pd(vB0, vx);
            __m512d p1 = _mm512_mul_pd(vB1, vx);
            __m512d p2 = _mm512_mul_pd(vB2, vx);
            __m512d p3 = _mm512_mul_pd(vB3, vx);

            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d q2 = _mm256_add_pd(_mm512_castpd512_pd256(p2), _mm512_extractf64x4_pd(p2, 1));
            __m256d q3 = _mm256_add_pd(_mm512_castpd512_pd256(p3), _mm512_extractf64x4_pd(p3, 1));

            __m256d t01 = _mm256_add_pd(_mm256_unpacklo_pd(q0, q1), _mm256_unpackhi_pd(q0, q1));
            __m256d t23 = _mm256_add_pd(_mm256_unpacklo_pd(q2, q3), _mm256_unpackhi_pd(q2, q3));
            __m256d bx = _mm256_add_pd(
                _mm256_permute2f128_pd(t01, t23, 0x20),
                _mm256_permute2f128_pd(t01, t23, 0x31));

            __m512d vS_512 = _mm512_castpd256_pd512(vS);
            __m512d vs0 = _mm512_broadcastsd_pd(_mm256_castpd256_pd128(vS));
            __m512d vs1 = _mm512_permutexvar_pd(vidx1, vS_512);
            __m512d vs2 = _mm512_permutexvar_pd(vidx2, vS_512);
            __m512d vs3 = _mm512_permutexvar_pd(vidx3, vS_512);

            __m256d u0 = _mm256_fmadd_pd(vA0, _mm512_castpd512_pd256(vs0), bx);
            __m256d u1 = _mm256_mul_pd(vA2, _mm512_castpd512_pd256(vs2));
            u0 = _mm256_fmadd_pd(vA1, _mm512_castpd512_pd256(vs1), u0);
            u1 = _mm256_fmadd_pd(vA3, _mm512_castpd512_pd256(vs3), u1);
            vS = _mm256_add_pd(u0, u1);

            vy = _mm512_fmadd_pd(vs0, vZ0, vy);
            vy = _mm512_fmadd_pd(vs1, vZ1, vy);
            vy = _mm512_fmadd_pd(vs2, vZ2, vy);
            vy = _mm512_fmadd_pd(vs3, vZ3, vy);

            __m256 hf = _mm512_cvtpd_ps(vy);
            _mm256_store_ps(band + i, hf);
            __m512d hf_d = _mm512_cvtps_pd(hf);
            vsq0 = _mm512_fmadd_pd(hf_d, hf_d, vsq0);
        }

        /* Second 8 samples */
        {
            __m512d vx = _mm512_cvtps_pd(_mm512_extractf32x8_ps(va16, 1));

            __m512d vy = _mm512_mul_pd(vh0, vx);
            vy = _mm512_fmadd_pd(vh1, shift_up_pd(vx, vzero_i, 1), vy);
            vy = _mm512_fmadd_pd(vh2, shift_up_pd(vx, vzero_i, 2), vy);
            vy = _mm512_fmadd_pd(vh3, shift_up_pd(vx, vzero_i, 3), vy);
            vy = _mm512_fmadd_pd(vh4, shift_up_pd(vx, vzero_i, 4), vy);
            vy = _mm512_fmadd_pd(vh5, shift_up_pd(vx, vzero_i, 5), vy);
            vy = _mm512_fmadd_pd(vh6, shift_up_pd(vx, vzero_i, 6), vy);
            vy = _mm512_fmadd_pd(vh7, shift_up_pd(vx, vzero_i, 7), vy);

            __m512d p0 = _mm512_mul_pd(vB0, vx);
            __m512d p1 = _mm512_mul_pd(vB1, vx);
            __m512d p2 = _mm512_mul_pd(vB2, vx);
            __m512d p3 = _mm512_mul_pd(vB3, vx);

            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d q2 = _mm256_add_pd(_mm512_castpd512_pd256(p2), _mm512_extractf64x4_pd(p2, 1));
            __m256d q3 = _mm256_add_pd(_mm512_castpd512_pd256(p3), _mm512_extractf64x4_pd(p3, 1));

            __m256d t01 = _mm256_add_pd(_mm256_unpacklo_pd(q0, q1), _mm256_unpackhi_pd(q0, q1));
            __m256d t23 = _mm256_add_pd(_mm256_unpacklo_pd(q2, q3), _mm256_unpackhi_pd(q2, q3));
            __m256d bx = _mm256_add_pd(
                _mm256_permute2f128_pd(t01, t23, 0x20),
                _mm256_permute2f128_pd(t01, t23, 0x31));

            __m512d vS_512 = _mm512_castpd256_pd512(vS);
            __m512d vs0 = _mm512_broadcastsd_pd(_mm256_castpd256_pd128(vS));
            __m512d vs1 = _mm512_permutexvar_pd(vidx1, vS_512);
            __m512d vs2 = _mm512_permutexvar_pd(vidx2, vS_512);
            __m512d vs3 = _mm512_permutexvar_pd(vidx3, vS_512);

            __m256d u0 = _mm256_fmadd_pd(vA0, _mm512_castpd512_pd256(vs0), bx);
            __m256d u1 = _mm256_mul_pd(vA2, _mm512_castpd512_pd256(vs2));
            u0 = _mm256_fmadd_pd(vA1, _mm512_castpd512_pd256(vs1), u0);
            u1 = _mm256_fmadd_pd(vA3, _mm512_castpd512_pd256(vs3), u1);
            vS = _mm256_add_pd(u0, u1);

            vy = _mm512_fmadd_pd(vs0, vZ0, vy);
            vy = _mm512_fmadd_pd(vs1, vZ1, vy);
            vy = _mm512_fmadd_pd(vs2, vZ2, vy);
            vy = _mm512_fmadd_pd(vs3, vZ3, vy);

            __m256 hf = _mm512_cvtpd_ps(vy);
            _mm256_store_ps(band + i + 8, hf);
            __m512d hf_d = _mm512_cvtps_pd(hf);
            vsq1 = _mm512_fmadd_pd(hf_d, hf_d, vsq1);
        }
    }

    if (bad_mask != 0) {
        return 0;
    }

    double sq_orig = _mm512_reduce_add_pd(_mm512_add_pd(vsq0, vsq1));
    int32_t total_ones = _mm512_reduce_add_epi32(vacc_ones);

    if (i < n) {
        double s[4];
        _mm256_storeu_pd(s, vS);
        for (; i < n; i++) {
            float a = audio[i];
            if (!isfinite(a)) {
                return 0;
            }
            total_ones += ((int32_t)((float)i * step)) & 1;
            double y = biquad2_step((double)a, b0_1, b1_1, b2_1, a1_1, a2_1,
                                    b0_2, b1_2, b2_2, a1_2, a2_2, s);
            float hf = (float)y;
            band[i] = hf;
            double d = (double)hf;
            sq_orig += d * d;
        }
    }

    *out_sq_orig = sq_orig;
    *out_total_ones = total_ones;
    return 1;
}

/* Pass 2: Fused 16-wide LFO + AVX-512VL bit prefix-sum + block-8 hp2_sos
 * (with -2*half_diff folded into h/B) + 64-bit pair-gather + f64 sq_new. */
static double run_drift_gather_avx512(
    const float* band,
    float* mod_dst,
    int32_t n,
    float step,
    double bit_mean,
    double half_diff,
    double b0, double b1, double b2, double a1, double a2)
{
    double Z[2][8];
    double A[2][2];
    double h[8];
    double B[2][8];

    for (int m = 0; m < 2; m++) {
        double s0 = (m == 0) ? 1.0 : 0.0;
        double s1 = (m == 1) ? 1.0 : 0.0;
        for (int k = 0; k < 8; k++) {
            Z[m][k] = biquad1_step(0.0, b0, b1, b2, a1, a2, &s0, &s1);
        }
        A[m][0] = s0;
        A[m][1] = s1;
    }
    {
        double s0 = 0.0, s1 = 0.0;
        for (int k = 0; k < 8; k++) {
            double x = (k == 0) ? 1.0 : 0.0;
            h[k] = biquad1_step(x, b0, b1, b2, a1, a2, &s0, &s1);
            B[0][7 - k] = s0;
            B[1][7 - k] = s1;
        }
    }

    int stable = arr_stable(&Z[0][0], 16) &&
                 arr_stable(&A[0][0], 4) &&
                 arr_stable(h, 8) &&
                 arr_stable(&B[0][0], 16);

    const double max_idx = (double)(n - 1);
    const double two_half_diff = 2.0 * half_diff;

    if (!stable) {
        double s0 = 0.0, s1 = 0.0;
        int32_t cumsum_bit = 0;
        double sq_new = 0.0;
        for (int32_t i = 0; i < n; i++) {
            cumsum_bit += ((int32_t)((float)i * step)) & 1;
            double raw_d = two_half_diff * ((double)i * bit_mean - (double)cumsum_bit);
            double drift = biquad1_step(raw_d, b0, b1, b2, a1, a2, &s0, &s1);
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float bv0 = band[i0];
            float bv1 = band[i0 + 1];
            float mv = bv0 + (bv1 - bv0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
        return sq_new;
    }

    /* Fold scale_c = -2 * half_diff into h[] and B[][] so vx = cumsum_bit - i * bit_mean */
    const double scale_c = -two_half_diff;
    for (int k = 0; k < 8; k++) {
        h[k] *= scale_c;
        B[0][k] *= scale_c;
        B[1][k] *= scale_c;
    }

    const __m512i vzero_i = _mm512_setzero_si512();
    const __m512d vzero_d = _mm512_setzero_pd();
    const __m512d vmax_idx_d = _mm512_set1_pd(max_idx);
    const __m512d vbit_mean = _mm512_set1_pd(bit_mean);

    const __m512d vh0 = _mm512_set1_pd(h[0]);
    const __m512d vh1 = _mm512_set1_pd(h[1]);
    const __m512d vh2 = _mm512_set1_pd(h[2]);
    const __m512d vh3 = _mm512_set1_pd(h[3]);
    const __m512d vh4 = _mm512_set1_pd(h[4]);
    const __m512d vh5 = _mm512_set1_pd(h[5]);
    const __m512d vh6 = _mm512_set1_pd(h[6]);
    const __m512d vh7 = _mm512_set1_pd(h[7]);

    const __m512d vZ0 = _mm512_loadu_pd(Z[0]);
    const __m512d vZ1 = _mm512_loadu_pd(Z[1]);
    const __m512d vB0 = _mm512_loadu_pd(B[0]);
    const __m512d vB1 = _mm512_loadu_pd(B[1]);
    const __m128d vA0 = _mm_loadu_pd(A[0]);
    const __m128d vA1 = _mm_loadu_pd(A[1]);

    const __m512 vstep16 = _mm512_set1_ps(step);
    const __m512i vone16 = _mm512_set1_epi32(1);
    const __m512i v16 = _mm512_set1_epi32(16);
    const __m256i vthree8 = _mm256_set1_epi32(3);
    const __m256i vseven8 = _mm256_set1_epi32(7);

    __m512i vi16 = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m256i vrunning = _mm256_setzero_si256();

    __m128d vS = _mm_setzero_pd();
    __m512d vsq0 = _mm512_setzero_pd();
    __m512d vsq1 = _mm512_setzero_pd();

    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        /* 16-wide exact IEEE f32-step square LFO bits {0, 1} */
        __m512i bit16 = _mm512_and_si512(
            _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(vi16), vstep16)), vone16);

        /* First 8 samples */
        {
            __m256i bit = _mm512_castsi512_si256(bit16);
            __m256i p = _mm256_add_epi32(bit, _mm256_slli_si256(bit, 4));
            p = _mm256_add_epi32(p, _mm256_slli_si256(p, 8));
            p = _mm256_mask_add_epi32(p, (__mmask8)0xF0, p, _mm256_permutexvar_epi32(vthree8, p));
            __m256i cumsum_bit = _mm256_add_epi32(p, vrunning);
            vrunning = _mm256_permutexvar_epi32(vseven8, cumsum_bit);

            __m512d i_d = _mm512_cvtepi32_pd(_mm512_castsi512_si256(vi16));
            __m512d vx = _mm512_fnmadd_pd(i_d, vbit_mean, _mm512_cvtepi32_pd(cumsum_bit));

            __m512d vy = _mm512_mul_pd(vh0, vx);
            vy = _mm512_fmadd_pd(vh1, shift_up_pd(vx, vzero_i, 1), vy);
            vy = _mm512_fmadd_pd(vh2, shift_up_pd(vx, vzero_i, 2), vy);
            vy = _mm512_fmadd_pd(vh3, shift_up_pd(vx, vzero_i, 3), vy);
            vy = _mm512_fmadd_pd(vh4, shift_up_pd(vx, vzero_i, 4), vy);
            vy = _mm512_fmadd_pd(vh5, shift_up_pd(vx, vzero_i, 5), vy);
            vy = _mm512_fmadd_pd(vh6, shift_up_pd(vx, vzero_i, 6), vy);
            vy = _mm512_fmadd_pd(vh7, shift_up_pd(vx, vzero_i, 7), vy);

            __m512d p0 = _mm512_mul_pd(vB0, vx);
            __m512d p1 = _mm512_mul_pd(vB1, vx);
            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d t01 = _mm256_add_pd(_mm256_unpacklo_pd(q0, q1), _mm256_unpackhi_pd(q0, q1));
            __m128d bx = _mm_add_pd(_mm256_castpd256_pd128(t01), _mm256_extractf128_pd(t01, 1));

            __m512d vs0 = _mm512_broadcastsd_pd(vS);
            __m512d vs1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd(vS, vS));
            vS = _mm_fmadd_pd(
                vA1, _mm512_castpd512_pd128(vs1),
                _mm_fmadd_pd(vA0, _mm512_castpd512_pd128(vs0), bx));

            vy = _mm512_fmadd_pd(vs0, vZ0, vy);
            vy = _mm512_fmadd_pd(vs1, vZ1, vy);

            __m512d idx = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(i_d, vy), vzero_d), vmax_idx_d);
            __m256i i0 = _mm512_cvttpd_epi32(idx);
            __m256 frac = _mm512_cvtpd_ps(_mm512_sub_pd(idx, _mm512_cvtepi32_pd(i0)));

            __m512i g = _mm512_i32gather_epi64(i0, (const void*)band, 4);
            __m256 bv0 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(g));
            __m256 bv1 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(_mm512_srli_epi64(g, 32)));

            __m256 mv = _mm256_fmadd_ps(_mm256_sub_ps(bv1, bv0), frac, bv0);
            _mm256_storeu_ps(mod_dst + i, mv);

            __m512d mv_d = _mm512_cvtps_pd(mv);
            vsq0 = _mm512_fmadd_pd(mv_d, mv_d, vsq0);
        }

        /* Second 8 samples */
        {
            __m256i bit = _mm512_extracti64x4_epi64(bit16, 1);
            __m256i p = _mm256_add_epi32(bit, _mm256_slli_si256(bit, 4));
            p = _mm256_add_epi32(p, _mm256_slli_si256(p, 8));
            p = _mm256_mask_add_epi32(p, (__mmask8)0xF0, p, _mm256_permutexvar_epi32(vthree8, p));
            __m256i cumsum_bit = _mm256_add_epi32(p, vrunning);
            vrunning = _mm256_permutexvar_epi32(vseven8, cumsum_bit);

            __m512d i_d = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(vi16, 1));
            __m512d vx = _mm512_fnmadd_pd(i_d, vbit_mean, _mm512_cvtepi32_pd(cumsum_bit));

            __m512d vy = _mm512_mul_pd(vh0, vx);
            vy = _mm512_fmadd_pd(vh1, shift_up_pd(vx, vzero_i, 1), vy);
            vy = _mm512_fmadd_pd(vh2, shift_up_pd(vx, vzero_i, 2), vy);
            vy = _mm512_fmadd_pd(vh3, shift_up_pd(vx, vzero_i, 3), vy);
            vy = _mm512_fmadd_pd(vh4, shift_up_pd(vx, vzero_i, 4), vy);
            vy = _mm512_fmadd_pd(vh5, shift_up_pd(vx, vzero_i, 5), vy);
            vy = _mm512_fmadd_pd(vh6, shift_up_pd(vx, vzero_i, 6), vy);
            vy = _mm512_fmadd_pd(vh7, shift_up_pd(vx, vzero_i, 7), vy);

            __m512d p0 = _mm512_mul_pd(vB0, vx);
            __m512d p1 = _mm512_mul_pd(vB1, vx);
            __m256d q0 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
            __m256d q1 = _mm256_add_pd(_mm512_castpd512_pd256(p1), _mm512_extractf64x4_pd(p1, 1));
            __m256d t01 = _mm256_add_pd(_mm256_unpacklo_pd(q0, q1), _mm256_unpackhi_pd(q0, q1));
            __m128d bx = _mm_add_pd(_mm256_castpd256_pd128(t01), _mm256_extractf128_pd(t01, 1));

            __m512d vs0 = _mm512_broadcastsd_pd(vS);
            __m512d vs1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd(vS, vS));
            vS = _mm_fmadd_pd(
                vA1, _mm512_castpd512_pd128(vs1),
                _mm_fmadd_pd(vA0, _mm512_castpd512_pd128(vs0), bx));

            vy = _mm512_fmadd_pd(vs0, vZ0, vy);
            vy = _mm512_fmadd_pd(vs1, vZ1, vy);

            __m512d idx = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(i_d, vy), vzero_d), vmax_idx_d);
            __m256i i0 = _mm512_cvttpd_epi32(idx);
            __m256 frac = _mm512_cvtpd_ps(_mm512_sub_pd(idx, _mm512_cvtepi32_pd(i0)));

            __m512i g = _mm512_i32gather_epi64(i0, (const void*)band, 4);
            __m256 bv0 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(g));
            __m256 bv1 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(_mm512_srli_epi64(g, 32)));

            __m256 mv = _mm256_fmadd_ps(_mm256_sub_ps(bv1, bv0), frac, bv0);
            _mm256_storeu_ps(mod_dst + i + 8, mv);

            __m512d mv_d = _mm512_cvtps_pd(mv);
            vsq1 = _mm512_fmadd_pd(mv_d, mv_d, vsq1);
        }

        vi16 = _mm512_add_epi32(vi16, v16);
    }

    double sq_new = _mm512_reduce_add_pd(_mm512_add_pd(vsq0, vsq1));
    if (i < n) {
        double s_arr[2];
        _mm_storeu_pd(s_arr, vS);
        double s0 = s_arr[0];
        double s1 = s_arr[1];
        int32_t cumsum_bit = _mm256_cvtsi256_si32(vrunning);
        for (; i < n; i++) {
            cumsum_bit += ((int32_t)((float)i * step)) & 1;
            double raw_d = two_half_diff * ((double)i * bit_mean - (double)cumsum_bit);
            double drift = biquad1_step(raw_d, b0, b1, b2, a1, a2, &s0, &s1);
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float bv0 = band[i0];
            float bv1 = band[i0 + 1];
            float mv = bv0 + (bv1 - bv0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
    }
    return sq_new;
}

__declspec(dllexport) int32_t melos_growl_wave_mod_kernel(
    const float* audio,
    int32_t n,
    int32_t sample_rate,
    double lfo_freq,
    double strength,
    const double* hp4_sos,
    const double* hp2_sos,
    float* out_audio)
{
    /* 1. Strict domain contract & runtime deopt guards */
    if (n < 0 || n > 2000000) {
        return -1;
    }
    if (sample_rate < 8000 || sample_rate > 192000) {
        return -1;
    }
    if (!(lfo_freq >= 1.0 && lfo_freq <= 1000.0)) {
        return -1;
    }
    if (!(strength >= 0.0 && strength <= 2.0)) {
        return -1;
    }
    if (hp4_sos == NULL || hp2_sos == NULL) {
        return -1;
    }
    if (n > 0 && (audio == NULL || out_audio == NULL)) {
        return -1;
    }

    for (int k = 0; k < 12; k++) {
        if (!isfinite(hp4_sos[k])) {
            return -1;
        }
    }
    for (int k = 0; k < 6; k++) {
        if (!isfinite(hp2_sos[k])) {
            return -1;
        }
    }
    if (fabs(hp4_sos[3]) < 1e-300 || fabs(hp4_sos[9]) < 1e-300 || fabs(hp2_sos[3]) < 1e-300) {
        return -1;
    }

    if (n == 0) {
        return 0;
    }

    if (strength == 0.0) {
        if (!check_audio_finite_avx512(audio, n)) {
            return -1;
        }
        if (out_audio != audio) {
            memcpy(out_audio, audio, (size_t)n * sizeof(float));
        }
        return 0;
    }

    /* 2. Acquire 64-byte-aligned persistent scratch buffers */
    float* band = get_band_scratch(n);
    if (!band) {
        return -1;
    }
    float* mod_dst = (out_audio != audio) ? out_audio : get_mod_scratch(n);
    if (!mod_dst) {
        return -1;
    }

    /* 3. Pass 1: Fused finite-check + exact f32-step LFO bit-count + hp4_sos + sq_orig */
    float step = (float)(2.0 * lfo_freq / (double)sample_rate);

    double inv_a0_1 = 1.0 / hp4_sos[3];
    double b0_1 = hp4_sos[0] * inv_a0_1;
    double b1_1 = hp4_sos[1] * inv_a0_1;
    double b2_1 = hp4_sos[2] * inv_a0_1;
    double a1_1 = hp4_sos[4] * inv_a0_1;
    double a2_1 = hp4_sos[5] * inv_a0_1;

    double inv_a0_2 = 1.0 / hp4_sos[9];
    double b0_2 = hp4_sos[6] * inv_a0_2;
    double b1_2 = hp4_sos[7] * inv_a0_2;
    double b2_2 = hp4_sos[8] * inv_a0_2;
    double a1_2 = hp4_sos[10] * inv_a0_2;
    double a2_2 = hp4_sos[11] * inv_a0_2;

    double sq_orig = 0.0;
    int32_t total_ones = 0;
    if (!run_hp4_fused_avx512(
            audio, band, n, step,
            b0_1, b1_1, b2_1, a1_1, a2_1,
            b0_2, b1_2, b2_2, a1_2, a2_2,
            &sq_orig, &total_ones)) {
        return -1;
    }

    /* Sentinel for branchless 64-bit pair-gather at i0 == n - 1 */
    band[n] = band[n - 1];

    /* 4. Pass 2: Fused LFO + Drift + optional 20Hz HPF + Pair-Gather + sq_new */
    double inv_n = 1.0 / (double)n;
    double bit_mean = (double)total_ones * inv_n;
    double exp_arg = strength * (100.0 / 1200.0);
    double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));

    double sq_new = 0.0;
    if (n > 100) {
        double inv_a0_h2 = 1.0 / hp2_sos[3];
        double hb0 = hp2_sos[0] * inv_a0_h2;
        double hb1 = hp2_sos[1] * inv_a0_h2;
        double hb2 = hp2_sos[2] * inv_a0_h2;
        double ha1 = hp2_sos[4] * inv_a0_h2;
        double ha2 = hp2_sos[5] * inv_a0_h2;

        sq_new = run_drift_gather_avx512(
            band, mod_dst, n, step, bit_mean, half_diff,
            hb0, hb1, hb2, ha1, ha2);
    } else {
        const double max_idx = (double)(n - 1);
        const double two_half_diff = 2.0 * half_diff;
        int32_t cumsum_bit = 0;
        for (int32_t i = 0; i < n; i++) {
            cumsum_bit += ((int32_t)((float)i * step)) & 1;
            double drift = two_half_diff * ((double)i * bit_mean - (double)cumsum_bit);
            double idx = (double)i + drift;
            if (idx < 0.0) idx = 0.0;
            else if (idx > max_idx) idx = max_idx;
            int32_t i0 = (int32_t)idx;
            float frac = (float)(idx - (double)i0);
            float bv0 = band[i0];
            float bv1 = band[i0 + 1];
            float mv = bv0 + (bv1 - bv0) * frac;
            mod_dst[i] = mv;
            double md = (double)mv;
            sq_new += md * md;
        }
    }

    /* 5. Pass 3: f64 RMS compensation + 4x-unrolled AVX-512F FMA complement mix */
    double rms_orig = sqrt(sq_orig * inv_n);
    double rms_new = sqrt(sq_new * inv_n);
    float scale = (rms_new > 1e-10) ? (float)(rms_orig / rms_new) : 1.0f;

    const __m512 vscale = _mm512_set1_ps(scale);
    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512 a0 = _mm512_loadu_ps(audio + i);
        __m512 a1 = _mm512_loadu_ps(audio + i + 16);
        __m512 a2 = _mm512_loadu_ps(audio + i + 32);
        __m512 a3 = _mm512_loadu_ps(audio + i + 48);

        __m512 b0 = _mm512_load_ps(band + i);
        __m512 b1 = _mm512_load_ps(band + i + 16);
        __m512 b2 = _mm512_load_ps(band + i + 32);
        __m512 b3 = _mm512_load_ps(band + i + 48);

        __m512 m0 = _mm512_loadu_ps(mod_dst + i);
        __m512 m1 = _mm512_loadu_ps(mod_dst + i + 16);
        __m512 m2 = _mm512_loadu_ps(mod_dst + i + 32);
        __m512 m3 = _mm512_loadu_ps(mod_dst + i + 48);

        __m512 o0 = _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0));
        __m512 o1 = _mm512_fmadd_ps(m1, vscale, _mm512_sub_ps(a1, b1));
        __m512 o2 = _mm512_fmadd_ps(m2, vscale, _mm512_sub_ps(a2, b2));
        __m512 o3 = _mm512_fmadd_ps(m3, vscale, _mm512_sub_ps(a3, b3));

        _mm512_storeu_ps(out_audio + i, o0);
        _mm512_storeu_ps(out_audio + i + 16, o1);
        _mm512_storeu_ps(out_audio + i + 32, o2);
        _mm512_storeu_ps(out_audio + i + 48, o3);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 a0 = _mm512_loadu_ps(audio + i);
        __m512 b0 = _mm512_load_ps(band + i);
        __m512 m0 = _mm512_loadu_ps(mod_dst + i);
        __m512 o0 = _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0));
        _mm512_storeu_ps(out_audio + i, o0);
    }
    if (i < n) {
        int32_t rem = n - i;
        __mmask16 k = (__mmask16)((1u << (unsigned)rem) - 1u);
        __m512 a0 = _mm512_maskz_loadu_ps(k, audio + i);
        __m512 b0 = _mm512_maskz_loadu_ps(k, band + i);
        __m512 m0 = _mm512_maskz_loadu_ps(k, mod_dst + i);
        __m512 o0 = _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0));
        _mm512_mask_storeu_ps(out_audio + i, k, o0);
    }

    return 0;
}