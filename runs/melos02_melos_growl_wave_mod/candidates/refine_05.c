#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void* g_scratch_raw = NULL;
static float* g_scratch_aligned = NULL;
static size_t g_scratch_cap_floats = 0;

static float* ensure_scratch_floats(size_t needed_floats) {
    if (needed_floats <= g_scratch_cap_floats && g_scratch_aligned != NULL) {
        return g_scratch_aligned;
    }
    size_t alloc_floats = needed_floats + 64;
    if (alloc_floats < 65536) {
        alloc_floats = 65536;
    }
    void* raw = malloc(alloc_floats * sizeof(float) + 64);
    if (!raw) {
        return NULL;
    }
    free(g_scratch_raw);
    g_scratch_raw = raw;
    uintptr_t addr = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    g_scratch_aligned = (float*)addr;
    g_scratch_cap_floats = alloc_floats;
    return g_scratch_aligned;
}

static inline int check_audio_finite_avx512(const float* audio, int32_t n) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __mmask16 bad = 0;
    int32_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __m512i v0 = _mm512_loadu_si512((const void*)(audio + i));
        __m512i v1 = _mm512_loadu_si512((const void*)(audio + i + 16));
        __m512i v2 = _mm512_loadu_si512((const void*)(audio + i + 32));
        __m512i v3 = _mm512_loadu_si512((const void*)(audio + i + 48));
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v0, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v1, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v2, exp_mask), exp_mask);
        bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v3, exp_mask), exp_mask);
    }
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

static int run_hp4_block8_avx512(
    const float* __restrict audio,
    float* __restrict band,
    int32_t n,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double* out_sq_orig)
{
    double Z[4][8];
    double A[4][4];
    double h[8];
    double B_col[8][4];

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
            B_col[7 - k][0] = s[0];
            B_col[7 - k][1] = s[1];
            B_col[7 - k][2] = s[2];
            B_col[7 - k][3] = s[3];
        }
    }

    int stable = (n >= 16) &&
                 arr_stable(&Z[0][0], 32) &&
                 arr_stable(&A[0][0], 16) &&
                 arr_stable(h, 8) &&
                 arr_stable(&B_col[0][0], 32);

    if (!stable) {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        double sq_orig = 0.0;
        for (int32_t i = 0; i < n; i++) {
            float af = audio[i];
            if (!isfinite(af)) {
                return 0;
            }
            double y = biquad2_step((double)af, b0_1, b1_1, b2_1, a1_1, a2_1,
                                    b0_2, b1_2, b2_2, a1_2, a2_2, s);
            float hf = (float)y;
            band[i] = hf;
            double d = (double)hf;
            sq_orig += d * d;
        }
        *out_sq_orig = sq_orig;
        return 1;
    }

    double H_col[8][8];
    for (int col = 0; col < 8; col++) {
        for (int row = 0; row < col; row++) {
            H_col[col][row] = 0.0;
        }
        for (int row = col; row < 8; row++) {
            H_col[col][row] = h[row - col];
        }
    }

    const __m512d vH0 = _mm512_loadu_pd(H_col[0]);
    const __m512d vH1 = _mm512_loadu_pd(H_col[1]);
    const __m512d vH2 = _mm512_loadu_pd(H_col[2]);
    const __m512d vH3 = _mm512_loadu_pd(H_col[3]);
    const __m512d vH4 = _mm512_loadu_pd(H_col[4]);
    const __m512d vH5 = _mm512_loadu_pd(H_col[5]);
    const __m512d vH6 = _mm512_loadu_pd(H_col[6]);
    const __m512d vH7 = _mm512_loadu_pd(H_col[7]);

    const __m512d vZ0 = _mm512_loadu_pd(Z[0]);
    const __m512d vZ1 = _mm512_loadu_pd(Z[1]);
    const __m512d vZ2 = _mm512_loadu_pd(Z[2]);
    const __m512d vZ3 = _mm512_loadu_pd(Z[3]);

    const __m256d vA0 = _mm256_loadu_pd(A[0]);
    const __m256d vA1 = _mm256_loadu_pd(A[1]);
    const __m256d vA2 = _mm256_loadu_pd(A[2]);
    const __m256d vA3 = _mm256_loadu_pd(A[3]);

    const __m512i vidx1 = _mm512_set1_epi64(1);
    const __m512i vidx2 = _mm512_set1_epi64(2);
    const __m512i vidx3 = _mm512_set1_epi64(3);
    const __m512i vidx4 = _mm512_set1_epi64(4);
    const __m512i vidx5 = _mm512_set1_epi64(5);
    const __m512i vidx6 = _mm512_set1_epi64(6);
    const __m512i vidx7 = _mm512_set1_epi64(7);

    const __m256i exp_mask8 = _mm256_set1_epi32(0x7F800000);
    __mmask8 bad = 0;

    __m256d vS = _mm256_setzero_pd();
    __m512d vsq_orig = _mm512_setzero_pd();

    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(audio + i);
        bad |= _mm256_cmpeq_epi32_mask(_mm256_and_si256(_mm256_castps_si256(va), exp_mask8), exp_mask8);
        __m512d vx = _mm512_cvtps_pd(va);

        // Shared column-broadcasts for both H * x (ZMM) and B * x (YMM)
        __m512d x0 = _mm512_broadcastsd_pd(_mm512_castpd512_pd128(vx));
        __m512d vy0 = _mm512_mul_pd(vH0, x0);
        __m256d bx0 = _mm256_mul_pd(_mm256_loadu_pd(B_col[0]), _mm512_castpd512_pd256(x0));

        __m512d x1 = _mm512_permutexvar_pd(vidx1, vx);
        __m512d vy1 = _mm512_mul_pd(vH1, x1);
        __m256d bx1 = _mm256_mul_pd(_mm256_loadu_pd(B_col[1]), _mm512_castpd512_pd256(x1));

        __m512d x2 = _mm512_permutexvar_pd(vidx2, vx);
        vy0 = _mm512_fmadd_pd(vH2, x2, vy0);
        bx0 = _mm256_fmadd_pd(_mm256_loadu_pd(B_col[2]), _mm512_castpd512_pd256(x2), bx0);

        __m512d x3 = _mm512_permutexvar_pd(vidx3, vx);
        vy1 = _mm512_fmadd_pd(vH3, x3, vy1);
        bx1 = _mm256_fmadd_pd(_mm256_loadu_pd(B_col[3]), _mm512_castpd512_pd256(x3), bx1);

        __m512d x4 = _mm512_permutexvar_pd(vidx4, vx);
        vy0 = _mm512_fmadd_pd(vH4, x4, vy0);
        bx0 = _mm256_fmadd_pd(_mm256_loadu_pd(B_col[4]), _mm512_castpd512_pd256(x4), bx0);

        __m512d x5 = _mm512_permutexvar_pd(vidx5, vx);
        vy1 = _mm512_fmadd_pd(vH5, x5, vy1);
        bx1 = _mm256_fmadd_pd(_mm256_loadu_pd(B_col[5]), _mm512_castpd512_pd256(x5), bx1);

        __m512d x6 = _mm512_permutexvar_pd(vidx6, vx);
        vy0 = _mm512_fmadd_pd(vH6, x6, vy0);
        bx0 = _mm256_fmadd_pd(_mm256_loadu_pd(B_col[6]), _mm512_castpd512_pd256(x6), bx0);

        __m512d x7 = _mm512_permutexvar_pd(vidx7, vx);
        vy1 = _mm512_fmadd_pd(vH7, x7, vy1);
        bx1 = _mm256_fmadd_pd(_mm256_loadu_pd(B_col[7]), _mm512_castpd512_pd256(x7), bx1);

        __m256d bx = _mm256_add_pd(bx0, bx1);

        // Single-broadcast state lanes shared between A * vS (YMM) and Z * vS (ZMM)
        __m512d vS_z = _mm512_castpd256_pd512(vS);
        __m512d vs0 = _mm512_broadcastsd_pd(_mm256_castpd256_pd128(vS));
        __m512d vs1 = _mm512_permutexvar_pd(vidx1, vS_z);
        __m512d vs2 = _mm512_permutexvar_pd(vidx2, vS_z);
        __m512d vs3 = _mm512_permutexvar_pd(vidx3, vS_z);

        __m256d t0 = _mm256_fmadd_pd(vA0, _mm512_castpd512_pd256(vs0), bx);
        __m256d t1 = _mm256_mul_pd(vA2, _mm512_castpd512_pd256(vs2));
        t0 = _mm256_fmadd_pd(vA1, _mm512_castpd512_pd256(vs1), t0);
        t1 = _mm256_fmadd_pd(vA3, _mm512_castpd512_pd256(vs3), t1);
        vS = _mm256_add_pd(t0, t1);

        vy0 = _mm512_fmadd_pd(vs0, vZ0, vy0);
        vy1 = _mm512_fmadd_pd(vs1, vZ1, vy1);
        vy0 = _mm512_fmadd_pd(vs2, vZ2, vy0);
        vy1 = _mm512_fmadd_pd(vs3, vZ3, vy1);
        __m512d vy = _mm512_add_pd(vy0, vy1);

        __m256 hf = _mm512_cvtpd_ps(vy);
        _mm256_storeu_ps(band + i, hf);

        __m512d hf_d = _mm512_cvtps_pd(hf);
        vsq_orig = _mm512_fmadd_pd(hf_d, hf_d, vsq_orig);
    }

    if (bad != 0) {
        return 0;
    }

    double sq_orig = _mm512_reduce_add_pd(vsq_orig);
    if (i < n) {
        double s[4];
        _mm256_storeu_pd(s, vS);
        for (; i < n; i++) {
            float af = audio[i];
            if (!isfinite(af)) {
                return 0;
            }
            double y = biquad2_step((double)af, b0_1, b1_1, b2_1, a1_1, a2_1,
                                    b0_2, b1_2, b2_2, a1_2, a2_2, s);
            float hf = (float)y;
            band[i] = hf;
            double d = (double)hf;
            sq_orig += d * d;
        }
    }
    *out_sq_orig = sq_orig;
    return 1;
}

static inline double compute_sum_lfo_avx512(int32_t n, float step) {
    const __m512 vstep = _mm512_set1_ps(step);
    const __m512i vone = _mm512_set1_epi32(1);
    const __m512 v16_f = _mm512_set1_ps(16.0f);
    const __m512 v64_f = _mm512_set1_ps(64.0f);
    const __m512 vbase_f = _mm512_setr_ps(
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
        8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f);

    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();

    __m512 vf0 = vbase_f;
    __m512 vf1 = _mm512_add_ps(vf0, v16_f);
    __m512 vf2 = _mm512_add_ps(vf1, v16_f);
    __m512 vf3 = _mm512_add_ps(vf2, v16_f);

    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i b0 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(vf0, vstep)), vone);
        __m512i b1 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(vf1, vstep)), vone);
        __m512i b2 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(vf2, vstep)), vone);
        __m512i b3 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(vf3, vstep)), vone);
        acc0 = _mm512_add_epi32(acc0, b0);
        acc1 = _mm512_add_epi32(acc1, b1);
        acc2 = _mm512_add_epi32(acc2, b2);
        acc3 = _mm512_add_epi32(acc3, b3);
        vf0 = _mm512_add_ps(vf0, v64_f);
        vf1 = _mm512_add_ps(vf1, v64_f);
        vf2 = _mm512_add_ps(vf2, v64_f);
        vf3 = _mm512_add_ps(vf3, v64_f);
    }

    acc0 = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));

    for (; i + 16 <= n; i += 16) {
        __m512i b0 = _mm512_and_si512(_mm512_cvttps_epi32(_mm512_mul_ps(vf0, vstep)), vone);
        acc0 = _mm512_add_epi32(acc0, b0);
        vf0 = _mm512_add_ps(vf0, v16_f);
    }

    int32_t total_ones = _mm512_reduce_add_epi32(acc0);
    for (; i < n; i++) {
        total_ones += ((int32_t)((float)i * step)) & 1;
    }
    return (double)n - 2.0 * (double)total_ones;
}

static double run_drift_gather_avx512(
    const float* __restrict band,
    float* __restrict mod_dst,
    int32_t n,
    float step,
    double mean_lfo,
    double half_diff,
    double b0, double b1, double b2, double a1, double a2)
{
    double Z[2][8];
    double A[2][2];
    double h[8];
    double B_col[8][2];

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
            B_col[7 - k][0] = s0;
            B_col[7 - k][1] = s1;
        }
    }

    int stable = arr_stable(&Z[0][0], 16) &&
                 arr_stable(&A[0][0], 4) &&
                 arr_stable(h, 8) &&
                 arr_stable(&B_col[0][0], 16);

    const double max_idx = (double)(n - 1);
    const int32_t lfo0 = 1 - 2 * (((int32_t)(0.0f * step)) & 1);

    if (!stable) {
        double s0 = 0.0, s1 = 0.0;
        int32_t cumsum_m = -lfo0;
        double sq_new = 0.0;
        for (int32_t i = 0; i < n; i++) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            cumsum_m += (1 - 2 * bit);
            double raw_d = ((double)cumsum_m - (double)i * mean_lfo) * half_diff;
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

    double H_col[8][8];
    for (int col = 0; col < 8; col++) {
        for (int row = 0; row < col; row++) {
            H_col[col][row] = 0.0;
        }
        for (int row = col; row < 8; row++) {
            H_col[col][row] = h[row - col];
        }
    }

    const __m512d vzero_d = _mm512_setzero_pd();
    const __m512d vmax_idx_d = _mm512_set1_pd(max_idx);
    const __m512d vmean_lfo = _mm512_set1_pd(mean_lfo);
    const __m512d vhalf_diff = _mm512_set1_pd(half_diff);
    const __m512d v8_d = _mm512_set1_pd(8.0);

    const __m512d vH0 = _mm512_loadu_pd(H_col[0]);
    const __m512d vH1 = _mm512_loadu_pd(H_col[1]);
    const __m512d vH2 = _mm512_loadu_pd(H_col[2]);
    const __m512d vH3 = _mm512_loadu_pd(H_col[3]);
    const __m512d vH4 = _mm512_loadu_pd(H_col[4]);
    const __m512d vH5 = _mm512_loadu_pd(H_col[5]);
    const __m512d vH6 = _mm512_loadu_pd(H_col[6]);
    const __m512d vH7 = _mm512_loadu_pd(H_col[7]);

    const __m512d vZ0 = _mm512_loadu_pd(Z[0]);
    const __m512d vZ1 = _mm512_loadu_pd(Z[1]);
    const __m128d vA0 = _mm_loadu_pd(A[0]);
    const __m128d vA1 = _mm_loadu_pd(A[1]);

    const __m512i vidx1 = _mm512_set1_epi64(1);
    const __m512i vidx2 = _mm512_set1_epi64(2);
    const __m512i vidx3 = _mm512_set1_epi64(3);
    const __m512i vidx4 = _mm512_set1_epi64(4);
    const __m512i vidx5 = _mm512_set1_epi64(5);
    const __m512i vidx6 = _mm512_set1_epi64(6);
    const __m512i vidx7 = _mm512_set1_epi64(7);

    const __m256 vstep8 = _mm256_set1_ps(step);
    const __m256 v8_f = _mm256_set1_ps(8.0f);
    const __m256i vone8 = _mm256_set1_epi32(1);
    const __m256i v14_8 = _mm256_set1_epi32(14);
    const __m256i v3_idx = _mm256_set1_epi32(3);
    const __m256i v7_idx = _mm256_set1_epi32(7);

    __m256 fi = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    __m512d i_d = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    __m256i vrunning = _mm256_set1_epi32(-lfo0);

    __m128d vS = _mm_setzero_pd();
    __m512d vsq_new = _mm512_setzero_pd();

    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        // 1. Exact IEEE f32 square LFO -> int32 {+1, -1}
        __m256i bit = _mm256_and_si256(_mm256_cvttps_epi32(_mm256_mul_ps(fi, vstep8)), vone8);
        __m256i lfo_i = _mm256_sub_epi32(vone8, _mm256_add_epi32(bit, bit));

        // 2. Exact 8-lane int32 inclusive prefix sum
        __m256i p = _mm256_add_epi32(lfo_i, _mm256_slli_si256(lfo_i, 4));
        p = _mm256_add_epi32(p, _mm256_slli_si256(p, 8));
        p = _mm256_add_epi32(p, _mm256_maskz_permutexvar_epi32(0xF0, v3_idx, p));
        __m256i cumsum_m = _mm256_add_epi32(p, vrunning);
        vrunning = _mm256_permutexvar_epi32(v7_idx, cumsum_m);

        // 3. raw_drift = (cumsum_m - i * mean_lfo) * half_diff
        __m512d d = _mm512_fnmadd_pd(i_d, vmean_lfo, _mm512_cvtepi32_pd(cumsum_m));
        __m512d vx = _mm512_mul_pd(d, vhalf_diff);

        // 4. Block-8 AVX-512 hp2_sos filter via shared column broadcasts
        __m512d x0 = _mm512_broadcastsd_pd(_mm512_castpd512_pd128(vx));
        __m512d vy0 = _mm512_mul_pd(vH0, x0);
        __m128d bx0 = _mm_mul_pd(_mm_loadu_pd(B_col[0]), _mm512_castpd512_pd128(x0));

        __m512d x1 = _mm512_permutexvar_pd(vidx1, vx);
        __m512d vy1 = _mm512_mul_pd(vH1, x1);
        __m128d bx1 = _mm_mul_pd(_mm_loadu_pd(B_col[1]), _mm512_castpd512_pd128(x1));

        __m512d x2 = _mm512_permutexvar_pd(vidx2, vx);
        vy0 = _mm512_fmadd_pd(vH2, x2, vy0);
        bx0 = _mm_fmadd_pd(_mm_loadu_pd(B_col[2]), _mm512_castpd512_pd128(x2), bx0);

        __m512d x3 = _mm512_permutexvar_pd(vidx3, vx);
        vy1 = _mm512_fmadd_pd(vH3, x3, vy1);
        bx1 = _mm_fmadd_pd(_mm_loadu_pd(B_col[3]), _mm512_castpd512_pd128(x3), bx1);

        __m512d x4 = _mm512_permutexvar_pd(vidx4, vx);
        vy0 = _mm512_fmadd_pd(vH4, x4, vy0);
        bx0 = _mm_fmadd_pd(_mm_loadu_pd(B_col[4]), _mm512_castpd512_pd128(x4), bx0);

        __m512d x5 = _mm512_permutexvar_pd(vidx5, vx);
        vy1 = _mm512_fmadd_pd(vH5, x5, vy1);
        bx1 = _mm_fmadd_pd(_mm_loadu_pd(B_col[5]), _mm512_castpd512_pd128(x5), bx1);

        __m512d x6 = _mm512_permutexvar_pd(vidx6, vx);
        vy0 = _mm512_fmadd_pd(vH6, x6, vy0);
        bx0 = _mm_fmadd_pd(_mm_loadu_pd(B_col[6]), _mm512_castpd512_pd128(x6), bx0);

        __m512d x7 = _mm512_permutexvar_pd(vidx7, vx);
        vy1 = _mm512_fmadd_pd(vH7, x7, vy1);
        bx1 = _mm_fmadd_pd(_mm_loadu_pd(B_col[7]), _mm512_castpd512_pd128(x7), bx1);

        __m128d bx = _mm_add_pd(bx0, bx1);

        __m512d vS_z = _mm512_castpd128_pd512(vS);
        __m512d vs0 = _mm512_broadcastsd_pd(vS);
        __m512d vs1 = _mm512_permutexvar_pd(vidx1, vS_z);

        vS = _mm_fmadd_pd(vA1, _mm512_castpd512_pd128(vs1),
                          _mm_fmadd_pd(vA0, _mm512_castpd512_pd128(vs0), bx));

        vy0 = _mm512_fmadd_pd(vs0, vZ0, vy0);
        vy1 = _mm512_fmadd_pd(vs1, vZ1, vy1);
        __m512d vy = _mm512_add_pd(vy0, vy1);

        // 5. Clamped linear gather: fast-path 16-float contiguous window + vpermps
        __m512d idx = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(i_d, vy), vzero_d), vmax_idx_d);
        __m256i i0 = _mm512_cvttpd_epi32(idx);
        __m256 frac = _mm512_cvtpd_ps(_mm512_sub_pd(idx, _mm512_cvtepi32_pd(i0)));

        __m256i vbase = _mm256_broadcastd_epi32(_mm256_castsi256_si128(i0));
        __m256i diff = _mm256_sub_epi32(i0, vbase);
        __m256 bv0, bv1;
        if (__builtin_expect(_mm256_cmpgt_epu32_mask(diff, v14_8) == 0, 1)) {
            int32_t base = _mm256_cvtsi256_si32(i0);
            __m512 win = _mm512_loadu_ps(band + base);
            __m512i off0 = _mm512_castsi256_si512(diff);
            __m512i off1 = _mm512_castsi256_si512(_mm256_add_epi32(diff, vone8));
            bv0 = _mm512_castps512_ps256(_mm512_permutexvar_ps(off0, win));
            bv1 = _mm512_castps512_ps256(_mm512_permutexvar_ps(off1, win));
        } else {
            __m512i g = _mm512_i32gather_epi64(i0, (const void*)band, 4);
            bv0 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(g));
            bv1 = _mm256_castsi256_ps(_mm512_cvtepi64_epi32(_mm512_srli_epi64(g, 32)));
        }

        __m256 mv = _mm256_fmadd_ps(_mm256_sub_ps(bv1, bv0), frac, bv0);
        _mm256_storeu_ps(mod_dst + i, mv);

        __m512d mv_d = _mm512_cvtps_pd(mv);
        vsq_new = _mm512_fmadd_pd(mv_d, mv_d, vsq_new);

        fi = _mm256_add_ps(fi, v8_f);
        i_d = _mm512_add_pd(i_d, v8_d);
    }

    double sq_new = _mm512_reduce_add_pd(vsq_new);
    if (i < n) {
        double s_arr[2];
        _mm_storeu_pd(s_arr, vS);
        double s0 = s_arr[0];
        double s1 = s_arr[1];
        int32_t cumsum_m = _mm256_cvtsi256_si32(vrunning);
        for (; i < n; i++) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            cumsum_m += (1 - 2 * bit);
            double raw_d = ((double)cumsum_m - (double)i * mean_lfo) * half_diff;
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
    // 1. Strict domain contract & runtime deopt guards (no buffer reads/writes on failure)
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

    for (int i = 0; i < 12; i++) {
        if (!isfinite(hp4_sos[i])) {
            return -1;
        }
    }
    for (int i = 0; i < 6; i++) {
        if (!isfinite(hp2_sos[i])) {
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

    // 2. Acquire reusable 64-byte-aligned scratch buffer
    // Needs n + 16 floats for band[] (16-float sentinel pad for contiguous window loads).
    int aliased = (out_audio == audio);
    size_t band_stride = ((size_t)n + 16u + 15u) & ~(size_t)15u;
    size_t total_floats = aliased ? (band_stride + (size_t)n + 16u) : band_stride;
    float* scratch = ensure_scratch_floats(total_floats);
    if (!scratch) {
        return -1;
    }
    float* band = scratch;
    float* mod_dst = aliased ? (scratch + band_stride) : out_audio;

    // 3. Stage 1: Fused audio finiteness check + 4th-order HPF split + sq_orig
    // Writes ONLY to internal scratch `band[]`; `out_audio` is untouched if any NaN/Inf is found.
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
    if (!run_hp4_block8_avx512(
            audio, band, n,
            b0_1, b1_1, b2_1, a1_1, a2_1,
            b0_2, b1_2, b2_2, a1_2, a2_2,
            &sq_orig)) {
        return -1;
    }

    // 16-float sentinel pad for branchless window loads & adjacent-pair gather at i0 == n - 1
    _mm512_storeu_ps(band + n, _mm512_set1_ps(band[n - 1]));

    // 4. Stage 2: Exact f32-step Square LFO mean
    float step = (float)(2.0 * lfo_freq / (double)sample_rate);
    double sum_lfo = compute_sum_lfo_avx512(n, step);
    double mean_lfo = sum_lfo / (double)n;
    double exp_arg = strength * (100.0 / 1200.0);
    double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));

    // 5. Stages 3 & 4: Fused Drift + optional 20Hz HPF + Clamped Linear Gather + sq_new
    double sq_new = 0.0;
    if (n > 100) {
        double inv_a0_h2 = 1.0 / hp2_sos[3];
        double hb0 = hp2_sos[0] * inv_a0_h2;
        double hb1 = hp2_sos[1] * inv_a0_h2;
        double hb2 = hp2_sos[2] * inv_a0_h2;
        double ha1 = hp2_sos[4] * inv_a0_h2;
        double ha2 = hp2_sos[5] * inv_a0_h2;

        sq_new = run_drift_gather_avx512(
            band, mod_dst, n, step, mean_lfo, half_diff,
            hb0, hb1, hb2, ha1, ha2);
    } else {
        const double max_idx = (double)(n - 1);
        const int32_t lfo0 = 1 - 2 * (((int32_t)(0.0f * step)) & 1);
        int32_t cumsum_m = -lfo0;
        for (int32_t i = 0; i < n; i++) {
            int32_t bit = ((int32_t)((float)i * step)) & 1;
            cumsum_m += (1 - 2 * bit);
            double drift = ((double)cumsum_m - (double)i * mean_lfo) * half_diff;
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

    // 6. Stage 5: f64 RMS compensation + AVX-512 FMA complement mix (backward for L2 locality)
    double inv_n = 1.0 / (double)n;
    double rms_orig = sqrt(sq_orig * inv_n);
    double rms_new = sqrt(sq_new * inv_n);
    float scale = (rms_new > 1e-10) ? (float)(rms_orig / rms_new) : 1.0f;

    const __m512 vscale = _mm512_set1_ps(scale);
    int32_t i = n;
    int32_t tail = n & 15;
    if (tail > 0) {
        i -= tail;
        __mmask16 k = (__mmask16)((1u << (unsigned)tail) - 1u);
        __m512 a0 = _mm512_maskz_loadu_ps(k, audio + i);
        __m512 b0 = _mm512_maskz_loadu_ps(k, band + i);
        __m512 m0 = _mm512_maskz_loadu_ps(k, mod_dst + i);
        __m512 o0 = _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0));
        _mm512_mask_storeu_ps(out_audio + i, k, o0);
    }
    if (i >= 16 && (i & 16)) {
        i -= 16;
        __m512 a0 = _mm512_loadu_ps(audio + i);
        __m512 b0 = _mm512_loadu_ps(band + i);
        __m512 m0 = _mm512_loadu_ps(mod_dst + i);
        __m512 o0 = _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0));
        _mm512_storeu_ps(out_audio + i, o0);
    }
    for (i -= 32; i >= 0; i -= 32) {
        __m512 a0 = _mm512_loadu_ps(audio + i);
        __m512 b0 = _mm512_loadu_ps(band + i);
        __m512 m0 = _mm512_loadu_ps(mod_dst + i);
        __m512 a1 = _mm512_loadu_ps(audio + i + 16);
        __m512 b1 = _mm512_loadu_ps(band + i + 16);
        __m512 m1 = _mm512_loadu_ps(mod_dst + i + 16);

        __m512 o0 = _mm512_fmadd_ps(m0, vscale, _mm512_sub_ps(a0, b0));
        __m512 o1 = _mm512_fmadd_ps(m1, vscale, _mm512_sub_ps(a1, b1));

        _mm512_storeu_ps(out_audio + i, o0);
        _mm512_storeu_ps(out_audio + i + 16, o1);
    }

    return 0;
}