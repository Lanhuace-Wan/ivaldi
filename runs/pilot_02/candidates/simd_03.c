#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <immintrin.h>

#define HASH_MULT 0x9E3779B97F4A7C15ULL

static inline void myers_scalar_range(
    const uint8_t* text,
    int32_t j_start,
    int32_t j_end,
    const uint64_t Peq[256],
    uint64_t high_bit,
    int32_t k,
    uint64_t* io_pv,
    uint64_t* io_mv,
    int32_t* io_score,
    int64_t* io_count,
    uint64_t* io_hash
) {
    uint64_t Pv = *io_pv;
    uint64_t Mv = *io_mv;
    int32_t score = *io_score;
    int64_t count = *io_count;
    uint64_t acc_hash = *io_hash;

    for (int32_t j = j_start; j < j_end; ++j) {
        uint64_t Eq = Peq[text[j]];
        uint64_t Xv = Eq | Mv;
        uint64_t Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
        uint64_t Ph = Mv | ~(Xh | Pv);
        uint64_t Mh = Pv & Xh;

        if (Ph & high_bit) {
            score++;
        } else if (Mh & high_bit) {
            score--;
        }

        Ph <<= 1;
        Mh <<= 1;
        Pv = Mh | ~(Xv | Ph);
        Mv = Ph & Xv;

        if (score <= k) {
            count++;
            acc_hash += ((uint64_t)j + 1ULL) * HASH_MULT;
        }
    }

    *io_pv = Pv;
    *io_mv = Mv;
    *io_score = score;
    *io_count = count;
    *io_hash = acc_hash;
}

#if defined(__AVX512F__)
#define AVX512_MYERS_STEP(b0_ptr, b4_ptr, idx, s1, s2, s3)              \
    do {                                                                \
        __m512i Eq = _mm512_set_epi64(                                  \
            (long long)Peq[(b4_ptr)[(idx) + (s3)]],                     \
            (long long)Peq[(b4_ptr)[(idx) + (s2)]],                     \
            (long long)Peq[(b4_ptr)[(idx) + (s1)]],                     \
            (long long)Peq[(b4_ptr)[(idx)]],                            \
            (long long)Peq[(b0_ptr)[(idx) + (s3)]],                     \
            (long long)Peq[(b0_ptr)[(idx) + (s2)]],                     \
            (long long)Peq[(b0_ptr)[(idx) + (s1)]],                     \
            (long long)Peq[(b0_ptr)[(idx)]]                             \
        );                                                              \
        __m512i Xv = _mm512_or_si512(Eq, Mv);                           \
        __m512i sum = _mm512_add_epi64(_mm512_and_si512(Eq, Pv), Pv);   \
        __m512i Xh = _mm512_ternarylogic_epi64(sum, Pv, Eq, 0xBE);      \
        __m512i Ph = _mm512_ternarylogic_epi64(Mv, Xh, Pv, 0xF1);       \
        __m512i Mh = _mm512_and_si512(Pv, Xh);                          \
        __mmask8 m_pos = _mm512_test_epi64_mask(Ph, v_high_bit);        \
        __mmask8 m_neg = _mm512_test_epi64_mask(Mh, v_high_bit);        \
        score = _mm512_mask_add_epi64(score, m_pos, score, v_one);      \
        score = _mm512_mask_sub_epi64(score, m_neg, score, v_one);      \
        __m512i Ph_s = _mm512_slli_epi64(Ph, 1);                        \
        __m512i Mh_s = _mm512_slli_epi64(Mh, 1);                        \
        Pv = _mm512_ternarylogic_epi64(Mh_s, Xv, Ph_s, 0xF1);           \
        Mv = _mm512_and_si512(Ph_s, Xv);                                \
    } while (0)
#endif

__declspec(dllexport) int32_t approx_match_kernel(
    const uint8_t* text, int32_t n,
    const uint8_t* pat,  int32_t m,
    int32_t k,
    int64_t* out_count,
    uint64_t* out_hash
) {
    if (m <= 0 || m > 64 || k < 0 || n < 0 ||
        !out_count || !out_hash || !pat || (n > 0 && !text)) {
        return -1;
    }

    *out_count = 0;
    *out_hash = 0;

    if (n == 0) {
        return 0;
    }

    /* When k >= m, dp[m] <= m <= k holds at every position j in 0..n-1. */
    if (k >= m) {
        uint64_t un = (uint64_t)n;
        uint64_t sum_idx = (un * (un + 1ULL)) >> 1;
        *out_count = (int64_t)n;
        *out_hash = sum_idx * HASH_MULT;
        return 0;
    }

    uint64_t Peq[256];
    memset(Peq, 0, sizeof(Peq));
    for (int32_t i = 0; i < m; ++i) {
        Peq[pat[i]] |= (1ULL << i);
    }

    const uint64_t high_bit = 1ULL << (m - 1);
    int64_t count = 0;
    uint64_t acc_hash = 0;

#if defined(__AVX512F__)
    /* Exact dependency horizon: any match of edit distance <= k has length <= m + k. */
    const int32_t halo = m + k;
    if (n >= halo + 512) {
        const int32_t chunk_len = (n - halo) / 8;
        const int32_t total_steps = halo + chunk_len;

        /* 1. Prefix [0, halo) via scalar Myers */
        {
            uint64_t pv0 = ~0ULL;
            uint64_t mv0 = 0ULL;
            int32_t sc0 = m;
            myers_scalar_range(
                text, 0, halo, Peq, high_bit, k,
                &pv0, &mv0, &sc0, &count, &acc_hash
            );
        }

        /* 2. 8-lane AVX-512 Myers over [halo, halo + 8 * chunk_len) */
        const ptrdiff_t s1 = (ptrdiff_t)chunk_len;
        const ptrdiff_t s2 = s1 * 2;
        const ptrdiff_t s3 = s1 * 3;
        const uint8_t* b0 = text;
        const uint8_t* b4 = text + s1 * 4;

        uint64_t lane_base[8];
        for (int L = 0; L < 8; ++L) {
            lane_base[L] = (uint64_t)L * (uint64_t)chunk_len + 1ULL;
        }

        const __m512i v_high_bit = _mm512_set1_epi64((long long)high_bit);
        const __m512i v_one = _mm512_set1_epi64(1LL);
        const __m512i v_k = _mm512_set1_epi64((long long)k);

        __m512i Pv = _mm512_set1_epi64(-1LL);
        __m512i Mv = _mm512_setzero_si512();
        __m512i score = _mm512_set1_epi64((long long)m);

        /* 2a. Warmup phase: t in [0, halo) — no match reporting */
        for (int32_t t = 0; t < halo; ++t) {
            AVX512_MYERS_STEP(b0, b4, t, s1, s2, s3);
        }

        /* 2b. Active reporting phase: t in [halo, halo + chunk_len) */
        for (int32_t t = halo; t < total_steps; ++t) {
            AVX512_MYERS_STEP(b0, b4, t, s1, s2, s3);
            __mmask8 match_mask = _mm512_cmple_epi64_mask(score, v_k);
            if (__builtin_expect(match_mask != 0, 0)) {
                unsigned int mm = (unsigned int)match_mask;
                uint64_t ut = (uint64_t)t;
                do {
                    int lane = __builtin_ctz(mm);
                    mm &= (mm - 1U);
                    count++;
                    acc_hash += (lane_base[lane] + ut) * HASH_MULT;
                } while (mm != 0U);
            }
        }

        /* 3. Tail [halo + 8 * chunk_len, n) continuing directly from lane 7 state */
        const int32_t tail_start = halo + 8 * chunk_len;
        if (tail_start < n) {
            uint64_t pv_arr[8];
            uint64_t mv_arr[8];
            int64_t sc_arr[8];
            _mm512_storeu_si512((void*)pv_arr, Pv);
            _mm512_storeu_si512((void*)mv_arr, Mv);
            _mm512_storeu_si512((void*)sc_arr, score);

            uint64_t pv7 = pv_arr[7];
            uint64_t mv7 = mv_arr[7];
            int32_t sc7 = (int32_t)sc_arr[7];
            myers_scalar_range(
                text, tail_start, n, Peq, high_bit, k,
                &pv7, &mv7, &sc7, &count, &acc_hash
            );
        }

        *out_count = count;
        *out_hash = acc_hash;
        return 0;
    }
#endif

    /* Scalar Myers fallback for short texts or non-AVX-512 targets */
    {
        uint64_t pv = ~0ULL;
        uint64_t mv = 0ULL;
        int32_t sc = m;
        myers_scalar_range(
            text, 0, n, Peq, high_bit, k,
            &pv, &mv, &sc, &count, &acc_hash
        );
    }

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}