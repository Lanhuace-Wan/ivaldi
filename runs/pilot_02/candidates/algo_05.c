#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <immintrin.h>

#define HASH_MAGIC 0x9E3779B97F4A7C15ULL

static inline void myers_scalar_range(
    const uint8_t* text,
    int64_t start,
    int64_t end,
    const uint64_t Peq[256],
    uint32_t shift,
    int32_t k,
    uint64_t Pv,
    uint64_t Mv,
    int32_t score,
    int64_t* io_count,
    uint64_t* io_hash
) {
    int64_t count = *io_count;
    uint64_t acc_hash = *io_hash;
    uint64_t cur_hash = (uint64_t)(start + 1) * HASH_MAGIC;

    for (int64_t j = start; j < end; j++) {
        uint64_t Eq = Peq[text[j]];
        uint64_t Xv = Eq | Mv;
        uint64_t t1 = Eq & Pv;
        uint64_t not_Pv_or_Eq = ~(Pv | Eq);
        uint64_t S = t1 + Pv;
        uint64_t Ph = Mv | ((~S) & not_Pv_or_Eq);
        uint64_t Mh = ((~S) & Pv) | t1;

        score += (int32_t)((Ph >> shift) & 1ULL) - (int32_t)((Mh >> shift) & 1ULL);

        uint64_t Ph1 = Ph << 1;
        uint64_t Mh1 = Mh << 1;
        Pv = Mh1 | ((~Ph1) & (~Xv));
        Mv = Ph1 & Xv;

        int32_t hit = (score <= k);
        count += (int64_t)hit;
        acc_hash += hit ? cur_hash : 0ULL;
        cur_hash += HASH_MAGIC;
    }

    *io_count = count;
    *io_hash = acc_hash;
}

static inline void exact_match_fast(
    const uint8_t* text, int64_t n,
    const uint8_t* pat,  int64_t m,
    int64_t* out_count,
    uint64_t* out_hash
) {
    int64_t count = 0;
    uint64_t acc_hash = 0;

    if (n < m) {
        *out_count = 0;
        *out_hash = 0;
        return;
    }

    if (m == 1) {
        uint8_t c0 = pat[0];
        int64_t pos = 0;
#if defined(__AVX2__)
        __m256i v_pat = _mm256_set1_epi8((char)c0);
        for (; pos + 32 <= n; pos += 32) {
            __m256i v_txt = _mm256_loadu_si256((const __m256i*)(text + pos));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v_txt, v_pat));
            while (mask != 0U) {
                uint32_t tz = (uint32_t)__builtin_ctz(mask);
                mask &= mask - 1U;
                count++;
                acc_hash += (uint64_t)(pos + (int64_t)tz + 1) * HASH_MAGIC;
            }
        }
#endif
        for (; pos < n; pos++) {
            if (text[pos] == c0) {
                count++;
                acc_hash += (uint64_t)(pos + 1) * HASH_MAGIC;
            }
        }
        *out_count = count;
        *out_hash = acc_hash;
        return;
    }

    int64_t limit = n - m; /* inclusive last start index */
    uint8_t first = pat[0];
    uint8_t last = pat[m - 1];
    int64_t pos = 0;

#if defined(__AVX2__)
    __m256i v_first = _mm256_set1_epi8((char)first);
    __m256i v_last  = _mm256_set1_epi8((char)last);
    for (; pos + 31 <= limit; pos += 32) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(text + pos));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(text + pos + m - 1));
        __m256i eq = _mm256_and_si256(_mm256_cmpeq_epi8(v0, v_first), _mm256_cmpeq_epi8(v1, v_last));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        while (mask != 0U) {
            uint32_t tz = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1U;
            int64_t start = pos + (int64_t)tz;
            if (m == 2 || memcmp(text + start + 1, pat + 1, (size_t)(m - 2)) == 0) {
                count++;
                acc_hash += (uint64_t)(start + m) * HASH_MAGIC;
            }
        }
    }
#endif
    for (; pos <= limit; pos++) {
        if (text[pos] == first && text[pos + m - 1] == last) {
            if (m == 2 || memcmp(text + pos + 1, pat + 1, (size_t)(m - 2)) == 0) {
                count++;
                acc_hash += (uint64_t)(pos + m) * HASH_MAGIC;
            }
        }
    }

    *out_count = count;
    *out_hash = acc_hash;
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define MYERS_AVX512_WARMUP_STEP(Eq) do { \
    __m512i Xv = _mm512_or_si512((Eq), Mv); \
    __m512i t1 = _mm512_and_si512((Eq), Pv); \
    __m512i Pv_or_Eq = _mm512_or_si512(Pv, (Eq)); \
    __m512i S = _mm512_add_epi64(t1, Pv); \
    __m512i Ph = _mm512_ternarylogic_epi64(Mv, S, Pv_or_Eq, 0xF1); \
    __m512i Mh = _mm512_ternarylogic_epi64(Pv, S, t1, 0xBA); \
    __mmask8 pm = _mm512_test_epi64_mask(Ph, v_high_bit); \
    __mmask8 mm = _mm512_test_epi64_mask(Mh, v_high_bit); \
    score = _mm512_mask_add_epi64(score, pm, score, ones); \
    score = _mm512_mask_sub_epi64(score, mm, score, ones); \
    __m512i Ph1 = _mm512_slli_epi64(Ph, 1); \
    __m512i Mh1 = _mm512_slli_epi64(Mh, 1); \
    Pv = _mm512_ternarylogic_epi64(Mh1, Xv, Ph1, 0xF1); \
    Mv = _mm512_and_si512(Ph1, Xv); \
} while (0)

#define MYERS_AVX512_MAIN_STEP(Eq) do { \
    __m512i Xv = _mm512_or_si512((Eq), Mv); \
    __m512i t1 = _mm512_and_si512((Eq), Pv); \
    __m512i Pv_or_Eq = _mm512_or_si512(Pv, (Eq)); \
    __m512i S = _mm512_add_epi64(t1, Pv); \
    __m512i Ph = _mm512_ternarylogic_epi64(Mv, S, Pv_or_Eq, 0xF1); \
    __m512i Mh = _mm512_ternarylogic_epi64(Pv, S, t1, 0xBA); \
    __mmask8 pm = _mm512_test_epi64_mask(Ph, v_high_bit); \
    __mmask8 mm = _mm512_test_epi64_mask(Mh, v_high_bit); \
    score = _mm512_mask_add_epi64(score, pm, score, ones); \
    score = _mm512_mask_sub_epi64(score, mm, score, ones); \
    __m512i Ph1 = _mm512_slli_epi64(Ph, 1); \
    __m512i Mh1 = _mm512_slli_epi64(Mh, 1); \
    Pv = _mm512_ternarylogic_epi64(Mh1, Xv, Ph1, 0xF1); \
    Mv = _mm512_and_si512(Ph1, Xv); \
    __mmask8 hm = _mm512_cmple_epi64_mask(score, v_k); \
    v_count = _mm512_mask_add_epi64(v_count, hm, v_count, ones); \
    v_hash  = _mm512_mask_add_epi64(v_hash,  hm, v_hash,  v_cur_hash); \
    v_cur_hash = _mm512_add_epi64(v_cur_hash, v_magic); \
} while (0)
#endif

__declspec(dllexport) int32_t approx_match_kernel(
    const uint8_t* text, int32_t n,
    const uint8_t* pat,  int32_t m,
    int32_t k,
    int64_t* out_count,
    uint64_t* out_hash
) {
    /* Strict contract & deopt guard */
    if (m <= 0 || m > 64 || k < 0 || n < 0 || !out_count || !out_hash || !pat || (n > 0 && !text)) {
        return -1;
    }

    if (n == 0) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    /* Fast path: k >= m implies every text position matches (dp[m] <= m <= k) */
    if (k >= m) {
        uint64_t un = (uint64_t)n;
        uint64_t sum_idx = (un * (un + 1ULL)) >> 1;
        *out_count = (int64_t)n;
        *out_hash = sum_idx * HASH_MAGIC;
        return 0;
    }

    /* Fast path: k == 0 exact matching */
    if (k == 0) {
        exact_match_fast(text, (int64_t)n, pat, (int64_t)m, out_count, out_hash);
        return 0;
    }

    /* Build Myers 64-bit pattern equality bitmask table */
    uint64_t Peq[256];
    memset(Peq, 0, sizeof(Peq));
    for (int32_t i = 0; i < m; i++) {
        Peq[pat[i]] |= (1ULL << (uint32_t)i);
    }

    uint32_t shift = (uint32_t)(m - 1);
    int64_t count = 0;
    uint64_t acc_hash = 0;

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    /* 8-lane chunk-parallel AVX-512 Myers when text is large enough to amortize overlap */
    if (n >= 1024) {
        int64_t chunk_len = (int64_t)n / 8;
        int64_t overlap = (int64_t)m + (int64_t)k - 1; /* <= 126 < 128 <= chunk_len */
        uint64_t high_bit = 1ULL << shift;

        __m512i Pv = _mm512_set1_epi64(-1LL);
        __m512i Mv = _mm512_setzero_si512();
        __m512i score = _mm512_set1_epi64((long long)m);
        __m512i v_high_bit = _mm512_set1_epi64((long long)high_bit);
        __m512i ones = _mm512_set1_epi64(1LL);
        __m512i v_k = _mm512_set1_epi64((long long)k);
        __m512i v_magic = _mm512_set1_epi64((long long)HASH_MAGIC);
        __m512i v_count = _mm512_setzero_si512();
        __m512i v_hash  = _mm512_setzero_si512();

        /* Warmup lanes 1..7 across [c*chunk_len - overlap .. c*chunk_len - 1] */
        for (int64_t w = 0; w < overlap; w++) {
            int64_t off = w - overlap;
            __m512i Eq = _mm512_set_epi64(
                (long long)Peq[text[7 * chunk_len + off]],
                (long long)Peq[text[6 * chunk_len + off]],
                (long long)Peq[text[5 * chunk_len + off]],
                (long long)Peq[text[4 * chunk_len + off]],
                (long long)Peq[text[3 * chunk_len + off]],
                (long long)Peq[text[2 * chunk_len + off]],
                (long long)Peq[text[1 * chunk_len + off]],
                (long long)Peq[text[0]]
            );
            MYERS_AVX512_WARMUP_STEP(Eq);
        }

        /* Reset lane 0 to clean initial state before main pass */
        Pv    = _mm512_mask_mov_epi64(Pv,    0x01, _mm512_set1_epi64(-1LL));
        Mv    = _mm512_mask_mov_epi64(Mv,    0x01, _mm512_setzero_si512());
        score = _mm512_mask_mov_epi64(score, 0x01, _mm512_set1_epi64((long long)m));

        __m512i v_cur_hash = _mm512_set_epi64(
            (long long)((uint64_t)(7 * chunk_len + 1) * HASH_MAGIC),
            (long long)((uint64_t)(6 * chunk_len + 1) * HASH_MAGIC),
            (long long)((uint64_t)(5 * chunk_len + 1) * HASH_MAGIC),
            (long long)((uint64_t)(4 * chunk_len + 1) * HASH_MAGIC),
            (long long)((uint64_t)(3 * chunk_len + 1) * HASH_MAGIC),
            (long long)((uint64_t)(2 * chunk_len + 1) * HASH_MAGIC),
            (long long)((uint64_t)(1 * chunk_len + 1) * HASH_MAGIC),
            (long long)(1ULL * HASH_MAGIC)
        );

        int64_t step = 0;
        for (; step + 8 <= chunk_len; step += 8) {
            const uint8_t* base = text + step;
            uint64_t w0, w1, w2, w3, w4, w5, w6, w7;
            memcpy(&w0, base, 8);
            memcpy(&w1, base + chunk_len, 8);
            memcpy(&w2, base + 2 * chunk_len, 8);
            memcpy(&w3, base + 3 * chunk_len, 8);
            memcpy(&w4, base + 4 * chunk_len, 8);
            memcpy(&w5, base + 5 * chunk_len, 8);
            memcpy(&w6, base + 6 * chunk_len, 8);
            memcpy(&w7, base + 7 * chunk_len, 8);

            for (int b = 0; b < 8; b++) {
                __m512i Eq = _mm512_set_epi64(
                    (long long)Peq[w7 & 0xFFU],
                    (long long)Peq[w6 & 0xFFU],
                    (long long)Peq[w5 & 0xFFU],
                    (long long)Peq[w4 & 0xFFU],
                    (long long)Peq[w3 & 0xFFU],
                    (long long)Peq[w2 & 0xFFU],
                    (long long)Peq[w1 & 0xFFU],
                    (long long)Peq[w0 & 0xFFU]
                );
                w0 >>= 8; w1 >>= 8; w2 >>= 8; w3 >>= 8;
                w4 >>= 8; w5 >>= 8; w6 >>= 8; w7 >>= 8;
                MYERS_AVX512_MAIN_STEP(Eq);
            }
        }

        for (; step < chunk_len; step++) {
            const uint8_t* base = text + step;
            __m512i Eq = _mm512_set_epi64(
                (long long)Peq[base[7 * chunk_len]],
                (long long)Peq[base[6 * chunk_len]],
                (long long)Peq[base[5 * chunk_len]],
                (long long)Peq[base[4 * chunk_len]],
                (long long)Peq[base[3 * chunk_len]],
                (long long)Peq[base[2 * chunk_len]],
                (long long)Peq[base[1 * chunk_len]],
                (long long)Peq[base[0]]
            );
            MYERS_AVX512_MAIN_STEP(Eq);
        }

        int64_t cnt_lanes[8];
        uint64_t hash_lanes[8];
        _mm512_storeu_si512((void*)cnt_lanes, v_count);
        _mm512_storeu_si512((void*)hash_lanes, v_hash);
        for (int i = 0; i < 8; i++) {
            count += cnt_lanes[i];
            acc_hash += hash_lanes[i];
        }

        int64_t done = 8 * chunk_len;
        if (done < (int64_t)n) {
            uint64_t pv_lanes[8], mv_lanes[8];
            int64_t sc_lanes[8];
            _mm512_storeu_si512((void*)pv_lanes, Pv);
            _mm512_storeu_si512((void*)mv_lanes, Mv);
            _mm512_storeu_si512((void*)sc_lanes, score);
            myers_scalar_range(
                text, done, (int64_t)n, Peq, shift, k,
                pv_lanes[7], mv_lanes[7], (int32_t)sc_lanes[7],
                &count, &acc_hash
            );
        }

        *out_count = count;
        *out_hash = acc_hash;
        return 0;
    }
#endif

    myers_scalar_range(
        text, 0, (int64_t)n, Peq, shift, k,
        ~0ULL, 0ULL, m,
        &count, &acc_hash
    );

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}