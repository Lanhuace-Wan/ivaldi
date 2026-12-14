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

    for (int64_t j = start; j < end; ++j) {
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

static inline void myers_scalar_warmup(
    const uint8_t* text,
    int64_t start,
    int64_t end,
    const uint64_t Peq[256],
    uint32_t shift,
    uint64_t* io_Pv,
    uint64_t* io_Mv,
    int32_t* io_score
) {
    uint64_t Pv = *io_Pv;
    uint64_t Mv = *io_Mv;
    int32_t score = *io_score;

    for (int64_t j = start; j < end; ++j) {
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
    }

    *io_Pv = Pv;
    *io_Mv = Mv;
    *io_score = score;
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
#if defined(__AVX512F__) && defined(__AVX512BW__)
        __m512i v_pat = _mm512_set1_epi8((char)c0);
        for (; pos + 64 <= n; pos += 64) {
            __m512i v_txt = _mm512_loadu_si512((const void*)(text + pos));
            uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v_txt, v_pat);
            while (mask != 0ULL) {
                uint32_t tz = (uint32_t)__builtin_ctzll(mask);
                mask &= mask - 1ULL;
                count++;
                acc_hash += (uint64_t)(pos + (int64_t)tz + 1) * HASH_MAGIC;
            }
        }
#elif defined(__AVX2__)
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
        for (; pos < n; ++pos) {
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
    int64_t mid = m >> 1;
    uint8_t mid_c = pat[mid];
    int64_t pos = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    __m512i v_first = _mm512_set1_epi8((char)first);
    __m512i v_last  = _mm512_set1_epi8((char)last);
    __m512i v_mid   = _mm512_set1_epi8((char)mid_c);
    for (; pos + 63 <= limit; pos += 64) {
        __m512i v0 = _mm512_loadu_si512((const void*)(text + pos));
        __m512i v1 = _mm512_loadu_si512((const void*)(text + pos + m - 1));
        __mmask64 eq = _mm512_cmpeq_epi8_mask(v0, v_first);
        eq = _mm512_mask_cmpeq_epi8_mask(eq, v1, v_last);
        if (eq != 0) {
            if (m >= 3) {
                __m512i vm = _mm512_loadu_si512((const void*)(text + pos + mid));
                eq = _mm512_mask_cmpeq_epi8_mask(eq, vm, v_mid);
            }
            uint64_t mask = (uint64_t)eq;
            while (mask != 0ULL) {
                uint32_t tz = (uint32_t)__builtin_ctzll(mask);
                mask &= mask - 1ULL;
                int64_t start = pos + (int64_t)tz;
                if (m <= 3 || memcmp(text + start + 1, pat + 1, (size_t)(m - 2)) == 0) {
                    count++;
                    acc_hash += (uint64_t)(start + m) * HASH_MAGIC;
                }
            }
        }
    }
#elif defined(__AVX2__)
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
    for (; pos <= limit; ++pos) {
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

static void myers_avx512_range(
    const uint8_t* text,
    int64_t range_start,
    int64_t n,
    const uint64_t Peq[256],
    int32_t m,
    int32_t k,
    int64_t* io_count,
    uint64_t* io_hash
) {
    uint32_t shift = (uint32_t)(m - 1);
    int64_t rem = n - range_start;
    if (rem <= 0) {
        return;
    }

    int64_t overlap = (int64_t)m + (int64_t)k - 1;
    if (rem < 1024) {
        uint64_t Pv = ~0ULL;
        uint64_t Mv = 0ULL;
        int32_t score = m;
        int64_t w_start = range_start - overlap;
        if (w_start < 0) w_start = 0;
        if (w_start < range_start) {
            myers_scalar_warmup(text, w_start, range_start, Peq, shift, &Pv, &Mv, &score);
        }
        myers_scalar_range(text, range_start, n, Peq, shift, k, Pv, Mv, score, io_count, io_hash);
        return;
    }

    int64_t chunk_len = rem / 8; /* >= 128 > overlap (<= 126) */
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

    const uint8_t* rbase = text + range_start;
    int lane0_full_warmup = (range_start >= overlap);

    for (int64_t w = 0; w < overlap; ++w) {
        int64_t off = w - overlap;
        uint8_t c0 = lane0_full_warmup ? rbase[off] : text[0];
        __m512i Eq = _mm512_set_epi64(
            (long long)Peq[rbase[7 * chunk_len + off]],
            (long long)Peq[rbase[6 * chunk_len + off]],
            (long long)Peq[rbase[5 * chunk_len + off]],
            (long long)Peq[rbase[4 * chunk_len + off]],
            (long long)Peq[rbase[3 * chunk_len + off]],
            (long long)Peq[rbase[2 * chunk_len + off]],
            (long long)Peq[rbase[1 * chunk_len + off]],
            (long long)Peq[c0]
        );
        MYERS_AVX512_WARMUP_STEP(Eq);
    }

    if (!lane0_full_warmup) {
        uint64_t pv0 = ~0ULL;
        uint64_t mv0 = 0ULL;
        int32_t sc0 = m;
        if (range_start > 0) {
            myers_scalar_warmup(text, 0, range_start, Peq, shift, &pv0, &mv0, &sc0);
        }
        Pv    = _mm512_mask_mov_epi64(Pv,    0x01, _mm512_set1_epi64((long long)pv0));
        Mv    = _mm512_mask_mov_epi64(Mv,    0x01, _mm512_set1_epi64((long long)mv0));
        score = _mm512_mask_mov_epi64(score, 0x01, _mm512_set1_epi64((long long)sc0));
    }

    __m512i v_cur_hash = _mm512_set_epi64(
        (long long)((uint64_t)(range_start + 7 * chunk_len + 1) * HASH_MAGIC),
        (long long)((uint64_t)(range_start + 6 * chunk_len + 1) * HASH_MAGIC),
        (long long)((uint64_t)(range_start + 5 * chunk_len + 1) * HASH_MAGIC),
        (long long)((uint64_t)(range_start + 4 * chunk_len + 1) * HASH_MAGIC),
        (long long)((uint64_t)(range_start + 3 * chunk_len + 1) * HASH_MAGIC),
        (long long)((uint64_t)(range_start + 2 * chunk_len + 1) * HASH_MAGIC),
        (long long)((uint64_t)(range_start + 1 * chunk_len + 1) * HASH_MAGIC),
        (long long)((uint64_t)(range_start + 1) * HASH_MAGIC)
    );

    int64_t step = 0;
    for (; step + 8 <= chunk_len; step += 8) {
        const uint8_t* base = rbase + step;
        uint64_t w0, w1, w2, w3, w4, w5, w6, w7;
        memcpy(&w0, base, 8);
        memcpy(&w1, base + chunk_len, 8);
        memcpy(&w2, base + 2 * chunk_len, 8);
        memcpy(&w3, base + 3 * chunk_len, 8);
        memcpy(&w4, base + 4 * chunk_len, 8);
        memcpy(&w5, base + 5 * chunk_len, 8);
        memcpy(&w6, base + 6 * chunk_len, 8);
        memcpy(&w7, base + 7 * chunk_len, 8);

        for (int b = 0; b < 8; ++b) {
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

    for (; step < chunk_len; ++step) {
        const uint8_t* base = rbase + step;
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

    int64_t count = *io_count;
    uint64_t acc_hash = *io_hash;
    for (int i = 0; i < 8; ++i) {
        count += cnt_lanes[i];
        acc_hash += hash_lanes[i];
    }

    int64_t done = range_start + 8 * chunk_len;
    if (done < n) {
        uint64_t pv_lanes[8], mv_lanes[8];
        int64_t sc_lanes[8];
        _mm512_storeu_si512((void*)pv_lanes, Pv);
        _mm512_storeu_si512((void*)mv_lanes, Mv);
        _mm512_storeu_si512((void*)sc_lanes, score);
        myers_scalar_range(
            text, done, n, Peq, shift, k,
            pv_lanes[7], mv_lanes[7], (int32_t)sc_lanes[7],
            &count, &acc_hash
        );
    }

    *io_count = count;
    *io_hash = acc_hash;
}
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

    /* Fast path: k >= m implies every text position matches */
    if (k >= m) {
        uint64_t un = (uint64_t)n;
        uint64_t sum_idx = (un & 1ULL) ? (un * ((un + 1ULL) >> 1)) : ((un >> 1) * (un + 1ULL));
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
    for (int32_t i = 0; i < m; ++i) {
        Peq[pat[i]] |= (1ULL << (uint32_t)i);
    }

    uint32_t shift = (uint32_t)(m - 1);
    int64_t n64 = (int64_t)n;
    int64_t count = 0;
    uint64_t hash = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
    int32_t num_seeds = k + 1;
    int32_t seed_len = m / num_seeds;

    if (seed_len >= 2 && num_seeds <= 12 && n64 >= 128) {
        const int64_t max_off = (int64_t)(num_seeds - 1) * (int64_t)seed_len;
        const int64_t limit = n64 - 63 - (int64_t)seed_len;
        int64_t pos = 0;
        int64_t cur_start = -1;
        int64_t cur_end = -1;
        int64_t prev_flushed_end = 0;
        int64_t verified_bytes = 0;

        if (seed_len >= 4) {
            __m512i b0[12], b1[12], b2[12], b3[12];
            for (int32_t r = 0; r < num_seeds; ++r) {
                int32_t off = r * seed_len;
                b0[r] = _mm512_set1_epi8((char)pat[off]);
                b1[r] = _mm512_set1_epi8((char)pat[off + 1]);
                b2[r] = _mm512_set1_epi8((char)pat[off + seed_len - 2]);
                b3[r] = _mm512_set1_epi8((char)pat[off + seed_len - 1]);
            }

            const int64_t s2 = (int64_t)seed_len - 2;
            const int64_t s1 = (int64_t)seed_len - 1;

            for (; pos <= limit; pos += 64) {
                __m512i v0 = _mm512_loadu_si512((const void*)(text + pos));
                __m512i v1 = _mm512_loadu_si512((const void*)(text + pos + 1));
                __m512i v2 = _mm512_loadu_si512((const void*)(text + pos + s2));
                __m512i v3 = _mm512_loadu_si512((const void*)(text + pos + s1));

                __mmask64 any = 0;
                if (num_seeds == 4) {
                    __mmask64 m0 = _mm512_cmpeq_epi8_mask(v0, b0[0]);
                    m0 = _mm512_mask_cmpeq_epi8_mask(m0, v1, b1[0]);
                    m0 = _mm512_mask_cmpeq_epi8_mask(m0, v2, b2[0]);
                    m0 = _mm512_mask_cmpeq_epi8_mask(m0, v3, b3[0]);

                    __mmask64 m1 = _mm512_cmpeq_epi8_mask(v0, b0[1]);
                    m1 = _mm512_mask_cmpeq_epi8_mask(m1, v1, b1[1]);
                    m1 = _mm512_mask_cmpeq_epi8_mask(m1, v2, b2[1]);
                    m1 = _mm512_mask_cmpeq_epi8_mask(m1, v3, b3[1]);

                    __mmask64 m2 = _mm512_cmpeq_epi8_mask(v0, b0[2]);
                    m2 = _mm512_mask_cmpeq_epi8_mask(m2, v1, b1[2]);
                    m2 = _mm512_mask_cmpeq_epi8_mask(m2, v2, b2[2]);
                    m2 = _mm512_mask_cmpeq_epi8_mask(m2, v3, b3[2]);

                    __mmask64 m3 = _mm512_cmpeq_epi8_mask(v0, b0[3]);
                    m3 = _mm512_mask_cmpeq_epi8_mask(m3, v1, b1[3]);
                    m3 = _mm512_mask_cmpeq_epi8_mask(m3, v2, b2[3]);
                    m3 = _mm512_mask_cmpeq_epi8_mask(m3, v3, b3[3]);

                    any = m0 | m1 | m2 | m3;
                } else {
                    for (int32_t r = 0; r < num_seeds; ++r) {
                        __mmask64 mr = _mm512_cmpeq_epi8_mask(v0, b0[r]);
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v1, b1[r]);
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v2, b2[r]);
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v3, b3[r]);
                        any |= mr;
                    }
                }

                if (__builtin_expect(any != 0, 0)) {
                    if (cur_end >= 0 && pos - max_off - (int64_t)k >= cur_end) {
                        myers_scalar_range(text, cur_start, cur_end, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
                        verified_bytes += (cur_end - cur_start);
                        prev_flushed_end = cur_end;
                        cur_end = -1;
                    }

                    for (int32_t r = 0; r < num_seeds; ++r) {
                        __mmask64 mr = _mm512_mask_cmpeq_epi8_mask(any, v0, b0[r]);
                        if (!mr) continue;
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v1, b1[r]);
                        if (!mr) continue;
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v2, b2[r]);
                        if (!mr) continue;
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v3, b3[r]);
                        if (!mr) continue;

                        int64_t off = (int64_t)r * (int64_t)seed_len;
                        uint64_t m64 = (uint64_t)mr;
                        while (m64 != 0ULL) {
                            int64_t tz = (int64_t)__builtin_ctzll(m64);
                            m64 &= m64 - 1ULL;
                            int64_t p = pos + tz;
                            if (seed_len == 4 || memcmp(text + p + 2, pat + off + 2, (size_t)(seed_len - 4)) == 0) {
                                int64_t ws = p - off - (int64_t)k;
                                if (ws < prev_flushed_end) ws = prev_flushed_end;
                                int64_t we = p + (int64_t)m - off + (int64_t)k;
                                if (we > n64) we = n64;
                                if (cur_end < 0) {
                                    cur_start = ws;
                                    cur_end = we;
                                } else {
                                    if (ws < cur_start) cur_start = ws;
                                    if (we > cur_end) cur_end = we;
                                }
                            }
                        }
                    }

                    int64_t active_bytes = verified_bytes + ((cur_end >= 0) ? (cur_end - cur_start) : 0);
                    if (pos >= 4096 && (n64 - pos) >= 2048 && active_bytes * 2 >= pos) {
                        int64_t tail_min = pos - max_off - (int64_t)k;
                        int64_t resume_start = (cur_end >= 0) ? (tail_min < cur_start ? tail_min : cur_start) : tail_min;
                        if (resume_start < prev_flushed_end) resume_start = prev_flushed_end;
                        myers_avx512_range(text, resume_start, n64, Peq, m, k, &count, &hash);
                        *out_count = count;
                        *out_hash = hash;
                        return 0;
                    }
                }
            }
        } else if (seed_len == 3) {
            __m512i b0[12], b1[12], b2[12];
            for (int32_t r = 0; r < num_seeds; ++r) {
                int32_t off = r * 3;
                b0[r] = _mm512_set1_epi8((char)pat[off]);
                b1[r] = _mm512_set1_epi8((char)pat[off + 1]);
                b2[r] = _mm512_set1_epi8((char)pat[off + 2]);
            }

            for (; pos <= limit; pos += 64) {
                __m512i v0 = _mm512_loadu_si512((const void*)(text + pos));
                __m512i v1 = _mm512_loadu_si512((const void*)(text + pos + 1));
                __m512i v2 = _mm512_loadu_si512((const void*)(text + pos + 2));

                __mmask64 any = 0;
                for (int32_t r = 0; r < num_seeds; ++r) {
                    __mmask64 mr = _mm512_cmpeq_epi8_mask(v0, b0[r]);
                    mr = _mm512_mask_cmpeq_epi8_mask(mr, v1, b1[r]);
                    mr = _mm512_mask_cmpeq_epi8_mask(mr, v2, b2[r]);
                    any |= mr;
                }

                if (__builtin_expect(any != 0, 0)) {
                    if (cur_end >= 0 && pos - max_off - (int64_t)k >= cur_end) {
                        myers_scalar_range(text, cur_start, cur_end, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
                        verified_bytes += (cur_end - cur_start);
                        prev_flushed_end = cur_end;
                        cur_end = -1;
                    }

                    for (int32_t r = 0; r < num_seeds; ++r) {
                        __mmask64 mr = _mm512_mask_cmpeq_epi8_mask(any, v0, b0[r]);
                        if (!mr) continue;
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v1, b1[r]);
                        if (!mr) continue;
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v2, b2[r]);
                        if (!mr) continue;

                        int64_t off = (int64_t)r * 3;
                        uint64_t m64 = (uint64_t)mr;
                        int64_t p_first = pos + (int64_t)__builtin_ctzll(m64);
                        int64_t p_last = pos + 63 - (int64_t)__builtin_clzll(m64);
                        int64_t ws = p_first - off - (int64_t)k;
                        if (ws < prev_flushed_end) ws = prev_flushed_end;
                        int64_t we = p_last + (int64_t)m - off + (int64_t)k;
                        if (we > n64) we = n64;
                        if (cur_end < 0) {
                            cur_start = ws;
                            cur_end = we;
                        } else {
                            if (ws < cur_start) cur_start = ws;
                            if (we > cur_end) cur_end = we;
                        }
                    }

                    int64_t active_bytes = verified_bytes + ((cur_end >= 0) ? (cur_end - cur_start) : 0);
                    if (pos >= 4096 && (n64 - pos) >= 2048 && active_bytes * 2 >= pos) {
                        int64_t tail_min = pos - max_off - (int64_t)k;
                        int64_t resume_start = (cur_end >= 0) ? (tail_min < cur_start ? tail_min : cur_start) : tail_min;
                        if (resume_start < prev_flushed_end) resume_start = prev_flushed_end;
                        myers_avx512_range(text, resume_start, n64, Peq, m, k, &count, &hash);
                        *out_count = count;
                        *out_hash = hash;
                        return 0;
                    }
                }
            }
        } else {
            /* seed_len == 2 */
            __m512i b0[12], b1[12];
            for (int32_t r = 0; r < num_seeds; ++r) {
                int32_t off = r * 2;
                b0[r] = _mm512_set1_epi8((char)pat[off]);
                b1[r] = _mm512_set1_epi8((char)pat[off + 1]);
            }

            for (; pos <= limit; pos += 64) {
                __m512i v0 = _mm512_loadu_si512((const void*)(text + pos));
                __m512i v1 = _mm512_loadu_si512((const void*)(text + pos + 1));

                __mmask64 any = 0;
                for (int32_t r = 0; r < num_seeds; ++r) {
                    __mmask64 mr = _mm512_cmpeq_epi8_mask(v0, b0[r]);
                    mr = _mm512_mask_cmpeq_epi8_mask(mr, v1, b1[r]);
                    any |= mr;
                }

                if (__builtin_expect(any != 0, 0)) {
                    if (cur_end >= 0 && pos - max_off - (int64_t)k >= cur_end) {
                        myers_scalar_range(text, cur_start, cur_end, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
                        verified_bytes += (cur_end - cur_start);
                        prev_flushed_end = cur_end;
                        cur_end = -1;
                    }

                    for (int32_t r = 0; r < num_seeds; ++r) {
                        __mmask64 mr = _mm512_mask_cmpeq_epi8_mask(any, v0, b0[r]);
                        if (!mr) continue;
                        mr = _mm512_mask_cmpeq_epi8_mask(mr, v1, b1[r]);
                        if (!mr) continue;

                        int64_t off = (int64_t)r * 2;
                        uint64_t m64 = (uint64_t)mr;
                        int64_t p_first = pos + (int64_t)__builtin_ctzll(m64);
                        int64_t p_last = pos + 63 - (int64_t)__builtin_clzll(m64);
                        int64_t ws = p_first - off - (int64_t)k;
                        if (ws < prev_flushed_end) ws = prev_flushed_end;
                        int64_t we = p_last + (int64_t)m - off + (int64_t)k;
                        if (we > n64) we = n64;
                        if (cur_end < 0) {
                            cur_start = ws;
                            cur_end = we;
                        } else {
                            if (ws < cur_start) cur_start = ws;
                            if (we > cur_end) cur_end = we;
                        }
                    }

                    int64_t active_bytes = verified_bytes + ((cur_end >= 0) ? (cur_end - cur_start) : 0);
                    if (pos >= 4096 && (n64 - pos) >= 2048 && active_bytes * 2 >= pos) {
                        int64_t tail_min = pos - max_off - (int64_t)k;
                        int64_t resume_start = (cur_end >= 0) ? (tail_min < cur_start ? tail_min : cur_start) : tail_min;
                        if (resume_start < prev_flushed_end) resume_start = prev_flushed_end;
                        myers_avx512_range(text, resume_start, n64, Peq, m, k, &count, &hash);
                        *out_count = count;
                        *out_hash = hash;
                        return 0;
                    }
                }
            }
        }

        /* Safely cover any remaining tail bytes after the SIMD prefilter loop */
        int64_t tail_start = pos - max_off - (int64_t)k;
        if (tail_start < prev_flushed_end) tail_start = prev_flushed_end;
        if (cur_end < 0) {
            if (tail_start < n64) {
                myers_scalar_range(text, tail_start, n64, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
            }
        } else if (tail_start <= cur_end) {
            if (tail_start < cur_start) cur_start = tail_start;
            if (n64 > cur_end) cur_end = n64;
            myers_scalar_range(text, cur_start, cur_end, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
        } else {
            myers_scalar_range(text, cur_start, cur_end, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
            if (tail_start < n64) {
                myers_scalar_range(text, tail_start, n64, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
            }
        }

        *out_count = count;
        *out_hash = hash;
        return 0;
    }

    if (n64 >= 1024) {
        myers_avx512_range(text, 0, n64, Peq, m, k, &count, &hash);
        *out_count = count;
        *out_hash = hash;
        return 0;
    }
#endif

    myers_scalar_range(text, 0, n64, Peq, shift, k, ~0ULL, 0ULL, m, &count, &hash);
    *out_count = count;
    *out_hash = hash;
    return 0;
}