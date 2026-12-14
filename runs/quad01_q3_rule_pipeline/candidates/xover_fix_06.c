#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef struct __attribute__((aligned(32))) {
    int64_t  last_ts;
    uint64_t risk;
    uint64_t cnt;
    uint64_t pad;
} Bucket;

static inline int validate_acct_ids_only(const uint16_t* acct_id, int64_t n) {
    int64_t i = 0;
    const __m512i v_bad = _mm512_set1_epi16((int16_t)-4096); /* 0xF000 */
    __m512i v_or = _mm512_setzero_si512();
    for (; i + 64 <= n; i += 64) {
        __m512i va0 = _mm512_loadu_si512((const void*)(acct_id + i));
        __m512i va1 = _mm512_loadu_si512((const void*)(acct_id + i + 32));
        v_or = _mm512_or_si512(v_or, _mm512_or_si512(va0, va1));
    }
    if (__builtin_expect(_mm512_test_epi16_mask(v_or, v_bad) != 0, 0)) {
        return -1;
    }
    for (; i < n; ++i) {
        if (__builtin_expect(acct_id[i] >= 4096U, 0)) {
            return -1;
        }
    }
    return 0;
}

__declspec(dllexport) int32_t rule_pipeline_kernel(
    const int64_t*  ts,
    const uint16_t* acct_id,
    const uint8_t*  flags,
    const int32_t*  amount_cents,
    const int16_t*  score_bp,
    int32_t n,
    int32_t min_amt,
    int32_t min_score,
    int64_t burst_window,
    int64_t*  out_filtered,
    int64_t*  out_bursts,
    uint64_t* out_rollup_hash
) {
    if (n < 0 || burst_window < 0 || !out_filtered || !out_bursts || !out_rollup_hash) {
        return -1;
    }
    if (n == 0) {
        *out_filtered = 0;
        *out_bursts = 0;
        *out_rollup_hash = 0;
        return 0;
    }
    if (!ts || !acct_id || !flags || !amount_cents || !score_bp) {
        return -1;
    }

    const int64_t n64 = (int64_t)n;

    /* Fast-path when min_score exceeds int16_t max: still validate acct_id[i] < 4096. */
    if (min_score > 32767) {
        if (validate_acct_ids_only(acct_id, n64) != 0) {
            return -1;
        }
        *out_filtered = 0;
        *out_bursts = 0;
        *out_rollup_hash = 0;
        return 0;
    }

    __attribute__((aligned(64))) Bucket buckets[4096];
    memset(buckets, 0, sizeof(buckets));

    /* L1-resident relative offset buffer for 256-event chunks (+64B slack for vpcompressb & prefetch padding). */
    __attribute__((aligned(64))) uint8_t rel_buf[256 + 64];

    static const uint8_t seq64[64] __attribute__((aligned(64))) = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
        48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
    };

    const uint64_t u_burst_window = (uint64_t)burst_window;
    const int16_t min_score16 = (min_score < -32768) ? (int16_t)-32768 : (int16_t)min_score;

    const __m512i v_bad_acct    = _mm512_set1_epi16((int16_t)-4096); /* 0xF000 */
    const __m512i v_five8       = _mm512_set1_epi8(5);
    const __m512i v_one8        = _mm512_set1_epi8(1);
    const __m512i v_min_score16 = _mm512_set1_epi16(min_score16);
    const __m512i v_min_amt32   = _mm512_set1_epi32(min_amt);
    const __m512i v_64_8        = _mm512_set1_epi8(64);
    const __m512i v_seq64       = _mm512_load_si512((const void*)seq64);

    int64_t filtered_count = 0;
    int64_t burst_count = 0;
    int64_t base = 0;

    /* Main loop: 256-event chunks (4x 64-wide AVX-512F/BW/VBMI2 Stage 1 -> prefetched Stage 2) */
    for (; base + 256 <= n64; base += 256) {
        const uint16_t* const acct_base  = acct_id + base;
        const uint8_t*  const flags_base = flags + base;
        const int32_t*  const amt_base   = amount_cents + base;
        const int16_t*  const score_base = score_bp + base;
        const int64_t*  const ts_base    = ts + base;

        __m512i v_acct_or = _mm512_setzero_si512();
        __m512i v_off = v_seq64;
        uint32_t count = 0U;

        for (uint32_t off = 0U; off < 256U; off += 64U) {
            __m512i va0 = _mm512_loadu_si512((const void*)(acct_base + off));
            __m512i va1 = _mm512_loadu_si512((const void*)(acct_base + off + 32U));
            v_acct_or = _mm512_or_si512(v_acct_or, _mm512_or_si512(va0, va1));

            __m512i vf = _mm512_loadu_si512((const void*)(flags_base + off));
            __mmask64 mf = _mm512_cmpeq_epi8_mask(_mm512_and_si512(vf, v_five8), v_one8);

            __mmask32 ms0 = _mm512_mask_cmpge_epi16_mask(
                (__mmask32)mf,
                _mm512_loadu_si512((const void*)(score_base + off)),
                v_min_score16
            );
            __mmask32 ms1 = _mm512_mask_cmpge_epi16_mask(
                (__mmask32)(mf >> 32),
                _mm512_loadu_si512((const void*)(score_base + off + 32U)),
                v_min_score16
            );

            __mmask16 ma0 = _mm512_mask_cmpge_epi32_mask(
                (__mmask16)ms0,
                _mm512_loadu_si512((const void*)(amt_base + off)),
                v_min_amt32
            );
            __mmask16 ma1 = _mm512_mask_cmpge_epi32_mask(
                (__mmask16)(ms0 >> 16),
                _mm512_loadu_si512((const void*)(amt_base + off + 16U)),
                v_min_amt32
            );
            __mmask16 ma2 = _mm512_mask_cmpge_epi32_mask(
                (__mmask16)ms1,
                _mm512_loadu_si512((const void*)(amt_base + off + 32U)),
                v_min_amt32
            );
            __mmask16 ma3 = _mm512_mask_cmpge_epi32_mask(
                (__mmask16)(ms1 >> 16),
                _mm512_loadu_si512((const void*)(amt_base + off + 48U)),
                v_min_amt32
            );

            uint64_t mask = (uint64_t)ma0
                          | ((uint64_t)ma1 << 16)
                          | ((uint64_t)ma2 << 32)
                          | ((uint64_t)ma3 << 48);

            _mm512_mask_compressstoreu_epi8((void*)(rel_buf + count), (__mmask64)mask, v_off);
            count += (uint32_t)__builtin_popcountll(mask);
            v_off = _mm512_add_epi8(v_off, v_64_8);
        }

        /* Single deferred contract guard per 256 events, strictly before indexing buckets. */
        if (__builtin_expect(_mm512_test_epi16_mask(v_acct_or, v_bad_acct) != 0, 0)) {
            return -1;
        }

        if (count == 0U) {
            continue;
        }

        filtered_count += (int64_t)count;

        /* Zero-pad 8 lookahead slots so branchless prefetch never reads out of bounds. */
        memset(rel_buf + count, 0, 8);

        /* Stage 2: Chronological branchless stateful update with L2->L1 bucket & ts prefetching */
        for (uint32_t k = 0U; k < count; ++k) {
            const uint32_t pf_off = (uint32_t)rel_buf[k + 8U];
            _mm_prefetch((const char*)(ts_base + pf_off), _MM_HINT_T0);
            _mm_prefetch((const char*)&buckets[acct_base[pf_off]], _MM_HINT_T0);

            const uint32_t idx = (uint32_t)rel_buf[k];
            const uint32_t acct = (uint32_t)acct_base[idx];
            Bucket* const b = &buckets[acct];

            const int64_t cur_ts = ts_base[idx];
            const uint64_t c = b->cnt;
            const int64_t prev_ts = b->last_ts;
            const uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
            const int is_burst = (c != 0ULL) & (cur_ts >= prev_ts) & (diff <= u_burst_window);

            b->last_ts = cur_ts;
            b->cnt = c + 1ULL;
            burst_count += (int64_t)is_burst;

            const int64_t amt = (int64_t)amt_base[idx];
            const int64_t amt_term = is_burst ? (amt * 3LL) : amt;
            const int64_t risk = amt_term + ((int64_t)score_base[idx] * 16LL);
            b->risk += (uint64_t)risk;
        }
    }

    /* 64-wide tail for remaining 64..255 events */
    for (; base + 64 <= n64; base += 64) {
        __m512i va0 = _mm512_loadu_si512((const void*)(acct_id + base));
        __m512i va1 = _mm512_loadu_si512((const void*)(acct_id + base + 32));
        if (__builtin_expect(_mm512_test_epi16_mask(_mm512_or_si512(va0, va1), v_bad_acct) != 0, 0)) {
            return -1;
        }

        __m512i vf = _mm512_loadu_si512((const void*)(flags + base));
        __mmask64 mf = _mm512_cmpeq_epi8_mask(_mm512_and_si512(vf, v_five8), v_one8);

        __mmask32 ms0 = _mm512_mask_cmpge_epi16_mask(
            (__mmask32)mf,
            _mm512_loadu_si512((const void*)(score_bp + base)),
            v_min_score16
        );
        __mmask32 ms1 = _mm512_mask_cmpge_epi16_mask(
            (__mmask32)(mf >> 32),
            _mm512_loadu_si512((const void*)(score_bp + base + 32)),
            v_min_score16
        );

        __mmask16 ma0 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)ms0,
            _mm512_loadu_si512((const void*)(amount_cents + base)),
            v_min_amt32
        );
        __mmask16 ma1 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)(ms0 >> 16),
            _mm512_loadu_si512((const void*)(amount_cents + base + 16)),
            v_min_amt32
        );
        __mmask16 ma2 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)ms1,
            _mm512_loadu_si512((const void*)(amount_cents + base + 32)),
            v_min_amt32
        );
        __mmask16 ma3 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)(ms1 >> 16),
            _mm512_loadu_si512((const void*)(amount_cents + base + 48)),
            v_min_amt32
        );

        uint64_t mask = (uint64_t)ma0
                      | ((uint64_t)ma1 << 16)
                      | ((uint64_t)ma2 << 32)
                      | ((uint64_t)ma3 << 48);

        filtered_count += (int64_t)__builtin_popcountll(mask);

        while (mask) {
            uint32_t bit = (uint32_t)__builtin_ctzll(mask);
            mask &= mask - 1ULL;
            int64_t idx = base + (int64_t)bit;

            uint32_t acct = (uint32_t)acct_id[idx];
            Bucket* b = &buckets[acct];

            int64_t cur_ts = ts[idx];
            uint64_t c = b->cnt;
            int64_t prev_ts = b->last_ts;
            uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
            int is_burst = (c != 0ULL) & (cur_ts >= prev_ts) & (diff <= u_burst_window);

            b->last_ts = cur_ts;
            b->cnt = c + 1ULL;
            burst_count += (int64_t)is_burst;

            int64_t amt = (int64_t)amount_cents[idx];
            int64_t amt_term = is_burst ? (amt * 3LL) : amt;
            int64_t risk = amt_term + ((int64_t)score_bp[idx] * 16LL);
            b->risk += (uint64_t)risk;
        }
    }

    /* Scalar tail for remaining < 64 events */
    for (int64_t i = base; i < n64; ++i) {
        uint32_t acct = (uint32_t)acct_id[i];
        if (__builtin_expect(acct >= 4096U, 0)) {
            return -1;
        }
        if (((flags[i] & 5U) == 1U) &&
            (amount_cents[i] >= min_amt) &&
            ((int32_t)score_bp[i] >= min_score)) {
            filtered_count += 1;
            Bucket* b = &buckets[acct];

            int64_t cur_ts = ts[i];
            uint64_t c = b->cnt;
            int64_t prev_ts = b->last_ts;
            uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
            int is_burst = (c != 0ULL) & (cur_ts >= prev_ts) & (diff <= u_burst_window);

            b->last_ts = cur_ts;
            b->cnt = c + 1ULL;
            burst_count += (int64_t)is_burst;

            int64_t amt = (int64_t)amount_cents[i];
            int64_t amt_term = is_burst ? (amt * 3LL) : amt;
            int64_t risk = amt_term + ((int64_t)score_bp[i] * 16LL);
            b->risk += (uint64_t)risk;
        }
    }

    /* Stage 3: Pure-vector aligned 8-wide AVX-512DQ Rollup Digest via vpermt2q deinterleave */
    uint64_t rollup_hash = 0ULL;
    if (filtered_count > 0) {
        const uint64_t C1 = 0x9E3779B97F4A7C15ULL;
        const uint64_t C2 = 0xBF58476D1CE4E5B9ULL;

        __m512i v_acc = _mm512_setzero_si512();
        __m512i v_t1 = _mm512_setr_epi64(
            (long long)(1ULL * C1), (long long)(2ULL * C1),
            (long long)(3ULL * C1), (long long)(4ULL * C1),
            (long long)(5ULL * C1), (long long)(6ULL * C1),
            (long long)(7ULL * C1), (long long)(8ULL * C1)
        );
        const __m512i v_8c1    = _mm512_set1_epi64((long long)(8ULL * C1));
        const __m512i v_c2     = _mm512_set1_epi64((long long)C2);
        const __m512i idx_rc   = _mm512_setr_epi64(1, 2, 5, 6, 9, 10, 13, 14);
        const __m512i idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        const __m512i idx_odd  = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);

        for (uint32_t a = 0U; a < 4096U; a += 8U) {
            __m512i z0 = _mm512_load_si512((const void*)&buckets[a + 0U]);
            __m512i z1 = _mm512_load_si512((const void*)&buckets[a + 2U]);
            __m512i z2 = _mm512_load_si512((const void*)&buckets[a + 4U]);
            __m512i z3 = _mm512_load_si512((const void*)&buckets[a + 6U]);

            __m512i p01 = _mm512_permutex2var_epi64(z0, idx_rc, z1);
            __m512i p23 = _mm512_permutex2var_epi64(z2, idx_rc, z3);

            __m512i v_risk = _mm512_permutex2var_epi64(p01, idx_even, p23);
            __m512i v_cnt  = _mm512_permutex2var_epi64(p01, idx_odd,  p23);

            __mmask8 m_nz = _mm512_test_epi64_mask(v_cnt, v_cnt);
            __m512i v_t2 = _mm512_mullo_epi64(v_cnt, v_c2);
            __m512i v_term = _mm512_xor_si512(_mm512_xor_si512(v_t1, v_t2), v_risk);
            v_acc = _mm512_mask_add_epi64(v_acc, m_nz, v_acc, v_term);
            v_t1 = _mm512_add_epi64(v_t1, v_8c1);
        }

        __attribute__((aligned(64))) uint64_t acc_lanes[8];
        _mm512_store_si512((void*)acc_lanes, v_acc);
        rollup_hash =
            (acc_lanes[0] + acc_lanes[1]) + (acc_lanes[2] + acc_lanes[3]) +
            (acc_lanes[4] + acc_lanes[5]) + (acc_lanes[6] + acc_lanes[7]);
    }

    *out_filtered = filtered_count;
    *out_bursts = burst_count;
    *out_rollup_hash = rollup_hash;
    return 0;
}