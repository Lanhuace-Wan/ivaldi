#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef struct __attribute__((aligned(32))) {
    int64_t  last_ts;
    uint64_t risk;
    uint32_t cnt;
    uint32_t pad0;
    uint64_t pad1;
} Bucket;

static inline int validate_acct_ids_only(const uint16_t* acct_id, int64_t n) {
    int64_t i = 0;
    const __m512i v_4096 = _mm512_set1_epi16(4096);
    for (; i + 64 <= n; i += 64) {
        __m512i va0 = _mm512_loadu_si512((const void*)(acct_id + i));
        __m512i va1 = _mm512_loadu_si512((const void*)(acct_id + i + 32));
        __m512i vmax = _mm512_max_epu16(va0, va1);
        if (__builtin_expect(_mm512_cmpge_epu16_mask(vmax, v_4096) != 0, 0)) {
            return -1;
        }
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

    /* Fast-path when min_score exceeds int16_t max: no event can pass Stage 1,
       but we must still enforce acct_id[i] < 4096 across all events. */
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

    const uint64_t u_burst_window = (uint64_t)burst_window;
    const int16_t min_score16 = (min_score < -32768) ? (int16_t)-32768 : (int16_t)min_score;

    const __m512i v_4096        = _mm512_set1_epi16(4096);
    const __m512i v_five8       = _mm512_set1_epi8(5);
    const __m512i v_one8        = _mm512_set1_epi8(1);
    const __m512i v_min_score16 = _mm512_set1_epi16(min_score16);
    const __m512i v_min_amt32   = _mm512_set1_epi32(min_amt);

    int64_t filtered_count = 0;
    int64_t burst_count = 0;
    int64_t i = 0;

    /* Fused 64-event SIMD Stage 1 (Filter + Bounds Guard) + Scalar Stage 2 (Sparse Update) */
    for (; i + 64 <= n64; i += 64) {
        __m512i va0 = _mm512_loadu_si512((const void*)(acct_id + i));
        __m512i va1 = _mm512_loadu_si512((const void*)(acct_id + i + 32));
        __m512i vamax = _mm512_max_epu16(va0, va1);
        if (__builtin_expect(_mm512_cmpge_epu16_mask(vamax, v_4096) != 0, 0)) {
            return -1;
        }

        __m512i vf = _mm512_loadu_si512((const void*)(flags + i));
        __mmask64 mf = _mm512_cmpeq_epi8_mask(_mm512_and_si512(vf, v_five8), v_one8);

        __mmask32 ms0 = _mm512_mask_cmpge_epi16_mask(
            (__mmask32)mf,
            _mm512_loadu_si512((const void*)(score_bp + i)),
            v_min_score16
        );
        __mmask32 ms1 = _mm512_mask_cmpge_epi16_mask(
            (__mmask32)(mf >> 32),
            _mm512_loadu_si512((const void*)(score_bp + i + 32)),
            v_min_score16
        );

        __mmask16 ma0 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)ms0,
            _mm512_loadu_si512((const void*)(amount_cents + i)),
            v_min_amt32
        );
        __mmask16 ma1 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)(ms0 >> 16),
            _mm512_loadu_si512((const void*)(amount_cents + i + 16)),
            v_min_amt32
        );
        __mmask16 ma2 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)ms1,
            _mm512_loadu_si512((const void*)(amount_cents + i + 32)),
            v_min_amt32
        );
        __mmask16 ma3 = _mm512_mask_cmpge_epi32_mask(
            (__mmask16)(ms1 >> 16),
            _mm512_loadu_si512((const void*)(amount_cents + i + 48)),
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
            int64_t idx = i + (int64_t)bit;

            uint32_t acct = acct_id[idx];
            Bucket* b = &buckets[acct];

            int64_t cur_ts = ts[idx];
            uint32_t c = b->cnt;
            int64_t prev_ts = b->last_ts;
            uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
            int is_burst = (c != 0U) & (cur_ts >= prev_ts) & (diff <= u_burst_window);

            b->last_ts = cur_ts;
            b->cnt = c + 1U;
            burst_count += (int64_t)is_burst;

            int64_t amt = (int64_t)amount_cents[idx];
            int64_t amt_term = is_burst ? (amt * 3LL) : amt;
            int64_t risk = amt_term + ((int64_t)score_bp[idx] * 16LL);
            b->risk += (uint64_t)risk;
        }
    }

    /* Scalar tail for remaining < 64 events */
    for (; i < n64; ++i) {
        uint32_t acct = acct_id[i];
        if (__builtin_expect(acct >= 4096U, 0)) {
            return -1;
        }
        if (((flags[i] & 5U) == 1U) &&
            (amount_cents[i] >= min_amt) &&
            ((int32_t)score_bp[i] >= min_score)) {
            filtered_count += 1;
            Bucket* b = &buckets[acct];

            int64_t cur_ts = ts[i];
            uint32_t c = b->cnt;
            int64_t prev_ts = b->last_ts;
            uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
            int is_burst = (c != 0U) & (cur_ts >= prev_ts) & (diff <= u_burst_window);

            b->last_ts = cur_ts;
            b->cnt = c + 1U;
            burst_count += (int64_t)is_burst;

            int64_t amt = (int64_t)amount_cents[i];
            int64_t amt_term = is_burst ? (amt * 3LL) : amt;
            int64_t risk = amt_term + ((int64_t)score_bp[i] * 16LL);
            b->risk += (uint64_t)risk;
        }
    }

    /* Stage 3: Branchless 8-wide AVX-512DQ Rollup Digest */
    const uint64_t C1 = 0x9E3779B97F4A7C15ULL;
    const uint64_t C2 = 0xBF58476D1CE4E5B9ULL;

    __m512i v_acc = _mm512_setzero_si512();
    __m512i v_t1 = _mm512_setr_epi64(
        (long long)(1ULL * C1), (long long)(2ULL * C1),
        (long long)(3ULL * C1), (long long)(4ULL * C1),
        (long long)(5ULL * C1), (long long)(6ULL * C1),
        (long long)(7ULL * C1), (long long)(8ULL * C1)
    );
    const __m512i v_8c1 = _mm512_set1_epi64((long long)(8ULL * C1));
    const __m512i v_c2  = _mm512_set1_epi64((long long)C2);

    for (uint32_t a = 0; a < 4096U; a += 8U) {
        __m512i v_cnt = _mm512_setr_epi64(
            (long long)buckets[a + 0U].cnt, (long long)buckets[a + 1U].cnt,
            (long long)buckets[a + 2U].cnt, (long long)buckets[a + 3U].cnt,
            (long long)buckets[a + 4U].cnt, (long long)buckets[a + 5U].cnt,
            (long long)buckets[a + 6U].cnt, (long long)buckets[a + 7U].cnt
        );
        __mmask8 m_nz = _mm512_test_epi64_mask(v_cnt, v_cnt);

        __m512i v_risk = _mm512_setr_epi64(
            (long long)buckets[a + 0U].risk, (long long)buckets[a + 1U].risk,
            (long long)buckets[a + 2U].risk, (long long)buckets[a + 3U].risk,
            (long long)buckets[a + 4U].risk, (long long)buckets[a + 5U].risk,
            (long long)buckets[a + 6U].risk, (long long)buckets[a + 7U].risk
        );

        __m512i v_t2 = _mm512_mullo_epi64(v_cnt, v_c2);
        __m512i v_term = _mm512_xor_si512(_mm512_xor_si512(v_t1, v_t2), v_risk);
        v_acc = _mm512_mask_add_epi64(v_acc, m_nz, v_acc, v_term);
        v_t1 = _mm512_add_epi64(v_t1, v_8c1);
    }

    __attribute__((aligned(64))) uint64_t acc_lanes[8];
    _mm512_store_si512((void*)acc_lanes, v_acc);
    uint64_t rollup_hash =
        (acc_lanes[0] + acc_lanes[1]) + (acc_lanes[2] + acc_lanes[3]) +
        (acc_lanes[4] + acc_lanes[5]) + (acc_lanes[6] + acc_lanes[7]);

    *out_filtered = filtered_count;
    *out_bursts = burst_count;
    *out_rollup_hash = rollup_hash;
    return 0;
}