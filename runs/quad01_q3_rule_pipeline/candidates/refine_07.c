#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef struct __attribute__((aligned(32))) {
    int64_t  last_ts;
    uint64_t risk;
    uint64_t cnt;
    uint64_t pad1;
} Bucket;

static const __attribute__((aligned(64))) uint16_t kInitOff0[32] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

static const __attribute__((aligned(64))) uint16_t kInitOff1[32] = {
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
};

static inline int validate_acct_ids_only(const uint16_t* acct_id, int64_t n) {
    int64_t i = 0;
    const __m512i v_f000 = _mm512_set1_epi16((short)0xF000);
    for (; i + 64 <= n; i += 64) {
        __m512i va0 = _mm512_loadu_si512((const void*)(acct_id + i));
        __m512i va1 = _mm512_loadu_si512((const void*)(acct_id + i + 32));
        __m512i vor = _mm512_or_si512(va0, va1);
        if (__builtin_expect(_mm512_test_epi16_mask(vor, v_f000) != 0, 0)) {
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

static inline __attribute__((always_inline)) void flush_stage2(
    Bucket* __restrict__ buckets,
    const uint16_t* __restrict__ off_buf,
    const uint16_t* __restrict__ acct_buf,
    uint32_t buf_cnt,
    const int64_t* __restrict__ ts_t,
    const int32_t* __restrict__ amt_t,
    const int16_t* __restrict__ score_t,
    uint64_t u_burst_window,
    int64_t* __restrict__ burst_count_io
) {
    int64_t bursts = *burst_count_io;
    const uint32_t pf_dist = 12U;
    uint32_t k = 0U;

    for (; k + pf_dist < buf_cnt; ++k) {
        _mm_prefetch((const char*)&buckets[acct_buf[k + pf_dist]], _MM_HINT_T0);
        _mm_prefetch((const char*)&ts_t[off_buf[k + pf_dist]], _MM_HINT_T0);

        uint32_t off = (uint32_t)off_buf[k];
        uint32_t acct = (uint32_t)acct_buf[k];
        Bucket* b = &buckets[acct];

        int64_t cur_ts = ts_t[off];
        int64_t amt = (int64_t)amt_t[off];
        uint64_t base_risk = (uint64_t)amt + (uint64_t)((int64_t)score_t[off] * 16LL);
        uint64_t burst_risk = base_risk + (uint64_t)(amt * 2LL);

        uint64_t c = b->cnt;
        int64_t prev_ts = b->last_ts;
        uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
        int is_burst = (c != 0ULL) & (cur_ts >= prev_ts) & (diff <= u_burst_window);

        b->last_ts = cur_ts;
        b->cnt = c + 1ULL;
        bursts += (int64_t)is_burst;
        b->risk += is_burst ? burst_risk : base_risk;
    }

    for (; k < buf_cnt; ++k) {
        uint32_t off = (uint32_t)off_buf[k];
        uint32_t acct = (uint32_t)acct_buf[k];
        Bucket* b = &buckets[acct];

        int64_t cur_ts = ts_t[off];
        int64_t amt = (int64_t)amt_t[off];
        uint64_t base_risk = (uint64_t)amt + (uint64_t)((int64_t)score_t[off] * 16LL);
        uint64_t burst_risk = base_risk + (uint64_t)(amt * 2LL);

        uint64_t c = b->cnt;
        int64_t prev_ts = b->last_ts;
        uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
        int is_burst = (c != 0ULL) & (cur_ts >= prev_ts) & (diff <= u_burst_window);

        b->last_ts = cur_ts;
        b->cnt = c + 1ULL;
        bursts += (int64_t)is_burst;
        b->risk += is_burst ? burst_risk : base_risk;
    }

    *burst_count_io = bursts;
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

    __attribute__((aligned(64))) uint16_t off_buf[320];
    __attribute__((aligned(64))) uint16_t acct_buf[320];

    const uint64_t u_burst_window = (uint64_t)burst_window;
    const int16_t min_score16 = (min_score < -32768) ? (int16_t)-32768 : (int16_t)min_score;

    const __m512i v_f000        = _mm512_set1_epi16((short)0xF000);
    const __m512i v_five8       = _mm512_set1_epi8(5);
    const __m512i v_one8        = _mm512_set1_epi8(1);
    const __m512i v_min_score16 = _mm512_set1_epi16(min_score16);
    const __m512i v_min_amt32   = _mm512_set1_epi32(min_amt);
    const __m512i v_64_16       = _mm512_set1_epi16(64);
    const __m512i v_init_off0   = _mm512_load_si512((const void*)kInitOff0);
    const __m512i v_init_off1   = _mm512_load_si512((const void*)kInitOff1);

    int64_t filtered_count = 0;
    int64_t burst_count = 0;

    /* Tiled 64-wide AVX-512F/BW/VBMI2 Stage 1 + L1-compacted prefetched Stage 2 */
    for (int64_t base = 0; base < n64; base += 32768) {
        int64_t tile_n = n64 - base;
        if (tile_n > 32768) {
            tile_n = 32768;
        }

        const int64_t*  ts_t    = ts + base;
        const uint16_t* acct_t  = acct_id + base;
        const uint8_t*  flags_t = flags + base;
        const int32_t*  amt_t   = amount_cents + base;
        const int16_t*  score_t = score_bp + base;

        __m512i v_off0 = v_init_off0;
        __m512i v_off1 = v_init_off1;
        uint32_t buf_cnt = 0U;
        int64_t j = 0;

        for (; j + 64 <= tile_n; j += 64) {
            __m512i va0 = _mm512_loadu_si512((const void*)(acct_t + j));
            __m512i va1 = _mm512_loadu_si512((const void*)(acct_t + j + 32));
            __m512i vor = _mm512_or_si512(va0, va1);
            if (__builtin_expect(_mm512_test_epi16_mask(vor, v_f000) != 0, 0)) {
                return -1;
            }

            /* Independent predicate evaluations for full ILP */
            __m512i vf = _mm512_loadu_si512((const void*)(flags_t + j));
            __mmask64 mf = _mm512_cmpeq_epi8_mask(_mm512_and_si512(vf, v_five8), v_one8);

            __mmask32 ms0 = _mm512_cmpge_epi16_mask(
                _mm512_loadu_si512((const void*)(score_t + j)),
                v_min_score16
            );
            __mmask32 ms1 = _mm512_cmpge_epi16_mask(
                _mm512_loadu_si512((const void*)(score_t + j + 32)),
                v_min_score16
            );

            __mmask16 ma0 = _mm512_cmpge_epi32_mask(
                _mm512_loadu_si512((const void*)(amt_t + j)),
                v_min_amt32
            );
            __mmask16 ma1 = _mm512_cmpge_epi32_mask(
                _mm512_loadu_si512((const void*)(amt_t + j + 16)),
                v_min_amt32
            );
            __mmask16 ma2 = _mm512_cmpge_epi32_mask(
                _mm512_loadu_si512((const void*)(amt_t + j + 32)),
                v_min_amt32
            );
            __mmask16 ma3 = _mm512_cmpge_epi32_mask(
                _mm512_loadu_si512((const void*)(amt_t + j + 48)),
                v_min_amt32
            );

            __mmask32 m_amt0 = (__mmask32)ma0 | ((__mmask32)ma1 << 16);
            __mmask32 m_amt1 = (__mmask32)ma2 | ((__mmask32)ma3 << 16);

            __mmask32 m0 = (__mmask32)mf & ms0 & m_amt0;
            __mmask32 m1 = (__mmask32)(mf >> 32) & ms1 & m_amt1;

            _mm512_mask_compressstoreu_epi16((void*)(off_buf + buf_cnt), m0, v_off0);
            _mm512_mask_compressstoreu_epi16((void*)(acct_buf + buf_cnt), m0, va0);
            buf_cnt += (uint32_t)__builtin_popcount(m0);

            _mm512_mask_compressstoreu_epi16((void*)(off_buf + buf_cnt), m1, v_off1);
            _mm512_mask_compressstoreu_epi16((void*)(acct_buf + buf_cnt), m1, va1);
            buf_cnt += (uint32_t)__builtin_popcount(m1);

            v_off0 = _mm512_add_epi16(v_off0, v_64_16);
            v_off1 = _mm512_add_epi16(v_off1, v_64_16);

            if (__builtin_expect(buf_cnt >= 192U, 0)) {
                filtered_count += (int64_t)buf_cnt;
                flush_stage2(buckets, off_buf, acct_buf, buf_cnt,
                             ts_t, amt_t, score_t, u_burst_window, &burst_count);
                buf_cnt = 0U;
            }
        }

        /* Scalar tail for remaining < 64 events in tile */
        for (; j < tile_n; ++j) {
            uint16_t acct = acct_t[j];
            if (__builtin_expect(acct >= 4096U, 0)) {
                return -1;
            }
            if (((flags_t[j] & 5U) == 1U) &&
                (amt_t[j] >= min_amt) &&
                ((int32_t)score_t[j] >= min_score)) {
                off_buf[buf_cnt] = (uint16_t)j;
                acct_buf[buf_cnt] = acct;
                buf_cnt += 1U;
            }
        }

        if (buf_cnt > 0U) {
            filtered_count += (int64_t)buf_cnt;
            flush_stage2(buckets, off_buf, acct_buf, buf_cnt,
                         ts_t, amt_t, score_t, u_burst_window, &burst_count);
        }
    }

    /* Stage 3: 2x-unrolled 16-wide AVX-512DQ/F Rollup Digest using full ZMM loads */
    const uint64_t C1 = 0x9E3779B97F4A7C15ULL;
    const uint64_t C2 = 0xBF58476D1CE4E5B9ULL;

    __m512i v_acc0 = _mm512_setzero_si512();
    __m512i v_acc1 = _mm512_setzero_si512();

    __m512i v_t1_0 = _mm512_setr_epi64(
        (long long)(1ULL * C1), (long long)(2ULL * C1),
        (long long)(3ULL * C1), (long long)(4ULL * C1),
        (long long)(5ULL * C1), (long long)(6ULL * C1),
        (long long)(7ULL * C1), (long long)(8ULL * C1)
    );
    __m512i v_t1_1 = _mm512_setr_epi64(
        (long long)( 9ULL * C1), (long long)(10ULL * C1),
        (long long)(11ULL * C1), (long long)(12ULL * C1),
        (long long)(13ULL * C1), (long long)(14ULL * C1),
        (long long)(15ULL * C1), (long long)(16ULL * C1)
    );

    const __m512i v_16c1   = _mm512_set1_epi64((long long)(16ULL * C1));
    const __m512i v_c2     = _mm512_set1_epi64((long long)C2);
    const __m512i idx_risk = _mm512_setr_epi64(1, 5,  9, 13, 1, 5,  9, 13);
    const __m512i idx_cnt  = _mm512_setr_epi64(2, 6, 10, 14, 2, 6, 10, 14);

    const char* bp = (const char*)buckets;
    for (uint32_t a = 0U; a < 4096U; a += 16U, bp += 512) {
        __m512i l0 = _mm512_load_si512((const void*)(bp +   0));
        __m512i l1 = _mm512_load_si512((const void*)(bp +  64));
        __m512i l2 = _mm512_load_si512((const void*)(bp + 128));
        __m512i l3 = _mm512_load_si512((const void*)(bp + 192));

        __m512i r01 = _mm512_permutex2var_epi64(l0, idx_risk, l1);
        __m512i r23 = _mm512_permutex2var_epi64(l2, idx_risk, l3);
        __m512i v_risk0 = _mm512_shuffle_i64x2(r01, r23, 0x44);

        __m512i c01 = _mm512_permutex2var_epi64(l0, idx_cnt, l1);
        __m512i c23 = _mm512_permutex2var_epi64(l2, idx_cnt, l3);
        __m512i v_cnt0 = _mm512_shuffle_i64x2(c01, c23, 0x44);

        __m512i l4 = _mm512_load_si512((const void*)(bp + 256));
        __m512i l5 = _mm512_load_si512((const void*)(bp + 320));
        __m512i l6 = _mm512_load_si512((const void*)(bp + 384));
        __m512i l7 = _mm512_load_si512((const void*)(bp + 448));

        __m512i r45 = _mm512_permutex2var_epi64(l4, idx_risk, l5);
        __m512i r67 = _mm512_permutex2var_epi64(l6, idx_risk, l7);
        __m512i v_risk1 = _mm512_shuffle_i64x2(r45, r67, 0x44);

        __m512i c45 = _mm512_permutex2var_epi64(l4, idx_cnt, l5);
        __m512i c67 = _mm512_permutex2var_epi64(l6, idx_cnt, l7);
        __m512i v_cnt1 = _mm512_shuffle_i64x2(c45, c67, 0x44);

        __mmask8 m_nz0 = _mm512_test_epi64_mask(v_cnt0, v_cnt0);
        __mmask8 m_nz1 = _mm512_test_epi64_mask(v_cnt1, v_cnt1);

        __m512i v_t2_0 = _mm512_mullo_epi64(v_cnt0, v_c2);
        __m512i v_t2_1 = _mm512_mullo_epi64(v_cnt1, v_c2);

        __m512i v_term0 = _mm512_ternarylogic_epi64(v_t1_0, v_t2_0, v_risk0, 0x96);
        __m512i v_term1 = _mm512_ternarylogic_epi64(v_t1_1, v_t2_1, v_risk1, 0x96);

        v_acc0 = _mm512_mask_add_epi64(v_acc0, m_nz0, v_acc0, v_term0);
        v_acc1 = _mm512_mask_add_epi64(v_acc1, m_nz1, v_acc1, v_term1);

        v_t1_0 = _mm512_add_epi64(v_t1_0, v_16c1);
        v_t1_1 = _mm512_add_epi64(v_t1_1, v_16c1);
    }

    __m512i v_acc = _mm512_add_epi64(v_acc0, v_acc1);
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