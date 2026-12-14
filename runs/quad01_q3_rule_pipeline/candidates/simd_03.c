#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct __attribute__((aligned(32))) {
    int64_t  last_ts;
    uint64_t risk;
    uint32_t cnt;
    uint32_t _pad[3];
} AcctState;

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
    if (n < 0 || burst_window < 0 || !out_filtered || !out_bursts || !out_rollup_hash ||
        (n > 0 && (!ts || !acct_id || !flags || !amount_cents || !score_bp))) {
        return -1;
    }

    if (n == 0) {
        *out_filtered = 0;
        *out_bursts = 0;
        *out_rollup_hash = 0;
        return 0;
    }

    const uint32_t un = (uint32_t)n;

    /* Fast path when no int16_t score_bp can ever satisfy score_bp >= min_score:
       still validate acct_id[i] < 4096 for all events via 32-wide AVX-512BW. */
    if (min_score > 32767) {
        const __m512i v_4096_512 = _mm512_set1_epi16((short)4096);
        uint32_t i = 0U;
        const uint32_t vec_end = un & ~31U;
        for (; i < vec_end; i += 32U) {
            __m512i vacct = _mm512_loadu_si512((const void*)(acct_id + i));
            __mmask32 bad = _mm512_cmpge_epu16_mask(vacct, v_4096_512);
            if (__builtin_expect(bad != 0U, 0)) {
                return -1;
            }
        }
        for (; i < un; ++i) {
            if (acct_id[i] >= 4096U) {
                return -1;
            }
        }
        *out_filtered = 0;
        *out_bursts = 0;
        *out_rollup_hash = 0;
        return 0;
    }

    const int16_t min_score_16 = (min_score < -32768) ? (int16_t)(-32768) : (int16_t)min_score;
    const uint64_t u_burst_window = (uint64_t)burst_window;

    /* 32-byte aligned AoS: 128 KB total (fits in Tiger Lake L2), 1 cache line per account. */
    AcctState states[4096] __attribute__((aligned(64)));
    memset(states, 0, sizeof(states));

    enum { CHUNK_SIZE = 512 };
    uint32_t idx_buf[CHUNK_SIZE + 16] __attribute__((aligned(64)));

    const __m256i v_4096        = _mm256_set1_epi16((short)4096);
    const __m128i v_mask5       = _mm_set1_epi8(5);
    const __m128i v_one8        = _mm_set1_epi8(1);
    const __m512i v_min_amt     = _mm512_set1_epi32(min_amt);
    const __m256i v_min_score16 = _mm256_set1_epi16(min_score_16);
    const __m512i v_seq         = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    const __m512i v_16          = _mm512_set1_epi32(16);

    int64_t filtered_count = 0;
    int64_t burst_count = 0;

    for (uint32_t base = 0U; base < un; base += (uint32_t)CHUNK_SIZE) {
        const uint32_t rem = un - base;
        const uint32_t chunk_len = (rem < (uint32_t)CHUNK_SIZE) ? rem : (uint32_t)CHUNK_SIZE;
        const uint32_t end_chunk = base + chunk_len;
        const uint32_t end_vec = base + (chunk_len & ~15U);

        uint32_t count = 0U;
        uint32_t i = base;
        __m512i v_idx = _mm512_add_epi32(v_seq, _mm512_set1_epi32((int32_t)base));

        /* Stage 1 (AVX-512F/BW/VL): 16-wide domain guard + predicate mask + compressstore */
        for (; i < end_vec; i += 16U) {
            __m256i vacct = _mm256_loadu_si256((const __m256i*)(acct_id + i));
            __mmask16 bad_acct = _mm256_cmpge_epu16_mask(vacct, v_4096);
            if (__builtin_expect(bad_acct != 0U, 0)) {
                return -1;
            }

            __m128i vf = _mm_loadu_si128((const __m128i*)(flags + i));
            __mmask16 m_flags = _mm_cmpeq_epi8_mask(_mm_and_si128(vf, v_mask5), v_one8);

            __m512i vamt = _mm512_loadu_si512((const void*)(amount_cents + i));
            __mmask16 m_amt = _mm512_mask_cmpge_epi32_mask(m_flags, vamt, v_min_amt);

            __m256i vscore = _mm256_loadu_si256((const __m256i*)(score_bp + i));
            __mmask16 pass_mask = _mm256_mask_cmpge_epi16_mask(m_amt, vscore, v_min_score16);

            _mm512_mask_compressstoreu_epi32((void*)(idx_buf + count), pass_mask, v_idx);
            count += (uint32_t)__builtin_popcount((unsigned int)pass_mask);
            v_idx = _mm512_add_epi32(v_idx, v_16);
        }

        /* Scalar tail for final chunk if n % 16 != 0 */
        for (; i < end_chunk; ++i) {
            if (acct_id[i] >= 4096U) {
                return -1;
            }
            if (((flags[i] & 5U) == 1U) &&
                (amount_cents[i] >= min_amt) &&
                ((int32_t)score_bp[i] >= min_score)) {
                idx_buf[count++] = i;
            }
        }

        filtered_count += (int64_t)count;

        /* Stage 2: Zero-branch-misprediction chronological stateful update */
        for (uint32_t k = 0U; k < count; ++k) {
            const uint32_t idx = idx_buf[k];
            const uint32_t acct = acct_id[idx];
            const int64_t cur_ts = ts[idx];
            const int64_t amt64 = (int64_t)amount_cents[idx];
            const int64_t sc64 = (int64_t)score_bp[idx];

            AcctState* const st = &states[acct];
            const uint32_t cnt = st->cnt;
            const int64_t prev_ts = st->last_ts;
            const uint64_t diff = (uint64_t)cur_ts - (uint64_t)prev_ts;
            const uint32_t is_burst =
                (uint32_t)((cnt != 0U) & (cur_ts >= prev_ts) & (diff <= u_burst_window));

            st->last_ts = cur_ts;
            st->cnt = cnt + 1U;
            burst_count += (int64_t)is_burst;

            const int64_t risk = amt64 + (is_burst ? (amt64 * 2) : 0) + (sc64 * 16);
            st->risk += (uint64_t)risk;
        }
    }

    /* Stage 3: Branchless 4-way unrolled rollup digest */
    uint64_t h0 = 0ULL, h1 = 0ULL, h2 = 0ULL, h3 = 0ULL;
    if (filtered_count > 0) {
        for (uint32_t a = 0U; a < 4096U; a += 4U) {
            const uint32_t c0 = states[a + 0U].cnt;
            const uint32_t c1 = states[a + 1U].cnt;
            const uint32_t c2 = states[a + 2U].cnt;
            const uint32_t c3 = states[a + 3U].cnt;

            const uint64_t m0 = 0ULL - (uint64_t)(c0 != 0U);
            const uint64_t m1 = 0ULL - (uint64_t)(c1 != 0U);
            const uint64_t m2 = 0ULL - (uint64_t)(c2 != 0U);
            const uint64_t m3 = 0ULL - (uint64_t)(c3 != 0U);

            const uint64_t t0 = (((uint64_t)(a + 1U) * 0x9E3779B97F4A7C15ULL)
                               ^ ((uint64_t)c0 * 0xBF58476D1CE4E5B9ULL)
                               ^ states[a + 0U].risk) & m0;
            const uint64_t t1 = (((uint64_t)(a + 2U) * 0x9E3779B97F4A7C15ULL)
                               ^ ((uint64_t)c1 * 0xBF58476D1CE4E5B9ULL)
                               ^ states[a + 1U].risk) & m1;
            const uint64_t t2 = (((uint64_t)(a + 3U) * 0x9E3779B97F4A7C15ULL)
                               ^ ((uint64_t)c2 * 0xBF58476D1CE4E5B9ULL)
                               ^ states[a + 2U].risk) & m2;
            const uint64_t t3 = (((uint64_t)(a + 4U) * 0x9E3779B97F4A7C15ULL)
                               ^ ((uint64_t)c3 * 0xBF58476D1CE4E5B9ULL)
                               ^ states[a + 3U].risk) & m3;

            h0 += t0;
            h1 += t1;
            h2 += t2;
            h3 += t3;
        }
    }

    *out_filtered = filtered_count;
    *out_bursts = burst_count;
    *out_rollup_hash = (h0 + h1) + (h2 + h3);
    return 0;
}