#include <stdint.h>
#include <string.h>
#include <immintrin.h>

typedef struct { int64_t last_ts; uint64_t risk; } bucket_t;   /* 16 B, never straddles */

__declspec(dllexport) int32_t rule_pipeline_kernel(
    const int64_t* ts, const uint16_t* acct_id, const uint8_t* flags,
    const int32_t* amount_cents, const int16_t* score_bp, int32_t n,
    int32_t min_amt, int32_t min_score, int64_t burst_window,
    int64_t* out_filtered, int64_t* out_bursts, uint64_t* out_rollup_hash)
{
    if (n < 0 || burst_window < 0 || !out_filtered || !out_bursts || !out_rollup_hash ||
        (n > 0 && (!ts || !acct_id || !flags || !amount_cents || !score_bp)))
        return -1;

    /* P0-2: full-domain acct validation BEFORE any state mutation */
    const __m512i hi = _mm512_set1_epi16((short)0xF000);
    for (int64_t i = 0; i < n; i += 32) {
        int64_t rem = (int64_t)n - i;
        __mmask32 m = rem >= 32 ? (__mmask32)0xFFFFFFFFu : (__mmask32)((1u << rem) - 1u);
        __m512i v = _mm512_maskz_loadu_epi16(m, acct_id + i);
        if (_mm512_mask_test_epi16_mask(m, v, hi)) return -1;
    }

    bucket_t bk[4096];
    uint32_t cnt[4096];
    memset(bk, 0, sizeof bk);
    memset(cnt, 0, sizeof cnt);

    uint32_t hits[256 + 16];
    const __m512i iota  = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i vamt  = _mm512_set1_epi32(min_amt);
    const __m512i vsc   = _mm512_set1_epi32(min_score);   /* P0-3: 32-bit compare */
    const __m512i five  = _mm512_set1_epi32(5);
    const __m512i one   = _mm512_set1_epi32(1);
    const uint64_t bw   = (uint64_t)burst_window;
    int64_t filtered = 0, bursts = 0;

    for (int64_t base = 0; base < n; base += 256) {       /* P1-1: 64-bit base */
        int64_t blk_end = base + 256 < n ? base + 256 : n;
        uint32_t h = 0;
        for (int64_t i = base; i < blk_end; i += 16) {
            int64_t rem = blk_end - i;
            __mmask16 tm = rem >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1u);
            __m512i f  = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(tm, flags + i));
            __m512i a  = _mm512_maskz_loadu_epi32(tm, amount_cents + i);
            __m512i s  = _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(tm, score_bp + i));
            __mmask16 m = _mm512_mask_cmpeq_epi32_mask(tm, _mm512_and_si512(f, five), one);
            m = _mm512_mask_cmpge_epi32_mask(m, a, vamt);
            m = _mm512_mask_cmpge_epi32_mask(m, s, vsc);
            __m512i idx = _mm512_add_epi32(_mm512_set1_epi32((int32_t)(uint32_t)i), iota);
            _mm512_storeu_si512((void*)(hits + h), _mm512_maskz_compress_epi32(m, idx)); /* P1-5 */
            h += (uint32_t)__builtin_popcount((unsigned)m);
        }
        for (uint32_t k = 0; k < h; ++k) {
            uint32_t j = (k + 8 < h) ? k + 8 : h - 1;        /* P0-1: clamped prefetch */
            _mm_prefetch((const char*)&bk[acct_id[hits[j]]], _MM_HINT_T0);
            uint32_t i  = hits[k];
            uint32_t ac = acct_id[i];
            int64_t  t  = ts[i];
            int64_t  lt = bk[ac].last_ts;
            uint32_t c  = cnt[ac];
            int64_t  b  = (int64_t)((c != 0) & (t >= lt) & (((uint64_t)t - (uint64_t)lt) <= bw));
            int64_t  r  = (int64_t)amount_cents[i] * (1 + 2 * b) + (int64_t)score_bp[i] * 16;
            bk[ac].last_ts = t;
            bk[ac].risk   += (uint64_t)r;
            cnt[ac]        = c + 1;
            bursts        += b;
        }
        filtered += h;
    }

    uint64_t hash = 0;
    for (uint32_t a = 0; a < 4096; ++a) {
        if (cnt[a]) {
            hash += ((uint64_t)(a + 1) * 0x9E3779B97F4A7C15ULL) ^
                    ((uint64_t)cnt[a]  * 0xBF58476D1CE4E5B9ULL) ^ bk[a].risk;
        }
    }

    *out_filtered = filtered;
    *out_bursts = bursts;
    *out_rollup_hash = hash;
    return 0;
}