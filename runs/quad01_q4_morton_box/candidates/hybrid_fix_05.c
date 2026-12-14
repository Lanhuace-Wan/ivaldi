#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

__declspec(dllexport) int32_t morton_box_kernel(
    const uint64_t* codes, int32_t n,
    uint32_t x_min, uint32_t x_max,
    uint32_t y_min, uint32_t y_max,
    int64_t* out_count,
    uint64_t* out_hash
) {
    if (n < 0 || out_count == NULL || out_hash == NULL || (n > 0 && codes == NULL)) {
        return -1;
    }

    if (n == 0 || x_min > x_max || y_min > y_max) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    const uint64_t EVEN_MASK = 0x5555555555555555ULL;
    const uint64_t ODD_MASK  = 0xAAAAAAAAAAAAAAAAULL;
    const uint64_t K         = 0x9E3779B97F4A7C15ULL;

    const uint64_t sxmn = _pdep_u64((uint64_t)x_min, EVEN_MASK);
    const uint64_t sxmx = _pdep_u64((uint64_t)x_max, EVEN_MASK);
    const uint64_t symn = _pdep_u64((uint64_t)y_min, ODD_MASK);
    const uint64_t symx = _pdep_u64((uint64_t)y_max, ODD_MASK);

    const __m512i E    = _mm512_set1_epi64((long long)EVEN_MASK);
    const __m512i O    = _mm512_set1_epi64((long long)ODD_MASK);
    const __m512i vxmn = _mm512_set1_epi64((long long)sxmn);
    const __m512i vxmx = _mm512_set1_epi64((long long)sxmx);
    const __m512i vymn = _mm512_set1_epi64((long long)symn);
    const __m512i vymx = _mm512_set1_epi64((long long)symx);

    const __m512i v8K = _mm512_set1_epi64((long long)(8ULL * K));
    __m512i hk = _mm512_set_epi64(
        (long long)(8ULL * K), (long long)(7ULL * K),
        (long long)(6ULL * K), (long long)(5ULL * K),
        (long long)(4ULL * K), (long long)(3ULL * K),
        (long long)(2ULL * K), (long long)(1ULL * K)
    );

    __m512i acc = _mm512_setzero_si512();
    int64_t cnt = 0;
    int32_t i = 0;

    for (; i <= n - 8; i += 8) {
        __m512i c  = _mm512_loadu_si512((const void*)(codes + i));
        __m512i xe = _mm512_and_si512(c, E);
        __m512i yo = _mm512_and_si512(c, O);

        __mmask8 k = _mm512_cmp_epu64_mask(xe, vxmn, _MM_CMPINT_NLT)
                   & _mm512_cmp_epu64_mask(xe, vxmx, _MM_CMPINT_LE)
                   & _mm512_cmp_epu64_mask(yo, vymn, _MM_CMPINT_NLT)
                   & _mm512_cmp_epu64_mask(yo, vymx, _MM_CMPINT_LE);

        if (k) {
            __m512i x_xor_y_even = _mm512_and_si512(_mm512_xor_si512(c, _mm512_srli_epi64(c, 1)), E);
            __m512i w = _mm512_popcnt_epi64(x_xor_y_even);
            acc = _mm512_mask_add_epi64(acc, k, acc, _mm512_add_epi64(hk, w));
            cnt += __builtin_popcount((unsigned int)k);
        }

        hk = _mm512_add_epi64(hk, v8K);
    }

    if (i < n) {
        int32_t rem = n - i;
        __mmask8 tail = (__mmask8)((1U << rem) - 1U);
        __m512i c  = _mm512_maskz_loadu_epi64(tail, (const void*)(codes + i));
        __m512i xe = _mm512_and_si512(c, E);
        __m512i yo = _mm512_and_si512(c, O);

        __mmask8 k = _mm512_cmp_epu64_mask(xe, vxmn, _MM_CMPINT_NLT)
                   & _mm512_cmp_epu64_mask(xe, vxmx, _MM_CMPINT_LE)
                   & _mm512_cmp_epu64_mask(yo, vymn, _MM_CMPINT_NLT)
                   & _mm512_cmp_epu64_mask(yo, vymx, _MM_CMPINT_LE)
                   & tail;

        if (k) {
            __m512i x_xor_y_even = _mm512_and_si512(_mm512_xor_si512(c, _mm512_srli_epi64(c, 1)), E);
            __m512i w = _mm512_popcnt_epi64(x_xor_y_even);
            acc = _mm512_mask_add_epi64(acc, k, acc, _mm512_add_epi64(hk, w));
            cnt += __builtin_popcount((unsigned int)k);
        }
    }

    *out_count = cnt;
    *out_hash = (uint64_t)_mm512_reduce_add_epi64(acc);
    return 0;
}