const __m512i E = _mm512_set1_epi64(0x5555555555555555ULL);
const __m512i O = _mm512_set1_epi64((long long)0xAAAAAAAAAAAAAAAAULL);
// sxmn = spread(x_min), sxmx = spread(x_max)
// symn = spread(y_min) << 1, symx = spread(y_max) << 1   (all as uint64)
__m512i xe = _mm512_and_si512(c, E), yo = _mm512_and_si512(c, O);
__mmask8 k = _mm512_cmp_epu64_mask(xe, vxmn, _MM_CMPINT_NLT)
           & _mm512_cmp_epu64_mask(xe, vxmx, _MM_CMPINT_LE)
           & _mm512_cmp_epu64_mask(yo, vymn, _MM_CMPINT_NLT)
           & _mm512_cmp_epu64_mask(yo, vymx, _MM_CMPINT_LE) & tail;
__m512i w = _mm512_popcnt_epi64(_mm512_and_si512(_mm512_xor_si512(c, _mm512_srli_epi64(c, 1)), E));
acc = _mm512_mask_add_epi64(acc, k, acc, _mm512_add_epi64(hk, w));
cnt += __builtin_popcount(k);  hk = _mm512_add_epi64(hk, v8K);