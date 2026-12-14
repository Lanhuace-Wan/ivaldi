#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>

static const uint64_t HASH_MULT = 0x9E3779B97F4A7C15ULL;

__attribute__((aligned(64)))
static const uint8_t IDX_RB_LO[64] = {
     0,  2,  3,  5,  6,  8,  9, 11, 12, 14, 15, 17, 18, 20, 21, 23,
    24, 26, 27, 29, 30, 32, 33, 35, 36, 38, 39, 41, 42, 44, 45, 47,
    48, 50, 51, 53, 54, 56, 57, 59, 60, 62, 63, 65, 66, 68, 69, 71,
    72, 74, 75, 77, 78, 80, 81, 83, 84, 86, 87, 89, 90, 92, 93, 95
};

__attribute__((aligned(64)))
static const uint8_t IDX_G_LO[64] = {
     1,  0,  4,  0,  7,  0, 10,  0, 13,  0, 16,  0, 19,  0, 22,  0,
    25,  0, 28,  0, 31,  0, 34,  0, 37,  0, 40,  0, 43,  0, 46,  0,
    49,  0, 52,  0, 55,  0, 58,  0, 61,  0, 64,  0, 67,  0, 70,  0,
    73,  0, 76,  0, 79,  0, 82,  0, 85,  0, 88,  0, 91,  0, 94,  0
};

static inline void rgb_to_luma_row_avx512(
    const uint8_t* __restrict rgb,
    uint8_t* __restrict dst,
    int32_t width,
    __m512i idx_rb_lo,
    __m512i idx_g_lo,
    __m512i idx_rb_hi,
    __m512i idx_g_hi,
    __m512i idx_rb_32,
    __m512i idx_g_32,
    __m512i k77_29,
    __m512i k150
) {
    const __mmask64 even_mask = 0x5555555555555555ULL;
    int32_t x = 0;

    /* 64 pixels (192 bytes) per iteration: 3 exact ZMM loads, zero over-read */
    for (; x + 64 <= width; x += 64) {
        const uint8_t* p = rgb + (size_t)x * 3U;
        __m512i v0 = _mm512_loadu_si512((const void*)(p));
        __m512i v1 = _mm512_loadu_si512((const void*)(p + 64));
        __m512i v2 = _mm512_loadu_si512((const void*)(p + 128));

        __m512i rb0 = _mm512_permutex2var_epi8(v0, idx_rb_lo, v1);
        __m512i g0  = _mm512_maskz_permutex2var_epi8(even_mask, v0, idx_g_lo, v1);
        __m512i s0  = _mm512_add_epi16(_mm512_maddubs_epi16(rb0, k77_29),
                                       _mm512_mullo_epi16(g0, k150));
        __m256i y0  = _mm512_cvtepi16_epi8(_mm512_srli_epi16(s0, 8));

        __m512i rb1 = _mm512_permutex2var_epi8(v1, idx_rb_hi, v2);
        __m512i g1  = _mm512_maskz_permutex2var_epi8(even_mask, v1, idx_g_hi, v2);
        __m512i s1  = _mm512_add_epi16(_mm512_maddubs_epi16(rb1, k77_29),
                                       _mm512_mullo_epi16(g1, k150));
        __m256i y1  = _mm512_cvtepi16_epi8(_mm512_srli_epi16(s1, 8));

        _mm256_storeu_si256((__m256i*)(dst + x), y0);
        _mm256_storeu_si256((__m256i*)(dst + x + 32), y1);
    }

    /* 32-pixel (96-byte) tail: 2 overlapping ZMM loads within [0, 95], zero over-read */
    if (x + 32 <= width) {
        const uint8_t* p = rgb + (size_t)x * 3U;
        __m512i v0 = _mm512_loadu_si512((const void*)(p));
        __m512i v1 = _mm512_loadu_si512((const void*)(p + 32));

        __m512i rb = _mm512_permutex2var_epi8(v0, idx_rb_32, v1);
        __m512i g  = _mm512_maskz_permutex2var_epi8(even_mask, v0, idx_g_32, v1);
        __m512i s  = _mm512_add_epi16(_mm512_maddubs_epi16(rb, k77_29),
                                      _mm512_mullo_epi16(g, k150));
        __m256i y  = _mm512_cvtepi16_epi8(_mm512_srli_epi16(s, 8));

        _mm256_storeu_si256((__m256i*)(dst + x), y);
        x += 32;
    }

    /* Scalar tail (< 32 pixels): strictly in-bounds */
    for (; x < width; ++x) {
        const uint8_t* p = rgb + (size_t)x * 3U;
        dst[x] = (uint8_t)((77U * (uint32_t)p[0] +
                            150U * (uint32_t)p[1] +
                            29U * (uint32_t)p[2]) >> 8);
    }

    /* Zero-pad 32 bytes past width in ring buffer so masked Sobel tail never reads uninitialized data */
    _mm256_storeu_si256((__m256i*)(dst + width), _mm256_setzero_si256());
}

__declspec(dllexport) int32_t stencil_fusion_kernel(
    const uint8_t* rgb, int32_t width, int32_t height,
    int32_t thresh,
    int64_t* out_count,
    uint64_t* out_hash
) {
    /* Strict contract & deopt guard */
    if (width < 0 || width > 8192 || height < 0 || height > 8192 ||
        thresh < 0 || out_count == NULL || out_hash == NULL ||
        (width > 0 && height > 0 && rgb == NULL)) {
        return -1;
    }

    if (width < 3 || height < 3 || thresh > 2040) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    /* L1D-resident 3-row rolling ring buffer (3 * 8256 = 24.8 KB) */
    __attribute__((aligned(64))) uint8_t ring[3][8192 + 64];

    const __m512i idx_rb_lo = _mm512_load_si512((const void*)IDX_RB_LO);
    const __m512i idx_g_lo  = _mm512_load_si512((const void*)IDX_G_LO);
    const __m512i v32_8     = _mm512_set1_epi8(32);
    const __m512i v64_8     = _mm512_set1_epi8(64);
    const __m512i idx_rb_hi = _mm512_add_epi8(idx_rb_lo, v32_8);
    const __m512i idx_g_hi  = _mm512_add_epi8(idx_g_lo, v32_8);
    const __m512i idx_rb_32 = _mm512_mask_add_epi8(
        idx_rb_lo, _mm512_cmpge_epu8_mask(idx_rb_lo, v64_8), idx_rb_lo, v32_8);
    const __m512i idx_g_32  = _mm512_mask_add_epi8(
        idx_g_lo, _mm512_cmpge_epu8_mask(idx_g_lo, v64_8), idx_g_lo, v32_8);

    const __m512i k77_29    = _mm512_set1_epi16((short)((29 << 8) | 77));
    const __m512i k150      = _mm512_set1_epi16(150);
    const __m512i v_thresh  = _mm512_set1_epi16((short)thresh);

    const __m512i v_k0_7 = _mm512_setr_epi64(
        (long long)(0ULL * HASH_MULT), (long long)(1ULL * HASH_MULT),
        (long long)(2ULL * HASH_MULT), (long long)(3ULL * HASH_MULT),
        (long long)(4ULL * HASH_MULT), (long long)(5ULL * HASH_MULT),
        (long long)(6ULL * HASH_MULT), (long long)(7ULL * HASH_MULT)
    );
    const __m512i v_k8_15  = _mm512_add_epi64(v_k0_7,  _mm512_set1_epi64((long long)(8ULL * HASH_MULT)));
    const __m512i v_k16_23 = _mm512_add_epi64(v_k0_7,  _mm512_set1_epi64((long long)(16ULL * HASH_MULT)));
    const __m512i v_k24_31 = _mm512_add_epi64(v_k0_7,  _mm512_set1_epi64((long long)(24ULL * HASH_MULT)));

    const size_t stride = (size_t)width * 3U;
    uint8_t* ru = ring[0];
    uint8_t* rc = ring[1];
    uint8_t* rd = ring[2];

    /* Pre-fill first two rows into ring buffer */
    rgb_to_luma_row_avx512(rgb, ru, width,
                           idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                           idx_rb_32, idx_g_32, k77_29, k150);
    rgb_to_luma_row_avx512(rgb + stride, rc, width,
                           idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                           idx_rb_32, idx_g_32, k77_29, k150);

    int64_t count = 0;
    __m512i v_hash0 = _mm512_setzero_si512();
    __m512i v_hash1 = _mm512_setzero_si512();

    const int32_t x_end = width - 1;
    const uint64_t step32_tag = 32ULL * HASH_MULT;

    for (int32_t y = 1; y < height - 1; ++y) {
        rgb_to_luma_row_avx512(rgb + (size_t)(y + 1) * stride, rd, width,
                               idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                               idx_rb_32, idx_g_32, k77_29, k150);

        uint64_t base_tag = ((uint64_t)y * (uint64_t)width + 2ULL) * HASH_MULT;
        int32_t x = 1;

        /* 32-wide AVX-512BW Sobel + Threshold + Hash fusion */
        for (; x + 32 <= x_end; x += 32) {
            __m512i ul = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(ru + x - 1)));
            __m512i uc = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(ru + x)));
            __m512i ur = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(ru + x + 1)));
            __m512i cl = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rc + x - 1)));
            __m512i cr = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rc + x + 1)));
            __m512i dl = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rd + x - 1)));
            __m512i dc = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rd + x)));
            __m512i dr = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rd + x + 1)));

            __m512i ch = _mm512_sub_epi16(cr, cl);
            __m512i gx = _mm512_add_epi16(_mm512_sub_epi16(ur, ul), _mm512_sub_epi16(dr, dl));
            gx = _mm512_add_epi16(gx, _mm512_add_epi16(ch, ch));

            __m512i cv = _mm512_sub_epi16(dc, uc);
            __m512i gy = _mm512_add_epi16(_mm512_sub_epi16(dl, ul), _mm512_sub_epi16(dr, ur));
            gy = _mm512_add_epi16(gy, _mm512_add_epi16(cv, cv));

            __m512i mag = _mm512_add_epi16(_mm512_abs_epi16(gx), _mm512_abs_epi16(gy));
            __mmask32 mask = _mm512_cmpge_epi16_mask(mag, v_thresh);

            if (mask) {
                count += (int64_t)__builtin_popcount(mask);
                __m512i vb = _mm512_set1_epi64((long long)base_tag);

                __m512i m0 = _mm512_cvtepu16_epi64(_mm512_castsi512_si128(mag));
                __m512i m1 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 1));
                __m512i m2 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 2));
                __m512i m3 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 3));

                v_hash0 = _mm512_mask_add_epi64(
                    v_hash0, (__mmask8)(mask), v_hash0,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k0_7), m0));
                v_hash1 = _mm512_mask_add_epi64(
                    v_hash1, (__mmask8)(mask >> 8), v_hash1,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k8_15), m1));
                v_hash0 = _mm512_mask_add_epi64(
                    v_hash0, (__mmask8)(mask >> 16), v_hash0,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k16_23), m2));
                v_hash1 = _mm512_mask_add_epi64(
                    v_hash1, (__mmask8)(mask >> 24), v_hash1,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k24_31), m3));
            }
            base_tag += step32_tag;
        }

        /* Masked AVX-512 tail for remaining 1..31 interior pixels */
        if (x < x_end) {
            uint32_t rem = (uint32_t)(x_end - x);
            __mmask32 tail_mask = (__mmask32)((1ULL << rem) - 1ULL);

            __m512i ul = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(ru + x - 1)));
            __m512i uc = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(ru + x)));
            __m512i ur = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(ru + x + 1)));
            __m512i cl = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rc + x - 1)));
            __m512i cr = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rc + x + 1)));
            __m512i dl = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rd + x - 1)));
            __m512i dc = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rd + x)));
            __m512i dr = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(rd + x + 1)));

            __m512i ch = _mm512_sub_epi16(cr, cl);
            __m512i gx = _mm512_add_epi16(_mm512_sub_epi16(ur, ul), _mm512_sub_epi16(dr, dl));
            gx = _mm512_add_epi16(gx, _mm512_add_epi16(ch, ch));

            __m512i cv = _mm512_sub_epi16(dc, uc);
            __m512i gy = _mm512_add_epi16(_mm512_sub_epi16(dl, ul), _mm512_sub_epi16(dr, ur));
            gy = _mm512_add_epi16(gy, _mm512_add_epi16(cv, cv));

            __m512i mag = _mm512_add_epi16(_mm512_abs_epi16(gx), _mm512_abs_epi16(gy));
            __mmask32 mask = _mm512_cmpge_epi16_mask(mag, v_thresh) & tail_mask;

            if (mask) {
                count += (int64_t)__builtin_popcount(mask);
                __m512i vb = _mm512_set1_epi64((long long)base_tag);

                __m512i m0 = _mm512_cvtepu16_epi64(_mm512_castsi512_si128(mag));
                __m512i m1 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 1));
                __m512i m2 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 2));
                __m512i m3 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 3));

                v_hash0 = _mm512_mask_add_epi64(
                    v_hash0, (__mmask8)(mask), v_hash0,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k0_7), m0));
                v_hash1 = _mm512_mask_add_epi64(
                    v_hash1, (__mmask8)(mask >> 8), v_hash1,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k8_15), m1));
                v_hash0 = _mm512_mask_add_epi64(
                    v_hash0, (__mmask8)(mask >> 16), v_hash0,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k16_23), m2));
                v_hash1 = _mm512_mask_add_epi64(
                    v_hash1, (__mmask8)(mask >> 24), v_hash1,
                    _mm512_xor_si512(_mm512_add_epi64(vb, v_k24_31), m3));
            }
        }

        /* Rotate ring buffer pointers */
        uint8_t* tmp = ru;
        ru = rc;
        rc = rd;
        rd = tmp;
    }

    __attribute__((aligned(64))) uint64_t hash_lanes[8];
    _mm512_store_si512((void*)hash_lanes, _mm512_add_epi64(v_hash0, v_hash1));
    uint64_t acc_hash = hash_lanes[0] + hash_lanes[1] + hash_lanes[2] + hash_lanes[3] +
                        hash_lanes[4] + hash_lanes[5] + hash_lanes[6] + hash_lanes[7];

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}