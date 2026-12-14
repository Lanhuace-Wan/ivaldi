#include <stddef.h>
#include <stdint.h>
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && \
    defined(__AVX512DQ__) && defined(__AVX512VBMI__)
#include <immintrin.h>
#define STENCIL_USE_AVX512 1
#else
#define STENCIL_USE_AVX512 0
#endif

static inline uint8_t rgb_to_luma_scalar(uint8_t r, uint8_t g, uint8_t b) {
    uint32_t y = (77U * (uint32_t)r + 150U * (uint32_t)g + 29U * (uint32_t)b) >> 8;
    return (uint8_t)y;
}

#if STENCIL_USE_AVX512
static const uint8_t kIdxR01[64] __attribute__((aligned(64))) = {
      0,   3,   6,   9,  12,  15,  18,  21,  24,  27,
     30,  33,  36,  39,  42,  45,  48,  51,  54,  57,
     60,  63,  66,  69,  72,  75,  78,  81,  84,  87,
     90,  93,  96,  99, 102, 105, 108, 111, 114, 117,
    120, 123, 126,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0
};

static const uint8_t kIdxR2[64] __attribute__((aligned(64))) = {
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   1,   4,   7,  10,  13,  16,  19,
     22,  25,  28,  31,  34,  37,  40,  43,  46,  49,
     52,  55,  58,  61
};

static const uint8_t kIdxG01[64] __attribute__((aligned(64))) = {
      1,   4,   7,  10,  13,  16,  19,  22,  25,  28,
     31,  34,  37,  40,  43,  46,  49,  52,  55,  58,
     61,  64,  67,  70,  73,  76,  79,  82,  85,  88,
     91,  94,  97, 100, 103, 106, 109, 112, 115, 118,
    121, 124, 127,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0
};

static const uint8_t kIdxG2[64] __attribute__((aligned(64))) = {
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   2,   5,   8,  11,  14,  17,  20,
     23,  26,  29,  32,  35,  38,  41,  44,  47,  50,
     53,  56,  59,  62
};

static const uint8_t kIdxB01[64] __attribute__((aligned(64))) = {
      2,   5,   8,  11,  14,  17,  20,  23,  26,  29,
     32,  35,  38,  41,  44,  47,  50,  53,  56,  59,
     62,  65,  68,  71,  74,  77,  80,  83,  86,  89,
     92,  95,  98, 101, 104, 107, 110, 113, 116, 119,
    122, 125,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0
};

static const uint8_t kIdxB2[64] __attribute__((aligned(64))) = {
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   3,   6,   9,  12,  15,  18,  21,
     24,  27,  30,  33,  36,  39,  42,  45,  48,  51,
     54,  57,  60,  63
};
#endif

static inline void rgb_to_luma_row(const uint8_t* restrict src, uint8_t* restrict dst, int32_t width) {
    int32_t x = 0;
#if STENCIL_USE_AVX512
    const __m512i idx_r01 = _mm512_load_si512((const __m512i*)kIdxR01);
    const __m512i idx_r2  = _mm512_load_si512((const __m512i*)kIdxR2);
    const __m512i idx_g01 = _mm512_load_si512((const __m512i*)kIdxG01);
    const __m512i idx_g2  = _mm512_load_si512((const __m512i*)kIdxG2);
    const __m512i idx_b01 = _mm512_load_si512((const __m512i*)kIdxB01);
    const __m512i idx_b2  = _mm512_load_si512((const __m512i*)kIdxB2);
    const __mmask64 mask_rg2 = (__mmask64)0xFFFFF80000000000ULL;
    const __mmask64 mask_b2  = (__mmask64)0xFFFFFC0000000000ULL;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i c77  = _mm512_set1_epi16(77);
    const __m512i c150 = _mm512_set1_epi16(150);
    const __m512i c29  = _mm512_set1_epi16(29);

    for (; x <= width - 64; x += 64) {
        const uint8_t* p = src + (size_t)x * 3U;
        __m512i v0 = _mm512_loadu_si512((const __m512i*)(p));
        __m512i v1 = _mm512_loadu_si512((const __m512i*)(p + 64));
        __m512i v2 = _mm512_loadu_si512((const __m512i*)(p + 128));

        __m512i r = _mm512_mask_permutexvar_epi8(
            _mm512_permutex2var_epi8(v0, idx_r01, v1), mask_rg2, idx_r2, v2);
        __m512i g = _mm512_mask_permutexvar_epi8(
            _mm512_permutex2var_epi8(v0, idx_g01, v1), mask_rg2, idx_g2, v2);
        __m512i b = _mm512_mask_permutexvar_epi8(
            _mm512_permutex2var_epi8(v0, idx_b01, v1), mask_b2, idx_b2, v2);

        __m512i r_lo = _mm512_unpacklo_epi8(r, zero);
        __m512i r_hi = _mm512_unpackhi_epi8(r, zero);
        __m512i g_lo = _mm512_unpacklo_epi8(g, zero);
        __m512i g_hi = _mm512_unpackhi_epi8(g, zero);
        __m512i b_lo = _mm512_unpacklo_epi8(b, zero);
        __m512i b_hi = _mm512_unpackhi_epi8(b, zero);

        __m512i sum_lo = _mm512_add_epi16(
            _mm512_add_epi16(_mm512_mullo_epi16(r_lo, c77), _mm512_mullo_epi16(g_lo, c150)),
            _mm512_mullo_epi16(b_lo, c29));
        __m512i sum_hi = _mm512_add_epi16(
            _mm512_add_epi16(_mm512_mullo_epi16(r_hi, c77), _mm512_mullo_epi16(g_hi, c150)),
            _mm512_mullo_epi16(b_hi, c29));

        __m512i y_lo = _mm512_srli_epi16(sum_lo, 8);
        __m512i y_hi = _mm512_srli_epi16(sum_hi, 8);
        __m512i y_u8 = _mm512_packus_epi16(y_lo, y_hi);
        _mm512_storeu_si512((__m512i*)(dst + x), y_u8);
    }
#endif
    for (; x < width; ++x) {
        size_t p = (size_t)x * 3U;
        dst[x] = rgb_to_luma_scalar(src[p], src[p + 1U], src[p + 2U]);
    }
}

__declspec(dllexport) int32_t stencil_fusion_kernel(
    const uint8_t* rgb, int32_t width, int32_t height,
    int32_t thresh,
    int64_t* out_count,
    uint64_t* out_hash
) {
    if (width < 0 || width > 8192 || height < 0 || height > 8192 ||
        thresh < 0 || out_count == NULL || out_hash == NULL) {
        return -1;
    }
    if (width > 0 && height > 0 && rgb == NULL) {
        return -1;
    }
    if (width < 3 || height < 3 || thresh > 2040) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    static const uint64_t kMul = 0x9E3779B97F4A7C15ULL;
    __attribute__((aligned(64))) uint8_t ring[3][8192 + 64];

    const size_t row_stride_rgb = (size_t)width * 3U;
    uint8_t* row_u = ring[0];
    uint8_t* row_c = ring[1];
    uint8_t* row_d = ring[2];

    rgb_to_luma_row(rgb, row_u, width);
    rgb_to_luma_row(rgb + row_stride_rgb, row_c, width);

    int64_t count = 0;
    uint64_t acc_hash = 0;

#if STENCIL_USE_AVX512
    const __m512i v_thresh = _mm512_set1_epi16((short)thresh);
    const __m512i v_0to7k = _mm512_set_epi64(
        (long long)(7ULL * kMul), (long long)(6ULL * kMul),
        (long long)(5ULL * kMul), (long long)(4ULL * kMul),
        (long long)(3ULL * kMul), (long long)(2ULL * kMul),
        (long long)(1ULL * kMul), 0LL);
    const __m512i v_8k = _mm512_set1_epi64((long long)(8ULL * kMul));
    __m512i v_hash0 = _mm512_setzero_si512();
    __m512i v_hash1 = _mm512_setzero_si512();
#endif

    for (int32_t y = 1; y < height - 1; ++y) {
        rgb_to_luma_row(rgb + (size_t)(y + 1) * row_stride_rgb, row_d, width);

        const uint8_t* restrict u = row_u;
        const uint8_t* restrict c = row_c;
        const uint8_t* restrict d = row_d;

        const uint64_t row_pixel_base = (uint64_t)y * (uint64_t)width;
        int32_t x = 1;

#if STENCIL_USE_AVX512
        __m512i v_tag = _mm512_add_epi64(
            _mm512_set1_epi64((long long)((row_pixel_base + 2ULL) * kMul)),
            v_0to7k);

        for (; x <= width - 33; x += 32) {
            __m512i ul = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(u + x - 1)));
            __m512i uc = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(u + x)));
            __m512i ur = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(u + x + 1)));
            __m512i cl = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(c + x - 1)));
            __m512i cr = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(c + x + 1)));
            __m512i dl = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(d + x - 1)));
            __m512i dc = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(d + x)));
            __m512i dr = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(d + x + 1)));

            __m512i gx = _mm512_add_epi16(
                _mm512_add_epi16(_mm512_sub_epi16(ur, ul), _mm512_sub_epi16(dr, dl)),
                _mm512_slli_epi16(_mm512_sub_epi16(cr, cl), 1));
            __m512i gy = _mm512_add_epi16(
                _mm512_sub_epi16(_mm512_add_epi16(dr, dl), _mm512_add_epi16(ur, ul)),
                _mm512_slli_epi16(_mm512_sub_epi16(dc, uc), 1));

            __m512i mag = _mm512_add_epi16(_mm512_abs_epi16(gx), _mm512_abs_epi16(gy));
            __mmask32 mask = _mm512_cmpge_epi16_mask(mag, v_thresh);

            count += (int64_t)__builtin_popcount((uint32_t)mask);

            __m512i m0 = _mm512_cvtepu16_epi64(_mm512_castsi512_si128(mag));
            v_hash0 = _mm512_mask_add_epi64(
                v_hash0, (__mmask8)mask, v_hash0, _mm512_xor_epi64(v_tag, m0));
            v_tag = _mm512_add_epi64(v_tag, v_8k);

            __m512i m1 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 1));
            v_hash1 = _mm512_mask_add_epi64(
                v_hash1, (__mmask8)(mask >> 8), v_hash1, _mm512_xor_epi64(v_tag, m1));
            v_tag = _mm512_add_epi64(v_tag, v_8k);

            __m512i m2 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 2));
            v_hash0 = _mm512_mask_add_epi64(
                v_hash0, (__mmask8)(mask >> 16), v_hash0, _mm512_xor_epi64(v_tag, m2));
            v_tag = _mm512_add_epi64(v_tag, v_8k);

            __m512i m3 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 3));
            v_hash1 = _mm512_mask_add_epi64(
                v_hash1, (__mmask8)(mask >> 24), v_hash1, _mm512_xor_epi64(v_tag, m3));
            v_tag = _mm512_add_epi64(v_tag, v_8k);
        }
#endif

        uint64_t tag = (row_pixel_base + (uint64_t)x + 1ULL) * kMul;
        for (; x < width - 1; ++x) {
            int32_t ul = (int32_t)u[x - 1];
            int32_t uc = (int32_t)u[x];
            int32_t ur = (int32_t)u[x + 1];
            int32_t cl = (int32_t)c[x - 1];
            int32_t cr = (int32_t)c[x + 1];
            int32_t dl = (int32_t)d[x - 1];
            int32_t dc = (int32_t)d[x];
            int32_t dr = (int32_t)d[x + 1];

            int32_t gx = (ur - ul) + 2 * (cr - cl) + (dr - dl);
            int32_t gy = (dl + dr) - (ul + ur) + 2 * (dc - uc);
            int32_t mag = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);

            uint64_t pass = (uint64_t)(mag >= thresh);
            count += (int64_t)pass;
            acc_hash += (0ULL - pass) & (tag ^ (uint64_t)mag);
            tag += kMul;
        }

        uint8_t* tmp = row_u;
        row_u = row_c;
        row_c = row_d;
        row_d = tmp;
    }

#if STENCIL_USE_AVX512
    {
        __m512i v_sum = _mm512_add_epi64(v_hash0, v_hash1);
        uint64_t lanes[8];
        _mm512_storeu_si512((__m512i*)lanes, v_sum);
        acc_hash += lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                    lanes[4] + lanes[5] + lanes[6] + lanes[7];
    }
#endif

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}