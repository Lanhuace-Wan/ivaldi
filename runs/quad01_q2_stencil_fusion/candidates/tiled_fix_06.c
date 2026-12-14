#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(__AVX512BW__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

#if defined(_WIN32)
#  define EXPORT __declspec(dllexport)
#else
#  define EXPORT __attribute__((visibility("default")))
#endif

static inline void rgb_to_luma_row(const uint8_t* restrict src, uint8_t* restrict dst, int32_t width) {
    int32_t x = 0;

#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    if (width >= 32) {
        static const uint8_t idx_r_arr[64] __attribute__((aligned(64))) = {
             0,  3,  6,  9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45,
            48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93,
             0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
             0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0
        };
        static const uint8_t idx_g_arr[64] __attribute__((aligned(64))) = {
             1,  4,  7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46,
            49, 52, 55, 58, 61, 64, 67, 70, 73, 76, 79, 82, 85, 88, 91, 94,
             0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
             0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0
        };
        static const uint8_t idx_b_arr[64] __attribute__((aligned(64))) = {
             2,  5,  8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47,
            50, 53, 56, 59, 62, 65, 68, 71, 74, 77, 80, 83, 86, 89, 92, 95,
             0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
             0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0
        };
        const __m512i idx_r = _mm512_load_si512((const void*)idx_r_arr);
        const __m512i idx_g = _mm512_load_si512((const void*)idx_g_arr);
        const __m512i idx_b = _mm512_load_si512((const void*)idx_b_arr);
        const __m512i c77  = _mm512_set1_epi16(77);
        const __m512i c150 = _mm512_set1_epi16(150);
        const __m512i c29  = _mm512_set1_epi16(29);

        for (; x + 32 <= width; x += 32) {
            const uint8_t* p = src + (size_t)x * 3;
            __m512i v0 = _mm512_loadu_si512((const void*)p);
            __m256i v1_256 = _mm256_loadu_si256((const __m256i*)(p + 64));
            __m512i v1 = _mm512_castsi256_si512(v1_256);

            __m256i r8 = _mm512_castsi512_si256(_mm512_permutex2var_epi8(v0, idx_r, v1));
            __m256i g8 = _mm512_castsi512_si256(_mm512_permutex2var_epi8(v0, idx_g, v1));
            __m256i b8 = _mm512_castsi512_si256(_mm512_permutex2var_epi8(v0, idx_b, v1));

            __m512i r16 = _mm512_cvtepu8_epi16(r8);
            __m512i g16 = _mm512_cvtepu8_epi16(g8);
            __m512i b16 = _mm512_cvtepu8_epi16(b8);

            __m512i sum = _mm512_add_epi16(
                _mm512_add_epi16(_mm512_mullo_epi16(r16, c77), _mm512_mullo_epi16(g16, c150)),
                _mm512_mullo_epi16(b16, c29)
            );
            __m256i y8 = _mm512_cvtepi16_epi8(_mm512_srli_epi16(sum, 8));
            _mm256_storeu_si256((__m256i*)(dst + x), y8);
        }
    }
#endif

    for (; x < width; ++x) {
        size_t off = (size_t)x * 3;
        uint32_t r = src[off];
        uint32_t g = src[off + 1];
        uint32_t b = src[off + 2];
        dst[x] = (uint8_t)((77U * r + 150U * g + 29U * b) >> 8);
    }
}

EXPORT int32_t stencil_fusion_kernel(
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

    uint8_t ring[3][8192 + 64] __attribute__((aligned(64)));
    const size_t row_stride = (size_t)width * 3;

    rgb_to_luma_row(rgb, ring[0], width);
    rgb_to_luma_row(rgb + row_stride, ring[1], width);

    int64_t count = 0;
    uint64_t hash = 0;

#if defined(__AVX512BW__)
    const __m512i vthresh = _mm512_set1_epi16((int16_t)thresh);
#endif

    for (int32_t y = 1; y < height - 1; ++y) {
        const uint8_t* r0 = ring[(y - 1) % 3];
        const uint8_t* r1 = ring[y % 3];
        uint8_t* r2 = ring[(y + 1) % 3];

        rgb_to_luma_row(rgb + (size_t)(y + 1) * row_stride, r2, width);

        const uint64_t row_base = (uint64_t)(uint32_t)y * (uint64_t)(uint32_t)width + 1ULL;
        int32_t x = 1;

#if defined(__AVX512BW__)
        for (; x + 32 <= width - 1; x += 32) {
            __m512i t0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r0 + x - 1)));
            __m512i t1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r0 + x)));
            __m512i t2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r0 + x + 1)));

            __m512i m0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r1 + x - 1)));
            __m512i m2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r1 + x + 1)));

            __m512i b0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r2 + x - 1)));
            __m512i b1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r2 + x)));
            __m512i b2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(r2 + x + 1)));

            __m512i gx = _mm512_add_epi16(
                _mm512_add_epi16(_mm512_sub_epi16(t2, t0), _mm512_sub_epi16(b2, b0)),
                _mm512_slli_epi16(_mm512_sub_epi16(m2, m0), 1)
            );
            __m512i gy = _mm512_add_epi16(
                _mm512_add_epi16(_mm512_sub_epi16(b0, t0), _mm512_sub_epi16(b2, t2)),
                _mm512_slli_epi16(_mm512_sub_epi16(b1, t1), 1)
            );

            __m512i mag = _mm512_add_epi16(_mm512_abs_epi16(gx), _mm512_abs_epi16(gy));
            __mmask32 mask = _mm512_cmpge_epi16_mask(mag, vthresh);

            if (mask) {
                int16_t mag_buf[32] __attribute__((aligned(64)));
                _mm512_store_si512((__m512i*)mag_buf, mag);
                uint32_t m = (uint32_t)mask;
                count += (int64_t)__builtin_popcount(m);
                while (m) {
                    uint32_t bit = (uint32_t)__builtin_ctz(m);
                    uint64_t idx = row_base + (uint64_t)(uint32_t)(x + (int32_t)bit);
                    hash += (idx * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)(uint16_t)mag_buf[bit];
                    m &= m - 1U;
                }
            }
        }
#endif

        for (; x < width - 1; ++x) {
            int32_t gx = -(int32_t)r0[x - 1] + (int32_t)r0[x + 1]
                         - 2 * (int32_t)r1[x - 1] + 2 * (int32_t)r1[x + 1]
                         - (int32_t)r2[x - 1] + (int32_t)r2[x + 1];
            int32_t gy = -(int32_t)r0[x - 1] - 2 * (int32_t)r0[x] - (int32_t)r0[x + 1]
                         + (int32_t)r2[x - 1] + 2 * (int32_t)r2[x] + (int32_t)r2[x + 1];
            int32_t mag = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
            if (mag >= thresh) {
                ++count;
                uint64_t idx = row_base + (uint64_t)(uint32_t)x;
                hash += (idx * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)(uint32_t)mag;
            }
        }
    }

    *out_count = count;
    *out_hash = hash;
    return 0;
}