#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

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

    if (width < 3 || height < 3) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    const size_t w = (size_t)width;
    const size_t h = (size_t)height;
    const size_t total = w * h;

    uint8_t* gray = (uint8_t*)malloc(total * sizeof(uint8_t));
    if (gray == NULL) {
        return -1;
    }

    /* Pass 1: Interleaved RGB8 -> uint8 luma */
    for (size_t i = 0; i < total; ++i) {
        const size_t p = i * 3;
        const uint32_t r = (uint32_t)rgb[p];
        const uint32_t g = (uint32_t)rgb[p + 1];
        const uint32_t b = (uint32_t)rgb[p + 2];
        gray[i] = (uint8_t)((77U * r + 150U * g + 29U * b) >> 8);
    }

    /* Pass 2 & 3: 3x3 Sobel gradient magnitude + thresholded count and hash */
    int64_t count = 0;
    uint64_t acc_hash = 0;

    for (size_t y = 1; y < h - 1; ++y) {
        const size_t row_u = (y - 1) * w;
        const size_t row_c = y * w;
        const size_t row_d = (y + 1) * w;

        for (size_t x = 1; x < w - 1; ++x) {
            const int32_t ul = (int32_t)gray[row_u + x - 1];
            const int32_t uc = (int32_t)gray[row_u + x];
            const int32_t ur = (int32_t)gray[row_u + x + 1];
            const int32_t cl = (int32_t)gray[row_c + x - 1];
            const int32_t cr = (int32_t)gray[row_c + x + 1];
            const int32_t dl = (int32_t)gray[row_d + x - 1];
            const int32_t dc = (int32_t)gray[row_d + x];
            const int32_t dr = (int32_t)gray[row_d + x + 1];

            const int32_t gx = -ul + ur - 2 * cl + 2 * cr - dl + dr;
            const int32_t gy = -ul - 2 * uc - ur + dl + 2 * dc + dr;
            const int32_t abs_gx = gx >= 0 ? gx : -gx;
            const int32_t abs_gy = gy >= 0 ? gy : -gy;
            const int32_t mag = abs_gx + abs_gy;

            if (mag >= thresh) {
                count += 1;
                const uint64_t pixel_tag =
                    (uint64_t)(row_c + x + 1) * 0x9E3779B97F4A7C15ULL;
                acc_hash += (pixel_tag ^ (uint64_t)mag);
            }
        }
    }

    free(gray);

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}