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

    if (x_min > x_max || y_min > y_max) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    int64_t count = 0;
    uint64_t acc_hash = 0;

    for (int32_t i = 0; i < n; ++i) {
        uint64_t code = codes[i];
        uint32_t x = 0;
        uint32_t y = 0;

        for (int b = 0; b < 32; ++b) {
            x |= (uint32_t)((code >> (2 * b)) & 1ULL) << b;
            y |= (uint32_t)((code >> (2 * b + 1)) & 1ULL) << b;
        }

        if (x >= x_min && x <= x_max && y >= y_min && y <= y_max) {
            count += 1;
            uint64_t w = (uint64_t)__builtin_popcount(x ^ y);
            acc_hash += (((uint64_t)i + 1ULL) * 0x9E3779B97F4A7C15ULL) + w;
        }
    }

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}