#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>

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
    const uint64_t MIX_CONST = 0x9E3779B97F4A7C15ULL;

    const uint64_t x_span_p1 = (uint64_t)(x_max - x_min) + 1ULL;
    const uint64_t y_span_p1 = (uint64_t)(y_max - y_min) + 1ULL;

    uint64_t count_u = 0;
    uint64_t sum_idx = 0;
    uint64_t sum_pop = 0;

    const size_t un  = (size_t)n;
    const size_t un4 = un & ~(size_t)3;
    size_t i = 0;

    for (; i < un4; i += 4) {
        const uint64_t base = (uint64_t)i + 1ULL;

        /* Pair 0: elements i, i + 1 */
        const uint64_t c0 = codes[i];
        const uint64_t c1 = codes[i + 1];
        const uint32_t x0 = (uint32_t)_pext_u64(c0, EVEN_MASK);
        const uint32_t y0 = (uint32_t)_pext_u64(c0, ODD_MASK);
        const uint32_t x1 = (uint32_t)_pext_u64(c1, EVEN_MASK);
        const uint32_t y1 = (uint32_t)_pext_u64(c1, ODD_MASK);

        const uint64_t m0 = (-(uint64_t)((uint64_t)(uint32_t)(x0 - x_min) < x_span_p1))
                          & (-(uint64_t)((uint64_t)(uint32_t)(y0 - y_min) < y_span_p1));
        const uint64_t m1 = (-(uint64_t)((uint64_t)(uint32_t)(x1 - x_min) < x_span_p1))
                          & (-(uint64_t)((uint64_t)(uint32_t)(y1 - y_min) < y_span_p1));

        const uint32_t w0 = (x0 ^ y0) & (uint32_t)m0;
        const uint32_t w1 = (x1 ^ y1) & (uint32_t)m1;
        sum_pop += (uint64_t)__builtin_popcountll((uint64_t)w0 | ((uint64_t)w1 << 32));
        count_u -= (m0 + m1);
        sum_idx += (base & m0) + ((base + 1ULL) & m1);

        /* Pair 1: elements i + 2, i + 3 */
        const uint64_t c2 = codes[i + 2];
        const uint64_t c3 = codes[i + 3];
        const uint32_t x2 = (uint32_t)_pext_u64(c2, EVEN_MASK);
        const uint32_t y2 = (uint32_t)_pext_u64(c2, ODD_MASK);
        const uint32_t x3 = (uint32_t)_pext_u64(c3, EVEN_MASK);
        const uint32_t y3 = (uint32_t)_pext_u64(c3, ODD_MASK);

        const uint64_t m2 = (-(uint64_t)((uint64_t)(uint32_t)(x2 - x_min) < x_span_p1))
                          & (-(uint64_t)((uint64_t)(uint32_t)(y2 - y_min) < y_span_p1));
        const uint64_t m3 = (-(uint64_t)((uint64_t)(uint32_t)(x3 - x_min) < x_span_p1))
                          & (-(uint64_t)((uint64_t)(uint32_t)(y3 - y_min) < y_span_p1));

        const uint32_t w2 = (x2 ^ y2) & (uint32_t)m2;
        const uint32_t w3 = (x3 ^ y3) & (uint32_t)m3;
        sum_pop += (uint64_t)__builtin_popcountll((uint64_t)w2 | ((uint64_t)w3 << 32));
        count_u -= (m2 + m3);
        sum_idx += ((base + 2ULL) & m2) + ((base + 3ULL) & m3);
    }

    for (; i < un; ++i) {
        const uint64_t c = codes[i];
        const uint32_t x = (uint32_t)_pext_u64(c, EVEN_MASK);
        const uint32_t y = (uint32_t)_pext_u64(c, ODD_MASK);

        const uint64_t m = (-(uint64_t)((uint64_t)(uint32_t)(x - x_min) < x_span_p1))
                         & (-(uint64_t)((uint64_t)(uint32_t)(y - y_min) < y_span_p1));

        const uint32_t w = (x ^ y) & (uint32_t)m;
        sum_pop += (uint64_t)__builtin_popcount(w);
        count_u -= m;
        sum_idx += ((uint64_t)i + 1ULL) & m;
    }

    *out_count = (int64_t)count_u;
    *out_hash  = sum_idx * MIX_CONST + sum_pop;
    return 0;
}