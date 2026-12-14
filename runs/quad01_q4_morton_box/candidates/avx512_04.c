#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#define LANE_SUM_1(m) ( \
    (((m) & 0x01) ? 1 : 0) + (((m) & 0x02) ? 2 : 0) + \
    (((m) & 0x04) ? 3 : 0) + (((m) & 0x08) ? 4 : 0) + \
    (((m) & 0x10) ? 5 : 0) + (((m) & 0x20) ? 6 : 0) + \
    (((m) & 0x40) ? 7 : 0) + (((m) & 0x80) ? 8 : 0))
#define LANE_SUM_4(base) \
    LANE_SUM_1((base) + 0), LANE_SUM_1((base) + 1), \
    LANE_SUM_1((base) + 2), LANE_SUM_1((base) + 3)
#define LANE_SUM_16(base) \
    LANE_SUM_4((base) + 0), LANE_SUM_4((base) + 4), \
    LANE_SUM_4((base) + 8), LANE_SUM_4((base) + 12)
#define LANE_SUM_64(base) \
    LANE_SUM_16((base) + 0), LANE_SUM_16((base) + 16), \
    LANE_SUM_16((base) + 32), LANE_SUM_16((base) + 48)

static const uint8_t LUT_LANE_SUM[256] = {
    LANE_SUM_64(0), LANE_SUM_64(64), LANE_SUM_64(128), LANE_SUM_64(192)
};

__declspec(dllexport) int32_t morton_box_kernel(
    const uint64_t* codes, int32_t n,
    uint32_t x_min, uint32_t x_max,
    uint32_t y_min, uint32_t y_max,
    int64_t* out_count,
    uint64_t* out_hash
) {
    /* Contract & runtime deopt guard */
    if (n < 0 || out_count == NULL || out_hash == NULL || (n > 0 && codes == NULL)) {
        return -1;
    }

    /* Empty input or empty (inverted) 2D box */
    if (n == 0 || x_min > x_max || y_min > y_max) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    const uint64_t MASK_X = 0x5555555555555555ULL;
    const uint64_t MASK_Y = 0xAAAAAAAAAAAAAAAAULL;

    /*
     * Order-preserving Morton interleaving of box bounds:
     *   a <= b  <=>  _pdep_u64(a, MASK_X) <= _pdep_u64(b, MASK_X)
     *   a <= b  <=>  _pdep_u64(a, MASK_Y) <= _pdep_u64(b, MASK_Y)
     * Because x_min <= x_max and y_min <= y_max, unsigned wrap-around range
     * checks (cx - mx_min) <= mx_span and (cy - my_min) <= my_span are exact.
     */
    const uint64_t mx_min  = _pdep_u64((uint64_t)x_min, MASK_X);
    const uint64_t mx_max  = _pdep_u64((uint64_t)x_max, MASK_X);
    const uint64_t my_min  = _pdep_u64((uint64_t)y_min, MASK_Y);
    const uint64_t my_max  = _pdep_u64((uint64_t)y_max, MASK_Y);
    const uint64_t mx_span = mx_max - mx_min;
    const uint64_t my_span = my_max - my_min;

    const __m512i v_mask_x  = _mm512_set1_epi64((long long)MASK_X);
    const __m512i v_mask_y  = _mm512_set1_epi64((long long)MASK_Y);
    const __m512i v_mx_min  = _mm512_set1_epi64((long long)mx_min);
    const __m512i v_mx_span = _mm512_set1_epi64((long long)mx_span);
    const __m512i v_my_min  = _mm512_set1_epi64((long long)my_min);
    const __m512i v_my_span = _mm512_set1_epi64((long long)my_span);

    __m512i v_sum_pop0 = _mm512_setzero_si512();
    __m512i v_sum_pop1 = _mm512_setzero_si512();

    int64_t count = 0;
    uint64_t sum_idx = 0;
    uint64_t sum_pop = 0;

    int32_t i = 0;
    const int32_t limit16 = n & ~15;

    /* 2x unrolled AVX-512 loop: 16x 64-bit Morton codes (128 B) per iteration */
    for (; i < limit16; i += 16) {
        const __m512i c0 = _mm512_loadu_si512((const void*)(codes + i));
        const __m512i c1 = _mm512_loadu_si512((const void*)(codes + i + 8));

        /* Chunk 0: interleaved 2D box check */
        const __m512i cx0 = _mm512_and_si512(c0, v_mask_x);
        const __m512i cy0 = _mm512_and_si512(c0, v_mask_y);
        const __m512i dx0 = _mm512_sub_epi64(cx0, v_mx_min);
        const __m512i dy0 = _mm512_sub_epi64(cy0, v_my_min);
        const __mmask8 mx0 = _mm512_cmple_epu64_mask(dx0, v_mx_span);
        const __mmask8 m0  = _mm512_mask_cmple_epu64_mask(mx0, dy0, v_my_span);

        /* Chunk 0: popcount(x ^ y) == popcount((code ^ (code >> 1)) & MASK_X) */
        const __m512i shr0  = _mm512_srli_epi64(c0, 1);
        const __m512i diff0 = _mm512_ternarylogic_epi64(c0, shr0, v_mask_x, 0x28);
        const __m512i pop0  = _mm512_popcnt_epi64(diff0);
        v_sum_pop0 = _mm512_mask_add_epi64(v_sum_pop0, m0, v_sum_pop0, pop0);

        /* Chunk 1: interleaved 2D box check */
        const __m512i cx1 = _mm512_and_si512(c1, v_mask_x);
        const __m512i cy1 = _mm512_and_si512(c1, v_mask_y);
        const __m512i dx1 = _mm512_sub_epi64(cx1, v_mx_min);
        const __m512i dy1 = _mm512_sub_epi64(cy1, v_my_min);
        const __mmask8 mx1 = _mm512_cmple_epu64_mask(dx1, v_mx_span);
        const __mmask8 m1  = _mm512_mask_cmple_epu64_mask(mx1, dy1, v_my_span);

        /* Chunk 1: popcount(x ^ y) */
        const __m512i shr1  = _mm512_srli_epi64(c1, 1);
        const __m512i diff1 = _mm512_ternarylogic_epi64(c1, shr1, v_mask_x, 0x28);
        const __m512i pop1  = _mm512_popcnt_epi64(diff1);
        v_sum_pop1 = _mm512_mask_add_epi64(v_sum_pop1, m1, v_sum_pop1, pop1);

        /* Scalar count and 1-based index sum on idle scalar ALU ports */
        const uint32_t cnt0 = (uint32_t)__builtin_popcount((unsigned int)m0);
        const uint32_t cnt1 = (uint32_t)__builtin_popcount((unsigned int)m1);
        const uint32_t cnt  = cnt0 + cnt1;
        count += (int64_t)cnt;
        sum_idx += (uint64_t)cnt * (uint64_t)i
                 + ((uint64_t)cnt1 << 3)
                 + (uint64_t)LUT_LANE_SUM[m0]
                 + (uint64_t)LUT_LANE_SUM[m1];
    }

    /* Single AVX-512 vector cleanup if 8..15 elements remain */
    if (i + 8 <= n) {
        const __m512i c0 = _mm512_loadu_si512((const void*)(codes + i));
        const __m512i cx0 = _mm512_and_si512(c0, v_mask_x);
        const __m512i cy0 = _mm512_and_si512(c0, v_mask_y);
        const __m512i dx0 = _mm512_sub_epi64(cx0, v_mx_min);
        const __m512i dy0 = _mm512_sub_epi64(cy0, v_my_min);
        const __mmask8 mx0 = _mm512_cmple_epu64_mask(dx0, v_mx_span);
        const __mmask8 m0  = _mm512_mask_cmple_epu64_mask(mx0, dy0, v_my_span);

        const __m512i shr0  = _mm512_srli_epi64(c0, 1);
        const __m512i diff0 = _mm512_ternarylogic_epi64(c0, shr0, v_mask_x, 0x28);
        const __m512i pop0  = _mm512_popcnt_epi64(diff0);
        v_sum_pop0 = _mm512_mask_add_epi64(v_sum_pop0, m0, v_sum_pop0, pop0);

        const uint32_t cnt0 = (uint32_t)__builtin_popcount((unsigned int)m0);
        count += (int64_t)cnt0;
        sum_idx += (uint64_t)cnt0 * (uint64_t)i + (uint64_t)LUT_LANE_SUM[m0];
        i += 8;
    }

    /* Fold vector popcount accumulators once */
    v_sum_pop0 = _mm512_add_epi64(v_sum_pop0, v_sum_pop1);
    sum_pop = (uint64_t)_mm512_reduce_add_epi64(v_sum_pop0);

    /* Scalar tail (0..7 elements) with zero out-of-bounds reads */
    for (; i < n; ++i) {
        const uint64_t code = codes[i];
        const uint64_t cx = code & MASK_X;
        const uint64_t cy = code & MASK_Y;
        if ((uint64_t)(cx - mx_min) <= mx_span && (uint64_t)(cy - my_min) <= my_span) {
            count += 1;
            sum_idx += (uint64_t)i + 1ULL;
            sum_pop += (uint64_t)__builtin_popcountll((code ^ (code >> 1)) & MASK_X);
        }
    }

    *out_count = count;
    *out_hash = sum_idx * 0x9E3779B97F4A7C15ULL + sum_pop;
    return 0;
}