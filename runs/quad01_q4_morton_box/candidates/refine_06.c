#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#define POPCNT_8(m) ( \
    (((m) >> 0) & 1U) + (((m) >> 1) & 1U) + \
    (((m) >> 2) & 1U) + (((m) >> 3) & 1U) + \
    (((m) >> 4) & 1U) + (((m) >> 5) & 1U) + \
    (((m) >> 6) & 1U) + (((m) >> 7) & 1U))

#define LANE_SUM_OFF(m, off) ( \
    (((m) & 0x01U) ? ((off) + 1U) : 0U) + (((m) & 0x02U) ? ((off) + 2U) : 0U) + \
    (((m) & 0x04U) ? ((off) + 3U) : 0U) + (((m) & 0x08U) ? ((off) + 4U) : 0U) + \
    (((m) & 0x10U) ? ((off) + 5U) : 0U) + (((m) & 0x20U) ? ((off) + 6U) : 0U) + \
    (((m) & 0x40U) ? ((off) + 7U) : 0U) + (((m) & 0x80U) ? ((off) + 8U) : 0U))

#define PACKED_1(m, off)   ((uint16_t)((POPCNT_8(m) << 10) | LANE_SUM_OFF((m), (off))))
#define PACKED_4(b, off)   PACKED_1((b) + 0U, (off)), PACKED_1((b) + 1U, (off)), \
                           PACKED_1((b) + 2U, (off)), PACKED_1((b) + 3U, (off))
#define PACKED_16(b, off)  PACKED_4((b) + 0U, (off)), PACKED_4((b) + 4U, (off)), \
                           PACKED_4((b) + 8U, (off)), PACKED_4((b) + 12U, (off))
#define PACKED_64(b, off)  PACKED_16((b) + 0U, (off)), PACKED_16((b) + 16U, (off)), \
                           PACKED_16((b) + 32U, (off)), PACKED_16((b) + 48U, (off))
#define PACKED_256(off)    { PACKED_64(0U, (off)), PACKED_64(64U, (off)), \
                             PACKED_64(128U, (off)), PACKED_64(192U, (off)) }

/*
 * 4 x 256 x uint16_t (2 KB, 32 cache lines):
 *   bits [0..9]  : 1-based lane index sum within 32-element block (max 528 <= 1023)
 *   bits [10..15]: popcount(mask) (max 32 <= 63 when summing all 4 chunks)
 */
static const uint16_t LUT_PACKED[4][256] = {
    PACKED_256(0U),
    PACKED_256(8U),
    PACKED_256(16U),
    PACKED_256(24U)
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

    /* Empty input or inverted 2D box */
    if (n == 0 || x_min > x_max || y_min > y_max) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

    const uint64_t MASK_X = 0x5555555555555555ULL;
    const uint64_t MASK_Y = 0xAAAAAAAAAAAAAAAAULL;

    /* Order-preserving interleaved 64-bit Morton bounds */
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
    uint64_t prefix_count = 0;
    uint64_t sum_local = 0;

    int32_t i = 0;
    const int32_t limit32 = n & ~31;

    /*
     * 4x unrolled AVX-512 loop: 32 x 64-bit Morton codes (256 B = 4 cache lines) per iter.
     * Paired chunks (0,1) and (2,3) pack (x^y) into disjoint even/odd bit positions
     * so a single vpopcntq + vpaddq computes popcount(x^y) for 16 elements at once.
     */
    for (; i < limit32; i += 32) {
        const __m512i c0 = _mm512_loadu_si512((const void*)(codes + i));
        const __m512i c1 = _mm512_loadu_si512((const void*)(codes + i + 8));
        const __m512i c2 = _mm512_loadu_si512((const void*)(codes + i + 16));
        const __m512i c3 = _mm512_loadu_si512((const void*)(codes + i + 24));

        /* Pair 0: chunks 0 & 1 */
        const __m512i cx0 = _mm512_and_si512(c0, v_mask_x);
        const __m512i cy0 = _mm512_and_si512(c0, v_mask_y);
        const __m512i dx0 = _mm512_sub_epi64(cx0, v_mx_min);
        const __m512i dy0 = _mm512_sub_epi64(cy0, v_my_min);
        const __mmask8 mx0 = _mm512_cmple_epu64_mask(dx0, v_mx_span);
        const __mmask8 m0  = _mm512_mask_cmple_epu64_mask(mx0, dy0, v_my_span);

        const __m512i cx1 = _mm512_and_si512(c1, v_mask_x);
        const __m512i cy1 = _mm512_and_si512(c1, v_mask_y);
        const __m512i dx1 = _mm512_sub_epi64(cx1, v_mx_min);
        const __m512i dy1 = _mm512_sub_epi64(cy1, v_my_min);
        const __mmask8 mx1 = _mm512_cmple_epu64_mask(dx1, v_mx_span);
        const __mmask8 m1  = _mm512_mask_cmple_epu64_mask(mx1, dy1, v_my_span);

        /* Pack chunk 0 (even bits) and chunk 1 (odd bits) into one 64-bit word per lane */
        const __m512i shr0   = _mm512_srli_epi64(c0, 1);
        const __m512i diff0  = _mm512_maskz_ternarylogic_epi64(m0, c0, shr0, v_mask_x, 0x28);
        const __m512i cx1_s1 = _mm512_add_epi64(cx1, cx1);
        const __m512i both01 = _mm512_mask_ternarylogic_epi64(diff0, m1, cy1, cx1_s1, 0xF6);
        v_sum_pop0 = _mm512_add_epi64(v_sum_pop0, _mm512_popcnt_epi64(both01));

        /* Pair 1: chunks 2 & 3 */
        const __m512i cx2 = _mm512_and_si512(c2, v_mask_x);
        const __m512i cy2 = _mm512_and_si512(c2, v_mask_y);
        const __m512i dx2 = _mm512_sub_epi64(cx2, v_mx_min);
        const __m512i dy2 = _mm512_sub_epi64(cy2, v_my_min);
        const __mmask8 mx2 = _mm512_cmple_epu64_mask(dx2, v_mx_span);
        const __mmask8 m2  = _mm512_mask_cmple_epu64_mask(mx2, dy2, v_my_span);

        const __m512i cx3 = _mm512_and_si512(c3, v_mask_x);
        const __m512i cy3 = _mm512_and_si512(c3, v_mask_y);
        const __m512i dx3 = _mm512_sub_epi64(cx3, v_mx_min);
        const __m512i dy3 = _mm512_sub_epi64(cy3, v_my_min);
        const __mmask8 mx3 = _mm512_cmple_epu64_mask(dx3, v_mx_span);
        const __mmask8 m3  = _mm512_mask_cmple_epu64_mask(mx3, dy3, v_my_span);

        /* Pack chunk 2 (even bits) and chunk 3 (odd bits) into one 64-bit word per lane */
        const __m512i shr2   = _mm512_srli_epi64(c2, 1);
        const __m512i diff2  = _mm512_maskz_ternarylogic_epi64(m2, c2, shr2, v_mask_x, 0x28);
        const __m512i cx3_s1 = _mm512_add_epi64(cx3, cx3);
        const __m512i both23 = _mm512_mask_ternarylogic_epi64(diff2, m3, cy3, cx3_s1, 0xF6);
        v_sum_pop1 = _mm512_add_epi64(v_sum_pop1, _mm512_popcnt_epi64(both23));

        /* Multiplication-free & popcnt-free count + index accumulation via Abel summation */
        const uint32_t packed = (uint32_t)LUT_PACKED[0][m0]
                              + (uint32_t)LUT_PACKED[1][m1]
                              + (uint32_t)LUT_PACKED[2][m2]
                              + (uint32_t)LUT_PACKED[3][m3];
        prefix_count += (uint64_t)count;
        count        += (int64_t)(packed >> 10);
        sum_local    += (uint64_t)(packed & 0x3FFU);
    }

    /* Recover exact 1-based index sum from prefix_count: sum(b * cnt_b) = (B - 1) * count - prefix_count */
    uint64_t sum_idx = 0;
    if (limit32 > 0) {
        const uint64_t blocks = (uint64_t)(limit32 >> 5);
        const uint64_t sum_block_b = (blocks - 1ULL) * (uint64_t)count - prefix_count;
        sum_idx = (sum_block_b << 5) + sum_local;
    }

    /* 16-element AVX-512 cleanup if 16..31 elements remain */
    if (i + 16 <= n) {
        const __m512i c0 = _mm512_loadu_si512((const void*)(codes + i));
        const __m512i c1 = _mm512_loadu_si512((const void*)(codes + i + 8));

        const __m512i cx0 = _mm512_and_si512(c0, v_mask_x);
        const __m512i cy0 = _mm512_and_si512(c0, v_mask_y);
        const __m512i dx0 = _mm512_sub_epi64(cx0, v_mx_min);
        const __m512i dy0 = _mm512_sub_epi64(cy0, v_my_min);
        const __mmask8 mx0 = _mm512_cmple_epu64_mask(dx0, v_mx_span);
        const __mmask8 m0  = _mm512_mask_cmple_epu64_mask(mx0, dy0, v_my_span);

        const __m512i cx1 = _mm512_and_si512(c1, v_mask_x);
        const __m512i cy1 = _mm512_and_si512(c1, v_mask_y);
        const __m512i dx1 = _mm512_sub_epi64(cx1, v_mx_min);
        const __m512i dy1 = _mm512_sub_epi64(cy1, v_my_min);
        const __mmask8 mx1 = _mm512_cmple_epu64_mask(dx1, v_mx_span);
        const __mmask8 m1  = _mm512_mask_cmple_epu64_mask(mx1, dy1, v_my_span);

        const __m512i shr0   = _mm512_srli_epi64(c0, 1);
        const __m512i diff0  = _mm512_maskz_ternarylogic_epi64(m0, c0, shr0, v_mask_x, 0x28);
        const __m512i cx1_s1 = _mm512_add_epi64(cx1, cx1);
        const __m512i both01 = _mm512_mask_ternarylogic_epi64(diff0, m1, cy1, cx1_s1, 0xF6);
        v_sum_pop0 = _mm512_add_epi64(v_sum_pop0, _mm512_popcnt_epi64(both01));

        const uint32_t packed = (uint32_t)LUT_PACKED[0][m0] + (uint32_t)LUT_PACKED[1][m1];
        const uint32_t cnt = packed >> 10;
        count   += (int64_t)cnt;
        sum_idx += (uint64_t)cnt * (uint64_t)i + (uint64_t)(packed & 0x3FFU);
        i += 16;
    }

    /* 8-element AVX-512 cleanup if 8..15 elements remain */
    if (i + 8 <= n) {
        const __m512i c0 = _mm512_loadu_si512((const void*)(codes + i));
        const __m512i cx0 = _mm512_and_si512(c0, v_mask_x);
        const __m512i cy0 = _mm512_and_si512(c0, v_mask_y);
        const __m512i dx0 = _mm512_sub_epi64(cx0, v_mx_min);
        const __m512i dy0 = _mm512_sub_epi64(cy0, v_my_min);
        const __mmask8 mx0 = _mm512_cmple_epu64_mask(dx0, v_mx_span);
        const __mmask8 m0  = _mm512_mask_cmple_epu64_mask(mx0, dy0, v_my_span);

        const __m512i shr0  = _mm512_srli_epi64(c0, 1);
        const __m512i diff0 = _mm512_maskz_ternarylogic_epi64(m0, c0, shr0, v_mask_x, 0x28);
        v_sum_pop1 = _mm512_add_epi64(v_sum_pop1, _mm512_popcnt_epi64(diff0));

        const uint32_t packed = (uint32_t)LUT_PACKED[0][m0];
        const uint32_t cnt = packed >> 10;
        count   += (int64_t)cnt;
        sum_idx += (uint64_t)cnt * (uint64_t)i + (uint64_t)(packed & 0x3FFU);
        i += 8;
    }

    /* Reduce vector popcount accumulators once */
    uint64_t sum_pop = (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi64(v_sum_pop0, v_sum_pop1));

    /* Scalar tail (0..7 elements) with zero out-of-bounds reads and no dead YMM codegen */
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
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