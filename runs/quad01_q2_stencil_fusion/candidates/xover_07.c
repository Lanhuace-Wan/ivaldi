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

__attribute__((aligned(64)))
static const uint16_t IDX_SHIFT1[32] = {
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
};

__attribute__((aligned(64)))
static const uint16_t IDX_SHIFT2[32] = {
     2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33
};

static inline __attribute__((always_inline)) void rgb64_to_luma16(
    const uint8_t* __restrict p,
    __m512i idx_rb_lo, __m512i idx_g_lo,
    __m512i idx_rb_hi, __m512i idx_g_hi,
    __m512i k77_29, __m512i k150,
    __m512i* __restrict out_y0,
    __m512i* __restrict out_y1
) {
    const __mmask64 even_mask = 0x5555555555555555ULL;
    __m512i v0 = _mm512_loadu_si512((const void*)(p));
    __m512i v1 = _mm512_loadu_si512((const void*)(p + 64));
    __m512i v2 = _mm512_loadu_si512((const void*)(p + 128));

    __m512i rb0 = _mm512_permutex2var_epi8(v0, idx_rb_lo, v1);
    __m512i g0  = _mm512_maskz_permutex2var_epi8(even_mask, v0, idx_g_lo, v1);
    __m512i s0  = _mm512_add_epi16(_mm512_maddubs_epi16(rb0, k77_29),
                                   _mm512_mullo_epi16(g0, k150));
    *out_y0 = _mm512_srli_epi16(s0, 8);

    __m512i rb1 = _mm512_permutex2var_epi8(v1, idx_rb_hi, v2);
    __m512i g1  = _mm512_maskz_permutex2var_epi8(even_mask, v1, idx_g_hi, v2);
    __m512i s1  = _mm512_add_epi16(_mm512_maddubs_epi16(rb1, k77_29),
                                   _mm512_mullo_epi16(g1, k150));
    *out_y1 = _mm512_srli_epi16(s1, 8);
}

static inline __attribute__((always_inline)) __m512i rgb32_to_luma16(
    const uint8_t* __restrict p,
    __m512i idx_rb_32, __m512i idx_g_32,
    __m512i k77_29, __m512i k150
) {
    const __mmask64 even_mask = 0x5555555555555555ULL;
    __m512i v0 = _mm512_loadu_si512((const void*)(p));
    __m512i v1 = _mm512_loadu_si512((const void*)(p + 32));
    __m512i rb = _mm512_permutex2var_epi8(v0, idx_rb_32, v1);
    __m512i g  = _mm512_maskz_permutex2var_epi8(even_mask, v0, idx_g_32, v1);
    __m512i s  = _mm512_add_epi16(_mm512_maddubs_epi16(rb, k77_29),
                                  _mm512_mullo_epi16(g, k150));
    return _mm512_srli_epi16(s, 8);
}

static inline __attribute__((always_inline)) void sobel_horiz_store(
    __m512i y_l, __m512i y_r,
    __m512i idx_s1, __m512i idx_s2,
    int16_t* __restrict diff_dst,
    int16_t* __restrict sum_dst,
    int32_t off
) {
    __m512i c = _mm512_permutex2var_epi16(y_l, idx_s1, y_r);
    __m512i r = _mm512_permutex2var_epi16(y_l, idx_s2, y_r);
    __m512i diff = _mm512_sub_epi16(r, y_l);
    __m512i sum  = _mm512_add_epi16(_mm512_add_epi16(y_l, r), _mm512_add_epi16(c, c));
    _mm512_store_si512((void*)(diff_dst + off), diff);
    _mm512_store_si512((void*)(sum_dst + off), sum);
}

static inline __attribute__((always_inline)) void sobel_fused_block(
    __m512i y_l, __m512i y_r,
    __m512i idx_s1, __m512i idx_s2,
    int16_t* __restrict diff_u,
    const int16_t* __restrict diff_c,
    int16_t* __restrict sum_u,
    int32_t off,
    __mmask32 valid_mask,
    __m512i v_thresh,
    uint64_t base_tag,
    __m512i v_k0_7, __m512i v_k8_15, __m512i v_k16_23, __m512i v_k24_31,
    int64_t* __restrict count,
    __m512i* __restrict v_hash0,
    __m512i* __restrict v_hash1
) {
    __m512i c = _mm512_permutex2var_epi16(y_l, idx_s1, y_r);
    __m512i r = _mm512_permutex2var_epi16(y_l, idx_s2, y_r);
    __m512i dd = _mm512_sub_epi16(r, y_l);
    __m512i sd = _mm512_add_epi16(_mm512_add_epi16(y_l, r), _mm512_add_epi16(c, c));

    __m512i du = _mm512_load_si512((const void*)(diff_u + off));
    __m512i dc = _mm512_load_si512((const void*)(diff_c + off));
    __m512i su = _mm512_load_si512((const void*)(sum_u + off));

    _mm512_store_si512((void*)(diff_u + off), dd);
    _mm512_store_si512((void*)(sum_u + off), sd);

    __m512i gx  = _mm512_add_epi16(_mm512_add_epi16(du, dd), _mm512_add_epi16(dc, dc));
    __m512i gy  = _mm512_sub_epi16(sd, su);
    __m512i mag = _mm512_add_epi16(_mm512_abs_epi16(gx), _mm512_abs_epi16(gy));
    __mmask32 mask = _mm512_cmpge_epi16_mask(mag, v_thresh) & valid_mask;

    if (mask) {
        *count += (int64_t)__builtin_popcount((uint32_t)mask);
        __m512i vb = _mm512_set1_epi64((long long)base_tag);

        __m512i m0 = _mm512_cvtepu16_epi64(_mm512_castsi512_si128(mag));
        __m512i m1 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 1));
        __m512i m2 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 2));
        __m512i m3 = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(mag, 3));

        *v_hash0 = _mm512_mask_add_epi64(
            *v_hash0, (__mmask8)(mask), *v_hash0,
            _mm512_xor_si512(_mm512_add_epi64(vb, v_k0_7), m0));
        *v_hash1 = _mm512_mask_add_epi64(
            *v_hash1, (__mmask8)(mask >> 8), *v_hash1,
            _mm512_xor_si512(_mm512_add_epi64(vb, v_k8_15), m1));
        *v_hash0 = _mm512_mask_add_epi64(
            *v_hash0, (__mmask8)(mask >> 16), *v_hash0,
            _mm512_xor_si512(_mm512_add_epi64(vb, v_k16_23), m2));
        *v_hash1 = _mm512_mask_add_epi64(
            *v_hash1, (__mmask8)(mask >> 24), *v_hash1,
            _mm512_xor_si512(_mm512_add_epi64(vb, v_k24_31), m3));
    }
}

static inline void init_row_wide(
    const uint8_t* __restrict rgb,
    int32_t width,
    int16_t* __restrict diff_dst,
    int16_t* __restrict sum_dst,
    __m512i idx_rb_lo, __m512i idx_g_lo,
    __m512i idx_rb_hi, __m512i idx_g_hi,
    __m512i idx_rb_32, __m512i idx_g_32,
    __m512i idx_s1, __m512i idx_s2,
    __m512i k77_29, __m512i k150
) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i y0, y1;
    rgb64_to_luma16(rgb, idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi, k77_29, k150, &y0, &y1);
    sobel_horiz_store(y0, y1, idx_s1, idx_s2, diff_dst, sum_dst, 0);

    __m512i y_prev = y1;
    int32_t off = 32;
    int32_t bx = 64;

    for (; bx + 64 <= width; bx += 64) {
        rgb64_to_luma16(rgb + (size_t)bx * 3U, idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                        k77_29, k150, &y0, &y1);
        sobel_horiz_store(y_prev, y0, idx_s1, idx_s2, diff_dst, sum_dst, off);
        off += 32;
        sobel_horiz_store(y0, y1, idx_s1, idx_s2, diff_dst, sum_dst, off);
        off += 32;
        y_prev = y1;
    }

    int32_t rem = width - bx;
    if (rem >= 32) {
        __m512i y_mid = rgb32_to_luma16(rgb + (size_t)bx * 3U, idx_rb_32, idx_g_32, k77_29, k150);
        sobel_horiz_store(y_prev, y_mid, idx_s1, idx_s2, diff_dst, sum_dst, off);
        off += 32;
        y_prev = y_mid;
        bx += 32;
        rem -= 32;
    }

    if (rem == 0) {
        sobel_horiz_store(y_prev, zero, idx_s1, idx_s2, diff_dst, sum_dst, off);
    } else {
        __attribute__((aligned(64))) uint16_t tail[32];
        _mm512_store_si512((void*)tail, zero);
        for (int32_t i = 0; i < rem; ++i) {
            const uint8_t* p = rgb + (size_t)(bx + i) * 3U;
            tail[i] = (uint16_t)((77U * (uint32_t)p[0] +
                                  150U * (uint32_t)p[1] +
                                  29U * (uint32_t)p[2]) >> 8);
        }
        __m512i y_tail = _mm512_load_si512((const void*)tail);
        sobel_horiz_store(y_prev, y_tail, idx_s1, idx_s2, diff_dst, sum_dst, off);
        if (rem > 2) {
            off += 32;
            sobel_horiz_store(y_tail, zero, idx_s1, idx_s2, diff_dst, sum_dst, off);
        }
    }
}

static inline void load_small_luma_row(
    const uint8_t* __restrict rgb,
    int32_t width,
    __m512i idx_rb_32, __m512i idx_g_32,
    __m512i k77_29, __m512i k150,
    __m512i* __restrict out_y0,
    __m512i* __restrict out_y1
) {
    __attribute__((aligned(64))) uint16_t buf[64];
    const __m512i zero = _mm512_setzero_si512();
    _mm512_store_si512((void*)buf, zero);
    _mm512_store_si512((void*)(buf + 32), zero);

    int32_t x = 0;
    if (width >= 32) {
        __m512i y = rgb32_to_luma16(rgb, idx_rb_32, idx_g_32, k77_29, k150);
        _mm512_store_si512((void*)buf, y);
        x = 32;
    }
    for (; x < width; ++x) {
        const uint8_t* p = rgb + (size_t)x * 3U;
        buf[x] = (uint16_t)((77U * (uint32_t)p[0] +
                             150U * (uint32_t)p[1] +
                             29U * (uint32_t)p[2]) >> 8);
    }
    *out_y0 = _mm512_load_si512((const void*)buf);
    *out_y1 = _mm512_load_si512((const void*)(buf + 32));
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

    if (width < 3 || height < 3 || thresh > 1530) {
        *out_count = 0;
        *out_hash = 0;
        return 0;
    }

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
    const __m512i idx_s1    = _mm512_load_si512((const void*)IDX_SHIFT1);
    const __m512i idx_s2    = _mm512_load_si512((const void*)IDX_SHIFT2);

    const __m512i k77_29    = _mm512_set1_epi16((short)((29 << 8) | 77));
    const __m512i k150      = _mm512_set1_epi16(150);
    const __m512i v_thresh  = _mm512_set1_epi16((short)thresh);
    const __m512i zero      = _mm512_setzero_si512();

    const __m512i v_k0_7 = _mm512_setr_epi64(
        (long long)(0ULL * HASH_MULT), (long long)(1ULL * HASH_MULT),
        (long long)(2ULL * HASH_MULT), (long long)(3ULL * HASH_MULT),
        (long long)(4ULL * HASH_MULT), (long long)(5ULL * HASH_MULT),
        (long long)(6ULL * HASH_MULT), (long long)(7ULL * HASH_MULT)
    );
    const __m512i v_k8_15  = _mm512_add_epi64(v_k0_7, _mm512_set1_epi64((long long)(8ULL * HASH_MULT)));
    const __m512i v_k16_23 = _mm512_add_epi64(v_k0_7, _mm512_set1_epi64((long long)(16ULL * HASH_MULT)));
    const __m512i v_k24_31 = _mm512_add_epi64(v_k0_7, _mm512_set1_epi64((long long)(24ULL * HASH_MULT)));

    const size_t stride = (size_t)width * 3U;
    const uint64_t step32_tag = 32ULL * HASH_MULT;

    int64_t count = 0;
    __m512i v_hash0 = zero;
    __m512i v_hash1 = zero;

    if (width < 64) {
        __attribute__((aligned(64))) int16_t diff_small[2][64];
        __attribute__((aligned(64))) int16_t sum_small[2][64];
        int16_t* du = diff_small[0];
        int16_t* dc = diff_small[1];
        int16_t* su = sum_small[0];
        int16_t* sc = sum_small[1];

        const int32_t interior = width - 2;
        const __mmask32 mask0 = (interior >= 32)
            ? (__mmask32)0xFFFFFFFFU
            : (__mmask32)((1ULL << (uint32_t)interior) - 1ULL);
        const int32_t rem1 = interior - 32;
        const __mmask32 mask1 = (rem1 > 0)
            ? (__mmask32)((1ULL << (uint32_t)rem1) - 1ULL)
            : (__mmask32)0U;

        __m512i y0, y1;
        load_small_luma_row(rgb, width, idx_rb_32, idx_g_32, k77_29, k150, &y0, &y1);
        sobel_horiz_store(y0, y1, idx_s1, idx_s2, du, su, 0);
        if (rem1 > 0) sobel_horiz_store(y1, zero, idx_s1, idx_s2, du, su, 32);

        load_small_luma_row(rgb + stride, width, idx_rb_32, idx_g_32, k77_29, k150, &y0, &y1);
        sobel_horiz_store(y0, y1, idx_s1, idx_s2, dc, sc, 0);
        if (rem1 > 0) sobel_horiz_store(y1, zero, idx_s1, idx_s2, dc, sc, 32);

        for (int32_t y = 1; y < height - 1; ++y) {
            load_small_luma_row(rgb + (size_t)(y + 1) * stride, width,
                                idx_rb_32, idx_g_32, k77_29, k150, &y0, &y1);
            uint64_t base_tag = ((uint64_t)y * (uint64_t)width + 2ULL) * HASH_MULT;
            sobel_fused_block(y0, y1, idx_s1, idx_s2, du, dc, su, 0, mask0,
                              v_thresh, base_tag, v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                              &count, &v_hash0, &v_hash1);
            if (rem1 > 0) {
                sobel_fused_block(y1, zero, idx_s1, idx_s2, du, dc, su, 32, mask1,
                                  v_thresh, base_tag + step32_tag,
                                  v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                  &count, &v_hash0, &v_hash1);
            }
            int16_t* tmp_d = du; du = dc; dc = tmp_d;
            int16_t* tmp_s = su; su = sc; sc = tmp_s;
        }
    } else {
        /* 2-row 64-byte-aligned ring buffers for separable horizontal Sobel (diff & sum) */
        __attribute__((aligned(64))) int16_t diff_ring[2][8192 + 64];
        __attribute__((aligned(64))) int16_t sum_ring[2][8192 + 64];

        int16_t* du = diff_ring[0];
        int16_t* dc = diff_ring[1];
        int16_t* su = sum_ring[0];
        int16_t* sc = sum_ring[1];

        init_row_wide(rgb, width, du, su,
                      idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                      idx_rb_32, idx_g_32, idx_s1, idx_s2, k77_29, k150);
        init_row_wide(rgb + stride, width, dc, sc,
                      idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                      idx_rb_32, idx_g_32, idx_s1, idx_s2, k77_29, k150);

        for (int32_t y = 1; y < height - 1; ++y) {
            const uint8_t* row_rgb = rgb + (size_t)(y + 1) * stride;
            uint64_t base_tag = ((uint64_t)y * (uint64_t)width + 2ULL) * HASH_MULT;

            __m512i y0, y1;
            rgb64_to_luma16(row_rgb, idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                            k77_29, k150, &y0, &y1);
            sobel_fused_block(y0, y1, idx_s1, idx_s2, du, dc, su, 0, (__mmask32)0xFFFFFFFFU,
                              v_thresh, base_tag, v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                              &count, &v_hash0, &v_hash1);
            base_tag += step32_tag;

            __m512i y_prev = y1;
            int32_t off = 32;
            int32_t bx = 64;

            for (; bx + 64 <= width; bx += 64) {
                const uint8_t* p = row_rgb + (size_t)bx * 3U;
                _mm_prefetch((const char*)(p + 384), _MM_HINT_T0);
                rgb64_to_luma16(p, idx_rb_lo, idx_g_lo, idx_rb_hi, idx_g_hi,
                                k77_29, k150, &y0, &y1);

                sobel_fused_block(y_prev, y0, idx_s1, idx_s2, du, dc, su, off,
                                  (__mmask32)0xFFFFFFFFU, v_thresh, base_tag,
                                  v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                  &count, &v_hash0, &v_hash1);
                off += 32;
                base_tag += step32_tag;

                sobel_fused_block(y0, y1, idx_s1, idx_s2, du, dc, su, off,
                                  (__mmask32)0xFFFFFFFFU, v_thresh, base_tag,
                                  v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                  &count, &v_hash0, &v_hash1);
                off += 32;
                base_tag += step32_tag;

                y_prev = y1;
            }

            int32_t rem = width - bx;
            if (rem >= 32) {
                __m512i y_mid = rgb32_to_luma16(row_rgb + (size_t)bx * 3U,
                                                idx_rb_32, idx_g_32, k77_29, k150);
                sobel_fused_block(y_prev, y_mid, idx_s1, idx_s2, du, dc, su, off,
                                  (__mmask32)0xFFFFFFFFU, v_thresh, base_tag,
                                  v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                  &count, &v_hash0, &v_hash1);
                off += 32;
                base_tag += step32_tag;
                y_prev = y_mid;
                bx += 32;
                rem -= 32;
            }

            if (rem == 0) {
                sobel_fused_block(y_prev, zero, idx_s1, idx_s2, du, dc, su, off,
                                  (__mmask32)0x3FFFFFFFU, v_thresh, base_tag,
                                  v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                  &count, &v_hash0, &v_hash1);
            } else {
                __attribute__((aligned(64))) uint16_t tail[32];
                _mm512_store_si512((void*)tail, zero);
                for (int32_t i = 0; i < rem; ++i) {
                    const uint8_t* p = row_rgb + (size_t)(bx + i) * 3U;
                    tail[i] = (uint16_t)((77U * (uint32_t)p[0] +
                                          150U * (uint32_t)p[1] +
                                          29U * (uint32_t)p[2]) >> 8);
                }
                __m512i y_tail = _mm512_load_si512((const void*)tail);
                if (rem == 1) {
                    sobel_fused_block(y_prev, y_tail, idx_s1, idx_s2, du, dc, su, off,
                                      (__mmask32)0x7FFFFFFFU, v_thresh, base_tag,
                                      v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                      &count, &v_hash0, &v_hash1);
                } else {
                    sobel_fused_block(y_prev, y_tail, idx_s1, idx_s2, du, dc, su, off,
                                      (__mmask32)0xFFFFFFFFU, v_thresh, base_tag,
                                      v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                      &count, &v_hash0, &v_hash1);
                    if (rem > 2) {
                        off += 32;
                        base_tag += step32_tag;
                        __mmask32 tail_mask = (__mmask32)((1ULL << (uint32_t)(rem - 2)) - 1ULL);
                        sobel_fused_block(y_tail, zero, idx_s1, idx_s2, du, dc, su, off,
                                          tail_mask, v_thresh, base_tag,
                                          v_k0_7, v_k8_15, v_k16_23, v_k24_31,
                                          &count, &v_hash0, &v_hash1);
                    }
                }
            }

            /* Swap 2-row ring buffer pointers */
            int16_t* tmp_d = du; du = dc; dc = tmp_d;
            int16_t* tmp_s = su; su = sc; sc = tmp_s;
        }
    }

    __attribute__((aligned(64))) uint64_t hash_lanes[8];
    _mm512_store_si512((void*)hash_lanes, _mm512_add_epi64(v_hash0, v_hash1));
    uint64_t acc_hash = hash_lanes[0] + hash_lanes[1] + hash_lanes[2] + hash_lanes[3] +
                        hash_lanes[4] + hash_lanes[5] + hash_lanes[6] + hash_lanes[7];

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}