#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <immintrin.h>

static const uint64_t HASH_MULT = 0x9E3779B97F4A7C15ULL;

static inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void run_myers_scalar(
    const uint8_t* text,
    int32_t start,
    int32_t end,
    const uint64_t Peq[256],
    int32_t m,
    int32_t k,
    int64_t* count_ptr,
    uint64_t* sum_idx_ptr
) {
    const uint64_t high_bit = 1ULL << (m - 1);
    uint64_t Pv = ~0ULL;
    uint64_t Mv = 0ULL;
    int32_t score = m;
    int64_t count = *count_ptr;
    uint64_t sum_idx = *sum_idx_ptr;

    for (int32_t j = start; j < end; ++j) {
        uint64_t Eq = Peq[text[j]];
        uint64_t Xv = Eq | Mv;
        uint64_t Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
        uint64_t Ph = Mv | ~(Xh | Pv);
        uint64_t Mh = Pv & Xh;

        score += ((Ph & high_bit) != 0) - ((Mh & high_bit) != 0);

        Ph <<= 1;
        Mh <<= 1;
        Pv = Mh | ~(Xv | Ph);
        Mv = Ph & Xv;

        if (__builtin_expect(score <= k, 0)) {
            count++;
            sum_idx += (uint64_t)j + 1ULL;
        }
    }

    *count_ptr = count;
    *sum_idx_ptr = sum_idx;
}

static void run_myers_avx512_8lane(
    const uint8_t* text,
    int32_t start,
    int32_t end,
    const uint64_t Peq[256],
    int32_t m,
    int32_t k,
    int64_t* count_ptr,
    uint64_t* sum_idx_ptr
) {
    const int32_t halo = m + k;
    const int32_t len = end - start;
    if (len < halo + 1024) {
        run_myers_scalar(text, start, end, Peq, m, k, count_ptr, sum_idx_ptr);
        return;
    }

    // Exact scalar prefix covering [start, start + halo)
    run_myers_scalar(text, start, start + halo, Peq, m, k, count_ptr, sum_idx_ptr);

    const int32_t base = start + halo;
    const int32_t rem = end - base;
    const int32_t chunk_len = rem >> 3;

    const uint8_t* p0 = text + (base + 0 * chunk_len - halo);
    const uint8_t* p1 = text + (base + 1 * chunk_len - halo);
    const uint8_t* p2 = text + (base + 2 * chunk_len - halo);
    const uint8_t* p3 = text + (base + 3 * chunk_len - halo);
    const uint8_t* p4 = text + (base + 4 * chunk_len - halo);
    const uint8_t* p5 = text + (base + 5 * chunk_len - halo);
    const uint8_t* p6 = text + (base + 6 * chunk_len - halo);
    const uint8_t* p7 = text + (base + 7 * chunk_len - halo);

    const __m512i vhigh = _mm512_set1_epi64((long long)(1ULL << (m - 1)));
    const __m512i vk = _mm512_set1_epi64((long long)k);
    const __m512i vone = _mm512_set1_epi64(1LL);

    __m512i Pv = _mm512_set1_epi64(-1LL);
    __m512i Mv = _mm512_setzero_si512();
    __m512i vscore = _mm512_set1_epi64((long long)m);

    // Phase 1: halo warmup (no emission)
    for (int32_t t = 0; t < halo; ++t) {
        __m512i Eq = _mm512_set_epi64(
            (long long)Peq[p7[t]], (long long)Peq[p6[t]],
            (long long)Peq[p5[t]], (long long)Peq[p4[t]],
            (long long)Peq[p3[t]], (long long)Peq[p2[t]],
            (long long)Peq[p1[t]], (long long)Peq[p0[t]]
        );
        __m512i Xv = _mm512_or_si512(Eq, Mv);
        __m512i sum = _mm512_add_epi64(_mm512_and_si512(Eq, Pv), Pv);
        __m512i Xh = _mm512_ternarylogic_epi64(sum, Pv, Eq, 0xBE);
        __m512i Ph = _mm512_ternarylogic_epi64(Mv, Xh, Pv, 0xF1);
        __m512i Mh = _mm512_and_si512(Pv, Xh);

        __mmask8 inc_m = _mm512_test_epi64_mask(Ph, vhigh);
        __mmask8 dec_m = _mm512_test_epi64_mask(Mh, vhigh);
        vscore = _mm512_mask_add_epi64(vscore, inc_m, vscore, vone);
        vscore = _mm512_mask_sub_epi64(vscore, dec_m, vscore, vone);

        Ph = _mm512_slli_epi64(Ph, 1);
        Mh = _mm512_slli_epi64(Mh, 1);
        Pv = _mm512_ternarylogic_epi64(Mh, Xv, Ph, 0xF1);
        Mv = _mm512_and_si512(Ph, Xv);
    }

    p0 += halo; p1 += halo; p2 += halo; p3 += halo;
    p4 += halo; p5 += halo; p6 += halo; p7 += halo;

    __m512i vcnt = _mm512_setzero_si512();
    __m512i vsum_idx = _mm512_setzero_si512();
    __m512i vidx = _mm512_set_epi64(
        (long long)((uint64_t)base + 7ULL * (uint64_t)chunk_len + 1ULL),
        (long long)((uint64_t)base + 6ULL * (uint64_t)chunk_len + 1ULL),
        (long long)((uint64_t)base + 5ULL * (uint64_t)chunk_len + 1ULL),
        (long long)((uint64_t)base + 4ULL * (uint64_t)chunk_len + 1ULL),
        (long long)((uint64_t)base + 3ULL * (uint64_t)chunk_len + 1ULL),
        (long long)((uint64_t)base + 2ULL * (uint64_t)chunk_len + 1ULL),
        (long long)((uint64_t)base + 1ULL * (uint64_t)chunk_len + 1ULL),
        (long long)((uint64_t)base + 0ULL * (uint64_t)chunk_len + 1ULL)
    );

    // Phase 2: main 8-lane emission loop
    for (int32_t t = 0; t < chunk_len; ++t) {
        __m512i Eq = _mm512_set_epi64(
            (long long)Peq[p7[t]], (long long)Peq[p6[t]],
            (long long)Peq[p5[t]], (long long)Peq[p4[t]],
            (long long)Peq[p3[t]], (long long)Peq[p2[t]],
            (long long)Peq[p1[t]], (long long)Peq[p0[t]]
        );
        __m512i Xv = _mm512_or_si512(Eq, Mv);
        __m512i sum = _mm512_add_epi64(_mm512_and_si512(Eq, Pv), Pv);
        __m512i Xh = _mm512_ternarylogic_epi64(sum, Pv, Eq, 0xBE);
        __m512i Ph = _mm512_ternarylogic_epi64(Mv, Xh, Pv, 0xF1);
        __m512i Mh = _mm512_and_si512(Pv, Xh);

        __mmask8 inc_m = _mm512_test_epi64_mask(Ph, vhigh);
        __mmask8 dec_m = _mm512_test_epi64_mask(Mh, vhigh);
        vscore = _mm512_mask_add_epi64(vscore, inc_m, vscore, vone);
        vscore = _mm512_mask_sub_epi64(vscore, dec_m, vscore, vone);

        Ph = _mm512_slli_epi64(Ph, 1);
        Mh = _mm512_slli_epi64(Mh, 1);
        Pv = _mm512_ternarylogic_epi64(Mh, Xv, Ph, 0xF1);
        Mv = _mm512_and_si512(Ph, Xv);

        __mmask8 hit_m = _mm512_cmple_epi64_mask(vscore, vk);
        vcnt = _mm512_mask_add_epi64(vcnt, hit_m, vcnt, vone);
        vsum_idx = _mm512_mask_add_epi64(vsum_idx, hit_m, vsum_idx, vidx);
        vidx = _mm512_add_epi64(vidx, vone);
    }

    uint64_t cnt_lanes[8];
    uint64_t sum_lanes[8];
    _mm512_storeu_si512((void*)cnt_lanes, vcnt);
    _mm512_storeu_si512((void*)sum_lanes, vsum_idx);

    int64_t count = *count_ptr;
    uint64_t sum_idx = *sum_idx_ptr;
    for (int i = 0; i < 8; ++i) {
        count += (int64_t)cnt_lanes[i];
        sum_idx += sum_lanes[i];
    }

    // Phase 3: exact tail continuation from lane 7's final state
    const int32_t tail_start = base + 8 * chunk_len;
    if (tail_start < end) {
        uint64_t pv_lanes[8], mv_lanes[8], sc_lanes[8];
        _mm512_storeu_si512((void*)pv_lanes, Pv);
        _mm512_storeu_si512((void*)mv_lanes, Mv);
        _mm512_storeu_si512((void*)sc_lanes, vscore);

        const uint64_t high_bit = 1ULL << (m - 1);
        uint64_t sPv = pv_lanes[7];
        uint64_t sMv = mv_lanes[7];
        int32_t score = (int32_t)sc_lanes[7];

        for (int32_t j = tail_start; j < end; ++j) {
            uint64_t Eq = Peq[text[j]];
            uint64_t Xv = Eq | sMv;
            uint64_t Xh = (((Eq & sPv) + sPv) ^ sPv) | Eq;
            uint64_t Ph = sMv | ~(Xh | sPv);
            uint64_t Mh = sPv & Xh;

            score += ((Ph & high_bit) != 0) - ((Mh & high_bit) != 0);

            Ph <<= 1;
            Mh <<= 1;
            sPv = Mh | ~(Xv | Ph);
            sMv = Ph & Xv;

            if (__builtin_expect(score <= k, 0)) {
                count++;
                sum_idx += (uint64_t)j + 1ULL;
            }
        }
    }

    *count_ptr = count;
    *sum_idx_ptr = sum_idx;
}

static inline void run_myers_dispatch(
    const uint8_t* text,
    int32_t start,
    int32_t end,
    const uint64_t Peq[256],
    int32_t m,
    int32_t k,
    int64_t* count_ptr,
    uint64_t* sum_idx_ptr
) {
    if (end - start >= 2048) {
        run_myers_avx512_8lane(text, start, end, Peq, m, k, count_ptr, sum_idx_ptr);
    } else {
        run_myers_scalar(text, start, end, Peq, m, k, count_ptr, sum_idx_ptr);
    }
}

static void run_exact_match_k0(
    const uint8_t* text,
    int32_t n,
    const uint8_t* pat,
    int32_t m,
    int64_t* out_count,
    uint64_t* out_hash
) {
    int64_t count = 0;
    uint64_t sum_idx = 0;

    if (m == 1) {
        const uint8_t p0 = pat[0];
        const __m512i vp0 = _mm512_set1_epi8((char)p0);
        int32_t pos = 0;
        for (; pos <= n - 64; pos += 64) {
            __m512i v = _mm512_loadu_si512((const void*)(text + pos));
            uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vp0);
            if (mask != 0ULL) {
                if (mask == ~0ULL) {
                    count += 64;
                    sum_idx += 64ULL * (uint64_t)pos + 2080ULL; // sum(1..64) = 2080
                } else {
                    count += __builtin_popcountll(mask);
                    while (mask != 0ULL) {
                        uint32_t tz = (uint32_t)__builtin_ctzll(mask);
                        sum_idx += (uint64_t)(pos + (int32_t)tz) + 1ULL;
                        mask &= mask - 1ULL;
                    }
                }
            }
        }
        for (; pos < n; ++pos) {
            if (text[pos] == p0) {
                count++;
                sum_idx += (uint64_t)pos + 1ULL;
            }
        }
    } else if (n >= m) {
        const __m512i vp0 = _mm512_set1_epi8((char)pat[0]);
        const __m512i vplast = _mm512_set1_epi8((char)pat[m - 1]);
        const int32_t last_off = m - 1;
        int32_t pos = 0;
        const int32_t limit = n - m - 63;

        if (m == 2) {
            for (; pos <= limit; pos += 64) {
                __m512i v0 = _mm512_loadu_si512((const void*)(text + pos));
                __m512i v1 = _mm512_loadu_si512((const void*)(text + pos + 1));
                __mmask64 m0 = _mm512_cmpeq_epi8_mask(v0, vp0);
                uint64_t hit = (uint64_t)_mm512_mask_cmpeq_epi8_mask(m0, v1, vplast);
                if (hit != 0ULL) {
                    count += __builtin_popcountll(hit);
                    while (hit != 0ULL) {
                        uint32_t tz = (uint32_t)__builtin_ctzll(hit);
                        sum_idx += (uint64_t)(pos + (int32_t)tz + 2);
                        hit &= hit - 1ULL;
                    }
                }
            }
        } else {
            for (; pos <= limit; pos += 64) {
                __m512i v0 = _mm512_loadu_si512((const void*)(text + pos));
                __m512i vl = _mm512_loadu_si512((const void*)(text + pos + last_off));
                __mmask64 m0 = _mm512_cmpeq_epi8_mask(v0, vp0);
                uint64_t hit = (uint64_t)_mm512_mask_cmpeq_epi8_mask(m0, vl, vplast);
                while (hit != 0ULL) {
                    uint32_t tz = (uint32_t)__builtin_ctzll(hit);
                    int32_t p = pos + (int32_t)tz;
                    if (memcmp(text + p + 1, pat + 1, (size_t)(m - 2)) == 0) {
                        count++;
                        sum_idx += (uint64_t)(p + m);
                    }
                    hit &= hit - 1ULL;
                }
            }
        }

        for (; pos <= n - m; ++pos) {
            if (text[pos] == pat[0] && text[pos + last_off] == pat[last_off]) {
                if (m == 2 || memcmp(text + pos + 1, pat + 1, (size_t)(m - 2)) == 0) {
                    count++;
                    sum_idx += (uint64_t)(pos + m);
                }
            }
        }
    }

    *out_count = count;
    *out_hash = sum_idx * HASH_MULT;
}

static inline void verify_and_merge_hit4(
    const uint8_t* text,
    int32_t n,
    const uint8_t* pat,
    int32_t m,
    int32_t k,
    int32_t p,
    int32_t num_seeds,
    const uint32_t seed_u32[12],
    const uint64_t seed_u64[12],
    const int32_t seed_off[12],
    const int32_t seed_len_arr[12],
    int32_t* cur_start_ptr,
    int32_t* cur_end_ptr
) {
    uint32_t w4 = load_u32(text + p);
    int32_t cur_start = *cur_start_ptr;
    int32_t cur_end = *cur_end_ptr;

    for (int32_t r = 0; r < num_seeds; ++r) {
        if (w4 == seed_u32[r]) {
            int32_t slen = seed_len_arr[r];
            if (p <= n - slen) {
                int match = 1;
                if (slen >= 8) {
                    if (load_u64(text + p) != seed_u64[r]) {
                        match = 0;
                    } else if (slen > 8) {
                        if (slen <= 16) {
                            if (load_u64(text + p + slen - 8) != load_u64(pat + seed_off[r] + slen - 8)) {
                                match = 0;
                            }
                        } else {
                            if (memcmp(text + p + 8, pat + seed_off[r] + 8, (size_t)(slen - 8)) != 0) {
                                match = 0;
                            }
                        }
                    }
                } else if (slen > 4) {
                    if (load_u32(text + p + slen - 4) != load_u32(pat + seed_off[r] + slen - 4)) {
                        match = 0;
                    }
                }

                if (match) {
                    int32_t w_start = p - seed_off[r] - k;
                    if (w_start < 0) w_start = 0;
                    int64_t w_end64 = (int64_t)p + (int64_t)(m - seed_off[r]) + (int64_t)k;
                    int32_t w_end = (w_end64 > (int64_t)n) ? n : (int32_t)w_end64;

                    if (cur_end < 0) {
                        cur_start = w_start;
                        cur_end = w_end;
                    } else {
                        if (w_start < cur_start) cur_start = w_start;
                        if (w_end > cur_end) cur_end = w_end;
                    }
                }
            }
        }
    }

    *cur_start_ptr = cur_start;
    *cur_end_ptr = cur_end;
}

static inline void verify_and_merge_hit2(
    const uint8_t* text,
    int32_t n,
    const uint8_t* pat,
    int32_t m,
    int32_t k,
    int32_t p,
    int32_t num_seeds,
    const uint16_t seed_u16[12],
    const int32_t seed_off[12],
    const int32_t seed_len_arr[12],
    int32_t* cur_start_ptr,
    int32_t* cur_end_ptr
) {
    uint16_t w2 = load_u16(text + p);
    int32_t cur_start = *cur_start_ptr;
    int32_t cur_end = *cur_end_ptr;

    for (int32_t r = 0; r < num_seeds; ++r) {
        if (w2 == seed_u16[r]) {
            int32_t slen = seed_len_arr[r];
            if (p <= n - slen) {
                int match = 1;
                if (slen == 3) {
                    if (text[p + 2] != pat[seed_off[r] + 2]) match = 0;
                } else if (slen > 3) {
                    if (memcmp(text + p + 2, pat + seed_off[r] + 2, (size_t)(slen - 2)) != 0) match = 0;
                }
                if (match) {
                    int32_t w_start = p - seed_off[r] - k;
                    if (w_start < 0) w_start = 0;
                    int64_t w_end64 = (int64_t)p + (int64_t)(m - seed_off[r]) + (int64_t)k;
                    int32_t w_end = (w_end64 > (int64_t)n) ? n : (int32_t)w_end64;

                    if (cur_end < 0) {
                        cur_start = w_start;
                        cur_end = w_end;
                    } else {
                        if (w_start < cur_start) cur_start = w_start;
                        if (w_end > cur_end) cur_end = w_end;
                    }
                }
            }
        }
    }

    *cur_start_ptr = cur_start;
    *cur_end_ptr = cur_end;
}

#define SCAN4_SEED(r) do { \
    h0 |= _mm512_cmpeq_epi32_mask(v0, s4[(r)]); \
    h1 |= _mm512_cmpeq_epi32_mask(v1, s4[(r)]); \
    h2 |= _mm512_cmpeq_epi32_mask(v2, s4[(r)]); \
    h3 |= _mm512_cmpeq_epi32_mask(v3, s4[(r)]); \
} while (0)

#define SCAN2_SEED(r) do { \
    h0 |= _mm512_cmpeq_epi16_mask(v0, s2[(r)]); \
    h1 |= _mm512_cmpeq_epi16_mask(v1, s2[(r)]); \
} while (0)

__declspec(dllexport) int32_t approx_match_kernel(
    const uint8_t* text, int32_t n,
    const uint8_t* pat,  int32_t m,
    int32_t k,
    int64_t* out_count,
    uint64_t* out_hash
) {
    if (m <= 0 || m > 64 || k < 0 || n < 0 || !out_count || !out_hash || !pat || (n > 0 && !text)) {
        return -1;
    }

    *out_count = 0;
    *out_hash = 0;

    if (n == 0) {
        return 0;
    }

    if (k >= m) {
        uint64_t un = (uint64_t)n;
        uint64_t sum_idx = (un & 1ULL) ? (un * ((un + 1ULL) >> 1)) : ((un >> 1) * (un + 1ULL));
        *out_count = (int64_t)n;
        *out_hash = sum_idx * HASH_MULT;
        return 0;
    }

    if (k == 0) {
        run_exact_match_k0(text, n, pat, m, out_count, out_hash);
        return 0;
    }

    uint64_t Peq[256] = {0};
    for (int32_t i = 0; i < m; ++i) {
        Peq[pat[i]] |= (1ULL << i);
    }

    int64_t count = 0;
    uint64_t sum_idx = 0;

    const int32_t num_seeds = k + 1;
    const int32_t base_len = m / num_seeds;
    const int32_t rem_len = m % num_seeds;

    if (base_len >= 4 && num_seeds <= 12 && n >= 67) {
        uint32_t seed_u32[12];
        uint64_t seed_u64[12];
        int32_t seed_off[12];
        int32_t seed_len_arr[12];
        __m512i s4[12];

        int32_t off = 0;
        for (int32_t r = 0; r < num_seeds; ++r) {
            int32_t slen = base_len + (r < rem_len ? 1 : 0);
            seed_off[r] = off;
            seed_len_arr[r] = slen;
            seed_u32[r] = load_u32(pat + off);
            seed_u64[r] = (slen >= 8) ? load_u64(pat + off) : 0ULL;
            s4[r] = _mm512_set1_epi32((int)seed_u32[r]);
            off += slen;
        }

        int32_t cur_start = -1;
        int32_t cur_end = -1;
        int32_t pos = 0;
        const int32_t limit = n - 67;
        const int32_t flush_dist = m + k;

        for (; pos <= limit; pos += 64) {
            __m512i v0 = _mm512_loadu_si512((const void*)(text + pos + 0));
            __m512i v1 = _mm512_loadu_si512((const void*)(text + pos + 1));
            __m512i v2 = _mm512_loadu_si512((const void*)(text + pos + 2));
            __m512i v3 = _mm512_loadu_si512((const void*)(text + pos + 3));

            __mmask16 h0 = 0, h1 = 0, h2 = 0, h3 = 0;

            switch (num_seeds) {
                case 2:
                    SCAN4_SEED(0); SCAN4_SEED(1);
                    break;
                case 3:
                    SCAN4_SEED(0); SCAN4_SEED(1); SCAN4_SEED(2);
                    break;
                case 4:
                    SCAN4_SEED(0); SCAN4_SEED(1); SCAN4_SEED(2); SCAN4_SEED(3);
                    break;
                case 5:
                    SCAN4_SEED(0); SCAN4_SEED(1); SCAN4_SEED(2); SCAN4_SEED(3);
                    SCAN4_SEED(4);
                    break;
                case 6:
                    SCAN4_SEED(0); SCAN4_SEED(1); SCAN4_SEED(2); SCAN4_SEED(3);
                    SCAN4_SEED(4); SCAN4_SEED(5);
                    break;
                case 7:
                    SCAN4_SEED(0); SCAN4_SEED(1); SCAN4_SEED(2); SCAN4_SEED(3);
                    SCAN4_SEED(4); SCAN4_SEED(5); SCAN4_SEED(6);
                    break;
                case 8:
                    SCAN4_SEED(0); SCAN4_SEED(1); SCAN4_SEED(2); SCAN4_SEED(3);
                    SCAN4_SEED(4); SCAN4_SEED(5); SCAN4_SEED(6); SCAN4_SEED(7);
                    break;
                default:
                    for (int32_t r = 0; r < num_seeds; ++r) {
                        SCAN4_SEED(r);
                    }
                    break;
            }

            if (__builtin_expect((h0 | h1 | h2 | h3) != 0, 0)) {
                if (cur_end >= 0 && pos - flush_dist > cur_end) {
                    run_myers_dispatch(text, cur_start, cur_end, Peq, m, k, &count, &sum_idx);
                    cur_start = -1;
                    cur_end = -1;
                }

                uint32_t m0 = (uint32_t)h0;
                while (m0 != 0U) {
                    uint32_t tz = (uint32_t)__builtin_ctz(m0);
                    verify_and_merge_hit4(text, n, pat, m, k, pos + ((int32_t)tz << 2) + 0,
                        num_seeds, seed_u32, seed_u64, seed_off, seed_len_arr, &cur_start, &cur_end);
                    m0 &= m0 - 1U;
                }
                uint32_t m1 = (uint32_t)h1;
                while (m1 != 0U) {
                    uint32_t tz = (uint32_t)__builtin_ctz(m1);
                    verify_and_merge_hit4(text, n, pat, m, k, pos + ((int32_t)tz << 2) + 1,
                        num_seeds, seed_u32, seed_u64, seed_off, seed_len_arr, &cur_start, &cur_end);
                    m1 &= m1 - 1U;
                }
                uint32_t m2 = (uint32_t)h2;
                while (m2 != 0U) {
                    uint32_t tz = (uint32_t)__builtin_ctz(m2);
                    verify_and_merge_hit4(text, n, pat, m, k, pos + ((int32_t)tz << 2) + 2,
                        num_seeds, seed_u32, seed_u64, seed_off, seed_len_arr, &cur_start, &cur_end);
                    m2 &= m2 - 1U;
                }
                uint32_t m3 = (uint32_t)h3;
                while (m3 != 0U) {
                    uint32_t tz = (uint32_t)__builtin_ctz(m3);
                    verify_and_merge_hit4(text, n, pat, m, k, pos + ((int32_t)tz << 2) + 3,
                        num_seeds, seed_u32, seed_u64, seed_off, seed_len_arr, &cur_start, &cur_end);
                    m3 &= m3 - 1U;
                }
            }
        }

        int32_t tail_start = pos - flush_dist;
        if (tail_start < 0) tail_start = 0;

        if (cur_end < 0) {
            cur_start = tail_start;
            cur_end = n;
        } else if (tail_start <= cur_end) {
            if (tail_start < cur_start) cur_start = tail_start;
            cur_end = n;
        } else {
            run_myers_dispatch(text, cur_start, cur_end, Peq, m, k, &count, &sum_idx);
            cur_start = tail_start;
            cur_end = n;
        }

        if (cur_end > cur_start) {
            run_myers_dispatch(text, cur_start, cur_end, Peq, m, k, &count, &sum_idx);
        }
    } else if (base_len >= 2 && num_seeds <= 8 && n >= 65) {
        uint16_t seed_u16[12];
        int32_t seed_off[12];
        int32_t seed_len_arr[12];
        __m512i s2[8];

        int32_t off = 0;
        for (int32_t r = 0; r < num_seeds; ++r) {
            int32_t slen = base_len + (r < rem_len ? 1 : 0);
            seed_off[r] = off;
            seed_len_arr[r] = slen;
            seed_u16[r] = load_u16(pat + off);
            s2[r] = _mm512_set1_epi16((short)seed_u16[r]);
            off += slen;
        }

        int32_t cur_start = -1;
        int32_t cur_end = -1;
        int32_t pos = 0;
        const int32_t limit = n - 65;
        const int32_t flush_dist = m + k;

        for (; pos <= limit; pos += 64) {
            __m512i v0 = _mm512_loadu_si512((const void*)(text + pos + 0));
            __m512i v1 = _mm512_loadu_si512((const void*)(text + pos + 1));

            __mmask32 h0 = 0, h1 = 0;

            switch (num_seeds) {
                case 2:
                    SCAN2_SEED(0); SCAN2_SEED(1);
                    break;
                case 3:
                    SCAN2_SEED(0); SCAN2_SEED(1); SCAN2_SEED(2);
                    break;
                case 4:
                    SCAN2_SEED(0); SCAN2_SEED(1); SCAN2_SEED(2); SCAN2_SEED(3);
                    break;
                case 5:
                    SCAN2_SEED(0); SCAN2_SEED(1); SCAN2_SEED(2); SCAN2_SEED(3);
                    SCAN2_SEED(4);
                    break;
                case 6:
                    SCAN2_SEED(0); SCAN2_SEED(1); SCAN2_SEED(2); SCAN2_SEED(3);
                    SCAN2_SEED(4); SCAN2_SEED(5);
                    break;
                case 7:
                    SCAN2_SEED(0); SCAN2_SEED(1); SCAN2_SEED(2); SCAN2_SEED(3);
                    SCAN2_SEED(4); SCAN2_SEED(5); SCAN2_SEED(6);
                    break;
                default:
                    SCAN2_SEED(0); SCAN2_SEED(1); SCAN2_SEED(2); SCAN2_SEED(3);
                    SCAN2_SEED(4); SCAN2_SEED(5); SCAN2_SEED(6); SCAN2_SEED(7);
                    break;
            }

            if (__builtin_expect((h0 | h1) != 0, 0)) {
                if (cur_end >= 0 && pos - flush_dist > cur_end) {
                    run_myers_dispatch(text, cur_start, cur_end, Peq, m, k, &count, &sum_idx);
                    cur_start = -1;
                    cur_end = -1;
                }

                uint32_t m0 = (uint32_t)h0;
                while (m0 != 0U) {
                    uint32_t tz = (uint32_t)__builtin_ctz(m0);
                    verify_and_merge_hit2(text, n, pat, m, k, pos + ((int32_t)tz << 1) + 0,
                        num_seeds, seed_u16, seed_off, seed_len_arr, &cur_start, &cur_end);
                    m0 &= m0 - 1U;
                }
                uint32_t m1 = (uint32_t)h1;
                while (m1 != 0U) {
                    uint32_t tz = (uint32_t)__builtin_ctz(m1);
                    verify_and_merge_hit2(text, n, pat, m, k, pos + ((int32_t)tz << 1) + 1,
                        num_seeds, seed_u16, seed_off, seed_len_arr, &cur_start, &cur_end);
                    m1 &= m1 - 1U;
                }
            }
        }

        int32_t tail_start = pos - flush_dist;
        if (tail_start < 0) tail_start = 0;

        if (cur_end < 0) {
            cur_start = tail_start;
            cur_end = n;
        } else if (tail_start <= cur_end) {
            if (tail_start < cur_start) cur_start = tail_start;
            cur_end = n;
        } else {
            run_myers_dispatch(text, cur_start, cur_end, Peq, m, k, &count, &sum_idx);
            cur_start = tail_start;
            cur_end = n;
        }

        if (cur_end > cur_start) {
            run_myers_dispatch(text, cur_start, cur_end, Peq, m, k, &count, &sum_idx);
        }
    } else {
        run_myers_dispatch(text, 0, n, Peq, m, k, &count, &sum_idx);
    }

    *out_count = count;
    *out_hash = sum_idx * HASH_MULT;
    return 0;
}