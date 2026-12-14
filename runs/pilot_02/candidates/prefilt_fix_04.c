#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>

static inline void run_myers_window(
    const uint8_t* text,
    int32_t start,
    int32_t end,
    const uint64_t Peq[256],
    int32_t m,
    int32_t k,
    int64_t* count_ptr,
    uint64_t* hash_ptr
) {
    const uint64_t high_bit = 1ULL << (m - 1);
    uint64_t Pv = ~0ULL;
    uint64_t Mv = 0ULL;
    int32_t score = m;
    int64_t count = *count_ptr;
    uint64_t hash = *hash_ptr;

    for (int32_t j = start; j < end; ++j) {
        uint64_t Eq = Peq[text[j]];
        uint64_t Xv = Eq | Mv;
        uint64_t Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
        uint64_t Ph = Mv | ~(Xh | Pv);
        uint64_t Mh = Pv & Xh;

        if (Ph & high_bit) {
            score++;
        } else if (Mh & high_bit) {
            score--;
        }

        Ph <<= 1;
        Mh <<= 1;
        Pv = Mh | ~(Xv | Ph);
        Mv = Ph & Xv;

        if (score <= k) {
            count++;
            hash += (uint64_t)(j + 1) * 0x9E3779B97F4A7C15ULL;
        }
    }

    *count_ptr = count;
    *hash_ptr = hash;
}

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
        *out_hash = sum_idx * 0x9E3779B97F4A7C15ULL;
        return 0;
    }

    uint64_t Peq[256] = {0};
    for (int32_t i = 0; i < m; ++i) {
        Peq[pat[i]] |= (1ULL << i);
    }

    int64_t count = 0;
    uint64_t hash = 0;

    int32_t num_seeds = k + 1;
    int32_t seed_len = m / num_seeds;

    if (seed_len >= 2 && num_seeds <= 8 && n >= 64) {
        __m256i seed_b0[8];
        __m256i seed_b1[8];
        for (int32_t r = 0; r < num_seeds; ++r) {
            int32_t off = r * seed_len;
            seed_b0[r] = _mm256_set1_epi8((char)pat[off]);
            seed_b1[r] = _mm256_set1_epi8((char)pat[off + 1]);
        }

        const int32_t radius = m + k;
        int32_t cur_start = -1;
        int32_t cur_end = -1;
        int32_t pos = 0;
        const int32_t limit = n - 33;

        for (; pos <= limit; pos += 32) {
            __m256i v0 = _mm256_loadu_si256((const __m256i*)(text + pos));
            __m256i v1 = _mm256_loadu_si256((const __m256i*)(text + pos + 1));
            __m256i acc = _mm256_setzero_si256();

            for (int32_t r = 0; r < num_seeds; ++r) {
                __m256i m0 = _mm256_cmpeq_epi8(v0, seed_b0[r]);
                __m256i m1 = _mm256_cmpeq_epi8(v1, seed_b1[r]);
                acc = _mm256_or_si256(acc, _mm256_and_si256(m0, m1));
            }

            uint32_t mask = (uint32_t)_mm256_movemask_epi8(acc);
            if (mask != 0U) {
                int32_t p_first = pos + __builtin_ctz(mask);
                int32_t p_last = pos + 31 - __builtin_clz(mask);
                int32_t w_start = p_first - radius;
                if (w_start < 0) w_start = 0;
                int32_t w_end = p_last + radius;
                if (w_end > n) w_end = n;

                if (cur_end < 0) {
                    cur_start = w_start;
                    cur_end = w_end;
                } else if (w_start <= cur_end) {
                    if (w_end > cur_end) cur_end = w_end;
                } else {
                    run_myers_window(text, cur_start, cur_end, Peq, m, k, &count, &hash);
                    cur_start = w_start;
                    cur_end = w_end;
                }
            }
        }

        // Safely cover the remaining tail bytes without out-of-bounds SIMD loads
        int32_t tail_start = pos - radius;
        if (tail_start < 0) tail_start = 0;
        if (cur_end < 0) {
            cur_start = tail_start;
            cur_end = n;
        } else if (tail_start <= cur_end) {
            cur_end = n;
        } else {
            run_myers_window(text, cur_start, cur_end, Peq, m, k, &count, &hash);
            cur_start = tail_start;
            cur_end = n;
        }

        if (cur_end > cur_start) {
            run_myers_window(text, cur_start, cur_end, Peq, m, k, &count, &hash);
        }
    } else {
        run_myers_window(text, 0, n, Peq, m, k, &count, &hash);
    }

    *out_count = count;
    *out_hash = hash;
    return 0;
}