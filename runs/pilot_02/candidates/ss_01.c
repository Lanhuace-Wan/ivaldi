#include <stddef.h>
#include <stdint.h>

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

    int32_t dp[65];
    for (int32_t r = 0; r <= m; ++r) {
        dp[r] = r;
    }

    int64_t count = 0;
    uint64_t acc_hash = 0;

    for (int32_t j = 0; j < n; ++j) {
        const uint8_t c = text[j];
        int32_t prev_diag = 0;
        int32_t prev_left = 0;
        dp[0] = 0;

        for (int32_t r = 1; r <= m; ++r) {
            const int32_t old_up = dp[r];
            const int32_t cost = (pat[r - 1] == c) ? 0 : 1;
            const int32_t a = old_up + 1;
            const int32_t b = prev_left + 1;
            const int32_t d = prev_diag + cost;

            int32_t v = (a < b) ? a : b;
            if (d < v) {
                v = d;
            }

            prev_diag = old_up;
            prev_left = v;
            dp[r] = v;
        }

        if (prev_left <= k) {
            count += 1;
            acc_hash += ((uint64_t)j + 1ULL) * 0x9E3779B97F4A7C15ULL;
        }
    }

    *out_count = count;
    *out_hash = acc_hash;
    return 0;
}