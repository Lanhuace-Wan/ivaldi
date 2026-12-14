#include <stddef.h>
#include <stdint.h>

#define MAX_ACCOUNTS 4096U

__declspec(dllexport) int32_t rule_pipeline_kernel(
    const int64_t*  ts,
    const uint16_t* acct_id,
    const uint8_t*  flags,
    const int32_t*  amount_cents,
    const int16_t*  score_bp,
    int32_t n,
    int32_t min_amt,
    int32_t min_score,
    int64_t burst_window,
    int64_t*  out_filtered,
    int64_t*  out_bursts,
    uint64_t* out_rollup_hash
) {
    if (n < 0 || burst_window < 0 ||
        out_filtered == NULL || out_bursts == NULL || out_rollup_hash == NULL) {
        return -1;
    }

    if (n > 0 && (ts == NULL || acct_id == NULL || flags == NULL ||
                  amount_cents == NULL || score_bp == NULL)) {
        return -1;
    }

    int64_t  last_ts[MAX_ACCOUNTS];
    uint8_t  seen[MAX_ACCOUNTS] = {0};
    uint64_t bucket_cnt[MAX_ACCOUNTS] = {0};
    uint64_t bucket_risk[MAX_ACCOUNTS] = {0};

    int64_t filtered_count = 0;
    int64_t burst_count = 0;
    const uint64_t u_burst_window = (uint64_t)burst_window;

    for (int32_t i = 0; i < n; ++i) {
        const uint16_t acct = acct_id[i];
        if (acct >= MAX_ACCOUNTS) {
            return -1;
        }

        const uint8_t f = flags[i];
        if ((f & 1U) == 0U || (f & 4U) != 0U ||
            amount_cents[i] < min_amt || (int32_t)score_bp[i] < min_score) {
            continue;
        }

        filtered_count += 1;

        const int64_t cur_ts = ts[i];
        const int is_burst =
            seen[acct] &&
            (cur_ts >= last_ts[acct]) &&
            (((uint64_t)cur_ts - (uint64_t)last_ts[acct]) <= u_burst_window);

        last_ts[acct] = cur_ts;
        seen[acct] = 1U;

        if (is_burst) {
            burst_count += 1;
        }

        const int64_t risk =
            (int64_t)amount_cents[i] * (is_burst ? 3LL : 1LL) +
            (int64_t)score_bp[i] * 16LL;

        bucket_cnt[acct] += 1ULL;
        bucket_risk[acct] += (uint64_t)risk;
    }

    uint64_t rollup_hash = 0ULL;
    for (uint32_t a = 0; a < MAX_ACCOUNTS; ++a) {
        if (bucket_cnt[a] > 0ULL) {
            const uint64_t term =
                ((uint64_t)(a + 1U) * 0x9E3779B97F4A7C15ULL) ^
                (bucket_cnt[a] * 0xBF58476D1CE4E5B9ULL) ^
                bucket_risk[a];
            rollup_hash += term;
        }
    }

    *out_filtered = filtered_count;
    *out_bursts = burst_count;
    *out_rollup_hash = rollup_hash;
    return 0;
}