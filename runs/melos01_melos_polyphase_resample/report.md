# LLM Blackboard Swarm Compiler — MELOS_POLYPHASE_FIR (`melos_polyphase_resample`)

- **Title**: Melos Rational Polyphase FIR Resampler (Kaiser beta=5, padtype='line', f64 Accum)
- **Workloads**: primary `24,000 -> 21,000 samples (up=7, down=8, 23 taps/phase)` | scaling `96,000 -> 84,000 samples (up=7, down=8, 23 taps/phase)`
- **Backend**: `agy_bridge` | LLM calls: `9` ({'fast': 2, 'redteam': 3, 'frontier': 4}) | Tokens: `105,654` (in `58,712` / out `46,942`, source={'estimated': 9}) | Wall time: `804.1s`
- **Oracle Test Bank (Zone 1)**: `40` total cases (`16` Red-Team adversarial)

## 1. Headline Ablation Results

| Configuration | Primary (ms) | Throughput (MOutSamp/s) | Scale (ms) | 4xLen/1xLen | vs CPython | vs Single-Shot C `-O3` | SIMD (YMM/ZMM) | Red-Team |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **CPython Reference** | 92.40 | — | 373.31 | 4.04x | 1.0x | — | 0 / 0 | Oracle |
| **Single-Shot LLM -> C `-O3`** (`ss_01`) | 0.632 | 33.2 | 2.989 | 4.73x | 146x | 1.00x | 0 / 0 | Baseline |
| 🏆 **island_algo_fusion** (`rtfix_fix_05`, G3) | 0.061 | 342.2 | 0.249 | 4.06x | 1505x | **10.29x** | 102 / 220 | Zone-1 (40 CEs) |

## 2. Candidate Lineage & Design Summaries

- **`ss_01`** (`single_shot` / `single_shot_translator` / `Gemini 4 Neon (Low)` / parent=`None`): **PASS** (0.632 ms) — Straightforward scalar C translation of the polyphase strided FIR reference with double-precision accumulation, linear boundary extrapolation, and full domain/finiteness guards for Clang `-O3 -march=native` auto-vectorization.
- **`algo_02`** (`island_algo_fusion` / `algorithmic_fusion_architect` / `Gemini 4 Neon (Medium)` / parent=`ss_01`): **FAIL** (N/A) — Reverses and zero-pads polyphase FIR branches into a 64-byte-aligned L1 buffer, splits prefix/interior/suffix regions with branchless phase stepping, tiles float-to-double input conversion into an L1-resident window to eliminate redundant conversions, and computes 4-output-blocked AVX-512F FMA dot products with transposed 4-way SIMD horizontal reduction.
- **`simd_03`** (`island_avx512_fma` / `avx512_fma_architect` / `Gemini 4 Neon (Medium)` / parent=`ss_01`): **FAIL** (N/A) — L1-blocked AVX-512F float-to-double pre-conversion paired with GCD-period phase-grouped 8-output-wide `vfmadd231pd` kernels (keeping reversed, zero-padded filter rows in ZMM registers) and an 8x8 ZMM-to-YMM tree reduction for branch-free interior resampling.
- **`rtfix_04`** (`island_algo_fusion` / `post_redteam_repair` / `Gemini 4 Neon (Medium)` / parent=`algo_02`): **FAIL** (N/A) — Preserves L1-tiled float-to-double input conversion and 4-output-blocked AVX-512F FMA polyphase FIR execution, while replacing the 8-lane tree reduction on the `padded_len == 8` path with a 4x8 transposed sequential `j = 0..branch_len-1` reduction (and aligning boundary/tail/sparse-small-tap summation order) to eliminate catastrophic cancellation.
- **`rtfix_fix_05`** (`island_algo_fusion` / `fast_fixer` / `Gemini 4 Neon (Low)` / parent=`rtfix_04`): **PASS** (0.061 ms) — Preserves L1-tiled float-to-double input conversion and 4-output-blocked AVX-512F FMA polyphase FIR execution, while replacing the 8-lane tree reduction on the `padded_len == 8` path with a 4x8 transposed sequential `j = 0..branch_len-1` reduction (and aligning boundary/tail/sparse-small-tap summation order) to eliminate catastrophic cancellation. [fixed: Preserves L1-tiled float-to-double input conversion and 4-output-block]

## 3. Zone 4 Dead-End Ledger

- **`simd_03`** (`island_avx512_fma`): L1-blocked AVX-512F float-to-double pre-conversion paired with GCD-period phase-grouped 8-output-wide `vfmadd231pd` kernels (keeping reversed, zero-padded filter rows in ZMM registers) and an 8x8 ZMM-to-YMM tree reduction for branch-free interior resampling. — `BROKEN by Red-Team: Case red_simd_03_0 ([P1/Numerics][推断] Catastrophic cancellation on the n_vecs==1 path (branch_len=8, step_k=1, stride==1 storeu). The 8-lane unpack/shuffle tree`
- **`algo_02`** (`island_algo_fusion`): Reverses and zero-pads polyphase FIR branches into a 64-byte-aligned L1 buffer, splits prefix/interior/suffix regions with branchless phase stepping, tiles float-to-double input conversion into an L1-resident window to eliminate redundant conversions, and computes 4-output-blocked AVX-512F FMA dot products with transposed 4-way SIMD horizontal reduction. — `BROKEN by Red-Team: Case red_simd_03_0 ([P1/Numerics][推断] Catastrophic cancellation on the n_vecs==1 path (branch_len=8, step_k=1, stride==1 storeu). The 8-lane unpack/shuffle tree`

## 4. Red-Team Adversarial Counterexamples Promoted to Zone 1

- **`red_simd_03_0`**: [P1/Numerics][推断] Catastrophic cancellation on the n_vecs==1 path (branch_len=8, step_k=1, stride==1 storeu). The 8-lane unpack/shuffle tree (`expected={y=<buf len=32>}`)
- **`red_simd_03_1`**: [P1/Numerics][推断] Same cancellation trap on the generic n_vecs>4 path (padded_len=40). Two accumulators acc0/acc1 plus the j<padded_len tail (`expected={y=<buf len=64>}`)
- **`red_simd_03_2`**: [Boundary] n_in=1 gives slope=0, and k_int_end=0 because max_num=(1-3)*3-1<0, so the kernel takes the all-boundary path. Every tap reads the (`expected={y=<buf len=7>}`)
- **`red_simd_03_3`**: [Off-by-one] branch_len=9 gives pad_extra=7 and n_vecs=2. k_int_end=26 is derived from the padded window (n_in-pad_extra). This checks that  (`expected={y=<buf len=40>}`)
- **`red_simd_03_4`**: [Polyphase stride] up=3, down=2 gives step_k=3 and step_p=2, exercising store_strided_8f (stride!=1) and n_vecs=3 with pad_extra=7. half_len (`expected={y=<buf len=97>}`)
- **`red_simd_03_5`**: [Generic path + tail] branch_len=33 gives padded_len=40 and n_vecs=5. The generic loop does j+16 chunks plus a j<padded_len single-vector ta (`expected={y=<buf len=60>}`)
- **`red_simd_03_6`**: [Subnormal] Denormal f32 inputs (1e-45 .. 1e-39) multiplied by huge taps (1e38, 3e38), with half_len=3. This checks that vcvtps2pd keeps den (`expected={y=<buf len=20>}`)
- **`red_simd_03_7`**: [Full-scale ±1] Alternating ±1.0 input with up=2, down=1 (step_k=2) and branch_len=16 (n_vecs=2, pad_extra=0). store_strided_8f writes with  (`expected={y=<buf len=127>}`)
- **`red_algo_02_0`**: [P0][Verified] Reversed summation order in eval_boundary_sample (prefix k=0,1). Reference order b[0],b[1],b[2] gives 1e30-1e30+1=1. The kern (`expected={y=<buf len=4>}`)
- **`red_algo_02_1`**: [P0][Verified] Same cancellation trap in the interior padded_len==8 four-output block. In reduce4_zmm_pd_to_ps, hadd computes (lane0 + lane1 (`expected={y=<buf len=8>}`)
- **`red_algo_02_2`**: [P1][Inferred] up=3, down=2: step_p=0, step_ph=2, so phase wraps on every other output. Checks consistency of the phase/p_end recurrence acr (`expected={y=<buf len=30>}`)
- **`red_algo_02_3`**: [P1][Inferred] n_in=1, so slope must be exactly 0. branch_len=8 > n_in makes k_int_start > k_int_end, which forces k_int_end=k_int_start. Ch (`expected={y=<buf len=5>}`)
- **`red_algo_02_4`**: [P2][Inferred] half_len=65536 (upper bound): every output falls in the suffix far-extrapolation branch, p - (n_in-1) is about 65534. Checks  (`expected={y=<buf len=3>}`)
- **`red_algo_02_5`**: [P1][Inferred] Sparse decimation path (up*bl=9 < 2*down=14): vec_len=8 SIMD plus a 1-element scalar tail. Checks that _mm256_loadu_ps(xp0) a (`expected={y=<buf len=8>}`)
- **`red_algo_02_6`**: [P1][Inferred] padded_len==24 specialized path with up=2, down=1. Full-scale ±1 alternating input. Interior is k=[23,105), suffix is [105,13 (`expected={y=<buf len=130>}`)
- **`red_algo_02_7`**: [P1][Inferred] padded_len==16 path with up=4, down=3 (step_ph=3, so b_off wraps frequently). Unit impulses at x[0] and x[n_in-1]. Checks the (`expected={y=<buf len=70>}`)

## 5. Token Consumption & Efficiency Telemetry

- **Totals**: `105,654` tokens (`prompt=58,712`, `completion=46,942`, `reasoning=0`) | Prompt/Completion Ratio: `1.25x` | Raw Chars: `in=169,150 / out=120,476`
- **Efficiency & Waste**: `Speedup(vs SS) / 10k tokens = 0.97x` | `Speedup(vs Py) / 10k tokens = 142.5x` | `First-Pass Valid = 3/5 (60.0%)` | `Champion Lineage = 60,196 (57.0%)` | `Rework (FastFixer) = 34,954 (33.1%)` | `Wasted (Fail/Err) = 34,968 (33.1%)` | `Red-Team = 28,209 (26.7%, breaks=2/2)`

### Breakdown by Role

| Role | Calls | Prompt Tok | Completion Tok | Total Tok | Share | LLM Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `red_team_breaker` | 2 | 18,657 | 9,552 | **28,209** | 26.7% | 273.4 |
| `fast_fixer` | 1 | 9,649 | 8,792 | **18,441** | 17.5% | 85.1 |
| `post_redteam_repair` | 1 | 8,403 | 8,110 | **16,513** | 15.6% | 186.9 |
| `microarch_optimizer` | 1 | 11,742 | 0 | **11,742** | 11.1% | 242.8 |
| `avx512_fma_architect` | 1 | 2,804 | 8,819 | **11,623** | 11.0% | 181.6 |
| `algorithmic_fusion_architect` | 1 | 2,752 | 6,864 | **9,616** | 9.1% | 155.9 |
| `cache_microarch_architect` | 1 | 2,714 | 3,999 | **6,713** | 6.4% | 91.8 |
| `single_shot_translator` | 1 | 1,991 | 806 | **2,797** | 2.6% | 19.5 |

### Breakdown by Generation & Tier

| Bucket | Calls | Prompt Tok | Completion Tok | Total Tok | Share | LLM Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gen `G0` | 1 | 1,991 | 806 | 2,797 | 2.6% | 19.5 |
| Gen `G1` | 5 | 26,927 | 29,234 | 56,161 | 53.2% | 702.7 |
| Gen `G2` | 1 | 11,742 | 0 | 11,742 | 11.1% | 242.8 |
| Gen `G3` | 2 | 18,052 | 16,902 | 34,954 | 33.1% | 272.0 |
| Tier `fast` | 2 | 11,640 | 9,598 | 21,238 | 20.1% | 104.6 |
| Tier `frontier` | 4 | 25,701 | 23,793 | 49,494 | 46.8% | 767.3 |
| Tier `redteam` | 3 | 21,371 | 13,551 | 34,922 | 33.1% | 365.2 |
