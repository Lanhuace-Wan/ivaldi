# LLM Blackboard Swarm Compiler — MELOS_SPLINE_F0 (`melos_akima_pitch`)

- **Title**: Melos Akima 1D Cubic Spline Construction + Clamped Evaluation + MIDI-to-Hz F0
- **Workloads**: primary `512 knots -> 8,192 clamped Akima + F0 queries` | scaling `2,048 knots -> 32,768 clamped Akima + F0 queries`
- **Backend**: `agy_bridge` | LLM calls: `10` ({'fast': 2, 'redteam': 3, 'frontier': 5}) | Tokens: `123,938` (in `80,587` / out `43,351`, source={'estimated': 10}) | Wall time: `884.2s`
- **Oracle Test Bank (Zone 1)**: `41` total cases (`16` Red-Team adversarial)

## 1. Headline Ablation Results

| Configuration | Primary (ms) | Throughput (MQueries/s) | Scale (ms) | 4xQuery/1xQuery | vs CPython | vs Single-Shot C `-O3` | SIMD (YMM/ZMM) | Red-Team |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **CPython Reference** | 6.09 | — | 23.91 | 3.93x | 1.0x | — | 0 / 0 | Oracle |
| **Single-Shot LLM -> C `-O3`** (`ss_01`) | 0.541 | 15.1 | 2.273 | 4.20x | 11x | 1.00x | 146 / 0 | Baseline |
| 🏆 **island_avx512_fma** (`rtfix_06`, G3) | 0.020 | 408.2 | 0.073 | 3.63x | 303x | **26.97x** | 17 / 425 | Zone-1 (41 CEs) |
| **island_cache_microarch** (`micro_fix_03`, G1) | 0.046 | 179.8 | 0.183 | 4.01x | 134x | **11.87x** | 103 / 56 | Zone-1 (41 CEs) |

## 2. Candidate Lineage & Design Summaries

- **`ss_01`** (`single_shot` / `single_shot_translator` / `Gemini 4 Neon (Low)` / parent=`None`): **PASS** (0.541 ms) — Faithful standard C translation of the 1970 Akima cubic spline pitch oracle with strict domain/finiteness guards, heap-allocated coefficient tables, binary search (`bisect_right`) segment lookup, Horner evaluation, and `exp2` Hz synthesis for Clang `-O3 -march=native`.
- **`micro_02`** (`island_cache_microarch` / `cache_microarch_architect` / `Claude Opus 5.5 (Medium)` / parent=`ss_01`): **FAIL** (N/A) — No summary provided
- **`micro_fix_03`** (`island_cache_microarch` / `fast_fixer` / `Gemini 4 Neon (Low)` / parent=`micro_02`): **PASS** (0.046 ms) — No summary provided [fixed: Cache-line-aligned AoS cubic segment coefficients with O(1)-amortized ]
- **`algo_04`** (`island_algo_fusion` / `algorithmic_fusion_architect` / `Gemini 4 Neon (Medium)` / parent=`ss_01`): **FAIL** (N/A) — Single-pass AVX-512 validation and monotonicity detection, stack-resident fused AoS Akima construction with in-place slope computation, prefix/interior/suffix split with branchless 1- and 2-segment AVX-512 Horner evaluation, and AVX-512 Estrin degree-8 polynomial `vscalefpd` F0 synthesis.
- **`simd_05`** (`island_avx512_fma` / `avx512_fma_architect` / `Gemini 4 Neon (Medium)` / parent=`ss_01`): **FAIL** (N/A) — Stack-allocated L1-resident SoA Akima spline construction with AVX-512F/VL/DQ vectorized validation, 1-segment broadcast / 2-segment masked-blend / gather-fallback monotone-hinted lookup, and 2x-unrolled 16-wide FMA Horner + degree-8 Estrin `vscalefpd` exp2 F0 synthesis.
- **`rtfix_06`** (`island_avx512_fma` / `post_redteam_repair` / `Gemini 4 Neon (Medium)` / parent=`simd_05`): **PASS** (0.020 ms) — Stack-allocated L1-resident SoA Akima spline construction with AVX-512F/VL/DQ vectorized validation, direct division by `dx` to prevent subnormal reciprocal overflow, 1-segment broadcast / 2-segment masked-blend / gather-fallback monotone-hinted lookup, and 2x-unrolled 16-wide FMA Horner + degree-8 Estrin `vscalefpd` exp2 F0 synthesis.

## 3. Zone 4 Dead-End Ledger

- **`algo_04`** (`island_algo_fusion`): Single-pass AVX-512 validation and monotonicity detection, stack-resident fused AoS Akima construction with in-place slope computation, prefix/interior/suffix split with branchless 1- and 2-segment AVX-512 Horner evaluation, and AVX-512 Estrin degree-8 polynomial `vscalefpd` F0 synthesis. — `BROKEN by Red-Team: Case red_algo_04_5 (Subnormal knot spacing: dx is around 1e-310 (denormal) and dy is also denormal, so slopes are about 1. Checks that the fpclass mask 0x99 doe`
- **`simd_05`** (`island_avx512_fma`): Stack-allocated L1-resident SoA Akima spline construction with AVX-512F/VL/DQ vectorized validation, 1-segment broadcast / 2-segment masked-blend / gather-fallback monotone-hinted lookup, and 2x-unrolled 16-wide FMA Horner + degree-8 Estrin `vscalefpd` exp2 F0 synthesis. — `BROKEN by Red-Team: Case red_algo_04_5 (Subnormal knot spacing: dx is around 1e-310 (denormal) and dy is also denormal, so slopes are about 1. Checks that the fpclass mask 0x99 doe`

## 4. Red-Team Adversarial Counterexamples Promoted to Zone 1

- **`red_algo_04_0`**: n_knots==2 fast path: 8-wide AVX-512 clamp block plus 1-element scalar tail. Queries lie on both sides of [x0,x1] and include -0.0 at x0=0.0 (`expected={out_midi=<buf len=9>, out_f0_hz=<buf len=9>}`)
- **`red_algo_04_1`**: n_knots==3 with constant y: mmax=0 and cutoff=0, so f12>cutoff is false everywhere and the default 0.5*(m[i+3]+m[i]) path is taken. 7 unsort (`expected={out_midi=<buf len=7>, out_f0_hz=<buf len=7>}`)
- **`red_algo_04_2`**: n_knots==9 hits the Pass1 boundary 'i+8<n_knots' (one vector iteration that reads x[8],y[8]; scalar tail is empty). Full-scale alternating + (`expected={out_midi=<buf len=17>, out_f0_hz=<buf len=17>}`)
- **`red_algo_04_3`**: Unit impulse: sharp f12 asymmetry around the spike, and some f12 exactly 0 in the flat region (0/0 guarded by the safe_f12 blend). Monotone  (`expected={out_midi=<buf len=16>, out_f0_hz=<buf len=16>}`)
- **`red_algo_04_4`**: n_knots==8: Pass1 has no vector iteration (8<8 is false), while Pass3/Pass4 run exactly one vector iteration reading dm[2..9]. Plateau-then- (`expected={out_midi=<buf len=9>, out_f0_hz=<buf len=9>}`)
- **`red_algo_04_5`**: Subnormal knot spacing: dx is around 1e-310 (denormal) and dy is also denormal, so slopes are about 1. Checks that the fpclass mask 0x99 doe (`expected={out_midi=<buf len=5>, out_f0_hz=<buf len=5>}`)
- **`red_algo_04_6`**: Large absolute x offset with tiny spacing: catastrophic cancellation in u = tc - x[seg] and dx. Monotone queries cover the vector single-seg (`expected={out_midi=<buf len=9>, out_f0_hz=<buf len=9>}`)
- **`red_algo_04_7`**: n_query==0 with n_knots==17: takes validate_xy_only only (two vector iterations, scalar tail empty, last-element check). Must return 0 witho (`expected={out_midi=<buf len=0>, out_f0_hz=<buf len=0>}`)
- **`red_simd_05_0`**: P0 [verified]: In step 5 the code computes v_inv_dx = 1/dx, and dx = 1e-310 is subnormal. Since dx < 2^-1024 (about 5.56e-309), 1/dx overflo (`expected={out_midi=<buf len=7>, out_f0_hz=<buf len=7>}`)
- **`red_simd_05_1`**: P0 [verified]: A single subnormal-width segment [0, 1e-310] sits among normal segments. c0/c1 of segment 1 are NaN via 0*inf. xq = 0 lands e (`expected={out_midi=<buf len=6>, out_f0_hz=<buf len=6>}`)
- **`red_simd_05_2`**: P0 [verified]: Threshold boundary. dx = 5e-309 < 5.56e-309, so 1/dx = inf and tt = 0*inf = NaN. This catches the reciprocal-multiply replace (`expected={out_midi=<buf len=4>, out_f0_hz=<buf len=4>}`)
- **`red_simd_05_3`**: Control [verified]: dx = 1e-307 is a normal number and 1/dx = 1e307 is finite, so this should match the reference value 57. Paired with the  (`expected={out_midi=<buf len=4>, out_f0_hz=<buf len=4>}`)
- **`red_simd_05_4`**: P0 [verified]: n_seg = 11 >= 8 drives the 8-wide main loop of step 5 (full-vector branch, unmasked _mm512_div_pd(1, dx)). The subnormal segm (`expected={out_midi=<buf len=17>, out_f0_hz=<buf len=17>}`)
- **`red_simd_05_5`**: Control for the n_knots == 2 path [verified]: here mk = dy/dx uses a real division, so a subnormal dx with flat y gives mk = 0. The output s (`expected={out_midi=<buf len=3>, out_f0_hz=<buf len=3>}`)
- **`red_simd_05_6`**: Boundary: n_knots = 9 gives n_seg = 8 exactly, so the step-1 and step-5 tail masks are skipped. n_dm = 11 gives a dm tail of 3, and the step (`expected={out_midi=<buf len=9>, out_f0_hz=<buf len=9>}`)
- **`red_simd_05_7`**: Monotone queries, n_query = 33 = 2*16 + 1. Queries land in the same segment or one step apart, exercising the lookup_vec8 fast path, the seg (`expected={out_midi=<buf len=33>, out_f0_hz=<buf len=33>}`)

## 5. Token Consumption & Efficiency Telemetry

- **Totals**: `123,938` tokens (`prompt=80,587`, `completion=43,351`, `reasoning=0`) | Prompt/Completion Ratio: `1.86x` | Raw Chars: `in=209,758 / out=104,432`
- **Efficiency & Waste**: `Speedup(vs SS) / 10k tokens = 2.18x` | `Speedup(vs Py) / 10k tokens = 24.5x` | `First-Pass Valid = 3/6 (50.0%)` | `Champion Lineage = 54,632 (44.1%)` | `Rework (FastFixer) = 27,212 (22.0%)` | `Wasted (Fail/Err) = 40,509 (32.7%)` | `Red-Team = 27,131 (21.9%, breaks=2/2)`

### Breakdown by Role

| Role | Calls | Prompt Tok | Completion Tok | Total Tok | Share | LLM Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `red_team_breaker` | 2 | 20,985 | 6,146 | **27,131** | 21.9% | 191.2 |
| `post_redteam_repair` | 1 | 11,762 | 9,763 | **21,525** | 17.4% | 101.8 |
| `crossover_architect` | 1 | 16,807 | 0 | **16,807** | 13.6% | 242.9 |
| `microarch_optimizer` | 1 | 14,871 | 0 | **14,871** | 12.0% | 242.9 |
| `avx512_fma_architect` | 1 | 3,644 | 9,802 | **13,446** | 10.8% | 195.7 |
| `algorithmic_fusion_architect` | 1 | 3,592 | 7,288 | **10,880** | 8.8% | 190.5 |
| `cache_microarch_architect` | 1 | 3,554 | 5,277 | **8,831** | 7.1% | 120.4 |
| `fast_fixer` | 1 | 2,366 | 3,321 | **5,687** | 4.6% | 48.3 |
| `single_shot_translator` | 1 | 3,006 | 1,754 | **4,760** | 3.8% | 26.7 |

### Breakdown by Generation & Tier

| Bucket | Calls | Prompt Tok | Completion Tok | Total Tok | Share | LLM Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gen `G0` | 1 | 3,006 | 1,754 | 4,760 | 3.8% | 26.7 |
| Gen `G1` | 6 | 34,141 | 31,834 | 65,975 | 53.2% | 746.1 |
| Gen `G2` | 2 | 31,678 | 0 | 31,678 | 25.6% | 485.8 |
| Gen `G3` | 1 | 11,762 | 9,763 | 21,525 | 17.4% | 101.8 |
| Tier `fast` | 2 | 5,372 | 5,075 | 10,447 | 8.4% | 75.0 |
| Tier `frontier` | 5 | 50,676 | 26,853 | 77,529 | 62.6% | 973.8 |
| Tier `redteam` | 3 | 24,539 | 11,423 | 35,962 | 29.0% | 311.6 |
