# LLM Blackboard Swarm Compiler — Q4_MICROKERNEL (`q4_morton_box`)

- **Title**: 64-bit Morton Z-Order Decode + 2D Box Filter + Popcount Micro-Kernel
- **Workloads**: primary `N=200k uint64 codes` | scaling `N=800k uint64 codes`
- **Backend**: `agy_bridge` | LLM calls: `9` ({'fast': 2, 'redteam': 3, 'frontier': 4}) | Wall time: `506.5s`
- **Oracle Test Bank (Zone 1)**: `33` total cases (`15` Red-Team adversarial)

## 1. Headline Ablation Results

| Configuration | Primary (ms) | Throughput (MKeys/s) | Scale (ms) | 4xN/1xN | vs CPython | vs Single-Shot C `-O3` | SIMD (YMM/ZMM) | Red-Team |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **CPython Reference** | 1891.89 | — | 7567.57 | 4.00x | 1.0x | — | 0 / 0 | Oracle |
| **Single-Shot LLM -> C `-O3`** (`ss_01`) | 2.715 | 73.7 | 12.991 | 4.79x | 697x | 1.00x | 82 / 0 | Baseline |
| 🏆 **island_avx512** (`refine_06`, G2) | 0.042 | 4803.1 | 0.593 | 14.25x | 45435x | **65.20x** | 2 / 83 | SURVIVED 8 adversarial Red-Team attacks. |
| **island_avx512** (`avx512_04`, G1) | 0.045 | 4460.9 | 0.303 | 6.76x | 42198x | **60.55x** | 50 / 43 | SURVIVED 7 adversarial Red-Team attacks. |
| **island_morton_hybrid** (`hybrid_fix_05`, G1) | 0.075 | 2668.7 | 0.430 | 5.74x | 25244x | **36.23x** | 2 / 36 | — |
| **island_bmi2** (`bmi2_03`, G1) | 0.380 | 526.3 | 2.454 | 6.46x | 4978x | **7.14x** | 0 / 0 | — |

## 2. Candidate Lineage & Design Summaries

- **`ss_01`** (`single_shot` / `single_shot_translator` / `Gemini-4-Neon-Low` / parent=`None`): **PASS** (2.715 ms) — Straightforward scalar C translation of the Python reference using a 32-iteration bit-extraction loop, unsigned range checks, and `__builtin_popcount`, relying on Clang `-O3 -march=native` for automatic optimization.
- **`hybrid_02`** (`island_morton_hybrid` / `microarch_hybrid_architect` / `Claude-Opus-5.5-Medium` / parent=`ss_01`): **FAIL** (N/A) — No summary provided
- **`bmi2_03`** (`island_bmi2` / `isa_bmi2_specialist` / `Gemini-4-Neon-Medium` / parent=`ss_01`): **PASS** (0.380 ms) — 4x-unrolled branchless BMI2 `_pext_u64` Morton decoder with overflow-safe 64-bit unsigned range masking, paired 64-bit `popcnt` packing (halving Port-1 `popcnt` uops), and deferred `MIX_CONST` hash factorization.
- **`avx512_04`** (`island_avx512` / `avx512_bitmagic_architect` / `Gemini-4-Neon-Medium` / parent=`ss_01`): **PASS** (0.045 ms) — Zero-decode AVX-512F + VPOPCNTDQ Morton box kernel that maps 2D bounds into interleaved 64-bit space via `_pdep_u64` for order-preserving unsigned range checks, computes `popcount(x ^ y)` directly via `vpternlogq` + `vpopcntq`, and accumulates index hashes with a 256-byte lane-sum LUT in a 2x-unrolled branchless loop.
- **`hybrid_fix_05`** (`island_morton_hybrid` / `fast_fixer` / `Gemini-4-Neon-Low` / parent=`hybrid_02`): **PASS** (0.075 ms) — No summary provided [fixed: AVX-512 8-wide bit-interleaved Morton range filtering using BMI2 `_pde]
- **`refine_06`** (`island_avx512` / `microarch_optimizer` / `Gemini-4-Neon-Medium` / parent=`avx512_04`): **PASS** (0.042 ms) — 4x-unrolled (32-wide) AVX-512F + VPOPCNTDQ Morton box kernel that halves Port-5 `vpopcntq` and Port-0 `vpsrlq` pressure by bit-packing paired `x^y` masks into disjoint even/odd lanes via merge-masked `vpternlogq`, eliminates inner-loop `imul` and scalar `popcnt` via Abel-summation prefix counting and a 2 KB bit-packed `(count<<10)|lane_sum` LUT, and suppresses dead YMM tail auto-vectorization.

## 4. Red-Team Adversarial Counterexamples Promoted to Zone 1

- **`red_avx512_04_0`**: Inverted x box (x_min=1 > x_max=0) with codes that fall inside the y range. The contract requires count=0, hash=0, return 0. An unguarded ra (`expected={'count': 0, 'hash': 0}`)
- **`red_avx512_04_1`**: Inverted y box straddling the sign bit (y_min=0x80000000 > y_max=0x7FFFFFFF). n=9 also exercises the vector-cleanup path plus the scalar tai (`expected={'count': 0, 'hash': 0}`)
- **`red_avx512_04_3`**: n=1, full uint32 box, code=all ones (x=y=0xFFFFFFFF). The x_span+1 wrap must not cause a miss. Expected count=1, hash=1*K+0. (`expected={'count': 1, 'hash': 11400714819323198485}`)
- **`red_avx512_04_4`**: Full uint32 box with n=17 (16-wide main loop plus a 1-element tail), mixing high-bit and extreme codes. Every element must match. (`expected={'count': 17, 'hash': 10315424427751516495}`)
- **`red_avx512_04_5`**: High-bit x box [0x80000000, 0xFFFFFFFF] and y box [0, 0x7FFFFFFF], n=9. A signed compare would misjudge these. Expected matches at indices 0 (`expected={'count': 3, 'hash': 7681369315911520573}`)
- **`red_avx512_04_6`**: n=8 sign-boundary y box [0x7FFFFFFF, 0x80000000] with full x. Exercises the vector-cleanup path only. Expected matches at indices 0, 1, 5 an (`expected={'count': 4, 'hash': 16390740445785211248}`)
- **`red_avx512_04_7`**: Even/odd bit swap detector. Box is x=[1,1], y=[0,0]. Code 1 means x=1,y=0 and should match; code 2 means x=0,y=1 and should not. Only index  (`expected={'count': 1, 'hash': 11400714819323198486}`)
- **`red_refine_06_0`**: Inverted x box (x_min > x_max) must return count=0, hash=0, even though every code would otherwise match. Guards against the unsigned range  (`expected={'count': 0, 'hash': 0}`)
- **`red_refine_06_1`**: Inverted y box at the extremes (y_min=0xFFFFFFFF > y_max=0) with a full x range. Must return an empty result. (`expected={'count': 0, 'hash': 0}`)
- **`red_refine_06_2`**: n=0 combined with an inverted box. Must return 0 with count=0 and hash=0. (`expected={'count': 0, 'hash': 0}`)
- **`red_refine_06_3`**: Full uint32 range on both axes. The span equals 0xFFFFFFFF, so a naive span+1 would wrap to 0. n=33 covers one 32-wide block plus a 1-elemen (`expected={'count': 33, 'hash': 13227564136809491337}`)
- **`red_refine_06_4`**: High-bit x half [0x80000000, 0xFFFFFFFF]. A signed comparison would misclassify x >= 0x80000000. Expected matches: 0xFFFF.., 0x5555.., 0x400 (`expected={'count': 4, 'hash': 4990025626462012764}`)
- **`red_refine_06_5`**: High-bit y half [0x80000000, 0xFFFFFFFF]. Tests odd-bit masking and the unsigned compare on y. Expected matches: 0xFFFF.., 0xAAAA.., 0x8000. (`expected={'count': 5, 'hash': 1270680123050334788}`)
- **`red_refine_06_6`**: Box straddling the sign bit (x in [0x7FFFFFFF, 0x80000000]). Only x=0x7FFFFFFF and x=0x80000000 match, which is exactly where a signed compa (`expected={'count': 5, 'hash': 18054082321272548856}`)
- **`red_refine_06_7`**: Even/odd bit swap detector. code=1 means x=1,y=0 (match). code=2 means x=0,y=1 (no match). code=3 means x=1,y=1 (no match). n=1 checks that  (`expected={'count': 1, 'hash': 11400714819323198486}`)
