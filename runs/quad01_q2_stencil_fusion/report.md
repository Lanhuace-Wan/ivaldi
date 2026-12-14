# LLM Blackboard Swarm Compiler — Q2_SIMD_MEMORY (`q2_stencil_fusion`)

- **Title**: 3-Stage AoS RGB8 -> Luma -> 3x3 Sobel -> Threshold Fusion
- **Workloads**: primary `512x256 RGB8 (393 KB)` | scaling `1024x512 RGB8 (1.5 MB)`
- **Backend**: `agy_bridge` | LLM calls: `10` ({'fast': 3, 'redteam': 3, 'frontier': 4}) | Wall time: `650.9s`
- **Oracle Test Bank (Zone 1)**: `28` total cases (`9` Red-Team adversarial)

## 1. Headline Ablation Results

| Configuration | Primary (ms) | Throughput (MPix/s) | Scale (ms) | 4xPix/1xPix | vs CPython | vs Single-Shot C `-O3` | SIMD (YMM/ZMM) | Red-Team |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **CPython Reference** | 118.23 | — | 513.14 | 4.34x | 1.0x | — | 0 / 0 | Oracle |
| **Single-Shot LLM -> C `-O3`** (`ss_01`) | 0.160 | 821.1 | 0.613 | 3.84x | 741x | 1.00x | 68 / 0 | Baseline |
| 🏆 **crossover** (`xover_07`, G2) | 0.034 | 3897.2 | 0.137 | 4.07x | 3515x | **4.75x** | 26 / 646 | SURVIVED 2 adversarial Red-Team attacks. |
| **island_simd** (`simd_05`, G1) | 0.038 | 3479.7 | 0.137 | 3.64x | 3139x | **4.24x** | 58 / 254 | SURVIVED 7 adversarial Red-Team attacks. |
| **island_fusion** (`fusion_03`, G1) | 0.059 | 2225.2 | 0.184 | 3.13x | 2007x | **2.71x** | 88 / 256 | — |
| **island_tiled** (`tiled_fix_06`, G1) | 0.068 | 1921.4 | 0.300 | 4.39x | 1733x | **2.34x** | 126 / 196 | — |

## 2. Candidate Lineage & Design Summaries

- **`ss_01`** (`single_shot` / `single_shot_translator` / `Gemini-4-Neon-Low` / parent=`None`): **PASS** (0.160 ms) — Direct, faithful scalar C translation of the 3-stage RGB-to-luma, 3x3 Sobel gradient magnitude, and thresholded hash accumulation pipeline using a temporary `uint8_t` grayscale buffer so Clang `-O3 -march=native` provides a clean single-shot baseline.
- **`tiled_02`** (`island_tiled` / `cache_tiling_architect` / `Claude-Opus-5.5-Medium` / parent=`ss_01`): **FAIL** (N/A) — No summary provided
- **`fusion_03`** (`island_fusion` / `memory_fusion_architect` / `Gemini-4-Neon-Medium` / parent=`ss_01`): **PASS** (0.059 ms) — Single-pass streaming 3-row L1-resident rolling ring buffer fusing AVX-512VBMI 64-pixel AoS RGB8-to-luma deinterleaving (`vpermt2b`/`vpermb` + exact `uint16_t` arithmetic) with 32-pixel AVX-512BW 3x3 Sobel and branchless masked 64-bit additive-progression hash accumulation.
- **`tiled_fix_04`** (`island_tiled` / `fast_fixer` / `Gemini-4-Neon-Low` / parent=`tiled_02`): **FAIL** (N/A) — No summary provided [fixed: Fused 3-row L1-resident ring-buffer RGB-to-luma and 3x3 Sobel stencil ]
- **`simd_05`** (`island_simd` / `avx512_simd_architect` / `Gemini-4-Neon-Medium` / parent=`ss_01`): **PASS** (0.038 ms) — Fused L1D-resident 3-row ring-buffer pipeline using AVX-512VBMI (`vpermt2b`) 64-pixel AoS RGB8->Luma de-interleaving with `vpmaddubsw`/`vpmullw` exact uint16 arithmetic, 32-wide AVX-512BW 16-bit Sobel with zero-padded masked tail, and branchless AVX-512F 64-bit masked hash accumulation.
- **`tiled_fix_06`** (`island_tiled` / `fast_fixer` / `Gemini-4-Neon-Low` / parent=`tiled_fix_04`): **PASS** (0.068 ms) — No summary provided [fixed: Fused 3-row L1-resident ring-buffer RGB-to-luma (AVX-512 VBMI permutex]
- **`xover_07`** (`crossover` / `crossover_architect` / `Gemini-4-Neon-Medium` / parent=`simd_05`): **PASS** (0.034 ms) — Single-pass fully fused AVX-512VBMI/BW pipeline that feeds 16-bit `vpermt2b`/`vpmaddubsw`/`vpmullw` luma vectors directly in-register into separable horizontal Sobel (`vpermt2w`) and a 2-row 64-byte-aligned L1D-resident `(diff, sum)` ring buffer, cutting Port 5 shuffle/zero-extend ops from 11 to 4 and L1D loads from 9.5 to 4.5 per 32 pixels while retaining branchless masked 64-bit hash accumulation.

## 4. Red-Team Adversarial Counterexamples Promoted to Zone 1

- **`red_simd_05_0`**: Degenerate empty image (width=0,height=0). The NULL-rgb check is skipped, so the guard must return 0 with count=0 and hash=0. Code path veri (`expected={'count': 0, 'hash': 0}`)
- **`red_simd_05_1`**: width>0 but height=0 (zero-byte buffer). Must not dereference rgb. Expected return 0, count=0, hash=0. (`expected={'count': 0, 'hash': 0}`)
- **`red_simd_05_2`**: width=2 < 3 with height=5: early-exit path. Expected count=0, hash=0, and no buffer reads. (`expected={'count': 0, 'hash': 0}`)
- **`red_simd_05_4`**: True max Sobel magnitude. Note: |gx|+|gy| <= 1530, not 2040, because max(|gx+gy|,|gx-gy|) <= 6*255. The L-shaped corner gives mag=1530. thre (`expected={'count': 1, 'hash': 1663341875487336851}`)
- **`red_simd_05_5`**: Same max-magnitude corner with thresh=1531, one above the true max. Expected count=0, hash=0. Checks for an off-by-one in signed cmpge_epi16 (`expected={'count': 0, 'hash': 0}`)
- **`red_simd_05_6`**: thresh=2041 > 2040 triggers the early-return shortcut. Expected count=0, hash=0. The shortcut is semantically safe since max mag is 1530. (`expected={'count': 0, 'hash': 0}`)
- **`red_simd_05_7`**: Pure-green columns isolate the 150*G term (as signed int8, 150 would be -106). The code uses mullo_epi16 on zero-extended G, so Y(0,255,0)=3 (`expected={'count': 1, 'hash': 1663341875487338045}`)
- **`red_xover_07_1`**: Zero width with nonzero height: rgb may be empty; must hit the degenerate early exit without reading the buffer (`expected={'count': 0, 'hash': 0}`)
- **`red_xover_07_3`**: height=2 < 3: degenerate early exit with an all-white buffer (`expected={'count': 0, 'hash': 0}`)
