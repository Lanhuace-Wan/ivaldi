# Ivaldi

> *Named after the Norse **Sons of Ívaldi** — the legendary collective of master-smiths who forged Gungnir in a mythic crafting tournament.*

A general-purpose, **High-to-Low LLM-orchestrated superoptimizing compiler** built around a **4-Zone Blackboard**, **multi-island evolutionary specialists**, **deterministic Clang/LLVM + UBSan + memory-canary + `llvm-objdump` verification**, and **mandatory white-box Red-Team adversarial auditing**.

Given high-level Python reference logic + a declarative typed contract (`JSON`), the compiler synthesizes, verifies, profiles, and evolves specialized C + SIMD (AVX2 / AVX-512 / FMA / BMI2) kernels, and exports static libraries (`.a`), C headers (`.h`), and Rust `extern "C"` FFI bindings (`_ffi.rs`).

## Architecture Highlights

- **Universal Declarative Compiler (`compile_kernel.py` + `compiler_swarm/ir_contract.py`)**:
  - Supports arbitrary typed scalars & buffers (`i8..u64`, `f32`, `f64`, `in`/`out`/`inout`).
  - **Zero-boilerplate Auto-Fuzzer (`auto_fuzzer.py`)**: Automatically generates SIMD tail lengths (`0, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129`), numeric pathologies (silence, impulse, `±1.0`, subnormals `1e-38`, integer min/max, high bytes), and `-1` DEOPT contract guard violations.
  - **64-Byte Pre/Post Memory Canaries**: Catches single-byte SIMD buffer underflows/overflows even without ASan.
  - **Exact & Floating-Point Verification Gates (`float_metrics.py`)**: Supports bit-exact verification as well as acoustic/DSP float gates (`all_finite`, `max_abs_err`, `rmse`, `pearson_corr`), plus `ieee_strict` (`-fno-fast-math`) vs `fma_fast` (`-mfma -fno-math-errno`) compile profiles.
  - **Static Archive & Rust FFI Export**: Outputs `lib<symbol>.a`, `<symbol>.h`, and `<symbol>_ffi.rs` ready for direct linking into C/C++ or Cargo projects.
- **4-Zone Blackboard + Multi-Island Swarm (`blackboard.py`, `scheduler.py`)**:
  - **Zone 1**: Frozen contract & permanent adversarial counterexample bank (seeded + white-box Red-Team).
  - **Zone 2**: Candidate DAG with design cards, multi-scale latency, Clang `-Rpass` vectorization remarks, and `llvm-objdump` YMM/ZMM/branch telemetry.
  - **Zone 3**: Automatic bottleneck diagnostics routing fast repair vs algorithmic lifting vs SIMD/micro-arch refinement & cross-island crossover.
  - **Zone 4**: Dead-end ledger preventing repeated failures.
- **CPU-Isolated Parallel Evaluation**: Runs multiple benchmarks' LLM calls concurrently while serializing local Clang/worker evaluations behind `CPU_EVAL_LOCK` at low OS priority (`BELOW_NORMAL`).

## Verified 4-Quadrant Ablation Results (Intel i5-1140G7 Tiger Lake · Clang 23.1.3)

| Quadrant | Benchmark | CPython | Single-Shot C `-O3` | Swarm Champion | Speedup vs Single-Shot C `-O3` | Speedup vs CPython |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Q1 Algorithmic Lifting** | `q1_approx_match` | 2850.40 ms | 9.925 ms | **0.195 ms** (`978 MB/s`) | **50.90x** (`M64`: **165.5x**) | **14,617x** |
| **Q2 Memory & SIMD Fusion** | `q2_stencil_fusion` | 118.23 ms | 0.160 ms | **0.034 ms** (`3.90 GPix/s`) | **4.75x** | **3,515x** |
| **Q3 Pipeline De-abstraction** | `q3_rule_pipeline` | 52.92 ms | 1.461 ms | **0.183 ms** (`1.09 GEv/s`) | **7.99x** | **290x** |
| **Q4 Micro-Kernel ISA** | `q4_morton_box` | 1891.89 ms | 2.715 ms | **0.042 ms** (`4.80 GKeys/s`) | **65.20x** | **45,435x** |

Full summary & lineage: [`runs/quad_suite_summary.md`](runs/quad_suite_summary.md).

## Quick Start

```powershell
# 1. Compile any declarative kernel spec (example: f32 audio/DSP FIR filter) and export static lib + Rust FFI
python compile_kernel.py --spec specs/fir_conv_dsp.json --export-static

# 2. List built-in 4-quadrant ablation benchmarks
python run_experiment.py --list

# 3. Run multiple benchmarks with parallel LLM calls & serialized low-priority local CPU evaluation
python run_experiment.py --benchmark q2_stencil_fusion,q3_rule_pipeline,q4_morton_box --parallel
```

## LLM Backend Configuration

- Set `OPENAI_API_KEY` (with optional `OPENAI_BASE_URL`, `SWARM_FAST_MODEL`, `SWARM_FRONTIER_MODEL`) or `GEMINI_API_KEY`, or use the Antigravity bridge backend (`--backend auto`).
