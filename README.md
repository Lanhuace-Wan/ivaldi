# Ivaldi

> *Named after the Norse **Sons of Ívaldi** — the legendary collective of master-smiths who forged Gungnir in a mythic crafting tournament.*

A general-purpose, **High-to-Low LLM-orchestrated superoptimizing compiler** built around a **4-Zone Blackboard**, **multi-island evolutionary specialists**, **deterministic Clang/LLVM + UBSan + memory-canary + `llvm-objdump` verification**, and **mandatory white-box Red-Team adversarial auditing**.

Given high-level Python reference logic + a declarative typed contract (`JSON`), the compiler synthesizes, verifies, profiles, and evolves specialized C + SIMD (AVX2 / AVX-512 / FMA / BMI2) kernels, and exports static libraries (`.a`), C headers (`.h`), and Rust `extern "C"` FFI bindings (`_ffi.rs`).

## Architecture Highlights

- **Universal Declarative Compiler (`compile_kernel.py` + `compiler_swarm/ir_contract.py`)**:
  - Supports arbitrary typed scalars & buffers (`i8..u64`, `f32`, `f64`, `in`/`out`/`inout`).
  - **Zero-boilerplate Auto-Fuzzer (`auto_fuzzer.py`)**: Automatically generates SIMD tail lengths (`0, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129`), numeric pathologies (silence, impulse, `±1.0`, subnormals `1e-38`, integer min/max, high bytes), and `-1` DEOPT contract guard violations.
  - **64-Byte Pre/Post Memory Canaries**: Catches single-byte SIMD buffer underflows/overflows even without ASan.
  - **Exact & Floating-Point Verification Gates (`float_metrics.py`)**: Supports bit-exact verification as well as acoustic/DSP float gates (`all_finite`, `max_abs_err`, `max_rel_err`, `rmse`, `pearson_corr`), plus `ieee_strict` (`-fno-fast-math`) vs `fma_fast` compile profiles.
  - **Declarative Domain Constraints (`domain_constraints.py`)**: Supports buffer element bounds (`elem_min`, `elem_max`, `require_finite`, `monotonic`, `min_step`, `domain_check: "precondition" | "deopt"`) and AST-whitelisted cross-parameter relational invariants (`domain_constraints`), paired with out-of-domain memory safety fuzzing and zero-side-effect `-1` DEOPT assertions.
  - **Cross-Device Multi-ISA Portable Archives & Zero-LLM Lockfiles (`portability.py`)**: Packages machine-code-audited `generic` (`x86-64` SSE2 / `aarch64`), `x86-64-v3` (`AVX2+FMA+BMI2`), and `x86-64-v4` (`AVX-512F/BW/CD/DQ/VL`) objects with a `.bss`-free inline `cpuid + xgetbv` runtime dispatcher into bit-for-bit reproducible `lib<symbol>.a` archives (`llvm-ar rcsD`), plus `ivaldi.lock.json` for 100% zero-LLM offline rebuilds and multi-tier verification (`--build-lock`).
  - **Token-Efficient Swarm Search (`scheduler.py`, `token_telemetry.py`)**: Features backward-edge hot-loop ASM extraction, CRLF-safe unique-match `SEARCH/REPLACE` localized repair patches, fail-closed Red-Team `code_sha256` deduplication, incremental Zone-1 verification, and configurable `--token-budget balanced|frugal|max`.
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

Full summary & lineage: [`runs/quad_suite_summary.md`](runs/quad_suite_summary.md) | 6-tier Melos DSP benchmark & token report: [`runs/melos01_benchmark_and_token_report.md`](runs/melos01_benchmark_and_token_report.md) | 6-Seat LLM Council Roadmap & Architecture Verdict: [`docs/ROADMAP_COUNCIL.md`](docs/ROADMAP_COUNCIL.md).

## Quick Start

```powershell
# 1. Compile a declarative kernel spec and export a cross-device multi-ISA static lib + Rust FFI + ivaldi.lock.json
python compile_kernel.py --spec specs/fir_conv_dsp.json --export-static

# 2. Rebuild & verify every ISA tier offline in 100% Zero-LLM deterministic mode from a lockfile
python compile_kernel.py --build-lock bundles/melos_portable/melos_akima_pitch/ivaldi.lock.json

# 3. List built-in 4-quadrant ablation benchmarks
python run_experiment.py --list

# 4. Run multiple benchmarks with parallel LLM calls & serialized low-priority local CPU evaluation
python run_experiment.py --benchmark q2_stencil_fusion,q3_rule_pipeline,q4_morton_box --parallel --token-budget balanced

# 5. Build & live-link all 5 Melos lockfile bundles from Rust via zero-dependency `crates/ivaldi-build`
cargo test --manifest-path crates/ivaldi-build/Cargo.toml
cargo test --manifest-path crates/ivaldi-smoke-test/Cargo.toml --release
```

## Zero-Binary Rust Integration (`crates/ivaldi-build`)

Downstream Rust workspaces can vendor **only plain-text `ivaldi.lock.json` bundles** (zero `.a`/`.lib` binaries committed, zero Python or LLM API keys required during `cargo build`) and compile target-matched multi-ISA archives directly in `build.rs`:

```rust
fn main() {
    ivaldi_build::build_lock_bundle(
        std::path::Path::new("bundles/melos_akima_pitch/ivaldi.lock.json"),
        ivaldi_build::BuildOptions::default(),
    )
    .expect("failed to build Ivaldi lockfile bundle");
}
```

Verified across Linux (`x86_64`, `aarch64`), macOS (`arm64` Apple Silicon, `x86_64` via Apple Clang + deterministic `libtool -static -D`), and Windows (`msvc` & `gnu`) in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## LLM Backend Configuration

- Set `OPENAI_API_KEY` (with optional `OPENAI_BASE_URL`, `SWARM_FAST_MODEL`, `SWARM_FRONTIER_MODEL`) or `GEMINI_API_KEY`, or use the Antigravity bridge backend (`--backend auto`).
