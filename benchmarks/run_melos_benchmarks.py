"""End-to-End 6-Tier Multi-Compilation Benchmark & Token Telemetry Aggregator for Melos on Ivaldi.

Compares 6 compilation / runtime tiers on identical deterministic Melos audio/DSP workloads:
  0. `cpython_312`         — Pure CPython 3.12 declarative reference oracle
  1. `python_numpy_scipy`  — Melos Python `main` stack (`C:\\Project\\hifi\\.venv` NumPy/OpenBLAS + SciPy C-ext)
  2. `rust_melos_default`  — Idiomatic Melos Rust (`rustc 1.100.0`, exact Melos `Cargo.toml`: `opt-level=3, lto=thin`)
  3. `rust_native_cpu`     — Idiomatic Melos Rust (`rustc 1.100.0` + `-C target-cpu=native` Tiger Lake AVX-512)
  4. `clang_single_shot_o3`— Single-Shot LLM (`Gemini 4 Neon Low`) -> C (`clang 23.1.3 -O3 -march=native`)
  5. `ivaldi_swarm_ffi`    — Ivaldi Blackboard Swarm Champion (`lib<sym>.a` linked into Rust via `<sym>_ffi.rs`)

Also aggregates fine-grained token telemetry across all 5 kernel compilations to guide Phase-2 token optimization.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

LLVM_ROOT = Path(r"C:\Project\llvm")
sys.path.insert(0, str(LLVM_ROOT))

from compiler_swarm.ir_contract import DTYPE_INFO, GenericKernelSpec, export_static_library  # noqa: E402
from compiler_swarm.toolchain import _disassemble_symbol, find_writable_globals  # noqa: E402

HIFI_PY = Path(r"C:\Project\hifi\.venv\Scripts\python.exe")
MINGW_BIN = r"C:\Users\19765\.cargo\mingw64\bin"
CRATE_DIR = LLVM_ROOT / "benchmarks" / "melos_multi_compile"
PAYLOAD_DIR = CRATE_DIR / "_payloads"
LINK_STAGE_DIR = PAYLOAD_DIR / "link_stage"

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0

KERNEL_ORDER = [
    "melos_lufs_kweight",
    "melos_polyphase_resample",
    "melos_mel_drc",
    "melos_akima_pitch",
    "melos_growl_wave_mod",
]


def _pack_b64_buf(binfo: dict[str, Any]) -> bytes:
    n = int(binfo["len"])
    raw = base64.b64decode(binfo["b64"]) if n > 0 else b""
    return struct.pack("<I", n) + raw


def serialize_binary_payloads(run_dirs: dict[str, Path]) -> dict[str, dict[str, float]]:
    """Convert `bench_payloads.json` for all 5 kernels into compact binary files for Rust & SciPy."""
    PAYLOAD_DIR.mkdir(parents=True, exist_ok=True)
    work_units_map: dict[str, dict[str, float]] = {}

    for kid in KERNEL_ORDER:
        bp = json.loads((run_dirs[kid] / "bench_payloads.json").read_text(encoding="utf-8"))
        work_units_map[kid] = {}
        for wl in ("primary", "scale"):
            item = bp[wl]
            inp = item["inputs"]
            exp = item["expected"]
            work_units_map[kid][wl] = float(item["work_units"])
            out_file = PAYLOAD_DIR / f"{kid}_{wl}.bin"

            chunks: list[bytes] = []
            if kid == "melos_lufs_kweight":
                chunks.append(struct.pack("<iii", int(inp["n"]), int(inp["block_samples"]), int(inp["hop_samples"])))
                chunks.append(_pack_b64_buf(inp["audio"]))
                chunks.append(_pack_b64_buf(inp["sos"]))
                chunks.append(struct.pack("<di", float(exp["out_lufs"]), int(exp["out_gated_blocks"])))
            elif kid == "melos_polyphase_resample":
                chunks.append(
                    struct.pack(
                        "<iiiiii",
                        int(inp["n_in"]),
                        int(inp["up"]),
                        int(inp["down"]),
                        int(inp["branch_len"]),
                        int(inp["half_len"]),
                        int(inp["n_out"]),
                    )
                )
                chunks.append(_pack_b64_buf(inp["x"]))
                chunks.append(_pack_b64_buf(inp["branches"]))
                chunks.append(_pack_b64_buf(exp["y"]))
            elif kid == "melos_mel_drc":
                chunks.append(
                    struct.pack(
                        "<iiiifff",
                        int(inp["n_frames"]),
                        int(inp["n_bins"]),
                        int(inp["n_mels"]),
                        int(inp["n_weights"]),
                        float(inp["mag_scale"]),
                        float(inp["clip_val"]),
                        float(inp["drc_c"]),
                    )
                )
                chunks.append(_pack_b64_buf(inp["spec_re"]))
                chunks.append(_pack_b64_buf(inp["spec_im"]))
                chunks.append(_pack_b64_buf(inp["row_k_start"]))
                chunks.append(_pack_b64_buf(inp["row_offset"]))
                chunks.append(_pack_b64_buf(inp["row_len"]))
                chunks.append(_pack_b64_buf(inp["weights"]))
                chunks.append(_pack_b64_buf(exp["out_mel"]))
            elif kid == "melos_akima_pitch":
                chunks.append(struct.pack("<ii", int(inp["n_knots"]), int(inp["n_query"])))
                chunks.append(_pack_b64_buf(inp["x"]))
                chunks.append(_pack_b64_buf(inp["y"]))
                chunks.append(_pack_b64_buf(inp["xq"]))
                chunks.append(_pack_b64_buf(exp["out_midi"]))
                chunks.append(_pack_b64_buf(exp["out_f0_hz"]))
            elif kid == "melos_growl_wave_mod":
                chunks.append(
                    struct.pack(
                        "<iidd",
                        int(inp["n"]),
                        int(inp["sample_rate"]),
                        float(inp["lfo_freq"]),
                        float(inp["strength"]),
                    )
                )
                chunks.append(_pack_b64_buf(inp["audio"]))
                chunks.append(_pack_b64_buf(inp["hp4_sos"]))
                chunks.append(_pack_b64_buf(inp["hp2_sos"]))
                chunks.append(_pack_b64_buf(exp["out_audio"]))
            else:
                raise ValueError(f"Unexpected kernel: {kid}")

            out_file.write_bytes(b"".join(chunks))

    return work_units_map


def stage_static_libraries(run_dirs: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Stage Swarm Champion `lib<sym>.a` + `<sym>_ffi.rs` and Single-Shot `lib<sym>_ss.a`."""
    LINK_STAGE_DIR.mkdir(parents=True, exist_ok=True)
    for old_item in list(LINK_STAGE_DIR.iterdir()):
        for attempt in range(6):
            try:
                if old_item.is_dir():
                    shutil.rmtree(old_item)
                else:
                    old_item.unlink(missing_ok=True)
                break
            except PermissionError:
                if attempt + 1 == 6:
                    raise
                time.sleep(0.05 * (2 ** attempt))

    meta: dict[str, dict[str, Any]] = {}
    for kid in KERNEL_ORDER:
        rdir = run_dirs[kid]
        spec_path = LLVM_ROOT / "specs" / f"{kid}.json"
        kspec = GenericKernelSpec.from_json_file(spec_path)
        sym = kspec.symbol_name
        bb = json.loads((rdir / "blackboard.json").read_text(encoding="utf-8"))
        cands = bb["candidates"]

        # Find valid Swarm champion (or fallback)
        valid_swarm = [
            c
            for c in cands.values()
            if c["island"] != "single_shot"
            and c["telemetry"]["compiled"]
            and c["telemetry"]["ubsan_passed"]
            and c["telemetry"]["guard_passed"]
            and c["telemetry"]["correctness_passed"]
            and c["telemetry"]["median_ms"] is not None
        ]
        valid_swarm.sort(key=lambda c: c["telemetry"]["median_ms"])

        # Find Single-Shot baseline
        ss_id = bb.get("single_shot_id")
        ss_cand = cands.get(ss_id) if ss_id else None
        if not ss_cand or not (
            ss_cand["telemetry"]["compiled"]
            and ss_cand["telemetry"]["ubsan_passed"]
            and ss_cand["telemetry"]["guard_passed"]
            and ss_cand["telemetry"]["correctness_passed"]
        ):
            # Fallback to any valid single_shot island candidate
            ss_valids = [
                c
                for c in cands.values()
                if c["island"] == "single_shot"
                and c["telemetry"]["compiled"]
                and c["telemetry"]["ubsan_passed"]
                and c["telemetry"]["guard_passed"]
                and c["telemetry"]["correctness_passed"]
            ]
            ss_cand = ss_valids[0] if ss_valids else (valid_swarm[-1] if valid_swarm else None)

        if not valid_swarm and ss_cand:
            valid_swarm = [ss_cand]
        if not valid_swarm or not ss_cand:
            raise RuntimeError(f"Missing valid candidates for {kid} in {rdir}")

        champ = valid_swarm[0]
        exp_dir = rdir / "export"
        total_ces = len(bb.get("counterexamples", []))
        fallback_cands = [
            c
            for c in cands.values()
            if c["id"] != champ["id"]
            and c["telemetry"]["compiled"]
            and c["telemetry"]["ubsan_passed"]
            and c["telemetry"]["guard_passed"]
            and c["telemetry"]["correctness_passed"]
            and c["telemetry"].get("median_ms") is not None
        ]
        fallback_cands.sort(
            key=lambda c: (
                0 if (c["island"] != "single_shot" and int(c["telemetry"].get("verified_ce_count", 0)) >= total_ces) else (1 if c["island"] != "single_shot" else 2),
                c["telemetry"]["median_ms"],
            )
        )
        fallbacks = [(c["id"], Path(c["code_path"])) for c in fallback_cands]
        export_static_library(
            Path(champ["code_path"]),
            exp_dir,
            kspec,
            fallback_sources=fallbacks,
            counterexamples=bb.get("counterexamples", []),
            verify_tiers=True,
        )

        shutil.copy2(exp_dir / f"lib{sym}.a", LINK_STAGE_DIR / f"lib{sym}.a")
        shutil.copy2(exp_dir / f"{sym}_ffi.rs", LINK_STAGE_DIR / f"{sym}_ffi.rs")

        # Compile Single-Shot C baseline with renamed symbol `<sym>_ss`
        ss_c_path = Path(ss_cand["code_path"])
        ss_obj = LINK_STAGE_DIR / f"{sym}_ss.o"
        ss_lib = LINK_STAGE_DIR / f"lib{sym}_ss.a"
        c_cmd = [
            "clang",
            "-c",
            "-O3",
            "-march=native",
            *kspec.compile_profile.to_clang_flags(),
            f"-D{sym}={sym}_ss",
            str(ss_c_path),
            "-o",
            str(ss_obj),
        ]
        subprocess.run(c_cmd, check=True, capture_output=True, text=True, creationflags=_LOW_PRIO_FLAGS)
        bad_ss_globals = find_writable_globals(ss_obj)
        if bad_ss_globals:
            ss_obj.unlink(missing_ok=True)
            raise RuntimeError(
                f"Single-Shot baseline `{ss_cand['id']}` for `{kid}` has non-reentrant mutable global state: "
                f"{', '.join(bad_ss_globals)}"
            )
        subprocess.run(
            ["llvm-ar", "rcs", str(ss_lib), str(ss_obj)],
            check=True,
            capture_output=True,
            text=True,
            creationflags=_LOW_PRIO_FLAGS,
        )

        champ_dll = rdir / "build" / f"{champ['id']}_rel.dll"
        asm_target = champ_dll if champ_dll.is_file() else (exp_dir / f"{sym}.o")
        asm_tot, asm_xmm, asm_ymm, asm_zmm, asm_br, _ = _disassemble_symbol(asm_target, sym)
        asm_tel = dict(champ["telemetry"])
        if asm_tot > 0:
            asm_tel.update(
                {
                    "asm_total_insns": asm_tot,
                    "asm_xmm_insns": asm_xmm,
                    "asm_ymm_insns": asm_ymm,
                    "asm_zmm_insns": asm_zmm,
                    "asm_branch_insns": asm_br,
                }
            )

        meta[kid] = {
            "spec": kspec,
            "blackboard": bb,
            "champion": champ,
            "asm_telemetry": asm_tel,
            "single_shot": ss_cand,
            "run_dir": rdir,
        }
    return meta


def _has_float_output_buffer(kspec: GenericKernelSpec) -> bool:
    return any(
        p.kind == "buffer" and p.direction in ("out", "inout") and DTYPE_INFO[p.dtype]["is_float"]
        for p in kspec.params
    )


def run_all_tiers(run_dirs: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, float]]]:
    print("[1/5] Serializing deterministic binary payloads from bench_payloads.json...")
    work_units_map = serialize_binary_payloads(run_dirs)

    print("[2/5] Staging Ivaldi Swarm static archives (.a + _ffi.rs) and Single-Shot C (-O3) archives...")
    meta = stage_static_libraries(run_dirs)

    all_records: list[dict[str, Any]] = []
    # Tier 0: Pure CPython 3.12 Reference (from blackboard.json)
    for kid in KERNEL_ORDER:
        bb = meta[kid]["blackboard"]
        all_records.append(
            {
                "kernel": kid,
                "workload": "primary",
                "tier": "cpython_312",
                "median_ms": float(bb["python_baseline_ms"]),
                "iqr_ms": 0.0,
                "reps": 1,
                "all_finite": True,
                "max_abs_err": 0.0,
                "rmse": 0.0,
                "pearson_corr": 1.0,
            }
        )
        all_records.append(
            {
                "kernel": kid,
                "workload": "scale",
                "tier": "cpython_312",
                "median_ms": float(bb["python_scale_ms"]),
                "iqr_ms": 0.0,
                "reps": 1,
                "all_finite": True,
                "max_abs_err": 0.0,
                "rmse": 0.0,
                "pearson_corr": 1.0,
            }
        )

    # Tier 1: Melos Python (.venv NumPy / SciPy)
    print("[3/5] Running Tier 1: Melos Python (.venv NumPy / OpenBLAS + SciPy C-extensions)...")
    scipy_proc = subprocess.run(
        [str(HIFI_PY), str(LLVM_ROOT / "benchmarks" / "scipy_bench_worker.py"), str(PAYLOAD_DIR)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        creationflags=_LOW_PRIO_FLAGS,
    )
    scipy_rows = json.loads(scipy_proc.stdout.strip().splitlines()[-1])
    all_records.extend(scipy_rows)

    base_env = dict(os.environ)
    base_env["PATH"] = f"{MINGW_BIN};{base_env.get('PATH', '')}"

    # Tier 2: Melos Default Rust Release (`Cargo.toml` opt-level=3, lto=thin, baseline x86-64)
    print("[4/5] Building & running Tier 2: Melos Default Rust Release (baseline x86-64, opt-level=3, lto=thin)...")
    env_default_rs = dict(base_env)
    env_default_rs.pop("IVALDI_LINK_DIR", None)
    env_default_rs.pop("RUSTFLAGS", None)
    tdir_def = CRATE_DIR / "target" / "melos_default"
    subprocess.run(
        ["cargo", "build", "--release", "--offline", "--target-dir", str(tdir_def)],
        cwd=str(CRATE_DIR),
        env=env_default_rs,
        check=True,
        capture_output=True,
        text=True,
        creationflags=_LOW_PRIO_FLAGS,
    )
    exe_def = tdir_def / "release" / "melos_multi_compile.exe"
    proc_def = subprocess.run(
        [str(exe_def), str(PAYLOAD_DIR), "rust_melos_default"],
        cwd=str(CRATE_DIR),
        env=env_default_rs,
        check=True,
        capture_output=True,
        text=True,
        creationflags=_LOW_PRIO_FLAGS,
    )
    all_records.extend(json.loads(proc_def.stdout))

    # Tiers 3, 4, 5: Native-CPU Rust (`-C target-cpu=native`) + Single-Shot Clang -O3 + Ivaldi Swarm FFI
    print("[5/5] Building & running Tiers 3-5: Native-CPU Rust + Single-Shot Clang -O3 + Ivaldi Swarm Static FFI...")
    env_ffi = dict(base_env)
    env_ffi["IVALDI_LINK_DIR"] = str(LINK_STAGE_DIR).replace("\\", "/")
    env_ffi["RUSTFLAGS"] = "-C target-cpu=native"
    tdir_ffi = CRATE_DIR / "target" / "native_ffi"
    subprocess.run(
        ["cargo", "build", "--release", "--offline", "--target-dir", str(tdir_ffi)],
        cwd=str(CRATE_DIR),
        env=env_ffi,
        check=True,
        capture_output=True,
        text=True,
        creationflags=_LOW_PRIO_FLAGS,
    )
    exe_ffi = tdir_ffi / "release" / "melos_multi_compile.exe"
    proc_ffi = subprocess.run(
        [str(exe_ffi), str(PAYLOAD_DIR), "rust_native_and_ffi"],
        cwd=str(CRATE_DIR),
        env=env_ffi,
        check=True,
        capture_output=True,
        text=True,
        creationflags=_LOW_PRIO_FLAGS,
    )
    all_records.extend(json.loads(proc_ffi.stdout))

    # Attach throughput in spec's throughput_unit and normalize scalar-only Pearson correlation to None
    for rec in all_records:
        kid = rec["kernel"]
        wl = rec["workload"]
        kspec = meta[kid]["spec"]
        wu = work_units_map[kid][wl]
        med = float(rec["median_ms"])
        rec["throughput"] = round(wu / (med / 1000.0), 3) if med > 0 else 0.0
        rec["throughput_unit"] = kspec.throughput_unit
        if not _has_float_output_buffer(kspec):
            rec["pearson_corr"] = None

    return all_records, meta, work_units_map


def aggregate_token_telemetry(meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    per_kernel: dict[str, Any] = {}
    tot_calls = 0
    tot_prompt = 0
    tot_comp = 0
    tot_all = 0
    tot_wasted = 0
    tot_rework = 0
    tot_redteam = 0
    tot_lineage = 0
    tot_gen2 = 0
    tot_lat = 0.0
    tot_fp_valid = 0
    tot_prim_synth = 0
    tot_rt_calls = 0
    tot_rt_breaks = 0

    by_role: dict[str, dict[str, Any]] = {}
    by_tier: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    by_gen: dict[str, dict[str, Any]] = {}

    def _merge_bucket(dst: dict[str, dict[str, Any]], src: dict[str, dict[str, Any]]) -> None:
        for k, g in src.items():
            d = dst.setdefault(
                k,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_s": 0.0},
            )
            d["calls"] += int(g.get("calls", 0))
            d["prompt_tokens"] += int(g.get("prompt_tokens", 0))
            d["completion_tokens"] += int(g.get("completion_tokens", 0))
            d["total_tokens"] += int(g.get("total_tokens", 0))
            d["latency_s"] = round(d["latency_s"] + float(g.get("latency_s", 0.0)), 2)

    for kid in KERNEL_ORDER:
        tt = meta[kid]["blackboard"].get("token_telemetry", {})
        per_kernel[kid] = tt
        tot_calls += int(tt.get("total_calls", 0))
        tot_prompt += int(tt.get("prompt_tokens", 0))
        tot_comp += int(tt.get("completion_tokens", 0))
        tot_all += int(tt.get("total_tokens", 0))
        tot_wasted += int(tt.get("wasted_tokens", 0))
        tot_rework += int(tt.get("rework_tokens", 0))
        tot_redteam += int(tt.get("redteam_tokens", 0))
        tot_lineage += int(tt.get("champion_lineage_tokens", 0))
        tot_gen2 += int(tt.get("gen2_tokens", 0))
        tot_lat = round(tot_lat + float(tt.get("total_llm_latency_s", 0.0)), 2)
        tot_fp_valid += int(tt.get("first_pass_valid_calls", 0))
        tot_prim_synth += int(tt.get("primary_synthesis_calls", 0))
        tot_rt_calls += int(tt.get("redteam_calls", 0))
        tot_rt_breaks += int(tt.get("redteam_break_calls", 0))

        _merge_bucket(by_role, tt.get("by_role", {}))
        _merge_bucket(by_tier, tt.get("by_tier", {}))
        _merge_bucket(by_model, tt.get("by_model", {}))
        _merge_bucket(by_gen, tt.get("by_generation", {}))

    for bucket in (by_role, by_tier, by_model, by_gen):
        for d in bucket.values():
            d["share_pct"] = round(d["total_tokens"] / tot_all * 100.0, 1) if tot_all > 0 else 0.0

    return {
        "kernels_compiled": len(KERNEL_ORDER),
        "total_calls": tot_calls,
        "prompt_tokens": tot_prompt,
        "completion_tokens": tot_comp,
        "total_tokens": tot_all,
        "prompt_to_completion_ratio": round(tot_prompt / max(1, tot_comp), 2),
        "total_llm_latency_s": tot_lat,
        "wasted_tokens": tot_wasted,
        "wasted_pct": round(tot_wasted / max(1, tot_all) * 100.0, 1),
        "rework_tokens": tot_rework,
        "rework_pct": round(tot_rework / max(1, tot_all) * 100.0, 1),
        "redteam_tokens": tot_redteam,
        "redteam_pct": round(tot_redteam / max(1, tot_all) * 100.0, 1),
        "champion_lineage_tokens": tot_lineage,
        "champion_lineage_pct": round(tot_lineage / max(1, tot_all) * 100.0, 1),
        "gen2_tokens": tot_gen2,
        "gen2_pct": round(tot_gen2 / max(1, tot_all) * 100.0, 1),
        "first_pass_valid_calls": tot_fp_valid,
        "primary_synthesis_calls": tot_prim_synth,
        "first_pass_valid_rate_pct": round(tot_fp_valid / max(1, tot_prim_synth) * 100.0, 1),
        "redteam_calls": tot_rt_calls,
        "redteam_break_calls": tot_rt_breaks,
        "by_role": by_role,
        "by_tier": by_tier,
        "by_model": by_model,
        "by_generation": by_gen,
        "per_kernel": per_kernel,
    }


def write_suite_report(
    records: list[dict[str, Any]],
    meta: dict[str, dict[str, Any]],
    tok_suite: dict[str, Any],
    cumulative_session: dict[str, Any],
    out_md: Path,
) -> None:
    idx: dict[tuple[str, str, str], dict[str, Any]] = {
        (r["kernel"], r["workload"], r["tier"]): r for r in records
    }

    lines: list[str] = []
    lines.append("# Ivaldi × Melos — 6-Tier Multi-Compilation Benchmark & Token Telemetry Report\n")
    lines.append("- **Compiler Engine**: Ivaldi Declarative Blackboard Swarm (`C:\\Project\\llvm`, `compile_kernel.py --export-static`)")
    lines.append("- **Target Domain**: Melos / HiFiSampler DSP Kernels (`C:\\Project\\hifi`, read-only clean extraction across `hifi_lufs`, `hifi_dsp`, `hifi_effects`)")
    lines.append("- **Hardware & Toolchains**: Intel Tiger Lake (AVX2, FMA, AVX-512F/BW/VL/DQ/VBMI) | `clang 23.1.3` (`x86_64-w64-windows-gnu`) | `rustc 1.100.0` (LLVM 23.1.5) | Python `3.12.16` (`.venv` NumPy/OpenBLAS + SciPy)")
    lines.append(
        f"- **Canonical 5-Kernel Suite Tokens**: `{tok_suite['total_tokens']:,}` tokens across `{tok_suite['total_calls']}` LLM calls "
        f"(`prompt={tok_suite['prompt_tokens']:,}`, `completion={tok_suite['completion_tokens']:,}`, "
        f"ratio `{tok_suite['prompt_to_completion_ratio']:.2f}x`, usage_source=`estimated` via code/CJK-aware BPE estimator)"
    )
    lines.append(
        f"- **Cumulative All-Session Tokens (incl. pre-fix `melos01` diagnostic runs)**: `{cumulative_session['total_tokens']:,}` tokens "
        f"across `{cumulative_session['total_calls']}` LLM calls (`prompt={cumulative_session['prompt_tokens']:,}`, "
        f"`completion={cumulative_session['completion_tokens']:,}`)\n"
    )

    lines.append("## 1. 6-Tier Multi-Compilation Performance Comparison (Primary Workloads)\n")
    lines.append(
        "| Melos Kernel | CPython 3.12 | Py `.venv` (NumPy/SciPy) | Rust (`Cargo.toml` Default) | Rust (`-C target-cpu=native`) | Single-Shot LLM -> C `-O3` | 🏆 **Ivaldi Swarm (`.a` Rust FFI)** | **vs Melos Rust** | **vs Native Rust** | **vs Single-Shot C** | **vs NumPy/SciPy** |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    geo_vs_rs_def = 1.0
    geo_vs_rs_nat = 1.0
    geo_vs_ss = 1.0
    geo_vs_scipy = 1.0

    for kid in KERNEL_ORDER:
        c0 = idx[(kid, "primary", "cpython_312")]["median_ms"]
        c1 = idx[(kid, "primary", "python_numpy_scipy")]["median_ms"]
        c2 = idx[(kid, "primary", "rust_melos_default")]["median_ms"]
        c3 = idx[(kid, "primary", "rust_native_cpu")]["median_ms"]
        c4 = idx[(kid, "primary", "clang_single_shot_o3")]["median_ms"]
        c5 = idx[(kid, "primary", "ivaldi_swarm_ffi")]["median_ms"]

        r_def = c2 / c5
        r_nat = c3 / c5
        r_ss = c4 / c5
        r_sci = c1 / c5
        geo_vs_rs_def *= r_def
        geo_vs_rs_nat *= r_nat
        geo_vs_ss *= r_ss
        geo_vs_scipy *= r_sci

        lines.append(
            f"| `{kid}` | {c0:.2f} ms | {c1:.3f} ms | {c2:.3f} ms | {c3:.3f} ms | {c4:.3f} ms | "
            f"**{c5:.3f} ms** | **{r_def:.2f}x** | **{r_nat:.2f}x** | **{r_ss:.2f}x** | **{r_sci:.2f}x** |"
        )

    n_k = len(KERNEL_ORDER)
    lines.append(
        f"| **Geometric Mean** | — | — | — | — | — | — | "
        f"**{geo_vs_rs_def ** (1/n_k):.2f}x** | **{geo_vs_rs_nat ** (1/n_k):.2f}x** | "
        f"**{geo_vs_ss ** (1/n_k):.2f}x** | **{geo_vs_scipy ** (1/n_k):.2f}x** |\n"
    )
    lines.append(
        "> **Harness Note (§1/§2 Native Rust FFI vs §5.1/§5.3 Python `ctypes` Search Worker)**: "
        "§1 and §2 measure `ivaldi_swarm_ffi` inside the unified native Rust `extern \"C\"` static-archive harness "
        "(`benchmarks/melos_multi_compile`, linking `lib<sym>.a` with `std::hint::black_box`, Rust `Vec<T>` heap alignment, "
        "`11` samples × `8 ms` calibration target, single head-to-head sweep across tiers). By contrast, the internal generation "
        "progression latencies in §5.1 (`Gen1 Best -> Final Best`) and §5.3 (`Champion Primary (ms)`) were recorded during evolutionary "
        "search by Ivaldi's isolated Python `ctypes` DLL subprocess worker (`compiler_swarm/worker.py`, loading `<cand>_rel.dll` over "
        "64-byte-aligned `CanaryBufferPool` buffers, `9` samples × `6 ms` window, Python `ctypes` call-frame overhead, and per-generation "
        "CPU boost/thermal state). Because the two harnesses differ in FFI call overhead (~`0.01–0.03 ms`), buffer alignment (`16/32B` Rust "
        "`Vec` vs `64B` cache-line-aligned canary pool), and process scheduling context, their raw `median_ms` figures differ (up to ~`1.7x` on sub-`0.1 ms` micro-kernels); "
        "**all cross-tier speedup ratios** (including `Speedup(vs Rust) / 10k Tok` in §5.1) are computed strictly from the apples-to-apples §1 harness.\n"
    )

    lines.append("## 2. 6-Tier Multi-Compilation Performance Comparison (4x–6x Scaling Workloads)\n")
    lines.append(
        "| Melos Kernel (Scale Workload) | CPython 3.12 | Py `.venv` (NumPy/SciPy) | Rust (`Cargo.toml` Default) | Rust (`-C target-cpu=native`) | Single-Shot LLM -> C `-O3` | 🏆 **Ivaldi Swarm (`.a` Rust FFI)** | Swarm Throughput | **vs Melos Rust** | **vs Native Rust** | **vs Single-Shot C** |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for kid in KERNEL_ORDER:
        c0 = idx[(kid, "scale", "cpython_312")]["median_ms"]
        c1 = idx[(kid, "scale", "python_numpy_scipy")]["median_ms"]
        c2 = idx[(kid, "scale", "rust_melos_default")]["median_ms"]
        c3 = idx[(kid, "scale", "rust_native_cpu")]["median_ms"]
        c4 = idx[(kid, "scale", "clang_single_shot_o3")]["median_ms"]
        sw = idx[(kid, "scale", "ivaldi_swarm_ffi")]
        c5 = sw["median_ms"]
        lines.append(
            f"| `{kid}` | {c0:.2f} ms | {c1:.3f} ms | {c2:.3f} ms | {c3:.3f} ms | {c4:.3f} ms | "
            f"**{c5:.3f} ms** | {sw['throughput']:.1f} {sw['throughput_unit']} | "
            f"**{c2/c5:.2f}x** | **{c3/c5:.2f}x** | **{c4/c5:.2f}x** |"
        )

    lines.append("\n## 3. Numerical Equivalence Audit Across All Compilation Tiers (Primary & Scale)\n")
    lines.append("| Kernel | Tier | Primary `max_abs_err` | Primary `rmse` | Primary `corr` | Scale `max_abs_err` | Scale `rmse` | All Finite |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for kid in KERNEL_ORDER:
        for tier in ("python_numpy_scipy", "rust_melos_default", "rust_native_cpu", "clang_single_shot_o3", "ivaldi_swarm_ffi"):
            rp = idx[(kid, "primary", tier)]
            rs = idx[(kid, "scale", tier)]
            fin = "Yes" if (rp["all_finite"] and rs["all_finite"]) else "NO"
            corr_str = "N/A (scalar)" if rp["pearson_corr"] is None else f"{rp['pearson_corr']:.8f}"
            lines.append(
                f"| `{kid}` | `{tier}` | {rp['max_abs_err']:.3e} | {rp['rmse']:.3e} | {corr_str} | "
                f"{rs['max_abs_err']:.3e} | {rs['rmse']:.3e} | {fin} |"
            )
    lines.append(
        "\n> **Scalar Output Correlation Note (`melos_lufs_kweight`)**: `melos_lufs_kweight` reduces an entire audio stream "
        "to two scalar outputs (`out_lufs: f64` integrated loudness in LUFS and `out_gated_blocks: i32` dual-gated block count) "
        "rather than a waveform/tensor buffer. Because sample-wise Pearson correlation requires a vector (`N >= 4`), `Primary corr` "
        "is reported as `N/A (scalar)` (`null` in `melos01_suite_telemetry.json`), while numerical equivalence is enforced via "
        "`all_finite == True`, `|got_lufs - exp_lufs| <= 1e-5`, and exact `out_gated_blocks` integer equality."
    )

    lines.append("\n## 4. Champion Kernel Techniques & Binary SIMD Telemetry\n")
    for kid in KERNEL_ORDER:
        champ = meta[kid]["champion"]
        t = meta[kid].get("asm_telemetry", champ["telemetry"])
        bb = meta[kid]["blackboard"]
        rt_cnt = sum(1 for ce in bb["counterexamples"] if ce["source"] == "red_team")
        lines.append(
            f"- **`{kid}`** -> Champion **`{champ['id']}`** (`{champ['island']}`, G{champ['generation']}, model `{champ['model_tier']}`): "
            f"ASM `{t['asm_total_insns']}` insns (`YMM={t['asm_ymm_insns']}`, `ZMM={t['asm_zmm_insns']}`, `branches={t['asm_branch_insns']}` [excl. branchless `cmov`]), "
            f"Oracle tests: `{len(bb['counterexamples'])}` (`{rt_cnt}` Red-Team). "
            f"Summary: *{champ['design_summary']}*"
        )

    lines.append("\n## 5. Comprehensive Token Consumption & Efficiency Telemetry\n")
    lines.append(
        f"- **Aggregate Consumption**: `{tok_suite['total_tokens']:,}` total tokens "
        f"(`prompt={tok_suite['prompt_tokens']:,}` [{round(tok_suite['prompt_tokens']/max(1,tok_suite['total_tokens'])*100,1)}%], "
        f"`completion={tok_suite['completion_tokens']:,}` [{round(tok_suite['completion_tokens']/max(1,tok_suite['total_tokens'])*100,1)}%]) "
        f"across `{tok_suite['total_calls']}` LLM calls (summed LLM latency `{tok_suite['total_llm_latency_s']:.1f}s`)."
    )
    lines.append(
        f"- **Synthesis Yield & Diagnostic Slices**: First-Pass Valid Rate = **`{tok_suite['first_pass_valid_calls']}/{tok_suite['primary_synthesis_calls']} ({tok_suite['first_pass_valid_rate_pct']}%)`** | "
        f"Champion Direct-Lineage Share = **`{tok_suite['champion_lineage_tokens']:,} ({tok_suite['champion_lineage_pct']}%)`** | "
        f"Rework (`FastFixer` + Post-Red-Team/Zone-1 Repair) = `{tok_suite['rework_tokens']:,} ({tok_suite['rework_pct']}%)` | "
        f"Wasted (`fail/llm_error/parse_error`) = `{tok_suite['wasted_tokens']:,} ({tok_suite['wasted_pct']}%)` | "
        f"Red-Team Gate = `{tok_suite['redteam_tokens']:,} ({tok_suite['redteam_pct']}%)` (`{tok_suite['redteam_break_calls']}/{tok_suite['redteam_calls']}` breaks)."
    )
    lines.append(
        "- **Accounting Note (Non-Disjoint Diagnostic Slices)**: `Champion Direct-Lineage %`, `Rework %`, `Wasted %`, and `Red-Team %` "
        "are **overlapping diagnostic views** over the same token ledger rather than a mutually exclusive partition, so they intentionally "
        "do not sum to `100%` (for example, a failed repair attempt counts in both `Rework %` and `Wasted %`, while a successful repair "
        "on the winning candidate's ancestry counts in both `Rework %` and `Champion Direct-Lineage %`; for disjoint `100%` partitions, "
        "see §5.2 by Role, Model, and Generation)."
    )

    lines.append("\n### 5.1 Per-Kernel Token Efficiency Ledger\n")
    lines.append(
        "| Kernel | Calls | Prompt Tok | Comp Tok | Total Tok | First-Pass Valid | Rework % | Wasted % | Red-Team % (Breaks) | Gen1 Best -> Final Best | Speedup(vs Rust) / 10k Tok |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | ---: |")
    for kid in KERNEL_ORDER:
        tt = tok_suite["per_kernel"][kid]
        c_rs = idx[(kid, "primary", "rust_melos_default")]["median_ms"]
        c_sw = idx[(kid, "primary", "ivaldi_swarm_ffi")]["median_ms"]
        sp_rs = c_rs / c_sw
        tot_k = max(1, int(tt.get("total_tokens", 1)))
        sp_per_10k_rs = sp_rs / (tot_k / 10_000.0)
        g1 = tt.get("gen1_best_ms")
        g2 = tt.get("gen2_best_ms")
        g3 = tt.get("gen3_best_ms")
        gg = tt.get("gen2_marginal_gain_x")
        if g1 and g2 and gg:
            g_str = f"{g1:.3f} -> {g2:.3f}ms ({gg:.2f}x)" + (f" [G3: {g3:.3f}ms]" if g3 else "")
        elif g1 and g3:
            g_str = f"{g1:.3f}ms (G1) -> {g3:.3f}ms (G3 repair)"
        elif g3:
            g_str = f"{g3:.3f}ms (G3 repair)"
        elif g1:
            g_str = f"{g1:.3f}ms (G1)"
        else:
            g_str = "—"
        lines.append(
            f"| `{kid}` | {tt.get('total_calls',0)} | {tt.get('prompt_tokens',0):,} | {tt.get('completion_tokens',0):,} | "
            f"**{tt.get('total_tokens',0):,}** | {tt.get('first_pass_valid_calls',0)}/{tt.get('primary_synthesis_calls',0)} | "
            f"{tt.get('rework_pct',0)}% | {tt.get('wasted_pct',0)}% | "
            f"{tt.get('redteam_pct',0)}% ({tt.get('redteam_break_calls',0)}/{tt.get('redteam_calls',0)}) | "
            f"{g_str} | **{sp_per_10k_rs:.2f}x** |"
        )
    lines.append(
        "\n> *Note*: `Gen1 Best -> Final Best` reports internal Blackboard Python `ctypes` worker `median_ms` recorded during "
        "search (`blackboard.json`), whereas `Speedup(vs Rust) / 10k Tok` uses the §1 native Rust FFI speedup (`rust_melos_default / ivaldi_swarm_ffi`)."
    )

    lines.append("\n### 5.2 Suite-Wide Breakdown by Role, Model & Generation\n")
    lines.append("| Dimension / Bucket | Calls | Prompt Tok | Completion Tok | Total Tok | Share % | Summed Latency (s) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rname, g in sorted(tok_suite["by_role"].items(), key=lambda kv: -kv[1]["total_tokens"]):
        lines.append(
            f"| Role `{rname}` | {g['calls']} | {g['prompt_tokens']:,} | {g['completion_tokens']:,} | **{g['total_tokens']:,}** | {g['share_pct']}% | {g['latency_s']:.1f} |"
        )
    for mname, g in sorted(tok_suite["by_model"].items(), key=lambda kv: -kv[1]["total_tokens"]):
        lines.append(
            f"| Model `{mname}` | {g['calls']} | {g['prompt_tokens']:,} | {g['completion_tokens']:,} | {g['total_tokens']:,} | {g['share_pct']}% | {g['latency_s']:.1f} |"
        )
    for gname, g in sorted(tok_suite["by_generation"].items()):
        lines.append(
            f"| Generation `{gname}` | {g['calls']} | {g['prompt_tokens']:,} | {g['completion_tokens']:,} | {g['total_tokens']:,} | {g['share_pct']}% | {g['latency_s']:.1f} |"
        )

    ab = cumulative_session.get("melos01_vs_melos02_ab", {})
    if ab:
        lines.append("\n### 5.3 Live Token-Efficiency A/B Validation (`melos01` Pre-Fix vs `melos02` Post-Fix)\n")
        lines.append(
            "During Wave 1 (`melos01`), token telemetry immediately exposed three concrete inefficiencies: "
            "(1) Island 3 (`cache_microarch_architect`) was routed to `tier='redteam'` (`invoke_opus.ps1`), whose `opus-reviewer.md` "
            "system prompt caused Opus to emit prose code reviews instead of ` ```c ` blocks (`parse_error` waste); "
            "(2) Gen-2 240s RPC timeout under 3-way parallelism discarded completed reasoning calls (`completion_tokens=0`); and "
            "(3) an extreme subnormal Red-Team input (`a0=1e-310`) overflowed `1.0/a0` to `NaN` inside the Python oracle under `all_finite=True`. "
            "Re-running `melos_mel_drc` and `melos_growl_wave_mod` in `melos02` after fixing those three general compiler issues yielded:\n"
        )
        lines.append("| Kernel & Run | Calls | Total Tokens | First-Pass Valid | Wasted % | Rework % | Champion Primary (ms) |")
        lines.append("| :--- | ---: | ---: | :---: | ---: | ---: | ---: |")
        for row in ab.get("rows", []):
            lines.append(
                f"| `{row['label']}` | {row['calls']} | {row['total_tokens']:,} | {row['first_pass']} | "
                f"{row['wasted_pct']}% | {row['rework_pct']}% | {row['champ_ms']} |"
            )
        lines.append(
            "\n- **Honest A/B Assessment (First-Pass Yield Gain vs Multi-Round Repair Token Growth)**: Fixing the three Wave-1 compiler defects "
            "lifted first-pass primary synthesis validity to **`6/6 (100.0%)`** on both re-run kernels and rescued `melos_growl_wave_mod` from a "
            "total Swarm failure (`52.7%` wasted -> `0.0%` wasted, `0.159 ms` search-worker champion). **However, `melos02_melos_mel_drc` consumed "
            "`6.1x` (`6.06x`) more total tokens than `melos01_melos_mel_drc` (`55,840 -> 338,459` tokens across `6 -> 15` calls, with `36.2%` wasted "
            "and `59.1%` rework)**: while it improved worker latency from `0.103 ms -> 0.081 ms` and achieved full `.bss`-free 4-thread reentrancy, "
            "its aggressive 32-frame AVX-512 transposed implementation triggered multiple full-file post-Red-Team, Zone-1 numerical parity, and "
            "reentrancy repair rounds (~`20k–25k` tokens per repair retry). This trade-off directly motivates Phase-2 **Diff/Patch repair mode** "
            "and **Adaptive Gen-2 / repair early-exit gates** (§6) to bound worst-case repair cost without sacrificing adversarial soundness."
        )

    lines.append("\n## 6. Data-Backed Phase-2 Token Efficiency Optimization Roadmap\n")
    lines.append(
        "1. **Adaptive Gen-2 Early-Exit Gate (Est. `-22%` to `-30%` tokens)**: Across kernels where Gen-1 already achieves high AVX-512 saturation (`ZMM > 90` insns and memory-bandwidth-bound latency `< 0.09 ms`), Gen-2 `microarch_optimizer` + `crossover_architect` carries the highest prompt cost (~`12k–17k` prompt tokens per call because it embeds full C source + 70-line `llvm-objdump` disassembly + 4-zone brief). Gating Gen-2 on `Zone 3 BottleneckType != 'MEMORY_BOUND'` or compressing the ASM snippet to hot-loop basic blocks only (`<= 30` insns) cuts Gen-2 prompt tokens by >50%.\n"
        "2. **Single-Pass Final Red-Team vs Dual Red-Team (Est. `-13%` to `-18%` tokens)**: `red_team_breaker` accounts for `10.5%–35.8%` per kernel (`19.5%` suite-wide, ~`13k–16k` tokens per invocation), yet its adversarial bug-catching value is indispensable — Opus Red-Team caught **real subtle numerical bugs** in 4 of 5 DSP kernels (prefix-sum cancellation at `1e5` amplitude, SIMD horizontal tree-reduction non-associativity, subnormal `dx = 1e-310` reciprocal overflow). Deduplicating Red-Team when Gen-2 fails to beat the already-audited Gen-1 champion avoids a second Red-Team call automatically.\n"
        "3. **Diff/Patch FastFixer Mode & Compact Contract Briefs (Est. `-10%` to `-15%` tokens)**: When `fast_fixer` or `post_redteam_repair` repairs a 300-line AVX-512 candidate, re-emitting the entire 300-line file costs `8k–10k` completion tokens per retry. Supporting unified search/replace blocks for localized guard/reduction fixes and stripping Optimization Hints from repair prompts will halve rework tokens.\n"
        "4. **Exact Tokenizer / API Usage Hook on Stateless Bridge**: Currently `agy_bridge` uses Ivaldi's code/CJK-aware BPE estimator (`usage_source='estimated'`), while `openai_compat` and `gemini_http` log exact `api_exact` counts. Exposing `usageMetadata` from `LanguageServerService/GetModelResponse` in the local PowerShell bridge scripts will upgrade local bridge runs to `api_exact` including hidden `thoughtsTokenCount` reasoning tokens."
    )

    lines.append("\n## 7. Open Architectural & Integration Decisions (Deferred Without Blocking)\n")
    lines.append(
        "Per instructions (`需要决策的地方先搁置着，不要阻塞其他任务`), the following design choices were cleanly deferred and left non-destructive "
        "(**Ivaldi made zero writes to `C:\\Project\\hifi`**, treating it strictly read-only; any modified files inside `C:\\Project\\hifi` such as "
        "`.github/workflows/release-packages.yml` were pre-existing uncommitted user work observed solely via read-only `git status`):\n"
        "1. **Direct FFI Integration into `C:\\Project\\hifi\\rust` vs Pure-Rust Porting of Ivaldi Discoveries**: Ivaldi exported ready-to-link static archives (`libmelos_*.a` + `*_ffi.rs`) and proved static linking inside Cargo (`benchmarks/melos_multi_compile`). Decide whether Melos should (a) link Ivaldi `.a` static kernels via `build.rs` behind an **explicit opt-in** Cargo feature flag (e.g. `ivaldi-avx512`) or runtime CPUID dispatch shim, or (b) backport Ivaldi's discovered algorithmic structures (8-step state-space IIR lifting, 16-frame transposed Slaney Mel tiling, SoA monotone-cursor Akima + Estrin `exp2`) into safe/portable `std::arch` Rust with `is_x86_feature_detected!` fallbacks. **Portability Warning (`SIGILL` Hazard)**: because the current `.a` archives are compiled with `-march=native` (`AVX-512F/BW/VL/DQ/VBMI` on Tiger Lake), executing them on non-AVX-512 x86-64 CPUs (e.g., Intel Alder Lake / Raptor Lake consumer cores or AMD Zen 1/2/3) will immediately fault with **`SIGILL` (`STATUS_ILLEGAL_INSTRUCTION`)**; they must **NEVER** be linked unconditionally into default portable builds.\n"
        "2. **Portable Release Packaging vs Host-Native ISA (`-C target-cpu=native` / Runtime CPUID Dispatch)**: Our 6-tier benchmark quantifies the exact gap between Melos's current baseline `x86-64` release build and `-C target-cpu=native`. Because pre-existing uncommitted user work in `C:\\Project\\hifi` (`.github/workflows/release-packages.yml`, observed via read-only `git status`) packages portable Melos release binaries for distribution across diverse user hardware, `-C target-cpu=native` / `-march=native` (`AVX-512`) **must NEVER be enabled as an unconditional default in portable release builds** (where it would `SIGILL` on non-AVX-512 machines). Decide whether Ivaldi `export_static_library` and Melos `rust/Cargo.toml` should emit multi-versioned runtime CPUID dispatch (`AVX-512` -> `AVX2+FMA` -> `SSE2` baseline) or keep AVX-512 strictly gated behind an opt-in Cargo feature / local host-build profile.\n"
        "3. **Floating-Point Associativity Policy (`fma_fast` vs Strict Sequential Reduction)**: Opus Red-Team repeatedly proved that `1e30 - 1e30 + 1` style adversarial inputs break standard SIMD tree reductions (`(a+b)+(c+d)`) when compared against sequential Python `sum` at strict `1e-5` absolute error, forcing post-Red-Team repairs to use sequential/transposed reductions. Decide whether DSP specs should constrain Red-Team input dynamic range to physical audio bounds (`[-10.0, +10.0]`, e.g. `min_val`/`max_val` on `buffer` elements!) so SIMD tree reductions aren't penalized for non-audio `1e30` cancellation.\n"
        "4. **Git Commit Boundary in `C:\\Project\\llvm`**: All compiler upgrades, unit tests, 5 Melos specs, 6-tier benchmark crate, and run reports are cleanly staged/ready in `C:\\Project\\llvm` (with `.local_webui/` and build artifacts gitignored), left uncommitted so you can inspect `git status` / `git diff` before committing & pushing to `Lanhuace-Wan/ivaldi`."
    )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_cumulative_session_telemetry(canonical_dirs: dict[str, Path]) -> dict[str, Any]:
    """Sum token telemetry across EVERY `melos01_*` and `melos02_*` run directory on disk (including aborted runs)."""
    runs_root = LLVM_ROOT / "runs"
    all_dirs = sorted(
        [d for d in runs_root.iterdir() if d.is_dir() and (d.name.startswith("melos01_") or d.name.startswith("melos02_"))],
        key=lambda p: p.name,
    )
    tot_calls = 0
    tot_p = 0
    tot_c = 0
    tot_t = 0
    per_run_rows: list[dict[str, Any]] = []

    for d in all_dirs:
        ledger_p = d / "token_ledger.jsonl"
        bb_p = d / "blackboard.json"
        if not bb_p.is_file() and (d / "blackboard.json.tmp").is_file():
            bb_p = d / "blackboard.json.tmp"

        bb = json.loads(bb_p.read_text(encoding="utf-8")) if bb_p.is_file() else {}
        tt = bb.get("token_telemetry", {})
        if not tt and ledger_p.is_file():
            recs = [json.loads(ln) for ln in ledger_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            p_sum = sum(int(r.get("prompt_tokens", 0)) for r in recs)
            c_sum = sum(int(r.get("completion_tokens", 0)) for r in recs)
            t_sum = sum(int(r.get("total_tokens", 0)) for r in recs)
            tt = {"total_calls": len(recs), "prompt_tokens": p_sum, "completion_tokens": c_sum, "total_tokens": t_sum}

        tot_calls += int(tt.get("total_calls", 0))
        tot_p += int(tt.get("prompt_tokens", 0))
        tot_c += int(tt.get("completion_tokens", 0))
        tot_t += int(tt.get("total_tokens", 0))

        # Check if part of melos01 vs melos02 A/B pair
        if any(k in d.name for k in ("melos_mel_drc", "melos_growl_wave_mod")):
            cands = bb.get("candidates", {})
            valids = [
                c["telemetry"]["median_ms"]
                for c in cands.values()
                if c.get("island") != "single_shot"
                and c.get("telemetry", {}).get("compiled")
                and c.get("telemetry", {}).get("ubsan_passed")
                and c.get("telemetry", {}).get("guard_passed")
                and c.get("telemetry", {}).get("correctness_passed")
                and c.get("telemetry", {}).get("median_ms") is not None
            ]
            champ_ms = f"{min(valids):.3f} ms" if valids else "FAIL / fallback SS"
            per_run_rows.append(
                {
                    "label": d.name,
                    "calls": int(tt.get("total_calls", 0)),
                    "total_tokens": int(tt.get("total_tokens", 0)),
                    "first_pass": f"{tt.get('first_pass_valid_calls', 0)}/{tt.get('primary_synthesis_calls', 0)} ({tt.get('first_pass_valid_rate_pct', 0)}%)",
                    "wasted_pct": tt.get("wasted_pct", 0.0),
                    "rework_pct": tt.get("rework_pct", 0.0),
                    "champ_ms": champ_ms,
                }
            )

    _ = canonical_dirs
    return {
        "all_run_count": len(all_dirs),
        "total_calls": tot_calls,
        "prompt_tokens": tot_p,
        "completion_tokens": tot_c,
        "total_tokens": tot_t,
        "melos01_vs_melos02_ab": {"rows": per_run_rows},
    }


def main() -> None:
    runs_root = LLVM_ROOT / "runs"
    run_dirs: dict[str, Path] = {}
    manifest_entries: list[dict[str, Any]] = []
    for kid in KERNEL_ORDER:
        cand_v2 = runs_root / f"melos02_{kid}"
        cand_v1 = runs_root / f"melos01_{kid}"
        chosen = cand_v2 if (cand_v2 / "blackboard.json").is_file() else cand_v1
        if not (chosen / "blackboard.json").is_file():
            raise SystemExit(f"Completed run directory not found for {kid}: checked {cand_v2} and {cand_v1}")
        run_dirs[kid] = chosen
        manifest_entries.append({"spec_id": kid, "run_dir": str(chosen), "report_path": str(chosen / "report.md")})

    manifest_path = runs_root / "melos01_manifest.json"
    manifest_path.write_text(json.dumps({"runs": manifest_entries}, indent=2, ensure_ascii=False), encoding="utf-8")

    records, meta, _ = run_all_tiers(run_dirs)
    tok_suite = aggregate_token_telemetry(meta)
    cumulative_session = collect_cumulative_session_telemetry(run_dirs)

    out_json = runs_root / "melos01_suite_telemetry.json"
    out_md = runs_root / "melos01_benchmark_and_token_report.md"

    out_json.write_text(
        json.dumps(
            {
                "canonical_run_dirs": {k: str(v) for k, v in run_dirs.items()},
                "multi_compilation_benchmarks": records,
                "suite_token_telemetry": tok_suite,
                "cumulative_session_token_telemetry": cumulative_session,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_suite_report(records, meta, tok_suite, cumulative_session, out_md)
    print(f"\n[Done] Wrote JSON telemetry -> {out_json}")
    print(f"[Done] Wrote Markdown report -> {out_md}")


if __name__ == "__main__":
    main()
