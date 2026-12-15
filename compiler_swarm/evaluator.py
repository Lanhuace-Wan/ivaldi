"""Benchmark-Agnostic Evaluation Pipeline: Compile -> UBSan -> Release Oracle -> Anti-DCE Benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from .benchmarks.base import BenchmarkSpec
from .blackboard import Counterexample, Telemetry
from .toolchain import compile_and_analyze

# Global exclusive lock so parallel benchmarks NEVER contend on local CPU during compilation/benchmarking.
CPU_EVAL_LOCK = threading.Lock()
_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0


def evaluate_candidate(
    spec: BenchmarkSpec,
    c_source_path: Path,
    build_dir: Path,
    candidate_id: str,
    counterexamples: list[Counterexample],
    bench_payload_path: Path,
) -> Telemetry:
    """Compile and rigorously evaluate a C candidate in isolated subprocesses (serialized on local CPU)."""
    with CPU_EVAL_LOCK:
        return _evaluate_candidate_locked(
            spec, c_source_path, build_dir, candidate_id, counterexamples, bench_payload_path
        )


def _evaluate_candidate_locked(
    spec: BenchmarkSpec,
    c_source_path: Path,
    build_dir: Path,
    candidate_id: str,
    counterexamples: list[Counterexample],
    bench_payload_path: Path,
) -> Telemetry:
    artifacts = compile_and_analyze(
        c_source_path,
        build_dir,
        candidate_id,
        symbol_name=spec.symbol_name,
        extra_release_flags=spec.extra_release_flags,
    )
    tel = Telemetry(
        compiled=artifacts.compiled,
        compile_error=artifacts.compile_error,
        throughput_unit=spec.throughput_unit,
        rpass_vectorized=artifacts.rpass_vectorized,
        rpass_missed=artifacts.rpass_missed,
        asm_total_insns=artifacts.asm_total_insns,
        asm_xmm_insns=artifacts.asm_xmm_insns,
        asm_ymm_insns=artifacts.asm_ymm_insns,
        asm_zmm_insns=artifacts.asm_zmm_insns,
        asm_branch_insns=artifacts.asm_branch_insns,
        asm_snippet=artifacts.asm_snippet,
    )
    if not artifacts.compiled or artifacts.release_dll is None or artifacts.ubsan_dll is None:
        return tel

    cases_path = build_dir / f"{candidate_id}_cases.json"
    cases_path.write_text(json.dumps([asdict(ce) for ce in counterexamples]), encoding="utf-8")

    project_root = Path(__file__).resolve().parent.parent

    # 1. UBSan verification subprocess
    ub_res = _run_worker(project_root, "verify", spec.worker_spec_key, artifacts.ubsan_dll, cases_path, timeout=25)
    if not ub_res["ok"]:
        tel.ubsan_passed = False
        tel.ubsan_error = ub_res["error"]
        return tel
    tel.ubsan_passed = True
    ub_data = ub_res["data"]
    if not ub_data.get("guard_passed") or not ub_data.get("correctness_passed"):
        tel.guard_passed = bool(ub_data.get("guard_passed"))
        tel.correctness_passed = bool(ub_data.get("correctness_passed"))
        tel.failed_case = str(ub_data.get("failed_case", "Unknown failure in UBSan run"))
        return tel

    # 2. Release (-O3 -march=native) verification subprocess
    rel_res = _run_worker(project_root, "verify", spec.worker_spec_key, artifacts.release_dll, cases_path, timeout=25)
    if not rel_res["ok"]:
        tel.guard_passed = True
        tel.correctness_passed = False
        tel.failed_case = "Crash in -O3 Release DLL: " + rel_res["error"]
        return tel
    rel_data = rel_res["data"]
    tel.guard_passed = bool(rel_data.get("guard_passed"))
    tel.correctness_passed = bool(rel_data.get("correctness_passed"))
    if not tel.guard_passed or not tel.correctness_passed:
        tel.failed_case = str(rel_data.get("failed_case", "Unknown failure in Release run"))
        return tel

    # 3. Release Anti-DCE Multi-Scale Benchmark subprocess
    bench_res = _run_worker(project_root, "bench", spec.worker_spec_key, artifacts.release_dll, bench_payload_path, timeout=35)
    if not bench_res["ok"]:
        tel.correctness_passed = False
        tel.failed_case = "Crash/timeout in Release benchmark: " + bench_res["error"]
        return tel
    bdata = bench_res["data"]
    if not bdata.get("ok"):
        tel.correctness_passed = False
        tel.failed_case = str(bdata.get("failed_case", "Benchmark payload oracle mismatch"))
        return tel

    prim = bdata["primary"]
    sc = bdata["scale"]
    tel.median_ms = float(prim["median_ms"])
    tel.iqr_ms = float(prim["iqr_ms"])
    tel.throughput = float(prim["throughput"])
    tel.scale_median_ms = float(sc["median_ms"])
    tel.scaling_ratio = (tel.scale_median_ms / tel.median_ms) if tel.median_ms > 0 else 1.0
    return tel


def verify_candidate_incremental(
    spec: BenchmarkSpec,
    build_dir: Path,
    candidate_id: str,
    new_counterexamples: list[Counterexample],
) -> tuple[bool, str] | None:
    """Incrementally verify existing compiled UBSan & Release DLLs against newly appended Zone-1 cases.

    Returns `None` if pre-built DLL artifacts are unavailable (caller should fall back to `evaluate_candidate`),
    or `(passed, error_msg)` without re-compiling or re-running full timing benchmarks.
    """
    if not new_counterexamples:
        return True, ""
    ubsan_dll = build_dir / f"{candidate_id}_ub.dll"
    release_dll = build_dir / f"{candidate_id}_rel.dll"
    if not (ubsan_dll.is_file() and release_dll.is_file()):
        return None

    with CPU_EVAL_LOCK:
        inc_path = build_dir / f"{candidate_id}_inc_cases.json"
        inc_path.write_text(json.dumps([asdict(ce) for ce in new_counterexamples]), encoding="utf-8")
        project_root = Path(__file__).resolve().parent.parent

        for tag, dll in (("UBSan", ubsan_dll), ("Release", release_dll)):
            res = _run_worker(project_root, "verify", spec.worker_spec_key, dll, inc_path, timeout=25)
            if not res["ok"]:
                return False, f"{tag} crash/error on new Zone-1 cases: {res['error']}"
            data = res["data"]
            if not data.get("guard_passed") or not data.get("correctness_passed"):
                return False, str(data.get("failed_case", f"Failed {tag} incremental Zone-1 check"))
        return True, ""


def _run_worker(
    project_root: Path,
    mode: str,
    bench_id: str,
    dll_path: Path,
    data_path: Path,
    timeout: int,
) -> dict:
    cmd = [sys.executable, "-m", "compiler_swarm.worker", mode, bench_id, str(dll_path), str(data_path)]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Worker timed out after {timeout}s (possible infinite loop)"}

    if proc.returncode != 0:
        err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        return {"ok": False, "error": f"Exit code {proc.returncode}: {err[:1500]}"}

    try:
        lines = [l for l in proc.stdout.splitlines() if l.strip()]
        return {"ok": True, "data": json.loads(lines[-1])}
    except Exception as exc:
        return {"ok": False, "error": f"Invalid worker JSON ({exc}): {proc.stdout[:500]}"}
