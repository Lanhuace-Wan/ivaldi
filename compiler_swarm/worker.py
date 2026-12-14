"""Benchmark-Agnostic Isolated Subprocess Worker for Safe DLL Execution & Timing."""

from __future__ import annotations

import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

from .benchmarks.registry import get_benchmark


def _resolve_spec(spec_key: str):
    if spec_key.startswith("spec:"):
        from .generic_compiler import GenericBenchmarkAdapter
        return GenericBenchmarkAdapter.from_json_file(Path(spec_key[5:]))
    return get_benchmark(spec_key)


def run_verify(bench_id: str, dll_path: Path, cases_path: Path) -> dict:
    spec = _resolve_spec(bench_id)
    lib = ctypes.CDLL(str(dll_path))
    fn = spec.bind_dll(lib)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    # 1. Runtime Contract Guard tests (must return -1 DEOPT_FALLBACK without crashing)
    for label, bad_inputs in spec.guard_violation_cases():
        rc, _ = spec.call_dll(fn, bad_inputs)
        if rc != -1:
            return {
                "guard_passed": False,
                "correctness_passed": False,
                "failed_case": f"Contract Guard failed on {label}: expected rc=-1 (DEOPT), got rc={rc}",
            }

    # 2. Differential Oracle tests
    for case in cases:
        rc, got = spec.call_dll(fn, case["inputs"])
        if rc != 0:
            return {
                "guard_passed": True,
                "correctness_passed": False,
                "failed_case": (
                    f"Case {case['id']} ({case['description']}): unexpected DEOPT rc={rc} for valid contract"
                ),
            }
        ok, diff_msg = spec.compare_outputs(case["expected"], got)
        if not ok:
            return {
                "guard_passed": True,
                "correctness_passed": False,
                "failed_case": f"Case {case['id']} ({case['description']}): {diff_msg}",
            }

    return {"guard_passed": True, "correctness_passed": True, "failed_case": ""}


def run_benchmark(bench_id: str, dll_path: Path, bench_path: Path) -> dict:
    spec = _resolve_spec(bench_id)
    lib = ctypes.CDLL(str(dll_path))
    fn = spec.bind_dll(lib)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    results: dict[str, dict] = {}
    for key in ("primary", "scale"):
        payload = bench[key]
        prepared = spec.prepare_bench_buffers(payload["inputs"])
        expected = payload["expected"]

        # Warmup + exact anti-DCE oracle verification on full benchmark payload
        for _ in range(3):
            rc, got = spec.invoke_bench_prepared(fn, prepared)
            ok, diff_msg = spec.compare_outputs(expected, got)
            if rc != 0 or not ok:
                return {
                    "ok": False,
                    "failed_case": f"Benchmark payload mismatch on {key}: rc={rc}, {diff_msg}",
                }

        # Calibrate inner loop repeats so each timing sample >= 6ms (zero serialization in hot loop!)
        t0 = time.perf_counter_ns()
        spec.invoke_bench_hot(fn, prepared)
        single_ns = max(1, time.perf_counter_ns() - t0)
        reps = max(1, min(300, int(6_000_000 // single_ns)))

        samples_ms: list[float] = []
        sink = 0
        for _ in range(9):
            s0 = time.perf_counter_ns()
            for _ in range(reps):
                sink ^= spec.invoke_bench_hot(fn, prepared)
            elapsed_ns = time.perf_counter_ns() - s0
            samples_ms.append((elapsed_ns / reps) / 1e6)

        samples_ms.sort()
        med = statistics.median(samples_ms)
        q1 = samples_ms[len(samples_ms) // 4]
        q3 = samples_ms[(3 * len(samples_ms)) // 4]
        tp = spec.throughput_from_payload(payload, med)
        results[key] = {
            "median_ms": med,
            "iqr_ms": q3 - q1,
            "throughput": tp,
            "reps": reps,
            "sink": sink & 0xFFFF,
        }

    return {"ok": True, **results}


def main() -> None:
    mode = sys.argv[1]
    bench_id = sys.argv[2]
    dll_path = Path(sys.argv[3])
    data_path = Path(sys.argv[4])
    if mode == "verify":
        res = run_verify(bench_id, dll_path, data_path)
    elif mode == "bench":
        res = run_benchmark(bench_id, dll_path, data_path)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
