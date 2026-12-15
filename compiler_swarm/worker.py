"""Benchmark-Agnostic Isolated Subprocess Worker for Safe DLL Execution & Timing."""

from __future__ import annotations

import ctypes
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from .benchmarks.registry import get_benchmark

DEFAULT_BARRIER_TIMEOUT_S = 10.0
DEFAULT_THREAD_JOIN_TIMEOUT_S = 15.0


def _unload_cdll(lib: ctypes.CDLL) -> None:
    """Release shared-library handle (`FreeLibrary` on Windows, `dlclose` on POSIX) once worker threads have joined."""
    handle = getattr(lib, "_handle", None)
    if not handle:
        return
    import _ctypes
    try:
        if sys.platform == "win32":
            _ctypes.FreeLibrary(handle)
        elif hasattr(_ctypes, "dlclose"):
            _ctypes.dlclose(handle)
    except OSError:
        pass
    finally:
        lib._handle = 0


def _resolve_spec(spec_key: str):
    if spec_key.startswith("spec:"):
        from .generic_compiler import GenericBenchmarkAdapter
        return GenericBenchmarkAdapter.from_json_file(Path(spec_key[5:]))
    return get_benchmark(spec_key)


def _run_concurrent_workers_ex(
    num_threads: int,
    worker_fn: Callable[[int, threading.Barrier], str | None],
    *,
    barrier_timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
    join_timeout: float = DEFAULT_THREAD_JOIN_TIMEOUT_S,
) -> tuple[str | None, bool]:
    """Execute `num_threads` barrier-synchronized workers fail-closed and return `(error_msg, any_alive)`.

    Wraps the entire thread body in `try ... except BaseException`, separates real root-cause errors from
    cascading `BrokenBarrierError` symptoms, aborts the barrier immediately so sibling threads cannot
    deadlock at `barrier.wait()`, joins all started threads with a bounded deadline, and returns an
    explicit `any_alive` boolean so callers never `FreeLibrary` a DLL while a hung thread executes inside it.
    """
    barrier = threading.Barrier(num_threads, timeout=barrier_timeout)
    root_errors: list[str] = []
    barrier_errors: list[str] = []
    lock = threading.Lock()

    def _record_error(msg: str, *, is_barrier_symptom: bool = False) -> None:
        with lock:
            if is_barrier_symptom:
                barrier_errors.append(msg)
            else:
                root_errors.append(msg)

    def _thread_entry(tid: int) -> None:
        try:
            err = worker_fn(tid, barrier)
            if err:
                _record_error(err)
                barrier.abort()
        except threading.BrokenBarrierError as exc:
            _record_error(
                f"Concurrent worker T{tid} barrier broken/timed out ({type(exc).__name__}): {exc}",
                is_barrier_symptom=True,
            )
            barrier.abort()
        except BaseException as exc:
            _record_error(f"Concurrent worker T{tid} unhandled {type(exc).__name__}: {exc}")
            barrier.abort()

    threads = [
        threading.Thread(target=_thread_entry, args=(tid,), name=f"ivaldi-mt-{tid}", daemon=True)
        for tid in range(num_threads)
    ]
    try:
        for t in threads:
            t.start()
    except BaseException as exc:
        _record_error(f"Failed to start concurrent worker thread: {type(exc).__name__}: {exc}")
        barrier.abort()

    deadline = time.monotonic() + join_timeout
    for t in threads:
        if t.ident is not None:
            t.join(timeout=max(0.01, deadline - time.monotonic()))

    alive_tids = [tid for tid, t in enumerate(threads) if t.is_alive()]
    any_alive = bool(alive_tids)
    alive_msg: str | None = None
    if any_alive:
        barrier.abort()
        alive_msg = (
            f"Concurrent worker thread(s) timed out and remained alive after {join_timeout:.2f}s: {alive_tids}"
        )

    if root_errors and alive_msg:
        return f"{root_errors[0]}; {alive_msg}", True
    if alive_msg:
        return alive_msg, True
    if root_errors:
        return root_errors[0], False
    if barrier_errors:
        return barrier_errors[0], False
    return None, False


def _run_concurrent_workers(
    num_threads: int,
    worker_fn: Callable[[int, threading.Barrier], str | None],
    *,
    barrier_timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
    join_timeout: float = DEFAULT_THREAD_JOIN_TIMEOUT_S,
) -> str | None:
    """Execute `num_threads` barrier-synchronized workers fail-closed and return the error message (if any)."""
    err, _ = _run_concurrent_workers_ex(
        num_threads,
        worker_fn,
        barrier_timeout=barrier_timeout,
        join_timeout=join_timeout,
    )
    return err


def run_verify(
    bench_id: str,
    dll_path: Path,
    cases_path: Path,
    *,
    mt_barrier_timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
    mt_join_timeout: float = DEFAULT_THREAD_JOIN_TIMEOUT_S,
) -> dict:
    spec = _resolve_spec(bench_id)
    lib = ctypes.CDLL(str(dll_path))
    has_hung_threads = False
    try:
        fn = spec.bind_dll(lib)
        cases = json.loads(cases_path.read_text(encoding="utf-8"))

        # 1. Runtime Contract Guard tests (must return -1 DEOPT_FALLBACK without crashing, mutating outputs, or corrupting canaries)
        for label, bad_inputs in spec.guard_violation_cases():
            rc, bad_got = spec.call_dll(fn, bad_inputs)
            if bad_got.get("__canary_corrupted__"):
                return {
                    "guard_passed": False,
                    "correctness_passed": False,
                    "failed_case": f"Contract Guard memory canary corrupted on {label}: {bad_got['__canary_corrupted__']}",
                }
            if bad_got.get("__deopt_mutated__"):
                return {
                    "guard_passed": False,
                    "correctness_passed": False,
                    "failed_case": f"Contract Guard output mutated on {label}: {bad_got['__deopt_mutated__']}",
                }
            if rc != -1:
                return {
                    "guard_passed": False,
                    "correctness_passed": False,
                    "failed_case": f"Contract Guard failed on {label}: expected rc=-1 (DEOPT), got rc={rc}",
                }

        # 2. Differential Oracle tests
        for case in cases:
            rc, got = spec.call_dll(fn, case["inputs"])
            if got.get("__canary_corrupted__"):
                return {
                    "guard_passed": True,
                    "correctness_passed": False,
                    "failed_case": f"Case {case['id']} ({case['description']}): MEMORY CANARY CORRUPTION: {got['__canary_corrupted__']}",
                }
            if isinstance(case["expected"], dict) and case["expected"].get("__deopt__"):
                if got.get("__deopt_mutated__"):
                    return {
                        "guard_passed": True,
                        "correctness_passed": False,
                        "failed_case": f"Case {case['id']} ({case['description']}): DEOPT mutated outputs: {got['__deopt_mutated__']}",
                    }
                if rc != -1:
                    return {
                        "guard_passed": True,
                        "correctness_passed": False,
                        "failed_case": f"Case {case['id']} ({case['description']}): expected dynamic DEOPT rc=-1, got rc={rc}",
                    }
                continue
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

        # 2b. Out-of-Domain Memory Safety Fuzz Gate (precondition bounds relax numerical accuracy, NEVER memory safety!)
        for ood_label, ood_inputs in spec.out_of_domain_safety_cases():
            if hasattr(spec, "kspec"):
                from .auto_fuzzer import CanaryBufferPool

                ood_pool = CanaryBufferPool(spec.kspec, ood_inputs, misalign=True)
                _, ood_got = ood_pool.invoke(fn, check_canaries=True, check_deopt_immutability=False)
            else:
                _, ood_got = spec.call_dll(fn, ood_inputs)
            if ood_got.get("__canary_corrupted__"):
                return {
                    "guard_passed": True,
                    "correctness_passed": False,
                    "failed_case": (
                        f"Out-of-domain memory safety failure on `{ood_label}`: {ood_got['__canary_corrupted__']}"
                    ),
                }

        # 3. 4-Thread Concurrent Reentrancy Verification
        valid_cases = [
            c for c in cases
            if not (isinstance(c.get("expected"), dict) and c["expected"].get("__deopt__"))
        ]
        if valid_cases:
            mt_cases = [valid_cases[-(1 + (i % len(valid_cases)))] for i in range(4)]

            def _mt_verify_worker(tid: int, barrier: threading.Barrier) -> str | None:
                case = mt_cases[tid]
                barrier.wait()
                for it in range(6):
                    rc_t, got_t = spec.call_dll(fn, case["inputs"])
                    if got_t.get("__canary_corrupted__"):
                        return (
                            f"Concurrent reentrancy memory canary corruption (T{tid}, case {case['id']}): "
                            f"{got_t['__canary_corrupted__']}"
                        )
                    if rc_t != 0:
                        return (
                            f"Concurrent 4-thread reentrancy failure (T{tid} iter {it}, case {case['id']}): "
                            f"unexpected DEOPT rc={rc_t}"
                        )
                    ok_t, msg_t = spec.compare_outputs(case["expected"], got_t)
                    if not ok_t:
                        return (
                            f"Concurrent 4-thread reentrancy failure (T{tid} iter {it}, case {case['id']}): "
                            f"rc={rc_t}, {msg_t}"
                        )
                return None

            mt_err, mt_alive = _run_concurrent_workers_ex(
                4,
                _mt_verify_worker,
                barrier_timeout=mt_barrier_timeout,
                join_timeout=mt_join_timeout,
            )
            if mt_alive:
                has_hung_threads = True
            if mt_err:
                return {
                    "guard_passed": True,
                    "correctness_passed": False,
                    "failed_case": mt_err,
                }

        return {"guard_passed": True, "correctness_passed": True, "failed_case": ""}
    finally:
        if not has_hung_threads:
            _unload_cdll(lib)


def run_benchmark(
    bench_id: str,
    dll_path: Path,
    bench_path: Path,
    *,
    mt_barrier_timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
    mt_join_timeout: float = DEFAULT_THREAD_JOIN_TIMEOUT_S,
) -> dict:
    spec = _resolve_spec(bench_id)
    lib = ctypes.CDLL(str(dll_path))
    has_hung_threads = False
    try:
        fn = spec.bind_dll(lib)
        bench = json.loads(bench_path.read_text(encoding="utf-8"))

        # Concurrent 4-thread full-workload reentrancy gate (2 primary + 2 scale simultaneously)
        mt_keys = ("primary", "scale", "primary", "scale")
        mt_preps = [spec.prepare_bench_buffers(bench[k]["inputs"]) for k in mt_keys]

        def _mt_bench_worker(tid: int, barrier: threading.Barrier) -> str | None:
            k = mt_keys[tid]
            prep = mt_preps[tid]
            exp = bench[k]["expected"]
            barrier.wait()
            for it in range(4):
                rc_t, got_t = spec.invoke_bench_prepared(fn, prep)
                if got_t.get("__canary_corrupted__"):
                    return (
                        f"Concurrent 4-thread benchmark memory canary corruption on {k} (T{tid} iter {it}): "
                        f"{got_t['__canary_corrupted__']}"
                    )
                if rc_t != 0:
                    return (
                        f"Concurrent 4-thread benchmark reentrancy race on {k} (T{tid} iter {it}): "
                        f"unexpected DEOPT rc={rc_t}"
                    )
                ok_t, msg_t = spec.compare_outputs(exp, got_t)
                if not ok_t:
                    return (
                        f"Concurrent 4-thread benchmark reentrancy race on {k} (T{tid} iter {it}): "
                        f"rc={rc_t}, {msg_t}"
                    )
            return None

        mt_bench_err, mt_bench_alive = _run_concurrent_workers_ex(
            4,
            _mt_bench_worker,
            barrier_timeout=mt_barrier_timeout,
            join_timeout=mt_join_timeout,
        )
        if mt_bench_alive:
            has_hung_threads = True
        if mt_bench_err:
            return {"ok": False, "failed_case": mt_bench_err}

        results: dict[str, dict] = {}
        for key in ("primary", "scale"):
            payload = bench[key]
            prepared = spec.prepare_bench_buffers(payload["inputs"])
            expected = payload["expected"]

            # Warmup + exact anti-DCE oracle verification on full benchmark payload
            for _ in range(3):
                rc, got = spec.invoke_bench_prepared(fn, prepared)
                if got.get("__canary_corrupted__"):
                    return {
                        "ok": False,
                        "failed_case": f"Benchmark memory canary corrupted on {key}: {got['__canary_corrupted__']}",
                    }
                if rc != 0:
                    return {
                        "ok": False,
                        "failed_case": f"Benchmark payload unexpected DEOPT on {key}: rc={rc}",
                    }
                ok, diff_msg = spec.compare_outputs(expected, got)
                if not ok:
                    return {
                        "ok": False,
                        "failed_case": f"Benchmark payload mismatch on {key}: rc={rc}, {diff_msg}",
                    }

            # Calibrate inner loop repeats so each timing sample >= 6ms (zero serialization in hot loop!)
            try:
                t0 = time.perf_counter_ns()
                spec.invoke_bench_hot(fn, prepared)
                single_ns = max(1, time.perf_counter_ns() - t0)
                if hasattr(prepared, "_check_all_canaries"):
                    cal_corrupted = prepared._check_all_canaries()
                    if cal_corrupted is not None:
                        return {
                            "ok": False,
                            "failed_case": f"Post-hot-loop memory canary corrupted on {key}: {cal_corrupted}",
                        }
                reps = max(1, min(300, int(6_000_000 // single_ns)))
                if reps > 1 and (reps % 2 == 1):
                    reps += 1

                samples_ms: list[float] = []
                sink = 0
                for _ in range(9):
                    s0 = time.perf_counter_ns()
                    for _ in range(reps):
                        sink ^= spec.invoke_bench_hot(fn, prepared)
                    elapsed_ns = time.perf_counter_ns() - s0
                    samples_ms.append((elapsed_ns / reps) / 1e6)
            except (RuntimeError, OSError) as exc:
                return {
                    "ok": False,
                    "failed_case": f"Post-hot-loop execution error on {key}: {exc}",
                }

            # Post-hot-loop canary, return-code, const-input & output sanity check (outside timing):
            if getattr(prepared, "hot_bad_rc_count", 0) > 0:
                return {
                    "ok": False,
                    "failed_case": (
                        f"Post-hot-loop unexpected non-zero rc={prepared.hot_bad_rc} "
                        f"during timed hot loop ({prepared.hot_bad_rc_count}x) on {key}"
                    ),
                }

            # 1) First inspect the exact state left by the final `invoke_bench_hot` call before `reset_inout` runs
            if hasattr(prepared, "harvest_outputs"):
                hot_got = prepared.harvest_outputs(rc=0, check_canaries=True)
                if hot_got.get("__canary_corrupted__"):
                    return {
                        "ok": False,
                        "failed_case": f"Post-hot-loop memory canary corrupted on {key}: {hot_got['__canary_corrupted__']}",
                    }
                hot_ok, hot_diff = spec.compare_outputs(expected, hot_got)
                if not hot_ok:
                    return {
                        "ok": False,
                        "failed_case": f"Post-hot-loop hot-buffer output mismatch on {key}: {hot_diff}",
                    }

            # 2) Run one full `invoke_bench_prepared` + `compare_outputs` pass across all BenchmarkSpec types
            post_rc, post_got = spec.invoke_bench_prepared(fn, prepared)
            if post_got.get("__canary_corrupted__"):
                return {
                    "ok": False,
                    "failed_case": f"Post-hot-loop memory canary corrupted on {key}: {post_got['__canary_corrupted__']}",
                }
            if post_rc != 0:
                return {
                    "ok": False,
                    "failed_case": f"Post-hot-loop unexpected DEOPT on {key}: rc={post_rc}",
                }
            post_ok, post_diff = spec.compare_outputs(expected, post_got)
            if not post_ok:
                return {
                    "ok": False,
                    "failed_case": f"Post-hot-loop verification failed on {key}: rc={post_rc}, {post_diff}",
                }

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
    finally:
        if not has_hung_threads:
            _unload_cdll(lib)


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
