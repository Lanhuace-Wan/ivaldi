"""Universal Declarative Kernel Compiler CLI.

Compile ANY Python reference function(s) described by JSON kernel spec(s) into hardware-optimized,
UBSan-verified, Red-Team-audited C + AVX2/AVX-512 libraries, and optionally export static `.a`
archives, C headers `.h`, and Rust `extern "C"` FFI bindings (`_ffi.rs`).

Usage:
  python compile_kernel.py --spec specs/fir_conv_dsp.json
  python compile_kernel.py --spec specs/fir_conv_dsp.json --export-static
  python compile_kernel.py --spec specs/a.json,specs/b.json --parallel --export-static
  python compile_kernel.py --spec specs/fir_conv_dsp.json --verify-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
from pathlib import Path
from typing import Any

from compiler_swarm.generic_compiler import GenericBenchmarkAdapter
from compiler_swarm.ir_contract import export_static_library
from run_experiment import run_single_benchmark


def _compile_one(
    spec_path: Path,
    root: Path,
    backend: str,
    run_name_prefix: str,
    multi: bool,
    verify_only: bool,
    export_static: bool,
) -> dict[str, Any]:
    adapter = GenericBenchmarkAdapter.from_json_file(spec_path)
    if run_name_prefix:
        stamp = f"{run_name_prefix}_{adapter.id}" if multi else run_name_prefix
    else:
        stamp = f"{adapter.id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    report_path = run_single_benchmark(
        spec=adapter,
        root=root,
        backend=backend,
        run_name=stamp,
        verify_only=verify_only,
    )
    run_dir = report_path.parent
    result: dict[str, Any] = {
        "spec_id": adapter.id,
        "symbol_name": adapter.symbol_name,
        "spec_path": str(spec_path),
        "run_dir": str(run_dir),
        "report_path": str(report_path),
        "exported": {},
    }

    if export_static and not verify_only:
        bb_data = json.loads((run_dir / "blackboard.json").read_text(encoding="utf-8"))
        valids = [
            c
            for c in bb_data["candidates"].values()
            if c["island"] != "single_shot"
            and c["telemetry"]["compiled"]
            and c["telemetry"]["ubsan_passed"]
            and c["telemetry"]["guard_passed"]
            and c["telemetry"]["correctness_passed"]
            and c["telemetry"]["median_ms"] is not None
        ]
        if not valids:
            # Fall back to single_shot only if valid and no swarm candidate survived
            valids = [
                c
                for c in bb_data["candidates"].values()
                if c["telemetry"]["compiled"]
                and c["telemetry"]["ubsan_passed"]
                and c["telemetry"]["guard_passed"]
                and c["telemetry"]["correctness_passed"]
                and c["telemetry"]["median_ms"] is not None
            ]
        if not valids:
            print(f"[Export] [{adapter.id}] No valid verified candidate found to export.")
            return result
        valids.sort(key=lambda c: c["telemetry"]["median_ms"])
        champ = valids[0]
        exported = export_static_library(Path(champ["code_path"]), run_dir / "export", adapter.kspec)
        result["champion_id"] = champ["id"]
        result["exported"] = {k: str(p) for k, p in exported.items()}
        print(f"\n[Export] [{adapter.id}] Champion `{champ['id']}` exported for C / Rust static linking:")
        for k, p in exported.items():
            print(f"  - {k:10s}: {p}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile declarative JSON kernel spec(s) with the Blackboard Swarm")
    parser.add_argument("--spec", required=True, help="Path (or comma-separated paths) to declarative kernel JSON spec(s)")
    parser.add_argument("--backend", default="auto", choices=["auto", "agy_bridge", "openai_compat", "gemini_http"])
    parser.add_argument("--run-name", default="")
    parser.add_argument("--parallel", action="store_true", help="Compile multiple specs concurrently (CPU eval serialized)")
    parser.add_argument("--max-parallel", type=int, default=3, help="Max concurrent specs when --parallel is active (default: 3)")
    parser.add_argument("--verify-only", action="store_true", help="Verify auto-fuzzer, oracle, and CPython baseline only")
    parser.add_argument("--export-static", action="store_true", help="Export champion as static .a + .h + Rust _ffi.rs")
    parser.add_argument("--suite-json", default="", help="Optional path to write multi-spec suite manifest JSON")
    args = parser.parse_args()

    spec_paths = [Path(s.strip()).resolve() for s in args.spec.split(",") if s.strip()]
    if not spec_paths:
        raise SystemExit("No spec files specified.")

    root = Path(__file__).resolve().parent
    multi = len(spec_paths) > 1
    results: list[dict[str, Any]] = []

    if args.parallel and multi:
        workers = max(1, min(len(spec_paths), args.max_parallel))
        print(
            f"=== Compiling {len(spec_paths)} kernel specs in PARALLEL (workers={workers} | "
            f"LLM concurrent | local CPU eval serialized & low-priority) ==="
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {
                ex.submit(
                    _compile_one,
                    sp,
                    root,
                    args.backend,
                    args.run_name,
                    multi,
                    args.verify_only,
                    args.export_static,
                ): sp
                for sp in spec_paths
            }
            for fut in concurrent.futures.as_completed(fut_map):
                sp = fut_map[fut]
                res = fut.result()
                results.append(res)
                print(f"*** FINISHED [{res['spec_id']}] -> {res['report_path']} ***")
        order = {str(sp): i for i, sp in enumerate(spec_paths)}
        results.sort(key=lambda r: order.get(r["spec_path"], 0))
    else:
        for sp in spec_paths:
            results.append(
                _compile_one(
                    sp,
                    root,
                    args.backend,
                    args.run_name,
                    multi,
                    args.verify_only,
                    args.export_static,
                )
            )

    if args.suite_json:
        out_p = Path(args.suite_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"runs": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Suite Manifest] Wrote {len(results)} run entries to {out_p}")


if __name__ == "__main__":
    main()
