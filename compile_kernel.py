"""Universal Declarative Kernel Compiler & Zero-LLM Deterministic Lockfile Builder CLI.

Compile ANY Python reference function(s) described by JSON kernel spec(s) into cross-device portable,
UBSan-verified, Red-Team-audited C + multi-ISA (`generic` / `x86-64-v3` / `x86-64-v4`) static `.a`
archives with runtime CPUID+XGETBV dispatch, C headers `.h`, Rust `extern "C"` FFI bindings (`_ffi.rs`),
and zero-LLM deterministic `ivaldi.lock.json` bundles.

Usage:
  # 1. Stochastic Swarm Forge + Multi-ISA Portable Export + Lockfile
  python compile_kernel.py --spec specs/fir_conv_dsp.json --export-static
  python compile_kernel.py --spec specs/a.json,specs/b.json --parallel --export-static --token-budget frugal

  # 2. Export & Verify Multi-ISA Portable Bundle from an Existing Blackboard Run (Zero-LLM)
  python compile_kernel.py --spec specs/melos_akima_pitch.json --from-run runs/melos01_melos_akima_pitch --export-static

  # 3. 100% Zero-LLM Offline Deterministic Rebuild & Multi-Tier Verification from Lockfile
  python compile_kernel.py --build-lock bundles/melos_akima_pitch/ivaldi.lock.json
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
from compiler_swarm.portability import build_from_lockfile
from compiler_swarm.scheduler import VALID_TOKEN_BUDGETS
from run_experiment import run_single_benchmark


def _export_from_run_dir(
    adapter: GenericBenchmarkAdapter,
    run_dir: Path,
    export_dir: Path,
    *,
    target_triple: str | None = None,
    ndk_root: str | None = None,
    verify_tiers: bool | None = None,
) -> tuple[str | None, dict[str, Path]]:
    bb_path = run_dir / "blackboard.json"
    if not bb_path.is_file():
        raise FileNotFoundError(f"blackboard.json not found in {run_dir}")
    bb_data = json.loads(bb_path.read_text(encoding="utf-8"))
    counterexamples = bb_data.get("counterexamples", [])

    def _resolve_code_path(raw_code_path: str, cid: str) -> Path:
        cand_local = run_dir / "candidates" / f"{cid}.c"
        if cand_local.is_file():
            return cand_local
        return Path(raw_code_path)

    def _is_candidate_valid(c: dict[str, Any]) -> bool:
        t = c.get("telemetry", {})
        return bool(
            t.get("compiled")
            and t.get("ubsan_passed")
            and t.get("guard_passed")
            and t.get("correctness_passed")
            and t.get("median_ms") is not None
        )

    swarm_valids = [c for c in bb_data["candidates"].values() if c["island"] != "single_shot" and _is_candidate_valid(c)]
    all_valids = [c for c in bb_data["candidates"].values() if _is_candidate_valid(c)]

    if not all_valids:
        print(f"[Export] [{adapter.id}] No valid verified candidate found in {run_dir}.")
        return None, {}

    total_ces = len(counterexamples)
    swarm_valids.sort(
        key=lambda c: (
            0 if int(c.get("telemetry", {}).get("verified_ce_count", 0)) >= total_ces else 1,
            c["telemetry"]["median_ms"],
        )
    )
    all_valids.sort(
        key=lambda c: (
            0 if (c["island"] != "single_shot" and int(c.get("telemetry", {}).get("verified_ce_count", 0)) >= total_ces) else (1 if c["island"] != "single_shot" else 2),
            c["telemetry"]["median_ms"],
        )
    )

    champ = swarm_valids[0] if swarm_valids else all_valids[0]
    champ_path = _resolve_code_path(champ["code_path"], champ["id"])
    fallbacks = [
        (c["id"], _resolve_code_path(c["code_path"], c["id"]))
        for c in all_valids
        if c["id"] != champ["id"]
    ]
    exported = export_static_library(
        champ_path,
        export_dir,
        adapter.kspec,
        fallback_sources=fallbacks,
        counterexamples=counterexamples,
        verify_tiers=verify_tiers,
        target_triple=target_triple,
        ndk_root=ndk_root,
    )
    return str(champ["id"]), exported


def _compile_one(
    spec_path: Path,
    root: Path,
    backend: str,
    run_name_prefix: str,
    multi: bool,
    verify_only: bool,
    export_static: bool,
    token_budget: str,
    from_run: str,
    export_dir_override: str,
    target_triple: str | None = None,
    ndk_root: str | None = None,
    no_verify_lock: bool = False,
) -> dict[str, Any]:
    adapter = GenericBenchmarkAdapter.from_json_file(spec_path)
    if from_run:
        run_dir = Path(from_run).resolve()
        report_path = run_dir / "report.md"
    else:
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
            token_budget=token_budget,
            ensure_portable=export_static,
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
        out_dir = (
            (Path(export_dir_override).resolve() / adapter.id if multi else Path(export_dir_override).resolve())
            if export_dir_override
            else (run_dir / "export")
        )
        if target_triple and not no_verify_lock:
            print(
                f"[WARN] Cross-target export (`{target_triple}`): skipping host ctypes runtime verification; "
                "verify on-device via `AdbEvalRunner`.",
                flush=True,
            )
        champ_id, exported = _export_from_run_dir(
            adapter,
            run_dir,
            out_dir,
            target_triple=target_triple,
            ndk_root=ndk_root,
            verify_tiers=(False if no_verify_lock else (None if target_triple else True)),
        )
        if champ_id is not None:
            result["champion_id"] = champ_id
            result["exported"] = {k: str(p) for k, p in exported.items()}
            print(
                f"\n[Portable Export] [{adapter.id}] Champion `{champ_id}` packaged as multi-ISA verified bundle:"
            )
            for k, p in exported.items():
                print(f"  - {k:10s}: {p}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile declarative JSON kernel spec(s) or deterministically rebuild zero-LLM `ivaldi.lock.json` bundles"
    )
    parser.add_argument("--spec", default="", help="Path (or comma-separated paths) to declarative kernel JSON spec(s)")
    parser.add_argument("--build-lock", default="", help="Zero-LLM deterministic rebuild & verification from an `ivaldi.lock.json` file")
    parser.add_argument("--from-run", default="", help="Export portable multi-ISA bundle directly from an existing run directory (Zero-LLM)")
    parser.add_argument("--export-dir", default="", help="Optional output directory for exported static library & lockfile bundle")
    parser.add_argument("--no-verify-lock", action="store_true", help="Skip host runtime DLL execution check during `--build-lock` or `--from-run` export (compile + ISA audit only)")
    parser.add_argument("--allow-toolchain-drift", action="store_true", help="Allow archive SHA-256 drift during `--build-lock` if compiler changed")
    parser.add_argument("--expected-lock-sha256", default=None, help="Optional expected LF-canonical SHA-256 of `ivaldi.lock.json` for external lock pinning")
    parser.add_argument("--target", default=None, help="Optional LLVM cross-compilation target triple (e.g. `aarch64-linux-android23`, `x86_64-linux-android23`)")
    parser.add_argument("--ndk-root", default=None, help="Optional Android NDK root directory (overrides `ANDROID_NDK_HOME` / `ANDROID_NDK_ROOT`)")
    parser.add_argument("--backend", default="auto", choices=["auto", "agy_bridge", "openai_compat", "gemini_http"])
    parser.add_argument("--token-budget", default="balanced", choices=list(VALID_TOKEN_BUDGETS), help="Token efficiency policy")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--parallel", action="store_true", help="Compile multiple specs concurrently (CPU eval serialized)")
    parser.add_argument("--max-parallel", type=int, default=3, help="Max concurrent specs when --parallel is active (default: 3)")
    parser.add_argument("--verify-only", action="store_true", help="Verify auto-fuzzer, oracle, and CPython baseline only")
    parser.add_argument("--export-static", action="store_true", help="Export portable multi-ISA static .a + .h + Rust _ffi.rs + ivaldi.lock.json")
    parser.add_argument("--suite-json", default="", help="Optional path to write multi-spec suite manifest JSON")
    args = parser.parse_args()

    if args.build_lock:
        lock_p = Path(args.build_lock).resolve()
        out_p = Path(args.export_dir).resolve() if args.export_dir else None
        built = build_from_lockfile(
            lock_p,
            out_dir=out_p,
            verify=not args.no_verify_lock,
            allow_drift=args.allow_toolchain_drift,
            expected_lock_sha256=args.expected_lock_sha256,
            target_triple=args.target,
            ndk_root=args.ndk_root,
        )
        print(f"[Zero-LLM Lock Build] Rebuilt `{lock_p}` -> {built['static_lib']}")
        print(f"  - Archive SHA-256 : {built['archive_sha256']}")
        print(f"  - Reproducible    : {built['reproducible_match_previous_lock']}")
        print(f"  - Compiled Tiers  : {built['tiers']}")
        if "verification" in built:
            print(f"  - Multi-Tier Proof: {built['verification']}")
        return

    spec_paths = [Path(s.strip()).resolve() for s in args.spec.split(",") if s.strip()]
    if not spec_paths:
        raise SystemExit("Either `--spec <path.json>` or `--build-lock <ivaldi.lock.json>` must be provided.")
    if args.from_run and len(spec_paths) > 1:
        raise SystemExit("`--from-run` supports a single `--spec` at a time.")

    root = Path(__file__).resolve().parent
    multi = len(spec_paths) > 1
    results: list[dict[str, Any]] = []

    if args.parallel and multi:
        workers = max(1, min(len(spec_paths), args.max_parallel))
        print(
            f"=== Compiling {len(spec_paths)} kernel specs in PARALLEL (workers={workers} | "
            f"budget={args.token_budget} | LLM concurrent | local CPU eval serialized & low-priority) ==="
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
                    args.token_budget,
                    args.from_run,
                    args.export_dir,
                    args.target,
                    args.ndk_root,
                    args.no_verify_lock,
                ): sp
                for sp in spec_paths
            }
            for fut in concurrent.futures.as_completed(fut_map):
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
                    args.token_budget,
                    args.from_run,
                    args.export_dir,
                    args.target,
                    args.ndk_root,
                    args.no_verify_lock,
                )
            )

    if args.suite_json:
        out_p = Path(args.suite_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"runs": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Suite Manifest] Wrote {len(results)} run entries to {out_p}")


if __name__ == "__main__":
    main()
