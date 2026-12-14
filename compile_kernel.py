"""Universal Declarative Kernel Compiler CLI.

Compile ANY Python reference function described by a JSON kernel spec into a hardware-optimized,
UBSan-verified, Red-Team-audited C + AVX-512 library, and optionally export a static `.a` archive,
C header `.h`, and Rust `extern "C"` FFI binding (`_ffi.rs`).

Usage:
  python compile_kernel.py --spec specs/polyphase_fir.json
  python compile_kernel.py --spec specs/polyphase_fir.json --export-static
  python compile_kernel.py --spec specs/polyphase_fir.json --verify-only
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

from compiler_swarm.generic_compiler import GenericBenchmarkAdapter
from compiler_swarm.ir_contract import export_static_library
from run_experiment import run_single_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile any declarative JSON kernel spec with the Blackboard Swarm")
    parser.add_argument("--spec", required=True, help="Path to declarative kernel JSON spec")
    parser.add_argument("--backend", default="auto", choices=["auto", "agy_bridge", "openai_compat", "gemini_http"])
    parser.add_argument("--run-name", default="")
    parser.add_argument("--verify-only", action="store_true", help="Verify auto-fuzzer, oracle, and CPython baseline only")
    parser.add_argument("--export-static", action="store_true", help="Export champion as static .a + .h + Rust _ffi.rs")
    args = parser.parse_args()

    spec_path = Path(args.spec).resolve()
    adapter = GenericBenchmarkAdapter.from_json_file(spec_path)
    root = Path(__file__).resolve().parent
    stamp = args.run_name or f"{adapter.id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    report_path = run_single_benchmark(
        spec=adapter,
        root=root,
        backend=args.backend,
        run_name=stamp,
        verify_only=args.verify_only,
    )

    if args.export_static and not args.verify_only:
        import json

        run_dir = report_path.parent
        bb_data = json.loads((run_dir / "blackboard.json").read_text(encoding="utf-8"))
        valids = [
            c for c in bb_data["candidates"].values()
            if c["island"] != "single_shot"
            and c["telemetry"]["compiled"]
            and c["telemetry"]["ubsan_passed"]
            and c["telemetry"]["guard_passed"]
            and c["telemetry"]["correctness_passed"]
            and c["telemetry"]["median_ms"] is not None
        ]
        if not valids:
            print("[Export] No valid Swarm champion found to export.")
            return
        valids.sort(key=lambda c: c["telemetry"]["median_ms"])
        champ = valids[0]
        exported = export_static_library(Path(champ["code_path"]), run_dir / "export", adapter.kspec)
        print(f"\n[Export] Champion `{champ['id']}` exported for C / Rust static linking:")
        for k, p in exported.items():
            print(f"  - {k:10s}: {p}")


if __name__ == "__main__":
    main()
