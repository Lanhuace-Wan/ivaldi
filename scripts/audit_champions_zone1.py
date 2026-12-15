"""Exhaustive post-hoc audit: verify every surviving candidate in every canonical Melos run
against 100% of the final Zone-1 counterexample bank (including Red-Team cases added later in the run).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Project\llvm")
sys.path.insert(0, str(ROOT))

from compiler_swarm.blackboard import Counterexample  # noqa: E402
from compiler_swarm.evaluator import evaluate_candidate  # noqa: E402
from compiler_swarm.generic_compiler import GenericBenchmarkAdapter  # noqa: E402


def main() -> None:
    manifest = json.loads((ROOT / "runs" / "melos01_manifest.json").read_text(encoding="utf-8"))
    failures = 0
    for entry in manifest["runs"]:
        kid = entry["spec_id"]
        rdir = Path(entry["run_dir"])
        bb = json.loads((rdir / "blackboard.json").read_text(encoding="utf-8"))
        ces = [Counterexample(**ce) for ce in bb["counterexamples"]]
        adapter = GenericBenchmarkAdapter.from_json_file(ROOT / "specs" / f"{kid}.json")
        valids = [
            c
            for c in bb["candidates"].values()
            if c["island"] != "single_shot"
            and c["telemetry"]["compiled"]
            and c["telemetry"]["ubsan_passed"]
            and c["telemetry"]["guard_passed"]
            and c["telemetry"]["correctness_passed"]
            and c["telemetry"]["median_ms"] is not None
        ]
        valids.sort(key=lambda c: c["telemetry"]["median_ms"])
        if not valids:
            print(f"{kid:25s} | NO VALID SWARM CANDIDATES!")
            failures += 1
            continue
        for rank, cand in enumerate(valids, 1):
            tel = evaluate_candidate(
                adapter,
                Path(cand["code_path"]),
                rdir / "build",
                f"{cand['id']}_finalaudit",
                ces,
                rdir / "bench_payloads.json",
            )
            ok = tel.compiled and tel.ubsan_passed and tel.guard_passed and tel.correctness_passed
            if not ok:
                failures += 1
            detail = (tel.compile_error or tel.ubsan_error or tel.failed_case).splitlines()
            first_line = detail[0][:110] if detail else ""
            print(
                f"{kid:25s} | #{rank} {cand['id']:13s} | {cand['telemetry']['median_ms']:.3f}ms | "
                f"ALL {len(ces):2d} Zone-1 CEs + 4T Reentrancy -> ok={str(ok):5s} | {first_line}"
            )
    if failures > 0:
        raise SystemExit(f"Zone-1 / Reentrancy audit failed on {failures} candidate(s)!")


if __name__ == "__main__":
    main()
