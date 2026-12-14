"""CLI Entrypoint: 4-Quadrant LLM Blackboard Swarm Compiler Benchmark Harness.

Usage:
  python run_experiment.py --list
  python run_experiment.py --benchmark q2_stencil_fusion
  python run_experiment.py --benchmark all --verify-only   # Fast oracle & CPython baseline self-test
  python run_experiment.py --benchmark all                 # Full 4-quadrant live Swarm ablation suite
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import time
from pathlib import Path

from compiler_swarm.benchmarks.base import BenchmarkSpec
from compiler_swarm.benchmarks.registry import BENCHMARKS, get_benchmark
from compiler_swarm.blackboard import Blackboard
from compiler_swarm.evaluator import CPU_EVAL_LOCK
from compiler_swarm.llm_client import LLMClient
from compiler_swarm.scheduler import SwarmScheduler


def write_markdown_report(spec: BenchmarkSpec, bb: Blackboard, llm: LLMClient | None, total_wall_s: float) -> Path:
    report_path = bb.run_dir / "report.md"
    ss = bb.candidates.get(bb.single_shot_id or "")
    champ = bb.global_champion(exclude_single_shot=True)

    lines: list[str] = []
    lines.append(f"# LLM Blackboard Swarm Compiler — {spec.quadrant} (`{spec.id}`)\n")
    lines.append(f"- **Title**: {spec.title}")
    lines.append(f"- **Workloads**: primary `{spec.primary_label}` | scaling `{spec.scale_label}`")
    if llm:
        lines.append(
            f"- **Backend**: `{llm.backend}` | LLM calls: `{llm.call_count}` ({llm.tier_counts}) | Wall time: `{total_wall_s:.1f}s`"
        )
    lines.append(
        f"- **Oracle Test Bank (Zone 1)**: `{len(bb.counterexamples)}` total cases "
        f"(`{sum(1 for c in bb.counterexamples if c.source == 'red_team')}` Red-Team adversarial)\n"
    )

    lines.append("## 1. Headline Ablation Results\n")
    lines.append(
        f"| Configuration | Primary (ms) | Throughput ({spec.throughput_unit}) | Scale (ms) | "
        f"{spec.scale_ratio_name} | vs CPython | vs Single-Shot C `-O3` | SIMD (YMM/ZMM) | Red-Team |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |")

    py_prim = bb.python_baseline_ms or 1.0
    py_scale = bb.python_scale_ms or 1.0
    ss_prim = ss.telemetry.median_ms if (ss and ss.is_valid and ss.telemetry.median_ms) else None

    lines.append(
        f"| **CPython Reference** | {py_prim:.2f} | — | "
        f"{py_scale:.2f} | {py_scale/py_prim:.2f}x | 1.0x | — | 0 / 0 | Oracle |"
    )

    if ss and ss.is_valid and ss.telemetry.median_ms:
        t = ss.telemetry
        lines.append(
            f"| **Single-Shot LLM -> C `-O3`** (`{ss.id}`) | {t.median_ms:.3f} | {t.throughput:.1f} | "
            f"{t.scale_median_ms:.3f} | {t.scaling_ratio:.2f}x | {py_prim/t.median_ms:.0f}x | 1.00x | "
            f"{t.asm_ymm_insns} / {t.asm_zmm_insns} | Baseline |"
        )

    for c in bb.valid_candidates(exclude_single_shot=True):
        t = c.telemetry
        vs_ss = f"{ss_prim / t.median_ms:.2f}x" if (ss_prim and t.median_ms) else "—"
        tag = "🏆 " if (champ and c.id == champ.id) else ""
        rt = c.red_team_notes[:42] if c.red_team_audited else "—"
        lines.append(
            f"| {tag}**{c.island}** (`{c.id}`, G{c.generation}) | {t.median_ms:.3f} | {t.throughput:.1f} | "
            f"{t.scale_median_ms:.3f} | {t.scaling_ratio:.2f}x | {py_prim/t.median_ms:.0f}x | **{vs_ss}** | "
            f"{t.asm_ymm_insns} / {t.asm_zmm_insns} | {rt} |"
        )

    lines.append("\n## 2. Candidate Lineage & Design Summaries\n")
    for c in bb.candidates.values():
        status = "PASS" if c.is_valid else "FAIL"
        ms_str = f"{c.telemetry.median_ms:.3f} ms" if c.telemetry.median_ms else "N/A"
        lines.append(
            f"- **`{c.id}`** (`{c.island}` / `{c.role}` / `{c.model_tier}` / parent=`{c.parent_id}`): "
            f"**{status}** ({ms_str}) — {c.design_summary}"
        )

    if bb.dead_ends:
        lines.append("\n## 3. Zone 4 Dead-End Ledger\n")
        for de in bb.dead_ends:
            lines.append(f"- **`{de.candidate_id}`** (`{de.island}`): {de.summary} — `{de.failure_reason[:180]}`")

    red_ces = [ce for ce in bb.counterexamples if ce.source == "red_team"]
    if red_ces:
        lines.append("\n## 4. Red-Team Adversarial Counterexamples Promoted to Zone 1\n")
        for ce in red_ces:
            lines.append(f"- **`{ce.id}`**: {ce.description} (`expected={ce.expected}`)")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_single_benchmark(
    spec: BenchmarkSpec,
    root: Path,
    backend: str,
    run_name: str,
    verify_only: bool,
) -> Path:
    stamp = run_name or f"{spec.id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = root / "runs" / stamp

    t_start = time.perf_counter()
    print(f"\n============================================================")
    print(f"Benchmark: {spec.id} [{spec.quadrant}] — {spec.title}")
    print(f"Run dir:   {run_dir}")
    print(f"============================================================")

    bb = Blackboard(run_dir=run_dir, spec=spec)

    print(f"[{spec.id}] Building seed adversarial oracle bank (Zone 1)...")
    with CPU_EVAL_LOCK:
        for ce in spec.build_seed_counterexamples():
            bb.add_counterexample(ce)
        print(f"  [{spec.id}] Seed cases verified against pure Python oracle: {len(bb.counterexamples)}")

        print(f"[{spec.id}] Generating multi-scale benchmark payloads & measuring CPython baseline...")
        bench_path = run_dir / "bench_payloads.json"
        _, py_prim_ms, py_scale_ms = spec.prepare_benchmark_payloads(bench_path)
    bb.python_baseline_ms = py_prim_ms
    bb.python_scale_ms = py_scale_ms
    bb.save()
    print(
        f"  [{spec.id} Baseline 0] CPython: primary={py_prim_ms:.1f} ms | scale={py_scale_ms:.1f} ms "
        f"({spec.scale_ratio_name}={py_scale_ms / py_prim_ms:.2f}x)"
    )

    if verify_only:
        total_wall = time.perf_counter() - t_start
        report = write_markdown_report(spec, bb, None, total_wall)
        print(f"  [Verify-Only OK] Completed in {total_wall:.1f}s -> {report}")
        return report

    llm = LLMClient(backend=backend)
    print(f"[Setup] LLM backend initialized: {llm.backend}")
    sched = SwarmScheduler(spec, bb, llm, bench_path)

    # 1. Baseline 1: Single-Shot LLM -> C (-O3)
    sched.run_single_shot_baseline()

    # 2. Swarm Gen 1: 3 Orthogonal Specialist Islands
    sched.run_generation_1_islands()

    # 3. Mandatory White-Box Red-Team Gate on Gen 1 Champion
    champ1 = bb.global_champion(exclude_single_shot=True)
    if champ1:
        sched.run_red_team_attack(champ1)

    # 4. Swarm Gen 2: ASM-Guided Micro-arch Refinement & Cross-Island Crossover
    sched.run_generation_2_evolve_and_crossover()

    # 5. Final White-Box Red-Team Gate on New Champion
    champ_final = bb.global_champion(exclude_single_shot=True)
    if champ_final and not champ_final.red_team_audited:
        survived, _ = sched.run_red_team_attack(champ_final)
        if not survived:
            print("\n[Post-RedTeam Recovery] Repairing broken champion against new Zone 1 counterexamples...")
            c_code = Path(champ_final.code_path).read_text(encoding="utf-8")
            err = champ_final.telemetry.ubsan_error or champ_final.telemetry.failed_case
            repaired = sched._run_with_fast_repair(
                prefix="rtfix",
                parent_id=champ_final.id,
                island=champ_final.island,
                role="post_redteam_repair",
                tier="frontier",
                generation=3,
                prompt=sched._build_fixer_prompt(champ_final, c_code, err),
            )
            if repaired and repaired.is_valid:
                sched._print_candidate_line("Recovered", repaired)

    total_wall = time.perf_counter() - t_start
    report_path = write_markdown_report(spec, bb, llm, total_wall)
    print(f"\n=== [{spec.id}] Complete in {total_wall:.1f}s -> {report_path} ===")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Quadrant LLM Blackboard Swarm Compiler Benchmark Harness")
    parser.add_argument("--list", action="store_true", help="List all registered benchmarks across the 4 quadrants")
    parser.add_argument("--benchmark", default="q1_approx_match", help="Benchmark ID, comma-separated IDs, or 'all'")
    parser.add_argument("--backend", default="auto", choices=["auto", "agy_bridge", "openai_compat", "gemini_http"])
    parser.add_argument("--run-name", default="")
    parser.add_argument("--parallel", action="store_true", help="Run multiple benchmarks concurrently (LLM wait parallel, local CPU eval strictly serialized)")
    parser.add_argument("--verify-only", action="store_true", help="Verify oracles & CPython baselines without calling LLMs")
    args = parser.parse_args()

    if args.list:
        print("Registered 4-Quadrant Benchmarks:")
        for bid, spec in BENCHMARKS.items():
            print(f"  - {bid:20s} [{spec.quadrant:17s}] {spec.title} (primary: {spec.primary_label})")
        return

    root = Path(__file__).resolve().parent
    if args.benchmark == "all":
        targets = list(BENCHMARKS.values())
    else:
        targets = [get_benchmark(b.strip()) for b in args.benchmark.split(",") if b.strip()]

    if args.parallel and len(targets) > 1:
        print(f"=== Running {len(targets)} benchmarks in PARALLEL (LLM concurrent | local CPU eval serialized & low-priority) ===")
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as ex:
            futs = {}
            for spec in targets:
                rname = f"{args.run_name}_{spec.id}" if args.run_name else ""
                futs[ex.submit(run_single_benchmark, spec, root, args.backend, rname, args.verify_only)] = spec.id
            for fut in concurrent.futures.as_completed(futs):
                bid = futs[fut]
                try:
                    rp = fut.result()
                    print(f"*** FINISHED [{bid}] -> {rp} ***")
                except Exception as exc:
                    print(f"*** ERROR [{bid}]: {exc} ***")
    else:
        for spec in targets:
            rname = f"{args.run_name}_{spec.id}" if (args.run_name and len(targets) > 1) else args.run_name
            run_single_benchmark(spec, root, args.backend, rname, args.verify_only)


if __name__ == "__main__":
    main()
