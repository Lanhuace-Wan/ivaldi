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
from compiler_swarm.blackboard import Blackboard, _summarize_expected
from compiler_swarm.evaluator import CPU_EVAL_LOCK
from compiler_swarm.llm_client import LLMClient
from compiler_swarm.scheduler import VALID_TOKEN_BUDGETS, SwarmScheduler
from compiler_swarm.token_telemetry import TokenLedger


def write_markdown_report(spec: BenchmarkSpec, bb: Blackboard, llm: LLMClient | None, total_wall_s: float) -> Path:
    report_path = bb.run_dir / "report.md"
    ss = bb.candidates.get(bb.single_shot_id or "")
    champ = bb.global_champion(exclude_single_shot=True)

    lines: list[str] = []
    lines.append(f"# LLM Blackboard Swarm Compiler — {spec.quadrant} (`{spec.id}`)\n")
    lines.append(f"- **Title**: {spec.title}")
    lines.append(f"- **Workloads**: primary `{spec.primary_label}` | scaling `{spec.scale_label}`")
    if llm:
        sp_ss = (
            (ss.telemetry.median_ms / champ.telemetry.median_ms)
            if (ss and ss.is_valid and champ and champ.is_valid and champ.telemetry.median_ms)
            else None
        )
        sp_py = (
            (bb.python_baseline_ms / champ.telemetry.median_ms)
            if (bb.python_baseline_ms and champ and champ.is_valid and champ.telemetry.median_ms)
            else None
        )
        lineage: set[str] = set()
        cur_c = champ
        while cur_c is not None and cur_c.id not in lineage:
            lineage.add(cur_c.id)
            cur_c = bb.candidates.get(cur_c.parent_id) if cur_c.parent_id else None
        valids_ns = bb.valid_candidates(exclude_single_shot=True)
        g1_ms = min((c.telemetry.median_ms for c in valids_ns if c.generation == 1 and c.telemetry.median_ms), default=None)
        g2_ms = min((c.telemetry.median_ms for c in valids_ns if c.generation == 2 and c.telemetry.median_ms), default=None)
        g3_ms = min((c.telemetry.median_ms for c in valids_ns if c.generation >= 3 and c.telemetry.median_ms), default=None)
        tok_sum = llm.ledger.summarize(
            champion_speedup_vs_ss=sp_ss,
            champion_speedup_vs_py=sp_py,
            champion_lineage_ids=lineage or None,
            gen1_best_ms=g1_ms,
            gen2_best_ms=g2_ms,
            gen3_best_ms=g3_ms,
        )
        bb.set_token_telemetry(tok_sum)
        lines.append(
            f"- **Backend**: `{llm.backend}` | LLM calls: `{llm.call_count}` ({llm.tier_counts}) | "
            f"Tokens: `{tok_sum['total_tokens']:,}` (in `{tok_sum['prompt_tokens']:,}` / out `{tok_sum['completion_tokens']:,}`, "
            f"source={tok_sum['usage_sources']}) | Wall time: `{total_wall_s:.1f}s`"
        )
    else:
        tok_sum = None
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
        tp_s = f"{t.throughput:.1f}" if t.throughput is not None else "—"
        sc_s = f"{t.scale_median_ms:.3f}" if t.scale_median_ms is not None else "—"
        sr_s = f"{t.scaling_ratio:.2f}x" if t.scaling_ratio is not None else "—"
        lines.append(
            f"| **Single-Shot LLM -> C `-O3`** (`{ss.id}`) | {t.median_ms:.3f} | {tp_s} | "
            f"{sc_s} | {sr_s} | {py_prim/t.median_ms:.0f}x | 1.00x | "
            f"{t.asm_ymm_insns} / {t.asm_zmm_insns} | Baseline |"
        )

    for c in bb.valid_candidates(exclude_single_shot=True):
        t = c.telemetry
        vs_ss = f"{ss_prim / t.median_ms:.2f}x" if (ss_prim and t.median_ms) else "—"
        vs_py = f"{py_prim / t.median_ms:.0f}x" if t.median_ms else "—"
        med_s = f"{t.median_ms:.3f}" if t.median_ms is not None else "—"
        tp_s = f"{t.throughput:.1f}" if t.throughput is not None else "—"
        sc_s = f"{t.scale_median_ms:.3f}" if t.scale_median_ms is not None else "—"
        sr_s = f"{t.scaling_ratio:.2f}x" if t.scaling_ratio is not None else "—"
        tag = "🏆 " if (champ and c.id == champ.id) else ""
        rt = (
            c.red_team_notes[:42]
            if c.red_team_audited
            else (c.red_team_notes[:42] if c.red_team_notes else f"Zone-1 ({t.verified_ce_count} CEs)")
        )
        lines.append(
            f"| {tag}**{c.island}** (`{c.id}`, G{c.generation}) | {med_s} | {tp_s} | "
            f"{sc_s} | {sr_s} | {vs_py} | **{vs_ss}** | "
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
            lines.append(f"- **`{ce.id}`**: {ce.description} (`expected={_summarize_expected(ce.expected)}`)")

    if tok_sum and tok_sum["total_calls"] > 0:
        lines.append("\n## 5. Token Consumption & Efficiency Telemetry\n")
        sp10k_ss = f"{tok_sum['speedup_vs_ss_per_10k_tokens']:.2f}x" if tok_sum["speedup_vs_ss_per_10k_tokens"] is not None else "—"
        sp10k_py = f"{tok_sum['speedup_vs_py_per_10k_tokens']:.1f}x" if tok_sum["speedup_vs_py_per_10k_tokens"] is not None else "—"
        lines.append(
            f"- **Totals**: `{tok_sum['total_tokens']:,}` tokens (`prompt={tok_sum['prompt_tokens']:,}`, "
            f"`completion={tok_sum['completion_tokens']:,}`, `reasoning={tok_sum['reasoning_tokens']:,}`) | "
            f"Est. Saved: `{tok_sum.get('estimated_tokens_saved', 0):,}` (`{tok_sum.get('token_optimizations', {})}`) | "
            f"Prompt/Completion Ratio: `{tok_sum['prompt_to_completion_ratio']:.2f}x` | "
            f"Raw Chars: `in={tok_sum['prompt_chars']:,} / out={tok_sum['completion_chars']:,}`"
        )
        lines.append(
            f"- **Efficiency & Waste**: `Speedup(vs SS) / 10k tokens = {sp10k_ss}` | "
            f"`Speedup(vs Py) / 10k tokens = {sp10k_py}` | "
            f"`First-Pass Valid = {tok_sum.get('first_pass_valid_calls', 0)}/{tok_sum.get('primary_synthesis_calls', 0)} ({tok_sum.get('first_pass_valid_rate_pct', 0.0)}%)` | "
            f"`Champion Lineage = {tok_sum.get('champion_lineage_tokens', 0):,} ({tok_sum.get('champion_lineage_pct', 0.0)}%)` | "
            f"`Rework (FastFixer) = {tok_sum['rework_tokens']:,} ({tok_sum['rework_pct']}%)` | "
            f"`Wasted (Fail/Err) = {tok_sum['wasted_tokens']:,} ({tok_sum['wasted_pct']}%)` | "
            f"`Red-Team = {tok_sum['redteam_tokens']:,} ({tok_sum['redteam_pct']}%, breaks={tok_sum.get('redteam_break_calls', 0)}/{tok_sum.get('redteam_calls', 0)})`"
        )
        lines.append("\n### Breakdown by Role\n")
        lines.append("| Role | Calls | Prompt Tok | Completion Tok | Total Tok | Share | LLM Time (s) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for role_name, g in sorted(tok_sum["by_role"].items(), key=lambda kv: -kv[1]["total_tokens"]):
            lines.append(
                f"| `{role_name}` | {g['calls']} | {g['prompt_tokens']:,} | {g['completion_tokens']:,} | "
                f"**{g['total_tokens']:,}** | {g['share_pct']}% | {g['latency_s']:.1f} |"
            )

        lines.append("\n### Breakdown by Generation & Tier\n")
        lines.append("| Bucket | Calls | Prompt Tok | Completion Tok | Total Tok | Share | LLM Time (s) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, g in sorted(tok_sum["by_generation"].items()):
            lines.append(
                f"| Gen `{k}` | {g['calls']} | {g['prompt_tokens']:,} | {g['completion_tokens']:,} | "
                f"{g['total_tokens']:,} | {g['share_pct']}% | {g['latency_s']:.1f} |"
            )
        for k, g in sorted(tok_sum["by_tier"].items()):
            lines.append(
                f"| Tier `{k}` | {g['calls']} | {g['prompt_tokens']:,} | {g['completion_tokens']:,} | "
                f"{g['total_tokens']:,} | {g['share_pct']}% | {g['latency_s']:.1f} |"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_single_benchmark(
    spec: BenchmarkSpec,
    root: Path,
    backend: str,
    run_name: str,
    verify_only: bool,
    *,
    token_budget: str = "balanced",
    ensure_portable: bool = False,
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

    ledger = TokenLedger(jsonl_path=run_dir / "token_ledger.jsonl")
    llm = LLMClient(backend=backend, ledger=ledger)
    print(f"[Setup] LLM backend initialized: {llm.backend} (token_budget={token_budget}, ledger: {ledger.jsonl_path.name})")
    sched = SwarmScheduler(spec, bb, llm, bench_path, token_budget=token_budget)

    # 1. Baseline 1: Single-Shot LLM -> Portable C11 (-O3)
    sched.run_single_shot_baseline()

    # 2. Swarm Gen 1: 3 Orthogonal Specialist Islands
    sched.run_generation_1_islands()

    # 3. White-Box Red-Team Gate on Gen 1 Champion (deferred to single final pass when token_budget == 'frugal')
    champ1 = bb.global_champion(exclude_single_shot=True)
    if champ1 and token_budget != "frugal":
        sched.run_red_team_attack(champ1)
    elif champ1 and token_budget == "frugal":
        ledger.record_saving("frugal_single_redteam_gate", 15000, champ1.id)

    # 4. Swarm Gen 2: Hot-Loop ASM-Guided Micro-arch Refinement & Cross-Island Crossover
    sched.run_generation_2_evolve_and_crossover()

    # 5. Final White-Box Red-Team Gate & Full Zone-1 Monotonic Verification on Champion
    tried_repair_ids: set[str] = set()
    champ_final = sched.ensure_champion_verified_on_zone1()
    if champ_final and not champ_final.red_team_audited:
        survived, _ = sched.run_red_team_attack(champ_final)
        if not survived:
            tried_repair_ids.add(champ_final.id)
            print("\n[Post-RedTeam Recovery] Repairing broken champion against new Zone 1 counterexamples...")
            c_code = Path(champ_final.code_path).read_text(encoding="utf-8")
            err = champ_final.telemetry.ubsan_error or champ_final.telemetry.failed_case or champ_final.telemetry.compile_error
            allow_p = len(c_code.splitlines()) >= 55
            repaired = sched._run_with_fast_repair(
                prefix="rtfix",
                parent_id=champ_final.id,
                island=champ_final.island,
                role="post_redteam_repair",
                tier="frontier",
                generation=3,
                prompt=sched._build_fixer_prompt(champ_final, c_code, err, allow_patch=allow_p),
                base_code_for_patch=c_code if allow_p else None,
            )
            if repaired and repaired.is_valid:
                sched._print_candidate_line("Recovered", repaired)
                # Audit newly repaired champion if its SHA differs
                if not repaired.red_team_audited:
                    sched.run_red_team_attack(repaired)
            champ_final = sched.ensure_champion_verified_on_zone1()

    # Fallback Zone-1 recovery on best runner-up if all Swarm candidates were broken by Zone-1 sync
    if champ_final is None:
        fallback = sched.best_repairable_broken_candidate(exclude_ids=tried_repair_ids)
        if fallback is not None:
            print(f"\n[Zone-1 Fallback Recovery] Repairing fastest broken runner-up `{fallback.id}` against full Zone-1 bank...")
            c_code = Path(fallback.code_path).read_text(encoding="utf-8")
            err = fallback.telemetry.ubsan_error or fallback.telemetry.failed_case or fallback.telemetry.compile_error
            allow_p2 = len(c_code.splitlines()) >= 55
            repaired2 = sched._run_with_fast_repair(
                prefix="z1fix",
                parent_id=fallback.id,
                island=fallback.island,
                role="post_redteam_repair",
                tier="frontier",
                generation=3,
                prompt=sched._build_fixer_prompt(fallback, c_code, err, allow_patch=allow_p2),
                base_code_for_patch=c_code if allow_p2 else None,
            )
            if repaired2 and repaired2.is_valid:
                sched._print_candidate_line("Zone1-Recovered", repaired2)
            sched.ensure_champion_verified_on_zone1()

    if ensure_portable:
        sched.ensure_portable_fallback_candidate()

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
    parser.add_argument("--token-budget", default="balanced", choices=list(VALID_TOKEN_BUDGETS), help="Token efficiency budget mode")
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
                futs[
                    ex.submit(
                        run_single_benchmark,
                        spec,
                        root,
                        args.backend,
                        rname,
                        args.verify_only,
                        token_budget=args.token_budget,
                    )
                ] = spec.id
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
            run_single_benchmark(spec, root, args.backend, rname, args.verify_only, token_budget=args.token_budget)


if __name__ == "__main__":
    main()
