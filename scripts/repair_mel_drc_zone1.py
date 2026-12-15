"""Synchronize all Melos run blackboards under the strict reentrancy (.bss/.data-free + 4-thread)
and Zone-1 monotonic verification gates, repairing any non-reentrant champions in parallel via
Ivaldi's SwarmScheduler and transparently recording all repair tokens in `token_ledger.jsonl`.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Project\llvm")
sys.path.insert(0, str(ROOT))

from compiler_swarm.blackboard import Blackboard, Candidate, Counterexample, DeadEnd, Telemetry  # noqa: E402
from compiler_swarm.evaluator import evaluate_candidate  # noqa: E402
from compiler_swarm.generic_compiler import GenericBenchmarkAdapter  # noqa: E402
from compiler_swarm.ir_contract import export_static_library  # noqa: E402
from compiler_swarm.llm_client import LLMClient  # noqa: E402
from compiler_swarm.scheduler import SwarmScheduler  # noqa: E402
from compiler_swarm.token_telemetry import TokenCallRecord, TokenLedger  # noqa: E402
from run_experiment import write_markdown_report  # noqa: E402


def _load_run(run_dir: Path, spec: GenericBenchmarkAdapter) -> tuple[Blackboard, LLMClient, SwarmScheduler]:
    raw_bb = json.loads((run_dir / "blackboard.json").read_text(encoding="utf-8"))
    bb = Blackboard(run_dir=run_dir, spec=spec)
    bb.python_baseline_ms = raw_bb.get("python_baseline_ms")
    bb.python_scale_ms = raw_bb.get("python_scale_ms")
    bb.single_shot_id = raw_bb.get("single_shot_id")
    bb.counterexamples = [Counterexample(**ce) for ce in raw_bb.get("counterexamples", [])]
    bb.dead_ends = [DeadEnd(**de) for de in raw_bb.get("dead_ends", [])]
    bb.events = list(raw_bb.get("events", []))

    for cid, cd in raw_bb.get("candidates", {}).items():
        tel_dict = dict(cd["telemetry"])
        tel_dict.setdefault("verified_ce_count", 0)
        tel = Telemetry(**tel_dict)
        bb.candidates[cid] = Candidate(
            id=cd["id"],
            parent_id=cd["parent_id"],
            island=cd["island"],
            role=cd["role"],
            model_tier=cd["model_tier"],
            generation=cd["generation"],
            design_summary=cd["design_summary"],
            code_path=cd["code_path"],
            code_sha256=cd["code_sha256"],
            telemetry=tel,
            red_team_audited=bool(cd.get("red_team_audited", False)),
            red_team_notes=str(cd.get("red_team_notes", "")),
            prompt_tokens=cd.get("prompt_tokens", 0),
            completion_tokens=cd.get("completion_tokens", 0),
            total_tokens=cd.get("total_tokens", 0),
            llm_latency_s=cd.get("llm_latency_s", 0.0),
            created_at=cd.get("created_at", time.time()),
        )

    ledger_path = run_dir / "token_ledger.jsonl"
    ledger = TokenLedger(jsonl_path=ledger_path)
    if ledger_path.is_file():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = TokenCallRecord(**json.loads(ln))
                ledger._records.append(rec)
                ledger._seq = max(ledger._seq, rec.call_id)

    llm = LLMClient(backend="auto", ledger=ledger)
    llm.call_count = len(ledger._records)
    llm.total_latency_s = round(sum(r.latency_s for r in ledger._records), 3)
    for r in ledger._records:
        llm.tier_counts[r.tier] = llm.tier_counts.get(r.tier, 0) + 1

    sched = SwarmScheduler(spec, bb, llm, run_dir / "bench_payloads.json")
    sched._cand_seq = len(bb.candidates)
    return bb, llm, sched


def sync_and_repair_canonical_run(spec_id: str, run_dir: Path) -> str:
    spec = GenericBenchmarkAdapter.from_json_file(ROOT / "specs" / f"{spec_id}.json")
    bb, llm, sched = _load_run(run_dir, spec)

    # Fix historically mis-stamped manual red_team_audited flag on z1fix_fix_11 if present
    for c in bb.candidates.values():
        if c.id.startswith("z1fix") and c.red_team_notes.startswith("SURVIVED all "):
            c.red_team_audited = False

    # Re-evaluate EVERY currently-valid Swarm candidate under the strict reentrancy + misaligned-ptr + Zone-1 gate
    valids_before = bb.valid_candidates(exclude_single_shot=True)
    prior_fastest = valids_before[0] if valids_before else None
    prior_fastest_ms = prior_fastest.telemetry.median_ms if prior_fastest else None

    rejected_for_reentrancy: list[ tuple[Candidate, float, str] ] = []
    for cand in valids_before:
        old_ms = cand.telemetry.median_ms or 1e18
        tel = evaluate_candidate(
            spec=spec,
            c_source_path=Path(cand.code_path),
            build_dir=run_dir / "build",
            candidate_id=f"{cand.id}_reent_audit",
            counterexamples=bb.counterexamples,
            bench_payload_path=run_dir / "bench_payloads.json",
        )
        if tel.compiled and tel.ubsan_passed and tel.guard_passed and tel.correctness_passed:
            cand.telemetry.verified_ce_count = len(bb.counterexamples)
        else:
            err_msg = tel.compile_error or tel.ubsan_error or tel.failed_case
            cand.telemetry = tel
            cand.red_team_notes = f"REJECTED by Reentrancy/Zone-1 Gate: {err_msg[:220]}"
            bb.add_dead_end(
                DeadEnd(
                    candidate_id=cand.id,
                    island=cand.island,
                    role=cand.role,
                    summary=cand.design_summary,
                    failure_reason=cand.red_team_notes[:300],
                )
            )
            bb.diagnose_candidate(cand)
            rejected_for_reentrancy.append((cand, old_ms, err_msg))
            print(f"  [{spec_id}] Rejected non-reentrant `{cand.id}` (was {old_ms:.3f}ms): {err_msg.splitlines()[0][:110]}")

    bb.save()

    # If the previous #1 fastest champion was rejected for non-reentrancy (even if a slower fallback like algo_02 survived),
    # repair the fastest rejected champion via Ivaldi's real SwarmScheduler so we keep peak AVX-512 performance + 100% thread safety!
    cur_champ = bb.global_champion(exclude_single_shot=True)
    need_repair = (cur_champ is None) or (
        rejected_for_reentrancy
        and prior_fastest is not None
        and cur_champ.telemetry.median_ms is not None
        and prior_fastest_ms is not None
        and cur_champ.telemetry.median_ms > prior_fastest_ms * 1.25
    )

    if need_repair and rejected_for_reentrancy:
        rejected_for_reentrancy.sort(key=lambda item: item[1])
        target_cand, target_old_ms, err_detail = rejected_for_reentrancy[0]
        print(
            f"  [{spec_id}] Launching Ivaldi Swarm repair on `{target_cand.id}` ({target_old_ms:.3f}ms) "
            f"to eliminate mutable static buffers while preserving AVX-512 speed..."
        )
        c_code = Path(target_cand.code_path).read_text(encoding="utf-8")
        repaired = sched._run_with_fast_repair(
            prefix="reent",
            parent_id=target_cand.id,
            island=target_cand.island,
            role="post_redteam_repair",
            tier="frontier",
            generation=3,
            prompt=sched._build_fixer_prompt(target_cand, c_code, err_detail),
        )
        if repaired and repaired.is_valid:
            sched._print_candidate_line("Reentrant-Recovered", repaired)

    verified = sched.ensure_champion_verified_on_zone1()
    if verified is None:
        raise RuntimeError(f"[{spec_id}] No valid 100% reentrant & Zone-1 verified champion!")

    export_static_library(Path(verified.code_path), run_dir / "export", spec.kspec)
    sched._sync_token_telemetry()
    wall_est = max(600.0, llm.total_latency_s * 0.65)
    write_markdown_report(spec, bb, llm, wall_est)
    return (
        f"[{spec_id}] Champion `{verified.id}` ({verified.telemetry.median_ms:.3f} ms) "
        f"verified on all {len(bb.counterexamples)} Zone-1 CEs + 4-thread reentrancy & exported."
    )


def refresh_diagnostic_run_telemetry(run_dir: Path, spec_id: str) -> None:
    """Refresh `token_telemetry` (gen2_best_ms & normalized model labels) on pre-fix melos01 diagnostic runs."""
    if not (run_dir / "blackboard.json").is_file():
        return
    spec = GenericBenchmarkAdapter.from_json_file(ROOT / "specs" / f"{spec_id}.json")
    bb, llm, sched = _load_run(run_dir, spec)
    sched._sync_token_telemetry()
    if (run_dir / "report.md").is_file():
        write_markdown_report(spec, bb, llm, max(300.0, llm.total_latency_s * 0.65))


def main() -> None:
    manifest = json.loads((ROOT / "runs" / "melos01_manifest.json").read_text(encoding="utf-8"))
    entries = [(e["spec_id"], Path(e["run_dir"])) for e in manifest["runs"]]

    print("=== Parallel Reentrancy & Zone-1 Sync Across All 5 Canonical Melos Runs ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(sync_and_repair_canonical_run, kid, rdir) for kid, rdir in entries]
        for fut in concurrent.futures.as_completed(futs):
            print("  ->", fut.result())

    # Also normalize token telemetry rollups on pre-fix melos01 diagnostic runs preserved on disk
    refresh_diagnostic_run_telemetry(ROOT / "runs" / "melos01_melos_mel_drc", "melos_mel_drc")
    refresh_diagnostic_run_telemetry(ROOT / "runs" / "melos01_melos_growl_wave_mod", "melos_growl_wave_mod")
    print("[Done] All Melos runs synchronized, reentrancy-verified, and exported.")


if __name__ == "__main__":
    main()
