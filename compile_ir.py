"""Ivaldi Route-A CLI: Zero-Spec, Language-Agnostic LLVM IR (`opt`) Pass Orchestration & `llvm-mca` Swarm.

Directly ingests real C, C++, Rust, or raw LLVM IR (`.ll`/`.bc`) — NO hand-written JSON Spec
and NO hand-written Python Oracle required! Uses semantic-preserving LLVM New Pass Manager
pipelines + `-mllvm` tuning knobs + `llvm-mca` hot-loop bottleneck diagnostics + differential
checksum-verified execution against `default<O3>`, locking the winning pipeline into a
deterministic zero-LLM `ivaldi_ir.lock.json`.

Usage:
  # 1. Optimize a real C or Rust hotspot with LLM multi-island Pass-Ordering Swarm
  python compile_ir.py --input hot.c --func my_kernel --driver bench_driver.c --export-dir bundles/ir_hot
  python compile_ir.py --input hot.rs --func my_kernel --driver bench_driver.rs --export-dir bundles/ir_hot_rs

  # 2. Offline / CI deterministic Pass-Ordering sweep (Zero-LLM)
  python compile_ir.py --input hot.c --func my_kernel --driver bench_driver.c --no-llm

  # 3. Cross-target static `llvm-mca` optimization (e.g. Android ARM64)
  python compile_ir.py --input hot.c --func my_kernel --target aarch64-linux-android23 --mcpu cortex-a78 --static-only

  # 4. Zero-LLM deterministic rebuild from lockfile
  python compile_ir.py --rebuild-lock bundles/ir_hot/ivaldi_ir.lock.json --export-dir build_repro
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import math
import os
import re
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from compiler_swarm.ir_pipeline import (
    ALLOWED_LLC_FLAGS,
    ALLOWED_LLVM_ADAPTORS,
    ALLOWED_LLVM_PASSES,
    ALLOWED_OPT_FLAGS,
    IRCandidateResult,
    IROptPlan,
    emit_raw_ir,
    evaluate_ir_candidate,
    extract_function_ir,
    rebuild_from_ir_lockfile,
    resolve_concrete_target_and_cpu,
    summarize_ir_module,
    validate_mcpu_mattr,
    validate_opt_plan,
    write_ir_lockfile,
)
from compiler_swarm.llm_client import LLMClient, extract_json_payload
from compiler_swarm.token_telemetry import TokenLedger
from compiler_swarm.toolchain import resolve_llvm_ir_tools, resolve_toolchain

_URL_SECRET_RE = re.compile(r"https?://\S+", re.IGNORECASE)


def _sanitize_error_for_log(msg: str, limit: int = 160) -> str:
    cleaned = _URL_SECRET_RE.sub("<redacted-url>", (msg or "").replace("\r", " ").replace("\n", " "))
    return cleaned.strip()[:limit]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            f.flush()
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _deterministic_seed_plans() -> list[tuple[str, IROptPlan]]:
    """Curated orthogonal LLVM Pass & heuristic tuning plans (used in `--no-llm` or as warm seeds)."""
    return [
        (
            "island_vectorize",
            validate_opt_plan(
                "default<O3>",
                opt_flags=["-force-vector-width=8", "-force-vector-interleave=4", "-enable-interleaved-mem-accesses=true"],
                llc_flags=["-O3", "-align-all-blocks=5"],
                rationale="O3 + forced 8-wide vectorization & 4x interleave + 32B block alignment",
            ),
        ),
        (
            "island_vectorize",
            validate_opt_plan(
                "default<O3>",
                opt_flags=["-force-vector-width=4", "-force-vector-interleave=4", "-slp-threshold=-10"],
                llc_flags=["-O3", "-align-all-blocks=5"],
                rationale="O3 + 4-wide vectorization + 4x interleave + aggressive SLP threshold",
            ),
        ),
        (
            "island_unroll_licm",
            validate_opt_plan(
                "default<O3>",
                opt_flags=["-unroll-threshold=1200", "-unroll-allow-partial=true", "-unroll-runtime=true", "-licm-control-flow-hoisting=true"],
                llc_flags=["-O3", "-align-all-blocks=5"],
                rationale="O3 + aggressive partial/runtime unrolling & LICM control-flow hoisting",
            ),
        ),
        (
            "island_unroll_licm",
            validate_opt_plan(
                "default<O3>",
                opt_flags=["-enable-unroll-and-jam=true", "-unroll-and-jam-count=4", "-unroll-threshold=800"],
                llc_flags=["-O3", "-misched-cluster=true"],
                rationale="O3 + unroll-and-jam(4) for outer-loop register reuse + misched load/store clustering",
            ),
        ),
        (
            "island_phase_order",
            validate_opt_plan(
                "function(sroa,early-cse<memssa>,simplifycfg,loop-simplify,lcssa,loop-mssa(licm),loop(loop-rotate,indvars,loop-idiom),loop-unroll,instcombine,gvn,loop-vectorize,slp-vectorizer,vector-combine,instcombine,simplifycfg,dse,adce),default<O3>",
                opt_flags=["-unroll-threshold=600", "-inline-threshold=1000"],
                llc_flags=["-O3", "-align-all-blocks=5", "-lsr-complexity-limit=65536"],
                rationale="Custom early SROA/LICM/rotate/unroll/vectorize pre-pass followed by O3 cleanup + high LSR limit",
            ),
        ),
        (
            "island_phase_order",
            validate_opt_plan(
                "default<O3>",
                opt_flags=["-enable-loop-distribute=true", "-enable-loop-versioning-licm=true"],
                llc_flags=["-O3", "-enable-pipeliner=true", "-align-all-blocks=4"],
                rationale="O3 + loop distribution/versioning-LICM + software pipeliner",
            ),
        ),
    ]


def _rank_key_runtime(res: IRCandidateResult) -> tuple[int, float, int, float]:
    """Lower is better (runtime mode ONLY). Never mixes milliseconds with static MCA cycles in tier 0."""
    if (
        not res.is_valid
        or res.benchmark_mode == "static_mca_only"
        or res.median_ms is None
        or not math.isfinite(res.median_ms)
        or res.median_ms <= 0.0
    ):
        return (1, 1e18, 999999, 1e18)
    rt = res.mca.block_rthroughput if res.mca.block_rthroughput is not None else 1e9
    return (0, res.median_ms, res.mca.spill_count, rt)


def _rank_key_static(res: IRCandidateResult) -> tuple[int, int, float, int, float]:
    """Lower is better (`--static-only` MCA mode). Prefers hot-loop regions, lower Block RThroughput, fewer spills."""
    if not res.is_valid or not res.mca.ok:
        return (1, 9, 1e18, 999999, 1e18)
    region_tier = 0 if res.mca.region_kind == "hot_loop" else 1
    rt = res.mca.block_rthroughput if res.mca.block_rthroughput is not None else 1e9
    inv_ipc = (1.0 / res.mca.ipc) if (res.mca.ipc and res.mca.ipc > 0) else 1e9
    return (0, region_tier, rt, res.mca.spill_count, inv_ipc)


def _format_candidate_line(res: IRCandidateResult, baseline_ms: float | None) -> str:
    if not res.is_valid:
        return f"[{res.candidate_id}] INVALID: {res.error[:160]}"
    parts = [f"[{res.candidate_id}]"]
    if res.median_ms is not None:
        sp = f" ({baseline_ms / res.median_ms:.3f}x vs O3)" if (baseline_ms and res.median_ms > 0) else ""
        parts.append(f"median={res.median_ms:.3f}ms{sp}")
    if res.mca.ok:
        parts.append(f"MCA({res.mca.bottleneck_summary})")
    parts.append(f"passes={res.plan.passes[:90]}")
    if res.plan.opt_flags:
        parts.append(f"opt={res.plan.opt_flags}")
    if res.plan.llc_flags:
        parts.append(f"llc={res.plan.llc_flags}")
    return " | ".join(parts)


def _build_island_prompt(
    *,
    island: str,
    generation: int,
    ir_summary: dict[str, Any],
    baseline: IRCandidateResult,
    leaderboard: list[IRCandidateResult],
    dead_ends: list[tuple[str, str]],
    target_desc: str,
    proposals_count: int = 2,
) -> str:
    island_focus = {
        "island_vectorize": (
            "Focus on SIMD vectorization, loop/SLP vector widths (`-force-vector-width`, `-force-vector-interleave`), "
            "`-slp-threshold`, `-enable-interleaved-mem-accesses`, and "
            "vectorization-enabling passes (`loop-rotate`, `loop-versioning`, `loop-distribute`, `loop-vectorize`, `slp-vectorizer`, `vector-combine`)."
        ),
        "island_unroll_licm": (
            "Focus on loop unrolling, unroll-and-jam, register-pressure reduction (eliminating spills!), LICM, and "
            "scalar redundancy elimination (`-unroll-threshold`, `-unroll-count`, `-enable-unroll-and-jam`, "
            "`-unroll-and-jam-count`, `-licm-control-flow-hoisting`, `-enable-newgvn`, `sroa`, `licm`, `gvn`, `dse`)."
        ),
        "island_phase_order": (
            "Focus on custom New Pass Manager phase-ordering pipelines (e.g. early canonicalization + loop transforms before/after `default<O3>` "
            "or custom `function(...)` sequences), inlining thresholds (`-inline-threshold`), and `llc` backend scheduling "
            "(`-align-all-blocks`, `-align-all-functions`, `-enable-pipeliner`, `-misched-cluster`, `-lsr-complexity-limit`)."
        ),
    }[island]

    allowed_passes_str = ", ".join(sorted(ALLOWED_LLVM_PASSES))
    allowed_adaptors_str = ", ".join(sorted(ALLOWED_LLVM_ADAPTORS))
    allowed_opt_str = ", ".join(sorted(ALLOWED_OPT_FLAGS.keys()))
    allowed_llc_str = ", ".join(sorted(ALLOWED_LLC_FLAGS.keys()))

    lb_lines = "\n".join(
        f"  #{i} {_format_candidate_line(c, baseline.median_ms)}" for i, c in enumerate(leaderboard[:5], 1)
    )
    de_lines = "\n".join(f"  - {cid}: {reason[:160]}" for cid, reason in dead_ends[-6:]) or "  (none)"

    best = leaderboard[0] if leaderboard else baseline
    missed_str = "\n".join(f"  * {r}" for r in best.remarks_missed[:6]) or "  (none)"
    applied_str = "\n".join(f"  * {r}" for r in best.remarks_applied[:6]) or "  (none)"

    return f"""You are an expert LLVM Middle-End & Microarchitecture Compiler Engineer ({island}, Generation {generation}).
Your job is to propose {proposals_count} DISTINCT, valid LLVM New Pass Manager `opt` + `llc` optimization plans that outperform `default<O3>` on the target below.

=== TARGET & IR PROFILE ===
Target: {target_desc}
Target function: `{ir_summary['target_function']}` (defined functions: {ir_summary['defined_functions'][:8]})
IR stats: {ir_summary['instruction_count']} insns, {ir_summary['basic_blocks']} BBs, {ir_summary['phi_nodes']} phis, {ir_summary['memory_ops']} mem ops, {ir_summary['fp_ops']} fp ops, {ir_summary['vector_ops']} vector ops, {ir_summary['calls']} calls.

=== CURRENT LEADERBOARD (Baseline = default<O3>) ===
Baseline: {_format_candidate_line(baseline, baseline.median_ms)}
{lb_lines}

=== ZONE 3: LLVM-MCA & PASS-REMARK BOTTLENECK DIAGNOSIS (on current best `{best.candidate_id}`) ===
MCA Summary: {best.mca.bottleneck_summary or 'N/A'}
Spills / Reloads: {best.mca.spill_count} / {best.mca.reload_count}
Applied Remarks:
{applied_str}
Missed Optimization Remarks:
{missed_str}
Hot Loop ASM Snippet:
```asm
{best.mca.hot_loop_asm[:1800]}
```

=== ZONE 4: DEAD ENDS (DO NOT REPEAT) ===
{de_lines}

=== ISLAND MISSION ===
{island_focus}

=== STRICT ALLOWLISTS (ANY OTHER PASS OR FLAG WILL BE REJECTED FAIL-CLOSED) ===
- Adaptors: {allowed_adaptors_str}
- Passes: {allowed_passes_str}
- `opt_flags`: {allowed_opt_str}
- `llc_flags`: {allowed_llc_str}
- Note: Do NOT use fast-math or unsafe flags. Integer/enum flags MUST use `=value` syntax (e.g. `"-unroll-threshold=800"`, `"-force-vector-width=8"`, `"-align-all-blocks=5"`).

=== OUTPUT PROTOCOL ===
Respond with ONLY a valid JSON object (wrapped in ```json ... ```):
{{
  "plans": [
    {{
      "passes": "default<O3>",
      "opt_flags": ["-unroll-threshold=800"],
      "llc_flags": ["-O3", "-align-all-blocks=5"],
      "rationale": "1-sentence hypothesis targeting the MCA/remark bottleneck above"
    }}
  ]
}}
"""


def _extract_plans_from_llm(text: str, *, max_plans: int = 2) -> list[IROptPlan]:
    data = extract_json_payload(text)
    if not isinstance(data, dict):
        return []
    raw_plans = data.get("plans")
    if not isinstance(raw_plans, list):
        return []
    valid: list[IROptPlan] = []
    for item in raw_plans[: max(1, max_plans)]:
        if not isinstance(item, dict):
            continue
        passes_val = item.get("passes")
        opt_flags_val = item.get("opt_flags", [])
        llc_flags_val = item.get("llc_flags", [])
        rationale_val = item.get("rationale", "")
        if not isinstance(passes_val, str):
            continue
        if opt_flags_val is None:
            opt_flags_val = []
        if llc_flags_val is None:
            llc_flags_val = []
        if not isinstance(opt_flags_val, list) or not all(isinstance(x, str) for x in opt_flags_val):
            continue
        if not isinstance(llc_flags_val, list) or not all(isinstance(x, str) for x in llc_flags_val):
            continue
        try:
            plan = validate_opt_plan(
                passes_val,
                opt_flags_val,
                llc_flags_val,
                str(rationale_val or ""),
            )
            valid.append(plan)
        except Exception:
            continue
    return valid


def run_ir_optimization(
    *,
    input_path: Path,
    func_name: str | None,
    extract_func: bool,
    run_dir: Path,
    export_dir: Path | None,
    driver_path: Path | None,
    bench_cmd: str | None,
    static_only: bool,
    target_triple: str | None,
    ndk_root: str | None,
    llvm_bin_dir: str | None,
    mcpu: str,
    mattr: str,
    include_dirs: list[Path],
    extra_frontend_flags: list[str],
    extra_link_flags: list[str],
    checksum_rtol: float,
    checksum_atol: float,
    no_llm: bool,
    backend: str,
    generations: int,
) -> dict[str, Any]:
    if generations < 0:
        raise ValueError(f"`generations` must be >= 0, got {generations}")

    t_start = time.perf_counter()
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    build_dir = run_dir / "build"
    build_dir.mkdir(exist_ok=True)

    ir_tools = resolve_llvm_ir_tools(llvm_bin_dir=llvm_bin_dir)
    tc = resolve_toolchain(target_triple=target_triple, ndk_root=ndk_root)
    if not static_only and driver_path is not None and not tc.is_host_compatible():
        raise ValueError(
            f"Cannot execute local `--driver` for non-host target `{tc.target_triple}`. "
            "Use `--static-only` for cross-target `llvm-mca` optimization, or pass `--bench-cmd` (e.g. adb/SSH runner)."
        )

    if target_triple and mcpu == "native":
        mcpu = "cortex-a78" if tc.arch_family == "aarch64" else "x86-64-v3"
    else:
        _, mcpu = resolve_concrete_target_and_cpu(tc.target_triple, mcpu, ir_tools)
    mcpu, mattr = validate_mcpu_mattr(mcpu, mattr)

    raw_full_ll = run_dir / "raw_full.ll"
    emitted_ll, src_lang = emit_raw_ir(
        input_path,
        raw_full_ll,
        tc=tc,
        ir_tools=ir_tools,
        mcpu=mcpu,
        include_dirs=include_dirs,
        extra_frontend_flags=extra_frontend_flags,
    )

    if extract_func and func_name:
        raw_ll = extract_function_ir(emitted_ll, func_name, run_dir / "raw_extracted.ll", ir_tools=ir_tools)
    else:
        raw_ll = emitted_ll

    concrete_triple, mcpu = resolve_concrete_target_and_cpu(tc.target_triple, mcpu, ir_tools, raw_ll=raw_ll)
    ir_summary = summarize_ir_module(raw_ll, func_name=func_name)
    resolved_sym = func_name or ir_summary["target_function"] or input_path.stem
    target_desc = f"{concrete_triple or 'host-' + tc.arch_family} (mcpu={mcpu}, mattr={mattr or 'default'}, LLVM {ir_tools.llvm_version})"

    print("=== Ivaldi Route-A IR Pass Orchestrator ===", flush=True)
    print(f"  Input     : {input_path} (lang={src_lang}, func={resolved_sym})", flush=True)
    print(f"  Target    : {target_desc}", flush=True)
    print(
        f"  IR Stats  : {ir_summary['instruction_count']} insns, {ir_summary['basic_blocks']} BBs, "
        f"{ir_summary['memory_ops']} mem, {ir_summary['fp_ops']} fp",
        flush=True,
    )

    effective_driver = None if static_only else driver_path
    effective_cmd = None if static_only else bench_cmd
    is_static_mode = effective_driver is None and effective_cmd is None
    rank_fn = _rank_key_static if is_static_mode else _rank_key_runtime

    # 1. Baseline: `default<O3>` (Ground-Truth checksum & speed reference)
    base_plan = validate_opt_plan("default<O3>", [], ["-O3"], "Standard LLVM default<O3> baseline")
    baseline = evaluate_ir_candidate(
        raw_ll,
        base_plan,
        build_dir,
        "baseline_o3",
        ir_tools=ir_tools,
        tc=tc,
        symbol_name=resolved_sym,
        mcpu=mcpu,
        mattr=mattr,
        driver_path=effective_driver,
        bench_cmd_template=effective_cmd,
        expected_checksum=None,
        extra_link_flags=extra_link_flags,
    )
    if not baseline.is_valid:
        raise RuntimeError(f"Baseline `default<O3>` failed: {baseline.error}")
    if not is_static_mode:
        if not baseline.checksum or baseline.median_ms is None or baseline.median_ms <= 0.0:
            raise RuntimeError(
                f"Fail-closed baseline check failed in runtime mode: "
                f"median_ms={baseline.median_ms!r}, checksum={baseline.checksum!r}"
            )

    print(f"  [Baseline] {_format_candidate_line(baseline, baseline.median_ms)}", flush=True)
    expected_chk = None if is_static_mode else baseline.checksum

    all_results: list[IRCandidateResult] = [baseline]
    dead_ends: list[tuple[str, str]] = []
    seen_keys: dict[str, str] = {base_plan.canonical_key(): baseline.candidate_id}
    cand_seq = 0
    ledger = TokenLedger()

    def _persist_blackboard() -> None:
        cur_valids = sorted([r for r in all_results if r.is_valid], key=rank_fn)
        cur_champ = cur_valids[0] if cur_valids else baseline
        cur_speedup = (
            round(baseline.median_ms / cur_champ.median_ms, 4)
            if (baseline.median_ms and cur_champ.median_ms and cur_champ.median_ms > 0)
            else None
        )
        bb_payload = {
            "schema": "ivaldi.ir_blackboard/v1",
            "input_path": str(input_path),
            "source_language": src_lang,
            "symbol_name": resolved_sym,
            "target_triple": concrete_triple,
            "mcpu": mcpu,
            "mattr": mattr,
            "target_desc": target_desc,
            "ranking_basis": "static_mca_only" if is_static_mode else "runtime_median_ms",
            "llvm_version": ir_tools.llvm_version,
            "ir_summary": ir_summary,
            "baseline_id": baseline.candidate_id,
            "champion_id": cur_champ.candidate_id,
            "speedup_vs_o3": cur_speedup,
            "candidates": [asdict(r) for r in all_results],
            "dead_ends": [{"id": d[0], "reason": d[1]} for d in dead_ends],
            "token_telemetry": ledger.summarize(champion_speedup_vs_ss=cur_speedup) if (not no_llm and generations > 0) else {},
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        _atomic_write_json(run_dir / "ir_blackboard.json", bb_payload)

    def _eval_plan(island: str, plan: IROptPlan) -> IRCandidateResult | None:
        nonlocal cand_seq
        key = plan.canonical_key()
        if key in seen_keys:
            dead_ends.append((island, f"duplicate of `{seen_keys[key]}` ({plan.passes[:60]})"))
            return None
        cand_seq += 1
        cid = f"ir_{cand_seq:02d}_{island.replace('island_', '')}"
        seen_keys[key] = cid
        try:
            res = evaluate_ir_candidate(
                raw_ll,
                plan,
                build_dir,
                cid,
                ir_tools=ir_tools,
                tc=tc,
                symbol_name=resolved_sym,
                mcpu=mcpu,
                mattr=mattr,
                driver_path=effective_driver,
                bench_cmd_template=effective_cmd,
                expected_checksum=expected_chk,
                checksum_rtol=checksum_rtol,
                checksum_atol=checksum_atol,
                extra_link_flags=extra_link_flags,
            )
        except Exception as exc:
            err_s = _sanitize_error_for_log(f"{type(exc).__name__}: {exc}")
            res = IRCandidateResult(candidate_id=cid, plan=plan, compiled=False, error=err_s)
        all_results.append(res)
        if res.is_valid:
            print(f"  [PASS] {_format_candidate_line(res, baseline.median_ms)}", flush=True)
        else:
            dead_ends.append((cid, _sanitize_error_for_log(f"{plan.passes} {plan.opt_flags} -> {res.error}")))
            print(f"  [FAIL] {cid}: {_sanitize_error_for_log(res.error, 140)}", flush=True)
        return res

    # Always evaluate `default<O2>` as secondary anchor
    o2_plan = validate_opt_plan("default<O2>", [], ["-O2"], "Standard LLVM default<O2> reference")
    _eval_plan("anchor_o2", o2_plan)

    if no_llm or generations == 0:
        for island, plan in _deterministic_seed_plans():
            _eval_plan(island, plan)
        _persist_blackboard()
    else:
        llm = LLMClient(backend=backend, ledger=ledger)
        # Warm seed with 3 orthogonal baseline probes so Gen 1 LLM has rich MCA contrast
        for island, plan in _deterministic_seed_plans()[:3]:
            _eval_plan(island, plan)
        _persist_blackboard()

        islands = ("island_vectorize", "island_unroll_licm", "island_phase_order")
        for gen in range(1, generations + 1):
            valids = sorted([r for r in all_results if r.is_valid], key=rank_fn)
            print(f"\n--- Generation {gen}/{generations} (LLM 3-Island Concurrent Pass-Ordering Search) ---", flush=True)
            prompts = {
                isl: _build_island_prompt(
                    island=isl,
                    generation=gen,
                    ir_summary=ir_summary,
                    baseline=baseline,
                    leaderboard=valids,
                    dead_ends=dead_ends,
                    target_desc=target_desc,
                    proposals_count=2,
                )
                for isl in islands
            }
            proposed: list[tuple[str, IROptPlan]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(islands)) as ex:
                fut_by_island = {
                    isl: ex.submit(
                        llm.generate,
                        "fast" if gen == 1 else "frontier",
                        prompts[isl],
                        180,
                        role=f"ir_{isl}",
                        island=isl,
                        generation=gen,
                    )
                    for isl in islands
                }
                # Collect in deterministic island order so candidate IDs & tie-breaking are reproducible
                for isl in islands:
                    try:
                        resp = fut_by_island[isl].result()
                    except Exception as exc:
                        dead_ends.append((f"gen{gen}_{isl}", f"LLM exception: {_sanitize_error_for_log(type(exc).__name__)}"))
                        continue
                    if not resp.ok:
                        dead_ends.append((f"gen{gen}_{isl}", f"LLM error: {_sanitize_error_for_log(resp.error, 120)}"))
                        continue
                    plans = _extract_plans_from_llm(resp.text, max_plans=2)
                    if not plans:
                        dead_ends.append((f"gen{gen}_{isl}", "LLM returned 0 valid allowlisted plans"))
                        continue
                    for p in plans:
                        proposed.append((isl, p))

            for isl, plan in proposed:
                _eval_plan(isl, plan)
            _persist_blackboard()

    valids = sorted([r for r in all_results if r.is_valid], key=rank_fn)
    champion = valids[0]
    speedup = (
        round(baseline.median_ms / champion.median_ms, 4)
        if (baseline.median_ms and champion.median_ms and champion.median_ms > 0)
        else None
    )
    _persist_blackboard()

    lock_path: Path | None = None
    if export_dir is not None:
        lock_path = write_ir_lockfile(
            export_dir,
            raw_ll=raw_ll,
            source_language=src_lang,
            symbol_name=resolved_sym,
            target_triple=concrete_triple,
            mcpu=mcpu,
            mattr=mattr,
            ir_tools=ir_tools,
            baseline=baseline,
            champion=champion,
        )

    print("\n=== ROUTE-A IR OPTIMIZATION COMPLETE ===", flush=True)
    print(f"  Baseline O3 : {_format_candidate_line(baseline, baseline.median_ms)}", flush=True)
    print(f"  Champion    : {_format_candidate_line(champion, baseline.median_ms)}", flush=True)
    if speedup is not None:
        print(f"  Speedup     : {speedup:.3f}x vs default<O3>", flush=True)
    if lock_path:
        print(f"  IR Lockfile : {lock_path}", flush=True)

    return {
        "run_dir": str(run_dir),
        "baseline": asdict(baseline),
        "champion": asdict(champion),
        "speedup_vs_o3": speedup,
        "lockfile": str(lock_path) if lock_path else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ivaldi Route-A: Zero-Spec LLVM IR (`opt`) Pass Orchestration + `llvm-mca` Microarchitecture Swarm"
    )
    parser.add_argument("--input", default="", help="Source file (.c, .cpp, .rs, .ll, .bc)")
    parser.add_argument("--func", default=None, help="Hotspot function symbol name")
    parser.add_argument("--extract-func", action="store_true", help="Isolate `--func` via `llvm-extract` before optimizing")
    parser.add_argument("--driver", default=None, help="C/C++/Rust benchmark driver linked with compiled `.o`")
    parser.add_argument("--bench-cmd", default=None, help="Custom benchmark argv command template using {obj}/{asm}/{ll}/{dir}")
    parser.add_argument("--static-only", action="store_true", help="Rank purely by `llvm-mca` static throughput & spill count (no execution)")
    parser.add_argument("--target", default=None, help="LLVM target triple (e.g. `aarch64-linux-android23`)")
    parser.add_argument("--ndk-root", default=None, help="Android NDK root directory")
    parser.add_argument("--llvm-bin-dir", default=None, help="Explicit LLVM bin dir containing opt/llc/llvm-mca/llvm-extract")
    parser.add_argument("--mcpu", default="native", help="Target CPU for opt/llc/llvm-mca (default: native)")
    parser.add_argument("--mattr", default="", help="Target subtarget features (e.g. `+dotprod,+i8mm,+sve2`)")
    parser.add_argument("-I", "--include-dir", action="append", default=[], help="Extra C/C++ include directory")
    parser.add_argument("--frontend-flag", action="append", default=[], help="Extra Clang/rustc frontend flag")
    parser.add_argument("--link-flag", action="append", default=[], help="Extra linker flag for `--driver`")
    parser.add_argument("--checksum-rtol", type=float, default=1e-4, help="Float checksum relative tolerance vs default<O3>")
    parser.add_argument("--checksum-atol", type=float, default=1e-5, help="Float checksum absolute tolerance vs default<O3>")
    parser.add_argument("--no-llm", action="store_true", help="Deterministic offline curated pass sweep (Zero-LLM)")
    parser.add_argument("--backend", default="auto", choices=["auto", "agy_bridge", "openai_compat", "gemini_http"])
    parser.add_argument("--generations", type=int, default=2, help="Number of LLM Pass-Ordering generations (default: 2)")
    parser.add_argument("--run-dir", default="", help="Output directory for run artifacts & ir_blackboard.json")
    parser.add_argument("--export-dir", default="", help="Output directory for deterministic `ivaldi_ir.lock.json` bundle")
    parser.add_argument("--rebuild-lock", default="", help="Zero-LLM deterministic rebuild from `ivaldi_ir.lock.json`")
    parser.add_argument("--allow-drift", action="store_true", help="Allow SHA-256 drift if LLVM version differs during `--rebuild-lock`")
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Allow rebuilding an unverified `static_mca_only` lockfile during `--rebuild-lock`",
    )
    args = parser.parse_args()

    if args.rebuild_lock:
        out_p = Path(args.export_dir).resolve() if args.export_dir else Path(args.rebuild_lock).resolve().parent / "rebuilt"
        res = rebuild_from_ir_lockfile(
            Path(args.rebuild_lock),
            out_p,
            llvm_bin_dir=args.llvm_bin_dir,
            allow_drift=args.allow_drift,
            allow_unverified=args.allow_unverified,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    if not args.input:
        raise SystemExit("Either `--input <file>` or `--rebuild-lock <ivaldi_ir.lock.json>` is required.")

    in_p = Path(args.input).resolve()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    uniq = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(args.run_dir).resolve() if args.run_dir else (Path(__file__).resolve().parent / "runs" / f"ir_{in_p.stem}_{stamp}_{uniq}")
    export_dir = Path(args.export_dir).resolve() if args.export_dir else None

    run_ir_optimization(
        input_path=in_p,
        func_name=args.func,
        extract_func=args.extract_func,
        run_dir=run_dir,
        export_dir=export_dir,
        driver_path=Path(args.driver).resolve() if args.driver else None,
        bench_cmd=args.bench_cmd,
        static_only=args.static_only,
        target_triple=args.target,
        ndk_root=args.ndk_root,
        llvm_bin_dir=args.llvm_bin_dir,
        mcpu=args.mcpu,
        mattr=args.mattr,
        include_dirs=[Path(d) for d in args.include_dir],
        extra_frontend_flags=list(args.frontend_flag),
        extra_link_flags=list(args.link_flag),
        checksum_rtol=args.checksum_rtol,
        checksum_atol=args.checksum_atol,
        no_llm=args.no_llm,
        backend=args.backend,
        generations=args.generations,
    )


if __name__ == "__main__":
    main()
