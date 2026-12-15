"""Benchmark-Agnostic Bottleneck-Routed Multi-Island Blackboard Swarm Scheduler."""

from __future__ import annotations

import concurrent.futures
import hashlib
import threading
from pathlib import Path

from .benchmarks.base import BenchmarkSpec
from .blackboard import Blackboard, Candidate, Counterexample, DeadEnd
from .evaluator import evaluate_candidate, verify_candidate_incremental
from .llm_client import (
    LLMClient,
    extract_c_and_summary,
    extract_c_or_apply_patch,
    extract_json_payload,
)
from .token_telemetry import estimate_tokens

VALID_TOKEN_BUDGETS = ("balanced", "frugal", "max")


def _fmt_num(val: float | None, fmt: str = ".3f", suffix: str = "") -> str:
    return f"{val:{fmt}}{suffix}" if val is not None else "N/A"


def _output_protocol(symbol_name: str) -> str:
    return f"""
OUTPUT PROTOCOL (CRITICAL — overrides any brevity/30-line instruction):
1. Start with a single line:
   DESIGN_SUMMARY: <concise 1-sentence description of algorithm & SIMD/micro-arch technique>
2. Follow with ONE complete, self-contained C source code block inside ```c ... ``` fences.
   Do NOT omit headers, helper functions, or contract guard checks. Do NOT paste placeholders.
   Export the exact C ABI function `{symbol_name}(...)` specified in the contract (using `IVALDI_EXPORT` or `__declspec(dllexport)` on Windows).
""".strip()


def _repair_protocol(symbol_name: str, *, allow_patch: bool) -> str:
    if not allow_patch:
        return _output_protocol(symbol_name)
    return f"""
REPAIR OUTPUT PROTOCOL (TOKEN-EFFICIENT LOCALIZED PATCH PREFERRED):
1. Start with a single line:
   DESIGN_SUMMARY: <concise 1-sentence description of the exact bug fixed>
2. If the fix modifies localized regions (< 50 lines total), emit ONLY one or more exact `SEARCH/REPLACE` blocks (do NOT re-emit the entire file!):
<<<<<<< SEARCH
<exact verbatim lines copied from BROKEN C SOURCE, uniquely matching 1 location>
=======
<replacement lines>
>>>>>>> REPLACE
3. Only if the repair restructures most of the file, emit ONE complete C file inside ```c ... ``` fences exporting `{symbol_name}`.
""".strip()


class SwarmScheduler:
    def __init__(
        self,
        spec: BenchmarkSpec,
        blackboard: Blackboard,
        llm: LLMClient,
        bench_payload_path: Path,
        max_fix_retries: int = 2,
        token_budget: str = "balanced",
    ):
        if token_budget not in VALID_TOKEN_BUDGETS:
            raise ValueError(f"Unsupported token_budget={token_budget!r}; expected {VALID_TOKEN_BUDGETS}")
        self.spec = spec
        self.bb = blackboard
        self.llm = llm
        self.bench_payload_path = bench_payload_path
        self.max_fix_retries = max_fix_retries
        self.token_budget = token_budget
        self._cand_seq = 0
        self._seq_lock = threading.Lock()
        self._audit_lock = threading.Lock()
        self._proto = _output_protocol(spec.symbol_name)
        # Map `code_sha256` -> `(survived, audited_ce_count, notes)` for zero-waste Red-Team deduplication
        self._audited_shas: dict[str, tuple[bool, int, str]] = {}

    def _next_id(self, prefix: str) -> str:
        with self._seq_lock:
            self._cand_seq += 1
            return f"{prefix}_{self._cand_seq:02d}"

    def _sync_token_telemetry(self) -> None:
        ss = self.bb.candidates.get(self.bb.single_shot_id or "")
        champ = self.bb.global_champion(exclude_single_shot=True)
        sp_ss = (
            (ss.telemetry.median_ms / champ.telemetry.median_ms)
            if (ss and ss.is_valid and champ and champ.is_valid and champ.telemetry.median_ms)
            else None
        )
        sp_py = (
            (self.bb.python_baseline_ms / champ.telemetry.median_ms)
            if (self.bb.python_baseline_ms and champ and champ.is_valid and champ.telemetry.median_ms)
            else None
        )
        lineage: set[str] = set()
        cur = champ
        while cur is not None and cur.id not in lineage:
            lineage.add(cur.id)
            cur = self.bb.candidates.get(cur.parent_id) if cur.parent_id else None

        valids = self.bb.valid_candidates(exclude_single_shot=True)
        g1_ms = min((c.telemetry.median_ms for c in valids if c.generation == 1 and c.telemetry.median_ms), default=None)
        g2_ms = min((c.telemetry.median_ms for c in valids if c.generation == 2 and c.telemetry.median_ms), default=None)
        g3_ms = min((c.telemetry.median_ms for c in valids if c.generation >= 3 and c.telemetry.median_ms), default=None)
        self.bb.set_token_telemetry(
            self.llm.ledger.summarize(
                champion_speedup_vs_ss=sp_ss,
                champion_speedup_vs_py=sp_py,
                champion_lineage_ids=lineage or None,
                gen1_best_ms=g1_ms,
                gen2_best_ms=g2_ms,
                gen3_best_ms=g3_ms,
            )
        )

    def _register_and_eval(
        self,
        *,
        cid: str,
        parent_id: str | None,
        island: str,
        role: str,
        model_tier: str,
        generation: int,
        design_summary: str,
        c_code: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        llm_latency_s: float = 0.0,
    ) -> Candidate:
        c_path = self.bb.run_dir / "candidates" / f"{cid}.c"
        c_path.write_text(c_code, encoding="utf-8")
        sha = hashlib.sha256(c_code.encode("utf-8")).hexdigest()[:12]

        snap_ces = list(self.bb.counterexamples)
        tel = evaluate_candidate(
            spec=self.spec,
            c_source_path=c_path,
            build_dir=self.bb.run_dir / "build",
            candidate_id=cid,
            counterexamples=snap_ces,
            bench_payload_path=self.bench_payload_path,
        )
        if tel.compiled and tel.ubsan_passed and tel.guard_passed and tel.correctness_passed:
            tel.verified_ce_count = len(snap_ces)
        cand = Candidate(
            id=cid,
            parent_id=parent_id,
            island=island,
            role=role,
            model_tier=model_tier,
            generation=generation,
            design_summary=design_summary,
            code_path=str(c_path),
            code_sha256=sha,
            telemetry=tel,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            llm_latency_s=llm_latency_s,
        )
        # Propagate Red-Team audit status automatically if identical code_sha256 already survived current Zone-1 bank
        with self._audit_lock:
            prior_audit = self._audited_shas.get(sha)
        if prior_audit and prior_audit[0] and cand.is_valid and prior_audit[1] >= len(self.bb.counterexamples):
            cand.red_team_audited = True
            cand.red_team_notes = f"DEDUP-VERIFIED (SHA {sha}): {prior_audit[2]}"
        self.bb.add_candidate(cand)
        self.bb.diagnose_candidate(cand)
        return cand

    def _run_with_fast_repair(
        self,
        *,
        prefix: str,
        parent_id: str | None,
        island: str,
        role: str,
        tier: str,
        generation: int,
        prompt: str,
        base_code_for_patch: str | None = None,
    ) -> Candidate | None:
        resp = self.llm.generate(tier, prompt, role=role, island=island, generation=generation)
        if not resp.ok:
            print(f"    [LLM ERROR] island={island} role={role} tier={tier}: {resp.error[:200]}")
            self.bb.log_event(
                "llm_error",
                {"island": island, "role": role, "tier": tier, "error": resp.error[:400]},
                persist=True,
            )
            self._sync_token_telemetry()
            return None

        if base_code_for_patch is not None:
            c_code, summary, mode = extract_c_or_apply_patch(
                resp.text, base_code_for_patch, symbol_name=self.spec.symbol_name
            )
            if c_code and mode == "patch":
                saved = max(0, estimate_tokens(c_code) - resp.completion_tokens)
                self.llm.ledger.record_saving("diff_patch_repair", saved, f"{role}:{island}")
        else:
            c_code, summary = extract_c_and_summary(resp.text, symbol_name=self.spec.symbol_name)
            mode = "full_c" if c_code else "failed:no_code_block"

        if not c_code:
            print(f"    [PARSE ERROR] island={island} role={role} ({mode}): len={len(resp.text)}")
            self.llm.ledger.update_call(resp.call_id, outcome="parse_error")
            self.bb.log_event(
                "parse_error",
                {"island": island, "role": role, "mode": mode, "raw_head": resp.text[:400]},
                persist=True,
            )
            self._sync_token_telemetry()
            # If initial call was a patch repair that failed to match, fall back once to explicit full-file repair!
            if base_code_for_patch is not None and parent_id and parent_id in self.bb.candidates:
                parent_cand = self.bb.candidates[parent_id]
                err_p = (
                    parent_cand.telemetry.compile_error
                    or parent_cand.telemetry.ubsan_error
                    or parent_cand.telemetry.failed_case
                )
                fb_prompt = self._build_fixer_prompt(parent_cand, base_code_for_patch, err_p, allow_patch=False)
                fb_resp = self.llm.generate(tier, fb_prompt, role=role, island=island, generation=generation)
                if not fb_resp.ok:
                    self._sync_token_telemetry()
                    return None
                c_code, summary = extract_c_and_summary(fb_resp.text, symbol_name=self.spec.symbol_name)
                if not c_code:
                    self.llm.ledger.update_call(fb_resp.call_id, outcome="parse_error")
                    self._sync_token_telemetry()
                    return None
                resp = fb_resp
            else:
                return None

        cand = self._register_and_eval(
            cid=self._next_id(prefix),
            parent_id=parent_id,
            island=island,
            role=role,
            model_tier=resp.model_label,
            generation=generation,
            design_summary=summary,
            c_code=c_code,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            llm_latency_s=resp.latency_s,
        )
        self.llm.ledger.update_call(resp.call_id, candidate_id=cand.id, outcome="pass" if cand.is_valid else "fail")
        self._sync_token_telemetry()

        retries = 0
        force_full_c = False
        while not cand.is_valid and retries < self.max_fix_retries:
            retries += 1
            err_detail = (
                cand.telemetry.compile_error
                or cand.telemetry.ubsan_error
                or cand.telemetry.failed_case
            )
            allow_patch = (not force_full_c) and (len(c_code.splitlines()) >= 55)
            print(
                f"    [FastFixer #{retries} ({'patch' if allow_patch else 'full'})] repairing {cand.id} ({island}): "
                f"{err_detail.splitlines()[0][:100]}"
            )
            fix_prompt = self._build_fixer_prompt(cand, c_code, err_detail, allow_patch=allow_patch)
            fix_resp = self.llm.generate("fast", fix_prompt, role="fast_fixer", island=island, generation=generation)
            if not fix_resp.ok:
                self._sync_token_telemetry()
                break
            fixed_code, fixed_sum, fix_mode = extract_c_or_apply_patch(
                fix_resp.text, c_code, symbol_name=self.spec.symbol_name
            )
            if not fixed_code:
                self.llm.ledger.update_call(fix_resp.call_id, outcome="parse_error")
                self._sync_token_telemetry()
                if allow_patch:
                    # Force full-file emission on next retry if patch failed to match uniquely
                    force_full_c = True
                    continue
                break
            if fix_mode == "patch":
                saved_tok = max(0, estimate_tokens(fixed_code) - fix_resp.completion_tokens)
                self.llm.ledger.record_saving("diff_patch_repair", saved_tok, cand.id)
            force_full_c = False
            c_code = fixed_code
            cand = self._register_and_eval(
                cid=self._next_id(f"{prefix}_fix"),
                parent_id=cand.id,
                island=island,
                role="fast_fixer",
                model_tier=fix_resp.model_label,
                generation=generation,
                design_summary=f"{summary} [fixed({fix_mode}): {fixed_sum[:64]}]",
                c_code=fixed_code,
                prompt_tokens=fix_resp.prompt_tokens,
                completion_tokens=fix_resp.completion_tokens,
                total_tokens=fix_resp.total_tokens,
                llm_latency_s=fix_resp.latency_s,
            )
            self.llm.ledger.update_call(
                fix_resp.call_id,
                candidate_id=cand.id,
                outcome="repaired" if cand.is_valid else "fail",
            )
            self._sync_token_telemetry()

        if not cand.is_valid:
            reason = (
                cand.telemetry.compile_error
                or cand.telemetry.ubsan_error
                or cand.telemetry.failed_case
                or "Unknown failure"
            )
            self.bb.add_dead_end(
                DeadEnd(
                    candidate_id=cand.id,
                    island=island,
                    role=role,
                    summary=cand.design_summary,
                    failure_reason=reason[:300],
                )
            )
        return cand

    def run_single_shot_baseline(self) -> Candidate | None:
        print(f"\n[Baseline 1] Running Single-Shot LLM -> Portable C11 (-O3) for {self.spec.id}...")
        prompt = f"""
You are a C compiler engineer translating a Python function directly into clean, faithful, 100% ISA-portable standard C11.
Translate the following Python reference faithfully into straightforward portable C11 (DO NOT `#include <immintrin.h>` or use architecture-specific intrinsics; write clean standard C so it compiles across x86-64 `generic`, `x86-64-v3`, `x86-64-v4`, and ARM64).

=== PYTHON REFERENCE ===
```python
{self.spec.python_ref_source}
```

=== CONTRACT ===
{self.spec.contract_spec}

{self._proto}
""".strip()
        cand = self._run_with_fast_repair(
            prefix="ss",
            parent_id=None,
            island="single_shot",
            role="single_shot_translator",
            tier="fast",
            generation=0,
            prompt=prompt,
        )
        if cand:
            self.bb.single_shot_id = cand.id
            self.bb.save()
            self._print_candidate_line("Single-Shot", cand)
        return cand

    def run_generation_1_islands(self) -> list[Candidate]:
        islands = self.spec.island_specs
        print(f"\n[Swarm Gen 1] Launching {len(islands)} orthogonal specialist islands in parallel...")
        brief = self.bb.format_brief_for_agent()

        prompts = []
        for isl in islands:
            prompt = f"""
You are the **{isl.role}** specialist on island `{isl.island_name}` in an LLM Blackboard Superoptimizer.

{isl.guidance.strip()}

{brief}

=== PYTHON REFERENCE ===
```python
{self.spec.python_ref_source}
```

{self._proto}
""".strip()
            prompts.append((isl, prompt))

        results: list[Candidate] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
            futs = [
                ex.submit(
                    self._run_with_fast_repair,
                    prefix=isl.prefix,
                    parent_id=self.bb.single_shot_id,
                    island=isl.island_name,
                    role=isl.role,
                    tier=isl.tier,
                    generation=1,
                    prompt=prompt,
                )
                for isl, prompt in prompts
            ]
            for fut in concurrent.futures.as_completed(futs):
                cand = fut.result()
                if cand:
                    results.append(cand)
                    self._print_candidate_line(f"Gen1/{cand.island}", cand)
        return results

    def run_red_team_attack(self, champion: Candidate) -> tuple[bool, int]:
        """White-box adversarial audit with `code_sha256` deduplication and fail-closed `unaudited` tracking."""
        cur_ce_total = len(self.bb.counterexamples)
        with self._audit_lock:
            prior = self._audited_shas.get(champion.code_sha256)
        if prior is not None and prior[0] and champion.is_valid and champion.telemetry.verified_ce_count >= cur_ce_total:
            champion.red_team_audited = True
            champion.red_team_notes = f"DEDUP-VERIFIED (SHA {champion.code_sha256}): {prior[2]}"
            self.llm.ledger.record_saving("redteam_sha_dedup", 15000, champion.id)
            self._sync_token_telemetry()
            self.bb.save()
            print(f"\n[Red-Team Gate] Deduplicated SHA `{champion.code_sha256}` for [{champion.id}] (saved ~15k tokens).")
            return True, 0

        print(f"\n[Red-Team Gate] Claude Opus attacking champion [{champion.id}] ({champion.island})...")
        c_code = Path(champion.code_path).read_text(encoding="utf-8")
        prompt = f"""
You are a **Zero-Trust White-Box Adversarial Red-Team Breaker** auditing a newly crowned champion C kernel.
Read the candidate C source code carefully and hunt for SUBTLE BUGS specific to this code!

{self.spec.red_team_hints.strip()}

=== CONTRACT ===
{self.spec.compact_contract_spec}

=== CHAMPION C SOURCE ({champion.id} / {champion.island}) ===
```c
{c_code}
```
""".strip()

        parsed = None
        resp = None
        for attempt in range(1, 3):
            resp = self.llm.generate(
                "redteam",
                prompt,
                timeout=240,
                role="red_team_breaker",
                island=f"red_team:{champion.island}",
                generation=champion.generation,
            )
            if not resp.ok:
                print(f"    [Red-Team] Attempt #{attempt} invocation failed ({resp.error[:140]})")
                continue
            cand_json = extract_json_payload(resp.text)
            if isinstance(cand_json, list):
                parsed = cand_json
                break
            self.llm.ledger.update_call(resp.call_id, candidate_id=champion.id, outcome="parse_error")
            print(f"    [Red-Team] Attempt #{attempt} could not parse JSON attack list.")

        if parsed is None or resp is None:
            # FAIL-CLOSED: never mark `red_team_audited = True` when Red-Team RPC or JSON parse failed!
            champion.red_team_audited = False
            champion.red_team_notes = "UNAUDITED: Red-Team invocation/parse failed (fail-closed)"
            self.bb.log_event(
                "red_team_unaudited",
                {"candidate_id": champion.id, "island": champion.island},
                persist=True,
            )
            self._sync_token_telemetry()
            self.bb.save()
            print(f"    [Red-Team FAIL-CLOSED] {champion.id} marked UNAUDITED (will NOT claim Red-Team survival).")
            return True, 0

        added = 0
        valid_attack_cases = 0
        rejected_domain = 0
        for idx, item in enumerate(parsed[:8]):
            if not isinstance(item, dict):
                continue
            try:
                inputs = self.spec.parse_red_team_case(item)
                if inputs is None:
                    rejected_domain += 1
                    continue
                expected = self.spec.run_python_oracle(inputs)
                ce = Counterexample(
                    id=f"red_{champion.id}_{idx}",
                    source="red_team",
                    description=str(item.get("description", "Adversarial case"))[:140],
                    inputs=inputs,
                    expected=expected,
                )
                valid_attack_cases += 1
                if self.bb.add_counterexample(ce):
                    added += 1
            except Exception as exc:
                self.bb.log_event(
                    "red_team_case_rejected",
                    {"candidate_id": champion.id, "idx": idx, "reason": str(exc)[:200]},
                )
                continue

        if valid_attack_cases == 0:
            # FAIL-CLOSED: 0 valid in-domain attack cases (empty array `[]` or all invalid) MUST NOT pass audit or cache SHA!
            champion.red_team_audited = False
            champion.red_team_notes = (
                f"UNAUDITED: Red-Team produced 0 valid in-domain attack cases "
                f"(raw_items={len(parsed)}, out_of_domain={rejected_domain}; fail-closed)"
            )
            self.llm.ledger.update_call(resp.call_id, candidate_id=champion.id, outcome="parse_error")
            self.bb.log_event(
                "red_team_unaudited",
                {
                    "candidate_id": champion.id,
                    "island": champion.island,
                    "reason": "zero_valid_attack_cases",
                    "raw_items": len(parsed),
                    "rejected_domain": rejected_domain,
                },
                persist=True,
            )
            self._sync_token_telemetry()
            self.bb.save()
            print(f"    [Red-Team FAIL-CLOSED] {champion.id} marked UNAUDITED (0 valid attack cases).")
            return True, 0

        print(
            f"    [Red-Team] Added {added} verified adversarial counterexamples to Zone 1 "
            f"(valid={valid_attack_cases}, filtered_out_of_domain={rejected_domain}, total={len(self.bb.counterexamples)})."
        )

        # Incrementally verify `champion` on newly added cases if pre-built DLLs exist; skip redundant full re-eval when `added == 0`
        total_now = len(self.bb.counterexamples)
        prev_vce = champion.telemetry.verified_ce_count
        failed = False
        broken_msg = ""

        if added == 0 and prev_vce >= total_now and champion.is_valid:
            pass
        else:
            inc_res = None
            if added > 0 and 0 < prev_vce < total_now:
                inc_res = verify_candidate_incremental(
                    spec=self.spec,
                    build_dir=self.bb.run_dir / "build",
                    candidate_id=champion.id,
                    new_counterexamples=self.bb.counterexamples[prev_vce:],
                )

            if inc_res is not None:
                passed_inc, err_inc = inc_res
                if not passed_inc:
                    failed = True
                    broken_msg = (err_inc or "").strip() or "Red-Team verification failed (incremental check)"
                    champion.telemetry.correctness_passed = False
                    champion.telemetry.failed_case = broken_msg
            else:
                tel = evaluate_candidate(
                    spec=self.spec,
                    c_source_path=Path(champion.code_path),
                    build_dir=self.bb.run_dir / "build",
                    candidate_id=f"{champion.id}_rt",
                    counterexamples=self.bb.counterexamples,
                    bench_payload_path=self.bench_payload_path,
                )
                if not (tel.compiled and tel.ubsan_passed and tel.guard_passed and tel.correctness_passed):
                    failed = True
                    broken_msg = (
                        (tel.compile_error or tel.ubsan_error or tel.failed_case or "").strip()
                        or "Red-Team verification failed (compile/UBSan/guard)"
                    )
                    champion.telemetry = tel
                    if not (champion.telemetry.compile_error or champion.telemetry.ubsan_error or champion.telemetry.failed_case):
                        champion.telemetry.failed_case = broken_msg

        champion.red_team_audited = True
        if failed:
            champion.red_team_notes = f"BROKEN by Red-Team: {broken_msg}"
            with self._audit_lock:
                self._audited_shas[champion.code_sha256] = (False, total_now, champion.red_team_notes)
            self.bb.add_dead_end(
                DeadEnd(
                    candidate_id=champion.id,
                    island=champion.island,
                    role=champion.role,
                    summary=champion.design_summary,
                    failure_reason=champion.red_team_notes[:300],
                )
            )
            self.bb.diagnose_candidate(champion)
            self.llm.ledger.update_call(resp.call_id, candidate_id=champion.id, outcome="red_team_break")
            self.ensure_champion_verified_on_zone1()
            self._sync_token_telemetry()
            self.bb.save()
            print(f"    [Red-Team HIT!!] Champion {champion.id} BROKEN: {champion.red_team_notes[:160]}")
            return False, added

        champion.telemetry.verified_ce_count = total_now
        champion.red_team_notes = f"SURVIVED {added} adversarial Red-Team attacks ({valid_attack_cases} valid probes)."
        with self._audit_lock:
            self._audited_shas[champion.code_sha256] = (True, total_now, champion.red_team_notes)
        self.llm.ledger.update_call(resp.call_id, candidate_id=champion.id, outcome="red_team_pass")
        self._sync_token_telemetry()
        self.bb.save()
        print(f"    [Red-Team PASS] Champion {champion.id} survived all {total_now} oracle tests!")
        return True, added

    def ensure_champion_verified_on_zone1(self) -> Candidate | None:
        """Lazily re-verify surviving candidates in speed order against newly appended Zone-1 counterexamples."""
        total_ces = len(self.bb.counterexamples)
        for cand in self.bb.valid_candidates(exclude_single_shot=True):
            if cand.telemetry.verified_ce_count >= total_ces:
                return cand
            prev_vce = cand.telemetry.verified_ce_count
            inc_res = None
            if 0 < prev_vce < total_ces:
                inc_res = verify_candidate_incremental(
                    spec=self.spec,
                    build_dir=self.bb.run_dir / "build",
                    candidate_id=cand.id,
                    new_counterexamples=self.bb.counterexamples[prev_vce:],
                )
            if inc_res is not None:
                ok_inc, err_inc = inc_res
                if ok_inc:
                    cand.telemetry.verified_ce_count = total_ces
                    self.bb.save()
                    return cand
                cand.telemetry.correctness_passed = False
                cand.telemetry.failed_case = (err_inc or "").strip() or "Zone-1 incremental verification failed"
            else:
                tel = evaluate_candidate(
                    spec=self.spec,
                    c_source_path=Path(cand.code_path),
                    build_dir=self.bb.run_dir / "build",
                    candidate_id=f"{cand.id}_z1sync",
                    counterexamples=self.bb.counterexamples,
                    bench_payload_path=self.bench_payload_path,
                )
                if tel.compiled and tel.ubsan_passed and tel.guard_passed and tel.correctness_passed:
                    cand.telemetry.verified_ce_count = total_ces
                    self.bb.save()
                    return cand
                cand.telemetry = tel

            sync_reason = (
                (cand.telemetry.compile_error or cand.telemetry.ubsan_error or cand.telemetry.failed_case or "").strip()
                or "Zone-1 verification failed"
            )
            cand.red_team_notes = f"BROKEN by Zone-1 sync: {sync_reason}"
            self.bb.add_dead_end(
                DeadEnd(
                    candidate_id=cand.id,
                    island=cand.island,
                    role=cand.role,
                    summary=cand.design_summary,
                    failure_reason=cand.red_team_notes[:300],
                )
            )
            self.bb.diagnose_candidate(cand)
            self.bb.save()
            print(f"    [Zone-1 Sync] Runner-up {cand.id} also broken by new Zone-1 cases: {cand.red_team_notes[:120]}")
        return None

    def verify_single_shot_on_zone1(self) -> Candidate | None:
        """Ensure `single_shot` baseline passes the full current Zone-1 bank before using it as a portable `generic` fallback."""
        ss = self.bb.candidates.get(self.bb.single_shot_id or "")
        if ss is None or not ss.is_valid:
            return None
        total_ces = len(self.bb.counterexamples)
        if ss.telemetry.verified_ce_count >= total_ces:
            return ss
        inc_res = verify_candidate_incremental(
            spec=self.spec,
            build_dir=self.bb.run_dir / "build",
            candidate_id=ss.id,
            new_counterexamples=self.bb.counterexamples[ss.telemetry.verified_ce_count :],
        )
        if inc_res is not None:
            ok_inc, err_inc = inc_res
            if ok_inc:
                ss.telemetry.verified_ce_count = total_ces
                self.bb.save()
                return ss
            ss.telemetry.correctness_passed = False
            ss.telemetry.failed_case = err_inc
            self.bb.save()
            return None
        tel = evaluate_candidate(
            spec=self.spec,
            c_source_path=Path(ss.code_path),
            build_dir=self.bb.run_dir / "build",
            candidate_id=f"{ss.id}_z1sync",
            counterexamples=self.bb.counterexamples,
            bench_payload_path=self.bench_payload_path,
        )
        if tel.compiled and tel.ubsan_passed and tel.guard_passed and tel.correctness_passed:
            ss.telemetry.verified_ce_count = total_ces
            self.bb.save()
            return ss
        ss.telemetry = tel
        self.bb.save()
        return None

    def ensure_portable_fallback_candidate(self) -> Candidate | None:
        """Guarantee Zone-1-verified candidates cover BOTH baseline `generic` (arch-neutral C11) AND `x86-64-v3` (AVX2+FMA)."""
        if not hasattr(self.spec, "kspec"):
            return None
        from .portability import detect_host_arch_family, get_tier_spec, try_compile_source_for_tier

        kspec = self.spec.kspec
        arch = detect_host_arch_family()
        generic_tier = get_tier_spec("generic", arch)
        v3_tier = get_tier_spec("x86-64-v3", arch) if arch == "x86_64" else None
        total_ces = len(self.bb.counterexamples)
        champ = self.bb.global_champion(exclude_single_shot=True)

        generic_cand: Candidate | None = None
        v3_swarm_cand: Candidate | None = None

        # 1. Check all Zone-1-verified Swarm candidates in speed order first
        for cand in self.bb.valid_candidates(exclude_single_shot=True):
            if cand.telemetry.verified_ce_count < total_ces:
                continue
            c_txt = Path(cand.code_path).read_text(encoding="utf-8")
            if generic_cand is None:
                ok_g, _ = try_compile_source_for_tier(c_txt, kspec.symbol_name, kspec.compile_profile, generic_tier)
                if ok_g:
                    generic_cand = cand
            if v3_tier is not None and v3_swarm_cand is None:
                ok_v3, _ = try_compile_source_for_tier(c_txt, kspec.symbol_name, kspec.compile_profile, v3_tier)
                if ok_v3:
                    v3_swarm_cand = cand
            if generic_cand is not None and (v3_tier is None or v3_swarm_cand is not None):
                return generic_cand

        # 2. Check Single-Shot baseline for `generic` after verifying it against 100% of current Zone-1 counterexamples
        if generic_cand is None:
            ss_ok = self.verify_single_shot_on_zone1()
            if ss_ok is not None:
                ss_txt = Path(ss_ok.code_path).read_text(encoding="utf-8")
                ok_ss, _ = try_compile_source_for_tier(ss_txt, kspec.symbol_name, kspec.compile_profile, generic_tier)
                if ok_ss:
                    generic_cand = ss_ok

        # If both `generic` is covered AND (we're not on x86_64 OR a Swarm candidate already covers `x86-64-v3`),
        # no extra LLM lowering call is needed! (Note: AVX-512VL / target-attr champions can have zmm == 0 yet still fail v3!)
        needs_v3_lowering = v3_tier is not None and v3_swarm_cand is None
        if generic_cand is not None and not needs_v3_lowering:
            return generic_cand

        # 3. Synthesize a dedicated Zone-1-verified AVX2+FMA (`x86-64-v3`) + arch-neutral C11 (`generic`) fallback from champion
        if champ is None:
            return generic_cand
        print(f"\n[Portable Lowering] Synthesizing AVX2+FMA (`x86-64-v3`) + arch-neutral C11 (`generic`) fallback from `{champ.id}`...")
        champ_code = Path(champ.code_path).read_text(encoding="utf-8")
        prompt = f"""
You are the **Cross-Device ISA Portability Lowering Engineer** in Ivaldi.
The current champion `{champ.id}` passed all {total_ces} Zone-1 adversarial tests, and we now need a **100% cross-device multi-ISA version** that:
1. Guards `#include <immintrin.h>` strictly inside `#if defined(__AVX2__) || defined(__AVX512F__)` (NEVER include `<immintrin.h>` unconditionally, so `generic` compiles on both `x86-64` and `aarch64`!).
2. Provides a fast `#if defined(__AVX2__) && defined(__FMA__)` 256-bit `__m256` / `__m256d` FMA path for `x86-64-v3` CPUs AND a clean, fast `#else` standard C11 path for `generic` (`x86-64` / `aarch64`)!

Preserve the champion's algorithmic structure, stack/heap reentrant scratch buffers, and exact Zone-1 numerical/guard behavior!

=== CONTRACT ===
{self.spec.compact_contract_spec}

=== VERIFIED CHAMPION SOURCE ({champ.id}) ===
```c
{champ_code}
```

{self._proto}
""".strip()
        port_cand = self._run_with_fast_repair(
            prefix="port",
            parent_id=champ.id,
            island="portable_fallback",
            role="portable_tier_synthesizer",
            tier="fast",
            generation=3,
            prompt=prompt,
        )
        if port_cand and port_cand.is_valid:
            port_txt = Path(port_cand.code_path).read_text(encoding="utf-8")
            ok_pg, err_pg = try_compile_source_for_tier(port_txt, kspec.symbol_name, kspec.compile_profile, generic_tier)
            ok_pv3, err_pv3 = (
                try_compile_source_for_tier(port_txt, kspec.symbol_name, kspec.compile_profile, v3_tier)
                if v3_tier is not None
                else (True, "")
            )
            if ok_pg and ok_pv3:
                self._print_candidate_line("PortableFallback", port_cand)
                return port_cand
            self.bb.log_event(
                "portable_fallback_tier_rejected",
                {
                    "candidate_id": port_cand.id,
                    "generic_ok": ok_pg,
                    "v3_ok": ok_pv3,
                    "error": (err_pg or err_pv3)[:300],
                },
                persist=True,
            )
            if ok_pg and generic_cand is None:
                generic_cand = port_cand
        return generic_cand

    def best_repairable_broken_candidate(self, exclude_ids: set[str] | None = None) -> Candidate | None:
        """Select the most promising invalid Swarm candidate for recovery (fastest compiled+UBSan-clean first)."""
        excluded = exclude_ids or set()
        broken = [
            c
            for c in self.bb.candidates.values()
            if c.island != "single_shot" and not c.is_valid and c.id not in excluded
        ]
        if not broken:
            return None
        broken.sort(
            key=lambda c: (
                0 if (c.telemetry.compiled and c.telemetry.ubsan_passed) else (1 if c.telemetry.compiled else 2),
                c.telemetry.median_ms if c.telemetry.median_ms is not None else 1e18,
                -c.generation,
            )
        )
        return broken[0]

    def run_generation_2_evolve_and_crossover(self) -> list[Candidate]:
        print(f"\n[Swarm Gen 2] Running Telemetry-Driven Refinement & Crossover (budget={self.token_budget})...")
        valids = self.bb.valid_candidates(exclude_single_shot=True)
        if not valids:
            target = self.best_repairable_broken_candidate()
            if target is None:
                return []
            c_code = Path(target.code_path).read_text(encoding="utf-8")
            err = target.telemetry.ubsan_error or target.telemetry.failed_case or target.telemetry.compile_error
            allow_p = len(c_code.splitlines()) >= 55
            fixed = self._run_with_fast_repair(
                prefix="recover",
                parent_id=target.id,
                island=target.island,
                role="frontier_repair",
                tier="frontier",
                generation=2,
                prompt=self._build_fixer_prompt(target, c_code, err, allow_patch=allow_p),
                base_code_for_patch=c_code if allow_p else None,
            )
            return [fixed] if fixed else []

        champ = valids[0]
        distinct_islands: list[Candidate] = []
        seen = set()
        for c in valids:
            if c.island not in seen:
                distinct_islands.append(c)
                seen.add(c.island)
            if len(distinct_islands) == 2:
                break

        # Hardware-agnostic Gen-2 convergence gate (NO hardcoded wall-clock ms threshold!)
        ss = self.bb.candidates.get(self.bb.single_shot_id or "")
        sp_vs_ss = (
            (ss.telemetry.median_ms / champ.telemetry.median_ms)
            if (ss and ss.is_valid and ss.telemetry.median_ms and champ.telemetry.median_ms)
            else 1.0
        )
        has_simd = (champ.telemetry.asm_ymm_insns + champ.telemetry.asm_zmm_insns) > 0
        no_missed_vec = len(champ.telemetry.rpass_missed) == 0

        if self.token_budget == "frugal" and champ.red_team_audited and has_simd and no_missed_vec and sp_vs_ss >= 3.0:
            print(
                f"  [TokenSaver:frugal] Skipping Gen-2 (`{champ.id}` already vectorized={has_simd}, "
                f"0 missed-vectorize remarks, Red-Team audited, {sp_vs_ss:.2f}x vs Single-Shot)."
            )
            self.llm.ledger.record_saving("gen2_convergence_skip", 42000, champ.id)
            self.bb.log_event("gen2_skipped", {"reason": "frugal_vectorized_speedup", "champion": champ.id}, persist=True)
            self._sync_token_telemetry()
            return []

        if (
            self.token_budget == "balanced"
            and len(distinct_islands) == 2
            and champ.red_team_audited
            and has_simd
            and no_missed_vec
            and sp_vs_ss >= 3.5
        ):
            p1, p2 = distinct_islands
            p1_m, p2_m = p1.telemetry.median_ms, p2.telemetry.median_ms
            p1_s, p2_s = p1.telemetry.scale_median_ms, p2.telemetry.scale_median_ms
            if (
                p1_m is not None
                and p1_m > 0.0
                and p2_m is not None
                and p2_m > 0.0
                and p1_s is not None
                and p1_s > 0.0
                and p2_s is not None
                and p2_s > 0.0
            ):
                prim_gap = abs(p2_m - p1_m) / p1_m
                scale_gap = abs(p2_s - p1_s) / p1_s
                if prim_gap <= 0.03 and scale_gap <= 0.03:
                    print(
                        f"  [TokenSaver:balanced] Top-2 islands converged within <=3% ({p1.id} vs {p2.id}) "
                        f"with 0 missed vectorizations & Red-Team pass; skipping Gen-2."
                    )
                    self.llm.ledger.record_saving("gen2_convergence_skip", 42000, f"{p1.id}+{p2.id}")
                    self.bb.log_event("gen2_skipped", {"reason": "multi_island_converged", "champion": champ.id}, persist=True)
                    self._sync_token_telemetry()
                    return []

        brief = self.bb.format_brief_for_agent(compact=(self.token_budget != "max"))
        tasks: list[tuple[str, str | None, str, str, str]] = []

        champ_code = Path(champ.code_path).read_text(encoding="utf-8")
        champ_med_s = _fmt_num(champ.telemetry.median_ms, ".3f", " ms")
        champ_tp_s = _fmt_num(champ.telemetry.throughput, ".1f", f" {champ.telemetry.throughput_unit}")
        champ_scale_s = _fmt_num(champ.telemetry.scale_median_ms, ".3f", " ms")
        tasks.append(
            (
                "refine",
                champ.id,
                champ.island,
                "microarch_optimizer",
                f"""
You are the **Micro-Architecture & Hot-Loop ASM Optimizer** targeting modern SIMD (`x86-64-v4` AVX-512 & `x86-64-v3` AVX2+FMA, preserving `#if defined(...)` portable C11 fallback).
Your mission: beat the current #1 champion `{champ.id}` ({champ_med_s}, {champ_tp_s}; scale={champ_scale_s})!

Analyze the champion's Clang optimization remarks and inner hot-loop disassembly below, locate wasted cycles (branch mispredictions, scalar fallbacks, missed FMA accumulator unrolling, redundant loads/multiplications, suboptimal L1D tiling), and emit a strictly faster, 100% UB-free, thread-safe implementation!

{brief}

=== CURRENT #1 CHAMPION SOURCE ({champ.id}) ===
```c
{champ_code}
```

=== CLANG VECTORIZATION REMARKS ===
Vectorized: {champ.telemetry.rpass_vectorized[:5]}
Missed: {champ.telemetry.rpass_missed[:5]}

=== HOT INNER-LOOP DISASSEMBLY SNIPPET (llvm-objdump) ===
```asm
{champ.telemetry.asm_snippet}
```

{self._proto}
""".strip(),
            )
        )

        if len(distinct_islands) == 2:
            p1, p2 = distinct_islands
            laggard_limit = 1.8 if self.token_budget == "frugal" else (3.0 if self.token_budget == "balanced" else 1e9)
            p1_m, p2_m = p1.telemetry.median_ms, p2.telemetry.median_ms
            p1_s, p2_s = p1.telemetry.scale_median_ms, p2.telemetry.scale_median_ms
            prim_ratio = (p2_m / p1_m) if (p1_m is not None and p1_m > 0.0 and p2_m is not None and p2_m > 0.0) else None
            scale_ratio = (p2_s / p1_s) if (p1_s is not None and p1_s > 0.0 and p2_s is not None and p2_s > 0.0) else None
            if p1.code_sha256 == p2.code_sha256:
                print(f"  [TokenSaver] Skipping Crossover: `{p1.id}` and `{p2.id}` have identical code SHA.")
                self.llm.ledger.record_saving("gen2_laggard_crossover_skip", 24000, f"{p1.id}=={p2.id}")
            elif (
                prim_ratio is not None
                and scale_ratio is not None
                and prim_ratio > laggard_limit
                and scale_ratio > laggard_limit
            ):
                print(
                    f"  [TokenSaver] Skipping Crossover: Parent B `{p2.id}` is {prim_ratio:.2f}x slower (prim) "
                    f"& {scale_ratio:.2f}x slower (scale) than `{p1.id}` (limit={laggard_limit:.1f}x)."
                )
                self.llm.ledger.record_saving("gen2_laggard_crossover_skip", 24000, f"{p2.id}_laggard")
            else:
                code1 = Path(p1.code_path).read_text(encoding="utf-8")
                code2 = Path(p2.code_path).read_text(encoding="utf-8")
                p1_med_s = _fmt_num(p1.telemetry.median_ms, ".3f", " ms")
                p1_tp_s = _fmt_num(p1.telemetry.throughput, ".1f", f" {p1.telemetry.throughput_unit}")
                p1_sc_s = _fmt_num(p1.telemetry.scale_median_ms, ".3f", " ms")
                p2_med_s = _fmt_num(p2.telemetry.median_ms, ".3f", " ms")
                p2_tp_s = _fmt_num(p2.telemetry.throughput, ".1f", f" {p2.telemetry.throughput_unit}")
                p2_sc_s = _fmt_num(p2.telemetry.scale_median_ms, ".3f", " ms")
                tasks.append(
                    (
                        "xover",
                        p1.id,
                        "crossover",
                        "crossover_architect",
                        f"""
You are the **Cross-Island Crossover Architect** in an LLM Blackboard Superoptimizer.
Your mission: synthesize a **hybrid champion** that fuses the best ideas of two distinct surviving islands (while preserving `#if defined(...)` multi-ISA portable fallback) to beat BOTH of them across primary AND scaling workloads!

Parent A [{p1.id} / {p1.island}]: {p1_med_s} ({p1_tp_s}), scale={p1_sc_s} — {p1.design_summary}
Parent B [{p2.id} / {p2.island}]: {p2_med_s} ({p2_tp_s}), scale={p2_sc_s} — {p2.design_summary}

{brief}

=== PARENT A SOURCE ({p1.id}) ===
```c
{code1}
```

=== PARENT B SOURCE ({p2.id}) ===
```c
{code2}
```

{self._proto}
""".strip(),
                    )
                )

        out: list[Candidate] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as ex:
            futs = [
                ex.submit(
                    self._run_with_fast_repair,
                    prefix=prefix,
                    parent_id=pid,
                    island=island,
                    role=role,
                    tier="frontier",
                    generation=2,
                    prompt=prompt,
                )
                for prefix, pid, island, role, prompt in tasks
            ]
            for fut in concurrent.futures.as_completed(futs):
                cand = fut.result()
                if cand:
                    out.append(cand)
                    self._print_candidate_line(f"Gen2/{cand.island}", cand)
        return out

    def _build_fixer_prompt(
        self,
        cand: Candidate,
        broken_code: str,
        error_detail: str,
        *,
        allow_patch: bool = True,
    ) -> str:
        proto = _repair_protocol(self.spec.symbol_name, allow_patch=allow_patch)
        return f"""
You are the **Fast Repair Specialist** in an LLM Compiler.
The candidate `{cand.id}` (island={cand.island}) failed verification or compilation.
Fix the exact bug while preserving the core optimization strategy ({cand.design_summary}) and ALL safety invariants (no mutable static/global state, zero output mutation before returning `-1` DEOPT, 64B canary bounds).

=== EXACT FAILURE DIAGNOSTIC ===
{error_detail[:1800]}

=== IMMUTABLE ABI & SAFETY CORE CONTRACT ===
{self.spec.compact_contract_spec}

=== BROKEN C SOURCE ===
```c
{broken_code}
```

{proto}
""".strip()

    def _print_candidate_line(self, tag: str, c: Candidate) -> None:
        t = c.telemetry
        if c.is_valid:
            ss = self.bb.candidates.get(self.bb.single_shot_id or "")
            vs_ss = (
                f" | {ss.telemetry.median_ms / t.median_ms:.2f}x vs SingleShot"
                if ss and ss.is_valid and ss.telemetry.median_ms and t.median_ms
                else ""
            )
            vs_py = (
                f" | {self.bb.python_baseline_ms / t.median_ms:.0f}x vs CPython"
                if self.bb.python_baseline_ms and t.median_ms
                else ""
            )
            prim_s = _fmt_num(t.median_ms, ".3f", "ms")
            tp_s = _fmt_num(t.throughput, ".1f", f" {t.throughput_unit}")
            sc_s = _fmt_num(t.scale_median_ms, ".3f", "ms")
            sr_s = _fmt_num(t.scaling_ratio, ".2f", "x")
            print(
                f"  [{self.spec.id} | {tag}] {c.id}: PASS | prim={prim_s} ({tp_s}) | "
                f"scale={sc_s} ({self.spec.scale_ratio_name}={sr_s}) | "
                f"ASM(insns={t.asm_total_insns}, ymm={t.asm_ymm_insns}, zmm={t.asm_zmm_insns})"
                f"{vs_ss}{vs_py}"
            )
        else:
            err = (t.compile_error or t.ubsan_error or t.failed_case or "fail").splitlines()[0][:100]
            print(f"  [{self.spec.id} | {tag}] {c.id}: FAIL ({err})")
