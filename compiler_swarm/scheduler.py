"""Benchmark-Agnostic Bottleneck-Routed Multi-Island Blackboard Swarm Scheduler."""

from __future__ import annotations

import concurrent.futures
import hashlib
import threading
from pathlib import Path

from .benchmarks.base import BenchmarkSpec
from .blackboard import Blackboard, Candidate, Counterexample, DeadEnd
from .evaluator import evaluate_candidate
from .llm_client import LLMClient, extract_c_and_summary, extract_json_payload


def _output_protocol(symbol_name: str) -> str:
    return f"""
OUTPUT PROTOCOL (CRITICAL — overrides any brevity/30-line instruction):
1. Start with a single line:
   DESIGN_SUMMARY: <concise 1-sentence description of algorithm & SIMD/micro-arch technique>
2. Follow with ONE complete, self-contained C source code block inside ```c ... ``` fences.
   Do NOT omit headers, helper functions, or contract guard checks. Do NOT paste placeholders.
   Export the exact C ABI function `__declspec(dllexport) int32_t {symbol_name}(...)` specified in the contract.
""".strip()


class SwarmScheduler:
    def __init__(
        self,
        spec: BenchmarkSpec,
        blackboard: Blackboard,
        llm: LLMClient,
        bench_payload_path: Path,
        max_fix_retries: int = 2,
    ):
        self.spec = spec
        self.bb = blackboard
        self.llm = llm
        self.bench_payload_path = bench_payload_path
        self.max_fix_retries = max_fix_retries
        self._cand_seq = 0
        self._seq_lock = threading.Lock()
        self._proto = _output_protocol(spec.symbol_name)

    def _next_id(self, prefix: str) -> str:
        with self._seq_lock:
            self._cand_seq += 1
            return f"{prefix}_{self._cand_seq:02d}"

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
    ) -> Candidate:
        c_path = self.bb.run_dir / "candidates" / f"{cid}.c"
        c_path.write_text(c_code, encoding="utf-8")
        sha = hashlib.sha256(c_code.encode("utf-8")).hexdigest()[:12]

        tel = evaluate_candidate(
            spec=self.spec,
            c_source_path=c_path,
            build_dir=self.bb.run_dir / "build",
            candidate_id=cid,
            counterexamples=self.bb.counterexamples,
            bench_payload_path=self.bench_payload_path,
        )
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
        )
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
    ) -> Candidate | None:
        resp = self.llm.generate(tier, prompt)
        if not resp.ok:
            print(f"    [LLM ERROR] island={island} role={role} tier={tier}: {resp.error[:200]}")
            self.bb.log_event(
                "llm_error",
                {"island": island, "role": role, "tier": tier, "error": resp.error[:400]},
                persist=True,
            )
            return None

        c_code, summary = extract_c_and_summary(resp.text, symbol_name=self.spec.symbol_name)
        if not c_code:
            print(f"    [PARSE ERROR] island={island} role={role}: no ```c block found (len={len(resp.text)})")
            self.bb.log_event(
                "parse_error",
                {"island": island, "role": role, "raw_head": resp.text[:400]},
                persist=True,
            )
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
        )

        retries = 0
        while not cand.is_valid and retries < self.max_fix_retries:
            retries += 1
            err_detail = (
                cand.telemetry.compile_error
                or cand.telemetry.ubsan_error
                or cand.telemetry.failed_case
            )
            print(f"    [FastFixer #{retries}] repairing {cand.id} ({island}): {err_detail.splitlines()[0][:110]}")
            fix_prompt = self._build_fixer_prompt(cand, c_code, err_detail)
            fix_resp = self.llm.generate("fast", fix_prompt)
            if not fix_resp.ok:
                break
            fixed_code, fixed_sum = extract_c_and_summary(fix_resp.text, symbol_name=self.spec.symbol_name)
            if not fixed_code:
                break
            c_code = fixed_code
            cand = self._register_and_eval(
                cid=self._next_id(f"{prefix}_fix"),
                parent_id=cand.id,
                island=island,
                role="fast_fixer",
                model_tier=fix_resp.model_label,
                generation=generation,
                design_summary=f"{summary} [fixed: {fixed_sum[:70]}]",
                c_code=fixed_code,
            )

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
        print(f"\n[Baseline 1] Running Single-Shot LLM -> C (-O3 -march=native) for {self.spec.id}...")
        prompt = f"""
You are a C compiler engineer translating a Python function directly into clean, faithful standard C.
Translate the following Python reference faithfully into straightforward C (preserving the natural structure of the reference implementation cleanly and safely, without inventing exotic bit-parallel or manual SIMD tricks) so Clang `-O3 -march=native` serves as our clean Single-Shot ablation baseline.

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
        print(f"\n[Red-Team Gate] Claude Opus attacking champion [{champion.id}] ({champion.island})...")
        c_code = Path(champion.code_path).read_text(encoding="utf-8")
        prompt = f"""
You are a **Zero-Trust White-Box Adversarial Red-Team Breaker** auditing a newly crowned champion C kernel.
Read the candidate C source code carefully and hunt for SUBTLE BUGS specific to this code!

{self.spec.red_team_hints.strip()}

=== CONTRACT ===
{self.spec.contract_spec}

=== CHAMPION C SOURCE ({champion.id} / {champion.island}) ===
```c
{c_code}
```
""".strip()

        resp = self.llm.generate("redteam", prompt, timeout=240)
        if not resp.ok:
            print(f"    [Red-Team] Warning: invocation failed ({resp.error})")
            return True, 0

        parsed = extract_json_payload(resp.text)
        if not isinstance(parsed, list):
            print("    [Red-Team] Could not parse JSON attack cases; skipping.")
            return True, 0

        added = 0
        for idx, item in enumerate(parsed[:8]):
            if not isinstance(item, dict):
                continue
            try:
                inputs = self.spec.parse_red_team_case(item)
                if inputs is None:
                    continue
                expected = self.spec.run_python_oracle(inputs)
                ce = Counterexample(
                    id=f"red_{champion.id}_{idx}",
                    source="red_team",
                    description=str(item.get("description", "Adversarial case"))[:140],
                    inputs=inputs,
                    expected=expected,
                )
                if self.bb.add_counterexample(ce):
                    added += 1
            except Exception:
                continue

        print(f"    [Red-Team] Added {added} verified adversarial counterexamples to Zone 1 (total={len(self.bb.counterexamples)}).")

        tel = evaluate_candidate(
            spec=self.spec,
            c_source_path=Path(champion.code_path),
            build_dir=self.bb.run_dir / "build",
            candidate_id=f"{champion.id}_rt",
            counterexamples=self.bb.counterexamples,
            bench_payload_path=self.bench_payload_path,
        )
        champion.red_team_audited = True
        if not (tel.ubsan_passed and tel.guard_passed and tel.correctness_passed):
            champion.telemetry = tel
            champion.red_team_notes = f"BROKEN by Red-Team: {tel.ubsan_error or tel.failed_case}"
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
            self.bb.save()
            print(f"    [Red-Team HIT!!] Champion {champion.id} BROKEN: {champion.red_team_notes[:160]}")
            return False, added

        champion.red_team_notes = f"SURVIVED {added} adversarial Red-Team attacks."
        self.bb.save()
        print(f"    [Red-Team PASS] Champion {champion.id} survived all {len(self.bb.counterexamples)} oracle tests!")
        return True, added

    def run_generation_2_evolve_and_crossover(self) -> list[Candidate]:
        print("\n[Swarm Gen 2] Running Telemetry-Driven Refinement & Cross-Island Crossover...")
        valids = self.bb.valid_candidates(exclude_single_shot=True)
        if not valids:
            broken = [c for c in self.bb.candidates.values() if c.island != "single_shot" and not c.is_valid]
            if not broken:
                return []
            target = broken[-1]
            c_code = Path(target.code_path).read_text(encoding="utf-8")
            err = target.telemetry.ubsan_error or target.telemetry.failed_case or target.telemetry.compile_error
            fixed = self._run_with_fast_repair(
                prefix="recover",
                parent_id=target.id,
                island=target.island,
                role="frontier_repair",
                tier="frontier",
                generation=2,
                prompt=self._build_fixer_prompt(target, c_code, err),
            )
            return [fixed] if fixed else []

        brief = self.bb.format_brief_for_agent()
        tasks: list[tuple[str, str | None, str, str, str]] = []

        champ = valids[0]
        champ_code = Path(champ.code_path).read_text(encoding="utf-8")
        tasks.append(
            (
                "refine",
                champ.id,
                champ.island,
                "microarch_optimizer",
                f"""
You are the **Micro-Architecture & Hot-ASM Optimizer** targeting Intel Tiger Lake (AVX2, BMI2, POPCNT, AVX-512F/BW/VL/DQ/VBMI/VBMI2/VPOPCNTDQ).
Your mission: beat the current #1 champion `{champ.id}` ({champ.telemetry.median_ms:.3f} ms, {champ.telemetry.throughput:.1f} {champ.telemetry.throughput_unit}; scale={champ.telemetry.scale_median_ms:.3f} ms)!

Analyze the champion's actual Clang optimization remarks and `llvm-objdump` disassembly below, locate wasted cycles (branch mispredictions, scalar fallbacks, missed AVX-512 saturation, redundant loads/multiplications, suboptimal tiling/unrolling), and emit a strictly faster, 100% UB-free implementation!

{brief}

=== CURRENT #1 CHAMPION SOURCE ({champ.id}) ===
```c
{champ_code}
```

=== CLANG VECTORIZATION REMARKS ===
Vectorized: {champ.telemetry.rpass_vectorized[:5]}
Missed: {champ.telemetry.rpass_missed[:5]}

=== ACTUAL DISASSEMBLY SNIPPET (llvm-objdump Intel syntax) ===
```asm
{champ.telemetry.asm_snippet}
```

{self._proto}
""".strip(),
            )
        )

        distinct_islands: list[Candidate] = []
        seen = set()
        for c in valids:
            if c.island not in seen:
                distinct_islands.append(c)
                seen.add(c.island)
            if len(distinct_islands) == 2:
                break

        if len(distinct_islands) == 2:
            p1, p2 = distinct_islands
            code1 = Path(p1.code_path).read_text(encoding="utf-8")
            code2 = Path(p2.code_path).read_text(encoding="utf-8")
            tasks.append(
                (
                    "xover",
                    p1.id,
                    "crossover",
                    "crossover_architect",
                    f"""
You are the **Cross-Island Crossover Architect** in an LLM Blackboard Superoptimizer.
Your mission: synthesize a **hybrid champion** that fuses the best ideas of two distinct surviving islands to beat BOTH of them across primary AND scaling workloads!

Parent A [{p1.id} / {p1.island}]: {p1.telemetry.median_ms:.3f} ms ({p1.telemetry.throughput:.1f} {p1.telemetry.throughput_unit}), scale={p1.telemetry.scale_median_ms:.3f} ms — {p1.design_summary}
Parent B [{p2.id} / {p2.island}]: {p2.telemetry.median_ms:.3f} ms ({p2.telemetry.throughput:.1f} {p2.telemetry.throughput_unit}), scale={p2.telemetry.scale_median_ms:.3f} ms — {p2.design_summary}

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

    def _build_fixer_prompt(self, cand: Candidate, broken_code: str, error_detail: str) -> str:
        return f"""
You are the **Fast Repair Specialist** in an LLM Compiler.
The candidate `{cand.id}` (island={cand.island}) failed verification or compilation.
Fix the exact bug while preserving the core optimization strategy ({cand.design_summary}).

=== EXACT FAILURE DIAGNOSTIC ===
{error_detail[:1800]}

=== CONTRACT ===
{self.spec.contract_spec}

=== BROKEN C SOURCE ===
```c
{broken_code}
```

{self._proto}
""".strip()

    def _print_candidate_line(self, tag: str, c: Candidate) -> None:
        t = c.telemetry
        if c.is_valid:
            ss = self.bb.candidates.get(self.bb.single_shot_id or "")
            vs_ss = (
                f" | {ss.telemetry.median_ms / t.median_ms:.2f}x vs SingleShot"
                if ss and ss.is_valid and t.median_ms
                else ""
            )
            vs_py = (
                f" | {self.bb.python_baseline_ms / t.median_ms:.0f}x vs CPython"
                if self.bb.python_baseline_ms and t.median_ms
                else ""
            )
            print(
                f"  [{self.spec.id} | {tag}] {c.id}: PASS | prim={t.median_ms:.3f}ms ({t.throughput:.1f} {t.throughput_unit}) | "
                f"scale={t.scale_median_ms:.3f}ms ({self.spec.scale_ratio_name}={t.scaling_ratio:.2f}x) | "
                f"ASM(insns={t.asm_total_insns}, ymm={t.asm_ymm_insns}, zmm={t.asm_zmm_insns})"
                f"{vs_ss}{vs_py}"
            )
        else:
            err = (t.compile_error or t.ubsan_error or t.failed_case or "fail").splitlines()[0][:100]
            print(f"  [{self.spec.id} | {tag}] {c.id}: FAIL ({err})")
