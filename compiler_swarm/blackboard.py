"""Four-Zone Blackboard State Store (Benchmark-Agnostic Candidate DAG + Telemetry Ledger).

Zone 1: Frozen Semantic Contract & Adversarial Counterexample Bank
Zone 2: Candidate DAG (code, design card, island, correctness, telemetry)
Zone 3: Auto-generated Bottleneck Diagnostics (for current champions)
Zone 4: Dead-End Ledger (failed approaches / regressions to avoid repeating)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .benchmarks.base import BenchmarkSpec


def _atomic_replace_with_retry(tmp: Path, dst: Path, retries: int = 6, base_delay_s: float = 0.025) -> None:
    """Atomically replace `dst` with `tmp`, retrying transient Windows file-lock WinError 5/32."""
    last_exc: OSError | None = None
    for attempt in range(retries):
        try:
            tmp.replace(dst)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(base_delay_s * (2 ** attempt))
    if last_exc is not None:
        raise last_exc


def _fmt_opt(val: float | None, fmt: str = ".3f", suffix: str = "") -> str:
    return f"{val:{fmt}}{suffix}" if val is not None else "N/A"


def _summarize_expected(exp: dict[str, Any]) -> str:
    parts: list[str] = []
    for k, v in exp.items():
        if isinstance(v, dict) and "b64" in v and "len" in v:
            parts.append(f"{k}=<buf len={v['len']}>")
        else:
            parts.append(f"{k}={v}")
    return "{" + ", ".join(parts) + "}"


@dataclass
class Counterexample:
    id: str
    source: str  # "seed" | "red_team"
    description: str
    inputs: dict[str, Any]
    expected: dict[str, Any]


@dataclass
class Telemetry:
    compiled: bool = False
    compile_error: str = ""
    ubsan_passed: bool = False
    ubsan_error: str = ""
    guard_passed: bool = False
    correctness_passed: bool = False
    failed_case: str = ""
    verified_ce_count: int = 0
    # Primary benchmark metrics
    median_ms: float | None = None
    iqr_ms: float | None = None
    throughput: float | None = None
    throughput_unit: str = "MB/s"
    # Secondary / scaling benchmark metrics
    scale_median_ms: float | None = None
    scaling_ratio: float | None = None
    # Static binary / compiler telemetry
    rpass_vectorized: list[str] = field(default_factory=list)
    rpass_missed: list[str] = field(default_factory=list)
    asm_total_insns: int = 0
    asm_xmm_insns: int = 0
    asm_ymm_insns: int = 0
    asm_zmm_insns: int = 0
    asm_branch_insns: int = 0
    asm_snippet: str = ""
    # LLVM IR middle-end & llvm-mca static microarchitecture telemetry (Route A/B/C)
    opt_pipeline: str = ""
    mca_ipc: float | None = None
    mca_rthroughput: float | None = None
    mca_spill_count: int = 0
    mca_bottleneck_summary: str = ""


@dataclass
class Candidate:
    id: str
    parent_id: str | None
    island: str
    role: str
    model_tier: str
    generation: int
    design_summary: str
    code_path: str
    code_sha256: str
    telemetry: Telemetry = field(default_factory=Telemetry)
    red_team_audited: bool = False
    red_team_notes: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_latency_s: float = 0.0
    created_at: float = field(default_factory=time.time)

    @property
    def is_valid(self) -> bool:
        t = self.telemetry
        return (
            t.compiled
            and t.ubsan_passed
            and t.guard_passed
            and t.correctness_passed
            and t.median_ms is not None
        )


@dataclass
class DeadEnd:
    candidate_id: str
    island: str
    role: str
    summary: str
    failure_reason: str


@dataclass
class BottleneckDiagnosis:
    target_candidate_id: str
    island: str
    bottleneck_type: str  # "COMPILE_OR_UB" | "CORRECTNESS" | "ALGORITHMIC" | "SIMD" | "MICROARCH"
    headline: str
    evidence: list[str]
    recommended_role: str


class Blackboard:
    """Thread-safe persistent 4-zone blackboard saved atomically as JSON."""

    def __init__(self, run_dir: Path, spec: BenchmarkSpec):
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "candidates").mkdir(exist_ok=True)
        (self.run_dir / "build").mkdir(exist_ok=True)
        self.state_path = self.run_dir / "blackboard.json"
        self._lock = threading.Lock()
        self.spec = spec

        # Zone 1: Frozen Contract & Counterexamples
        self.task_name = spec.id
        self.quadrant = spec.quadrant
        self.contract_spec = spec.contract_spec
        self.python_ref_code = spec.python_ref_source
        self.counterexamples: list[Counterexample] = []

        # Baselines
        self.python_baseline_ms: float | None = None
        self.python_scale_ms: float | None = None
        self.single_shot_id: str | None = None

        # Zone 2: Candidate DAG
        self.candidates: dict[str, Candidate] = {}

        # Zone 3: Active Bottleneck Diagnostics (per island)
        self.diagnostics: dict[str, BottleneckDiagnosis] = {}

        # Zone 4: Dead-End Ledger
        self.dead_ends: list[DeadEnd] = []

        # Event log & Token telemetry summary
        self.events: list[dict[str, Any]] = []
        self.token_telemetry: dict[str, Any] = {}

    def set_token_telemetry(self, summary: dict[str, Any]) -> None:
        with self._lock:
            self.token_telemetry = summary
        self.save()

    def add_counterexample(self, ce: Counterexample) -> bool:
        key = json.dumps(ce.inputs, sort_keys=True)
        with self._lock:
            for existing in self.counterexamples:
                if json.dumps(existing.inputs, sort_keys=True) == key:
                    return False
            self.counterexamples.append(ce)
            self.events.append(
                {"ts": round(time.time(), 3), "kind": "counterexample_added", "id": ce.id, "source": ce.source, "desc": ce.description}
            )
        self.save()
        return True

    def add_candidate(self, cand: Candidate) -> None:
        with self._lock:
            self.candidates[cand.id] = cand
            self.events.append(
                {
                    "ts": round(time.time(), 3),
                    "kind": "candidate_evaluated",
                    "id": cand.id,
                    "parent_id": cand.parent_id,
                    "island": cand.island,
                    "role": cand.role,
                    "valid": cand.is_valid,
                    "median_ms": cand.telemetry.median_ms,
                    "scale_ms": cand.telemetry.scale_median_ms,
                    "scaling_ratio": cand.telemetry.scaling_ratio,
                    "ymm": cand.telemetry.asm_ymm_insns,
                    "zmm": cand.telemetry.asm_zmm_insns,
                }
            )
        self.save()

    def add_dead_end(self, de: DeadEnd) -> None:
        with self._lock:
            self.dead_ends.append(de)
        self.save()

    def log_event(self, kind: str, payload: dict[str, Any], persist: bool = False) -> None:
        with self._lock:
            self.events.append({"ts": round(time.time(), 3), "kind": kind, **payload})
        if persist:
            self.save()

    def valid_candidates(self, island: str | None = None, exclude_single_shot: bool = False) -> list[Candidate]:
        with self._lock:
            cands = list(self.candidates.values())
        res = []
        for c in cands:
            if not c.is_valid:
                continue
            if exclude_single_shot and c.island == "single_shot":
                continue
            if island is not None and c.island != island:
                continue
            res.append(c)
        res.sort(key=lambda c: c.telemetry.median_ms or 1e18)
        return res

    def global_champion(self, exclude_single_shot: bool = False) -> Candidate | None:
        valids = self.valid_candidates(exclude_single_shot=exclude_single_shot)
        return valids[0] if valids else None

    def diagnose_candidate(self, cand: Candidate) -> BottleneckDiagnosis:
        t = cand.telemetry
        if not t.compiled:
            diag = BottleneckDiagnosis(
                target_candidate_id=cand.id,
                island=cand.island,
                bottleneck_type="COMPILE_OR_UB",
                headline="Compilation failed",
                evidence=[t.compile_error[:1200]],
                recommended_role="fast_fixer",
            )
        elif not t.ubsan_passed:
            diag = BottleneckDiagnosis(
                target_candidate_id=cand.id,
                island=cand.island,
                bottleneck_type="COMPILE_OR_UB",
                headline="Undefined Behavior caught by UBSan",
                evidence=[t.ubsan_error[:1200]],
                recommended_role="fast_fixer",
            )
        elif not t.guard_passed or not t.correctness_passed:
            diag = BottleneckDiagnosis(
                target_candidate_id=cand.id,
                island=cand.island,
                bottleneck_type="CORRECTNESS",
                headline="Semantic mismatch or guard failure against Python oracle",
                evidence=[t.failed_case[:1200]],
                recommended_role="fast_fixer",
            )
        else:
            custom = self.spec.diagnose_algorithmic_bottleneck(t)
            if custom is not None:
                btype, headline, ev, role = custom
                diag = BottleneckDiagnosis(
                    target_candidate_id=cand.id,
                    island=cand.island,
                    bottleneck_type=btype,
                    headline=headline,
                    evidence=ev,
                    recommended_role=role,
                )
            elif t.asm_ymm_insns == 0 and t.asm_zmm_insns == 0:
                diag = BottleneckDiagnosis(
                    target_candidate_id=cand.id,
                    island=cand.island,
                    bottleneck_type="SIMD",
                    headline=(
                        f"Scalar execution only (0 YMM / 0 ZMM SIMD instructions on AVX-512 Tiger Lake CPU; "
                        f"current {_fmt_opt(t.median_ms, '.3f', 'ms')}, {_fmt_opt(t.throughput, '.1f', ' ' + t.throughput_unit)})"
                    ),
                    evidence=[
                        f"Static ASM: {t.asm_total_insns} insns, {t.asm_branch_insns} branches, 0 YMM, 0 ZMM.",
                        f"Clang missed vectorization: {t.rpass_missed[:3]}",
                        "Target CPU supports AVX2, BMI2, POPCNT, and AVX-512F/BW/VL/DQ/VBMI/VBMI2/VPOPCNTDQ.",
                    ],
                    recommended_role="simd_architect",
                )
            else:
                diag = BottleneckDiagnosis(
                    target_candidate_id=cand.id,
                    island=cand.island,
                    bottleneck_type="MICROARCH",
                    headline=(
                        f"Vectorized candidate ({t.asm_ymm_insns} YMM, {t.asm_zmm_insns} ZMM insns; "
                        f"{_fmt_opt(t.median_ms, '.3f', 'ms')}, {_fmt_opt(t.throughput, '.1f', ' ' + t.throughput_unit)}) — micro-arch / crossover headroom"
                    ),
                    evidence=[
                        f"Static ASM: {t.asm_total_insns} insns, {t.asm_branch_insns} branches, {t.asm_ymm_insns} YMM, {t.asm_zmm_insns} ZMM.",
                        f"Scaling {self.spec.scale_ratio_name} = {_fmt_opt(t.scaling_ratio, '.2f', 'x')}.",
                        "Inspect hot ASM loop for wasted instructions, branch mispredictions, memory traffic, or wider AVX-512 saturation.",
                    ],
                    recommended_role="microarch_optimizer",
                )

        with self._lock:
            self.diagnostics[cand.island] = diag
        self.save()
        return diag

    def format_brief_for_agent(
        self,
        focus_island: str | None = None,
        max_dead_ends: int = 8,
        *,
        compact: bool = False,
    ) -> str:
        lines: list[str] = []
        lines.append(f"=== BENCHMARK: {self.spec.id} ({self.spec.quadrant}: {self.spec.title}) ===")
        lines.append("=== ZONE 1: FROZEN CONTRACT & ADVERSARIAL COUNTEREXAMPLES ===")
        contract_txt = self.spec.compact_contract_spec if compact else self.contract_spec
        lines.append(contract_txt.strip())
        red_ces = [ce for ce in self.counterexamples if ce.source == "red_team"]
        lines.append(
            f"Total test cases in oracle bank: {len(self.counterexamples)} "
            f"(including {len(red_ces)} Red-Team adversarial cases)."
        )
        if red_ces:
            lines.append("Recent Red-Team traps that MUST pass:")
            for ce in red_ces[-6:]:
                lines.append(f"  - [{ce.id}] {ce.description} (expected={_summarize_expected(ce.expected)})")

        lines.append("\n=== ZONE 2: LEADERBOARD & CANDIDATE TELEMETRY ===")
        if self.python_baseline_ms is not None:
            lines.append(f"CPython baseline ({self.spec.primary_label}): {self.python_baseline_ms:.2f} ms")
        if self.single_shot_id and self.single_shot_id in self.candidates:
            ss = self.candidates[self.single_shot_id]
            if ss.is_valid:
                lines.append(
                    f"Single-Shot C -O3 baseline [{ss.id}]: {_fmt_opt(ss.telemetry.median_ms, '.3f', ' ms')} "
                    f"({_fmt_opt(ss.telemetry.throughput, '.1f', ' ' + ss.telemetry.throughput_unit)}, "
                    f"{self.spec.scale_ratio_name}={_fmt_opt(ss.telemetry.scaling_ratio, '.2f', 'x')}) — {ss.design_summary}"
                )

        for idx, c in enumerate(self.valid_candidates()[:6], 1):
            t = c.telemetry
            lines.append(
                f"#{idx} [{c.id}] island={c.island} role={c.role} | "
                f"primary={_fmt_opt(t.median_ms, '.3f', 'ms')} ({_fmt_opt(t.throughput, '.1f', ' ' + t.throughput_unit)}) | "
                f"scale={_fmt_opt(t.scale_median_ms, '.3f', 'ms')} ({self.spec.scale_ratio_name}={_fmt_opt(t.scaling_ratio, '.2f', 'x')}) | "
                f"ASM(insns={t.asm_total_insns}, ymm={t.asm_ymm_insns}, zmm={t.asm_zmm_insns}, br={t.asm_branch_insns}) | "
                f"summary: {c.design_summary}"
            )

        lines.append("\n=== ZONE 3: BOTTLENECK DIAGNOSTICS ===")
        diag_items = (
            [self.diagnostics[focus_island]]
            if focus_island and focus_island in self.diagnostics
            else list(self.diagnostics.values())
        )
        for d in diag_items:
            lines.append(f"[{d.island} -> {d.target_candidate_id}] ({d.bottleneck_type}) {d.headline}")
            for ev in d.evidence:
                lines.append(f"  * {ev}")

        if self.dead_ends:
            lines.append("\n=== ZONE 4: DEAD-END LEDGER (DO NOT REPEAT) ===")
            for de in self.dead_ends[-max_dead_ends:]:
                lines.append(f"  - [{de.candidate_id}/{de.island}] {de.summary} -> FAILED: {de.failure_reason[:180]}")

        return "\n".join(lines)

    def save(self) -> None:
        with self._lock:
            payload = {
                "task_name": self.task_name,
                "quadrant": self.quadrant,
                "primary_label": self.spec.primary_label,
                "scale_label": self.spec.scale_label,
                "scale_ratio_name": self.spec.scale_ratio_name,
                "throughput_unit": self.spec.throughput_unit,
                "python_baseline_ms": self.python_baseline_ms,
                "python_scale_ms": self.python_scale_ms,
                "single_shot_id": self.single_shot_id,
                "counterexamples": [asdict(ce) for ce in self.counterexamples],
                "candidates": {cid: asdict(c) for cid, c in self.candidates.items()},
                "diagnostics": {k: asdict(v) for k, v in self.diagnostics.items()},
                "dead_ends": [asdict(de) for de in self.dead_ends],
                "events": self.events,
                "token_telemetry": self.token_telemetry,
            }
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            _atomic_replace_with_retry(tmp, self.state_path)
