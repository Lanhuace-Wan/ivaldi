"""Fine-Grained Token Consumption & Efficiency Telemetry Ledger.

Tracks every LLM call with exact API usage (when available) or code/CJK-aware heuristic
BPE estimation (for stateless bridge backends), plus character/byte counts and efficiency
rollups by tier, role, island, and generation to guide future token-efficiency optimization.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Code- & CJK-aware tokenization regex (zero external dependencies)
_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUM_RE = re.compile(r"0x[0-9a-fA-F]+|\d+(?:\.\d+)?")
_PUNCT_RE = re.compile(r"[^\sA-Za-z0-9_\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+")


def estimate_tokens(text: str) -> int:
    """Estimate BPE token count for mixed English/Chinese + C/ASM code using pure stdlib.

    Significantly more accurate than naive `len(text) / 4` on C/ASM code (heavy punctuation,
    hex constants, snake_case identifiers) and CJK prose (~1.35 tokens per CJK char).
    """
    if not text:
        return 0
    tokens = 0.0

    # 1. CJK characters (~1.35 BPE tokens per character on average across modern tokenizers)
    cjk_count = len(_CJK_RE.findall(text))
    tokens += cjk_count * 1.35

    # Strip CJK for ASCII/code scan
    ascii_part = _CJK_RE.sub(" ", text)

    # 2. Identifiers (split snake_case & camelCase subwords; ~1 token per <=6-char subword)
    for ident in _IDENT_RE.findall(ascii_part):
        parts = [p for seg in ident.split("_") if seg for p in (_CAMEL_SPLIT_RE.findall(seg) or [seg])]
        underscores = ident.count("_")
        for p in parts:
            tokens += max(1.0, math.ceil(len(p) / 6.0))
        tokens += underscores * 0.35

    # 3. Numeric literals & hex constants (e.g. 0x9E3779B97F4A7C15ULL -> ~5-6 tokens)
    for num in _NUM_RE.findall(ascii_part):
        tokens += max(1.0, math.ceil(len(num) / 3.0))

    # 4. Punctuation / operators / brackets (typically ~0.65 tokens per char in code)
    for sym in _PUNCT_RE.findall(ascii_part):
        tokens += max(1.0, len(sym) * 0.65)

    # 5. Newlines (indentation/line breaks add ~0.25 extra tokens per line)
    tokens += ascii_part.count("\n") * 0.25

    return max(1, int(round(tokens)))


_MODEL_LABEL_ALIASES: dict[str, str] = {
    "Gemini-4-Neon-Low": "Gemini 4 Neon (Low)",
    "Gemini-4-Neon-Medium": "Gemini 4 Neon (Medium)",
    "Claude-Opus-5.5-Medium": "Claude Opus 5.5 (Medium)",
}


def normalize_model_label(label: str) -> str:
    return _MODEL_LABEL_ALIASES.get(label, label)


@dataclass
class TokenCallRecord:
    call_id: int
    ts: float
    tier: str               # "fast" | "frontier" | "redteam"
    model_label: str
    role: str               # e.g. "algorithmist", "fast_fixer", "red_team_breaker"
    island: str             # e.g. "single_shot", "island_algo", "crossover", "red_team"
    generation: int
    candidate_id: str | None
    outcome: str            # "pending" | "pass" | "fail" | "repaired" | "red_team_pass" | "red_team_break" | "llm_error" | "parse_error"
    ok: bool
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    prompt_chars: int
    completion_chars: int
    usage_source: str       # "api_exact" | "estimated"


class TokenLedger:
    """Thread-safe per-run token telemetry ledger with JSONL persistence and efficiency analytics."""

    def __init__(self, jsonl_path: Path | None = None):
        self._lock = threading.Lock()
        self._records: list[TokenCallRecord] = []
        self._savings: list[dict[str, Any]] = []
        self._seq = 0
        self.jsonl_path = jsonl_path
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def record_saving(self, kind: str, estimated_tokens_saved: int, detail: str = "") -> None:
        """Log a concrete token-saving optimization triggered during compilation."""
        with self._lock:
            self._savings.append(
                {
                    "ts": round(time.time(), 3),
                    "kind": kind,
                    "estimated_tokens_saved": max(0, int(estimated_tokens_saved)),
                    "detail": detail,
                }
            )

    def set_jsonl_path(self, path: Path) -> None:
        with self._lock:
            self.jsonl_path = path
            path.parent.mkdir(parents=True, exist_ok=True)
            # Flush any already-recorded items
            if self._records:
                with path.open("w", encoding="utf-8") as f:
                    for r in self._records:
                        f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    def record(
        self,
        *,
        tier: str,
        model_label: str,
        role: str,
        island: str,
        generation: int,
        ok: bool,
        latency_s: float,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        total_tokens: int,
        prompt_chars: int,
        completion_chars: int,
        usage_source: str,
        candidate_id: str | None = None,
        outcome: str = "pending",
    ) -> TokenCallRecord:
        with self._lock:
            self._seq += 1
            rec = TokenCallRecord(
                call_id=self._seq,
                ts=round(time.time(), 3),
                tier=tier,
                model_label=model_label,
                role=role,
                island=island,
                generation=generation,
                candidate_id=candidate_id,
                outcome=outcome,
                ok=ok,
                latency_s=round(latency_s, 3),
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                reasoning_tokens=int(reasoning_tokens),
                total_tokens=int(total_tokens),
                prompt_chars=int(prompt_chars),
                completion_chars=int(completion_chars),
                usage_source=usage_source,
            )
            self._records.append(rec)
            self._rewrite_jsonl_locked()
            return rec

    def update_call(self, call_id: int, *, candidate_id: str | None = None, outcome: str | None = None) -> None:
        with self._lock:
            for r in self._records:
                if r.call_id == call_id:
                    if candidate_id is not None:
                        r.candidate_id = candidate_id
                    if outcome is not None:
                        r.outcome = outcome
                    break
            self._rewrite_jsonl_locked()

    def _rewrite_jsonl_locked(self) -> None:
        if self.jsonl_path is None:
            return
        tmp = self.jsonl_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in self._records:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        for attempt in range(6):
            try:
                tmp.replace(self.jsonl_path)
                return
            except PermissionError:
                if attempt + 1 == 6:
                    raise
                time.sleep(0.025 * (2 ** attempt))

    def records(self) -> list[TokenCallRecord]:
        with self._lock:
            return list(self._records)

    def summarize(
        self,
        *,
        champion_speedup_vs_ss: float | None = None,
        champion_speedup_vs_py: float | None = None,
        champion_lineage_ids: set[str] | None = None,
        gen1_best_ms: float | None = None,
        gen2_best_ms: float | None = None,
        gen3_best_ms: float | None = None,
    ) -> dict[str, Any]:
        recs = self.records()
        tot_p = sum(r.prompt_tokens for r in recs)
        tot_c = sum(r.completion_tokens for r in recs)
        tot_r = sum(r.reasoning_tokens for r in recs)
        tot_all = sum(r.total_tokens for r in recs)
        tot_lat = round(sum(r.latency_s for r in recs), 2)
        tot_p_chars = sum(r.prompt_chars for r in recs)
        tot_c_chars = sum(r.completion_chars for r in recs)

        def _group_by(key_fn) -> dict[str, dict[str, Any]]:
            groups: dict[str, dict[str, Any]] = {}
            for r in recs:
                k = str(key_fn(r))
                g = groups.setdefault(
                    k,
                    {
                        "calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "total_tokens": 0,
                        "latency_s": 0.0,
                    },
                )
                g["calls"] += 1
                g["prompt_tokens"] += r.prompt_tokens
                g["completion_tokens"] += r.completion_tokens
                g["reasoning_tokens"] += r.reasoning_tokens
                g["total_tokens"] += r.total_tokens
                g["latency_s"] = round(g["latency_s"] + r.latency_s, 2)
            for g in groups.values():
                g["share_pct"] = round((g["total_tokens"] / tot_all * 100.0), 1) if tot_all > 0 else 0.0
            return groups

        wasted_outcomes = {"fail", "llm_error", "parse_error"}
        rework_roles = {"fast_fixer", "post_redteam_repair", "frontier_repair"}
        redteam_roles = {"red_team_breaker"}

        wasted_tokens = sum(r.total_tokens for r in recs if r.outcome in wasted_outcomes)
        rework_tokens = sum(r.total_tokens for r in recs if r.role in rework_roles)
        redteam_tokens = sum(r.total_tokens for r in recs if r.role in redteam_roles)

        primary_synth_recs = [r for r in recs if r.role not in rework_roles and r.role not in redteam_roles]
        first_pass_valid = sum(1 for r in primary_synth_recs if r.outcome == "pass")
        first_pass_rate = (
            round(first_pass_valid / len(primary_synth_recs) * 100.0, 1) if primary_synth_recs else 0.0
        )

        rt_recs = [r for r in recs if r.role in redteam_roles]
        rt_breaks = sum(1 for r in rt_recs if r.outcome == "red_team_break")

        lineage_tokens = (
            sum(r.total_tokens for r in recs if r.candidate_id and r.candidate_id in champion_lineage_ids)
            if champion_lineage_ids
            else 0
        )
        lineage_pct = round(lineage_tokens / tot_all * 100.0, 1) if (tot_all > 0 and champion_lineage_ids) else 0.0

        gen2_tokens = sum(r.total_tokens for r in recs if r.generation == 2 and r.role not in redteam_roles)
        gen2_gain_x = (
            round(gen1_best_ms / gen2_best_ms, 4)
            if (gen1_best_ms and gen2_best_ms and gen2_best_ms > 0)
            else None
        )

        sources: dict[str, int] = {}
        for r in recs:
            sources[r.usage_source] = sources.get(r.usage_source, 0) + 1

        speedup_per_10k_ss = (
            round(champion_speedup_vs_ss / (tot_all / 10_000.0), 3)
            if (champion_speedup_vs_ss is not None and tot_all > 0)
            else None
        )
        speedup_per_10k_py = (
            round(champion_speedup_vs_py / (tot_all / 10_000.0), 2)
            if (champion_speedup_vs_py is not None and tot_all > 0)
            else None
        )

        with self._lock:
            savings_copy = list(self._savings)
        est_saved_total = sum(int(s.get("estimated_tokens_saved", 0)) for s in savings_copy)
        savings_by_kind: dict[str, dict[str, int]] = {}
        for s in savings_copy:
            k = str(s["kind"])
            entry = savings_by_kind.setdefault(k, {"events": 0, "estimated_tokens_saved": 0})
            entry["events"] += 1
            entry["estimated_tokens_saved"] += int(s.get("estimated_tokens_saved", 0))

        return {
            "total_calls": len(recs),
            "prompt_tokens": tot_p,
            "completion_tokens": tot_c,
            "reasoning_tokens": tot_r,
            "total_tokens": tot_all,
            "estimated_tokens_saved": est_saved_total,
            "token_optimizations": savings_by_kind,
            "prompt_chars": tot_p_chars,
            "completion_chars": tot_c_chars,
            "prompt_to_completion_ratio": round(tot_p / max(1, tot_c), 2),
            "total_llm_latency_s": tot_lat,
            "usage_sources": sources,
            "wasted_tokens": wasted_tokens,
            "wasted_pct": round((wasted_tokens / tot_all * 100.0), 1) if tot_all > 0 else 0.0,
            "rework_tokens": rework_tokens,
            "rework_pct": round((rework_tokens / tot_all * 100.0), 1) if tot_all > 0 else 0.0,
            "redteam_tokens": redteam_tokens,
            "redteam_pct": round((redteam_tokens / tot_all * 100.0), 1) if tot_all > 0 else 0.0,
            "first_pass_valid_calls": first_pass_valid,
            "primary_synthesis_calls": len(primary_synth_recs),
            "first_pass_valid_rate_pct": first_pass_rate,
            "redteam_calls": len(rt_recs),
            "redteam_break_calls": rt_breaks,
            "champion_lineage_tokens": lineage_tokens,
            "champion_lineage_pct": lineage_pct,
            "gen1_best_ms": gen1_best_ms,
            "gen2_best_ms": gen2_best_ms,
            "gen3_best_ms": gen3_best_ms,
            "gen2_tokens": gen2_tokens,
            "gen2_marginal_gain_x": gen2_gain_x,
            "speedup_vs_ss_per_10k_tokens": speedup_per_10k_ss,
            "speedup_vs_py_per_10k_tokens": speedup_per_10k_py,
            "by_tier": _group_by(lambda r: r.tier),
            "by_model": _group_by(lambda r: normalize_model_label(r.model_label)),
            "by_role": _group_by(lambda r: r.role),
            "by_island": _group_by(lambda r: r.island),
            "by_generation": _group_by(lambda r: f"G{r.generation}"),
            "calls": [asdict(r) for r in recs],
        }
