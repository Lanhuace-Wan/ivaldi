"""Pluggable Multi-Tier LLM Client with Fine-Grained Token Consumption Telemetry.

Supports:
1. `agy_bridge` (Antigravity local skill bridge scripts + CSRF token):
   - fast tier:     Gemini 4 Neon (Low)
   - frontier tier: Gemini 4 Neon (Medium)
   - redteam tier:  Claude Opus 5.5 (Medium)
2. `openai_compat` (OPENAI_API_KEY) — captures exact API `usage` tokens!
3. `gemini_http`   (GEMINI_API_KEY) — captures exact API `usageMetadata` tokens!
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .token_telemetry import TokenLedger, estimate_tokens

_BRIDGE_HEADER_RE = re.compile(
    r"^===\s*\[Stateless\s+(?:Worker\s+Result|Adversarial\s+Review)\s+by\s+(.+?)\s*\((MODEL_[^|\s)]+|[^|\s)]+)\s*\|.*?\]\s*===\s*\n*",
    re.IGNORECASE,
)


def _strip_bridge_banner(raw_text: str, fallback_label: str) -> tuple[str, str]:
    """Strip the 1-line Antigravity stateless bridge wrapper banner and extract exact model label."""
    m = _BRIDGE_HEADER_RE.match(raw_text)
    if not m:
        return raw_text, fallback_label
    actual_label = m.group(1).strip() or fallback_label
    cleaned = raw_text[m.end() :].lstrip()
    return cleaned, actual_label


_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0


@dataclass
class LLMResponse:
    text: str
    model_label: str
    latency_s: float
    ok: bool
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    prompt_chars: int = 0
    completion_chars: int = 0
    usage_source: str = "estimated"  # "api_exact" | "estimated"
    call_id: int = 0


class LLMClient:
    def __init__(self, backend: str = "auto", ledger: TokenLedger | None = None):
        self.home = Path.home()
        self.neon_script = self.home / ".gemini/config/skills/flash-subagent-offload/scripts/invoke_neon_low.ps1"
        self.opus_script = self.home / ".gemini/config/skills/opus-adversarial-review/scripts/invoke_opus.ps1"

        if backend == "auto":
            if (
                os.environ.get("ANTIGRAVITY_CSRF_TOKEN")
                and self.neon_script.exists()
                and self.opus_script.exists()
            ):
                self.backend = "agy_bridge"
            elif os.environ.get("OPENAI_API_KEY"):
                self.backend = "openai_compat"
            elif os.environ.get("GEMINI_API_KEY"):
                self.backend = "gemini_http"
            else:
                raise RuntimeError(
                    "No LLM backend available. Set OPENAI_API_KEY / GEMINI_API_KEY or run inside Antigravity bridge."
                )
        else:
            self.backend = backend

        self._stats_lock = threading.Lock()
        self.call_count = 0
        self.total_latency_s = 0.0
        self.tier_counts: dict[str, int] = {}
        self.ledger = ledger if ledger is not None else TokenLedger()

    def generate(
        self,
        tier: str,
        prompt: str,
        timeout: int = 360,
        *,
        role: str = "unknown",
        island: str = "unknown",
        generation: int = 0,
    ) -> LLMResponse:
        """Invoke an LLM at tier ('fast' | 'frontier' | 'redteam') and log token telemetry."""
        t0 = time.perf_counter()
        if self.backend == "agy_bridge":
            resp = self._call_agy_bridge(tier, prompt, timeout)
        elif self.backend == "openai_compat":
            resp = self._call_openai_compat(tier, prompt, timeout)
        elif self.backend == "gemini_http":
            resp = self._call_gemini_http(tier, prompt, timeout)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        resp.latency_s = round(time.perf_counter() - t0, 3)
        resp.prompt_chars = len(prompt)
        resp.completion_chars = len(resp.text)

        # Fill heuristic token estimates whenever exact API usage was not supplied
        if resp.usage_source != "api_exact" or resp.total_tokens == 0:
            resp.prompt_tokens = estimate_tokens(prompt)
            resp.completion_tokens = estimate_tokens(resp.text) if resp.text else 0
            resp.reasoning_tokens = 0
            resp.total_tokens = resp.prompt_tokens + resp.completion_tokens
            resp.usage_source = "estimated"

        with self._stats_lock:
            self.call_count += 1
            self.total_latency_s += resp.latency_s
            self.tier_counts[tier] = self.tier_counts.get(tier, 0) + 1

        rec = self.ledger.record(
            tier=tier,
            model_label=resp.model_label,
            role=role,
            island=island,
            generation=generation,
            ok=resp.ok,
            latency_s=resp.latency_s,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            reasoning_tokens=resp.reasoning_tokens,
            total_tokens=resp.total_tokens,
            prompt_chars=resp.prompt_chars,
            completion_chars=resp.completion_chars,
            usage_source=resp.usage_source,
            outcome="pending" if resp.ok else "llm_error",
        )
        resp.call_id = rec.call_id
        return resp

    def _call_agy_bridge(self, tier: str, prompt: str, timeout: int) -> LLMResponse:
        if tier == "fast":
            script = self.neon_script
            ps_tier = "Low"
            label = "Gemini 4 Neon (Low)"
        elif tier == "frontier":
            script = self.neon_script
            ps_tier = "Medium"
            label = "Gemini 4 Neon (Medium)"
        elif tier == "redteam":
            script = self.opus_script
            ps_tier = "Medium"
            label = "Claude Opus 5.5 (Medium)"
        else:
            raise ValueError(f"Unknown tier: {tier}")

        with tempfile.TemporaryDirectory(prefix="swarm_llm_", ignore_cleanup_errors=True) as td:
            pfile = Path(td) / "prompt.txt"
            ofile = Path(td) / "output.txt"
            pfile.write_text(prompt, encoding="utf-8")

            cmd = [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-PromptFile",
                str(pfile),
                "-Tier",
                ps_tier,
                "-OutputFile",
                str(ofile),
                "-TimeoutSeconds",
                str(timeout),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout + 20,
                    creationflags=_LOW_PRIO_FLAGS,
                )
            except subprocess.TimeoutExpired:
                return LLMResponse(text="", model_label=label, latency_s=0.0, ok=False, error="Timeout")

            if proc.returncode == 0 and ofile.exists():
                content = ofile.read_text(encoding="utf-8", errors="replace").strip()
                if content:
                    cleaned, actual_lbl = _strip_bridge_banner(content, label)
                    return LLMResponse(text=cleaned, model_label=actual_lbl, latency_s=0.0, ok=True)

            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode == 0 and out:
                cleaned, actual_lbl = _strip_bridge_banner(out, label)
                return LLMResponse(text=cleaned, model_label=actual_lbl, latency_s=0.0, ok=True)
            return LLMResponse(
                text="",
                model_label=label,
                latency_s=0.0,
                ok=False,
                error=f"Bridge exit {proc.returncode}: {(err or out)[:800]}",
            )

    def _call_openai_compat(self, tier: str, prompt: str, timeout: int) -> LLMResponse:
        api_key = os.environ["OPENAI_API_KEY"]
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.environ.get(
            "SWARM_FAST_MODEL" if tier == "fast" else "SWARM_FRONTIER_MODEL",
            "gpt-4o-mini" if tier == "fast" else "gpt-4o",
        )
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.4 if tier != "fast" else 0.1,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens", 0) or 0)
                c_tok = int(usage.get("completion_tokens", 0) or 0)
                r_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
                t_tok = int(usage.get("total_tokens", p_tok + c_tok) or 0)
                src = "api_exact" if t_tok > 0 else "estimated"
                return LLMResponse(
                    text=txt,
                    model_label=model,
                    latency_s=0.0,
                    ok=True,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=t_tok,
                    usage_source=src,
                )
        except Exception as exc:
            return LLMResponse(text="", model_label=model, latency_s=0.0, ok=False, error=str(exc))

    def _call_gemini_http(self, tier: str, prompt: str, timeout: int) -> LLMResponse:
        api_key = os.environ["GEMINI_API_KEY"]
        model = os.environ.get(
            "SWARM_FAST_MODEL" if tier == "fast" else "SWARM_FRONTIER_MODEL",
            "gemini-2.5-flash" if tier == "fast" else "gemini-2.5-pro",
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                um = data.get("usageMetadata") or {}
                p_tok = int(um.get("promptTokenCount", 0) or 0)
                c_tok = int(um.get("candidatesTokenCount", 0) or 0)
                r_tok = int(um.get("thoughtsTokenCount", 0) or 0)
                t_tok = int(um.get("totalTokenCount", p_tok + c_tok + r_tok) or 0)
                src = "api_exact" if t_tok > 0 else "estimated"
                return LLMResponse(
                    text=txt,
                    model_label=model,
                    latency_s=0.0,
                    ok=True,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=t_tok,
                    usage_source=src,
                )
        except Exception as exc:
            return LLMResponse(text="", model_label=model, latency_s=0.0, ok=False, error=str(exc))


_C_BLOCK_RE = re.compile(r"```(?:c|cpp|c\+\+)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SUMMARY_RE = re.compile(r"DESIGN_SUMMARY\s*:\s*(.+)", re.IGNORECASE)
_SEARCH_REPLACE_RE = re.compile(
    r"<{5,9}[ \t]*SEARCH[ \t]*\r?\n(.*?)\r?\n={5,9}[ \t]*\r?\n(?:(.*?)\r?\n)?>{5,9}[ \t]*REPLACE[ \t]*",
    re.DOTALL,
)
_CONFLICT_MARKER_RE = re.compile(
    r"^[ \t]*<{5,9}[ \t]*SEARCH\b|^[ \t]*={7,9}[ \t]*$|^[ \t]*>{5,9}[ \t]*REPLACE\b",
    re.MULTILINE,
)


def extract_c_and_summary(raw_text: str, symbol_name: str = "") -> tuple[str | None, str]:
    """Extract the largest ```c ... ``` code block (excluding `SEARCH/REPLACE` diff blocks, preferring `symbol_name`)."""
    summary_m = _SUMMARY_RE.search(raw_text)
    summary = summary_m.group(1).strip() if summary_m else "No summary provided"
    blocks = [b.strip() for b in _C_BLOCK_RE.findall(raw_text) if not _CONFLICT_MARKER_RE.search(b)]
    if not blocks:
        return None, summary
    if symbol_name:
        matching = [b for b in blocks if symbol_name in b]
        if matching:
            return max(matching, key=len), summary
    return max(blocks, key=len), summary


def apply_search_replace_blocks(
    original_code: str,
    raw_response: str,
) -> tuple[str | None, str]:
    """Apply `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` blocks with CRLF normalization & unique-match safety.

    Fail-closed on ambiguity: EVERY `SEARCH` block must match **uniquely (`count == 1`)** in the current text
    (first tried via exact LF-normalized substring, then via trailing-whitespace-normalized line sequence).
    Returns `(patched_code, error_reason)` where `patched_code` is `None` if no blocks exist or any block fails.
    """
    matches = list(_SEARCH_REPLACE_RE.finditer(raw_response))
    if not matches:
        return None, "no_search_replace_blocks"

    cur = original_code.replace("\r\n", "\n")
    for idx, m in enumerate(matches):
        search_txt = m.group(1).replace("\r\n", "\n")
        raw_rep = m.group(2)
        replace_txt = raw_rep.replace("\r\n", "\n") if raw_rep is not None else ""
        if not search_txt.strip():
            return None, f"block_{idx}_empty_search"

        exact_cnt = cur.count(search_txt)
        if exact_cnt == 1:
            cur = cur.replace(search_txt, replace_txt, 1)
            continue
        if exact_cnt > 1:
            return None, f"block_{idx}_ambiguous_exact_matches({exact_cnt})"

        # Secondary fallback: line-by-line trailing-whitespace-stripped unique match
        cur_lines = cur.split("\n")
        s_lines = [ln.rstrip() for ln in search_txt.split("\n")]
        n_s = len(s_lines)
        hit_indices: list[int] = []
        for i in range(len(cur_lines) - n_s + 1):
            if [cur_lines[i + k].rstrip() for k in range(n_s)] == s_lines:
                hit_indices.append(i)
        if len(hit_indices) == 1:
            h = hit_indices[0]
            r_lines = replace_txt.split("\n") if raw_rep is not None else []
            cur_lines = cur_lines[:h] + r_lines + cur_lines[h + n_s :]
            cur = "\n".join(cur_lines)
            continue
        if len(hit_indices) > 1:
            return None, f"block_{idx}_ambiguous_line_matches({len(hit_indices)})"
        return None, f"block_{idx}_search_not_found"

    if _CONFLICT_MARKER_RE.search(cur):
        return None, "residual_conflict_markers"
    return cur, ""


def extract_c_or_apply_patch(
    raw_text: str,
    original_code: str,
    *,
    symbol_name: str = "",
) -> tuple[str | None, str, str]:
    """Extract a repair candidate via `SEARCH/REPLACE` diff blocks first, falling back to clean full ```c``` extraction.

    Returns `(c_code, summary, mode)` where `mode` is `"patch"`, `"full_c"`, or `"failed:<reason>"`.
    """
    summary_m = _SUMMARY_RE.search(raw_text)
    summary = summary_m.group(1).strip() if summary_m else "Localized repair"

    if _CONFLICT_MARKER_RE.search(raw_text):
        patched, err = apply_search_replace_blocks(original_code, raw_text)
        if patched is not None and (not symbol_name or symbol_name in patched):
            return patched, summary, "patch"
        full_c, full_sum = extract_c_and_summary(raw_text, symbol_name=symbol_name)
        if full_c:
            return full_c, full_sum, "full_c"
        return None, summary, f"failed:{err}"

    full_c, full_sum = extract_c_and_summary(raw_text, symbol_name=symbol_name)
    if full_c:
        return full_c, full_sum, "full_c"
    return None, summary, "failed:no_code_block"


def extract_json_payload(raw_text: str) -> list | dict | None:
    """Extract JSON block from Red-Team output (preferring outermost delimiter)."""
    blocks = _JSON_BLOCK_RE.findall(raw_text)
    candidates = [b.strip() for b in blocks] + [raw_text.strip()]
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            pairs = sorted(
                [(cand.find(o), o, c) for o, c in (("[", "]"), ("{", "}")) if cand.find(o) != -1],
                key=lambda item: item[0],
            )
            for i, _, close_ch in pairs:
                j = cand.rfind(close_ch)
                if j > i:
                    try:
                        return json.loads(cand[i : j + 1])
                    except Exception:
                        pass
    return None
