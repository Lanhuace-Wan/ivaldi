"""Pluggable Multi-Tier LLM Client for the Blackboard Swarm Compiler.

Supports two backends out of the box:
1. `agy_bridge` (auto-selected when Antigravity local skill bridge scripts + CSRF token are present):
   - fast tier:     Gemini 4 Neon (Low)  via invoke_neon_low.ps1 -Tier Low
   - frontier tier: Gemini 4 Neon (High) via invoke_neon_low.ps1 -Tier High
   - redteam tier:  Claude Opus (High)   via invoke_opus.ps1 -Tier High
2. `openai_compat` (when OPENAI_API_KEY is set) or `gemini_http` (when GEMINI_API_KEY is set).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0


@dataclass
class LLMResponse:
    text: str
    model_label: str
    latency_s: float
    ok: bool
    error: str = ""


class LLMClient:
    def __init__(self, backend: str = "auto"):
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

        self.call_count = 0
        self.total_latency_s = 0.0
        self.tier_counts: dict[str, int] = {}

    def generate(self, tier: str, prompt: str, timeout: int = 240) -> LLMResponse:
        """Invoke an LLM at the requested tier: 'fast' | 'frontier' | 'redteam'."""
        t0 = time.perf_counter()
        if self.backend == "agy_bridge":
            resp = self._call_agy_bridge(tier, prompt, timeout)
        elif self.backend == "openai_compat":
            resp = self._call_openai_compat(tier, prompt, timeout)
        elif self.backend == "gemini_http":
            resp = self._call_gemini_http(tier, prompt, timeout)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        resp.latency_s = round(time.perf_counter() - t0, 2)
        self.call_count += 1
        self.total_latency_s += resp.latency_s
        self.tier_counts[tier] = self.tier_counts.get(tier, 0) + 1
        return resp

    def _call_agy_bridge(self, tier: str, prompt: str, timeout: int) -> LLMResponse:
        if tier == "fast":
            script = self.neon_script
            ps_tier = "Low"
            label = "Gemini-4-Neon-Low"
        elif tier == "frontier":
            script = self.neon_script
            ps_tier = "Medium"
            label = "Gemini-4-Neon-Medium"
        elif tier == "redteam":
            script = self.opus_script
            ps_tier = "Medium"
            label = "Claude-Opus-5.5-Medium"
        else:
            raise ValueError(f"Unknown tier: {tier}")

        with tempfile.TemporaryDirectory(prefix="swarm_llm_") as td:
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

            if ofile.exists():
                content = ofile.read_text(encoding="utf-8", errors="replace").strip()
                if content:
                    return LLMResponse(text=content, model_label=label, latency_s=0.0, ok=True)

            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode == 0 and out:
                return LLMResponse(text=out, model_label=label, latency_s=0.0, ok=True)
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
                return LLMResponse(text=txt, model_label=model, latency_s=0.0, ok=True)
        except Exception as exc:
            return LLMResponse(text="", model_label=model, latency_s=0.0, ok=False, error=str(exc))

    def _call_gemini_http(self, tier: str, prompt: str, timeout: int) -> LLMResponse:
        api_key = os.environ["GEMINI_API_KEY"]
        model = os.environ.get(
            "SWARM_FAST_MODEL" if tier == "fast" else "SWARM_FRONTIER_MODEL",
            "gemini-2.5-flash" if tier == "fast" else "gemini-2.5-pro",
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                return LLMResponse(text=txt, model_label=model, latency_s=0.0, ok=True)
        except Exception as exc:
            return LLMResponse(text="", model_label=model, latency_s=0.0, ok=False, error=str(exc))


_C_BLOCK_RE = re.compile(r"```(?:c|cpp|c\+\+)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SUMMARY_RE = re.compile(r"DESIGN_SUMMARY\s*:\s*(.+)", re.IGNORECASE)


def extract_c_and_summary(raw_text: str, symbol_name: str = "") -> tuple[str | None, str]:
    """Extract the largest ```c ... ``` code block (preferring one containing `symbol_name`)."""
    summary_m = _SUMMARY_RE.search(raw_text)
    summary = summary_m.group(1).strip() if summary_m else "No summary provided"
    blocks = _C_BLOCK_RE.findall(raw_text)
    if not blocks:
        return None, summary
    if symbol_name:
        matching = [b.strip() for b in blocks if symbol_name in b]
        if matching:
            return max(matching, key=len), summary
    return max((b.strip() for b in blocks), key=len), summary


def extract_json_payload(raw_text: str) -> list | dict | None:
    """Extract JSON block from Red-Team output."""
    blocks = _JSON_BLOCK_RE.findall(raw_text)
    candidates = [b.strip() for b in blocks] + [raw_text.strip()]
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            # Try finding outermost [...] or {...}
            for open_ch, close_ch in (("[", "]"), ("{", "}")):
                i = cand.find(open_ch)
                j = cand.rfind(close_ch)
                if i != -1 and j > i:
                    try:
                        return json.loads(cand[i : j + 1])
                    except Exception:
                        pass
    return None
