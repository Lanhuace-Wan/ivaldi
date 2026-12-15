"""Abstract Benchmark Plugin Interface for the 4-Quadrant LLM Blackboard Swarm Compiler."""

from __future__ import annotations

import ctypes
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..blackboard import Counterexample, Telemetry


@dataclass(frozen=True)
class IslandSpec:
    prefix: str
    island_name: str
    role: str
    tier: str  # "fast" | "frontier" | "redteam"
    guidance: str


class BenchmarkSpec(ABC):
    """Self-contained specification for a single benchmark kernel in any quadrant."""

    id: str
    quadrant: str
    title: str
    symbol_name: str
    primary_label: str       # e.g. "N=200k, M=32, k=3"
    scale_label: str         # e.g. "N=200k, M=64, k=4"
    scale_ratio_name: str    # e.g. "M64/M32"
    throughput_unit: str     # e.g. "MB/s", "MPix/s", "MEv/s", "MKeys/s"

    @property
    @abstractmethod
    def python_ref_source(self) -> str:
        """Exact Python reference implementation shown to LLM agents."""

    @property
    @abstractmethod
    def contract_spec(self) -> str:
        """C ABI signature, explicit contract, -1 Deopt Guard, and UB rules."""

    @property
    @abstractmethod
    def island_specs(self) -> list[IslandSpec]:
        """3 orthogonal Gen-1 specialist islands tailored to this quadrant."""

    @property
    @abstractmethod
    def red_team_hints(self) -> str:
        """Quadrant-specific white-box attack checklist for Claude Opus Red-Team."""

    @abstractmethod
    def run_python_oracle(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Execute pure Python ground-truth reference on a single input dict."""

    @abstractmethod
    def build_seed_counterexamples(self) -> list[Counterexample]:
        """Construct deterministic seed fuzz/edge-case test bank verified by oracle."""

    @abstractmethod
    def guard_violation_cases(self) -> list[tuple[str, dict[str, Any]]]:
        """Out-of-contract inputs that MUST return rc=-1 (DEOPT_FALLBACK) without crashing."""

    @abstractmethod
    def parse_red_team_case(self, item: dict[str, Any]) -> dict[str, Any] | None:
        """Validate & convert a JSON adversarial case from Red-Team into `inputs` dict."""

    @abstractmethod
    def prepare_benchmark_payloads(self, out_path: Path) -> tuple[dict[str, Any], float, float]:
        """Generate deterministic primary + scale benchmark payloads & measure CPython baseline (ms)."""

    @abstractmethod
    def bind_dll(self, dll: ctypes.CDLL) -> Any:
        """Configure argtypes/restype on the exported C symbol and return callable handle."""

    @abstractmethod
    def call_dll(self, fn: Any, inputs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Marshal `inputs` into C buffers with guard padding and invoke `fn` -> (rc, output_dict)."""

    @abstractmethod
    def prepare_bench_buffers(self, inputs: dict[str, Any]) -> Any:
        """Pre-allocate C buffers once outside the hot timing loop (pure kernel timing)."""

    @abstractmethod
    def invoke_bench_prepared(self, fn: Any, prepared: Any) -> tuple[int, dict[str, Any]]:
        """Invoke `fn` on pre-allocated buffers (zero Python FFI allocation overhead)."""

    @abstractmethod
    def throughput_from_payload(self, payload_spec: dict[str, Any], median_ms: float) -> float:
        """Compute throughput in `self.throughput_unit` for a payload."""

    @property
    def compact_contract_spec(self) -> str:
        """Compact contract omitting verbose optimization hints while preserving 100% of ABI & safety invariants."""
        return self.contract_spec

    def out_of_domain_safety_cases(self) -> list[tuple[str, dict[str, Any]]]:
        """Optional out-of-precondition inputs tested strictly for memory/UBSan/canary safety (no crash/OOB)."""
        return []

    @property
    def extra_release_flags(self) -> list[str]:
        """Optional extra Clang flags (e.g. -fno-fast-math or -mfma -fno-math-errno)."""
        return []

    @property
    def worker_spec_key(self) -> str:
        """Identifier passed to isolated worker subprocess to reconstruct this spec."""
        return self.id

    def invoke_bench_hot(self, fn: Any, prepared: Any) -> int:
        """Zero-overhead hot-loop invocation returning a lightweight anti-DCE int sink."""
        rc, got = self.invoke_bench_prepared(fn, prepared)
        if rc != 0:
            raise RuntimeError(f"Unexpected non-zero rc={rc} during hot benchmark loop")
        return rc ^ hash(tuple(sorted(got.items())))

    def compare_outputs(self, expected: dict[str, Any], got: dict[str, Any]) -> tuple[bool, str]:
        """Exact dict equality by default (override for tolerance-based float kernels)."""
        if expected == got:
            return True, ""
        return False, f"expected={expected} got={got}"

    def diagnose_algorithmic_bottleneck(self, tel: Telemetry) -> tuple[str, str, list[str], str] | None:
        """Optional quadrant-specific bottleneck detector returning (type, headline, evidence, role)."""
        return None
