"""Registry of all 4-Quadrant Benchmarks."""

from __future__ import annotations

from .approx_match import ApproxMatchBenchmark
from .base import BenchmarkSpec
from .morton_box import MortonBoxBenchmark
from .rule_pipeline import RulePipelineBenchmark
from .stencil_fusion import StencilFusionBenchmark

BENCHMARKS: dict[str, BenchmarkSpec] = {
    b.id: b
    for b in (
        ApproxMatchBenchmark(),
        StencilFusionBenchmark(),
        RulePipelineBenchmark(),
        MortonBoxBenchmark(),
    )
}


def get_benchmark(bench_id: str) -> BenchmarkSpec:
    if bench_id not in BENCHMARKS:
        avail = ", ".join(BENCHMARKS.keys())
        raise KeyError(f"Unknown benchmark '{bench_id}'. Available: {avail}")
    return BENCHMARKS[bench_id]
