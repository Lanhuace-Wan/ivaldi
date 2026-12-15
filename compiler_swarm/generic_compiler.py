"""Generic Declarative Compiler Adapter: Compiles ANY JSON Kernel Spec via the Blackboard Swarm.

No custom Python BenchmarkSpec subclass required! Given a declarative JSON spec + any Python
oracle function, this adapter automatically provides:
- Exact C ABI binding & 64-byte pre/post memory canary buffer verification
- Automatic SIMD tail-length & numeric pathology fuzzing + guard violation tests
- Exact OR floating-point (all_finite + max_abs_err + RMSE + Pearson corr) equivalence gates
- Capability-aware dynamic 3-island specialist synthesis & dtype-aware Red-Team checklists
- Static library (.a) + C header (.h) + Rust extern "C" FFI (_ffi.rs) artifact export
"""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

from .auto_fuzzer import (
    CanaryBufferPool,
    build_auto_guard_cases,
    build_auto_seed_cases,
    build_out_of_domain_safety_cases,
    materialize_workload,
)
from .benchmarks.base import BenchmarkSpec, IslandSpec
from .blackboard import Counterexample
from .domain_constraints import EXPR_EVAL_ERRORS, safe_eval_expr, validate_inputs_against_domain
from .float_metrics import (
    compare_kernel_outputs,
    decode_typed_array,
    encode_typed_array,
    is_expected_satisfiable,
)
from .ir_contract import DTYPE_INFO, GenericKernelSpec, eval_len_expr


class GenericBenchmarkAdapter(BenchmarkSpec):
    """Universal BenchmarkSpec implementation driven purely by a `GenericKernelSpec` JSON file."""

    def __init__(self, spec_path: Path, kspec: GenericKernelSpec):
        self.spec_path = spec_path.resolve()
        self.kspec = kspec

        self.id = kspec.id
        self.quadrant = kspec.quadrant
        self.title = kspec.title
        self.symbol_name = kspec.symbol_name
        self.primary_label = kspec.primary_label
        self.scale_label = kspec.scale_label
        self.scale_ratio_name = kspec.scale_ratio_name
        self.throughput_unit = kspec.throughput_unit

        self._oracle_fn, self._oracle_src = self._load_oracle()

    @classmethod
    def from_json_file(cls, path: Path) -> GenericBenchmarkAdapter:
        kspec = GenericKernelSpec.from_json_file(path)
        return cls(path, kspec)

    @property
    def extra_release_flags(self) -> list[str]:
        return self.kspec.compile_profile.to_clang_flags()

    @property
    def worker_spec_key(self) -> str:
        return f"spec:{self.spec_path}"

    def _load_oracle(self) -> tuple[Callable[..., Any], str]:
        oracle_path = Path(self.kspec.oracle_file)
        if not oracle_path.is_absolute():
            cand1 = self.kspec.spec_dir / oracle_path
            oracle_path = cand1 if cand1.exists() else oracle_path.resolve()
        mod_name = f"swarm_oracle_{self.kspec.id}"
        spec = importlib.util.spec_from_file_location(mod_name, str(oracle_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load oracle module from {oracle_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, self.kspec.oracle_func)
        src = inspect.getsource(fn)
        return fn, src

    @property
    def python_ref_source(self) -> str:
        return self._oracle_src

    @property
    def contract_spec(self) -> str:
        return self.kspec.render_contract_text(compact=False)

    @property
    def compact_contract_spec(self) -> str:
        return self.kspec.render_contract_text(compact=True)

    @property
    def island_specs(self) -> list[IslandSpec]:
        """Dynamically synthesize 3 orthogonal specialist islands based on kernel dtypes & tags."""
        tags = {t.lower() for t in self.kspec.domain_tags}
        is_fp = self.kspec.has_float_params()
        is_dsp = bool(tags & {"dsp", "audio", "fir", "iir", "fft", "mel", "stft", "filter"})

        if is_fp or is_dsp:
            return [
                IslandSpec(
                    prefix="algo",
                    island_name="island_algo_fusion",
                    role="algorithmic_fusion_architect",
                    tier="frontier",
                    guidance="""
Mission: eliminate redundant passes, temporary heap allocations, backward-indexed loops, and scalar transcendentals in **100% ISA-portable C11**!
- Transform data layout / coefficient ordering (e.g., reverse FIR taps once so inner dot products are forward contiguous, fuse multi-pass pipelines into single L1-resident streaming loops, hoist invariants).
- Write clean, auto-vectorizable portable C11 (avoid raw unguarded `_mm512_*` intrinsics without `#ifdef` fallbacks) so this candidate compiles cleanly across `generic` (x86-64/ARM64), `x86-64-v3` (AVX2+FMA), AND `x86-64-v4` (AVX-512)!
- Replace branch-heavy boundary checks inside the hot inner loop by splitting clean `prefix_boundary` / `fast_interior` / `suffix_boundary` regions!
- Respect the exact floating-point accuracy policy (`all_finite`, `max_abs_err`, `rmse`, `pearson_corr`) and NEVER touch memory outside `[0, len - 1]`!
""",
                ),
                IslandSpec(
                    prefix="simd",
                    island_name="island_avx512_fma",
                    role="avx512_fma_architect",
                    tier="frontier",
                    guidance="""
Mission: saturate **AVX-512 (`x86-64-v4`)** and **AVX2+FMA (`x86-64-v3`)** SIMD pipelines with clean `#if defined(...)` multi-ISA portability!
- Provide `#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__) && defined(__AVX512VL__)` (16x `float` / 8x `double` `__m512`, 2x-4x unrolled independent FMA accumulators), `#elif defined(__AVX2__) && defined(__FMA__)` (8x `float` / 4x `double` `__m256` FMA), and `#else` clean portable scalar C fallback!
- Use explicit masked tail handling or clean scalar tails so ZERO out-of-bounds memory reads/writes happen (64-byte pre/post canaries are enforced!).
- For transcendental functions (`sin/cos/exp/log/sqrt`), consider vectorized minimax/Estrin polynomial approximations within the contract error budget (or exact SIMD `sqrt`!).
""",
                ),
                IslandSpec(
                    prefix="micro",
                    island_name="island_cache_microarch",
                    role="cache_microarch_architect",
                    tier="frontier",
                    guidance="""
Mission: co-design **L1D cache blocking / register tiling + multi-accumulator FMA + branch-free execution**!
- Keep hot coefficient tables/state aligned to 64-byte cache lines (`__attribute__((aligned(64)))`) and compute 4 or 8 adjacent outputs simultaneously sharing loaded input vectors (register blocking cuts L1D load bandwidth by 4x!).
- Guard any x86 intrinsics with `#if defined(__AVX512F__) ... #elif defined(__AVX2__) ... #else` so fallback ISA tiers remain buildable.
- Watch carefully for denormals/subnormals, `n == 0` / tiny `n`, and exact `all_finite` safety!
""",
                ),
            ]

        # Generic integer / bitwise / streaming / algorithmic 3-island synthesis
        return [
            IslandSpec(
                prefix="algo",
                island_name="island_algo",
                role="algorithmic_lifting_specialist",
                tier="frontier",
                guidance="""
Mission: lift the Python reference to a strictly superior algorithmic complexity or compact data-structure representation (bit-parallelism, prefix/monotone bounds, algebraic factoring, zero-allocation single-pass fusion) in 100% ISA-portable C11.
""",
            ),
            IslandSpec(
                prefix="simd",
                island_name="island_simd",
                role="avx512_simd_architect",
                tier="frontier",
                guidance="""
Mission: exploit x86-64-v4 (AVX-512F/BW/VL/DQ) & x86-64-v3 (AVX2/BMI2/POPCNT) hardware instructions (`#if defined(__AVX512F__) ... #elif defined(__AVX2__) ... #else` portable fallback) to process 8/16/32/64 elements per iteration with zero out-of-bounds canary violations.
""",
            ),
            IslandSpec(
                prefix="micro",
                island_name="island_microarch",
                role="microarch_codesign_architect",
                tier="frontier",
                guidance="""
Mission: combine algorithmic prefiltering / lookup tables / cache tiling with unrolled multi-accumulator SIMD or BMI2 port saturation (with `#ifdef` portable fallback) to crush both primary and scaling workloads.
""",
            ),
        ]

    @property
    def red_team_hints(self) -> str:
        scalar_in = [p.name for p in self.kspec.params if p.kind == "scalar" and p.direction == "in"]
        buf_in = [f"{p.name} ({p.dtype}[{p.len_expr}])" for p in self.kspec.params if p.kind == "buffer" and p.direction in ("in", "inout")]
        fp_traps = (
            "- NaN/Inf generation from division by zero, `sqrt(<0)`, or overflow\n"
            "- Subnormal/denormal numbers (`1e-38` f32 / `1e-308` f64) and catastrophic cancellation within valid domain bounds\n"
            "- Boundary/pad off-by-one at indices `0`, `1`, `n-2`, `n-1` and SIMD canary buffer overflow\n"
            "- All-zero silence, unit impulse, full-scale alternating steps within domain bounds\n"
            if self.kspec.has_float_params()
            else "- Signed integer overflow, shift-by-width UB, signed vs unsigned comparison traps, high bytes `0x80..0xFF`\n"
        )
        pre_lines = self.kspec.precondition_summary_lines()
        dom_block = ""
        if pre_lines:
            dom_block = (
                "\nIMPORTANT — Respect Input Value-Domain Preconditions (attack cases violating these preconditions "
                "are automatically rejected by the validator; craft tricky cases INSIDE these bounds!):\n"
                + "\n".join(f"- {pl}" for pl in pre_lines)
                + "\n"
            )
        return f"""
Hunt for subtle bugs in THIS EXACT C implementation:
{fp_traps}- Tail lengths not divisible by 8/16/32/64 (`0, 1, 2, 7, 15, 17, 31, 33, 65`)
- Degenerate parameter combinations at domain boundaries
{dom_block}
Output ONLY a JSON array inside ```json ... ``` fences where each item has:
- `"description"`: short trap description targeting a specific line/logic in the C code
- Input scalar fields: {scalar_in}
- Input buffer fields as JSON arrays of numbers (keep buffer lengths <= 256): {buf_in}
""".strip()

    def run_python_oracle(self, inputs: dict[str, Any]) -> dict[str, Any]:
        dom_res = validate_inputs_against_domain(
            self.kspec,
            inputs,
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        if not dom_res.ok and dom_res.violation_kind == "deopt":
            return {"__deopt__": True}

        py_kwargs: dict[str, Any] = {}
        for p in self.kspec.params:
            if p.direction == "out":
                continue
            if p.kind == "scalar":
                v = inputs[p.name]
                if p.dtype == "f32":
                    py_kwargs[p.name] = ctypes.c_float(float(v)).value
                elif p.dtype == "f64":
                    py_kwargs[p.name] = float(v)
                else:
                    py_kwargs[p.name] = int(v)
            else:
                binfo = inputs[p.name]
                py_kwargs[p.name] = decode_typed_array(binfo["b64"], p.dtype, int(binfo["len"]))

        raw_out = self._oracle_fn(**py_kwargs)
        if raw_out is None or (isinstance(raw_out, dict) and raw_out.get("__deopt__")):
            return {"__deopt__": True}
        if not isinstance(raw_out, dict):
            raise TypeError(
                f"Generic Python oracle `{self.kspec.oracle_func}` must return a dict mapping "
                f"out/inout param names to values/lists (or None / {{'__deopt__': True}}), got {type(raw_out)}"
            )

        encoded: dict[str, Any] = {}
        for p in self.kspec.params:
            if p.direction not in ("out", "inout"):
                continue
            val = raw_out[p.name]
            if p.kind == "scalar":
                if p.dtype == "f32":
                    encoded[p.name] = ctypes.c_float(float(val)).value
                else:
                    encoded[p.name] = float(val) if DTYPE_INFO[p.dtype]["is_float"] else int(val)
            else:
                arr = list(val)
                encoded[p.name] = {"len": len(arr), "b64": encode_typed_array(arr, p.dtype)}
        if not is_expected_satisfiable(self.kspec.params, self.kspec.verification, encoded):
            raise ValueError("Oracle output contains non-finite NaN/Inf under all_finite=True contract")
        return encoded

    def build_seed_counterexamples(self) -> list[Counterexample]:
        out: list[Counterexample] = []
        for cid, desc, inp in build_auto_seed_cases(self.kspec):
            exp = self.run_python_oracle(inp)
            out.append(Counterexample(id=cid, source="seed", description=desc, inputs=inp, expected=exp))
        return out

    def guard_violation_cases(self) -> list[tuple[str, dict[str, Any]]]:
        return build_auto_guard_cases(self.kspec)

    def out_of_domain_safety_cases(self) -> list[tuple[str, dict[str, Any]]]:
        return build_out_of_domain_safety_cases(self.kspec)

    def parse_red_team_case(self, item: dict[str, Any]) -> dict[str, Any] | None:
        scalars: dict[str, Any] = {}
        inputs: dict[str, Any] = {}
        for p in self.kspec.params:
            if p.kind == "scalar" and p.direction == "in":
                if p.name not in item:
                    return None
                raw_sv = item[p.name]
                if isinstance(raw_sv, bool) or not isinstance(raw_sv, (int, float)):
                    return None
                is_fp = DTYPE_INFO[p.dtype]["is_float"]
                if is_fp:
                    raw_f = float(raw_sv)
                    val: float | int = raw_f
                    if p.dtype == "f32":
                        val_f32 = float(ctypes.c_float(raw_f).value)
                        if math.isfinite(raw_f) and not math.isfinite(val_f32):
                            if not (p.effective_domain_check == "deopt" and p.require_finite):
                                return None
                        val = val_f32
                else:
                    if isinstance(raw_sv, float) and (not (raw_sv == raw_sv and abs(raw_sv) != float("inf")) or not raw_sv.is_integer()):
                        return None
                    val = int(raw_sv)
                    bits = DTYPE_INFO[p.dtype]["size"] * 8
                    lo_i, hi_i = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if DTYPE_INFO[p.dtype]["is_signed"] else (0, (1 << bits) - 1)
                    if not (lo_i <= val <= hi_i):
                        return None
                if p.min_val is not None and val < p.min_val:
                    return None
                if p.max_val is not None and val > p.max_val:
                    return None
                scalars[p.name] = val
                inputs[p.name] = val

        for p in self.kspec.params:
            if p.kind == "buffer" and p.direction in ("in", "inout"):
                try:
                    expected_len = eval_len_expr(p.len_expr or "0", scalars)
                except EXPR_EVAL_ERRORS:
                    return None
                if expected_len < 0 or expected_len > 32768:
                    return None
                raw_arr = item.get(p.name)
                if not isinstance(raw_arr, list) or len(raw_arr) != expected_len:
                    return None
                is_fp = DTYPE_INFO[p.dtype]["is_float"]
                vals: list[float | int] = []
                bits = DTYPE_INFO[p.dtype]["size"] * 8
                lo_i, hi_i = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if DTYPE_INFO[p.dtype]["is_signed"] else (0, (1 << bits) - 1)
                for v in raw_arr:
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        return None
                    if is_fp:
                        raw_fv = float(v)
                        fv = raw_fv
                        if p.dtype == "f32":
                            fv = float(ctypes.c_float(raw_fv).value)
                            if math.isfinite(raw_fv) and not math.isfinite(fv):
                                if not (p.effective_domain_check == "deopt" and p.require_finite):
                                    return None
                        vals.append(fv)
                    else:
                        if isinstance(v, float) and (not (v == v and abs(v) != float("inf")) or not v.is_integer()):
                            return None
                        iv = int(v)
                        if not (lo_i <= iv <= hi_i):
                            return None
                        vals.append(iv)
                try:
                    inputs[p.name] = {"len": expected_len, "b64": encode_typed_array(vals, p.dtype)}
                except (OverflowError, ValueError, OSError):
                    return None

        dom_res = validate_inputs_against_domain(
            self.kspec,
            inputs,
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        if not dom_res.ok and dom_res.violation_kind == "precondition":
            return None
        return inputs

    def prepare_benchmark_payloads(self, out_path: Path) -> tuple[dict[str, Any], float, float]:
        prim_in = materialize_workload(self.kspec, self.kspec.primary_workload, seed=701)
        scale_in = materialize_workload(self.kspec, self.kspec.scale_workload, seed=702)

        t0 = time.perf_counter()
        prim_exp = self.run_python_oracle(prim_in)
        py_prim_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        scale_exp = self.run_python_oracle(scale_in)
        py_scale_ms = (time.perf_counter() - t0) * 1000.0

        prim_scalars = {p.name: prim_in[p.name] for p in self.kspec.params if p.kind == "scalar" and p.direction == "in"}
        scale_scalars = {p.name: scale_in[p.name] for p in self.kspec.params if p.kind == "scalar" and p.direction == "in"}

        payload = {
            "primary": {
                "inputs": prim_in,
                "expected": prim_exp,
                "work_units": float(safe_eval_expr(self.kspec.throughput_work_expr, prim_scalars)),
            },
            "scale": {
                "inputs": scale_in,
                "expected": scale_exp,
                "work_units": float(safe_eval_expr(self.kspec.throughput_work_expr, scale_scalars)),
            },
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload, py_prim_ms, py_scale_ms

    def bind_dll(self, dll: ctypes.CDLL) -> Any:
        fn = getattr(dll, self.symbol_name)
        fn.argtypes = [p.ctypes_argtype() for p in self.kspec.params]
        fn.restype = ctypes.c_int32
        return fn

    def call_dll(self, fn: Any, inputs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pool = CanaryBufferPool(self.kspec, inputs, misalign=True)
        return pool.invoke(fn, check_canaries=True)

    def prepare_bench_buffers(self, inputs: dict[str, Any]) -> Any:
        return CanaryBufferPool(self.kspec, inputs, misalign=False)

    def invoke_bench_prepared(self, fn: Any, prepared: Any) -> tuple[int, dict[str, Any]]:
        return prepared.invoke(fn, check_canaries=True)

    def invoke_bench_hot(self, fn: Any, prepared: Any) -> int:
        """Zero-overhead hot-loop invocation (skips base64 & canary copy inside inner timing loop)."""
        if prepared.has_inout:
            prepared.reset_inout()
        rc = int(fn(*prepared.call_args))
        if rc != 0:
            prepared.hot_bad_rc = rc
            prepared.hot_bad_rc_count += 1
        sink = rc
        if prepared.out_scalars:
            sink ^= int(prepared.out_scalars[0][1].value) & 0xFFFF
        elif prepared.hot_sink_byte is not None:
            sink ^= int(prepared.hot_sink_byte.value)
        return sink

    def compare_outputs(self, expected: dict[str, Any], got: dict[str, Any]) -> tuple[bool, str]:
        return compare_kernel_outputs(self.kspec.params, self.kspec.verification, expected, got)

    def throughput_from_payload(self, payload_spec: dict[str, Any], median_ms: float) -> float:
        work = float(payload_spec["work_units"])
        return work / (median_ms / 1000.0) if median_ms > 0 else 0.0
