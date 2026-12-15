"""Universal Declarative Kernel Contract, C ABI / Rust FFI Generator, and Portable Static Exporter.

Enables compiling ANY computational kernel (integer, bitwise, image/tensor, streaming, or
f32/f64 audio DSP/IIR/FIR/transcendental) from a declarative JSON spec without writing custom
Python BenchmarkSpec boilerplate.
"""

from __future__ import annotations

import ctypes
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .domain_constraints import (
    EXPR_EVAL_ERRORS,
    VALID_ENFORCEMENT_MODES,
    VALID_MONOTONIC_MODES,
    DomainConstraintSpec,
    _parse_and_validate_expr_ast,
    safe_eval_expr,
)

DTYPE_INFO: dict[str, dict[str, Any]] = {
    "i8":  {"c": "int8_t",   "rust": "i8",  "struct": "b", "ctype": ctypes.c_int8,   "size": 1, "is_float": False, "is_signed": True},
    "u8":  {"c": "uint8_t",  "rust": "u8",  "struct": "B", "ctype": ctypes.c_uint8,  "size": 1, "is_float": False, "is_signed": False},
    "i16": {"c": "int16_t",  "rust": "i16", "struct": "h", "ctype": ctypes.c_int16,  "size": 2, "is_float": False, "is_signed": True},
    "u16": {"c": "uint16_t", "rust": "u16", "struct": "H", "ctype": ctypes.c_uint16, "size": 2, "is_float": False, "is_signed": False},
    "i32": {"c": "int32_t",  "rust": "i32", "struct": "i", "ctype": ctypes.c_int32,  "size": 4, "is_float": False, "is_signed": True},
    "u32": {"c": "uint32_t", "rust": "u32", "struct": "I", "ctype": ctypes.c_uint32, "size": 4, "is_float": False, "is_signed": False},
    "i64": {"c": "int64_t",  "rust": "i64", "struct": "q", "ctype": ctypes.c_int64,  "size": 8, "is_float": False, "is_signed": True},
    "u64": {"c": "uint64_t", "rust": "u64", "struct": "Q", "ctype": ctypes.c_uint64, "size": 8, "is_float": False, "is_signed": False},
    "f32": {"c": "float",    "rust": "f32", "struct": "f", "ctype": ctypes.c_float,  "size": 4, "is_float": True,  "is_signed": True},
    "f64": {"c": "double",   "rust": "f64", "struct": "d", "ctype": ctypes.c_double, "size": 8, "is_float": True,  "is_signed": True},
}

_OPT_HINT_RE = re.compile(r"\n*\s*OPTIMIZATION\s+HINTS?\s*:.*$", re.DOTALL | re.IGNORECASE)


@dataclass
class ParamSpec:
    name: str
    kind: str  # "scalar" | "buffer"
    dtype: str  # key in DTYPE_INFO
    direction: str = "in"  # "in" | "out" | "inout"
    len_expr: str | None = None  # for buffers: e.g. "n" or "n_out" or "width * height * 3"
    min_val: float | int | None = None
    max_val: float | int | None = None
    role: str = ""  # optional semantic hint: "length", "audio", "coeff", "mask", etc.
    # Buffer element & value-domain constraints (backward-compatible optional fields)
    elem_min: float | int | None = None
    elem_max: float | int | None = None
    require_finite: bool | None = None
    monotonic: str | None = None       # "inc" | "nondec" | "dec" | "noninc"
    min_step: float | int | None = None
    domain_check: str | None = None    # "precondition" | "deopt"

    def __post_init__(self) -> None:
        if self.kind not in ("scalar", "buffer"):
            raise ValueError(f"Param `{self.name}` invalid kind={self.kind!r}")
        if self.dtype not in DTYPE_INFO:
            raise ValueError(f"Param `{self.name}` unknown dtype={self.dtype!r}")
        if self.direction not in ("in", "out", "inout"):
            raise ValueError(f"Param `{self.name}` invalid direction={self.direction!r}")
        if self.monotonic is not None and self.monotonic not in VALID_MONOTONIC_MODES:
            raise ValueError(
                f"Param `{self.name}` invalid monotonic={self.monotonic!r}; expected {sorted(VALID_MONOTONIC_MODES)}"
            )
        if self.domain_check is not None and self.domain_check not in VALID_ENFORCEMENT_MODES:
            raise ValueError(
                f"Param `{self.name}` invalid domain_check={self.domain_check!r}; expected {sorted(VALID_ENFORCEMENT_MODES)}"
            )
        if self.min_val is not None and self.max_val is not None and self.min_val > self.max_val:
            raise ValueError(f"Param `{self.name}` min_val ({self.min_val}) > max_val ({self.max_val})")
        lo = self.effective_elem_min
        hi = self.effective_elem_max
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"Param `{self.name}` elem_min ({lo}) > elem_max ({hi})")
        if self.len_expr is not None and self.len_expr.strip():
            _parse_and_validate_expr_ast(self.len_expr)
        if self.min_step is not None:
            if isinstance(self.min_step, bool) or not isinstance(self.min_step, (int, float)):
                raise ValueError(f"Param `{self.name}` min_step ({self.min_step!r}) must be numeric")
            if self.kind != "buffer" or self.monotonic is None:
                raise ValueError(f"Param `{self.name}` specifies min_step={self.min_step} without buffer `monotonic` mode")
            if self.min_step < 0:
                raise ValueError(f"Param `{self.name}` min_step ({self.min_step}) must be >= 0")
            if self.monotonic in ("inc", "dec") and self.min_step == 0:
                raise ValueError(f"Param `{self.name}` strict monotonic={self.monotonic!r} requires min_step > 0")

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> ParamSpec:
        known = {
            "name",
            "kind",
            "dtype",
            "direction",
            "len_expr",
            "min_val",
            "max_val",
            "role",
            "elem_min",
            "elem_max",
            "require_finite",
            "monotonic",
            "min_step",
            "domain_check",
        }
        filtered = {k: v for k, v in raw.items() if k in known}
        # Support optional nested `"domain": {"min": ..., "max": ..., "require_finite": ..., "check": ...}` syntax too!
        dom = raw.get("domain")
        if isinstance(dom, dict):
            if "min" in dom and "elem_min" not in filtered and filtered.get("kind") == "buffer":
                filtered["elem_min"] = dom["min"]
            elif "min" in dom and "min_val" not in filtered and filtered.get("kind") == "scalar":
                filtered["min_val"] = dom["min"]
            if "max" in dom and "elem_max" not in filtered and filtered.get("kind") == "buffer":
                filtered["elem_max"] = dom["max"]
            elif "max" in dom and "max_val" not in filtered and filtered.get("kind") == "scalar":
                filtered["max_val"] = dom["max"]
            for alias_src, alias_dst in (
                ("elem_min", "elem_min"),
                ("elem_max", "elem_max"),
                ("require_finite", "require_finite"),
                ("monotonic", "monotonic"),
                ("min_step", "min_step"),
                ("check", "domain_check"),
                ("enforcement", "domain_check"),
            ):
                if alias_src in dom and alias_dst not in filtered:
                    filtered[alias_dst] = dom[alias_src]
        return cls(**filtered)

    @property
    def effective_elem_min(self) -> float | int | None:
        if self.kind != "buffer":
            return None
        return self.elem_min if self.elem_min is not None else self.min_val

    @property
    def effective_elem_max(self) -> float | int | None:
        if self.kind != "buffer":
            return None
        return self.elem_max if self.elem_max is not None else self.max_val

    @property
    def effective_domain_check(self) -> str:
        if self.domain_check is not None:
            return self.domain_check
        return "deopt" if (self.kind == "scalar" and self.direction == "in") else "precondition"

    def has_buffer_domain_constraints(self) -> bool:
        return self.kind == "buffer" and any(
            x is not None
            for x in (
                self.effective_elem_min,
                self.effective_elem_max,
                self.require_finite,
                self.monotonic,
                self.min_step,
            )
        )

    def format_buffer_domain_summary(self) -> str:
        parts: list[str] = []
        lo = self.effective_elem_min
        hi = self.effective_elem_max
        if lo is not None and hi is not None:
            parts.append(f"elements in `[{lo}, {hi}]`")
        elif lo is not None:
            parts.append(f"elements `>= {lo}`")
        elif hi is not None:
            parts.append(f"elements `<= {hi}`")
        if self.require_finite:
            parts.append("all elements `isfinite`")
        if self.monotonic:
            step_str = f" with `min_step >= {self.min_step}`" if self.min_step is not None else ""
            parts.append(f"monotonic `{self.monotonic}`{step_str}")
        return ", ".join(parts)

    def c_param_decl(self) -> str:
        ct = DTYPE_INFO[self.dtype]["c"]
        if self.kind == "scalar":
            if self.direction == "in":
                return f"{ct} {self.name}"
            return f"{ct}* {self.name}"
        if self.direction == "in":
            return f"const {ct}* {self.name}"
        return f"{ct}* {self.name}"

    def rust_param_decl(self) -> str:
        rt = DTYPE_INFO[self.dtype]["rust"]
        if self.kind == "scalar":
            if self.direction == "in":
                return f"{self.name}: {rt}"
            return f"{self.name}: *mut {rt}"
        if self.direction == "in":
            return f"{self.name}: *const {rt}"
        return f"{self.name}: *mut {rt}"

    def ctypes_argtype(self) -> Any:
        ct = DTYPE_INFO[self.dtype]["ctype"]
        if self.kind == "scalar" and self.direction == "in":
            return ct
        return ctypes.POINTER(ct)


@dataclass
class VerificationPolicy:
    mode: str = "exact"  # "exact" | "float_tol"
    all_finite: bool = True
    max_abs_err: float = 1e-5
    max_rel_err: float = 0.0
    max_rmse: float = 1e-5
    min_pearson_corr: float = 0.99999


@dataclass
class CompileProfile:
    math_mode: str = "ieee_strict"  # "ieee_strict" | "fma_fast"
    extra_flags: list[str] = field(default_factory=list)
    target_isa: str = "auto"        # "auto" | "generic" | "x86-64-v3" | "x86-64-v4" | "native"

    def to_clang_flags(self) -> list[str]:
        flags = list(self.extra_flags)
        if self.math_mode == "ieee_strict":
            if "-fno-fast-math" not in flags:
                flags.append("-fno-fast-math")
        elif self.math_mode == "fma_fast":
            from .portability import detect_host_arch_family

            if detect_host_arch_family() == "x86_64" and self.target_isa != "generic":
                if "-mfma" not in flags:
                    flags.append("-mfma")
            elif "-ffp-contract=fast" not in flags:
                flags.append("-ffp-contract=fast")
            if "-fno-math-errno" not in flags:
                flags.append("-fno-math-errno")
        return flags


@dataclass
class GenericKernelSpec:
    id: str
    title: str
    symbol_name: str
    quadrant: str
    domain_tags: list[str]
    params: list[ParamSpec]
    oracle_file: str
    oracle_func: str
    semantics_doc: str
    primary_workload: dict[str, Any]
    scale_workload: dict[str, Any]
    primary_label: str
    scale_label: str
    scale_ratio_name: str
    throughput_unit: str
    throughput_work_expr: str  # e.g. "n_out / 1e6"
    verification: VerificationPolicy = field(default_factory=VerificationPolicy)
    compile_profile: CompileProfile = field(default_factory=CompileProfile)
    domain_constraints: list[DomainConstraintSpec] = field(default_factory=list)
    seed_cases: list[dict[str, Any]] = field(default_factory=list)
    spec_dir: Path = field(default_factory=lambda: Path("."))

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, spec_dir: Path = Path(".")) -> GenericKernelSpec:
        params = [ParamSpec.from_raw(p) for p in raw["params"]]
        ver_raw = {
            k: v
            for k, v in raw.get("verification", {}).items()
            if k in {"mode", "all_finite", "max_abs_err", "max_rel_err", "max_rmse", "min_pearson_corr"}
        }
        prof_raw = {
            k: v
            for k, v in raw.get("compile_profile", {}).items()
            if k in {"math_mode", "extra_flags", "target_isa"}
        }
        ver = VerificationPolicy(**ver_raw)
        prof = CompileProfile(**prof_raw)
        dcs = [DomainConstraintSpec.from_raw(item) for item in raw.get("domain_constraints", [])]
        return cls(
            id=raw["id"],
            title=raw["title"],
            symbol_name=raw["symbol_name"],
            quadrant=raw.get("quadrant", "GENERIC_KERNEL"),
            domain_tags=list(raw.get("domain_tags", [])),
            params=params,
            oracle_file=raw.get("oracle_file", ""),
            oracle_func=raw.get("oracle_func", ""),
            semantics_doc=raw.get("semantics_doc", ""),
            primary_workload=raw["primary_workload"],
            scale_workload=raw["scale_workload"],
            primary_label=raw.get("primary_label", "primary"),
            scale_label=raw.get("scale_label", "scale"),
            scale_ratio_name=raw.get("scale_ratio_name", "scale/prim"),
            throughput_unit=raw.get("throughput_unit", "MItems/s"),
            throughput_work_expr=raw.get("throughput_work_expr", "n / 1e6"),
            verification=ver,
            compile_profile=prof,
            domain_constraints=dcs,
            seed_cases=list(raw.get("seed_cases", [])),
            spec_dir=spec_dir,
        )

    @classmethod
    def from_json_file(cls, path: Path) -> GenericKernelSpec:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, spec_dir=path.resolve().parent)

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "symbol_name": self.symbol_name,
            "quadrant": self.quadrant,
            "domain_tags": list(self.domain_tags),
            "params": [asdict(p) for p in self.params],
            "oracle_file": self.oracle_file,
            "oracle_func": self.oracle_func,
            "semantics_doc": self.semantics_doc,
            "primary_workload": self.primary_workload,
            "scale_workload": self.scale_workload,
            "primary_label": self.primary_label,
            "scale_label": self.scale_label,
            "scale_ratio_name": self.scale_ratio_name,
            "throughput_unit": self.throughput_unit,
            "throughput_work_expr": self.throughput_work_expr,
            "verification": asdict(self.verification),
            "compile_profile": asdict(self.compile_profile),
            "domain_constraints": [asdict(dc) for dc in self.domain_constraints],
            "seed_cases": list(self.seed_cases),
        }

    def has_float_params(self) -> bool:
        return any(DTYPE_INFO[p.dtype]["is_float"] for p in self.params)

    def precondition_summary_lines(self) -> list[str]:
        lines: list[str] = []
        for p in self.params:
            if p.kind == "scalar" and p.direction == "in" and p.effective_domain_check == "precondition":
                b: list[str] = []
                if p.min_val is not None:
                    b.append(f"{p.name} >= {p.min_val}")
                if p.max_val is not None:
                    b.append(f"{p.name} <= {p.max_val}")
                if p.require_finite:
                    b.append(f"isfinite({p.name})")
                if b:
                    lines.append(f"Scalar `{p.name}`: " + " && ".join(b))
            elif p.kind == "buffer" and p.direction in ("in", "inout") and p.has_buffer_domain_constraints():
                if p.effective_domain_check == "precondition":
                    lines.append(f"Buffer `{p.name}` ({p.dtype}[{p.len_expr}]): {p.format_buffer_domain_summary()}")
        for dc in self.domain_constraints:
            if dc.enforcement == "precondition":
                lines.append(f"Relation: `{dc.expr}`" + (f" ({dc.description})" if dc.description else ""))
        return lines

    def render_c_signature(self, export_macro: str = "IVALDI_EXPORT ") -> str:
        args = ",\n    ".join(p.c_param_decl() for p in self.params)
        return f"{export_macro}int32_t {self.symbol_name}(\n    {args}\n)"

    def render_c_header(self) -> str:
        guard = f"IVALDI_{self.symbol_name.upper()}_H"
        sig = self.render_c_signature(export_macro="")
        call_tier_args = ",\n    ".join(["int32_t tier_level", *(p.c_param_decl() for p in self.params)])
        pre_lines = self.precondition_summary_lines()
        pre_comment = ""
        if pre_lines:
            pre_comment = "/*\n * Guaranteed Input Accuracy Preconditions (memory safety holds for all inputs):\n"
            for pl in pre_lines:
                pre_comment += f" *   - {pl}\n"
            pre_comment += " */\n"
        return (
            f"#ifndef {guard}\n"
            f"#define {guard}\n\n"
            f"#include <stdint.h>\n\n"
            f"#ifdef __cplusplus\nextern \"C\" {{\n#endif\n\n"
            f"{pre_comment}"
            f"{sig};\n\n"
            f"/* Returns active runtime ISA tier selected on current CPU (1=generic, 3=x86-64-v3, 4=x86-64-v4). */\n"
            f"int32_t {self.symbol_name}_ivaldi_tier_level(void);\n\n"
            f"/* Explicitly invoke a compiled ISA tier (1, 3, or 4); returns -2 if unsupported on host CPU. */\n"
            f"int32_t {self.symbol_name}_ivaldi_call_tier(\n    {call_tier_args}\n);\n\n"
            f"#ifdef __cplusplus\n}}\n#endif\n\n"
            f"#endif /* {guard} */\n"
        )

    def render_rust_ffi(self) -> str:
        args = ",\n        ".join(p.rust_param_decl() for p in self.params)
        tier_args = ",\n        ".join(["tier_level: i32", *(p.rust_param_decl() for p in self.params)])
        pre_lines = self.precondition_summary_lines()
        pre_doc = ""
        if pre_lines:
            pre_doc = "    ///\n    /// Input accuracy domain preconditions (memory safety holds across all inputs):\n"
            for pl in pre_lines:
                pre_doc += f"    /// - {pl}\n"
        return (
            f"// Auto-generated Rust FFI binding for Ivaldi portable multi-ISA kernel `{self.symbol_name}`.\n"
            f"// Link statically via build.rs: `println!(\"cargo:rustc-link-lib=static={self.symbol_name}\");`\n\n"
            f"#[allow(dead_code)]\n"
            f"extern \"C\" {{\n"
            f"    /// Invoke verified Ivaldi kernel `{self.symbol_name}` via cross-device runtime ISA dispatch\n"
            f"    /// (returns 0 on success, -1 on DEOPT guard).\n"
            f"{pre_doc}"
            f"    pub fn {self.symbol_name}(\n"
            f"        {args},\n"
            f"    ) -> i32;\n\n"
            f"    /// Query active ISA tier on current CPU (`1` = generic, `3` = x86-64-v3 AVX2+FMA, `4` = x86-64-v4 AVX-512).\n"
            f"    pub fn {self.symbol_name}_ivaldi_tier_level() -> i32;\n\n"
            f"    /// Deterministically invoke a specific compiled ISA tier (`1`, `3`, or `4`); returns `-2` if unsupported.\n"
            f"    pub fn {self.symbol_name}_ivaldi_call_tier(\n"
            f"        {tier_args},\n"
            f"    ) -> i32;\n"
            f"}}\n"
        )

    def render_contract_text(self, *, compact: bool = False) -> str:
        """Render the formal ABI & safety contract.

        When `compact=True` (used in localized repair prompts to save tokens), omits optional
        `OPTIMIZATION HINT:` prose while preserving 100% of the immutable ABI & Safety Core
        (signature, `-1` DEOPT guards, domain bounds, memory canaries, tolerances, and reentrancy).
        """
        lines = [
            "Function Signature (MUST be exported with exact C ABI using portable `IVALDI_EXPORT`):",
            "```c",
            "#include <stdint.h>",
            "#ifndef IVALDI_EXPORT",
            "#if defined(_WIN32) || defined(__CYGWIN__)",
            "#  if defined(IVALDI_STATIC_OBJECT)",
            "#    define IVALDI_EXPORT",
            "#  else",
            "#    define IVALDI_EXPORT __declspec(dllexport)",
            "#  endif",
            "#elif defined(__GNUC__) || defined(__clang__)",
            '#  define IVALDI_EXPORT __attribute__((visibility("default")))',
            "#else",
            "#  define IVALDI_EXPORT",
            "#endif",
            "#endif",
            self.render_c_signature(export_macro="IVALDI_EXPORT ") + ";",
            "```",
            "",
            "Explicit Domain Contract & Runtime Deopt Guard:",
            "- Return `0` on success, or immediately return `-1` (DEOPT_FALLBACK) WITHOUT mutating any `out`/`inout` buffer or scalar if ANY runtime guard condition fails:",
        ]
        for p in self.params:
            if p.kind == "scalar" and p.direction == "in" and p.effective_domain_check == "deopt":
                bounds = []
                if p.require_finite and DTYPE_INFO[p.dtype]["is_float"]:
                    bounds.append(f"`isfinite({p.name})`")
                if p.min_val is not None:
                    bounds.append(f"`{p.name} >= {p.min_val}`")
                if p.max_val is not None:
                    bounds.append(f"`{p.name} <= {p.max_val}`")
                if bounds:
                    lines.append(f"  - Scalar `{p.name}` ({p.dtype}): " + " and ".join(bounds))
            elif p.kind == "scalar" and p.direction in ("out", "inout"):
                lines.append(f"  - Output pointer `{p.name} != NULL`")
            elif p.kind == "buffer":
                extra_guard = ""
                if p.direction in ("in", "inout") and p.has_buffer_domain_constraints() and p.effective_domain_check == "deopt":
                    extra_guard = f" AND runtime DEOPT `-1` guard required for: {p.format_buffer_domain_summary()};"
                lines.append(
                    f"  - Buffer `{p.name}` ({p.direction}, `{p.dtype}[{p.len_expr}]`): must be non-NULL when length > 0;{extra_guard} "
                    f"NEVER read or write even 1 byte before index `0` or past `{p.len_expr} - 1` (enforced by 64-byte pre/post memory canaries!)."
                )

        for dc in self.domain_constraints:
            if dc.enforcement == "deopt":
                desc_sfx = f" ({dc.description})" if dc.description else ""
                lines.append(f"  - Cross-parameter runtime DEOPT guard: `{dc.expr}`{desc_sfx}")

        pre_lines = self.precondition_summary_lines()
        if pre_lines:
            lines.append("\nGuaranteed Input Value-Domain Preconditions (Accuracy Domain):")
            lines.append(
                "- Callers guarantee valid in-domain inputs satisfy the bounds below (do NOT add slow O(N) entry pre-scans solely for these bounds, "
                "HOWEVER memory safety/index clamping MUST remain 100% UB-free and OOB-free even on out-of-domain values/NaNs!):"
            )
            for pl in pre_lines:
                lines.append(f"  - {pl}")

        if self.semantics_doc:
            sem = _OPT_HINT_RE.sub("", self.semantics_doc).strip() if compact else self.semantics_doc.strip()
            if sem:
                lines.append("\nExact Semantics:")
                lines.append(sem)

        lines.append("\nVerification, Portability & Safety Invariants:")
        if self.verification.mode == "float_tol":
            rel_clause = (
                f" + {self.verification.max_rel_err} * |expected|"
                if self.verification.max_rel_err > 0.0
                else ""
            )
            lines.append(
                f"- Floating-point equivalence gate: `all_finite == {str(self.verification.all_finite).lower()}`, "
                f"`|got - expected| <= {self.verification.max_abs_err}{rel_clause}`, "
                f"`rmse <= {self.verification.max_rmse}`, "
                f"`pearson_corr >= {self.verification.min_pearson_corr}`."
            )
        else:
            lines.append("- Bit-exact equality required on all outputs.")

        lines.append(
            "- Verified under BOTH `-O3` Release AND `-fsanitize=undefined -fno-sanitize-recover=all` (UBSan)."
        )
        lines.append(
            "- Single-threaded C inside each call (no pthreads/OpenMP), AND 100% thread-safe / reentrant across concurrent callers: "
            "NEVER use mutable file-scope `static` or global variables/scratch buffers (`static const` read-only lookup tables are fine; "
            "use 64-byte-aligned stack buffers <= 192 KB for common sizes with `malloc`/`free` fallback for larger inputs)."
        )
        lines.append(
            "- Never assume caller-provided pointers are 16/32/64-byte aligned (use unaligned SIMD loads/stores on caller buffers). "
            "Guard any float-to-index conversions / gather indices with explicit `[0, len - 1]` bounds clamping so NaN or out-of-range spikes can NEVER read out-of-bounds."
        )
        if not compact:
            lines.append(
                "- Cross-Device ISA Portability Guidance: Whenever using x86 SIMD intrinsics (`#include <immintrin.h>`), guard architecture-specific blocks with "
                "`#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__) && defined(__AVX512VL__)` / `#elif defined(__AVX2__) && defined(__FMA__)` / `#else` "
                "with a clean portable C11 `#else` fallback so the same verified source can compile across `x86-64-v4` (AVX-512), `x86-64-v3` (AVX2+FMA), and `generic` (x86-64/ARM64)!"
            )
        return "\n".join(lines)


def eval_len_expr(expr: str, scalar_env: dict[str, Any]) -> int:
    """Safely evaluate integer buffer length expressions like 'n', 'width * height * 3' via strict AST whitelist."""
    allowed_names: dict[str, int] = {}
    for k, v in scalar_env.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            allowed_names[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            allowed_names[k] = int(v)
    try:
        res = safe_eval_expr(expr, allowed_names)
    except (TypeError, RecursionError, MemoryError) as exc:
        raise ValueError(f"Invalid length expression `{expr}`: {exc}") from exc
    if isinstance(res, bool) or not isinstance(res, (int, float)):
        raise ValueError(f"Length expression `{expr}` evaluated to non-numeric {res!r}")
    if isinstance(res, float):
        if not math.isfinite(res):
            raise OverflowError(f"Length expression `{expr}` evaluated to non-finite {res!r}")
        if not res.is_integer():
            raise ValueError(f"Length expression `{expr}` evaluated to non-integer float {res!r}")
    return int(res)


def export_static_library(
    c_source_path: Path,
    out_dir: Path,
    spec: GenericKernelSpec,
    *,
    fallback_sources: list[tuple[str, Path]] | None = None,
    counterexamples: list[Any] | None = None,
    verify_tiers: bool | None = None,
    target_triple: str | None = None,
    ndk_root: Path | str | None = None,
) -> dict[str, Path]:
    """Compile verified C candidate(s) into a cross-device portable multi-ISA `.a` archive + `.h` + `_ffi.rs` + `ivaldi.lock.json`.

    Automatically probes `c_source_path` (and optional `fallback_sources`, e.g. Blackboard runner-ups / `ss_01.c`)
    across all standard ISA tiers (`generic`, `x86-64-v3`, `x86-64-v4`), enforces fail-closed `find_writable_globals`
    and `audit_object_isa_tier` disassembly checks on every tier, verifies every selected tier against `counterexamples`
    (automatically falling back to the next candidate if an older runner-up fails a later Red-Team counterexample),
    and packages a deterministic `llvm-ar rcsD` archive.
    """
    from .auto_fuzzer import build_auto_guard_cases
    from .float_metrics import compare_kernel_outputs
    from .portability import (
        build_portable_bundle,
        default_tiers_for_arch,
        detect_host_arch_family,
        try_compile_source_for_tier,
        verify_portable_bundle_tiers,
    )
    from .toolchain import resolve_toolchain

    tc = resolve_toolchain(target_triple=target_triple, ndk_root=ndk_root)
    if verify_tiers is None:
        should_verify = bool(counterexamples) and tc.is_host_compatible()
    else:
        should_verify = bool(verify_tiers)
        if should_verify and not tc.is_host_compatible():
            raise RuntimeError(
                f"Live host ctypes verification (`verify_tiers=True`) cannot execute cross-compiled target "
                f"`{tc.target_triple}`; pass `verify_tiers=False` or verify on-device via `AdbEvalRunner`."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        f"lib{spec.symbol_name}.a",
        f"{spec.symbol_name}.o",
        f"{spec.symbol_name}.h",
        f"{spec.symbol_name}_ffi.rs",
        "ivaldi.lock.json",
    ):
        (out_dir / stale_name).unlink(missing_ok=True)

    primary_text = c_source_path.read_text(encoding="utf-8")
    primary_id = c_source_path.stem

    candidate_pool: list[tuple[str, str]] = [(primary_id, primary_text)]
    if fallback_sources:
        for cid, cpath in fallback_sources:
            if cpath.is_file() and cpath.resolve() != c_source_path.resolve():
                candidate_pool.append((cid, cpath.read_text(encoding="utf-8")))

    arch = tc.arch_family if target_triple is not None else detect_host_arch_family()
    arch_tiers = default_tiers_for_arch(arch)
    blacklisted: set[tuple[str, str]] = set()
    blacklist_reasons: dict[tuple[str, str], str] = {}
    tier_failure_re = re.compile(r"^\[tier:([^\]]+)\]")

    while True:
        tier_sources: dict[str, tuple[str, str]] = {}
        tier_errors: dict[str, list[str]] = {}

        for t in arch_tiers:
            for cid, c_txt in candidate_pool:
                if (t.name, cid) in blacklisted:
                    tier_errors.setdefault(t.name, []).append(
                        f"{cid}: {blacklist_reasons.get((t.name, cid), 'blacklisted')}"
                    )
                    continue
                ok, err = try_compile_source_for_tier(
                    c_txt,
                    spec.symbol_name,
                    spec.compile_profile,
                    t,
                    target_triple=target_triple,
                    ndk_root=ndk_root,
                )
                if ok:
                    tier_sources[t.name] = (cid, c_txt)
                    break
                tier_errors.setdefault(t.name, []).append(f"{cid}: {err}")

        if "generic" not in tier_sources:
            detail = "; ".join(f"{k}=[{' | '.join(v)}]" for k, v in tier_errors.items())
            raise RuntimeError(
                f"Cannot build cross-device portable library for `{spec.symbol_name}` — no candidate compiled & verified cleanly "
                f"for baseline `generic` ISA tier without mutable globals or forbidden SIMD instructions ({detail})"
            )

        built = build_portable_bundle(
            spec=spec,
            tier_sources=tier_sources,
            out_dir=out_dir,
            counterexamples=counterexamples,
            build_test_dll=should_verify,
            target_triple=target_triple,
            ndk_root=ndk_root,
        )

        test_dll = built.get("test_dll")
        ubsan_dll = built.get("ubsan_dll")
        retry_tier = False
        try:
            if should_verify:
                if test_dll is None or not Path(test_dll).is_file():
                    raise RuntimeError("Portable tier verification requested, but `test_dll` was not built")
                if ubsan_dll is None or not Path(ubsan_dll).is_file():
                    raise RuntimeError("Portable tier verification requested, but `ubsan_dll` was not built")
                ce_dicts = [
                    (c if isinstance(c, dict) else asdict(c))
                    for c in (counterexamples or [])
                ]
                guards = build_auto_guard_cases(spec)
                cmp_fn = lambda exp, got: compare_kernel_outputs(spec.params, spec.verification, exp, got)
                try:
                    verify_portable_bundle_tiers(
                        spec=spec,
                        dll_path=Path(ubsan_dll),
                        cases=ce_dicts,
                        guard_cases=guards,
                        compare_fn=cmp_fn,
                        compiled_tiers=built["tiers"],
                    )
                    verify_portable_bundle_tiers(
                        spec=spec,
                        dll_path=Path(test_dll),
                        cases=ce_dicts,
                        guard_cases=guards,
                        compare_fn=cmp_fn,
                        compiled_tiers=built["tiers"],
                    )
                except RuntimeError as exc:
                    tm = tier_failure_re.match(str(exc))
                    failed_t = tm.group(1) if tm else ""
                    if failed_t in tier_sources and tier_sources[failed_t][0] != primary_id:
                        failed_cid = tier_sources[failed_t][0]
                        blacklisted.add((failed_t, failed_cid))
                        blacklist_reasons[(failed_t, failed_cid)] = f"failed Zone-1 tier verification: {exc}"
                        retry_tier = True
                    else:
                        raise
        finally:
            for tmp_key in ("test_dll", "ubsan_dll"):
                p = built.get(tmp_key)
                if p is not None:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError:
                        pass

        if not retry_tier:
            break

    return {
        "static_lib": built["static_lib"],
        "header": built["header"],
        "rust_ffi": built["rust_ffi"],
        "lockfile": built["lockfile"],
    }
