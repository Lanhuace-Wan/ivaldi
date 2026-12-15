"""Universal Declarative Kernel Contract, C ABI / Rust FFI Generator, and Static Library Exporter.

Enables compiling ANY computational kernel (integer, bitwise, image/tensor, streaming, or
f32/f64 audio DSP/IIR/FIR/transcendental) from a declarative JSON spec without writing custom
Python BenchmarkSpec boilerplate.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0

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

    def to_clang_flags(self) -> list[str]:
        flags = list(self.extra_flags)
        if self.math_mode == "ieee_strict":
            flags.append("-fno-fast-math")
        elif self.math_mode == "fma_fast":
            flags.extend(["-mfma", "-fno-math-errno"])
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
    seed_cases: list[dict[str, Any]] = field(default_factory=list)
    spec_dir: Path = field(default_factory=lambda: Path("."))

    @classmethod
    def from_json_file(cls, path: Path) -> GenericKernelSpec:
        raw = json.loads(path.read_text(encoding="utf-8"))
        params = [ParamSpec(**p) for p in raw["params"]]
        ver = VerificationPolicy(**raw.get("verification", {}))
        prof = CompileProfile(**raw.get("compile_profile", {}))
        return cls(
            id=raw["id"],
            title=raw["title"],
            symbol_name=raw["symbol_name"],
            quadrant=raw.get("quadrant", "GENERIC_KERNEL"),
            domain_tags=list(raw.get("domain_tags", [])),
            params=params,
            oracle_file=raw["oracle_file"],
            oracle_func=raw["oracle_func"],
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
            seed_cases=list(raw.get("seed_cases", [])),
            spec_dir=path.resolve().parent,
        )

    def has_float_params(self) -> bool:
        return any(DTYPE_INFO[p.dtype]["is_float"] for p in self.params)

    def render_c_signature(self, export_macro: str = "__declspec(dllexport) ") -> str:
        args = ",\n    ".join(p.c_param_decl() for p in self.params)
        return f"{export_macro}int32_t {self.symbol_name}(\n    {args}\n)"

    def render_c_header(self) -> str:
        guard = f"SWARM_{self.symbol_name.upper()}_H"
        sig = self.render_c_signature(export_macro="")
        return (
            f"#ifndef {guard}\n"
            f"#define {guard}\n\n"
            f"#include <stdint.h>\n\n"
            f"#ifdef __cplusplus\nextern \"C\" {{\n#endif\n\n"
            f"{sig};\n\n"
            f"#ifdef __cplusplus\n}}\n#endif\n\n"
            f"#endif /* {guard} */\n"
        )

    def render_rust_ffi(self) -> str:
        args = ",\n        ".join(p.rust_param_decl() for p in self.params)
        return (
            f"// Auto-generated Rust FFI binding for Swarm-compiled kernel `{self.symbol_name}`.\n"
            f"// Link statically via build.rs: `println!(\"cargo:rustc-link-lib=static={self.symbol_name}\");`\n\n"
            f"extern \"C\" {{\n"
            f"    /// Invoke verified Ivaldi kernel `{self.symbol_name}` (returns 0 on success, -1 on DEOPT guard).\n"
            f"    pub fn {self.symbol_name}(\n"
            f"        {args},\n"
            f"    ) -> i32;\n"
            f"}}\n"
        )

    def render_contract_text(self) -> str:
        lines = [
            "Function Signature (MUST be exported with exact C ABI and __declspec(dllexport)):",
            "```c",
            "#include <stdint.h>",
            self.render_c_signature() + ";",
            "```",
            "",
            "Explicit Domain Contract & Runtime Deopt Guard:",
            "- Return `0` on success, or immediately return `-1` (DEOPT_FALLBACK) without reading/writing buffers if ANY guard condition fails:",
        ]
        for p in self.params:
            if p.kind == "scalar" and p.direction == "in":
                bounds = []
                if p.min_val is not None:
                    bounds.append(f"`{p.name} >= {p.min_val}`")
                if p.max_val is not None:
                    bounds.append(f"`{p.name} <= {p.max_val}`")
                if bounds:
                    lines.append(f"  - Scalar `{p.name}` ({p.dtype}): " + " and ".join(bounds))
            elif p.kind == "scalar" and p.direction in ("out", "inout"):
                lines.append(f"  - Output pointer `{p.name} != NULL`")
            elif p.kind == "buffer":
                lines.append(
                    f"  - Buffer `{p.name}` ({p.direction}, `{p.dtype}[{p.len_expr}]`): must be non-NULL when length > 0; "
                    f"NEVER read or write even 1 byte before index `0` or past `{p.len_expr} - 1` (enforced by 64-byte pre/post memory canaries!)."
                )

        if self.semantics_doc:
            lines.append("\nExact Semantics:")
            lines.append(self.semantics_doc.strip())

        lines.append("\nVerification & Numerical Policy:")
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
            f"- Compiled with `clang -shared -O3 -march=native {' '.join(self.compile_profile.to_clang_flags())}` "
            f"AND verified under `-fsanitize=undefined -fno-sanitize-recover=all`."
        )
        lines.append("- Target CPU: Intel Tiger Lake (SSE4.2, AVX2, FMA, BMI2, POPCNT, AVX-512F/BW/VL/DQ/VBMI/VBMI2/VPOPCNTDQ).")
        lines.append(
            "- Single-threaded C inside each call (no pthreads/OpenMP), AND 100% thread-safe / reentrant across concurrent callers: "
            "NEVER use mutable file-scope `static` or global variables/scratch buffers (`static const` read-only lookup tables are fine; "
            "use 64-byte-aligned stack buffers <= 192 KB for common sizes with `malloc`/`free` fallback for larger inputs)."
        )
        lines.append(
            "- Never assume caller-provided pointers are 16/32/64-byte aligned (use unaligned SIMD loads/stores on caller buffers). "
            "Do NOT rely on undefined behavior."
        )
        return "\n".join(lines)


def eval_len_expr(expr: str, scalar_env: dict[str, Any]) -> int:
    """Safely evaluate simple integer buffer length expressions like 'n', 'width * height * 3'."""
    allowed_names = {k: int(v) for k, v in scalar_env.items() if isinstance(v, (int, float))}
    val = eval(expr, {"__builtins__": {}}, allowed_names)
    return int(val)


def export_static_library(c_source_path: Path, out_dir: Path, spec: GenericKernelSpec) -> dict[str, Path]:
    """Compile a verified champion C file into a static `.a` archive + `.h` header + Rust `_ffi.rs`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_path = out_dir / f"{spec.symbol_name}.o"
    lib_path = out_dir / f"lib{spec.symbol_name}.a"
    hdr_path = out_dir / f"{spec.symbol_name}.h"
    rs_path = out_dir / f"{spec.symbol_name}_ffi.rs"

    # Remove any stale artifacts first so a rejected/failed export never leaves stale binaries on disk
    for stale in (obj_path, lib_path, hdr_path, rs_path):
        stale.unlink(missing_ok=True)

    try:
        compile_cmd = [
            "clang",
            "-c",
            "-O3",
            "-march=native",
            *spec.compile_profile.to_clang_flags(),
            str(c_source_path),
            "-o",
            str(obj_path),
        ]
        try:
            c_proc = subprocess.run(
                compile_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=30, creationflags=_LOW_PRIO_FLAGS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Static object compile failed ({type(exc).__name__}): {exc}") from exc
        if c_proc.returncode != 0 or not obj_path.is_file():
            raise RuntimeError(f"Static object compile failed:\n{c_proc.stderr}")

        from .toolchain import find_writable_globals

        bad_globals = find_writable_globals(obj_path)
        if bad_globals:
            raise RuntimeError(
                f"Refusing to export non-reentrant object with mutable static/global state (.bss/.data/.common/.sdata/.sbss): "
                f"{', '.join(bad_globals)}"
            )

        ar_cmd = ["llvm-ar", "rcs", str(lib_path), str(obj_path)]
        try:
            ar_proc = subprocess.run(
                ar_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=15, creationflags=_LOW_PRIO_FLAGS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"llvm-ar failed ({type(exc).__name__}): {exc}") from exc
        if ar_proc.returncode != 0 or not lib_path.is_file():
            raise RuntimeError(f"llvm-ar failed:\n{ar_proc.stderr}")

        hdr_path.write_text(spec.render_c_header(), encoding="utf-8")
        rs_path.write_text(spec.render_rust_ffi(), encoding="utf-8")
        return {"object": obj_path, "static_lib": lib_path, "header": hdr_path, "rust_ffi": rs_path}
    except BaseException:
        for partial in (obj_path, lib_path, hdr_path, rs_path):
            partial.unlink(missing_ok=True)
        raise
