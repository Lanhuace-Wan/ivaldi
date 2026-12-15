"""Declarative Scalar, Buffer-Element, and Cross-Parameter Domain Constraints.

Provides:
1. Safe AST-whitelisted arithmetic/boolean expression evaluation (`safe_eval_expr`) with zero `eval()` risk.
2. Element-level buffer domain bounds (`elem_min`, `elem_max`, `require_finite`, `monotonic`, `min_step`)
   with explicit `domain_check` semantics (`"precondition"` vs `"deopt"`).
3. Cross-parameter relational constraints (`DomainConstraintSpec`, e.g. `"hop_samples <= block_samples"`).
4. Unified input validation (`validate_inputs_against_domain`), value projection for Auto-Fuzzer,
   and automatic `rc == -1` DEOPT guard violation case synthesis.
"""

from __future__ import annotations

import ast
import ctypes
import math
import operator
import random
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .ir_contract import GenericKernelSpec, ParamSpec

_ALLOWED_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_ALLOWED_CMPOPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
}

VALID_MONOTONIC_MODES = frozenset({"inc", "nondec", "dec", "noninc"})
VALID_ENFORCEMENT_MODES = frozenset({"precondition", "deopt"})

_STD_INT_RANGES: dict[str, tuple[int, int]] = {
    "i8": (-128, 127),
    "u8": (0, 255),
    "i16": (-32768, 32767),
    "u16": (0, 65535),
    "i32": (-2147483648, 2147483647),
    "u32": (0, 4294967295),
    "i64": (-9223372036854775808, 9223372036854775807),
    "u64": (0, 18446744073709551615),
}


def safe_eval_expr(expr: str, env: dict[str, Any]) -> Any:
    """Evaluate an arithmetic or boolean constraint expression over scalar variables using a strict AST whitelist."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return node.value
            raise ValueError(f"Unsupported constant literal in expression `{expr}`: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in ("True", "true"):
                return True
            if node.id in ("False", "false"):
                return False
            raise ValueError(f"Unknown identifier `{node.id}` in expression `{expr}`")
        if isinstance(node, ast.UnaryOp):
            uop = _ALLOWED_UNARYOPS.get(type(node.op))
            if uop is None:
                raise ValueError(f"Unsupported unary operator in `{expr}`")
            return uop(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            bop = _ALLOWED_BINOPS.get(type(node.op))
            if bop is None:
                raise ValueError(f"Unsupported binary operator in `{expr}`")
            lhs = _eval(node.left)
            rhs = _eval(node.right)
            if isinstance(node.op, (ast.LShift, ast.RShift)) and (int(rhs) < 0 or int(rhs) > 63):
                raise ValueError(f"Shift count out of safe range [0, 63] in `{expr}`: {rhs}")
            return bop(lhs, rhs)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for val_node in node.values:
                    if not bool(_eval(val_node)):
                        return False
                return True
            if isinstance(node.op, ast.Or):
                for val_node in node.values:
                    if bool(_eval(val_node)):
                        return True
                return False
            raise ValueError(f"Unsupported boolean operator in `{expr}`")
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op_node, comp_node in zip(node.ops, node.comparators):
                cop = _ALLOWED_CMPOPS.get(type(op_node))
                if cop is None:
                    raise ValueError(f"Unsupported comparison operator in `{expr}`")
                right = _eval(comp_node)
                if not cop(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if bool(_eval(node.test)) else _eval(node.orelse)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS or node.keywords:
                raise ValueError(f"Unsupported function call in `{expr}`")
            fn = _SAFE_FUNCS[node.func.id]
            return fn(*(_eval(arg) for arg in node.args))
        raise ValueError(f"Disallowed AST node `{type(node).__name__}` in expression `{expr}`")

    return _eval(tree)


@dataclass
class DomainConstraintSpec:
    """Top-level relational domain constraint across scalar inputs (e.g. `hop_samples <= block_samples`)."""

    expr: str
    enforcement: str = "deopt"  # "deopt" | "precondition"
    description: str = ""
    violation_inputs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.expr = self.expr.strip()
        if not self.expr:
            raise ValueError("DomainConstraintSpec.expr cannot be empty")
        if self.enforcement not in VALID_ENFORCEMENT_MODES:
            raise ValueError(
                f"Invalid DomainConstraintSpec.enforcement={self.enforcement!r}; expected one of {sorted(VALID_ENFORCEMENT_MODES)}"
            )
        # Parse-time syntax & AST whitelist check (with dummy lookup test via AST walk)
        tree = ast.parse(self.expr, mode="eval")
        for sub in ast.walk(tree):
            if isinstance(sub, (ast.Attribute, ast.Subscript, ast.Lambda, ast.ListComp, ast.GeneratorExp)):
                raise ValueError(f"Disallowed AST construct `{type(sub).__name__}` in domain constraint `{self.expr}`")

    @classmethod
    def from_raw(cls, raw: str | dict[str, Any]) -> DomainConstraintSpec:
        if isinstance(raw, str):
            return cls(expr=raw, enforcement="deopt")
        if isinstance(raw, dict):
            return cls(
                expr=str(raw["expr"]),
                enforcement=str(raw.get("enforcement", "deopt")),
                description=str(raw.get("description", "")),
                violation_inputs=dict(raw.get("violation_inputs", {})),
            )
        raise TypeError(f"Unsupported domain_constraints entry: {raw!r}")


@dataclass
class DomainValidationResult:
    ok: bool
    violation_kind: str | None = None  # None | "deopt" | "precondition"
    reason: str = ""


def check_buffer_values_domain(
    param: ParamSpec,
    values: list[int | float],
    *,
    is_float: bool,
) -> tuple[bool, str]:
    """Verify a decoded buffer array against `param`'s element-level domain bounds."""
    req_fin = bool(param.require_finite)
    lo = param.effective_elem_min
    hi = param.effective_elem_max
    mono = param.monotonic
    step = param.min_step

    if not req_fin and lo is None and hi is None and mono is None and step is None:
        return True, ""

    prev: float | int | None = None
    int_rng = _STD_INT_RANGES.get(param.dtype) if not is_float else None
    for idx, raw_v in enumerate(values):
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            return False, f"buffer `{param.name}[{idx}]` has non-numeric value ({raw_v!r})"
        if is_float:
            v: float | int = float(raw_v)
            if param.dtype == "f32" and math.isfinite(v):
                v = float(ctypes.c_float(v).value)
        else:
            if isinstance(raw_v, float) and (not math.isfinite(raw_v) or not raw_v.is_integer()):
                return False, f"integer buffer `{param.name}[{idx}]` has non-integer value ({raw_v!r})"
            v = int(raw_v)
            if int_rng is not None and not (int_rng[0] <= v <= int_rng[1]):
                return False, f"buffer `{param.name}[{idx}]` = {v} outside `{param.dtype}` range [{int_rng[0]}, {int_rng[1]}]"
        if is_float and (req_fin or lo is not None or hi is not None or mono is not None):
            if not math.isfinite(v):
                return False, f"buffer `{param.name}[{idx}]` is non-finite ({v})"
        if lo is not None and v < lo:
            return False, f"buffer `{param.name}[{idx}]` = {v} < elem_min ({lo})"
        if hi is not None and v > hi:
            return False, f"buffer `{param.name}[{idx}]` = {v} > elem_max ({hi})"
        if prev is not None and mono is not None:
            if mono == "inc":
                if not (v > prev):
                    return False, f"buffer `{param.name}` violates monotonic='inc' at idx={idx} ({prev} -> {v})"
                if step is not None and (v - prev) < float(step):
                    return False, f"buffer `{param.name}[{idx}] - {param.name}[{idx-1}]` = {v - prev} < min_step ({step})"
            elif mono == "nondec":
                min_d = float(step) if step is not None else 0.0
                if v < prev or (v - prev) < min_d:
                    return False, f"buffer `{param.name}` violates monotonic='nondec' (min_step={min_d}) at idx={idx}"
            elif mono == "dec":
                if not (v < prev):
                    return False, f"buffer `{param.name}` violates monotonic='dec' at idx={idx} ({prev} -> {v})"
                if step is not None and (prev - v) < float(step):
                    return False, f"buffer `{param.name}[{idx-1}] - {param.name}[{idx}]` = {prev - v} < min_step ({step})"
            elif mono == "noninc":
                min_d = float(step) if step is not None else 0.0
                if v > prev or (prev - v) < min_d:
                    return False, f"buffer `{param.name}` violates monotonic='noninc' (min_step={min_d}) at idx={idx}"
        prev = v
    return True, ""


def validate_inputs_against_domain(
    spec: GenericKernelSpec,
    inputs: dict[str, Any],
    *,
    decode_fn: Any,
    dtype_info: dict[str, dict[str, Any]],
) -> DomainValidationResult:
    """Validate materialized inputs against all scalar, cross-param, and buffer domain constraints.

    Checks `"deopt"` constraints BEFORE `"precondition"` constraints so any input triggering a
    runtime DEOPT guard is deterministically classified as `violation_kind="deopt"`.
    """
    scalars: dict[str, Any] = {}
    precondition_failures: list[str] = []

    # 1. Scalar domain checks
    for p in spec.params:
        if p.kind != "scalar" or p.direction != "in":
            continue
        if p.name not in inputs:
            return DomainValidationResult(False, "precondition", f"Missing scalar input `{p.name}`")
        raw_sv = inputs[p.name]
        if isinstance(raw_sv, bool) or not isinstance(raw_sv, (int, float)):
            return DomainValidationResult(False, "precondition", f"Scalar `{p.name}` has non-numeric value ({raw_sv!r})")
        is_fp = dtype_info[p.dtype]["is_float"]
        if is_fp:
            val: float | int = float(raw_sv)
            if p.dtype == "f32" and math.isfinite(val):
                val = float(ctypes.c_float(val).value)
        else:
            if isinstance(raw_sv, float) and (not math.isfinite(raw_sv) or not raw_sv.is_integer()):
                return DomainValidationResult(False, "precondition", f"Integer scalar `{p.name}` has non-integer value ({raw_sv!r})")
            val = int(raw_sv)
            int_rng = _STD_INT_RANGES.get(p.dtype)
            if int_rng is not None and not (int_rng[0] <= val <= int_rng[1]):
                return DomainValidationResult(
                    False, "precondition", f"scalar `{p.name}` = {val} outside `{p.dtype}` C ABI range [{int_rng[0]}, {int_rng[1]}]"
                )
        scalars[p.name] = val
        enf = p.effective_domain_check
        if is_fp and (p.require_finite or p.min_val is not None or p.max_val is not None) and not math.isfinite(val):
            msg = f"scalar `{p.name}` is non-finite ({val})"
            if enf == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)
            continue
        if p.min_val is not None and val < p.min_val:
            msg = f"scalar `{p.name}` = {val} < min_val ({p.min_val})"
            if enf == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)
        if p.max_val is not None and val > p.max_val:
            msg = f"scalar `{p.name}` = {val} > max_val ({p.max_val})"
            if enf == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)

    # 2. Cross-parameter relational constraints (`deopt` first, then `precondition`)
    for dc in spec.domain_constraints:
        try:
            sat = bool(safe_eval_expr(dc.expr, scalars))
        except (ZeroDivisionError, OverflowError, ValueError):
            sat = False
        if not sat:
            msg = f"domain_constraint `{dc.expr}` violated" + (f" ({dc.description})" if dc.description else "")
            if dc.enforcement == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)

    # 3. Buffer element domain checks (`deopt` first, then `precondition`)
    for p in spec.params:
        if p.kind != "buffer" or p.direction not in ("in", "inout"):
            continue
        if not p.has_buffer_domain_constraints():
            continue
        if inputs.get(f"__null_{p.name}__"):
            return DomainValidationResult(False, "deopt", f"NULL buffer `{p.name}`")
        binfo = inputs.get(p.name)
        if not isinstance(binfo, dict):
            precondition_failures.append(f"Missing buffer payload `{p.name}`")
            continue
        try:
            expected_blen = max(0, int(safe_eval_expr(p.len_expr or "0", scalars)))
        except (ZeroDivisionError, OverflowError, ValueError):
            expected_blen = int(binfo.get("len", 0))
        blen = int(binfo.get("len", 0))
        if blen != expected_blen:
            precondition_failures.append(f"Buffer `{p.name}` length {blen} != len_expr ({expected_blen})")
            continue
        arr = decode_fn(binfo.get("b64", ""), p.dtype, blen) if blen > 0 else []
        ok, reason = check_buffer_values_domain(p, arr, is_float=dtype_info[p.dtype]["is_float"])
        if not ok:
            if p.effective_domain_check == "deopt":
                return DomainValidationResult(False, "deopt", reason)
            precondition_failures.append(reason)

    if precondition_failures:
        return DomainValidationResult(False, "precondition", precondition_failures[0])
    return DomainValidationResult(True, None, "")


def nextafter_f32(val: float, direction: float) -> float:
    """Exact 1-ULP IEEE-754 binary32 (`float32`) `nextafter` (Python `math.nextafter` is 64-bit `float64`!)."""
    q = float(ctypes.c_float(val).value)
    if math.isnan(q) or math.isnan(direction) or q == direction:
        return q
    if q == 0.0:
        bits = 0x00000001 if direction > 0.0 else 0x80000001
        return float(struct.unpack("<f", struct.pack("<I", bits))[0])
    bits = struct.unpack("<I", struct.pack("<f", q))[0]
    going_up = direction > q
    is_pos = (bits & 0x80000000) == 0
    bits = (bits + 1) if (going_up == is_pos) else (bits - 1)
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def _quantize_float_to_dtype(v: float, dtype: str, lo: float | None, hi: float | None) -> float:
    """Round-trip float value to target IEEE-754 dtype (`f32` or `f64`), nudging 1 binary32 ULP inward if needed."""
    if dtype != "f32":
        return v
    q = float(ctypes.c_float(v).value)
    if lo is not None and q < lo:
        q = nextafter_f32(q, math.inf)
    if hi is not None and q > hi:
        q = nextafter_f32(q, -math.inf)
    return q


def constrain_buffer_values(
    param: ParamSpec,
    values: list[int | float],
    *,
    is_float: bool,
    dtype_bounds: tuple[int, int] | None,
    rng: random.Random,
) -> list[int | float]:
    """Project/regenerate buffer values so Auto-Fuzzer outputs strictly satisfy `param` domain & dtype bounds."""
    n = len(values)
    if n == 0 or not param.has_buffer_domain_constraints():
        return values

    lo = param.effective_elem_min
    hi = param.effective_elem_max
    if not is_float and dtype_bounds is not None:
        lo = max(dtype_bounds[0], int(lo)) if lo is not None else dtype_bounds[0]
        hi = min(dtype_bounds[1], int(hi)) if hi is not None else dtype_bounds[1]
    mono = param.monotonic
    step = param.min_step

    if mono in VALID_MONOTONIC_MODES:
        default_step = (1e-3 if is_float else 1) if mono in ("inc", "dec") else 0
        min_d = (float(step) if is_float else int(step)) if step is not None else default_step
        req_span = min_d * max(0, n - 1)
        if lo is not None and hi is not None and (float(hi) - float(lo)) < float(req_span):
            raise ValueError(
                f"Buffer `{param.name}` length {n} with monotonic={mono!r} (min_step={min_d}) cannot fit in [{lo}, {hi}]"
            )
        if mono in ("inc", "nondec"):
            start = (float(lo) if is_float else int(lo)) if lo is not None else (0.0 if is_float else 0)
            if hi is not None and n > 1:
                avail = float(hi) - float(start)
                max_step = avail / (n - 1)
                eff_min = float(min_d)
                if max_step < eff_min:
                    start = (float(hi) - eff_min * (n - 1)) if is_float else int(hi - int(min_d) * (n - 1))
                    max_step = eff_min
                jitter_hi = max(eff_min, min(max_step, eff_min * 4.0 if eff_min > 0 else max_step))
            else:
                eff_min = float(min_d)
                jitter_hi = max(eff_min, (eff_min * 3.0) if eff_min > 0 else (1.0 if is_float else 4))

            out_m: list[int | float] = []
            cur = start
            for i in range(n):
                if i > 0:
                    if is_float:
                        inc = rng.uniform(float(min_d), float(jitter_hi))
                        if mono == "inc" and inc <= 0.0:
                            inc = 1e-6
                        nxt = _quantize_float_to_dtype(float(cur) + inc, param.dtype, float(lo) if lo is not None else None, float(hi) if hi is not None else None)
                        if mono == "inc" and nxt <= float(cur):
                            nxt = nextafter_f32(float(cur), math.inf) if param.dtype == "f32" else math.nextafter(float(cur), math.inf)
                        cur = nxt
                        if hi is not None and float(cur) > float(hi):
                            span = float(hi) - float(start)
                            return [
                                _quantize_float_to_dtype(float(start) + (span * k) / max(1, n - 1), param.dtype, float(lo) if lo is not None else None, float(hi))
                                for k in range(n)
                            ]
                    else:
                        lo_i = max(1 if mono == "inc" else 0, int(min_d))
                        hi_i = max(lo_i, int(jitter_hi))
                        cur = int(cur) + rng.randint(lo_i, hi_i)
                        if hi is not None and int(cur) > int(hi):
                            return [int(start) + lo_i * k for k in range(n)]
                else:
                    if is_float:
                        cur = _quantize_float_to_dtype(float(cur), param.dtype, float(lo) if lo is not None else None, float(hi) if hi is not None else None)
                out_m.append(cur)
            return out_m

        # Decreasing ("dec" | "noninc")
        top = (float(hi) if is_float else int(hi)) if hi is not None else (float(n) if is_float else n * 4)
        out_d: list[int | float] = []
        cur_d = top
        for i in range(n):
            if i > 0:
                if is_float:
                    dec = max(float(min_d), rng.uniform(float(min_d), max(float(min_d) * 2.0, 0.5)))
                    if mono == "dec" and dec <= 0.0:
                        dec = 1e-6
                    nxt_d = _quantize_float_to_dtype(float(cur_d) - dec, param.dtype, float(lo) if lo is not None else None, float(hi) if hi is not None else None)
                    if mono == "dec" and nxt_d >= float(cur_d):
                        nxt_d = nextafter_f32(float(cur_d), -math.inf) if param.dtype == "f32" else math.nextafter(float(cur_d), -math.inf)
                    cur_d = nxt_d
                    if lo is not None and float(cur_d) < float(lo):
                        span = float(top) - float(lo)
                        return [
                            _quantize_float_to_dtype(float(top) - (span * k) / max(1, n - 1), param.dtype, float(lo), float(hi) if hi is not None else None)
                            for k in range(n)
                        ]
                else:
                    d_i = max(1 if mono == "dec" else 0, int(min_d))
                    cur_d = int(cur_d) - rng.randint(d_i, max(d_i, 4))
                    if lo is not None and int(cur_d) < int(lo):
                        return [int(top) - d_i * k for k in range(n)]
            else:
                if is_float:
                    cur_d = _quantize_float_to_dtype(float(cur_d), param.dtype, float(lo) if lo is not None else None, float(hi) if hi is not None else None)
            out_d.append(cur_d)
        return out_d

    # Non-monotonic element value clamping into [lo, hi] with target-dtype rounding safety
    lo_f = float(lo) if (is_float and lo is not None) else None
    hi_f = float(hi) if (is_float and hi is not None) else None
    out: list[int | float] = []
    for raw_v in values:
        if is_float:
            v = float(raw_v)
            if not math.isfinite(v):
                v = lo_f if lo_f is not None else (hi_f if hi_f is not None else 0.0)
            if lo_f is not None and v < lo_f:
                v = lo_f
            if hi_f is not None and v > hi_f:
                v = hi_f
            v = _quantize_float_to_dtype(v, param.dtype, lo_f, hi_f)
            out.append(v)
        else:
            vi = int(raw_v)
            eff_lo = int(lo) if lo is not None else (dtype_bounds[0] if dtype_bounds else vi)
            eff_hi = int(hi) if hi is not None else (dtype_bounds[1] if dtype_bounds else vi)
            if vi < eff_lo:
                vi = eff_lo
            if vi > eff_hi:
                vi = eff_hi
            out.append(vi)
    return out
