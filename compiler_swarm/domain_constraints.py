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

MAX_EXPR_CHARS = 512
MAX_AST_NODES = 64
MAX_AST_DEPTH = 16
MAX_INT_MAGNITUDE = 1 << 128

EXPR_EVAL_ERRORS = (
    ZeroDivisionError,
    OverflowError,
    ValueError,
    TypeError,
    RecursionError,
    MemoryError,
)

_ALLOWED_OPERATOR_NODES = (
    tuple(_ALLOWED_BINOPS.keys())
    + tuple(_ALLOWED_UNARYOPS.keys())
    + tuple(_ALLOWED_CMPOPS.keys())
    + (ast.And, ast.Or, ast.Load)
)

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


def _check_numeric_bound(val: Any, expr: str) -> int | float | bool:
    if not isinstance(val, (int, float, bool)):
        raise TypeError(f"Unsupported non-numeric value ({type(val).__name__}) in expression `{expr}`")
    if isinstance(val, int) and not isinstance(val, bool) and abs(val) > MAX_INT_MAGNITUDE:
        raise ValueError(f"Integer magnitude exceeds 2^128 bound in expression `{expr}`")
    return val


def _parse_and_validate_expr_ast(expr: str) -> tuple[ast.Expression, set[str]]:
    """Parse `expr` and enforce strict character-length, AST node-count, depth, and node-type whitelist limits."""
    if not isinstance(expr, str):
        raise TypeError(f"Expression must be str, got {type(expr).__name__}")
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError(f"Expression length {len(expr)} exceeds maximum {MAX_EXPR_CHARS} chars")
    stripped = expr.strip()
    if not stripped:
        raise ValueError("Expression cannot be empty")
    paren_depth = 0
    for ch in stripped:
        if ch in "([{":
            paren_depth += 1
            if paren_depth > MAX_AST_DEPTH:
                raise ValueError(f"Expression `{stripped[:80]}` exceeds max nesting depth ({MAX_AST_DEPTH})")
        elif ch in ")]}":
            paren_depth = max(0, paren_depth - 1)
    try:
        tree = ast.parse(stripped, mode="eval")
    except (SyntaxError, RecursionError, MemoryError, ValueError) as exc:
        raise ValueError(f"Failed to parse expression `{stripped[:80]}`: {exc}") from exc

    node_count = 0
    referenced_vars: set[str] = set()
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise ValueError(f"Expression `{stripped[:80]}` exceeds max AST node count ({MAX_AST_NODES})")
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression `{stripped[:80]}` exceeds max AST depth ({MAX_AST_DEPTH})")

        if isinstance(node, ast.Expression):
            pass
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool)):
                raise ValueError(f"Unsupported constant literal in expression `{stripped}`: {node.value!r}")
            if isinstance(node.value, int) and not isinstance(node.value, bool) and abs(node.value) > MAX_INT_MAGNITUDE:
                raise ValueError(f"Constant literal exceeds 2^128 bound in expression `{stripped}`")
        elif isinstance(node, ast.Name):
            if node.id not in _SAFE_FUNCS and node.id not in ("True", "False", "true", "false"):
                referenced_vars.add(node.id)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _ALLOWED_UNARYOPS:
                raise ValueError(f"Unsupported unary operator in `{stripped}`")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _ALLOWED_BINOPS:
                raise ValueError(f"Unsupported binary operator in `{stripped}`")
        elif isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise ValueError(f"Unsupported boolean operator in `{stripped}`")
        elif isinstance(node, ast.Compare):
            for op_n in node.ops:
                if type(op_n) not in _ALLOWED_CMPOPS:
                    raise ValueError(f"Unsupported comparison operator in `{stripped}`")
        elif isinstance(node, ast.IfExp):
            pass
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS or node.keywords:
                raise ValueError(f"Unsupported function call in `{stripped}`")
        elif isinstance(node, _ALLOWED_OPERATOR_NODES):
            pass
        else:
            raise ValueError(f"Disallowed AST construct `{type(node).__name__}` in expression `{stripped}`")

        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))

    return tree, referenced_vars


def safe_eval_expr(expr: str, env: dict[str, Any]) -> Any:
    """Evaluate an arithmetic or boolean constraint expression over scalar variables using a strict AST whitelist."""
    tree, _ = _parse_and_validate_expr_ast(expr)

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return _check_numeric_bound(node.value, expr)
        if isinstance(node, ast.Name):
            if node.id in env:
                return _check_numeric_bound(env[node.id], expr)
            if node.id in ("True", "true"):
                return True
            if node.id in ("False", "false"):
                return False
            raise ValueError(f"Unknown identifier `{node.id}` in expression `{expr}`")
        if isinstance(node, ast.UnaryOp):
            uop = _ALLOWED_UNARYOPS[type(node.op)]
            operand = _eval(node.operand)
            return _check_numeric_bound(uop(operand), expr)
        if isinstance(node, ast.BinOp):
            bop = _ALLOWED_BINOPS[type(node.op)]
            lhs = _eval(node.left)
            rhs = _eval(node.right)
            if isinstance(node.op, (ast.LShift, ast.RShift)):
                if isinstance(lhs, float) or isinstance(rhs, float):
                    raise TypeError(f"Bitwise shift requires integer operands in `{expr}`")
                shift_cnt = int(rhs)
                if shift_cnt < 0 or shift_cnt > 63:
                    raise ValueError(f"Shift count out of safe range [0, 63] in `{expr}`: {rhs}")
                if isinstance(node.op, ast.LShift) and abs(int(lhs)) > (MAX_INT_MAGNITUDE >> shift_cnt):
                    raise ValueError(f"Left shift overflows 2^128 bound in `{expr}`")
            return _check_numeric_bound(bop(lhs, rhs), expr)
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
                cop = _ALLOWED_CMPOPS[type(op_node)]
                right = _eval(comp_node)
                if not cop(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if bool(_eval(node.test)) else _eval(node.orelse)
        if isinstance(node, ast.Call):
            fn = _SAFE_FUNCS[node.func.id]  # type: ignore[attr-defined]
            args = [_eval(arg) for arg in node.args]
            return _check_numeric_bound(fn(*args), expr)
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
        if not isinstance(self.expr, str):
            raise TypeError(f"DomainConstraintSpec.expr must be str, got {type(self.expr).__name__}")
        if len(self.expr) > MAX_EXPR_CHARS:
            raise ValueError(f"DomainConstraintSpec.expr length {len(self.expr)} exceeds maximum {MAX_EXPR_CHARS} chars")
        self.expr = self.expr.strip()
        if not self.expr:
            raise ValueError("DomainConstraintSpec.expr cannot be empty")
        if self.enforcement not in VALID_ENFORCEMENT_MODES:
            raise ValueError(
                f"Invalid DomainConstraintSpec.enforcement={self.enforcement!r}; expected one of {sorted(VALID_ENFORCEMENT_MODES)}"
            )
        _parse_and_validate_expr_ast(self.expr)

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

    if param.dtype != "f32" and not req_fin and lo is None and hi is None and mono is None and step is None:
        return True, ""

    prev: float | int | None = None
    int_rng = _STD_INT_RANGES.get(param.dtype) if not is_float else None
    min_d: float | int | None = ((float(step) if is_float else int(step)) if step is not None else None)
    for idx, raw_v in enumerate(values):
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            return False, f"buffer `{param.name}[{idx}]` has non-numeric value ({raw_v!r})"
        if is_float:
            raw_f = float(raw_v)
            v: float | int = raw_f
            if param.dtype == "f32" and math.isfinite(raw_f):
                v = float(ctypes.c_float(raw_f).value)
                if not math.isfinite(v):
                    return False, f"buffer `{param.name}[{idx}]` = {raw_f} overflows IEEE-754 f32 to {v}"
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
                if min_d is not None and (v - prev) < min_d:
                    return False, f"buffer `{param.name}[{idx}] - {param.name}[{idx-1}]` = {v - prev} < min_step ({step})"
            elif mono == "nondec":
                req_d = min_d if min_d is not None else (0.0 if is_float else 0)
                if v < prev or (v - prev) < req_d:
                    return False, f"buffer `{param.name}` violates monotonic='nondec' (min_step={req_d}) at idx={idx}"
            elif mono == "dec":
                if not (v < prev):
                    return False, f"buffer `{param.name}` violates monotonic='dec' at idx={idx} ({prev} -> {v})"
                if min_d is not None and (prev - v) < min_d:
                    return False, f"buffer `{param.name}[{idx-1}] - {param.name}[{idx}]` = {prev - v} < min_step ({step})"
            elif mono == "noninc":
                req_d = min_d if min_d is not None else (0.0 if is_float else 0)
                if v > prev or (prev - v) < req_d:
                    return False, f"buffer `{param.name}` violates monotonic='noninc' (min_step={req_d}) at idx={idx}"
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
    unavailable_scalars: set[str] = set()
    precondition_failures: list[str] = []

    # 1. Scalar domain checks (record precondition/missing errors without early-returning before remaining deopt checks)
    for p in spec.params:
        if p.kind != "scalar":
            continue
        if p.direction in ("out", "inout"):
            if inputs.get(f"__null_{p.name}__"):
                return DomainValidationResult(False, "deopt", f"NULL scalar pointer `{p.name}`")
            if p.direction == "out":
                continue
        if p.direction != "in":
            continue
        if p.name not in inputs:
            precondition_failures.append(f"Missing scalar input `{p.name}`")
            unavailable_scalars.add(p.name)
            continue
        raw_sv = inputs[p.name]
        if isinstance(raw_sv, bool) or not isinstance(raw_sv, (int, float)):
            precondition_failures.append(f"Scalar `{p.name}` has non-numeric value ({raw_sv!r})")
            unavailable_scalars.add(p.name)
            continue
        is_fp = dtype_info[p.dtype]["is_float"]
        enf = p.effective_domain_check
        f32_overflow = False
        if is_fp:
            raw_f = float(raw_sv)
            val: float | int = raw_f
            if p.dtype == "f32" and math.isfinite(raw_f):
                val = float(ctypes.c_float(raw_f).value)
                if not math.isfinite(val):
                    f32_overflow = True
        else:
            if isinstance(raw_sv, float) and (not math.isfinite(raw_sv) or not raw_sv.is_integer()):
                precondition_failures.append(f"Integer scalar `{p.name}` has non-integer value ({raw_sv!r})")
                unavailable_scalars.add(p.name)
                continue
            val = int(raw_sv)
            int_rng = _STD_INT_RANGES.get(p.dtype)
            if int_rng is not None and not (int_rng[0] <= val <= int_rng[1]):
                precondition_failures.append(
                    f"scalar `{p.name}` = {val} outside `{p.dtype}` C ABI range [{int_rng[0]}, {int_rng[1]}]"
                )
                unavailable_scalars.add(p.name)
                continue

        if is_fp and (
            f32_overflow
            or ((p.require_finite or p.min_val is not None or p.max_val is not None) and not math.isfinite(val))
        ):
            msg = (
                f"scalar `{p.name}` = {raw_sv} overflows IEEE-754 f32 to {val}"
                if f32_overflow
                else f"scalar `{p.name}` is non-finite ({val})"
            )
            if enf == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)
            unavailable_scalars.add(p.name)
            continue

        failed_pre_range = False
        if p.min_val is not None and val < p.min_val:
            msg = f"scalar `{p.name}` = {val} < min_val ({p.min_val})"
            if enf == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)
            failed_pre_range = True
        if p.max_val is not None and val > p.max_val:
            msg = f"scalar `{p.name}` = {val} > max_val ({p.max_val})"
            if enf == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)
            failed_pre_range = True
        if failed_pre_range:
            unavailable_scalars.add(p.name)
            continue
        scalars[p.name] = val

    # 2. Cross-parameter relational constraints (`deopt` takes priority; skip if dependent on unavailable precondition scalar)
    for dc in spec.domain_constraints:
        try:
            _, dc_vars = _parse_and_validate_expr_ast(dc.expr)
        except EXPR_EVAL_ERRORS as exc:
            msg = f"domain_constraint `{dc.expr}` invalid: {exc}"
            if dc.enforcement == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)
            continue
        if dc_vars & unavailable_scalars:
            missing_list = ", ".join(sorted(dc_vars & unavailable_scalars))
            precondition_failures.append(f"domain_constraint `{dc.expr}` skipped due to invalid scalar(s): {missing_list}")
            continue
        try:
            sat = bool(safe_eval_expr(dc.expr, scalars))
        except EXPR_EVAL_ERRORS:
            sat = False
        if not sat:
            msg = f"domain_constraint `{dc.expr}` violated" + (f" ({dc.description})" if dc.description else "")
            if dc.enforcement == "deopt":
                return DomainValidationResult(False, "deopt", msg)
            precondition_failures.append(msg)

    # 3. Buffer length & element domain checks (`deopt` takes priority over `precondition`)
    for p in spec.params:
        if p.kind != "buffer":
            continue
        len_expr_str = p.len_expr or "0"
        try:
            _, len_vars = _parse_and_validate_expr_ast(len_expr_str)
        except EXPR_EVAL_ERRORS as exc:
            precondition_failures.append(f"Buffer `{p.name}` invalid len_expr `{len_expr_str}`: {exc}")
            continue
        if len_vars & unavailable_scalars:
            precondition_failures.append(
                f"Buffer `{p.name}` len_expr `{len_expr_str}` depends on invalid scalar(s): {sorted(len_vars & unavailable_scalars)}"
            )
            continue
        try:
            raw_expected = safe_eval_expr(len_expr_str, scalars)
            if isinstance(raw_expected, bool) or not isinstance(raw_expected, (int, float)):
                raise TypeError(f"non-numeric len_expr result {raw_expected!r}")
            if isinstance(raw_expected, float) and (not math.isfinite(raw_expected) or not raw_expected.is_integer()):
                raise ValueError(f"non-integer len_expr result {raw_expected!r}")
            expected_blen = int(raw_expected)
        except EXPR_EVAL_ERRORS as exc:
            precondition_failures.append(f"Buffer `{p.name}` len_expr `{len_expr_str}` evaluation failed: {exc}")
            continue

        if expected_blen < 0:
            precondition_failures.append(f"Buffer `{p.name}` len_expr `{len_expr_str}` evaluated to negative length ({expected_blen})")
            continue

        if inputs.get(f"__null_{p.name}__"):
            if expected_blen > 0:
                return DomainValidationResult(False, "deopt", f"NULL buffer `{p.name}`")
            continue

        if p.direction == "out":
            continue

        binfo = inputs.get(p.name)
        if isinstance(binfo, list):
            blen = len(binfo)
            if blen != expected_blen:
                precondition_failures.append(f"Buffer `{p.name}` length {blen} != len_expr ({expected_blen})")
                continue
            arr: list[Any] = binfo
        elif isinstance(binfo, dict):
            raw_blen = binfo.get("len", -1)
            if isinstance(raw_blen, bool) or not isinstance(raw_blen, int):
                precondition_failures.append(f"Buffer `{p.name}` has invalid `len` field ({raw_blen!r})")
                continue
            blen = raw_blen
            if blen != expected_blen:
                precondition_failures.append(f"Buffer `{p.name}` length {blen} != len_expr ({expected_blen})")
                continue
            if not (p.has_buffer_domain_constraints() or p.dtype == "f32") or blen == 0:
                continue
            if isinstance(binfo.get("raw_values"), list):
                arr = binfo["raw_values"]
            else:
                try:
                    arr = decode_fn(binfo.get("b64", ""), p.dtype, blen)
                except Exception as exc:
                    precondition_failures.append(f"Buffer `{p.name}` decode failed: {exc}")
                    continue
        else:
            if expected_blen == 0 and p.name not in inputs:
                continue
            precondition_failures.append(f"Missing buffer payload `{p.name}`")
            continue

        if blen > 0 and (p.has_buffer_domain_constraints() or p.dtype == "f32"):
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
        if lo is not None and hi is not None:
            too_narrow = ((float(hi) - float(lo)) < float(req_span)) if is_float else ((int(hi) - int(lo)) < int(req_span))
            if too_narrow:
                raise ValueError(
                    f"Buffer `{param.name}` length {n} with monotonic={mono!r} (min_step={min_d}) cannot fit in [{lo}, {hi}]"
                )
        if mono in ("inc", "nondec"):
            start = (float(lo) if is_float else int(lo)) if lo is not None else (0.0 if is_float else 0)
            if hi is not None and n > 1:
                if is_float:
                    avail = float(hi) - float(start)
                    max_step: float | int = avail / (n - 1)
                    eff_min: float | int = float(min_d)
                    if max_step < eff_min:
                        start = float(hi) - float(eff_min) * (n - 1)
                        max_step = eff_min
                    jitter_hi: float | int = max(float(eff_min), min(float(max_step), float(eff_min) * 4.0 if eff_min > 0 else float(max_step)))
                else:
                    avail_i = int(hi) - int(start)
                    max_step = avail_i // (n - 1)
                    eff_min = int(min_d)
                    if max_step < eff_min:
                        start = int(hi) - eff_min * (n - 1)
                        max_step = eff_min
                    jitter_hi = max(eff_min, min(int(max_step), eff_min * 4 if eff_min > 0 else int(max_step)))
            else:
                eff_min = float(min_d) if is_float else int(min_d)
                jitter_hi = max(eff_min, (eff_min * 3.0 if is_float else eff_min * 3) if eff_min > 0 else (1.0 if is_float else 4))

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
