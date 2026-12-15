"""Universal Exact & Floating-Point Numerical Equivalence Verification Metrics.

Supports both integer/exact outputs and floating-point audio/DSP/tensor arrays with:
- Zero NaN/Inf tolerance (`all_finite`)
- Element-wise `max_abs_err` with exact failing index reporting
- Root-mean-square error (`rmse`)
- Pearson correlation coefficient (`pearson_corr`, matching Melos acoustic gates)
"""

from __future__ import annotations

import base64
import ctypes
import math
import struct
from typing import Any

from .ir_contract import DTYPE_INFO, ParamSpec, VerificationPolicy


def decode_typed_array(b64: str, dtype: str, length: int) -> list[int | float]:
    if length <= 0:
        return []
    raw = base64.b64decode(b64)
    fmt = f"<{length}{DTYPE_INFO[dtype]['struct']}"
    return list(struct.unpack(fmt, raw))


def encode_typed_array(values: list[int | float], dtype: str) -> str:
    if not values:
        return ""
    fmt = f"<{len(values)}{DTYPE_INFO[dtype]['struct']}"
    try:
        packed = struct.pack(fmt, *values)
    except OverflowError:
        if dtype == "f32":
            # Match IEEE-754 double->float rounding (values > FLT_MAX convert to +/-inf instead of raising)
            clamped = [ctypes.c_float(float(v)).value for v in values]
            packed = struct.pack(fmt, *clamped)
        else:
            raise
    return base64.b64encode(packed).decode("ascii")


def is_expected_satisfiable(
    params: list[ParamSpec],
    policy: VerificationPolicy,
    expected: dict[str, Any],
) -> bool:
    """Return False if `policy.all_finite` is True yet `expected` itself contains NaN/Inf.

    Prevents promoting mathematically unsatisfiable Red-Team counterexamples where an extreme
    subnormal input causes the Python oracle itself to overflow to Inf/NaN under `all_finite=True`.
    """
    if expected.get("__deopt__"):
        return True
    if not policy.all_finite:
        return True
    for p in params:
        if p.direction not in ("out", "inout") or not DTYPE_INFO[p.dtype]["is_float"]:
            continue
        if p.name not in expected:
            return False
        if p.kind == "scalar":
            if not math.isfinite(float(expected[p.name])):
                return False
        else:
            binfo = expected[p.name]
            blen = int(binfo["len"])
            if blen > 0:
                arr = decode_typed_array(binfo["b64"], p.dtype, blen)
                if not all(math.isfinite(float(v)) for v in arr):
                    return False
    return True


def compare_kernel_outputs(
    params: list[ParamSpec],
    policy: VerificationPolicy,
    expected: dict[str, Any],
    got: dict[str, Any],
) -> tuple[bool, str]:
    """Compare all `out`/`inout` scalars and buffers against oracle outputs."""
    if got.get("__canary_corrupted__"):
        return False, f"MEMORY CANARY CORRUPTION (out-of-bounds buffer write!): {got['__canary_corrupted__']}"

    for p in params:
        if p.direction not in ("out", "inout"):
            continue
        if p.name not in expected:
            return False, f"Missing expected oracle output `{p.name}`"
        if p.name not in got:
            return False, f"Missing kernel output `{p.name}` (kernel may have returned non-zero DEOPT rc)"
        is_fp = DTYPE_INFO[p.dtype]["is_float"]

        if p.kind == "scalar":
            ev = expected[p.name]
            gv = got[p.name]
            if is_fp:
                fe = float(ev)
                fg = float(gv)
                if policy.all_finite and not math.isfinite(fg):
                    return False, f"Scalar `{p.name}` is non-finite ({gv})"
                if not math.isfinite(fe) or not math.isfinite(fg):
                    if (math.isnan(fe) and math.isnan(fg)) or (
                        math.isinf(fe) and math.isinf(fg) and (fe > 0) == (fg > 0)
                    ):
                        continue
                    return False, f"Scalar `{p.name}` non-finite mismatch (exp={ev}, got={gv})"
                if policy.mode == "float_tol":
                    err = abs(fe - fg)
                    tol = policy.max_abs_err + policy.max_rel_err * abs(fe)
                    if err > tol:
                        return False, f"Scalar `{p.name}` abs_err={err:.3e} > tol={tol:.3e} (exp={ev}, got={gv})"
                elif fe != fg:
                    return False, f"Scalar `{p.name}` mismatch (exp={ev}, got={gv})"
            else:
                if int(ev) != int(gv):
                    return False, f"Scalar `{p.name}` mismatch (exp={ev}, got={gv})"
            continue

        # Buffer comparison
        e_info = expected[p.name]
        g_info = got[p.name]
        e_len = int(e_info["len"])
        g_len = int(g_info["len"])
        if e_len != g_len:
            return False, f"Buffer `{p.name}` length mismatch (exp={e_len}, got={g_len})"
        if e_len == 0:
            continue

        e_arr = decode_typed_array(e_info["b64"], p.dtype, e_len)
        g_arr = decode_typed_array(g_info["b64"], p.dtype, g_len)

        if not is_fp or policy.mode == "exact":
            for idx, (ev, gv) in enumerate(zip(e_arr, g_arr)):
                if ev != gv:
                    return False, f"Buffer `{p.name}` exact mismatch at idx={idx} (exp={ev}, got={gv})"
            continue

        # Float tolerance gate: all_finite + (max_abs_err + max_rel_err*|exp|) + RMSE + Pearson corr
        max_err = 0.0
        max_idx = 0
        first_tol_violation: str | None = None
        sq_err_sum = 0.0
        sum_e = 0.0
        sum_g = 0.0
        finite_count = 0

        for idx, (ev, gv) in enumerate(zip(e_arr, g_arr)):
            fe = float(ev)
            fg = float(gv)
            if policy.all_finite and not math.isfinite(fg):
                return False, f"Buffer `{p.name}` non-finite value at idx={idx} (got={fg}, exp={fe})"
            if not math.isfinite(fe) or not math.isfinite(fg):
                if (math.isnan(fe) and math.isnan(fg)) or (
                    math.isinf(fe) and math.isinf(fg) and (fe > 0) == (fg > 0)
                ):
                    continue
                return False, f"Buffer `{p.name}` non-finite mismatch at idx={idx} (got={fg}, exp={fe})"
            diff = abs(fe - fg)
            tol = policy.max_abs_err + policy.max_rel_err * abs(fe)
            if diff > max_err:
                max_err = diff
                max_idx = idx
            if diff > tol and first_tol_violation is None:
                first_tol_violation = (
                    f"Buffer `{p.name}` err={diff:.3e} > tol={tol:.3e} "
                    f"at idx={idx} (exp={fe:.6g}, got={fg:.6g})"
                )
            sq_err_sum += diff * diff
            sum_e += fe
            sum_g += fg
            finite_count += 1

        denom = max(1, finite_count)
        rmse = math.sqrt(sq_err_sum / denom)
        if first_tol_violation is not None:
            return False, f"{first_tol_violation}; max_abs_err={max_err:.3e} at idx={max_idx}, rmse={rmse:.3e}"
        if rmse > policy.max_rmse:
            return False, f"Buffer `{p.name}` rmse={rmse:.3e} > {policy.max_rmse:.3e} (max_abs_err={max_err:.3e})"

        if finite_count >= 4 and policy.min_pearson_corr > 0.0:
            mean_e = sum_e / finite_count
            mean_g = sum_g / finite_count
            cov = 0.0
            var_e = 0.0
            var_g = 0.0
            for ev, gv in zip(e_arr, g_arr):
                fe = float(ev)
                fg = float(gv)
                if not (math.isfinite(fe) and math.isfinite(fg)):
                    continue
                de = fe - mean_e
                dg = fg - mean_g
                cov += de * dg
                var_e += de * de
                var_g += dg * dg
            if var_e > 1e-18 and var_g > 1e-18:
                corr = cov / math.sqrt(var_e * var_g)
                if corr < policy.min_pearson_corr:
                    return False, (
                        f"Buffer `{p.name}` pearson_corr={corr:.8f} < {policy.min_pearson_corr:.8f} "
                        f"(max_abs_err={max_err:.3e}, rmse={rmse:.3e})"
                    )

    return True, ""
