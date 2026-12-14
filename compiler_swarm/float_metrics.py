"""Universal Exact & Floating-Point Numerical Equivalence Verification Metrics.

Supports both integer/exact outputs and floating-point audio/DSP/tensor arrays with:
- Zero NaN/Inf tolerance (`all_finite`)
- Element-wise `max_abs_err` with exact failing index reporting
- Root-mean-square error (`rmse`)
- Pearson correlation coefficient (`pearson_corr`, matching Melos acoustic gates)
"""

from __future__ import annotations

import base64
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
    return base64.b64encode(struct.pack(fmt, *values)).decode("ascii")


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
        is_fp = DTYPE_INFO[p.dtype]["is_float"]

        if p.kind == "scalar":
            ev = expected[p.name]
            gv = got[p.name]
            if is_fp:
                if policy.all_finite and not math.isfinite(float(gv)):
                    return False, f"Scalar `{p.name}` is non-finite ({gv})"
                if policy.mode == "float_tol":
                    err = abs(float(ev) - float(gv))
                    if err > policy.max_abs_err:
                        return False, f"Scalar `{p.name}` abs_err={err:.3e} > {policy.max_abs_err:.3e} (exp={ev}, got={gv})"
                elif ev != gv:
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

        # Float tolerance gate: all_finite + max_abs_err + RMSE + Pearson corr
        max_err = 0.0
        max_idx = 0
        sq_err_sum = 0.0
        sum_e = 0.0
        sum_g = 0.0

        for idx, (ev, gv) in enumerate(zip(e_arr, g_arr)):
            fe = float(ev)
            fg = float(gv)
            if policy.all_finite and not math.isfinite(fg):
                return False, f"Buffer `{p.name}` non-finite value at idx={idx} (got={fg}, exp={fe})"
            diff = abs(fe - fg)
            if diff > max_err:
                max_err = diff
                max_idx = idx
            sq_err_sum += diff * diff
            sum_e += fe
            sum_g += fg

        rmse = math.sqrt(sq_err_sum / e_len)
        if max_err > policy.max_abs_err:
            return False, (
                f"Buffer `{p.name}` max_abs_err={max_err:.3e} > {policy.max_abs_err:.3e} "
                f"at idx={max_idx} (exp={e_arr[max_idx]:.6g}, got={g_arr[max_idx]:.6g}; rmse={rmse:.3e})"
            )
        if rmse > policy.max_rmse:
            return False, f"Buffer `{p.name}` rmse={rmse:.3e} > {policy.max_rmse:.3e} (max_abs_err={max_err:.3e})"

        if e_len >= 4 and policy.min_pearson_corr > 0.0:
            mean_e = sum_e / e_len
            mean_g = sum_g / e_len
            cov = 0.0
            var_e = 0.0
            var_g = 0.0
            for ev, gv in zip(e_arr, g_arr):
                de = float(ev) - mean_e
                dg = float(gv) - mean_g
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
