"""Universal Schema-Driven Auto-Fuzzer, Canary-Guarded Buffer Marshaler & Guard Generator."""

from __future__ import annotations

import base64
import ctypes
import math
import random
from typing import Any

from .domain_constraints import constrain_buffer_values, nextafter_f32, safe_eval_expr
from .float_metrics import decode_typed_array, encode_typed_array
from .ir_contract import DTYPE_INFO, GenericKernelSpec, ParamSpec, eval_len_expr

CANARY_BYTES = 64
PRE_CANARY = b"\xA5" * CANARY_BYTES
POST_CANARY = b"\x5A" * CANARY_BYTES
OUT_SCRUB_BYTE = 0x55


def _int_dtype_bounds(dtype: str) -> tuple[int, int] | None:
    info = DTYPE_INFO[dtype]
    if info["is_float"]:
        return None
    bits = info["size"] * 8
    if info["is_signed"]:
        return -(1 << (bits - 1)), ((1 << (bits - 1)) - 1)
    return 0, ((1 << bits) - 1)


def generate_typed_values(
    dtype: str,
    length: int,
    pattern: str,
    rng: random.Random,
    *,
    param: ParamSpec | None = None,
) -> list[int | float]:
    """Generate rich domain-aware test vectors for any scalar/buffer dtype."""
    if length <= 0:
        return []
    info = DTYPE_INFO[dtype]
    is_fp = info["is_float"]
    d_bounds = _int_dtype_bounds(dtype)

    if is_fp:
        if pattern == "zeros":
            raw: list[int | float] = [0.0] * length
        elif pattern == "impulse":
            arr = [0.0] * length
            arr[0] = 1.0
            if length > 1:
                arr[-1] = -1.0
            raw = arr
        elif pattern == "fullscale_step":
            lo_f = float(param.effective_elem_min) if (param and param.effective_elem_min is not None) else -1.0
            hi_f = float(param.effective_elem_max) if (param and param.effective_elem_max is not None) else 1.0
            raw = [hi_f if (i % 2 == 0) else lo_f for i in range(length)]
        elif pattern == "domain_min":
            v_min = float(param.effective_elem_min) if (param and param.effective_elem_min is not None) else -1.0
            raw = [v_min] * length
        elif pattern == "domain_max":
            v_max = float(param.effective_elem_max) if (param and param.effective_elem_max is not None) else 1.0
            raw = [v_max] * length
        elif pattern == "subnormal":
            tiny = 1e-38 if dtype == "f32" else 1e-308
            raw = [tiny * (1.0 if i % 2 == 0 else -1.0) for i in range(length)]
        elif pattern == "monotonic_inc":
            out = []
            cur = 0.0
            for i in range(length):
                if i > 0:
                    cur += rng.uniform(0.05, 1.25)
                out.append(cur)
            raw = out
        elif pattern == "positive":
            raw = [rng.uniform(0.01, 2.0) for _ in range(length)]
        elif pattern == "nonneg":
            raw = [0.0 if (i % 7 == 0) else rng.uniform(0.0, 2.0) for i in range(length)]
        elif pattern == "midi_curve":
            raw = [
                64.0 + 5.0 * math.sin(2.0 * math.pi * i / max(8, length)) + 0.3 * rng.uniform(-1.0, 1.0)
                for i in range(length)
            ]
        elif pattern == "harmonic":
            out_h = []
            for i in range(length):
                t = i / 44100.0
                v = (
                    0.45 * math.sin(2.0 * math.pi * 220.0 * t)
                    + 0.25 * math.sin(2.0 * math.pi * 440.0 * t + 0.4)
                    + 0.15 * math.sin(2.0 * math.pi * 880.0 * t + 1.1)
                    + 0.05 * rng.uniform(-1.0, 1.0)
                )
                out_h.append(v)
            raw = out_h
        else:
            lo_r = float(param.effective_elem_min) if (param and param.effective_elem_min is not None) else -1.0
            hi_r = float(param.effective_elem_max) if (param and param.effective_elem_max is not None) else 1.0
            raw = [rng.uniform(lo_r, hi_r) for _ in range(length)]
    else:
        assert d_bounds is not None
        lo, hi = d_bounds
        eff_lo = int(param.effective_elem_min) if (param and param.effective_elem_min is not None) else lo
        eff_hi = int(param.effective_elem_max) if (param and param.effective_elem_max is not None) else hi
        if pattern == "zeros":
            raw = [0] * length
        elif pattern == "domain_min":
            raw = [eff_lo] * length
        elif pattern == "domain_max":
            raw = [eff_hi] * length
        elif pattern == "monotonic_inc":
            out_i = []
            cur_i = max(0, eff_lo)
            for i in range(length):
                if i > 0:
                    cur_i = min(eff_hi, cur_i + rng.randint(1, 8))
                out_i.append(cur_i)
            raw = out_i
        elif pattern in ("positive", "nonneg"):
            start_lo = max(eff_lo, 1 if pattern == "positive" else 0)
            end_hi = max(start_lo, min(eff_hi, 1024))
            raw = [rng.randint(start_lo, end_hi) for _ in range(length)]
        elif pattern == "extremes":
            mid = (eff_lo + eff_hi) // 2
            vals = [eff_lo, eff_hi, mid, max(eff_lo, min(eff_hi, 0)), max(eff_lo, min(eff_hi, 1))]
            if info["is_signed"]:
                vals.append(max(eff_lo, min(eff_hi, -1)))
            raw = [vals[i % len(vals)] for i in range(length)]
        else:
            r_lo = max(eff_lo, -10000) if param is None or param.effective_elem_min is None else eff_lo
            r_hi = min(eff_hi, 10000) if param is None or param.effective_elem_max is None else eff_hi
            if r_lo > r_hi:
                r_lo, r_hi = eff_lo, eff_hi
            raw = [rng.randint(r_lo, r_hi) for _ in range(length)]

    if param is not None and param.has_buffer_domain_constraints():
        return constrain_buffer_values(param, raw, is_float=is_fp, dtype_bounds=d_bounds, rng=rng)
    return raw


def materialize_workload(spec: GenericKernelSpec, recipe: dict[str, Any], seed: int = 2026) -> dict[str, Any]:
    """Convert a declarative workload recipe into concrete JSON-serializable kernel inputs."""
    rng = random.Random(seed)
    scalars: dict[str, Any] = {}
    inputs: dict[str, Any] = {}

    # Pass 1: resolve all `in` scalars
    for p in spec.params:
        if p.kind == "scalar" and p.direction == "in":
            if p.name in recipe:
                val = recipe[p.name]
            elif p.min_val is not None:
                val = p.min_val
            else:
                val = 0
            scalars[p.name] = val
            inputs[p.name] = val

    # Pass 2: resolve all `in` / `inout` buffers
    pattern_map = recipe.get("_patterns", {})
    for p in spec.params:
        if p.kind == "buffer" and p.direction in ("in", "inout"):
            blen = eval_len_expr(p.len_expr or "0", scalars)
            if p.name in recipe:
                val = recipe[p.name]
                if isinstance(val, dict) and "b64" in val:
                    inputs[p.name] = val
                elif isinstance(val, list):
                    # Preserve explicit list values verbatim (supports intentional DEOPT seed_cases)
                    inputs[p.name] = {"len": len(val), "b64": encode_typed_array(val, p.dtype)}
                elif isinstance(val, str):
                    arr = generate_typed_values(p.dtype, blen, val, rng, param=p)
                    inputs[p.name] = {"len": blen, "b64": encode_typed_array(arr, p.dtype)}
                else:
                    raise ValueError(f"Unsupported recipe value for buffer {p.name}")
            else:
                default_pat = (
                    "monotonic_inc"
                    if (p.role == "grid_inc" or p.monotonic in ("inc", "nondec"))
                    else "positive"
                    if p.role == "positive"
                    else "nonneg"
                    if p.role == "nonneg"
                    else "harmonic"
                    if DTYPE_INFO[p.dtype]["is_float"]
                    else "random"
                )
                pat = pattern_map.get(p.name, default_pat)
                arr = generate_typed_values(p.dtype, blen, pat, rng, param=p)
                inputs[p.name] = {"len": blen, "b64": encode_typed_array(arr, p.dtype)}

    return inputs


def _satisfies_all_scalar_constraints(spec: GenericKernelSpec, scalars: dict[str, Any]) -> bool:
    for p in spec.params:
        if p.kind == "scalar" and p.direction == "in" and p.name in scalars:
            v = scalars[p.name]
            if p.min_val is not None and v < p.min_val:
                return False
            if p.max_val is not None and v > p.max_val:
                return False
    for dc in spec.domain_constraints:
        try:
            if not bool(safe_eval_expr(dc.expr, scalars)):
                return False
        except (ZeroDivisionError, OverflowError, ValueError):
            return False
    return True


def _step_below_bound(bound: int | float, dtype: str) -> int | float | None:
    info = DTYPE_INFO[dtype]
    if not info["is_float"]:
        d_b = _int_dtype_bounds(dtype)
        cand = int(bound) - 1
        if d_b is not None and cand < d_b[0]:
            return None
        return cand
    bf = float(bound)
    delta = max(1.0, abs(bf) * 1e-4)
    cand_f = bf - delta
    if dtype == "f32":
        q = float(ctypes.c_float(cand_f).value)
        if not (q < bf):
            q = nextafter_f32(float(ctypes.c_float(bf).value), -math.inf)
            if not (q < bf):
                q = nextafter_f32(q, -math.inf)
        return q if (math.isfinite(q) and q < bf) else None
    return cand_f


def _step_above_bound(bound: int | float, dtype: str) -> int | float | None:
    info = DTYPE_INFO[dtype]
    if not info["is_float"]:
        d_b = _int_dtype_bounds(dtype)
        cand = int(bound) + 1
        if d_b is not None and cand > d_b[1]:
            return None
        return cand
    bf = float(bound)
    delta = max(1.0, abs(bf) * 1e-4)
    cand_f = bf + delta
    if dtype == "f32":
        q = float(ctypes.c_float(cand_f).value)
        if not (q > bf):
            q = nextafter_f32(float(ctypes.c_float(bf).value), math.inf)
            if not (q > bf):
                q = nextafter_f32(q, math.inf)
        return q if (math.isfinite(q) and q > bf) else None
    return cand_f


def build_auto_seed_cases(spec: GenericKernelSpec) -> list[tuple[str, str, dict[str, Any]]]:
    """Synthesize comprehensive edge-case inputs automatically from `spec.params` and domain bounds."""
    cases: list[tuple[str, str, dict[str, Any]]] = []
    len_params = [
        p for p in spec.params
        if p.kind == "scalar" and p.direction == "in" and p.role == "length"
    ]
    base_recipe = dict(spec.primary_workload)

    # 1. Edge lengths (catches AVX2/AVX-512 tail/unroll bugs!)
    if len_params:
        lp = len_params[0]
        edge_lens = [0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129]
        min_l = int(lp.min_val) if lp.min_val is not None else 0
        max_l = int(lp.max_val) if lp.max_val is not None else 10_000_000
        for idx, el in enumerate(edge_lens):
            if not (min_l <= el <= max_l):
                continue
            rec = dict(base_recipe)
            rec[lp.name] = el
            for other in len_params[1:]:
                if other.name in rec:
                    o_min = int(other.min_val) if other.min_val is not None else 0
                    rec[other.name] = max(o_min, min(int(rec[other.name]), 33))
            scalar_probe = {
                p.name: rec.get(p.name, p.min_val if p.min_val is not None else 0)
                for p in spec.params
                if p.kind == "scalar" and p.direction == "in"
            }
            if not _satisfies_all_scalar_constraints(spec, scalar_probe):
                continue
            for p in spec.params:
                if (
                    p.kind == "buffer"
                    and p.role not in ("coeff", "index", "meta")
                    and isinstance(rec.get(p.name), (list, dict))
                ):
                    del rec[p.name]
            inp = materialize_workload(spec, rec, seed=1000 + idx)
            cases.append((f"auto_len_{el}", f"Auto SIMD tail/edge length {lp.name}={el}", inp))

    # 2. Signal/numeric pathology patterns (respecting buffer domain bounds)
    patterns = (
        ["zeros", "impulse", "fullscale_step", "subnormal", "harmonic"]
        if spec.has_float_params()
        else ["zeros", "extremes", "random"]
    )
    has_elem_bounds = any(
        p.kind == "buffer"
        and p.direction in ("in", "inout")
        and p.monotonic is None
        and (p.effective_elem_min is not None or p.effective_elem_max is not None)
        for p in spec.params
    )
    if has_elem_bounds:
        patterns = list(patterns) + ["domain_min", "domain_max"]

    structural_roles = {"coeff", "grid_inc", "index", "meta"}
    for pidx, pat in enumerate(patterns):
        rec = dict(base_recipe)
        for lp in len_params:
            o_min = int(lp.min_val) if lp.min_val is not None else 0
            cand_l = max(o_min, min(int(rec.get(lp.name, 65)), 129))
            rec[lp.name] = cand_l
        scalar_probe = {
            p.name: rec.get(p.name, p.min_val if p.min_val is not None else 0)
            for p in spec.params
            if p.kind == "scalar" and p.direction == "in"
        }
        if not _satisfies_all_scalar_constraints(spec, scalar_probe):
            rec = dict(base_recipe)
        for p in spec.params:
            if p.kind == "buffer" and p.direction in ("in", "inout"):
                if p.role not in structural_roles and p.monotonic is None:
                    if p.role == "positive" and pat in ("zeros", "fullscale_step", "impulse"):
                        continue
                    rec[p.name] = pat
                elif (p.role == "grid_inc" or p.monotonic is not None) and isinstance(rec.get(p.name), (list, dict)):
                    del rec[p.name]
        inp = materialize_workload(spec, rec, seed=2000 + pidx)
        cases.append((f"auto_pat_{pat}", f"Auto numeric pathology pattern={pat}", inp))

    # 3. Optional declarative domain seed cases from JSON spec
    for sidx, srec in enumerate(spec.seed_cases):
        merged = dict(base_recipe)
        merged.update({k: v for k, v in srec.items() if k not in ("id", "description")})
        cid = str(srec.get("id") or f"spec_seed_{sidx}")
        desc = str(srec.get("description") or f"Declarative domain seed case #{sidx}")
        inp = materialize_workload(spec, merged, seed=3000 + sidx)
        cases.append((cid, desc, inp))

    return cases


def _build_small_valid_base(spec: GenericKernelSpec) -> dict[str, Any]:
    valid_rec = dict(spec.primary_workload)
    for p in spec.params:
        if p.kind == "scalar" and p.direction == "in" and p.role == "length":
            p_min = int(p.min_val) if p.min_val is not None else 1
            cand = max(max(1, p_min), min(int(valid_rec.get(p.name, 16)), 16))
            probe = {
                sp.name: (cand if sp.name == p.name else valid_rec.get(sp.name, sp.min_val if sp.min_val is not None else 0))
                for sp in spec.params
                if sp.kind == "scalar" and sp.direction == "in"
            }
            if _satisfies_all_scalar_constraints(spec, probe):
                valid_rec[p.name] = cand
        if p.kind == "buffer" and p.role not in ("coeff", "index", "meta") and isinstance(valid_rec.get(p.name), (list, dict)):
            del valid_rec[p.name]
    return materialize_workload(spec, valid_rec, seed=999)


def build_auto_guard_cases(spec: GenericKernelSpec) -> list[tuple[str, dict[str, Any]]]:
    """Auto-generate out-of-contract inputs that MUST return rc=-1 (DEOPT_FALLBACK) without mutating outputs."""
    base = _build_small_valid_base(spec)
    base_scalars = {p.name: base[p.name] for p in spec.params if p.kind == "scalar" and p.direction == "in"}

    guards: list[tuple[str, dict[str, Any]]] = []
    for p in spec.params:
        if p.kind == "scalar" and p.direction == "in":
            if p.effective_domain_check == "deopt":
                is_fp = DTYPE_INFO[p.dtype]["is_float"]
                if p.min_val is not None:
                    below = _step_below_bound(p.min_val, p.dtype)
                    if below is not None:
                        bad = dict(base)
                        bad[p.name] = below
                        guards.append((f"{p.name}<min({p.min_val})", bad))
                if p.max_val is not None:
                    above = _step_above_bound(p.max_val, p.dtype)
                    if above is not None:
                        bad = dict(base)
                        bad[p.name] = above
                        guards.append((f"{p.name}>max({p.max_val})", bad))
                if is_fp and p.require_finite:
                    bad_nan = dict(base)
                    bad_nan[p.name] = float("nan")
                    guards.append((f"{p.name}=NaN", bad_nan))
        elif p.kind == "buffer" and p.direction in ("in", "out", "inout"):
            blen = eval_len_expr(p.len_expr or "0", base_scalars)
            if blen > 0:
                bad = dict(base)
                bad[f"__null_{p.name}__"] = True
                guards.append((f"NULL {p.name}", bad))
            # Buffer element runtime DEOPT guard cases (only when explicitly opted into `domain_check == "deopt"`)
            if p.direction in ("in", "inout") and blen > 0 and p.has_buffer_domain_constraints() and p.effective_domain_check == "deopt":
                orig_arr = decode_typed_array(base[p.name]["b64"], p.dtype, blen)
                is_fp = DTYPE_INFO[p.dtype]["is_float"]
                mid_idx = blen // 2
                if p.effective_elem_min is not None:
                    below_e = _step_below_bound(p.effective_elem_min, p.dtype)
                    if below_e is not None:
                        arr_lo = list(orig_arr)
                        arr_lo[mid_idx] = below_e
                        bad_lo = dict(base)
                        bad_lo[p.name] = {"len": blen, "b64": encode_typed_array(arr_lo, p.dtype)}
                        guards.append((f"{p.name}[{mid_idx}]<elem_min({p.effective_elem_min})", bad_lo))
                if p.effective_elem_max is not None:
                    above_e = _step_above_bound(p.effective_elem_max, p.dtype)
                    if above_e is not None:
                        arr_hi = list(orig_arr)
                        arr_hi[mid_idx] = above_e
                        bad_hi = dict(base)
                        bad_hi[p.name] = {"len": blen, "b64": encode_typed_array(arr_hi, p.dtype)}
                        guards.append((f"{p.name}[{mid_idx}]>elem_max({p.effective_elem_max})", bad_hi))
                if is_fp and p.require_finite:
                    arr_nan = list(orig_arr)
                    arr_nan[mid_idx] = float("nan")
                    bad_nan = dict(base)
                    bad_nan[p.name] = {"len": blen, "b64": encode_typed_array(arr_nan, p.dtype)}
                    guards.append((f"{p.name}[{mid_idx}]=NaN", bad_nan))
                if p.monotonic in ("inc", "dec") and blen >= 2:
                    arr_dup = list(orig_arr)
                    arr_dup[1] = arr_dup[0]
                    bad_mono = dict(base)
                    bad_mono[p.name] = {"len": blen, "b64": encode_typed_array(arr_dup, p.dtype)}
                    guards.append((f"{p.name} violates monotonic={p.monotonic}", bad_mono))
                elif p.monotonic == "nondec" and blen >= 2:
                    arr_nd = list(reversed(orig_arr)) if orig_arr[-1] > orig_arr[0] else None
                    if arr_nd is None:
                        step_dn = _step_below_bound(orig_arr[0], p.dtype)
                        if step_dn is not None and (p.effective_elem_min is None or step_dn >= p.effective_elem_min):
                            arr_nd = list(orig_arr)
                            arr_nd[1] = step_dn
                    if arr_nd is not None:
                        bad_nd = dict(base)
                        bad_nd[p.name] = {"len": blen, "b64": encode_typed_array(arr_nd, p.dtype)}
                        guards.append((f"{p.name} violates monotonic=nondec", bad_nd))
                elif p.monotonic == "noninc" and blen >= 2:
                    arr_ni = list(reversed(orig_arr)) if orig_arr[0] > orig_arr[-1] else None
                    if arr_ni is None:
                        step_up = _step_above_bound(orig_arr[0], p.dtype)
                        if step_up is not None and (p.effective_elem_max is None or step_up <= p.effective_elem_max):
                            arr_ni = list(orig_arr)
                            arr_ni[1] = step_up
                    if arr_ni is not None:
                        bad_ni = dict(base)
                        bad_ni[p.name] = {"len": blen, "b64": encode_typed_array(arr_ni, p.dtype)}
                        guards.append((f"{p.name} violates monotonic=noninc", bad_ni))
        elif p.kind == "scalar" and p.direction in ("out", "inout"):
            bad = dict(base)
            bad[f"__null_{p.name}__"] = True
            guards.append((f"NULL {p.name}", bad))

    # Cross-parameter `domain_constraints` with `enforcement == "deopt"`
    for dc in spec.domain_constraints:
        if dc.enforcement != "deopt":
            continue
        if dc.violation_inputs:
            rec_v = dict(spec.primary_workload)
            rec_v.update(dc.violation_inputs)
            bad_dc = materialize_workload(spec, rec_v, seed=998)
            guards.append((f"domain_constraint({dc.expr})", bad_dc))
            continue
        # Auto-search single-scalar in-bounds perturbation that violates `dc.expr`
        found_dc = False
        for p in spec.params:
            if found_dc or p.kind != "scalar" or p.direction != "in":
                continue
            is_fp = DTYPE_INFO[p.dtype]["is_float"]
            cands: list[int | float] = []
            if p.min_val is not None:
                cands.extend([p.min_val, (p.min_val + 1) if not is_fp else (float(p.min_val) + 1.0)])
            if p.max_val is not None:
                cands.extend([p.max_val, (p.max_val - 1) if not is_fp else (float(p.max_val) - 1.0)])
            cands.extend([0, 1, 2, 32, 256] if not is_fp else [0.0, 1.0, 32.0])
            for cv in cands:
                if p.min_val is not None and cv < p.min_val:
                    continue
                if p.max_val is not None and cv > p.max_val:
                    continue
                probe_s = dict(base_scalars)
                probe_s[p.name] = cv
                try:
                    dc_ok = bool(safe_eval_expr(dc.expr, probe_s))
                    lens_ok = all(
                        0 <= eval_len_expr(bp.len_expr or "0", probe_s) <= 4096
                        for bp in spec.params
                        if bp.kind == "buffer"
                    )
                except (ZeroDivisionError, OverflowError, ValueError):
                    continue
                if not dc_ok and lens_ok:
                    rec_auto = dict(spec.primary_workload)
                    for sk, sv in probe_s.items():
                        rec_auto[sk] = sv
                    for bp in spec.params:
                        if bp.kind == "buffer" and bp.role not in ("coeff", "index", "meta") and isinstance(rec_auto.get(bp.name), (list, dict)):
                            del rec_auto[bp.name]
                    guards.append((f"domain_constraint({dc.expr})", materialize_workload(spec, rec_auto, seed=997)))
                    found_dc = True
                    break

    return guards


def build_out_of_domain_safety_cases(spec: GenericKernelSpec) -> list[tuple[str, dict[str, Any]]]:
    """Synthesize out-of-precondition buffer inputs to prove memory safety (no crash/UBSan/canary OOB).

    Per Council Consensus: value-domain `precondition` bounds relax numerical accuracy guarantees outside
    the domain, NEVER memory safety! Float-to-index / gather kernels must still clamp indices and never crash.
    """
    precond_bufs = [
        p
        for p in spec.params
        if p.kind == "buffer"
        and p.direction in ("in", "inout")
        and p.has_buffer_domain_constraints()
        and p.effective_domain_check == "precondition"
    ]
    if not precond_bufs:
        return []

    base = _build_small_valid_base(spec)
    base_scalars = {p.name: base[p.name] for p in spec.params if p.kind == "scalar" and p.direction == "in"}
    safety_cases: list[tuple[str, dict[str, Any]]] = []

    for p in precond_bufs:
        blen = eval_len_expr(p.len_expr or "0", base_scalars)
        if blen <= 0:
            continue
        is_fp = DTYPE_INFO[p.dtype]["is_float"]
        orig_arr = decode_typed_array(base[p.name]["b64"], p.dtype, blen)
        if is_fp:
            # 1. Extreme large spike outside `[elem_min, elem_max]`
            arr_spike = list(orig_arr)
            arr_spike[0] = 1e6
            arr_spike[-1] = -1e6
            c_spike = dict(base)
            c_spike[p.name] = {"len": blen, "b64": encode_typed_array(arr_spike, p.dtype)}
            safety_cases.append((f"ood_spike_{p.name}", c_spike))

            # 2. NaN / +/-Inf poison values
            arr_nan = list(orig_arr)
            arr_nan[0] = float("nan")
            if blen > 1:
                arr_nan[blen // 2] = float("inf")
            if blen > 2:
                arr_nan[-1] = float("-inf")
            c_nan = dict(base)
            c_nan[p.name] = {"len": blen, "b64": encode_typed_array(arr_nan, p.dtype)}
            safety_cases.append((f"ood_nan_inf_{p.name}", c_nan))
        else:
            d_b = _int_dtype_bounds(p.dtype)
            if d_b is not None:
                arr_ext = list(orig_arr)
                arr_ext[0] = d_b[0]
                arr_ext[-1] = d_b[1]
                c_ext = dict(base)
                c_ext[p.name] = {"len": blen, "b64": encode_typed_array(arr_ext, p.dtype)}
                safety_cases.append((f"ood_int_extremes_{p.name}", c_ext))

    return safety_cases


class CanaryBufferPool:
    """Pre-allocated ctypes buffers with 64-byte pre/post canaries for OOB write & alignment detection."""

    def __init__(self, spec: GenericKernelSpec, inputs: dict[str, Any], *, misalign: bool = False):
        self.spec = spec
        self.scalars: dict[str, Any] = {}
        self.keepalive: list[Any] = []
        self.call_args: list[Any] = []
        self.out_scalars: list[tuple[ParamSpec, Any]] = []
        self.out_buffers: list[tuple[ParamSpec, Any, int, int]] = []  # (param, raw_buf, n_elems, data_offset)
        self.in_buffers_canary: list[tuple[ParamSpec, Any, int, int, bytes]] = []
        self._pure_out_scalars: list[tuple[str, Any, Any]] = []
        self._pure_out_buffers: list[tuple[str, Any, int, int]] = []  # (name, cbuf, data_offset, nbytes)
        self._inout_scalar_snapshots: list[tuple[str, Any, Any]] = []
        self._inout_buf_snapshots: list[tuple[str, Any, int, bytes]] = []
        self.has_inout: bool = False
        self.hot_sink_byte: Any = None
        self.hot_bad_rc: int = 0
        self.hot_bad_rc_count: int = 0
        self._out_scrub_stage: int = 0
        self._last_scrub_was_full: bool = True

        has_scalar_guard_violation = False
        for p in spec.params:
            if p.kind == "scalar" and p.direction == "in":
                sv = inputs[p.name]
                self.scalars[p.name] = sv
                if (p.min_val is not None and sv < p.min_val) or (p.max_val is not None and sv > p.max_val):
                    has_scalar_guard_violation = True

        for p in spec.params:
            ct = DTYPE_INFO[p.dtype]["ctype"]
            elem_size = DTYPE_INFO[p.dtype]["size"]
            force_null = bool(inputs.get(f"__null_{p.name}__", False))

            if p.kind == "scalar":
                if p.direction == "in":
                    v = inputs[p.name]
                    cval = ct(float(v) if DTYPE_INFO[p.dtype]["is_float"] else int(v))
                    self.call_args.append(cval)
                else:
                    if force_null:
                        self.call_args.append(ctypes.POINTER(ct)())
                    else:
                        is_fp = DTYPE_INFO[p.dtype]["is_float"]
                        if p.direction == "inout":
                            init = inputs.get(p.name, 0)
                            init_cast = float(init) if is_fp else int(init)
                        else:
                            init_cast = -12345.5 if is_fp else (0x55 if not DTYPE_INFO[p.dtype]["is_signed"] else -85)
                        box = ct(init_cast)
                        actual_box_val = box.value
                        self.keepalive.append(box)
                        self.call_args.append(ctypes.byref(box))
                        self.out_scalars.append((p, box))
                        if p.direction == "inout":
                            self._inout_scalar_snapshots.append((p.name, box, actual_box_val))
                            self.has_inout = True
                        else:
                            self._pure_out_scalars.append((p.name, box, actual_box_val))
                continue

            # Buffer parameter
            if force_null:
                self.call_args.append(ctypes.POINTER(ct)())
                continue

            try:
                raw_blen = eval_len_expr(p.len_expr or "0", self.scalars)
            except (ZeroDivisionError, OverflowError, ValueError):
                raw_blen = 0
            # Cap physical buffer allocation on out-of-range scalar guard tests (e.g. n = INT32_MAX) to avoid OOM
            if has_scalar_guard_violation and raw_blen > 65536:
                blen = 65536
            else:
                blen = max(0, raw_blen)
            nbytes = blen * elem_size
            if p.direction in ("in", "inout"):
                b_info = inputs.get(p.name, {"len": 0, "b64": ""})
                payload = base64.b64decode(b_info["b64"]) if b_info.get("b64") else b""
                if len(payload) < nbytes:
                    payload = payload + b"\x00" * (nbytes - len(payload))
                else:
                    payload = payload[:nbytes]
            else:
                payload = bytes([OUT_SCRUB_BYTE]) * nbytes

            full_raw = PRE_CANARY + payload + POST_CANARY
            alloc_size = len(full_raw) + 64 + elem_size
            cbuf = ctypes.create_string_buffer(alloc_size)
            raw_addr = ctypes.addressof(cbuf)
            aligned64 = (raw_addr + CANARY_BYTES + 63) & ~63
            target_addr = (aligned64 + elem_size) if misalign else aligned64
            data_offset = int(target_addr - raw_addr)
            ctypes.memmove(raw_addr + data_offset - CANARY_BYTES, full_raw, len(full_raw))
            self.keepalive.append(cbuf)
            ptr = ctypes.cast(ctypes.c_void_p(target_addr), ctypes.POINTER(ct))
            self.call_args.append(ptr)

            if p.direction in ("out", "inout"):
                self.out_buffers.append((p, cbuf, blen, data_offset))
                if self.hot_sink_byte is None and nbytes > 0:
                    self.hot_sink_byte = ctypes.c_ubyte.from_buffer(cbuf, data_offset)
                if p.direction == "inout" and nbytes > 0:
                    self._inout_buf_snapshots.append((p.name, cbuf, data_offset, payload))
                    self.has_inout = True
                elif p.direction == "out" and nbytes > 0:
                    self._pure_out_buffers.append((p.name, cbuf, data_offset, nbytes))
            else:
                self.in_buffers_canary.append((p, cbuf, blen, data_offset, payload))

    def reset_inout(self) -> None:
        """Restore initial snapshots for all `inout` scalars and buffers before re-invocation."""
        for _, box, init_val in self._inout_scalar_snapshots:
            box.value = init_val
        for _, cbuf, data_offset, payload in self._inout_buf_snapshots:
            ctypes.memmove(ctypes.addressof(cbuf) + data_offset, payload, len(payload))

    def scrub_pure_outputs(self) -> None:
        """Poison `direction == 'out'` scalars/buffers before non-timed verification calls so stale outputs cannot pass.

        On alternating calls with multi-byte `out` buffers, preserves the leading bytes while poisoning the
        trailing half so a defective kernel that short-circuits on `if (out[0] == expected[0]) return 0;` is caught.
        """
        stage = self._out_scrub_stage
        self._out_scrub_stage = stage + 1
        partial = False
        for _, box, sentinel in self._pure_out_scalars:
            box.value = sentinel
        for _, cbuf, data_offset, nbytes in self._pure_out_buffers:
            base_addr = ctypes.addressof(cbuf) + data_offset
            if (stage % 2 == 1) and nbytes >= 8:
                half = nbytes // 2
                ctypes.memset(base_addr + half, OUT_SCRUB_BYTE, nbytes - half)
                partial = True
            else:
                ctypes.memset(base_addr, OUT_SCRUB_BYTE, nbytes)
        self._last_scrub_was_full = not partial

    def _check_all_canaries(self) -> str | None:
        for p, cbuf, blen, data_offset in self.out_buffers:
            elem_size = DTYPE_INFO[p.dtype]["size"]
            nbytes = blen * elem_size
            base_addr = ctypes.addressof(cbuf)
            if ctypes.string_at(base_addr + data_offset - CANARY_BYTES, CANARY_BYTES) != PRE_CANARY:
                return f"Buffer `{p.name}` underflow (wrote before index 0)!"
            if ctypes.string_at(base_addr + data_offset + nbytes, CANARY_BYTES) != POST_CANARY:
                return f"Buffer `{p.name}` overflow (wrote past index {blen - 1})!"

        for p, cbuf, blen, data_offset, orig_payload in self.in_buffers_canary:
            elem_size = DTYPE_INFO[p.dtype]["size"]
            nbytes = blen * elem_size
            base_addr = ctypes.addressof(cbuf)
            if ctypes.string_at(base_addr + data_offset - CANARY_BYTES, CANARY_BYTES) != PRE_CANARY:
                return f"Buffer `{p.name}` underflow (wrote before index 0)!"
            if ctypes.string_at(base_addr + data_offset + nbytes, CANARY_BYTES) != POST_CANARY:
                return f"Buffer `{p.name}` overflow (wrote past index {blen - 1})!"
            if nbytes > 0 and ctypes.string_at(base_addr + data_offset, nbytes) != orig_payload:
                return f"Read-only `const` input buffer `{p.name}` was illegally mutated in-place!"
        return None

    def _check_deopt_no_mutation(self) -> str | None:
        """Verify the zero-side-effect DEOPT contract: returning non-zero `rc` MUST NOT mutate `inout` or `out`."""
        for name, box, init_val in self._inout_scalar_snapshots:
            if box.value != init_val:
                return f"`inout` scalar `{name}` was mutated ({init_val} -> {box.value}) before returning DEOPT!"
        for name, cbuf, data_offset, orig_payload in self._inout_buf_snapshots:
            if ctypes.string_at(ctypes.addressof(cbuf) + data_offset, len(orig_payload)) != orig_payload:
                return f"`inout` buffer `{name}` was mutated in-place before returning DEOPT!"
        for name, box, sentinel in self._pure_out_scalars:
            if box.value != sentinel:
                return f"`out` scalar `{name}` was written ({box.value}) before returning DEOPT!"
        for name, cbuf, data_offset, nbytes in self._pure_out_buffers:
            base_addr = ctypes.addressof(cbuf) + data_offset
            if self._last_scrub_was_full or nbytes < 8:
                expected_scrub = bytes([OUT_SCRUB_BYTE]) * nbytes
                if ctypes.string_at(base_addr, nbytes) != expected_scrub:
                    return f"`out` buffer `{name}` was partially written before returning DEOPT!"
            else:
                half = nbytes // 2
                expected_tail = bytes([OUT_SCRUB_BYTE]) * (nbytes - half)
                if ctypes.string_at(base_addr + half, nbytes - half) != expected_tail:
                    return f"`out` buffer `{name}` trailing region was partially written before returning DEOPT!"
        return None

    def harvest_outputs(
        self,
        *,
        rc: int = 0,
        check_canaries: bool = True,
        check_deopt_immutability: bool = True,
    ) -> dict[str, Any]:
        """Inspect pre/post memory canaries and decode current output scalars/buffers without re-invoking."""
        out: dict[str, Any] = {}
        if check_canaries:
            corrupted = self._check_all_canaries()
            if corrupted is not None:
                out["__canary_corrupted__"] = corrupted
                return out
        if rc != 0:
            if check_canaries and check_deopt_immutability:
                deopt_mut = self._check_deopt_no_mutation()
                if deopt_mut is not None:
                    out["__deopt_mutated__"] = deopt_mut
            return out

        for p, box in self.out_scalars:
            out[p.name] = float(box.value) if DTYPE_INFO[p.dtype]["is_float"] else int(box.value)

        for p, cbuf, blen, data_offset in self.out_buffers:
            elem_size = DTYPE_INFO[p.dtype]["size"]
            nbytes = blen * elem_size
            slice_bytes = ctypes.string_at(ctypes.addressof(cbuf) + data_offset, nbytes)
            out[p.name] = {"len": blen, "b64": base64.b64encode(slice_bytes).decode("ascii")}

        return out

    def invoke(
        self,
        fn: Any,
        check_canaries: bool = True,
        *,
        check_deopt_immutability: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        if self.has_inout:
            self.reset_inout()
        if self._pure_out_scalars or self._pure_out_buffers:
            self.scrub_pure_outputs()
        rc = int(fn(*self.call_args))
        return rc, self.harvest_outputs(
            rc=rc,
            check_canaries=check_canaries,
            check_deopt_immutability=check_deopt_immutability,
        )
