"""Universal Schema-Driven Auto-Fuzzer, Canary-Guarded Buffer Marshaler & Guard Generator."""

from __future__ import annotations

import base64
import ctypes
import math
import random
from typing import Any

from .float_metrics import decode_typed_array, encode_typed_array
from .ir_contract import DTYPE_INFO, GenericKernelSpec, ParamSpec, eval_len_expr

CANARY_BYTES = 64
PRE_CANARY = b"\xA5" * CANARY_BYTES
POST_CANARY = b"\x5A" * CANARY_BYTES


def generate_typed_values(dtype: str, length: int, pattern: str, rng: random.Random) -> list[int | float]:
    """Generate rich domain-independent test vectors for any scalar/buffer dtype."""
    if length <= 0:
        return []
    info = DTYPE_INFO[dtype]
    if info["is_float"]:
        if pattern == "zeros":
            return [0.0] * length
        if pattern == "impulse":
            arr = [0.0] * length
            arr[0] = 1.0
            if length > 1:
                arr[-1] = -1.0
            return arr
        if pattern == "fullscale_step":
            return [1.0 if (i % 2 == 0) else -1.0 for i in range(length)]
        if pattern == "subnormal":
            tiny = 1e-38 if dtype == "f32" else 1e-308
            return [tiny * (1.0 if i % 2 == 0 else -1.0) for i in range(length)]
        if pattern == "harmonic":
            # Realistic vocal/audio multi-harmonic waveform + gentle noise
            out = []
            for i in range(length):
                t = i / 44100.0
                v = (
                    0.45 * math.sin(2.0 * math.pi * 220.0 * t)
                    + 0.25 * math.sin(2.0 * math.pi * 440.0 * t + 0.4)
                    + 0.15 * math.sin(2.0 * math.pi * 880.0 * t + 1.1)
                    + 0.05 * rng.uniform(-1.0, 1.0)
                )
                out.append(v)
            return out
        return [rng.uniform(-1.0, 1.0) for _ in range(length)]

    # Integer dtypes
    bits = info["size"] * 8
    signed = info["is_signed"]
    lo = -(1 << (bits - 1)) if signed else 0
    hi = ((1 << (bits - 1)) - 1) if signed else ((1 << bits) - 1)
    if pattern == "zeros":
        return [0] * length
    if pattern == "extremes":
        vals = [0, 1, lo, hi] + ([hi // 2, -1] if signed else [hi // 2, 0x80 & hi])
        return [vals[i % len(vals)] for i in range(length)]
    return [rng.randint(max(lo, -10000), min(hi, 10000)) for _ in range(length)]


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
                    inputs[p.name] = {"len": len(val), "b64": encode_typed_array(val, p.dtype)}
                elif isinstance(val, str):
                    # Named generator pattern
                    arr = generate_typed_values(p.dtype, blen, val, rng)
                    inputs[p.name] = {"len": blen, "b64": encode_typed_array(arr, p.dtype)}
                else:
                    raise ValueError(f"Unsupported recipe value for buffer {p.name}")
            else:
                pat = pattern_map.get(p.name, "harmonic" if DTYPE_INFO[p.dtype]["is_float"] else "random")
                arr = generate_typed_values(p.dtype, blen, pat, rng)
                inputs[p.name] = {"len": blen, "b64": encode_typed_array(arr, p.dtype)}

    return inputs


def build_auto_seed_cases(spec: GenericKernelSpec) -> list[tuple[str, str, dict[str, Any]]]:
    """Synthesize comprehensive edge-case inputs automatically from `spec.params`."""
    cases: list[tuple[str, str, dict[str, Any]]] = []
    # Identify primary length parameter (if any)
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
            # Keep secondary length/coeff params small if present
            for other in len_params[1:]:
                if other.name in rec:
                    rec[other.name] = min(int(rec[other.name]), 33)
            # Clear explicit list overrides so buffers regenerate to length `el`
            for p in spec.params:
                if p.kind == "buffer" and isinstance(rec.get(p.name), (list, dict)):
                    del rec[p.name]
            inp = materialize_workload(spec, rec, seed=1000 + idx)
            cases.append((f"auto_len_{el}", f"Auto SIMD tail/edge length {lp.name}={el}", inp))

    # 2. Signal/numeric pathology patterns (silence, impulse, fullscale, subnormal, extremes)
    patterns = (
        ["zeros", "impulse", "fullscale_step", "subnormal", "harmonic"]
        if spec.has_float_params()
        else ["zeros", "extremes", "random"]
    )
    for pidx, pat in enumerate(patterns):
        rec = dict(base_recipe)
        for lp in len_params:
            rec[lp.name] = min(int(rec.get(lp.name, 65)), 129)
        for p in spec.params:
            if p.kind == "buffer" and p.direction in ("in", "inout"):
                if p.role != "coeff":  # preserve fixed filter coefficients if marked coeff
                    rec[p.name] = pat
        inp = materialize_workload(spec, rec, seed=2000 + pidx)
        cases.append((f"auto_pat_{pat}", f"Auto numeric pathology pattern={pat}", inp))

    return cases


def build_auto_guard_cases(spec: GenericKernelSpec) -> list[tuple[str, dict[str, Any]]]:
    """Auto-generate out-of-contract inputs that MUST return rc=-1 (DEOPT_FALLBACK)."""
    valid_rec = dict(spec.primary_workload)
    for p in spec.params:
        if p.kind == "scalar" and p.direction == "in" and p.role == "length":
            valid_rec[p.name] = max(1, min(int(valid_rec.get(p.name, 16)), 16))
        if p.kind == "buffer" and isinstance(valid_rec.get(p.name), (list, dict)):
            del valid_rec[p.name]
    base = materialize_workload(spec, valid_rec, seed=999)

    guards: list[tuple[str, dict[str, Any]]] = []
    for p in spec.params:
        if p.kind == "scalar" and p.direction == "in":
            if p.min_val is not None:
                bad = dict(base)
                bad[p.name] = (p.min_val - 1) if not DTYPE_INFO[p.dtype]["is_float"] else (p.min_val - 1.0)
                guards.append((f"{p.name}<min({p.min_val})", bad))
            if p.max_val is not None:
                bad = dict(base)
                bad[p.name] = (p.max_val + 1) if not DTYPE_INFO[p.dtype]["is_float"] else (p.max_val + 1.0)
                guards.append((f"{p.name}>max({p.max_val})", bad))
        elif p.kind == "buffer" and p.direction in ("in", "out", "inout"):
            bad = dict(base)
            bad[f"__null_{p.name}__"] = True
            guards.append((f"NULL {p.name}", bad))
        elif p.kind == "scalar" and p.direction in ("out", "inout"):
            bad = dict(base)
            bad[f"__null_{p.name}__"] = True
            guards.append((f"NULL {p.name}", bad))
    return guards


class CanaryBufferPool:
    """Pre-allocated ctypes buffers with 64-byte pre/post canaries for OOB write detection."""

    def __init__(self, spec: GenericKernelSpec, inputs: dict[str, Any]):
        self.spec = spec
        self.scalars: dict[str, Any] = {}
        self.keepalive: list[Any] = []
        self.call_args: list[Any] = []
        self.out_scalars: list[tuple[ParamSpec, Any]] = []
        self.out_buffers: list[tuple[ParamSpec, Any, int]] = []  # (param, raw_buf, n_elems)
        self.in_buffers_canary: list[tuple[ParamSpec, Any, int]] = []

        for p in spec.params:
            if p.kind == "scalar" and p.direction == "in":
                self.scalars[p.name] = inputs[p.name]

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
                        init = inputs.get(p.name, 0) if p.direction == "inout" else 0
                        box = ct(float(init) if DTYPE_INFO[p.dtype]["is_float"] else int(init))
                        self.keepalive.append(box)
                        self.call_args.append(ctypes.byref(box))
                        self.out_scalars.append((p, box))
                continue

            # Buffer parameter
            if force_null:
                self.call_args.append(ctypes.POINTER(ct)())
                continue

            blen = max(0, eval_len_expr(p.len_expr or "0", self.scalars))
            nbytes = blen * elem_size
            if p.direction in ("in", "inout"):
                b_info = inputs.get(p.name, {"len": 0, "b64": ""})
                payload = base64.b64decode(b_info["b64"]) if b_info.get("b64") else b""
                if len(payload) < nbytes:
                    payload = payload + b"\x00" * (nbytes - len(payload))
                else:
                    payload = payload[:nbytes]
            else:
                payload = b"\x00" * nbytes

            full_raw = PRE_CANARY + payload + POST_CANARY
            cbuf = ctypes.create_string_buffer(full_raw, len(full_raw))
            self.keepalive.append(cbuf)
            base_addr = ctypes.addressof(cbuf) + CANARY_BYTES
            ptr = ctypes.cast(ctypes.c_void_p(base_addr), ctypes.POINTER(ct))
            self.call_args.append(ptr)

            if p.direction in ("out", "inout"):
                self.out_buffers.append((p, cbuf, blen))
            else:
                self.in_buffers_canary.append((p, cbuf, blen))

    def invoke(self, fn: Any, check_canaries: bool = True) -> tuple[int, dict[str, Any]]:
        rc = int(fn(*self.call_args))
        out: dict[str, Any] = {}
        if rc != 0:
            return rc, out

        if check_canaries:
            for p, cbuf, blen in self.out_buffers + self.in_buffers_canary:
                elem_size = DTYPE_INFO[p.dtype]["size"]
                nbytes = blen * elem_size
                raw = cbuf.raw
                if raw[:CANARY_BYTES] != PRE_CANARY:
                    out["__canary_corrupted__"] = f"Buffer `{p.name}` underflow (wrote before index 0)!"
                    return rc, out
                if raw[CANARY_BYTES + nbytes : CANARY_BYTES + nbytes + CANARY_BYTES] != POST_CANARY:
                    out["__canary_corrupted__"] = f"Buffer `{p.name}` overflow (wrote past index {blen - 1})!"
                    return rc, out

        for p, box in self.out_scalars:
            out[p.name] = float(box.value) if DTYPE_INFO[p.dtype]["is_float"] else int(box.value)

        for p, cbuf, blen in self.out_buffers:
            elem_size = DTYPE_INFO[p.dtype]["size"]
            nbytes = blen * elem_size
            slice_bytes = cbuf.raw[CANARY_BYTES : CANARY_BYTES + nbytes]
            out[p.name] = {"len": blen, "b64": base64.b64encode(slice_bytes).decode("ascii")}

        return rc, out
