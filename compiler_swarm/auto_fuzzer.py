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
OUT_SCRUB_BYTE = 0x55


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
        if pattern == "monotonic_inc":
            out = []
            cur = 0.0
            for i in range(length):
                if i > 0:
                    cur += rng.uniform(0.05, 1.25)
                out.append(cur)
            return out
        if pattern == "positive":
            return [rng.uniform(0.01, 2.0) for _ in range(length)]
        if pattern == "nonneg":
            return [0.0 if (i % 7 == 0) else rng.uniform(0.0, 2.0) for i in range(length)]
        if pattern == "midi_curve":
            return [
                64.0 + 5.0 * math.sin(2.0 * math.pi * i / max(8, length)) + 0.3 * rng.uniform(-1.0, 1.0)
                for i in range(length)
            ]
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
    if pattern == "monotonic_inc":
        out_i = []
        cur_i = max(0, lo)
        for i in range(length):
            if i > 0:
                cur_i = min(hi, cur_i + rng.randint(1, 8))
            out_i.append(cur_i)
        return out_i
    if pattern in ("positive", "nonneg"):
        start_lo = 1 if pattern == "positive" else 0
        return [rng.randint(start_lo, min(hi, 1024)) for _ in range(length)]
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
                default_pat = (
                    "monotonic_inc"
                    if p.role == "grid_inc"
                    else "positive"
                    if p.role == "positive"
                    else "nonneg"
                    if p.role == "nonneg"
                    else "harmonic"
                    if DTYPE_INFO[p.dtype]["is_float"]
                    else "random"
                )
                pat = pattern_map.get(p.name, default_pat)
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
            # Keep secondary length params small while respecting their min_val
            for other in len_params[1:]:
                if other.name in rec:
                    o_min = int(other.min_val) if other.min_val is not None else 0
                    rec[other.name] = max(o_min, min(int(rec[other.name]), 33))
            # Clear explicit list overrides only for non-structural buffers so buffers regenerate to length `el`
            for p in spec.params:
                if (
                    p.kind == "buffer"
                    and p.role not in ("coeff", "index", "meta")
                    and isinstance(rec.get(p.name), (list, dict))
                ):
                    del rec[p.name]
            inp = materialize_workload(spec, rec, seed=1000 + idx)
            cases.append((f"auto_len_{el}", f"Auto SIMD tail/edge length {lp.name}={el}", inp))

    # 2. Signal/numeric pathology patterns (silence, impulse, fullscale, subnormal, extremes)
    patterns = (
        ["zeros", "impulse", "fullscale_step", "subnormal", "harmonic"]
        if spec.has_float_params()
        else ["zeros", "extremes", "random"]
    )
    structural_roles = {"coeff", "grid_inc", "index", "meta"}
    for pidx, pat in enumerate(patterns):
        rec = dict(base_recipe)
        for lp in len_params:
            o_min = int(lp.min_val) if lp.min_val is not None else 0
            rec[lp.name] = max(o_min, min(int(rec.get(lp.name, 65)), 129))
        for p in spec.params:
            if p.kind == "buffer" and p.direction in ("in", "inout"):
                if p.role not in structural_roles:
                    if p.role == "positive" and pat in ("zeros", "fullscale_step", "impulse"):
                        continue
                    rec[p.name] = pat
                elif p.role == "grid_inc" and isinstance(rec.get(p.name), (list, dict)):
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


def build_auto_guard_cases(spec: GenericKernelSpec) -> list[tuple[str, dict[str, Any]]]:
    """Auto-generate out-of-contract inputs that MUST return rc=-1 (DEOPT_FALLBACK)."""
    valid_rec = dict(spec.primary_workload)
    for p in spec.params:
        if p.kind == "scalar" and p.direction == "in" and p.role == "length":
            p_min = int(p.min_val) if p.min_val is not None else 1
            valid_rec[p.name] = max(max(1, p_min), min(int(valid_rec.get(p.name, 16)), 16))
        if p.kind == "buffer" and p.role not in ("coeff", "index", "meta") and isinstance(valid_rec.get(p.name), (list, dict)):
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
    """Pre-allocated ctypes buffers with 64-byte pre/post canaries for OOB write & alignment detection."""

    def __init__(self, spec: GenericKernelSpec, inputs: dict[str, Any], *, misalign: bool = False):
        self.spec = spec
        self.scalars: dict[str, Any] = {}
        self.keepalive: list[Any] = []
        self.call_args: list[Any] = []
        self.out_scalars: list[tuple[ParamSpec, Any]] = []
        self.out_buffers: list[tuple[ParamSpec, Any, int, int]] = []  # (param, raw_buf, n_elems, data_offset)
        self.in_buffers_canary: list[tuple[ParamSpec, Any, int, int, bytes]] = []
        self._pure_out_scalars: list[tuple[Any, Any]] = []
        self._pure_out_buffers: list[tuple[Any, int, int]] = []  # (cbuf, data_offset, nbytes)
        self._inout_scalar_snapshots: list[tuple[Any, Any]] = []
        self._inout_buf_snapshots: list[tuple[Any, int, bytes]] = []
        self.has_inout: bool = False
        self.hot_sink_byte: Any = None
        self.hot_bad_rc: int = 0
        self.hot_bad_rc_count: int = 0
        self._out_scrub_stage: int = 0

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
                        is_fp = DTYPE_INFO[p.dtype]["is_float"]
                        if p.direction == "inout":
                            init = inputs.get(p.name, 0)
                            init_cast = float(init) if is_fp else int(init)
                        else:
                            init_cast = -12345.5 if is_fp else (0x55 if not DTYPE_INFO[p.dtype]["is_signed"] else -85)
                        box = ct(init_cast)
                        self.keepalive.append(box)
                        self.call_args.append(ctypes.byref(box))
                        self.out_scalars.append((p, box))
                        if p.direction == "inout":
                            self._inout_scalar_snapshots.append((box, init_cast))
                            self.has_inout = True
                        else:
                            self._pure_out_scalars.append((box, init_cast))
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
                    self._inout_buf_snapshots.append((cbuf, data_offset, payload))
                    self.has_inout = True
                elif p.direction == "out" and nbytes > 0:
                    self._pure_out_buffers.append((cbuf, data_offset, nbytes))
            else:
                self.in_buffers_canary.append((p, cbuf, blen, data_offset, payload))

    def reset_inout(self) -> None:
        """Restore initial snapshots for all `inout` scalars and buffers before re-invocation."""
        for box, init_val in self._inout_scalar_snapshots:
            box.value = init_val
        for cbuf, data_offset, payload in self._inout_buf_snapshots:
            ctypes.memmove(ctypes.addressof(cbuf) + data_offset, payload, len(payload))

    def scrub_pure_outputs(self) -> None:
        """Poison `direction == 'out'` scalars/buffers before non-timed verification calls so stale outputs cannot pass.

        On alternating calls with multi-byte `out` buffers, preserves the leading bytes while poisoning the
        trailing half so a defective kernel that short-circuits on `if (out[0] == expected[0]) return 0;` is caught.
        """
        stage = self._out_scrub_stage
        self._out_scrub_stage = stage + 1
        for box, sentinel in self._pure_out_scalars:
            box.value = sentinel
        for cbuf, data_offset, nbytes in self._pure_out_buffers:
            base_addr = ctypes.addressof(cbuf) + data_offset
            if (stage % 2 == 1) and nbytes >= 8:
                half = nbytes // 2
                ctypes.memset(base_addr + half, OUT_SCRUB_BYTE, nbytes - half)
            else:
                ctypes.memset(base_addr, OUT_SCRUB_BYTE, nbytes)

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

    def harvest_outputs(self, *, rc: int = 0, check_canaries: bool = True) -> dict[str, Any]:
        """Inspect pre/post memory canaries and decode current output scalars/buffers without re-invoking."""
        out: dict[str, Any] = {}
        if check_canaries:
            corrupted = self._check_all_canaries()
            if corrupted is not None:
                out["__canary_corrupted__"] = corrupted
                return out
        if rc != 0:
            return out

        for p, box in self.out_scalars:
            out[p.name] = float(box.value) if DTYPE_INFO[p.dtype]["is_float"] else int(box.value)

        for p, cbuf, blen, data_offset in self.out_buffers:
            elem_size = DTYPE_INFO[p.dtype]["size"]
            nbytes = blen * elem_size
            slice_bytes = ctypes.string_at(ctypes.addressof(cbuf) + data_offset, nbytes)
            out[p.name] = {"len": blen, "b64": base64.b64encode(slice_bytes).decode("ascii")}

        return out

    def invoke(self, fn: Any, check_canaries: bool = True) -> tuple[int, dict[str, Any]]:
        if self.has_inout:
            self.reset_inout()
        if self._pure_out_scalars or self._pure_out_buffers:
            self.scrub_pure_outputs()
        rc = int(fn(*self.call_args))
        return rc, self.harvest_outputs(rc=rc, check_canaries=check_canaries)
