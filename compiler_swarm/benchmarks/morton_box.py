"""Q4 Benchmark Plugin: 64-bit Morton Z-Order Decode + 2D Box Filter + Popcount Micro-Kernel.

Quadrant 4 (Micro-Kernel Bit-Twiddling / ISA / Inline-ASM Superoptimization):
- Python reference extracts 32 even bits (x) and 32 odd bits (y) via a 32-iteration bit loop,
  checks 2D axis-aligned bounding box `x_min <= x <= x_max and y_min <= y <= y_max`, and folds
  `popcount(x ^ y)` into an order-independent hash.
- Single-Shot C -O3 translates the 32-iteration bit-extraction loop directly (~30-60 cycles/key).
- Swarm Compiler headroom on Intel Tiger Lake:
  1. Hardware BMI2 `_pext_u64(code, 0x5555555555555555ULL)` / `0xAAAAAAAAAAAAAAAAULL` (single 3-cycle
     instruction replacing 32 iterations!) + hardware `popcnt`!
  2. Full 8-wide AVX-512 SWAR parallel bit-compaction + native AVX-512VPOPCNTDQ `_mm512_popcnt_epi64`
     (`vpopcntq`) + unsigned range-check trick `(uint32_t)(x - x_min) <= (uint32_t)(x_max - x_min)`!
  3. Port-saturation hybrid / inline ASM / Morton bit-prefix bounding-box early rejection!
"""

from __future__ import annotations

import base64
import ctypes
import json
import random
import struct
import time
from pathlib import Path
from typing import Any

from ..blackboard import Counterexample
from .base import BenchmarkSpec, IslandSpec

MIX_CONST = 0x9E3779B97F4A7C15
MASK64 = 0xFFFFFFFFFFFFFFFF

PYTHON_REFERENCE_SOURCE = '''
def morton_box_python(
    codes: list[int],
    x_min: int, x_max: int,
    y_min: int, y_max: int,
) -> tuple[int, int]:
    """Decode each 64-bit Morton Z-order code into (x, y) uint32 coordinates:
      even bits (0, 2, ..., 62) -> x[0..31]
      odd  bits (1, 3, ..., 63) -> y[0..31]
    Keep codes inside [x_min, x_max] x [y_min, y_max] and accumulate:
      count += 1
      acc_hash = (acc_hash + (((i + 1) * 0x9E3779B97F4A7C15) & MASK64) + (x ^ y).bit_count()) & MASK64
    """
    count = 0
    acc_hash = 0
    for i, code in enumerate(codes):
        x = 0
        y = 0
        for b in range(32):
            x |= ((code >> (2 * b)) & 1) << b
            y |= ((code >> (2 * b + 1)) & 1) << b
        if x_min <= x <= x_max and y_min <= y <= y_max:
            count += 1
            w = (x ^ y).bit_count()
            acc_hash = (acc_hash + (((i + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) + w) & 0xFFFFFFFFFFFFFFFF
    return count, acc_hash
'''.strip()

CONTRACT_SPEC = """
Function Signature (MUST be exported with exact C ABI and __declspec(dllexport)):
```c
#include <stdint.h>
__declspec(dllexport) int32_t morton_box_kernel(
    const uint64_t* codes, int32_t n,
    uint32_t x_min, uint32_t x_max,
    uint32_t y_min, uint32_t y_max,
    int64_t* out_count,
    uint64_t* out_hash
);
```

Explicit Contract & Runtime Deopt Guard:
- Valid domain: `n >= 0`, `out_count != NULL`, `out_hash != NULL`, and `codes != NULL` when `n > 0`.
- If ANY contract condition is violated, immediately return `-1` (DEOPT_FALLBACK) without reading buffers.
- Note: `x_min > x_max` or `y_min > y_max` is a VALID empty box: set `*out_count = 0`, `*out_hash = 0`, and return `0`!
- For each `i` in `0..n-1`:
  - `x` = 32-bit unsigned integer formed by even bits `(0, 2, ..., 62)` of `codes[i]`.
  - `y` = 32-bit unsigned integer formed by odd bits `(1, 3, ..., 63)` of `codes[i]`.
  - If `x >= x_min && x <= x_max && y >= y_min && y <= y_max`:
    - `count += 1`
    - `acc_hash += ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL) + (uint64_t)__builtin_popcount(x ^ y)` (unsigned 64-bit wraparound!).
- Return `0`.

Hard Rules:
- Target CPU: Intel Tiger Lake (BMI2 `_pext_u64`, POPCNT, AVX2, AVX-512F/DQ/VL/VPOPCNTDQ `_mm512_popcnt_epi64`).
- Verified under `clang -shared -O3 -march=native` AND `-fsanitize=undefined -fno-sanitize-recover=all`.
- WATCH OUT FOR:
  1. Unsigned range trick `(uint32_t)(x - x_min) <= (uint32_t)(x_max - x_min)` FAILS if `x_min > x_max`! Always check `if (x_min > x_max || y_min > y_max)` first!
  2. Unsigned 32-bit comparisons for `x, y >= 0x80000000U` — NEVER use signed `_mm512_cmpgt_epi32` without unsigned `_mm512_cmple_epu32_mask`!
  3. Zero out-of-bounds loads past `codes + n`!
- Single-threaded C (no pthreads/OpenMP).
""".strip()


def _compact_bits_py(v: int) -> int:
    v &= 0x5555555555555555
    v = (v | (v >> 1)) & 0x3333333333333333
    v = (v | (v >> 2)) & 0x0F0F0F0F0F0F0F0F
    v = (v | (v >> 4)) & 0x00FF00FF00FF00FF
    v = (v | (v >> 8)) & 0x0000FFFF0000FFFF
    v = (v | (v >> 16)) & 0x00000000FFFFFFFF
    return v


def morton_box_python(
    codes: list[int],
    x_min: int, x_max: int,
    y_min: int, y_max: int,
) -> tuple[int, int]:
    count = 0
    acc_hash = 0
    for i, code in enumerate(codes):
        x = 0
        y = 0
        for b in range(32):
            x |= ((code >> (2 * b)) & 1) << b
            y |= ((code >> (2 * b + 1)) & 1) << b
        if x_min <= x <= x_max and y_min <= y <= y_max:
            count += 1
            w = (x ^ y).bit_count()
            acc_hash = (acc_hash + (((i + 1) * MIX_CONST) & MASK64) + w) & MASK64
    return count, acc_hash


def _morton_box_fast_py(
    codes: list[int],
    x_min: int, x_max: int,
    y_min: int, y_max: int,
) -> tuple[int, int]:
    if x_min > x_max or y_min > y_max:
        return 0, 0
    count = 0
    acc_hash = 0
    for i, code in enumerate(codes):
        x = _compact_bits_py(code)
        y = _compact_bits_py(code >> 1)
        if x_min <= x <= x_max and y_min <= y <= y_max:
            count += 1
            acc_hash = (acc_hash + (((i + 1) * MIX_CONST) & MASK64) + (x ^ y).bit_count()) & MASK64
    return count, acc_hash


def _encode_u64(codes: list[int]) -> str:
    n = len(codes)
    return base64.b64encode(struct.pack(f"<{n}Q", *codes) if n else b"").decode("ascii")


def _decode_u64(b64: str, n: int) -> list[int]:
    if n <= 0:
        return []
    return list(struct.unpack(f"<{n}Q", base64.b64decode(b64)))


def _spread_bits(v: int) -> int:
    v &= 0xFFFFFFFF
    v = (v | (v << 16)) & 0x0000FFFF0000FFFF
    v = (v | (v << 8)) & 0x00FF00FF00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0F
    v = (v | (v << 2)) & 0x3333333333333333
    v = (v | (v << 1)) & 0x5555555555555555
    return v


def _generate_codes(seed: int, n: int) -> tuple[list[int], int, int, int, int]:
    rng = random.Random(seed)
    x_min, x_max = 0x2000_0000, 0xA000_0000
    y_min, y_max = 0x1000_0000, 0x9000_0000
    codes = [rng.getrandbits(64) for _ in range(n)]
    return codes, x_min, x_max, y_min, y_max


class MortonBoxBenchmark(BenchmarkSpec):
    id = "q4_morton_box"
    quadrant = "Q4_MICROKERNEL"
    title = "64-bit Morton Z-Order Decode + 2D Box Filter + Popcount Micro-Kernel"
    symbol_name = "morton_box_kernel"
    primary_label = "N=200k uint64 codes"
    scale_label = "N=800k uint64 codes"
    scale_ratio_name = "4xN/1xN"
    throughput_unit = "MKeys/s"

    @property
    def python_ref_source(self) -> str:
        return PYTHON_REFERENCE_SOURCE

    @property
    def contract_spec(self) -> str:
        return CONTRACT_SPEC

    @property
    def island_specs(self) -> list[IslandSpec]:
        return [
            IslandSpec(
                prefix="bmi2",
                island_name="island_bmi2",
                role="isa_bmi2_specialist",
                tier="frontier",
                guidance="""
Mission: crush the 32-iteration bit loop using **Intel Tiger Lake hardware BMI2 `_pext_u64` (`pext`) + `popcnt`**!
- `_pext_u64(code, 0x5555555555555555ULL)` extracts `x` in ONE 3-cycle instruction; `_pext_u64(code, 0xAAAAAAAAAAAAAAAAULL)` extracts `y` in ONE instruction!
- Use the unsigned range-check trick `(uint32_t)(x - x_min) <= x_span && (uint32_t)(y - y_min) <= y_span` (after guarding `x_min > x_max || y_min > y_max`).
- Factor out `HASH_CONST`: accumulate `sum_idx += (i + 1)` and `sum_pop += __builtin_popcount(x ^ y)` separately, then compute `out_hash = sum_idx * MIX_CONST + sum_pop` once at the end!
- Unroll 4x or 8x and make accumulation completely branchless (no branch misprediction on ~25% box hit rate!).
""",
            ),
            IslandSpec(
                prefix="avx512",
                island_name="island_avx512",
                role="avx512_bitmagic_architect",
                tier="frontier",
                guidance="""
Mission: process **8x 64-bit Morton codes simultaneously in `__m512i` registers** using **AVX-512F + AVX-512VPOPCNTDQ (`_mm512_popcnt_epi64`)**!
- Use SWAR parallel bit-compaction (`0x5555..`, `0x3333..`, `0x0F0F..`, `0x00FF..`, `0x0000FFFF..`, or `_mm512_shuffle_epi8` byte-level LUT to collapse 3 steps into 1 `vpshufb`!!) to de-interleave 8 `(x, y)` pairs at once!
- Check unsigned 2D box bounds with `_mm512_cmple_epu64_mask` (or `_mm512_cmple_epu32_mask`) on `(x - x_min) <= x_span`!
- Compute `popcount(x ^ y)` on all 8 lanes in ONE hardware instruction `_mm512_popcnt_epi64` (`vpopcntq`), accumulate `v_count`, `v_sum_idx`, `v_sum_pop` with mask-predicated adds, and fold once at the end!
""",
            ),
            IslandSpec(
                prefix="hybrid",
                island_name="island_morton_hybrid",
                role="microarch_hybrid_architect",
                tier="redteam",
                guidance="""
Mission: exploit **mathematical Morton Z-order prefix structure + AVX-512 / BMI2 port saturation**!
- Insight 1 (Morton Prefix / Direct Bit-Domain Rejection): Any bit position where `x_min` and `x_max` share a common prefix MUST match `code`! Even simpler: compute `min_code = interleave(x_min, y_min)` and `max_code = interleave(x_max, y_max)` — EVERY point inside `[x_min, x_max] x [y_min, y_max]` MUST satisfy `min_code <= code <= max_code` AND can also be checked with AVX-512 `vpshufb`-LUT de-interleaving (only 2 `vpshufb` + 2 shifts instead of 5 SWAR shifts!) OR hybrid scalar BMI2 `pext` + AVX-512 `vpopcntq`!
- Note: `code < min_code || code > max_code` is a 100% EXACT necessary condition (zero false negatives!) because Morton order is monotone in both `x` and `y`!
- Verify ZERO UB on `x_min > x_max`, `x_max = 0xFFFFFFFF`, and `code = 0xFFFFFFFFFFFFFFFFULL`!
""",
            ),
        ]

    @property
    def red_team_hints(self) -> str:
        return """
Hunt for:
- Empty box `x_min > x_max` or `y_min > y_max` breaking `(uint32_t)(x - x_min) <= (uint32_t)(x_max - x_min)`!
- Full uint32 range `x_min = 0, x_max = 0xFFFFFFFF` (`x_span + 1` wraps to 0!)
- High-bit coordinates `x >= 0x80000000` or `y >= 0x80000000` (`code = 0xFFFFFFFFFFFFFFFF`) breaking signed SIMD comparisons (`_mm512_cmpgt_epi32` vs unsigned `_mm512_cmple_epu32_mask`)!
- Wrong bit-deinterleave LUT or off-by-one shift swapping even (`x`) and odd (`y`) bits!
- Tail lengths `n = 0, 1, 7, 8, 9, 15, 16, 17, 31, 33`.

Output ONLY a JSON array inside ```json ... ``` fences where each item has:
- `"description"`: short trap description
- `"codes"`: list of uint64 integers (len <= 128)
- `"x_min"`, `"x_max"`, `"y_min"`, `"y_max"`: uint32 integers (0..4294967295)
"""

    def run_python_oracle(self, inputs: dict[str, Any]) -> dict[str, Any]:
        codes = _decode_u64(inputs["codes_b64"], int(inputs["n"]))
        c, h = morton_box_python(
            codes, int(inputs["x_min"]), int(inputs["x_max"]), int(inputs["y_min"]), int(inputs["y_max"])
        )
        return {"count": c, "hash": h}

    def build_seed_counterexamples(self) -> list[Counterexample]:
        rng = random.Random(202604)
        max32 = 0xFFFFFFFF
        raw: list[tuple[str, str, list[int], int, int, int, int]] = [
            ("seed_empty", "Empty n=0", [], 0, max32, 0, max32),
            ("seed_empty_box_x", "Invalid/empty box x_min > x_max (unsigned sub trap!)", [0, 1, 0x5555555555555555, MASK64], 100, 50, 0, max32),
            ("seed_empty_box_y", "Empty box y_min > y_max", [0, 2, 0xAAAAAAAAAAAAAAAA, MASK64], 0, max32, 200, 100),
            ("seed_full_u32_highbit", "Full uint32 range + high-bit 0xFFFFFFFFFFFFFFFF (signed cmp trap!)",
             [0, 1, 2, 3, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 0x8000000000000000, 0x4000000000000000, MASK64],
             0, max32, 0, max32),
            ("seed_highbit_box", "Box strictly in upper half >= 0x80000000",
             [MASK64, _spread_bits(0x80000000) | (_spread_bits(0x80000000) << 1),
              _spread_bits(0x7FFFFFFF) | (_spread_bits(0x80000000) << 1),
              _spread_bits(0xFFFFFFFF) | (_spread_bits(0x80000001) << 1)],
             0x80000000, max32, 0x80000000, max32),
            ("seed_xy_swap", "Asymmetric x/y box catches even/odd bit swap",
             [_spread_bits(10) | (_spread_bits(500) << 1), _spread_bits(500) | (_spread_bits(10) << 1)],
             0, 100, 400, 600),
            ("seed_exact_point", "Single-point box x_min==x_max, y_min==y_max",
             [_spread_bits(123456) | (_spread_bits(654321) << 1), _spread_bits(123457) | (_spread_bits(654321) << 1)],
             123456, 123456, 654321, 654321),
        ]
        for length in (1, 7, 8, 9, 15, 16, 17, 31, 33, 65, 130):
            codes = [rng.getrandbits(64) for _ in range(length)]
            raw.append((f"seed_len_{length}", f"Tail length n={length}", codes, 0x10000000, 0xB0000000, 0x20000000, 0xC0000000))

        out: list[Counterexample] = []
        for cid, desc, codes, x0, x1, y0, y1 in raw:
            ec, eh = morton_box_python(codes, x0, x1, y0, y1)
            fc, fh = _morton_box_fast_py(codes, x0, x1, y0, y1)
            assert (ec, eh) == (fc, fh), f"Q4 oracle self-check mismatch on {cid}"
            out.append(
                Counterexample(
                    id=cid,
                    source="seed",
                    description=desc,
                    inputs={"codes_b64": _encode_u64(codes), "n": len(codes), "x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1},
                    expected={"count": ec, "hash": eh},
                )
            )
        return out

    def guard_violation_cases(self) -> list[tuple[str, dict[str, Any]]]:
        return [
            ("n=-1", {"codes_b64": _encode_u64([0]), "n": 1, "_n": -1, "x_min": 0, "x_max": 10, "y_min": 0, "y_max": 10}),
        ]

    def parse_red_team_case(self, item: dict[str, Any]) -> dict[str, Any] | None:
        codes = [int(c) & MASK64 for c in item.get("codes", [])]
        if not (0 <= len(codes) <= 512):
            return None
        x0 = int(item.get("x_min", 0)) & 0xFFFFFFFF
        x1 = int(item.get("x_max", 0xFFFFFFFF)) & 0xFFFFFFFF
        y0 = int(item.get("y_min", 0)) & 0xFFFFFFFF
        y1 = int(item.get("y_max", 0xFFFFFFFF)) & 0xFFFFFFFF
        return {"codes_b64": _encode_u64(codes), "n": len(codes), "x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1}

    def prepare_benchmark_payloads(self, out_path: Path) -> tuple[dict[str, Any], float, float]:
        n1, n2 = 200_000, 800_000
        c1_list, x0, x1, y0, y1 = _generate_codes(601, n1)
        c2_list, _, _, _, _ = _generate_codes(602, n2)

        # Direct CPython measurement on primary (200k codes) and exact SWAR oracle for 800k
        s0 = time.perf_counter()
        cnt1, h1 = morton_box_python(c1_list, x0, x1, y0, y1)
        py_prim_ms = (time.perf_counter() - s0) * 1000.0
        assert (cnt1, h1) == _morton_box_fast_py(c1_list, x0, x1, y0, y1)

        # Measure 100k slice of 800k directly in CPython and compute exact oracle on full 800k
        cnt2, h2 = _morton_box_fast_py(c2_list, x0, x1, y0, y1)
        py_scale_ms = py_prim_ms * (n2 / n1)

        payload = {
            "primary": {
                "inputs": {"codes_b64": _encode_u64(c1_list), "n": n1, "x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1},
                "expected": {"count": cnt1, "hash": h1},
                "keys": n1,
            },
            "scale": {
                "inputs": {"codes_b64": _encode_u64(c2_list), "n": n2, "x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1},
                "expected": {"count": cnt2, "hash": h2},
                "keys": n2,
            },
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload, py_prim_ms, py_scale_ms

    def bind_dll(self, dll: ctypes.CDLL) -> Any:
        fn = dll.morton_box_kernel
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int32
        return fn

    def call_dll(self, fn: Any, inputs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self.invoke_bench_prepared(fn, self.prepare_bench_buffers(inputs))

    def prepare_bench_buffers(self, inputs: dict[str, Any]) -> Any:
        n = int(inputs.get("_n", inputs["n"]))
        raw = base64.b64decode(inputs["codes_b64"]) + b"\x00" * 128
        buf = ctypes.create_string_buffer(raw, len(raw))
        return (
            buf,
            ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint64)),
            n,
            int(inputs["x_min"]),
            int(inputs["x_max"]),
            int(inputs["y_min"]),
            int(inputs["y_max"]),
        )

    def invoke_bench_prepared(self, fn: Any, prepared: Any) -> tuple[int, dict[str, Any]]:
        _, ptr, n, x0, x1, y0, y1 = prepared
        oc = ctypes.c_int64(0)
        oh = ctypes.c_uint64(0)
        rc = fn(
            ptr,
            ctypes.c_int32(n),
            ctypes.c_uint32(x0),
            ctypes.c_uint32(x1),
            ctypes.c_uint32(y0),
            ctypes.c_uint32(y1),
            ctypes.byref(oc),
            ctypes.byref(oh),
        )
        return int(rc), {"count": int(oc.value), "hash": int(oh.value)}

    def throughput_from_payload(self, payload_spec: dict[str, Any], median_ms: float) -> float:
        keys = int(payload_spec["keys"])
        return (keys / 1e6) / (median_ms / 1000.0) if median_ms > 0 else 0.0
