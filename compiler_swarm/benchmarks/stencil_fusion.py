"""Q2 Benchmark Plugin: Multi-Stage AoS RGB8 -> Luma -> 3x3 Sobel -> Threshold Fusion.

Quadrant 2 (Memory Layout & Explicit SIMD Fusion):
- Python reference executes 3 clean separate passes over an interleaved RGB8 image (AoS):
  Pass 1: Allocate gray[H*W] and compute Y = (77*R + 150*G + 29*B) >> 8.
  Pass 2: Compute 3x3 Sobel gradient magnitude |gx| + |gy| on interior pixels.
  Pass 3: Count pixels with mag >= thresh and accumulate spatial hash.
- Single-Shot C -O3 typically allocates a full gray[H*W] buffer and runs 3 scalar/partially-vectorized
  passes, bottlenecked by RGB stride-3 loads and L2/L3 cache traffic.
- Swarm Compiler headroom:
  1. 3-Row Rolling Ring Buffer Fusion (eliminates full-frame allocation -> stays 100% in L1D!).
  2. Explicit AVX-512BW / AVX2 RGB8 de-interleaving (`vpermb` / `vpshufb`) + 16-bit vectorized Sobel!
  3. Vertical Strip Cache Tiling + branchless masked accumulation!
"""

from __future__ import annotations

import ctypes
import json
import random
import time
from pathlib import Path
from typing import Any

from ..blackboard import Counterexample, Telemetry
from .base import BenchmarkSpec, IslandSpec

MIX_CONST = 0x9E3779B97F4A7C15
MASK64 = 0xFFFFFFFFFFFFFFFF

PYTHON_REFERENCE_SOURCE = '''
def stencil_fusion_python(rgb: bytes, width: int, height: int, thresh: int) -> tuple[int, int]:
    """3-stage image pipeline:
    Pass 1: Interleaved RGB8 (AoS) -> uint8 luma: Y = (77*R + 150*G + 29*B) >> 8
    Pass 2: 3x3 Sobel gradient magnitude on interior pixels (1..H-2, 1..W-2):
            gx = -g[y-1,x-1] + g[y-1,x+1] - 2*g[y,x-1] + 2*g[y,x+1] - g[y+1,x-1] + g[y+1,x+1]
            gy = -g[y-1,x-1] - 2*g[y-1,x] - g[y-1,x+1] + g[y+1,x-1] + 2*g[y+1,x] + g[y+1,x+1]
            mag = abs(gx) + abs(gy)
    Pass 3: Count interior pixels with mag >= thresh and sum order-independent hash:
            acc_hash = (acc_hash + ((((y * width + x + 1) * 0x9E3779B97F4A7C15) & MASK64) ^ mag)) & MASK64
    """
    if width < 3 or height < 3:
        return 0, 0
    total = width * height
    gray = [0] * total
    for i in range(total):
        p = i * 3
        gray[i] = (77 * rgb[p] + 150 * rgb[p + 1] + 29 * rgb[p + 2]) >> 8

    count = 0
    acc_hash = 0
    for y in range(1, height - 1):
        row_u = (y - 1) * width
        row_c = y * width
        row_d = (y + 1) * width
        for x in range(1, width - 1):
            ul = gray[row_u + x - 1]
            uc = gray[row_u + x]
            ur = gray[row_u + x + 1]
            cl = gray[row_c + x - 1]
            cr = gray[row_c + x + 1]
            dl = gray[row_d + x - 1]
            dc = gray[row_d + x]
            dr = gray[row_d + x + 1]
            gx = -ul + ur - 2 * cl + 2 * cr - dl + dr
            gy = -ul - 2 * uc - ur + dl + 2 * dc + dr
            mag = (gx if gx >= 0 else -gx) + (gy if gy >= 0 else -gy)
            if mag >= thresh:
                count += 1
                pixel_tag = ((row_c + x + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                acc_hash = (acc_hash + (pixel_tag ^ mag)) & 0xFFFFFFFFFFFFFFFF
    return count, acc_hash
'''.strip()

CONTRACT_SPEC = """
Function Signature (MUST be exported with exact C ABI and __declspec(dllexport)):
```c
#include <stdint.h>
__declspec(dllexport) int32_t stencil_fusion_kernel(
    const uint8_t* rgb, int32_t width, int32_t height,
    int32_t thresh,
    int64_t* out_count,
    uint64_t* out_hash
);
```

Explicit Contract & Runtime Deopt Guard:
- Valid domain: `0 <= width <= 8192`, `0 <= height <= 8192`, `thresh >= 0`, `out_count != NULL`, `out_hash != NULL`, and `rgb != NULL` when `width > 0 && height > 0`.
- If ANY contract condition is violated, immediately return `-1` (DEOPT_FALLBACK) without reading buffers.
- If `width < 3 || height < 3`, set `*out_count = 0`, `*out_hash = 0`, and return `0`.
- Input `rgb` has `3 * width * height` bytes in interleaved `[R, G, B, ...]` order.
- Exact integer luma: `Y = (uint8_t)((77U * R + 150U * G + 29U * B) >> 8)` (WATCH OUT: max sum is `256 * 255 = 65280`, which overflows SIGNED `int16_t`! Use `uint16_t` or `int32_t`!).
- Exact Sobel magnitude `mag = abs(gx) + abs(gy)` on every interior pixel `(x in 1..width-2, y in 1..height-2)`.
- When `mag >= thresh`: increment `*out_count` and add `(((uint64_t)(y * width + x + 1) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)mag)` to `*out_hash` (unsigned 64-bit wraparound).
- Return `0`.

Hard Rules:
- Target CPU: Intel Tiger Lake (AVX2, AVX-512F/BW/VL/DQ/VBMI).
- Verified with `clang -shared -O3 -march=native` AND `-fsanitize=undefined -fno-sanitize-recover=all`.
- ZERO out-of-bounds SIMD loads past `rgb + 3 * width * height` (watch the last 64 bytes of the final row!).
- Single-threaded C (no pthreads/OpenMP).
""".strip()


def stencil_fusion_python(rgb: bytes, width: int, height: int, thresh: int) -> tuple[int, int]:
    if width < 3 or height < 3:
        return 0, 0
    total = width * height
    gray = bytearray(total)
    for i in range(total):
        p = i * 3
        gray[i] = (77 * rgb[p] + 150 * rgb[p + 1] + 29 * rgb[p + 2]) >> 8

    count = 0
    acc_hash = 0
    for y in range(1, height - 1):
        row_u = (y - 1) * width
        row_c = y * width
        row_d = (y + 1) * width
        for x in range(1, width - 1):
            ul = gray[row_u + x - 1]
            uc = gray[row_u + x]
            ur = gray[row_u + x + 1]
            cl = gray[row_c + x - 1]
            cr = gray[row_c + x + 1]
            dl = gray[row_d + x - 1]
            dc = gray[row_d + x]
            dr = gray[row_d + x + 1]
            gx = -ul + ur - 2 * cl + 2 * cr - dl + dr
            gy = -ul - 2 * uc - ur + dl + 2 * dc + dr
            mag = (gx if gx >= 0 else -gx) + (gy if gy >= 0 else -gy)
            if mag >= thresh:
                count += 1
                pixel_tag = ((row_c + x + 1) * MIX_CONST) & MASK64
                acc_hash = (acc_hash + (pixel_tag ^ mag)) & MASK64
    return count, acc_hash


def _generate_image(seed: int, w: int, h: int) -> bytes:
    rng = random.Random(seed)
    # Create smooth background with sharp geometric edges so ~15-25% pixels trigger Sobel threshold
    buf = bytearray(w * h * 3)
    block = 16
    for y in range(h):
        by = y // block
        row_off = y * w * 3
        for x in range(w):
            bx = x // block
            base = ((bx * 53 + by * 97) & 0xFF)
            noise = rng.randrange(12)
            p = row_off + x * 3
            buf[p] = (base + noise) & 0xFF
            buf[p + 1] = ((base ^ 0x5A) + noise) & 0xFF
            buf[p + 2] = ((base + 80) + noise) & 0xFF
    return bytes(buf)


class StencilFusionBenchmark(BenchmarkSpec):
    id = "q2_stencil_fusion"
    quadrant = "Q2_SIMD_MEMORY"
    title = "3-Stage AoS RGB8 -> Luma -> 3x3 Sobel -> Threshold Fusion"
    symbol_name = "stencil_fusion_kernel"
    primary_label = "512x256 RGB8 (393 KB)"
    scale_label = "1024x512 RGB8 (1.5 MB)"
    scale_ratio_name = "4xPix/1xPix"
    throughput_unit = "MPix/s"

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
                prefix="fusion",
                island_name="island_fusion",
                role="memory_fusion_architect",
                tier="frontier",
                guidance="""
Mission: fuse all 3 passes into a single streaming pass with a **3-row rolling ring buffer** (stack-allocated `uint8_t rows[3][8192 + 64]` or compact L1-resident buffer) so ZERO full-frame allocation happens!
- Precompute row 0 and row 1 luma; for each `y = 1..H-2`, compute row `y+1` luma on the fly and immediately compute Sobel + threshold on row `y`.
- Keep exact `uint16_t` arithmetic for `(77*R + 150*G + 29*B) >> 8` (never overflow signed `int16_t`!).
- Use unsigned arithmetic + branchless or `__builtin_expect` masked accumulation.
""",
            ),
            IslandSpec(
                prefix="simd",
                island_name="island_simd",
                role="avx512_simd_architect",
                tier="frontier",
                guidance="""
Mission: vectorize BOTH AoS RGB8->Luma de-interleaving AND 3x3 Sobel using **Intel Tiger Lake AVX-512BW / AVX-512VBMI (`_mm512_permutexvar_epi8` / `vpermb`)**!
- Load 48 RGB bytes (= 16 pixels) or 96/192 RGB bytes (= 32/64 pixels) at a time, de-interleave R, G, B planes in registers with `vpermb` / `vpshufb`, compute exact luma `(77*R + 150*G + 29*B) >> 8` in `uint16_t` (`_mm512_mullo_epi16` + `_mm512_srli_epi16`, carefully avoiding signed overflow!), and run 32-wide 16-bit AVX-512 Sobel (`_mm512_sub_epi16`, `_mm512_add_epi16`, `_mm512_abs_epi16`, `_mm512_cmpge_epi16_mask`)!
- Watch the tail of the VERY LAST row so SIMD loads NEVER read past `rgb + 3 * width * height`!
""",
            ),
            IslandSpec(
                prefix="tiled",
                island_name="island_tiled",
                role="cache_tiling_architect",
                tier="redteam",
                guidance="""
Mission: combine **vertical strip cache tiling** (e.g. 128- or 256-pixel wide strips with 1-pixel horizontal halo) + **3-row L1 ring buffer** + **AVX2/AVX-512 vectorized RGB->Luma & Sobel**!
- Vertical strip tiling guarantees the 3 rolling rows fit in ~768 bytes of L1D even when `width == 8192`!
- Avoid all signed 16-bit overflow on RGB=(255,255,255) (`65280`) by using `_mm256_maddubs_epi16` carefully or `uint16_t` / `int32_t` widening, and verify exact match with `(77*R + 150*G + 29*B) >> 8`!
""",
            ),
        ]

    @property
    def red_team_hints(self) -> str:
        return """
Hunt for:
- Signed 16-bit overflow in luma: RGB=(255,255,255) gives `77*255+150*255+29*255 = 65280 > 32767`! Also `_mm256_maddubs_epi16` saturates signed int16 if weights exceed 127 (`150` as signed int8 is `-106`!! HUGE SIMD trap!).
- Out-of-bounds SIMD load past `3 * width * height` on the final row!
- Degenerate dimensions: `width < 3`, `height < 3`, `width = 3, 4, 17, 33, 65` (non-multiple of SIMD vector width).
- Extreme Sobel values: alternating 0 and 255 checkerboard giving `mag = 2040`, `thresh = 0`, `thresh = 2040`, `thresh = 2041`.

Output ONLY a JSON array inside ```json ... ``` fences where each item has:
- `"description"`: short trap description
- `"width"`: int (0..128)
- `"height"`: int (0..64)
- `"thresh"`: int (>= 0)
- `"rgb_hex"`: hex string of exact length `2 * 3 * width * height` (keep `width * height <= 2048`)
"""

    def run_python_oracle(self, inputs: dict[str, Any]) -> dict[str, Any]:
        rgb = bytes.fromhex(inputs["rgb_hex"])
        c, h = stencil_fusion_python(rgb, int(inputs["width"]), int(inputs["height"]), int(inputs["thresh"]))
        return {"count": c, "hash": h}

    def build_seed_counterexamples(self) -> list[Counterexample]:
        rng = random.Random(202602)
        raw: list[tuple[str, str, int, int, int, bytes]] = [
            ("seed_empty", "0x0 image", 0, 0, 10, b""),
            ("seed_narrow", "2x5 image (no interior)", 2, 5, 0, bytes(2 * 5 * 3)),
            ("seed_short", "5x2 image (no interior)", 5, 2, 0, bytes(5 * 2 * 3)),
            ("seed_min3x3_white", "3x3 all 255 (int16 65280 overflow trap!)", 3, 3, 0, bytes([255] * 27)),
            ("seed_max_sobel", "5x5 sharp 0/255 step (max Sobel mag & high-G=255)", 5, 5, 500,
             bytes(([0, 0, 0] * 2 + [255, 255, 255] * 3) * 2 + ([255, 255, 255] * 5) * 3)),
            ("seed_thresh_zero", "19x7 thresh=0 (every interior pixel hits)", 19, 7, 0,
             bytes(rng.randrange(256) for _ in range(19 * 7 * 3))),
            ("seed_thresh_max", "19x7 thresh=2041 (zero hits)", 19, 7, 2041,
             bytes(rng.randrange(256) for _ in range(19 * 7 * 3))),
        ]
        # Non-SIMD-multiple widths & tail-OOB killers
        for w, h, th in [(3, 3, 50), (4, 4, 80), (15, 5, 100), (16, 5, 100), (17, 5, 100),
                         (31, 6, 120), (32, 6, 120), (33, 6, 120), (63, 5, 150), (64, 5, 150), (65, 5, 150), (97, 8, 90)]:
            data = bytes(rng.randrange(256) for _ in range(w * h * 3))
            raw.append((f"seed_dim_{w}x{h}", f"Non-aligned dim {w}x{h}, thresh={th}", w, h, th, data))

        out: list[Counterexample] = []
        for cid, desc, w, h, th, rgb in raw:
            ec, eh = stencil_fusion_python(rgb, w, h, th)
            out.append(
                Counterexample(
                    id=cid,
                    source="seed",
                    description=desc,
                    inputs={"rgb_hex": rgb.hex(), "width": w, "height": h, "thresh": th},
                    expected={"count": ec, "hash": eh},
                )
            )
        return out

    def guard_violation_cases(self) -> list[tuple[str, dict[str, Any]]]:
        return [
            ("width=-1", {"rgb_hex": "000000", "width": -1, "height": 4, "thresh": 10}),
            ("height=-1", {"rgb_hex": "000000", "width": 4, "height": -1, "thresh": 10}),
            ("width=9000", {"rgb_hex": "000000", "width": 9000, "height": 4, "thresh": 10}),
            ("thresh=-1", {"rgb_hex": "000000", "width": 4, "height": 4, "thresh": -1}),
        ]

    def parse_red_team_case(self, item: dict[str, Any]) -> dict[str, Any] | None:
        w = int(item.get("width", -1))
        h = int(item.get("height", -1))
        th = int(item.get("thresh", -1))
        if not (0 <= w <= 256 and 0 <= h <= 128 and w * h <= 4096 and th >= 0):
            return None
        rgb = bytes.fromhex(str(item.get("rgb_hex", "")).replace(" ", ""))
        if len(rgb) != 3 * w * h:
            return None
        return {"rgb_hex": rgb.hex(), "width": w, "height": h, "thresh": th}

    def prepare_benchmark_payloads(self, out_path: Path) -> tuple[dict[str, Any], float, float]:
        w1, h1 = 512, 256   # 131,072 pixels (~393 KB RGB8 -> ~0.25s in CPython!)
        w2, h2 = 1024, 512  # 524,288 pixels (~1.57 MB RGB8 -> exceeds L2 when unfused!)
        th = 180
        img1 = _generate_image(301, w1, h1)
        img2 = _generate_image(302, w2, h2)

        s0 = time.perf_counter()
        c1, h1_val = stencil_fusion_python(img1, w1, h1, th)
        py_prim_ms = (time.perf_counter() - s0) * 1000.0

        s0 = time.perf_counter()
        c2, h2_val = stencil_fusion_python(img2, w2, h2, th)
        py_scale_ms = (time.perf_counter() - s0) * 1000.0

        payload = {
            "primary": {
                "inputs": {"rgb_hex": img1.hex(), "width": w1, "height": h1, "thresh": th},
                "expected": {"count": c1, "hash": h1_val},
                "pixels": w1 * h1,
            },
            "scale": {
                "inputs": {"rgb_hex": img2.hex(), "width": w2, "height": h2, "thresh": th},
                "expected": {"count": c2, "hash": h2_val},
                "pixels": w2 * h2,
            },
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload, py_prim_ms, py_scale_ms

    def bind_dll(self, dll: ctypes.CDLL) -> Any:
        fn = dll.stencil_fusion_kernel
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int32
        return fn

    def call_dll(self, fn: Any, inputs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self.invoke_bench_prepared(fn, self.prepare_bench_buffers(inputs))

    def prepare_bench_buffers(self, inputs: dict[str, Any]) -> Any:
        rgb = bytes.fromhex(inputs["rgb_hex"])
        buf = ctypes.create_string_buffer(rgb + b"\xA5" * 128, len(rgb) + 128)
        return (buf, ctypes.cast(buf, ctypes.c_char_p), int(inputs["width"]), int(inputs["height"]), int(inputs["thresh"]))

    def invoke_bench_prepared(self, fn: Any, prepared: Any) -> tuple[int, dict[str, Any]]:
        _, ptr, w, h, th = prepared
        oc = ctypes.c_int64(0)
        oh = ctypes.c_uint64(0)
        rc = fn(ptr, ctypes.c_int32(w), ctypes.c_int32(h), ctypes.c_int32(th), ctypes.byref(oc), ctypes.byref(oh))
        return int(rc), {"count": int(oc.value), "hash": int(oh.value)}

    def throughput_from_payload(self, payload_spec: dict[str, Any], median_ms: float) -> float:
        pix = int(payload_spec["pixels"])
        return (pix / 1e6) / (median_ms / 1000.0) if median_ms > 0 else 0.0
