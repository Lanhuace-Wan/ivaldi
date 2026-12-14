"""Q1 Benchmark Plugin: Semi-Global Approximate String Matching (Algorithmic Lifting)."""

from __future__ import annotations

import ctypes
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from ..blackboard import Counterexample, Telemetry
from .base import BenchmarkSpec, IslandSpec

MIX_CONST = 0x9E3779B97F4A7C15
MASK64 = 0xFFFFFFFFFFFFFFFF

PYTHON_REFERENCE_SOURCE = '''
def approx_match_python(text: bytes, pat: bytes, k: int) -> tuple[int, int]:
    """Count all end positions j in 0..len(text)-1 where some substring text[i..j]
    has Levenshtein edit distance <= k to pat.

    Returns (match_count, order_independent_hash) where:
      order_independent_hash = sum(((j + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                                   for each matching end index j) & 0xFFFFFFFFFFFFFFFF
    """
    n = len(text)
    m = len(pat)
    dp = list(range(m + 1))
    count = 0
    acc_hash = 0
    for j in range(n):
        c = text[j]
        prev_diag = 0
        dp[0] = 0
        for r in range(1, m + 1):
            old_up = dp[r]
            cost = 0 if pat[r - 1] == c else 1
            a = old_up + 1
            b = dp[r - 1] + 1
            d = prev_diag + cost
            v = a if a < b else b
            if d < v:
                v = d
            prev_diag = old_up
            dp[r] = v
        if dp[m] <= k:
            count += 1
            acc_hash = (acc_hash + ((j + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    return count, acc_hash
'''.strip()

CONTRACT_SPEC = """
Function Signature (MUST be exported with exact C ABI and __declspec(dllexport)):
```c
#include <stdint.h>
__declspec(dllexport) int32_t approx_match_kernel(
    const uint8_t* text, int32_t n,
    const uint8_t* pat,  int32_t m,
    int32_t k,
    int64_t* out_count,
    uint64_t* out_hash
);
```

Explicit Contract & Runtime Deopt Guard:
- Valid domain: `n >= 0`, `1 <= m <= 64`, `k >= 0`, `out_count != NULL`, `out_hash != NULL`, `pat != NULL`, and `text != NULL` when `n > 0`.
- If ANY contract condition is violated, immediately return `-1` (DEOPT_FALLBACK) without reading buffers.
- Otherwise compute the exact Sellers semi-global Levenshtein edit distance result matching `approx_match_python` and return `0`.

Hard Rules:
- Target CPU: Intel Tiger Lake (SSE4.2, AVX2, BMI2, POPCNT, AVX-512F/BW/VL/DQ/VBMI/VBMI2/VPOPCNTDQ).
- Compiled with `clang -shared -O3 -march=native` AND verified under `-fsanitize=undefined -fno-sanitize-recover=all`.
- ZERO Undefined Behavior: avoid `1ULL << 64` when `m == 64` (use `1ULL << (m - 1)`), always index `Peq[256]` via `uint8_t`, never read out of bounds past `text + n`.
- Single-threaded C (no pthreads/OpenMP).
""".strip()


def approx_match_python(text: bytes, pat: bytes, k: int) -> tuple[int, int]:
    n = len(text)
    m = len(pat)
    dp = list(range(m + 1))
    count = 0
    acc_hash = 0
    for j in range(n):
        c = text[j]
        prev_diag = 0
        dp[0] = 0
        for r in range(1, m + 1):
            old_up = dp[r]
            cost = 0 if pat[r - 1] == c else 1
            a = old_up + 1
            b = dp[r - 1] + 1
            d = prev_diag + cost
            v = a if a < b else b
            if d < v:
                v = d
            prev_diag = old_up
            dp[r] = v
        if dp[m] <= k:
            count += 1
            acc_hash = (acc_hash + ((j + 1) * MIX_CONST)) & MASK64
    return count, acc_hash


def _approx_match_myers_py(text: bytes, pat: bytes, k: int) -> tuple[int, int]:
    m = len(pat)
    n = len(text)
    if m == 0 or n == 0:
        return 0, 0
    mask = (1 << m) - 1
    peq = [0] * 256
    for i, b in enumerate(pat):
        peq[b] |= 1 << i
    pv = mask
    mv = 0
    score = m
    high_bit = 1 << (m - 1)
    count = 0
    acc_hash = 0
    for j, c in enumerate(text):
        eq = peq[c]
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = (ph << 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
        if score <= k:
            count += 1
            acc_hash = (acc_hash + ((j + 1) * MIX_CONST)) & MASK64
    return count, acc_hash


def _generate_stream(seed: int, n: int, m: int, k: int, num_implants: int = 160) -> tuple[bytes, bytes]:
    rng = random.Random(seed)
    alphabet = b"ACGTNacgtn0123456789_-"
    pat = bytes(rng.choice(alphabet) for _ in range(m))
    buf = bytearray(rng.choice(alphabet) for _ in range(n))
    for _ in range(num_implants):
        pos = rng.randint(0, n - m - 2)
        chunk = bytearray(pat)
        for _ in range(rng.randint(0, min(k, 3))):
            op = rng.randrange(3)
            idx = rng.randrange(len(chunk))
            if op == 0:
                chunk[idx] = rng.choice(alphabet)
            elif op == 1 and len(chunk) > 2:
                del chunk[idx]
            else:
                chunk.insert(idx, rng.choice(alphabet))
        end = min(n, pos + len(chunk))
        buf[pos:end] = chunk[: end - pos]
    return bytes(buf), pat


class ApproxMatchBenchmark(BenchmarkSpec):
    id = "q1_approx_match"
    quadrant = "Q1_ALGO_LIFTING"
    title = "Semi-Global Approximate String Matching (Edit Distance <= k)"
    symbol_name = "approx_match_kernel"
    primary_label = "N=200k, M=32, k=3"
    scale_label = "N=200k, M=64, k=4"
    scale_ratio_name = "M64/M32"
    throughput_unit = "MB/s"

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
                prefix="algo",
                island_name="island_algo",
                role="algorithmist",
                tier="frontier",
                guidance="""
Mission: eliminate the O(N*M) inner loop completely and achieve O(N) time independent of pattern length M (1 <= M <= 64).
- Lift Sellers' DP into Myers' 1999 64-bit bit-parallel NFA (`uint64_t Peq[256], Pv, Mv`).
- For semi-global matching (`dp[0] = 0`), shift `Ph = Ph << 1` (do NOT OR with 1).
- Add O(1) closed-form fast-path for `k >= m` and AVX2/AVX-512 fast-path for `k == 0`.
- Notice distributive hash factoring: accumulate `sum_idx += j + 1` and multiply by `0x9E3779B97F4A7C15ULL` once at the end!
""",
            ),
            IslandSpec(
                prefix="simd",
                island_name="island_simd",
                role="simd_architect",
                tier="frontier",
                guidance="""
Mission: exploit Tiger Lake AVX-512F/DQ (`__m512i` = 8x 64-bit lanes) data-level parallelism across `text`.
- Partition `text` into 8 independent chunks with an exact `(m + k)`-byte halo warmup prefix before each chunk's owned reporting slice.
- Run 8 simultaneous 64-bit Myers lanes using `_mm512_ternarylogic_epi64` (`vpternlogq`) to fold Boolean chains into single-cycle ops.
- Handle short texts and non-multiple tails cleanly with exact scalar Myers!
""",
            ),
            IslandSpec(
                prefix="prefilt",
                island_name="island_prefilter",
                role="codesign_architect",
                tier="redteam",
                guidance="""
Mission: combine mathematical Pigeonhole Principle filtering with AVX-512BW / AVX2 64-byte SIMD scanning + exact Myers verification!
- Partition `pat` into `k + 1` disjoint exact seeds of length `L = m / (k + 1)`. Any edit-distance <= k match MUST contain >= 1 seed verbatim.
- Scan 64 bytes/step with `_mm512_cmpeq_epi8_mask` for multi-byte seed signatures, merge overlapping verification windows cleanly without double-counting, and verify each window with exact Myers!
- Fall back cleanly to Myers when `L < 2`, `n` is small, or hit density is high.
""",
            ),
        ]

    @property
    def red_team_hints(self) -> str:
        return """
Hunt for:
- Pigeonhole window off-by-one / missed matches when edits occur before or after a seed
- SIMD chunk halo too small or double-counting across chunk borders
- `1ULL << 64` shift UB when `m == 64`
- Signed char indexing for bytes `0x80..0xFF`
- Edge cases: `k == 0`, `k == m`, `k > m`, `m == 1`, `m == 64`, periodic patterns, matches at index `0` or `n-1`.

Output ONLY a JSON array inside ```json ... ``` fences where each item has:
- `"description"`: short explanation of the trap targeting a specific line/logic in the C code
- `"text_ascii"` OR `"text_hex"`: byte string (len <= 2048)
- `"pat_ascii"` OR `"pat_hex"`: byte string (1 <= len <= 64)
- `"k"`: non-negative integer
"""

    def run_python_oracle(self, inputs: dict[str, Any]) -> dict[str, Any]:
        text = bytes.fromhex(inputs["text_hex"])
        pat = bytes.fromhex(inputs["pat_hex"])
        c, h = approx_match_python(text, pat, int(inputs["k"]))
        return {"count": c, "hash": h}

    def build_seed_counterexamples(self) -> list[Counterexample]:
        rng = random.Random(20261214)
        raw: list[tuple[str, str, bytes, bytes, int]] = [
            ("seed_empty", "Empty text n=0", b"", b"abc", 1),
            ("seed_m1_k0", "Single-byte pattern exact", b"abacada", b"a", 0),
            ("seed_m1_k1", "Single-byte pattern k=1 (all match)", b"xyz", b"a", 1),
            ("seed_m64_k0", "Max m=64 exact (shift-by-64 UB trap)", b"xx" + bytes(range(64)) + b"yy", bytes(range(64)), 0),
            ("seed_m64_k3", "Max m=64 fuzzy k=3", b"0123" + bytes(range(64))[:20] + b"Z" + bytes(range(64))[21:45] + bytes(range(64))[46:] + b"99", bytes(range(64)), 3),
            ("seed_m64_k64", "Max m=64 k=m", bytes(range(100, 230)), bytes(range(64)), 64),
            ("seed_high_bytes", "Non-ASCII bytes 0x80..0xFF", bytes([0xFF, 0x80, 0xFE, 0x81, 0x90, 0xFF, 0x80, 0xFE]), bytes([0xFF, 0x80, 0xFE, 0x81]), 1),
            ("seed_all_same", "All identical bytes", b"a" * 180, b"a" * 32, 4),
            ("seed_k_gt_m", "k > m (all match)", b"hello world 12345", b"abc", 10),
            ("seed_short_text", "n < m with partial match", b"abcd", b"abcdef", 2),
            ("seed_exact_end", "Match at exact last byte n-1", b"zzzzzzzztarget_pat", b"target_pat", 0),
            ("seed_del_only", "Match via deletions only", b"aXbcYdeZf", b"abcdef", 3),
            ("seed_ins_only", "Match via insertions only", b"abef", b"abcdef", 2),
        ]
        for length in (63, 64, 65, 127, 128, 129, 255, 256, 257, 513, 1025, 2049):
            pat = bytes(rng.choice(b"ACGT") for _ in range(32))
            buf = bytearray(rng.choice(b"ACGT") for _ in range(length))
            for border in (length // 8, length // 4, length // 2, (3 * length) // 4, length - 16):
                start = max(0, border - 16)
                end = min(length, start + len(pat))
                seg = bytearray(pat[: end - start])
                if len(seg) >= 5:
                    seg[len(seg) // 2] ^= 0x03
                buf[start:end] = seg
            raw.append((f"seed_border_{length}", f"Chunk-border straddle n={length}, m=32, k=2", bytes(buf), pat, 2))
        for idx in range(8):
            m = rng.choice([2, 7, 15, 31, 32, 33, 63, 64])
            n = rng.randint(20, 500)
            k = rng.randint(0, min(m, 6))
            pat = bytes(rng.randrange(256) for _ in range(m)) if idx % 3 == 0 else bytes(rng.choice(b"ACGT") for _ in range(m))
            buf = bytearray(rng.randrange(256) for _ in range(n)) if idx % 3 == 0 else bytearray(rng.choice(b"ACGT") for _ in range(n))
            if n >= m:
                pos = rng.randint(0, n - m)
                buf[pos : pos + m] = pat
            raw.append((f"seed_rand_{idx}", f"Random fuzz n={n}, m={m}, k={k}", bytes(buf), pat, k))

        out: list[Counterexample] = []
        for cid, desc, text, pat, k in raw:
            ec, eh = approx_match_python(text, pat, k)
            mc, mh = _approx_match_myers_py(text, pat, k)
            assert (ec, eh) == (mc, mh), f"Oracle self-check failed on {cid}"
            out.append(
                Counterexample(
                    id=cid,
                    source="seed",
                    description=desc,
                    inputs={"text_hex": text.hex(), "pat_hex": pat.hex(), "k": k},
                    expected={"count": ec, "hash": eh},
                )
            )
        return out

    def guard_violation_cases(self) -> list[tuple[str, dict[str, Any]]]:
        return [
            ("m=0", {"text_hex": b"abcdef".hex(), "pat_hex": "", "k": 0, "_n": 6, "_m": 0}),
            ("m=65", {"text_hex": b"abcdef".hex(), "pat_hex": (b"a" * 65).hex(), "k": 2, "_n": 6, "_m": 65}),
            ("k=-1", {"text_hex": b"abcdef".hex(), "pat_hex": b"abc".hex(), "k": -1}),
            ("n=-1", {"text_hex": b"abcdef".hex(), "pat_hex": b"abc".hex(), "k": 1, "_n": -1}),
        ]

    def parse_red_team_case(self, item: dict[str, Any]) -> dict[str, Any] | None:
        if "text_hex" in item and item["text_hex"] is not None:
            text = bytes.fromhex(str(item["text_hex"]).replace(" ", ""))
        else:
            text = str(item.get("text_ascii", "")).encode("latin1")
        if "pat_hex" in item and item["pat_hex"] is not None:
            pat = bytes.fromhex(str(item["pat_hex"]).replace(" ", ""))
        else:
            pat = str(item.get("pat_ascii", "a")).encode("latin1")
        k = int(item.get("k", 1))
        if not (1 <= len(pat) <= 64 and 0 <= len(text) <= 4096 and k >= 0):
            return None
        return {"text_hex": text.hex(), "pat_hex": pat.hex(), "k": k}

    def prepare_benchmark_payloads(self, out_path: Path) -> tuple[dict[str, Any], float, float]:
        n = 200_000
        t32, p32 = _generate_stream(101, n, 32, 3)
        t64, p64 = _generate_stream(202, n, 64, 4)
        c32, h32 = _approx_match_myers_py(t32, p32, 3)
        c64, h64 = _approx_match_myers_py(t64, p64, 4)

        s0 = time.perf_counter()
        rc32, rh32 = approx_match_python(t32, p32, 3)
        py_m32_ms = (time.perf_counter() - s0) * 1000.0
        assert (rc32, rh32) == (c32, h32)

        s0 = time.perf_counter()
        rc64, rh64 = approx_match_python(t64, p64, 4)
        py_m64_ms = (time.perf_counter() - s0) * 1000.0
        assert (rc64, rh64) == (c64, h64)

        payload = {
            "primary": {
                "inputs": {"text_hex": t32.hex(), "pat_hex": p32.hex(), "k": 3},
                "expected": {"count": c32, "hash": h32},
                "bytes": n,
            },
            "scale": {
                "inputs": {"text_hex": t64.hex(), "pat_hex": p64.hex(), "k": 4},
                "expected": {"count": c64, "hash": h64},
                "bytes": n,
            },
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload, py_m32_ms, py_m64_ms

    def bind_dll(self, dll: ctypes.CDLL) -> Any:
        fn = dll.approx_match_kernel
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int32
        return fn

    def call_dll(self, fn: Any, inputs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prep = self.prepare_bench_buffers(inputs)
        return self.invoke_bench_prepared(fn, prep)

    def prepare_bench_buffers(self, inputs: dict[str, Any]) -> Any:
        text = bytes.fromhex(inputs["text_hex"])
        pat = bytes.fromhex(inputs["pat_hex"])
        n = int(inputs.get("_n", len(text)))
        m = int(inputs.get("_m", len(pat)))
        k = int(inputs["k"])
        t_buf = ctypes.create_string_buffer(text + b"\xA5" * 64, len(text) + 64)
        p_buf = ctypes.create_string_buffer(pat + b"\x5A" * 64, len(pat) + 64)
        return (t_buf, p_buf, ctypes.cast(t_buf, ctypes.c_char_p), ctypes.cast(p_buf, ctypes.c_char_p), n, m, k)

    def invoke_bench_prepared(self, fn: Any, prepared: Any) -> tuple[int, dict[str, Any]]:
        _, _, t_ptr, p_ptr, n, m, k = prepared
        oc = ctypes.c_int64(0)
        oh = ctypes.c_uint64(0)
        rc = fn(t_ptr, ctypes.c_int32(n), p_ptr, ctypes.c_int32(m), ctypes.c_int32(k), ctypes.byref(oc), ctypes.byref(oh))
        return int(rc), {"count": int(oc.value), "hash": int(oh.value)}

    def throughput_from_payload(self, payload_spec: dict[str, Any], median_ms: float) -> float:
        nbytes = int(payload_spec["bytes"])
        return (nbytes / (1024 * 1024)) / (median_ms / 1000.0) if median_ms > 0 else 0.0

    def diagnose_algorithmic_bottleneck(self, tel: Telemetry) -> tuple[str, str, list[str], str] | None:
        if (tel.scaling_ratio or 1.0) > 1.40:
            return (
                "ALGORITHMIC",
                f"Algorithmic O(N*M) scaling detected: T(M=64)/T(M=32) = {tel.scaling_ratio:.2f}x",
                [
                    f"Throughput is only {tel.throughput:.1f} MB/s.",
                    "Eliminate the inner M loop via Myers 64-bit bit-parallelism or Pigeonhole prefiltering.",
                ],
                "algorithmist",
            )
        return None
