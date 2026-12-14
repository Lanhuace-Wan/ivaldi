"""Q3 Benchmark Plugin: High-Level Multi-Stage Event Filter + Rolling Velocity + Group-By Rollup.

Quadrant 3 (High-Level Pipeline De-abstraction):
- Python reference is written with idiomatic chained generators, closure predicates, and dict state
  tracking across 3 logical stages (Filter -> Per-Account Rolling Velocity -> Group-By Rollup).
- Single-Shot C -O3 typically builds intermediate filtered buffers or suffers severe branch
  mispredictions (~25% selectivity across 4 predicates) + unoptimized bucket table access.
- Swarm Compiler headroom:
  1. Single-pass zero-allocation melting with L1/L2 compact bucket state + bitset seen-flags.
  2. AVX-512 Stage-1 predicate vectorization + `_mm512_mask_compressstoreu_epi32` index compaction
     into an L1 batch buffer (eliminating branch mispredictions completely!).
  3. Cache-line packed bucket struct + software prefetching (`_mm_prefetch`) ahead of stateful updates!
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

MIX1 = 0x9E3779B97F4A7C15
MIX2 = 0xBF58476D1CE4E5B9
MASK64 = 0xFFFFFFFFFFFFFFFF
MAX_ACCOUNTS = 4096

PYTHON_REFERENCE_SOURCE = '''
def rule_pipeline_python(
    ts: list[int],
    acct_id: list[int],
    flags: list[int],
    amount_cents: list[int],
    score_bp: list[int],
    min_amt: int,
    min_score: int,
    burst_window: int,
) -> tuple[int, int, int]:
    """Idiomatic high-level chained generator + closure + dict pipeline:
    Stage 1 (Filter): active ((flags & 1) != 0), not blocked ((flags & 4) == 0),
                      amount_cents >= min_amt, score_bp >= min_score.
    Stage 2 (Stateful Rolling Velocity): per account (0..4095), if seen before AND
                      ts >= last_ts[acct] AND (ts - last_ts[acct]) <= burst_window -> burst!
                      risk = amount_cents * (3 if burst else 1) + score_bp * 16.
    Stage 3 (Group-By Rollup): fold non-empty account buckets into deterministic 64-bit digest.
    """
    def eligible_events():
        for i in range(len(ts)):
            f = flags[i]
            if (f & 1) != 0 and (f & 4) == 0 and amount_cents[i] >= min_amt and score_bp[i] >= min_score:
                yield ts[i], acct_id[i], amount_cents[i], score_bp[i]

    last_ts: dict[int, int] = {}
    bucket_cnt: dict[int, int] = {}
    bucket_risk: dict[int, int] = {}
    filtered_count = 0
    burst_count = 0

    for cur_ts, acct, amt, sc in eligible_events():
        filtered_count += 1
        prev = last_ts.get(acct)
        is_burst = (prev is not None) and (cur_ts >= prev) and ((cur_ts - prev) <= burst_window)
        last_ts[acct] = cur_ts
        if is_burst:
            burst_count += 1
        risk = amt * (3 if is_burst else 1) + sc * 16
        bucket_cnt[acct] = bucket_cnt.get(acct, 0) + 1
        bucket_risk[acct] = (bucket_risk.get(acct, 0) + risk) & 0xFFFFFFFFFFFFFFFF

    rollup_hash = 0
    for acct, cnt in bucket_cnt.items():
        term = (
            (((acct + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
            ^ ((cnt * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
            ^ (bucket_risk[acct] & 0xFFFFFFFFFFFFFFFF)
        )
        rollup_hash = (rollup_hash + term) & 0xFFFFFFFFFFFFFFFF

    return filtered_count, burst_count, rollup_hash
'''.strip()

CONTRACT_SPEC = """
Function Signature (MUST be exported with exact C ABI and __declspec(dllexport)):
```c
#include <stdint.h>
__declspec(dllexport) int32_t rule_pipeline_kernel(
    const int64_t*  ts,
    const uint16_t* acct_id,
    const uint8_t*  flags,
    const int32_t*  amount_cents,
    const int16_t*  score_bp,
    int32_t n,
    int32_t min_amt,
    int32_t min_score,
    int64_t burst_window,
    int64_t*  out_filtered,
    int64_t*  out_bursts,
    uint64_t* out_rollup_hash
);
```

Explicit Contract & Runtime Deopt Guard:
- Valid domain: `n >= 0`, `burst_window >= 0`, `out_filtered != NULL`, `out_bursts != NULL`, `out_rollup_hash != NULL`, and when `n > 0` all 5 input pointers are non-NULL and every `acct_id[i] < 4096`.
- If `n < 0 || burst_window < 0 || !out_filtered || !out_bursts || !out_rollup_hash || (n > 0 && (!ts || !acct_id || !flags || !amount_cents || !score_bp))`, immediately return `-1` (DEOPT_FALLBACK).
- If any event has `acct_id[i] >= 4096` (even if filtered out or surviving — check before indexing buckets!), return `-1`.
- Stage 1 Filter: `(flags[i] & 1U) != 0 && (flags[i] & 4U) == 0 && amount_cents[i] >= min_amt && (int32_t)score_bp[i] >= min_score`.
- Stage 2 Stateful Per-Account Update (strictly in event order `i = 0..n-1`!):
  - `is_burst = seen[acct] && (ts[i] >= last_ts[acct]) && ((uint64_t)ts[i] - (uint64_t)last_ts[acct] <= (uint64_t)burst_window)` (unsigned difference avoids signed `int64_t` overflow UB!).
  - `last_ts[acct] = ts[i]; seen[acct] = 1;`
  - `int64_t risk = (int64_t)amount_cents[i] * (is_burst ? 3LL : 1LL) + (int64_t)score_bp[i] * 16LL;` (widen BEFORE multiplying by 3 to avoid `int32_t` signed overflow UB!).
  - `bucket_cnt[acct] += 1; bucket_risk[acct] += (uint64_t)risk;` (unsigned 64-bit wraparound!).
- Stage 3 Rollup Digest: for every `a` in `0..4095` with `bucket_cnt[a] > 0`:
  - `term = ((uint64_t)(a + 1) * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)bucket_cnt[a] * 0xBF58476D1CE4E5B9ULL) ^ bucket_risk[a];`
  - `rollup_hash += term;`
- Return `0`.

Hard Rules:
- Target CPU: Intel Tiger Lake (AVX2, AVX-512F/BW/VL/DQ/VBMI2).
- Verified under `clang -shared -O3 -march=native` AND `-fsanitize=undefined -fno-sanitize-recover=all`.
- Single-threaded C (no pthreads/OpenMP).
""".strip()


def _encode_events(
    ts: list[int], acct: list[int], flags: list[int], amt: list[int], sc: list[int]
) -> dict[str, str]:
    n = len(ts)
    return {
        "n": n,
        "ts_b64": base64.b64encode(struct.pack(f"<{n}q", *ts) if n else b"").decode("ascii"),
        "acct_b64": base64.b64encode(struct.pack(f"<{n}H", *acct) if n else b"").decode("ascii"),
        "flags_b64": base64.b64encode(bytes(flags)).decode("ascii"),
        "amt_b64": base64.b64encode(struct.pack(f"<{n}i", *amt) if n else b"").decode("ascii"),
        "sc_b64": base64.b64encode(struct.pack(f"<{n}h", *sc) if n else b"").decode("ascii"),
    }


def _decode_events(inputs: dict[str, Any]) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    n = int(inputs["n"])
    if n <= 0:
        return [], [], [], [], []
    ts = list(struct.unpack(f"<{n}q", base64.b64decode(inputs["ts_b64"])))
    acct = list(struct.unpack(f"<{n}H", base64.b64decode(inputs["acct_b64"])))
    flags = list(base64.b64decode(inputs["flags_b64"]))
    amt = list(struct.unpack(f"<{n}i", base64.b64decode(inputs["amt_b64"])))
    sc = list(struct.unpack(f"<{n}h", base64.b64decode(inputs["sc_b64"])))
    return ts, acct, flags, amt, sc


def rule_pipeline_python(
    ts: list[int],
    acct_id: list[int],
    flags: list[int],
    amount_cents: list[int],
    score_bp: list[int],
    min_amt: int,
    min_score: int,
    burst_window: int,
) -> tuple[int, int, int]:
    def eligible_events():
        for i in range(len(ts)):
            f = flags[i]
            if (f & 1) != 0 and (f & 4) == 0 and amount_cents[i] >= min_amt and score_bp[i] >= min_score:
                yield ts[i], acct_id[i], amount_cents[i], score_bp[i]

    last_ts: dict[int, int] = {}
    bucket_cnt: dict[int, int] = {}
    bucket_risk: dict[int, int] = {}
    filtered_count = 0
    burst_count = 0

    for cur_ts, acct, amt, sc in eligible_events():
        filtered_count += 1
        prev = last_ts.get(acct)
        is_burst = (prev is not None) and (cur_ts >= prev) and ((cur_ts - prev) <= burst_window)
        last_ts[acct] = cur_ts
        if is_burst:
            burst_count += 1
        risk = amt * (3 if is_burst else 1) + sc * 16
        bucket_cnt[acct] = bucket_cnt.get(acct, 0) + 1
        bucket_risk[acct] = (bucket_risk.get(acct, 0) + risk) & MASK64

    rollup_hash = 0
    for acct, cnt in bucket_cnt.items():
        term = (
            (((acct + 1) * MIX1) & MASK64)
            ^ ((cnt * MIX2) & MASK64)
            ^ (bucket_risk[acct] & MASK64)
        )
        rollup_hash = (rollup_hash + term) & MASK64

    return filtered_count, burst_count, rollup_hash


def _generate_events(seed: int, n: int) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    rng = random.Random(seed)
    ts: list[int] = []
    acct: list[int] = []
    flags: list[int] = []
    amt: list[int] = []
    sc: list[int] = []
    cur_t = 1_700_000_000_000
    for _ in range(n):
        cur_t += rng.randint(0, 50)
        ts.append(cur_t)
        # Skewed hot accounts + long tail across 0..4095
        acct.append(rng.randrange(256) if rng.random() < 0.4 else rng.randrange(4096))
        flags.append(rng.choice([0x01, 0x01, 0x03, 0x05, 0x00, 0x02]))
        amt.append(rng.randint(-5000, 100_000))
        sc.append(rng.randint(-200, 1000))
    return ts, acct, flags, amt, sc


class RulePipelineBenchmark(BenchmarkSpec):
    id = "q3_rule_pipeline"
    quadrant = "Q3_DEABSTRACTION"
    title = "Chained Generator/Closure Telemetry Filter + Rolling Velocity + Group-By Rollup"
    symbol_name = "rule_pipeline_kernel"
    primary_label = "N=200k events, 4096 buckets"
    scale_label = "N=600k events, 4096 buckets"
    scale_ratio_name = "3xN/1xN"
    throughput_unit = "MEv/s"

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
                prefix="fuse",
                island_name="island_fuse",
                role="pipeline_melting_architect",
                tier="frontier",
                guidance="""
Mission: melt the 3-stage generator/dict pipeline into a **single zero-allocation pass** with compact L1/L2 cache layout!
- Pack each account's state into a cache-friendly 24- or 32-byte struct `struct Bucket { int64_t last_ts; uint64_t risk; uint32_t cnt; uint32_t pad; };` (`cnt > 0` doubles as `seen`, eliminating a separate `seen[]` array!).
- Use `cnt == 0` check + branchless arithmetic for `is_burst` and `risk`!
- Remember to validate `acct_id[i] < 4096` (can vectorize the max-acct check or check cleanly!).
""",
            ),
            IslandSpec(
                prefix="simd",
                island_name="island_simd_compact",
                role="avx512_filter_architect",
                tier="frontier",
                guidance="""
Mission: eliminate Stage-1 branch mispredictions (~25-40% random selectivity!) using **Tiger Lake AVX-512F/BW/VL predicate evaluation + `_mm512_mask_compressstoreu_epi32`**!
- Process 16 events at a time in `__m512i` registers:
  1. Check `acct_id[i..i+15] >= 4096` in 1 vector instruction (`_mm512_cmpge_epu16_mask` / `_mm256_cmpgt_epu16`) -> return `-1` immediately on contract violation!
  2. Evaluate all 4 Stage-1 predicates (`(flags & 5) == 1`, `amt >= min_amt`, `score >= min_score`) in parallel to produce a 16-bit `__mmask16 pass_mask`!
  3. Compress surviving indices into a tiny L1 stack buffer (or iterate `while (mask) { tz = __builtin_ctz(mask); ... }`) so Stage 2 executes with **ZERO mispredicted filter branches** and strictly preserves chronological order!
""",
            ),
            IslandSpec(
                prefix="prefetch",
                island_name="island_prefetch",
                role="cache_prefetch_architect",
                tier="redteam",
                guidance="""
Mission: combine **block-wise AVX-512 Stage-1 compaction** (e.g. blocks of 256 events into a small L1 index list `uint32_t hits[256]`) with **decoupled Stage-2 software prefetching (`_mm_prefetch(&buckets[acct_id[hits[k+8]]], _MM_HINT_T0)`)**!
- Because 4096 buckets × 24 bytes ≈ 96 KB (spills L1D into L2), prefetching 8 hits ahead hides L2 latency completely while keeping Stage 2 100% branchless and exact on consecutive duplicate `acct_id`s!
- Track active buckets (or scan the 4096-entry array with AVX-512 non-zero mask at Stage 3) so small `n` stays ultra-fast too!
""",
            ),
        ]

    @property
    def red_team_hints(self) -> str:
        return """
Hunt for:
- `amount_cents[i] * 3` signed `int32_t` overflow (e.g. `amount_cents = 1000000000` or `INT32_MIN = -2147483648`!).
- `ts[i] - last_ts[acct]` signed `int64_t` overflow when `last_ts` is negative (`INT64_MIN + 10`) and `ts` is positive (`INT64_MAX - 10`)!
- Non-monotonic timestamps (`ts[i] < last_ts[acct]` MUST NOT be treated as a burst, even though `ts[i] - last_ts[acct] <= burst_window` is true as signed!).
- Consecutive events with the SAME `acct_id` (breaks naive vectorized Stage 2 scatter!).
- `acct_id == 4095` (max valid) vs `flags` bit-tricks (e.g. `flags = 0x05` has bit 0 AND bit 2 set, MUST be rejected!).
- Tail lengths `n = 0, 1, 15, 16, 17, 31, 33`, `burst_window = 0`, `score_bp = -32768` (`<< 4` on negative signed int is UB!).

Output ONLY a JSON array inside ```json ... ``` fences where each item has:
- `"description"`: short trap description
- `"ts"`: list of ints (len <= 128)
- `"acct_id"`: list of ints in 0..4095 (same len)
- `"flags"`: list of ints in 0..255 (same len)
- `"amount_cents"`: list of int32 (same len)
- `"score_bp"`: list of int16 (same len)
- `"min_amt"`: int32
- `"min_score"`: int32
- `"burst_window"`: int64 >= 0
"""

    def run_python_oracle(self, inputs: dict[str, Any]) -> dict[str, Any]:
        ts, acct, flags, amt, sc = _decode_events(inputs)
        fc, bc, rh = rule_pipeline_python(
            ts, acct, flags, amt, sc,
            int(inputs["min_amt"]), int(inputs["min_score"]), int(inputs["burst_window"])
        )
        return {"filtered": fc, "bursts": bc, "rollup_hash": rh}

    def build_seed_counterexamples(self) -> list[Counterexample]:
        rng = random.Random(202603)
        raw: list[tuple[str, str, list[int], list[int], list[int], list[int], list[int], int, int, int]] = [
            ("seed_empty", "Empty stream n=0", [], [], [], [], [], 0, 0, 100),
            ("seed_i32_mul_ovf", "amount_cents*3 int32 overflow + negative score_bp=-32768",
             [10, 20, 25], [4095, 4095, 4095], [1, 1, 1], [1_000_000_000, -2_000_000_000, 2_147_483_647],
             [-32768, 32767, -1], -2_147_483_648, -32768, 10),
            ("seed_i64_ts_ovf", "Extreme negative/positive ts signed diff overflow & backward ts",
             [-9_000_000_000_000_000_000, 9_000_000_000_000_000_000, 100, 90, 90],
             [7, 7, 7, 7, 7], [1, 1, 1, 1, 1], [100, 200, 300, 400, 500], [10, 10, 10, 10, 10], 0, 0, 50),
            ("seed_flags_mask", "Flags bitmask edge cases (0x01, 0x05, 0xFB, 0xFF, 0x00)",
             [1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1], [0x01, 0x05, 0xFB, 0xFF, 0x00, 0x09],
             [500] * 6, [100] * 6, 100, 50, 10),
            ("seed_same_acct_burst0", "burst_window=0 exact equal timestamp burst on same acct",
             [100, 100, 101, 101], [0, 0, 0, 0], [1, 1, 1, 1], [10, 20, 30, 40], [5, 5, 5, 5], 0, 0, 0),
        ]
        for length in (1, 15, 16, 17, 31, 32, 33, 65, 129, 300):
            ts, acct, flags, amt, sc = _generate_events(400 + length, length)
            raw.append((f"seed_len_{length}", f"Stream length n={length}", ts, acct, flags, amt, sc, 10_000, 100, 200))

        out: list[Counterexample] = []
        for cid, desc, ts, acct, flags, amt, sc, ma, ms, bw in raw:
            fc, bc, rh = rule_pipeline_python(ts, acct, flags, amt, sc, ma, ms, bw)
            enc = _encode_events(ts, acct, flags, amt, sc)
            enc.update({"min_amt": ma, "min_score": ms, "burst_window": bw})
            out.append(
                Counterexample(
                    id=cid,
                    source="seed",
                    description=desc,
                    inputs=enc,
                    expected={"filtered": fc, "bursts": bc, "rollup_hash": rh},
                )
            )
        return out

    def guard_violation_cases(self) -> list[tuple[str, dict[str, Any]]]:
        base = _encode_events([10], [5], [1], [100], [10])
        base.update({"min_amt": 0, "min_score": 0, "burst_window": 10})
        bad_n = dict(base, _n=-1)
        bad_bw = dict(base, burst_window=-1)
        bad_acct = _encode_events([10, 20], [5, 4096], [1, 1], [100, 100], [10, 10])
        bad_acct.update({"min_amt": 0, "min_score": 0, "burst_window": 10})
        return [("n=-1", bad_n), ("burst_window=-1", bad_bw), ("acct_id=4096", bad_acct)]

    def parse_red_team_case(self, item: dict[str, Any]) -> dict[str, Any] | None:
        ts = [int(x) for x in item.get("ts", [])]
        acct = [int(x) for x in item.get("acct_id", [])]
        flags = [int(x) for x in item.get("flags", [])]
        amt = [int(x) for x in item.get("amount_cents", [])]
        sc = [int(x) for x in item.get("score_bp", [])]
        n = len(ts)
        if not (0 <= n <= 512 and len(acct) == n and len(flags) == n and len(amt) == n and len(sc) == n):
            return None
        if any(not (0 <= a < MAX_ACCOUNTS) for a in acct):
            return None
        if any(not (0 <= f <= 255) for f in flags):
            return None
        if any(not (-2147483648 <= a <= 2147483647) for a in amt):
            return None
        if any(not (-32768 <= s <= 32767) for s in sc):
            return None
        bw = int(item.get("burst_window", 0))
        if bw < 0:
            return None
        enc = _encode_events(ts, acct, flags, amt, sc)
        enc.update({
            "min_amt": max(-2147483648, min(2147483647, int(item.get("min_amt", 0)))),
            "min_score": max(-2147483648, min(2147483647, int(item.get("min_score", 0)))),
            "burst_window": bw,
        })
        return enc

    def prepare_benchmark_payloads(self, out_path: Path) -> tuple[dict[str, Any], float, float]:
        n1, n2 = 200_000, 600_000
        ma, ms, bw = 25_000, 200, 5000
        e1 = _generate_events(501, n1)
        e2 = _generate_events(502, n2)

        s0 = time.perf_counter()
        fc1, bc1, rh1 = rule_pipeline_python(*e1, ma, ms, bw)
        py_prim_ms = (time.perf_counter() - s0) * 1000.0

        s0 = time.perf_counter()
        fc2, bc2, rh2 = rule_pipeline_python(*e2, ma, ms, bw)
        py_scale_ms = (time.perf_counter() - s0) * 1000.0

        enc1 = _encode_events(*e1)
        enc1.update({"min_amt": ma, "min_score": ms, "burst_window": bw})
        enc2 = _encode_events(*e2)
        enc2.update({"min_amt": ma, "min_score": ms, "burst_window": bw})

        payload = {
            "primary": {"inputs": enc1, "expected": {"filtered": fc1, "bursts": bc1, "rollup_hash": rh1}, "events": n1},
            "scale": {"inputs": enc2, "expected": {"filtered": fc2, "bursts": bc2, "rollup_hash": rh2}, "events": n2},
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload, py_prim_ms, py_scale_ms

    def bind_dll(self, dll: ctypes.CDLL) -> Any:
        fn = dll.rule_pipeline_kernel
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int32
        return fn

    def call_dll(self, fn: Any, inputs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self.invoke_bench_prepared(fn, self.prepare_bench_buffers(inputs))

    def prepare_bench_buffers(self, inputs: dict[str, Any]) -> Any:
        n = int(inputs.get("_n", inputs["n"]))
        raw_ts = base64.b64decode(inputs["ts_b64"]) + b"\x00" * 128
        raw_ac = base64.b64decode(inputs["acct_b64"]) + b"\x00" * 128
        raw_fl = base64.b64decode(inputs["flags_b64"]) + b"\x00" * 128
        raw_am = base64.b64decode(inputs["amt_b64"]) + b"\x00" * 128
        raw_sc = base64.b64decode(inputs["sc_b64"]) + b"\x00" * 128

        b_ts = ctypes.create_string_buffer(raw_ts, len(raw_ts))
        b_ac = ctypes.create_string_buffer(raw_ac, len(raw_ac))
        b_fl = ctypes.create_string_buffer(raw_fl, len(raw_fl))
        b_am = ctypes.create_string_buffer(raw_am, len(raw_am))
        b_sc = ctypes.create_string_buffer(raw_sc, len(raw_sc))
        return (
            (b_ts, b_ac, b_fl, b_am, b_sc),
            ctypes.cast(b_ts, ctypes.POINTER(ctypes.c_int64)),
            ctypes.cast(b_ac, ctypes.POINTER(ctypes.c_uint16)),
            ctypes.cast(b_fl, ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(b_am, ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(b_sc, ctypes.POINTER(ctypes.c_int16)),
            n,
            int(inputs["min_amt"]),
            int(inputs["min_score"]),
            int(inputs["burst_window"]),
        )

    def invoke_bench_prepared(self, fn: Any, prepared: Any) -> tuple[int, dict[str, Any]]:
        _, p_ts, p_ac, p_fl, p_am, p_sc, n, ma, ms, bw = prepared
        of = ctypes.c_int64(0)
        ob = ctypes.c_int64(0)
        oh = ctypes.c_uint64(0)
        rc = fn(
            p_ts, p_ac, p_fl, p_am, p_sc,
            ctypes.c_int32(n), ctypes.c_int32(ma), ctypes.c_int32(ms), ctypes.c_int64(bw),
            ctypes.byref(of), ctypes.byref(ob), ctypes.byref(oh),
        )
        return int(rc), {"filtered": int(of.value), "bursts": int(ob.value), "rollup_hash": int(oh.value)}

    def throughput_from_payload(self, payload_spec: dict[str, Any], median_ms: float) -> float:
        ev = int(payload_spec["events"])
        return (ev / 1e6) / (median_ms / 1000.0) if median_ms > 0 else 0.0
