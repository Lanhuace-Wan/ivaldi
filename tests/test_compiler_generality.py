"""Unit & integration tests for Ivaldi's universal declarative compiler & token telemetry."""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from compiler_swarm.auto_fuzzer import CanaryBufferPool, build_auto_seed_cases, materialize_workload
from compiler_swarm.float_metrics import compare_kernel_outputs, encode_typed_array, is_expected_satisfiable
from compiler_swarm.generic_compiler import GenericBenchmarkAdapter
from compiler_swarm.evaluator import evaluate_candidate
from compiler_swarm.ir_contract import GenericKernelSpec, ParamSpec, VerificationPolicy, export_static_library
from compiler_swarm.llm_client import _strip_bridge_banner
from compiler_swarm.token_telemetry import TokenLedger, estimate_tokens
from compiler_swarm.toolchain import _BRANCH_RE, compile_and_analyze, find_writable_globals
from compiler_swarm.worker import _run_concurrent_workers, _run_concurrent_workers_ex, run_benchmark, run_verify


class TestCompilerGenerality(unittest.TestCase):
    def test_strip_bridge_banner(self) -> None:
        raw = (
            "=== [Stateless Worker Result by Gemini 4 Neon (Medium) "
            "(MODEL_PLACEHOLDER_M535 | Zero-Cascade RPC | Elapsed: 18.2s)] ===\n\n"
            "DESIGN_SUMMARY: Fast kernel\n```c\nint x = 0;\n```"
        )
        cleaned, lbl = _strip_bridge_banner(raw, "Fallback")
        self.assertEqual(lbl, "Gemini 4 Neon (Medium)")
        self.assertTrue(cleaned.startswith("DESIGN_SUMMARY:"))

    def test_float_metrics_rel_err_and_nonfinite(self) -> None:
        params = [
            ParamSpec(name="out_val", kind="scalar", dtype="f64", direction="out"),
            ParamSpec(name="out_buf", kind="buffer", dtype="f32", direction="out", len_expr="4"),
        ]
        pol = VerificationPolicy(
            mode="float_tol",
            all_finite=True,
            max_abs_err=1e-4,
            max_rel_err=1e-4,
            max_rmse=1e-1,
            min_pearson_corr=0.999,
        )
        exp = {
            "out_val": 1000.0,
            "out_buf": {"len": 4, "b64": encode_typed_array([100.0, 200.0, 300.0, 400.0], "f32")},
        }
        got_ok = {
            "out_val": 1000.05,  # diff=0.05 <= 1e-4 + 1e-4*1000 = 0.1001
            "out_buf": {"len": 4, "b64": encode_typed_array([100.005, 200.01, 300.02, 400.03], "f32")},
        }
        ok, msg = compare_kernel_outputs(params, pol, exp, got_ok)
        self.assertTrue(ok, msg)

        got_bad = {
            "out_val": 1000.5,
            "out_buf": got_ok["out_buf"],
        }
        ok2, _ = compare_kernel_outputs(params, pol, exp, got_bad)
        self.assertFalse(ok2)

        exp_nan = {
            "out_val": float("nan"),
            "out_buf": exp["out_buf"],
        }
        self.assertFalse(is_expected_satisfiable(params, pol, exp_nan))
        self.assertTrue(is_expected_satisfiable(params, pol, {"__deopt__": True}))

        # Values exceeding finite f32 max (> 3.4e38) must convert to +/-inf instead of raising OverflowError
        b64_inf = encode_typed_array([1e50, -1e50], "f32")
        self.assertFalse(
            is_expected_satisfiable(
                params,
                pol,
                {"out_val": 1.0, "out_buf": {"len": 2, "b64": b64_inf}},
            )
        )

    def test_inout_buffer_reset_and_dynamic_deopt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            oracle_py = tdir / "oracle_mod.py"
            oracle_py.write_text(
                "def scale_monotone_inout(grid, buf, n):\n"
                "    for i in range(1, n):\n"
                "        if grid[i] <= grid[i - 1]:\n"
                "            return None  # Dynamic data-dependent DEOPT\n"
                "    return {'buf': [v * 2.0 for v in buf]}\n",
                encoding="utf-8",
            )
            spec_json = tdir / "spec.json"
            spec_json.write_text(
                """{
  "id": "test_inout_deopt",
  "title": "Test Inout Buffer Reset & Dynamic Deopt",
  "symbol_name": "scale_monotone_inout_kernel",
  "quadrant": "TEST",
  "domain_tags": ["dsp"],
  "oracle_file": "oracle_mod.py",
  "oracle_func": "scale_monotone_inout",
  "semantics_doc": "Double buf in-place if grid is strictly increasing, else return -1.",
  "params": [
    {"name": "grid", "kind": "buffer", "dtype": "f64", "direction": "in", "len_expr": "n", "role": "grid_inc"},
    {"name": "buf",  "kind": "buffer", "dtype": "f32", "direction": "inout", "len_expr": "n", "role": "audio"},
    {"name": "n",    "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 10000, "role": "length"}
  ],
  "primary_workload": {"n": 64},
  "scale_workload": {"n": 256},
  "seed_cases": [
    {"id": "non_monotone_trap", "description": "Duplicate grid knots must DEOPT (-1)", "n": 4, "grid": [0.0, 1.0, 1.0, 2.0], "buf": [1.0, 2.0, 3.0, 4.0]}
  ],
  "verification": {"mode": "float_tol", "all_finite": true, "max_abs_err": 1e-6, "max_rmse": 1e-6, "min_pearson_corr": 0.999999}
}""",
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(spec_json)
            ces = adapter.build_seed_counterexamples()
            deopt_ces = [c for c in ces if c.id == "non_monotone_trap"]
            self.assertEqual(len(deopt_ces), 1)
            self.assertEqual(deopt_ces[0].expected, {"__deopt__": True})

            c_src = tdir / "cand.c"
            c_src.write_text(
                """
#include <stdint.h>
#include <stddef.h>
#include <math.h>

__declspec(dllexport) int32_t scale_monotone_inout_kernel(
    const double* grid,
    float* buf,
    int32_t n
) {
    if (n < 0 || n > 10000) return -1;
    if (n > 0 && (grid == NULL || buf == NULL)) return -1;
    for (int32_t i = 0; i < n; ++i) {
        if (!isfinite(grid[i])) return -1;
        if (i > 0 && grid[i] <= grid[i - 1]) return -1;
    }
    for (int32_t i = 0; i < n; ++i) {
        buf[i] *= 2.0f;
    }
    return 0;
}
""",
                encoding="utf-8",
            )
            bench_p = tdir / "bench.json"
            adapter.prepare_benchmark_payloads(bench_p)
            tel = evaluate_candidate(
                spec=adapter,
                c_source_path=c_src,
                build_dir=tdir / "build",
                candidate_id="cand01",
                counterexamples=ces,
                bench_payload_path=bench_p,
            )
            self.assertTrue(tel.compiled, tel.compile_error)
            self.assertTrue(tel.ubsan_passed, tel.ubsan_error)
            self.assertTrue(tel.guard_passed, tel.failed_case)
            self.assertTrue(tel.correctness_passed, tel.failed_case)
            self.assertIsNotNone(tel.median_ms)
            self.assertGreater(tel.median_ms or 0.0, 0.0)

            exp_files = export_static_library(c_src, tdir / "export", adapter.kspec)
            self.assertTrue(exp_files["static_lib"].is_file())
            self.assertTrue(exp_files["header"].is_file())
            self.assertTrue(exp_files["rust_ffi"].is_file())
            ffi_txt = exp_files["rust_ffi"].read_text(encoding="utf-8")
            self.assertNotIn("//!", ffi_txt, "Inner doc comments break multi-file include!() in Rust")
            self.assertIn("extern \"C\"", ffi_txt)

    def test_f32_scalar_oracle_quantization(self) -> None:
        """f32 scalar inputs passed to Python oracle must match IEEE-754 float32 ABI value received by C."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text(
                "import math\n"
                "def log_scaled(s):\n"
                "    return {'out': math.log(s * 1e45)}\n",
                encoding="utf-8",
            )
            sp = tdir / "sp.json"
            sp.write_text(
                """{
  "id": "test_f32_scalar",
  "title": "Test f32 scalar quantization",
  "symbol_name": "test_f32_scalar_k",
  "quadrant": "TEST",
  "domain_tags": ["dsp"],
  "oracle_file": "ora.py",
  "oracle_func": "log_scaled",
  "semantics_doc": "",
  "params": [
    {"name": "s", "kind": "scalar", "dtype": "f32", "direction": "in", "min_val": 0.0, "max_val": 1.0},
    {"name": "out", "kind": "scalar", "dtype": "f64", "direction": "out"}
  ],
  "primary_workload": {"s": 0.5},
  "scale_workload": {"s": 0.5},
  "verification": {"mode": "float_tol", "all_finite": true, "max_abs_err": 1e-6, "max_rmse": 1e-6, "min_pearson_corr": 0.999}
}""",
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp)
            import math
            subnorm_f32 = ctypes.c_float(1e-43).value
            res = adapter.run_python_oracle({"s": 1e-43})
            self.assertAlmostEqual(res["out"], math.log(subnorm_f32 * 1e45), places=12)

    def test_token_ledger_efficiency_metrics(self) -> None:
        ledger = TokenLedger()
        r1 = ledger.record(
            tier="fast",
            model_label="Gemini 4 Neon (Low)",
            role="single_shot_translator",
            island="single_shot",
            generation=0,
            ok=True,
            latency_s=5.0,
            prompt_tokens=800,
            completion_tokens=400,
            reasoning_tokens=0,
            total_tokens=1200,
            prompt_chars=3000,
            completion_chars=1500,
            usage_source="estimated",
        )
        ledger.update_call(r1.call_id, candidate_id="ss_01", outcome="pass")

        r2 = ledger.record(
            tier="frontier",
            model_label="Gemini 4 Neon (Medium)",
            role="avx512_fma_architect",
            island="island_avx512_fma",
            generation=1,
            ok=True,
            latency_s=15.0,
            prompt_tokens=1500,
            completion_tokens=900,
            reasoning_tokens=0,
            total_tokens=2400,
            prompt_chars=5600,
            completion_chars=3200,
            usage_source="estimated",
        )
        ledger.update_call(r2.call_id, candidate_id="simd_02", outcome="pass")

        r3 = ledger.record(
            tier="redteam",
            model_label="Claude-Opus-5.5-Medium",
            role="red_team_breaker",
            island="red_team:island_avx512_fma",
            generation=1,
            ok=True,
            latency_s=20.0,
            prompt_tokens=1600,
            completion_tokens=500,
            reasoning_tokens=0,
            total_tokens=2100,
            prompt_chars=6000,
            completion_chars=1800,
            usage_source="estimated",
        )
        ledger.update_call(r3.call_id, candidate_id="simd_02", outcome="red_team_pass")

        s = ledger.summarize(
            champion_speedup_vs_ss=4.0,
            champion_speedup_vs_py=1000.0,
            champion_lineage_ids={"ss_01", "simd_02"},
            gen1_best_ms=0.20,
            gen2_best_ms=0.16,
            gen3_best_ms=0.12,
        )
        self.assertEqual(s["total_tokens"], 5700)
        self.assertEqual(s["first_pass_valid_rate_pct"], 100.0)
        self.assertEqual(s["gen2_marginal_gain_x"], 1.25)
        self.assertEqual(s["gen3_best_ms"], 0.12)
        self.assertIn("Claude Opus 5.5 (Medium)", s["by_model"])
        self.assertNotIn("Claude-Opus-5.5-Medium", s["by_model"])
        self.assertGreater(estimate_tokens("int32_t x = 0x1234; // 测试"), 5)

    def test_mutable_static_globals_rejected_while_static_const_allowed(self) -> None:
        """Compiler & exporter must reject non-reentrant mutable static/global state (.bss/.data/.common)."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            bad_c = tdir / "bad_static.c"
            bad_c.write_text(
                "#include <stdint.h>\n"
                "static float s_scratch[1024];\n"
                "__declspec(dllexport) int32_t k_fn(float* x, int32_t n) {\n"
                "    if (n <= 0 || n > 1024 || !x) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) s_scratch[i] = x[i];\n"
                "    for (int32_t i = 0; i < n; ++i) x[i] = s_scratch[n - 1 - i] * 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            art_bad = compile_and_analyze(bad_c, tdir / "b1", "bad01", symbol_name="k_fn")
            self.assertFalse(art_bad.compiled)
            self.assertIn("s_scratch", art_bad.compile_error)

            good_c = tdir / "good_const.c"
            good_c.write_text(
                "#include <stdint.h>\n"
                "static const float K_LUT[4] = {1.0f, 2.0f, 3.0f, 4.0f};\n"
                "__declspec(dllexport) int32_t k_fn(float* x, int32_t n) {\n"
                "    if (n <= 0 || !x) return -1;\n"
                "    x[0] = x[0] * K_LUT[n & 3];\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            art_good = compile_and_analyze(good_c, tdir / "b2", "good01", symbol_name="k_fn")
            self.assertTrue(art_good.compiled, art_good.compile_error)

    def test_canary_buffer_pool_misalignment(self) -> None:
        """misalign=True must offset buffer pointers off 16/32/64-byte SIMD boundaries while preserving canaries."""
        kspec = GenericKernelSpec(
            id="t_align",
            title="Test Alignment",
            symbol_name="t_align_k",
            quadrant="TEST",
            domain_tags=[],
            params=[
                ParamSpec(name="buf", kind="buffer", dtype="f32", direction="inout", len_expr="n"),
                ParamSpec(name="n", kind="scalar", dtype="i32", direction="in"),
            ],
            oracle_file="dummy.py",
            oracle_func="dummy",
            semantics_doc="",
            primary_workload={"n": 16},
            scale_workload={"n": 32},
            primary_label="p",
            scale_label="s",
            scale_ratio_name="s/p",
            throughput_unit="M/s",
            throughput_work_expr="n / 1e6",
        )
        inp = {"n": 8, "buf": {"len": 8, "b64": encode_typed_array([1.0] * 8, "f32")}}
        pool_mis = CanaryBufferPool(kspec, inp, misalign=True)
        addr_mis = ctypes.cast(pool_mis.call_args[0], ctypes.c_void_p).value
        self.assertIsNotNone(addr_mis)
        self.assertEqual(addr_mis % 4, 0)
        self.assertNotEqual(addr_mis % 16, 0)

        pool_al = CanaryBufferPool(kspec, inp, misalign=False)
        addr_al = ctypes.cast(pool_al.call_args[0], ctypes.c_void_p).value
        self.assertEqual(addr_al % 64, 0)

    def test_find_writable_globals_fail_closed_and_symbol_types(self) -> None:
        """`find_writable_globals`, `compile_and_analyze`, and `export_static_library` must fail closed if `llvm-nm` fails."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)

            # 1. Missing object file -> RuntimeError
            with self.assertRaises(RuntimeError):
                find_writable_globals(tdir / "does_not_exist.o")

            # 2. Invalid/corrupt object file (`llvm-nm` non-zero exit code) -> RuntimeError
            corrupt_obj = tdir / "corrupt.o"
            corrupt_obj.write_bytes(b"not a valid COFF/ELF object")
            with self.assertRaises(RuntimeError):
                find_writable_globals(corrupt_obj)

            # 3. Missing `llvm-nm` binary (`OSError` / `FileNotFoundError`) -> RuntimeError
            valid_c = tdir / "valid.c"
            valid_c.write_text(
                "#include <stdint.h>\n"
                "#ifdef _WIN32\n#define T_EXP __declspec(dllexport)\n#else\n#define T_EXP __attribute__((visibility(\"default\")))\n#endif\n"
                "T_EXP int32_t k_ok(float* x, int32_t n) {\n"
                "    if (n < 0 || (n > 0 && !x)) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) x[i] *= 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            valid_obj = tdir / "valid.o"
            pic_f = [] if sys.platform == "win32" else ["-fPIC"]
            subprocess.run(["clang", "-c", "-O2", *pic_f, str(valid_c), "-o", str(valid_obj)], check=True)
            self.assertEqual(find_writable_globals(valid_obj), [])

            with self.assertRaises(RuntimeError):
                find_writable_globals(valid_obj, nm_executable="__nonexistent_llvm_nm_exe__")

            # 4. TimeoutExpired on `llvm-nm` -> RuntimeError
            with mock.patch(
                "compiler_swarm.toolchain.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd=["llvm-nm"], timeout=15),
            ):
                with self.assertRaises(RuntimeError):
                    find_writable_globals(valid_obj)

            # 5. Symbol types `b/B/d/D/c/C/s/S/g/G/u/v/V` flagged, while `U`, `R`, `r`, `T`, `t`, `@feat.00`, `.bss` section headers allowed
            fake_nm_stdout = "\n".join(
                [
                    "00000000 a @feat.00",
                    "00000000 b .bss",
                    "00000000 d .data",
                    "00000000 T k_ok",
                    "00000040 t local_helper",
                    "00000080 R K_READONLY_TABLE",
                    "000000c0 r k_local_const",
                    "         U malloc",
                    "         U free",
                    "00000000 s small_bss_local",
                    "00000008 S small_bss_global",
                    "00000010 g small_data_local",
                    "00000018 G small_data_global",
                    "00000020 u gnu_unique_global",
                    "00000028 c common_local",
                    "00000030 v elf_weak_obj_local",
                    "00000038 V elf_weak_obj_global",
                    "00000040 d .compoundliteral",
                    "00000048 D .weak.g_var.default.k_ok",
                ]
            )
            fake_ok = subprocess.CompletedProcess(args=["llvm-nm"], returncode=0, stdout=fake_nm_stdout, stderr="")
            with mock.patch("compiler_swarm.toolchain.subprocess.run", return_value=fake_ok):
                flagged = find_writable_globals(valid_obj)
            self.assertEqual(
                flagged,
                [
                    "small_bss_local",
                    "small_bss_global",
                    "small_data_local",
                    "small_data_global",
                    "gnu_unique_global",
                    "common_local",
                    "elf_weak_obj_local",
                    "elf_weak_obj_global",
                    ".compoundliteral",
                    ".weak.g_var.default.k_ok",
                ],
            )

            # 5b. `llvm-readobj` failure also fails closed
            with self.assertRaises(RuntimeError):
                find_writable_globals(valid_obj, readobj_executable="__nonexistent_llvm_readobj_exe__")

            # 5c. Real Clang bypass resistance: C99 file-scope compound literal, weak mutable global,
            #     dot/at asm-labeled mutable globals, and anonymous inline-asm `.data` storage
            for bypass_name, bypass_src in (
                (
                    "compound_lit",
                    "#include <stdint.h>\n"
                    "static float * const g_ptr = (float[64]){1.0f, 2.0f};\n"
                    "__declspec(dllexport) int32_t k_ok(int32_t i) { g_ptr[i & 63] += 1.0f; return 0; }\n",
                ),
                (
                    "weak_mut",
                    "#include <stdint.h>\n"
                    "__attribute__((weak)) float g_weak[64] = {1.0f};\n"
                    "__declspec(dllexport) int32_t k_ok(int32_t i) { g_weak[i & 63] += 1.0f; return 0; }\n",
                ),
                (
                    "dot_asm_sym",
                    "#include <stdint.h>\n"
                    "static float g_dot[64] __asm__(\".dot_rw_buf\");\n"
                    "__declspec(dllexport) int32_t k_ok(int32_t i) { g_dot[i & 63] += 1.0f; return 0; }\n",
                ),
                (
                    "anon_inline_asm_data",
                    "#include <stdint.h>\n"
                    "__asm__(\".data\\n.Lanon_rw:\\n.zero 128\\n.text\\n\");\n"
                    "__declspec(dllexport) int32_t k_ok(int32_t x) {\n"
                    "    int32_t r;\n"
                    "    __asm__ volatile(\"addl $1, .Lanon_rw(%%rip); movl .Lanon_rw(%%rip), %0\" : \"=r\"(r) : \"r\"(x) : \"memory\");\n"
                    "    return r;\n"
                    "}\n",
                ),
            ):
                bp_c = tdir / f"{bypass_name}.c"
                bp_c.write_text(bypass_src, encoding="utf-8")
                art_bp = compile_and_analyze(bp_c, tdir / f"b_{bypass_name}", bypass_name, symbol_name="k_ok")
                self.assertFalse(art_bp.compiled, f"{bypass_name} mutable global bypass must be rejected")

            # 6. `compile_and_analyze` & `export_static_library` reject build when `llvm-nm` fails
            real_run = subprocess.run

            def _fail_nm_only(cmd, *args, **kwargs):
                if cmd and "llvm-nm" in str(cmd[0]):
                    return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="simulated nm failure")
                return real_run(cmd, *args, **kwargs)

            with mock.patch("compiler_swarm.toolchain.subprocess.run", side_effect=_fail_nm_only):
                art_fail = compile_and_analyze(valid_c, tdir / "b_nm_fail", "cand_nm_fail", symbol_name="k_ok")
                self.assertFalse(art_fail.compiled)
                self.assertIn("fail-closed", art_fail.compile_error)

                kspec = GenericKernelSpec(
                    id="t_nm",
                    title="Test NM Fail-Closed",
                    symbol_name="k_ok",
                    quadrant="TEST",
                    domain_tags=[],
                    params=[
                        ParamSpec(name="x", kind="buffer", dtype="f32", direction="inout", len_expr="n"),
                        ParamSpec(name="n", kind="scalar", dtype="i32", direction="in"),
                    ],
                    oracle_file="dummy.py",
                    oracle_func="dummy",
                    semantics_doc="",
                    primary_workload={"n": 8},
                    scale_workload={"n": 16},
                    primary_label="p",
                    scale_label="s",
                    scale_ratio_name="s/p",
                    throughput_unit="M/s",
                    throughput_work_expr="n / 1e6",
                )
                exp_dir = tdir / "exp_nm_fail"
                exp_dir.mkdir(parents=True, exist_ok=True)
                stale_lib = exp_dir / "libk_ok.a"
                stale_lib.write_bytes(b"stale")
                with self.assertRaises(RuntimeError):
                    export_static_library(valid_c, exp_dir, kspec)
                self.assertFalse(stale_lib.exists(), "Stale static archive must be removed on rejected export")
                self.assertFalse((exp_dir / "k_ok.o").exists(), "Partial .o must also be removed on rejected export")

    def test_worker_thread_exceptions_and_hang_fail_closed(self) -> None:
        """Unhandled exceptions or hung threads inside 4-thread `run_verify` / `run_benchmark` checks must fail closed."""
        # 1. Pre-barrier exception aborts sibling threads immediately without waiting 10s
        t0 = time.monotonic()

        def _pre_barrier_crash(tid: int, barrier: threading.Barrier) -> str | None:
            if tid == 1:
                raise ValueError("pre-barrier thread explosion")
            barrier.wait()
            return None

        err = _run_concurrent_workers(4, _pre_barrier_crash, barrier_timeout=5.0, join_timeout=5.0)
        elapsed = time.monotonic() - t0
        self.assertIsNotNone(err)
        self.assertIn("ValueError: pre-barrier thread explosion", err or "")
        self.assertLess(elapsed, 1.5, "barrier.abort() must unblock sibling threads immediately")

        # 1b. Pre-barrier hung thread must prioritize hung-thread reporting over sibling BrokenBarrierError AND set any_alive=True
        release_pre_hang = threading.Event()

        def _pre_barrier_hang(tid: int, barrier: threading.Barrier) -> str | None:
            if tid == 3:
                release_pre_hang.wait(timeout=2.0)
                return None
            barrier.wait()
            return None

        try:
            hang_err, any_alive = _run_concurrent_workers_ex(
                4, _pre_barrier_hang, barrier_timeout=0.08, join_timeout=0.20
            )
            self.assertTrue(any_alive, "Pre-barrier hung thread must report any_alive=True so FreeLibrary is skipped")
            self.assertIsNotNone(hang_err)
            self.assertIn("remained alive", hang_err or "")
            self.assertIn("[3]", hang_err or "")
        finally:
            release_pre_hang.set()

        # 2. End-to-end `run_verify` and `run_benchmark` thread exception + hung-thread fail-closed checks
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text(
                "def dbl(x, n):\n    return {'y': [v * 2.0 for v in x]}\n",
                encoding="utf-8",
            )
            sp = tdir / "sp.json"
            sp.write_text(
                json.dumps(
                    {
                        "id": "t_mt_failclosed",
                        "title": "Test MT Fail Closed",
                        "symbol_name": "dbl_kernel",
                        "quadrant": "TEST",
                        "domain_tags": ["dsp"],
                        "oracle_file": "ora.py",
                        "oracle_func": "dbl",
                        "semantics_doc": "",
                        "params": [
                            {"name": "x", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n"},
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 1024, "role": "length"},
                            {"name": "y", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n"},
                        ],
                        "primary_workload": {"n": 16},
                        "scale_workload": {"n": 32},
                    }
                ),
                encoding="utf-8",
            )
            c_src = tdir / "dbl.c"
            c_src.write_text(
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t dbl_kernel(const float* x, int32_t n, float* y) {\n"
                "    if (n < 0 || n > 1024) return -1;\n"
                "    if (n > 0 && (!x || !y)) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) y[i] = x[i] * 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp)
            art = compile_and_analyze(c_src, tdir / "build", "c01", symbol_name="dbl_kernel")
            self.assertTrue(art.compiled and art.release_dll is not None)
            ces = adapter.build_seed_counterexamples()
            cases_p = tdir / "cases.json"
            from dataclasses import asdict
            cases_p.write_text(json.dumps([asdict(c) for c in ces]), encoding="utf-8")
            bench_p = tdir / "bench.json"
            adapter.prepare_benchmark_payloads(bench_p)

            # Baseline sanity: passes cleanly
            v_ok = run_verify(adapter.worker_spec_key, art.release_dll, cases_p)
            self.assertTrue(v_ok["correctness_passed"], v_ok)
            b_ok = run_benchmark(adapter.worker_spec_key, art.release_dll, bench_p)
            self.assertTrue(b_ok["ok"], b_ok)

            # Inject an unhandled exception only when running on a worker thread (`ivaldi-mt-*`)
            orig_call_dll = adapter.call_dll

            def _exploding_call_dll(fn, inputs):
                if threading.current_thread().name == "ivaldi-mt-2":
                    raise RuntimeError("simulated worker thread crash in call_dll")
                return orig_call_dll(fn, inputs)

            with mock.patch("compiler_swarm.worker._resolve_spec", return_value=adapter):
                with mock.patch.object(adapter, "call_dll", side_effect=_exploding_call_dll):
                    v_boom = run_verify(adapter.worker_spec_key, art.release_dll, cases_p)
                self.assertFalse(v_boom["correctness_passed"])
                self.assertIn("simulated worker thread crash in call_dll", v_boom["failed_case"])

                # Inject an unhandled exception in `run_benchmark`'s 4-thread gate
                orig_invoke_prep = adapter.invoke_bench_prepared

                def _exploding_invoke_prep(fn, prepared):
                    if threading.current_thread().name == "ivaldi-mt-1":
                        raise RuntimeError("simulated benchmark worker thread crash")
                    return orig_invoke_prep(fn, prepared)

                with mock.patch.object(adapter, "invoke_bench_prepared", side_effect=_exploding_invoke_prep):
                    b_boom = run_benchmark(adapter.worker_spec_key, art.release_dll, bench_p)
                self.assertFalse(b_boom["ok"])
                self.assertIn("simulated benchmark worker thread crash", b_boom["failed_case"])

                # Inject a hung worker thread in `run_verify` -> must fail closed after join timeout
                release_hung = threading.Event()

                def _hanging_call_dll(fn, inputs):
                    if threading.current_thread().name == "ivaldi-mt-3":
                        release_hung.wait(timeout=3.0)
                    return orig_call_dll(fn, inputs)

                try:
                    with mock.patch.object(adapter, "call_dll", side_effect=_hanging_call_dll):
                        v_hang = run_verify(
                            adapter.worker_spec_key,
                            art.release_dll,
                            cases_p,
                            mt_barrier_timeout=0.15,
                            mt_join_timeout=0.25,
                        )
                    self.assertFalse(v_hang["correctness_passed"])
                    self.assertIn("timed out", v_hang["failed_case"])
                finally:
                    release_hung.set()

    def test_post_hot_loop_canary_and_mutation_detection(self) -> None:
        """`run_benchmark` must catch input mutation or canary corruption that manifests during `invoke_bench_hot`."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text(
                "def copy_scale(x, n):\n    return {'y': [v * 2.0 for v in x]}\n",
                encoding="utf-8",
            )
            sp = tdir / "sp.json"
            sp.write_text(
                json.dumps(
                    {
                        "id": "t_hot_mutation",
                        "title": "Test Hot-Loop Mutation Detection",
                        "symbol_name": "hot_mut_kernel",
                        "quadrant": "TEST",
                        "domain_tags": ["dsp"],
                        "oracle_file": "ora.py",
                        "oracle_func": "copy_scale",
                        "semantics_doc": "",
                        "params": [
                            {"name": "x", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n"},
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 1024, "role": "length"},
                            {"name": "y", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n"},
                        ],
                        "primary_workload": {"n": 32},
                        "scale_workload": {"n": 64},
                        "verification": {
                            "mode": "float_tol",
                            "all_finite": True,
                            "max_abs_err": 1e-3,
                            "max_rmse": 1e-3,
                            "min_pearson_corr": 0.99,
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Buggy C kernel casts away `const` and nudges `x[0] += 1e-4f` on every call:
            # passes 3-call warmup (`3e-4 <= 1e-3`) and 4-call MT check (`4e-4 <= 1e-3`),
            # but drifts far past `1e-3` over `9 * 300` hot-loop calls!
            bad_c = tdir / "bad_mut.c"
            bad_c.write_text(
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t hot_mut_kernel(const float* x, int32_t n, float* y) {\n"
                "    if (n < 1 || n > 1024 || !x || !y) return -1;\n"
                "    float* xm = (float*)x;\n"
                "    xm[0] += 1.0e-4f;\n"
                "    for (int32_t i = 0; i < n; ++i) y[i] = xm[i] * 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp)
            art_bad = compile_and_analyze(bad_c, tdir / "b_mut", "mut01", symbol_name="hot_mut_kernel")
            self.assertTrue(art_bad.compiled and art_bad.release_dll is not None)
            bench_p = tdir / "bench.json"
            adapter.prepare_benchmark_payloads(bench_p)

            res_mut = run_benchmark(adapter.worker_spec_key, art_bad.release_dll, bench_p)
            self.assertFalse(res_mut["ok"], "Const-input mutation must be caught fail-closed")
            self.assertIn("illegally mutated in-place", res_mut["failed_case"])

            # Also verify a bug that ONLY manifests during `invoke_bench_hot` (passing 4-thread + warmup cleanly)
            # is specifically caught by the post-hot-loop sanity check (`Post-hot-loop` in failed_case)
            clean_c = tdir / "clean.c"
            clean_c.write_text(
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t hot_mut_kernel(const float* x, int32_t n, float* y) {\n"
                "    if (n < 1 || n > 1024 || !x || !y) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) y[i] = x[i] * 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            art_clean = compile_and_analyze(clean_c, tdir / "b_clean", "clean01", symbol_name="hot_mut_kernel")
            self.assertTrue(art_clean.compiled and art_clean.release_dll is not None)
            orig_hot = adapter.invoke_bench_hot

            def _mutate_const_in_only_during_hot_loop(fn, prepared):
                sink = orig_hot(fn, prepared)
                _, cbuf_in, blen_in, data_off_in, _ = prepared.in_buffers_canary[0]
                if blen_in > 0:
                    cbuf_in[data_off_in] = bytes([cbuf_in.raw[data_off_in] ^ 0xFF])
                return sink

            with mock.patch("compiler_swarm.worker._resolve_spec", return_value=adapter):
                with mock.patch.object(adapter, "invoke_bench_hot", side_effect=_mutate_const_in_only_during_hot_loop):
                    res_hot_in = run_benchmark(adapter.worker_spec_key, art_clean.release_dll, bench_p)
            self.assertFalse(res_hot_in["ok"])
            self.assertIn("Post-hot-loop", res_hot_in["failed_case"])
            self.assertIn("illegally mutated in-place", res_hot_in["failed_case"])

            def _corrupt_canary_in_hot_loop(fn, prepared):
                sink = orig_hot(fn, prepared)
                _, cbuf, blen, data_offset = prepared.out_buffers[0]
                cbuf[data_offset + blen * 4] = b"\x00"  # overwrite first byte of POST_CANARY
                return sink

            with mock.patch("compiler_swarm.worker._resolve_spec", return_value=adapter):
                with mock.patch.object(adapter, "invoke_bench_hot", side_effect=_corrupt_canary_in_hot_loop):
                    res_can = run_benchmark(adapter.worker_spec_key, art_clean.release_dll, bench_p)
            self.assertFalse(res_can["ok"])
            self.assertIn("Post-hot-loop memory canary corrupted", res_can["failed_case"])

            # Non-zero return code during timed `invoke_bench_hot` must fail closed even if buffers still hold warmup output
            def _hot_nonzero_rc(fn, prepared):
                sink = orig_hot(fn, prepared)
                prepared.hot_bad_rc = -1
                prepared.hot_bad_rc_count += 1
                return sink

            with mock.patch("compiler_swarm.worker._resolve_spec", return_value=adapter):
                with mock.patch.object(adapter, "invoke_bench_hot", side_effect=_hot_nonzero_rc):
                    res_rc = run_benchmark(adapter.worker_spec_key, art_clean.release_dll, bench_p)
            self.assertFalse(res_rc["ok"])
            self.assertIn("unexpected non-zero rc=-1", res_rc["failed_case"])

            # Output-memoization / stale-`out` short-circuit (`if (y[0] == x[0]*2) return 0;`) must be caught by output scrubbing
            stale_c = tdir / "stale_out.c"
            stale_c.write_text(
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t hot_mut_kernel(const float* x, int32_t n, float* y) {\n"
                "    if (n < 1 || n > 1024 || !x || !y) return -1;\n"
                "    if (y[0] == x[0] * 2.0f) return 0;\n"
                "    for (int32_t i = 0; i < n; ++i) y[i] = x[i] * 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            art_stale = compile_and_analyze(stale_c, tdir / "b_stale", "stale01", symbol_name="hot_mut_kernel")
            self.assertTrue(art_stale.compiled and art_stale.release_dll is not None)
            res_stale = run_benchmark(adapter.worker_spec_key, art_stale.release_dll, bench_p)
            self.assertFalse(res_stale["ok"], "Stale-output memoization shortcut must fail closed")

            # Silent scratch write into unused element of `const` `in` buffer must be caught even when `y` output is exact
            (tdir / "ora_first.py").write_text(
                "def first_broadcast(x, n):\n    return {'y': [x[0] * 2.0 for _ in range(n)]}\n",
                encoding="utf-8",
            )
            sp_first = tdir / "sp_first.json"
            sp_first.write_text(
                json.dumps(
                    {
                        "id": "t_const_in_immut",
                        "title": "Test Const Input Immutability",
                        "symbol_name": "const_mut_k",
                        "quadrant": "TEST",
                        "domain_tags": ["dsp"],
                        "oracle_file": "ora_first.py",
                        "oracle_func": "first_broadcast",
                        "semantics_doc": "",
                        "params": [
                            {"name": "x", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n"},
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 2, "max_val": 256, "role": "length"},
                            {"name": "y", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n"},
                        ],
                        "primary_workload": {"n": 16},
                        "scale_workload": {"n": 32},
                    }
                ),
                encoding="utf-8",
            )
            const_mut_c = tdir / "const_mut.c"
            const_mut_c.write_text(
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t const_mut_k(const float* x, int32_t n, float* y) {\n"
                "    if (n < 2 || n > 256 || !x || !y) return -1;\n"
                "    ((float*)x)[n - 1] = 42.0f;\n"
                "    for (int32_t i = 0; i < n; ++i) y[i] = x[0] * 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            adapter_first = GenericBenchmarkAdapter.from_json_file(sp_first)
            art_cm = compile_and_analyze(const_mut_c, tdir / "b_cm", "cm01", symbol_name="const_mut_k")
            self.assertTrue(art_cm.compiled and art_cm.release_dll is not None)
            from dataclasses import asdict
            cases_first = tdir / "cases_first.json"
            cases_first.write_text(json.dumps([asdict(c) for c in adapter_first.build_seed_counterexamples()]), encoding="utf-8")
            bench_first = tdir / "bench_first.json"
            adapter_first.prepare_benchmark_payloads(bench_first)
            v_cm = run_verify(adapter_first.worker_spec_key, art_cm.release_dll, cases_first)
            self.assertFalse(v_cm["correctness_passed"])
            self.assertIn("illegally mutated in-place", v_cm["failed_case"])
            b_cm = run_benchmark(adapter_first.worker_spec_key, art_cm.release_dll, bench_first)
            self.assertFalse(b_cm["ok"])
            self.assertIn("illegally mutated in-place", b_cm["failed_case"])

    def test_ubsan_extra_release_flags_parity_and_branch_regex_excludes_cmov(self) -> None:
        """`extra_release_flags` must be forwarded to UBSan builds too, and `_BRANCH_RE` must ignore `cmov`."""
        for br_line in ("7b:\tje\t0x126", "11:\tcall\t0x16", "c0:\tret", "jmp 0x40", "jne 0x80", "jrcxz 0x10", "30:\tbnd jmp\t0x90", "loop 0x20"):
            self.assertIsNotNone(_BRANCH_RE.search(br_line), f"Expected branch match on {br_line!r}")
        for non_br in (
            "20:\tcmove\teax, edx",
            "24:\tcmovne\tr8, r9",
            "cmovge ecx, esi",
            "fcmovb st(0), st(1)",
            "vmovaps zmm0, zmm1",
            "40:\tvmovaps\tzmm0, zmmword ptr [rip + 0x100] # 0x148 <jp>",
            "44:\tlea\trax, [rip + 0x80] # 0xcc <call.0>",
            "48:\tmov\teax, dword ptr [rip + 0x20] # <ret>",
        ):
            self.assertIsNone(_BRANCH_RE.search(non_br), f"Branchless instruction {non_br!r} must NOT match _BRANCH_RE")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            c_flag = tdir / "flag_parity.c"
            c_flag.write_text(
                "#include <stdint.h>\n"
                "#ifndef IVALDI_FLAG_PARITY_CHECK\n"
                "#error \"extra_release_flags was not forwarded to this compilation pass!\"\n"
                "#endif\n"
                "__declspec(dllexport) int32_t flag_k(int32_t x) {\n"
                "    return (x >= 0) ? 0 : -1;\n"
                "}\n",
                encoding="utf-8",
            )
            art = compile_and_analyze(
                c_flag,
                tdir / "build",
                "fp01",
                symbol_name="flag_k",
                extra_release_flags=["-DIVALDI_FLAG_PARITY_CHECK=1", "-fno-fast-math"],
            )
            self.assertTrue(art.compiled, art.compile_error)
            self.assertIsNotNone(art.release_dll)
            self.assertIsNotNone(art.ubsan_dll)


if __name__ == "__main__":
    unittest.main()
