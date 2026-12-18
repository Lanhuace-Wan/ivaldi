"""Unit & Integration Tests for Ivaldi Route-A LLVM IR (`opt`) Pass Orchestration & `llvm-mca` Pipeline."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from compile_ir import _extract_plans_from_llm, _rank_key_runtime, _rank_key_static
from compiler_swarm.ir_pipeline import (
    IRCandidateResult,
    MCATelemetry,
    _annotate_hot_loop_for_mca,
    _checksums_match,
    _extract_func_asm_lines,
    _strip_optnone_from_ir,
    compile_ir_with_plan,
    emit_raw_ir,
    evaluate_ir_candidate,
    extract_function_ir,
    parse_mca_output,
    rebuild_from_ir_lockfile,
    summarize_ir_module,
    validate_candidate_id,
    validate_frontend_flags,
    validate_link_flags,
    validate_mcpu_mattr,
    validate_opt_plan,
    validate_pass_pipeline,
    write_ir_lockfile,
)
from compiler_swarm.toolchain import (
    _LLVM_VER_RE,
    resolve_llvm_ir_tools,
    resolve_rustc_tool,
    resolve_toolchain,
)

try:
    _IR_TOOLS = resolve_llvm_ir_tools()
except Exception:
    _IR_TOOLS = None

try:
    _RUSTC_INFO = resolve_rustc_tool()
except Exception:
    _RUSTC_INFO = None


def _is_rustc_ir_compatible() -> bool:
    if _RUSTC_INFO is None or _IR_TOOLS is None:
        return False
    ver = _RUSTC_INFO[1]
    if ver == "unknown":
        return True
    try:
        return int(ver.split(".", 1)[0]) <= _IR_TOOLS.llvm_major_minor[0]
    except ValueError:
        return True


_RUSTC_COMPATIBLE = _is_rustc_ir_compatible()


class TestIRPassSecurityValidation(unittest.TestCase):
    def test_valid_complex_pipelines(self) -> None:
        valid_cases = [
            "default<O3>",
            "default<O2>",
            "function(sroa,early-cse<memssa>,instcombine,simplifycfg,loop-mssa(licm),loop(loop-rotate,indvars,loop-unroll<O3;full-unroll-max=8>),loop-vectorize,slp-vectorizer,gvn,dce)",
            "module(inline,function(mem2reg,loop-mssa(licm),loop(loop-rotate,loop-unroll),loop-vectorize,adce)),default<O3>",
            "function(require<domtree;loops>,loop(loop-rotate,licm),invalidate<loops>)",
        ]
        for p in valid_cases:
            self.assertEqual(validate_pass_pipeline(p), p)

    def test_rejects_disallowed_passes_and_injections(self) -> None:
        bad_cases = [
            "",
            "   ",
            "default<O9>",
            "default<O3>;rm -rf /",
            "function(print)",
            "function(dot-cfg)",
            "function(load-pass-plugin)",
            "function(sroa,unknown-evil-pass)",
            "function(sroa,instcombine<fast-math>)",
            "function(sroa",
            "function(sroa))",
            "function()",
            "function(sroa,)",
            "sroa(mem2reg)",  # sroa is not an adaptor
            "function(loop(loop(loop(loop(loop(loop(loop(loop(licm)))))))))",  # depth > 8
            "function(require<evil-analysis>)",
            "repeat<99>(function(sroa))",
            "module(openmp-opt)",
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError, msg=f"Should have rejected pipeline: {bad!r}"):
                validate_pass_pipeline(bad)

    def test_opt_and_llc_flag_allowlists(self) -> None:
        plan = validate_opt_plan(
            "default<O3>",
            opt_flags=["-unroll-threshold=800", "-force-vector-width=8", "-unroll-allow-partial=true"],
            llc_flags=["-O3", "-align-all-blocks=5", "-misched-cluster=true"],
            rationale="test valid plan",
        )
        self.assertEqual(plan.passes, "default<O3>")
        self.assertIn("-unroll-threshold=800", plan.opt_flags)
        self.assertIn("-align-all-blocks=5", plan.llc_flags)

        # Bare bool normalization produces identical canonical_key
        p_bare = validate_opt_plan("default<O3>", opt_flags=["-unroll-runtime"])
        p_explicit = validate_opt_plan("default<O3>", opt_flags=["-unroll-runtime=true"])
        self.assertEqual(p_bare.opt_flags, ["-unroll-runtime=true"])
        self.assertEqual(p_bare.canonical_key(), p_explicit.canonical_key())

        # Out-of-range integer
        with self.assertRaises(ValueError):
            validate_opt_plan("default<O3>", opt_flags=["-unroll-threshold=999999"])
        # Invalid enum
        with self.assertRaises(ValueError):
            validate_opt_plan("default<O3>", opt_flags=["-force-vector-width=7"])
        # Unsafe / unknown flags
        for bad_opt in (
            ["-load-pass-plugin=/tmp/evil.so"],
            ["-enable-unsafe-fp-math"],
            ["-ffast-math"],
            ["-unroll-threshold=100;echo"],
            ["-unroll-threshold=100", "-unroll-threshold=200"],  # duplicate
        ):
            with self.assertRaises(ValueError, msg=f"Should have rejected opt_flags: {bad_opt!r}"):
                validate_opt_plan("default<O3>", opt_flags=bad_opt)

        for bad_llc in (
            ["-mtriple=evil"],
            ["-O3=1"],
            ["-align-all-blocks=12"],
            ["-O2", "-O3"],  # mutually exclusive
        ):
            with self.assertRaises(ValueError, msg=f"Should have rejected llc_flags: {bad_llc!r}"):
                validate_opt_plan("default<O3>", llc_flags=bad_llc)

    def test_frontend_link_candidate_and_cpu_allowlists(self) -> None:
        self.assertEqual(
            validate_frontend_flags(["-std=c11", "-DFOO=42", "-Wall", "-fno-math-errno"], "c"),
            ["-std=c11", "-DFOO=42", "-Wall", "-fno-math-errno"],
        )
        self.assertEqual(
            validate_frontend_flags(["--edition=2021", "--cfg=simd_fast"], "rust"),
            ["--edition=2021", "--cfg=simd_fast"],
        )
        for bad_c in (
            ["-fpass-plugin=/tmp/evil.so"],
            ["-fplugin=/tmp/evil.so"],
            ["-Xclang"],
            ["-mllvm"],
            ["-ffast-math"],
            ["-Ofast"],
            ["@/etc/passwd"],
            ["-include"],
            ["-o"],
        ):
            with self.assertRaises(ValueError, msg=f"Should reject C frontend flag {bad_c!r}"):
                validate_frontend_flags(bad_c, "c")

        for bad_rs in (
            ["-Zunstable-options"],
            ["--emit=asm=/tmp/pwn"],
            ["-Cllvm-args=-enable-unsafe-fp-math"],
            ["@args.txt"],
        ):
            with self.assertRaises(ValueError, msg=f"Should reject Rust frontend flag {bad_rs!r}"):
                validate_frontend_flags(bad_rs, "rust")

        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(
                validate_link_flags(["-lm", "-pthread", f"-L{td}"]),
                ["-lm", "-pthread", f"-L{Path(td).resolve()}"],
            )
        for bad_link in (
            ["-fplugin=/tmp/evil.so"],
            ["-fuse-ld=/tmp/evil"],
            ["-Wl,--wrap=main"],
            ["-ffast-math"],
            ["-Xclang"],
            ["-L/this/dir/definitely/does/not/exist_99999"],
        ):
            with self.assertRaises(ValueError, msg=f"Should reject link flag {bad_link!r}"):
                validate_link_flags(bad_link)

        self.assertEqual(validate_candidate_id("ir_01_vectorize"), "ir_01_vectorize")
        for bad_cid in ("../escape", "a/b", r"C:\evil", "id with space", ""):
            with self.assertRaises(ValueError, msg=f"Should reject candidate_id {bad_cid!r}"):
                validate_candidate_id(bad_cid)

        self.assertEqual(validate_mcpu_mattr("tigerlake", "+avx2,-fma"), ("tigerlake", "+avx2,-fma"))
        with self.assertRaises(ValueError):
            validate_mcpu_mattr("-evil", "")
        with self.assertRaises(ValueError):
            validate_mcpu_mattr("tigerlake", "--bad-flag")

    def test_strip_optnone_crlf_and_quoted_attributes(self) -> None:
        sample = (
            'attributes #0 = { noinline nounwind optnone uwtable "no-optnone" "foo"="optnone" "target-cpu"="x86-64" }\r\n'
        )
        cleaned, count = _strip_optnone_from_ir(sample)
        self.assertEqual(count, 1)
        self.assertNotIn(" optnone ", cleaned)
        self.assertIn('"no-optnone"', cleaned)
        self.assertIn('"foo"="optnone"', cleaned)
        self.assertIn("nounwind", cleaned)
        self.assertNotIn("\r", cleaned)

    def test_checksum_matching(self) -> None:
        self.assertTrue(_checksums_match("deadbeef", "deadbeef"))
        self.assertFalse(_checksums_match("deadbeef", "cafebabe"))
        self.assertTrue(_checksums_match("123.45600", "123.45605", rtol=1e-4, atol=1e-5))
        self.assertFalse(_checksums_match("123.456", "124.000", rtol=1e-4, atol=1e-5))
        self.assertFalse(_checksums_match("nan", "nan"))
        # 64-bit integer hash exactness (> 2^53 must NOT collide via float rounding!)
        big = 1 << 60
        self.assertTrue(_checksums_match(str(big), str(big)))
        self.assertFalse(_checksums_match(str(big), str(big + 1)))

    def test_rank_keys_never_mix_runtime_ms_and_static_cycles(self) -> None:
        plan = validate_opt_plan("default<O3>")
        rt_ok = IRCandidateResult(
            candidate_id="real_rt",
            plan=plan,
            compiled=True,
            benchmark_mode="driver",
            benchmark_ok=True,
            checksum="1.0",
            checksum_matched=True,
            median_ms=5.0,
            mca=MCATelemetry(ok=True, region_kind="hot_loop", block_rthroughput=12.0, ipc=3.0),
        )
        static_only = IRCandidateResult(
            candidate_id="static_fast_rt",
            plan=plan,
            compiled=True,
            benchmark_mode="static_mca_only",
            benchmark_ok=False,
            checksum_matched=False,
            median_ms=None,
            mca=MCATelemetry(ok=True, region_kind="hot_loop", block_rthroughput=1.5, ipc=5.0),
        )
        self.assertLess(_rank_key_runtime(rt_ok), _rank_key_runtime(static_only))
        self.assertEqual(_rank_key_runtime(rt_ok)[0], 0)
        self.assertEqual(_rank_key_runtime(static_only)[0], 1)

        # Static mode prefers hot_loop over whole_function
        static_whole = IRCandidateResult(
            candidate_id="static_whole",
            plan=plan,
            compiled=True,
            benchmark_mode="static_mca_only",
            mca=MCATelemetry(ok=True, region_kind="whole_function", block_rthroughput=1.0, ipc=6.0),
        )
        self.assertLess(_rank_key_static(static_only), _rank_key_static(static_whole))

    def test_extract_plans_from_llm_rejects_malformed_types(self) -> None:
        bad_json = '```json\n{"plans": [{"passes": "default<O3>", "opt_flags": "-O3", "llc_flags": []}]}\n```'
        self.assertEqual(_extract_plans_from_llm(bad_json), [])
        good_json = '```json\n{"plans": [{"passes": "default<O3>", "opt_flags": ["-unroll-threshold=400"], "llc_flags": ["-O3"]}]}\n```'
        parsed = _extract_plans_from_llm(good_json)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].opt_flags, ["-unroll-threshold=400"])


class TestMCAParserAndLoopAnnotator(unittest.TestCase):
    def test_parse_mca_output_extracts_metrics_and_ports(self) -> None:
        sample = """
Iterations:        100
Instructions:      4000
Total Cycles:      861
Total uOps:        4600

Dispatch Width:    6
uOps Per Cycle:    5.34
IPC:               4.65
Block RThroughput: 7.7

Cycles with backend pressure increase [ 69.57% ]
Throughput Bottlenecks:
  Resource Pressure       [ 69.22% ]
  - ICXPort0  [ 69.22% ]
  - ICXPort1  [ 68.87% ]
  - ICXPort2  [ 4.53% ]
  Data Dependencies:      [ 51.10% ]
"""
        parsed = parse_mca_output(sample)
        self.assertAlmostEqual(parsed["ipc"], 4.65)
        self.assertAlmostEqual(parsed["block_rthroughput"], 7.7)
        self.assertEqual(parsed["total_cycles"], 861)
        self.assertEqual(parsed["dispatch_width"], 6)
        self.assertAlmostEqual(parsed["backend_pressure_pct"], 69.57)
        self.assertAlmostEqual(parsed["data_dep_pct"], 51.10)
        self.assertEqual(parsed["top_bottleneck_ports"][0], ("ICXPort0", 69.22))

    def test_hot_loop_annotator_x86_and_arm64(self) -> None:
        x86_lines = [
            "my_fn:",
            "\ttestl\t%ecx, %ecx",
            "\tjle\t.LBB0_2",
            ".LBB0_1:",
            "\tvmovups\t(%rdx,%rax,4), %ymm0",
            "\tvfmadd213ps\t(%r8,%rax,4), %ymm1, %ymm0",
            "\tvmovups\t%ymm0, (%r8,%rax,4)",
            "\taddq\t$8, %rax",
            "\tcmpq\t%rcx, %rax",
            "\tjb\t.LBB0_1",
            ".LBB0_2:",
            "\tretq",
        ]
        mca_txt, kind, snip = _annotate_hot_loop_for_mca(x86_lines, "x86_64")
        self.assertEqual(kind, "hot_loop")
        self.assertIn("# LLVM-MCA-BEGIN ivaldi_hot_loop", mca_txt)
        self.assertIn("vfmadd213ps", mca_txt)
        self.assertNotIn("jb\t.LBB0_1", mca_txt)  # trailing back-edge branch stripped from MCA body
        self.assertNotIn("retq", mca_txt)
        self.assertIn(".LBB0_1:", snip)

        arm_lines = [
            "my_arm_fn:",
            ".LBB0_1:",
            "\tldr\tq0, [x0], #16",
            "\tfmla\tv1.4s, v0.4s, v2.4s",
            "\tsubs\tx3, x3, #4",
            "\tb.ne\t.LBB0_1",
            "\tret",
        ]
        mca_arm, kind_arm, _ = _annotate_hot_loop_for_mca(arm_lines, "aarch64")
        self.assertEqual(kind_arm, "hot_loop")
        self.assertIn("fmla", mca_arm)
        self.assertNotIn("b.ne\t.LBB0_1", mca_arm)
        self.assertNotIn("\tret", mca_arm)

    def test_extract_func_asm_lines_missing_symbol_and_L_global_boundary(self) -> None:
        asm = "\n".join(
            [
                "hot_kernel:",
                "LBB0_1:",
                "\taddl\t$1, %eax",
                "\tjne\tLBB0_1",
                "\tretq",
                "Lookup:",
                "\tmovl\t$42, %eax",
                "\tretq",
            ]
        )
        self.assertEqual(_extract_func_asm_lines(asm, "nonexistent_fn"), [])
        extracted = _extract_func_asm_lines(asm, "hot_kernel")
        joined = "\n".join(extracted)
        self.assertIn("LBB0_1:", joined)
        self.assertNotIn("Lookup:", joined)
        self.assertNotIn("$42", joined)


class TestToolchainFailClosed(unittest.TestCase):
    def test_explicit_invalid_llvm_bin_dir_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                resolve_llvm_ir_tools(llvm_bin_dir=td)
            with mock.patch.dict(os.environ, {"IVALDI_LLVM_BIN": td}, clear=False):
                with self.assertRaises(FileNotFoundError):
                    resolve_llvm_ir_tools()

    def test_llvm_version_regex_matches_rustc_colon_format(self) -> None:
        m = _LLVM_VER_RE.search("rustc 1.100.0\nLLVM version: 23.1.5\n")
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual((m.group(1), m.group(2), m.group(3)), ("23", "1", "5"))
        if _RUSTC_INFO is not None:
            self.assertNotEqual(_RUSTC_INFO[1], "unknown")


@unittest.skipUnless(_IR_TOOLS is not None, "Full LLVM IR tools (opt/llc/llvm-mca/llvm-extract) not installed")
class TestLiveLLVMIRPipelineE2E(unittest.TestCase):
    def test_c_e2e_opt_mca_driver_and_lockfile_repro(self) -> None:
        assert _IR_TOOLS is not None
        tc = resolve_toolchain()
        with tempfile.TemporaryDirectory(prefix="ivaldi_ir_c_e2e_") as td:
            root = Path(td)
            src_c = root / "kernel.c"
            src_c.write_text(
                """
#include <stdint.h>
void helper_unused(int* p) { *p = 42; }
void dot_scale_c(int32_t n, float alpha, const float* __restrict a, const float* __restrict b, float* __restrict out) {
    for (int32_t i = 0; i < n; ++i) {
        float x = a[i] * alpha + b[i];
        out[i] = x * x + b[i];
    }
}
""".strip()
                + "\n",
                encoding="utf-8",
            )
            driver_c = root / "driver.c"
            driver_c.write_text(
                """
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

extern void dot_scale_c(int32_t n, float alpha, const float* a, const float* b, float* out);

int main(void) {
    const int32_t N = 16384;
    float* a = (float*)malloc((size_t)N * sizeof(float));
    float* b = (float*)malloc((size_t)N * sizeof(float));
    float* out = (float*)malloc((size_t)N * sizeof(float));
    for (int32_t i = 0; i < N; ++i) {
        a[i] = (float)(i % 97) * 0.01f;
        b[i] = (float)(i % 53) * 0.02f;
    }
    dot_scale_c(N, 1.25f, a, b, out);
    double t0 = now_ms();
    for (int r = 0; r < 200; ++r) {
        dot_scale_c(N, 1.25f, a, b, out);
    }
    double total_ms = now_ms() - t0;
    if (total_ms <= 0.0) total_ms = 0.001;
    double sum = 0.0;
    for (int32_t i = 0; i < N; ++i) sum += out[i];
    printf("IVALDI_BENCH_JSON:{\\"ok\\": true, \\"median_ms\\": %.6f, \\"checksum\\": \\"%.6f\\"}\\n", total_ms / 200.0, sum);
    free(a); free(b); free(out);
    return 0;
}
""".strip()
                + "\n",
                encoding="utf-8",
            )

            full_ll, lang = emit_raw_ir(src_c, root / "raw_full.ll", tc=tc, ir_tools=_IR_TOOLS)
            self.assertEqual(lang, "c")
            ext_ll = extract_function_ir(full_ll, "dot_scale_c", root / "raw_ext.ll", ir_tools=_IR_TOOLS)
            summary = summarize_ir_module(ext_ll, func_name="dot_scale_c")
            self.assertEqual(summary["defined_functions"], ["dot_scale_c"])

            base_plan = validate_opt_plan("default<O3>", [], ["-O3"])
            base_res = evaluate_ir_candidate(
                ext_ll,
                base_plan,
                root / "build",
                "base",
                ir_tools=_IR_TOOLS,
                tc=tc,
                symbol_name="dot_scale_c",
                driver_path=driver_c,
            )
            self.assertTrue(base_res.is_valid, base_res.error)
            self.assertTrue(base_res.mca.ok)
            self.assertIsNotNone(base_res.median_ms)

            cand_plan = validate_opt_plan(
                "default<O3>",
                opt_flags=["-force-vector-width=8", "-force-vector-interleave=4"],
                llc_flags=["-O3", "-align-all-blocks=5"],
                rationale="8-wide vector + 4x interleave",
            )
            cand_res = evaluate_ir_candidate(
                ext_ll,
                cand_plan,
                root / "build",
                "cand1",
                ir_tools=_IR_TOOLS,
                tc=tc,
                symbol_name="dot_scale_c",
                driver_path=driver_c,
                expected_checksum=base_res.checksum,
            )
            self.assertTrue(cand_res.is_valid, cand_res.error)
            self.assertTrue(cand_res.checksum_matched)

            # Write lockfile and verify concrete CPU/triple + zero-LLM deterministic rebuild
            lock_p = write_ir_lockfile(
                root / "bundle",
                raw_ll=ext_ll,
                source_language=lang,
                symbol_name="dot_scale_c",
                target_triple=tc.target_triple,
                mcpu="native",
                mattr="",
                ir_tools=_IR_TOOLS,
                baseline=base_res,
                champion=cand_res,
            )
            lock_doc = json.loads(lock_p.read_text(encoding="utf-8"))
            self.assertNotEqual(lock_doc["mcpu"], "native")
            self.assertTrue(lock_doc["target_triple"])
            self.assertTrue(lock_doc["verified_runtime"])
            self.assertTrue(lock_doc["emit_object"])

            rebuilt = rebuild_from_ir_lockfile(lock_p, root / "rebuilt")
            self.assertTrue(rebuilt["ok"])
            self.assertEqual(rebuilt["status"], "ok")
            self.assertTrue(rebuilt["reproducible_match"])

            # Reject `.bat` bench_cmd wrapper (BatBadBut guard)
            bat_res = evaluate_ir_candidate(
                ext_ll,
                cand_plan,
                root / "build_bat",
                "bat_guard",
                ir_tools=_IR_TOOLS,
                tc=tc,
                symbol_name="dot_scale_c",
                bench_cmd_template=["evil.bat", "{obj}"],
            )
            self.assertFalse(bat_res.is_valid)
            self.assertIn(".bat", bat_res.error)

            # Tampering obj_sha256 to empty string must fail closed!
            tampered_lock = root / "bundle" / "tampered.lock.json"
            bad_doc = dict(lock_doc)
            bad_doc["obj_sha256"] = ""
            tampered_lock.write_text(json.dumps(bad_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                rebuild_from_ir_lockfile(tampered_lock, root / "rebuilt_empty_obj")

            # Unverified static_mca_only lockfile must fail closed unless allow_unverified=True
            unver_lock = root / "bundle" / "unverified.lock.json"
            unver_doc = dict(lock_doc)
            unver_doc["verified_runtime"] = False
            unver_lock.write_text(json.dumps(unver_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                rebuild_from_ir_lockfile(unver_lock, root / "rebuilt_unver_blocked")
            unver_ok = rebuild_from_ir_lockfile(unver_lock, root / "rebuilt_unver_ok", allow_unverified=True)
            self.assertTrue(unver_ok["reproducible_match"])

            # Tampering input_raw.ll must fail closed!
            (root / "bundle" / "input_raw.ll").write_text("; tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rebuild_from_ir_lockfile(lock_p, root / "rebuilt_tampered")

    @unittest.skipUnless(
        _RUSTC_COMPATIBLE,
        "rustc not installed or rustc LLVM major > local opt/llc LLVM major",
    )
    def test_rust_e2e_emit_opt_mca_and_link(self) -> None:
        assert _IR_TOOLS is not None
        tc = resolve_toolchain()
        with tempfile.TemporaryDirectory(prefix="ivaldi_ir_rs_e2e_") as td:
            root = Path(td)
            src_rs = root / "kernel.rs"
            src_rs.write_text(
                """
#[no_mangle]
pub extern "C" fn rust_fma_sum(n: usize, a: *const f32, b: *const f32, out: *mut f32) -> f32 {
    let mut acc: f32 = 0.0;
    unsafe {
        for i in 0..n {
            let v = *a.add(i) * 1.5f32 + *b.add(i);
            *out.add(i) = v;
            acc += v;
        }
    }
    acc
}
""".strip()
                + "\n",
                encoding="utf-8",
            )
            driver_c = root / "driver.c"
            driver_c.write_text(
                """
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

extern float rust_fma_sum(size_t n, const float* a, const float* b, float* out);

int main(void) {
    const size_t N = 8192;
    float* a = (float*)malloc(N * sizeof(float));
    float* b = (float*)malloc(N * sizeof(float));
    float* out = (float*)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; ++i) { a[i] = (float)(i % 31) * 0.1f; b[i] = (float)(i % 17) * 0.05f; }
    float chk = rust_fma_sum(N, a, b, out);
    double t0 = now_ms();
    for (int r = 0; r < 200; ++r) chk = rust_fma_sum(N, a, b, out);
    double total_ms = now_ms() - t0;
    if (total_ms <= 0.0) total_ms = 0.001;
    printf("IVALDI_BENCH_JSON:{\\"ok\\": true, \\"median_ms\\": %.6f, \\"checksum\\": \\"%.5f\\"}\\n", total_ms / 200.0, chk);
    free(a); free(b); free(out);
    return 0;
}
""".strip()
                + "\n",
                encoding="utf-8",
            )

            raw_ll, lang = emit_raw_ir(src_rs, root / "rs_raw.ll", tc=tc, ir_tools=_IR_TOOLS)
            self.assertEqual(lang, "rust")
            plan = validate_opt_plan("default<O3>", ["-unroll-threshold=600"], ["-O3"])
            res = evaluate_ir_candidate(
                raw_ll,
                plan,
                root / "build",
                "rs_o3",
                ir_tools=_IR_TOOLS,
                tc=tc,
                symbol_name="rust_fma_sum",
                driver_path=driver_c,
            )
            self.assertTrue(res.is_valid, res.error)
            self.assertTrue(res.mca.ok)

    def test_cross_target_arm64_static_opt_mca(self) -> None:
        assert _IR_TOOLS is not None
        # Pure LLVM IR input -> cross-target Android ARM64 opt + llc + llvm-mca (no NDK needed for raw .ll!)
        with tempfile.TemporaryDirectory(prefix="ivaldi_ir_arm64_") as td:
            root = Path(td)
            ir_p = root / "arm_kernel.ll"
            ir_p.write_text(
                """
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-linux-android23"

define void @vec_add(i64 %n, ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  %cmp0 = icmp sgt i64 %n, 0
  br i1 %cmp0, label %loop, label %exit
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %pa = getelementptr inbounds float, ptr %a, i64 %i
  %pb = getelementptr inbounds float, ptr %b, i64 %i
  %pc = getelementptr inbounds float, ptr %c, i64 %i
  %va = load float, ptr %pa, align 4
  %vb = load float, ptr %pb, align 4
  %sum = fadd float %va, %vb
  store float %sum, ptr %pc, align 4
  %next = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %next, %n
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}
""".strip()
                + "\n",
                encoding="utf-8",
            )
            plan = validate_opt_plan("default<O3>", ["-force-vector-width=4"], ["-O3"])
            res = compile_ir_with_plan(
                ir_p,
                plan,
                root / "build",
                "arm_vadd",
                ir_tools=_IR_TOOLS,
                symbol_name="vec_add",
                arch_family="aarch64",
                target_triple="aarch64-linux-android23",
                mcpu="cortex-a78",
                emit_object=True,
            )
            self.assertTrue(res.compiled, res.error)
            self.assertTrue(res.mca.ok, res.mca.error)
            self.assertEqual(res.mca.region_kind, "hot_loop")
            self.assertGreater(res.mca.simd_insns, 0)


if __name__ == "__main__":
    unittest.main()
