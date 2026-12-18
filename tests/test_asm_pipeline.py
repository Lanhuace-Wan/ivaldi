"""Unit, Adversarial ABI Trampoline, and Live E2E Tests for Ivaldi Route-C Assembly Superoptimization."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from compile_asm import _extract_asm_proposal, _rank_key_runtime, _rank_key_static, _validate_tolerances
from compiler_swarm.asm_pipeline import (
    AsmCandidateResult,
    acquire_baseline_asm,
    assemble_s_to_obj,
    evaluate_asm_candidate,
    extract_asm_function_span,
    generate_abi_trampoline_asm,
    rebuild_from_asm_lockfile,
    splice_asm_function,
    validate_asm_candidate,
    write_asm_lockfile,
)
from compiler_swarm.ir_pipeline import (
    MCATelemetry,
    emit_raw_ir,
    evaluate_ir_candidate,
    validate_opt_plan,
    write_ir_lockfile,
)
from compiler_swarm.toolchain import resolve_llvm_ir_tools, resolve_toolchain

try:
    _IR_TOOLS = resolve_llvm_ir_tools()
except Exception:
    _IR_TOOLS = None


class TestAsmStaticSecurityAndSplicing(unittest.TestCase):
    def test_valid_x86_and_arm64_bodies_pass_gate(self) -> None:
        x86_fn = """
my_kernel:
.seh_proc my_kernel
\t.p2align\t4
\tpushq\t%rbx
\t.seh_pushreg %rbx
\t.seh_endprologue
.LBB0_1:
\tvmovups\t(%rcx,%rax,4), %ymm0
\tvfmadd231ps\t(%rdx,%rax,4), %ymm1, %ymm0
\taddq\t$8, %rax
\tcmpq\t%r8, %rax
\tjb\t.LBB0_1
\tvzeroupper
\tpopq\t%rbx
\tjmp\tmemset
\t.seh_endproc
""".strip()
        cleaned = validate_asm_candidate(
            x86_fn,
            asm_symbol="my_kernel",
            arch_family="x86_64",
            allowed_external_calls=frozenset({"memset"}),
        )
        self.assertIn("vfmadd231ps", cleaned)

        arm_fn = """
arm_kernel:
\t.p2align\t4
.LBB0_1:
\tldr\tq0, [x0], #16
\tfmla\tv1.4s, v0.4s, v2.4s
\tsubs\tx3, x3, #4
\tb.ne\t.LBB0_1
\tret
""".strip()
        cleaned_arm = validate_asm_candidate(arm_fn, asm_symbol="arm_kernel", arch_family="aarch64")
        self.assertIn("fmla", cleaned_arm)

    def test_rejects_dangerous_instructions_directives_and_unauthorized_calls(self) -> None:
        bad_x86_cases = [
            "my_fn:\n\tsyscall\n\tretq\n",
            "my_fn:\n\tnop; syscall\n\tretq\n",  # GAS semicolon chaining!
            "my_fn:\n1: syscall\n\tretq\n",  # numeric local label bypass!
            "my_fn:\n.LBB0_1:syscall\n\tretq\n",  # no-space label bypass!
            'my_fn:\n"x": syscall\n\tretq\n',  # quoted label bypass!
            "my_fn:\n\taddr32 syscall\n\tretq\n",  # unknown prefix bypass!
            "my_fn:\n\t{vex} syscall\n\tretq\n",  # encoding prefix bypass!
            "my_fn:\n\trex.W syscall\n\tretq\n",  # rex prefix bypass!
            "my_fn:\n\tevil = 0x1234\n\tretq\n",  # symbol assignment bypass!
            "my_fn:\n\tint\t$0x80\n\tretq\n",
            "my_fn:\n\tldmxcsr\t(%rcx)\n\tretq\n",
            "my_fn:\n\tstd\n\tretq\n",
            "my_fn:\n\tmovq\t%fs:0x28, %rax\n\tretq\n",
            "my_fn:\n\tmovq\t%gs:0x30, %rax\n\tretq\n",
            "my_fn:\n\tcallq\t*%rax\n\tretq\n",
            "my_fn:\n\tjmpq\t*(%rcx)\n\tretq\n",
            "my_fn:\n\tcallq\tprintf\n\tretq\n",  # unauthorized external call
            "my_fn:\n\tjmp\tsystem\n",
            "my_fn:\n\t.incbin\t\"/etc/passwd\"\n\tretq\n",
            "my_fn:\n\t.section\t.data\n\tretq\n",
            "my_fn:\n\t.byte\t0x0f, 0x05\n\tretq\n",
            "my_fn:\n\t.intel_syntax noprefix\n\tretq\n",
            "my_fn:\n\t.macro evil\n\t.endm\n\tretq\n",
            "my_fn:\nevil_global:\n\tretq\n",
            "other_fn:\n\tretq\n",  # missing required my_fn:
            "my_fn:\n\t.p2align\t99\n\tretq\n",
            "my_fn:\n.seh_proc wrong_sym\n\tretq\n.seh_endproc\n",
        ]
        for bad in bad_x86_cases:
            with self.assertRaises(ValueError, msg=f"Should have rejected x86_64 ASM:\n{bad}"):
                validate_asm_candidate(bad, asm_symbol="my_fn", arch_family="x86_64")

        bad_arm_cases = [
            "my_fn:\n\tsvc\t#0\n\tret\n",
            "my_fn:\n\tmrs\tx0, fpcr\n\tret\n",
            "my_fn:\n\tblr\tx1\n\tret\n",
            "my_fn:\n\tbl\tprintf\n\tret\n",
            "my_fn:\n\t.inst\t0xd4000001\n\tret\n",
        ]
        for bad in bad_arm_cases:
            with self.assertRaises(ValueError, msg=f"Should have rejected AArch64 ASM:\n{bad}"):
                validate_asm_candidate(bad, asm_symbol="my_fn", arch_family="aarch64")

    def test_span_extraction_and_splicing_preserves_rodata_and_siblings(self) -> None:
        module_s = """\t.section\t.rdata,"dr"
.LCPI0_0:
\t.long\t0x3f800000
\t.text
\t.globl\tfoo
foo:
.seh_proc foo
\tmovl\t$1, %eax
\tjmp\tmemset
\t.seh_endproc
\t.globl\tbar
bar:
\tmovl\t$2, %eax
\tretq
"""
        span = extract_asm_function_span(module_s, "foo", arch_family="x86_64")
        self.assertEqual(span.asm_symbol, "foo")
        self.assertEqual(span.allowed_external_calls, frozenset({"memset"}))
        self.assertIn(".LCPI0_0:", span.rodata_context)
        self.assertIn("bar:", span.suffix_text)

        new_foo = "foo:\n.seh_proc foo\n\tmovl\t$7, %eax\n\tretq\n\t.seh_endproc\n"
        spliced = splice_asm_function(span, new_foo, arch_family="x86_64")
        self.assertIn(".LCPI0_0:", spliced)
        self.assertIn("movl\t$7, %eax", spliced)
        self.assertIn("bar:", spliced)
        self.assertNotIn("movl\t$1, %eax", spliced)

    def test_rank_keys_and_proposal_extraction(self) -> None:
        rt_ok = AsmCandidateResult(
            candidate_id="rt",
            assembled=True,
            abi_checked=True,
            abi_passed=True,
            benchmark_mode="driver",
            benchmark_ok=True,
            checksum="1.0",
            checksum_matched=True,
            median_ms=4.0,
            mca=MCATelemetry(ok=True, region_kind="hot_loop", block_rthroughput=10.0, ipc=2.0),
        )
        static_only = AsmCandidateResult(
            candidate_id="st",
            assembled=True,
            benchmark_mode="static_mca_only",
            mca=MCATelemetry(ok=True, region_kind="hot_loop", block_rthroughput=1.2, ipc=5.0),
        )
        self.assertLess(_rank_key_runtime(rt_ok), _rank_key_runtime(static_only))
        self.assertEqual(_rank_key_static(static_only)[0], 0)

        p1 = _extract_asm_proposal('```json\n{"rationale": "dual acc", "asm": "foo:\\n\\tretq\\n"}\n```')
        self.assertIsNotNone(p1)
        assert p1 is not None
        self.assertEqual(p1[1], "dual acc")
        self.assertIn("retq", p1[0])

        p2 = _extract_asm_proposal("Here is the code:\n```asm\nfoo:\n\tretq\n```")
        self.assertIsNotNone(p2)
        assert p2 is not None
        self.assertIn("retq", p2[0])

        # Tolerance bounds fail-closed against inf/nan/negative/excessive values
        _validate_tolerances(1e-4, 1e-5)
        for bad_r, bad_a in (
            (float("inf"), 1e-5),
            (float("nan"), 1e-5),
            (-1e-4, 1e-5),
            (0.5, 1e-5),
            (1e-4, float("inf")),
            (1e-4, -0.1),
        ):
            with self.assertRaises(ValueError):
                _validate_tolerances(bad_r, bad_a)


@unittest.skipUnless(_IR_TOOLS is not None, "Full LLVM IR tools (opt/llc/llvm-mca/llvm-mc) not installed")
class TestLiveRouteCE2EAndABITrampoline(unittest.TestCase):
    def test_6arg_abi_trampoline_catches_register_clobbers_and_verifies_lockfile(self) -> None:
        assert _IR_TOOLS is not None
        tc = resolve_toolchain()
        with tempfile.TemporaryDirectory(prefix="ivaldi_asm_e2e_") as td:
            root = Path(td)
            # 6-argument function explicitly exercises stack-argument forwarding across Win64 ABI trampoline!
            src_c = root / "vec6.c"
            src_c.write_text(
                """
#include <stdint.h>
float scaled_axpy6(
    int32_t n,
    float alpha,
    float beta,
    const float* __restrict a,
    const float* __restrict b,
    float* __restrict out
) {
    float acc = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        float v = a[i] * alpha + b[i] * beta;
        out[i] = v;
        acc += v;
    }
    return acc;
}
""".strip()
                + "\n",
                encoding="utf-8",
            )
            drv_c = root / "driver.c"
            drv_c.write_text(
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

extern float scaled_axpy6(int32_t n, float alpha, float beta, const float* a, const float* b, float* out);

int main(void) {
    const int32_t N = 4096;
    float* a = (float*)malloc((size_t)N * sizeof(float));
    float* b = (float*)malloc((size_t)N * sizeof(float));
    float* out = (float*)malloc((size_t)N * sizeof(float));
    for (int32_t i = 0; i < N; ++i) {
        a[i] = (float)((i % 37) - 18) * 0.05f;
        b[i] = (float)((i % 29) - 14) * 0.03f;
    }
    float acc = scaled_axpy6(N, 1.75f, -0.5f, a, b, out);
    double t0 = now_ms();
    for (int r = 0; r < 100; ++r) acc = scaled_axpy6(N, 1.75f, -0.5f, a, b, out);
    double ms = now_ms() - t0;
    if (ms <= 0.0) ms = 0.001;
    double chk = (double)acc;
    for (int32_t i = 0; i < N; i += 17) chk += (double)out[i];
    printf("IVALDI_BENCH_JSON:{\\"ok\\": true, \\"median_ms\\": %.6f, \\"checksum\\": \\"%.5f\\"}\\n", ms / 100.0, chk);
    free(a); free(b); free(out);
    return 0;
}
""".strip()
                + "\n",
                encoding="utf-8",
            )

            base_s, lang, sym, triple, mcpu = acquire_baseline_asm(
                src_c,
                root / "prep",
                func_name="scaled_axpy6",
                tc=tc,
                ir_tools=_IR_TOOLS,
            )
            self.assertEqual(lang, "c")
            self.assertEqual(sym, "scaled_axpy6")
            self.assertNotEqual(mcpu, "native")

            span = extract_asm_function_span(base_s.read_text(encoding="utf-8"), sym, arch_family=tc.arch_family)

            # 1. Baseline MUST pass hardware ABI trampoline + 6-arg stack forwarding + exact checksum!
            base_res = evaluate_asm_candidate(
                span,
                span.func_text,
                root / "build",
                "baseline_o3",
                ir_tools=_IR_TOOLS,
                tc=tc,
                target_triple=triple,
                mcpu=mcpu,
                driver_path=drv_c,
                validate_static=False,
                verify_abi=True,
                capture_timeline=True,
            )
            self.assertTrue(base_res.is_valid, base_res.error)
            self.assertTrue(base_res.abi_checked and base_res.abi_passed, base_res.abi_error)
            self.assertTrue(base_res.mca.ok)
            self.assertIn("Timeline view:", base_res.mca_timeline)

            # 2. Adversarial ABI clobber tests (x86_64 host): inject deliberate callee-saved clobbers right before `ret`!
            if tc.arch_family == "x86_64":
                def _inject_before_ret(fn_txt: str, insn: str) -> str:
                    out_lns = []
                    injected = False
                    for ln in fn_txt.splitlines():
                        if not injected and ln.strip().startswith("ret"):
                            out_lns.append(f"\t{insn}")
                            injected = True
                        out_lns.append(ln)
                    self.assertTrue(injected, "Expected `ret`/`retq` in baseline assembly")
                    return "\n".join(out_lns) + "\n"

                # 2a. Deliberate callee-saved GPR `%r12` clobber MUST be caught by hardware ABI trampoline!
                clobber_r12 = _inject_before_ret(span.func_text, "xorq\t%r12, %r12")
                res_r12 = evaluate_asm_candidate(
                    span,
                    clobber_r12,
                    root / "build",
                    "clobber_r12",
                    ir_tools=_IR_TOOLS,
                    tc=tc,
                    target_triple=triple,
                    mcpu=mcpu,
                    driver_path=drv_c,
                    expected_checksum=base_res.checksum,
                    verify_abi=True,
                )
                self.assertFalse(res_r12.is_valid)
                self.assertFalse(res_r12.abi_passed)
                self.assertIn("IVALDI_ABI_VIOLATION", res_r12.abi_error)
                self.assertIn("r12", res_r12.abi_error)

                # 2b. On Windows x64, deliberate `%xmm7` clobber MUST be caught by hardware ABI trampoline!
                if sys.platform == "win32":
                    clobber_xmm7 = _inject_before_ret(span.func_text, "pxor\t%xmm7, %xmm7")
                    res_xmm7 = evaluate_asm_candidate(
                        span,
                        clobber_xmm7,
                        root / "build",
                        "clobber_xmm7",
                        ir_tools=_IR_TOOLS,
                        tc=tc,
                        target_triple=triple,
                        mcpu=mcpu,
                        driver_path=drv_c,
                        expected_checksum=base_res.checksum,
                        verify_abi=True,
                    )
                    self.assertFalse(res_xmm7.is_valid)
                    self.assertFalse(res_xmm7.abi_passed)
                    self.assertIn("IVALDI_ABI_VIOLATION", res_xmm7.abi_error)
                    self.assertIn("xmm7", res_xmm7.abi_error)

                # 2c. Deliberate DF=1 (`std`) tested with validate_static=False to verify runtime defense-in-depth!
                clobber_df = _inject_before_ret(span.func_text, "std")
                res_df = evaluate_asm_candidate(
                    span,
                    clobber_df,
                    root / "build",
                    "clobber_df",
                    ir_tools=_IR_TOOLS,
                    tc=tc,
                    target_triple=triple,
                    mcpu=mcpu,
                    driver_path=drv_c,
                    expected_checksum=base_res.checksum,
                    validate_static=False,
                    verify_abi=True,
                )
                self.assertFalse(res_df.is_valid)
                self.assertIn("IVALDI_ABI_VIOLATION", res_df.abi_error)
                self.assertIn("DF", res_df.abi_error)

            # 3. Valid aligned candidate passes static gate + ABI trampoline + checksum + deterministic lockfile rebuild!
            aligned_fn = span.func_text.replace(".LBB0_1:", "\t.p2align\t5\n.LBB0_1:")
            cand_res = evaluate_asm_candidate(
                span,
                aligned_fn,
                root / "build",
                "cand_aligned",
                ir_tools=_IR_TOOLS,
                tc=tc,
                target_triple=triple,
                mcpu=mcpu,
                rationale="32B aligned hot loop",
                driver_path=drv_c,
                expected_checksum=base_res.checksum,
                verify_abi=True,
            )
            self.assertTrue(cand_res.is_valid, cand_res.error)
            self.assertTrue(cand_res.abi_passed)

            lock_p = write_asm_lockfile(
                root / "bundle",
                baseline_s=Path(base_res.asm_path),
                champion_s=Path(cand_res.asm_path),
                source_language=lang,
                symbol_name=sym,
                target_triple=triple,
                mcpu=mcpu,
                mattr="",
                ir_tools=_IR_TOOLS,
                allowed_external_calls=span.allowed_external_calls,
                baseline=base_res,
                champion=cand_res,
            )
            rebuilt = rebuild_from_asm_lockfile(lock_p, root / "rebuilt")
            self.assertTrue(rebuilt["ok"])
            self.assertTrue(rebuilt["reproducible_match"])
            self.assertTrue(rebuilt["abi_verified"])
            self.assertTrue(rebuilt["verified_runtime"])

            # Unverified lockfile refused fail-closed for False, missing key, null, and "false"!
            doc = json.loads(lock_p.read_text(encoding="utf-8"))
            for bad_patch in (
                {"abi_verified": False},
                {"verified_runtime": None},
                {"verified_runtime": "false"},
            ):
                unver_p = root / "bundle" / "unver.lock.json"
                doc_unver = dict(doc, **bad_patch)
                unver_p.write_text(json.dumps(doc_unver), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Should reject {bad_patch!r}"):
                    rebuild_from_asm_lockfile(unver_p, root / "rebuilt_unver_blocked")
            # Missing key also refused
            doc_missing = dict(doc)
            doc_missing.pop("abi_verified", None)
            (root / "bundle" / "unver_missing.lock.json").write_text(json.dumps(doc_missing), encoding="utf-8")
            with self.assertRaises(ValueError):
                rebuild_from_asm_lockfile(root / "bundle" / "unver_missing.lock.json", root / "rebuilt_missing")
            # Explicit allow_unverified=True succeeds
            self.assertTrue(
                rebuild_from_asm_lockfile(root / "bundle" / "unver.lock.json", root / "rebuilt_unver_ok", allow_unverified=True)["ok"]
            )

            # Post-assemble machine-code disassembly audit catches raw `.byte 0x0f, 0x05` (syscall) even if pre-gate skipped!
            if tc.arch_family == "x86_64":
                raw_syscall_s = "\t.text\n\t.globl\tevil_sc\nevil_sc:\n\t.byte\t0x0f, 0x05\n\tretq\n"
                ok_sc, _, err_sc = assemble_s_to_obj(
                    raw_syscall_s,
                    root / "evil_sc.o",
                    ir_tools=_IR_TOOLS,
                    tc=tc,
                    target_triple=triple,
                    mcpu=mcpu,
                    expected_symbol="evil_sc",
                    audit_machine_code=True,
                )
                self.assertFalse(ok_sc)
                self.assertIn("syscall", err_sc.lower())

                # Extra strong global symbol hijack (`_exit`) caught by llvm-nm strict single-symbol audit!
                hijack_s = "\t.text\n\t.globl\tgood_fn\ngood_fn:\n\tretq\n\t.globl\t_exit\n_exit:\n\tretq\n"
                ok_hj, _, err_hj = assemble_s_to_obj(
                    hijack_s,
                    root / "hijack.o",
                    ir_tools=_IR_TOOLS,
                    tc=tc,
                    target_triple=triple,
                    mcpu=mcpu,
                    expected_symbol="good_fn",
                )
                self.assertFalse(ok_hj)
                self.assertIn("unauthorized extra global", err_hj.lower())

                # Whole-file `.incbin` and `.init_array` blocked BEFORE `llvm-mc` runs!
                for bad_whole in (
                    '\t.text\n\t.incbin "/etc/passwd"\n\t.globl\tf\nf:\n\tretq\n',
                    "\t.section\t.init_array,\"aw\"\n\t.text\n\t.globl\tf\nf:\n\tretq\n",
                ):
                    ok_w, _, err_w = assemble_s_to_obj(
                        bad_whole,
                        root / "bad_whole.o",
                        ir_tools=_IR_TOOLS,
                        tc=tc,
                        target_triple=triple,
                        mcpu=mcpu,
                        expected_symbol="f",
                    )
                    self.assertFalse(ok_w)
                    self.assertIn("safety gate", err_w.lower())

            # Tampered champion.s refused fail-closed!
            (root / "bundle" / "champion.s").write_text("; tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rebuild_from_asm_lockfile(lock_p, root / "rebuilt_tampered")

    def test_route_a_lockfile_composable_handoff_to_route_c(self) -> None:
        assert _IR_TOOLS is not None
        tc = resolve_toolchain()
        with tempfile.TemporaryDirectory(prefix="ivaldi_route_ac_") as td:
            root = Path(td)
            ir_p = root / "k.ll"
            ir_p.write_text(
                """
define i32 @sum_sq(i32 %n, ptr noalias %a) {
entry:
  %cmp0 = icmp sgt i32 %n, 0
  br i1 %cmp0, label %loop, label %exit
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc2, %loop ]
  %idx = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr %a, i64 %idx
  %v = load i32, ptr %p, align 4
  %sq = mul nsw i32 %v, %v
  %acc2 = add nsw i32 %acc, %sq
  %next = add nuw nsw i32 %i, 1
  %cond = icmp slt i32 %next, %n
  br i1 %cond, label %loop, label %exit
exit:
  %res = phi i32 [ 0, %entry ], [ %acc2, %loop ]
  ret i32 %res
}
""".strip()
                + "\n",
                encoding="utf-8",
            )
            raw_ll, lang = emit_raw_ir(ir_p, root / "raw.ll", tc=tc, ir_tools=_IR_TOOLS)
            plan = validate_opt_plan("default<O3>", [], ["-O3"])
            ir_res = evaluate_ir_candidate(raw_ll, plan, root / "ir_b", "base", ir_tools=_IR_TOOLS, tc=tc, symbol_name="sum_sq")
            ir_lock = write_ir_lockfile(
                root / "ir_bundle",
                raw_ll=raw_ll,
                source_language=lang,
                symbol_name="sum_sq",
                target_triple=tc.target_triple,
                mcpu="native",
                mattr="",
                ir_tools=_IR_TOOLS,
                baseline=ir_res,
                champion=ir_res,
            )
            # Unverified static Route-A lockfile refused by default, allowed with explicit allow_unverified_ir_lock=True!
            with self.assertRaises(ValueError):
                acquire_baseline_asm(ir_lock, root / "route_c_blocked", tc=tc, ir_tools=_IR_TOOLS)
            asm_s, src_lang, sym, _, _ = acquire_baseline_asm(
                ir_lock, root / "route_c_prep", tc=tc, ir_tools=_IR_TOOLS, allow_unverified_ir_lock=True
            )
            self.assertTrue(asm_s.is_file())
            self.assertTrue(src_lang.startswith("route_a("))
            self.assertEqual(sym, "sum_sq")

    def test_cross_target_arm64_trampoline_and_static_mca(self) -> None:
        assert _IR_TOOLS is not None
        with tempfile.TemporaryDirectory(prefix="ivaldi_arm64_asm_") as td:
            root = Path(td)
            tc_arm = resolve_toolchain(target_triple="aarch64-unknown-linux-gnu")
            arm_s = """\t.text
\t.globl\tvec_scale_arm
\t.p2align\t4
vec_scale_arm:
\tcbz\tx0, .Lexit
.Lloop:
\tldr\tq0, [x1], #16
\tfmul\tv0.4s, v0.4s, v1.4s
\tstr\tq0, [x2], #16
\tsubs\tx0, x0, #4
\tb.gt\t.Lloop
.Lexit:
\tret
"""
            span = extract_asm_function_span(arm_s, "vec_scale_arm", arch_family="aarch64")
            res = evaluate_asm_candidate(
                span,
                span.func_text,
                root / "build",
                "arm_cand",
                ir_tools=_IR_TOOLS,
                tc=tc_arm,
                target_triple="aarch64-unknown-linux-gnu",
                mcpu="cortex-a78",
                verify_abi=False,
            )
            self.assertTrue(res.assembled, res.error)
            self.assertTrue(res.mca.ok, res.mca.error)
            self.assertEqual(res.mca.region_kind, "hot_loop")

            # Verify our generated AArch64 ABI sentinel trampoline assembles cleanly with llvm-mc (ELF & Mach-O)!
            for triple in ("aarch64-unknown-linux-gnu", "arm64-apple-macos14"):
                tramp_s = generate_abi_trampoline_asm(
                    exported_symbol="vec_scale_arm",
                    arch_family="aarch64",
                    target_triple=triple,
                )
                ok_tr, sha_tr, err_tr = assemble_s_to_obj(
                    tramp_s,
                    root / f"tramp_{triple}.o",
                    ir_tools=_IR_TOOLS,
                    tc=resolve_toolchain(target_triple=triple),
                    target_triple=triple,
                    mcpu="cortex-a78" if "linux" in triple else "apple-m1",
                    expected_symbol="vec_scale_arm",
                    audit_machine_code=False,  # Trusted ABI trampoline uses mrs/msr fpcr
                )
                self.assertTrue(ok_tr, f"AArch64 ABI trampoline failed to assemble for {triple}: {err_tr}")
                self.assertEqual(len(sha_tr), 64)

            # Verify post-assemble AArch64 machine-code audit catches raw `.inst 0xd4000001` (`svc #0`)!
            arm_svc_s = "\t.text\n\t.globl\tevil_arm\nevil_arm:\n\t.inst\t0xd4000001\n\tret\n"
            ok_asvc, _, err_asvc = assemble_s_to_obj(
                arm_svc_s,
                root / "evil_arm.o",
                ir_tools=_IR_TOOLS,
                tc=tc_arm,
                target_triple="aarch64-unknown-linux-gnu",
                mcpu="cortex-a78",
                expected_symbol="evil_arm",
                audit_machine_code=True,
            )
            self.assertFalse(ok_asvc)
            self.assertIn("svc", err_asvc.lower())

            # Also verify System V AMD64 ABI trampoline assembles cleanly for Linux & macOS!
            for triple in ("x86_64-unknown-linux-gnu", "x86_64-apple-macos14"):
                tramp_x = generate_abi_trampoline_asm(
                    exported_symbol="vec_scale_x86",
                    arch_family="x86_64",
                    target_triple=triple,
                )
                ok_tr, sha_tr, err_tr = assemble_s_to_obj(
                    tramp_x,
                    root / f"tramp_{triple}.o",
                    ir_tools=_IR_TOOLS,
                    tc=resolve_toolchain(target_triple=triple),
                    target_triple=triple,
                    mcpu="x86-64-v3",
                    expected_symbol="vec_scale_x86",
                    audit_machine_code=False,  # Trusted ABI trampoline uses ldmxcsr
                )
                self.assertTrue(ok_tr, f"SysV ABI trampoline failed to assemble for {triple}: {err_tr}")
                self.assertEqual(len(sha_tr), 64)


if __name__ == "__main__":
    unittest.main()
