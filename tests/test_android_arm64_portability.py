"""Comprehensive tests for Android NDK / ARM64 cross-compilation, multi-tier ARM64 ISA dispatch & purity,
ARM64 disassembly telemetry, zero-LLM `cmake/IvaldiKernel.cmake`, and `AdbEvalRunner`.

Note: NEVER invokes live `adb` against a physical device; ADB execution is verified with mocked `subprocess.run`,
while NDK 28 cross-compilation, ISA purity, binary inspection, and CMake+Ninja+NDK builds execute against real tools.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from compiler_swarm.adb_runner import AdbEvalRunner, compile_android_test_elf
from compiler_swarm.ir_contract import CompileProfile, GenericKernelSpec, ParamSpec
from compiler_swarm.portability import (
    AARCH64_TIERS,
    _deterministic_obj_flags,
    _sha256_text_lf,
    audit_object_isa_tier,
    build_from_lockfile,
    build_portable_bundle,
    get_tier_spec,
    profile_flags_for_isa_tier,
    render_portable_dispatch_c,
    try_compile_source_for_tier,
)
from compiler_swarm.toolchain import (
    _ARM64_BRANCH_RE,
    _disassemble_symbol,
    _extract_hot_asm_snippet,
    count_asm_telemetry,
    discover_ndk_root,
    find_writable_globals,
    is_android_triple,
    is_windows_triple,
    parse_arch_family_from_triple,
    resolve_toolchain,
)

_DEFAULT_NDK = Path(r"C:\Users\19765\AppData\Local\Android\ndk\28.0.13004108")
_DEFAULT_CMAKE_BIN = Path(r"C:\Users\19765\AppData\Local\Android\cmake\3.31.6\bin")
_ANDROID_ARM64_TRIPLE = "aarch64-linux-android23"


def _find_ndk_or_none() -> Path | None:
    if _DEFAULT_NDK.is_dir():
        try:
            return discover_ndk_root(_DEFAULT_NDK)
        except FileNotFoundError:
            pass
    try:
        return discover_ndk_root()
    except FileNotFoundError:
        return None


def _find_cmake_and_ninja() -> tuple[Path | None, Path | None]:
    exe_sfx = ".exe" if sys.platform == "win32" else ""
    cmake_p = _DEFAULT_CMAKE_BIN / f"cmake{exe_sfx}"
    ninja_p = _DEFAULT_CMAKE_BIN / f"ninja{exe_sfx}"
    if not cmake_p.is_file():
        found = shutil.which("cmake")
        cmake_p = Path(found) if found else None
    if not ninja_p.is_file():
        found = shutil.which("ninja")
        ninja_p = Path(found) if found else None
    return cmake_p, ninja_p


def _make_dot_kernel_spec() -> GenericKernelSpec:
    return GenericKernelSpec(
        id="arm64_dot_i8",
        title="ARM64 Multi-Tier Int8 Dot / Float Mix Kernel",
        symbol_name="arm64_dot_mix_k",
        quadrant="ANDROID_DSP",
        domain_tags=["dsp", "arm64", "simd"],
        params=[
            ParamSpec(name="a", kind="buffer", dtype="i8", direction="in", len_expr="n"),
            ParamSpec(name="b", kind="buffer", dtype="i8", direction="in", len_expr="n"),
            ParamSpec(name="n", kind="scalar", dtype="i32", direction="in", min_val=0, max_val=65536, role="length"),
            ParamSpec(name="out", kind="scalar", dtype="i32", direction="out"),
        ],
        oracle_file="dummy.py",
        oracle_func="dummy",
        semantics_doc="Compute dot product of signed 8-bit arrays a[0..n-1] and b[0..n-1].",
        primary_workload={"n": 64},
        scale_workload={"n": 256},
        primary_label="64",
        scale_label="256",
        scale_ratio_name="4x",
        throughput_unit="M/s",
        throughput_work_expr="n / 1e6",
        compile_profile=CompileProfile(
            math_mode="fma_fast",
            extra_flags=["-Wa,-mbig-obj", "-mno-incremental-linker-compatible", "-fno-unroll-loops"],
        ),
    )


_MULTI_TIER_ARM64_C = """
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif

int32_t arm64_dot_mix_k(const int8_t* a, const int8_t* b, int32_t n, int32_t* out) {
    if (n < 0 || n > 65536 || !out) return -1;
    if (n > 0 && (!a || !b)) return -1;
    int32_t acc = 0;
    int32_t i = 0;
#if defined(__ARM_FEATURE_SVE2)
    svint32_t vacc = svdup_s32(0);
    svbool_t ptrue_b = svptrue_b8();
    int32_t vl = (int32_t)svcntb();
    for (; i + vl <= n; i += vl) {
        svint8_t va = svld1_s8(ptrue_b, a + i);
        svint8_t vb = svld1_s8(ptrue_b, b + i);
        vacc = svdot_s32(vacc, va, vb);
    }
    acc = (int32_t)svaddv_s32(svptrue_b32(), vacc);
#elif defined(__ARM_FEATURE_DOTPROD)
    int32x4_t vacc = vdupq_n_s32(0);
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        vacc = vdotq_s32(vacc, va, vb);
    }
    acc = vaddvq_s32(vacc);
#elif defined(__aarch64__)
    int32x4_t vacc = vdupq_n_s32(0);
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        int16x8_t lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        vacc = vpadalq_s16(vacc, lo);
        vacc = vpadalq_s16(vacc, hi);
    }
    acc = vaddvq_s32(vacc);
#endif
    for (; i < n; ++i) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    *out = acc;
    return 0;
}
"""


class TestAndroidArm64Portability(unittest.TestCase):
    def test_triple_parsing_flag_sanitization_and_dispatch_codegen(self) -> None:
        self.assertEqual(parse_arch_family_from_triple("aarch64-linux-android23"), "aarch64")
        self.assertEqual(parse_arch_family_from_triple("x86_64-linux-android23"), "x86_64")
        self.assertEqual(parse_arch_family_from_triple("armv7a-linux-androideabi23"), "armv7")
        self.assertTrue(is_android_triple("aarch64-linux-android23"))
        self.assertFalse(is_windows_triple("aarch64-linux-android23"))
        self.assertTrue(is_windows_triple("x86_64-w64-windows-gnu"))

        # Explicit non-Windows Android target MUST strip Windows PE-only flags and enforce -fPIC
        det_and = _deterministic_obj_flags(target_triple=_ANDROID_ARM64_TRIPLE)
        self.assertIn("-fPIC", det_and)
        self.assertNotIn("-mno-incremental-linker-compatible", det_and)

        prof = CompileProfile(
            math_mode="fma_fast",
            extra_flags=["-Wa,-mbig-obj", "-mno-incremental-linker-compatible", "-mavx2", "-mfma", "-fno-unroll-loops"],
        )
        arm_dp = get_tier_spec("armv8.2-dotprod", "aarch64")
        fl_and = profile_flags_for_isa_tier(prof, arm_dp, target_triple=_ANDROID_ARM64_TRIPLE)
        self.assertNotIn("-Wa,-mbig-obj", fl_and)
        self.assertNotIn("-mno-incremental-linker-compatible", fl_and)
        self.assertNotIn("-mavx2", fl_and)
        self.assertNotIn("-mfma", fl_and)
        self.assertIn("-fno-unroll-loops", fl_and)
        self.assertIn("-ffp-contract=fast", fl_and)

        # Verify AARCH64_TIERS contains all 3 tiers in ascending level order
        self.assertEqual([t.name for t in AARCH64_TIERS], ["generic", "armv8.2-dotprod", "armv9-sve2"])
        self.assertEqual([t.level for t in AARCH64_TIERS], [1, 2, 3])
        self.assertEqual([t.c_ident for t in AARCH64_TIERS], ["generic", "armv8_2_dotprod", "armv9_sve2"])

        # Verify ARM64 dispatcher codegen (getauxval + guarded HWCAP + non-Linux fallback, zero x86 cpuid)
        spec = _make_dot_kernel_spec()
        disp_c = render_portable_dispatch_c(spec, list(AARCH64_TIERS), is_windows_target=False)
        for expected_tok in (
            "#if defined(__aarch64__) || defined(_M_ARM64)",
            "#if defined(__ANDROID__) || defined(__linux__)",
            "#include <sys/auxv.h>",
            "HWCAP_ASIMD",
            "HWCAP_FPHP",
            "HWCAP_ASIMDHP",
            "HWCAP_ASIMDDP",
            "HWCAP_SVE",
            "HWCAP2_SVE2",
            "HWCAP2_I8MM",
            "getauxval(AT_HWCAP)",
            "getauxval(AT_HWCAP2)",
            "arm64_dot_mix_k_ivaldi_armv9_sve2",
            "arm64_dot_mix_k_ivaldi_armv8_2_dotprod",
            "arm64_dot_mix_k_ivaldi_generic",
        ):
            self.assertIn(expected_tok, disp_c)
        self.assertNotIn("cpuid", disp_c)
        self.assertNotIn("__declspec(dllexport) int32_t", disp_c)
        disp_so_c = render_portable_dispatch_c(spec, list(AARCH64_TIERS), for_shared_dll=True, is_windows_target=False)
        self.assertIn("IVALDI_EXPORT int32_t arm64_dot_mix_k(", disp_so_c)
        self.assertNotIn("__declspec(dllexport) int32_t", disp_so_c)

        # Invalid explicit ndk_root must fail closed
        with self.assertRaises(FileNotFoundError):
            discover_ndk_root(Path(tempfile.gettempdir()) / "nonexistent_ndk_xyz_999")

        # ARM64 branch regex & hot loop extraction unit verification
        for br_ln in (
            "10:\tb\t0x40",
            "14:\tb.ne\t0x28",
            "18:\tb.lo\t0x10 <f+0x10>",
            "1c:\tbl\t0x0 <getauxval>",
            "20:\tblr\tx8",
            "24:\tbr\tx9",
            "28:\tcbz\tw0, 0x40",
            "2c:\tcbnz\tx1, 0x10",
            "30:\ttbz\tw2, #0x1f, 0x44",
            "34:\ttbnz\tw2, #0x0, 0x14",
            "38:\tret",
        ):
            self.assertIsNotNone(_ARM64_BRANCH_RE.search(br_ln), f"Expected ARM64 branch match on {br_ln!r}")
        for non_br in (
            "10:\tcsel\tx0, x1, x2, eq",
            "14:\tbic\tv0.16b, v1.16b, v2.16b",
            "18:\tbfi\tw0, w1, #0x4, #0x8",
            "1c:\tbrk\t#0x1",
            "20:\tfmla\tv0.4s, v1.4s, v2.4s",
        ):
            self.assertIsNone(_ARM64_BRANCH_RE.search(non_br), f"Non-branch {non_br!r} must not match _ARM64_BRANCH_RE")

        prologue = [f"{0x100 + i * 4:x}:\tmov\tx{i % 8}, x{(i + 1) % 8}" for i in range(60)]
        arm_loop = [
            "200:\tldr\tq0, [x0], #0x10",
            "204:\tldr\tq1, [x1], #0x10",
            "208:\tfmla\tv2.4s, v0.4s, v1.4s",
            "20c:\tsubs\tx2, x2, #0x4",
            "210:\tb.ne\t0x200 <hot+0x100>",
        ]
        epilogue = ["214:\tret"]
        snippet = _extract_hot_asm_snippet(prologue + arm_loop + epilogue, max_lines=16, arch_family="aarch64")
        self.assertIn("Hot inner loop", snippet)
        self.assertIn("fmla", snippet)
        neon_cnt, ymm_cnt, sve_cnt, br_cnt = count_asm_telemetry(arm_loop + epilogue, arch_family="aarch64")
        self.assertEqual(neon_cnt, 3)
        self.assertEqual(ymm_cnt, 0)
        self.assertEqual(sve_cnt, 0)
        self.assertEqual(br_cnt, 2)

    def test_ndk_arm64_3tier_bundle_purity_zero_globals_and_deterministic_rebuild(self) -> None:
        ndk_root = _find_ndk_or_none()
        if ndk_root is None:
            self.skipTest("Android NDK not installed on this machine")

        tc = resolve_toolchain(target_triple=_ANDROID_ARM64_TRIPLE, ndk_root=ndk_root)
        self.assertEqual(tc.arch_family, "aarch64")
        self.assertTrue(tc.is_android)
        self.assertFalse(tc.is_windows)
        self.assertFalse(tc.is_host_compatible())
        self.assertTrue(Path(tc.clang_exe).name.lower().startswith("clang"))
        self.assertFalse(tc.clang_exe.lower().endswith(".cmd"))

        spec = _make_dot_kernel_spec()
        with tempfile.TemporaryDirectory(prefix="ivaldi_arm64_test_") as td:
            tdir = Path(td)

            # 1. Build 3-tier ARM64 portable bundle from Windows x86_64 host
            b1 = tdir / "bundle1"
            built1 = build_portable_bundle(
                spec=spec,
                tier_sources={
                    "generic": ("arm_01", _MULTI_TIER_ARM64_C),
                    "armv8.2-dotprod": ("arm_01", _MULTI_TIER_ARM64_C),
                    "armv9-sve2": ("arm_01", _MULTI_TIER_ARM64_C),
                },
                out_dir=b1,
                build_test_dll=False,
                target_triple=_ANDROID_ARM64_TRIPLE,
                ndk_root=ndk_root,
            )
            self.assertEqual(built1["tiers"], ["generic", "armv8.2-dotprod", "armv9-sve2"])
            self.assertTrue(built1["static_lib"].is_file())

            # Zero writable globals across the ENTIRE static archive (all 3 tiers + dispatch.o)
            self.assertEqual(
                find_writable_globals(
                    built1["static_lib"],
                    nm_executable=tc.nm_exe,
                    readobj_executable=tc.readobj_exe,
                ),
                [],
            )

            # Verify lockfile schema, target_arch, triple, flags, and ARM64 telemetry
            lock_doc = json.loads(built1["lockfile"].read_text(encoding="utf-8"))
            self.assertEqual(lock_doc["schema"], "ivaldi.lock/v1")
            self.assertEqual(lock_doc["target_arch"], "aarch64")
            self.assertIn("aarch64", lock_doc["clang_target_triple"])
            self.assertIn("linux-android23", lock_doc["clang_target_triple"])
            self.assertRegex(lock_doc.get("header_sha256", ""), r"^[0-9a-f]{64}$")
            tier_map = {t["tier"]: t for t in lock_doc["tiers"]}
            self.assertEqual(set(tier_map.keys()), {"generic", "armv8.2-dotprod", "armv9-sve2"})
            for t_rec in tier_map.values():
                self.assertIn("-fPIC", t_rec["clang_flags"])
                self.assertNotIn("-Wa,-mbig-obj", t_rec["clang_flags"])
                self.assertNotIn("-mno-incremental-linker-compatible", t_rec["clang_flags"])
                self.assertGreater(t_rec["asm_total_insns"], 0)
                self.assertGreater(t_rec["asm_branch_insns"], 0)
            self.assertGreater(tier_map["generic"]["asm_xmm_insns"], 0, "Expected NEON v/q instructions in generic ARM64")
            self.assertGreater(tier_map["armv8.2-dotprod"]["asm_xmm_insns"], 0, "Expected NEON dotprod instructions")
            self.assertGreater(tier_map["armv9-sve2"]["asm_zmm_insns"], 0, "Expected SVE2 z-reg instructions in armv9-sve2")

            # Verify `_disassemble_symbol` accurately parses ARM64 symbols from the built archive
            tot_d, neon_d, ymm_d, sve_d, br_d, snip_d = _disassemble_symbol(
                built1["static_lib"],
                "arm64_dot_mix_k_ivaldi_armv9_sve2",
                objdump_executable=tc.objdump_exe,
                arch_family="aarch64",
            )
            self.assertGreater(tot_d, 0)
            self.assertGreater(sve_d, 0)
            self.assertEqual(ymm_d, 0)
            self.assertGreater(br_d, 0)
            self.assertTrue(len(snip_d) > 0)

            # 2. Deterministic rebuild across 2 runs via `build_from_lockfile` (including CRLF immunity!)
            b2 = tdir / "bundle2"
            rebuilt2 = build_from_lockfile(
                built1["lockfile"],
                out_dir=b2,
                verify=False,
                target_triple=_ANDROID_ARM64_TRIPLE,
                ndk_root=ndk_root,
            )
            self.assertTrue(rebuilt2["reproducible_match_previous_lock"])
            self.assertEqual(rebuilt2["archive_sha256"], built1["archive_sha256"])

            # Convert sources & lockfile to CRLF and rebuild into bundle3 -> must STILL be bit-identical!
            for f_crlf in [built1["lockfile"], *(b1 / "sources").glob("*.c")]:
                txt = f_crlf.read_text(encoding="utf-8")
                f_crlf.write_bytes(txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
            b3 = tdir / "bundle3"
            rebuilt3 = build_from_lockfile(
                built1["lockfile"],
                out_dir=b3,
                verify=False,
                expected_lock_sha256=_sha256_text_lf(built1["lockfile"]),
                target_triple=_ANDROID_ARM64_TRIPLE,
                ndk_root=ndk_root,
            )
            self.assertTrue(rebuilt3["reproducible_match_previous_lock"])
            self.assertEqual(rebuilt3["archive_sha256"], built1["archive_sha256"])

            # verify=True on cross-compiled target MUST fail closed (cannot run ARM64 ELF on Windows x86_64)
            with self.assertRaisesRegex(RuntimeError, "cannot execute cross-compiled target"):
                build_from_lockfile(
                    built1["lockfile"],
                    out_dir=tdir / "bundle_bad_verify",
                    verify=True,
                    target_triple=_ANDROID_ARM64_TRIPLE,
                    ndk_root=ndk_root,
                )

            # Mutable static global MUST be rejected on ARM64
            dirty_arm_c = (
                "#include <stdint.h>\n"
                "static int32_t g_bad_state = 1;\n"
                "int32_t arm64_dot_mix_k(const int8_t* a, const int8_t* b, int32_t n, int32_t* out) {\n"
                "    (void)a; (void)b; g_bad_state += n; *out = g_bad_state; return 0;\n"
                "}\n"
            )
            ok_dirty, err_dirty = try_compile_source_for_tier(
                dirty_arm_c,
                spec.symbol_name,
                spec.compile_profile,
                get_tier_spec("generic", "aarch64"),
                target_triple=_ANDROID_ARM64_TRIPLE,
                ndk_root=ndk_root,
            )
            self.assertFalse(ok_dirty)
            self.assertIn("Mutable globals", err_dirty)

    def test_arm64_isa_purity_audit_positive_and_negative_violations(self) -> None:
        ndk_root = _find_ndk_or_none()
        if ndk_root is None:
            self.skipTest("Android NDK not installed on this machine")

        tc = resolve_toolchain(target_triple=_ANDROID_ARM64_TRIPLE, ndk_root=ndk_root)
        gen_t = get_tier_spec("generic", "aarch64")
        dp_t = get_tier_spec("armv8.2-dotprod", "aarch64")
        sve2_t = get_tier_spec("armv9-sve2", "aarch64")

        with tempfile.TemporaryDirectory(prefix="ivaldi_arm64_isa_") as td:
            tdir = Path(td)

            # 1. Clean ARMv8.0 NEON + ARMv8.0 FP16 conversion (fcvt) -> passes all 3 tiers (zero false positives)
            clean_c = tdir / "clean_v8.c"
            clean_c.write_text(
                "#include <arm_neon.h>\n"
                "float cvt_and_fma(const __fp16* h, const float* a, const float* b, float* c, int n) {\n"
                "    for (int i = 0; i < n; i += 4) {\n"
                "        float32x4_t va = vld1q_f32(a + i);\n"
                "        float32x4_t vb = vld1q_f32(b + i);\n"
                "        vst1q_f32(c + i, vfmaq_f32(va, vb, va));\n"
                "    }\n"
                "    return (float)h[0];\n"
                "}\n",
                encoding="utf-8",
            )
            clean_o = tdir / "clean_v8.o"
            subprocess.run(
                [tc.clang_exe, *tc.target_clang_args(), "-c", "-O3", "-fPIC", "-march=armv8-a", str(clean_c), "-o", str(clean_o)],
                check=True,
            )
            tot, neon, _, sve, br = audit_object_isa_tier(clean_o, gen_t, objdump_executable=tc.objdump_exe)
            self.assertGreater(tot, 0)
            self.assertGreater(neon, 0)
            self.assertEqual(sve, 0)
            self.assertGreater(br, 0)
            audit_object_isa_tier(clean_o, dp_t, objdump_executable=tc.objdump_exe)
            audit_object_isa_tier(clean_o, sve2_t, objdump_executable=tc.objdump_exe)

            # 2. DotProd (`sdot`/`udot`) & ARMv8.2 FP16 arithmetic -> REJECTED on `generic`, PASSES `armv8.2-dotprod` & `armv9-sve2`
            dp_c = tdir / "dp.c"
            dp_c.write_text(
                "#include <arm_neon.h>\n"
                "int32x4_t f_sdot(int32x4_t acc, int8x16_t a, int8x16_t b) { return vdotq_s32(acc, a, b); }\n"
                "uint32x4_t f_udot(uint32x4_t acc, uint8x16_t a, uint8x16_t b) { return vdotq_u32(acc, a, b); }\n",
                encoding="utf-8",
            )
            dp_o = tdir / "dp.o"
            subprocess.run(
                [tc.clang_exe, *tc.target_clang_args(), "-c", "-O3", "-march=armv8.2-a+fp16+dotprod", str(dp_c), "-o", str(dp_o)],
                check=True,
            )
            with self.assertRaisesRegex(RuntimeError, r"DotProd.*(?:sdot|udot)"):
                audit_object_isa_tier(dp_o, gen_t, objdump_executable=tc.objdump_exe)
            audit_object_isa_tier(dp_o, dp_t, objdump_executable=tc.objdump_exe)
            audit_object_isa_tier(dp_o, sve2_t, objdump_executable=tc.objdump_exe)

            fp16_c = tdir / "fp16_arith.c"
            fp16_c.write_text(
                "#include <arm_neon.h>\n"
                "float16x8_t f_hadd(float16x8_t a, float16x8_t b) { return vaddq_f16(a, b); }\n",
                encoding="utf-8",
            )
            fp16_o = tdir / "fp16_arith.o"
            subprocess.run(
                [tc.clang_exe, *tc.target_clang_args(), "-c", "-O3", "-march=armv8.2-a+fp16+dotprod", str(fp16_c), "-o", str(fp16_o)],
                check=True,
            )
            with self.assertRaisesRegex(RuntimeError, r"ARMv8\.2-FP16"):
                audit_object_isa_tier(fp16_o, gen_t, objdump_executable=tc.objdump_exe)
            audit_object_isa_tier(fp16_o, dp_t, objdump_executable=tc.objdump_exe)

            # 3. I8MM (`smmla`) & SVE2 (`z0`/`p0`) -> REJECTED on `generic` AND `armv8.2-dotprod`, PASSES `armv9-sve2`
            i8mm_c = tdir / "i8mm.c"
            i8mm_c.write_text(
                "#include <arm_neon.h>\n"
                "int32x4_t f_mmla(int32x4_t acc, int8x16_t a, int8x16_t b) { return vmmlaq_s32(acc, a, b); }\n",
                encoding="utf-8",
            )
            i8mm_o = tdir / "i8mm.o"
            subprocess.run(
                [tc.clang_exe, *tc.target_clang_args(), "-c", "-O3", "-march=armv9-a+i8mm+sve2", str(i8mm_c), "-o", str(i8mm_o)],
                check=True,
            )
            with self.assertRaisesRegex(RuntimeError, r"I8MM.*smmla"):
                audit_object_isa_tier(i8mm_o, gen_t, objdump_executable=tc.objdump_exe)
            with self.assertRaisesRegex(RuntimeError, r"I8MM.*smmla"):
                audit_object_isa_tier(i8mm_o, dp_t, objdump_executable=tc.objdump_exe)
            audit_object_isa_tier(i8mm_o, sve2_t, objdump_executable=tc.objdump_exe)

            sve_c = tdir / "sve.c"
            sve_c.write_text(
                "#include <arm_sve.h>\n"
                "void f_sve(const float* a, const float* b, float* c, int n) {\n"
                "    for (int i = 0; i < n; i += (int)svcntw()) {\n"
                "        svbool_t pg = svwhilelt_b32(i, n);\n"
                "        svst1_f32(pg, c + i, svadd_f32_x(pg, svld1_f32(pg, a + i), svld1_f32(pg, b + i)));\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            sve_o = tdir / "sve.o"
            subprocess.run(
                [tc.clang_exe, *tc.target_clang_args(), "-c", "-O3", "-march=armv9-a+i8mm+sve2", str(sve_c), "-o", str(sve_o)],
                check=True,
            )
            with self.assertRaisesRegex(RuntimeError, r"SVE"):
                audit_object_isa_tier(sve_o, gen_t, objdump_executable=tc.objdump_exe)
            with self.assertRaisesRegex(RuntimeError, r"SVE"):
                audit_object_isa_tier(sve_o, dp_t, objdump_executable=tc.objdump_exe)
            _, _, _, sve_z_cnt, _ = audit_object_isa_tier(sve_o, sve2_t, objdump_executable=tc.objdump_exe)
            self.assertGreater(sve_z_cnt, 0)

            # 4. Synthetic SME (`smstart` / `za`) -> REJECTED on ALL 3 ARM64 tiers (including `armv9-sve2`)
            fake_sme = subprocess.CompletedProcess(
                args=["llvm-objdump"],
                returncode=0,
                stdout="       0: d503477f     \tsmstart\tsm\n       4: d65f03c0     \tret\n",
                stderr="",
            )
            with mock.patch("compiler_swarm.portability.subprocess.run", return_value=fake_sme):
                for t_obj in (gen_t, dp_t, sve2_t):
                    with self.assertRaisesRegex(RuntimeError, r"SME"):
                        audit_object_isa_tier(clean_o, t_obj, objdump_executable=tc.objdump_exe)

            # 5. Synthetic BF16/I8MM/FMM mnemonics (`usdot`, `sudot`, `fmmla`, `bfmmla`, `bfdot`) rejected on `generic` & `armv8.2-dotprod`
            for bad_insn in (
                "usdot\tv0.4s, v1.16b, v2.16b",
                "sudot\tv0.4s, v1.16b, v2.4b[0]",
                "fmmla\tz0.s, z1.s, z2.s",
                "bfmmla\tv0.4s, v1.8h, v2.8h",
                "bfdot\tv0.4s, v1.8h, v2.8h",
            ):
                fake_hi = subprocess.CompletedProcess(
                    args=["llvm-objdump"],
                    returncode=0,
                    stdout=f"       0: 4e829420     \t{bad_insn}\n       4: d65f03c0     \tret\n",
                    stderr="",
                )
                with mock.patch("compiler_swarm.portability.subprocess.run", return_value=fake_hi):
                    with self.assertRaises(RuntimeError, msg=f"generic must reject {bad_insn}"):
                        audit_object_isa_tier(clean_o, gen_t, objdump_executable=tc.objdump_exe)
                    with self.assertRaises(RuntimeError, msg=f"armv8.2-dotprod must reject {bad_insn}"):
                        audit_object_isa_tier(clean_o, dp_t, objdump_executable=tc.objdump_exe)

    def test_cli_cross_build_existing_melos_lockfile_and_macos_arm64_dispatch_compile(self) -> None:
        ndk_root = _find_ndk_or_none()
        if ndk_root is None:
            self.skipTest("Android NDK not installed on this machine")

        tc = resolve_toolchain(target_triple=_ANDROID_ARM64_TRIPLE, ndk_root=ndk_root)
        melos_lock = _PROJECT_ROOT / "bundles" / "melos_portable" / "melos_akima_pitch" / "ivaldi.lock.json"
        if not melos_lock.is_file():
            self.skipTest(f"Tracked Melos lockfile not found: {melos_lock}")

        with tempfile.TemporaryDirectory(prefix="ivaldi_cli_arm64_") as td:
            tdir = Path(td)
            out_arm = tdir / "melos_arm64_out"
            cli_proc = subprocess.run(
                [
                    sys.executable,
                    str(_PROJECT_ROOT / "compile_kernel.py"),
                    "--build-lock",
                    str(melos_lock),
                    "--export-dir",
                    str(out_arm),
                    "--target",
                    _ANDROID_ARM64_TRIPLE,
                    "--ndk-root",
                    str(ndk_root),
                    "--no-verify-lock",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(cli_proc.returncode, 0, f"CLI Android cross-build failed:\n{cli_proc.stdout}\n{cli_proc.stderr}")
            out_lib = out_arm / "libmelos_akima_pitch_kernel.a"
            self.assertTrue(out_lib.is_file())
            self.assertEqual(find_writable_globals(out_lib, nm_executable=tc.nm_exe, readobj_executable=tc.readobj_exe), [])

            cross_lock = json.loads((out_arm / "ivaldi.lock.json").read_text(encoding="utf-8"))
            self.assertEqual(cross_lock["schema"], "ivaldi.lock/v1")
            self.assertEqual(cross_lock["target_arch"], "aarch64")
            self.assertIn("aarch64", cross_lock["clang_target_triple"])
            self.assertIn("linux-android23", cross_lock["clang_target_triple"])
            self.assertEqual(cross_lock.get("provenance"), "rebuilt-cross-arch")
            self.assertEqual(cross_lock.get("origin_lock_sha256"), _sha256_text_lf(melos_lock))
            self.assertEqual([t["tier"] for t in cross_lock["tiers"]], ["generic"])

            # Verify ARM64 3-tier dispatcher compiles cleanly for non-Linux/Android ARM64 (Apple Silicon) without <sys/auxv.h>
            spec = _make_dot_kernel_spec()
            disp_c = tdir / "arm64_macos_disp.c"
            disp_c.write_text(render_portable_dispatch_c(spec, list(AARCH64_TIERS), is_windows_target=False), encoding="utf-8")
            disp_o = tdir / "arm64_macos_disp.o"
            mac_cp = subprocess.run(
                ["clang", "--target=arm64-apple-macos11", "-c", "-O3", str(disp_c), "-o", str(disp_o)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if mac_cp.returncode == 0:
                self.assertEqual(find_writable_globals(disp_o, readobj_executable=None), [])

    def test_cmake_ivaldi_kernel_real_ndk_build_so_link_and_tamper_fail_closed(self) -> None:
        ndk_root = _find_ndk_or_none()
        cmake_exe, ninja_exe = _find_cmake_and_ninja()
        if ndk_root is None or cmake_exe is None or ninja_exe is None:
            self.skipTest("Android NDK, CMake, or Ninja not available on this machine")

        toolchain_cmake = ndk_root / "build" / "cmake" / "android.toolchain.cmake"
        if not toolchain_cmake.is_file():
            self.skipTest(f"NDK android.toolchain.cmake not found at {toolchain_cmake}")

        tc = resolve_toolchain(target_triple=_ANDROID_ARM64_TRIPLE, ndk_root=ndk_root)
        ivaldi_cmake = (_PROJECT_ROOT / "cmake" / "IvaldiKernel.cmake").resolve()
        self.assertTrue(ivaldi_cmake.is_file())

        spec = _make_dot_kernel_spec()
        with tempfile.TemporaryDirectory(prefix="ivaldi_cmake_ndk_") as td:
            tdir = Path(td)
            bundle_dir = tdir / "bundle"
            built = build_portable_bundle(
                spec=spec,
                tier_sources={
                    "generic": ("arm_01", _MULTI_TIER_ARM64_C),
                    "armv8.2-dotprod": ("arm_01", _MULTI_TIER_ARM64_C),
                    "armv9-sve2": ("arm_01", _MULTI_TIER_ARM64_C),
                },
                out_dir=bundle_dir,
                build_test_dll=False,
                target_triple=_ANDROID_ARM64_TRIPLE,
                ndk_root=ndk_root,
            )
            lock_sha = _sha256_text_lf(built["lockfile"])

            # Rewrite lockfile & tier sources to Windows CRLF to prove CMake LF-normalization matches Python SHA-256!
            for p_crlf in [built["lockfile"], *(bundle_dir / "sources").glob("*.c")]:
                txt = p_crlf.read_text(encoding="utf-8")
                p_crlf.write_bytes(txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))

            proj_dir = tdir / "proj"
            proj_dir.mkdir()
            (proj_dir / "consumer.c").write_text(
                '#include <stdint.h>\n'
                '#include "arm64_dot_mix_k.h"\n'
                '__attribute__((visibility("default"))) int32_t consumer_entry(const int8_t* a, const int8_t* b, int32_t n, int32_t* out) {\n'
                '    int32_t lvl = arm64_dot_mix_k_ivaldi_tier_level();\n'
                '    if (lvl < 1) return -9;\n'
                '    int32_t rc1 = arm64_dot_mix_k_ivaldi_call_tier(1, a, b, n, out);\n'
                '    if (rc1 != 0) return rc1;\n'
                '    return arm64_dot_mix_k(a, b, n, out);\n'
                '}\n',
                encoding="utf-8",
            )
            (proj_dir / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.19)\n"
                "project(ivaldi_android_sample C)\n"
                f'include("{ivaldi_cmake.as_posix()}")\n'
                "ivaldi_add_kernel(ivaldi_sample\n"
                f'    BUNDLE_DIR "{bundle_dir.as_posix()}"\n'
                f'    EXPECTED_LOCK_SHA256 "{lock_sha}"\n'
                ")\n"
                "add_library(consumer SHARED consumer.c)\n"
                "target_link_libraries(consumer PRIVATE ivaldi_sample)\n",
                encoding="utf-8",
            )

            build_dir = tdir / "build_arm64"
            cfg_cmd = [
                str(cmake_exe),
                "-S",
                str(proj_dir),
                "-B",
                str(build_dir),
                "-G",
                "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
                f"-DCMAKE_TOOLCHAIN_FILE={toolchain_cmake.as_posix()}",
                "-DANDROID_ABI=arm64-v8a",
                "-DANDROID_PLATFORM=android-23",
                "-DCMAKE_BUILD_TYPE=Release",
            ]
            cfg = subprocess.run(cfg_cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(cfg.returncode, 0, f"CMake configure failed:\n{cfg.stdout}\n{cfg.stderr}")
            self.assertIn("tiers=[generic, armv8.2-dotprod, armv9-sve2]", cfg.stdout)

            bld = subprocess.run([str(cmake_exe), "--build", str(build_dir)], capture_output=True, text=True, timeout=60)
            self.assertEqual(bld.returncode, 0, f"CMake build failed:\n{bld.stdout}\n{bld.stderr}")

            lib_a = build_dir / "libivaldi_sample.a"
            lib_so = build_dir / "libconsumer.so"
            self.assertTrue(lib_a.is_file(), f"Missing {lib_a}")
            self.assertTrue(lib_so.is_file(), f"Missing {lib_so}")

            # Verify zero writable globals on CMake-built `libivaldi_sample.a`
            self.assertEqual(
                find_writable_globals(lib_a, nm_executable=tc.nm_exe, readobj_executable=tc.readobj_exe),
                [],
            )

            # Verify `libivaldi_sample.a` defines all 3 tiers + dispatcher symbols
            nm_a = subprocess.run([tc.nm_exe, "--defined-only", "--extern-only", str(lib_a)], capture_output=True, text=True, check=True)
            for sym in (
                "arm64_dot_mix_k",
                "arm64_dot_mix_k_ivaldi_tier_level",
                "arm64_dot_mix_k_ivaldi_call_tier",
                "arm64_dot_mix_k_ivaldi_generic",
                "arm64_dot_mix_k_ivaldi_armv8_2_dotprod",
                "arm64_dot_mix_k_ivaldi_armv9_sve2",
            ):
                self.assertIn(sym, nm_a.stdout, f"Missing symbol `{sym}` in CMake-built libivaldi_sample.a")

            # Verify `libconsumer.so` is a valid ELF64 little-endian AArch64 shared library exporting the symbols
            ro_so = subprocess.run([tc.readobj_exe, "-h", str(lib_so)], capture_output=True, text=True, check=True)
            self.assertIn("elf64-littleaarch64", ro_so.stdout)
            self.assertIn("EM_AARCH64", ro_so.stdout)
            self.assertIn("SharedObject", ro_so.stdout)

            nm_so = subprocess.run([tc.nm_exe, "--dynamic", "--defined-only", str(lib_so)], capture_output=True, text=True, check=True)
            for sym in ("consumer_entry", "arm64_dot_mix_k", "arm64_dot_mix_k_ivaldi_tier_level", "arm64_dot_mix_k_ivaldi_call_tier"):
                self.assertIn(sym, nm_so.stdout, f"Missing dynamic export `{sym}` in libconsumer.so")

            # Verify ISA purity on CMake-compiled object files inside `build_dir`
            obj_map = {p.name: p for p in build_dir.rglob("*.o")}
            disp_o = next((p for n, p in obj_map.items() if "dispatch" in n), None)
            gen_o = next((p for n, p in obj_map.items() if "tier_generic" in n), None)
            dp_o = next((p for n, p in obj_map.items() if "tier_armv8_2_dotprod" in n), None)
            sve2_o = next((p for n, p in obj_map.items() if "tier_armv9_sve2" in n), None)
            self.assertIsNotNone(disp_o)
            self.assertIsNotNone(gen_o)
            self.assertIsNotNone(dp_o)
            self.assertIsNotNone(sve2_o)
            audit_object_isa_tier(disp_o, get_tier_spec("generic", "aarch64"), objdump_executable=tc.objdump_exe)
            audit_object_isa_tier(gen_o, get_tier_spec("generic", "aarch64"), objdump_executable=tc.objdump_exe)
            audit_object_isa_tier(dp_o, get_tier_spec("armv8.2-dotprod", "aarch64"), objdump_executable=tc.objdump_exe)
            _, _, _, sve_z, _ = audit_object_isa_tier(sve2_o, get_tier_spec("armv9-sve2", "aarch64"), objdump_executable=tc.objdump_exe)
            self.assertGreater(sve_z, 0)

            # Verify armeabi-v7a cleanly falls back to `generic` only!
            build_v7 = tdir / "build_armv7"
            cfg_v7 = subprocess.run(
                [
                    str(cmake_exe),
                    "-S",
                    str(proj_dir),
                    "-B",
                    str(build_v7),
                    "-G",
                    "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
                    f"-DCMAKE_TOOLCHAIN_FILE={toolchain_cmake.as_posix()}",
                    "-DANDROID_ABI=armeabi-v7a",
                    "-DANDROID_PLATFORM=android-23",
                    "-DCMAKE_BUILD_TYPE=Release",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(cfg_v7.returncode, 0, f"armeabi-v7a configure failed:\n{cfg_v7.stdout}\n{cfg_v7.stderr}")
            self.assertIn("tiers=[generic]", cfg_v7.stdout)
            bld_v7 = subprocess.run([str(cmake_exe), "--build", str(build_v7)], capture_output=True, text=True, timeout=60)
            self.assertEqual(bld_v7.returncode, 0, f"armeabi-v7a build failed:\n{bld_v7.stdout}\n{bld_v7.stderr}")
            self.assertTrue((build_v7 / "libconsumer.so").is_file())

            # Fail-closed tamper test #1: wrong EXPECTED_LOCK_SHA256
            bad_pin_proj = tdir / "proj_bad_pin"
            bad_pin_proj.mkdir()
            (bad_pin_proj / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.19)\n"
                "project(ivaldi_bad_pin C)\n"
                f'include("{ivaldi_cmake.as_posix()}")\n'
                "ivaldi_add_kernel(ivaldi_sample\n"
                f'    BUNDLE_DIR "{bundle_dir.as_posix()}"\n'
                '    EXPECTED_LOCK_SHA256 "0000000000000000000000000000000000000000000000000000000000000000"\n'
                ")\n",
                encoding="utf-8",
            )
            cfg_bad_pin = subprocess.run(
                [
                    str(cmake_exe),
                    "-S",
                    str(bad_pin_proj),
                    "-B",
                    str(tdir / "build_bad_pin"),
                    "-G",
                    "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
                    f"-DCMAKE_TOOLCHAIN_FILE={toolchain_cmake.as_posix()}",
                    "-DANDROID_ABI=arm64-v8a",
                    "-DANDROID_PLATFORM=android-23",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertNotEqual(cfg_bad_pin.returncode, 0)
            self.assertIn("Lockfile SHA-256 mismatch", cfg_bad_pin.stderr)

            # Fail-closed tamper test #1b: empty EXPECTED_LOCK_SHA256 "" MUST be rejected (CMP0174 / pin-bypass guard)
            empty_pin_proj = tdir / "proj_empty_pin"
            empty_pin_proj.mkdir()
            (empty_pin_proj / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.19)\n"
                "project(ivaldi_empty_pin C)\n"
                f'include("{ivaldi_cmake.as_posix()}")\n'
                "ivaldi_add_kernel(ivaldi_sample\n"
                f'    BUNDLE_DIR "{bundle_dir.as_posix()}"\n'
                '    EXPECTED_LOCK_SHA256 ""\n'
                ")\n",
                encoding="utf-8",
            )
            cfg_empty_pin = subprocess.run(
                [
                    str(cmake_exe),
                    "-S",
                    str(empty_pin_proj),
                    "-B",
                    str(tdir / "build_empty_pin"),
                    "-G",
                    "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
                    f"-DCMAKE_TOOLCHAIN_FILE={toolchain_cmake.as_posix()}",
                    "-DANDROID_ABI=arm64-v8a",
                    "-DANDROID_PLATFORM=android-23",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertNotEqual(cfg_empty_pin.returncode, 0)
            self.assertIn("EXPECTED_LOCK_SHA256 cannot be empty", cfg_empty_pin.stderr)

            # Fail-closed tamper test #1c: 1-byte edit to locked header file rejected via header_sha256
            hdr_file = bundle_dir / "arm64_dot_mix_k.h"
            orig_hdr = hdr_file.read_text(encoding="utf-8")
            hdr_file.write_text(orig_hdr + "/* tampered header */\n", encoding="utf-8")
            cfg_hdr_tamper = subprocess.run(
                [
                    str(cmake_exe),
                    "-S",
                    str(proj_dir),
                    "-B",
                    str(tdir / "build_hdr_tamper"),
                    "-G",
                    "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
                    f"-DCMAKE_TOOLCHAIN_FILE={toolchain_cmake.as_posix()}",
                    "-DANDROID_ABI=arm64-v8a",
                    "-DANDROID_PLATFORM=android-23",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            hdr_file.write_text(orig_hdr, encoding="utf-8")
            self.assertNotEqual(cfg_hdr_tamper.returncode, 0)
            self.assertIn("Header SHA-256 tamper/mismatch", cfg_hdr_tamper.stderr)

            # Fail-closed tamper test #2: 1-byte edit to locked C source
            gen_src = bundle_dir / "sources" / "arm64_dot_mix_k_generic.c"
            gen_src.write_text(gen_src.read_text(encoding="utf-8") + "/* tampered */\n", encoding="utf-8")
            cfg_tamper = subprocess.run(
                [
                    str(cmake_exe),
                    "-S",
                    str(proj_dir),
                    "-B",
                    str(tdir / "build_tamper"),
                    "-G",
                    "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
                    f"-DCMAKE_TOOLCHAIN_FILE={toolchain_cmake.as_posix()}",
                    "-DANDROID_ABI=arm64-v8a",
                    "-DANDROID_PLATFORM=android-23",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertNotEqual(cfg_tamper.returncode, 0)
            self.assertIn("Source SHA-256 tamper/mismatch", cfg_tamper.stderr)

    def test_adb_runner_mocked_lifecycle_and_real_ndk_elf_compile(self) -> None:
        # 1. Input safety validation on AdbEvalRunner
        for bad_root in ("/", "/data", "/data/local/tmp", "/data/local/tmp/../system", "/tmp/ivaldi"):
            with self.assertRaises(ValueError, msg=f"Unsafe remote_root `{bad_root}` must be rejected"):
                AdbEvalRunner(remote_root=bad_root)

        runner = AdbEvalRunner(serial="EMU1234", default_timeout=10.0)
        with tempfile.TemporaryDirectory(prefix="ivaldi_adb_mock_") as td:
            tdir = Path(td)
            fake_elf = tdir / "eval_harness"
            fake_elf.write_bytes(b"\x7fELFdummy")
            extra_data = tdir / "cases.bin"
            extra_data.write_bytes(b"1234")

            for bad_rid in ("../escape", "a;rm -rf /", "has space", ""):
                with self.assertRaises(ValueError):
                    runner.run_executable(fake_elf, run_id=bad_rid)

            # 2. Happy path: mkdir -> push exe -> push extra -> chmod -> shell -> rm -rf
            calls: list[list[str]] = []

            def _mock_ok(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(list(cmd))
                if cmd[-2] == "shell" and "__IVALDI_EXIT_CODE__" in cmd[-1]:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout='{"ok": true, "tier": 2, "median_ms": 0.123}\n__IVALDI_EXIT_CODE__=0\n',
                        stderr="",
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("compiler_swarm.adb_runner.subprocess.run", side_effect=_mock_ok):
                res = runner.run_executable(
                    fake_elf,
                    args=["--iters", "100"],
                    extra_files=[extra_data],
                    run_id="test_ok_01",
                    env={"IVALDI_MODE": "bench"},
                )
            self.assertTrue(res.ok, res)
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(res.payload["tier"], 2)
            self.assertAlmostEqual(res.payload["median_ms"], 0.123)
            self.assertEqual(res.remote_dir, "/data/local/tmp/ivaldi_eval/test_ok_01")
            non_start = [c for c in calls if c != ["adb", "start-server"]]
            self.assertEqual(non_start[0][:4], ["adb", "-s", "EMU1234", "shell"])
            self.assertIn("mkdir '/data/local/tmp/ivaldi_eval/test_ok_01'", non_start[0][-1])
            self.assertEqual(non_start[1][3], "push")
            self.assertEqual(non_start[2][3], "push")
            self.assertIn("chmod 755", non_start[3][-1])
            self.assertIn("IVALDI_MODE='bench' './eval_harness' '--iters' '100'", non_start[4][-1])
            self.assertIn("rm -rf -- '/data/local/tmp/ivaldi_eval/test_ok_01'", non_start[-1][-1])

            # 3. Legacy adb returns exit 0, but sentinel catches SIGILL (132) AND cleanup still runs!
            calls.clear()

            def _mock_sigill(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(list(cmd))
                if cmd[-2] == "shell" and "__IVALDI_EXIT_CODE__" in cmd[-1]:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="\n__IVALDI_EXIT_CODE__=132\n",
                        stderr="Illegal instruction",
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("compiler_swarm.adb_runner.subprocess.run", side_effect=_mock_sigill):
                res_ill = runner.run_executable(fake_elf, run_id="test_sigill_02")
            self.assertFalse(res_ill.ok)
            self.assertEqual(res_ill.exit_code, 132)
            self.assertIn("rm -rf -- '/data/local/tmp/ivaldi_eval/test_sigill_02'", calls[-1][-1])

            # 4. Timeout during execution -> kills remote PID, timed_out=True, AND cleanup still runs!
            calls.clear()

            def _mock_timeout(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(list(cmd))
                if cmd[-2] == "shell" and "__IVALDI_EXIT_CODE__" in cmd[-1]:
                    raise subprocess.TimeoutExpired(cmd, timeout=5.0)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("compiler_swarm.adb_runner.subprocess.run", side_effect=_mock_timeout):
                res_to = runner.run_executable(fake_elf, timeout=5.0, run_id="test_timeout_03")
            self.assertFalse(res_to.ok)
            self.assertTrue(res_to.timed_out)
            self.assertTrue(any("kill -9" in c[-1] for c in calls if len(c) >= 2 and c[-2] == "shell"))
            self.assertIn("rm -rf -- '/data/local/tmp/ivaldi_eval/test_timeout_03'", calls[-1][-1])

            # 5. Malformed JSON stdout -> ok=False AND cleanup still runs!
            calls.clear()

            def _mock_bad_json(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(list(cmd))
                if cmd[-2] == "shell" and "__IVALDI_EXIT_CODE__" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="not json\n__IVALDI_EXIT_CODE__=0\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("compiler_swarm.adb_runner.subprocess.run", side_effect=_mock_bad_json):
                res_bj = runner.run_executable(fake_elf, run_id="test_badjson_04")
            self.assertFalse(res_bj.ok)
            self.assertIn("JSON", res_bj.error)
            self.assertIn("rm -rf -- '/data/local/tmp/ivaldi_eval/test_badjson_04'", calls[-1][-1])

            # 5b. Fail-closed on missing exit sentinel AND non-boolean/missing `ok` field!
            calls.clear()

            def _mock_missing_sentinel(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(list(cmd))
                if cmd[-2] == "shell" and "__IVALDI_EXIT_CODE__" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}\n', stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("compiler_swarm.adb_runner.subprocess.run", side_effect=_mock_missing_sentinel):
                res_ms = runner.run_executable(fake_elf, run_id="test_nosent_05")
            self.assertFalse(res_ms.ok)
            self.assertIn("sentinel", res_ms.error.lower())

            def _mock_truthy_str_ok(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if cmd[-2] == "shell" and "__IVALDI_EXIT_CODE__" in cmd[-1]:
                    return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": "false"}\n__IVALDI_EXIT_CODE__=0\n', stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("compiler_swarm.adb_runner.subprocess.run", side_effect=_mock_truthy_str_ok):
                res_fok = runner.run_executable(fake_elf, run_id="test_fakeok_06")
            self.assertFalse(res_fok.ok)

            # 5c. Invalid ANDROID_NDK_HOME env var fails closed (never silently falls back)
            with mock.patch.dict(os.environ, {"ANDROID_NDK_HOME": str(tdir / "nonexistent_ndk")}, clear=False):
                with self.assertRaises(FileNotFoundError):
                    discover_ndk_root()

            # 6. Real NDK 28 `compile_android_test_elf` (both Release -O3 and UBSan -fsanitize-trap=undefined)
            ndk_root = _find_ndk_or_none()
            if ndk_root is not None:
                tc = resolve_toolchain(target_triple=_ANDROID_ARM64_TRIPLE, ndk_root=ndk_root)
                spec = _make_dot_kernel_spec()
                bdir = tdir / "elf_bundle"
                built = build_portable_bundle(
                    spec=spec,
                    tier_sources={
                        "generic": ("arm_01", _MULTI_TIER_ARM64_C),
                        "armv8.2-dotprod": ("arm_01", _MULTI_TIER_ARM64_C),
                        "armv9-sve2": ("arm_01", _MULTI_TIER_ARM64_C),
                    },
                    out_dir=bdir,
                    target_triple=_ANDROID_ARM64_TRIPLE,
                    ndk_root=ndk_root,
                )
                harness_c = tdir / "harness.c"
                harness_c.write_text(
                    '#include <stdio.h>\n'
                    '#include <stdint.h>\n'
                    '#include "arm64_dot_mix_k.h"\n'
                    'int main(void) {\n'
                    '    int8_t a[16] = {1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8};\n'
                    '    int8_t b[16] = {1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2};\n'
                    '    int32_t out = 0;\n'
                    '    int32_t rc = arm64_dot_mix_k(a, b, 16, &out);\n'
                    '    printf("{\\"ok\\": %s, \\"rc\\": %d, \\"out\\": %d, \\"tier\\": %d}\\n",\n'
                    '           (rc == 0 && out == 108) ? "true" : "false", rc, out, arm64_dot_mix_k_ivaldi_tier_level());\n'
                    '    return rc == 0 ? 0 : 1;\n'
                    '}\n',
                    encoding="utf-8",
                )
                rel_elf = compile_android_test_elf(
                    [harness_c],
                    tdir / "harness_rel",
                    target_triple=_ANDROID_ARM64_TRIPLE,
                    ndk_root=ndk_root,
                    include_dirs=[bdir],
                    link_libs=[built["static_lib"]],
                    ubsan=False,
                )
                ub_elf = compile_android_test_elf(
                    [harness_c],
                    tdir / "harness_ubsan",
                    target_triple=_ANDROID_ARM64_TRIPLE,
                    ndk_root=ndk_root,
                    include_dirs=[bdir],
                    link_libs=[built["static_lib"]],
                    ubsan=True,
                )
                for elf_p in (rel_elf, ub_elf):
                    self.assertTrue(elf_p.is_file())
                    ro_h = subprocess.run([tc.readobj_exe, "-h", "--program-headers", str(elf_p)], capture_output=True, text=True, check=True)
                    self.assertIn("elf64-littleaarch64", ro_h.stdout)
                    self.assertIn("Class: 64-bit", ro_h.stdout)
                    self.assertIn("LittleEndian", ro_h.stdout)
                    self.assertIn("EM_AARCH64", ro_h.stdout)
                    self.assertIn("PT_INTERP", ro_h.stdout)


if __name__ == "__main__":
    unittest.main()
