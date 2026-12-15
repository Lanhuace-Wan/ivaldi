"""Comprehensive unit & edge-case tests for Cross-Device Multi-ISA Portability,
Declarative JSON Domain Constraints, and Token-Efficiency / Fail-Closed Upgrades.
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from compiler_swarm.auto_fuzzer import (
    CanaryBufferPool,
    build_auto_guard_cases,
    build_auto_seed_cases,
    build_out_of_domain_safety_cases,
    materialize_workload,
)
from compiler_swarm.blackboard import Blackboard, Candidate, Telemetry
from compiler_swarm.domain_constraints import (
    DomainConstraintSpec,
    check_buffer_values_domain,
    safe_eval_expr,
    validate_inputs_against_domain,
)
from compiler_swarm.float_metrics import decode_typed_array, encode_typed_array
from compiler_swarm.generic_compiler import GenericBenchmarkAdapter
from compiler_swarm.ir_contract import (
    DTYPE_INFO,
    CompileProfile,
    GenericKernelSpec,
    ParamSpec,
    eval_len_expr,
    export_static_library,
)
from compiler_swarm.llm_client import (
    LLMResponse,
    apply_search_replace_blocks,
    extract_c_and_summary,
    extract_c_or_apply_patch,
    extract_json_payload,
)
from compiler_swarm.portability import (
    ISATierSpec,
    _FORBIDDEN_TARGET_ATTR_RE,
    _sha256_text_lf,
    audit_object_isa_tier,
    audit_tier_extern_symbols,
    build_from_lockfile,
    build_portable_bundle,
    detect_host_arch_family,
    get_tier_spec,
    has_forbidden_target_attr,
    has_unguarded_x86_intrin_include,
    profile_flags_for_isa_tier,
    render_portable_dispatch_c,
    try_compile_source_for_tier,
)
from compiler_swarm.scheduler import SwarmScheduler
from compiler_swarm.token_telemetry import TokenLedger
from compiler_swarm.toolchain import _extract_hot_asm_snippet, _is_macho_binary, find_writable_globals
from compiler_swarm.worker import run_verify


class _FakeLLMClient:
    """Deterministic fake LLM client for testing fail-closed Red-Team, SHA dedup, patch repair & laggard pruning."""

    def __init__(self, responses: list[LLMResponse]):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.ledger = TokenLedger()

    def generate(self, tier: str, prompt: str, timeout: int = 360, *, role: str = "u", island: str = "u", generation: int = 0) -> LLMResponse:
        self.calls.append({"tier": tier, "role": role, "island": island, "generation": generation, "prompt": prompt})
        resp = self._responses.pop(0)
        rec = self.ledger.record(
            tier=tier,
            model_label=resp.model_label,
            role=role,
            island=island,
            generation=generation,
            ok=resp.ok,
            latency_s=0.1,
            prompt_tokens=resp.prompt_tokens or 500,
            completion_tokens=resp.completion_tokens or 100,
            reasoning_tokens=0,
            total_tokens=(resp.prompt_tokens or 500) + (resp.completion_tokens or 100),
            prompt_chars=len(prompt),
            completion_chars=len(resp.text),
            usage_source="api_exact",
            outcome="pending" if resp.ok else "llm_error",
        )
        resp.call_id = rec.call_id
        return resp


class TestPortabilityDomainAndTokens(unittest.TestCase):
    def test_safe_eval_expr_ast_sandbox_blocks_code_execution(self) -> None:
        self.assertEqual(safe_eval_expr("n * 3 + max(1, hop // 2)", {"n": 10, "hop": 8}), 34)
        self.assertTrue(safe_eval_expr("hop <= block and block % 4 == 0", {"hop": 16, "block": 64}))
        self.assertEqual(safe_eval_expr("a if a > b else b", {"a": 3, "b": 9}), 9)

        malicious = [
            "().__class__.__base__.__subclasses__()",
            "__import__('os').system('echo pwn')",
            "(lambda x: x)(1)",
            "[x for x in (1, 2)]",
            "n.bit_length()",
            "1 << 100",
            "1 << -2",
        ]
        for expr in malicious:
            with self.assertRaises(ValueError, msg=f"Malicious expression `{expr}` must be rejected"):
                safe_eval_expr(expr, {"n": 5})

    def test_param_and_domain_constraint_validation_and_bounds(self) -> None:
        with self.assertRaises(ValueError):
            ParamSpec(name="x", kind="buffer", dtype="f32", elem_min=5.0, elem_max=-5.0)
        with self.assertRaises(ValueError):
            ParamSpec(name="x", kind="buffer", dtype="f64", monotonic="inc", min_step=0.0)
        with self.assertRaises(ValueError):
            DomainConstraintSpec(expr="a.b <= 1")

        # Alias normalization via `from_raw` (both `elem_min`/`elem_max` and nested `"domain"` object)
        p = ParamSpec.from_raw(
            {
                "name": "audio",
                "kind": "buffer",
                "dtype": "f32",
                "direction": "in",
                "len_expr": "n",
                "domain": {"min": -2.5, "max": 2.5, "require_finite": True, "check": "precondition"},
            }
        )
        self.assertEqual(p.effective_elem_min, -2.5)
        self.assertEqual(p.effective_elem_max, 2.5)
        self.assertTrue(p.require_finite)
        self.assertEqual(p.effective_domain_check, "precondition")

    def test_domain_precondition_redteam_filtering_and_ood_memory_safety_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text(
                "def clamp_table_oracle(x, lut, n):\n"
                "    out = []\n"
                "    for v in x:\n"
                "        idx = max(0, min(7, int((v + 1.0) * 3.5)))\n"
                "        out.append(lut[idx])\n"
                "    return {'y': out}\n",
                encoding="utf-8",
            )
            sp_path = tdir / "spec.json"
            sp_path.write_text(
                json.dumps(
                    {
                        "id": "test_dom_safety",
                        "title": "Test Domain Precondition & OOD Memory Safety",
                        "symbol_name": "clamp_table_k",
                        "quadrant": "TEST",
                        "domain_tags": ["dsp"],
                        "oracle_file": "ora.py",
                        "oracle_func": "clamp_table_oracle",
                        "semantics_doc": "Lookup LUT using clamped index.",
                        "params": [
                            {
                                "name": "x",
                                "kind": "buffer",
                                "dtype": "f32",
                                "direction": "in",
                                "len_expr": "n",
                                "elem_min": -1.0,
                                "elem_max": 1.0,
                                "require_finite": True,
                                "domain_check": "precondition",
                            },
                            {
                                "name": "lut",
                                "kind": "buffer",
                                "dtype": "f32",
                                "direction": "in",
                                "len_expr": "8",
                                "elem_min": -10.0,
                                "elem_max": 10.0,
                            },
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 1024, "role": "length"},
                            {"name": "y", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n"},
                        ],
                        "primary_workload": {"n": 32, "lut": [0.1 * i for i in range(8)]},
                        "scale_workload": {"n": 128, "lut": [0.1 * i for i in range(8)]},
                        "verification": {"mode": "float_tol", "all_finite": True, "max_abs_err": 1e-6, "max_rmse": 1e-6, "min_pearson_corr": 0.999},
                    }
                ),
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp_path)

            # 1. All auto-generated seed buffers must strictly respect `[-1.0, +1.0]` (including empty n=0)
            seeds = build_auto_seed_cases(adapter.kspec)
            self.assertTrue(any(cid == "auto_len_0" for cid, _, _ in seeds))
            self.assertTrue(any(cid == "auto_pat_domain_min" for cid, _, _ in seeds))
            for _, _, inp in seeds:
                x_len = inp["x"]["len"]
                arr = decode_typed_array(inp["x"]["b64"], "f32", x_len)
                for v in arr:
                    self.assertGreaterEqual(v, -1.0)
                    self.assertLessEqual(v, 1.0)

            # 2. Red-Team parser rejects out-of-precondition `1e30` attack while accepting in-domain `-1.0..1.0`
            rejected = adapter.parse_red_team_case({"n": 2, "x": [1e30, -1e30], "lut": [0.0] * 8})
            self.assertIsNone(rejected, "Out-of-precondition Red-Team inputs must be filtered out")
            accepted = adapter.parse_red_team_case({"n": 2, "x": [-1.0, 1.0], "lut": [0.5] * 8})
            self.assertIsNotNone(accepted)

            # 3. Out-of-domain safety cases exist and catch OOB writes caused by out-of-domain spikes/NaNs!
            ood = build_out_of_domain_safety_cases(adapter.kspec)
            self.assertGreaterEqual(len(ood), 2)

            cases_p = tdir / "cases.json"
            ces = [
                {"id": c.id, "source": c.source, "description": c.description, "inputs": c.inputs, "expected": c.expected}
                for c in adapter.build_seed_counterexamples()
            ]
            cases_p.write_text(json.dumps(ces), encoding="utf-8")

            # Safe C kernel clamps float->index even on NaN / +/-1e6
            safe_c = tdir / "safe.c"
            safe_c.write_text(
                "#include <stdint.h>\n#include <math.h>\n"
                "#ifdef _WIN32\n#define T_EXP __declspec(dllexport)\n#else\n#define T_EXP __attribute__((visibility(\"default\")))\n#endif\n"
                "T_EXP int32_t clamp_table_k(const float* x, const float* lut, int32_t n, float* y) {\n"
                "    if (n < 0 || n > 1024) return -1;\n"
                "    if (!lut) return -1;\n"
                "    if (n > 0 && (!x || !y)) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) {\n"
                "        float v = x[i];\n"
                "        int32_t idx = (isfinite(v)) ? (int32_t)((v + 1.0f) * 3.5f) : 0;\n"
                "        if (idx < 0) idx = 0;\n"
                "        if (idx > 7) idx = 7;\n"
                "        y[i] = lut[idx];\n"
                "    }\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            safe_dll = tdir / "safe.dll"
            pic_f = [] if sys.platform == "win32" else ["-fPIC"]
            math_f = [] if sys.platform == "win32" else ["-lm"]
            subprocess.run(["clang", "-shared", "-O2", *pic_f, str(safe_c), "-o", str(safe_dll), *math_f], check=True)
            res_safe = run_verify(f"spec:{sp_path}", safe_dll, cases_p)
            self.assertTrue(res_safe["guard_passed"] and res_safe["correctness_passed"], res_safe)

            # Unsafe C kernel trusts precondition blindly and corrupts output canary when x[0] > 1.0!
            unsafe_c = tdir / "unsafe.c"
            unsafe_c.write_text(
                "#include <stdint.h>\n"
                "#ifdef _WIN32\n#define T_EXP __declspec(dllexport)\n#else\n#define T_EXP __attribute__((visibility(\"default\")))\n#endif\n"
                "T_EXP int32_t clamp_table_k(const float* x, const float* lut, int32_t n, float* y) {\n"
                "    if (n < 0 || n > 1024 || !lut) return -1;\n"
                "    if (n > 0 && (!x || !y)) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) {\n"
                "        if (x[i] > 100.0f) { y[n] = 99.0f; } /* OOB canary corruption on OOD spike! */\n"
                "        int32_t idx = (int32_t)((x[i] + 1.0f) * 3.5f);\n"
                "        if (idx < 0) idx = 0; else if (idx > 7) idx = 7;\n"
                "        y[i] = lut[idx];\n"
                "    }\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            unsafe_dll = tdir / "unsafe.dll"
            subprocess.run(["clang", "-shared", "-O2", *pic_f, str(unsafe_c), "-o", str(unsafe_dll), *math_f], check=True)
            res_unsafe = run_verify(f"spec:{sp_path}", unsafe_dll, cases_p)
            self.assertFalse(res_unsafe["correctness_passed"])
            self.assertIn("Out-of-domain memory safety failure", res_unsafe["failed_case"])

    def test_deopt_domain_constraints_and_zero_mutation_on_deopt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text(
                "def scale_deopt_oracle(buf, n, hop, block):\n"
                "    return {'buf': [v * 2.0 for v in buf]}\n",
                encoding="utf-8",
            )
            sp_path = tdir / "spec_deopt.json"
            sp_path.write_text(
                json.dumps(
                    {
                        "id": "test_deopt_dom",
                        "title": "Test Deopt Domain & Zero Mutation",
                        "symbol_name": "scale_deopt_k",
                        "quadrant": "TEST",
                        "domain_tags": ["dsp"],
                        "oracle_file": "ora.py",
                        "oracle_func": "scale_deopt_oracle",
                        "semantics_doc": "",
                        "params": [
                            {
                                "name": "buf",
                                "kind": "buffer",
                                "dtype": "f32",
                                "direction": "inout",
                                "len_expr": "n",
                                "elem_min": -5.0,
                                "elem_max": 5.0,
                                "require_finite": True,
                                "domain_check": "deopt",
                            },
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 256, "role": "length"},
                            {"name": "hop", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 64},
                            {"name": "block", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 4, "max_val": 64},
                        ],
                        "domain_constraints": [
                            {"expr": "hop <= block", "enforcement": "deopt", "description": "hop cannot exceed block"}
                        ],
                        "primary_workload": {"n": 16, "hop": 4, "block": 8},
                        "scale_workload": {"n": 32, "hop": 4, "block": 8},
                        "verification": {"mode": "float_tol", "all_finite": True, "max_abs_err": 1e-6, "max_rmse": 1e-6, "min_pearson_corr": 0.999},
                    }
                ),
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp_path)
            guards = dict(build_auto_guard_cases(adapter.kspec))
            self.assertTrue(any("elem_min" in k for k in guards), f"Missing elem_min guard in {list(guards)}")
            self.assertTrue(any("elem_max" in k for k in guards), f"Missing elem_max guard in {list(guards)}")
            self.assertTrue(any("NaN" in k for k in guards), f"Missing NaN guard in {list(guards)}")
            self.assertIn("domain_constraint(hop <= block)", guards)
            # Oracle automatically returns `__deopt__` when `hop > block`
            self.assertEqual(adapter.run_python_oracle(guards["domain_constraint(hop <= block)"]), {"__deopt__": True})

            cases_p = tdir / "cases.json"
            cases_p.write_text(json.dumps([]), encoding="utf-8")

            # Buggy single-pass kernel mutates `buf[0]` BEFORE discovering `buf[1] > 5.0` and returning `-1`!
            buggy_c = tdir / "buggy_deopt.c"
            buggy_c.write_text(
                "#include <stdint.h>\n#include <math.h>\n"
                "#ifdef _WIN32\n#define T_EXP __declspec(dllexport)\n#else\n#define T_EXP __attribute__((visibility(\"default\")))\n#endif\n"
                "T_EXP int32_t scale_deopt_k(float* buf, int32_t n, int32_t hop, int32_t block) {\n"
                "    if (n < 1 || n > 256 || hop < 1 || hop > 64 || block < 4 || block > 64 || hop > block || !buf) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) {\n"
                "        if (!isfinite(buf[i]) || buf[i] < -5.0f || buf[i] > 5.0f) return -1;\n"
                "        buf[i] *= 2.0f; /* BUG: mutates buf[0..i-1] before failing on index i! */\n"
                "    }\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            buggy_dll = tdir / "buggy_deopt.dll"
            pic_f = [] if sys.platform == "win32" else ["-fPIC"]
            math_f = [] if sys.platform == "win32" else ["-lm"]
            subprocess.run(["clang", "-shared", "-O2", *pic_f, str(buggy_c), "-o", str(buggy_dll), *math_f], check=True)
            res_buggy = run_verify(f"spec:{sp_path}", buggy_dll, cases_p)
            self.assertFalse(res_buggy["guard_passed"])
            self.assertIn("mutated", res_buggy["failed_case"])

    @unittest.skipUnless(detect_host_arch_family() == "x86_64", "x86-64 multi-ISA disassembly & CPUID test")
    def test_multi_isa_purity_audit_runtime_dispatch_and_reproducible_lockfile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            gen_tier = get_tier_spec("generic", "x86_64")
            v3_tier = get_tier_spec("x86-64-v3", "x86_64")
            v4_tier = get_tier_spec("x86-64-v4", "x86_64")

            # 1. `profile_flags_for_isa_tier` MUST strip `-mfma` from `generic`!
            prof = CompileProfile(math_mode="fma_fast", extra_flags=["-mfma", "-march=native"])
            gen_flags = profile_flags_for_isa_tier(prof, gen_tier)
            self.assertNotIn("-mfma", gen_flags)
            self.assertNotIn("-march=native", gen_flags)

            # 2. `audit_object_isa_tier` MUST reject AVX2/FMA object on `generic` and AVX-512 object on `x86-64-v3`!
            avx512_c = tdir / "avx512_only.c"
            avx512_c.write_text(
                "#include <immintrin.h>\n"
                "void f512(float* p) { __m512 v = _mm512_loadu_ps(p); _mm512_storeu_ps(p, _mm512_add_ps(v, v)); }\n",
                encoding="utf-8",
            )
            avx512_o = tdir / "avx512_only.o"
            subprocess.run(["clang", "-c", "-O3", "-march=x86-64-v4", str(avx512_c), "-o", str(avx512_o)], check=True)
            with self.assertRaises(RuntimeError):
                audit_object_isa_tier(avx512_o, gen_tier)
            with self.assertRaises(RuntimeError):
                audit_object_isa_tier(avx512_o, v3_tier)
            tot, _, _, zmm, _ = audit_object_isa_tier(avx512_o, v4_tier)
            self.assertGreater(tot, 0)
            self.assertGreater(zmm, 0)

            # 3. Full multi-ISA bundle build, per-tier `_ivaldi_call_tier` execution, zero `.bss`, & lockfile reproducibility
            kspec = GenericKernelSpec(
                id="portable_vec_add",
                title="Portable Multi-ISA Vec Add",
                symbol_name="portable_vec_add_k",
                quadrant="TEST",
                domain_tags=["dsp"],
                params=[
                    ParamSpec(name="a", kind="buffer", dtype="f32", direction="in", len_expr="n"),
                    ParamSpec(name="b", kind="buffer", dtype="f32", direction="in", len_expr="n"),
                    ParamSpec(name="n", kind="scalar", dtype="i32", direction="in", min_val=0, max_val=4096, role="length"),
                    ParamSpec(name="out", kind="buffer", dtype="f32", direction="out", len_expr="n"),
                ],
                oracle_file="dummy.py",
                oracle_func="dummy",
                semantics_doc="",
                primary_workload={"n": 33},
                scale_workload={"n": 129},
                primary_label="33",
                scale_label="129",
                scale_ratio_name="4x",
                throughput_unit="M/s",
                throughput_work_expr="n / 1e6",
                compile_profile=prof,
            )

            multi_c = """
#include <stdint.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

int32_t portable_vec_add_k(const float* a, const float* b, int32_t n, float* out) {
    if (n < 0 || n > 4096) return -1;
    if (n > 0 && (!a || !b || !out)) return -1;
    int32_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
#elif defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
#endif
    for (; i < n; ++i) out[i] = a[i] + b[i];
    return 0;
}
"""
            ce = {
                "id": "c33",
                "source": "seed",
                "description": "33 elems",
                "inputs": {
                    "n": 33,
                    "a": {"len": 33, "b64": encode_typed_array([float(i) for i in range(33)], "f32")},
                    "b": {"len": 33, "b64": encode_typed_array([10.0] * 33, "f32")},
                },
                "expected": {
                    "out": {"len": 33, "b64": encode_typed_array([float(i) + 10.0 for i in range(33)], "f32")},
                },
            }
            b_dir1 = tdir / "bundle1"
            built1 = build_portable_bundle(
                spec=kspec,
                tier_sources={
                    "generic": ("multi_01", multi_c),
                    "x86-64-v3": ("multi_01", multi_c),
                    "x86-64-v4": ("multi_01", multi_c),
                },
                out_dir=b_dir1,
                counterexamples=[ce],
                build_test_dll=False,
            )
            # Zero writable globals across the ENTIRE static archive (including `dispatch.o`)!
            self.assertEqual(find_writable_globals(built1["static_lib"], readobj_executable=None), [])

            # Rebuild deterministically into a second directory via `build_from_lockfile` (Zero-LLM)
            b_dir2 = tdir / "bundle2"
            rebuilt = build_from_lockfile(built1["lockfile"], out_dir=b_dir2, verify=True)
            self.assertTrue(rebuilt["reproducible_match_previous_lock"])
            self.assertEqual(built1["archive_sha256"], rebuilt["archive_sha256"])
            self.assertIn("generic", rebuilt["verification"]["verified_tiers"])

            # Tampering 1 character of locked C source on an IN-PLACE rebuild must fail closed AND preserve lockfile + lib!
            orig_lock_bytes = built1["lockfile"].read_bytes()
            orig_lib_bytes = built1["static_lib"].read_bytes()
            gen_src = b_dir1 / "sources" / "portable_vec_add_k_generic.c"
            orig_gen_txt = gen_src.read_text(encoding="utf-8")
            gen_src.write_text(orig_gen_txt + "/* tamper */\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_from_lockfile(built1["lockfile"], out_dir=None, verify=False)
            self.assertTrue(built1["lockfile"].is_file(), "In-place failed rebuild must NEVER delete ivaldi.lock.json")
            self.assertEqual(built1["lockfile"].read_bytes(), orig_lock_bytes)
            self.assertEqual(built1["static_lib"].read_bytes(), orig_lib_bytes)

            # Restore source and verify Windows `core.autocrlf=true` CRLF line-ending immunity + bit-exact archive SHA!
            gen_src.write_bytes(orig_gen_txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
            ce_file = b_dir1 / "zone1_cases.json"
            orig_ce_txt = ce_file.read_text(encoding="utf-8")
            ce_file.write_bytes(orig_ce_txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
            rebuilt_crlf = build_from_lockfile(built1["lockfile"], out_dir=tdir / "bundle_crlf", verify=True)
            self.assertTrue(rebuilt_crlf["reproducible_match_previous_lock"])
            self.assertEqual(built1["archive_sha256"], rebuilt_crlf["archive_sha256"])

            # Restore canonical LF and verify in-place rebuild, path traversal & spec_sha256 tamper checks
            gen_src.write_text(orig_gen_txt, encoding="utf-8", newline="\n")
            ce_file.write_text(orig_ce_txt, encoding="utf-8", newline="\n")
            rebuilt_inplace = build_from_lockfile(built1["lockfile"], out_dir=None, verify=True)
            self.assertTrue(rebuilt_inplace["reproducible_match_previous_lock"])

            bad_lock_doc = json.loads(orig_lock_bytes.decode("utf-8"))
            bad_lock_doc["tiers"][0]["source_relpath"] = "../escape.c"
            bad_lock_p = b_dir1 / "bad_traversal.lock.json"
            bad_lock_p.write_text(json.dumps(bad_lock_doc), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_from_lockfile(bad_lock_p, out_dir=tdir / "bundle_bad", verify=False)

            # Non-static helper function and `__attribute__((target(...)))` must be rejected on `generic`!
            leaked_helper_c = (
                "#include <stdint.h>\n"
                "int non_static_helper(int x) { return x + 1; }\n"
                "int32_t portable_vec_add_k(const float* a, const float* b, int32_t n, float* out) {\n"
                "    return non_static_helper(0) - 1;\n"
                "}\n"
            )
            ok_leak, err_leak = try_compile_source_for_tier(leaked_helper_c, "portable_vec_add_k", prof, gen_tier)
            self.assertFalse(ok_leak)
            self.assertIn("Non-static global symbol", err_leak)

            target_attr_c = (
                "#include <stdint.h>\n"
                "__attribute__((target(\"avx512f\"))) static int h(void) { return 0; }\n"
                "int32_t portable_vec_add_k(const float* a, const float* b, int32_t n, float* out) { return h(); }\n"
            )
            ok_attr, err_attr = try_compile_source_for_tier(target_attr_c, "portable_vec_add_k", prof, gen_tier)
            self.assertFalse(ok_attr)
            self.assertIn("target", err_attr)

    def test_opus_redteam_edge_cases_f32_rounding_empty_replace_and_divzero(self) -> None:
        # 1. Pure-deletion empty REPLACE block + conflict markers wrapped inside ```c``` fences
        src = "int keep1 = 1;\nint remove_me = 99;\nint my_fn(int x) { return x; }\n"
        del_patch = (
            "DESIGN_SUMMARY: Remove dead variable\n"
            "```c\n"
            "<<<<<<< SEARCH\n"
            "int remove_me = 99;\n"
            "=======\n"
            ">>>>>>> REPLACE\n"
            "```\n"
        )
        patched, _, mode = extract_c_or_apply_patch(del_patch, src, symbol_name="my_fn")
        self.assertEqual(mode, "patch")
        self.assertNotIn("remove_me", patched or "")
        self.assertIn("int keep1 = 1;", patched or "")

        # Failed SEARCH/REPLACE wrapped inside ```c``` fences must NOT leak conflict markers as C source!
        bad_fenced_patch = (
            "DESIGN_SUMMARY: Broken patch\n"
            "```c\n"
            "<<<<<<< SEARCH\n"
            "int nonexistent_line_my_fn = 42;\n"
            "=======\n"
            "int x = 0;\n"
            ">>>>>>> REPLACE\n"
            "```\n"
        )
        bad_code, _, bad_mode = extract_c_or_apply_patch(bad_fenced_patch, src, symbol_name="my_fn")
        self.assertIsNone(bad_code)
        self.assertTrue(bad_mode.startswith("failed:"))

        # 2. `extract_json_payload` preserves outermost `{...}` even when an inner `[...]` is present
        parsed_outer = extract_json_payload('Note before JSON: {"cases": [1, 2, 3]}')
        self.assertEqual(parsed_outer, {"cases": [1, 2, 3]})

        # 3. `f32` `inout` scalar `0.1` rounding + `u32` `min_val=0` + `n % block == 0` div-by-zero guard probe + `f32` `elem_max=0.1`
        kspec = GenericKernelSpec.from_dict(
            {
                "id": "t_edge",
                "title": "Edge cases",
                "symbol_name": "edge_k",
                "params": [
                    {"name": "n", "kind": "scalar", "dtype": "u32", "direction": "in", "min_val": 0, "max_val": 64, "role": "length"},
                    {"name": "block", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 16},
                    {"name": "acc", "kind": "scalar", "dtype": "f32", "direction": "inout"},
                    {"name": "x", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n", "elem_min": -0.1, "elem_max": 0.1},
                    {"name": "ib", "kind": "buffer", "dtype": "i8", "direction": "in", "len_expr": "n", "monotonic": "inc"},
                ],
                "domain_constraints": ["block > 0 and (n % block == 0)"],
                "primary_workload": {"n": 16, "block": 4, "acc": 0.1},
                "scale_workload": {"n": 32, "block": 8, "acc": 0.1},
            }
        )
        guards = dict(build_auto_guard_cases(kspec))
        # u32 min_val=0 cannot go below 0 without wrapping around
        self.assertNotIn("n<min(0)", guards)
        # Division/modulo by 0 in `n % block == 0` when probing `block=0` must be caught cleanly as a valid guard case!
        self.assertIn("domain_constraint(block > 0 and (n % block == 0))", guards)

        mat = materialize_workload(kspec, {"n": 16, "block": 4, "acc": 0.1, "_patterns": {"x": "domain_max"}})
        dom_check = validate_inputs_against_domain(kspec, mat, decode_fn=decode_typed_array, dtype_info={"u32": {"is_float": False}, "i32": {"is_float": False}, "f32": {"is_float": True}, "i8": {"is_float": False}})
        self.assertTrue(dom_check.ok, dom_check.reason)

        # `f32` `inout` scalar initialized to `0.1` must NOT false-positive on `_check_deopt_no_mutation` when `rc == -1`
        pool = CanaryBufferPool(kspec, mat)
        harvest = pool.harvest_outputs(rc=-1, check_canaries=True, check_deopt_immutability=True)
        self.assertNotIn("__deopt_mutated__", harvest)

    def test_search_replace_patch_hot_asm_and_fail_closed_redteam_dedup(self) -> None:
        # 1. `SEARCH/REPLACE` with CRLF normalization + unique match vs ambiguous match rejection
        orig = "int a = 1;\r\nint b = 2;   \r\nint my_sym(int x) {\r\n    return x - 1;\r\n}\r\n"
        patch_resp = (
            "DESIGN_SUMMARY: Fix off-by-one sign\n"
            "<<<<<<< SEARCH\n"
            "int my_sym(int x) {\n"
            "    return x - 1;\n"
            "}\n"
            "=======\n"
            "int my_sym(int x) {\n"
            "    return x + 1;\n"
            "}\n"
            ">>>>>>> REPLACE\n"
        )
        patched, sum_txt, mode = extract_c_or_apply_patch(patch_resp, orig, symbol_name="my_sym")
        self.assertEqual(mode, "patch")
        self.assertEqual(sum_txt, "Fix off-by-one sign")
        self.assertIn("return x + 1;", patched or "")

        # Ambiguous duplicate target must fail closed (`patched is None`) instead of patching the wrong occurrence
        dup_orig = "int k = 0;\nint k = 0;\n"
        amb_patched, amb_err = apply_search_replace_blocks(
            dup_orig, "<<<<<<< SEARCH\nint k = 0;\n=======\nint k = 1;\n>>>>>>> REPLACE"
        )
        self.assertIsNone(amb_patched)
        self.assertIn("ambiguous", amb_err)

        # 2. `_extract_hot_asm_snippet` skips 80 lines of scalar prologue to extract the inner backward-edge SIMD loop
        prologue = [f"{0x1000 + i * 4:x}:\tmov\trax, rbx" for i in range(80)]
        hot_loop = [
            "1200:\tvmovups\tzmm0, zmmword ptr [rcx + rax*4]",
            "1208:\tvfmadd231ps\tzmm1, zmm0, zmm2",
            "1210:\tadd\trax, 16",
            "1214:\tcmp\trax, rdx",
            "1218:\tjb\t0x1200",
        ]
        epilogue = ["1220:\tvzeroupper", "1224:\tret"]
        snippet = _extract_hot_asm_snippet(prologue + hot_loop + epilogue, max_lines=20)
        self.assertIn("Hot inner loop", snippet)
        self.assertIn("vfmadd231ps", snippet)
        self.assertLessEqual(len(snippet.splitlines()), 20)

        # 3. Fail-closed Red-Team (`UNAUDITED` on RPC error) + `code_sha256` Red-Team deduplication
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text("def id_ora(n):\n    return {'out': n * 2}\n", encoding="utf-8")
            sp_p = tdir / "sp.json"
            sp_p.write_text(
                json.dumps(
                    {
                        "id": "t_rt",
                        "title": "Test RT FailClosed",
                        "symbol_name": "id_k",
                        "quadrant": "TEST",
                        "domain_tags": [],
                        "oracle_file": "ora.py",
                        "oracle_func": "id_ora",
                        "semantics_doc": "",
                        "params": [
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 100},
                            {"name": "out", "kind": "scalar", "dtype": "i32", "direction": "out"},
                        ],
                        "primary_workload": {"n": 10},
                        "scale_workload": {"n": 20},
                    }
                ),
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp_p)
            bb = Blackboard(run_dir=tdir / "run", spec=adapter)
            for ce in adapter.build_seed_counterexamples():
                bb.add_counterexample(ce)
            bench_p = tdir / "run" / "bench.json"
            adapter.prepare_benchmark_payloads(bench_p)

            fake_llm = _FakeLLMClient(
                [
                    # First Red-Team call fails twice -> MUST mark `red_team_audited = False` (fail-closed!)
                    LLMResponse(text="", model_label="Opus", latency_s=0.1, ok=False, error="RPC timeout"),
                    LLMResponse(text="not valid json", model_label="Opus", latency_s=0.1, ok=True),
                    # Later valid Red-Team call succeeds
                    LLMResponse(text='```json\n[{"description": "zero", "n": 0}]\n```', model_label="Opus", latency_s=0.1, ok=True),
                ]
            )
            sched = SwarmScheduler(adapter, bb, fake_llm, bench_p)  # type: ignore[arg-type]
            c_code = (
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t id_k(int32_t n, int32_t* out) {\n"
                "    if (n < 0 || n > 100 || !out) return -1;\n"
                "    *out = n * 2;\n"
                "    return 0;\n"
                "}\n"
            )
            cand1 = sched._register_and_eval(
                cid="c_01",
                parent_id=None,
                island="island_algo",
                role="algo",
                model_tier="Neon",
                generation=1,
                design_summary="mul2",
                c_code=c_code,
            )
            self.assertTrue(cand1.is_valid)

            # Fail-closed check: failed Red-Team MUST NOT mark candidate `red_team_audited = True`!
            sched.run_red_team_attack(cand1)
            self.assertFalse(cand1.red_team_audited)
            self.assertIn("UNAUDITED", cand1.red_team_notes)

            # Valid Red-Team pass marks `red_team_audited = True`
            sched.run_red_team_attack(cand1)
            self.assertTrue(cand1.red_team_audited)

            # Identical C code in Gen-2 deduplicates Red-Team automatically without making a 4th LLM call!
            calls_before = len(fake_llm.calls)
            cand2 = sched._register_and_eval(
                cid="c_02",
                parent_id="c_01",
                island="refine",
                role="microarch_optimizer",
                model_tier="Neon",
                generation=2,
                design_summary="identical",
                c_code=c_code,
            )
            sched.run_red_team_attack(cand2)
            self.assertTrue(cand2.red_team_audited)
            self.assertEqual(len(fake_llm.calls), calls_before, "Identical code_sha256 must skip duplicate Red-Team call")
            tok_summary = fake_llm.ledger.summarize()
            self.assertGreater(tok_summary["estimated_tokens_saved"], 0)

    def test_macho_writable_globals_zero_false_positives_and_catches_mutable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            clean_c = tdir / "clean_macho.c"
            clean_c.write_text(
                "static const float K_LUT[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};\n"
                "int clean_macho_fn(int code, int n) {\n"
                "    switch (code) {\n"
                "        case 0: return (int)K_LUT[0] + n;\n"
                "        case 1: return (int)K_LUT[1] - n;\n"
                "        case 2: return (int)K_LUT[2] * 2;\n"
                "        case 3: return (int)K_LUT[3] * 3;\n"
                "        case 4: return (int)K_LUT[4] + 7;\n"
                "        case 5: return (int)K_LUT[5] - 3;\n"
                "        default: return (int)K_LUT[n & 7];\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            clean_o = tdir / "clean_macho.o"
            cp = subprocess.run(
                ["clang", "--target=arm64-apple-macos11", "-c", "-O2", str(clean_c), "-o", str(clean_o)],
                capture_output=True,
                text=True,
            )
            if cp.returncode != 0:
                self.skipTest(f"Host clang lacks arm64-apple-macos11 backend: {cp.stderr}")
            self.assertEqual(find_writable_globals(clean_o, readobj_executable=None), [])

            clean_a = tdir / "libclean_macho.a"
            subprocess.run(["llvm-ar", "rcsD", str(clean_a), str(clean_o)], check=True)
            self.assertEqual(find_writable_globals(clean_a, readobj_executable=None), [])

            dirty_c = tdir / "dirty_macho.c"
            dirty_c.write_text(
                "static int s_mut_counter = 0;\n"
                "int g_common_buf[4];\n"
                "int dirty_macho_fn(int x) {\n"
                "    s_mut_counter += x;\n"
                "    g_common_buf[0] = s_mut_counter;\n"
                "    return s_mut_counter;\n"
                "}\n",
                encoding="utf-8",
            )
            dirty_o = tdir / "dirty_macho.o"
            subprocess.run(
                ["clang", "--target=arm64-apple-macos11", "-c", "-O2", str(dirty_c), "-o", str(dirty_o)],
                check=True,
            )
            leaked = find_writable_globals(dirty_o, readobj_executable=None)
            self.assertTrue(any("s_mut_counter" in s for s in leaked), f"Missed static mutable global in {leaked}")
            self.assertTrue(any("g_common_buf" in s for s in leaked), f"Missed common mutable global in {leaked}")

    @unittest.skipUnless(detect_host_arch_family() == "x86_64", "x86-64 tier portability & PE .drectve test")
    def test_unguarded_x86_intrin_blocked_on_generic_and_zero_drectve_leak(self) -> None:
        unguarded = "#include <stdint.h>\n#include <immintrin.h>\nint32_t f_k(int32_t n) { return n; }\n"
        guarded = (
            "#include <stdint.h>\n"
            "#if defined(__AVX512F__) || defined(__AVX2__)\n"
            "#include <immintrin.h>\n"
            "#endif\n"
            "__declspec(dllexport) int32_t f_k(int32_t n) { return n * 2; }\n"
        )
        self.assertTrue(has_unguarded_x86_intrin_include(unguarded))
        self.assertFalse(has_unguarded_x86_intrin_include(guarded))

        prof = CompileProfile(math_mode="strict")
        gen_tier = get_tier_spec("generic", "x86_64")
        ok_bad, err_bad = try_compile_source_for_tier(unguarded, "f_k", prof, gen_tier)
        self.assertFalse(ok_bad)
        self.assertIn("*intrin.h", err_bad)

        ok_good, err_good = try_compile_source_for_tier(guarded, "f_k", prof, gen_tier)
        self.assertTrue(ok_good, err_good)

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            kspec = GenericKernelSpec(
                id="t_drectve",
                title="No PE drectve leak",
                symbol_name="f_k",
                quadrant="TEST",
                domain_tags=[],
                params=[ParamSpec(name="n", kind="scalar", dtype="i32", direction="in", min_val=0, max_val=64)],
                oracle_file="dummy.py",
                oracle_func="dummy",
                semantics_doc="",
                primary_workload={"n": 4},
                scale_workload={"n": 8},
                primary_label="4",
                scale_label="8",
                scale_ratio_name="2x",
                throughput_unit="M/s",
                throughput_work_expr="n / 1e6",
                compile_profile=prof,
            )
            c_p = tdir / "cand.c"
            c_p.write_text(guarded, encoding="utf-8")
            bdir = tdir / "out"
            exported = export_static_library(c_p, bdir, kspec, verify_tiers=False)
            ro = subprocess.run(
                ["llvm-readobj", "--sections", str(exported["static_lib"])],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(ro.stdout.count("Name: .drectve"), 0, "Internal tier objects must not emit PE .drectve exports")
            locked_gen = (bdir / "sources" / "f_k_generic.c").read_text(encoding="utf-8")
            self.assertNotIn("__declspec(dllexport) int32_t f_k", locked_gen)
            self.assertIn("IVALDI_EXPORT int32_t f_k", locked_gen)

    @unittest.skipUnless(detect_host_arch_family() == "x86_64", "x86-64 cross-tier fallback & lockfile filtering test")
    def test_cross_arch_lockfile_tier_filtering_and_export_runner_up_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            prof = CompileProfile(math_mode="strict")
            kspec = GenericKernelSpec(
                id="t_fb",
                title="Runner-up verification fallback",
                symbol_name="fb_add_k",
                quadrant="TEST",
                domain_tags=[],
                params=[
                    ParamSpec(name="x", kind="buffer", dtype="f32", direction="in", len_expr="n"),
                    ParamSpec(name="n", kind="scalar", dtype="i32", direction="in", min_val=0, max_val=64, role="length"),
                    ParamSpec(name="y", kind="buffer", dtype="f32", direction="out", len_expr="n"),
                ],
                oracle_file="dummy.py",
                oracle_func="dummy",
                semantics_doc="",
                primary_workload={"n": 16},
                scale_workload={"n": 32},
                primary_label="16",
                scale_label="32",
                scale_ratio_name="2x",
                throughput_unit="M/s",
                throughput_work_expr="n / 1e6",
                compile_profile=prof,
            )
            # Champion uses unguarded <immintrin.h> + AVX2 -> passes v3/v4, rejected on generic
            champ_c = tdir / "champ_avx2.c"
            champ_c.write_text(
                "#include <stdint.h>\n#include <immintrin.h>\n"
                "int32_t fb_add_k(const float* x, int32_t n, float* y) {\n"
                "    if (n < 0 || n > 64) return -1;\n"
                "    if (n > 0 && (!x || !y)) return -1;\n"
                "    int32_t i = 0;\n"
                "    for (; i + 8 <= n; i += 8) {\n"
                "        __m256 v = _mm256_loadu_ps(x + i);\n"
                "        _mm256_storeu_ps(y + i, _mm256_add_ps(v, _mm256_set1_ps(1.0f)));\n"
                "    }\n"
                "    for (; i < n; ++i) y[i] = x[i] + 1.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            # Stale runner-up #1 compiles on generic, but has a wrong constant (+2.0f instead of +1.0f)!
            stale_c = tdir / "stale_01.c"
            stale_c.write_text(
                "#include <stdint.h>\n"
                "int32_t fb_add_k(const float* x, int32_t n, float* y) {\n"
                "    if (n < 0 || n > 64) return -1;\n"
                "    if (n > 0 && (!x || !y)) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) y[i] = x[i] + 2.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            # Clean portable seed #2 compiles on generic AND passes Zone-1 counterexamples!
            ss01_c = tdir / "ss_01.c"
            ss01_c.write_text(
                "#include <stdint.h>\n"
                "int32_t fb_add_k(const float* x, int32_t n, float* y) {\n"
                "    if (n < 0 || n > 64) return -1;\n"
                "    if (n > 0 && (!x || !y)) return -1;\n"
                "    for (int32_t i = 0; i < n; ++i) y[i] = x[i] + 1.0f;\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            ces = [
                {
                    "id": "ce_9",
                    "source": "red_team",
                    "description": "9 items",
                    "inputs": {"n": 9, "x": {"len": 9, "b64": encode_typed_array([float(i) for i in range(9)], "f32")}},
                    "expected": {"y": {"len": 9, "b64": encode_typed_array([float(i) + 1.0 for i in range(9)], "f32")}},
                }
            ]
            bdir = tdir / "bundle"
            res = export_static_library(
                champ_c,
                bdir,
                kspec,
                fallback_sources=[("stale_01", stale_c), ("ss_01", ss01_c)],
                counterexamples=ces,
            )
            lock_doc = json.loads(res["lockfile"].read_text(encoding="utf-8"))
            tier_origins = {t["tier"]: t["origin_candidate_id"] for t in lock_doc["tiers"]}
            self.assertEqual(tier_origins["generic"], "ss_01", "Must skip broken stale_01 and fall back to verified ss_01")
            self.assertEqual(tier_origins["x86-64-v3"], "champ_avx2")
            self.assertEqual(tier_origins["x86-64-v4"], "champ_avx2")

            # Simulate building an x86_64 3-tier lockfile on a host that only supports `generic` (like aarch64):
            gen_only = [get_tier_spec("generic", "x86_64")]
            with mock.patch("compiler_swarm.portability.default_tiers_for_arch", return_value=gen_only):
                rebuilt_gen = build_from_lockfile(res["lockfile"], out_dir=tdir / "gen_only_out", verify=True)
            self.assertEqual([t["tier"] for t in json.loads(rebuilt_gen["lockfile"].read_text(encoding="utf-8"))["tiers"]], ["generic"])

            # Even when only `generic` is built, tampering with locked `x86-64-v4` source MUST still fail SHA-256 integrity!
            v4_src = bdir / "sources" / "fb_add_k_x86_64_v4.c"
            v4_src.write_text(v4_src.read_text(encoding="utf-8") + "/* tampered */\n", encoding="utf-8")
            with mock.patch("compiler_swarm.portability.default_tiers_for_arch", return_value=gen_only):
                with self.assertRaises(RuntimeError):
                    build_from_lockfile(res["lockfile"], out_dir=tdir / "gen_tampered_out", verify=False)

    def test_f32_overflow_c_int_bounds_bool_rejection_monotonic_guards_and_patch_blank_lines(self) -> None:
        # 1. `min_step` without `monotonic` must raise ValueError
        with self.assertRaises(ValueError):
            ParamSpec(name="x", kind="buffer", dtype="f32", min_step=0.1)

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text(
                "def strict_ora(x, tag, scale, n):\n    return {'out': 0}\n",
                encoding="utf-8",
            )
            sp_p = tdir / "sp_strict.json"
            sp_p.write_text(
                json.dumps(
                    {
                        "id": "t_strict_dom",
                        "title": "Strict Domain Bounds",
                        "symbol_name": "strict_dom_k",
                        "quadrant": "TEST",
                        "domain_tags": [],
                        "oracle_file": "ora.py",
                        "oracle_func": "strict_ora",
                        "semantics_doc": "",
                        "params": [
                            {
                                "name": "x",
                                "kind": "buffer",
                                "dtype": "f32",
                                "direction": "in",
                                "len_expr": "n",
                                "monotonic": "nondec",
                                "require_finite": True,
                                "domain_check": "deopt",
                            },
                            {"name": "tag", "kind": "scalar", "dtype": "i32", "direction": "in"},
                            {"name": "scale", "kind": "scalar", "dtype": "f32", "direction": "in", "require_finite": True, "domain_check": "deopt"},
                            {"name": "pre_f32", "kind": "scalar", "dtype": "f32", "direction": "in", "require_finite": True, "domain_check": "precondition"},
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 2, "max_val": 16, "role": "length"},
                            {"name": "out", "kind": "scalar", "dtype": "i32", "direction": "out"},
                        ],
                        "primary_workload": {"n": 4, "tag": 7, "scale": 1.5, "pre_f32": 1.0},
                        "scale_workload": {"n": 8, "tag": 7, "scale": 1.5, "pre_f32": 1.0},
                    }
                ),
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp_p)

            # `nondec` monotonic buffer with `domain_check="deopt"` MUST generate a monotonic violation guard case!
            guards = dict(build_auto_guard_cases(adapter.kspec))
            self.assertTrue(any("violates monotonic=nondec" in k for k in guards), f"Expected nondec guard in {list(guards)}")

            # 1) Precondition `f32` with `require_finite=True` MUST reject `1e100` (overflows binary32 to +inf)
            self.assertIsNone(adapter.parse_red_team_case({"n": 2, "tag": 1, "scale": 1.0, "pre_f32": 1e100, "x": [0.0, 1.0]}))
            # 2) Deopt `f32` with `require_finite=True` quantizes `1e100 -> +inf` AND triggers `{"__deopt__": True}` in oracle!
            deopt_inf_case = adapter.parse_red_team_case({"n": 2, "tag": 1, "scale": 1e100, "pre_f32": 1.0, "x": [0.0, 1.0]})
            self.assertIsNotNone(deopt_inf_case)
            assert deopt_inf_case is not None
            self.assertTrue(math.isinf(deopt_inf_case["scale"]))
            self.assertEqual(adapter.run_python_oracle(deopt_inf_case), {"__deopt__": True})
            # Direct `validate_inputs_against_domain` on unquantized `1e100` also catches binary32 overflow!
            raw_1e100 = dict(deopt_inf_case, scale=1e100)
            self.assertEqual(adapter.run_python_oracle(raw_1e100), {"__deopt__": True})
            # 3) Out-of-C-range `i32` (`10**15`) and JSON `bool` (`True`) MUST be rejected
            self.assertIsNone(adapter.parse_red_team_case({"n": 2, "tag": 10**15, "scale": 1.0, "pre_f32": 1.0, "x": [0.0, 1.0]}))
            self.assertIsNone(adapter.parse_red_team_case({"n": 2, "tag": True, "scale": 1.0, "pre_f32": 1.0, "x": [0.0, 1.0]}))
            self.assertIsNotNone(adapter.parse_red_team_case({"n": 2, "tag": -42, "scale": 1.0, "pre_f32": 1.0, "x": [1.0, 1.0]}))

        # 2. `apply_search_replace_blocks` preserves intentional leading blank lines in SEARCH & tolerates trailing spaces on markers
        base_txt = "int hdr = 1;\n\nint target = 10;\nint tail = 2;\n"
        patch_with_leading_blank = (
            "<<<<<<< SEARCH   \n"
            "\n"
            "int target = 10;\n"
            "=======   \n"
            "int target = 20;\n"
            ">>>>>>> REPLACE   "
        )
        patched_txt, err = apply_search_replace_blocks(base_txt, patch_with_leading_blank)
        self.assertEqual(err, "")
        self.assertEqual(patched_txt, "int hdr = 1;\nint target = 20;\nint tail = 2;\n")

    @unittest.skipUnless(detect_host_arch_family() == "x86_64", "x86-64 raw EVEX/VEX prefix & post-v4 audit test")
    def test_audit_object_isa_tier_raw_evex_vex_bytes_and_expanded_mnemonics(self) -> None:
        gen_tier = get_tier_spec("generic", "x86_64")
        v3_tier = get_tier_spec("x86-64-v3", "x86_64")
        v4_tier = get_tier_spec("x86-64-v4", "x86_64")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 1. AVX-512VL low-register XMM instruction (`vpternlogd xmm0..2`, 0 zmm, 0 {k} mask) + segment-prefixed EVEX
            evex_vl_c = tdir / "evex_vl.c"
            evex_vl_c.write_text(
                "#include <immintrin.h>\n"
                "void f_vl(__m128i* p) {\n"
                "    __m128i v = _mm_loadu_si128(p);\n"
                "    v = _mm_ternarylogic_epi32(v, v, v, 0x96);\n"
                "    _mm_storeu_si128(p, v);\n"
                "}\n",
                encoding="utf-8",
            )
            evex_vl_o = tdir / "evex_vl.o"
            subprocess.run(["clang", "-c", "-O2", "-march=x86-64-v4", str(evex_vl_c), "-o", str(evex_vl_o)], check=True)
            with self.assertRaisesRegex(RuntimeError, r"0x62|EVEX|AVX-512"):
                audit_object_isa_tier(evex_vl_o, v3_tier)
            with self.assertRaisesRegex(RuntimeError, r"0x(?:62|c4|c5)|VEX|EVEX"):
                audit_object_isa_tier(evex_vl_o, gen_tier)
            tot_vl, _, _, zmm_vl, _ = audit_object_isa_tier(evex_vl_o, v4_tier)
            self.assertGreater(tot_vl, 0)
            self.assertEqual(zmm_vl, 0)

            # Segment-override prefix (0x65 gs:) before EVEX (0x62) must ALSO be caught on v3 and generic!
            seg_evex_c = tdir / "seg_evex.c"
            seg_evex_c.write_text(
                'void f_gs_evex(void) { __asm__("vpternlogd $0x96, %gs:(%rax), %xmm0, %xmm0"); }\n',
                encoding="utf-8",
            )
            seg_evex_o = tdir / "seg_evex.o"
            subprocess.run(["clang", "-c", "-march=x86-64-v4", str(seg_evex_c), "-o", str(seg_evex_o)], check=True)
            with self.assertRaisesRegex(RuntimeError, r"0x62"):
                audit_object_isa_tier(seg_evex_o, v3_tier)

            # 2. Expanded `_GENERIC_FORBIDDEN_SCALAR_SIMD_RE`: SSE4.1 `pmaxsd` and `lock cmpxchg16b` rejected on `generic`
            sse41_c = tdir / "sse41_cx16.c"
            sse41_c.write_text(
                'void f_s41(void) { __asm__("pmaxsd %xmm1, %xmm0"); }\n',
                encoding="utf-8",
            )
            sse41_o = tdir / "sse41.o"
            subprocess.run(["clang", "-c", "-msse4.1", str(sse41_c), "-o", str(sse41_o)], check=True)
            with self.assertRaisesRegex(RuntimeError, r"pmaxsd"):
                audit_object_isa_tier(sse41_o, gen_tier)

            cx16_c = tdir / "cx16.c"
            cx16_c.write_text(
                'void f_cx16(void* p) { __asm__("lock cmpxchg16b (%0)" :: "r"(p) : "rax", "rbx", "rcx", "rdx", "memory"); }\n',
                encoding="utf-8",
            )
            cx16_o = tdir / "cx16.o"
            subprocess.run(["clang", "-c", "-mcx16", str(cx16_c), "-o", str(cx16_o)], check=True)
            with self.assertRaisesRegex(RuntimeError, r"cmpxchg16b"):
                audit_object_isa_tier(cx16_o, gen_tier)
            audit_object_isa_tier(cx16_o, v3_tier)

            # 3. Post-v4 instructions (`vdpbf16ps`, `vpshldd`, `vpcompressb`, `vpmadd52luq`) rejected on v4, while F16C `vcvtps2ph` passes
            post_v4_c = tdir / "post_v4.c"
            post_v4_c.write_text(
                'void f_pv4(void) { __asm__("vdpbf16ps %zmm2, %zmm1, %zmm0"); }\n',
                encoding="utf-8",
            )
            post_v4_o = tdir / "post_v4.o"
            subprocess.run(["clang", "-c", "-march=x86-64-v4", "-mavx512bf16", str(post_v4_c), "-o", str(post_v4_o)], check=True)
            with self.assertRaisesRegex(RuntimeError, r"post-v4"):
                audit_object_isa_tier(post_v4_o, v4_tier)

            f16c_c = tdir / "f16c.c"
            f16c_c.write_text(
                "#include <immintrin.h>\n"
                "__m128i f_f16c(__m256 x) { return _mm256_cvtps_ph(x, 0); }\n",
                encoding="utf-8",
            )
            f16c_o = tdir / "f16c.o"
            subprocess.run(["clang", "-c", "-O2", "-march=x86-64-v3", str(f16c_c), "-o", str(f16c_o)], check=True)
            audit_object_isa_tier(f16c_o, v3_tier)
            audit_object_isa_tier(f16c_o, v4_tier)

    def test_profile_flags_non_x86_gating_splitting_and_ieee_strict_fp_contract(self) -> None:
        # 1. Non-x86 tier with level >= 3 must strip ALL x86 ISA flags
        arm_high_tier = ISATierSpec(
            name="arm64-v9",
            level=4,
            c_ident="arm64_v9",
            arch_family="aarch64",
            clang_flags=("-march=armv8-a",),
            allow_fma_flag=True,
        )
        prof_x86_injected = CompileProfile(
            math_mode="fma_fast",
            extra_flags=[
                "-fno-unroll-loops -mavx2 -mavx512f -mfma",
                "-Xclang -target-feature -Xclang +avx512f",
                "-mllvm -mattr=+avx512bw",
                "-target-cpu skylake-avx512",
            ],
        )
        arm_flags = profile_flags_for_isa_tier(prof_x86_injected, arm_high_tier)
        self.assertIn("-fno-unroll-loops", arm_flags)
        for forbidden in ("-mavx2", "-mavx512f", "-mfma", "-Xclang", "-target-feature", "+avx512f", "-mllvm", "-mattr=+avx512bw", "-target-cpu", "skylake-avx512"):
            self.assertNotIn(forbidden, arm_flags)

        # 2. On x86-64 `generic` and `v3`, multi-token `-Xclang -target-feature -Xclang +avx512f` & `-mavx512f` inside combined string are stripped
        gen_x86 = get_tier_spec("generic", "x86_64")
        v3_x86 = get_tier_spec("x86-64-v3", "x86_64")
        v3_flags = profile_flags_for_isa_tier(prof_x86_injected, v3_x86)
        self.assertIn("-mavx2", v3_flags)
        self.assertNotIn("-mavx512f", v3_flags)
        self.assertNotIn("+avx512f", v3_flags)
        self.assertNotIn("-Xclang", v3_flags)

        # 3. `ieee_strict` strips `-ffp-contract=fast` and `-ffast-math` so `-ffp-contract=off` is always enforced
        prof_strict = CompileProfile(
            math_mode="ieee_strict",
            extra_flags=["-ffp-contract=fast -ffast-math -Ofast"],
        )
        strict_flags = profile_flags_for_isa_tier(prof_strict, gen_x86)
        self.assertNotIn("-ffp-contract=fast", strict_flags)
        self.assertNotIn("-ffast-math", strict_flags)
        self.assertNotIn("-Ofast", strict_flags)
        self.assertIn("-fno-fast-math", strict_flags)
        self.assertIn("-ffp-contract=off", strict_flags)

    def test_coverage_section_bypass_blocked_and_is_macho_binary_ar_member_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 1. `__llvm_prf_cnts` / `__profc_*` mutable global spoofing must be REJECTED by default!
            spoof_c = tdir / "spoof_cov.c"
            spoof_c.write_text(
                '__attribute__((section("__llvm_prf_cnts"))) int __profc_spoof = 1;\n'
                "int spoof_fn(int x) { __profc_spoof += x; return __profc_spoof; }\n",
                encoding="utf-8",
            )
            spoof_o = tdir / "spoof_cov.o"
            subprocess.run(["clang", "-c", "-O2", str(spoof_c), "-o", str(spoof_o)], check=True)
            bad_default = find_writable_globals(spoof_o)
            self.assertTrue(any("__profc_spoof" in s for s in bad_default), f"Expected __profc_spoof in {bad_default}")
            self.assertTrue(
                any("<writable_section:" in s for s in bad_default),
                f"Expected unconditional llvm-readobj section merge in {bad_default}",
            )
            self.assertEqual(find_writable_globals(spoof_o, allow_coverage_sections=True), [])

            # 2. ELF static archive containing `0xcafebabe` / `0xfeedfacf` inside `.rodata` (within first 4096 bytes) MUST NOT be misclassified as Mach-O!
            elf_c = tdir / "elf_cafebabe.c"
            elf_c.write_text(
                "#include <stdint.h>\n"
                "__attribute__((used)) static const uint8_t k_fake_macho[12] = {\n"
                "    0xca, 0xfe, 0xba, 0xbe, 0xfe, 0xed, 0xfa, 0xcf, 0xcf, 0xfa, 0xed, 0xfe\n"
                "};\n"
                "int elf_fn(int i) { return k_fake_macho[i & 7]; }\n",
                encoding="utf-8",
            )
            elf_o = tdir / "elf_cafebabe.o"
            ep = subprocess.run(
                ["clang", "--target=x86_64-unknown-linux-gnu", "-c", "-O2", str(elf_c), "-o", str(elf_o)],
                capture_output=True,
                text=True,
            )
            if ep.returncode == 0:
                elf_a = tdir / "libelf_cafebabe.a"
                subprocess.run(["llvm-ar", "rcsD", str(elf_a), str(elf_o)], check=True)
                raw_ar = elf_a.read_bytes()
                self.assertIn(b"\xca\xfe\xba\xbe", raw_ar[:4096])
                self.assertFalse(_is_macho_binary(elf_o))
                self.assertFalse(_is_macho_binary(elf_a), "ELF archive containing cafebabe payload bytes must NOT match Mach-O")
                self.assertEqual(find_writable_globals(elf_a, readobj_executable=None), [])

    def test_target_clones_kleene_intrin_guards_and_msvc_dispatch_codegen(self) -> None:
        # 1. `_FORBIDDEN_TARGET_ATTR_RE` catches multi-attribute `target(...)` and `target_clones(...)`, ignores function named `target`
        self.assertIsNotNone(_FORBIDDEN_TARGET_ATTR_RE.search('__attribute__((always_inline, aligned(32), target("avx512f"))) int f();'))
        self.assertIsNotNone(_FORBIDDEN_TARGET_ATTR_RE.search('__attribute__((hot,\n target_clones("avx512f", "default"))) int f();'))
        self.assertIsNone(_FORBIDDEN_TARGET_ATTR_RE.search("__attribute__((noinline)) static int target(int x) { return x; }"))

        # 2. `has_unguarded_x86_intrin_include`: multi-line block comments, expanded headers, mixed OR-guards, negated x86 macros
        self.assertFalse(has_unguarded_x86_intrin_include("/*\n#include <immintrin.h>\n*/\nint f(void) { return 0; }\n"))
        self.assertTrue(has_unguarded_x86_intrin_include("/*\n#ifdef __x86_64__\n*/\n#include <immintrin.h>\n/*\n#endif\n*/\n"))
        self.assertTrue(
            has_unguarded_x86_intrin_include(
                "#if defined(__x86_64__) || defined(__aarch64__)\n#include <immintrin.h>\n#endif\n"
            )
        )
        for unguarded_hdr in (
            "#if !defined(__i386__)\n#include <x86gprintrin.h>\n#endif\n",
            "#if !defined(_M_IX86)\n#include <intrin.h>\n#endif\n",
            "#if !defined(__amd64__)\n#include <cpuid.h>\n#endif\n",
            "#include <mmintrin.h>\n",
            "#include <ia32intrin.h>\n",
            "#include <popcntintrin.h>\n",
            "#include <amxtileintrin.h>\n",
        ):
            self.assertTrue(has_unguarded_x86_intrin_include(unguarded_hdr), f"Must flag unguarded: {unguarded_hdr}")

        self.assertFalse(
            has_unguarded_x86_intrin_include(
                "#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)\n#include <cpuid.h>\n#endif\n"
            )
        )

        # 3. `render_portable_dispatch_c` emits pure-MSVC `<intrin.h>` / `__cpuidex` / `_xgetbv` branch cleanly inside x86-64 guard
        kspec = GenericKernelSpec.from_dict(
            {
                "id": "t_disp",
                "title": "Disp",
                "symbol_name": "disp_k",
                "params": [{"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in"}],
                "primary_workload": {"n": 1},
                "scale_workload": {"n": 2},
            }
        )
        disp_c = render_portable_dispatch_c(
            kspec,
            [get_tier_spec("generic", "x86_64"), get_tier_spec("x86-64-v3", "x86_64"), get_tier_spec("x86-64-v4", "x86_64")],
        )
        self.assertIn("#if defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)", disp_c)
        self.assertIn("#include <intrin.h>", disp_c)
        self.assertIn("__cpuidex(", disp_c)
        self.assertIn("_xgetbv(", disp_c)
        self.assertFalse(has_unguarded_x86_intrin_include(disp_c))

    @unittest.skipUnless(detect_host_arch_family() == "x86_64", "x86-64 lockfile hardening test")
    def test_lockfile_sha_pin_dup_tiers_verify_fail_closed_cross_arch_provenance_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            kspec = GenericKernelSpec.from_dict(
                {
                    "id": "t_lock_hard",
                    "title": "Lock Hardening",
                    "symbol_name": "lock_hard_k",
                    "params": [
                        {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 64},
                        {"name": "out", "kind": "scalar", "dtype": "i32", "direction": "out"},
                    ],
                    "primary_workload": {"n": 4},
                    "scale_workload": {"n": 8},
                }
            )
            c_src = (
                "#include <stdint.h>\n"
                "int32_t lock_hard_k(int32_t n, int32_t* out) {\n"
                "    if (n < 0 || n > 64 || !out) return -1;\n"
                "    *out = n + 7;\n"
                "    return 0;\n"
                "}\n"
            )
            bdir = tdir / "b1"
            built = build_portable_bundle(
                spec=kspec,
                tier_sources={"generic": ("c0", c_src), "x86-64-v3": ("c0", c_src)},
                out_dir=bdir,
                counterexamples=[
                    {"id": "c1", "source": "seed", "description": "d", "inputs": {"n": 5}, "expected": {"out": 12}}
                ],
                build_test_dll=False,
            )
            lock_p = built["lockfile"]
            actual_lock_sha = _sha256_text_lf(lock_p)

            # 1. `expected_lock_sha256` pin (both API and CLI `--expected-lock-sha256`)
            with self.assertRaisesRegex(RuntimeError, "Lockfile SHA-256 mismatch"):
                build_from_lockfile(lock_p, out_dir=tdir / "bad_pin", verify=False, expected_lock_sha256="0" * 64)
            ok_pinned = build_from_lockfile(
                lock_p, out_dir=tdir / "good_pin", verify=True, expected_lock_sha256=actual_lock_sha.upper()
            )
            self.assertEqual(ok_pinned["archive_sha256"], built["archive_sha256"])

            cli_bad = subprocess.run(
                [sys.executable, str(_PROJECT_ROOT / "compile_kernel.py"), "--build-lock", str(lock_p), "--no-verify-lock", "--expected-lock-sha256", "f" * 64],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cli_bad.returncode, 0)

            # 2. Duplicate tier entries in `lock_doc["tiers"]` must be rejected
            dup_doc = json.loads(lock_p.read_text(encoding="utf-8"))
            dup_doc["tiers"].append(dict(dup_doc["tiers"][0]))
            dup_lock_p = bdir / "dup.lock.json"
            dup_lock_p.write_text(json.dumps(dup_doc), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "duplicate tier"):
                build_from_lockfile(dup_lock_p, out_dir=tdir / "dup_out", verify=False)

            # 3. `verify=True` MUST fail closed if `build_portable_bundle` returns `test_dll=None`
            fake_built = {
                "static_lib": built["static_lib"],
                "header": built["header"],
                "rust_ffi": built["rust_ffi"],
                "lockfile": lock_p,
                "archive_sha256": built["archive_sha256"],
                "tiers": ["generic", "x86-64-v3"],
                "test_dll": None,
            }
            with mock.patch("compiler_swarm.portability.build_portable_bundle", return_value=fake_built):
                with self.assertRaisesRegex(RuntimeError, "verify=True.*test_dll"):
                    build_from_lockfile(lock_p, out_dir=tdir / "no_dll_out", verify=True)

            # 4. Cross-arch rebuild emits `"provenance": "rebuilt-cross-arch"` and `"origin_lock_sha256"`
            gen_only = [get_tier_spec("generic", "x86_64")]
            cross_dir = tdir / "cross_out"
            with mock.patch("compiler_swarm.portability.default_tiers_for_arch", return_value=gen_only):
                rebuilt_cross = build_from_lockfile(lock_p, out_dir=cross_dir, verify=False)
            cross_doc = json.loads(rebuilt_cross["lockfile"].read_text(encoding="utf-8"))
            self.assertEqual(cross_doc.get("provenance"), "rebuilt-cross-arch")
            self.assertEqual(cross_doc.get("origin_lock_sha256"), actual_lock_sha)

            # 5. Mid-promotion failure atomically rolls back already-replaced files in `target_out`!
            roll_dir = tdir / "roll_out"
            roll_dir.mkdir(parents=True, exist_ok=True)
            existing_lib = roll_dir / "liblock_hard_k.a"
            existing_hdr = roll_dir / "lock_hard_k.h"
            existing_lib.write_bytes(b"SENTINEL_LIB_BEFORE")
            existing_hdr.write_bytes(b"SENTINEL_HDR_BEFORE")

            real_replace = subprocess.os.replace
            call_counter = {"n": 0}

            def _flaky_replace(src: str | Path, dst: str | Path) -> None:
                dst_s = str(dst)
                if "roll_out" in dst_s and not dst_s.endswith(tuple(f"bkp_{i}" for i in range(10))):
                    call_counter["n"] += 1
                    if call_counter["n"] == 3:
                        raise OSError("Simulated mid-promotion failure on 3rd artifact")
                real_replace(src, dst)

            with mock.patch("compiler_swarm.portability.os.replace", side_effect=_flaky_replace):
                with self.assertRaisesRegex(OSError, "Simulated mid-promotion failure"):
                    build_from_lockfile(lock_p, out_dir=roll_dir, verify=False)

            self.assertEqual(existing_lib.read_bytes(), b"SENTINEL_LIB_BEFORE")
            self.assertEqual(existing_hdr.read_bytes(), b"SENTINEL_HDR_BEFORE")
            self.assertFalse((roll_dir / "lock_hard_k_ffi.rs").exists())

    def test_domain_ast_dos_limits_len_expr_fail_deopt_priority_f32_overflow_and_i64_step(self) -> None:
        # 1. `safe_eval_expr` & `DomainConstraintSpec` length, node count, depth, 2^128 int growth, and TypeError limits
        too_long = "n + " * 140 + "1"
        self.assertGreater(len(too_long), 512)
        with self.assertRaises(ValueError):
            safe_eval_expr(too_long, {"n": 1})
        with self.assertRaises(ValueError):
            DomainConstraintSpec(expr=too_long)

        too_many_nodes = " + ".join(["1"] * 40)
        with self.assertRaises(ValueError):
            safe_eval_expr(too_many_nodes, {})
        with self.assertRaises(ValueError):
            DomainConstraintSpec(expr=too_many_nodes)

        too_deep = "(" * 20 + "n" + ")" * 20
        with self.assertRaises(ValueError):
            safe_eval_expr(too_deep, {"n": 1})
        with self.assertRaises(ValueError):
            DomainConstraintSpec(expr=too_deep)

        too_deep_ast = "abs(" * 17 + "n" + ")" * 17
        with self.assertRaises(ValueError):
            safe_eval_expr(too_deep_ast, {"n": 1})
        with self.assertRaises(ValueError):
            DomainConstraintSpec(expr=too_deep_ast)

        with self.assertRaises(ValueError):
            safe_eval_expr("x * x", {"x": 1 << 80})
        with self.assertRaises(ValueError):
            safe_eval_expr("int(1e300)", {})
        with self.assertRaises(TypeError):
            safe_eval_expr("s * 100", {"s": "boom"})
        with self.assertRaises(ValueError):
            eval_len_expr(too_deep, {"n": 4})

        # 2. `validate_inputs_against_domain`: `len_expr` failure, `deopt` priority, non-finite precondition scalar isolation, `f32` overflow without `require_finite`
        kspec = GenericKernelSpec.from_dict(
            {
                "id": "t_dom_prio",
                "title": "Domain Priority & Overflow",
                "symbol_name": "dom_prio_k",
                "params": [
                    {"name": "pre_s", "kind": "scalar", "dtype": "f32", "direction": "in", "require_finite": True, "domain_check": "precondition"},
                    {"name": "deopt_s", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 10, "domain_check": "deopt"},
                    {"name": "plain_f32_pre", "kind": "scalar", "dtype": "f32", "direction": "in", "domain_check": "precondition"},
                    {"name": "plain_f32_deopt", "kind": "scalar", "dtype": "f32", "direction": "in", "domain_check": "deopt"},
                    {"name": "denom", "kind": "scalar", "dtype": "i32", "direction": "in", "domain_check": "precondition"},
                    {"name": "buf_div", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "4 // denom"},
                ],
                "domain_constraints": [
                    {"expr": "pre_s <= 100.0", "enforcement": "deopt"},
                ],
                "primary_workload": {"pre_s": 1.0, "deopt_s": 2, "plain_f32_pre": 1.0, "plain_f32_deopt": 1.0, "denom": 2},
                "scale_workload": {"pre_s": 1.0, "deopt_s": 4, "plain_f32_pre": 1.0, "plain_f32_deopt": 1.0, "denom": 2},
            }
        )

        # Missing `pre_s` MUST NOT early-return `"precondition"` when `deopt_s = -5` violates a runtime DEOPT guard!
        r_prio = validate_inputs_against_domain(
            kspec,
            {"deopt_s": -5, "plain_f32_pre": 1.0, "plain_f32_deopt": 1.0, "denom": 2, "buf_div": [1.0, 2.0]},
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        self.assertFalse(r_prio.ok)
        self.assertEqual(r_prio.violation_kind, "deopt")

        # Precondition-failed non-finite `pre_s = NaN` MUST NOT be inserted into `scalars` and misclassified as cross-param `deopt`!
        r_nan_pre = validate_inputs_against_domain(
            kspec,
            {"pre_s": float("nan"), "deopt_s": 2, "plain_f32_pre": 1.0, "plain_f32_deopt": 1.0, "denom": 2, "buf_div": [1.0, 2.0]},
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        self.assertFalse(r_nan_pre.ok)
        self.assertEqual(r_nan_pre.violation_kind, "precondition")

        # `len_expr` ZeroDivisionError (`denom = 0`) MUST fail with `"precondition"`, NEVER silently fallback to `blen`!
        r_len_fail = validate_inputs_against_domain(
            kspec,
            {"pre_s": 1.0, "deopt_s": 2, "plain_f32_pre": 1.0, "plain_f32_deopt": 1.0, "denom": 0, "buf_div": {"len": 2, "b64": encode_typed_array([1.0, 2.0], "f32")}},
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        self.assertFalse(r_len_fail.ok)
        self.assertEqual(r_len_fail.violation_kind, "precondition")
        self.assertIn("len_expr", r_len_fail.reason)

        # Finite float64 `1e100` overflowing `f32` WITHOUT `require_finite`/`min_val`/`max_val` rejected on scalar & buffer!
        r_f32_pre = validate_inputs_against_domain(
            kspec,
            {"pre_s": 1.0, "deopt_s": 2, "plain_f32_pre": 1e100, "plain_f32_deopt": 1.0, "denom": 2, "buf_div": [1.0, 2.0]},
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        self.assertFalse(r_f32_pre.ok)
        self.assertEqual(r_f32_pre.violation_kind, "precondition")

        r_f32_deopt = validate_inputs_against_domain(
            kspec,
            {"pre_s": 1.0, "deopt_s": 2, "plain_f32_pre": 1.0, "plain_f32_deopt": -1e100, "denom": 2, "buf_div": [1.0, 2.0]},
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        self.assertFalse(r_f32_deopt.ok)
        self.assertEqual(r_f32_deopt.violation_kind, "deopt")

        r_f32_buf = validate_inputs_against_domain(
            kspec,
            {"pre_s": 1.0, "deopt_s": 2, "plain_f32_pre": 1.0, "plain_f32_deopt": 1.0, "denom": 2, "buf_div": [1.0, 1e100]},
            decode_fn=decode_typed_array,
            dtype_info=DTYPE_INFO,
        )
        self.assertFalse(r_f32_buf.ok)
        self.assertEqual(r_f32_buf.violation_kind, "precondition")

        # 3. Exact 64-bit integer `min_step` above `2^53` (where `float((1<<53)+1) == float(1<<53)`)
        p_i64 = ParamSpec(name="ts", kind="buffer", dtype="i64", monotonic="inc", min_step=(1 << 53) + 1)
        ok_short, err_short = check_buffer_values_domain(p_i64, [0, 1 << 53], is_float=False)
        self.assertFalse(ok_short, "Exact integer subtraction must catch (1<<53) < (1<<53)+1")
        self.assertIn("min_step", err_short)
        ok_exact, _ = check_buffer_values_domain(p_i64, [0, (1 << 53) + 1], is_float=False)
        self.assertTrue(ok_exact)

    def test_search_replace_line_anchoring_non_overlap_divider_alignment_and_symbol_guard(self) -> None:
        # 1. Line-anchoring: `x = 1;` must NEVER match as a mid-line substring inside `int xx = 1;`
        code_sub = "int xx = 1;\nint my_sym(void) { return xx; }\n"
        res_sub, err_sub = apply_search_replace_blocks(
            code_sub,
            "<<<<<<< SEARCH\nx = 1;\n=======\nx = 2;\n>>>>>>> REPLACE",
        )
        self.assertIsNone(res_sub)
        self.assertIn("not_found", err_sub)

        # 2. Multi-block non-overlapping edits against original lines (with empty-replacement deletion) vs overlapping rejection
        orig_multi = "int a = 1;\nint dead = 0;\nint b = 2;\nint my_sym(void) { return a + b; }\n"
        good_multi = (
            "<<<<<<< SEARCH\nint b = 2;\n=======\nint b = 20;\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nint dead = 0;\n=======\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nint a = 1;\n=======\nint a = 10;\n>>>>>>> REPLACE\n"
        )
        patched_m, err_m = apply_search_replace_blocks(orig_multi, good_multi)
        self.assertEqual(err_m, "")
        self.assertEqual(patched_m, "int a = 10;\nint b = 20;\nint my_sym(void) { return a + b; }\n")

        overlap_multi = (
            "<<<<<<< SEARCH\nint a = 1;\nint dead = 0;\n=======\nint a = 10;\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nint dead = 0;\nint b = 2;\n=======\nint b = 20;\n>>>>>>> REPLACE\n"
        )
        patched_ov, err_ov = apply_search_replace_blocks(orig_multi, overlap_multi)
        self.assertIsNone(patched_ov)
        self.assertIn("overlapping_search_blocks", err_ov)

        # 3. `={5,9}` divider alignment catches malformed 5-equals markers, while pre-existing `=======` in `original_code` is allowed
        malformed_5eq = (
            "<<<<< SEARCH\nint a = 1;\n=====\nint a = 2;\n"
            "<<<<< SEARCH\nint b = 2;\n=====\nint b = 3;\n>>>>> REPLACE\n"
        )
        patched_mal, err_mal = apply_search_replace_blocks(orig_multi, malformed_5eq)
        self.assertIsNone(patched_mal)
        self.assertEqual(err_mal, "residual_conflict_markers")

        orig_with_banner = "/*\n=======\n*/\nint a = 1;\nint my_sym(void) { return a; }\n"
        patched_ban, err_ban = apply_search_replace_blocks(
            orig_with_banner,
            "<<<<<<< SEARCH\nint a = 1;\n=======\nint a = 42;\n>>>>>>> REPLACE",
        )
        self.assertEqual(err_ban, "")
        self.assertIn("int a = 42;", patched_ban or "")

        # 4. `symbol_name` guard: unrelated ```c``` snippet returns None (`failed:missing_symbol`), and patch dropping symbol reports `failed:missing_symbol`
        c_only_helper, _ = extract_c_and_summary("```c\nstatic int helper(int x) { return x; }\n```", symbol_name="my_sym")
        self.assertIsNone(c_only_helper)
        c_unrelated, _, mode_unrelated = extract_c_or_apply_patch(
            "```c\nstatic int helper(int x) { return x; }\n```", orig_multi, symbol_name="my_sym"
        )
        self.assertIsNone(c_unrelated)
        self.assertEqual(mode_unrelated, "failed:missing_symbol")

        drop_sym_patch = (
            "<<<<<<< SEARCH\nint my_sym(void) { return a + b; }\n=======\nint wrong_sym(void) { return a + b; }\n>>>>>>> REPLACE"
        )
        c_dropped, _, mode_dropped = extract_c_or_apply_patch(drop_sym_patch, orig_multi, symbol_name="my_sym")
        self.assertIsNone(c_dropped)
        self.assertEqual(mode_dropped, "failed:missing_symbol")

    def test_red_team_empty_list_empty_broken_msg_portable_lowering_and_gen2_none_scale(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "ora.py").write_text("def id2_ora(n):\n    return {'out': n * 3}\n", encoding="utf-8")
            sp_p = tdir / "sp2.json"
            sp_p.write_text(
                json.dumps(
                    {
                        "id": "t_sched_hard",
                        "title": "Scheduler Hardening",
                        "symbol_name": "id2_k",
                        "quadrant": "TEST",
                        "domain_tags": [],
                        "oracle_file": "ora.py",
                        "oracle_func": "id2_ora",
                        "semantics_doc": "",
                        "params": [
                            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 100, "role": "length"},
                            {"name": "out", "kind": "scalar", "dtype": "i32", "direction": "out"},
                        ],
                        "primary_workload": {"n": 10},
                        "scale_workload": {"n": 20},
                    }
                ),
                encoding="utf-8",
            )
            adapter = GenericBenchmarkAdapter.from_json_file(sp_p)
            bb = Blackboard(run_dir=tdir / "run", spec=adapter)
            for ce in adapter.build_seed_counterexamples():
                bb.add_counterexample(ce)
            bench_p = tdir / "run" / "bench.json"
            adapter.prepare_benchmark_payloads(bench_p)

            c_good = (
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t id2_k(int32_t n, int32_t* out) {\n"
                "    if (n < 0 || n > 100 || !out) return -1;\n"
                "    *out = n * 3;\n"
                "    return 0;\n"
                "}\n"
            )
            c_unguarded_intrin = (
                "#include <stdint.h>\n#include <immintrin.h>\n"
                "__attribute__((target(\"sse2\"))) static inline int32_t target_attr_zero_zmm(int32_t v) {\n"
                "    return v;\n"
                "}\n"
                "__declspec(dllexport) int32_t id2_k(int32_t n, int32_t* out) {\n"
                "    if (n < 0 || n > 100 || !out) return -1;\n"
                "    *out = target_attr_zero_zmm(n) * 3;\n"
                "    return 0;\n"
                "}\n"
            )

            fake_llm = _FakeLLMClient(
                [
                    # 1) Empty JSON array `[]` -> MUST fail closed as UNAUDITED & NOT cache SHA!
                    LLMResponse(text="```json\n[]\n```", model_label="Opus", latency_s=0.1, ok=True),
                    # 2) Valid duplicate case (`n=0` already in seeds, `added == 0`) -> skips redundant `evaluate_candidate` & passes
                    LLMResponse(text='```json\n[{"description": "dup zero", "n": 0}]\n```', model_label="Opus", latency_s=0.1, ok=True),
                    # 3) New valid attack case (`n=77`, `added == 1`) with mocked incremental `(False, "")` -> MUST be BROKEN, never SURVIVED!
                    LLMResponse(text='```json\n[{"description": "new 77", "n": 77}]\n```', model_label="Opus", latency_s=0.1, ok=True),
                    # 4) Portable lowering synthesis returns unguarded `<immintrin.h>` -> MUST be rejected by `try_compile_source_for_tier`!
                    LLMResponse(
                        text=f"DESIGN_SUMMARY: bad lowering\n```c\n{c_unguarded_intrin}\n```",
                        model_label="Neon",
                        latency_s=0.1,
                        ok=True,
                    ),
                    # 5) Gen-2 refine & crossover calls with `scale_median_ms=None`
                    LLMResponse(text=f"DESIGN_SUMMARY: refine\n```c\n{c_good}\n```", model_label="Neon", latency_s=0.1, ok=True),
                    LLMResponse(text=f"DESIGN_SUMMARY: xover\n```c\n{c_good}\n```", model_label="Neon", latency_s=0.1, ok=True),
                ]
            )
            sched = SwarmScheduler(adapter, bb, fake_llm, bench_p, token_budget="balanced")  # type: ignore[arg-type]
            cand = sched._register_and_eval(
                cid="c_main",
                parent_id=None,
                island="island_a",
                role="algo",
                model_tier="Neon",
                generation=1,
                design_summary="good",
                c_code=c_good,
            )
            self.assertTrue(cand.is_valid)

            # 1) Empty list `[]` -> UNAUDITED + not cached in `_audited_shas`
            sched.run_red_team_attack(cand)
            self.assertFalse(cand.red_team_audited)
            self.assertIn("UNAUDITED", cand.red_team_notes)
            self.assertNotIn(cand.code_sha256, sched._audited_shas)

            # 2) Duplicate valid case (`added == 0`) -> audited True AND `evaluate_candidate` is NOT redundantly called
            with mock.patch("compiler_swarm.scheduler.evaluate_candidate", side_effect=AssertionError("Must skip redundant evaluate_candidate when added == 0")):
                survived_dup, added_dup = sched.run_red_team_attack(cand)
            self.assertTrue(survived_dup)
            self.assertEqual(added_dup, 0)
            self.assertTrue(cand.red_team_audited)

            # 3) Empty `broken_msg` `(False, "")` from incremental verification -> MUST fail closed (`survived == False`), NEVER fall through to SURVIVED!
            cand_brk = sched._register_and_eval(
                cid="c_brk",
                parent_id=None,
                island="island_b",
                role="simd",
                model_tier="Neon",
                generation=1,
                design_summary="different comment /* v2 */",
                c_code=c_good + "/* v2 */\n",
            )
            with mock.patch("compiler_swarm.scheduler.verify_candidate_incremental", return_value=(False, "")):
                survived_brk, added_brk = sched.run_red_team_attack(cand_brk)
            self.assertFalse(survived_brk, "Empty broken_msg on failed verification must NEVER mark candidate SURVIVED")
            self.assertEqual(added_brk, 1)
            self.assertIn("BROKEN", cand_brk.red_team_notes)
            self.assertFalse(cand_brk.is_valid)

            # 3b) Also verify empty error string on full `evaluate_candidate` path (`compiled=False, compile_error=""`) fails closed!
            cand_brk_full = Candidate(
                id="c_brk_full",
                parent_id=None,
                island="island_c",
                role="simd",
                model_tier="Neon",
                generation=1,
                design_summary="full eval fail",
                code_path=cand.code_path,
                code_sha256="sha_brk_full_01",
                telemetry=Telemetry(
                    compiled=True,
                    ubsan_passed=True,
                    guard_passed=True,
                    correctness_passed=True,
                    verified_ce_count=0,
                    median_ms=0.2,
                ),
            )
            bb.add_candidate(cand_brk_full)
            fake_full_rt = _FakeLLMClient(
                [LLMResponse(text='```json\n[{"description": "new 88", "n": 88}]\n```', model_label="Opus", latency_s=0.1, ok=True)]
            )
            sched_full_rt = SwarmScheduler(adapter, bb, fake_full_rt, bench_p)  # type: ignore[arg-type]
            with mock.patch("compiler_swarm.scheduler.evaluate_candidate", return_value=Telemetry(compiled=False)):
                survived_full, _ = sched_full_rt.run_red_team_attack(cand_brk_full)
            self.assertFalse(survived_full)
            self.assertIn("BROKEN", cand_brk_full.red_team_notes)

            # 4) `ensure_portable_fallback_candidate` verifies synthesized `port_cand` on `generic_tier` (rejecting unguarded `<immintrin.h>`)
            bb_port = Blackboard(run_dir=tdir / "run_port", spec=adapter)
            for ce in adapter.build_seed_counterexamples():
                bb_port.add_counterexample(ce)
            sched_port = SwarmScheduler(adapter, bb_port, fake_llm, bench_p)  # type: ignore[arg-type]
            c_champ_unport = sched_port._register_and_eval(
                cid="c_unport",
                parent_id=None,
                island="island_simd",
                role="simd",
                model_tier="Neon",
                generation=1,
                design_summary="unguarded intrin",
                c_code=c_unguarded_intrin,
            )
            self.assertTrue(c_champ_unport.is_valid)
            port_res = sched_port.ensure_portable_fallback_candidate()
            self.assertIsNone(port_res, "Synthesized fallback with unguarded <immintrin.h> must fail generic tier verification")

            # 4b) On x86_64, even when `generic_cand` (`ss_01`) exists AND `champ.telemetry.asm_zmm_insns == 0`,
            # missing `v3_swarm_cand` MUST still trigger portable lowering and accept a verified portable fallback!
            if detect_host_arch_family() == "x86_64":
                c_ss_gen = sched_port._register_and_eval(
                    cid="ss_01",
                    parent_id=None,
                    island="single_shot",
                    role="ss",
                    model_tier="Neon",
                    generation=0,
                    design_summary="portable ss",
                    c_code=c_good,
                )
                bb_port.single_shot_id = c_ss_gen.id
                c_champ_unport.telemetry.asm_zmm_insns = 0
                fake_v3_llm = _FakeLLMClient(
                    [LLMResponse(text=f"DESIGN_SUMMARY: clean portable\n```c\n{c_good}\n```", model_label="Neon", latency_s=0.1, ok=True)]
                )
                sched_port2 = SwarmScheduler(adapter, bb_port, fake_v3_llm, bench_p)  # type: ignore[arg-type]
                port_ok = sched_port2.ensure_portable_fallback_candidate()
                self.assertEqual(len(fake_v3_llm.calls), 1, "Must trigger v3 lowering even when asm_zmm_insns == 0")
                self.assertIsNotNone(port_ok)
                assert port_ok is not None
                self.assertEqual(port_ok.island, "portable_fallback")

            # 5) Gen-2 with `scale_median_ms = None` & `throughput = None`: no TypeError, no false `balanced` convergence, no `frugal` unaudited skip
            c_p1 = Candidate(
                id="p1",
                parent_id=None,
                island="isl_1",
                role="algo",
                model_tier="Neon",
                generation=1,
                design_summary="p1",
                code_path=cand.code_path,
                code_sha256="sha_p1",
                red_team_audited=True,
                telemetry=Telemetry(
                    compiled=True,
                    ubsan_passed=True,
                    guard_passed=True,
                    correctness_passed=True,
                    verified_ce_count=len(bb.counterexamples),
                    median_ms=0.20,
                    throughput=None,
                    scale_median_ms=None,
                    scaling_ratio=None,
                    asm_ymm_insns=8,
                ),
            )
            c_p2 = Candidate(
                id="p2",
                parent_id=None,
                island="isl_2",
                role="simd",
                model_tier="Neon",
                generation=1,
                design_summary="p2",
                code_path=cand.code_path,
                code_sha256="sha_p2",
                red_team_audited=False,
                telemetry=Telemetry(
                    compiled=True,
                    ubsan_passed=True,
                    guard_passed=True,
                    correctness_passed=True,
                    verified_ce_count=len(bb.counterexamples),
                    median_ms=0.20,
                    throughput=None,
                    scale_median_ms=None,
                    scaling_ratio=None,
                    asm_ymm_insns=8,
                ),
            )
            c_ss = Candidate(
                id="ss_fast",
                parent_id=None,
                island="single_shot",
                role="ss",
                model_tier="Neon",
                generation=0,
                design_summary="ss",
                code_path=cand.code_path,
                code_sha256="sha_ss",
                telemetry=Telemetry(
                    compiled=True,
                    ubsan_passed=True,
                    guard_passed=True,
                    correctness_passed=True,
                    median_ms=2.0,
                    throughput=None,
                    scale_median_ms=None,
                    scaling_ratio=None,
                ),
            )
            bb_g2 = Blackboard(run_dir=tdir / "run_g2", spec=adapter)
            bb_g2.single_shot_id = "ss_fast"
            bb_g2.add_candidate(c_ss)
            bb_g2.add_candidate(c_p1)
            bb_g2.add_candidate(c_p2)
            bb_g2.diagnose_candidate(c_p1)
            sched_g2 = SwarmScheduler(adapter, bb_g2, fake_llm, bench_p, token_budget="balanced")  # type: ignore[arg-type]
            g2_out = sched_g2.run_generation_2_evolve_and_crossover()
            # Both refine AND crossover must run (no false gap=0 convergence on None scale_median_ms, no TypeError formatting!)
            self.assertEqual(len(g2_out), 2)

            # Frugal mode with `red_team_audited = False` (while has_simd=True, no_missed_vec=True, sp_vs_ss=10x>=3x) MUST NOT skip Gen-2!
            bb_frugal = Blackboard(run_dir=tdir / "run_frugal", spec=adapter)
            c_p1_unaudited = Candidate(
                id="p1_unaud",
                parent_id=None,
                island="isl_1",
                role="algo",
                model_tier="Neon",
                generation=1,
                design_summary="p1 unaudited",
                code_path=cand.code_path,
                code_sha256="sha_p1_u",
                red_team_audited=False,
                telemetry=Telemetry(
                    compiled=True,
                    ubsan_passed=True,
                    guard_passed=True,
                    correctness_passed=True,
                    verified_ce_count=len(bb.counterexamples),
                    median_ms=0.20,
                    throughput=10.0,
                    scale_median_ms=0.40,
                    scaling_ratio=2.0,
                    asm_ymm_insns=8,
                ),
            )
            bb_frugal.single_shot_id = "ss_fast"
            bb_frugal.add_candidate(c_ss)
            bb_frugal.add_candidate(c_p1_unaudited)
            fake_frugal = _FakeLLMClient(
                [LLMResponse(text=f"DESIGN_SUMMARY: frugal refine\n```c\n{c_good}\n```", model_label="Neon", latency_s=0.1, ok=True)]
            )
            sched_frugal = SwarmScheduler(adapter, bb_frugal, fake_frugal, bench_p, token_budget="frugal")  # type: ignore[arg-type]
            frugal_out = sched_frugal.run_generation_2_evolve_and_crossover()
            self.assertEqual(len(frugal_out), 1, "Frugal mode must not early-exit Gen-2 when champion is unaudited")

            # Once champion IS Red-Team audited (and fastest), frugal mode early-exits Gen-2 cleanly with 0 LLM calls
            c_p1_unaudited.telemetry.median_ms = 0.0001
            c_p1_unaudited.red_team_audited = True
            fake_frugal_skip = _FakeLLMClient([])
            sched_frugal_skip = SwarmScheduler(adapter, bb_frugal, fake_frugal_skip, bench_p, token_budget="frugal")  # type: ignore[arg-type]
            self.assertEqual(sched_frugal_skip.run_generation_2_evolve_and_crossover(), [])
            self.assertEqual(len(fake_frugal_skip.calls), 0)

    @unittest.skipUnless(detect_host_arch_family() == "x86_64", "x86-64 post-v4 FP16, objdump, Kleene & AArch64 cross-compile test")
    def test_fp16_cvt_post_v4_tabbed_objdump_ieee_strict_fma_kleene_int_elifdef_and_c23_target_attr(self) -> None:
        gen_t = get_tier_spec("generic", "x86_64")
        v3_t = get_tier_spec("x86-64-v3", "x86_64")
        v4_t = get_tier_spec("x86-64-v4", "x86_64")
        arm_t = get_tier_spec("generic", "aarch64")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 1. AVX-512-FP16 conversion mnemonics (`vcvtpd2ph`, `vcvtss2sh`) MUST be rejected on `x86-64-v4`
            fp16_c = tdir / "fp16_cvt.c"
            fp16_c.write_text('void f_fp16(void) { __asm__("vcvtpd2ph %zmm0, %xmm0"); }\n', encoding="utf-8")
            fp16_o = tdir / "fp16_cvt.o"
            subprocess.run(["clang", "-c", "-march=x86-64-v4", "-mavx512fp16", str(fp16_c), "-o", str(fp16_o)], check=True)
            with self.assertRaisesRegex(RuntimeError, r"post-v4.*vcvtpd2ph"):
                audit_object_isa_tier(fp16_o, v4_t)

            # 2. Tabbed GNU-style objdump lines, multi-line byte continuations, and missing-raw-byte fail-closed check
            dummy_o = fp16_o
            tabbed_evex = subprocess.CompletedProcess(
                args=["llvm-objdump"],
                returncode=0,
                stdout="   0:\t65 65 65 65 65 65 65 \tvpord\txmm0, xmm0, xmm0\n   7:\t62 f1 7d 08 eb c0\n",
                stderr="",
            )
            with mock.patch("compiler_swarm.portability.subprocess.run", return_value=tabbed_evex):
                with self.assertRaisesRegex(RuntimeError, r"0x62"):
                    audit_object_isa_tier(dummy_o, v3_t)

            no_raw_bytes = subprocess.CompletedProcess(
                args=["llvm-objdump"],
                returncode=0,
                stdout="   0:\tmov\teax, ecx\n",
                stderr="",
            )
            with mock.patch("compiler_swarm.portability.subprocess.run", return_value=no_raw_bytes):
                with self.assertRaisesRegex(RuntimeError, r"missing raw instruction bytes"):
                    audit_object_isa_tier(dummy_o, gen_t)

            # 3. `ieee_strict` with `-mfma` MUST still emit `-ffp-contract=off`, and `aarch64` strips `-msse2`/`-mmmx`/`-Wa,-mavx*`
            fl_strict_fma = profile_flags_for_isa_tier(
                CompileProfile(math_mode="ieee_strict", extra_flags=["-mfma -ffp-contract=fast -funsafe-math-optimizations"]),
                v3_t,
            )
            self.assertIn("-mfma", fl_strict_fma)
            self.assertIn("-fno-fast-math", fl_strict_fma)
            self.assertIn("-ffp-contract=off", fl_strict_fma)
            self.assertNotIn("-funsafe-math-optimizations", fl_strict_fma)

            fl_arm = profile_flags_for_isa_tier(
                CompileProfile(math_mode="ieee_strict", extra_flags=["-msse2 -mmmx -mno-avx -Wa,-mavx512f -Wa,-mbig-obj"]),
                arm_t,
                target_triple="aarch64-pc-windows-msvc",
            )
            for x86_fl in ("-msse2", "-mmmx", "-mno-avx", "-Wa,-mavx512f"):
                self.assertNotIn(x86_fl, fl_arm)
            self.assertIn("-Wa,-mbig-obj", fl_arm)

            fl_arm_elf = profile_flags_for_isa_tier(
                CompileProfile(math_mode="ieee_strict", extra_flags=["-Wa,-mbig-obj -mno-incremental-linker-compatible"]),
                arm_t,
                target_triple="aarch64-linux-android23",
            )
            self.assertNotIn("-Wa,-mbig-obj", fl_arm_elf)
            self.assertNotIn("-mno-incremental-linker-compatible", fl_arm_elf)

            fl_gen_x86 = profile_flags_for_isa_tier(
                CompileProfile(math_mode="ieee_strict", extra_flags=["-mno-sse -Wa,-mbig-obj -Wa,-mavx512f"]),
                gen_t,
                target_triple="x86_64-pc-windows-msvc",
            )
            self.assertIn("-mno-sse", fl_gen_x86)
            self.assertIn("-Wa,-mbig-obj", fl_gen_x86)
            self.assertNotIn("-Wa,-mavx512f", fl_gen_x86)

            # 4. Kleene parenthesized integer arithmetic & C23 `#elifdef` / `#elifndef` guards
            self.assertTrue(has_unguarded_x86_intrin_include("#if (1 + 1) == 2\n#include <immintrin.h>\n#endif\n"))
            self.assertTrue(has_unguarded_x86_intrin_include("#if (2) != 1\n#include <immintrin.h>\n#endif\n"))
            self.assertTrue(
                has_unguarded_x86_intrin_include("#ifdef __AVX512F__\n#elifdef __aarch64__\n#include <immintrin.h>\n#endif\n")
            )
            self.assertTrue(
                has_unguarded_x86_intrin_include("#ifdef __AVX512F__\n#elifndef __x86_64__\n#include <immintrin.h>\n#endif\n")
            )
            self.assertFalse(
                has_unguarded_x86_intrin_include("#ifdef __AVX512F__\n#elifdef __AVX2__\n#include <immintrin.h>\n#endif\n")
            )

            # 5. `has_forbidden_target_attr`: C23 multi-attr, comment-in-attr, line-spliced pragma, and comment false-positive immunity
            self.assertTrue(has_forbidden_target_attr('[[gnu::hot, gnu::target("avx512f")]] int f(void);'))
            self.assertTrue(has_forbidden_target_attr('[[using gnu: always_inline, target("avx2")]] int f(void);'))
            self.assertTrue(has_forbidden_target_attr('__attribute__((/* fast */ target("avx512f"))) int f(void);'))
            self.assertTrue(has_forbidden_target_attr('#pragma GCC \\\ntarget("avx512f")\nint f(void) { return 0; }\n'))
            self.assertFalse(
                has_forbidden_target_attr('/* Never use __attribute__((target("avx512f"))) */\nint f(void) { return 0; }\n')
            )

            # 6. Cross-compile a tracked Melos `generic` + `dispatch` C unit to real `aarch64` machine code if sysroot exists
            akima_gen = _PROJECT_ROOT / "bundles/melos_portable/melos_akima_pitch/sources/melos_akima_pitch_kernel_generic.c"
            akima_disp = _PROJECT_ROOT / "bundles/melos_portable/melos_akima_pitch/sources/melos_akima_pitch_kernel_dispatch.c"
            if akima_gen.is_file() and akima_disp.is_file():
                arm_gen_o = tdir / "akima_arm64_gen.o"
                probe_arm = subprocess.run(
                    [
                        "clang",
                        "--target=aarch64-w64-mingw32",
                        "-c",
                        "-O3",
                        "-march=armv8-a",
                        "-DIVALDI_STATIC_OBJECT=1",
                        str(akima_gen),
                        "-o",
                        str(arm_gen_o),
                    ],
                    capture_output=True,
                    text=True,
                )
                if probe_arm.returncode == 0:
                    self.assertEqual(find_writable_globals(arm_gen_o), [])
                    tot_arm, *_ = audit_object_isa_tier(arm_gen_o, arm_t)
                    self.assertGreater(tot_arm, 0)

    def test_empty_cli_lock_pin_ubsan_fail_closed_shared_relpath_rollback_precond_isolation_and_comment_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            kspec = GenericKernelSpec.from_dict(
                {
                    "id": "t_rev_hard",
                    "title": "Review Hardening",
                    "symbol_name": "rev_hard_k",
                    "params": [
                        {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 32},
                        {"name": "out", "kind": "scalar", "dtype": "i32", "direction": "out"},
                    ],
                    "primary_workload": {"n": 4},
                    "scale_workload": {"n": 8},
                }
            )
            c_src = (
                "#include <stdint.h>\n"
                "int32_t rev_hard_k(int32_t n, int32_t* out) {\n"
                "    if (n < 0 || n > 32 || !out) return -1;\n"
                "    *out = n + 3;\n"
                "    return 0;\n"
                "}\n"
            )
            bdir = tdir / "b_rev"
            tiers_in = {"generic": ("c0", c_src)}
            if detect_host_arch_family() == "x86_64":
                tiers_in["x86-64-v3"] = ("c0", c_src)
            built = build_portable_bundle(
                spec=kspec,
                tier_sources=tiers_in,
                out_dir=bdir,
                counterexamples=[
                    {"id": "c1", "source": "seed", "description": "d", "inputs": {"n": 4}, "expected": {"out": 7}}
                ],
            )
            lock_p = built["lockfile"]

            # 1. Empty / whitespace / malformed `--expected-lock-sha256` MUST fail closed on both API and CLI
            for bad_pin in ("", "   ", "not-a-sha256"):
                with self.assertRaisesRegex(RuntimeError, "Lockfile SHA-256 mismatch"):
                    build_from_lockfile(lock_p, out_dir=tdir / "bad_api_pin", verify=False, expected_lock_sha256=bad_pin)

            cli_ws = subprocess.run(
                [
                    sys.executable,
                    str(_PROJECT_ROOT / "compile_kernel.py"),
                    "--build-lock",
                    str(lock_p),
                    "--export-dir",
                    str(tdir / "cli_ws_out"),
                    "--no-verify-lock",
                    "--expected-lock-sha256",
                    "   ",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cli_ws.returncode, 0, "Whitespace --expected-lock-sha256 must fail closed")

            # 2. `verify=True` with missing `ubsan_dll` OR tampered `zone1_case_count` MUST fail closed
            dummy_test_dll = tdir / "dummy_test.dll"
            dummy_test_dll.write_bytes(b"MZ")
            fake_no_ubsan = {
                "static_lib": built["static_lib"],
                "header": built["header"],
                "rust_ffi": built["rust_ffi"],
                "lockfile": lock_p,
                "archive_sha256": built["archive_sha256"],
                "tiers": list(tiers_in.keys()),
                "test_dll": dummy_test_dll,
                "ubsan_dll": None,
            }
            with mock.patch("compiler_swarm.portability.build_portable_bundle", return_value=fake_no_ubsan):
                with self.assertRaisesRegex(RuntimeError, "verify=True.*ubsan_dll"):
                    build_from_lockfile(lock_p, out_dir=tdir / "no_ub_out", verify=True)

            bad_cnt_doc = json.loads(lock_p.read_text(encoding="utf-8"))
            bad_cnt_doc["zone1_case_count"] = 99
            bad_cnt_p = bdir / "bad_cnt.lock.json"
            bad_cnt_p.write_text(json.dumps(bad_cnt_doc), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "zone1_case_count"):
                build_from_lockfile(bad_cnt_p, out_dir=tdir / "bad_cnt_out", verify=False)

            # 3. Shared `source_relpath` across tiers must roll back cleanly to 0 leftover files on mid-promotion failure
            if len(tiers_in) >= 2:
                shared_doc = json.loads(lock_p.read_text(encoding="utf-8"))
                shared_doc["tiers"][1]["source_relpath"] = shared_doc["tiers"][0]["source_relpath"]
                shared_lock_p = bdir / "shared_src.lock.json"
                shared_lock_p.write_text(json.dumps(shared_doc), encoding="utf-8")
                roll_shared = tdir / "roll_shared_out"
                real_rep = subprocess.os.replace
                c_step = {"n": 0}

                def _fail_late(s: str | Path, d: str | Path) -> None:
                    if "roll_shared_out" in str(d) and "bkp_" not in str(d):
                        c_step["n"] += 1
                        if c_step["n"] == 6:
                            raise OSError("Simulated late promotion failure")
                    real_rep(s, d)

                with mock.patch("compiler_swarm.portability.os.replace", side_effect=_fail_late):
                    with self.assertRaisesRegex(OSError, "Simulated late promotion failure"):
                        build_from_lockfile(shared_lock_p, out_dir=roll_shared, verify=False, allow_drift=True)
                leftover = [p for p in roll_shared.rglob("*") if p.is_file()] if roll_shared.exists() else []
                self.assertEqual(leftover, [], f"Rollback resurrected shared destination file: {leftover}")

        # 4. Out-of-range precondition scalar isolated from cross-param deopt, NULL out buffer/scalar -> deopt, & non-int eval_len_expr
        ks_dom = GenericKernelSpec.from_dict(
            {
                "id": "t_dom_iso",
                "title": "Precondition Isolation",
                "symbol_name": "dom_iso_k",
                "params": [
                    {"name": "denom", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "domain_check": "precondition"},
                    {"name": "out_s", "kind": "scalar", "dtype": "i32", "direction": "out"},
                    {"name": "out_b", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "4"},
                ],
                "domain_constraints": [{"expr": "100 // denom <= 50", "enforcement": "deopt"}],
                "primary_workload": {"denom": 4},
                "scale_workload": {"denom": 4},
            }
        )
        r_pre_iso = validate_inputs_against_domain(
            ks_dom, {"denom": 0}, decode_fn=decode_typed_array, dtype_info=DTYPE_INFO
        )
        self.assertFalse(r_pre_iso.ok)
        self.assertEqual(r_pre_iso.violation_kind, "precondition")

        r_null_out_b = validate_inputs_against_domain(
            ks_dom, {"denom": 4, "__null_out_b__": True}, decode_fn=decode_typed_array, dtype_info=DTYPE_INFO
        )
        self.assertFalse(r_null_out_b.ok)
        self.assertEqual(r_null_out_b.violation_kind, "deopt")

        r_null_out_s = validate_inputs_against_domain(
            ks_dom, {"denom": 4, "__null_out_s__": True}, decode_fn=decode_typed_array, dtype_info=DTYPE_INFO
        )
        self.assertFalse(r_null_out_s.ok)
        self.assertEqual(r_null_out_s.violation_kind, "deopt")

        with self.assertRaises(ValueError):
            eval_len_expr("n / 2", {"n": 3})

        # 5. Comment/literal containing `symbol_name` rejected; smuggled `=======` rejected even when banner deleted
        comment_only_c = "```c\n/* helper extracted from my_sym */\nstatic int helper(int x) { return x; }\n```"
        self.assertIsNone(extract_c_and_summary(comment_only_c, symbol_name="my_sym")[0])
        c_cm, _, mode_cm = extract_c_or_apply_patch(comment_only_c, "int my_sym(void) { return 0; }\n", symbol_name="my_sym")
        self.assertIsNone(c_cm)
        self.assertEqual(mode_cm, "failed:missing_symbol")

        comment_drop_patch = (
            "<<<<<<< SEARCH\nint my_sym(void) { return 0; }\n=======\n/* removed my_sym */\nint other(void) { return 0; }\n>>>>>>> REPLACE"
        )
        c_cd, _, mode_cd = extract_c_or_apply_patch(comment_drop_patch, "int my_sym(void) { return 0; }\n", symbol_name="my_sym")
        self.assertIsNone(c_cd)
        self.assertEqual(mode_cd, "failed:missing_symbol")


if __name__ == "__main__":
    unittest.main()
