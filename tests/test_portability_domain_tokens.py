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
from compiler_swarm.domain_constraints import DomainConstraintSpec, safe_eval_expr, validate_inputs_against_domain
from compiler_swarm.float_metrics import decode_typed_array, encode_typed_array
from compiler_swarm.generic_compiler import GenericBenchmarkAdapter
from compiler_swarm.ir_contract import CompileProfile, GenericKernelSpec, ParamSpec, export_static_library
from compiler_swarm.llm_client import (
    LLMResponse,
    apply_search_replace_blocks,
    extract_c_or_apply_patch,
    extract_json_payload,
)
from compiler_swarm.portability import (
    audit_object_isa_tier,
    audit_tier_extern_symbols,
    build_from_lockfile,
    build_portable_bundle,
    detect_host_arch_family,
    get_tier_spec,
    has_unguarded_x86_intrin_include,
    profile_flags_for_isa_tier,
    try_compile_source_for_tier,
)
from compiler_swarm.scheduler import SwarmScheduler
from compiler_swarm.token_telemetry import TokenLedger
from compiler_swarm.toolchain import _extract_hot_asm_snippet, find_writable_globals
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
                "__declspec(dllexport) int32_t clamp_table_k(const float* x, const float* lut, int32_t n, float* y) {\n"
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
            subprocess.run(["clang", "-shared", "-O2", str(safe_c), "-o", str(safe_dll)], check=True)
            res_safe = run_verify(f"spec:{sp_path}", safe_dll, cases_p)
            self.assertTrue(res_safe["guard_passed"] and res_safe["correctness_passed"], res_safe)

            # Unsafe C kernel trusts precondition blindly and corrupts output canary when x[0] > 1.0!
            unsafe_c = tdir / "unsafe.c"
            unsafe_c.write_text(
                "#include <stdint.h>\n"
                "__declspec(dllexport) int32_t clamp_table_k(const float* x, const float* lut, int32_t n, float* y) {\n"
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
            subprocess.run(["clang", "-shared", "-O2", str(unsafe_c), "-o", str(unsafe_dll)], check=True)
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
                "__declspec(dllexport) int32_t scale_deopt_k(float* buf, int32_t n, int32_t hop, int32_t block) {\n"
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
            subprocess.run(["clang", "-shared", "-O2", str(buggy_c), "-o", str(buggy_dll)], check=True)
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


if __name__ == "__main__":
    unittest.main()
