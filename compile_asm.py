"""Ivaldi Route-C CLI: Zero-Spec Assembly (`.s`) Microarchitecture Superoptimizer + `llvm-mca` + ABI Trampoline Swarm.

Directly ingests `.s`, `.c`, `.cpp`, `.rs`, `.ll`, `.bc`, or a Route-A `ivaldi_ir.lock.json` — NO hand-written
JSON Spec and NO hand-written Python Oracle required! Uses 3 specialized microarchitecture LLM islands guided by
`llvm-mca` cycle-by-cycle bottleneck/timeline telemetry, verified fail-closed via:
  1. Static `.s` security & call-graph allowlist (`validate_asm_candidate`)
  2. Deterministic `llvm-mc` assemble + writable-globals & undefined-symbol audit
  3. Hardware ABI Callee-Saved Register & Stack Sentinel Trampoline (Win64 / SysV / AArch64)
  4. Clean Release wall-clock execution + differential checksum parity against `default<O3>`
  5. Zero-LLM deterministic `ivaldi_asm.lock.json` (`ivaldi.asm_lock/v1`)

Usage:
  # 1. Superoptimize a real C/Rust/.s hotspot with 3-island LLM swarm
  python compile_asm.py --input hot.c --func my_kernel --driver bench_driver.c --export-dir bundles/asm_hot

  # 2. Chain Route-A (`ivaldi_ir.lock.json`) directly into Route-C assembly superoptimization!
  python compile_asm.py --input bundles/ir_hot/ivaldi_ir.lock.json --driver bench_driver.c --export-dir bundles/asm_hot

  # 3. Offline deterministic smoke mode (`--no-llm`)
  python compile_asm.py --input hot.c --func my_kernel --driver bench_driver.c --no-llm

  # 4. Zero-LLM deterministic rebuild from `ivaldi_asm.lock.json`
  python compile_asm.py --rebuild-lock bundles/asm_hot/ivaldi_asm.lock.json --export-dir build_repro
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from compiler_swarm.asm_pipeline import (
    AsmCandidateResult,
    AsmFunctionSpan,
    _query_defined_and_undefined_symbols,
    acquire_baseline_asm,
    evaluate_asm_candidate,
    extract_asm_function_span,
    rebuild_from_asm_lockfile,
    write_asm_lockfile,
)
from compiler_swarm.ir_pipeline import _LOCAL_ASM_LABEL_RE, validate_mcpu_mattr
from compiler_swarm.llm_client import LLMClient, extract_json_payload
from compiler_swarm.token_telemetry import TokenLedger
from compiler_swarm.toolchain import (
    is_macos_triple,
    is_windows_triple,
    resolve_llvm_ir_tools,
    resolve_toolchain,
)

_URL_SECRET_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~+/-]{8,}|(?:api[_-]?key|token|secret|password)\s*[:=]\s*\S+|sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})",
    re.IGNORECASE,
)
_CTRL_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|[\x00-\x08\x0b-\x1f\x7f]")
_FENCED_ASM_RE = re.compile(r"```(?:asm|s|gas|x86asm|armasm)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MIN_RUNTIME_SPEEDUP_TO_PROMOTE = 1.02  # Require >= 2% real speedup over baseline to avoid promoting timer noise


def _sanitize_error(msg: str, limit: int = 180) -> str:
    cleaned = _URL_SECRET_RE.sub("<redacted-url>", (msg or "").replace("\r", " ").replace("\n", " "))
    cleaned = _SECRET_TOKEN_RE.sub("<redacted-secret>", cleaned)
    cleaned = _CTRL_ANSI_RE.sub("", cleaned)
    return cleaned.strip()[:limit]


def _sanitize_rationale(msg: str, limit: int = 240) -> str:
    cleaned = _CTRL_ANSI_RE.sub("", (msg or "").replace("\r", " ").replace("\n", " "))
    return cleaned.strip()[:limit]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write((json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        last_err: OSError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.03 * (2 ** attempt))
        if last_err is not None:
            raise last_err
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _rank_key_runtime(res: AsmCandidateResult) -> tuple[int, float, int, float]:
    """Lower is better (runtime mode ONLY). Never mixes milliseconds with static MCA cycles in tier 0."""
    if (
        not res.is_valid
        or res.benchmark_mode == "static_mca_only"
        or res.median_ms is None
        or not math.isfinite(res.median_ms)
        or res.median_ms <= 0.0
    ):
        return (1, 1e18, 999999, 1e18)
    rt = res.mca.block_rthroughput if res.mca.block_rthroughput is not None else 1e9
    return (0, res.median_ms, res.mca.spill_count, rt)


def _rank_key_static(res: AsmCandidateResult) -> tuple[int, int, float, int, float]:
    """Lower is better (`--static-only` MCA mode). Prefers hot-loop regions, lower Block RThroughput, fewer spills."""
    if not res.is_valid or not res.mca.ok:
        return (1, 9, 1e18, 999999, 1e18)
    region_tier = 0 if res.mca.region_kind == "hot_loop" else 1
    rt = res.mca.block_rthroughput if res.mca.block_rthroughput is not None else 1e9
    inv_ipc = (1.0 / res.mca.ipc) if (res.mca.ipc and res.mca.ipc > 0) else 1e9
    return (0, region_tier, rt, res.mca.spill_count, inv_ipc)


def _format_candidate_line(res: AsmCandidateResult, baseline_ms: float | None) -> str:
    if not res.is_valid:
        return f"[{res.candidate_id}] INVALID: {_sanitize_error(res.error, 160)}"
    parts = [f"[{res.candidate_id}]"]
    if res.median_ms is not None:
        sp = f" ({baseline_ms / res.median_ms:.3f}x vs O3)" if (baseline_ms and res.median_ms > 0) else ""
        parts.append(f"median={res.median_ms:.3f}ms{sp}")
    if res.abi_checked:
        parts.append(f"ABI={'PASS' if res.abi_passed else 'FAIL'}")
    if res.mca.ok:
        parts.append(f"MCA({res.mca.bottleneck_summary})")
    if res.rationale:
        parts.append(f"note={res.rationale[:80]}")
    return " | ".join(parts)


def _abi_contract_text(arch_family: str, target_triple: str) -> str:
    if arch_family == "x86_64" and is_windows_triple(target_triple):
        return (
            "Windows x64 ABI (Microsoft x64, AT&T syntax `.att_syntax`):\n"
            "  - Args: %rcx, %rdx, %r8, %r9 (int/ptr); %xmm0-%xmm3 (float/double); 5th+ args on stack at 40(%rsp), 48(%rsp)... (BEFORE pushing registers!)\n"
            "  - Return: %rax (int/ptr) or %xmm0 (float/double)\n"
            "  - VOLATILE (free to clobber): %rax, %rcx, %rdx, %r8, %r9, %r10, %r11, %xmm0-%xmm5 (and upper 128b of all %ymm/%zmm)\n"
            "  - CALLEE-SAVED (HARDWARE-TRAMPOLINE VERIFIED — MUST PRESERVE BIT-EXACT!): %rbx, %rbp, %rdi, %rsi, %r12-%r15, AND lower 128-bit %xmm6-%xmm15!\n"
            "  - CRITICAL: If you use %ymm6-%ymm15 (or %xmm6-%xmm15), you MUST save/restore %xmm6-%xmm15 on the stack (or stick to %ymm0-%ymm5 / %xmm0-%xmm5 for zero prologue overhead!).\n"
            "  - Preserve %rsp, DF=0, MXCSR control bits. Emit `vzeroupper` before `retq` if using %ymm/%zmm."
        )
    if arch_family == "x86_64":
        return (
            "System V AMD64 ABI (Linux/macOS x86_64, AT&T syntax `.att_syntax`):\n"
            "  - Args: %rdi, %rsi, %rdx, %rcx, %r8, %r9 (int/ptr); %xmm0-%xmm7 (float/double); 7th+ int args at 8(%rsp)...\n"
            "  - Return: %rax/%rdx (int/ptr) or %xmm0/%xmm1 (float/double)\n"
            "  - VOLATILE (free to clobber): %rax, %rcx, %rdx, %rsi, %rdi, %r8-%r11, ALL %xmm0-%xmm15 / %ymm0-%ymm15 / %zmm0-%zmm31\n"
            "  - CALLEE-SAVED (HARDWARE-TRAMPOLINE VERIFIED — MUST PRESERVE!): %rbx, %rbp, %r12-%r15, %rsp, DF=0, MXCSR control bits."
        )
    return (
        "AArch64 AAPCS64 ABI:\n"
        "  - Args: x0-x7 (int/ptr), v0-v7 (float/SIMD); Return: x0/x1 or v0/v1\n"
        "  - VOLATILE: x0-x17, v0-v7, v16-v31 (NEVER touch x18 — platform-reserved on Android/Apple/Windows!)\n"
        "  - CALLEE-SAVED (HARDWARE-TRAMPOLINE VERIFIED — MUST PRESERVE!): x19-x29, x30(LR), sp, lower 64-bit d8-d15 (v8.d[0]..v15.d[0]), FPCR."
    )


def _deterministic_align_variant(span: AsmFunctionSpan, align_pow: int) -> tuple[str, str]:
    """Deterministic safe micro-transform: enforce `.p2align <align_pow>` right before local loop/branch labels."""
    out_lines: list[str] = []
    lines = span.func_text.splitlines()
    for ln in lines:
        code = ln.split("#", 1)[0].split("//", 1)[0].strip()
        if _LOCAL_ASM_LABEL_RE.match(code) and code.endswith(":") and not code.startswith((".Ltmp", ".Lfunc_end")):
            if out_lines and out_lines[-1].strip().startswith(".p2align"):
                out_lines[-1] = f"\t.p2align\t{align_pow}"
            else:
                out_lines.append(f"\t.p2align\t{align_pow}")
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n", f"Align all local branch/loop targets to 2^{align_pow}={1 << align_pow}B"


def _build_island_prompt(
    *,
    island: str,
    generation: int,
    span: AsmFunctionSpan,
    target_desc: str,
    abi_text: str,
    baseline: AsmCandidateResult,
    best_func_asm: str,
    leaderboard: list[AsmCandidateResult],
    dead_ends: list[tuple[str, str]],
) -> str:
    island_focus = {
        "island_unroll_acc": (
            "Focus on BREAKING LOOP-CARRIED DATA DEPENDENCIES (high `data_dep` in MCA / `====` stalls in timeline!):\n"
            "  - Unroll the hottest inner loop 2x or 4x with MULTIPLE INDEPENDENT ACCUMULATOR REGISTERS (e.g., 4 independent `%ymm`/`%xmm`/`v` accumulators, horizontally summed only AFTER the loop!).\n"
            "  - Handle arbitrary trip counts / remainders cleanly with an exact epilogue loop so checksum parity vs `default<O3>` is 100% preserved!"
        ),
        "island_sched_pipelining": (
            "Focus on SOFTWARE PIPELINING, LOAD-TO-USE HIDING, & PORT BALANCING:\n"
            "  - Hoist next-iteration vector/scalar loads ahead of current-iteration FMA/ALU ops to hide L1 load latency (4-5 cycles).\n"
            "  - Interleave memory loads, FMA/mul/add, and pointer increments across execution ports; align hot loop headers with `.p2align 5` (32B).\n"
            "  - Keep all loop bounds and tail handling 100% semantically identical to baseline."
        ),
        "island_reg_branchless": (
            "Focus on REGISTER-SPILL ELIMINATION, ADDRESSING-MODE FUSION, & BRANCHLESS LOWERING:\n"
            "  - Eliminate stack spills/reloads inside hot loops by keeping invariants in free volatile/saved registers or folding loads directly into memory-operand instructions (e.g. `vfmadd231ps (%rsi,%rax,4), %ymm1, %ymm0`).\n"
            "  - Fuse pointer arithmetic with scaled-index addressing or `leaq`, eliminate redundant `mov`/`cmp`/branches, and use branchless `cmov`/`vminps`/`vmaxps` where legal."
        ),
    }[island]

    lb_lines = "\n".join(
        f"  #{i} {_format_candidate_line(c, baseline.median_ms)}" for i, c in enumerate(leaderboard[:5], 1)
    )
    de_lines = "\n".join(f"  - {cid}: {reason[:170]}" for cid, reason in dead_ends[-8:]) or "  (none)"
    best = leaderboard[0] if leaderboard else baseline
    rodata_block = span.rodata_context or "(none)"
    ext_calls = ", ".join(sorted(span.allowed_external_calls)) or "(none)"
    timeline_block = best.mca_timeline or "(unavailable)"

    return f"""You are a world-class Microarchitecture & Assembly Superoptimization Engineer ({island}, Generation {generation}).
Your job is to rewrite ONLY the target function `{span.asm_symbol}` in assembly (`.s`) to beat `default<O3>` in real wall-clock latency while maintaining 100% semantic equivalence and strict ABI compliance.

=== TARGET & CALLING CONVENTION ===
Target: {target_desc}
Function Label (MUST appear as entry label): `{span.asm_symbol}:`
Allowed External Call/Tailcall Targets (NO others allowed!): {ext_calls}
{abi_text}

=== AVAILABLE READ-ONLY CONSTANT POOLS ABOVE FUNCTION (DO NOT REDEFINE) ===
```asm
{rodata_block}
```

=== CURRENT LEADERBOARD (Baseline = default<O3>) ===
Baseline: {_format_candidate_line(baseline, baseline.median_ms)}
{lb_lines}

=== ZONE 3: LLVM-MCA MICROARCHITECTURE BOTTLENECK & TIMELINE (on `{best.candidate_id}`) ===
MCA Summary: {best.mca.bottleneck_summary or 'N/A'}
Spills / Reloads: {best.mca.spill_count} / {best.mca.reload_count}
Cycle-by-Cycle Timeline (`D`=dispatch, `e/E`=execute, `R`=retire, `=`=waiting on data dep):
```text
{timeline_block}
```

=== CURRENT BEST FUNCTION ASSEMBLY (`{best.candidate_id}`) ===
```asm
{best_func_asm[:12000]}
```

=== ZONE 4: DEAD ENDS & ABI/CHECKSUM VIOLATIONS (DO NOT REPEAT) ===
{de_lines}

=== ISLAND MISSION ===
{island_focus}

=== STRICT SECURITY & SYNTAX CONSTRAINTS (FAIL-CLOSED) ===
1. Return the COMPLETE function body starting with `{span.asm_symbol}:` (and preserving `.seh_proc {span.asm_symbol}` ... `.seh_endproc` if Windows COFF SEH is present, or omitting SEH if leaf with no stack frame).
2. Use ONLY local labels (`.L...` or `LBB...`) inside the function — NEVER emit `.section`, `.data`, `.bss`, `.globl`, `.byte`, `.long`, `.quad`, `.incbin`, `.macro`, `syscall`, `int`, `ldmxcsr`, `std`, segment prefixes (`%fs:`/`%gs:`), indirect `call`/`jmp *`, or unauthorized external calls.
3. Preserve ALL callee-saved registers, `%rsp`/`sp`, `DF=0`, and `MXCSR`/`FPCR` — a hardware ABI trampoline tests EVERY register on EVERY run!
4. Preserve exact numerical behavior for ALL valid inputs (including edge/remainder sizes `n < 8`, `n == 0`, etc.).

=== OUTPUT PROTOCOL ===
Respond with ONLY a valid JSON object (wrapped in ```json ... ```):
{{
  "rationale": "1-sentence microarchitecture optimization hypothesis targeting the MCA/timeline bottleneck above",
  "asm": "{span.asm_symbol}:\\n\\t..."
}}
"""


def _extract_asm_proposal(text: str) -> tuple[str, str] | None:
    """Extract `(func_asm, rationale)` from LLM JSON or fenced ```asm block (bounded <= 128 KB)."""
    data = extract_json_payload(text)
    if isinstance(data, dict):
        asm_val = data.get("asm")
        if isinstance(asm_val, str) and asm_val.strip() and len(asm_val) <= 131072:
            rat = _sanitize_rationale(str(data.get("rationale", "") or ""))
            return asm_val, rat
    m = _FENCED_ASM_RE.search(text or "")
    if m and m.group(1).strip() and len(m.group(1)) <= 131072:
        return m.group(1), "fenced asm proposal"
    return None


def _validate_tolerances(rtol: float, atol: float) -> None:
    if not math.isfinite(rtol) or rtol < 0.0 or rtol > 0.05:
        raise ValueError(f"`--checksum-rtol` must be finite in [0, 0.05], got {rtol!r}")
    if not math.isfinite(atol) or atol < 0.0 or atol > 1.0:
        raise ValueError(f"`--checksum-atol` must be finite in [0, 1.0], got {atol!r}")


def run_asm_optimization(
    *,
    input_path: Path,
    func_name: str | None,
    extract_func: bool,
    run_dir: Path,
    export_dir: Path | None,
    driver_path: Path | None,
    bench_cmd: str | None,
    static_only: bool,
    target_triple: str | None,
    ndk_root: str | None,
    llvm_bin_dir: str | None,
    mcpu: str,
    mattr: str,
    include_dirs: list[Path],
    extra_frontend_flags: list[str],
    extra_link_flags: list[str],
    checksum_rtol: float,
    checksum_atol: float,
    no_llm: bool,
    backend: str,
    generations: int,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    if generations < 0 or generations > 20:
        raise ValueError(f"`generations` must be in [0, 20], got {generations}")
    _validate_tolerances(checksum_rtol, checksum_atol)

    t_start = time.perf_counter()
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    build_dir = run_dir / "build"
    build_dir.mkdir(exist_ok=True)

    ir_tools = resolve_llvm_ir_tools(llvm_bin_dir=llvm_bin_dir)
    tc = resolve_toolchain(target_triple=target_triple, ndk_root=ndk_root)
    if not static_only and driver_path is not None and not tc.is_host_compatible():
        raise ValueError(
            f"Cannot execute local `--driver` for non-host target `{tc.target_triple}`. "
            "Use `--static-only` for cross-target `llvm-mca` optimization, or pass `--bench-cmd`."
        )
    if target_triple and mcpu == "native" and not tc.is_host_compatible():
        if tc.arch_family == "aarch64":
            mcpu = "apple-m1" if is_macos_triple(target_triple) else "cortex-a78"
        else:
            mcpu = "x86-64-v3"
    mcpu, mattr = validate_mcpu_mattr(mcpu, mattr)

    baseline_s, src_lang, resolved_sym, concrete_triple, concrete_mcpu = acquire_baseline_asm(
        input_path,
        run_dir / "baseline_prep",
        func_name=func_name,
        extract_func=extract_func,
        tc=tc,
        ir_tools=ir_tools,
        mcpu=mcpu,
        mattr=mattr,
        include_dirs=include_dirs,
        extra_frontend_flags=extra_frontend_flags,
        allow_unverified_ir_lock=allow_unverified,
    )
    baseline_s_text = baseline_s.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="surrogateescape")
    span = extract_asm_function_span(baseline_s_text, resolved_sym, arch_family=tc.arch_family)
    target_desc = f"{concrete_triple} (mcpu={concrete_mcpu}, mattr={mattr or 'default'}, LLVM {ir_tools.llvm_version})"
    abi_text = _abi_contract_text(tc.arch_family, concrete_triple)

    print("=== Ivaldi Route-C Assembly Superoptimizer ===", flush=True)
    print(f"  Input     : {input_path} (lang={src_lang}, func={span.asm_symbol})", flush=True)
    print(f"  Target    : {target_desc}", flush=True)
    print(f"  Baseline  : {len(span.func_text.splitlines())} asm lines, ext_calls={sorted(span.allowed_external_calls)}", flush=True)

    effective_driver = None if static_only else driver_path
    effective_cmd = None if static_only else bench_cmd
    is_static_mode = effective_driver is None and effective_cmd is None
    rank_fn = _rank_key_static if is_static_mode else _rank_key_runtime

    # 1. Baseline evaluation (ground-truth ABI check + checksum + timing + allowed undefined external symbols!)
    baseline = evaluate_asm_candidate(
        span,
        span.func_text,
        build_dir,
        "baseline_o3",
        ir_tools=ir_tools,
        tc=tc,
        target_triple=concrete_triple,
        mcpu=concrete_mcpu,
        mattr=mattr,
        rationale="Baseline default<O3> assembly",
        driver_path=effective_driver,
        bench_cmd_template=effective_cmd,
        expected_checksum=None,
        extra_link_flags=extra_link_flags,
        validate_static=False,  # Baseline comes from compiler/input directly
        verify_abi=(effective_driver is not None),
        capture_timeline=True,
    )
    if not baseline.is_valid:
        raise RuntimeError(f"Baseline assembly evaluation failed: {_sanitize_error(baseline.error, 400)}")
    if not is_static_mode:
        if not baseline.checksum or baseline.median_ms is None or baseline.median_ms <= 0.0:
            raise RuntimeError(
                f"Fail-closed baseline check failed: median_ms={baseline.median_ms!r}, checksum={baseline.checksum!r}"
            )

    nm_exe = str(ir_tools.bin_dir / ("llvm-nm.exe" if sys.platform == "win32" else "llvm-nm"))
    nm_use = nm_exe if Path(nm_exe).is_file() else tc.nm_exe
    _, _, base_undefs, _ = _query_defined_and_undefined_symbols(Path(baseline.obj_path), nm_executable=nm_use)
    allowed_undefs = frozenset(base_undefs)

    print(f"  [Baseline] {_format_candidate_line(baseline, baseline.median_ms)}", flush=True)
    expected_chk = None if is_static_mode else baseline.checksum

    norm_base_asm = span.func_text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"
    all_results: list[AsmCandidateResult] = [baseline]
    func_asm_by_id: dict[str, str] = {baseline.candidate_id: norm_base_asm}
    dead_ends: list[tuple[str, str]] = []
    seen_hashes: dict[str, str] = {
        hashlib.sha256(norm_base_asm.encode("utf-8", errors="surrogateescape")).hexdigest()[:16]: baseline.candidate_id
    }
    cand_seq = 0
    ledger = TokenLedger()

    def _select_champion() -> AsmCandidateResult:
        valids = sorted([r for r in all_results if r.is_valid], key=rank_fn)
        if not valids:
            return baseline
        top = valids[0]
        # Guard against promoting sub-2% timer noise over baseline in runtime mode
        if (
            not is_static_mode
            and top.candidate_id != baseline.candidate_id
            and baseline.median_ms
            and top.median_ms
            and (baseline.median_ms / top.median_ms) < _MIN_RUNTIME_SPEEDUP_TO_PROMOTE
        ):
            return baseline
        return top

    def _sanitized_candidate_dict(r: AsmCandidateResult) -> dict[str, Any]:
        d = asdict(r)
        d["error"] = _sanitize_error(d.get("error", ""), 400)
        d["abi_error"] = _sanitize_error(d.get("abi_error", ""), 400)
        d["rationale"] = _sanitize_rationale(d.get("rationale", ""), 300)
        return d

    def _persist_blackboard(*, fatal: bool = False) -> None:
        cur_champ = _select_champion()
        cur_speedup = (
            round(baseline.median_ms / cur_champ.median_ms, 4)
            if (baseline.median_ms and cur_champ.median_ms and cur_champ.median_ms > 0)
            else None
        )
        bb_payload = {
            "schema": "ivaldi.asm_blackboard/v1",
            "input_path": str(input_path),
            "source_language": src_lang,
            "symbol_name": span.symbol_name,
            "asm_symbol": span.asm_symbol,
            "target_triple": concrete_triple,
            "mcpu": concrete_mcpu,
            "mattr": mattr,
            "target_desc": target_desc,
            "ranking_basis": "static_mca_only" if is_static_mode else "runtime_median_ms",
            "llvm_version": ir_tools.llvm_version,
            "baseline_id": baseline.candidate_id,
            "champion_id": cur_champ.candidate_id,
            "speedup_vs_o3": cur_speedup,
            "candidates": [_sanitized_candidate_dict(r) for r in all_results],
            "dead_ends": [{"id": d[0], "reason": d[1]} for d in dead_ends],
            "token_telemetry": ledger.summarize(champion_speedup_vs_ss=cur_speedup) if (not no_llm and generations > 0) else {},
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        try:
            _atomic_write_json(run_dir / "asm_blackboard.json", bb_payload)
        except OSError as exc:
            if fatal:
                raise
            print(f"  [WARN] Non-fatal blackboard write error: {_sanitize_error(str(exc))}", flush=True)

    def _eval_asm(island: str, func_asm: str, rationale: str) -> AsmCandidateResult | None:
        nonlocal cand_seq
        clean_rat = _sanitize_rationale(rationale)
        norm_asm = func_asm.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"
        h = hashlib.sha256(norm_asm.encode("utf-8", errors="surrogateescape")).hexdigest()[:16]
        if h in seen_hashes:
            dead_ends.append((island, f"duplicate assembly of `{seen_hashes[h]}`"))
            return None
        cand_seq += 1
        cid = f"asm_{cand_seq:02d}_{island.replace('island_', '')}"
        seen_hashes[h] = cid
        try:
            res = evaluate_asm_candidate(
                span,
                norm_asm,
                build_dir,
                cid,
                ir_tools=ir_tools,
                tc=tc,
                target_triple=concrete_triple,
                mcpu=concrete_mcpu,
                mattr=mattr,
                rationale=clean_rat,
                allowed_undef_symbols=allowed_undefs,
                driver_path=effective_driver,
                bench_cmd_template=effective_cmd,
                expected_checksum=expected_chk,
                checksum_rtol=checksum_rtol,
                checksum_atol=checksum_atol,
                extra_link_flags=extra_link_flags,
                validate_static=True,
                verify_abi=(effective_driver is not None),
                capture_timeline=True,
            )
        except Exception as exc:
            err_s = _sanitize_error(f"{type(exc).__name__}: {exc}")
            res = AsmCandidateResult(candidate_id=cid, rationale=clean_rat, error=err_s)
        all_results.append(res)
        if res.is_valid:
            func_asm_by_id[cid] = norm_asm
            print(f"  [PASS] {_format_candidate_line(res, baseline.median_ms)}", flush=True)
        else:
            dead_ends.append((cid, _sanitize_error(f"{clean_rat[:60]} -> {res.error}")))
            print(f"  [FAIL] {cid}: {_sanitize_error(res.error, 150)}", flush=True)
        return res

    # Deterministic alignment probe (fast offline baseline improvement check)
    for align_p in (5, 4):
        aligned_asm, align_rat = _deterministic_align_variant(span, align_p)
        _eval_asm("align_probe", aligned_asm, align_rat)
    _persist_blackboard()

    if not no_llm and generations > 0:
        llm = LLMClient(backend=backend, ledger=ledger)
        islands = ("island_unroll_acc", "island_sched_pipelining", "island_reg_branchless")
        try:
            for gen in range(1, generations + 1):
                valids = sorted([r for r in all_results if r.is_valid], key=rank_fn)
                best_id = valids[0].candidate_id if valids else baseline.candidate_id
                best_asm = func_asm_by_id.get(best_id, norm_base_asm)
                print(f"\n--- Generation {gen}/{generations} (LLM 3-Island Assembly Superoptimization) ---", flush=True)
                prompts = {
                    isl: _build_island_prompt(
                        island=isl,
                        generation=gen,
                        span=span,
                        target_desc=target_desc,
                        abi_text=abi_text,
                        baseline=baseline,
                        best_func_asm=best_asm,
                        leaderboard=valids,
                        dead_ends=dead_ends,
                    )
                    for isl in islands
                }
                proposed: list[tuple[str, str, str]] = []
                ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(islands))
                try:
                    fut_by_island = {
                        isl: ex.submit(
                            llm.generate,
                            "frontier",
                            prompts[isl],
                            timeout_s=240,
                            role=f"asm_{isl}",
                            island=isl,
                            generation=gen,
                        )
                        for isl in islands
                    }
                    for isl in islands:
                        try:
                            resp = fut_by_island[isl].result(timeout=260)
                        except concurrent.futures.TimeoutError:
                            dead_ends.append((f"gen{gen}_{isl}", "LLM island timed out (>260s)"))
                            continue
                        except Exception as exc:
                            dead_ends.append((f"gen{gen}_{isl}", f"LLM exception ({type(exc).__name__}): {_sanitize_error(str(exc), 100)}"))
                            continue
                        if not resp.ok:
                            dead_ends.append((f"gen{gen}_{isl}", f"LLM error: {_sanitize_error(resp.error, 120)}"))
                            continue
                        ext = _extract_asm_proposal(resp.text)
                        if ext is None:
                            dead_ends.append((f"gen{gen}_{isl}", "LLM returned no parseable JSON/fenced assembly"))
                            continue
                        proposed.append((isl, ext[0], ext[1]))
                except KeyboardInterrupt:
                    ex.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    ex.shutdown(wait=True)

                for isl, f_asm, rat in proposed:
                    _eval_asm(isl, f_asm, rat)
                _persist_blackboard()
        finally:
            _persist_blackboard()

    champion = _select_champion()
    speedup = (
        round(baseline.median_ms / champion.median_ms, 4)
        if (baseline.median_ms and champion.median_ms and champion.median_ms > 0)
        else None
    )
    _persist_blackboard(fatal=True)

    lock_path: Path | None = None
    unverified_non_base = (
        champion.candidate_id != baseline.candidate_id
        and (is_static_mode or not (champion.abi_checked and champion.abi_passed))
    )
    if unverified_non_base:
        print(
            "  [WARNING] UNVERIFIED SEMANTICS/ABI: Champion was not verified with both runtime checksum and hardware ABI trampoline!",
            flush=True,
        )
    if export_dir is not None:
        if unverified_non_base and not allow_unverified:
            raise RuntimeError(
                "Refusing to export unverified non-baseline assembly lockfile (`--static-only` or `--bench-cmd` without ABI trampoline). "
                "Pass `--allow-unverified` to explicitly override."
            )
        lock_path = write_asm_lockfile(
            export_dir,
            baseline_s=Path(baseline.asm_path),
            champion_s=Path(champion.asm_path),
            source_language=src_lang,
            symbol_name=span.symbol_name,
            target_triple=concrete_triple,
            mcpu=concrete_mcpu,
            mattr=mattr,
            ir_tools=ir_tools,
            allowed_external_calls=span.allowed_external_calls,
            baseline=baseline,
            champion=champion,
        )

    print("\n=== ROUTE-C ASSEMBLY SUPEROPTIMIZATION COMPLETE ===", flush=True)
    print(f"  Baseline O3 : {_format_candidate_line(baseline, baseline.median_ms)}", flush=True)
    print(f"  Champion    : {_format_candidate_line(champion, baseline.median_ms)}", flush=True)
    if champion.candidate_id == baseline.candidate_id:
        print("  Result      : No improvement over baseline default<O3> (>= 2% speedup threshold).", flush=True)
    elif speedup is not None:
        print(f"  Speedup     : {speedup:.3f}x vs default<O3>", flush=True)
    if lock_path:
        print(f"  ASM Lockfile: {lock_path}", flush=True)

    return {
        "run_dir": str(run_dir),
        "baseline": _sanitized_candidate_dict(baseline),
        "champion": _sanitized_candidate_dict(champion),
        "speedup_vs_o3": speedup,
        "lockfile": str(lock_path) if lock_path else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ivaldi Route-C: Zero-Spec Assembly (`.s`) Superoptimizer + `llvm-mca` + Hardware ABI Trampoline"
    )
    parser.add_argument("--input", default="", help="Input file (.s, .c, .cpp, .rs, .ll, .bc, or Route-A ivaldi_ir.lock.json)")
    parser.add_argument("--func", default=None, help="Target hotspot function symbol name")
    parser.add_argument("--extract-func", action="store_true", help="Isolate `--func` via `llvm-extract` before baseline `.s`")
    parser.add_argument("--driver", default=None, help="C/C++/Rust benchmark driver (linked with ABI trampoline + clean Release)")
    parser.add_argument("--bench-cmd", default=None, help="Custom benchmark argv template using {obj}/{asm}/{dir}")
    parser.add_argument("--static-only", action="store_true", help="Rank purely by `llvm-mca` static metrics (no execution)")
    parser.add_argument("--target", default=None, help="LLVM target triple (e.g. `aarch64-linux-android23`)")
    parser.add_argument("--ndk-root", default=None, help="Android NDK root directory")
    parser.add_argument("--llvm-bin-dir", default=None, help="Explicit LLVM bin dir")
    parser.add_argument("--mcpu", default="native", help="Target CPU (default: native, resolved to concrete CPU)")
    parser.add_argument("--mattr", default="", help="Target subtarget features (e.g. `+dotprod,+sve2`)")
    parser.add_argument("-I", "--include-dir", action="append", default=[], help="Extra C/C++ include directory")
    parser.add_argument("--frontend-flag", action="append", default=[], help="Extra allowlisted Clang/rustc frontend flag")
    parser.add_argument("--link-flag", action="append", default=[], help="Extra allowlisted linker flag for `--driver`")
    parser.add_argument("--checksum-rtol", type=float, default=1e-4, help="Float checksum relative tolerance")
    parser.add_argument("--checksum-atol", type=float, default=1e-5, help="Float checksum absolute tolerance")
    parser.add_argument("--no-llm", action="store_true", help="Deterministic offline mode (zero LLM calls)")
    parser.add_argument("--backend", default="auto", choices=["auto", "agy_bridge", "openai_compat", "gemini_http"])
    parser.add_argument("--generations", type=int, default=2, help="Number of LLM assembly superoptimization generations (default: 2)")
    parser.add_argument("--run-dir", default="", help="Output directory for run artifacts & asm_blackboard.json")
    parser.add_argument("--export-dir", default="", help="Output directory for deterministic `ivaldi_asm.lock.json` bundle")
    parser.add_argument("--rebuild-lock", default="", help="Zero-LLM deterministic rebuild from `ivaldi_asm.lock.json`")
    parser.add_argument("--allow-drift", action="store_true", help="Allow SHA-256 drift during `--rebuild-lock`")
    parser.add_argument("--allow-unverified", action="store_true", help="Allow rebuilding unverified static/non-ABI lockfiles")
    args = parser.parse_args()

    if args.rebuild_lock:
        if args.input:
            raise SystemExit("Conflicting flags: pass either `--rebuild-lock` OR `--input`, not both.")
        out_p = Path(args.export_dir).resolve() if args.export_dir else Path(args.rebuild_lock).resolve().parent / "rebuilt"
        res = rebuild_from_asm_lockfile(
            Path(args.rebuild_lock),
            out_p,
            llvm_bin_dir=args.llvm_bin_dir,
            allow_drift=args.allow_drift,
            allow_unverified=args.allow_unverified,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    if not args.input:
        raise SystemExit("Either `--input <file>` or `--rebuild-lock <ivaldi_asm.lock.json>` is required.")
    if args.static_only and (args.driver or args.bench_cmd):
        raise SystemExit("Conflicting flags: `--static-only` cannot be combined with `--driver` or `--bench-cmd`.")
    if args.driver and args.bench_cmd:
        raise SystemExit("Conflicting flags: specify either `--driver` OR `--bench-cmd`, not both.")

    in_p = Path(args.input).resolve()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    uniq = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(args.run_dir).resolve() if args.run_dir else (Path(__file__).resolve().parent / "runs" / f"asm_{in_p.stem}_{stamp}_{uniq}")
    export_dir = Path(args.export_dir).resolve() if args.export_dir else None

    run_asm_optimization(
        input_path=in_p,
        func_name=args.func,
        extract_func=args.extract_func,
        run_dir=run_dir,
        export_dir=export_dir,
        driver_path=Path(args.driver).resolve() if args.driver else None,
        bench_cmd=args.bench_cmd,
        static_only=args.static_only,
        target_triple=args.target,
        ndk_root=args.ndk_root,
        llvm_bin_dir=args.llvm_bin_dir,
        mcpu=args.mcpu,
        mattr=args.mattr,
        include_dirs=[Path(d) for d in args.include_dir],
        extra_frontend_flags=list(args.frontend_flag),
        extra_link_flags=list(args.link_flag),
        checksum_rtol=args.checksum_rtol,
        checksum_atol=args.checksum_atol,
        no_llm=args.no_llm,
        backend=args.backend,
        generations=args.generations,
        allow_unverified=args.allow_unverified,
    )


if __name__ == "__main__":
    main()
