"""Clang/LLVM Compilation, Optimization Remark Parsing, and Disassembly Telemetry."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0


@dataclass
class BuildArtifacts:
    compiled: bool
    release_dll: Path | None
    ubsan_dll: Path | None
    compile_error: str
    rpass_vectorized: list[str]
    rpass_missed: list[str]
    asm_total_insns: int
    asm_xmm_insns: int
    asm_ymm_insns: int
    asm_zmm_insns: int
    asm_branch_insns: int
    asm_snippet: str


_BRANCH_RE = re.compile(r"\b(j[a-z]{1,4}|call|ret|cmov[a-z]{1,3})\b", re.IGNORECASE)
_XMM_RE = re.compile(r"\bxmm\d+\b", re.IGNORECASE)
_YMM_RE = re.compile(r"\bymm\d+\b", re.IGNORECASE)
_ZMM_RE = re.compile(r"\bzmm\d+\b", re.IGNORECASE)


def compile_and_analyze(
    c_source_path: Path,
    build_dir: Path,
    candidate_id: str,
    symbol_name: str = "approx_match_kernel",
    extra_release_flags: list[str] | None = None,
) -> BuildArtifacts:
    """Compile candidate into Release (-O3 -march=native) and UBSan DLLs, plus ASM telemetry."""
    build_dir.mkdir(parents=True, exist_ok=True)
    release_dll = build_dir / f"{candidate_id}_rel.dll"
    ubsan_dll = build_dir / f"{candidate_id}_ub.dll"

    # 1. Release build with Clang vectorization remarks
    rel_cmd = [
        "clang",
        "-shared",
        "-O3",
        "-march=native",
        *(extra_release_flags or []),
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Rpass=loop-vectorize",
        "-Rpass-missed=loop-vectorize",
        str(c_source_path),
        "-o",
        str(release_dll),
        "-lm",
    ]
    rel_proc = subprocess.run(
        rel_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        creationflags=_LOW_PRIO_FLAGS,
    )
    combined_rel = (rel_proc.stdout or "") + "\n" + (rel_proc.stderr or "")

    if rel_proc.returncode != 0 or not release_dll.exists():
        return BuildArtifacts(
            compiled=False,
            release_dll=None,
            ubsan_dll=None,
            compile_error=combined_rel.strip()[:2500],
            rpass_vectorized=[],
            rpass_missed=[],
            asm_total_insns=0,
            asm_xmm_insns=0,
            asm_ymm_insns=0,
            asm_zmm_insns=0,
            asm_branch_insns=0,
            asm_snippet="",
        )

    rpass_vec: list[str] = []
    rpass_missed: list[str] = []
    for line in combined_rel.splitlines():
        if "[-Rpass=loop-vectorize]" in line:
            rpass_vec.append(line.strip())
        elif "[-Rpass-missed=loop-vectorize]" in line:
            rpass_missed.append(line.strip())

    # 2. UBSan build (-fsanitize=undefined -fno-sanitize-recover=all)
    ub_cmd = [
        "clang",
        "-shared",
        "-O1",
        "-g",
        "-march=native",
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
        str(c_source_path),
        "-o",
        str(ubsan_dll),
        "-lm",
    ]
    ub_proc = subprocess.run(
        ub_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        creationflags=_LOW_PRIO_FLAGS,
    )
    if ub_proc.returncode != 0 or not ubsan_dll.exists():
        # Fall back cleanly if UBSan compile fails (record as compile error)
        return BuildArtifacts(
            compiled=False,
            release_dll=release_dll,
            ubsan_dll=None,
            compile_error="UBSan build failed:\n" + ((ub_proc.stdout or "") + "\n" + (ub_proc.stderr or "")).strip()[:2000],
            rpass_vectorized=rpass_vec,
            rpass_missed=rpass_missed,
            asm_total_insns=0,
            asm_xmm_insns=0,
            asm_ymm_insns=0,
            asm_zmm_insns=0,
            asm_branch_insns=0,
            asm_snippet="",
        )

    # 3. Disassemble target symbol via llvm-objdump (Intel syntax for readability)
    asm_insns, xmm, ymm, zmm, br, snippet = _disassemble_symbol(release_dll, symbol_name)

    return BuildArtifacts(
        compiled=True,
        release_dll=release_dll,
        ubsan_dll=ubsan_dll,
        compile_error="",
        rpass_vectorized=rpass_vec[:10],
        rpass_missed=rpass_missed[:10],
        asm_total_insns=asm_insns,
        asm_xmm_insns=xmm,
        asm_ymm_insns=ymm,
        asm_zmm_insns=zmm,
        asm_branch_insns=br,
        asm_snippet=snippet,
    )


def _disassemble_symbol(dll_path: Path, symbol_name: str) -> tuple[int, int, int, int, int, str]:
    try:
        proc = subprocess.run(
            ["llvm-objdump", "-d", "--x86-asm-syntax=intel", "--no-show-raw-insn", str(dll_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_LOW_PRIO_FLAGS,
        )
        if proc.returncode != 0:
            return 0, 0, 0, 0, 0, ""
    except Exception:
        return 0, 0, 0, 0, 0, ""

    lines = proc.stdout.splitlines()
    # Collect instructions across the exported symbol AND any local helper symbols in .text
    # (in case Clang doesn't inline a helper). We focus specifically on <symbol_name> first.
    sym_header = f"<{symbol_name}>:"
    in_sym = False
    sym_insns: list[str] = []
    for line in lines:
        if sym_header in line:
            in_sym = True
            continue
        if in_sym:
            if not line.strip():
                break
            if re.match(r"^[0-9a-fA-F]+\s+<[^>]+>:", line):
                break
            if "\t" in line:
                sym_insns.append(line.strip())

    total = len(sym_insns)
    xmm = sum(1 for l in sym_insns if _XMM_RE.search(l))
    ymm = sum(1 for l in sym_insns if _YMM_RE.search(l))
    zmm = sum(1 for l in sym_insns if _ZMM_RE.search(l))
    branches = sum(1 for l in sym_insns if _BRANCH_RE.search(l))
    snippet = "\n".join(sym_insns[:70])
    if total > 70:
        snippet += f"\n... ({total - 70} more instructions omitted)"
    return total, xmm, ymm, zmm, branches, snippet
