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


_BRANCH_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?(?:(?:bnd|notrack|rep(?:ne|nz|e|z)?|data16|rex64)\s+)*"
    r"(j[a-z]{1,4}|l?callq?|l?ret[qf]?|loop(?:ne|nz|e|z)?)\b",
    re.IGNORECASE,
)
_XMM_RE = re.compile(r"\bxmm\d+\b", re.IGNORECASE)
_YMM_RE = re.compile(r"\bymm\d+\b", re.IGNORECASE)
_ZMM_RE = re.compile(r"\bzmm\d+\b", re.IGNORECASE)
_NM_WRITABLE_RE = re.compile(r"^(?:[0-9a-fA-F]+\s+)?([bBdDcCsSgGuvV])\s+(.+)$")
_NM_SECTION_HEADERS = frozenset({".bss", ".data", ".sdata", ".sbss", ".tdata", ".tbss"})
_COVERAGE_PREFIXES = ("__covrec_", "__profc_", "__profd_")
_COVERAGE_SECTIONS = frozenset({".lprfc", ".lprfd", ".lcovmap", "__llvm_prf_cnts", "__llvm_prf_data", "__llvm_covrec"})


def _find_nonempty_writable_sections(readobj_stdout: str) -> list[str]:
    """Parse `llvm-readobj --sections` text output for non-empty COFF/ELF writable sections."""
    found: list[str] = []
    for blk in readobj_stdout.split("Section {")[1:]:
        is_coff_rw = (
            "IMAGE_SCN_MEM_WRITE" in blk
            and "IMAGE_SCN_MEM_DISCARDABLE" not in blk
            and "IMAGE_SCN_LNK_INFO" not in blk
            and "IMAGE_SCN_LNK_REMOVE" not in blk
        )
        is_elf_rw = "SHF_WRITE" in blk
        if not (is_coff_rw or is_elf_rw):
            continue
        name_m = re.search(r"Name:\s+(\S+)", blk)
        sec_name = name_m.group(1) if name_m else "<unnamed>"
        if sec_name in _COVERAGE_SECTIONS or sec_name.startswith(".debug"):
            continue
        sizes = [
            int(m.group(1), 0)
            for m in re.finditer(r"\b(?:RawDataSize|VirtualSize|Size):\s+(0x[0-9a-fA-F]+|\d+)", blk)
        ]
        sec_size = max(sizes, default=0)
        if sec_size > 0:
            found.append(f"{sec_name}({sec_size}B)")
    return found


def find_writable_globals(
    obj_path: Path,
    *,
    nm_executable: str = "llvm-nm",
    readobj_executable: str | None = "llvm-readobj",
) -> list[str]:
    """Inspect a compiled `.o` object via `llvm-nm` (+ `llvm-readobj --sections`) for mutable global/static state.

    Fail-closed: raises `RuntimeError` if `obj_path` is missing or if `llvm-nm` / `llvm-readobj`
    fails to execute, times out, or returns a non-zero exit code.
    """
    if not obj_path.is_file():
        raise RuntimeError(f"Object file not found for llvm-nm global-state inspection: {obj_path}")
    try:
        proc = subprocess.run(
            [nm_executable, "--no-sort", str(obj_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"llvm-nm failed to inspect {obj_path} (fail-closed reentrancy check): {type(exc).__name__}: {exc}"
        ) from exc

    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[:500]
        raise RuntimeError(
            f"llvm-nm exited with status {proc.returncode} on {obj_path} (fail-closed reentrancy check): {detail}"
        )

    bad: list[str] = []
    for raw in proc.stdout.splitlines():
        m = _NM_WRITABLE_RE.match(raw.strip())
        if not m:
            continue
        sym = m.group(2).strip()
        if sym in _NM_SECTION_HEADERS or sym.startswith(_COVERAGE_PREFIXES):
            continue
        bad.append(sym)

    if readobj_executable:
        try:
            ro_proc = subprocess.run(
                [readobj_executable, "--sections", str(obj_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=_LOW_PRIO_FLAGS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                f"llvm-readobj failed to inspect {obj_path} (fail-closed reentrancy check): {type(exc).__name__}: {exc}"
            ) from exc
        if ro_proc.returncode != 0:
            detail = ((ro_proc.stderr or "") + "\n" + (ro_proc.stdout or "")).strip()[:500]
            raise RuntimeError(
                f"llvm-readobj exited with status {ro_proc.returncode} on {obj_path} (fail-closed reentrancy check): {detail}"
            )
        if not bad:
            for sec_desc in _find_nonempty_writable_sections(ro_proc.stdout):
                bad.append(f"<writable_section:{sec_desc}>")

    return bad


def compile_and_analyze(
    c_source_path: Path,
    build_dir: Path,
    candidate_id: str,
    symbol_name: str = "approx_match_kernel",
    extra_release_flags: list[str] | None = None,
) -> BuildArtifacts:
    """Compile candidate into Release (-O3 -march=native) and UBSan DLLs, plus ASM & reentrancy telemetry."""
    build_dir.mkdir(parents=True, exist_ok=True)
    release_obj = build_dir / f"{candidate_id}_rel.o"
    release_dll = build_dir / f"{candidate_id}_rel.dll"
    ubsan_dll = build_dir / f"{candidate_id}_ub.dll"

    # 1a. Compile Release object (.o) with Clang vectorization remarks & check for forbidden mutable globals
    obj_cmd = [
        "clang",
        "-c",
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
        str(release_obj),
    ]
    try:
        obj_proc = subprocess.run(
            obj_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return BuildArtifacts(
            compiled=False,
            release_dll=None,
            ubsan_dll=None,
            compile_error=f"Release object compile failed ({type(exc).__name__}): {exc}",
            rpass_vectorized=[],
            rpass_missed=[],
            asm_total_insns=0,
            asm_xmm_insns=0,
            asm_ymm_insns=0,
            asm_zmm_insns=0,
            asm_branch_insns=0,
            asm_snippet="",
        )
    combined_rel = (obj_proc.stdout or "") + "\n" + (obj_proc.stderr or "")

    if obj_proc.returncode != 0 or not release_obj.exists():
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

    try:
        bad_globals = find_writable_globals(release_obj)
    except RuntimeError as exc:
        return BuildArtifacts(
            compiled=False,
            release_dll=None,
            ubsan_dll=None,
            compile_error=f"Global-state reentrancy inspection failed (fail-closed): {exc}",
            rpass_vectorized=[],
            rpass_missed=[],
            asm_total_insns=0,
            asm_xmm_insns=0,
            asm_ymm_insns=0,
            asm_zmm_insns=0,
            asm_branch_insns=0,
            asm_snippet="",
        )
    if bad_globals:
        return BuildArtifacts(
            compiled=False,
            release_dll=None,
            ubsan_dll=None,
            compile_error=(
                "Non-reentrant mutable global/static state is forbidden (.bss/.data/.common/.sdata/.sbss symbols found: "
                + ", ".join(bad_globals)
                + "). Every kernel MUST be 100% thread-safe and reentrant across concurrent callers: "
                "use 64-byte-aligned stack buffers (<= 192 KB) with malloc/free fallback for larger sizes, "
                "or mark read-only constant tables `static const`."
            ),
            rpass_vectorized=[],
            rpass_missed=[],
            asm_total_insns=0,
            asm_xmm_insns=0,
            asm_ymm_insns=0,
            asm_zmm_insns=0,
            asm_branch_insns=0,
            asm_snippet="",
        )

    # 1b. Link Release DLL
    rel_cmd = [
        "clang",
        "-shared",
        str(release_obj),
        "-o",
        str(release_dll),
        "-lm",
    ]
    try:
        rel_proc = subprocess.run(
            rel_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return BuildArtifacts(
            compiled=False,
            release_dll=None,
            ubsan_dll=None,
            compile_error=f"Release DLL link failed ({type(exc).__name__}): {exc}",
            rpass_vectorized=[],
            rpass_missed=[],
            asm_total_insns=0,
            asm_xmm_insns=0,
            asm_ymm_insns=0,
            asm_zmm_insns=0,
            asm_branch_insns=0,
            asm_snippet="",
        )
    if rel_proc.returncode != 0 or not release_dll.exists():
        link_err = ((rel_proc.stdout or "") + "\n" + (rel_proc.stderr or "")).strip()
        return BuildArtifacts(
            compiled=False,
            release_dll=None,
            ubsan_dll=None,
            compile_error=(combined_rel + "\n" + link_err).strip()[:2500],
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

    # 2. UBSan build (-fsanitize=undefined -fno-sanitize-recover=all, with Release math/profile flag parity)
    ub_cmd = [
        "clang",
        "-shared",
        "-O1",
        "-g",
        "-march=native",
        *(extra_release_flags or []),
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
        str(c_source_path),
        "-o",
        str(ubsan_dll),
        "-lm",
    ]
    try:
        ub_proc = subprocess.run(
            ub_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return BuildArtifacts(
            compiled=False,
            release_dll=release_dll,
            ubsan_dll=None,
            compile_error=f"UBSan build failed ({type(exc).__name__}): {exc}",
            rpass_vectorized=rpass_vec,
            rpass_missed=rpass_missed,
            asm_total_insns=0,
            asm_xmm_insns=0,
            asm_ymm_insns=0,
            asm_zmm_insns=0,
            asm_branch_insns=0,
            asm_snippet="",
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
