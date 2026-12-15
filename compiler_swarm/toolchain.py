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
_BACKEDGE_JMP_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(?:(?:bnd|notrack)\s+)*(j[a-z]{1,4}|loop(?:ne|nz|e|z)?)\s+(?:0x)?([0-9a-fA-F]+)\b",
    re.IGNORECASE,
)
_INSN_ADDR_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+")
_FMA_INSN_RE = re.compile(r"\bvf(?:n?madd|n?msub)[0-9a-z]*\b|\bfmla\b", re.IGNORECASE)
_XMM_RE = re.compile(r"\bxmm\d+\b", re.IGNORECASE)
_YMM_RE = re.compile(r"\bymm\d+\b", re.IGNORECASE)
_ZMM_RE = re.compile(r"\bzmm\d+\b", re.IGNORECASE)
_NM_WRITABLE_RE = re.compile(r"^(?:[0-9a-fA-F]+\s+)?([bBdDcCsSgGuvV])\s+(.+)$")
_MACHO_NM_WRITABLE_RE = re.compile(
    r"^(?:[0-9a-fA-F]+\s+)?(?:\(__DATA,(?!__const\b)[A-Za-z0-9_]+\)|\(common\))\s+(?:.*?\s+)?(\S+)$"
)
_NM_SECTION_HEADERS = frozenset({".bss", ".data", ".sdata", ".sbss", ".tdata", ".tbss"})
_COVERAGE_PREFIXES = ("__covrec_", "__profc_", "__profd_", "___covrec_", "___profc_", "___profd_")
_COVERAGE_SECTIONS = frozenset({".lprfc", ".lprfd", ".lcovmap", "__llvm_prf_cnts", "__llvm_prf_data", "__llvm_covrec"})
_MACHO_MAGICS = frozenset(
    {
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    }
)


def _is_macho_binary(obj_path: Path) -> bool:
    """Detect Mach-O `.o`/`.dylib` or `!<arch>` static archive containing Mach-O objects."""
    try:
        with obj_path.open("rb") as f:
            head = f.read(4096)
            if len(head) < 4:
                return False
            if head[:4] in _MACHO_MAGICS:
                return True
            if not head.startswith(b"!<arch>\n"):
                return False

            def _read_at(off: int, n: int) -> bytes:
                if off + n <= len(head):
                    return head[off : off + n]
                f.seek(off)
                return f.read(n)

            offset = 8
            for _ in range(32):
                if offset % 2 == 1:
                    offset += 1
                hdr = _read_at(offset, 60)
                if len(hdr) < 60 or hdr[58:60] != b"`\n":
                    return False
                raw_name = hdr[0:16].rstrip(b" ")
                try:
                    member_size = int(hdr[48:58].strip())
                except ValueError:
                    return False
                if member_size < 0:
                    return False

                payload_off = offset + 60
                payload_len = member_size
                member_name = raw_name

                if raw_name.startswith(b"#1/"):
                    try:
                        ext_len = int(raw_name[3:])
                    except ValueError:
                        return False
                    if ext_len < 0 or ext_len > member_size or ext_len > 4096:
                        return False
                    ext_bytes = _read_at(payload_off, ext_len)
                    if len(ext_bytes) < ext_len:
                        return False
                    member_name = ext_bytes.rstrip(b"\x00 ")
                    payload_off += ext_len
                    payload_len -= ext_len

                next_offset = offset + 60 + member_size
                if member_name in (b"/", b"//", b"/SYM64/") or member_name.startswith(b"__.SYMDEF"):
                    offset = next_offset
                    continue

                if payload_len < 4:
                    offset = next_offset
                    continue
                magic = _read_at(payload_off, 4)
                return len(magic) == 4 and magic in _MACHO_MAGICS
    except OSError:
        return False
    return False


def _host_pic_flags() -> list[str]:
    # On non-Windows POSIX hosts, `-fPIC` is required for shared objects and `-fdeclspec`
    # allows candidate C sources that still carry `__declspec(dllexport)` / `__declspec(align(...))`
    # during search-time evaluation without errors (portable static export strips raw `dllexport`).
    return [] if sys.platform == "win32" else ["-fPIC", "-fdeclspec", "-Wno-ignored-attributes"]


def _host_ubsan_flags() -> list[str]:
    if sys.platform.startswith("linux"):
        # Linux ELF shared objects loaded via ctypes.CDLL into a non-UBSan python3 host
        # cannot resolve static `__ubsan_handle_*` symbols; `-fsanitize-trap=undefined` keeps
        # 100% of UB checks active via immediate hardware traps with zero external runtime symbols.
        return ["-fsanitize=undefined", "-fsanitize-trap=undefined"]
    return ["-fsanitize=undefined", "-fno-sanitize-recover=all"]


_CACHED_CLANG_TRIPLE: str | None = None


def _host_math_libs() -> list[str]:
    global _CACHED_CLANG_TRIPLE
    if _CACHED_CLANG_TRIPLE is None:
        try:
            proc = subprocess.run(
                ["clang", "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=_LOW_PRIO_FLAGS,
            )
            triple = ""
            for ln in (proc.stdout or "").splitlines():
                if ln.strip().lower().startswith("target:"):
                    triple = ln.split(":", 1)[1].strip().lower()
                    break
            _CACHED_CLANG_TRIPLE = triple
        except (OSError, subprocess.SubprocessError):
            _CACHED_CLANG_TRIPLE = ""
    return [] if "msvc" in _CACHED_CLANG_TRIPLE else ["-lm"]


def _find_nonempty_writable_sections(
    readobj_stdout: str,
    *,
    allow_coverage_sections: bool = False,
) -> list[str]:
    """Parse `llvm-readobj --sections` text output for non-empty COFF/ELF/Mach-O writable sections."""
    found: list[str] = []
    for blk in readobj_stdout.split("Section {")[1:]:
        is_coff_rw = (
            "IMAGE_SCN_MEM_WRITE" in blk
            and "IMAGE_SCN_MEM_DISCARDABLE" not in blk
            and "IMAGE_SCN_LNK_INFO" not in blk
            and "IMAGE_SCN_LNK_REMOVE" not in blk
        )
        is_elf_rw = "SHF_WRITE" in blk
        is_macho_rw = bool(
            re.search(r"Segment:\s+__DATA\b", blk)
            and not re.search(r"Segment:\s+__DATA_CONST\b", blk)
            and not re.search(r"Name:\s+__(?:const|cfstring|objc_)", blk)
        )
        if not (is_coff_rw or is_elf_rw or is_macho_rw):
            continue
        name_m = re.search(r"Name:\s+(\S+)", blk)
        sec_name = name_m.group(1) if name_m else "<unnamed>"
        if allow_coverage_sections and sec_name in _COVERAGE_SECTIONS:
            continue
        if sec_name.startswith(".debug") and "SHF_ALLOC" not in blk:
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
    allow_coverage_sections: bool = False,
) -> list[str]:
    """Inspect a compiled `.o` object via `llvm-nm` (+ `llvm-readobj --sections`) for mutable global/static state.

    Fail-closed: raises `RuntimeError` if `obj_path` is missing or if `llvm-nm` / `llvm-readobj`
    fails to execute, times out, or returns a non-zero exit code.
    """
    if not obj_path.is_file():
        raise RuntimeError(f"Object file not found for llvm-nm global-state inspection: {obj_path}")
    is_macho = _is_macho_binary(obj_path)
    nm_cmd = [nm_executable, "-m", "--no-sort", str(obj_path)] if is_macho else [nm_executable, "--no-sort", str(obj_path)]
    try:
        proc = subprocess.run(
            nm_cmd,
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
    if is_macho:
        for raw in proc.stdout.splitlines():
            mm = _MACHO_NM_WRITABLE_RE.match(raw.strip())
            if not mm:
                continue
            sym = mm.group(1).strip()
            if sym == "ltmp0" or sym.startswith(("ltmp", "Ltmp")):
                continue
            if allow_coverage_sections and sym.startswith(_COVERAGE_PREFIXES):
                continue
            bad.append(sym)
    else:
        for raw in proc.stdout.splitlines():
            m = _NM_WRITABLE_RE.match(raw.strip())
            if not m:
                continue
            sym = m.group(2).strip()
            if sym in _NM_SECTION_HEADERS:
                continue
            if allow_coverage_sections and sym.startswith(_COVERAGE_PREFIXES):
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
        for sec_desc in _find_nonempty_writable_sections(
            ro_proc.stdout,
            allow_coverage_sections=allow_coverage_sections,
        ):
            sec_tag = f"<writable_section:{sec_desc}>"
            if sec_tag not in bad:
                bad.append(sec_tag)

    return bad


def _resolve_search_isa_flags(target_isa: str) -> list[str]:
    """Resolve ISA flags for search-time candidate evaluation without leaking non-portable post-v4 instructions."""
    if target_isa == "native":
        return ["-march=native"]
    from .portability import default_tiers_for_arch, detect_host_arch_family, get_tier_spec

    arch = detect_host_arch_family()
    if target_isa in ("generic", "x86-64-v3", "x86-64-v4"):
        return list(get_tier_spec(target_isa, arch).clang_flags)
    # "auto": pick highest standard portable ISA tier supported by host CPU (never unguarded post-v4 Tiger Lake extensions)
    if arch == "x86_64":
        # Probe whether host executes x86-64-v4 or x86-64-v3 safely via compiler/host capabilities; default `-march=native` only if needed
        # Actually check CPU features via our lightweight host check if cached, or use x86-64-v4 / x86-64-v3 based on host support!
        tier_lvl = _detect_local_x86_tier_cached()
        if tier_lvl >= 4:
            return list(get_tier_spec("x86-64-v4", arch).clang_flags)
        if tier_lvl >= 3:
            return list(get_tier_spec("x86-64-v3", arch).clang_flags)
        return list(get_tier_spec("generic", arch).clang_flags)
    tiers = default_tiers_for_arch(arch)
    return list(tiers[-1].clang_flags)


_CACHED_LOCAL_X86_TIER: int | None = None


def _detect_local_x86_tier_cached() -> int:
    global _CACHED_LOCAL_X86_TIER
    if _CACHED_LOCAL_X86_TIER is not None:
        return _CACHED_LOCAL_X86_TIER
    try:
        proc = subprocess.run(
            ["clang", "-O0", "-march=native", "-dM", "-E", "-x", "c", "-"],
            input="",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=_LOW_PRIO_FLAGS,
        )
        defs = proc.stdout or ""
        has_v4 = all(
            f"#define {m} 1" in defs
            for m in ("__AVX512F__", "__AVX512BW__", "__AVX512CD__", "__AVX512DQ__", "__AVX512VL__")
        )
        if has_v4:
            _CACHED_LOCAL_X86_TIER = 4
            return 4
        has_v3 = all(f"#define {m} 1" in defs for m in ("__AVX2__", "__FMA__", "__BMI__", "__BMI2__"))
        if has_v3:
            _CACHED_LOCAL_X86_TIER = 3
            return 3
    except (OSError, subprocess.SubprocessError):
        pass
    _CACHED_LOCAL_X86_TIER = 1
    return 1


def compile_and_analyze(
    c_source_path: Path,
    build_dir: Path,
    candidate_id: str,
    symbol_name: str = "approx_match_kernel",
    extra_release_flags: list[str] | None = None,
    target_isa: str = "auto",
) -> BuildArtifacts:
    """Compile candidate into Release (-O3 + standard portable ISA tier) and UBSan DLLs, plus hot-loop ASM & reentrancy telemetry."""
    build_dir.mkdir(parents=True, exist_ok=True)
    release_obj = build_dir / f"{candidate_id}_rel.o"
    release_dll = build_dir / f"{candidate_id}_rel.dll"
    ubsan_dll = build_dir / f"{candidate_id}_ub.dll"
    isa_flags = _resolve_search_isa_flags(target_isa)

    # 1a. Compile Release object (.o) with Clang vectorization remarks & check for forbidden mutable globals
    pic_flags = _host_pic_flags()
    math_libs = _host_math_libs()
    obj_cmd = [
        "clang",
        "-c",
        "-O3",
        *pic_flags,
        *isa_flags,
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
        *math_libs,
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

    # 2. UBSan build (with Release ISA & math/profile flag parity)
    ub_flags = _host_ubsan_flags()
    ub_cmd = [
        "clang",
        "-shared",
        "-O1",
        "-g",
        *pic_flags,
        *isa_flags,
        *(extra_release_flags or []),
        *ub_flags,
        str(c_source_path),
        "-o",
        str(ubsan_dll),
        *math_libs,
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


def _score_asm_line(line: str) -> int:
    s = 0
    if _ZMM_RE.search(line):
        s += 4
    elif _YMM_RE.search(line):
        s += 3
    elif _XMM_RE.search(line):
        s += 1
    if _FMA_INSN_RE.search(line):
        s += 3
    return s


def _extract_hot_asm_snippet(sym_insns: list[str], max_lines: int = 38) -> str:
    """Extract highest-SIMD-density inner backward-branch loop(s) instead of 70 lines of function prologue."""
    total = len(sym_insns)
    if total == 0:
        return ""
    if total <= max_lines:
        return "\n".join(sym_insns)

    addr_to_idx: dict[int, int] = {}
    for idx, ln in enumerate(sym_insns):
        m = _INSN_ADDR_RE.match(ln)
        if m:
            addr_to_idx[int(m.group(1), 16)] = idx

    loops: list[tuple[float, int, int]] = []  # (score, start_idx, end_idx)
    for end_idx, ln in enumerate(sym_insns):
        bm = _BACKEDGE_JMP_RE.match(ln)
        if not bm:
            continue
        cur_addr = int(bm.group(1), 16)
        tgt_addr = int(bm.group(3), 16)
        if tgt_addr >= cur_addr or tgt_addr not in addr_to_idx:
            continue
        start_idx = addr_to_idx[tgt_addr]
        span = end_idx - start_idx + 1
        if 2 <= span <= 96:
            simd_score = sum(_score_asm_line(sym_insns[k]) for k in range(start_idx, end_idx + 1))
            # Favor dense inner loops over outer wrapper loops
            density = (simd_score + 2.0) / (span ** 0.35)
            loops.append((density, start_idx, end_idx))

    if loops:
        loops.sort(key=lambda x: -x[0])
        chosen: list[tuple[int, int]] = []
        used_lines = 0
        for _, s_i, e_i in loops:
            if any(not (e_i < cs or s_i > ce) for cs, ce in chosen):
                continue
            win_len = min(e_i - s_i + 1, max_lines - used_lines)
            if win_len < 4:
                continue
            chosen.append((s_i, s_i + win_len - 1))
            used_lines += win_len + 1
            if used_lines >= max_lines or len(chosen) >= 2:
                break
        if chosen:
            chosen.sort()
            out_parts: list[str] = []
            for s_i, e_i in chosen:
                out_parts.append(f"; [Hot inner loop insns #{s_i + 1}..#{e_i + 1} of {total}]")
                out_parts.extend(sym_insns[s_i : e_i + 1])
            return "\n".join(out_parts)

    # Fallback: highest SIMD-density sliding window of length `win`
    win = min(max_lines, total)
    best_start = 0
    cur_score = sum(_score_asm_line(sym_insns[k]) for k in range(win))
    best_score = cur_score
    for i in range(1, total - win + 1):
        cur_score += _score_asm_line(sym_insns[i + win - 1]) - _score_asm_line(sym_insns[i - 1])
        if cur_score > best_score:
            best_score = cur_score
            best_start = i
    header = f"; [Densest ASM window insns #{best_start + 1}..#{best_start + win} of {total}]"
    return header + "\n" + "\n".join(sym_insns[best_start : best_start + win])


def _disassemble_symbol(dll_path: Path, symbol_name: str) -> tuple[int, int, int, int, int, str]:
    from .portability import detect_host_arch_family

    cmd = ["llvm-objdump", "-d", "--no-show-raw-insn", str(dll_path)]
    if detect_host_arch_family() == "x86_64":
        cmd.insert(2, "--x86-asm-syntax=intel")
    try:
        proc = subprocess.run(
            cmd,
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
    # Match both COFF/ELF `<symbol_name>:` and Mach-O `_<symbol_name>:`
    sym_headers = (f"<{symbol_name}>:", f"<_{symbol_name}>:")
    in_sym = False
    sym_insns: list[str] = []
    for line in lines:
        if any(h in line for h in sym_headers):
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
    snippet = _extract_hot_asm_snippet(sym_insns, max_lines=38)
    return total, xmm, ymm, zmm, branches, snippet
