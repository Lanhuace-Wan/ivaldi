"""Clang/LLVM Compilation, Optimization Remark Parsing, and Disassembly Telemetry."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0


@dataclass(frozen=True)
class TargetToolchain:
    """Resolved LLVM/Clang compilation & binary inspection toolchain for host or cross-compilation targets."""

    target_triple: str | None
    arch_family: str
    is_windows: bool
    is_android: bool
    is_macos: bool
    clang_exe: str = "clang"
    clangxx_exe: str = "clang++"
    ar_exe: str = "llvm-ar"
    nm_exe: str = "llvm-nm"
    objdump_exe: str = "llvm-objdump"
    readobj_exe: str = "llvm-readobj"
    ndk_root: Path | None = None

    def target_clang_args(self) -> list[str]:
        return [f"--target={self.target_triple}"] if self.target_triple else []

    def is_host_compatible(self) -> bool:
        if self.target_triple is None:
            return True
        if self.is_android:
            return False
        host_m = platform.machine().lower()
        host_arch = "x86_64" if host_m in ("x86_64", "amd64", "x64") else ("aarch64" if host_m in ("aarch64", "arm64") else host_m)
        if self.arch_family != host_arch:
            return False
        if self.is_windows != (sys.platform == "win32"):
            return False
        if self.is_macos != (sys.platform == "darwin"):
            return False
        return True


def parse_arch_family_from_triple(target_triple: str) -> str:
    """Normalize the architecture component of an LLVM target triple (e.g. `aarch64-linux-android23` -> `aarch64`)."""
    head = target_triple.strip().split("-", 1)[0].lower()
    if head in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if head in ("aarch64", "arm64", "arm64e", "aarch64_be"):
        return "aarch64"
    if head.startswith(("armv7", "thumbv7")) or head == "arm":
        return "armv7"
    if head in ("i386", "i486", "i586", "i686", "x86"):
        return "x86"
    return head or "any"


def is_windows_triple(target_triple: str | None) -> bool:
    if target_triple is None:
        return sys.platform == "win32"
    low = target_triple.strip().lower()
    return any(tok in low for tok in ("-windows", "-mingw", "-win32", "-cygwin", "msvc"))


def is_android_triple(target_triple: str | None) -> bool:
    if target_triple is None:
        return False
    return "android" in target_triple.strip().lower()


def is_macos_triple(target_triple: str | None) -> bool:
    if target_triple is None:
        return sys.platform == "darwin"
    low = target_triple.strip().lower()
    return any(tok in low for tok in ("darwin", "macos", "macosx"))


def _ndk_host_tag_candidates() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("windows-x86_64",)
    if sys.platform == "darwin":
        return ("darwin-x86_64", "darwin-arm64")
    if platform.machine().lower() in ("aarch64", "arm64"):
        return ("linux-aarch64", "linux-x86_64")
    return ("linux-x86_64", "linux-aarch64")


def _ndk_llvm_bin_dir(ndk_root: Path) -> Path | None:
    prebuilt = ndk_root / "toolchains" / "llvm" / "prebuilt"
    if not prebuilt.is_dir():
        return None
    exe_sfx = ".exe" if sys.platform == "win32" else ""
    for tag in _ndk_host_tag_candidates():
        cand = prebuilt / tag / "bin"
        if (cand / f"clang{exe_sfx}").is_file():
            return cand
    for child in sorted(prebuilt.iterdir()):
        cand = child / "bin"
        if (cand / f"clang{exe_sfx}").is_file():
            return cand
    return None


def _version_sort_key(name: str) -> tuple[int, ...]:
    nums = [int(tok) for tok in re.findall(r"\d+", name)]
    return tuple(nums) if nums else (0,)


def _ndk_sort_key(ndk_dir: Path) -> tuple[int, ...]:
    props = ndk_dir / "source.properties"
    if props.is_file():
        try:
            for ln in props.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip().startswith("Pkg.Revision"):
                    _, _, rev = ln.partition("=")
                    nums = [int(tok) for tok in re.findall(r"\d+", rev)]
                    if nums:
                        return tuple(nums)
        except OSError:
            pass
    return _version_sort_key(ndk_dir.name)


def discover_ndk_root(ndk_root: Path | str | None = None) -> Path:
    """Locate an Android NDK installation containing an LLVM prebuilt `bin/clang(.exe)` directory.

    Fail-closed when an explicit `ndk_root` or NDK env var (`ANDROID_NDK_HOME`/`ANDROID_NDK_ROOT`/`NDK_HOME`)
    is set to an invalid path (never silently falls back to a different NDK).
    """
    if ndk_root is not None:
        raw = str(ndk_root).strip()
        if not raw:
            raise ValueError("Explicit `ndk_root` must be a non-empty directory path")
        p = Path(raw).resolve()
        if _ndk_llvm_bin_dir(p) is None:
            raise FileNotFoundError(
                f"Explicit Android NDK root `{p}` does not contain `toolchains/llvm/prebuilt/<host>/bin/clang`"
            )
        return p

    for env_var in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "NDK_HOME"):
        val = os.environ.get(env_var, "").strip()
        if val:
            p = Path(val).resolve()
            if _ndk_llvm_bin_dir(p) is None:
                raise FileNotFoundError(
                    f"Environment variable `{env_var}={val}` points to an invalid Android NDK root "
                    f"(missing `toolchains/llvm/prebuilt/<host>/bin/clang`)"
                )
            return p

    sdk_roots: list[Path] = []
    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        val = os.environ.get(env_var, "").strip()
        if val:
            sdk_roots.append(Path(val))
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            sdk_roots.append(Path(local_app) / "Android")
            sdk_roots.append(Path(local_app) / "Android" / "Sdk")
    else:
        home = Path.home()
        sdk_roots.extend([home / "Android" / "Sdk", home / "Library" / "Android" / "sdk"])

    candidates: list[Path] = []
    for base in sdk_roots:
        ndk_parent = base / "ndk"
        if ndk_parent.is_dir():
            for child in ndk_parent.iterdir():
                if child.is_dir() and _ndk_llvm_bin_dir(child) is not None:
                    candidates.append(child.resolve())
        bundle = base / "ndk-bundle"
        if bundle.is_dir() and _ndk_llvm_bin_dir(bundle) is not None:
            candidates.append(bundle.resolve())

    if candidates:
        candidates.sort(key=_ndk_sort_key, reverse=True)
        return candidates[0]

    raise FileNotFoundError(
        "Android NDK not found. Pass `ndk_root` explicitly or set `ANDROID_NDK_HOME` / `ANDROID_NDK_ROOT`."
    )


def resolve_toolchain(
    *,
    target_triple: str | None = None,
    ndk_root: Path | str | None = None,
) -> TargetToolchain:
    """Resolve compiler and LLVM binary utilities for host or explicit cross-compilation targets."""
    if target_triple is not None:
        target_triple = target_triple.strip()
        if not target_triple:
            raise ValueError("`target_triple` must be non-empty when provided")

    if target_triple is None and ndk_root is None:
        m = platform.machine().lower()
        arch = "x86_64" if m in ("x86_64", "amd64", "x64") else ("aarch64" if m in ("aarch64", "arm64") else (m or "any"))
        return TargetToolchain(
            target_triple=None,
            arch_family=arch,
            is_windows=(sys.platform == "win32"),
            is_android=False,
            is_macos=(sys.platform == "darwin"),
        )

    if target_triple is None and ndk_root is not None:
        raise ValueError("`target_triple` is required when `ndk_root` is specified (e.g. `aarch64-linux-android23`)")

    assert target_triple is not None
    arch = parse_arch_family_from_triple(target_triple)
    is_win = is_windows_triple(target_triple)
    is_and = is_android_triple(target_triple)
    is_mac = is_macos_triple(target_triple)

    if is_and or ndk_root is not None:
        ndk_p = discover_ndk_root(ndk_root)
        bin_dir = _ndk_llvm_bin_dir(ndk_p)
        if bin_dir is None:
            raise FileNotFoundError(f"Android NDK LLVM bin directory missing under `{ndk_p}`")
        exe_sfx = ".exe" if sys.platform == "win32" else ""
        # Always invoke `clang(.exe)` directly with `--target=<triple>`, avoiding Windows `.cmd` wrapper quoting traps.
        tools = {
            "clang": bin_dir / f"clang{exe_sfx}",
            "clang++": bin_dir / f"clang++{exe_sfx}",
            "llvm-ar": bin_dir / f"llvm-ar{exe_sfx}",
            "llvm-nm": bin_dir / f"llvm-nm{exe_sfx}",
            "llvm-objdump": bin_dir / f"llvm-objdump{exe_sfx}",
            "llvm-readobj": bin_dir / f"llvm-readobj{exe_sfx}",
        }
        missing = [str(p) for p in tools.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Android NDK LLVM toolchain incomplete; missing: {', '.join(missing)}")
        return TargetToolchain(
            target_triple=target_triple,
            arch_family=arch,
            is_windows=is_win,
            is_android=is_and,
            is_macos=is_mac,
            clang_exe=str(tools["clang"]),
            clangxx_exe=str(tools["clang++"]),
            ar_exe=str(tools["llvm-ar"]),
            nm_exe=str(tools["llvm-nm"]),
            objdump_exe=str(tools["llvm-objdump"]),
            readobj_exe=str(tools["llvm-readobj"]),
            ndk_root=ndk_p,
        )

    return TargetToolchain(
        target_triple=target_triple,
        arch_family=arch,
        is_windows=is_win,
        is_android=False,
        is_macos=is_mac,
    )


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
_ARM64_BRANCH_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?"
    r"(?:b(?:\.[a-z]{2})?|bl|blr(?:aa|ab|aaz|abz)?|br(?:aa|ab|aaz|abz)?|cbn?z|tbn?z|ret(?:aa|ab)?)\b",
    re.IGNORECASE,
)
_BACKEDGE_JMP_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(?:(?:bnd|notrack)\s+)*(j[a-z]{1,4}|loop(?:ne|nz|e|z)?)\s+(?:0x)?([0-9a-fA-F]+)\b",
    re.IGNORECASE,
)
_ARM64_BACKEDGE_JMP_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(b(?:\.[a-z]{2})?|cbn?z|tbn?z)\s+(?:[^,\n]+,\s*)*(?:0x)?([0-9a-fA-F]+)(?:\s|$)",
    re.IGNORECASE,
)
_INSN_ADDR_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+")
_FMA_INSN_RE = re.compile(r"\bvf(?:n?madd|n?msub)[0-9a-z]*\b|\b(?:fml[as]|sdot|udot|smmla|ummla)\b", re.IGNORECASE)
_XMM_RE = re.compile(r"\bxmm\d+\b", re.IGNORECASE)
_YMM_RE = re.compile(r"\bymm\d+\b", re.IGNORECASE)
_ZMM_RE = re.compile(r"\bzmm\d+\b", re.IGNORECASE)
_ARM64_ANNOTATION_RE = re.compile(r"<[^>]*>|//.*$")
_ARM64_NEON_RE = re.compile(r"\b(?:v(?:3[01]|[12]\d|\d)(?:\.\d+[bhsdq]|\.[bhsdq])?|q(?:3[01]|[12]\d|\d))\b", re.IGNORECASE)
_ARM64_SVE_RE = re.compile(r"\bz(?:3[01]|[12]\d|\d)(?:\.[bhsdq])?\b", re.IGNORECASE)


def count_asm_telemetry(insns: list[str], arch_family: str = "x86_64") -> tuple[int, int, int, int]:
    """Count `(simd_128_or_xmm, simd_256_or_ymm, simd_512_or_zmm_or_sve, branches)` for x86_64 or aarch64."""
    if arch_family == "aarch64":
        cleaned = [_ARM64_ANNOTATION_RE.sub("", ln) for ln in insns]
        neon = sum(1 for ln in cleaned if _ARM64_NEON_RE.search(ln))
        sve = sum(1 for ln in cleaned if _ARM64_SVE_RE.search(ln))
        branches = sum(1 for ln in cleaned if _ARM64_BRANCH_RE.search(ln))
        return neon, 0, sve, branches
    xmm = sum(1 for ln in insns if _XMM_RE.search(ln))
    ymm = sum(1 for ln in insns if _YMM_RE.search(ln))
    zmm = sum(1 for ln in insns if _ZMM_RE.search(ln))
    branches = sum(1 for ln in insns if _BRANCH_RE.search(ln))
    return xmm, ymm, zmm, branches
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


def _resolve_search_isa_flags(target_isa: str, arch_family: str | None = None) -> list[str]:
    """Resolve ISA flags for search-time candidate evaluation without leaking non-portable post-v4 instructions."""
    if target_isa == "native":
        return ["-march=native"]
    from .portability import default_tiers_for_arch, detect_host_arch_family, get_tier_spec

    arch = arch_family or detect_host_arch_family()
    arch_tier_names = {t.name for t in default_tiers_for_arch(arch)}
    if target_isa in arch_tier_names:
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


def _score_asm_line(line: str, arch_family: str | None = None) -> int:
    s = 0
    if arch_family == "aarch64":
        clean = _ARM64_ANNOTATION_RE.sub("", line)
        if _ARM64_SVE_RE.search(clean):
            s += 4
        elif _ARM64_NEON_RE.search(clean):
            s += 3
        if _FMA_INSN_RE.search(clean):
            s += 3
        return s

    if _ZMM_RE.search(line):
        s += 4
    elif _YMM_RE.search(line):
        s += 3
    elif _XMM_RE.search(line):
        s += 1
    else:
        clean = _ARM64_ANNOTATION_RE.sub("", line)
        if _ARM64_SVE_RE.search(clean):
            s += 4
        elif _ARM64_NEON_RE.search(clean):
            s += 3
    if _FMA_INSN_RE.search(line):
        s += 3
    return s


def _extract_hot_asm_snippet(
    sym_insns: list[str],
    max_lines: int = 38,
    *,
    arch_family: str | None = None,
) -> str:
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
        if arch_family == "aarch64":
            bm = _ARM64_BACKEDGE_JMP_RE.match(ln)
        elif arch_family == "x86_64":
            bm = _BACKEDGE_JMP_RE.match(ln)
        else:
            bm = _BACKEDGE_JMP_RE.match(ln) or _ARM64_BACKEDGE_JMP_RE.match(ln)
        if not bm:
            continue
        cur_addr = int(bm.group(1), 16)
        tgt_addr = int(bm.group(3), 16)
        if tgt_addr >= cur_addr or tgt_addr not in addr_to_idx:
            continue
        start_idx = addr_to_idx[tgt_addr]
        span = end_idx - start_idx + 1
        if 2 <= span <= 96:
            simd_score = sum(_score_asm_line(sym_insns[k], arch_family) for k in range(start_idx, end_idx + 1))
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
    cur_score = sum(_score_asm_line(sym_insns[k], arch_family) for k in range(win))
    best_score = cur_score
    for i in range(1, total - win + 1):
        cur_score += _score_asm_line(sym_insns[i + win - 1], arch_family) - _score_asm_line(sym_insns[i - 1], arch_family)
        if cur_score > best_score:
            best_score = cur_score
            best_start = i
    header = f"; [Densest ASM window insns #{best_start + 1}..#{best_start + win} of {total}]"
    return header + "\n" + "\n".join(sym_insns[best_start : best_start + win])


def _disassemble_symbol(
    dll_path: Path,
    symbol_name: str,
    *,
    objdump_executable: str = "llvm-objdump",
    arch_family: str | None = None,
) -> tuple[int, int, int, int, int, str]:
    from .portability import detect_host_arch_family

    arch = arch_family or detect_host_arch_family()
    cmd = [objdump_executable, "-d", "--no-show-raw-insn", str(dll_path)]
    if arch == "x86_64":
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
    xmm, ymm, zmm, branches = count_asm_telemetry(sym_insns, arch_family=arch)
    snippet = _extract_hot_asm_snippet(sym_insns, max_lines=38, arch_family=arch)
    return total, xmm, ymm, zmm, branches, snippet


_LLVM_VER_RE = re.compile(r"LLVM version:?\s+(\d+)\.(\d+)(?:\.(\d+))?", re.IGNORECASE)
_CLANG_VER_RE = re.compile(r"clang version\s+(\d+)\.(\d+)(?:\.(\d+))?", re.IGNORECASE)
_LLC_DEFAULT_TRIPLE_RE = re.compile(r"Default target:\s*(\S+)", re.IGNORECASE)
_LLC_HOST_CPU_RE = re.compile(r"Host CPU:\s*(\S+)", re.IGNORECASE)


@dataclass(frozen=True)
class LLVMIRTools:
    """Version-locked LLVM middle/back-end suite (`opt`, `llc`, `llvm-mca`, `llvm-extract`)."""

    bin_dir: Path
    opt_exe: str
    llc_exe: str
    mca_exe: str
    extract_exe: str
    as_exe: str | None = None
    dis_exe: str | None = None
    mc_exe: str | None = None
    llvm_version: str = "unknown"
    llvm_major_minor: tuple[int, int] = (0, 0)


def query_llvm_tool_version(exe: str) -> tuple[str, tuple[int, int]]:
    """Return `(version_string, (major, minor))` for an LLVM binary (`opt`, `llc`, `llvm-mca`, etc.)."""
    proc = subprocess.run(
        [exe, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        creationflags=_LOW_PRIO_FLAGS,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to query LLVM version from `{exe}`: {(proc.stderr or proc.stdout).strip()[:300]}")
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = _LLVM_VER_RE.search(combined)
    if not m:
        raise RuntimeError(f"Could not parse LLVM version from `{exe} --version`: {combined.strip()[:300]}")
    major = int(m.group(1))
    minor = int(m.group(2))
    patch = m.group(3)
    ver_str = f"{major}.{minor}.{patch}" if patch is not None else f"{major}.{minor}"
    return ver_str, (major, minor)


_HOST_INFO_CACHE: dict[str, tuple[str, str]] = {}


def query_llvm_host_info(llc_exe: str) -> tuple[str, str]:
    """Query concrete `(default_triple, host_cpu)` from `llc --version` (cached per `llc_exe`)."""
    cached = _HOST_INFO_CACHE.get(llc_exe)
    if cached is not None:
        return cached
    proc = subprocess.run(
        [llc_exe, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        creationflags=_LOW_PRIO_FLAGS,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to query host info from `{llc_exe}`: {(proc.stderr or proc.stdout).strip()[:300]}")
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    tm = _LLC_DEFAULT_TRIPLE_RE.search(combined)
    cm = _LLC_HOST_CPU_RE.search(combined)
    info = (tm.group(1).strip() if tm else ""), (cm.group(1).strip() if cm else "")
    _HOST_INFO_CACHE[llc_exe] = info
    return info


def query_clang_llvm_major(clang_exe: str) -> int | None:
    """Return the Clang major version integer if parseable from `clang --version`, else `None`."""
    try:
        proc = subprocess.run(
            [clang_exe, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = _CLANG_VER_RE.search(combined)
    return int(m.group(1)) if m else None


def _check_llvm_ir_dir(cand_dir: Path) -> LLVMIRTools | None:
    if not cand_dir.is_dir():
        return None
    exe_sfx = ".exe" if sys.platform == "win32" else ""
    req = {
        "opt": cand_dir / f"opt{exe_sfx}",
        "llc": cand_dir / f"llc{exe_sfx}",
        "llvm-mca": cand_dir / f"llvm-mca{exe_sfx}",
        "llvm-extract": cand_dir / f"llvm-extract{exe_sfx}",
    }
    if any(not p.is_file() for p in req.values()):
        return None
    opt_ver, opt_mm = query_llvm_tool_version(str(req["opt"]))
    llc_ver, llc_mm = query_llvm_tool_version(str(req["llc"]))
    mca_ver, mca_mm = query_llvm_tool_version(str(req["llvm-mca"]))
    ext_ver, ext_mm = query_llvm_tool_version(str(req["llvm-extract"]))
    if len({opt_mm, llc_mm, mca_mm, ext_mm}) != 1:
        raise RuntimeError(
            f"LLVM IR toolchain version mismatch in `{cand_dir}`: "
            f"opt={opt_ver}, llc={llc_ver}, llvm-mca={mca_ver}, llvm-extract={ext_ver}. "
            "Refusing mixed-version middle/back-end."
        )
    as_p = cand_dir / f"llvm-as{exe_sfx}"
    dis_p = cand_dir / f"llvm-dis{exe_sfx}"
    mc_p = cand_dir / f"llvm-mc{exe_sfx}"
    as_exe: str | None = None
    dis_exe: str | None = None
    mc_exe: str | None = None
    if as_p.is_file():
        as_ver, as_mm = query_llvm_tool_version(str(as_p))
        if as_mm != opt_mm:
            raise RuntimeError(f"LLVM IR toolchain version mismatch in `{cand_dir}`: opt={opt_ver}, llvm-as={as_ver}")
        as_exe = str(as_p.resolve())
    if dis_p.is_file():
        dis_ver, dis_mm = query_llvm_tool_version(str(dis_p))
        if dis_mm != opt_mm:
            raise RuntimeError(f"LLVM IR toolchain version mismatch in `{cand_dir}`: opt={opt_ver}, llvm-dis={dis_ver}")
        dis_exe = str(dis_p.resolve())
    if mc_p.is_file():
        mc_ver, mc_mm = query_llvm_tool_version(str(mc_p))
        if mc_mm != opt_mm:
            raise RuntimeError(f"LLVM IR toolchain version mismatch in `{cand_dir}`: opt={opt_ver}, llvm-mc={mc_ver}")
        mc_exe = str(mc_p.resolve())
    return LLVMIRTools(
        bin_dir=cand_dir.resolve(),
        opt_exe=str(req["opt"].resolve()),
        llc_exe=str(req["llc"].resolve()),
        mca_exe=str(req["llvm-mca"].resolve()),
        extract_exe=str(req["llvm-extract"].resolve()),
        as_exe=as_exe,
        dis_exe=dis_exe,
        mc_exe=mc_exe,
        llvm_version=opt_ver,
        llvm_major_minor=opt_mm,
    )


def resolve_llvm_ir_tools(*, llvm_bin_dir: Path | str | None = None) -> LLVMIRTools:
    """Locate a complete, version-locked LLVM middle/back-end suite (`opt`, `llc`, `llvm-mca`, `llvm-extract`).

    Fail-closed if `llvm_bin_dir` or `IVALDI_LLVM_BIN` is explicitly set to an incomplete or mismatched directory.
    """
    if llvm_bin_dir is not None:
        raw = str(llvm_bin_dir).strip()
        if not raw:
            raise ValueError("Explicit `llvm_bin_dir` must be a non-empty directory path")
        p = Path(raw).resolve()
        tools = _check_llvm_ir_dir(p)
        if tools is None:
            raise FileNotFoundError(
                f"Explicit `llvm_bin_dir` `{p}` is missing one or more required tools "
                "(`opt`, `llc`, `llvm-mca`, `llvm-extract`)."
            )
        return tools

    env_dir = os.environ.get("IVALDI_LLVM_BIN", "").strip()
    if env_dir:
        p = Path(env_dir).resolve()
        tools = _check_llvm_ir_dir(p)
        if tools is None:
            raise FileNotFoundError(
                f"Environment variable `IVALDI_LLVM_BIN={env_dir}` points to an incomplete LLVM directory "
                "(requires `opt`, `llc`, `llvm-mca`, `llvm-extract`)."
            )
        return tools

    candidates: list[Path] = []
    which_opt = shutil.which("opt")
    if which_opt:
        candidates.append(Path(which_opt).resolve().parent)

    if sys.platform == "win32":
        candidates.extend(
            [
                Path(r"C:\msys64\ucrt64\bin"),
                Path(r"C:\msys64\clang64\bin"),
                Path(r"C:\Program Files\LLVM\bin"),
            ]
        )
    else:
        # Include versioned Linux `/usr/lib/llvm-*/bin` and macOS Homebrew `llvm@*/bin` in descending version order
        versioned_dirs: list[Path] = []
        for parent, pat in (
            (Path("/usr/lib"), "llvm-*"),
            (Path("/opt/homebrew/opt"), "llvm@*"),
            (Path("/usr/local/opt"), "llvm@*"),
        ):
            if parent.is_dir():
                for child in parent.glob(pat):
                    bdir = child / "bin"
                    if bdir.is_dir():
                        versioned_dirs.append(bdir)
        versioned_dirs.sort(key=lambda d: _version_sort_key(d.parent.name), reverse=True)
        candidates.extend(
            [
                Path("/opt/homebrew/opt/llvm/bin"),
                Path("/usr/local/opt/llvm/bin"),
                *versioned_dirs,
                Path("/usr/bin"),
            ]
        )

    seen: set[str] = set()
    skip_reasons: list[str] = []
    for cand in candidates:
        key = str(cand).lower() if sys.platform == "win32" else str(cand)
        if key in seen:
            continue
        seen.add(key)
        try:
            tools = _check_llvm_ir_dir(cand)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            skip_reasons.append(f"{cand}: {exc}")
            continue
        if tools is not None:
            return tools

    detail = f" Skipped candidates: {'; '.join(skip_reasons[:4])}" if skip_reasons else ""
    raise FileNotFoundError(
        "Complete LLVM IR toolchain (`opt`, `llc`, `llvm-mca`, `llvm-extract`) not found. "
        "Install LLVM (e.g. MSYS2 `mingw-w64-ucrt-x86_64-llvm` on Windows, `apt install llvm` on Linux, "
        "`brew install llvm` on macOS) or set `IVALDI_LLVM_BIN`." + detail
    )


def resolve_rustc_tool() -> tuple[str, str]:
    """Return `(rustc_executable, llvm_version_str)` if `rustc` is installed."""
    exe = shutil.which("rustc")
    if not exe:
        cand = Path.home() / ".cargo" / "bin" / ("rustc.exe" if sys.platform == "win32" else "rustc")
        if cand.is_file():
            exe = str(cand)
    if not exe:
        raise FileNotFoundError("`rustc` not found on PATH or `~/.cargo/bin`.")
    proc = subprocess.run(
        [exe, "--version", "--verbose"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        creationflags=_LOW_PRIO_FLAGS,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to query rustc version: {(proc.stderr or proc.stdout).strip()[:300]}")
    m = _LLVM_VER_RE.search(proc.stdout or "")
    llvm_ver = f"{m.group(1)}.{m.group(2)}" + (f".{m.group(3)}" if m.group(3) else "") if m else "unknown"
    return str(Path(exe).resolve()), llvm_ver
