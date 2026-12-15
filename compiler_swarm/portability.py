"""Cross-Device Multi-ISA Portability, ISA Purity Auditing, Runtime CPUID Dispatch & Zero-LLM Lockfiles.

Solves the `-march=native` (`SIGILL` on non-AVX-512 hosts) & Windows-only `__declspec(dllexport)` problems by:
1. Standardizing portable ISA tiers:
   - `generic`   (level 1): strict baseline `x86-64` (SSE2/scalar, zero AVX/FMA/BMI) or baseline `aarch64`
   - `x86-64-v3` (level 3): `AVX2 + FMA + BMI1/BMI2 + LZCNT + MOVBE + F16C + POPCNT + SSE4.2` (zero AVX-512/EVEX)
   - `x86-64-v4` (level 4): standard portable `AVX-512F/BW/CD/DQ/VL` (zero host-only post-v4 Tiger Lake traps)
2. Enforcing fail-closed machine-code ISA purity via `llvm-objdump -d` (`audit_object_isa_tier`) and
   zero mutable globals (`find_writable_globals`) on every compiled tier object AND the dispatcher itself.
3. Generating a zero-dependency, stateless, thread-safe C runtime `cpuid + xgetbv` multi-versioned
   dispatcher (`<symbol>`, `<symbol>_ivaldi_tier_level`, `<symbol>_ivaldi_call_tier`) archived deterministically
   (`-fno-ident`, `-mno-incremental-linker-compatible`, relative staging, `llvm-ar rcsD`).
4. Decoupling stochastic LLM search (`forge`) from 100% zero-LLM offline deterministic `ivaldi.lock.json`
   rebuilds and Proof-Carrying Zone-1 multi-tier verification (`build_from_lockfile` / `verify_portable_bundle`).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .toolchain import _BRANCH_RE, _XMM_RE, _YMM_RE, _ZMM_RE, find_writable_globals

if TYPE_CHECKING:
    from .blackboard import Counterexample
    from .ir_contract import CompileProfile, GenericKernelSpec

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0

IVALDI_LOCK_SCHEMA = "ivaldi.lock/v1"


@dataclass(frozen=True)
class ISATierSpec:
    name: str          # "generic" | "x86-64-v3" | "x86-64-v4"
    level: int         # 1 | 3 | 4
    c_ident: str       # "generic" | "x86_64_v3" | "x86_64_v4"
    arch_family: str   # "x86_64" | "aarch64" | "any"
    clang_flags: tuple[str, ...]
    allow_fma_flag: bool


X86_64_TIERS: tuple[ISATierSpec, ...] = (
    ISATierSpec(
        name="generic",
        level=1,
        c_ident="generic",
        arch_family="x86_64",
        clang_flags=(
            "-march=x86-64",
            "-mno-sse3",
            "-mno-ssse3",
            "-mno-sse4.1",
            "-mno-sse4.2",
            "-mno-avx",
            "-mno-avx2",
            "-mno-avx512f",
            "-mno-fma",
            "-mno-bmi",
            "-mno-bmi2",
            "-mno-f16c",
            "-mno-lzcnt",
            "-mno-popcnt",
        ),
        allow_fma_flag=False,
    ),
    ISATierSpec(
        name="x86-64-v3",
        level=3,
        c_ident="x86_64_v3",
        arch_family="x86_64",
        clang_flags=(
            "-march=x86-64-v3",
            "-mno-avx512f",
            "-mno-avx512vl",
            "-mno-avx512bw",
            "-mno-avx512dq",
            "-mno-avx512cd",
        ),
        allow_fma_flag=True,
    ),
    ISATierSpec(
        name="x86-64-v4",
        level=4,
        c_ident="x86_64_v4",
        arch_family="x86_64",
        clang_flags=(
            "-march=x86-64-v4",
            "-mno-avx512vbmi",
            "-mno-avx512vbmi2",
            "-mno-avx512vnni",
            "-mno-avx512bitalg",
            "-mno-avx512vpopcntdq",
            "-mno-avx512vp2intersect",
            "-mno-gfni",
            "-mno-vaes",
            "-mno-vpclmulqdq",
        ),
        allow_fma_flag=True,
    ),
)

AARCH64_TIERS: tuple[ISATierSpec, ...] = (
    ISATierSpec(
        name="generic",
        level=1,
        c_ident="generic",
        arch_family="aarch64",
        clang_flags=("-march=armv8-a",),
        allow_fma_flag=False,
    ),
)

FALLBACK_TIERS: tuple[ISATierSpec, ...] = (
    ISATierSpec(
        name="generic",
        level=1,
        c_ident="generic",
        arch_family="any",
        clang_flags=(),
        allow_fma_flag=False,
    ),
)


def detect_host_arch_family() -> str:
    m = platform.machine().lower()
    if m in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if m in ("aarch64", "arm64"):
        return "aarch64"
    return m or "any"


def default_tiers_for_arch(arch_family: str | None = None) -> tuple[ISATierSpec, ...]:
    arch = arch_family or detect_host_arch_family()
    if arch == "x86_64":
        return X86_64_TIERS
    if arch == "aarch64":
        return AARCH64_TIERS
    return FALLBACK_TIERS


def get_tier_spec(name: str, arch_family: str | None = None) -> ISATierSpec:
    for t in default_tiers_for_arch(arch_family):
        if t.name == name:
            return t
    raise ValueError(f"Unknown ISA tier `{name}` for arch `{arch_family or detect_host_arch_family()}`")


_STRIP_X86_ISA_FLAG_PREFIXES = (
    "-march=",
    "-mcpu=",
    "-mtune=",
    "--target=",
    "-mllvm",
    "-mavx",
    "-msse3",
    "-mssse3",
    "-msse4",
    "-mbmi",
    "-mf16c",
    "-mlzcnt",
    "-mpopcnt",
    "-mgfni",
    "-mvaes",
    "-mvpclmulqdq",
    "-maes",
    "-mpclmul",
    "-msha",
    "-mcrc32",
    "-mmovbe",
    "-mcx16",
    "-madx",
    "-mfma4",
    "-mxop",
)

_FORBIDDEN_TARGET_ATTR_RE = re.compile(
    r"__attribute__\s*\(\(\s*(?:__)?target(?:__)?\s*\(|#\s*pragma\s+(?:GCC\s+target|clang\s+attribute\b[^\n]*target)",
    re.IGNORECASE,
)
_X86_INTRIN_INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*[<\"](?:imm|x86|avx[a-z0-9_]*|wmm|tmm|smm|pmm|nmm|emm|xmm|amm|bmm|fma[34]?|bmi2?)intrin\.h[>\"]",
    re.IGNORECASE,
)
_X86_PP_GUARD_TOKEN_RE = re.compile(
    r"\b(?:__x86_64__|__x86_64|_M_X64|__amd64__|__i386__|_M_IX86|__AVX[0-9A-Z_]*|__SSE[0-9A-Z_]*|__SSSE3__|__FMA__|__BMI2?__)\b"
)
_RAW_DLLEXPORT_RE = re.compile(r"__declspec\s*\(\s*dllexport\s*\)")
_PP_DIRECTIVE_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")


def has_unguarded_x86_intrin_include(c_source: str) -> bool:
    """Return True if `c_source` includes an x86-only `*intrin.h` header outside an x86/SIMD `#if` guard.

    Prevents `generic` tier C sources from silently passing on `x86_64` hosts while failing to compile on `aarch64`/RISC-V.
    """
    # Stack of `(branch_has_x86_guard, any_prior_branch_had_x86_guard)`
    guard_stack: list[tuple[bool, bool]] = []
    lines = c_source.replace("\r\n", "\n").split("\n")
    idx = 0
    while idx < len(lines):
        ln = lines[idx]
        while ln.endswith("\\") and idx + 1 < len(lines):
            idx += 1
            ln = ln[:-1] + " " + lines[idx]
        stripped = re.sub(r"/\*.*?\*/", " ", ln)
        stripped = re.sub(r"//.*$", "", stripped)
        pm = _PP_DIRECTIVE_RE.match(stripped)
        if pm:
            kw = pm.group(1)
            cond = pm.group(2).strip()
            if kw == "ifdef":
                is_x86 = bool(_X86_PP_GUARD_TOKEN_RE.search(cond))
                guard_stack.append((is_x86, is_x86))
            elif kw == "ifndef":
                guard_stack.append((False, False))
            elif kw == "if":
                # Guard must positively require x86/SIMD and not negate it (e.g. `#if !defined(__x86_64__)`)
                is_x86 = bool(_X86_PP_GUARD_TOKEN_RE.search(cond)) and not re.search(
                    r"!\s*(?:defined\s*\(\s*)?(?:__x86_64__|_M_X64|__AVX|__SSE)", cond
                )
                guard_stack.append((is_x86, is_x86))
            elif kw == "elif" and guard_stack:
                _, saw_any = guard_stack[-1]
                is_x86 = bool(_X86_PP_GUARD_TOKEN_RE.search(cond)) and not re.search(
                    r"!\s*(?:defined\s*\(\s*)?(?:__x86_64__|_M_X64|__AVX|__SSE)", cond
                )
                guard_stack[-1] = (is_x86, saw_any or is_x86)
            elif kw == "else" and guard_stack:
                _, saw_any = guard_stack[-1]
                guard_stack[-1] = (False, saw_any)
            elif kw == "endif" and guard_stack:
                guard_stack.pop()
            idx += 1
            continue

        if _X86_INTRIN_INCLUDE_RE.match(stripped):
            if not any(active_x86 for active_x86, _ in guard_stack):
                return True
        idx += 1
    return False


def normalize_portable_c_source(c_source: str) -> str:
    """Replace raw Windows-only `__declspec(dllexport)` with `IVALDI_EXPORT` for `.drectve`-free static objects."""
    norm = c_source.replace("\r\n", "\n").replace("\r", "\n")
    if _RAW_DLLEXPORT_RE.search(norm):
        norm = _RAW_DLLEXPORT_RE.sub("IVALDI_EXPORT", norm)
        if "#ifndef IVALDI_EXPORT" not in norm and "#define IVALDI_EXPORT" not in norm:
            norm = render_portable_export_preamble() + "\n" + norm
    return norm.rstrip() + "\n"


def profile_flags_for_isa_tier(profile: CompileProfile, tier: ISATierSpec) -> list[str]:
    """Translate `CompileProfile` into safe Clang flags that NEVER escalate beyond `tier`."""
    out: list[str] = []
    saw_fma = False
    for fl in profile.extra_flags:
        s = fl.strip()
        if not s:
            continue
        if s == "-mfma":
            saw_fma = True
            continue
        if any(s.startswith(pref) for pref in _STRIP_X86_ISA_FLAG_PREFIXES):
            if tier.level == 3 and s in ("-mavx", "-mavx2", "-mbmi", "-mbmi2", "-mf16c", "-mlzcnt", "-mpopcnt", "-mmovbe"):
                out.append(s)
            elif tier.level >= 4 and s in (
                "-mavx",
                "-mavx2",
                "-mbmi",
                "-mbmi2",
                "-mf16c",
                "-mlzcnt",
                "-mpopcnt",
                "-mmovbe",
                "-mavx512f",
                "-mavx512bw",
                "-mavx512cd",
                "-mavx512dq",
                "-mavx512vl",
            ):
                out.append(s)
            continue
        out.append(s)

    if profile.math_mode == "ieee_strict":
        if "-fno-fast-math" not in out:
            out.append("-fno-fast-math")
        if saw_fma and tier.allow_fma_flag and tier.arch_family == "x86_64":
            out.append("-mfma")
        elif "-ffp-contract=off" not in out and "-ffp-contract=fast" not in out:
            out.append("-ffp-contract=off")
    elif profile.math_mode == "fma_fast":
        if tier.allow_fma_flag and tier.arch_family == "x86_64":
            out.append("-mfma")
        if "-ffp-contract=fast" not in out:
            out.append("-ffp-contract=fast")
        if "-fno-math-errno" not in out:
            out.append("-fno-math-errno")
    return out


# Disassembly regexes for fail-closed machine-code ISA purity verification
_EVEX_EXT_REG_RE = re.compile(r"\b(?:zmm\d+|(?:xmm|ymm)(?:1[6-9]|2\d|3[01]))\b", re.IGNORECASE)
_EVEX_SYNTAX_RE = re.compile(
    r"\{k[1-7]\}|\{z\}|\{1to\d+\}|\{r[nudz]-sae\}|\{sae\}|\bk(?:mov|ortest|and|or|xor|not|add|shift|unpck|test)[bwdq]\b",
    re.IGNORECASE,
)
_AVX512_ONLY_MNEMONIC_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?v(?:scalef|rcp14|rsqrt14|fixupimm|fpclass|getexp|getmant|rndscale|"
    r"permt2|permi2|compress|expand|pconflict|plzcnt|popcnt|pshufbitqmb|pmultishiftqb|dpbusd|p2intersect)[a-z0-9]*\b",
    re.IGNORECASE,
)
_POST_V4_MNEMONIC_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?(?:vp2intersect|gf2p8|vaes|vpclmulqdq|vpopcnt[dqbw]|vpshufbitqmb|"
    r"vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpdpbusd|vpdpwssd)[a-z0-9]*\b",
    re.IGNORECASE,
)
_VEX_MNEMONIC_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?(v[a-z][a-z0-9]+)\b",
    re.IGNORECASE,
)
_GENERIC_FORBIDDEN_SCALAR_SIMD_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?(?:"
    r"pext|pdep|bzhi|mulx|rorx|sarx|shlx|shrx|andn|blsi|blsmsk|blsr|tzcnt|lzcnt|popcnt|"
    r"movbe|adcx|adox|cmpxchg16b|crc32|rdrand|rdseed|"
    r"aes(?:enc|enclast|dec|declast|imc|keygenassist)|pclmulqdq|sha(?:1|256)[a-z0-9]*|"
    r"addsubp[sd]|haddp[sd]|hsubp[sd]|movshdup|movsldup|movddup|lddqu|"
    r"pshufb|phadd[wd]|phaddsw|pmaddubsw|phsub[wd]|phsubsw|psign[bwd]|pmulhrsw|pabs[bwd]|palignr|"
    r"pblendvb|blendvp[sd]|blendp[sd]|pblendw|dpps|dppd|roundp[sd]|rounds[sd]|"
    r"insertps|extractps|pinsr[bdq]|pextr[bdq]|pmovsxb[wdq]|pmovsxw[dq]|pmovsxdq|"
    r"pmovzxb[wdq]|pmovzxw[dq]|pmovzxdq|pmuldq|pmulld|ptest|pcmpeqq|packusdw|pcmpgtq|pcmpestri|pcmpestrm|pcmpistri|pcmpistrm"
    r")\b",
    re.IGNORECASE,
)


def audit_tier_extern_symbols(
    obj_path: Path,
    expected_symbol: str,
    *,
    nm_executable: str = "llvm-nm",
) -> None:
    """Ensure `obj_path` exports ONLY `expected_symbol` so non-static helpers never collide across tiers."""
    try:
        proc = subprocess.run(
            [nm_executable, "--extern-only", "--defined-only", "--no-sort", str(obj_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"llvm-nm extern symbol audit failed on {obj_path}: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"llvm-nm extern symbol audit exited {proc.returncode} on {obj_path}: {proc.stderr[:400]}")

    allowed = {expected_symbol, f"_{expected_symbol}", "@feat.00"}
    leaked: list[str] = []
    for raw in proc.stdout.splitlines():
        parts = raw.strip().split()
        if len(parts) >= 2:
            sym = parts[-1]
            if sym not in allowed and not sym.startswith(("__real@", "__xmm@", "__ymm@", "__zmm@", ".xdata", ".pdata")):
                leaked.append(sym)
    if leaked:
        raise RuntimeError(
            f"Non-static global symbol(s) leaked in tier object `{obj_path.name}` (must mark helpers/tables `static` "
            f"to prevent cross-tier duplicate/COMDAT collisions): {', '.join(leaked)}"
        )


def audit_object_isa_tier(
    obj_path: Path,
    tier: ISATierSpec,
    *,
    objdump_executable: str = "llvm-objdump",
) -> tuple[int, int, int, int, int]:
    """Disassemble `obj_path` and fail closed if ANY instruction exceeds `tier`.

    Returns `(total_insns, xmm_insns, ymm_insns, zmm_insns, branch_insns)`.
    """
    if not obj_path.is_file():
        raise RuntimeError(f"Object file missing for ISA audit: {obj_path}")

    cmd = [objdump_executable, "-d", "--no-show-raw-insn"]
    if tier.arch_family == "x86_64":
        cmd.insert(2, "--x86-asm-syntax=intel")
    cmd.append(str(obj_path))

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"llvm-objdump failed during ISA audit of {obj_path}: {exc}") from exc

    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[:500]
        raise RuntimeError(f"llvm-objdump exited with {proc.returncode} on {obj_path}: {detail}")

    insns: list[str] = []
    for raw in proc.stdout.splitlines():
        if "\t" not in raw:
            continue
        line = raw.strip()
        insns.append(line)

        if tier.arch_family != "x86_64":
            continue

        if tier.name == "generic":
            if _YMM_RE.search(line) or _ZMM_RE.search(line) or _EVEX_EXT_REG_RE.search(line) or _EVEX_SYNTAX_RE.search(line):
                raise RuntimeError(f"ISA purity violation in `generic` object ({obj_path.name}): vector register/EVEX in `{line}`")
            vm = _VEX_MNEMONIC_RE.match(line)
            if vm and vm.group(1).lower() not in ("verr", "verw"):
                raise RuntimeError(f"ISA purity violation in `generic` object ({obj_path.name}): VEX/EVEX instruction `{line}`")
            if _GENERIC_FORBIDDEN_SCALAR_SIMD_RE.match(line):
                raise RuntimeError(f"ISA purity violation in `generic` object ({obj_path.name}): post-SSE2 instruction `{line}`")

        elif tier.name == "x86-64-v3":
            if _ZMM_RE.search(line) or _EVEX_EXT_REG_RE.search(line) or _EVEX_SYNTAX_RE.search(line) or _AVX512_ONLY_MNEMONIC_RE.match(line):
                raise RuntimeError(f"ISA purity violation in `x86-64-v3` object ({obj_path.name}): AVX-512/EVEX instruction `{line}`")

        elif tier.name == "x86-64-v4":
            if _POST_V4_MNEMONIC_RE.match(line):
                raise RuntimeError(f"ISA purity violation in `x86-64-v4` object ({obj_path.name}): post-v4 instruction `{line}`")

    if not insns:
        raise RuntimeError(f"ISA audit found 0 disassembled instructions in {obj_path}")

    xmm = sum(1 for l in insns if _XMM_RE.search(l))
    ymm = sum(1 for l in insns if _YMM_RE.search(l))
    zmm = sum(1 for l in insns if _ZMM_RE.search(l))
    br = sum(1 for l in insns if _BRANCH_RE.search(l))
    return len(insns), xmm, ymm, zmm, br


def render_portable_export_preamble() -> str:
    return (
        "#ifndef IVALDI_EXPORT\n"
        "#if defined(_WIN32) || defined(__CYGWIN__)\n"
        "#  if defined(IVALDI_STATIC_OBJECT)\n"
        "#    define IVALDI_EXPORT\n"
        "#  else\n"
        "#    define IVALDI_EXPORT __declspec(dllexport)\n"
        "#  endif\n"
        "#elif defined(__GNUC__) || defined(__clang__)\n"
        "#  define IVALDI_EXPORT __attribute__((visibility(\"default\")))\n"
        "#else\n"
        "#  define IVALDI_EXPORT\n"
        "#endif\n"
        "#endif\n"
    )


def render_tier_wrapper_c(symbol_name: str, tier: ISATierSpec, inner_source_filename: str) -> str:
    """Wrap a candidate `.c` file to rename `<symbol>` -> `<symbol>_ivaldi_<tier>` cleanly across OS ABIs."""
    tiered_sym = f"{symbol_name}_ivaldi_{tier.c_ident}"
    return (
        "/* Auto-generated Ivaldi portable ISA tier translation unit wrapper */\n"
        "#define IVALDI_STATIC_OBJECT 1\n"
        + render_portable_export_preamble()
        + f"#define {symbol_name} {tiered_sym}\n"
        f"#include \"{inner_source_filename}\"\n"
    )


def render_portable_dispatch_c(
    spec: GenericKernelSpec,
    available_tiers: list[ISATierSpec],
    *,
    for_shared_dll: bool = False,
) -> str:
    """Generate a 100% `.bss`/`.data`-free runtime CPUID+XGETBV multi-versioned C dispatcher."""
    tier_levels = {t.level for t in available_tiers}
    if 1 not in tier_levels:
        raise ValueError("Portable bundle MUST always include baseline `generic` (level 1) tier")

    export_kw = "__declspec(dllexport) " if (for_shared_dll and sys.platform == "win32") else "IVALDI_EXPORT "
    param_decls = ", ".join(p.c_param_decl() for p in spec.params)
    param_names = ", ".join(p.name for p in spec.params)
    call_tier_decls = "int32_t ivaldi_requested_tier" + (f", {param_decls}" if param_decls else "")

    lines: list[str] = [
        "/* Auto-generated Ivaldi Zero-Dependency Cross-Device Runtime ISA Dispatcher */",
        "#include <stdint.h>",
        "" if for_shared_dll else "#define IVALDI_STATIC_OBJECT 1",
        render_portable_export_preamble().rstrip(),
        "",
    ]

    for t in sorted(available_tiers, key=lambda x: x.level):
        lines.append(f"extern int32_t {spec.symbol_name}_ivaldi_{t.c_ident}({param_decls});")

    lines.extend(
        [
            "",
            "#if defined(__x86_64__) || defined(_M_X64)",
            "static inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {",
            '    __asm__ __volatile__("cpuid"',
            '                         : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])',
            '                         : "a"(leaf), "c"(subleaf));',
            "}",
            "static inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {",
            "    uint32_t eax, edx;",
            '    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(idx));',
            "    return ((uint64_t)edx << 32) | eax;",
            "}",
            "static inline int32_t ivaldi_detect_host_tier(void) {",
            "    uint32_t r0[4];",
            "    ivaldi_cpuid_query(0u, 0u, r0);",
            "    if (r0[0] < 7u) return 1;",
            "    uint32_t r1[4];",
            "    ivaldi_cpuid_query(1u, 0u, r1);",
            "    /* Require OSXSAVE(27), AVX(28), FMA(12), MOVBE(22), F16C(29), POPCNT(23), SSE4.2(20) */",
            "    const uint32_t need_ecx1 = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 22) | (1u << 29) | (1u << 23) | (1u << 20);",
            "    if ((r1[2] & need_ecx1) != need_ecx1) return 1;",
            "    const uint64_t xcr0 = ivaldi_xgetbv_query(0u);",
            "    if ((xcr0 & 0x6ULL) != 0x6ULL) return 1; /* OS XMM + YMM state enabled */",
            "    uint32_t r7[4];",
            "    ivaldi_cpuid_query(7u, 0u, r7);",
            "    /* Require BMI1(3), AVX2(5), BMI2(8) */",
            "    const uint32_t need_ebx7_v3 = (1u << 3) | (1u << 5) | (1u << 8);",
            "    if ((r7[1] & need_ebx7_v3) != need_ebx7_v3) return 1;",
            "    uint32_t r_ext[4];",
            "    ivaldi_cpuid_query(0x80000000u, 0u, r_ext);",
            "    if (r_ext[0] < 0x80000001u) return 1;",
            "    ivaldi_cpuid_query(0x80000001u, 0u, r_ext);",
            "    if ((r_ext[2] & (1u << 5)) == 0u) return 1; /* LZCNT / ABM */",
        ]
    )

    if 4 in tier_levels:
        lines.extend(
            [
                "    /* Check x86-64-v4: AVX512F(16), AVX512DQ(17), AVX512CD(28), AVX512BW(30), AVX512VL(31) + XCR0 ZMM/opmask(0xE6) */",
                "    const uint32_t need_ebx7_v4 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);",
                "    if (((r7[1] & need_ebx7_v4) == need_ebx7_v4) && ((xcr0 & 0xE6ULL) == 0xE6ULL)) {",
                "        return 4;",
                "    }",
            ]
        )

    if 3 in tier_levels:
        lines.append("    return 3;")
    else:
        lines.append("    return 1;")

    lines.extend(
        [
            "}",
            "#else",
            "static inline int32_t ivaldi_detect_host_tier(void) { return 1; }",
            "#endif",
            "",
            f"{export_kw}int32_t {spec.symbol_name}_ivaldi_tier_level(void) {{",
            "    return ivaldi_detect_host_tier();",
            "}",
            "",
            f"{export_kw}int32_t {spec.symbol_name}_ivaldi_call_tier({call_tier_decls}) {{",
            "    const int32_t host_max = ivaldi_detect_host_tier();",
            "    if (ivaldi_requested_tier > host_max) {",
            "        return -2; /* Requested ISA tier not supported on this CPU */",
            "    }",
        ]
    )

    if 4 in tier_levels:
        lines.append(
            f"    if (ivaldi_requested_tier == 4) return {spec.symbol_name}_ivaldi_x86_64_v4({param_names});"
        )
    if 3 in tier_levels:
        lines.append(
            f"    if (ivaldi_requested_tier == 3) return {spec.symbol_name}_ivaldi_x86_64_v3({param_names});"
        )
    lines.extend(
        [
            f"    if (ivaldi_requested_tier == 1) return {spec.symbol_name}_ivaldi_generic({param_names});",
            "    return -2;",
            "}",
            "",
            f"{export_kw}int32_t {spec.symbol_name}({param_decls}) {{",
            "    const int32_t tier = ivaldi_detect_host_tier();",
        ]
    )
    if 4 in tier_levels:
        lines.append(f"    if (tier >= 4) return {spec.symbol_name}_ivaldi_x86_64_v4({param_names});")
    if 3 in tier_levels:
        lines.append(f"    if (tier >= 3) return {spec.symbol_name}_ivaldi_x86_64_v3({param_names});")
    lines.extend(
        [
            f"    return {spec.symbol_name}_ivaldi_generic({param_names});",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sha256_text_lf(path: Path) -> str:
    """Hash UTF-8 text artifact with CRLF/CR canonicalized to LF (immune to Windows `git clone` `core.autocrlf=true`)."""
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return _sha256_bytes(raw)


def _deterministic_obj_flags() -> list[str]:
    flags = ["-fno-ident", "-ffile-prefix-map=.=."]
    if sys.platform == "win32":
        flags.append("-mno-incremental-linker-compatible")
    else:
        flags.append("-fPIC")
    return flags


def query_clang_provenance() -> tuple[str, str]:
    """Return `(clang_version_line, clang_target_triple)` for lockfile provenance."""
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
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        ver = lines[0] if lines else "unknown"
        triple = "unknown"
        for ln in lines:
            if ln.lower().startswith("target:"):
                triple = ln.split(":", 1)[1].strip()
                break
        return ver, triple
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unknown"


def try_compile_source_for_tier(
    c_source: str,
    symbol_name: str,
    profile: CompileProfile,
    tier: ISATierSpec,
) -> tuple[bool, str]:
    """Quickly test whether `c_source` compiles cleanly, passes ISA purity, and has zero mutable/leaked globals on `tier`."""
    if tier.level < 4 and _FORBIDDEN_TARGET_ATTR_RE.search(c_source):
        return False, f"Source uses `__attribute__((target(...)))` / `#pragma target`, forbidden on `{tier.name}` tier"
    if tier.name == "generic" and has_unguarded_x86_intrin_include(c_source):
        return (
            False,
            "Source includes x86-only `*intrin.h` outside `#if defined(__x86_64__) / defined(__AVX...)` guard "
            "(breaks `generic` compilation on `aarch64` / non-x86 targets)",
        )
    norm_source = normalize_portable_c_source(c_source)
    with tempfile.TemporaryDirectory(prefix=f"ivaldi_probe_{tier.c_ident}_") as td:
        td_p = Path(td)
        inner_name = f"src_{tier.c_ident}.c"
        wrap_name = f"wrap_{tier.c_ident}.c"
        obj_name = f"tier_{tier.c_ident}.o"
        (td_p / inner_name).write_text(norm_source, encoding="utf-8", newline="\n")
        (td_p / wrap_name).write_text(render_tier_wrapper_c(symbol_name, tier, inner_name), encoding="utf-8", newline="\n")
        cmd = [
            "clang",
            "-c",
            "-O3",
            *_deterministic_obj_flags(),
            *tier.clang_flags,
            *profile_flags_for_isa_tier(profile, tier),
            wrap_name,
            "-o",
            obj_name,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(td_p),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=_LOW_PRIO_FLAGS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, str(exc)
        obj_p = td_p / obj_name
        if proc.returncode != 0 or not obj_p.is_file():
            return False, ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[:800]
        try:
            bad = find_writable_globals(obj_p)
            if bad:
                return False, f"Mutable globals: {', '.join(bad)}"
            audit_tier_extern_symbols(obj_p, f"{symbol_name}_ivaldi_{tier.c_ident}")
            audit_object_isa_tier(obj_p, tier)
        except RuntimeError as exc:
            return False, str(exc)
        return True, ""


@dataclass
class CompiledTierRecord:
    tier: str
    level: int
    c_ident: str
    origin_candidate_id: str
    source_relpath: str
    source_sha256: str
    clang_flags: list[str]
    object_sha256: str
    asm_total_insns: int
    asm_xmm_insns: int
    asm_ymm_insns: int
    asm_zmm_insns: int
    asm_branch_insns: int


def build_portable_bundle(
    spec: GenericKernelSpec,
    tier_sources: dict[str, tuple[str, str]],
    out_dir: Path,
    *,
    counterexamples: list[Counterexample] | list[dict[str, Any]] | None = None,
    build_test_dll: bool = False,
) -> dict[str, Any]:
    """Deterministically compile multi-ISA tier sources + runtime dispatcher into `lib<symbol>.a` and `ivaldi.lock.json`.

    `tier_sources` maps `tier_name` (e.g. `"generic"`, `"x86-64-v3"`, `"x86-64-v4"`) to `(origin_candidate_id, c_source_text)`.
    """
    if "generic" not in tier_sources:
        raise ValueError("`tier_sources` MUST include a `'generic'` baseline tier implementation")

    arch = detect_host_arch_family()
    all_arch_tiers = {t.name: t for t in default_tiers_for_arch(arch)}
    selected_tiers: list[ISATierSpec] = []
    for t_name in sorted(tier_sources.keys(), key=lambda k: all_arch_tiers[k].level if k in all_arch_tiers else 99):
        if t_name not in all_arch_tiers:
            raise ValueError(f"Tier `{t_name}` is not applicable to target architecture `{arch}`")
        selected_tiers.append(all_arch_tiers[t_name])

    out_dir.mkdir(parents=True, exist_ok=True)
    sources_dir = out_dir / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    lib_path = out_dir / f"lib{spec.symbol_name}.a"
    hdr_path = out_dir / f"{spec.symbol_name}.h"
    rs_path = out_dir / f"{spec.symbol_name}_ffi.rs"
    lock_path = out_dir / "ivaldi.lock.json"
    ce_path = out_dir / "zone1_cases.json"
    dll_path = out_dir / f"{spec.symbol_name}_portable_test.dll"
    ubsan_dll_path = out_dir / f"{spec.symbol_name}_portable_ubsan.dll"

    for stale in (lib_path, hdr_path, rs_path, lock_path, dll_path, ubsan_dll_path):
        stale.unlink(missing_ok=True)

    tier_records: list[CompiledTierRecord] = []

    try:
        with tempfile.TemporaryDirectory(prefix="ivaldi_portable_stage_") as stage_raw:
            stage = Path(stage_raw)
            det_flags = _deterministic_obj_flags()
            ar_members: list[str] = []

            # 1. Compile each ISA tier in isolated relative cwd staging & audit ISA purity + reentrancy + extern symbols
            clang_ver, clang_triple = query_clang_provenance()
            math_libs = [] if "msvc" in clang_triple.lower() else ["-lm"]
            for t in selected_tiers:
                origin_cid, c_text = tier_sources[t.name]
                if t.level < 4 and _FORBIDDEN_TARGET_ATTR_RE.search(c_text):
                    raise RuntimeError(
                        f"Portable tier `{t.name}` rejected: source uses `__attribute__((target(...)))` / `#pragma target`"
                    )
                if t.name == "generic" and has_unguarded_x86_intrin_include(c_text):
                    raise RuntimeError(
                        "Portable tier `generic` rejected: source includes x86-only `*intrin.h` outside `#if` architecture guard"
                    )
                norm_c = normalize_portable_c_source(c_text)
                src_rel = f"sources/{spec.symbol_name}_{t.c_ident}.c"
                persisted_src = out_dir / src_rel
                persisted_src.write_text(norm_c, encoding="utf-8", newline="\n")

                inner_file = f"inner_{t.c_ident}.c"
                wrap_file = f"tier_{t.c_ident}.c"
                obj_file = f"tier_{t.c_ident}.o"
                (stage / inner_file).write_text(norm_c, encoding="utf-8", newline="\n")
                (stage / wrap_file).write_text(
                    render_tier_wrapper_c(spec.symbol_name, t, inner_file),
                    encoding="utf-8",
                    newline="\n",
                )

                t_prof_flags = profile_flags_for_isa_tier(spec.compile_profile, t)
                full_flags = ["-O3", *det_flags, *t.clang_flags, *t_prof_flags]
                cmd = ["clang", "-c", *full_flags, wrap_file, "-o", obj_file]
                proc = subprocess.run(
                    cmd,
                    cwd=str(stage),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    creationflags=_LOW_PRIO_FLAGS,
                )
                obj_p = stage / obj_file
                if proc.returncode != 0 or not obj_p.is_file():
                    err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
                    raise RuntimeError(f"Portable tier `{t.name}` compilation failed:\n{err}")

                bad_globals = find_writable_globals(obj_p)
                if bad_globals:
                    raise RuntimeError(
                        f"Portable tier `{t.name}` rejected due to mutable static/global state: {', '.join(bad_globals)}"
                    )
                audit_tier_extern_symbols(obj_p, f"{spec.symbol_name}_ivaldi_{t.c_ident}")
                tot_i, xmm_i, ymm_i, zmm_i, br_i = audit_object_isa_tier(obj_p, t)
                ar_members.append(obj_file)
                tier_records.append(
                    CompiledTierRecord(
                        tier=t.name,
                        level=t.level,
                        c_ident=t.c_ident,
                        origin_candidate_id=origin_cid,
                        source_relpath=src_rel,
                        source_sha256=_sha256_text_lf(persisted_src),
                        clang_flags=full_flags,
                        object_sha256=_sha256_file(obj_p),
                        asm_total_insns=tot_i,
                        asm_xmm_insns=xmm_i,
                        asm_ymm_insns=ymm_i,
                        asm_zmm_insns=zmm_i,
                        asm_branch_insns=br_i,
                    )
                )

            # 2. Compile stateless runtime CPUID+XGETBV dispatcher under baseline `generic` ISA!
            generic_tier = get_tier_spec("generic", arch)
            disp_c = render_portable_dispatch_c(spec, selected_tiers, for_shared_dll=False)
            (sources_dir / f"{spec.symbol_name}_dispatch.c").write_text(disp_c, encoding="utf-8", newline="\n")
            (stage / "dispatch.c").write_text(disp_c, encoding="utf-8", newline="\n")
            disp_cmd = ["clang", "-c", "-O3", *det_flags, *generic_tier.clang_flags, "dispatch.c", "-o", "dispatch.o"]
            d_proc = subprocess.run(
                disp_cmd,
                cwd=str(stage),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=_LOW_PRIO_FLAGS,
            )
            disp_obj = stage / "dispatch.o"
            if d_proc.returncode != 0 or not disp_obj.is_file():
                raise RuntimeError(f"Dispatcher compile failed:\n{d_proc.stderr}")

            disp_bad = find_writable_globals(disp_obj)
            if disp_bad:
                raise RuntimeError(f"Dispatcher object contains unexpected writable globals: {disp_bad}")
            audit_object_isa_tier(disp_obj, generic_tier)

            # 3. Deterministic `llvm-ar rcsD` static library packaging
            stage_lib_name = f"lib{spec.symbol_name}.a"
            ar_cmd = ["llvm-ar", "rcsD", stage_lib_name, "dispatch.o", *ar_members]
            ar_proc = subprocess.run(
                ar_cmd,
                cwd=str(stage),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                creationflags=_LOW_PRIO_FLAGS,
            )
            stage_lib = stage / stage_lib_name
            if ar_proc.returncode != 0 or not stage_lib.is_file():
                raise RuntimeError(f"llvm-ar rcsD failed:\n{ar_proc.stderr}")

            shutil.copyfile(stage_lib, lib_path)

            # 4. Optional shared DLL linking all compiled tiers + DLL-export dispatcher for live multi-tier verification
            if build_test_dll:
                pic_flags = [] if sys.platform == "win32" else ["-fPIC"]
                disp_dll_c = render_portable_dispatch_c(spec, selected_tiers, for_shared_dll=True)
                (stage / "dispatch_dll.c").write_text(disp_dll_c, encoding="utf-8", newline="\n")
                d2_proc = subprocess.run(
                    ["clang", "-c", "-O3", *pic_flags, *generic_tier.clang_flags, "dispatch_dll.c", "-o", "dispatch_dll.o"],
                    cwd=str(stage),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    creationflags=_LOW_PRIO_FLAGS,
                )
                if d2_proc.returncode != 0:
                    raise RuntimeError(f"DLL dispatcher compile failed:\n{d2_proc.stderr}")
                link_cmd = ["clang", "-shared", "dispatch_dll.o", *ar_members, "-o", str(dll_path), *math_libs]
                l_proc = subprocess.run(
                    link_cmd,
                    cwd=str(stage),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    creationflags=_LOW_PRIO_FLAGS,
                )
                if l_proc.returncode != 0 or not dll_path.is_file():
                    raise RuntimeError(f"Portable verification DLL link failed:\n{l_proc.stderr}")

                # 4b. Multi-tier UBSan DLL so every fallback tier (`generic`, `v3`, `v4`) is also UBSan-verified
                ub_members: list[str] = []
                for t in selected_tiers:
                    wrap_file = f"tier_{t.c_ident}.c"
                    ub_obj = f"tier_{t.c_ident}_ub.o"
                    t_prof_flags = profile_flags_for_isa_tier(spec.compile_profile, t)
                    ub_proc = subprocess.run(
                        [
                            "clang",
                            "-c",
                            "-O1",
                            "-g",
                            *pic_flags,
                            *t.clang_flags,
                            *t_prof_flags,
                            "-fsanitize=undefined",
                            "-fno-sanitize-recover=all",
                            wrap_file,
                            "-o",
                            ub_obj,
                        ],
                        cwd=str(stage),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=30,
                        creationflags=_LOW_PRIO_FLAGS,
                    )
                    if ub_proc.returncode != 0 or not (stage / ub_obj).is_file():
                        raise RuntimeError(f"Portable UBSan compile failed for tier `{t.name}`:\n{ub_proc.stderr}")
                    ub_members.append(ub_obj)

                ub_link = subprocess.run(
                    [
                        "clang",
                        "-shared",
                        "-fsanitize=undefined",
                        "-fno-sanitize-recover=all",
                        "dispatch_dll.o",
                        *ub_members,
                        "-o",
                        str(ubsan_dll_path),
                        *math_libs,
                    ],
                    cwd=str(stage),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    creationflags=_LOW_PRIO_FLAGS,
                )
                if ub_link.returncode != 0 or not ubsan_dll_path.is_file():
                    raise RuntimeError(f"Portable UBSan DLL link failed:\n{ub_link.stderr}")

        # 5. Write cross-platform C header + Rust FFI bindings
        hdr_path.write_text(spec.render_c_header(), encoding="utf-8", newline="\n")
        rs_path.write_text(spec.render_rust_ffi(), encoding="utf-8", newline="\n")

        # 6. Persist frozen Zone-1 counterexample bank (if provided) & `ivaldi.lock.json`
        ce_list: list[dict[str, Any]] = []
        if counterexamples is not None:
            for item in counterexamples:
                ce_list.append(item if isinstance(item, dict) else asdict(item))
            ce_path.write_text(json.dumps(ce_list, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        elif ce_path.is_file():
            ce_list = json.loads(ce_path.read_text(encoding="utf-8"))

        spec_payload = spec.to_canonical_dict()
        lock_doc: dict[str, Any] = {
            "schema": IVALDI_LOCK_SCHEMA,
            "spec_id": spec.id,
            "symbol_name": spec.symbol_name,
            "target_arch": arch,
            "clang_version": clang_ver,
            "clang_target_triple": clang_triple,
            "spec_sha256": _sha256_bytes(json.dumps(spec_payload, sort_keys=True).encode("utf-8")),
            "spec_snapshot": spec_payload,
            "archive_file": lib_path.name,
            "archive_sha256": _sha256_file(lib_path),
            "header_file": hdr_path.name,
            "rust_ffi_file": rs_path.name,
            "dispatch_source": f"sources/{spec.symbol_name}_dispatch.c",
            "tiers": [asdict(r) for r in tier_records],
            "zone1_cases_file": ce_path.name if ce_path.is_file() else None,
            "zone1_cases_sha256": _sha256_text_lf(ce_path) if ce_path.is_file() else None,
            "zone1_case_count": len(ce_list),
        }
        lock_path.write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

        result: dict[str, Any] = {
            "static_lib": lib_path,
            "header": hdr_path,
            "rust_ffi": rs_path,
            "lockfile": lock_path,
            "archive_sha256": lock_doc["archive_sha256"],
            "tiers": [r.tier for r in tier_records],
        }
        if ce_path.is_file():
            result["zone1_cases"] = ce_path
        if build_test_dll and dll_path.is_file():
            result["test_dll"] = dll_path
        if build_test_dll and ubsan_dll_path.is_file():
            result["ubsan_dll"] = ubsan_dll_path
        return result
    except BaseException:
        for partial in (lib_path, hdr_path, rs_path, lock_path, dll_path, ubsan_dll_path):
            partial.unlink(missing_ok=True)
        raise


def verify_portable_bundle_tiers(
    spec: GenericKernelSpec,
    dll_path: Path,
    cases: list[dict[str, Any]],
    guard_cases: list[tuple[str, dict[str, Any]]],
    compare_fn: Any,
    compiled_tiers: list[str],
) -> dict[str, Any]:
    """Execute full guard + Zone-1 oracle + OOD safety + 64B canary + 4-thread reentrancy checks against EVERY host-supported tier in `dll_path`."""
    from .auto_fuzzer import CanaryBufferPool, build_out_of_domain_safety_cases
    from .worker import _run_concurrent_workers_ex, _unload_cdll

    arch = detect_host_arch_family()
    tier_map = {t.name: t for t in default_tiers_for_arch(arch)}
    ood_cases = build_out_of_domain_safety_cases(spec)

    lib = ctypes.CDLL(str(dll_path))
    has_hung = False
    try:
        pub_fn = getattr(lib, spec.symbol_name)
        pub_fn.argtypes = [p.ctypes_argtype() for p in spec.params]
        pub_fn.restype = ctypes.c_int32

        lvl_fn = getattr(lib, f"{spec.symbol_name}_ivaldi_tier_level")
        lvl_fn.argtypes = []
        lvl_fn.restype = ctypes.c_int32

        call_tier_fn = getattr(lib, f"{spec.symbol_name}_ivaldi_call_tier")
        call_tier_fn.argtypes = [ctypes.c_int32, *[p.ctypes_argtype() for p in spec.params]]
        call_tier_fn.restype = ctypes.c_int32

        host_tier_level = int(lvl_fn())
        verified_tiers: list[str] = []
        skipped_tiers: list[str] = []

        def _check_callable(label: str, invoke_fn: Any) -> None:
            for g_label, bad_in in guard_cases:
                pool = CanaryBufferPool(spec, bad_in, misalign=True)
                rc, got = pool.invoke(invoke_fn, check_canaries=True)
                if got.get("__canary_corrupted__"):
                    raise RuntimeError(f"[{label}] Canary corrupted on guard `{g_label}`: {got['__canary_corrupted__']}")
                if got.get("__deopt_mutated__"):
                    raise RuntimeError(f"[{label}] Output mutated on guard `{g_label}`: {got['__deopt_mutated__']}")
                if rc != -1:
                    raise RuntimeError(f"[{label}] Guard `{g_label}` expected rc=-1, got rc={rc}")

            for case in cases:
                pool = CanaryBufferPool(spec, case["inputs"], misalign=True)
                rc, got = pool.invoke(invoke_fn, check_canaries=True)
                if got.get("__canary_corrupted__"):
                    raise RuntimeError(f"[{label}] Canary corrupted on `{case['id']}`: {got['__canary_corrupted__']}")
                if isinstance(case.get("expected"), dict) and case["expected"].get("__deopt__"):
                    if got.get("__deopt_mutated__"):
                        raise RuntimeError(f"[{label}] Output mutated on DEOPT `{case['id']}`: {got['__deopt_mutated__']}")
                    if rc != -1:
                        raise RuntimeError(f"[{label}] Case `{case['id']}` expected dynamic DEOPT rc=-1, got rc={rc}")
                    continue
                if rc != 0:
                    raise RuntimeError(f"[{label}] Case `{case['id']}` unexpected non-zero rc={rc}")
                ok, diff = compare_fn(case["expected"], got)
                if not ok:
                    raise RuntimeError(f"[{label}] Case `{case['id']}` output mismatch: {diff}")

            for ood_lbl, ood_in in ood_cases:
                ood_pool = CanaryBufferPool(spec, ood_in, misalign=True)
                _, ood_got = ood_pool.invoke(invoke_fn, check_canaries=True, check_deopt_immutability=False)
                if ood_got.get("__canary_corrupted__"):
                    raise RuntimeError(f"[{label}] Out-of-domain safety failure on `{ood_lbl}`: {ood_got['__canary_corrupted__']}")

            valid_cases = [
                c for c in cases if not (isinstance(c.get("expected"), dict) and c["expected"].get("__deopt__"))
            ]
            if valid_cases:
                mt_cases = [valid_cases[-(1 + (i % len(valid_cases)))] for i in range(4)]

                def _mt_worker(tid: int, barrier: Any) -> str | None:
                    c = mt_cases[tid]
                    barrier.wait()
                    for it in range(4):
                        p_t = CanaryBufferPool(spec, c["inputs"], misalign=True)
                        rc_t, got_t = p_t.invoke(invoke_fn, check_canaries=True)
                        if got_t.get("__canary_corrupted__"):
                            return f"[{label}] 4-thread canary corruption T{tid}: {got_t['__canary_corrupted__']}"
                        if rc_t != 0:
                            return f"[{label}] 4-thread unexpected rc={rc_t} T{tid} iter {it}"
                        ok_t, msg_t = compare_fn(c["expected"], got_t)
                        if not ok_t:
                            return f"[{label}] 4-thread mismatch T{tid} iter {it}: {msg_t}"
                    return None

                nonlocal has_hung
                mt_err, mt_alive = _run_concurrent_workers_ex(4, _mt_worker)
                if mt_alive:
                    has_hung = True
                if mt_err:
                    raise RuntimeError(mt_err)

        # 1. Verify default runtime-dispatched public symbol `<symbol>`
        _check_callable("auto_dispatch", pub_fn)

        # 2. Verify EVERY compiled ISA tier independently (`generic`, `x86-64-v3`, `x86-64-v4`) supported by host CPU
        for t_name in compiled_tiers:
            t_spec = tier_map[t_name]
            if t_spec.level > host_tier_level:
                # Verify dispatcher safely refuses unsupported higher tier with rc == -2 (never SIGILL!)
                if cases:
                    pool_probe = CanaryBufferPool(spec, cases[0]["inputs"], misalign=False)
                    rc_unsupported = int(call_tier_fn(t_spec.level, *pool_probe.call_args))
                    if rc_unsupported != -2:
                        raise RuntimeError(
                            f"Unsupported tier `{t_name}` (level {t_spec.level} > host {host_tier_level}) returned {rc_unsupported}, expected -2"
                        )
                skipped_tiers.append(t_name)
                continue

            def _make_tier_caller(lvl: int):
                return lambda *args: call_tier_fn(lvl, *args)

            _check_callable(f"tier:{t_name}", _make_tier_caller(t_spec.level))
            verified_tiers.append(t_name)

        return {
            "host_tier_level": host_tier_level,
            "verified_tiers": verified_tiers,
            "skipped_higher_tiers": skipped_tiers,
            "verified_case_count": len(cases),
            "verified_guard_count": len(guard_cases),
        }
    finally:
        if not has_hung:
            _unload_cdll(lib)


def _resolve_contained_relpath(base_dir: Path, rel: str, label: str) -> Path:
    rel_p = Path(rel)
    if rel_p.is_absolute():
        raise RuntimeError(f"Lockfile {label} must be a relative path inside bundle_dir, got `{rel}`")
    resolved = (base_dir / rel_p).resolve()
    base_resolved = base_dir.resolve()
    if not resolved.is_relative_to(base_resolved):
        raise RuntimeError(f"Lockfile {label} path traversal blocked: `{rel}` escapes `{base_resolved}`")
    return resolved


def build_from_lockfile(
    lock_path: Path,
    out_dir: Path | None = None,
    *,
    verify: bool = True,
    allow_drift: bool = False,
) -> dict[str, Any]:
    """100% ZERO-LLM atomic, non-destructive offline rebuild & Proof-Carrying Zone-1 verification from `ivaldi.lock.json`.

    Stages all compilation and multi-tier UBSan/Release verification inside a sibling temporary directory first:
    if ANY step fails, existing files in `bundle_dir`/`out_dir` (especially `ivaldi.lock.json` and `lib<sym>.a`)
    remain 100% untouched!
    """
    from .auto_fuzzer import build_auto_guard_cases
    from .float_metrics import compare_kernel_outputs
    from .ir_contract import GenericKernelSpec

    lock_path = lock_path.resolve()
    bundle_dir = lock_path.parent
    target_out = out_dir.resolve() if out_dir is not None else bundle_dir
    in_place = target_out == bundle_dir

    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock_doc.get("schema") != IVALDI_LOCK_SCHEMA:
        raise ValueError(f"Unsupported lockfile schema: {lock_doc.get('schema')}")

    spec_snapshot = lock_doc.get("spec_snapshot")
    if not isinstance(spec_snapshot, dict):
        raise RuntimeError("Lockfile missing `spec_snapshot`")
    expected_spec_sha = lock_doc.get("spec_sha256")
    actual_spec_sha = _sha256_bytes(json.dumps(spec_snapshot, sort_keys=True).encode("utf-8"))
    if not expected_spec_sha or actual_spec_sha != expected_spec_sha:
        raise RuntimeError(
            f"Lockfile `spec_sha256` integrity mismatch: expected {expected_spec_sha}, got {actual_spec_sha}"
        )

    spec = GenericKernelSpec.from_dict(spec_snapshot, spec_dir=bundle_dir)

    all_locked_sources: dict[str, tuple[str, str]] = {}
    for t_entry in lock_doc["tiers"]:
        src_p = _resolve_contained_relpath(bundle_dir, str(t_entry["source_relpath"]), f"tier `{t_entry['tier']}` source")
        if not src_p.is_file():
            raise FileNotFoundError(f"Locked tier source missing: {src_p}")
        actual_sha = _sha256_text_lf(src_p)
        if actual_sha != t_entry["source_sha256"]:
            raise RuntimeError(
                f"Source SHA-256 tamper/mismatch for `{t_entry['tier']}` ({src_p}): "
                f"expected {t_entry['source_sha256']}, got {actual_sha}"
            )
        all_locked_sources[t_entry["tier"]] = (
            t_entry.get("origin_candidate_id", "locked"),
            src_p.read_text(encoding="utf-8"),
        )

    host_arch = detect_host_arch_family()
    supported_tier_names = {t.name for t in default_tiers_for_arch(host_arch)}
    tier_sources = {k: v for k, v in all_locked_sources.items() if k in supported_tier_names}
    if "generic" not in tier_sources:
        raise RuntimeError(
            f"Lockfile `{lock_path}` lacks mandatory `generic` tier source required to build on `{host_arch}`"
        )

    cases: list[dict[str, Any]] = []
    ce_rel = lock_doc.get("zone1_cases_file")
    if ce_rel:
        ce_p = _resolve_contained_relpath(bundle_dir, str(ce_rel), "zone1_cases_file")
        if not ce_p.is_file():
            raise FileNotFoundError(f"Locked Zone-1 counterexamples file missing: {ce_p}")
        expected_ce_sha = lock_doc.get("zone1_cases_sha256")
        if not expected_ce_sha:
            raise RuntimeError("Lockfile specifies `zone1_cases_file` without mandatory `zone1_cases_sha256`")
        ce_sha = _sha256_text_lf(ce_p)
        if ce_sha != expected_ce_sha:
            raise RuntimeError(
                f"Zone-1 counterexamples SHA-256 mismatch ({ce_p}): expected {expected_ce_sha}, got {ce_sha}"
            )
        cases = json.loads(ce_p.read_text(encoding="utf-8"))

    target_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".ivaldi_rebuild_{spec.symbol_name}_",
        dir=str(target_out.parent),
        ignore_cleanup_errors=True,
    ) as stage_out_raw:
        stage_out = Path(stage_out_raw)
        built = build_portable_bundle(
            spec=spec,
            tier_sources=tier_sources,
            out_dir=stage_out,
            counterexamples=cases if cases else None,
            build_test_dll=verify,
        )

        verify_summary: dict[str, Any] | None = None
        test_dll = built.get("test_dll")
        ubsan_dll = built.get("ubsan_dll")
        try:
            if verify and test_dll is not None:
                guards = build_auto_guard_cases(spec)
                cmp_fn = lambda exp, got: compare_kernel_outputs(spec.params, spec.verification, exp, got)
                if ubsan_dll is not None and Path(ubsan_dll).is_file():
                    verify_portable_bundle_tiers(
                        spec=spec,
                        dll_path=Path(ubsan_dll),
                        cases=cases,
                        guard_cases=guards,
                        compare_fn=cmp_fn,
                        compiled_tiers=built["tiers"],
                    )
                verify_summary = verify_portable_bundle_tiers(
                    spec=spec,
                    dll_path=Path(test_dll),
                    cases=cases,
                    guard_cases=guards,
                    compare_fn=cmp_fn,
                    compiled_tiers=built["tiers"],
                )
        finally:
            for tmp_dll_key in ("test_dll", "ubsan_dll"):
                p = built.pop(tmp_dll_key, None)
                if p is not None:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError:
                        pass

        cur_ver, cur_triple = query_clang_provenance()
        same_arch = lock_doc.get("target_arch") == host_arch
        same_tiers = set(tier_sources.keys()) == set(all_locked_sources.keys())
        same_toolchain = (
            same_arch
            and same_tiers
            and cur_ver == lock_doc.get("clang_version")
            and cur_triple == lock_doc.get("clang_target_triple")
        )
        repro_match = (
            (built["archive_sha256"] == lock_doc.get("archive_sha256"))
            if (same_arch and same_tiers)
            else None
        )
        if same_toolchain and not repro_match and not allow_drift:
            raise RuntimeError(
                f"Deterministic archive SHA-256 drift detected under identical toolchain `{cur_ver}` ({cur_triple}): "
                f"expected {lock_doc.get('archive_sha256')}, got {built['archive_sha256']}"
            )

        # Verification & reproducibility gates passed! Atomically promote artifacts into `target_out`.
        target_out.mkdir(parents=True, exist_ok=True)
        final_lib = target_out / f"lib{spec.symbol_name}.a"
        final_hdr = target_out / f"{spec.symbol_name}.h"
        final_rs = target_out / f"{spec.symbol_name}_ffi.rs"
        os.replace(built["static_lib"], final_lib)
        os.replace(built["header"], final_hdr)
        os.replace(built["rust_ffi"], final_rs)

        if in_place:
            # NEVER overwrite the trusted input `ivaldi.lock.json` or locked sources on an in-place rebuild!
            final_lock = lock_path
        else:
            final_lock = target_out / "ivaldi.lock.json"
            dst_sources = target_out / "sources"
            dst_sources.mkdir(parents=True, exist_ok=True)
            if same_arch and same_tiers:
                # Preserve the original trusted lockfile & all locked sources verbatim on same-arch full-tier rebuilds
                shutil.copy2(lock_path, final_lock)
                for t_entry in lock_doc["tiers"]:
                    src_orig = _resolve_contained_relpath(
                        bundle_dir, str(t_entry["source_relpath"]), f"tier `{t_entry['tier']}` source"
                    )
                    shutil.copy2(src_orig, target_out / str(t_entry["source_relpath"]))
                if (bundle_dir / "sources" / f"{spec.symbol_name}_dispatch.c").is_file():
                    shutil.copy2(
                        bundle_dir / "sources" / f"{spec.symbol_name}_dispatch.c",
                        dst_sources / f"{spec.symbol_name}_dispatch.c",
                    )
                else:
                    for s_item in (stage_out / "sources").iterdir():
                        os.replace(s_item, dst_sources / s_item.name)
            else:
                # Cross-arch rebuild (e.g. x86_64 lockfile rebuilt on aarch64): emit the target-arch lockfile & sources
                os.replace(built["lockfile"], final_lock)
                for s_item in (stage_out / "sources").iterdir():
                    os.replace(s_item, dst_sources / s_item.name)
            if (stage_out / "zone1_cases.json").is_file():
                os.replace(stage_out / "zone1_cases.json", target_out / "zone1_cases.json")

    out_res: dict[str, Any] = {
        "static_lib": final_lib,
        "header": final_hdr,
        "rust_ffi": final_rs,
        "lockfile": final_lock,
        "archive_sha256": built["archive_sha256"],
        "tiers": built["tiers"],
        "reproducible_match_previous_lock": repro_match,
    }
    if verify_summary is not None:
        out_res["verification"] = verify_summary
    return out_res
