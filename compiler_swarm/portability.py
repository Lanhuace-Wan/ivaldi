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
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .toolchain import (
    _ARM64_ANNOTATION_RE,
    _BRANCH_RE,
    _XMM_RE,
    _YMM_RE,
    _ZMM_RE,
    TargetToolchain,
    _host_ubsan_flags,
    count_asm_telemetry,
    find_writable_globals,
    is_windows_triple,
    resolve_toolchain,
)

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
    ISATierSpec(
        name="armv8.2-dotprod",
        level=2,
        c_ident="armv8_2_dotprod",
        arch_family="aarch64",
        clang_flags=("-march=armv8.2-a+fp16+dotprod",),
        allow_fma_flag=False,
    ),
    ISATierSpec(
        name="armv9-sve2",
        level=3,
        c_ident="armv9_sve2",
        arch_family="aarch64",
        clang_flags=("-march=armv8.2-a+fp16+dotprod+i8mm+sve2",),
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
    "-msse",
    "-mssse3",
    "-mmmx",
    "-m3dnow",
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
    "-mamx",
    "-mrdrnd",
    "-mrdseed",
    "-mxsave",
    "-mprfchw",
    "-mcmpccxadd",
    "-Wa,-m",
)

_STRIP_NON_X86_ONLY_ISA_FLAGS = (
    "-mno-sse",
    "-mno-ssse3",
    "-mno-mmx",
    "-mno-3dnow",
    "-mno-avx",
    "-mno-fma",
    "-mno-bmi",
    "-mno-f16c",
    "-mno-lzcnt",
    "-mno-popcnt",
    "-mno-movbe",
    "-mno-gfni",
    "-mno-vaes",
    "-mno-vpclmulqdq",
    "-mno-amx",
)

_FORBIDDEN_TARGET_ATTR_RE = re.compile(
    r"__attribute__\s*\(\(\s*(?:[A-Za-z0-9_]+\s*(?:\([^()]*\))?\s*,\s*)*(?:__)?target(?:_clones)?(?:__)?\s*\("
    r"|\[\[[^\]]*?(?:(?:gnu|clang)\s*::\s*|using\s+(?:gnu|clang)\s*:[^\]]*?\b)(?:__)?target(?:_clones)?(?:__)?\s*\("
    r"|#\s*pragma\s+(?:GCC\s+target\b|clang\s+attribute\b[^\n]*\btarget(?:_clones)?\b)",
    re.IGNORECASE | re.DOTALL,
)
_X86_INTRIN_INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*[<\"](?:"
    r"cpuid\.h|mm3dnow\.h|intrin0?\.h|mm_malloc\.h|"
    r"(?:imm|x86(?:gpr)?|ia32|mm|xmm|emm|pmm|tmm|smm|nmm|amm|bmm|wmm|"
    r"avx[a-z0-9_]*|fma[0-9a-z_]*|bmi[0-9a-z_]*|amx[a-z0-9_]*|"
    r"popcnt|lzcnt|tzcnt|f16c|sha[0-9a-z_]*|gfni|vaes|vpclmulqdq|adx|"
    r"prfchw|rdseed|fxsr|xsave[a-z0-9_]*|xop|tbm|lwp|mwaitx|clwb|clflushopt|clzero|cldemote|"
    r"pku|waitpkg|movdir|cet|serialize|tsxldtrk|uintr|hreset|cmpccxadd|raoint|enqcmd|keylocker|usermsr)intrin\.h"
    r")[>\"]",
    re.IGNORECASE,
)
_X86_PP_GUARD_IDENT_RE = re.compile(
    r"^(?:__x86_64__|__x86_64|_M_X64|_M_AMD64|__amd64__|__amd64|__i386__|__i386|i386|_M_IX86|_M_IX86_FP|__i[456]86__|"
    r"__AVX[0-9A-Z_]*|__SSE[0-9A-Z_]*|__SSSE3__|__MMX__|__FMA[0-9A-Z_]*|__BMI[0-9_]*|__F16C__|__POPCNT__|__LZCNT__|"
    r"__ABM__|__MOVBE__|__AES__|__VAES__|__PCLMUL__|__VPCLMULQDQ__|__SHA[0-9_]*|__GFNI__|__ADX__|__AMX[0-9A-Z_]*|"
    r"__RDRND__|__RDSEED__|__FXSR__|__XSAVE[0-9A-Z_]*|__PRFCHW__|__XOP__|__TBM__|__SSE4A__)$"
)
_RAW_DLLEXPORT_RE = re.compile(r"__declspec\s*\(\s*dllexport\s*\)")
_PP_DIRECTIVE_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)\b(.*)$")
_C_COMMENT_OR_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*[\s\S]*?\*/|//[^\n]*')
_PP_EXPR_TOKEN_RE = re.compile(
    r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
    r"|defined\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"|(0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*)"
    r"|(&&|\|\||==|!=|<=|>=|[!()<>+\-])"
    r"|([A-Za-z_][A-Za-z0-9_]*)"
    r"|(\S)"
)


def _strip_c_comments_and_splices(c_source: str) -> str:
    """Apply C translation Phases 2 & 3 (backslash line splicing + multi-line/line comment stripping)."""
    norm = c_source.replace("\r\n", "\n").replace("\r", "\n")
    spliced = re.sub(r"\\\n", " ", norm)

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("/*"):
            return "\n" if "\n" in tok else " "
        if tok.startswith("//"):
            return ""
        return tok

    return _C_COMMENT_OR_STR_RE.sub(_repl, spliced)


def _eval_pp_cond_on_non_x86(cond: str) -> bool | None:
    """Evaluate a C `#if` condition under 3-valued Kleene logic when ALL x86/SIMD macros are undefined (`0`).

    Returns:
      - `False`: condition is guaranteed `0` on every non-x86 target (branch IS safely x86-guarded)
      - `True`:  condition is guaranteed `1` on every non-x86 target
      - `None`:  condition depends on non-x86 macros or unsupported syntax (NOT safely x86-guarded)
    """
    raw_tokens = list(_PP_EXPR_TOKEN_RE.finditer(cond.strip()))
    if not raw_tokens:
        return None
    pos = 0

    def _to_kleene(v: int | bool | None) -> bool | None:
        return None if v is None else bool(v)

    def _parse_or() -> int | bool | None:
        nonlocal pos
        lhs = _parse_and()
        while pos < len(raw_tokens) and raw_tokens[pos].group(4) == "||":
            pos += 1
            lb = _to_kleene(lhs)
            rb = _to_kleene(_parse_and())
            if lb is True or rb is True:
                lhs = True
            elif lb is False and rb is False:
                lhs = False
            else:
                lhs = None
        return lhs

    def _parse_and() -> int | bool | None:
        nonlocal pos
        lhs = _parse_cmp()
        while pos < len(raw_tokens) and raw_tokens[pos].group(4) == "&&":
            pos += 1
            lb = _to_kleene(lhs)
            rb = _to_kleene(_parse_cmp())
            if lb is False or rb is False:
                lhs = False
            elif lb is True and rb is True:
                lhs = True
            else:
                lhs = None
        return lhs

    def _parse_cmp() -> int | bool | None:
        nonlocal pos
        lhs = _parse_add()
        while pos < len(raw_tokens) and raw_tokens[pos].group(4) in ("==", "!=", "<", "<=", ">", ">="):
            op = raw_tokens[pos].group(4)
            pos += 1
            rhs = _parse_add()
            if lhs is None or rhs is None:
                lhs = None
            else:
                li, ri = int(lhs), int(rhs)
                if op == "==":
                    lhs = li == ri
                elif op == "!=":
                    lhs = li != ri
                elif op == "<":
                    lhs = li < ri
                elif op == "<=":
                    lhs = li <= ri
                elif op == ">":
                    lhs = li > ri
                else:
                    lhs = li >= ri
        return lhs

    def _parse_add() -> int | bool | None:
        nonlocal pos
        lhs = _parse_unary()
        while pos < len(raw_tokens) and raw_tokens[pos].group(4) in ("+", "-"):
            op = raw_tokens[pos].group(4)
            pos += 1
            rhs = _parse_unary()
            if lhs is None or rhs is None:
                lhs = None
            else:
                lhs = (int(lhs) + int(rhs)) if op == "+" else (int(lhs) - int(rhs))
        return lhs

    def _parse_unary() -> int | bool | None:
        nonlocal pos
        if pos >= len(raw_tokens):
            raise ValueError("unexpected end of #if")
        m = raw_tokens[pos]
        def_paren, def_bare, int_lit, op, ident, unknown = m.groups()
        if unknown is not None:
            raise ValueError(f"unsupported token {unknown!r}")
        pos += 1
        if def_paren or def_bare:
            macro = def_paren or def_bare
            return 0 if _X86_PP_GUARD_IDENT_RE.fullmatch(macro) else None
        if int_lit is not None:
            cleaned = int_lit.rstrip("uUlL")
            return int(cleaned, 0)
        if op == "!":
            v = _to_kleene(_parse_unary())
            return None if v is None else (not v)
        if op in ("+", "-"):
            v = _parse_unary()
            if v is None:
                return None
            return +int(v) if op == "+" else -int(v)
        if op == "(":
            v = _parse_or()
            if pos >= len(raw_tokens) or raw_tokens[pos].group(4) != ")":
                raise ValueError("unclosed '('")
            pos += 1
            return v
        if ident is not None:
            if ident == "true":
                return 1
            if ident == "false":
                return 0
            return 0 if _X86_PP_GUARD_IDENT_RE.fullmatch(ident) else None
        raise ValueError(f"unexpected operator {op!r}")

    try:
        res = _to_kleene(_parse_or())
        if pos != len(raw_tokens):
            return None
        return res
    except ValueError:
        return None


def has_unguarded_x86_intrin_include(c_source: str) -> bool:
    """Return True if `c_source` includes an x86-only intrinsics/CPUID header outside a strict x86/SIMD `#if` guard.

    Prevents `generic` tier C sources from silently passing on `x86_64` hosts while failing to compile on `aarch64`/RISC-V.
    """
    cleaned = _strip_c_comments_and_splices(c_source)
    # Stack of `(current_branch_is_x86_guarded, prior_branch_guaranteed_taken_on_non_x86)`
    guard_stack: list[tuple[bool, bool]] = []
    for raw_ln in cleaned.split("\n"):
        stripped = raw_ln.strip()
        if not stripped:
            continue
        pm = _PP_DIRECTIVE_RE.match(stripped)
        if pm:
            kw = pm.group(1)
            cond = pm.group(2).strip()
            if kw == "ifdef":
                ident = cond.split()[0] if cond else ""
                is_x86 = bool(_X86_PP_GUARD_IDENT_RE.fullmatch(ident))
                guard_stack.append((is_x86, False))
            elif kw == "ifndef":
                ident = cond.split()[0] if cond else ""
                guaranteed_non_x86 = bool(_X86_PP_GUARD_IDENT_RE.fullmatch(ident))
                guard_stack.append((False, guaranteed_non_x86))
            elif kw == "if":
                k = _eval_pp_cond_on_non_x86(cond)
                guard_stack.append((k is False, k is True))
            elif kw == "elif" and guard_stack:
                _, prior_taken = guard_stack[-1]
                k = _eval_pp_cond_on_non_x86(cond)
                guard_stack[-1] = (prior_taken or (k is False), prior_taken or (k is True))
            elif kw == "elifdef" and guard_stack:
                _, prior_taken = guard_stack[-1]
                ident = cond.split()[0] if cond else ""
                is_x86 = bool(_X86_PP_GUARD_IDENT_RE.fullmatch(ident))
                guard_stack[-1] = (prior_taken or is_x86, prior_taken)
            elif kw == "elifndef" and guard_stack:
                _, prior_taken = guard_stack[-1]
                ident = cond.split()[0] if cond else ""
                guaranteed_non_x86 = bool(_X86_PP_GUARD_IDENT_RE.fullmatch(ident))
                guard_stack[-1] = (prior_taken, prior_taken or guaranteed_non_x86)
            elif kw == "else" and guard_stack:
                _, prior_taken = guard_stack[-1]
                guard_stack[-1] = (prior_taken, True)
            elif kw == "endif" and guard_stack:
                guard_stack.pop()
            continue

        if _X86_INTRIN_INCLUDE_RE.match(stripped):
            if not any(active_x86 for active_x86, _ in guard_stack):
                return True
    return False


def has_forbidden_target_attr(c_source: str) -> bool:
    """Return True if `c_source` uses function-level `target`/`target_clones` attributes or target pragmas."""
    return bool(_FORBIDDEN_TARGET_ATTR_RE.search(_strip_c_comments_and_splices(c_source)))


def normalize_portable_c_source(c_source: str) -> str:
    """Replace raw Windows-only `__declspec(dllexport)` with `IVALDI_EXPORT` for `.drectve`-free static objects."""
    norm = c_source.replace("\r\n", "\n").replace("\r", "\n")
    if _RAW_DLLEXPORT_RE.search(norm):
        norm = _RAW_DLLEXPORT_RE.sub("IVALDI_EXPORT", norm)
        if "#ifndef IVALDI_EXPORT" not in norm and "#define IVALDI_EXPORT" not in norm:
            norm = render_portable_export_preamble() + "\n" + norm
    return norm.rstrip() + "\n"


def profile_flags_for_isa_tier(
    profile: CompileProfile,
    tier: ISATierSpec,
    *,
    target_triple: str | None = None,
) -> list[str]:
    """Translate `CompileProfile` into safe Clang flags that NEVER escalate beyond `tier`."""
    strip_win_pe_flags = not is_windows_triple(target_triple)
    tokens: list[str] = []
    for raw_fl in profile.extra_flags:
        s_raw = raw_fl.strip()
        if not s_raw:
            continue
        try:
            parts = shlex.split(s_raw)
        except ValueError:
            parts = s_raw.split()
        tokens.extend(p for p in parts if p)

    out: list[str] = []
    saw_fma = False
    i = 0
    while i < len(tokens):
        s = tokens[i]
        if s == "-mfma":
            saw_fma = True
            i += 1
            continue
        if s == "-mllvm":
            # `-mllvm` consumes the next argument in Clang driver
            i += 2 if (i + 1 < len(tokens)) else 1
            continue
        if s in ("-target-feature", "-target-cpu", "-tune-cpu", "-Xassembler"):
            i += 2 if (i + 1 < len(tokens)) else 1
            continue
        if s.startswith(("-target-feature=", "-target-cpu=", "-tune-cpu=", "-Xassembler,")):
            i += 1
            continue
        if s == "-Xclang":
            if i + 1 < len(tokens):
                nxt = tokens[i + 1]
                if nxt in ("-target-feature", "-target-cpu", "-tune-cpu", "-triple", "-mllvm"):
                    i += 2
                    # Also strip the value pair (`-Xclang <val>`) if immediately following
                    if i < len(tokens):
                        if tokens[i] == "-Xclang" and i + 1 < len(tokens):
                            i += 2
                        elif not tokens[i].startswith("-"):
                            i += 1
                    continue
                if nxt.startswith(("+", "-march", "-mcpu", "-mtune", "-target-", "-ffast-math", "-ffp-contract=fast")):
                    i += 2
                    continue
            else:
                i += 1
                continue
        if s == "-Wa,-mbig-obj":
            if not strip_win_pe_flags:
                out.append(s)
            i += 1
            continue
        if s == "-mno-incremental-linker-compatible" and strip_win_pe_flags:
            i += 1
            continue
        if tier.arch_family != "x86_64" and any(s.startswith(pref) for pref in _STRIP_NON_X86_ONLY_ISA_FLAGS):
            i += 1
            continue
        if any(s.startswith(pref) for pref in _STRIP_X86_ISA_FLAG_PREFIXES):
            if tier.arch_family == "x86_64":
                if tier.level == 3 and s in (
                    "-mavx",
                    "-mavx2",
                    "-mbmi",
                    "-mbmi2",
                    "-mf16c",
                    "-mlzcnt",
                    "-mpopcnt",
                    "-mmovbe",
                ):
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
            i += 1
            continue
        if profile.math_mode == "ieee_strict" and (
            s
            in (
                "-ffast-math",
                "-Ofast",
                "-ffp-contract=fast",
                "-ffp-contract=on",
                "-funsafe-math-optimizations",
                "-ffinite-math-only",
                "-fassociative-math",
                "-freciprocal-math",
                "-menable-unsafe-fp-math",
            )
            or s.startswith("-ffp-contract=fast")
        ):
            i += 1
            continue
        out.append(s)
        i += 1

    if profile.math_mode == "ieee_strict":
        if "-fno-fast-math" not in out:
            out.append("-fno-fast-math")
        if saw_fma and tier.allow_fma_flag and tier.arch_family == "x86_64":
            out.append("-mfma")
        if "-ffp-contract=off" not in out:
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
_OBJDUMP_RAW_INSN_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):[ \t]+([0-9a-fA-F]{2,8}(?: +[0-9a-fA-F]{2,8})*)[ \t]*\t\s*(.+)$"
)
_OBJDUMP_RAW_CONT_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):[ \t]+([0-9a-fA-F]{2,8}(?: +[0-9a-fA-F]{2,8})*)\s*$"
)
_OBJDUMP_PLAIN_INSN_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s*\t\s*(.+)$")
_PRE_VEX_LEGACY_PREFIXES = frozenset({"26", "2e", "36", "3e", "64", "65", "67"})
_ASM_PREFIX_TOKENS_RE = (
    r"(?:(?:lock|rep(?:ne|nz|e|z)?|bnd|notrack|data16|addr32|rex64|rex(?:\.[a-z0-9]+)?|cs|ds|es|fs|gs|ss)\s+)*"
)
_EVEX_EXT_REG_RE = re.compile(r"\b(?:zmm\d+|(?:xmm|ymm)(?:1[6-9]|2\d|3[01]))\b", re.IGNORECASE)
_EVEX_SYNTAX_RE = re.compile(
    r"\{k[1-7]\}|\{z\}|\{1to\d+\}|\{r[nudz]-sae\}|\{sae\}|\bk(?:mov|ortest|and|or|xor|not|add|shift|unpck|test)[bwdq]\b",
    re.IGNORECASE,
)
_AVX512_ONLY_MNEMONIC_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?"
    + _ASM_PREFIX_TOKENS_RE
    + r"v(?:scalef|rcp14|rsqrt14|fixupimm|fpclass|getexp|getmant|rndscale|"
    r"permt2|permi2|permw|compress|expand|pconflict|plzcnt|popcnt|pshufbitqmb|pmultishiftqb|"
    r"pternlog|align[dq]|pmov(?:s|us)?(?:qd|qw|qb|dw|db|wb)|pmullq|psraq|pabsq|shuf[if]|"
    r"dpbusd|p2intersect)[a-z0-9]*\b",
    re.IGNORECASE,
)
_POST_V4_MNEMONIC_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?"
    + _ASM_PREFIX_TOKENS_RE
    + r"(?:vp2intersect[a-z0-9]*|v?gf2p8[a-z0-9]*|vaes[a-z0-9]*|vpclmulqdq|vpopcnt[dqbw]|vpshufbitqmb|"
    r"vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpshld[a-z0-9]*|vpshrd[a-z0-9]*|vpcompress[bw]|vpexpand[bw]|"
    r"vpdp[bw][a-z0-9]*|vpmadd52[a-z0-9]*|"
    r"vcvtne2ps2bf16|vcvtneps2bf16|vdpbf16ps|vbcstne(?:bf16|sh)2ps|vcvtne[eo](?:bf16|ph)2ps|"
    r"v(?:add|sub|mul|div|sqrt|rcp|rsqrt|min|max|cmp|fma[a-z0-9]*|fnma[a-z0-9]*|fms[a-z0-9]*|fnms[a-z0-9]*|"
    r"fcmadd[a-z0-9]*|fmaddc[a-z0-9]*|fcmul[a-z0-9]*|fmulc[a-z0-9]*|"
    r"fpclass|getexp|getmant|reduce|rndscale|scalef)(?:ph|sh)|"
    r"vcvtt?(?:pd|dq|udq|qq|uqq|w|uw)2ph|vcvtps2phx|vcvtt?ph2(?:pd|dq|udq|qq|uqq|w|uw|psx)|"
    r"vcvtt?sh2[a-z0-9]+|vcvt[a-z0-9]+2sh|vu?comish|vmovsh|vmovw|"
    r"(?:ld|st)?tile[a-z0-9]*|tdp[a-z0-9]*)\b",
    re.IGNORECASE,
)
_VEX_MNEMONIC_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?" + _ASM_PREFIX_TOKENS_RE + r"(v[a-z][a-z0-9]+)\b",
    re.IGNORECASE,
)
_GENERIC_FORBIDDEN_SCALAR_SIMD_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+)?"
    + _ASM_PREFIX_TOKENS_RE
    + r"(?:"
    r"pext|pdep|bzhi|mulx|rorx|sarx|shlx|shrx|andn|blsi|blsmsk|blsr|tzcnt|lzcnt|popcnt|"
    r"movbe|adcx|adox|cmpxchg16b|crc32[bwlq]?|rdrand|rdseed|"
    r"aes(?:enc|enclast|dec|declast|imc|keygenassist)|pclmulqdq|gf2p8[a-z0-9]*|sha(?:1|256)[a-z0-9]*|"
    r"addsubp[sd]|haddp[sd]|hsubp[sd]|movshdup|movsldup|movddup|lddqu|fisttp[lsq]?|"
    r"pshufb|phadd[wd]|phaddsw|pmaddubsw|phsub[wd]|phsubsw|psign[bwd]|pmulhrsw|pabs[bwd]|palignr|"
    r"pblendvb|blendvp[sd]|blendp[sd]|pblendw|dpps|dppd|roundp[sd]|rounds[sd]|"
    r"insertps|extractps|pinsr[bdq]|pextr[bdq]|pmovsxb[wdq]|pmovsxw[dq]|pmovsxdq|"
    r"pmovzxb[wdq]|pmovzxw[dq]|pmovzxdq|pmuldq|pmulld|ptest|pcmpeqq|packusdw|"
    r"pmaxs[bd]|pmins[bd]|pmaxu[dw]|pminu[dw]|phminposuw|mpsadbw|movntdqa|"
    r"pcmpgtq|pcmpestri|pcmpestrm|pcmpistri|pcmpistrm|extrq|insertq|movnts[sd]"
    r")\b",
    re.IGNORECASE,
)

# ARM64 fail-closed ISA tier purity regexes (applied after stripping `<sym>` / `// comment` annotations)
_ARM64_SME_RE = re.compile(
    r"^\s*(?:smstart|smstop|fmopa|fmops|bfmopa|bfmops|s?umop[as]|usmop[as]|addha|addva)\b"
    r"|\b(?:za(?:\d+)?(?:\.[bhsdq])?|zt0|svcr(?:sm|za|smza)?)\b"
    r"|^\s*msr\s+s0_3_c4_",
    re.IGNORECASE,
)
_ARM64_SVE_RE = re.compile(
    r"\b(?:z(?:3[01]|[12]\d|\d)|p(?:1[0-5]|\d))(?:\.[bhsdq])?\b"
    r"|^\s*(?:rdvl|addvl|addpl|cnt[bhwd]|inc[bhwd]|dec[bhwd]|"
    r"while(?:lt|le|lo|ls|gt|ge|hi|hs|rw|wr)|ptrue|pfalse|punpk(?:hi|lo))\b",
    re.IGNORECASE,
)
_ARM64_I8MM_BF16_MNEM_RE = re.compile(
    r"^\s*(?:smmla|ummla|usmmla|usdot|sudot|fmmla|bfmmla|bfdot|bfmlal[bt]|bfcvtn2?|bfcvt)\b",
    re.IGNORECASE,
)
_ARM64_DOTPROD_MNEM_RE = re.compile(
    r"^\s*(?:sdot|udot)\b",
    re.IGNORECASE,
)
_ARM64_FP16_ARITH_RE = re.compile(
    r"(?:^\s*(?:f(?:add|sub|mul|div|madd|msub|nmadd|nmsub|mla|mls|mulx|neg|abs|sqrt|"
    r"min|max|minnm|maxnm|minv|maxv|minnmv|maxnmv|minp|maxp|minnmp|maxnmp|addp|"
    r"cmp|cmpe|ccmp|ccmpe|cmeq|cmge|cmgt|cmle|cmlt|acge|acgt|"
    r"rinta|rinti|rintm|rintn|rintp|rintx|rintz|recpe|recps|recpx|rsqrte|rsqrts|"
    r"csel|abd|cvtas|cvtau|cvtms|cvtmu|cvtns|cvtnu|cvtps|cvtpu|cvtzs|cvtzu)|[su]cvtf)\b"
    r".*\b(?:h(?:3[01]|[12]\d|\d)|v(?:3[01]|[12]\d|\d)\.[48]h)\b)"
    r"|(?:^\s*fmov\b.*\bh(?:3[01]|[12]\d|\d)\b)",
    re.IGNORECASE,
)
_ARM64_V81_V82_MNEM_RE = re.compile(
    r"^\s*(?:casp?(?:a|al|l)?[bh]?|swp(?:a|al|l)?[bh]?|"
    r"(?:ld|st)(?:add|clr|eor|set|smax|smin|umax|umin)(?:a|al|l)?[bh]?|"
    r"crc32c?[bhwx]|sqrdml[as]h)\b",
    re.IGNORECASE,
)
_ARM64_V83_PLUS_MNEM_RE = re.compile(
    r"^\s*(?:ldapr[bh]?|ldapur[bh]?|ldapur[sh]w|stlur[bh]?|"
    r"fcmla|fcadd|fjcvtzs|frint(?:32|64)[xz]|cfinv|rmif|setf(?:8|16))\b",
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

    cmd = [objdump_executable, "-d"]
    if tier.arch_family == "x86_64":
        cmd.append("--x86-asm-syntax=intel")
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

    parsed_insns: list[tuple[list[str], str, str]] = []
    for raw in proc.stdout.splitlines():
        m_raw = _OBJDUMP_RAW_INSN_LINE_RE.match(raw)
        if m_raw:
            parsed_insns.append((m_raw.group(2).split(), m_raw.group(3).strip(), raw.strip()))
            continue
        m_cont = _OBJDUMP_RAW_CONT_LINE_RE.match(raw)
        if m_cont and parsed_insns:
            parsed_insns[-1][0].extend(m_cont.group(2).split())
            continue
        m_plain = _OBJDUMP_PLAIN_INSN_LINE_RE.match(raw)
        if m_plain:
            parsed_insns.append(([], m_plain.group(2).strip(), raw.strip()))

    insns: list[str] = []
    for raw_byte_list, asm_body, raw_line in parsed_insns:
        insns.append(asm_body)

        if tier.arch_family == "aarch64":
            if asm_body.startswith(("<unknown>", "(bad)")):
                raise RuntimeError(
                    f"ISA purity violation in `{tier.name}` object ({obj_path.name}): undecodable instruction `{raw_line}`"
                )
            arm_clean = _ARM64_ANNOTATION_RE.sub("", asm_body).strip()
            if tier.name == "generic":
                if _ARM64_SME_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `generic` aarch64 object ({obj_path.name}): SME instruction `{asm_body}`"
                    )
                if _ARM64_SVE_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `generic` aarch64 object ({obj_path.name}): SVE/SVE2 instruction `{asm_body}`"
                    )
                if _ARM64_I8MM_BF16_MNEM_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `generic` aarch64 object ({obj_path.name}): I8MM/BF16/FMM instruction `{asm_body}`"
                    )
                if _ARM64_DOTPROD_MNEM_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `generic` aarch64 object ({obj_path.name}): DotProd instruction `{asm_body}`"
                    )
                if _ARM64_FP16_ARITH_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `generic` aarch64 object ({obj_path.name}): ARMv8.2-FP16 instruction `{asm_body}`"
                    )
                if _ARM64_V81_V82_MNEM_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `generic` aarch64 object ({obj_path.name}): ARMv8.1/v8.2 instruction `{asm_body}`"
                    )
                if _ARM64_V83_PLUS_MNEM_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `generic` aarch64 object ({obj_path.name}): ARMv8.3+ instruction `{asm_body}`"
                    )
            elif tier.name == "armv8.2-dotprod":
                if _ARM64_SME_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `armv8.2-dotprod` object ({obj_path.name}): SME instruction `{asm_body}`"
                    )
                if _ARM64_SVE_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `armv8.2-dotprod` object ({obj_path.name}): SVE/SVE2 instruction `{asm_body}`"
                    )
                if _ARM64_I8MM_BF16_MNEM_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `armv8.2-dotprod` object ({obj_path.name}): I8MM/BF16/FMM instruction `{asm_body}`"
                    )
                if _ARM64_V83_PLUS_MNEM_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `armv8.2-dotprod` object ({obj_path.name}): ARMv8.3+ instruction `{asm_body}`"
                    )
            elif tier.name == "armv9-sve2":
                if _ARM64_SME_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `armv9-sve2` object ({obj_path.name}): post-SVE2 SME instruction `{asm_body}`"
                    )
                if _ARM64_V83_PLUS_MNEM_RE.search(arm_clean):
                    raise RuntimeError(
                        f"ISA purity violation in `armv9-sve2` object ({obj_path.name}): unchecked ARMv8.3+ instruction `{asm_body}`"
                    )
            continue

        if tier.arch_family != "x86_64":
            continue

        if asm_body.startswith(("<unknown>", "(bad)")):
            raise RuntimeError(f"ISA purity violation in `{tier.name}` object ({obj_path.name}): undecodable instruction `{raw_line}`")

        # Raw x86-64 prefix byte inspection (in 64-bit mode, 0x62 is EXCLUSIVELY EVEX and 0xC4/0xC5 are EXCLUSIVELY VEX)
        byte_tokens = [b.lower() for b in raw_byte_list if len(b) == 2]
        if not byte_tokens:
            raise RuntimeError(
                f"ISA audit fail-closed on `{tier.name}` object ({obj_path.name}): missing raw instruction bytes in `{raw_line}`"
            )
        idx_b = 0
        while idx_b < len(byte_tokens) and byte_tokens[idx_b] in _PRE_VEX_LEGACY_PREFIXES:
            idx_b += 1
        rem_bytes = byte_tokens[idx_b:]
        lead_byte = rem_bytes[0] if rem_bytes else ""
        is_xop = lead_byte == "8f" and len(rem_bytes) >= 2 and (int(rem_bytes[1], 16) & 0x1f) >= 8

        if tier.name == "generic":
            if lead_byte in ("62", "c4", "c5") or is_xop:
                raise RuntimeError(
                    f"ISA purity violation in `generic` object ({obj_path.name}): raw VEX/EVEX/XOP prefix byte 0x{lead_byte} in `{raw_line}`"
                )
            if (
                _YMM_RE.search(asm_body)
                or _ZMM_RE.search(asm_body)
                or _EVEX_EXT_REG_RE.search(asm_body)
                or _EVEX_SYNTAX_RE.search(asm_body)
            ):
                raise RuntimeError(f"ISA purity violation in `generic` object ({obj_path.name}): vector register/EVEX in `{asm_body}`")
            vm = _VEX_MNEMONIC_RE.match(asm_body)
            if vm and vm.group(1).lower() not in ("verr", "verw"):
                raise RuntimeError(f"ISA purity violation in `generic` object ({obj_path.name}): VEX/EVEX instruction `{asm_body}`")
            if _GENERIC_FORBIDDEN_SCALAR_SIMD_RE.match(asm_body) or _POST_V4_MNEMONIC_RE.match(asm_body):
                raise RuntimeError(f"ISA purity violation in `generic` object ({obj_path.name}): post-SSE2 instruction `{asm_body}`")

        elif tier.name == "x86-64-v3":
            if lead_byte == "62" or is_xop:
                raise RuntimeError(
                    f"ISA purity violation in `x86-64-v3` object ({obj_path.name}): raw EVEX/XOP prefix byte 0x{lead_byte} in `{raw_line}`"
                )
            if (
                _ZMM_RE.search(asm_body)
                or _EVEX_EXT_REG_RE.search(asm_body)
                or _EVEX_SYNTAX_RE.search(asm_body)
                or _AVX512_ONLY_MNEMONIC_RE.match(asm_body)
                or _POST_V4_MNEMONIC_RE.match(asm_body)
            ):
                raise RuntimeError(f"ISA purity violation in `x86-64-v3` object ({obj_path.name}): AVX-512/post-v3 instruction `{asm_body}`")

        elif tier.name == "x86-64-v4":
            if is_xop or _POST_V4_MNEMONIC_RE.match(asm_body):
                raise RuntimeError(f"ISA purity violation in `x86-64-v4` object ({obj_path.name}): post-v4 instruction `{asm_body}`")

    if not insns:
        raise RuntimeError(f"ISA audit found 0 disassembled instructions in {obj_path}")

    xmm, ymm, zmm, br = count_asm_telemetry(insns, arch_family=tier.arch_family)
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
    is_windows_target: bool | None = None,
) -> str:
    """Generate a 100% `.bss`/`.data`-free runtime multi-versioned C dispatcher (x86_64 CPUID+XGETBV & ARM64 getauxval)."""
    tier_levels = {t.level for t in available_tiers}
    if 1 not in tier_levels:
        raise ValueError("Portable bundle MUST always include baseline `generic` (level 1) tier")

    tier_by_name = {t.name: t for t in available_tiers}
    has_x86_hi = ("x86-64-v3" in tier_by_name) or ("x86-64-v4" in tier_by_name)
    has_arm_hi = ("armv8.2-dotprod" in tier_by_name) or ("armv9-sve2" in tier_by_name)
    if has_x86_hi and has_arm_hi:
        raise ValueError("Cannot mix x86_64 and aarch64 higher tiers in a single dispatcher translation unit")
    is_arm_bundle = has_arm_hi or all(t.arch_family == "aarch64" for t in available_tiers)

    win_target = (sys.platform == "win32") if is_windows_target is None else bool(is_windows_target)
    export_kw = "__declspec(dllexport) " if (for_shared_dll and win_target) else "IVALDI_EXPORT "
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

    if is_arm_bundle:
        has_arm_dp = "armv8.2-dotprod" in tier_by_name
        has_arm_sve2 = "armv9-sve2" in tier_by_name
        lines.append("")
        if has_arm_dp or has_arm_sve2:
            lines.extend(
                [
                    "#if defined(__aarch64__) || defined(_M_ARM64)",
                    "#if defined(__ANDROID__) || defined(__linux__)",
                    "#include <sys/auxv.h>",
                    "#ifndef AT_HWCAP",
                    "#define AT_HWCAP 16",
                    "#endif",
                    "#ifndef AT_HWCAP2",
                    "#define AT_HWCAP2 26",
                    "#endif",
                    "#ifndef HWCAP_ASIMD",
                    "#define HWCAP_ASIMD (1UL << 1)",
                    "#endif",
                    "#ifndef HWCAP_CRC32",
                    "#define HWCAP_CRC32 (1UL << 7)",
                    "#endif",
                    "#ifndef HWCAP_ATOMICS",
                    "#define HWCAP_ATOMICS (1UL << 8)",
                    "#endif",
                    "#ifndef HWCAP_FPHP",
                    "#define HWCAP_FPHP (1UL << 9)",
                    "#endif",
                    "#ifndef HWCAP_ASIMDHP",
                    "#define HWCAP_ASIMDHP (1UL << 10)",
                    "#endif",
                    "#ifndef HWCAP_ASIMDRDM",
                    "#define HWCAP_ASIMDRDM (1UL << 12)",
                    "#endif",
                    "#ifndef HWCAP_DCPOP",
                    "#define HWCAP_DCPOP (1UL << 16)",
                    "#endif",
                    "#ifndef HWCAP_ASIMDDP",
                    "#define HWCAP_ASIMDDP (1UL << 20)",
                    "#endif",
                    "#ifndef HWCAP_SVE",
                    "#define HWCAP_SVE (1UL << 22)",
                    "#endif",
                    "#ifndef HWCAP2_SVE2",
                    "#define HWCAP2_SVE2 (1UL << 1)",
                    "#endif",
                    "#ifndef HWCAP2_SVEI8MM",
                    "#define HWCAP2_SVEI8MM (1UL << 9)",
                    "#endif",
                    "#ifndef HWCAP2_I8MM",
                    "#define HWCAP2_I8MM (1UL << 13)",
                    "#endif",
                    "static inline int32_t ivaldi_detect_host_tier(void) {",
                    "    const unsigned long hwcap = getauxval(AT_HWCAP);",
                    "    const unsigned long need_dp =",
                    "        (unsigned long)(HWCAP_ASIMD) | (unsigned long)(HWCAP_CRC32) |",
                    "        (unsigned long)(HWCAP_ATOMICS) | (unsigned long)(HWCAP_FPHP) |",
                    "        (unsigned long)(HWCAP_ASIMDHP) | (unsigned long)(HWCAP_ASIMDRDM) |",
                    "        (unsigned long)(HWCAP_DCPOP) | (unsigned long)(HWCAP_ASIMDDP);",
                    "    if ((hwcap & need_dp) != need_dp) return 1;",
                ]
            )
            if has_arm_sve2:
                lines.extend(
                    [
                        "    if ((hwcap & (unsigned long)(HWCAP_SVE)) != 0UL) {",
                        "        const unsigned long hwcap2 = getauxval(AT_HWCAP2);",
                        "        const unsigned long need_sve2 =",
                        "            (unsigned long)(HWCAP2_SVE2) | (unsigned long)(HWCAP2_SVEI8MM) |",
                        "            (unsigned long)(HWCAP2_I8MM);",
                        "        if ((hwcap2 & need_sve2) == need_sve2) {",
                        "            return 3;",
                        "        }",
                        "    }",
                    ]
                )
            lines.append("    return 2;" if has_arm_dp else "    return 1;")
            lines.extend(
                [
                    "}",
                    "#else",
                    "static inline int32_t ivaldi_detect_host_tier(void) { return 1; }",
                    "#endif",
                    "#else",
                    "static inline int32_t ivaldi_detect_host_tier(void) { return 1; }",
                    "#endif",
                ]
            )
        else:
            lines.append("static inline int32_t ivaldi_detect_host_tier(void) { return 1; }")
    else:
        lines.extend(
            [
                "",
                "#if defined(__x86_64__) || defined(_M_X64)",
                "#if defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)",
                "#include <intrin.h>",
                "static __inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {",
                "    int regs[4];",
                "    __cpuidex(regs, (int)leaf, (int)subleaf);",
                "    out[0] = (uint32_t)regs[0];",
                "    out[1] = (uint32_t)regs[1];",
                "    out[2] = (uint32_t)regs[2];",
                "    out[3] = (uint32_t)regs[3];",
                "}",
                "static __inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {",
                "    return (uint64_t)_xgetbv((unsigned int)idx);",
                "}",
                "#else",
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
                "#endif",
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

        if "x86-64-v4" in tier_by_name:
            lines.extend(
                [
                    "    /* Check x86-64-v4: AVX512F(16), AVX512DQ(17), AVX512CD(28), AVX512BW(30), AVX512VL(31) + XCR0 ZMM/opmask(0xE6) */",
                    "    const uint32_t need_ebx7_v4 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);",
                    "    if (((r7[1] & need_ebx7_v4) == need_ebx7_v4) && ((xcr0 & 0xE6ULL) == 0xE6ULL)) {",
                    "        return 4;",
                    "    }",
                ]
            )

        if "x86-64-v3" in tier_by_name:
            lines.append("    return 3;")
        else:
            lines.append("    return 1;")

        lines.extend(
            [
                "}",
                "#else",
                "static inline int32_t ivaldi_detect_host_tier(void) { return 1; }",
                "#endif",
            ]
        )

    hi_tiers_desc = sorted([t for t in available_tiers if t.level > 1], key=lambda x: -x.level)

    lines.extend(
        [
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

    for t in hi_tiers_desc:
        lines.append(
            f"    if (ivaldi_requested_tier == {t.level}) return {spec.symbol_name}_ivaldi_{t.c_ident}({param_names});"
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
    for t in hi_tiers_desc:
        lines.append(f"    if (tier >= {t.level}) return {spec.symbol_name}_ivaldi_{t.c_ident}({param_names});")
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


def _deterministic_obj_flags(*, target_triple: str | None = None) -> list[str]:
    flags = ["-fno-ident", "-ffile-prefix-map=.=."]
    if is_windows_triple(target_triple):
        flags.append("-mno-incremental-linker-compatible")
    else:
        flags.append("-fPIC")
    return flags


def _normalize_triple_for_compare(triple: str | None) -> str:
    if not triple:
        return ""
    parts = [p for p in triple.strip().lower().split("-") if p]
    if len(parts) >= 3 and parts[1] == "unknown":
        parts.pop(1)
    return "-".join(parts)


def query_clang_provenance(
    *,
    clang_executable: str = "clang",
    target_triple: str | None = None,
) -> tuple[str, str]:
    """Return `(clang_version_line, clang_target_triple)` for lockfile provenance."""
    try:
        proc = subprocess.run(
            [clang_executable, "--version"],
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
        if target_triple and target_triple.strip():
            tp = subprocess.run(
                [clang_executable, f"--target={target_triple.strip()}", "-print-target-triple"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=_LOW_PRIO_FLAGS,
            )
            printed = (tp.stdout or "").strip().splitlines()
            triple = printed[0].strip() if (tp.returncode == 0 and printed and printed[0].strip()) else target_triple.strip()
        else:
            for ln in lines:
                if ln.lower().startswith("target:"):
                    triple = ln.split(":", 1)[1].strip()
                    break
        return ver, triple
    except (OSError, subprocess.SubprocessError):
        return "unknown", (target_triple.strip() if (target_triple and target_triple.strip()) else "unknown")


def try_compile_source_for_tier(
    c_source: str,
    symbol_name: str,
    profile: CompileProfile,
    tier: ISATierSpec,
    *,
    target_triple: str | None = None,
    ndk_root: Path | str | None = None,
) -> tuple[bool, str]:
    """Quickly test whether `c_source` compiles cleanly, passes ISA purity, and has zero mutable/leaked globals on `tier`."""
    if has_forbidden_target_attr(c_source):
        return False, f"Source uses `__attribute__((target(...)))` / `#pragma target`, forbidden on `{tier.name}` tier"
    if tier.name == "generic" and has_unguarded_x86_intrin_include(c_source):
        return (
            False,
            "Source includes x86-only `*intrin.h` outside `#if defined(__x86_64__) / defined(__AVX...)` guard "
            "(breaks `generic` compilation on `aarch64` / non-x86 targets)",
        )
    tc = resolve_toolchain(target_triple=target_triple, ndk_root=ndk_root)
    norm_source = normalize_portable_c_source(c_source)
    with tempfile.TemporaryDirectory(prefix=f"ivaldi_probe_{tier.c_ident}_") as td:
        td_p = Path(td)
        inner_name = f"src_{tier.c_ident}.c"
        wrap_name = f"wrap_{tier.c_ident}.c"
        obj_name = f"tier_{tier.c_ident}.o"
        (td_p / inner_name).write_text(norm_source, encoding="utf-8", newline="\n")
        (td_p / wrap_name).write_text(render_tier_wrapper_c(symbol_name, tier, inner_name), encoding="utf-8", newline="\n")
        cmd = [
            tc.clang_exe,
            "-c",
            "-O3",
            *tc.target_clang_args(),
            *_deterministic_obj_flags(target_triple=tc.target_triple),
            *tier.clang_flags,
            *profile_flags_for_isa_tier(profile, tier, target_triple=tc.target_triple),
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
            bad = find_writable_globals(obj_p, nm_executable=tc.nm_exe, readobj_executable=tc.readobj_exe)
            if bad:
                return False, f"Mutable globals: {', '.join(bad)}"
            audit_tier_extern_symbols(obj_p, f"{symbol_name}_ivaldi_{tier.c_ident}", nm_executable=tc.nm_exe)
            audit_object_isa_tier(obj_p, tier, objdump_executable=tc.objdump_exe)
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
    target_triple: str | None = None,
    ndk_root: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically compile multi-ISA tier sources + runtime dispatcher into `lib<symbol>.a` and `ivaldi.lock.json`.

    `tier_sources` maps `tier_name` (e.g. `"generic"`, `"x86-64-v3"`, `"x86-64-v4"`, `"armv8.2-dotprod"`, `"armv9-sve2"`)
    to `(origin_candidate_id, c_source_text)`.
    """
    if "generic" not in tier_sources:
        raise ValueError("`tier_sources` MUST include a `'generic'` baseline tier implementation")

    tc = resolve_toolchain(target_triple=target_triple, ndk_root=ndk_root)
    arch = tc.arch_family if target_triple is not None else detect_host_arch_family()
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
    dll_nonce = uuid.uuid4().hex[:8]
    dll_ext = ".dll" if tc.is_windows else (".dylib" if tc.is_macos else ".so")
    dll_path = out_dir / f"{spec.symbol_name}_portable_test_{dll_nonce}{dll_ext}"
    ubsan_dll_path = out_dir / f"{spec.symbol_name}_portable_ubsan_{dll_nonce}{dll_ext}"

    for stale in (lib_path, hdr_path, rs_path, lock_path, dll_path, ubsan_dll_path):
        stale.unlink(missing_ok=True)

    tier_records: list[CompiledTierRecord] = []

    try:
        with tempfile.TemporaryDirectory(prefix="ivaldi_portable_stage_") as stage_raw:
            stage = Path(stage_raw)
            det_flags = _deterministic_obj_flags(target_triple=tc.target_triple)
            target_args = tc.target_clang_args()
            ar_members: list[str] = []

            # 1. Compile each ISA tier in isolated relative cwd staging & audit ISA purity + reentrancy + extern symbols
            clang_ver, clang_triple = query_clang_provenance(
                clang_executable=tc.clang_exe,
                target_triple=tc.target_triple,
            )
            math_libs = [] if "msvc" in clang_triple.lower() else ["-lm"]
            for t in selected_tiers:
                origin_cid, c_text = tier_sources[t.name]
                if t.level <= 4 and has_forbidden_target_attr(c_text):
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

                t_prof_flags = profile_flags_for_isa_tier(spec.compile_profile, t, target_triple=tc.target_triple)
                full_flags = ["-O3", *det_flags, *t.clang_flags, *t_prof_flags]
                cmd = [tc.clang_exe, "-c", *target_args, *full_flags, wrap_file, "-o", obj_file]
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

                bad_globals = find_writable_globals(obj_p, nm_executable=tc.nm_exe, readobj_executable=tc.readobj_exe)
                if bad_globals:
                    raise RuntimeError(
                        f"Portable tier `{t.name}` rejected due to mutable static/global state: {', '.join(bad_globals)}"
                    )
                audit_tier_extern_symbols(obj_p, f"{spec.symbol_name}_ivaldi_{t.c_ident}", nm_executable=tc.nm_exe)
                tot_i, xmm_i, ymm_i, zmm_i, br_i = audit_object_isa_tier(obj_p, t, objdump_executable=tc.objdump_exe)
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

            # 2. Compile stateless runtime dispatcher under baseline `generic` ISA!
            generic_tier = get_tier_spec("generic", arch)
            disp_c = render_portable_dispatch_c(
                spec,
                selected_tiers,
                for_shared_dll=False,
                is_windows_target=tc.is_windows,
            )
            (sources_dir / f"{spec.symbol_name}_dispatch.c").write_text(disp_c, encoding="utf-8", newline="\n")
            (stage / "dispatch.c").write_text(disp_c, encoding="utf-8", newline="\n")
            disp_cmd = [
                tc.clang_exe,
                "-c",
                "-O3",
                *target_args,
                *det_flags,
                *generic_tier.clang_flags,
                "dispatch.c",
                "-o",
                "dispatch.o",
            ]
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

            disp_bad = find_writable_globals(disp_obj, nm_executable=tc.nm_exe, readobj_executable=tc.readobj_exe)
            if disp_bad:
                raise RuntimeError(f"Dispatcher object contains unexpected writable globals: {disp_bad}")
            audit_object_isa_tier(disp_obj, generic_tier, objdump_executable=tc.objdump_exe)

            # 3. Deterministic `llvm-ar rcsD` static library packaging
            stage_lib_name = f"lib{spec.symbol_name}.a"
            ar_cmd = [tc.ar_exe, "rcsD", stage_lib_name, "dispatch.o", *ar_members]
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
                pic_flags = [] if tc.is_windows else ["-fPIC"]
                disp_dll_c = render_portable_dispatch_c(
                    spec,
                    selected_tiers,
                    for_shared_dll=True,
                    is_windows_target=tc.is_windows,
                )
                (stage / "dispatch_dll.c").write_text(disp_dll_c, encoding="utf-8", newline="\n")
                d2_proc = subprocess.run(
                    [
                        tc.clang_exe,
                        "-c",
                        "-O3",
                        *target_args,
                        *pic_flags,
                        *generic_tier.clang_flags,
                        "dispatch_dll.c",
                        "-o",
                        "dispatch_dll.o",
                    ],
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
                link_cmd = [tc.clang_exe, "-shared", *target_args, "dispatch_dll.o", *ar_members, "-o", str(dll_path), *math_libs]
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

                # 4b. Multi-tier UBSan DLL so every fallback tier is also UBSan-verified
                ub_flags = (
                    ["-fsanitize=undefined", "-fsanitize-trap=undefined", "-fno-sanitize=vptr,function"]
                    if (not tc.is_host_compatible() or tc.is_android or (not tc.is_windows and not tc.is_macos))
                    else _host_ubsan_flags()
                )
                ub_members: list[str] = []
                for t in selected_tiers:
                    wrap_file = f"tier_{t.c_ident}.c"
                    ub_obj = f"tier_{t.c_ident}_ub.o"
                    t_prof_flags = profile_flags_for_isa_tier(spec.compile_profile, t, target_triple=tc.target_triple)
                    ub_proc = subprocess.run(
                        [
                            tc.clang_exe,
                            "-c",
                            "-O1",
                            "-g",
                            *target_args,
                            *pic_flags,
                            *t.clang_flags,
                            *t_prof_flags,
                            *ub_flags,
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
                        tc.clang_exe,
                        "-shared",
                        *target_args,
                        *ub_flags,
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
            "header_sha256": _sha256_text_lf(hdr_path),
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


def _atomic_promote_staged_files(
    plan: list[tuple[Path, Path]],
    backup_root: Path,
) -> None:
    """Replace destination files atomically with full rollback on mid-promotion failure."""
    # Deduplicate by case-normalized resolved destination path (preserving first-appearance slot, latest staged source)
    dedup_map: dict[str, tuple[Path, Path]] = {}
    for staged_src, final_dst in plan:
        dedup_map[os.path.normcase(str(final_dst.resolve()))] = (staged_src, final_dst)
    unique_plan = list(dedup_map.values())

    backed_up: list[tuple[Path, Path]] = []
    created_new: list[Path] = []
    backup_root.mkdir(parents=True, exist_ok=True)
    try:
        for idx, (staged_src, final_dst) in enumerate(unique_plan):
            final_dst.parent.mkdir(parents=True, exist_ok=True)
            if final_dst.exists():
                bkp = backup_root / f"bkp_{idx}"
                shutil.copy2(final_dst, bkp)
                backed_up.append((final_dst, bkp))
            else:
                created_new.append(final_dst)
            os.replace(staged_src, final_dst)
    except BaseException:
        for new_p in reversed(created_new):
            try:
                new_p.unlink(missing_ok=True)
            except OSError:
                pass
        for dst_p, bkp_p in reversed(backed_up):
            try:
                if bkp_p.is_file():
                    os.replace(bkp_p, dst_p)
            except OSError:
                pass
        raise


def build_from_lockfile(
    lock_path: Path,
    out_dir: Path | None = None,
    *,
    verify: bool = True,
    allow_drift: bool = False,
    expected_lock_sha256: str | None = None,
    target_triple: str | None = None,
    ndk_root: Path | str | None = None,
) -> dict[str, Any]:
    """100% ZERO-LLM atomic, non-destructive offline rebuild & Proof-Carrying Zone-1 verification from `ivaldi.lock.json`.

    Stages all compilation and multi-tier UBSan/Release verification inside a sibling temporary directory first:
    if ANY step fails, existing files in `bundle_dir`/`out_dir` (especially `ivaldi.lock.json` and `lib<sym>.a`)
    remain 100% untouched!
    """
    from .auto_fuzzer import build_auto_guard_cases
    from .float_metrics import compare_kernel_outputs
    from .ir_contract import GenericKernelSpec

    tc = resolve_toolchain(target_triple=target_triple, ndk_root=ndk_root)
    if verify and not tc.is_host_compatible():
        raise RuntimeError(
            f"Live host ctypes verification (`verify=True`) cannot execute cross-compiled target `{tc.target_triple}` "
            f"on host `{detect_host_arch_family()}` ({sys.platform}); pass `verify=False` (SHA-256, compile, "
            f"zero-writable-globals, and ISA purity audits still run) or verify on-device via `AdbEvalRunner`."
        )

    lock_path = lock_path.resolve()
    bundle_dir = lock_path.parent
    target_out = out_dir.resolve() if out_dir is not None else bundle_dir
    in_place = target_out == bundle_dir

    # Read lockfile bytes ONCE into memory, canonicalize LF, verify optional external SHA-256 pin, and parse JSON
    lock_lf_bytes = lock_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    lock_sha256 = _sha256_bytes(lock_lf_bytes)
    if expected_lock_sha256 is not None:
        exp_pin = expected_lock_sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", exp_pin) or lock_sha256 != exp_pin:
            raise RuntimeError(
                f"Lockfile SHA-256 mismatch for `{lock_path}`: expected {expected_lock_sha256!r}, got {lock_sha256}"
            )

    lock_doc = json.loads(lock_lf_bytes.decode("utf-8"))
    if not isinstance(lock_doc, dict) or lock_doc.get("schema") != IVALDI_LOCK_SCHEMA:
        raise ValueError(f"Unsupported lockfile schema: {lock_doc.get('schema') if isinstance(lock_doc, dict) else type(lock_doc)}")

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
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", spec.symbol_name):
        raise RuntimeError(f"Invalid C symbol_name in lockfile spec_snapshot: {spec.symbol_name!r}")

    raw_tiers = lock_doc.get("tiers")
    if not isinstance(raw_tiers, list) or not raw_tiers or not all(isinstance(t, dict) for t in raw_tiers):
        raise RuntimeError("Lockfile `tiers` must be a non-empty list of tier objects")

    all_locked_sources: dict[str, tuple[str, str]] = {}
    verified_tier_lf_bytes: list[tuple[str, bytes]] = []
    seen_tier_names: set[str] = set()
    for t_entry in raw_tiers:
        t_name = t_entry.get("tier")
        t_rel = t_entry.get("source_relpath")
        t_exp_sha = t_entry.get("source_sha256")
        if not isinstance(t_name, str) or not t_name.strip():
            raise RuntimeError(f"Lockfile tier entry missing valid `tier` name: {t_entry!r}")
        if t_name in seen_tier_names:
            raise RuntimeError(f"Lockfile contains duplicate tier entry `{t_name}`")
        seen_tier_names.add(t_name)
        if not isinstance(t_rel, str) or not t_rel.strip() or not isinstance(t_exp_sha, str) or not t_exp_sha.strip():
            raise RuntimeError(f"Lockfile tier `{t_name}` missing `source_relpath` or `source_sha256`")

        src_p = _resolve_contained_relpath(bundle_dir, t_rel, f"tier `{t_name}` source")
        if not src_p.is_file():
            raise FileNotFoundError(f"Locked tier source missing: {src_p}")
        # Read ONCE into memory, canonicalize LF, verify SHA-256, and decode from the verified buffer (zero TOCTOU)
        src_lf = src_p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        actual_sha = _sha256_bytes(src_lf)
        if actual_sha != t_exp_sha:
            raise RuntimeError(
                f"Source SHA-256 tamper/mismatch for `{t_name}` ({src_p}): "
                f"expected {t_exp_sha}, got {actual_sha}"
            )
        all_locked_sources[t_name] = (
            str(t_entry.get("origin_candidate_id", "locked")),
            src_lf.decode("utf-8"),
        )
        verified_tier_lf_bytes.append((t_rel, src_lf))

    cur_ver_early, cur_triple_early = query_clang_provenance(
        clang_executable=tc.clang_exe,
        target_triple=tc.target_triple,
    )
    target_arch = tc.arch_family if target_triple is not None else detect_host_arch_family()
    same_target_triple = (
        True
        if target_triple is None
        else (
            _normalize_triple_for_compare(lock_doc.get("clang_target_triple"))
            == _normalize_triple_for_compare(cur_triple_early)
        )
    )
    if in_place and target_triple is not None and (lock_doc.get("target_arch") != target_arch or not same_target_triple):
        raise RuntimeError(
            f"Cross-target rebuild (`{lock_doc.get('clang_target_triple') or lock_doc.get('target_arch')}` -> "
            f"`{tc.target_triple}`) requires an explicit `out_dir` separate from `{bundle_dir}` to avoid mixing targets in-place."
        )
    supported_tier_names = {t.name for t in default_tiers_for_arch(target_arch)}
    tier_sources = {k: v for k, v in all_locked_sources.items() if k in supported_tier_names}
    if "generic" not in tier_sources:
        raise RuntimeError(
            f"Lockfile `{lock_path}` lacks mandatory `generic` tier source required to build on `{target_arch}`"
        )

    cases: list[dict[str, Any]] = []
    ce_lf_bytes: bytes | None = None
    ce_rel = lock_doc.get("zone1_cases_file")
    expected_ce_sha = lock_doc.get("zone1_cases_sha256")
    expected_ce_cnt = lock_doc.get("zone1_case_count")
    if ce_rel:
        if not isinstance(ce_rel, str):
            raise RuntimeError("Lockfile `zone1_cases_file` must be a relative path string")
        ce_p = _resolve_contained_relpath(bundle_dir, ce_rel, "zone1_cases_file")
        if not ce_p.is_file():
            raise FileNotFoundError(f"Locked Zone-1 counterexamples file missing: {ce_p}")
        if not isinstance(expected_ce_sha, str) or not expected_ce_sha.strip():
            raise RuntimeError("Lockfile specifies `zone1_cases_file` without mandatory `zone1_cases_sha256`")
        ce_lf_bytes = ce_p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        ce_sha = _sha256_bytes(ce_lf_bytes)
        if ce_sha != expected_ce_sha:
            raise RuntimeError(
                f"Zone-1 counterexamples SHA-256 mismatch ({ce_p}): expected {expected_ce_sha}, got {ce_sha}"
            )
        parsed_cases = json.loads(ce_lf_bytes.decode("utf-8"))
        if not isinstance(parsed_cases, list) or not all(isinstance(c, dict) for c in parsed_cases):
            raise RuntimeError("Zone-1 counterexamples file must contain a JSON list of case objects")
        cases = parsed_cases
    elif expected_ce_sha is not None:
        raise RuntimeError("Lockfile specifies `zone1_cases_sha256` without `zone1_cases_file`")

    if expected_ce_cnt is not None:
        if isinstance(expected_ce_cnt, bool) or not isinstance(expected_ce_cnt, int) or expected_ce_cnt < 0:
            raise RuntimeError(f"Lockfile `zone1_case_count` must be a non-negative integer, got {expected_ce_cnt!r}")
        if len(cases) != expected_ce_cnt:
            raise RuntimeError(
                f"Lockfile `zone1_case_count` mismatch: lockfile expects {expected_ce_cnt}, loaded {len(cases)}"
            )

    disp_rel = lock_doc.get("dispatch_source")
    orig_disp_lf_bytes: bytes | None = None
    if isinstance(disp_rel, str) and disp_rel.strip():
        disp_src_p = _resolve_contained_relpath(bundle_dir, disp_rel, "dispatch_source")
        if disp_src_p.is_file():
            orig_disp_lf_bytes = disp_src_p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")

    target_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".ivaldi_rebuild_{spec.symbol_name}_",
        dir=str(target_out.parent),
        ignore_cleanup_errors=True,
    ) as stage_out_raw:
        stage_out = Path(stage_out_raw)
        build_kwargs: dict[str, Any] = {
            "spec": spec,
            "tier_sources": tier_sources,
            "out_dir": stage_out,
            "counterexamples": cases if ce_lf_bytes is not None else None,
            "build_test_dll": verify,
        }
        if target_triple is not None or ndk_root is not None:
            build_kwargs["target_triple"] = target_triple
            build_kwargs["ndk_root"] = ndk_root
        built = build_portable_bundle(**build_kwargs)

        verify_summary: dict[str, Any] | None = None
        test_dll = built.get("test_dll")
        ubsan_dll = built.get("ubsan_dll")
        try:
            if verify:
                if test_dll is None or not Path(test_dll).is_file():
                    raise RuntimeError(
                        "Fail-closed lockfile verification error: `verify=True` requested, but `test_dll` was not produced"
                    )
                if ubsan_dll is None or not Path(ubsan_dll).is_file():
                    raise RuntimeError(
                        "Fail-closed lockfile verification error: `verify=True` requested, but `ubsan_dll` was not produced"
                    )
                guards = build_auto_guard_cases(spec)
                cmp_fn = lambda exp, got: compare_kernel_outputs(spec.params, spec.verification, exp, got)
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

        cur_ver, cur_triple = query_clang_provenance(
            clang_executable=tc.clang_exe,
            target_triple=tc.target_triple,
        )
        same_arch = lock_doc.get("target_arch") == target_arch
        same_tiers = set(tier_sources.keys()) == set(all_locked_sources.keys())
        same_target = same_arch and same_tiers and same_target_triple
        same_toolchain = (
            same_target
            and cur_ver == lock_doc.get("clang_version")
            and _normalize_triple_for_compare(cur_triple)
            == _normalize_triple_for_compare(lock_doc.get("clang_target_triple"))
        )
        repro_match = (
            (built["archive_sha256"] == lock_doc.get("archive_sha256"))
            if same_target
            else None
        )
        if same_toolchain and not repro_match and not allow_drift:
            raise RuntimeError(
                f"Deterministic archive SHA-256 drift detected under identical toolchain `{cur_ver}` ({cur_triple}): "
                f"expected {lock_doc.get('archive_sha256')}, got {built['archive_sha256']}"
            )

        # Verification & reproducibility gates passed! Stage and atomically promote artifacts with rollback safety.
        target_out.mkdir(parents=True, exist_ok=True)
        final_lib = _resolve_contained_relpath(target_out, f"lib{spec.symbol_name}.a", "archive_file")
        final_hdr = _resolve_contained_relpath(target_out, f"{spec.symbol_name}.h", "header_file")
        final_rs = _resolve_contained_relpath(target_out, f"{spec.symbol_name}_ffi.rs", "rust_ffi_file")

        promote_plan: list[tuple[Path, Path]] = [
            (Path(built["static_lib"]), final_lib),
            (Path(built["header"]), final_hdr),
            (Path(built["rust_ffi"]), final_rs),
        ]

        if in_place:
            # NEVER overwrite the trusted input `ivaldi.lock.json` or locked sources on an in-place rebuild!
            final_lock = lock_path
        else:
            promote_stage = stage_out / "_promote_verified"
            promote_stage.mkdir(parents=True, exist_ok=True)
            final_lock = _resolve_contained_relpath(target_out, "ivaldi.lock.json", "lockfile")

            if same_target:
                # Write verified in-memory LF buffers (zero TOCTOU re-read, zero CRLF re-copy)
                staged_orig_lock = promote_stage / "ivaldi.lock.json"
                staged_orig_lock.write_bytes(lock_lf_bytes)
                promote_plan.append((staged_orig_lock, final_lock))

                for idx_t, (t_rel, t_bytes) in enumerate(verified_tier_lf_bytes):
                    dst_t = _resolve_contained_relpath(target_out, t_rel, f"destination tier source `{t_rel}`")
                    st_t = promote_stage / f"tier_src_{idx_t}.c"
                    st_t.write_bytes(t_bytes)
                    promote_plan.append((st_t, dst_t))

                if orig_disp_lf_bytes is not None and isinstance(disp_rel, str):
                    dst_disp = _resolve_contained_relpath(target_out, disp_rel, "destination dispatch_source")
                    st_disp = promote_stage / "orig_dispatch.c"
                    st_disp.write_bytes(orig_disp_lf_bytes)
                    promote_plan.append((st_disp, dst_disp))
                else:
                    st_gen_disp = stage_out / "sources" / f"{spec.symbol_name}_dispatch.c"
                    if st_gen_disp.is_file():
                        dst_disp = _resolve_contained_relpath(
                            target_out, f"sources/{spec.symbol_name}_dispatch.c", "destination dispatch_source"
                        )
                        promote_plan.append((st_gen_disp, dst_disp))
            else:
                # Cross-arch rebuild: record explicit cross-arch provenance & origin lockfile SHA-256
                cross_lock_doc = json.loads(Path(built["lockfile"]).read_text(encoding="utf-8"))
                cross_lock_doc["provenance"] = "rebuilt-cross-arch"
                cross_lock_doc["origin_lock_sha256"] = lock_sha256
                Path(built["lockfile"]).write_text(
                    json.dumps(cross_lock_doc, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                promote_plan.append((Path(built["lockfile"]), final_lock))
                for s_item in sorted((stage_out / "sources").iterdir()):
                    dst_s = _resolve_contained_relpath(
                        target_out, f"sources/{s_item.name}", f"destination source `{s_item.name}`"
                    )
                    promote_plan.append((s_item, dst_s))

            if ce_lf_bytes is not None and isinstance(ce_rel, str):
                dst_ce = _resolve_contained_relpath(target_out, ce_rel, "destination zone1_cases_file")
                st_ce = promote_stage / "zone1_cases.json"
                st_ce.write_bytes(ce_lf_bytes)
                promote_plan.append((st_ce, dst_ce))
            elif (stage_out / "zone1_cases.json").is_file():
                dst_ce = _resolve_contained_relpath(target_out, "zone1_cases.json", "destination zone1_cases_file")
                promote_plan.append((stage_out / "zone1_cases.json", dst_ce))

        _atomic_promote_staged_files(promote_plan, stage_out / "_rollback_backup")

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
