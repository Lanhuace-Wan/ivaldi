"""LLVM Back-End Assembly (`.s`) Microarchitecture Superoptimization Pipeline (Route C).

Zero-Spec end-to-end assembly optimization:
  `.c` / `.cpp` / `.rs` / `.ll` / `.bc` / `.s` / Route-A `ivaldi_ir.lock.json`
    -> baseline `default<O3>` `.s`
    -> Function-scoped `.s` splice + Fail-Closed Static Security Gate
    -> Deterministic `llvm-mc` assemble + writable-globals / undefined-symbol audit
    -> Hardware ABI Callee-Saved Register & Stack Sentinel Trampoline (Win64 / SysV / AArch64)
    -> Clean Release wall-clock benchmark + differential checksum parity vs `default<O3>`
    -> `llvm-mca` hot-loop + timeline diagnostics
    -> Zero-LLM deterministic `ivaldi_asm.lock.json` (`ivaldi.asm_lock/v1`)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .evaluator import CPU_EVAL_LOCK
from .ir_pipeline import (
    MCATelemetry,
    _BENCH_PLACEHOLDER_RE,
    _LOCAL_ASM_LABEL_RE,
    _SYMBOL_RE,
    _atomic_write_bytes,
    _checksums_match,
    _is_nonfinite_checksum,
    _parse_bench_sentinel,
    _require_sha256,
    _run_cmd_with_tree_kill,
    _safe_child_path,
    _strip_win_outer_quotes,
    analyze_asm_with_mca,
    compile_ir_with_plan,
    detect_source_language,
    emit_raw_ir,
    extract_function_ir,
    rebuild_from_ir_lockfile,
    resolve_concrete_target_and_cpu,
    sha256_bytes,
    sha256_bytes_lf,
    summarize_ir_module,
    validate_candidate_id,
    validate_link_flags,
    validate_mcpu_mattr,
    validate_opt_plan,
)
from .toolchain import (
    LLVMIRTools,
    TargetToolchain,
    find_writable_globals,
    is_macos_triple,
    is_windows_triple,
    resolve_llvm_ir_tools,
    resolve_rustc_tool,
    resolve_toolchain,
)

# ---------------------------------------------------------------------------
# Function-Scoped `.s` Span Extraction & Safe Splicing
# ---------------------------------------------------------------------------

_GLOBAL_LABEL_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_$.]*):(?:\s|$)")
_ANY_LABEL_PREFIX_RE = re.compile(r'^([A-Za-z0-9_.$"]+):')
_SECTION_SWITCH_RE = re.compile(
    r"^\s*\.(?:section|text|data|bss|rdata|rodata|pushsection|popsection|previous|subsection)\b",
    re.IGNORECASE,
)
_TRIPLE_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{1,127}")
_WHOLE_FILE_FORBIDDEN_DIRECTIVES_RE = re.compile(
    r"^\s*\.(?:incbin|include|macro|endm|rept|irp|irpc|altmacro|reloc|init_array|fini_array|ctors|dtors|mod_init_func|mod_term_func)\b",
    re.IGNORECASE,
)
_OBJDUMP_FORBIDDEN_X86_MNEMS = frozenset(
    {
        "syscall", "sysenter", "sysexit", "sysret", "sysretq", "int", "int1", "int3", "into",
        "ud0", "ud1", "ud2", "hlt", "cli", "sti", "in", "inb", "inw", "inl", "out", "outb", "outw", "outl",
        "rdmsr", "wrmsr", "rdpmc", "cpuid", "xgetbv", "xsetbv", "lgdt", "lidt", "lldt", "ltr", "lmsw",
        "invlpg", "invpcid", "wbinvd", "invd", "swapgs", "iret", "iretd", "iretq", "ljmp", "lcall",
        "wrfsbase", "wrgsbase", "rdfsbase", "rdgsbase", "ldmxcsr", "vldmxcsr", "fldcw",
        "fxrstor", "fxrstor64", "xrstor", "xrstor64", "vmcall", "vmlaunch", "vmresume", "vmxoff", "vmxon",
        "std",
    }
)
_OBJDUMP_FORBIDDEN_ARM64_MNEMS = frozenset(
    {
        "svc", "hvc", "smc", "brk", "hlt", "dcps1", "dcps2", "dcps3", "drps", "eret", "eretaa", "eretab",
        "mrs", "msr", "sys", "sysl", "ic", "dc", "at", "tlbi", "udf",
        "br", "braa", "brab", "braaz", "brabz", "blr", "blraa", "blrab", "blraaz", "blrabz",
    }
)
_OBJDUMP_FORBIDDEN_SECTIONS = frozenset(
    {".init_array", ".fini_array", ".ctors", ".dtors", "__mod_init_func", "__mod_term_func"}
)
_FUNC_TRAILER_RE = re.compile(r"^\s*\.(?:seh_endproc|cfi_endproc|size)\b", re.IGNORECASE)
_X86_CALL_JMP_RE = re.compile(
    r"^(?:callq?|jmpq?|j[a-z]{1,4})\s+([^\s#/;]+)",
    re.IGNORECASE,
)
_ARM64_CALL_JMP_RE = re.compile(
    r"^(?:bl|b(?:\.[a-z]{2})?)\s+([^\s#/;]+)",
    re.IGNORECASE,
)
_RODATA_LABEL_RE = re.compile(r"^(\.?L(?:CPI|C|cst|str)[A-Za-z0-9_$.]*):(?:\s|$)")


@dataclass(frozen=True)
class AsmFunctionSpan:
    """Exact slice of a single function inside a `.s` module, preserving surrounding constant pools & metadata."""

    symbol_name: str  # Logical C/Rust symbol (without Mach-O leading `_`)
    asm_symbol: str   # Actual label emitted in `.s` (`sym` or `_sym`)
    start_line: int   # Inclusive 0-based line index of `{asm_symbol}:`
    end_line: int     # Exclusive 0-based line index
    prefix_text: str
    func_text: str
    suffix_text: str
    allowed_external_calls: frozenset[str] = field(default_factory=frozenset)
    rodata_context: str = ""


def _strip_asm_comment(line: str, arch_family: str) -> str:
    """Strip `# ...` / `// ...` comments while ignoring quoted strings."""
    in_q: str | None = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_q:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_q:
                in_q = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_q = ch
            i += 1
            continue
        if ch == "#" and arch_family != "aarch64":
            return line[:i]
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            return line[:i]
        if ch == ";" and arch_family == "aarch64":
            return line[:i]
        i += 1
    return line


def _split_asm_statements(code_no_comment: str) -> list[str]:
    """Split GAS `;`-separated statements on a single line outside quotes (critical on x86_64!)."""
    out: list[str] = []
    cur: list[str] = []
    in_q: str | None = None
    i = 0
    n = len(code_no_comment)
    while i < n:
        ch = code_no_comment[i]
        if in_q:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                cur.append(code_no_comment[i])
            elif ch == in_q:
                in_q = None
        else:
            if ch in ('"', "'"):
                in_q = ch
                cur.append(ch)
            elif ch == ";":
                seg = "".join(cur).strip()
                if seg:
                    out.append(seg)
                cur = []
            else:
                cur.append(ch)
        i += 1
    seg = "".join(cur).strip()
    if seg:
        out.append(seg)
    return out


def _extract_external_call_targets(func_lines: list[str], arch_family: str, asm_symbol: str) -> frozenset[str]:
    targets: set[str] = set()
    call_re = _ARM64_CALL_JMP_RE if arch_family == "aarch64" else _X86_CALL_JMP_RE
    for raw_ln in func_lines:
        code = _strip_asm_comment(raw_ln, arch_family)
        for stmt in _split_asm_statements(code):
            if stmt.startswith(".") or stmt.endswith(":"):
                continue
            m = call_re.match(stmt)
            if not m:
                continue
            tgt = m.group(1).strip()
            if not tgt or tgt.startswith("*") or tgt.startswith("%"):
                continue
            if _LOCAL_ASM_LABEL_RE.match(tgt):
                continue
            clean = tgt.split("@", 1)[0]
            if clean and clean != asm_symbol:
                targets.add(clean)
    return frozenset(targets)


def _extract_rodata_context(prefix_lines: list[str], max_lines: int = 40) -> str:
    """Extract constant-pool snippets (`.LCPI...`) defined before the function so the LLM knows their exact values."""
    out: list[str] = []
    capturing = False
    for ln in prefix_lines:
        if _RODATA_LABEL_RE.match(ln):
            capturing = True
            out.append(ln)
            continue
        if capturing:
            if _SECTION_SWITCH_RE.match(ln) or _GLOBAL_LABEL_LINE_RE.match(ln):
                capturing = False
                continue
            out.append(ln)
            if len(out) >= max_lines:
                break
    return "\n".join(out)


def detect_primary_asm_symbol(asm_text: str) -> str:
    """Detect the first global text function label inside a `.s` file."""
    lines = asm_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    globl_syms: list[str] = []
    for ln in lines:
        gm = re.match(r"^\s*\.(?:globl|global)\s+([A-Za-z_][A-Za-z0-9_$.]*)", ln)
        if gm:
            s = gm.group(1)
            if not s.startswith("@"):
                globl_syms.append(s)
    for sym in globl_syms:
        if any(re.match(rf"^{re.escape(sym)}:(?:\s|$)", ln) for ln in lines):
            return sym.lstrip("_") if sym.startswith("_") and not sym.startswith("__") else sym
    for ln in lines:
        m = _GLOBAL_LABEL_LINE_RE.match(ln)
        if m and not _LOCAL_ASM_LABEL_RE.match(m.group(1)):
            s = m.group(1)
            return s.lstrip("_") if s.startswith("_") and not s.startswith("__") else s
    raise ValueError("Could not detect any function symbol in `.s` input; pass `--func <symbol>` explicitly.")


def extract_asm_function_span(
    asm_text: str,
    symbol_name: str,
    *,
    arch_family: str = "x86_64",
) -> AsmFunctionSpan:
    """Locate and extract the exact function body span for `symbol_name` inside `.s` text."""
    if not isinstance(symbol_name, str) or not _SYMBOL_RE.fullmatch(symbol_name):
        raise ValueError(f"Invalid assembly symbol name: {symbol_name!r}")
    norm = asm_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.splitlines()
    candidates = {symbol_name, f"_{symbol_name}"}

    start_idx = -1
    asm_sym = ""
    for idx, ln in enumerate(lines):
        m = _GLOBAL_LABEL_LINE_RE.match(ln)
        if m and m.group(1) in candidates:
            start_idx = idx
            asm_sym = m.group(1)
            break
    if start_idx < 0:
        raise ValueError(f"Function symbol `{symbol_name}` not found in assembly text")

    end_idx = len(lines)
    i = start_idx + 1
    while i < len(lines):
        ln = lines[i]
        if _FUNC_TRAILER_RE.match(ln):
            # Consume this trailer (`.seh_endproc` / `.cfi_endproc` / `.size`) and any immediately following trailer lines
            end_idx = i + 1
            while end_idx < len(lines) and (
                _FUNC_TRAILER_RE.match(lines[end_idx])
                or (lines[end_idx].strip().startswith(("#", "//")) and "End function" in lines[end_idx])
            ):
                end_idx += 1
            break
        if _SECTION_SWITCH_RE.match(ln):
            end_idx = i
            break
        gm = _GLOBAL_LABEL_LINE_RE.match(ln)
        if gm and not _LOCAL_ASM_LABEL_RE.match(gm.group(1)):
            end_idx = i
            break
        i += 1

    prefix_lines = lines[:start_idx]
    func_lines = lines[start_idx:end_idx]
    suffix_lines = lines[end_idx:]

    prefix_text = ("\n".join(prefix_lines) + "\n") if prefix_lines else ""
    func_text = "\n".join(func_lines) + "\n"
    suffix_text = ("\n".join(suffix_lines) + "\n") if suffix_lines else ""
    ext_calls = _extract_external_call_targets(func_lines, arch_family, asm_sym)
    rodata = _extract_rodata_context(prefix_lines)

    return AsmFunctionSpan(
        symbol_name=symbol_name,
        asm_symbol=asm_sym,
        start_line=start_idx,
        end_line=end_idx,
        prefix_text=prefix_text,
        func_text=func_text,
        suffix_text=suffix_text,
        allowed_external_calls=ext_calls,
        rodata_context=rodata,
    )


# ---------------------------------------------------------------------------
# Fail-Closed Static Assembly Security & Purity Gate
# ---------------------------------------------------------------------------

_ALLOWED_BODY_DIRECTIVES: frozenset[str] = frozenset(
    {
        ".p2align",
        ".balign",
        ".align",
        ".seh_proc",
        ".seh_pushreg",
        ".seh_stackalloc",
        ".seh_savereg",
        ".seh_savexmm",
        ".seh_setframe",
        ".seh_endprologue",
        ".seh_startepilogue",
        ".seh_endepilogue",
        ".seh_endproc",
        ".seh_pushframe",
        ".cfi_startproc",
        ".cfi_endproc",
        ".cfi_def_cfa",
        ".cfi_def_cfa_offset",
        ".cfi_def_cfa_register",
        ".cfi_offset",
        ".cfi_rel_offset",
        ".cfi_restore",
        ".cfi_restore_state",
        ".cfi_remember_state",
        ".cfi_adjust_cfa_offset",
        ".cfi_register",
        ".cfi_same_value",
        ".size",
    }
)

_FORBIDDEN_X86_MNEMONICS: frozenset[str] = frozenset(
    {
        "syscall",
        "sysenter",
        "sysexit",
        "sysret",
        "sysretq",
        "int",
        "int1",
        "int3",
        "into",
        "ud0",
        "ud1",
        "ud2",
        "hlt",
        "cli",
        "sti",
        "in",
        "inb",
        "inw",
        "inl",
        "out",
        "outb",
        "outw",
        "outl",
        "ins",
        "insb",
        "insw",
        "insl",
        "insd",
        "outs",
        "outsb",
        "outsw",
        "outsl",
        "outsd",
        "rdmsr",
        "wrmsr",
        "rdmsrlist",
        "wrmsrlist",
        "wrmsrns",
        "rdpmc",
        "rdtsc",
        "rdtscp",
        "cpuid",
        "xgetbv",
        "xsetbv",
        "lgdt",
        "lidt",
        "lldt",
        "ltr",
        "lmsw",
        "sgdt",
        "sidt",
        "sldt",
        "str",
        "smsw",
        "invlpg",
        "invpcid",
        "wbinvd",
        "invd",
        "swapgs",
        "iret",
        "iretd",
        "iretq",
        "ljmp",
        "ljmpq",
        "lcall",
        "lcallq",
        "lret",
        "lretq",
        "far",
        "enter",
        "wrfsbase",
        "wrgsbase",
        "rdfsbase",
        "rdgsbase",
        "ldmxcsr",
        "vldmxcsr",
        "fldcw",
        "fxrstor",
        "fxrstor64",
        "xrstor",
        "xrstor64",
        "xrstors",
        "xrstors64",
        "clac",
        "stac",
        "monitor",
        "mwait",
        "vmcall",
        "vmlaunch",
        "vmresume",
        "vmxoff",
        "vmxon",
        "encls",
        "enclu",
        "enclv",
        "xbegin",
        "xend",
        "xabort",
        "std",
    }
)

_FORBIDDEN_ARM64_MNEMONICS: frozenset[str] = frozenset(
    {
        "svc",
        "hvc",
        "smc",
        "brk",
        "hlt",
        "dcps1",
        "dcps2",
        "dcps3",
        "drps",
        "eret",
        "eretaa",
        "eretab",
        "mrs",
        "msr",
        "sys",
        "sysl",
        "ic",
        "dc",
        "at",
        "tlbi",
        "udf",
        "br",
        "braa",
        "brab",
        "braaz",
        "brabz",
        "blr",
        "blraa",
        "blrab",
        "blraaz",
        "blrabz",
    }
)

_X86_SEG_OVERRIDE_RE = re.compile(r"%[cdefgs]s\s*:", re.IGNORECASE)
_X86_INDIRECT_CF_RE = re.compile(r"^(?:call[qlw]?|jmp[qlw]?)\s+.*\*", re.IGNORECASE)
_X86_BRANCH_OR_CALL_RE = re.compile(r"^(?:call[qlw]?|jmp[qlw]?|j[a-z]{1,4}|loop(?:ne|nz|e|z)?)\s+([^\s,]+)", re.IGNORECASE)
_ARM64_BRANCH_OR_CALL_RE = re.compile(r"^(?:bl|b(?:\.[a-z]{2})?|cbn?z|tbn?z)\s+(?:[^,]+,\s*)*([^\s,]+)", re.IGNORECASE)
_MNEMONIC_PREFIXES_X86 = frozenset({"lock", "rep", "repe", "repz", "repne", "repnz", "bnd", "notrack", "data16", "rex64"})


def _validate_target_triple(triple: str) -> str:
    t = (triple or "").strip()
    if not t or t.startswith("-") or not _TRIPLE_RE.fullmatch(t):
        raise ValueError(f"Invalid LLVM `target_triple`: {triple!r}")
    return t


def _validate_whole_asm_safety(full_asm: str, arch_family: str) -> None:
    """Whole-file defense-in-depth gate before `llvm-mc`: blocks `.incbin`/`.include`/`.macro`/constructor sections anywhere."""
    norm = full_asm.replace("\r\n", "\n").replace("\r", "\n")
    if "\x00" in norm:
        raise ValueError("Assembly file contains NUL byte")
    for lineno, raw_ln in enumerate(norm.splitlines(), 1):
        code = _strip_asm_comment(raw_ln, arch_family)
        if not code.strip():
            continue
        for stmt in _split_asm_statements(code):
            if _WHOLE_FILE_FORBIDDEN_DIRECTIVES_RE.match(stmt):
                raise ValueError(f"Forbidden whole-file assembly directive on line {lineno}: `{stmt[:80]}`")
            low = stmt.lower()
            if low.startswith(".section") and any(sec in low for sec in _OBJDUMP_FORBIDDEN_SECTIONS):
                raise ValueError(f"Forbidden constructor/init section on line {lineno}: `{stmt[:80]}`")


def validate_asm_candidate(
    func_asm: str,
    *,
    asm_symbol: str,
    arch_family: str = "x86_64",
    allowed_external_calls: frozenset[str] = frozenset(),
) -> str:
    """Strictly validate a rewritten `.s` function block fail-closed before assembling.

    Blocks arbitrary directives (`.incbin`, `.byte`, `.section`, `.macro`, `=`), numeric/quoted labels,
    unknown prefixes (`addr32`, `{vex}`, `rex.W`), privileged/system/trap instructions (`syscall`, `int`,
    `svc`, `ldmxcsr`, `std`, segment overrides), indirect branches/calls, and unauthorized external calls.
    """
    if not isinstance(func_asm, str):
        raise ValueError("Candidate assembly must be a string")
    norm = func_asm.replace("\r\n", "\n").replace("\r", "\n")
    if "\x00" in norm:
        raise ValueError("Candidate assembly contains NUL byte")
    if len(norm) > 131072:
        raise ValueError(f"Candidate assembly exceeds 128 KB limit ({len(norm)} bytes)")
    lines = norm.splitlines()
    if len(lines) > 2500:
        raise ValueError(f"Candidate assembly exceeds 2500-line limit ({len(lines)} lines)")

    seen_entry_label = False
    insn_count = 0

    for lineno, raw_ln in enumerate(lines, 1):
        if any((ord(ch) < 32 and ch not in ("\t",)) or ord(ch) == 127 for ch in raw_ln):
            raise ValueError(f"Forbidden control character on line {lineno}")
        code = _strip_asm_comment(raw_ln, arch_family)
        if not code.strip():
            continue

        for stmt in _split_asm_statements(code):
            # Reject symbol assignment syntax (`foo = 0x1234`) inside function body
            if "=" in stmt and not stmt.startswith("."):
                raise ValueError(f"Forbidden symbol assignment `=` on line {lineno}: `{stmt[:80]}`")

            # Strip any leading label(s), including numeric (`1:`), quoted (`"x":`), or no-space (`LBB0_1:nop`)
            while True:
                lm = _ANY_LABEL_PREFIX_RE.match(stmt)
                if not lm:
                    break
                lbl = lm.group(1)
                if lbl.isdigit() or '"' in lbl:
                    raise ValueError(f"Forbidden numeric/quoted local label `{lbl}:` on line {lineno}")
                if lbl == asm_symbol:
                    if seen_entry_label:
                        raise ValueError(f"Duplicate function entry label `{asm_symbol}:` on line {lineno}")
                    seen_entry_label = True
                elif not _LOCAL_ASM_LABEL_RE.match(lbl):
                    raise ValueError(
                        f"Disallowed non-local label `{lbl}:` on line {lineno} "
                        f"(only `{asm_symbol}:` and local `.L...`/`LBB...` labels are permitted)"
                    )
                stmt = stmt[lm.end() :].strip()
                if not stmt:
                    break
            if not stmt:
                continue

            # Directives
            if stmt.startswith("."):
                parts = stmt.split(None, 1)
                directive = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""
                if directive not in _ALLOWED_BODY_DIRECTIVES:
                    raise ValueError(f"Forbidden assembly directive `{directive}` on line {lineno}")
                if directive == ".p2align":
                    p_parts = [p.strip() for p in arg.split(",")]
                    if not p_parts or not p_parts[0].isdigit() or not (0 <= int(p_parts[0]) <= 6):
                        raise ValueError(f"Invalid `.p2align` operand `{arg}` on line {lineno} (expected 0..6)")
                    for extra in p_parts[1:]:
                        if extra and not re.fullmatch(r"(?:0x[0-9a-fA-F]{1,4}|\d{1,4})", extra):
                            raise ValueError(f"Invalid `.p2align` extra operand `{extra}` on line {lineno}")
                elif directive in (".balign", ".align"):
                    first = arg.split(",", 1)[0].strip()
                    if not first.isdigit() or not (0 <= int(first) <= 64):
                        raise ValueError(f"Invalid `{directive}` operand `{arg}` on line {lineno} (expected 0..64)")
                elif directive == ".seh_proc":
                    if arg != asm_symbol:
                        raise ValueError(f"`.seh_proc` target `{arg}` must match `{asm_symbol}` on line {lineno}")
                elif directive == ".size":
                    first = arg.split(",", 1)[0].strip()
                    if first != asm_symbol:
                        raise ValueError(f"`.size` symbol `{first}` must match `{asm_symbol}` on line {lineno}")
                continue

            # Instructions: reject GAS encoding override prefixes like `{vex}`, `{evex}`, `{disp32}`
            if stmt.startswith("{"):
                raise ValueError(f"Forbidden encoding prefix `{{...}}` on line {lineno}: `{stmt[:80]}`")

            tokens = stmt.split()
            if not tokens:
                continue
            idx = 0
            if arch_family == "x86_64":
                while idx < len(tokens) and tokens[idx].lower() in _MNEMONIC_PREFIXES_X86:
                    idx += 1
                if idx >= len(tokens):
                    raise ValueError(f"Dangling instruction prefix `{stmt}` on line {lineno}")
            mnem = tokens[idx].lower()
            rest_stmt = " ".join(tokens[idx:])

            if arch_family == "x86_64":
                # Block unknown x86 prefixes (`addr32`, `data32`, `rex*`, `fs`, `gs`, `xacquire`, `xrelease`)
                if mnem in ("addr32", "addr16", "data32", "cs", "ds", "es", "fs", "gs", "ss", "xacquire", "xrelease") or mnem.startswith("rex"):
                    raise ValueError(f"Forbidden x86 prefix `{mnem}` on line {lineno}: `{stmt[:80]}`")
                # Check EVERY bare identifier token in the statement against forbidden mnemonics too
                if mnem in _FORBIDDEN_X86_MNEMONICS:
                    raise ValueError(f"Forbidden x86_64 instruction `{mnem}` on line {lineno}")
                if _X86_SEG_OVERRIDE_RE.search(rest_stmt):
                    raise ValueError(f"Forbidden segment register override on line {lineno}: `{stmt}`")
                if _X86_INDIRECT_CF_RE.match(rest_stmt):
                    raise ValueError(f"Forbidden indirect call/jump on line {lineno}: `{stmt}`")
                bm = _X86_BRANCH_OR_CALL_RE.match(rest_stmt)
                if bm:
                    tgt = bm.group(1).strip()
                    if not _LOCAL_ASM_LABEL_RE.match(tgt):
                        clean_tgt = tgt.split("@", 1)[0]
                        if clean_tgt != asm_symbol and clean_tgt not in allowed_external_calls:
                            raise ValueError(
                                f"Disallowed external branch/call target `{tgt}` on line {lineno} "
                                f"(allowed baseline targets: {sorted(allowed_external_calls)})"
                            )
            elif arch_family == "aarch64":
                if mnem in _FORBIDDEN_ARM64_MNEMONICS:
                    raise ValueError(f"Forbidden AArch64 instruction `{mnem}` on line {lineno}")
                bm = _ARM64_BRANCH_OR_CALL_RE.match(rest_stmt)
                if bm:
                    tgt = bm.group(1).strip()
                    if not _LOCAL_ASM_LABEL_RE.match(tgt):
                        clean_tgt = tgt.split("@", 1)[0]
                        if clean_tgt != asm_symbol and clean_tgt not in allowed_external_calls:
                            raise ValueError(
                                f"Disallowed external branch/call target `{tgt}` on line {lineno} "
                                f"(allowed baseline targets: {sorted(allowed_external_calls)})"
                            )
            insn_count += 1

    if not seen_entry_label:
        raise ValueError(f"Candidate assembly missing required entry label `{asm_symbol}:`")
    if insn_count == 0:
        raise ValueError("Candidate assembly contains zero executable instructions")

    return norm.rstrip("\n") + "\n"


def splice_asm_function(
    span: AsmFunctionSpan,
    candidate_func_asm: str,
    *,
    arch_family: str = "x86_64",
    validate: bool = True,
) -> str:
    """Validate and splice a rewritten function body back into the baseline `.s` module context."""
    body = candidate_func_asm.replace("\r\n", "\n").replace("\r", "\n")
    # If the model omitted the entry label on line 1, do NOT silently accept — validation enforces explicit label
    if validate:
        body = validate_asm_candidate(
            body,
            asm_symbol=span.asm_symbol,
            arch_family=arch_family,
            allowed_external_calls=span.allowed_external_calls,
        )
    else:
        body = body.rstrip("\n") + "\n"
    return span.prefix_text + body + span.suffix_text


# ---------------------------------------------------------------------------
# Symbol Renaming & Hardware ABI Callee-Saved Sentinel Trampoline
# ---------------------------------------------------------------------------

def rename_asm_symbol(full_asm: str, old_asm_sym: str, new_asm_sym: str, *, arch_family: str = "x86_64") -> str:
    """Rename a function symbol cleanly across `.s` metadata (`.def`/`.globl`/`.type`/`.size`/`.seh_proc`) and label/calls."""
    norm = full_asm.replace("\r\n", "\n").replace("\r", "\n")
    sym_re = re.compile(rf"(?<![A-Za-z0-9_$.@]){re.escape(old_asm_sym)}(?![A-Za-z0-9_$.])")
    out_lines: list[str] = []
    for ln in norm.splitlines():
        s = ln.lstrip()
        # Never touch `.file "..."` or `.asciz "..."` debug strings!
        if s.startswith((".file", ".asciz", ".ascii", ".string", ".ident")):
            out_lines.append(ln)
            continue
        # Only rename outside comments
        code = _strip_asm_comment(ln, arch_family)
        comment = ln[len(code) :]
        out_lines.append(sym_re.sub(new_asm_sym, code) + comment)
    return "\n".join(out_lines) + "\n"


def generate_abi_reporter_c() -> str:
    """Tiny C helper linked ONLY into the ABI-check binary (never into candidate `.o` or timed Release binary)."""
    return """
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <process.h>
#define IVALDI_EXIT(code) _exit(code)
#else
#include <unistd.h>
#define IVALDI_EXIT(code) _exit(code)
#endif

volatile uint64_t __ivaldi_expected_rsp = 0;

void __ivaldi_abi_violation(uint64_t mask) {
    static const char* const names[24] = {
        "rsp/sp", "DF", "MXCSR/FPCR",
        "rbx/x19", "rbp/x20", "rdi/x21", "rsi/x22",
        "r12/x23", "r13/x24", "r14/x25", "r15/x26",
        "xmm6/x27", "xmm7/x28", "xmm8/x29", "xmm9/d8",
        "xmm10/d9", "xmm11/d10", "xmm12/d11", "xmm13/d12",
        "xmm14/d13", "xmm15/d14", "d15", "res22", "res23"
    };
    fprintf(stderr, "IVALDI_ABI_VIOLATION: clobbered=[");
    int first = 1;
    for (int i = 0; i < 24; ++i) {
        if (mask & (1ULL << i)) {
            if (!first) fprintf(stderr, ", ");
            fprintf(stderr, "%s", names[i]);
            first = 0;
        }
    }
    fprintf(stderr, "] mask=0x%llx\\n", (unsigned long long)mask);
    fflush(stderr);
    IVALDI_EXIT(86);
}
""".lstrip()


def generate_abi_trampoline_asm(
    *,
    exported_symbol: str,
    target_impl_symbol: str = "__ivaldi_target_impl",
    arch_family: str = "x86_64",
    target_triple: str | None = None,
) -> str:
    """Generate a transparent, signature-agnostic hardware ABI sentinel trampoline `.s`.

    Forwards ALL register arguments + 8 stack arguments untouched, loads distinct golden poison sentinels
    into EVERY callee-saved register, invokes `target_impl_symbol`, and checks RSP/SP, DF, MXCSR/FPCR,
    and every callee-saved register immediately upon return before returning original return registers!
    """
    is_win = is_windows_triple(target_triple)
    is_mac = is_macos_triple(target_triple)
    pfx = "_" if is_mac else ""
    exp = f"{pfx}{exported_symbol}"
    impl = f"{pfx}{target_impl_symbol}"
    fail_fn = f"{pfx}__ivaldi_abi_violation"
    rsp_var = f"{pfx}__ivaldi_expected_rsp"

    if arch_family == "x86_64" and is_win:
        # Windows x64 ABI:
        #   Args: rcx, rdx, r8, r9, xmm0..xmm3 + stack [orig_rsp+40 .. +103]
        #   Volatile non-arg scratch before call: rax, r10, r11, xmm4, xmm5
        #   Callee-saved GPRs: rbx(3), rbp(4), rdi(5), rsi(6), r12(7), r13(8), r14(9), r15(10)
        #   Callee-saved XMMs (low 128b): xmm6(11) .. xmm15(20)
        #   Return regs preserved untouched: rax, rdx, xmm0, xmm1
        # Stack layout:
        #   Entry: rsp % 16 == 8. Push 8 GPRs (64B) -> rsp % 16 == 8.
        #   subq $296, %rsp (296 % 16 == 8) -> rsp % 16 == 0!
        #     [rsp+0..31]    : Win64 32B shadow space for target_impl
        #     [rsp+32..95]   : 8 copied stack args (from [rsp+400..463], i.e. orig_rsp+40..103)
        #     [rsp+96..255]  : saved caller xmm6..xmm15 (10 * 16B, 16B aligned)
        #     [rsp+256..259] : saved caller mxcsr
        #     [rsp+260..263] : post-call mxcsr scratch
        gpr_sentinels = [
            ("rbx", 3, "0x1122334455667781"),
            ("rbp", 4, "0x2233445566778892"),
            ("rdi", 5, "0x33445566778899a3"),
            ("rsi", 6, "0x445566778899aab4"),
            ("r12", 7, "0x5566778899aabbc5"),
            ("r13", 8, "0x66778899aabbccd6"),
            ("r14", 9, "0x778899aabbccdde7"),
            ("r15", 10, "0x8899aabbccddeef8"),
        ]
        lines = [
            "\t.att_syntax",
            "\t.section\t.rdata,\"dr\"",
            "\t.p2align\t4",
            ".L_ivaldi_xmm_sentinels:",
        ]
        for k in range(10):
            lo = 0xA0A1A2A3A4A5A600 + k * 0x11
            hi = 0xB0B1B2B3B4B5B600 + k * 0x17
            lines.append(f"\t.quad\t0x{lo:016x}, 0x{hi:016x}")
        lines.extend(
            [
                "\t.text",
                f"\t.globl\t{exp}",
                "\t.p2align\t4",
                f"{exp}:",
                "\tpushq\t%rbx",
                "\tpushq\t%rbp",
                "\tpushq\t%rdi",
                "\tpushq\t%rsi",
                "\tpushq\t%r12",
                "\tpushq\t%r13",
                "\tpushq\t%r14",
                "\tpushq\t%r15",
                "\tsubq\t$296, %rsp",
            ]
        )
        # Save caller xmm6..xmm15
        for k in range(10):
            lines.append(f"\tmovdqu\t%xmm{6 + k}, {96 + k * 16}(%rsp)")
        lines.append("\tstmxcsr\t256(%rsp)")
        # Copy 8 stack args [orig_rsp+40..+103] -> [rsp+32..+95] using volatile rax (args are in rcx,rdx,r8,r9,xmm0..3)
        for k in range(8):
            lines.append(f"\tmovq\t{400 + k * 8}(%rsp), %rax")
            lines.append(f"\tmovq\t%rax, {32 + k * 8}(%rsp)")
        # Poison callee-saved GPRs & XMMs
        for reg, _, val in gpr_sentinels:
            lines.append(f"\tmovabsq\t${val}, %{reg}")
        lines.append("\tleaq\t.L_ivaldi_xmm_sentinels(%rip), %rax")
        for k in range(10):
            lines.append(f"\tmovdqu\t{k * 16}(%rax), %xmm{6 + k}")
        # Record expected RSP, ensure DF=0, and invoke candidate implementation
        lines.extend(
            [
                "\tcld",
                f"\tmovq\t%rsp, {rsp_var}(%rip)",
                f"\tcallq\t{impl}",
                # Post-call verification (ONLY touch r10=bitmask, r11=scratch, xmm4=scratch; preserve rax/rdx/xmm0/xmm1!)
                "\txorl\t%r10d, %r10d",
                f"\tcmpq\t{rsp_var}(%rip), %rsp",
                "\tje\t.L_abi_rsp_ok",
                "\torq\t$1, %r10",
                f"\tmovq\t{rsp_var}(%rip), %rsp",
                ".L_abi_rsp_ok:",
                "\tpushfq",
                "\tpopq\t%r11",
                "\ttestq\t$0x400, %r11",
                "\tjz\t.L_abi_df_ok",
                "\torq\t$2, %r10",
                "\tcld",
                ".L_abi_df_ok:",
                "\tstmxcsr\t260(%rsp)",
                "\tmovl\t260(%rsp), %r11d",
                "\txorl\t256(%rsp), %r11d",
                "\tandl\t$0xFFC0, %r11d",
                "\tjz\t.L_abi_mxcsr_ok",
                "\torq\t$4, %r10",
                "\tldmxcsr\t256(%rsp)",
                ".L_abi_mxcsr_ok:",
            ]
        )
        for reg, bit, val in gpr_sentinels:
            lines.extend(
                [
                    f"\tmovabsq\t${val}, %r11",
                    f"\tcmpq\t%r11, %{reg}",
                    f"\tje\t.L_abi_ok_{reg}",
                    f"\torq\t${1 << bit}, %r10",
                    f".L_abi_ok_{reg}:",
                ]
            )
        lines.append("\tleaq\t.L_ivaldi_xmm_sentinels(%rip), %r11")
        for k in range(10):
            bit = 11 + k
            lines.extend(
                [
                    f"\tmovdqu\t{k * 16}(%r11), %xmm4",
                    f"\tpcmpeqb\t%xmm{6 + k}, %xmm4",
                    "\tpmovmskb\t%xmm4, %ecx",  # rcx is volatile post-call!
                    "\tcmpl\t$0xFFFF, %ecx",
                    f"\tje\t.L_abi_ok_xmm{6 + k}",
                    f"\torq\t${1 << bit}, %r10",
                    f".L_abi_ok_xmm{6 + k}:",
                ]
            )
        lines.extend(
            [
                "\ttestq\t%r10, %r10",
                "\tjz\t.L_abi_all_ok",
                "\tmovq\t%r10, %rcx",
                f"\tcallq\t{fail_fn}",
                ".L_abi_all_ok:",
            ]
        )
        for k in range(10):
            lines.append(f"\tmovdqu\t{96 + k * 16}(%rsp), %xmm{6 + k}")
        lines.extend(
            [
                "\taddq\t$296, %rsp",
                "\tpopq\t%r15",
                "\tpopq\t%r14",
                "\tpopq\t%r13",
                "\tpopq\t%r12",
                "\tpopq\t%rsi",
                "\tpopq\t%rdi",
                "\tpopq\t%rbp",
                "\tpopq\t%rbx",
                "\tretq",
            ]
        )
        return "\n".join(lines) + "\n"

    if arch_family == "x86_64":
        # System V AMD64 ABI (Linux / macOS):
        #   Args: rdi, rsi, rdx, rcx, r8, r9, xmm0..xmm7 + stack [orig_rsp+8 .. +71]
        #   Volatile scratch before call: r10, r11 (keep rax untouched in case of variadic al!)
        #   Callee-saved GPRs: rbx(3), rbp(4), r12(7), r13(8), r14(9), r15(10)
        # Stack layout:
        #   Entry: rsp % 16 == 8. Push 6 GPRs (48B) -> rsp % 16 == 8.
        #   subq $88, %rsp (88 % 16 == 8) -> rsp % 16 == 0!
        #     [rsp+0..63]  : 8 copied stack args (from [rsp+88+48+8] = [rsp+144..207])
        #     [rsp+64..67] : saved mxcsr
        #     [rsp+68..71] : post-call mxcsr
        gpr_sentinels = [
            ("rbx", 3, "0x1122334455667781"),
            ("rbp", 4, "0x2233445566778892"),
            ("r12", 7, "0x5566778899aabbc5"),
            ("r13", 8, "0x66778899aabbccd6"),
            ("r14", 9, "0x778899aabbccdde7"),
            ("r15", 10, "0x8899aabbccddeef8"),
        ]
        lines = [
            "\t.att_syntax",
            "\t.text",
            f"\t.globl\t{exp}",
            "\t.p2align\t4",
            f"{exp}:",
            "\tpushq\t%rbx",
            "\tpushq\t%rbp",
            "\tpushq\t%r12",
            "\tpushq\t%r13",
            "\tpushq\t%r14",
            "\tpushq\t%r15",
            "\tsubq\t$88, %rsp",
            "\tstmxcsr\t64(%rsp)",
        ]
        for k in range(8):
            lines.append(f"\tmovq\t{144 + k * 8}(%rsp), %r10")
            lines.append(f"\tmovq\t%r10, {k * 8}(%rsp)")
        for reg, _, val in gpr_sentinels:
            lines.append(f"\tmovabsq\t${val}, %{reg}")
        lines.extend(
            [
                "\tcld",
                f"\tmovq\t%rsp, {rsp_var}(%rip)",
                f"\tcallq\t{impl}",
                "\txorl\t%r10d, %r10d",
                f"\tcmpq\t{rsp_var}(%rip), %rsp",
                "\tje\t.L_abi_rsp_ok",
                "\torq\t$1, %r10",
                f"\tmovq\t{rsp_var}(%rip), %rsp",
                ".L_abi_rsp_ok:",
                "\tpushfq",
                "\tpopq\t%r11",
                "\ttestq\t$0x400, %r11",
                "\tjz\t.L_abi_df_ok",
                "\torq\t$2, %r10",
                "\tcld",
                ".L_abi_df_ok:",
                "\tstmxcsr\t68(%rsp)",
                "\tmovl\t68(%rsp), %r11d",
                "\txorl\t64(%rsp), %r11d",
                "\tandl\t$0xFFC0, %r11d",
                "\tjz\t.L_abi_mxcsr_ok",
                "\torq\t$4, %r10",
                "\tldmxcsr\t64(%rsp)",
                ".L_abi_mxcsr_ok:",
            ]
        )
        for reg, bit, val in gpr_sentinels:
            lines.extend(
                [
                    f"\tmovabsq\t${val}, %r11",
                    f"\tcmpq\t%r11, %{reg}",
                    f"\tje\t.L_abi_ok_{reg}",
                    f"\torq\t${1 << bit}, %r10",
                    f".L_abi_ok_{reg}:",
                ]
            )
        lines.extend(
            [
                "\ttestq\t%r10, %r10",
                "\tjz\t.L_abi_all_ok",
                "\tmovq\t%r10, %rdi",
                f"\tcallq\t{fail_fn}",
                ".L_abi_all_ok:",
                "\taddq\t$88, %rsp",
                "\tpopq\t%r15",
                "\tpopq\t%r14",
                "\tpopq\t%r13",
                "\tpopq\t%r12",
                "\tpopq\t%rbp",
                "\tpopq\t%rbx",
                "\tretq",
            ]
        )
        return "\n".join(lines) + "\n"

    if arch_family == "aarch64":
        # AAPCS64 (Linux / Android / macOS ARM64):
        #   Args: x0..x8, q0..q7 + stack [orig_sp+0..+63]
        #   Scratch before call: x9..x15
        #   Callee-saved GPRs: x19..x28, x29(FP), x30(LR); SIMD low 64b: d8..d15
        #   Frame: 240 bytes (16B aligned):
        #     [sp+0..63]    : 8 copied stack args (from [sp+240..303])
        #     [sp+64..159]  : saved x19..x30 (12 * 8B = 96B)
        #     [sp+160..223] : saved d8..d15 (8 * 8B = 64B)
        #     [sp+224..231] : saved fpcr
        # Note: ABI check runs single-threaded under CPU_EVAL_LOCK; expected sp is stored in `__ivaldi_expected_rsp`.
        # This trampoline is linked ONLY into the non-production ABI check binary.
        page_hi = "@PAGE" if is_mac else ""
        page_lo = "@PAGEOFF" if is_mac else ":lo12:"
        load_rsp_addr = (
            [f"\tadrp\tx9, {rsp_var}{page_hi}", f"\tadd\tx9, x9, {rsp_var}{page_lo}"]
            if is_mac
            else [f"\tadrp\tx9, {rsp_var}", f"\tadd\tx9, x9, {page_lo}{rsp_var}"]
        )
        lines = [
            "\t.text",
            f"\t.globl\t{exp}",
            "\t.p2align\t4",
            f"{exp}:",
            "\tsub\tsp, sp, #240",
            "\tstp\tx19, x20, [sp, #64]",
            "\tstp\tx21, x22, [sp, #80]",
            "\tstp\tx23, x24, [sp, #96]",
            "\tstp\tx25, x26, [sp, #112]",
            "\tstp\tx27, x28, [sp, #128]",
            "\tstp\tx29, x30, [sp, #144]",
            "\tstp\td8, d9, [sp, #160]",
            "\tstp\td10, d11, [sp, #176]",
            "\tstp\td12, d13, [sp, #192]",
            "\tstp\td14, d15, [sp, #208]",
            "\tmrs\tx9, fpcr",
            "\tstr\tx9, [sp, #224]",
        ]
        for k in range(0, 8, 2):
            lines.append(f"\tldp\tx9, x10, [sp, #{240 + k * 8}]")
            lines.append(f"\tstp\tx9, x10, [sp, #{k * 8}]")
        # Poison x19..x29 and d8..d15 with distinct deterministic 64-bit patterns
        for idx, reg in enumerate(("x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29")):
            imm = 0x1100 + idx * 0x111
            lines.append(f"\tmovz\t{reg}, #{imm}, lsl #48")
            lines.append(f"\tmovk\t{reg}, #{(imm ^ 0x5A5A) & 0xFFFF}")
        for idx in range(8):
            imm = 0x3300 + idx * 0x111
            lines.append(f"\tmovz\tx9, #{imm}, lsl #48")
            lines.append(f"\tmovk\tx9, #{(imm ^ 0xA5A5) & 0xFFFF}")
            lines.append(f"\tfmov\td{8 + idx}, x9")
        lines.extend(load_rsp_addr)
        lines.extend(
            [
                "\tmov\tx10, sp",
                "\tstr\tx10, [x9]",
                f"\tbl\t{impl}",
                # Post-call check using x9..x12 only (preserve x0,x1,q0..q3!)
                "\tmov\tx10, #0",
            ]
        )
        lines.extend(load_rsp_addr)
        lines.extend(
            [
                "\tldr\tx11, [x9]",
                "\tmov\tx12, sp",
                "\tcmp\tx11, x12",
                "\tb.eq\t.L_abi_sp_ok",
                "\torr\tx10, x10, #1",
                "\tmov\tsp, x11",
                ".L_abi_sp_ok:",
                "\tmrs\tx11, fpcr",
                "\tldr\tx12, [sp, #224]",
                "\tcmp\tx11, x12",
                "\tb.eq\t.L_abi_fpcr_ok",
                "\torr\tx10, x10, #4",
                "\tmsr\tfpcr, x12",
                ".L_abi_fpcr_ok:",
            ]
        )
        for idx, reg in enumerate(("x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29")):
            bit = 3 + idx
            imm = 0x1100 + idx * 0x111
            lines.extend(
                [
                    f"\tmovz\tx11, #{imm}, lsl #48",
                    f"\tmovk\tx11, #{(imm ^ 0x5A5A) & 0xFFFF}",
                    f"\tcmp\t{reg}, x11",
                    f"\tb.eq\t.L_abi_ok_{reg}",
                    f"\tmovz\tx12, #1",
                    f"\torr\tx10, x10, x12, lsl #{bit}",
                    f".L_abi_ok_{reg}:",
                ]
            )
        for idx in range(8):
            bit = 14 + idx
            imm = 0x3300 + idx * 0x111
            lines.extend(
                [
                    f"\tfmov\tx11, d{8 + idx}",
                    f"\tmovz\tx12, #{imm}, lsl #48",
                    f"\tmovk\tx12, #{(imm ^ 0xA5A5) & 0xFFFF}",
                    "\tcmp\tx11, x12",
                    f"\tb.eq\t.L_abi_ok_d{8 + idx}",
                    "\tmovz\tx12, #1",
                    f"\torr\tx10, x10, x12, lsl #{bit}",
                    f".L_abi_ok_d{8 + idx}:",
                ]
            )
        lines.extend(
            [
                "\tcbz\tx10, .L_abi_all_ok",
                "\tmov\tx0, x10",
                f"\tbl\t{fail_fn}",
                ".L_abi_all_ok:",
                "\tldp\td14, d15, [sp, #208]",
                "\tldp\td12, d13, [sp, #192]",
                "\tldp\td10, d11, [sp, #176]",
                "\tldp\td8, d9, [sp, #160]",
                "\tldp\tx29, x30, [sp, #144]",
                "\tldp\tx27, x28, [sp, #128]",
                "\tldp\tx25, x26, [sp, #112]",
                "\tldp\tx23, x24, [sp, #96]",
                "\tldp\tx21, x22, [sp, #80]",
                "\tldp\tx19, x20, [sp, #64]",
                "\tadd\tsp, sp, #240",
                "\tret",
            ]
        )
        return "\n".join(lines) + "\n"

    raise ValueError(f"Unsupported architecture `{arch_family}` for ABI sentinel trampoline")


# ---------------------------------------------------------------------------
# Deterministic Assemble (`llvm-mc` stdin -> stdout) + Binary Purity Audit
# ---------------------------------------------------------------------------

def _query_defined_and_undefined_symbols(
    obj_path: Path,
    *,
    nm_executable: str = "llvm-nm",
) -> tuple[set[str], set[str], set[str], list[str]]:
    """Return `(global_text_syms, all_defined_text_syms, undefined_or_weak_undef_syms, forbidden_syms)` fail-closed."""
    rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(
        [nm_executable, "--no-sort", str(obj_path)],
        timeout=15,
    )
    if err_msg or rc != 0:
        detail = err_msg or (err_b or out_b).decode("utf-8", errors="replace").strip()[:400]
        raise RuntimeError(f"llvm-nm symbol audit failed on `{obj_path}`: {detail}")
    global_text: set[str] = set()
    all_text: set[str] = set()
    undef: set[str] = set()
    forbidden: list[str] = []
    for raw in out_b.decode("utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) == 2:
            kind, sym = parts[0], parts[1]
        elif len(parts) >= 3:
            kind, sym = parts[1], parts[2]
        else:
            continue
        if kind in ("U", "w", "v"):
            undef.add(sym)
        elif kind == "T":
            global_text.add(sym)
            all_text.add(sym)
        elif kind == "t":
            all_text.add(sym)
        elif kind in ("A", "a", "C", "W", "V", "i", "I"):
            forbidden.append(f"{kind}:{sym}")
    return global_text, all_text, undef, forbidden


def _audit_disassembled_object(
    obj_path: Path,
    *,
    objdump_executable: str,
    arch_family: str,
) -> list[str]:
    """Post-assemble machine-code truth gate via `llvm-objdump`: defeats ALL GAS lexer/encoding bypasses!"""
    cmd = [objdump_executable, "-d", "--no-show-raw-insn", str(obj_path)]
    rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd, timeout=20)
    if err_msg or rc != 0:
        detail = err_msg or (err_b or out_b).decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(f"llvm-objdump machine-code audit failed (fail-closed): {detail}")

    violations: list[str] = []
    forb_mnems = _OBJDUMP_FORBIDDEN_ARM64_MNEMS if arch_family == "aarch64" else _OBJDUMP_FORBIDDEN_X86_MNEMS
    for raw_ln in out_b.decode("utf-8", errors="replace").splitlines():
        s = raw_ln.strip()
        if s.startswith("Disassembly of section "):
            sec = s[len("Disassembly of section ") :].rstrip(":").strip().lower()
            if any(bad in sec for bad in _OBJDUMP_FORBIDDEN_SECTIONS):
                violations.append(f"forbidden_section:{sec}")
            continue
        if "\t" not in raw_ln:
            continue
        _, _, insn_part = raw_ln.partition("\t")
        insn_clean = insn_part.split("#", 1)[0].split("//", 1)[0].strip()
        if not insn_clean:
            continue
        toks = insn_clean.split()
        idx = 0
        if arch_family == "x86_64":
            while idx < len(toks) and toks[idx].lower() in _MNEMONIC_PREFIXES_X86:
                idx += 1
        if idx >= len(toks):
            continue
        mnem = toks[idx].lower()
        rest = " ".join(toks[idx:])
        if mnem in forb_mnems:
            violations.append(f"forbidden_insn:{mnem}")
        elif arch_family == "x86_64":
            # `.p2align` emits Intel's standard multi-byte NOP (`nopw %cs:(%rax,%rax)`); exempt pure `nop*` from segment check
            if mnem not in ("nop", "nopw", "nopl", "nopq") and _X86_SEG_OVERRIDE_RE.search(rest):
                violations.append(f"segment_override:{rest[:40]}")
            elif _X86_INDIRECT_CF_RE.match(rest):
                violations.append(f"indirect_cf:{rest[:40]}")
        if len(violations) >= 8:
            break
    return violations


def assemble_s_to_obj(
    asm_text: str,
    obj_out: Path,
    *,
    ir_tools: LLVMIRTools,
    tc: TargetToolchain,
    target_triple: str,
    mcpu: str,
    mattr: str = "",
    expected_symbol: str | None = None,
    allowed_undef_symbols: frozenset[str] | None = None,
    audit_machine_code: bool = True,
) -> tuple[bool, str, str]:
    """Deterministically assemble `.s` via `llvm-mc` (no C preprocessor!), audit symbols, globals, and disassembled machine code.

    Returns `(ok, obj_sha256, error_msg)`.
    """
    target_triple = _validate_target_triple(target_triple)
    mcpu, mattr = validate_mcpu_mattr(mcpu, mattr)
    try:
        _validate_whole_asm_safety(asm_text, tc.arch_family)
    except ValueError as exc:
        return False, "", f"Whole-file assembly safety gate rejected input: {exc}"

    asm_lf = asm_text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8", errors="surrogateescape")

    obj_bytes: bytes
    if ir_tools.mc_exe:
        cmd: list[str] = [ir_tools.mc_exe, f"-triple={target_triple}", "-filetype=obj", "-o", "-"]
        if mcpu:
            cmd.append(f"-mcpu={mcpu}")
        if mattr:
            cmd.append(f"-mattr={mattr}")
        rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd, input_bytes=asm_lf, timeout=30)
        if err_msg:
            return False, "", f"llvm-mc error: {err_msg}"
        if rc != 0:
            detail = (err_b or out_b).decode("utf-8", errors="replace").strip()[:800]
            return False, "", f"llvm-mc assemble failed: {detail}"
        if len(out_b) > 16 * 1024 * 1024:
            return False, "", f"Assembled object exceeds 16 MB limit ({len(out_b)} bytes)"
        obj_bytes = out_b
        _atomic_write_bytes(obj_out, obj_bytes)
    else:
        # Fallback: `clang -c -x assembler` (NEVER `assembler-with-cpp` so `#include` is disabled)
        fd, tmp_s_name = tempfile.mkstemp(prefix=".ivaldi_asm_", suffix=".s", dir=str(obj_out.parent))
        fd_o, tmp_o_name = tempfile.mkstemp(prefix=".ivaldi_obj_", suffix=".o", dir=str(obj_out.parent))
        os.close(fd_o)
        tmp_s, tmp_o = Path(tmp_s_name), Path(tmp_o_name)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(asm_lf)
            cmd = [tc.clang_exe, "-c", "-x", "assembler", f"--target={target_triple}"]
            if mcpu and mcpu != "generic":
                cmd.append(f"-mcpu={mcpu}" if tc.arch_family == "aarch64" else f"-march={mcpu}")
            cmd.extend([str(tmp_s), "-o", str(tmp_o)])
            rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd, timeout=30)
            if err_msg:
                return False, "", f"clang assemble error: {err_msg}"
            if rc != 0:
                detail = (err_b or out_b).decode("utf-8", errors="replace").strip()[:800]
                return False, "", f"clang assemble failed: {detail}"
            obj_bytes = tmp_o.read_bytes()
            _atomic_write_bytes(obj_out, obj_bytes)
        finally:
            tmp_s.unlink(missing_ok=True)
            tmp_o.unlink(missing_ok=True)

    # 1. Fail-closed writable globals audit (zero mutable `.bss`/`.data` state!)
    nm_exe = str(ir_tools.bin_dir / ("llvm-nm.exe" if sys.platform == "win32" else "llvm-nm"))
    ro_exe = str(ir_tools.bin_dir / ("llvm-readobj.exe" if sys.platform == "win32" else "llvm-readobj"))
    od_exe = str(ir_tools.bin_dir / ("llvm-objdump.exe" if sys.platform == "win32" else "llvm-objdump"))
    nm_use = nm_exe if Path(nm_exe).is_file() else tc.nm_exe
    ro_use = ro_exe if Path(ro_exe).is_file() else tc.readobj_exe
    od_use = od_exe if Path(od_exe).is_file() else tc.objdump_exe
    try:
        bad_globals = find_writable_globals(obj_out, nm_executable=nm_use, readobj_executable=ro_use)
    except RuntimeError as exc:
        obj_out.unlink(missing_ok=True)
        return False, "", f"Writable-globals audit failed (fail-closed): {exc}"
    if bad_globals:
        obj_out.unlink(missing_ok=True)
        return False, "", f"Assembly introduced forbidden mutable global/writable section: {', '.join(bad_globals)}"

    # 2. Strict symbol-table audit (exact target symbol only, no extra strong global hijack, no weak/abs/common symbols)
    try:
        global_text, all_text, undef_syms, forb_syms = _query_defined_and_undefined_symbols(obj_out, nm_executable=nm_use)
    except RuntimeError as exc:
        obj_out.unlink(missing_ok=True)
        return False, "", str(exc)

    # Windows COFF llc/clang emits `A:@feat.00` metadata symbol; reject all other A/a/C/W/V/I symbols
    real_forb = [
        fs for fs in forb_syms if not (is_windows_triple(target_triple) and fs in ("A:@feat.00", "a:@feat.00"))
    ]
    if real_forb:
        obj_out.unlink(missing_ok=True)
        return False, "", f"Assembly defines forbidden absolute/common/weak symbols: {real_forb}"

    if expected_symbol:
        exp_exact = f"_{expected_symbol}" if is_macos_triple(target_triple) else expected_symbol
        if exp_exact not in all_text:
            obj_out.unlink(missing_ok=True)
            return False, "", (
                f"Assembled object missing expected function symbol `{exp_exact}` (found: {sorted(all_text)[:8]})"
            )
        extra_globals = global_text - {exp_exact}
        if extra_globals:
            obj_out.unlink(missing_ok=True)
            return False, "", (
                f"Assembly defines unauthorized extra global symbols {sorted(extra_globals)} "
                f"(prevents linker symbol hijacking; only `{exp_exact}` permitted)"
            )

    if allowed_undef_symbols is not None:
        new_undefs = undef_syms - set(allowed_undef_symbols)
        if new_undefs:
            obj_out.unlink(missing_ok=True)
            return False, "", (
                f"Assembly introduced unauthorized external symbol references: {sorted(new_undefs)} "
                f"(baseline allowed: {sorted(allowed_undef_symbols)})"
            )

    # 3. Post-assemble machine-code disassembly audit (defeats ALL GAS syntax/encoding bypasses!)
    if audit_machine_code:
        try:
            mc_violations = _audit_disassembled_object(obj_out, objdump_executable=od_use, arch_family=tc.arch_family)
        except RuntimeError as exc:
            obj_out.unlink(missing_ok=True)
            return False, "", str(exc)
        if mc_violations:
            obj_out.unlink(missing_ok=True)
            return False, "", f"Post-assemble machine-code audit rejected object: {', '.join(mc_violations)}"

    return True, hashlib.sha256(obj_bytes).hexdigest(), ""


# ---------------------------------------------------------------------------
# Enhanced `llvm-mca` Timeline Diagnostics (for Zone 3 LLM Feedback)
# ---------------------------------------------------------------------------

def query_mca_timeline_snippet(
    asm_path: Path,
    *,
    ir_tools: LLVMIRTools,
    symbol_name: str | None,
    arch_family: str,
    target_triple: str,
    mcpu: str,
    mattr: str = "",
    max_lines: int = 26,
) -> str:
    """Capture a compact 2-iteration `llvm-mca --timeline` view for the hottest loop (best-effort)."""
    from .ir_pipeline import _annotate_hot_loop_for_mca, _extract_func_asm_lines

    asm_text = asm_path.read_text(encoding="utf-8", errors="replace")
    fn_lines = _extract_func_asm_lines(asm_text, symbol_name)
    if not fn_lines:
        return ""
    mca_in, _, _ = _annotate_hot_loop_for_mca(fn_lines, arch_family)
    if not mca_in:
        return ""
    cmd = [
        ir_tools.mca_exe,
        "--timeline",
        "--timeline-max-iterations=2",
        "--iterations=4",
        f"-mtriple={target_triple}",
    ]
    if mcpu:
        cmd.append(f"-mcpu={mcpu}")
    if mattr:
        cmd.append(f"-mattr={mattr}")
    rc, out_b, _, err_msg = _run_cmd_with_tree_kill(cmd, input_bytes=mca_in.encode("utf-8"), timeout=20)
    if err_msg or rc != 0:
        return ""
    txt = out_b.decode("utf-8", errors="replace")
    marker = "Timeline view:"
    pos = txt.find(marker)
    if pos < 0:
        return ""
    tl_lines = [ln for ln in txt[pos:].splitlines() if ln.strip()][:max_lines]
    return "\n".join(tl_lines)


# ---------------------------------------------------------------------------
# Baseline Acquisition & Two-Stage Candidate Evaluation (ABI Check + Clean Bench)
# ---------------------------------------------------------------------------

@dataclass
class AsmCandidateResult:
    candidate_id: str
    rationale: str = ""
    assembled: bool = False
    abi_checked: bool = False
    abi_passed: bool = False
    abi_error: str = ""
    error: str = ""
    asm_path: str = ""
    obj_path: str = ""
    asm_sha256: str = ""
    obj_sha256: str = ""
    mca: MCATelemetry = field(default_factory=MCATelemetry)
    mca_timeline: str = ""
    benchmark_mode: str = "static_mca_only"  # "driver" | "bench_cmd" | "static_mca_only"
    benchmark_ok: bool = False
    checksum: str = ""
    checksum_matched: bool = False
    median_ms: float | None = None
    iqr_ms: float | None = None
    throughput: float | None = None
    throughput_unit: str = ""

    @property
    def is_valid(self) -> bool:
        if not self.assembled:
            return False
        if self.benchmark_mode == "static_mca_only":
            return self.mca.ok
        if self.abi_checked and not self.abi_passed:
            return False
        return (
            self.benchmark_ok
            and self.checksum_matched
            and self.median_ms is not None
            and math.isfinite(self.median_ms)
            and self.median_ms > 0.0
        )


def acquire_baseline_asm(
    input_path: Path,
    work_dir: Path,
    *,
    func_name: str | None = None,
    extract_func: bool = False,
    tc: TargetToolchain,
    ir_tools: LLVMIRTools,
    mcpu: str = "native",
    mattr: str = "",
    include_dirs: list[Path] | None = None,
    extra_frontend_flags: list[str] | None = None,
    allow_unverified_ir_lock: bool = False,
) -> tuple[Path, str, str, str, str]:
    """Acquire baseline `.s` from `.s`, Route-A `ivaldi_ir.lock.json`, or `.c`/`.cpp`/`.rs`/`.ll`/`.bc`.

    Returns `(baseline_s_path, source_language, resolved_symbol, concrete_triple, concrete_mcpu)`.
    """
    input_path = Path(input_path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    sfx = input_path.suffix
    if sfx == ".S":
        raise ValueError("Preprocessed `.S` assembly is not supported directly (blocks C `#include`); pass `.s` or `.c`.")
    sfx_low = sfx.lower()
    if sfx_low == ".s":
        text = input_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="surrogateescape")
        resolved_sym = func_name or detect_primary_asm_symbol(text)
        concrete_triple, concrete_mcpu = resolve_concrete_target_and_cpu(tc.target_triple, mcpu, ir_tools)
        out_s = work_dir / "baseline_input.s"
        _atomic_write_bytes(out_s, text.encode("utf-8", errors="surrogateescape"))
        return out_s, "asm", resolved_sym, concrete_triple, concrete_mcpu

    if sfx_low == ".json":
        # Route-A composable handoff: rebuild optimized `.s` directly from `ivaldi_ir.lock.json`!
        doc = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != "ivaldi.ir_lock/v1":
            raise ValueError(f"Unsupported JSON input `{input_path}` (expected `ivaldi.ir_lock/v1`)")
        rebuilt = rebuild_from_ir_lockfile(
            input_path,
            work_dir / "from_route_a",
            llvm_bin_dir=ir_tools.bin_dir,
            allow_drift=allow_unverified_ir_lock,
            allow_unverified=allow_unverified_ir_lock,
        )
        asm_text = Path(rebuilt["asm"]).read_bytes().decode("utf-8", errors="surrogateescape")
        resolved_sym = func_name or str(doc.get("symbol_name", "")).strip() or detect_primary_asm_symbol(asm_text)
        if not _SYMBOL_RE.fullmatch(resolved_sym):
            raise ValueError(f"Invalid `symbol_name` in Route-A lockfile: {resolved_sym!r}")
        concrete_triple = _validate_target_triple(
            str(doc.get("target_triple", "")).strip() or resolve_concrete_target_and_cpu(tc.target_triple, mcpu, ir_tools)[0]
        )
        concrete_mcpu = str(doc.get("mcpu", "")).strip() or resolve_concrete_target_and_cpu(tc.target_triple, mcpu, ir_tools)[1]
        concrete_mcpu, _ = validate_mcpu_mattr(concrete_mcpu, "")
        return Path(rebuilt["asm"]), f"route_a({doc.get('source_language', 'ir')})", resolved_sym, concrete_triple, concrete_mcpu

    # Emit raw IR -> `default<O3>` -> `.s`
    _, concrete_mcpu = resolve_concrete_target_and_cpu(tc.target_triple, mcpu, ir_tools)
    raw_full_ll = work_dir / "raw_full.ll"
    emitted_ll, src_lang = emit_raw_ir(
        input_path,
        raw_full_ll,
        tc=tc,
        ir_tools=ir_tools,
        mcpu=concrete_mcpu,
        include_dirs=include_dirs,
        extra_frontend_flags=extra_frontend_flags,
    )
    if extract_func and func_name:
        raw_ll = extract_function_ir(emitted_ll, func_name, work_dir / "raw_extracted.ll", ir_tools=ir_tools)
    else:
        raw_ll = emitted_ll

    ir_summary = summarize_ir_module(raw_ll, func_name=func_name)
    resolved_sym = func_name or ir_summary["target_function"] or input_path.stem
    concrete_triple, concrete_mcpu = resolve_concrete_target_and_cpu(tc.target_triple, concrete_mcpu, ir_tools, raw_ll=raw_ll)

    o3_plan = validate_opt_plan("default<O3>", [], ["-O3"], "Baseline default<O3> for Route-C assembly")
    ir_res = compile_ir_with_plan(
        raw_ll,
        o3_plan,
        work_dir / "baseline_ir",
        "baseline_o3",
        ir_tools=ir_tools,
        symbol_name=resolved_sym,
        arch_family=tc.arch_family,
        target_triple=concrete_triple,
        mcpu=concrete_mcpu,
        mattr=mattr,
        emit_object=False,
    )
    if not ir_res.compiled:
        raise RuntimeError(f"Failed to generate baseline `default<O3>` assembly: {ir_res.error}")
    return Path(ir_res.asm_path), src_lang, resolved_sym, concrete_triple, concrete_mcpu


def _link_driver_exe(
    *,
    drv: Path,
    obj_paths: list[Path],
    exe_path: Path,
    tc: TargetToolchain,
    clean_link_flags: list[str],
) -> tuple[bool, str, dict[str, str]]:
    drv_lang = detect_source_language(drv)
    env = os.environ.copy()
    if drv_lang in ("c", "cpp"):
        cc = tc.clangxx_exe if drv_lang == "cpp" else tc.clang_exe
        link_cmd = [cc, *tc.target_clang_args(), "-O2", str(drv), *[str(p) for p in obj_paths], "-o", str(exe_path)]
        if not tc.is_windows:
            link_cmd.append("-lm")
        if clean_link_flags:
            link_cmd.extend(clean_link_flags)
    elif drv_lang == "rust":
        rustc_exe, _ = resolve_rustc_tool()
        link_cmd = [rustc_exe, "-C", "opt-level=3", "-C", "panic=abort", str(drv)]
        for p in obj_paths:
            link_cmd.extend(["-C", f"link-arg={p}"])
        if clean_link_flags:
            for fl in clean_link_flags:
                link_cmd.extend(["-C", f"link-arg={fl}"])
        link_cmd.extend(["-o", str(exe_path)])
        if sys.platform == "win32":
            mingw_bin = Path.home() / ".cargo" / "mingw64" / "bin"
            if mingw_bin.is_dir():
                env["PATH"] = str(mingw_bin) + os.pathsep + env.get("PATH", "")
    else:
        return False, f"Unsupported driver language `{drv_lang}` (expected .c/.cpp/.rs)", env

    rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(link_cmd, timeout=45, env=env)
    if err_msg:
        return False, f"Driver link error: {err_msg}", env
    if rc != 0:
        detail = (err_b or out_b).decode("utf-8", errors="replace").strip()[:800]
        return False, f"Driver link failed: {detail}", env
    return True, "", env


def evaluate_asm_candidate(
    span: AsmFunctionSpan,
    candidate_func_asm: str,
    out_dir: Path,
    candidate_id: str,
    *,
    ir_tools: LLVMIRTools,
    tc: TargetToolchain,
    target_triple: str,
    mcpu: str,
    mattr: str = "",
    rationale: str = "",
    allowed_undef_symbols: frozenset[str] | None = None,
    driver_path: Path | None = None,
    bench_cmd_template: str | list[str] | None = None,
    expected_checksum: str | None = None,
    checksum_rtol: float = 1e-4,
    checksum_atol: float = 1e-5,
    extra_link_flags: list[str] | None = None,
    validate_static: bool = True,
    verify_abi: bool = True,
    capture_timeline: bool = False,
    timeout_s: int = 35,
) -> AsmCandidateResult:
    """Full Route-C verification gate:
    1. Static `.s` security & directive/call-graph allowlist (`validate_asm_candidate`)
    2. Deterministic `llvm-mc` assemble + writable-globals & undefined-symbol audit
    3. `llvm-mca` hot-loop (+ optional timeline) analysis
    4. Hardware ABI Callee-Saved Register & Stack Sentinel Trampoline execution (when `--driver` is used)
    5. Clean Release benchmark execution + differential checksum parity against `default<O3>`
    """
    candidate_id = validate_candidate_id(candidate_id)
    target_triple = _validate_target_triple(target_triple)
    mcpu, mattr = validate_mcpu_mattr(mcpu, mattr)
    clean_link_flags = validate_link_flags(extra_link_flags)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = AsmCandidateResult(candidate_id=candidate_id, rationale=(rationale or "").strip()[:300])

    # 1. Static security & splice
    try:
        full_asm = splice_asm_function(
            span,
            candidate_func_asm,
            arch_family=tc.arch_family,
            validate=validate_static,
        )
    except ValueError as exc:
        res.error = f"Static ASM security gate rejected candidate: {exc}"
        return res

    full_asm_bytes = full_asm.encode("utf-8", errors="surrogateescape")
    asm_s = _safe_child_path(out_dir, f"{candidate_id}.s")
    obj_o = _safe_child_path(out_dir, f"{candidate_id}.o")

    with CPU_EVAL_LOCK:
        try:
            _atomic_write_bytes(asm_s, full_asm_bytes)
            res.asm_path = str(asm_s)
            res.asm_sha256 = sha256_bytes_lf(full_asm_bytes)

            # 2. Deterministic assemble + globals/symbol/disassembly audit
            ok_asm, obj_sha, asm_err = assemble_s_to_obj(
                full_asm,
                obj_o,
                ir_tools=ir_tools,
                tc=tc,
                target_triple=target_triple,
                mcpu=mcpu,
                mattr=mattr,
                expected_symbol=span.symbol_name,
                allowed_undef_symbols=allowed_undef_symbols,
                audit_machine_code=validate_static,
            )
            if not ok_asm:
                res.error = asm_err
                return res

            res.assembled = True
            res.obj_path = str(obj_o)
            res.obj_sha256 = obj_sha

            # 3. `llvm-mca` microarchitecture telemetry
            res.mca = analyze_asm_with_mca(
                asm_s,
                ir_tools=ir_tools,
                symbol_name=span.symbol_name,
                arch_family=tc.arch_family,
                target_triple=target_triple,
                mcpu=mcpu,
                mattr=mattr,
            )
            if capture_timeline and res.mca.ok:
                res.mca_timeline = query_mca_timeline_snippet(
                    asm_s,
                    ir_tools=ir_tools,
                    symbol_name=span.symbol_name,
                    arch_family=tc.arch_family,
                    target_triple=target_triple,
                    mcpu=mcpu,
                    mattr=mattr,
                )

            if driver_path is None and bench_cmd_template is None:
                res.benchmark_mode = "static_mca_only"
                res.benchmark_ok = False
                res.checksum_matched = False
                return res

            abi_chk_ref: str | None = None
            if driver_path is not None:
                res.benchmark_mode = "driver"
                drv = Path(driver_path).resolve()
                if not drv.is_file():
                    res.error = f"Benchmark driver not found: {drv}"
                    return res
                exe_sfx = ".exe" if tc.is_windows else ""

                # 4. Hardware ABI Callee-Saved Register & Stack Integrity Trampoline Check!
                if verify_abi:
                    res.abi_checked = True
                    is_mac = is_macos_triple(target_triple)
                    impl_asm_sym = f"{'_' if is_mac else ''}__ivaldi_target_impl"
                    renamed_asm = rename_asm_symbol(
                        full_asm, span.asm_symbol, impl_asm_sym, arch_family=tc.arch_family
                    )
                    renamed_obj = _safe_child_path(out_dir, f"{candidate_id}_abi_impl.o")
                    ok_ren, _, ren_err = assemble_s_to_obj(
                        renamed_asm,
                        renamed_obj,
                        ir_tools=ir_tools,
                        tc=tc,
                        target_triple=target_triple,
                        mcpu=mcpu,
                        mattr=mattr,
                        expected_symbol="__ivaldi_target_impl",
                        audit_machine_code=False,
                    )
                    if not ok_ren:
                        res.abi_error = f"Failed to assemble ABI-renamed candidate: {ren_err}"
                        res.error = res.abi_error
                        return res

                    tramp_asm = generate_abi_trampoline_asm(
                        exported_symbol=span.symbol_name,
                        target_impl_symbol="__ivaldi_target_impl",
                        arch_family=tc.arch_family,
                        target_triple=target_triple,
                    )
                    tramp_obj = _safe_child_path(out_dir, f"{candidate_id}_abi_tramp.o")
                    ok_tr, _, tr_err = assemble_s_to_obj(
                        tramp_asm,
                        tramp_obj,
                        ir_tools=ir_tools,
                        tc=tc,
                        target_triple=target_triple,
                        mcpu=mcpu,
                        mattr=mattr,
                        expected_symbol=span.symbol_name,
                        audit_machine_code=False,
                    )
                    if not ok_tr:
                        res.abi_error = f"Failed to assemble ABI trampoline: {tr_err}"
                        res.error = res.abi_error
                        return res

                    # Cache ABI reporter keyed by (target_triple + reporter source hash) and write atomically
                    rep_src = generate_abi_reporter_c().encode("utf-8")
                    rep_key = sha256_bytes_lf((target_triple + "\n").encode("utf-8") + rep_src)[:12]
                    rep_c = _safe_child_path(out_dir, f"_ivaldi_abi_rep_{rep_key}.c")
                    rep_obj = _safe_child_path(out_dir, f"_ivaldi_abi_rep_{rep_key}.o")
                    if not rep_obj.is_file():
                        _atomic_write_bytes(rep_c, rep_src)
                        fd_ro, tmp_ro_name = tempfile.mkstemp(prefix=".abi_rep_", suffix=".o", dir=str(out_dir))
                        os.close(fd_ro)
                        tmp_ro = Path(tmp_ro_name)
                        try:
                            c_cmd = [tc.clang_exe, *tc.target_clang_args(), "-c", "-O2", str(rep_c), "-o", str(tmp_ro)]
                            if not tc.is_windows:
                                c_cmd.append("-fPIC")
                            rc_r, out_r, err_r, em_r = _run_cmd_with_tree_kill(c_cmd, timeout=25)
                            if em_r or rc_r != 0:
                                detail = em_r or (err_r or out_r).decode("utf-8", errors="replace").strip()[:400]
                                res.abi_error = f"Failed to compile ABI reporter: {detail}"
                                res.error = res.abi_error
                                return res
                            os.replace(tmp_ro, rep_obj)
                        finally:
                            tmp_ro.unlink(missing_ok=True)

                    abi_exe = _safe_child_path(out_dir, f"{candidate_id}_abi_check{exe_sfx}")
                    ok_lk, lk_err, env = _link_driver_exe(
                        drv=drv,
                        obj_paths=[tramp_obj, renamed_obj, rep_obj],
                        exe_path=abi_exe,
                        tc=tc,
                        clean_link_flags=clean_link_flags,
                    )
                    if not ok_lk:
                        res.abi_error = f"ABI trampoline link failed: {lk_err}"
                        res.error = res.abi_error
                        return res

                    rc_a, out_a, err_a, em_a = _run_cmd_with_tree_kill([str(abi_exe)], timeout=timeout_s, env=env)
                    if em_a:
                        res.abi_error = f"ABI trampoline run error: {em_a}"
                        res.error = res.abi_error
                        return res
                    if rc_a != 0:
                        err_txt = (err_a or out_a).decode("utf-8", errors="replace").strip()
                        if "IVALDI_ABI_VIOLATION:" in err_txt or rc_a == 86:
                            res.abi_error = err_txt[:400]
                        else:
                            res.abi_error = f"ABI check crashed/exited {rc_a}: {err_txt[:400]}"
                        res.error = res.abi_error
                        return res
                    try:
                        abi_payload = _parse_bench_sentinel(out_a.decode("utf-8", errors="replace"))
                        abi_chk = str(abi_payload.get("checksum", "")).strip()
                        if abi_payload.get("ok") is not True or not abi_chk or _is_nonfinite_checksum(abi_chk):
                            res.abi_error = f"ABI check returned invalid sentinel payload: {abi_payload}"
                            res.error = res.abi_error
                            return res
                        if expected_checksum is not None and not _checksums_match(
                            expected_checksum, abi_chk, rtol=checksum_rtol, atol=checksum_atol
                        ):
                            res.abi_error = f"Checksum mismatch under ABI trampoline: expected={expected_checksum}, got={abi_chk}"
                            res.error = res.abi_error
                            return res
                        abi_chk_ref = abi_chk
                    except Exception as exc:
                        res.abi_error = f"ABI check sentinel parse error: {exc}"
                        res.error = res.abi_error
                        return res
                    res.abi_passed = True

                # 5. Clean uninstrumented Release benchmark link & run
                exe_path = _safe_child_path(out_dir, f"{candidate_id}_bench{exe_sfx}")
                ok_lk, lk_err, env = _link_driver_exe(
                    drv=drv,
                    obj_paths=[obj_o],
                    exe_path=exe_path,
                    tc=tc,
                    clean_link_flags=clean_link_flags,
                )
                if not ok_lk:
                    res.error = lk_err
                    return res
                run_argv = [str(exe_path)]
            else:
                res.benchmark_mode = "bench_cmd"
                assert bench_cmd_template is not None
                if isinstance(bench_cmd_template, str):
                    tokens = shlex.split(bench_cmd_template, posix=(sys.platform != "win32"))
                    if sys.platform == "win32":
                        tokens = [_strip_win_outer_quotes(t) for t in tokens]
                else:
                    tokens = list(bench_cmd_template)
                if not tokens:
                    res.error = "Empty `--bench-cmd`"
                    return res
                subs = {
                    "obj": res.obj_path,
                    "asm": res.asm_path,
                    "ll": "",
                    "dir": str(out_dir),
                }
                run_argv = [_BENCH_PLACEHOLDER_RE.sub(lambda m: subs[m.group(1)], tok) for tok in tokens]
                if Path(run_argv[0]).suffix.lower() in (".bat", ".cmd"):
                    res.error = f"Refusing `.bat`/`.cmd` benchmark wrapper `{run_argv[0]}` (BatBadBut guard)"
                    return res
                env = os.environ.copy()

            rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(run_argv, timeout=timeout_s, env=env)
            if err_msg:
                res.error = f"Benchmark error: {err_msg}"
                return res
            if rc != 0:
                detail = (err_b or out_b).decode("utf-8", errors="replace").strip()[:600]
                res.error = f"Benchmark exited {rc}: {detail}"
                return res

            try:
                payload = _parse_bench_sentinel(out_b.decode("utf-8", errors="replace"))
            except Exception as exc:
                res.error = f"Invalid benchmark JSON output: {exc}"
                return res

            if payload.get("ok") is not True:
                res.error = f"Benchmark reported ok!=true: {payload.get('error', payload)}"
                return res

            med = payload.get("median_ms")
            if isinstance(med, bool) or not isinstance(med, (int, float)) or not math.isfinite(float(med)) or float(med) <= 0.0:
                res.error = f"Invalid benchmark median_ms: {med!r}"
                return res

            chk = str(payload.get("checksum", "")).strip()
            if not chk or _is_nonfinite_checksum(chk):
                res.error = f"Benchmark JSON missing valid finite `checksum` field (got {chk!r})"
                return res

            # Cross-check clean benchmark checksum against ABI-trampoline checksum when both ran!
            if abi_chk_ref is not None and not _checksums_match(abi_chk_ref, chk, rtol=checksum_rtol, atol=checksum_atol):
                res.error = f"Checksum diverged between ABI-checked run ({abi_chk_ref}) and clean Release run ({chk})"
                return res

            res.benchmark_ok = True
            res.median_ms = float(med)
            iqr_v = payload.get("iqr_ms")
            if not isinstance(iqr_v, bool) and isinstance(iqr_v, (int, float)) and math.isfinite(float(iqr_v)):
                res.iqr_ms = float(iqr_v)
            tp_v = payload.get("throughput")
            if not isinstance(tp_v, bool) and isinstance(tp_v, (int, float)) and math.isfinite(float(tp_v)):
                res.throughput = float(tp_v)
            if isinstance(payload.get("throughput_unit"), str):
                res.throughput_unit = payload["throughput_unit"]
            res.checksum = chk

            if expected_checksum is None:
                res.checksum_matched = True
            else:
                res.checksum_matched = _checksums_match(
                    expected_checksum,
                    chk,
                    rtol=checksum_rtol,
                    atol=checksum_atol,
                )
                if not res.checksum_matched:
                    res.error = f"Checksum mismatch vs baseline: expected={expected_checksum}, got={chk}"
            return res
        except Exception as exc:
            res.error = f"Unhandled evaluation error ({type(exc).__name__}): {exc}"
            return res


# ---------------------------------------------------------------------------
# Zero-LLM Deterministic Assembly Lockfile (`ivaldi_asm.lock.json`)
# ---------------------------------------------------------------------------

def write_asm_lockfile(
    bundle_dir: Path,
    *,
    baseline_s: Path,
    champion_s: Path,
    source_language: str,
    symbol_name: str,
    target_triple: str,
    mcpu: str,
    mattr: str,
    ir_tools: LLVMIRTools,
    allowed_external_calls: frozenset[str],
    baseline: AsmCandidateResult,
    champion: AsmCandidateResult,
) -> Path:
    """Write an atomic, zero-LLM deterministic `ivaldi_asm.lock.json` (`ivaldi.asm_lock/v1`) bundle."""
    bundle_dir = Path(bundle_dir).resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    concrete_triple, concrete_mcpu = resolve_concrete_target_and_cpu(target_triple, mcpu, ir_tools)
    concrete_triple = _validate_target_triple(concrete_triple)
    _, clean_mattr = validate_mcpu_mattr(concrete_mcpu, mattr)

    base_lf = baseline_s.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    champ_lf = champion_s.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    champ_sha = sha256_bytes_lf(champ_lf)
    if champion.asm_sha256 and champ_sha != champion.asm_sha256:
        raise RuntimeError(
            f"TOCTOU mismatch writing ASM lockfile: champion.s on disk ({champ_sha}) != evaluated ({champion.asm_sha256})"
        )
    _atomic_write_bytes(bundle_dir / "baseline.s", base_lf)
    _atomic_write_bytes(bundle_dir / "champion.s", champ_lf)

    verified_runtime = bool(
        champion.benchmark_mode != "static_mca_only"
        and champion.benchmark_ok
        and champion.checksum_matched
        and champion.median_ms is not None
        and champion.median_ms > 0.0
    )
    abi_verified = bool(champion.abi_checked and champion.abi_passed)

    speedup: float | None = None
    if (
        baseline.median_ms is not None
        and champion.median_ms is not None
        and baseline.median_ms > 0.0
        and champion.median_ms > 0.0
    ):
        speedup = round(baseline.median_ms / champion.median_ms, 4)

    lock_doc = {
        "schema": "ivaldi.asm_lock/v1",
        "symbol_name": symbol_name,
        "source_language": source_language,
        "llvm_version": ir_tools.llvm_version,
        "target_triple": concrete_triple,
        "mcpu": concrete_mcpu,
        "mattr": clean_mattr,
        "verified_runtime": verified_runtime,
        "abi_verified": abi_verified,
        "ranking_basis": "runtime_median_ms" if verified_runtime else "static_mca_only",
        "allowed_external_calls": sorted(allowed_external_calls),
        "baseline_s_relpath": "baseline.s",
        "baseline_s_sha256": sha256_bytes_lf(base_lf),
        "champion_s_relpath": "champion.s",
        "champion_s_sha256": champ_sha,
        "obj_sha256": champion.obj_sha256,
        "rationale": champion.rationale,
        "baseline_o3": {
            "median_ms": baseline.median_ms,
            "checksum": baseline.checksum,
            "mca_ipc": baseline.mca.ipc,
            "mca_rthroughput": baseline.mca.block_rthroughput,
            "mca_spills": baseline.mca.spill_count,
            "mca_region": baseline.mca.region_kind,
            "mca_summary": baseline.mca.bottleneck_summary,
        },
        "champion": {
            "candidate_id": champion.candidate_id,
            "median_ms": champion.median_ms,
            "speedup_vs_o3": speedup,
            "checksum": champion.checksum,
            "mca_ipc": champion.mca.ipc,
            "mca_rthroughput": champion.mca.block_rthroughput,
            "mca_spills": champion.mca.spill_count,
            "mca_region": champion.mca.region_kind,
            "mca_summary": champion.mca.bottleneck_summary,
        },
    }
    lock_path = bundle_dir / "ivaldi_asm.lock.json"
    _atomic_write_bytes(
        lock_path,
        (json.dumps(lock_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
    )
    return lock_path


def rebuild_from_asm_lockfile(
    lock_path: Path,
    out_dir: Path,
    *,
    llvm_bin_dir: Path | str | None = None,
    allow_drift: bool = False,
    allow_unverified: bool = False,
    expected_allowed_calls: frozenset[str] | None = None,
) -> dict[str, Any]:
    """100% Zero-LLM deterministic assembly rebuild, whole-file security re-audit & SHA-256 verification.

    Note: Lockfile SHA-256 hashes guarantee build reproducibility and detect accidental corruption; for
    untrusted-bundle threat models, verify external signatures or pass `expected_allowed_calls` explicitly.
    """
    lock_path = Path(lock_path).resolve()
    if not lock_path.is_file():
        raise FileNotFoundError(f"ASM lockfile not found: {lock_path}")
    bundle_dir = lock_path.parent.resolve()
    doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != "ivaldi.asm_lock/v1":
        raise ValueError(f"Unsupported ASM lockfile schema: {doc.get('schema') if isinstance(doc, dict) else type(doc)!r}")

    # Strict fail-closed check: BOTH must be literal boolean `True` (missing/null/0/"false" are rejected!)
    ver_rt = doc.get("verified_runtime") is True
    ver_abi = doc.get("abi_verified") is True
    if not (ver_rt and ver_abi) and not allow_unverified:
        raise ValueError(
            "Refusing to rebuild unverified ASM lockfile (verified_runtime="
            f"{doc.get('verified_runtime')!r}, abi_verified={doc.get('abi_verified')!r}). "
            "Pass `allow_unverified=True` / `--allow-unverified` to explicitly override."
        )

    rel = str(doc.get("champion_s_relpath", "")).strip()
    if not rel or "\\" in rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"Unsafe `champion_s_relpath` in lockfile: {rel!r}")
    champ_unres = bundle_dir / rel
    if champ_unres.is_symlink():
        raise ValueError(f"Refusing symlink `champion_s_relpath`: {champ_unres}")
    champ_s = champ_unres.resolve()
    try:
        champ_s.relative_to(bundle_dir)
    except ValueError as exc:
        raise ValueError(f"Lockfile `champion_s_relpath` escapes bundle dir: {champ_s}") from exc
    if not champ_s.is_file():
        raise FileNotFoundError(f"Locked champion.s missing: {champ_s}")

    expected_s_sha = _require_sha256(doc, "champion_s_sha256")
    expected_obj_sha = _require_sha256(doc, "obj_sha256")

    # Single in-memory read (zero TOCTOU!)
    champ_bytes = champ_s.read_bytes()
    actual_s_sha = sha256_bytes_lf(champ_bytes)
    if actual_s_sha != expected_s_sha:
        raise ValueError(f"champion.s SHA-256 mismatch: expected {expected_s_sha}, got {actual_s_sha}")

    sym = str(doc.get("symbol_name", "")).strip()
    if not sym or not _SYMBOL_RE.fullmatch(sym):
        raise ValueError(f"Invalid `symbol_name` in ASM lockfile: {sym!r}")

    target_triple = _validate_target_triple(str(doc.get("target_triple", "")).strip())
    mcpu_raw = str(doc.get("mcpu", "")).strip()
    mattr_raw = str(doc.get("mattr", "")).strip()
    mcpu, mattr = validate_mcpu_mattr(mcpu_raw, mattr_raw)
    if (not mcpu or mcpu == "native") and not allow_drift:
        raise ValueError(f"ASM lockfile `mcpu` must be concrete, got {mcpu_raw!r}")
    eff_mcpu = "generic" if (not mcpu or mcpu == "native") else mcpu

    ir_tools = resolve_llvm_ir_tools(llvm_bin_dir=llvm_bin_dir)
    tc = resolve_toolchain(target_triple=target_triple)

    champ_text = champ_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n").decode("utf-8", errors="surrogateescape")
    # Whole-file + function-span static security gate before assembling!
    _validate_whole_asm_safety(champ_text, tc.arch_family)
    span = extract_asm_function_span(champ_text, sym, arch_family=tc.arch_family)
    if expected_allowed_calls is not None:
        ext_calls = expected_allowed_calls
    else:
        raw_ext = doc.get("allowed_external_calls", [])
        if not isinstance(raw_ext, list) or not all(isinstance(x, str) for x in raw_ext):
            raise ValueError("Invalid `allowed_external_calls` in ASM lockfile")
        ext_calls = frozenset(raw_ext)
    validate_asm_candidate(
        span.func_text,
        asm_symbol=span.asm_symbol,
        arch_family=tc.arch_family,
        allowed_external_calls=ext_calls,
    )

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rebuilt_o = _safe_child_path(out_dir, "rebuilt.o")
    ok_asm, actual_obj_sha, asm_err = assemble_s_to_obj(
        champ_text,
        rebuilt_o,
        ir_tools=ir_tools,
        tc=tc,
        target_triple=target_triple,
        mcpu=eff_mcpu,
        mattr=mattr,
        expected_symbol=sym,
        audit_machine_code=True,
    )
    if not ok_asm:
        raise RuntimeError(f"Deterministic ASM rebuild failed: {asm_err}")

    obj_match = actual_obj_sha == expected_obj_sha
    if not obj_match and not allow_drift:
        raise RuntimeError(
            f"Reproducible ASM build SHA-256 drift detected (expected={expected_obj_sha}, got={actual_obj_sha}). "
            f"Lock LLVM={doc.get('llvm_version')}, current LLVM={ir_tools.llvm_version}."
        )

    return {
        "ok": obj_match,
        "status": "ok" if obj_match else "drift",
        "reproducible_match": obj_match,
        "verified_runtime": ver_rt,
        "abi_verified": ver_abi,
        "asm_match": True,
        "obj_match": obj_match,
        "obj": str(rebuilt_o),
        "obj_sha256": actual_obj_sha,
        "llvm_version": ir_tools.llvm_version,
    }
