"""LLVM Middle/Back-End IR Pipeline: Language-Agnostic `.ll` Emission, Fail-Closed `opt` Pass Validation,
`llvm-mca` Hot-Loop Microarchitecture Analysis, Differential Benchmarking, and Zero-LLM IR Lockfiles.

Route A foundation for LLVM-level Ivaldi intervention:
  C / C++ / Rust / raw `.ll` -> `opt -passes=...` -> `llc` -> `llvm-mca` + real execution -> `ivaldi_ir.lock.json`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .evaluator import CPU_EVAL_LOCK
from .toolchain import (
    LLVMIRTools,
    TargetToolchain,
    count_asm_telemetry,
    is_windows_triple,
    query_clang_llvm_major,
    query_llvm_host_info,
    resolve_llvm_ir_tools,
    resolve_rustc_tool,
    resolve_toolchain,
)

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0
_WIN_NEW_PGROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0
_BENCH_SENTINEL = "IVALDI_BENCH_JSON:"
_CANDIDATE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_MCPU_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_MATTR_RE = re.compile(r"[+-][A-Za-z0-9][A-Za-z0-9_.-]*(?:,[+-][A-Za-z0-9][A-Za-z0-9_.-]*)*")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SYMBOL_RE = re.compile(r"[A-Za-z0-9_$.]+")
_BENCH_PLACEHOLDER_RE = re.compile(r"\{(obj|asm|ll|dir)\}")

# ---------------------------------------------------------------------------
# Fail-closed LLVM New Pass Manager allowlists (semantic-preserving passes ONLY)
# ---------------------------------------------------------------------------

ALLOWED_LLVM_ADAPTORS: frozenset[str] = frozenset(
    {
        "module",
        "cgscc",
        "function",
        "loop",
        "loop-mssa",
        "devirt",
        "repeat",
    }
)

ALLOWED_LLVM_PASSES: frozenset[str] = frozenset(
    {
        # Standard pipelines
        "default",
        "thinlto-pre-link",
        # Memory / SSA / scalar canonicalization
        "mem2reg",
        "sroa",
        "early-cse",
        "instcombine",
        "aggressive-instcombine",
        "instsimplify",
        "reassociate",
        "gvn",
        "newgvn",
        "gvn-hoist",
        "gvn-sink",
        "sccp",
        "ipsccp",
        "bdce",
        "adce",
        "dce",
        "dse",
        "memcpyopt",
        "simplifycfg",
        "jump-threading",
        "dfa-jump-threading",
        "correlated-propagation",
        "constraint-elimination",
        "tailcallelim",
        "speculative-execution",
        "div-rem-pairs",
        "nary-reassociate",
        "separate-const-offset-from-gep",
        "slsr",
        "mldst-motion",
        "sink",
        "mergeicmps",
        "libcalls-shrinkwrap",
        "lower-expect",
        "lower-constant-intrinsics",
        "float2int",
        "infer-alignment",
        "alignment-from-assumptions",
        "inject-tli-mappings",
        "move-auto-init",
        "callsite-splitting",
        "partially-inline-libcalls",
        # Loop canonicalization & optimization
        "lcssa",
        "loop-simplify",
        "loop-simplifycfg",
        "loop-rotate",
        "licm",
        "lnicm",
        "loop-idiom",
        "loop-idiom-vectorize",
        "loop-deletion",
        "loop-unroll",
        "loop-unroll-full",
        "loop-unroll-and-jam",
        "loop-flatten",
        "loop-interchange",
        "loop-distribute",
        "loop-fusion",
        "loop-vectorize",
        "slp-vectorizer",
        "vector-combine",
        "indvars",
        "loop-reduce",
        "loop-predication",
        "loop-versioning",
        "loop-versioning-licm",
        "loop-sink",
        "loop-load-elim",
        "loop-bound-split",
        "loop-data-prefetch",
        "simple-loop-unswitch",
        "irce",
        "loop-instsimplify",
        # Interprocedural (semantic-preserving)
        "inline",
        "always-inline",
        "function-attrs",
        "rpo-function-attrs",
        "argpromotion",
        "deadargelim",
        "globalopt",
        "globaldce",
        "constmerge",
        "called-value-propagation",
        # Analysis management & verification
        "require",
        "invalidate",
        "verify",
    }
)

ALLOWED_ANALYSIS_PARAMS: frozenset[str] = frozenset(
    {
        "aa",
        "assumptions",
        "basic-aa",
        "block-freq",
        "branch-prob",
        "da",
        "domtree",
        "globals-aa",
        "lcssa",
        "loops",
        "memoryssa",
        "opt-remark-emit",
        "postdomtree",
        "profile-summary",
        "scalar-evolution",
        "targetir",
        "targetlibinfo",
    }
)

# Allowlisted `opt` heuristic tuning flags: name -> ("bool" | "int", min, max) | ("enum", allowed_set)
ALLOWED_OPT_FLAGS: dict[str, tuple[Any, ...]] = {
    "-unroll-threshold": ("int", 0, 4000),
    "-unroll-partial-threshold": ("int", 0, 4000),
    "-unroll-count": ("int", 1, 32),
    "-unroll-max-count": ("int", 1, 64),
    "-unroll-max-iteration-count-to-analyze": ("int", 0, 1000),
    "-unroll-runtime": ("bool",),
    "-unroll-runtime-epilog": ("bool",),
    "-unroll-allow-partial": ("bool",),
    "-unroll-allow-remainder": ("bool",),
    "-unroll-peel-count": ("int", 0, 16),
    "-force-vector-width": ("enum", {"0", "1", "2", "4", "8", "16", "32"}),
    "-force-vector-interleave": ("enum", {"0", "1", "2", "4", "8"}),
    "-vectorizer-min-trip-count": ("int", 1, 256),
    "-vectorize-loops": ("bool",),
    "-vectorize-slp": ("bool",),
    "-interleave-loops": ("bool",),
    "-enable-interleaved-mem-accesses": ("bool",),
    "-slp-threshold": ("int", -100, 100),
    "-slp-max-reg-size": ("enum", {"64", "128", "256", "512"}),
    "-inline-threshold": ("int", 0, 3000),
    "-inlinehint-threshold": ("int", 0, 4000),
    "-licm-control-flow-hoisting": ("bool",),
    "-enable-loop-distribute": ("bool",),
    "-enable-loop-flatten": ("bool",),
    "-enable-unroll-and-jam": ("bool",),
    "-unroll-and-jam-count": ("int", 1, 16),
    "-enable-gvn-hoist": ("bool",),
    "-enable-gvn-sink": ("bool",),
    "-enable-newgvn": ("bool",),
    "-enable-loop-versioning-licm": ("bool",),
    "-enable-nontrivial-unswitch": ("bool",),
    "-max-dependences": ("int", 10, 1000),
}

ALLOWED_LLC_FLAGS: dict[str, tuple[Any, ...]] = {
    "-O2": ("bare",),
    "-O3": ("bare",),
    "-enable-misched": ("bool",),
    "-enable-post-misched": ("bool",),
    "-enable-pipeliner": ("bool",),
    "-misched-cluster": ("bool",),
    "-align-all-blocks": ("int", 0, 6),
    "-align-all-functions": ("int", 0, 6),
    "-align-all-nofallthru-blocks": ("int", 0, 6),
    "-machine-sink-split-probability-threshold": ("int", 0, 100),
    "-lsr-complexity-limit": ("int", 1, 100000),
    "-tail-dup-placement-threshold": ("int", 0, 32),
}

_FORBIDDEN_PARAM_SUBSTRS = (
    "fast-math",
    "unsafe",
    "plugin",
    "print",
    "dot-",
    "/",
    "\\",
    "..",
    "$",
    "`",
    "\"",
    "'",
)
_PASS_IDENT_RE = re.compile(r"^[a-z][a-z0-9-]*$")
_PARAM_TOKEN_RE = re.compile(r"^[a-z0-9_=-]+$", re.IGNORECASE)
_SHELL_META_RE = re.compile(r"[;&|`$\r\n\t\x00]")


def sha256_text_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def sha256_bytes_lf(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically via temp file + `os.replace`, unlinking any pre-existing symlink first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _run_cmd_with_tree_kill(
    cmd: list[str],
    *,
    input_bytes: bytes | None = None,
    timeout: int = 30,
    env: dict[str, str] | None = None,
) -> tuple[int, bytes, bytes, str]:
    """Run subprocess without shell, killing the entire process group/tree on timeout so pipes never hang."""
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = _LOW_PRIO_FLAGS | _WIN_NEW_PGROUP
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        return -1, b"", b"", f"OS error launching `{cmd[0]}`: {exc}"

    try:
        out_b, err_b = proc.communicate(input=input_bytes, timeout=timeout)
        return proc.returncode, out_b or b"", err_b or b"", ""
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                    creationflags=_LOW_PRIO_FLAGS,
                )
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                proc.kill()
            except OSError:
                pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        try:
            proc.communicate(timeout=3)
        except Exception:
            pass
        return -1, b"", b"", f"Command `{Path(cmd[0]).name}` timed out (>{timeout}s)"


def validate_candidate_id(candidate_id: str) -> str:
    """Reject path traversal, separators, or unsafe characters in `candidate_id`."""
    if not isinstance(candidate_id, str) or not _CANDIDATE_ID_RE.fullmatch(candidate_id):
        raise ValueError(
            f"Invalid `candidate_id` {candidate_id!r}: must match `[A-Za-z0-9_-]{{1,64}}`"
        )
    return candidate_id


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    base_res = base_dir.resolve()
    cand = (base_res / filename).resolve()
    try:
        cand.relative_to(base_res)
    except ValueError as exc:
        raise ValueError(f"Output path `{cand}` escapes output directory `{base_res}`") from exc
    return cand


def validate_mcpu_mattr(mcpu: str, mattr: str) -> tuple[str, str]:
    """Validate `mcpu` and `mattr` strings fail-closed against strict character allowlists."""
    mcpu_c = (mcpu or "").strip()
    mattr_c = (mattr or "").strip()
    if mcpu_c and (mcpu_c.startswith("-") or not _MCPU_RE.fullmatch(mcpu_c)):
        raise ValueError(f"Invalid `mcpu` value: {mcpu!r}")
    if mattr_c and (len(mattr_c) > 256 or not _MATTR_RE.fullmatch(mattr_c)):
        raise ValueError(f"Invalid `mattr` value: {mattr!r} (expected comma-separated `+feat`/`-feat`)")
    return mcpu_c, mattr_c


_FRONTEND_FORBIDDEN_SUBSTRS = (
    "fast-math",
    "unsafe",
    "plugin",
    "-load",
    "-mllvm",
    "-xclang",
    "llvm-args",
    "--emit",
    "-include",
    "-imacros",
    "--sysroot",
    "-fuse-ld",
    "link-arg",
    "linker=",
    "-ofast",
)
_FRONTEND_FORBIDDEN_EXACT = frozenset({"-o", "-b", "-mf", "-mt", "-mq", "-z"})
_C_STD_RE = re.compile(r"-std=[A-Za-z0-9+_-]{1,32}")
_C_DEF_RE = re.compile(r"-D[A-Za-z_][A-Za-z0-9_]{0,63}(?:=[A-Za-z0-9_.+-]{1,64})?")
_C_UNDEF_RE = re.compile(r"-U[A-Za-z_][A-Za-z0-9_]{0,63}")
_C_WARN_RE = re.compile(r"-W(?:all|extra|pedantic|no-[A-Za-z0-9-]{1,48})")
_C_SAFE_EXACT = frozenset(
    {
        "-fno-math-errno",
        "-fwrapv",
        "-fno-strict-aliasing",
        "-fstrict-aliasing",
        "-fvisibility=hidden",
        "-fvisibility=default",
        "-fno-exceptions",
        "-fno-rtti",
    }
)
_RUST_EDITION_RE = re.compile(r"--edition=(?:2015|2018|2021|2024)")
_RUST_CFG_RE = re.compile(r"--cfg=[A-Za-z_][A-Za-z0-9_]{0,63}(?:=[A-Za-z0-9_.-]{1,64})?")
_RUST_LINT_RE = re.compile(r"-[WAD][A-Za-z0-9_-]{1,64}")


def validate_frontend_flags(flags: list[str] | None, lang: str) -> list[str]:
    """Fail-closed allowlist for frontend flags passed to Clang or rustc (blocks plugins, fast-math, -mllvm, @file)."""
    if not flags:
        return []
    if not isinstance(flags, list):
        raise ValueError("`extra_frontend_flags` must be a list of strings")
    if len(flags) > 32:
        raise ValueError("`extra_frontend_flags` exceeds maximum 32 flags")
    if lang in ("llvm-ir", "llvm-bc"):
        raise ValueError(f"`extra_frontend_flags` are not permitted for raw `{lang}` inputs")

    cleaned: list[str] = []
    for raw in flags:
        if not isinstance(raw, str):
            raise ValueError(f"Non-string frontend flag: {raw!r}")
        tok = raw.strip()
        if not tok or _SHELL_META_RE.search(tok) or any(ch.isspace() for ch in tok):
            raise ValueError(f"Invalid whitespace/metacharacter in frontend flag: {raw!r}")
        if tok.startswith("@"):
            raise ValueError(f"Response file `@...` is forbidden in frontend flags: {tok!r}")
        low = tok.lower()
        if low in _FRONTEND_FORBIDDEN_EXACT or low.startswith("-z") or any(b in low for b in _FRONTEND_FORBIDDEN_SUBSTRS):
            raise ValueError(f"Forbidden frontend flag `{tok}` (plugins, fast-math, -mllvm, -Xclang, -Z, -o blocked)")
        if lang in ("c", "cpp"):
            if (
                tok in _C_SAFE_EXACT
                or _C_STD_RE.fullmatch(tok)
                or _C_DEF_RE.fullmatch(tok)
                or _C_UNDEF_RE.fullmatch(tok)
                or _C_WARN_RE.fullmatch(tok)
            ):
                cleaned.append(tok)
                continue
            raise ValueError(
                f"Disallowed C/C++ frontend flag `{tok}` "
                "(allowed: -std=..., -D<IDENT>[=<val>], -U<IDENT>, -Wall/-Wextra/-Wno-..., safe dialect flags)"
            )
        if lang == "rust":
            if (
                _RUST_EDITION_RE.fullmatch(tok)
                or _RUST_CFG_RE.fullmatch(tok)
                or _RUST_LINT_RE.fullmatch(tok)
            ):
                cleaned.append(tok)
                continue
            raise ValueError(
                f"Disallowed Rust frontend flag `{tok}` (allowed: --edition=..., --cfg=..., -W/-A/-D lints)"
            )
        raise ValueError(f"Unsupported language `{lang}` for frontend flags")
    return cleaned


_LINK_LIB_RE = re.compile(r"-l[A-Za-z0-9_.+-]{1,64}")
_LINK_FORBIDDEN_SUBSTRS = (
    "plugin",
    "xclang",
    "fuse-ld",
    "ld-path",
    "fast-math",
    "ofast",
    "unsafe",
    "-wl,",
    "xlinker",
    "--script",
)


def validate_link_flags(flags: list[str] | None) -> list[str]:
    """Fail-closed allowlist for driver link flags (allows only `-l<lib>`, `-pthread`, `-L<existing_dir>`)."""
    if not flags:
        return []
    if not isinstance(flags, list):
        raise ValueError("`extra_link_flags` must be a list of strings")
    if len(flags) > 24:
        raise ValueError("`extra_link_flags` exceeds maximum 24 flags")

    cleaned: list[str] = []
    for raw in flags:
        if not isinstance(raw, str):
            raise ValueError(f"Non-string link flag: {raw!r}")
        tok = raw.strip()
        if not tok or _SHELL_META_RE.search(tok) or any(ch.isspace() for ch in tok):
            raise ValueError(f"Invalid whitespace/metacharacter in link flag: {raw!r}")
        if tok.startswith("@"):
            raise ValueError(f"Response file `@...` is forbidden in link flags: {tok!r}")
        low = tok.lower()
        if low in ("-b", "-t") or any(b in low for b in _LINK_FORBIDDEN_SUBSTRS):
            raise ValueError(f"Forbidden link flag `{tok}`")
        if tok == "-pthread" or _LINK_LIB_RE.fullmatch(tok):
            cleaned.append(tok)
            continue
        if tok.startswith("-L") and len(tok) > 2:
            lib_dir = Path(tok[2:]).resolve()
            if not lib_dir.is_dir():
                raise ValueError(f"Link library directory does not exist: `{lib_dir}`")
            cleaned.append(f"-L{lib_dir}")
            continue
        raise ValueError(f"Disallowed link flag `{tok}` (allowed: -l<lib>, -pthread, -L<existing_dir>)")
    return cleaned


def _validate_pass_params(pass_name: str, param_str: str) -> None:
    if not param_str:
        raise ValueError(f"Empty angle-bracket parameter list on pass `{pass_name}<>`")
    low = param_str.lower()
    for bad in _FORBIDDEN_PARAM_SUBSTRS:
        if bad in low:
            raise ValueError(f"Forbidden token `{bad}` inside pass parameter `{pass_name}<{param_str}>`")
    if pass_name == "default":
        if param_str not in ("O1", "O2", "O3", "Os", "Oz"):
            raise ValueError(f"Unsupported `default<...>` level `{param_str}` (allowed: O1, O2, O3, Os, Oz)")
        return
    if pass_name == "thinlto-pre-link":
        if param_str not in ("O2", "O3", "Os", "Oz"):
            raise ValueError(f"Unsupported `thinlto-pre-link<...>` level `{param_str}`")
        return
    if pass_name in ("devirt", "repeat"):
        if not param_str.isdigit() or not (1 <= int(param_str) <= 4):
            raise ValueError(f"Adaptor `{pass_name}<{param_str}>` count must be an integer in [1, 4]")
        return
    if pass_name in ("require", "invalidate"):
        for part in param_str.split(";"):
            p = part.strip()
            if p not in ALLOWED_ANALYSIS_PARAMS:
                raise ValueError(f"Disallowed analysis `{p}` inside `{pass_name}<...>`")
        return
    for part in param_str.split(";"):
        tok = part.strip()
        if not tok or not _PARAM_TOKEN_RE.match(tok):
            raise ValueError(f"Invalid parameter token `{tok}` in `{pass_name}<{param_str}>`")


def validate_pass_pipeline(passes: str) -> str:
    """Strictly parse and allowlist-validate an LLVM New Pass Manager `-passes=...` pipeline string."""
    if not isinstance(passes, str):
        raise ValueError("`passes` must be a string")
    s = passes.strip()
    if not s:
        raise ValueError("`passes` pipeline cannot be empty")
    if len(s) > 2048:
        raise ValueError(f"`passes` pipeline exceeds 2048 chars ({len(s)})")
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in s):
        raise ValueError("`passes` pipeline must contain printable non-whitespace ASCII characters only")
    if any(ch in s for ch in ("|", "&", "`", "$", "\\", '"', "'")):
        raise ValueError("`passes` pipeline contains forbidden shell/escape characters")

    n = len(s)
    pos = 0

    def parse_seq(depth: int) -> int:
        nonlocal pos
        if depth > 8:
            raise ValueError("`passes` pipeline nesting exceeds max depth 8")
        count = 0
        while pos < n:
            start = pos
            while pos < n and (s[pos].isalnum() or s[pos] == "-"):
                pos += 1
            ident = s[start:pos]
            if not ident or not _PASS_IDENT_RE.match(ident):
                raise ValueError(f"Invalid pass identifier `{ident}` at position {start} in `{s}`")

            # Optional <param> block
            param_str: str | None = None
            if pos < n and s[pos] == "<":
                pos += 1
                p_start = pos
                while pos < n and s[pos] != ">":
                    if s[pos] in ("<", "(", ")"):
                        raise ValueError(f"Malformed `<...>` parameter block on `{ident}`")
                    pos += 1
                if pos >= n or s[pos] != ">":
                    raise ValueError(f"Unclosed `<` parameter block on `{ident}`")
                param_str = s[p_start:pos]
                pos += 1

            # Optional (...) adaptor body
            if pos < n and s[pos] == "(":
                if ident not in ALLOWED_LLVM_ADAPTORS:
                    raise ValueError(f"Disallowed or unknown pass adaptor `{ident}(...)`")
                if param_str is not None:
                    _validate_pass_params(ident, param_str)
                pos += 1
                inner_count = parse_seq(depth + 1)
                if inner_count == 0:
                    raise ValueError(f"Empty adaptor body `{ident}()`")
                if pos >= n or s[pos] != ")":
                    raise ValueError(f"Unclosed `(` on adaptor `{ident}`")
                pos += 1
            else:
                if ident not in ALLOWED_LLVM_PASSES:
                    raise ValueError(f"Disallowed or unknown LLVM pass `{ident}`")
                if param_str is not None:
                    _validate_pass_params(ident, param_str)

            count += 1
            if pos < n and s[pos] == ",":
                pos += 1
                if pos >= n or s[pos] == ")":
                    raise ValueError(f"Trailing comma at position {pos - 1} in `{s}`")
            elif pos < n and s[pos] == ")":
                if depth == 0:
                    raise ValueError(f"Unexpected `)` at position {pos} in `{s}`")
                break
            elif pos < n:
                raise ValueError(f"Unexpected character `{s[pos]}` at position {pos} in `{s}`")
        return count

    total = parse_seq(0)
    if total == 0 or pos != n:
        raise ValueError(f"Failed to parse complete `passes` pipeline `{s}`")
    return s


def _validate_flag_list(flags: list[str], spec_table: dict[str, tuple[Any, ...]], label: str) -> list[str]:
    if not isinstance(flags, list):
        raise ValueError(f"`{label}` must be a list of strings")
    if len(flags) > 24:
        raise ValueError(f"`{label}` exceeds maximum 24 flags")
    cleaned: list[str] = []
    seen_keys: set[str] = set()
    for raw in flags:
        if not isinstance(raw, str):
            raise ValueError(f"Non-string entry in `{label}`: {raw!r}")
        tok = raw.strip()
        if not tok or _SHELL_META_RE.search(tok) or any(ch.isspace() for ch in tok):
            raise ValueError(f"Invalid whitespace/metacharacter in `{label}` token: {raw!r}")
        if "=" in tok:
            key, val = tok.split("=", 1)
        else:
            key, val = tok, None
        if key not in spec_table:
            raise ValueError(f"Disallowed flag `{key}` in `{label}`")
        if key in seen_keys:
            raise ValueError(f"Duplicate flag `{key}` in `{label}`")
        seen_keys.add(key)

        rule = spec_table[key]
        kind = rule[0]
        if kind == "bare":
            if val is not None:
                raise ValueError(f"Flag `{key}` in `{label}` takes no value")
            cleaned.append(key)
        elif kind == "bool":
            if val is None or val.lower() in ("true", "1"):
                cleaned.append(f"{key}=true")
            elif val.lower() in ("false", "0"):
                cleaned.append(f"{key}=false")
            else:
                raise ValueError(f"Boolean flag `{key}` expects true/false/1/0, got `{val}`")
        elif kind == "int":
            if val is None or not re.match(r"^-?\d+$", val):
                raise ValueError(f"Integer flag `{key}` requires an integer value, got `{val}`")
            iv = int(val)
            lo, hi = rule[1], rule[2]
            if not (lo <= iv <= hi):
                raise ValueError(f"Integer flag `{key}={iv}` out of allowed range [{lo}, {hi}]")
            cleaned.append(f"{key}={iv}")
        elif kind == "enum":
            allowed_vals = rule[1]
            if val is None or val not in allowed_vals:
                raise ValueError(f"Flag `{key}` expects one of {sorted(allowed_vals)}, got `{val}`")
            cleaned.append(f"{key}={val}")
    if "-O2" in seen_keys and "-O3" in seen_keys:
        raise ValueError(f"Mutually exclusive optimization flags `-O2` and `-O3` in `{label}`")
    return cleaned


@dataclass(frozen=True)
class IROptPlan:
    """Validated middle-end `opt` + back-end `llc` optimization plan (Route A)."""

    passes: str
    opt_flags: list[str] = field(default_factory=list)
    llc_flags: list[str] = field(default_factory=list)
    rationale: str = ""

    def canonical_key(self) -> str:
        payload = {
            "passes": self.passes,
            "opt_flags": sorted(self.opt_flags),
            "llc_flags": sorted(self.llc_flags),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def validate_opt_plan(
    passes: str,
    opt_flags: list[str] | None = None,
    llc_flags: list[str] | None = None,
    rationale: str = "",
) -> IROptPlan:
    """Validate and normalize a Route-A `opt` + `llc` plan fail-closed."""
    clean_passes = validate_pass_pipeline(passes)
    clean_opt = _validate_flag_list(opt_flags or [], ALLOWED_OPT_FLAGS, "opt_flags")
    clean_llc = _validate_flag_list(llc_flags or [], ALLOWED_LLC_FLAGS, "llc_flags")
    return IROptPlan(
        passes=clean_passes,
        opt_flags=clean_opt,
        llc_flags=clean_llc,
        rationale=(rationale or "").strip()[:300],
    )


# ---------------------------------------------------------------------------
# Language-Agnostic Raw LLVM IR Emission (C / C++ / Rust / raw .ll / .bc)
# ---------------------------------------------------------------------------

def detect_source_language(input_path: Path) -> str:
    sfx = input_path.suffix.lower()
    if sfx == ".c":
        return "c"
    if sfx in (".cpp", ".cc", ".cxx", ".c++"):
        return "cpp"
    if sfx == ".rs":
        return "rust"
    if sfx == ".ll":
        return "llvm-ir"
    if sfx == ".bc":
        return "llvm-bc"
    raise ValueError(f"Unsupported input extension `{sfx}` for `{input_path}` (expected .c/.cpp/.rs/.ll/.bc)")


_ATTR_GROUP_RE = re.compile(r"^(attributes\s+#\d+\s*=\s*\{)([^\n]*)(\})$", re.MULTILINE)
_ATTR_SCAN_RE = re.compile(r'("(?:\\.|[^"\\])*")|(?<![A-Za-z0-9_.-])optnone(?![A-Za-z0-9_.-])\s*')


def _strip_optnone_from_ir(ir_text: str) -> tuple[str, int]:
    """Remove bare `optnone` attribute tokens inside `attributes #N = { ... }` without mutating quoted strings.

    Normalizes CRLF/CR to LF first so Windows line endings never bypass attribute-line matching.
    `noinline` (if present) is intentionally preserved unless stripped separately by passes.
    """
    normalized = ir_text.replace("\r\n", "\n").replace("\r", "\n")
    count = 0

    def _repl_attr_line(m: re.Match[str]) -> str:
        nonlocal count
        prefix, body, suffix = m.group(1), m.group(2), m.group(3)

        def _repl_tok(tm: re.Match[str]) -> str:
            nonlocal count
            if tm.group(1) is not None:
                return tm.group(1)  # Preserve quoted string attributes verbatim!
            count += 1
            return ""

        cleaned_body = _ATTR_SCAN_RE.sub(_repl_tok, body)
        return f"{prefix}{cleaned_body}{suffix}"

    updated = _ATTR_GROUP_RE.sub(_repl_attr_line, normalized)
    # Fail-closed verification: ensure no bare unquoted `optnone` token remains in any attribute group
    for m in _ATTR_GROUP_RE.finditer(updated):
        for tm in _ATTR_SCAN_RE.finditer(m.group(2)):
            if tm.group(1) is None:
                raise RuntimeError("Failed to strip bare `optnone` attribute from LLVM IR")
    return updated, count


def _read_ir_lossless_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return raw.decode("utf-8", errors="surrogateescape")


def _encode_ir_lossless_lf(text: str) -> bytes:
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8", errors="surrogateescape")


def emit_raw_ir(
    input_path: Path,
    out_ll: Path,
    *,
    tc: TargetToolchain | None = None,
    ir_tools: LLVMIRTools | None = None,
    mcpu: str = "native",
    include_dirs: list[Path] | None = None,
    extra_frontend_flags: list[str] | None = None,
    strip_optnone: bool = True,
) -> tuple[Path, str]:
    """Emit unoptimized (canonical, zero-optnone) LLVM IR `.ll` from C, C++, Rust, `.ll`, or `.bc`.

    Writes to a temp file, verifies with `opt -passes=verify`, and atomically moves into `out_ll`.
    Returns `(out_ll, source_language)`.
    """
    input_path = Path(input_path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input source not found: {input_path}")
    out_ll = Path(out_ll).resolve()
    out_ll.parent.mkdir(parents=True, exist_ok=True)

    lang = detect_source_language(input_path)
    mcpu, _ = validate_mcpu_mattr(mcpu, "")
    clean_fe_flags = validate_frontend_flags(extra_frontend_flags, lang)
    tc = tc or resolve_toolchain()
    ir_tools = ir_tools or resolve_llvm_ir_tools()

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_ll.name}.", suffix=".ll", dir=str(out_ll.parent))
    os.close(fd)
    tmp_ll = Path(tmp_name)

    try:
        if lang == "llvm-ir":
            text = _read_ir_lossless_lf(input_path)
            if strip_optnone:
                text, _ = _strip_optnone_from_ir(text)
            tmp_ll.write_bytes(_encode_ir_lossless_lf(text))
            _verify_ir_module(tmp_ll, ir_tools)
            if out_ll.is_symlink():
                out_ll.unlink()
            os.replace(tmp_ll, out_ll)
            return out_ll, lang

        if lang == "llvm-bc":
            if not ir_tools.dis_exe:
                raise FileNotFoundError("`llvm-dis` is required to disassemble `.bc` bitcode input")
            rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(
                [ir_tools.dis_exe, str(input_path), "-o", str(tmp_ll)],
                timeout=30,
            )
            if err_msg or rc != 0:
                detail = err_msg or (err_b or out_b).decode("utf-8", errors="replace").strip()[:800]
                raise RuntimeError(f"llvm-dis failed: {detail}")
            text = _read_ir_lossless_lf(tmp_ll)
            if strip_optnone:
                text, _ = _strip_optnone_from_ir(text)
            tmp_ll.write_bytes(_encode_ir_lossless_lf(text))
            _verify_ir_module(tmp_ll, ir_tools)
            if out_ll.is_symlink():
                out_ll.unlink()
            os.replace(tmp_ll, out_ll)
            return out_ll, lang

        if lang in ("c", "cpp"):
            compiler = tc.clangxx_exe if lang == "cpp" else tc.clang_exe
            clang_major = query_clang_llvm_major(compiler)
            if clang_major is not None and ir_tools.llvm_major_minor[0] > 0 and clang_major > ir_tools.llvm_major_minor[0]:
                raise RuntimeError(
                    f"Frontend Clang major version ({clang_major}) is newer than opt/llc LLVM version "
                    f"({ir_tools.llvm_version}); refusing incompatible IR emission."
                )
            cmd: list[str] = [
                compiler,
                *tc.target_clang_args(),
                "-O1",
                "-Xclang",
                "-disable-llvm-passes",
                "-emit-llvm",
                "-S",
            ]
            if not tc.is_windows:
                cmd.append("-fPIC")
            if tc.target_triple is None:
                if mcpu == "native" and tc.arch_family == "x86_64":
                    cmd.append("-march=native")
                elif mcpu and mcpu != "generic":
                    cmd.append(f"-mcpu={mcpu}" if tc.arch_family == "aarch64" else f"-march={mcpu}")
            elif tc.arch_family == "aarch64" and mcpu and mcpu not in ("native", "generic"):
                cmd.append(f"-mcpu={mcpu}")
            for inc in include_dirs or []:
                inc_p = Path(inc).resolve()
                if not inc_p.is_dir():
                    raise FileNotFoundError(f"Include directory does not exist: {inc_p}")
                cmd.extend(["-I", str(inc_p)])
            if clean_fe_flags:
                cmd.extend(clean_fe_flags)
            cmd.extend([str(input_path), "-o", str(tmp_ll)])

            rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd, timeout=60)
            if err_msg or rc != 0:
                detail = err_msg or (err_b or out_b).decode("utf-8", errors="replace").strip()[:1200]
                raise RuntimeError(f"Clang IR emission failed:\n{detail}")
            text = _read_ir_lossless_lf(tmp_ll)
            if strip_optnone:
                text, _ = _strip_optnone_from_ir(text)
            tmp_ll.write_bytes(_encode_ir_lossless_lf(text))
            _verify_ir_module(tmp_ll, ir_tools)
            if out_ll.is_symlink():
                out_ll.unlink()
            os.replace(tmp_ll, out_ll)
            return out_ll, lang

        if lang == "rust":
            rustc_exe, rustc_llvm_ver = resolve_rustc_tool()
            if rustc_llvm_ver != "unknown" and ir_tools.llvm_major_minor[0] > 0:
                try:
                    rustc_major = int(rustc_llvm_ver.split(".", 1)[0])
                except ValueError:
                    rustc_major = 0
                if rustc_major > ir_tools.llvm_major_minor[0]:
                    raise RuntimeError(
                        f"rustc LLVM major version ({rustc_llvm_ver}) is newer than opt/llc LLVM version "
                        f"({ir_tools.llvm_version}); refusing incompatible IR emission."
                    )
            env = os.environ.copy()
            if sys.platform == "win32":
                mingw_bin = Path.home() / ".cargo" / "mingw64" / "bin"
                if mingw_bin.is_dir():
                    env["PATH"] = str(mingw_bin) + os.pathsep + env.get("PATH", "")
            # `-C opt-level=1 -C no-prepopulate-passes` mirrors Clang's `-O1 -Xclang -disable-llvm-passes`,
            # preserving Rust's `noalias`, `nonnull`, `dereferenceable`, and TBAA metadata for realistic optimization!
            cmd = [
                rustc_exe,
                "--crate-type=lib",
                "-C",
                "opt-level=1",
                "-C",
                "no-prepopulate-passes",
                "-C",
                "overflow-checks=no",
                "-C",
                "debug-assertions=no",
                "-C",
                "panic=abort",
                "--emit=llvm-ir",
            ]
            if tc.target_triple:
                cmd.extend(["--target", tc.target_triple])
            if mcpu and mcpu != "generic":
                cmd.extend(["-C", f"target-cpu={mcpu}"])
            if clean_fe_flags:
                cmd.extend(clean_fe_flags)
            cmd.extend([str(input_path), "-o", str(tmp_ll)])

            rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd, timeout=90, env=env)
            if err_msg or rc != 0:
                detail = err_msg or (err_b or out_b).decode("utf-8", errors="replace").strip()[:1200]
                raise RuntimeError(f"rustc IR emission failed:\n{detail}")
            text = _read_ir_lossless_lf(tmp_ll)
            if strip_optnone:
                text, _ = _strip_optnone_from_ir(text)
            tmp_ll.write_bytes(_encode_ir_lossless_lf(text))
            _verify_ir_module(tmp_ll, ir_tools)
            if out_ll.is_symlink():
                out_ll.unlink()
            os.replace(tmp_ll, out_ll)
            return out_ll, lang

        raise ValueError(f"Unhandled language: {lang}")
    except BaseException:
        try:
            tmp_ll.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _verify_ir_module(ll_path: Path, ir_tools: LLVMIRTools) -> None:
    rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(
        [ir_tools.opt_exe, "-passes=verify", "-disable-output", str(ll_path)],
        timeout=30,
    )
    if err_msg:
        raise RuntimeError(f"LLVM IR verification error for `{ll_path}`: {err_msg}")
    if rc != 0:
        detail = (err_b or out_b).decode("utf-8", errors="replace").strip()[:800]
        raise RuntimeError(f"LLVM IR verification failed for `{ll_path}`:\n{detail}")


def extract_function_ir(
    in_ll: Path,
    func_name: str,
    out_ll: Path,
    *,
    ir_tools: LLVMIRTools | None = None,
    recursive: bool = True,
) -> Path:
    """Extract a hotspot function (and internal callees via `--recursive`) using `llvm-extract`, verified fail-closed."""
    ir_tools = ir_tools or resolve_llvm_ir_tools()
    if not isinstance(func_name, str) or not _SYMBOL_RE.fullmatch(func_name):
        raise ValueError(f"Invalid LLVM function symbol name: `{func_name!r}`")
    out_ll = Path(out_ll).resolve()
    out_ll.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_ll.name}.", suffix=".ll", dir=str(out_ll.parent))
    os.close(fd)
    tmp_ll = Path(tmp_name)
    try:
        cmd = [ir_tools.extract_exe, f"--func={func_name}"]
        if recursive:
            cmd.append("--recursive")
        cmd.extend(["-S", str(in_ll), "-o", str(tmp_ll)])
        rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd, timeout=30)
        if err_msg or rc != 0:
            detail = err_msg or (err_b or out_b).decode("utf-8", errors="replace").strip()[:800]
            raise RuntimeError(f"llvm-extract failed for function `{func_name}`:\n{detail}")
        _verify_ir_module(tmp_ll, ir_tools)
        if out_ll.is_symlink():
            out_ll.unlink()
        os.replace(tmp_ll, out_ll)
        return out_ll
    except BaseException:
        try:
            tmp_ll.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def summarize_ir_module(ll_path: Path, func_name: str | None = None) -> dict[str, Any]:
    """Compute compact static IR summary (functions, instructions, loops/backedges, calls, vector types)."""
    text = ll_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    triple_m = re.search(r'^target triple\s*=\s*"([^"]+)"', text, re.MULTILINE)
    target_triple = triple_m.group(1) if triple_m else ""

    defined_funcs: list[str] = []
    func_body: list[str] = []
    in_target = False
    for ln in lines:
        m = re.match(r"^define\b.*?@([A-Za-z0-9_$.\"-]+)\(", ln)
        if m:
            fname = m.group(1).strip('"')
            defined_funcs.append(fname)
            in_target = (func_name is None and len(defined_funcs) == 1) or (func_name == fname)
            if in_target:
                func_body.append(ln)
            continue
        if in_target:
            func_body.append(ln)
            if ln.strip() == "}":
                in_target = False

    body_txt = "\n".join(func_body) if func_body else text
    inst_lines = [ln for ln in body_txt.splitlines() if ln.startswith("  ") and not ln.strip().startswith(";")]
    bb_count = sum(1 for ln in body_txt.splitlines() if re.match(r"^[A-Za-z0-9_$.-]+:\s*(?:;.*)?$", ln))
    call_count = sum(1 for ln in inst_lines if re.search(r"\b(?:call|invoke)\b", ln))
    mem_count = sum(1 for ln in inst_lines if re.search(r"\b(?:load|store|getelementptr)\b", ln))
    fp_count = sum(1 for ln in inst_lines if re.search(r"\b(?:fadd|fsub|fmul|fdiv|fma|fcmp)\b", ln))
    vec_count = sum(1 for ln in inst_lines if re.search(r"<\s*(?:vscale\s+x\s+)?\d+\s*x\s*", ln))
    phi_count = sum(1 for ln in inst_lines if " = phi " in ln)

    return {
        "target_triple": target_triple,
        "defined_functions": defined_funcs[:24],
        "target_function": func_name or (defined_funcs[0] if defined_funcs else ""),
        "instruction_count": len(inst_lines),
        "basic_blocks": bb_count,
        "phi_nodes": phi_count,
        "memory_ops": mem_count,
        "fp_ops": fp_count,
        "vector_ops": vec_count,
        "calls": call_count,
        "ir_snippet": "\n".join(func_body[:80]) if func_body else "\n".join(lines[:80]),
    }


# ---------------------------------------------------------------------------
# `llvm-mca` Hot-Loop Auto-Annotator & Structured Microarchitecture Parser
# ---------------------------------------------------------------------------

@dataclass
class MCATelemetry:
    ok: bool = False
    region_kind: str = "unavailable"  # "hot_loop" | "whole_function" | "unavailable"
    ipc: float | None = None
    uops_per_cycle: float | None = None
    block_rthroughput: float | None = None
    total_cycles: int | None = None
    dispatch_width: int | None = None
    backend_pressure_pct: float | None = None
    data_dep_pct: float | None = None
    top_bottleneck_ports: list[tuple[str, float]] = field(default_factory=list)
    spill_count: int = 0
    reload_count: int = 0
    total_insns: int = 0
    simd_insns: int = 0
    branch_insns: int = 0
    hot_loop_asm: str = ""
    bottleneck_summary: str = ""
    error: str = ""


_SPILL_RE = re.compile(r"(?:#|//)\s*\d+-byte\s+Folded\s+Spill\b", re.IGNORECASE)
_RELOAD_RE = re.compile(r"(?:#|//)\s*\d+-byte\s+Folded\s+Reload\b", re.IGNORECASE)
_LOCAL_LABEL_RE = re.compile(r"^(\.?L[A-Za-z0-9_$.]+):(?:\s|$)")
_X86_JUMP_TO_LOCAL_RE = re.compile(r"^\s+(?:j[a-z]{1,4}|loop(?:ne|nz|e|z)?)\s+(\.?L[A-Za-z0-9_$.]+)\b", re.IGNORECASE)
_ARM64_JUMP_TO_LOCAL_RE = re.compile(
    r"^\s+(?:b(?:\.[a-z]{2})?|cbn?z|tbn?z)\s+(?:[^,\n]+,\s*)*(\.?L[A-Za-z0-9_$.]+)\b",
    re.IGNORECASE,
)
_CALL_ASM_RE = re.compile(r"^\s+(?:callq?|bl|blr)\b", re.IGNORECASE)
_FUNC_END_RE = re.compile(r"^\s*\.(?:seh_endproc|cfi_endproc|size)\b")
_GLOBAL_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_$.]*):(?:\s|$)")
_DIRECTIVE_LINE_RE = re.compile(r"^\s*\.[A-Za-z0-9_]+")


_LOCAL_ASM_LABEL_RE = re.compile(r"^(?:\.L|L(?:BB|tmp|loh|C|CPI|JTI|_))\w*")


def _extract_func_asm_lines(asm_text: str, symbol_name: str | None) -> list[str]:
    """Extract lines belonging to `symbol_name`. Returns `[]` if `symbol_name` is specified but missing (no silent fallback)."""
    lines = asm_text.splitlines()
    if not symbol_name:
        return lines
    targets = {symbol_name, f"_{symbol_name}"}
    in_fn = False
    out: list[str] = []
    for ln in lines:
        if not in_fn:
            m = _GLOBAL_LABEL_RE.match(ln)
            if m and m.group(1) in targets:
                in_fn = True
                out.append(ln)
        else:
            if _FUNC_END_RE.match(ln):
                break
            m = _GLOBAL_LABEL_RE.match(ln)
            if m and not _LOCAL_ASM_LABEL_RE.match(m.group(1)):
                break
            out.append(ln)
    return out


def _annotate_hot_loop_for_mca(
    asm_lines: list[str],
    arch_family: str,
) -> tuple[str, str, str]:
    """Locate the hottest inner loop in function `.s` and emit an MCA-annotated assembly snippet.

    Returns `(annotated_asm_text, region_kind, hot_loop_snippet)`.
    """
    label_idx: dict[str, int] = {}
    backedges: list[tuple[int, int]] = []  # (start_idx, end_idx)
    jmp_re = _ARM64_JUMP_TO_LOCAL_RE if arch_family == "aarch64" else _X86_JUMP_TO_LOCAL_RE

    for idx, ln in enumerate(asm_lines):
        lm = _LOCAL_LABEL_RE.match(ln)
        if lm:
            label_idx[lm.group(1)] = idx
            continue
        jm = jmp_re.match(ln)
        if jm:
            tgt = jm.group(1)
            if tgt in label_idx and label_idx[tgt] < idx:
                backedges.append((label_idx[tgt], idx))

    def _is_insn(ln: str) -> bool:
        s = ln.strip()
        if not s or s.startswith(("#", "//", ";")) or s.endswith(":"):
            return False
        if _DIRECTIVE_LINE_RE.match(ln):
            return False
        return True

    if backedges:
        # Score loops: prefer call-free, SIMD-rich, reasonably compact inner loops
        best: tuple[float, int, int] | None = None
        for s_i, e_i in backedges:
            body = [ln for ln in asm_lines[s_i : e_i + 1] if _is_insn(ln)]
            if not body:
                continue
            has_call = any(_CALL_ASM_RE.match(ln) for ln in body)
            xmm, ymm, zmm, _ = count_asm_telemetry(body, arch_family=arch_family)
            simd = xmm + ymm * 2 + zmm * 3
            # Prefer call-free inner loops with highest SIMD/compute density
            score = (1000.0 if not has_call else 0.0) + simd * 10.0 + min(len(body), 80) * 0.5
            # Penalize giant outer loops wrapping sub-loops
            nested_labels = sum(1 for ln in asm_lines[s_i + 1 : e_i] if _LOCAL_LABEL_RE.match(ln))
            score -= nested_labels * 15.0
            if best is None or score > best[0]:
                best = (score, s_i, e_i)
        if best is not None:
            _, s_i, e_i = best
            # Strip trailing back-edge branch (`e_i`) to prevent MCA undefined-label / jump noise while preserving loop body ops
            loop_insns = [ln for ln in asm_lines[s_i + 1 : e_i] if _is_insn(ln)]
            if not loop_insns and _is_insn(asm_lines[e_i]):
                loop_insns = [asm_lines[e_i]]
            mca_lines = ["# LLVM-MCA-BEGIN ivaldi_hot_loop", *loop_insns, "# LLVM-MCA-END"]
            snippet = "\n".join(asm_lines[s_i : min(e_i + 1, s_i + 48)])
            return "\n".join(mca_lines) + "\n", "hot_loop", snippet

    # Fallback: straight-line function body (no loops)
    fn_insns = [ln for ln in asm_lines if _is_insn(ln)]
    if fn_insns:
        mca_lines = ["# LLVM-MCA-BEGIN ivaldi_func_body", *fn_insns[:160], "# LLVM-MCA-END"]
        return "\n".join(mca_lines) + "\n", "whole_function", "\n".join(fn_insns[:45])
    return "", "unavailable", ""


def parse_mca_output(stdout: str) -> dict[str, Any]:
    """Parse key microarchitecture metrics from `llvm-mca --bottleneck-analysis --summary-view`."""
    def _float_m(pat: str) -> float | None:
        m = re.search(pat, stdout, re.MULTILINE)
        return float(m.group(1)) if m else None

    def _int_m(pat: str) -> int | None:
        m = re.search(pat, stdout, re.MULTILINE)
        return int(m.group(1)) if m else None

    ports: list[tuple[str, float]] = []
    in_rp = False
    for ln in stdout.splitlines():
        if "Resource Pressure" in ln and "[" in ln:
            in_rp = True
            continue
        if in_rp:
            pm = re.match(r"^\s*-\s+([A-Za-z0-9_.-]+)\s+\[\s*([0-9.]+)%\s*\]", ln)
            if pm:
                ports.append((pm.group(1), float(pm.group(2))))
            elif ln.strip() and not ln.strip().startswith("-"):
                in_rp = False
    ports.sort(key=lambda kv: kv[1], reverse=True)

    return {
        "ipc": _float_m(r"^IPC:\s+([0-9.]+)"),
        "uops_per_cycle": _float_m(r"^uOps Per Cycle:\s+([0-9.]+)"),
        "block_rthroughput": _float_m(r"^Block RThroughput:\s+([0-9.]+)"),
        "total_cycles": _int_m(r"^Total Cycles:\s+(\d+)"),
        "dispatch_width": _int_m(r"^Dispatch Width:\s+(\d+)"),
        "backend_pressure_pct": _float_m(r"Cycles with backend pressure increase\s*\[\s*([0-9.]+)%\s*\]"),
        "data_dep_pct": _float_m(r"Data Dependencies:\s*\[\s*([0-9.]+)%\s*\]"),
        "top_bottleneck_ports": ports[:4],
    }


def analyze_asm_with_mca(
    asm_path: Path,
    *,
    ir_tools: LLVMIRTools,
    symbol_name: str | None = None,
    arch_family: str = "x86_64",
    target_triple: str | None = None,
    mcpu: str = "native",
    mattr: str = "",
) -> MCATelemetry:
    """Analyze `.s` assembly using `llvm-mca` (auto-annotating hottest inner loop) and spill counters."""
    mcpu, mattr = validate_mcpu_mattr(mcpu, mattr)
    asm_text = asm_path.read_text(encoding="utf-8", errors="replace")
    fn_lines = _extract_func_asm_lines(asm_text, symbol_name)
    if symbol_name and not fn_lines:
        return MCATelemetry(
            ok=False,
            region_kind="unavailable",
            error=f"symbol_not_found: `{symbol_name}` not located in `{asm_path.name}`",
        )
    spills = sum(1 for ln in fn_lines if _SPILL_RE.search(ln))
    reloads = sum(1 for ln in fn_lines if _RELOAD_RE.search(ln))

    insn_lines = [
        ln
        for ln in fn_lines
        if ln.strip()
        and not ln.strip().startswith(("#", "//", ";"))
        and not ln.strip().endswith(":")
        and not _DIRECTIVE_LINE_RE.match(ln)
    ]
    xmm, ymm, zmm, branches = count_asm_telemetry(insn_lines, arch_family=arch_family)
    simd_total = xmm + ymm + zmm

    mca_input, region_kind, hot_snippet = _annotate_hot_loop_for_mca(fn_lines, arch_family)
    if not mca_input:
        return MCATelemetry(
            ok=False,
            region_kind="unavailable",
            spill_count=spills,
            reload_count=reloads,
            total_insns=len(insn_lines),
            simd_insns=simd_total,
            branch_insns=branches,
            error="No analyzable instructions found in assembly",
        )

    cmd = [ir_tools.mca_exe, "--summary-view", "--bottleneck-analysis"]
    if target_triple:
        cmd.append(f"-mtriple={target_triple}")
    if mcpu:
        cmd.append(f"-mcpu={mcpu}")
    if mattr:
        cmd.append(f"-mattr={mattr}")

    mca_bytes = mca_input.encode("utf-8")
    rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd, input_bytes=mca_bytes, timeout=25)

    # Some targets do not support --bottleneck-analysis; retry with --summary-view alone cleanly
    if not err_msg and rc != 0 and "--bottleneck-analysis" in cmd:
        cmd_retry = [c for c in cmd if c != "--bottleneck-analysis"]
        rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(cmd_retry, input_bytes=mca_bytes, timeout=25)

    if err_msg or rc != 0:
        detail = err_msg or (err_b or out_b).decode("utf-8", errors="replace").strip()[:400]
        return MCATelemetry(
            ok=False,
            region_kind=region_kind,
            spill_count=spills,
            reload_count=reloads,
            total_insns=len(insn_lines),
            simd_insns=simd_total,
            branch_insns=branches,
            hot_loop_asm=hot_snippet,
            error=detail,
        )

    parsed = parse_mca_output(out_b.decode("utf-8", errors="replace"))
    ipc = parsed["ipc"]
    rt = parsed["block_rthroughput"]
    bp = parsed["backend_pressure_pct"]
    dd = parsed["data_dep_pct"]
    ports = parsed["top_bottleneck_ports"]
    ports_str = ", ".join(f"{p}:{v:.0f}%" for p, v in ports[:3]) if ports else "none"
    summary_parts = [
        f"{region_kind}",
        f"IPC={ipc:.2f}" if ipc is not None else "IPC=N/A",
        f"RThroughput={rt:.1f}" if rt is not None else "RThroughput=N/A",
        f"spills={spills}/{reloads}",
        f"insns={len(insn_lines)}(simd={simd_total},br={branches})",
    ]
    if bp is not None:
        summary_parts.append(f"pressure={bp:.1f}%")
    if ports:
        summary_parts.append(f"ports=[{ports_str}]")
    if dd is not None:
        summary_parts.append(f"data_dep={dd:.1f}%")

    return MCATelemetry(
        ok=(ipc is not None or rt is not None),
        region_kind=region_kind,
        ipc=ipc,
        uops_per_cycle=parsed["uops_per_cycle"],
        block_rthroughput=rt,
        total_cycles=parsed["total_cycles"],
        dispatch_width=parsed["dispatch_width"],
        backend_pressure_pct=bp,
        data_dep_pct=dd,
        top_bottleneck_ports=ports,
        spill_count=spills,
        reload_count=reloads,
        total_insns=len(insn_lines),
        simd_insns=simd_total,
        branch_insns=branches,
        hot_loop_asm=hot_snippet,
        bottleneck_summary=" | ".join(summary_parts),
    )


# ---------------------------------------------------------------------------
# End-to-End `opt` -> `llc` -> `llvm-mca` -> Benchmark Execution
# ---------------------------------------------------------------------------

@dataclass
class IRCandidateResult:
    candidate_id: str
    plan: IROptPlan
    compiled: bool = False
    error: str = ""
    opt_ll_path: str = ""
    asm_path: str = ""
    obj_path: str = ""
    opt_ll_sha256: str = ""
    asm_sha256: str = ""
    obj_sha256: str = ""
    remarks_applied: list[str] = field(default_factory=list)
    remarks_missed: list[str] = field(default_factory=list)
    mca: MCATelemetry = field(default_factory=MCATelemetry)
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
        if not self.compiled:
            return False
        if self.benchmark_mode == "static_mca_only":
            return self.mca.ok
        return (
            self.benchmark_ok
            and self.checksum_matched
            and self.median_ms is not None
            and math.isfinite(self.median_ms)
            and self.median_ms > 0.0
        )


def _parse_opt_remarks(stderr: str) -> tuple[list[str], list[str]]:
    applied: list[str] = []
    missed: list[str] = []
    for ln in stderr.splitlines():
        s = ln.strip()
        if "remark:" not in s:
            continue
        low = s.lower()
        if any(k in low for k in ("not vectorized", "not unrolled", "not inlined", "cannot", "failed", "missed")):
            if s not in missed and len(missed) < 12:
                missed.append(s[:220])
        else:
            if s not in applied and len(applied) < 12:
                applied.append(s[:220])
    return applied, missed


def compile_ir_with_plan(
    raw_ll: Path,
    plan: IROptPlan,
    out_dir: Path,
    candidate_id: str,
    *,
    ir_tools: LLVMIRTools,
    symbol_name: str | None = None,
    arch_family: str = "x86_64",
    target_triple: str | None = None,
    mcpu: str = "native",
    mattr: str = "",
    emit_object: bool = True,
    raw_ir_bytes: bytes | None = None,
) -> IRCandidateResult:
    """Run `opt` -> `llc` (`.s` and `.o`) -> `llvm-mca` deterministically for a validated `IROptPlan`."""
    # Re-validate plan & identifiers even if caller constructed them directly (defense in depth)
    candidate_id = validate_candidate_id(candidate_id)
    mcpu, mattr = validate_mcpu_mattr(mcpu, mattr)
    plan = validate_opt_plan(plan.passes, plan.opt_flags, plan.llc_flags, plan.rationale)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_ll = _safe_child_path(out_dir, f"{candidate_id}.opt.ll")
    asm_s = _safe_child_path(out_dir, f"{candidate_id}.s")
    obj_o = _safe_child_path(out_dir, f"{candidate_id}.o")

    res = IRCandidateResult(candidate_id=candidate_id, plan=plan)

    # 1. Middle-end `opt` via binary stdin -> stdout (`-o -`) so `; ModuleID = '<stdin>'` is 100% path-independent & LF-pure!
    src_bytes = raw_ir_bytes if raw_ir_bytes is not None else raw_ll.read_bytes()
    raw_ir_lf = src_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    # Resolve concrete target triple & CPU consistently so initial eval and lockfile rebuild invoke identical `opt`/`llc` argv
    concrete_triple, mcpu = resolve_concrete_target_and_cpu(
        target_triple, mcpu, ir_tools, raw_ir_bytes=raw_ir_lf
    )
    eff_triple: str | None = concrete_triple or target_triple
    opt_cmd: list[str] = [
        ir_tools.opt_exe,
        f"-passes={plan.passes}",
        "-pass-remarks=loop-vectorize|loop-unroll|slp-vectorizer|inline|licm",
        "-pass-remarks-missed=loop-vectorize|loop-unroll|slp-vectorizer|inline|licm",
        "-S",
        *plan.opt_flags,
    ]
    if eff_triple:
        opt_cmd.append(f"-mtriple={eff_triple}")
    if mcpu:
        opt_cmd.append(f"-mcpu={mcpu}")
    if mattr:
        opt_cmd.append(f"-mattr={mattr}")
    opt_cmd.extend(["-o", "-"])

    rc, opt_out_b, opt_err_b, err_msg = _run_cmd_with_tree_kill(opt_cmd, input_bytes=raw_ir_lf, timeout=45)
    if err_msg:
        res.error = f"opt error: {err_msg}"
        return res
    if rc != 0:
        detail = (opt_err_b or opt_out_b).decode("utf-8", errors="replace").strip()[:800]
        res.error = f"opt failed: {detail}"
        return res

    opt_ir_lf = opt_out_b.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    _atomic_write_bytes(opt_ll, opt_ir_lf)
    res.remarks_applied, res.remarks_missed = _parse_opt_remarks(opt_err_b.decode("utf-8", errors="replace"))

    # 2. Back-end `llc` -> `.s` assembly (stdin keeps `.file` path-independent; relocation-model depends strictly on target_triple!)
    has_opt_level = any(f in ("-O2", "-O3") for f in plan.llc_flags)
    llc_base: list[str] = [ir_tools.llc_exe]
    if not has_opt_level:
        llc_base.append("-O3")
    if eff_triple:
        llc_base.append(f"-mtriple={eff_triple}")
    if mcpu:
        llc_base.append(f"-mcpu={mcpu}")
    if mattr:
        llc_base.append(f"-mattr={mattr}")
    if arch_family != "x86_64" or not is_windows_triple(eff_triple):
        llc_base.append("-relocation-model=pic")
    llc_base.extend(plan.llc_flags)

    rc, asm_out_b, asm_err_b, err_msg = _run_cmd_with_tree_kill(
        [*llc_base, "-filetype=asm", "-o", "-"],
        input_bytes=opt_ir_lf,
        timeout=45,
    )
    if err_msg:
        res.error = f"llc (.s) error: {err_msg}"
        return res
    if rc != 0:
        detail = (asm_err_b or asm_out_b).decode("utf-8", errors="replace").strip()[:800]
        res.error = f"llc (.s) failed: {detail}"
        return res
    asm_lf = asm_out_b.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    _atomic_write_bytes(asm_s, asm_lf)

    # 3. Back-end `llc` -> `.o` object file via stdout (`-o -`) so COFF S_OBJNAME / ELF paths are 100% reproducible
    if emit_object:
        rc, obj_out_b, obj_err_b, err_msg = _run_cmd_with_tree_kill(
            [*llc_base, "-filetype=obj", "-o", "-"],
            input_bytes=opt_ir_lf,
            timeout=45,
        )
        if err_msg:
            res.error = f"llc (.o) error: {err_msg}"
            return res
        if rc != 0:
            detail = (obj_err_b or obj_out_b).decode("utf-8", errors="replace").strip()[:800]
            res.error = f"llc (.o) failed: {detail}"
            return res
        _atomic_write_bytes(obj_o, obj_out_b)
        res.obj_path = str(obj_o)
        res.obj_sha256 = sha256_bytes(obj_o)

    # 4. Static microarchitecture analysis via `llvm-mca`
    res.mca = analyze_asm_with_mca(
        asm_s,
        ir_tools=ir_tools,
        symbol_name=symbol_name,
        arch_family=arch_family,
        target_triple=eff_triple,
        mcpu=mcpu,
        mattr=mattr,
    )

    res.compiled = True
    res.opt_ll_path = str(opt_ll)
    res.asm_path = str(asm_s)
    res.opt_ll_sha256 = sha256_bytes_lf(opt_ir_lf)
    res.asm_sha256 = sha256_bytes_lf(asm_lf)
    return res


_NONFINITE_TOKENS = frozenset({"nan", "-nan", "+nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"})


def _is_nonfinite_checksum(val: str) -> bool:
    low = val.strip().lower()
    if low in _NONFINITE_TOKENS:
        return True
    try:
        return not math.isfinite(float(low))
    except ValueError:
        return False


def _checksums_match(expected: str, got: str, *, rtol: float = 1e-4, atol: float = 1e-5) -> bool:
    if _is_nonfinite_checksum(expected) or _is_nonfinite_checksum(got):
        return False
    e_s = expected.strip()
    g_s = got.strip()
    # Exact arbitrary-precision integer equality BEFORE float conversion (prevents >2^53 u64 hash collisions!)
    try:
        ei = int(e_s, 10)
        gi = int(g_s, 10)
        return ei == gi
    except ValueError:
        pass
    try:
        ef = float(e_s)
        gf = float(g_s)
        return abs(ef - gf) <= max(atol, rtol * max(abs(ef), abs(gf)))
    except ValueError:
        return e_s == g_s


def _parse_bench_sentinel(stdout: str) -> dict[str, Any]:
    for ln in reversed(stdout.splitlines()):
        s = ln.strip()
        if s.startswith(_BENCH_SENTINEL):
            raw = s[len(_BENCH_SENTINEL) :].strip()
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Benchmark sentinel payload is not a JSON object")
            return data
    raise ValueError(f"Missing `{_BENCH_SENTINEL}{{...}}` line in benchmark output")


def _strip_win_outer_quotes(tok: str) -> str:
    if len(tok) >= 2 and ((tok[0] == '"' and tok[-1] == '"') or (tok[0] == "'" and tok[-1] == "'")):
        return tok[1:-1]
    return tok


def evaluate_ir_candidate(
    raw_ll: Path,
    plan: IROptPlan,
    out_dir: Path,
    candidate_id: str,
    *,
    ir_tools: LLVMIRTools,
    tc: TargetToolchain,
    symbol_name: str | None = None,
    mcpu: str = "native",
    mattr: str = "",
    driver_path: Path | None = None,
    bench_cmd_template: str | list[str] | None = None,
    expected_checksum: str | None = None,
    checksum_rtol: float = 1e-4,
    checksum_atol: float = 1e-5,
    extra_link_flags: list[str] | None = None,
    timeout_s: int = 35,
) -> IRCandidateResult:
    """Compile via `opt`+`llc`, analyze via `llvm-mca`, and run real benchmark under `CPU_EVAL_LOCK`."""
    candidate_id = validate_candidate_id(candidate_id)
    mcpu, mattr = validate_mcpu_mattr(mcpu, mattr)
    clean_link_flags = validate_link_flags(extra_link_flags)

    with CPU_EVAL_LOCK:
        res = compile_ir_with_plan(
            raw_ll,
            plan,
            out_dir,
            candidate_id,
            ir_tools=ir_tools,
            symbol_name=symbol_name,
            arch_family=tc.arch_family,
            target_triple=tc.target_triple,
            mcpu=mcpu,
            mattr=mattr,
            emit_object=(driver_path is not None or bench_cmd_template is not None),
        )
        if not res.compiled:
            return res

        if driver_path is None and bench_cmd_template is None:
            res.benchmark_mode = "static_mca_only"
            res.benchmark_ok = False
            res.checksum_matched = False
            return res

        if driver_path is not None:
            res.benchmark_mode = "driver"
            drv = Path(driver_path).resolve()
            if not drv.is_file():
                res.error = f"Benchmark driver not found: {drv}"
                return res
            exe_sfx = ".exe" if tc.is_windows else ""
            exe_path = _safe_child_path(Path(out_dir), f"{candidate_id}_bench{exe_sfx}")
            drv_lang = detect_source_language(drv)
            if drv_lang in ("c", "cpp"):
                cc = tc.clangxx_exe if drv_lang == "cpp" else tc.clang_exe
                link_cmd = [cc, *tc.target_clang_args(), "-O2", str(drv), res.obj_path, "-o", str(exe_path)]
                if not tc.is_windows:
                    link_cmd.append("-lm")
                if clean_link_flags:
                    link_cmd.extend(clean_link_flags)
                env = os.environ.copy()
            elif drv_lang == "rust":
                rustc_exe, _ = resolve_rustc_tool()
                link_cmd = [
                    rustc_exe,
                    "-C",
                    "opt-level=3",
                    "-C",
                    "panic=abort",
                    str(drv),
                    "-C",
                    f"link-arg={res.obj_path}",
                    "-o",
                    str(exe_path),
                ]
                if clean_link_flags:
                    for fl in clean_link_flags:
                        link_cmd.extend(["-C", f"link-arg={fl}"])
                env = os.environ.copy()
                if sys.platform == "win32":
                    mingw_bin = Path.home() / ".cargo" / "mingw64" / "bin"
                    if mingw_bin.is_dir():
                        env["PATH"] = str(mingw_bin) + os.pathsep + env.get("PATH", "")
            else:
                res.error = f"Unsupported driver language `{drv_lang}` (expected .c/.cpp/.rs)"
                return res

            rc, out_b, err_b, err_msg = _run_cmd_with_tree_kill(link_cmd, timeout=45, env=env)
            if err_msg:
                res.error = f"Linking benchmark driver error: {err_msg}"
                return res
            if rc != 0:
                detail = (err_b or out_b).decode("utf-8", errors="replace").strip()[:800]
                res.error = f"Linking benchmark driver failed: {detail}"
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
                "ll": res.opt_ll_path,
                "dir": str(Path(out_dir).resolve()),
            }
            # Single-pass placeholder substitution prevents nested/double expansion when paths contain `{asm}` etc.
            run_argv = [_BENCH_PLACEHOLDER_RE.sub(lambda m: subs[m.group(1)], tok) for tok in tokens]
            if Path(run_argv[0]).suffix.lower() in (".bat", ".cmd"):
                res.error = (
                    f"Refusing `.bat`/`.cmd` benchmark wrapper `{run_argv[0]}` "
                    "(Windows cmd.exe BatBadBut injection guard); invoke `python`/`exe` directly."
                )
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
        if not isinstance(med, (int, float)) or not math.isfinite(float(med)) or float(med) <= 0.0:
            res.error = f"Invalid benchmark median_ms: {med!r}"
            return res

        chk = str(payload.get("checksum", "")).strip()
        if not chk or _is_nonfinite_checksum(chk):
            res.error = f"Benchmark JSON missing valid finite `checksum` field (got {chk!r})"
            return res

        res.benchmark_ok = True
        res.median_ms = float(med)
        if isinstance(payload.get("iqr_ms"), (int, float)):
            res.iqr_ms = float(payload["iqr_ms"])
        if isinstance(payload.get("throughput"), (int, float)):
            res.throughput = float(payload["throughput"])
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
                res.error = f"Checksum mismatch vs default<O3> baseline: expected={expected_checksum}, got={chk}"
        return res


# ---------------------------------------------------------------------------
# Zero-LLM Deterministic IR Lockfile (`ivaldi_ir.lock.json`)
# ---------------------------------------------------------------------------

def resolve_concrete_target_and_cpu(
    target_triple: str | None,
    mcpu: str,
    ir_tools: LLVMIRTools,
    *,
    raw_ll: Path | None = None,
    raw_ir_bytes: bytes | None = None,
) -> tuple[str, str]:
    """Expand empty `target_triple` and `mcpu='native'` into concrete values (preferring IR's own triple, then `llc --version`)."""
    triple_c = (target_triple or "").strip()
    mcpu_c = (mcpu or "").strip()
    if not triple_c:
        head_bytes: bytes | None = None
        if raw_ir_bytes is not None:
            head_bytes = raw_ir_bytes[:4096]
        elif raw_ll is not None and raw_ll.is_file():
            head_bytes = raw_ll.read_bytes()[:4096]
        if head_bytes:
            head = head_bytes.decode("utf-8", errors="ignore")
            tm = re.search(r'^target triple\s*=\s*"([^"]+)"', head, re.MULTILINE)
            if tm:
                triple_c = tm.group(1).strip()
    if not triple_c or mcpu_c == "native":
        def_triple, host_cpu = query_llvm_host_info(ir_tools.llc_exe)
        if not triple_c:
            triple_c = def_triple
        if mcpu_c == "native":
            if target_triple and target_triple.strip():
                # Cross-target should never inherit host CPU
                mcpu_c = "generic"
            elif host_cpu and host_cpu != "native":
                mcpu_c = host_cpu
            else:
                mcpu_c = "generic"
    mcpu_c, _ = validate_mcpu_mattr(mcpu_c, "")
    return triple_c, mcpu_c


def write_ir_lockfile(
    bundle_dir: Path,
    *,
    raw_ll: Path,
    source_language: str,
    symbol_name: str,
    target_triple: str | None,
    mcpu: str,
    mattr: str,
    ir_tools: LLVMIRTools,
    baseline: IRCandidateResult,
    champion: IRCandidateResult,
) -> Path:
    """Write a deterministic, zero-LLM rebuildable `ivaldi_ir.lock.json` bundle atomically (no symlink follow)."""
    bundle_dir = Path(bundle_dir).resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    concrete_triple, concrete_mcpu = resolve_concrete_target_and_cpu(target_triple, mcpu, ir_tools, raw_ll=raw_ll)
    _, clean_mattr = validate_mcpu_mattr(concrete_mcpu, mattr)

    raw_lf = raw_ll.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    locked_raw_ll = bundle_dir / "input_raw.ll"
    _atomic_write_bytes(locked_raw_ll, raw_lf)
    input_sha = sha256_bytes_lf(raw_lf)

    verified_runtime = bool(
        champion.benchmark_mode != "static_mca_only"
        and champion.benchmark_ok
        and champion.checksum_matched
        and champion.median_ms is not None
        and champion.median_ms > 0.0
    )

    speedup: float | None = None
    if (
        baseline.median_ms is not None
        and champion.median_ms is not None
        and baseline.median_ms > 0.0
        and champion.median_ms > 0.0
    ):
        speedup = round(baseline.median_ms / champion.median_ms, 4)

    lock_doc = {
        "schema": "ivaldi.ir_lock/v1",
        "symbol_name": symbol_name,
        "source_language": source_language,
        "llvm_version": ir_tools.llvm_version,
        "target_triple": concrete_triple,
        "mcpu": concrete_mcpu,
        "mattr": clean_mattr,
        "verified_runtime": verified_runtime,
        "ranking_basis": "runtime_median_ms" if verified_runtime else "static_mca_only",
        "emit_object": bool(champion.obj_sha256),
        "input_ir_relpath": "input_raw.ll",
        "input_ir_sha256": input_sha,
        "opt_passes": champion.plan.passes,
        "opt_flags": list(champion.plan.opt_flags),
        "llc_flags": list(champion.plan.llc_flags),
        "rationale": champion.plan.rationale,
        "optimized_ir_sha256": champion.opt_ll_sha256,
        "asm_sha256": champion.asm_sha256,
        "obj_sha256": champion.obj_sha256,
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
    lock_path = bundle_dir / "ivaldi_ir.lock.json"
    _atomic_write_bytes(lock_path, (json.dumps(lock_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return lock_path


def _require_sha256(doc: dict[str, Any], key: str) -> str:
    val = str(doc.get(key, "")).strip().lower()
    if not _SHA256_RE.fullmatch(val):
        raise ValueError(f"Lockfile field `{key}` must be a 64-char hex SHA-256 string, got {doc.get(key)!r}")
    return val


def rebuild_from_ir_lockfile(
    lock_path: Path,
    out_dir: Path,
    *,
    llvm_bin_dir: Path | str | None = None,
    allow_drift: bool = False,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """100% Zero-LLM deterministic rebuild & SHA-256 verification from an `ivaldi_ir.lock.json` file."""
    lock_path = Path(lock_path).resolve()
    if not lock_path.is_file():
        raise FileNotFoundError(f"IR lockfile not found: {lock_path}")
    bundle_dir = lock_path.parent.resolve()
    doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != "ivaldi.ir_lock/v1":
        raise ValueError(f"Unsupported IR lockfile schema: {doc.get('schema') if isinstance(doc, dict) else type(doc)!r}")

    if doc.get("verified_runtime") is False and not allow_unverified:
        raise ValueError(
            "Refusing to rebuild unverified `static_mca_only` lockfile (no runtime checksum verification). "
            "Pass `allow_unverified=True` / `--allow-unverified` to explicitly override."
        )

    rel = str(doc.get("input_ir_relpath", "")).strip()
    if not rel or "\\" in rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"Unsafe `input_ir_relpath` in lockfile: {rel!r}")
    raw_unres = bundle_dir / rel
    if raw_unres.is_symlink():
        raise ValueError(f"Refusing symlink `input_ir_relpath` in lockfile: {raw_unres}")
    raw_ll = raw_unres.resolve()
    try:
        raw_ll.relative_to(bundle_dir)
    except ValueError as exc:
        raise ValueError(f"Lockfile `input_ir_relpath` escapes bundle dir: {raw_ll}") from exc
    if not raw_ll.is_file():
        raise FileNotFoundError(f"Locked raw IR missing: {raw_ll}")

    expected_in_sha = _require_sha256(doc, "input_ir_sha256")
    expected_ir_sha = _require_sha256(doc, "optimized_ir_sha256")
    expected_asm_sha = _require_sha256(doc, "asm_sha256")
    emit_obj = bool(doc.get("emit_object", True))
    expected_obj_sha = _require_sha256(doc, "obj_sha256") if emit_obj else ""

    # Read input IR ONCE in memory to eliminate TOCTOU between SHA-256 check and compilation
    raw_ir_bytes = raw_ll.read_bytes()
    actual_in_sha = sha256_bytes_lf(raw_ir_bytes)
    if actual_in_sha != expected_in_sha:
        raise ValueError(f"Input IR SHA-256 mismatch: expected {expected_in_sha}, got {actual_in_sha}")

    plan = validate_opt_plan(
        str(doc.get("opt_passes", "")),
        list(doc.get("opt_flags", [])),
        list(doc.get("llc_flags", [])),
        str(doc.get("rationale", "")),
    )

    mcpu_raw = str(doc.get("mcpu", "")).strip()
    mattr_raw = str(doc.get("mattr", "")).strip()
    mcpu, mattr = validate_mcpu_mattr(mcpu_raw, mattr_raw)
    if (not mcpu or mcpu == "native") and not allow_drift:
        raise ValueError(f"Lockfile `mcpu` must be a concrete CPU name for deterministic rebuild, got {mcpu_raw!r}")

    sym_raw = str(doc.get("symbol_name", "")).strip()
    if sym_raw and not _SYMBOL_RE.fullmatch(sym_raw):
        raise ValueError(f"Invalid `symbol_name` in lockfile: {sym_raw!r}")
    sym = sym_raw or None

    ir_tools = resolve_llvm_ir_tools(llvm_bin_dir=llvm_bin_dir)
    target_triple = str(doc.get("target_triple", "")).strip() or None
    tc = resolve_toolchain(target_triple=target_triple) if target_triple else resolve_toolchain()

    rebuilt = compile_ir_with_plan(
        raw_ll,
        plan,
        out_dir,
        "rebuilt",
        ir_tools=ir_tools,
        symbol_name=sym,
        arch_family=tc.arch_family,
        target_triple=target_triple,
        mcpu=mcpu or "generic",
        mattr=mattr,
        emit_object=emit_obj,
        raw_ir_bytes=raw_ir_bytes,
    )
    if not rebuilt.compiled:
        raise RuntimeError(f"Deterministic IR rebuild failed: {rebuilt.error}")

    ir_match = rebuilt.opt_ll_sha256 == expected_ir_sha
    asm_match = rebuilt.asm_sha256 == expected_asm_sha
    obj_match = (not emit_obj) or (rebuilt.obj_sha256 == expected_obj_sha)
    all_match = ir_match and asm_match and obj_match
    if not all_match and not allow_drift:
        raise RuntimeError(
            f"Reproducible build SHA-256 drift detected (ir_match={ir_match}, asm_match={asm_match}, obj_match={obj_match}). "
            f"Lock LLVM={doc.get('llvm_version')}, current LLVM={ir_tools.llvm_version}."
        )

    return {
        "ok": all_match,
        "status": "ok" if all_match else "drift",
        "reproducible_match": all_match,
        "verified_runtime": bool(doc.get("verified_runtime", True)),
        "ir_match": ir_match,
        "asm_match": asm_match,
        "obj_match": obj_match,
        "opt_ll": rebuilt.opt_ll_path,
        "asm": rebuilt.asm_path,
        "obj": rebuilt.obj_path,
        "mca_summary": rebuilt.mca.bottleneck_summary,
        "llvm_version": ir_tools.llvm_version,
    }
