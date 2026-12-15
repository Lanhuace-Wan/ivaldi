"""Android NDK ELF Test/Benchmark Harness Compilation & ADB Cross-Target Evaluation Runner."""

from __future__ import annotations

import json
import posixpath
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .toolchain import resolve_toolchain

_LOW_PRIO_FLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_REMOTE_ROOT_RE = re.compile(r"^/data/local/tmp/[A-Za-z0-9_./-]+$")
_EXIT_SENTINEL = "__IVALDI_EXIT_CODE__="
_EXIT_SENTINEL_RE = re.compile(r"(?:^|\r?\n)__IVALDI_EXIT_CODE__=(-?\d+)\s*$")
_RESULT_PREFIX = "__IVALDI_RESULT__="
_CPP_EXTS = frozenset({".cc", ".cpp", ".cxx", ".c++"})
_WIN_PE_ONLY_FLAGS = frozenset({"-Wa,-mbig-obj", "-mno-incremental-linker-compatible"})


def _posix_quote(s: str) -> str:
    """Single-quote a string safely for POSIX `/system/bin/sh` on Android (host-OS independent)."""
    return "'" + s.replace("'", "'\"'\"'") + "'"


def compile_android_test_elf(
    sources: list[Path | str],
    output_path: Path | str,
    *,
    target_triple: str = "aarch64-linux-android23",
    ndk_root: Path | str | None = None,
    include_dirs: list[Path | str] | None = None,
    link_libs: list[Path | str] | None = None,
    extra_flags: list[str] | None = None,
    ubsan: bool = False,
    opt_level: str | None = None,
    timeout: int = 60,
) -> Path:
    """Compile a standalone PIE Android ELF test/benchmark executable using NDK `clang --target=<triple>`."""
    if not sources:
        raise ValueError("`sources` must contain at least one C/C++ source or object file")

    tc = resolve_toolchain(target_triple=target_triple, ndk_root=ndk_root)
    if not tc.is_android:
        raise ValueError(f"`compile_android_test_elf` requires an Android target triple, got `{target_triple}`")

    src_paths: list[str] = []
    has_cpp = False
    for raw_s in sources:
        sp = Path(raw_s)
        if not sp.is_file():
            raise FileNotFoundError(f"Source file not found for Android ELF compilation: {sp}")
        if sp.suffix.lower() in _CPP_EXTS:
            has_cpp = True
        src_paths.append(str(sp))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    opt = opt_level if opt_level is not None else ("-O1" if ubsan else "-O3")
    compiler_exe = tc.clangxx_exe if has_cpp else tc.clang_exe
    cmd: list[str] = [
        compiler_exe,
        *tc.target_clang_args(),
        opt,
        "-fPIE",
        "-pie",
    ]
    if has_cpp:
        cmd.append("-static-libstdc++")
    if ubsan:
        cmd.extend(["-g", "-fsanitize=undefined", "-fsanitize-trap=undefined", "-fno-sanitize=vptr,function"])

    for inc in include_dirs or ():
        cmd.append(f"-I{Path(inc)}")

    for fl in extra_flags or ():
        s = fl.strip()
        if not s or s in _WIN_PE_ONLY_FLAGS:
            continue
        cmd.append(s)

    cmd.extend(src_paths)

    has_lm = False
    for lib in link_libs or ():
        s_lib = str(lib).strip()
        if not s_lib:
            continue
        if s_lib == "-lm":
            has_lm = True
        cmd.append(s_lib)
    if not has_lm:
        cmd.append("-lm")

    cmd.extend(["-o", str(out_p)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_LOW_PRIO_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Android ELF compilation failed ({type(exc).__name__}): {exc}") from exc

    if proc.returncode != 0 or not out_p.is_file():
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[:2000]
        raise RuntimeError(f"Android ELF compilation failed (exit {proc.returncode}):\n{detail}")

    return out_p


@dataclass
class AdbEvalResult:
    ok: bool
    exit_code: int
    run_id: str
    remote_dir: str
    payload: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: str = ""


class AdbEvalRunner:
    """Push, execute, parse structured JSON stdout, and reliably clean up Android ELF harnesses via `adb`."""

    DEFAULT_REMOTE_ROOT = "/data/local/tmp/ivaldi_eval"

    def __init__(
        self,
        *,
        adb_executable: str = "adb",
        serial: str | None = None,
        remote_root: str = DEFAULT_REMOTE_ROOT,
        default_timeout: float = 30.0,
        cleanup_timeout: float = 15.0,
    ) -> None:
        norm_root = posixpath.normpath(remote_root.strip())
        if not _SAFE_REMOTE_ROOT_RE.fullmatch(norm_root) or ".." in norm_root.split("/"):
            raise ValueError(
                f"`remote_root` must be a safe subdirectory under `/data/local/tmp/`, got `{remote_root}`"
            )
        if default_timeout <= 0 or cleanup_timeout <= 0:
            raise ValueError("`default_timeout` and `cleanup_timeout` must be positive")
        self.adb_executable = adb_executable
        self.serial = serial.strip() if (serial and serial.strip()) else None
        self.remote_root = norm_root
        self.default_timeout = float(default_timeout)
        self.cleanup_timeout = float(cleanup_timeout)
        self._server_primed = False

    def _prime_adb_server(self) -> None:
        """Start adb server with DEVNULL streams on Windows so it never inherits capture_output pipes and hangs."""
        if self._server_primed or sys.platform != "win32":
            return
        self._server_primed = True
        try:
            subprocess.run(
                [self.adb_executable, "start-server"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
                creationflags=_LOW_PRIO_FLAGS,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def _adb_cmd(self, *args: str) -> list[str]:
        cmd = [self.adb_executable]
        if self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(args)
        return cmd

    def _run_adb(self, args: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self._adb_cmd(*args),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_LOW_PRIO_FLAGS,
        )

    @staticmethod
    def _parse_json_stdout(stdout_text: str) -> tuple[dict[str, Any] | None, str]:
        stripped = stdout_text.strip()
        if not stripped:
            return None, "Empty stdout (expected JSON object)"
        # Prefer explicit `__IVALDI_RESULT__={...}` marker lines (immune to debug stdout noise)
        for line in reversed(stripped.splitlines()):
            cand = line.strip()
            if cand.startswith(_RESULT_PREFIX):
                raw_obj = cand[len(_RESULT_PREFIX) :].strip()
                try:
                    obj = json.loads(raw_obj)
                    if isinstance(obj, dict):
                        return obj, ""
                    return None, f"Expected JSON object after `{_RESULT_PREFIX}`, got {type(obj).__name__}"
                except json.JSONDecodeError as exc:
                    return None, f"Malformed JSON after `{_RESULT_PREFIX}`: {exc}"
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj, ""
            return None, f"Expected JSON object on stdout, got {type(obj).__name__}"
        except json.JSONDecodeError:
            pass

        # Fallback: scan lines from bottom for a single-line JSON object payload
        for line in reversed(stripped.splitlines()):
            cand = line.strip()
            if cand.startswith("{") and cand.endswith("}"):
                try:
                    obj = json.loads(cand)
                    if isinstance(obj, dict):
                        return obj, ""
                except json.JSONDecodeError:
                    continue
        return None, f"Failed to parse structured JSON object from stdout: {stripped[:300]!r}"

    def _cleanup_remote_dir(self, remote_dir: str) -> None:
        # Belt-and-suspenders guard before invoking `rm -rf` on device (symlink-safe)
        norm = posixpath.normpath(remote_dir)
        parts = [p for p in norm.split("/") if p]
        if not norm.startswith("/data/local/tmp/") or len(parts) < 4 or ".." in parts:
            return
        q_root = _posix_quote(self.remote_root)
        q_dir = _posix_quote(norm)
        try:
            self._run_adb(
                ["shell", f"[ -d {q_dir} ] && [ ! -L {q_dir} ] && [ ! -L {q_root} ] && rm -rf -- {q_dir}"],
                timeout=self.cleanup_timeout,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def _kill_remote_pid(self, remote_pidfile: str) -> None:
        q_pf = _posix_quote(remote_pidfile)
        try:
            self._run_adb(
                ["shell", f"if [ -f {q_pf} ]; then kill -9 \"$(cat {q_pf})\" 2>/dev/null || true; fi"],
                timeout=min(self.cleanup_timeout, 10.0),
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def run_executable(
        self,
        local_elf: Path | str,
        *,
        args: list[str] | None = None,
        extra_files: list[Path | str] | None = None,
        timeout: float | None = None,
        run_id: str | None = None,
        env: dict[str, str] | None = None,
    ) -> AdbEvalResult:
        """Push `local_elf` to `/data/local/tmp/ivaldi_eval/<run_id>/`, run it, parse JSON stdout, and always clean up."""
        elf_path = Path(local_elf)
        if not elf_path.is_file():
            raise FileNotFoundError(f"Android ELF executable not found: {elf_path}")

        rid = run_id.strip() if run_id is not None else f"run_{uuid.uuid4().hex[:12]}"
        if not _SAFE_RUN_ID_RE.fullmatch(rid) or rid in (".", ".."):
            raise ValueError(f"Invalid `run_id` `{rid}` (must match {_SAFE_RUN_ID_RE.pattern})")

        bin_name = elf_path.name
        if not _SAFE_RUN_ID_RE.fullmatch(bin_name):
            bin_name = "ivaldi_eval_bin"

        staged_extras: list[tuple[Path, str]] = []
        seen_names = {bin_name}
        for raw_f in extra_files or ():
            fp = Path(raw_f)
            if not fp.is_file():
                raise FileNotFoundError(f"Extra file not found for ADB push: {fp}")
            if not _SAFE_RUN_ID_RE.fullmatch(fp.name):
                raise ValueError(f"Unsafe extra filename for Android device push: `{fp.name}`")
            if fp.name in seen_names:
                raise ValueError(f"Duplicate remote filename `{fp.name}` in ADB staging")
            seen_names.add(fp.name)
            staged_extras.append((fp, fp.name))

        env_assignments: list[str] = []
        for k, v in (env or {}).items():
            if not _SAFE_ENV_KEY_RE.fullmatch(k):
                raise ValueError(f"Invalid environment variable name `{k}`")
            env_assignments.append(f"{k}={_posix_quote(str(v))}")

        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        if eff_timeout <= 0:
            raise ValueError("`timeout` must be positive")

        remote_dir = f"{self.remote_root}/{rid}"
        remote_bin = f"{remote_dir}/{bin_name}"
        remote_pidfile = f"{remote_dir}/.ivaldi.pid"
        created_remote = False
        self._prime_adb_server()

        def _timeout_res(stage: str, exc: subprocess.TimeoutExpired, lim: float) -> AdbEvalResult:
            out_s = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
            err_s = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
            return AdbEvalResult(
                ok=False,
                exit_code=-1,
                run_id=rid,
                remote_dir=remote_dir,
                stdout=out_s,
                stderr=err_s,
                timed_out=True,
                error=f"adb {stage} timed out after {lim:.1f}s",
            )

        try:
            # 1. Atomically create isolated remote temp subdir (fails on colliding run_id)
            mk_lim = min(eff_timeout, 15.0)
            try:
                mk = self._run_adb(
                    ["shell", f"mkdir -p {_posix_quote(self.remote_root)} && mkdir {_posix_quote(remote_dir)}"],
                    timeout=mk_lim,
                )
            except subprocess.TimeoutExpired as exc:
                created_remote = True
                return _timeout_res("mkdir", exc, mk_lim)
            if mk.returncode != 0:
                detail = ((mk.stderr or "") + "\n" + (mk.stdout or "")).strip()[:500]
                return AdbEvalResult(
                    ok=False,
                    exit_code=mk.returncode,
                    run_id=rid,
                    remote_dir=remote_dir,
                    stdout=mk.stdout or "",
                    stderr=mk.stderr or "",
                    error=f"adb mkdir failed (exit {mk.returncode}): {detail}",
                )
            created_remote = True

            # 2. Push executable (+ optional data files)
            push_lim = max(eff_timeout, 30.0)
            for local_p, rem_name in [(elf_path, bin_name), *staged_extras]:
                rem_target = f"{remote_dir}/{rem_name}"
                try:
                    ps = self._run_adb(["push", str(local_p), rem_target], timeout=push_lim)
                except subprocess.TimeoutExpired as exc:
                    return _timeout_res(f"push `{local_p.name}`", exc, push_lim)
                if ps.returncode != 0:
                    detail = ((ps.stderr or "") + "\n" + (ps.stdout or "")).strip()[:500]
                    return AdbEvalResult(
                        ok=False,
                        exit_code=ps.returncode,
                        run_id=rid,
                        remote_dir=remote_dir,
                        stdout=ps.stdout or "",
                        stderr=ps.stderr or "",
                        error=f"adb push `{local_p.name}` failed (exit {ps.returncode}): {detail}",
                    )

            # 3. Mark executable
            ch_lim = min(eff_timeout, 15.0)
            try:
                ch = self._run_adb(["shell", f"chmod 755 {_posix_quote(remote_bin)}"], timeout=ch_lim)
            except subprocess.TimeoutExpired as exc:
                return _timeout_res("chmod", exc, ch_lim)
            if ch.returncode != 0:
                detail = ((ch.stderr or "") + "\n" + (ch.stdout or "")).strip()[:500]
                return AdbEvalResult(
                    ok=False,
                    exit_code=ch.returncode,
                    run_id=rid,
                    remote_dir=remote_dir,
                    stdout=ch.stdout or "",
                    stderr=ch.stderr or "",
                    error=f"adb chmod failed (exit {ch.returncode}): {detail}",
                )

            # 4. Run executable with POSIX quoting, remote PID tracking, and explicit remote exit-code sentinel
            run_tokens = [*env_assignments, _posix_quote(f"./{bin_name}")]
            for a in args or ():
                run_tokens.append(_posix_quote(str(a)))
            exec_cmd = (
                f"cd {_posix_quote(remote_dir)} && "
                f"(echo $$ > {_posix_quote(remote_pidfile)}; exec {' '.join(run_tokens)}); "
                f"rc=$?; rm -f {_posix_quote(remote_pidfile)}; "
                f"printf '\\n{_EXIT_SENTINEL}%d\\n' \"$rc\"; exit \"$rc\""
            )
            try:
                ex = self._run_adb(["shell", exec_cmd], timeout=eff_timeout)
            except subprocess.TimeoutExpired as exc:
                self._kill_remote_pid(remote_pidfile)
                return _timeout_res("execution", exc, eff_timeout)

            raw_stdout = ex.stdout or ""
            raw_stderr = ex.stderr or ""
            m_rc = _EXIT_SENTINEL_RE.search(raw_stdout)
            if not m_rc:
                # Fail closed when sentinel is missing (old adbd / OOM-kill / truncated output)
                return AdbEvalResult(
                    ok=False,
                    exit_code=ex.returncode if ex.returncode != 0 else -1,
                    run_id=rid,
                    remote_dir=remote_dir,
                    payload={},
                    stdout=raw_stdout,
                    stderr=raw_stderr,
                    error="Missing remote exit-code sentinel (remote process killed or output truncated)",
                )

            remote_rc = int(m_rc.group(1))
            clean_stdout = raw_stdout[: m_rc.start()]
            exit_code = remote_rc if remote_rc != 0 else ex.returncode

            payload, parse_err = self._parse_json_stdout(clean_stdout)
            if exit_code != 0:
                return AdbEvalResult(
                    ok=False,
                    exit_code=exit_code,
                    run_id=rid,
                    remote_dir=remote_dir,
                    payload=payload or {},
                    stdout=clean_stdout,
                    stderr=raw_stderr,
                    error=f"Remote Android binary exited with code {exit_code}"
                    + (f": {raw_stderr.strip()[:400]}" if raw_stderr.strip() else ""),
                )

            if payload is None:
                return AdbEvalResult(
                    ok=False,
                    exit_code=exit_code,
                    run_id=rid,
                    remote_dir=remote_dir,
                    payload={},
                    stdout=clean_stdout,
                    stderr=raw_stderr,
                    error=parse_err,
                )

            payload_ok = payload.get("ok") is True
            return AdbEvalResult(
                ok=payload_ok,
                exit_code=0,
                run_id=rid,
                remote_dir=remote_dir,
                payload=payload,
                stdout=clean_stdout,
                stderr=raw_stderr,
                error="" if payload_ok else str(payload.get("error", "Harness payload missing `ok: true`")),
            )
        finally:
            if created_remote:
                self._cleanup_remote_dir(remote_dir)
