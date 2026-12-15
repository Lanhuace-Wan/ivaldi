"""Melos Python (`NumPy / SciPy`) Multi-Compilation Benchmark Tier Worker.

Executed under `C:\\Project\\hifi\\.venv\\Scripts\\python.exe` on identical binary payloads
generated from Ivaldi's `bench_payloads.json`.
"""

from __future__ import annotations

import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.interpolate import Akima1DInterpolator
from scipy.signal import resample_poly, sosfilt

HIFI_ROOT = Path(r"C:\Project\hifi")
sys.path.insert(0, str(HIFI_ROOT))


class BinReader:
    def __init__(self, raw: bytes):
        self.raw = raw
        self.pos = 0

    def read_i32(self) -> int:
        val = struct.unpack_from("<i", self.raw, self.pos)[0]
        self.pos += 4
        return int(val)

    def read_u32(self) -> int:
        val = struct.unpack_from("<I", self.raw, self.pos)[0]
        self.pos += 4
        return int(val)

    def read_f32(self) -> float:
        val = struct.unpack_from("<f", self.raw, self.pos)[0]
        self.pos += 4
        return float(val)

    def read_f64(self) -> float:
        val = struct.unpack_from("<d", self.raw, self.pos)[0]
        self.pos += 8
        return float(val)

    def read_arr(self, dtype: np.dtype) -> np.ndarray:
        n = self.read_u32()
        nbytes = n * dtype.itemsize
        arr = np.frombuffer(self.raw, dtype=dtype, count=n, offset=self.pos).copy()
        self.pos += nbytes
        return arr


def parity_metrics(exp: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    e64 = np.asarray(exp, dtype=np.float64).reshape(-1)
    g64 = np.asarray(got, dtype=np.float64).reshape(-1)
    if not bool(np.all(np.isfinite(g64))):
        return {"all_finite": False, "max_abs_err": float("inf"), "rmse": float("inf"), "pearson_corr": 0.0}
    if e64.size == 0:
        return {"all_finite": True, "max_abs_err": 0.0, "rmse": 0.0, "pearson_corr": 1.0}
    diff = np.abs(e64 - g64)
    max_err = float(np.max(diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    if e64.size >= 4 and float(np.var(e64)) > 1e-18 and float(np.var(g64)) > 1e-18:
        corr = float(np.corrcoef(e64, g64)[0, 1])
    else:
        corr = 1.0
    return {"all_finite": True, "max_abs_err": max_err, "rmse": rmse, "pearson_corr": corr}


def measure_py_fn(fn: Callable[[], Any], parity: dict[str, Any]) -> dict[str, Any]:
    for _ in range(3):
        fn()
    t0 = time.perf_counter_ns()
    fn()
    single_ns = max(1, time.perf_counter_ns() - t0)
    reps = max(1, min(200, int(8_000_000 // single_ns)))

    samples_ms: list[float] = []
    for _ in range(11):
        s0 = time.perf_counter_ns()
        for _ in range(reps):
            fn()
        elapsed_ns = time.perf_counter_ns() - s0
        samples_ms.append((elapsed_ns / reps) / 1e6)

    samples_ms.sort()
    med = statistics.median(samples_ms)
    q1 = samples_ms[len(samples_ms) // 4]
    q3 = samples_ms[(3 * len(samples_ms)) // 4]
    return {
        "median_ms": med,
        "iqr_ms": q3 - q1,
        "reps": reps,
        **parity,
    }


def scipy_lufs(audio: np.ndarray, sos_2x6: np.ndarray, block_samples: int, hop_samples: int) -> tuple[float, int]:
    y = sosfilt(sos_2x6, np.where(np.isfinite(audio), audio, 0.0).astype(np.float64))
    sq = y * y
    n = sq.shape[0]
    if n < block_samples:
        msq = float(np.mean(sq))
        return (-120.0, 0) if msq < 1e-20 else (-0.691 + 10.0 * math.log10(msq), 1)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(sq, out=cs[1:])
    starts = np.arange(0, n - block_samples + 1, hop_samples)
    powers = (cs[starts + block_samples] - cs[starts]) / float(block_samples)
    abs_gate = 10.0 ** ((-70.0 + 0.691) / 10.0)
    m_abs = powers >= abs_gate
    if not np.any(m_abs):
        return (-120.0, 0)
    rel_gate = float(np.mean(powers[m_abs])) * 0.1
    m_rel = m_abs & (powers > rel_gate)
    cnt = int(np.count_nonzero(m_rel))
    if cnt == 0:
        return (-120.0, 0)
    mean_rel = float(np.mean(powers[m_rel]))
    return (-120.0, 0) if mean_rel < 1e-20 else (-0.691 + 10.0 * math.log10(mean_rel), cnt)


def scipy_polyphase(x: np.ndarray, h_unit: np.ndarray, up: int, down: int, n_out: int) -> np.ndarray:
    # Exact SciPy `resample_poly(..., window=h_unit, padtype='line')` with precomputed Kaiser FIR window
    y = resample_poly(x, up, down, window=h_unit, padtype="line")
    return np.asarray(y[:n_out], dtype=np.float32)


def numpy_mel_drc(
    spec_re: np.ndarray,
    spec_im: np.ndarray,
    mel_dense: np.ndarray,
    mag_scale: float,
    clip_val: float,
    drc_c: float,
) -> np.ndarray:
    # Exact `util/onnx_dsp.py`: hypot + dense BLAS SGEMM `mel_basis @ mag.T` + log DRC
    mag = np.sqrt(spec_re * spec_re + spec_im * spec_im)
    if mag_scale != 1.0:
        mag *= np.float32(mag_scale)
    mel = mel_dense @ mag.T  # [n_mels, n_frames] via OpenBLAS SGEMM!
    np.maximum(mel, np.float32(clip_val), out=mel)
    if drc_c != 1.0:
        mel *= np.float32(drc_c)
    np.log(mel, out=mel)
    return mel


def scipy_akima_f0(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    interp = Akima1DInterpolator(x, y)
    tc = np.clip(xq, x[0], x[-1])
    midi = interp(tc)
    f0 = (440.0 * np.exp2((midi - 69.0) / 12.0)).astype(np.float32)
    return midi, f0


def scipy_growl_precomp(
    audio: np.ndarray,
    sr: int,
    freq: float,
    strength: float,
    hp4_2x6: np.ndarray,
    hp2_1x6: np.ndarray,
) -> np.ndarray:
    # Exact `util/growl.py` with precomputed SOS arrays (no `butter()` overhead)
    n_samples = len(audio)
    if n_samples == 0 or strength == 0.0:
        return audio.copy()
    band = np.asarray(sosfilt(hp4_2x6, audio), dtype=np.float32)
    complement = audio - band

    lfo = np.arange(n_samples, dtype=np.float32)
    lfo *= np.float32(2.0 * freq / sr)
    half_cycles = lfo.astype(np.int32)
    half_cycles &= 1
    lfo[:] = half_cycles
    lfo *= np.float32(-2.0)
    lfo += np.float32(1.0)

    exp_arg = float(strength * 100.0 / 1200.0)
    half_diff = 0.5 * ((2.0 ** exp_arg) - (2.0 ** (-exp_arg)))
    drift = np.cumsum(lfo, dtype=np.float64)
    drift -= float(lfo[0])
    mean_lfo = float(np.mean(lfo, dtype=np.float64))
    idx = np.arange(n_samples, dtype=np.float64)
    if mean_lfo != 0.0:
        drift -= idx * mean_lfo
    drift *= half_diff
    if n_samples > 100:
        drift = sosfilt(hp2_1x6, drift)

    idx += drift
    np.clip(idx, 0.0, float(n_samples - 1), out=idx)
    i0 = idx.astype(np.intp)
    idx -= i0
    frac = idx.astype(np.float32, copy=False)
    i1 = np.minimum(i0 + 1, n_samples - 1)
    b0 = band[i0]
    modulated = band[i1]
    modulated -= b0
    modulated *= frac
    modulated += b0

    b64 = band.astype(np.float64)
    m64 = modulated.astype(np.float64)
    rms_orig = float(np.sqrt(np.dot(b64, b64) / n_samples))
    rms_new = float(np.sqrt(np.dot(m64, m64) / n_samples))
    if rms_new > 1e-10:
        modulated *= np.float32(rms_orig / rms_new)
    complement += modulated
    return complement


def main() -> None:
    pdir = Path(sys.argv[1])
    results: list[dict[str, Any]] = []

    for wl in ("primary", "scale"):
        # 1. LUFS
        r = BinReader((pdir / f"melos_lufs_kweight_{wl}.bin").read_bytes())
        _n, block_s, hop_s = r.read_i32(), r.read_i32(), r.read_i32()
        audio = r.read_arr(np.dtype("<f4"))
        sos = r.read_arr(np.dtype("<f8")).reshape(2, 6)
        exp_lufs, exp_blocks = r.read_f64(), r.read_i32()
        got_l, got_b = scipy_lufs(audio, sos, block_s, hop_s)
        par = {
            "all_finite": math.isfinite(got_l),
            "max_abs_err": max(abs(got_l - exp_lufs), abs(got_b - exp_blocks)),
            "rmse": abs(got_l - exp_lufs),
            "pearson_corr": 1.0,
        }
        tr = measure_py_fn(lambda a=audio, s=sos, bs=block_s, hs=hop_s: scipy_lufs(a, s, bs, hs), par)
        results.append({"kernel": "melos_lufs_kweight", "workload": wl, "tier": "python_numpy_scipy", **tr})

        # 2. Polyphase Resample
        r = BinReader((pdir / f"melos_polyphase_resample_{wl}.bin").read_bytes())
        _nin, up, down, blen, hlen, nout = (
            r.read_i32(), r.read_i32(), r.read_i32(), r.read_i32(), r.read_i32(), r.read_i32()
        )
        x = r.read_arr(np.dtype("<f4"))
        branches = r.read_arr(np.dtype("<f4")).reshape(up, blen)
        exp_y = r.read_arr(np.dtype("<f4"))
        # Reconstruct full 1D FIR filter `h_full[phase + j*up]` from polyphase branches
        numtaps = 2 * hlen + 1
        h_full = np.zeros(up * blen, dtype=np.float32)
        for ph in range(up):
            h_full[ph::up] = branches[ph]
        h_full = h_full[:numtaps].copy()
        h_unit = (h_full / np.float32(up)).copy()
        got_y = scipy_polyphase(x, h_unit, up, down, nout)
        par = parity_metrics(exp_y, got_y)
        tr = measure_py_fn(
            lambda xv=x, hu=h_unit, u=up, d=down, no=nout: scipy_polyphase(xv, hu, u, d, no),
            par,
        )
        results.append({"kernel": "melos_polyphase_resample", "workload": wl, "tier": "python_numpy_scipy", **tr})

        # 3. Sparse Mel + DRC (NumPy uses OpenBLAS SGEMM `mel_dense @ mag.T`)
        r = BinReader((pdir / f"melos_mel_drc_{wl}.bin").read_bytes())
        n_frames, n_bins, n_mels, _nw = r.read_i32(), r.read_i32(), r.read_i32(), r.read_i32()
        mag_scale, clip_val, drc_c = r.read_f32(), r.read_f32(), r.read_f32()
        spec_re = r.read_arr(np.dtype("<f4")).reshape(n_frames, n_bins)
        spec_im = r.read_arr(np.dtype("<f4")).reshape(n_frames, n_bins)
        row_ks = r.read_arr(np.dtype("<i4"))
        row_off = r.read_arr(np.dtype("<i4"))
        row_len = r.read_arr(np.dtype("<i4"))
        weights = r.read_arr(np.dtype("<f4"))
        exp_mel = r.read_arr(np.dtype("<f4"))
        mel_dense = np.zeros((n_mels, n_bins), dtype=np.float32)
        for m in range(n_mels):
            rl = int(row_len[m])
            if rl > 0:
                ks = int(row_ks[m])
                ro = int(row_off[m])
                mel_dense[m, ks : ks + rl] = weights[ro : ro + rl]
        got_mel = numpy_mel_drc(spec_re, spec_im, mel_dense, mag_scale, clip_val, drc_c).reshape(-1)
        par = parity_metrics(exp_mel, got_mel)
        tr = measure_py_fn(
            lambda sr=spec_re, si=spec_im, md=mel_dense, ms=mag_scale, cv=clip_val, dc=drc_c: numpy_mel_drc(
                sr, si, md, ms, cv, dc
            ),
            par,
        )
        results.append({"kernel": "melos_mel_drc", "workload": wl, "tier": "python_numpy_scipy", **tr})

        # 4. Akima 1D + MIDI->Hz
        r = BinReader((pdir / f"melos_akima_pitch_{wl}.bin").read_bytes())
        _nk, _nq = r.read_i32(), r.read_i32()
        xk = r.read_arr(np.dtype("<f8"))
        yk = r.read_arr(np.dtype("<f8"))
        xq = r.read_arr(np.dtype("<f8"))
        exp_midi = r.read_arr(np.dtype("<f8"))
        exp_f0 = r.read_arr(np.dtype("<f4"))
        got_m, got_f = scipy_akima_f0(xk, yk, xq)
        pm = parity_metrics(exp_midi, got_m)
        pf = parity_metrics(exp_f0, got_f)
        par = {
            "all_finite": pm["all_finite"] and pf["all_finite"],
            "max_abs_err": max(pm["max_abs_err"], pf["max_abs_err"]),
            "rmse": max(pm["rmse"], pf["rmse"]),
            "pearson_corr": min(pm["pearson_corr"], pf["pearson_corr"]),
        }
        tr = measure_py_fn(lambda xv=xk, yv=yk, qv=xq: scipy_akima_f0(xv, yv, qv), par)
        results.append({"kernel": "melos_akima_pitch", "workload": wl, "tier": "python_numpy_scipy", **tr})

        # 5. Growl Effect
        r = BinReader((pdir / f"melos_growl_wave_mod_{wl}.bin").read_bytes())
        _ng, sr = r.read_i32(), r.read_i32()
        lfo_f, strength = r.read_f64(), r.read_f64()
        gaudio = r.read_arr(np.dtype("<f4"))
        hp4 = r.read_arr(np.dtype("<f8")).reshape(2, 6)
        hp2 = r.read_arr(np.dtype("<f8")).reshape(1, 6)
        exp_g = r.read_arr(np.dtype("<f4"))
        got_g = scipy_growl_precomp(gaudio, sr, lfo_f, strength, hp4, hp2)
        par = parity_metrics(exp_g, got_g)
        tr = measure_py_fn(
            lambda a=gaudio, s=sr, lf=lfo_f, st=strength, h4=hp4, h2=hp2: scipy_growl_precomp(a, s, lf, st, h4, h2),
            par,
        )
        results.append({"kernel": "melos_growl_wave_mod", "workload": wl, "tier": "python_numpy_scipy", **tr})

    print(json.dumps(results))


if __name__ == "__main__":
    main()
