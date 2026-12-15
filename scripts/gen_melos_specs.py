"""Generate declarative JSON kernel specs for 5 authentic Melos DSP operators
and cross-verify `specs/melos_oracles.py` against Melos's NumPy/SciPy reference stack.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import Akima1DInterpolator as ScipyAkima
from scipy.signal import butter, firwin, resample_poly, sosfilt

LLVM_ROOT = Path(r"C:\Project\llvm")
HIFI_ROOT = Path(r"C:\Project\hifi")
sys.path.insert(0, str(LLVM_ROOT / "specs"))
sys.path.insert(0, str(HIFI_ROOT))

from melos_oracles import (  # noqa: E402
    melos_akima_pitch_oracle,
    melos_growl_wave_mod_oracle,
    melos_lufs_kweight_oracle,
    melos_mel_drc_oracle,
    melos_polyphase_fir_oracle,
)
from util.growl import growl as py_growl  # noqa: E402
from util.lufs import _K_WEIGHT_SOS_44100 as K_WEIGHT_SOS_44100, measure_lufs as py_measure_lufs  # noqa: E402
from util.utils import slaney_mel_filterbank as py_slaney_mel  # noqa: E402


def build_specs() -> None:
    specs_dir = LLVM_ROOT / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. melos_lufs_kweight.json
    # ------------------------------------------------------------------
    k_sos_flat = [float(v) for v in np.asarray(K_WEIGHT_SOS_44100, dtype=np.float64).reshape(-1).tolist()]
    rng = np.random.default_rng(42)
    t = np.arange(44100, dtype=np.float64) / 44100.0
    test_wav = (
        0.45 * np.sin(2 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2 * np.pi * 440.0 * t + 0.4)
        + 0.05 * rng.uniform(-1.0, 1.0, size=44100)
    ).astype(np.float32)
    py_lufs = float(py_measure_lufs(test_wav, 44100))
    ora_lufs = melos_lufs_kweight_oracle(test_wav.tolist(), 44100, k_sos_flat, 17640, 4410)
    assert ora_lufs is not None
    lufs_diff = abs(py_lufs - float(ora_lufs["out_lufs"]))
    print(f"[Parity Check 1] LUFS: util.lufs={py_lufs:.8f} vs oracle={ora_lufs['out_lufs']:.8f} (diff={lufs_diff:.3e})")
    assert lufs_diff < 1e-6, f"LUFS parity failed: {lufs_diff}"

    spec1 = {
        "id": "melos_lufs_kweight",
        "title": "Melos ITU-R BS.1770-4 K-Weighting Cascaded Biquad + 400ms Dual-Gated LUFS",
        "symbol_name": "melos_lufs_kweight_kernel",
        "quadrant": "MELOS_IIR_RECURRENCE",
        "domain_tags": ["dsp", "audio", "iir", "filter", "lufs", "float64"],
        "oracle_file": "melos_oracles.py",
        "oracle_func": "melos_lufs_kweight_oracle",
        "semantics_doc": (
            "Compute ITU-R BS.1770-4 integrated gated loudness for mono `audio[0..n-1]` (`float`) using "
            "2 cascaded Direct Form II Transposed biquad sections `sos[0..11]` (`[b0_0,b1_0,b2_0,a0_0,a1_0,a2_0, "
            "b0_1,b1_1,b2_1,a0_1,a1_1,a2_1]` in `double` precision, zero initial state). "
            "First validate all 12 `sos` values are `isfinite` and `sos[3] != 0.0 && sos[9] != 0.0` (else return `-1` DEOPT). "
            "If `n == 0`, set `*out_lufs = -120.0`, `*out_gated_blocks = 0`, return `0`. "
            "Non-finite samples in `audio[i]` are replaced with `0.0` (`double x0 = isfinite(audio[i]) ? (double)audio[i] : 0.0`). "
            "Normalize each section by `inv = (a0 == 1.0) ? 1.0 : (1.0 / a0)`. "
            "For each sample, filter `x0 -> y0 -> y1` and compute instantaneous squared power `sq[i] = y1 * y1`. "
            "If `n < block_samples`: `mean_sq = sum(sq) / (double)n`; if `mean_sq < 1e-20`, output `-120.0` and `0`; "
            "else output `-0.691 + 10.0 * log10(mean_sq)` and `1`. "
            "If `n >= block_samples`: slide a window of width `block_samples` with step `hop_samples` (`start = 0, hop_samples, ...` "
            "while `start + block_samples <= n`), computing block mean power `p = mean(sq[start .. start + block_samples - 1])`. "
            "Absolute gate `abs_gate = pow(10.0, (-70.0 + 0.691) / 10.0)`; average all blocks with `p >= abs_gate` to get `mean_abs` "
            "(if zero blocks pass, output `-120.0` and `0`). Relative gate `rel_gate = 0.1 * mean_abs`; average all blocks with "
            "`p >= abs_gate && p > rel_gate` to get `mean_rel` and count `rel_count` (if `rel_count == 0` or `mean_rel < 1e-20`, "
            "output `-120.0` and `0`, else `*out_lufs = -0.691 + 10.0 * log10(mean_rel)` and `*out_gated_blocks = rel_count`).\n"
            "OPTIMIZATION HINT: The 2-stage IIR recurrence `S_{t+1} = A S_t + B x_t` has a 4x4 linear state transition matrix! "
            "Unrolling/lifting `B` steps ahead (`S_{t+4} = A^4 S_t + ...` or `A^8`) breaks the 1-sample serial dependency chain "
            "into parallel AVX2/AVX-512 `double` FMA dot products, and block energies over `hop_samples` chunks eliminate the "
            "`O(n)` `sq_weighted` + `cs` heap allocations completely!"
        ),
        "params": [
            {"name": "audio", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n", "role": "audio", "elem_min": -10.0, "elem_max": 10.0, "domain_check": "precondition"},
            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 4000000, "role": "length"},
            {"name": "sos", "kind": "buffer", "dtype": "f64", "direction": "in", "len_expr": "12", "role": "coeff", "elem_min": -16.0, "elem_max": 16.0, "domain_check": "precondition"},
            {"name": "block_samples", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 4, "max_val": 200000, "role": "dim"},
            {"name": "hop_samples", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 200000, "role": "dim"},
            {"name": "out_lufs", "kind": "scalar", "dtype": "f64", "direction": "out"},
            {"name": "out_gated_blocks", "kind": "scalar", "dtype": "i32", "direction": "out"},
        ],
        "primary_workload": {
            "n": 44100,
            "sos": k_sos_flat,
            "block_samples": 17640,
            "hop_samples": 4410,
            "_patterns": {"audio": "harmonic"},
        },
        "scale_workload": {
            "n": 264600,
            "sos": k_sos_flat,
            "block_samples": 17640,
            "hop_samples": 4410,
            "_patterns": {"audio": "harmonic"},
        },
        "seed_cases": [
            {"id": "short_block_exact", "description": "n equals block_samples (1 block)", "n": 64, "block_samples": 64, "hop_samples": 16},
            {"id": "multi_block_small", "description": "Multi-block dual gating on small window", "n": 250, "block_samples": 40, "hop_samples": 10},
            {"id": "near_gate_quiet", "description": "Very quiet signal near -70 LUFS absolute gate", "n": 200, "block_samples": 40, "hop_samples": 10, "audio": [1e-4 * math.sin(0.2 * i) for i in range(200)]},
            {"id": "loud_burst_then_quiet", "description": "Loud burst followed by -20 dB tail gated out by -10 LU relative gate", "n": 240, "block_samples": 40, "hop_samples": 10, "audio": [0.5 * math.sin(0.3 * i) if i < 80 else 0.02 * math.sin(0.3 * i) for i in range(240)]},
            {"id": "zero_a0_deopt", "description": "Zero a0 denominator must return -1 DEOPT", "n": 16, "block_samples": 8, "hop_samples": 2, "sos": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]},
        ],
        "primary_label": "44,100 samples (1.0s @ 44.1kHz), 400ms/100ms BS.1770-4",
        "scale_label": "264,600 samples (6.0s vocal @ 44.1kHz), 400ms/100ms BS.1770-4",
        "scale_ratio_name": "6xLen/1xLen",
        "throughput_unit": "MSamp/s",
        "throughput_work_expr": "n / 1e6",
        "verification": {
            "mode": "float_tol",
            "all_finite": True,
            "max_abs_err": 1e-5,
            "max_rel_err": 0.0,
            "max_rmse": 1e-5,
            "min_pearson_corr": 0.999999,
        },
        "compile_profile": {
            "math_mode": "fma_fast",
            "extra_flags": [],
        },
    }
    (specs_dir / "melos_lufs_kweight.json").write_text(json.dumps(spec1, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. melos_polyphase_resample.json (up=7, down=8, half_len=80, branch_len=23)
    # ------------------------------------------------------------------
    up, down = 7, 8
    max_rate = max(up, down)
    half_len = 10 * max_rate  # 80
    numtaps = 2 * half_len + 1  # 161 == 7 * 23 exact!
    branch_len = (numtaps + up - 1) // up  # 23
    h_full = (firwin(numtaps, 1.0 / max_rate, window=("kaiser", 5.0)).astype(np.float32) * np.float32(up))
    branches_mat = np.zeros((up, branch_len), dtype=np.float32)
    for ph in range(up):
        vals = h_full[ph::up]
        branches_mat[ph, : len(vals)] = vals
    branches_flat = [float(v) for v in branches_mat.reshape(-1).tolist()]

    x_rs = test_wav[:24000]
    n_out_rs = 21000
    scipy_rs = resample_poly(x_rs, up, down, padtype="line").astype(np.float32)[:n_out_rs]
    ora_rs = melos_polyphase_fir_oracle(x_rs.tolist(), 24000, branches_flat, up, down, branch_len, half_len, n_out_rs)
    assert ora_rs is not None
    rs_max_err = float(np.max(np.abs(scipy_rs - np.asarray(ora_rs["y"], dtype=np.float32))))
    print(f"[Parity Check 2] Polyphase Resample (7/8): scipy.resample_poly vs oracle max_abs_err={rs_max_err:.3e}")
    assert rs_max_err < 5e-6, f"Polyphase parity failed: {rs_max_err}"

    spec2 = {
        "id": "melos_polyphase_resample",
        "title": "Melos Rational Polyphase FIR Resampler (Kaiser beta=5, padtype='line', f64 Accum)",
        "symbol_name": "melos_polyphase_fir_kernel",
        "quadrant": "MELOS_POLYPHASE_FIR",
        "domain_tags": ["dsp", "audio", "fir", "filter", "simd", "float32"],
        "oracle_file": "melos_oracles.py",
        "oracle_func": "melos_polyphase_fir_oracle",
        "semantics_doc": (
            "Given mono input `x[0..n_in-1]` (`float`, `n_in >= 1`) and polyphase FIR table `branches[0..up*branch_len-1]` "
            "(row-major `[up, branch_len]` `float`), first check that all elements of `x` and `branches` are `isfinite` "
            "(return `-1` DEOPT if any NaN/Inf). If `n_out == 0`, return `0`. "
            "Define linear boundary extrapolation `slope = (n_in > 1) ? ((double)x[n_in - 1] - (double)x[0]) / (double)(n_in - 1) : 0.0`, "
            "`x_first = (double)x[0]`, `x_last = (double)x[n_in - 1]`. "
            "For each output sample `k in 0..n_out-1`: `int64_t t = (int64_t)k * down + half_len; int32_t phase = (int32_t)(t % up); "
            "int64_t p_start = (t - phase) / up;` and compute `double acc = sum_{j=0..branch_len-1} (double)branches[phase * branch_len + j] * x_ext[p_start - j]`, "
            "where `x_ext[p] = (p < 0) ? (x_first + (double)p * slope) : (p >= n_in) ? (x_last + (double)(p - (n_in - 1)) * slope) : (double)x[p]`. "
            "Store `y[k] = (float)acc`.\n"
            "OPTIMIZATION HINT: Reversing each phase row `rev_branch[phase][j] = (double)branches[phase * branch_len + (branch_len - 1 - j)]` "
            "once into a small stack/L1 buffer transforms the backward dot product `x[p_start - j]` into a forward contiguous dot product "
            "`sum_{j=0..branch_len-1} rev_branch[phase][j] * (double)x[p_end + j]` (`p_end = p_start - branch_len + 1`), enabling "
            "branch-free interior AVX-512F `vcvtps2pd` + `vfmadd231pd` vectorization and multi-output phase blocking!"
        ),
        "params": [
            {"name": "x", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n_in", "role": "audio", "elem_min": -10.0, "elem_max": 10.0, "domain_check": "precondition"},
            {"name": "n_in", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 2000000, "role": "length"},
            {"name": "branches", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "up * branch_len", "role": "coeff", "elem_min": -8.0, "elem_max": 8.0, "domain_check": "precondition"},
            {"name": "up", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 256, "role": "dim"},
            {"name": "down", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 256, "role": "dim"},
            {"name": "branch_len", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 512, "role": "dim"},
            {"name": "half_len", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 65536, "role": "dim"},
            {"name": "n_out", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 2000000, "role": "length"},
            {"name": "y", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n_out", "role": "audio"},
        ],
        "primary_workload": {
            "n_in": 24000,
            "branches": branches_flat,
            "up": up,
            "down": down,
            "branch_len": branch_len,
            "half_len": half_len,
            "n_out": 21000,
            "_patterns": {"x": "harmonic"},
        },
        "scale_workload": {
            "n_in": 96000,
            "branches": branches_flat,
            "up": up,
            "down": down,
            "branch_len": branch_len,
            "half_len": half_len,
            "n_out": 84000,
            "_patterns": {"x": "harmonic"},
        },
        "seed_cases": [
            {"id": "out_zero", "description": "Zero output samples requested", "n_in": 32, "n_out": 0},
            {"id": "out_tail_17", "description": "Non-SIMD output length n_out=17", "n_in": 64, "n_out": 17},
            {"id": "out_tail_65", "description": "Interior + suffix extrapolation n_in=40, n_out=65", "n_in": 40, "n_out": 65},
            {"id": "single_input_sample", "description": "n_in=1 constant extrapolation", "n_in": 1, "n_out": 19},
        ],
        "primary_label": "24,000 -> 21,000 samples (up=7, down=8, 23 taps/phase)",
        "scale_label": "96,000 -> 84,000 samples (up=7, down=8, 23 taps/phase)",
        "scale_ratio_name": "4xLen/1xLen",
        "throughput_unit": "MOutSamp/s",
        "throughput_work_expr": "n_out / 1e6",
        "verification": {
            "mode": "float_tol",
            "all_finite": True,
            "max_abs_err": 1e-5,
            "max_rel_err": 0.0,
            "max_rmse": 1e-6,
            "min_pearson_corr": 0.9999999,
        },
        "compile_profile": {
            "math_mode": "fma_fast",
            "extra_flags": [],
        },
    }
    (specs_dir / "melos_polyphase_resample.json").write_text(json.dumps(spec2, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. melos_mel_drc.json (128x1025 Slaney Mel CSR + hypot + ln DRC)
    # ------------------------------------------------------------------
    mel_basis = py_slaney_mel(44100, 2048, 128, 40.0, 16000.0).astype(np.float32)  # [128, 1025]
    row_k_start: list[int] = []
    row_offset: list[int] = []
    row_len: list[int] = []
    weights_flat: list[float] = []
    for m in range(128):
        nz = np.nonzero(mel_basis[m])[0]
        if len(nz) > 0:
            k0 = int(nz[0])
            k1 = int(nz[-1])
            seg = mel_basis[m, k0 : k1 + 1]
            row_k_start.append(k0)
            row_offset.append(len(weights_flat))
            row_len.append(int(len(seg)))
            weights_flat.extend(float(v) for v in seg.tolist())
        else:
            row_k_start.append(0)
            row_offset.append(len(weights_flat))
            row_len.append(0)
    n_weights = len(weights_flat)

    t_test = 16
    re_mat = rng.normal(0.0, 0.5, size=(t_test, 1025)).astype(np.float32)
    im_mat = rng.normal(0.0, 0.5, size=(t_test, 1025)).astype(np.float32)
    mag_np = np.sqrt(re_mat * re_mat + im_mat * im_mat) * np.float32(1.0)  # [T, 1025]
    mel_np = np.log(np.maximum(mel_basis @ mag_np.T, np.float32(1e-9)))  # [128, T]
    ora_mel = melos_mel_drc_oracle(
        re_mat.reshape(-1).tolist(),
        im_mat.reshape(-1).tolist(),
        t_test,
        1025,
        row_k_start,
        row_offset,
        row_len,
        128,
        weights_flat,
        n_weights,
        1.0,
        1e-9,
        1.0,
    )
    assert ora_mel is not None
    mel_err = float(np.max(np.abs(mel_np.reshape(-1) - np.asarray(ora_mel["out_mel"], dtype=np.float32))))
    print(f"[Parity Check 3] Sparse Slaney Mel + DRC (n_weights={n_weights}): NumPy vs oracle max_abs_err={mel_err:.3e}")
    assert mel_err < 1e-5, f"Mel DRC parity failed: {mel_err}"

    spec3 = {
        "id": "melos_mel_drc",
        "title": "Melos Fused Complex Hypot + Sparse Slaney Mel Projection + Transpose + Log DRC",
        "symbol_name": "melos_mel_drc_kernel",
        "quadrant": "MELOS_SPARSE_SPECTRAL",
        "domain_tags": ["dsp", "audio", "mel", "stft", "simd", "float32"],
        "oracle_file": "melos_oracles.py",
        "oracle_func": "melos_mel_drc_oracle",
        "semantics_doc": (
            "Given frame-major complex STFT buffers `spec_re[0..n_frames*n_bins-1]` and `spec_im[0..n_frames*n_bins-1]` (`float`), "
            "and sparse Slaney Mel filterbank intervals `(row_k_start[m], row_offset[m], row_len[m])` for `m in 0..n_mels-1` "
            "indexing `weights[0..n_weights-1]` (`float`), validate: "
            "(1) `isfinite(mag_scale) && isfinite(clip_val) && isfinite(drc_c) && clip_val > 0.0f && drc_c > 0.0f`; "
            "(2) for every `m in 0..n_mels-1`, `row_len[m] >= 0`, and whenever `row_len[m] > 0`, "
            "`0 <= row_k_start[m]`, `row_k_start[m] + row_len[m] <= n_bins`, `0 <= row_offset[m]`, `row_offset[m] + row_len[m] <= n_weights`; "
            "(3) all `weights` and all `spec_re`/`spec_im` entries are `isfinite` (return `-1` DEOPT on any violation). "
            "If `n_frames == 0 || n_mels == 0`, return `0`. "
            "For each frame `t in 0..n_frames-1` and bin `k in 0..n_bins-1`, define magnitude "
            "`mag[t, k] = sqrt(re * re + im * im) * mag_scale` (guard against float overflow on huge `re`/`im` if needed, or use `double` hypot). "
            "For each Mel band `m in 0..n_mels-1`, compute `lin = sum_{j=0..row_len[m]-1} weights[row_offset[m] + j] * mag[t, row_k_start[m] + j]`, "
            "and store transposed log-Mel `out_mel[m * n_frames + t] = logf(fmaxf(lin, clip_val) * drc_c)`.\n"
            "OPTIMIZATION HINT: Processing a tile of `T_TILE = 16` (or `8`) frames simultaneously and transposing `mag` into a "
            "cache-resident `[n_bins, T_TILE]` scratch slab turns every sparse Mel weight `w = weights[ro + j]` into a broadcast "
            "16-wide AVX-512 FMA `acc_vec = _mm512_fmadd_ps(_mm512_set1_ps(w), mag_vec, acc_vec)`, writes contiguous 64-byte "
            "cache lines directly into `out_mel[m * n_frames + t .. t + 15]`, and allows vectorized minimax polynomial `logf` "
            "(mantissa/exponent decomposition accurate to `< 1e-6`) in-register!"
        ),
        "params": [
            {"name": "spec_re", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n_frames * n_bins", "role": "audio", "elem_min": -2048.0, "elem_max": 2048.0, "domain_check": "precondition"},
            {"name": "spec_im", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n_frames * n_bins", "role": "audio", "elem_min": -2048.0, "elem_max": 2048.0, "domain_check": "precondition"},
            {"name": "n_frames", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 65536, "role": "length"},
            {"name": "n_bins", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 8192, "role": "dim"},
            {"name": "row_k_start", "kind": "buffer", "dtype": "i32", "direction": "in", "len_expr": "n_mels", "role": "index"},
            {"name": "row_offset", "kind": "buffer", "dtype": "i32", "direction": "in", "len_expr": "n_mels", "role": "index"},
            {"name": "row_len", "kind": "buffer", "dtype": "i32", "direction": "in", "len_expr": "n_mels", "role": "index"},
            {"name": "n_mels", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 1, "max_val": 512, "role": "dim"},
            {"name": "weights", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n_weights", "role": "coeff", "elem_min": 0.0, "elem_max": 8.0, "domain_check": "precondition"},
            {"name": "n_weights", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 262144, "role": "dim"},
            {"name": "mag_scale", "kind": "scalar", "dtype": "f32", "direction": "in", "min_val": 0.0, "max_val": 1000.0},
            {"name": "clip_val", "kind": "scalar", "dtype": "f32", "direction": "in", "min_val": 1e-12, "max_val": 10.0},
            {"name": "drc_c", "kind": "scalar", "dtype": "f32", "direction": "in", "min_val": 1e-6, "max_val": 1000.0},
            {"name": "out_mel", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n_mels * n_frames", "role": "audio"},
        ],
        "primary_workload": {
            "n_frames": 172,
            "n_bins": 1025,
            "row_k_start": row_k_start,
            "row_offset": row_offset,
            "row_len": row_len,
            "n_mels": 128,
            "weights": weights_flat,
            "n_weights": n_weights,
            "mag_scale": 1.0,
            "clip_val": 1e-9,
            "drc_c": 1.0,
            "_patterns": {"spec_re": "harmonic", "spec_im": "harmonic"},
        },
        "scale_workload": {
            "n_frames": 688,
            "n_bins": 1025,
            "row_k_start": row_k_start,
            "row_offset": row_offset,
            "row_len": row_len,
            "n_mels": 128,
            "weights": weights_flat,
            "n_weights": n_weights,
            "mag_scale": 1.0,
            "clip_val": 1e-9,
            "drc_c": 1.0,
            "_patterns": {"spec_re": "harmonic", "spec_im": "harmonic"},
        },
        "seed_cases": [
            {"id": "gender_scaled", "description": "UTAU gender flag non-unit mag_scale=0.84, n_frames=19", "n_frames": 19, "mag_scale": 0.8408964},
            {"id": "bad_csr_oob_deopt", "description": "Out-of-bounds row_k_start + row_len > n_bins must DEOPT (-1)", "n_frames": 2, "n_bins": 8, "n_mels": 2, "n_weights": 4, "row_k_start": [0, 6], "row_offset": [0, 2], "row_len": [2, 3], "weights": [0.5, 0.5, 0.5, 0.5]},
            {"id": "empty_mel_row", "description": "Valid zero-length Mel row outputs log(clip_val * drc_c)", "n_frames": 5, "n_bins": 8, "n_mels": 2, "n_weights": 2, "row_k_start": [0, 0], "row_offset": [0, 2], "row_len": [0, 2], "weights": [0.5, 0.5]},
        ],
        "primary_label": "172 frames x 1025 FFT bins -> 128 Slaney Mels (2,010 sparse weights)",
        "scale_label": "688 frames x 1025 FFT bins -> 128 Slaney Mels (2,010 sparse weights)",
        "scale_ratio_name": "4xFrames/1xFrames",
        "throughput_unit": "MFrames/s",
        "throughput_work_expr": "n_frames / 1e6",
        "verification": {
            "mode": "float_tol",
            "all_finite": True,
            "max_abs_err": 2e-4,
            "max_rel_err": 1e-5,
            "max_rmse": 2e-5,
            "min_pearson_corr": 0.9999999,
        },
        "compile_profile": {
            "math_mode": "fma_fast",
            "extra_flags": [],
        },
    }
    (specs_dir / "melos_mel_drc.json").write_text(json.dumps(spec3, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. melos_akima_pitch.json
    # ------------------------------------------------------------------
    xk = np.cumsum(rng.uniform(0.05, 1.0, size=64))
    yk = 64.0 + 4.0 * np.sin(np.linspace(0, 4 * np.pi, 64))
    xqq = np.linspace(xk[0] - 0.5, xk[-1] + 0.5, 256)
    ak_scipy = ScipyAkima(xk, yk)(np.clip(xqq, xk[0], xk[-1]))
    f0_scipy = (440.0 * (2.0 ** ((ak_scipy - 69.0) / 12.0))).astype(np.float32)
    ora_ak = melos_akima_pitch_oracle(xk.tolist(), yk.tolist(), 64, xqq.tolist(), 256)
    assert ora_ak is not None
    ak_midi_err = float(np.max(np.abs(ak_scipy - np.asarray(ora_ak["out_midi"], dtype=np.float64))))
    ak_f0_err = float(np.max(np.abs(f0_scipy - np.asarray(ora_ak["out_f0_hz"], dtype=np.float32))))
    print(f"[Parity Check 4] Akima 1D + MIDI->Hz: SciPy vs oracle midi_err={ak_midi_err:.3e}, f0_err={ak_f0_err:.3e}")
    assert ak_midi_err < 1e-12 and ak_f0_err < 1e-4

    spec4 = {
        "id": "melos_akima_pitch",
        "title": "Melos Akima 1D Cubic Spline Construction + Clamped Evaluation + MIDI-to-Hz F0",
        "symbol_name": "melos_akima_pitch_kernel",
        "quadrant": "MELOS_SPLINE_F0",
        "domain_tags": ["dsp", "audio", "pitch", "spline", "simd", "float64"],
        "oracle_file": "melos_oracles.py",
        "oracle_func": "melos_akima_pitch_oracle",
        "semantics_doc": (
            "Given knot coordinates `x[0..n_knots-1]` (`double`), knot MIDI pitch values `y[0..n_knots-1]` (`double`), "
            "and query points `xq[0..n_query-1]` (`double`), first validate: all elements of `x`, `y`, and `xq` are `isfinite`, "
            "and `x` is strictly increasing (`x[i] > x[i - 1]` for all `1 <= i < n_knots`); return `-1` DEOPT on any violation! "
            "If `n_query == 0`, return `0`. "
            "Construct Hiroshi Akima's (1970) local-slope cubic Hermite spline matching `scipy.interpolate.Akima1DInterpolator`: "
            "- If `n_knots == 2`: `mk = (y[1] - y[0]) / (x[1] - x[0])`, `t[0] = t[1] = mk`. "
            "- Else (`n_knots >= 3`): compute `m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i])` for `i in 0..n_knots-2`, "
            "extrapolate `m[1] = 2*m[2] - m[3]`, `m[0] = 2*m[1] - m[2]`, `m[n_knots + 1] = 2*m[n_knots] - m[n_knots - 1]`, "
            "`m[n_knots + 2] = 2*m[n_knots + 1] - m[n_knots]`. Initialize default `t[i] = 0.5 * (m[i + 3] + m[i])`, "
            "`dm[j] = fabs(m[j + 1] - m[j])` for `j in 0..n_knots+1`, `f12[i] = dm[i + 2] + dm[i]`, `mmax = max_{i} f12[i]`, "
            "`cutoff = 1e-9 * mmax`. For each `i` where `f12[i] > cutoff`, set `t[i] = m[i + 1] + (dm[i] / f12[i]) * (m[i + 2] - m[i + 1])`. "
            "Build segment cubic coefficients `[c0, c1, c2, c3]` for `i in 0..n_knots-2`: "
            "`dx = x[i + 1] - x[i]; slope = (y[i + 1] - y[i]) / dx; tt = (t[i] + t[i + 1] - 2.0 * slope) / dx; "
            "c0 = tt / dx; c1 = (slope - t[i]) / dx - tt; c2 = t[i]; c3 = y[i];`. "
            "For each query `q in 0..n_query-1`: clamp `tc` to `[x[0], x[n_knots - 1]]`, find segment `seg` such that "
            "`x[seg] <= tc < x[seg + 1]` (with `seg = 0` for `tc <= x[0]` and `seg = n_knots - 2` for `tc >= x[n_knots - 1]`), "
            "evaluate `u = tc - x[seg]`, `midi = ((c0 * u + c1) * u + c2) * u + c3`, store `out_midi[q] = midi` (`double`) "
            "and `out_f0_hz[q] = (float)(440.0 * exp2((midi - 69.0) / 12.0))` (`float`).\n"
            "OPTIMIZATION HINT: Query arrays `xq` in audio time-warping are almost always monotonically non-decreasing, "
            "while arbitrary unsorted queries can ALSO occur! Use an O(1)-amortized monotone hint cursor (check if `tc >= x[seg]` "
            "and advance linearly a few steps before falling back to binary search) PLUS fast AVX-512 vectorized Horner evaluation "
            "and high-accuracy polynomial `exp2` when consecutive queries land in the same or adjacent segments!"
        ),
        "params": [
            {"name": "x", "kind": "buffer", "dtype": "f64", "direction": "in", "len_expr": "n_knots", "role": "grid_inc"},
            {"name": "y", "kind": "buffer", "dtype": "f64", "direction": "in", "len_expr": "n_knots", "role": "audio", "elem_min": -128.0, "elem_max": 256.0, "domain_check": "precondition"},
            {"name": "n_knots", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 2, "max_val": 262144, "role": "dim"},
            {"name": "xq", "kind": "buffer", "dtype": "f64", "direction": "in", "len_expr": "n_query", "role": "grid_inc"},
            {"name": "n_query", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 2000000, "role": "length"},
            {"name": "out_midi", "kind": "buffer", "dtype": "f64", "direction": "out", "len_expr": "n_query", "role": "audio"},
            {"name": "out_f0_hz", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n_query", "role": "audio"},
        ],
        "primary_workload": {
            "n_knots": 512,
            "n_query": 8192,
            "_patterns": {"x": "monotonic_inc", "y": "midi_curve", "xq": "monotonic_inc"},
        },
        "scale_workload": {
            "n_knots": 2048,
            "n_query": 32768,
            "_patterns": {"x": "monotonic_inc", "y": "midi_curve", "xq": "monotonic_inc"},
        },
        "seed_cases": [
            {"id": "two_knots_linear", "description": "n_knots=2 linear fallback + out-of-range clamped queries", "n_knots": 2, "n_query": 9, "x": [1.0, 5.0], "y": [60.0, 72.0], "xq": [-2.0, 1.0, 1.5, 2.0, 3.0, 4.5, 5.0, 8.0, 2.5]},
            {"id": "unsorted_queries", "description": "Arbitrary unsorted/reverse query coordinates", "n_knots": 8, "n_query": 17, "x": [0.0, 1.0, 2.5, 3.0, 5.0, 5.5, 8.0, 10.0], "y": [60.0, 62.0, 62.0, 67.0, 69.0, 65.0, 64.0, 72.0], "xq": [9.5, 0.2, 5.2, -1.0, 12.0, 3.0, 2.5, 0.0, 10.0, 4.1, 1.1, 7.9, 5.0, 2.9, 6.3, 0.01, 9.99]},
            {"id": "flat_plateau_zero_mmax", "description": "Constant y plateau (mmax == 0) must not divide by zero", "n_knots": 6, "n_query": 15, "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y": [69.0, 69.0, 69.0, 69.0, 69.0, 69.0]},
            {"id": "dup_knots_deopt", "description": "Non-increasing x knots must return -1 DEOPT", "n_knots": 4, "n_query": 4, "x": [0.0, 1.0, 1.0, 2.0], "y": [60.0, 61.0, 62.0, 63.0], "xq": [0.5, 1.0, 1.5, 2.0]},
        ],
        "primary_label": "512 knots -> 8,192 clamped Akima + F0 queries",
        "scale_label": "2,048 knots -> 32,768 clamped Akima + F0 queries",
        "scale_ratio_name": "4xQuery/1xQuery",
        "throughput_unit": "MQueries/s",
        "throughput_work_expr": "n_query / 1e6",
        "verification": {
            "mode": "float_tol",
            "all_finite": True,
            "max_abs_err": 1e-4,
            "max_rel_err": 1e-6,
            "max_rmse": 1e-5,
            "min_pearson_corr": 0.99999999,
        },
        "compile_profile": {
            "math_mode": "fma_fast",
            "extra_flags": [],
        },
    }
    (specs_dir / "melos_akima_pitch.json").write_text(json.dumps(spec4, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. melos_growl_wave_mod.json
    # ------------------------------------------------------------------
    nyq = 44100.0 / 2.0
    hp4_norm = round(float(np.clip(400.0 / nyq, 0.01, 0.99)), 6)
    hp2_norm = round(float(np.clip(20.0 / nyq, 1e-6, 0.99)), 6)
    hp4_sos = [float(v) for row in butter(4, hp4_norm, "high", output="sos").tolist() for v in row]
    hp2_sos = [float(v) for row in butter(2, hp2_norm, "high", output="sos").tolist() for v in row]

    py_gw = py_growl(test_wav, 44100, frequency=80.0, strength=0.6, freq_low=400.0)
    ora_gw = melos_growl_wave_mod_oracle(test_wav.tolist(), 44100, 44100, 80.0, 0.6, hp4_sos, hp2_sos)
    assert ora_gw is not None
    gw_err = float(np.max(np.abs(py_gw - np.asarray(ora_gw["out_audio"], dtype=np.float32))))
    print(f"[Parity Check 5] Full HG Growl Effect: util.growl vs oracle max_abs_err={gw_err:.3e}")
    assert gw_err < 1e-5, f"Growl parity failed: {gw_err}"

    spec5 = {
        "id": "melos_growl_wave_mod",
        "title": "Melos Full HG Growl Pipeline (4th-Order SOS Split + 80Hz LFO Drift + Gather + RMS Mix)",
        "symbol_name": "melos_growl_wave_mod_kernel",
        "quadrant": "MELOS_EFFECT_PIPELINE",
        "domain_tags": ["dsp", "audio", "iir", "filter", "simd", "float32"],
        "oracle_file": "melos_oracles.py",
        "oracle_func": "melos_growl_wave_mod_oracle",
        "semantics_doc": (
            "Full Melos `HG` Growl effect pipeline on mono `audio[0..n-1]` (`float`). "
            "First validate: `isfinite(lfo_freq) && isfinite(strength) && lfo_freq > 0.0 && strength >= 0.0 && strength <= 2.0`, "
            "all elements of `hp4_sos[0..11]`, `hp2_sos[0..5]`, and `audio[0..n-1]` are `isfinite`, and "
            "`hp4_sos[3] != 0.0 && hp4_sos[9] != 0.0 && hp2_sos[3] != 0.0` (return `-1` DEOPT on any violation). "
            "If `n == 0`, return `0`. If `strength == 0.0`, copy `audio[0..n-1]` to `out_audio[0..n-1]` and return `0`. "
            "Otherwise execute the exact 4-stage pipeline (feel free to fuse buffers/loops while preserving exact numerical output!): "
            "1) **4th-Order Highpass Split**: Filter `(double)audio[i]` through 2-section DF-II Transposed `hp4_sos` (zero initial state), "
            "cast `float hf = (float)y_hp; band[i] = hf; complement[i] = audio[i] - hf;`. "
            "2) **Square LFO**: Using single-precision step `float step = (float)(2.0 * lfo_freq / (double)sample_rate)`, "
            "`int32_t bit = ((int32_t)((float)i * step)) & 1; float lfo_i = 1.0f - 2.0f * (float)bit;` (keep `(float)i * step` in IEEE `float` so bit transitions match!). "
            "3) **Zero-Mean Drift + 20Hz Highpass**: `double exp_arg = strength * 100.0 / 1200.0; "
            "double half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg));` "
            "Let `mean_lfo = (sum_{i=0..n-1} (double)lfo_i) / (double)n`, `lfo0 = (double)lfo_0`, `cumsum_i = sum_{k=0..i} (double)lfo_k`, "
            "and `raw_drift_i = (cumsum_i - lfo0 - (double)i * mean_lfo) * half_diff`. "
            "If `n > 100`, filter `raw_drift` through 1-section DF-II Transposed `hp2_sos[0..5]` (zero initial state) to get `drift[i]`; "
            "if `n <= 100`, `drift[i] = raw_drift_i`. "
            "4) **Clamped Linear Gather + f64 RMS Preservation + Mix**: For each `i in 0..n-1`, "
            "`double idx = fmin(fmax((double)i + drift[i], 0.0), (double)(n - 1)); int32_t i0 = (int32_t)idx; "
            "float frac = (float)(idx - (double)i0); int32_t i1 = (i0 + 1 < n) ? (i0 + 1) : (n - 1); "
            "float mod_i = band[i0] + (band[i1] - band[i0]) * frac;`. "
            "Compute `rms_orig = sqrt(mean((double)band[i]^2))` and `rms_new = sqrt(mean((double)mod_i^2))`; "
            "if `rms_new > 1e-10`, `float scale = (float)(rms_orig / rms_new)` and `out_audio[i] = complement[i] + mod_i * scale`, "
            "else `out_audio[i] = complement[i] + mod_i`.\n"
            "OPTIMIZATION HINT: The naive implementation allocates 6 temporary arrays and makes 8 memory passes! "
            "You can compute `sum_lfo` in a tiny fast SIMD integer/float pass (without storing `lfo[]`!), fuse `raw_drift` + `hp2_sos` + "
            "gather interpolation + `(sq_orig, sq_new)` accumulation in one streaming pass (after `band[]` is produced), and fuse "
            "`out_audio[i] = (audio[i] - band[i]) + mod[i] * scale` into a single AVX-512 FMA pass (eliminating `complement[]`, `lfo[]`, and `drift[]` completely!)."
        ),
        "params": [
            {"name": "audio", "kind": "buffer", "dtype": "f32", "direction": "in", "len_expr": "n", "role": "audio", "elem_min": -10.0, "elem_max": 10.0, "domain_check": "precondition"},
            {"name": "n", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 0, "max_val": 2000000, "role": "length"},
            {"name": "sample_rate", "kind": "scalar", "dtype": "i32", "direction": "in", "min_val": 8000, "max_val": 192000, "role": "dim"},
            {"name": "lfo_freq", "kind": "scalar", "dtype": "f64", "direction": "in", "min_val": 1.0, "max_val": 1000.0},
            {"name": "strength", "kind": "scalar", "dtype": "f64", "direction": "in", "min_val": 0.0, "max_val": 2.0},
            {"name": "hp4_sos", "kind": "buffer", "dtype": "f64", "direction": "in", "len_expr": "12", "role": "coeff", "elem_min": -16.0, "elem_max": 16.0, "domain_check": "precondition"},
            {"name": "hp2_sos", "kind": "buffer", "dtype": "f64", "direction": "in", "len_expr": "6", "role": "coeff", "elem_min": -16.0, "elem_max": 16.0, "domain_check": "precondition"},
            {"name": "out_audio", "kind": "buffer", "dtype": "f32", "direction": "out", "len_expr": "n", "role": "audio"},
        ],
        "primary_workload": {
            "n": 44100,
            "sample_rate": 44100,
            "lfo_freq": 80.0,
            "strength": 0.6,
            "hp4_sos": hp4_sos,
            "hp2_sos": hp2_sos,
            "_patterns": {"audio": "harmonic"},
        },
        "scale_workload": {
            "n": 176400,
            "sample_rate": 44100,
            "lfo_freq": 80.0,
            "strength": 0.6,
            "hp4_sos": hp4_sos,
            "hp2_sos": hp2_sos,
            "_patterns": {"audio": "harmonic"},
        },
        "seed_cases": [
            {"id": "zero_strength_bypass", "description": "strength=0.0 exact passthrough", "n": 65, "strength": 0.0},
            {"id": "boundary_n100_no_hp2", "description": "n=100 skips hp2_sos drift filter", "n": 100, "strength": 0.8},
            {"id": "boundary_n101_with_hp2", "description": "n=101 activates hp2_sos drift filter", "n": 101, "strength": 0.8},
            {"id": "high_strength_clamp", "description": "Maximum vibrato strength=1.5 boundary gather clamping", "n": 257, "strength": 1.5},
        ],
        "primary_label": "44,100 samples (1.0s @ 44.1kHz, HG60 @ 80Hz LFO)",
        "scale_label": "176,400 samples (4.0s @ 44.1kHz, HG60 @ 80Hz LFO)",
        "scale_ratio_name": "4xLen/1xLen",
        "throughput_unit": "MSamp/s",
        "throughput_work_expr": "n / 1e6",
        "verification": {
            "mode": "float_tol",
            "all_finite": True,
            "max_abs_err": 1e-4,
            "max_rel_err": 0.0,
            "max_rmse": 1e-5,
            "min_pearson_corr": 0.9999999,
        },
        "compile_profile": {
            "math_mode": "ieee_strict",
            "extra_flags": ["-mfma", "-fno-math-errno"],
        },
    }
    (specs_dir / "melos_growl_wave_mod.json").write_text(json.dumps(spec5, indent=2), encoding="utf-8")
    print("[Done] Generated and parity-verified all 5 Melos declarative kernel specs.")


if __name__ == "__main__":
    build_specs()
