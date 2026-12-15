"""Declarative pure-Python reference oracles for Melos (HiFiSampler) DSP & numerical operators.

Each oracle function uses pure Python stdlib math only (zero NumPy/SciPy dependencies) and defines
the exact ground-truth semantics compiled by Ivaldi (`compile_kernel.py`) into C/AVX-512 static
libraries and Rust FFI bindings.
"""

from __future__ import annotations

import math


# ---------------------------------------------------------------------------
# 1. ITU-R BS.1770-4 K-Weighting Biquad + Sliding 400ms Dual-Gated LUFS
#    (Reference: C:\Project\hifi\rust\crates\hifi_lufs\src\{biquad.rs,loudness.rs})
# ---------------------------------------------------------------------------
def melos_lufs_kweight_oracle(
    audio: list[float],
    n: int,
    sos: list[float],
    block_samples: int,
    hop_samples: int,
) -> dict[str, float | int] | None:
    """Measure integrated gated loudness (LUFS) for mono f32 audio using 2-stage
    DF-II Transposed K-weighting SOS (`sos[0..11]` = two `[b0,b1,b2,a0,a1,a2]` sections)
    and ITU-R BS.1770-4 400ms/100ms dual gating (-70 LUFS absolute, -10 LU relative).
    Returns `-120.0` floor sentinel and `out_gated_blocks = 0` when silent or gated out.
    Returns `None` (dynamic DEOPT `-1`) if `a0 == 0` or any SOS coefficient is non-finite.
    """
    for c in sos:
        if not math.isfinite(c):
            return None
    if sos[3] == 0.0 or sos[9] == 0.0:
        return None
    if n == 0:
        return {"out_lufs": -120.0, "out_gated_blocks": 0}

    inv0 = 1.0 if sos[3] == 1.0 else (1.0 / sos[3])
    b0_0, b1_0, b2_0 = sos[0] * inv0, sos[1] * inv0, sos[2] * inv0
    a1_0, a2_0 = sos[4] * inv0, sos[5] * inv0

    inv1 = 1.0 if sos[9] == 1.0 else (1.0 / sos[9])
    b0_1, b1_1, b2_1 = sos[6] * inv1, sos[7] * inv1, sos[8] * inv1
    a1_1, a2_1 = sos[10] * inv1, sos[11] * inv1

    z0_0 = 0.0
    z1_0 = 0.0
    z0_1 = 0.0
    z1_1 = 0.0
    sq_weighted = [0.0] * n

    for i in range(n):
        raw = float(audio[i])
        x0 = raw if math.isfinite(raw) else 0.0

        y0 = b0_0 * x0 + z0_0
        z0_0 = b1_0 * x0 - a1_0 * y0 + z1_0
        z1_0 = b2_0 * x0 - a2_0 * y0

        y1 = b0_1 * y0 + z0_1
        z0_1 = b1_1 * y0 - a1_1 * y1 + z1_1
        z1_1 = b2_1 * y0 - a2_1 * y1

        sq_weighted[i] = y1 * y1

    if n < block_samples:
        mean_sq = sum(sq_weighted) / float(n)
        if mean_sq < 1e-20:
            return {"out_lufs": -120.0, "out_gated_blocks": 0}
        return {"out_lufs": -0.691 + 10.0 * math.log10(mean_sq), "out_gated_blocks": 1}

    cs = [0.0] * (n + 1)
    running = 0.0
    for i in range(n):
        running += sq_weighted[i]
        cs[i + 1] = running

    abs_gate = 10.0 ** ((-70.0 + 0.691) / 10.0)
    inv_block = 1.0 / float(block_samples)
    block_powers: list[float] = []
    abs_sum = 0.0
    abs_count = 0

    start = 0
    while start + block_samples <= n:
        p = (cs[start + block_samples] - cs[start]) * inv_block
        block_powers.append(p)
        if p >= abs_gate:
            abs_sum += p
            abs_count += 1
        start += hop_samples

    if abs_count == 0:
        return {"out_lufs": -120.0, "out_gated_blocks": 0}

    rel_gate = (abs_sum / float(abs_count)) * 0.1
    rel_sum = 0.0
    rel_count = 0
    for p in block_powers:
        if p >= abs_gate and p > rel_gate:
            rel_sum += p
            rel_count += 1

    if rel_count == 0:
        return {"out_lufs": -120.0, "out_gated_blocks": 0}
    mean_rel = rel_sum / float(rel_count)
    if mean_rel < 1e-20:
        return {"out_lufs": -120.0, "out_gated_blocks": 0}
    return {"out_lufs": -0.691 + 10.0 * math.log10(mean_rel), "out_gated_blocks": rel_count}


# ---------------------------------------------------------------------------
# 2. Rational Polyphase FIR Resampler with Linear Boundary Extension
#    (Reference: C:\Project\hifi\rust\crates\hifi_lufs\src\resample.rs)
# ---------------------------------------------------------------------------
def melos_polyphase_fir_oracle(
    x: list[float],
    n_in: int,
    branches: list[float],
    up: int,
    down: int,
    branch_len: int,
    half_len: int,
    n_out: int,
) -> dict[str, list[float]] | None:
    """Polyphase strided FIR convolution matching `resample_poly_fast` (`padtype='line'`).
    `branches` has row-major shape `[up, branch_len]`. For each output index `k in 0..n_out-1`:
      `t = k * down + half_len`, `phase = t % up`, `p_start = (t - phase) // up`,
      `y[k] = (float) sum_{j=0..branch_len-1} (double)branches[phase * branch_len + j] * x_ext[p_start - j]`,
    where `x_ext[p]` extrapolates linearly outside `[0, n_in - 1]` with
    `slope = (n_in > 1) ? ((double)x[n_in - 1] - (double)x[0]) / (double)(n_in - 1) : 0.0`.
    """
    for v in x:
        if not math.isfinite(v):
            return None
    for c in branches:
        if not math.isfinite(c):
            return None
    if n_out == 0:
        return {"y": []}

    x_first = float(x[0])
    x_last = float(x[n_in - 1])
    slope = (x_last - x_first) / float(n_in - 1) if n_in > 1 else 0.0
    y = [0.0] * n_out

    for k in range(n_out):
        t = k * down + half_len
        phase = t % up
        p_start = (t - phase) // up
        row_base = phase * branch_len
        acc = 0.0
        for j in range(branch_len):
            p = p_start - j
            if p < 0:
                xv = x_first + float(p) * slope
            elif p >= n_in:
                xv = x_last + float(p - (n_in - 1)) * slope
            else:
                xv = float(x[p])
            acc += float(branches[row_base + j]) * xv
        y[k] = float(acc)
    return {"y": y}


# ---------------------------------------------------------------------------
# 3. Fused Complex Spectrum Magnitude + Sparse Slaney Mel Projection + Log DRC
#    (Reference: C:\Project\hifi\rust\crates\hifi_dsp\src\mel.rs)
# ---------------------------------------------------------------------------
def melos_mel_drc_oracle(
    spec_re: list[float],
    spec_im: list[float],
    n_frames: int,
    n_bins: int,
    row_k_start: list[int],
    row_offset: list[int],
    row_len: list[int],
    n_mels: int,
    weights: list[float],
    n_weights: int,
    mag_scale: float,
    clip_val: float,
    drc_c: float,
) -> dict[str, list[float]] | None:
    """Given frame-major complex STFT spectrum `(spec_re, spec_im)` of shape `[n_frames, n_bins]`
    and CSR-like contiguous sparse Slaney Mel rows `(row_k_start[m], row_offset[m], row_len[m])`
    indexing `weights[0..n_weights-1]`, compute mel-major log-Mel matrix `out_mel[n_mels, n_frames]`:
      `mag[t, k] = sqrt(re^2 + im^2) * mag_scale`
      `lin[m, t] = sum_{j=0..row_len[m]-1} weights[row_offset[m] + j] * mag[t, row_k_start[m] + j]`
      `out_mel[m * n_frames + t] = ln(max(lin[m, t], clip_val) * drc_c)`
    Returns `None` (dynamic DEOPT `-1`) if `clip_val <= 0`, `drc_c <= 0`, non-finite scalars/inputs,
    or any sparse row interval falls outside `[0, n_bins]` / `[0, n_weights]`.
    """
    if (
        not math.isfinite(mag_scale)
        or not math.isfinite(clip_val)
        or not math.isfinite(drc_c)
        or clip_val <= 0.0
        or drc_c <= 0.0
    ):
        return None

    for m in range(n_mels):
        ks = int(row_k_start[m])
        ro = int(row_offset[m])
        rl = int(row_len[m])
        if rl < 0:
            return None
        if rl > 0:
            if ks < 0 or ks + rl > n_bins:
                return None
            if ro < 0 or ro + rl > n_weights:
                return None

    for w in weights:
        if not math.isfinite(w):
            return None
    for idx in range(n_frames * n_bins):
        if not (math.isfinite(spec_re[idx]) and math.isfinite(spec_im[idx])):
            return None

    if n_frames == 0 or n_mels == 0:
        return {"out_mel": []}

    out_mel = [0.0] * (n_mels * n_frames)
    mag_buf = [0.0] * n_bins

    for t in range(n_frames):
        base = t * n_bins
        for k in range(n_bins):
            re = float(spec_re[base + k])
            im = float(spec_im[base + k])
            mag_buf[k] = math.hypot(re, im) * float(mag_scale)

        for m in range(n_mels):
            rl = int(row_len[m])
            acc = 0.0
            if rl > 0:
                ks = int(row_k_start[m])
                ro = int(row_offset[m])
                for j in range(rl):
                    acc += float(weights[ro + j]) * mag_buf[ks + j]
            clamped = acc if acc > clip_val else float(clip_val)
            out_mel[m * n_frames + t] = math.log(clamped * float(drc_c))

    return {"out_mel": out_mel}


# ---------------------------------------------------------------------------
# 4. Akima 1D Cubic Spline Construction + Clamped Query + MIDI-to-Hz F0
#    (Reference: C:\Project\hifi\rust\crates\hifi_dsp\src\pitch.rs)
# ---------------------------------------------------------------------------
def melos_akima_pitch_oracle(
    x: list[float],
    y: list[float],
    n_knots: int,
    xq: list[float],
    n_query: int,
) -> dict[str, list[float]] | None:
    """Construct exact 1970 Akima 1D cubic spline over `(x[0..n_knots-1], y[0..n_knots-1])`,
    evaluate clamped at `xq[0..n_query-1]`, and synthesize Hz F0 `440.0 * 2^((midi - 69.0) / 12.0)`.
    Returns `None` (dynamic DEOPT `-1`) if any `x`, `y`, `xq` is non-finite or `x[i] <= x[i-1]`.
    """
    for i in range(n_knots):
        if not (math.isfinite(x[i]) and math.isfinite(y[i])):
            return None
        if i > 0 and x[i] <= x[i - 1]:
            return None
    for q in range(n_query):
        if not math.isfinite(xq[q]):
            return None

    if n_query == 0:
        return {"out_midi": [], "out_f0_hz": []}

    if n_knots == 2:
        mk = (y[1] - y[0]) / (x[1] - x[0])
        t_slopes = [mk, mk]
    else:
        m = [0.0] * (n_knots + 3)
        for i in range(n_knots - 1):
            m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
        m[1] = 2.0 * m[2] - m[3]
        m[0] = 2.0 * m[1] - m[2]
        m[n_knots + 1] = 2.0 * m[n_knots] - m[n_knots - 1]
        m[n_knots + 2] = 2.0 * m[n_knots + 1] - m[n_knots]

        t_slopes = [0.5 * (m[i + 3] + m[i]) for i in range(n_knots)]
        dm = [abs(m[j + 1] - m[j]) for j in range(n_knots + 2)]
        f12 = [0.0] * n_knots
        mmax = -math.inf
        for i in range(n_knots):
            s = dm[i + 2] + dm[i]
            f12[i] = s
            if s > mmax:
                mmax = s
        cutoff = 1.0e-9 * mmax
        for i in range(n_knots):
            if f12[i] > cutoff:
                t_slopes[i] = m[i + 1] + (dm[i] / f12[i]) * (m[i + 2] - m[i + 1])

    c0_arr = [0.0] * (n_knots - 1)
    c1_arr = [0.0] * (n_knots - 1)
    c2_arr = [0.0] * (n_knots - 1)
    c3_arr = [0.0] * (n_knots - 1)
    for i in range(n_knots - 1):
        dx = x[i + 1] - x[i]
        slope = (y[i + 1] - y[i]) / dx
        tt = (t_slopes[i] + t_slopes[i + 1] - 2.0 * slope) / dx
        c0_arr[i] = tt / dx
        c1_arr[i] = (slope - t_slopes[i]) / dx - tt
        c2_arr[i] = t_slopes[i]
        c3_arr[i] = y[i]

    x_lo = x[0]
    x_hi = x[n_knots - 1]
    out_midi = [0.0] * n_query
    out_f0_hz = [0.0] * n_query

    import bisect

    for q in range(n_query):
        tc = xq[q]
        if tc <= x_lo:
            tc = x_lo
            seg = 0
        elif tc >= x_hi:
            tc = x_hi
            seg = n_knots - 2
        else:
            idx = bisect.bisect_right(x, tc) - 1
            seg = max(0, min(idx, n_knots - 2))
        u = tc - x[seg]
        midi = ((c0_arr[seg] * u + c1_arr[seg]) * u + c2_arr[seg]) * u + c3_arr[seg]
        out_midi[q] = midi
        out_f0_hz[q] = float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))

    return {"out_midi": out_midi, "out_f0_hz": out_f0_hz}


# ---------------------------------------------------------------------------
# 5. Full HG Growl Effect Pipeline (4th-Order SOS Split + 80Hz Square LFO +
#    Drift Biquad + Clamped Fractional Gather + RMS Energy Preservation Mix)
#    (Reference: C:\Project\hifi\rust\crates\hifi_effects\src\growl.rs & util\growl.py)
# ---------------------------------------------------------------------------
def _sosfilt_zero_init(sos_flat: list[float], n_sections: int, sig: list[float]) -> list[float]:
    n = len(sig)
    out = [0.0] * n
    coeffs = []
    for s in range(n_sections):
        base = s * 6
        a0 = sos_flat[base + 3]
        inv = 1.0 if a0 == 1.0 else (1.0 / a0)
        coeffs.append(
            (
                sos_flat[base + 0] * inv,
                sos_flat[base + 1] * inv,
                sos_flat[base + 2] * inv,
                sos_flat[base + 4] * inv,
                sos_flat[base + 5] * inv,
            )
        )
    st0 = [0.0] * n_sections
    st1 = [0.0] * n_sections
    for i in range(n):
        xv = float(sig[i])
        for s in range(n_sections):
            b0, b1, b2, a1, a2 = coeffs[s]
            yv = b0 * xv + st0[s]
            st0[s] = b1 * xv - a1 * yv + st1[s]
            st1[s] = b2 * xv - a2 * yv
            xv = yv
        out[i] = xv
    return out


def melos_growl_wave_mod_oracle(
    audio: list[float],
    n: int,
    sample_rate: int,
    lfo_freq: float,
    strength: float,
    hp4_sos: list[float],
    hp2_sos: list[float],
) -> dict[str, list[float]] | None:
    """Full Melos `growl` effect matching `crates/hifi_effects/src/growl.rs`:
    1. If `n == 0`: return empty `out_audio`. If `strength == 0.0`: copy `audio` to `out_audio`.
    2. Split `audio` via 2-section 4th-order Butterworth highpass `hp4_sos[12]` (in f64, cast `band[i] = (float)h`,
       `complement[i] = audio[i] - band[i]`).
    3. Synthesize square LFO `step = (float)(2.0 * lfo_freq / (double)sample_rate)`,
       `lfo[i] = 1.0f - 2.0f * (float)(((int32_t)((float)i * step)) & 1)`.
    4. Integrate zero-mean drift in f64: `drift[i] = (cumsum_i - (double)lfo[0] - (double)i * mean_lfo) * half_diff`,
       where `exp_arg = strength * 100.0 / 1200.0`, `half_diff = 0.5 * (exp2(exp_arg) - exp2(-exp_arg))`.
    5. If `n > 100`, high-pass filter `drift` through 1-section `hp2_sos[6]` (DF-II Transposed, zero init).
    6. Gather linear interpolation on `band`: `idx = clamp((double)i + drift[i], 0.0, (double)(n - 1))`,
       `i0 = (int)idx`, `frac = (float)(idx - (double)i0)`, `i1 = min(i0 + 1, n - 1)`,
       `modulated[i] = band[i0] + (band[i1] - band[i0]) * frac`.
    7. RMS compensation in f64: if `rms_new > 1e-10`, multiply `modulated[i]` by `(float)(rms_orig / rms_new)`.
    8. Mix `out_audio[i] = complement[i] + modulated[i]`.
    """
    if not (math.isfinite(lfo_freq) and math.isfinite(strength)) or lfo_freq <= 0.0 or strength < 0.0 or strength > 2.0:
        return None
    for c in hp4_sos:
        if not math.isfinite(c):
            return None
    for c in hp2_sos:
        if not math.isfinite(c):
            return None
    if (
        abs(hp4_sos[3]) < 1e-300
        or abs(hp4_sos[9]) < 1e-300
        or abs(hp2_sos[3]) < 1e-300
    ):
        return None
    for v in audio:
        if not math.isfinite(v):
            return None

    if n == 0:
        return {"out_audio": []}
    if strength == 0.0:
        return {"out_audio": [float(v) for v in audio]}

    # 1. 4th-order highpass split
    filt_hp = _sosfilt_zero_init(hp4_sos, 2, audio)
    # Round through IEEE f32 semantics (`struct.pack('<f', ...)` not needed when within f32ulp,
    # or exact f32 round via ctypes.c_float to match Rust `h as f32` bit-for-bit!)
    import struct

    def _f32(val: float) -> float:
        return struct.unpack("<f", struct.pack("<f", val))[0]

    band = [0.0] * n
    comp = [0.0] * n
    for i in range(n):
        hf = _f32(filt_hp[i])
        band[i] = hf
        comp[i] = _f32(float(audio[i]) - hf)

    # 2. Square LFO (exact f32 step arithmetic matching Rust `(n as f32) * step`)
    step_f32 = _f32(2.0 * lfo_freq / float(sample_rate))
    lfo = [0.0] * n
    sum_lfo = 0.0
    for i in range(n):
        prod = _f32(_f32(float(i)) * step_f32)
        bit = int(prod) & 1
        lv = 1.0 - 2.0 * float(bit)
        lfo[i] = lv
        sum_lfo += lv

    # 3. Drift integration
    exp_arg = strength * 100.0 / 1200.0
    half_diff = 0.5 * ((2.0 ** exp_arg) - (2.0 ** (-exp_arg)))
    lfo0 = lfo[0]
    mean_lfo = sum_lfo / float(n)
    drift = [0.0] * n
    cumsum = 0.0
    for i in range(n):
        cumsum += lfo[i]
        d = cumsum - lfo0
        if mean_lfo != 0.0:
            d -= float(i) * mean_lfo
        drift[i] = d * half_diff

    if n > 100:
        drift = _sosfilt_zero_init(hp2_sos, 1, drift)

    # 4. Clamped fractional gather + RMS preservation + complement mix
    max_idx = float(n - 1)
    modulated = [0.0] * n
    sq_orig = 0.0
    sq_new = 0.0
    for i in range(n):
        idx = float(i) + drift[i]
        if idx < 0.0:
            idx = 0.0
        elif idx > max_idx:
            idx = max_idx
        i0 = int(idx)
        frac = _f32(idx - float(i0))
        i1 = i0 + 1 if (i0 + 1) < n else (n - 1)
        b0 = band[i0]
        b1 = band[i1]
        mv = _f32(b0 + _f32((b1 - b0) * frac))
        modulated[i] = mv
        bo = float(band[i])
        sq_orig += bo * bo
        sq_new += float(mv) * float(mv)

    rms_orig = math.sqrt(sq_orig / float(n))
    rms_new = math.sqrt(sq_new / float(n))
    scale = _f32(rms_orig / rms_new) if rms_new > 1e-10 else 1.0

    out_audio = [0.0] * n
    for i in range(n):
        m_scaled = _f32(modulated[i] * scale) if rms_new > 1e-10 else modulated[i]
        out_audio[i] = _f32(comp[i] + m_scaled)

    return {"out_audio": out_audio}
