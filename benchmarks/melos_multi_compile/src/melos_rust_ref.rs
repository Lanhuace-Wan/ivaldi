//! Faithful clean-room Rust baseline kernels extracted 1:1 from Melos (`C:\Project\hifi\rust\crates\*`),
//! adapted only to accept precomputed filter coefficients and pre-allocated output slices for fair A/B timing.

/// 1. ITU-R BS.1770-4 K-Weighting Cascaded Biquad + 400ms Dual-Gated LUFS
///    Matches `crates/hifi_lufs/src/{biquad.rs, loudness.rs}`.
pub fn rust_melos_lufs_kweight(
    audio: &[f32],
    sos: &[f64; 12],
    block_samples: usize,
    hop_samples: usize,
) -> Result<(f64, i32), i32> {
    for &c in sos.iter() {
        if !c.is_finite() {
            return Err(-1);
        }
    }
    if sos[3] == 0.0 || sos[9] == 0.0 {
        return Err(-1);
    }
    let num_frames = audio.len();
    if num_frames == 0 {
        return Ok((-120.0, 0));
    }

    let inv0 = if sos[3] == 1.0 { 1.0 } else { 1.0 / sos[3] };
    let (b0_0, b1_0, b2_0, a1_0, a2_0) = (
        sos[0] * inv0,
        sos[1] * inv0,
        sos[2] * inv0,
        sos[4] * inv0,
        sos[5] * inv0,
    );
    let inv1 = if sos[9] == 1.0 { 1.0 } else { 1.0 / sos[9] };
    let (b0_1, b1_1, b2_1, a1_1, a2_1) = (
        sos[6] * inv1,
        sos[7] * inv1,
        sos[8] * inv1,
        sos[10] * inv1,
        sos[11] * inv1,
    );

    let mut sq_weighted = vec![0.0_f64; num_frames];
    let mut z0_0 = 0.0_f64;
    let mut z1_0 = 0.0_f64;
    let mut z0_1 = 0.0_f64;
    let mut z1_1 = 0.0_f64;

    for (&raw, dst) in audio.iter().zip(sq_weighted.iter_mut()) {
        let x0 = if raw.is_finite() { raw as f64 } else { 0.0 };
        let y0 = b0_0 * x0 + z0_0;
        z0_0 = b1_0 * x0 - a1_0 * y0 + z1_0;
        z1_0 = b2_0 * x0 - a2_0 * y0;

        let y1 = b0_1 * y0 + z0_1;
        z0_1 = b1_1 * y0 - a1_1 * y1 + z1_1;
        z1_1 = b2_1 * y0 - a2_1 * y1;

        *dst = y1 * y1;
    }

    if num_frames < block_samples {
        let mean_sq = sq_weighted.iter().sum::<f64>() / (num_frames as f64);
        if mean_sq < 1e-20 {
            return Ok((-120.0, 0));
        }
        return Ok((-0.691 + 10.0 * mean_sq.log10(), 1));
    }

    let mut cs = Vec::with_capacity(num_frames + 1);
    cs.push(0.0_f64);
    let mut running = 0.0_f64;
    for &p in &sq_weighted {
        running += p;
        cs.push(running);
    }

    let abs_gate = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let inv_block = 1.0 / (block_samples as f64);
    let num_blocks = (num_frames - block_samples) / hop_samples + 1;
    let mut block_powers = Vec::with_capacity(num_blocks);

    let mut abs_sum = 0.0_f64;
    let mut abs_count = 0usize;
    let mut start = 0usize;
    while start + block_samples <= num_frames {
        let p = (cs[start + block_samples] - cs[start]) * inv_block;
        block_powers.push(p);
        if p >= abs_gate {
            abs_sum += p;
            abs_count += 1;
        }
        start += hop_samples;
    }

    if abs_count == 0 {
        return Ok((-120.0, 0));
    }

    let mean_abs = abs_sum / (abs_count as f64);
    let rel_gate = mean_abs * 0.1;

    let mut rel_sum = 0.0_f64;
    let mut rel_count = 0usize;
    for &p in &block_powers {
        if p >= abs_gate && p > rel_gate {
            rel_sum += p;
            rel_count += 1;
        }
    }

    if rel_count == 0 {
        return Ok((-120.0, 0));
    }
    let mean_rel = rel_sum / (rel_count as f64);
    if mean_rel < 1e-20 {
        return Ok((-120.0, 0));
    }
    Ok((-0.691 + 10.0 * mean_rel.log10(), rel_count as i32))
}

/// 2. Rational Polyphase FIR Resampler (`padtype = "line"`, f64 accumulation)
///    Matches `crates/hifi_lufs/src/resample.rs` lines 191-237.
pub fn rust_melos_polyphase_fir(
    x: &[f32],
    branches: &[f32],
    up: usize,
    down: usize,
    branch_len: usize,
    half_len: usize,
    y: &mut [f32],
) -> i32 {
    if x.is_empty() || up == 0 || down == 0 || branch_len == 0 {
        return -1;
    }
    let n_in = x.len();
    let n_out = y.len();
    if n_out == 0 {
        return 0;
    }

    let slope = if n_in > 1 {
        ((x[n_in - 1] as f64) - (x[0] as f64)) / ((n_in - 1) as f64)
    } else {
        0.0
    };
    let x_first = x[0] as f64;
    let x_last = x[n_in - 1] as f64;
    let n_in_isize = n_in as isize;
    let bl_isize = branch_len as isize;

    for (k, dst) in y.iter_mut().enumerate() {
        let t = k * down + half_len;
        let phase = t % up;
        let branch = &branches[phase * branch_len..(phase + 1) * branch_len];
        let p_start = ((t - phase) / up) as isize;
        let p_end = p_start - bl_isize + 1;

        if p_start < n_in_isize && p_end >= 0 {
            let mut acc = 0.0_f64;
            let mut p = p_start as usize;
            for &coeff in branch {
                acc += (coeff as f64) * (x[p] as f64);
                p = p.saturating_sub(1);
            }
            *dst = acc as f32;
        } else {
            let mut acc = 0.0_f64;
            let mut p = p_start;
            for &coeff in branch {
                let xv = if p < 0 {
                    x_first + (p as f64) * slope
                } else if p >= n_in_isize {
                    x_last + ((p - (n_in_isize - 1)) as f64) * slope
                } else {
                    x[p as usize] as f64
                };
                acc += (coeff as f64) * xv;
                p -= 1;
            }
            *dst = acc as f32;
        }
    }
    0
}

/// 3. Fused Complex Spectrum Magnitude + Sparse Slaney Mel Projection + Log DRC
///    Matches `crates/hifi_dsp/src/mel.rs` lines 352-373 & 130-132.
#[allow(clippy::too_many_arguments)]
pub fn rust_melos_mel_drc(
    spec_re: &[f32],
    spec_im: &[f32],
    n_frames: usize,
    n_bins: usize,
    row_k_start: &[i32],
    row_offset: &[i32],
    row_len: &[i32],
    n_mels: usize,
    weights: &[f32],
    mag_scale: f32,
    clip_val: f32,
    drc_c: f32,
    out_mel: &mut [f32],
) -> i32 {
    if n_frames == 0 || n_mels == 0 {
        return 0;
    }
    let mut mag_buf = vec![0.0_f32; n_bins];
    let scaled = mag_scale != 1.0;

    for t in 0..n_frames {
        let base = t * n_bins;
        let re_row = &spec_re[base..base + n_bins];
        let im_row = &spec_im[base..base + n_bins];
        if scaled {
            for ((dst, &re), &im) in mag_buf.iter_mut().zip(re_row.iter()).zip(im_row.iter()) {
                *dst = (re * re + im * im).sqrt() * mag_scale;
            }
        } else {
            for ((dst, &re), &im) in mag_buf.iter_mut().zip(re_row.iter()).zip(im_row.iter()) {
                *dst = (re * re + im * im).sqrt();
            }
        }

        for m in 0..n_mels {
            let rl = row_len[m] as usize;
            if rl == 0 {
                out_mel[m * n_frames + t] = 0.0;
                continue;
            }
            let ks = row_k_start[m] as usize;
            let ro = row_offset[m] as usize;
            let w_slice = &weights[ro..ro + rl];
            let m_slice = &mag_buf[ks..ks + rl];
            let mut acc = 0.0_f32;
            for (&w, &mag) in w_slice.iter().zip(m_slice.iter()) {
                acc += w * mag;
            }
            out_mel[m * n_frames + t] = acc;
        }
    }

    // `dynamic_range_compression_inplace` (`mel.rs:131`)
    for v in out_mel.iter_mut() {
        *v = (v.max(clip_val) * drc_c).ln();
    }
    0
}

/// 4. Akima 1D Cubic Spline Construction + Clamped Evaluation + MIDI-to-Hz F0
///    Matches `crates/hifi_dsp/src/pitch.rs` lines 14-177.
pub fn rust_melos_akima_pitch(
    x: &[f64],
    y: &[f64],
    xq: &[f64],
    out_midi: &mut [f64],
    out_f0_hz: &mut [f32],
) -> i32 {
    let n = x.len();
    if n < 2 || n != y.len() {
        return -1;
    }
    for i in 0..n {
        if !x[i].is_finite() || !y[i].is_finite() {
            return -1;
        }
        if i > 0 && x[i] <= x[i - 1] {
            return -1;
        }
    }
    if xq.is_empty() {
        return 0;
    }

    let t: Vec<f64> = if n == 2 {
        let mk = (y[1] - y[0]) / (x[1] - x[0]);
        vec![mk, mk]
    } else {
        let mut m = vec![0.0_f64; n + 3];
        for i in 0..(n - 1) {
            m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }
        m[1] = 2.0 * m[2] - m[3];
        m[0] = 2.0 * m[1] - m[2];
        m[n + 1] = 2.0 * m[n] - m[n - 1];
        m[n + 2] = 2.0 * m[n + 1] - m[n];

        let mut t_slopes = vec![0.0_f64; n];
        for i in 0..n {
            t_slopes[i] = 0.5 * (m[i + 3] + m[i]);
        }

        let mut dm = vec![0.0_f64; n + 2];
        for j in 0..(n + 2) {
            dm[j] = (m[j + 1] - m[j]).abs();
        }

        let mut f12 = vec![0.0_f64; n];
        let mut mmax = f64::NEG_INFINITY;
        for i in 0..n {
            let s = dm[i + 2] + dm[i];
            f12[i] = s;
            if s > mmax {
                mmax = s;
            }
        }

        let cutoff = 1.0e-9_f64 * mmax;
        for i in 0..n {
            if f12[i] > cutoff {
                t_slopes[i] = m[i + 1] + (dm[i] / f12[i]) * (m[i + 2] - m[i + 1]);
            }
        }
        t_slopes
    };

    let mut coeffs = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let dx = x[i + 1] - x[i];
        let slope = (y[i + 1] - y[i]) / dx;
        let tt = (t[i] + t[i + 1] - 2.0 * slope) / dx;
        let c0 = tt / dx;
        let c1 = (slope - t[i]) / dx - tt;
        let c2 = t[i];
        let c3 = y[i];
        coeffs.push([c0, c1, c2, c3]);
    }

    let lo = x[0];
    let hi = x[n - 1];
    for ((&raw_q, dst_m), dst_f0) in xq.iter().zip(out_midi.iter_mut()).zip(out_f0_hz.iter_mut()) {
        let tc = raw_q.clamp(lo, hi);
        let seg = if tc <= lo {
            0
        } else if tc >= hi {
            n - 2
        } else {
            let idx = x.partition_point(|&xi| xi <= tc);
            idx.saturating_sub(1).min(n - 2)
        };
        let u = tc - x[seg];
        let [c0, c1, c2, c3] = coeffs[seg];
        let midi = ((c0 * u + c1) * u + c2) * u + c3;
        *dst_m = midi;
        *dst_f0 = (440.0 * ((midi - 69.0) / 12.0).exp2()) as f32;
    }
    0
}

fn sosfilt_f64(sos_flat: &[f64], n_sec: usize, x: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    let mut states = vec![[0.0_f64; 2]; n_sec];
    let mut coeffs = Vec::with_capacity(n_sec);
    for s in 0..n_sec {
        let b = s * 6;
        let inv = if sos_flat[b + 3] == 1.0 {
            1.0
        } else {
            1.0 / sos_flat[b + 3]
        };
        coeffs.push([
            sos_flat[b] * inv,
            sos_flat[b + 1] * inv,
            sos_flat[b + 2] * inv,
            sos_flat[b + 4] * inv,
            sos_flat[b + 5] * inv,
        ]);
    }
    for &xv in x {
        let mut cur = xv;
        for (sec, st) in coeffs.iter().zip(states.iter_mut()) {
            let y = sec[0] * cur + st[0];
            st[0] = sec[1] * cur - sec[3] * y + st[1];
            st[1] = sec[2] * cur - sec[4] * y;
            cur = y;
        }
        out.push(cur);
    }
    out
}

#[inline]
fn rms_f64(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for &v in x {
        let vf = v as f64;
        acc += vf * vf;
    }
    (acc / (x.len() as f64)).sqrt()
}

/// 5. Full HG Growl Effect Pipeline
///    Matches `crates/hifi_effects/src/growl.rs` lines 20-149.
pub fn rust_melos_growl_wave_mod(
    audio: &[f32],
    sample_rate: u32,
    lfo_freq: f64,
    strength: f64,
    hp4_sos: &[f64; 12],
    hp2_sos: &[f64; 6],
    out_audio: &mut [f32],
) -> i32 {
    let n_samples = audio.len();
    if n_samples == 0 {
        return 0;
    }
    if strength == 0.0 {
        out_audio.copy_from_slice(audio);
        return 0;
    }

    let audio_f64: Vec<f64> = audio.iter().map(|&v| v as f64).collect();
    let filtered = sosfilt_f64(hp4_sos, 2, &audio_f64);

    let mut band = Vec::with_capacity(n_samples);
    let mut complement = Vec::with_capacity(n_samples);
    for (&x, &h) in audio.iter().zip(filtered.iter()) {
        let hf = h as f32;
        band.push(hf);
        complement.push(x - hf);
    }

    let step = (2.0 * lfo_freq / sample_rate as f64) as f32;
    let mut lfo = Vec::with_capacity(n_samples);
    for n in 0..n_samples {
        let half_cycles = ((n as f32) * step) as i32;
        let bit = half_cycles & 1;
        lfo.push(1.0_f32 - 2.0_f32 * (bit as f32));
    }

    let exp_arg = strength * 100.0 / 1200.0;
    let half_diff = 0.5 * (exp_arg.exp2() - (-exp_arg).exp2());
    let lfo0 = lfo[0] as f64;
    let sum_lfo: f64 = lfo.iter().map(|&v| v as f64).sum();
    let mean_lfo = sum_lfo / (n_samples as f64);

    let mut drift = Vec::with_capacity(n_samples);
    let mut cumsum = 0.0_f64;
    for (n, &lv) in lfo.iter().enumerate() {
        cumsum += lv as f64;
        let mut d = cumsum - lfo0;
        if mean_lfo != 0.0 {
            d -= (n as f64) * mean_lfo;
        }
        drift.push(d * half_diff);
    }

    if n_samples > 100 {
        drift = sosfilt_f64(hp2_sos, 1, &drift);
    }

    let max_idx = (n_samples - 1) as f64;
    let mut modulated = Vec::with_capacity(n_samples);
    for (n, &d) in drift.iter().enumerate() {
        let idx = (n as f64 + d).clamp(0.0, max_idx);
        let i0 = idx as usize;
        let frac = (idx - i0 as f64) as f32;
        let i1 = (i0 + 1).min(n_samples - 1);
        let b0 = band[i0];
        let b1 = band[i1];
        modulated.push(b0 + (b1 - b0) * frac);
    }

    let rms_orig = rms_f64(&band);
    let rms_new = rms_f64(&modulated);
    if rms_new > 1e-10 {
        let scale = (rms_orig / rms_new) as f32;
        for m in &mut modulated {
            *m *= scale;
        }
    }

    for ((dst, &c), &m) in out_audio.iter_mut().zip(complement.iter()).zip(modulated.iter()) {
        *dst = c + m;
    }
    0
}
