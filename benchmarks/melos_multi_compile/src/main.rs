mod melos_rust_ref;

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use melos_rust_ref::{
    rust_melos_akima_pitch, rust_melos_growl_wave_mod, rust_melos_lufs_kweight,
    rust_melos_mel_drc, rust_melos_polyphase_fir,
};

#[cfg(ivaldi_ffi_linked)]
mod ffi_swarm {
    include!(concat!(
        env!("IVALDI_LINK_DIR"),
        "/melos_lufs_kweight_kernel_ffi.rs"
    ));
    include!(concat!(
        env!("IVALDI_LINK_DIR"),
        "/melos_polyphase_fir_kernel_ffi.rs"
    ));
    include!(concat!(
        env!("IVALDI_LINK_DIR"),
        "/melos_mel_drc_kernel_ffi.rs"
    ));
    include!(concat!(
        env!("IVALDI_LINK_DIR"),
        "/melos_akima_pitch_kernel_ffi.rs"
    ));
    include!(concat!(
        env!("IVALDI_LINK_DIR"),
        "/melos_growl_wave_mod_kernel_ffi.rs"
    ));
}

#[cfg(ivaldi_ffi_linked)]
extern "C" {
    fn melos_lufs_kweight_kernel_ss(
        audio: *const f32,
        n: i32,
        sos: *const f64,
        block_samples: i32,
        hop_samples: i32,
        out_lufs: *mut f64,
        out_gated_blocks: *mut i32,
    ) -> i32;

    fn melos_polyphase_fir_kernel_ss(
        x: *const f32,
        n_in: i32,
        branches: *const f32,
        up: i32,
        down: i32,
        branch_len: i32,
        half_len: i32,
        n_out: i32,
        y: *mut f32,
    ) -> i32;

    fn melos_mel_drc_kernel_ss(
        spec_re: *const f32,
        spec_im: *const f32,
        n_frames: i32,
        n_bins: i32,
        row_k_start: *const i32,
        row_offset: *const i32,
        row_len: *const i32,
        n_mels: i32,
        weights: *const f32,
        n_weights: i32,
        mag_scale: f32,
        clip_val: f32,
        drc_c: f32,
        out_mel: *mut f32,
    ) -> i32;

    fn melos_akima_pitch_kernel_ss(
        x: *const f64,
        y: *const f64,
        n_knots: i32,
        xq: *const f64,
        n_query: i32,
        out_midi: *mut f64,
        out_f0_hz: *mut f32,
    ) -> i32;

    fn melos_growl_wave_mod_kernel_ss(
        audio: *const f32,
        n: i32,
        sample_rate: i32,
        lfo_freq: f64,
        strength: f64,
        hp4_sos: *const f64,
        hp2_sos: *const f64,
        out_audio: *mut f32,
    ) -> i32;
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_i32(&mut self) -> i32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.buf[self.pos..self.pos + 4]);
        self.pos += 4;
        i32::from_le_bytes(b)
    }
    fn read_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.buf[self.pos..self.pos + 4]);
        self.pos += 4;
        u32::from_le_bytes(b)
    }
    fn read_f32(&mut self) -> f32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.buf[self.pos..self.pos + 4]);
        self.pos += 4;
        f32::from_le_bytes(b)
    }
    fn read_f64(&mut self) -> f64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.buf[self.pos..self.pos + 8]);
        self.pos += 8;
        f64::from_le_bytes(b)
    }
    fn read_vec_i32(&mut self) -> Vec<i32> {
        let len = self.read_u32() as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_i32());
        }
        out
    }
    fn read_vec_f32(&mut self) -> Vec<f32> {
        let len = self.read_u32() as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f32());
        }
        out
    }
    fn read_vec_f64(&mut self) -> Vec<f64> {
        let len = self.read_u32() as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f64());
        }
        out
    }
}

#[derive(Clone, Copy)]
struct ParityMetrics {
    all_finite: bool,
    max_abs_err: f64,
    rmse: f64,
    pearson_corr: f64,
}

fn compute_parity_f64_slices(exp: &[f64], got: &[f64]) -> ParityMetrics {
    assert_eq!(exp.len(), got.len());
    if exp.is_empty() {
        return ParityMetrics {
            all_finite: true,
            max_abs_err: 0.0,
            rmse: 0.0,
            pearson_corr: 1.0,
        };
    }
    let mut max_err = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut sum_e = 0.0_f64;
    let mut sum_g = 0.0_f64;
    for (&e, &g) in exp.iter().zip(got.iter()) {
        if !g.is_finite() {
            return ParityMetrics {
                all_finite: false,
                max_abs_err: f64::INFINITY,
                rmse: f64::INFINITY,
                pearson_corr: 0.0,
            };
        }
        let d = (e - g).abs();
        if d > max_err {
            max_err = d;
        }
        sq_sum += d * d;
        sum_e += e;
        sum_g += g;
    }
    let n = exp.len() as f64;
    let rmse = (sq_sum / n).sqrt();
    let corr = if exp.len() >= 4 {
        let me = sum_e / n;
        let mg = sum_g / n;
        let mut cov = 0.0_f64;
        let mut ve = 0.0_f64;
        let mut vg = 0.0_f64;
        for (&e, &g) in exp.iter().zip(got.iter()) {
            let de = e - me;
            let dg = g - mg;
            cov += de * dg;
            ve += de * de;
            vg += dg * dg;
        }
        if ve > 1e-18 && vg > 1e-18 {
            cov / (ve * vg).sqrt()
        } else {
            1.0
        }
    } else {
        1.0
    };
    ParityMetrics {
        all_finite: true,
        max_abs_err: max_err,
        rmse,
        pearson_corr: corr,
    }
}

fn compute_parity_f32_slices(exp: &[f32], got: &[f32]) -> ParityMetrics {
    let e64: Vec<f64> = exp.iter().map(|&v| v as f64).collect();
    let g64: Vec<f64> = got.iter().map(|&v| v as f64).collect();
    compute_parity_f64_slices(&e64, &g64)
}

struct TimingResult {
    median_ms: f64,
    iqr_ms: f64,
    reps: usize,
    parity: ParityMetrics,
}

fn measure_fn<F: FnMut() -> u64>(mut f: F, parity: ParityMetrics) -> TimingResult {
    for _ in 0..3 {
        black_box(f());
    }
    let t0 = Instant::now();
    black_box(f());
    let single_ns = t0.elapsed().as_nanos().max(1) as u64;
    let reps = (8_000_000_u64 / single_ns).clamp(1, 500) as usize;

    let mut samples_ms = Vec::with_capacity(11);
    let mut sink = 0_u64;
    for _ in 0..11 {
        let s0 = Instant::now();
        for _ in 0..reps {
            sink ^= black_box(f());
        }
        let elapsed_ns = s0.elapsed().as_nanos() as f64;
        samples_ms.push((elapsed_ns / (reps as f64)) / 1e6);
    }
    black_box(sink);
    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = samples_ms[samples_ms.len() / 2];
    let q1 = samples_ms[samples_ms.len() / 4];
    let q3 = samples_ms[(3 * samples_ms.len()) / 4];
    TimingResult {
        median_ms: med,
        iqr_ms: q3 - q1,
        reps,
        parity,
    }
}

fn format_entry(
    kernel: &str,
    workload: &str,
    tier: &str,
    res: &TimingResult,
) -> String {
    format!(
        "{{\"kernel\":\"{}\",\"workload\":\"{}\",\"tier\":\"{}\",\"median_ms\":{:.6},\"iqr_ms\":{:.6},\"reps\":{},\"all_finite\":{},\"max_abs_err\":{:.6e},\"rmse\":{:.6e},\"pearson_corr\":{:.10}}}",
        kernel,
        workload,
        tier,
        res.median_ms,
        res.iqr_ms,
        res.reps,
        res.parity.all_finite,
        res.parity.max_abs_err,
        res.parity.rmse,
        res.parity.pearson_corr
    )
}

fn run_lufs_file(path: &Path, workload: &str, tier_label: &str, run_ffi: bool, out: &mut Vec<String>) {
    let raw = fs::read(path).expect("read lufs payload");
    let mut r = BinReader::new(&raw);
    let n = r.read_i32();
    let block_samples = r.read_i32();
    let hop_samples = r.read_i32();
    let audio = r.read_vec_f32();
    let sos_vec = r.read_vec_f64();
    let exp_lufs = r.read_f64();
    let exp_blocks = r.read_i32();
    let mut sos = [0.0_f64; 12];
    sos.copy_from_slice(&sos_vec);

    // Rust baseline
    let (got_lufs, got_blocks) =
        rust_melos_lufs_kweight(&audio, &sos, block_samples as usize, hop_samples as usize)
            .expect("rust lufs ok");
    let err_lufs = (got_lufs - exp_lufs).abs().max((got_blocks - exp_blocks).abs() as f64);
    let par_rs = ParityMetrics {
        all_finite: got_lufs.is_finite(),
        max_abs_err: err_lufs,
        rmse: (got_lufs - exp_lufs).abs(),
        pearson_corr: 1.0,
    };
    let tr_rs = measure_fn(
        || {
            let (l, b) = rust_melos_lufs_kweight(
                black_box(&audio),
                black_box(&sos),
                black_box(block_samples as usize),
                black_box(hop_samples as usize),
            )
            .unwrap();
            l.to_bits() ^ (b as u64)
        },
        par_rs,
    );
    out.push(format_entry("melos_lufs_kweight", workload, tier_label, &tr_rs));

    #[cfg(ivaldi_ffi_linked)]
    if run_ffi {
        let mut c_lufs = 0.0_f64;
        let mut c_blocks = 0_i32;
        let rc_ss = unsafe {
            melos_lufs_kweight_kernel_ss(
                audio.as_ptr(),
                n,
                sos.as_ptr(),
                block_samples,
                hop_samples,
                &mut c_lufs,
                &mut c_blocks,
            )
        };
        assert_eq!(rc_ss, 0);
        let par_ss = ParityMetrics {
            all_finite: c_lufs.is_finite(),
            max_abs_err: (c_lufs - exp_lufs).abs().max((c_blocks - exp_blocks).abs() as f64),
            rmse: (c_lufs - exp_lufs).abs(),
            pearson_corr: 1.0,
        };
        let tr_ss = measure_fn(
            || unsafe {
                let mut l = 0.0_f64;
                let mut b = 0_i32;
                let rc = melos_lufs_kweight_kernel_ss(
                    black_box(audio.as_ptr()),
                    black_box(n),
                    black_box(sos.as_ptr()),
                    black_box(block_samples),
                    black_box(hop_samples),
                    &mut l,
                    &mut b,
                );
                l.to_bits() ^ ((b ^ rc) as u64)
            },
            par_ss,
        );
        out.push(format_entry(
            "melos_lufs_kweight",
            workload,
            "clang_single_shot_o3",
            &tr_ss,
        ));

        let mut sw_lufs = 0.0_f64;
        let mut sw_blocks = 0_i32;
        let rc_sw = unsafe {
            ffi_swarm::melos_lufs_kweight_kernel(
                audio.as_ptr(),
                n,
                sos.as_ptr(),
                block_samples,
                hop_samples,
                &mut sw_lufs,
                &mut sw_blocks,
            )
        };
        assert_eq!(rc_sw, 0);
        // 4-thread concurrent Rust FFI reentrancy gate
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for tid in 0..4usize {
                let audio_ref = &audio;
                let sos_ref = &sos;
                handles.push(s.spawn(move || {
                    let scale = 0.5_f32 + (tid as f32) * 0.4_f32;
                    let scaled: Vec<f32> = audio_ref.iter().map(|&v| v * scale).collect();
                    let (exp_l, exp_b) =
                        rust_melos_lufs_kweight(&scaled, sos_ref, block_samples as usize, hop_samples as usize)
                            .unwrap();
                    for _ in 0..4 {
                        let mut tl = 0.0_f64;
                        let mut tb = 0_i32;
                        let trc = unsafe {
                            ffi_swarm::melos_lufs_kweight_kernel(
                                scaled.as_ptr(),
                                n,
                                sos_ref.as_ptr(),
                                block_samples,
                                hop_samples,
                                &mut tl,
                                &mut tb,
                            )
                        };
                        assert_eq!(trc, 0);
                        assert_eq!(tb, exp_b);
                        assert!((tl - exp_l).abs() < 1e-5, "LUFS FFI thread race: got {tl}, exp {exp_l}");
                    }
                }));
            }
            for h in handles {
                h.join().expect("LUFS FFI concurrent thread panicked");
            }
        });
        let par_sw = ParityMetrics {
            all_finite: sw_lufs.is_finite(),
            max_abs_err: (sw_lufs - exp_lufs).abs().max((sw_blocks - exp_blocks).abs() as f64),
            rmse: (sw_lufs - exp_lufs).abs(),
            pearson_corr: 1.0,
        };
        let tr_sw = measure_fn(
            || unsafe {
                let mut l = 0.0_f64;
                let mut b = 0_i32;
                let rc = ffi_swarm::melos_lufs_kweight_kernel(
                    black_box(audio.as_ptr()),
                    black_box(n),
                    black_box(sos.as_ptr()),
                    black_box(block_samples),
                    black_box(hop_samples),
                    &mut l,
                    &mut b,
                );
                l.to_bits() ^ ((b ^ rc) as u64)
            },
            par_sw,
        );
        out.push(format_entry(
            "melos_lufs_kweight",
            workload,
            "ivaldi_swarm_ffi",
            &tr_sw,
        ));
    }
    let _ = (n, run_ffi);
}

fn run_polyphase_file(path: &Path, workload: &str, tier_label: &str, run_ffi: bool, out: &mut Vec<String>) {
    let raw = fs::read(path).expect("read polyphase payload");
    let mut r = BinReader::new(&raw);
    let n_in = r.read_i32();
    let up = r.read_i32();
    let down = r.read_i32();
    let branch_len = r.read_i32();
    let half_len = r.read_i32();
    let n_out = r.read_i32();
    let x = r.read_vec_f32();
    let branches = r.read_vec_f32();
    let exp_y = r.read_vec_f32();

    let mut y_buf = vec![0.0_f32; n_out as usize];
    let rc0 = rust_melos_polyphase_fir(
        &x,
        &branches,
        up as usize,
        down as usize,
        branch_len as usize,
        half_len as usize,
        &mut y_buf,
    );
    assert_eq!(rc0, 0);
    let par_rs = compute_parity_f32_slices(&exp_y, &y_buf);
    let tr_rs = measure_fn(
        || {
            let rc = rust_melos_polyphase_fir(
                black_box(&x),
                black_box(&branches),
                black_box(up as usize),
                black_box(down as usize),
                black_box(branch_len as usize),
                black_box(half_len as usize),
                black_box(&mut y_buf),
            );
            (y_buf[0].to_bits() as u64) ^ (rc as u64)
        },
        par_rs,
    );
    out.push(format_entry("melos_polyphase_resample", workload, tier_label, &tr_rs));

    #[cfg(ivaldi_ffi_linked)]
    if run_ffi {
        y_buf.fill(0.0);
        let rc_ss = unsafe {
            melos_polyphase_fir_kernel_ss(
                x.as_ptr(),
                n_in,
                branches.as_ptr(),
                up,
                down,
                branch_len,
                half_len,
                n_out,
                y_buf.as_mut_ptr(),
            )
        };
        assert_eq!(rc_ss, 0);
        let par_ss = compute_parity_f32_slices(&exp_y, &y_buf);
        let tr_ss = measure_fn(
            || unsafe {
                let rc = melos_polyphase_fir_kernel_ss(
                    black_box(x.as_ptr()),
                    black_box(n_in),
                    black_box(branches.as_ptr()),
                    black_box(up),
                    black_box(down),
                    black_box(branch_len),
                    black_box(half_len),
                    black_box(n_out),
                    black_box(y_buf.as_mut_ptr()),
                );
                (y_buf[0].to_bits() as u64) ^ (rc as u64)
            },
            par_ss,
        );
        out.push(format_entry(
            "melos_polyphase_resample",
            workload,
            "clang_single_shot_o3",
            &tr_ss,
        ));

        y_buf.fill(0.0);
        let rc_sw = unsafe {
            ffi_swarm::melos_polyphase_fir_kernel(
                x.as_ptr(),
                n_in,
                branches.as_ptr(),
                up,
                down,
                branch_len,
                half_len,
                n_out,
                y_buf.as_mut_ptr(),
            )
        };
        assert_eq!(rc_sw, 0);
        // 4-thread concurrent Rust FFI reentrancy gate
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for tid in 0..4usize {
                let x_ref = &x;
                let br_ref = &branches;
                let exp_ref = &exp_y;
                handles.push(s.spawn(move || {
                    let scale = 0.25_f32 + (tid as f32) * 0.5_f32;
                    let x_scaled: Vec<f32> = x_ref.iter().map(|&v| v * scale).collect();
                    let mut ty = vec![0.0_f32; n_out as usize];
                    for _ in 0..4 {
                        let trc = unsafe {
                            ffi_swarm::melos_polyphase_fir_kernel(
                                x_scaled.as_ptr(),
                                n_in,
                                br_ref.as_ptr(),
                                up,
                                down,
                                branch_len,
                                half_len,
                                n_out,
                                ty.as_mut_ptr(),
                            )
                        };
                        assert_eq!(trc, 0);
                        for (got_v, &exp_v) in ty.iter().zip(exp_ref.iter()) {
                            assert!(
                                (got_v - exp_v * scale).abs() < 1e-4,
                                "Polyphase FFI thread race: got {got_v}, exp {}",
                                exp_v * scale
                            );
                        }
                    }
                }));
            }
            for h in handles {
                h.join().expect("Polyphase FFI concurrent thread panicked");
            }
        });
        let par_sw = compute_parity_f32_slices(&exp_y, &y_buf);
        let tr_sw = measure_fn(
            || unsafe {
                let rc = ffi_swarm::melos_polyphase_fir_kernel(
                    black_box(x.as_ptr()),
                    black_box(n_in),
                    black_box(branches.as_ptr()),
                    black_box(up),
                    black_box(down),
                    black_box(branch_len),
                    black_box(half_len),
                    black_box(n_out),
                    black_box(y_buf.as_mut_ptr()),
                );
                (y_buf[0].to_bits() as u64) ^ (rc as u64)
            },
            par_sw,
        );
        out.push(format_entry(
            "melos_polyphase_resample",
            workload,
            "ivaldi_swarm_ffi",
            &tr_sw,
        ));
    }
    let _ = (n_in, run_ffi);
}

fn run_mel_file(path: &Path, workload: &str, tier_label: &str, run_ffi: bool, out: &mut Vec<String>) {
    let raw = fs::read(path).expect("read mel payload");
    let mut r = BinReader::new(&raw);
    let n_frames = r.read_i32();
    let n_bins = r.read_i32();
    let n_mels = r.read_i32();
    let n_weights = r.read_i32();
    let mag_scale = r.read_f32();
    let clip_val = r.read_f32();
    let drc_c = r.read_f32();
    let spec_re = r.read_vec_f32();
    let spec_im = r.read_vec_f32();
    let row_k_start = r.read_vec_i32();
    let row_offset = r.read_vec_i32();
    let row_len = r.read_vec_i32();
    let weights = r.read_vec_f32();
    let exp_mel = r.read_vec_f32();

    let mut out_mel = vec![0.0_f32; (n_mels * n_frames) as usize];
    let rc0 = rust_melos_mel_drc(
        &spec_re,
        &spec_im,
        n_frames as usize,
        n_bins as usize,
        &row_k_start,
        &row_offset,
        &row_len,
        n_mels as usize,
        &weights,
        mag_scale,
        clip_val,
        drc_c,
        &mut out_mel,
    );
    assert_eq!(rc0, 0);
    let par_rs = compute_parity_f32_slices(&exp_mel, &out_mel);
    let tr_rs = measure_fn(
        || {
            let rc = rust_melos_mel_drc(
                black_box(&spec_re),
                black_box(&spec_im),
                black_box(n_frames as usize),
                black_box(n_bins as usize),
                black_box(&row_k_start),
                black_box(&row_offset),
                black_box(&row_len),
                black_box(n_mels as usize),
                black_box(&weights),
                black_box(mag_scale),
                black_box(clip_val),
                black_box(drc_c),
                black_box(&mut out_mel),
            );
            (out_mel[0].to_bits() as u64) ^ (rc as u64)
        },
        par_rs,
    );
    out.push(format_entry("melos_mel_drc", workload, tier_label, &tr_rs));

    #[cfg(ivaldi_ffi_linked)]
    if run_ffi {
        out_mel.fill(0.0);
        let rc_ss = unsafe {
            melos_mel_drc_kernel_ss(
                spec_re.as_ptr(),
                spec_im.as_ptr(),
                n_frames,
                n_bins,
                row_k_start.as_ptr(),
                row_offset.as_ptr(),
                row_len.as_ptr(),
                n_mels,
                weights.as_ptr(),
                n_weights,
                mag_scale,
                clip_val,
                drc_c,
                out_mel.as_mut_ptr(),
            )
        };
        assert_eq!(rc_ss, 0);
        let par_ss = compute_parity_f32_slices(&exp_mel, &out_mel);
        let tr_ss = measure_fn(
            || unsafe {
                let rc = melos_mel_drc_kernel_ss(
                    black_box(spec_re.as_ptr()),
                    black_box(spec_im.as_ptr()),
                    black_box(n_frames),
                    black_box(n_bins),
                    black_box(row_k_start.as_ptr()),
                    black_box(row_offset.as_ptr()),
                    black_box(row_len.as_ptr()),
                    black_box(n_mels),
                    black_box(weights.as_ptr()),
                    black_box(n_weights),
                    black_box(mag_scale),
                    black_box(clip_val),
                    black_box(drc_c),
                    black_box(out_mel.as_mut_ptr()),
                );
                (out_mel[0].to_bits() as u64) ^ (rc as u64)
            },
            par_ss,
        );
        out.push(format_entry("melos_mel_drc", workload, "clang_single_shot_o3", &tr_ss));

        out_mel.fill(0.0);
        let rc_sw = unsafe {
            ffi_swarm::melos_mel_drc_kernel(
                spec_re.as_ptr(),
                spec_im.as_ptr(),
                n_frames,
                n_bins,
                row_k_start.as_ptr(),
                row_offset.as_ptr(),
                row_len.as_ptr(),
                n_mels,
                weights.as_ptr(),
                n_weights,
                mag_scale,
                clip_val,
                drc_c,
                out_mel.as_mut_ptr(),
            )
        };
        assert_eq!(rc_sw, 0);
        // 4-thread concurrent Rust FFI reentrancy gate (catches static s_mag_tile races immediately!)
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for tid in 0..4usize {
                let re_ref = &spec_re;
                let im_ref = &spec_im;
                let rks_ref = &row_k_start;
                let rof_ref = &row_offset;
                let rln_ref = &row_len;
                let w_ref = &weights;
                handles.push(s.spawn(move || {
                    let ms = [0.5_f32, 8.0_f32, 32.0_f32, 128.0_f32][tid];
                    let mut ref_out = vec![0.0_f32; (n_mels * n_frames) as usize];
                    assert_eq!(
                        rust_melos_mel_drc(
                            re_ref,
                            im_ref,
                            n_frames as usize,
                            n_bins as usize,
                            rks_ref,
                            rof_ref,
                            rln_ref,
                            n_mels as usize,
                            w_ref,
                            ms,
                            clip_val,
                            drc_c,
                            &mut ref_out,
                        ),
                        0
                    );
                    let mut t_out = vec![0.0_f32; (n_mels * n_frames) as usize];
                    for _ in 0..6 {
                        let trc = unsafe {
                            ffi_swarm::melos_mel_drc_kernel(
                                re_ref.as_ptr(),
                                im_ref.as_ptr(),
                                n_frames,
                                n_bins,
                                rks_ref.as_ptr(),
                                rof_ref.as_ptr(),
                                rln_ref.as_ptr(),
                                n_mels,
                                w_ref.as_ptr(),
                                n_weights,
                                ms,
                                clip_val,
                                drc_c,
                                t_out.as_mut_ptr(),
                            )
                        };
                        assert_eq!(trc, 0);
                        let p = compute_parity_f32_slices(&ref_out, &t_out);
                        assert!(
                            p.all_finite && p.max_abs_err < 2e-4,
                            "Mel DRC FFI 4-thread race detected on T{tid}: max_abs_err={}",
                            p.max_abs_err
                        );
                    }
                }));
            }
            for h in handles {
                h.join().expect("Mel DRC FFI concurrent thread panicked");
            }
        });
        let par_sw = compute_parity_f32_slices(&exp_mel, &out_mel);
        let tr_sw = measure_fn(
            || unsafe {
                let rc = ffi_swarm::melos_mel_drc_kernel(
                    black_box(spec_re.as_ptr()),
                    black_box(spec_im.as_ptr()),
                    black_box(n_frames),
                    black_box(n_bins),
                    black_box(row_k_start.as_ptr()),
                    black_box(row_offset.as_ptr()),
                    black_box(row_len.as_ptr()),
                    black_box(n_mels),
                    black_box(weights.as_ptr()),
                    black_box(n_weights),
                    black_box(mag_scale),
                    black_box(clip_val),
                    black_box(drc_c),
                    black_box(out_mel.as_mut_ptr()),
                );
                (out_mel[0].to_bits() as u64) ^ (rc as u64)
            },
            par_sw,
        );
        out.push(format_entry("melos_mel_drc", workload, "ivaldi_swarm_ffi", &tr_sw));
    }
    let _ = (n_weights, run_ffi);
}

fn run_akima_file(path: &Path, workload: &str, tier_label: &str, run_ffi: bool, out: &mut Vec<String>) {
    let raw = fs::read(path).expect("read akima payload");
    let mut r = BinReader::new(&raw);
    let n_knots = r.read_i32();
    let n_query = r.read_i32();
    let x = r.read_vec_f64();
    let y = r.read_vec_f64();
    let xq = r.read_vec_f64();
    let exp_midi = r.read_vec_f64();
    let exp_f0 = r.read_vec_f32();

    let mut out_midi = vec![0.0_f64; n_query as usize];
    let mut out_f0 = vec![0.0_f32; n_query as usize];
    let rc0 = rust_melos_akima_pitch(&x, &y, &xq, &mut out_midi, &mut out_f0);
    assert_eq!(rc0, 0);
    let p_m = compute_parity_f64_slices(&exp_midi, &out_midi);
    let p_f = compute_parity_f32_slices(&exp_f0, &out_f0);
    let par_rs = ParityMetrics {
        all_finite: p_m.all_finite && p_f.all_finite,
        max_abs_err: p_m.max_abs_err.max(p_f.max_abs_err),
        rmse: p_m.rmse.max(p_f.rmse),
        pearson_corr: p_m.pearson_corr.min(p_f.pearson_corr),
    };
    let tr_rs = measure_fn(
        || {
            let rc = rust_melos_akima_pitch(
                black_box(&x),
                black_box(&y),
                black_box(&xq),
                black_box(&mut out_midi),
                black_box(&mut out_f0),
            );
            out_midi[0].to_bits() ^ (out_f0[0].to_bits() as u64) ^ (rc as u64)
        },
        par_rs,
    );
    out.push(format_entry("melos_akima_pitch", workload, tier_label, &tr_rs));

    #[cfg(ivaldi_ffi_linked)]
    if run_ffi {
        out_midi.fill(0.0);
        out_f0.fill(0.0);
        let rc_ss = unsafe {
            melos_akima_pitch_kernel_ss(
                x.as_ptr(),
                y.as_ptr(),
                n_knots,
                xq.as_ptr(),
                n_query,
                out_midi.as_mut_ptr(),
                out_f0.as_mut_ptr(),
            )
        };
        assert_eq!(rc_ss, 0);
        let pm = compute_parity_f64_slices(&exp_midi, &out_midi);
        let pf = compute_parity_f32_slices(&exp_f0, &out_f0);
        let par_ss = ParityMetrics {
            all_finite: pm.all_finite && pf.all_finite,
            max_abs_err: pm.max_abs_err.max(pf.max_abs_err),
            rmse: pm.rmse.max(pf.rmse),
            pearson_corr: pm.pearson_corr.min(pf.pearson_corr),
        };
        let tr_ss = measure_fn(
            || unsafe {
                let rc = melos_akima_pitch_kernel_ss(
                    black_box(x.as_ptr()),
                    black_box(y.as_ptr()),
                    black_box(n_knots),
                    black_box(xq.as_ptr()),
                    black_box(n_query),
                    black_box(out_midi.as_mut_ptr()),
                    black_box(out_f0.as_mut_ptr()),
                );
                out_midi[0].to_bits() ^ (out_f0[0].to_bits() as u64) ^ (rc as u64)
            },
            par_ss,
        );
        out.push(format_entry(
            "melos_akima_pitch",
            workload,
            "clang_single_shot_o3",
            &tr_ss,
        ));

        out_midi.fill(0.0);
        out_f0.fill(0.0);
        let rc_sw = unsafe {
            ffi_swarm::melos_akima_pitch_kernel(
                x.as_ptr(),
                y.as_ptr(),
                n_knots,
                xq.as_ptr(),
                n_query,
                out_midi.as_mut_ptr(),
                out_f0.as_mut_ptr(),
            )
        };
        assert_eq!(rc_sw, 0);
        // 4-thread concurrent Rust FFI reentrancy gate
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for tid in 0..4usize {
                let x_ref = &x;
                let y_ref = &y;
                let xq_ref = &xq;
                handles.push(s.spawn(move || {
                    let shift = (tid as f64) * 3.0;
                    let y_shifted: Vec<f64> = y_ref.iter().map(|&v| v + shift).collect();
                    let mut ref_m = vec![0.0_f64; n_query as usize];
                    let mut ref_f = vec![0.0_f32; n_query as usize];
                    assert_eq!(rust_melos_akima_pitch(x_ref, &y_shifted, xq_ref, &mut ref_m, &mut ref_f), 0);
                    let mut tm = vec![0.0_f64; n_query as usize];
                    let mut tf = vec![0.0_f32; n_query as usize];
                    for _ in 0..6 {
                        let trc = unsafe {
                            ffi_swarm::melos_akima_pitch_kernel(
                                x_ref.as_ptr(),
                                y_shifted.as_ptr(),
                                n_knots,
                                xq_ref.as_ptr(),
                                n_query,
                                tm.as_mut_ptr(),
                                tf.as_mut_ptr(),
                            )
                        };
                        assert_eq!(trc, 0);
                        let pm_t = compute_parity_f64_slices(&ref_m, &tm);
                        let pf_t = compute_parity_f32_slices(&ref_f, &tf);
                        assert!(
                            pm_t.all_finite && pf_t.all_finite && pm_t.max_abs_err < 1e-9 && pf_t.max_abs_err < 1e-3,
                            "Akima FFI 4-thread race detected on T{tid}"
                        );
                    }
                }));
            }
            for h in handles {
                h.join().expect("Akima FFI concurrent thread panicked");
            }
        });
        let pm2 = compute_parity_f64_slices(&exp_midi, &out_midi);
        let pf2 = compute_parity_f32_slices(&exp_f0, &out_f0);
        let par_sw = ParityMetrics {
            all_finite: pm2.all_finite && pf2.all_finite,
            max_abs_err: pm2.max_abs_err.max(pf2.max_abs_err),
            rmse: pm2.rmse.max(pf2.rmse),
            pearson_corr: pm2.pearson_corr.min(pf2.pearson_corr),
        };
        let tr_sw = measure_fn(
            || unsafe {
                let rc = ffi_swarm::melos_akima_pitch_kernel(
                    black_box(x.as_ptr()),
                    black_box(y.as_ptr()),
                    black_box(n_knots),
                    black_box(xq.as_ptr()),
                    black_box(n_query),
                    black_box(out_midi.as_mut_ptr()),
                    black_box(out_f0.as_mut_ptr()),
                );
                out_midi[0].to_bits() ^ (out_f0[0].to_bits() as u64) ^ (rc as u64)
            },
            par_sw,
        );
        out.push(format_entry("melos_akima_pitch", workload, "ivaldi_swarm_ffi", &tr_sw));
    }
    let _ = (n_knots, run_ffi);
}

fn run_growl_file(path: &Path, workload: &str, tier_label: &str, run_ffi: bool, out: &mut Vec<String>) {
    let raw = fs::read(path).expect("read growl payload");
    let mut r = BinReader::new(&raw);
    let n = r.read_i32();
    let sample_rate = r.read_i32();
    let lfo_freq = r.read_f64();
    let strength = r.read_f64();
    let audio = r.read_vec_f32();
    let hp4_v = r.read_vec_f64();
    let hp2_v = r.read_vec_f64();
    let exp_audio = r.read_vec_f32();

    let mut hp4 = [0.0_f64; 12];
    hp4.copy_from_slice(&hp4_v);
    let mut hp2 = [0.0_f64; 6];
    hp2.copy_from_slice(&hp2_v);

    let mut out_audio = vec![0.0_f32; n as usize];
    let rc0 = rust_melos_growl_wave_mod(
        &audio,
        sample_rate as u32,
        lfo_freq,
        strength,
        &hp4,
        &hp2,
        &mut out_audio,
    );
    assert_eq!(rc0, 0);
    let par_rs = compute_parity_f32_slices(&exp_audio, &out_audio);
    let tr_rs = measure_fn(
        || {
            let rc = rust_melos_growl_wave_mod(
                black_box(&audio),
                black_box(sample_rate as u32),
                black_box(lfo_freq),
                black_box(strength),
                black_box(&hp4),
                black_box(&hp2),
                black_box(&mut out_audio),
            );
            (out_audio[0].to_bits() as u64) ^ (rc as u64)
        },
        par_rs,
    );
    out.push(format_entry("melos_growl_wave_mod", workload, tier_label, &tr_rs));

    #[cfg(ivaldi_ffi_linked)]
    if run_ffi {
        out_audio.fill(0.0);
        let rc_ss = unsafe {
            melos_growl_wave_mod_kernel_ss(
                audio.as_ptr(),
                n,
                sample_rate,
                lfo_freq,
                strength,
                hp4.as_ptr(),
                hp2.as_ptr(),
                out_audio.as_mut_ptr(),
            )
        };
        assert_eq!(rc_ss, 0);
        let par_ss = compute_parity_f32_slices(&exp_audio, &out_audio);
        let tr_ss = measure_fn(
            || unsafe {
                let rc = melos_growl_wave_mod_kernel_ss(
                    black_box(audio.as_ptr()),
                    black_box(n),
                    black_box(sample_rate),
                    black_box(lfo_freq),
                    black_box(strength),
                    black_box(hp4.as_ptr()),
                    black_box(hp2.as_ptr()),
                    black_box(out_audio.as_mut_ptr()),
                );
                (out_audio[0].to_bits() as u64) ^ (rc as u64)
            },
            par_ss,
        );
        out.push(format_entry(
            "melos_growl_wave_mod",
            workload,
            "clang_single_shot_o3",
            &tr_ss,
        ));

        out_audio.fill(0.0);
        let rc_sw = unsafe {
            ffi_swarm::melos_growl_wave_mod_kernel(
                audio.as_ptr(),
                n,
                sample_rate,
                lfo_freq,
                strength,
                hp4.as_ptr(),
                hp2.as_ptr(),
                out_audio.as_mut_ptr(),
            )
        };
        assert_eq!(rc_sw, 0);
        // 4-thread concurrent Rust FFI reentrancy gate (catches static g_band_static & realloc UAF!)
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for tid in 0..4usize {
                let audio_ref = &audio;
                let hp4_ref = &hp4;
                let hp2_ref = &hp2;
                handles.push(s.spawn(move || {
                    let st = [0.25_f64, 0.65_f64, 1.15_f64, 1.75_f64][tid];
                    let mut ref_out = vec![0.0_f32; n as usize];
                    assert_eq!(
                        rust_melos_growl_wave_mod(
                            audio_ref,
                            sample_rate as u32,
                            lfo_freq,
                            st,
                            hp4_ref,
                            hp2_ref,
                            &mut ref_out,
                        ),
                        0
                    );
                    let mut t_out = vec![0.0_f32; n as usize];
                    for _ in 0..6 {
                        let trc = unsafe {
                            ffi_swarm::melos_growl_wave_mod_kernel(
                                audio_ref.as_ptr(),
                                n,
                                sample_rate,
                                lfo_freq,
                                st,
                                hp4_ref.as_ptr(),
                                hp2_ref.as_ptr(),
                                t_out.as_mut_ptr(),
                            )
                        };
                        assert_eq!(trc, 0);
                        let p = compute_parity_f32_slices(&ref_out, &t_out);
                        assert!(
                            p.all_finite && p.max_abs_err < 1e-4,
                            "Growl FFI 4-thread race detected on T{tid}: max_abs_err={}",
                            p.max_abs_err
                        );
                    }
                }));
            }
            for h in handles {
                h.join().expect("Growl FFI concurrent thread panicked");
            }
        });
        let par_sw = compute_parity_f32_slices(&exp_audio, &out_audio);
        let tr_sw = measure_fn(
            || unsafe {
                let rc = ffi_swarm::melos_growl_wave_mod_kernel(
                    black_box(audio.as_ptr()),
                    black_box(n),
                    black_box(sample_rate),
                    black_box(lfo_freq),
                    black_box(strength),
                    black_box(hp4.as_ptr()),
                    black_box(hp2.as_ptr()),
                    black_box(out_audio.as_mut_ptr()),
                );
                (out_audio[0].to_bits() as u64) ^ (rc as u64)
            },
            par_sw,
        );
        out.push(format_entry(
            "melos_growl_wave_mod",
            workload,
            "ivaldi_swarm_ffi",
            &tr_sw,
        ));
    }
    let _ = run_ffi;
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: melos_multi_compile <payload_dir> <rust_melos_default|rust_native_and_ffi>");
        std::process::exit(1);
    }
    let pdir = PathBuf::from(&args[1]);
    let mode = args[2].as_str();
    let (tier_label, run_ffi) = match mode {
        "rust_melos_default" => ("rust_melos_default", false),
        "rust_native_and_ffi" => ("rust_native_cpu", true),
        other => panic!("Unknown mode: {other}"),
    };

    let mut entries = Vec::new();
    for wl in ["primary", "scale"] {
        run_lufs_file(
            &pdir.join(format!("melos_lufs_kweight_{wl}.bin")),
            wl,
            tier_label,
            run_ffi,
            &mut entries,
        );
        run_polyphase_file(
            &pdir.join(format!("melos_polyphase_resample_{wl}.bin")),
            wl,
            tier_label,
            run_ffi,
            &mut entries,
        );
        run_mel_file(
            &pdir.join(format!("melos_mel_drc_{wl}.bin")),
            wl,
            tier_label,
            run_ffi,
            &mut entries,
        );
        run_akima_file(
            &pdir.join(format!("melos_akima_pitch_{wl}.bin")),
            wl,
            tier_label,
            run_ffi,
            &mut entries,
        );
        run_growl_file(
            &pdir.join(format!("melos_growl_wave_mod_{wl}.bin")),
            wl,
            tier_label,
            run_ffi,
            &mut entries,
        );
    }

    println!("[{}]", entries.join(",\n"));
}
