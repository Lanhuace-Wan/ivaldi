//! Live end-to-end Rust FFI static linking & runtime multi-ISA execution tests across all 5 Melos kernels.

include!(concat!(env!("OUT_DIR"), "/melos_lufs_kweight_kernel_ffi.rs"));
include!(concat!(env!("OUT_DIR"), "/melos_polyphase_fir_kernel_ffi.rs"));
include!(concat!(env!("OUT_DIR"), "/melos_mel_drc_kernel_ffi.rs"));
include!(concat!(env!("OUT_DIR"), "/melos_akima_pitch_kernel_ffi.rs"));
include!(concat!(env!("OUT_DIR"), "/melos_growl_wave_mod_kernel_ffi.rs"));

#[cfg(test)]
mod tests {
    use super::*;

    fn host_supported_tiers(max_level: i32) -> Vec<i32> {
        let mut tiers = vec![1];
        if max_level >= 3 {
            tiers.push(3);
        }
        if max_level >= 4 {
            tiers.push(4);
        }
        tiers
    }

    #[test]
    fn akima_pitch_links_executes_and_matches_across_all_host_tiers() {
        let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = [60.0_f64, 62.0, 65.0, 67.0, 69.0];
        let xq = [-0.5_f64, 0.0, 0.5, 1.5, 2.5, 3.5, 4.0, 4.5];
        let mut out_midi_auto = vec![0.0_f64; xq.len()];
        let mut out_f0_auto = vec![0.0_f32; xq.len()];

        let max_lvl = unsafe { melos_akima_pitch_kernel_ivaldi_tier_level() };
        assert!(max_lvl >= 1);
        if !cfg!(target_arch = "x86_64") {
            assert_eq!(max_lvl, 1);
        }

        let rc = unsafe {
            melos_akima_pitch_kernel(
                x.as_ptr(),
                y.as_ptr(),
                x.len() as i32,
                xq.as_ptr(),
                xq.len() as i32,
                out_midi_auto.as_mut_ptr(),
                out_f0_auto.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        // At xq=4.0 (clamped) -> MIDI 69.0 -> A4 = 440.0 Hz
        assert!((out_midi_auto[6] - 69.0).abs() < 1e-9);
        assert!((out_f0_auto[6] - 440.0).abs() < 1e-2);
        // Clamped endpoints match boundaries
        assert!((out_midi_auto[0] - 60.0).abs() < 1e-9);
        assert!((out_midi_auto[7] - 69.0).abs() < 1e-9);

        for tier in host_supported_tiers(max_lvl) {
            let mut m = vec![0.0_f64; xq.len()];
            let mut f = vec![0.0_f32; xq.len()];
            let r = unsafe {
                melos_akima_pitch_kernel_ivaldi_call_tier(
                    tier,
                    x.as_ptr(),
                    y.as_ptr(),
                    x.len() as i32,
                    xq.as_ptr(),
                    xq.len() as i32,
                    m.as_mut_ptr(),
                    f.as_mut_ptr(),
                )
            };
            assert_eq!(r, 0, "tier {tier} failed");
            for i in 0..xq.len() {
                assert!((m[i] - out_midi_auto[i]).abs() < 1e-7);
                assert!((f[i] - out_f0_auto[i]).abs() < 1e-2);
            }
        }

        // Unsupported higher tier must safely return -2 (never SIGILL)
        let r_un = unsafe {
            melos_akima_pitch_kernel_ivaldi_call_tier(
                max_lvl + 1,
                x.as_ptr(),
                y.as_ptr(),
                x.len() as i32,
                xq.as_ptr(),
                xq.len() as i32,
                out_midi_auto.as_mut_ptr(),
                out_f0_auto.as_mut_ptr(),
            )
        };
        assert_eq!(r_un, -2);
    }

    #[test]
    fn lufs_kweight_links_and_measures_sine_wave_accurately() {
        let sr = 44_100usize;
        let n = sr; // 1 second 1 kHz sine at -20 dBFS
        let amp = 10.0_f32.powf(-20.0 / 20.0) * std::f32::consts::SQRT_2;
        let audio: Vec<f32> = (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        let sos: [f64; 12] = [
            1.5308412300498355,
            -2.6509799951536985,
            1.1690790799210682,
            1.0,
            -1.6636551132560204,
            0.7125954280732254,
            1.0,
            -2.0,
            1.0,
            1.0,
            -1.9891696736297957,
            0.9891990357870394,
        ];
        let mut lufs = 0.0_f64;
        let mut gated = 0_i32;
        let rc = unsafe {
            melos_lufs_kweight_kernel(
                audio.as_ptr(),
                n as i32,
                sos.as_ptr(),
                17_640,
                4_410,
                &mut lufs,
                &mut gated,
            )
        };
        assert_eq!(rc, 0);
        assert!(gated > 0);
        // 1 kHz sine at -20 dBFS RMS measures ~ -20.69 LUFS after K-weighting
        assert!(lufs > -22.0 && lufs < -19.0, "unexpected lufs={lufs}");
    }

    #[test]
    fn polyphase_mel_drc_and_growl_all_link_and_execute_cleanly() {
        // 1. Polyphase FIR identity-like 2x downsample test
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
        let branches = [0.25_f32, 0.5, 0.25];
        let mut y = vec![0.0_f32; 32];
        let rc_p = unsafe {
            melos_polyphase_fir_kernel(
                x.as_ptr(),
                x.len() as i32,
                branches.as_ptr(),
                1,
                2,
                3,
                1,
                y.len() as i32,
                y.as_mut_ptr(),
            )
        };
        assert_eq!(rc_p, 0);
        assert!(y.iter().all(|v| v.is_finite()));

        // 2. Mel DRC smoke test
        let spec_re = [0.5_f32; 4 * 8];
        let spec_im = [0.0_f32; 4 * 8];
        let row_k_start = [0_i32, 4];
        let row_offset = [0_i32, 4];
        let row_len = [4_i32, 4];
        let weights = [0.25_f32; 8];
        let mut out_mel = vec![0.0_f32; 2 * 4];
        let rc_m = unsafe {
            melos_mel_drc_kernel(
                spec_re.as_ptr(),
                spec_im.as_ptr(),
                4,
                8,
                row_k_start.as_ptr(),
                row_offset.as_ptr(),
                row_len.as_ptr(),
                2,
                weights.as_ptr(),
                weights.len() as i32,
                1.0,
                1e-9,
                1.0,
                out_mel.as_mut_ptr(),
            )
        };
        assert_eq!(rc_m, 0);
        // lin = 4 * 0.25 * 0.5 = 0.5 -> ln(0.5) ~= -0.693147
        for &v in &out_mel {
            assert!((v - 0.5_f32.ln()).abs() < 1e-4, "got {v}");
        }

        // 3. Growl wave modulation smoke test
        let audio: Vec<f32> = (0..512).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect();
        let hp4_sos: [f64; 12] = [
            0.96, -1.92, 0.96, 1.0, -1.91, 0.92, 1.0, -2.0, 1.0, 1.0, -1.96, 0.965,
        ];
        let hp2_sos: [f64; 6] = [0.998, -1.996, 0.998, 1.0, -1.996, 0.996];
        let mut out_g = vec![0.0_f32; audio.len()];
        let rc_g = unsafe {
            melos_growl_wave_mod_kernel(
                audio.as_ptr(),
                audio.len() as i32,
                44_100,
                80.0,
                0.5,
                hp4_sos.as_ptr(),
                hp2_sos.as_ptr(),
                out_g.as_mut_ptr(),
            )
        };
        assert_eq!(rc_g, 0);
        assert!(out_g.iter().all(|v| v.is_finite()));
    }
}
