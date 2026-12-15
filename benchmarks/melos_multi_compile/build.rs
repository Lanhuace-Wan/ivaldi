use std::env;
use std::path::PathBuf;

const SYMBOLS: &[&str] = &[
    "melos_lufs_kweight_kernel",
    "melos_polyphase_fir_kernel",
    "melos_mel_drc_kernel",
    "melos_akima_pitch_kernel",
    "melos_growl_wave_mod_kernel",
];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(ivaldi_ffi_linked)");
    println!("cargo:rerun-if-env-changed=IVALDI_LINK_DIR");

    if let Ok(dir) = env::var("IVALDI_LINK_DIR") {
        let p = PathBuf::from(&dir);
        if p.is_dir() {
            println!("cargo:rustc-link-search=native={}", p.display());
            for sym in SYMBOLS {
                println!("cargo:rustc-link-lib=static={sym}");
                println!("cargo:rustc-link-lib=static={sym}_ss");
            }
            println!("cargo:rustc-cfg=ivaldi_ffi_linked");
        }
    }
}
