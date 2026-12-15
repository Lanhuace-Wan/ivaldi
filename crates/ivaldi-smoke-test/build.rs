use std::path::PathBuf;

fn main() {
    let bundles_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("bundles")
        .join("melos_portable");

    let locks: Vec<PathBuf> = [
        "melos_lufs_kweight",
        "melos_polyphase_resample",
        "melos_mel_drc",
        "melos_akima_pitch",
        "melos_growl_wave_mod",
    ]
    .iter()
    .map(|k| bundles_root.join(k).join("ivaldi.lock.json"))
    .collect();

    let lock_refs: Vec<&std::path::Path> = locks.iter().map(|p| p.as_path()).collect();
    ivaldi_build::build_lock_bundles(&lock_refs, &ivaldi_build::BuildOptions::default())
        .expect("ivaldi-build failed to compile Melos portable lockfile bundles");
}
