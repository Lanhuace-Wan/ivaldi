use std::fs;
use std::path::{Path, PathBuf};

use ivaldi_build::lockfile::{load_and_verify_lock_bundle, render_portable_dispatch_c};
use ivaldi_build::sha256::{normalize_lf, sha256_hex};
use ivaldi_build::toolchain::{flags_for_tier, tier_applicable_to_arch, CompilerKind, TargetInfo};
use ivaldi_build::{build_lock_bundle, BuildOptions};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ivaldi_build_test_{}_{}",
        label,
        std::process::id()
    ));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn builds_all_5_melos_portable_bundles_reproducibly_and_with_sha_pin() {
    let bundles_root = repo_root().join("bundles").join("melos_portable");
    let kernels = [
        "melos_lufs_kweight",
        "melos_polyphase_resample",
        "melos_mel_drc",
        "melos_akima_pitch",
        "melos_growl_wave_mod",
    ];
    let out_a = temp_dir("all5_a");
    let out_b = temp_dir("all5_b");

    for k in kernels {
        let lock_p = bundles_root.join(k).join("ivaldi.lock.json");
        assert!(lock_p.is_file(), "missing lockfile {}", lock_p.display());

        let expected_lock_sha = sha256_hex(&normalize_lf(&fs::read(&lock_p).unwrap()));

        let res_a = build_lock_bundle(
            &lock_p,
            BuildOptions {
                expected_lock_sha256: Some(expected_lock_sha.clone()),
                out_dir: Some(out_a.clone()),
                target: None,
                emit_cargo_directives: false,
            },
        )
        .unwrap_or_else(|e| panic!("build_lock_bundle failed for {k}: {e}"));

        let res_b = build_lock_bundle(
            &lock_p,
            BuildOptions {
                expected_lock_sha256: Some(expected_lock_sha),
                out_dir: Some(out_b.clone()),
                target: None,
                emit_cargo_directives: false,
            },
        )
        .unwrap_or_else(|e| panic!("second build_lock_bundle failed for {k}: {e}"));

        assert!(res_a.static_lib.is_file());
        assert!(res_a.ffi_rs_out.as_ref().unwrap().is_file());
        assert_eq!(
            res_a.archive_sha256, res_b.archive_sha256,
            "archive for {k} must be deterministic across back-to-back builds"
        );
        if cfg!(target_arch = "x86_64") {
            assert_eq!(res_a.compiled_tiers, vec!["generic", "x86-64-v3", "x86-64-v4"]);
        } else {
            assert_eq!(res_a.compiled_tiers, vec!["generic"]);
        }
    }

    let _ = fs::remove_dir_all(&out_a);
    let _ = fs::remove_dir_all(&out_b);
}

#[test]
fn rejects_tampered_source_wrong_pin_traversal_and_duplicate_tiers() {
    let src_bundle = repo_root()
        .join("bundles")
        .join("melos_portable")
        .join("melos_akima_pitch");
    let work = temp_dir("tamper");
    let copy_dir = work.join("bundle");
    fs::create_dir_all(copy_dir.join("sources")).unwrap();
    for entry in fs::read_dir(&src_bundle).unwrap() {
        let e = entry.unwrap();
        if e.file_type().unwrap().is_file() {
            fs::copy(e.path(), copy_dir.join(e.file_name())).unwrap();
        }
    }
    for entry in fs::read_dir(src_bundle.join("sources")).unwrap() {
        let e = entry.unwrap();
        if e.file_type().unwrap().is_file() {
            fs::copy(e.path(), copy_dir.join("sources").join(e.file_name())).unwrap();
        }
    }
    let lock_p = copy_dir.join("ivaldi.lock.json");

    // 1. Empty or invalid SHA-256 lockfile pin fails closed
    assert!(load_and_verify_lock_bundle(&lock_p, Some("")).is_err());
    assert!(load_and_verify_lock_bundle(&lock_p, Some(&"0".repeat(64))).is_err());

    // 2. CRLF conversion of locked source MUST still verify (Windows core.autocrlf=true immunity)
    let gen_src = copy_dir
        .join("sources")
        .join("melos_akima_pitch_kernel_generic.c");
    let orig_bytes = fs::read(&gen_src).unwrap();
    let crlf_bytes: Vec<u8> = normalize_lf(&orig_bytes)
        .into_iter()
        .flat_map(|b| if b == b'\n' { vec![b'\r', b'\n'] } else { vec![b] })
        .collect();
    fs::write(&gen_src, &crlf_bytes).unwrap();
    assert!(load_and_verify_lock_bundle(&lock_p, None).is_ok());

    // 3. Single-byte content tamper MUST fail SHA-256 verification
    let mut tampered = orig_bytes.clone();
    tampered.extend_from_slice(b"\n/* tamper */\n");
    fs::write(&gen_src, &tampered).unwrap();
    let err = load_and_verify_lock_bundle(&lock_p, None).unwrap_err();
    assert!(err.contains("tamper/mismatch"), "unexpected error: {err}");
    fs::write(&gen_src, &orig_bytes).unwrap();

    // 4. Path traversal (`../escape.c`) MUST be blocked
    let lock_txt = fs::read_to_string(&lock_p).unwrap();
    let trav_txt = lock_txt.replace(
        "sources/melos_akima_pitch_kernel_generic.c",
        "../outside_escape.c",
    );
    let trav_lock = copy_dir.join("trav.lock.json");
    fs::write(&trav_lock, &trav_txt).unwrap();
    let err_t = load_and_verify_lock_bundle(&trav_lock, None).unwrap_err();
    assert!(err_t.contains("traversal"), "unexpected error: {err_t}");

    // 5. Duplicate tier entry MUST be rejected
    let dup_txt = lock_txt.replace(
        "\"tier\": \"x86-64-v3\"",
        "\"tier\": \"generic\"",
    );
    let dup_lock = copy_dir.join("dup.lock.json");
    fs::write(&dup_lock, &dup_txt).unwrap();
    let err_d = load_and_verify_lock_bundle(&dup_lock, None).unwrap_err();
    assert!(err_d.contains("duplicate tier"), "unexpected error: {err_d}");

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cross_arch_dispatch_and_flags_strip_x86_symbols_and_flags_for_aarch64_and_macos() {
    let lock_p = repo_root()
        .join("bundles")
        .join("melos_portable")
        .join("melos_akima_pitch")
        .join("ivaldi.lock.json");
    let bundle = load_and_verify_lock_bundle(&lock_p, None).unwrap();

    // On aarch64, ONLY `generic` is selected -> dispatcher must NEVER reference v3/v4 symbols!
    let arm_tiers: Vec<_> = bundle
        .tiers
        .iter()
        .filter(|t| tier_applicable_to_arch(&t.tier, "aarch64"))
        .collect();
    assert_eq!(arm_tiers.len(), 1);
    assert_eq!(arm_tiers[0].tier, "generic");

    let disp_arm = render_portable_dispatch_c(&bundle.symbol_name, &bundle.params, &arm_tiers).unwrap();
    assert!(!disp_arm.contains("_ivaldi_x86_64_v3"));
    assert!(!disp_arm.contains("_ivaldi_x86_64_v4"));
    assert!(disp_arm.contains("_ivaldi_generic"));
    assert!(!disp_arm.contains("cpuid"));

    // Verify flags across macOS ARM64, Linux ARM64, and Windows MSVC
    let macos_arm = TargetInfo {
        triple: "aarch64-apple-darwin".to_string(),
        arch: "aarch64".to_string(),
        os: "macos".to_string(),
        env: String::new(),
    };
    let fl_mac = flags_for_tier("generic", "fma_fast", &[], &macos_arm, CompilerKind::Clang).unwrap();
    assert!(fl_mac.contains(&"-fPIC".to_string()));
    assert!(!fl_mac.iter().any(|f| f.contains("avx") || f == "-mfma"));
    assert!(!fl_mac.contains(&"-march=armv8-a".to_string()));

    let linux_arm = TargetInfo {
        triple: "aarch64-unknown-linux-gnu".to_string(),
        arch: "aarch64".to_string(),
        os: "linux".to_string(),
        env: "gnu".to_string(),
    };
    let fl_lin = flags_for_tier("generic", "fma_fast", &[], &linux_arm, CompilerKind::Clang).unwrap();
    assert!(fl_lin.contains(&"-march=armv8-a".to_string()));
    assert!(fl_lin.contains(&"-fPIC".to_string()));

    let win_msvc = TargetInfo {
        triple: "x86_64-pc-windows-msvc".to_string(),
        arch: "x86_64".to_string(),
        os: "windows".to_string(),
        env: "msvc".to_string(),
    };
    assert_eq!(win_msvc.archive_filename("foo"), "foo.lib");
    let fl_msvc = flags_for_tier("x86-64-v3", "fma_fast", &[], &win_msvc, CompilerKind::Clang).unwrap();
    assert!(fl_msvc.contains(&"--target=x86_64-pc-windows-msvc".to_string()));
    assert!(fl_msvc.contains(&"-march=x86-64-v3".to_string()));
    assert!(!fl_msvc.contains(&"-fPIC".to_string()));
}

#[test]
fn verifies_header_and_ffi_paths_exist_for_all_bundles() {
    let bundles_root = repo_root().join("bundles").join("melos_portable");
    for k in [
        "melos_lufs_kweight",
        "melos_polyphase_resample",
        "melos_mel_drc",
        "melos_akima_pitch",
        "melos_growl_wave_mod",
    ] {
        let lp = bundles_root.join(k).join("ivaldi.lock.json");
        let b = load_and_verify_lock_bundle(Path::new(&lp), None).unwrap();
        assert!(b.rust_ffi_path.unwrap().is_file());
        assert!(b.header_path.unwrap().is_file());
    }
}
