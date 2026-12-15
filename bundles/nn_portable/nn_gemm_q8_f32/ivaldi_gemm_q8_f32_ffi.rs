// Auto-generated Rust FFI binding for Ivaldi portable multi-ISA kernel `ivaldi_gemm_q8_f32`.
// Link statically via build.rs: `println!("cargo:rustc-link-lib=static=ivaldi_gemm_q8_f32");`

#[allow(dead_code)]
extern "C" {
    /// Invoke verified Ivaldi kernel `ivaldi_gemm_q8_f32` via cross-device runtime ISA dispatch
    /// (returns 0 on success, -1 on DEOPT guard).
    ///
    /// Input accuracy domain preconditions (memory safety holds across all inputs):
    /// - Buffer `a_q` (i8[M * K]): elements in `[-127, 127]`
    /// - Buffer `a_scale` (f32[M]): elements in `[0.001, 0.1]`
    /// - Buffer `b_q` (i8[N * K]): elements in `[-127, 127]`
    /// - Buffer `b_scale` (f32[N]): elements in `[0.001, 0.1]`
    /// - Buffer `out` (f32[M * out_stride]): elements in `[-1.0, 1.0]`
    pub fn ivaldi_gemm_q8_f32(
        a_q: *const i8,
        a_scale: *const f32,
        b_q: *const i8,
        b_scale: *const f32,
        out: *mut f32,
        M: i32,
        N: i32,
        K: i32,
        out_stride: i32,
    ) -> i32;

    /// Query active ISA tier on current CPU (`1` = generic, `3` = x86-64-v3 AVX2+FMA, `4` = x86-64-v4 AVX-512).
    pub fn ivaldi_gemm_q8_f32_ivaldi_tier_level() -> i32;

    /// Deterministically invoke a specific compiled ISA tier (`1`, `3`, or `4`); returns `-2` if unsupported.
    pub fn ivaldi_gemm_q8_f32_ivaldi_call_tier(
        tier_level: i32,
        a_q: *const i8,
        a_scale: *const f32,
        b_q: *const i8,
        b_scale: *const f32,
        out: *mut f32,
        M: i32,
        N: i32,
        K: i32,
        out_stride: i32,
    ) -> i32;
}
