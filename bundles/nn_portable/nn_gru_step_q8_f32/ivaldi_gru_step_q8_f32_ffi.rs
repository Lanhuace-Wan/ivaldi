// Auto-generated Rust FFI binding for Ivaldi portable multi-ISA kernel `ivaldi_gru_step_q8_f32`.
// Link statically via build.rs: `println!("cargo:rustc-link-lib=static=ivaldi_gru_step_q8_f32");`

#[allow(dead_code)]
extern "C" {
    /// Invoke verified Ivaldi kernel `ivaldi_gru_step_q8_f32` via cross-device runtime ISA dispatch
    /// (returns 0 on success, -1 on DEOPT guard).
    ///
    /// Input accuracy domain preconditions (memory safety holds across all inputs):
    /// - Buffer `x_proj` (f32[3 * H]): elements in `[-2.0, 2.0]`
    /// - Buffer `h_prev` (f32[H]): elements in `[-1.0, 1.0]`
    /// - Buffer `r_q` (i8[3 * H * H]): elements in `[-127, 127]`
    /// - Buffer `r_scale` (f32[3 * H]): elements in `[0.001, 0.05]`
    /// - Buffer `b_h` (f32[3 * H]): elements in `[-0.5, 0.5]`
    pub fn ivaldi_gru_step_q8_f32(
        x_proj: *const f32,
        h_prev: *const f32,
        r_q: *const i8,
        r_scale: *const f32,
        b_h: *const f32,
        h_out: *mut f32,
        H: i32,
    ) -> i32;

    /// Query active ISA tier on current CPU (`1` = generic, `3` = x86-64-v3 AVX2+FMA, `4` = x86-64-v4 AVX-512).
    pub fn ivaldi_gru_step_q8_f32_ivaldi_tier_level() -> i32;

    /// Deterministically invoke a specific compiled ISA tier (`1`, `3`, or `4`); returns `-2` if unsupported.
    pub fn ivaldi_gru_step_q8_f32_ivaldi_call_tier(
        tier_level: i32,
        x_proj: *const f32,
        h_prev: *const f32,
        r_q: *const i8,
        r_scale: *const f32,
        b_h: *const f32,
        h_out: *mut f32,
        H: i32,
    ) -> i32;
}
