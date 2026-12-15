#ifndef IVALDI_IVALDI_GRU_STEP_Q8_F32_H
#define IVALDI_IVALDI_GRU_STEP_Q8_F32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Guaranteed Input Accuracy Preconditions (memory safety holds for all inputs):
 *   - Buffer `x_proj` (f32[3 * H]): elements in `[-2.0, 2.0]`
 *   - Buffer `h_prev` (f32[H]): elements in `[-1.0, 1.0]`
 *   - Buffer `r_q` (i8[3 * H * H]): elements in `[-127, 127]`
 *   - Buffer `r_scale` (f32[3 * H]): elements in `[0.001, 0.05]`
 *   - Buffer `b_h` (f32[3 * H]): elements in `[-0.5, 0.5]`
 */
int32_t ivaldi_gru_step_q8_f32(
    const float* x_proj,
    const float* h_prev,
    const int8_t* r_q,
    const float* r_scale,
    const float* b_h,
    float* h_out,
    int32_t H
);

/* Returns active runtime ISA tier selected on current CPU (1=generic, 3=x86-64-v3, 4=x86-64-v4). */
int32_t ivaldi_gru_step_q8_f32_ivaldi_tier_level(void);

/* Explicitly invoke a compiled ISA tier (1, 3, or 4); returns -2 if unsupported on host CPU. */
int32_t ivaldi_gru_step_q8_f32_ivaldi_call_tier(
    int32_t tier_level,
    const float* x_proj,
    const float* h_prev,
    const int8_t* r_q,
    const float* r_scale,
    const float* b_h,
    float* h_out,
    int32_t H
);

#ifdef __cplusplus
}
#endif

#endif /* IVALDI_IVALDI_GRU_STEP_Q8_F32_H */
