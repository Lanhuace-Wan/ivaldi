#ifndef IVALDI_IVALDI_GEMM_Q8_F32_H
#define IVALDI_IVALDI_GEMM_Q8_F32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Guaranteed Input Accuracy Preconditions (memory safety holds for all inputs):
 *   - Buffer `a_q` (i8[M * K]): elements in `[-127, 127]`
 *   - Buffer `a_scale` (f32[M]): elements in `[0.001, 0.1]`
 *   - Buffer `b_q` (i8[N * K]): elements in `[-127, 127]`
 *   - Buffer `b_scale` (f32[N]): elements in `[0.001, 0.1]`
 *   - Buffer `out` (f32[M * out_stride]): elements in `[-1.0, 1.0]`
 */
int32_t ivaldi_gemm_q8_f32(
    const int8_t* a_q,
    const float* a_scale,
    const int8_t* b_q,
    const float* b_scale,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t out_stride
);

/* Returns active runtime ISA tier selected on current CPU (1=generic, 3=x86-64-v3, 4=x86-64-v4). */
int32_t ivaldi_gemm_q8_f32_ivaldi_tier_level(void);

/* Explicitly invoke a compiled ISA tier (1, 3, or 4); returns -2 if unsupported on host CPU. */
int32_t ivaldi_gemm_q8_f32_ivaldi_call_tier(
    int32_t tier_level,
    const int8_t* a_q,
    const float* a_scale,
    const int8_t* b_q,
    const float* b_scale,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t out_stride
);

#ifdef __cplusplus
}
#endif

#endif /* IVALDI_IVALDI_GEMM_Q8_F32_H */
