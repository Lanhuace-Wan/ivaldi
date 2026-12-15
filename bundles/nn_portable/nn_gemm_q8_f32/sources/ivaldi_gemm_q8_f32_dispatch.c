/* Auto-generated Ivaldi Zero-Dependency Cross-Device Runtime ISA Dispatcher */
#include <stdint.h>
#define IVALDI_STATIC_OBJECT 1
#ifndef IVALDI_EXPORT
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(IVALDI_STATIC_OBJECT)
#    define IVALDI_EXPORT
#  else
#    define IVALDI_EXPORT __declspec(dllexport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define IVALDI_EXPORT __attribute__((visibility("default")))
#else
#  define IVALDI_EXPORT
#endif
#endif

extern int32_t ivaldi_gemm_q8_f32_ivaldi_generic(const int8_t* a_q, const float* a_scale, const int8_t* b_q, const float* b_scale, float* out, int32_t M, int32_t N, int32_t K, int32_t out_stride);
extern int32_t ivaldi_gemm_q8_f32_ivaldi_armv8_2_dotprod(const int8_t* a_q, const float* a_scale, const int8_t* b_q, const float* b_scale, float* out, int32_t M, int32_t N, int32_t K, int32_t out_stride);
extern int32_t ivaldi_gemm_q8_f32_ivaldi_armv9_sve2(const int8_t* a_q, const float* a_scale, const int8_t* b_q, const float* b_scale, float* out, int32_t M, int32_t N, int32_t K, int32_t out_stride);

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ANDROID__) || defined(__linux__)
#include <sys/auxv.h>
#ifndef AT_HWCAP
#define AT_HWCAP 16
#endif
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1UL << 1)
#endif
#ifndef HWCAP_CRC32
#define HWCAP_CRC32 (1UL << 7)
#endif
#ifndef HWCAP_ATOMICS
#define HWCAP_ATOMICS (1UL << 8)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1UL << 10)
#endif
#ifndef HWCAP_ASIMDRDM
#define HWCAP_ASIMDRDM (1UL << 12)
#endif
#ifndef HWCAP_DCPOP
#define HWCAP_DCPOP (1UL << 16)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1UL << 1)
#endif
#ifndef HWCAP2_SVEI8MM
#define HWCAP2_SVEI8MM (1UL << 9)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
static inline int32_t ivaldi_detect_host_tier(void) {
    const unsigned long hwcap = getauxval(AT_HWCAP);
    const unsigned long need_dp =
        (unsigned long)(HWCAP_ASIMD) | (unsigned long)(HWCAP_CRC32) |
        (unsigned long)(HWCAP_ATOMICS) | (unsigned long)(HWCAP_FPHP) |
        (unsigned long)(HWCAP_ASIMDHP) | (unsigned long)(HWCAP_ASIMDRDM) |
        (unsigned long)(HWCAP_DCPOP) | (unsigned long)(HWCAP_ASIMDDP);
    if ((hwcap & need_dp) != need_dp) return 1;
    if ((hwcap & (unsigned long)(HWCAP_SVE)) != 0UL) {
        const unsigned long hwcap2 = getauxval(AT_HWCAP2);
        const unsigned long need_sve2 =
            (unsigned long)(HWCAP2_SVE2) | (unsigned long)(HWCAP2_SVEI8MM) |
            (unsigned long)(HWCAP2_I8MM);
        if ((hwcap2 & need_sve2) == need_sve2) {
            return 3;
        }
    }
    return 2;
}
#else
static inline int32_t ivaldi_detect_host_tier(void) { return 1; }
#endif
#else
static inline int32_t ivaldi_detect_host_tier(void) { return 1; }
#endif

IVALDI_EXPORT int32_t ivaldi_gemm_q8_f32_ivaldi_tier_level(void) {
    return ivaldi_detect_host_tier();
}

IVALDI_EXPORT int32_t ivaldi_gemm_q8_f32_ivaldi_call_tier(int32_t ivaldi_requested_tier, const int8_t* a_q, const float* a_scale, const int8_t* b_q, const float* b_scale, float* out, int32_t M, int32_t N, int32_t K, int32_t out_stride) {
    const int32_t host_max = ivaldi_detect_host_tier();
    if (ivaldi_requested_tier > host_max) {
        return -2; /* Requested ISA tier not supported on this CPU */
    }
    if (ivaldi_requested_tier == 3) return ivaldi_gemm_q8_f32_ivaldi_armv9_sve2(a_q, a_scale, b_q, b_scale, out, M, N, K, out_stride);
    if (ivaldi_requested_tier == 2) return ivaldi_gemm_q8_f32_ivaldi_armv8_2_dotprod(a_q, a_scale, b_q, b_scale, out, M, N, K, out_stride);
    if (ivaldi_requested_tier == 1) return ivaldi_gemm_q8_f32_ivaldi_generic(a_q, a_scale, b_q, b_scale, out, M, N, K, out_stride);
    return -2;
}

IVALDI_EXPORT int32_t ivaldi_gemm_q8_f32(const int8_t* a_q, const float* a_scale, const int8_t* b_q, const float* b_scale, float* out, int32_t M, int32_t N, int32_t K, int32_t out_stride) {
    const int32_t tier = ivaldi_detect_host_tier();
    if (tier >= 3) return ivaldi_gemm_q8_f32_ivaldi_armv9_sve2(a_q, a_scale, b_q, b_scale, out, M, N, K, out_stride);
    if (tier >= 2) return ivaldi_gemm_q8_f32_ivaldi_armv8_2_dotprod(a_q, a_scale, b_q, b_scale, out, M, N, K, out_stride);
    return ivaldi_gemm_q8_f32_ivaldi_generic(a_q, a_scale, b_q, b_scale, out, M, N, K, out_stride);
}
