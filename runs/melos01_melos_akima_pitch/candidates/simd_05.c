#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#define STACK_KNOT_LIMIT 1024

static inline __m256 eval_f0_vec8(__m512d v_midi) {
    const __m512d v_inv12  = _mm512_set1_pd(1.0 / 12.0);
    const __m512d v_neg575 = _mm512_set1_pd(-5.75); /* -69.0 / 12.0 exact */
    const __m512d v_ln2    = _mm512_set1_pd(0.693147180559945309417232121458176568);
    const __m512d v_440    = _mm512_set1_pd(440.0);
    const __m512d v_c0     = _mm512_set1_pd(1.0);
    const __m512d v_c2     = _mm512_set1_pd(0.5);
    const __m512d v_c3     = _mm512_set1_pd(1.0 / 6.0);
    const __m512d v_c4     = _mm512_set1_pd(1.0 / 24.0);
    const __m512d v_c5     = _mm512_set1_pd(1.0 / 120.0);
    const __m512d v_c6     = _mm512_set1_pd(1.0 / 720.0);
    const __m512d v_c7     = _mm512_set1_pd(1.0 / 5040.0);
    const __m512d v_c8     = _mm512_set1_pd(1.0 / 40320.0);

    __m512d v_e = _mm512_fmadd_pd(v_midi, v_inv12, v_neg575);
    __m512d v_k = _mm512_roundscale_pd(v_e, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d v_f = _mm512_sub_pd(v_e, v_k);
    __m512d v_u = _mm512_mul_pd(v_f, v_ln2);
    __m512d v_u2 = _mm512_mul_pd(v_u, v_u);
    __m512d v_u4 = _mm512_mul_pd(v_u2, v_u2);

    __m512d p01 = _mm512_add_pd(v_c0, v_u);
    __m512d p23 = _mm512_fmadd_pd(v_u, v_c3, v_c2);
    __m512d p45 = _mm512_fmadd_pd(v_u, v_c5, v_c4);
    __m512d p67 = _mm512_fmadd_pd(v_u, v_c7, v_c6);

    __m512d p03 = _mm512_fmadd_pd(v_u2, p23, p01);
    __m512d p68 = _mm512_fmadd_pd(v_u2, v_c8, p67);
    __m512d p48 = _mm512_fmadd_pd(v_u2, p68, p45);
    __m512d poly = _mm512_fmadd_pd(v_u4, p48, p03);

    __m512d v_hz = _mm512_scalef_pd(_mm512_mul_pd(poly, v_440), v_k);
    return _mm512_cvtpd_ps(v_hz);
}

static inline void eval_f0_vec16(__m512d v_midi_a, __m512d v_midi_b, __m256* out_a, __m256* out_b) {
    const __m512d v_inv12  = _mm512_set1_pd(1.0 / 12.0);
    const __m512d v_neg575 = _mm512_set1_pd(-5.75);
    const __m512d v_ln2    = _mm512_set1_pd(0.693147180559945309417232121458176568);
    const __m512d v_440    = _mm512_set1_pd(440.0);
    const __m512d v_c0     = _mm512_set1_pd(1.0);
    const __m512d v_c2     = _mm512_set1_pd(0.5);
    const __m512d v_c3     = _mm512_set1_pd(1.0 / 6.0);
    const __m512d v_c4     = _mm512_set1_pd(1.0 / 24.0);
    const __m512d v_c5     = _mm512_set1_pd(1.0 / 120.0);
    const __m512d v_c6     = _mm512_set1_pd(1.0 / 720.0);
    const __m512d v_c7     = _mm512_set1_pd(1.0 / 5040.0);
    const __m512d v_c8     = _mm512_set1_pd(1.0 / 40320.0);

    __m512d ve_a = _mm512_fmadd_pd(v_midi_a, v_inv12, v_neg575);
    __m512d ve_b = _mm512_fmadd_pd(v_midi_b, v_inv12, v_neg575);
    __m512d vk_a = _mm512_roundscale_pd(ve_a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d vk_b = _mm512_roundscale_pd(ve_b, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d vf_a = _mm512_sub_pd(ve_a, vk_a);
    __m512d vf_b = _mm512_sub_pd(ve_b, vk_b);
    __m512d vu_a = _mm512_mul_pd(vf_a, v_ln2);
    __m512d vu_b = _mm512_mul_pd(vf_b, v_ln2);
    __m512d vu2_a = _mm512_mul_pd(vu_a, vu_a);
    __m512d vu2_b = _mm512_mul_pd(vu_b, vu_b);
    __m512d vu4_a = _mm512_mul_pd(vu2_a, vu2_a);
    __m512d vu4_b = _mm512_mul_pd(vu2_b, vu2_b);

    __m512d p01_a = _mm512_add_pd(v_c0, vu_a);
    __m512d p01_b = _mm512_add_pd(v_c0, vu_b);
    __m512d p23_a = _mm512_fmadd_pd(vu_a, v_c3, v_c2);
    __m512d p23_b = _mm512_fmadd_pd(vu_b, v_c3, v_c2);
    __m512d p45_a = _mm512_fmadd_pd(vu_a, v_c5, v_c4);
    __m512d p45_b = _mm512_fmadd_pd(vu_b, v_c5, v_c4);
    __m512d p67_a = _mm512_fmadd_pd(vu_a, v_c7, v_c6);
    __m512d p67_b = _mm512_fmadd_pd(vu_b, v_c7, v_c6);

    __m512d p03_a = _mm512_fmadd_pd(vu2_a, p23_a, p01_a);
    __m512d p03_b = _mm512_fmadd_pd(vu2_b, p23_b, p01_b);
    __m512d p68_a = _mm512_fmadd_pd(vu2_a, v_c8, p67_a);
    __m512d p68_b = _mm512_fmadd_pd(vu2_b, v_c8, p67_b);
    __m512d p48_a = _mm512_fmadd_pd(vu2_a, p68_a, p45_a);
    __m512d p48_b = _mm512_fmadd_pd(vu2_b, p68_b, p45_b);
    __m512d poly_a = _mm512_fmadd_pd(vu4_a, p48_a, p03_a);
    __m512d poly_b = _mm512_fmadd_pd(vu4_b, p48_b, p03_b);

    __m512d hz_a = _mm512_scalef_pd(_mm512_mul_pd(poly_a, v_440), vk_a);
    __m512d hz_b = _mm512_scalef_pd(_mm512_mul_pd(poly_b, v_440), vk_b);
    *out_a = _mm512_cvtpd_ps(hz_a);
    *out_b = _mm512_cvtpd_ps(hz_b);
}

static inline int32_t find_seg_hint(const double* __restrict x, int32_t last_seg, double tc, int32_t seg) {
    if (tc >= x[seg]) {
        if (seg == last_seg || tc < x[seg + 1]) return seg;
        if (seg + 1 == last_seg || tc < x[seg + 2]) return seg + 1;
        if (seg + 2 == last_seg || tc < x[seg + 3]) return seg + 2;
    } else if (seg > 0 && tc >= x[seg - 1]) {
        return seg - 1;
    }
    if (tc >= x[last_seg]) return last_seg;
    int32_t lo = 0;
    int32_t hi = last_seg;
    while (lo + 1 < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (x[mid] <= tc) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static inline void lookup_vec8(
    const double* __restrict x,
    const double* __restrict c0,
    const double* __restrict c1,
    const double* __restrict t,
    const double* __restrict y,
    int32_t last_seg,
    __m512d v_tc,
    int32_t* __restrict p_seg,
    __m512d* __restrict out_x0,
    __m512d* __restrict out_c0,
    __m512d* __restrict out_c1,
    __m512d* __restrict out_c2,
    __m512d* __restrict out_c3
) {
    int32_t seg = *p_seg;
    __m512d v_x_lo = _mm512_set1_pd(x[seg]);
    __mmask8 m_ge_lo = _mm512_cmp_pd_mask(v_tc, v_x_lo, _CMP_GE_OQ);

    if (m_ge_lo == 0xFF) {
        if (seg == last_seg) {
            *out_x0 = v_x_lo;
            *out_c0 = _mm512_set1_pd(c0[seg]);
            *out_c1 = _mm512_set1_pd(c1[seg]);
            *out_c2 = _mm512_set1_pd(t[seg]);
            *out_c3 = _mm512_set1_pd(y[seg]);
            return;
        }
        __m512d v_x_hi = _mm512_set1_pd(x[seg + 1]);
        __mmask8 m_lt_hi = _mm512_cmp_pd_mask(v_tc, v_x_hi, _CMP_LT_OQ);
        if (m_lt_hi == 0xFF) {
            *out_x0 = v_x_lo;
            *out_c0 = _mm512_set1_pd(c0[seg]);
            *out_c1 = _mm512_set1_pd(c1[seg]);
            *out_c2 = _mm512_set1_pd(t[seg]);
            *out_c3 = _mm512_set1_pd(y[seg]);
            return;
        }
        if (m_lt_hi == 0x00) {
            seg++;
            v_x_lo = v_x_hi;
            if (seg == last_seg) {
                *p_seg = seg;
                *out_x0 = v_x_lo;
                *out_c0 = _mm512_set1_pd(c0[seg]);
                *out_c1 = _mm512_set1_pd(c1[seg]);
                *out_c2 = _mm512_set1_pd(t[seg]);
                *out_c3 = _mm512_set1_pd(y[seg]);
                return;
            }
            v_x_hi = _mm512_set1_pd(x[seg + 1]);
            m_lt_hi = _mm512_cmp_pd_mask(v_tc, v_x_hi, _CMP_LT_OQ);
            if (m_lt_hi == 0xFF) {
                *p_seg = seg;
                *out_x0 = v_x_lo;
                *out_c0 = _mm512_set1_pd(c0[seg]);
                *out_c1 = _mm512_set1_pd(c1[seg]);
                *out_c2 = _mm512_set1_pd(t[seg]);
                *out_c3 = _mm512_set1_pd(y[seg]);
                return;
            }
        }
        if (m_lt_hi != 0x00) {
            int32_t seg1 = seg + 1;
            if (seg1 == last_seg ||
                _mm512_cmp_pd_mask(v_tc, _mm512_set1_pd(x[seg1 + 1]), _CMP_LT_OQ) == 0xFF) {
                __mmask8 m1 = (__mmask8)(~m_lt_hi);
                *out_x0 = _mm512_mask_blend_pd(m1, v_x_lo, v_x_hi);
                *out_c0 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(c0[seg]), _mm512_set1_pd(c0[seg1]));
                *out_c1 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(c1[seg]), _mm512_set1_pd(c1[seg1]));
                *out_c2 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(t[seg]),  _mm512_set1_pd(t[seg1]));
                *out_c3 = _mm512_mask_blend_pd(m1, _mm512_set1_pd(y[seg]),  _mm512_set1_pd(y[seg1]));
                *p_seg = seg1;
                return;
            }
        }
    }

    double tc_arr[8];
    int32_t seg_idx[8];
    _mm512_storeu_pd(tc_arr, v_tc);
    for (int k = 0; k < 8; ++k) {
        seg = find_seg_hint(x, last_seg, tc_arr[k], seg);
        seg_idx[k] = seg;
    }
    *p_seg = seg;

    __m256i v_idx = _mm256_loadu_si256((const __m256i*)seg_idx);
    *out_x0 = _mm512_i32gather_pd(v_idx, x, 8);
    *out_c0 = _mm512_i32gather_pd(v_idx, c0, 8);
    *out_c1 = _mm512_i32gather_pd(v_idx, c1, 8);
    *out_c2 = _mm512_i32gather_pd(v_idx, t, 8);
    *out_c3 = _mm512_i32gather_pd(v_idx, y, 8);
}

__declspec(dllexport) int32_t melos_akima_pitch_kernel(
    const double* x,
    const double* y,
    int32_t n_knots,
    const double* xq,
    int32_t n_query,
    double* out_midi,
    float* out_f0_hz
) {
    /* Strict contract domain guards */
    if (n_knots < 2 || n_knots > 262144) return -1;
    if (n_query < 0 || n_query > 2000000) return -1;
    if (x == NULL || y == NULL) return -1;
    if (n_query > 0) {
        if (xq == NULL || out_midi == NULL || out_f0_hz == NULL) return -1;
    }

    /* Validate finiteness of x and y */
    {
        int32_t i = 0;
        __mmask8 bad = 0;
        for (; i + 8 <= n_knots; i += 8) {
            __m512d vx = _mm512_loadu_pd(x + i);
            __m512d vy = _mm512_loadu_pd(y + i);
            bad |= _mm512_fpclass_pd_mask(vx, 0x99);
            bad |= _mm512_fpclass_pd_mask(vy, 0x99);
        }
        if (i < n_knots) {
            __mmask8 m = (__mmask8)((1u << (uint32_t)(n_knots - i)) - 1u);
            __m512d vx = _mm512_maskz_loadu_pd(m, x + i);
            __m512d vy = _mm512_maskz_loadu_pd(m, y + i);
            bad |= _mm512_mask_fpclass_pd_mask(m, vx, 0x99);
            bad |= _mm512_mask_fpclass_pd_mask(m, vy, 0x99);
        }
        if (bad != 0) return -1;
    }

    /* Validate strict monotonicity of x */
    const int32_t n_seg = n_knots - 1;
    {
        int32_t i = 0;
        __mmask8 mono_bad = 0;
        for (; i + 8 <= n_seg; i += 8) {
            __m512d v0 = _mm512_loadu_pd(x + i);
            __m512d v1 = _mm512_loadu_pd(x + i + 1);
            mono_bad |= _mm512_cmp_pd_mask(v1, v0, _CMP_LE_OQ);
        }
        if (i < n_seg) {
            __mmask8 m = (__mmask8)((1u << (uint32_t)(n_seg - i)) - 1u);
            __m512d v0 = _mm512_maskz_loadu_pd(m, x + i);
            __m512d v1 = _mm512_maskz_loadu_pd(m, x + i + 1);
            mono_bad |= _mm512_mask_cmp_pd_mask(m, v1, v0, _CMP_LE_OQ);
        }
        if (mono_bad != 0) return -1;
    }

    /* Validate finiteness of xq before any output writes */
    {
        int32_t q = 0;
        __mmask8 qbad = 0;
        for (; q + 32 <= n_query; q += 32) {
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q), 0x99);
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q + 8), 0x99);
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q + 16), 0x99);
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q + 24), 0x99);
        }
        for (; q + 8 <= n_query; q += 8) {
            qbad |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(xq + q), 0x99);
        }
        if (q < n_query) {
            __mmask8 m = (__mmask8)((1u << (uint32_t)(n_query - q)) - 1u);
            __m512d vq = _mm512_maskz_loadu_pd(m, xq + q);
            qbad |= _mm512_mask_fpclass_pd_mask(m, vq, 0x99);
        }
        if (qbad != 0) return -1;
    }

    if (n_query == 0) return 0;

    const double x_lo = x[0];
    const double x_hi = x[n_knots - 1];
    const __m512d v_xlo = _mm512_set1_pd(x_lo);
    const __m512d v_xhi = _mm512_set1_pd(x_hi);

    /* Special case: n_knots == 2 (pure clamped linear segment) */
    if (n_knots == 2) {
        const double mk = (y[1] - y[0]) / (x[1] - x[0]);
        const __m512d v_mk = _mm512_set1_pd(mk);
        const __m512d v_y0 = _mm512_set1_pd(y[0]);
        int32_t q = 0;
        for (; q + 16 <= n_query; q += 16) {
            __m512d tc_a = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q), v_xlo), v_xhi);
            __m512d tc_b = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q + 8), v_xlo), v_xhi);
            __m512d m_a = _mm512_fmadd_pd(_mm512_sub_pd(tc_a, v_xlo), v_mk, v_y0);
            __m512d m_b = _mm512_fmadd_pd(_mm512_sub_pd(tc_b, v_xlo), v_mk, v_y0);
            _mm512_storeu_pd(out_midi + q, m_a);
            _mm512_storeu_pd(out_midi + q + 8, m_b);
            __m256 f0_a, f0_b;
            eval_f0_vec16(m_a, m_b, &f0_a, &f0_b);
            _mm256_storeu_ps(out_f0_hz + q, f0_a);
            _mm256_storeu_ps(out_f0_hz + q + 8, f0_b);
        }
        for (; q + 8 <= n_query; q += 8) {
            __m512d tc = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q), v_xlo), v_xhi);
            __m512d vm = _mm512_fmadd_pd(_mm512_sub_pd(tc, v_xlo), v_mk, v_y0);
            _mm512_storeu_pd(out_midi + q, vm);
            _mm256_storeu_ps(out_f0_hz + q, eval_f0_vec8(vm));
        }
        if (q < n_query) {
            __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_query - q)) - 1u);
            __m512d tc = _mm512_min_pd(_mm512_max_pd(_mm512_mask_loadu_pd(v_xlo, mask, xq + q), v_xlo), v_xhi);
            __m512d vm = _mm512_fmadd_pd(_mm512_sub_pd(tc, v_xlo), v_mk, v_y0);
            _mm512_mask_storeu_pd(out_midi + q, mask, vm);
            _mm256_mask_storeu_ps(out_f0_hz + q, mask, eval_f0_vec8(vm));
        }
        return 0;
    }

    /* Workspace allocation: stack for n_knots <= STACK_KNOT_LIMIT, single malloc otherwise */
    const size_t stride = ((size_t)n_knots + 15u) & ~(size_t)7u;
    const size_t total_doubles = 5u * stride;
    double stack_ws[5 * ((STACK_KNOT_LIMIT + 15) & ~7)];
    double* heap_ws = NULL;
    double* ws = stack_ws;
    if (n_knots > STACK_KNOT_LIMIT) {
        heap_ws = (double*)malloc(total_doubles * sizeof(double));
        if (heap_ws == NULL) return -1;
        ws = heap_ws;
    }

    double* m_arr  = ws;
    double* dm_arr = ws + stride;
    double* t_arr  = ws + 2u * stride;
    double* c0_arr = ws + 3u * stride;
    double* c1_arr = ws + 4u * stride;

    /* 1. Compute secant slopes m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) */
    {
        int32_t i = 0;
        for (; i + 8 <= n_seg; i += 8) {
            __m512d vdx = _mm512_sub_pd(_mm512_loadu_pd(x + i + 1), _mm512_loadu_pd(x + i));
            __m512d vdy = _mm512_sub_pd(_mm512_loadu_pd(y + i + 1), _mm512_loadu_pd(y + i));
            _mm512_storeu_pd(m_arr + i + 2, _mm512_div_pd(vdy, vdx));
        }
        if (i < n_seg) {
            __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_seg - i)) - 1u);
            __m512d vdx = _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, x + i + 1),
                                        _mm512_maskz_loadu_pd(mask, x + i));
            __m512d vdy = _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, y + i + 1),
                                        _mm512_maskz_loadu_pd(mask, y + i));
            _mm512_mask_storeu_pd(m_arr + i + 2, mask, _mm512_maskz_div_pd(mask, vdy, vdx));
        }
        m_arr[1] = 2.0 * m_arr[2] - m_arr[3];
        m_arr[0] = 2.0 * m_arr[1] - m_arr[2];
        m_arr[n_knots + 1] = 2.0 * m_arr[n_knots] - m_arr[n_knots - 1];
        m_arr[n_knots + 2] = 2.0 * m_arr[n_knots + 1] - m_arr[n_knots];
    }

    /* 2. Compute dm[j] = |m[j + 1] - m[j]| for j in 0..n_knots+1 */
    {
        const int32_t n_dm = n_knots + 2;
        const __m512d v_sign = _mm512_set1_pd(-0.0);
        int32_t j = 0;
        for (; j + 8 <= n_dm; j += 8) {
            __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(m_arr + j + 1), _mm512_loadu_pd(m_arr + j));
            _mm512_storeu_pd(dm_arr + j, _mm512_andnot_pd(v_sign, diff));
        }
        if (j < n_dm) {
            __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_dm - j)) - 1u);
            __m512d diff = _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, m_arr + j + 1),
                                         _mm512_maskz_loadu_pd(mask, m_arr + j));
            _mm512_mask_storeu_pd(dm_arr + j, mask, _mm512_andnot_pd(v_sign, diff));
        }
    }

    /* 3. Compute mmax = max_i (dm[i + 2] + dm[i]) and cutoff = 1e-9 * mmax */
    double cutoff;
    {
        __m512d v_mmax = _mm512_set1_pd(-1.0);
        int32_t i = 0;
        for (; i + 8 <= n_knots; i += 8) {
            __m512d v_f12 = _mm512_add_pd(_mm512_loadu_pd(dm_arr + i + 2), _mm512_loadu_pd(dm_arr + i));
            v_mmax = _mm512_max_pd(v_mmax, v_f12);
        }
        if (i < n_knots) {
            __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_knots - i)) - 1u);
            __m512d v_f12 = _mm512_add_pd(_mm512_maskz_loadu_pd(mask, dm_arr + i + 2),
                                          _mm512_maskz_loadu_pd(mask, dm_arr + i));
            v_mmax = _mm512_mask_max_pd(v_mmax, mask, v_mmax, v_f12);
        }
        cutoff = 1.0e-9 * _mm512_reduce_max_pd(v_mmax);
    }

    /* 4. Compute Akima slopes t[i] */
    {
        const __m512d v_cutoff = _mm512_set1_pd(cutoff);
        const __m512d v_half   = _mm512_set1_pd(0.5);
        int32_t i = 0;
        for (; i + 8 <= n_knots; i += 8) {
            __m512d v_dm0 = _mm512_loadu_pd(dm_arr + i);
            __m512d v_dm2 = _mm512_loadu_pd(dm_arr + i + 2);
            __m512d v_f12 = _mm512_add_pd(v_dm2, v_dm0);
            __mmask8 gt = _mm512_cmp_pd_mask(v_f12, v_cutoff, _CMP_GT_OQ);
            __m512d v_m0 = _mm512_loadu_pd(m_arr + i);
            __m512d v_m1 = _mm512_loadu_pd(m_arr + i + 1);
            __m512d v_m2 = _mm512_loadu_pd(m_arr + i + 2);
            __m512d v_m3 = _mm512_loadu_pd(m_arr + i + 3);
            __m512d v_t_def = _mm512_mul_pd(v_half, _mm512_add_pd(v_m3, v_m0));
            __m512d v_w = _mm512_maskz_div_pd(gt, v_dm0, v_f12);
            __m512d v_t_akima = _mm512_fmadd_pd(v_w, _mm512_sub_pd(v_m2, v_m1), v_m1);
            _mm512_storeu_pd(t_arr + i, _mm512_mask_blend_pd(gt, v_t_def, v_t_akima));
        }
        if (i < n_knots) {
            __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_knots - i)) - 1u);
            __m512d v_dm0 = _mm512_maskz_loadu_pd(mask, dm_arr + i);
            __m512d v_dm2 = _mm512_maskz_loadu_pd(mask, dm_arr + i + 2);
            __m512d v_f12 = _mm512_add_pd(v_dm2, v_dm0);
            __mmask8 gt = _mm512_mask_cmp_pd_mask(mask, v_f12, v_cutoff, _CMP_GT_OQ);
            __m512d v_m0 = _mm512_maskz_loadu_pd(mask, m_arr + i);
            __m512d v_m1 = _mm512_maskz_loadu_pd(mask, m_arr + i + 1);
            __m512d v_m2 = _mm512_maskz_loadu_pd(mask, m_arr + i + 2);
            __m512d v_m3 = _mm512_maskz_loadu_pd(mask, m_arr + i + 3);
            __m512d v_t_def = _mm512_mul_pd(v_half, _mm512_add_pd(v_m3, v_m0));
            __m512d v_w = _mm512_maskz_div_pd(gt, v_dm0, v_f12);
            __m512d v_t_akima = _mm512_fmadd_pd(v_w, _mm512_sub_pd(v_m2, v_m1), v_m1);
            _mm512_mask_storeu_pd(t_arr + i, mask, _mm512_mask_blend_pd(gt, v_t_def, v_t_akima));
        }
    }

    /* 5. Compute segment cubic coefficients c0, c1 (c2 == t_arr, c3 == y) */
    {
        const __m512d v_one = _mm512_set1_pd(1.0);
        const __m512d v_two = _mm512_set1_pd(2.0);
        int32_t i = 0;
        for (; i + 8 <= n_seg; i += 8) {
            __m512d v_dx = _mm512_sub_pd(_mm512_loadu_pd(x + i + 1), _mm512_loadu_pd(x + i));
            __m512d v_inv_dx = _mm512_div_pd(v_one, v_dx);
            __m512d v_slope = _mm512_loadu_pd(m_arr + i + 2);
            __m512d v_t0 = _mm512_loadu_pd(t_arr + i);
            __m512d v_t1 = _mm512_loadu_pd(t_arr + i + 1);
            __m512d v_tt = _mm512_mul_pd(_mm512_fnmadd_pd(v_two, v_slope, _mm512_add_pd(v_t0, v_t1)), v_inv_dx);
            __m512d v_c0 = _mm512_mul_pd(v_tt, v_inv_dx);
            __m512d v_c1 = _mm512_fmsub_pd(_mm512_sub_pd(v_slope, v_t0), v_inv_dx, v_tt);
            _mm512_storeu_pd(c0_arr + i, v_c0);
            _mm512_storeu_pd(c1_arr + i, v_c1);
        }
        if (i < n_seg) {
            __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_seg - i)) - 1u);
            __m512d v_dx = _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, x + i + 1),
                                         _mm512_maskz_loadu_pd(mask, x + i));
            __m512d v_inv_dx = _mm512_maskz_div_pd(mask, v_one, v_dx);
            __m512d v_slope = _mm512_maskz_loadu_pd(mask, m_arr + i + 2);
            __m512d v_t0 = _mm512_maskz_loadu_pd(mask, t_arr + i);
            __m512d v_t1 = _mm512_maskz_loadu_pd(mask, t_arr + i + 1);
            __m512d v_tt = _mm512_mul_pd(_mm512_fnmadd_pd(v_two, v_slope, _mm512_add_pd(v_t0, v_t1)), v_inv_dx);
            __m512d v_c0 = _mm512_mul_pd(v_tt, v_inv_dx);
            __m512d v_c1 = _mm512_fmsub_pd(_mm512_sub_pd(v_slope, v_t0), v_inv_dx, v_tt);
            _mm512_mask_storeu_pd(c0_arr + i, mask, v_c0);
            _mm512_mask_storeu_pd(c1_arr + i, mask, v_c1);
        }
    }

    /* 6. Evaluate clamped spline + MIDI-to-Hz F0 (2x unrolled 16-wide AVX-512 FMA) */
    const int32_t last_seg = n_knots - 2;
    int32_t seg = 0;
    int32_t q = 0;

    for (; q + 16 <= n_query; q += 16) {
        __m512d tc_a = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q), v_xlo), v_xhi);
        __m512d tc_b = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q + 8), v_xlo), v_xhi);

        __m512d x0_a, c0_a, c1_a, c2_a, c3_a;
        __m512d x0_b, c0_b, c1_b, c2_b, c3_b;
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc_a, &seg, &x0_a, &c0_a, &c1_a, &c2_a, &c3_a);
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc_b, &seg, &x0_b, &c0_b, &c1_b, &c2_b, &c3_b);

        __m512d u_a = _mm512_sub_pd(tc_a, x0_a);
        __m512d u_b = _mm512_sub_pd(tc_b, x0_b);
        __m512d m_a = _mm512_fmadd_pd(c0_a, u_a, c1_a);
        __m512d m_b = _mm512_fmadd_pd(c0_b, u_b, c1_b);
        m_a = _mm512_fmadd_pd(m_a, u_a, c2_a);
        m_b = _mm512_fmadd_pd(m_b, u_b, c2_b);
        m_a = _mm512_fmadd_pd(m_a, u_a, c3_a);
        m_b = _mm512_fmadd_pd(m_b, u_b, c3_b);

        _mm512_storeu_pd(out_midi + q, m_a);
        _mm512_storeu_pd(out_midi + q + 8, m_b);

        __m256 f0_a, f0_b;
        eval_f0_vec16(m_a, m_b, &f0_a, &f0_b);
        _mm256_storeu_ps(out_f0_hz + q, f0_a);
        _mm256_storeu_ps(out_f0_hz + q + 8, f0_b);
    }

    for (; q + 8 <= n_query; q += 8) {
        __m512d tc = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(xq + q), v_xlo), v_xhi);
        __m512d x0, vc0, vc1, vc2, vc3;
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc, &seg, &x0, &vc0, &vc1, &vc2, &vc3);

        __m512d u = _mm512_sub_pd(tc, x0);
        __m512d vm = _mm512_fmadd_pd(vc0, u, vc1);
        vm = _mm512_fmadd_pd(vm, u, vc2);
        vm = _mm512_fmadd_pd(vm, u, vc3);

        _mm512_storeu_pd(out_midi + q, vm);
        _mm256_storeu_ps(out_f0_hz + q, eval_f0_vec8(vm));
    }

    if (q < n_query) {
        __mmask8 mask = (__mmask8)((1u << (uint32_t)(n_query - q)) - 1u);
        __m512d tc = _mm512_min_pd(_mm512_max_pd(_mm512_mask_loadu_pd(v_xlo, mask, xq + q), v_xlo), v_xhi);
        __m512d x0, vc0, vc1, vc2, vc3;
        lookup_vec8(x, c0_arr, c1_arr, t_arr, y, last_seg, tc, &seg, &x0, &vc0, &vc1, &vc2, &vc3);

        __m512d u = _mm512_sub_pd(tc, x0);
        __m512d vm = _mm512_fmadd_pd(vc0, u, vc1);
        vm = _mm512_fmadd_pd(vm, u, vc2);
        vm = _mm512_fmadd_pd(vm, u, vc3);

        _mm512_mask_storeu_pd(out_midi + q, mask, vm);
        _mm256_mask_storeu_ps(out_f0_hz + q, mask, eval_f0_vec8(vm));
    }

    if (heap_ws != NULL) {
        free(heap_ws);
    }
    return 0;
}