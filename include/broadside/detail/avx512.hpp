// broadside/detail/avx512.hpp - AVX-512 specializations.
//
// 512-bit registers. v1 ships float (16 lanes) and double (8 lanes) as a
// demonstration; integer and i8/i16 variants can be added by following the
// same pattern. Mask type is the native __mmaskN bitmask.
#pragma once

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__)

#include <cstdint>
#include <immintrin.h>

#include "broadside/concepts.hpp"
#include "broadside/detail/traits.hpp"

namespace broadside::detail {

// -------------------------------------------------------------------------
// float (16 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<float, avx512_arch> {
    using register_type = __m512;
    using mask_type     = __mmask16;
    static constexpr std::size_t lane_count = 16;

    static register_type broadcast(float x) noexcept { return _mm512_set1_ps(x); }
    static register_type zero()              noexcept { return _mm512_setzero_ps(); }

    static register_type load_aligned  (const float* p) noexcept { return _mm512_load_ps (p); }
    static register_type load_unaligned(const float* p) noexcept { return _mm512_loadu_ps(p); }
    static void store_aligned  (float* p, register_type r) noexcept { _mm512_store_ps (p, r); }
    static void store_unaligned(float* p, register_type r) noexcept { _mm512_storeu_ps(p, r); }

    static register_type load_masked(const float* p, mask_type m, float fill) noexcept {
        return _mm512_mask_loadu_ps(_mm512_set1_ps(fill), m, p);
    }
    static void store_masked(float* p, register_type r, mask_type m) noexcept {
        _mm512_mask_storeu_ps(p, m, r);
    }

    static register_type gather(const float* base, __m512i idx) noexcept {
        return _mm512_i32gather_ps(idx, base, 4);
    }
    static void scatter(float* base, __m512i idx, register_type r) noexcept {
        _mm512_i32scatter_ps(base, idx, r, 4);
    }

    static float get(register_type r, std::size_t i) noexcept {
        alignas(64) float v[16];
        _mm512_store_ps(v, r);
        return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return _mm512_add_ps(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return _mm512_sub_ps(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return _mm512_mul_ps(a, b); }
    static register_type div(register_type a, register_type b) noexcept { return _mm512_div_ps(a, b); }
    static register_type neg(register_type a) noexcept {
        return _mm512_xor_ps(a, _mm512_set1_ps(-0.0f));
    }
    static register_type abs(register_type a) noexcept {
        return _mm512_andnot_ps(_mm512_set1_ps(-0.0f), a);
    }
    static register_type min(register_type a, register_type b) noexcept { return _mm512_min_ps(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return _mm512_max_ps(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
        return _mm512_fmadd_ps(a, b, c);
    }
    static register_type sqrt(register_type a) noexcept { return _mm512_sqrt_ps(a); }

    static register_type bit_and(register_type a, register_type b) noexcept { return _mm512_and_ps(a, b); }
    static register_type bit_or (register_type a, register_type b) noexcept { return _mm512_or_ps (a, b); }
    static register_type bit_xor(register_type a, register_type b) noexcept { return _mm512_xor_ps(a, b); }
    static register_type bit_not(register_type a) noexcept {
        return _mm512_xor_ps(a, _mm512_castsi512_ps(_mm512_set1_epi32(-1)));
    }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept { return _mm512_cmp_ps_mask(a, b, _CMP_NEQ_UQ); }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return mask_type(a & b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return mask_type(a | b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return mask_type(a ^ b); }
    static mask_type mask_not(mask_type a) noexcept { return mask_type(~a); }
    static bool mask_all (mask_type m) noexcept { return m == mask_type(0xFFFFu); }
    static bool mask_any (mask_type m) noexcept { return m != 0; }
    static bool mask_none(mask_type m) noexcept { return m == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        return std::size_t(__builtin_popcount(unsigned(m)));
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return _mm512_mask_blend_ps(m, b, a);
    }

    static float hadd(register_type a) noexcept { return _mm512_reduce_add_ps(a); }
    static float hmin(register_type a) noexcept { return _mm512_reduce_min_ps(a); }
    static float hmax(register_type a) noexcept { return _mm512_reduce_max_ps(a); }
};

// -------------------------------------------------------------------------
// double (8 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<double, avx512_arch> {
    using register_type = __m512d;
    using mask_type     = __mmask8;
    static constexpr std::size_t lane_count = 8;

    static register_type broadcast(double x) noexcept { return _mm512_set1_pd(x); }
    static register_type zero()               noexcept { return _mm512_setzero_pd(); }

    static register_type load_aligned  (const double* p) noexcept { return _mm512_load_pd (p); }
    static register_type load_unaligned(const double* p) noexcept { return _mm512_loadu_pd(p); }
    static void store_aligned  (double* p, register_type r) noexcept { _mm512_store_pd (p, r); }
    static void store_unaligned(double* p, register_type r) noexcept { _mm512_storeu_pd(p, r); }

    static register_type load_masked(const double* p, mask_type m, double fill) noexcept {
        return _mm512_mask_loadu_pd(_mm512_set1_pd(fill), m, p);
    }
    static void store_masked(double* p, register_type r, mask_type m) noexcept {
        _mm512_mask_storeu_pd(p, m, r);
    }

    static register_type gather(const double* base, __m256i idx) noexcept {
        return _mm512_i32gather_pd(idx, base, 8);
    }
    static void scatter(double* base, __m256i idx, register_type r) noexcept {
        _mm512_i32scatter_pd(base, idx, r, 8);
    }

    static double get(register_type r, std::size_t i) noexcept {
        alignas(64) double v[8];
        _mm512_store_pd(v, r);
        return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return _mm512_add_pd(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return _mm512_sub_pd(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return _mm512_mul_pd(a, b); }
    static register_type div(register_type a, register_type b) noexcept { return _mm512_div_pd(a, b); }
    static register_type neg(register_type a) noexcept {
        return _mm512_xor_pd(a, _mm512_set1_pd(-0.0));
    }
    static register_type abs(register_type a) noexcept {
        return _mm512_andnot_pd(_mm512_set1_pd(-0.0), a);
    }
    static register_type min(register_type a, register_type b) noexcept { return _mm512_min_pd(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return _mm512_max_pd(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
        return _mm512_fmadd_pd(a, b, c);
    }
    static register_type sqrt(register_type a) noexcept { return _mm512_sqrt_pd(a); }

    static register_type bit_and(register_type a, register_type b) noexcept { return _mm512_and_pd(a, b); }
    static register_type bit_or (register_type a, register_type b) noexcept { return _mm512_or_pd (a, b); }
    static register_type bit_xor(register_type a, register_type b) noexcept { return _mm512_xor_pd(a, b); }
    static register_type bit_not(register_type a) noexcept {
        return _mm512_xor_pd(a, _mm512_castsi512_pd(_mm512_set1_epi64(-1)));
    }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept { return _mm512_cmp_pd_mask(a, b, _CMP_NEQ_UQ); }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return mask_type(a & b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return mask_type(a | b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return mask_type(a ^ b); }
    static mask_type mask_not(mask_type a) noexcept { return mask_type(~a & 0xFFu); }
    static bool mask_all (mask_type m) noexcept { return m == mask_type(0xFFu); }
    static bool mask_any (mask_type m) noexcept { return m != 0; }
    static bool mask_none(mask_type m) noexcept { return m == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        return std::size_t(__builtin_popcount(unsigned(m)));
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return _mm512_mask_blend_pd(m, b, a);
    }

    static double hadd(register_type a) noexcept { return _mm512_reduce_add_pd(a); }
    static double hmin(register_type a) noexcept { return _mm512_reduce_min_pd(a); }
    static double hmax(register_type a) noexcept { return _mm512_reduce_max_pd(a); }
};

// -------------------------------------------------------------------------
// int32_t (16 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<std::int32_t, avx512_arch> {
    using register_type = __m512i;
    using mask_type     = __mmask16;
    static constexpr std::size_t lane_count = 16;

    static register_type broadcast(std::int32_t x) noexcept { return _mm512_set1_epi32(x); }
    static register_type zero()                    noexcept { return _mm512_setzero_si512(); }

    static register_type load_aligned  (const std::int32_t* p) noexcept {
        return _mm512_load_si512(reinterpret_cast<const __m512i*>(p));
    }
    static register_type load_unaligned(const std::int32_t* p) noexcept {
        return _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p));
    }
    static void store_aligned(std::int32_t* p, register_type r) noexcept {
        _mm512_store_si512(reinterpret_cast<__m512i*>(p), r);
    }
    static void store_unaligned(std::int32_t* p, register_type r) noexcept {
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(p), r);
    }

    static register_type load_masked(const std::int32_t* p, mask_type m, std::int32_t fill) noexcept {
        return _mm512_mask_loadu_epi32(_mm512_set1_epi32(fill), m, p);
    }
    static void store_masked(std::int32_t* p, register_type r, mask_type m) noexcept {
        _mm512_mask_storeu_epi32(p, m, r);
    }

    static register_type gather(const std::int32_t* base, __m512i idx) noexcept {
        return _mm512_i32gather_epi32(idx, base, 4);
    }
    static void scatter(std::int32_t* base, __m512i idx, register_type r) noexcept {
        _mm512_i32scatter_epi32(base, idx, r, 4);
    }

    static std::int32_t get(register_type r, std::size_t i) noexcept {
        alignas(64) std::int32_t v[16];
        _mm512_store_si512(reinterpret_cast<__m512i*>(v), r);
        return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return _mm512_add_epi32(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return _mm512_sub_epi32(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return _mm512_mullo_epi32(a, b); }
    static register_type div(register_type a, register_type b) noexcept {
        alignas(64) std::int32_t va[16], vb[16];
        _mm512_store_si512(reinterpret_cast<__m512i*>(va), a);
        _mm512_store_si512(reinterpret_cast<__m512i*>(vb), b);
        for (int k = 0; k < 16; ++k) va[k] /= vb[k];
        return _mm512_load_si512(reinterpret_cast<const __m512i*>(va));
    }
    static register_type neg(register_type a) noexcept {
        return _mm512_sub_epi32(_mm512_setzero_si512(), a);
    }
    static register_type abs(register_type a) noexcept { return _mm512_abs_epi32(a); }
    static register_type min(register_type a, register_type b) noexcept { return _mm512_min_epi32(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return _mm512_max_epi32(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
        return _mm512_add_epi32(_mm512_mullo_epi32(a, b), c);
    }

    static register_type bit_and(register_type a, register_type b) noexcept { return _mm512_and_si512(a, b); }
    static register_type bit_or (register_type a, register_type b) noexcept { return _mm512_or_si512 (a, b); }
    static register_type bit_xor(register_type a, register_type b) noexcept { return _mm512_xor_si512(a, b); }
    static register_type bit_not(register_type a) noexcept {
        return _mm512_xor_si512(a, _mm512_set1_epi32(-1));
    }
    static register_type shl(register_type a, int n) noexcept { return _mm512_slli_epi32(a, n); }
    static register_type shr(register_type a, int n) noexcept { return _mm512_srai_epi32(a, n); }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return _mm512_cmpeq_epi32_mask(a, b); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept { return _mm512_cmpneq_epi32_mask(a, b); }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return _mm512_cmplt_epi32_mask(a, b); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return _mm512_cmple_epi32_mask(a, b); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return _mm512_cmpgt_epi32_mask(a, b); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return _mm512_cmpge_epi32_mask(a, b); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return mask_type(a & b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return mask_type(a | b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return mask_type(a ^ b); }
    static mask_type mask_not(mask_type a) noexcept { return mask_type(~a); }
    static bool mask_all (mask_type m) noexcept { return m == mask_type(0xFFFFu); }
    static bool mask_any (mask_type m) noexcept { return m != 0; }
    static bool mask_none(mask_type m) noexcept { return m == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        return std::size_t(__builtin_popcount(unsigned(m)));
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return _mm512_mask_blend_epi32(m, b, a);
    }

    static std::int32_t hadd(register_type a) noexcept { return _mm512_reduce_add_epi32(a); }
    static std::int32_t hmin(register_type a) noexcept { return _mm512_reduce_min_epi32(a); }
    static std::int32_t hmax(register_type a) noexcept { return _mm512_reduce_max_epi32(a); }
};

} // namespace broadside::detail

#endif // AVX-512
