// broadside/detail/avx2.hpp - AVX2 specializations of kernel<T, avx2_arch>.
//
// 256-bit registers. Lane counts: float=8, double=4, int32_t=8.
// Mask type matches the natural compare result type (__m256 / __m256d /
// __m256i) - we cast bits when handing masks to mask-load/store intrinsics.
//
// Scatter is emulated lane-by-lane (no AVX2 scatter exists; that's an AVX-512
// feature). Gather uses the i32gather family.
#pragma once

#if defined(__AVX2__)

#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "broadside/concepts.hpp"
#include "broadside/detail/traits.hpp"

namespace broadside::detail {

// -------------------------------------------------------------------------
// float (8 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<float, avx2_arch> {
    using register_type = __m256;
    using mask_type     = __m256;
    static constexpr std::size_t lane_count = 8;

    static register_type broadcast(float x)  noexcept { return _mm256_set1_ps(x); }
    static register_type zero()              noexcept { return _mm256_setzero_ps(); }

    static register_type load_aligned(const float* p)   noexcept { return _mm256_load_ps(p); }
    static register_type load_unaligned(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static void store_aligned  (float* p, register_type r) noexcept { _mm256_store_ps (p, r); }
    static void store_unaligned(float* p, register_type r) noexcept { _mm256_storeu_ps(p, r); }

    static register_type load_masked(const float* p, mask_type m, float fill) noexcept {
        __m256 loaded = _mm256_maskload_ps(p, _mm256_castps_si256(m));
        return _mm256_blendv_ps(_mm256_set1_ps(fill), loaded, m);
    }
    static void store_masked(float* p, register_type r, mask_type m) noexcept {
        _mm256_maskstore_ps(p, _mm256_castps_si256(m), r);
    }

    static register_type gather(const float* base, __m256i idx) noexcept {
        return _mm256_i32gather_ps(base, idx, 4);
    }
    static void scatter(float* base, __m256i idx, register_type r) noexcept {
        alignas(32) std::int32_t i[8];
        alignas(32) float        v[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(i), idx);
        _mm256_store_ps(v, r);
        for (int k = 0; k < 8; ++k) base[i[k]] = v[k];
    }

    static float get(register_type r, std::size_t i) noexcept {
        alignas(32) float v[8];
        _mm256_store_ps(v, r);
        return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return _mm256_add_ps(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return _mm256_sub_ps(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return _mm256_mul_ps(a, b); }
    static register_type div(register_type a, register_type b) noexcept { return _mm256_div_ps(a, b); }
    static register_type neg(register_type a)                  noexcept {
        return _mm256_xor_ps(a, _mm256_set1_ps(-0.0f));
    }
    static register_type abs(register_type a) noexcept {
        return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a);
    }
    static register_type min(register_type a, register_type b) noexcept { return _mm256_min_ps(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return _mm256_max_ps(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
    #if defined(__FMA__)
        return _mm256_fmadd_ps(a, b, c);
    #else
        return _mm256_add_ps(_mm256_mul_ps(a, b), c);
    #endif
    }
    static register_type sqrt(register_type a) noexcept { return _mm256_sqrt_ps(a); }

    static register_type bit_and(register_type a, register_type b) noexcept { return _mm256_and_ps(a, b); }
    static register_type bit_or (register_type a, register_type b) noexcept { return _mm256_or_ps (a, b); }
    static register_type bit_xor(register_type a, register_type b) noexcept { return _mm256_xor_ps(a, b); }
    static register_type bit_not(register_type a) noexcept {
        const __m256 all_ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        return _mm256_xor_ps(a, all_ones);
    }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return _mm256_cmp_ps(a, b, _CMP_EQ_OQ); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept { return _mm256_cmp_ps(a, b, _CMP_NEQ_UQ); }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return _mm256_cmp_ps(a, b, _CMP_LE_OQ); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return _mm256_and_ps(a, b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return _mm256_or_ps (a, b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return _mm256_xor_ps(a, b); }
    static mask_type mask_not(mask_type a) noexcept {
        return _mm256_xor_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
    }
    static int  mask_movemask(mask_type m) noexcept { return _mm256_movemask_ps(m); }
    static bool mask_all (mask_type m) noexcept { return mask_movemask(m) == 0xFF; }
    static bool mask_any (mask_type m) noexcept { return mask_movemask(m) != 0; }
    static bool mask_none(mask_type m) noexcept { return mask_movemask(m) == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        return std::size_t(__builtin_popcount(mask_movemask(m)));
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return _mm256_blendv_ps(b, a, m);
    }

    static float hadd(register_type a) noexcept {
        __m128 lo  = _mm256_castps256_ps128(a);
        __m128 hi  = _mm256_extractf128_ps(a, 1);
        __m128 s   = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    }
    static float hmin(register_type a) noexcept {
        alignas(32) float v[8];
        _mm256_store_ps(v, a);
        float m = v[0];
        for (int i = 1; i < 8; ++i) if (v[i] < m) m = v[i];
        return m;
    }
    static float hmax(register_type a) noexcept {
        alignas(32) float v[8];
        _mm256_store_ps(v, a);
        float m = v[0];
        for (int i = 1; i < 8; ++i) if (v[i] > m) m = v[i];
        return m;
    }
};

// -------------------------------------------------------------------------
// double (4 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<double, avx2_arch> {
    using register_type = __m256d;
    using mask_type     = __m256d;
    static constexpr std::size_t lane_count = 4;

    static register_type broadcast(double x) noexcept { return _mm256_set1_pd(x); }
    static register_type zero()              noexcept { return _mm256_setzero_pd(); }

    static register_type load_aligned  (const double* p) noexcept { return _mm256_load_pd (p); }
    static register_type load_unaligned(const double* p) noexcept { return _mm256_loadu_pd(p); }
    static void store_aligned  (double* p, register_type r) noexcept { _mm256_store_pd (p, r); }
    static void store_unaligned(double* p, register_type r) noexcept { _mm256_storeu_pd(p, r); }

    static register_type load_masked(const double* p, mask_type m, double fill) noexcept {
        __m256d loaded = _mm256_maskload_pd(p, _mm256_castpd_si256(m));
        return _mm256_blendv_pd(_mm256_set1_pd(fill), loaded, m);
    }
    static void store_masked(double* p, register_type r, mask_type m) noexcept {
        _mm256_maskstore_pd(p, _mm256_castpd_si256(m), r);
    }

    static register_type gather(const double* base, __m128i idx) noexcept {
        return _mm256_i32gather_pd(base, idx, 8);
    }
    static void scatter(double* base, __m128i idx, register_type r) noexcept {
        alignas(16) std::int32_t i[4];
        alignas(32) double       v[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(i), idx);
        _mm256_store_pd(v, r);
        for (int k = 0; k < 4; ++k) base[i[k]] = v[k];
    }

    static double get(register_type r, std::size_t i) noexcept {
        alignas(32) double v[4];
        _mm256_store_pd(v, r);
        return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return _mm256_add_pd(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return _mm256_sub_pd(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return _mm256_mul_pd(a, b); }
    static register_type div(register_type a, register_type b) noexcept { return _mm256_div_pd(a, b); }
    static register_type neg(register_type a) noexcept {
        return _mm256_xor_pd(a, _mm256_set1_pd(-0.0));
    }
    static register_type abs(register_type a) noexcept {
        return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a);
    }
    static register_type min(register_type a, register_type b) noexcept { return _mm256_min_pd(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return _mm256_max_pd(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
    #if defined(__FMA__)
        return _mm256_fmadd_pd(a, b, c);
    #else
        return _mm256_add_pd(_mm256_mul_pd(a, b), c);
    #endif
    }
    static register_type sqrt(register_type a) noexcept { return _mm256_sqrt_pd(a); }

    static register_type bit_and(register_type a, register_type b) noexcept { return _mm256_and_pd(a, b); }
    static register_type bit_or (register_type a, register_type b) noexcept { return _mm256_or_pd (a, b); }
    static register_type bit_xor(register_type a, register_type b) noexcept { return _mm256_xor_pd(a, b); }
    static register_type bit_not(register_type a) noexcept {
        const __m256d all_ones = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        return _mm256_xor_pd(a, all_ones);
    }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept { return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ); }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return _mm256_and_pd(a, b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return _mm256_or_pd (a, b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return _mm256_xor_pd(a, b); }
    static mask_type mask_not(mask_type a) noexcept {
        return _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
    }
    static int  mask_movemask(mask_type m) noexcept { return _mm256_movemask_pd(m); }
    static bool mask_all (mask_type m) noexcept { return mask_movemask(m) == 0xF; }
    static bool mask_any (mask_type m) noexcept { return mask_movemask(m) != 0; }
    static bool mask_none(mask_type m) noexcept { return mask_movemask(m) == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        return std::size_t(__builtin_popcount(mask_movemask(m)));
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return _mm256_blendv_pd(b, a, m);
    }

    static double hadd(register_type a) noexcept {
        __m128d lo = _mm256_castpd256_pd128(a);
        __m128d hi = _mm256_extractf128_pd(a, 1);
        __m128d s  = _mm_add_pd(lo, hi);
        s = _mm_hadd_pd(s, s);
        return _mm_cvtsd_f64(s);
    }
    static double hmin(register_type a) noexcept {
        alignas(32) double v[4];
        _mm256_store_pd(v, a);
        double m = v[0];
        for (int i = 1; i < 4; ++i) if (v[i] < m) m = v[i];
        return m;
    }
    static double hmax(register_type a) noexcept {
        alignas(32) double v[4];
        _mm256_store_pd(v, a);
        double m = v[0];
        for (int i = 1; i < 4; ++i) if (v[i] > m) m = v[i];
        return m;
    }
};

// -------------------------------------------------------------------------
// int32_t (8 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<std::int32_t, avx2_arch> {
    using register_type = __m256i;
    using mask_type     = __m256i;
    static constexpr std::size_t lane_count = 8;

    static register_type broadcast(std::int32_t x) noexcept { return _mm256_set1_epi32(x); }
    static register_type zero()                    noexcept { return _mm256_setzero_si256(); }

    static register_type load_aligned  (const std::int32_t* p) noexcept {
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
    }
    static register_type load_unaligned(const std::int32_t* p) noexcept {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void store_aligned(std::int32_t* p, register_type r) noexcept {
        _mm256_store_si256(reinterpret_cast<__m256i*>(p), r);
    }
    static void store_unaligned(std::int32_t* p, register_type r) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), r);
    }

    static register_type load_masked(const std::int32_t* p, mask_type m, std::int32_t fill) noexcept {
        __m256i loaded = _mm256_maskload_epi32(p, m);
        return _mm256_blendv_epi8(_mm256_set1_epi32(fill), loaded, m);
    }
    static void store_masked(std::int32_t* p, register_type r, mask_type m) noexcept {
        _mm256_maskstore_epi32(p, m, r);
    }

    static register_type gather(const std::int32_t* base, __m256i idx) noexcept {
        return _mm256_i32gather_epi32(base, idx, 4);
    }
    static void scatter(std::int32_t* base, __m256i idx, register_type r) noexcept {
        alignas(32) std::int32_t i[8], v[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(i), idx);
        _mm256_store_si256(reinterpret_cast<__m256i*>(v), r);
        for (int k = 0; k < 8; ++k) base[i[k]] = v[k];
    }

    static std::int32_t get(register_type r, std::size_t i) noexcept {
        alignas(32) std::int32_t v[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(v), r);
        return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return _mm256_add_epi32(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return _mm256_sub_epi32(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return _mm256_mullo_epi32(a, b); }
    static register_type div(register_type a, register_type b) noexcept {
        // No native integer division; scalar emulation.
        alignas(32) std::int32_t va[8], vb[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(va), a);
        _mm256_store_si256(reinterpret_cast<__m256i*>(vb), b);
        for (int k = 0; k < 8; ++k) va[k] /= vb[k];
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(va));
    }
    static register_type neg(register_type a) noexcept {
        return _mm256_sub_epi32(_mm256_setzero_si256(), a);
    }
    static register_type abs(register_type a) noexcept { return _mm256_abs_epi32(a); }
    static register_type min(register_type a, register_type b) noexcept { return _mm256_min_epi32(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return _mm256_max_epi32(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
        return _mm256_add_epi32(_mm256_mullo_epi32(a, b), c);
    }

    static register_type bit_and(register_type a, register_type b) noexcept { return _mm256_and_si256(a, b); }
    static register_type bit_or (register_type a, register_type b) noexcept { return _mm256_or_si256 (a, b); }
    static register_type bit_xor(register_type a, register_type b) noexcept { return _mm256_xor_si256(a, b); }
    static register_type bit_not(register_type a) noexcept {
        return _mm256_xor_si256(a, _mm256_set1_epi32(-1));
    }
    static register_type shl(register_type a, int n) noexcept { return _mm256_slli_epi32(a, n); }
    static register_type shr(register_type a, int n) noexcept { return _mm256_srai_epi32(a, n); }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return _mm256_cmpeq_epi32(a, b); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept {
        return _mm256_xor_si256(_mm256_cmpeq_epi32(a, b), _mm256_set1_epi32(-1));
    }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return _mm256_cmpgt_epi32(b, a); }
    static mask_type cmp_le(register_type a, register_type b) noexcept {
        return _mm256_xor_si256(_mm256_cmpgt_epi32(a, b), _mm256_set1_epi32(-1));
    }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return _mm256_cmpgt_epi32(a, b); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept {
        return _mm256_xor_si256(_mm256_cmpgt_epi32(b, a), _mm256_set1_epi32(-1));
    }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return _mm256_and_si256(a, b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return _mm256_or_si256 (a, b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return _mm256_xor_si256(a, b); }
    static mask_type mask_not(mask_type a) noexcept {
        return _mm256_xor_si256(a, _mm256_set1_epi32(-1));
    }
    static int  mask_movemask(mask_type m) noexcept {
        return _mm256_movemask_ps(_mm256_castsi256_ps(m));
    }
    static bool mask_all (mask_type m) noexcept { return mask_movemask(m) == 0xFF; }
    static bool mask_any (mask_type m) noexcept { return mask_movemask(m) != 0; }
    static bool mask_none(mask_type m) noexcept { return mask_movemask(m) == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        return std::size_t(__builtin_popcount(mask_movemask(m)));
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return _mm256_blendv_epi8(b, a, m);
    }

    static std::int32_t hadd(register_type a) noexcept {
        __m128i lo = _mm256_castsi256_si128(a);
        __m128i hi = _mm256_extracti128_si256(a, 1);
        __m128i s  = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        return _mm_cvtsi128_si32(s);
    }
    static std::int32_t hmin(register_type a) noexcept {
        alignas(32) std::int32_t v[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(v), a);
        std::int32_t m = v[0];
        for (int i = 1; i < 8; ++i) if (v[i] < m) m = v[i];
        return m;
    }
    static std::int32_t hmax(register_type a) noexcept {
        alignas(32) std::int32_t v[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(v), a);
        std::int32_t m = v[0];
        for (int i = 1; i < 8; ++i) if (v[i] > m) m = v[i];
        return m;
    }
};

} // namespace broadside::detail

#endif // __AVX2__
