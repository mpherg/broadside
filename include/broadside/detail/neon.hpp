// broadside/detail/neon.hpp - AArch64 NEON specializations.
//
// 128-bit registers. Lane counts: float=4, double=2, int32_t=4.
// Mask type matches the natural integer register width (uint*x*_t).
// NEON has no scatter; we emulate via lane stores.
#pragma once

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))

#include <arm_neon.h>
#include <cstdint>
#include <cstring>

#include "broadside/concepts.hpp"
#include "broadside/detail/traits.hpp"

namespace broadside::detail {

// -------------------------------------------------------------------------
// float (4 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<float, neon_arch> {
    using register_type = float32x4_t;
    using mask_type     = uint32x4_t;
    static constexpr std::size_t lane_count = 4;

    static register_type broadcast(float x) noexcept { return vdupq_n_f32(x); }
    static register_type zero()              noexcept { return vdupq_n_f32(0.0f); }

    static register_type load_aligned  (const float* p) noexcept { return vld1q_f32(p); }
    static register_type load_unaligned(const float* p) noexcept { return vld1q_f32(p); }
    static void store_aligned  (float* p, register_type r) noexcept { vst1q_f32(p, r); }
    static void store_unaligned(float* p, register_type r) noexcept { vst1q_f32(p, r); }

    static register_type load_masked(const float* p, mask_type m, float fill) noexcept {
        register_type loaded = vld1q_f32(p);
        return vbslq_f32(m, loaded, vdupq_n_f32(fill));
    }
    static void store_masked(float* p, register_type r, mask_type m) noexcept {
        register_type cur = vld1q_f32(p);
        vst1q_f32(p, vbslq_f32(m, r, cur));
    }

    static register_type gather(const float* base, int32x4_t idx) noexcept {
        return (float32x4_t){
            base[vgetq_lane_s32(idx, 0)],
            base[vgetq_lane_s32(idx, 1)],
            base[vgetq_lane_s32(idx, 2)],
            base[vgetq_lane_s32(idx, 3)],
        };
    }
    static void scatter(float* base, int32x4_t idx, register_type r) noexcept {
        base[vgetq_lane_s32(idx, 0)] = vgetq_lane_f32(r, 0);
        base[vgetq_lane_s32(idx, 1)] = vgetq_lane_f32(r, 1);
        base[vgetq_lane_s32(idx, 2)] = vgetq_lane_f32(r, 2);
        base[vgetq_lane_s32(idx, 3)] = vgetq_lane_f32(r, 3);
    }

    static float get(register_type r, std::size_t i) noexcept {
        float v[4]; vst1q_f32(v, r); return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return vaddq_f32(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return vsubq_f32(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return vmulq_f32(a, b); }
    static register_type div(register_type a, register_type b) noexcept { return vdivq_f32(a, b); }
    static register_type neg(register_type a) noexcept { return vnegq_f32(a); }
    static register_type abs(register_type a) noexcept { return vabsq_f32(a); }
    static register_type min(register_type a, register_type b) noexcept { return vminq_f32(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return vmaxq_f32(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
        return vfmaq_f32(c, a, b);
    }
    static register_type sqrt(register_type a) noexcept { return vsqrtq_f32(a); }

    static register_type bit_and(register_type a, register_type b) noexcept {
        return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
    }
    static register_type bit_or(register_type a, register_type b) noexcept {
        return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
    }
    static register_type bit_xor(register_type a, register_type b) noexcept {
        return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
    }
    static register_type bit_not(register_type a) noexcept {
        return vreinterpretq_f32_u32(vmvnq_u32(vreinterpretq_u32_f32(a)));
    }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return vceqq_f32(a, b); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept { return vmvnq_u32(vceqq_f32(a, b)); }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return vcltq_f32(a, b); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return vcleq_f32(a, b); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return vcgtq_f32(a, b); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return vcgeq_f32(a, b); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return vandq_u32(a, b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return vorrq_u32(a, b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return veorq_u32(a, b); }
    static mask_type mask_not(mask_type a) noexcept { return vmvnq_u32(a); }
    static bool mask_all (mask_type m) noexcept { return vminvq_u32(m) == 0xFFFFFFFFu; }
    static bool mask_any (mask_type m) noexcept { return vmaxvq_u32(m) != 0; }
    static bool mask_none(mask_type m) noexcept { return vmaxvq_u32(m) == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        uint32_t v[4]; vst1q_u32(v, m);
        std::size_t c = 0;
        for (int i = 0; i < 4; ++i) c += v[i] ? 1 : 0;
        return c;
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return vbslq_f32(m, a, b);
    }

    static float hadd(register_type a) noexcept { return vaddvq_f32(a); }
    static float hmin(register_type a) noexcept { return vminvq_f32(a); }
    static float hmax(register_type a) noexcept { return vmaxvq_f32(a); }
};

// -------------------------------------------------------------------------
// double (2 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<double, neon_arch> {
    using register_type = float64x2_t;
    using mask_type     = uint64x2_t;
    static constexpr std::size_t lane_count = 2;

    static register_type broadcast(double x) noexcept { return vdupq_n_f64(x); }
    static register_type zero()               noexcept { return vdupq_n_f64(0.0); }

    static register_type load_aligned  (const double* p) noexcept { return vld1q_f64(p); }
    static register_type load_unaligned(const double* p) noexcept { return vld1q_f64(p); }
    static void store_aligned  (double* p, register_type r) noexcept { vst1q_f64(p, r); }
    static void store_unaligned(double* p, register_type r) noexcept { vst1q_f64(p, r); }

    static register_type load_masked(const double* p, mask_type m, double fill) noexcept {
        register_type loaded = vld1q_f64(p);
        return vbslq_f64(m, loaded, vdupq_n_f64(fill));
    }
    static void store_masked(double* p, register_type r, mask_type m) noexcept {
        register_type cur = vld1q_f64(p);
        vst1q_f64(p, vbslq_f64(m, r, cur));
    }

    static register_type gather(const double* base, int64x2_t idx) noexcept {
        return (float64x2_t){ base[vgetq_lane_s64(idx, 0)], base[vgetq_lane_s64(idx, 1)] };
    }
    static void scatter(double* base, int64x2_t idx, register_type r) noexcept {
        base[vgetq_lane_s64(idx, 0)] = vgetq_lane_f64(r, 0);
        base[vgetq_lane_s64(idx, 1)] = vgetq_lane_f64(r, 1);
    }

    static double get(register_type r, std::size_t i) noexcept {
        double v[2]; vst1q_f64(v, r); return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return vaddq_f64(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return vsubq_f64(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return vmulq_f64(a, b); }
    static register_type div(register_type a, register_type b) noexcept { return vdivq_f64(a, b); }
    static register_type neg(register_type a) noexcept { return vnegq_f64(a); }
    static register_type abs(register_type a) noexcept { return vabsq_f64(a); }
    static register_type min(register_type a, register_type b) noexcept { return vminq_f64(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return vmaxq_f64(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
        return vfmaq_f64(c, a, b);
    }
    static register_type sqrt(register_type a) noexcept { return vsqrtq_f64(a); }

    static register_type bit_and(register_type a, register_type b) noexcept {
        return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
    }
    static register_type bit_or(register_type a, register_type b) noexcept {
        return vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
    }
    static register_type bit_xor(register_type a, register_type b) noexcept {
        return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
    }
    static register_type bit_not(register_type a) noexcept {
        uint64x2_t bits = vreinterpretq_u64_f64(a);
        return vreinterpretq_f64_u64(veorq_u64(bits, vdupq_n_u64(~uint64_t(0))));
    }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return vceqq_f64(a, b); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept {
        return veorq_u64(vceqq_f64(a, b), vdupq_n_u64(~uint64_t(0)));
    }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return vcltq_f64(a, b); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return vcleq_f64(a, b); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return vcgtq_f64(a, b); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return vcgeq_f64(a, b); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return vandq_u64(a, b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return vorrq_u64(a, b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return veorq_u64(a, b); }
    static mask_type mask_not(mask_type a) noexcept {
        return veorq_u64(a, vdupq_n_u64(~uint64_t(0)));
    }
    static bool mask_all (mask_type m) noexcept {
        uint64_t v[2]; vst1q_u64(v, m);
        return v[0] == ~uint64_t(0) && v[1] == ~uint64_t(0);
    }
    static bool mask_any (mask_type m) noexcept {
        uint64_t v[2]; vst1q_u64(v, m);
        return v[0] != 0 || v[1] != 0;
    }
    static bool mask_none(mask_type m) noexcept { return !mask_any(m); }
    static std::size_t mask_popcount(mask_type m) noexcept {
        uint64_t v[2]; vst1q_u64(v, m);
        return (v[0] ? 1u : 0u) + (v[1] ? 1u : 0u);
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return vbslq_f64(m, a, b);
    }

    static double hadd(register_type a) noexcept { return vaddvq_f64(a); }
    static double hmin(register_type a) noexcept { return vminvq_f64(a); }
    static double hmax(register_type a) noexcept { return vmaxvq_f64(a); }
};

// -------------------------------------------------------------------------
// int32_t (4 lanes)
// -------------------------------------------------------------------------
template <>
struct kernel<std::int32_t, neon_arch> {
    using register_type = int32x4_t;
    using mask_type     = uint32x4_t;
    static constexpr std::size_t lane_count = 4;

    static register_type broadcast(std::int32_t x) noexcept { return vdupq_n_s32(x); }
    static register_type zero()                    noexcept { return vdupq_n_s32(0); }

    static register_type load_aligned  (const std::int32_t* p) noexcept { return vld1q_s32(p); }
    static register_type load_unaligned(const std::int32_t* p) noexcept { return vld1q_s32(p); }
    static void store_aligned  (std::int32_t* p, register_type r) noexcept { vst1q_s32(p, r); }
    static void store_unaligned(std::int32_t* p, register_type r) noexcept { vst1q_s32(p, r); }

    static register_type load_masked(const std::int32_t* p, mask_type m, std::int32_t fill) noexcept {
        register_type loaded = vld1q_s32(p);
        return vbslq_s32(m, loaded, vdupq_n_s32(fill));
    }
    static void store_masked(std::int32_t* p, register_type r, mask_type m) noexcept {
        register_type cur = vld1q_s32(p);
        vst1q_s32(p, vbslq_s32(m, r, cur));
    }

    static register_type gather(const std::int32_t* base, int32x4_t idx) noexcept {
        return (int32x4_t){
            base[vgetq_lane_s32(idx, 0)],
            base[vgetq_lane_s32(idx, 1)],
            base[vgetq_lane_s32(idx, 2)],
            base[vgetq_lane_s32(idx, 3)],
        };
    }
    static void scatter(std::int32_t* base, int32x4_t idx, register_type r) noexcept {
        base[vgetq_lane_s32(idx, 0)] = vgetq_lane_s32(r, 0);
        base[vgetq_lane_s32(idx, 1)] = vgetq_lane_s32(r, 1);
        base[vgetq_lane_s32(idx, 2)] = vgetq_lane_s32(r, 2);
        base[vgetq_lane_s32(idx, 3)] = vgetq_lane_s32(r, 3);
    }

    static std::int32_t get(register_type r, std::size_t i) noexcept {
        std::int32_t v[4]; vst1q_s32(v, r); return v[i];
    }

    static register_type add(register_type a, register_type b) noexcept { return vaddq_s32(a, b); }
    static register_type sub(register_type a, register_type b) noexcept { return vsubq_s32(a, b); }
    static register_type mul(register_type a, register_type b) noexcept { return vmulq_s32(a, b); }
    static register_type div(register_type a, register_type b) noexcept {
        std::int32_t va[4], vb[4];
        vst1q_s32(va, a); vst1q_s32(vb, b);
        for (int i = 0; i < 4; ++i) va[i] /= vb[i];
        return vld1q_s32(va);
    }
    static register_type neg(register_type a) noexcept { return vnegq_s32(a); }
    static register_type abs(register_type a) noexcept { return vabsq_s32(a); }
    static register_type min(register_type a, register_type b) noexcept { return vminq_s32(a, b); }
    static register_type max(register_type a, register_type b) noexcept { return vmaxq_s32(a, b); }
    static register_type fma(register_type a, register_type b, register_type c) noexcept {
        return vmlaq_s32(c, a, b);
    }

    static register_type bit_and(register_type a, register_type b) noexcept { return vandq_s32(a, b); }
    static register_type bit_or (register_type a, register_type b) noexcept { return vorrq_s32(a, b); }
    static register_type bit_xor(register_type a, register_type b) noexcept { return veorq_s32(a, b); }
    static register_type bit_not(register_type a) noexcept { return vmvnq_s32(a); }
    static register_type shl(register_type a, int n) noexcept { return vshlq_s32(a, vdupq_n_s32(n)); }
    static register_type shr(register_type a, int n) noexcept { return vshlq_s32(a, vdupq_n_s32(-n)); }

    static mask_type cmp_eq(register_type a, register_type b) noexcept { return vceqq_s32(a, b); }
    static mask_type cmp_ne(register_type a, register_type b) noexcept { return vmvnq_u32(vceqq_s32(a, b)); }
    static mask_type cmp_lt(register_type a, register_type b) noexcept { return vcltq_s32(a, b); }
    static mask_type cmp_le(register_type a, register_type b) noexcept { return vcleq_s32(a, b); }
    static mask_type cmp_gt(register_type a, register_type b) noexcept { return vcgtq_s32(a, b); }
    static mask_type cmp_ge(register_type a, register_type b) noexcept { return vcgeq_s32(a, b); }

    static mask_type mask_and(mask_type a, mask_type b) noexcept { return vandq_u32(a, b); }
    static mask_type mask_or (mask_type a, mask_type b) noexcept { return vorrq_u32(a, b); }
    static mask_type mask_xor(mask_type a, mask_type b) noexcept { return veorq_u32(a, b); }
    static mask_type mask_not(mask_type a) noexcept { return vmvnq_u32(a); }
    static bool mask_all (mask_type m) noexcept { return vminvq_u32(m) == 0xFFFFFFFFu; }
    static bool mask_any (mask_type m) noexcept { return vmaxvq_u32(m) != 0; }
    static bool mask_none(mask_type m) noexcept { return vmaxvq_u32(m) == 0; }
    static std::size_t mask_popcount(mask_type m) noexcept {
        uint32_t v[4]; vst1q_u32(v, m);
        std::size_t c = 0;
        for (int i = 0; i < 4; ++i) c += v[i] ? 1 : 0;
        return c;
    }

    static register_type select(mask_type m, register_type a, register_type b) noexcept {
        return vbslq_s32(m, a, b);
    }

    static std::int32_t hadd(register_type a) noexcept { return vaddvq_s32(a); }
    static std::int32_t hmin(register_type a) noexcept { return vminvq_s32(a); }
    static std::int32_t hmax(register_type a) noexcept { return vmaxvq_s32(a); }
};

} // namespace broadside::detail

#endif // __ARM_NEON && __aarch64__
