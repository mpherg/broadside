// broadside/detail/scalar.hpp - Portable scalar fallback for all element
// types. Acts as the correctness reference for all SIMD backends.
//
// Lane count is chosen so every type occupies the same 16-byte virtual
// "register" (matching the smallest real SIMD width). This keeps semantics
// aligned with SSE2 / NEON so tests written against the scalar arch behave
// like their vector counterparts.
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "broadside/concepts.hpp"
#include "broadside/detail/traits.hpp"

namespace broadside::detail {

template <element_type T>
struct kernel<T, scalar_arch> {
    static constexpr std::size_t lane_count = 16 / sizeof(T);

    using register_type = std::array<T, lane_count>;
    using mask_type     = std::array<bool, lane_count>;

    // -------- construction --------
    static register_type broadcast(T x) noexcept {
        register_type r{};
        for (auto& v : r) v = x;
        return r;
    }
    static register_type zero() noexcept { return register_type{}; }

    // -------- load / store --------
    static register_type load_aligned(const T* p)   noexcept { return load_unaligned(p); }
    static register_type load_unaligned(const T* p) noexcept {
        register_type r{};
        std::memcpy(r.data(), p, sizeof(r));
        return r;
    }
    static void store_aligned(T* p, const register_type& r)   noexcept { store_unaligned(p, r); }
    static void store_unaligned(T* p, const register_type& r) noexcept {
        std::memcpy(p, r.data(), sizeof(r));
    }

    static register_type load_masked(const T* p, const mask_type& m, T fill) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = m[i] ? p[i] : fill;
        return r;
    }
    static void store_masked(T* p, const register_type& r, const mask_type& m) noexcept {
        for (std::size_t i = 0; i < lane_count; ++i) if (m[i]) p[i] = r[i];
    }

    template <typename Idx>
    static register_type gather(const T* base, const std::array<Idx, lane_count>& idx) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = base[idx[i]];
        return r;
    }
    template <typename Idx>
    static void scatter(T* base, const std::array<Idx, lane_count>& idx,
                        const register_type& r) noexcept {
        for (std::size_t i = 0; i < lane_count; ++i) base[idx[i]] = r[i];
    }

    // -------- lane access --------
    static T get(const register_type& r, std::size_t i) noexcept { return r[i]; }
    static register_type set(register_type r, std::size_t i, T v) noexcept {
        r[i] = v; return r;
    }

    // -------- arithmetic --------
    static register_type add(const register_type& a, const register_type& b) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(a[i] + b[i]);
        return r;
    }
    static register_type sub(const register_type& a, const register_type& b) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(a[i] - b[i]);
        return r;
    }
    static register_type mul(const register_type& a, const register_type& b) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(a[i] * b[i]);
        return r;
    }
    static register_type div(const register_type& a, const register_type& b) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(a[i] / b[i]);
        return r;
    }
    static register_type neg(const register_type& a) noexcept {
        register_type r{};
        if constexpr (std::is_signed_v<T> || std::is_floating_point_v<T>) {
            for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(-a[i]);
        } else {
            // Two's complement negation for unsigned (matches SIMD behaviour).
            for (std::size_t i = 0; i < lane_count; ++i)
                r[i] = T(~a[i] + T(1));
        }
        return r;
    }
    static register_type abs(const register_type& a) noexcept {
        register_type r{};
        if constexpr (std::is_floating_point_v<T>) {
            for (std::size_t i = 0; i < lane_count; ++i) r[i] = std::fabs(a[i]);
        } else if constexpr (std::is_signed_v<T>) {
            for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(a[i] < 0 ? -a[i] : a[i]);
        } else {
            return a;
        }
        return r;
    }
    static register_type min(const register_type& a, const register_type& b) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = a[i] < b[i] ? a[i] : b[i];
        return r;
    }
    static register_type max(const register_type& a, const register_type& b) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = a[i] > b[i] ? a[i] : b[i];
        return r;
    }
    static register_type fma(const register_type& a, const register_type& b,
                             const register_type& c) noexcept {
        register_type r{};
        if constexpr (std::is_floating_point_v<T>) {
            for (std::size_t i = 0; i < lane_count; ++i) r[i] = std::fma(a[i], b[i], c[i]);
        } else {
            for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(a[i] * b[i] + c[i]);
        }
        return r;
    }
    static register_type sqrt(const register_type& a) noexcept
        requires std::is_floating_point_v<T>
    {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = std::sqrt(a[i]);
        return r;
    }

    // -------- bitwise (treat as raw bits even for floats) --------
    template <typename Op>
    static register_type bitwise(const register_type& a, const register_type& b, Op op) noexcept {
        register_type r{};
        using U = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                  std::conditional_t<sizeof(T) == 2, std::uint16_t,
                  std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;
        for (std::size_t i = 0; i < lane_count; ++i) {
            U ua, ub;
            std::memcpy(&ua, &a[i], sizeof(U));
            std::memcpy(&ub, &b[i], sizeof(U));
            U uo = op(ua, ub);
            std::memcpy(&r[i], &uo, sizeof(U));
        }
        return r;
    }
    static register_type bit_and(const register_type& a, const register_type& b) noexcept {
        return bitwise(a, b, [](auto x, auto y) { return x & y; });
    }
    static register_type bit_or(const register_type& a, const register_type& b) noexcept {
        return bitwise(a, b, [](auto x, auto y) { return x | y; });
    }
    static register_type bit_xor(const register_type& a, const register_type& b) noexcept {
        return bitwise(a, b, [](auto x, auto y) { return x ^ y; });
    }
    static register_type bit_not(const register_type& a) noexcept {
        return bitwise(a, a, [](auto x, auto) { return ~x; });
    }

    // -------- shifts (integral only) --------
    static register_type shl(const register_type& a, int n) noexcept
        requires std::is_integral_v<T>
    {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i)
            r[i] = T(static_cast<std::make_unsigned_t<T>>(a[i]) << n);
        return r;
    }
    static register_type shr(const register_type& a, int n) noexcept
        requires std::is_integral_v<T>
    {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = T(a[i] >> n);
        return r;
    }

    // -------- comparisons (return mask_type) --------
    static mask_type cmp_eq(const register_type& a, const register_type& b) noexcept {
        mask_type m{};
        for (std::size_t i = 0; i < lane_count; ++i) m[i] = a[i] == b[i];
        return m;
    }
    static mask_type cmp_ne(const register_type& a, const register_type& b) noexcept {
        mask_type m{};
        for (std::size_t i = 0; i < lane_count; ++i) m[i] = a[i] != b[i];
        return m;
    }
    static mask_type cmp_lt(const register_type& a, const register_type& b) noexcept {
        mask_type m{};
        for (std::size_t i = 0; i < lane_count; ++i) m[i] = a[i] < b[i];
        return m;
    }
    static mask_type cmp_le(const register_type& a, const register_type& b) noexcept {
        mask_type m{};
        for (std::size_t i = 0; i < lane_count; ++i) m[i] = a[i] <= b[i];
        return m;
    }
    static mask_type cmp_gt(const register_type& a, const register_type& b) noexcept {
        mask_type m{};
        for (std::size_t i = 0; i < lane_count; ++i) m[i] = a[i] > b[i];
        return m;
    }
    static mask_type cmp_ge(const register_type& a, const register_type& b) noexcept {
        mask_type m{};
        for (std::size_t i = 0; i < lane_count; ++i) m[i] = a[i] >= b[i];
        return m;
    }

    // -------- mask ops --------
    static mask_type mask_and(const mask_type& a, const mask_type& b) noexcept {
        mask_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = a[i] && b[i];
        return r;
    }
    static mask_type mask_or(const mask_type& a, const mask_type& b) noexcept {
        mask_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = a[i] || b[i];
        return r;
    }
    static mask_type mask_xor(const mask_type& a, const mask_type& b) noexcept {
        mask_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = a[i] != b[i];
        return r;
    }
    static mask_type mask_not(const mask_type& a) noexcept {
        mask_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = !a[i];
        return r;
    }
    static bool mask_all(const mask_type& m) noexcept {
        for (auto v : m) if (!v) return false;
        return true;
    }
    static bool mask_any(const mask_type& m) noexcept {
        for (auto v : m) if (v)  return true;
        return false;
    }
    static bool mask_none(const mask_type& m) noexcept { return !mask_any(m); }
    static std::size_t mask_popcount(const mask_type& m) noexcept {
        std::size_t c = 0;
        for (auto v : m) c += v ? 1 : 0;
        return c;
    }

    // -------- select (a if mask else b) --------
    static register_type select(const mask_type& m,
                                const register_type& a,
                                const register_type& b) noexcept {
        register_type r{};
        for (std::size_t i = 0; i < lane_count; ++i) r[i] = m[i] ? a[i] : b[i];
        return r;
    }

    // -------- horizontal reductions --------
    static T hadd(const register_type& a) noexcept {
        T acc{};
        for (auto v : a) acc = T(acc + v);
        return acc;
    }
    static T hmin(const register_type& a) noexcept {
        T m = a[0];
        for (std::size_t i = 1; i < lane_count; ++i) if (a[i] < m) m = a[i];
        return m;
    }
    static T hmax(const register_type& a) noexcept {
        T m = a[0];
        for (std::size_t i = 1; i < lane_count; ++i) if (a[i] > m) m = a[i];
        return m;
    }
};

} // namespace broadside::detail
