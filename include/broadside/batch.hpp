// broadside/batch.hpp - The user-facing batch<T, Arch> and batch_bool<T, Arch>
// classes, plus operator overloads and free functions.
//
// `batch<T, Arch>` is a value-type wrapping a native SIMD register.
// `Arch` defaults to the widest available on the target; if the requested
// (T, Arch) is not implemented natively, the impl transparently falls back
// to scalar_arch via pick_arch_t<>.
//
// Design notes:
//   * Trivially copyable - registers pass through ABI in vector registers.
//   * Construction broadcasts a scalar; load/store are explicit named ctors
//     so memory traffic is never accidental.
//   * Operators are friends so ADL works with both batch and scalar operands.
//   * Free functions (broadside::min, etc) mirror std:: names where applicable.
#pragma once

#include <cstddef>
#include <type_traits>

#include "broadside/arch.hpp"
#include "broadside/concepts.hpp"
#include "broadside/detail/traits.hpp"

// Backend headers - guarded by their own ifdefs so this header is portable.
#include "broadside/detail/scalar.hpp"
#include "broadside/detail/avx2.hpp"
#include "broadside/detail/avx512.hpp"
#include "broadside/detail/neon.hpp"

namespace broadside {

template <element_type T, arch_tag Arch = default_arch> class batch;

// =============================================================================
// batch_bool<T, Arch>
// =============================================================================
template <element_type T, arch_tag Arch = default_arch>
class batch_bool {
public:
    using arch_type     = detail::pick_arch_t<T, Arch>;
    using kernel_type   = detail::kernel<T, arch_type>;
    using register_type = typename kernel_type::mask_type;

    static constexpr std::size_t size = kernel_type::lane_count;

    constexpr batch_bool() noexcept = default;
    constexpr batch_bool(register_type r) noexcept : data_(r) {}

    constexpr register_type native() const noexcept { return data_; }

    // Reduction predicates.
    bool all()  const noexcept { return kernel_type::mask_all (data_); }
    bool any()  const noexcept { return kernel_type::mask_any (data_); }
    bool none() const noexcept { return kernel_type::mask_none(data_); }
    std::size_t count() const noexcept { return kernel_type::mask_popcount(data_); }

    // Per-lane access (slow path, mostly for tests).
    bool get(std::size_t i) const noexcept;

    // Logical ops.
    friend batch_bool operator&(batch_bool a, batch_bool b) noexcept {
        return batch_bool{kernel_type::mask_and(a.data_, b.data_)};
    }
    friend batch_bool operator|(batch_bool a, batch_bool b) noexcept {
        return batch_bool{kernel_type::mask_or(a.data_, b.data_)};
    }
    friend batch_bool operator^(batch_bool a, batch_bool b) noexcept {
        return batch_bool{kernel_type::mask_xor(a.data_, b.data_)};
    }
    friend batch_bool operator~(batch_bool a) noexcept {
        return batch_bool{kernel_type::mask_not(a.data_)};
    }
    friend batch_bool operator!(batch_bool a) noexcept { return ~a; }

    batch_bool& operator&=(batch_bool b) noexcept { *this = *this & b; return *this; }
    batch_bool& operator|=(batch_bool b) noexcept { *this = *this | b; return *this; }
    batch_bool& operator^=(batch_bool b) noexcept { *this = *this ^ b; return *this; }

private:
    register_type data_{};
};

// =============================================================================
// batch<T, Arch>
// =============================================================================
template <element_type T, arch_tag Arch>
class batch {
public:
    using value_type    = T;
    using requested_arch = Arch;
    using arch_type     = detail::pick_arch_t<T, Arch>;
    using kernel_type   = detail::kernel<T, arch_type>;
    using register_type = typename kernel_type::register_type;
    using mask_type     = batch_bool<T, Arch>;

    static constexpr std::size_t size      = kernel_type::lane_count;
    static constexpr std::size_t alignment = sizeof(register_type);

    // ---- construction ----
    constexpr batch() noexcept = default;
    constexpr batch(register_type r) noexcept : data_(r) {}
    explicit batch(T scalar) noexcept : data_(kernel_type::broadcast(scalar)) {}

    static batch zero() noexcept { return batch{kernel_type::zero()}; }
    static batch broadcast(T x) noexcept { return batch{kernel_type::broadcast(x)}; }

    constexpr register_type native() const noexcept { return data_; }

    // ---- memory ----
    static batch load_aligned(const T* p) noexcept {
        return batch{kernel_type::load_aligned(p)};
    }
    static batch load_unaligned(const T* p) noexcept {
        return batch{kernel_type::load_unaligned(p)};
    }
    static batch load_masked(const T* p, mask_type m, T fill = T{}) noexcept {
        return batch{kernel_type::load_masked(p, m.native(), fill)};
    }
    void store_aligned  (T* p) const noexcept { kernel_type::store_aligned  (p, data_); }
    void store_unaligned(T* p) const noexcept { kernel_type::store_unaligned(p, data_); }
    void store_masked(T* p, mask_type m) const noexcept {
        kernel_type::store_masked(p, data_, m.native());
    }

    // Gather/scatter take indices in the kernel's native index register form.
    template <typename Idx>
    static batch gather(const T* base, Idx idx) noexcept {
        return batch{kernel_type::gather(base, idx)};
    }
    template <typename Idx>
    void scatter(T* base, Idx idx) const noexcept {
        kernel_type::scatter(base, idx, data_);
    }

    // ---- lane access (slow path) ----
    T get(std::size_t i) const noexcept { return kernel_type::get(data_, i); }

    // ---- arithmetic operators ----
    friend batch operator+(batch a, batch b) noexcept { return batch{kernel_type::add(a.data_, b.data_)}; }
    friend batch operator-(batch a, batch b) noexcept { return batch{kernel_type::sub(a.data_, b.data_)}; }
    friend batch operator*(batch a, batch b) noexcept { return batch{kernel_type::mul(a.data_, b.data_)}; }
    friend batch operator/(batch a, batch b) noexcept { return batch{kernel_type::div(a.data_, b.data_)}; }
    friend batch operator-(batch a)          noexcept { return batch{kernel_type::neg(a.data_)};        }

    batch& operator+=(batch b) noexcept { data_ = kernel_type::add(data_, b.data_); return *this; }
    batch& operator-=(batch b) noexcept { data_ = kernel_type::sub(data_, b.data_); return *this; }
    batch& operator*=(batch b) noexcept { data_ = kernel_type::mul(data_, b.data_); return *this; }
    batch& operator/=(batch b) noexcept { data_ = kernel_type::div(data_, b.data_); return *this; }

    // Mixed scalar/batch operators.
    friend batch operator+(batch a, T s) noexcept { return a + batch{s}; }
    friend batch operator-(batch a, T s) noexcept { return a - batch{s}; }
    friend batch operator*(batch a, T s) noexcept { return a * batch{s}; }
    friend batch operator/(batch a, T s) noexcept { return a / batch{s}; }
    friend batch operator+(T s, batch a) noexcept { return batch{s} + a; }
    friend batch operator-(T s, batch a) noexcept { return batch{s} - a; }
    friend batch operator*(T s, batch a) noexcept { return batch{s} * a; }
    friend batch operator/(T s, batch a) noexcept { return batch{s} / a; }

    // ---- bitwise ----
    friend batch operator&(batch a, batch b) noexcept { return batch{kernel_type::bit_and(a.data_, b.data_)}; }
    friend batch operator|(batch a, batch b) noexcept { return batch{kernel_type::bit_or (a.data_, b.data_)}; }
    friend batch operator^(batch a, batch b) noexcept { return batch{kernel_type::bit_xor(a.data_, b.data_)}; }
    friend batch operator~(batch a)          noexcept { return batch{kernel_type::bit_not(a.data_)};         }

    batch& operator&=(batch b) noexcept { data_ = kernel_type::bit_and(data_, b.data_); return *this; }
    batch& operator|=(batch b) noexcept { data_ = kernel_type::bit_or (data_, b.data_); return *this; }
    batch& operator^=(batch b) noexcept { data_ = kernel_type::bit_xor(data_, b.data_); return *this; }

    // ---- shifts (integral only) ----
    friend batch operator<<(batch a, int n) noexcept
        requires std::is_integral_v<T>
    { return batch{kernel_type::shl(a.data_, n)}; }
    friend batch operator>>(batch a, int n) noexcept
        requires std::is_integral_v<T>
    { return batch{kernel_type::shr(a.data_, n)}; }

    // ---- comparisons ----
    friend mask_type operator==(batch a, batch b) noexcept { return mask_type{kernel_type::cmp_eq(a.data_, b.data_)}; }
    friend mask_type operator!=(batch a, batch b) noexcept { return mask_type{kernel_type::cmp_ne(a.data_, b.data_)}; }
    friend mask_type operator< (batch a, batch b) noexcept { return mask_type{kernel_type::cmp_lt(a.data_, b.data_)}; }
    friend mask_type operator<=(batch a, batch b) noexcept { return mask_type{kernel_type::cmp_le(a.data_, b.data_)}; }
    friend mask_type operator> (batch a, batch b) noexcept { return mask_type{kernel_type::cmp_gt(a.data_, b.data_)}; }
    friend mask_type operator>=(batch a, batch b) noexcept { return mask_type{kernel_type::cmp_ge(a.data_, b.data_)}; }

private:
    register_type data_{};
};

// ---- batch_bool::get definition (depends on batch<T,Arch> being complete) ----
template <element_type T, arch_tag Arch>
bool batch_bool<T, Arch>::get(std::size_t i) const noexcept {
    // Build a select(true, false) batch of integer 0/1 and read lane i.
    // The trick: select(mask, ones, zeros) yields per-lane 1 or 0 in the
    // appropriate type. We materialise via a small buffer for portability.
    using V = batch<T, Arch>;
    V ones  = V::broadcast(T(1));
    V zeros = V::broadcast(T(0));
    V picked{kernel_type::select(data_, ones.native(), zeros.native())};
    return picked.get(i) != T(0);
}

// =============================================================================
// Free functions
// =============================================================================
template <element_type T, arch_tag Arch>
batch<T, Arch> min(batch<T, Arch> a, batch<T, Arch> b) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return batch<T, Arch>{K::min(a.native(), b.native())};
}

template <element_type T, arch_tag Arch>
batch<T, Arch> max(batch<T, Arch> a, batch<T, Arch> b) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return batch<T, Arch>{K::max(a.native(), b.native())};
}

template <element_type T, arch_tag Arch>
batch<T, Arch> abs(batch<T, Arch> a) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return batch<T, Arch>{K::abs(a.native())};
}

// Fused multiply-add: a*b + c.
template <element_type T, arch_tag Arch>
batch<T, Arch> fma(batch<T, Arch> a, batch<T, Arch> b, batch<T, Arch> c) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return batch<T, Arch>{K::fma(a.native(), b.native(), c.native())};
}

template <floating_element T, arch_tag Arch>
batch<T, Arch> sqrt(batch<T, Arch> a) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return batch<T, Arch>{K::sqrt(a.native())};
}

// select(mask, a, b): per-lane (mask ? a : b).
template <element_type T, arch_tag Arch>
batch<T, Arch> select(batch_bool<T, Arch> m,
                      batch<T, Arch> a,
                      batch<T, Arch> b) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return batch<T, Arch>{K::select(m.native(), a.native(), b.native())};
}

// -------- Horizontal reductions --------
template <element_type T, arch_tag Arch>
T hadd(batch<T, Arch> a) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return K::hadd(a.native());
}

template <element_type T, arch_tag Arch>
T hmin(batch<T, Arch> a) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return K::hmin(a.native());
}

template <element_type T, arch_tag Arch>
T hmax(batch<T, Arch> a) noexcept {
    using K = typename batch<T, Arch>::kernel_type;
    return K::hmax(a.native());
}

} // namespace broadside
