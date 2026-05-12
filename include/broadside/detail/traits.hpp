// broadside/detail/traits.hpp - Per (T, Arch) type and lane traits.
//
// Each backend specializes:
//   - kernel<T, Arch>                  : struct of static ops
//   - kernel<T, Arch>::register_type   : the native SIMD register type
//   - kernel<T, Arch>::mask_type       : the mask storage (vector or bitmask)
//   - kernel<T, Arch>::lane_count      : number of T lanes in a register
//
// The batch<> class delegates every operation to kernel<>. The primary
// template is intentionally a stub carrying an `is_undefined` marker tag -
// pick_arch_t<> uses that marker to fall back to scalar_arch transparently
// when a requested (T, Arch) has no native implementation.
#pragma once

#include <cstddef>
#include <type_traits>

#include "broadside/arch.hpp"
#include "broadside/concepts.hpp"

namespace broadside::detail {

// Primary template - a *stub* with no operations. Specializations strip the
// `is_undefined` marker.
template <element_type T, arch_tag Arch>
struct kernel {
    using is_undefined = void;
};

namespace impl {
    template <typename, typename = void>
    struct has_kernel_impl : std::false_type {};

    // A real (specialized) kernel does NOT have is_undefined.
    template <typename K>
    struct has_kernel_impl<K, std::void_t<typename K::is_undefined>> : std::false_type {};

    // ...so we detect specializations as "has lane_count but no is_undefined".
    template <typename K>
    struct has_lane_count : std::false_type {};

    template <typename K>
        requires requires { K::lane_count; }
    struct has_lane_count<K> : std::true_type {};
}

template <element_type T, arch_tag Arch>
inline constexpr bool has_kernel_v = impl::has_lane_count<kernel<T, Arch>>::value;

// pick_arch_t: returns Arch if kernel<T, Arch> is specialized, else scalar_arch.
template <element_type T, arch_tag Arch>
using pick_arch_t = std::conditional_t<has_kernel_v<T, Arch>, Arch, scalar_arch>;

// Convenience aliases used by the public batch<> class.
template <element_type T, arch_tag Arch>
using register_type_t = typename kernel<T, pick_arch_t<T, Arch>>::register_type;

template <element_type T, arch_tag Arch>
using mask_register_t = typename kernel<T, pick_arch_t<T, Arch>>::mask_type;

template <element_type T, arch_tag Arch>
inline constexpr std::size_t lane_count_v = kernel<T, pick_arch_t<T, Arch>>::lane_count;

} // namespace broadside::detail
