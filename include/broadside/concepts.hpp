// broadside/concepts.hpp - C++20 concepts used across the public API.
#pragma once

#include <concepts>
#include <cstdint>
#include <type_traits>

#include "broadside/arch.hpp"

namespace broadside {

// An element_type is any of the fundamental numeric types the library
// supports as a batch lane.
template <typename T>
concept element_type =
    std::same_as<T, float>    ||
    std::same_as<T, double>   ||
    std::same_as<T, std::int8_t>   || std::same_as<T, std::uint8_t>  ||
    std::same_as<T, std::int16_t>  || std::same_as<T, std::uint16_t> ||
    std::same_as<T, std::int32_t>  || std::same_as<T, std::uint32_t> ||
    std::same_as<T, std::int64_t>  || std::same_as<T, std::uint64_t>;

// An arch_tag is one of the supported arch types.
template <typename A>
concept arch_tag =
    std::same_as<A, scalar_arch> ||
    std::same_as<A, sse2_arch>   ||
    std::same_as<A, avx2_arch>   ||
    std::same_as<A, avx512_arch> ||
    std::same_as<A, neon_arch>;

template <typename T>
concept integral_element = element_type<T> && std::is_integral_v<T>;

template <typename T>
concept signed_integral_element = integral_element<T> && std::is_signed_v<T>;

template <typename T>
concept floating_element = element_type<T> && std::is_floating_point_v<T>;

} // namespace broadside
