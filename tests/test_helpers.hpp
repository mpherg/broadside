// tests/test_helpers.hpp - GoogleTest helpers and lane-comparison utilities.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>

#include "broadside/broadside.hpp"

namespace bstest {

// Pull a batch's lanes into a stack array via aligned store.
template <typename Batch>
auto to_array(Batch b) {
    using T = typename Batch::value_type;
    alignas(64) std::array<T, Batch::size> out{};
    b.store_aligned(out.data());
    return out;
}

template <typename Mask>
std::array<bool, Mask::size> mask_to_array(Mask m) {
    std::array<bool, Mask::size> out{};
    for (std::size_t i = 0; i < Mask::size; ++i) out[i] = m.get(i);
    return out;
}

template <typename T>
constexpr T tolerance() {
    if constexpr (std::is_same_v<T, float>)  return T(1e-5f);
    if constexpr (std::is_same_v<T, double>) return T(1e-12);
    else return T(0);
}

// Per-lane near-equality check, integral types compared exactly.
template <typename Batch, typename Container>
::testing::AssertionResult lanes_equal(const char* lhs_expr, const char* rhs_expr,
                                       Batch lhs, const Container& rhs) {
    auto la = to_array(lhs);
    using T = typename Batch::value_type;
    for (std::size_t i = 0; i < Batch::size; ++i) {
        const T a = la[i];
        const T b = T(rhs[i]);
        if constexpr (std::is_floating_point_v<T>) {
            T diff = a > b ? a - b : b - a;
            T tol  = tolerance<T>();
            if (!(diff <= tol) && !(a == b)) {
                return ::testing::AssertionFailure()
                    << lhs_expr << " vs " << rhs_expr
                    << " lane " << i << ": " << a << " vs " << b
                    << " (diff " << diff << " > tol " << tol << ")";
            }
        } else {
            if (a != b) {
                return ::testing::AssertionFailure()
                    << lhs_expr << " vs " << rhs_expr
                    << " lane " << i << ": " << +a << " vs " << +b;
            }
        }
    }
    return ::testing::AssertionSuccess();
}

#define EXPECT_LANES_EQ(batch, expected) \
    EXPECT_PRED_FORMAT2(::bstest::lanes_equal, batch, expected)

} // namespace bstest
