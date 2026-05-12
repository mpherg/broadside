#include "test_helpers.hpp"

template <typename T>
class Reduce : public ::testing::Test {};

using RedTypes = ::testing::Types<
    float, double, std::int32_t>;
TYPED_TEST_SUITE(Reduce, RedTypes);

TYPED_TEST(Reduce, HorizontalSum) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    alignas(64) T buf[B::size];
    T expected = T(0);
    for (std::size_t i = 0; i < B::size; ++i) {
        buf[i] = T(i + 1);
        expected = T(expected + buf[i]);
    }
    auto b = B::load_aligned(buf);
    if constexpr (std::is_floating_point_v<T>)
        EXPECT_NEAR(broadside::hadd(b), expected, 1e-5);
    else
        EXPECT_EQ(broadside::hadd(b), expected);
}

TYPED_TEST(Reduce, HorizontalMin) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    alignas(64) T buf[B::size];
    for (std::size_t i = 0; i < B::size; ++i) buf[i] = T(B::size - i);
    auto b = B::load_aligned(buf);
    EXPECT_EQ(broadside::hmin(b), T(1));
}

TYPED_TEST(Reduce, HorizontalMax) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    alignas(64) T buf[B::size];
    for (std::size_t i = 0; i < B::size; ++i) buf[i] = T(i + 1);
    auto b = B::load_aligned(buf);
    EXPECT_EQ(broadside::hmax(b), T(B::size));
}

TEST(Reduce, DotProduct) {
    // Realistic use: dot product via fma + hadd.
    using B = broadside::batch<float>;
    broadside::aligned_buffer<float> x(B::size), y(B::size);
    float expected = 0.0f;
    for (std::size_t i = 0; i < B::size; ++i) {
        x[i] = float(i + 1);
        y[i] = float((i + 1) * 2);
        expected += x[i] * y[i];
    }
    auto acc = broadside::hadd(B::load_aligned(x.data()) * B::load_aligned(y.data()));
    EXPECT_NEAR(acc, expected, 1e-4f);
}
