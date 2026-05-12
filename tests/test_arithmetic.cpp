#include "test_helpers.hpp"

template <typename T>
class Arith : public ::testing::Test {};

using ArithTypes = ::testing::Types<
    float, double,
    std::int32_t, std::uint32_t,
    std::int64_t, std::uint64_t,
    std::int16_t, std::uint16_t>;

TYPED_TEST_SUITE(Arith, ArithTypes);

namespace {
template <typename B, typename Gen>
B make_batch(Gen g) {
    using T = typename B::value_type;
    alignas(64) T buf[B::size];
    for (std::size_t i = 0; i < B::size; ++i) buf[i] = T(g(i));
    return B::load_aligned(buf);
}
}

TYPED_TEST(Arith, Add) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return i + 1; });
    auto b = make_batch<B>([](auto i){ return 2 * (i + 1); });
    auto r = a + b;
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(r.get(i), T((i+1) + 2*(i+1)));
}

TYPED_TEST(Arith, Sub) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return 10 + i; });
    auto b = make_batch<B>([](auto i){ return 3 + i; });
    auto r = a - b;
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(r.get(i), T(7));
}

TYPED_TEST(Arith, Mul) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return i + 1; });
    auto b = make_batch<B>([](auto i){ return i + 2; });
    auto r = a * b;
    for (std::size_t i = 0; i < B::size; ++i)
        EXPECT_EQ(r.get(i), T(T(i + 1) * T(i + 2)));
}

TYPED_TEST(Arith, Div) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T((i + 1) * 6); });
    auto b = make_batch<B>([](auto)  { return T(3); });
    auto r = a / b;
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(r.get(i), T(T((i + 1) * 6) / T(3)));
}

TYPED_TEST(Arith, AddAssign) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = B::broadcast(T(5));
    a += B::broadcast(T(3));
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(a.get(i), T(8));
}

TYPED_TEST(Arith, ScalarMixedOperand) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = B::broadcast(T(4));
    auto r = a * T(3);
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(r.get(i), T(12));
    auto s = T(2) + a;
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(s.get(i), T(6));
}

TYPED_TEST(Arith, Negate) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i + 1); });
    auto r = -a;
    for (std::size_t i = 0; i < B::size; ++i) {
        if constexpr (std::is_unsigned_v<T>)
            EXPECT_EQ(r.get(i), T(T(0) - T(i + 1)));
        else
            EXPECT_EQ(r.get(i), T(-T(i + 1)));
    }
}

TYPED_TEST(Arith, AbsForSignedAndFloats) {
    using T = TypeParam;
    if constexpr (std::is_floating_point_v<T> || std::is_signed_v<T>) {
        using B = broadside::batch<T>;
        auto a = make_batch<B>([](auto i){ return T(-T(i + 1)); });
        auto r = broadside::abs(a);
        for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(r.get(i), T(i + 1));
    } else {
        SUCCEED();
    }
}

TYPED_TEST(Arith, MinMax) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i + 1); });
    auto b = make_batch<B>([](auto i){ return T(B::size - i); });
    auto mn = broadside::min(a, b);
    auto mx = broadside::max(a, b);
    for (std::size_t i = 0; i < B::size; ++i) {
        EXPECT_EQ(mn.get(i), std::min(a.get(i), b.get(i)));
        EXPECT_EQ(mx.get(i), std::max(a.get(i), b.get(i)));
    }
}

TYPED_TEST(Arith, Fma) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = B::broadcast(T(2));
    auto b = B::broadcast(T(3));
    auto c = B::broadcast(T(4));
    auto r = broadside::fma(a, b, c);
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(r.get(i), T(10));
}

TEST(Arith, FloatSqrt) {
    using B = broadside::batch<float>;
    auto a = B::broadcast(9.0f);
    auto r = broadside::sqrt(a);
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_NEAR(r.get(i), 3.0f, 1e-5f);
}

TEST(Arith, DoubleSqrt) {
    using B = broadside::batch<double>;
    auto a = B::broadcast(16.0);
    auto r = broadside::sqrt(a);
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_NEAR(r.get(i), 4.0, 1e-12);
}
