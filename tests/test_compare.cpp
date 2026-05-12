#include "test_helpers.hpp"

template <typename T>
class Compare : public ::testing::Test {};

using CmpTypes = ::testing::Types<
    float, double, std::int32_t>;
TYPED_TEST_SUITE(Compare, CmpTypes);

namespace {
template <typename B, typename Gen>
B make_batch(Gen g) {
    using T = typename B::value_type;
    alignas(64) T buf[B::size];
    for (std::size_t i = 0; i < B::size; ++i) buf[i] = T(g(i));
    return B::load_aligned(buf);
}
}

TYPED_TEST(Compare, Equality) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i % 2 == 0 ? 1 : 2); });
    auto b = B::broadcast(T(1));
    auto m = (a == b);
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(m.get(i), (i % 2 == 0));
}

TYPED_TEST(Compare, LessGreater) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i); });
    auto b = B::broadcast(T(B::size / 2));
    auto lt = (a < b);
    auto ge = (a >= b);
    for (std::size_t i = 0; i < B::size; ++i) {
        EXPECT_EQ(lt.get(i), i < B::size / 2);
        EXPECT_EQ(ge.get(i), i >= B::size / 2);
    }
}

TYPED_TEST(Compare, MaskLogicalOps) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i); });
    auto lo = (a < B::broadcast(T(3)));
    auto hi = (a > B::broadcast(T(0)));
    auto both = lo & hi;
    auto neither = ~lo & ~hi;
    for (std::size_t i = 0; i < B::size; ++i) {
        EXPECT_EQ(both.get(i),    (T(i) < T(3))  && (T(i) > T(0)));
        EXPECT_EQ(neither.get(i), !(T(i) < T(3)) && !(T(i) > T(0)));
    }
}

TYPED_TEST(Compare, AnyAllNone) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = B::broadcast(T(5));

    EXPECT_TRUE ((a == a).all());
    EXPECT_TRUE ((a == a).any());
    EXPECT_FALSE((a == a).none());

    EXPECT_TRUE ((a != a).none());
    EXPECT_FALSE((a != a).any());
}

TYPED_TEST(Compare, Select) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i); });
    auto b = B::broadcast(T(99));
    auto mask = a < B::broadcast(T(3));
    auto r = broadside::select(mask, a, b);
    for (std::size_t i = 0; i < B::size; ++i)
        EXPECT_EQ(r.get(i), T(i) < T(3) ? T(i) : T(99));
}

TYPED_TEST(Compare, MaskPopcount) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i); });
    auto m = a < B::broadcast(T(3));
    std::size_t expected = std::min<std::size_t>(3, B::size);
    EXPECT_EQ(m.count(), expected);
}
