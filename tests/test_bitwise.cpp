#include "test_helpers.hpp"

template <typename T>
class Bitwise : public ::testing::Test {};

using IntTypes = ::testing::Types<
    std::int32_t, std::uint32_t,
    std::int64_t, std::uint64_t,
    std::int16_t, std::uint16_t,
    std::int8_t,  std::uint8_t>;
TYPED_TEST_SUITE(Bitwise, IntTypes);

namespace {
template <typename B, typename Gen>
B make_batch(Gen g) {
    using T = typename B::value_type;
    alignas(64) T buf[B::size];
    for (std::size_t i = 0; i < B::size; ++i) buf[i] = T(g(i));
    return B::load_aligned(buf);
}
}

TYPED_TEST(Bitwise, AndOrXorNot) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(0xF0u + i); });
    auto b = make_batch<B>([](auto i){ return T(0x0Fu + (i << 1)); });

    auto rand_  = a & b;
    auto ror_   = a | b;
    auto rxor_  = a ^ b;
    auto rnot_  = ~a;

    for (std::size_t i = 0; i < B::size; ++i) {
        EXPECT_EQ(rand_.get(i), T(a.get(i) & b.get(i)));
        EXPECT_EQ(ror_ .get(i), T(a.get(i) | b.get(i)));
        EXPECT_EQ(rxor_.get(i), T(a.get(i) ^ b.get(i)));
        EXPECT_EQ(rnot_.get(i), T(~a.get(i)));
    }
}

TYPED_TEST(Bitwise, ShiftLeftRight) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto a = make_batch<B>([](auto i){ return T(i + 1); });
    auto sl = a << 2;
    auto sr = a >> 1;
    for (std::size_t i = 0; i < B::size; ++i) {
        EXPECT_EQ(sl.get(i), T(T(i + 1) << 2));
        EXPECT_EQ(sr.get(i), T(T(i + 1) >> 1));
    }
}
