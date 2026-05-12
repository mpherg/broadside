#include "test_helpers.hpp"

template <typename T>
class Construct : public ::testing::Test {};

using ElementTypes = ::testing::Types<
    float, double,
    std::int8_t, std::uint8_t,
    std::int16_t, std::uint16_t,
    std::int32_t, std::uint32_t,
    std::int64_t, std::uint64_t>;

TYPED_TEST_SUITE(Construct, ElementTypes);

TYPED_TEST(Construct, BroadcastFillsEveryLane) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    auto b = B::broadcast(T(7));
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(b.get(i), T(7));
}

TYPED_TEST(Construct, ZeroAllLanesAreZero) {
    using T = TypeParam;
    auto b = broadside::batch<T>::zero();
    for (std::size_t i = 0; i < decltype(b)::size; ++i) EXPECT_EQ(b.get(i), T(0));
}

TYPED_TEST(Construct, RoundTripAlignedLoadStore) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    broadside::aligned_buffer<T> in(B::size), out(B::size);
    for (std::size_t i = 0; i < B::size; ++i) in[i] = T(i + 1);
    B::load_aligned(in.data()).store_aligned(out.data());
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(out[i], in[i]);
}

TYPED_TEST(Construct, RoundTripUnalignedLoadStore) {
    using T = TypeParam;
    using B = broadside::batch<T>;
    std::vector<T> in(B::size + 1), out(B::size + 1);
    for (std::size_t i = 0; i < B::size; ++i) in[i + 1] = T((i + 1) * 3);
    B::load_unaligned(&in[1]).store_unaligned(&out[1]);
    for (std::size_t i = 0; i < B::size; ++i) EXPECT_EQ(out[i + 1], in[i + 1]);
}

TYPED_TEST(Construct, ExplicitScalarCtorBroadcasts) {
    using T = TypeParam;
    broadside::batch<T> b{T(42)};
    for (std::size_t i = 0; i < decltype(b)::size; ++i) EXPECT_EQ(b.get(i), T(42));
}
