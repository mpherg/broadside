#include "test_helpers.hpp"

TEST(Memory, MaskedStoreDoesNotTouchMaskedOffLanes) {
    using B = broadside::batch<float>;
    broadside::aligned_buffer<float> buf(B::size);
    for (std::size_t i = 0; i < B::size; ++i) buf[i] = -1.0f;

    // Mask: true for odd lanes, false for even.
    alignas(64) float pat[B::size];
    for (std::size_t i = 0; i < B::size; ++i) pat[i] = i % 2 ? 1.f : 0.f;
    auto m_oddtrue = (B::load_aligned(pat) == B::broadcast(1.0f));

    auto src = B::broadcast(7.0f);
    src.store_masked(buf.data(), m_oddtrue);
    for (std::size_t i = 0; i < B::size; ++i) {
        EXPECT_FLOAT_EQ(buf[i], (i % 2) ? 7.0f : -1.0f);
    }
}

TEST(Memory, MaskedLoadFillsOffLanesWithDefault) {
    using B = broadside::batch<float>;
    broadside::aligned_buffer<float> in(B::size);
    for (std::size_t i = 0; i < B::size; ++i) in[i] = float(i + 10);

    alignas(64) float pat[B::size];
    for (std::size_t i = 0; i < B::size; ++i) pat[i] = i < B::size / 2 ? 1.f : 0.f;
    auto m = (B::load_aligned(pat) == B::broadcast(1.0f)); // first half true

    auto loaded = B::load_masked(in.data(), m, -42.0f);
    for (std::size_t i = 0; i < B::size; ++i) {
        EXPECT_FLOAT_EQ(loaded.get(i), i < B::size / 2 ? in[i] : -42.0f);
    }
}

TEST(Memory, AlignedBufferSatisfiesAlignment) {
    broadside::aligned_buffer<float> b(64);
    auto addr = reinterpret_cast<std::uintptr_t>(b.data());
    EXPECT_EQ(addr % decltype(b)::alignment, 0u);
}
