#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "broadside/c_api.h"

TEST(CApi, CapabilitiesNonNullAndConsistent) {
    bs_capabilities_t c = bs_capabilities();
    ASSERT_NE(c.backend_name, nullptr);
    EXPECT_GT(std::string_view(c.backend_name).size(), 0u);
    EXPECT_EQ(c.f32_lanes, BS_F32_LANES);
    EXPECT_EQ(c.f64_lanes, BS_F64_LANES);
    EXPECT_EQ(c.i32_lanes, BS_I32_LANES);
}

TEST(CApi, F32AddBroadcast) {
    bs_f32_batch_t a, b, r;
    bs_f32_broadcast(&a, 3.0f);
    bs_f32_broadcast(&b, 4.0f);
    bs_f32_add(&r, &a, &b);
    for (size_t i = 0; i < BS_F32_LANES; ++i) EXPECT_FLOAT_EQ(r.v[i], 7.0f);
}

TEST(CApi, F32FmaSqrtHadd) {
    bs_f32_batch_t a, b, c, r;
    for (size_t i = 0; i < BS_F32_LANES; ++i) a.v[i] = float(i + 1);
    for (size_t i = 0; i < BS_F32_LANES; ++i) b.v[i] = 2.0f;
    for (size_t i = 0; i < BS_F32_LANES; ++i) c.v[i] = 1.0f;
    bs_f32_fma(&r, &a, &b, &c);
    for (size_t i = 0; i < BS_F32_LANES; ++i)
        EXPECT_FLOAT_EQ(r.v[i], float(i + 1) * 2.0f + 1.0f);

    bs_f32_batch_t sq;
    bs_f32_broadcast(&sq, 25.0f);
    bs_f32_sqrt(&r, &sq);
    for (size_t i = 0; i < BS_F32_LANES; ++i) EXPECT_NEAR(r.v[i], 5.0f, 1e-5f);

    bs_f32_batch_t s;
    for (size_t i = 0; i < BS_F32_LANES; ++i) s.v[i] = 1.0f;
    EXPECT_FLOAT_EQ(bs_f32_hadd(&s), float(BS_F32_LANES));
}

TEST(CApi, F32CompareAndSelect) {
    bs_f32_batch_t a, b, r;
    bs_f32_mask_t m;
    for (size_t i = 0; i < BS_F32_LANES; ++i) a.v[i] = float(i);
    bs_f32_broadcast(&b, float(BS_F32_LANES / 2));
    bs_f32_cmp_lt(&m, &a, &b);

    bs_f32_batch_t lo, hi;
    bs_f32_broadcast(&lo, -1.0f);
    bs_f32_broadcast(&hi, +1.0f);
    bs_f32_select(&r, &m, &lo, &hi);
    for (size_t i = 0; i < BS_F32_LANES; ++i)
        EXPECT_FLOAT_EQ(r.v[i], i < BS_F32_LANES / 2 ? -1.0f : 1.0f);

    EXPECT_GT(bs_f32_mask_any(&m), 0);
    EXPECT_EQ(bs_f32_mask_popcount(&m), BS_F32_LANES / 2);
}

TEST(CApi, F64MulMinMax) {
    bs_f64_batch_t a, b, r;
    for (size_t i = 0; i < BS_F64_LANES; ++i) a.v[i] = double(i + 1);
    for (size_t i = 0; i < BS_F64_LANES; ++i) b.v[i] = 2.5;
    bs_f64_mul(&r, &a, &b);
    for (size_t i = 0; i < BS_F64_LANES; ++i) EXPECT_DOUBLE_EQ(r.v[i], double(i + 1) * 2.5);
    bs_f64_min(&r, &a, &b);
    for (size_t i = 0; i < BS_F64_LANES; ++i) EXPECT_DOUBLE_EQ(r.v[i], std::min(double(i + 1), 2.5));
}

TEST(CApi, I32ArithBitwiseShift) {
    bs_i32_batch_t a, b, r;
    for (size_t i = 0; i < BS_I32_LANES; ++i) a.v[i] = int32_t(i + 1);
    bs_i32_broadcast(&b, 3);

    bs_i32_add(&r, &a, &b);
    for (size_t i = 0; i < BS_I32_LANES; ++i) EXPECT_EQ(r.v[i], int32_t(i + 1) + 3);

    bs_i32_and(&r, &a, &b);
    for (size_t i = 0; i < BS_I32_LANES; ++i) EXPECT_EQ(r.v[i], int32_t(i + 1) & 3);

    bs_i32_shl(&r, &a, 2);
    for (size_t i = 0; i < BS_I32_LANES; ++i) EXPECT_EQ(r.v[i], int32_t(i + 1) << 2);
}

TEST(CApi, I32HorizontalReductions) {
    bs_i32_batch_t a;
    int32_t expected_sum = 0, expected_max = 0;
    for (size_t i = 0; i < BS_I32_LANES; ++i) {
        a.v[i] = int32_t(i + 1);
        expected_sum += a.v[i];
        expected_max = std::max(expected_max, a.v[i]);
    }
    EXPECT_EQ(bs_i32_hadd(&a), expected_sum);
    EXPECT_EQ(bs_i32_hmax(&a), expected_max);
    EXPECT_EQ(bs_i32_hmin(&a), int32_t(1));
}

TEST(CApi, AlignedAllocReturnsAlignedPointer) {
    void* p = bs_aligned_alloc(1024);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % BS_VECTOR_BYTES, 0u);
    bs_aligned_free(p);
}
