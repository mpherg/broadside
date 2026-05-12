#include "test_helpers.hpp"

#include "broadside/c_api.h"

TEST(Arch, DefaultArchHasName) {
    EXPECT_FALSE(broadside::default_arch_name.empty());
}

TEST(Arch, CapabilitiesReportSensibleSizes) {
    bs_capabilities_t c = bs_capabilities();
    EXPECT_NE(c.backend_name, nullptr);
    EXPECT_GE(c.vector_bytes, 16u);
    EXPECT_GE(c.f32_lanes, 4u);
    EXPECT_GE(c.f64_lanes, 2u);
    EXPECT_GE(c.i32_lanes, 4u);
    EXPECT_EQ(c.vector_bytes, c.f32_lanes * sizeof(float));
}

TEST(Arch, BatchSizesMatchCapabilities) {
    bs_capabilities_t c = bs_capabilities();
    EXPECT_EQ(broadside::batch<float>::size,  c.f32_lanes);
    EXPECT_EQ(broadside::batch<double>::size, c.f64_lanes);
    EXPECT_EQ(broadside::batch<std::int32_t>::size, c.i32_lanes);
}

TEST(Arch, ScalarFallbackAvailableForAllTypes) {
    // Each element type must have a scalar specialization (the universal
    // correctness reference). Comma inside template args confuses the macro
    // preprocessor, so we extract sizes into named constants first.
    using namespace broadside;
    constexpr auto sf32 = batch<float,         scalar_arch>::size;
    constexpr auto sf64 = batch<double,        scalar_arch>::size;
    constexpr auto si8  = batch<std::int8_t,   scalar_arch>::size;
    constexpr auto su8  = batch<std::uint8_t,  scalar_arch>::size;
    constexpr auto si16 = batch<std::int16_t,  scalar_arch>::size;
    constexpr auto su16 = batch<std::uint16_t, scalar_arch>::size;
    constexpr auto si32 = batch<std::int32_t,  scalar_arch>::size;
    constexpr auto su32 = batch<std::uint32_t, scalar_arch>::size;
    constexpr auto si64 = batch<std::int64_t,  scalar_arch>::size;
    constexpr auto su64 = batch<std::uint64_t, scalar_arch>::size;
    EXPECT_GE(sf32, 1u); EXPECT_GE(sf64, 1u);
    EXPECT_GE(si8,  1u); EXPECT_GE(su8,  1u);
    EXPECT_GE(si16, 1u); EXPECT_GE(su16, 1u);
    EXPECT_GE(si32, 1u); EXPECT_GE(su32, 1u);
    EXPECT_GE(si64, 1u); EXPECT_GE(su64, 1u);
}

TEST(Arch, RequestedArchFallsBackForUnsupportedTypes) {
    // batch<int8_t, avx2_arch> isn't natively implemented; pick_arch_t<>
    // should fall back to scalar_arch transparently.
    using B = broadside::batch<std::int8_t, broadside::avx2_arch>;
    EXPECT_TRUE((std::is_same_v<B::arch_type, broadside::scalar_arch>));
}
