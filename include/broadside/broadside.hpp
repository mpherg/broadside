// broadside/broadside.hpp - Umbrella header. Include this for the full API.
//
// The library is otherwise header-only; the only compiled translation unit
// is src/c_api.cpp, which provides the C ABI.
#pragma once

#include "broadside/arch.hpp"
#include "broadside/batch.hpp"
#include "broadside/concepts.hpp"
#include "broadside/memory.hpp"

// Convenient fixed-width aliases that always use default_arch.
namespace broadside {
    using f32_batch = batch<float>;
    using f64_batch = batch<double>;
    using i32_batch = batch<std::int32_t>;
}
