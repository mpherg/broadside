// broadside/arch.hpp - Architecture tag types and compile-time selection.
//
// Each "arch" is a tag struct that identifies a SIMD ISA. Tags are used to
// specialize batch<T, Arch>. The widest tag available on the current compile
// target is exposed as `broadside::default_arch`.
#pragma once

#include <cstddef>
#include <string_view>

namespace broadside {

// ---------------------------------------------------------------------------
// Arch tag types. They are empty structs - presence in the type system is all
// we need for compile-time dispatch.
// ---------------------------------------------------------------------------
struct scalar_arch  { static constexpr std::string_view name = "scalar"; };
struct sse2_arch    { static constexpr std::string_view name = "sse2";   };
struct avx2_arch    { static constexpr std::string_view name = "avx2";   };
struct avx512_arch  { static constexpr std::string_view name = "avx512"; };
struct neon_arch    { static constexpr std::string_view name = "neon";   };

// ---------------------------------------------------------------------------
// Compile-time feature detection. We pick the widest ISA the compiler claims
// to target. Users can always force a specific arch by naming it explicitly.
// ---------------------------------------------------------------------------
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
    #define BROADSIDE_HAS_AVX512 1
#else
    #define BROADSIDE_HAS_AVX512 0
#endif

#if defined(__AVX2__)
    #define BROADSIDE_HAS_AVX2 1
#else
    #define BROADSIDE_HAS_AVX2 0
#endif

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    #define BROADSIDE_HAS_SSE2 1
#else
    #define BROADSIDE_HAS_SSE2 0
#endif

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    #define BROADSIDE_HAS_NEON 1
#else
    #define BROADSIDE_HAS_NEON 0
#endif

#if BROADSIDE_HAS_AVX512
    using default_arch = avx512_arch;
#elif BROADSIDE_HAS_AVX2
    using default_arch = avx2_arch;
#elif BROADSIDE_HAS_NEON
    using default_arch = neon_arch;
#elif BROADSIDE_HAS_SSE2
    using default_arch = sse2_arch;
#else
    using default_arch = scalar_arch;
#endif

// Convenience name for runtime diagnostics.
inline constexpr std::string_view default_arch_name = default_arch::name;

} // namespace broadside
