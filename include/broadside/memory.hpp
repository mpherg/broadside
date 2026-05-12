// broadside/memory.hpp - Aligned allocation helpers.
//
// SIMD aligned loads/stores require the data pointer to be a multiple of the
// register width in bytes (16 for SSE/NEON, 32 for AVX, 64 for AVX-512).
// `aligned_buffer<T, Arch>` is a minimal owning RAII buffer for tests and
// hot-path code that needs aligned scratch space. `aligned_allocator` is an
// std::allocator-compatible adapter for use with std containers.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <type_traits>

#include "broadside/arch.hpp"
#include "broadside/concepts.hpp"

namespace broadside {

namespace detail {
template <arch_tag Arch> struct arch_alignment;
template <> struct arch_alignment<scalar_arch> { static constexpr std::size_t value = 16; };
template <> struct arch_alignment<sse2_arch>   { static constexpr std::size_t value = 16; };
template <> struct arch_alignment<neon_arch>   { static constexpr std::size_t value = 16; };
template <> struct arch_alignment<avx2_arch>   { static constexpr std::size_t value = 32; };
template <> struct arch_alignment<avx512_arch> { static constexpr std::size_t value = 64; };
} // namespace detail

template <arch_tag Arch = default_arch>
inline constexpr std::size_t arch_alignment_v = detail::arch_alignment<Arch>::value;

// Allocate `n` bytes aligned to `alignment`. Returns nullptr on failure.
// `alignment` must be a power of two and at least sizeof(void*).
inline void* aligned_alloc_bytes(std::size_t alignment, std::size_t n) noexcept {
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    // Round up size to a multiple of alignment as required by posix_memalign /
    // std::aligned_alloc on some platforms.
    const std::size_t size = (n + alignment - 1) & ~(alignment - 1);
#if defined(_MSC_VER)
    return ::_aligned_malloc(size, alignment);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, alignment, size) != 0) return nullptr;
    return p;
#endif
}

inline void aligned_free(void* p) noexcept {
#if defined(_MSC_VER)
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}

// Minimal owning buffer of `count` T's, aligned for `Arch`.
template <element_type T, arch_tag Arch = default_arch>
class aligned_buffer {
public:
    using value_type = T;
    static constexpr std::size_t alignment = arch_alignment_v<Arch>;

    aligned_buffer() noexcept = default;
    explicit aligned_buffer(std::size_t count)
        : data_(static_cast<T*>(aligned_alloc_bytes(alignment, count * sizeof(T))))
        , size_(count) {
        if (!data_ && count > 0) throw std::bad_alloc{};
    }
    aligned_buffer(const aligned_buffer&) = delete;
    aligned_buffer& operator=(const aligned_buffer&) = delete;

    aligned_buffer(aligned_buffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }
    aligned_buffer& operator=(aligned_buffer&& other) noexcept {
        if (this != &other) {
            aligned_free(data_);
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }
    ~aligned_buffer() { aligned_free(data_); }

    T*       data()       noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

    T&       operator[](std::size_t i)       noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    T*          data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace broadside
