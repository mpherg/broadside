# broadside

A portable C++20 SIMD abstraction library with first-class C bindings.
Compile-time dispatch maps `batch<T, Arch>` to the widest native ISA your
target supports: **AVX-512**, **AVX2**, **NEON (AArch64)**, with a portable
scalar fallback for every type.

## Features

- **One API, every ISA.** `batch<float>` is 16 lanes on AVX-512, 8 lanes on
  AVX2, 4 lanes on NEON, 4 lanes on scalar. The same code recompiles for each.
- **Zero runtime overhead.** Dispatch is purely compile-time via tag types
  (`avx512_arch`, `avx2_arch`, `neon_arch`, `scalar_arch`).
- **Graceful fallback.** Requesting an `(T, Arch)` pair with no native impl
  transparently degrades to the scalar kernel - no surprise compile errors.
- **Full operation surface:** arithmetic, bitwise, shifts, compare, blend,
  aligned/unaligned/masked load+store, gather+scatter, horizontal reductions.
- **Stable C ABI.** Per-(op, type, width) functions; pass-by-pointer for
  alignment-safe FFI. Lane counts exposed as compile-time macros.
- **Header-only C++ core.** Only the C bindings ship a compiled `.so`/`.a`.

## Quick start (C++)

```cpp
#include "broadside/broadside.hpp"

void saxpy(float a, const float* x, float* y, std::size_t n) {
    using V = broadside::batch<float>;          // picks widest ISA at compile time
    const V av = V::broadcast(a);
    std::size_t i = 0;
    for (; i + V::size <= n; i += V::size) {
        auto xv = V::load_unaligned(x + i);
        auto yv = V::load_unaligned(y + i);
        broadside::fma(av, xv, yv).store_unaligned(y + i);
    }
    for (; i < n; ++i) y[i] = a * x[i] + y[i];
}
```

## Quick start (C)

```c
#include "broadside/c_api.h"

float dot(const float* x, const float* y, size_t n) {
    bs_f32_batch_t xv, yv, acc;
    bs_f32_broadcast(&acc, 0.0f);
    size_t i = 0;
    for (; i + BS_F32_LANES <= n; i += BS_F32_LANES) {
        bs_f32_load(&xv, x + i);
        bs_f32_load(&yv, y + i);
        bs_f32_fma(&acc, &xv, &yv, &acc);
    }
    float total = bs_f32_hadd(&acc);
    for (; i < n; ++i) total += x[i] * y[i];
    return total;
}
```

## Build

Requires C++20 (GCC 10+, Clang 12+, MSVC 19.29+) and CMake 3.20+.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`-march=native` is added automatically; opt out with `-DBROADSIDE_NATIVE=OFF`
and pass `-mavx2`, `-mavx512f -mavx512dq -mavx512bw`, etc., yourself.

## Supported (T, Arch) matrix

| element type         | scalar | avx2 | avx512 | neon |
|----------------------|:------:|:----:|:------:|:----:|
| `float`              |   v1   |  v1  |   v1   |  v1  |
| `double`             |   v1   |  v1  |   v1   |  v1  |
| `int32_t`            |   v1   |  v1  |   v1   |  v1  |
| other ints (8/16/64) |   v1   |  -   |   -    |  -   |

Other `(T, Arch)` cells degrade to scalar via `pick_arch_t<>`. Adding a
backend is purely additive: provide a `kernel<T, Arch>` specialization.

## API surface

### Types

- `broadside::batch<T, Arch>` - register-sized vector of `T`s.
- `broadside::batch_bool<T, Arch>` - per-lane mask.
- `broadside::aligned_buffer<T, Arch>` - RAII aligned heap buffer.

### Member functions

- Construction: `batch::broadcast(x)`, `batch::zero()`, `batch{scalar}`.
- Memory: `load_aligned`, `load_unaligned`, `load_masked`,
  `store_aligned`, `store_unaligned`, `store_masked`, `gather`, `scatter`.
- Lane access: `get(i)`.

### Operators (overloaded for `batch` / `batch_bool`)

- Arithmetic: `+ - * /` and compound forms; unary `-`.
- Bitwise: `& | ^ ~` and compound forms.
- Shift (integral): `<< >>` by scalar `int`.
- Compare: `== != < <= > >=` returning `batch_bool`.
- Mask: `& | ^ ~` between `batch_bool`s, plus `.all() .any() .none() .count()`.

### Free functions

`min, max, abs, fma, sqrt, select, hadd, hmin, hmax`.

## C API

Each batch type is a thin aligned struct with a fixed lane count. Operations
take `(out, a, b)` pointers; `out` may alias inputs.

```c
typedef struct { _Alignas(BS_VECTOR_BYTES) float v[BS_F32_LANES]; } bs_f32_batch_t;
```

Available widths are picked at compile time via the same arch detection as
the C++ side. Query the active backend at runtime with `bs_capabilities()`.

## Layout

```
include/broadside/
    arch.hpp           # arch tags + detection
    concepts.hpp       # element_type, arch_tag concepts
    memory.hpp         # aligned_alloc / aligned_buffer
    batch.hpp          # batch<T, Arch>, batch_bool<T, Arch>, ops
    broadside.hpp      # umbrella header
    c_api.h            # C ABI
    detail/
        traits.hpp     # kernel<T, Arch> primary + pick_arch_t
        scalar.hpp     # universal scalar kernel
        avx2.hpp       # AVX2 specializations
        avx512.hpp     # AVX-512 specializations
        neon.hpp       # AArch64 NEON specializations
src/c_api.cpp          # C ABI implementation
tests/                 # GoogleTest suite (typed tests)
examples/              # saxpy (C++), c_dot (C)
```

## License

See `LICENSE`.
