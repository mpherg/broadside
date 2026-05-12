// SAXPY: y[i] = a * x[i] + y[i]. Demonstrates the C++ API.
#include <cstdio>
#include <cstdlib>

#include "broadside/broadside.hpp"

void saxpy(float a, const float* x, float* y, std::size_t n) {
    using V = broadside::batch<float>;
    const V av = V::broadcast(a);

    std::size_t i = 0;
    for (; i + V::size <= n; i += V::size) {
        auto xv = V::load_unaligned(x + i);
        auto yv = V::load_unaligned(y + i);
        broadside::fma(av, xv, yv).store_unaligned(y + i);
    }
    for (; i < n; ++i) y[i] = a * x[i] + y[i];
}

int main() {
    constexpr std::size_t N = 1024;
    broadside::aligned_buffer<float> x(N), y(N);
    for (std::size_t i = 0; i < N; ++i) { x[i] = float(i); y[i] = 1.0f; }

    saxpy(2.5f, x.data(), y.data(), N);

    std::printf("backend = %s  lanes(f32) = %zu\n",
                broadside::default_arch_name.data(),
                broadside::batch<float>::size);
    std::printf("y[0]=%.1f  y[1]=%.1f  y[10]=%.1f  y[N-1]=%.1f\n",
                y[0], y[1], y[10], y[N - 1]);
    return 0;
}
