/* Dot product using the C API. */
#include <stdio.h>
#include <stdlib.h>

#include "broadside/c_api.h"

static float dot(const float* x, const float* y, size_t n) {
    bs_f32_batch_t xv, yv, acc;
    bs_f32_broadcast(&acc, 0.0f);

    size_t i = 0;
    for (; i + BS_F32_LANES <= n; i += BS_F32_LANES) {
        bs_f32_load(&xv, x + i);
        bs_f32_load(&yv, y + i);
        /* acc = fma(xv, yv, acc) */
        bs_f32_fma(&acc, &xv, &yv, &acc);
    }
    float total = bs_f32_hadd(&acc);
    for (; i < n; ++i) total += x[i] * y[i];
    return total;
}

int main(void) {
    enum { N = 256 };
    float* x = (float*)bs_aligned_alloc(N * sizeof(float));
    float* y = (float*)bs_aligned_alloc(N * sizeof(float));
    for (size_t i = 0; i < N; ++i) { x[i] = (float)i; y[i] = 2.0f; }

    float d = dot(x, y, N);
    bs_capabilities_t c = bs_capabilities();
    printf("backend=%s lanes=%zu dot=%.1f\n",
           c.backend_name, c.f32_lanes, (double)d);

    bs_aligned_free(x);
    bs_aligned_free(y);
    return 0;
}
