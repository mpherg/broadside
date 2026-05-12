/* broadside/c_api.h - C bindings.
 *
 * Conventions:
 *   * Every type is an opaque-ish struct with aligned `v[]` storage;
 *     the lane count is fixed at compile time and exposed via a macro.
 *   * Functions take pointers to output and inputs (no return-by-value of
 *     SIMD types, since the C ABI can't reliably pass __m256/__m512 etc).
 *   * `out` may alias inputs.
 *   * Headers are valid C11 and C++.
 *
 * The active SIMD width matches the widest ISA the library was compiled for.
 * Query it at runtime via bs_capabilities() or at compile time via the
 * BS_*_LANES macros.
 */
#ifndef BROADSIDE_C_API_H
#define BROADSIDE_C_API_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

#if !defined(BS_ALIGNAS)
    #if defined(__cplusplus)
        #define BS_ALIGNAS(n) alignas(n)
    #elif defined(_MSC_VER)
        #define BS_ALIGNAS(n) __declspec(align(n))
    #else
        #define BS_ALIGNAS(n) _Alignas(n)
    #endif
#endif

/* ---------------------------------------------------------------------------
 * Lane-count and alignment constants. These are baked at compile time to
 * match the C++ default_arch the library was built with.
 * ------------------------------------------------------------------------- */
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
    #define BS_VECTOR_BYTES 64
    #define BS_BACKEND_NAME "avx512"
#elif defined(__AVX2__)
    #define BS_VECTOR_BYTES 32
    #define BS_BACKEND_NAME "avx2"
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    #define BS_VECTOR_BYTES 16
    #define BS_BACKEND_NAME "neon"
#else
    #define BS_VECTOR_BYTES 16
    #define BS_BACKEND_NAME "scalar"
#endif

#define BS_F32_LANES (BS_VECTOR_BYTES / 4)
#define BS_F64_LANES (BS_VECTOR_BYTES / 8)
#define BS_I32_LANES (BS_VECTOR_BYTES / 4)

/* ---------------------------------------------------------------------------
 * Batch and mask types. The user allocates these on the stack or heap.
 * `v[]` is the lane storage; treat it as opaque from C - read/write only
 * through bs_*_get / bs_*_set or by bulk load/store.
 * ------------------------------------------------------------------------- */
typedef struct { BS_ALIGNAS(BS_VECTOR_BYTES) float    v[BS_F32_LANES]; } bs_f32_batch_t;
typedef struct { BS_ALIGNAS(BS_VECTOR_BYTES) double   v[BS_F64_LANES]; } bs_f64_batch_t;
typedef struct { BS_ALIGNAS(BS_VECTOR_BYTES) int32_t  v[BS_I32_LANES]; } bs_i32_batch_t;

/* Mask types are represented as one bool per lane to keep the ABI portable. */
typedef struct { BS_ALIGNAS(BS_VECTOR_BYTES) uint8_t b[BS_F32_LANES]; } bs_f32_mask_t;
typedef struct { BS_ALIGNAS(BS_VECTOR_BYTES) uint8_t b[BS_F64_LANES]; } bs_f64_mask_t;
typedef struct { BS_ALIGNAS(BS_VECTOR_BYTES) uint8_t b[BS_I32_LANES]; } bs_i32_mask_t;

/* ---------------------------------------------------------------------------
 * Capability query
 * ------------------------------------------------------------------------- */
typedef struct {
    const char* backend_name; /* "scalar" / "avx2" / "avx512" / "neon" */
    size_t      vector_bytes; /* register width in bytes              */
    size_t      f32_lanes;
    size_t      f64_lanes;
    size_t      i32_lanes;
} bs_capabilities_t;

bs_capabilities_t bs_capabilities(void);

/* ---------------------------------------------------------------------------
 * float (f32) operations
 * ------------------------------------------------------------------------- */
void bs_f32_load   (bs_f32_batch_t* out, const float* p);   /* unaligned */
void bs_f32_load_a (bs_f32_batch_t* out, const float* p);   /* aligned   */
void bs_f32_store  (float* p, const bs_f32_batch_t* a);
void bs_f32_store_a(float* p, const bs_f32_batch_t* a);
void bs_f32_broadcast(bs_f32_batch_t* out, float x);

void bs_f32_add(bs_f32_batch_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_sub(bs_f32_batch_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_mul(bs_f32_batch_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_div(bs_f32_batch_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_neg(bs_f32_batch_t* out, const bs_f32_batch_t* a);
void bs_f32_abs(bs_f32_batch_t* out, const bs_f32_batch_t* a);
void bs_f32_min(bs_f32_batch_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_max(bs_f32_batch_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_fma(bs_f32_batch_t* out, const bs_f32_batch_t* a,
                const bs_f32_batch_t* b, const bs_f32_batch_t* c);
void bs_f32_sqrt(bs_f32_batch_t* out, const bs_f32_batch_t* a);

void bs_f32_cmp_eq(bs_f32_mask_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_cmp_lt(bs_f32_mask_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_cmp_le(bs_f32_mask_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_cmp_gt(bs_f32_mask_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);
void bs_f32_cmp_ge(bs_f32_mask_t* out, const bs_f32_batch_t* a, const bs_f32_batch_t* b);

void bs_f32_select(bs_f32_batch_t* out, const bs_f32_mask_t* m,
                   const bs_f32_batch_t* a, const bs_f32_batch_t* b);

float bs_f32_hadd(const bs_f32_batch_t* a);
float bs_f32_hmin(const bs_f32_batch_t* a);
float bs_f32_hmax(const bs_f32_batch_t* a);

int  bs_f32_mask_any (const bs_f32_mask_t* m);
int  bs_f32_mask_all (const bs_f32_mask_t* m);
int  bs_f32_mask_none(const bs_f32_mask_t* m);
size_t bs_f32_mask_popcount(const bs_f32_mask_t* m);

/* ---------------------------------------------------------------------------
 * double (f64) operations
 * ------------------------------------------------------------------------- */
void bs_f64_load   (bs_f64_batch_t* out, const double* p);
void bs_f64_load_a (bs_f64_batch_t* out, const double* p);
void bs_f64_store  (double* p, const bs_f64_batch_t* a);
void bs_f64_store_a(double* p, const bs_f64_batch_t* a);
void bs_f64_broadcast(bs_f64_batch_t* out, double x);

void bs_f64_add(bs_f64_batch_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_sub(bs_f64_batch_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_mul(bs_f64_batch_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_div(bs_f64_batch_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_neg(bs_f64_batch_t* out, const bs_f64_batch_t* a);
void bs_f64_abs(bs_f64_batch_t* out, const bs_f64_batch_t* a);
void bs_f64_min(bs_f64_batch_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_max(bs_f64_batch_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_fma(bs_f64_batch_t* out, const bs_f64_batch_t* a,
                const bs_f64_batch_t* b, const bs_f64_batch_t* c);
void bs_f64_sqrt(bs_f64_batch_t* out, const bs_f64_batch_t* a);

void bs_f64_cmp_eq(bs_f64_mask_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_cmp_lt(bs_f64_mask_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_cmp_le(bs_f64_mask_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_cmp_gt(bs_f64_mask_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);
void bs_f64_cmp_ge(bs_f64_mask_t* out, const bs_f64_batch_t* a, const bs_f64_batch_t* b);

void bs_f64_select(bs_f64_batch_t* out, const bs_f64_mask_t* m,
                   const bs_f64_batch_t* a, const bs_f64_batch_t* b);

double bs_f64_hadd(const bs_f64_batch_t* a);
double bs_f64_hmin(const bs_f64_batch_t* a);
double bs_f64_hmax(const bs_f64_batch_t* a);

/* ---------------------------------------------------------------------------
 * int32_t (i32) operations
 * ------------------------------------------------------------------------- */
void bs_i32_load   (bs_i32_batch_t* out, const int32_t* p);
void bs_i32_load_a (bs_i32_batch_t* out, const int32_t* p);
void bs_i32_store  (int32_t* p, const bs_i32_batch_t* a);
void bs_i32_store_a(int32_t* p, const bs_i32_batch_t* a);
void bs_i32_broadcast(bs_i32_batch_t* out, int32_t x);

void bs_i32_add(bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_sub(bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_mul(bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_neg(bs_i32_batch_t* out, const bs_i32_batch_t* a);
void bs_i32_abs(bs_i32_batch_t* out, const bs_i32_batch_t* a);
void bs_i32_min(bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_max(bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);

void bs_i32_and(bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_or (bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_xor(bs_i32_batch_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_not(bs_i32_batch_t* out, const bs_i32_batch_t* a);
void bs_i32_shl(bs_i32_batch_t* out, const bs_i32_batch_t* a, int n);
void bs_i32_shr(bs_i32_batch_t* out, const bs_i32_batch_t* a, int n);

void bs_i32_cmp_eq(bs_i32_mask_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_cmp_lt(bs_i32_mask_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);
void bs_i32_cmp_gt(bs_i32_mask_t* out, const bs_i32_batch_t* a, const bs_i32_batch_t* b);

void bs_i32_select(bs_i32_batch_t* out, const bs_i32_mask_t* m,
                   const bs_i32_batch_t* a, const bs_i32_batch_t* b);

int32_t bs_i32_hadd(const bs_i32_batch_t* a);
int32_t bs_i32_hmin(const bs_i32_batch_t* a);
int32_t bs_i32_hmax(const bs_i32_batch_t* a);

/* ---------------------------------------------------------------------------
 * Aligned heap allocation - allocate a buffer aligned for the active backend.
 * Returns NULL on failure.
 * ------------------------------------------------------------------------- */
void* bs_aligned_alloc(size_t n_bytes);
void  bs_aligned_free (void* p);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BROADSIDE_C_API_H */
