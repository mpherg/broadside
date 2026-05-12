// src/c_api.cpp - Implementation of the C ABI. Each function loads the C
// struct into a C++ batch, performs the op, and stores it back. The compiler
// inlines the load/store at any optimisation level since the structs are
// aligned to the register width.
#include "broadside/c_api.h"

#include <cstring>

#include "broadside/broadside.hpp"

using namespace broadside;

namespace {

// ----- Conversion helpers ----------------------------------------------------
template <element_type T, arch_tag Arch>
inline batch<T, Arch> load_batch(const T* v) noexcept {
    return batch<T, Arch>::load_aligned(v);
}

template <element_type T, arch_tag Arch>
inline void store_batch(T* v, batch<T, Arch> b) noexcept {
    b.store_aligned(v);
}

template <element_type T, arch_tag Arch>
inline void store_mask(std::uint8_t* dst, batch_bool<T, Arch> m) noexcept {
    // Materialise mask to a per-lane byte (1 if true, 0 if false) via
    // select on a batch of 1s/0s.
    constexpr std::size_t N = batch_bool<T, Arch>::size;
    alignas(64) T tmp[N];
    auto picked = select(m, batch<T, Arch>::broadcast(T(1)),
                            batch<T, Arch>::broadcast(T(0)));
    picked.store_aligned(tmp);
    for (std::size_t i = 0; i < N; ++i) dst[i] = tmp[i] != T(0) ? 1u : 0u;
}

template <element_type T, arch_tag Arch>
inline batch_bool<T, Arch> load_mask(const std::uint8_t* src) noexcept {
    constexpr std::size_t N = batch_bool<T, Arch>::size;
    alignas(64) T tmp[N];
    for (std::size_t i = 0; i < N; ++i) tmp[i] = src[i] ? T(1) : T(0);
    auto ones = batch<T, Arch>::broadcast(T(1));
    return batch<T, Arch>::load_aligned(tmp) == ones;
}

} // namespace

// ----- Capability query ------------------------------------------------------
extern "C" bs_capabilities_t bs_capabilities(void) {
    bs_capabilities_t c{};
    c.backend_name = default_arch_name.data();
    c.vector_bytes = BS_VECTOR_BYTES;
    c.f32_lanes    = BS_F32_LANES;
    c.f64_lanes    = BS_F64_LANES;
    c.i32_lanes    = BS_I32_LANES;
    return c;
}

extern "C" void* bs_aligned_alloc(size_t n) {
    return aligned_alloc_bytes(BS_VECTOR_BYTES, n);
}
extern "C" void bs_aligned_free(void* p) { aligned_free(p); }

// =============================================================================
// f32
// =============================================================================
extern "C" void bs_f32_load   (bs_f32_batch_t* o, const float* p) {
    auto b = batch<float>::load_unaligned(p); b.store_aligned(o->v);
}
extern "C" void bs_f32_load_a (bs_f32_batch_t* o, const float* p) {
    auto b = batch<float>::load_aligned(p);   b.store_aligned(o->v);
}
extern "C" void bs_f32_store  (float* p, const bs_f32_batch_t* a) {
    batch<float>::load_aligned(a->v).store_unaligned(p);
}
extern "C" void bs_f32_store_a(float* p, const bs_f32_batch_t* a) {
    batch<float>::load_aligned(a->v).store_aligned(p);
}
extern "C" void bs_f32_broadcast(bs_f32_batch_t* o, float x) {
    batch<float>::broadcast(x).store_aligned(o->v);
}

#define BS_F32_BINOP(name, op)                                                 \
extern "C" void bs_f32_##name(bs_f32_batch_t* o,                               \
                              const bs_f32_batch_t* a,                         \
                              const bs_f32_batch_t* b) {                       \
    auto va = load_batch<float, default_arch>(a->v);                           \
    auto vb = load_batch<float, default_arch>(b->v);                           \
    store_batch<float, default_arch>(o->v, op);                                \
}
BS_F32_BINOP(add, va + vb)
BS_F32_BINOP(sub, va - vb)
BS_F32_BINOP(mul, va * vb)
BS_F32_BINOP(div, va / vb)
BS_F32_BINOP(min, min(va, vb))
BS_F32_BINOP(max, max(va, vb))
#undef BS_F32_BINOP

extern "C" void bs_f32_neg(bs_f32_batch_t* o, const bs_f32_batch_t* a) {
    store_batch<float, default_arch>(o->v, -load_batch<float, default_arch>(a->v));
}
extern "C" void bs_f32_abs(bs_f32_batch_t* o, const bs_f32_batch_t* a) {
    store_batch<float, default_arch>(o->v, abs(load_batch<float, default_arch>(a->v)));
}
extern "C" void bs_f32_fma(bs_f32_batch_t* o, const bs_f32_batch_t* a,
                            const bs_f32_batch_t* b, const bs_f32_batch_t* c) {
    auto va = load_batch<float, default_arch>(a->v);
    auto vb = load_batch<float, default_arch>(b->v);
    auto vc = load_batch<float, default_arch>(c->v);
    store_batch<float, default_arch>(o->v, fma(va, vb, vc));
}
extern "C" void bs_f32_sqrt(bs_f32_batch_t* o, const bs_f32_batch_t* a) {
    store_batch<float, default_arch>(o->v, sqrt(load_batch<float, default_arch>(a->v)));
}

#define BS_F32_CMP(name, op)                                                   \
extern "C" void bs_f32_cmp_##name(bs_f32_mask_t* m,                            \
                                  const bs_f32_batch_t* a,                     \
                                  const bs_f32_batch_t* b) {                   \
    auto va = load_batch<float, default_arch>(a->v);                           \
    auto vb = load_batch<float, default_arch>(b->v);                           \
    store_mask<float, default_arch>(m->b, op);                                 \
}
BS_F32_CMP(eq, va == vb)
BS_F32_CMP(lt, va <  vb)
BS_F32_CMP(le, va <= vb)
BS_F32_CMP(gt, va >  vb)
BS_F32_CMP(ge, va >= vb)
#undef BS_F32_CMP

extern "C" void bs_f32_select(bs_f32_batch_t* o, const bs_f32_mask_t* m,
                              const bs_f32_batch_t* a, const bs_f32_batch_t* b) {
    auto mm = load_mask <float, default_arch>(m->b);
    auto va = load_batch<float, default_arch>(a->v);
    auto vb = load_batch<float, default_arch>(b->v);
    store_batch<float, default_arch>(o->v, select(mm, va, vb));
}

extern "C" float bs_f32_hadd(const bs_f32_batch_t* a) { return hadd(load_batch<float, default_arch>(a->v)); }
extern "C" float bs_f32_hmin(const bs_f32_batch_t* a) { return hmin(load_batch<float, default_arch>(a->v)); }
extern "C" float bs_f32_hmax(const bs_f32_batch_t* a) { return hmax(load_batch<float, default_arch>(a->v)); }

extern "C" int bs_f32_mask_any (const bs_f32_mask_t* m) { return load_mask<float, default_arch>(m->b).any (); }
extern "C" int bs_f32_mask_all (const bs_f32_mask_t* m) { return load_mask<float, default_arch>(m->b).all (); }
extern "C" int bs_f32_mask_none(const bs_f32_mask_t* m) { return load_mask<float, default_arch>(m->b).none(); }
extern "C" size_t bs_f32_mask_popcount(const bs_f32_mask_t* m) {
    return load_mask<float, default_arch>(m->b).count();
}

// =============================================================================
// f64
// =============================================================================
extern "C" void bs_f64_load   (bs_f64_batch_t* o, const double* p) {
    batch<double>::load_unaligned(p).store_aligned(o->v);
}
extern "C" void bs_f64_load_a (bs_f64_batch_t* o, const double* p) {
    batch<double>::load_aligned(p).store_aligned(o->v);
}
extern "C" void bs_f64_store  (double* p, const bs_f64_batch_t* a) {
    batch<double>::load_aligned(a->v).store_unaligned(p);
}
extern "C" void bs_f64_store_a(double* p, const bs_f64_batch_t* a) {
    batch<double>::load_aligned(a->v).store_aligned(p);
}
extern "C" void bs_f64_broadcast(bs_f64_batch_t* o, double x) {
    batch<double>::broadcast(x).store_aligned(o->v);
}

#define BS_F64_BINOP(name, op)                                                 \
extern "C" void bs_f64_##name(bs_f64_batch_t* o,                               \
                              const bs_f64_batch_t* a,                         \
                              const bs_f64_batch_t* b) {                       \
    auto va = load_batch<double, default_arch>(a->v);                          \
    auto vb = load_batch<double, default_arch>(b->v);                          \
    store_batch<double, default_arch>(o->v, op);                               \
}
BS_F64_BINOP(add, va + vb)
BS_F64_BINOP(sub, va - vb)
BS_F64_BINOP(mul, va * vb)
BS_F64_BINOP(div, va / vb)
BS_F64_BINOP(min, min(va, vb))
BS_F64_BINOP(max, max(va, vb))
#undef BS_F64_BINOP

extern "C" void bs_f64_neg(bs_f64_batch_t* o, const bs_f64_batch_t* a) {
    store_batch<double, default_arch>(o->v, -load_batch<double, default_arch>(a->v));
}
extern "C" void bs_f64_abs(bs_f64_batch_t* o, const bs_f64_batch_t* a) {
    store_batch<double, default_arch>(o->v, abs(load_batch<double, default_arch>(a->v)));
}
extern "C" void bs_f64_fma(bs_f64_batch_t* o, const bs_f64_batch_t* a,
                            const bs_f64_batch_t* b, const bs_f64_batch_t* c) {
    auto va = load_batch<double, default_arch>(a->v);
    auto vb = load_batch<double, default_arch>(b->v);
    auto vc = load_batch<double, default_arch>(c->v);
    store_batch<double, default_arch>(o->v, fma(va, vb, vc));
}
extern "C" void bs_f64_sqrt(bs_f64_batch_t* o, const bs_f64_batch_t* a) {
    store_batch<double, default_arch>(o->v, sqrt(load_batch<double, default_arch>(a->v)));
}

#define BS_F64_CMP(name, op)                                                   \
extern "C" void bs_f64_cmp_##name(bs_f64_mask_t* m,                            \
                                  const bs_f64_batch_t* a,                     \
                                  const bs_f64_batch_t* b) {                   \
    auto va = load_batch<double, default_arch>(a->v);                          \
    auto vb = load_batch<double, default_arch>(b->v);                          \
    store_mask<double, default_arch>(m->b, op);                                \
}
BS_F64_CMP(eq, va == vb)
BS_F64_CMP(lt, va <  vb)
BS_F64_CMP(le, va <= vb)
BS_F64_CMP(gt, va >  vb)
BS_F64_CMP(ge, va >= vb)
#undef BS_F64_CMP

extern "C" void bs_f64_select(bs_f64_batch_t* o, const bs_f64_mask_t* m,
                              const bs_f64_batch_t* a, const bs_f64_batch_t* b) {
    auto mm = load_mask <double, default_arch>(m->b);
    auto va = load_batch<double, default_arch>(a->v);
    auto vb = load_batch<double, default_arch>(b->v);
    store_batch<double, default_arch>(o->v, select(mm, va, vb));
}

extern "C" double bs_f64_hadd(const bs_f64_batch_t* a) { return hadd(load_batch<double, default_arch>(a->v)); }
extern "C" double bs_f64_hmin(const bs_f64_batch_t* a) { return hmin(load_batch<double, default_arch>(a->v)); }
extern "C" double bs_f64_hmax(const bs_f64_batch_t* a) { return hmax(load_batch<double, default_arch>(a->v)); }

// =============================================================================
// i32
// =============================================================================
extern "C" void bs_i32_load   (bs_i32_batch_t* o, const int32_t* p) {
    batch<std::int32_t>::load_unaligned(p).store_aligned(o->v);
}
extern "C" void bs_i32_load_a (bs_i32_batch_t* o, const int32_t* p) {
    batch<std::int32_t>::load_aligned(p).store_aligned(o->v);
}
extern "C" void bs_i32_store  (int32_t* p, const bs_i32_batch_t* a) {
    batch<std::int32_t>::load_aligned(a->v).store_unaligned(p);
}
extern "C" void bs_i32_store_a(int32_t* p, const bs_i32_batch_t* a) {
    batch<std::int32_t>::load_aligned(a->v).store_aligned(p);
}
extern "C" void bs_i32_broadcast(bs_i32_batch_t* o, int32_t x) {
    batch<std::int32_t>::broadcast(x).store_aligned(o->v);
}

#define BS_I32_BINOP(name, op)                                                 \
extern "C" void bs_i32_##name(bs_i32_batch_t* o,                               \
                              const bs_i32_batch_t* a,                         \
                              const bs_i32_batch_t* b) {                       \
    auto va = load_batch<std::int32_t, default_arch>(a->v);                    \
    auto vb = load_batch<std::int32_t, default_arch>(b->v);                    \
    store_batch<std::int32_t, default_arch>(o->v, op);                         \
}
BS_I32_BINOP(add, va + vb)
BS_I32_BINOP(sub, va - vb)
BS_I32_BINOP(mul, va * vb)
BS_I32_BINOP(min, min(va, vb))
BS_I32_BINOP(max, max(va, vb))
BS_I32_BINOP(and, va & vb)
BS_I32_BINOP(or,  va | vb)
BS_I32_BINOP(xor, va ^ vb)
#undef BS_I32_BINOP

extern "C" void bs_i32_neg(bs_i32_batch_t* o, const bs_i32_batch_t* a) {
    store_batch<std::int32_t, default_arch>(o->v, -load_batch<std::int32_t, default_arch>(a->v));
}
extern "C" void bs_i32_abs(bs_i32_batch_t* o, const bs_i32_batch_t* a) {
    store_batch<std::int32_t, default_arch>(o->v, abs(load_batch<std::int32_t, default_arch>(a->v)));
}
extern "C" void bs_i32_not(bs_i32_batch_t* o, const bs_i32_batch_t* a) {
    store_batch<std::int32_t, default_arch>(o->v, ~load_batch<std::int32_t, default_arch>(a->v));
}
extern "C" void bs_i32_shl(bs_i32_batch_t* o, const bs_i32_batch_t* a, int n) {
    store_batch<std::int32_t, default_arch>(o->v, load_batch<std::int32_t, default_arch>(a->v) << n);
}
extern "C" void bs_i32_shr(bs_i32_batch_t* o, const bs_i32_batch_t* a, int n) {
    store_batch<std::int32_t, default_arch>(o->v, load_batch<std::int32_t, default_arch>(a->v) >> n);
}

#define BS_I32_CMP(name, op)                                                   \
extern "C" void bs_i32_cmp_##name(bs_i32_mask_t* m,                            \
                                  const bs_i32_batch_t* a,                     \
                                  const bs_i32_batch_t* b) {                   \
    auto va = load_batch<std::int32_t, default_arch>(a->v);                    \
    auto vb = load_batch<std::int32_t, default_arch>(b->v);                    \
    store_mask<std::int32_t, default_arch>(m->b, op);                          \
}
BS_I32_CMP(eq, va == vb)
BS_I32_CMP(lt, va <  vb)
BS_I32_CMP(gt, va >  vb)
#undef BS_I32_CMP

extern "C" void bs_i32_select(bs_i32_batch_t* o, const bs_i32_mask_t* m,
                              const bs_i32_batch_t* a, const bs_i32_batch_t* b) {
    auto mm = load_mask <std::int32_t, default_arch>(m->b);
    auto va = load_batch<std::int32_t, default_arch>(a->v);
    auto vb = load_batch<std::int32_t, default_arch>(b->v);
    store_batch<std::int32_t, default_arch>(o->v, select(mm, va, vb));
}

extern "C" int32_t bs_i32_hadd(const bs_i32_batch_t* a) { return hadd(load_batch<std::int32_t, default_arch>(a->v)); }
extern "C" int32_t bs_i32_hmin(const bs_i32_batch_t* a) { return hmin(load_batch<std::int32_t, default_arch>(a->v)); }
extern "C" int32_t bs_i32_hmax(const bs_i32_batch_t* a) { return hmax(load_batch<std::int32_t, default_arch>(a->v)); }
