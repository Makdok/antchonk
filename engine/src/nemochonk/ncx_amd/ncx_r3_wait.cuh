// ncx_r3_wait.cuh - what a kernel needs to wait for another queue or for the host (ncx_r3_ahead.hpp), and to be launched beside the kernels before it. gfx11.
#pragma once
#if defined(STRATA_USE_HIP)
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include <hip/hip_ext.h>

namespace ncx {
namespace r3wait {

enum Who : uint32_t { WHO_W2 = 1, WHO_LATE, WHO_JOB, WHO_GATE, WHO_START, WHO_STEP, WHO_CHOICE, WHO_SUM, WHO_GDP, WHO_OUT, WHO_FIX = 16, WHO_OPEN, WHO_LIN, WHO_EXP, WHO_STATES, WHO_SCAN };

template <class V>
__device__ __forceinline__ void put(V& x, V v) { *const_cast<volatile V*>(&x) = v; }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
__device__ __forceinline__ uint64_t clock100() { return __builtin_amdgcn_s_sendmsg_rtnl(0x83); }  // 100 MHz
// Scalar loads past the caches, of an address all the lanes share. The wait is in the same block: outside of it the compiler is free to read the registers first.
__device__ __forceinline__ uint64_t poll64(const void* p) {
    uint64_t v;
    __asm__ volatile("s_load_b64 %0, %1, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(v) : "s"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t poll32(const void* p) {
    uint32_t v;
    __asm__ volatile("s_load_b32 %0, %1, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(v) : "s"(p) : "memory");
    return v;
}
typedef unsigned u32v8 __attribute__((ext_vector_type(8)));
// Are the first `n` of 8 words all equal to `tag`?
__device__ __forceinline__ bool poll_all(const uint32_t* p, int n, uint32_t tag) {
    u32v8 v;
    __asm__ volatile("s_load_b256 %0, %1, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(v) : "s"(p) : "memory");
    uint32_t d = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) d |= i < n ? v[i] ^ tag : 0u;
    return d == 0u;
}
// A value all the lanes share, in scalar registers.
__device__ __forceinline__ uint32_t same(uint32_t v) { return (uint32_t)__builtin_amdgcn_readfirstlane((int)v); }
__device__ __forceinline__ uint64_t same64(uint64_t v) { return (uint64_t)same((uint32_t)(v >> 32)) << 32 | same((uint32_t)v); }
#endif

// What `stop` holds when a wait was given up: who waited (WHO_*), and when, to tell which one was the first.
__device__ __forceinline__ uint32_t gave_up(uint32_t who, uint64_t clock) { return who | (uint32_t)(clock >> 10) << 8; }

// When each kind of wait was given up first, for the message of the host (tell_stops())
__device__ __forceinline__ void note(uint32_t* stop, uint32_t who, uint64_t t) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if (poll32(stop + 32 + who) == 0u) put(stop[32 + who], (uint32_t)t | 1u);
#endif
}

// Waits until the first half of the 8 bytes at `word` is `tag` and returns the second half; 0 when the wait was given up. ONE wave waits, the others sleep at the barrier.
__device__ __forceinline__ uint32_t wait_for(const void* word, uint32_t tag, uint32_t* stop, uint32_t limit_ms, uint32_t who) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    uint64_t t0 = 0;
    for (uint32_t turn = 1;; ++turn) {
        const uint64_t v = poll64(word);
        if ((uint32_t)v == tag) return (uint32_t)(v >> 32);
        if ((turn & 63) != 0) continue;  // the clock is a message to another block of the chip: rarely
        const uint64_t t = clock100();
        if (t0 == 0) t0 = t;
        if (poll32(stop) != 0) { note(stop, who, t); return 0; }
        if (t - t0 > (uint64_t)limit_ms * 100000u) {
            put(*stop, gave_up(who, t));
            note(stop, who, t);
            return 0;
        }
    }
#else
    return 0;  // ahead_card_ok(): never launched
#endif
}

// Waits until the first `n` words (8 at most) are all `tag`.
__device__ __forceinline__ void wait_all(const uint32_t* words, int n, uint32_t tag, uint32_t* stop, uint32_t limit_ms, uint32_t who) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    uint64_t t0 = 0;
    for (uint32_t turn = 1; !poll_all(words, n, tag); ++turn) {
        if ((turn & 63) != 0) continue;
        const uint64_t t = clock100();
        if (t0 == 0) t0 = t;
        if (poll32(stop) != 0) { note(stop, who, t); return; }
        if (t - t0 > (uint64_t)limit_ms * 100000u) {
            put(*stop, gave_up(who, t));
            note(stop, who, t);
            return;
        }
    }
#endif
}

// ---- Values that tell by themselves that they are there ----
// A kernel launched beside the one that writes its inputs reads them at once, and reads again those that are still EMPTY: no end of kernel, no signal, no second round trip to the
// memory once the last value is written. The places are emptied by a kernel the queues put before the writer. EMPTY is a NaN that no operation gives, as a float and as two bf16.
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
constexpr uint32_t EMPTY8 = 0x80808080u;  // four int8 between -127 and 127
__device__ __forceinline__ bool half_empty(uint32_t v) { return (((~v) - 0x00010001u) & v & 0x80008000u) != 0u; }  // one of the two bf16

// How long a wave waits: until `stop` is raised, by itself after `limit_ms`.
struct Patience {
    uint32_t* stop;
    uint32_t limit_ms, who, turn = 0;
    uint64_t t0 = 0;
    __device__ __forceinline__ Patience(uint32_t* s, uint32_t ms, uint32_t w) : stop(s), limit_ms(ms), who(w) {}
    __device__ __forceinline__ bool over() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        if ((++turn & 63u) != 0u) return false;
        const uint64_t t = clock100();
        if (t0 == 0) t0 = t;
        if (poll32(stop) != 0u) { note(stop, who, t); return true; }
        if (t - t0 <= (uint64_t)limit_ms * 100000u) return false;
        put(*stop, gave_up(who, t));
        note(stop, who, t);
#endif
        return true;
    }
};
// Vector loads past the caches of the unit. fresh*(): several of them make one trip to the memory together, the compiler waits where the first one is used.
__device__ __forceinline__ uint32_t fresh32(const void* p) { return __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ uint2 fresh64(const void* p) {
    const uint64_t v = __hip_atomic_load(reinterpret_cast<const uint64_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return make_uint2((uint32_t)v, (uint32_t)(v >> 32));
}
__device__ __forceinline__ uint2 again64(const void* p) {
    uint64_t v = 0;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __asm__ volatile("global_load_b64 %0, %1, off glc dlc\n s_waitcnt vmcnt(0)" : "=&v"(v) : "v"(p) : "memory");
#endif
    return make_uint2((uint32_t)v, (uint32_t)(v >> 32));
}
typedef unsigned u32v4 __attribute__((ext_vector_type(4)));
// 16 bytes at a and 4 at b for each of N rows: one trip to the memory for all
template <int N>
__device__ __forceinline__ void again_rows(const void* const (&a)[N], const void* const (&b)[N], u32v4 (&va)[N], uint32_t (&vb)[N]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    static_assert(N >= 1 && N <= 4);
    if constexpr (N == 4)
        __asm__ volatile("global_load_b128 %0, %8, off glc dlc\n global_load_b32 %1, %9, off glc dlc\n global_load_b128 %2, %10, off glc dlc\n global_load_b32 %3, %11, off glc dlc\n"
                         "global_load_b128 %4, %12, off glc dlc\n global_load_b32 %5, %13, off glc dlc\n global_load_b128 %6, %14, off glc dlc\n global_load_b32 %7, %15, off glc dlc\n"
                         "s_waitcnt vmcnt(0)"
                         : "=&v"(va[0]), "=&v"(vb[0]), "=&v"(va[1]), "=&v"(vb[1]), "=&v"(va[2]), "=&v"(vb[2]), "=&v"(va[3]), "=&v"(vb[3])
                         : "v"(a[0]), "v"(b[0]), "v"(a[1]), "v"(b[1]), "v"(a[2]), "v"(b[2]), "v"(a[3]), "v"(b[3]) : "memory");
    else if constexpr (N == 1)
        __asm__ volatile("global_load_b128 %0, %2, off glc dlc\n global_load_b32 %1, %3, off glc dlc\n s_waitcnt vmcnt(0)" : "=&v"(va[0]), "=&v"(vb[0]) : "v"(a[0]), "v"(b[0]) : "memory");
    else if constexpr (N == 2)
        __asm__ volatile("global_load_b128 %0, %4, off glc dlc\n global_load_b32 %1, %5, off glc dlc\n global_load_b128 %2, %6, off glc dlc\n global_load_b32 %3, %7, off glc dlc\n"
                         "s_waitcnt vmcnt(0)"
                         : "=&v"(va[0]), "=&v"(vb[0]), "=&v"(va[1]), "=&v"(vb[1]) : "v"(a[0]), "v"(b[0]), "v"(a[1]), "v"(b[1]) : "memory");
    else
        __asm__ volatile("global_load_b128 %0, %6, off glc dlc\n global_load_b32 %1, %7, off glc dlc\n global_load_b128 %2, %8, off glc dlc\n global_load_b32 %3, %9, off glc dlc\n"
                         "global_load_b128 %4, %10, off glc dlc\n global_load_b32 %5, %11, off glc dlc\n s_waitcnt vmcnt(0)"
                         : "=&v"(va[0]), "=&v"(vb[0]), "=&v"(va[1]), "=&v"(vb[1]), "=&v"(va[2]), "=&v"(vb[2])
                         : "v"(a[0]), "v"(b[0]), "v"(a[1]), "v"(b[1]), "v"(a[2]), "v"(b[2]) : "memory");
#endif
}
// The OR of 48 words, 64-byte aligned, by one scalar trip past the caches: its sign bit tells whether one of 48 positive floats is still EMPTY
__device__ __forceinline__ uint32_t signs48(const void* p) {
    uint32_t d = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    typedef unsigned u32v16 __attribute__((ext_vector_type(16)));
    u32v16 a, b, c;
    __asm__ volatile("s_load_b512 %0, %3, 0x0 glc dlc\n s_load_b512 %1, %3, 0x40 glc dlc\n s_load_b512 %2, %3, 0x80 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(a), "=&s"(b), "=&s"(c) : "s"(p) : "memory");
    #pragma unroll
    for (int i = 0; i < 16; ++i) d |= a[i] | b[i] | c[i];
#endif
    return d & 0x80000000u;
}
// A fifth of a microsecond without a load
__device__ __forceinline__ void nap() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_s_sleep(8);
#endif
}
// 16 bytes at each of N places: one trip
template <int N>
__device__ __forceinline__ void again128s(const void* const (&p)[N], u32v4 (&v)[N]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    static_assert(N >= 1 && N <= 4);
    if constexpr (N == 1)
        __asm__ volatile("global_load_b128 %0, %1, off glc dlc\n s_waitcnt vmcnt(0)" : "=&v"(v[0]) : "v"(p[0]) : "memory");
    else if constexpr (N == 2)
        __asm__ volatile("global_load_b128 %0, %2, off glc dlc\n global_load_b128 %1, %3, off glc dlc\n s_waitcnt vmcnt(0)" : "=&v"(v[0]), "=&v"(v[1]) : "v"(p[0]), "v"(p[1]) : "memory");
    else if constexpr (N == 3)
        __asm__ volatile("global_load_b128 %0, %3, off glc dlc\n global_load_b128 %1, %4, off glc dlc\n global_load_b128 %2, %5, off glc dlc\n s_waitcnt vmcnt(0)"
                         : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]) : "v"(p[0]), "v"(p[1]), "v"(p[2]) : "memory");
    else
        __asm__ volatile("global_load_b128 %0, %4, off glc dlc\n global_load_b128 %1, %5, off glc dlc\n global_load_b128 %2, %6, off glc dlc\n global_load_b128 %3, %7, off glc dlc\n"
                         "s_waitcnt vmcnt(0)"
                         : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]) : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]) : "memory");
#endif
}
// Eight 16-bit values at once: one trip to the memory for all
__device__ __forceinline__ void again16x8(const uint16_t* const (&p)[8], uint32_t (&v)[8]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __asm__ volatile("global_load_u16 %0, %8, off glc dlc\n global_load_u16 %1, %9, off glc dlc\n global_load_u16 %2, %10, off glc dlc\n global_load_u16 %3, %11, off glc dlc\n"
                     "global_load_u16 %4, %12, off glc dlc\n global_load_u16 %5, %13, off glc dlc\n global_load_u16 %6, %14, off glc dlc\n global_load_u16 %7, %15, off glc dlc\n"
                     "s_waitcnt vmcnt(0)"
                     : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]), "=&v"(v[5]), "=&v"(v[6]), "=&v"(v[7])
                     : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]), "v"(p[4]), "v"(p[5]), "v"(p[6]), "v"(p[7]) : "memory");
#endif
}
__device__ __forceinline__ bool any_lane(bool x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ballot_w32(x) != 0u;
#else
    return x;
#endif
}

}  // namespace r3wait

// Two kernels of one stream are kept apart by a barrier, and the caches are emptied. A kernel launched this way starts at once, beside the ones before it (0.4 us instead of
// 1.3 us and the end of the slowest wave); the next one launched the usual way waits for all of them.
template <class... A>
inline cudaError_t launch_kernel(bool beside, void (*kernel)(A...), dim3 grid, dim3 block, cudaStream_t st, std::type_identity_t<A>... a) {
    void* args[] = {(void*)&a...};
    return hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grid, block, args, 0, st, nullptr, nullptr, beside ? hipExtAnyOrderLaunch : 0);
}
template <class... A>
inline cudaError_t launch_beside(void (*kernel)(A...), dim3 grid, dim3 block, cudaStream_t st, std::type_identity_t<A>... a) {
    return launch_kernel(true, kernel, grid, block, st, a...);
}
}  // namespace ncx
#endif  // STRATA_USE_HIP
