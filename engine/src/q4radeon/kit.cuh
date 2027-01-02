// kit.cuh - building blocks of the Qwen4 decode path for RDNA3 (gfx11, wave32): waiting for values, 8-bit matrix slabs, moves between lanes.
//
// Every kernel of this path is launched beside the one before it, without a barrier (launch()). It reads its weights first, when its turn comes (Turn), then waits for the VALUES of its inputs:
// the places the stages hand over to each other are filled beforehand with something no stage ever writes (EMPTY, EMPTY8).
//
// The tokens of a step go through a stage one after the other, and each one is handed over at once: the stages behind work for it while this one works for the next. A token more costs a step the
// time of its slowest stage, not that of all of them.
//
// The slab: one wave = 32 rows of the output x 256 columns of the input. A lane owns a row, so the 256 values of the input are the same in all the lanes: they live in scalar
// registers, one scalar trip to the memory brings them all, and the sum over the lanes that a row-per-wave split needs is not there.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include "shapes.hpp"

// A step of several tokens must give the bits of as many steps of one. Left free, the compiler fuses products and sums here and not there, from one width to the next: every fused one is written.
#pragma clang fp contract(off)

// With 96 vector registers a wave never lacks the room for them: 16 waves per SIMD, 384 groups of eight on the card. One more and there are 12: the groups that wait keep the others out.
// Never past what a kernel needs: registers that spill to the memory want a room of their own there, and the launch fails.
#define Q4R_SMALL __attribute__((amdgpu_num_vgpr(96)))

// 1: the kernels of this compilation unit read part of the dense matrices on fewer bits (lean.cuh), 0: all of them on 8, as the file has them
#ifndef Q4R_LEAN
#define Q4R_LEAN 0
#endif

namespace strata::q4r {

typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x16 __attribute__((ext_vector_type(16)));

constexpr int DENSE = Q4R_LEAN ? LEAN : 8;  // the bits of the matrices that may have fewer (lean.cuh says which ones), in this unit
constexpr uint32_t EMPTY = 0xFFFFFFFFu;   // a NaN no operation gives
constexpr uint32_t EMPTY8 = 0x80808080u;  // four int8 between -127 and 127 never give it
constexpr uint32_t WAIT_MS = 1200;        // Windows kills the driver after 2 s
constexpr uint32_t LOOKS = 65536;         // and no wave gives up before it has looked this often, 0.1 s: the clock also runs while another program has the card

// Launches a kernel. `beside`: at once, next to the kernels already there; otherwise it waits for all of them and the caches are emptied.
template <class... A>
inline hipError_t launch(bool beside, hipStream_t st, void (*kernel)(A...), int groups, int threads, std::type_identity_t<A>... a) {
    void* args[] = {(void*)&a...};
    return hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), dim3(groups), dim3(threads), args, 0, st, nullptr, nullptr, beside ? hipExtAnyOrderLaunch : 0);
}
// May a kernel wait for one that is launched after it? Only where nothing comes between the two in the queue: so it is under Windows. AMD's runtime for Linux puts a barrier of its own there each time the
// kernels have used up 256 KB of arguments, every step or two, and under WSL the launches go to the card in lots, each one when the card is done with the lot before. There every kernel stands behind all
// those it waits for. STRATA_Q4R_AHEAD=0: under Windows too, to compare.
inline bool may_run_ahead() {
#ifdef _WIN32
    static const bool yes = [] { const char* v = std::getenv("STRATA_Q4R_AHEAD"); return v == nullptr || v[0] != '0'; }();
    return yes;
#else
    return false;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define Q4R_CARD 1
#define Q4R_FN __device__ __forceinline__

Q4R_FN uint64_t clock100() { return __builtin_amdgcn_s_sendmsg_rtnl(0x83); }  // 100 MHz
Q4R_FN uint32_t same(uint32_t v) { return (uint32_t)__builtin_amdgcn_readfirstlane((int)v); }
Q4R_FN uint64_t same64(uint64_t v) { return (uint64_t)same((uint32_t)(v >> 32)) << 32 | same((uint32_t)v); }
Q4R_FN uint32_t from_lane(uint32_t v, int lane) { return (uint32_t)__builtin_amdgcn_readlane((int)v, lane); }
Q4R_FN bool any_lane(bool x) { return __builtin_amdgcn_ballot_w32(x) != 0u; }
Q4R_FN float as_f(uint32_t v) { return __builtin_bit_cast(float, v); }
Q4R_FN uint32_t as_u(float v) { return __builtin_bit_cast(uint32_t, v); }
Q4R_FN float half_lo(uint32_t v) { return __builtin_bit_cast(_Float16, (uint16_t)v); }
Q4R_FN float half_hi(uint32_t v) { return __builtin_bit_cast(_Float16, (uint16_t)(v >> 16)); }

// ---- memory ----
// The memory of the card, said aloud: a pointer that comes out of a table or out of an asm would otherwise be a "flat" one (two vector registers per address, and every wait for the LDS
// also waits for it).
#define Q4R_MEM __attribute__((address_space(1)))
template <class V> Q4R_FN Q4R_MEM V* in_mem(void* p) { return (Q4R_MEM V*)p; }
template <class V> Q4R_FN const Q4R_MEM V* in_mem(const void* p) { return (const Q4R_MEM V*)p; }
// A store on its way: nobody waits for it here, whoever needs the value watches for it. Never `volatile`: the compiler then has the wave wait until the memory says that it has each word, 0.3 to 0.5 us a word.
template <class V> Q4R_FN void put(void* p, V v) { *(Q4R_MEM V*)p = v; __asm__ volatile("" ::: "memory"); }
Q4R_FN void putf(void* p, float v) { put<uint32_t>(p, as_u(v)); }
// Weights: past the caches. `off` is a vector register even when it could be uniform: a scalar address would go through the small scalar cache.
template <class V> Q4R_FN V weight(const void* base, uint32_t off, int imm = 0) {
    return __builtin_nontemporal_load((const Q4R_MEM V*)(in_mem<uint8_t>(base) + off + imm));
}
// The same for a row far from the others: its scalar address is made just before the load. Left alone the compiler makes the addresses of all the rows first and keeps them in registers.
template <class V> Q4R_FN V weight_far(const void* base, uint32_t off) {
    const Q4R_MEM uint8_t* p = in_mem<uint8_t>(base);
    __asm__ volatile("" : "+s"(p) :: "memory");
    return __builtin_nontemporal_load((const Q4R_MEM V*)(p + off));
}
template <class V> Q4R_FN void keep_far(void* base, uint32_t off, V v) {
    Q4R_MEM uint8_t* p = in_mem<uint8_t>(base);
    __asm__ volatile("" : "+s"(p) :: "memory");
    __builtin_nontemporal_store(v, (Q4R_MEM V*)(p + off));
}
// A row of what one step leaves to the next. NEAR: through the 96 MB cache of the card, where it is still there a step later, and not through the small one in front of it, whose room the stages of the step
// need (slc without dlc: the compiler has no name for it). Otherwise past both, like the weights.
template <bool NEAR> Q4R_FN float from_last(const void* base, uint32_t off) {
    if constexpr (!NEAR) return weight_far<float>(base, off);
    float v;
    __asm__ volatile("global_load_b32 %0, %1, %2 glc slc" : "=v"(v) : "v"(off), "s"(base) : "memory");
    return v;
}
template <bool NEAR> Q4R_FN void for_next(void* base, uint32_t off, float v) {
    if constexpr (!NEAR) keep_far(base, off, v);
    else __asm__ volatile("global_store_b32 %0, %1, %2 slc" :: "v"(off), "v"(v), "s"(base) : "memory");
}
// v only after y (the compiler only, no instruction): keeps a long computation in the order it is written in
Q4R_FN uint32_t after(uint32_t v, float y) { __asm__ volatile("" : "+v"(v) : "v"(y)); return v; }
// What stays the same from a token to the next, made out again in place at the start of each pass: what the compiler can work out before the loop (codes, scales as floats, addresses) would wait in registers
// of its own all along.
template <class V> Q4R_FN void anew(V& v) { __asm__ volatile("" : "+v"(v)); }
Q4R_FN void anew_lane(uint32_t& lane) { anew(lane); lane &= 31u; }  // and it is still small
// Values of another kernel that runs at the same time: past the caches of the unit
Q4R_FN uint32_t fresh(const void* p) { return __hip_atomic_load(in_mem<uint32_t>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
Q4R_FN uint32_t poll32(const void* p) {
    uint32_t v;
    __asm__ volatile("s_load_b32 %0, %1, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(v) : "s"(p) : "memory");
    return v;
}
Q4R_FN u32x4 poll128(const void* p) {
    u32x4 v;
    __asm__ volatile("s_load_b128 %0, %1, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(v) : "s"(p) : "memory");
    return v;
}
// Everything this wave has written so far is in the memory of the card
Q4R_FN void written() { __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory"); }
// Barrier of a group for data that lives in the LDS only: loads of the memory of the card stay in flight
Q4R_FN void meet() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- between lanes ----
template <int M> Q4R_FN uint32_t swap_xor(uint32_t x) { return __builtin_amdgcn_update_dpp(x, x, 0x160 + M, 0xf, 0xf, false); }  // lane ^ M, 1 <= M <= 15
template <int M> Q4R_FN float swap_xor(float x) { return as_f(swap_xor<M>(as_u(x))); }
// AMD's clang 21 moves this one into the branch of the only lane that uses the result, where the other lanes are asleep and nothing comes from them: the asm keeps it here.
Q4R_FN uint32_t swap16(uint32_t x) {
    uint32_t v = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    __asm__ volatile("" : "+v"(v));
    return v;
}
Q4R_FN float swap16(float x) { return as_f(swap16(as_u(x))); }
Q4R_FN float wave_max(float m) {
    m = fmaxf(m, swap_xor<1>(m)); m = fmaxf(m, swap_xor<2>(m)); m = fmaxf(m, swap_xor<4>(m)); m = fmaxf(m, swap_xor<8>(m));
    return fmaxf(m, swap16(m));
}
Q4R_FN float wave_sum(float m) {
    m += swap_xor<1>(m); m += swap_xor<2>(m); m += swap_xor<4>(m); m += swap_xor<8>(m);
    return m + swap16(m);
}
Q4R_FN int wave_sum(int v) {
    uint32_t m = (uint32_t)v;
    m += swap_xor<1>(m); m += swap_xor<2>(m); m += swap_xor<4>(m); m += swap_xor<8>(m);
    return (int)(m + swap16(m));
}
// What the lanes before this one have together
Q4R_FN uint32_t wave_before(uint32_t v, uint32_t lane, uint32_t& all) {
    uint32_t before = 0, sum = v;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        const uint32_t o = b == 0 ? swap_xor<1>(sum) : b == 1 ? swap_xor<2>(sum) : b == 2 ? swap_xor<4>(sum) : b == 3 ? swap_xor<8>(sum) : swap16(sum);
        before += (lane >> b) & 1u ? o : 0u;
        sum += o;
    }
    all = sum;
    return before;
}
// The same over a group of eight waves. `room` is free again after the next barrier of the caller.
Q4R_FN uint32_t group_before(uint32_t v, uint32_t lane, uint32_t wave, uint32_t (&room)[8]) {
    uint32_t all, before = wave_before(v, lane, all);
    if (lane == 0) room[wave] = all;
    meet();
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) before += i < wave ? room[i] : 0u;
    return before;
}

// ---- waiting ----
// How long a wave waits: until somebody raises `stop`, by itself after WAIT_MS. Then the whole step is lost, the host sees it and says so. `who`: stage << 16 | group.
// One trip to the memory and back takes 0.3 to 1 us, and a layer is a chain of thirteen stages: a stage asks for everything it waits for at once, in one asm (the compiler does not see that a
// load of one asm is still on its way in the next).
struct Wait {
    uint32_t* stop;
    uint32_t who, tries = 0;
    uint64_t t0 = 0;
#ifdef Q4R_STAMPS
    // For the probes only: the first wave of each group notes when it gets its place, when it asks for its weights, when it has them, when its last wait ends, and when it is done.
    // stop[2..3]: the address of the table {how many, room for how many, -, -, then records {who, number of the launch's first turn, -, -, five clocks, -, -}}
    uint64_t at[4];
    uint32_t first = 0;
    Q4R_FN Wait(uint32_t* s, uint32_t w) : stop(s), who(w) { if (threadIdx.x < 32) at[0] = at[1] = at[2] = at[3] = clock100(); }
    Q4R_FN void note(int i) { if (threadIdx.x < 32) at[i] = clock100(); }
    Q4R_FN ~Wait() {
        if (threadIdx.x != 0) return;
        const uint64_t end = clock100();
        uint32_t* table = reinterpret_cast<uint32_t*>(*reinterpret_cast<uint64_t*>(stop + 2));
        if (table == nullptr) return;
        const uint32_t n = atomicAdd(table, 1u);
        if (n >= table[1]) return;
        uint32_t* r = table + 4 + (size_t)n * 16;
        put<uint32_t>(r, who); put<uint32_t>(r + 1, first); put<uint64_t>(r + 12, end);
        #pragma unroll
        for (int i = 0; i < 4; ++i) put<uint64_t>(r + 4 + 2 * i, at[i]);
    }
#else
    Q4R_FN Wait(uint32_t* s, uint32_t w) : stop(s), who(w) {}
    Q4R_FN void note(int) {}
#endif
    Q4R_FN void seen() { note(3); }
    Q4R_FN bool lost() { return poll32(stop) != 0u; }  // somebody gave up: what has come since is worth nothing, and the host must not take it for a token
    Q4R_FN bool over() {
        __builtin_amdgcn_s_sleep(1);
        if ((++tries & 63u) != 0u) return false;  // the clock is a message to another block of the chip: rarely
        const uint64_t t = clock100();
        if (t0 == 0) t0 = t;
        if (poll32(stop) != 0u) return true;
        if (t - t0 <= (uint64_t)WAIT_MS * 100000u || tries < LOOKS) return false;
        if (poll32(stop) == 0u) { put<uint32_t>(stop, who); written(); }  // the first one to give up tells, before it hands over anything else
        return true;
    }
};
// The word at p, once it is no longer EMPTY. The address is the same in all the lanes.
Q4R_FN uint32_t wait32(Wait& w, const void* p) {
    for (;;) { const uint32_t v = poll32(p); if (v != EMPTY || w.over()) { w.seen(); return v; } }
}
Q4R_FN void wait_tag(Wait& w, const void* p, uint32_t tag) {
    while (poll32(p) != tag && !w.over()) {}
    w.seen();
}
// A kernel that runs alone finds its code in the memory, a line at a time, 2 us a KB. While it waits for its inputs it goes through its work once with made up values, for (real = 0; real < 2; ++real), and
// then the code is there. again(): the compiler must not write the two turns one behind the other.
Q4R_FN void again(uint32_t& real) { __asm__ volatile("" : "+s"(real)); }
Q4R_FN void fence() { __asm__ volatile("" ::: "memory"); }  // the compiler moves no load over it
// The waves of a group wait together: the first one watches a single word, one of the last to come, and the others sleep at the barrier. Then each one makes its own trip for all it needs, and mostly
// finds it. Three thousand waves that have their weights and look for their inputs by themselves, ten loads at a time, take more of the second level cache than the weights do.
Q4R_FN void watch(Wait& w, const void* p, uint32_t wave) {
    if (wave == 0) (void)wait32(w, p);
    meet();
}
Q4R_FN void count(uint32_t* p, uint32_t n) { (void)__hip_atomic_fetch_add(in_mem<uint32_t>(p), n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
// A wave that waits for its turn looks less often when many are before it
Q4R_FN void come_closer(int before) { if (before > 1024) __builtin_amdgcn_s_sleep(64); else if (before > 256) __builtin_amdgcn_s_sleep(16); }  // 1.7 us, 0.4 us: a hundred waves load in a microsecond
// Before and after the loads of the weights. The waves of a group load at the same time: 256 columns of a row are 272 bytes, so a third of the lines of the cache belong to two waves, and come from
// the memory twice when one of the two is late (550 GB/s in the big matrices instead of 920).
// For one wave of the group, before a barrier. before: the waves of the line between the start of the launch and this group.
Q4R_FN void turn_comes(Wait& w, const Turn& t, uint32_t before) {
    const uint32_t mine = (t.first - t.window) * 8 + before;
    for (;;) {
        const u32x4 n = poll128(t.done);
        const int before = (int)(mine + (n.y - n.z) - n.x);  // the waves that must have their weights first
        if (before <= 0 || w.over()) break;
        come_closer(before);
    }
}
Q4R_FN void my_turn(Wait& w, const Turn& t, uint32_t wave) {
    if (wave == 0) turn_comes(w, t, blockIdx.x * t.size * 8);
    meet();
    w.note(1);
    fence();
}
template <bool EXPERT = false> Q4R_FN void loaded(Wait& w, const Turn& t, uint32_t wave) {
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
#ifdef Q4R_STAMPS
    w.first = t.first;
#endif
    if ((threadIdx.x & 31) == 0) (void)__hip_atomic_fetch_add(in_mem<uint32_t>(t.done + (EXPERT ? 2 : 0)), t.size, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    w.note(2);
}
// N words per lane, none of them EMPTY. Any address.
template <int K>
Q4R_FN void wait_lanes(Wait& w, const void* const (&p)[K], uint32_t (&v)[K]) {
    for (;;) {
        uint32_t m = 0;
        #pragma unroll
        for (int i = 0; i < K; ++i) v[i] = fresh(p[i]);
        #pragma unroll
        for (int i = 0; i < K; ++i) m = m > v[i] ? m : v[i];
        if (!any_lane(m == EMPTY) || w.over()) { w.seen(); return; }
    }
}

// What waits moves forward by one place after each token: its instructions are then the same for all of them. Written out for each one the code of a layer is 145 KB for four tokens, and the 32 KB that
// two units share keep none of it from a layer to the next: under a full load a KB of code takes 2 us to come.
template <class V, int K> Q4R_FN void forward(V (&v)[K]) {
    #pragma unroll
    for (int i = 0; i + 1 < K; ++i) v[i] = v[i + 1];
}

// ---- 256 values of an 8-bit input, and the scale of each 32, in scalar registers ----
struct Slice { u32x16 a, b, c, d; u32x8 s; };
Q4R_FN uint32_t word(const Slice& o, int i) { return i < 16 ? o.a[i] : i < 32 ? o.b[i - 16] : i < 48 ? o.c[i - 32] : o.d[i - 48]; }
Q4R_FN void set_word(Slice& o, int i, uint32_t v) { if (i < 16) o.a[i] = v; else if (i < 32) o.b[i - 16] = v; else if (i < 48) o.c[i - 32] = v; else o.d[i - 48] = v; }
#define Q4R_LOAD_SLICE(x, s) "s_load_b512 %0, %" x ", 0x0 glc dlc\n s_load_b512 %1, %" x ", 0x40 glc dlc\n s_load_b512 %2, %" x ", 0x80 glc dlc\n s_load_b512 %3, %" x ", 0xc0 glc dlc\n s_load_b256 %4, %" s ", 0x0 glc dlc\n"
Q4R_FN uint32_t any_bit(const u32x8& v) { return v[0] | v[1] | v[2] | v[3] | v[4] | v[5] | v[6] | v[7]; }
Q4R_FN bool arrived(const Slice& o) {
    int m = 0x7fffffff;  // the highest byte of four values is -127 at least: EMPTY8 is the only word below
    #pragma unroll
    for (int i = 0; i < 64; ++i) { const int v = (int)word(o, i); m = v < m ? v : m; }
    return m != (int)EMPTY8 && (any_bit(o.s) >> 31) == 0u;  // the scales are positive
}
// The scalar registers hold one slice at a time. The next ones travel at the same time in vector registers, two words and a scale per lane: lane i has the words i and 32 + i, and the scale i & 7.
struct Spare { uint32_t a, b, s; };
Q4R_FN Spare spare(const uint8_t* x, const uint32_t* s, uint32_t lane) { return {fresh(x + lane * 4), fresh(x + 128 + lane * 4), fresh(s + (lane & 7))}; }
Q4R_FN bool missing(const Spare& v) { return v.a == EMPTY8 || v.b == EMPTY8 || (int)v.s < 0; }  // in this lane
Q4R_FN void move_in(Slice& o, const Spare& v) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) { set_word(o, i, from_lane(v.a, i)); set_word(o, 32 + i, from_lane(v.b, i)); }
    #pragma unroll
    for (int i = 0; i < 8; ++i) o.s[i] = from_lane(v.s, i);
}
Q4R_FN void wait_slice(Wait& w, const uint8_t* x, const uint32_t* s, Slice& o) {
    for (;;) {
        __asm__ volatile(Q4R_LOAD_SLICE("5", "6") "s_waitcnt lgkmcnt(0)" : "=&s"(o.a), "=&s"(o.b), "=&s"(o.c), "=&s"(o.d), "=&s"(o.s) : "s"(x), "s"(s) : "memory");
        if (arrived(o) || w.over()) { w.seen(); return; }
    }
}
// K slices at once, dx bytes and ds scales from one to the next: the first one to the scalar registers, the others wait for their turn
template <int K> Q4R_FN void wait_slices(Wait& w, const uint8_t* x, uint32_t dx, const uint32_t* s, uint32_t ds, uint32_t lane, Slice& o, Spare (&v)[K]) {
    for (;;) {
        bool late = false;
        #pragma unroll
        for (int i = 1; i < K; ++i) v[i] = spare(x + i * dx, s + i * ds, lane);
        __asm__ volatile(Q4R_LOAD_SLICE("5", "6") "s_waitcnt lgkmcnt(0)" : "=&s"(o.a), "=&s"(o.b), "=&s"(o.c), "=&s"(o.d), "=&s"(o.s) : "s"(x), "s"(s) : "memory");
        #pragma unroll
        for (int i = 1; i < K; ++i) late |= missing(v[i]);
        const bool rest = !any_lane(late);
        if ((arrived(o) && rest) || w.over()) { w.seen(); return; }
    }
}
// 64 floats in scalar registers
struct Floats { u32x16 a, b, c, d; };
#define Q4R_LOAD_FLOATS(x) "s_load_b512 %0, %" x ", 0x0 glc dlc\n s_load_b512 %1, %" x ", 0x40 glc dlc\n s_load_b512 %2, %" x ", 0x80 glc dlc\n s_load_b512 %3, %" x ", 0xc0 glc dlc\n"
Q4R_FN float value(const Floats& o, int i) { return as_f(i < 16 ? o.a[i] : i < 32 ? o.b[i - 16] : i < 48 ? o.c[i - 32] : o.d[i - 48]); }
Q4R_FN bool arrived(const Floats& o) {
    uint32_t m = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { m = m > o.a[i] ? m : o.a[i]; m = m > o.b[i] ? m : o.b[i]; m = m > o.c[i] ? m : o.c[i]; m = m > o.d[i] ? m : o.d[i]; }
    return m != EMPTY;
}
Q4R_FN void wait_floats(Wait& w, const void* x, Floats& o) {
    for (;;) {
        __asm__ volatile(Q4R_LOAD_FLOATS("4") "s_waitcnt lgkmcnt(0)" : "=&s"(o.a), "=&s"(o.b), "=&s"(o.c), "=&s"(o.d) : "s"(x) : "memory");
        if (arrived(o) || w.over()) { w.seen(); return; }
    }
}
Q4R_FN void move_in(Floats& o, uint32_t a, uint32_t b) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o.a[i] = from_lane(a, i); o.b[i] = from_lane(a, 16 + i); o.c[i] = from_lane(b, i); o.d[i] = from_lane(b, 16 + i); }
}
// 64 floats in scalar registers, and K words of each lane wherever they are
template <int K> Q4R_FN void wait_floats(Wait& w, const void* x, Floats& o, const void* const (&p)[K], uint32_t (&v)[K]) {
    for (;;) {
        uint32_t m = 0;
        #pragma unroll
        for (int i = 0; i < K; ++i) v[i] = fresh(p[i]);
        __asm__ volatile(Q4R_LOAD_FLOATS("4") "s_waitcnt lgkmcnt(0)" : "=&s"(o.a), "=&s"(o.b), "=&s"(o.c), "=&s"(o.d) : "s"(x) : "memory");
        #pragma unroll
        for (int i = 0; i < K; ++i) m = m > v[i] ? m : v[i];
        const bool rest = !any_lane(m == EMPTY);
        if ((arrived(o) && rest) || w.over()) { w.seen(); return; }
    }
}

// ---- The slab of a wave: 32 rows x 256 columns of a dense matrix, eight blocks of 32 weights a row. On 8 bits: as the file has it, Q8_0, {fp16 scale, int8[32]}. 256 columns are 272 bytes, 68 whole words.
// The 16 bytes of a load are in 32 different lines of the cache, and the next seven loads want the same lines. They must follow each other without a gap: as soon as the loads of other waves
// get in between, the lines are gone and come from the memory again (855 GB/s become 350, or 200). Hence nothing but loads between two fences, and one address for all. ----
template <int BITS> struct Slab;
template <> struct Slab<LEAN> {  // a tile of its own (lean.cuh), 13 rows of 512 bytes in which each lane has 16: the 48 words that are kept, then the eight scales. A load of a wave has whole lines to itself
    static constexpr int ROWS = 2 * LEAN + 1;
    static constexpr uint32_t BYTES = ROWS * 512, MID = ROWS / 2 * 512;  // an address reaches 4 KB to each side
    // 32 rows of a matrix start where they do on 8 bits, the tiles follow each other, and the room behind them stays free. Here: columns 256 c and following of the rows 32 rb and following, of 256 C columns
    static Q4R_FN uint32_t at(uint32_t rb, uint32_t c, uint32_t C, uint32_t lane) { return rb * (8704u * C) + c * BYTES + lane * 16u; }
    static Q4R_FN uint32_t at_half(uint32_t hb, uint32_t c, uint32_t C, uint32_t lane) { return hb * (4352u * C) + c * (BYTES / 2) + lane * 16u; }  // the same for 16 rows, half as wide
    static constexpr int kept(int i) { return i / 3 * 4 + i % 3; }  // where a word of the tile stands among the 64
    uint32_t w[64], s[4];
};
template <> struct Slab<8> {
    static constexpr int ROWS = 17;
    static Q4R_FN uint32_t at(uint32_t rb, uint32_t c, uint32_t C, uint32_t lane) { return (rb * 32 + lane) * (272u * C) + c * 272u; }
    static Q4R_FN uint32_t at_half(uint32_t hb, uint32_t c, uint32_t C, uint32_t lane) { return (hb * 16 + lane) * (272u * C) + c * 272u; }
    u32x4 w[17];
};
Q4R_FN int dot4(uint32_t a, uint32_t b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }

Q4R_FN uint32_t word(const Slab<8>& o, int i) { return o.w[i >> 2][i & 3]; }
Q4R_FN void anew(Slab<8>& o) {
    #pragma unroll
    for (int i = 0; i < 17; ++i) anew(o.w[i]);
}
template <int K> Q4R_FN void load_slabs(Slab<8> (&o)[K], const void* base, uint32_t off) {  // K slabs side by side: 256 K columns
    __asm__ volatile("" : "+v"(off) :: "memory");
    #pragma unroll
    for (int i = 0; i < 17 * K; ++i) o[i / 17].w[i % 17] = weight<u32x4>(base, off, i * 16);
    fence();
}
Q4R_FN void load_half(Slab<8>& o, const uint8_t* row) {  // a lane of 16 rows, of a matrix of its own: a whole address per lane
    __asm__ volatile("" : "+v"(row) :: "memory");
    #pragma unroll
    for (int i = 0; i < 17; ++i) o.w[i] = __builtin_nontemporal_load(in_mem<u32x4>(row) + i);
}
Q4R_FN void ready(Slab<8>&) {}
// The values of an even block start two bytes after a word: the input moves instead, in the scalar unit
Q4R_FN uint32_t late_word(const Slice& x, int b, int k) {
    return k == 0 ? word(x, b * 8) << 16 : k == 8 ? word(x, b * 8 + 7) >> 16 : word(x, b * 8 + k - 1) >> 16 | word(x, b * 8 + k) << 16;
}
Q4R_FN float slab_dot(const Slab<8>& w, const Slice& x) {
    float y = 0.f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int a = 0, b = 0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) a = dot4(word(w, 17 * p + k), late_word(x, 2 * p, k), a);
        #pragma unroll
        for (int k = 0; k < 8; ++k) b = dot4(word(w, 17 * p + 9 + k), word(x, 16 * p + 8 + k), b);
        y = fmaf((float)a, half_lo(word(w, 17 * p)) * as_f(x.s[2 * p]), y);
        y = fmaf((float)b, half_hi(word(w, 17 * p + 8)) * as_f(x.s[2 * p + 1]), y);
    }
    return y;
}

Q4R_FN void anew(Slab<LEAN>& o) {
    #pragma unroll
    for (int i = 0; i < 64; ++i) anew(o.w[i]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) anew(o.s[i]);
}
Q4R_FN void set_row(Slab<LEAN>& o, int i, u32x4 v) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) if (i == 2 * LEAN) o.s[k] = v[k]; else o.w[Slab<LEAN>::kept(i * 4 + k)] = v[k];
}
template <int K> Q4R_FN void load_slabs(Slab<LEAN> (&o)[K], const void* base, uint32_t off) {
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        uint32_t at = off + Slab<LEAN>::MID + k * Slab<LEAN>::BYTES;
        __asm__ volatile("" : "+v"(at) :: "memory");
        #pragma unroll
        for (int i = 0; i < Slab<LEAN>::ROWS; ++i) set_row(o[k], i, weight<u32x4>(base, at, i * 512 - (int)Slab<LEAN>::MID));
    }
    fence();
}
Q4R_FN void load_half(Slab<LEAN>& o, const uint8_t* row) {
    __asm__ volatile("" : "+v"(row) :: "memory");
    #pragma unroll
    for (int i = 0; i < Slab<LEAN>::ROWS; ++i) set_row(o, i, __builtin_nontemporal_load(in_mem<u32x4>(row) + i * 16));
}
template <int BITS> Q4R_FN void load_slab(Slab<BITS>& o, const void* base, uint32_t off) { load_slabs(reinterpret_cast<Slab<BITS>(&)[1]>(o), base, off); }
// Eight blocks as the file has them, as words and scales
Q4R_FN void from_file(const u32x4 (&v)[17], uint32_t (&w)[64], uint32_t (&s)[4]) {
    const auto at = [&](int i) { return (uint32_t)v[i >> 2][i & 3]; };
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        s[p] = (at(17 * p) & 0xFFFFu) | (at(17 * p + 8) & 0xFFFF0000u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { w[16 * p + k] = at(17 * p + k) >> 16 | at(17 * p + k + 1) << 16; w[16 * p + 8 + k] = at(17 * p + 9 + k); }
    }
}
// A slab of one matrix, or of another one that is on 8 bits in any case: the words of that one are all there, it must not go through ready()
Q4R_FN void load_slab(Slab<8>& o, const void* base, bool other, uint32_t off, const void* base2, uint32_t off2) { load_slab(o, other ? base2 : base, other ? off2 : off); }
Q4R_FN void load_slab(Slab<LEAN>& o, const void* base, bool other, uint32_t off, const void* base2, uint32_t off2) {
    if (!other) { load_slab(o, base, off); return; }
    Slab<8> f;
    load_slab(f, base2, off2);
    from_file(f.w, o.w, o.s);
}
// The words that are not there, out of the low bits of the others (lean.cuh)
Q4R_FN void find_others(uint32_t (&w)[64]) {
    #pragma unroll
    for (int j = 0; j < 64; j += 4) w[j + 3] = (w[j] << 6 & 0xC0C0C0C0u) | (w[j + 1] << 4 & 0x30303030u) | (w[j + 2] << 2 & 0x0C0C0C0Cu);
}
Q4R_FN void ready(Slab<LEAN>& o) { find_others(o.w); }  // once the loads are there
Q4R_FN float slab_scale(const Slab<LEAN>& o, int b) { return b & 1 ? half_hi(o.s[b >> 1]) : half_lo(o.s[b >> 1]); }
Q4R_FN float slab_dot(const Slab<LEAN>& w, const Slice& x) {
    float y = 0.f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        int a = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) a = dot4(w.w[b * 8 + k], word(x, b * 8 + k), a);
        y = fmaf((float)a, slab_scale(w, b) * as_f(x.s[b]), y);
    }
    return y;
}

// ---- gates and scales: one instruction each, right to a few units of the last place. The exact functions take a dozen, each one behind the other. ----
Q4R_FN float fast_rsqrt(float x) { return __builtin_amdgcn_rsqf(x); }
Q4R_FN float fast_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.44269504f); }
Q4R_FN float sigmoid(float x) { return __builtin_amdgcn_rcpf(1.f + fast_exp(-x)); }
Q4R_FN float code_scale_of(float top) { return top > 1e-30f ? 127.f * __builtin_amdgcn_rcpf(top) : 0.f; }  // what brings the largest of some values to 127

// ---- 32 values, one per lane, handed over as int8 with one scale ----
Q4R_FN uint32_t pack_bytes(float v, float inv, uint32_t lane) {  // four values in each lane, in the order of the lanes
    uint32_t q = ((uint32_t)(int)__builtin_rintf(v * inv) & 0xffu) << (8 * (lane & 3));
    q |= swap_xor<1>(q);
    return q | swap_xor<2>(q);
}
Q4R_FN void put_block(float v, uint32_t lane, uint8_t* x, uint32_t* s) {
    const float top = wave_max(fabsf(v));
    const uint32_t q = pack_bytes(v, code_scale_of(top), lane);
    if ((lane & 3) == 0) put<uint32_t>(x + lane, q);
    if (lane == 0) putf(s, top * (1.f / 127.f));
}
#else
#define Q4R_CARD 0
#endif

struct Ctx {  // what the launches of a step have in common
    hipStream_t st;
    bool beside;
    const Step* step; uint32_t tag;
    const uint32_t* codewords;
    uint32_t* stop;
    uint32_t *loads, number, experts;  // Turn: the counts, the next place in the line and in that of the experts (the owner keeps them from a step to the next)
    uint32_t window = WINDOW, expert_window = EXPERT_WINDOW; int early = EARLY;
    bool ahead = may_run_ahead();
    hipError_t err = hipSuccess;
    int layer = 0;                     // of the launches, for the clock
    void (*mark)(void*, const char*, int groups) = nullptr; void* mark_arg = nullptr;  // called after every launch, for the clock

    Turn turn(int groups, int size = 1) { const Turn t{loads, number, (uint32_t)size, window}; number += groups * size; return t; }
    Turn expert_turn(int groups) { const Turn t{loads, experts, 1, expert_window}; experts += groups; return t; }
    template <class... A> void go(const char* name, void (*k)(A...), int groups, int threads, std::type_identity_t<A>... a) {
        const hipError_t e = launch(beside, st, k, groups, threads, a...);
        if (e != hipSuccess && err == hipSuccess) err = e;
        if (mark) mark(mark_arg, name, groups);
    }
};

}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
