// code.hip - what instructions cost when they are not in the cache of the unit yet. A stage waits for its inputs while the other kernels of the layer go through the same 32 KB, and through the L2 with
// 70 MB of weights: what it does next may have to come from the memory. Straight code of 1 to 8 KB, its first pass and its second one, with the memory idle or busy, and with a wave that reads the
// code again and again so that the L2 keeps it.
#include "host.hpp"

#if Q4R_CARD
Q4R_FN uint64_t now() { uint64_t t = clock100(); __asm__ volatile("" : "+s"(t) :: "memory"); return t; }
#endif
// 48 groups of `waves` waves. The code under test starts 12 KB after the entry: what is fetched ahead when a wave starts does not reach it. 4 bytes per instruction, eight independent chains.
template <int ID, int KB>
__global__ void __launch_bounds__(256) k_line(uint32_t* out, int waves, int skip, int ahead) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5);
    uint32_t a = lane, b = lane + ID, c = lane * 3, d = lane * 5, e = lane * 7, f = lane * 9, g = lane * 11, h = lane * 13;
#define TURN "v_add_nc_u32_e32 %0, %0, %0\n v_add_nc_u32_e32 %1, %1, %1\n v_add_nc_u32_e32 %2, %2, %2\n v_add_nc_u32_e32 %3, %3, %3\n v_add_nc_u32_e32 %4, %4, %4\n v_add_nc_u32_e32 %5, %5, %5\n v_add_nc_u32_e32 %6, %6, %6\n v_add_nc_u32_e32 %7, %7, %7\n"
#define LINE(n) __asm__ volatile(".rept %c8\n" TURN ".endr" : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+v"(e), "+v"(f), "+v"(g), "+v"(h) : "i"((n) * 32))
    if (skip == 0) LINE(12);
    if (wave >= (uint32_t)waves) return;
    if (ahead == 1) __asm__ volatile("s_set_inst_prefetch_distance 0x1");
    if (ahead == 3) __asm__ volatile("s_set_inst_prefetch_distance 0x3");
    uint64_t cold = 0, hot = 0, pc;
    __asm__ volatile("s_getpc_b64 %0" : "=s"(pc));
    #pragma unroll 1
    for (int i = 0; i < 3; ++i) {
        const uint64_t t = now();
        LINE(KB);
        const uint64_t took = now() - t;
        if (i == 0) cold = took; else hot = took;
    }
    if (threadIdx.x == 0) put<u32x2>(out + blockIdx.x * 2, u32x2{(uint32_t)cold, (uint32_t)hot});
    if (threadIdx.x == 0 && blockIdx.x == 0) put<uint64_t>(out + 512, pc);
    if ((a ^ b ^ c ^ d ^ e ^ f ^ g ^ h) == 0x12345u) put<uint32_t>(out + 1000, a);
#endif
}
__global__ void __launch_bounds__(256) k_stream(const uint8_t* w, int rounds, uint32_t* sink) {  // 850 GB/s for a while
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5);
    uint32_t x = 0;
    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        u32x4 m[16];
        uint32_t off = ((r * gridDim.x + blockIdx.x) * 32 + lane) * 2048u + wave * 256u;
        __asm__ volatile("" : "+v"(off) :: "memory");
        #pragma unroll
        for (int k = 0; k < 16; ++k) m[k] = weight<u32x4>(w, off, k * 16);
        fence();
        #pragma unroll
        for (int i = 0; i < 16; ++i) x ^= m[i].x ^ m[i].w;
        __asm__ volatile("" : "+v"(x) :: "memory");
    }
    if (x == 12345u) put<uint32_t>(sink, x);
#endif
}
// Reads `lines` lines of 128 bytes of the code from `at` on, over and over for `us` microseconds. One wave per group.
__global__ void __launch_bounds__(32) k_keep(uint64_t at, int lines, int us, int pause, uint32_t* sink) {
#if Q4R_CARD
    const uint64_t t = now();
    uint32_t x = 0;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(at & ~(uint64_t)127);
    while (now() - t < (uint64_t)us * 100) {
        for (int i = threadIdx.x; any_lane(i < lines); i += 32) x ^= fresh(p + (size_t)min(i, lines - 1) * 128);
        for (int i = 0; i < pause; ++i) __builtin_amdgcn_s_sleep(10);
    }
    if (x == 12345u) put<uint32_t>(sink, x);
#endif
}
int main() {
    open_card();
    uint8_t* w; CK(hipMalloc(&w, (size_t)3 << 30)); CK(hipMemsetAsync(w, 1, (size_t)3 << 30, st));
    uint32_t* out; CK(hipMalloc(&out, 8192));
    struct Row { int kb; void (*k[4])(uint32_t*, int, int, int); uint64_t pc[4]; };
#define ROW(KB) Row{KB, {k_line<1, KB>, k_line<2, KB>, k_line<3, KB>, k_line<4, KB>}, {}}
    Row rows[] = {ROW(1), ROW(2), ROW(4), ROW(8)};
    for (Row& r : rows) for (int i = 0; i < 4; ++i) { launch(false, st, r.k[i], 48, 256, out, 1, 1, 0); r.pc[i] = down<uint64_t>(out + 512, 1)[0]; }
    for (int i = 0; i < 60; ++i) launch(false, st, k_stream, 96, 256, w, 20, out);
    CK(hipStreamSynchronize(st));
    struct Mode { const char* name; bool busy; int keepers, pause, ahead; };
    for (const Mode& m : {Mode{"idle memory", false, 0, 0, 0}, Mode{"idle memory, code kept in the L2", false, 1, 0, 0}, Mode{"busy memory", true, 0, 0, 0}, Mode{"busy, one line ahead", true, 0, 0, 1}, Mode{"busy, three lines ahead", true, 0, 0, 3},
                          Mode{"busy, code kept in the L2", true, 1, 0, 0}, Mode{"busy, code kept, no hurry", true, 1, 4, 0}, Mode{"busy, code kept by 4 waves", true, 4, 0, 0}}) for (Row& r : rows) {
        std::vector<double> cold, hot;
        for (int s = 0; s < 24; ++s) {
            launch(false, st, k_stream, 96, 256, w, 20, out);  // 130 MB through the L2: the code is no longer there
            launch(false, st, k_stamp, 1, 32, (uint64_t*)(out + 600));
            if (m.busy) launch(true, st, k_stream, 24, 256, w, 200, out);
            if (m.keepers) { launch(true, st, k_keep, m.keepers, 32, r.pc[s & 3], r.kb * 8 + 2, 300, m.pause, out); launch(true, st, k_keep, 1, 32, (uint64_t)w, 1, 20, 0, out); launch(false, st, k_stamp, 1, 32, (uint64_t*)(out + 600)); }
            launch(m.keepers == 0, st, r.k[s & 3], 48, 256, out, 8, 1, m.ahead);  // four copies in turn: 32 KB at least
            const std::vector<uint32_t> v = down<uint32_t>(out, 96);
            if (s < 8) continue;
            for (int g = 0; g < 48; ++g) { cold.push_back(v[2 * g] / 100.0); hot.push_back(v[2 * g + 1] / 100.0); }
        }
        std::sort(cold.begin(), cold.end()); std::sort(hot.begin(), hot.end());
        const size_t n = cold.size();
        printf("%-36s, %d KB: first time %6.2f us (%.2f to %.2f), then %.2f us\n", m.name, r.kb, cold[n / 2], cold[n / 20], cold[n - 1 - n / 20], hot[n / 2]);
    }
    return 0;
}
