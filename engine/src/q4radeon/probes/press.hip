// press.hip - how the waves of a group should read the rows of a matrix: N groups of 8 waves read slabs one after the other, each wave has one on its way. A row of the file is 2176 bytes, 17 lines of
// the cache, for 8 waves: seven lines belong to two waves. Gives the rate and how long one slab takes, for several ways to issue the loads, free or all the waves of a group at the same time.
#include "host.hpp"

enum { FILE_ROWS, OUTSIDE_IN, THROUGH_CACHE, EDGES_CACHED, PLANES, PLANES_CACHED, PLANES_NEAR };
#if Q4R_CARD
template <class V> Q4R_FN V cached(const void* base, uint32_t off, int imm = 0) { return *(const Q4R_MEM V*)(in_mem<uint8_t>(base) + off + imm); }
#endif
template <int KIND, int TOGETHER>
__global__ void __launch_bounds__(256) k_pull(const uint8_t* w, int rounds, int waves, uint32_t* sink) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5);
    if (!TOGETHER && wave >= (uint32_t)waves) return;
    uint32_t x = 0;
    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        if (TOGETHER) meet();
        u32x4 m[17];
        const uint32_t row = (r * gridDim.x + blockIdx.x) * 32 + lane;
        uint32_t off = KIND >= PLANES ? row * 2048u + wave * 256u : row * 2176u + wave * 272u;
        __asm__ volatile("" : "+v"(off) :: "memory");
        #pragma unroll
        for (int k = 0; k < 17; ++k) {
            const int i = KIND == OUTSIDE_IN ? (k & 1 ? k >> 1 : 16 - (k >> 1)) : k;
            if (KIND >= PLANES && i == 16) {  // the scales: 128 bytes per row, 16 per wave, behind the values
                const uint32_t at = (KIND == PLANES_NEAR ? (row & ~31u) * 128u + (row & 31) * 16u + wave * 512u : row * 128u + wave * 16u);
                m[i] = KIND == PLANES_CACHED ? cached<u32x4>(w + ((size_t)3 << 30), at) : weight<u32x4>(w + ((size_t)3 << 30), at);
            } else if (KIND == THROUGH_CACHE || (KIND == EDGES_CACHED && (i < 7 || i > 9))) m[i] = cached<u32x4>(w, off, i * 16);
            else m[i] = weight<u32x4>(w, off, i * 16);
        }
        fence();
        #pragma unroll
        for (int i = 0; i < 17; ++i) x ^= m[i].x ^ m[i].y ^ m[i].z ^ m[i].w;
        __asm__ volatile("" : "+v"(x) :: "memory");
    }
    if (x == 12345u) put<uint32_t>(sink, x);
#endif
}
int main() {
    open_card();
    const size_t bytes = ((size_t)3 << 30) + (256 << 20); uint8_t* w; CK(hipMalloc(&w, bytes)); CK(hipMemsetAsync(w, 1, bytes, st));
    uint32_t* sink; CK(hipMalloc(&sink, 64));
    uint64_t* clk; CK(hipHostMalloc(&clk, 4096));
    auto run = [&](void (*k)(const uint8_t*, int, int, uint32_t*), int groups, int waves) {
        const int rounds = std::max(4, (int)(240e6 / (groups * waves * 8704.)));
        std::vector<double> v;
        for (int s = 0; s < 7; ++s) {
            launch(false, st, k_stamp, 1, 32, clk); launch(false, st, k, groups, 256, w, rounds, waves, sink); launch(false, st, k_stamp, 1, 32, clk + 1);
            CK(hipStreamSynchronize(st)); v.push_back((clk[1] - clk[0]) / 100.0);
        }
        std::sort(v.begin(), v.end());
        const double us = v[3] - 6, total = (double)rounds * groups * waves * 8704; return std::pair<double, double>{total / us * 1e-3, us / rounds};
    };
    for (int i = 0; i < 200; ++i) run(k_pull<0, 0>, 96, 8);
    struct Way { const char* name; void (*alone)(const uint8_t*, int, int, uint32_t*); void (*together)(const uint8_t*, int, int, uint32_t*); };
#define WAY(name, k) Way{name, k_pull<k, 0>, k_pull<k, 1>}
    const Way ways[] = {WAY("rows of the file", FILE_ROWS), WAY("edges first", OUTSIDE_IN), WAY("through the L2 cache", THROUGH_CACHE), WAY("edges through the cache", EDGES_CACHED), WAY("planes", PLANES), WAY("planes, scales in the cache", PLANES_CACHED), WAY("planes, scales by slab", PLANES_NEAR)};
    for (const Way& y : ways) {
        printf("%-26s alone:", y.name); for (int groups : {8, 12, 16, 24, 48, 96}) { auto [g, u] = run(y.alone, groups, 8); printf("  %2dx8 %4.0f (%4.2f)", groups, g, u); }
        printf("\n%-26s together:", ""); for (int groups : {8, 12, 16, 24, 48, 96}) { auto [g, u] = run(y.together, groups, 8); printf("  %2dx8 %4.0f (%4.2f)", groups, g, u); } printf("\n");
    }
    return 0;
}
