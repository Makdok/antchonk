// load.hip - how fast the card reads Q8_0 rows (2048 columns, 2176 bytes) by slabs of 32 rows x 256 columns, for several orders of the loads and several layouts of the same bytes.
// Nothing but loads: no input, no wait.
#define STRATA_USE_HIP 1
#include "../kit.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace strata::q4r;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%d %s: %s\n", __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)
__global__ void k_stamp(uint64_t* out) {
#if Q4R_CARD
    if (threadIdx.x == 0) put<uint64_t>(out, clock100());
#endif
}
#if Q4R_CARD
Q4R_FN void fence() { __asm__ volatile("" ::: "memory"); }
#endif
// Found on a first run (GB/s beside, 384 groups): PLAIN 855, odd waves backwards 851, 8-byte words 700, slabs of 512 columns 353, 32 bytes per row and instruction 850, ROWS 945
enum { PLAIN, ROWS, PLANES, CONTIGUOUS, LINEWISE, PLANES_LINE, KINDS };
static const char* const names[KINDS] = {"slabs of the file", "whole rows (reference)", "planes: codes then scales", "slabs in one piece", "slabs of the file, row by row", "planes, row by row"};
// One group = 32 rows, a wave = 256 columns (ROWS: 4 whole rows, 17 x 4 words per lane)
template <int KIND>
__global__ void __launch_bounds__(256) k_load(const uint8_t* w, uint32_t rows, uint32_t* out) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), rb = blockIdx.x;
    uint32_t x = 0;
    u32x4 m[17];
    if constexpr (KIND == PLAIN) {
        const uint32_t off = (rb * 32 + lane) * 2176u + wave * 272u;
        #pragma unroll
        for (int i = 0; i < 17; ++i) { m[i] = weight<u32x4>(w, off, i * 16); fence(); }
    } else if constexpr (KIND == ROWS) {
        const uint32_t off = (rb * 32 + wave * 4) * 2176u + lane * 16;
        #pragma unroll
        for (int i = 0; i < 17; ++i) { m[i] = weight<u32x4>(w, off, i * 512); fence(); }
    } else if constexpr (KIND == PLANES) {  // int8 [rows][2048], then fp16 [rows][64]
        const uint32_t off = (rb * 32 + lane) * 2048u + wave * 256u, so = rows * 2048u + (rb * 32 + lane) * 128u + wave * 16u;
        m[16] = weight<u32x4>(w, so); fence();
        #pragma unroll
        for (int i = 0; i < 16; ++i) { m[i] = weight<u32x4>(w, off, i * 16); fence(); }
    } else if constexpr (KIND == CONTIGUOUS) {  // a slab is 8704 bytes in one piece, 16 bytes per lane and instruction
        const uint32_t off = (rb * 8 + wave) * 8704u + lane * 16;
        #pragma unroll
        for (int i = 0; i < 17; ++i) { m[i] = weight<u32x4>(w, off, i * 512); fence(); }
    } else if constexpr (KIND == LINEWISE) {  // the lines of 128 bytes one after the other: each is complete before the next one is asked for
        const uint32_t off = (rb * 32 + lane) * 2176u + wave * 272u, first = (128u - (off & 127u)) >> 4;
        #pragma unroll
        for (int i = 0; i < 17; ++i) { const uint32_t j = (i + first) % 17u; m[i] = weight<u32x4>(w, off + j * 16); fence(); }
    } else {
        const uint32_t off = (rb * 32 + lane) * 2048u + wave * 256u, so = rows * 2048u + (rb * 32 + lane) * 128u + wave * 16u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { m[i] = weight<u32x4>(w, off, ((i & 8) | ((i & 1) << 2) | ((i & 6) >> 1)) * 16); fence(); }  // both halves of a line first
        m[16] = weight<u32x4>(w, so); fence();
    }
    #pragma unroll
    for (int i = 0; i < 17; ++i) x ^= m[i].x ^ m[i].y ^ m[i].z ^ m[i].w;
    if (x == 0x12345678u) put<uint32_t>(out, x);
#endif
}
__global__ void k_fill(uint32_t* p, size_t n) {
#if Q4R_CARD
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) p[i] = (uint32_t)i * 2654435761u;
#endif
}
static hipStream_t st;
template <int K> void run(const std::vector<uint8_t*>& w, int groups, uint32_t* out, uint64_t* clk) {
    for (bool beside : {false, true}) {
        std::vector<double> v; const int n = (int)w.size();
        for (int s = 0; s < 14; ++s) {
            launch(false, st, k_stamp, 1, 32, clk);
            for (int l = 0; l < n; ++l) CK(launch(beside && l > 0, st, k_load<K>, groups, 256, w[l], (uint32_t)groups * 32, out));
            launch(false, st, k_stamp, 1, 32, clk + 1); CK(hipStreamSynchronize(st));
            if (s > 1) v.push_back((clk[1] - clk[0]) / 100.0);
        }
        std::sort(v.begin(), v.end());
        printf("%-36s %4d groups x %2d %-9s: %6.1f us a kernel, %4.0f GB/s (best %4.0f)\n", names[K], groups, n, beside ? "beside" : "ordinary", v[v.size() / 2] / n, groups * 32 * 2176.0 * n / v[v.size() / 2] / 1e3, groups * 32 * 2176.0 * n / v[0] / 1e3);
    }
}
int main() {
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    uint64_t* clk; CK(hipHostMalloc(&clk, 4096)); uint32_t* out; CK(hipMalloc(&out, 4096));
    for (int groups : {384, 64}) {
        std::vector<uint8_t*> w(groups == 384 ? 20 : 120);
        for (auto& p : w) { CK(hipMalloc(&p, (size_t)groups * 32 * 2176)); launch(false, st, k_fill, 4096, 256, (uint32_t*)p, (size_t)groups * 32 * 544); }
        CK(hipStreamSynchronize(st));
        for (int i = 0; i < 60; ++i) for (auto p : w) launch(false, st, k_load<PLAIN>, groups, 256, p, (uint32_t)groups * 32, out);  // warm
        CK(hipStreamSynchronize(st));
        run<PLAIN>(w, groups, out, clk); run<ROWS>(w, groups, out, clk); run<PLANES>(w, groups, out, clk); run<CONTIGUOUS>(w, groups, out, clk); run<LINEWISE>(w, groups, out, clk); run<PLANES_LINE>(w, groups, out, clk); run<PLAIN>(w, groups, out, clk);
        for (auto p : w) CK(hipFree(p));
    }
    return 0;
}
