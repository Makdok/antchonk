// full.hip - does the memory of the card stay as fast when it is nearly full? Takes lots of 255 MiB, up to <GiB>, then lots of 25.5 MiB, up to <GiB behind>, and reads each of them as the stages
// read their weights. Windows: also what it grants to this program. full <GiB> [GiB behind] [lots a allocation]
#define STRATA_USE_HIP 1
#include "../kit.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi")
static void granted() {
    static IDXGIAdapter3* a = [] {
        IDXGIFactory4* f = nullptr; IDXGIAdapter1* one = nullptr; IDXGIAdapter3* three = nullptr;
        if (CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f) == S_OK && f->EnumAdapters1(0, &one) == S_OK) (void)one->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&three);
        return three;
    }();
    DXGI_QUERY_VIDEO_MEMORY_INFO on{}, off{};
    if (a) { (void)a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &on); (void)a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &off); }
    printf("   granted %llu MiB, used %llu, beside the card %llu\n", on.Budget >> 20, on.CurrentUsage >> 20, off.CurrentUsage >> 20);
}
#else
static void granted() {}
#endif
using namespace strata::q4r;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%d %s: %s\n", __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)
__global__ void k_stamp(uint64_t* out) {
#if Q4R_CARD
    if (threadIdx.x == 0) put<uint64_t>(out, clock100());
#endif
}
__global__ void __launch_bounds__(256) Q4R_SMALL k_weights(const uint8_t* w, uint32_t* out) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5);
    Slab m; load_slab(m, w, slab_at(blockIdx.x, wave, 8, lane));
    uint32_t x = 0;
    #pragma unroll
    for (int i = 0; i < 68; ++i) x ^= word(m, i);
    if (x == 0x12345678u) put<uint32_t>(out, x);
#endif
}
int main(int argc, char** argv) {
    constexpr size_t PART = 384ull * 32 * 2176;  // 25.5 MiB
    const double most = argc > 1 ? atof(argv[1]) : 20, behind = argc > 2 ? atof(argv[2]) : 0; const size_t per = argc > 3 ? (size_t)atoi(argv[3]) : 1;
    hipStream_t st; CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    uint64_t* clk; CK(hipHostMalloc(&clk, 4096)); uint32_t* out; CK(hipMalloc(&out, 4096));
    struct Lot { uint8_t* p; int parts; double best; };
    std::vector<Lot> lots; double taken = 0;
    auto fill = [&](double to, int parts, size_t n) {
        while (taken + (double)(n * parts * PART) / (1u << 30) <= to) {
            uint8_t* p; if (hipMalloc(&p, PART * parts * n) != hipSuccess) { printf("refused behind %.2f GiB\n", taken); break; }
            CK(hipMemsetAsync(p, 1, PART * parts * n, st));
            for (size_t i = 0; i < n; ++i) lots.push_back({p + i * parts * PART, parts, 0});
            taken += (double)(n * parts * PART) / (1u << 30);
        }
        CK(hipStreamSynchronize(st));
        printf("%zu blocks, %.2f GiB\n", lots.size(), taken); granted();
    };
    granted();
    fill(most, 10, per); if (behind > most) fill(behind, 1, 1);
    for (int r = 0; r < 4; ++r)
        for (Lot& l : lots) {
            const int n = 40 / l.parts;
            for (int k = 0; k < 20; ++k) CK(launch(k > 0, st, k_weights, 384, 256, l.p + k % l.parts * PART, out));
            CK(launch(false, st, k_stamp, 1, 32, clk));
            for (int i = 0; i < n; ++i) for (int k = 0; k < l.parts; ++k) CK(launch(i + k > 0, st, k_weights, 384, 256, l.p + k * PART, out));
            CK(launch(false, st, k_stamp, 1, 32, clk + 1));
            CK(hipStreamSynchronize(st));
            l.best = std::max(l.best, (double)n * l.parts * PART / ((double)(clk[1] - clk[0]) * 10));
        }
    double at = 0; int c = 0;
    for (const Lot& l : lots) { if (c == 0) printf("%6.2f GiB:", at); at += (double)(l.parts * PART) / (1u << 30); printf(" %4.0f", l.best); if (++c == 16 || &l == &lots.back()) { printf("\n"); c = 0; } }
    granted();
    return 0;
}
