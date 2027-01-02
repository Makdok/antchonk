// keep.hip - do the recurrent states stay in the 96 MB cache of the card from a step to the next, when 2.4 GB of weights go by? Thirty layers a step: weights past the caches, and a state of 2 MB read
// and written back, in place or to the other of two copies, past the caches or through them. The places the stages hand over to each other are there too: so many MB a step, in two arenas.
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
// A float through the 96 MB cache that leaves the 6 MB one in front of it to the others (slc without dlc): the compiler has no name for it
#if Q4R_CARD
Q4R_FN float load_stream(const void* base, uint32_t off) { float v; __asm__ volatile("global_load_b32 %0, %1, %2 glc slc" : "=&v"(v) : "v"(off), "s"(base) : "memory"); return v; }
Q4R_FN void store_stream(void* base, uint32_t off, float v) { __asm__ volatile("global_store_b32 %0, %1, %2 slc" :: "v"(off), "v"(v), "s"(base) : "memory"); }
#endif
// The loads and stores of k_gdn_step. READ, WRITE: 0 past the caches, 1 through them, 2 through the large one
template <int READ, int WRITE>
__global__ void __launch_bounds__(256) Q4R_SMALL k_state(const float* from, float* to) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), head = blockIdx.x, jb = wave >> 1, half = wave & 1;
    const uint32_t at = ((half * 64 * 32 + head) * 128 + jb * 32 + lane) * 4;
    float st[64];
    #pragma unroll
    for (int n = 0; n < 64; ++n) st[n] = READ == 2 ? load_stream(from + n * 4096, at) : READ ? as_f(fresh((const void*)(in_mem<uint8_t>((const void*)(from + n * 4096)) + at))) : weight_far<float>(from + n * 4096, at);
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    #pragma unroll
    for (int n = 0; n < 64; ++n) { const float v = st[n] * 0.999f + 1e-3f; if (WRITE == 2) store_stream(to + n * 4096, at, v); else if (WRITE) putf((void*)(in_mem<uint8_t>((void*)(to + n * 4096)) + at), v); else keep_far(to + n * 4096, at, v); }
#endif
}
__global__ void __launch_bounds__(256) k_put(uint32_t* p, uint32_t words) {
#if Q4R_CARD
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < words; i += gridDim.x * 256) put<uint32_t>(p + i, i);
#endif
}
__global__ void __launch_bounds__(256) k_get(const uint32_t* p, uint32_t words, uint32_t* out) {
#if Q4R_CARD
    uint32_t x = 0;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < words; i += gridDim.x * 256) x ^= fresh(p + i);
    if (x == 0x12345678u) put<uint32_t>(out, x);
#endif
}
int main() {
    constexpr int L = 30, PER = 3, STEPS = 12; constexpr size_t LOAD = 384ull * 32 * 2176, STATE = 2u << 20;
    hipStream_t st; CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    uint64_t* clk; CK(hipHostMalloc(&clk, 4096)); uint32_t* out; CK(hipMalloc(&out, 4096));
    uint8_t* w; CK(hipMalloc(&w, LOAD * L * PER)); CK(hipMemsetAsync(w, 1, LOAD * L * PER, st));
    float* s[2]; for (float*& p : s) { CK(hipMalloc(&p, STATE * L)); CK(hipMemsetAsync(p, 0, STATE * L, st)); }
    constexpr size_t MOST = 64ull << 20; uint32_t* arena[2]; for (uint32_t*& p : arena) { CK(hipMalloc(&p, MOST)); CK(hipMemsetAsync(p, 0, MOST, st)); }
    CK(hipStreamSynchronize(st));
    struct Way { const char* name; void (*k)(const float*, float*); bool in_place; };
    const Way ways[] = {{"no state", nullptr, false}, {"two copies, past the caches (today)", k_state<0, 0>, false}, {"in place, past the caches", k_state<0, 0>, true}, {"in place, through the caches", k_state<1, 1>, true},
                        {"in place, through the large one", k_state<2, 2>, true}, {"in place, writes through the large one", k_state<0, 2>, true}};
    for (int mb : {13, 20, 30, 44, 59}) {
        double none = 0;
        for (const Way& y : ways) {
            std::vector<double> v; const uint32_t words = (uint32_t)((size_t)mb * 1000000 / L / 4);
            for (int r = 0; r < 4; ++r) {
                for (int i = 0; i < STEPS + 3; ++i) {
                    if (i == 3) launch(false, st, k_stamp, 1, 32, clk);
                    if (mb) launch(i != 3, st, k_put, 256, 256, arena[i & 1], words * L);          // the places of the step before the last one are emptied
                    for (int l = 0; l < L; ++l) {
                        if (y.k) CK(launch(true, st, y.k, 32, 256, s[y.in_place ? 0 : i & 1] + l * (STATE / 4), s[y.in_place ? 0 : 1 - (i & 1)] + l * (STATE / 4)));
                        for (int k = 0; k < PER; ++k) CK(launch(true, st, k_weights, 384, 256, w + (l * PER + k) * LOAD, out));
                        if (mb) { launch(true, st, k_put, 16, 256, arena[i & 1] + l * words, words); launch(true, st, k_get, 16, 256, arena[i & 1] + l * words, words, out); }
                    }
                    launch(false, st, k_stamp, 1, 32, clk + 2);          // a step starts behind the one before it
                }
                launch(false, st, k_stamp, 1, 32, clk + 1); CK(hipStreamSynchronize(st));
                if (r) v.push_back((clk[1] - clk[0]) / 100.0 / STEPS);
            }
            std::sort(v.begin(), v.end());
            if (!y.k) none = v[1];
            printf("%2d MB of places | %-36s %7.1f us a step (%.1f .. %.1f) | the states %6.1f us\n", mb, y.name, v[1], v.front(), v.back(), v[1] - none); fflush(stdout);
        }
    }
    return 0;
}
