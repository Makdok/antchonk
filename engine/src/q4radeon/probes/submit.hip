// submit.hip - how the launches get to the card. Windows keeps them back until there are 256 or until somebody asks for them; what goes together is a submission, and the next one starts when it has
// ended. How long is the card idle in between, for each way to ask? Parts of `n` launches: a kernel that holds on for a while, then empty ones beside it. All the parts are launched ahead.
#include "host.hpp"
#include <emmintrin.h>

__global__ void __launch_bounds__(32) k_hold(uint64_t* out, int us) {
#if Q4R_CARD
    const uint64_t t = clock100();
    while (clock100() - t < (uint64_t)us * 100) __builtin_amdgcn_s_sleep(4);
    if (threadIdx.x == 0) put<u32x4>(out, u32x4{(uint32_t)t, (uint32_t)(t >> 32), (uint32_t)clock100(), 0});
#endif
}
__global__ void __launch_bounds__(32) k_nothing(int) {}
static void nobody(void*) {}
static void nobody2(hipStream_t, hipError_t, void*) {}

int main() {
    open_card();
    void* h; CK(hipHostMalloc(&h, 1 << 16, hipHostMallocMapped));
    uint64_t* seen = static_cast<uint64_t*>(h), *card; CK(hipHostGetDevicePointer((void**)&card, h, 0));
    hipEvent_t ev[4]; for (hipEvent_t& e : ev) CK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    launch(false, st, k_hold, 1, 32, card, 1); launch(false, st, k_nothing, 1, 32, 0);
    CK(hipStreamSynchronize(st));
    const char* names[] = {"nothing (256 launches)", "hipStreamQuery", "hipEventRecord", "hipEventRecord then hipEventQuery", "hipLaunchHostFunc", "hipStreamAddCallback", "nothing (128 launches)"};
    const int parts = 12, us = 1500;
    for (int how : {1, 2, 3, 4, 5, 0, 6}) for (int n : {24, 200}) {
        if (how == 0 || how == 6) { if (n == 24) continue; n = how == 0 ? 256 : 128; }
        std::vector<double> gaps, first; double host = 0;
        for (int round = 0; round < 4; ++round) {
            CK(hipStreamSynchronize(st));
            memset(h, 0, parts * 16 + 16);
            _mm_sfence();
            const double t0 = host_us();
            for (int p = 0; p < parts; ++p) {
                hipError_t e = launch(true, st, k_hold, 1, 32, card + 2 * p, us);
                for (int i = 1; i < n; ++i) if (e == hipSuccess) e = launch(true, st, k_nothing, 1, 32, i);
                CK(e);
                if (how == 1) (void)hipStreamQuery(st);
                if (how == 2 || how == 3) CK(hipEventRecord(ev[p & 3], st));
                if (how == 3) (void)hipEventQuery(ev[p & 3]);
                if (how == 4) CK(hipLaunchHostFunc(st, nobody, nullptr));
                if (how == 5) CK(hipStreamAddCallback(st, nobody2, nullptr, 0));
            }
            const double t1 = host_us();
            CK(hipStreamSynchronize(st));
            if (round == 0) continue;
            host += (t1 - t0) / 3;
            for (int p = 1; p < parts; ++p) { const uint32_t* a = (const uint32_t*)(seen + 2 * (p - 1)); gaps.push_back(((double)(int32_t)((uint32_t)seen[2 * p] - a[2])) / 100.0); }
        }
        // Does it go at all? One part on an idle card; then the host only looks at the memory
        for (int round = 0; round < 9; ++round) {
            CK(hipStreamSynchronize(st));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            memset(h, 0, 64); _mm_sfence();
            hipError_t e = launch(true, st, k_hold, 1, 32, card, 20);
            for (int i = 1; i < n; ++i) if (e == hipSuccess) e = launch(true, st, k_nothing, 1, 32, i);
            CK(e);
            const double t0 = host_us();
            if (how == 1) (void)hipStreamQuery(st);
            if (how == 2 || how == 3) CK(hipEventRecord(ev[round & 3], st));
            if (how == 3) (void)hipEventQuery(ev[round & 3]);
            if (how == 4) CK(hipLaunchHostFunc(st, nobody, nullptr));
            if (how == 5) CK(hipStreamAddCallback(st, nobody2, nullptr, 0));
            while (*(volatile uint64_t*)seen == 0 && host_us() - t0 < 30000) _mm_pause();
            first.push_back(host_us() - t0);
        }
        std::sort(first.begin(), first.end());
        std::sort(gaps.begin(), gaps.end());
        printf("%-36s %3d launches a time: median hole %8.1f us (%.1f to %.1f); the host took %.0f us to launch them all; idle card, result seen after %.0f us%s\n", names[how], n, gaps[gaps.size() / 2], gaps[1], gaps[gaps.size() - 2], host, first[4], first[4] > 29999 ? " (never left)" : "");
    }
    return 0;
}
