// place.hip - where the groups of a launch go: which shader engine, array, pair of units and SIMD. The groups stay until all of them have their place.
#include "host.hpp"
__global__ void __launch_bounds__(256) k_where(uint32_t* out, int us) {
#if Q4R_CARD
    const uint64_t t0 = clock100();
    uint32_t id;
    __asm__ volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(id));
    if ((threadIdx.x & 31) == 0) put<uint32_t>(out + blockIdx.x * 8 + (threadIdx.x >> 5), id);
    while (clock100() - t0 < (uint64_t)us * 100) __builtin_amdgcn_s_sleep(8);
#endif
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    open_card();
    uint32_t* out; CK(hipMalloc(&out, 1 << 20));
    for (int groups : {4, 18, 32, 36, 64, 100, 128, 384}) for (int again = 0; again < (groups < 128 ? 3 : 1); ++again) {
        CK(launch(true, st, k_where, groups, 256, out, 40)); CK(hipStreamSynchronize(st));
        const std::vector<uint32_t> v = down<uint32_t>(out, (size_t)groups * 8);
        int by[8] = {}, pairs[8][2][16] = {}; std::string order;
        for (int g = 0; g < groups; ++g) { const uint32_t i = v[g * 8]; const int se = (i >> 18) & 7, sa = (i >> 16) & 1, wgp = (i >> 10) & 15; ++by[se]; ++pairs[se][sa][wgp]; order += (char)('0' + se); }
        int used = 0, most = 0; for (auto& a : pairs) for (auto& b : a) for (int n : b) { used += n > 0; most = std::max(most, n); }
        printf("%3d groups: by engine", groups); for (int s = 0; s < 6; ++s) printf(" %3d", by[s]); printf("; %2d pairs of units in use, at most %d groups on one; order %s\n", used, most, order.substr(0, 140).c_str());
    }
    // several launches in a row, as in a layer
    const int layer[] = {36, 32, 4, 32, 64, 320, 64, 36, 32, 18, 32, 8, 128, 64};
    uint32_t* at = out;
    for (int g : layer) { CK(launch(true, st, k_where, g, 256, at, 5)); at += g * 8; }
    CK(hipStreamSynchronize(st)); const std::vector<uint32_t> v = down<uint32_t>(out, at - out); size_t p = 0;
    for (int g : layer) { int by[8] = {}; for (int i = 0; i < g; ++i) ++by[(v[p + i * 8] >> 18) & 7]; p += (size_t)g * 8; printf("in a layer, %3d groups: by engine", g); for (int s = 0; s < 6; ++s) printf(" %3d", by[s]); printf("\n"); }
    return 0;
}
