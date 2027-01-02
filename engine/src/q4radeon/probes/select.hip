// select.hip - which cells a token sees in a long context (k_sift, k_select), against plain host code, for any scores: equal ones, the best ones all together, nothing but zeros. And what it costs
// behind the scores, as in a step: the kernels of the choice are there before the scores come.
#include "host.hpp"

constexpr int MOST = 65536;
static uint32_t *scores, *source, *sifted, *ids, *stop; static Step* step; static uint64_t* stamps;
static std::vector<uint32_t> some_scores(int kind, uint32_t r) {
    std::vector<uint32_t> v(MOST);
    auto chance = [&] { r = r * 1664525u + 1013904223u; return (r >> 8) / 16777216.f; };
    for (int i = 0; i < MOST; ++i) {
        const float u = chance(); float x = 0.f;
        switch (kind) {
            case 0: x = 50.f * u; break;
            case 1: x = floorf(6.f * u); break;
            case 2: x = u < 0.001f ? 3.f : 0.f; break;
            case 3: x = i * 0.01f; break;
            case 4: x = (MOST - i) * 0.01f + (u < 0.5f); break;
            case 5: x = i / 600 == 9 ? 90.f + u : u; break;
            case 6: x = 7.f; break;
            case 7: for (int h = 0; h < 4; ++h) x += std::max(0.f, sqrtf(-2.f * logf(chance() + 1e-9f)) * cosf(6.2831853f * chance())); break;  // what the scores are made of: four positive parts
            case 8: x = u < 0.6f ? 0.f : 1e-3f * u + (u > 0.9995f ? 100.f : 0.f); break;  // most of them in one bin
        }
        memcpy(&v[i], &x, 4);
    }
    return v;
}
// The scores one kernel before the choice writes, after a while: 16 blocks a wave
__global__ void __launch_bounds__(256) k_feed(const uint32_t* from, uint32_t* to, int most, int T, uint32_t ticks) {
#if Q4R_CARD
    const uint64_t t0 = clock100(); while (clock100() - t0 < ticks) __builtin_amdgcn_s_sleep(1);
    const uint32_t lane = threadIdx.x & 31, i = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 16 + lane;
    for (int t = 0; t < T; ++t) if (lane < 16) put<uint32_t>(to + t * most + i, from[t * most + i]);
#endif
}
static void choose(bool beside, int T, int n, uint32_t tag) {
#ifdef OLD
    launch(beside, st, k_select, T, 256, scores, MOST, step, tag, ids, stop);
#else
    const int parts = (((n + T - 1) >> 2) + PART - 1) / PART;
    if (parts > 1) { launch(beside, st, k_sift, parts * T, 256, scores, MOST, parts, step, tag, sifted, stop); launch(true, st, k_select<true>, T, 256, sifted, 0, parts, step, tag, ids, stop); }
    else launch(beside, st, k_select<false>, T, 256, scores, MOST, 1, step, tag, ids, stop);
#endif
}
static void before(int T, int n, uint32_t tag) {  // n: the cells there are after the first token of the step
    const Step s = step_of(tag, n - 1, 0, T); CK(hipMemcpyAsync(step, &s, sizeof s, hipMemcpyHostToDevice, st));
    CK(hipMemsetAsync(sifted, 0xFF, (WIDEST * 8 + 1) * BEST * 8, st)); CK(hipMemsetAsync(ids, 0xFF, (WIDEST + 1) * SLOTS * 4, st));
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    open_card();
    scores = room<uint32_t>(WIDEST * MOST + 64); source = room<uint32_t>(4 * MOST); sifted = room<uint32_t>((WIDEST * 8 + 1) * BEST * 2 + 64); ids = room<uint32_t>((WIDEST + 1) * SLOTS); stop = room<uint32_t>(16); step = room<Step>(1); stamps = room<uint64_t>(2);
    uint32_t tag = 0; int tries = 0;
    for (int kind = 0; kind < 9; ++kind) {
        std::vector<uint32_t> all; for (int t = 0; t < WIDEST; ++t) { const auto v = some_scores(kind, 100 * kind + t); all.insert(all.end(), v.begin(), v.end()); } up(scores, all);
        for (int n : {2049, 2052, 2053, 2055, 4096, 8191, 8195, 32765, 32768, 32771, 32772, 40000, 65538, 100001, 150961, 196607, 262137}) for (int T : {1, 4, 8}) {
            before(T, n, ++tag); choose(false, T, n, tag);
            const auto got = down<uint32_t>(ids, (size_t)T * SLOTS); uint32_t late; CK(hipMemcpy(&late, stop, 4, hipMemcpyDeviceToHost)); ++tries;
            int off = late ? 1 : 0;
            for (int t = 0; t < T; ++t) {
                const int n_kv = n + t, nb = n_kv / 4, tail = n_kv % 4; std::vector<uint32_t> want(SLOTS, 0u); const uint32_t* s = &all[(size_t)t * MOST];
                if (n_kv <= MOST_CELLS) for (int c = 0; c < n_kv; c += 4) want[c / 4] = (uint32_t)(c / 4) | (uint32_t)std::min(4, n_kv - c) << 24;
                else {
                    std::vector<int> id(nb); for (int i = 0; i < nb; ++i) id[i] = i; std::stable_sort(id.begin(), id.end(), [&](int x, int y) { return s[x] > s[y]; });  // positive floats: in the order of their bits
                    std::vector<int> whole(id.begin(), id.begin() + 512); std::sort(whole.begin(), whole.end());
                    for (int i = 0; i < 512; ++i) want[i] = (uint32_t)whole[i] | 4u << 24; want[512] = (uint32_t)id[512] | (uint32_t)(3 - tail) << 24; want[513] = (uint32_t)(tail ? nb : 0) | (uint32_t)tail << 24;
                }
                for (int i = 0; i < SLOTS; ++i) off += got[t * SLOTS + i] != want[i];
            }
            if (off) { ++bad; printf("scores %d, %d cells, %d tokens: %d other places (%x) ERROR\n", kind, n, T, off, late); }
        }
    }
    printf("%d choices compared\n", tries);
    for (int kind : {7, 0, 6}) {
        std::vector<uint32_t> all; for (int t = 0; t < 4; ++t) { const auto v = some_scores(kind, 100 * kind + t); all.insert(all.end(), v.begin(), v.end()); } up(source, all);
        printf("scores %d; us behind the scores, 12 us after the launch\n", kind);
        for (int T : {1, 2, 4}) {
            printf("  %d tokens:", T);
            for (int n : {2100, 3000, 6000, 10000, 20000, 32000, 50000, 100000, 150000, 262100}) {
                std::vector<double> us[2];
                for (int i = 0; i < 90; ++i) for (int with = 0; with < 2; ++with) {
                    before(T, n, ++tag); CK(hipMemsetAsync(scores, 0xFF, (size_t)T * MOST * 4, st));
                    launch(false, st, k_stamp, 1, 64, stamps);
                    launch(false, st, k_feed, (((n + T - 1) >> 2) + 127) / 128, 256, source, scores, MOST, T, 1200);
                    if (with) choose(true, T, n, tag);
                    launch(false, st, k_stamp, 1, 64, stamps + 1);
                    const auto s = down<uint64_t>(stamps, 2); if (i >= 20) us[with].push_back((s[1] - s[0]) * 0.01);
                }
                for (auto& u : us) std::sort(u.begin(), u.end());
                printf("  %d: %.1f", n, us[1][35] - us[0][35]);
            }
            printf("\n");
        }
    }
    printf(bad ? "%d ERRORS\n" : "ALL GOOD\n", bad); return bad != 0;
}
