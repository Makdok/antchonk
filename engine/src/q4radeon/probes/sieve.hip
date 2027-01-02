// sieve.hip - the choice of the token (sieve.cuh) against plain host code. First from made up logits, for any settings: equal ones, groups of rows that share the best ones, penalties that turn the order
// round. Then from a real head and real inputs, by the whole matrix and in two looks: the tokens are the same, and what the copy misses stays within its margin. And what all of it costs, from the input
// of the head to the token.
// Arguments, or the first part alone: <the .gguf> <where output.weight starts> <its rows> <inputs of the head: floats [n][2048]> <the rows the drafter has: int32>
#include "host.hpp"
#include "../sieve.cuh"
#include <fstream>

static int ROWS = 248320, FEW = 46211;  // the model's head, the drafter's
static uint8_t *head_, *few_; static Sieve sieve_, few_sieve_; static Mixed in_, kept_, source_;
static float* high; static uint32_t *near_, *best, *bar, *counts, *found, *said, *then_, *host_, *stop, *names_, *given; static Step* step; static uint64_t* stamps;
static uint32_t tag = 0, number = 0; static uint32_t window = 2 * WINDOW; static int shared_from = 2;  // the groups share the rows out when so many tokens are asked for

static std::vector<float> some_logits(int kind, uint32_t r, int rows) {
    std::vector<float> v(rows);
    auto chance = [&] { r = r * 1664525u + 1013904223u; return (r >> 8) / 16777216.f; };
    for (int i = 0; i < rows; ++i) {
        const float u = chance(), g = sqrtf(-2.f * logf(u + 1e-9f)) * cosf(6.2831853f * chance());
        switch (kind) {
            case 0: v[i] = 3.f * g; break;                                     // flat: many tokens have a share
            case 1: v[i] = 2.f * g + (u < 3e-5f ? 14.f : 0.f); break;          // a few stand out
            case 2: v[i] = floorf(2.f * g); break;                             // equal ones everywhere
            case 3: v[i] = i / 32 == 77 || i / 32 == rows / 32 - 1 ? 20.f + g : g; break;  // the best ones all in two groups
            case 4: v[i] = -5.f - fabsf(g); break;                             // all below zero
            case 5: v[i] = i == rows - 1 ? 30.f : g; break;                    // the last row
        }
    }
    return v;
}
static std::vector<uint32_t> bests(const std::vector<float>& v) {
    const int rows = (int)v.size(), groups = (rows + 31) / 32; std::vector<uint32_t> b(groups * 2);
    for (int g = 0; g < groups; ++g) { int at = g * 32; for (int i = at; i < std::min(rows, g * 32 + 32); ++i) if (v[i] > v[at]) at = i; memcpy(&b[g * 2], &v[at], 4); b[g * 2 + 1] = at; }
    return b;
}
// The engine's sampler, written out: penalties, the k largest (equal ones: the first row), top-p, min-p, temperature, one number for the seed and the place
static uint32_t by_hand(std::vector<float> v, const Draw& h, const std::vector<int>& before, int pos, const std::vector<uint32_t>* names) {
    if (!before.empty()) {
        std::vector<int> n(ROWS, 0); for (int b : before) if (b >= 0 && b < ROWS) ++n[b];
        for (size_t i = 0; i < v.size(); ++i) if (const int c = n[names ? (int)(*names)[i] : (int)i]; c) v[i] = (v[i] <= 0.f ? v[i] * h.repeat : v[i] / h.repeat) - fmaf((float)c, h.freq, h.present);
    }
    const int k = std::max(h.top_k, 1);
    std::vector<int> id(v.size()); for (size_t i = 0; i < id.size(); ++i) id[i] = (int)i;
    std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    if (k == 1) return names ? (*names)[id[0]] : id[0];
    std::vector<double> e(k); int n = k;
    if (h.top_p < 1.f) {
        double sum = 0, all = 0; for (int i = 0; i < n; ++i) sum += e[i] = exp((double)v[id[i]] - (double)v[id[0]]);
        for (int i = 0; i < k; ++i) { all += e[i] / sum; if (all >= (double)h.top_p) { n = i + 1; break; } }
        if (n < h.min_keep) n = std::min(h.min_keep, k);
    }
    if (h.min_p > 0.f) for (int i = 0; i < n; ++i) if (v[id[i]] < v[id[0]] + logf(h.min_p)) { n = i; break; }
    const float inv = 1.f / h.temperature; double sum = 0, all = 0;
    for (int i = 0; i < n; ++i) sum += e[i] = exp((double)(v[id[i]] * inv) - (double)(v[id[0]] * inv));
    uint32_t a = (uint32_t)pos, b = 0, c = (uint32_t)h.seed, d = (uint32_t)(h.seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) { const uint64_t x = (uint64_t)0x9E3779B9u * a, y = (uint64_t)0xBB67AE85u * c; a = (uint32_t)(y >> 32) ^ b ^ i; b = (uint32_t)y; c = (uint32_t)(x >> 32) ^ d; d = (uint32_t)x; }
    const float u = (float)(a >> 8) * (1.f / 16777216.f);
    int pick = id[n > 0 ? n - 1 : 0];
    for (int i = 0; i < n; ++i) { all += e[i] / sum; if ((double)u < all) { pick = id[i]; break; } }
    return names ? (*names)[pick] : pick;
}
static const Draw hows[] = {{}, {20, 0.95f, 0.f, 1.f, 0, 7}, {20, 0.8f, 0.f, 0.7f, 0, 7, 64, 1.f, 0.f, 1.5f}, {64, 1.f, 0.05f, 1.3f, 0, 11}, {40, 0.95f, 0.f, 1.f, 0, 3, 48, 1.1f, 0.3f, 0.f}, {1, 1.f, 0.f, 1.f, 0, 5, 64, 1.f, 0.f, 1.5f},
                            {2, 0.5f, 0.1f, 0.3f, 2, 1ull << 40, 3, 1.3f, 0.f, 0.f}, {64, 0.999f, 0.f, 2.f, 1, 9, 64, 1.2f, 0.5f, 0.5f}};
static int rounds_of(const Draw& how, bool guess) { return how.top_k > 32 && !guess ? 4 : how.top_k > (guess ? 32 : 1) || how.last_n > 0 ? 2 : 1; }  // as in step.cuh
// The rows a guess of the drafter is chosen among: of the groups of 32, each lane has one in 256, each wave takes the four best of its own, and of those the 4 x rounds best rows
static std::vector<float> only_first(const std::vector<float>& v, int rounds) {
    const int rows = (int)v.size(); const auto b = bests(v); const int groups = (int)b.size() / 2; std::vector<float> only(rows, -INFINITY);
    auto first = [&](int x, int y) { return v[x] > v[y] || (v[x] == v[y] && x < y); };
    for (int wave = 0; wave < 8; ++wave) {
        std::vector<int> lanes; for (int l = 0; l < 32; ++l) { int at = -1; for (int g = wave * 32 + l; g < groups; g += 256) if (at < 0 || v[b[g * 2 + 1]] > v[at]) at = (int)b[g * 2 + 1]; lanes.push_back(at); }
        std::sort(lanes.begin(), lanes.end(), first);
        std::vector<int> in; for (int i = 0; i < 4; ++i) for (int r = lanes[i] & ~31; r < std::min(rows, (lanes[i] & ~31) + 32); ++r) in.push_back(r);
        std::sort(in.begin(), in.end(), first);
        for (int i = 0; i < 4 * rounds && i < (int)in.size(); ++i) only[in[i]] = v[in[i]];
    }
    return only;
}

// The head's input, as the read before it leaves it: after a while
__global__ void __launch_bounds__(256) k_feed(const uint32_t* from, uint32_t* to, int words, uint32_t ticks) {
#if Q4R_CARD
    const uint64_t t0 = clock100(); while (clock100() - t0 < ticks) __builtin_amdgcn_s_sleep(1);
    const int i = blockIdx.x * 256 + threadIdx.x; if (i < words) put<uint32_t>(to + i, from[i]);
#endif
}
static void clear(int T, int rows) {
    for (void* p : {(void*)bar, (void*)counts, (void*)then_, (void*)host_}) CK(hipMemsetAsync(p, 0xFF, WIDEST * 16, st));
    CK(hipMemsetAsync(best, 0xFF, (size_t)T * ((rows + 31) / 32) * 8, st));
}
static void place(int pos, int T) { const Step s = step_of(++tag, pos, 0, T); CK(hipMemcpyAsync(step, &s, sizeof s, hipMemcpyHostToDevice, st)); }
// The kernels of step.cuh. upto: 1: the matrix, 2: and the first rows, 3: all of them
static void choose(bool beside, int T, bool guess, const Draw& how, const Sieve& s, bool matrix, int upto = 3) {
    const int rows = guess ? FEW : ROWS, groups = s.coarse ? (rows + 63) / 64 : (rows + 31) / 32; const uint8_t* w = guess ? few_ : head_;
    if (matrix) with_width(T, [&](auto I) { constexpr int W = decltype(I)::value; const Turn t{loads_, number, 1, s.coarse ? window : WINDOW}; number += groups;
        if (s.coarse) launch(beside, st, k_sieve<W>, groups, 256, s.coarse, in_, rows, high, best, t, stop); else launch(beside, st, k_head<W>, groups, 256, w, in_, rows, high, best, t, stop); });
    if (upto < 2) return;
    const bool exact = s.coarse == nullptr; const int parts = (rows + 8191) / 8192;
    if (guess) { launch(beside, st, k_first<true>, 1, 256, w, rows, names_, in_, exact, high, best, rounds_of(how, true), how, said, step, tag, nullptr, Mixed{}, then_, host_, stop); return; }
    launch(beside, st, k_first<false>, T, 256, w, rows, nullptr, in_, exact, high, best, rounds_of(how, false), how, said, step, tag, bar, kept_, nullptr, nullptr, stop);
    if (upto < 3) return;
    launch(beside, st, k_rest, parts * T, 256, w, rows, s, in_, high, best, bar, T, how, said, step, std::max(how.top_k, 1) >= shared_from ? near_ : nullptr, found, counts, stop);
    launch(beside, st, k_pick, T, 256, found, counts, parts, bar, how, step, then_, host_, stop);
}
static std::vector<uint32_t> tokens_of(int T) {
    const auto a = down<uint32_t>(host_, T), b = down<uint32_t>(then_, T); uint32_t late; CK(hipMemcpy(&late, stop, 4, hipMemcpyDeviceToHost));
    if (late) { printf("ERROR: %x gave up waiting\n", late); exit(1); }
    if (a != b) { ++bad; printf("the card and the host do not have the same token ERROR\n"); }
    return a;
}
static std::vector<int> last_ones(const std::vector<uint32_t>& ring, const Draw& how, int at) { std::vector<int> b; for (int i = 0; i < how.last_n; ++i) b.push_back((int)ring[(at - i) & (SAID - 1)]); return b; }
static uint32_t rnd = 12345; static float chance_() { rnd = rnd * 1664525u + 1013904223u; return (rnd >> 8) / 16777216.f; }
static std::vector<uint32_t> ring_for(const std::vector<float>& v, const std::vector<uint32_t>* names) {  // the last tokens of the text: many of those that would win, some twice
    const int rows = (int)v.size(); std::vector<uint32_t> ring(SAID); std::vector<int> top(rows); for (int i = 0; i < rows; ++i) top[i] = i;
    std::partial_sort(top.begin(), top.begin() + 60, top.end(), [&](int x, int y) { return v[x] > v[y]; });
    for (uint32_t& x : ring) { const int i = chance_() < 0.7f ? top[(int)(60 * chance_())] : (int)(rows * chance_()); x = names ? (*names)[i] : i; }
    return ring;
}

static void made_up(const std::vector<uint32_t>& names) {
    int tries = 0;
    for (int kind = 0; kind < 6; ++kind) for (const Draw& how : hows) for (int guess = 0; guess < 2; ++guess) {
        const int rows = guess ? FEW : ROWS, T = guess ? 1 : WIDEST, pos = 200 + (int)(1000 * chance_());
        std::vector<float> all; std::vector<uint32_t> b; std::vector<std::vector<float>> each;
        for (int t = 0; t < T; ++t) { each.push_back(some_logits(kind, 97 * kind + 7 * t + guess + 1, rows)); all.insert(all.end(), each[t].begin(), each[t].end()); const auto x = bests(each[t]); b.insert(b.end(), x.begin(), x.end()); }
        const auto ring = ring_for(each[0], guess ? &names : nullptr);
        clear(T, rows); place(pos, T); up(high, all); up(best, b); up(said, ring);
        choose(false, T, guess, how, Sieve{}, false);
        const auto got = tokens_of(T);
        for (int t = 0; t < T; ++t, ++tries) {
            const int at = pos + t + guess;
            const uint32_t want = by_hand(guess ? only_first(each[t], rounds_of(how, true)) : each[t], how, last_ones(ring, how, at), at, guess ? &names : nullptr);
            if (got[t] != want) { ++bad; printf("logits %d, setting %d, %s, token %d: %u instead of %u ERROR\n", kind, (int)(&how - hows), guess ? "drafter" : "model", t, got[t], want); }
        }
    }
    printf("%d choices compared, on made-up logits\n", tries);
}

static std::vector<uint8_t> bytes_of(const char* path, uint64_t at, size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate); if (!f) { printf("%s ?\n", path); exit(1); }
    if (!n) n = (size_t)f.tellg();
    std::vector<uint8_t> v(n); if (!f.seekg((std::streamoff)at) || !f.read((char*)v.data(), (std::streamsize)n)) { printf("%s: too short\n", path); exit(1); } return v;
}
static Sieve make(const uint8_t* w, int rows) {
    const int groups = (rows + 63) / 64; uint8_t* c = room<uint8_t>(groups * COARSE_GROUP); float *e = room<float>(rows), *m = room<float>((rows + 31) / 32);
    launch(false, st, k_coarse, groups, 256, w, (uint32_t)rows, c, e, m); return {c, e, m};
}
struct Input { std::vector<uint32_t> x, s; double norm; };
static Input input_of(const float* v) {
    const Act a = quant(Vf(v, v + N)); Input i{std::vector<uint32_t>(512), std::vector<uint32_t>(64), 0}; memcpy(i.s.data(), a.s.data(), 256);
    for (int k = 0; k < N; ++k) { ((int8_t*)i.x.data())[k] = (int8_t)a.q[k]; const double f = (double)a.q[k] * a.s[k / 32]; i.norm += f * f; } i.norm = sqrt(i.norm); return i;
}
static std::vector<Input> inputs;
static void give(const Mixed& to, int first, int T) {
    std::vector<uint32_t> x, s; for (int t = 0; t < T; ++t) { const Input& i = inputs[(first + t) % inputs.size()]; x.insert(x.end(), i.x.begin(), i.x.end()); s.insert(s.end(), i.s.begin(), i.s.end()); }
    up((uint32_t*)to.x, x); up(to.s, s);
}

// Every input, every way to draw: the whole matrix, the two looks and the host
static void real_ones(const char* what, const std::vector<uint32_t>& names) {
    int tries = 0, same_guess = 0, guesses = 0, true_best = 0; double most = 0, most_top = 0, squares = 0; std::vector<double> near_[3]; const int ks[3] = {1, 20, 64};
    const auto error = down<float>(sieve_.error, ROWS);
    for (int at = 0, T = 1; at < (int)inputs.size(); at += T, T = T == WIDEST ? 1 : T == 4 ? WIDEST : T + 1) {
        give(in_, at, T);
        clear(T, ROWS); place(100, T); choose(false, T, false, hows[0], Sieve{}, true); const auto lg = down<float>(high, (size_t)T * ROWS); const auto whole = tokens_of(T);
        std::vector<std::vector<float>> each; for (int t = 0; t < T; ++t) each.emplace_back(lg.begin() + (size_t)t * ROWS, lg.begin() + (size_t)(t + 1) * ROWS);
        for (const Draw& how : hows) {
            const int pos = 200 + (int)(1000 * chance_()); const auto ring = ring_for(each[0], nullptr);
            clear(T, ROWS); place(pos, T); up(said, ring); choose(false, T, false, how, sieve_, true); const auto got = tokens_of(T);
            if (&how == hows) { const auto k = down<uint8_t>(kept_.x, (size_t)T * N); for (int t = 0; t < T; ++t) if (memcmp(&k[t * N], inputs[(at + t) % inputs.size()].x.data(), N)) { ++bad; printf("the input that was kept ERROR\n"); } }
            for (int t = 0; t < T; ++t, ++tries) {
                const uint32_t want = by_hand(each[t], how, last_ones(ring, how, pos + t), pos + t, nullptr);
                if (got[t] != want || (&how == hows && whole[t] != want)) { ++bad; printf("%s, input %d, setting %d, T=%d: %u instead of %u (the whole head: %u) ERROR\n", what, at + t, (int)(&how - hows), T, got[t], want, whole[t]); }
            }
        }
        const auto y = down<float>(high, (size_t)T * ROWS);
        for (int t = 0; t < T; ++t) {
            const double norm = inputs[(at + t) % inputs.size()].norm; std::vector<int> id(ROWS); for (int i = 0; i < ROWS; ++i) id[i] = i;
            std::partial_sort(id.begin(), id.begin() + 64, id.end(), [&](int a, int b) { return each[t][a] > each[t][b]; });
            auto z = [&](int i) { return ((double)each[t][i] - y[(size_t)t * ROWS + i]) / (error[i] * norm); };
            for (int i = 0; i < ROWS; ++i) { const double e = z(i); most = std::max(most, fabs(e)); squares += e * e; }
            for (int i = 0; i < 64; ++i) most_top = std::max(most_top, z(id[i]));
            for (int j = 0; j < 3; ++j) { int n = 0; const double line = each[t][id[ks[j] - 1]]; for (int i = 0; i < ROWS; ++i) n += y[(size_t)t * ROWS + i] + MARGIN * error[i] * norm >= line; near_[j].push_back(n); }
        }
        if (few_) for (int t = 0; t < T; ++t) {  // the drafter's head, one at a time
            give(in_, at + t, 1); uint32_t g[2], first = 0;
            for (int two = 0; two < 2; ++two) { clear(1, FEW); place(300, 1); choose(false, 1, true, hows[1], two ? few_sieve_ : Sieve{}, true); g[two] = tokens_of(1)[0]; }
            clear(1, FEW); place(300, 1); choose(false, 1, true, hows[0], few_sieve_, true); const uint32_t top = tokens_of(1)[0]; float m = -1e9f; for (int i = 0; i < FEW; ++i) if (each[t][names[i]] > m) { m = each[t][names[i]]; first = names[i]; }
            ++guesses; same_guess += g[0] == g[1]; true_best += top == first;
        }
    }
    printf("%s: %d choices compared. Error of the copy: %.3f times the expected one (rms), %.2f at worst, %.2f among the best 64; the margin is %.0f\n", what, tries, sqrt(squares / ((double)inputs.size() * ROWS)), most, most_top, (double)MARGIN);
    for (int j = 0; j < 3; ++j) { auto& v = near_[j]; std::sort(v.begin(), v.end()); printf("  rows within the margin, k = %d: median %.0f, nine times out of ten less than %.0f, %.0f at most\n", ks[j], v[v.size() / 2], v[v.size() * 9 / 10], v.back()); }
    if (few_) printf("  drafter: the best token %d times of %d; drawn, the same as with its whole head %d times\n", true_best, guesses, same_guess);
}

// From the moment the input comes, while the matrix is on its way already, to the token
static void costs(const std::vector<uint32_t>& windows) {
    for (int guess = 0; guess < (few_ ? 2 : 1); ++guess) for (int T = 1; T <= (guess ? 1 : WIDEST); ++T) for (int h : {0, 1, 2}) if (has_width(T)) for (uint32_t win : windows) for (int way = 0; way < (guess ? 1 : 2); ++way) {
        window = win; shared_from = way == 0 ? 65 : 1;
        std::vector<double> us[2][4]; const int words = T * 512;
        for (int i = 0; i < 30; ++i) for (int two = way || win != windows[0] ? 1 : 0; two < 2; ++two) for (int upto = 0; upto < 4; ++upto) {
            if (guess && upto == 3) continue;
            clear(T, guess ? FEW : ROWS); place(500, T); give(source_, 7 * i, T);
            CK(hipMemsetAsync(in_.x, 0x01, T * N, st)); CK(hipMemsetAsync(in_.s, 0x01, T * 256, st)); choose(false, T, false, hows[0], Sieve{}, true, 1);  // the card does not slow down between two
            clear(T, guess ? FEW : ROWS); CK(hipMemsetAsync(in_.x, 0x80, T * N, st)); CK(hipMemsetAsync(in_.s, 0xFF, T * 256, st));
            launch(false, st, k_stamp, 1, 64, stamps);
            launch(false, st, k_feed, (words + 255) / 256, 256, (const uint32_t*)source_.x, (uint32_t*)in_.x, words, 3000);
            launch(true, st, k_feed, (T * 64 + 255) / 256, 256, source_.s, in_.s, T * 64, 3000);
            if (upto) choose(true, T, guess, hows[h], two ? (guess ? few_sieve_ : sieve_) : Sieve{}, true, upto);
            launch(false, st, k_stamp, 1, 64, stamps + 1);
            const auto s = down<uint64_t>(stamps, 2); if (i >= 4) us[two][upto].push_back((s[1] - s[0]) * 0.01);
        }
        printf("%s T=%d setting %d window %2u %s:", guess ? "drafter  " : "model    ", T, h, win, guess ? "" : way == 0 ? "each its own      " : "shared            ");
        for (int two = 0; two < 2; ++two) { if (us[two][1].empty()) continue; double m[4] = {}; for (int u = 0; u < 4; ++u) { const auto& v = us[two][u]; for (double x : v) m[u] += x / v.size(); } printf("  %s %.1f us, then the first ones %.1f%s", two ? "in two looks" : "whole head", m[1] - m[0], m[2] - m[1], guess ? "" : ", the rest "); if (!guess) printf("%.1f", m[3] - m[2]); printf(";"); }
        uint32_t late; CK(hipMemcpy(&late, stop, 4, hipMemcpyDeviceToHost)); if (late) { printf(" ERROR: %x gave up waiting\n", late); exit(1); }
        printf("\n");
    }
    window = 2 * WINDOW; shared_from = 2;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    open_card();
    std::vector<uint32_t> names;
    if (argc > 5) { const auto b = bytes_of(argv[5], 0, 0); names.resize(b.size() / 4); memcpy(names.data(), b.data(), names.size() * 4); ROWS = atoi(argv[3]); FEW = (int)names.size(); }
    else for (int i = 0; i < FEW; ++i) names.push_back((uint32_t)(i * 5 + 3));
    high = room<float>((size_t)WIDEST * ROWS); near_ = room<uint32_t>((size_t)WIDEST * ROWS); best = room<uint32_t>((size_t)WIDEST * (ROWS / 32 + 1) * 2); bar = room<uint32_t>(WIDEST * 4); counts = room<uint32_t>(WIDEST * 4); found = room<uint32_t>(WIDEST * FOUND * 2); said = room<uint32_t>(SAID); then_ = room<uint32_t>(WIDEST * 4); host_ = room<uint32_t>(WIDEST * 4); stop = room<uint32_t>(16); names_ = room<uint32_t>(FEW);
    for (Mixed* m : {&in_, &kept_, &source_}) *m = {room<uint8_t>(WIDEST * N), room<uint32_t>(WIDEST * 64), nullptr};
    step = room<Step>(1); stamps = room<uint64_t>(2); up(names_, names);
    made_up(names);
    if (argc > 5) {
        const auto w = bytes_of(argv[1], strtoull(argv[2], nullptr, 10), (size_t)ROWS * 1680), x = bytes_of(argv[4], 0, 0);
        for (size_t i = 0; i + N * 4 <= x.size(); i += N * 4) inputs.push_back(input_of((const float*)&x[i]));
        head_ = room<uint8_t>(w.size()); up(head_, w);
        std::vector<uint8_t> f((size_t)FEW * 1680); for (int i = 0; i < FEW; ++i) memcpy(&f[(size_t)i * 1680], &w[(size_t)names[i] * 1680], 1680); few_ = room<uint8_t>(f.size()); up(few_, f);
        CK(hipStreamSynchronize(st)); const auto t0 = std::chrono::steady_clock::now(); sieve_ = make(head_, ROWS); few_sieve_ = make(few_, FEW); CK(hipStreamSynchronize(st));
        printf("the copies: %.0f and %.0f MB, made in %.0f ms\n", (ROWS + 63) / 64 * COARSE_GROUP / 1e6, (FEW + 63) / 64 * COARSE_GROUP / 1e6, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        costs(argc > 6 ? std::vector<uint32_t>{20, 30, 40, 60, 90} : std::vector<uint32_t>{2 * WINDOW});
        real_ones("the head of the model", names);
        // rows that are equal, before and behind the best one of each input
        give(in_, 0, 1); std::vector<uint32_t> tops; for (size_t i = 0; i < inputs.size(); ++i) { give(in_, (int)i, 1); clear(1, ROWS); place(1, 1); choose(false, 1, false, hows[0], sieve_, true); tops.push_back(tokens_of(1)[0]); }
        for (size_t i = 0; i < tops.size(); ++i) for (uint32_t d : {(uint32_t)(100003 * (i + 1)), (uint32_t)(i * 7 + 1)}) CK(hipMemcpy(head_ + (size_t)((tops[i] + d) % ROWS) * 1680, &w[(size_t)tops[i] * 1680], 1680, hipMemcpyHostToDevice));
        few_ = nullptr; launch(false, st, k_coarse, (ROWS + 63) / 64, 256, head_, (uint32_t)ROWS, (uint8_t*)sieve_.coarse, (float*)sieve_.error, (float*)sieve_.most);
        real_ones("equal rows", names);
    }
    printf(bad ? "%d ERRORS\n" : "ALL GOOD\n", bad); return bad != 0;
}
