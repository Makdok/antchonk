// sieve.cuh - the head in two looks, and the choice of the token behind it.
//
// A step wants one token out of 248,320: the largest logit, or one drawn among the k largest. The whole matrix is 417 MB, a seventh of what a step reads, and nearly all of its rows are far from
// that. The first look (k_sieve) reads a copy on two bits a value, 144 MB. What it gives for a row is its logit but for an error whose size is known, error(row) * |x|: the roundings of the copy
// know nothing of x. Then a few rows, the best ones so far, get their exact logit, from the rows of the file and with the arithmetic of k_head (k_first). The k-th largest of those is a bar
// that at least k rows reach. A row that stays MARGIN times its error below the bar is not among the k largest; all the others, some tens or hundreds, get their exact logit too (k_rest), and the
// token is chosen among those that reach the bar (k_pick).
// On 150 places of real texts, 37 million logits, no error was larger than 7.3 times what is expected, and 6.2 times among the best rows.
//
// Without the copy (no room for it), or when somebody wants all the logits, k_head gives them, and the same three kernels choose: nothing is left to work out.
// A penalty only ever lowers a logit here: what a request favours (a negative penalty) goes to the sampler of the engine.
#pragma once
#include "ends.cuh"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {

#if Q4R_CARD
Q4R_FN uint64_t fresh64(const void* p) { return __hip_atomic_load(in_mem<uint64_t>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
Q4R_FN float scale_of(uint32_t c) { return as_f((c << 21) + 0x3F800000u); }  // four bits: 1, 1.25, 1.5, 1.75, 2, 2.5, ... 14
#endif

// Makes the copy of a matrix of Q6_K rows. A group: 64 rows; a wave: 32 of them, 512 columns. Each 16 columns have a word of their own, value c in byte c % 4, bits 2 * (c / 4), as -3, -1, 1 or 3 halves
// (a two bit number n stands for 2 n + 1), and a scale on four bits. Nine loads of 16 bytes a lane, eight of words and one of scales, side by side in the memory; behind the eight waves the step of each row.
__global__ void __launch_bounds__(256) k_coarse(const uint8_t* from, uint32_t rows, uint8_t* to, float* error, float* most) {
#if Q4R_CARD
    __shared__ float top_of[8][32], lost[8][32];
    const uint32_t lane = threadIdx.x & 31, wave = threadIdx.x >> 5, row = blockIdx.x * 64 + (wave >> 2) * 32 + lane;
    const bool there = row < rows;
    const uint8_t* const r = from + (size_t)(there ? row : 0) * 1680 + (wave & 3) * 420;
    float v[16];
    auto get = [&](uint32_t g) {  // the 16 values of the columns 16 g of the 512
        const uint8_t* const b = r + (g >> 4) * 210;
        const uint32_t i = (g & 15) * 16, H = i >> 7, k = (i >> 5) & 3, j = i & 31;
        const float scale = half_lo((uint32_t)b[208] | (uint32_t)b[209] << 8) * (float)(int8_t)b[192 + (g & 15)];
        for (uint32_t c = 0; c < 16; ++c) {
            const int code = (b[H * 64 + (k & 1) * 32 + j + c] >> (k & 2 ? 4 : 0) & 15) | (b[128 + H * 32 + j + c] >> (2 * k) & 3) << 4;
            v[c] = there ? scale * (float)(code - 32) : 0.f;
        }
    };
    float top = 0.f;
    for (uint32_t g = 0; g < 32; ++g) { get(g); float s = 0.f; for (float x : v) s += x * x; top = fmaxf(top, sqrtf(s / 16.f)); }
    top_of[wave][lane] = top;
    __syncthreads();
    for (uint32_t i = 0; i < 4; ++i) top = fmaxf(top, top_of[(wave & 4) + i][lane]);
    const float unit = top * (0.98f / 14.f);
    uint8_t* const group = to + (size_t)blockIdx.x * COARSE_GROUP;
    uint32_t* const mine = reinterpret_cast<uint32_t*>(group + wave * COARSE_WAVE + lane * 16);
    uint32_t scales[4] = {};
    float all = 0.f;
    for (uint32_t g = 0; g < 32; ++g) {
        get(g);
        uint32_t best = 0;
        float least = FLT_MAX;
        for (uint32_t c = 0; c < 16; ++c) {
            const float s = scale_of(c) * unit;
            float e = 0.f;
            for (float x : v) { const float a = fabsf(x), o = a - s * (a > s ? 1.5f : 0.5f); e += o * o; }
            if (e < least) { least = e; best = c; }
        }
        const float s = scale_of(best) * unit;
        uint32_t word = 0;
        for (uint32_t c = 0; c < 16; ++c) { const bool big = fabsf(v[c]) > s; word |= (v[c] < 0.f ? big ? 2u : 3u : big ? 1u : 0u) << (8 * (c & 3) + 2 * (c >> 2)); }
        all += least;
        scales[g >> 3] |= best << (4 * (g & 7));
        mine[(g >> 2) * 128 + (g & 3)] = word;
    }
    for (uint32_t i = 0; i < 4; ++i) mine[8 * 128 + i] = scales[i];
    lost[wave][lane] = all;
    __syncthreads();
    if (wave & 3) return;
    all = 0.f;
    for (uint32_t i = 0; i < 4; ++i) all += lost[wave + i][lane];
    const float sigma = sqrtf(all / 2048.f), largest = wave_max(sigma);
    reinterpret_cast<float*>(group + 8 * COARSE_WAVE)[(wave >> 2) * 32 + lane] = unit / 64.f;  // the values are taken 64 times too large
    if (there) error[row] = sigma;
    if (lane == 0 && there) most[row >> 5] = largest;
#endif
}

// The first look. One group = 64 rows. high [t][rows]: what the copy gives; best [t][groups of 32][2]: the largest of each 32 and its row, once the rest is there.
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_sieve(const uint8_t* w, Mixed in, uint32_t rows, float* high, uint32_t* best, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[T][8][32];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), group = blockIdx.x * (uint32_t)COARSE_GROUP, mine = group + wave * (uint32_t)COARSE_WAVE + lane * 16;
    Wait wait(stop, 0x1D0000 + (blockIdx.x & 255));
    my_turn(wait, turn, wave);
    u32x4 m[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) m[i] = weight<u32x4>(w, mine, i * 512);
    const float step = as_f(weight<uint32_t>(w, group + 8 * (uint32_t)COARSE_WAVE + ((wave & 1) * 32 + lane) * 4));
    loaded(wait, turn, wave);
    watch(wait, in.s + (T - 1) * 64 + 63, wave);
    constexpr int HELD = T > 4 ? 4 : T;  // the inputs of so many tokens have room in the registers
    #pragma unroll 1
    for (int first = 0; first < T; first += HELD) {
        const uint8_t* const x0 = in.x + first * 2048 + (wave & 3) * 512;
        const uint32_t* const s0 = in.s + first * 64 + (wave & 3) * 16;
        Slice x; Spare ahead[2 * HELD];
        for (;;) {
            bool late = false;
            #pragma unroll
            for (int i = 1; i < 2 * HELD; ++i) ahead[i] = spare(x0 + (i >> 1) * 2048 + (i & 1) * 256, s0 + (i >> 1) * 64 + (i & 1) * 8, lane);
            __asm__ volatile(Q4R_LOAD_SLICE("5", "6") "s_waitcnt lgkmcnt(0)" : "=&s"(x.a), "=&s"(x.b), "=&s"(x.c), "=&s"(x.d), "=&s"(x.s) : "s"(x0), "s"(s0) : "memory");
            #pragma unroll
            for (int i = 1; i < 2 * HELD; ++i) late |= missing(ahead[i]);
            const bool rest = !any_lane(late);
            if ((arrived(x) && rest) || wait.over()) break;
        }
        wait.seen();
        #pragma unroll 1
        for (int t = 0; t < HELD; ++t) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) anew(m[i]);
            float y = 0.f;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                if (b == 1) move_in(x, ahead[1]);
                else if (t > 0) move_in(x, ahead[0]);
                #pragma unroll
                for (int g = 0; g < 16; ++g) {
                    const uint32_t c = m[b * 4 + (g >> 2)][g & 3];
                    int a = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) a = dot4((c << (6 - 2 * k) & 0xC0C0C0C0u) | 0x20202020u, word(x, g * 4 + k), a);  // 64 n + 32
                    y = fmaf((float)a * as_f(x.s[g >> 1]), scale_of(m[8][b * 2 + (g >> 3)] >> (4 * (g & 7)) & 15u), y);
                }
            }
            part[first + t][wave][lane] = y;
            #pragma unroll
            for (int i = 0; i + 2 < 2 * HELD; ++i) ahead[i] = ahead[i + 2];
        }
    }
    meet();
    const uint32_t half = blockIdx.x * 2 + (wave & 1), row = half * 32 + lane;
    if (half * 32 >= rows) return;
    #pragma unroll 1
    for (uint32_t t = wave >> 1; t < T; t += 4) {
        float y = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) y += part[t][(wave & 1) * 4 + i][lane];
        y = row < rows ? y * step : -__builtin_inff();
        if (row < rows) putf(high + (size_t)t * rows + row, y);
        written();
        const float top = wave_max(y);
        const uint32_t who = __builtin_ctz(__builtin_amdgcn_ballot_w32(y == top) | 0x80000000u);
        if (lane == 0) put<u32x2>(best + (t * ((rows + 31) >> 5) + half) * 2, u32x2{as_u(top), half * 32 + who});
    }
#endif
}

#if Q4R_CARD
// The last tokens of the text, for the penalties: the one at the place pos in lane 0, those before it in the next lanes
struct Told { uint32_t a, b; };
Q4R_FN Told told_before(const uint32_t* said, int pos, int last_n, uint32_t lane) {
    Told o{fresh(said + ((pos - (int)lane) & (SAID - 1))), fresh(said + ((pos - 32 - (int)lane) & (SAID - 1)))};
    o.a = (int)lane < last_n ? o.a : EMPTY; o.b = (int)lane + 32 < last_n ? o.b : EMPTY;
    return o;
}
Q4R_FN float lowered(float y, uint32_t token, const Told& told, const Draw& how) {  // the logit of a token behind the penalties
    uint32_t n = 0;
    #pragma unroll 1
    for (int i = 0; i < how.last_n; ++i) { const uint32_t half = i < 32 ? told.a : told.b; n += token == from_lane(half, i & 31); }
    const float z = (y <= 0.f ? y * how.repeat : y / how.repeat) - fmaf((float)n, how.freq, how.present);
    return n ? z : y;
}
// The place of (v, row) among n others {value, row}: the largest first, among equal ones the first row
template <int N> Q4R_FN int place_of(const u32x2 (&all)[N], int n, float v, uint32_t row) {
    int r = 0;
    #pragma unroll 1
    for (int i = 0; i < n; i += 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { const u32x2 o = all[i + j]; r += i + j < n && (as_f(o.x) > v || (as_f(o.x) == v && o.y < row)); }
    }
    return r;
}
Q4R_FN int place_here(float v, uint32_t row) {  // the same among those of its wave
    int r = 0;
    #pragma unroll 1
    for (int i = 0; i < 32; ++i) { const float o = as_f(from_lane(as_u(v), i)); const uint32_t q = from_lane(row, i); r += o > v || (o == v && q < row); }
    return r;
}
// One number in [0, 1) for a seed and a place in the text: Philox 4x32-10, as in the engine
Q4R_FN float chance(uint64_t seed, uint64_t counter) {
    uint32_t a = (uint32_t)counter, b = (uint32_t)(counter >> 32), c = (uint32_t)seed, d = (uint32_t)(seed >> 32);
    #pragma unroll
    for (uint32_t i = 0; i < 10; ++i) {
        const uint64_t x = (uint64_t)0x9E3779B9u * a, y = (uint64_t)0xBB67AE85u * c;
        a = (uint32_t)(y >> 32) ^ b ^ i; b = (uint32_t)y; c = (uint32_t)(x >> 32) ^ d; d = (uint32_t)x;
    }
    return (float)(a >> 8) * (1.f / 16777216.f);
}
// Which of the k largest logits is drawn: value [k] in their order, two to a lane. The tail of the engine's chain (sampled_tail_warp): the same doubles in the same order, so that both draw the same one.
Q4R_FN int drawn(const float (&value)[MOST_DRAWN], int k, const Draw& how, int pos, uint32_t lane) {
    const float v[2] = {value[lane], value[lane + 32]}, top = as_f(from_lane(as_u(v[0]), 0)), inv_t = 1.f / how.temperature;
    double p[2];
    auto one_by_one = [&](int n, auto f) {
        #pragma unroll 1
        for (int i = 0; i < n; ++i) {
            const uint64_t b = __builtin_bit_cast(uint64_t, i < 32 ? p[0] : p[1]);
            if (f(i, __builtin_bit_cast(double, (uint64_t)from_lane((uint32_t)(b >> 32), i & 31) << 32 | from_lane((uint32_t)b, i & 31)))) break;
        }
    };
    auto shares = [&](float scale, float from, int n) {  // exp(value - from) over their sum
        #pragma unroll
        for (int j = 0; j < 2; ++j) p[j] = exp((double)(v[j] * scale) - (double)from);
        double sum = 0.;
        one_by_one(n, [&](int, double x) { sum += x; return false; });
        #pragma unroll
        for (int j = 0; j < 2; ++j) p[j] = p[j] / sum;
    };
    int n = k;
    if (how.top_p < 1.f) {
        shares(1.f, top, k);
        double all = 0.;
        one_by_one(k, [&](int i, double x) { all += x; if (!(all >= (double)how.top_p)) return false; n = i + 1; return true; });
        n = n < how.min_keep ? min(how.min_keep, k) : n;
    }
    if (how.min_p > 0.f) {
        const float least = top + logf(how.min_p);
        n = min(n, __builtin_popcount(__builtin_amdgcn_ballot_w32((int)lane < k && !(v[0] < least))) + __builtin_popcount(__builtin_amdgcn_ballot_w32((int)lane + 32 < k && !(v[1] < least))));
    }
    shares(inv_t, top * inv_t, n);
    int which = n > 0 ? n - 1 : 0;
    const float u = chance(how.seed, (uint64_t)(int64_t)pos);
    double all = 0.;
    one_by_one(n, [&](int i, double x) { all += x; if (!((double)u < all)) return false; which = i; return true; });
    return which;
}
#endif

// The best rows so far get their exact logit: of the groups of 32, each lane has one in 256 and each wave takes the best of its own, 32 * rounds rows in all. One group per token.
// bar [t][4]: {what at least k rows reach behind the penalties; MARGIN times the norm of the input; the largest one's row; 0}. kept: a copy of the input, for whoever wants all the logits later.
// GUESS: the head of the drafter. Its guess need not be exact: it is chosen among these rows at once. It wants what the next step will draw behind the same token: the same number, the same penalties;
// and it says what it guessed for the passes behind it. names: the tokens its rows are.
template <bool GUESS>
__global__ void __launch_bounds__(256) k_first(const uint8_t* w, uint32_t rows, const uint32_t* names, Mixed in, bool exact, const float* high, const uint32_t* best, int rounds, Draw how, uint32_t* said,
                                               const Step* step, uint32_t tag, uint32_t* bar, Mixed kept, uint32_t* then, uint32_t* host, uint32_t* stop) {
#if Q4R_CARD
    __shared__ u32x2 all[128];
    __shared__ float part[2][8][32], value[MOST_DRAWN];
    __shared__ uint32_t id[MOST_DRAWN];
    const uint32_t me = threadIdx.x, lane = me & 31, wave = same(me >> 5), t = blockIdx.x, blocks = (rows + 31) >> 5;
    const int n = rounds * 32, k = how.top_k > 1 ? how.top_k : 1;
    Wait wait(stop, 0x1E0000 + t);
    int pos = 0;
    if (how.top_k > 0) { wait_tag(wait, &step->tag, tag); pos = (int)poll32(&step->pos) + (GUESS ? 1 : (int)t); }  // the place of the token behind which one is drawn; a pass of the drafter stands one before it
    if (me == 0) { value[0] = -__builtin_inff(); id[0] = 0; }
    if (me < 128) all[me] = u32x2{as_u(-__builtin_inff()), 0u};  // logits that are not numbers leave them so
    watch(wait, in.s + t * 64 + 63, wave);
    Spare q;
    for (;;) { q = spare(in.x + t * 2048 + wave * 256, in.s + t * 64 + wave * 8, lane); if (!any_lane(missing(q)) || wait.over()) break; }
    Slice x;
    move_in(x, q);
    float norm = 0.f;
    if constexpr (!GUESS) {
        uint8_t* const to = kept.x + t * 2048 + wave * 256 + lane * 4;
        put<uint32_t>(to, q.a); put<uint32_t>(to + 128, q.b);
        if (lane < 8) put<uint32_t>(kept.s + t * 64 + wave * 8 + lane, q.s);
        uint32_t a = (uint32_t)dot4(q.a, q.a, 0), b = (uint32_t)dot4(q.b, q.b, 0);
        a += swap_xor<1>(a); a += swap_xor<2>(a); a += swap_xor<4>(a); b += swap_xor<1>(b); b += swap_xor<2>(b); b += swap_xor<4>(b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { const uint32_t half = i < 4 ? a : b; const float s = as_f(x.s[i]); norm = fmaf((float)(int)from_lane(half, (i & 3) * 8), s * s, norm); }
        if (lane == 0) part[0][wave][0] = norm;
        meet();
        norm = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) norm += part[0][i][0];
        norm = sqrtf(norm);
    }
    const uint32_t* const tip = best + (size_t)t * blocks * 2;
    watch(wait, tip + (blocks - 1) * 2, wave);
    uint64_t v[MOST_GROUPS / 256];
    for (;;) {
        uint32_t m = 0;
        #pragma unroll
        for (uint32_t i = 0; i < MOST_GROUPS / 256; ++i) v[i] = fresh64(tip + min(me + 256 * i, blocks - 1) * 2);
        #pragma unroll
        for (uint32_t i = 0; i < MOST_GROUPS / 256; ++i) { m = max(m, (uint32_t)v[i]); m = max(m, (uint32_t)(v[i] >> 32)); }
        if (!any_lane(m == EMPTY) || wait.over()) break;
    }
    wait.seen();
    float top = -__builtin_inff();
    uint32_t row = 0;
    #pragma unroll
    for (uint32_t i = 0; i < MOST_GROUPS / 256; ++i) { const bool more = me + 256 * i < blocks && as_f((uint32_t)v[i]) > top; top = more ? as_f((uint32_t)v[i]) : top; row = more ? (uint32_t)(v[i] >> 32) : row; }
    int at = place_here(top, row);
    if (at < (GUESS ? 4 : 4 * rounds)) all[wave + 8 * at] = u32x2{as_u(top), row};
    meet();
    if constexpr (GUESS) {  // all the rows of the four groups of each wave, and the best ones of those
        float y[4]; uint32_t r[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { r[j] = (all[wave + 8 * j].y & ~31u) + lane; y[j] = as_f(fresh(high + min(r[j], rows - 1))); y[j] = r[j] < rows ? y[j] : -__builtin_inff(); }
        #pragma unroll 1
        for (int i = 0; i < 4 * rounds; ++i) {
            const float m = wave_max(fmaxf(fmaxf(y[0], y[1]), fmaxf(y[2], y[3])));
            uint32_t who = 0xFFFFFFFFu;
            #pragma unroll
            for (int j = 0; j < 4; ++j) who = y[j] == m ? min(who, r[j]) : who;
            who = min(who, swap_xor<1>(who)); who = min(who, swap_xor<2>(who)); who = min(who, swap_xor<4>(who)); who = min(who, swap_xor<8>(who)); who = min(who, swap16(who));
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[j] = r[j] == who ? -__builtin_inff() : y[j];
            if (lane == 0) all[wave + 8 * i] = u32x2{as_u(m), min(who, rows - 1)};
        }
        meet();
    }
    if (!exact) {
        #pragma unroll 1
        for (int r = 0; r < rounds; r += 2) {  // two at a time: their loads travel together
            const bool two = r + 1 < rounds;
            Rows m[2];
            load_rows(m[0], w, all[r * 32 + lane].y, wave);
            if (two) load_rows(m[1], w, all[r * 32 + 32 + lane].y, wave);
            #pragma unroll
            for (int j = 0; j < 2; ++j) if (j == 0 || two) { align_rows(m[j], wave); part[j][wave][lane] = rows_dot(m[j], x); }
            meet();
            if (wave < 2) {
                float y = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) y += part[wave][i][lane];
                if (wave == 0 || two) all[(r + wave) * 32 + lane].x = as_u(y);
            }
            meet();
        }
    }
    if ((int)me < n) {  // whole waves
        float y = as_f(all[me].x);
        row = all[me].y;
        if (how.last_n > 0) { y = lowered(y, GUESS ? fresh(names + row) : row, told_before(said, pos, how.last_n, lane), how); all[me].x = as_u(y); }
        top = y;
    }
    meet();
    at = (int)me < n ? place_of(all, n, top, row) : n;
    if (GUESS ? at < k : at == 0 || at == k - 1) {
        if (GUESS || at == k - 1) value[GUESS ? at : 0] = top;
        if (GUESS || at == 0) id[at] = row;
    }
    meet();
    if (wave != 0) return;
    if constexpr (GUESS) {
        const int which = k > 1 ? drawn(value, min(k, n), how, pos, lane) : 0;
        if (lane != 0 || wait.lost()) return;
        const bool none = !(value[0] > -__builtin_inff());
        const uint32_t pick = none ? 0u : fresh(names + id[which]);
        if (how.top_k > 0) { put<uint32_t>(said + ((pos + 1) & (SAID - 1)), pick); written(); }
        put<uint32_t>(then, pick);
        put<uint32_t>(host, none ? NO_NUMBER : pick);
    } else if (lane == 0) put<u32x4>(bar + t * 4, u32x4{as_u(value[0]), as_u(exact ? 0.f : MARGIN * norm), id[0], 0u});
#endif
}

// The rows that may still reach the bar get their exact logit; those that do are noted in found [t][FOUND][2] as they come: {logit behind the penalties, row}.
// A group looks at 256 groups of 32 rows of one token. near == nullptr: it works out what it finds there by itself, when few rows are expected. Otherwise the groups list them in near [t][rows] and share them
// out: the common words are side by side, a single group would have half of the rows. Those of a token wait for each other, so they stand side by side in the launch: the card has to hold no more than them.
// counts [t][4], each less one (they start as EMPTY): the groups that have looked, the rows in near, the groups that are done, the rows noted.
__global__ void __launch_bounds__(256) k_rest(const uint8_t* w, uint32_t rows, Sieve s, Mixed in, const float* high, const uint32_t* best, const uint32_t* bar, int tokens, Draw how, const uint32_t* said, const Step* step,
                                              uint32_t* near, uint32_t* found, uint32_t* counts, uint32_t* stop) {
#if Q4R_CARD
    __shared__ uint16_t list[8192];
    __shared__ uint32_t near_by[256], room[8];
    __shared__ float part[8][32];
    const uint32_t me = threadIdx.x, lane = me & 31, wave = same(me >> 5), parts = gridDim.x / tokens, t = blockIdx.x / parts, p = blockIdx.x % parts, block = p * 256 + me, blocks = (rows + 31) >> 5;
    const bool there = block < blocks, exact = s.coarse == nullptr;
    const uint32_t* const tip = best + (size_t)t * blocks * 2, *const line_at = bar + t * 4;
    const float* const mine = high + (size_t)t * rows;
    Wait wait(stop, 0x1F0000 + (blockIdx.x & 255));
    watch(wait, tip + (blocks - 1) * 2, wave);
    Slice x;
    if (!exact) wait_slice(wait, in.x + t * 2048 + wave * 256, in.s + t * 64 + wave * 8, x);
    const float slack = exact ? 0.f : *in_mem<float>(s.most + (there ? block : 0u));
    const void* const one[1] = {tip + (there ? block : 0u) * 2};
    uint32_t top[1];
    wait_lanes<1>(wait, one, top);
    watch(wait, line_at, wave);
    u32x4 b;
    do b = poll128(line_at); while ((b.x == EMPTY || b.y == EMPTY || b.z == EMPTY || b.w == EMPTY) && !wait.over());
    wait.seen();
    const float line = as_f(b.x), reach = as_f(b.y);
    // one of the group says a number to all the others
    auto tell = [&](bool who, uint32_t v) { meet(); if (who) room[0] = v; meet(); v = same(room[0]); meet(); return v; };
    const bool may = there && as_f(top[0]) + reach * slack >= line;
    const uint32_t before = group_before(may, lane, wave, room);
    if (may) near_by[before] = block;
    const uint32_t total = tell(me == 255, before + may);
    uint32_t n = 0;
    #pragma unroll 1
    for (uint32_t first = 0; first < total; first += 64) {  // eight of them a wave, a row a lane
        uint32_t row[8], c = 0; bool keep[8]; float y[8], e[8];
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t i = first + wave + 8 * j;
            row[j] = i < total ? near_by[i] * 32 + lane : rows;
            const uint32_t at = min(row[j], rows - 1);
            y[j] = as_f(fresh(mine + at)); e[j] = exact ? 0.f : *in_mem<float>(s.error + at);
        }
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) { keep[j] = row[j] < rows && y[j] + reach * e[j] >= line; c += keep[j]; }
        uint32_t at = n + group_before(c, lane, wave, room);
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) if (keep[j]) list[at++] = (uint16_t)(row[j] - p * 8192);
        n = tell(me == 255, at);
    }
    if (near) {
        uint32_t* const all = near + (size_t)t * rows;
        if (n != 0) {
            const uint32_t from = tell(me == 0, me == 0 ? __hip_atomic_fetch_add(in_mem<uint32_t>(counts + t * 4 + 1), n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u : 0u);
            #pragma unroll 1
            for (uint32_t i = me; any_lane(i < n); i += 256) if (i < n) put<uint32_t>(all + from + i, p * 8192 + list[i]);
            written();
            meet();
        }
        if (me == 0) count(counts + t * 4, 1u);
        if (wave == 0) while (poll32(counts + t * 4) != EMPTY + parts && !wait.over()) {}
        meet();
        n = poll32(counts + t * 4 + 1) + 1u;
    }
    Told told{};
    if (how.last_n > 0) told = told_before(said, (int)poll32(&step->pos) + (int)t, how.last_n, lane);  // whoever wrote the bar has waited for it
    #pragma unroll 1
    for (uint32_t c = near ? p : 0u; c * 32 < n; c += near ? parts : 1u) {
        const bool mine_too = c * 32 + lane < n;
        const uint32_t i = c * 32 + (mine_too ? lane : 0u);
        uint32_t row;
        if (near) row = min(fresh(near + (size_t)t * rows + i), rows - 1); else row = p * 8192 + list[i];
        float y = 0.f;
        if (exact) y = as_f(fresh(mine + row));
        else {
            Rows m;
            load_rows(m, w, row, wave);
            align_rows(m, wave);
            part[wave][lane] = rows_dot(m, x);
            meet();
            #pragma unroll
            for (int j = 0; j < 8; ++j) y += part[j][lane];
        }
        if (wave == 0) {
            if (how.last_n > 0) y = lowered(y, row, told, how);
            const uint32_t over = __builtin_amdgcn_ballot_w32(mine_too && y >= line);
            if (over != 0) {
                uint32_t at = 0;
                if (lane == 0) at = __hip_atomic_fetch_add(in_mem<uint32_t>(counts + t * 4 + 3), (uint32_t)__builtin_popcount(over), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                at = from_lane(at, 0) + __builtin_popcount(over & ((1u << lane) - 1u));
                if ((over >> lane & 1u) && at < (uint32_t)FOUND) put<u32x2>(found + (t * FOUND + at) * 2, u32x2{as_u(y), row});
            }
        }
        meet();
    }
    if (wave == 0) { written(); if (lane == 0) count(counts + t * 4 + 2, 1u); }
#endif
}

// The token behind each place of the step, among the rows that reach the bar: the largest one, or one drawn among the k largest. Goes to whoever waits on the card (`then`) and to the host.
// One group per token; groups: those of k_rest for each.
__global__ void __launch_bounds__(256) k_pick(const uint32_t* found, const uint32_t* counts, int groups, const uint32_t* bar, Draw how, const Step* step, uint32_t* then, uint32_t* host, uint32_t* stop) {
#if Q4R_CARD
    __shared__ u32x2 all[FOUND];
    __shared__ float value[MOST_DRAWN];
    __shared__ uint32_t id[MOST_DRAWN];
    const uint32_t me = threadIdx.x, lane = me & 31, wave = same(me >> 5), t = blockIdx.x;
    const int k = how.top_k > 1 ? how.top_k : 1;
    Wait wait(stop, 0x200000 + t);
    if (wave == 0) { while (poll32(counts + t * 4 + 2) != EMPTY + (uint32_t)groups && !wait.over()) {} wait.seen(); }
    meet();
    const uint32_t n = poll32(counts + t * 4 + 3) + 1u;
    if (n <= (uint32_t)FOUND) {
        #pragma unroll 1
        for (uint32_t i = me; any_lane(i < n); i += 256) if (i < n) { const uint64_t e = fresh64(found + (t * FOUND + i) * 2); all[i] = u32x2{(uint32_t)e, (uint32_t)(e >> 32)}; }
        meet();
        #pragma unroll 1
        for (uint32_t i = me; any_lane(i < n); i += 256) if (i < n) { const u32x2 e = all[i]; const int at = place_of(all, (int)n, as_f(e.x), e.y); if (at < k) { value[at] = as_f(e.x); id[at] = e.y; } }
    }
    meet();
    if (wave != 0) return;
    const int which = k > 1 && n >= 2 && n <= (uint32_t)FOUND ? drawn(value, min(k, (int)n), how, (int)poll32(&step->pos) + (int)t, lane) : 0;
    if (lane != 0 || wait.lost()) return;
    const u32x4 b = poll128(bar + t * 4);
    const bool none = !(as_f(b.x) > -__builtin_inff());
    // None of them reaches the bar when their own errors are past the margin, and there is no room for all of them when thousands of logits are equal: then the largest one that k_first saw
    const uint32_t pick = none ? 0u : n == 0 || n > (uint32_t)FOUND ? b.z : id[which];
    put<uint32_t>(then + t, pick);
    put<uint32_t>(host + t, none ? NO_NUMBER : pick);
#endif
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
