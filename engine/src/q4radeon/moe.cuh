// moe.cuh - the experts: each group picks the eight best of the router by itself, reads the experts where they are, and the last stage writes the residual streams.
#pragma once
#include "hyper.cuh"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {  // each compilation unit has its own kernels

// Four 4-bit codes of IQ4 to four int8. V_PERM_B32 picks among eight bytes; a selector of 8 to 15 gives 0x00, 0xFF or a sign. One instruction answers for the codes 0 to 7, one for 8 to 15
// (selector ^ 8), and each entry is stored XORed with what the other one gives for that code.
struct Tab16 { uint32_t a0, a1, b0, b1; };
constexpr Tab16 tab16(const int (&v)[16]) {
    uint32_t A[8] = {}, B[8] = {};
    for (int i = 7; i >= 0; --i) {
        const uint32_t ka = i > 4 ? 0xFFu : i == 4 ? 0u : (A[2 * i + 1] & 0x80u) ? 0xFFu : 0u, kb = i > 4 ? 0xFFu : i == 4 ? 0u : (B[2 * i + 1] & 0x80u) ? 0xFFu : 0u;
        A[i] = ((uint32_t)v[i] & 0xFFu) ^ kb;
        B[i] = ((uint32_t)v[8 + i] & 0xFFu) ^ ka;
    }
    return {A[0] | A[1] << 8 | A[2] << 16 | A[3] << 24, A[4] | A[5] << 8 | A[6] << 16 | A[7] << 24, B[0] | B[1] << 8 | B[2] << 16 | B[3] << 24, B[4] | B[5] << 8 | B[6] << 16 | B[7] << 24};
}
constexpr int IQ4_LEVELS[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr Tab16 IQ4 = tab16(IQ4_LEVELS);

#if Q4R_CARD
Q4R_FN uint32_t iq4_bytes(uint32_t n) { return __builtin_amdgcn_perm(IQ4.a1, IQ4.a0, n) ^ __builtin_amdgcn_perm(IQ4.b1, IQ4.b0, n ^ 0x08080808u); }

// The tokens of a step that want the same expert: 512 bytes of the input of each, four words per lane, and the 16 scales, twice. The expert is read once and its weights are made once.
template <int T> struct Inputs { u32x4 q[T]; uint32_t s[T]; int n; };
template <int T> Q4R_FN void load_inputs(Inputs<T>& x, const Mixed& in, uint32_t want, uint32_t q, uint32_t lane) {  // want: one bit per pair, the first x.n of them
#define Q4R_INPUT(a, b, c, d) "global_load_b128 %" a ", %[w], %" c " glc dlc\n global_load_b32 %" b ", %[s], %" d " glc dlc\n"
    const uint8_t* p[T]; const uint32_t* s[T];
    #pragma unroll
    for (int u = 0; u < T; ++u) {
        const uint32_t t = ((uint32_t)__builtin_ctz(want) >> 3) & 3u;
        p[u] = in.x + t * 2048 + q * 512; s[u] = in.s + t * 64 + q * 16;
        if (u + 1 < x.n) want &= want - 1;  // the last one again rather than nobody
    }
    const uint32_t w = lane * 16, at = (lane & 15) * 4;
    if constexpr (T == 1) __asm__ volatile(Q4R_INPUT("0", "1", "2", "3") "s_waitcnt vmcnt(0)" : "=&v"(x.q[0]), "=&v"(x.s[0]) : "s"(p[0]), "s"(s[0]), [w] "v"(w), [s] "v"(at) : "memory");
    else if constexpr (T == 2) __asm__ volatile(Q4R_INPUT("0", "1", "4", "5") Q4R_INPUT("2", "3", "6", "7") "s_waitcnt vmcnt(0)" : "=&v"(x.q[0]), "=&v"(x.s[0]), "=&v"(x.q[1]), "=&v"(x.s[1])
                                                : "s"(p[0]), "s"(s[0]), "s"(p[1]), "s"(s[1]), [w] "v"(w), [s] "v"(at) : "memory");
    else if constexpr (T == 3) __asm__ volatile(Q4R_INPUT("0", "1", "6", "7") Q4R_INPUT("2", "3", "8", "9") Q4R_INPUT("4", "5", "10", "11") "s_waitcnt vmcnt(0)"
                                                : "=&v"(x.q[0]), "=&v"(x.s[0]), "=&v"(x.q[1]), "=&v"(x.s[1]), "=&v"(x.q[2]), "=&v"(x.s[2])
                                                : "s"(p[0]), "s"(s[0]), "s"(p[1]), "s"(s[1]), "s"(p[2]), "s"(s[2]), [w] "v"(w), [s] "v"(at) : "memory");
    else __asm__ volatile(Q4R_INPUT("0", "1", "8", "9") Q4R_INPUT("2", "3", "10", "11") Q4R_INPUT("4", "5", "12", "13") Q4R_INPUT("6", "7", "14", "15") "s_waitcnt vmcnt(0)"
                          : "=&v"(x.q[0]), "=&v"(x.s[0]), "=&v"(x.q[1]), "=&v"(x.s[1]), "=&v"(x.q[2]), "=&v"(x.s[2]), "=&v"(x.q[3]), "=&v"(x.s[3])
                          : "s"(p[0]), "s"(s[0]), "s"(p[1]), "s"(s[1]), "s"(p[2]), "s"(s[2]), "s"(p[3]), "s"(s[3]), [w] "v"(w), [s] "v"(at) : "memory");
#undef Q4R_INPUT
}
template <int T> Q4R_FN bool missing(const Inputs<T>& x) {  // in this lane
    bool late = false;
    #pragma unroll
    for (int u = 0; u < T; ++u) late |= x.q[u].x == EMPTY8 || x.q[u].y == EMPTY8 || x.q[u].z == EMPTY8 || x.q[u].w == EMPTY8 || (int)x.s[u] < 0;
    return late;
}
// 32 columns of a row, block b of the 16 of a wave: w as int8, their scale; added to the sum of each token
template <int T> Q4R_FN void add_block(const uint32_t (&w)[8], float scale, int b, const Inputs<T>& x, float (&y)[T]) {
    #pragma unroll
    for (int u = 0; u < T; ++u) {
        if (u > 0 && u >= x.n) break;
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s = dot4(w[k], from_lane(x.q[u][k & 3], b * 2 + (k >> 2)), s);
        y[u] = fmaf((float)s, scale * as_f(from_lane(x.s[u], b)), y[u]);
    }
}
// Two blocks at a time through the same instructions, and what waits moves forward: written out for the sixteen blocks the code would take longer to come than to run.
// 512 columns of an IQ4_XS row: twice {fp16 d, 8 x 2 high bits, 8 x 4 low bits, 4-bit codes}, 34 words
template <int T> Q4R_FN void iq4_rows(const uint32_t (&m)[68], const Inputs<T>& x, float (&all)[T]) {
    uint32_t n[2][34];
    #pragma unroll
    for (int i = 0; i < 34; ++i) { n[0][i] = m[i]; n[1][i] = m[34 + i]; }
    #pragma unroll
    for (int u = 0; u < T; ++u) all[u] = 0.f;
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        float y[T];
        #pragma unroll
        for (int u = 0; u < T; ++u) y[u] = 0.f;
        uint32_t hi = n[0][0] >> 16, lo = n[0][1];
        #pragma unroll 1
        for (int b = 0; b < 8; b += 2) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t w[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) { const uint32_t q = n[0][2 + 4 * j + k]; w[k] = iq4_bytes(q & 0x0F0F0F0Fu); w[4 + k] = iq4_bytes((q >> 4) & 0x0F0F0F0Fu); }
                add_block<T>(w, (float)((int)(((lo >> (4 * j)) & 15u) | (((hi >> (2 * j)) & 3u) << 4)) - 32), h * 8 + b + j, x, y);
            }
            #pragma unroll
            for (int i = 2; i < 26; ++i) n[0][i] = n[0][i + 8];
            lo >>= 8; hi >>= 4;
        }
        #pragma unroll
        for (int u = 0; u < T; ++u) all[u] += y[u] * half_lo(n[0][0]);
        #pragma unroll
        for (int i = 0; i < 34; ++i) n[0][i] = n[1][i];
    }
}
// 512 columns of an IQ3_S row: twice {fp16 d, 64 indices, 64 high bits, 256 signs, 8 x 4-bit scales}, 110 bytes. In the LDS: grid, the 512 codewords; signs, for each byte of signs, 0xFE where a weight is
// negative: the magnitudes are odd, -g = g ^ 0xFE.
Q4R_FN uint32_t sign_bytes(uint32_t four) { return ((four * 0x00204081u) & 0x01010101u) * 0xFEu; }
template <int T> Q4R_FN void iq3_rows(const uint32_t (&m)[55], const Inputs<T>& x, const uint32_t* grid, const u32x2* signs, float (&all)[T]) {
    const uint32_t d = (m[0] & 0xFFFFu) | (m[27] & 0xFFFF0000u);
    uint32_t n[2][27];  // from a whole word on: 16 of indices, 2 of high bits, 8 of signs, the scales
    #pragma unroll
    for (int i = 0; i < 27; ++i) { n[0][i] = __builtin_amdgcn_alignbit(m[i + 1], m[i], 16); n[1][i] = m[28 + i]; }
    #pragma unroll
    for (int u = 0; u < T; ++u) all[u] = 0.f;
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        float y[T];
        #pragma unroll
        for (int u = 0; u < T; ++u) y[u] = 0.f;
        #pragma unroll 1
        for (int b = 0; b < 8; b += 2) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t w[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int sh = 8 * (k & 3), up = 10 - k - 8 * j;
                    const uint32_t lo = n[0][2 * j + (k >> 2)], hi = n[0][16];
                    const uint32_t g = ((sh == 0 ? lo << 2 : lo >> (sh - 2)) & 0x3FCu) | ((up >= 0 ? hi << (up & 31) : hi >> (-up & 31)) & 0x400u);
                    w[k] = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(grid) + g);
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t sg = n[0][18 + j], at = (p == 0 ? sg << 3 : sg >> ((8 * p - 3) & 31)) & 0x7F8u;
                    const u32x2 s = *reinterpret_cast<const u32x2*>(reinterpret_cast<const uint8_t*>(signs) + at);
                    w[2 * p] ^= s.x; w[2 * p + 1] ^= s.y;
                }
                add_block<T>(w, (float)(1u + 2u * ((n[0][26] >> (4 * j)) & 15u)), h * 8 + b + j, x, y);
            }
            #pragma unroll
            for (int i = 0; i < 12; ++i) n[0][i] = n[0][i + 4];
            n[0][16] = __builtin_amdgcn_alignbit(n[0][17], n[0][16], 16); n[0][17] >>= 16;
            #pragma unroll
            for (int i = 18; i < 24; ++i) n[0][i] = n[0][i + 2];
            n[0][26] >>= 8;
        }
        #pragma unroll
        for (int u = 0; u < T; ++u) all[u] += y[u] * (h == 0 ? half_lo(d) : half_hi(d));
        #pragma unroll
        for (int i = 0; i < 27; ++i) n[0][i] = n[1][i];
    }
}
// 256 columns of a Q4_K row {fp16 d, fp16 dm, 8 scales and 8 floors of 6 bits, 4-bit codes}: 36 words
template <int W>
Q4R_FN float q4_dot(const uint32_t (&m)[W], int at, const Slice& x) {
    const uint32_t h1 = m[at + 1], h2 = m[at + 2], h3 = m[at + 3];
    const uint32_t sc0 = h1 & 0x3F3F3F3Fu, sc1 = (h3 & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u), mn0 = h2 & 0x3F3F3F3Fu, mn1 = ((h3 >> 4) & 0x0F0F0F0Fu) | ((h2 >> 2) & 0x30303030u);
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int s = 0, all = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = m[at + 4 + (j >> 1) * 8 + k], v = word(x, j * 8 + k);
            s = dot4((j & 1 ? q >> 4 : q) & 0x0F0F0F0Fu, v, s); all = dot4(0x01010101u, v, all);
        }
        const uint32_t sc = ((j < 4 ? sc0 : sc1) >> (8 * (j & 3))) & 0xFFu, mn = ((j < 4 ? mn0 : mn1) >> (8 * (j & 3))) & 0xFFu;
        a = fmaf((float)s, (float)sc * as_f(x.s[j]), a); b = fmaf((float)all, (float)mn * as_f(x.s[j]), b);
    }
    return fmaf(half_lo(m[at]), a, -(half_hi(m[at]) * b));
}
#endif

#if Q4R_CARD
Q4R_FN uint32_t ones(uint32_t v) { return (uint32_t)__builtin_popcount(v); }
Q4R_FN uint32_t below(uint32_t v, uint32_t i) { return ones(v & ((1u << i) - 1u)); }
#endif
constexpr uint32_t READS = 0x10000;

// What the router has chosen, worked out once for all the groups of the experts. Pair 8 t + r: the expert of rank r of token t. Two tokens often want the same one: it is read for both.
// pick: [8 T][2] the experts to read, each one once: {expert | how many there are << 16, bit i: pair i wants it}, then zeros;
//       [8 T][4] the pairs: {expert | its number in that list << 8 | READS for the first pair that wants it, bit i: pair i wants the same, share of the expert, gate of the shared expert}
// done: the counts of the line of the experts (Turn): the places of the experts that are not read are given back here.
template <int T>
__global__ void __launch_bounds__(32 * T) k_route(const uint32_t* routed, uint32_t* pick, uint32_t* done, uint32_t* stop) {
#if Q4R_CARD
    __shared__ uint32_t chosen[8 * T];
    __shared__ float share[8 * T], gates[T];
    const uint32_t lane = threadIdx.x & 31, t = same(threadIdx.x >> 5);
    const uint32_t* const y = routed + t * 576;  // two halves of 288: 256 scores, then the gate
    Wait wait(stop, 0x160000 + t);
    (void)wait32(wait, y + 288 + 256);
    u32x4 a[4]; uint32_t g[2];
    for (;;) {
        __asm__ volatile("global_load_b128 %0, %6, %7 glc dlc\n global_load_b128 %1, %6, %7 offset:16 glc dlc\n global_load_b128 %2, %6, %7 offset:1152 glc dlc\n global_load_b128 %3, %6, %7 offset:1168 glc dlc\n"
                         "s_load_b32 %4, %7, 0x400 glc dlc\n s_load_b32 %5, %7, 0x880 glc dlc\n s_waitcnt vmcnt(0) lgkmcnt(0)"
                         : "=&v"(a[0]), "=&v"(a[1]), "=&v"(a[2]), "=&v"(a[3]), "=&s"(g[0]), "=&s"(g[1]) : "v"(lane * 32), "s"(y) : "memory");
        uint32_t m = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { const uint32_t v = a[i >> 2][i & 3]; m = m > v ? m : v; }
        const bool there = !any_lane(m == EMPTY);
        if ((there && g[0] != EMPTY && g[1] != EMPTY) || wait.over()) break;
    }
    wait.seen();
    float v[8], top = 0.f, sum = 0.f, part = 0.f; uint32_t id = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = as_f(a[i >> 2][i & 3]) + as_f(a[2 + (i >> 2)][i & 3]);
    #pragma unroll 1
    for (uint32_t r = 0; r < CHOSEN; ++r) {  // the best one that is left, the first if several are equal
        float m = v[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) m = fmaxf(m, v[i]);
        const float best = as_f(same(as_u(wave_max(m))));
        const int who = __builtin_ctz(__builtin_amdgcn_ballot_w32(m == best));
        uint32_t k = 7;
        #pragma unroll
        for (int i = 6; i >= 0; --i) k = v[i] == best ? (uint32_t)i : k;
        k = from_lane(k, who);
        if (r == 0) top = best;
        const float e = fast_exp(best - top);
        sum += e;
        part = lane == r ? e : part; id = lane == r ? (uint32_t)who * 8 + k : id;
        const bool mine = (int)lane == who;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = mine && k == (uint32_t)i ? -__builtin_inff() : v[i];
    }
    if (lane < CHOSEN) { chosen[t * 8 + lane] = id; share[t * 8 + lane] = part / sum; }
    if (lane == 0) gates[t] = sigmoid(as_f(g[0]) + as_f(g[1]));
    meet();
    if (t != 0) return;  // one wave puts the tokens together, a pair per lane
    constexpr uint32_t PAIRS = 8 * T;
    id = lane < PAIRS ? chosen[lane] : EMPTY;
    uint32_t want = 0;
    #pragma unroll 1
    for (uint32_t i = 0; i < PAIRS; ++i) want |= (uint32_t)(id == from_lane(id, i)) << i;
    const uint32_t first = (uint32_t)__builtin_ctz(want | 0x80000000u);
    const bool reads = first == lane && lane < PAIRS;
    const uint32_t f = __builtin_amdgcn_ballot_w32(reads), n = ones(f), number = below(f, first), at = reads ? number : n + lane - below(f, lane);
    if (lane < PAIRS) {
        put<u32x4>(pick + 2 * PAIRS + lane * 4, u32x4{id | number << 8 | (reads ? READS : 0u), want, as_u(share[lane]), as_u(gates[lane >> 3])});
        put<u32x2>(pick + at * 2, reads ? u32x2{id | n << 16, want} : u32x2{0u, 0u});
    }
    if (lane == 0 && n < PAIRS) { const uint32_t none = (PAIRS - n) * 192; count(done + 1, none); count(done + 2, none); count(done + 3, none); }
#endif
}

// silu(gate) . up of one expert, quantized, for every token that wants it. One group = 32 hidden units of the expert number `blockIdx.x / 16` of k_route's list. Wave = 16 units (their row of each matrix) x
// 512 columns.
template <int CODE, int T>
__global__ void __launch_bounds__(256) k_expert_up(const uint8_t* experts, uint32_t stride, const uint32_t* pick, Mixed in, Hidden out, const uint32_t* codewords, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    constexpr int ROW = CODE == CODE_IQ3_S ? 880 : CODE == CODE_Q4_K ? 1152 : 1088, PART = ROW / 4, WORDS = PART / 4;
    constexpr bool THREE = CODE == CODE_IQ3_S;
    __shared__ uint32_t grid[THREE ? 512 : 1], found[2];
    __shared__ u32x2 signs[THREE ? 256 : 1];
    __shared__ float part[T][8][32];
    const uint32_t i = threadIdx.x, lane = i & 31, wave = same(i >> 5), number = blockIdx.x >> 4, hp = blockIdx.x & 15, q = wave & 3;
    uint32_t words[2] = {};
    if constexpr (THREE) { signs[i] = u32x2{sign_bytes(i & 15), sign_bytes(i >> 4)}; words[0] = codewords[i]; words[1] = codewords[256 + i]; }
    Wait wait(stop, 0x70000 + blockIdx.x);
    if (wave == 0) {  // the choice, then the turn of this group in the line
        u32x2 p;
        for (;;) {
            u32x4 n;
            __asm__ volatile("s_load_b64 %0, %2, 0x0 glc dlc\n s_load_b128 %1, %3, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(p), "=&s"(n) : "s"(pick + number * 2), "s"(turn.done) : "memory");
            if (p.x != EMPTY && p.y != EMPTY) {
                const int before = (int)((turn.first - turn.window) * 8 + (8 * T - (p.x >> 16)) * 192 + number * 128 + hp * 8 - n.z);
                if (p.y == 0u || before <= 0) break;
                come_closer(before);
            }
            if (wait.over()) { p = {0u, 0u}; break; }
        }
        if (lane == 0) { found[0] = p.x; found[1] = p.y; if (p.y != 0u) count(turn.done + 1, 8); }
    }
    meet();
    const uint32_t what = same(found[0]), want = same(found[1]);
    if (want == 0u) return;
    wait.seen(); wait.note(1);
    const uint8_t* const base = experts + (size_t)(what & 255u) * stride;
    uint32_t off = (lane >= 16 ? 512u * ROW : 0u) + (hp * 32 + (wave >> 2) * 16 + (lane & 15)) * ROW + q * PART;
    __asm__ volatile("" : "+v"(off) :: "memory");
    uint32_t m[WORDS];
    #pragma unroll
    for (int i = 0; i + 4 <= WORDS; i += 4) { const u32x4 v = weight<u32x4>(base, off, i * 4); m[i] = v.x; m[i + 1] = v.y; m[i + 2] = v.z; m[i + 3] = v.w; }
    if constexpr ((WORDS & 3) != 0) {
        #pragma unroll
        for (int i = WORDS & ~3; i < WORDS; ++i) m[i] = weight<uint32_t>(base, off, i * 4);
    }
    Inputs<T> x;
    x.n = (int)ones(want);
    for (;;) {  // the router has already read them: one trip, the same as that of the weights
        load_inputs<T>(x, in, want, q, lane);
        if (!any_lane(missing(x)) || wait.over()) break;
    }
    loaded<true>(wait, turn, wave);
    float all[T];
    if constexpr (THREE) {
        grid[i] = words[0]; grid[256 + i] = words[1];
        meet();
        iq3_rows<T>(m, x, grid, signs, all);
    } else if constexpr (CODE == CODE_IQ4_XS) iq4_rows<T>(m, x, all);
    else {  // the drafter: a token at a time
        all[0] = 0.f;
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            Slice o;
            #pragma unroll
            for (int i = 0; i < 64; ++i) set_word(o, i, from_lane(x.q[0][i & 3], i >> 2));
            #pragma unroll
            for (int i = 0; i < 8; ++i) o.s[i] = from_lane(x.s[0], i);
            all[0] += q4_dot(m, 0, o);
            #pragma unroll
            for (int i = 0; i < WORDS / 2; ++i) m[i] = m[WORDS / 2 + i];
            #pragma unroll
            for (int i = 0; i < 4; ++i) x.q[0][i] = swap16(x.q[0][i]);
            x.s[0] = swap_xor<8>(x.s[0]);
        }
    }
    #pragma unroll
    for (int u = 0; u < T; ++u) part[u][wave][lane] = all[u];
    meet();
    if (wave >= (uint32_t)x.n) return;
    uint32_t left = want;  // wave k finishes the k-th token
    #pragma unroll 1
    for (uint32_t k = 0; k < wave; ++k) left &= left - 1;
    const uint32_t to = (uint32_t)__builtin_ctz(left) & 31u, u = lane & 15, b = (lane >> 4) * 4;
    const float (&p8)[8][32] = part[T == 1 ? 0 : wave];
    const float g = ((p8[b][u] + p8[b + 1][u]) + p8[b + 2][u]) + p8[b + 3][u], r = ((p8[b][u + 16] + p8[b + 1][u + 16]) + p8[b + 2][u + 16]) + p8[b + 3][u + 16];
    const float v = g * sigmoid(g) * r, top = wave_max(fabsf(v));
    const int code = (int)__builtin_rintf(v * code_scale_of(top)), sum = wave_sum(code);
    uint32_t w = ((uint32_t)code & 0xffu) << (8 * (lane & 3));
    w |= swap_xor<1>(w); w |= swap_xor<2>(w);
    if ((lane & 3) == 0) put<uint32_t>(out.x + to * 512 + hp * 32 + lane, w);
    if (lane == 0) { const float s = top * (1.f / 127.f); putf(out.s + to * 32 + hp, s); putf(out.s + to * 32 + 16 + hp, s * (float)sum); }
#endif
}

// The shared expert, first half: silu(gate) . up. One group = 16 hidden units, a wave = their rows of the two matrices x 256 columns: 32 groups. One scale per 16 values.
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_shared_up(MoeW w, Mixed in, SharedMid out, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[8][32];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), hb = blockIdx.x;
    Wait wait(stop, 0x80000 + hb);
    my_turn(wait, turn, wave);
    Slab<DENSE> m;
    load_half(m, (lane >= 16 ? w.sup : w.sgate) + m.at_half(hb, wave, 8, lane & 15));
    loaded(wait, turn, wave);
    ready(m);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        anew(m); anew_lane(lane);
        watch(wait, in.s + t * 64 + 63, wave);
        Slice x;
        wait_slice(wait, in.x + t * 2048 + wave * 256, in.s + t * 64 + wave * 8, x);
        part[wave][lane] = slab_dot(m, x);
        meet();
        if (wave != 1) continue;
        float y = part[0][lane];
        #pragma unroll
        for (int i = 1; i < 8; ++i) y += part[i][lane];
        const float other = swap16(y);  // every lane takes part in the move: never inside a condition
        const float v = lane < 16 ? y * sigmoid(y) * other : 0.f, top = wave_max(fabsf(v));
        const uint32_t q = pack_bytes(v, code_scale_of(top), lane);
        if ((lane & 3) == 0 && lane < 16) put<uint32_t>(out.x + t * 512 + hb * 16 + lane, q);
        if (lane == 0) putf(out.s + t * 32 + hb, top * (1.f / 127.f));
    }
#endif
}

#if Q4R_CARD
// As slab_dot, with one scale of the input per 16 values
Q4R_FN float slab_dot16(const Slab<LEAN>& w, const Slice& x, const float (&s)[16]) {
    float y = 0.f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { a0 = dot4(w.w[b * 8 + k], word(x, b * 8 + k), a0); a1 = dot4(w.w[b * 8 + 4 + k], word(x, b * 8 + 4 + k), a1); }
        y = fmaf(slab_scale(w, b), fmaf((float)a0, s[2 * b], (float)a1 * s[2 * b + 1]), y);
    }
    return y;
}
Q4R_FN float slab_dot16(const Slab<8>& w, const Slice& x, const float (&s)[16]) {
    float y = 0.f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) a0 = dot4(word(w, 17 * p + k), late_word(x, 2 * p, k), a0);
        a0 = dot4(word(w, 17 * p + 4), word(x, 16 * p + 3) >> 16, a0);
        a1 = dot4(word(w, 17 * p + 4), word(x, 16 * p + 4) << 16, a1);
        #pragma unroll
        for (int k = 5; k < 9; ++k) a1 = dot4(word(w, 17 * p + k), late_word(x, 2 * p, k), a1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) { b0 = dot4(word(w, 17 * p + 9 + k), word(x, 16 * p + 8 + k), b0); b1 = dot4(word(w, 17 * p + 13 + k), word(x, 16 * p + 12 + k), b1); }
        y = fmaf(half_lo(word(w, 17 * p)), fmaf((float)a0, s[4 * p], (float)a1 * s[4 * p + 1]), y);
        y = fmaf(half_hi(word(w, 17 * p + 8)), fmaf((float)b0, s[4 * p + 2], (float)b1 * s[4 * p + 3]), y);
    }
    return y;
}
#endif
// The shared expert, second half: 32 rows x 512 columns per wave, eight waves that only load together: 8 groups
template <int T>
__global__ void __launch_bounds__(256) k_shared_down(MoeW w, SharedMid mid, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), row0 = (blockIdx.x * 8 + wave) * 32;
    Wait wait(stop, 0x90000 + blockIdx.x);
    my_turn(wait, turn, wave);
    Slab<DENSE> m[2];
    load_slabs(m, w.sdown, m[0].at(row0 >> 5, 0, 2, lane));
    loaded(wait, turn, wave);
    ready(m[0]); ready(m[1]);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        anew(m[0]); anew(m[1]); anew_lane(lane);
        const uint8_t* const from = mid.x + t * 512; const uint32_t* const scales = mid.s + t * 32;
        watch(wait, scales + 31, wave);
        Slice x; Spare v; uint32_t far;  // far: the 32 scales
        for (;;) {
            v = spare(from + 256, scales, lane); far = fresh(scales + lane);
            __asm__ volatile(Q4R_LOAD_SLICE("5", "6") "s_waitcnt lgkmcnt(0)" : "=&s"(x.a), "=&s"(x.b), "=&s"(x.c), "=&s"(x.d), "=&s"(x.s) : "s"(from), "s"(scales) : "memory");
            const bool rest = !any_lane(missing(v) || (int)far < 0);
            if ((arrived(x) && rest) || wait.over()) break;
        }
        wait.seen();
        float s[16], y = 0.f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h > 0) move_in(x, v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) s[i] = as_f(from_lane(far, 16 * h + i));
            y = h == 0 ? slab_dot16(m[0], x, s) : y + slab_dot16(m[1], x, s);
        }
        putf(mid.y + t * 2048 + row0 + lane, y);
    }
#endif
}

// The experts' output matrices (Q4_K, 512 -> 2048), their weighted sum, the shared expert, and the write to the streams. One group = 32 rows of token t, wave r = its expert of rank r: 64 groups per token.
// A wave whose expert an earlier token has too reads nothing: it waits for the sums the wave of that token lends it, and empties their place behind itself.
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_expert_down(const uint8_t* experts, uint32_t stride, int code, const uint32_t* pick, Hidden in, const uint32_t* shared, const uint32_t* from, const uint32_t* low,
                                                     const float* next_norm, Streams next, float* kept, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    constexpr uint32_t PAIRS = 8 * T;
    __shared__ float part[8][32];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), t = blockIdx.x >> 6, db = blockIdx.x & 63, c = wave & 3, pair = t * 8 + wave, row = c * 2048 + db * 32 + lane;
    Wait wait(stop, 0xA0000 + blockIdx.x);
    float mine, gate, gamma; Target to; uint32_t me, want, last, here, place;  // here: how many of its waves read an expert; place: of the group in the line
    {
        u32x4 info; uint32_t r, inj[4];  // a pair of k_route per lane; the stream; what the block weighs there
        for (;;) {
            __asm__ volatile("global_load_b128 %0, %6, %7 glc dlc\n global_load_b32 %1, %8, %9 glc dlc\n s_load_b32 %2, %10, 0x0 glc dlc\n s_load_b32 %3, %10, 0x420 glc dlc\n s_load_b32 %4, %10, 0x840 glc dlc\n"
                             "s_load_b32 %5, %10, 0xc60 glc dlc\n s_waitcnt vmcnt(0) lgkmcnt(0)"
                             : "=&v"(info), "=&v"(r), "=&s"(inj[0]), "=&s"(inj[1]), "=&s"(inj[2]), "=&s"(inj[3])
                             : "v"(min(lane, PAIRS - 1) * 16), "s"(pick + 2 * PAIRS), "v"(row * 4), "s"(from + t * 8192), "s"(low + t * 4 * LOW_STRIDE + 256 + c) : "memory");
            const bool there = !any_lane(info.x == EMPTY || info.y == EMPTY || info.z == EMPTY || info.w == EMPTY || r == EMPTY);
            if ((there && inj[0] != EMPTY && inj[1] != EMPTY && inj[2] != EMPTY && inj[3] != EMPTY) || wait.over()) break;
        }
        to = {as_f(r), inject_weight(((as_f(inj[0]) + as_f(inj[1])) + as_f(inj[2])) + as_f(inj[3]))};
        me = from_lane(info.x, pair); want = from_lane(info.y, pair) & (T == 4 ? ~0u : (1u << (PAIRS & 31)) - 1u); mine = as_f(from_lane(info.z, pair)); gate = as_f(from_lane(info.w, pair));
        __asm__ volatile("" : "+v"(mine), "+v"(gate), "+v"(to.w));  // in the lanes: the scalar registers are for the inputs
        const uint32_t f = __builtin_amdgcn_ballot_w32((info.x & READS) != 0u && lane < PAIRS);
        here = ones(f >> (8 * t) & 0xFFu); place = (turn.first - turn.window) * 8 + (PAIRS - ones(f) + below(f, 8 * t)) * 64 + db * here;
        last = 0;  // the pair of this token whose expert is read last
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) { const uint32_t o = (from_lane(info.x, t * 8 + i) & 0xFF00u) | i; last = o > last ? o : last; }
        last = t * 8 + (last & 7u);
    }
    if (wave == 0 && here != 0u) {
        for (;;) {
            const int before = (int)(place - poll128(turn.done).z);
            if (before <= 0 || wait.over()) break;
            come_closer(before);
        }
        if (lane == 0) count(turn.done + 1, here);
    }
    meet();
    wait.note(1);
    const bool reads = (me & READS) != 0u;
    u32x4 m[18];
    if (reads) {
        const uint8_t* const base = experts + (size_t)(me & 255u) * stride + (code == CODE_IQ3_S ? 901120 : code == CODE_Q4_K ? 1179648 : 1114112);
        uint32_t off = (db * 32 + lane) * 288u;
        __asm__ volatile("" : "+v"(off) :: "memory");
        #pragma unroll
        for (int i = 0; i < 18; ++i) m[i] = weight<u32x4>(base, off, i * 16);
    }
    gamma = weight<float>(next_norm, row * 4);
    if (reads) loaded<true>(wait, turn, wave);
    watch(wait, in.s + last * 32 + 31, wave);
    const uint32_t* const other_at = shared + t * 2048 + db * 32;  // the shared expert
    float y = 0.f; uint32_t other = 0;
    if (reads) {
        uint32_t left = want;
        #pragma unroll 1
        for (bool own = true;; own = false) {  // for this token first
            #pragma unroll
            for (int i = 0; i < 18; ++i) anew(m[i]);
            const uint32_t p = (uint32_t)__builtin_ctz(left);
            u32x16 x[4]; uint32_t far[2], s;  // the 64 words of the first half in the scalar registers, those of the second one in the lanes; s: 16 scales, then scale x sum of the codes of each 32
            for (;;) {
                __asm__ volatile("s_load_b512 %0, %8, 0x0 glc dlc\n s_load_b512 %1, %8, 0x40 glc dlc\n s_load_b512 %2, %8, 0x80 glc dlc\n s_load_b512 %3, %8, 0xc0 glc dlc\n global_load_b32 %4, %10, %8 offset:256 glc dlc\n"
                                 "global_load_b32 %5, %10, %8 offset:384 glc dlc\n global_load_b32 %6, %10, %9 glc dlc\n global_load_b32 %7, %10, %11 glc dlc\n s_waitcnt vmcnt(0) lgkmcnt(0)"
                                 : "=&s"(x[0]), "=&s"(x[1]), "=&s"(x[2]), "=&s"(x[3]), "=&v"(far[0]), "=&v"(far[1]), "=&v"(s), "=&v"(other) : "s"(in.x + p * 512), "s"(in.s + p * 32), "v"(lane * 4), "s"(other_at) : "memory");
                const bool there = !any_lane(far[0] == EMPTY8 || far[1] == EMPTY8 || s == EMPTY || other == EMPTY);
                int least = 0x7fffffff;  // as arrived()
                #pragma unroll
                for (int i = 0; i < 64; ++i) { const int v = (int)x[i >> 4][i & 15]; least = v < least ? v : least; }
                if ((there && least != (int)EMPTY8) || wait.over()) break;
            }
            float z = 0.f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h == 1) {
                    #pragma unroll
                    for (int i = 0; i < 64; ++i) x[i >> 4][i & 15] = from_lane(far[i >> 5], i & 31);
                }
                const u32x4 head = m[9 * h];
                const uint32_t sc0 = head.y & 0x3F3F3F3Fu, sc1 = (head.w & 0x0F0F0F0Fu) | ((head.y >> 2) & 0x30303030u), mn0 = head.z & 0x3F3F3F3Fu, mn1 = ((head.w >> 4) & 0x0F0F0F0Fu) | ((head.z >> 2) & 0x30303030u);
                float a = 0.f, b = 0.f;
                #pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    int lo = 0, hi = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t q = m[9 * h + 1 + 2 * k4 + (k >> 2)][k & 3];
                        lo = dot4(q & 0x0F0F0F0Fu, x[k4][k], lo);
                        hi = dot4((q >> 4) & 0x0F0F0F0Fu, x[k4][8 + k], hi);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int j = 2 * k4 + i;
                        const uint32_t sc = ((j < 4 ? sc0 : sc1) >> (8 * (j & 3))) & 0xFFu, mn = ((j < 4 ? mn0 : mn1) >> (8 * (j & 3))) & 0xFFu;
                        a = fmaf((float)(i ? hi : lo), (float)sc * as_f(from_lane(s, 8 * h + j)), a);
                        b = fmaf((float)mn, as_f(from_lane(s, 16 + 8 * h + j)), b);
                    }
                }
                z += fmaf(half_lo(head.x), a, -(half_hi(head.x) * b));
            }
            if (own) y = z; else putf(in.lent + (p - 8) * 2048 + db * 32 + lane, z);
            if constexpr (T == 1) break;
            left &= left - 1;
            if (left == 0) break;
        }
    } else if constexpr (T > 1) {
        uint32_t* const lent = in.lent + (pair - 8) * 2048 + db * 32 + lane;
        const void* const at[2] = {lent, other_at + lane};
        uint32_t v[2];
        wait_lanes<2>(wait, at, v);
        put<uint32_t>(lent, EMPTY);
        y = as_f(v[0]); other = v[1];
    }
    wait.seen();
    part[wave][lane] = y * mine;
    meet();
    if (wave >= 4) return;
    y = part[0][lane];
    #pragma unroll
    for (int i = 1; i < 8; ++i) y += part[i][lane];
    write_stream(to, fmaf(as_f(other), gate, y), lane, t, c, db, gamma, next, kept);
#endif
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
