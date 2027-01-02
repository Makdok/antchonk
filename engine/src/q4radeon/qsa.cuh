// qsa.cuh - the attention layers: projections, the int8 cache, attention over at most 2051 cells, and the index that chooses them in a long context.
#pragma once
#include "kit.cuh"
#include "shapes.hpp"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {  // each compilation unit has its own kernels

#if Q4R_CARD
Q4R_FN float sum8(u32x8 s) { float a = as_f(s[0]); for (int i = 1; i < 8; ++i) a += as_f(s[i]); return a; }
Q4R_FN u32x8 wait_sums(Wait& w, const void* p) {  // eight sums of squares
    u32x8 v;
    for (;;) {
        __asm__ volatile("s_load_b256 %0, %1, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)" : "=&s"(v) : "s"(p) : "memory");
        if (((v[0] | v[1] | v[2] | v[3] | v[4] | v[5] | v[6] | v[7]) >> 31) == 0u || w.over()) return v;
    }
}
// What a row of 256 needs to be normed and turned, in one trip: eight values per lane (and eight more at z, or nullptr), cos and sin of the pairs 8 (lane & 3) + j, the eight sums of squares
Q4R_FN void wait_row(Wait& w, const uint32_t* y, const uint32_t* z, const uint32_t* rope, const uint32_t* ss, uint32_t lane, float (&x)[8], float (&x2)[8], float (&c)[8], float (&s)[8], float& sum) {
    const uint32_t off = lane * 32, turn = (lane & 3) * 32;
    for (;;) {
        u32x4 a[8]; u32x8 q;
        __asm__ volatile("global_load_b128 %0, %9, %11 glc dlc\n global_load_b128 %1, %9, %11 offset:16 glc dlc\n global_load_b128 %2, %9, %12 glc dlc\n global_load_b128 %3, %9, %12 offset:16 glc dlc\n"
                         "global_load_b128 %4, %10, %13 glc dlc\n global_load_b128 %5, %10, %13 offset:16 glc dlc\n global_load_b128 %6, %10, %13 offset:128 glc dlc\n global_load_b128 %7, %10, %13 offset:144 glc dlc\n"
                         "s_load_b256 %8, %14, 0x0 glc dlc\n s_waitcnt vmcnt(0) lgkmcnt(0)"
                         : "=&v"(a[0]), "=&v"(a[1]), "=&v"(a[2]), "=&v"(a[3]), "=&v"(a[4]), "=&v"(a[5]), "=&v"(a[6]), "=&v"(a[7]), "=&s"(q)
                         : "v"(off), "v"(turn), "s"(y), "s"(z ? z : y), "s"(rope), "s"(ss) : "memory");
        uint32_t m = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) { const uint32_t v = a[i >> 2][i & 3]; m = m > v ? m : v; (i < 8 ? x : i < 16 ? x2 : i < 24 ? c : s)[i & 7] = as_f(v); }
        sum = sum8(q);
        if ((!any_lane(m == EMPTY) && ((q[0] | q[1] | q[2] | q[3] | q[4] | q[5] | q[6] | q[7]) >> 31) == 0u) || w.over()) return;
    }
}
// The rotation of a pair: dimension p and p + 32 of the first 64
Q4R_FN float turn_low(float a, float b, float c, float s) { return fmaf(a, c, -(b * s)); }
Q4R_FN float turn_high(float a, float b, float c, float s) { return fmaf(a, s, b * c); }
// The same for a wave whose lane l holds dimensions 8l .. 8l + 7: lanes 0 to 3 have the low halves, 4 to 7 the high ones. c, s: of the pairs 8 (l & 3) + j
Q4R_FN void turn_eight(float (&x)[8], const float (&c)[8], const float (&s)[8], uint32_t lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = swap_xor<4>(x[j]), y = lane < 4 ? turn_low(x[j], o, c[j], s[j]) : turn_high(o, x[j], c[j], s[j]);
        x[j] = lane < 8 ? y : x[j];
    }
}
Q4R_FN float code_scale(float top) { return (float)(_Float16)(top / 127.0f); }  // as it is stored
Q4R_FN int code_of(float x, float scale) {
    const int q = scale > 0.f ? (int)__builtin_rintf(x / scale) : 0;
    return q < -127 ? -127 : q > 127 ? 127 : q;
}
Q4R_FN float byte_f(uint32_t w, int i) { return (float)(int)(int8_t)(w >> (8 * i)); }
// 32 values per lane, summed over the lanes: lane l gets the sum of v[l]. Both values are read before one is chosen: a choice between two places of an array is an array in the memory for AMD's clang 21.
template <int M> Q4R_FN float half_sum(float low, float high, bool hi) {
    const float mine = hi ? high : low, other = hi ? low : high;
    if constexpr (M == 16) return mine + swap16(other); else return mine + swap_xor<M>(other);
}
Q4R_FN float turn_sum32(float (&v)[32], uint32_t lane) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const float a = v[i], b = v[16 + i]; v[i] = half_sum<16>(a, b, lane & 16); }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { const float a = v[i], b = v[8 + i]; v[i] = half_sum<8>(a, b, lane & 8); }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const float a = v[i], b = v[4 + i]; v[i] = half_sum<4>(a, b, lane & 4); }
    #pragma unroll
    for (int i = 0; i < 2; ++i) { const float a = v[i], b = v[2 + i]; v[i] = half_sum<2>(a, b, lane & 2); }
    return half_sum<1>(v[0], v[1], lane & 1);
}
#endif

// Queries (times their norm) and gates (after the sigmoid), head by head, then keys (times their norm) and values. One group = 32 rows: 256 + 16 + 16 groups.
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_qsa_in(QsaW w, Mixed in, QsaIn out, int first, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[8][32];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), rb = blockIdx.x + first;
    const uint8_t* const base = rb < 256 ? w.q : rb < 272 ? w.k : w.v;
    const bool gate = rb < 256 && (rb & 8), normed = rb < 272 && !gate;
    Wait wait(stop, 0xB0000 + rb);
    my_turn(wait, turn, wave);
    Slab<DENSE> m;
    load_slab(m, base, m.at(rb < 256 ? rb : rb & 15, wave, 8, lane));
    float gamma = 1.f;
    if (wave == 1 && normed) gamma = weight<float>(rb < 256 ? w.q_norm : w.k_norm, ((rb & 7) * 32 + lane) * 4);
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
        putf(out.y + t * QSA_ROWS + rb * 32 + lane, gate ? sigmoid(y) : y * gamma);
        if (normed) { const float ss = wave_sum(y * y); if (lane == 0) putf(out.ss + t * 288 + rb, ss); }
    }
#endif
}

#if Q4R_CARD
// Where a block of four cells is in the pool
Q4R_FN uint32_t place_in(const KvPool& kv, uint32_t block) { const uint32_t b = block - kv.from; return b >= kv.blocks ? b - kv.blocks : b; }
#endif
// The keys and values of the step, kept for the steps to come. One group = one wave = 64 dimensions: [t][keys, values][2 heads][4].
__global__ void __launch_bounds__(32) k_kv_keep(KvPool kv, QsaIn in, const uint32_t* rope, const Step* step, uint32_t tag, uint32_t* stop) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, b = blockIdx.x & 3, h = (blockIdx.x >> 2) & 1, t = blockIdx.x >> 4;
    const bool value = (blockIdx.x >> 3) & 1;
    Wait wait(stop, 0xC0000 + blockIdx.x);
    const uint32_t* y = in.y + t * QSA_ROWS + (value ? 8704 : 8192) + h * 256 + b * 64 + lane;
    const void* const at[2] = {y, y + 32};
    uint32_t v[2];
    wait_lanes<2>(wait, at, v);
    float x0 = as_f(v[0]), x1 = as_f(v[1]);
    if (!value) {
        const float n = rsqrtf(sum8(wait_sums(wait, in.ss + t * 288 + 256 + h * 8)) * (1.f / 256.f) + 1e-6f);
        x0 *= n; x1 *= n;
        if (b == 0) {
            const void* const cs[2] = {rope + t * 64 + lane, rope + t * 64 + 32 + lane};
            wait_lanes<2>(wait, cs, v);
            const float a = x0, z = x1;
            x0 = turn_low(a, z, as_f(v[0]), as_f(v[1])); x1 = turn_high(a, z, as_f(v[0]), as_f(v[1]));
        }
    }
    wait_tag(wait, &step->tag, tag);
    const uint32_t cell = poll32(&step->cell[t]), row = (place_in(kv, cell >> 2) * 2 + h) * 4 + (cell & 3);
    if ((int)cell < 0) return;  // a place for nothing (k_accept)
    const float sf = code_scale(wave_max(fmaxf(fabsf(x0), fabsf(x1))));
    uint32_t q0 = ((uint32_t)code_of(x0, sf) & 0xffu) << (8 * (lane & 3)), q1 = ((uint32_t)code_of(x1, sf) & 0xffu) << (8 * (lane & 3));
    q0 |= swap_xor<1>(q0); q0 |= swap_xor<2>(q0); q1 |= swap_xor<1>(q1); q1 |= swap_xor<2>(q1);
    int8_t* to = (value ? kv.vq : kv.kq) + (size_t)row * 256 + b * 64;
    if ((lane & 3) == 0) { put<uint32_t>(to + lane, q0); put<uint32_t>(to + 32 + lane, q1); }
    if (lane == 0) put<_Float16>((value ? kv.vs : kv.ks) + (size_t)row * 4 + b, (_Float16)sf);
#endif
}

#if Q4R_CARD
struct Cells { u32x2 k[8], v[8]; uint32_t s[8]; };  // eight cells of one key head, eight dimensions per lane; s: the scales, fp16 of the key | fp16 of the value << 16
Q4R_FN void load_cells(Cells& c, const KvPool& kv, int i, uint32_t row, uint32_t lane) {  // four cells in a row, from place i on
    const uint32_t off = row * 256 + lane * 8, at = (row * 4 + (lane >> 3)) * 2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { c.k[i + j] = weight<u32x2>(kv.kq, off, j * 256); c.v[i + j] = weight<u32x2>(kv.vq, off, j * 256); }
    #pragma unroll
    for (int j = 0; j < 4; ++j) c.s[i + j] = weight<uint16_t>(kv.ks, at, j * 8) | (uint32_t)weight<uint16_t>(kv.vs, at, j * 8) << 16;
}
// A cell of this step is not in the pool yet: made here, as k_kv_keep makes it
Q4R_FN void make_cell(Wait& wait, Cells& cells, uint32_t i, const QsaIn& in, const uint32_t* rope, int t, uint32_t g, uint32_t lane) {
    float x[8], z[8], c[8], s[8], sum;
    const uint32_t* y = in.y + t * QSA_ROWS + 8192 + g * 256;
    wait_row(wait, y, y + 512, rope + t * 64, in.ss + t * 288 + 256 + g * 8, lane, x, z, c, s, sum);
    const float n = rsqrtf(sum * (1.f / 256.f) + 1e-6f);
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] *= n;
    turn_eight(x, c, s, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { a = fmaxf(a, fabsf(x[j])); b = fmaxf(b, fabsf(z[j])); }
    a = fmaxf(a, swap_xor<1>(a)); a = fmaxf(a, swap_xor<2>(a)); a = code_scale(fmaxf(a, swap_xor<4>(a)));
    b = fmaxf(b, swap_xor<1>(b)); b = fmaxf(b, swap_xor<2>(b)); b = code_scale(fmaxf(b, swap_xor<4>(b)));
    u32x2 nk = {0u, 0u}, nv = {0u, 0u};
    #pragma unroll
    for (int j = 0; j < 8; ++j) { nk[j >> 2] |= ((uint32_t)code_of(x[j], a) & 0xffu) << (8 * (j & 3)); nv[j >> 2] |= ((uint32_t)code_of(z[j], b) & 0xffu) << (8 * (j & 3)); }
    const uint32_t ns = (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)a) | (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)b) << 16;
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        const bool it = j == i;
        cells.k[j].x = it ? nk.x : cells.k[j].x; cells.k[j].y = it ? nk.y : cells.k[j].y; cells.v[j].x = it ? nv.x : cells.v[j].x; cells.v[j].y = it ? nv.y : cells.v[j].y; cells.s[j] = it ? ns : cells.s[j];
    }
}
// The eight query heads of key head g of token t over the 64 cells of a group, eight per wave; ok: which of the eight the token sees. `ch`: where the sums go.
Q4R_FN void attend(Wait& wait, const Cells& cells, uint32_t ok, const QsaIn& in, const uint32_t* rope, const AttnParts& out, int t, uint32_t g, uint32_t ch, uint32_t lane, uint32_t wave, float (&qf)[8][256],
                   float (&part)[8][4][256], float (&tops)[8][8], float (&sums)[8][8]) {
    {   // wave w makes the query of head w
        const uint32_t head = g * 8 + wave;
        float x[8], none[8], c[8], s[8], sum;
        wait_row(wait, in.y + t * QSA_ROWS + head * 512, nullptr, rope + t * 64, in.ss + t * 288 + head * 16, lane, x, none, c, s, sum);
        const float n = rsqrtf(sum * (1.f / 256.f) + 1e-6f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) x[j] *= n;
        turn_eight(x, c, s, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) qf[wave][lane * 8 + j] = x[j];
    }
    meet();
    const uint32_t c = lane & 7, h = lane >> 3;  // a lane holds the scores of cell c and heads h and h + 4
    const bool seen = (ok >> c) & 1u;
    float score[2], e[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float q[4][8], p[32];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) q[i][j] = qf[r * 4 + i][lane * 8 + j];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float scale = half_lo(cells.s[i]);
            float f[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = byte_f(j < 4 ? cells.k[i].x : cells.k[i].y, j & 3);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float a = q[n][0] * f[0];
                #pragma unroll
                for (int j = 1; j < 8; ++j) a = fmaf(q[n][j], f[j], a);
                p[n * 8 + i] = a * scale;
            }
        }
        const float s = turn_sum32(p, lane) * 0.0625f;
        score[r] = seen ? s : -FLT_MAX;
        float top = score[r];
        top = fmaxf(top, swap_xor<1>(top)); top = fmaxf(top, swap_xor<2>(top)); top = fmaxf(top, swap_xor<4>(top));
        if (c == 0) tops[wave][r * 4 + h] = top;
    }
    meet();
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float top = tops[0][r * 4 + h];
        #pragma unroll
        for (int i = 1; i < 8; ++i) top = fmaxf(top, tops[i][r * 4 + h]);
        e[r] = seen ? expf(score[r] - top) : 0.f;
        float l = e[r];
        l += swap_xor<1>(l); l += swap_xor<2>(l); l += swap_xor<4>(l);
        if (c == 0) sums[wave][r * 4 + h] = l;
        if (wave == 0 && c == 0) putf(out.ml + ((t * 16 + g * 8 + r * 4 + h) * CHUNKS + ch) * 2, top);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {  // four heads at a time: the sums of the eight waves are 64 KB
        float acc[4][8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float scale = half_hi(cells.s[i]);
            float f[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = byte_f(j < 4 ? cells.v[i].x : cells.v[i].y, j & 3) * scale;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float p = as_f(from_lane(as_u(e[r]), n * 8 + i));
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[n][j] = i == 0 ? p * f[j] : fmaf(p, f[j], acc[n][j]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) part[wave][n][lane * 8 + j] = acc[n][j];
        }
        meet();
        const uint32_t n = wave >> 1, d = (wave & 1) * 128 + lane * 4;
        float y[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = part[0][n][d + j];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[j] += part[i][n][d + j];
        }
        put<u32x4>(out.acc + (((t * 16 + g * 8 + r * 4 + n) * 8 + (d >> 5)) * CHUNKS + ch) * 32 + (d & 31), u32x4{as_u(y[0]), as_u(y[1]), as_u(y[2]), as_u(y[3])});
        if (r == 0 && wave == 0 && lane < 8) {
            float a = sums[0][lane];
            #pragma unroll
            for (int i = 1; i < 8; ++i) a += sums[i][lane];
            putf(out.ml + ((t * 16 + g * 8 + lane) * CHUNKS + ch) * 2 + 1, a);
        }
        meet();
    }
}
#endif

// Attention over 64 cells: weighted sums of the values, with the largest score and the sum of the weights next to them. Whoever reads them puts the chunks together.
// A short context: every token has the same cells, in order from block `first` on, and sees those before it. One group = {chunk, key head}, a wave = 8 cells.
// tokens: how many bring their key and value; asks: how many of them, the first ones, want an answer.
__global__ void __launch_bounds__(256) k_attend(KvPool kv, QsaIn in, const uint32_t* rope, const Step* step, uint32_t tag, int tokens, int asks, uint32_t first, AttnParts out, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float qf[8][256], part[8][4][256], tops[8][8], sums[8][8];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), g = blockIdx.x & 1, ch = blockIdx.x >> 1, block = first + ch * 16 + wave * 2;
    Wait wait(stop, 0xD0000 + blockIdx.x);
    my_turn(wait, turn, wave);
    Cells cells;
    load_cells(cells, kv, 0, (place_in(kv, block) * 2 + g) * 4, lane);
    load_cells(cells, kv, 4, (place_in(kv, block + 1) * 2 + g) * 4, lane);
    loaded(wait, turn, wave);
    wait_tag(wait, &step->tag, tag);
    const bool last = asks < tokens;  // the drafter asks for its first token only, and that one sees the others, which come behind it in the step
    #pragma unroll 1
    for (int i = 0; i < tokens; ++i) {
        const int t = !last ? i : i + 1 < tokens ? i + 1 : 0;
        watch(wait, in.y + t * QSA_ROWS + QSA_ROWS - 1, wave);
        const uint32_t cell = poll32(&step->cell[t]), at = cell - block * 4;
        if (at < 8u) make_cell(wait, cells, at, in, rope, t, g, lane);
        if (last && t != 0) continue;
        const int seen = (int)(cell + 1 - block * 4);
        attend(wait, cells, seen >= 8 ? 255u : seen > 0 ? (1u << seen) - 1u : 0u, in, rope, out, t, g, ch, lane, wave, qf, part, tops, sums);
    }
#endif
}

// A long context: each token has its own cells, chosen by k_select. One group = {token, chunk, key head}.
// ids [t][CHUNKS * 16]: block of four cells | how many of them << 24
__global__ void __launch_bounds__(256) k_attend_far(KvPool kv, QsaIn in, const uint32_t* rope, const uint32_t* ids, const Step* step, uint32_t tag, int tokens, AttnParts out, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float qf[8][256], part[8][4][256], tops[8][8], sums[8][8];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), g = blockIdx.x & 1, ch = (blockIdx.x >> 1) % CHUNKS, t = (blockIdx.x >> 1) / CHUNKS;
    Wait wait(stop, 0xD0000 + blockIdx.x);
    const uint32_t* const at = ids + t * SLOTS + ch * 16 + wave * 2;
    const uint32_t a = wait32(wait, at), b = wait32(wait, at + 1), ba = a & 0xFFFFu, bb = b & 0xFFFFu, na = (a >> 24) & 7u, nb = (b >> 24) & 7u;
    my_turn(wait, turn, wave);
    Cells cells;
    load_cells(cells, kv, 0, (ba * 2 + g) * 4, lane);
    load_cells(cells, kv, 4, (bb * 2 + g) * 4, lane);
    loaded(wait, turn, wave);
    wait_tag(wait, &step->tag, tag);
    const uint32_t pos = poll32(&step->pos);
    #pragma unroll 1
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t block = i ? bb : ba, n = i ? nb : na;
        #pragma unroll 1
        for (int k = 0; k < tokens; ++k) if (pos + k - block * 4 < n) make_cell(wait, cells, i * 4 + (pos + k - block * 4), in, rope, k, g, lane);
    }
    attend(wait, cells, ((1u << na) - 1u) | ((1u << nb) - 1u) << 4, in, rope, out, t, g, ch, lane, wave, qf, part, tops, sums);
#endif
}

// Puts the chunks together, divides, applies the gate, and empties the sums of the chunks. One group = one head of one token: [t][16]. C: room for the chunks, at least `chunks`.
template <int C>
__global__ void __launch_bounds__(256) k_attend_end(QsaIn in, AttnParts parts, int chunks, Wide out, uint32_t* stop) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), t = blockIdx.x >> 4, h = blockIdx.x & 15, d = wave * 32 + lane;
    Wait wait(stop, 0xE0000 + blockIdx.x);
    Q4R_MEM uint32_t* const acc = in_mem<uint32_t>(parts.acc + ((t * 16 + h) * 8 + wave) * CHUNKS * 32 + lane);
    uint32_t v[C + 1], ml[C > 32 ? 4 : 2];
    const uint32_t* const m0 = parts.ml + ((t * 16 + h) * CHUNKS + min((int)lane, chunks - 1)) * 2, *const m1 = parts.ml + ((t * 16 + h) * CHUNKS + min((int)lane + 32, chunks - 1)) * 2, *const gate = in.y + t * QSA_ROWS + h * 512 + 256 + d;
    watch(wait, parts.acc + (((t * 16 + h) * 8 + 7) * CHUNKS + chunks - 1) * 32 + 31, wave);
    for (;;) {  // everything in one trip
        #pragma unroll
        for (int c = 0; c < C; ++c) v[c] = __hip_atomic_load(acc + min(c, chunks - 1) * 32, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        v[C] = fresh(gate);
        ml[0] = fresh(m0); ml[1] = fresh(m0 + 1);
        if constexpr (C > 32) { ml[2] = fresh(m1); ml[3] = fresh(m1 + 1); }
        uint32_t m = 0;
        #pragma unroll
        for (int i = 0; i <= C; ++i) m = m > v[i] ? m : v[i];
        #pragma unroll
        for (uint32_t q : ml) m = m > q ? m : q;
        if (!any_lane(m == EMPTY) || wait.over()) break;
    }
    float m[2] = {(int)lane < chunks ? as_f(ml[0]) : -FLT_MAX, -FLT_MAX}, l[2] = {(int)lane < chunks ? as_f(ml[1]) : 0.f, 0.f};
    if constexpr (C > 32) { if ((int)lane + 32 < chunks) { m[1] = as_f(ml[2]); l[1] = as_f(ml[3]); } }
    const float top = wave_max(fmaxf(m[0], m[1])), w0 = m[0] > -FLT_MAX ? expf(m[0] - top) : 0.f, w1 = m[1] > -FLT_MAX ? expf(m[1] - top) : 0.f;
    const float sum = wave_sum(w0 * l[0]) + wave_sum(w1 * l[1]);
    float y = 0.f;
    #pragma unroll
    for (int c = 0; c < C; ++c) { const float w = as_f(from_lane(as_u(c < 32 ? w0 : w1), c & 31)); if (c < chunks) y = fmaf(w, as_f(v[c]), y); }
    put_block((sum > 0.f ? y / sum : 0.f) * as_f(v[C]), lane, out.x + t * 4096 + h * 256 + wave * 32, out.s + t * 128 + h * 8 + wave);
    meet();  // all the waves have seen that they are there
    #pragma unroll 1
    for (int c = 0; c < chunks; ++c) { acc[c * 32] = EMPTY; __asm__ volatile("" ::: "memory"); }
#endif
}

// A long context, first half of the choice: how well each block of four cells answers the four queries of the index, sum of max(0, q . key). One group = 128 blocks, a wave = 16.
// pooled [blocks]: nothing may be there behind them. raw: k_small's output, the queries after the 128 keys. fresh_keys: the blocks this very step completes. scores [t][most].
template <int T>
__global__ void __launch_bounds__(256) k_scores(const float* pooled, int blocks, const uint32_t* raw, int stride, const float* gamma, const uint32_t* rope, const uint32_t* fresh_keys, const Step* step, uint32_t tag, uint32_t* scores, int most, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), first = (blockIdx.x * 8 + wave) * 16;
    Wait wait(stop, 0x160000 + blockIdx.x);
    my_turn(wait, turn, wave);
    u32x4 k[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) k[i] = weight_far<u32x4>(pooled + (size_t)min(first + i, (uint32_t)blocks - 1u) * 128, lane * 16);
    const u32x4 gm = weight<u32x4>(gamma, lane * 16);
    loaded(wait, turn, wave);
    watch(wait, raw + ((T - 1) * 2 + 1) * stride + 639, wave);
    wait_tag(wait, &step->tag, tag);
    const uint32_t pos = poll32(&step->pos);
    #pragma unroll 1
    for (uint32_t done = pos | 3u; done < pos + T; done += 4) {  // the last cell of a block
        if ((done >> 2) - first >= 16u) continue;
        const uint32_t* p = fresh_keys + (done - pos) * 128 + lane * 4;
        const void* const at[4] = {p, p + 1, p + 2, p + 3};
        uint32_t v[4];
        wait_lanes<4>(wait, at, v);
        #pragma unroll
        for (uint32_t i = 0; i < 16; ++i) if (i == (done >> 2) - first) k[i] = {v[0], v[1], v[2], v[3]};
    }
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        float q[4][4], c[4], s[4];
        const uint32_t *const p0 = raw + t * 2 * stride, *const p1 = p0 + stride, *const r = rope + t * 64;
        for (;;) {
            u32x4 a[4], b[4], o[2];
            uint32_t m = 0;
            __asm__ volatile("global_load_b128 %0, %10, %12 offset:512 glc dlc\n global_load_b128 %1, %10, %12 offset:1024 glc dlc\n global_load_b128 %2, %10, %12 offset:1536 glc dlc\n global_load_b128 %3, %10, %12 offset:2048 glc dlc\n"
                             "global_load_b128 %4, %10, %13 offset:512 glc dlc\n global_load_b128 %5, %10, %13 offset:1024 glc dlc\n global_load_b128 %6, %10, %13 offset:1536 glc dlc\n global_load_b128 %7, %10, %13 offset:2048 glc dlc\n"
                             "global_load_b128 %8, %11, %14 glc dlc\n global_load_b128 %9, %11, %14 offset:128 glc dlc\n s_waitcnt vmcnt(0)"
                             : "=&v"(a[0]), "=&v"(a[1]), "=&v"(a[2]), "=&v"(a[3]), "=&v"(b[0]), "=&v"(b[1]), "=&v"(b[2]), "=&v"(b[3]), "=&v"(o[0]), "=&v"(o[1])
                             : "v"(lane * 16), "v"((lane & 7) * 16), "s"(p0), "s"(p1), "s"(r) : "memory");
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int h = 0; h < 4; ++h) { m = m > a[h][j] ? m : a[h][j]; m = m > b[h][j] ? m : b[h][j]; q[h][j] = as_f(a[h][j]) + as_f(b[h][j]); }
                m = m > o[0][j] ? m : o[0][j]; m = m > o[1][j] ? m : o[1][j]; c[j] = as_f(o[0][j]); s[j] = as_f(o[1][j]);
            }
            if (!any_lane(m == EMPTY) || wait.over()) break;
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float a = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) a = fmaf(q[h][j], q[h][j], a);
            const float n = rsqrtf(wave_sum(a) * (1.f / 128.f) + 1e-6f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {  // dimension 4 lane + j; the first 64 are turned, in pairs 32 apart
                const float x = (n * q[h][j]) * as_f(gm[j]), o = swap_xor<8>(x), y = lane < 8 ? turn_low(x, o, c[j], s[j]) : turn_high(o, x, c[j], s[j]);
                q[h][j] = lane < 16 ? y : x;
            }
        }
        float total = 0.f;
        #pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
            float sum[32];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float a = q[r2 * 2 + h][0] * as_f(k[i].x);
                    a = fmaf(q[r2 * 2 + h][1], as_f(k[i].y), a); a = fmaf(q[r2 * 2 + h][2], as_f(k[i].z), a); a = fmaf(q[r2 * 2 + h][3], as_f(k[i].w), a);
                    sum[h * 16 + i] = a;
                }
            }
            const float a = fmaxf(turn_sum32(sum, lane), 0.f), b = swap16(a);
            total = r2 == 0 ? a + b : (total + a) + b;
        }
        if (lane < 16) put<uint32_t>(scores + t * most + first + lane, as_u(total) & 0x7FFFFFFFu);
    }
#endif
}

#if Q4R_CARD
// A choice among up to 8192 values, 0 where there is none, by fours in the LDS. A lane has `each` fours in a row, from me * each on, two at least and an even number: the order of the lanes is that of
// the values. The larger one comes first, among equal ones the first.
template <int Q, class F> Q4R_FN void each_value(const u32x4 (&v)[Q], uint32_t each, F f) {
    #pragma unroll 1
    for (uint32_t i = 0; i < each; i += 2) {
        const uint32_t at = threadIdx.x * each + i;
        const u32x4 a = v[at], b = v[at + 1];
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) f(j < 4 ? a[j & 3] : b[j & 3], at * 4 + j);
    }
}
Q4R_FN uint32_t fours(uint32_t n) { return 2 * ((n + 2047) >> 11); }
Q4R_FN void one_more(uint32_t* bin) { (void)__hip_atomic_fetch_add(bin, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
struct Cut { uint32_t value, at; };  // the value of rank 512, from 0, and its place
// What the group needs for it, besides the values
struct Desk { uint32_t bins[2048 + 32], room[8], found[3]; u32x2 list[256 + 8]; };
// Counts the values in 2048 bins as wide as each other, lists those of the bin where rank 512 is, a few, and ranks them. When they are too many, equal ones mostly: by their bits, from the top down.
template <int Q> Q4R_FN Cut cut_of(const u32x4 (&v)[Q], uint32_t each, Desk& d, uint32_t lane, uint32_t wave) {
    const uint32_t me = threadIdx.x;
    auto empty = [&] {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) d.bins[me * 8 + i] = 0;
    };
    // The bin of rank 512, from the highest one down, and how many values are above it: found[0], found[2]. above: those that are in no bin. Bin 0 has all the rest, nobody counts them.
    auto cross = [&](uint32_t above) {
        uint32_t n[8], sum = 0;
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) { n[i] = d.bins[2047 - (me * 8 + i)]; if (i == 7) n[i] = me == 255 ? 1u << 20 : n[i]; sum += n[i]; }
        uint32_t b = above + group_before(sum, lane, wave, d.room), at = 0;
        if (b <= 512u && b + sum > 512u) {
            #pragma unroll
            for (uint32_t i = 0; i < 7; ++i) if (at == i && b + n[i] <= 512u) { b += n[i]; at = i + 1; }
            d.found[0] = 2047 - (me * 8 + at); d.found[2] = b;
        }
        meet();
    };
    float m = 0.f;
    each_value(v, each, [&](uint32_t x, uint32_t) { m = fmaxf(m, as_f(x)); });
    m = wave_max(m);
    if (lane == 0) d.room[wave] = as_u(m);
    empty();
    if (me == 0) d.found[1] = 0;
    meet();
    #pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, as_f(d.room[i]));
    const float scale = m > 1e-30f ? 2047.f * __builtin_amdgcn_rcpf(m) : 0.f;
    auto bin_of = [&](uint32_t x) { return min((uint32_t)(as_f(x) * scale), 2047u); };
    each_value(v, each, [&](uint32_t x, uint32_t) { const uint32_t b = bin_of(x); one_more(&d.bins[b ? b : 2048 + lane]); });  // many lanes on one word take turns
    meet();
    cross(0);
    const uint32_t bin = same(d.found[0]), above = same(d.found[2]);
    each_value(v, each, [&](uint32_t x, uint32_t at) {
        if (bin_of(x) != bin) return;
        const uint32_t k = __hip_atomic_fetch_add(&d.found[1], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        if (k < 256u) d.list[k] = u32x2{x, at};
    });
    meet();
    const uint32_t n = same(d.found[1]);
    if (n <= 256u) {
        if (me < n) {
            const u32x2 mine = d.list[me];
            uint32_t r = above;
            #pragma unroll 1
            for (uint32_t i = 0; i < n; i += 8) {
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j) { const u32x2 o = d.list[i + j]; r += i + j < n && (o.x > mine.x || (o.x == mine.x && o.y < mine.y)); }
            }
            if (r == 512u) { d.found[0] = mine.x; d.found[2] = mine.y; }
        }
        meet();
        return {same(d.found[0]), same(d.found[2])};
    }
    uint32_t top = 0, over = 0, equal = 0;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int before = pass == 0 ? 31 : pass == 1 ? 20 : 9, shift = pass == 0 ? 20 : pass == 1 ? 9 : 0;
        const uint32_t mask = pass == 2 ? 511u : 2047u;
        empty();
        meet();
        each_value(v, each, [&](uint32_t x, uint32_t) { if ((x >> before) == top) one_more(&d.bins[(x >> shift) & mask]); });
        meet();
        cross(over);
        top = top << (before - shift) | same(d.found[0]); over = same(d.found[2]);
    }
    each_value(v, each, [&](uint32_t x, uint32_t) { equal += x == top; });
    uint32_t r = over + group_before(equal, lane, wave, d.room);
    each_value(v, each, [&](uint32_t x, uint32_t at) { if (x == top) { if (r == 512u) { d.found[0] = top; d.found[2] = at; } ++r; } });
    meet();
    return {same(d.found[0]), same(d.found[2])};
}
// Made up values for the first turn (again())
template <int Q> Q4R_FN void rehearse(u32x4 (&v)[Q]) {
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        u32x4 x;
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) x[j] = as_u(1.f + (float)((((threadIdx.x * 2 + i) * 4 + j) * 37) & 2047));
        v[threadIdx.x * 2 + i] = x;
    }
}
// The scores of n blocks in a row, plus 1: the zeros behind them come last. last: the one to watch.
template <int Q> Q4R_FN void take_scores(Wait& w, const uint32_t* from, int n, const uint32_t* last, uint32_t each, uint32_t wave, u32x4 (&v)[Q]) {
    watch(w, last, wave);
    const uint32_t first = threadIdx.x * each;
    const int here = min(n - (int)(first * 4), (int)each * 4);
    const uint32_t off = here > 0 ? first * 16 : 0u;
    u32x4 q[8];
    for (;;) {
        __asm__ volatile("global_load_b128 %0, %8, %9 glc dlc\n global_load_b128 %1, %8, %9 offset:16 glc dlc\n global_load_b128 %2, %8, %9 offset:32 glc dlc\n global_load_b128 %3, %8, %9 offset:48 glc dlc\n"
                         "global_load_b128 %4, %8, %9 offset:64 glc dlc\n global_load_b128 %5, %8, %9 offset:80 glc dlc\n global_load_b128 %6, %8, %9 offset:96 glc dlc\n global_load_b128 %7, %8, %9 offset:112 glc dlc\n"
                         "s_waitcnt vmcnt(0)"
                         : "=&v"(q[0]), "=&v"(q[1]), "=&v"(q[2]), "=&v"(q[3]), "=&v"(q[4]), "=&v"(q[5]), "=&v"(q[6]), "=&v"(q[7]) : "v"(off), "s"(from) : "memory");
        bool late = false;
        #pragma unroll
        for (int i = 0; i < 32; ++i) late |= i < here && q[i >> 2][i & 3] == EMPTY;
        if (!any_lane(late) || w.over()) break;
    }
    w.seen();
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        u32x4 x;
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) x[j] = (int)(i * 4 + j) < here ? q[i][j] + 1u : 0u;
        if (i < each) v[first + i] = x;
    }
}
#endif
// Second half: the cells of the token. Up to MOST_CELLS cells: all of them. Beyond: the cells after the last whole block, the 512 best blocks, and of the next one as many cells as are missing
// to MOST_CELLS; equal scores: the first block.
// With more than PART blocks, first the BEST best ones of each part: only they can be among those of the whole. One group per token and part. sifted [t][parts][BEST]: {block, its score plus 1} in
// the order of the blocks, zeros when the part has fewer. One more part behind them: where the rehearsal writes.
__global__ void __launch_bounds__(256) k_sift(const uint32_t* scores, int most, int parts, const Step* step, uint32_t tag, uint32_t* sifted, uint32_t* stop) {
#if Q4R_CARD
    __shared__ u32x4 v[2048];
    __shared__ Desk desk;
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), t = blockIdx.x / parts, part = blockIdx.x % parts;
    Wait wait(stop, 0x1C0000 + blockIdx.x);
    #pragma unroll 1
    for (uint32_t real = 0; real < 2; ++real) {
        again(real);
        uint32_t each = 2;
        if (real == 0) rehearse(v);
        else {
            wait_tag(wait, &step->tag, tag);
            const int blocks = (int)((poll32(&step->pos) + t + 1) >> 2), first = part * PART, n = max(min(blocks - first, PART), 0);
            const uint32_t* const from = scores + t * most;
            each = fours(n ? n : 1);
            take_scores(wait, from + first, n, from + min(first + PART, blocks) - 1, each, wave, v);
        }
        meet();
        const Cut c = cut_of(v, each, desk, lane, wave);
        auto stays = [&](uint32_t x, uint32_t at) { return x > c.value || (x == c.value && at <= c.at); };
        uint32_t n = 0;
        each_value(v, each, [&](uint32_t x, uint32_t at) { n += stays(x, at); });
        uint32_t* to = sifted + ((real ? blockIdx.x : gridDim.x) * BEST + group_before(n, lane, wave, desk.room)) * 2;
        each_value(v, each, [&](uint32_t x, uint32_t at) { if (stays(x, at)) { put<u32x2>(to, u32x2{x ? part * PART + at : 0u, x}); to += 2; } });
        meet();
    }
#endif
}
// The choice itself: among the scores [t][most] of one part at most, or among what k_sift left of several. One group per token; the order of ids: blocks in order, then the cut one, then the last cells.
// ids [t][SLOTS], and as much behind them for the rehearsal.
template <bool SIFTED>
__global__ void __launch_bounds__(256) k_select(const uint32_t* from, int most, int parts, const Step* step, uint32_t tag, uint32_t* ids, uint32_t* stop) {
#if Q4R_CARD
    constexpr int Q = SIFTED ? 1536 : 2048;  // eight parts leave 4104
    __shared__ u32x4 v[Q];
    __shared__ u32x4 names[SIFTED ? Q / 2 : 1];  // the block of each value, 16 bits
    __shared__ Desk desk;
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), t = blockIdx.x, me = threadIdx.x;
    Wait wait(stop, 0x170000 + t);
    uint32_t n_kv = MOST_CELLS + 1;
    #pragma unroll 1
    for (uint32_t real = 0; real < 2; ++real) {
        again(real);
        uint32_t each = 2;
        uint32_t* const to = ids + (real ? t : gridDim.x) * SLOTS;
        if (real == 0) rehearse(v);
        else {
            wait_tag(wait, &step->tag, tag);
            n_kv = poll32(&step->pos) + t + 1;
            if (n_kv <= (uint32_t)MOST_CELLS) {
                for (uint32_t i = me; i < (uint32_t)SLOTS; i += 256) { const int n = (int)n_kv - (int)(i * 4); put<uint32_t>(to + i, n <= 0 ? 0u : i | (uint32_t)(n > 4 ? 4 : n) << 24); }
                return;
            }
            const uint32_t blocks = n_kv >> 2;
            if constexpr (SIFTED) {
                const uint32_t all = parts * BEST, first = me * (each = fours(all));
                const int here = min((int)all - (int)(first * 4), (int)each * 4);
                const uint32_t off = (here > 0 ? first : 0u) * 32;
                const uint32_t* const mine = from + t * all * 2;
                watch(wait, mine + all * 2 - 1, wave);
                u32x4 q[12];
                for (;;) {
                    __asm__ volatile("global_load_b128 %0, %12, %13 glc dlc\n global_load_b128 %1, %12, %13 offset:16 glc dlc\n global_load_b128 %2, %12, %13 offset:32 glc dlc\n global_load_b128 %3, %12, %13 offset:48 glc dlc\n"
                                     "global_load_b128 %4, %12, %13 offset:64 glc dlc\n global_load_b128 %5, %12, %13 offset:80 glc dlc\n global_load_b128 %6, %12, %13 offset:96 glc dlc\n global_load_b128 %7, %12, %13 offset:112 glc dlc\n"
                                     "global_load_b128 %8, %12, %13 offset:128 glc dlc\n global_load_b128 %9, %12, %13 offset:144 glc dlc\n global_load_b128 %10, %12, %13 offset:160 glc dlc\n global_load_b128 %11, %12, %13 offset:176 glc dlc\n"
                                     "s_waitcnt vmcnt(0)"
                                     : "=&v"(q[0]), "=&v"(q[1]), "=&v"(q[2]), "=&v"(q[3]), "=&v"(q[4]), "=&v"(q[5]), "=&v"(q[6]), "=&v"(q[7]), "=&v"(q[8]), "=&v"(q[9]), "=&v"(q[10]), "=&v"(q[11]) : "v"(off), "s"(mine) : "memory");
                    bool late = false;
                    #pragma unroll
                    for (int i = 0; i < 24; ++i) late |= i < here && (q[i >> 1][(i & 1) * 2] == EMPTY || q[i >> 1][(i & 1) * 2 + 1] == EMPTY);
                    if (!any_lane(late) || wait.over()) break;
                }
                wait.seen();
                #pragma unroll
                for (uint32_t i = 0; i < 6; ++i) {
                    u32x4 x; uint32_t id[4];
                    #pragma unroll
                    for (uint32_t j = 0; j < 4; ++j) { const uint32_t k = i * 4 + j; id[j] = q[k >> 1][(k & 1) * 2] & 0xFFFFu; x[j] = (int)k < here ? q[k >> 1][(k & 1) * 2 + 1] : 0u; }
                    if (i < each) { v[first + i] = x; reinterpret_cast<u32x2*>(names)[first + i] = u32x2{id[0] | id[1] << 16, id[2] | id[3] << 16}; }
                }
            } else {
                each = fours(blocks);
                take_scores(wait, from + t * most, (int)blocks, from + t * most + blocks - 1, each, wave, v);
            }
        }
        meet();
        const Cut c = cut_of(v, each, desk, lane, wave);
        const uint32_t blocks = n_kv >> 2, tail = n_kv & 3u;
        auto stays = [&](uint32_t x, uint32_t at) { return x > c.value || (x == c.value && at < c.at); };
        uint32_t n = 0;
        each_value(v, each, [&](uint32_t x, uint32_t at) { n += stays(x, at); });
        uint32_t* out = to + group_before(n, lane, wave, desk.room);
        #pragma unroll 1
        for (uint32_t i = 0; i < each; i += 2) {
            const uint32_t at = me * each + i;
            const u32x4 a = v[at], b = v[at + 1];
            u32x4 m{};
            if constexpr (SIFTED) m = names[at >> 1];
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t x = j < 4 ? a[j & 3] : b[j & 3], id = SIFTED ? (j & 1 ? m[j >> 1] >> 16 : m[j >> 1] & 0xFFFFu) : at * 4 + j;
                if (stays(x, at * 4 + j)) put<uint32_t>(out++, id | 4u << 24);
                else if (at * 4 + j == c.at) put<uint32_t>(to + 512, id | (3u - tail) << 24);
            }
        }
        if (me == 0) put<uint32_t>(to + 513, (tail ? blocks : 0u) | tail << 24);
        if (me >= 2 && me < (uint32_t)SLOTS - 512u) put<uint32_t>(to + 512 + me, 0u);
        meet();
    }
#endif
}

// cos and sin of the positions of the step for the 32 rotated pairs: [t][cos, sin][32]. One group = one wave per token.
__global__ void __launch_bounds__(32) k_rope(const Step* step, uint32_t tag, float theta_scale, uint32_t* out, uint32_t* stop) {
#if Q4R_CARD
    Wait wait(stop, 0xF0000);
    wait_tag(wait, &step->tag, tag);
    const int p = threadIdx.x & 31, t = blockIdx.x;
    const float a = (float)(int)poll32(&step->cell[t]) * powf(theta_scale, (float)p);
    putf(out + t * 64 + p, cosf(a));
    putf(out + t * 64 + 32 + p, sinf(a));
#endif
}

// The index: the keys of the last cells (a ring by position), and for each four cells in a row their mean, normed and turned. One group of 128: one dimension each.
// raw [t][2 halves][stride]: k_small's output. fresh_keys [t][128]: the blocks this step completes, for the scores of this very step.
template <int T>
__global__ void __launch_bounds__(128) k_index_keep(const uint32_t* raw, int stride, const float* gamma, float theta_scale, const Step* step, uint32_t tag, float* ring, float* pooled, uint32_t* fresh_keys, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float values[128], ss[4];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), d = threadIdx.x;
    Wait wait(stop, 0x100000);
    wait_tag(wait, &step->tag, tag);
    const int pos = (int)poll32(&step->pos);
    float mine[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const void* const at[2] = {raw + t * 2 * stride + d, raw + (t * 2 + 1) * stride + d};
        uint32_t v[2];
        wait_lanes<2>(wait, at, v);
        mine[t] = (float)(_Float16)(as_f(v[0]) + as_f(v[1]));  // the cache keeps fp16 keys
        putf(ring + ((pos + t) & (RING - 1)) * 128 + d, mine[t]);
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const int cell = pos + t;
        if ((cell & 3) != 3) continue;
        float s = 0.f;
        #pragma unroll
        for (int j = 3; j >= 0; --j) {
            float x = 0.f;
            if (t - j < 0) x = as_f(fresh(ring + ((cell - j) & (RING - 1)) * 128 + d));
            else {
                #pragma unroll
                for (int i = 0; i < T; ++i) if (i == t - j) x = mine[i];
            }
            s = j == 3 ? x : s + x;
        }
        const float mean = 0.25f * s, a = wave_sum(mean * mean);
        if (lane == 0) ss[wave] = a;
        meet();
        const float y = (rsqrtf((((ss[0] + ss[1]) + ss[2]) + ss[3]) / 128.f + 1e-6f) * mean) * gamma[d];
        values[d] = y;
        meet();
        float o = y;
        if (d < 64) {
            const int p = d & 31;
            const float angle = (float)(cell - 3) * powf(theta_scale, (float)p), c = cosf(angle), sn = sinf(angle);
            o = d < 32 ? turn_low(values[p], values[p + 32], c, sn) : turn_high(values[p], values[p + 32], c, sn);
        }
        putf(pooled + (size_t)(cell >> 2) * 128 + d, o);
        putf(fresh_keys + t * 128 + d, o);
        meet();
    }
#endif
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
