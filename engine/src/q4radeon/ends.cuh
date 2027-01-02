// ends.cuh - before the first layer and after the last one: the embedding, the n-gram block of layer 1, the head. The choice of the token: sieve.cuh.
#pragma once
#include "moe.cuh"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {  // each compilation unit has its own kernels

// Fills the places with what no stage ever writes
__global__ void __launch_bounds__(256) k_clear(uint32_t* b, uint32_t nb, uint32_t* w, uint32_t nw) {
#if Q4R_CARD
    const uint32_t i = blockIdx.x * 1024 + threadIdx.x * 4, step = gridDim.x * 1024;
    const u32x4 e8 = {EMPTY8, EMPTY8, EMPTY8, EMPTY8}, e = {EMPTY, EMPTY, EMPTY, EMPTY};
    for (uint32_t j = i; j < nb; j += step) put<u32x4>(b + j, e8);
    for (uint32_t j = i; j < nw; j += step) put<u32x4>(w + j, e);
#endif
}

// The streams as they are in memory, handed over to the next read. One group = one wave = 32 values of one stream of one token: [t][4][64].
__global__ void __launch_bounds__(32) k_streams(const float* streams, const float* norm, Streams next) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, db = blockIdx.x & 63, c = (blockIdx.x >> 6) & 3, t = blockIdx.x >> 8, at = c * 2048 + db * 32 + lane;
    write_stream({0.f, 1.f}, streams[t * 8192 + at], lane, t, c, db, norm[at], next, nullptr);
#endif
}

// The four streams at the start of a step: the row of the token (IQ4_NL: {fp16 scale, 32 codes of 4 bits} per 32 values), which stays in the memory of the host.
// One group = one wave = 32 values: [t][64].
__global__ void __launch_bounds__(32) k_embed(const uint8_t* table, uint32_t vocab, const uint32_t* tokens, const float* norm, Streams next, uint32_t* stop) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31, db = blockIdx.x & 63, t = blockIdx.x >> 6;
    float gamma[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) gamma[c] = weight<float>(norm, (db * 32 + lane) * 4 + c * 8192u);
    Wait wait(stop, 0x110000 + blockIdx.x);
    const uint32_t token = min(wait32(wait, tokens + t), vocab - 1);
    const Q4R_MEM uint8_t* b = in_mem<uint8_t>(table) + (size_t)token * 1152 + db * 18;
    const float d = half_lo(*(const Q4R_MEM uint16_t*)b);
    const uint32_t q = b[2 + (lane & 15)] >> ((lane & 16) ? 4 : 0) & 15u;
    const float r = d * (float)(int)(int8_t)iq4_bytes(q);
    #pragma unroll
    for (int c = 0; c < 4; ++c) write_stream({0.f, 1.f}, r, lane, t, c, db, gamma[c], next, nullptr);
#endif
}

// Words the host writes during the step (EMPTY before), brought next to the kernels. One group = one wave = 32 words.
__global__ void __launch_bounds__(32) k_fetch(const uint32_t* host, uint32_t* out, uint32_t* stop) {
#if Q4R_CARD
    const uint32_t i = blockIdx.x * 32 + threadIdx.x;
    Wait wait(stop, 0x120000 + blockIdx.x);
    const void* const at[1] = {host + i};
    uint32_t v[1];
    wait_lanes<1>(wait, at, v);
    put<uint32_t>(out + i, v[0]);
#endif
}

// The n-gram block, between layer 0 and layer 1: key and value (proj [t][2 halves][10240], k_small's output: 8192 and 2048) of the n-gram row, one gate per stream, a convolution over the rows
// 9, 6 and 3 tokens back, and the streams (from). One group = one stream of one token: [t][4], a wave = 8 blocks of 32 values. rows [t][8192]: what this step adds to the ring.
template <int T>
__global__ void __launch_bounds__(256) k_ple(PleW w, const uint32_t* proj, const uint32_t* from, const Step* step, uint32_t tag, float* ring, uint32_t* rows, const float* next_norm, Streams next, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float sums[8][3], more[8];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), c = blockIdx.x & 3, t = blockIdx.x >> 2, d = wave * 256 + lane, at = c * 2048 + d;
    Wait wait(stop, 0x130000 + blockIdx.x);
    my_turn(wait, turn, wave);
    float gk[8], gq[8], gc[8], gn[8], r[8], key[8], val[8];
    u32x2 tap[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { gk[j] = weight<float>(w.norm_key, at * 4, j * 128); gq[j] = weight<float>(w.norm_query, at * 4, j * 128); gc[j] = weight<float>(w.norm_conv, at * 4, j * 128); gn[j] = weight<float>(next_norm, at * 4, j * 128); tap[j] = weight<u32x2>(w.conv, at * 8, j * 256); }
    loaded(wait, turn, wave);
    wait_tag(wait, &step->tag, tag);
    const int pos = (int)poll32(&step->pos) + (int)t;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t* p = proj + t * 20480 + at + j * 32, *q = proj + t * 20480 + 8192 + d + j * 32;
        const void* const five[5] = {p, p + 10240, q, q + 10240, from + t * 8192 + at + j * 32};
        uint32_t v[5];
        wait_lanes<5>(wait, five, v);
        key[j] = as_f(v[0]) + as_f(v[1]); val[j] = as_f(v[2]) + as_f(v[3]);
        r[j] = as_f(v[4]);
    }
    float a = 0.f, b = 0.f, e = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { a = fmaf(key[j], key[j], a); b = fmaf(r[j], r[j], b); e = fmaf(key[j] * gk[j], r[j] * gq[j], e); }
    a = wave_sum(a); b = wave_sum(b); e = wave_sum(e);
    if (lane == 0) { sums[wave][0] = a; sums[wave][1] = b; sums[wave][2] = e; }
    meet();
    a = sums[0][0]; b = sums[0][1]; e = sums[0][2];
    #pragma unroll
    for (int i = 1; i < 8; ++i) { a += sums[i][0]; b += sums[i][1]; e += sums[i][2]; }
    const float s = 0.02209708691207961f * ((e * rsqrtf(a * (1.f / 2048.f) + 1e-6f)) * rsqrtf(b * (1.f / 2048.f) + 1e-6f)), mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float gate = sigmoid(s > 0.f ? mag : s < 0.f ? -mag : 0.f);
    e = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { val[j] *= gate; e = fmaf(val[j], val[j], e); }
    e = wave_sum(e);
    if (lane == 0) more[wave] = e;
    meet();
    e = more[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) e += more[i];
    const float n = rsqrtf(e * (1.f / 2048.f) + 1e-6f);
    const auto back = [&](int tokens, uint32_t i) {  // the row so many tokens earlier: in the ring, or still to come when that is a token of this step
        if (tokens >= T || (int)t < tokens) return as_f(fresh(ring + (uint32_t)((pos - tokens) & (PLE_RING - 1)) * 8192 + i));
        const void* const one[1] = {rows + (t - tokens) * 8192 + i};
        uint32_t v[1];
        wait_lanes<1>(wait, one, v);
        return as_f(v[0]);
    };
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t i = at + j * 32, db = wave * 8 + j;
        const float row = (n * val[j]) * gc[j];
        float y = back(9, i) * half_lo(tap[j].x);
        y = fmaf(back(6, i), half_hi(tap[j].x), y);
        y = fmaf(back(3, i), half_lo(tap[j].y), y);
        y = fmaf(row, half_hi(tap[j].y), y);
        const float out = r[j] + fmaf(y, sigmoid(y), val[j]);
        putf(ring + (uint32_t)(pos & (PLE_RING - 1)) * 8192 + i, row);
        if (T > 3) putf(rows + t * 8192 + i, row);
        write_stream({0.f, 1.f}, out, lane, t, c, db, gn[j], next, nullptr);
    }
#endif
}

#if Q4R_CARD
// Rows of the head: Q6_K {128 bytes of low nibbles, 64 of high pairs, 16 scales, fp16 d} x 8, 1680 bytes. A lane has a row, any one, a wave one of its eight blocks of 256 columns.
struct Rows { uint32_t m[54]; };
Q4R_FN void load_rows(Rows& o, const uint8_t* w, uint32_t row, uint32_t wave) {
    const uint32_t off = row * 1680u + (wave * 210u & ~3u);
    #pragma unroll
    for (int i = 0; i < 13; ++i) { const u32x4 v = weight<u32x4>(w, off, i * 16); o.m[4 * i] = v.x; o.m[4 * i + 1] = v.y; o.m[4 * i + 2] = v.z; o.m[4 * i + 3] = v.w; }
    o.m[52] = weight<uint32_t>(w, off, 208); o.m[53] = 0;
}
Q4R_FN void align_rows(Rows& o, uint32_t wave) {
    if (wave & 1) {  // every other block starts two bytes after a word
        #pragma unroll
        for (int i = 0; i < 53; ++i) o.m[i] = __builtin_amdgcn_alignbit(o.m[i + 1], o.m[i], 16);
    }
}
Q4R_FN float rows_dot(const Rows& o, const Slice& x) {  // the eight blocks of a row are added in their order
    const uint32_t* const m = o.m;
    float y = 0.f;
    #pragma unroll
    for (int g = 0; g < 16; ++g) {  // 16 values under one scale: half g / 8, pair of bits (g / 2) % 4
        const int H = g >> 3, q = (g >> 1) & 3, lo = H * 16 + (q & 1) * 8 + (g & 1) * 4, hi = 32 + H * 8 + (g & 1) * 4;
        int a = 0, b = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t h = m[hi + k], code = ((q & 2 ? m[lo + k] >> 4 : m[lo + k]) & 0x0F0F0F0Fu) | ((q == 0 ? h << 4 : q == 1 ? h << 2 : q == 2 ? h : h >> 2) & 0x30303030u);
            a = dot4(code, word(x, g * 4 + k), a);
            b = dot4(0x01010101u, word(x, g * 4 + k), b);
        }
        const int sc = (int)(int8_t)(m[48 + (g >> 2)] >> (8 * (g & 3)));
        y = fmaf((float)((a - 32 * b) * sc), as_f(x.s[g >> 1]), y);
    }
    return y * half_lo(m[52]);
}
#endif
// All the logits [t][rows]. One group = 32 rows. best [t][groups][2]: the largest logit of each group and its row, once the others are there; or nullptr.
template <int T>
__global__ void __launch_bounds__(256) k_head(const uint8_t* w, Mixed in, uint32_t rows, float* logits, uint32_t* best, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[T][8][32];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), rb = blockIdx.x;
    Wait wait(stop, 0x140000 + (rb & 255));
    my_turn(wait, turn, wave);
    Rows m;
    load_rows(m, w, rb * 32 + lane, wave);
    loaded(wait, turn, wave);
    align_rows(m, wave);
    watch(wait, in.s + (T - 1) * 64 + 63, wave);
    Slice x; Spare ahead[T];
    wait_slices<T>(wait, in.x + wave * 256, 2048, in.s + wave * 8, 64, lane, x, ahead);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int i = 0; i < 53; ++i) anew(m.m[i]);
        if (t > 0) move_in(x, ahead[0]);
        part[t][wave][lane] = rows_dot(m, x);
        forward(ahead);
    }
    meet();
    if (wave >= T) return;
    const uint32_t row = rb * 32 + lane;
    float y = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) y += part[wave][i][lane];
    if (row < rows) putf(logits + (size_t)wave * rows + row, y);
    else y = -__builtin_inff();
    written();
    if (!best) return;
    const float top = wave_max(y);
    const uint32_t who = __builtin_ctz(__builtin_amdgcn_ballot_w32(y == top) | 0x80000000u);
    if (lane == 0) put<u32x2>(best + (wave * ((rows + 31) >> 5) + rb) * 2, u32x2{as_u(top), rb * 32 + who});
#endif
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
