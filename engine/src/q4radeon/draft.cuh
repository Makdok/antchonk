// draft.cuh - the drafter (the extra layer of the model) right behind a step, without the host: which tokens of the step hold, then one guess per pass from the streams of the last one that does.
// The rest of a pass is the kernels of the other layers.
#pragma once
#include "moe.cuh"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {  // each compilation unit has its own kernels

struct Known { uint32_t t[WIDEST - 1]; };

// The tokens of a step are guesses, all but the first. They hold as long as each one is what the model chose behind the one before it. One wave.
// mail: what the next step, number `next`, starts with (k_begin). Its first token is the choice behind the last one that holds; behind it the guesses: those `known`, or EMPTY and the passes add them.
// passes [width - 1], PASSES at most: the place of each pass in the conversation. The first one also takes what the drafter has not seen yet: at its place 0 the last token that holds, which the guess goes on from, then
// those before it; a place for nothing has the cell -1. order: the rows of the step in that order, then the tokens the model chose behind them. said: the ring of the last tokens (k_begin).
__global__ void __launch_bounds__(32) k_accept(const uint32_t* picked, const uint32_t* tokens, int T, const Step* step, uint32_t tag, uint32_t next, uint32_t* mail, int width, Known known, Step* passes, uint32_t* order, uint32_t* said, uint32_t* stop) {
#if Q4R_CARD
    Wait wait(stop, 0x180000);
    uint32_t last = wait32(wait, picked);
    int a = 0;
    #pragma unroll 1
    for (int t = 1; t < T; ++t) {
        const uint32_t guess = wait32(wait, tokens + t), then = wait32(wait, picked + t);
        if (a == t - 1 && guess == last) { a = t; last = then; }
    }
    wait_tag(wait, &step->tag, tag);
    const int pos = (int)poll32(&step->pos) + a;  // the last token that holds
    if (threadIdx.x != 0) return;
    put<uint32_t>(said + ((pos + 1) & (SAID - 1)), last);
    put<uint32_t>(mail + 1, pos + 1); put<uint32_t>(mail + 2, a + 1); put<uint32_t>(mail + 3, width); put<uint32_t>(mail + 4, last);
    #pragma unroll 1
    for (int i = 1; i < WIDEST; ++i) if (known.t[i - 1] != EMPTY) put<uint32_t>(mail + 4 + i, known.t[i - 1]);
    #pragma unroll 1
    for (int i = 0; i < T; ++i) { const int row = i == 0 ? a : i - 1; put<uint32_t>(order + T + i, fresh(picked + row)); put<uint32_t>(order + i, row); }
    #pragma unroll 1
    for (int j = 0; j < width - 1 && j < PASSES; ++j) {
        put<uint32_t>(&passes[j].pos, pos + j);
        #pragma unroll 1
        for (int i = 0; i < WIDEST; ++i) put<uint32_t>(&passes[j].cell[i], i == 0 ? pos + j : j == 0 && i <= a ? pos - a + i - 1 : -1);
        written();
        put<uint32_t>(&passes[j].tag, tag);
    }
    written();
    put<uint32_t>(mail, next);
#endif
}

// The four streams of a row, normed together. One group per token, a lane has 32 values 32 places apart. from [rows][8192]: the streams. order: the row of each token, or nullptr: row 0.
__global__ void __launch_bounds__(256) k_draft_streams(const float* norm, const uint32_t* order, const uint32_t* from, DraftIn out, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float sums[8];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), t = blockIdx.x, at = wave * 1024 + lane;
    Wait wait(stop, 0x190000 + t);
    float g[32], r[32], a = 0.f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) g[j] = weight<float>(norm, at * 4, j * 128);
    const uint32_t row = order ? wait32(wait, order + t) & (WIDEST - 1) : 0u;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const uint32_t* const p = from + row * 8192 + at + j * 32;
        const void* const eight[8] = {p, p + 32, p + 64, p + 96, p + 128, p + 160, p + 192, p + 224};
        uint32_t v[8];
        wait_lanes<8>(wait, eight, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[j + i] = as_f(v[i]);
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) a = fmaf(r[j], r[j], a);
    a = wave_sum(a);
    if (lane == 0) sums[wave] = a;
    meet();
    a = sums[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) a += sums[i];
    const float n = rsqrtf(a * (1.f / 8192.f) + 1e-6f);
    #pragma unroll
    for (int j = 0; j < 32; ++j) put_block((r[j] * n) * g[j], lane, out.x + t * 10240 + (wave * 32 + j) * 32, out.s + t * 320 + wave * 32 + j);
#endif
}
// The row of the token in the embedding (k_embed), normed. One group per token, a lane has 8 values 32 places apart.
__global__ void __launch_bounds__(256) k_draft_token(const uint8_t* table, uint32_t vocab, const uint32_t* tokens, const float* norm, DraftIn out, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float sums[8];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), t = blockIdx.x, at = wave * 256 + lane;
    Wait wait(stop, 0x1A0000 + t);
    float g[8], r[8], a = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) g[j] = weight<float>(norm, at * 4, j * 128);
    const uint32_t token = min(wait32(wait, tokens + t), vocab - 1);
    const Q4R_MEM uint8_t* const row = in_mem<uint8_t>(table) + (size_t)token * 1152 + wave * 144;
    uint32_t d[8], q[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { d[j] = *(const Q4R_MEM uint16_t*)(row + j * 18); q[j] = row[j * 18 + 2 + (lane & 15)]; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { r[j] = half_lo(d[j]) * (float)(int)(int8_t)iq4_bytes(q[j] >> ((lane & 16) ? 4 : 0) & 15u); a = fmaf(r[j], r[j], a); }
    a = wave_sum(a);
    if (lane == 0) sums[wave] = a;
    meet();
    a = sums[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) a += sums[i];
    const float n = rsqrtf(a * (1.f / 2048.f) + 1e-6f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) put_block((r[j] * n) * g[j], lane, out.x + t * 10240 + 8192 + (wave * 8 + j) * 32, out.s + t * 320 + 256 + wave * 8 + j);
#endif
}

// The streams of the drafter: each of the four through one matrix, plus the token through the other (Q8_0, 2048 x 2048). One group = 32 rows, a wave = 256 columns: 64 groups.
template <int T>
__global__ void __launch_bounds__(256) k_draft_mix(const uint8_t* hidden, const uint8_t* embedding, DraftIn in, const float* next_norm, Streams next, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[5][8][32];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), db = blockIdx.x, off = Slab<DENSE>::at(db, wave, 8, lane);
    Wait wait(stop, 0x1B0000 + db);
    my_turn(wait, turn, wave);
    Slab<DENSE> h, e;
    load_slab(h, hidden, off);
    load_slab(e, embedding, off);
    const float gamma = weight<float>(next_norm, ((wave & 3) * 2048 + db * 32 + lane) * 4);
    loaded(wait, turn, wave);
    ready(h); ready(e);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {  // the waves that put the parts of a token together have read them before anybody comes past this wait
        watch(wait, in.s + t * 320 + 255, wave);
        Slice x; Spare ahead[5];
        wait_slices<5>(wait, in.x + t * 10240 + wave * 256, 2048, in.s + t * 320 + wave * 8, 64, lane, x, ahead);
        #pragma unroll 1
        for (int i = 0; i < 5; ++i) {
            anew(h); anew(e);
            if (i > 0) move_in(x, ahead[0]);
            float y;
            if (i == 4) y = slab_dot(e, x); else y = slab_dot(h, x);
            part[i][wave][lane] = y;
            forward(ahead);
        }
        meet();
        if (wave >= 4) continue;
        float y = 0.f, z = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { y += part[wave][k][lane]; z += part[4][k][lane]; }
        write_stream({0.f, 1.f}, y + z, lane, t, wave, db, gamma, next, nullptr);
    }
#endif
}

// Rows of BF16 as Q8_0 blocks, once: the gates of the drafter then go through the kernels of the other layers. One wave per block.
__global__ void __launch_bounds__(256) k_to_q8(const uint16_t* from, uint8_t* to, uint32_t blocks) {
#if Q4R_CARD
    const uint32_t lane = threadIdx.x & 31;
    for (uint32_t b = blockIdx.x * 8 + (threadIdx.x >> 5); b < blocks; b += gridDim.x * 8) {
        const float v = as_f((uint32_t)from[(size_t)b * 32 + lane] << 16), d = wave_max(fabsf(v)) * (1.f / 127.f);
        uint8_t* const p = to + (size_t)b * 34;
        p[2 + lane] = (uint8_t)(int)__builtin_rintf(d > 0.f ? v / d : 0.f);
        if (lane == 0) *reinterpret_cast<_Float16*>(p) = (_Float16)d;
    }
#endif
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
