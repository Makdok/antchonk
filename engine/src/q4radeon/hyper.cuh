// hyper.cuh - the hyper-connections: four residual streams read through a low-rank gate, and written back by every block.
#pragma once
#include "kit.cuh"
#include "shapes.hpp"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {  // each compilation unit has its own kernels

// low = W_down . x and inject = W_inject . x, x = the four streams times their gamma over their rms. One group = 32 rows x one stream: 9 x 4 groups, the last 4 for the injections (the head has
// none: 8 x 4).
// The rows are left split by stream: whoever reads them adds the four parts.
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_hyper_down(HyperW w, Streams in, uint32_t* low, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[8][32], sums[8];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), c = blockIdx.x & 3, rb = blockIdx.x >> 2;
    const bool inj = rb == 8;
    Wait wait(stop, 0x10000 + blockIdx.x);
    my_turn(wait, turn, wave);
    Slab<DENSE> m;
    load_slab(m, w.down, inj, m.at(rb, c * 8 + wave, 32, lane), w.inject, Slab<8>::at(0, c * 8 + wave, 32, lane & 3));
    loaded(wait, turn, wave);
    if (DENSE == 8 || !inj) ready(m);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        anew(m); anew_lane(lane);
        const uint32_t* const ss = in.ss + t * 256 + c * 64;
        watch(wait, ss + 63, wave);
        Slice x; uint32_t q;  // q: the sums of squares, lane & 7
        for (;;) {
            __asm__ volatile(Q4R_LOAD_SLICE("6", "7") "global_load_b32 %5, %8, %9 glc dlc\n s_waitcnt vmcnt(0) lgkmcnt(0)" : "=&s"(x.a), "=&s"(x.b), "=&s"(x.c), "=&s"(x.d), "=&s"(x.s), "=&v"(q)
                             : "s"(in.x + t * 8192 + c * 2048 + wave * 256), "s"(in.s + t * 256 + c * 64 + wave * 8), "v"((lane & 7) * 4), "s"(ss + wave * 8) : "memory");
            const bool there = !any_lane((int)q < 0);
            if ((arrived(x) && there) || wait.over()) break;
        }
        wait.seen();
        part[wave][lane] = slab_dot(m, x);
        float a = as_f(from_lane(q, 0));
        #pragma unroll
        for (int i = 1; i < 8; ++i) a += as_f(from_lane(q, i));
        if (lane == 0) sums[wave] = a;
        meet();
        if (wave != 1) continue;  // one wave puts the eight parts together, the others go to the next token
        float y = part[0][lane], all = sums[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) { y += part[i][lane]; all += sums[i]; }
        const float rs = fast_rsqrt(all * (1.f / N) + 1e-6f);
        uint32_t* const out = low + (t * 4 + c) * LOW_STRIDE;
        if (!inj) putf(out + rb * 32 + lane, y * (rs * 0.25f));
        else if (lane < 4) putf(out + 256 + lane, y * rs);
        if (rb == 0 && lane == 0) putf(out + 260, rs);
    }
#endif
}

// mixed = mean over the streams of x . sigmoid(W_up . silu(low)). One group = 2 x 32 columns of the result x four streams: 32 groups. from: the streams as they are [t][8192].
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_hyper_up(HyperW w, const uint32_t* from, const uint32_t* low, Mixed out, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ uint32_t lq[64], ls[8];
    __shared__ float part[8][32];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), c = wave & 3, row0 = c * 2048 + (blockIdx.x * 2 + (wave >> 2)) * 32;
    Wait wait(stop, 0x20000 + blockIdx.x);
    my_turn(wait, turn, wave);
    Slab<8> m;
    load_slab(m, w.up, (row0 + lane) * 272u);
    const float gamma = weight<float>(w.norm, (row0 + lane) * 4);
    loaded(wait, turn, wave);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        anew(m); anew_lane(lane);
        const uint32_t *const all = low + t * 4 * LOW_STRIDE, *const p = all + wave * 32 + lane;  // each wave makes 32 of the 256 low values
        watch(wait, all + 3 * LOW_STRIDE + 255, wave);
        const void* const at[6] = {p, p + LOW_STRIDE, p + 2 * LOW_STRIDE, p + 3 * LOW_STRIDE, from + t * 8192 + row0 + lane, all + c * LOW_STRIDE + 260};
        uint32_t v[6];
        wait_lanes<6>(wait, at, v);
        const float r = (as_f(v[4]) * gamma) * as_f(v[5]), a = ((as_f(v[0]) + as_f(v[1])) + as_f(v[2])) + as_f(v[3]), y = a * sigmoid(a), top = wave_max(fabsf(y));
        const uint32_t q = pack_bytes(y, code_scale_of(top), lane);
        if ((lane & 3) == 0) lq[wave * 8 + (lane >> 2)] = q;
        if (lane == 0) ls[wave] = as_u(top * (1.f / 127.f));
        meet();
        Slice x;
        move_in(x, {lq[lane], lq[32 + lane], ls[lane & 7]});
        part[wave][lane] = r * sigmoid(slab_dot(m, x));
        meet();
        const uint32_t h = wave - 1, d = blockIdx.x * 2 + h;
        if (h > 1) continue;
        const float z = (((part[4 * h][lane] + part[4 * h + 1][lane]) + part[4 * h + 2][lane]) + part[4 * h + 3][lane]) * 0.25f;
        putf(out.f + t * 2048 + d * 32 + lane, z);
        put_block(z, lane, out.x + t * 2048 + d * 32, out.s + t * 64 + d);
    }
#endif
}

#if Q4R_CARD
// What a block adds itself to: 32 values of stream c of token t, and the weight of the block there. Read long before the output of the block is known.
struct Target { float r, w; };
Q4R_FN float inject_weight(float sum) { return 2.f * sigmoid(sum * 0.25f); }
Q4R_FN Target open_stream(Wait& wait, uint32_t lane, int t, uint32_t c, uint32_t db, const uint32_t* from, const uint32_t* low) {  // from, low: of the read the block started with
    uint32_t v[4], r;
    for (;;) {
        __asm__ volatile("s_load_b32 %0, %5, 0x0 glc dlc\n s_load_b32 %1, %5, 0x420 glc dlc\n s_load_b32 %2, %5, 0x840 glc dlc\n s_load_b32 %3, %5, 0xc60 glc dlc\n"
                         "global_load_b32 %4, %6, %7 glc dlc\n s_waitcnt vmcnt(0) lgkmcnt(0)"
                         : "=&s"(v[0]), "=&s"(v[1]), "=&s"(v[2]), "=&s"(v[3]), "=&v"(r) : "s"(low + t * 4 * LOW_STRIDE + 256 + c), "v"(lane * 4), "s"(from + t * 8192 + c * 2048 + db * 32) : "memory");
        const bool there = !any_lane(r == EMPTY);
        if ((there && v[0] != EMPTY && v[1] != EMPTY && v[2] != EMPTY && v[3] != EMPTY) || wait.over()) break;
    }
    return {as_f(r), inject_weight(((as_f(v[0]) + as_f(v[1])) + as_f(v[2])) + as_f(v[3]))};
}
// Adds 32 values of the output of a block to its stream, and hands the stream over to the next read. `gamma`: norm of that next read. keep: where the engine wants the streams too, or nullptr.
Q4R_FN void write_stream(const Target& to, float out, uint32_t lane, int t, uint32_t c, uint32_t db, float gamma, const Streams& next, float* keep) {
    const float r = fmaf(out, to.w, to.r);
    const uint32_t at = t * 8192 + c * 2048 + db * 32;
    putf(next.r + at + lane, r);
    if (keep) putf(keep + at + lane, r);
    put_block(r * gamma, lane, next.x + at, next.s + (at >> 5));
    const float ss = wave_sum(r * r);
    if (lane == 0) putf(next.ss + (at >> 5), ss);
}
#endif

// y = W . x (Q8_0, 4096 -> 2048), written to the streams. One group = 32 rows, a wave = 512 columns: 64 groups.
template <int T>
__global__ void __launch_bounds__(256) k_out(const uint8_t* w, Wide in, const uint32_t* from, const uint32_t* low, const float* next_norm, Streams next, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[8][32];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), db = blockIdx.x, c = wave & 3;
    Wait wait(stop, 0x30000 + db);
    constexpr int MINE = (T + 1) / 2;  // the tokens this wave writes, at most: every other one from wave >> 2 on
    Target to[MINE];
    #pragma unroll 1
    for (int t = wave >> 2; t < T; t += 2) {
        const Target o = open_stream(wait, lane, t, c, db, from, low);
        #pragma unroll
        for (int i = 0; i < MINE; ++i) if (i == t >> 1) to[i] = o;
    }
    my_turn(wait, turn, wave);
    Slab<DENSE> m[2];
    load_slabs(m, w, m[0].at(db, wave * 2, 16, lane));
    const float gamma = weight<float>(next_norm, (c * 2048 + db * 32 + lane) * 4);
    loaded(wait, turn, wave);
    ready(m[0]); ready(m[1]);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        anew(m[0]); anew(m[1]); anew_lane(lane);
        watch(wait, in.s + t * 128 + 127, wave);
        Slice x; Spare v[2];
        wait_slices<2>(wait, in.x + t * 4096 + wave * 512, 256, in.s + t * 128 + wave * 16, 8, lane, x, v);
        float y = slab_dot(m[0], x);
        move_in(x, v[1]);
        part[wave][lane] = y + slab_dot(m[1], x);
        meet();
        if ((wave >> 2) != (t & 1)) continue;  // four waves write, a stream each; the other four are for the next token
        y = part[0][lane];
        #pragma unroll
        for (int i = 1; i < 8; ++i) y += part[i][lane];
        write_stream(to[0], y, lane, t, c, db, gamma, next, nullptr);
        forward(to);
    }
#endif
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
