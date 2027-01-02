// gdn.cuh - the recurrent mixer: projections, a four-tap convolution, one 128 x 128 state per head.
#pragma once
#include "kit.cuh"
#include "shapes.hpp"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {  // each compilation unit has its own kernels

// Queries, keys, values (after the convolution and the SiLU) and gates (after the sigmoid, times the norm of the output). One group = 32 rows of the 12288: 384 groups, from group `first` on.
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_gdn_in(GdnW w, Mixed in, const Step* step, uint32_t tag, GdnIn out, int first, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[8][32];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), rb = blockIdx.x + first;
    const bool conv = rb < 256, ends = wave == 1;  // one wave puts the eight parts together, and knows the three tokens before
    Wait wait(stop, 0x40000 + rb);
    u32x4 taps = {}; float old[3] = {}, norm = 0.f; uint32_t pos = 0;
    if (ends && conv) { wait_tag(wait, &step->tag, tag); pos = poll32(&step->pos); }
    my_turn(wait, turn, wave);
    Slab<DENSE> m;
    const uint32_t row = rb * 32 + lane;
    load_slab(m, conv ? w.qkv : w.gate, m.at(conv ? rb : rb - 256u, wave, 8, lane));
    if (ends) {
        if (conv) {
            taps = weight<u32x4>(w.conv, row * 16);
            #pragma unroll
            for (int k = 0; k < 3; ++k) old[k] = as_f(fresh(w.ring + ((pos - 3 + k) & (RING - 1)) * CONV + row));
        } else norm = weight<float>(w.norm, (row & 127) * 4);
    }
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
        if (!ends) continue;
        float y = part[0][lane];
        #pragma unroll
        for (int i = 1; i < 8; ++i) y += part[i][lane];
        uint32_t* const to = out.y + t * 12288 + rb * 32 + lane;
        if (!conv) { putf(to, norm * sigmoid(y)); continue; }
        const float s = fmaf(y, as_f(taps.w), fmaf(old[2], as_f(taps.z), fmaf(old[1], as_f(taps.y), old[0] * as_f(taps.x)))), v = s * sigmoid(s);
        putf(to, v);
        if (rb < 128) { const float ss = wave_sum(v * v); if (lane == 0) putf(out.ss + t * 128 + rb, ss); }
        putf(w.ring + ((pos + t) & (RING - 1)) * CONV + rb * 32 + lane, y);
        old[0] = old[1]; old[1] = old[2]; old[2] = y;
    }
#endif
}

// y = W . x for small BF16 matrices of 2048 columns, x as floats. One group = 32 rows x 1024 columns; the two halves of a row stay apart, whoever reads them adds them.
// Up to two matrices one after the other: rows0 and rows1, rounded up to 32 places in the output. out [t][2 halves][stride].
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_small(const uint16_t* w0, int rows0, const uint16_t* w1, int rows1, const uint32_t* f, uint32_t* out, int stride, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    __shared__ float part[8][32];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), half = blockIdx.x & 1, rb = blockIdx.x >> 1, b0 = (rows0 + 31) >> 5;
    const bool second = rb >= b0;
    const uint32_t first = (second ? rb - b0 : rb) * 32, rows = second ? rows1 : rows0, row = min(first + lane, rows - 1);
    const uint32_t off = row * 4096u + half * 2048u + wave * 256u;
    Wait wait(stop, 0x50000 + rb);
    my_turn(wait, turn, wave);
    u32x4 m[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = weight<u32x4>(second ? w1 : w0, off, i * 16);
    loaded(wait, turn, wave);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) anew(m[i]);
        anew_lane(lane);
        const uint32_t* const from = f + t * 2048 + half * 1024;
        watch(wait, from + 1023, wave);
        Floats x; uint32_t v[2];  // the 64 floats of the first half of the columns are in the scalar registers, those of the second one wait in the lanes
        const void* const at[2] = {from + wave * 128 + 64 + lane, from + wave * 128 + 96 + lane};
        wait_floats<2>(wait, from + wave * 128, x, at, v);
        float s[4] = {};  // four sums side by side: one behind the other each would wait for the last
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h > 0) move_in(x, v[0], v[1]);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const uint32_t two = m[(h * 32 + i) >> 2][i & 3];
                s[(i & 1) * 2] = fmaf(as_f(two << 16), value(x, 2 * i), s[(i & 1) * 2]);
                s[(i & 1) * 2 + 1] = fmaf(as_f(two & 0xffff0000u), value(x, 2 * i + 1), s[(i & 1) * 2 + 1]);
            }
        }
        part[wave][lane] = (s[0] + s[1]) + (s[2] + s[3]);
        meet();
        if (wave != 1) continue;
        float y = part[0][lane];
        #pragma unroll
        for (int i = 1; i < 8; ++i) y += part[i][lane];
        if (first + lane < rows) putf(out + (t * 2 + half) * stride + rb * 32 + lane, y);
    }
#endif
}

// The recurrence of one head: state = g . state + k (v - g . kᵀ state) beta, output = qᵀ state. One group = one head, a wave = 32 values x 64 keys: 32 groups.
// The state in memory is two steps behind: the tokens of the step before the last one (how many of them stay is settled) are added first and it goes back where it was; those of the last step, of which the
// host may still drop some, and those of this one only change the copy in the registers.
// The output does not wait for the new state: qᵀ (g S + k d) = g (qᵀ S) + (q . k) d, so one pass over the state before the token gives both products.
template <int T>
__global__ void __launch_bounds__(256) Q4R_SMALL k_gdn_step(GdnW w, GdnIn in, Replays r, const Step* step, uint32_t tag, Wide out, Turn turn, uint32_t* stop) {
#if Q4R_CARD
    constexpr bool NEAR = T <= NEAR_STEP;
    __shared__ float ks[8][32], qs[8][32], qk[8], norms[4];
    uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = same(threadIdx.x >> 5), head = blockIdx.x, qh = head & 15, jb = wave >> 1, half = wave & 1;
    Wait wait(stop, 0x60000 + head);
    if constexpr (!NEAR) my_turn(wait, turn, wave);  // from the cache it takes nothing from the others
    float st[64];
    const uint32_t at = ((half * 64 * 32 + head) * 128 + jb * 32 + lane) * 4;
    #pragma unroll
    for (int n = 0; n < 64; ++n) st[n] = from_last<NEAR>(w.state + n * 4096, at);
    if constexpr (!NEAR) loaded(wait, turn, wave);
    else __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    const float dt = w.dt[head], a = w.a[head];
    const auto add = [&](const Replay& of, int tokens) {
        #pragma unroll 1
        for (int i = 0; i < tokens && i < WIDEST; ++i) {
            Floats k;
            wait_floats(wait, of.k + i * 2048 + qh * 128 + half * 64, k);
            const float g = as_f(poll32(of.g + i * 32 + head)), d = as_f(fresh(of.d + i * 4096 + head * 128 + jb * 32 + lane));
            #pragma unroll
            for (int n = 0; n < 64; ++n) st[n] = fmaf(value(k, n), d, g * st[n]);
        }
    };
    if (r.settled > 0) {
        add(r.sure, r.settled);
        #pragma unroll
        for (int n = 0; n < 64; ++n) for_next<NEAR>(w.state + n * 4096, at, st[n]);
    }
    wait_tag(wait, &step->tag, tag);
    add(r.prev, (int)poll32(&step->keep));
    uint32_t tokens = T;
    if constexpr (T == 2) again(tokens);  // AMD's public compiler (clang 21) writes a loop of two out in spite of the line below, runs out of registers and keeps six in the memory
    #pragma unroll 1
    for (uint32_t t = 0; t < tokens; ++t) {
        anew_lane(lane);
        const uint32_t *const y = in.y + t * 12288, *const q = y + qh * 128 + half * 64, *const v = y + 4096 + head * 128 + jb * 32;
        watch(wait, y + 8192 + head * 128 + 127, wave);  // the gates are launched last
        // The 64 keys of the wave, in the scalar registers and, as the 64 queries, one per lane; a value and a gate per lane; 4 sums of squares of the queries, 4 of the keys, and the two halves of
        // beta and of alpha
        Floats k; uint32_t x[7];
        const uint32_t* const few = lane < 8 ? in.ss + (lane & 4) * 16 + qh * 4 + (lane & 3) : in.ab + head + ((lane & 1) ? 64 : 0) + ((lane & 2) ? 32 : 0);
        const void* const all[7] = {q + lane, q + 32 + lane, q + 2048 + lane, q + 2080 + lane, v + lane, v + 4096 + lane, few + t * 128};
        wait_floats<7>(wait, q + 2048, k, all, x);
        float z[12];
        #pragma unroll
        for (int i = 0; i < 12; ++i) z[i] = as_f(from_lane(x[6], i));
        const float nq = fast_rsqrt((((z[0] + z[1]) + z[2]) + z[3]) + 1e-6f), nk = fast_rsqrt((((z[4] + z[5]) + z[6]) + z[7]) + 1e-6f);
        const float beta = sigmoid(z[8] + z[9]), al = ((z[10] + z[11]) + dt) * 1.44269504f;  // g = (1 + e^alpha)^a, and 1 is nothing next to e^20
        const float g = __builtin_amdgcn_exp2f((al > 28.8539f ? al : __builtin_amdgcn_logf(1.f + __builtin_amdgcn_exp2f(al))) * a);
        float sk[4] = {}, sq[4] = {};
        const float both = wave_sum(fmaf(as_f(x[0]), as_f(x[2]), as_f(x[1]) * as_f(x[3])));
        #pragma unroll
        for (int n = 0; n < 64; ++n) {
            if (n % 4 == 0) x[n >> 5] = after(x[n >> 5], sq[3]);  // the queries come out of their lanes four by four: all at once they fill the scalar registers, and a hundred values move out and back
            sk[n & 3] = fmaf(st[n], value(k, n), sk[n & 3]); sq[n & 3] = fmaf(st[n], as_f(from_lane(x[n >> 5], n & 31)), sq[n & 3]);
        }
        ks[wave][lane] = (sk[0] + sk[1]) + (sk[2] + sk[3]); qs[wave][lane] = (sq[0] + sq[1]) + (sq[2] + sq[3]);
        if (lane == 0) qk[wave] = both;
        meet();
        const float d = fmaf(-g, (ks[jb * 2][lane] + ks[jb * 2 + 1][lane]) * nk, as_f(x[4])) * beta, dk = d * nk;
        float o = 0.f;
        if (half == 0) {
            o = fmaf(g, qs[wave][lane] + qs[wave + 1][lane], (qk[0] + qk[1]) * dk) * (nq * 0.08838834764831845f);
            const float ss = wave_sum(o * o);
            if (lane == 0) norms[jb] = ss;
            putf(r.next.d + t * 4096 + head * 128 + jb * 32 + lane, dk);
            if (wave == 0 && lane == 0) putf(r.next.g + t * 32 + head, g);
        }
        meet();
        if (half == 0) {
            const float scale = fast_rsqrt((((norms[0] + norms[1]) + norms[2]) + norms[3]) * (1.f / 128.f) + 1e-6f);
            put_block((o * scale) * as_f(x[5]), lane, out.x + t * 4096 + head * 128 + jb * 32, out.s + t * 128 + head * 4 + jb);
        }
        if (t + 1 == tokens) break;
        #pragma unroll
        for (int n = 0; n < 64; ++n) st[n] = fmaf(value(k, n), dk, g * st[n]);
    }
    if (jb == 0 && head < 16) {  // the keys, for the next step: nobody in this one waits for them
        #pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const uint32_t at = (t * 2048 + qh * 128 + half * 64 + lane) * 4;
            const Q4R_MEM uint8_t* const from = in_mem<uint8_t>(in.y) + (t * 12288 + 2048 + qh * 128 + half * 64 + lane) * 4;
            const uint32_t k0 = fresh((const void*)from), k1 = fresh((const void*)(from + 128));
            put<uint32_t>(r.next.k + at / 4, k0); put<uint32_t>(r.next.k + at / 4 + 32, k1);
        }
    }
#endif
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
