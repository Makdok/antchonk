// lean.cuh - most of the dense matrices on 6 bits a weight while the card writes: 1.46 GB a token to read instead of 1.85. An option (STRATA_Q4R_LEAN): the numbers are no longer quite those of the file.
//
// The 32 values of a Q8_0 block are eight words of four int8. On 6 bits three words of four stay, a to c, and carry the fourth in the low two bits of their bytes:
//   d = a << 6 & C0 | b << 4 & 30 | c << 2 & 0C
// a to c are used as they are, those bits included: each value is the nearest one whose low bits are the ones d wants, two steps away at most, and d is a multiple of four, two steps away at most too: what
// six bits leave. 26 bytes for 32 weights instead of 34, and two instructions a word to have d again.
//
// The values are rounded once, in the place and the layout of the file, when the model is there (k_round): whoever reads the matrices reads the same numbers, the engine's own kernels too. For the steps the
// words that are not needed go and the rows stand in tiles (k_pack; kit.cuh says how), in the same place. When somebody else wants to read the matrices they come back the same way, to the bit.
#pragma once
#include "kit.cuh"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {  // each compilation unit has its own kernels

// A matrix: `rows` rows of 256 x `wide` columns. from: which of the inputs of its layer it multiplies. halves: tiles of 16 rows, for the two that share their waves
struct Dense { const uint8_t* w; int rows, wide; LayerInput from; bool halves = false; };
template <class F> void each_dense(const HyperW& h, LayerInput from, F f) { f(Dense{h.down, LOW, CONV / 256, from}); }
template <class F> void each_dense(const GdnW& w, F f) { f(Dense{w.qkv, 8192, N / 256, OF_MIXER}); f(Dense{w.gate, 4096, N / 256, OF_MIXER}); f(Dense{w.out, N, 4096 / 256, OF_OUTPUT}); }
template <class F> void each_dense(const QsaW& w, F f) { f(Dense{w.q, 8192, N / 256, OF_MIXER}); f(Dense{w.k, 512, N / 256, OF_MIXER}); f(Dense{w.v, 512, N / 256, OF_MIXER}); f(Dense{w.out, N, 4096 / 256, OF_OUTPUT}); }
template <class F> void each_dense(const MoeW& w, F f) { f(Dense{w.sgate, HIDDEN, N / 256, OF_EXPERTS, true}); f(Dense{w.sup, HIDDEN, N / 256, OF_EXPERTS, true}); f(Dense{w.sdown, N, HIDDEN / 256, OF_SHARED}); }

#if Q4R_CARD
Q4R_FN float squared(float x) { return x * x; }
// The nearest value with these two low bits. -128 does not exist in the file, nor here
Q4R_FN float near_with(float x, int low) {
    const float l = (float)low;
    return fminf(fmaxf(rintf((x - l) * 0.25f) * 4.f + l, low > 0 ? l - 128.f : -124.f), l + 124.f);
}
// The nearest multiple of four and the second nearest, as so many fours
Q4R_FN int multiple(float x, bool second) {
    const float q = x * 0.25f, near = rintf(q);
    return (int)fminf(fmaxf(!second ? near : q > near ? near + 1.f : near - 1.f, -31.f), 31.f);
}
// The nearest values whose low bits fit, one of each word of four. Returns how far they are, squared, each times its weight g. Of the multiples around a value the further one is sometimes better for those
// that carry it
Q4R_FN float fit(const float (&x)[4], const float (&g)[4], float (&y)[4]) {
    float best = FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m = multiple(x[3], i == 1);
        float z[4] = {0.f, 0.f, 0.f, 4.f * m}, e = squared(z[3] - x[3]) * g[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) { z[k] = near_with(x[k], m >> (4 - 2 * k) & 3); e += squared(z[k] - x[k]) * g[k]; }
        const bool better = i == 0 || e < best;
        best = better ? e : best;
        #pragma unroll
        for (int k = 0; k < 4; ++k) y[k] = better ? z[k] : y[k];
    }
    return best;
}
#endif
// The rows of a matrix in their place, one per lane, block after block: with the scale, among those near their own, that leaves the least behind. What fits already stays as it is.
// known [3][columns], or nullptr: what the inputs are like (shapes.hpp). Their mean is a third of what they are, and for it the errors of a row would add up the same way for every token: so what the blocks done
// so far add to it is taken back, a little in each of those to come. And a weight whose input varies more has to be closer.
__global__ void __launch_bounds__(256) k_round(uint8_t* w, uint32_t rows, uint32_t blocks, const float* known) {
#if Q4R_CARD
    const uint32_t row = blockIdx.x * 256 + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.f;
    #pragma unroll 1
    for (uint32_t n = 0; n < blocks; ++n) {
        Q4R_MEM uint16_t* const p = in_mem<uint16_t>(w + ((size_t)row * blocks + n) * 34);
        uint32_t half[17];
        float q[32], to[32], mean[32], weight[32], y[4];
        #pragma unroll
        for (int i = 0; i < 17; ++i) half[i] = p[i];
        const float own = half_lo(half[0]);
        if (own == 0.f) {  // nothing there, whatever the codes say
            #pragma unroll
            for (int i = 1; i < 17; ++i) p[i] = 0;
            continue;
        }
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            to[i] = q[i] = (float)(int)(int8_t)(half[1 + (i >> 1)] >> (i & 1 ? 8 : 0)); mean[i] = 0.f; weight[i] = 1.f;
            if (known) { const float* const k = known + n * 32 + i; mean[i] = k[0]; weight[i] = k[blocks * 32]; to[i] = q[i] - sum * k[blocks * 64] / own; }
        }
        const auto all = [&](float r, auto with) {  // in units of 1 / r
            float e = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int at = (j >> 2) * 16 + (j & 3);
                float x[4], g[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) { x[k] = to[at + 4 * k] * r; g[k] = weight[at + 4 * k]; }
                e += fit(x, g, y);
                with(at);
            }
            return e;
        };
        float best = all(1.f, [](int) {}) * own * own;
        uint32_t code = half[0];
        #pragma unroll 1
        for (int k = -8; k < 40 && best > 0.f; ++k) {  // the largest value of a block is 127: these codes say up to 124
            const uint32_t other = half[0] + 2 * k;
            const float s = half_lo(other);
            if (!(s > 0.f) || k == 0) continue;
            const float e = all(own / s, [](int) {}) * s * s;
            if (e < best) { best = e; code = other; }
        }
        const float s = half_lo(code);
        #pragma unroll
        for (int i = 1; i < 17; ++i) half[i] = 0;
        (void)all(own / s, [&](int at) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = at + 4 * k;
                half[1 + (i >> 1)] |= ((uint32_t)(int)y[k] & 255u) << (i & 1 ? 8 : 0);
                sum += (y[k] * s - q[i] * own) * mean[i];
            }
        });
        half[0] = code;
        #pragma unroll
        for (int i = 0; i < 17; ++i) p[i] = (uint16_t)half[i];
    }
#endif
}

#if Q4R_CARD
typedef uint32_t Words[64];  // the values of eight blocks
// The way back of from_file: every other block starts two bytes after a word
Q4R_FN void to_file(u32x4 (&v)[17], const Words& w, const uint32_t (&s)[4]) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        #pragma unroll
        for (int k = 0; k < 17; ++k) {
            const int i = 17 * p + k;
            v[i >> 2][i & 3] = k == 0 ? (s[p] & 0xFFFFu) | w[16 * p] << 16 : k < 8 ? w[16 * p + k - 1] >> 16 | w[16 * p + k] << 16 : k == 8 ? w[16 * p + 7] >> 16 | (s[p] & 0xFFFF0000u) : w[16 * p + k - 1];
        }
    }
}
// The rows of a tile, 16 bytes of each
Q4R_FN u32x4 tile_row(const Words& w, const uint32_t (&s)[4], int i) {
    u32x4 v;
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = i == 2 * LEAN ? s[k] : w[Slab<LEAN>::kept(i * 4 + k)];
    return v;
}
Q4R_FN void all_read() { __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); fence(); }
#endif
// A matrix changes its layout in its own place, 32 rows at a time. One group = 32 rows, a wave for each 256 columns; nobody writes before everybody has read.
template <int C, bool HALVES>
__global__ void __launch_bounds__(32 * C) k_pack(uint8_t* w, bool back) {
#if Q4R_CARD
    typedef Slab<LEAN> Tile;
    const uint32_t lane = threadIdx.x & 31, c = same(threadIdx.x >> 5), rb = blockIdx.x;
    const uint32_t file = Slab<8>::at(rb, c, C, lane), tile = (HALVES ? Tile::at_half(rb * 2 + (lane >> 4), c, C, lane & 15) : Tile::at(rb, c, C, lane)) + Tile::MID;
    constexpr int NEXT = HALVES ? 256 : 512;
    u32x4 v[17];
    Words m;
    uint32_t s[4];
    fence();
    if (!back) {
        #pragma unroll
        for (int i = 0; i < 17; ++i) v[i] = weight<u32x4>(w, file, i * 16);
        all_read();
        from_file(v, m, s);
        #pragma unroll
        for (int i = 0; i < Tile::ROWS; ++i) __builtin_nontemporal_store(tile_row(m, s, i), (Q4R_MEM u32x4*)(in_mem<uint8_t>(w) + tile + (i * NEXT - (int)Tile::MID)));
    } else {
        #pragma unroll
        for (int i = 0; i < Tile::ROWS; ++i) v[i] = weight<u32x4>(w, tile, i * NEXT - (int)Tile::MID);
        all_read();
        #pragma unroll
        for (int i = 0; i < 8 * LEAN; ++i) m[Tile::kept(i)] = v[i >> 2][i & 3];
        #pragma unroll
        for (int k = 0; k < 4; ++k) s[k] = v[2 * LEAN][k];
        find_others(m);
        to_file(v, m, s);
        #pragma unroll
        for (int i = 0; i < 17; ++i) __builtin_nontemporal_store(v[i], (Q4R_MEM u32x4*)(in_mem<uint8_t>(w) + file + i * 16));
    }
#endif
}
// beside: no barrier, for the matrices behind the first one
inline hipError_t round_dense(bool beside, hipStream_t st, const Dense& d, const float* known = nullptr) {
    return launch(beside, st, k_round, (d.rows + 255) / 256, 256, const_cast<uint8_t*>(d.w), (uint32_t)d.rows, (uint32_t)(d.wide * 8), known);
}
inline hipError_t pack_dense(bool beside, hipStream_t st, const Dense& d, bool back) {
    const auto go = [&](auto kernel) { return launch(beside, st, kernel, d.rows / 32, 32 * d.wide, const_cast<uint8_t*>(d.w), back); };
    switch (d.wide) {
        case 2: return go(k_pack<2, false>);
        case 8: return d.halves ? go(k_pack<8, true>) : go(k_pack<8, false>);
        case 16: return go(k_pack<16, false>);
        case 32: return go(k_pack<32, false>);
    }
    return hipErrorInvalidValue;
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
