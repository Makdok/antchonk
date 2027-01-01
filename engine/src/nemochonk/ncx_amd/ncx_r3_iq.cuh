// ncx_r3_iq.cuh - routed experts of the GGUF IQ* files in large batches, for RDNA3 (gfx11). Included by ncx_kernels.cu on HIP after ncx_hip_iq.cuh (inside namespace ncx).
//
// The grouped kernels of ncx_hip_iq.cuh look the weights of an expert up in a grid in memory for every item of 32 pairs (two loads for 8 weights), and every launch reads the 16 KB of
// each pair of the chunk for the activation. Here an expert meets all the rows of the super-batch that ask for it at once, in BF16:
//   1. k_r3q_count, k_r3q_order  once per layer: the pairs of each expert; the host cuts them into items of 128, 96, 64 or 32 (r3q_plan); then the pairs sorted by expert;
//   2. k_r3q_mat                 per lot, the experts that are on the card together or what fits in the buffers: the up projection with its activation, then the down projection;
//   3. k_r3q_combine             per lot.
// A read that goes through forward() (pool_group) takes step 2 only: the host knows the pairs, and each result goes to the place of its pair.
// A block of k_r3q_mat multiplies 32 to 128 pairs by 256 outputs. Each of its 256 threads keeps one output: it reads 256 weights of the file at once (in the order of the file the
// outputs are 2 KB apart in the down projection, the same sets of the caches: a line read twice would come twice from the memory of the card) and decodes them by 64 in its registers,
// with the grid of the format in the LDS, while the products of the 64 before are still running.
// The grouped kernels quantize the latents and the activations to INT8, 128 values to a scale. Here they stay in BF16, and so are the weights: closer to the FP32 result
// (`hiptest` measures both). The order in which the 10 experts of a token add up depends on the lots, as it already depends on which experts are on the card. From one run to the next
// it does not change: atomics give the pairs of an expert an order of their own each time, so r3q_plan() never lets that order decide which pairs a lot takes.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#if defined(STRATA_USE_HIP)

constexpr int r3q_block_bytes(int code) {
    return code == DC_IQ1_S ? 50 : code == DC_IQ1_M ? 56 : code == DC_IQ2_XXS ? 66 : code == DC_IQ2_XS ? 74 : code == DC_IQ2_S ? 82 : code == DC_IQ3_XXS ? 98 : 110;
}

// ---- 1. The work of a layer -------------------------------------------------------------------------------------------------------------------------------------------
// counts[512 q + e] = pairs of expert e in the quarter q of the np pairs
__device__ __forceinline__ int r3q_quarter(int p, int size) { return ((p >= size) + (p >= 2 * size) + (p >= 3 * size)) * 512; }
__global__ void __launch_bounds__(1024) k_r3q_count(const int32_t* __restrict__ ids, int np, int32_t* __restrict__ counts) {
    __shared__ int cnt[4 * 512];
    const int tid = threadIdx.x, last = (np - 1) & ~3, size = (np + 3) / 4;
    cnt[tid] = cnt[1024 + tid] = 0;
    __syncthreads();
    #pragma unroll 1
    for (int i = tid * 4; i < np; i += 4 * 4096) {  // four loads on their way at once
        int4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = *reinterpret_cast<const int4*>(ids + min(i + u * 4096, last));
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int e[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                if (const int p = i + u * 4096 + c; p < np) atomicAdd(&cnt[e[c] + r3q_quarter(p, size)], 1);
        }
    }
    __syncthreads();
    counts[tid] = cnt[tid];
    counts[1024 + tid] = cnt[1024 + tid];
}

// plan: what r3q_plan() made, in host memory: the place of the first pair of each expert in each quarter (negative: none of them is for the card), then the items, copied to the card.
// order: the pairs by expert, then by quarter, in no particular order inside one. rank: the reverse, the place of each pair.
__global__ void __launch_bounds__(1024) k_r3q_order(const int32_t* __restrict__ ids, int np, const int32_t* __restrict__ plan, int n_items, int32_t* __restrict__ order,
                                                    int32_t* __restrict__ rank, int4* __restrict__ items) {
    __shared__ int at[4 * 512];
    const int tid = threadIdx.x, last = (np - 1) & ~3, size = (np + 3) / 4;
    at[tid] = plan[tid];
    at[1024 + tid] = plan[1024 + tid];
    for (int i = tid; i < n_items; i += 1024) items[i] = reinterpret_cast<const int4*>(plan + 4 * 512)[i];
    __syncthreads();
    #pragma unroll 1
    for (int i = tid * 4; i < np; i += 4 * 4096) {
        int4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = *reinterpret_cast<const int4*>(ids + min(i + u * 4096, last));
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int e[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int p = i + u * 4096 + c;
                if (p >= np) continue;
                const int r = atomicAdd(&at[e[c] + r3q_quarter(p, size)], 1);
                rank[p] = r;
                if (r >= 0) order[r] = p;
            }
        }
    }
}

// ---- 2. The two matrices ---------------------------------------------------------------------------------------------------------------------------------------------
#if defined(NCX_HAVE_WMMA) && !defined(__GFX12__)
template <int SRC>
__device__ __forceinline__ const uint32_t* r3q_grid() {
    if constexpr (SRC == DC_IQ3_S) return iqtab::iq3s_grid;
    else if constexpr (SRC == DC_IQ3_XXS) return iqtab::iq3xxs_grid;
    else if constexpr (SRC == DC_IQ2_XXS) return reinterpret_cast<const uint32_t*>(iqtab::iq2xxs_grid);
    else if constexpr (SRC == DC_IQ2_XS) return reinterpret_cast<const uint32_t*>(iqtab::iq2xs_grid);
    else if constexpr (SRC == DC_IQ2_S) return reinterpret_cast<const uint32_t*>(iqtab::iq2s_grid);
    else return iqtab::iq1s_grid_gpu;
}
__device__ __forceinline__ uint32_t r3q_perm(uint32_t hi, uint32_t lo, uint32_t sel) { return __builtin_amdgcn_perm(hi, lo, sel); }  // byte k: byte sel[k] of lo (0 .. 3) or hi (4 .. 7), 0 for 12
__device__ __forceinline__ uint32_t r3q_up(float v) { return __float_as_uint(v) + 0x8000u; }                                          // the high half is v rounded to BF16
__device__ __forceinline__ uint32_t r3q_parity8(uint32_t s7) { return s7 | (((uint32_t)__popc(s7) & 1u) << 7); }                      // 7 stored signs; the 8th makes their number even
__device__ __forceinline__ uint32_t r3q_bits4(uint32_t s4) {  // bit k of 4 -> bit 0 of byte k
    uint32_t r = s4 * 0x00204081u;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__("v_mul_u32_u24_e32 %0, %1, %2" : "=v"(r) : "i"(0x00204081u), "v"(s4));  // the compiler takes the slow 32-bit product
#endif
    return r & 0x01010101u;
}
// A part of a block of the file in registers, BYTES for each 64 of its 256 weights. next(): the following 64 take the place of the first ones.
template <int BYTES>
struct R3qPart {
    typedef unsigned Any1 __attribute__((aligned(1)));
    typedef unsigned Any2 __attribute__((ext_vector_type(2), aligned(1)));
    typedef unsigned Any4 __attribute__((ext_vector_type(4), aligned(1)));
    uint32_t w[BYTES];
    __device__ __forceinline__ void load(r3::CardBytes p) {
        if constexpr (BYTES >= 4)
            #pragma unroll
            for (int i = 0; i < BYTES; i += 4) {
                const r3::u32x4 v = *reinterpret_cast<const NCX_CARD_MEM Any4*>(p + 4 * i);
                w[i] = v[0];
                w[i + 1] = v[1];
                w[i + 2] = v[2];
                w[i + 3] = v[3];
            }
        else if constexpr (BYTES == 2) {
            const Any2 v = *reinterpret_cast<const NCX_CARD_MEM Any2*>(p);
            w[0] = v[0];
            w[1] = v[1];
        } else w[0] = *reinterpret_cast<const NCX_CARD_MEM Any1*>(p);
    }
    __device__ __forceinline__ void next() {
        #pragma unroll
        for (int i = 0; i < BYTES; ++i)
            if constexpr (BYTES >= 4) w[i] = i + BYTES / 4 < BYTES ? w[(i + BYTES / 4) % BYTES] : 0u;
            else w[i] = i + 1 < BYTES ? __funnelshift_r(w[i], w[(i + 1) % BYTES], 8 * BYTES) : w[i] >> (8 * BYTES);
    }
    __device__ __forceinline__ uint32_t bits(int at, int n) const { return (w[at >> 5] >> (at & 31)) & ((1u << n) - 1u); }  // n bits of the first 64 weights, inside a word
};
// 256 weights of an output. A weight: its magnitude, its sign, and the scale of 16 or 32 weights
template <int SRC>
struct R3qRow {
    static constexpr bool ONE = SRC == DC_IQ1_S || SRC == DC_IQ1_M, EIGHT = SRC == DC_IQ3_XXS || SRC == DC_IQ3_S;  // EIGHT magnitudes; else three: 8, 25, 43, and for ONE -7, 1, 9 or their opposites
    static constexpr int SCALES = SRC == DC_IQ1_M || SRC == DC_IQ2_XS || SRC == DC_IQ2_S ? 4 : 2;                  // for 64 weights
    static constexpr int WORDS = SRC == DC_IQ3_XXS ? 256 : SRC == DC_IQ2_XXS || SRC == DC_IQ3_S ? 512 : SRC == DC_IQ2_XS ? 1024 : 2048;  // of the grid
    R3qPart<ONE || SRC == DC_IQ2_S ? 8 : 16> index;  // places in the grid; IQ2_XXS: 4 of them, then 4 x 7 signs and a scale; IQ2_XS: 9 bits and 7 signs
    R3qPart<ONE ? 4 : 8> sign;                       // IQ3_XXS: 4 x 7 signs and a scale; ONE: high bits of the places and the sign of 8 weights, in IQ1_S a scale too
    R3qPart<2> high;                                 // high bits of the places
    R3qPart<SRC == DC_IQ3_S ? 1 : 2> sub;            // scales; IQ1_M: and the scale of the block, in four pieces
    uint32_t d;                                      // the scale of the block, FP16
    float unit;
    __device__ __forceinline__ void load(r3::CardBytes p) {
        if constexpr (SRC != DC_IQ1_M) d = *reinterpret_cast<const NCX_CARD_MEM uint16_t*>(p);
        index.load(p + (SRC == DC_IQ1_M ? 0 : 2));
        if constexpr (SRC == DC_IQ1_S) sign.load(p + 34);
        if constexpr (SRC == DC_IQ1_M) { sign.load(p + 32); sub.load(p + 48); }
        if constexpr (SRC == DC_IQ2_XS) sub.load(p + 66);
        if constexpr (SRC == DC_IQ2_S) { sign.load(p + 34); high.load(p + 66); sub.load(p + 74); }
        if constexpr (SRC == DC_IQ3_XXS) sign.load(p + 66);
        if constexpr (SRC == DC_IQ3_S) { high.load(p + 66); sign.load(p + 74); sub.load(p + 106); }
    }
    __device__ __forceinline__ void begin() {
        if constexpr (SRC == DC_IQ1_M) d = ((sub.w[0] >> 12) & 0xFu) | ((sub.w[0] >> 24) & 0xF0u) | ((sub.w[1] >> 4) & 0xF00u) | ((sub.w[1] >> 16) & 0xF000u);
        unit = iq_fp16((uint16_t)d) * (SRC == DC_IQ3_S ? 1.f : SRC == DC_IQ3_XXS ? 0.5f : 0.125f);
    }
    __device__ __forceinline__ void next() {
        index.next();
        if constexpr (SRC != DC_IQ2_XXS && SRC != DC_IQ2_XS) sign.next();
        if constexpr (SRC == DC_IQ2_S || SRC == DC_IQ3_S) high.next();
        if constexpr (SCALES == 4 || SRC == DC_IQ3_S) sub.next();
    }
    __device__ __forceinline__ float scale(int i) const {  // (2n + 1) unit, exact: 5 bits by 11
        const uint32_t n = SRC == DC_IQ1_S ? sign.bits(16 * i + 12, 3) : SRC == DC_IQ1_M ? sub.bits(3 * i, 3) : SRC == DC_IQ2_XXS ? index.bits(64 * i + 60, 4)
                         : SRC == DC_IQ3_XXS ? sign.bits(32 * i + 28, 4) : sub.bits(4 * i, 4);
        return fmaf((float)n, 2.f * unit, unit);
    }
    // Group g of 8 weights, 4 to a word. c: their magnitudes, and with three magnitudes their signs in bit 2; s: their signs in bit 7, with EIGHT
    __device__ __forceinline__ void codes(const uint32_t* grid, int g, uint32_t (&c)[2], uint32_t (&s)[2]) const {
        const int q = g >> 2, r = g & 3;
        if constexpr (ONE) {
            const uint32_t v = grid[index.bits(8 * g, 8) | (sign.bits(SRC == DC_IQ1_S ? 16 * q + 3 * r : 4 * g, 3) << 8)];
            const uint32_t minus = sign.bits(SRC == DC_IQ1_S ? 16 * q + 15 : 4 * g + 3, 1) * 0x04040404u;
            c[0] = (v & 0x03030303u) | minus;
            c[1] = ((v >> 4) & 0x03030303u) | minus;
            return;
        }
        const uint32_t s8 = SRC == DC_IQ2_XXS ? r3q_parity8(index.bits(64 * q + 32 + 7 * r, 7)) : SRC == DC_IQ2_XS ? r3q_parity8(index.bits(16 * g + 9, 7))
                          : SRC == DC_IQ3_XXS ? r3q_parity8(sign.bits(32 * q + 7 * r, 7)) : sign.bits(8 * g, 8);
        s[0] = r3q_bits4(s8 & 15u) << (EIGHT ? 7 : 2);
        s[1] = r3q_bits4(s8 >> 4) << (EIGHT ? 7 : 2);
        if constexpr (EIGHT) {
            const bool nine = SRC == DC_IQ3_S;
            c[0] = grid[index.bits(16 * g, 8) | (nine ? high.bits(2 * g, 1) << 8 : 0u)];
            c[1] = grid[index.bits(16 * g + 8, 8) | (nine ? high.bits(2 * g + 1, 1) << 8 : 0u)];
        } else {
            const uint32_t i = SRC == DC_IQ2_XXS ? index.bits(64 * q + 8 * r, 8) : SRC == DC_IQ2_XS ? index.bits(16 * g, 9) : index.bits(8 * g, 8) | (high.bits(2 * g, 2) << 8);
            const uint2 v = *reinterpret_cast<const uint2*>(grid + 2 * i);
            c[0] = v.x | s[0];
            c[1] = v.y | s[1];
        }
    }
    // A word of the grid of the format -> the one of the LDS, where a byte (ONE: half a byte) is the number of a magnitude
    static __device__ __forceinline__ uint32_t numbers(uint32_t v) {
        return SRC == DC_IQ3_S ? (v >> 1) & 0x07070707u : SRC == DC_IQ3_XXS ? (v >> 3) & 0x07070707u : ONE ? v : (v >> 4) & 0x03030303u;
    }
};
// The BF16 values of the codes 0 to 7 for one scale, their high and low bytes apart: two V_PERM_B32 then give the bytes of four weights
struct R3qTable { uint32_t h0, h1, l0, l1; };
template <int SRC>
__device__ __forceinline__ R3qTable r3q_table(float scale) {
    R3qTable t;
    if constexpr (R3qRow<SRC>::EIGHT) {
        constexpr float M[2][8] = {{1, 3, 5, 7, 9, 11, 13, 15}, {2, 6, 10, 14, 18, 22, 26, 31}};
        uint32_t two[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) two[i] = r3q_perm(r3q_up(M[SRC == DC_IQ3_XXS][2 * i + 1] * scale), r3q_up(M[SRC == DC_IQ3_XXS][2 * i] * scale), 0x07060302u);
        t.h0 = r3q_perm(two[1], two[0], 0x07050301u);
        t.l0 = r3q_perm(two[1], two[0], 0x06040200u);
        t.h1 = r3q_perm(two[3], two[2], 0x07050301u);
        t.l1 = r3q_perm(two[3], two[2], 0x06040200u);
    } else {
        constexpr bool ONE = R3qRow<SRC>::ONE;
        const uint32_t c = r3q_up((ONE ? 9.f : 43.f) * scale), ab = r3q_perm(r3q_up((ONE ? 1.f : 25.f) * scale), r3q_up((ONE ? -7.f : 8.f) * scale), 0x07060302u);
        t.h0 = r3q_perm(c, ab, 0x0C070301u);
        t.l0 = r3q_perm(c, ab, 0x0C060200u);
        t.h1 = ONE ? r3q_perm(c, ab, 0x0C010307u) ^ 0x00808080u : t.h0 ^ 0x80808080u;  // ONE: -9, -1, 7
        t.l1 = ONE ? r3q_perm(c, ab, 0x0C000206u) : t.l0;
    }
    return t;
}
// act_relu2() with the tanh in a dozen operations: 2e-6 from it up to 3 times the clamp, 2e-4 where it saturates, for a rounding to BF16 of 2e-3
__device__ __forceinline__ float r3q_act(float x, float clamp_scale, float inverse) {
    const float t = fminf(fmaxf(x * inverse, 0.f), 4.97f), q = t * t;
    const float n = t * fmaf(fmaf(q + 378.f, q, 17325.f), q, 135135.f), d = fmaf(fmaf(fmaf(28.f, q, 3150.f), q, 62370.f), q, 135135.f);
    const float r = clamp_scale * n * __builtin_amdgcn_rcpf(d);
    return r * r;
}
#endif

// SECOND = false: the up projection of the latents x, [tokens][768], and its activation -> y, BF16 [rows][4096]. true: the down projection of that, x -> y, FP32 [rows][768].
// The product of ncx_r3_gate.cuh, by blocks of 32 TM pairs and 256 outputs: 2 x 4 waves of TM x 4 tiles. SRC: the format of the matrix in the file. Grid: (outputs / 256, items).
// An item: {its expert in list, its first pair in order, pairs, its first row in the buffers of the lot}. SECOND with an `order`: y has a row for each pair of the read, and a result goes
// to the one of its pair.
template <int TM, int SRC, bool SECOND>
__global__ void __launch_bounds__(256) k_r3q_mat(const ExpDesc* __restrict__ list, const int4* __restrict__ items, const int32_t* __restrict__ order, const __nv_bfloat16* __restrict__ x,
                                                 float clamp_scale, float inverse, void* __restrict__ y) {
#if defined(NCX_HAVE_WMMA) && !defined(__GFX12__)
    typedef R3qRow<SRC> Row;
    constexpr int TN = 4, WN = 4, KS = 64, LDK = KS + 8, BM = 32 * TM, BN = 256, ROWS = SECOND ? 768 : 4096, K = SECOND ? 4096 : 768, K10 = 10, BLOCK = r3q_block_bytes(SRC), GW = Row::WORDS / 256;
    alignas(16) __shared__ uint32_t grid[Row::WORDS];
    __shared__ __bf16 s[BM + BN][LDK] __attribute__((aligned(16)));
    const int tid = threadIdx.x, wave = tid >> 5, half = (tid >> 4) & 1, l = tid & 15, n0 = blockIdx.x * BN;
    uint32_t words[GW];
    #pragma unroll
    for (int i = 0; i < GW; ++i) words[i] = r3q_grid<SRC>()[tid * GW + i];
    const int4 item = items[blockIdx.y];
    const ExpDesc expert = list[item.x];
    const int cnt = item.z;
    // What this thread moves in each slice of 64 columns: 8 values of TM rows of x, the weights of one output. Rows past the last pair read it again, nothing stores their products.
    const r3::CardBytes weights = reinterpret_cast<r3::CardBytes>(reinterpret_cast<uintptr_t>(expert.base + (SECOND ? expert.w2off : 0u)));
    const r3::CardBytes rows = reinterpret_cast<r3::CardBytes>(reinterpret_cast<uintptr_t>(x));
    const uint32_t w_at = (uint32_t)(n0 + tid) * (uint32_t)(K / 256 * BLOCK);
    uint32_t x_at[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = min((tid >> 3) + 32 * i, cnt - 1);
        x_at[i] = (SECOND ? (uint32_t)(item.w + r) : (uint32_t)order[item.y + r] / (uint32_t)K10) * (uint32_t)(2 * K) + (uint32_t)((tid & 7) * 16);
    }
    r3::u32x4 next_x[TM], w[8];
    Row raw;
    auto fetch = [&](int k) {
        #pragma unroll
        for (int i = 0; i < TM; ++i) next_x[i] = *reinterpret_cast<const NCX_CARD_MEM r3::u32x4g*>(rows + 2 * k + x_at[i]);
        if ((k & 255) == 0) raw.load(weights + (k >> 8) * BLOCK + w_at);
    };
    auto decode = [&](int k) {  // in registers: done before the barrier, while the other waves multiply
        constexpr int EACH = 8 / Row::SCALES;
        if ((k & 255) == 0) raw.begin();
        else raw.next();
        #pragma unroll
        for (int i = 0; i < Row::SCALES; ++i) {
            const R3qTable t = r3q_table<SRC>(raw.scale(i));
            #pragma unroll
            for (int g = i * EACH; g < (i + 1) * EACH; ++g) {
                uint32_t c[2], sign[2];
                raw.codes(grid, g, c, sign);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t hi = r3q_perm(t.h1, t.h0, c[j]) ^ (Row::EIGHT ? sign[j] : 0u), lo = r3q_perm(t.l1, t.l0, c[j]);
                    w[g][2 * j] = r3q_perm(hi, lo, 0x05010400u);
                    w[g][2 * j + 1] = r3q_perm(hi, lo, 0x07030602u);
                }
            }
        }
    };
    const __bf16* sa = s[(wave / WN) * 16 * TM + l];
    const __bf16* sb = s[BM + (wave % WN) * 16 * TN + l];
    const bool idle = TM == 1 && (wave / WN) * 16 >= cnt;  // 16 pairs or less: nothing for the second half of the waves
    r3::f32x8 acc[TM][TN] = {};
    fetch(0);
    #pragma unroll
    for (int i = 0; i < GW; ++i) grid[tid * GW + i] = Row::numbers(words[i]);
    r3::lds_barrier();
    #pragma unroll 1
    for (int k0 = KS;; k0 += KS) {
        decode(k0 - KS);
        if (k0 > KS) r3::lds_barrier();  // every wave has read the slice before
        #pragma unroll
        for (int i = 0; i < TM; ++i) *reinterpret_cast<r3::u32x4*>(&s[(tid >> 3) + 32 * i][(tid & 7) * 8]) = next_x[i];
        #pragma unroll
        for (int g = 0; g < 8; ++g) *reinterpret_cast<r3::u32x4*>(&s[BM + tid][8 * g]) = w[g];
        r3::lds_barrier();
        if (k0 < K) fetch(k0);
        if (!idle)
            #pragma unroll
            for (int k = 0; k < KS; k += 16) {
                r3::Frag a[TM], b[TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i) a[i] = r3::frag_lds(sa + 16 * i * LDK + k);
                #pragma unroll
                for (int j = 0; j < TN; ++j) b[j] = r3::frag_lds(sb + 16 * j * LDK + k);
                __builtin_amdgcn_sched_barrier(0);  // all the loads before all the products
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = r3::mma(a[i], b[j], acc[i][j]);
            }
        if (k0 >= K) break;
    }
    const int m = (wave / WN) * 16 * TM + half, n = n0 + (wave % WN) * 16 * TN + l;
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int p = m + 16 * i + 2 * r;
            if (p >= cnt) continue;
            size_t o = (size_t)(item.w + p) * ROWS + n;
            if constexpr (SECOND) if (order != nullptr) o = (size_t)order[item.y + p] * ROWS + n;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                if constexpr (SECOND) static_cast<float*>(y)[o + 16 * j] = acc[i][j][r];
                else static_cast<uint16_t*>(y)[o + 16 * j] = (uint16_t)(r3q_up(r3q_act(acc[i][j][r], clamp_scale, inverse)) >> 16);
            }
        }
#endif
}

// ---- 3. The experts of a lot added to the tokens that use them, in the order of the router. Grid: tokens, Block: 192 (4 columns each) ----------------------------------
__global__ void __launch_bounds__(192) k_r3q_combine(const int32_t* __restrict__ rank, int first, int n, const float* __restrict__ y, const float* __restrict__ wts, bool begins,
                                                     float* __restrict__ z_acc) {
    constexpr int K10 = 10;
    const size_t p0 = (size_t)blockIdx.x * K10;
    const int j = threadIdx.x * 4;
    int r[K10];
    float w[K10];
    uint32_t here = 0u;
    #pragma unroll
    for (int k = 0; k < K10; ++k) { r[k] = rank[p0 + k] - first; w[k] = wts[p0 + k]; }
    #pragma unroll
    for (int k = 0; k < K10; ++k) here |= (unsigned)r[k] < (unsigned)n ? 1u << k : 0u;
    if (here == 0u && !begins) return;
    float4* out = reinterpret_cast<float4*>(z_acc + (size_t)blockIdx.x * 768 + j);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (!begins) acc = *out;
    #pragma unroll
    for (int k = 0; k < K10; ++k)
        if (here >> k & 1u) {
            const float4 v = *reinterpret_cast<const float4*>(y + (size_t)r[k] * 768 + j);
            acc.x = fmaf(v.x, w[k], acc.x);
            acc.y = fmaf(v.y, w[k], acc.y);
            acc.z = fmaf(v.z, w[k], acc.z);
            acc.w = fmaf(v.w, w[k], acc.w);
        }
    *out = acc;
}

// ---- host side ----
bool r3q_on() {
    static const int env = r3_env("NCX_R3_IQ");
    return r3::wanted(r3_switch.iq, env);
}
bool r3q_known(int code) { return code >= DC_IQ1_S && code <= DC_IQ3_S; }

// counts: as k_r3q_count leaves them. who: the experts in the order of the list. room: the pairs that fit in h and y. A lot ends with its sub-group or when they are full.
// An expert goes whole into a lot, or each of its quarters does: room is 5 pairs for each token of a chunk, and pp_begin() takes 16 chunks of 4096 at most. A quarter above room would
// be cut anywhere: right results, which could round differently each time.
int r3q_plan(const int32_t* counts, const int16_t* who, const std::vector<R3qSub>& subs, int room, int32_t* plan, std::vector<R3qLot>& lots) {
    struct Run { int slot, first, n; };
    std::vector<Run> runs;
    int4* const items = reinterpret_cast<int4*>(plan + 4 * 512);
    int at = 0, n_items = 0;
    lots.clear();
    std::fill(plan, plan + 4 * 512, -(1 << 30));
    for (int s = 0; s < (int)subs.size(); ++s) {
        int first = at;
        auto close = [&] {
            if (at == first) return;
            R3qLot lot{s, first, at - first, {}};
            for (int size = 3; size >= 0; --size) {  // 32 (size + 1) pairs: the largest first, they end together and the others fill the card meanwhile
                lot.range[size].x = n_items;
                for (const Run& r : runs)
                    for (int k = 0; k < r.n; k += 128)
                        if (const int n = std::min(128, r.n - k); (n - 1) >> 5 == size) items[n_items++] = make_int4(r.slot, r.first + k, n, r.first + k - first);
                lot.range[size].y = n_items - lot.range[size].x;
            }
            lots.push_back(lot);
            runs.clear();
            first = at;
        };
        for (int j = 0; j < subs[(size_t)s].n; ++j) {
            const int e = who[subs[(size_t)s].first + j];
            int total = 0;
            for (int q = 0; q < 4; ++q) {
                plan[512 * q + e] = at + total;
                total += counts[512 * q + e];
            }
            const bool whole = total <= room;
            for (int q = 0; q < (whole ? 1 : 4); ++q)
                for (int n = whole ? total : counts[512 * q + e]; n > 0;) {
                    const int left = room - (at - first), take = n <= left ? n : n <= room ? 0 : left & ~127;
                    if (take == 0) { close(); continue; }
                    runs.push_back({subs[(size_t)s].first + j, at, take});
                    at += take;
                    n -= take;
                }
        }
        close();
    }
    return n_items;
}

void launch_r3q_count(const int32_t* ids, int np, int32_t* counts, cudaStream_t st) { k_r3q_count<<<1, 1024, 0, st>>>(ids, np, counts); }
void launch_r3q_order(const int32_t* ids, int np, const int32_t* plan, int n_items, int32_t* order, int32_t* rank, int4* items, cudaStream_t st) {
    (void)launch_beside(&k_r3q_order, dim3(1), dim3(1024), st, ids, np, plan, n_items, order, rank, items);
}

template <bool SECOND, int SRC, int TM = 4>
static void r3q_launch(const ExpDesc* list, const int4* items, const int2* ranges, const int32_t* order, const __nv_bfloat16* x, float clamp_scale, void* y, cudaStream_t st,
                       bool beside = false) {  // the items of 128, 96, 64 and 32 pairs side by side
    if (const int2 r = ranges[TM - 1]; r.y > 0) {
        (void)launch_kernel(beside, &k_r3q_mat<TM, SRC, SECOND>, dim3((SECOND ? 768 : 4096) / 256, (unsigned)r.y), dim3(256), st, list, items + r.x, order, x, clamp_scale, 1.f / clamp_scale, y);
        beside = true;
    }
    if constexpr (TM > 1) r3q_launch<SECOND, SRC, TM - 1>(list, items, ranges, order, x, clamp_scale, y, st, beside);
}
template <bool SECOND, class... A>
static void r3q_by_format(int code, A... a) {
    switch (code) {
        case DC_IQ1_S:   return r3q_launch<SECOND, DC_IQ1_S>(a...);
        case DC_IQ1_M:   return r3q_launch<SECOND, DC_IQ1_M>(a...);
        case DC_IQ2_XXS: return r3q_launch<SECOND, DC_IQ2_XXS>(a...);
        case DC_IQ2_XS:  return r3q_launch<SECOND, DC_IQ2_XS>(a...);
        case DC_IQ2_S:   return r3q_launch<SECOND, DC_IQ2_S>(a...);
        case DC_IQ3_XXS: return r3q_launch<SECOND, DC_IQ3_XXS>(a...);
        case DC_IQ3_S:   return r3q_launch<SECOND, DC_IQ3_S>(a...);
    }
}
void launch_r3q_pairs(const ExpDesc* list, int c1, int c2, const int4* items, const int2* ranges, const int32_t* order, const __nv_bfloat16* z, float clamp_scale, __nv_bfloat16* h, float* y,
                      bool in_place, cudaStream_t st) {
    r3q_by_format<false>(c1, list, items, ranges, order, z, clamp_scale, static_cast<void*>(h), st);
    r3q_by_format<true>(c2, list, items, ranges, in_place ? order : nullptr, static_cast<const __nv_bfloat16*>(h), clamp_scale, static_cast<void*>(y), st);
}

void launch_r3q_combine(const int32_t* rank, const R3qLot& lot, const float* y, const float* wts, int T, bool begins, float* z_acc, cudaStream_t st) {
    k_r3q_combine<<<T, 192, 0, st>>>(rank, lot.first, lot.n, y, wts, begins, z_acc);
}

#endif  // STRATA_USE_HIP
