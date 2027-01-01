// ncx_r3_io.cuh - the kernels of ncx_r3_io.hpp. Included by ncx_main.cu.
#pragma once
#include <cfloat>

#include "ncx_r3_io.hpp"

namespace ncx {
namespace r3io {

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

__global__ void k_io_up(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, uint32_t words) {
    const uint32_t at = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (at + 4u <= words) *reinterpret_cast<u32x4*>(dst + at) = *reinterpret_cast<const u32x4*>(src + at);
    else for (uint32_t i = at; i < words; ++i) dst[i] = src[i];
}

// ---- the next token: one launch for all the rows of logits, a row to IO_BLOCKS blocks of 256 lanes -----------------------------------------------------------------------------------
// f(logit, token) for the 16 tokens of a lane, in rising order. They are all asked from the memory before the first one is looked at.
template <class F>
__device__ __forceinline__ void share(const float* row, int V, F&& f) {
    u32x4 v[4];
    int at[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        at[j] = (blockIdx.x * 4 + j) * 1024 + threadIdx.x * 4;
        v[j] = at[j] + 4 <= V ? *reinterpret_cast<const u32x4*>(row + at[j]) : u32x4{0xFF800000u, 0xFF800000u, 0xFF800000u, 0xFF800000u};
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) f(__uint_as_float(v[j][k]), at[j] + k);
}
// An integer in the order of the floats (-0 counts as 0), and back.
__device__ __forceinline__ uint32_t order(float v) {
    const int32_t s = v == 0.f ? 0 : __float_as_int(v);
    return s < 0 ? ~(uint32_t)s : (uint32_t)s | 0x80000000u;
}
__device__ __forceinline__ float unorder(uint32_t o) { return __uint_as_float(o & 0x80000000u ? o & 0x7FFFFFFFu : ~o); }
// Every block brings the best of its lanes, the lowest token among equals. True in one thread of the last block of the row: `best` is the one of the whole row, and the meeting point is clear again.
__device__ __forceinline__ bool meet(float bv, int32_t bi, IoAmax* t, unsigned long long& best) {
    __shared__ unsigned long long s_key[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    uint32_t hi = order(bv), lo = (uint32_t)~bi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t h2 = __shfl_xor_sync(0xFFFFFFFFu, hi, off), l2 = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
        if (h2 > hi || (h2 == hi && l2 > lo)) { hi = h2; lo = l2; }
    }
    if (lane == 0) s_key[wave] = (unsigned long long)hi << 32 | lo;
    __syncthreads();
    if (threadIdx.x != 0) return false;
    unsigned long long key = s_key[0];
    for (int w = 1; w < 8; ++w) if (s_key[w] > key) key = s_key[w];
    atomicMax(&t->best, key);
    __threadfence();
    if (atomicAdd(&t->arrived, 1u) != gridDim.x - 1) return false;
    __threadfence();
    best = atomicExch(&t->best, 0ull);
    atomicExch(&t->arrived, 0u);
    return true;
}
__device__ __forceinline__ void tell(unsigned long long* out, uint32_t tag, unsigned long long best) {
    *const_cast<volatile unsigned long long*>(out) = (unsigned long long)tag << 32 | (uint32_t)~(uint32_t)best;
    __threadfence_system();
}

// The largest logit of every row: its token to the host, or its value to the kernels below (draw not null).
__global__ void k_io_argmax(const float* __restrict__ logits, int V, IoAmax* __restrict__ tmp, unsigned long long* __restrict__ out, uint32_t tag, IoDraw* __restrict__ draw) {
    const int row = blockIdx.y;
    float bv = -FLT_MAX;
    int32_t bi = 0;
    share(logits + (size_t)row * V, V, [&](float v, int i) { if (v > bv) { bv = v; bi = i; } });
    unsigned long long best;
    if (!meet(bv, bi, tmp + row, best)) return;
    if (!draw) return tell(out + row, tag, best);
    draw[row].top = unorder((uint32_t)(best >> 32));
    draw[row].upto = IO_STEPS - 1;
    draw[row].bin = ~0u;
}

// How far a logit is below the largest one, in 65,536 steps for 27.7 temperatures. What is further has less than 2^-40 of the weight of the first token: the last step, which weighs nothing.
__device__ __forceinline__ uint32_t depth(float top, float v, float per_t) {
    const float d = (top - v) * per_t;
    return d < (float)(IO_STEPS - 1) ? (uint32_t)d : IO_STEPS - 1;
}
constexpr float STEPS_PER_T = (float)IO_STEPS / 27.7258872f;

// top_k and top_p: down to which step the tokens of a row are kept. Two launches: 256 bins of 256 steps, then the 256 steps of the bin that holds the limit; tokens on the same step
// as the last one kept stay too. top_k > 0: the k most likely ones, else the most likely ones that make top_p of the mass of those still there. The sums are integers: whatever the order of
// the blocks, the same limit.
__global__ void k_io_limit(const float* __restrict__ logits, int V, IoDraw* __restrict__ draw, unsigned long long* __restrict__ hist, float inv_t, float top_p, int top_k, bool fine) {
    __shared__ unsigned long long s_h[256];
    __shared__ uint32_t s_last;
    const int row = blockIdx.y, tid = threadIdx.x;
    IoDraw* t = draw + row;
    unsigned long long* const h = hist + row * 256;
    const float top = t->top;
    const uint32_t upto = t->upto, bin = t->bin;
    s_h[tid] = 0ull;
    __syncthreads();
    share(logits + (size_t)row * V, V, [&](float v, int) {
        const uint32_t q = depth(top, v, STEPS_PER_T * inv_t);
        if (q > upto || q == IO_STEPS - 1 || (fine && (q >> 8) != bin)) return;
        const unsigned long long m = top_k > 0 ? 1ull : (unsigned long long)(expf((v - top) * inv_t) * 1099511627776.f);
        atomicAdd(&s_h[fine ? q & 255u : q >> 8], m);
    });
    __syncthreads();
    if (s_h[tid] != 0ull) atomicAdd(h + tid, s_h[tid]);
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(&t->arrived, 1u) == gridDim.x - 1 ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const unsigned long long own = atomicExch(h + tid, 0ull);
    unsigned long long sum = own;
    s_h[tid] = sum;
    for (int s = 1; s < 256; s <<= 1) {  // the sum up to this bin
        __syncthreads();
        const unsigned long long v = tid >= s ? s_h[tid - s] : 0ull;
        __syncthreads();
        s_h[tid] = sum += v;
    }
    __syncthreads();
    const unsigned long long before = fine ? t->before : 0ull;
    unsigned long long goal = fine ? t->goal : top_k > 0 ? (unsigned long long)top_k : (unsigned long long)ceil((double)top_p * (double)s_h[255]);
    if (goal == 0ull) goal = 1ull;
    __syncthreads();
    if (tid == 0) {
        t->arrived = 0u;
        if (!fine && s_h[255] < goal) t->bin = ~0u;  // fewer tokens than asked for: no limit
    }
    if (own == 0ull || before + sum < goal || before + (sum - own) >= goal) return;
    if (fine) {
        t->upto = bin << 8 | (uint32_t)tid;
    } else {
        t->bin = (uint32_t)tid;
        t->before = sum - own;
        t->goal = goal;
    }
}

// A token drawn for every row, among those that are left.
__global__ void k_io_draw(const float* __restrict__ logits, int V, const IoDraw* __restrict__ draw, IoAmax* __restrict__ tmp, unsigned long long* __restrict__ out, uint32_t tag, Chance c, float low,
                          uint32_t place) {
    const int row = blockIdx.y;
    const float top = draw[row].top, line = top + low;
    const uint32_t upto = draw[row].upto;
    float bv = -FLT_MAX;
    int32_t bi = 0;
    share(logits + (size_t)row * V, V, [&](float v, int i) {
        if (!(v >= line) || depth(top, v, STEPS_PER_T * c.inv_t) > upto) return;
        const float n = (v - top) * c.inv_t + chance_g(c, place + (uint32_t)row, (uint32_t)i);
        if (n > bv) { bv = n; bi = i; }
    });
    unsigned long long best;
    if (meet(bv, bi, tmp + row, best)) tell(out + row, tag, best);
}

}  // namespace r3io

void io_launch_up(void* dst, const void* src, size_t bytes, cudaStream_t st) {
    r3io::k_io_up<<<(int)((bytes + 4095) / 4096), 256, 0, st>>>(static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src), (uint32_t)(bytes / 4));
}
void io_launch_pick(const float* logits, int V, int rows, const Draw& d, uint32_t place, const IoRoom& m, unsigned long long* out, uint32_t tag, cudaStream_t st) {
    using namespace r3io;
    const dim3 g((V + 4095) / 4096, rows);
    k_io_argmax<<<g, 256, 0, st>>>(logits, V, m.meet, out, tag, d.on() ? m.draw : nullptr);
    if (!d.on()) return;
    for (int pass = 0; pass < 2; ++pass) {
        const int k = pass == 0 ? d.top_k : 0;
        if (pass == 0 ? k == 0 || k >= V : d.top_p >= 1.f) continue;
        k_io_limit<<<g, 256, 0, st>>>(logits, V, m.draw, m.hist, d.c.inv_t, d.top_p, k, false);
        k_io_limit<<<g, 256, 0, st>>>(logits, V, m.draw, m.hist, d.c.inv_t, d.top_p, k, true);
    }
    k_io_draw<<<g, 256, 0, st>>>(logits, V, m.draw, m.meet, out, tag, d.c, d.low, place);
}

}  // namespace ncx
