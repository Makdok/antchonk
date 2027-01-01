// ncx_r3_ahead.cuh - the kernels of ncx_r3_ahead.hpp. Included by ncx_main.cu.
#pragma once
#include "ncx_r3_ahead.hpp"
#include "ncx_r3_wait.cuh"

namespace ncx {
namespace r3ahead {

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x16 __attribute__((ext_vector_type(16)));

using namespace r3wait;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
template <int F>
__device__ __forceinline__ void lane_word(uint32_t& v, uint32_t s) { __asm__("v_writelane_b32 %0, %1, %2" : "+v"(v) : "s"(s), "n"(F)); }
// 64 bytes of scalar registers -> 16 bytes in each of the lanes F .. F + 3
template <int F>
__device__ __forceinline__ void lanes4(const u32x16& d, uint32_t* v) {
    lane_word<F>(v[0], d[0]);      lane_word<F>(v[1], d[1]);      lane_word<F>(v[2], d[2]);      lane_word<F>(v[3], d[3]);
    lane_word<F + 1>(v[0], d[4]);  lane_word<F + 1>(v[1], d[5]);  lane_word<F + 1>(v[2], d[6]);  lane_word<F + 1>(v[3], d[7]);
    lane_word<F + 2>(v[0], d[8]);  lane_word<F + 2>(v[1], d[9]);  lane_word<F + 2>(v[2], d[10]); lane_word<F + 2>(v[3], d[11]);
    lane_word<F + 3>(v[0], d[12]); lane_word<F + 3>(v[1], d[13]); lane_word<F + 3>(v[2], d[14]); lane_word<F + 3>(v[3], d[15]);
}
#endif

// Waits for the answer of the host, then brings the table of the experts up to date and lists the copies. All the reads leave together: one round trip.
// The entries that change are read by nobody now: those of this layer belong to experts that its router found missing, the others to layers whose router comes later.
__global__ void k_ahead_job(const AheadBox* __restrict__ b, AheadCtl* c, uint32_t tag, uint32_t limit_ms, ExpDesc* __restrict__ tab, AheadJob* __restrict__ job) {
    __shared__ uint32_t s_n;
    const int i = threadIdx.x;
    if (i == 0) {
        const uint32_t v = wait_for(&b->list, tag, &c->stop, limit_ms, WHO_JOB);
        s_n = v;
        job->nc = (int32_t)(v & 0xffu);
        job->n_late = (int32_t)(v >> 16 & 0xffu);
    }
    __syncthreads();
    const uint32_t n = s_n;
    if (n == 0) return;
    __threadfence_system();
    if (i < (int)(n & 0xffu)) {
        const uint8_t* src = b->src[i];
        uint8_t* dst = b->dst[i];
        const uint32_t bytes = b->bytes[i], mid = b->mid[i];
        job->src[i] = src;
        job->dst[i] = dst;
        job->bytes[i] = bytes;
        job->mid[i] = mid;
    }
    if (i < (int)(n >> 16 & 0xffu)) job->late[i] = b->late[i];
    if (i < (int)(n >> 8 & 0xffu)) {
        const int g = b->g[i];
        const ExpDesc d = b->d[i];
        tab[g] = d;
    }
}

__global__ void k_ahead_wait(const uint32_t* word, AheadCtl* c, uint32_t tag, uint32_t limit_ms) {
    if (threadIdx.x == 0) (void)wait_for(word, tag, &c->stop, limit_ms, WHO_GATE);
}
// The gate of a layer on sx. The logits of the layer before have been read: their places are emptied for the kernel that will wait for the next ones.
__global__ void k_ahead_start(const uint32_t* word, AheadCtl* c, uint32_t tag, uint32_t limit_ms, u32x4* logits, int n, int rows) {
    for (int i = threadIdx.x; i < n; i += 32) logits[i] = u32x4{EMPTY, EMPTY, EMPTY, EMPTY};
    if (threadIdx.x == 0) wait_all(word, rows, tag, &c->stop, limit_ms, WHO_START);
}
// All that was launched on this queue is done: whoever polls `word` may go on.
__global__ void k_ahead_open(uint32_t* word, uint32_t tag) {
    if (threadIdx.x != 0) return;
    __threadfence_system();
    put(*word, tag);
}

// One wave per block. The waves share the slabs, 256 bytes at a time: four scalar loads, then one store of 16 bytes by half of the lanes. `part`: 0 = the first matrix of every expert, 1 = the second.
__global__ void k_ahead_copy(const AheadJob* __restrict__ job, uint32_t waves, int part) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    const int n = job->nc;
    if (n <= 0) return;
    const uint32_t lane = threadIdx.x;
    uint32_t r = blockIdx.x;  // row of the slab at hand
    for (int s = 0; s < n; ++s) {
        const uint32_t mid = same(job->mid[s]), from = part == 0 ? 0u : mid, bytes = part == 0 ? mid : same(job->bytes[s]) - mid, last = (bytes - 1u) & ~63u, per = (bytes + 255u) / 256u;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(same64(reinterpret_cast<uint64_t>(job->src[s]))) + from;
        uint8_t* dst = reinterpret_cast<uint8_t*>(same64(reinterpret_cast<uint64_t>(job->dst[s]))) + from;
        for (; r < per; r += waves) {
            const uint32_t at = r * 256u;
            if (at >= bytes) continue;
            const uint8_t *a = src + at, *b = src + min(at + 64u, last), *c = src + min(at + 128u, last), *d = src + min(at + 192u, last);  // never past the slab
            u32x16 q[4];
            __asm__ volatile(
                "s_load_b512 %0, %4, 0x0 glc dlc\n s_load_b512 %1, %5, 0x0 glc dlc\n s_load_b512 %2, %6, 0x0 glc dlc\n s_load_b512 %3, %7, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)"
                : "=&s"(q[0]), "=&s"(q[1]), "=&s"(q[2]), "=&s"(q[3]) : "s"(a), "s"(b), "s"(c), "s"(d) : "memory");
            uint32_t v[4] = {0, 0, 0, 0};
            lanes4<0>(q[0], v);
            lanes4<4>(q[1], v);
            lanes4<8>(q[2], v);
            lanes4<12>(q[3], v);
            if (lane < 16u && at + lane * 16u < bytes) __builtin_nontemporal_store(u32x4{v[0], v[1], v[2], v[3]}, reinterpret_cast<u32x4*>(dst + at + lane * 16u));  // past the cache of the card
        }
        r -= per;  // the rows go on from one slab to the next, so the waves end together
    }
#endif
}

}  // namespace r3ahead

void ahead_launch_job(const AheadBox* b, AheadCtl* c, uint32_t tag, int rows, uint32_t limit_ms, ExpDesc* tab, AheadJob* job, cudaStream_t sc) {
    r3ahead::k_ahead_job<<<1, (rows * 20 + 31) / 32 * 32, 0, sc>>>(b, c, tag, limit_ms, tab, job);
}
void ahead_launch_copy(const AheadJob* job, int part, cudaStream_t sc) {
    if (part == 1 && launch_beside(r3ahead::k_ahead_copy, dim3(AHEAD_COPY_WAVES), dim3(32), sc, job, (uint32_t)AHEAD_COPY_WAVES, part) == cudaSuccess) return;
    r3ahead::k_ahead_copy<<<AHEAD_COPY_WAVES, 32, 0, sc>>>(job, (uint32_t)AHEAD_COPY_WAVES, part);
}
void ahead_launch_open(uint32_t* word, uint32_t tag, cudaStream_t s) { r3ahead::k_ahead_open<<<1, 32, 0, s>>>(word, tag); }
void ahead_launch_wait(const uint32_t* word, AheadCtl* c, uint32_t tag, uint32_t limit_ms, cudaStream_t s) { r3ahead::k_ahead_wait<<<1, 32, 0, s>>>(word, c, tag, limit_ms); }
void ahead_launch_start(const uint32_t* word, AheadCtl* c, uint32_t tag, uint32_t limit_ms, float* logits, int n, int rows, cudaStream_t s) {
    r3ahead::k_ahead_start<<<1, 32, 0, s>>>(word, c, tag, limit_ms, reinterpret_cast<r3ahead::u32x4*>(logits), n / 4, rows);
}

bool ahead_card_ok() {  // gfx11: the gates need its clock
    int dev = 0;
    cudaDeviceProp p{};
    return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
}

}  // namespace ncx
