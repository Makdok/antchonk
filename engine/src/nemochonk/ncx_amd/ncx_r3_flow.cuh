// ncx_r3_flow.cuh - the kernels of ncx_r3_flow.hpp. Included by ncx_kernels.cu.
#pragma once
#include "ncx_r3_common.cuh"
#include "ncx_r3_flow.hpp"
#include "ncx_r3_wait.cuh"

namespace ncx {
namespace r3flow {

__global__ void k_flow_ids(const int32_t* __restrict__ ids, int n_ids, const uint32_t* __restrict__ latent, int n_latent, uint32_t tag, uint32_t* __restrict__ out) {
    const int t = threadIdx.x;
    if (n_latent > 0) {
        for (int i = t; i < n_latent; i += 128) out[FLOW_LATENT + i] = latent[i];
        __threadfence_system();  // each wave sees its own stores out,
        __syncthreads();         // then waits for the others: no id is visible before the whole latent
    }
    if (t < n_ids) *reinterpret_cast<volatile uint32_t*>(out + t) = tag | (uint32_t)ids[t];
    __threadfence_system();
}

// `tab` and `pairs` are also arguments of the expert kernels: the runtime orders two launches by their pointer arguments only, and never looks inside the table.
__global__ void k_flow_table(const FlowTable t, ExpDesc* __restrict__ tab, int32_t* __restrict__ pairs) {
    #pragma unroll
    for (int i = 0; i < FLOW_IDS; ++i) {  // constant indices: a variable one would copy the argument to the stack
        if (threadIdx.x == i && i < t.n) {
            tab[t.e[i]] = t.d[i];
            pairs[i] = t.pair[i];
        }
    }
}

__global__ void k_flow_read_ids(const int32_t* __restrict__ ids, int n, uint32_t tag, uint32_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) *reinterpret_cast<volatile uint32_t*>(out + i) = tag | (uint32_t)ids[i];
    __threadfence_system();
}

// One group per row: `words` of latent, then the number of the layer at the place of the row.
__global__ void k_flow_read_latent(const uint32_t* __restrict__ latent, int words, uint32_t seq, uint32_t* __restrict__ out, uint32_t* __restrict__ there) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < words; i += blockDim.x) out[row * words + i] = latent[row * words + i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *reinterpret_cast<volatile uint32_t*>(there + row) = seq;
    __threadfence_system();
}

}  // namespace r3flow

bool launch_flow_read(const int32_t* ids, int n_ids, uint32_t tag, uint32_t* out, const __nv_bfloat16* latent, int rows, int lat, uint32_t seq, uint32_t* out_latent, uint32_t* there, cudaStream_t st) {
    if (!r3::card_ok() || (lat & 1) != 0 || !r3::may_launch()) return false;
    (void)launch_kernel(false, r3flow::k_flow_read_ids, dim3((n_ids + 127) / 128), dim3(128), st, ids, n_ids, tag, out);
    if (out_latent) (void)launch_beside(r3flow::k_flow_read_latent, dim3(rows), dim3(128), st, reinterpret_cast<const uint32_t*>(latent), lat / 2, seq, out_latent, there);
    return r3::launched("router ids of a read by mapped memory");
}

bool launch_flow_ids(const int32_t* ids, int n_ids, const __nv_bfloat16* latent, int n_latent, uint32_t seq, uint32_t* out, cudaStream_t st) {
    if (!r3::card_ok() || (n_latent & 1) != 0 || !r3::may_launch()) return false;
    r3flow::k_flow_ids<<<1, 128, 0, st>>>(ids, n_ids, reinterpret_cast<const uint32_t*>(latent), n_latent / 2, seq << 16, out);
    return r3::launched("router ids by mapped memory");
}

bool launch_flow_table(const FlowTable& t, ExpDesc* tab, int32_t* pairs, cudaStream_t st) {
    if (!r3::card_ok() || !r3::may_launch()) return false;
    r3flow::k_flow_table<<<1, 32, 0, st>>>(t, tab, pairs);
    return r3::launched("expert table by arguments");
}

}  // namespace ncx
