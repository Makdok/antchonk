// ncx_r3_head.cuh - 2-plane Q4_K lm_head kernels for RDNA3 (gfx11, wave32).
// Included by ncx_kernels.cu on HIP after ncx_r3_decode.cuh (inside namespace ncx).
#pragma once
#if defined(STRATA_USE_HIP)

#include <cfloat>
#include <cmath>
#include "ncx_r3_head.hpp"

namespace ncx {
namespace r3head {

using u32x2_h = unsigned __attribute__((ext_vector_type(2)));
using i32x4_h = int __attribute__((ext_vector_type(4)));
using i32x8_h = int __attribute__((ext_vector_type(8)));

#if STRATA_HIP_UNSLOTH_WMMA_GFX11
__device__ __forceinline__ u32x4_h swap16_u4(u32x4_h v) {
    return u32x4_h{r3::swap16(v.x), r3::swap16(v.y), r3::swap16(v.z), r3::swap16(v.w)};
}
__device__ __forceinline__ unsigned long long max16_key_dpp(unsigned long long k) {
    uint32_t hi = static_cast<uint32_t>(k >> 32), lo = static_cast<uint32_t>(k);
    auto cmp = [&](uint32_t h2, uint32_t l2) {
        if (h2 > hi || (h2 == hi && l2 > lo)) { hi = h2; lo = l2; }
    };
    cmp(r3::swap_xor<1>(hi), r3::swap_xor<1>(lo));
    cmp(r3::swap_xor<2>(hi), r3::swap_xor<2>(lo));
    cmp(r3::swap_xor<4>(hi), r3::swap_xor<4>(lo));
    cmp(r3::swap_xor<8>(hi), r3::swap_xor<8>(lo));
    return (static_cast<unsigned long long>(hi) << 32) | lo;
}
__device__ __forceinline__ unsigned long long max32_key_dpp(unsigned long long k) {
    k = max16_key_dpp(k);
    uint32_t hi = static_cast<uint32_t>(k >> 32), lo = static_cast<uint32_t>(k);
    const uint32_t h2 = r3::swap16(hi), l2 = r3::swap16(lo);
    if (h2 > hi || (h2 == hi && l2 > lo)) { hi = h2; lo = l2; }
    return (static_cast<unsigned long long>(hi) << 32) | lo;
}
#endif

__device__ __forceinline__ uint32_t f_ord(float v) {
    const int32_t s = (v == 0.f) ? 0 : __float_as_int(v);
    return s < 0 ? ~static_cast<uint32_t>(s) : static_cast<uint32_t>(s) | 0x80000000u;
}
__device__ __forceinline__ float f_unord(uint32_t o) {
    return __uint_as_float((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}
__device__ __forceinline__ uint32_t pack16_u2(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    return (w0 & 0x03030303u) | ((w1 & 0x03030303u) << 2) | ((w2 & 0x03030303u) << 4) | ((w3 & 0x03030303u) << 6);
}
__device__ __forceinline__ i32x4_h unpack16_u2(uint32_t p) {
    return i32x4_h{
        static_cast<int>(p & 0x03030303u),
        static_cast<int>((p >> 2) & 0x03030303u),
        static_cast<int>((p >> 4) & 0x03030303u),
        static_cast<int>((p >> 6) & 0x03030303u)
    };
}

// Exact Q4_K dot product for 1 row from tile16 layout (bit-identical to k_r3_gemv_iq<DC_Q4_K>)
__device__ __forceinline__ float exact_tile16_dot(
    const uint8_t* raw, const int2* xq2, const float* xsc, int m, int row, int lane) {
    const int ib = lane >> 2;
    float acc = 0.0f;
    #pragma clang loop unroll_count(4)
    for (int sbi = 0; sbi < HEAD_NSB; ++sbi) {
        int w0, w1;
        float ws, wm;
        q4k_2p_dec8(raw, row, sbi, lane, w0, w1, ws, wm);
        const int2 q = xq2[static_cast<size_t>(m) * 384 + sbi * 32 + lane];
        const float xs = xsc[static_cast<size_t>(m) * 96 + sbi * 8 + ib];
        int sa = __dp4a(0x01010101, q.x, 0);
        sa = __dp4a(0x01010101, q.y, sa);
        int isum = __dp4a(w0, q.x, 0);
        isum = __dp4a(w1, q.y, isum);
        acc += xs * (ws * static_cast<float>(isum) - wm * static_cast<float>(sa));
    }
    return r3dec::wsum_lo2hi(acc);
}

// ============================================================================
// 1. In-place 16-row tile repack + residual L2 norm (1 float/row) + max(res_norm)
//    Runs once at model load time. Zero extra weight memory.
// ============================================================================
__global__ void __launch_bounds__(256) k_repack_tile16_inplace(
    uint8_t* __restrict__ raw, float* __restrict__ res_norm, uint32_t* __restrict__ d_rn_max, int N) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    __shared__ uint8_t s_tile[TILE_BYTES];  // 27,648 B
    const int tile = static_cast<int>(blockIdx.x);
    if (tile * 16 >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    uint8_t* tbase = raw + static_cast<size_t>(tile) * TILE_BYTES;
    for (int i = tid; i < static_cast<int>(TILE_BYTES / 16); i += 256) {
        reinterpret_cast<u32x4_h*>(s_tile)[i] = reinterpret_cast<const u32x4_h*>(tbase)[i];
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid, l = lane & 15, h = lane >> 4;
        const uint8_t* srow = s_tile + l * 1728;
        uint8_t* htile = tbase;
        uint8_t* ltile = tbase + TILE_HI_BYTES;
        float r2 = 0.0f;

        for (int p = 0; p < 6; ++p) {
            uint8_t* hpair = htile + static_cast<size_t>(p) * PAIR_BYTES;
            reinterpret_cast<u32x4_h*>(hpair)[lane] = *reinterpret_cast<const u32x4_h*>(srow + (2 * p + h) * 144);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int sbi = 2 * p + sub;
                const uint8_t* sb = srow + sbi * 144;
                const u32x4_h hdr = *reinterpret_cast<const u32x4_h*>(sb);
                uint8_t* hsb = hpair + 512 + sub * 1024;
                uint8_t* lsb = ltile + static_cast<size_t>(sbi) * SB_LO_BYTES;
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int ib0 = q * 4 + h * 2;
                    float ws_e, wm_e, ws_o, wm_o;
                    decode_q4k_hdr(hdr, ib0, ws_e, wm_e);
                    decode_q4k_hdr(hdr, ib0 + 1, ws_o, wm_o);
                    const uint8_t* qs = sb + 16 + (ib0 >> 1) * 32;
                    const u32x4_h r0 = *reinterpret_cast<const u32x4_h*>(qs + 0);
                    const u32x4_h r1 = *reinterpret_cast<const u32x4_h*>(qs + 16);
                    float se = 0.0f, so = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        const uint8_t byte = qs[k];
                        const float be = static_cast<float>(byte & 3u) - 1.5f;
                        const float bo = static_cast<float>((byte >> 4) & 3u) - 1.5f;
                        se += be * be;
                        so += bo * bo;
                    }
                    r2 += ws_e * ws_e * se + ws_o * ws_o * so;

                    reinterpret_cast<u32x4_h*>(hsb + q * 512)[lane] = u32x4_h{
                        pack16_u2(r0.x >> 2, r0.y >> 2, r0.z >> 2, r0.w >> 2),
                        pack16_u2(r1.x >> 2, r1.y >> 2, r1.z >> 2, r1.w >> 2),
                        pack16_u2(r0.x >> 6, r0.y >> 6, r0.z >> 6, r0.w >> 6),
                        pack16_u2(r1.x >> 6, r1.y >> 6, r1.z >> 6, r1.w >> 6)
                    };
                    reinterpret_cast<u32x4_h*>(lsb + q * 512)[lane] = u32x4_h{
                        pack16_u2(r0.x, r0.y, r0.z, r0.w),
                        pack16_u2(r1.x, r1.y, r1.z, r1.w),
                        pack16_u2(r0.x >> 4, r0.y >> 4, r0.z >> 4, r0.w >> 4),
                        pack16_u2(r1.x >> 4, r1.y >> 4, r1.z >> 4, r1.w >> 4)
                    };
                }
            }
        }
        const float r2_other = r3::swap16(r2);
        const float rn = sqrtf((r2 + r2_other) * (1.0f / static_cast<float>(HEAD_K)));
        if (h == 0) {
            res_norm[tile * 16 + l] = rn;
            float rmx = rn;
            rmx = fmaxf(rmx, r3::swap_xor<1>(rmx));
            rmx = fmaxf(rmx, r3::swap_xor<2>(rmx));
            rmx = fmaxf(rmx, r3::swap_xor<4>(rmx));
            rmx = fmaxf(rmx, r3::swap_xor<8>(rmx));
            if (l == 0) atomicMax(d_rn_max, f_ord(rmx));
        }
    }
#endif
}

// ============================================================================
// 2. Prep: compute xsc_pad, xsum32, x_norm from ActSlot (xq, xsc) & reset per-call counters
// ============================================================================
__global__ void __launch_bounds__(96) k_head_prep(
    const int8_t* __restrict__ xq, const float* __restrict__ xsc, int M, HeadState* __restrict__ st) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) {
        st->xsc_pad[m * 96 + tid] = 0.0f;
        st->xsum32[m * 96 + tid] = 0.0f;
        return;
    }
    __shared__ float s_x2[96];
    const int4* qp = reinterpret_cast<const int4*>(xq + static_cast<size_t>(m) * HEAD_K + tid * 32);
    const int4 a = qp[0], b = qp[1];
    int sq = __dp4a(0x01010101, a.x, 0);
    sq = __dp4a(0x01010101, a.y, sq);
    sq = __dp4a(0x01010101, a.z, sq);
    sq = __dp4a(0x01010101, a.w, sq);
    sq = __dp4a(0x01010101, b.x, sq);
    sq = __dp4a(0x01010101, b.y, sq);
    sq = __dp4a(0x01010101, b.z, sq);
    sq = __dp4a(0x01010101, b.w, sq);
    int sq2 = __dp4a(a.x, a.x, 0);
    sq2 = __dp4a(a.y, a.y, sq2);
    sq2 = __dp4a(a.z, a.z, sq2);
    sq2 = __dp4a(a.w, a.w, sq2);
    sq2 = __dp4a(b.x, b.x, sq2);
    sq2 = __dp4a(b.y, b.y, sq2);
    sq2 = __dp4a(b.z, b.z, sq2);
    sq2 = __dp4a(b.w, b.w, sq2);
    const float sc = xsc[static_cast<size_t>(m) * 96 + tid];
    st->xsc_pad[m * 96 + tid] = sc;
    st->xsum32[m * 96 + tid] = sc * static_cast<float>(sq);
    s_x2[tid] = sc * sc * static_cast<float>(sq2);
    r3::lds_barrier();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 96; ++i) tot += s_x2[i];
        st->x_norm[m] = sqrtf(tot);
        st->row_best[m] = 0ull;
        st->row_top[m] = 0u;
        st->g_arrived[m] = 0u;
        if (m == 0) {
            st->cand_cnt = 0u;
            st->p2_arrived = 0u;
        }
    }
#endif
}

// ============================================================================
// 3. Pass 1: WMMA iu8_16x16x16 coarse GEMV reading ONLY high plane (960 B/row = 251.7 MB)
//    Zero global atomics, zero res_norm reads! Writes approx logits + per-block argmax key.
// ============================================================================
template <int NR, bool SINGLE_M>
__global__ void __launch_bounds__(256) k_head_pass1(
    const uint8_t* __restrict__ raw,
    const int8_t* __restrict__ xq,
    int N, int M,
    float* __restrict__ approx,
    HeadState* __restrict__ st) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int M_CAP = SINGLE_M ? 1 : (NR * 2);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int l = lane & 15, h = lane >> 4;
    const int tile = static_cast<int>(blockIdx.x) * 8 + warp;
    const int row0 = tile * 16;
    const bool tile_ok = (row0 < N);
    const uint8_t* htile = raw + static_cast<size_t>(tile_ok ? tile : 0) * TILE_BYTES;
    const i32x4_h* xq16 = reinterpret_cast<const i32x4_h*>(xq);
    const int m_a = SINGLE_M ? 0 : ((l < M) ? l : 0);

    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    #pragma clang loop unroll(disable)
    for (int p = 0; p < 6; ++p) {
        const uint8_t* hpair = htile + static_cast<size_t>(p) * PAIR_BYTES;
        const u32x4_h hdr_pair = __builtin_nontemporal_load(reinterpret_cast<const u32x4_h*>(hpair + lane * 16));
        const u32x4_h q0_0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4_h*>(hpair + 512 + lane * 16));
        const u32x4_h q1_0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4_h*>(hpair + 1024 + lane * 16));
        const u32x4_h hdr_sw = swap16_u4(hdr_pair);

        auto do_sb = [&](int sbi, const u32x4_h& hdr, const u32x4_h& q0, const u32x4_h& q1) {
            const float d = fp16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            const float dmin = fp16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
            auto do_quad = [&](int q, const u32x4_h& qv) {
                const u32x4_h qsw = swap16_u4(qv);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const u32x4_h qw = (h == half) ? qv : qsw;
                    #pragma unroll
                    for (int pair_i = 0; pair_i < 2; ++pair_i) {
                        const int ib = q * 4 + half * 2 + pair_i;
                        const uint32_t p_lo = (pair_i == 0) ? qw.x : qw.z;
                        const uint32_t p_hi = (pair_i == 0) ? qw.y : qw.w;
                        uint32_t sc, mn;
                        if (ib < 4) {
                            sc = (hdr.y >> (8 * ib)) & 63u;
                            mn = (hdr.z >> (8 * ib)) & 63u;
                        } else {
                            const int j = ib - 4;
                            const uint32_t bh = (hdr.w >> (8 * j)) & 0xFFu;
                            const uint32_t bs = (hdr.y >> (8 * j)) & 0xFFu;
                            const uint32_t bm = (hdr.z >> (8 * j)) & 0xFFu;
                            sc = (bh & 0xFu) | ((bs >> 6) << 4);
                            mn = (bh >> 4) | ((bm >> 6) << 4);
                        }
                        const float ws = d * static_cast<float>(sc);
                        const float wm = dmin * static_cast<float>(mn);
                        const float ws4 = 4.0f * ws;
                        const float wb = fmaf(1.5f, ws, -wm);
                        const int sc_i = sbi * 8 + ib;

                        const i32x4_h a_lo = xq16[static_cast<size_t>(m_a) * 192 + sc_i * 2 + 0];
                        const i32x4_h a_hi = xq16[static_cast<size_t>(m_a) * 192 + sc_i * 2 + 1];
                        i32x8_h c = {0, 0, 0, 0, 0, 0, 0, 0};
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, false, unpack16_u2(p_lo), c, false);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, false, unpack16_u2(p_hi), c, false);

                        if constexpr (SINGLE_M) {
                            acc[0] = fmaf(ws4 * st->xsc_pad[sc_i], static_cast<float>(c[0]), fmaf(wb, st->xsum32[sc_i], acc[0]));
                        } else {
                            #pragma unroll
                            for (int r = 0; r < NR; ++r) {
                                const int m0 = 2 * r, m1 = 2 * r + 1;
                                const float xs = (h == 0) ? st->xsc_pad[m0 * 96 + sc_i] : st->xsc_pad[m1 * 96 + sc_i];
                                const float xsum = (h == 0) ? st->xsum32[m0 * 96 + sc_i] : st->xsum32[m1 * 96 + sc_i];
                                acc[r] = fmaf(ws4 * xs, static_cast<float>(c[r]), fmaf(wb, xsum, acc[r]));
                            }
                        }
                    }
                }
            };
            do_quad(0, q0);
            do_quad(1, q1);
        };

        const u32x4_h hdr0 = (h == 0) ? hdr_pair : hdr_sw;
        const u32x4_h hdr1 = (h == 1) ? hdr_pair : hdr_sw;
        do_sb(2 * p + 0, hdr0, q0_0, q1_0);
        const u32x4_h q0_1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4_h*>(hpair + 1536 + lane * 16));
        const u32x4_h q1_1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4_h*>(hpair + 2048 + lane * 16));
        do_sb(2 * p + 1, hdr1, q0_1, q1_1);
    }

    __shared__ unsigned long long s_am[M_CAP][8];
    const int row = row0 + l;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int m = 2 * r + h;
        if (SINGLE_M ? (h == 0) : (m < M)) {
            unsigned long long key = 0ull;
            if (tile_ok) {
                const float v = acc[r];
                approx[static_cast<size_t>(m) * N + row] = v;
                key = (static_cast<unsigned long long>(f_ord(v)) << 32) | static_cast<uint32_t>(~row);
            }
            key = max16_key_dpp(key);
            if (l == 0) s_am[m][warp] = key;
        }
    }
    r3::lds_barrier();
    if (tid < M) {
        unsigned long long b = s_am[tid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (s_am[tid][w] > b) b = s_am[tid][w];
        st->blk_amax[tid][blockIdx.x] = b;
    }
#endif
}

// 3b. Reduce per-block argmax -> find u* = argmax(approx[m]) -> compute EXACT logit z(u*) in warp 0!
//     Gives an EXACT zero-error lower bound lmax[m] = z(u*), cutting candidate count by ~50x!
__global__ void __launch_bounds__(256) k_head_reduce_bounds(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    HeadState* __restrict__ st, float k_sigma, float rn_max, int n_blocks) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    unsigned long long b = 0ull;
    for (int i = tid; i < n_blocks; i += 256) {
        const unsigned long long v = st->blk_amax[m][i];
        if (v > b) b = v;
    }
    b = max32_key_dpp(b);
    __shared__ unsigned long long s_b[8];
    __shared__ unsigned long long s_best;
    if (lane == 0) s_b[warp] = b;
    r3::lds_barrier();
    if (tid == 0) {
        unsigned long long fb = s_b[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (s_b[w] > fb) fb = s_b[w];
        s_best = fb;
    }
    r3::lds_barrier();
    if (warp == 0) {
        const unsigned long long fb = s_best;
        const int u_star = static_cast<int>(~static_cast<uint32_t>(fb));
        const float approx_max = f_unord(static_cast<uint32_t>(fb >> 32));
        const float z_exact = exact_tile16_dot(raw, reinterpret_cast<const int2*>(xq), xsc, m, u_star, lane);
        if (lane == 0) {
            st->lmax[m] = z_exact - 1e-5f;  // exact lower bound on max_v z_v (0 approximation error!)
            st->umax[m] = approx_max + k_sigma * rn_max * st->x_norm[m];
            st->row_best[m] = (static_cast<unsigned long long>(f_ord(z_exact)) << 32) | static_cast<uint32_t>(~u_star);
            st->row_top[m] = f_ord(z_exact);
        }
    }
#endif
}

// ============================================================================
// 4. Candidate filters (Greedy and Sampling) - ONE-SIDED k_sigma against EXACT z(u*) / z(v_g*)!
// ============================================================================
__global__ void __launch_bounds__(256) k_head_filter_greedy(
    const float* __restrict__ approx, const float* __restrict__ res_norm,
    const HeadState* __restrict__ st, float k_sigma, int N,
    uint32_t* __restrict__ cand_list, uint32_t* __restrict__ cand_cnt) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int m = static_cast<int>(blockIdx.y);
    const float lmax = st->lmax[m];
    const float kxn = k_sigma * st->x_norm[m];
    const int base = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (base >= N) return;
    const float4 av = *reinterpret_cast<const float4*>(approx + static_cast<size_t>(m) * N + base);
    const float4 rv = *reinterpret_cast<const float4*>(res_norm + base);
    const float a[4] = {av.x, av.y, av.z, av.w};
    const float r[4] = {rv.x, rv.y, rv.z, rv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (a[i] + r[i] * kxn >= lmax) {
            const uint32_t idx = atomicAdd(cand_cnt, 1u);
            if (idx < MAX_CAND) cand_list[idx] = (static_cast<uint32_t>(m) << 24) | static_cast<uint32_t>(base + i);
        }
    }
#endif
}

// Sampling 2a: compute chance_g once, overwrite approx with g_ub, find v_g* and compute EXACT z(v_g*) -> exact G_max[m]!
__global__ void __launch_bounds__(256) k_head_gmax(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    float* __restrict__ approx, const float* __restrict__ res_norm,
    HeadState* __restrict__ st, float k_sigma, int N, Chance c, float low, uint32_t place) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float lmax = st->lmax[m], umax = st->umax[m];
    const int u_star = static_cast<int>(~static_cast<uint32_t>(st->row_best[m]));  // always a candidate, whatever its error
    const float kxn = k_sigma * st->x_norm[m];
    const float sure_line = umax + low, poss_line = lmax + low;
    const uint32_t pm = place + static_cast<uint32_t>(m);
    float* arow = approx + static_cast<size_t>(m) * N;

    unsigned long long best_gk = 0ull;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int base = (static_cast<int>(blockIdx.x) * 4 + j) * 1024 + tid * 4;
        if (base + 4 <= N) {
            const float4 av = *reinterpret_cast<const float4*>(arow + base);
            const float4 rv = *reinterpret_cast<const float4*>(res_norm + base);
            const float a[4] = {av.x, av.y, av.z, av.w};
            const float r[4] = {rv.x, rv.y, rv.z, rv.w};
            float out[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float e = r[k] * kxn;
                const float lb = a[k] - e, ub = a[k] + e;
                if (ub >= poss_line) {
                    const float g = chance_g(c, pm, static_cast<uint32_t>(base + k));
                    if (lb >= sure_line) {
                        const float ga = a[k] * c.inv_t + g;
                        const unsigned long long gk = (static_cast<unsigned long long>(f_ord(ga)) << 32) | static_cast<uint32_t>(~(base + k));
                        if (gk > best_gk) best_gk = gk;
                    }
                    out[k] = (ub >= lmax || base + k == u_star) ? INFINITY : (ub * c.inv_t + g);
                } else {
                    out[k] = (ub >= lmax || base + k == u_star) ? INFINITY : -INFINITY;
                }
            }
            *reinterpret_cast<float4*>(arow + base) = make_float4(out[0], out[1], out[2], out[3]);
        }
    }
    best_gk = max32_key_dpp(best_gk);
    __shared__ unsigned long long s_g[8];
    __shared__ unsigned long long s_final;
    __shared__ uint32_t s_last;
    if (lane == 0) s_g[warp] = best_gk;
    r3::lds_barrier();
    if (tid == 0) {
        unsigned long long bg = s_g[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (s_g[w] > bg) bg = s_g[w];
        st->blk_gmax[m][blockIdx.x] = bg;
        __threadfence();
        s_last = (atomicAdd(&st->g_arrived[m], 1u) == gridDim.x - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid == 0) {
        unsigned long long fg = 0ull;
        for (uint32_t i = 0; i < gridDim.x; ++i) if (st->blk_gmax[m][i] > fg) fg = st->blk_gmax[m][i];
        s_final = fg;
    }
    r3::lds_barrier();
    if (warp == 0) {
        const unsigned long long fg = s_final;
        if (fg == 0ull) {
            if (lane == 0) st->gmax[m] = -FLT_MAX;
        } else {
            const int vg = static_cast<int>(~static_cast<uint32_t>(fg));
            const float z_vg = exact_tile16_dot(raw, reinterpret_cast<const int2*>(xq), xsc, m, vg, lane);
            if (lane == 0) {
                if (z_vg >= sure_line) {
                    const float g_vg = chance_g(c, pm, static_cast<uint32_t>(vg));
                    st->gmax[m] = z_vg * c.inv_t + g_vg - 1e-4f;
                } else {
                    st->gmax[m] = -FLT_MAX;
                }
            }
        }
    }
#endif
}

// Sampling 2b: filter g_ub >= G_max[m] -> cand_list
__global__ void __launch_bounds__(256) k_head_filter_sample(
    const float* __restrict__ g_ub, const HeadState* __restrict__ st, int N,
    uint32_t* __restrict__ cand_list, uint32_t* __restrict__ cand_cnt) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int m = static_cast<int>(blockIdx.y);
    const float gmax = st->gmax[m];
    const int base = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (base >= N) return;
    const float4 v = *reinterpret_cast<const float4*>(g_ub + static_cast<size_t>(m) * N + base);
    const float a[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (a[i] >= gmax) {
            const uint32_t idx = atomicAdd(cand_cnt, 1u);
            if (idx < MAX_CAND) cand_list[idx] = (static_cast<uint32_t>(m) << 24) | static_cast<uint32_t>(base + i);
        }
    }
#endif
}

// ============================================================================
// 5. Pass 2: Bit-exact Q4_K dot product on candidates + exact argmax / draw + tell()
//    Includes GPU-side exact full-matrix fallback if raw_cnt > MAX_CAND.
// ============================================================================
__global__ void __launch_bounds__(256) k_head_pass2_greedy(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    const uint32_t* __restrict__ cand_list, HeadState* __restrict__ st,
    int M, int N, unsigned long long* __restrict__ out, uint32_t tag) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const uint32_t raw_cnt = st->cand_cnt;
    const uint32_t warp_id = static_cast<uint32_t>(blockIdx.x) * 8u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t n_warps = static_cast<uint32_t>(gridDim.x) * 8u;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int2* xq2 = reinterpret_cast<const int2*>(xq);
    if (raw_cnt <= MAX_CAND) {
        for (uint32_t ci = warp_id; ci < raw_cnt; ci += n_warps) {
            const uint32_t item = cand_list[ci];
            const int m = static_cast<int>(item >> 24), row = static_cast<int>(item & 0xFFFFFFu);
            const float v = exact_tile16_dot(raw, xq2, xsc, m, row, lane);
            if (lane == 0) {
                const unsigned long long key = (static_cast<unsigned long long>(f_ord(v)) << 32) | static_cast<uint32_t>(~row);
                atomicMax(&st->row_best[m], key);
            }
        }
    } else {
        unsigned long long loc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) loc[m] = 0ull;
        for (uint32_t row = warp_id; row < static_cast<uint32_t>(N); row += n_warps) {
            for (int m = 0; m < M; ++m) {
                const float v = exact_tile16_dot(raw, xq2, xsc, m, static_cast<int>(row), lane);
                if (lane == 0) {
                    const unsigned long long key = (static_cast<unsigned long long>(f_ord(v)) << 32) | static_cast<uint32_t>(~row);
                    if (key > loc[m]) loc[m] = key;
                }
            }
        }
        if (lane == 0) {
            for (int m = 0; m < M; ++m) if (loc[m] > 0ull) atomicMax(&st->row_best[m], loc[m]);
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&st->p2_arrived, 1u) == gridDim.x - 1) {
        __threadfence();
        st->stat_rows += static_cast<unsigned long long>(M);
        st->stat_cands_sum += static_cast<unsigned long long>(raw_cnt <= MAX_CAND ? raw_cnt : MAX_CAND);
        if (raw_cnt > st->stat_cands_max) st->stat_cands_max = raw_cnt;
        if (raw_cnt > MAX_CAND) st->stat_overflows += 1u;
        for (int m = 0; m < M; ++m) {
            const uint32_t tok = ~static_cast<uint32_t>(st->row_best[m]);
            *const_cast<volatile unsigned long long*>(out + m) = (static_cast<unsigned long long>(tag) << 32) | tok;
        }
        __threadfence_system();
    }
#endif
}

__global__ void __launch_bounds__(256) k_head_pass2_eval(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    const uint32_t* __restrict__ cand_list, float* __restrict__ cand_val, float* __restrict__ full_logits,
    HeadState* __restrict__ st, int M, int N) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const uint32_t raw_cnt = st->cand_cnt;
    const uint32_t warp_id = static_cast<uint32_t>(blockIdx.x) * 8u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t n_warps = static_cast<uint32_t>(gridDim.x) * 8u;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int2* xq2 = reinterpret_cast<const int2*>(xq);
    if (raw_cnt <= MAX_CAND) {
        for (uint32_t ci = warp_id; ci < raw_cnt; ci += n_warps) {
            const uint32_t item = cand_list[ci];
            const int m = static_cast<int>(item >> 24), row = static_cast<int>(item & 0xFFFFFFu);
            const float v = exact_tile16_dot(raw, xq2, xsc, m, row, lane);
            if (lane == 0) {
                cand_val[ci] = v;
                atomicMax(&st->row_top[m], f_ord(v));
            }
        }
    } else {
        uint32_t ltop[8] = {};
        for (uint32_t row = warp_id; row < static_cast<uint32_t>(N); row += n_warps) {
            for (int m = 0; m < M; ++m) {
                const float v = exact_tile16_dot(raw, xq2, xsc, m, static_cast<int>(row), lane);
                if (lane == 0) {
                    full_logits[static_cast<size_t>(m) * N + row] = v;
                    const uint32_t ov = f_ord(v);
                    if (ov > ltop[m]) ltop[m] = ov;
                }
            }
        }
        if (lane == 0) {
            for (int m = 0; m < M; ++m) if (ltop[m] > 0u) atomicMax(&st->row_top[m], ltop[m]);
        }
    }
#endif
}

__global__ void __launch_bounds__(256) k_head_pass2_draw(
    const uint32_t* __restrict__ cand_list, const float* __restrict__ cand_val, const float* __restrict__ full_logits,
    HeadState* __restrict__ st, int M, int N, Chance c, float low, uint32_t place, unsigned long long* __restrict__ out, uint32_t tag) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const uint32_t raw_cnt = st->cand_cnt;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        st->stat_rows += static_cast<unsigned long long>(M);
        st->stat_cands_sum += static_cast<unsigned long long>(raw_cnt <= MAX_CAND ? raw_cnt : MAX_CAND);
        if (raw_cnt > st->stat_cands_max) st->stat_cands_max = raw_cnt;
        if (raw_cnt > MAX_CAND) st->stat_overflows += 1u;
    }
    float top[8], line[8];
    unsigned long long best[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        top[m] = (m < M) ? f_unord(st->row_top[m]) : 0.f;
        line[m] = top[m] + low;
        best[m] = 0ull;
    }
    if (raw_cnt <= MAX_CAND) {
        for (uint32_t ci = static_cast<uint32_t>(tid); ci < raw_cnt; ci += 256u) {
            const uint32_t item = cand_list[ci];
            const int m = static_cast<int>(item >> 24), row = static_cast<int>(item & 0xFFFFFFu);
            const float v = cand_val[ci];
            if (v >= line[m]) {
                const float n = (v - top[m]) * c.inv_t + chance_g(c, place + static_cast<uint32_t>(m), static_cast<uint32_t>(row));
                const unsigned long long key = (static_cast<unsigned long long>(f_ord(n)) << 32) | static_cast<uint32_t>(~row);
                if (key > best[m]) best[m] = key;
            }
        }
    } else {
        for (int row = tid; row < N; row += 256) {
            for (int m = 0; m < M; ++m) {
                const float v = full_logits[static_cast<size_t>(m) * N + row];
                if (v >= line[m]) {
                    const float n = (v - top[m]) * c.inv_t + chance_g(c, place + static_cast<uint32_t>(m), static_cast<uint32_t>(row));
                    const unsigned long long key = (static_cast<unsigned long long>(f_ord(n)) << 32) | static_cast<uint32_t>(~row);
                    if (key > best[m]) best[m] = key;
                }
            }
        }
    }
    __shared__ unsigned long long s_b[8][8];
    for (int m = 0; m < M; ++m) {
        const unsigned long long bm = max32_key_dpp(best[m]);
        if (lane == 0) s_b[m][warp] = bm;
    }
    r3::lds_barrier();
    if (tid < M) {
        unsigned long long b = s_b[tid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (s_b[tid][w] > b) b = s_b[tid][w];
        if (b == 0ull) b = st->row_best[tid];  // no candidate passed (a state that is not a number): the first word of the first pass, never a token out of range
        *const_cast<volatile unsigned long long*>(out + tid) = (static_cast<unsigned long long>(tag) << 32) | static_cast<uint32_t>(~static_cast<uint32_t>(b));
        __threadfence_system();
    }
#endif
}

// ============================================================================
// 6. Full-matrix exact fallbacks reading tile16 2-plane layout + optional error checker
// ============================================================================
template <int M_MAX, bool M_EXACT>
__global__ void __launch_bounds__(128) k_head_full_gemv_f32(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    int M, int N, float* __restrict__ y) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= N) return;
    const int lane = static_cast<int>(threadIdx.x) & 31, ib = lane >> 2;
    const int2* xq2 = reinterpret_cast<const int2*>(xq);
    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    #pragma clang loop unroll_count(2)
    for (int sbi = 0; sbi < HEAD_NSB; ++sbi) {
        int w0, w1;
        float ws, wm;
        q4k_2p_dec8(raw, row, sbi, lane, w0, w1, ws, wm);
        const int xq_i = sbi * 32 + lane, sc_i = sbi * 8 + ib;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (M_EXACT || m < M) {
                const int2 q = xq2[static_cast<size_t>(m) * 384 + xq_i];
                const float xs = xsc[static_cast<size_t>(m) * 96 + sc_i];
                int sa = __dp4a(0x01010101, q.x, 0);
                sa = __dp4a(0x01010101, q.y, sa);
                int isum = __dp4a(w0, q.x, 0);
                isum = __dp4a(w1, q.y, isum);
                acc[m] += xs * (ws * static_cast<float>(isum) - wm * static_cast<float>(sa));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (M_EXACT || m < M) {
            const float v = r3dec::wsum_lo2hi(acc[m]);
            if (lane == 0) y[static_cast<size_t>(m) * N + row] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(128) k_head_decode_bf16(
    const uint8_t* __restrict__ raw, int rows, __nv_bfloat16* __restrict__ out) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    __nv_bfloat16* dst_row = out + static_cast<size_t>(row) * HEAD_K;
    for (int sbi = 0; sbi < HEAD_NSB; ++sbi) {
        int w0, w1;
        float ws, wm;
        q4k_2p_dec8(raw, row, sbi, lane, w0, w1, ws, wm);
        const uint32_t u0 = static_cast<uint32_t>(w0), u1 = static_cast<uint32_t>(w1);
        __nv_bfloat16* dst = dst_row + sbi * 256 + lane * 8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst[k]     = __float2bfloat16_rn(fmaf(ws, static_cast<float>((u0 >> (8 * k)) & 0xFFu), -wm));
            dst[k + 4] = __float2bfloat16_rn(fmaf(ws, static_cast<float>((u1 >> (8 * k)) & 0xFFu), -wm));
        }
    }
#endif
}

__global__ void __launch_bounds__(128) k_head_check_err(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    const float* __restrict__ approx, const float* __restrict__ res_norm, HeadState* __restrict__ st,
    int M, int N) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= N) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int2* xq2 = reinterpret_cast<const int2*>(xq);
    const float rn = __ldg(res_norm + row);
    for (int m = 0; m < M; ++m) {
        const float ex = exact_tile16_dot(raw, xq2, xsc, m, row, lane);
        if (lane == 0) {
            const float sig = rn * st->x_norm[m];
            if (sig > 1e-12f) {
                const float z = fabsf(ex - approx[static_cast<size_t>(m) * N + row]) / sig;
                const uint32_t oz = f_ord(z);
                if (oz > *const_cast<const volatile uint32_t*>(&st->stat_max_z_all)) atomicMax(&st->stat_max_z_all, oz);
            }
        }
    }
#endif
}

}  // namespace r3head

// ============================================================================
// Host API
// ============================================================================
bool r3_head_on() {
    static const int env = r3_env("NCX_R3_HEAD");
    return r3::wanted(-1, env);
}

bool launch_r3_head_init(uint8_t* raw, int N, int K, R3HeadRoom& room, size_t* bytes_out, cudaStream_t st) {
    using namespace r3head;
    room = R3HeadRoom{};
    if (!r3_head_on() || !raw || K != HEAD_K || (N & 15) != 0 || ((N >> 4) + 7) / 8 > P1_MAX_BLOCKS || (N + 4095) / 4096 > 64) return false;  // 64: HeadState::blk_gmax
    const float k_env = std::getenv("NCX_R3_HEAD_K") ? static_cast<float>(std::atof(std::getenv("NCX_R3_HEAD_K"))) : 9.0f;
    room.k_sigma = (k_env >= 4.0f && k_env <= 20.0f) ? k_env : 9.0f;

    const size_t n_rn = static_cast<size_t>(N) * sizeof(float);
    const size_t n_cl = static_cast<size_t>(MAX_CAND) * sizeof(uint32_t);
    const size_t n_cv = static_cast<size_t>(MAX_CAND) * sizeof(float);
    const size_t n_st = sizeof(HeadState);
    if (cudaMalloc(&room.res_norm, n_rn) != cudaSuccess ||
        cudaMalloc(&room.cand_list, n_cl) != cudaSuccess ||
        cudaMalloc(&room.cand_val, n_cv) != cudaSuccess ||
        cudaMalloc(&room.state, n_st) != cudaSuccess ||
        cudaMemsetAsync(room.state, 0, n_st, st) != cudaSuccess || !r3dec::act_slot_for(st)) {  // the slot: launch_r3_head_full_gemv_f32 cannot do without
        if (room.res_norm) { (void)cudaFree(room.res_norm); room.res_norm = nullptr; }
        if (room.cand_list) { (void)cudaFree(room.cand_list); room.cand_list = nullptr; }
        if (room.cand_val) { (void)cudaFree(room.cand_val); room.cand_val = nullptr; }
        if (room.state) { (void)cudaFree(room.state); room.state = nullptr; }
        (void)cudaGetLastError();
        return false;
    }
    (void)cudaGetLastError();
    k_repack_tile16_inplace<<<N >> 4, 256, 0, st>>>(raw, room.res_norm, &room.state->rn_max_ord, N);
    uint32_t h_rn_ord = 0u;
    if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(&h_rn_ord, &room.state->rn_max_ord, 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess || h_rn_ord == 0u) {  // the matrix may be half rearranged: no way back
        std::fprintf(stderr, "[ncx] NCX_R3_HEAD: the output matrix could not be rearranged. NCX_R3_HEAD=0 keeps it as it is.\n");
        std::exit(5);
    }
    {
        const uint32_t u = (h_rn_ord & 0x80000000u) ? (h_rn_ord & 0x7FFFFFFFu) : ~h_rn_ord;
        std::memcpy(&room.rn_max, &u, 4);
    }
    room.N = N;
    room.K = K;
    room.ready = true;
    if (bytes_out) *bytes_out += n_rn + n_cl + n_cv + n_st;
    std::fprintf(stderr, "[ncx] lm_head: 2-plane RDNA3 WMMA (k=%.1f sigma, rn_max=%.5f, %.2f MiB aux, NCX_R3_HEAD=0: off)\n",
                 room.k_sigma, room.rn_max, static_cast<double>(n_rn + n_cl + n_cv + n_st) / 1048576.0);
    return true;
}

void r3_head_print_stats(const R3HeadRoom& room) {
    if (!room.ready || !room.state || (!std::getenv("NCX_R3_HEAD_STATS") && !std::getenv("NCX_R3_HEAD_CHECK"))) return;
    r3head::HeadState h{};
    if (cudaMemcpy(&h, room.state, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (h.stat_rows == 0) return;
    auto unord_host = [](uint32_t o) -> float {
        if (o == 0u) return 0.f;
        uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
        float f = 0.f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    std::fprintf(stderr, "[ncx] R3_HEAD stats: rows=%llu cands_mean=%.1f cands_max=%u overflows=%u max_z=%.3f (k=%.1f)\n",
                 h.stat_rows, static_cast<double>(h.stat_cands_sum) / static_cast<double>(h.stat_rows),
                 h.stat_cands_max, h.stat_overflows, unord_host(h.stat_max_z_all), room.k_sigma);
}

bool launch_r3_head_pick(const uint8_t* raw, const R3HeadRoom& room, const __nv_bfloat16* x, int M,
                         float* approx_buf, const Draw& d, uint32_t place,
                         unsigned long long* out, uint32_t tag, cudaStream_t st) {
    using namespace r3head;
    if (!room.ready || M < 1 || M > 8 || (d.on() && (d.top_k > 0 || d.top_p < 1.f)) || !r3::may_launch()) return false;
    r3dec::ActSlot* sl = r3dec::act_slot_for(st);
    if (!sl) return false;
    int buf = r3dec::act_hit_consume(sl, x, M, room.K, false, 0.0f);
    if (buf < 0) {
        buf = 0;
        const int nsb = room.K >> 8;
        r3dec::k_r3_quant_x<false><<<(M * nsb + 7) / 8, 256, 0, st>>>(x, M, room.K, 0.0f, sl->xq[0], sl->xsc[0]);
    }
    const int8_t* xq = sl->xq[buf];
    const float* xsc = sl->xsc[buf];
    const int m_cap = (M <= 1) ? 1 : ((M <= 2) ? 2 : ((M <= 4) ? 4 : 8));
    const int p1_blocks = ((room.N >> 4) + 7) / 8;

    k_head_prep<<<m_cap, 96, 0, st>>>(xq, xsc, M, room.state);
    if (M == 1)      k_head_pass1<1, true><<<p1_blocks, 256, 0, st>>>(raw, xq, room.N, M, approx_buf, room.state);
    else if (M == 2) k_head_pass1<1, false><<<p1_blocks, 256, 0, st>>>(raw, xq, room.N, M, approx_buf, room.state);
    else if (M <= 4) k_head_pass1<2, false><<<p1_blocks, 256, 0, st>>>(raw, xq, room.N, M, approx_buf, room.state);
    else             k_head_pass1<4, false><<<p1_blocks, 256, 0, st>>>(raw, xq, room.N, M, approx_buf, room.state);
    k_head_reduce_bounds<<<M, 256, 0, st>>>(raw, xq, xsc, room.state, room.k_sigma, room.rn_max, p1_blocks);

    static const bool check_err = std::getenv("NCX_R3_HEAD_CHECK") && std::atoi(std::getenv("NCX_R3_HEAD_CHECK")) != 0;
    if (check_err) {
        k_head_check_err<<<(room.N + 3) / 4, 128, 0, st>>>(raw, xq, xsc, approx_buf, room.res_norm, room.state, M, room.N);
    }

    if (!d.on()) {
        k_head_filter_greedy<<<dim3((room.N + 1023) / 1024, M), 256, 0, st>>>(approx_buf, room.res_norm, room.state, room.k_sigma, room.N, room.cand_list, &room.state->cand_cnt);
        k_head_pass2_greedy<<<128, 256, 0, st>>>(raw, xq, xsc, room.cand_list, room.state, M, room.N, out, tag);
    } else {
        const int g_blocks = (room.N + 4095) / 4096;
        k_head_gmax<<<dim3(g_blocks, M), 256, 0, st>>>(raw, xq, xsc, approx_buf, room.res_norm, room.state, room.k_sigma, room.N, d.c, d.low, place);
        k_head_filter_sample<<<dim3((room.N + 1023) / 1024, M), 256, 0, st>>>(approx_buf, room.state, room.N, room.cand_list, &room.state->cand_cnt);
        k_head_pass2_eval<<<128, 256, 0, st>>>(raw, xq, xsc, room.cand_list, room.cand_val, approx_buf, room.state, M, room.N);
        k_head_pass2_draw<<<1, 256, 0, st>>>(room.cand_list, room.cand_val, approx_buf, room.state, M, room.N, d.c, d.low, place, out, tag);
    }
    return r3::launched("2-plane lm_head (RDNA3)");
}

void launch_r3_head_full_gemv_f32(const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float* y, cudaStream_t st) {
    using namespace r3head;
    r3dec::ActSlot* sl = r3dec::act_slot_for(st);
    int buf = sl ? r3dec::act_hit_consume(sl, x, M, K, false, 0.0f) : -1;
    if (buf < 0 && sl) {
        buf = 0;
        const int nsb = K >> 8;
        r3dec::k_r3_quant_x<false><<<(M * nsb + 7) / 8, 256, 0, st>>>(x, M, K, 0.0f, sl->xq[0], sl->xsc[0]);
    }
    const dim3 g((N + 3) / 4);
    if (M == 1)      k_head_full_gemv_f32<1, true><<<g, 128, 0, st>>>(raw, sl->xq[buf], sl->xsc[buf], M, N, y);
    else if (M == 2) k_head_full_gemv_f32<2, true><<<g, 128, 0, st>>>(raw, sl->xq[buf], sl->xsc[buf], M, N, y);
    else if (M == 3) k_head_full_gemv_f32<3, true><<<g, 128, 0, st>>>(raw, sl->xq[buf], sl->xsc[buf], M, N, y);
    else if (M == 4) k_head_full_gemv_f32<4, true><<<g, 128, 0, st>>>(raw, sl->xq[buf], sl->xsc[buf], M, N, y);
    else             k_head_full_gemv_f32<8, false><<<g, 128, 0, st>>>(raw, sl->xq[buf], sl->xsc[buf], M, N, y);
}

void launch_r3_head_decode_bf16(const uint8_t* raw, int rows, int /*cols*/, __nv_bfloat16* out, cudaStream_t st) {
    r3head::k_head_decode_bf16<<<(rows + 3) / 4, 128, 0, st>>>(raw, rows, out);
}

}  // namespace ncx
#endif
