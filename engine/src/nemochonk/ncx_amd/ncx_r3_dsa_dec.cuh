// ncx_r3_dsa_dec.cuh - Bit-exact RDNA3 (gfx11, wave32) DSA decode kernels (T = 1..8, up to 524K+ ctx):
//   1. k_r3_dsa_in             : fused dsa_in + dsa_q in ONE launch (reuses ActSlot q32; supports BF16/Q8_0/Q4_0 KV via kv_p0).
//   2. Short/medium (<= 49K)   : 2-launch single-read k_scan_bf16_valu_reg<T, ..., WRITE_SCORES=true> + k_r3_dsa_topk_short2
//        (4-barrier bitmask + integrated fallback; minimal launches under concurrent ~sx experts).
//   3. Single-read BF16 (>49K) : zero extra VRAM, zero HBM score writes on fast path:
//        - T=1..2 : k_scan_bf16_valu_reg (exact BF16 direct, pre-unpacked Q in regs, U=4, no recompute needed)
//        - T=3..8 : k_scan_bf16_wmma_pipe (software-pipelined NT BF16 WMMA, 1 or 2 panels, rigorous ||k||_inf bound -> exact recompute)
//   4. Exact INT8 shadow scan  : 132 B/key (int8[128] + half2(s_k, e_k_ru)), lazy VRAM-checked allocation,
//        GPU self-verifying sync (rare rebuild fused into k_r3_dsa_fb_scores; coherent across prefill, decode, rewinds, park/restore),
//        2-plane INT8 Q WMMA + rigorous per-head ReLU Cauchy-Schwarz bound -> exact BF16 recompute + strict proof thresh > cut_ord.
//   5. k_cand_topk_fast        : 512-thread exact 11+11+10 radix + 10-barrier intra-warp bitonic sort (any kv_len <= 4M).
//   6. k_r3_dsa_fb_scores/topk : conditional GPU-side exact BF16 fallback + fused INT8 rebuild (early-exit when miss_any == 0).
//
// Switches:
//   NCX_R3_DSA_DEC (default 1 on gfx11 via r3_env(), 0 = shipped, 2 = dsa_in only, 3 = score+topk only)
//   NCX_R3_DSA_I8  (default 0: BF16 keys, no extra memory; 1: INT8 shadow at kv_len >= 49152 when WDDM VRAM headroom >= 192 MiB;
//                   0 = BF16 single-read only, 0 extra VRAM; 2 = enable from 32768 with 64 MiB headroom)
#pragma once
#if defined(STRATA_USE_HIP)

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <hip/hip_fp16.h>
#include "ncx_r3_decode.cuh"

namespace ncx {
namespace r3dsadec {

using r3dec::u32x2;
using r3dec::u32x4;
using r3dec::u32x2_a2;
using r3dec::bf162_f32x2;
using r3dec::wsum_hi2lo;
using r3dec::wsum_lo2hi;
using r3dec::dec8_r3;

using bf16x16 = __bf16 __attribute__((ext_vector_type(16)));
using f32x8   = float __attribute__((ext_vector_type(8)));
using i32x4   = int32_t __attribute__((ext_vector_type(4)));
using i32x8   = int32_t __attribute__((ext_vector_type(8)));
struct BfFrag { u32x4 lo, hi; };

constexpr int DSA_TOPK_FIXED = 2048;
constexpr int MAX_CAND       = 65536;  // per-row candidate buffer cap (8 * 65536 * 12B = 6 MiB / stream)
constexpr int TARGET_CAND    = 8192;   // adaptive hint target (~4x topk cushion -> near-zero misses across T=1..4!)
constexpr int BITMASK_WORDS  = 4096;   // 131,072 positions (16 KiB LDS) for fast 2-launch short/medium path
constexpr int MAX_DSA_LAYERS = 32;     // up to 32 distinct DSA layers per stream (model has 8)
constexpr int MAX_DSA_SLOTS  = 4;

static int dsa_dec_mode() {
    static const int e = r3_env("NCX_R3_DSA_DEC");
    return r3::card_ok() ? e : 0;
}
static bool dsa_in_on()  { const int m = dsa_dec_mode(); return m == 1 || m == 2 || m > 3; }
static bool dsa_idx_on() { const int m = dsa_dec_mode(); return m == 1 || m == 3 || m > 3; }
static int dsa_i8_mode() {
    static const int e = std::getenv("NCX_R3_DSA_I8") ? std::atoi(std::getenv("NCX_R3_DSA_I8")) : 0;  // off: 132 bytes per position and layer, for contexts of more than 49,152 only
    return r3::card_ok() ? e : 0;
}
static bool dsa_stat_on() {
    static const bool s = std::getenv("NCX_R3_DSA_STAT") && std::atoi(std::getenv("NCX_R3_DSA_STAT")) != 0;
    return s;
}

struct DsaHint {
    float r_hint;      // dimensionless threshold: cut_f32 = r_hint * pred_scale(t)
    uint32_t valid;    // 0 = cold start (exact fallback calibrates), 1 = active
    uint32_t last_kv;  // last kv_len used to calibrate hint (invalidates on >2x jump)
    uint32_t pad;
};

struct ShadowI8 {
    int8_t*   i8    = nullptr;  // [cap * 128]
    __half2*  meta  = nullptr;  // [cap] = (s_k_f16, e_k_ru_f16)
    uint32_t* state = nullptr;  // [4] GPU state: [0]=valid_len, [1]=need_rebuild, [2]=rebuild_start
    int cap         = 0;
    bool oom        = false;
    int oom_cap     = 0;
};

struct DsaSlot {
    cudaStream_t st = nullptr;
    uint32_t* ik_done   = nullptr;  // [16] lock-free last-WG counter for idx_wk -> kn LayerNorm
    uint32_t* cand_idx  = nullptr;  // [8 * MAX_CAND] candidate positions for WMMA/I8 recompute
    uint64_t* cand_kv   = nullptr;  // [8 * MAX_CAND] packed (ord_u32(exact_score) << 32) | j
    uint32_t* cand_cnt  = nullptr;  // [8] per-row candidate count
    float*    row_scale = nullptr;  // [8] per-row pred_scale(t)
    float*    row_cut   = nullptr;  // [8] per-row cut_f32(t) for strict proof check
    uint32_t* miss_flag = nullptr;  // [16] [0..7]=per-row miss code, [8]=miss_any
    uint32_t* dbg_stat  = nullptr;  // [8] optional diagnostics when NCX_R3_DSA_STAT=1
    DsaHint*  hints     = nullptr;  // [MAX_DSA_LAYERS] per-layer adaptive hint in VRAM
    const void* layer_key[MAX_DSA_LAYERS] = {};
    ShadowI8    shadows[MAX_DSA_LAYERS]   = {};
    int n_layers = 0;
    bool dirty = false;             // a launch was refused between the scan and the choice: cand_cnt still holds the candidates of that call
};

static DsaSlot g_dsa_slots[MAX_DSA_SLOTS];
static int g_dsa_n = 0;

static DsaSlot* dsa_slot_for(cudaStream_t st) {
    for (int i = 0; i < g_dsa_n; ++i)
        if (g_dsa_slots[i].st == st) return &g_dsa_slots[i];
    if (g_dsa_n >= MAX_DSA_SLOTS) return nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
    DsaSlot& s = g_dsa_slots[g_dsa_n];
    const bool ok =
        cudaMalloc(&s.ik_done,   64u) == cudaSuccess &&
        cudaMalloc(&s.cand_idx,  8u * static_cast<size_t>(MAX_CAND) * sizeof(uint32_t)) == cudaSuccess &&
        cudaMalloc(&s.cand_kv,   8u * static_cast<size_t>(MAX_CAND) * sizeof(uint64_t)) == cudaSuccess &&
        cudaMalloc(&s.cand_cnt,  32u) == cudaSuccess &&
        cudaMalloc(&s.row_scale, 32u) == cudaSuccess &&
        cudaMalloc(&s.row_cut,   32u) == cudaSuccess &&
        cudaMalloc(&s.miss_flag, 64u) == cudaSuccess &&
        cudaMalloc(&s.dbg_stat,  64u) == cudaSuccess &&
        cudaMalloc(&s.hints,     static_cast<size_t>(MAX_DSA_LAYERS) * sizeof(DsaHint)) == cudaSuccess &&
        cudaMemset(s.ik_done,    0, 64u) == cudaSuccess &&
        cudaMemset(s.cand_cnt,   0, 32u) == cudaSuccess &&
        cudaMemset(s.row_scale,  0, 32u) == cudaSuccess &&
        cudaMemset(s.row_cut,    0, 32u) == cudaSuccess &&
        cudaMemset(s.miss_flag,  0, 64u) == cudaSuccess &&
        cudaMemset(s.dbg_stat,   0, 64u) == cudaSuccess &&
        cudaMemset(s.hints,      0, static_cast<size_t>(MAX_DSA_LAYERS) * sizeof(DsaHint)) == cudaSuccess;
    if (!ok) {
        if (s.ik_done)   { (void)cudaFree(s.ik_done);   s.ik_done   = nullptr; }
        if (s.cand_idx)  { (void)cudaFree(s.cand_idx);  s.cand_idx  = nullptr; }
        if (s.cand_kv)   { (void)cudaFree(s.cand_kv);   s.cand_kv   = nullptr; }
        if (s.cand_cnt)  { (void)cudaFree(s.cand_cnt);  s.cand_cnt  = nullptr; }
        if (s.row_scale) { (void)cudaFree(s.row_scale); s.row_scale = nullptr; }
        if (s.row_cut)   { (void)cudaFree(s.row_cut);   s.row_cut   = nullptr; }
        if (s.miss_flag) { (void)cudaFree(s.miss_flag); s.miss_flag = nullptr; }
        if (s.dbg_stat)  { (void)cudaFree(s.dbg_stat);  s.dbg_stat  = nullptr; }
        if (s.hints)     { (void)cudaFree(s.hints);     s.hints     = nullptr; }
        (void)cudaGetLastError();
        return nullptr;
    }
    s.st = st;
    s.n_layers = 0;
    ++g_dsa_n;
    return &s;
}

static void dump_dsa_stats_atexit() {
    for (int i = 0; i < g_dsa_n; ++i) {
        if (!g_dsa_slots[i].dbg_stat) continue;
        uint32_t st[8] = {};
        if (cudaMemcpy(st, g_dsa_slots[i].dbg_stat, 32u, cudaMemcpyDeviceToHost) == cudaSuccess && st[0] > 0u) {
            std::fprintf(stderr, "[ncx] r3_dsa_stat[slot %d]: rows=%u miss_nc=%u miss_proof=%u miss_ovf=%u avg_nc=%.0f max_nc=%u i8_calls=%u\n",
                         i, st[0], st[1], st[2], st[3], static_cast<double>(st[4]) / static_cast<double>(st[0]), st[5], st[6]);
        }
    }
}

static void init_slots(cudaStream_t st0, cudaStream_t st1) {
    if (!r3::card_ok() || dsa_dec_mode() == 0) return;
    static bool reg = false;
    if (dsa_stat_on() && !reg) { reg = true; std::atexit(dump_dsa_stats_atexit); }
    (void)dsa_slot_for(st0);
    if (st1 && st1 != st0) (void)dsa_slot_for(st1);
}

static int layer_slot_idx(DsaSlot* s, const void* key) {
    for (int i = 0; i < s->n_layers; ++i)
        if (s->layer_key[i] == key) return i;
    if (s->n_layers < MAX_DSA_LAYERS) {
        const int idx = s->n_layers++;
        s->layer_key[idx] = key;
        return idx;
    }
    const uintptr_t h = reinterpret_cast<uintptr_t>(key);
    return static_cast<int>((h >> 8) & (MAX_DSA_LAYERS - 1));
}

// The copy of layer `lidx` if it holds max_kv positions. Never allocates: in a window launched ahead the host may not wait for the card (reserve_shadow_i8 runs before it).
static ShadowI8* find_shadow_i8(DsaSlot* s, int lidx, int max_kv) {
    ShadowI8& sh = s->shadows[lidx];
    return dsa_i8_mode() != 0 && max_kv >= (dsa_i8_mode() >= 2 ? 32768 : 49152) && sh.i8 && sh.cap >= max_kv ? &sh : nullptr;
}
static ShadowI8* ensure_shadow_i8(DsaSlot* s, int lidx, int max_kv, cudaStream_t st) {
    const int mode = dsa_i8_mode();
    if (mode == 0) return nullptr;
    const int min_ctx = (mode >= 2) ? 32768 : 49152;
    if (max_kv < min_ctx) return nullptr;

    ShadowI8& sh = s->shadows[lidx];
    if (sh.i8 && sh.cap >= max_kv) return &sh;
    if (sh.oom && max_kv >= sh.oom_cap) return nullptr;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return nullptr;

    int new_cap = ((max_kv + 2048 + 32767) & ~32767);
    if (new_cap < 65536) new_cap = 65536;

    const size_t bytes_i8   = static_cast<size_t>(new_cap) * 128u;
    const size_t bytes_meta = static_cast<size_t>(new_cap) * sizeof(__half2);
    const size_t need_bytes = bytes_i8 + bytes_meta + 64u;
    const size_t old_bytes  = sh.i8 ? (static_cast<size_t>(sh.cap) * 132u + 64u) : 0u;
    const size_t delta_need = (need_bytes > old_bytes) ? (need_bytes - old_bytes) : 0u;
    const size_t headroom   = (mode >= 2) ? (64ull << 20) : (192ull << 20);

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < delta_need + headroom) {
        if (sh.i8) {
            (void)cudaStreamSynchronize(st);
            (void)cudaFree(sh.i8);    sh.i8 = nullptr;
            (void)cudaFree(sh.meta);  sh.meta = nullptr;
            (void)cudaFree(sh.state); sh.state = nullptr;
            sh.cap = 0;
        }
        sh.oom = true;
        sh.oom_cap = max_kv;
        static bool logged_oom = false;
        if (!logged_oom) {
            logged_oom = true;
            std::fprintf(stderr, "[ncx] r3_dsa_i8: VRAM headroom tight (free %.0f MiB, need %.0f MiB + %.0f MiB guard) -> BF16 single-read\n",
                         static_cast<double>(free_b) / (1024.0 * 1024.0),
                         static_cast<double>(delta_need) / (1024.0 * 1024.0),
                         static_cast<double>(headroom) / (1024.0 * 1024.0));
        }
        return nullptr;
    }

    if (sh.i8) {
        (void)cudaStreamSynchronize(st);
        (void)cudaFree(sh.i8);    sh.i8 = nullptr;
        (void)cudaFree(sh.meta);  sh.meta = nullptr;
        (void)cudaFree(sh.state); sh.state = nullptr;
        sh.cap = 0;
    }

    const bool ok =
        cudaMalloc(&sh.i8, bytes_i8) == cudaSuccess &&
        cudaMalloc(&sh.meta, bytes_meta) == cudaSuccess &&
        cudaMalloc(&sh.state, 64u) == cudaSuccess &&
        cudaMemset(sh.state, 0, 64u) == cudaSuccess;
    if (!ok) {
        if (sh.i8)    { (void)cudaFree(sh.i8);    sh.i8 = nullptr; }
        if (sh.meta)  { (void)cudaFree(sh.meta);  sh.meta = nullptr; }
        if (sh.state) { (void)cudaFree(sh.state); sh.state = nullptr; }
        (void)cudaGetLastError();
        sh.oom = true;
        sh.oom_cap = max_kv;
        return nullptr;
    }
    sh.cap = new_cap;
    sh.oom = false;
    return &sh;
}

// ---- Wave32 / half-warp / rounding helpers ----
__device__ __forceinline__ void wave_fence() {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront", "local");
#endif
}

__device__ __forceinline__ float hwsum_hi2lo(float v) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#endif
}

__device__ __forceinline__ float wmax_hi2lo(float v) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    return v;
#else
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
#endif
}

__device__ __forceinline__ uint32_t ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ord_to_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t warp_inc_scan_u32(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ __half float2half_ru(float x) {
    if (x <= 0.0f) return __float2half(0.0f);
    __half h = __float2half_rn(x);
    if (__half2float(h) < x) {
        uint16_t u;
        __builtin_memcpy(&u, &h, 2);
        if (u < 0x7C00u) ++u;
        __builtin_memcpy(&h, &u, 2);
    }
    return h;
}

template <int THREADS, int N_BINS>
__device__ __forceinline__ void find_bin_desc_par(
    const uint32_t* s_hist, uint32_t* s_wsum, int tid, uint32_t rem_in,
    uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int NW = THREADS / 32, BPT = N_BINS / THREADS;
    const int warp = tid >> 5, lane = tid & 31;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0u;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    const uint32_t w_inc = warp_inc_scan_u32(gsum, lane);
    if (lane == 31) s_wsum[warp] = w_inc;
    r3::lds_barrier();
    if (warp == 0) {
        uint32_t wv = (lane < NW) ? s_wsum[lane] : 0u;
        wv = warp_inc_scan_u32(wv, lane);
        if (lane < NW) s_wsum[lane] = wv;
    }
    r3::lds_barrier();
    const uint32_t prior_warps = (warp > 0) ? s_wsum[warp - 1] : 0u;
    const uint32_t my_end = prior_warps + w_inc, my_beg = my_end - gsum;
    if (my_beg < rem_in && my_end >= rem_in) {
        uint32_t rem = rem_in - my_beg, chosen = static_cast<uint32_t>(b_hi);
        #pragma unroll
        for (int k = 0; k < BPT; ++k) {
            const uint32_t c = s_hist[b_hi - k];
            if (c >= rem) { chosen = static_cast<uint32_t>(b_hi - k); break; }
            rem -= c;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    r3::lds_barrier();
}

// Fast 10-barrier bitonic sort of 2048 int32s using 512 threads (16 warps x 128 contiguous elements)
__device__ __forceinline__ void bitonic_sort_2048_asc_fast(int32_t* s, int tid) {
    const int warp = tid >> 5, lane = tid & 31, wbase = warp << 7;
    const bool warp_asc = ((warp & 1) == 0);
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo_mask = j - 1;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = lane + p * 32;
                const int a = ((idx & ~lo_mask) << 1) | (idx & lo_mask);
                const int b = a | j;
                const bool asc = (k == 128) ? warp_asc : ((a & k) == 0);
                const int32_t va = s[wbase + a], vb = s[wbase + b];
                if ((va > vb) == asc) { s[wbase + a] = vb; s[wbase + b] = va; }
            }
            wave_fence();
        }
    }
    r3::lds_barrier();
    for (int k = 256; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j >= 128; j >>= 1) {
            const int lo_mask = j - 1;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 512;
                const int a = ((idx & ~lo_mask) << 1) | (idx & lo_mask);
                const int b = a | j;
                const bool asc = ((a & k) == 0);
                const int32_t va = s[a], vb = s[b];
                if ((va > vb) == asc) { s[a] = vb; s[b] = va; }
            }
            r3::lds_barrier();
        }
        const bool block_asc = ((wbase & k) == 0);
        for (int j = 64; j > 0; j >>= 1) {
            const int lo_mask = j - 1;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = lane + p * 32;
                const int a = ((idx & ~lo_mask) << 1) | (idx & lo_mask);
                const int b = a | j;
                const int32_t va = s[wbase + a], vb = s[wbase + b];
                if ((va > vb) == block_asc) { s[wbase + a] = vb; s[wbase + b] = va; }
            }
            wave_fence();
        }
        r3::lds_barrier();
    }
}

// Shared per-key INT8 quantizer (exact bit-for-bit identical between sync_check and rebuild)
__device__ __forceinline__ void quant_key_p128_warp(
    const __nv_bfloat16* __restrict__ ikc, int j, int lane, uint32_t& packed_out, __half2& meta_out) {
    const uint2 raw = reinterpret_cast<const uint2*>(ikc + static_cast<int64_t>(j) * 128)[lane];
    const float2 a01 = bf162_f32x2(raw.x), a23 = bf162_f32x2(raw.y);
    const float amax = wmax_hi2lo(fmaxf(fmaxf(fabsf(a01.x), fabsf(a01.y)), fmaxf(fabsf(a23.x), fabsf(a23.y))));
    const __half s_h = (amax > 0.0f) ? __float2half_rn(amax * (1.0f / 127.0f)) : __float2half(0.0f);
    const float s_ex = __half2float(s_h);
    const float inv = (s_ex > 0.0f && isfinite(s_ex)) ? (1.0f / s_ex) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(a01.x * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(a01.y * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(a23.x * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(a23.y * inv)));
    packed_out = static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
               | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
    const float d0 = a01.x - s_ex * static_cast<float>(q0), d1 = a01.y - s_ex * static_cast<float>(q1);
    const float d2 = a23.x - s_ex * static_cast<float>(q2), d3 = a23.y - s_ex * static_cast<float>(q3);
    const float e2 = wsum_hi2lo(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
    const __half e_h = (!isfinite(s_ex)) ? __float2half(1e10f) : float2half_ru(sqrtf(e2) * 1.0005f + 1e-7f);
    meta_out = __halves2half2(s_h, e_h);
}

// Compute scale-normalized per-row cut_f32 (shared prologue across all scan kernels)
__device__ __forceinline__ void compute_row_cuts_prologue(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
    const DsaHint* __restrict__ hint_ptr, float* __restrict__ row_scale, float* __restrict__ row_cut,
    uint32_t* __restrict__ miss_flag, float (&s_cut)[8], int tid, int M, int max_kv, float w_scale) {
    __shared__ float s_wnorm[8][4];
    __shared__ DsaHint s_hint;
    if (tid == 0) s_hint = *hint_ptr;
    const int hw = tid >> 4, slane = tid & 15;
    if (hw < 8) {
        for (int th = hw; th < M * 4; th += 8) {
            const int t = th >> 2, h = th & 3;
            const uint4 qb = *reinterpret_cast<const uint4*>(q_idx + (static_cast<int64_t>(t) * 4 + h) * 128 + slane * 8);
            const float2 q01 = bf162_f32x2(qb.x), q23 = bf162_f32x2(qb.y);
            const float2 q45 = bf162_f32x2(qb.z), q67 = bf162_f32x2(qb.w);
            float q2 = q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y
                     + q45.x * q45.x + q45.y * q45.y + q67.x * q67.x + q67.y * q67.y;
            q2 = hwsum_hi2lo(q2);
            if (slane == 0) s_wnorm[t][h] = (__bfloat162float(w_idx[th]) * w_scale) * sqrtf(q2);
        }
    }
    r3::lds_barrier();
    if (tid < 8) {
        if (tid < M) {
            const float a0 = s_wnorm[tid][0], a1 = s_wnorm[tid][1], a2 = s_wnorm[tid][2], a3 = s_wnorm[tid][3];
            const float sc = fmaxf(1e-6f, 0.4f * (a0 + a1 + a2 + a3) + sqrtf(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3));
            const bool ok_len = (s_hint.last_kv == 0u) ||
                                (max_kv <= static_cast<int>(s_hint.last_kv) * 2 + 4096 &&
                                 static_cast<int>(s_hint.last_kv) <= max_kv * 2 + 4096);
            const float cut_f = (s_hint.valid && ok_len && isfinite(s_hint.r_hint)) ? (s_hint.r_hint * sc) : 3.4e38f;
            s_cut[tid] = cut_f;
            if (blockIdx.x == 0) {
                row_scale[tid] = sc;
                row_cut[tid] = cut_f;
            }
        } else {
            s_cut[tid] = 3.4e38f;
        }
    }
    if (blockIdx.x == 0 && tid == 0) miss_flag[8] = 0u;
    r3::lds_barrier();
}

// ============================================================================
// 1. Single-launch fused DSA_IN (+ optional DSA_Q when p0 + T > DSA_TOPK)
// ============================================================================
template <int CODE, int M_MAX, bool M_EXACT, bool WITH_Q, int U_BF, int U_Q8>
__global__ void __launch_bounds__(128) k_r3_dsa_in(
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    const uint8_t* __restrict__ wq_raw, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    const __nv_bfloat16* __restrict__ idx_wk, const __nv_bfloat16* __restrict__ kn_w, const __nv_bfloat16* __restrict__ kn_b,
    const __nv_bfloat16* __restrict__ idx_wp, const __nv_bfloat16* __restrict__ qn_w, const __nv_bfloat16* __restrict__ qn_b,
    const __nv_bfloat16* __restrict__ idx_wq_b,
    __nv_bfloat16* __restrict__ dsa_q, __nv_bfloat16* __restrict__ kc, __nv_bfloat16* __restrict__ vc,
    __nv_bfloat16* __restrict__ d_idx_k, __nv_bfloat16* __restrict__ ikc,
    __nv_bfloat16* __restrict__ idx_w, __nv_bfloat16* __restrict__ idx_q,
    uint32_t* __restrict__ ik_done,
    int p0, int kv_p0, int M, int K, float eps) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int SBB   = hipiq::iq_sb_bytes<CODE>();
    constexpr int G_IK  = 32;
    constexpr int G_IQB = WITH_Q ? 128 : 0;
    constexpr int G_IWP = WITH_Q ? 1 : 0;
    constexpr int G_WK  = 64;
    constexpr int G_WV  = 64;
    constexpr int O_IK  = 0;
    constexpr int O_IQB = O_IK + G_IK;
    constexpr int O_IWP = O_IQB + G_IQB;
    constexpr int O_WK  = O_IWP + G_IWP;
    constexpr int O_WV  = O_WK + G_WK;
    constexpr int O_WQ  = O_WV + G_WV;

    const int b = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int K8 = K >> 3;

    if (b >= O_WQ) {
        const int row = (b - O_WQ) * 4 + r3dec::of_wave(warp);
        const int nsb = K >> 8;
        const r3dec::XRows<M_MAX> xr(xq, xsc, K);
        const uint8_t* const rptr[1] = {wq_raw + static_cast<size_t>(row) * static_cast<size_t>(nsb) * SBB};
        float acc[1][M_MAX];
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) acc[0][m] = 0.0f;
        r3dec::add_product<CODE, U_Q8>(rptr, xr, M_EXACT ? M_MAX : M, nsb, lane, acc);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (M_EXACT || m < M) {
                const float v = wsum_lo2hi(acc[0][m]);
                if (lane == 0) dsa_q[static_cast<size_t>(m) * 4096 + row] = __float2bfloat16_rn(v);
            }
        }
        return;
    }

    if constexpr (WITH_Q) {
        if (b >= O_IQB && b < O_IWP) {
            __shared__ float s_sum[8], s_sq[8], s_mean[M_MAX], s_istd[M_MAX];
            #pragma unroll 1
            for (int m = 0; m < M_MAX; ++m) {
                if constexpr (!M_EXACT) { if (m >= M) break; }
                const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
                float sum0 = 0.0f, sq0 = 0.0f, sum1 = 0.0f, sq1 = 0.0f;
                for (int h = tid; h < K; h += 256) {
                    const float x0 = __bfloat162float(xr[h]);
                    const float x1 = __bfloat162float(xr[h + 128]);
                    sum0 += x0; sq0 = fmaf(x0, x0, sq0);
                    sum1 += x1; sq1 = fmaf(x1, x1, sq1);
                }
                sum0 = wsum_hi2lo(sum0); sq0 = wsum_hi2lo(sq0);
                sum1 = wsum_hi2lo(sum1); sq1 = wsum_hi2lo(sq1);
                if (lane == 0) {
                    s_sum[warp]     = sum0; s_sq[warp]     = sq0;
                    s_sum[warp + 4] = sum1; s_sq[warp + 4] = sq1;
                }
                r3::lds_barrier();
                if (warp == 0) {
                    float ts = (lane < 8) ? s_sum[lane] : 0.0f;
                    float tq = (lane < 8) ? s_sq[lane]  : 0.0f;
                    ts = wsum_hi2lo(ts);
                    tq = wsum_hi2lo(tq);
                    if (lane == 0) {
                        const float mean = ts / static_cast<float>(K);
                        const float var = fmaxf(0.0f, tq / static_cast<float>(K) - mean * mean);
                        s_mean[m] = mean;
                        s_istd[m] = rsqrtf(var + eps);
                    }
                }
                r3::lds_barrier();
            }
            const int row = (b - O_IQB) * 4 + warp;
            const u32x4* wr = reinterpret_cast<const u32x4*>(idx_wq_b + static_cast<size_t>(row) * K);
            const u32x4* qnw4 = reinterpret_cast<const u32x4*>(qn_w);
            const u32x4* qnb4 = reinterpret_cast<const u32x4*>(qn_b);
            float acc[M_MAX], accb[M_MAX];
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }
            #pragma clang loop unroll_count(1)
            for (int j = lane; j < K8; j += 32) {
                const u32x4 wv_u = __builtin_nontemporal_load(wr + j);
                const u32x4 nw = qnw4[j], nb = qnb4[j];
                const float2 w0 = bf162_f32x2(wv_u.x), w1 = bf162_f32x2(wv_u.y), w2 = bf162_f32x2(wv_u.z), w3 = bf162_f32x2(wv_u.w);
                const float2 n0 = bf162_f32x2(nw.x),   n1 = bf162_f32x2(nw.y),   n2 = bf162_f32x2(nw.z),   n3 = bf162_f32x2(nw.w);
                const float2 b0 = bf162_f32x2(nb.x),   b1 = bf162_f32x2(nb.y),   b2 = bf162_f32x2(nb.z),   b3 = bf162_f32x2(nb.w);
                #pragma unroll
                for (int m = 0; m < M_MAX; ++m) {
                    if (M_EXACT || m < M) {
                        const float mn = s_mean[m], is = s_istd[m];
                        const u32x4 av = reinterpret_cast<const u32x4*>(x + static_cast<size_t>(m) * K)[j];
                        const float2 x0 = bf162_f32x2(av.x), x1 = bf162_f32x2(av.y), x2 = bf162_f32x2(av.z), x3 = bf162_f32x2(av.w);
                        acc[m]  = fmaf(w0.x, __bfloat162float(__float2bfloat16_rn(fmaf((x0.x - mn) * is, n0.x, b0.x))),
                                  fmaf(w0.y, __bfloat162float(__float2bfloat16_rn(fmaf((x0.y - mn) * is, n0.y, b0.y))),
                                  fmaf(w1.x, __bfloat162float(__float2bfloat16_rn(fmaf((x1.x - mn) * is, n1.x, b1.x))),
                                  fmaf(w1.y, __bfloat162float(__float2bfloat16_rn(fmaf((x1.y - mn) * is, n1.y, b1.y))), acc[m]))));
                        accb[m] = fmaf(w2.x, __bfloat162float(__float2bfloat16_rn(fmaf((x2.x - mn) * is, n2.x, b2.x))),
                                  fmaf(w2.y, __bfloat162float(__float2bfloat16_rn(fmaf((x2.y - mn) * is, n2.y, b2.y))),
                                  fmaf(w3.x, __bfloat162float(__float2bfloat16_rn(fmaf((x3.x - mn) * is, n3.x, b3.x))),
                                  fmaf(w3.y, __bfloat162float(__float2bfloat16_rn(fmaf((x3.y - mn) * is, n3.y, b3.y))), accb[m]))));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (M_EXACT || m < M) {
                    const float s = wsum_hi2lo(acc[m] + accb[m]);
                    if (lane == 0) idx_q[static_cast<size_t>(m) * 512 + row] = __float2bfloat16_rn(s);
                }
            }
            return;
        }
    }

    const __nv_bfloat16* W = nullptr;
    int row = 0;
    bool is_ik = false, is_iwp = false, is_wk = false;
    if (b < O_IQB)               { is_ik  = true; W = idx_wk; row = b * 4 + warp; }
    else if (WITH_Q && b < O_WK) { is_iwp = true; W = idx_wp; row = warp; }
    else if (b < O_WV)           { is_wk  = true; W = wk;     row = (b - O_WK) * 4 + warp; }
    else                         {                W = wv;     row = (b - O_WV) * 4 + warp; }

    const r3dec::CardBytes wr = r3dec::own(W + static_cast<size_t>(r3dec::of_wave(row)) * K);
    const r3dec::XFull<M_MAX> xf(x, K);
    float acc[M_MAX], accb[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }
    #pragma unroll 1
    for (int t = 0; t < K * 2; t += U_BF * 512) {  // the launcher takes widths that are a multiple of it only
        const uint32_t off = r3dec::as_is(static_cast<uint32_t>(t + lane * 16));
        u32x4 wv_u[U_BF];
        #pragma unroll
        for (int u = 0; u < U_BF; ++u) wv_u[u] = __builtin_nontemporal_load(reinterpret_cast<const NCX_CARD_MEM u32x4*>(wr + off + u * 512));
        #pragma unroll
        for (int u = 0; u < U_BF; ++u) {
            const float2 w0 = bf162_f32x2(wv_u[u].x), w1 = bf162_f32x2(wv_u[u].y), w2 = bf162_f32x2(wv_u[u].z), w3 = bf162_f32x2(wv_u[u].w);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (M_EXACT || m < M) {
                    const u32x4 av = xf.template at<u32x4>(m, off, u * 512);
                    const float2 a0 = bf162_f32x2(av.x), a1 = bf162_f32x2(av.y), a2 = bf162_f32x2(av.z), a3 = bf162_f32x2(av.w);
                    acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
                    accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (M_EXACT || m < M) {
            const float s = wsum_hi2lo(acc[m] + accb[m]);
            if (lane == 0) {
                const __nv_bfloat16 bv = __float2bfloat16_rn(s);
                if (is_ik)       d_idx_k[static_cast<size_t>(m) * 128 + row] = bv;
                else if (is_iwp) idx_w[static_cast<size_t>(m) * 4 + row]     = bv;
                else if (is_wk)  kc[static_cast<size_t>(kv_p0 + m) * 256 + row] = bv;
                else             vc[static_cast<size_t>(kv_p0 + m) * 256 + row] = bv;
            }
        }
    }
    if (!is_ik) return;

    if (lane == 0) __threadfence();
    __shared__ int s_last;
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(ik_done, 1u) == static_cast<uint32_t>(G_IK - 1)) ? 1 : 0;
    __syncthreads();
    if (!s_last) return;
    if (tid == 0) atomicExch(ik_done, 0u);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent", "");

    __shared__ float s_sum[8], s_sq[8];
    const float kw = __bfloat162float(kn_w[tid]), kb = __bfloat162float(kn_b[tid]);
    #pragma unroll 1
    for (int m = 0; m < M_MAX; ++m) {
        if constexpr (!M_EXACT) { if (m >= M) break; }
        const float xv = __uint_as_float(static_cast<uint32_t>(
            *reinterpret_cast<const volatile uint16_t*>(d_idx_k + static_cast<size_t>(m) * 128 + tid)) << 16);
        const float sum = wsum_hi2lo(xv), sumsq = wsum_hi2lo(fmaf(xv, xv, 0.0f));
        if (lane == 0) { s_sum[warp] = sum; s_sq[warp] = sumsq; }
        r3::lds_barrier();
        if (warp == 0) {
            float ts = (lane < 4) ? s_sum[lane] : 0.0f;
            float tq = (lane < 4) ? s_sq[lane]  : 0.0f;
            ts = wsum_hi2lo(ts); tq = wsum_hi2lo(tq);
            if (lane == 0) {
                const float mean = ts / 128.0f;
                const float var = fmaxf(0.0f, tq / 128.0f - mean * mean);
                s_sum[0] = mean;
                s_sq[0] = rsqrtf(var + eps);
            }
        }
        r3::lds_barrier();
        ikc[static_cast<size_t>(p0 + m) * 128 + tid] = __float2bfloat16_rn(fmaf((xv - s_sum[0]) * s_sq[0], kw, kb));
        if (m + 1 < M_MAX) r3::lds_barrier();
    }
#else
    (void)x; (void)xq; (void)xsc; (void)wq_raw; (void)wk; (void)wv; (void)idx_wk; (void)kn_w; (void)kn_b;
    (void)idx_wp; (void)qn_w; (void)qn_b; (void)idx_wq_b; (void)dsa_q; (void)kc; (void)vc;
    (void)d_idx_k; (void)ikc; (void)idx_w; (void)idx_q; (void)ik_done; (void)p0; (void)kv_p0; (void)M; (void)K; (void)eps;
#endif
}

// ============================================================================
// 2A. Exact BF16 VALU single-read scan (T = 1..8)
//     WRITE_SCORES=true  (max_kv <= 40960, T=1..8): writes L2-resident scores -> 2-launch path with integrated bitmask+fallback!
//     WRITE_SCORES=false (max_kv >  40960, T=1..2): zero HBM score writes -> pairs with k_cand_topk_fast + conditional fallback.
// ============================================================================
template <int M_MAX, bool M_EXACT, bool REG_Q, int U_KEYS, bool WRITE_SCORES>
__global__ void __launch_bounds__(256) k_scan_bf16_valu_reg(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores, int stride,
    uint64_t* __restrict__ cand_kv, uint32_t* __restrict__ cand_cnt,
    float* __restrict__ row_scale, float* __restrict__ row_cut, uint32_t* __restrict__ miss_flag,
    const DsaHint* __restrict__ hint_ptr, int pos_start, int M, float w_scale) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int HWPB = 16;
    const int tid = threadIdx.x, hw = tid >> 4, slane = tid & 15;
    const int M_eff = M_EXACT ? M_MAX : M;
    const int max_kv = pos_start + M_eff;

    __shared__ float s_cut[8];
    __shared__ float4 s_qf0[M_MAX][4][16];
    __shared__ float4 s_qf1[M_MAX][4][16];
    __shared__ float s_w[M_MAX][4];
    __shared__ uint32_t s_ht[M_MAX];

    compute_row_cuts_prologue(q_idx, w_idx, hint_ptr, row_scale, row_cut, miss_flag, s_cut, tid, M_eff, max_kv, w_scale);

    for (int i = tid; i < M_eff * 64; i += 256) {
        const int t = i >> 6, h = (i >> 4) & 3, v = i & 15;
        const uint4 qb = *reinterpret_cast<const uint4*>(q_idx + (static_cast<int64_t>(t) * 4 + h) * 128 + v * 8);
        const float2 a = bf162_f32x2(qb.x), b = bf162_f32x2(qb.y), c = bf162_f32x2(qb.z), d = bf162_f32x2(qb.w);
        s_qf0[t][h][v] = make_float4(a.x, a.y, b.x, b.y);
        s_qf1[t][h][v] = make_float4(c.x, c.y, d.x, d.y);
    }
    if (tid < M_eff * 4) s_w[tid >> 2][tid & 3] = __bfloat162float(w_idx[tid]) * w_scale;
    if (tid < M_eff) s_ht[tid] = (s_cut[tid] >= 3.0e38f) ? 0xFFFFFFFFu : ord_u32(s_cut[tid]);
    r3::lds_barrier();

    float4 q0r[REG_Q ? M_MAX : 1][REG_Q ? 4 : 1];
    float4 q1r[REG_Q ? M_MAX : 1][REG_Q ? 4 : 1];
    float  wr[REG_Q ? M_MAX : 1][REG_Q ? 4 : 1];
    if constexpr (REG_Q) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                q0r[t][h] = s_qf0[t][h][slane];
                q1r[t][h] = s_qf1[t][h][slane];
                wr[t][h]  = s_w[t][h];
            }
        }
    }

    const int keys_per_wg = ((max_kv + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x) + 15) & ~15;
    const int j_beg = static_cast<int>(blockIdx.x) * keys_per_wg;
    const int j_end = min(max_kv, j_beg + keys_per_wg);

    for (int jb = j_beg + hw; jb < j_end; jb += HWPB * U_KEYS) {
        u32x4 kb[U_KEYS];
        #pragma unroll
        for (int u = 0; u < U_KEYS; ++u) {
            const int j = jb + u * HWPB;
            kb[u] = (j < j_end)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(idx_k_cache + static_cast<int64_t>(j) * 128) + slane)
                : u32x4{0u, 0u, 0u, 0u};
        }
        float2 k01[U_KEYS], k23[U_KEYS], k45[U_KEYS], k67[U_KEYS];
        #pragma unroll
        for (int u = 0; u < U_KEYS; ++u) {
            k01[u] = bf162_f32x2(kb[u].x); k23[u] = bf162_f32x2(kb[u].y);
            k45[u] = bf162_f32x2(kb[u].z); k67[u] = bf162_f32x2(kb[u].w);
        }
        constexpr int U_T = REG_Q ? M_MAX : 1;
        #pragma clang loop unroll_count(U_T)
        for (int t = 0; t < M_MAX; ++t) {
            if constexpr (!M_EXACT) { if (t >= M_eff) break; }
            float tot[U_KEYS];
            #pragma unroll
            for (int u = 0; u < U_KEYS; ++u) tot[u] = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float4 qa, qb; float wh;
                if constexpr (REG_Q) { qa = q0r[t][h]; qb = q1r[t][h]; wh = wr[t][h]; }
                else                 { qa = s_qf0[t][h][slane]; qb = s_qf1[t][h][slane]; wh = s_w[t][h]; }
                #pragma unroll
                for (int u = 0; u < U_KEYS; ++u) {
                    float dot = qa.x * k01[u].x + qa.y * k01[u].y + qa.z * k23[u].x + qa.w * k23[u].y
                              + qb.x * k45[u].x + qb.y * k45[u].y + qb.z * k67[u].x + qb.w * k67[u].y;
                    dot = hwsum_hi2lo(dot);
                    if (slane == 0) tot[u] = fmaf(wh, fmaxf(0.0f, dot), tot[u]);
                }
            }
            const int q_pos = pos_start + t;
            const uint32_t ht = s_ht[t];
            uint64_t* c_dst = cand_kv + static_cast<size_t>(t) * MAX_CAND;
            #pragma unroll
            for (int u = 0; u < U_KEYS; ++u) {
                const int j = jb + u * HWPB;
                const bool ok = (slane == 0) && (j <= q_pos) && (j < j_end);
                if constexpr (WRITE_SCORES) {
                    if (ok) scores[static_cast<int64_t>(t) * stride + j] = tot[u];
                }
                const uint32_t k = ok ? ord_u32(tot[u]) : 0u;
                const bool pass = ok && (k >= ht);
                const uint32_t mask = __builtin_amdgcn_ballot_w32(pass);
                if (mask) {
                    uint32_t bp = 0u;
                    const int first = __ffs(static_cast<int>(mask)) - 1;
                    if ((tid & 31) == first) bp = atomicAdd(&cand_cnt[t], static_cast<uint32_t>(__popc(mask)));
                    bp = __builtin_amdgcn_readlane(bp, first);
                    if (pass) {
                        const uint32_t pos = bp + __builtin_amdgcn_mbcnt_lo(mask, 0u);
                        if (pos < static_cast<uint32_t>(MAX_CAND)) c_dst[pos] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(j);
                    }
                }
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores; (void)stride; (void)cand_kv; (void)cand_cnt;
    (void)row_scale; (void)row_cut; (void)miss_flag; (void)hint_ptr; (void)pos_start; (void)M; (void)w_scale;
#endif
}

// ============================================================================
// 2B. Software-pipelined BF16 WMMA single-read scan (T = 3..4 [1 panel] & T = 5..8 [2 panels])
//     Reads idx_k_cache ONCE for all T rows + rigorous ||k_j||_inf FP32 rounding bound!
// ============================================================================
template <int M_MAX, int WAVES>
__global__ void __launch_bounds__(WAVES * 32) k_scan_bf16_wmma_pipe(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    uint32_t* __restrict__ cand_idx, uint32_t* __restrict__ cand_cnt,
    float* __restrict__ row_scale, float* __restrict__ row_cut, uint32_t* __restrict__ miss_flag,
    const DsaHint* __restrict__ hint_ptr, int pos_start, int M, float w_scale) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int PANELS = (M_MAX > 4) ? 2 : 1;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l = lane & 15, half = lane >> 4;
    const int max_kv = pos_start + M;

    __shared__ __align__(16) __bf16 s_k[WAVES][16][136];
    __shared__ float s_kmax[WAVES][16];
    __shared__ float s_w[8][4], s_cut[8], s_e[8];

    compute_row_cuts_prologue(q_idx, w_idx, hint_ptr, row_scale, row_cut, miss_flag, s_cut, tid, M, max_kv, w_scale);

    BfFrag qa[PANELS][8];
    #pragma unroll
    for (int pn = 0; pn < PANELS; ++pn) {
        if (tid < 128) {
            const int r = tid >> 3;
            const int tk = pn * 4 + (r >= 8 ? 2 : 0) + (r & 1);
            const int h = (r >> 1) & 3, s = tid & 7;
            u32x4 lo{0u, 0u, 0u, 0u}, hi{0u, 0u, 0u, 0u};
            if (tk < M) {
                const u32x4* qp = reinterpret_cast<const u32x4*>(q_idx + (static_cast<int64_t>(tk) * 4 + h) * 128 + s * 16);
                lo = qp[0]; hi = qp[1];
            }
            reinterpret_cast<u32x4*>(&s_k[0][r][s * 16])[0] = lo;
            reinterpret_cast<u32x4*>(&s_k[0][r][s * 16])[1] = hi;
        }
        r3::lds_barrier();
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const u32x4* p = reinterpret_cast<const u32x4*>(&s_k[0][l][s * 16]);
            qa[pn][s] = {p[0], p[1]};
        }
        if (wave == 0) {
            float q2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const float2 a0 = bf162_f32x2(qa[pn][s].lo.x), a1 = bf162_f32x2(qa[pn][s].lo.y), a2 = bf162_f32x2(qa[pn][s].lo.z), a3 = bf162_f32x2(qa[pn][s].lo.w);
                const float2 b0 = bf162_f32x2(qa[pn][s].hi.x), b1 = bf162_f32x2(qa[pn][s].hi.y), b2 = bf162_f32x2(qa[pn][s].hi.z), b3 = bf162_f32x2(qa[pn][s].hi.w);
                q2 += a0.x*a0.x + a0.y*a0.y + a1.x*a1.x + a1.y*a1.y + a2.x*a2.x + a2.y*a2.y + a3.x*a3.x + a3.y*a3.y
                    + b0.x*b0.x + b0.y*b0.y + b1.x*b1.x + b1.y*b1.y + b2.x*b2.x + b2.y*b2.y + b3.x*b3.x + b3.y*b3.y;
            }
            if (lane < 16) s_kmax[0][l] = sqrtf(q2) * 2.0e-4f;
        }
        r3::lds_barrier();
        if (tid < 4) {
            const int tk = pn * 4 + tid;
            float es = 0.0f;
            for (int h = 0; h < 4; ++h) {
                const float wh = (tk < M) ? (__bfloat162float(w_idx[tk * 4 + h]) * w_scale) : 0.0f;
                s_w[tk][h] = wh;
                const int r = ((tid >= 2 ? 2 : 0) * 2 + h) * 2 + (tid & 1);
                es += fabsf(wh) * s_kmax[0][r];
            }
            s_e[tk] = es;
            if (tk < M && s_cut[tk] < 3.0e38f) s_cut[tk] -= 1e-6f;
        }
        r3::lds_barrier();
    }

    const int total_waves = static_cast<int>(gridDim.x) * WAVES, gwave = static_cast<int>(blockIdx.x) * WAVES + wave;
    const int n_tiles = (max_kv + 15) >> 4, tiles_per_w = (n_tiles + total_waves - 1) / total_waves;
    const int tbeg = gwave * tiles_per_w, tend = min(n_tiles, tbeg + tiles_per_w);
    if (tbeg >= tend) return;

    auto emit_tok = [&](int tk_even, bool pass, int j) {
        const uint32_t m_all = __builtin_amdgcn_ballot_w32(pass);
        const uint32_t m_lo = m_all & 0xFFFFu, m_hi = m_all >> 16;
        if (m_lo) {
            uint32_t bp = 0u; const int first = __ffs(static_cast<int>(m_lo)) - 1;
            if (lane == first) bp = atomicAdd(&cand_cnt[tk_even], static_cast<uint32_t>(__popc(m_lo)));
            bp = __builtin_amdgcn_readlane(bp, first);
            if (pass && half == 0) { const uint32_t pos = bp + __builtin_amdgcn_mbcnt_lo(m_lo, 0u); if (pos < static_cast<uint32_t>(MAX_CAND)) cand_idx[static_cast<size_t>(tk_even) * MAX_CAND + pos] = static_cast<uint32_t>(j); }
        }
        if (m_hi && (tk_even | 1) < M) {
            const int tb = tk_even | 1; uint32_t bp = 0u; const int first = 16 + (__ffs(static_cast<int>(m_hi)) - 1);
            if (lane == first) bp = atomicAdd(&cand_cnt[tb], static_cast<uint32_t>(__popc(m_hi)));
            bp = __builtin_amdgcn_readlane(bp, first);
            if (pass && half == 1) { const uint32_t pos = bp + __builtin_amdgcn_mbcnt_lo(m_all & 0xFFFF0000u, 0u); if (pos < static_cast<uint32_t>(MAX_CAND)) cand_idx[static_cast<size_t>(tb) * MAX_CAND + pos] = static_cast<uint32_t>(j); }
        }
    };

    auto load_tile = [&](int tile, u32x4 (&pf)[8]) {
        const int j0 = tile << 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int j = min(j0 + p * 2 + half, max_kv - 1);
            pf[p] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(idx_k_cache + static_cast<int64_t>(j) * 128) + l);
        }
    };
    auto store_tile_lds = [&](const u32x4 (&pf)[8]) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r = p * 2 + half;
            *reinterpret_cast<u32x4*>(&s_k[wave][r][l * 8]) = pf[p];
            const uint32_t m_lo = max(max(pf[p].x & 0x7FFFu, pf[p].y & 0x7FFFu), max(pf[p].z & 0x7FFFu, pf[p].w & 0x7FFFu));
            const uint32_t m_hi = max(max((pf[p].x >> 16) & 0x7FFFu, (pf[p].y >> 16) & 0x7FFFu), max((pf[p].z >> 16) & 0x7FFFu, (pf[p].w >> 16) & 0x7FFFu));
            float km = __uint_as_float(max(m_lo, m_hi) << 16);
            km = fmaxf(km, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(km), 0x168, 0xf, 0xf, false)));
            km = fmaxf(km, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(km), 0x164, 0xf, 0xf, false)));
            km = fmaxf(km, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(km), 0x162, 0xf, 0xf, false)));
            km = fmaxf(km, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(km), 0x161, 0xf, 0xf, false)));
            if (l == 0) s_kmax[wave][r] = km;
        }
        wave_fence();
    };

    u32x4 pf[8];
    load_tile(tbeg, pf);
    for (int tile = tbeg; tile < tend; ++tile) {
        store_tile_lds(pf);
        if (tile + 1 < tend) load_tile(tile + 1, pf);
        const int j = (tile << 4) + l;
        const float km = s_kmax[wave][l];
        #pragma unroll
        for (int pn = 0; pn < PANELS; ++pn) {
            f32x8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const u32x4* bp = reinterpret_cast<const u32x4*>(&s_k[wave][l][s * 16]);
                const BfFrag b = {bp[0], bp[1]};
                c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(bf16x16, qa[pn][s]), __builtin_bit_cast(bf16x16, b), c);
            }
            if (pn * 4 < M) {
                const int ta = pn * 4 + half;
                const float sa = fmaf(s_w[ta][3], fmaxf(0.f, c[3]), fmaf(s_w[ta][2], fmaxf(0.f, c[2]), fmaf(s_w[ta][1], fmaxf(0.f, c[1]), fmaf(s_w[ta][0], fmaxf(0.f, c[0]), 0.f))));
                emit_tok(pn * 4, (ta < M) && (j <= pos_start + ta) && !(fmaf(s_e[ta], km, sa) < s_cut[ta]), j);
            }
            if (pn * 4 + 2 < M) {
                const int tb = pn * 4 + 2 + half;
                const float sb = fmaf(s_w[tb][3], fmaxf(0.f, c[7]), fmaf(s_w[tb][2], fmaxf(0.f, c[6]), fmaf(s_w[tb][1], fmaxf(0.f, c[5]), fmaf(s_w[tb][0], fmaxf(0.f, c[4]), 0.f))));
                emit_tok(pn * 4 + 2, (tb < M) && (j <= pos_start + tb) && !(fmaf(s_e[tb], km, sb) < s_cut[tb]), j);
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)cand_idx; (void)cand_cnt;
    (void)row_scale; (void)row_cut; (void)miss_flag; (void)hint_ptr; (void)pos_start; (void)M; (void)w_scale;
#endif
}

// ============================================================================
// 3. INT8 shadow sync / rebuild / 2-plane Q WMMA scan with rigorous ReLU bound
// ============================================================================
__global__ void __launch_bounds__(256) k_i8_sync_check(
    const __nv_bfloat16* __restrict__ ikc, int8_t* __restrict__ ikc_i8,
    __half2* __restrict__ ikc_meta, uint32_t* __restrict__ state, uint32_t* __restrict__ dbg_stat, int pos_start, int M) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0 && dbg_stat) atomicAdd(&dbg_stat[6], 1u);
    const uint32_t vlen = state[0];
    const uint32_t chk_end = min(static_cast<uint32_t>(pos_start), vlen);
    __shared__ uint32_t s_mismatch;
    if (tid == 0) s_mismatch = (vlen == 0u || chk_end == 0u) ? 1u : 0u;
    r3::lds_barrier();

    if (s_mismatch == 0u) {
        // Spot-check 64 positions (first 4, last 16 before chk_end, and 44 spread across [0, chk_end))
        for (int idx = warp; idx < 64; idx += 8) {
            uint32_t pos = 0u;
            if (idx < 4)       pos = min(static_cast<uint32_t>(idx), chk_end - 1u);
            else if (idx < 20) pos = (chk_end > static_cast<uint32_t>(idx - 3)) ? (chk_end - static_cast<uint32_t>(idx - 3)) : 0u;
            else               pos = static_cast<uint32_t>((static_cast<uint64_t>(idx - 19) * static_cast<uint64_t>(chk_end)) / 45ull);
            if (pos >= chk_end) pos = chk_end - 1u;

            uint32_t packed; __half2 meta;
            quant_key_p128_warp(ikc, static_cast<int>(pos), lane, packed, meta);
            const uint32_t old_p = reinterpret_cast<const uint32_t*>(ikc_i8 + static_cast<int64_t>(pos) * 128)[lane];
            uint32_t m_new, m_old;
            __builtin_memcpy(&m_new, &meta, 4);
            const __half2 om = ikc_meta[pos];
            __builtin_memcpy(&m_old, &om, 4);
            const bool bad = (packed != old_p) || (lane == 0 && m_new != m_old);
            if (__builtin_amdgcn_ballot_w32(bad) != 0u && lane == 0) atomicOr(&s_mismatch, 1u);
        }
    }
    r3::lds_barrier();

    const uint32_t new_vlen = static_cast<uint32_t>(pos_start + M);
    if (s_mismatch != 0u) {
        if (tid == 0) { state[0] = new_vlen; state[1] = 1u; state[2] = 0u; }
        return;
    }
    if (static_cast<uint32_t>(pos_start) > vlen) {
        if (tid == 0) { state[0] = new_vlen; state[1] = 1u; state[2] = vlen; }
        return;
    }
    // Fast path (99.99% of decode calls): quantize only the M <= 8 new keys right here!
    if (warp < M) {
        const int j = pos_start + warp;
        uint32_t packed; __half2 meta;
        quant_key_p128_warp(ikc, j, lane, packed, meta);
        reinterpret_cast<uint32_t*>(ikc_i8 + static_cast<int64_t>(j) * 128)[lane] = packed;
        if (lane == 0) ikc_meta[j] = meta;
    }
    if (tid == 0) { state[0] = new_vlen; state[1] = 0u; }
#else
    (void)ikc; (void)ikc_i8; (void)ikc_meta; (void)state; (void)dbg_stat; (void)pos_start; (void)M;
#endif
}

template <int M_MAX, int WAVES>
__global__ void __launch_bounds__(WAVES * 32) k_scan_i8_p128_pipe(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
    const int8_t* __restrict__ ikc_i8, const __half2* __restrict__ ikc_meta,
    const uint32_t* __restrict__ i8_state,
    uint32_t* __restrict__ cand_idx, uint32_t* __restrict__ cand_cnt,
    float* __restrict__ row_scale, float* __restrict__ row_cut, uint32_t* __restrict__ miss_flag,
    const DsaHint* __restrict__ hint_ptr, int pos_start, int M, float w_scale) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l = lane & 15, half = lane >> 4;
    const int max_kv = pos_start + M;

    __shared__ __align__(16) int8_t s_ki8[WAVES][16][144];
    __shared__ __align__(16) int8_t s_qhi[16][144];
    __shared__ __align__(16) int8_t s_qlo[16][144];
    __shared__ float s_w[4][4], s_sqh[4][4], s_sql[4][4], s_qns[4][4], s_qrs[4][4], s_cut[8];

    compute_row_cuts_prologue(q_idx, w_idx, hint_ptr, row_scale, row_cut, miss_flag, s_cut, tid, M, max_kv, w_scale);
    // On cold-start / park_restore / gap rebuild, skip INT8 scan so k_r3_dsa_fb_scores rebuilds INT8 + computes exact scores in 1 pass!
    if (i8_state[1] != 0u) return;

    for (int r = wave; r < 16; r += WAVES) {
        const int tk = (r >= 8 ? 2 : 0) + (r & 1), h = (r >> 1) & 3;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (tk < M) {
            const uint2 raw = reinterpret_cast<const uint2*>(q_idx + (static_cast<int64_t>(tk) * 4 + h) * 128)[lane];
            const float2 a01 = bf162_f32x2(raw.x), a23 = bf162_f32x2(raw.y);
            v[0] = a01.x; v[1] = a01.y; v[2] = a23.x; v[3] = a23.y;
        }
        const float am = wmax_hi2lo(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const float sqh = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float invh = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int qh[4]; float res[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { qh[i] = max(-127, min(127, __float2int_rn(v[i] * invh))); res[i] = v[i] - sqh * static_cast<float>(qh[i]); }
        reinterpret_cast<uint32_t*>(&s_qhi[r][lane * 4])[0] = static_cast<uint32_t>(qh[0] & 0xFF) | (static_cast<uint32_t>(qh[1] & 0xFF) << 8)
                                                            | (static_cast<uint32_t>(qh[2] & 0xFF) << 16) | (static_cast<uint32_t>(qh[3] & 0xFF) << 24);
        const float arm = wmax_hi2lo(fmaxf(fmaxf(fabsf(res[0]), fabsf(res[1])), fmaxf(fabsf(res[2]), fabsf(res[3]))));
        const float sql = (arm > 0.0f) ? (arm * (1.0f / 127.0f)) : 0.0f;
        const float invl = (arm > 0.0f) ? (127.0f / arm) : 0.0f;
        int ql[4]; float qh2 = 0.0f, rem2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ql[i] = max(-127, min(127, __float2int_rn(res[i] * invl)));
            const float qhat = sqh * static_cast<float>(qh[i]) + sql * static_cast<float>(ql[i]);
            const float dq = v[i] - qhat;
            qh2 += qhat * qhat; rem2 += dq * dq;
        }
        reinterpret_cast<uint32_t*>(&s_qlo[r][lane * 4])[0] = static_cast<uint32_t>(ql[0] & 0xFF) | (static_cast<uint32_t>(ql[1] & 0xFF) << 8)
                                                            | (static_cast<uint32_t>(ql[2] & 0xFF) << 16) | (static_cast<uint32_t>(ql[3] & 0xFF) << 24);
        qh2 = wsum_hi2lo(qh2); rem2 = wsum_hi2lo(rem2);
        if (lane == 0) {
            const float wh = (tk < M) ? (__bfloat162float(w_idx[tk * 4 + h]) * w_scale) : 0.0f;
            const float sgn = (wh >= 0.0f) ? 1.0f : -1.0f;
            s_w[tk][h] = wh; s_sqh[tk][h] = sqh; s_sql[tk][h] = sql;
            const float qn = sqrtf(qh2) * 1.0005f;
            const float rq = sqrtf(rem2) * 1.0005f + qn * 2e-5f;
            s_qns[tk][h] = sgn * (qn + rq);
            s_qrs[tk][h] = sgn * (rq * 1437.0f);
        }
    }
    r3::lds_barrier();

    i32x4 ahi[8], alo[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        ahi[s] = *reinterpret_cast<const i32x4*>(&s_qhi[l][s * 16]);
        alo[s] = *reinterpret_cast<const i32x4*>(&s_qlo[l][s * 16]);
    }
    const int t0 = half, t2 = 2 + half;
    const float w0[4]   = {s_w[t0][0], s_w[t0][1], s_w[t0][2], s_w[t0][3]};
    const float sqh0[4] = {s_sqh[t0][0], s_sqh[t0][1], s_sqh[t0][2], s_sqh[t0][3]};
    const float sql0[4] = {s_sql[t0][0], s_sql[t0][1], s_sql[t0][2], s_sql[t0][3]};
    const float qns0[4] = {s_qns[t0][0], s_qns[t0][1], s_qns[t0][2], s_qns[t0][3]};
    const float qrs0[4] = {s_qrs[t0][0], s_qrs[t0][1], s_qrs[t0][2], s_qrs[t0][3]};
    const float cut0 = s_cut[t0];

    float w2[4], sqh2[4], sql2[4], qns2[4], qrs2[4], cut2 = 3.4e38f;
    if constexpr (M_MAX > 2) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            w2[h] = s_w[t2][h]; sqh2[h] = s_sqh[t2][h]; sql2[h] = s_sql[t2][h];
            qns2[h] = s_qns[t2][h]; qrs2[h] = s_qrs[t2][h];
        }
        cut2 = s_cut[t2];
    }

    const int total_waves = static_cast<int>(gridDim.x) * WAVES, gwave = static_cast<int>(blockIdx.x) * WAVES + wave;
    const int n_tiles = (max_kv + 15) >> 4, tiles_per_w = (n_tiles + total_waves - 1) / total_waves;
    const int tbeg = gwave * tiles_per_w, tend = min(n_tiles, tbeg + tiles_per_w);
    if (tbeg >= tend) return;

    auto emit_tok = [&](int tk, bool pass, int j) {
        const uint32_t m_all = __builtin_amdgcn_ballot_w32(pass);
        const uint32_t m_lo = m_all & 0xFFFFu, m_hi = m_all >> 16;
        if (m_lo) {
            const int ta = tk & ~1; uint32_t bp = 0u; const int first = __ffs(static_cast<int>(m_lo)) - 1;
            if (lane == first) bp = atomicAdd(&cand_cnt[ta], static_cast<uint32_t>(__popc(m_lo)));
            bp = __builtin_amdgcn_readlane(bp, first);
            if (pass && half == 0) { const uint32_t pos = bp + __builtin_amdgcn_mbcnt_lo(m_lo, 0u); if (pos < static_cast<uint32_t>(MAX_CAND)) cand_idx[static_cast<size_t>(ta) * MAX_CAND + pos] = static_cast<uint32_t>(j); }
        }
        if (m_hi && (tk | 1) < M) {
            const int tb = tk | 1; uint32_t bp = 0u; const int first = 16 + (__ffs(static_cast<int>(m_hi)) - 1);
            if (lane == first) bp = atomicAdd(&cand_cnt[tb], static_cast<uint32_t>(__popc(m_hi)));
            bp = __builtin_amdgcn_readlane(bp, first);
            if (pass && half == 1) { const uint32_t pos = bp + __builtin_amdgcn_mbcnt_lo(m_all & 0xFFFF0000u, 0u); if (pos < static_cast<uint32_t>(MAX_CAND)) cand_idx[static_cast<size_t>(tb) * MAX_CAND + pos] = static_cast<uint32_t>(j); }
        }
    };

    const int lane_r4 = lane >> 3, lane_c16 = (lane & 7) << 4;
    auto load_tile = [&](int tile, u32x4 (&pf)[4], __half2& hm_out) {
        const int j0 = tile << 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int j = min(j0 + p * 4 + lane_r4, max_kv - 1);
            pf[p] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ikc_i8 + static_cast<int64_t>(j) * 128 + lane_c16));
        }
        hm_out = ikc_meta[min(j0 + l, max_kv - 1)];
    };

    u32x4 pf[4]; __half2 hm;
    load_tile(tbeg, pf, hm);
    for (int tile = tbeg; tile < tend; ++tile) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) *reinterpret_cast<u32x4*>(&s_ki8[wave][p * 4 + lane_r4][lane_c16]) = pf[p];
        const float sk = __low2float(hm), ek = __high2float(hm);
        wave_fence();
        if (tile + 1 < tend) load_tile(tile + 1, pf, hm);

        i32x8 chi = {0, 0, 0, 0, 0, 0, 0, 0}, clo = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const i32x4 b = *reinterpret_cast<const i32x4*>(&s_ki8[wave][l][s * 16]);
            chi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ahi[s], true, b, chi, false);
            clo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, alo[s], true, b, clo, false);
        }
        const int j = (tile << 4) + l;
        const bool fin_k = isfinite(sk) && isfinite(ek);
        float s0 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float dot = sk * fmaf(sqh0[h], static_cast<float>(chi[h]), sql0[h] * static_cast<float>(clo[h]));
            s0 = fmaf(w0[h], fmaxf(0.0f, fmaf(qns0[h], ek, fmaf(qrs0[h], sk, dot))), s0);
        }
        s0 = fin_k ? (s0 + fabsf(s0) * 1e-5f + 1e-6f) : 3.4e38f;
        emit_tok(0, (t0 < M) && (j <= pos_start + t0) && !(s0 < cut0), j);
        if constexpr (M_MAX > 2) {
            float s2 = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float dot = sk * fmaf(sqh2[h], static_cast<float>(chi[4 + h]), sql2[h] * static_cast<float>(clo[4 + h]));
                s2 = fmaf(w2[h], fmaxf(0.0f, fmaf(qns2[h], ek, fmaf(qrs2[h], sk, dot))), s2);
            }
            s2 = fin_k ? (s2 + fabsf(s2) * 1e-5f + 1e-6f) : 3.4e38f;
            emit_tok(2, (t2 < M) && (j <= pos_start + t2) && !(s2 < cut2), j);
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)ikc_i8; (void)ikc_meta; (void)i8_state; (void)cand_idx; (void)cand_cnt;
    (void)row_scale; (void)row_cut; (void)miss_flag; (void)hint_ptr; (void)pos_start; (void)M; (void)w_scale;
#endif
}

// ============================================================================
// 4. Exact BF16 candidate recompute + 10-barrier bitonic Top-K with strict proof check
// ============================================================================
__global__ void __launch_bounds__(256) k_recompute_exact(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    const uint32_t* __restrict__ cand_idx, const uint32_t* __restrict__ cand_cnt,
    uint64_t* __restrict__ cand_kv, float w_scale) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = static_cast<int>(blockIdx.y);
    const uint32_t nc = cand_cnt[t];
    if (nc < static_cast<uint32_t>(DSA_TOPK_FIXED) || nc > static_cast<uint32_t>(MAX_CAND)) return;
    const int tid = threadIdx.x, hw = tid >> 4, slane = tid & 15;
    __shared__ float4 s_q[4][16][2];
    __shared__ float s_w[4];
    const __nv_bfloat16* q_tok = q_idx + static_cast<int64_t>(t) * 4 * 128;
    if (tid < 64) {
        const uint4 qb = *reinterpret_cast<const uint4*>(q_tok + static_cast<int64_t>(tid >> 4) * 128 + (tid & 15) * 8);
        const float2 a = bf162_f32x2(qb.x), b = bf162_f32x2(qb.y), c = bf162_f32x2(qb.z), d = bf162_f32x2(qb.w);
        s_q[tid >> 4][tid & 15][0] = make_float4(a.x, a.y, b.x, b.y);
        s_q[tid >> 4][tid & 15][1] = make_float4(c.x, c.y, d.x, d.y);
    }
    if (tid < 4) s_w[tid] = __bfloat162float(w_idx[static_cast<int64_t>(t) * 4 + tid]) * w_scale;
    r3::lds_barrier();
    float4 q0[4], q1[4]; float wr[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) { q0[h] = s_q[h][slane][0]; q1[h] = s_q[h][slane][1]; wr[h] = s_w[h]; }

    const uint32_t* ci = cand_idx + static_cast<size_t>(t) * MAX_CAND;
    uint64_t* ck = cand_kv + static_cast<size_t>(t) * MAX_CAND;
    const uint32_t start = static_cast<uint32_t>(blockIdx.x) * 16u + static_cast<uint32_t>(hw);
    const uint32_t step  = static_cast<uint32_t>(gridDim.x) * 16u;
    for (uint32_t i = start; i < nc; i += step) {
        const uint32_t j = ci[i];
        const uint4 kb = __ldg(reinterpret_cast<const uint4*>(idx_k_cache + static_cast<int64_t>(j) * 128) + slane);
        const float2 k01 = bf162_f32x2(kb.x), k23 = bf162_f32x2(kb.y);
        const float2 k45 = bf162_f32x2(kb.z), k67 = bf162_f32x2(kb.w);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = q0[h].x * k01.x + q0[h].y * k01.y + q0[h].z * k23.x + q0[h].w * k23.y
                      + q1[h].x * k45.x + q1[h].y * k45.y + q1[h].z * k67.x + q1[h].w * k67.y;
            dot = hwsum_hi2lo(dot);
            if (slane == 0) total = fmaf(wr[h], fmaxf(0.0f, dot), total);
        }
        if (slane == 0) ck[i] = (static_cast<uint64_t>(ord_u32(total)) << 32) | j;
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)cand_idx; (void)cand_cnt; (void)cand_kv; (void)w_scale;
#endif
}

template <bool CHECK_PROOF>
__global__ void __launch_bounds__(512) k_cand_topk_fast(
    const uint64_t* __restrict__ cand_kv, uint32_t* __restrict__ cand_cnt,
    const float* __restrict__ row_scale, const float* __restrict__ row_cut,
    uint32_t* __restrict__ miss_flag, uint32_t* __restrict__ dbg_stat, DsaHint* __restrict__ hint_ptr,
    int32_t* __restrict__ topk_out, int pos_start, int T) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int topk = DSA_TOPK_FIXED;
    const int t = static_cast<int>(blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + static_cast<size_t>(t) * topk;
    const uint64_t* cand = cand_kv + static_cast<size_t>(t) * MAX_CAND;
    // One thread reads the counter and clears it for the next layer; the others take it from the LDS. Read by all of them, a wave that starts late found it cleared.
    __shared__ uint32_t s_nc;
    if (tid == 0) {
        const uint32_t n = cand_cnt[t];
        s_nc = n;
        cand_cnt[t] = 0u;
        if (dbg_stat) {
            atomicAdd(&dbg_stat[0], 1u);
            atomicAdd(&dbg_stat[4], min(n, static_cast<uint32_t>(MAX_CAND)));
            atomicMax(&dbg_stat[5], n);
        }
    }
    r3::lds_barrier();
    const uint32_t nc = s_nc;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 512) dst[i] = (i < kv_len) ? i : -1;
        if (tid == 0) miss_flag[t] = 0u;
        return;
    }
    if (nc < static_cast<uint32_t>(topk) || nc > static_cast<uint32_t>(MAX_CAND)) {
        if (tid == 0) {
            miss_flag[t] = 1u;
            atomicOr(&miss_flag[8], 1u);
            if (dbg_stat) atomicAdd(&dbg_stat[(nc > static_cast<uint32_t>(MAX_CAND)) ? 3 : 1], 1u);
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ int32_t s_win[2048];
    __shared__ uint32_t s_w[32], s_m[12];  // [0..2], [4..6] bins; [8] the key looked for; [9], [10] counters: a word that a phase clears is never one that the phase before still reads

    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    r3::lds_barrier();
    for (uint32_t i = tid; i < nc; i += 512) atomicAdd(&s_hist[static_cast<uint32_t>(cand[i] >> 53)], 1u);
    r3::lds_barrier();
    find_bin_desc_par<512, 2048>(s_hist, s_w, tid, static_cast<uint32_t>(topk), s_m[0], s_m[1], s_m[2]);
    const uint32_t b0 = s_m[0], rem0 = s_m[1], cnt0 = s_m[2];

    uint32_t h_bt = 0u, h_rt = 0u, h_ct = 0u;
    const bool have_tgt = (t == T - 1 && nc >= static_cast<uint32_t>(TARGET_CAND));
    if (have_tgt) {
        find_bin_desc_par<512, 2048>(s_hist, s_w, tid, static_cast<uint32_t>(TARGET_CAND), s_m[4], s_m[5], s_m[6]);
        h_bt = s_m[4]; h_rt = s_m[5]; h_ct = s_m[6];
    }

    uint32_t thresh = b0 << 21, need_ties = rem0;
    if (cnt0 > 1u) {
        for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
        if (tid == 0) { s_m[4] = 0xFFFFFFFFu; s_m[5] = 0u; }
        r3::lds_barrier();
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        for (uint32_t i = tid; i < nc; i += 512) {
            const uint32_t k = static_cast<uint32_t>(cand[i] >> 32);
            if ((k >> 21) == b0) { atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u); if (k < lmin) lmin = k; if (k > lmax) lmax = k; }
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_m[4], lmin);
        if (lmax != 0u) atomicMax(&s_m[5], lmax);
        r3::lds_barrier();
        if (s_m[4] == s_m[5]) { thresh = s_m[4]; need_ties = rem0; }
        else {
            find_bin_desc_par<512, 2048>(s_hist, s_w, tid, rem0, s_m[0], s_m[1], s_m[2]);
            const uint32_t b1 = s_m[0], rem1 = s_m[1], cnt1 = s_m[2], pref1 = (b0 << 21) | (b1 << 10);
            if (cnt1 > 1u) {
                for (int b = tid; b < 1024; b += 512) s_hist[b] = 0u;
                r3::lds_barrier();
                for (uint32_t i = tid; i < nc; i += 512) {
                    const uint32_t k = static_cast<uint32_t>(cand[i] >> 32);
                    if ((k >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                }
                r3::lds_barrier();
                find_bin_desc_par<512, 1024>(s_hist, s_w, tid, rem1, s_m[0], s_m[1], s_m[2]);
                thresh = pref1 | s_m[0]; need_ties = s_m[1];
            } else {
                if (tid == 0) s_m[8] = pref1;
                r3::lds_barrier();
                for (uint32_t i = tid; i < nc; i += 512) { const uint32_t k = static_cast<uint32_t>(cand[i] >> 32); if ((k >> 10) == (pref1 >> 10)) s_m[8] = k; }
                r3::lds_barrier();
                thresh = s_m[8]; need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_m[8] = thresh;
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) { const uint32_t k = static_cast<uint32_t>(cand[i] >> 32); if ((k >> 21) == b0) s_m[8] = k; }
        r3::lds_barrier();
        thresh = s_m[8]; need_ties = 1u;
    }

    if constexpr (CHECK_PROOF) {
        if (thresh <= ord_u32(row_cut[t])) {
            if (tid == 0) {
                miss_flag[t] = 2u;
                atomicOr(&miss_flag[8], 1u);
                if (dbg_stat) atomicAdd(&dbg_stat[2], 1u);
            }
            return;
        }
    }

    if (t == T - 1 && tid == 0) {
        const float sc = fmaxf(1e-6f, row_scale[t]);
        uint32_t ak;
        if (have_tgt) {
            const uint32_t below = (h_ct > h_rt) ? (h_ct - h_rt) : 0u;
            ak = (h_bt << 21) + static_cast<uint32_t>((static_cast<uint64_t>(below) << 21) / max(1u, h_ct));
        } else {
            const uint32_t cur = (hint_ptr->valid && isfinite(hint_ptr->r_hint)) ? ord_u32(hint_ptr->r_hint * sc) : thresh;
            ak = (cur > (1u << 20)) ? (cur - (1u << 20)) : 0u;
        }
        const uint32_t max_ak = (thresh > (1u << 17)) ? (thresh - (1u << 17)) : 0u;
        if (ak > max_ak) ak = max_ak;
        float af = ord_to_f32(ak);
        if constexpr (CHECK_PROOF) {
            // Keep extra 5% cushion below TARGET_CAND when strict proof thresh > cut is required
            if (af > 0.0f) af *= 0.95f;
        }
        if (isfinite(af)) { hint_ptr->r_hint = af / sc; hint_ptr->valid = 1u; hint_ptr->last_kv = static_cast<uint32_t>(kv_len); }
    }
    if (tid == 0) { miss_flag[t] = 0u; s_m[9] = 0u; s_m[10] = 0u; }
    r3::lds_barrier();

    for (uint32_t i = tid; i < nc; i += 512) {
        const uint64_t kv = cand[i];
        const uint32_t k = static_cast<uint32_t>(kv >> 32);
        const int32_t j = static_cast<int32_t>(static_cast<uint32_t>(kv));
        if (k > thresh) { const uint32_t pos = atomicAdd(&s_m[9], 1u); if (pos < static_cast<uint32_t>(topk)) s_win[pos] = j; }
        else if (k == thresh) { const uint32_t ep = atomicAdd(&s_m[10], 1u); if (ep < 2048u) s_hist[ep] = static_cast<uint32_t>(j); }
    }
    r3::lds_barrier();
    const uint32_t n_gt = s_m[9], n_eq = s_m[10];
    if (n_eq <= need_ties) {
        for (uint32_t i = tid; i < n_eq; i += 512) s_win[n_gt + i] = static_cast<int32_t>(s_hist[i]);
        r3::lds_barrier();
    } else if (n_eq <= 2048u) {
        for (uint32_t i = n_eq + tid; i < 2048u; i += 512) s_hist[i] = 0x7FFFFFFFu;
        r3::lds_barrier();
        bitonic_sort_2048_asc_fast(reinterpret_cast<int32_t*>(s_hist), tid);
        for (uint32_t i = tid; i < need_ties; i += 512) s_win[n_gt + i] = static_cast<int32_t>(s_hist[i]);
        r3::lds_barrier();
    } else {
        for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) { const uint64_t kv = cand[i]; if (static_cast<uint32_t>(kv >> 32) == thresh) atomicAdd(&s_hist[static_cast<uint32_t>(kv) >> 11], 1u); }
        r3::lds_barrier();
        uint32_t gs = s_hist[tid * 4] + s_hist[tid * 4 + 1] + s_hist[tid * 4 + 2] + s_hist[tid * 4 + 3];
        uint32_t wi = warp_inc_scan_u32(gs, lane); if (lane == 31) s_w[warp] = wi; r3::lds_barrier();
        if (warp == 0) { uint32_t wv = (lane < 16) ? s_w[lane] : 0u; wv = warp_inc_scan_u32(wv, lane); if (lane < 16) s_w[lane] = wv; }
        r3::lds_barrier();
        uint32_t pe = ((warp > 0) ? s_w[warp - 1] : 0u) + wi, pb = pe - gs;
        if (pb < need_ties && pe >= need_ties) {
            uint32_t rem = need_ties - pb, ch = static_cast<uint32_t>(tid * 4);
            for (int k = 0; k < 4; ++k) { if (s_hist[tid * 4 + k] >= rem) { ch = static_cast<uint32_t>(tid * 4 + k); break; } rem -= s_hist[tid * 4 + k]; }
            s_m[2] = ch; s_m[3] = rem;
        }
        r3::lds_barrier();
        const uint32_t jb0 = s_m[2], jrem = s_m[3];
        for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) { const uint64_t kv = cand[i]; if (static_cast<uint32_t>(kv >> 32) == thresh && (static_cast<uint32_t>(kv) >> 11) == jb0) atomicAdd(&s_hist[static_cast<uint32_t>(kv) & 0x7FFu], 1u); }
        r3::lds_barrier();
        gs = s_hist[tid * 4] + s_hist[tid * 4 + 1] + s_hist[tid * 4 + 2] + s_hist[tid * 4 + 3];
        wi = warp_inc_scan_u32(gs, lane); if (lane == 31) s_w[warp] = wi; r3::lds_barrier();
        if (warp == 0) { uint32_t wv = (lane < 16) ? s_w[lane] : 0u; wv = warp_inc_scan_u32(wv, lane); if (lane < 16) s_w[lane] = wv; }
        r3::lds_barrier();
        pe = ((warp > 0) ? s_w[warp - 1] : 0u) + wi; pb = pe - gs;
        if (pb < jrem && pe >= jrem) {
            uint32_t rem = jrem - pb, ch = static_cast<uint32_t>(tid * 4);
            for (int k = 0; k < 4; ++k) { if (s_hist[tid * 4 + k] >= rem) { ch = static_cast<uint32_t>(tid * 4 + k); break; } rem -= s_hist[tid * 4 + k]; }
            s_m[2] = (jb0 << 11) | ch;
        }
        r3::lds_barrier();
        const uint32_t j_cut = s_m[2];
        if (tid == 0) s_m[3] = n_gt;
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) {
            const uint64_t kv = cand[i]; const uint32_t j = static_cast<uint32_t>(kv);
            if (static_cast<uint32_t>(kv >> 32) == thresh && j <= j_cut) { const uint32_t pos = atomicAdd(&s_m[3], 1u); if (pos < static_cast<uint32_t>(topk)) s_win[pos] = static_cast<int32_t>(j); }
        }
        r3::lds_barrier();
    }
    bitonic_sort_2048_asc_fast(s_win, tid);
    #pragma unroll
    for (int p = 0; p < 4; ++p) dst[tid + p * 512] = s_win[tid + p * 512];
#else
    (void)cand_kv; (void)cand_cnt; (void)row_scale; (void)row_cut; (void)miss_flag; (void)dbg_stat; (void)hint_ptr;
    (void)topk_out; (void)pos_start; (void)T;
#endif
}

// 2-launch short/medium Top-K (max_kv <= 40960, T=1..2): 4-barrier bitmask emit + integrated float4 fallback
__device__ __forceinline__ void emit_bitmask_512(
    const uint32_t* s_bits, int n_words, int topk, int32_t* __restrict__ dst, uint32_t* s_w) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wpt = (n_words + 511) >> 9;
    const int w0 = tid * wpt, w1 = min(n_words, w0 + wpt);
    uint32_t my_cnt = 0u;
    for (int w = w0; w < w1; ++w) my_cnt += static_cast<uint32_t>(__popc(s_bits[w]));
    const uint32_t w_inc = warp_inc_scan_u32(my_cnt, lane);
    if (lane == 31) s_w[warp] = w_inc;
    r3::lds_barrier();
    if (warp == 0) {
        uint32_t wv = (lane < 16) ? s_w[lane] : 0u;
        wv = warp_inc_scan_u32(wv, lane);
        if (lane < 16) s_w[lane] = wv;
    }
    r3::lds_barrier();
    uint32_t pos = ((warp > 0) ? s_w[warp - 1] : 0u) + w_inc - my_cnt;
    for (int w = w0; w < w1 && pos < static_cast<uint32_t>(topk); ++w) {
        uint32_t mask = s_bits[w];
        const int base = w << 5;
        while (mask && pos < static_cast<uint32_t>(topk)) {
            dst[pos++] = base + (__ffs(static_cast<int>(mask)) - 1);
            mask &= mask - 1u;
        }
    }
}

__global__ void __launch_bounds__(512) k_r3_dsa_topk_short2(
    const float* __restrict__ scores, int stride,
    const uint64_t* __restrict__ cand_kv, uint32_t* __restrict__ cand_cnt,
    const float* __restrict__ row_scale, uint32_t* __restrict__ dbg_stat,
    DsaHint* __restrict__ hint_ptr, int32_t* __restrict__ topk_out, int pos_start, int T) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int topk = DSA_TOPK_FIXED;
    const int t = static_cast<int>(blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kv_len = pos_start + t + 1;
    const int n_words = (kv_len + 31) >> 5;
    int32_t* dst = topk_out + static_cast<size_t>(t) * topk;
    const uint64_t* cand = cand_kv + static_cast<size_t>(t) * MAX_CAND;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_bits[BITMASK_WORDS];
    __shared__ uint32_t s_w[32], s_m[12];  // [0..2], [4..6] bins; [8] the key looked for; [9], [10] counters: a word that a phase clears is never one that the phase before still reads

    // One thread reads the counter and clears it for the next layer; the others take it from the LDS. Read by all of them, a wave that starts late found it cleared.
    __shared__ uint32_t s_nc;
    if (tid == 0) {
        const uint32_t n = cand_cnt[t];
        s_nc = n;
        cand_cnt[t] = 0u;
        if (dbg_stat) {
            atomicAdd(&dbg_stat[0], 1u);
            atomicAdd(&dbg_stat[4], min(n, static_cast<uint32_t>(MAX_CAND)));
            atomicMax(&dbg_stat[5], n);
        }
    }
    r3::lds_barrier();
    const uint32_t nc = s_nc;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 512) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    uint32_t thresh = 0u, need_ties = 0u;
    const bool fast_ok = (nc >= static_cast<uint32_t>(topk) && nc <= static_cast<uint32_t>(MAX_CAND) && n_words <= BITMASK_WORDS);
    if (fast_ok) {
        for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) atomicAdd(&s_hist[static_cast<uint32_t>(cand[i] >> 53)], 1u);
        r3::lds_barrier();
        find_bin_desc_par<512, 2048>(s_hist, s_w, tid, static_cast<uint32_t>(topk), s_m[0], s_m[1], s_m[2]);
        const uint32_t b0 = s_m[0], rem0 = s_m[1], cnt0 = s_m[2];
        uint32_t h_bt = 0u, h_rt = 0u, h_ct = 0u;
        const bool have_tgt = (t == T - 1 && nc >= static_cast<uint32_t>(TARGET_CAND));
        if (have_tgt) {
            find_bin_desc_par<512, 2048>(s_hist, s_w, tid, static_cast<uint32_t>(TARGET_CAND), s_m[4], s_m[5], s_m[6]);
            h_bt = s_m[4]; h_rt = s_m[5]; h_ct = s_m[6];
        }
        thresh = b0 << 21; need_ties = rem0;
        if (cnt0 > 1u) {
            for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
            if (tid == 0) { s_m[4] = 0xFFFFFFFFu; s_m[5] = 0u; }
            r3::lds_barrier();
            uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
            for (uint32_t i = tid; i < nc; i += 512) {
                const uint32_t k = static_cast<uint32_t>(cand[i] >> 32);
                if ((k >> 21) == b0) { atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u); if (k < lmin) lmin = k; if (k > lmax) lmax = k; }
            }
            if (lmin != 0xFFFFFFFFu) atomicMin(&s_m[4], lmin);
            if (lmax != 0u) atomicMax(&s_m[5], lmax);
            r3::lds_barrier();
            if (s_m[4] == s_m[5]) { thresh = s_m[4]; need_ties = rem0; }
            else {
                find_bin_desc_par<512, 2048>(s_hist, s_w, tid, rem0, s_m[0], s_m[1], s_m[2]);
                const uint32_t b1 = s_m[0], rem1 = s_m[1], cnt1 = s_m[2], pref1 = (b0 << 21) | (b1 << 10);
                if (cnt1 > 1u) {
                    for (int b = tid; b < 1024; b += 512) s_hist[b] = 0u;
                    r3::lds_barrier();
                    for (uint32_t i = tid; i < nc; i += 512) {
                        const uint32_t k = static_cast<uint32_t>(cand[i] >> 32);
                        if ((k >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                    r3::lds_barrier();
                    find_bin_desc_par<512, 1024>(s_hist, s_w, tid, rem1, s_m[0], s_m[1], s_m[2]);
                    thresh = pref1 | s_m[0]; need_ties = s_m[1];
                } else {
                    if (tid == 0) s_m[8] = pref1;
                    r3::lds_barrier();
                    for (uint32_t i = tid; i < nc; i += 512) { const uint32_t k = static_cast<uint32_t>(cand[i] >> 32); if ((k >> 10) == (pref1 >> 10)) s_m[8] = k; }
                    r3::lds_barrier();
                    thresh = s_m[8]; need_ties = 1u;
                }
            }
        } else {
            if (tid == 0) s_m[8] = thresh;
            r3::lds_barrier();
            for (uint32_t i = tid; i < nc; i += 512) { const uint32_t k = static_cast<uint32_t>(cand[i] >> 32); if ((k >> 21) == b0) s_m[8] = k; }
            r3::lds_barrier();
            thresh = s_m[8]; need_ties = 1u;
        }
        if (t == T - 1 && tid == 0) {
            const float sc = fmaxf(1e-6f, row_scale[t]);
            uint32_t ak;
            if (have_tgt) {
                const uint32_t below = (h_ct > h_rt) ? (h_ct - h_rt) : 0u;
                ak = (h_bt << 21) + static_cast<uint32_t>((static_cast<uint64_t>(below) << 21) / max(1u, h_ct));
            } else {
                const uint32_t cur = (hint_ptr->valid && isfinite(hint_ptr->r_hint)) ? ord_u32(hint_ptr->r_hint * sc) : thresh;
                ak = (cur > (1u << 20)) ? (cur - (1u << 20)) : 0u;
            }
            const uint32_t max_ak = (thresh > (1u << 17)) ? (thresh - (1u << 17)) : 0u;
            if (ak > max_ak) ak = max_ak;
            float af = ord_to_f32(ak);
            if (af > 0.0f) af *= 0.95f;
            if (isfinite(af)) { hint_ptr->r_hint = af / sc; hint_ptr->valid = 1u; hint_ptr->last_kv = static_cast<uint32_t>(kv_len); }
        }
        for (int w = tid; w < n_words; w += 512) s_bits[w] = 0u;
        if (tid == 0) s_m[9] = 0u;
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) {
            const uint64_t kv = cand[i];
            const uint32_t k = static_cast<uint32_t>(kv >> 32);
            if (k >= thresh) {
                const uint32_t j = static_cast<uint32_t>(kv);
                atomicOr(&s_bits[j >> 5], 1u << (j & 31));
                if (k == thresh) atomicAdd(&s_m[9], 1u);
            }
        }
        r3::lds_barrier();
        if (s_m[9] <= need_ties) { emit_bitmask_512(s_bits, n_words, topk, dst, s_w); return; }
        for (int w = tid; w < n_words; w += 512) s_bits[w] = 0u;
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) { const uint64_t kv = cand[i]; if (static_cast<uint32_t>(kv >> 32) == thresh) { const uint32_t j = static_cast<uint32_t>(kv); atomicOr(&s_bits[j >> 5], 1u << (j & 31)); } }
        r3::lds_barrier();
        const int wpt = (n_words + 511) >> 9, w0 = tid * wpt, w1 = min(n_words, w0 + wpt);
        uint32_t my_c = 0u;
        for (int w = w0; w < w1; ++w) my_c += static_cast<uint32_t>(__popc(s_bits[w]));
        const uint32_t wi = warp_inc_scan_u32(my_c, lane); if (lane == 31) s_w[warp] = wi; r3::lds_barrier();
        if (warp == 0) { uint32_t wv = (lane < 16) ? s_w[lane] : 0u; wv = warp_inc_scan_u32(wv, lane); if (lane < 16) s_w[lane] = wv; }
        r3::lds_barrier();
        uint32_t seen = ((warp > 0) ? s_w[warp - 1] : 0u) + wi - my_c;
        for (int w = w0; w < w1; ++w) {
            uint32_t m = s_bits[w]; const uint32_t c = static_cast<uint32_t>(__popc(m));
            if (seen >= need_ties) s_bits[w] = 0u;
            else if (seen + c > need_ties) { uint32_t keep = need_ties - seen, outm = 0u; while (keep--) { const uint32_t lsb = m & (0u - m); outm |= lsb; m ^= lsb; } s_bits[w] = outm; }
            seen += c;
        }
        r3::lds_barrier();
        for (uint32_t i = tid; i < nc; i += 512) { const uint64_t kv = cand[i]; if (static_cast<uint32_t>(kv >> 32) > thresh) { const uint32_t j = static_cast<uint32_t>(kv); atomicOr(&s_bits[j >> 5], 1u << (j & 31)); } }
        r3::lds_barrier();
        emit_bitmask_512(s_bits, n_words, topk, dst, s_w);
        return;
    }

    if (tid == 0 && dbg_stat) atomicAdd(&dbg_stat[(nc > static_cast<uint32_t>(MAX_CAND)) ? 3 : 1], 1u);
    const float* s_row = scores + static_cast<size_t>(t) * stride;
    const int n4 = kv_len >> 2;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);
    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    r3::lds_barrier();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 512) { const float4 v = r4[j4]; atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u); atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u); atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u); atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u); }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 512) atomicAdd(&s_hist[ord_u32(s_row[j]) >> 21], 1u);
    } else {
        for (int j = tid; j < kv_len; j += 512) atomicAdd(&s_hist[ord_u32(s_row[j]) >> 21], 1u);
    }
    r3::lds_barrier();
    find_bin_desc_par<512, 2048>(s_hist, s_w, tid, static_cast<uint32_t>(topk), s_m[0], s_m[1], s_m[2]);
    const uint32_t b0 = s_m[0], rem0 = s_m[1], cnt0 = s_m[2];
    uint32_t h_bt = 0u, h_rt = 0u, h_ct = 0u;
    if (t == T - 1) {
        const uint32_t want = min(static_cast<uint32_t>(kv_len), static_cast<uint32_t>(TARGET_CAND));
        find_bin_desc_par<512, 2048>(s_hist, s_w, tid, want, s_m[4], s_m[5], s_m[6]);
        h_bt = s_m[4]; h_rt = s_m[5]; h_ct = s_m[6];
    }
    thresh = b0 << 21; need_ties = rem0;
    if (cnt0 > 1u) {
        for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
        if (tid == 0) { s_m[3] = 0u; s_m[4] = 0xFFFFFFFFu; s_m[5] = 0u; }
        r3::lds_barrier();
        const bool cache_c = (cnt0 <= static_cast<uint32_t>(BITMASK_WORDS));
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto p1 = [&](float fv) {
            const uint32_t k = ord_u32(fv);
            if ((k >> 21) == b0) { atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u); if (k < lmin) lmin = k; if (k > lmax) lmax = k; if (cache_c) { const uint32_t ci = atomicAdd(&s_m[3], 1u); if (ci < static_cast<uint32_t>(BITMASK_WORDS)) s_bits[ci] = k; } }
        };
        if (aligned4) { const float4* r4 = reinterpret_cast<const float4*>(s_row); for (int j4 = tid; j4 < n4; j4 += 512) { const float4 v = r4[j4]; p1(v.x); p1(v.y); p1(v.z); p1(v.w); } for (int j = (n4 << 2) + tid; j < kv_len; j += 512) p1(s_row[j]); }
        else { for (int j = tid; j < kv_len; j += 512) p1(s_row[j]); }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_m[4], lmin); if (lmax != 0u) atomicMax(&s_m[5], lmax);
        r3::lds_barrier();
        if (s_m[4] == s_m[5]) { thresh = s_m[4]; need_ties = rem0; }
        else {
            find_bin_desc_par<512, 2048>(s_hist, s_w, tid, rem0, s_m[0], s_m[1], s_m[2]);
            const uint32_t b1 = s_m[0], rem1 = s_m[1], cnt1 = s_m[2], pref1 = (b0 << 21) | (b1 << 10);
            if (cnt1 > 1u) {
                for (int b = tid; b < 1024; b += 512) s_hist[b] = 0u;
                r3::lds_barrier();
                if (cache_c) { const uint32_t ncc = min(s_m[3], static_cast<uint32_t>(BITMASK_WORDS)); for (uint32_t ci = tid; ci < ncc; ci += 512) { const uint32_t k = s_bits[ci]; if ((k >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); } }
                else { for (int j = tid; j < kv_len; j += 512) { const uint32_t k = ord_u32(s_row[j]); if ((k >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); } }
                r3::lds_barrier();
                find_bin_desc_par<512, 1024>(s_hist, s_w, tid, rem1, s_m[0], s_m[1], s_m[2]);
                thresh = pref1 | s_m[0]; need_ties = s_m[1];
            } else {
                if (tid == 0) s_m[8] = pref1;
                r3::lds_barrier();
                if (cache_c) { const uint32_t ncc = min(s_m[3], static_cast<uint32_t>(BITMASK_WORDS)); for (uint32_t ci = tid; ci < ncc; ci += 512) { const uint32_t k = s_bits[ci]; if ((k >> 10) == (pref1 >> 10)) s_m[8] = k; } }
                else { for (int j = tid; j < kv_len; j += 512) { const uint32_t k = ord_u32(s_row[j]); if ((k >> 10) == (pref1 >> 10)) s_m[8] = k; } }
                r3::lds_barrier();
                thresh = s_m[8]; need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_m[8] = thresh;
        r3::lds_barrier();
        for (int j = tid; j < kv_len; j += 512) { const uint32_t k = ord_u32(s_row[j]); if ((k >> 21) == b0) s_m[8] = k; }
        r3::lds_barrier();
        thresh = s_m[8]; need_ties = 1u;
    }
    if (t == T - 1 && tid == 0) {
        const float sc = fmaxf(1e-6f, row_scale[t]);
        const uint32_t below = (h_ct > h_rt) ? (h_ct - h_rt) : 0u;
        uint32_t ak = (h_bt << 21) + static_cast<uint32_t>((static_cast<uint64_t>(below) << 21) / max(1u, h_ct));
        const uint32_t max_ak = (thresh > (1u << 17)) ? (thresh - (1u << 17)) : 0u;
        if (ak > max_ak) ak = max_ak;
        float af = ord_to_f32(ak);
        if (af > 0.0f) af *= 0.95f;
        if (isfinite(af)) { hint_ptr->r_hint = af / sc; hint_ptr->valid = 1u; hint_ptr->last_kv = static_cast<uint32_t>(kv_len); }
    }
    uint32_t cur_out = 0u, cur_ties = 0u;
    for (int base = 0; base < kv_len && cur_out < static_cast<uint32_t>(topk); base += 2048) {
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < kv_len) {
            const float4 v = *reinterpret_cast<const float4*>(s_row + j0);
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = static_cast<uint32_t>(k0 > thresh) | (static_cast<uint32_t>(k1 > thresh) << 1) | (static_cast<uint32_t>(k2 > thresh) << 2) | (static_cast<uint32_t>(k3 > thresh) << 3);
            eq_m = static_cast<uint32_t>(k0 == thresh) | (static_cast<uint32_t>(k1 == thresh) << 1) | (static_cast<uint32_t>(k2 == thresh) << 2) | (static_cast<uint32_t>(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (j0 + m < kv_len) { const uint32_t k = ord_u32(s_row[j0 + m]); if (k > thresh) gt_m |= (1u << m); else if (k == thresh) eq_m |= (1u << m); }
        }
        const uint32_t packed = (static_cast<uint32_t>(__popc(eq_m)) << 16) | static_cast<uint32_t>(__popc(gt_m));
        const uint32_t wi = warp_inc_scan_u32(packed, lane); if (lane == 31) s_w[warp] = wi; r3::lds_barrier();
        if (warp == 0) { uint32_t wv = (lane < 16) ? s_w[lane] : 0u; wv = warp_inc_scan_u32(wv, lane); if (lane < 16) s_w[lane] = wv; }
        r3::lds_barrier();
        const uint32_t tot_p = s_w[15], exc = ((warp > 0) ? s_w[warp - 1] : 0u) + wi - packed;
        const uint32_t gtb = exc & 0xFFFFu, eqb = exc >> 16;
        const uint32_t rem_t = (cur_ties < need_ties) ? (need_ties - cur_ties) : 0u;
        uint32_t op = cur_out + gtb + min(eqb, rem_t), ec = eqb;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const bool ig = (gt_m & (1u << m)) != 0u, ie = (eq_m & (1u << m)) != 0u;
            const bool tk = ig || (ie && ec < rem_t);
            if (ie) ++ec;
            if (tk) { if (op < static_cast<uint32_t>(topk)) dst[op] = j0 + m; ++op; }
        }
        cur_out += (tot_p & 0xFFFFu) + min(tot_p >> 16, rem_t);
        cur_ties += tot_p >> 16;
        r3::lds_barrier();  // the next turn writes s_w again
    }
#else
    (void)scores; (void)stride; (void)cand_kv; (void)cand_cnt; (void)row_scale; (void)dbg_stat;
    (void)hint_ptr; (void)topk_out; (void)pos_start; (void)T;
#endif
}

// ============================================================================
// 5. Conditional GPU-side exact BF16 fallback (early-exit ~1.5 us when miss_any == 0)
// ============================================================================
__global__ void __launch_bounds__(256) k_r3_dsa_fb_scores(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache, float* __restrict__ scores,
    const uint32_t* __restrict__ miss_flag,
    int8_t* __restrict__ ikc_i8, __half2* __restrict__ ikc_meta, const uint32_t* __restrict__ i8_state,
    int pos_start, int T, int stride, float w_scale) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const bool do_i8 = (i8_state != nullptr && i8_state[1] != 0u);
    const bool do_fb = (miss_flag[8] != 0u);
    if (!do_i8 && !do_fb) return;
    const int tid = threadIdx.x, hw = tid >> 4, slane = tid & 15;
    const int max_kv = pos_start + T;
    if (do_i8) {
        const int j_beg_i8 = static_cast<int>(i8_state[2]);
        const int warp = tid >> 5, lane = tid & 31;
        const int step = static_cast<int>(gridDim.x) * 8;
        for (int j = j_beg_i8 + static_cast<int>(blockIdx.x) * 8 + warp; j < max_kv; j += step) {
            uint32_t packed; __half2 meta;
            quant_key_p128_warp(idx_k_cache, j, lane, packed, meta);
            reinterpret_cast<uint32_t*>(ikc_i8 + static_cast<int64_t>(j) * 128)[lane] = packed;
            if (lane == 0) ikc_meta[j] = meta;
        }
    }
    if (!do_fb) return;
    const int keys_per_wg = ((max_kv + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x) + 15) & ~15;
    const int j_beg = static_cast<int>(blockIdx.x) * keys_per_wg;
    const int j_end = min(max_kv, j_beg + keys_per_wg);

    __shared__ float4 s_q[4][16][2];
    __shared__ float s_w[4];

    for (int t = 0; t < T; ++t) {
        if (miss_flag[t] == 0u) continue;
        const __nv_bfloat16* q_tok = q_idx + static_cast<int64_t>(t) * 4 * 128;
        if (tid < 64) {
            const uint4 qb = *reinterpret_cast<const uint4*>(q_tok + static_cast<int64_t>(tid >> 4) * 128 + (tid & 15) * 8);
            const float2 a = bf162_f32x2(qb.x), b = bf162_f32x2(qb.y), c = bf162_f32x2(qb.z), d = bf162_f32x2(qb.w);
            s_q[tid >> 4][tid & 15][0] = make_float4(a.x, a.y, b.x, b.y);
            s_q[tid >> 4][tid & 15][1] = make_float4(c.x, c.y, d.x, d.y);
        }
        if (tid < 4) s_w[tid] = __bfloat162float(w_idx[static_cast<int64_t>(t) * 4 + tid]) * w_scale;
        r3::lds_barrier();
        float4 q0[4], q1[4]; float wr[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) { q0[h] = s_q[h][slane][0]; q1[h] = s_q[h][slane][1]; wr[h] = s_w[h]; }
        const int q_pos = pos_start + t;
        float* s_dst = scores + static_cast<int64_t>(t) * stride;
        for (int j = j_beg + hw; j < j_end; j += 16) {
            if (j > q_pos) break;
            const u32x4 kb = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(idx_k_cache + static_cast<int64_t>(j) * 128) + slane);
            const float2 k01 = bf162_f32x2(kb.x), k23 = bf162_f32x2(kb.y);
            const float2 k45 = bf162_f32x2(kb.z), k67 = bf162_f32x2(kb.w);
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = q0[h].x * k01.x + q0[h].y * k01.y + q0[h].z * k23.x + q0[h].w * k23.y
                          + q1[h].x * k45.x + q1[h].y * k45.y + q1[h].z * k67.x + q1[h].w * k67.y;
                dot = hwsum_hi2lo(dot);
                if (slane == 0) total = fmaf(wr[h], fmaxf(0.0f, dot), total);
            }
            if (slane == 0) s_dst[j] = total;
        }
        r3::lds_barrier();
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores; (void)miss_flag;
    (void)ikc_i8; (void)ikc_meta; (void)i8_state; (void)pos_start; (void)T; (void)stride; (void)w_scale;
#endif
}

__global__ void __launch_bounds__(512) k_r3_dsa_fb_topk(
    const float* __restrict__ scores, int stride,
    const float* __restrict__ row_scale, uint32_t* __restrict__ miss_flag,
    uint32_t* __restrict__ i8_state, DsaHint* __restrict__ hint_ptr,
    int32_t* __restrict__ topk_out, int pos_start, int T) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = static_cast<int>(blockIdx.x);
    if (i8_state && t == 0 && threadIdx.x == 0) i8_state[1] = 0u;
    if (miss_flag[t] == 0u) return;
    constexpr int topk = DSA_TOPK_FIXED;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + static_cast<size_t>(t) * topk;
    const float* s_row = scores + static_cast<size_t>(t) * stride;
    const int n4 = kv_len >> 2;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cache[4096];
    __shared__ uint32_t s_w[32], s_m[12];  // [0..2], [4..6] bins; [8] the key looked for; [9], [10] counters: a word that a phase clears is never one that the phase before still reads

    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    r3::lds_barrier();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 512) {
            const float4 v = r4[j4];
            atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 512) atomicAdd(&s_hist[ord_u32(s_row[j]) >> 21], 1u);
    } else {
        for (int j = tid; j < kv_len; j += 512) atomicAdd(&s_hist[ord_u32(s_row[j]) >> 21], 1u);
    }
    r3::lds_barrier();
    find_bin_desc_par<512, 2048>(s_hist, s_w, tid, static_cast<uint32_t>(topk), s_m[0], s_m[1], s_m[2]);
    const uint32_t b0 = s_m[0], rem0 = s_m[1], cnt0 = s_m[2];

    uint32_t h_bt = 0u, h_rt = 0u, h_ct = 0u;
    if (t == T - 1) {
        const uint32_t want = min(static_cast<uint32_t>(kv_len), static_cast<uint32_t>(TARGET_CAND));
        find_bin_desc_par<512, 2048>(s_hist, s_w, tid, want, s_m[4], s_m[5], s_m[6]);
        h_bt = s_m[4]; h_rt = s_m[5]; h_ct = s_m[6];
    }

    uint32_t thresh = b0 << 21, need_ties = rem0;
    if (cnt0 > 1u) {
        for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
        if (tid == 0) { s_m[3] = 0u; s_m[4] = 0xFFFFFFFFu; s_m[5] = 0u; }
        r3::lds_barrier();
        const bool cache_c = (cnt0 <= 4096u);
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto p1 = [&](float fv) {
            const uint32_t k = ord_u32(fv);
            if ((k >> 21) == b0) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_c) { const uint32_t ci = atomicAdd(&s_m[3], 1u); if (ci < 4096u) s_cache[ci] = k; }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 512) { const float4 v = r4[j4]; p1(v.x); p1(v.y); p1(v.z); p1(v.w); }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 512) p1(s_row[j]);
        } else {
            for (int j = tid; j < kv_len; j += 512) p1(s_row[j]);
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_m[4], lmin);
        if (lmax != 0u) atomicMax(&s_m[5], lmax);
        r3::lds_barrier();
        if (s_m[4] == s_m[5]) { thresh = s_m[4]; need_ties = rem0; }
        else {
            find_bin_desc_par<512, 2048>(s_hist, s_w, tid, rem0, s_m[0], s_m[1], s_m[2]);
            const uint32_t b1 = s_m[0], rem1 = s_m[1], cnt1 = s_m[2], pref1 = (b0 << 21) | (b1 << 10);
            if (cnt1 > 1u) {
                for (int b = tid; b < 1024; b += 512) s_hist[b] = 0u;
                r3::lds_barrier();
                if (cache_c) {
                    const uint32_t ncc = min(s_m[3], 4096u);
                    for (uint32_t ci = tid; ci < ncc; ci += 512) { const uint32_t k = s_cache[ci]; if ((k >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); }
                } else if (aligned4) {
                    const float4* r4 = reinterpret_cast<const float4*>(s_row);
                    for (int j4 = tid; j4 < n4; j4 += 512) {
                        const float4 v = r4[j4];
                        const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
                        if ((k0 >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k0 & 0x3FFu], 1u);
                        if ((k1 >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k1 & 0x3FFu], 1u);
                        if ((k2 >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k2 & 0x3FFu], 1u);
                        if ((k3 >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k3 & 0x3FFu], 1u);
                    }
                    for (int j = (n4 << 2) + tid; j < kv_len; j += 512) { const uint32_t k = ord_u32(s_row[j]); if ((k >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); }
                } else {
                    for (int j = tid; j < kv_len; j += 512) { const uint32_t k = ord_u32(s_row[j]); if ((k >> 10) == (pref1 >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); }
                }
                r3::lds_barrier();
                find_bin_desc_par<512, 1024>(s_hist, s_w, tid, rem1, s_m[0], s_m[1], s_m[2]);
                thresh = pref1 | s_m[0]; need_ties = s_m[1];
            } else {
                if (tid == 0) s_m[8] = pref1;
                r3::lds_barrier();
                if (cache_c) {
                    const uint32_t ncc = min(s_m[3], 4096u);
                    for (uint32_t ci = tid; ci < ncc; ci += 512) { const uint32_t k = s_cache[ci]; if ((k >> 10) == (pref1 >> 10)) s_m[8] = k; }
                } else {
                    for (int j = tid; j < kv_len; j += 512) { const uint32_t k = ord_u32(s_row[j]); if ((k >> 10) == (pref1 >> 10)) s_m[8] = k; }
                }
                r3::lds_barrier();
                thresh = s_m[8]; need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_m[8] = thresh;
        r3::lds_barrier();
        for (int j = tid; j < kv_len; j += 512) { const uint32_t k = ord_u32(s_row[j]); if ((k >> 21) == b0) s_m[8] = k; }
        r3::lds_barrier();
        thresh = s_m[8]; need_ties = 1u;
    }

    if (t == T - 1 && tid == 0) {
        const float sc = fmaxf(1e-6f, row_scale[t]);
        const uint32_t below = (h_ct > h_rt) ? (h_ct - h_rt) : 0u;
        uint32_t ak = (h_bt << 21) + static_cast<uint32_t>((static_cast<uint64_t>(below) << 21) / max(1u, h_ct));
        const uint32_t max_ak = (thresh > (1u << 17)) ? (thresh - (1u << 17)) : 0u;
        if (ak > max_ak) ak = max_ak;
        float af = ord_to_f32(ak);
        if (af > 0.0f) af *= 0.95f;
        if (isfinite(af)) { hint_ptr->r_hint = af / sc; hint_ptr->valid = 1u; hint_ptr->last_kv = static_cast<uint32_t>(kv_len); }
    }

    uint32_t cur_out = 0u, cur_ties = 0u;
    for (int base = 0; base < kv_len && cur_out < static_cast<uint32_t>(topk); base += 2048) {
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < kv_len) {
            const float4 v = *reinterpret_cast<const float4*>(s_row + j0);
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = static_cast<uint32_t>(k0 > thresh) | (static_cast<uint32_t>(k1 > thresh) << 1)
                 | (static_cast<uint32_t>(k2 > thresh) << 2) | (static_cast<uint32_t>(k3 > thresh) << 3);
            eq_m = static_cast<uint32_t>(k0 == thresh) | (static_cast<uint32_t>(k1 == thresh) << 1)
                 | (static_cast<uint32_t>(k2 == thresh) << 2) | (static_cast<uint32_t>(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (j0 + m < kv_len) {
                const uint32_t k = ord_u32(s_row[j0 + m]);
                if (k > thresh) gt_m |= (1u << m);
                else if (k == thresh) eq_m |= (1u << m);
            }
        }
        const uint32_t packed = (static_cast<uint32_t>(__popc(eq_m)) << 16) | static_cast<uint32_t>(__popc(gt_m));
        const uint32_t wi = warp_inc_scan_u32(packed, lane);
        if (lane == 31) s_w[warp] = wi;
        r3::lds_barrier();
        if (warp == 0) { uint32_t wv = (lane < 16) ? s_w[lane] : 0u; wv = warp_inc_scan_u32(wv, lane); if (lane < 16) s_w[lane] = wv; }
        r3::lds_barrier();
        const uint32_t tot_p = s_w[15], exc = ((warp > 0) ? s_w[warp - 1] : 0u) + wi - packed;
        const uint32_t gtb = exc & 0xFFFFu, eqb = exc >> 16;
        const uint32_t rem_t = (cur_ties < need_ties) ? (need_ties - cur_ties) : 0u;
        uint32_t op = cur_out + gtb + min(eqb, rem_t), ec = eqb;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const bool ig = (gt_m & (1u << m)) != 0u, ie = (eq_m & (1u << m)) != 0u;
            const bool tk = ig || (ie && ec < rem_t);
            if (ie) ++ec;
            if (tk) { if (op < static_cast<uint32_t>(topk)) dst[op] = j0 + m; ++op; }
        }
        cur_out += (tot_p & 0xFFFFu) + min(tot_p >> 16, rem_t);
        cur_ties += tot_p >> 16;
        r3::lds_barrier();  // the next turn writes s_w again
    }
    if (tid == 0) miss_flag[t] = 0u;
#else
    (void)scores; (void)stride; (void)row_scale; (void)miss_flag; (void)i8_state; (void)hint_ptr;
    (void)topk_out; (void)pos_start; (void)T;
#endif
}

// ============================================================================
// Host dispatchers
// ============================================================================
template <int CODE, bool WITH_Q>
static void dispatch_dsa_in_code(
    const __nv_bfloat16* x, const int8_t* xq, const float* xsc,
    const uint8_t* wq_raw, const __nv_bfloat16* wk, const __nv_bfloat16* wv,
    const __nv_bfloat16* idx_wk, const __nv_bfloat16* kn_w, const __nv_bfloat16* kn_b,
    const __nv_bfloat16* idx_wp, const __nv_bfloat16* qn_w, const __nv_bfloat16* qn_b,
    const __nv_bfloat16* idx_wq_b,
    __nv_bfloat16* dsa_q, __nv_bfloat16* kc, __nv_bfloat16* vc,
    __nv_bfloat16* d_idx_k, __nv_bfloat16* ikc,
    __nv_bfloat16* idx_w, __nv_bfloat16* idx_q, uint32_t* ik_done,
    int p0, int kv_p0, int M, int K, float eps, cudaStream_t st) {
    constexpr int G = 32 + (WITH_Q ? 128 + 1 : 0) + 64 + 64 + 1024;
    if (M == 1)      k_r3_dsa_in<CODE, 1, true,  WITH_Q, 2, 4><<<G, 128, 0, st>>>(x, xq, xsc, wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ik_done, p0, kv_p0, M, K, eps);
    else if (M == 2) k_r3_dsa_in<CODE, 2, true,  WITH_Q, 2, 4><<<G, 128, 0, st>>>(x, xq, xsc, wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ik_done, p0, kv_p0, M, K, eps);
    else if (M == 3) k_r3_dsa_in<CODE, 3, true,  WITH_Q, 2, 2><<<G, 128, 0, st>>>(x, xq, xsc, wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ik_done, p0, kv_p0, M, K, eps);
    else if (M == 4) k_r3_dsa_in<CODE, 4, true,  WITH_Q, 2, 2><<<G, 128, 0, st>>>(x, xq, xsc, wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ik_done, p0, kv_p0, M, K, eps);
    else {
        auto rows = [&](auto m) { k_r3_dsa_in<CODE, decltype(m)::value, true, WITH_Q, 1, 2><<<G, 128, 0, st>>>(x, xq, xsc, wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ik_done, p0, kv_p0, M, K, eps); };
        if (M == 5)      rows(std::integral_constant<int, 5>{});
        else if (M == 6) rows(std::integral_constant<int, 6>{});
        else if (M == 7) rows(std::integral_constant<int, 7>{});
        else             rows(std::integral_constant<int, 8>{});
    }
}

static bool launch_dsa_in(
    const __nv_bfloat16* x, int wq_code, const uint8_t* wq_raw,
    const __nv_bfloat16* wk, const __nv_bfloat16* wv,
    const __nv_bfloat16* idx_wk, const __nv_bfloat16* kn_w, const __nv_bfloat16* kn_b,
    const __nv_bfloat16* idx_wp, const __nv_bfloat16* qn_w, const __nv_bfloat16* qn_b,
    const __nv_bfloat16* idx_wq_b,
    __nv_bfloat16* dsa_q, __nv_bfloat16* kc, __nv_bfloat16* vc,
    __nv_bfloat16* d_idx_k, __nv_bfloat16* ikc,
    __nv_bfloat16* idx_w, __nv_bfloat16* idx_q,
    int p0, int kv_p0, int M, int K, int n_q, int n_kv, int idx_heads, int idx_hd,
    float eps, bool with_q, cudaStream_t st) {
    if (!dsa_in_on() || M < 1 || M > 8 || p0 < 0 || kv_p0 < 0 || (K & 511) != 0 || K <= 0 || K > 12288 ||
        n_q != 4096 || n_kv != 256 || idx_heads != 4 || idx_hd != 128 || !wq_raw || !r3::may_launch()) {
        return false;
    }
    const bool supported_code = (wq_code == DC_Q8_0 || wq_code == DC_Q4_K || wq_code == DC_IQ4_XS || wq_code == DC_IQ3_S);
    if (!supported_code) return false;
    DsaSlot* ds = dsa_slot_for(st);
    r3dec::ActSlot* asl = r3dec::act_slot_for(st);
    if (!ds || !asl) return false;

    int buf = r3dec::act_hit_consume(asl, x, M, K, false, 0.0f);
    if (buf < 0) {
        buf = 0;
        const int nsb = K >> 8;
        r3dec::k_r3_quant_x<false><<<(M * nsb + 7) / 8, 256, 0, st>>>(x, M, K, 0.0f, asl->xq[0], asl->xsc[0]);
    }
    auto go = [&](auto qtag) {
        constexpr bool WQ = decltype(qtag)::value;
        switch (wq_code) {
            case DC_Q8_0:   dispatch_dsa_in_code<DC_Q8_0,   WQ>(x, asl->xq[buf], asl->xsc[buf], wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ds->ik_done, p0, kv_p0, M, K, eps, st); break;
            case DC_Q4_K:   dispatch_dsa_in_code<DC_Q4_K,   WQ>(x, asl->xq[buf], asl->xsc[buf], wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ds->ik_done, p0, kv_p0, M, K, eps, st); break;
            case DC_IQ4_XS: dispatch_dsa_in_code<DC_IQ4_XS, WQ>(x, asl->xq[buf], asl->xsc[buf], wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ds->ik_done, p0, kv_p0, M, K, eps, st); break;
            case DC_IQ3_S:  dispatch_dsa_in_code<DC_IQ3_S,  WQ>(x, asl->xq[buf], asl->xsc[buf], wq_raw, wk, wv, idx_wk, kn_w, kn_b, idx_wp, qn_w, qn_b, idx_wq_b, dsa_q, kc, vc, d_idx_k, ikc, idx_w, idx_q, ds->ik_done, p0, kv_p0, M, K, eps, st); break;
            default: break;
        }
    };
    if (with_q) go(std::true_type{});
    else        go(std::false_type{});
    return r3::launched("DSA in+q fused (RDNA3)");
}

static bool launch_dsa_score_topk(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
    float* scores, size_t scores_elems, int32_t* topk_out,
    int pos_start, int T, int idx_heads, int idx_hd, int topk, cudaStream_t st) {
    if (!dsa_idx_on() || T < 1 || T > 8 || pos_start < 0 || idx_heads != 4 || idx_hd != 128 ||
        topk != DSA_TOPK_FIXED || !scores || !topk_out || !r3::may_launch()) {
        return false;
    }
    const int max_kv = pos_start + T;
    if (max_kv > 4194304) return false;
    int stride = (max_kv + 3) & ~3;
    if (static_cast<size_t>(T) * static_cast<size_t>(stride) > scores_elems) stride = max_kv;
    if (static_cast<size_t>(T) * static_cast<size_t>(stride) > scores_elems) return false;

    DsaSlot* ds = dsa_slot_for(st);
    if (!ds) return false;

    const int lidx = layer_slot_idx(ds, idx_k_cache);
    DsaHint* hint = ds->hints + lidx;
    const float w_scale = 1.0f / sqrtf(static_cast<float>(idx_heads * idx_hd));
    const int G_valu = std::min(192, std::max(1, (max_kv + 127) / 128));
    const int n_tiles = (max_kv + 15) >> 4;
    const int G_wmma = std::min(384, std::max(1, (n_tiles + 3) >> 2));
    uint32_t* dbg = dsa_stat_on() ? ds->dbg_stat : nullptr;

    ShadowI8* sh = (T <= 4) ? find_shadow_i8(ds, lidx, max_kv) : nullptr;
    if (ds->dirty && cudaMemsetAsync(ds->cand_cnt, 0, 32u, st) != cudaSuccess) return false;
    ds->dirty = true;
    if (!sh && max_kv <= 49152) {
        // Fast 2-launch single-read path below 49K for ALL T=1..8:
        // reads idx_k_cache ONCE, writes L2-resident scores -> 4-barrier bitmask + integrated fallback (zero extra launches under ~sx!).
        if (T == 1)      k_scan_bf16_valu_reg<1, true,  true,  4, true><<<G_valu, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, stride, ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        else if (T == 2) k_scan_bf16_valu_reg<2, true,  true,  4, true><<<G_valu, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, stride, ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        else if (T <= 4) k_scan_bf16_valu_reg<4, false, false, 4, true><<<G_valu, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, stride, ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        else             k_scan_bf16_valu_reg<8, false, false, 4, true><<<G_valu, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, stride, ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        if (!r3::launched("DSA 2-launch score+filter (RDNA3)")) return false;
        k_r3_dsa_topk_short2<<<T, 512, 0, st>>>(scores, stride, ds->cand_kv, ds->cand_cnt, ds->row_scale, dbg, hint, topk_out, pos_start, T);
        ds->dirty = !r3::launched("DSA 2-launch bitmask topk (RDNA3)");
        return !ds->dirty;
    }

    bool need_recomp = false;
    bool check_proof = false;

    if (sh) {
        // self-verifying INT8 shadow copy + 2-plane Q INT8 WMMA + rigorous bound (rare rebuild fused into the fallback)
        k_i8_sync_check<<<1, 256, 0, st>>>(idx_k_cache, sh->i8, sh->meta, sh->state, dbg, pos_start, T);
        if (T <= 2) k_scan_i8_p128_pipe<2, 4><<<G_wmma, 128, 0, st>>>(q_idx, w_idx, sh->i8, sh->meta, sh->state, ds->cand_idx, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        else        k_scan_i8_p128_pipe<4, 4><<<G_wmma, 128, 0, st>>>(q_idx, w_idx, sh->i8, sh->meta, sh->state, ds->cand_idx, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        need_recomp = true;
        check_proof = true;
    } else if (T <= 2) {
        // T=1..2 (>40K): exact BF16 VALU, no score written to the memory of the card, Q in registers: nothing to compute again
        if (T == 1) k_scan_bf16_valu_reg<1, true, true, 4, false><<<G_valu, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, stride, ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        else        k_scan_bf16_valu_reg<2, true, true, 4, false><<<G_valu, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, stride, ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
    } else {
        // T=3..8 (>40K): software-pipelined BF16 WMMA, one read, with a bound on ||k||_inf
        if (T <= 4) k_scan_bf16_wmma_pipe<4, 4><<<G_wmma, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, ds->cand_idx, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        else        k_scan_bf16_wmma_pipe<8, 4><<<G_wmma, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, ds->cand_idx, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, hint, pos_start, T, w_scale);
        need_recomp = true;
        check_proof = true;
    }
    if (!r3::launched("DSA single-read scan (RDNA3)")) return false;

    if (need_recomp) {
        const unsigned G_recomp = (T <= 1) ? 96u : ((T == 2) ? 48u : 24u);
        k_recompute_exact<<<dim3(G_recomp, static_cast<unsigned>(T)), 256, 0, st>>>(q_idx, w_idx, idx_k_cache, ds->cand_idx, ds->cand_cnt, ds->cand_kv, w_scale);
    }
    if (check_proof) {
        k_cand_topk_fast<true><<<T, 512, 0, st>>>(ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, dbg, hint, topk_out, pos_start, T);
    } else {
        k_cand_topk_fast<false><<<T, 512, 0, st>>>(ds->cand_kv, ds->cand_cnt, ds->row_scale, ds->row_cut, ds->miss_flag, dbg, hint, topk_out, pos_start, T);
    }
    // Conditional GPU-side exact BF16 fallback (early-exit when miss_any == 0; also handles rare INT8 rebuild in same pass!)
    const int G_fb = std::min(96, G_valu);
    k_r3_dsa_fb_scores<<<G_fb, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, ds->miss_flag,
                                             sh ? sh->i8 : nullptr, sh ? sh->meta : nullptr, sh ? sh->state : nullptr,
                                             pos_start, T, stride, w_scale);
    k_r3_dsa_fb_topk<<<T, 512, 0, st>>>(scores, stride, ds->row_scale, ds->miss_flag,
                                        sh ? sh->state : nullptr, hint, topk_out, pos_start, T);
    ds->dirty = !r3::launched("DSA exact topk+fallback (RDNA3)");
    return !ds->dirty;
}

// Before a window of at most 4 rows is launched: room in the INT8 copies of all the layers for max_kv positions.
static void reserve_shadow_i8(const __nv_bfloat16* const* keys, int n, int max_kv, cudaStream_t st) {
    if (dsa_i8_mode() == 0 || dsa_dec_mode() == 0) return;
    DsaSlot* ds = dsa_slot_for(st);
    for (int i = 0; ds && i < n; ++i) (void)ensure_shadow_i8(ds, layer_slot_idx(ds, keys[i]), max_kv, st);
}

}  // namespace r3dsadec
}  // namespace ncx
#endif  // STRATA_USE_HIP
