// ncx_r3_decode.cuh - Bit-exact RDNA3 (gfx11, wave32) decode trunk, router, routed-expert, and GDP kernels (T = 1..8).
// Included by ncx_kernels.cu on HIP after ncx_hip_trunk.cuh, ncx_hip_iq.cuh, and ncx_gdp_prefill.cuh (inside namespace ncx).
//
// Switches (default 1 on gfx11 via r3_env(), 0 = shipped kernel; NCX_R3=0 disables all):
//   NCX_R3_TRUNK    : 0-LDS NT pre-quantized IQ/Q4_K/Q8_0 GEMV, g_in6, fused wide_read+q32, fused epq (sh_w1/d_w1), fused wide_write (wo/d_w2)
//   NCX_R3_ROUTER   : NT BF16 GEMV, fused gate+down, 1-barrier DPP top-k, fused combine+norm, fused up+wide_write
//   NCX_R3_XDEC     : NT single-pair IQ routed experts (w1 with parallel epilogue + 0-LDS w2)
//   NCX_R3_GDP_DEC  : 512-thread DPP fused GDP recurrence (T=1 g_fused + 1-launch T=2..8 g_ver_ro) with fused q32 epilogue for wo
//   NCX_R3_OUT      : in a window launched ahead, the output matrix of a mixer (T = 1..4) is launched beside its recurrence and waits for its values (ncx_r3_wait.cuh)
#pragma once
#if defined(STRATA_USE_HIP)

#include <cfloat>
#include <type_traits>
#include "ncx_r3_common.cuh"
#include "ncx_r3_wait.cuh"

namespace ncx {
namespace r3dec {

using u32x2    = unsigned __attribute__((ext_vector_type(2)));
using u32x4    = unsigned __attribute__((ext_vector_type(4)));
using u32x2_a2 = unsigned __attribute__((ext_vector_type(2), aligned(2)));

// ---- Wave32 low-level helpers (gfx11) ----
__device__ __forceinline__ float wsum_lo2hi(float v) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
#else
    return hipiq::wsum32(v);
#endif
}

__device__ __forceinline__ float wsum_hi2lo(float v) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ float2 bf162_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t f32x2_bf162(float a, float b) {
    __nv_bfloat16 ba = __float2bfloat16_rn(a), bb = __float2bfloat16_rn(b);
    uint16_t ra, rb;
    __builtin_memcpy(&ra, &ba, 2);
    __builtin_memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

__device__ __forceinline__ float act_relu2_fast(float x, float cs) {
    if (x <= 0.0f) return 0.0f;
    return act_relu2(x, cs);
}

__device__ __forceinline__ float d_sig(float x) { return 1.0f / (1.0f + expf(-x)); }

template <bool NT>
__device__ __forceinline__ uint8_t ld_u8(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return __ldg(p);
}
template <bool NT>
__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p));
    else return __ldg(reinterpret_cast<const uint16_t*>(p));
}
template <bool NT>
__device__ __forceinline__ uint64_t ld_u64(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
    else return *reinterpret_cast<const uint64_t*>(p);
}
template <bool NT>
__device__ __forceinline__ u32x2 ld_u32x2(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    else return *reinterpret_cast<const u32x2*>(p);
}
template <bool NT>
__device__ __forceinline__ u32x2_a2 ld_u32x2_a2(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(reinterpret_cast<const u32x2_a2*>(p));
    else return *reinterpret_cast<const u32x2_a2*>(p);
}
template <bool NT>
__device__ __forceinline__ u32x4 ld_u32x4(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    else return *reinterpret_cast<const u32x4*>(p);
}

// 16 bytes past the cache of the card (Infinity Cache): the recurrent states are read once per window, the cache is kept for what is read again (ncx_r3_draft.hpp)
typedef float f32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float4 past_load4(const float4* p) {
    const f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(p));
    return make_float4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ void past_store4(float4* p, const float4& v) { __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4*>(p)); }

// Memory of the card behind an address the compiler takes as it is, in scalar registers. What is read there needs one 32-bit offset for all the rows; left alone, the compiler makes a
// 64-bit sum per row and block, a sixth of the instructions of these kernels and a quarter of their registers.
using r3::CardBytes;
__device__ __forceinline__ CardBytes own(const void* p) {
    uint64_t v = reinterpret_cast<uint64_t>(p);
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+s"(v));
#endif
    return reinterpret_cast<CardBytes>(v);
}
__device__ __forceinline__ uint32_t as_is(uint32_t v) {  // an offset in a vector register, made in this turn of the loop: not turned into a 64-bit pointer that grows from turn to turn
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(v));
#endif
    return v;
}
__device__ __forceinline__ int of_wave(int v) {  // the same value in every lane: the addresses made of it stay in scalar registers
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v)));
#else
    return v;
#endif
}
// The quantized rows of a window: [m][K] bytes, and a scale for 32 of them. KC: K when the kernel is made for one width (0: any); a load reaches 4095 bytes past its address, so
// one base then serves several rows.
template <int M, int KC = 0>
struct XRows {
    static constexpr int QN = KC == 0 ? 1 : 1 + (4095 - 768) / KC, SN = KC == 0 ? 1 : 1 + (4095 - 128) / (KC / 8);  // rows per base
    CardBytes q[(M + QN - 1) / QN], s[(M + SN - 1) / SN];
    __device__ __forceinline__ XRows(const int8_t* xq, const float* xsc, int K) {
        #pragma unroll
        for (int b = 0; b * QN < M; ++b) q[b] = own(xq + static_cast<size_t>(b * QN) * K);
        #pragma unroll
        for (int b = 0; b * SN < M; ++b) s[b] = own(xsc + static_cast<size_t>(b * SN) * (K >> 5));
    }
    // To be called once per turn of the loop: the compiler would otherwise move (base + constant) out of it, two scalar registers per row and block
    __device__ __forceinline__ XRows here() const {
        XRows t = *this;
        #pragma unroll
        for (int b = 0; b * QN < M; ++b) t.q[b] = own((const void*)t.q[b]);
        #pragma unroll
        for (int b = 0; b * SN < M; ++b) t.s[b] = own((const void*)t.s[b]);
        return t;
    }
    // 8 bytes at q_at and the scale at s_at (offsets in bytes, the same for every row), u blocks of 256 further
    __device__ __forceinline__ void at(int m, uint32_t q_at, uint32_t s_at, int u, int2& x, float& scale) const {
        const u32x2 v = *reinterpret_cast<const NCX_CARD_MEM u32x2*>(q[m / QN] + q_at + (m % QN * KC + u * 256));
        x = make_int2(static_cast<int>(v.x), static_cast<int>(v.y));
        scale = *reinterpret_cast<const NCX_CARD_MEM float*>(s[m / SN] + s_at + (m % SN * (KC / 8) + u * 32));
    }
};
template <int M>
struct XFull {  // the same rows before they are quantized, [m][K] bf16
    CardBytes x[M];
    __device__ __forceinline__ XFull(const __nv_bfloat16* p, int K) {
        #pragma unroll
        for (int m = 0; m < M; ++m) x[m] = own(p + static_cast<size_t>(m) * K);
    }
    template <typename T = u32x2>
    __device__ __forceinline__ T at(int m, uint32_t off, int further = 0) const { return *reinterpret_cast<const NCX_CARD_MEM T*>(x[m] + off + further); }
};

// A place in the weights: a row (scalar registers), how far this turn of the loop is in it (vector register), a constant that becomes part of the instruction. The middle one is there even when
// every lane reads the same bytes: with an address all in scalar registers the compiler reads the headers of the blocks through the small scalar cache, which has few misses on their way at a time.
struct Weight {
    CardBytes row;
    uint32_t at;
    int k;
};
__device__ __forceinline__ Weight place(const Weight& w, int lane_part, int k) { return Weight{w.row, w.at + static_cast<uint32_t>(lane_part), w.k + k}; }
__device__ __forceinline__ const uint8_t* place(const uint8_t* p, int lane_part, int k) { return p + lane_part + k; }
template <typename T>
__device__ __forceinline__ T ld_far(const Weight& w) { return __builtin_nontemporal_load(reinterpret_cast<const NCX_CARD_MEM T*>(w.row + w.at + w.k)); }
template <bool NT> __device__ __forceinline__ uint8_t  ld_u8(const Weight& w)       { return ld_far<uint8_t>(w); }
template <bool NT> __device__ __forceinline__ uint16_t ld_u16(const Weight& w)      { return ld_far<uint16_t>(w); }
template <bool NT> __device__ __forceinline__ uint64_t ld_u64(const Weight& w)      { return ld_far<uint64_t>(w); }
template <bool NT> __device__ __forceinline__ u32x2    ld_u32x2(const Weight& w)    { return ld_far<u32x2>(w); }
template <bool NT> __device__ __forceinline__ u32x2_a2 ld_u32x2_a2(const Weight& w) { return ld_far<u32x2_a2>(w); }
template <bool NT> __device__ __forceinline__ u32x4    ld_u32x4(const Weight& w)    { return ld_far<u32x4>(w); }
template <bool NT> __device__ __forceinline__ uint32_t ld_u32_a1(const Weight& w)   { return ld_far<hipiq::u32_a1>(w); }
template <bool NT> __device__ __forceinline__ uint32_t ld_u32_a1(const uint8_t* p)  { return hipiq::rd32_a2<NT>(p); }
__device__ __forceinline__ const uint8_t* plain(const Weight& w) { return (const uint8_t*)(w.row + w.at + w.k); }
__device__ __forceinline__ const uint8_t* plain(const uint8_t* p) { return p; }

// ---- Bit-exact RDNA3 NT decoder for all GGUF IQ* / Q4_K / Q8_0 / R4 codes ----
template <int CODE, bool NT = true, typename P>
__device__ __forceinline__ void dec8_r3(P sb, int lane, int& w0, int& w1, float& wsc, float& wmin) {  // sb: const uint8_t* or Weight
    const int ib = lane >> 2;
    const int l  = lane & 3;
    wmin = 0.0f;
    if constexpr (CODE == DC_Q4_K) {
        const u32x4 hdr = ld_u32x4<NT>(sb);
        const float d = iq_fp16(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const float dmin = iq_fp16(static_cast<uint16_t>(hdr.x >> 16));
        // 6 bits each. The first four: the low bits of a byte of y (z); the last four: bits 4 and 5 are the high bits of that byte, the four others are in w. What depends on the lane is ready before the loop.
        const int j = 8 * (ib & 3), high = ib < 4 ? j : j + 2, rest = ib < 4 ? 0 : 4;
        const uint32_t mask = ib < 4 ? 63u : 48u;
        const uint32_t sc = ((hdr.y >> high) & mask) | hipiq::bits(hdr.w, j, rest);
        const uint32_t mn = ((hdr.z >> high) & mask) | hipiq::bits(hdr.w, j + 4, rest);
        wsc = d * static_cast<float>(sc);
        wmin = dmin * static_cast<float>(mn);
        const u32x2 r = ld_u32x2<NT>(place(sb, ((ib >> 1) << 5) + l * 8, 16));
        const uint32_t sh = (ib & 1) ? 4u : 0u;
        w0 = static_cast<int>((r.x >> sh) & 0x0F0F0F0Fu);
        w1 = static_cast<int>((r.y >> sh) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == DC_IQ4_XS) {
        const uint64_t hdr = ld_u64<NT>(sb);
        const float d = iq_fp16(static_cast<uint16_t>(hdr & 0xFFFFu));
        const uint32_t sch = static_cast<uint32_t>((hdr >> 16) & 0xFFFFu);
        const uint32_t scl4 = static_cast<uint32_t>(hdr >> 32);
        const int ls = static_cast<int>(((scl4 >> (4 * ib)) & 0xFu) | (((sch >> (2 * ib)) & 3u) << 4));
        wsc = d * static_cast<float>(ls - 32);
        const u32x2 r = ld_u32x2<NT>(place(sb, ib * 16 + (l & 1) * 8, 8));
        const bool hi = (l >= 2);
        w0 = hipiq::iq4nl_unpack4(r.x, hi);
        w1 = hipiq::iq4nl_unpack4(r.y, hi);
    } else if constexpr (CODE == DC_Q8_0) {
        const u32x2_a2 v = ld_u32x2_a2<NT>(place(sb, ib * 34 + l * 8, 2));
        w0 = static_cast<int>(v.x);
        w1 = static_cast<int>(v.y);
        wsc = iq_fp16(ld_u16<NT>(place(sb, ib * 34, 0)));
    } else if constexpr (CODE == DC_IQ3_S) {
        const float d = iq_fp16(ld_u16<NT>(sb));
        const uint32_t sc4 = ld_u32_a1<NT>(place(sb, 0, 106));
        const uint32_t hb_lo = ld_u32_a1<NT>(place(sb, 0, 66));
        const uint32_t hb_hi = ld_u32_a1<NT>(place(sb, 0, 70));
        const uint32_t hb = hipiq::bits(ib < 4 ? hb_lo : hb_hi, 8 * (ib & 3), 8);
        wsc = d * static_cast<float>(1u + 2u * hipiq::bits(sc4, 4 * ib, 4));
        const uint32_t ix = ld_u16<NT>(place(sb, lane * 2, 2));
        const uint32_t i0 = (ix & 0xFFu) | ((hb << (8 - 2 * l)) & 256u);
        const uint32_t i1 = (ix >> 8)    | ((hb << (7 - 2 * l)) & 256u);
        const uint8_t sgn = ld_u8<NT>(place(sb, lane, 74));
        w0 = hipiq::sign_negate4(iqtab::iq3s_grid[i0], sgn & 0xFu);
        w1 = hipiq::sign_negate4(iqtab::iq3s_grid[i1], sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const float d = iq_fp16(ld_u16<NT>(sb));
        const uint32_t aux = ld_u32_a1<NT>(place(sb, ib * 4, 66));
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t sgn = hipiq::signs_with_parity(hipiq::bits(aux, 7 * l, 7));
        const uint32_t ix = ld_u16<NT>(place(sb, lane * 2, 2));
        w0 = hipiq::sign_negate4(iqtab::iq3xxs_grid[ix & 0xFFu], sgn);
        w1 = hipiq::sign_negate4(iqtab::iq3xxs_grid[ix >> 8], hipiq::bits(sgn, 4, 4));
    } else if constexpr (CODE == DC_IQ2_S) {
        const float d = iq_fp16(ld_u16<NT>(sb));
        const uint32_t sc_lo = ld_u32_a1<NT>(place(sb, 0, 74));
        const uint32_t sc_hi = ld_u32_a1<NT>(place(sb, 0, 78));
        wsc = d * (0.5f + static_cast<float>(hipiq::bits(ib < 4 ? sc_lo : sc_hi, 8 * (ib & 3) + (l & 2) * 2, 4))) * 0.25f;
        const uint32_t qh_lo = ld_u32_a1<NT>(place(sb, 0, 66));
        const uint32_t qh_hi = ld_u32_a1<NT>(place(sb, 0, 70));
        const uint32_t qhb = hipiq::bits(ib < 4 ? qh_lo : qh_hi, 8 * (ib & 3), 8);
        const uint32_t idx = static_cast<uint32_t>(ld_u8<NT>(place(sb, lane, 2))) | ((qhb << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = iqtab::iq2s_grid[idx];
        const uint8_t sgn = ld_u8<NT>(place(sb, lane, 34));
        w0 = hipiq::sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = hipiq::sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_XXS) {
        const float d = iq_fp16(ld_u16<NT>(sb));
        const uint32_t aux = ld_u32_a1<NT>(place(sb, ib * 8, 6));
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint64_t gval = iqtab::iq2xxs_grid[ld_u8<NT>(place(sb, ib * 8 + l, 2))];
        const uint32_t sgn = hipiq::signs_with_parity(hipiq::bits(aux, 7 * l, 7));
        w0 = hipiq::sign_negate4(static_cast<uint32_t>(gval), sgn);
        w1 = hipiq::sign_negate4(static_cast<uint32_t>(gval >> 32), hipiq::bits(sgn, 4, 4));
    } else {
        hipiq::dec8_i8<CODE, NT>(plain(sb), lane, w0, w1, wsc, wmin);
    }
}

// The product every matrix kernel of the trunk makes: RW rows of the matrix (addresses rp, the same in every lane of the wave) against M rows of inputs, 8 columns of each block of 256 per lane.
// U blocks at a time, always added in the order of the columns: how many waves, rows or blocks at once never changes a bit of the sums.
template <int CODE, int U, int RW, int M, int KC>
__device__ __forceinline__ void add_blocks(const uint8_t* const (&rp)[RW], const XRows<M, KC>& xr, int rows, int sb, int lane, float (&acc)[RW][M]) {
    constexpr int SBB = hipiq::iq_sb_bytes<CODE>();
    const XRows<M, KC> xh = xr.here();
    int w0[U][RW], w1[U][RW];
    float ws[U][RW], wm[U][RW];
    const uint32_t q_at = as_is(static_cast<uint32_t>(sb * 256 + lane * 8)), s_at = as_is(static_cast<uint32_t>(sb * 32 + (lane & 28))), w_at = as_is(static_cast<uint32_t>(sb * SBB));
    CardBytes row[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) row[r] = own(rp[r]);
    #pragma unroll
    for (int u = 0; u < U; ++u)
        #pragma unroll
        for (int r = 0; r < RW; ++r) dec8_r3<CODE, true>(Weight{row[r], w_at, u * SBB}, lane, w0[u][r], w1[u][r], ws[u][r], wm[u][r]);
    #pragma unroll
    for (int u = 0; u < U; ++u)
        #pragma unroll
        for (int m = 0; m < M; ++m)
            if (m < rows) {
                int2 q;
                float xs;
                xh.at(m, q_at, s_at, u, q, xs);
                float fsa = 0.0f;
                if constexpr (CODE == DC_Q4_K) fsa = static_cast<float>(__dp4a(0x01010101, q.y, __dp4a(0x01010101, q.x, 0)));
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int isum = __dp4a(w1[u][r], q.y, __dp4a(w0[u][r], q.x, 0));
                    if constexpr (CODE == DC_Q4_K) acc[r][m] += xs * (ws[u][r] * static_cast<float>(isum) - wm[u][r] * fsa);
                    else acc[r][m] += (ws[u][r] * xs) * static_cast<float>(isum);
                }
            }
}
template <int CODE, int U, int RW, int M, int KC>
__device__ __forceinline__ void add_product(const uint8_t* const (&rp)[RW], const XRows<M, KC>& xr, int rows, int nsb, int lane, float (&acc)[RW][M]) {
    int sb = 0;
    #pragma unroll 1
    for (; sb + U <= nsb; sb += U) add_blocks<CODE, U>(rp, xr, rows, sb, lane, acc);
    if constexpr (U > 1 && (KC == 0 || (KC >> 8) % U != 0)) {
        #pragma unroll 1
        for (; sb < nsb; ++sb) add_blocks<CODE, 1>(rp, xr, rows, sb, lane, acc);
    }
}

// ============================================================================
// Per-stream double-buffered pre-quantized activation cache (zero LDS / zero barriers in trunk GEMVs)
// buf 0: written by wide_read_rmsnorm_q32, gdp_fused_q32, or k_r3_quant_x
// buf 1 (or 1 - src_buf): written by k_r3_gemv_iq_epq (deterministic for graph capture/replay!)
// ============================================================================
struct ActSlot {
    cudaStream_t st = nullptr;
    int8_t* xq[2] = {nullptr, nullptr};   // 2 x [8, 12288] int8
    float* xsc[2] = {nullptr, nullptr};   // 2 x [8, 384] float
    const void* tag_ptr = nullptr;
    int tag_M = 0, tag_K = 0, tag_buf = 0;
    bool tag_act = false;
    float tag_cs = 0.0f;
};
constexpr int MAX_ACT_SLOTS = 4;
static ActSlot g_act_slots[MAX_ACT_SLOTS];
static int g_act_n = 0;

static ActSlot* act_slot_for(cudaStream_t st) {
    for (int i = 0; i < g_act_n; ++i)
        if (g_act_slots[i].st == st) return &g_act_slots[i];
    if (g_act_n >= MAX_ACT_SLOTS) return nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
    ActSlot& s = g_act_slots[g_act_n];
    for (int b = 0; b < 2; ++b) {
        if (cudaMalloc(&s.xq[b], 8u * 12288u) != cudaSuccess || cudaMalloc(&s.xsc[b], 8u * 384u * sizeof(float)) != cudaSuccess) {
            for (int j = 0; j <= b; ++j) {
                if (s.xq[j])  { (void)cudaFree(s.xq[j]);  s.xq[j] = nullptr; }
                if (s.xsc[j]) { (void)cudaFree(s.xsc[j]); s.xsc[j] = nullptr; }
            }
            (void)cudaGetLastError();
            return nullptr;
        }
    }
    s.st = st;
    ++g_act_n;
    return &s;
}

struct ZSlot;
static ZSlot* z_slot_for(cudaStream_t st);
static void init_slots(cudaStream_t st0, cudaStream_t st1) {
    if (!r3::card_ok()) return;
    (void)act_slot_for(st0);
    (void)z_slot_for(st0);
    if (st1 && st1 != st0) { (void)act_slot_for(st1); (void)z_slot_for(st1); }
}

static int act_hit_consume(ActSlot* s, const void* x, int M, int K, bool act, float cs) {
    if (!s || !s->tag_ptr) return -1;
    const bool hit = (s->tag_ptr == x && s->tag_M == M && s->tag_K == K && s->tag_act == act && (!act || s->tag_cs == cs));
    const int buf = s->tag_buf;
    s->tag_ptr = nullptr;  // one-shot consumption: never stale
    return hit ? buf : -1;
}

static void act_set_tag(ActSlot* s, const void* x, int M, int K, bool act, float cs, int buf) {
    if (!s) return;
    s->tag_ptr = x; s->tag_M = M; s->tag_K = K; s->tag_act = act; s->tag_cs = cs; s->tag_buf = buf;
}

static void act_invalidate_if(cudaStream_t st, const void* ptr) {
    for (int i = 0; i < g_act_n; ++i)
        if (g_act_slots[i].st == st && g_act_slots[i].tag_ptr == ptr) g_act_slots[i].tag_ptr = nullptr;
}

// ---- Standalone fast activation quantizer (fallback when producer did not emit q32) ----
template <bool ACT>
__global__ void __launch_bounds__(256) k_r3_quant_x(
    const __nv_bfloat16* __restrict__ x, int M, int K, float cs,
    int8_t* __restrict__ xq, float* __restrict__ xsc) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int nsb = K >> 8;
    const int job = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (job >= M * nsb) return;
    const int lane = threadIdx.x & 31;
    const int m = job / nsb, sbi = job - m * nsb;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + sbi * 256 + lane * 8);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float f0 = __uint_as_float((w[k] & 0xFFFFu) << 16);
        float f1 = __uint_as_float(w[k] & 0xFFFF0000u);
        if constexpr (ACT) { f0 = act_relu2_fast(f0, cs); f1 = act_relu2_fast(f1, cs); }
        v[2 * k]     = f0;
        v[2 * k + 1] = f1;
    }
    int2 q2; float sc;
    hipiq::quant8_sub32(v, q2, sc);
    reinterpret_cast<int2*>(xq)[static_cast<size_t>(m) * (K >> 3) + sbi * 32 + lane] = q2;
    if ((lane & 3) == 0) xsc[static_cast<size_t>(m) * (K >> 5) + sbi * 8 + (lane >> 2)] = sc;
#endif
}

// ============================================================================
// 1. Fused wide_read_rmsnorm (+ optional exact sub32 int8 quant into ActSlot)
//    Bit-identical to k_wide_read_rmsnorm_v4 + quant8_sub32!
// ============================================================================
template <int K4, bool EMIT_Q32>
__global__ void __launch_bounds__(256) k_r3_wide_read_rmsnorm(
    const float* __restrict__ streams, const float* __restrict__ rp,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
    int8_t* __restrict__ xq, float* __restrict__ xsc, int H, float eps, bool prebaked) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = blockIdx.x, tid = threadIdx.x, H4 = H >> 2;
    __shared__ float s_warp[8];
    const float f0 = prebaked ? rp[0] : d_sig(rp[0]);
    const float f1 = prebaked ? rp[1] : d_sig(rp[1]);
    const float f2 = prebaked ? rp[2] : d_sig(rp[2]);
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2 wreg[K4];
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        wreg[k] = (i < H4) ? nw4[i] : make_uint2(0u, 0u);
    }
    const float4* st0 = reinterpret_cast<const float4*>(streams + static_cast<int64_t>(t) * 3 * H);
    const float4* st1 = st0 + H4, *st2 = st1 + H4;
    float4 xr[K4];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            const float4 a = st0[i], b = st1[i], c = st2[i];
            float4 m;
            m.x = __bfloat162float(__float2bfloat16_rn(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2))));
            m.y = __bfloat162float(__float2bfloat16_rn(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2))));
            m.z = __bfloat162float(__float2bfloat16_rn(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2))));
            m.w = __bfloat162float(__float2bfloat16_rn(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2))));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }
    sumsq = wsum_hi2lo(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = wsum_hi2lo(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / static_cast<float>(H) + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    uint2* out4 = reinterpret_cast<uint2*>(out + static_cast<int64_t>(t) * H);
    uint32_t* xq4 = EMIT_Q32 ? reinterpret_cast<uint32_t*>(xq + static_cast<int64_t>(t) * H) : nullptr;
    float* xsc_row = EMIT_Q32 ? (xsc + static_cast<int64_t>(t) * (H >> 5)) : nullptr;
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            const float2 w01 = bf162_f32x2(wreg[k].x), w23 = bf162_f32x2(wreg[k].y);
            const float4 m = xr[k];
            uint2 ob;
            ob.x = f32x2_bf162(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = f32x2_bf162(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if constexpr (EMIT_Q32) {
                const float2 y01 = bf162_f32x2(ob.x), y23 = bf162_f32x2(ob.y);
                float mx = fmaxf(fmaxf(fabsf(y01.x), fabsf(y01.y)), fmaxf(fabsf(y23.x), fabsf(y23.y)));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
                const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(y01.x * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(y01.y * inv)));
                const int q2 = max(-127, min(127, __float2int_rn(y23.x * inv)));
                const int q3 = max(-127, min(127, __float2int_rn(y23.y * inv)));
                xq4[i] = static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                         (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
                if ((i & 7) == 0) xsc_row[i >> 3] = sc;
            }
        }
    }
#endif
}

// ============================================================================
// 1b. The residual from one layer to the next in ONE launch (windows launched ahead, ncx_r3_ahead.hpp): waits for the routed output of the layer before, which another
//     queue computes, writes it with the shared one, then reads for the router and for the mixer. The sums of k_wide_write_v4 and of k_r3_wide_read_rmsnorm, in their order.
// ============================================================================
struct StepRead {
    const float* rp = nullptr;               // weights of the three streams
    const __nv_bfloat16* w = nullptr;        // of the norm
    __nv_bfloat16* out = nullptr;            // nullptr: no read
};
struct StepSync {
    __nv_bfloat16* empty[3] = {};            // outputs of the layer that comes next: emptied (r3wait::EMPTY) for the step that will wait for them
    uint32_t *stop = nullptr;
    uint32_t* start = nullptr;               // one word per row, set to `tag` once the row is done (nullptr: nobody waits)
    uint32_t tag = 0, limit_ms = 0;
    __nv_bfloat16* fused = nullptr;          // what the input matrices of the mixer write: emptied for the recurrence
    int n_fused = 0;                         // values of a row
    int8_t* xq = nullptr;                    // the quantized inputs of a matrix that waits for them (k_r3_out), n_xq per row, and their scales: emptied for it
    float* xsc = nullptr;
    int n_xq = 0;
};
constexpr int OUT_K = 1536, OUT_WAVES = 4, OUT_RW = 4;  // columns of that matrix; waves per group and rows per wave of k_r3_out

// Everything but u0 and u1 is read first: once their last value is there, no other trip to the memory is left before the results.
template <bool WRITE, bool TWO>
__global__ void __launch_bounds__(256) k_r3_wide_step(
    float* __restrict__ streams,
    const __nv_bfloat16* u0, const __nv_bfloat16* u1, const float* __restrict__ wp, const float* __restrict__ rp, float mf,
    StepRead ra, StepRead rb, int8_t* __restrict__ xq, float* __restrict__ xsc,
    int H, float eps, bool prebaked, StepSync sy) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int K4 = 3, NR = TWO ? 2 : 1;  // H <= 3072
    const int t = blockIdx.x, tid = threadIdx.x, H4 = H >> 2, lane = tid & 31, wid = tid >> 5;
    __shared__ float s_sum[NR][8];
    const StepRead rd[2] = {ra, rb};
    if (sy.fused) {
        r3wait::u32v4* const e = reinterpret_cast<r3wait::u32v4*>(sy.fused + static_cast<int64_t>(t) * sy.n_fused);
        for (int i = tid; i < sy.n_fused >> 3; i += 256) e[i] = r3wait::u32v4{r3wait::EMPTY, r3wait::EMPTY, r3wait::EMPTY, r3wait::EMPTY};
    }
    float wf[3] = {0.0f, 0.0f, 0.0f}, rf[3] = {1.0f, 1.0f, 1.0f};
    if constexpr (WRITE) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            wf[r] = prebaked ? wp[r] : (2.0f * d_sig(wp[r]));
            rf[r] = prebaked ? rp[r] : (1.0f - mf + mf * d_sig(rp[r]));
        }
    }
    float f[NR][3];
    #pragma unroll
    for (int q = 0; q < NR; ++q)
        #pragma unroll
        for (int r = 0; r < 3; ++r) f[q][r] = prebaked ? rd[q].rp[r] : d_sig(rd[q].rp[r]);
    float4* const st0 = reinterpret_cast<float4*>(streams + static_cast<int64_t>(t) * 3 * H) + tid;
    float4 *const st1 = st0 + H4, *const st2 = st1 + H4;
    float4 sa[K4], sb[K4], sc[K4];
    uint2 nw[NR][K4];
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int at = tid + k * 256 < H4 ? k * 256 : 0;
        sa[k] = st0[at]; sb[k] = st1[at]; sc[k] = st2[at];
        #pragma unroll
        for (int q = 0; q < NR; ++q) nw[q][k] = reinterpret_cast<const uint2*>(rd[q].w)[tid + at];
    }
    uint2 up[2][K4];
    if constexpr (WRITE) {  // launched beside the kernels that write u0 and u1, or before the other queue is done with them
        const uint2 *const p0 = reinterpret_cast<const uint2*>(u0) + static_cast<int64_t>(t) * H4 + tid, *const p1 = reinterpret_cast<const uint2*>(u1) + static_cast<int64_t>(t) * H4 + tid;
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int at = tid + k * 256 < H4 ? k * 256 : 0;
            up[0][k] = p0[at];
            up[1][k] = u1 ? p1[at] : make_uint2(0u, 0u);
        }
        for (r3wait::Patience wait(sy.stop, sy.limit_ms, r3wait::WHO_STEP);;) {
            bool miss[2][K4], any = false;
            #pragma unroll
            for (int k = 0; k < K4; ++k) {
                miss[0][k] = r3wait::any_lane(r3wait::half_empty(up[0][k].x) || r3wait::half_empty(up[0][k].y));
                miss[1][k] = r3wait::any_lane(r3wait::half_empty(up[1][k].x) || r3wait::half_empty(up[1][k].y));
                any = any || miss[0][k] || miss[1][k];
            }
            if (!any || wait.over()) break;
            #pragma unroll
            for (int k = 0; k < K4; ++k) {
                const int at = tid + k * 256 < H4 ? k * 256 : 0;
                if (miss[0][k]) up[0][k] = r3wait::fresh64(p0 + at);
                if (miss[1][k]) up[1][k] = r3wait::fresh64(p1 + at);
            }
        }
    }
    __asm__ volatile("" ::: "memory");  // u0 and u1 are read before they are emptied. Plain stores: a volatile one waits for the memory to answer before the next
    #pragma unroll
    for (int q = 0; q < 3; ++q)
        if (sy.empty[q])
            #pragma unroll
            for (int k = 0; k < K4; ++k)
                if (tid + k * 256 < H4) reinterpret_cast<uint64_t*>(sy.empty[q])[static_cast<int64_t>(t) * H4 + tid + k * 256] = ~static_cast<uint64_t>(0);


    float4 xr[NR][K4];
    float sumsq[NR];
    #pragma unroll
    for (int q = 0; q < NR; ++q) sumsq[q] = 0.0f;
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        if (tid + k * 256 < H4) {
            float4 a = sa[k], b = sb[k], c = sc[k];
            if constexpr (WRITE) {
                const uint2 ub = up[0][k];
                float2 u01 = bf162_f32x2(ub.x), u23 = bf162_f32x2(ub.y);
                if (u1) {
                    const uint2 eb = up[1][k];
                    const float2 e01 = bf162_f32x2(eb.x), e23 = bf162_f32x2(eb.y);
                    u01.x += e01.x; u01.y += e01.y; u23.x += e23.x; u23.y += e23.y;
                }
                a.x = fmaf(a.x, rf[0], wf[0] * u01.x); a.y = fmaf(a.y, rf[0], wf[0] * u01.y); a.z = fmaf(a.z, rf[0], wf[0] * u23.x); a.w = fmaf(a.w, rf[0], wf[0] * u23.y);
                b.x = fmaf(b.x, rf[1], wf[1] * u01.x); b.y = fmaf(b.y, rf[1], wf[1] * u01.y); b.z = fmaf(b.z, rf[1], wf[1] * u23.x); b.w = fmaf(b.w, rf[1], wf[1] * u23.y);
                c.x = fmaf(c.x, rf[2], wf[2] * u01.x); c.y = fmaf(c.y, rf[2], wf[2] * u01.y); c.z = fmaf(c.z, rf[2], wf[2] * u23.x); c.w = fmaf(c.w, rf[2], wf[2] * u23.y);
                st0[k * 256] = a; st1[k * 256] = b; st2[k * 256] = c;
            }
            #pragma unroll
            for (int q = 0; q < NR; ++q) {
                float4 m;
                m.x = __bfloat162float(__float2bfloat16_rn(fmaf(a.x, f[q][0], fmaf(b.x, f[q][1], c.x * f[q][2]))));
                m.y = __bfloat162float(__float2bfloat16_rn(fmaf(a.y, f[q][0], fmaf(b.y, f[q][1], c.y * f[q][2]))));
                m.z = __bfloat162float(__float2bfloat16_rn(fmaf(a.z, f[q][0], fmaf(b.z, f[q][1], c.z * f[q][2]))));
                m.w = __bfloat162float(__float2bfloat16_rn(fmaf(a.w, f[q][0], fmaf(b.w, f[q][1], c.w * f[q][2]))));
                xr[q][k] = m;
                sumsq[q] = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq[q]))));
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
        const float s = wsum_hi2lo(sumsq[q]);
        if (lane == 0) s_sum[q][wid] = s;
    }
    r3::lds_barrier();
    if (sy.xq && tid < sy.n_xq >> 4) {  // behind the barrier: the whole row is there, so nobody reads this buffer any more (a wave alone knows of its own values only)
        reinterpret_cast<r3wait::u32v4*>(sy.xq + static_cast<int64_t>(t) * sy.n_xq)[tid] = r3wait::u32v4{r3wait::EMPTY8, r3wait::EMPTY8, r3wait::EMPTY8, r3wait::EMPTY8};
        if (tid < sy.n_xq >> 7) reinterpret_cast<r3wait::u32v4*>(sy.xsc + static_cast<int64_t>(t) * (sy.n_xq >> 5))[tid] = r3wait::u32v4{r3wait::EMPTY, r3wait::EMPTY, r3wait::EMPTY, r3wait::EMPTY};
    }
    float inv[NR];
    #pragma unroll
    for (int q = 0; q < NR; ++q) {  // every wave adds the eight sums up: no second barrier
        const float total = wsum_hi2lo((lane < 8) ? s_sum[q][lane] : 0.0f);
        float h = static_cast<float>(H);
        __asm__ volatile("" : "+v"(h));  // two divisions: with one divisor the compiler multiplies by its inverse, which rounds in another way than k_r3_wide_read_rmsnorm
        inv[q] = rsqrtf(total / h + eps);
    }
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
        const float inv_rms = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(inv[q])));
        uint2* out4 = reinterpret_cast<uint2*>(rd[q].out + static_cast<int64_t>(t) * H);
        const bool quant = q == NR - 1 && xq != nullptr;  // the read of the mixer (or the last one) goes to a quantized matrix
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const uint2 wr = nw[q][k];
                const float2 w01 = bf162_f32x2(wr.x), w23 = bf162_f32x2(wr.y);
                const float4 m = xr[q][k];
                uint2 ob;
                ob.x = f32x2_bf162(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
                ob.y = f32x2_bf162(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
                out4[i] = ob;
                if (quant) {
                    const float2 y01 = bf162_f32x2(ob.x), y23 = bf162_f32x2(ob.y);
                    float mx = fmaxf(fmaxf(fabsf(y01.x), fabsf(y01.y)), fmaxf(fabsf(y23.x), fabsf(y23.y)));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                    const float scq = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
                    const float iq = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                    const int q0 = max(-127, min(127, __float2int_rn(y01.x * iq)));
                    const int q1 = max(-127, min(127, __float2int_rn(y01.y * iq)));
                    const int q2 = max(-127, min(127, __float2int_rn(y23.x * iq)));
                    const int q3 = max(-127, min(127, __float2int_rn(y23.y * iq)));
                    reinterpret_cast<uint32_t*>(xq + static_cast<int64_t>(t) * H)[i] = static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                                                                      (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
                    if ((i & 7) == 0) (xsc + static_cast<int64_t>(t) * (H >> 5))[i >> 3] = scq;
                }
            }
        }
    }
    if (sy.start) {
        __threadfence_system();  // the stores of this wave are done
        r3::lds_barrier();
        if (tid == 0) r3wait::put(sy.start[t], sy.tag);
    }
#endif
}

// ============================================================================
// 2. 0-LDS NT Pre-Quantized IQ / Q4_K / Q8_0 Trunk GEMV (+ optional wide_write epilogue)
// ============================================================================
template <int CODE, int M_MAX, bool M_EXACT, int RW, int THREADS, int U, bool WIDE_WRITE, typename OutT>
__global__ void __launch_bounds__(THREADS) k_r3_gemv_iq(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y,
    float* __restrict__ streams, const __nv_bfloat16* __restrict__ extra,
    const float* __restrict__ wp, const float* __restrict__ rp, float max_forget, bool prebaked) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int SBB = hipiq::iq_sb_bytes<CODE>();
    constexpr int WP = THREADS / 32;
    const int warp = of_wave(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * WP + warp) * RW;
    if (row0 >= N) return;
    const int nsb = K >> 8;
    const XRows<M_MAX> xr(xq, xsc, K);

    const uint8_t* rptr[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) rptr[r] = raw + static_cast<size_t>(min(row0 + r, N - 1)) * static_cast<size_t>(nsb) * SBB;

    float acc[RW][M_MAX];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) acc[r][m] = 0.0f;

    add_product<CODE, U>(rptr, xr, M_EXACT ? M_MAX : M, nsb, lane, acc);

    float w0f = 0.f, w1f = 0.f, w2f = 0.f, r0f = 0.f, r1f = 0.f, r2f = 0.f;
    if constexpr (WIDE_WRITE) {
        w0f = prebaked ? wp[0] : (2.0f * d_sig(wp[0]));
        w1f = prebaked ? wp[1] : (2.0f * d_sig(wp[1]));
        w2f = prebaked ? wp[2] : (2.0f * d_sig(wp[2]));
        r0f = prebaked ? rp[0] : (1.0f - max_forget + max_forget * d_sig(rp[0]));
        r1f = prebaked ? rp[1] : (1.0f - max_forget + max_forget * d_sig(rp[1]));
        r2f = prebaked ? rp[2] : (1.0f - max_forget + max_forget * d_sig(rp[2]));
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (M_EXACT || m < M) {
                    const float v = wsum_lo2hi(acc[r][m]);
                    if (lane == 0) {
                        if constexpr (WIDE_WRITE) {
                            const __nv_bfloat16 bv = __float2bfloat16_rn(v);
                            if (y) y[static_cast<size_t>(m) * N + row] = bv;
                            float u = __bfloat162float(bv);
                            if (extra) u += __bfloat162float(extra[static_cast<size_t>(m) * N + row]);
                            float* stp = streams + static_cast<size_t>(m) * 3 * N + row;
                            stp[0]     = fmaf(stp[0],     r0f, w0f * u);
                            stp[N]     = fmaf(stp[N],     r1f, w1f * u);
                            stp[2 * N] = fmaf(stp[2 * N], r2f, w2f * u);
                        } else {
                            y[static_cast<size_t>(m) * N + row] = cvt_out<OutT>(v);
                        }
                    }
                }
            }
        }
    }
#endif
}

// ============================================================================
// 2b. The output matrix of the recurrence, loaded ahead (windows launched ahead, ncx_r3_ahead.hpp): launched long before its inputs are there, it reads and decodes its weights
//     into registers, then waits for the quantized inputs value by value. Behind the recurrence there is one trip to the memory and the sums left. The sums of k_r3_gemv_iq.
// ============================================================================
template <int CODE, int M>
__global__ void __launch_bounds__(OUT_WAVES * 32) k_r3_out(const uint8_t* __restrict__ raw, const int8_t* xq, const float* xsc, int N, __nv_bfloat16* __restrict__ y, R3Beside by) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int RW = OUT_RW, NSB = OUT_K / 256, SBB = hipiq::iq_sb_bytes<CODE>(), NV = OUT_K / 16, NS = OUT_K / 128;  // pieces of 16 bytes: values, scales
    alignas(16) __shared__ uint8_t s_in[M][(NV + NS) * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * OUT_WAVES + warp) * RW;
    const uint8_t* const base = raw + static_cast<size_t>(row0) * static_cast<size_t>(NSB * SBB);
    int w0[RW][NSB], w1[RW][NSB];
    float ws[RW][NSB], wm[RW][NSB];
    #pragma unroll
    for (int r = 0; r < RW; r += 2) {  // two rows are in registers before the next two are asked for: the raw bytes of all would take too many
        #pragma unroll
        for (int q = r; q < r + 2; ++q)
            #pragma unroll
            for (int s = 0; s < NSB; ++s) dec8_r3<CODE, true>(base + static_cast<size_t>(q * NSB + s) * SBB, lane, w0[q][s], w1[q][s], ws[q][s], wm[q][s]);
        #pragma unroll
        for (int q = r; q < r + 2; ++q)
            #pragma unroll
            for (int s = 0; s < NSB; ++s) {
                __asm__ volatile("" : "+v"(w0[q][s]), "+v"(w1[q][s]), "+v"(ws[q][s]));
                if constexpr (CODE == DC_Q4_K) __asm__ volatile("" : "+v"(wm[q][s]));
            }
    }
    const int p = min(tid, NV + NS - 1);
    const uint32_t hole = p < NV ? r3wait::EMPTY8 : r3wait::EMPTY;
    const void* at[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) at[m] = p < NV ? static_cast<const void*>(xq + m * OUT_K + p * 16) : static_cast<const void*>(xsc + m * (OUT_K / 32) + (p - NV) * 4);
    // Round 0 does the sums on what is there and gives nothing: it brings the code behind the wait into the cache of the unit.
    #pragma unroll 1
    for (int round = 0; round < 2; ++round) {
        if (round == 1) {
            // One wave looks, with scalar loads, at the scales of the last row (never negative, once there). All the waves looking at their own values kept a few channels of the cache busy for all.
            if (warp == 0)
                for (r3wait::Patience wait(by.stop, by.limit_ms, r3wait::WHO_OUT);;) {
                    if (r3wait::signs48(xsc + (M - 1) * (OUT_K / 32)) == 0u || wait.over()) break;
                    r3wait::nap();
                }
            __syncthreads();
            r3wait::u32v4 in[M];
            r3wait::again128s<M>(at, in);
            for (r3wait::Patience wait(by.stop, by.limit_ms, r3wait::WHO_OUT);;) {
                bool miss = false;
                #pragma unroll
                for (int m = 0; m < M; ++m) miss = miss || in[m].x == hole || in[m].y == hole || in[m].z == hole || in[m].w == hole;
                if (!r3wait::any_lane(miss) || wait.over()) break;
                if (miss) r3wait::again128s<M>(at, in);
            }
            if (tid < NV + NS)
                #pragma unroll
                for (int m = 0; m < M; ++m) *reinterpret_cast<r3wait::u32v4*>(&s_in[m][p * 16]) = in[m];
        }
        r3::lds_barrier();
        #pragma unroll 1
        for (int m = 0; m < M; ++m) {  // one copy of the code for all the rows: what is behind a wait comes from the memory the first time
            float acc[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
            #pragma unroll
            for (int s = 0; s < NSB; ++s) {
                const int2 q = *reinterpret_cast<const int2*>(&s_in[m][s * 256 + lane * 8]);
                const float xs = reinterpret_cast<const float*>(&s_in[m][NV * 16])[s * 8 + (lane >> 2)];
                float fsa = 0.0f;
                if constexpr (CODE == DC_Q4_K) {
                    int sa = __dp4a(0x01010101, q.x, 0);
                    sa = __dp4a(0x01010101, q.y, sa);
                    fsa = static_cast<float>(sa);
                }
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    int isum = __dp4a(w0[r][s], q.x, 0);
                    isum = __dp4a(w1[r][s], q.y, isum);
                    if constexpr (CODE == DC_Q4_K) acc[r] += xs * (ws[r][s] * static_cast<float>(isum) - wm[r][s] * fsa);
                    else acc[r] += (ws[r][s] * xs) * static_cast<float>(isum);
                }
            }
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const float v = wsum_lo2hi(acc[r]);
                if (lane == 0 && round == 1) y[static_cast<size_t>(m) * N + row0 + r] = cvt_out<__nv_bfloat16>(v);
            }
        }
    }
#endif
}

// ---- Fused sh_w1 / d_w1 epilogue: computes BF16 y AND act_relu2(y) quantized into (yq, ysc) ----
// A group gives 32 rows, one block of the quantized output: two per wave at a time, in one pass (16 waves) or two (8 waves, which find a free unit sooner beside the routed experts).
template <int CODE, int M_MAX, bool M_EXACT, int U, int WP>
__global__ void __launch_bounds__(WP * 32) k_r3_gemv_iq_epq(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    int M, int N, int K, float cs, __nv_bfloat16* __restrict__ y,
    int8_t* __restrict__ yq, float* __restrict__ ysc) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int SBB = hipiq::iq_sb_bytes<CODE>();
    const int warp = of_wave(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int blk_row0 = static_cast<int>(blockIdx.x) * 32;
    const int nsb = K >> 8;
    const XRows<M_MAX> xr(xq, xsc, K);
    __shared__ float s_act[M_MAX][32];
    #pragma unroll 1
    for (int pass = 0; pass < 16 / WP; ++pass) {
    const int r32 = (pass * WP + warp) * 2, row0 = blk_row0 + r32;
    const uint8_t* p0 = raw + static_cast<size_t>(row0) * static_cast<size_t>(nsb) * SBB;
    const uint8_t* const rptr[2] = {p0, p0 + static_cast<size_t>(nsb) * SBB};
    float acc[2][M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) { acc[0][m] = 0.0f; acc[1][m] = 0.0f; }

    add_product<CODE, U>(rptr, xr, M_EXACT ? M_MAX : M, nsb, lane, acc);

    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (M_EXACT || m < M) {
            const float r0 = wsum_lo2hi(acc[0][m]), r1 = wsum_lo2hi(acc[1][m]);
            if (lane == 0) {
                const __nv_bfloat16 b0 = __float2bfloat16_rn(r0), b1 = __float2bfloat16_rn(r1);
                if (y) {
                    y[static_cast<size_t>(m) * N + row0]     = b0;
                    y[static_cast<size_t>(m) * N + row0 + 1] = b1;
                }
                s_act[m][r32]     = act_relu2_fast(__bfloat162float(b0), cs);
                s_act[m][r32 + 1] = act_relu2_fast(__bfloat162float(b1), cs);
            }
        }
    }
    }
    __syncthreads();
    if (warp < M) {
        const float val = s_act[warp][lane];
        float mx = fabsf(val);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        yq[static_cast<size_t>(warp) * N + blk_row0 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val * inv))));
        if (lane == 0) ysc[static_cast<size_t>(warp) * (N >> 5) + blockIdx.x] = sc;
    }
#endif
}

// ---- 3. 0-LDS NT Pre-Quantized 6-part GDP input projection (g_in) ----
// The width is part of the kernel (KC columns): a base then serves several rows of inputs, and every other offset is in the instructions. Nothing left to compute for an address but three
// offsets per turn, at most 96 registers up to 4 rows: all the waves the card has find room, and the kernel needs no limit on how many of them it takes.
template <int M, int RW, int U, int WP, int KC>
__global__ void __launch_bounds__(WP * 32) k_r3_gdp_in6(
    const hipiq::GdpIn6 d, const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    int ld, __nv_bfloat16* __restrict__ dst) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int warp = of_wave(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const XRows<M, KC> xr(xq, xsc, KC);
    const int b = static_cast<int>(blockIdx.x);
    int p = 0;
    while (p < 5 && b >= d.g0[p + 1]) ++p;
    const int N = d.n[p];
    __nv_bfloat16* y = dst + d.off[p];
    if (p >= 4) {
        const int row = (b - d.g0[p]) * WP + warp;
        if (row >= N) return;
        const CardBytes wr = own(d.bf[p - 4] + static_cast<size_t>(row) * KC);
        const XFull<M> xf(x, KC);
        float a[2][M];  // of 16 bytes of a row, the first 8 then the last 8: one after the other, half the registers
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int m = 0; m < M; ++m) a[h][m] = 0.0f;
            #pragma unroll 1
            for (int t = 0; t < KC * 2; t += 512) {
                const uint32_t off = as_is(static_cast<uint32_t>(t + lane * 16 + h * 8));
                const u32x2 wv = __builtin_nontemporal_load(reinterpret_cast<const NCX_CARD_MEM u32x2*>(wr + off));
                const float2 w0 = bf162_f32x2(wv.x), w1 = bf162_f32x2(wv.y);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const u32x2 av = xf.at(m, off);
                    const float2 x0 = bf162_f32x2(av.x), x1 = bf162_f32x2(av.y);
                    a[h][m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a[h][m]))));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = wsum_hi2lo(a[0][m] + a[1][m]);
            if (lane == 0) y[static_cast<size_t>(m) * ld + row] = __float2bfloat16_rn(s);
        }
        return;
    }
    const int row0 = ((b - d.g0[p]) * WP + warp) * RW;
    if (row0 >= N) return;
    auto run_c = [&](auto tag) {
        constexpr int C = decltype(tag)::value;
        constexpr int SBB = hipiq::iq_sb_bytes<C>();
        const uint8_t* rp[RW];
        float acc[RW][M];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            rp[r] = d.raw[p] + static_cast<size_t>(min(row0 + r, N - 1)) * static_cast<size_t>(KC >> 8) * SBB;
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
        }
        add_product<C, U>(rp, xr, M, KC >> 8, lane, acc);
        #pragma unroll
        for (int r = 0; r < RW; ++r) if (row0 + r < N) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float v = wsum_lo2hi(acc[r][m]);
                if (lane == 0) y[static_cast<size_t>(m) * ld + row0 + r] = __float2bfloat16_rn(v);
            }
        }
    };
    switch (d.code[p]) {
        case DC_IQ2_XXS: run_c(std::integral_constant<int, DC_IQ2_XXS>{}); break;
        case DC_IQ2_S:   run_c(std::integral_constant<int, DC_IQ2_S>{}); break;
        case DC_IQ3_XXS: run_c(std::integral_constant<int, DC_IQ3_XXS>{}); break;
        case DC_IQ3_S:   run_c(std::integral_constant<int, DC_IQ3_S>{}); break;
        case DC_IQ4_XS:  run_c(std::integral_constant<int, DC_IQ4_XS>{}); break;
        case DC_Q4_K:    run_c(std::integral_constant<int, DC_Q4_K>{}); break;
        case DC_Q8_0:    run_c(std::integral_constant<int, DC_Q8_0>{}); break;
        default: break;
    }
#endif
}

// ============================================================================
// 4. Router / Down / Up / Combine+Norm / Wide-Write RDNA3 kernels (NCX_R3_ROUTER)
// ============================================================================
template <typename OutT, int M_CONST, int THREADS, int U, bool WIDE_WRITE>
__global__ void __launch_bounds__(THREADS) k_r3_bf16_gemv(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W, OutT* __restrict__ C, int N, int K,
    float* __restrict__ streams, const __nv_bfloat16* __restrict__ extra,
    const float* __restrict__ wp, const float* __restrict__ rp, float max_forget, bool prebaked) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int WP = THREADS / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * WP + warp;
    if (row >= N) return;
    const int K8 = K >> 3;
    const u32x4* wr = reinterpret_cast<const u32x4*>(W + static_cast<size_t>(row) * K);
    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }
    #pragma clang loop unroll_count(U)
    for (int j = lane; j < K8; j += 32) {
        const u32x4 wv = __builtin_nontemporal_load(wr + j);
        const float2 w0 = bf162_f32x2(wv.x), w1 = bf162_f32x2(wv.y), w2 = bf162_f32x2(wv.z), w3 = bf162_f32x2(wv.w);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const u32x4 av = reinterpret_cast<const u32x4*>(A + static_cast<size_t>(m) * K)[j];
            const float2 a0 = bf162_f32x2(av.x), a1 = bf162_f32x2(av.y), a2 = bf162_f32x2(av.z), a3 = bf162_f32x2(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    float w0f = 0.f, w1f = 0.f, w2f = 0.f, r0f = 0.f, r1f = 0.f, r2f = 0.f;
    if constexpr (WIDE_WRITE) {
        w0f = prebaked ? wp[0] : (2.0f * d_sig(wp[0]));
        w1f = prebaked ? wp[1] : (2.0f * d_sig(wp[1]));
        w2f = prebaked ? wp[2] : (2.0f * d_sig(wp[2]));
        r0f = prebaked ? rp[0] : (1.0f - max_forget + max_forget * d_sig(rp[0]));
        r1f = prebaked ? rp[1] : (1.0f - max_forget + max_forget * d_sig(rp[1]));
        r2f = prebaked ? rp[2] : (1.0f - max_forget + max_forget * d_sig(rp[2]));
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        const float s = wsum_hi2lo(acc[m] + accb[m]);
        if (lane == 0) {
            if constexpr (WIDE_WRITE) {
                const __nv_bfloat16 bv = __float2bfloat16_rn(s);
                if (C) C[static_cast<size_t>(m) * N + row] = bv;
                float u = __bfloat162float(bv);
                if (extra) u += __bfloat162float(extra[static_cast<size_t>(m) * N + row]);
                float* stp = streams + static_cast<size_t>(m) * 3 * N + row;
                stp[0]     = fmaf(stp[0],     r0f, w0f * u);
                stp[N]     = fmaf(stp[N],     r1f, w1f * u);
                stp[2 * N] = fmaf(stp[2 * N], r2f, w2f * u);
            } else {
                C[static_cast<size_t>(m) * N + row] = cvt_out<OutT>(s);
            }
        }
    }
#endif
}

// Eight weights of a Q8_0 matrix, with the very bits of its bf16 copy: half of the bytes to read.
__device__ __forceinline__ void q8_as_bf16(const uint8_t* sb, int lane, float (&w)[8]) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const uint8_t* blk = sb + (lane >> 2) * 34;
    const u32x2_a2 v = ld_u32x2_a2<true>(blk + 2 + (lane & 3) * 8);
    const float d = iq_fp16(ld_u16<true>(blk));
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t u = __float_as_uint(d * static_cast<float>(static_cast<int8_t>((k < 4 ? v.x : v.y) >> (8 * (k & 3)))));  // exact: 8 bits by 11
        w[k] = __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
    }
#endif
}

// The up projection (K = 768, Q8_0 or bf16), a group of one wave per row: each takes the first place that comes free.
template <int M_CONST, bool Q8>
__global__ void __launch_bounds__(32) k_r3_up(
    const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ W, __nv_bfloat16* __restrict__ C, int N) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int K = 768, NJ = K / 256, ROW = Q8 ? NJ * 272 : K * 2;
    const int lane = threadIdx.x, row = static_cast<int>(blockIdx.x);
    u32x4 a[M_CONST][NJ];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m)
        #pragma unroll
        for (int j = 0; j < NJ; ++j) a[m][j] = reinterpret_cast<const u32x4*>(A + static_cast<size_t>(m) * K)[j * 32 + lane];
    const uint8_t* wr = W + static_cast<size_t>(row) * ROW;
    float w[NJ][8];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        if constexpr (Q8) q8_as_bf16(wr + j * 272, lane, w[j]);
        else {
            const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(wr) + j * 32 + lane);
            const float2 w0 = bf162_f32x2(v.x), w1 = bf162_f32x2(v.y), w2 = bf162_f32x2(v.z), w3 = bf162_f32x2(v.w);
            w[j][0] = w0.x; w[j][1] = w0.y; w[j][2] = w1.x; w[j][3] = w1.y; w[j][4] = w2.x; w[j][5] = w2.y; w[j][6] = w3.x; w[j][7] = w3.y;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float acc = 0.0f, accb = 0.0f;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const float2 a0 = bf162_f32x2(a[m][j].x), a1 = bf162_f32x2(a[m][j].y), a2 = bf162_f32x2(a[m][j].z), a3 = bf162_f32x2(a[m][j].w);
            acc  = fmaf(w[j][0], a0.x, fmaf(w[j][1], a0.y, fmaf(w[j][2], a1.x, fmaf(w[j][3], a1.y, acc))));
            accb = fmaf(w[j][4], a2.x, fmaf(w[j][5], a2.y, fmaf(w[j][6], a3.x, fmaf(w[j][7], a3.y, accb))));
        }
        const float s = wsum_hi2lo(acc + accb);
        if (lane == 0) C[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(s);
    }
#endif
}

template <int M_CONST, int THREADS, int U>
__global__ void __launch_bounds__(THREADS) k_r3_gate_down(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W1, const __nv_bfloat16* __restrict__ W2, const uint8_t* __restrict__ W2q8,
    float* __restrict__ C1, __nv_bfloat16* __restrict__ C2, __nv_bfloat16* __restrict__ H2, int N1, int N2, int K) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int WP = THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * WP + (threadIdx.x >> 5);
    if (r >= N1 + N2) return;
    const bool gate = r < N1;
    const int row = gate ? r : (r - N1);
    const int K8 = K >> 3;
    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }
    if (!gate && W2q8) {  // the sums of the other branch, in their order
        const uint8_t* rq = W2q8 + static_cast<size_t>(row) * static_cast<size_t>(K >> 8) * 272;
        #pragma clang loop unroll_count(U)
        for (int sbi = 0; sbi < (K >> 8); ++sbi) {
            float w[8];
            q8_as_bf16(rq + sbi * 272, lane, w);
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const u32x4 av = reinterpret_cast<const u32x4*>(A + static_cast<size_t>(m) * K)[sbi * 32 + lane];
                const float2 a0 = bf162_f32x2(av.x), a1 = bf162_f32x2(av.y), a2 = bf162_f32x2(av.z), a3 = bf162_f32x2(av.w);
                acc[m]  = fmaf(w[0], a0.x, fmaf(w[1], a0.y, fmaf(w[2], a1.x, fmaf(w[3], a1.y, acc[m]))));
                accb[m] = fmaf(w[4], a2.x, fmaf(w[5], a2.y, fmaf(w[6], a3.x, fmaf(w[7], a3.y, accb[m]))));
            }
        }
    } else {
    const u32x4* wr = reinterpret_cast<const u32x4*>((gate ? W1 : W2) + static_cast<size_t>(row) * K);
    #pragma clang loop unroll_count(U)
    for (int j = lane; j < K8; j += 32) {
        const u32x4 wv = __builtin_nontemporal_load(wr + j);
        const float2 w0 = bf162_f32x2(wv.x), w1 = bf162_f32x2(wv.y), w2 = bf162_f32x2(wv.z), w3 = bf162_f32x2(wv.w);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const u32x4 av = reinterpret_cast<const u32x4*>(A + static_cast<size_t>(m) * K)[j];
            const float2 a0 = bf162_f32x2(av.x), a1 = bf162_f32x2(av.y), a2 = bf162_f32x2(av.z), a3 = bf162_f32x2(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        const float s = wsum_hi2lo(acc[m] + accb[m]);
        if (lane == 0) {
            if (gate) C1[static_cast<size_t>(m) * N1 + row] = s;
            else {
                const __nv_bfloat16 b = __float2bfloat16_rn(s);
                C2[static_cast<size_t>(m) * N2 + row] = b;
                if (H2) H2[static_cast<size_t>(m) * N2 + row] = b;
            }
        }
    }
#endif
}

// 1-barrier DPP uint64_t bit-exact router top-K (E <= 512, K <= 16)
__device__ __forceinline__ bool r3_isnan_bits(float x) { return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u; }
__device__ __forceinline__ bool r3_isfinite_bits(float x) { return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u; }
__device__ __forceinline__ float r3_sanitize_key(float v) {
    if (r3_isnan_bits(v)) return -FLT_MAX;
    if (!r3_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}
__device__ __forceinline__ float r3_safe_sigmoid(float lg) {
    if (r3_isnan_bits(lg)) return 0.0f;
    if (!r3_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    const float s = d_sig(lg);
    return r3_isfinite_bits(s) ? s : 0.0f;
}
__device__ __forceinline__ uint64_t r3_pack_key(float ky, int id) {
    uint32_t fk = __float_as_uint(ky);
    if (fk == 0x80000000u) fk = 0u;  // canonicalize -0.0f == +0.0f for bit-exact tie-breaking
    fk ^= (fk & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return (static_cast<uint64_t>(fk) << 32) | static_cast<uint32_t>(~id);
}
template <int DPP_OP>
__device__ __forceinline__ uint64_t r3_dpp_max_step(uint64_t k) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    uint32_t lo = static_cast<uint32_t>(k), hi = static_cast<uint32_t>(k >> 32);
    uint32_t olo = __builtin_amdgcn_update_dpp(0, lo, DPP_OP, 0xf, 0xf, false);
    uint32_t ohi = __builtin_amdgcn_update_dpp(0, hi, DPP_OP, 0xf, 0xf, false);
    uint64_t ok = (static_cast<uint64_t>(ohi) << 32) | olo;
    return ok > k ? ok : k;
#else
    return k;
#endif
}
__device__ __forceinline__ uint64_t r3_dpp_max_u64(uint64_t k) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    k = r3_dpp_max_step<0x161>(k);
    k = r3_dpp_max_step<0x162>(k);
    k = r3_dpp_max_step<0x164>(k);
    k = r3_dpp_max_step<0x168>(k);
    uint32_t lo = static_cast<uint32_t>(k), hi = static_cast<uint32_t>(k >> 32);
    uint32_t olo = __builtin_amdgcn_permlanex16(0, lo, 0x76543210, 0xfedcba98, false, false);
    uint32_t ohi = __builtin_amdgcn_permlanex16(0, hi, 0x76543210, 0xfedcba98, false, false);
    uint64_t ok = (static_cast<uint64_t>(ohi) << 32) | olo;
    return ok > k ? ok : k;
#else
    return k;
#endif
}

template <int K_CONST>
__global__ void __launch_bounds__(256) k_r3_moe_router_topk(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_wts,
    int E, float routed_scale, bool bias_in_score_space, int32_t* __restrict__ h_ids) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + static_cast<int64_t>(t) * E;
    const int e0 = tid, e1 = tid + 256;
    __shared__ float s_sc[512];
    __shared__ uint64_t s_cand[128];  // 8 * K_CONST <= 128

    uint64_t k0 = 0ull, k1 = 0ull;
    if (e0 < E) {
        const float lg = l_row[e0];
        const float sc = r3_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (r3_isnan_bits(b)) b = 0.0f;
        s_sc[e0] = sc;
        k0 = r3_pack_key(r3_sanitize_key(bias_in_score_space ? (sc + b) : (lg + b)), e0);
    }
    if (e1 < E) {
        const float lg = l_row[e1];
        const float sc = r3_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (r3_isnan_bits(b)) b = 0.0f;
        s_sc[e1] = sc;
        k1 = r3_pack_key(r3_sanitize_key(bias_in_score_space ? (sc + b) : (lg + b)), e1);
    }
    if (tid < 128 && tid >= 8 * K_CONST) s_cand[tid] = 0ull;

    #pragma unroll
    for (int r = 0; r < K_CONST; ++r) {
        const uint64_t best = r3_dpp_max_u64(k0 > k1 ? k0 : k1);
        if (lane == 0) s_cand[wid * K_CONST + r] = best;
        if (k0 == best) k0 = 0ull;
        if (k1 == best) k1 = 0ull;
    }
    __syncthreads();

    if (wid == 0) {
        constexpr int NC = (8 * K_CONST + 31) / 32;  // 3 for K=10, 4 for K<=16
        uint64_t c[NC];
        #pragma unroll
        for (int i = 0; i < NC; ++i) c[i] = s_cand[lane + i * 32];
        int32_t win_id[K_CONST];
        float win_sc[K_CONST];
        float sum_w = 0.0f;
        #pragma unroll
        for (int r = 0; r < K_CONST; ++r) {
            uint64_t m = c[0];
            #pragma unroll
            for (int i = 1; i < NC; ++i) if (c[i] > m) m = c[i];
            const uint64_t best = r3_dpp_max_u64(m);
            if (lane == 0) {
                const bool valid = (best != 0ull);
                const int32_t wi = valid ? static_cast<int32_t>(~static_cast<uint32_t>(best)) : 0;
                const float ws = valid ? s_sc[wi] : 0.0f;
                win_id[r] = wi;
                win_sc[r] = ws;
                sum_w += ws;
            }
            #pragma unroll
            for (int i = 0; i < NC; ++i) if (c[i] == best) c[i] = 0ull;
        }
        if (lane == 0) {
            int32_t* ids = topk_ids + static_cast<int64_t>(t) * K_CONST;
            float* wts = topk_wts + static_cast<int64_t>(t) * K_CONST;
            const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
            #pragma unroll
            for (int r = 0; r < K_CONST; ++r) {
                ids[r] = win_id[r];
                wts[r] = win_sc[r] * inv;
            }
            if (h_ids) {
                #pragma unroll
                for (int r = 0; r < K_CONST; ++r) h_ids[static_cast<int64_t>(t) * K_CONST + r] = win_id[r];
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(256) k_r3_combine_norm(
    const float* __restrict__ y, const float* __restrict__ wts, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int K10, float eps, int Hdiv) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int H = 768;
    __shared__ float s_warp[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float x[3], sumsq = 0.0f;
    if (K10 == 10) {
        float wk[10];
        #pragma unroll
        for (int k = 0; k < 10; ++k) wk[k] = wts[t * 10 + k];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 10; ++k)
                if (wk[k] != 0.0f) acc = fmaf(y[(static_cast<size_t>(t) * 10 + k) * H + tid + c * 256], wk[k], acc);
            x[c] = __bfloat162float(__float2bfloat16_rn(acc));
            sumsq = fmaf(x[c], x[c], sumsq);
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < K10; ++k) {
                const float wk = wts[t * K10 + k];
                if (wk != 0.0f) acc = fmaf(y[(static_cast<size_t>(t) * K10 + k) * H + tid + c * 256], wk, acc);
            }
            x[c] = __bfloat162float(__float2bfloat16_rn(acc));
            sumsq = fmaf(x[c], x[c], sumsq);
        }
    }
    sumsq = wsum_hi2lo(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = wsum_hi2lo(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(Hdiv) + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    #pragma unroll
    for (int c = 0; c < 3; ++c)
        out[static_cast<size_t>(t) * H + tid + c * 256] = __float2bfloat16_rn(x[c] * inv_rms * __bfloat162float(w[tid + c * 256]));
#endif
}

// ---- Windows launched ahead (ncx_r3_ahead.hpp): the choice starts with the router, the sum with the second matrices of the experts ----
__device__ __forceinline__ uint32_t r3_dpp_max_u32(uint32_t v) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    v = max(v, static_cast<uint32_t>(__builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false, false)));
    v = max(v, static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, v, 0x168, 0xf, 0xf, false)));
    v = max(v, static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, v, 0x164, 0xf, 0xf, false)));
    v = max(v, static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, v, 0x162, 0xf, 0xf, false)));
    v = max(v, static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, v, 0x161, 0xf, 0xf, false)));
#endif
    return v;
}

// The K experts of a row among 512: the scores, the weights and the ties of k_r3_moe_router_topk. Launched beside the router, it has its places before the trunk fills the card. While
// the router runs it empties the places of the results of the experts, reads the biases and looks up who is on the card: once the last logit is there, nothing else has to be fetched.
template <int K>
__global__ void __launch_bounds__(256) k_r3_choice(
    const uint2* __restrict__ logits, const float* __restrict__ biases, int32_t* __restrict__ topk_ids, float* __restrict__ topk_wts, float routed_scale,
    float* __restrict__ y, float* __restrict__ hbuf, int32_t* __restrict__ h_ids, uint32_t h_tag, const R3Lookup look) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int NC = (8 * K + 31) / 32;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, e = 2 * tid;
    __shared__ uint32_t s_sc[512];                // score; its sign bit: the expert is on the card
    alignas(8) __shared__ uint64_t s_best[8 * K];  // the K best of every wave: key << 32 | expert
    {
        const u32x4 none = {r3wait::EMPTY, r3wait::EMPTY, r3wait::EMPTY, r3wait::EMPTY}, none8 = {r3wait::EMPTY8, r3wait::EMPTY8, r3wait::EMPTY8, r3wait::EMPTY8};
        u32x4* yr = reinterpret_cast<u32x4*>(y + static_cast<size_t>(t) * K * 768);
        #pragma unroll
        for (int i = 0; i < K * 192; i += 256)
            if (tid + i < K * 192) yr[tid + i] = none;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            u32x4* h = reinterpret_cast<u32x4*>(hbuf + (static_cast<size_t>(t) * K + k) * 4096u);
            h[tid] = none8;                     // 4096 int8
            if (tid < 32) h[256 + tid] = none;  // their 128 scales
        }
    }
    const float b[2] = {biases ? biases[e] : 0.0f, biases ? biases[e + 1] : 0.0f};
    const uint2 on0 = r3wait::fresh64(&look.tab[e].base), on1 = r3wait::fresh64(&look.tab[e + 1].base);  // past the caches: no barrier of the queue has emptied them since the table changed
    const bool on[2] = {(on0.x | on0.y) != 0u, (on1.x | on1.y) != 0u};
    uint2 lg2 = make_uint2(r3wait::EMPTY, r3wait::EMPTY);
    for (r3wait::Patience wait(look.stop, look.limit_ms, r3wait::WHO_CHOICE);;) {
        const bool miss = lg2.x == r3wait::EMPTY || lg2.y == r3wait::EMPTY;
        if (!r3wait::any_lane(miss) || wait.over()) break;
        if (miss) lg2 = r3wait::again64(logits + static_cast<int64_t>(t) * 256 + tid);
    }
    uint32_t key[2];  // 0: taken
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float sc = r3_safe_sigmoid(__uint_as_float(j ? lg2.y : lg2.x));
        s_sc[e + j] = __float_as_uint(sc) | (on[j] ? 0x80000000u : 0u);
        key[j] = static_cast<uint32_t>(r3_pack_key(r3_sanitize_key(sc + (r3_isnan_bits(b[j]) ? 0.0f : b[j])), 0) >> 32);
    }
    uint64_t best = 0ull;  // the lanes 0 .. K - 1 hold the best of the wave, in order; equal keys: the smaller expert first
    #pragma unroll
    for (int r = 0; r < K; ++r) {
        const uint32_t m = r3_dpp_max_u32(max(key[0], key[1])), m0 = __builtin_amdgcn_ballot_w32(key[0] == m), m1 = __builtin_amdgcn_ballot_w32(key[1] == m);
        const uint32_t f = static_cast<uint32_t>(__builtin_ctz(m0 | m1)), odd = ((m0 >> f) & 1u) ^ 1u;
        if (lane == r) best = static_cast<uint64_t>(m) << 32 | (static_cast<uint32_t>(wid) * 64u + 2u * f + odd);
        if (static_cast<uint32_t>(lane) == f) {
            if (odd) key[1] = 0u;
            else key[0] = 0u;
        }
    }
    if (lane < K) s_best[wid * K + lane] = best;
    __syncthreads();
    if (wid != 0) return;
    uint32_t ck[NC], ci[NC];
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int at = i * 32 + lane;
        const uint64_t c = at < 8 * K ? s_best[at] : 0ull;
        ck[i] = static_cast<uint32_t>(c >> 32);
        ci[i] = static_cast<uint32_t>(c);
    }
    uint32_t id = 0u;
    #pragma unroll
    for (int r = 0; r < K; ++r) {
        uint32_t m = ck[0];
        #pragma unroll
        for (int i = 1; i < NC; ++i) m = max(m, ck[i]);
        m = r3_dpp_max_u32(m);
        bool found = false;
        #pragma unroll
        for (int i = 0; i < NC; ++i) {
            const uint32_t at = __builtin_amdgcn_ballot_w32(ck[i] == m);
            if (!found && at != 0u) {
                const uint32_t f = static_cast<uint32_t>(__builtin_ctz(at)), win = __builtin_amdgcn_readlane(ci[i], f);
                if (lane == r) id = win;
                if (static_cast<uint32_t>(lane) == f) ck[i] = 0u;
                found = true;
            }
        }
    }
    uint32_t s = 0u;
    if (lane < K) s = s_sc[id];
    const float w = __uint_as_float(s & 0x7FFFFFFFu);
    float sum_w = 0.0f;
    #pragma unroll
    for (int r = 0; r < K; ++r) sum_w += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(__float_as_uint(w), static_cast<uint32_t>(r))));
    const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
    if (lane < K) {
        const int p = t * K + lane;
        const uint32_t here = s >> 31;
        topk_ids[p] = static_cast<int32_t>(id);
        topk_wts[p] = w * inv;
        look.here[p] = here ? p : -1;
        r3wait::put(h_ids[p], static_cast<int32_t>(h_tag | here << 9 | id));
    }
#endif
}

// k_r3_combine_norm for 10 experts of 768 columns, launched beside the kernels that write y, on this queue and on the one of the late experts.
__global__ void __launch_bounds__(256) k_r3_sum(
    const uint32_t* __restrict__ y, const float* __restrict__ wts, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, float eps, int Hdiv, uint32_t* stop, uint32_t limit_ms) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int H = 768, K = 10;
    __shared__ float s_warp[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    // All the rest is read first, then the places still empty in one trip for the ten experts: they end together more often than not
    float wk[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) wk[k] = wts[t * K + k];
    float nw[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) nw[c] = __bfloat162float(w[tid + c * 256]);
    const uint32_t* const at = y + static_cast<size_t>(t) * K * H + tid;
    uint32_t v[K][3];
    #pragma unroll
    for (int k = 0; k < K; ++k)
        #pragma unroll
        for (int c = 0; c < 3; ++c) v[k][c] = at[k * H + c * 256];
    for (r3wait::Patience wait(stop, limit_ms, r3wait::WHO_SUM);;) {
        bool miss[K], any = false;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            miss[k] = r3wait::any_lane(v[k][0] == r3wait::EMPTY || v[k][1] == r3wait::EMPTY || v[k][2] == r3wait::EMPTY);
            any = any || miss[k];
        }
        if (!any || wait.over()) break;
        #pragma unroll
        for (int k = 0; k < K; ++k)
            if (miss[k])
                #pragma unroll
                for (int c = 0; c < 3; ++c) v[k][c] = r3wait::fresh32(at + k * H + c * 256);
    }
    float x[3], sumsq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < K; ++k)
            if (wk[k] != 0.0f) acc = fmaf(__uint_as_float(v[k][c]), wk[k], acc);
        x[c] = __bfloat162float(__float2bfloat16_rn(acc));
        sumsq = fmaf(x[c], x[c], sumsq);
    }
    sumsq = wsum_hi2lo(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    r3::lds_barrier();
    const float tot = wsum_hi2lo((lane < 8) ? s_warp[lane] : 0.0f);  // by every wave: no second barrier
    const float inv_rms = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(rsqrtf(tot / static_cast<float>(Hdiv) + eps))));
    #pragma unroll
    for (int c = 0; c < 3; ++c)
        out[static_cast<size_t>(t) * H + tid + c * 256] = __float2bfloat16_rn(x[c] * inv_rms * nw[c]);
#endif
}

// ============================================================================
// 5. Routed Experts Single-Pair RDNA3 (NCX_R3_XDEC): L2/IC-cached (NT=false) + parallel epilogue W1 (+ PREQ_Z for T>=2) + 0-LDS RW2 W2
// ============================================================================
struct ZSlot {
    cudaStream_t st = nullptr;
    int8_t* zq = nullptr;       // [8, 768] int8 (6 KiB, fits L0!)
    float* zsc = nullptr;       // [8, 24] float (768 B)
    const void* tag_z = nullptr;
    int tag_T = 0;
};
static ZSlot g_z_slots[MAX_ACT_SLOTS];
static int g_z_n = 0;

static ZSlot* z_slot_for(cudaStream_t st) {
    for (int i = 0; i < g_z_n; ++i) if (g_z_slots[i].st == st) return &g_z_slots[i];
    if (g_z_n >= MAX_ACT_SLOTS) return nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
    ZSlot& s = g_z_slots[g_z_n];
    if (cudaMalloc(&s.zq, 8u * 768u) != cudaSuccess || cudaMalloc(&s.zsc, 8u * 24u * sizeof(float)) != cudaSuccess) {
        if (s.zq)  { (void)cudaFree(s.zq);  s.zq = nullptr; }
        if (s.zsc) { (void)cudaFree(s.zsc); s.zsc = nullptr; }
        (void)cudaGetLastError();
        return nullptr;
    }
    s.st = st; ++g_z_n;
    return &s;
}

__global__ void __launch_bounds__(96) k_r3_quant_z(
    const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float* __restrict__ zsc) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint4 raw = *reinterpret_cast<const uint4*>(zb + static_cast<size_t>(tok) * 768 + warp * 256 + lane * 8);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[2 * k]     = __uint_as_float((w[k] & 0xFFFFu) << 16);
        v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
    }
    int2 q2; float sc;
    hipiq::quant8_sub32(v, q2, sc);
    reinterpret_cast<int2*>(zq + static_cast<size_t>(tok) * 768)[warp * 32 + lane] = q2;
    if ((lane & 3) == 0) zsc[static_cast<size_t>(tok) * 24 + warp * 8 + (lane >> 2)] = sc;
#endif
}

template <int CODE, int CHUNK_ROWS, int THREADS, int U, bool PREQ_Z>
__global__ void __launch_bounds__(THREADS) k_r3_expert_iq_w1(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const __nv_bfloat16* __restrict__ zb, const int8_t* __restrict__ zq_in, const float* __restrict__ zsc_in,
    int K10, float cs, float* __restrict__ hbuf) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int SBB = hipiq::iq_sb_bytes<CODE>();
    constexpr int WP = THREADS / 32;
    constexpr int PAIRS = CHUNK_ROWS / (WP * 2);
    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    if (p < 0) return;  // an empty place of the list (ncx_r3_ahead.hpp)
    const int tok = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    alignas(16) __shared__ int8_t s_xq[PREQ_Z ? 16 : 768];
    __shared__ float s_xsc[PREQ_Z ? 4 : 24];
    alignas(16) __shared__ float hs[CHUNK_ROWS];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, chunk = static_cast<int>(blockIdx.x);
    int2 xq[3]; float xs[3];
    if constexpr (PREQ_Z) {
        const int2* zq2 = reinterpret_cast<const int2*>(zq_in + static_cast<size_t>(tok) * 768);
        const float* zs = zsc_in + static_cast<size_t>(tok) * 24;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            xq[sbi] = zq2[sbi * 32 + lane];
            xs[sbi] = zs[sbi * 8 + (lane >> 2)];
        }
    } else {
        if (warp < 3) {
            const uint4 raw = *reinterpret_cast<const uint4*>(zb + static_cast<size_t>(tok) * 768 + warp * 256 + lane * 8);
            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            float v[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[2 * k]     = __uint_as_float((w[k] & 0xFFFFu) << 16);
                v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
            }
            int2 q2; float sc;
            hipiq::quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&s_xq[warp * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) s_xsc[warp * 8 + (lane >> 2)] = sc;
        }
        __syncthreads();
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            xq[sbi] = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
            xs[sbi] = s_xsc[sbi * 8 + (lane >> 2)];
        }
    }

    // Keep tanhf out of the main loop: write raw dot products to hs[], apply act_relu2_fast in parallel after __syncthreads()!
    #pragma clang loop unroll_count(U)
    for (int g = 0; g < PAIRS; ++g) {
        const int r0 = chunk * CHUNK_ROWS + warp * (PAIRS * 2) + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0, w1; float wsc, wmin;
            dec8_r3<CODE, true>(row0 + static_cast<size_t>(sbi * SBB), lane, w0, w1, wsc, wmin);
            a0 += hipiq::dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
            dec8_r3<CODE, true>(row1 + static_cast<size_t>(sbi * SBB), lane, w0, w1, wsc, wmin);
            a1 += hipiq::dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
        }
        const float v0 = wsum_lo2hi(a0), v1 = wsum_lo2hi(a1);
        if (lane == 0) {
            hs[warp * (PAIRS * 2) + g * 2]     = v0;
            hs[warp * (PAIRS * 2) + g * 2 + 1] = v1;
        }
    }
    __syncthreads();

    constexpr int NSUB = CHUNK_ROWS / 32;
    if (warp < NSUB) {
        const float val = act_relu2_fast(hs[warp * 32 + lane], cs);
        float m = fabsf(val);
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
        const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
        const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        hipiq::hbuf_aq_ptr(hbuf, p)[chunk * CHUNK_ROWS + warp * 32 + lane] =
            static_cast<int8_t>(max(-127, min(127, __float2int_rn(val * inv))));
        if (lane == 0) hipiq::hbuf_as_ptr(hbuf, p)[chunk * NSUB + warp] = sc;
    }
#endif
}

template <int CODE, int THREADS, int RW, int U>
__global__ void __launch_bounds__(THREADS) k_r3_expert_iq_w2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ hbuf, float* __restrict__ y) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int ROWS = 768, SBB = hipiq::iq_sb_bytes<CODE>(), WP = THREADS / 32;
    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    if (p < 0) return;  // an empty place of the list (ncx_r3_ahead.hpp)
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (static_cast<int>(blockIdx.x) * WP + warp) * RW;
    const uint8_t* base = d.base + d.w2off;
    const int2* aq2 = reinterpret_cast<const int2*>(hipiq::hbuf_aq_cptr(hbuf, p));
    const float* as = hipiq::hbuf_as_cptr(hbuf, p);
    const uint8_t* rp[RW];
    float a[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) { rp[r] = base + static_cast<size_t>(r0 + r) * static_cast<size_t>(16 * SBB); a[r] = 0.0f; }
    #pragma clang loop unroll_count(U)
    for (int sbi = 0; sbi < 16; ++sbi) {
        const int2 xq = aq2[sbi * 32 + lane];
        const float xs = as[sbi * 8 + (lane >> 2)];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            int w0, w1; float wsc, wmin;
            dec8_r3<CODE, true>(rp[r] + static_cast<size_t>(sbi * SBB), lane, w0, w1, wsc, wmin);
            a[r] += hipiq::dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const float v = wsum_lo2hi(a[r]);
        if (lane == 0) y[static_cast<size_t>(p) * ROWS + r0 + r] = v;
    }
#endif
}

// ============================================================================
// 6. 512-thread DPP Fused GDP Recurrence (T=1 g_fused & 1-launch T=1..8 g_ver_ro) + fused q32 epilogue for wo!
// ============================================================================
constexpr int REC_THREADS = 256;  // per head. Beside the routed experts (groups of 8 waves) the card never has 16 free places in one unit: groups of 512 threads waited for 20 us.
template <bool WRITE_STATE, bool EMIT_Q32>
__global__ void __launch_bounds__(REC_THREADS) k_r3_gdp_fused(
    const __nv_bfloat16* __restrict__ fused_in, int T,
    __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ onw, __nv_bfloat16* __restrict__ out,
    int8_t* __restrict__ xq_out, float* __restrict__ xsc_out,
    int H, float decay_lower_bound, float eps,
    __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist,
    __nv_bfloat16* __restrict__ v_hist, float* __restrict__ ssm_hist, R3Beside by) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int TH = REC_THREADS, DV = 64, NHH = 3, NW = TH / 32, RPW = DV / NW;
    constexpr int NQ = 128, NK = 384, NV = 192, NCH = 704, ITERS = (NCH + TH - 1) / TH;
    __shared__ __align__(16) __nv_bfloat16 s_q[128], s_k[384], s_v[192], s_o[64];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int dq = H * NQ, dk = H * NK, dv = H * NV, dg = H * DV, dd = H, db = H * NHH;
    const int fused_stride = dq + dk + dv + dg + dd + db;

    float cw[ITERS][4], cs0[ITERS], cs1[ITERS], cs2[ITERS];
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int ch = tid + TH * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = cs0[i] = cs1[i] = cs2[i] = 0.0f;
        if (ch < NCH) {
            const __nv_bfloat16 *w, *st;
            if (ch < NQ) { const int c = h * NQ + ch; w = q_w + static_cast<int64_t>(c) * 4; st = q_st + static_cast<int64_t>(c) * 3; }
            else if (ch < NQ + NK) { const int c = h * NK + (ch - NQ); w = k_w + static_cast<int64_t>(c) * 4; st = k_st + static_cast<int64_t>(c) * 3; }
            else { const int c = h * NV + (ch - NQ - NK); w = v_w + static_cast<int64_t>(c) * 4; st = v_st + static_cast<int64_t>(c) * 3; }
            const uint2 w4 = *reinterpret_cast<const uint2*>(w);
            const float2 w01 = bf162_f32x2(w4.x), w23 = bf162_f32x2(w4.y);
            cw[i][0] = w01.x; cw[i][1] = w01.y; cw[i][2] = w23.x; cw[i][3] = w23.y;
            cs0[i] = __bfloat162float(st[0]); cs1[i] = __bfloat162float(st[1]); cs2[i] = __bfloat162float(st[2]);
        }
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const int dv0 = wid * RPW;
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + static_cast<int64_t>(h) * DV * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = past_load4(head_state4 + static_cast<int64_t>(dv0 + r) * 32 + lane);
    const float onw_t = tid < DV ? __bfloat162float(onw[static_cast<int64_t>(h) * DV + tid]) : 0.0f;

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        // What the input matrices give this thread: decay and betas of the head, a gate, one channel per round. Launched beside them: as it comes (r3wait::EMPTY).
        constexpr int NIN = 8;
        static_assert(NHH + 2 + ITERS <= NIN);
        const uint16_t* const row = reinterpret_cast<const uint16_t*>(fused_in) + static_cast<int64_t>(t) * fused_stride;
        const uint16_t* at[NIN];
        uint32_t in[NIN];
        #pragma unroll
        for (int i = 0; i < NIN; ++i) at[i] = row + dq + dk + dv + dg + h;
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) at[1 + hh] = row + dq + dk + dv + dg + dd + h * NHH + hh;
        if (tid < DV) at[1 + NHH] = row + dq + dk + dv + h * DV + tid;
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            const int ch = tid + TH * i;
            if (ch < NQ) at[2 + NHH + i] = row + h * NQ + ch;
            else if (ch < NQ + NK) at[2 + NHH + i] = row + dq + h * NK + (ch - NQ);
            else if (ch < NCH) at[2 + NHH + i] = row + dq + dk + h * NV + (ch - NQ - NK);
        }
        #pragma unroll
        for (int i = 0; i < NIN; ++i) in[i] = *at[i];
        if (by.stop)
            for (r3wait::Patience wait(by.stop, by.limit_ms, r3wait::WHO_GDP);;) {
                bool miss = false;
                #pragma unroll
                for (int i = 0; i < NIN; ++i) miss = miss || in[i] == 0xFFFFu;
                if (!r3wait::any_lane(miss) || wait.over()) break;
                if (miss) r3wait::again16x8(at, in);
            }
        const float dec_raw = __uint_as_float(in[0] << 16);
        float beta_raw[NHH];
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) beta_raw[hh] = __uint_as_float(in[1 + hh] << 16);
        const float gate_t = tid < DV ? __uint_as_float(in[1 + NHH] << 16) : 0.0f;

        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            const int ch = tid + TH * i;
            if (ch < NCH) {
                const float x = __uint_as_float(in[2 + NHH + i] << 16);
                __nv_bfloat16 *dst, *chist = nullptr; int c = 0, C = 0;
                if (ch < NQ) { c = h * NQ + ch; C = dq; dst = s_q + ch; chist = q_hist; }
                else if (ch < NQ + NK) { c = h * NK + (ch - NQ); C = dk; dst = s_k + (ch - NQ); chist = k_hist; }
                else { c = h * NV + (ch - NQ - NK); C = dv; dst = s_v + (ch - NQ - NK); chist = v_hist; }
                const float y = fmaf(cs0[i], cw[i][0], fmaf(cs1[i], cw[i][1], fmaf(cs2[i], cw[i][2], x * cw[i][3])));
                *dst = __float2bfloat16_rn(y / (1.0f + expf(-y)));
                const __nv_bfloat16 b0 = __float2bfloat16_rn(cs1[i]);
                const __nv_bfloat16 b1 = __float2bfloat16_rn(cs2[i]);
                const __nv_bfloat16 b2 = __float2bfloat16_rn(x);
                cs0[i] = __bfloat162float(b0); cs1[i] = __bfloat162float(b1); cs2[i] = __bfloat162float(b2);
                if constexpr (WRITE_STATE) {
                    if (chist != nullptr) {
                        __nv_bfloat16* ht = chist + (static_cast<int64_t>(t) * C + c) * 3;
                        ht[0] = b0; ht[1] = b1; ht[2] = b2;
                    }
                }
            }
        }
        __syncthreads();

        const float d_in = dec_raw + bias_h;
        const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
        const float decay_f = expf(fmaxf(neg_exp_a * sp, decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = bf162_f32x2(kb.x), k23 = bf162_f32x2(kb.y);
            const float kinv = rsqrtf(wsum_hi2lo(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = wsum_hi2lo(s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw);
            const float beta_f = d_sig(beta_raw[hh]);
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                const float2 vf = bf162_f32x2(*reinterpret_cast<const uint32_t*>(s_v + hh * DV + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f, d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x); s[2 * j].y = fmaf(d0, ky, s[2 * j].y);
                s[2 * j].z = fmaf(d0, kz, s[2 * j].z); s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x); s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z); s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }
        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = bf162_f32x2(qb.x), q23 = bf162_f32x2(qb.y);
        const float qinv = rsqrtf(wsum_hi2lo(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = wsum_hi2lo(s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = f32x2_bf162(o[2 * j], o[2 * j + 1]);
        }
        if constexpr (WRITE_STATE) {
            if (ssm_hist != nullptr) {
                float4* hist4 = reinterpret_cast<float4*>(ssm_hist + (static_cast<int64_t>(t) * H + h) * DV * 128);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) hist4[static_cast<int64_t>(dv0 + r) * 32 + lane] = s[r];
            }
        }
        __syncthreads();
        float g = 0.0f;
        if (tid < DV) {
            g = __bfloat162float(s_o[tid]) * (gate_t / (1.0f + expf(-gate_t)));
            const float sq = wsum_hi2lo(g * g);
            if (lane == 0) s_w[wid] = sq;
        }
        __syncthreads();
        if (tid < DV) {
            const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(DV) + eps);
            const __nv_bfloat16 ob = __float2bfloat16_rn(g * inv_rms * onw_t);
            out[static_cast<int64_t>(t) * dg + static_cast<int64_t>(h) * DV + tid] = ob;
            if constexpr (EMIT_Q32) {
                const float fv = __bfloat162float(ob);
                float mx = fabsf(fv);
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
                const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
                const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                const uint32_t b = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(fv * inv)))) & 0xFFu;  // four bytes in one store: a word is never half there
                const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b, 1), b2 = __shfl_xor_sync(0xffffffffu, b, 2), b3 = __shfl_xor_sync(0xffffffffu, b1, 2);
                if ((lane & 3) == 0) reinterpret_cast<uint32_t*>(xq_out + static_cast<int64_t>(t) * dg + static_cast<int64_t>(h) * DV)[tid >> 2] = b | b1 << 8 | b2 << 16 | b3 << 24;
                if (lane == 0) xsc_out[static_cast<int64_t>(t) * (dg >> 5) + h * 2 + wid] = sc;
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    if constexpr (WRITE_STATE) {
        #pragma unroll
        for (int r = 0; r < RPW; ++r) past_store4(head_state4 + static_cast<int64_t>(dv0 + r) * 32 + lane, s[r]);
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            const int ch = tid + TH * i;
            if (ch < NCH) {
                __nv_bfloat16* st;
                if (ch < NQ) st = q_st + static_cast<int64_t>(h * NQ + ch) * 3;
                else if (ch < NQ + NK) st = k_st + static_cast<int64_t>(h * NK + (ch - NQ)) * 3;
                else st = v_st + static_cast<int64_t>(h * NV + (ch - NQ - NK)) * 3;
                st[0] = __float2bfloat16_rn(cs0[i]);
                st[1] = __float2bfloat16_rn(cs1[i]);
                st[2] = __float2bfloat16_rn(cs2[i]);
            }
        }
    }
#endif
}


// ============================================================================
// Host switches & dispatchers
// ============================================================================
static bool trunk_on()   { static const int e = r3_env("NCX_R3_TRUNK");   return e != 0 && r3::card_ok(); }
static bool router_on()  { static const int e = r3_env("NCX_R3_ROUTER");  return e != 0 && r3::card_ok(); }
static bool xdec_on()    { static const int e = std::getenv("NCX_R3_XDEC") ? std::atoi(std::getenv("NCX_R3_XDEC")) : 0; return e != 0 && r3::card_ok(); }  // off: measured a little slower than the kernels of ncx_hip_iq.cuh
static bool gdp_dec_on() { static const int e = r3_env("NCX_R3_GDP_DEC"); return e != 0 && r3::card_ok(); }

static bool launch_wide_read_rmsnorm(
    const float* streams, const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
    int T, int H, int R, float eps, cudaStream_t st, bool prebaked, bool emit_q32) {
    if (!trunk_on() || T < 1 || T > 8 || R != 3 || (H & 255) != 0 || H > 6144 || !r3::may_launch()) {
        act_invalidate_if(st, out);
        return false;
    }
    ActSlot* sl = emit_q32 ? act_slot_for(st) : nullptr;
    if (emit_q32 && sl) {
        if (H <= 3072) k_r3_wide_read_rmsnorm<3, true><<<T, 256, 0, st>>>(streams, d_read_param, norm_w, out, sl->xq[0], sl->xsc[0], H, eps, prebaked);
        else           k_r3_wide_read_rmsnorm<6, true><<<T, 256, 0, st>>>(streams, d_read_param, norm_w, out, sl->xq[0], sl->xsc[0], H, eps, prebaked);
        if (!r3::launched("wide_read_rmsnorm_q32 (RDNA3)")) { act_invalidate_if(st, out); return false; }
        act_set_tag(sl, out, T, H, false, 0.0f, 0);
        return true;
    }
    act_invalidate_if(st, out);
    if (H <= 3072) k_r3_wide_read_rmsnorm<3, false><<<T, 256, 0, st>>>(streams, d_read_param, norm_w, out, nullptr, nullptr, H, eps, prebaked);
    else           k_r3_wide_read_rmsnorm<6, false><<<T, 256, 0, st>>>(streams, d_read_param, norm_w, out, nullptr, nullptr, H, eps, prebaked);
    return r3::launched("wide_read_rmsnorm (RDNA3)");
}

static bool step_ok(int T, int H, int R) { return trunk_on() && router_on() && T >= 1 && T <= 8 && R == 3 && (H & 255) == 0 && H <= 3072; }
static bool launch_wide_step(float* streams, const R3WideStep& s, int T, int H, int R, float eps, float mf, bool prebaked, cudaStream_t st) {
    ActSlot* sl = s.q32 ? act_slot_for(st) : nullptr;
    if (!step_ok(T, H, R) || (s.q32 && !sl) || !r3::may_launch()) return false;
    act_invalidate_if(st, s.out0);
    act_invalidate_if(st, s.out1);
    int8_t* xq = sl ? sl->xq[0] : nullptr;
    float* xsc = sl ? sl->xsc[0] : nullptr;
    const StepRead last{s.rd1, s.nw1, s.out1}, a = s.out0 ? StepRead{s.rd0, s.nw0, s.out0} : last, b = s.out0 ? last : StepRead{};
    StepSync sy;
    for (int q = 0; q < 3; ++q) sy.empty[q] = s.empty[q];
    sy.stop = s.stop; sy.start = s.start; sy.tag = s.tag; sy.limit_ms = s.limit_ms; sy.fused = s.fused; sy.n_fused = s.n_fused;
    sy.n_xq = s.n_xq;
    if (s.n_xq) { ActSlot* a = act_slot_for(st); sy.xq = a->xq[1]; sy.xsc = a->xsc[1]; }  // where the recurrence launched beside its input matrices writes (launch_gdp_fused_r3)
    auto* const k = s.u0 ? (s.out0 ? &k_r3_wide_step<true, true> : &k_r3_wide_step<true, false>) : (s.out0 ? &k_r3_wide_step<false, true> : &k_r3_wide_step<false, false>);
    (void)launch_kernel(s.beside, k, dim3(T), dim3(256), st, streams, s.u0, s.u1, s.wp, s.rp, mf, a, b, xq, xsc, H, eps, prebaked, sy);
    if (!r3::launched("wide_step (RDNA3)")) return false;
    if (sl) act_set_tag(sl, s.out1, T, H, false, 0.0f, 0);
    return true;
}

#define R3_OUT_CODES(X) NCX_RARE(X(DC_IQ2_XXS)) NCX_RARE(X(DC_IQ2_S)) NCX_RARE(X(DC_IQ3_XXS)) X(DC_IQ3_S) X(DC_IQ4_XS) X(DC_Q4_K) NCX_RARE(X(DC_Q8_0))
static bool out_ok(int code, int M, int N, int K, cudaStream_t trunk) {
    static const int on = r3_env("NCX_R3_OUT");
    if (on == 0 || !trunk_on() || !gdp_dec_on() || M < 1 || M > 4 || K != OUT_K || N % (OUT_WAVES * OUT_RW) != 0 || !act_slot_for(trunk)) return false;
    switch (code) {
#define R3_OUT_CASE(C) case C:
        R3_OUT_CODES(R3_OUT_CASE) return true;
#undef R3_OUT_CASE
        default: return false;
    }
}
static bool launch_out(int code, const uint8_t* raw, int M, int N, __nv_bfloat16* y, cudaStream_t trunk, R3Beside by, cudaStream_t st) {
    const ActSlot* a = act_slot_for(trunk);
    if (!a || !r3::may_launch()) return false;
    switch (code) {
#define R3_OUT_CASE(C) case C: \
        (void)launch_beside(M == 1 ? &k_r3_out<C, 1> : M == 2 ? &k_r3_out<C, 2> : M == 3 ? &k_r3_out<C, 3> : &k_r3_out<C, 4>, dim3(N / (OUT_WAVES * OUT_RW)), dim3(OUT_WAVES * 32), st, \
                            raw, a->xq[1], a->xsc[1], N, y, by); \
        break;
        R3_OUT_CODES(R3_OUT_CASE)
#undef R3_OUT_CASE
        default: return false;
    }
    return r3::launched("output matrix of the recurrence, loaded ahead (RDNA3)");
}

// Calls f with the number of rows of the window, 1 to 8, as a constant of the compiler.
template <typename F>
static void with_rows(int M, F&& f) {
    switch (M) {
#define R3_ROWS(n) case n: f(std::integral_constant<int, n>{}); break;
        R3_ROWS(1) R3_ROWS(2) R3_ROWS(3) R3_ROWS(4) R3_ROWS(5) R3_ROWS(6) R3_ROWS(7) R3_ROWS(8)
#undef R3_ROWS
        default: break;
    }
}

// Two rows of the matrix per wave, eight waves per group. Blocks of 256 weights read at once: 2, and 1 when 7 or 8 rows of inputs need the registers.
template <int CODE, bool WIDE_WRITE, typename OutT>
static void dispatch_gemv_iq_code(
    const uint8_t* raw, const int8_t* xq, const float* xsc, int M, int N, int K, OutT* y,
    float* streams, const __nv_bfloat16* extra, const float* wp, const float* rp, float mf, bool prebaked, cudaStream_t st) {
    with_rows(M, [&](auto m) {
        constexpr int R = decltype(m)::value, U = R >= 7 && CODE != DC_Q8_0 ? 1 : 2;
        k_r3_gemv_iq<CODE, R, true, 2, 256, U, WIDE_WRITE, OutT><<<(N + 15) / 16, 256, 0, st>>>(raw, xq, xsc, M, N, K, y, streams, extra, wp, rp, mf, prebaked);
    });
}

template <bool ACT, bool WIDE_WRITE, typename OutT>
static bool launch_gemv_iq_impl(
    int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs, OutT* y,
    float* streams, const __nv_bfloat16* extra, const float* wp, const float* rp, float mf, bool prebaked, cudaStream_t st) {
    if (!trunk_on() || M < 1 || M > 8 || (K & 255) != 0 || K > 12288 || !r3::may_launch()) return false;
    ActSlot* sl = act_slot_for(st);
    if (!sl) return false;
    int buf = act_hit_consume(sl, x, M, K, ACT, cs);
    if (buf < 0) {
        buf = 0;
        const int nsb = K >> 8;
        k_r3_quant_x<ACT><<<(M * nsb + 7) / 8, 256, 0, st>>>(x, M, K, cs, sl->xq[0], sl->xsc[0]);
    }
    switch (code) {
#define R3_IQ_CASE(C) case C: dispatch_gemv_iq_code<C, WIDE_WRITE, OutT>(raw, sl->xq[buf], sl->xsc[buf], M, N, K, y, streams, extra, wp, rp, mf, prebaked, st); break;
        NCX_RARE(R3_IQ_CASE(DC_IQ1_S)) NCX_RARE(R3_IQ_CASE(DC_IQ1_M)) R3_IQ_CASE(DC_IQ2_XXS) NCX_RARE(R3_IQ_CASE(DC_IQ2_XS)) R3_IQ_CASE(DC_IQ2_S)
        R3_IQ_CASE(DC_IQ3_XXS) R3_IQ_CASE(DC_IQ3_S) R3_IQ_CASE(DC_IQ4_XS) R3_IQ_CASE(DC_Q4_K) R3_IQ_CASE(DC_Q8_0)
        NCX_RARE(R3_IQ_CASE(hipiq::DC_R4_IQ3S)) NCX_RARE(R3_IQ_CASE(hipiq::DC_R4_IQ3XXS)) NCX_RARE(R3_IQ_CASE(hipiq::DC_R4_IQ2_32))
        NCX_RARE(R3_IQ_CASE(hipiq::DC_R4_IQ2_16)) NCX_RARE(R3_IQ_CASE(hipiq::DC_R4_IQ1_16)) NCX_RARE(R3_IQ_CASE(hipiq::DC_R4_IQ1_32))
#undef R3_IQ_CASE
        default: return false;
    }
    return r3::launched("IQ trunk GEMV (RDNA3)");
}

template <int CODE>
static void dispatch_gemv_iq_epq_code(
    const uint8_t* raw, const int8_t* xq, const float* xsc, int M, int N, int K, float cs,
    __nv_bfloat16* y, int8_t* yq, float* ysc, cudaStream_t st) {
    with_rows(M, [&](auto m) {
        k_r3_gemv_iq_epq<CODE, decltype(m)::value, true, 2, 16><<<N / 32, 512, 0, st>>>(raw, xq, xsc, M, N, K, cs, y, yq, ysc);
    });
}

// Fused w1 -> (y optional, yq/ysc cached in opposite buffer for immediate w2 with ACT=true)!
static bool launch_gemv_iq_epq(
    int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs,
    __nv_bfloat16* y, bool write_y, cudaStream_t st) {
    if (!trunk_on() || M < 1 || M > 8 || (K & 255) != 0 || K > 12288 || (N & 31) != 0 || N > 12288 || !r3::may_launch()) return false;
    ActSlot* sl = act_slot_for(st);
    if (!sl) return false;
    int src_buf = act_hit_consume(sl, x, M, K, false, 0.0f);
    if (src_buf < 0) {
        src_buf = 0;
        const int nsb = K >> 8;
        k_r3_quant_x<false><<<(M * nsb + 7) / 8, 256, 0, st>>>(x, M, K, 0.0f, sl->xq[0], sl->xsc[0]);
    }
    const int dst_buf = 1 - src_buf;
    __nv_bfloat16* y_dst = write_y ? y : nullptr;
    switch (code) {
#define R3_EPQ_CASE(C) case C: dispatch_gemv_iq_epq_code<C>(raw, sl->xq[src_buf], sl->xsc[src_buf], M, N, K, cs, y_dst, sl->xq[dst_buf], sl->xsc[dst_buf], st); break;
        NCX_RARE(R3_EPQ_CASE(DC_IQ1_S)) NCX_RARE(R3_EPQ_CASE(DC_IQ1_M)) R3_EPQ_CASE(DC_IQ2_XXS) NCX_RARE(R3_EPQ_CASE(DC_IQ2_XS)) R3_EPQ_CASE(DC_IQ2_S)
        R3_EPQ_CASE(DC_IQ3_XXS) R3_EPQ_CASE(DC_IQ3_S) R3_EPQ_CASE(DC_IQ4_XS) R3_EPQ_CASE(DC_Q4_K) R3_EPQ_CASE(DC_Q8_0)
        NCX_RARE(R3_EPQ_CASE(hipiq::DC_R4_IQ3S)) NCX_RARE(R3_EPQ_CASE(hipiq::DC_R4_IQ3XXS)) NCX_RARE(R3_EPQ_CASE(hipiq::DC_R4_IQ2_32))
        NCX_RARE(R3_EPQ_CASE(hipiq::DC_R4_IQ2_16)) NCX_RARE(R3_EPQ_CASE(hipiq::DC_R4_IQ1_16)) NCX_RARE(R3_EPQ_CASE(hipiq::DC_R4_IQ1_32))
#undef R3_EPQ_CASE
        default: return false;
    }
    if (!r3::launched("IQ trunk GEMV+epq (RDNA3)")) return false;
    act_set_tag(sl, y, M, N, true, cs, dst_buf);
    return true;
}

static bool launch_gdp_in6(
    const int codes[4], const uint8_t* const raws[4], const int ns[4],
    const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
    const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st) {
    if (!trunk_on() || M < 1 || M > 8 || (K & 255) != 0 || K > 12288 || !r3::may_launch()) return false;
    ActSlot* sl = act_slot_for(st);
    if (!sl) return false;
    if (K != 3072) return false;  // made for one width: the offsets of the rows are then part of the instructions
    const int rw = 2, wp = M == 1 ? 4 : 8;  // rows per wave, waves per group: with 16 the kernel takes 120 us instead of 64 on a window of 4 rows
    hipiq::GdpIn6 d{};
    int off = 0, g = 0;
    for (int p = 0; p < 6; ++p) {
        if (p < 4) {
            const int c = codes[p];
            if (c != DC_IQ2_XXS && c != DC_IQ2_S && c != DC_IQ3_XXS && c != DC_IQ3_S && c != DC_IQ4_XS && c != DC_Q4_K && c != DC_Q8_0) return false;
            d.raw[p] = raws[p]; d.code[p] = c;
        }
        d.n[p] = p < 4 ? ns[p] : (p == 4 ? n_decay : n_beta);
        d.off[p] = off;
        d.g0[p] = g;
        off += d.n[p];
        const int rpw = (p < 4) ? (wp * rw) : wp;
        g += (d.n[p] + rpw - 1) / rpw;
    }
    d.g0[6] = g;
    d.bf[0] = w_decay; d.bf[1] = w_beta;
    int buf = act_hit_consume(sl, x, M, K, false, 0.0f);
    if (buf < 0) {
        buf = 0;
        const int nsb = K >> 8;
        k_r3_quant_x<false><<<(M * nsb + 7) / 8, 256, 0, st>>>(x, M, K, 0.0f, sl->xq[0], sl->xsc[0]);
    }
    with_rows(M, [&](auto m) {
        constexpr int R = decltype(m)::value, W = R == 1 ? 4 : 8;
        k_r3_gdp_in6<R, 2, 2, W, 3072><<<g, W * 32, 0, st>>>(d, x, sl->xq[buf], sl->xsc[buf], off, dst);
    });
    return r3::launched("GDP in6 (RDNA3)");
}

template <typename OutT, bool WIDE_WRITE>
static bool launch_bf16_impl(
    const __nv_bfloat16* A, const __nv_bfloat16* W, OutT* C, int M, int N, int K,
    float* streams, const __nv_bfloat16* extra, const float* wp, const float* rp, float mf, bool prebaked, cudaStream_t st) {
    if (!router_on() || M < 1 || M > 8 || (K & 7) != 0 || !r3::may_launch()) return false;
    if (M == 1) {
        k_r3_bf16_gemv<OutT, 1, 128, 4, WIDE_WRITE><<<(N + 3) / 4, 128, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked);
    } else {
        const dim3 g((N + 7) / 8);
        switch (M) {
            case 2: k_r3_bf16_gemv<OutT, 2, 256, 2, WIDE_WRITE><<<g, 256, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked); break;
            case 3: k_r3_bf16_gemv<OutT, 3, 256, 2, WIDE_WRITE><<<g, 256, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked); break;
            case 4: k_r3_bf16_gemv<OutT, 4, 256, 2, WIDE_WRITE><<<g, 256, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked); break;
            case 5: k_r3_bf16_gemv<OutT, 5, 256, 2, WIDE_WRITE><<<g, 256, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked); break;
            case 6: k_r3_bf16_gemv<OutT, 6, 256, 2, WIDE_WRITE><<<g, 256, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked); break;
            case 7: k_r3_bf16_gemv<OutT, 7, 256, 2, WIDE_WRITE><<<g, 256, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked); break;
            default: k_r3_bf16_gemv<OutT, 8, 256, 2, WIDE_WRITE><<<g, 256, 0, st>>>(A, W, C, N, K, streams, extra, wp, rp, mf, prebaked); break;
        }
    }
    return r3::launched("BF16 GEMV (RDNA3)");
}

// The same GEMV cut into small work-groups: beside a kernel of another queue that keeps the card full, a group of 8 waves waits for 8 free places in one unit while groups
// of 4 take every place that comes free. A group of one wave takes the first one.
template <int THREADS>
static void launch_bf16_small(const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, int M, int N, int K, cudaStream_t st) {
    const dim3 g((N + THREADS / 32 - 1) / (THREADS / 32));
    switch (M) {
#define R3_SMALL(m, u) case m: k_r3_bf16_gemv<__nv_bfloat16, m, THREADS, u, false><<<g, THREADS, 0, st>>>(A, W, C, N, K, nullptr, nullptr, nullptr, nullptr, 0.0f, false); break;
        R3_SMALL(1, 4) R3_SMALL(2, 2) R3_SMALL(3, 2) R3_SMALL(4, 2) R3_SMALL(5, 2) R3_SMALL(6, 2) R3_SMALL(7, 2) R3_SMALL(8, 2)
#undef R3_SMALL
        default: break;
    }
}
static bool launch_bf16_beside(const __nv_bfloat16* A, const __nv_bfloat16* W, const uint8_t* W8, __nv_bfloat16* C, int M, int N, int K, cudaStream_t st) {
    if (!router_on() || M < 1 || M > 8 || (K & 7) != 0 || !r3::may_launch()) return false;
    if (K != 768) {
        launch_bf16_small<32>(A, W, C, M, N, K, st);
        return r3::launched("BF16 GEMV, small groups (RDNA3)");
    }
    const uint8_t* const w = W8 ? W8 : reinterpret_cast<const uint8_t*>(W);
    auto go = [&](auto m) {
        constexpr int MC = decltype(m)::value;
        if (W8) k_r3_up<MC, true><<<N, 32, 0, st>>>(A, w, C, N);
        else k_r3_up<MC, false><<<N, 32, 0, st>>>(A, w, C, N);
    };
    switch (M) {
#define R3_UP(m) case m: go(std::integral_constant<int, m>{}); break;
        R3_UP(1) R3_UP(2) R3_UP(3) R3_UP(4) R3_UP(5) R3_UP(6) R3_UP(7) R3_UP(8)
#undef R3_UP
        default: break;
    }
    return r3::launched("up projection (RDNA3)");
}

static bool launch_gate_down(
    const __nv_bfloat16* A, const __nv_bfloat16* W1, const __nv_bfloat16* W2, const uint8_t* W2q8,
    float* C1, __nv_bfloat16* C2, __nv_bfloat16* H2, int M, int N1, int N2, int K, cudaStream_t st) {
    if (!router_on() || M < 1 || M > 8 || (K & 7) != 0 || !r3::may_launch()) return false;
    if (M == 1) {
        k_r3_gate_down<1, 128, 4><<<(N1 + N2 + 3) / 4, 128, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K);
    } else {
        const dim3 g((N1 + N2 + 7) / 8);
        switch (M) {
            case 2: k_r3_gate_down<2, 256, 2><<<g, 256, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K); break;
            case 3: k_r3_gate_down<3, 256, 2><<<g, 256, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K); break;
            case 4: k_r3_gate_down<4, 256, 2><<<g, 256, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K); break;
            case 5: k_r3_gate_down<5, 256, 2><<<g, 256, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K); break;
            case 6: k_r3_gate_down<6, 256, 2><<<g, 256, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K); break;
            case 7: k_r3_gate_down<7, 256, 2><<<g, 256, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K); break;
            default: k_r3_gate_down<8, 256, 2><<<g, 256, 0, st>>>(A, W1, W2, W2q8, C1, C2, H2, N1, N2, K); break;
        }
    }
    return r3::launched("gate+down (RDNA3)");
}

static bool launch_moe_router_topk(
    const float* logits, const float* biases, int32_t* ids, float* wts,
    int T, int E, int K, float routed_scale, bool bias_in_score_space, cudaStream_t st, int32_t* h_ids) {
    if (!router_on() || T < 1 || E < 1 || E > 512 || (K != 10 && K != 6 && K != 8) || !r3::may_launch()) return false;
    if (K == 10)     k_r3_moe_router_topk<10><<<T, 256, 0, st>>>(logits, biases, ids, wts, E, routed_scale, bias_in_score_space, h_ids);
    else if (K == 6) k_r3_moe_router_topk<6> <<<T, 256, 0, st>>>(logits, biases, ids, wts, E, routed_scale, bias_in_score_space, h_ids);
    else             k_r3_moe_router_topk<8> <<<T, 256, 0, st>>>(logits, biases, ids, wts, E, routed_scale, bias_in_score_space, h_ids);
    return r3::launched("router top-k (RDNA3)");
}

static bool launch_combine_norm(
    const float* y, const float* wts, const __nv_bfloat16* w, __nv_bfloat16* out,
    int T, int K10, float eps, cudaStream_t st) {
    if (!router_on() || T < 1 || !r3::may_launch()) return false;
    k_r3_combine_norm<<<T, 256, 0, st>>>(y, wts, w, out, K10, eps, 768);
    return r3::launched("combine+norm (RDNA3)");
}

static bool launch_choice(const float* logits, const float* biases, int32_t* ids, float* wts, int T, float routed_scale, float* y, float* hbuf, int32_t* h_ids, uint32_t h_tag,
                          const R3Lookup& look, cudaStream_t st) {
    if (!router_on() || T < 1 || !r3::may_launch()) return false;
    (void)launch_beside(&k_r3_choice<10>, dim3(T), dim3(256), st, reinterpret_cast<const uint2*>(logits), biases, ids, wts, routed_scale, y, hbuf, h_ids, h_tag, look);
    return r3::launched("choice (RDNA3)");
}
static bool launch_sum(const float* y, const float* wts, const __nv_bfloat16* w, __nv_bfloat16* out, int T, float eps, const R3Lookup& look, cudaStream_t st) {
    if (!router_on() || T < 1 || !r3::may_launch()) return false;
    (void)launch_beside(&k_r3_sum, dim3(T), dim3(256), st, reinterpret_cast<const uint32_t*>(y), wts, w, out, eps, 768, look.stop, look.limit_ms);
    return r3::launched("sum of the experts (RDNA3)");
}

static void prep_expert_z(const __nv_bfloat16* z, int T, cudaStream_t st) {
    ZSlot* zs = z_slot_for(st);
    if (!zs) return;
    if (!xdec_on() || T < 2 || T > 8 || !r3::may_launch()) {
        zs->tag_z = nullptr;
        return;
    }
    k_r3_quant_z<<<T, 96, 0, st>>>(z, zs->zq, zs->zsc);
    if (r3::launched("IQ expert quant_z (RDNA3)")) {
        zs->tag_z = z;
        zs->tag_T = T;
    } else {
        zs->tag_z = nullptr;
    }
}

template <int CODE>
static void launch_exp_w1_code(const ExpDesc* tab, const int* ids, const int* pl, int np, const __nv_bfloat16* z,
                               const int8_t* zq, const float* zsc, int K10, float cs, float* hbuf, cudaStream_t st) {
    if (zq) {
        k_r3_expert_iq_w1<CODE, 64, 256, 2, true><<<dim3(4096 / 64, np), 256, 0, st>>>(tab, ids, pl, z, zq, zsc, K10, cs, hbuf);
    } else {
        k_r3_expert_iq_w1<CODE, 64, 256, 2, false><<<dim3(4096 / 64, np), 256, 0, st>>>(tab, ids, pl, z, nullptr, nullptr, K10, cs, hbuf);
    }
}

template <int CODE>
static void launch_exp_w2_code(const ExpDesc* tab, const int* ids, const int* pl, int np, const float* hbuf, float* y, cudaStream_t st) {
    // 0-LDS L2/IC-cached 128t RW2 U4: 96 WGs/pair (matches 96 CUs at T=1, 0 LDS/0 barrier, reuses hot experts in 96 MiB IC!)
    k_r3_expert_iq_w2<CODE, 128, 2, 4><<<dim3(768 / 8, np), 128, 0, st>>>(tab, ids, pl, hbuf, y);
}

static bool try_launch_expert_iq(
    int c1, int c2, const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float cs,
    ExpertScratch& sc, cudaStream_t st, int mode, int cur_T) {
    if (!xdec_on() || np <= 0 || !r3::may_launch()) return false;
    ZSlot* zs = z_slot_for(st);
    const bool use_preq = (zs && zs->tag_z == sc.z && zs->tag_T == cur_T && cur_T >= 2 && cur_T <= 8);
    const int8_t* zq = use_preq ? zs->zq : nullptr;
    const float* zsc = use_preq ? zs->zsc : nullptr;
    if (mode != 2) {
        switch (c1) {
#define R3_XW1(C) case C: launch_exp_w1_code<C>(tab, d_ids, d_pairs, np, sc.z, zq, zsc, K10, cs, sc.h, st); break;
            R3_XW1(DC_IQ1_S) R3_XW1(DC_IQ1_M) R3_XW1(DC_IQ2_XXS) R3_XW1(DC_IQ2_XS) R3_XW1(DC_IQ2_S)
            R3_XW1(DC_IQ3_XXS) R3_XW1(DC_IQ3_S) R3_XW1(DC_IQ4_XS) R3_XW1(DC_Q4_K) R3_XW1(DC_Q8_0)
            R3_XW1(hipiq::DC_R4_IQ3S) R3_XW1(hipiq::DC_R4_IQ3XXS) R3_XW1(hipiq::DC_R4_IQ2_32)
            R3_XW1(hipiq::DC_R4_IQ2_16) R3_XW1(hipiq::DC_R4_IQ1_16) R3_XW1(hipiq::DC_R4_IQ1_32)
#undef R3_XW1
            default: return false;
        }
        if (!r3::launched("IQ expert w1 (RDNA3)")) return false;
    }
    if (g_probe) g_probe("x_w1");
    if (mode != 1) {
        switch (c2) {
#define R3_XW2(C) case C: launch_exp_w2_code<C>(tab, d_ids, d_pairs, np, sc.h, sc.y, st); break;
            R3_XW2(DC_IQ1_S) R3_XW2(DC_IQ1_M) R3_XW2(DC_IQ2_XXS) R3_XW2(DC_IQ2_XS) R3_XW2(DC_IQ2_S)
            R3_XW2(DC_IQ3_XXS) R3_XW2(DC_IQ3_S) R3_XW2(DC_IQ4_XS) R3_XW2(DC_Q4_K) R3_XW2(DC_Q8_0)
            R3_XW2(hipiq::DC_R4_IQ3S) R3_XW2(hipiq::DC_R4_IQ3XXS) R3_XW2(hipiq::DC_R4_IQ2_32)
            R3_XW2(hipiq::DC_R4_IQ2_16) R3_XW2(hipiq::DC_R4_IQ1_16) R3_XW2(hipiq::DC_R4_IQ1_32)
#undef R3_XW2
            default: return false;
        }
        if (!r3::launched("IQ expert w2 (RDNA3)")) return false;
    }
    if (g_probe) g_probe("x_w2");
    return true;
}

static bool launch_gdp_fused_r3(
    const __nv_bfloat16* fused_in, int T,
    __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
    __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
    __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
    const float* A_log, const float* dt_bias, float* ssm_state,
    const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
    int n_heads, float decay_lower_bound, float eps,
    __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
    __nv_bfloat16* v_hist, float* ssm_hist, bool write_state, cudaStream_t st, R3Beside by) {
    if (!gdp_dec_on() || T < 1 || T > 8 || n_heads <= 0 || !r3::may_launch()) return false;
    const int dg = n_heads * 64, buf = by.stop ? 1 : 0;  // beside the input matrices, which still read the other one
    ActSlot* sl = (trunk_on() && (dg & 255) == 0 && dg <= 12288) ? act_slot_for(st) : nullptr;
    auto* const k = write_state ? (sl ? &k_r3_gdp_fused<true, true> : &k_r3_gdp_fused<true, false>) : (sl ? &k_r3_gdp_fused<false, true> : &k_r3_gdp_fused<false, false>);
    if (!write_state) q_hist = k_hist = v_hist = nullptr, ssm_hist = nullptr;
    (void)launch_kernel(by.stop != nullptr, k, dim3(n_heads), dim3(REC_THREADS), st, fused_in, T, q_st, q_w, k_st, k_w, v_st, v_w, A_log, dt_bias, ssm_state, o_norm_w, out,
                        sl ? sl->xq[buf] : nullptr, sl ? sl->xsc[buf] : nullptr, n_heads, decay_lower_bound, eps, q_hist, k_hist, v_hist, ssm_hist, by);
    if (!r3::launched("GDP recurrence (RDNA3)")) return false;
    if (sl) act_set_tag(sl, out, T, dg, false, 0.0f, buf);
    return true;
}

}  // namespace r3dec
}  // namespace ncx
#endif  // STRATA_USE_HIP
