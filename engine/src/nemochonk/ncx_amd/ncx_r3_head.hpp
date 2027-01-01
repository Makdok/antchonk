// ncx_r3_head.hpp - 2-plane Q4_K lm_head (16-row in-place tiles) for RDNA3 (gfx11):
// shared inline format decoders (used by ncx_r3_head.cuh, ncx_r3_draft.cuh, ncx_mtp_kernels.cuh)
// and host state/launch interface (NCX_R3_HEAD, default 1 on gfx11).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "ncx_r3.hpp"
#include "ncx_r3_chance.hpp"

#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#endif

namespace ncx {
namespace r3head {

// ============================================================================
// 16-row in-place 2-plane Q4_K tile layout (K = 3072 -> 12 superblocks):
//   Tile size = 16 * 1728 = 27,648 bytes (exact same byte size & stride as 16 Q4_K rows!).
//   High plane [0 .. 15,359] (15,360 B = 6 pairs x 2,560 B):
//     For pair p = 0..5 (covering superblocks sbi = 2p and 2p+1):
//       +0     (512 B): 32 x u32x4 headers: lanes 0..15 = sbi 2p (rows 0..15), lanes 16..31 = sbi 2p+1 (rows 0..15)
//       +512   (512 B): hi2 of sbi=2p,   quad 0 (ib 0..3)
//       +1024  (512 B): hi2 of sbi=2p,   quad 1 (ib 4..7)
//       +1536  (512 B): hi2 of sbi=2p+1, quad 0 (ib 0..3)
//       +2048  (512 B): hi2 of sbi=2p+1, quad 1 (ib 4..7)
//     Within each 512 B quad (32 lanes x u32x4):
//       lane = h * 16 + tr (tr = row & 15, h = 0 for ib 0,1/4,5, h = 1 for ib 2,3/6,7):
//       u32x4 = {even_ib elems 0..15, even_ib elems 16..31, odd_ib elems 0..15, odd_ib elems 16..31}
//       Each uint32_t packs 16 x 2-bit values: byte b (0..3) holds elems {b, b+4, b+8, b+12} at bit shifts {0, 2, 4, 6}.
//   Low plane [15,360 .. 27,647] (12,288 B = 12 SBs x 1,024 B):
//     For sbi = 0..11:
//       +0     (512 B): lo2 of sbi, quad 0 (ib 0..3)
//       +512   (512 B): lo2 of sbi, quad 1 (ib 4..7)
// ============================================================================
constexpr size_t TILE_BYTES    = 16u * 1728u;  // 27,648 B
constexpr size_t TILE_HI_BYTES = 16u * 960u;   // 15,360 B
constexpr size_t PAIR_BYTES    = 2560u;        // 512 B hdr_pair + 2 * 1024 B hi2
constexpr size_t SB_LO_BYTES   = 1024u;        // 2 * 512 B lo2
constexpr int    HEAD_K        = 3072;
constexpr int    HEAD_NSB      = 12;
constexpr int    MAX_CAND      = 32768;
constexpr int    P1_MAX_BLOCKS = 4096;         // supports vocab up to 524,288

#if defined(STRATA_USE_HIP) && defined(__HIPCC__)

using u32x4_h = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ void decode_q4k_hdr(const u32x4_h& hdr, int ib, float& ws, float& wm) {
    const float d = fp16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float dmin = fp16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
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
    ws = d * static_cast<float>(sc);
    wm = dmin * static_cast<float>(mn);
}

// Header of (row, sbi) from tile16 2-plane layout
__device__ __forceinline__ u32x4_h q4k_2p_hdr(const uint8_t* raw, int row, int sbi) {
    const int tile = row >> 4, tr = row & 15;
    const int p = sbi >> 1, sub = sbi & 1;
    const uint8_t* hpair = raw + static_cast<size_t>(tile) * TILE_BYTES + static_cast<size_t>(p) * PAIR_BYTES;
    return reinterpret_cast<const u32x4_h*>(hpair)[sub * 16 + tr];
}

// Exact 8-element unpacked 4-bit weights (w0, w1) for lane (ib = lane>>2, l = lane&3), matching dec8_r3<DC_Q4_K> bit-for-bit
__device__ __forceinline__ void q4k_2p_dec8(const uint8_t* raw, int row, int sbi, int lane, int& w0, int& w1, float& ws, float& wm) {
    const int ib = lane >> 2, l = lane & 3;
    const int tile = row >> 4, tr = row & 15;
    const int p = sbi >> 1, sub = sbi & 1;
    const uint8_t* htile = raw + static_cast<size_t>(tile) * TILE_BYTES;
    const uint8_t* hpair = htile + static_cast<size_t>(p) * PAIR_BYTES;
    const uint8_t* hsb = hpair + 512 + sub * 1024;
    const uint8_t* lsb = htile + TILE_HI_BYTES + static_cast<size_t>(sbi) * SB_LO_BYTES;

    const u32x4_h hdr = reinterpret_cast<const u32x4_h*>(hpair)[sub * 16 + tr];
    decode_q4k_hdr(hdr, ib, ws, wm);

    const int q_idx = ib >> 2, h_idx = (ib >> 1) & 1;
    const int comp = ((ib & 1) << 1) | (l >> 1);
    const int sh = (l & 1) * 4;
    const size_t qoff = static_cast<size_t>(q_idx) * 512 + static_cast<size_t>(h_idx * 16 + tr) * 16;
    const uint32_t hp = reinterpret_cast<const uint32_t*>(hsb + qoff)[comp];
    const uint32_t lp = reinterpret_cast<const uint32_t*>(lsb + qoff)[comp];
    w0 = static_cast<int>((((hp >> sh) & 0x03030303u) << 2) | ((lp >> sh) & 0x03030303u));
    w1 = static_cast<int>((((hp >> (sh + 2)) & 0x03030303u) << 2) | ((lp >> (sh + 2)) & 0x03030303u));
}

// Reconstruct exact 32-bit word read by ncx_r3_draft.cuh::q4k_dot at `row + sbi * 144 + 16 + lane * 4`
__device__ __forceinline__ uint32_t q4k_2p_draft_word(const uint8_t* raw, int row, int sbi, int lane) {
    const int tile = row >> 4, tr = row & 15;
    const int p = sbi >> 1, sub = sbi & 1;
    const uint8_t* htile = raw + static_cast<size_t>(tile) * TILE_BYTES;
    const uint8_t* hsb = htile + static_cast<size_t>(p) * PAIR_BYTES + 512 + sub * 1024;
    const uint8_t* lsb = htile + TILE_HI_BYTES + static_cast<size_t>(sbi) * SB_LO_BYTES;

    const int q_idx = lane >> 4;         // 0 for b8=0,2; 1 for b8=4,6
    const int h_idx = (lane >> 3) & 1;   // 0 for b8=0,4; 1 for b8=2,6
    const int e4    = lane & 7;          // 0..7 groups of 4 elems within 32-elem sub-block
    const int hi16  = e4 >> 2;           // 0 for 0..15, 1 for 16..31
    const int sh    = (e4 & 3) * 2;
    const size_t qoff = static_cast<size_t>(q_idx) * 512 + static_cast<size_t>(h_idx * 16 + tr) * 16;
    const u32x4_h hp4 = *reinterpret_cast<const u32x4_h*>(hsb + qoff);
    const u32x4_h lp4 = *reinterpret_cast<const u32x4_h*>(lsb + qoff);
    const uint32_t hp_e = hi16 ? hp4.y : hp4.x, lp_e = hi16 ? lp4.y : lp4.x;
    const uint32_t hp_o = hi16 ? hp4.w : hp4.z, lp_o = hi16 ? lp4.w : lp4.z;
    const uint32_t w_e = (((hp_e >> sh) & 0x03030303u) << 2) | ((lp_e >> sh) & 0x03030303u);
    const uint32_t w_o = (((hp_o >> sh) & 0x03030303u) << 2) | ((lp_o >> sh) & 0x03030303u);
    return w_e | (w_o << 4);
}

// Single dequantized float weight for (row, sbi, idx in 0..255) - used by k_mtp_proxy_pack_rows
__device__ __forceinline__ float q4k_2p_dec_elem(const uint8_t* raw, int row, int sbi, int idx) {
    const int ib = idx >> 5, k = idx & 31;
    const int tile = row >> 4, tr = row & 15;
    const int p = sbi >> 1, sub = sbi & 1;
    const uint8_t* htile = raw + static_cast<size_t>(tile) * TILE_BYTES;
    const uint8_t* hpair = htile + static_cast<size_t>(p) * PAIR_BYTES;
    const uint8_t* hsb = hpair + 512 + sub * 1024;
    const uint8_t* lsb = htile + TILE_HI_BYTES + static_cast<size_t>(sbi) * SB_LO_BYTES;

    const u32x4_h hdr = reinterpret_cast<const u32x4_h*>(hpair)[sub * 16 + tr];
    float ws, wm;
    decode_q4k_hdr(hdr, ib, ws, wm);

    const int q_idx = ib >> 2, h_idx = (ib >> 1) & 1;
    const int comp = ((ib & 1) << 1) | (k >> 4);
    const int k16 = k & 15;
    const int bit_sh = (k16 & 3) * 8 + (k16 >> 2) * 2;
    const size_t qoff = static_cast<size_t>(q_idx) * 512 + static_cast<size_t>(h_idx * 16 + tr) * 16;
    const uint32_t hp = reinterpret_cast<const uint32_t*>(hsb + qoff)[comp];
    const uint32_t lp = reinterpret_cast<const uint32_t*>(lsb + qoff)[comp];
    const uint32_t qval = (((hp >> bit_sh) & 3u) << 2) | ((lp >> bit_sh) & 3u);
    return fmaf(ws, static_cast<float>(qval), -wm);
}

// Exact float dot product for 1 lane (8 elems) of superblock sbi - matches iq_lane_dot_sb_f32<DC_Q4_K>
__device__ __forceinline__ float q4k_2p_lane_dot_sb_f32(const uint8_t* raw, int row, int sbi, const float (&xv)[8], int lane) {
    int w0, w1;
    float ws, wm;
    q4k_2p_dec8(raw, row, sbi, lane, w0, w1, ws, wm);
    const uint32_t u0 = static_cast<uint32_t>(w0), u1 = static_cast<uint32_t>(w1);
    float acc = 0.0f, xsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        acc = fmaf(static_cast<float>((u0 >> (8 * k)) & 0xFFu), xv[k], acc);
        xsum += xv[k];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        acc = fmaf(static_cast<float>((u1 >> (8 * k)) & 0xFFu), xv[k + 4], acc);
        xsum += xv[k + 4];
    }
    return fmaf(acc, ws, -wm * xsum);
}

#endif  // STRATA_USE_HIP && __HIPCC__

#if defined(STRATA_USE_HIP)

struct HeadState {
    float xsc_pad[8 * 96];
    float xsum32[8 * 96];
    float x_norm[8];
    float lmax[8];
    float umax[8];
    float gmax[8];
    unsigned long long blk_amax[8][P1_MAX_BLOCKS];
    unsigned long long blk_gmax[8][64];
    uint32_t g_arrived[8];
    uint32_t cand_cnt;
    uint32_t p2_arrived;
    unsigned long long row_best[8];
    uint32_t row_top[8];
    uint32_t rn_max_ord;
    // Lightweight diagnostics (zero overhead, read when NCX_R3_HEAD_STATS=1 or NCX_R3_HEAD_CHECK=1)
    unsigned long long stat_rows;
    unsigned long long stat_cands_sum;
    uint32_t stat_cands_max;
    uint32_t stat_overflows;
    uint32_t stat_max_z_all;   // f_ord(max |exact - approx| / sigma) when NCX_R3_HEAD_CHECK=1
    uint32_t stat_max_z_win;   // f_ord(max |exact - approx| / sigma for winning tokens)
    uint32_t stat_check_miss;  // mismatches vs full matrix when NCX_R3_HEAD_CHECK=1
};

#endif  // STRATA_USE_HIP

}  // namespace r3head

#if defined(STRATA_USE_HIP)
struct R3HeadRoom {
    float* res_norm = nullptr;
    uint32_t* cand_list = nullptr;
    float* cand_val = nullptr;
    r3head::HeadState* state = nullptr;
    int N = 0;
    int K = 0;
    float k_sigma = 9.0f;
    float rn_max = 0.01f;
    bool ready = false;
};

bool r3_head_on();
bool launch_r3_head_init(uint8_t* raw, int N, int K, R3HeadRoom& room, size_t* bytes_out, cudaStream_t st);
void r3_head_print_stats(const R3HeadRoom& room);
bool launch_r3_head_pick(const uint8_t* raw, const R3HeadRoom& room, const __nv_bfloat16* x, int M,
                         float* approx_buf, const Draw& d, uint32_t place,
                         unsigned long long* out, uint32_t tag, cudaStream_t st);
void launch_r3_head_full_gemv_f32(const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float* y, cudaStream_t st);
void launch_r3_head_decode_bf16(const uint8_t* raw, int rows, int cols, __nv_bfloat16* out, cudaStream_t st);
#endif

}  // namespace ncx
