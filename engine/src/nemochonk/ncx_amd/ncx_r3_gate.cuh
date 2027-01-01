// ncx_r3_gate.cuh - matrix products of the reads for RDNA3 (gfx11, wave32): y = x . w^T with BF16 operands and FP32 sums. Empty body on every other card.
//   Router gate (result in FP32): rocBLAS has no WMMA kernel for BF16 x BF16 -> FP32 on gfx1100: it converts to FP32, runs FMAs, and waits for the VRAM and for two barriers every
//   8 values of k. NCX_R3_GATE=0 goes back to it. Same precision here: exact BF16 products, FP32 additions.
//   The other matrices (result rounded to BF16): 50 to 57 thousand billion products per second, and about 30 by rocBLAS. NCX_R3_GEMM=0 goes back to it. An element depends on its
//   row of x and its row of w only, not on the number of rows of the launch nor on the place of w: a read gives the same bits whatever its chunks.
//   Weights decoded for a read are laid out in SLICES: bands of 256 rows, in each the columns by 64, in those row after row, 128 bytes each. A block then reads a slice from 32 KB in a
//   row, where the rows of a matrix 2 to 24 KB apart compete for the same sets of the caches. Long reads run at the power limit of the card: there blocks of 128 x 256, which read the
//   LDS and the memory less for each product, are 7 to 12 % faster than blocks of 96 x 128 without slices.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include "ncx_r3_common.cuh"

namespace ncx {
namespace r3gate {

constexpr int KS = 64;        // values of k per slice: exactly one 128-byte cache line per row, which no other slice reads again
constexpr int LDK = KS + 8;   // 144-byte LDS rows, an ODD number of 16-byte units: the 16 rows of one ds_load_b128 never share a bank

__device__ __forceinline__ void put(float& to, float v) { to = v; }
__device__ __forceinline__ void put(__nv_bfloat16& to, float v) { to = __float2bfloat16_rn(v); }

// One block = 2 WN waves of TM x TN tiles = 32 TM rows of x by 16 TN WN rows of w. blockIdx.x runs first: the blocks that read the same rows of x (by_w = 0) or of w run together and
// share them in the L2.
// The LDS holds one slice: the rows of x, then those of w. While the waves multiply it, the next one travels from the VRAM to their registers.
template <int TM, int TN, int WN, bool SLICES, typename Out>
__global__ void __launch_bounds__(64 * WN) k_r3_gemm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, Out* __restrict__ y, int M, int N, int K, int by_w) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int BM = 32 * TM, BN = 16 * TN * WN, STEP = 8 * WN, LOADS = (BM + BN) / STEP;
    static_assert(BM % STEP == 0 && BN % STEP == 0 && 256 % BN == 0);
    __shared__ __bf16 s[BM + BN][LDK] __attribute__((aligned(16)));
    const int tid = threadIdx.x, wave = tid >> 5, half = (tid >> 4) & 1, l = tid & 15;
    const int m0 = (by_w ? blockIdx.x : blockIdx.y) * BM, n0 = (by_w ? blockIdx.y : blockIdx.x) * BN;

    // This thread moves values col .. col + 7 of the slice for rows row + STEP i of the LDS. Rows past the end read the last one again (SLICES: what fills the last band), nothing stores
    // their products.
    const int row = tid >> 3, col = (tid & 7) * 8;
    unsigned at[LOADS];
    #pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        const int r = row + STEP * i;
        at[i] = (STEP * i < BM ? (unsigned)min(m0 + r, M - 1) * (2u * K) : SLICES ? (unsigned)(n0 >> 8) * (512u * K) + (unsigned)((n0 & 255) + r - BM) * 128u
                                                                                  : (unsigned)min(n0 + r - BM, N - 1) * (2u * K)) + 2 * col;
    }
    r3::u32x4 next[LOADS];
    auto fetch = [&](unsigned k) {  // the 32-bit sum stays here: that is what gives one scalar-base load and one addition per row
        #pragma unroll
        for (int i = 0; i < LOADS; ++i)
            next[i] = *reinterpret_cast<const r3::u32x4g*>(reinterpret_cast<const char*>(STEP * i < BM ? x : w) + (size_t)(at[i] + (SLICES && STEP * i >= BM ? 512u : 2u) * k));
    };

    const __bf16* sa = s[(wave / WN) * 16 * TM + l];
    const __bf16* sb = s[BM + (wave % WN) * 16 * TN + l];
    r3::f32x8 acc[TM][TN] = {};
    fetch(0);
    #pragma unroll 1
    for (int k0 = KS;; k0 += KS) {
        #pragma unroll
        for (int i = 0; i < LOADS; ++i) *reinterpret_cast<r3::u32x4*>(&s[row + STEP * i][col]) = next[i];
        r3::lds_barrier();
        if (k0 < K) fetch(k0);
        #pragma unroll
        for (int k = 0; k < KS; k += 16) {
            r3::Frag a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = r3::frag_lds(sa + 16 * i * LDK + k);
            #pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = r3::frag_lds(sb + 16 * j * LDK + k);
            __builtin_amdgcn_sched_barrier(0);  // all the loads before all the products: fewer waits, fewer registers
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = r3::mma(a[i], b[j], acc[i][j]);
        }
        if (k0 >= K) break;
        r3::lds_barrier();  // every wave has read the slice, the next one may take its place
    }

    // Element r of tile (i, j) is row 16 i + 2 r + half, column 16 j + l of the values of this wave.
    const int m = m0 + (wave / WN) * 16 * TM + half, n = n0 + (wave % WN) * 16 * TN + l;
    Out* out = y + (size_t)m * N + n;
    auto store = [&](bool whole) {
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    if (whole || (m + 16 * i + 2 * r < M && n + 16 * j < N)) put(out[(size_t)(16 * i + 2 * r) * N + 16 * j], acc[i][j][r]);
    };
    if (m0 + BM <= M && n0 + BN <= N) store(true);
    else store(false);
#else
    (void)x; (void)w; (void)y; (void)M; (void)N; (void)K; (void)by_w;
#endif
}

template <int TM, int TN, int WN, bool SLICES, typename Out>
static void launch_blocks(const __nv_bfloat16* x, const __nv_bfloat16* w, Out* y, int M, int N, int K, cudaStream_t st) {
    const unsigned gm = (unsigned)((M + 32 * TM - 1) / (32 * TM)), gn = (unsigned)((N + 16 * TN * WN - 1) / (16 * TN * WN));
    const bool by_w = (size_t)N * K * 2 > (80u << 20);  // w does not stay in the 96 MB cache of the card: it is read once (the input of the recurrence, 114 MB: 4.1 ms instead of 6.5)
    k_r3_gemm<TM, TN, WN, SLICES, Out><<<by_w ? dim3(gm, gn) : dim3(gn, gm), 64 * WN, 0, st>>>(x, w, y, M, N, K, by_w);
}
static bool fits(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int N, int K) {
    // M <= 8: decode rows, the callers keep them on the row-invariant GEMV. A 16-byte load needs an address that is a multiple of 4.
    if (M <= 8 || N < 1 || K < KS || K % KS != 0 || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 3) != 0) return false;
    // Byte offsets are 32-bit in the kernel. 2^41 products take about 50 ms: a longer launch would freeze the display and come near the watchdog of Windows.
    if ((size_t)(M > N ? M : N) * K * 2 > UINT32_MAX || (double)M * N * K > (double)(1ull << 41)) return false;
    return (M > N ? M : N) <= 64 * 65535;  // grid.y stays under 65 536
}

// y[m, n] = x[m, :] . w[n, :], x [M, K] and w [N, K] in BF16, y [M, N], all rows contiguous. false = nothing launched, the caller runs the product of rocBLAS.
template <typename Out>
static bool launch_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, Out* y, int M, int N, int K, int test, int env, const char* what, cudaStream_t st) {
    if (!fits(x, w, M, N, K) || !r3::wanted(test, env) || !r3::may_launch()) return false;
    if (M >= 768 && ((M + 95) / 96) * ((N + 127) / 128) >= 85) launch_blocks<3, 4, 2, false>(x, w, y, M, N, K, st);  // 96 x 128: the fewest LDS reads per product
    else launch_blocks<2, 2, 2, false>(x, w, y, M, N, K, st);                                                         // 64 x 64: few rows, shared more evenly between the 48 WGPs
    return r3::launched(what);
}
static bool launch_gemm_f32(const __nv_bfloat16* x, const __nv_bfloat16* w, float* y, int M, int N, int K, cudaStream_t st) {
    static const int env = r3_env("NCX_R3_GATE");
    return launch_gemm(x, w, y, M, N, K, r3_switch.gate, env, "BF16 product to FP32 (RDNA3)", st);
}
static int gemm_env() {
    static const int env = r3_env("NCX_R3_GEMM");
    return env;
}
static bool launch_gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int N, int K, cudaStream_t st) {
    return launch_gemm(x, w, y, M, N, K, r3_switch.gemm, gemm_env(), "BF16 product to BF16 (RDNA3)", st);
}
// The same product, w in SLICES
static bool launch_gemm_slices(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int N, int K, cudaStream_t st) {
    if (!fits(x, w, M, N, K) || !r3::wanted(r3_switch.gemm, gemm_env()) || !r3::may_launch()) return false;
    // Time of a launch, for a K: a first part, then so much per block. Measured on the matrices of the model for 16 to 4096 rows: 3 % on average from the best shape.
    auto cost = [&](int bm, int bn, float first, float each) { return first + each * (float)(((M + bm - 1) / bm) * ((N + bn - 1) / bn)); };
    const float big = cost(128, 256, 2204.f, 47.5f), mid = cost(64, 128, 720.f, 15.1f), small = cost(64, 64, 371.f, 8.28f);
    if (big < mid && big < small) launch_blocks<4, 4, 4, true>(x, w, y, M, N, K, st);
    else if (mid < small) launch_blocks<2, 4, 2, true>(x, w, y, M, N, K, st);
    else launch_blocks<2, 2, 2, true>(x, w, y, M, N, K, st);
    return r3::launched("BF16 product with weights in slices (RDNA3)");
}
// BF16 rows -> rows `first` and next of a matrix in SLICES. Grid: (cols / 64, rows)
__global__ void k_to_slices(const __nv_bfloat16* __restrict__ rows, int cols, int first, __nv_bfloat16* __restrict__ w) {
    const int row = first + blockIdx.y;
    reinterpret_cast<uint32_t*>(w + (size_t)(row >> 8) * 256 * cols + ((size_t)blockIdx.x * 256 + (row & 255)) * 64)[threadIdx.x] =
        reinterpret_cast<const uint32_t*>(rows + (size_t)blockIdx.y * cols + (size_t)blockIdx.x * 64)[threadIdx.x];
}

}  // namespace r3gate
}  // namespace ncx
