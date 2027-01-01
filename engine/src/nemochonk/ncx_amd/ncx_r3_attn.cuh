// ncx_r3_attn.cuh - the attention of a window of at most 8 tokens, for RDNA3 (gfx11, wave32). Empty bodies on every other card.
//   A token reads the 2048 positions whose index key answers best to its index query, or all of them while there are fewer.
//     k_at_scan    the scores of all the keys. Above DENSE keys it also keeps the candidates of each row: every wave counts the scores of its first tiles in a
//                  histogram of the row, the last one to do so reads in it the threshold that a little more than 2048 keys should reach.
//     k_at_choose  the 2048 best, ties to the lowest position, in ascending order. Exact: when the threshold was too high, it goes through all the scores.
//     k_at_part    a 32nd of the positions of a token: scores, weights, weighted sum of the values.
//     k_at_merge   the 32 sums of each head: the output, and its INT8 copy for the matrix that follows.
//   The bits of a token depend neither on the number of rows of the window nor on the threshold.
#pragma once
#if defined(STRATA_USE_HIP)
#include "ncx_r3_common.cuh"
#include "ncx_r3_wait.cuh"

namespace ncx {
namespace r3attn {

using r3::f32x8;
using r3::u32x4;
typedef float f32x4 __attribute__((ext_vector_type(4)));

constexpr int HEADS = 16, DIM = 256;             // query heads and their dimensions; one key and one value of DIM per position
constexpr int IHEADS = 4, IDIM = 128;            // the same for the index, which chooses the positions
constexpr int WANT = 2048;                       // positions a token reads
constexpr int TILE = 16;                         // keys of a WMMA
constexpr int SCAN_ROWS = 4, SCAN_WAVES = 512;   // rows scored by a launch, and its waves
constexpr int HOLD = 8;                          // tiles whose scores a wave holds while it waits for the threshold
constexpr int BINS = 1024;                       // histogram of the sample: scores from BIN_LO, BIN_PER bins per unit
constexpr float BIN_LO = -32.0f, BIN_PER = 16.0f;
constexpr int DENSE = 4096;                      // up to this many keys every score is a candidate
constexpr int CAND = 4096;                       // candidates k_at_choose takes; more of them: all the scores again
constexpr int CUT_BINS = 2048, PAIRS = 128;
constexpr int PARTS = 32, PART_WAVES = 4, WDIM = DIM / PART_WAVES, STEPS = 4;
constexpr float INDEX_SCALE = 0.044194173824159216f;  // 1 / sqrt(IHEADS * IDIM)
constexpr float SCALE = 0.0625f * 1.4426950408889634f;  // q . k / 16 in powers of two

// What the waves of a scan say to each other, in the memory of the card.
struct Ctl {
    float thr[SCAN_ROWS];
    uint32_t tag, pad0[11];   // thr belongs to the launch of this number
    uint32_t done, pad1[15];  // waves whose sample is counted
};
// Of k_at_choose, for NCX_R3_DSA_STAT: rows, rows that went through all the scores, candidates of the others, and their maximum
struct Stat { uint32_t rows, slow, cand, cand_max; };

__device__ __forceinline__ int first_tile(int wave, int waves, int tiles) { return waves == SCAN_WAVES ? (wave * tiles) >> 9 : wave; }  // waves = min(tiles, SCAN_WAVES)

#if STRATA_HIP_UNSLOTH_WMMA_GFX11
__device__ __forceinline__ unsigned other_half(unsigned x) { return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, true, true); }
__device__ __forceinline__ float other_half(float x) { return __uint_as_float(other_half(__float_as_uint(x))); }
// 32 bytes, the first half in lanes l, the second in lanes l + 16 -> an operand. Each half of the wave puts its own bytes first: the 16 products are then added in another
// order, the same for both operands, and a row of A is always in the same half.
__device__ __forceinline__ r3::Frag both(const u32x4& mine) {
    u32x4 its;
    #pragma unroll
    for (int i = 0; i < 4; ++i) its[i] = other_half(mine[i]);
    return {mine, its};
}
__device__ __forceinline__ u32x4 past(const void* p) { return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p)); }  // does not take the place of what the card keeps in its large cache

// Sum of x over the lanes before this one; `all`: over the wave.
__device__ __forceinline__ uint32_t before(uint32_t x, uint32_t& all) {
    uint32_t s = x;
    s += __builtin_amdgcn_update_dpp(0u, s, 0x111, 0xf, 0xf, false);
    s += __builtin_amdgcn_update_dpp(0u, s, 0x112, 0xf, 0xf, false);
    s += __builtin_amdgcn_update_dpp(0u, s, 0x114, 0xf, 0xf, false);
    s += __builtin_amdgcn_update_dpp(0u, s, 0x118, 0xf, 0xf, false);
    const uint32_t low = __builtin_amdgcn_permlanex16(s, s, 0xffffffffu, 0xffffffffu, true, true);
    s += (threadIdx.x & 16u) != 0u ? low : 0u;
    all = (uint32_t)__builtin_amdgcn_readlane((int)s, 31);
    return s - x;
}
__device__ __forceinline__ uint32_t ballot(bool x) { return __builtin_amdgcn_ballot_w32(x); }
// A float as an integer of the same order
__device__ __forceinline__ uint32_t ordered(uint32_t f) { return (f & 0x80000000u) != 0u ? ~f : f | 0x80000000u; }
#endif

// ---- 1. Scores of all the keys ----
// q [T][4][128], w [T][4], keys [kv][128] -> scores [4][stride], a tile at a time; cand [4][stride] {score, position}, counts [4][SCAN_WAVES]: the candidates of wave i from place
// 16 * its first tile on. sampled: tiles of each wave in the sample; 0: scores only.
template <int M>
__global__ void __launch_bounds__(32) k_at_scan(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ keys, float* __restrict__ scores,
                                                uint2* __restrict__ cand, uint32_t* __restrict__ counts, uint32_t* __restrict__ hist, Ctl* ctl, int p0, int T, int stride, int sampled,
                                                uint32_t tag, uint32_t* stop, uint32_t limit_ms) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int U = (M + 1) / 2;
    const int lane = threadIdx.x & 31, l = lane & 15, h = lane >> 4, me = blockIdx.x, W = gridDim.x;
    const int kv = p0 + T, tiles = (kv + TILE - 1) / TILE;
    const int first = first_tile(me, W, tiles), n = first_tile(me + 1, W, tiles) - first;

    __shared__ __align__(16) float held[HOLD][U][32];

    // Operand A: row 4 t + head of the queries in lanes l and l + 16. c[2 t + u] of a product is then the score of head 2 u + h for token t.
    const int row = min(l & (4 * M - 1), 4 * T - 1);
    r3::Frag qf[IDIM / 16];
    #pragma unroll
    for (int i = 0; i < IDIM / 16; ++i) qf[i] = both(*reinterpret_cast<const u32x4*>(q + row * IDIM + i * 16 + h * 8));
    float wt[M][2];
    #pragma unroll
    for (int t = 0; t < M; ++t)
        #pragma unroll
        for (int u = 0; u < 2; ++u) wt[t][u] = __bfloat162float(w[min(t, T - 1) * IHEADS + 2 * u + h]) * INDEX_SCALE;

    const char* k_rows = reinterpret_cast<const char*>(keys) + h * 16;
    const auto fetch = [&](u32x4 (&v)[IDIM / 16], int i) {
        const char* at = k_rows + (size_t)(unsigned)min((first + i) * TILE + l, kv - 1) * (IDIM * 2);
        #pragma unroll
        for (int k = 0; k < IDIM / 16; ++k) v[k] = past(at + k * 32);
    };
    float thr[U];                  // of rows 2 u + h
    uint32_t got[U];               // their candidates so far
    #pragma unroll
    for (int u = 0; u < U; ++u) { thr[u] = -INFINITY; got[u] = 0; }
    const auto keep = [&](const float (&x)[U], int i) {
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const bool in = x[u] >= thr[u] && x[u] > -INFINITY;
            const uint32_t m = ballot(in), mine = h != 0 ? m >> 16 : m & 0xffffu;
            if (in) cand[(size_t)(unsigned)((2 * u + h) * stride + first * TILE) + got[u] + __popc(mine & ((1u << l) - 1u))] = make_uint2(__float_as_uint(x[u]), (unsigned)((first + i) * TILE + l));
            got[u] += __popc(mine);
        }
    };

    u32x4 next[IDIM / 16];
    fetch(next, 0);
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        r3::Frag k[IDIM / 16];
        #pragma unroll
        for (int j = 0; j < IDIM / 16; ++j) k[j] = both(next[j]);
        if (i + 1 < n) fetch(next, i + 1);
        f32x8 c = {};
        #pragma unroll
        for (int j = 0; j < IDIM / 16; ++j) c = r3::mma(qf[j], k[j], c);

        const int key = (first + i) * TILE + l;
        float s[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float a = fmaf(fmaxf(c[2 * t + 1], 0.0f), wt[t][1], fmaxf(c[2 * t], 0.0f) * wt[t][0]);
            s[t] = t < T && key <= p0 + t ? a + other_half(a) : -INFINITY;
        }
        float x[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            x[u] = h == 0 ? s[2 * u] : 2 * u + 1 < M ? s[min(2 * u + 1, M - 1)] : -INFINITY;
            if (2 * u + h < T) __builtin_nontemporal_store(x[u], scores + (size_t)(unsigned)((2 * u + h) * stride + key));
        }
        if (sampled == 0) continue;

        if (i < sampled) {
            #pragma unroll
            for (int u = 0; u < U; ++u)
                if (x[u] > -INFINITY) (void)atomicAdd(hist + (2 * u + h) * BINS + (int)fminf(fmaxf((x[u] - BIN_LO) * BIN_PER, 0.0f), (float)(BINS - 1)), 1u);
            if (i == min(sampled, n) - 1) {
                __threadfence_system();
                uint32_t turn = 0;
                if (lane == 0) turn = atomicAdd(&ctl->done, 1u);
                if (r3wait::same(turn) == (uint32_t)W - 1u) {  // the last one: everybody's sample is counted
                    __threadfence_system();
                    #pragma unroll 1
                    for (int t = 0; t < T; ++t) {
                        u32x4* at = reinterpret_cast<u32x4*>(hist + t * BINS + (31 - lane) * (BINS / 32));  // the first lanes have the highest scores
                        u32x4 b[BINS / 128];
                        uint32_t sum = 0, all;
                        #pragma unroll
                        for (int j = 0; j < BINS / 128; ++j) { b[j] = at[j]; sum += b[j][0] + b[j][1] + b[j][2] + b[j][3]; }
                        uint32_t above = before(sum, all);
                        const float want = (float)min(WANT, p0 + t + 1), share = (float)(W * sampled * TILE) / (float)(p0 + t + 1);
                        const uint32_t rank = (uint32_t)(share >= 1.0f ? want : want * share + 4.0f * sqrtf(want * share) + 4.0f);
                        int bin = -1;
                        #pragma unroll
                        for (int j = BINS / 32 - 1; j >= 0; --j) {
                            const uint32_t to = above + b[j >> 2][j & 3];
                            if (above < rank && to >= rank) bin = (31 - lane) * (BINS / 32) + j;
                            above = to;
                        }
                        const bool none = ballot(bin >= 0) == 0u;
                        if (bin >= 0 || (none && lane == 0)) ctl->thr[t] = bin > 0 ? BIN_LO + (float)bin * (1.0f / BIN_PER) : -INFINITY;
                        #pragma unroll
                        for (int j = 0; j < BINS / 128; ++j) at[j] = u32x4{0u, 0u, 0u, 0u};
                    }
                    if (lane == 0) ctl->done = 0u;
                    __threadfence_system();
                    if (lane == 0) r3wait::put(ctl->tag, tag);
                }
            }
        }
        if (i < HOLD) {
            #pragma unroll
            for (int u = 0; u < U; ++u) held[i][u][lane] = x[u];
            if (i != min(HOLD, n) - 1) continue;
            r3wait::Patience patience(stop, limit_ms, r3wait::WHO_SCAN);
            while (r3wait::poll32(&ctl->tag) != tag)
                if (patience.over()) return;
            const uint64_t a = r3wait::poll64(&ctl->thr[0]), b = r3wait::poll64(&ctl->thr[2]);
            thr[0] = __uint_as_float((uint32_t)(h != 0 ? a >> 32 : a));
            if constexpr (U > 1) thr[1] = __uint_as_float((uint32_t)(h != 0 ? b >> 32 : b));
            r3::wave_fence();
            #pragma unroll 1
            for (int j = 0; j <= i; ++j) {
                float y[U];
                #pragma unroll
                for (int u = 0; u < U; ++u) y[u] = held[j][u][lane];
                keep(y, j);
            }
        } else {
            keep(x, i);
        }
    }
    if (sampled != 0 && l == 0) {
        #pragma unroll
        for (int u = 0; u < U; ++u) counts[(2 * u + h) * SCAN_WAVES + me] = got[u];
    }
#else
    (void)q; (void)w; (void)keys; (void)scores; (void)cand; (void)counts; (void)hist; (void)ctl; (void)p0; (void)T; (void)stride; (void)sampled; (void)tag; (void)stop; (void)limit_ms;
#endif
}

// ---- 2. The 2048 best of a row ----
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
// The entries of this lane, four at a time: from the LDS, or from the memory when they do not fit there. f(score, its number)
template <bool FAR, class F>
__device__ __forceinline__ void each(const u32x4* in, int begin, int per, int n, F&& f) {
    constexpr int A = FAR ? 8 : 1;
    #pragma unroll 1
    for (int b = 0; b < per; b += 4 * A) {
        u32x4 v[A];
        #pragma unroll
        for (int a = 0; a < A; ++a) v[a] = in[(begin + b) / 4 + a];
        #pragma unroll
        for (int a = 0; a < A; ++a)
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int e = begin + b + 4 * a + k;
                if (e < n && (!FAR || e < begin + per)) f(v[a][k], e);
            }
    }
}
struct Cut { uint32_t bin, above, members, pad; };
#endif

__global__ void __launch_bounds__(128) k_at_choose(const float* __restrict__ scores, const uint2* __restrict__ cand, const uint32_t* __restrict__ counts, const Ctl* __restrict__ ctl,
                                                   int32_t* __restrict__ list, Stat* stat, int p0, int kv, int stride, int sampled) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = blockIdx.x, me = threadIdx.x & 127, lane = me & 31, w = __builtin_amdgcn_readfirstlane(me >> 5);
    const int seen = p0 + t + 1, want = min(WANT, seen), tiles = (kv + TILE - 1) / TILE, waves = min(tiles, SCAN_WAVES);

    __shared__ __align__(16) uint32_t s_val[2 * CAND];                     // scores, and from CAND on the positions of the candidates
    __shared__ __align__(16) uint32_t s_hist[CUT_BINS];                    // also: the scan wave of each candidate, then the list
    __shared__ __align__(16) uint32_t s_pre[SCAN_WAVES];
    __shared__ __align__(16) uint32_t s_mem[PAIRS];
    __shared__ __align__(16) uint32_t s_all[PART_WAVES];
    __shared__ __align__(16) Cut s_cut;
    __shared__ uint32_t s_n, s_min, s_max;

    // Sum of x over the threads before this one
    const auto ahead_of = [&](uint32_t x, uint32_t& total) {
        uint32_t all;
        uint32_t b = before(x, all);
        r3::lds_barrier();  // everybody has read s_all
        s_all[w] = all;
        r3::lds_barrier();
        total = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const uint32_t a = s_all[i]; if (i < w) b += a; total += a; }
        return b;
    };
    const auto clear_hist = [&]() {
        #pragma unroll
        for (int i = 0; i < CUT_BINS / 512; ++i) reinterpret_cast<u32x4*>(s_hist)[me * (CUT_BINS / 512) + i] = u32x4{0u, 0u, 0u, 0u};
    };
    clear_hist();
    if (me == 0) { s_n = 0u; s_min = 0xffffffffu; s_max = 0u; s_cut = Cut{0u, 0u, 0u, 0u}; }

    // The entries: n of them, this thread has `per` from number `begin` on.
    int n = seen, per, begin;
    bool far = seen > DENSE, listed = false;  // listed: the entries are candidates, their positions are in s_val
    uint32_t nc = 0;
    if (sampled != 0) {
        u32x4 c = reinterpret_cast<const u32x4*>(counts + t * SCAN_WAVES)[me];
        #pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = 4 * me + i < waves ? c[i] : 0u;
        uint32_t b = ahead_of(c[0] + c[1] + c[2] + c[3], nc);
        if (nc >= (uint32_t)want && nc <= (uint32_t)CAND) {
            far = false;
            listed = true;
            n = (int)nc;
            uint16_t* own = reinterpret_cast<uint16_t*>(s_hist);  // at the first candidate of a scan wave, the number of this wave
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_pre[4 * me + i] = b;
                if (c[i] != 0u) own[b] = (uint16_t)(4 * me + i);
                b += c[i];
            }
            r3::lds_barrier();
            per = (((n + 127) >> 7) + 7) & ~7;
            begin = me * per;
            const int from = min(begin, n - 1);
            int m = 0;
            #pragma unroll 1
            for (int step = SCAN_WAVES / 2; step != 0; step >>= 1)
                if (s_pre[m + step] <= (uint32_t)from) m += step;
            uint2 got[CAND / 128];
            #pragma unroll
            for (int j = 0; j < CAND / 1024; ++j) {
                if (8 * j >= per) break;
                const u32x4 o = reinterpret_cast<const u32x4*>(s_hist)[(begin >> 3) + j];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    m = max(m, (int)(k & 1 ? o[k >> 1] >> 16 : o[k >> 1] & 0xffffu));
                    const int e = min(begin + 8 * j + k, n - 1);
                    got[8 * j + k] = cand[(size_t)(unsigned)(t * stride + first_tile(m, waves, tiles) * TILE + e - (int)s_pre[m])];
                }
            }
            #pragma unroll
            for (int j = 0; j < CAND / 512; ++j) {
                if (4 * j >= per) break;
                reinterpret_cast<u32x4*>(s_val)[(begin >> 2) + j] = u32x4{got[4 * j].x, got[4 * j + 1].x, got[4 * j + 2].x, got[4 * j + 3].x};
                reinterpret_cast<u32x4*>(s_val + CAND)[(begin >> 2) + j] = u32x4{got[4 * j].y, got[4 * j + 1].y, got[4 * j + 2].y, got[4 * j + 3].y};
            }
            r3::lds_barrier();
            clear_hist();
        }
    }
    const u32x4* row = reinterpret_cast<const u32x4*>(scores + (size_t)(unsigned)(t * stride));
    if (!listed) {
        per = (((n + 127) >> 7) + 3) & ~3;
        begin = me * per;
        if (!far) {
            u32x4 got[DENSE / 512];
            #pragma unroll
            for (int j = 0; j < DENSE / 512; ++j) {
                if (4 * j >= per) break;
                got[j] = row[min((begin >> 2) + j, (stride >> 2) - 1)];
            }
            #pragma unroll
            for (int j = 0; j < DENSE / 512; ++j) {
                if (4 * j >= per) break;
                if ((begin >> 2) + j < DENSE / 4) reinterpret_cast<u32x4*>(s_val)[(begin >> 2) + j] = got[j];
            }
        }
    }
    const float lo = listed ? ctl->thr[t] : -32.0f, scale = listed ? 512.0f : 32.0f;
    r3::lds_barrier();
    const auto go = [&](auto&& f) {
        if (far) each<true>(row, begin, per, n, f);
        else each<false>(reinterpret_cast<const u32x4*>(s_val), begin, per, n, f);
    };
    // The place, in s_hist, of the entry of rank `rank` (from 1)
    const auto find = [&](uint32_t rank) {
        u32x4 b[CUT_BINS / 512];
        uint32_t sum = 0, total;
        #pragma unroll
        for (int i = 0; i < CUT_BINS / 512; ++i) { b[i] = reinterpret_cast<const u32x4*>(s_hist)[me * (CUT_BINS / 512) + i]; sum += b[i][0] + b[i][1] + b[i][2] + b[i][3]; }
        uint32_t above = ahead_of(sum, total);
        #pragma unroll
        for (int i = 0; i < CUT_BINS / 128; ++i) {
            const uint32_t c = b[i >> 2][i & 3];
            if (above < rank && above + c >= rank) s_cut = Cut{(uint32_t)(me * (CUT_BINS / 128) + i), above, c, 0u};
            above += c;
        }
        r3::lds_barrier();
        return Cut{s_cut.bin, s_cut.above, s_cut.members, 0u};
    };

    // First a histogram of the scores, the highest in place 0
    const auto place = [&](uint32_t v) { return (uint32_t)(CUT_BINS - 1) - (uint32_t)(int)fminf(fmaxf((__uint_as_float(v) - lo) * scale, 0.0f), (float)(CUT_BINS - 1)); };
    go([&](uint32_t v, int) { (void)atomicAdd(&s_hist[place(v)], 1u); });
    r3::lds_barrier();
    Cut cut = find((uint32_t)want);
    uint32_t rank = (uint32_t)want - cut.above, members = cut.members;

    // The entry of this rank is among the `members` of one place. Few of them: they go to s_mem. Else: histograms of their bits, each 2048 times finer than the one before.
    uint32_t v_min = 0xffffffffu, v_max = 0u;
    go([&](uint32_t v, int) {
        if (place(v) != cut.bin) return;
        const uint32_t o = ordered(v);
        v_min = min(v_min, o);
        v_max = max(v_max, o);
        if (members <= (uint32_t)PAIRS) s_mem[atomicAdd(&s_n, 1u) & (PAIRS - 1)] = o;
    });
    uint32_t edge = 0, take = 0;  // the entries above `edge`, and the first `take` of those equal to it
    if (members > (uint32_t)PAIRS) {
        (void)atomicMin(&s_min, v_min);
        (void)atomicMax(&s_max, v_max);
        r3::lds_barrier();
        uint32_t from = s_min, to = s_max;
        #pragma unroll 1
        for (int pass = 0; pass < 4 && from < to && members > (uint32_t)PAIRS; ++pass) {
            const int shift = max(0, 21 - __clz(to - from));
            r3::lds_barrier();
            clear_hist();
            r3::lds_barrier();
            go([&](uint32_t v, int) { const uint32_t o = ordered(v); if (o >= from && o <= to) (void)atomicAdd(&s_hist[(to - o) >> shift], 1u); });
            r3::lds_barrier();
            cut = find(rank);
            rank -= cut.above;
            members = cut.members;
            to -= cut.bin << shift;
            from = max(from, to - min(to, (1u << shift) - 1u));
        }
        edge = from; take = rank;
        if (from < to) {
            go([&](uint32_t v, int) { const uint32_t o = ordered(v); if (o >= from && o <= to) s_mem[atomicAdd(&s_n, 1u) & (PAIRS - 1)] = o; });
            members = min(members, (uint32_t)PAIRS);
        } else {
            members = 0;
        }
    }
    r3::lds_barrier();
    if (members != 0u) {
        if ((uint32_t)me < members) {
            const uint32_t x = s_mem[me];
            uint32_t above = 0, same = 0;
            #pragma unroll 1
            for (uint32_t i = 0; i < members; i += 4) {
                const u32x4 y = reinterpret_cast<const u32x4*>(s_mem)[i >> 2];
                #pragma unroll
                for (uint32_t k = 0; k < 4; ++k)
                    if (i + k < members) { above += y[k] > x; same += y[k] == x; }
            }
            if (above < rank && above + same >= rank) { s_cut.bin = x; s_cut.above = rank - above; }
        }
        r3::lds_barrier();
        edge = s_cut.bin; take = s_cut.above;
    }

    // The list
    uint32_t over = 0, equal = 0, total;
    go([&](uint32_t v, int) { const uint32_t o = ordered(v); over += o > edge; equal += o == edge; });
    const uint32_t eq_before = ahead_of(equal, total);
    uint32_t ties = take > eq_before ? min(take - eq_before, equal) : 0u;
    uint32_t at = ahead_of(over + ties, total);
    r3::lds_barrier();
    go([&](uint32_t v, int e) {
        const uint32_t o = ordered(v);
        bool in = o > edge;
        if (o == edge && ties != 0u) { in = true; --ties; }
        if (in) { s_hist[at & (CUT_BINS - 1)] = listed ? s_val[CAND + (e & (CAND - 1))] : (uint32_t)e; ++at; }
    });
    r3::lds_barrier();
    #pragma unroll
    for (int i = 0; i < WANT / 512; ++i) {
        u32x4 x = reinterpret_cast<const u32x4*>(s_hist)[me * (WANT / 512) + i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = me * (WANT / 128) + 4 * i + k < want ? x[k] : 0xffffffffu;
        reinterpret_cast<u32x4*>(list + t * WANT)[me * (WANT / 512) + i] = x;
    }
    if (stat != nullptr && me == 0) {
        (void)atomicAdd(&stat->rows, 1u);
        if (far) (void)atomicAdd(&stat->slow, 1u);
        else { (void)atomicAdd(&stat->cand, (uint32_t)n); (void)atomicMax(&stat->cand_max, (uint32_t)n); }
    }
#else
    (void)scores; (void)cand; (void)counts; (void)ctl; (void)list; (void)stat; (void)p0; (void)kv; (void)stride; (void)sampled;
#endif
}

// ---- 3. A 32nd of the positions of a token ----
// Weights relative to the largest score of the part. sums [T][HEADS][PARTS][DIM], scales [T][PARTS][HEADS] {that score in powers of two, sum of the weights}
template <bool LISTED>
__global__ void __launch_bounds__(PART_WAVES * 32) k_at_part(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
                                                             const int32_t* __restrict__ list, float* __restrict__ sums, float2* __restrict__ scales, int p0) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = blockIdx.x / PARTS, part = blockIdx.x % PARTS, lane = threadIdx.x & 31, l = lane & 15, h = lane >> 4;
    const int w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int n = LISTED ? min(p0 + t + 1, WANT) : p0 + t + 1, chunk = ((n + PARTS - 1) / PARTS + TILE - 1) & ~(TILE - 1);
    const int from = part * chunk, have = min(chunk, n - from);
    if (have <= 0) return;
    const int steps = (have + TILE - 1) / TILE;

    __shared__ __align__(16) f32x4 s_part[STEPS][PART_WAVES][2][32];            // the scores over the dimensions of each wave
    __shared__ __align__(16) unsigned char s_v[PART_WAVES][WDIM / 8][9][2 * TILE];  // the values of a tile by dimension, see ValueTile in ncx_r3_mqa.cuh

    const int g = lane >> 3, slot = lane & 7;
    r3::Frag qf[WDIM / 16];
    const char* q_rows = reinterpret_cast<const char*>(q + (size_t)(unsigned)(t * (HEADS * DIM)) + l * DIM + w * WDIM) + h * 16;
    #pragma unroll
    for (int i = 0; i < WDIM / 16; ++i) qf[i] = both(*reinterpret_cast<const u32x4*>(q_rows + i * 32));

    // All the loads of the part are on their way together.
    int ik[STEPS];
    u32x4 iv[STEPS];
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const int a = from + min(s, steps - 1) * TILE;
        if constexpr (LISTED) {
            ik[s] = list[(unsigned)(t * WANT + a + l)];
            iv[s] = *reinterpret_cast<const u32x4*>(list + (unsigned)(t * WANT + a + 4 * g));
        } else {
            ik[s] = min(a + l, n - 1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) iv[s][i] = (unsigned)min(a + 4 * g + i, n - 1);
        }
    }
    u32x4 k[STEPS][WDIM / 16], v[STEPS][4];
    const char* k_rows = reinterpret_cast<const char*>(k_cache) + w * (WDIM * 2) + h * 16;
    const char* v_rows = reinterpret_cast<const char*>(v_cache) + w * (WDIM * 2) + slot * 16;
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        if (s >= steps) break;
        const char* at = k_rows + (size_t)(unsigned)max(ik[s], 0) * (DIM * 2);
        #pragma unroll
        for (int i = 0; i < WDIM / 16; ++i) k[s][i] = past(at + i * 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[s][i] = past(v_rows + (size_t)(unsigned)max((int)iv[s][i], 0) * (DIM * 2));
    }
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        if (s >= steps) break;
        f32x8 c = {};                              // c[r]: key 2 r + h, head l
        #pragma unroll
        for (int i = 0; i < WDIM / 16; ++i) c = r3::mma(both(k[s][i]), qf[i], c);
        s_part[s][w][0][lane] = c.lo;
        s_part[s][w][1][lane] = c.hi;
    }
    r3::lds_barrier();

    f32x8 x[STEPS];
    float top = -INFINITY;
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        if (s >= steps) break;
        x[s].lo = (s_part[s][0][0][lane] + s_part[s][1][0][lane]) + (s_part[s][2][0][lane] + s_part[s][3][0][lane]);
        x[s].hi = (s_part[s][0][1][lane] + s_part[s][1][1][lane]) + (s_part[s][2][1][lane] + s_part[s][3][1][lane]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            x[s][r] = s * TILE + 2 * r + h < have ? x[s][r] * SCALE : -INFINITY;
            top = fmaxf(top, x[s][r]);
        }
    }
    top = fmaxf(top, other_half(top));

    f32x8 acc[WDIM / 16] = {};                     // acc[j][r]: head 2 r + h, dimension 16 j + l of the wave
    float den = 0.0f;
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        if (s >= steps) break;
        r3::wave_fence();
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const unsigned pick = d & 1 ? 0x07060302u : 0x05040100u;
            uint2 y;
            y.x = __builtin_amdgcn_perm(v[s][1][d >> 1], v[s][0][d >> 1], pick);
            y.y = __builtin_amdgcn_perm(v[s][3][d >> 1], v[s][2][d >> 1], pick);
            *reinterpret_cast<uint2*>(&s_v[w][slot][d][8 * g]) = y;
        }
        r3::wave_fence();
        // Each weight as the exact sum of three BF16, as in k_r3_mqa
        u32x4 hi[2], mid[2], lo[2];
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p = exp2f(x[s][r] - top);
            sum = r == 0 ? p : sum + p;
            const unsigned a = __float_as_uint(p) + 0x8000u;
            const float left = p - __uint_as_float(a & 0xffff0000u);
            const unsigned b = __float_as_uint(left) + 0x8000u, c3 = __float_as_uint(left - __uint_as_float(b & 0xffff0000u)) + 0x8000u;
            const unsigned mine = __builtin_amdgcn_perm(a, b, 0x07060302u), its = other_half(mine);
            hi[r >> 2][r & 3] = __builtin_amdgcn_perm(its, mine, h ? 0x03020706u : 0x07060302u);
            mid[r >> 2][r & 3] = __builtin_amdgcn_perm(its, mine, h ? 0x01000504u : 0x05040100u);
            lo[r >> 2][r & 3] = __builtin_amdgcn_perm(other_half(c3), c3, h ? 0x03020706u : 0x07060302u);
        }
        den += sum;
        const r3::Frag p_hi = {hi[0], hi[1]}, p_mid = {mid[0], mid[1]}, p_lo = {lo[0], lo[1]};
        #pragma unroll
        for (int j = 0; j < WDIM / 16; ++j) {
            const r3::Frag vt = r3::frag_lds(s_v[w][2 * j + (l >> 3)][l & 7]);
            acc[j] = r3::mma(p_hi, vt, acc[j]);
            acc[j] = r3::mma(p_mid, vt, acc[j]);
            acc[j] = r3::mma(p_lo, vt, acc[j]);
        }
    }
    den += other_half(den);
    if (w == 0 && h == 0) scales[(t * PARTS + part) * HEADS + l] = make_float2(top, den);
    float* o = sums + (unsigned)((t * (HEADS * PARTS) + part) * DIM + w * WDIM + l);
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        #pragma unroll
        for (int j = 0; j < WDIM / 16; ++j) o[(unsigned)((2 * r + h) * (PARTS * DIM) + 16 * j)] = acc[j][r];
#else
    (void)q; (void)k_cache; (void)v_cache; (void)list; (void)sums; (void)scales; (void)p0;
#endif
}

// ---- 4. The output ----
// A wave has half a head: out [T][HEADS * DIM], and by groups of 32 values xq = the values in units of xsc, the rule of k_r3_quant_x.
template <bool LISTED>
__global__ void __launch_bounds__(32) k_at_merge(const float* __restrict__ sums, const float2* __restrict__ scales, __nv_bfloat16* __restrict__ out, int8_t* __restrict__ xq,
                                                 float* __restrict__ xsc, int p0) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int lane = threadIdx.x & 31, t = blockIdx.x / (2 * HEADS), half = blockIdx.x % (2 * HEADS), head = half >> 1, d = (half & 1) * (DIM / 2) + lane * 4;
    const int n = LISTED ? min(p0 + t + 1, WANT) : p0 + t + 1, chunk = ((n + PARTS - 1) / PARTS + TILE - 1) & ~(TILE - 1), parts = (n + chunk - 1) / chunk;

    __shared__ __align__(16) float s_w[PARTS];
    const float* in = sums + (unsigned)((t * HEADS + head) * (PARTS * DIM) + d);
    f32x4 x[PARTS];
    #pragma unroll
    for (int p = 0; p < PARTS; ++p) {  // no break in these loops: x would live in memory
        x[p] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p < parts) x[p] = *reinterpret_cast<const f32x4*>(in + p * DIM);
    }
    const float2 mine = scales[(t * PARTS + min(lane, parts - 1)) * HEADS + head];
    float top = mine.x;
    top = fmaxf(top, r3::swap_xor<1>(top));
    top = fmaxf(top, r3::swap_xor<2>(top));
    top = fmaxf(top, r3::swap_xor<4>(top));
    top = fmaxf(top, r3::swap_xor<8>(top));
    top = fmaxf(top, other_half(top));
    const float wt = lane < parts ? exp2f(mine.x - top) : 0.0f;
    s_w[lane] = wt;
    float den = wt * (lane < parts ? mine.y : 0.0f);
    den += r3::swap_xor<1>(den);
    den += r3::swap_xor<2>(den);
    den += r3::swap_xor<4>(den);
    den += r3::swap_xor<8>(den);
    den += other_half(den);
    r3::wave_fence();
    f32x4 y = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int p = 0; p < PARTS; p += 4) {
        const f32x4 a = *reinterpret_cast<const f32x4*>(s_w + p);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            if (p + i < parts)
                #pragma unroll
                for (int c = 0; c < 4; ++c) y[c] = fmaf(x[p + i][c], a[i], y[c]);
    }
    const float inv_den = den > 0.0f ? 1.0f / den : 0.0f;
    unsigned b[4];
    float m = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        b[c] = __bfloat16_as_ushort(__float2bfloat16_rn(y[c] * inv_den));
        y[c] = __uint_as_float(b[c] << 16);
        m = fmaxf(m, fabsf(y[c]));
    }
    const int at = (t * HEADS + head) * DIM + d;
    *reinterpret_cast<uint2*>(out + (unsigned)at) = make_uint2(b[0] | b[1] << 16, b[2] | b[3] << 16);
    m = fmaxf(m, r3::swap_xor<1>(m));
    m = fmaxf(m, r3::swap_xor<2>(m));
    m = fmaxf(m, r3::swap_xor<4>(m));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned z = 0u;
    #pragma unroll
    for (int c = 0; c < 4; ++c) z |= (unsigned)(max(-127, min(127, __float2int_rn(y[c] * inv))) & 0xff) << (8 * c);
    *reinterpret_cast<unsigned*>(xq + (unsigned)at) = z;
    if ((lane & 7) == 0) xsc[(unsigned)at >> 5] = m > 0.0f ? m * (1.0f / 127.0f) : 0.0f;
#else
    (void)sums; (void)scales; (void)out; (void)xq; (void)xsc; (void)p0;
#endif
}

// ---- Launch ----
static bool on() {
    static const bool v = r3_env("NCX_R3_ATTN") != 0 && r3::card_ok();
    return v;
}
struct Slot {
    cudaStream_t st = nullptr;
    uint32_t *h_stop = nullptr, *d_stop = nullptr;  // for the windows that do not bring their own (R3Beside)
    Ctl* ctl = nullptr;
    uint32_t* hist = nullptr;    // [SCAN_ROWS][BINS], zero between two launches
    uint32_t* counts = nullptr;  // [SCAN_ROWS][SCAN_WAVES]
    Stat* stat = nullptr;
    uint32_t tag = 0;
};
constexpr int SLOTS = 4;
static Slot g_slots[SLOTS];
static int g_slots_n = 0;

static Slot* slot_for(cudaStream_t st) {
    for (int i = 0; i < g_slots_n; ++i)
        if (g_slots[i].st == st) return &g_slots[i];
    if (g_slots_n >= SLOTS) return nullptr;
    Slot s;
    s.st = st;
    const size_t hist = (size_t)SCAN_ROWS * BINS * 4, counts = (size_t)SCAN_ROWS * SCAN_WAVES * 4;
    char* p = nullptr;
    if (cudaMalloc(&p, sizeof(Ctl) + hist + counts + sizeof(Stat)) != cudaSuccess || cudaMemset(p, 0, sizeof(Ctl) + hist + counts + sizeof(Stat)) != cudaSuccess) {
        if (p) (void)cudaFree(p);
        (void)cudaGetLastError();
        return nullptr;
    }
    s.ctl = reinterpret_cast<Ctl*>(p);
    s.hist = reinterpret_cast<uint32_t*>(p + sizeof(Ctl));
    s.counts = reinterpret_cast<uint32_t*>(p + sizeof(Ctl) + hist);
    s.stat = reinterpret_cast<Stat*>(p + sizeof(Ctl) + hist + counts);
    void *h = nullptr, *d = nullptr;
    if (cudaHostAlloc(&h, 64, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        (void)cudaFree(p);
        (void)cudaGetLastError();
        return nullptr;
    }
    s.h_stop = static_cast<uint32_t*>(h);
    s.d_stop = static_cast<uint32_t*>(d);
    *s.h_stop = 0;
    return &(g_slots[g_slots_n++] = s);
}

static void init_slots(cudaStream_t st0, cudaStream_t st1) {
    if (!on()) return;
    (void)slot_for(st0);
    if (st1 != st0) (void)slot_for(st1);
    if (std::getenv("NCX_R3_DSA_STAT") == nullptr || std::atoi(std::getenv("NCX_R3_DSA_STAT")) == 0) return;
    static bool once = false;
    if (!once) std::atexit([] {
        for (int i = 0; i < g_slots_n; ++i) {
            Stat s{};
            if (cudaMemcpy(&s, g_slots[i].stat, sizeof(s), cudaMemcpyDeviceToHost) == cudaSuccess && s.rows != 0)
                std::fprintf(stderr, "[ncx] attention: %u rows, %u through all the scores, %.0f candidates on average, %u at most\n", s.rows, s.slow, (double)s.cand / std::max(1u, s.rows - s.slow), s.cand_max);
        }
    });
    once = true;
}

static int sample_tiles(int tiles) { return std::min(HOLD, std::max(1, tiles / SCAN_WAVES / 8)); }

// list [T][WANT]: the positions of each token, in ascending order, then -1. scores: at least 12 floats per key.
static bool launch_choose(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys, float* scores, size_t scores_elems, int32_t* list, int p0, int T, R3Beside b,
                          cudaStream_t st) {
    const int top = p0 + T, stride = (top + TILE - 1) & ~(TILE - 1);
    if (!on() || T < 1 || T > 8 || p0 < 0 || top > (1 << 21) || (size_t)stride * 12 > scores_elems || !r3::may_launch()) return false;
    Slot* s = slot_for(st);
    if (!s) return false;
    if (*static_cast<volatile uint32_t*>(s->h_stop) != 0u) {
        std::fprintf(stderr, "[ncx] attention: a wave waited in vain for the threshold of its row\n");
        std::exit(9);
    }
    if (b.stop == nullptr) b = R3Beside{s->d_stop, 1200};
    static const bool count = std::getenv("NCX_R3_DSA_STAT") && std::atoi(std::getenv("NCX_R3_DSA_STAT")) != 0;
    Stat* stat = count ? s->stat : nullptr;
    for (int t = 0; t < T; t += SCAN_ROWS) {
        const int rows = std::min(SCAN_ROWS, T - t), from = p0 + t, kv = from + rows, tiles = (kv + TILE - 1) / TILE, W = std::min(tiles, SCAN_WAVES);
        const int sampled = kv > DENSE ? sample_tiles(tiles) : 0;
        uint2* cand = reinterpret_cast<uint2*>(scores + (size_t)stride * 4);
        const __nv_bfloat16 *qt = q + (size_t)t * IHEADS * IDIM, *wt = w + (size_t)t * IHEADS;
        ++s->tag;
        if (rows == 1) k_at_scan<1><<<W, 32, 0, st>>>(qt, wt, keys, scores, cand, s->counts, s->hist, s->ctl, from, rows, stride, sampled, s->tag, b.stop, b.limit_ms);
        else if (rows == 2) k_at_scan<2><<<W, 32, 0, st>>>(qt, wt, keys, scores, cand, s->counts, s->hist, s->ctl, from, rows, stride, sampled, s->tag, b.stop, b.limit_ms);
        else k_at_scan<4><<<W, 32, 0, st>>>(qt, wt, keys, scores, cand, s->counts, s->hist, s->ctl, from, rows, stride, sampled, s->tag, b.stop, b.limit_ms);
        k_at_choose<<<rows, 128, 0, st>>>(scores, cand, s->counts, s->ctl, list + (size_t)t * WANT, stat, from, kv, stride, sampled);
    }
    return r3::launched("attention, choice of the positions (RDNA3)");
}

// out [T][16][256] and its INT8 copy. list = nullptr: every position up to the token's own.
static bool launch_read(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* list, float* sums, float* scales, __nv_bfloat16* out, int8_t* xq,
                        float* xsc, int p0, int T, cudaStream_t st) {
    if (!on() || T < 1 || T > 8 || p0 < 0 || (list == nullptr && p0 + T > WANT) || !r3::may_launch()) return false;
    float2* sc = reinterpret_cast<float2*>(scales);
    if (list != nullptr) {
        k_at_part<true><<<T * PARTS, PART_WAVES * 32, 0, st>>>(q, k_cache, v_cache, list, sums, sc, p0);
        k_at_merge<true><<<T * 2 * HEADS, 32, 0, st>>>(sums, sc, out, xq, xsc, p0);
    } else {
        k_at_part<false><<<T * PARTS, PART_WAVES * 32, 0, st>>>(q, k_cache, v_cache, nullptr, sums, sc, p0);
        k_at_merge<false><<<T * 2 * HEADS, 32, 0, st>>>(sums, sc, out, xq, xsc, p0);
    }
    return r3::launched("attention (RDNA3)");
}

}  // namespace r3attn
}  // namespace ncx
#endif  // STRATA_USE_HIP
