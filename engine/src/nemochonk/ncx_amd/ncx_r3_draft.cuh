// ncx_r3_draft.cuh - the kernels of the drafter on AMD (ncx_r3_draft.hpp). gfx11, wave32.
//
// The drafter reads the same few matrices again and again, about 80 MB for one token: they fit the 96 MB cache of the card, which gives them back two to three times faster than
// the memory. Everything here follows from that:
//   - weights of 4 or 8 bits, one scale per 32 weights, plain loads (they stay in the cache; the trunk reads its own weights past it);
//   - 32 rows of a matrix lie side by side ("tile") and a lane sums one row: no sum across the lanes;
//   - a wave asks for all its weights before it computes anything;
//   - the end of a product writes what the next one reads (int8 inputs, the sum of squares of the norm), so the norms and the conversions are not launches of their own.
#pragma once
#include <cstdint>

#include "ncx_r3_chance.hpp"

namespace ncx {
namespace r3d {

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

// The inputs of a matrix, by blocks of 32: x[i] = q[i] * s. Three arrays, so that a wave takes the eight words of two blocks in one scalar load.
constexpr int ACT_MAX = 192;  // blocks
struct alignas(64) Act {
    uint32_t q[ACT_MAX][8];
    float sz[ACT_MAX][2];  // s, and z = -8 * s * sum(q): what the unsigned 4-bit codes (weight + 8) add
    float ss[ACT_MAX];     // the share of the block in the norm that divides the whole vector (the matrix is linear: the division is done on its outputs)
};

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define R3D_GFX11 1
#else
#define R3D_GFX11 0
#endif

__device__ __forceinline__ int same(int v) {
#if R3D_GFX11
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t f_bf(float v) {  // nearest, ties to even, the 16 bits in the low half
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ int dot_u4(uint32_t w, uint32_t x, int acc) {  // four unsigned codes, four signed inputs
#if R3D_GFX11
    return __builtin_amdgcn_sudot4(true, x, false, w, acc, false);
#else
    return acc;
#endif
}
__device__ __forceinline__ int dot_s4(uint32_t w, uint32_t x, int acc) {  // four signed weights, four signed inputs
#if R3D_GFX11
    return __builtin_amdgcn_sudot4(true, x, true, w, acc, false);
#else
    return acc;
#endif
}

// Nothing moves across this line when the compiler orders the instructions: what is above is asked from the memory before anything is computed.
__device__ __forceinline__ void loads_first() {
#if R3D_GFX11
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// over the 32 lanes, the result in every lane
#if R3D_GFX11
template <int M> __device__ __forceinline__ uint32_t lane_xor(uint32_t x) { return __builtin_amdgcn_update_dpp(x, x, 0x160 + M, 0xf, 0xf, false); }
__device__ __forceinline__ uint32_t lane_far(uint32_t x) { return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false); }
#else
template <int M> __device__ __forceinline__ uint32_t lane_xor(uint32_t x) { return x; }
__device__ __forceinline__ uint32_t lane_far(uint32_t x) { return x; }
#endif
__device__ __forceinline__ float wave_sum(float v) {
    v += __uint_as_float(lane_xor<1>(__float_as_uint(v)));
    v += __uint_as_float(lane_xor<2>(__float_as_uint(v)));
    v += __uint_as_float(lane_xor<4>(__float_as_uint(v)));
    v += __uint_as_float(lane_xor<8>(__float_as_uint(v)));
    return v + __uint_as_float(lane_far(__float_as_uint(v)));
}
__device__ __forceinline__ int wave_sum(int v) {
    v += (int)lane_xor<1>((uint32_t)v);
    v += (int)lane_xor<2>((uint32_t)v);
    v += (int)lane_xor<4>((uint32_t)v);
    v += (int)lane_xor<8>((uint32_t)v);
    return v + (int)lane_far((uint32_t)v);
}
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, __uint_as_float(lane_xor<1>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(lane_xor<2>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(lane_xor<4>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(lane_xor<8>(__float_as_uint(v))));
    return fmaxf(v, __uint_as_float(lane_far(__float_as_uint(v))));
}

// One value per lane -> block b of the inputs. `raw2` = the square of what the norm divides.
__device__ __forceinline__ void put_act(Act* a, int b, float x, float raw2, int lane) {
    const float am = wave_max(fabsf(x)), ss = wave_sum(raw2);
    const float inv = am > 0.f ? 127.f / am : 0.f, s = am * (1.f / 127.f);
    const int q = (int)rintf(x * inv), sum = wave_sum(q);
    reinterpret_cast<int8_t*>(a->q[b])[lane] = (int8_t)q;
    if (lane == 0) {
        *reinterpret_cast<u32x2*>(a->sz[b]) = u32x2{__float_as_uint(s), __float_as_uint(-8.f * s * (float)sum)};
        a->ss[b] = ss;
    }
}
// 1 / rms of N values: blocks [b0, b0 + N / 32)
__device__ __forceinline__ float act_norm(const Act* a, int b0, int n, int lane) {
    typedef float f32x4 __attribute__((ext_vector_type(4)));
    const int nb = n / 32;  // 96 or 128
    float v = 0.f;
    if (lane * 4 < nb) {
        const f32x4 x = *reinterpret_cast<const f32x4*>(a->ss + b0 + lane * 4);
        v = x.x + x.y + x.z + x.w;
    }
    return rsqrtf(wave_sum(v) / (float)n + 1e-5f);
}

// A matrix of NB blocks of 32 weights per row, tiles of 32 rows, G waves per tile. In memory, for tile t and wave g (L = NB / G blocks each):
//   codes  [t][g * L + b][row & 31] : 16 bytes (4 bits: the low halves of the bytes are weights 0..15, the high ones 16..31, weight + 8) or 2 x 16 bytes (8 bits, signed)
//   scales [t][g][row & 31][L]      : bf16
template <int BITS, int NB, int G>
struct Shape {
    static constexpr int waves = G, L = NB / G, V = BITS / 4, P = L;
    static_assert(NB % G == 0 && L % 2 == 0 && L <= 16 && (BITS == 4 || BITS == 8), "");
    static constexpr size_t tile_codes = (size_t)NB * V * 512, tile_scales = (size_t)G * 32 * P * 2;
};
struct Mat {
    const uint8_t* w = nullptr;    // codes
    const uint16_t* s = nullptr;   // scales
};

// What wave g of tile t brings to R input vectors: its share of the 32 rows, one per lane. The weights are read once, the inputs C vectors at a time.
template <class S, int R, int C = R == 1 ? 1 : 2, class Put>
__device__ __forceinline__ void tile_part(const Mat& m, const Act* act, int t, int g, int lane, Put&& put) {
    constexpr int L = S::L, V = S::V, P = S::P;
    const u32x4* c = reinterpret_cast<const u32x4*>(m.w + (size_t)t * S::tile_codes + (size_t)(g * L * V) * 512) + lane;
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(m.s) + ((size_t)(t * S::waves + g) * 32 + lane) * (P / 2);
    u32x4 code[L * V];
    uint32_t sw[P / 2];
#pragma unroll
    for (int i = 0; i < L * V; ++i) code[i] = c[i * 32];
#pragma unroll
    for (int i = 0; i < P / 2; ++i) sw[i] = sp[i];
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += C) {
        u32x4 q[C][L * 2];
        u32x2 sz[C][L];
#pragma unroll
        for (int r = 0; r < C; ++r) {
            const Act* a = act + (r0 + r < R ? r0 + r : R - 1);
            const u32x4* qa = reinterpret_cast<const u32x4*>(a->q[g * L]);
            const u32x2* sa = reinterpret_cast<const u32x2*>(a->sz[g * L]);
#pragma unroll
            for (int i = 0; i < L * 2; ++i) q[r][i] = qa[i];
#pragma unroll
            for (int i = 0; i < L; ++i) sz[r][i] = sa[i];
        }
        loads_first();
#pragma unroll
        for (int r = 0; r < C; ++r) {
            if (r0 + r >= R) break;
            float acc = 0.f;
#pragma unroll
            for (int b = 0; b < L; ++b) {
                int d = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if constexpr (V == 1) {
                        const uint32_t v = code[b][k];
                        d = dot_u4(v & 0x0F0F0F0Fu, q[r][b * 2][k], d);
                        d = dot_u4((v >> 4) & 0x0F0F0F0Fu, q[r][b * 2 + 1][k], d);
                    } else {
                        d = dot_s4(code[b * 2][k], q[r][b * 2][k], d);
                        d = dot_s4(code[b * 2 + 1][k], q[r][b * 2 + 1][k], d);
                    }
                }
                const float sc = (b & 1) ? bf_hi(sw[b >> 1]) : bf_lo(sw[b >> 1]);
                const float ds = (float)d * __uint_as_float(sz[r][b].x);
                acc += sc * (V == 1 ? ds + __uint_as_float(sz[r][b].y) : ds);
            }
            put(r0 + r, acc);
        }
    }
}

// A step is launched before the host knows what it will work on. Its first kernel waits for the word of the host and leaves it here, where the others read it.
struct Turn {
    uint32_t rows;  // rows whose keys and values enter the ring
    uint32_t live;  // 1: the last of them makes a draft. 0: nothing else is to be done
    uint32_t pad[2];
};
struct When {
    const Turn* turn;  // null: `rows` rows and a draft
    int rows;
    __device__ __forceinline__ int cells() const { return turn ? (int)turn->rows : rows; }
    __device__ __forceinline__ int draft() const {  // the number of rows too, 0 when no draft is wanted
        if (!turn) return rows;
        const u32x2 v = *reinterpret_cast<const u32x2*>(turn);
        return v.y ? (int)v.x : 0;
    }
};

// y = M . x for 32 rows per group and R input vectors. The input is one vector (SPLIT = the number of waves) or two put end to end, the second one from wave SPLIT on; n1 and n2 = the
// number of values of the norm that divides each (0 = none). e(tile, vector, lane, y, last row) = what happens to a result: the wave r of the group ends the vector r.
// E::LAST: the input is the one of the last row.
template <class S, int R, int SPLIT, class E>
__global__ void k_tile(Mat m, const Act* __restrict__ act, int n1, int n2, E e, When w) {
    constexpr int G = S::waves;
    static_assert(R <= G, "");
    const int rows = E::CELLS ? w.cells() : w.draft();
    if (rows == 0) return;
    if (E::LAST) act += rows - 1;
    const int t = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ __align__(16) float s_y[R][G][32];
    tile_part<S, R>(m, act, t, g, lane, [&](int r, float y) { s_y[r][g][lane] = y; });
    __syncthreads();
    if (g >= R) return;
    float y1 = 0.f, y2 = 0.f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        if (i >= SPLIT) y2 += s_y[g][i][lane];
        else y1 += s_y[g][i][lane];
    }
    if (n1 > 0) y1 *= act_norm(act + g, 0, n1, lane);
    if (SPLIT < G) y1 += n2 > 0 ? y2 * act_norm(act + g, SPLIT * S::L, n2, lane) : y2;
    e(t, g, lane, y1, rows - 1);
}
// The same for a read: many input vectors, R per group.
template <class S, int R, int SPLIT, class E>
__global__ void k_tile_rows(Mat m, const Act* __restrict__ act, int n1, int n2, E e, int rows) {
    constexpr int G = S::waves;
    static_assert(R <= G, "");
    const int t = blockIdx.x, r0 = blockIdx.y * R, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    act += r0;
    __shared__ __align__(16) float s_y[R][G][32];
    tile_part<S, R, 1>(m, act, t, same(g), lane, [&](int r, float y) { s_y[r][g][lane] = y; });  // same(): the inputs are in scalar registers, 8 vectors would not fit in the others
    __syncthreads();
    if (g >= R || r0 + g >= rows) return;  // the vectors past `rows` are computed for nothing
    float y1 = 0.f, y2 = 0.f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        if (i >= SPLIT) y2 += s_y[g][i][lane];
        else y1 += s_y[g][i][lane];
    }
    if (n1 > 0) y1 *= act_norm(act + g, 0, n1, lane);
    if (SPLIT < G) y1 += n2 > 0 ? y2 * act_norm(act + g, SPLIT * S::L, n2, lane) : y2;
    e(t, r0 + g, lane, y1);
}
// The same when the input depends on the group: e.at(group, tile, vector, rows) names it, null = nothing to do.
template <class S, class E>
__global__ void k_tile_at(Mat m, int n1, E e, When w) {
    constexpr int G = S::waves;
    const int g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rows = E::CELLS ? w.cells() : w.draft();
    int t = 0, r = 0;
    const Act* act = e.at((int)blockIdx.x, t, r, rows);
    if (!act) return;
    __shared__ __align__(16) float s_y[G][32];
    tile_part<S, 1>(m, act, t, g, lane, [&](int, float y) { s_y[g][lane] = y; });
    __syncthreads();
    if (g != 0) return;
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < G; ++i) y += s_y[i][lane];
    if (n1 > 0) y *= act_norm(act, 0, n1, lane);
    e(t, r, lane, y);
}

// ---- the matrices of the drafter ---------------------------------------------------------------------------------------------------------------------------------------------------
typedef Shape<4, 192, 24> ShLin;   // 3072 x (3072 + 3072) : embedding, hidden state
typedef Shape<4, 96, 12> ShQ;      // 4096 x 3072 : queries, and w1 of the shared expert
typedef Shape<8, 96, 16> ShKvg;    // (256 + 256 + 512 + 768) x 3072 : key, value, gate, down
typedef Shape<4, 128, 16> ShO;     // 3072 x 4096 : wo
typedef Shape<4, 152, 19> ShW2;    // 3072 x (4096 + 768) : w2 of the shared expert, up projection of the routed ones
constexpr int D_H = 3072, D_HEADS = 16, D_LAT = 768, KVG_TILES = 56, KVG_KV = 16;

// The rows a step works on: row i is at the position pos + i and the last one makes the draft.
struct Where {
    int pos;    // position of the first row = number of cells before it
    int lo;     // first position still in the ring
    int rows;
    int mask;   // cells of the ring - 1
};

// token embeddings (bf16) -> blocks 0..95, hidden states (bf16: the one of the first row, then the others) -> blocks 96..191
__global__ void k_lin_in(const uint16_t* __restrict__ emb, const uint16_t* __restrict__ first, const uint16_t* __restrict__ hid, const float* __restrict__ we, const float* __restrict__ wh,
                         Act* __restrict__ out) {
    const int b = blockIdx.x, r = blockIdx.y, lane = threadIdx.x, i = (b >= 96 ? b - 96 : b) * 32 + lane;
    const uint16_t* x = b < 96 ? emb + (size_t)r * D_H : r == 0 ? first : hid + (size_t)(r - 1) * D_H;
    const float v = __uint_as_float((uint32_t)x[i] << 16);
    put_act(out + r, b, v * (b >= 96 ? wh : we)[i], v * v, lane);
}
struct EndCell {  // a read: only the input of the attention
    const float* wa;
    Act* a;
    __device__ __forceinline__ void operator()(int t, int r, int lane, float y) const { put_act(a + r, t, y * wa[t * 32 + lane], y * y, lane); }
};
struct EndCellKv {  // and the keys and values
    float* kv;
    __device__ __forceinline__ void operator()(int t, int r, int lane, float y) const { kv[(size_t)r * 512 + t * 32 + lane] = y; }
};
struct EndLin {  // u0, and the inputs of the attention and of the router
    static constexpr bool CELLS = true, LAST = false;
    float* u0;
    const float *wa, *ws;
    Act *a, *s;
    __device__ __forceinline__ void operator()(int t, int r, int lane, float y, int) const {
        const int i = t * 32 + lane;
        u0[(size_t)r * D_H + i] = y;
        put_act(a + r, t, y * wa[i], y * y, lane);
        put_act(s + r, t, y * ws[i], y * y, lane);
    }
};
struct EndQ {  // queries: 16 heads of 8 blocks, divided by sqrt(256)
    static constexpr bool CELLS = false, LAST = true;
    Act* q;
    __device__ __forceinline__ void operator()(int t, int, int lane, float y, int) const { put_act(q, t, y * 0.0625f, 0.f, lane); }
};
struct EndKv {  // keys and values of every row
    static constexpr bool CELLS = true;
    const Act* a;
    float* kv;
    __device__ __forceinline__ const Act* at(int x, int& t, int& r, int rows) const {
        t = x % KVG_KV;
        r = x / KVG_KV;
        return r < rows ? a + r : nullptr;
    }
    __device__ __forceinline__ void operator()(int t, int r, int lane, float y) const { kv[(size_t)r * 512 + t * 32 + lane] = y; }
};
struct EndGate {  // router and latent of the last row
    static constexpr bool CELLS = false;
    const Act* s;
    float* gate;
    uint16_t* lat;
    __device__ __forceinline__ const Act* at(int x, int& t, int& r, int rows) const {
        t = x + KVG_KV;
        r = 0;
        return rows > 0 ? s + rows - 1 : nullptr;
    }
    __device__ __forceinline__ void operator()(int t, int, int lane, float y) const {
        const int i = t * 32 + lane;
        if (t < 32) gate[i - 512] = y;
        else lat[i - 1024] = (uint16_t)f_bf(y);
    }
};
struct EndO {  // u1 = u0 + attention, and the input of the shared expert
    static constexpr bool CELLS = false, LAST = false;
    const float *u0, *wf;
    float* u1;
    Act* f;
    __device__ __forceinline__ void operator()(int t, int, int lane, float y, int last) const {
        const int i = t * 32 + lane;
        const float u = u0[(size_t)last * D_H + i] + y;
        u1[i] = u;
        put_act(f, t, u * wf[i], u * u, lane);
    }
};
struct EndW1 {  // the clamped relu^2
    static constexpr bool CELLS = false, LAST = false;
    Act* o;
    float clamp;
    __device__ __forceinline__ void operator()(int t, int, int lane, float y, int) const {
        const float c = y > 0.f ? clamp * tanhf(y / clamp) : 0.f;
        put_act(o, t, c * c, 0.f, lane);
    }
};
struct EndW2 {  // the output of the drafter: inputs of the head and of the next step (hidden half)
    static constexpr bool CELLS = false, LAST = false;
    const float *u1, *wo, *wh;
    Act *head, *lin;
    __device__ __forceinline__ void operator()(int t, int, int lane, float y, int) const {
        const int i = t * 32 + lane;
        const float z = u1[i] + y, x = z * wo[i];
        put_act(head, t, x, z * z, lane);
        put_act(lin, 96 + t, x * wh[i], x * x, lane);
    }
};
// The routed output (bf16) -> blocks 128..151 of the input of w2 | up. Its norm has no weights.
__global__ void k_latent_in(const uint16_t* __restrict__ z, Act* __restrict__ o, When w) {
    if (w.draft() == 0) return;
    const float v = __uint_as_float((uint32_t)z[blockIdx.x * 32 + threadIdx.x] << 16);
    put_act(o, 128 + blockIdx.x, v, v * v, threadIdx.x);
}

// ---- attention: one key and one value head of 256 (int8, one scale per cell), 16 query heads, a ring of W cells ---------------------------------------------------------------------
// keys [cell][256]. Values: cells by groups of 32, [dims / 32][group][cell / 16][dim][cell % 16], so that a lane reads one dimension of 32 cells at once.
// The softmax is done by groups of 32 cells: k_att_score leaves for each group and head the largest score, the sum of the exponentials and the 32 probabilities in 8 bits.
// A new cell is a group of its own (k_att_append), so nothing waits for its key to be in the ring.
constexpr int ATT_GROUPS = 1024 + 1 + 8;  // 32768 cells, a group cut in two by the ring, the new rows
struct alignas(64) AttGroup {
    float top[D_HEADS], sum[D_HEADS];
    uint32_t p[16][8];  // word w of head h: [(h & 1) * 8 + w][h >> 1]
    float vmax;         // the values are weighted by p * vmax / 255
    int32_t ring;       // group of the ring
};
static __device__ __forceinline__ uint8_t* att_byte(AttGroup* g, int h, int c) { return reinterpret_cast<uint8_t*>(&g->p[(h & 1) * 8 + (c >> 2)][h >> 1]) + (c & 3); }

__global__ void k_att_append(const float* __restrict__ kv, const Act* __restrict__ q, int8_t* __restrict__ kc, int8_t* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs,
                             AttGroup* __restrict__ out, Where w, When n) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31, i = threadIdx.x;  // 8 waves
    if (r >= n.cells()) {  // launched for more rows than there are: a group that weighs nothing
        if (i < D_HEADS) { out[r].top[i] = -1e30f; out[r].sum[i] = 0.f; }
        if (i == 0) { out[r].vmax = 0.f; out[r].ring = 0; }
        return;
    }
    __shared__ float s_m[8][2], s_p[8][16];
    const float k = kv[(size_t)r * 512 + i], v = kv[(size_t)r * 512 + 256 + i];
    const float mk = wave_max(fabsf(k)), mv = wave_max(fabsf(v));
    if (lane == 0) { s_m[g][0] = mk; s_m[g][1] = mv; }
    __syncthreads();
    float ak = 0.f, av = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { ak = fmaxf(ak, s_m[j][0]); av = fmaxf(av, s_m[j][1]); }
    const int slot = (w.pos + r) & w.mask, grp = slot >> 5, c = slot & 31, ng = (w.mask + 1) >> 5;
    const int kq = (int)rintf(k * (ak > 0.f ? 127.f / ak : 0.f)), vq = (int)rintf(v * (av > 0.f ? 127.f / av : 0.f));
    const float sk = ak * (1.f / 127.f), sv = av * (1.f / 127.f);
    kc[(size_t)slot * 256 + i] = (int8_t)kq;
    vc[(((size_t)(g * ng + grp) * 2 + (c >> 4)) * 32 + lane) * 16 + (c & 15)] = (int8_t)vq;
#pragma unroll
    for (int h = 0; h < D_HEADS; ++h) {
        const int d = wave_sum((int)reinterpret_cast<const int8_t*>(q->q[h * 8 + g])[lane] * kq);
        if (lane == h) s_p[g][h] = (float)d * q->sz[h * 8 + g][0];
    }
    __syncthreads();
    if (g != 0) return;
    AttGroup* o = out + r;
    if (lane < D_HEADS) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) a += s_p[j][lane];
        o->top[lane] = a * sk;
        o->sum[lane] = 1.f;
#pragma unroll
        for (int x = 0; x < 8; ++x) o->p[lane][x] = (c >> 2) == (lane & 7) ? 255u << (8 * (c & 3)) : 0u;
    }
    if (lane == 0) {
        ks[slot] = sk;
        vs[slot] = sv;
        o->vmax = sv;
        o->ring = grp;
    }
}

__global__ void k_att_score(const Act* __restrict__ q, const int8_t* __restrict__ kc, const float* __restrict__ ks, const float* __restrict__ vs, AttGroup* __restrict__ out, Where w, When n) {
    if (n.draft() == 0) return;
    const int lane = threadIdx.x, g = (w.lo >> 5) + blockIdx.x, pos = g * 32 + lane, grp = g & (w.mask >> 5), slot = grp * 32 + lane;
    const bool there = pos >= w.lo && pos < w.pos;
    const u32x4* kp = reinterpret_cast<const u32x4*>(kc + (size_t)slot * 256);
    u32x4 k[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) k[i] = kp[i];
    const float sk = ks[slot], sv = there ? vs[slot] : 0.f;
    loads_first();
    AttGroup* o = out + blockIdx.x;
    const float vm = wave_max(sv), rv = vm > 0.f ? 255.f * sv / vm : 0.f;
    if (lane == 0) *reinterpret_cast<u32x2*>(&o->vmax) = u32x2{__float_as_uint(vm), (uint32_t)grp};
    float top[D_HEADS], sum[D_HEADS];
#pragma unroll
    for (int h = 0; h < D_HEADS; ++h) {
        const u32x4* qa = reinterpret_cast<const u32x4*>(q->q[h * 8]);
        const float* sa = q->sz[h * 8];
        float a = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const u32x4 q0 = qa[b * 2], q1 = qa[b * 2 + 1];
            int d = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) d = dot_s4(k[b * 2][j], q0[j], d);
#pragma unroll
            for (int j = 0; j < 4; ++j) d = dot_s4(k[b * 2 + 1][j], q1[j], d);
            a += (float)d * sa[b * 2];
        }
        a = there ? a * sk : -1e30f;
        const float m = wave_max(a), e = there ? expf(a - m) : 0.f;
        top[h] = m;
        sum[h] = wave_sum(e);
        *att_byte(o, h, lane) = (uint8_t)(int)rintf(e * rv);
    }
#pragma unroll
    for (int j = 0; j < D_HEADS; j += 4) {
        if (lane == j) *reinterpret_cast<u32x4*>(o->top + j) = u32x4{__float_as_uint(top[j]), __float_as_uint(top[j + 1]), __float_as_uint(top[j + 2]), __float_as_uint(top[j + 3])};
        if (lane == j + 1) *reinterpret_cast<u32x4*>(o->sum + j) = u32x4{__float_as_uint(sum[j]), __float_as_uint(sum[j + 1]), __float_as_uint(sum[j + 2]), __float_as_uint(sum[j + 3])};
    }
}

// Lane N of each half of the wave, in all the lanes of that half.
template <int N>
__device__ __forceinline__ uint32_t share(uint32_t v) {
#if R3D_GFX11
    return __builtin_amdgcn_update_dpp(v, v, 0x150 + N, 0xf, 0xf, true);
#else
    return v;
#endif
}
template <int H1>
__device__ __forceinline__ int att_dot(const u32x4& p, const u32x4& v0, const u32x4& v1, int j) {  // the 32 cells of one head (H1 = its parity): word w comes from the lane H1 * 8 + w
    int d = 0;
#if R3D_GFX11
    const uint32_t x = p[j];
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 0>(x), true, v0.x, d, false);
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 1>(x), true, v0.y, d, false);
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 2>(x), true, v0.z, d, false);
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 3>(x), true, v0.w, d, false);
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 4>(x), true, v1.x, d, false);
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 5>(x), true, v1.y, d, false);
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 6>(x), true, v1.z, d, false);
    d = __builtin_amdgcn_sudot4(false, share<H1 * 8 + 7>(x), true, v1.w, d, false);
#endif
    return d;
}

// 8 groups (32 dimensions of the 16 heads each) of 16 waves; ng = groups of cells, the new rows included
__global__ void k_att_value(const AttGroup* __restrict__ in, const int8_t* __restrict__ vc, Act* __restrict__ o, int ng, Where w, When n) {
    constexpr int G = 16, B = 6;  // B groups of cells at a time in the registers
    if (n.draft() == 0) return;
    const int t = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ __align__(16) float s_w[ATT_GROUPS < 272 ? ATT_GROUPS : 272][16];  // weight of a group of cells for each head
    __shared__ float s_iz[16];
    __shared__ __align__(16) float s_o[G][16][32];
    {  // wave h: the softmax over the groups
        const int h = g;
        float top[9], sum[9], vm[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int i = j * 32 + lane;
            const bool ok = i < ng;
            top[j] = ok ? in[i].top[h] : -1e30f;
            sum[j] = ok ? in[i].sum[h] : 0.f;
            vm[j] = ok ? in[i].vmax : 0.f;
        }
        float m = top[0];
#pragma unroll
        for (int j = 1; j < 9; ++j) m = fmaxf(m, top[j]);
        m = wave_max(m);
        float z = 0.f;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const float e = expf(top[j] - m);
            z += e * sum[j];
            if (j * 32 + lane < ng) s_w[j * 32 + lane][h] = e * vm[j] * (1.f / 255.f);
        }
        z = wave_sum(z);
        if (lane == 0) s_iz[h] = 1.f / z;
    }
    __syncthreads();
    float acc[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) acc[h] = 0.f;
    const int nr = (w.mask + 1) >> 5;
    for (int i0 = g; i0 < ng; i0 += G * B) {
        u32x4 v[B][2], p[B][2];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int i = i0 + b * G < ng ? i0 + b * G : i0;
            const u32x4* pp = reinterpret_cast<const u32x4*>(in[i].p[lane & 15]);
            p[b][0] = pp[0];
            p[b][1] = pp[1];
            const u32x4* vp = reinterpret_cast<const u32x4*>(vc) + ((size_t)(t * nr + in[i].ring) * 64 + lane);
            v[b][0] = vp[0];
            v[b][1] = vp[32];
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int i = i0 + b * G;
            if (i >= ng) break;
            const u32x4* wp = reinterpret_cast<const u32x4*>(s_w[i]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const u32x4 wt = wp[k];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int h = k * 4 + j;
                    const u32x4& pw = p[b][h >> 3];
                    const int d = (h & 1) ? att_dot<1>(pw, v[b][0], v[b][1], (h >> 1) & 3) : att_dot<0>(pw, v[b][0], v[b][1], (h >> 1) & 3);
                    acc[h] += (float)d * __uint_as_float(wt[j]);
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 16; ++h) s_o[g][h][lane] = acc[h];
    __syncthreads();
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < G; ++i) y += s_o[i][g][lane];
    put_act(o, g * 8 + t, y * s_iz[g], 0.f, lane);
}

// ---- router: the K best of 512 experts, sigmoid + bias, weights = scale * p / sum(p) ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint64_t wave_max64(uint64_t v) {
    auto mx = [](uint64_t a, uint64_t b) { return a > b ? a : b; };
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
        if (i == 0) { lo = lane_xor<1>(lo); hi = lane_xor<1>(hi); }
        else if (i == 1) { lo = lane_xor<2>(lo); hi = lane_xor<2>(hi); }
        else if (i == 2) { lo = lane_xor<4>(lo); hi = lane_xor<4>(hi); }
        else if (i == 3) { lo = lane_xor<8>(lo); hi = lane_xor<8>(hi); }
        else { lo = lane_far(lo); hi = lane_far(hi); }
        v = mx(v, (uint64_t)hi << 32 | lo);
    }
    return v;
}
__global__ void k_route(const float* __restrict__ gate, const float* __restrict__ bias, int K, float scale, int32_t* __restrict__ ids, float* __restrict__ wts, When n) {
    if (n.draft() == 0) return;
    const int tid = threadIdx.x, g = tid >> 5, lane = tid & 31;  // 8 waves, two experts per lane
    __shared__ uint64_t s_c[8][16];
    __shared__ float s_p[512];
    uint64_t key[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = tid + j * 256;
        const float p = 1.f / (1.f + expf(-gate[e])), v = p + bias[e];
        s_p[e] = p;
        const uint32_t u = __float_as_uint(v);
        key[j] = (uint64_t)((u & 0x80000000u) ? ~u : u | 0x80000000u) << 32 | (uint32_t)(511 - e);  // the order of the floats as integers, the first index at equal scores
    }
    for (int k = 0; k < K; ++k) {
        const uint64_t m = wave_max64(key[0] > key[1] ? key[0] : key[1]);
        if (lane == 0) s_c[g][k] = m;
        if (key[0] == m) key[0] = 0;
        if (key[1] == m) key[1] = 0;
    }
    __syncthreads();
    if (g != 0) return;
    uint64_t c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int x = j * 32 + lane, k = x & 15; c[j] = k < K ? s_c[x >> 4][k] : 0; }
    float sum = 0.f;
    int id[16];
    for (int k = 0; k < K; ++k) {
        uint64_t m = c[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) m = c[j] > m ? c[j] : m;
        m = wave_max64(m);
#pragma unroll
        for (int j = 0; j < 4; ++j) if (c[j] == m) c[j] = 0;
        id[k] = 511 - (int)(uint32_t)m;
        if (lane == 0) sum += s_p[id[k]];
    }
    if (lane != 0) return;
    for (int k = 0; k < K; ++k) {
        ids[k] = id[k];
        wts[k] = s_p[id[k]] * scale / sum;
    }
}

// The head: 2 bits per weight (code - 1.5), 32 rows per tile, 48 pairs of blocks of 32 weights per row: codes [t][pair][row & 31] 16 bytes, scales [t][pair][row & 31] two halves.
// Every tile brings its four best rows, its largest score and the sum of its exponentials. When the trunk draws its tokens (c.inv_t > 0), a score is logit / temperature + the chance of
// the token at this place: the same number the trunk adds (ncx_r3_chance.hpp). `place`: the one of the token that follows a single row at `pos`, less one.
struct HeadTile {
    float val[4];
    int32_t row[4];
};
__device__ __forceinline__ float half_lo(uint32_t w) { return __builtin_bit_cast(_Float16, (uint16_t)w); }
__device__ __forceinline__ float half_hi(uint32_t w) { return __builtin_bit_cast(_Float16, (uint16_t)(w >> 16)); }

template <int G>
__global__ void k_head_score(const u32x4* __restrict__ codes, const uint32_t* __restrict__ scales, const int32_t* __restrict__ vocab, const Act* __restrict__ act, int norm_n,
                             HeadTile* __restrict__ out, float* __restrict__ tm, float* __restrict__ tz, Chance ch, uint32_t place, When n) {
    constexpr int L = 48 / G;
    const int rows = n.draft();
    if (rows == 0) return;
    const int t = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t at = ((size_t)t * 48 + g * L) * 32 + lane;
    u32x4 c[L];
    uint32_t sw[L];
#pragma unroll
    for (int i = 0; i < L; ++i) c[i] = codes[at + i * 32];
#pragma unroll
    for (int i = 0; i < L; ++i) sw[i] = scales[at + i * 32];
    const int32_t tok = vocab[t * 32 + lane];
    const int b0 = g * L * 2;
    const __attribute__((address_space(4))) Act* a = reinterpret_cast<const __attribute__((address_space(4))) Act*>(reinterpret_cast<uintptr_t>(act));  // constant memory: the loads may move
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < L; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int d = 0;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t v = c[i][h * 2 + k];
                d = dot_u4(v & 0x03030303u, a->q[b0 + i * 2 + h][k * 4 + 0], d);
                d = dot_u4((v >> 2) & 0x03030303u, a->q[b0 + i * 2 + h][k * 4 + 1], d);
                d = dot_u4((v >> 4) & 0x03030303u, a->q[b0 + i * 2 + h][k * 4 + 2], d);
                d = dot_u4((v >> 6) & 0x03030303u, a->q[b0 + i * 2 + h][k * 4 + 3], d);
            }
            acc += (h ? half_hi(sw[i]) : half_lo(sw[i])) * (a->sz[b0 + i * 2 + h][0] * (float)d + a->sz[b0 + i * 2 + h][1] * (1.5f / 8.f));
        }
    }
    float y = acc;
    if (G > 1) {
        __shared__ float s_y[G][32];
        s_y[g][lane] = acc;
        __syncthreads();
        if (g != 0) return;
        y = 0.f;
#pragma unroll
        for (int i = 0; i < G; ++i) y += s_y[i][lane];
    }
    const float f = act_norm(act, 0, norm_n, lane);
    y *= f;
    if (ch.inv_t > 0.f) y = y * ch.inv_t + chance_g(ch, place + (uint32_t)rows, (uint32_t)tok);
    if (tok < 0) y = -3.4e38f;
    // the four best: rank by counting is not needed, four rounds of a maximum
    float v = y;
    float best[4];
    int32_t row[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float m = wave_max(v);
        const uint32_t who = __builtin_amdgcn_ballot_w32(v == m);
        const int l = __builtin_ctz(who);
        best[k] = m;
        row[k] = m > -3.0e38f ? t * 32 + l : -1;
        if (lane == l) v = -3.4e38f;
    }
    const float z = wave_sum(tok >= 0 ? expf(y - best[0]) : 0.f);
    if (lane == 0) {
        *reinterpret_cast<u32x4*>(out[t].val) = u32x4{__float_as_uint(best[0]), __float_as_uint(best[1]), __float_as_uint(best[2]), __float_as_uint(best[3])};
        *reinterpret_cast<u32x4*>(out[t].row) = u32x4{(uint32_t)row[0], (uint32_t)row[1], (uint32_t)row[2], (uint32_t)row[3]};
        tm[t] = best[0];
        tz[t] = z;
    }
}

// The end of the head in one launch: the 64 best rows (or all those within 8 of the best), their scores with the weights of the trunk's own head (Q4_K), the most likely one and its probability.
struct alignas(16) Picked {
    int32_t tok;
    float prob;
    uint32_t tag;
    int32_t row;
};
__device__ __forceinline__ int wave_first(bool v) {  // the first lane where v holds, 32 when none
#if R3D_GFX11
    const uint32_t m = __builtin_amdgcn_ballot_w32(v);
    return m ? __builtin_ctz(m) : 32;
#else
    return 32;
#endif
}
__device__ __forceinline__ int wave_scan(int v) {  // sum over the lanes up to this one
#if R3D_GFX11
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, true);
    const int half = (int)__builtin_amdgcn_permlanex16((uint32_t)v, (uint32_t)v, 0xffffffffu, 0xffffffffu, true, false);  // lane 15 of the other half
    return (threadIdx.x & 16) ? v + half : v;
#else
    return v;
#endif
}
// one row of 3072 weights in Q4_K (12 blocks of 144 bytes, or 2-plane tile16 when lm_2p) times the inputs of the head
__device__ __forceinline__ float q4k_dot(const uint8_t* lm, int tok, bool lm_2p, const Act* act, int lane) {
    u32x4 hd[12];
    uint32_t w[12];
    u32x2 x[12];
    const int b8 = (lane >> 3) * 2;  // 32 bytes hold 64 weights: the low halves are the first 32, the high ones the others
    const uint8_t* row = lm + (size_t)tok * (12 * 144);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        if (lm_2p) {
            hd[i] = r3head::q4k_2p_hdr(lm, tok, i);
            w[i] = r3head::q4k_2p_draft_word(lm, tok, i, lane);
        } else {
            hd[i] = *reinterpret_cast<const u32x4*>(row + i * 144);
            w[i] = *reinterpret_cast<const uint32_t*>(row + i * 144 + 16 + lane * 4);
        }
        x[i] = u32x2{act->q[i * 8 + b8][lane & 7], act->q[i * 8 + b8 + 1][lane & 7]};
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float d = (float)__builtin_bit_cast(_Float16, (uint16_t)hd[i].x), dm = (float)__builtin_bit_cast(_Float16, (uint16_t)(hd[i].x >> 16));
        auto six = [&](uint32_t lo, uint32_t hi, int k) -> float {  // k < 4: 6 bits of byte k of `lo`; else 4 bits of `hi` and the 2 high bits of `lo`
            return k < 4 ? (float)((lo >> (8 * k)) & 63u) : (float)(((hi >> (8 * (k - 4))) & 15u) | ((lo >> (8 * (k - 4) + 6)) & 3u) << 4);
        };
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = b8 + j, b = i * 8 + k;
            const float s = act->sz[b][0], sx = act->sz[b][1] * -0.125f;  // scale and sum of the 32 inputs
            const int dq = dot_u4((w[i] >> (4 * j)) & 0x0F0F0F0Fu, x[i][j], 0);
            acc += d * six(hd[i].y, hd[i].w, k) * s * (float)dq;
            if ((lane & 7) == 0) acc -= dm * six(hd[i].z, hd[i].w >> 4, k) * sx;
        }
    }
    return wave_sum(acc);
}
__global__ void k_head_end(const HeadTile* __restrict__ tiles, const float* __restrict__ tz, int nt, const int32_t* __restrict__ vocab, const uint8_t* __restrict__ lm, bool lm_2p, const Act* __restrict__ act,
                           int norm_n, Picked* __restrict__ card, Picked* host, uint32_t tag, Chance ch, uint32_t place, When w) {
    constexpr int G = 16, TL = 5, MAXC = 64;
    const int rows = w.draft();
    if (rows == 0) return;
    const int tid = threadIdx.x, g = tid >> 5, lane = tid & 31;
    __shared__ float s_m[G], s_z[G], s_val[MAXC], s_ex[MAXC];
    __shared__ int s_hist[32], s_row[MAXC], s_n;
    HeadTile h[TL];
    float z[TL];
#pragma unroll
    for (int j = 0; j < TL; ++j) {
        const int t = tid + j * 512;
        if (t < nt) {
            *reinterpret_cast<u32x4*>(h[j].val) = *reinterpret_cast<const u32x4*>(tiles[t].val);
            *reinterpret_cast<u32x4*>(h[j].row) = *reinterpret_cast<const u32x4*>(tiles[t].row);
            z[j] = tz[t];
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) { h[j].val[k] = -3.4e38f; h[j].row[k] = -1; }
            z[j] = 0.f;
        }
    }
    float m = h[0].val[0];
#pragma unroll
    for (int j = 1; j < TL; ++j) m = fmaxf(m, h[j].val[0]);
    m = wave_max(m);
    if (lane == 0) s_m[g] = m;
    if (g == 0) s_hist[lane] = 0;
    if (tid == 0) s_n = 0;
    __syncthreads();
    float top = s_m[0];
#pragma unroll
    for (int j = 1; j < G; ++j) top = fmaxf(top, s_m[j]);
    float zs = 0.f;
#pragma unroll
    for (int j = 0; j < TL; ++j) {
        zs += z[j] > 0.f ? z[j] * expf(h[j].val[0] - top) : 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float d = (top - h[j].val[k]) * 4.f;
            if (h[j].row[k] >= 0 && d < 32.f) atomicAdd(&s_hist[(int)d], 1);
        }
    }
    zs = wave_sum(zs);
    if (lane == 0) s_z[g] = zs;
    __syncthreads();
    const int upto = wave_scan(s_hist[lane]);                         // rows in the bins up to this one
    int last = wave_first(upto > MAXC) - 1;                           // the last bin that still fits
    if (last < 0) last = 0;                                           // too many equal rows: the first 64 that come
    const float lim = (float)(last + 1);
#pragma unroll
    for (int j = 0; j < TL; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (h[j].row[k] >= 0 && (top - h[j].val[k]) * 4.f < lim) {
                const int at = atomicAdd(&s_n, 1);
                if (at < MAXC) { s_val[at] = h[j].val[k]; s_row[at] = h[j].row[k]; }
            }
    __syncthreads();
    const int n = s_n < MAXC ? s_n : MAXC;
    const float f = act_norm(act, 0, norm_n, lane);
#pragma unroll
    for (int j = 0; j < MAXC / G; ++j) {
        const int c = j * G + g;
        if (c < n) {
            const int tok = vocab[s_row[c]];
            float e = q4k_dot(lm, tok, lm_2p, act, lane) * f;
            if (ch.inv_t > 0.f) e = e * ch.inv_t + chance_g(ch, place + (uint32_t)rows, (uint32_t)tok);
            if (lane == 0) s_ex[c] = e;
        }
    }
    __syncthreads();
    if (g != 0) return;
    float e0 = lane < n ? s_ex[lane] : -3.4e38f, e1 = lane + 32 < n ? s_ex[lane + 32] : -3.4e38f;
    const float best = wave_max(fmaxf(e0, e1));
    float zz = 0.f;
    if (lane < n) zz += expf(e0 - best) - expf(s_val[lane] - best);
    if (lane + 32 < n) zz += expf(e1 - best) - expf(s_val[lane + 32] - best);
    if (lane < G) zz += s_z[lane] * expf(top - best);
    zz = wave_sum(zz);
    const int l0 = wave_first(e0 == best), l1 = wave_first(e1 == best);
    if (lane != 0) return;
    const int row = s_row[l0 < 32 ? l0 : 32 + l1], tok = vocab[row];
    const u32x4 out = {(uint32_t)tok, __float_as_uint(1.f / fmaxf(1.f, zz)), tag, (uint32_t)row};
    *reinterpret_cast<u32x4*>(card) = out;
    if (host) {
        *reinterpret_cast<volatile u32x4*>(host) = out;
        __threadfence_system();
    }
}

}  // namespace r3d
}  // namespace ncx
