// ncx_r3_draft.hpp - the drafter on AMD, made to live in the cache of the card. NCX_R3_DRAFT=0 = the older kernels.
//
// One token of the drafter used to be some 25 launches and 450 us on a RX 7900 XTX, most of it reading 8-bit and bf16 matrices from the memory. Here (ncx_r3_draft.cuh):
//   - the matrices are put in 4 bits when the drafter is loaded, their rotation undone: 47 MB, and 32 MB for the head. They stay in the 96 MB cache from one token to the next.
//     The drafts lose nothing measurable (they are only guesses: the trunk checks every one of them);
//   - a product ends with what the next one reads, so a token is nine launches one after the other;
//   - the routed experts run on the second queue beside the attention and the shared expert;
//   - the rows accepted from the last window go through the first step of the next draft, not through a pass of their own;
//   - the recurrent states of the trunk (50 MB to read and write) go forward once the last draft is there, while the host launches the next window: that time was lost (fix(), join());
//   - a step is launched before the host knows its token. On Windows a launch takes some 45 us to reach the card, a word in mapped memory 3 us: the first kernel of the step waits for
//     that word (queue(), then release()). A step that is not wanted after all is released with nothing to do and is over in a few microseconds.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_r3_draft.cuh"
#include "ncx_r3_wait.cuh"

namespace ncx {

// ---- the matrices on the host -------------------------------------------------------------------------------------------------------------------------------------------------------
namespace r3dhost {

inline float half_f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t u;
    if (e == 31) u = s | 0x7F800000u | m << 13;
    else if (e != 0) u = s | (e + 112u) << 23 | m << 13;
    else {
        float f = (float)m * (1.f / 16777216.f);
        std::memcpy(&u, &f, 4);
        u |= s;
    }
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
inline float bf_f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
// row r of a tensor in S8_K, bf16 or f32, in float and out of its rotation (Hadamard by blocks of 128 columns)
inline bool readable(const Tensor& t) { return t.code == C_BF16 || t.code == C_F32 || (t.code == C_S8_K && t.cols() % 256 == 0); }
inline void row(const uint8_t* base, const Tensor& t, int64_t r, float* out) {
    const int64_t K = t.cols();
    if (t.code == C_F32) {
        std::memcpy(out, base + (size_t)(r * K) * 4, (size_t)K * 4);
    } else if (t.code == C_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + r * K;
        for (int64_t i = 0; i < K; ++i) out[i] = bf_f(p[i]);
    } else {
        const uint8_t* p = base + (size_t)(r * (K / 256)) * 262;
        for (int64_t b = 0; b < K / 256; ++b, p += 262, out += 256) {
            uint16_t hd;
            std::memcpy(&hd, p, 2);
            const float D = half_f(hd);
            for (int i = 0; i < 256; ++i) out[i] = D * ((float)p[2 + (i >> 6)] * (1.f / 255.f)) * (float)(int8_t)p[6 + i];
        }
        out -= K;
    }
    if (!t.fwht) return;
    for (int64_t b = 0; b < K; b += 128) {
        float* x = out + b;
        for (int l = 1; l < 128; l *= 2)
            for (int i = 0; i < 128; i += 2 * l)
                for (int j = i; j < i + l; ++j) {
                    const float u = x[j], v = x[j + l];
                    x[j] = u + v;
                    x[j + l] = u - v;
                }
        for (int i = 0; i < 128; ++i) x[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
    }
}
// 32 weights in 4 bits: q in -8..7 and the scale (of either sign, so that the largest weight can be the -8) that loses the least, among 14 guesses each followed by a least squares fit
inline float quant4(const float* x, int8_t* q) {
    float am = 0.f, big = 0.f;
    for (int i = 0; i < 32; ++i) if (std::fabs(x[i]) > am) { am = std::fabs(x[i]); big = x[i]; }
    if (am == 0.f) {
        std::memset(q, 0, 32);
        return 0.f;
    }
    float best = 1e38f, bs = 0.f;
    for (int k = 0; k < 14; ++k) {
        const float s = (big > 0.f ? -am : am) * 0.125f * (1.06f - 0.045f * (float)k);
        float cc = 0.f, cx = 0.f;
#if defined(__x86_64__) || defined(_M_X64)
        const __m128 inv = _mm_set1_ps(1.f / s), lo = _mm_set1_ps(-8.f), hi = _mm_set1_ps(7.f);
        __m128 vcc = _mm_setzero_ps(), vcx = _mm_setzero_ps();
        for (int i = 0; i < 32; i += 4) {
            const __m128 v = _mm_loadu_ps(x + i), c = _mm_min_ps(_mm_max_ps(_mm_cvtepi32_ps(_mm_cvtps_epi32(_mm_mul_ps(v, inv))), lo), hi);
            vcc = _mm_add_ps(vcc, _mm_mul_ps(c, c));
            vcx = _mm_add_ps(vcx, _mm_mul_ps(c, v));
        }
        float t[4];
        _mm_storeu_ps(t, vcc); cc = t[0] + t[1] + t[2] + t[3];
        _mm_storeu_ps(t, vcx); cx = t[0] + t[1] + t[2] + t[3];
#else
        for (int i = 0; i < 32; ++i) { const float c = std::min(7.f, std::max(-8.f, std::nearbyint(x[i] / s))); cc += c * c; cx += c * x[i]; }
#endif
        if (cc <= 0.f) continue;
        const float err = -cx * cx / cc;  // + the sum of the squares, the same for all
        if (err < best) { best = err; bs = s; }
    }
    float cc = 0.f, cx = 0.f;
    for (int i = 0; i < 32; ++i) {
        const float c = std::min(7.f, std::max(-8.f, std::nearbyint(x[i] / bs)));
        q[i] = (int8_t)c;
        cc += c * c;
        cx += c * x[i];
    }
    return cc > 0.f ? cx / cc : 0.f;
}
inline float quant8(const float* x, int8_t* q) {
    float am = 0.f;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[i]));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    for (int i = 0; i < 32; ++i) q[i] = (int8_t)std::nearbyint(x[i] * inv);
    return am * (1.f / 127.f);
}

// A matrix in the layout of a Shape (ncx_r3_draft.cuh). rows(r, out) gives row r in float.
struct Packed {
    std::vector<uint8_t> w;
    std::vector<uint16_t> s;
};
template <class S, int NB, class F>
inline Packed pack(int n_rows, F&& rows) {
    Packed o;
    const int tiles = n_rows / 32;
    o.w.resize((size_t)tiles * S::tile_codes);
    o.s.resize((size_t)tiles * S::tile_scales / 2);
    std::atomic<int> next{0};
    auto work = [&] {
        std::vector<float> x((size_t)NB * 32);
        for (int t; (t = next.fetch_add(1)) < tiles;) {
            for (int l = 0; l < 32; ++l) {
                rows(t * 32 + l, x.data());
                for (int b = 0; b < NB; ++b) {
                    int8_t q[32];
                    const float sc = S::V == 1 ? quant4(x.data() + b * 32, q) : quant8(x.data() + b * 32, q);
                    const int g = b / S::L, i = b % S::L;
                    o.s[((size_t)(t * S::waves + g) * 32 + l) * S::L + i] = f_bf16(sc);
                    uint8_t* c = o.w.data() + (size_t)t * S::tile_codes + (size_t)(b * S::V) * 512 + l * 16;
                    if (S::V == 1) for (int j = 0; j < 16; ++j) c[j] = (uint8_t)((q[j] + 8) | (q[16 + j] + 8) << 4);
                    else { std::memcpy(c, q, 16); std::memcpy(c + 512, q + 16, 16); }
                }
            }
        }
    };
    std::vector<std::thread> th;
    const int n = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
    for (int i = 1; i < n; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    return o;
}

}  // namespace r3dhost

// The word of the host, in mapped memory: the number of the step, then rows | live << 8 (Turn), or the rows the states of the trunk keep.
struct DraftGo {
    uint32_t tag, what;
};
constexpr uint32_t DRAFT_LIMIT_MS = 1200;  // Windows resets a driver whose card does not answer for 2 s

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
// Waits until the word has reached `tag`: these numbers only grow, and the word may have gone further.
__device__ __forceinline__ void draft_reach(const uint32_t* word, uint32_t tag, uint32_t* stop, uint32_t who) {
    const uint64_t t0 = r3wait::clock100();
    for (uint32_t turn = 1; (int32_t)(r3wait::poll32(word) - tag) < 0; ++turn) {
        if ((turn & 63) != 0) continue;
        if (r3wait::poll32(stop) != 0) return;
        if (r3wait::clock100() - t0 > (uint64_t)DRAFT_LIMIT_MS * 100000u) {
            r3wait::put(*stop, r3wait::gave_up(who, r3wait::clock100()));
            return;
        }
    }
}
#endif
// One wave: waits for another queue. `w` null: always; else only when a draft is wanted. word2: the same for a third queue, always.
__global__ void k_draft_wait(const uint32_t* word, uint32_t tag, const uint32_t* word2, uint32_t tag2, uint32_t* stop, r3d::When w, uint32_t who) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if (threadIdx.x != 0) return;
    if (word && (!w.turn || w.draft() != 0)) draft_reach(word, tag, stop, who);
    if (word2) draft_reach(word2, tag2, stop, who);
#endif
}
// One wave: the number of rows the states of the trunk keep, when the host gives it.
__global__ void k_draft_fix(const DraftGo* go, uint32_t tag, uint32_t* stop, uint32_t* n) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if (threadIdx.x != 0) return;
    r3wait::put(*n, r3wait::wait_for(go, tag, stop, DRAFT_LIMIT_MS, r3wait::WHO_FIX));
    __threadfence();
#endif
}
// One wave: what came before it on its queue is done.
__global__ void k_draft_say(uint32_t* word, uint32_t tag) {
    if (threadIdx.x == 0) {
        r3wait::put(*word, tag);
        __threadfence();
    }
}
// The first kernel of a step: the word of the host, then the inputs of the first matrix. Groups of 32 waves, a block of 32 values each; the first wave of a group waits, the others sleep.
// The rows of the embeddings are in mapped memory, written before the word. hid null: the hidden half was made by the step before.
__global__ void k_draft_open(const DraftGo* go, uint32_t tag, uint32_t* stop, r3d::Turn* turn, const uint16_t* __restrict__ emb, const uint16_t* __restrict__ hid,
                             const float* __restrict__ we, const float* __restrict__ wh, r3d::Act* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using namespace r3d;
    __shared__ uint32_t s_what;
    if (threadIdx.x == 0) s_what = r3wait::wait_for(go, tag, stop, DRAFT_LIMIT_MS, r3wait::WHO_OPEN);
    __syncthreads();
    __threadfence_system();
    const uint32_t what = s_what;
    const int rows = (int)(what & 255u);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        r3wait::put(turn->rows, what & 255u);
        r3wait::put(turn->live, what >> 8 & 255u);
    }
    const int x = blockIdx.x * 32 + (threadIdx.x >> 5), lane = threadIdx.x & 31, r = hid ? x / 192 : 0, b = hid ? x - r * 192 : x;
    if (r >= rows) return;
    const int i = (b >= 96 ? b - 96 : b) * 32 + lane;
    const float v = __uint_as_float((uint32_t)(b >= 96 ? hid : emb)[(size_t)r * D_H + i] << 16);
    put_act(out + r, b, v * (b >= 96 ? wh : we)[i], v * v, lane);
#endif
}
class R3Draft {
public:
    static constexpr int ROWS = 8, READ_ROWS = 64;  // rows of a step; rows that cells() takes at a time
    bool ready = false;
    bool lm_2p = false;

    // `there`: which of the 512 experts are on the card, nullptr = all. `lm`: the head of the trunk in Q4_K; the tables of the 2-bit head are those of the engine, filled with its own kernels.
    bool load(const Pack& p, int ring_cells, const uint8_t* lm_q4k, const int32_t* vocab, const void* codes, const void* scales, int tiles, float clamp_, float routed_scale, const uint8_t* there, size_t* bytes) {
        using namespace r3d;
        const char* env = std::getenv("NCX_R3_DRAFT");
        if ((env && std::atoi(env) == 0) || !ahead_card_ok()) return false;
        if (!lm_q4k || ring_cells > 8192 || (ring_cells & 31) || tiles > 5 * 512) return false;
        const std::string L = "mtp_layers.0.";
        auto get = [&](const std::string& n, int64_t r, int64_t c) -> const Tensor* {
            const Tensor* t = p.find(n);
            return t && t->numel() == r * c && t->cols() == c && r3dhost::readable(*t) ? t : nullptr;
        };
        const Tensor *lin = get("mtp_linear.weight", D_H, 2 * D_H), *wq = get(L + "attention.wq.weight", 4096, D_H), *wo_ = get(L + "attention.wo.weight", D_H, 4096),
                     *wk = get(L + "attention.wk.weight", 256, D_H), *wv = get(L + "attention.wv.weight", 256, D_H), *gate_ = get(L + "gate.weight", 512, D_H),
                     *down = get(L + "routed_expert_down_proj.weight", D_LAT, D_H), *up = get(L + "routed_expert_up_proj.weight", D_H, D_LAT),
                     *w1_ = get(L + "shared_experts.w1.weight", 4096, D_H), *w2_ = get(L + "shared_experts.w2.weight", D_H, 4096);
        const Tensor* nt[6] = {get("mtp_norm_e.weight", 1, D_H), get("mtp_norm_h.weight", 1, D_H), get(L + "attention_norm.weight", 1, D_H), get(L + "shortcut_moe_pre_norm.weight", 1, D_H),
                               get(L + "ffn_norm.weight", 1, D_H), get("mtp_norm.weight", 1, D_H)};
        const Tensor* rb = get(L + "router_biases", 1, 512);
        if (!lin || !wq || !wo_ || !wk || !wv || !gate_ || !down || !up || !w1_ || !w2_ || !rb) return false;
        for (const Tensor* t : nt) if (!t) return false;
        auto rows = [&](const Tensor* t) { const uint8_t* b = p.ptr(*t); return [b, t](int r, float* o) { r3dhost::row(b, *t, r, o); }; };
        bytes_ = bytes;
        ok = true;
        m_lin = send(r3dhost::pack<ShLin, 192>(D_H, rows(lin)));
        m_q = send(r3dhost::pack<ShQ, 96>(4096, rows(wq)));
        m_kvg = send(r3dhost::pack<ShKvg, 96>(KVG_TILES * 32, [&](int r, float* o) {
            if (r < 256) rows(wk)(r, o);
            else if (r < 512) rows(wv)(r - 256, o);
            else if (r < 1024) rows(gate_)(r - 512, o);
            else rows(down)(r - 1024, o);
        }));
        m_o = send(r3dhost::pack<ShO, 128>(D_H, rows(wo_)));
        m_w1 = send(r3dhost::pack<ShQ, 96>(4096, rows(w1_)));
        m_w2 = send(r3dhost::pack<ShW2, 152>(D_H, [&](int r, float* o) { rows(w2_)(r, o); rows(up)(r, o + 4096); }));
        {
            std::vector<float> n(6 * D_H), b(512);
            for (int i = 0; i < 6; ++i) r3dhost::row(p.ptr(*nt[i]), *nt[i], 0, n.data() + i * D_H);
            r3dhost::row(p.ptr(*rb), *rb, 0, b.data());
            for (float& v : b) if (!(v == v)) v = 0.f;
            if (there) for (int e = 0; e < 512; ++e) if (!there[e]) b[(size_t)e] = -1e6f;  // not on the card: never among the best
            norm = room<float>(n.size());
            bias = room<float>(512);
            if (ok) ok = cudaMemcpy(norm, n.data(), n.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(bias, b.data(), 2048, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        a_lin = room<Act>(ROWS); a_a = room<Act>(ROWS); a_s = room<Act>(ROWS);
        a_q = room<Act>(1); a_o = room<Act>(1); a_f = room<Act>(1); a_w = room<Act>(1); a_x = room<Act>(1);
        u0 = room<float>((size_t)ROWS * D_H); u1 = room<float>(D_H); kv = room<float>((size_t)ROWS * 512); gate = room<float>(512);
        c_lin = room<Act>(READ_ROWS); c_a = room<Act>(READ_ROWS); c_kv = room<float>((size_t)READ_ROWS * 512);
        n_fix = room<uint32_t>(16);
        lat = room<uint16_t>(D_LAT); zr = room<uint16_t>(D_LAT); ids = room<int32_t>(16); wts = room<float>(16);
        att = room<AttGroup>(272); tile = room<HeadTile>((size_t)tiles); tm = room<float>((size_t)tiles); tz = room<float>((size_t)tiles); pick = room<Picked>(1); tags = room<uint32_t>(64); d_turn = room<Turn>(1);
        if (ok) ok = cudaMemset(tags, 0, 256) == cudaSuccess && cudaMemset(ids, 0, 16 * sizeof(int32_t)) == cudaSuccess;  // a step without a draft runs the experts of the one before
        void *hb = nullptr, *db = nullptr;
        if (ok) ok = cudaHostAlloc(&hb, sizeof(Box), cudaHostAllocMapped) == cudaSuccess && cudaHostGetDevicePointer(&db, hb, 0) == cudaSuccess;
        if (ok) std::memset(hb, 0, sizeof(Box));
        h_box = static_cast<Box*>(hb);
        d_box = static_cast<Box*>(db);
        r3wait::stop_words[1] = ok ? &h_box->stop : nullptr;
        if (!ok) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ncx] NCX_R3_DRAFT: no room on the card, the older kernels are used\n");
            return false;
        }
        lm = lm_q4k; voc = vocab; cod = codes; sca = scales; nt_ = tiles; W = ring_cells; clamp = clamp_; rscale = routed_scale;
        return ready = true;
    }

    struct Ring { int8_t *k, *v; float *ks, *vs; };
    // The keys and values of `rows` (token, hidden state) pairs whose first position is `pos`: what a read leaves to the drafter. emb: bf16, mapped or on the card. first: the hidden
    // state of the first row, hid: those of the others. 64 rows go side by side: 3,000 rows in 7 ms on a RX 7900 XTX, and 42 ms with the 8 of a step.
    void cells(const uint16_t* emb, const uint16_t* first, const uint16_t* hid, int rows, int pos, const Ring& r, cudaStream_t st) {
        using namespace r3d;
        for (int o = 0; o < rows; o += READ_ROWS) {
            const int n = std::min(READ_ROWS, rows - o), groups = (n + 7) / 8;
            const uint16_t* h = hid + (size_t)o * D_H;
            k_lin_in<<<dim3(192, n), 32, 0, st>>>(emb + (size_t)o * D_H, o ? h - D_H : first, h, norm, norm + D_H, c_lin);
            k_tile_rows<ShLin, 8, 12, EndCell><<<dim3(D_H / 32, groups), ShLin::waves * 32, 0, st>>>(m_lin, c_lin, D_H, D_H, EndCell{norm + 2 * D_H, c_a}, n);
            k_tile_rows<ShKvg, 8, ShKvg::waves, EndCellKv><<<dim3(KVG_KV, groups), ShKvg::waves * 32, 0, st>>>(m_kvg, c_a, D_H, 0, EndCellKv{c_kv}, n);
            k_att_append<<<n, 256, 0, st>>>(c_kv, a_q, r.k, r.v, r.ks, r.vs, att, Where{pos + o, 0, n, W - 1}, When{nullptr, n});  // the scores it leaves are not used
        }
    }

    // The queues: the one of the trunk, the one of the routed experts, the one of the copies (idle between two windows). All three may be the same.
    struct Queues { cudaStream_t st, sx, sc; cudaEvent_t kick; };
    struct Commit { const GdpCommitDesc* d = nullptr; int n = 0, heads = 0; float low = 0.f; };

    // Launches one token of the drafter, without its rows. First step: at most `rows` pairs (token, hidden state), the last one makes the draft, all of them enter the ring at pos,
    // pos + 1... Later steps: hid = nullptr, one row, the hidden state is the one the step before left. commit: the recurrent states of the trunk go forward too, see fix().
    // chance: how the draft is chosen. routed(ids, weights, latent, out, K, queue) launches the experts. Nothing may wait for these queues before release().
    template <class Routed>
    void queue(const uint16_t* hid, int rows, int pos, int lo, const Ring& r, int K, const Commit& commit, const Chance& chance, r3d::Picked* host, uint32_t tag, const Queues& q, Routed&& routed) {
        using namespace r3d;
        if (waiting) lost("two steps are waiting");
        waiting = true;
        const cudaStream_t st = q.st, sx = q.sx, sc = q.sc;
        const uint32_t t0 = ++turn_;
        const int slot = (int)(t0 % SLOTS);
        const uint16_t* emb = d_box->emb[slot][0];
        const Where w{pos, std::max(lo, pos + rows - W), rows, W - 1};
        const When n{d_turn, rows};
        uint32_t *stop = &d_box->stop, *t_lin = tags, *t_exp = tags + 16, *t_com = tags + 32;
        const int og = hid ? 6 * rows : 3;
        k_draft_open<<<og, 1024, 0, st>>>(d_box->go + slot, t0, stop, d_turn, emb, hid, norm, norm + D_H, a_lin);
        linear(rows, n, st);
        k_draft_say<<<1, 32, 0, st>>>(t_lin, t0);
        launch_beside(&k_tile<ShQ, 1, 12, EndQ>, dim3(128), dim3(ShQ::waves * 32), st, m_q, (const Act*)a_a, D_H, 0, EndQ{a_q}, n);
        launch_beside(&k_tile_at<ShKvg, EndKv>, dim3(rows * KVG_KV), dim3(ShKvg::waves * 32), st, m_kvg, D_H, EndKv{a_a, kv}, n);
        if (commit.n > 0 && sc != st) {  // third queue: waits for fix()
            if (fix_tag) lost("two moves of the states are waiting");
            fix_tag = t0;
            fix_known = false;
            k_draft_fix<<<1, 32, 0, sc>>>(d_box->fix + slot, t0, stop, n_fix);
            launch_gdp_commit(commit.d, std::min(commit.n, FIX_FIRST), n_fix, commit.heads, commit.low, sc);
            k_draft_say<<<1, 32, 0, sc>>>(t_com, t0);
            if (commit.n > FIX_FIRST) launch_gdp_commit(commit.d + FIX_FIRST, commit.n - FIX_FIRST, n_fix, commit.heads, commit.low, sc);
            k_draft_say<<<1, 32, 0, sc>>>(t_com + 8, t0);
            send_launches(q.kick, sc);
        }
        // second queue: router and experts
        k_draft_wait<<<1, 32, 0, sx>>>(t_lin, t0, nullptr, 0u, stop, When{nullptr, 1}, r3wait::WHO_LIN);
        k_tile_at<ShKvg, EndGate><<<KVG_TILES - KVG_KV, ShKvg::waves * 32, 0, sx>>>(m_kvg, D_H, EndGate{a_s, gate, lat}, n);
        k_route<<<1, 256, 0, sx>>>(gate, bias, K, rscale, ids, wts, n);
        routed(ids, wts, lat, zr, K, sx);
        k_latent_in<<<D_LAT / 32, 32, 0, sx>>>(zr, a_w, n);
        k_draft_say<<<1, 32, 0, sx>>>(t_exp, t0);
        send_launches(q.kick, sx);
        // first queue: attention, shared expert
        const int g0 = w.lo >> 5, ng = w.pos > w.lo ? ((w.pos - 1) >> 5) - g0 + 1 : 0;
        k_att_append<<<rows, 256, 0, st>>>(kv, a_q, r.k, r.v, r.ks, r.vs, att + ng, w, n);
        if (ng > 0) launch_beside(&k_att_score, dim3(ng), dim3(32), st, (const Act*)a_q, (const int8_t*)r.k, (const float*)r.ks, (const float*)r.vs, att, w, n);
        k_att_value<<<8, 512, 0, st>>>(att, r.v, a_o, ng + rows, w, n);
        k_tile<ShO, 1, 16, EndO><<<D_H / 32, ShO::waves * 32, 0, st>>>(m_o, a_o, 0, 0, EndO{u0, norm + 4 * D_H, u1, a_f}, n);
        k_tile<ShQ, 1, 12, EndW1><<<128, ShQ::waves * 32, 0, st>>>(m_w1, a_f, D_H, 0, EndW1{a_w, clamp}, n);
        k_draft_wait<<<1, 32, 0, st>>>(t_exp, t0, nullptr, 0u, stop, When{nullptr, 1}, r3wait::WHO_EXP);  // draft or not: the experts share their scratch with the trunk
        k_tile<ShW2, 1, 16, EndW2><<<D_H / 32, ShW2::waves * 32, 0, st>>>(m_w2, a_w, 0, D_LAT, EndW2{u1, norm + 5 * D_H, norm + D_H, a_x, a_lin}, n);
        k_head_score<3><<<nt_, 96, 0, st>>>(static_cast<const u32x4*>(cod), static_cast<const uint32_t*>(sca), voc, a_x, D_H, tile, tm, tz, chance, (uint32_t)pos + 1u, n);
        k_head_end<<<1, 512, 0, st>>>(tile, tz, nt_, voc, lm, lm_2p, a_x, D_H, pick, host, tag, chance, (uint32_t)pos + 1u, n);
        if (commit.n > 0 && sc == st) launch_gdp_commit(commit.d, commit.n, &d_box->fix[slot].what, commit.heads, commit.low, st);  // behind the step: release() has written the number
        send_launches(q.kick, st);
    }
    // The step launched last starts. rows: how many of its rows there are (their embeddings, bf16, emb(i)). live = false: no draft, only the cells. (0, false): the step is dropped.
    // commit: when the step was launched with one, the number of rows of the window that the states keep.
    template <class Emb>
    void release(int rows, bool live, int commit, Emb&& emb) {
        if (!waiting) lost("no step is waiting");
        waiting = false;
        const int slot = (int)(turn_ % SLOTS);
        for (int i = 0; i < rows; ++i) std::memcpy(h_box->emb[slot][i], emb(i), sizeof h_box->emb[0][0]);
#if defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
        h_box->fix[slot].what = (uint32_t)commit;
        say(h_box->go[slot], turn_, (uint32_t)rows | (live && rows > 0 ? 256u : 0u));
        if (fix_tag == turn_) {
            fix_known = true;
            if (!live) fix();
        }
    }
    // The last draft is there, or none is wanted: the states of the trunk go forward by the rows its last window keeps. Without a third queue this was done behind the step.
    void fix() {
        if (!fix_tag) return;
        if (!fix_known) lost("the states cannot go forward yet");
        DraftGo& g = h_box->fix[fix_tag % SLOTS];
        say(g, fix_tag, g.what);
        join_[0] = join_[1] = fix_tag;
        fix_tag = 0;
    }
    // What is launched on `st` from now on finds the first FIX_FIRST states up to date (part 0), or the others (part 1).
    static constexpr int FIX_FIRST = 8;
    bool join(int part, cudaStream_t st) {  // true: a wait went to `st`, and a kernel launched beside what was there before it would not be held back by it
        if (part == 0) fix();
        if (!join_[part]) return false;
        k_draft_wait<<<1, 32, 0, st>>>(tags + 32 + 8 * part, join_[part], nullptr, 0u, &d_box->stop, r3d::When{nullptr, 1}, r3wait::WHO_STATES);
        join_[part] = 0;
        return true;
    }
    void join(cudaStream_t st) { (void)join(0, st); (void)join(1, st); }
    bool waiting = false;  // a step is launched and not released

private:
    static constexpr int SLOTS = 8;
    struct alignas(64) Box {
        DraftGo go[SLOTS];
        alignas(64) DraftGo fix[SLOTS];
        alignas(64) uint32_t stop, unused[31], noted[32];  // r3wait::note() writes behind `stop`
        alignas(64) uint16_t emb[SLOTS][ROWS][r3d::D_H];
    };
    [[noreturn]] static void lost(const char* what) {
        std::fprintf(stderr, "[ncx] NCX_R3_DRAFT: %s. NCX_R3_DRAFT=0 turns this path off.\n", what);
        r3wait::tell_stops();
        std::fflush(stderr);
        std::_Exit(9);
    }
    void say(DraftGo& to, uint32_t tag, uint32_t what) {  // one store: the number and what goes with it are seen together
        const DraftGo g{tag, what};
        uint64_t v;
        std::memcpy(&v, &g, 8);
        *reinterpret_cast<volatile uint64_t*>(&to) = v;
#if defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
        if (*const_cast<const volatile uint32_t*>(&h_box->stop)) lost("a wait gave up");
    }
    void linear(int rows, const r3d::When& n, cudaStream_t st) {
        using namespace r3d;
        const EndLin e{u0, norm + 2 * D_H, norm + 3 * D_H, a_a, a_s};
        const dim3 g(D_H / 32), b(ShLin::waves * 32);
        switch (rows) {
            case 1: k_tile<ShLin, 1, 12, EndLin><<<g, b, 0, st>>>(m_lin, a_lin, D_H, D_H, e, n); break;
            case 2: k_tile<ShLin, 2, 12, EndLin><<<g, b, 0, st>>>(m_lin, a_lin, D_H, D_H, e, n); break;
            case 3: k_tile<ShLin, 3, 12, EndLin><<<g, b, 0, st>>>(m_lin, a_lin, D_H, D_H, e, n); break;
            case 4: k_tile<ShLin, 4, 12, EndLin><<<g, b, 0, st>>>(m_lin, a_lin, D_H, D_H, e, n); break;
            default: k_tile<ShLin, 8, 12, EndLin><<<g, b, 0, st>>>(m_lin, a_lin, D_H, D_H, e, n); break;  // the vectors past `rows` are computed for nothing
        }
    }
    template <class T>
    T* room(size_t n) {
        void* v = nullptr;
        if (ok && cudaMalloc(&v, n * sizeof(T)) != cudaSuccess) ok = false;
        if (ok && bytes_) *bytes_ += n * sizeof(T);
        return ok ? static_cast<T*>(v) : nullptr;
    }
    r3d::Mat send(const r3dhost::Packed& h) {
        r3d::Mat m;
        uint8_t* w = room<uint8_t>(h.w.size());
        uint16_t* s = room<uint16_t>(h.s.size());
        if (ok) ok = cudaMemcpy(w, h.w.data(), h.w.size(), cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(s, h.s.data(), h.s.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
        m.w = w;
        m.s = s;
        return m;
    }

    bool ok = false;
    size_t* bytes_ = nullptr;
    r3d::Mat m_lin, m_q, m_kvg, m_o, m_w1, m_w2;
    float *norm = nullptr, *bias = nullptr, *u0 = nullptr, *u1 = nullptr, *kv = nullptr, *gate = nullptr, *wts = nullptr, *tm = nullptr, *tz = nullptr;
    r3d::Act *a_lin = nullptr, *a_a = nullptr, *a_s = nullptr, *a_q = nullptr, *a_o = nullptr, *a_f = nullptr, *a_w = nullptr, *a_x = nullptr;
    r3d::Act *c_lin = nullptr, *c_a = nullptr;  // the rows of cells(), with their keys and values
    float* c_kv = nullptr;
    uint16_t *lat = nullptr, *zr = nullptr;
    int32_t* ids = nullptr;
    r3d::AttGroup* att = nullptr;
    r3d::HeadTile* tile = nullptr;
    r3d::Picked* pick = nullptr;
    uint32_t *tags = nullptr, *n_fix = nullptr, turn_ = 0;
    uint32_t fix_tag = 0, join_[2] = {0, 0};  // the step whose move of the states waits for fix(); the one the next kernels of `st` must wait for
    bool fix_known = false;
    r3d::Turn* d_turn = nullptr;
    Box *h_box = nullptr, *d_box = nullptr;
    const uint8_t* lm = nullptr;
    const int32_t* voc = nullptr;
    const void *cod = nullptr, *sca = nullptr;
    int nt_ = 0, W = 0;
    float clamp = 16.f, rscale = 1.f;
};

}  // namespace ncx
