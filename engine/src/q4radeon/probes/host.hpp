// host.hpp - for the checks: random weights on the card, and the same products in plain host code.
#pragma once
#define STRATA_USE_HIP 1
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <hip/hip_fp16.h>
#include "strata/quant/strata-quant-common.h"
#include "../launches.cuh"
#include "../lean.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
using namespace strata::q4r;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%d %s: %s\n", __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

__global__ void k_codewords(uint32_t* out) { if (threadIdx.x + blockIdx.x * 256 < 512) out[threadIdx.x + blockIdx.x * 256] = iq3s_grid[threadIdx.x + blockIdx.x * 256]; }
__global__ void k_stamp(uint64_t* out) {
#if Q4R_CARD
    if (threadIdx.x == 0) put<uint64_t>(out, clock100());
#endif
}
// Random bytes, with the scales of the blocks of `kind` put right. kind 0: Q8_0 (34), 1: BF16, 2: F32 in [0, 1), 3: Q4_K (144), 4: IQ4_XS (136), 5: IQ3_S (110), 6: F32 in [-1, 1)
__global__ void k_noise(uint8_t* p, size_t bytes, int kind, uint32_t seed, float scale) {
#if Q4R_CARD
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t step = (size_t)gridDim.x * 256;
    for (; i * 4 < bytes; i += step) {
        uint32_t r = (uint32_t)i * 2654435761u ^ seed; r ^= r >> 15; r *= 0x85EBCA6Bu; r ^= r >> 13; r *= 0xC2B2AE35u; r ^= r >> 16;
        if (kind == 1) { const float a = ((r & 0xffff) / 32768.f - 1.f) * scale, b = ((r >> 16) / 32768.f - 1.f) * scale; r = (as_u(a) >> 16) | (as_u(b) & 0xffff0000u); }
        if (kind == 2) r = as_u((r >> 8) / 16777216.f * scale);
        if (kind == 6) r = as_u(((r >> 8) / 8388608.f - 1.f) * scale);
        reinterpret_cast<uint32_t*>(p)[i] = r;
    }
#endif
}
__global__ void k_scales(uint8_t* p, size_t blocks, int bytes, int second, uint32_t seed, float scale) {
#if Q4R_CARD
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < blocks; i += (size_t)gridDim.x * 256) {
        uint32_t r = (uint32_t)i * 2654435761u ^ seed; r ^= r >> 15; r *= 0x85EBCA6Bu; r ^= r >> 13;
        *reinterpret_cast<_Float16*>(p + i * bytes) = (_Float16)(scale * (0.5f + (r & 0xffff) / 65536.f));
        if (second) *reinterpret_cast<_Float16*>(p + i * bytes + 2) = (_Float16)(scale * 7.f * (0.5f + (r >> 16) / 65536.f));
    }
#endif
}
// Tokens that look like the first one, and choose some of its experts
__global__ void k_alike(float* r, int T, float a) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    for (int t = 1; t < T; ++t) r[t * 8192 + i] = a * r[i] + sqrtf(1.f - a * a) * r[t * 8192 + i];
}
static void alike(std::vector<float>& R, float a) { for (size_t i = 8192; i < R.size(); ++i) R[i] = a * R[i & 8191] + sqrtf(1.f - a * a) * R[i]; }
static hipStream_t st;
static uint32_t *loads_, number_ = 0, experts_ = 0, window_ = WINDOW, expert_window_ = EXPERT_WINDOW; static int early_ = EARLY;  // the order of the loads
static void open_card() { CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking)); CK(hipMalloc(&loads_, 64)); CK(hipMemsetAsync(loads_, 0, 64, st)); }
static uint32_t seed_ = 1;
// scale: of one weight. bits: DENSE for a Q8_0 matrix that may have fewer of them, which is then rounded as soon as it is made
template <class V = uint8_t> V* weights(int kind, size_t n_in, size_t n_out, float scale, int bits = 8) {
    const int per[6] = {32, 1, 1, 256, 256, 256}, bytes[6] = {34, 2, 4, 144, 136, 110};
    const size_t blocks = n_in * n_out / per[kind], total = blocks * bytes[kind];
    uint8_t* p; CK(hipMalloc(&p, (total + 255) & ~(size_t)255));
    k_noise<<<4096, 256, 0, st>>>(p, (total + 3) & ~(size_t)3, kind, ++seed_ * 7919, scale);
    if (kind == 0 || kind > 2) k_scales<<<4096, 256, 0, st>>>(p, blocks, bytes[kind], kind == 3, ++seed_ * 104729, kind == 0 ? scale / 64.f : kind == 3 ? scale / 200.f : kind == 4 ? scale / 1000.f : scale / 120.f);
    if (bits < 8) CK(round_dense(false, st, {p, (int)n_out, (int)(n_in / 256), OF_READ}));
    return reinterpret_cast<V*>(p);
}
// With -DQ4R_LEAN=1 the kernels read most of the dense matrices on fewer bits: they are packed once the host has its copies
template <class W> static void pack(const W& w) {
#if Q4R_LEAN
    const auto go = [](const Dense& d) { CK(pack_dense(false, st, d, false)); };
    if constexpr (std::is_same_v<W, HyperW>) each_dense(w, OF_READ, go);
    else each_dense(w, go);
#endif
}

// ---- plain host code ----
typedef std::vector<float> Vf;
template <class V> std::vector<V> down(const void* p, size_t n) { std::vector<V> h(n); CK(hipStreamSynchronize(st)); CK(hipMemcpy(h.data(), p, n * sizeof(V), hipMemcpyDeviceToHost)); return h; }
static float fp16(const uint8_t* p) { uint16_t h; memcpy(&h, p, 2); const int e = h >> 10 & 31, m = h & 1023; const float v = e == 0 ? ldexpf((float)m, -24) : ldexpf((float)(m | 1024), e - 25); return h >> 15 ? -v : v; }
struct Act { std::vector<int> q; Vf s; int per; };
static Act quant(const Vf& x, int per = 32) {
    Act a{std::vector<int>(x.size()), Vf(x.size() / per), per};
    for (size_t b = 0; b < a.s.size(); ++b) { float m = 0; for (int i = 0; i < per; ++i) m = std::max(m, fabsf(x[b * per + i])); a.s[b] = m / 127.f; for (int i = 0; i < per; ++i) a.q[b * per + i] = m > 0 ? (int)lrintf(x[b * per + i] * (127.f / m)) : 0; }
    return a;
}
static Vf q8_mv(const std::vector<uint8_t>& w, const Act& x, int n_out, int first = 0, int cols = 0) {  // columns first .. first + cols of each row
    const int n_in = (int)(w.size() / 34 * 32 / n_out); if (!cols) cols = n_in;
    Vf y(n_out);
    for (int r = 0; r < n_out; ++r) { float acc = 0; for (int i = 0; i < cols; i += 16) { const uint8_t* b = &w[((size_t)r * n_in + first + i) / 32 * 34]; int s = 0; for (int k = 0; k < 16; ++k) s += (int8_t)b[2 + (i & 31) + k] * x.q[i + k]; acc += s * (fp16(b) * x.s[i / x.per]); } y[r] = acc; }
    return y;
}
static Vf bf_mv(const std::vector<uint16_t>& w, const Vf& x, int n_out) { Vf y(n_out); const size_t n = x.size(); for (int r = 0; r < n_out; ++r) { float a = 0; for (size_t i = 0; i < n; ++i) { const uint32_t u = (uint32_t)w[r * n + i] << 16; float f; memcpy(&f, &u, 4); a += f * x[i]; } y[r] = a; } return y; }
static float sig(float x) { return 1.f / (1.f + expf(-x)); }
static double gap(const float* a, const float* b, size_t n) { double e = 0, s = 0; for (size_t i = 0; i < n; ++i) { const double d = (double)a[i] - b[i]; e += d * d; s += (double)b[i] * b[i]; } return sqrt(e / (s + 1e-30)); }
static double host_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void write_out(Vf& R, const Vf& out, const float (&inject)[4]) { for (int c = 0; c < 4; ++c) for (int d = 0; d < 2048; ++d) R[c * 2048 + d] += out[d] * 2.f * sig(inject[c] / 4.f); }
static Step step_of(uint32_t tag, int pos, int keep, int T) { Step s{tag, pos, keep, T, {}}; for (int t = 0; t < WIDEST; ++t) s.cell[t] = pos + t; return s; }

// ---- experts ----
struct HostMoe { std::vector<uint8_t> sg, su, sd, experts; std::vector<uint16_t> router, shg; int code; size_t gu, slot; std::vector<uint32_t> grid; int n_experts; };
static float unpack(const HostMoe& h, const uint8_t* b, int kind, int i) {  // value i of a block of 256. kind 0: gate or up, 1: down
    if (kind == 1 || h.code == CODE_Q4_K) { const uint8_t* s = b + 4; const int j = i / 32; int sc, mn; if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; } else { sc = (s[j + 4] & 15) | (s[j - 4] >> 6) << 4; mn = s[j + 4] >> 4 | (s[j] >> 6) << 4; } const int q = b[16 + (j / 2) * 32 + i % 32] >> (j % 2 ? 4 : 0) & 15; return fp16(b) * sc * q - fp16(b + 2) * mn; }
    const int j = i / 32;
    if (h.code == CODE_IQ4_XS) { const int sh = b[2] | b[3] << 8, ls = ((b[4 + j / 2] >> (4 * (j % 2))) & 15) | (sh >> (2 * j) & 3) << 4, q = b[8 + j * 16 + i % 16] >> (i % 32 >= 16 ? 4 : 0) & 15; return fp16(b) * (ls - 32) * IQ4_LEVELS[q]; }
    const int k = i / 4, idx = b[2 + k] | (b[66 + k / 8] >> (k % 8) & 1) << 8, mag = h.grid[idx] >> (8 * (i % 4)) & 255, neg = b[74 + i / 8] >> (i % 8) & 1, ls = 1 + 2 * (b[106 + j / 2] >> (4 * (j % 2)) & 15);
    return fp16(b) * ls * (neg ? -mag : mag);
}
static Vf expert_mv(const HostMoe& h, const uint8_t* w, int kind, const Act& x, int n_out) {
    const int n_in = (int)x.q.size(), bytes = kind == 1 || h.code == CODE_Q4_K ? 144 : h.code == CODE_IQ3_S ? 110 : 136; Vf y(n_out);
    for (int r = 0; r < n_out; ++r) { double a = 0; for (int i = 0; i < n_in; ++i) a += (double)unpack(h, w + ((size_t)r * n_in + i) / 256 * bytes, kind, i & 255) * (x.q[i] * x.s[i / 32]); y[r] = (float)a; }
    return y;
}
struct Trace { Vf router, shared; std::vector<Vf> mid; std::vector<int> id; };
static Vf moe(const HostMoe& h, const Vf& x, Trace& tr) {
    const Act a = quant(x);
    Vf l = bf_mv(h.router, x, 256), out(2048, 0.f); tr = Trace{}; tr.router = l;
    std::vector<int> id(256); for (int i = 0; i < 256; ++i) id[i] = i; std::stable_sort(id.begin(), id.end(), [&](int p, int q) { return l[p] > l[q]; });
    float sum = 0; for (int r = 0; r < 8; ++r) sum += expf(l[id[r]] - l[id[0]]);
    tr.mid.resize(8); tr.id.assign(id.begin(), id.begin() + 8); Vf d8[8]; std::vector<std::thread> each;  // nearly all of a check's time goes here: one thread per expert
    for (int r = 0; r < 8; ++r) each.emplace_back([&, r] {
        const uint8_t* e = &h.experts[h.slot * (id[r] % h.n_experts)];
        Vf g = expert_mv(h, e, 0, a, 512), u = expert_mv(h, e + h.gu, 0, a, 512); for (int i = 0; i < 512; ++i) g[i] = g[i] * sig(g[i]) * u[i];
        d8[r] = expert_mv(h, e + 2 * h.gu, 1, quant(g), 2048); tr.mid[r] = std::move(g);
    });
    for (auto& t : each) t.join();
    for (int r = 0; r < 8; ++r) { const float w = expf(l[id[r]] - l[id[0]]) / sum; for (int i = 0; i < 2048; ++i) out[i] += w * d8[r][i]; }
    Vf g = q8_mv(h.sg, a, 512), u = q8_mv(h.su, a, 512); for (int i = 0; i < 512; ++i) g[i] = g[i] * sig(g[i]) * u[i];
    Vf d = q8_mv(h.sd, quant(g, 16), 2048); tr.shared = d; const float s = sig(bf_mv(h.shg, x, 1)[0]); for (int i = 0; i < 2048; ++i) out[i] += s * d[i];
    return out;
}

// ---- hyper-connections, and the memory of a step ----
static float fp16r(float v) { return (float)(_Float16)v; }
template <class V> V* room(size_t n) { V* p; CK(hipMalloc(&p, n * sizeof(V))); CK(hipMemsetAsync(p, 0, n * sizeof(V), st)); return p; }  // on our stream: hipMemset goes through another one and may land after our kernels
template <class V> void up(V* p, const std::vector<V>& h) { CK(hipStreamSynchronize(st)); CK(hipMemcpy(p, h.data(), h.size() * sizeof(V), hipMemcpyHostToDevice)); }
static Vf uniform(size_t n, uint32_t r, float a) { Vf v(n); for (float& x : v) { r = r * 1664525u + 1013904223u; x = ((r >> 8) / 8388608.f - 1.f) * a; } return v; }
static int bad = 0;
static void say(const char* what, int T, int s, int t, double e, double most) { const bool ok = e < most; bad += !ok; printf("%-28s T=%d step %d token %d: gap %.1e %s\n", what, T, s, t, e, ok ? "ok" : "ERROR"); }

struct Hc { HyperW w; std::vector<uint8_t> down_, up_, inj; Vf norm; };
static Hc make_hc() {
    const float a = 1.f / sqrtf(2048.f);
    Hc h; h.w = {weights(0, 8192, 256, 4 * a, DENSE), weights(0, 256, 8192, 0.2f), weights(0, 8192, 4, 2 * a), weights<float>(2, 8192, 1, 1.f)};
    h.down_ = down<uint8_t>(h.w.down, 256 * 8704); h.up_ = down<uint8_t>(h.w.up, 8192 * 272); h.inj = down<uint8_t>(h.w.inject, 4 * 8704); h.norm = down<float>(h.w.norm, 8192);
    pack(h.w);
    return h;
}
static void read_out(const float* R, const Hc& h, Vf& mixed, float (&inject)[4]) {
    Vf x(8192); float rs[4];
    for (int c = 0; c < 4; ++c) { double s = 0; for (int d = 0; d < 2048; ++d) s += (double)R[c * 2048 + d] * R[c * 2048 + d]; rs[c] = 1.f / sqrtf((float)(s / 2048) + 1e-6f); }
    Vf g(8192); for (int k = 0; k < 8192; ++k) g[k] = R[k] * h.norm[k];
    Act a = quant(g); for (int b = 0; b < 256; ++b) a.s[b] *= rs[b / 64];
    Vf lo = q8_mv(h.down_, a, 256), in = q8_mv(h.inj, a, 4);
    for (float& v : lo) { v *= 0.25f; v = v * sig(v); }
    for (int c = 0; c < 4; ++c) inject[c] = in[c];
    Vf up = q8_mv(h.up_, quant(lo), 8192);
    mixed.assign(2048, 0.f);
    for (int c = 0; c < 4; ++c) for (int d = 0; d < 2048; ++d) mixed[d] += R[c * 2048 + d] * h.norm[c * 2048 + d] * rs[c] * sig(up[c * 2048 + d]) * 0.25f;
}
static void turn(float* x, float pos, float theta) { for (int p = 0; p < 32; ++p) { const float g = pos * powf(theta, (float)p), c = cosf(g), s = sinf(g), a = x[p], b = x[p + 32]; x[p] = a * c - b * s; x[p + 32] = a * s + b * c; } }
static void rms(float* x, const float* gamma, int n) { double s = 0; for (int i = 0; i < n; ++i) s += (double)x[i] * x[i]; const float k = 1.f / sqrtf((float)(s / n) + 1e-6f); for (int i = 0; i < n; ++i) x[i] = k * x[i] * gamma[i]; }

struct Common {
    int T; Carver c{}; size_t nb, nw; Step* step; uint32_t* stop; float* given;  // the streams a step starts with [T][8192]
    template <class F> Common(int t, F cut) : T(t) {
        cut(c); nb = c.nb; nw = c.nw; const size_t nt = c.nt; c = Carver{room<uint8_t>(nb), room<uint32_t>(nw), room<uint32_t>(nt + 64)}; cut(c);
        launch(false, st, k_clear, 256, 256, nullptr, 0u, c.tidy, (uint32_t)nt);  // once: their readers empty them
        step = room<Step>(1); stop = room<uint32_t>(16); given = room<float>((size_t)T * 8192);
    }
    Ctx begin(uint32_t tag, int pos, int keep) {
        const Step s = step_of(tag, pos, keep, T); CK(hipMemcpyAsync(step, &s, sizeof s, hipMemcpyHostToDevice, st));
        launch(false, st, k_clear, 256, 256, (uint32_t*)c.bytes, (uint32_t)(nb / 4), c.words, (uint32_t)nw);
        return Ctx{st, true, step, tag, nullptr, stop, loads_, number_, experts_, window_, expert_window_, early_};
    }
    void finish(const Ctx& x) { number_ = x.number; experts_ = x.experts; CK(x.err); CK(hipStreamSynchronize(st)); uint32_t s; CK(hipMemcpy(&s, stop, 4, hipMemcpyDeviceToHost)); if (s) { printf("ERROR: %x gave up waiting\n", s); exit(1); } }
};
template <class F> void with_width(int T, F f) { switch (T) { case 1: f(std::integral_constant<int, 1>{}); break; case 2: f(std::integral_constant<int, 2>{}); break; case 3: f(std::integral_constant<int, 3>{}); break; case 4: f(std::integral_constant<int, 4>{}); break; case 8: f(std::integral_constant<int, 8>{}); break; } }
