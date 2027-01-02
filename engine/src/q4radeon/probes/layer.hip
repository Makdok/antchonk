// layer.hip - checks the kernels of a recurrent layer and of its experts against plain host code on random weights, then times a chain of such layers.
//   layer.exe check        every stage of one layer, 1 to 4 and 8 tokens per step, four steps in a row (the later ones keep all or a part of the tokens before them)
//   layer.exe bits         the same tokens by steps of 1 and of 2, 3, 4 or 8: the streams and the recurrent state must have the same bits
//   layer.exe time [L] [window] [early] [expert window] [alike]   L layers of distinct random weights, whole steps, card clock. alike: 0 to 1, how much the tokens of a step look alike
//   layer.exe scan [L] [T]                                the same for several windows, and several parts of the next layer launched before the experts
#include "host.hpp"
#include <array>
#include <functional>

static float alike_ = 0.f;
struct Layer {
    HyperW hc[2]; GdnW g; MoeW m; uint8_t* experts;
};
static Layer make_layer(int code) {
    const int n_experts = 256;
    Layer l{};
    const float a = 1.f / sqrtf(2048.f);
    for (int i = 0; i < 2; ++i) l.hc[i] = {weights(0, 8192, 256, 4 * a, DENSE), weights(0, 256, 8192, 0.2f), weights(0, 8192, 4, 2 * a), weights<float>(2, 8192, 1, 1.f)};
    l.g.qkv = weights(0, 2048, 8192, 2 * a, DENSE); l.g.gate = weights(0, 2048, 4096, 2 * a, DENSE); l.g.out = weights(0, 4096, 2048, a, DENSE);
    l.g.beta = weights<uint16_t>(1, 2048, 32, a); l.g.alpha = weights<uint16_t>(1, 2048, 32, a);
    l.g.conv = weights<float>(2, 4, 8192, 0.5f); l.g.dt = weights<float>(2, 32, 1, 0.1f); l.g.a = weights<float>(2, 32, 1, -0.3f); l.g.norm = weights<float>(2, 128, 1, 1.f);
    l.g.state = weights<float>(2, 128 * 32, 128, 0.02f); l.g.ring = weights<float>(2, RING, 8192, 0.5f); ++seed_;  // the others keep the numbers they had when there was a second copy of the state (HASH)
    l.m.router = weights<uint16_t>(1, 2048, 256, 3 * a); l.m.shared_gate = weights<uint16_t>(1, 2048, 1, a);
    l.m.sgate = weights(0, 2048, 512, 2 * a, DENSE); l.m.sup = weights(0, 2048, 512, 2 * a, DENSE); l.m.sdown = weights(0, 512, 2048, 2 * a, DENSE); l.m.code = code;
    const bool q3 = code == CODE_IQ3_S;
    const size_t gu = q3 ? 450560 : 557056, slot = 2 * gu + 589824;
    CK(hipMalloc(&l.experts, slot * n_experts));
    k_noise<<<8192, 256, 0, st>>>(l.experts, slot * n_experts, 0, ++seed_ * 7919, 1.f);
    for (int e = 0; e < n_experts; ++e) {
        uint8_t* p = l.experts + slot * e;
        k_scales<<<64, 256, 0, st>>>(p, 2 * gu / (q3 ? 110 : 136), q3 ? 110 : 136, 0, ++seed_ * 104729, 2 * a / (q3 ? 120.f : 1000.f));
        k_scales<<<64, 256, 0, st>>>(p + 2 * gu, 4096, 144, 1, ++seed_ * 104729, 2 * a / 200.f);
    }
    l.m.experts = l.experts; l.m.stride = (uint32_t)slot;
    return l;
}
static void pack(const Layer& l) { pack(l.hc[0]); pack(l.hc[1]); pack(l.g); pack(l.m); }

struct Past { Vf state, ring; };  // what a token leaves to the next ones
struct HostLayer : HostMoe, Past { std::vector<uint8_t> down_[2], up[2], inj[2], qkv, gate, out; Vf norm[2], conv, dt, a, gn; std::vector<uint16_t> beta, alpha; };
static void read_out(const Vf& R, const HostLayer& h, int i, Vf& mixed, float (&inject)[4]) {
    Vf x(8192); float rs[4];
    for (int c = 0; c < 4; ++c) { double s = 0; for (int d = 0; d < 2048; ++d) s += (double)R[c * 2048 + d] * R[c * 2048 + d]; rs[c] = 1.f / sqrtf((float)(s / 2048) + 1e-6f); }
    Vf g(8192); for (int k = 0; k < 8192; ++k) g[k] = R[k] * h.norm[i][k];
    Act a = quant(g); for (int b = 0; b < 256; ++b) a.s[b] *= rs[b / 64];
    Vf lo = q8_mv(h.down_[i], a, 256), in = q8_mv(h.inj[i], a, 4);
    for (float& v : lo) { v *= 0.25f; v = v * sig(v); }
    for (int c = 0; c < 4; ++c) inject[c] = in[c];
    Vf up = q8_mv(h.up[i], quant(lo), 8192);
    mixed.assign(2048, 0.f);
    for (int c = 0; c < 4; ++c) for (int d = 0; d < 2048; ++d) mixed[d] += R[c * 2048 + d] * h.norm[i][c * 2048 + d] * rs[c] * sig(up[c * 2048 + d]) * 0.25f;
}
struct GdnTrace { Vf y, z, be, al, o, out; };
static Vf gdn(HostLayer& h, const Vf& x, int pos, GdnTrace& tr) {
    const Act a = quant(x);
    Vf raw = q8_mv(h.qkv, a, 8192), z = q8_mv(h.gate, a, 4096), be = bf_mv(h.beta, x, 32), al = bf_mv(h.alpha, x, 32), y(8192);
    for (int c = 0; c < 8192; ++c) { float s = raw[c] * h.conv[c * 4 + 3]; for (int k = 0; k < 3; ++k) s += h.ring[((pos - 3 + k) & (RING - 1)) * 8192 + c] * h.conv[c * 4 + k]; y[c] = s * sig(s); h.ring[(pos & (RING - 1)) * 8192 + c] = raw[c]; }
    tr.y = y; tr.be = be; tr.al = al; tr.z = z; for (int i = 0; i < 4096; ++i) tr.z[i] = h.gn[i & 127] * sig(z[i]);
    for (int b = 0; b < 32; ++b) { double s = 0; for (int i = 0; i < 128; ++i) s += (double)y[b * 128 + i] * y[b * 128 + i]; const float n = 1.f / sqrtf((float)s + 1e-6f); for (int i = 0; i < 128; ++i) y[b * 128 + i] *= n; }
    Vf o(4096);
    for (int hd = 0; hd < 32; ++hd) {
        const float *q = &y[(hd & 15) * 128], *k = &y[2048 + (hd & 15) * 128], *v = &y[4096 + hd * 128], b = sig(be[hd]), g = expf(log1pf(expf(al[hd] + h.dt[hd])) * h.a[hd]);
        float oc[128]; double ss = 0;
        for (int j = 0; j < 128; ++j) {
            float kv = 0, t = 0; for (int i = 0; i < 128; ++i) kv += h.state[(i * 32 + hd) * 128 + j] * k[i];
            const float d = (v[j] - g * kv) * b;
            for (int i = 0; i < 128; ++i) { float& s = h.state[(i * 32 + hd) * 128 + j]; s = g * s + k[i] * d; t += s * q[i]; }
            oc[j] = t / sqrtf(128.f); ss += (double)oc[j] * oc[j];
        }
        const float n = 1.f / sqrtf((float)(ss / 128) + 1e-6f);
        for (int j = 0; j < 128; ++j) o[hd * 128 + j] = oc[j] * n * h.gn[j] * sig(z[hd * 128 + j]);
    }
    tr.o = o; return tr.out = q8_mv(h.out, quant(o), 2048);
}
// the places where two rows of numbers differ most
static void worst(const char* what, const float* a, const float* b, int n) {
    double e = gap(a, b, n); int w = 0; for (int i = 0; i < n; ++i) if (fabs(a[i] - b[i]) > fabs(a[w] - b[w])) w = i;
    printf(" %s %.1e (worst at %d: %g instead of %g);", what, e, w, a[w], b[w]);
}
// How many different experts the tokens of a step have chosen in a layer
static int distinct(const Places& p, int T) {
    const Vf y = down<float>(p.r.y, (size_t)T * 576); std::vector<char> there(256); int n = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int> id(256); for (int i = 0; i < 256; ++i) id[i] = i;
        auto v = [&](int i) { return y[t * 576 + i] + y[t * 576 + 288 + i]; };
        std::partial_sort(id.begin(), id.begin() + 8, id.end(), [&](int a, int b) { return v(a) > v(b); });
        for (int r = 0; r < 8; ++r) { n += !there[id[r]]; there[id[r]] = 1; }
    }
    return n;
}
struct Bench {
    int T; Carver c{}; size_t nb = 0, nw = 0; std::vector<Places> p; Streams end{}; int sure = 0, last = 0; Step* step; uint32_t* stop; uint32_t* codewords; float* given; std::vector<std::vector<Replay>> reps;
    Bench(int t, int layers) : T(t) {
        Carver n{}; for (int l = 0; l < layers; ++l) n.layer(T); n.streams(T); nb = n.nb; nw = n.nw;
        uint8_t* b; uint32_t *w, *o; CK(hipMalloc(&b, nb)); CK(hipMalloc(&w, nw * 4)); CK(hipMalloc(&o, n.nt * 4 + 256)); c = Carver{b, w, o};
        launch(false, st, k_clear, 256, 256, nullptr, 0u, o, (uint32_t)n.nt);  // once: their readers empty them
        for (int l = 0; l < layers; ++l) p.push_back(c.layer(T)); end = c.streams(T);
        CK(hipMalloc(&step, 4096)); CK(hipMalloc(&stop, 64)); CK(hipMemsetAsync(stop, 0, 64, st)); CK(hipMalloc(&codewords, 2048)); k_codewords<<<2, 256, 0, st>>>(codewords);
        CK(hipMalloc(&given, (size_t)T * 8192 * 4));  // the streams a step starts with; never hipMemset: it goes through another queue
        reps.resize(3); for (auto& r : reps) for (int l = 0; l < layers; ++l) { Replay x; CK(hipMalloc(&x.k, (size_t)T * 2048 * 4)); CK(hipMalloc(&x.d, (size_t)T * 4096 * 4)); CK(hipMalloc(&x.g, (size_t)T * 32 * 4)); for (auto [q, n] : {std::pair{x.k, 2048}, std::pair{x.d, 4096}, std::pair{x.g, 32}}) CK(hipMemsetAsync(q, 0, (size_t)T * n * 4, st)); r.push_back(x); }
    }
    Ctx begin(uint32_t tag, int pos, int keep, const float* norm) {
        const Step s = step_of(tag, pos, keep, T); CK(hipMemcpyAsync(step, &s, sizeof s, hipMemcpyHostToDevice, st));
        sure = last; last = keep;  // how many tokens stay of the step before the last one, and of the last one
        launch(false, st, k_clear, 256, 256, (uint32_t*)c.bytes, (uint32_t)(nb / 4), c.words, (uint32_t)nw);
        launch(false, st, k_streams, 256 * T, 32, given, norm, p[0].in[0]);
        return Ctx{st, true, step, tag, codewords, stop, loads_, number_, experts_, window_, expert_window_, early_};
    }
    template <int W> void chain(Ctx& x, const std::vector<Layer>& L, int turn) {
        auto replays = [&](size_t l) { return Replays{reps[(turn + 1) % 3][l], reps[(turn + 2) % 3][l], reps[turn % 3][l], sure}; };
        auto begin_layer = [&](size_t l) {
            const Layer& w = L[l];
            launch_read<W>(x, w.hc[0], p[l].in[0], p[l].low[0], p[l].mix[0]);
            launch_gdn_early<W>(x, w.g, p[l], replays(l));
        };
        begin_layer(0);
        for (size_t l = 0; l < L.size(); ++l) {
            const Layer& w = L[l]; const bool last = l + 1 == L.size();
            launch_gdn<W>(x, w.g, w.hc[1].norm, p[l], replays(l));
            launch_moe<W>(x, w.hc[1], w.m, (last ? w : L[l + 1]).hc[0].norm, p[l], last ? end : p[l + 1].in[0], nullptr, [&] { if (!last) begin_layer(l + 1); });
        }
    }
    void pass(Ctx& x, const std::vector<Layer>& L, int turn) {
        switch (T) {
            case 1: chain<1>(x, L, turn); break;
#ifndef ONLY_ONE
            case 2: chain<2>(x, L, turn); break;
            case 3: chain<3>(x, L, turn); break;
            case 4: chain<4>(x, L, turn); break;
            case 8: chain<8>(x, L, turn); break;
#endif
        }
        number_ = x.number; experts_ = x.experts;
    }
    void finish(const Ctx& x) { CK(x.err); CK(hipStreamSynchronize(st)); uint32_t s; CK(hipMemcpy(&s, stop, 4, hipMemcpyDeviceToHost)); if (s) { printf("ERROR: %x gave up waiting\n", s); exit(1); } }
};

#if Q4R_LEAN
// The matrices on fewer bits: how far the rounded values are from the first ones, whether the words that go are in those that stay, and whether a matrix comes back to the bit. Then the same rounding for
// inputs whose mean is known: what the errors of a row add up to for that mean, next to what they add up to without it
static int layouts() {
    int bad = 0;
    struct Kind { const char* name; int rows, wide; bool halves; };
    for (const Kind& k : {Kind{"gate", 256, 32, false}, {"projections", 8192, 8, false}, {"output", 2048, 16, false}, {"shared, gate and up", 512, 8, true}, {"shared, down", 2048, 2, false}}) {
        const size_t blocks = (size_t)k.rows * k.wide * 8;
        uint8_t* const p = room<uint8_t>(blocks * 34); const Dense d{p, k.rows, k.wide, OF_READ, k.halves};
        k_noise<<<1024, 256, 0, st>>>(p, (blocks * 34 + 3) & ~(size_t)3, 0, 99 + k.wide, 1.f); k_scales<<<1024, 256, 0, st>>>(p, blocks, 34, 0, 7, 0.01f);
        const std::vector<uint8_t> first = down<uint8_t>(p, blocks * 34);
        CK(round_dense(false, st, d)); const std::vector<uint8_t> then = down<uint8_t>(p, first.size());
        CK(round_dense(false, st, d)); const std::vector<uint8_t> again = down<uint8_t>(p, first.size());
        CK(pack_dense(false, st, d, false)); const std::vector<uint8_t> tiles = down<uint8_t>(p, first.size());
        CK(pack_dense(false, st, d, true)); const std::vector<uint8_t> back = down<uint8_t>(p, first.size());
        double off = 0, most = 0; size_t wrong = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t *x = &first[b * 34], *y = &then[b * 34]; const float sx = fp16(x), sy = fp16(y); uint32_t w[8]; memcpy(w, y + 2, 32);
            for (int i = 0; i < 32; ++i) { const double e = ((double)sx * (int8_t)x[2 + i] - (double)sy * (int8_t)y[2 + i]) / sx; off += e * e; most = std::max(most, fabs(e)); }
            for (int i = 0; i < 8; i += 4) wrong += w[i + 3] != ((w[i] << 6 & 0xC0C0C0C0u) | (w[i + 1] << 4 & 0x30303030u) | (w[i + 2] << 2 & 0x0C0C0C0Cu));
        }
        off = sqrt(off / blocks / 32);
        constexpr double step = 4;  // evenly spread over a step: 0.29 of it
        const bool ok = off < 0.3 * step && most < 1.5 * step && wrong == 0 && then == again && back == then && tiles != then; bad += !ok;
        printf("6 bits, %-20s the values move by %.3f of a step of the file (%.2f at most), %zu words do not fit; rounded twice: %s; packed and back: %s %s\n", k.name, off, most, wrong, then == again ? "the same" : "OTHER VALUES", back == then ? "the same" : "OTHER VALUES", ok ? "ok" : "ERROR");
        const int n = k.wide * 256; std::vector<float> known(3 * n); double rest = 1;
        for (int j = n - 1; j >= 0; --j) {
            known[j] = ((j * 37) % 101 - 20) * 0.02f; known[n + j] = 0.1f + ((j * 53) % 97) * 0.01f; known[2 * n + j] = known[j] / known[n + j]; rest += known[j] * known[2 * n + j];
            if (j % 32 == 0) for (int i = j; i < j + 32; ++i) known[2 * n + i] = (float)(known[2 * n + i] / rest);
        }
        float* kn; CK(hipMalloc(&kn, known.size() * 4)); CK(hipMemcpy(kn, known.data(), known.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(p, first.data(), first.size(), hipMemcpyHostToDevice));
        CK(round_dense(false, st, d, kn)); const std::vector<uint8_t> told = down<uint8_t>(p, first.size());
        CK(round_dense(false, st, d, kn)); const std::vector<uint8_t> twice = down<uint8_t>(p, first.size());
        CK(round_dense(false, st, d)); const std::vector<uint8_t> plain = down<uint8_t>(p, first.size());
        auto adds_up = [&](const std::vector<uint8_t>& q) {
            double all = 0;
            for (int r = 0; r < k.rows; ++r) {
                double e = 0;
                for (int j = 0; j < n; ++j) { const size_t b = ((size_t)r * n / 32 + j / 32) * 34; e += known[j] * ((double)fp16(&q[b]) * (int8_t)q[b + 2 + j % 32] - (double)fp16(&first[b]) * (int8_t)first[b + 2 + j % 32]); }
                all += e * e;
            }
            return sqrt(all / k.rows);
        };
        const double before = adds_up(then), after = adds_up(told); const bool good = after < 0.3 * before && twice == told && plain == told; bad += !good;
        printf("        %-20s for the mean of the inputs the errors of a row add up to %.5f, and to %.5f when it is known; rounded again: %s %s\n", "", before, after, twice == told && plain == told ? "the same" : "OTHER VALUES", good ? "ok" : "ERROR");
        CK(hipFree(p)); CK(hipFree(kn));
    }
    return bad;
}
#endif
static int check() {
    int bad = 0, lines = 0, exact = 0;
#if Q4R_LEAN
    bad += layouts();
#endif
    for (int code : {CODE_IQ4_XS, CODE_IQ3_S}) for (int T : {1, 2, 3, 4, 8}) {
#ifdef ONLY_ONE
        if (T > 1) continue;
#endif
        std::vector<Layer> L{make_layer(code)}; const Layer& w = L[0]; Bench b(T, 1);
        HostLayer h{}; h.code = code; h.n_experts = 256; h.gu = code == CODE_IQ3_S ? 450560 : 557056; h.slot = 2 * h.gu + 589824;
        for (int i = 0; i < 2; ++i) { h.down_[i] = down<uint8_t>(w.hc[i].down, 256 * 8704); h.up[i] = down<uint8_t>(w.hc[i].up, 8192 * 272); h.inj[i] = down<uint8_t>(w.hc[i].inject, 4 * 8704); h.norm[i] = down<float>(w.hc[i].norm, 8192); }
        h.qkv = down<uint8_t>(w.g.qkv, 8192 * 2176); h.gate = down<uint8_t>(w.g.gate, 4096 * 2176); h.out = down<uint8_t>(w.g.out, 2048 * 4352); h.beta = down<uint16_t>(w.g.beta, 65536); h.alpha = down<uint16_t>(w.g.alpha, 65536);
        h.conv = down<float>(w.g.conv, 32768); h.dt = down<float>(w.g.dt, 32); h.a = down<float>(w.g.a, 32); h.gn = down<float>(w.g.norm, 128); h.state = down<float>(w.g.state, 524288); h.ring = down<float>(w.g.ring, RING * 8192);
        h.router = down<uint16_t>(w.m.router, 524288); h.shg = down<uint16_t>(w.m.shared_gate, 2048); h.sg = down<uint8_t>(w.m.sgate, 512 * 2176); h.su = down<uint8_t>(w.m.sup, 512 * 2176); h.sd = down<uint8_t>(w.m.sdown, 2048 * 544);
        h.experts = down<uint8_t>(w.experts, h.slot * 256); h.grid = down<uint32_t>(b.codewords, 512);
        pack(w);
        int pos = 5, keep = 0; Past kept = h; Vf behind = h.state;
        for (int s = 0; s < 4; ++s) {
            Vf R((size_t)T * 8192); uint32_t r = 77 + s; for (float& v : R) { r = r * 1664525u + 1013904223u; v = ((r >> 8) / 8388608.f - 1.f) * 1.5f; }
            if (s == 1) alike(R, 0.9f);
            CK(hipMemcpy(b.given, R.data(), R.size() * 4, hipMemcpyHostToDevice));
            Ctx x = b.begin(10 + s, pos, keep, w.hc[0].norm); b.pass(x, L, s); b.finish(x);
            const Vf mix0 = down<float>(b.p[0].mix[0].f, (size_t)T * 2048), mix1 = down<float>(b.p[0].mix[1].f, (size_t)T * 2048), end = down<float>(b.end.r, (size_t)T * 8192), rt = down<float>(b.p[0].r.y, (size_t)T * 576), ms = down<float>(b.p[0].h.s, (size_t)T * 256), shy = down<float>(b.p[0].sh.y, (size_t)T * 2048);
            const std::vector<int8_t> mx = down<int8_t>(b.p[0].h.x, (size_t)T * 4096), ox = down<int8_t>(b.p[0].y.x, (size_t)T * 4096);
            const Vf gy = down<float>(b.p[0].g.y, (size_t)T * 12288), gab = down<float>(b.p[0].g.ab, (size_t)T * 128), os = down<float>(b.p[0].y.s, (size_t)T * 128);
            if (getenv("HASH")) {  // the bits of each stage, to compare two compilers
                auto h = [](const void* p, size_t n) { uint64_t v = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) v = (v ^ ((const uint8_t*)p)[i]) * 1099511628211ull; return (unsigned long long)v; };
                const Vf lo = down<float>(b.p[0].low[0], (size_t)T * 4 * LOW_STRIDE);
                printf("hash %d T=%d step %d: streams %016llx low %016llx read %016llx q k v z %016llx alpha beta %016llx o %016llx read %016llx router %016llx experts %016llx shared %016llx end %016llx\n", code, T, s, h(down<int8_t>(b.p[0].in[0].x, (size_t)T * 8192).data(), (size_t)T * 8192), h(lo.data(), lo.size() * 4),
                       h(mix0.data(), mix0.size() * 4), h(gy.data(), gy.size() * 4), h(gab.data(), gab.size() * 4), h(ox.data(), ox.size()), h(mix1.data(), mix1.size() * 4), h(rt.data(), rt.size() * 4), h(mx.data(), mx.size()), h(shy.data(), shy.size() * 4), h(end.data(), end.size() * 4));
            }
            static_cast<Past&>(h) = kept; std::vector<Past> after{kept};
            for (int t = 0; t < T; ++t) {
                Vf q(R.begin() + t * 8192, R.begin() + (t + 1) * 8192), m; float in[4];
                read_out(q, h, 0, m, in); const double e0 = gap(&mix0[t * 2048], m.data(), 2048);
                GdnTrace gt; const Vf g = gdn(h, m, pos + t, gt); write_out(q, g, in);
                read_out(q, h, 1, m, in); const double e1 = gap(&mix1[t * 2048], m.data(), 2048);
                if (e1 > 8e-3) {
                    Vf ab(64), o(4096); for (int i = 0; i < 64; ++i) ab[i] = gab[t * 128 + i] + gab[t * 128 + 64 + i]; for (int i = 0; i < 4096; ++i) o[i] = ox[t * 4096 + i] * os[t * 128 + i / 32];
                    printf("  "); worst("q k", &gy[t * 12288], gt.y.data(), 4096); worst("v", &gy[t * 12288 + 4096], &gt.y[4096], 4096); worst("z", &gy[t * 12288 + 8192], gt.z.data(), 4096); worst("beta", ab.data(), gt.be.data(), 32); worst("alpha", &ab[32], gt.al.data(), 32); worst("o", o.data(), gt.o.data(), 4096); worst("read", &mix1[t * 2048], m.data(), 2048); printf("\n");
                }
                Vf q0 = q; Trace tr; const Vf o = moe(h, m, tr); write_out(q, o, in); const double e2 = gap(&end[t * 8192], q.data(), 8192);
                if (e2 > 8e-3) {  // which stage
                    Vf l(256), mid(512); for (int i = 0; i < 256; ++i) l[i] = rt[t * 576 + i] + rt[t * 576 + 288 + i];
                    printf("   router %.1e;", gap(l.data(), tr.router.data(), 256));
                    for (int r = 0; r < 8; ++r) { for (int i = 0; i < 512; ++i) mid[i] = mx[t * 4096 + r * 512 + i] * ms[t * 256 + r * 32 + i / 32]; printf(" expert %d (%d) %.1e", r, tr.id[r], gap(mid.data(), tr.mid[r].data(), 512)); }
                    printf("; shared %.1e\n", gap(&shy[t * 2048], tr.shared.data(), 2048));
                }
                after.push_back(h);
                // One code of an activation that falls on the other side of a tie moves everything behind it by up to 9e-3, and the history of the convolution keeps it: rare, and told apart from the exact
                // ones. Then the last of the eight experts can be another one too, when the two are as good as equal
                Vf best = tr.router; std::partial_sort(best.begin(), best.begin() + 9, best.end(), std::greater<float>());
                const bool tie = e1 > 1e-4 && best[7] - best[8] < 0.02f * (best[0] - best[8]), ok = e0 < 2e-3 && e1 < 1e-2 && e2 < (tie ? 0.1 : 1e-2); bad += !ok; ++lines; exact += e0 < 1e-5 && e1 < 1e-5 && e2 < 1e-5;
                printf("%s T=%d step %d (%d kept) token %d: read %.1e, behind the recurrence %.1e, streams %.1e (the experts add %.2f) %s%s\n", code == CODE_IQ3_S ? "IQ3_S " : "IQ4_XS", T, s, keep, t, e0, e1, e2, gap(q.data(), q0.data(), 8192), tie ? "two experts as good as equal " : "", ok ? "ok" : "ERROR");
            }
            const Vf state = down<float>(w.g.state, 524288); const double e = gap(state.data(), behind.data(), 524288); bad += e > 1e-2; printf("   the state in memory, without the last step: gap %.1e %s\n", e, e > 1e-2 ? "ERROR" : "ok");
            keep = s == 0 ? T : T / 2; behind = kept.state; kept = after[keep]; pos += keep;
        }
        for (void* q : {(void*)b.c.bytes, (void*)b.c.words, (void*)w.experts}) CK(hipFree(q));
    }
    printf("%d tokens of %d exact to 1e-5; ", exact, lines); printf(bad ? "%d ERRORS\n" : "ALL GOOD\n", bad); return bad != 0;
}
#ifndef ONLY_ONE
static int bits() {
    int bad = 0;
    for (int code : {CODE_IQ4_XS, CODE_IQ3_S}) {
        std::vector<Layer> L{make_layer(code)}; const Layer& w = L[0]; const Vf state = down<float>(w.g.state, 524288), ring = down<float>(w.g.ring, RING * 8192);
        pack(w);
        Vf R(9 * 8192); uint32_t r = 5; for (float& v : R) { r = r * 1664525u + 1013904223u; v = ((r >> 8) / 8388608.f - 1.f) * 1.5f; }
        alike(R, 0.9f);
        Vf ref[2]; int shared = 0;  // streams of the tokens, state at the end
        for (int T : {1, 2, 3, 4, 8}) {
            CK(hipMemcpy(w.g.state, state.data(), state.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(w.g.ring, ring.data(), ring.size() * 4, hipMemcpyHostToDevice));
            Bench b(T, 1); const int tokens = T == 3 ? 6 : 8; Vf out; int pos = 9, keep = 0, turn = 0;
            for (int done = 0; done <= tokens + T; done += T, ++turn) {  // the last two steps only bring the tokens of the others into the state
                const int at = std::min(done, 9 - T); CK(hipMemcpy(b.given, &R[at * 8192], (size_t)T * 32768, hipMemcpyHostToDevice));
                Ctx x = b.begin(50 + turn, pos, keep, w.hc[0].norm); b.pass(x, L, turn); b.finish(x);
                shared += 8 * T - distinct(b.p[0], T);
                if (done < tokens) { const Vf v = down<float>(b.end.r, (size_t)T * 8192); out.insert(out.end(), v.begin(), v.end()); pos += T; keep = T; } else keep = 0;
            }
            Vf end = down<float>(w.g.state, 524288);
            if (T == 1) { ref[0] = out; ref[1] = end; continue; }
            size_t a = 0, c = 0; for (size_t i = 0; i < out.size(); ++i) a += memcmp(&out[i], &ref[0][i], 4) != 0; if (T != 3) for (size_t i = 0; i < end.size(); ++i) c += memcmp(&end[i], &ref[1][i], 4) != 0;
            printf("%s %d tokens a step against 1: %zu values of the streams and %zu of the state have other bits (%d experts shared)\n", code == CODE_IQ3_S ? "IQ3_S " : "IQ4_XS", T, a, c, shared); bad += a != 0 || c != 0;
            CK(hipFree(b.c.bytes)); CK(hipFree(b.c.words));
        }
        CK(hipFree(w.experts));
    }
    printf(bad ? "%d ERRORS\n" : "ALL GOOD, the same bits\n", bad); return bad != 0;
}
#endif
struct Timing {
    int n; std::vector<Layer> L, half; uint64_t* clk; uint32_t tag = 100; int pos = 50; double experts = 0;  // experts: read per layer
    explicit Timing(int n_) : n(n_) {
        for (int l = 0; l < n; ++l) { L.push_back(make_layer(l * 2 < n ? CODE_IQ3_S : CODE_IQ4_XS)); pack(L.back()); }
        half.assign(L.begin() + n / 4, L.begin() + n / 4 + n / 2);
        CK(hipStreamSynchronize(st)); CK(hipHostMalloc(&clk, 1 << 16));
    }
    double mb(const std::vector<Layer>& L) const { double b = 0; for (const Layer& l : L) b += 2 * 2.263 + (2 * 2.228 + 26.738 + 8.913 + 3.342) * (DENSE * 4 + 2) / 34 + 0.262 + 4.194 + 1.05 + experts * (l.m.code == CODE_IQ3_S ? 1.491 : 1.704); return b; }
    double one(Bench& b, const std::vector<Layer>& L, int s, double* host) {
        k_noise<<<64, 256, 0, st>>>((uint8_t*)b.given, (size_t)b.T * 32768, 6, 5 + s, 1.f); k_alike<<<32, 256, 0, st>>>(b.given, b.T, alike_);
        Ctx x = b.begin(++tag, pos, b.T, L[0].hc[0].norm); pos += b.T;
        launch(false, st, k_stamp, 1, 32, clk); const double h0 = host_us(); b.pass(x, L, s); if (host) *host = host_us() - h0; launch(false, st, k_stamp, 1, 32, clk + 1); b.finish(x);
        return (clk[1] - clk[0]) / 100.0;
    }
    void warm(Bench& b) {  // the clocks of the card go up
        for (const double end = host_us() + 150e3; host_us() < end;) one(b, L, 0, nullptr);
        experts = 0; for (const Places& p : b.p) experts += (double)distinct(p, b.T) / n;
    }
    struct Result { double all, least, each, host; };
    Result run(Bench& b, int times) {
        std::vector<double> v, w; double host = 0;
        for (int s = 0; s < times; ++s) { v.push_back(one(b, L, s, &host)); w.push_back(one(b, half, s, nullptr)); }
        std::sort(v.begin(), v.end()); std::sort(w.begin(), w.end());
        return {v[times / 2], v[0], (v[times / 2] - w[times / 2]) / (n - n / 2), host};
    }
    double each_mb() const { return (mb(L) - mb(half)) / (n - n / 2); }
#ifdef Q4R_STAMPS
    // The life of each stage in a step launched at once, in microseconds from the start of its layer, and what the memory gives meanwhile
    void life(Bench& b) {
        const int T = b.T; uint32_t* table; const size_t most = (size_t)n * (1400 + 400 * T); CK(hipMalloc(&table, 16 + most * 64)); const uint64_t at = (uint64_t)table; const uint32_t room = (uint32_t)most; CK(hipMemcpy(b.stop + 2, &at, 8, hipMemcpyHostToDevice));
        struct Kind { int who, groups; const char* name; double kb; };
        const Kind kinds[] = {{1, 36, "read, down", 69.6}, {2, 32, "read, up", 70.7}, {5, 4, "alpha beta", 65.5}, {4, 384, "projections", 70.1}, {6, 32, "recurrence", 65.5}, {3, 64, "output", 140.3}, {1, 36, "read, down", 69.6}, {2, 32, "read, up", 70.7}, {5, 18, "router", 65.5}, {8, 32, "shared, up", 69.6},
                              {9, 8, "shared, down", 139.3}, {7, 128 * T, "experts, up", 63.}, {10, 64 * T, "experts, down", 73.7}};
        double sum[13][10] = {}, load[13] = {}, rate[64] = {}, period = 0, here[13][64] = {}, doing[13][4][64] = {}; int count = 0;  // here: groups on the card; doing: what they do, see below
        for (int s = 0; s < 6; ++s) {
            CK(hipMemsetAsync(table, 0, 16, st)); CK(hipStreamSynchronize(st)); CK(hipMemcpy(table + 1, &room, 4, hipMemcpyHostToDevice)); one(b, L, s, nullptr);
            uint32_t got; CK(hipMemcpy(&got, table, 4, hipMemcpyDeviceToHost)); std::vector<uint32_t> r(4 + (size_t)got * 16); CK(hipMemcpy(r.data(), table, r.size() * 4, hipMemcpyDeviceToHost));
            if (s == 0) continue;
            typedef std::array<double, 5> Life; std::vector<std::vector<Life>> by(32);
            for (uint32_t i = 0; i < got; ++i) { const uint32_t* q = &r[4 + (size_t)i * 16]; Life t; for (int j = 0; j < 5; ++j) t[j] = (*(const uint64_t*)(q + 4 + 2 * j) - clk[0]) / 100.0; by[q[0] >> 16].push_back(t); }
            for (auto& v : by) std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x[4] < y[4]; });
            std::vector<size_t> next(32, 0); std::vector<double> start; struct Load { double a, b, kb; }; std::vector<Load> loads; struct Stay { int k; Life t; }; std::vector<Stay> stays;
            for (int l = 0; l < n; ++l) for (int k = 0; k < 13; ++k) {
                const Kind& q = kinds[k]; auto& v = by[q.who]; if (next[q.who] + q.groups > v.size()) { printf("stamps lost\n"); exit(1); }
                double lo[5], hi[5], took = 0; for (int j = 0; j < 5; ++j) { lo[j] = 1e30; hi[j] = 0; }
                for (int g = 0; g < q.groups; ++g) { const Life& t = v[next[q.who] + g]; for (int j = 0; j < 5; ++j) { lo[j] = std::min(lo[j], t[j]); hi[j] = std::max(hi[j], t[j]); } took += t[2] - t[1]; stays.push_back({k, t}); loads.push_back({t[1], std::max(t[2], t[1] + 0.01), q.kb}); } next[q.who] += q.groups;
                if (k == 0) start.push_back(lo[3]); if (l < 2 || l + 2 >= n) continue;
                for (int j = 0; j < 5; ++j) { sum[k][2 * j] += lo[j] - start[l]; sum[k][2 * j + 1] += hi[j] - start[l]; } load[k] += took / q.groups; count += k == 0;
            }
            for (int l = 2; l + 2 < n; ++l) for (const Stay& o : stays) for (int i = 0; i < 64; ++i) {
                const double a = start[l] + 4 * i, z = std::min(a + 4, start[l + 1]); auto both = [&](double x, double y) { return std::max(0., std::min(z, y) - std::max(a, x)); };
                if (z <= a) break;
                here[o.k][i] += both(o.t[0], o.t[4]);
                // before its turn to load, loading, waiting for its inputs, working; the experts take their inputs first
                const bool first = o.k >= 11 && o.t[3] < o.t[2]; const double w = first ? o.t[2] : std::max(o.t[3], o.t[2]);
                doing[o.k][0][i] += both(o.t[0], o.t[1]); doing[o.k][1][i] += both(o.t[1], o.t[2]); doing[o.k][2][i] += both(o.t[2], w); doing[o.k][3][i] += both(w, o.t[4]);
            }
            for (int l = 2; l + 2 < n; ++l) { period += start[l + 1] - start[l]; for (const Load& o : loads) for (int i = 0; i < 64; ++i) { const double a = start[l] + 4 * i, z = std::min(a + 4, start[l + 1]), both = std::min(z, o.b) - std::max(a, o.a); if (both > 0) rate[i] += o.kb * both / (o.b - o.a); } }
        }
        period /= count;
        printf("   stage            has its place        asks for its weights has them             inputs are there     done              one load (first and last group, us from the start of the layer)\n");
        for (int k = 0; k < 13; ++k) { printf("   %-14s", kinds[k].name); for (int j = 0; j < 10; ++j) printf("%s%8.1f", j % 2 ? "" : "   ", sum[k][j] / count); printf("   %6.2f\n", load[k] / count); }
        printf("   a layer every %.1f us; GB/s read in each 4 us:", period); for (int i = 0; 4 * i < period; ++i) printf(" %.0f", rate[i] / count / std::min(4., period - 4 * i) * 1e-3 * 1e3); printf("\n");
        printf("   groups on the card in each 4 us:\n");
        auto line = [&](const char* name, auto value) { printf("   %-26s", name); for (int i = 0; 4 * i < period; ++i) printf("%5.0f", value(i) / count / std::min(4., period - 4 * i)); printf("\n"); };
        for (int k = 0; k < 13; ++k) line(kinds[k].name, [&](int i) { return here[k][i]; });
        line("all", [&](int i) { double a = 0; for (int k = 0; k < 13; ++k) a += here[k][i]; return a; });
        const char* const acts[] = {"before their turn", "loading", "waiting for inputs", "computing"};
        for (int k : {11, 12}) for (int j = 0; j < 4; ++j) line((std::string(k == 11 ? "up " : "down ") + acts[j]).c_str(), [&](int i) { return doing[k][j][i]; });
        for (int j = 0; j < 4; ++j) line((std::string("others ") + acts[j]).c_str(), [&](int i) { double a = 0; for (int k = 0; k < 11; ++k) a += doing[k][j][i]; return a; });
        const uint64_t none = 0; CK(hipMemcpy(b.stop + 2, &none, 8, hipMemcpyHostToDevice)); CK(hipFree(table));
    }
#endif
};
static int timing(int n) {
    Timing m(n);
    for (int T : {1, 2, 3, 4, 8}) {
#ifdef ONLY_ONE
        if (T > 1) continue;
#endif
        Bench b(T, n); m.warm(b);
        const Timing::Result r = m.run(b, 21);
        printf("T=%d: %7.1f us for %d layers (least %.1f), %6.1f us a layer, %4.0f GB/s; once running %6.1f us a layer, %4.0f GB/s; %.1f experts read; host %.0f us\n", T, r.all, n, r.least, r.all / n, m.mb(m.L) * 1e3 / r.all, r.each, m.each_mb() * 1e3 / r.each, m.experts, r.host);
#ifdef Q4R_STAMPS
        m.life(b);
#endif
        CK(hipFree(b.c.bytes)); CK(hipFree(b.c.words));
    }
    return 0;
}
static int scan(int n, int T) {
    Timing m(n); Bench b(T, n); m.warm(b);
    printf("T=%d, us a layer once running (and in all / %d)\n", T, n);
    const uint32_t windows[] = {16, 20, 24, 28, 32}; const int earlies[] = {0, 32, 64, 96, 128}; const uint32_t experts[] = {16, 24, 32, 40, 56};
    printf("groups of the next layer before the experts:     "); for (int e : earlies) printf(" %15d", e); printf("   (window of the experts %u)\n", EXPERT_WINDOW);
    for (uint32_t w : windows) { window_ = w; printf("window %5u:                                     ", w); for (int e : earlies) { early_ = e; const Timing::Result r = m.run(b, 11); printf("  %6.1f (%5.1f)", r.each, r.all / n); } printf("\n"); }
    for (int e : {0, 32, 64}) {
        early_ = e;
        printf("window of the experts (%3d groups before):       ", e); for (uint32_t x : experts) printf(" %15u", x); printf("\n");
        for (uint32_t w : windows) { window_ = w; printf("window %5u:                                     ", w); for (uint32_t x : experts) { expert_window_ = x; const Timing::Result r = m.run(b, 11); printf("  %6.1f (%5.1f)", r.each, r.all / n); } printf("\n"); }
    }
    return 0;
}
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    open_card();
    const std::string what = argc > 1 ? argv[1] : "check"; const int n = argc > 2 ? atoi(argv[2]) : 8;
#ifndef ONLY_ONE
    if (what == "bits") return bits();
#endif
    if (what == "scan") return scan(n, argc > 3 ? atoi(argv[3]) : 1);
    if (argc > 3) window_ = (uint32_t)atoi(argv[3]);
    if (argc > 4) early_ = atoi(argv[4]);
    if (argc > 5) expert_window_ = (uint32_t)atoi(argv[5]);
    if (argc > 6) alike_ = (float)atof(argv[6]);
    return what == "time" ? timing(n) : check();
}
