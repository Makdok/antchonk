// draft.hip - checks the drafter behind a step against plain host code on random weights: which tokens hold (k_accept), then its passes, from the streams of the step to the guesses.
#define Q4R_DRAFT_REST
#include "host.hpp"
#include "../step.cuh"

constexpr int ROWS = 4000, VOCAB = 6000, CELLS = 6144;
struct Gates { HyperW w; Hc h; };  // a read of the streams: the rows the decoder makes of it, and the same here
static Gates make_gates(bool inject) {
    const float a = 1.f / sqrtf(2048.f);
    const uint16_t* from[3] = {weights<uint16_t>(1, 8192, 256, 4 * a), weights<uint16_t>(1, 256, 8192, 0.2f), inject ? weights<uint16_t>(1, 8192, 4, 2 * a) : nullptr};
    const uint32_t blocks[3] = {65536, 65536, 1024}; const uint8_t* rows[3] = {}; std::vector<uint8_t> here[3]; double worst = 0;
    for (int k = 0; k < 3; ++k) {
        here[k].assign((size_t)blocks[k] * 34, 0); if (!from[k]) continue;
        uint8_t* q = room<uint8_t>((size_t)blocks[k] * 34); CK(launch(false, st, k_to_q8, 256, 256, from[k], q, blocks[k])); rows[k] = q; here[k] = down<uint8_t>(q, here[k].size());
        const auto v = down<uint16_t>(from[k], (size_t)blocks[k] * 32);
        for (size_t i = 0; i < v.size(); ++i) { const uint8_t* b = &here[k][i / 32 * 34]; const uint32_t u = (uint32_t)v[i] << 16; float f; memcpy(&f, &u, 4); worst = std::max(worst, fabs((double)f - (double)fp16(b) * (int8_t)b[2 + i % 32]) / fp16(b)); }
    }
    const bool ok = worst < 0.56; bad += !ok; printf("gates in Q8_0: %.3f of a step apart at most %s\n", worst, ok ? "ok" : "ERROR");  // half a step, and the fp16 rounding of the step itself
    const float* norm = weights<float>(2, 8192, 1, 1.f);
#if Q4R_LEAN
    each_dense(HyperW{rows[0], rows[1], rows[2], norm}, OF_READ, [](const Dense& d) { CK(round_dense(false, st, d)); }); here[0] = down<uint8_t>(rows[0], here[0].size());
#endif
    Gates g{{rows[0], rows[1], rows[2], norm}, {}}; g.h.w = g.w; g.h.down_ = here[0]; g.h.up_ = here[1]; g.h.inj = here[2]; g.h.norm = down<float>(norm, 8192); pack(g.w);
    return g;
}
struct Drafter {
    ModelRefs m{}; float theta = powf(1e7f, -2.f / 64.f); Gates g[3] = {make_gates(true), make_gates(true), make_gates(false)}; HostMoe moe_;
    Vf gs, gt, gq, gk; std::vector<uint8_t> ws, wt, wq, wk, wv, wo, table, head; std::vector<uint32_t> names; std::vector<int8_t> kq, vq; std::vector<uint16_t> ks, vs;
    Drafter() {
        const float a = 1.f / sqrtf(2048.f); DraftW& w = m.draft;
        w.norm_streams = weights<float>(2, 8192, 1, 1.f); w.norm_token = weights<float>(2, 2048, 1, 1.f); w.streams = weights(0, 2048, 2048, 2 * a, DENSE); w.token = weights(0, 2048, 2048, 2 * a, DENSE);
        w.hc[0] = g[0].w; w.hc[1] = g[1].w; w.mixer = g[2].w;
        w.qsa = {weights(0, 2048, 8192, 2 * a, DENSE), weights(0, 2048, 512, 2 * a, DENSE), weights(0, 2048, 512, 2 * a, DENSE), weights(0, 4096, 2048, a, DENSE), weights<float>(2, 256, 1, 1.f), weights<float>(2, 256, 1, 1.f)};
        gs = down<float>(w.norm_streams, 8192); gt = down<float>(w.norm_token, 2048); ws = down<uint8_t>(w.streams, 2048 * 2176); wt = down<uint8_t>(w.token, 2048 * 2176);
        wq = down<uint8_t>(w.qsa.q, 8192 * 2176); wk = down<uint8_t>(w.qsa.k, 512 * 2176); wv = down<uint8_t>(w.qsa.v, 512 * 2176); wo = down<uint8_t>(w.qsa.out, 2048 * 4352); gq = down<float>(w.qsa.q_norm, 256); gk = down<float>(w.qsa.k_norm, 256);
        MoeW& e = w.moe; e.router = weights<uint16_t>(1, 2048, 256, 3 * a); e.shared_gate = weights<uint16_t>(1, 2048, 1, a); e.sgate = weights(0, 2048, 512, 2 * a, DENSE); e.sup = weights(0, 2048, 512, 2 * a, DENSE); e.sdown = weights(0, 512, 2048, 2 * a, DENSE);
        e.code = CODE_Q4_K; e.stride = 3 * 589824; e.experts = weights(3, 2048, 512 * 3 * 256, 2 * a);
        moe_ = {down<uint8_t>(e.sgate, 512 * 2176), down<uint8_t>(e.sup, 512 * 2176), down<uint8_t>(e.sdown, 2048 * 544), down<uint8_t>(e.experts, (size_t)e.stride * 256), down<uint16_t>(e.router, 524288), down<uint16_t>(e.shared_gate, 2048), CODE_Q4_K, 589824, e.stride, {}, 256};
        pack(w.qsa); pack(w.moe);
#if Q4R_LEAN
        for (const uint8_t* p : {w.streams, w.token}) CK(pack_dense(false, st, {p, 2048, 8, OF_MIXER}, false));
#endif
        table.resize((size_t)VOCAB * 1152); { uint32_t r = 3; for (auto& v : table) { r = r * 1664525u + 1013904223u; v = r >> 24; } for (size_t b = 0; b < table.size() / 18; ++b) { const _Float16 h = (_Float16)(0.001f + (b % 97) * 1e-4f); memcpy(&table[b * 18], &h, 2); } }
        uint8_t* th; CK(hipHostMalloc(&th, table.size())); memcpy(th, table.data(), table.size()); m.embed = th; m.vocab = VOCAB;
        uint8_t* hw = room<uint8_t>((size_t)ROWS * 1680); k_noise<<<1024, 256, 0, st>>>(hw, (size_t)ROWS * 1680, 0, 77, 1.f); head = down<uint8_t>(hw, (size_t)ROWS * 1680);
        for (size_t b = 0; b < head.size() / 210; ++b) { const _Float16 h = (_Float16)(1e-4f * (1 + b % 7)); memcpy(&head[b * 210 + 208], &h, 2); } up(hw, head); w.head = hw; w.rows = ROWS;
        for (uint32_t i = 0; i < ROWS; ++i) names.push_back((i * 7919u + 13u) % VOCAB); uint32_t* nd = room<uint32_t>(ROWS); up(nd, names); w.names = nd;
        kq.resize(CELLS * 512); vq.resize(CELLS * 512); ks.resize(CELLS * 8); vs.resize(CELLS * 8); uint32_t r = 5; auto n = [&] { r = r * 1664525u + 1013904223u; return r >> 8; };
        for (auto& v : kq) v = (int8_t)(n() % 255 - 127); for (auto& v : vq) v = (int8_t)(n() % 255 - 127);
        for (auto* p : {&ks, &vs}) for (auto& v : *p) { const _Float16 f = (_Float16)(0.02f * (0.5f + (n() & 0xffff) / 65536.f)); memcpy(&v, &f, 2); }
        w.kv = {room<int8_t>(kq.size()), room<int8_t>(vq.size()), room<uint16_t>(ks.size()), room<uint16_t>(vs.size())};
    }
    void send() { const KvPool& p = m.draft.kv; up(p.kq, kq); up(p.vq, vq); up(p.ks, ks); up(p.vs, vs); }
    // ---- here ----
    Vf front(const float* R, uint32_t token, int cell, Vf& mixed, float (&inject)[4]) {  // the streams it starts from; its key and value go into the cache
        Vf x(R, R + 8192), e(2048), S(8192); rms(x.data(), gs.data(), 8192);
        for (int d = 0; d < 2048; ++d) { const uint8_t* q = &table[(size_t)token * 1152 + d / 32 * 18]; e[d] = fp16(q) * IQ4_LEVELS[q[2 + d % 16] >> (d % 32 >= 16 ? 4 : 0) & 15]; } rms(e.data(), gt.data(), 2048);
        const Vf e2 = q8_mv(wt, quant(e), 2048);
        for (int c = 0; c < 4; ++c) { const Vf h = q8_mv(ws, quant(Vf(x.begin() + c * 2048, x.begin() + (c + 1) * 2048)), 2048); for (int d = 0; d < 2048; ++d) S[c * 2048 + d] = h[d] + e2[d]; }
        read_out(S.data(), g[0].h, mixed, inject);
        const Act a = quant(mixed); Vf kk = q8_mv(wk, a, 512), vv = q8_mv(wv, a, 512);
        for (int h = 0; h < 2; ++h) {
            rms(&kk[h * 256], gk.data(), 256); turn(&kk[h * 256], (float)cell, theta); const int row = ((cell / 4) * 2 + h) * 4 + cell % 4;
            for (int kind = 0; kind < 2; ++kind) for (int b = 0; b < 4; ++b) {
                const float* f = &(kind ? vv : kk)[h * 256 + b * 64]; float top = 0; for (int i = 0; i < 64; ++i) top = std::max(top, fabsf(f[i]));
                const float sf = fp16r(top / 127.f); const _Float16 half = (_Float16)sf; memcpy(&(kind ? vs : ks)[row * 4 + b], &half, 2);
                for (int i = 0; i < 64; ++i) (kind ? vq : kq)[row * 256 + b * 64 + i] = (int8_t)std::max(-127.f, std::min(127.f, rintf(f[i] / sf)));
            }
        }
        return S;
    }
    uint32_t rest(Vf& S, const Vf& mixed, const float (&inject)[4], int cell, int first) {
        Vf q = q8_mv(wq, quant(mixed), 8192), o(4096, 0.f), mx; float in[4];
        for (int h = 0; h < 16; ++h) {
            float* f = &q[h * 512]; rms(f, gq.data(), 256); turn(f, (float)cell, theta); std::vector<double> sc; double top = -1e30, sum = 0;
            for (int c = first; c <= cell; ++c) { const int row = ((c / 4) * 2 + h / 8) * 4 + c % 4; double d = 0; for (int i = 0; i < 256; ++i) d += (double)f[i] * kq[row * 256 + i] * fp16((uint8_t*)&ks[row * 4 + i / 64]); sc.push_back(d / 16); top = std::max(top, d / 16); }
            for (double& v : sc) { v = exp(v - top); sum += v; }
            for (int c = first; c <= cell; ++c) { const int row = ((c / 4) * 2 + h / 8) * 4 + c % 4; for (int i = 0; i < 256; ++i) o[h * 256 + i] += (float)(sc[c - first] / sum * vq[row * 256 + i] * fp16((uint8_t*)&vs[row * 4 + i / 64])); }
            for (int i = 0; i < 256; ++i) o[h * 256 + i] *= sig(f[256 + i]);
        }
        write_out(S, q8_mv(wo, quant(o), 2048), inject); read_out(S.data(), g[1].h, mx, in); Trace tr; write_out(S, moe(moe_, mx, tr), in); read_out(S.data(), g[2].h, mx, in);
        const Act a = quant(mx); int best = 0; double most = -1e30;
        for (int r = 0; r < ROWS; ++r) { double s = 0; for (int b = 0; b < 8; ++b) { const uint8_t* q6 = &head[((size_t)r * 8 + b) * 210]; double t = 0; for (int j = 0; j < 256; ++j) { const int H = j / 128, gr = (j % 128) / 32, k = j % 32, code = (q6[H * 64 + (gr & 1) * 32 + k] >> (gr & 2 ? 4 : 0) & 15) | (q6[128 + H * 32 + k] >> (2 * gr) & 3) << 4;
            t += (double)(int8_t)q6[192 + j / 16] * (code - 32) * (a.q[b * 256 + j] * a.s[(b * 256 + j) / 32]); } s += t * fp16(q6 + 208); } if (s > most) { most = s; best = r; } }
        return names[best];
    }
    void compare_cache(int T, int a, double reading) {  // reading: the gap of what they come from. Above 1e-5 one of its int8 was a tie, rounded the other way: then the scales move too
        const auto k = down<int8_t>(m.draft.kv.kq, kq.size()), v = down<int8_t>(m.draft.kv.vq, vq.size()); const auto s = down<uint16_t>(m.draft.kv.ks, ks.size()), u = down<uint16_t>(m.draft.kv.vs, vs.size());
        size_t off = 0, scales = 0; int most = 0; for (size_t i = 0; i < k.size(); ++i) { const int x = abs(k[i] - kq[i]), y = abs(v[i] - vq[i]); off += (x != 0) + (y != 0); most = std::max({most, x, y}); } for (size_t i = 0; i < s.size(); ++i) scales += (abs(s[i] - ks[i]) > 1) + (abs(u[i] - vs[i]) > 1);
        const bool ok = most <= 1 && (scales == 0 || reading > 1e-5); bad += !ok; printf("   T=%d, %d kept, cache: %zu other codes, by %d at most, %zu scales %s\n", T, a + 1, off, most, scales, ok ? "ok" : "ERROR");
    }
};
struct Run {  // passes behind a step of T tokens
    int T, width; DraftPlaces d[PASSES]; uint32_t *tokens, *picked, *order; Common b; Step* passes; uint32_t *mail, *out, *said; float* high;
    Run(int t, int w) : T(t), width(w), b(t, [&](Carver& c) { c.nb = c.nw = 0; tokens = c.w(WIDEST); picked = c.w(WIDEST); order = c.w(2 * WIDEST); for (int j = 0; j < PASSES; ++j) d[j] = c.draft(j ? 1 : T, ROWS); }) {
        passes = room<Step>(PASSES); mail = room<uint32_t>(16); out = room<uint32_t>(WIDEST); said = room<uint32_t>(SAID); high = room<float>(ROWS);
    }
    void go(Drafter& h, uint32_t tag, int pos, const Vf& R, const uint32_t* tok, const uint32_t* pick, const uint32_t* guesses = nullptr) {  // tok, pick [WIDEST]
        up(b.given, R); CK(hipMemsetAsync(mail, 0xFF, 64, st));
        Ctx x = b.begin(tag, pos, 0);
        CK(hipMemcpyAsync(tokens, tok, WIDEST * 4, hipMemcpyHostToDevice, st)); CK(hipMemcpyAsync(picked, pick, WIDEST * 4, hipMemcpyHostToDevice, st)); CK(hipStreamSynchronize(st));
        Known known; for (int i = 1; i < WIDEST; ++i) known.t[i - 1] = i >= width ? 0u : guesses ? guesses[i - 1] : EMPTY;
        x.go("tri", k_accept, 1, 32, picked, tokens, T, b.step, tag, tag + 1, mail, width, known, passes, order, said, x.stop);
        for (int j = 0; j < (guesses ? 1 : width - 1); ++j) {
            DraftView v{h.m, x, d[j], j == 0 ? (const uint32_t*)b.given : d[j - 1].end.r, j == 0 ? order : nullptr, j == 0 ? order + T : mail + 4 + j, mail + 5 + j, out + j, Draw{}, said, Sieve{}, high, h.theta, pos + T + j};
            x.step = passes + j;
            with_width(j == 0 ? T : 1, [&](auto w) { draft_front<decltype(w)::value, FORM>(v, guesses != nullptr); }); if (!guesses) draft_rest<FORM>(v);
        }
        b.finish(x);
    }
    void free() { for (void* p : {(void*)b.c.bytes, (void*)b.c.words}) CK(hipFree(p)); }
};
static void check(Drafter& h, int T, int a, int width, int pos) {
    Run run(T, width); const Vf R = uniform((size_t)T * 8192, 31 * T + a, 1.5f); uint32_t tok[WIDEST] = {5, 6, 7, 8, 9, 10, 11, 12}, pick[WIDEST] = {100, 200, 300, 400, 500, 600, 700, 800};
    for (int t = 1; t < T; ++t) tok[t] = t <= a ? pick[t - 1] : t == a + 1 ? 999 : pick[t - 1];  // behind the first wrong one they look right again
    h.send(); run.go(h, 7, pos, R, tok, pick);
    const auto mail = down<uint32_t>(run.mail, 16), got = down<uint32_t>(run.out, WIDEST), order = down<uint32_t>(run.order, 2 * WIDEST); const auto steps = down<Step>(run.passes, PASSES);
    bool right = mail[0] == 8 && (int)mail[1] == pos + a + 1 && (int)mail[2] == a + 1 && (int)mail[3] == width && mail[4] == pick[a];
    for (int i = width; i < WIDEST; ++i) right = right && mail[4 + i] == 0; for (int i = 1; i < width; ++i) right = right && mail[4 + i] == got[i - 1];
    for (int i = 0; i < T; ++i) { const uint32_t row = i == 0 ? a : i - 1; right = right && order[i] == row && order[T + i] == pick[row]; }
    for (int j = 0; j < width - 1; ++j) for (int i = 0; i < WIDEST; ++i) right = right && steps[j].pos == pos + a + j && steps[j].cell[i] == (i == 0 ? pos + a + j : j == 0 && i <= a ? pos + i - 1 : -1);
    bad += !right; printf("T=%d, %d kept, then %d tokens, at %d: what is kept %s\n", T, a + 1, width, pos, right ? "ok" : "ERROR");
    Vf S, mx; float in[4]; double reading = 0; uint32_t last = pick[a];
    for (int i = 0; i < a; ++i) { h.front(&R[i * 8192], pick[i], pos + i, mx, in); reading = std::max(reading, gap(down<float>((const float*)run.d[0].p.mix[0].f + (i + 1) * 2048, 2048).data(), mx.data(), 2048)); }
    Vf from(R.begin() + a * 8192, R.begin() + (a + 1) * 8192);
    for (int j = 0; j < width - 1; ++j) {
        const int cell = pos + a + j, seen = pos + T + j, first = seen > DRAFT_CELLS ? (seen - DRAFT_CELLS + 63) / 64 * 64 : 0;
        S = h.front(from.data(), last, cell, mx, in); const double e0 = gap(down<float>(run.d[j].p.mix[0].f, 2048).data(), mx.data(), 2048); reading = std::max(reading, e0); last = h.rest(S, mx, in, cell, first);
        const Vf r = down<float>(run.d[j].end.r, 8192); const double e1 = gap(r.data(), S.data(), 8192); const bool ok = e0 < 4e-3 && e1 < 8e-3 && got[j] == last; bad += !ok;
        printf("   guess %d: read %.1e, streams %.1e, token %u instead of %u %s\n", j + 1, e0, e1, got[j], last, ok ? "ok" : "ERROR"); from = r; last = got[j];
    }
    h.compare_cache(T, a, reading); run.free();
}
static void bits(Drafter& h, int pos, int T) {  // T tokens one by one, and all at once: the same bits
    const Vf R = uniform((size_t)T * 8192, 77, 1.5f); uint32_t pick[WIDEST] = {100, 200, 300, 400, 500, 600, 700, 800}, tok[WIDEST] = {5, 100, 200, 300, 400, 500, 600, 700}; Vf ref; std::vector<int8_t> k; uint32_t word = 0;
    h.send(); for (int t = 0; t < T; ++t) { Run run(1, 2); const uint32_t a[WIDEST] = {tok[t]}, b[WIDEST] = {pick[t]}; run.go(h, 20 + t, pos + t, Vf(R.begin() + t * 8192, R.begin() + (t + 1) * 8192), a, b); ref = down<float>(run.d[0].end.r, 8192); word = down<uint32_t>(run.out, 1)[0]; run.free(); }
    k = down<int8_t>(h.m.draft.kv.kq, h.kq.size());
    h.send(); Run run(T, 2); run.go(h, 30, pos, R, tok, pick); const Vf r = down<float>(run.d[0].end.r, 8192); const auto k4 = down<int8_t>(h.m.draft.kv.kq, h.kq.size()); const uint32_t w4 = down<uint32_t>(run.out, 1)[0]; run.free();
    size_t x = 0, y = 0; for (int i = 0; i < 8192; ++i) x += memcmp(&r[i], &ref[i], 4) != 0; for (size_t i = 0; i < k.size(); ++i) y += k[i] != k4[i];
    bad += x + y + (word != w4) != 0; printf("at %d, %d tokens at once against one by one: other bits: streams %zu, cache %zu; tokens %u and %u %s\n", pos, T, x, y, word, w4, x + y + (word != w4) ? "ERROR" : "ok");
}
// The next step has its guesses already: they are in its mail, and the drafter only takes the tokens into its cache, with the same bits
static void given_ones(Drafter& h, int T, int a, int width, int pos) {
    const Vf R = uniform((size_t)T * 8192, 13 * T + a, 1.5f); uint32_t tok[WIDEST] = {5}, pick[WIDEST] = {100, 200, 300, 400, 500, 600, 700, 800}; const uint32_t guesses[WIDEST - 1] = {11, 12, 13, 14, 15, 16, 17};
    for (int t = 1; t < T; ++t) tok[t] = t <= a ? pick[t - 1] : 999;
    std::vector<int8_t> k[2]; bool right = true;
    for (int known = 0; known < 2; ++known) {
        h.send(); Run run(T, known ? width : 2); run.go(h, 7, pos, R, tok, pick, known ? guesses : nullptr); k[known] = down<int8_t>(h.m.draft.kv.kq, h.kq.size());
        const auto mail = down<uint32_t>(run.mail, 16); right = right && mail[0] == 8 && (int)mail[1] == pos + a + 1 && (int)mail[2] == a + 1 && (int)mail[3] == (known ? width : 2) && mail[4] == pick[a];
        for (int i = 1; known && i < WIDEST; ++i) right = right && mail[4 + i] == (i < width ? guesses[i - 1] : 0u); run.free();
    }
    right = right && k[0] == k[1]; bad += !right; printf("T=%d, %d kept, then %d tokens that are known, at %d: %s\n", T, a + 1, width, pos, right ? "ok" : "ERROR");
}
static void ring(Drafter& h, int pos) {  // the cache as a ring, with a copy of all the cells: the same bits as the whole one
    constexpr int BLOCKS = 532; const Vf R = uniform(4 * 8192, 78, 1.5f); const uint32_t pick[WIDEST] = {100, 200, 300, 400}, tok[WIDEST] = {5, 100, 200, 300}; const KvPool whole = h.m.draft.kv;
    auto all = [&](const KvPool& p) { auto a = down<int8_t>(p.kq, h.kq.size()), b = down<int8_t>(p.vq, h.vq.size()); a.insert(a.end(), b.begin(), b.end()); for (const uint16_t* s : {p.ks, p.vs}) { const auto c = down<int8_t>((const int8_t*)s, h.ks.size() * 2); a.insert(a.end(), c.begin(), c.end()); } return a; };
    h.send(); Run one(4, 4); one.go(h, 40, pos, R, tok, pick); const Vf r = down<float>(one.d[2].end.r, 8192); const auto w = down<uint32_t>(one.out, 3); const auto kept = all(whole); one.free();
    h.send(); const KvPool copy = {room<int8_t>(h.kq.size()), room<int8_t>(h.vq.size()), room<uint16_t>(h.ks.size()), room<uint16_t>(h.vs.size())}; h.m.draft.kv = copy; h.send();
    KvPool turn_ = {room<int8_t>(BLOCKS * 2048), room<int8_t>(BLOCKS * 2048), room<uint16_t>(BLOCKS * 32), room<uint16_t>(BLOCKS * 32), 0, BLOCKS}; std::vector<int8_t> kq(BLOCKS * 2048), vq(BLOCKS * 2048); std::vector<uint16_t> ks(BLOCKS * 32), vs(BLOCKS * 32);
    for (int b = std::max(0, pos / 4 - BLOCKS + 1); b <= pos / 4; ++b) { const int at = b % BLOCKS; memcpy(&kq[at * 2048], &h.kq[b * 2048], 2048); memcpy(&vq[at * 2048], &h.vq[b * 2048], 2048); memcpy(&ks[at * 32], &h.ks[b * 32], 64); memcpy(&vs[at * 32], &h.vs[b * 32], 64); }
    up(turn_.kq, kq); up(turn_.vq, vq); up(turn_.ks, ks); up(turn_.vs, vs); h.m.draft.kv = turn_; h.m.draft.copy = copy;
    Run two(4, 4); two.go(h, 50, pos, R, tok, pick); const Vf r2 = down<float>(two.d[2].end.r, 8192); const auto w2 = down<uint32_t>(two.out, 3); two.free(); h.m.draft.kv = whole; h.m.draft.copy = KvPool{};
    size_t x = 0, y = 0; for (int i = 0; i < 8192; ++i) x += memcmp(&r[i], &r2[i], 4) != 0; const auto kept2 = all(copy); for (size_t i = 0; i < kept.size(); ++i) y += kept[i] != kept2[i];
    const bool ok = x + y == 0 && w == w2; bad += !ok; printf("at %d, a ring of %d blocks against the whole cache: other bits: streams %zu, copy %zu; tokens %u %u %u and %u %u %u %s\n", pos, BLOCKS, x, y, w[0], w[1], w[2], w2[0], w2[1], w2[2], ok ? "ok" : "ERROR");
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    open_card();
    Drafter h;
    for (int at : {0, 2100}) for (int T : {4, 8}) bits(h, at, T);
    given_ones(h, 1, 0, 8, 200); given_ones(h, 4, 2, 8, 2100); given_ones(h, 8, 7, 8, 2117); given_ones(h, 8, 3, 4, 90);
    for (int at : {0, 2126, 4254, 5000}) ring(h, at);
    const int at[4][4] = {{0}, {63, 190}, {2045, 2047, 5}, {2110, 5000, 126, 127}};
    for (int T = 1; T <= 4; ++T) for (int a = 0; a < T; ++a) check(h, T, a, 2 + (T + a) % 3, at[T - 1][a]);
    check(h, 8, 0, 4, 2111); check(h, 8, 4, 3, 125); check(h, 8, 7, 4, 2042);
    printf(bad ? "%d ERRORS\n" : "ALL GOOD\n", bad); return bad != 0;
}
