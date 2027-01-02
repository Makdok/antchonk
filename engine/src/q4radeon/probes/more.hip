// more.hip - checks the kernels of an attention layer, of the n-gram block, of the embedding and of the head against plain host code on random weights, 1 to 4 tokens per step, and 8.
#include "host.hpp"

struct Att {  // an attention layer, its pool and its index, here and on the card
    int cells; float theta; Hc hc, hn; QsaW w; std::vector<uint8_t> wq, wk, wv, wo; std::vector<uint16_t> wi, wj; Vf gq, gk, gi, gj;
    std::vector<int8_t> kq, vq; std::vector<uint16_t> ks, vs; Vf pk, ring; QsaState s;
    explicit Att(int c) : cells(c), theta(powf(1e7f, -2.f / 64.f)), hc(make_hc()), hn(make_hc()) {
        const float a = 1.f / sqrtf(2048.f);
        w = {weights(0, 2048, 8192, 2 * a, DENSE), weights(0, 2048, 512, 2 * a, DENSE), weights(0, 2048, 512, 2 * a, DENSE), weights(0, 4096, 2048, a, DENSE), weights<float>(2, 256, 1, 1.f), weights<float>(2, 256, 1, 1.f),
             weights<uint16_t>(1, 2048, 512, a), weights<uint16_t>(1, 2048, 128, a), weights<float>(2, 128, 1, 1.f), weights<float>(2, 128, 1, 1.f)};
        wq = down<uint8_t>(w.q, 8192 * 2176); wk = down<uint8_t>(w.k, 512 * 2176); wv = down<uint8_t>(w.v, 512 * 2176); wo = down<uint8_t>(w.out, 2048 * 4352); pack(w);
        wi = down<uint16_t>(w.idx_k, 128 * 2048); wj = down<uint16_t>(w.idx_q, 512 * 2048); gq = down<float>(w.q_norm, 256); gk = down<float>(w.k_norm, 256); gi = down<float>(w.idx_k_norm, 128); gj = down<float>(w.idx_q_norm, 128);
        kq.resize(cells * 512); vq.resize(cells * 512); ks.resize(cells * 8); vs.resize(cells * 8);
        uint32_t r = 5; auto n = [&] { r = r * 1664525u + 1013904223u; return r >> 8; }; for (auto& v : kq) v = (int8_t)(n() % 255 - 127); for (auto& v : vq) v = (int8_t)(n() % 255 - 127);
        for (auto* p : {&ks, &vs}) for (auto& v : *p) { const _Float16 f = (_Float16)(0.02f * (0.5f + (n() & 0xffff) / 65536.f)); memcpy(&v, &f, 2); }
        pk = uniform((cells / 4 + 2) * 128, 55, 1.f); ring.assign(RING * 128, 0.f);
        s = {{room<int8_t>(kq.size()), room<int8_t>(vq.size()), room<uint16_t>(ks.size()), room<uint16_t>(vs.size())}, room<float>(RING * 128), room<float>(pk.size())};
        send();
    }
    void send() { up(s.kv.kq, kq); up(s.kv.vq, vq); up(s.kv.ks, ks); up(s.kv.vs, vs); up(s.pooled, pk); up(s.ring, ring); }
};
struct AttRun {  // steps of T tokens
    int T; Places p; uint32_t* rope; Common b;
    AttRun(int t, int cells) : T(t), b(t, [&](Carver& c) { c.nb = c.nw = 0; p = c.layer(T, true, cells); rope = c.w((size_t)T * 64); }) {}
    Vf step(Att& a, uint32_t tag, int pos, const float* R) {
        CK(hipStreamSynchronize(st)); CK(hipMemcpy(b.given, R, (size_t)T * 32768, hipMemcpyHostToDevice));
        Ctx x = b.begin(tag, pos, 0);
        launch(true, st, k_rope, T, 32, b.step, x.tag, a.theta, rope, b.stop);
        launch(false, st, k_streams, 256 * T, 32, b.given, a.hc.w.norm, p.in[0]);
        with_width(T, [&](auto I) { constexpr int W = decltype(I)::value; launch_read<W>(x, a.hc.w, p.in[0], p.low[0], p.mix[0]); launch_qsa_early<W>(x, a.w, p); launch_qsa<W>(x, a.w, a.hn.w.norm, p, a.s, rope, a.theta, pos + T); });
        b.finish(x);
        return down<float>(p.in[1].r, (size_t)T * 8192);
    }
    void free() { CK(hipFree(b.c.bytes)); CK(hipFree(b.c.words)); }
};
static void check_attention(int T, int start) {
    Att a(8192); const float theta = a.theta; AttRun run(T, start + 3 * T); int pos = start;
    for (int k = 0; k < 3; ++k) {
        const Vf R = uniform((size_t)T * 8192, 91 + k, 1.5f), out = run.step(a, 10 + k, pos, R.data()), pooled = down<float>(a.s.pooled, a.pk.size()), mixed = down<float>(run.p.mix[0].f, (size_t)T * 2048);
        const auto kd = down<int8_t>(a.s.kv.kq, a.kq.size()), vd = down<int8_t>(a.s.kv.vq, a.vq.size()); const auto sd = down<uint16_t>(a.s.kv.ks, a.ks.size()), ud = down<uint16_t>(a.s.kv.vs, a.vs.size());
        const bool far = pos + T > MOST_CELLS; std::vector<uint32_t> ids; if (far) ids = down<uint32_t>(run.p.ids, (size_t)T * SLOTS);
        auto kept_kq = a.kq, kept_vq = a.vq; auto kept_ks = a.ks, kept_vs = a.vs; Vf kept_ring = a.ring, kept_pk = a.pk; const int keep = k == 0 ? T : (T + 1) / 2;
        for (int t = 0; t < T; ++t) {
            Vf m; float in[4]; read_out(&R[t * 8192], a.hc, m, in);
            say("  the streams read", T, k, t, gap(&mixed[t * 2048], m.data(), 2048), 4e-3);
            std::copy_n(&mixed[t * 2048], 2048, m.begin());  // what follows has to match the kernels' own input: one code on the other side of a tie moves it by 1e-3, and the choice of the cells with it
            const Act xq = quant(m); Vf q = q8_mv(a.wq, xq, 8192), kk = q8_mv(a.wk, xq, 512), vv = q8_mv(a.wv, xq, 512), o(4096, 0.f);
            const int cell = pos + t, n_kv = cell + 1;
            for (int h = 0; h < 2; ++h) {
                rms(&kk[h * 256], a.gk.data(), 256); turn(&kk[h * 256], (float)cell, theta);
                const int row = ((cell / 4) * 2 + h) * 4 + cell % 4;
                for (int kind = 0; kind < 2; ++kind) for (int g = 0; g < 4; ++g) {
                    const float* f = &(kind ? vv : kk)[h * 256 + g * 64]; float top = 0; for (int i = 0; i < 64; ++i) top = std::max(top, fabsf(f[i]));
                    const float sf = fp16r(top / 127.f); const _Float16 half = (_Float16)sf; memcpy(&(kind ? a.vs : a.ks)[row * 4 + g], &half, 2);
                    for (int i = 0; i < 64; ++i) (kind ? a.vq : a.kq)[row * 256 + g * 64 + i] = (int8_t)std::max(-127.f, std::min(127.f, rintf(f[i] / sf)));
                }
            }
            Vf raw = bf_mv(a.wi, m, 128); for (float& v : raw) v = fp16r(v);
            std::copy(raw.begin(), raw.end(), a.ring.begin() + (cell & (RING - 1)) * 128);
            if (cell % 4 == 3) {
                Vf mean(128, 0.f); for (int j = 0; j < 4; ++j) for (int i = 0; i < 128; ++i) mean[i] += 0.25f * a.ring[((cell - 3 + j) & (RING - 1)) * 128 + i];
                rms(mean.data(), a.gi.data(), 128); turn(mean.data(), (float)(cell - 3), theta);
                say("  block of the index", T, k, t, gap(&pooled[(cell / 4) * 128], mean.data(), 128), 4e-3); std::copy_n(&pooled[(cell / 4) * 128], 128, a.pk.begin() + (cell / 4) * 128);
            }
            std::vector<std::pair<int, int>> sel;  // blocks, and how many cells of each
            if (n_kv <= MOST_CELLS) for (int c = 0; c < n_kv; c += 4) sel.push_back({c / 4, std::min(4, n_kv - c)});
            else {
                Vf qi = bf_mv(a.wj, m, 512); for (int h = 0; h < 4; ++h) { rms(&qi[h * 128], a.gj.data(), 128); turn(&qi[h * 128], (float)cell, theta); }
                const int nb = n_kv / 4, tail = n_kv % 4; std::vector<double> sc(nb); std::vector<int> id(nb);
                for (int c = 0; c < nb; ++c) { id[c] = c; for (int h = 0; h < 4; ++h) { double d = 0; for (int i = 0; i < 128; ++i) d += (double)qi[h * 128 + i] * a.pk[c * 128 + i]; sc[c] += std::max(0., d); } }
                std::stable_sort(id.begin(), id.end(), [&](int x, int y) { return sc[x] > sc[y]; });
                std::vector<int> whole(id.begin(), id.begin() + 512); std::sort(whole.begin(), whole.end());
                for (int c : whole) sel.push_back({c, 4}); sel.push_back({id[512], 3 - tail}); sel.push_back({tail ? nb : 0, tail});
                // The card's own list: the same blocks, in order, except where two scores differ in their last bits. beyond: by how much its choice is not that of the scores here. At cell 6,000 the last bit
                // of an angle in fp32 moves a score by 4e-5 of the largest one, 1e-4 at most.
                const uint32_t* const got = &ids[t * SLOTS]; const uint32_t cut = got[512] & 0xFFFFFF; std::vector<char> in(nb, 0); int off = 0; double beyond = 0;
                for (int i = 0; i < 514; ++i) {
                    const uint32_t b = got[i] & 0xFFFFFF, n = got[i] >> 24;
                    off += n != (uint32_t)sel[i].second || (i == 513 ? b != (uint32_t)sel[i].first : b >= (uint32_t)nb || in[b] || (i % 512 && b <= (got[i - 1] & 0xFFFFFF)));
                    if (i < 513 && b < (uint32_t)nb) in[b] = 1;
                }
                if (!off) for (int c = 0; c < nb; ++c) if (c != (int)cut) beyond = std::max(beyond, in[c] ? sc[cut] - sc[c] : sc[c] - sc[cut]);
                const bool wrong = off || beyond > 1e-4 * sc[id[0]];
                printf("%-28s T=%d step %d token %d: %d cells, %d not in their place, %.1e between two that changed places %s\n", "  choice of the cells", T, k, t, n_kv, off, beyond / sc[id[0]], wrong ? "ERROR" : "ok"); bad += wrong;
                if (!wrong) for (int i = 0; i < 513; ++i) sel[i].first = (int)(got[i] & 0xFFFFFF);
            }
            for (int h = 0; h < 16; ++h) {
                float* f = &q[h * 512]; rms(f, a.gq.data(), 256); turn(f, (float)cell, theta);
                std::vector<double> sc; std::vector<int> rows; double top = -1e30, sum = 0;
                for (auto [b, n] : sel) for (int c = b * 4; c < b * 4 + n; ++c) { const int row = ((c / 4) * 2 + h / 8) * 4 + c % 4; double d = 0; for (int i = 0; i < 256; ++i) d += (double)f[i] * a.kq[row * 256 + i] * fp16((uint8_t*)&a.ks[row * 4 + i / 64]); sc.push_back(d / 16); rows.push_back(row); top = std::max(top, d / 16); }
                for (double& v : sc) { v = exp(v - top); sum += v; }
                for (size_t c = 0; c < sc.size(); ++c) for (int i = 0; i < 256; ++i) o[h * 256 + i] += (float)(sc[c] / sum * a.vq[rows[c] * 256 + i] * fp16((uint8_t*)&a.vs[rows[c] * 4 + i / 64]));
                for (int i = 0; i < 256; ++i) o[h * 256 + i] *= sig(f[256 + i]);
            }
            const Vf y = q8_mv(a.wo, quant(o), 2048); Vf e(R.begin() + t * 8192, R.begin() + (t + 1) * 8192);
            for (int c = 0; c < 4; ++c) for (int d = 0; d < 2048; ++d) e[c * 2048 + d] += y[d] * 2.f * sig(in[c] / 4.f);
            say("attention", T, k, t, gap(&out[t * 8192], e.data(), 8192), 4e-3);
            if (t + 1 == keep) { kept_kq = a.kq; kept_vq = a.vq; kept_ks = a.ks; kept_vs = a.vs; kept_ring = a.ring; kept_pk = a.pk; }
        }
        size_t off = 0, most = 0; for (size_t i = 0; i < a.kq.size(); ++i) { const int x = abs(kd[i] - a.kq[i]), c = abs(vd[i] - a.vq[i]); off += (x != 0) + (c != 0); most = std::max<size_t>(most, std::max(x, c)); }
        if (off) printf("   cache: %zu other codes of %zu, by %zu at most\n", off, 2 * a.kq.size(), most);
        bad += most > 1;
        // the rejected cells stay in the cache of the card as they do here
        a.ring = kept_ring; pos += keep;
    }
    run.free();
}
// The same tokens by steps of 1 and of several: the same bits everywhere
static void same_bits(int start) {
    Att a(8192); const Vf R = uniform(8 * 8192, 17, 1.5f); Vf ref, ref_pk; std::vector<int8_t> ref_k, ref_v;
    for (int T : {1, 2, 3, 4, 8}) {
        a.send(); AttRun run(T, start + 8); Vf out; const int tokens = T == 3 ? 6 : 8;
        for (int t = 0; t < tokens; t += T) { const Vf v = run.step(a, 60 + t, start + t, &R[t * 8192]); out.insert(out.end(), v.begin(), v.end()); }
        const auto k = down<int8_t>(a.s.kv.kq, a.kq.size()), v = down<int8_t>(a.s.kv.vq, a.vq.size()); const Vf pk = down<float>(a.s.pooled, a.pk.size());
        if (T == 1) { ref = out; ref_k = k; ref_v = v; ref_pk = pk; }
        size_t x = 0, y = 0, z = 0; for (size_t i = 0; i < out.size(); ++i) x += memcmp(&out[i], &ref[i], 4) != 0;
        if (T != 3) { for (size_t i = 0; i < k.size(); ++i) y += (k[i] != ref_k[i]) + (v[i] != ref_v[i]); for (size_t i = 0; i < pk.size(); ++i) z += memcmp(&pk[i], &ref_pk[i], 4) != 0; }
        if (T > 1) printf("attention from %d, %d tokens a step against 1: other bits: streams %zu, cache %zu, index %zu %s\n", start, T, x, y, z, x + y + z ? "ERROR" : "ok");
        bad += x + y + z != 0; run.free();
    }
}
// The streams of a step, those of the last token first, 40 us between two: whoever looks back at a token of its own step has to wait for it
__global__ void __launch_bounds__(256) k_backwards(const float* from, uint32_t* to, int T) {
#if Q4R_CARD
    const uint32_t i = blockIdx.x * 256 + threadIdx.x;
    const uint64_t start = clock100();
    while (clock100() - start < (uint64_t)(T - 1 - i / 8192) * 4000) __builtin_amdgcn_s_sleep(1);
    putf(to + i, from[i]);
#endif
}
static void check_ple(int T) {
    const float a = 1.f / sqrtf(2048.f); Hc hc = make_hc();
    PleW w{weights<uint16_t>(1, 2048, 8192, 3 * a), weights<uint16_t>(1, 2048, 2048, 3 * a), weights<float>(2, 8192, 1, 1.f), weights<float>(2, 8192, 1, 1.f), weights<float>(2, 8192, 1, 1.f), nullptr};
    std::vector<uint16_t> cw(32768); { const Vf f = uniform(32768, 3, 0.5f); for (size_t i = 0; i < f.size(); ++i) { const _Float16 h = (_Float16)f[i]; memcpy(&cw[i], &h, 2); } } uint16_t* cd = room<uint16_t>(32768); up(cd, cw); w.conv = cd;
    const auto wk = down<uint16_t>(w.key, 2048 * 8192), wv = down<uint16_t>(w.value, 2048 * 2048); const Vf gk = down<float>(w.norm_key, 8192), gq = down<float>(w.norm_query, 8192), gc = down<float>(w.norm_conv, 8192);
    constexpr int AT = PLE_RING - 1; Vf hist = uniform(PLE_RING * 8192, 8, 1.f); float* ring = room<float>(hist.size()); up(ring, hist);
    uint32_t* host; CK(hipHostMalloc(&host, (size_t)T * 8192));
    Streams from, next; uint32_t *f, *proj, *rows;
    Common b(T, [&](Carver& c) { c.nb = c.nw = 0; from = c.streams(T); next = c.streams(T); f = c.w((size_t)T * 2048); proj = c.w((size_t)T * 20480); rows = c.w((size_t)T * 8192); });
    int pos = 30;
    for (int k = 0; k < 2; ++k) {
        const Vf R = uniform((size_t)T * 8192, 191 + k, 1.5f), e = uniform((size_t)T * 2048, 7 + k, 1.f); up(b.given, R);
        for (int i = 0; i < T * 2048; ++i) host[i] = EMPTY;
        Ctx x = b.begin(20 + k, pos, 0);
        launch(false, st, k_backwards, 32 * T, 256, b.given, from.r, T);
        launch(true, st, k_fetch, 64 * T, 32, host, f, b.stop);
        with_width(T, [&](auto I) { constexpr int W = decltype(I)::value; launch(true, st, k_small<W>, 640, 256, w.key, 8192, w.value, 2048, f, proj, 10240, x.turn(640), b.stop);
                                    launch(true, st, k_ple<W>, 4 * W, 256, w, proj, from.r, b.step, x.tag, ring, rows, hc.w.norm, next, x.turn(4 * W), b.stop); });
        if (k > 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        memcpy(host, e.data(), e.size() * 4);
        b.finish(x);
        const Vf out = down<float>(next.r, (size_t)T * 8192), rd = down<float>(ring, hist.size());
        for (int t = 0; t < T; ++t) {
            const Vf em(e.begin() + t * 2048, e.begin() + (t + 1) * 2048); Vf key = bf_mv(wk, em, 8192), val = bf_mv(wv, em, 2048), o(8192);
            for (int c = 0; c < 4; ++c) {
                Vf q(R.begin() + t * 8192 + c * 2048, R.begin() + t * 8192 + (c + 1) * 2048), g(2048);
                rms(&key[c * 2048], &gk[c * 2048], 2048); rms(q.data(), &gq[c * 2048], 2048); double s = 0; for (int d = 0; d < 2048; ++d) s += (double)key[c * 2048 + d] * q[d]; s /= sqrt(2048.);
                const float gate = sig((s > 0 ? 1.f : s < 0 ? -1.f : 0.f) * sqrtf(std::max((float)fabs(s), 1e-6f))); for (int d = 0; d < 2048; ++d) g[d] = val[d] * gate;
                Vf n = g; rms(n.data(), &gc[c * 2048], 2048);
                for (int d = 0; d < 2048; ++d) {
                    const int i = c * 2048 + d, p = pos + t; float y = n[d] * fp16((uint8_t*)&cw[i * 4 + 3]); for (int j = 0; j < 3; ++j) y += hist[((p - 9 + 3 * j) & AT) * 8192 + i] * fp16((uint8_t*)&cw[i * 4 + j]);
                    o[i] = R[t * 8192 + i] + (g[d] + y * sig(y)); hist[(p & AT) * 8192 + i] = n[d];
                }
            }
            say("n-gram block", T, k, t, gap(&out[t * 8192], o.data(), 8192), 1e-4);
            say("  its history", T, k, t, gap(&rd[((pos + t) & AT) * 8192], &hist[((pos + t) & AT) * 8192], 8192), 1e-4);
        }
        pos += T;
    }
    CK(hipHostFree(host));
}
static void check_ends(int T) {
    const int vocab = 4000, rowsup = 4000; Hc hc = make_hc();
    // embedding
    std::vector<uint8_t> tab((size_t)vocab * 1152); { uint32_t r = 3; for (auto& v : tab) { r = r * 1664525u + 1013904223u; v = r >> 24; } for (size_t b = 0; b < tab.size() / 18; ++b) { const _Float16 h = (_Float16)(0.001f + (b % 97) * 1e-4f); memcpy(&tab[b * 18], &h, 2); } }
    uint8_t* th; CK(hipHostMalloc(&th, tab.size())); memcpy(th, tab.data(), tab.size());
    // head
    uint8_t* hw; const size_t hb = (size_t)rowsup * 1680; CK(hipMalloc(&hw, hb)); k_noise<<<1024, 256, 0, st>>>(hw, hb, 0, 77, 1.f);
    std::vector<uint8_t> hh = down<uint8_t>(hw, hb); for (size_t b = 0; b < hb / 210; ++b) { const _Float16 h = (_Float16)(1e-4f * (1 + b % 7)); memcpy(&hh[b * 210 + 208], &h, 2); } CK(hipMemcpy(hw, hh.data(), hb, hipMemcpyHostToDevice));
    Streams next; Places p; uint32_t *tok, *best, *low; Mixed mix; const int groups = (rowsup + 31) / 32;
    Common b(T, [&](Carver& c) { c.nb = c.nw = 0; next = c.streams(T); tok = c.w(T); best = c.w((size_t)T * groups * 2); low = c.w((size_t)T * 4 * LOW_STRIDE); mix = {c.b((size_t)T * 2048), c.w((size_t)T * 64), c.w((size_t)T * 2048)}; });
    float* logits = room<float>((size_t)T * rowsup); uint32_t ids[WIDEST] = {3999, 0, 17, 1234, 1, 2048, 777, 3000};
    Ctx x = b.begin(40, 0, 0); CK(hipMemcpyAsync(tok, ids, 4 * T, hipMemcpyHostToDevice, st));
    launch(false, st, k_embed, 64 * T, 32, th, vocab, tok, hc.w.norm, next, b.stop);
    with_width(T, [&](auto I) { constexpr int W = decltype(I)::value; launch_read<W>(x, HyperW{hc.w.down, hc.w.up, nullptr, hc.w.norm}, next, low, mix);
                                launch(true, st, k_head<W>, groups, 256, hw, mix, rowsup, logits, best, x.turn(groups), b.stop); });
    b.finish(x);
    const Vf R = down<float>(next.r, (size_t)T * 8192), lg = down<float>(logits, (size_t)T * rowsup); const auto tops = down<uint32_t>(best, (size_t)T * groups * 2);
    for (int t = 0; t < T; ++t) {
        Vf e(8192), m; float in[4]; for (int d = 0; d < 8192; ++d) { const uint8_t* q = &tab[(size_t)ids[t] * 1152 + (d & 2047) / 32 * 18]; e[d] = fp16(q) * IQ4_LEVELS[q[2 + d % 16] >> (d % 32 >= 16 ? 4 : 0) & 15]; }
        say("embedding", T, 0, t, gap(&R[t * 8192], e.data(), 8192), 1e-7);
        read_out(e.data(), hc, m, in); const Act a = quant(m); Vf l(rowsup); int best_row = 0;
        for (int r = 0; r < rowsup; ++r) { double s = 0; for (int i = 0; i < 2048; ++i) { const uint8_t* q = &hh[((size_t)r * 8 + i / 256) * 210]; const int j = i % 256, H = j / 128, g = (j % 128) / 32, k = j % 32;
            const int code = (q[H * 64 + (g & 1) * 32 + k] >> (g & 2 ? 4 : 0) & 15) | (q[128 + H * 32 + k] >> (2 * g) & 3) << 4; s += (double)fp16(q + 208) * (int8_t)q[192 + j / 16] * (code - 32) * (a.q[i] * a.s[i / 32]); } l[r] = (float)s; if (l[r] > l[best_row]) best_row = r; }
        say("head", T, 0, t, gap(&lg[t * rowsup], l.data(), rowsup), 1e-3); if ((int)tops[(t * groups + best_row / 32) * 2 + 1] != best_row) { ++bad; printf("   ERROR: the best of its group is %u instead of %d\n", tops[(t * groups + best_row / 32) * 2 + 1], best_row); }
    }
    CK(hipHostFree(th));
}
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    open_card();
    const std::string what = argc > 1 ? argv[1] : "all";
    if (what == "all" || what == "ends") for (int T : {1, 2, 3, 4, 8}) { check_ends(T); check_ple(T); }
    if (what == "all" || what == "near") for (auto [T, at] : {std::pair{1, 126}, {2, 2040}, {3, 128}, {4, 701}, {8, 0}, {8, 2021}}) check_attention(T, at);
    if (what == "all" || what == "far") for (auto [T, at] : {std::pair{1, 2050}, {2, 2049}, {3, 5001}, {4, 7003}, {8, 2045}, {8, 6002}}) check_attention(T, at);
    if (what == "all" || what == "bits") for (int at : {0, 1, 190, 2049, 6000}) same_bits(at);
    printf(bad ? "%d ERRORS\n" : "ALL GOOD\n", bad); return bad != 0;
}
