// step.cuh - the launches of a whole step (step.hpp). Included by step1.cu to step8.cu, for the form of the dense matrices that Q4R_LEAN says.
#pragma once
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <hip/hip_fp16.h>
#include "step.hpp"
#include "launches.cuh"
#include "draft.cuh"
#include "sieve.cuh"

namespace strata::q4r {
namespace {

constexpr bool FORM = Q4R_LEAN != 0;  // of the dense matrices, in this unit

// The read of the streams that layer i starts with, and the first part of its mixer; i == LAYERS: the read of the head
template <int T> void begin_layer(StepView& v, int i) {
    Ctx& c = v.c;
    const int now = c.layer;
    c.layer = i;
    if (i == LAYERS) launch_read<T>(c, v.m.head_hc, v.l.in, v.l.low, v.l.mix);
    else {
        const LayerRefs& w = v.m.layers[i];
        const Places& p = v.l.p[i];
        launch_read<T>(c, w.hc[0], p.in[0], p.low[0], p.mix[0]);
        if (w.attention) launch_qsa_early<T>(c, w.qsa, p);
        else launch_gdn_early<T>(c, w.gdn, p, {v.sure[i], v.prev[i], v.next[i], v.settled});
    }
    c.layer = now;
}
template <int T> void launch_mixer(StepView& v, int i) {
    const LayerRefs& w = v.m.layers[i];
    if (w.attention) launch_qsa<T>(v.c, w.qsa, w.hc[1].norm, v.l.p[i], v.index[i], v.l.rope, v.theta_scale, v.cells);
    else launch_gdn<T>(v.c, w.gdn, w.hc[1].norm, v.l.p[i], {v.sure[i], v.prev[i], v.next[i], v.settled});
}

// The logits, or what the copy gives for a first look at them
template <int T> void launch_look(Ctx& c, const uint8_t* head, uint32_t rows, const Sieve& s, const Mixed& in, float* high, uint32_t* best) {
    const int groups = (int)(s.coarse ? (rows + 63) / 64 : (rows + 31) / 32);
    Turn turn = c.turn(groups);
    if (s.coarse) {
        turn.window *= 2;  // these have half as much to load as the others
        c.go("head", k_sieve<T>, groups, 256, s.coarse, in, rows, high, best, turn, c.stop);
    } else c.go("head", k_head<T>, groups, 256, head, in, rows, high, best, turn, c.stop);
}
// How many times 32 rows get their exact logit at first: enough for a bar that few of the others reach
inline int rounds_of(const Draw& how, bool guess) { return how.top_k > 32 && !guess ? 4 : how.top_k > (guess ? 32 : 1) || how.last_n > 0 ? 2 : 1; }

}  // namespace

template <int T, bool LEAN> void first_half(StepView& v) {
    static_assert(LEAN == FORM);
    Ctx& c = v.c;
    c.layer = 0;
    const LayerRefs& w = v.m.layers[0];
    c.go("angles", k_rope, T, 32, c.step, c.tag, v.theta_scale, v.l.rope, c.stop);
    c.go("embedding", k_embed, 64 * T, 32, v.m.embed, v.m.vocab, v.l.tokens, w.hc[0].norm, v.l.p[0].in[0], c.stop);
    begin_layer<T>(v, 0);
    launch_mixer<T>(v, 0);
    launch_moe<T>(c, w.hc[1], w.moe, v.m.layers[1].hc[0].norm, v.l.p[0], v.l.first, v.layers == 1 ? v.m.rows_out : nullptr, [] {});
}
template <int T, bool LEAN> void layer(StepView& v, int i, const float* ngrams) {
    Ctx& c = v.c;
    const Layout& l = v.l;
    c.layer = i;
    if (i == 1) {
        c.go("n-grams, read", k_fetch, 64 * T, 32, (const uint32_t*)ngrams, l.ngram, c.stop);
        c.go("n-grams", k_small<T>, 640, 256, v.m.ple.key, 8192, v.m.ple.value, 2048, l.ngram, l.proj, 10240, c.turn(640), c.stop);
        c.go("n-gram block", k_ple<T>, 4 * T, 256, v.m.ple, l.proj, l.first.r, c.step, c.tag, v.ple_ring, l.rows, v.m.layers[1].hc[0].norm, l.p[1].in[0], c.turn(4 * T), c.stop);
        begin_layer<T>(v, 1);
    }
    const bool end = i + 1 == v.layers;
    launch_mixer<T>(v, i);
    launch_moe<T>(c, v.m.layers[i].hc[1], v.m.layers[i].moe, end ? v.m.head_hc.norm : v.m.layers[i + 1].hc[0].norm, l.p[i], end ? l.in : l.p[i + 1].in[0], end ? v.m.rows_out : nullptr,
                  [&] { if (!end || v.layers == LAYERS) begin_layer<T>(v, i + 1); });
}
template <int T, bool LEAN> void last_part(StepView& v, float* logits) {
    Ctx& c = v.c;
    const Layout& l = v.l;
    c.layer = LAYERS;
    const Sieve look = logits ? Sieve{} : v.sieve;
    float* const high = logits ? logits : v.high;
    const int parts = (int)((v.m.rows + 8191) / 8192);
    launch_look<T>(c, v.m.head, v.m.rows, look, l.mix, high, l.best);
    c.go("first", k_first<false>, T, 256, v.m.head, v.m.rows, nullptr, l.mix, look.coarse == nullptr, high, l.best, rounds_of(v.how, false), v.how, v.said, c.step, c.tag, l.bar, v.input, nullptr, nullptr, c.stop);
    c.go("others", k_rest, parts * T, 256, v.m.head, v.m.rows, look, l.mix, high, l.best, l.bar, T, v.how, v.said, c.step, v.how.top_k > 1 ? v.near : nullptr, v.found, l.counts, c.stop);
    c.go("choice", k_pick, T, 256, v.found, l.counts, parts, l.bar, v.how, c.step, l.picked, v.host, c.stop);
}
// What the attention of the drafter sees: the last cells, by blocks of 64
inline int draft_first(int cells) { return cells > DRAFT_CELLS ? (cells - DRAFT_CELLS + 63) & ~63 : 0; }
inline int draft_chunks(int cells) { return (cells - draft_first(cells) + 63) / 64; }
template <int T, bool LEAN> void draft_front(DraftView& v, bool known) {
    Ctx& c = v.c;
    const DraftW& w = v.m.draft;
    const Places& p = v.d.p;
    const int chunks = draft_chunks(v.cells);
    const uint32_t first = (uint32_t)draft_first(v.cells) >> 2;
    KvPool kv = w.kv;
    kv.from = first / kv.blocks * kv.blocks;
    c.layer = LAYERS + 1;
    c.go("streams", k_draft_streams, T, 256, w.norm_streams, v.order, v.from, v.d.in, c.stop);
    c.go("token", k_draft_token, T, 256, v.m.embed, v.m.vocab, v.tokens, w.norm_token, v.d.in, c.stop);
    c.go("start", k_draft_mix<T>, 64, 256, w.streams, w.token, v.d.in, w.hc[0].norm, p.in[0], c.turn(64, 2), c.stop);
    c.go("angles", k_rope, T, 32, c.step, c.tag, v.theta_scale, v.d.rope, c.stop);
    launch_read<T>(c, w.hc[0], p.in[0], p.low[0], p.mix[0]);
    c.go("projections", k_qsa_in<T>, 288, 256, w.qsa, p.mix[0], p.q, 0, c.turn(288), c.stop);
    if (!known) c.go("attention", k_attend, 2 * chunks, 256, kv, p.q, v.d.rope, c.step, c.tag, T, 1, first, p.a, c.turn(2 * chunks), c.stop);
    c.go("cache", k_kv_keep, 16 * T, 32, kv, p.q, v.d.rope, c.step, c.tag, c.stop);  // for the steps to come
    if (w.copy.kq) c.go("cache", k_kv_keep, 16 * T, 32, w.copy, p.q, v.d.rope, c.step, c.tag, c.stop);
}
#ifdef Q4R_DRAFT_REST
template <bool LEAN> void draft_rest(DraftView& v) {
    Ctx& c = v.c;
    const DraftW& w = v.m.draft;
    const Places& p = v.d.p;
    const int chunks = draft_chunks(v.cells);
    if (chunks <= 4) c.go("attention, end", k_attend_end<4>, 16, 256, p.q, p.a, chunks, p.y, c.stop);
    else if (chunks <= 12) c.go("attention, end", k_attend_end<12>, 16, 256, p.q, p.a, chunks, p.y, c.stop);
    else c.go("attention, end", k_attend_end<CHUNKS>, 16, 256, p.q, p.a, chunks, p.y, c.stop);
    c.go("output", k_out<1>, 64, 256, w.qsa.out, p.y, p.in[0].r, p.low[0], w.hc[1].norm, p.in[1], c.turn(64, 2), c.stop);
    launch_moe<1>(c, w.hc[1], w.moe, w.mixer.norm, p, v.d.end, nullptr, [&] { launch_read<1>(c, w.mixer, v.d.end, v.d.low, v.d.mix); });
    launch_look<1>(c, w.head, w.rows, v.sieve, v.d.mix, v.high, v.d.best);
    c.go("choice", k_first<true>, 1, 256, w.head, w.rows, w.names, v.d.mix, v.sieve.coarse == nullptr, v.high, v.d.best, rounds_of(v.how, true), v.how, v.said, c.step, c.tag, nullptr, Mixed{}, v.then, v.host, c.stop);
}
#endif

}  // namespace strata::q4r
