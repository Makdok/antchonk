// launches.cuh - the kernels of a layer, in the order they are launched.
#pragma once
#include "moe.cuh"
#include "gdn.cuh"
#include "qsa.cuh"
#include "ends.cuh"
#if defined(STRATA_USE_HIP)

namespace strata::q4r {
namespace {

// A read of the streams: from what the last writer handed over in `in` to what the next block reads
template <int T>
inline void launch_read(Ctx& c, const HyperW& hc, const Streams& in, uint32_t* low, const Mixed& out) {
    c.go("read, down", k_hyper_down<T>, hc.inject ? 36 : 32, 256, hc, in, low, c.turn(hc.inject ? 36 : 32), c.stop);
    c.go("read, up", k_hyper_up<T>, 32, 256, hc, in.r, low, out, c.turn(32), c.stop);
}
// A mixer comes in two parts. The first one is launched before the experts of the layer before, which it waits for, and keeps its places on the card meanwhile: few groups, or the experts find no room.
// Where no kernel may wait for a later one (may_run_ahead) it comes behind them, and what is in the first part only to have its places early is in the second one.
// The recurrent mixer: from p.mix[0] to p.in[1].
template <int T>
inline void launch_recurrence(Ctx& c, const GdnW& w, const Places& p, const Replays& r) {
    c.go("recurrence", k_gdn_step<T>, 32, 256, w, p.g, r, c.step, c.tag, p.y, T <= NEAR_STEP ? Turn{} : c.turn(32), c.stop);
}
template <int T>
inline void launch_gdn_early(Ctx& c, const GdnW& w, const Places& p, const Replays& r) {
    c.go("alpha beta", k_small<T>, 4, 256, w.beta, 32, w.alpha, 32, p.mix[0].f, p.g.ab, 64, c.turn(4), c.stop);
    if (!c.ahead) return;
    launch_recurrence<T>(c, w, p, r);
    if (c.early > 0) c.go("projections", k_gdn_in<T>, c.early, 256, w, p.mix[0], c.step, c.tag, p.g, 0, c.turn(c.early), c.stop);
}
template <int T>
inline void launch_gdn(Ctx& c, const GdnW& w, const float* next_norm, const Places& p, const Replays& r) {
    const int early = c.ahead ? c.early : 0;
    c.go("projections", k_gdn_in<T>, 384 - early, 256, w, p.mix[0], c.step, c.tag, p.g, early, c.turn(384 - early), c.stop);
    if (!c.ahead) launch_recurrence<T>(c, w, p, r);
    c.go("output", k_out<T>, 64, 256, w.out, p.y, p.in[0].r, p.low[0], next_norm, p.in[1], c.turn(64, 2), c.stop);
}
// The attention, the same way. `cells`: how many there are after the step; up to MOST_CELLS of them, each token sees all those before it. rope: [T][64], k_rope's output.
template <int T>
inline void launch_qsa_early(Ctx& c, const QsaW& w, const Places& p) {
    if (c.ahead && c.early > 0) c.go("projections", k_qsa_in<T>, c.early, 256, w, p.mix[0], p.q, 0, c.turn(c.early), c.stop);
}
template <int T>
inline void launch_qsa(Ctx& c, const QsaW& w, const float* next_norm, const Places& p, const QsaState& s, const uint32_t* rope, float theta_scale, int cells) {
    const bool far = cells > MOST_CELLS;
    const int chunks = far ? CHUNKS : (cells + 63) / 64, scored = ((cells >> 2) + 127) / 128, parts = ((cells >> 2) + PART - 1) / PART;
    const int early = c.ahead ? c.early : 0;
    c.go("projections", k_qsa_in<T>, 288 - early, 256, w, p.mix[0], p.q, early, c.turn(288 - early), c.stop);
    if (far) {
        c.go("index", k_small<T>, 40, 256, w.idx_k, 128, w.idx_q, 512, p.mix[0].f, p.raw, 640, c.turn(40), c.stop);
        c.go("index, end", k_index_keep<T>, 1, 128, p.raw, 640, w.idx_k_norm, theta_scale, c.step, c.tag, s.ring, s.pooled, p.keys, c.stop);
        c.go("index, scores", k_scores<T>, scored, 256, s.pooled, cells >> 2, p.raw, 640, w.idx_q_norm, rope, p.keys, c.step, c.tag, p.scores, p.blocks, c.turn(scored), c.stop);
        if (parts > 1) {
            c.go("index, sift", k_sift, parts * T, 256, p.scores, p.blocks, parts, c.step, c.tag, p.sifted, c.stop);
            c.go("index, choice", k_select<true>, T, 256, p.sifted, 0, parts, c.step, c.tag, p.ids, c.stop);
        } else c.go("index, choice", k_select<false>, T, 256, p.scores, p.blocks, 1, c.step, c.tag, p.ids, c.stop);
        c.go("attention", k_attend_far, 2 * CHUNKS * T, 256, s.kv, p.q, rope, p.ids, c.step, c.tag, T, p.a, c.turn(2 * CHUNKS * T), c.stop);
    } else c.go("attention", k_attend, 2 * chunks, 256, s.kv, p.q, rope, c.step, c.tag, T, T, 0u, p.a, c.turn(2 * chunks), c.stop);
    if (chunks <= 4) c.go("attention, end", k_attend_end<4>, 16 * T, 256, p.q, p.a, chunks, p.y, c.stop);
    else if (chunks <= 12) c.go("attention, end", k_attend_end<12>, 16 * T, 256, p.q, p.a, chunks, p.y, c.stop);
    else c.go("attention, end", k_attend_end<CHUNKS>, 16 * T, 256, p.q, p.a, chunks, p.y, c.stop);
    c.go("output", k_out<T>, 64, 256, w.out, p.y, p.in[0].r, p.low[0], next_norm, p.in[1], c.turn(64, 2), c.stop);
    // for the steps to come: nobody in this step waits for them
    c.go("cache", k_kv_keep, 16 * T, 32, s.kv, p.q, rope, c.step, c.tag, c.stop);
    if (far) return;
    c.go("index", k_small<T>, 8, 256, w.idx_k, 128, w.idx_q, 0, p.mix[0].f, p.raw, 640, c.turn(8), c.stop);
    c.go("index, end", k_index_keep<T>, 1, 128, p.raw, 640, w.idx_k_norm, theta_scale, c.step, c.tag, s.ring, s.pooled, p.keys, c.stop);
}
// The experts: from p.in[1] to `to`, the place of the next layer. kept: where the engine wants the streams, or nullptr. begin_next(): launches the read of that next layer and the first part of its mixer.
template <int T, class F>
inline void launch_moe(Ctx& c, const HyperW& hc, const MoeW& w, const float* next_norm, const Places& p, const Streams& to, float* kept, F begin_next) {
    launch_read<T>(c, hc, p.in[1], p.low[1], p.mix[1]);
    constexpr int E = T > LOT ? LOT : T;  // tokens of a lot
    c.go("router", k_small<T>, 18, 256, w.router, 256, w.shared_gate, 1, p.mix[1].f, p.r.y, 288, c.turn(18), c.stop);
    for (int t = 0; t < T; t += E) c.go("route", k_route<E>, 1, 32 * E, p.r.y + t * 576, p.r.pick + t * 48, c.loads, c.stop);
    c.go("shared, up", k_shared_up<T>, 32, 256, w, p.mix[1], p.sh, c.turn(32), c.stop);
    c.go("shared, down", k_shared_down<T>, 8, 256, w, p.sh, c.turn(8, 2), c.stop);
    if (c.ahead) begin_next();
    for (int t = 0; t < T; t += E) {
        const uint32_t* const pick = p.r.pick + t * 48;
        const Hidden h = from_token(p.h, t);
        auto up = [&](auto kernel) { c.go("experts, up", kernel, 128 * E, 256, w.experts, w.stride, pick, from_token(p.mix[1], t), h, c.codewords, c.expert_turn(128 * E), c.stop); };
        if (w.code == CODE_IQ3_S) up(k_expert_up<CODE_IQ3_S, E>);
        else if (w.code == CODE_IQ4_XS) up(k_expert_up<CODE_IQ4_XS, E>);
        else if constexpr (T == 1) up(k_expert_up<CODE_Q4_K, E>);  // the drafter
        c.go("experts, down", k_expert_down<E>, 64 * E, 256, w.experts, w.stride, w.code, pick, h, p.sh.y + t * N, p.in[1].r + t * CONV, p.low[1] + t * STREAMS * LOW_STRIDE, next_norm, from_token(to, t),
             kept ? kept + t * CONV : nullptr, c.expert_turn(64 * E), c.stop);
    }
    if (!c.ahead) begin_next();
}

}  // namespace
}  // namespace strata::q4r
#endif  // STRATA_USE_HIP
