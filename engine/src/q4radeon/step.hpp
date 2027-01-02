// step.hpp - the launches of a step, for the decoder. The kernels of each width (1 to 4 tokens, or 8) are a compilation unit of their own, step1.cu to step8.cu: they compile side by side, and the
// code that runs during a step stays in one piece. LEAN: those for dense matrices on fewer bits (lean.cuh), lean1.cu to lean8.cu.
#pragma once
#include "decoder.hpp"
#include "kit.cuh"

namespace strata::q4r {

// The places of a step of some width, in a short or a long context. They are EMPTY when it starts: each step fills again those of the step before, while it runs, but for the few that are emptied by
// whoever has read them.
struct Layout {
    std::vector<Places> p;
    uint32_t *tokens, *picked;                    // [WIDEST]: those of the step, those the model chose behind them
    uint32_t *rope, *ngram, *proj, *rows;         // rope [T][64]; ngram [T][2048]; proj, rows: k_ple's
    uint32_t *best, *bar, *counts;                // the choice of the token (sieve.cuh)
    Streams first;                                // behind layer 0: the n-gram block comes before layer 1
    Streams in; uint32_t* low; Mixed mix;         // the head's read
    uint32_t* order; DraftPlaces d[PASSES];        // the drafter behind the step: k_accept's order, the places of each pass
    size_t nb, nw, nt;
};
struct StepView {
    const ModelRefs& m;
    Ctx& c;
    const Layout& l;
    const std::vector<Replay>&sure, &prev, &next; // what the tokens do to the recurrent states: those of Replays, for each layer
    int settled;
    const std::vector<QsaState>& index;
    float* ple_ring;
    float theta_scale;
    int cells;              // how many the context has after the step
    uint32_t* host;         // where the chosen tokens go, besides l.picked: the memory of the host
    Draw how; uint32_t* said;  // the ring of the last tokens, for the penalties
    Sieve sieve; float* high; uint32_t *near, *found;  // the first look at the head (sieve.cuh): high and near [T][rows], found [T][FOUND][2]
    Mixed input;            // what the head has read, for whoever wants all the logits later: x [T][2048], s [T][64]
    int layers = LAYERS;    // fewer: for the checks, the step ends there, without the head
};
// The embedding and layer 0
template <int T, bool LEAN> void first_half(StepView& v);
// Layer i > 0, and the read of the one behind it; before layer 1 the n-gram block. ngrams: [T][2048], read as the host writes them
template <int T, bool LEAN> void layer(StepView& v, int i, const float* ngrams);
// The head and the choice. logits: [T][rows], all of them, exact; or nullptr when the tokens are all that is asked for
template <int T, bool LEAN> void last_part(StepView& v, float* logits);

// A pass of the drafter: from the streams of a layer to one guess
struct DraftView {
    const ModelRefs& m;
    Ctx& c;                 // its own places in the conversation
    const DraftPlaces& d;
    const uint32_t *from, *order;  // the streams it starts from, the row of each token (or nullptr: row 0)
    const uint32_t* tokens; // the token behind each of these rows
    uint32_t *then, *host;  // where the guess goes, on the card and in the memory of the host
    Draw how; uint32_t* said; Sieve sieve; float* high;  // as in StepView; high [rows of its head]
    float theta_scale;
    int cells;              // how many its cache has then, at most
};
// Up to the attention, for the T tokens it takes: all but the first only go into its cache, and that one too when the next guesses are known. Then the rest, behind the first one; with the steps of 1 only.
template <int T, bool LEAN> void draft_front(DraftView& v, bool known);
template <bool LEAN> void draft_rest(DraftView& v);

}  // namespace strata::q4r
