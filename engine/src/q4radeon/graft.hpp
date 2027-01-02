// graft.hpp - the decode path of this folder behind the engine's verifier (src/core/verify.cpp): its windows of 1 to 8 tokens run here when the model, the cache and the experts are as this path
// reads them, in its own graphs otherwise. The session changes hands on the way: leave() gives it back before anybody else reads it.
#pragma once
#include "decoder.hpp"

namespace strata::core {
class WeightTable;
class NativeHead;
class MtpDrafter;
struct ModelGeometry;
struct SessionState;
struct VerifyHits;
}  // namespace strata::core
namespace strata::kernels { struct SamplerParams; }

namespace strata::q4r {

bool wanted();  // STRATA_Q4R=1

class Graft {
public:
    ~Graft();
    struct Engine {  // what the verifier works with
        const core::WeightTable& wt; const core::ModelGeometry& g; core::SessionState& ss; const core::VerifyHits& hits; const core::NativeHead* head;
        core::MtpDrafter* drafter;  // or nullptr
        float* rows_out; void* stream;
        float* ngrams;         // memory of the host: [tokens][2048]
        bool ahead;            // the next token will be the one this window gives
        const kernels::SamplerParams* draw;  // how it is drawn, or nullptr: the best one
        const int32_t* text; int passage;    // the conversation up to pos0, or nullptr, and how many tokens of it have to come back before the guesses are what followed them there; 0: never
        const int32_t* said; int said_n;     // what the penalties count: the last tokens up to the first one of the window, MOST_SAID at most, -1 where there are none; or nullptr
        bool read;             // somebody reads the streams between two windows: the drafter, when it works by itself
        int room;              // so many tokens fit in the buffers of the streams, the n-gram rows and the logits
    };
    // Once, before the first prompt is read: with STRATA_Q4R_LEAN=<the file with what is known of their inputs> most of the dense matrices of the model become what 6 bits can hold, for everybody who
    // reads them
    void prepare(const Engine& e);
    enum Answer { Failed = -1, NotMine = 0, Done = 1 };
    // The window of T tokens at pos0. logits: [T][vocabulary] on the card, where they go when the card does not choose by itself (Engine::ahead); picked [WIDEST]: the token after each token, -1 if its
    // logits are not numbers.
    Answer window(const Engine& e, int T, const int32_t* tokens, int64_t pos0, float* logits, int32_t* picked, std::string& err);
    bool mine() const { return mine_; }        // the window to keep or to drop ran here
    void keep(int n) { if (ahead_) kept_ = n; else decoder_.keep(n); }  // its first n tokens stay
    // The card goes on by itself when it can: the next step, with its guesses, runs already. How many guesses that step has, or -1: none runs, the caller drafts as it likes.
    // p: place of the first token of the last window, a: how many of its guesses the caller found right. Asked each time before the caller drafts: so the next window holds guesses
    int guesses(int64_t p, int a, int32_t* to);
    bool logits_here(float* to, std::string& err);  // the logits of the last window: a launch on the stream
    bool part(const Engine& e, int T, const int32_t* tokens, int layers, std::string& err);  // for the checks, after window() and keep(0)
    bool live() const { return decoder_.live(); }
    bool leave(std::string& err);              // the session has everything, once the stream is done; the next window runs wherever the caller wants

private:
    bool moved(const Engine& e) const;         // the cache or the experts are not where the decoder saw them
    void look(const Engine& e);
    struct Rows { uint32_t at[WIDEST * 16]; };  // of the n-gram table, 16 per token
    Rows find_rows(const Engine& e, int n, const int32_t* tokens, int32_t before2, int32_t before1);  // from the tokens and the two before them; the SSD starts to read
    bool bring_rows(const Engine& e, int first, int n, const Rows& rows, std::string& err);  // to the step launched last, for its tokens from `first` on
    bool forget(std::string& err);             // the step that runs ahead was for nothing
    int best_width(int most);                  // how many tokens the next step takes, when the drafter guesses all but the first
    int read_on(const Engine& e, int T, const int32_t* tokens, int64_t pos0, int few, int many, int32_t* to);  // the tokens behind the window when the text comes back: many, few or none
    Decoder decoder_;
    bool mine_ = false, ready_ = false, off_ = false;
    bool lean_ = false;                        // the dense matrices are rounded: the steps read them on fewer bits
    // The step that runs ahead of the caller: its tokens, 0 of them when there is none, and the place of the first one
    int ahead_ = 0; int32_t next_[WIDEST] = {}; int64_t next_pos_ = -1;
    int took_ = 0, kept_ = 0;                  // how many tokens of the window before it the card kept, and the caller: no more than the card, whose next step writes over the others
    int64_t drafted_ = -1;                     // the place of the next window when its tokens are guesses, all but the first; those of a prompt all stay, and nothing may run ahead of them
    int right_ = 0;                            // how many windows in a row asked for just that; below 0 after a step that ran for nothing
    int alone_ = 0, quiet_ = 16;               // the caller wants no guesses: one token at a time for so many windows, twice as many the next time
    int told_ = 0;                             // STRATA_Q4R_GUESSES=1: the drafter works by itself, and so does the card, whose guesses are only compared to what the caller brings: how many of them
    int64_t same_[WIDEST] = {}, other_[WIDEST] = {};
    double tried_[PASSES + 1] = {0, 8, 8, 8}, held_[PASSES + 1] = {0, 6, 4.8, 4};  // how often guess i of the drafter held lately, once those before it had; at the start, as it does in most texts
    unsigned since_ = 0;
    std::vector<int32_t> text_;                // the conversation
    bool copied_ = false;                      // the guesses of the step that runs ahead come from there
    int64_t copies_ = 0, offered_ = 0, good_ = 0;  // such steps, their guesses, how many of them held
    bool slow_rows_ = false;                   // they come from the SSD
    const float* logits_ = nullptr;            // where those of the last window are, or nullptr: nobody asked for them yet
    Draw how_;                                 // how the step that runs ahead chooses its tokens
    int32_t heard_[MOST_SAID] = {};            // what the penalties of the last token kept counted: the step behind it goes on from there
    std::string said_;                         // why the last window was not for this path
    std::vector<const void*> where_;
    std::vector<int32_t> slots_;
    struct Times { int64_t steps = 0, loads = 0, ahead = 0, wrong = 0; double launch = 0, rows = 0, wait = 0, outside = 0; } times_[WIDEST + 1];  // STRATA_Q4R_STATS=1: milliseconds of the host
    double last_ = 0;
};

}  // namespace strata::q4r
