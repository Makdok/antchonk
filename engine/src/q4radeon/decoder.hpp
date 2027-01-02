// decoder.hpp - the decode path of Qwen4-35B-A3B for RDNA3, seen from the engine: pointers to the weights and to the session's state in, tokens out.
//
// A step is 1 to 4 tokens: one the model chose, then guesses of the drafter (the extra layer of the model). Its ~750 kernels are launched at once, beside each other (kit.cuh), and the next step
// behind them while they run: the card finds out by itself which guesses hold, makes the next ones and goes on. The host only reads what came out and brings the n-gram rows.
//
// The state of the conversation is the session's own, but it is brought up to date late:
//   - the recurrent matrices receive the tokens of a step two steps later: the host can still decide that fewer of them are kept than the card thought (the end of an answer). The step behind it
//     adds them to the copy in its registers only;
//   - the last inputs of the convolutions and the last keys of the index live here, in rings by position, where a dropped token is simply written over.
// So whoever else wants to read the session calls store() first; before the next step comes load(). The same goes for the dense matrices of the model when they are on fewer bits (lean.cuh): they stand in another
// order between the two.
#pragma once
#include "shapes.hpp"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::q4r {

struct LayerRefs {
    HyperW hc[2];      // the read before the mixer, the read before the experts
    bool attention;
    GdnW gdn;          // ring: set by the decoder
    QsaW qsa;
    KvPool kv;
    MoeW moe;
    // the session's side
    float* conv;       // recurrent layers: [8192][3], oldest first
    float *pooled, *tail, *dead; int32_t* block_pos;  // attention layers: the index
};
struct ModelRefs {
    const uint8_t* embed; uint32_t vocab;              // IQ4_NL rows, wherever the card can read them
    std::vector<LayerRefs> layers;
    PleW ple; float* ple_hist;                         // [8192][9], oldest first
    HyperW head_hc; const uint8_t* head; uint32_t rows;  // Q6_K
    float* rows_out;                                   // the streams after the last layer, [token][4][2048]
    int64_t cells;                                     // of the context
    DraftW draft;                                      // rows == 0: no drafter
    bool lean = false;                                 // round() has been through the dense matrices: the steps read them on fewer bits
};

class Decoder {
public:
    Decoder();
    ~Decoder();
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    // `stream`: the engine's own; everything here runs on it. free_bytes: of the card, before this: if enough stays behind the rest, a smaller copy of the heads finds the tokens faster (sieve.cuh)
    bool init(const ModelRefs& refs, void* stream, size_t free_bytes, std::string& err);
    size_t bytes() const;  // what init() took on the card
    // Rounds the dense matrices in their place to what fewer bits can hold, for everybody: once, before the first prompt is read. What fits already stays as it is. known: [3 x ALL_INPUTS], what their
    // inputs are like
    static bool round(const ModelRefs& refs, const std::vector<float>& known, void* stream, std::string& err);

    bool live() const;     // the state of the conversation is here
    int64_t pos() const;   // place of the next token
    int64_t cells() const; // of the context
    bool drafter() const;  // the steps behind a step can have more than one token
    bool sieve() const;    // the head has its copy
    bool load(const ModelRefs& refs, int64_t pos, std::string& err);  // takes the state of a conversation of `pos` tokens; refs: where everything is now, the context no longer than init()'s
    bool store(std::string& err);  // gives it back, with the tokens kept so far. Both are launches on the stream: whoever reads from elsewhere waits for it

    // How the steps launched from here on choose their tokens. before [how.last_n]: for the penalties, the tokens up to the first one of the step start() launches next, -1 where there are none
    void draw(const Draw& how, const int32_t* before = nullptr);
    // A step of T tokens at pos(), when no other one is on the card. logits: [T][rows] on the card for whoever reads them all, or nullptr. between(i): called before the launches of layer i, to bring the
    // n-gram rows early.
    bool start(int T, const int32_t* tokens, float* logits, const std::function<void(int)>& between, std::string& err);
    // Behind it, while it runs: a step of T tokens, the one the model chose behind the last guess that held and T - 1 new guesses: these ones, or nullptr and the drafter makes them
    bool follow(int T, const int32_t* guesses, std::string& err);
    // Where the n-gram rows of the step launched last go: [T][2048] in the memory of the host, each value written once. Without them it never ends
    float* ngrams();
    // Waits until the card has chosen behind the tokens of the step: picked[t], the best token after token t, or -1 if its logits are not numbers
    bool wait(int32_t* picked, std::string& err);
    bool guess(int i, int32_t& token, std::string& err);  // the i-th guess of the drafter behind it, after follow()
    void keep(int n);      // how many tokens of the step stay; not called: none
    void take(int n);      // the same, when the card goes on by itself: n as it found out. The step behind is the current one from here on
    bool undo(int n, std::string& err);  // after take(): the step behind was for nothing, and only n tokens of the one before it stay
    bool logits(float* to, std::string& err);  // all those of the step whose tokens came last, when it was launched without: a launch on the stream
    double shared_experts() const;  // for the statistics: how many experts a token of a step did not have to read because an earlier one did, since the start
    bool guesses_alone(int n, std::string& err);  // for the checks: n guesses behind the step, and no step behind them
    // For the checks: the first `layers` layers of a step of which nothing stays. rows_out then has the streams after the last of them.
    bool part(int T, const int32_t* tokens, int layers, const float* ngrams, std::string& err);

private:
    bool launch_step(int T, const int32_t* tokens, const int32_t* guesses, int layers, float* logits, const std::function<void(int)>& between, std::string& err);  // tokens: nullptr behind the step that runs
    bool seen(const volatile uint32_t& word, std::string& err);  // the card has written it
    struct Inside;
    std::unique_ptr<Inside> in_;
};

}  // namespace strata::q4r
