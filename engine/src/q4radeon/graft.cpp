// graft.cpp - from the engine's weight table and session to the pointers the decoder reads.
#include "graft.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::q4r {

static_assert(kernels::PLE_N_HEADS * kernels::PLE_HEAD_DIM == N || kernels::NG_N_EMBD != N);

namespace {
enum : int { TYPE_Q8_0 = 8, TYPE_Q4_K = 12, TYPE_Q6_K = 14, TYPE_IQ4_NL = 20 };  // the numbers of the GGUF format

// Finds the weights and the state of the session on the card. False, with the reason, when this path cannot run them: another model or other types, experts elsewhere than in the card's memory,
// a cache of another format.
bool find_model(const Graft::Engine& engine, ModelRefs& out, std::string& why);
// The same for the drafter; without it the steps can still run
bool find_drafter(core::MtpDrafter& d, DraftW& out, std::string& why);
}

bool wanted() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4R"); return v != nullptr && v[0] == '1'; }();
    return on;
}

// ---- a window ----
static bool only_compare() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4R_GUESSES"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// What the copies of the heads may take of the card. STRATA_Q4R_SIEVE=0: nothing, every token reads the whole head, to compare
static size_t free_bytes() {
    size_t free = 0, total = 0;
    const char* const v = std::getenv("STRATA_Q4R_SIEVE");
    return (v != nullptr && v[0] == '0') || cudaMemGetInfo(&free, &total) != cudaSuccess ? 0 : free;
}
// A thread of this process feeds the card all along an answer. Behind programs that keep every core busy Windows makes it wait for milliseconds, several steps each time: just above them it does not.
// STRATA_Q4R_PRIORITY=0: left as it is. So is one that somebody has already changed
static void before_others() {
#ifdef _WIN32
    const char* const v = std::getenv("STRATA_Q4R_PRIORITY");
    if ((v == nullptr || v[0] != '0') && GetPriorityClass(GetCurrentProcess()) == NORMAL_PRIORITY_CLASS) (void)SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
#endif
}
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
Graft::~Graft() {
    for (int i = 1; i < WIDEST; ++i) if (same_[i] + other_[i]) std::fprintf(stderr, "strata q4radeon: guess %d: the card and the drafter agree %lld times out of %lld\n", i, (long long)same_[i], (long long)(same_[i] + other_[i]));
    if (const char* v = std::getenv("STRATA_Q4R_STATS"); v == nullptr || v[0] != '1') return;
    double chosen = 0;
    for (int T = 2; T <= WIDEST; ++T) chosen += (double)times_[T].steps * T * LAYERS * CHOSEN;
    if (chosen > 0) std::fprintf(stderr, "strata q4radeon: %.1f %% of the experts of the steps of several tokens were read for an earlier token of the step\n", 100 * decoder_.shared_experts() / chosen);
    if (copies_) std::fprintf(stderr, "strata q4radeon: %lld steps with guesses out of the text before them, %lld of %lld held\n", (long long)copies_, (long long)good_, (long long)offered_);
    for (int T = 1; T <= WIDEST; ++T) {
        const Times& s = times_[T];
        if (s.steps == 0) continue;
        const double n = (double)s.steps;
        std::fprintf(stderr, "strata q4radeon: %lld steps of %d: %.3f ms each (launches %.3f, n-gram rows %.3f, waiting %.3f), %.3f between two; %lld ran ahead, %lld of them for nothing; state taken %lld times\n",
                     (long long)s.steps, T, (s.launch + s.rows + s.wait) / n, s.launch / n, s.rows / n, s.wait / n, s.outside / n, (long long)s.ahead, (long long)s.wrong, (long long)s.loads);
    }
}
// What is known of the inputs of the dense matrices (shapes.hpp), from a file of the package: "Q4IN", the version, how many values the inputs have; for each input the scale of its means and the largest
// of its variances; then a signed byte a value, its mean, and a byte a value, how far its variance is below the largest one, in sixteenths of a power of two
static bool read_known(const char* path, std::vector<float>& out, std::string& why) {
    struct Head { char name[4]; uint32_t version, values; } head;
    std::vector<float> scales(LAYERS * LAYER_INPUTS * 2 + 2);
    std::vector<int8_t> mean(ALL_INPUTS);
    std::vector<uint8_t> variance(ALL_INPUTS);
    std::FILE* const f = std::fopen(path, "rb");
    const auto read = [&](auto& v) { return std::fread(v.data(), sizeof v[0], v.size(), f) == v.size(); };
    bool ok = f != nullptr && std::fread(&head, sizeof head, 1, f) == 1 && std::memcmp(head.name, "Q4IN", 4) == 0 && head.version == 1 && head.values == ALL_INPUTS && read(scales) && read(mean) && read(variance) &&
              std::fgetc(f) == EOF;
    for (size_t i = 0; i < scales.size(); i += 2) ok = ok && std::abs(scales[i]) < 1e9f && scales[i + 1] > 1e-9f && scales[i + 1] < 1e9f;
    if (f != nullptr) std::fclose(f);
    if (!ok) { why = std::string("STRATA_Q4R_LEAN: ") + path + " is not a file with the inputs of this model; its dense matrices stay as they are"; return false; }
    out.resize(3 * ALL_INPUTS);
    size_t at = 0;
    for (int i = 0; i <= LAYERS * LAYER_INPUTS; ++i) {
        const int n = INPUT_SIZE[i % LAYER_INPUTS];
        float* const k = out.data() + 3 * at;
        double rest = 1;
        for (int j = n - 1; j >= 0; --j) {
            k[j] = scales[2 * i] * mean[at + j];
            k[n + j] = scales[2 * i + 1] * std::exp2(variance[at + j] * (-1.f / 16));
            k[2 * n + j] = k[j] / k[n + j];
            rest += (double)k[j] * k[2 * n + j];
            if (j % 32 == 0) for (int m = j; m < j + 32; ++m) k[2 * n + m] = (float)(k[2 * n + m] / rest);
        }
        at += n;
    }
    return true;
}
void Graft::prepare(const Engine& e) {
    const char* const v = std::getenv("STRATA_Q4R_LEAN");
    if (v == nullptr || v[0] == 0 || lean_) return;
    ModelRefs refs;
    std::vector<float> known;
    std::string why;
    if (!find_model(e, refs, why)) return;  // window() will say so, and nobody reads them on fewer bits then
    const double t0 = now_ms();
    lean_ = read_known(v, known, why) && Decoder::round(refs, known, e.stream, why);
    if (lean_) std::fprintf(stderr, "strata q4radeon: most of the dense matrices are rounded to 6 bits a weight (STRATA_Q4R_LEAN), %.0f ms\n", now_ms() - t0);
    else std::fprintf(stderr, "strata q4radeon: %s\n", why.c_str());
}
void Graft::look(const Engine& e) {
    where_.assign({e.ss.gdn_state, e.ss.ple.hist, e.hits.cache_base, e.rows_out, e.drafter});
    for (int i = 0; i < LAYERS / 4; ++i) for (const core::QsaState& q = e.ss.qsa_states[i]; const void* p : {(const void*)q.k_q, (const void*)q.v_q, (const void*)q.k_scale, (const void*)q.v_scale, (const void*)q.idx_pooled, (const void*)q.idx_tail}) where_.push_back(p);
    slots_.assign(e.hits.h_res, e.hits.h_res + LAYERS * EXPERTS);
}
bool Graft::moved(const Engine& e) const {
    size_t i = 0;
    auto other = [&](const void* p) { return i >= where_.size() || where_[i++] != p; };
    if (other(e.ss.gdn_state) || other(e.ss.ple.hist) || other(e.hits.cache_base) || other(e.rows_out) || other(e.drafter)) return true;
    for (int k = 0; k < LAYERS / 4; ++k) if (const core::QsaState& q = e.ss.qsa_states[k]; other(q.k_q) || other(q.v_q) || other(q.k_scale) || other(q.v_scale) || other(q.idx_pooled) || other(q.idx_tail)) return true;
    return std::memcmp(slots_.data(), e.hits.h_res, slots_.size() * sizeof(int32_t)) != 0;
}
bool Graft::forget(std::string& err) {
    if (ahead_ == 0) return true;
    ++times_[ahead_].wrong; ahead_ = 0;
    if (kept_ > took_) { err = "q4radeon: a token is kept that the card had dropped"; return false; }
    return decoder_.undo(kept_, err);
}
bool Graft::leave(std::string& err) {
    mine_ = false;
    const bool there = forget(err);
    return decoder_.store(err) && there;  // whatever happened: others want to read the matrices
}
bool Graft::logits_here(float* to, std::string& err) {
    if (logits_ == to) return true;
    logits_ = to;
    return decoder_.logits(to, err);
}
int Graft::guesses(int64_t p, int a, int32_t* to) {
    drafted_ = p + a + 1;
    if (!mine_ || ahead_ == 0) return -1;
    if (p + a + 1 != next_pos_) return 0;  // fewer tokens stay than the card thought: that step is for nothing
    std::copy(next_ + 1, next_ + ahead_, to);
    return ahead_ - 1;
}
Graft::Rows Graft::find_rows(const Engine& e, int n, const int32_t* tokens, int32_t before2, int32_t before1) {
    static_assert(kernels::PLE_N_HEADS == 16 || kernels::NG_N_EMBD != N);
    Rows r;
    int32_t last[2] = {before2, before1};
    for (int t = 0; t < n; ++t) {
        kernels::ngram_rows(tokens + t, last, 1, e.ss.ple.consts, r.at + t * 16);
        if (slow_rows_) e.ss.ple.table->prefetch_rows(r.at + t * 16);
        last[0] = last[1]; last[1] = tokens[t];
    }
    return r;
}
bool Graft::bring_rows(const Engine& e, int first, int n, const Rows& rows, std::string& err) {
    const double t0 = now_ms();
    const size_t bytes = (size_t)n * N * sizeof(float);
    float* const mine = e.ngrams + (size_t)first * N;
    const bool ok = e.ss.ple.table->gather_batch(rows.at, (size_t)n, mine, err);
    if (!ok) std::memset(mine, 0, bytes);  // the step has to end
    std::memcpy(decoder_.ngrams() + (size_t)first * N, mine, bytes);  // each value written once: the card takes it as it comes
    strata_store_fence();
    const double ms = now_ms() - t0;
    times_[n].rows += ms; slow_rows_ = ms > 0.05;
    return ok;
}

// The width that gives the most tokens per millisecond. A guess more always costs about the same, what it brings depends on the text. Two at least: the drafter has to see every token. And two only when
// that is clearly better: a second guess is then made so seldom that its worth stays unknown for long.
int Graft::best_width(int most) {
    static constexpr double LASTS[PASSES + 2] = {0, 0, 1.05, 1.16, 1.37};  // a step of so many tokens, against one of 2 (1, and that doubt), as measured. Not timed here: one slow step would turn the choice for long
    double tokens = 1, all = 1, best = 0;
    int at = most;
    for (int w = 2; w <= most; ++w) {
        all *= held_[w - 1] / tried_[w - 1]; tokens += all;
        if (const double rate = tokens / LASTS[w]; rate > best) { best = rate; at = w; }
    }
    return ++since_ % 16 == 0 && at < most ? at + 1 : at;  // now and then one more, to know what it would bring
}

// A text that comes back (a file given whole again with a change, a quotation, a table) goes on as it did the last time: where do its last tokens stand already, the longest passage that is the same? That
// passage has to reach further back than the guesses of the window, which nobody has checked yet: those that come from the text itself always fit it. A step of many tokens takes 1.5 times as long as one
// of a few: it is for a text that has been the same for a while.
int Graft::read_on(const Engine& e, int T, const int32_t* tokens, int64_t pos0, int few, int many, int32_t* to) {
    constexpr size_t LONGEST = 128, A_WHILE = 12;
    if (text_.size() > (size_t)pos0) text_.resize((size_t)pos0);
    text_.insert(text_.end(), e.text + text_.size(), e.text + pos0);
    text_.insert(text_.end(), tokens, tokens + T);
    const int32_t* const s = text_.data();
    const size_t last = text_.size() - 1;
    size_t at = 0, longest = (size_t)(T - 1 + e.passage - 1);
    for (size_t q = last; q-- > 0 && longest < LONGEST;) {
        if (s[q] != s[last]) continue;
        size_t same = 1;
        while (same < LONGEST && same <= q && s[q - same] == s[last - same]) ++same;
        if (same > longest) { longest = same; at = q + 1; }
    }
    if (at == 0) return 0;
    const int n = longest >= (size_t)(T - 1) + A_WHILE ? many : few;
    for (int i = 0; i < n; ++i) to[i] = s[at + (size_t)i % (last + 1 - at)];
    return n;
}

bool Graft::part(const Engine& e, int T, const int32_t* tokens, int layers, std::string& err) {
    int32_t all[WIDEST] = {};
    std::copy_n(tokens, std::min(T, WIDEST), all);
    return decoder_.part(has_width(T) ? T : WIDEST, all, layers, e.ngrams, err);
}

Graft::Answer Graft::window(const Engine& e, int T, const int32_t* tokens, int64_t pos0, float* logits, int32_t* picked, std::string& err) {
    auto not_mine = [&](const std::string& why) {
        if (why != said_) { said_ = why; std::fprintf(stderr, "strata q4radeon: %s: the engine's own graphs take these windows\n", why.c_str()); }
        return leave(err) ? NotMine : Failed;
    };
    if (off_) return NotMine;
    const double t0 = now_ms();
    const int W = has_width(T) ? T : WIDEST;  // the tokens of the step: behind those of a window of 5 to 7, others of which nothing stays
    Times& s = times_[W];
    Draw how;
    if (const kernels::SamplerParams* p = e.draw) {
        if (p->greedy || kernels::sampler_temperature_greedy(p->temperature)) how = {1, 1.f, 0.f, 1.f};  // the largest one behind the penalties
        else how = {p->top_k > 0 && p->top_k < MOST_DRAWN ? p->top_k : MOST_DRAWN, p->top_p, p->min_p, p->temperature, p->min_keep, p->seed};
        if (e.said) { how.last_n = e.said_n; how.repeat = p->penalty_repeat; how.freq = p->penalty_freq; how.present = p->penalty_present; }
    }
    // Is it what the last window led to, and is it the step that runs already?
    const bool still = decoder_.live() && !moved(e), asked = still && pos0 == next_pos_ && tokens[0] == next_[0] && kept_ == took_, runs = asked && T == ahead_ && std::equal(tokens, tokens + T, next_) && how == how_ &&
                      (e.said == nullptr || std::equal(e.said, e.said + e.said_n - 1, heard_ + 1));
    if (asked && ahead_ && !runs && T == 1) { alone_ = quiet_; quiet_ = std::min(2 * quiet_, 1024); right_ = 1; }
    else if (asked && (runs || !ahead_)) { ++right_; if (alone_ > 0) --alone_; else if (T > 1) quiet_ = 16; }
    else { right_ = ahead_ ? -8 : std::min(right_ + 1, 0); alone_ = 0; quiet_ = 16; }
    if (!runs && !forget(err)) return Failed;
    how_ = how;
    for (int i = 1; i < std::min(T, told_) && asked && (i == 1 || tokens[i - 1] == next_[i - 1]); ++i) ++(tokens[i] == next_[i] ? same_ : other_)[i];
    told_ = 0;
    const bool guessed = pos0 == std::exchange(drafted_, -1);
    const int most = e.drafter != nullptr && decoder_.drafter() && !alone_ ? std::min(e.drafter->max_drafts(), PASSES) + 1 : 1, wide = most > 2 && !only_compare() ? best_width(most) : most;
    int more = W == T && e.ahead && (decoder_.drafter() || !e.read) && right_ > 0 && (T == 1 || guessed) && pos0 + T + wide <= decoder_.cells() ? wide : 0;
    if (only_compare()) { told_ = more; more = 0; }
    bool fresh = false;
    const bool copied = std::exchange(copied_, false) && runs;
    int32_t behind[WIDEST];  // the token after the window, as the text had it, and the guesses behind it
    logits_ = nullptr;
    if (!runs) {
        if (T > WIDEST || W > e.room || pos0 < 0 || pos0 + W > std::min<int64_t>(e.ss.qsa_states[0].max_cells, MOST_CONTEXT)) return leave(err) ? NotMine : Failed;
        if (decoder_.live() && (decoder_.pos() != pos0 || !still) && !leave(err)) return Failed;
        fresh = !decoder_.live();
        if (fresh) {
            ModelRefs refs;
            std::string why, alone;
            if (!find_model(e, refs, why)) return not_mine(why);
            if (e.drafter != nullptr && !find_drafter(*e.drafter, refs.draft, alone)) refs.draft = DraftW{};
            refs.lean = lean_;
            if (!ready_) {
                if (!decoder_.init(refs, e.stream, free_bytes(), why)) { off_ = true; return not_mine(why); }
                ready_ = true;
                before_others();
                std::fprintf(stderr, "strata q4radeon: the windows of 1 to %d tokens run on the RDNA3 decode path (%.0f MiB of places%s)%s%s\n", e.room < WIDEST ? std::min(e.room, LOT) : WIDEST, (double)decoder_.bytes() / 1048576.0,
                             decoder_.sieve() ? ", a small copy of the head among them" : "",
                             decoder_.drafter() ? ", the drafter behind them" : e.drafter ? ", the drafter in its own graphs: " : "", alone.c_str());
            }
            look(e);
            if (!decoder_.load(refs, pos0, err)) return Failed;
            said_.clear(); text_.clear();
        }
        if (more + told_ && e.drafter != nullptr && !e.drafter->idle(err)) return Failed;  // it worked by itself until now
        int32_t all[WIDEST] = {};
        std::copy_n(tokens, T, all);
        const Rows rows = find_rows(e, W, all, e.ss.ple_prev[0], e.ss.ple_prev[1]);
        const int when = slow_rows_ ? 16 : 1;  // from the SSD they take as long as the launches of fifteen layers
        bool rows_there = true;
        decoder_.draw(how, e.said);
        logits_ = e.ahead ? nullptr : logits;  // who chooses otherwise reads them
        if (!decoder_.start(W, all, e.ahead ? nullptr : logits, [&](int i) { if (i == when) rows_there = bring_rows(e, 0, W, rows, err); }, err) || !rows_there) return Failed;
    }
    ahead_ = 0;
    if (told_ > 1 && !decoder_.guesses_alone(told_ - 1, err)) return Failed;
    if (const int many = std::min(e.room, e.drafter ? e.drafter->max_t() : 1) < WIDEST ? most : WIDEST; more > 1 && e.text != nullptr && e.passage > 0 && pos0 + T + many <= decoder_.cells())
        if (const int n = read_on(e, T, tokens, pos0, most, many, behind)) { copied_ = true; more = n; }
    if (more && !decoder_.follow(more, copied_ ? behind + 1 : nullptr, err)) return Failed;
    const double t1 = now_ms();
    if (!decoder_.wait(picked, err)) return Failed;
    const double t2 = now_ms();
    auto chosen = [&](int t) { return picked[t] < 0 ? 0 : picked[t]; };
    int a = 0;  // as k_accept counts
    while (a < T - 1 && tokens[a + 1] == chosen(a)) ++a;
    next_[0] = chosen(a); next_pos_ = pos0 + a + 1; took_ = kept_ = a + 1;
    if (e.said) std::copy_n(e.said + (size_t)a * e.said_n, std::min(e.said_n, MOST_SAID), heard_);
    for (int i = 1; i < told_; ++i) if (!decoder_.guess(i - 1, next_[i], err)) return Failed;
    if (more) {
        int32_t before[2] = {a > 0 ? tokens[a - 1] : e.ss.ple_prev[1], tokens[a]};
        bool there = true;
        for (int i = 0; i < more; ++i) {
            if (i > 0) { if (copied_) next_[i] = behind[i]; else if (!decoder_.guess(i - 1, next_[i], err)) return Failed; }
            there &= bring_rows(e, i, 1, find_rows(e, 1, next_ + i, before[0], before[1]), err);
            before[0] = before[1]; before[1] = next_[i];
        }
        decoder_.take(took_);
        ahead_ = more; ++s.ahead;
        if (!there) return Failed;
    }
    ++s.steps; s.loads += fresh; s.launch += t1 - t0; s.wait += t2 - t1;
    if (!fresh) s.outside += t0 - last_;
    if (copied) { ++copies_; offered_ += T - 1; good_ += a; }
    else if (runs) for (int i = 1; i < T && i <= a + 1; ++i) { tried_[i] = 0.98 * tried_[i] + 1; held_[i] = 0.98 * held_[i] + (i <= a); }
    last_ = now_ms();
    mine_ = true;
    return Done;
}

// ---- where everything is ----
namespace {
bool find_model(const Graft::Engine& engine, ModelRefs& out, std::string& why) {
    const auto& [wt, g, ss, hits, head, drafter, rows_out, stream, ngrams, ahead, draw, text, passage, said, said_n, read, room] = engine;
    using core::WeightRef;
    if (g.n_layers != LAYERS || g.n_embd != N || g.hc != STREAMS || g.n_expert != EXPERTS) { why = "not the shape of Qwen4-35B-A3B"; return false; }
    bool ok = true;
    auto miss = [&](const std::string& what) { if (ok) why = what; ok = false; };
    // the rows as the file has them
    auto q8 = [&](const std::string& name, int64_t n_in, int64_t n_out) -> const uint8_t* {
        const WeightRef* w = wt.find(name);
        if (w == nullptr || w->ne0 != n_in || w->ne1 != n_out) { miss(name + " is missing or has another shape"); return nullptr; }
        const void* p = w->hc_q8 != nullptr ? w->hc_q8 : w->native_type == TYPE_Q8_0 ? w->native_data : nullptr;
        if (p == nullptr || kernels::native_q8_0_is_inplace(p)) miss(name + " is not on the card as Q8_0, or in another order (STRATA_Q8_INPLACE=1)");
        return static_cast<const uint8_t*>(p);
    };
    auto plain = [&](const std::string& name, int64_t n, int bytes) -> const void* {  // BF16 (2) or F32 (4)
        const WeightRef* w = wt.find(name);
        if (w == nullptr || w->elements != n) { miss(name + " is missing or has another shape"); return nullptr; }
        if (w->data == nullptr || w->kind != (bytes == 2 ? core::WeightKind::Bf16InF32 : core::WeightKind::F32)) miss(name + " is not on the card as " + (bytes == 2 ? "BF16" : "F32"));
        return w->data;
    };
    auto f32 = [&](const std::string& name, int64_t n) { return static_cast<const float*>(plain(name, n, 4)); };
    auto bf16 = [&](const std::string& name, int64_t n) { return static_cast<const uint16_t*>(plain(name, n, 2)); };
    auto hyper = [&](const std::string& p, bool inject) { return HyperW{q8(p + "down.weight", CONV, LOW), q8(p + "up.weight", LOW, CONV), inject ? q8(p + "inject.weight", CONV, STREAMS) : nullptr, f32(p + "norm.weight", CONV)}; };

    out = ModelRefs{};
    int64_t gdn = 0, qsa = 0;
    for (int l = 0; l < LAYERS && ok; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        LayerRefs r{};
        r.hc[0] = hyper(b + "hc_attn_", true); r.hc[1] = hyper(b + "hc_ffn_", true);
        r.attention = core::is_qsa_layer(g, l);
        if (r.attention) {
            r.qsa = {q8(b + "attn_q.weight", N, 8192), q8(b + "attn_k.weight", N, 512), q8(b + "attn_v.weight", N, 512), q8(b + "attn_output.weight", 4096, N), f32(b + "attn_q_norm.weight", 256), f32(b + "attn_k_norm.weight", 256),
                     bf16(b + "indexer.q_proj.weight", N * 512), bf16(b + "indexer.k_proj.weight", N * 128), f32(b + "indexer.q_norm.weight", 128), f32(b + "indexer.k_norm.weight", 128)};
            const core::QsaState& s = ss.qsa_states[qsa++];
            if (!s.kv_int8 || s.kv_q4 || s.kv_hybrid || s.kv_rot || s.kv_mode != 0 || s.k_q == nullptr || s.v_q == nullptr) miss("the cache is not plain int8 in the card's memory (--kv int8)");
            if (s.shared_kv != nullptr || s.idx_pooled_q8 != nullptr || s.idx_pooled == nullptr) miss("the cache or its index is shared or packed");
            r.kv = {s.k_q, s.v_q, s.k_scale, s.v_scale};
            r.pooled = s.idx_pooled; r.tail = s.idx_tail; r.dead = s.idx_dead; r.block_pos = s.idx_block_pos;
            out.cells = std::min<int64_t>(s.max_cells, MOST_CONTEXT);
            if (s.max_cells < CHUNKS * 64 && s.max_cells % 64 != 0) miss("a context this short has to be a multiple of 64 tokens");  // it is read by so many cells
        } else {
            r.gdn = {q8(b + "attn_qkv.weight", N, 8192), q8(b + "attn_gate.weight", N, 4096), q8(b + "ssm_out.weight", 4096, N), bf16(b + "ssm_beta.weight", N * HEADS), bf16(b + "ssm_alpha.weight", N * HEADS),
                     f32(b + "ssm_conv1d.weight", 4 * CONV), f32(b + "ssm_dt.bias", HEADS), f32(b + "ssm_a", HEADS), f32(b + "ssm_norm.weight", KEYS), nullptr, nullptr};
            r.gdn.state = ss.gdn_state + (gdn++ - ss.gdn_ord0) * (KEYS * KEYS * HEADS + 3 * CONV);
            r.conv = r.gdn.state + KEYS * KEYS * HEADS;
        }
        MoeW& m = r.moe;
        m.router = bf16(b + "ffn_gate_inp.weight", N * EXPERTS); m.shared_gate = bf16(b + "ffn_gate_inp_shexp.weight", N);
        m.sgate = q8(b + "ffn_gate_shexp.weight", N, HIDDEN); m.sup = q8(b + "ffn_up_shexp.weight", N, HIDDEN); m.sdown = q8(b + "ffn_down_shexp.weight", HIDDEN, N);
        // the experts of a layer, one after the other in the card's memory: what --expert-profile in natural order gives when all of them fit
        if (hits.h_res == nullptr || hits.cache_base == nullptr) { miss("the experts are not in the card's memory"); break; }
        auto at = [&](int e) -> int64_t { const int32_t s = hits.h_res[l * EXPERTS + e]; return s < 0 ? -1 : hits.slot_off != nullptr ? (int64_t)hits.slot_off[s] : (int64_t)s * hits.blob; };
        const int64_t first = at(0), stride = at(1) - first;
        constexpr int64_t IQ3 = 2 * 450560 + 589824, IQ4 = 2 * 557056 + 589824;  // gate and up, then down in Q4_K
        for (int e = 0; e < EXPERTS && ok; ++e) if (at(e) < 0 || at(e) != first + e * stride) miss("expert " + std::to_string(e) + " of layer " + std::to_string(l) + " is not in the card's memory, or not behind the one before it");
        const auto& layout = kernels::cpu::expert_layout();
        const int type = layout.native && layout.fmt.size() == (size_t)LAYERS ? layout.fmt[l].gu_type : -1;
        if (ok && !(type >= 0 && layout.fmt[l].d_type == TYPE_Q4_K && ((type == CODE_IQ3_S && stride >= IQ3) || (type == CODE_IQ4_XS && stride >= IQ4)))) miss("the experts of layer " + std::to_string(l) + " have a type this path does not read");
        m.experts = hits.cache_base + first; m.stride = (uint32_t)stride; m.code = type;
        out.layers.push_back(r);
    }
    if (!ok) return false;
    const auto& p = ss.ple.w;
    if (!ss.ple.ready() || p.key_bf16 == nullptr || p.value_bf16 == nullptr) miss("the n-gram block is not on the card as BF16");
    out.ple = {p.key_bf16, p.value_bf16, p.norm_key, p.norm_query, p.norm_conv, p.conv1d_f16};
    out.ple_hist = ss.ple.hist;
    out.head_hc = hyper("output_hc_", false);
    if (head == nullptr || head->type() != TYPE_Q6_K || head->on_host() || head->is_split() || head->row_bytes() != 1680) miss("the head is not on the card as Q6_K");
    else { out.head = static_cast<const uint8_t*>(head->weights()); out.rows = (uint32_t)(head->weight_bytes() / head->row_bytes()); }
    const core::NativeEmbed* e = core::native_embed();
    if (e == nullptr || e->type() != TYPE_IQ4_NL || e->device_rows() == nullptr) miss("the embedding is not IQ4_NL");
    else { out.embed = static_cast<const uint8_t*>(e->device_rows()); out.vocab = (uint32_t)(e->bytes() / 1152); }
    out.rows_out = rows_out;
    return ok;
}
bool find_drafter(core::MtpDrafter& d, DraftW& out, std::string& why) {
    bool ok = true;
    auto miss = [&](const std::string& what) { if (ok) why = what; ok = false; };
    auto there = [&](const std::string& name, const void* p) { if (p == nullptr) miss("its " + name + " is not on the card as the file has it"); return p; };
    auto q8 = [&](const std::string& name) { return static_cast<const uint8_t*>(there(name, d.tensor_q8(name.c_str()))); };
    auto f32 = [&](const std::string& name) { return static_cast<const float*>(there(name, d.tensor_f32(name.c_str()))); };
    auto bf16 = [&](const std::string& name) { return static_cast<const uint16_t*>(there(name, d.tensor_bf16(name.c_str()))); };
    out = DraftW{};
    out.norm_streams = f32("pre_fc_norm_hidden.weight"); out.norm_token = f32("pre_fc_norm_embedding.weight");
    out.streams = q8("fc_hidden.weight"); out.token = q8("fc_embedding.weight");
    HyperW* const reads[3] = {&out.hc[0], &out.hc[1], &out.mixer};
    const char* const names[3] = {"attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."};
    for (int i = 0; i < 3; ++i) {
        const std::string b = names[i];
        reads[i]->norm = f32(b + "hc_norm.weight");
        out.gates[i][0] = bf16(b + "input_mix_weight_down.weight"); out.gates[i][1] = bf16(b + "input_mix_weight_up.weight");
        if (i < 2) out.gates[i][2] = bf16(b + "block_inject_weight.weight");
    }
    out.qsa = {q8("self_attn.q_proj.weight"), q8("self_attn.k_proj.weight"), q8("self_attn.v_proj.weight"), q8("self_attn.o_proj.weight"), f32("self_attn.q_norm.weight"), f32("self_attn.k_norm.weight")};
    const core::QsaState& s = d.kv_state();
    if (!s.kv_int8 || s.kv_q4 || s.kv_hybrid || s.kv_rot || s.kv_mode == 1 || s.shared_kv != nullptr || s.k_q == nullptr || s.v_q == nullptr) miss("its cache is not plain int8 in the card's memory (--kv int8)");
    out.kv = {s.k_q, s.v_q, s.k_scale, s.v_scale};
    if (s.kv_mode == 2) {
        out.kv.blocks = (uint32_t)s.n_slots;
        out.copy = {s.host.k_q, s.host.v_q, s.host.k_scale, s.host.v_scale};
        if (s.n_slots * 4 < DRAFT_CELLS + 4 * std::min(d.max_t(), WIDEST) + 64 || s.host.k_q == nullptr) miss("the ring of its cache is too short (--mtp-window " + std::to_string(DRAFT_CELLS) + " at least)");
    }
    MoeW& m = out.moe;
    m.router = bf16("mlp.gate.weight"); m.shared_gate = bf16("mlp.shared_expert_gate.weight");
    m.sgate = q8("mlp.shared_expert.gate_proj.weight"); m.sup = q8("mlp.shared_expert.up_proj.weight"); m.sdown = q8("mlp.shared_expert.down_proj.weight");
    constexpr uint64_t BLOB = 3 * 589824;  // gate, up and down in Q4_K
    m.experts = static_cast<const uint8_t*>(d.experts_base()); m.stride = (uint32_t)(d.experts_bytes() / EXPERTS); m.code = CODE_Q4_K;
    if (!d.native_experts() || d.expert_gu_type() != TYPE_Q4_K || d.expert_d_type() != TYPE_Q4_K || !d.experts_resident() || d.experts_bytes() < EXPERTS * BLOB) miss("its experts are not on the card as Q4_K");
    if (d.hnorm_per_stream() || d.cell_floor_enabled() || d.coupled()) miss("an option of the drafter this path does not follow");
    core::MtpDrafter::DraftHeadView head;
    if (!d.draft_head_view(head) || head.type != TYPE_Q6_K || head.n <= 0) miss("the rows of its head are not plain Q6_K (STRATA_Q6_PACKED=0)");
    else { out.head = head.rows; out.rows = (uint32_t)head.n; out.names = reinterpret_cast<const uint32_t*>(head.vocab_dev); }
    return ok;
}
}  // namespace

}  // namespace strata::q4r
