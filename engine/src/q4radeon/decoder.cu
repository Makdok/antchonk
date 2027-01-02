// decoder.cu - the whole step: its memory, its launches, and the way in and out of the engine's session.
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <hip/hip_fp16.h>
#include "strata/quant/strata-quant-common.h"
#include "step.hpp"
#include "ends.cuh"
#include "draft.cuh"
#include "sieve.cuh"
#include "lean.cuh"
#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <utility>

namespace strata::q4r {
namespace {

// ---- kernels of the step as a whole ----
// What a step starts with. The host says it in its own memory, for a step whose tokens it knows; behind a step that runs, the card does (k_accept and the passes of the drafter).
// ready: the number of the step, written after the rest, but for the guesses: EMPTY until they are made.
struct Mail { uint32_t ready; int32_t pos, keep, width; uint32_t tokens[WIDEST]; uint32_t rest[4]; };
// Starts a step. Launched the ordinary way: everything of the step before has landed, and the kernels beside this one wait for its tag. One wave, a lane for each token.
__global__ void __launch_bounds__(32) k_begin(Step* step, uint32_t* tokens, uint32_t* said, uint32_t tag, Mail* mail, bool by_card, uint32_t* stop) {
#if Q4R_CARD
    Wait wait(stop, 0x160000);
    uint32_t* const m = reinterpret_cast<uint32_t*>(mail);
    const uint32_t i = threadIdx.x;
    uint32_t token;
    for (;;) {
        const uint32_t ready = fresh(m);
        token = fresh(m + 4 + (i & (WIDEST - 1)));
        if (!any_lane(ready != tag || token == EMPTY)) break;
        if (wait.over()) return;
    }
    const uint32_t pos = fresh(m + 1), keep = fresh(m + 2), width = fresh(m + 3);
    if (i >= WIDEST) return;
    if (i == 0) { put<uint32_t>(&step->pos, pos); put<uint32_t>(&step->keep, keep); put<uint32_t>(&step->width, width); }
    put<uint32_t>(&step->cell[i], pos + i);
    if (i < width) put<uint32_t>(said + ((pos + i) & (SAID - 1)), token);
    written();
    if (i == 0) put<uint32_t>(&step->tag, tag);
    put<uint32_t>(tokens + i, token);
    if (by_card) put<uint32_t>(m + 4 + i, EMPTY);  // for the next time
#endif
}
// The tokens the penalties look back at, when the host starts a step: before [n], the last one at the place pos
__global__ void __launch_bounds__(MOST_SAID) k_recall(const uint32_t* before, int n, int pos, uint32_t* said) {
    const int i = threadIdx.x;
    if (i < n) said[(pos - n + 1 + i) & (SAID - 1)] = before[i];
}
__global__ void __launch_bounds__(256) k_codewords(uint32_t* out) {
    const uint32_t i = blockIdx.x * 256 + threadIdx.x;
    if (i < 512) out[i] = iq3s_grid[i];
}

// ---- the session's layouts and the rings. pos: place of the next token ----
// [channels][n], oldest first, and a ring of rows by position
__global__ void __launch_bounds__(256) k_to_ring(const float* kept, int n, float* ring, int rows, int pos) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    for (int i = 0; i < n; ++i) ring[((pos - n + i) & (rows - 1)) * 8192 + c] = kept[c * n + i];
}
__global__ void __launch_bounds__(256) k_from_ring(float* kept, int n, const float* ring, int rows, int pos) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    for (int i = 0; i < n; ++i) kept[c * n + i] = ring[((pos - n + i) & (rows - 1)) * 8192 + c];
}
// The raw keys of the cells after the last whole block of four
__global__ void __launch_bounds__(128) k_index_in(const float* tail, float* ring, int pos) {
    for (int j = 0; j < (pos & 3); ++j) ring[(((pos & ~3) + j) & (RING - 1)) * 128 + threadIdx.x] = tail[j * 128 + threadIdx.x];
}
// and back; behind the last block the engine wants its spare key
__global__ void __launch_bounds__(128) k_index_out(float* tail, const float* ring, float* pooled, const float* dead, int32_t* block_pos, int pos) {
    const int d = threadIdx.x;
    for (int j = 0; j < (pos & 3); ++j) tail[j * 128 + d] = ring[(((pos & ~3) + j) & (RING - 1)) * 128 + d];
    if (pos < 4) return;
    pooled[(size_t)(pos >> 2) * 128 + d] = dead[d];
    if (d == 0) *block_pos = (pos & ~3) - 4;
}
// The first tokens of a step go into the recurrent state, as in k_gdn_step. One group = 256 places of the matrices.
__global__ void __launch_bounds__(256) k_state_add(float* state, Replay r, int tokens) {
    const uint32_t i = blockIdx.x * 256 + threadIdx.x, j = i & 127, head = (i >> 7) & 31, n = i >> 12;
    float s = state[i];
    for (int t = 0; t < tokens; ++t) s = fmaf(r.k[t * 2048 + (head & 15) * 128 + n], r.d[t * 4096 + head * 128 + j], r.g[t * 32 + head] * s);
    state[i] = s;
}

template <class F> void each_dense(const ModelRefs& m, F f) {  // f(matrix, layer): those of the model, without the drafter's
    int l = 0;
    const auto go = [&](const Dense& d) { f(d, l); };
    for (const LayerRefs& w : m.layers) {
        each_dense(w.hc[0], OF_READ, go); each_dense(w.hc[1], OF_READ_2, go); each_dense(w.moe, go);
        if (w.attention) each_dense(w.qsa, go); else each_dense(w.gdn, go);
        ++l;
    }
    each_dense(m.head_hc, OF_READ, go);
}

// The memory of the host the card reads and writes during a step: two steps can be on their way
struct HostSide {
    Mail mail[2];
    volatile uint32_t picked[2][16];  // what the model chose behind the tokens of the step, and from GUESSES on those of the drafter behind it
    float rows[2][WIDEST][2048];      // the n-gram rows: EMPTY until they are known
    uint32_t said[MOST_SAID];         // what the penalties look back at when the host starts a step
};
constexpr int GUESSES = 8;
constexpr size_t LEFT_FREE = (size_t)128 << 20;  // behind the copies of the heads, of what the engine counts as free. Under Windows that is what Windows grants to it, some 770 MiB less than what is there
constexpr uint32_t EVE = 0xFF000000u;  // the counts of the loads (Turn) go round every 14,000 steps or so. They start some fifty steps before that, so that every run goes through it
}  // namespace

#ifdef Q4R_STAMPS
// A build for the timeline: every group of a few steps notes its life (kit.cuh, Wait). STRATA_Q4R_TIMES=<path>: <path>.txt gets the launches {step, name, groups, number of the next turn, layer}, <path>.bin
// the records; STRATA_Q4R_TIMES_AT: the first of these steps.
struct Timeline {
    static constexpr uint32_t STEPS = 6, MOST = 1u << 19;
    const char* path = std::getenv("STRATA_Q4R_TIMES");
    uint32_t at = std::getenv("STRATA_Q4R_TIMES_AT") ? (uint32_t)std::atoi(std::getenv("STRATA_Q4R_TIMES_AT")) : 100, *table = nullptr, tag = 0;
    std::FILE* list = nullptr;
    Ctx* c = nullptr;
    static void note(void* me, const char* name, int groups) { const Timeline& t = *static_cast<Timeline*>(me); std::fprintf(t.list, "%u\t%s\t%d\t%u\t%d\n", t.tag, name, groups, t.c->number, t.c->layer); }
    void step(Ctx& ctx, hipStream_t st, uint32_t* stop, uint32_t now) {  // before the launches of step `now`
        tag = now; c = &ctx;
        if (path == nullptr || (now != at && now != at + STEPS)) return;
        (void)hipStreamSynchronize(st);
        uint64_t where = 0;
        if (now == at) {
            const uint32_t head[4] = {0, MOST, 0, 0};
            if (hipMalloc(&table, 16 + (size_t)MOST * 64) != hipSuccess) { path = nullptr; return; }
            (void)hipMemcpy(table, head, 16, hipMemcpyHostToDevice);
            list = std::fopen((std::string(path) + ".txt").c_str(), "w");
            where = (uint64_t)table; ctx.mark = note; ctx.mark_arg = this;
        }
        (void)hipMemcpy(stop + 2, &where, 8, hipMemcpyHostToDevice);
        if (now == at) return;
        ctx.mark = nullptr; std::fclose(list); path = nullptr;
        uint32_t n = 0;
        (void)hipMemcpy(&n, table, 4, hipMemcpyDeviceToHost);
        std::vector<uint32_t> r((size_t)std::min(n, MOST) * 16);
        (void)hipMemcpy(r.data(), table + 4, r.size() * 4, hipMemcpyDeviceToHost);
        if (std::FILE* f = std::fopen((std::string(path_kept) + ".bin").c_str(), "wb")) { std::fwrite(r.data(), 4, r.size(), f); std::fclose(f); }
        (void)hipFree(table);
    }
    const char* path_kept = path;
};
#endif

struct Decoder::Inside {
    ModelRefs m{};
    hipStream_t st = nullptr;
    hipEvent_t sent[8] = {};       // to send the launches to the card
    uint32_t sends = 0;
    std::vector<void*> held;       // on the card
    size_t taken = 0;
    bool live = false;
    bool lean = false;  // the steps read the dense matrices on fewer bits (lean.cuh)
    std::bitset<LAYERS * 9 + 1> packed;  // which of them stand so in the memory now, as each_dense() counts
    // A step. turn: its arena, its place on the host's side; replay: where it leaves what its tokens do to the recurrent states; pos: of its first token; far: its places are those of a
    // long context. That is settled when it is launched, for the largest place it can have: it may end up with a context a little shorter than MOST_CELLS
    struct Flight { int T = 0, turn = 0, replay = 0; uint32_t tag = 0; int64_t pos = 0; bool far = false; };
    Flight now, next, past;        // the step whose tokens are known; the one behind it, T == 0: none; the one before it, as long as undo() can go back to it
    int kept = 0;                  // how many tokens of `now` stay
    struct Owed { int replay = 0, tokens = 0; } owed;  // the tokens of the step before it that stay, while the recurrent states are still without them: the next step adds them
    bool over = true;              // the card has chosen behind its tokens, and the host has read it
    uint32_t tags = 0;             // the number of the last step launched

    struct Arena { uint8_t* bytes; uint32_t* words; size_t nb = 0, nw = 0; } arena[2];  // nb, nw: used, and not filled again yet
    uint32_t* tidy = nullptr; size_t nt = 0;  // the places that their readers empty
    Layout lay[2][WIDEST + 1][2];  // [arena][tokens][long context]
    Step *step = nullptr, *passes = nullptr;  // passes [2][PASSES]: those of the drafter
    Mail* mail = nullptr;          // [2]
    uint32_t *stop = nullptr, *codewords = nullptr, *loads = nullptr, *said = nullptr;
    std::vector<Replay> replay[3]; // those of `now` and of the step before it, and one for the next step
    std::vector<QsaState> index;
    float *ple_ring = nullptr, *high = nullptr, *draft_high = nullptr;  // high [WIDEST][rows]: the head of a step starts when that of the step before is done. draft_high [rows of its head], the same
    Sieve sieve, draft_sieve;
    Mixed input[2];                // what the head has read in each of the two steps
    uint32_t *near = nullptr, *found = nullptr;  // [WIDEST][rows], [WIDEST][FOUND][2]
    HostSide *host = nullptr, *host_card = nullptr;  // the same memory, for the host and for the card
    float theta_scale = 0.f;
    uint32_t guess_rows = 0;       // the places of the drafter are cut for these; 0: there are none
    Draw how;
    Ctx c{};
#ifdef Q4R_STAMPS
    Timeline times;
#endif

    template <class V> bool take(V*& p, size_t n, std::string& err) {
        const size_t b = (n * sizeof(V) + 4095) & ~(size_t)4095;
        void* q = nullptr;
        if (hipMalloc(&q, b) != hipSuccess) { err = "q4radeon: no memory left on the card (" + std::to_string(b >> 20) + " MiB more wanted)"; return false; }
        held.push_back(q); taken += b; p = static_cast<V*>(q);
        return true;
    }
    Layout lay_out(Carver v, int n, bool long_context) {
        Layout l{};
        for (const LayerRefs& r : m.layers) l.p.push_back(v.layer(n, r.attention, long_context ? (int)m.cells : 0));
        l.tokens = v.w(WIDEST); l.picked = v.w(WIDEST); l.rope = v.w((size_t)n * 64); l.ngram = v.w((size_t)n * 2048); l.proj = v.w((size_t)n * 2 * 10240); l.rows = v.w((size_t)n * 8192);
        l.first = v.streams(n); l.in = v.streams(n); l.low = v.w((size_t)n * 4 * LOW_STRIDE); l.mix = {v.b((size_t)n * 2048), v.w((size_t)n * 64), v.w((size_t)n * 2048)};
        l.best = v.w((size_t)n * ((m.rows + 31) / 32) * 2); l.bar = v.w((size_t)n * 4); l.counts = v.w((size_t)n * 4); l.order = v.w(2 * WIDEST);
        if (m.draft.rows) for (int j = 0; j < PASSES; ++j) l.d[j] = v.draft(j == 0 ? n : 1, m.draft.rows);
        l.nb = v.nb; l.nw = v.nw; l.nt = v.nt;
        return l;
    }
    bool good(hipError_t e, const char* what, std::string& err) {
        if (e != hipSuccess) err = std::string("q4radeon: ") + what + ": " + hipGetErrorString(e);
        return e == hipSuccess;
    }
    void push() { const hipError_t e = hipEventRecord(sent[sends++ & 7], st); if (e != hipSuccess && c.err == hipSuccess) c.err = e; }
    void clear(Arena& a, int groups) {
        if (a.nb + a.nw) c.go("empty places", k_clear, groups, 256, (uint32_t*)a.bytes, (uint32_t)(a.nb / 4), a.words, (uint32_t)a.nw);
        a.nb = a.nw = 0;
    }
    bool fill(std::string& err) {  // everything as before the first step
        hipError_t e = hipMemsetAsync(stop, 0, 64, st);
        auto go = [&](hipError_t x) { if (e == hipSuccess) e = x; };
        go(hipMemsetAsync(mail, 0xFF, 2 * sizeof(Mail), st));
        go(launch(false, st, k_codewords, 2, 256, codewords));
        go(hipMemsetAsync(loads, 0, 64, st));
        go(hipMemsetD32Async(loads, (int)EVE, 3, st));
        go(hipMemsetAsync(said, 0xFF, SAID * sizeof(uint32_t), st));
        c.st = st; c.beside = false; c.err = hipSuccess;
        for (Arena& a : arena) clear(a, 1024);
        c.go("empty places", k_clear, 1024, 256, nullptr, 0u, tidy, (uint32_t)nt);
        go(c.err);
        go(hipStreamSynchronize(st));
        c.number = c.experts = EVE / 8; live = false; now = next = past = Flight{}; owed = Owed{}; kept = 0; over = true;
        return good(e, "first fill", err);
    }
    void bind(const ModelRefs& refs) {  // the weights and the session are where `refs` says; the rings are ours, and so are the gates of the drafter, and its other dense matrices when they are on fewer bits
        std::vector<float*> rings;
        for (const LayerRefs& r : m.layers) rings.push_back(r.gdn.ring);
        const DraftW own = m.draft;
        m = refs;
        DraftW& w = m.draft;
        if (refs.draft.rows != guess_rows) w = DraftW{};  // no places for it
        else { w.hc[0] = own.hc[0]; w.hc[1] = own.hc[1]; w.mixer = own.mixer; }
        if (w.rows && lean) {
            w.streams = own.streams; w.token = own.token;
            w.qsa.q = own.qsa.q; w.qsa.k = own.qsa.k; w.qsa.v = own.qsa.v; w.qsa.out = own.qsa.out;
            w.moe.sgate = own.moe.sgate; w.moe.sup = own.moe.sup; w.moe.sdown = own.moe.sdown;
        }
        for (int l = 0; l < LAYERS; ++l) { m.layers[l].gdn.ring = rings[l]; index[l].kv = refs.layers[l].kv; index[l].pooled = refs.layers[l].pooled; }
    }
    hipError_t add(const Owed& o) {  // tokens into the recurrent states
        hipError_t e = hipSuccess;
        for (int l = 0; l < LAYERS && o.tokens > 0 && e == hipSuccess; ++l) if (!m.layers[l].attention) e = launch(false, st, k_state_add, 2048, 256, m.layers[l].gdn.state, replay[o.replay][l], o.tokens);
        return e;
    }
    bool make_gates(std::string& err) {  // the reads of the drafter as Q8_0 rows
        DraftW& w = m.draft;
        HyperW* const to[3] = {&w.hc[0], &w.hc[1], &w.mixer};
        constexpr uint32_t BLOCKS[3] = {CONV / 32 * LOW, CONV / 32 * LOW, CONV / 32 * STREAMS};
        hipError_t e = hipSuccess;
        for (int i = 0; i < 3; ++i) {
            const uint8_t** const rows[3] = {&to[i]->down, &to[i]->up, &to[i]->inject};
            for (int k = 0; k < 3; ++k) {
                uint8_t* q = nullptr;
                if (w.gates[i][k] && !take(q, (size_t)BLOCKS[k] * 34, err)) return false;
                if (q && e == hipSuccess) e = launch(false, st, k_to_q8, 256, 256, w.gates[i][k], q, BLOCKS[k]);
                *rows[k] = q;
            }
        }
        return good(e, "the drafter's gates", err);
    }
    bool make_lean(std::string& err) {  // the dense matrices of the drafter on fewer bits: copies, since the engine's own drafter may read them at any time
        DraftW& w = m.draft;
        hipError_t e = hipSuccess;
        const auto go = [&](hipError_t x) { if (e == hipSuccess) e = x; };
        const auto here = [&](const Dense& d) { go(round_dense(false, st, d)); go(pack_dense(false, st, d, false)); };
        const auto copy = [&](const uint8_t*& p, Dense d) {
            uint8_t* q = nullptr;
            const size_t bytes = (size_t)d.rows * d.wide * 272;
            if (!take(q, bytes, err)) return false;
            go(hipMemcpyAsync(q, p, bytes, hipMemcpyDeviceToDevice, st));
            d.w = p = q;
            here(d);
            return true;
        };
        for (const HyperW* h : {&w.hc[0], &w.hc[1], &w.mixer}) each_dense(*h, OF_READ, here);  // these are ours already
        const Dense square{nullptr, N, N / 256, OF_MIXER}, keys{nullptr, 512, N / 256, OF_MIXER}, hidden{nullptr, HIDDEN, N / 256, OF_EXPERTS, true};
        return copy(w.streams, square) && copy(w.token, square) && copy(w.qsa.q, {nullptr, 8192, N / 256, OF_MIXER}) && copy(w.qsa.k, keys) && copy(w.qsa.v, keys) &&
               copy(w.qsa.out, {nullptr, N, 4096 / 256, OF_OUTPUT}) && copy(w.moe.sgate, hidden) && copy(w.moe.sup, hidden) && copy(w.moe.sdown, {nullptr, N, HIDDEN / 256, OF_SHARED}) &&
               good(e, "the drafter's matrices", err);
    }
    // Those of the model change their layout where they are: for the steps, or back to that of the file for whoever else reads them. A few ms
    bool pack(bool on, std::string& err) {
        if (!lean) return true;
        hipError_t e = hipSuccess;
        bool beside = false;  // the first one waits for all that came before
        size_t n = 0;
        each_dense(m, [&](const Dense& d, int) { if (const size_t i = n++; e == hipSuccess && packed[i] != on && (e = pack_dense(std::exchange(beside, true), st, d, !on)) == hipSuccess) packed[i] = on; });
        if (!on && beside) { const hipError_t end = hipStreamSynchronize(st); if (e == hipSuccess) e = end; }  // who reads them next may not wait for launches without a barrier
        return good(e, "the layout of the dense matrices", err);
    }
    bool make_sieve(const uint8_t* head, uint32_t rows, size_t free_bytes, Sieve& s, std::string& err) {  // none when it would leave too little
        const size_t groups = (rows + 63) / 64, blocks = (rows + 31) / 32;
        if (rows == 0 || taken + groups * COARSE_GROUP + (rows + blocks) * sizeof(float) + LEFT_FREE > free_bytes) return true;
        uint8_t* coarse; float *error, *most;
        if (!take(coarse, groups * COARSE_GROUP, err) || !take(error, rows, err) || !take(most, blocks, err)) return false;
        s = {coarse, error, most};
        return good(launch(false, st, k_coarse, (int)groups, 256, head, rows, coarse, error, most), "the copy of a head", err);
    }
    template <class F> static void with_width(int n, F f) {
        switch (n) {
            case 1: f(std::integral_constant<int, 1>{}); break;
            case 2: f(std::integral_constant<int, 2>{}); break;
            case 3: f(std::integral_constant<int, 3>{}); break;
            case 4: f(std::integral_constant<int, 4>{}); break;
            case WIDEST: f(std::integral_constant<int, WIDEST>{}); break;
        }
    }
    template <class F> void with_kernels(int n, F f) const {  // f(how many tokens, the dense matrices are on fewer bits)
        with_width(n, [&](auto w) { if (lean) f(w, std::true_type{}); else f(w, std::false_type{}); });
    }
    // Behind the step `now`: which of its tokens hold, and the guesses for the step f. When they are known the drafter only takes the tokens into its cache
    void launch_drafts(const Flight& f, const int32_t* guesses) {
        const int T = now.T, cells = (int)(now.pos + T);  // as far as `now` may bring it
        const Layout& l = lay[now.turn][T][now.far];
        Step* const mine = passes + now.turn * PASSES;
        uint32_t *const card = reinterpret_cast<uint32_t*>(mail + f.turn), *const out = const_cast<uint32_t*>(host_card->picked[now.turn]) + GUESSES;
        const Ctx kept_ctx = c;
        Known known;
        for (int i = 1; i < WIDEST; ++i) known.t[i - 1] = i >= f.T ? 0u : guesses ? (uint32_t)guesses[i - 1] : EMPTY;
        c.go("accept", k_accept, 1, 32, l.picked, l.tokens, T, step, now.tag, f.tag, card, f.T, known, mine, l.order, said, c.stop);
        for (int j = 0; j < (guesses ? 1 : f.T - 1); ++j) {
            DraftView v{m, c, l.d[j], j == 0 ? l.in.r : l.d[j - 1].end.r, j == 0 ? l.order : nullptr, j == 0 ? l.order + T : card + 4 + j, card + 5 + j, out + j, how, said, draft_sieve, draft_high, theta_scale, cells + j};
            c.step = mine + j;
            with_kernels(j == 0 ? T : 1, [&](auto w, auto form) {
                draft_front<decltype(w)::value, decltype(form)::value>(v, guesses != nullptr);
                if (!guesses) draft_rest<decltype(form)::value>(v);
            });
        }
        c.step = kept_ctx.step; c.tag = kept_ctx.tag;
    }
};

Decoder::Decoder() : in_(new Inside) {}
Decoder::~Decoder() {
    Inside& d = *in_;
    std::string nobody;
    (void)d.pack(false, nobody);
    if (d.st) (void)hipStreamSynchronize(d.st);
    for (void* p : d.held) (void)hipFree(p);
    if (d.host) (void)hipHostFree(d.host);
    for (hipEvent_t e : d.sent) if (e) (void)hipEventDestroy(e);
}
size_t Decoder::bytes() const { return in_->taken; }
bool Decoder::live() const { return in_->live; }
int64_t Decoder::pos() const { return in_->now.pos + in_->kept; }
int64_t Decoder::cells() const { return in_->m.cells; }
bool Decoder::drafter() const { return in_->m.draft.rows != 0; }
float* Decoder::ngrams() { return in_->host->rows[(in_->next.T ? in_->next : in_->now).turn][0]; }
bool Decoder::sieve() const { return in_->sieve.coarse != nullptr; }
bool Decoder::logits(float* to, std::string& err) {
    Inside& d = *in_;
    const Inside::Flight& f = d.over ? d.now : d.past;  // the last step the host has read: when the next one runs already, the one before it
    const Mixed& in = d.input[f.turn];
    const int groups = (int)((d.m.rows + 31) / 32);
    d.c.err = hipSuccess; d.c.beside = false;
    for (int t = 0; t < f.T; ++t) d.c.go("head", k_head<1>, groups, 256, d.m.head, Mixed{in.x + t * N, in.s + t * 64, nullptr}, d.m.rows, to + (size_t)t * d.m.rows, nullptr, d.c.turn(groups), d.c.stop);
    return d.good(d.c.err, "the logits", err);
}

double Decoder::shared_experts() const {
    uint32_t n = 0;
    if (in_->loads == nullptr || hipStreamSynchronize(in_->st) != hipSuccess || hipMemcpy(&n, in_->loads + 3, 4, hipMemcpyDeviceToHost) != hipSuccess) return 0;
    return n / 192.0;  // places in the line: 16 groups for its first half, 8 for the second one, of eight waves
}

bool Decoder::init(const ModelRefs& refs, void* stream, size_t free_bytes, std::string& err) {
    Inside& d = *in_;
    d.m = refs; d.guess_rows = refs.draft.rows; d.lean = refs.lean; d.st = static_cast<hipStream_t>(stream); d.theta_scale = powf(1e7f, -2.f / 64.f);
    if (d.m.layers.size() != (size_t)LAYERS || refs.rows > MOST_GROUPS * 32u) { err = "q4radeon: not the 40 layers of Qwen4-35B-A3B"; return false; }
    const bool can_far = refs.cells > MOST_CELLS;
    size_t nb = 0, nw = 0;
    for (int f = 0; f <= (int)can_far; ++f) { const Layout l = d.lay_out(Carver{}, WIDEST, f != 0); nb = std::max(nb, l.nb); nw = std::max(nw, l.nw); d.nt = std::max(d.nt, l.nt); }
    if (!d.take(d.tidy, d.nt, err)) return false;
    for (int a = 0; a < 2; ++a) {
        if (!d.take(d.arena[a].bytes, nb, err) || !d.take(d.arena[a].words, nw, err)) return false;
        d.arena[a].nb = nb; d.arena[a].nw = nw;  // all of it, the first time
        for (int T = 1; T <= WIDEST; ++T) for (int f = 0; f <= (int)can_far && has_width(T); ++f) d.lay[a][T][f] = d.lay_out(Carver{d.arena[a].bytes, d.arena[a].words, d.tidy}, T, f != 0);
    }
    if (!d.take(d.step, 1, err) || !d.take(d.passes, 2 * PASSES, err) || !d.take(d.mail, 2, err) || !d.take(d.stop, 16, err) || !d.take(d.codewords, 512, err) || !d.take(d.loads, 16, err) || !d.take(d.said, SAID, err)) return false;
    if (!d.take(d.ple_ring, (size_t)PLE_RING * 8192, err) || !d.take(d.high, (size_t)WIDEST * refs.rows, err) || !d.take(d.near, (size_t)WIDEST * refs.rows, err) || !d.take(d.found, (size_t)WIDEST * FOUND * 2, err)) return false;
    if (refs.draft.rows && !d.take(d.draft_high, refs.draft.rows, err)) return false;
    for (Mixed& in : d.input) if (!d.take(in.x, (size_t)WIDEST * N, err) || !d.take(in.s, (size_t)WIDEST * 64, err)) return false;
    d.index.resize(LAYERS);
    for (auto& r : d.replay) r.resize(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        LayerRefs& w = d.m.layers[l];
        if (w.attention) {
            if (!d.take(d.index[l].ring, (size_t)RING * 128, err)) return false;
            continue;
        }
        if (!d.take(w.gdn.ring, (size_t)RING * 8192, err)) return false;
        for (auto& r : d.replay) if (!d.take(r[l].k, (size_t)WIDEST * 2048, err) || !d.take(r[l].d, (size_t)WIDEST * 4096, err) || !d.take(r[l].g, (size_t)WIDEST * 32, err)) return false;
    }
    for (hipEvent_t& e : d.sent) if (!d.good(hipEventCreateWithFlags(&e, hipEventDisableTiming), "events", err)) return false;
    void* host = nullptr;
    if (!d.good(hipHostMalloc(&host, sizeof(HostSide), hipHostMallocMapped), "host memory", err)) return false;
    d.host = static_cast<HostSide*>(host);
    std::memset(host, 0, sizeof(HostSide));
    if (!d.good(hipHostGetDevicePointer((void**)&d.host_card, host, 0), "host memory", err)) return false;
    d.bind(refs);
    return (refs.draft.rows == 0 || (d.make_gates(err) && (!d.lean || d.make_lean(err)))) && d.make_sieve(refs.head, refs.rows, free_bytes, d.sieve, err) && d.make_sieve(refs.draft.head, refs.draft.rows, free_bytes, d.draft_sieve, err) && d.fill(err);
}

bool Decoder::load(const ModelRefs& refs, int64_t pos, std::string& err) {
    Inside& d = *in_;
    if (refs.layers.size() != (size_t)LAYERS || refs.cells > d.m.cells || refs.rows != d.m.rows) { err = "q4radeon: another model or a longer context than at the start"; return false; }
    const int64_t cells = d.m.cells;  // the places were cut for these
    d.bind(refs); d.m.cells = cells;
    hipError_t e = hipSuccess;
    auto go = [&](hipError_t x) { if (e == hipSuccess) e = x; };
    for (int l = 0; l < LAYERS; ++l) {
        const LayerRefs& w = d.m.layers[l];
        if (w.attention) go(launch(false, d.st, k_index_in, 1, 128, w.tail, d.index[l].ring, (int)pos));
        else go(launch(false, d.st, k_to_ring, 32, 256, w.conv, 3, w.gdn.ring, RING, (int)pos));
    }
    go(launch(false, d.st, k_to_ring, 32, 256, d.m.ple_hist, 9, d.ple_ring, PLE_RING, (int)pos));
    d.now.T = 0; d.now.pos = pos; d.next = d.past = Inside::Flight{}; d.owed = Inside::Owed{}; d.kept = 0; d.over = true;
    d.live = d.good(e, "taking the state", err) && d.pack(true, err);
    if (std::string again; !d.live) (void)d.pack(false, again);
    return d.live;
}

bool Decoder::round(const ModelRefs& refs, const std::vector<float>& known, void* stream, std::string& err) {
    hipStream_t st = static_cast<hipStream_t>(stream);
    float* k = nullptr;
    bool beside = false;
    hipError_t e = hipMalloc(&k, known.size() * sizeof(float));
    if (e == hipSuccess) e = hipMemcpy(k, known.data(), known.size() * sizeof(float), hipMemcpyHostToDevice);
    each_dense(refs, [&](const Dense& d, int layer) { if (e == hipSuccess) e = round_dense(std::exchange(beside, true), st, d, k + 3 * input_at(layer, d.from)); });
    const hipError_t end = hipStreamSynchronize(st);
    if (e == hipSuccess) e = end;
    if (k) (void)hipFree(k);
    if (e != hipSuccess) err = std::string("q4radeon: rounding the dense matrices: ") + hipGetErrorString(e);
    return e == hipSuccess;
}

bool Decoder::store(std::string& err) {
    Inside& d = *in_;
    if (!d.live) return d.pack(false, err);
    int32_t nobody[WIDEST];
    if (!d.over && !wait(nobody, err)) return false;
    hipError_t e = hipSuccess;
    auto go = [&](hipError_t x) { if (e == hipSuccess) e = x; };
    const int at = (int)pos();
    go(d.add(d.owed)); go(d.add({d.now.replay, d.kept}));
    for (int l = 0; l < LAYERS; ++l) {
        const LayerRefs& w = d.m.layers[l];
        if (w.attention) { go(launch(false, d.st, k_index_out, 1, 128, w.tail, d.index[l].ring, w.pooled, w.dead, w.block_pos, at)); continue; }
        go(launch(false, d.st, k_from_ring, 32, 256, w.conv, 3, w.gdn.ring, RING, at));
    }
    go(launch(false, d.st, k_from_ring, 32, 256, d.m.ple_hist, 9, d.ple_ring, PLE_RING, at));
    d.live = false;
    const bool given = d.good(e, "giving the state back", err);
    return d.pack(false, err) && given;
}

bool Decoder::start(int T, const int32_t* tokens, float* logits, const std::function<void(int)>& between, std::string& err) { return launch_step(T, tokens, nullptr, LAYERS, logits, between, err); }
bool Decoder::follow(int T, const int32_t* guesses, std::string& err) { return launch_step(T, nullptr, guesses, LAYERS, nullptr, [](int) {}, err); }

// Windows keeps launches back until there are 256 of them, or until somebody asks. Recording an event asks, and nothing waits: the next launches still run beside those already there (probes/submit.hip).
// hipStreamQuery asks too, but then the runtime lets everything it has sent come to its end before it goes on: the card is idle for 0.13 to 0.34 ms, and a kernel that waits for one launched later
// waits for ever. Linux sends each launch at once, and there an event is a barrier: only behind the last launch of a step, for WSL, which keeps them back too.
#ifdef _WIN32
constexpr bool KEPT_BACK = true;
#else
constexpr bool KEPT_BACK = false;
#endif
bool Decoder::launch_step(int T, const int32_t* tokens, const int32_t* guesses, int layers, float* logits, const std::function<void(int)>& between, std::string& err) {
    Inside& d = *in_;
    const bool by_card = tokens == nullptr;
    if (!d.live || !has_width(T) || d.next.T || (by_card ? d.now.T == 0 || (T > 1 && !drafter()) || (guesses == nullptr && T - 1 > PASSES) : !d.over)) { err = "q4radeon: a step of " + std::to_string(T) + " tokens out of turn"; return false; }
    const int64_t most = by_card ? d.now.pos + d.now.T : pos();  // the largest place its first token can have
    if (most + T > d.m.cells) { err = "q4radeon: the context is full"; return false; }
    const Inside::Flight before = d.now;
    const Inside::Owed sure = d.owed;  // they go into the states with this step
    int replay = 0;
    while (replay == before.replay || replay == sure.replay) ++replay;
    const Inside::Flight f{T, 1 - before.turn, replay, ++d.tags, most, most + T > MOST_CELLS};
    for (volatile uint32_t& p : d.host->picked[f.turn]) p = EMPTY;
    std::memset(d.host->rows[f.turn], 0xFF, (size_t)T * sizeof(d.host->rows[f.turn][0]));
    if (by_card) { d.next = f; d.owed = Inside::Owed{}; }  // take() will say how many tokens of `now` stay
    else {
        Mail& m = d.host->mail[f.turn];
        m.pos = (int32_t)f.pos; m.keep = d.kept; m.width = T;
        for (int t = 0; t < WIDEST; ++t) m.tokens[t] = t < T ? (uint32_t)tokens[t] : 0u;
        _mm_sfence();
        *(volatile uint32_t*)&m.ready = f.tag;
        d.owed = {before.replay, d.kept}; d.past = Inside::Flight{}; d.now = f; d.kept = 0; d.over = false;
    }
    _mm_sfence();
    between(0);
    Ctx& c = d.c;
    c.st = d.st; c.beside = true; c.codewords = d.codewords; c.stop = d.stop; c.loads = d.loads; c.err = hipSuccess;
#ifdef Q4R_STAMPS
    d.times.step(c, d.st, d.stop, f.tag);
#endif
    if (by_card) d.launch_drafts(f, guesses);
    c.step = d.step; c.tag = f.tag;
    const Layout& l = d.lay[f.turn][T][f.far];
    c.beside = false;
    d.clear(d.arena[f.turn], 256);  // only behind undo()
    if (!by_card && d.how.last_n > 0) c.go("recall", k_recall, 1, MOST_SAID, d.host_card->said, d.how.last_n, (int)f.pos, d.said);
    c.go("begin", k_begin, 1, 32, d.step, l.tokens, d.said, c.tag, by_card ? d.mail + f.turn : d.host_card->mail + f.turn, by_card, c.stop);
    c.beside = true;
    d.clear(d.arena[before.turn], 256);
    d.arena[f.turn].nb = l.nb; d.arena[f.turn].nw = l.nw;
    StepView v{d.m, c, l, d.replay[sure.replay], d.replay[before.replay], d.replay[f.replay], sure.tokens, d.index, d.ple_ring, d.theta_scale, (int)(most + T), const_cast<uint32_t*>(d.host_card->picked[f.turn]), d.how, d.said,
               d.sieve, d.high, d.near, d.found, d.input[f.turn], layers};
    d.with_kernels(T, [&](auto w, auto form) {
        constexpr int W = decltype(w)::value;
        constexpr bool LEAN = decltype(form)::value;
        first_half<W, LEAN>(v);
        for (int i = 1; i < layers; ++i) {
            between(i);
            if (KEPT_BACK && i % 10 == 1) d.push();
            layer<W, LEAN>(v, i, d.host_card->rows[f.turn][0]);
        }
        between(LAYERS);
        if (layers == LAYERS) last_part<W, LEAN>(v, logits);
    });
    d.push();
    return d.good(c.err, "launching", err);
}

bool Decoder::seen(const volatile uint32_t& word, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t n = 1; word == EMPTY; ++n) {
        _mm_pause();
        if ((n & 0xFFFu) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) break;
    }
    if (word != EMPTY) return true;
    Inside& d = *in_;  // a stage gave up, or the card is lost
    const Inside::Flight f = d.now;
    uint32_t who = 0;
    hipError_t e = hipStreamSynchronize(d.st);
    if (e == hipSuccess) e = hipMemcpy(&who, d.stop, 4, hipMemcpyDeviceToHost);
    if (e == hipSuccess && who == 0 && word != EMPTY) return true;  // late, but it came
    char text[128]; std::snprintf(text, sizeof text, "q4radeon: step %u of %d tokens at %lld never ended (stage %x, group %u, %s)", f.tag, f.T, (long long)f.pos, who >> 16, who & 0xFFFFu, hipGetErrorString(e));
    err = text;
    const Layout& all = d.lay[0][WIDEST][d.m.cells > MOST_CELLS];
    for (Inside::Arena& r : d.arena) { r.nb = all.nb; r.nw = all.nw; }
    std::string again; (void)d.fill(again);
    (void)d.pack(false, again);
    return false;
}

bool Decoder::wait(int32_t* picked, std::string& err) {
    Inside& d = *in_;
    const volatile uint32_t* const got = d.host->picked[d.now.turn];
    for (int t = 0; t < d.now.T; ++t) {
        if (!seen(got[t], err)) return false;
        picked[t] = got[t] == NO_NUMBER ? -1 : (int32_t)got[t];
    }
    d.over = true;
    return true;
}
bool Decoder::guess(int i, int32_t& token, std::string& err) {
    const volatile uint32_t& got = in_->host->picked[in_->now.turn][GUESSES + i];
    if (!seen(got, err)) return false;
    token = got == NO_NUMBER ? 0 : (int32_t)got;
    return true;
}

void Decoder::draw(const Draw& how, const int32_t* before) {
    in_->how = how;
    in_->how.top_k = how.top_k < 0 || how.top_k > MOST_DRAWN ? MOST_DRAWN : how.top_k;
    in_->how.last_n = before ? std::clamp(how.last_n, 0, MOST_SAID) : 0;
    for (int i = 0; i < in_->how.last_n; ++i) in_->host->said[i] = (uint32_t)before[i];
}
void Decoder::keep(int n) { in_->kept = std::clamp(n, 0, in_->now.T); }
void Decoder::take(int n) {
    Inside& d = *in_;
    if (d.next.T == 0) return keep(n);
    d.past = d.now; d.now = d.next; d.next = Inside::Flight{};
    d.owed = {d.past.replay, n}; d.now.pos = d.past.pos + n; d.kept = 0; d.over = false;
}
bool Decoder::undo(int n, std::string& err) {
    Inside& d = *in_;
    int32_t nobody[WIDEST];
    if (d.past.T == 0) { err = "q4radeon: nothing to go back to"; return false; }
    if (!d.over && !wait(nobody, err)) return false;
    d.now = d.past; d.past = Inside::Flight{}; d.owed = Inside::Owed{};  // the states have all that came before it since the step behind it ran
    keep(n);
    return true;
}

bool Decoder::guesses_alone(int n, std::string& err) {
    Inside& d = *in_;
    if (!d.live || d.now.T == 0 || d.next.T || !drafter() || n > PASSES) { err = "q4radeon: guesses out of turn"; return false; }
    const int turn = 1 - d.now.turn;
    d.c.err = hipSuccess;
    d.launch_drafts(Inside::Flight{n + 1, turn, 0, EMPTY - 2, d.now.pos}, nullptr);
    d.push();
    return d.good(d.c.err, "launching the guesses", err) && d.good(hipMemsetAsync(d.mail + turn, 0xFF, sizeof(Mail), d.st), "emptying the mail", err);
}

bool Decoder::part(int T, const int32_t* tokens, int layers, const float* ngrams_of, std::string& err) {
    Inside& d = *in_;
    const Inside::Flight now = d.now;  // the state stays the one behind that step: this one writes only a part of the next
    const int kept = d.kept;
    if (!d.good(d.add(std::exchange(d.owed, Inside::Owed{})), "the recurrent states", err)) return false;  // in all the layers, not only in those of this step
    if (!launch_step(T, tokens, nullptr, layers, nullptr, [&](int i) { if (i == 0) std::memcpy(ngrams(), ngrams_of, (size_t)T * 8192); }, err)) return false;
    d.now = now; d.past = Inside::Flight{}; d.owed = Inside::Owed{}; d.kept = kept; d.over = true;
    uint32_t who = 0;
    hipError_t e = hipStreamSynchronize(d.st);
    if (e == hipSuccess) e = hipMemcpy(&who, d.stop, 4, hipMemcpyDeviceToHost);
    if (who != 0) { err = "q4radeon: a part of " + std::to_string(layers) + " layers never ended"; return false; }
    return d.good(e, "a part of a step", err);
}

}  // namespace strata::q4r
