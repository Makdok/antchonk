// shapes.hpp - the sizes of Qwen4-35B-A3B, where its weights are, and the places its stages hand over to each other. Shared by the kernels and the host.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::q4r {

constexpr int N = 2048, STREAMS = 4, LOW = 256, LAYERS = 40;   // width, hyper-connection streams, their low rank
constexpr int KEYS = 128, KEY_HEADS = 16, HEADS = 32;           // recurrence: one 128 x 128 matrix per value head, two value heads per key head
constexpr int CONV = 8192, RING = 32;                           // channels of its convolution, and how many past inputs are kept (by position, modulo RING): the last three, and two steps of eight
constexpr int EXPERTS = 256, CHOSEN = 8, HIDDEN = 512;
constexpr int WIDEST = 8;                                       // tokens per step, at most: 1 to 4, or 8 when a passage is copied
constexpr bool has_width(int T) { return (T >= 1 && T <= 4) || T == WIDEST; }
constexpr int PASSES = 3;                                       // of the drafter behind a step, at most: a guess each
constexpr int LOT = 4;                                          // so many tokens of a step share the experts they read: a mask has a bit for each of their choices
constexpr uint32_t NO_NUMBER = 0xFFFFFFFEu;                     // instead of a token when its logits are not numbers

// The bits of a weight in the steps that read fewer of them (lean.cuh), for most of the dense matrices. The second matrix of the hyper-connections keeps its 8 bits: a tenth of the weights, and on 5 bits
// they alone cost 13 % of perplexity
constexpr int LEAN = 6;
// What these matrices multiply in a layer: the streams in front of the mixer, what the mixer reads, what its output matrix reads, the streams in front of the experts, what those read, the middle of the
// shared expert. The head has the first one only
enum LayerInput : int { OF_READ, OF_MIXER, OF_OUTPUT, OF_READ_2, OF_EXPERTS, OF_SHARED, LAYER_INPUTS };
constexpr int INPUT_SIZE[LAYER_INPUTS] = {8192, N, 4096, 8192, N, HIDDEN};
constexpr size_t input_at(int layer, int input) { size_t at = 0; for (int i = 0; i < layer * LAYER_INPUTS + input; ++i) at += INPUT_SIZE[i % LAYER_INPUTS]; return at; }
constexpr size_t ALL_INPUTS = input_at(LAYERS, OF_MIXER);
// For the rounding, what is known of an input from a few thousand tokens of all sorts: the mean of each of its values, [size], and its variance, [size]. Then, from both, what each weight takes back when the
// weights before it have moved the output by 1 for that mean, [size]. The inputs follow each other: 3 x ALL_INPUTS numbers

// The weights as they are in the file: Q8_0 rows of 34-byte blocks, BF16 or F32 rows.
struct HyperW { const uint8_t *down, *up, *inject; const float* norm; };                      // 8192 -> 256, 256 -> 8192, 8192 -> 4, [8192]
struct GdnW { const uint8_t *qkv, *gate, *out; const uint16_t *beta, *alpha; const float *conv, *dt, *a, *norm; float* state; float* ring; };  // state [128 keys][32 heads][128 values]; ring [RING][8192]
struct MoeW { const uint16_t *router, *shared_gate; const uint8_t *sgate, *sup, *sdown, *experts; uint32_t stride; int code; };            // expert e: {gate, up, down} at experts + e * stride; code: type of gate and up
enum : int { CODE_Q4_K = 12, CODE_IQ3_S = 21, CODE_IQ4_XS = 23 };

// ---- handed over inside a step, [t] = token of the step. All of it is EMPTY before the step. ----
// The four residual streams, from whoever wrote them last to the read behind it: as they are, times the gamma of that read and quantized, and the sums of squares of each 32.
struct Streams { uint8_t* x; uint32_t *s, *ss, *r; };   // x [t][8192], s [t][256], ss [t][256], r [t][8192]
constexpr int LOW_STRIDE = 264;                     // low [t][4 streams][264]: 256 partial sums, 4 partial injections, the scale of the stream
// What the mixer and the experts read
struct Mixed { uint8_t* x; uint32_t *s, *f; };      // x [t][2048], s [t][64], f [t][2048] the same as floats
// What the recurrence reads
struct GdnIn { uint32_t *y, *ss, *ab; };            // y [t][12288]: queries 2048, keys 2048, values 4096 after the convolution, gates 4096; ss [t][128]; ab [t][2 halves][64]: 32 beta, 32 alpha
struct Wide { uint8_t* x; uint32_t* s; };           // input of an output matrix: x [t][4096], s [t][128]
struct Routed { uint32_t *y, *pick; };              // y [t][2 halves][288]: 256 scores, then the gate of the shared expert; pick: what comes out of them (k_route)
// What the experts hand over between their two halves: x [t][8][512], s [t][8][32]: 16 scales, 16 sums (scale x sum of the codes). lent [t - 1][8][2048]: what comes out of an expert of token t that
// an earlier token has chosen too: it is read once, and the groups of the earlier token do the sums for both. That is for LOT tokens at a time, each lot has its own.
struct Hidden { uint8_t* x; uint32_t *s, *lent; };
struct SharedMid { uint8_t* x; uint32_t* s; uint32_t* y; };  // x [t][512], s [t][32] (one per 16), y [t][2048] the output of the shared expert before its gate

// The attention layers
struct QsaW { const uint8_t *q, *k, *v, *out; const float *q_norm, *k_norm; const uint16_t *idx_q, *idx_k; const float *idx_q_norm, *idx_k_norm; };  // q: rows of 16 heads x {256 query, 256 gate}
// 256 codes and 4 fp16 scales per row; row = (block * 2 + key head) * 4 + cell % 4, block = cell / 4. Or a ring of `blocks` of them; `from`: where its turn starts, no later than the cells asked for, and
// less than a turn before the first of them
struct KvPool { int8_t *kq, *vq; uint16_t *ks, *vs; uint32_t from = 0, blocks = 0x7FFFFFFFu; };
constexpr int MOST_CONTEXT = 262144;                // the places of a long context have 16 bits for the number of a block of four cells
constexpr int QSA_ROWS = 9216, MOST_CELLS = 2051, CHUNKS = 33, SLOTS = CHUNKS * 16;  // CHUNKS: of 64 cells; SLOTS: blocks of four cells a token may see in a long context
struct QsaIn { uint32_t *y, *ss; };                 // y [t][9216]: 16 x {query, gate}, 2 keys, 2 values of 256; ss [t][288]: sums of squares of each 32, before the norm
constexpr int PART = 8192, BEST = 513;               // a long context is sifted by so many blocks at a time, which leave so many of them for the last choice
struct AttnParts { uint32_t *acc, *ml; };           // acc [t][16][8][CHUNKS][32]; ml [t][16][CHUNKS][2]: largest score, sum of the weights

// The n-gram block of layer 1, and the head
struct PleW { const uint16_t *key, *value; const float *norm_key, *norm_query, *norm_conv; const uint16_t* conv; };  // BF16 2048 -> 8192 and 2048 -> 2048; [8192] x 3; fp16 [8192][4 taps]
constexpr int PLE_RING = 32;

// The drafter: one more attention layer behind the last one, with a cache and experts of its own
struct DraftW {
    const float *norm_streams, *norm_token;  // [8192], [2048]
    const uint8_t *streams, *token;          // Q8_0, 2048 -> 2048: of each stream, of the token
    HyperW hc[2], mixer;                     // the read before the attention, the one before the experts, the one of its head
    QsaW qsa; KvPool kv, copy; MoeW moe;     // copy: of all its cells in the memory of the host when kv is a ring (kq == nullptr: none): the engine fills the ring from it when a conversation goes back
    const uint8_t* head; uint32_t rows; const uint32_t* names;  // Q6_K rows of the words it may say, and which words they are
    const uint16_t* gates[3][3];             // down, up and inject of the three reads as the file has them, BF16: the decoder makes the Q8_0 rows of hc and mixer
};
// A matrix of a head on two bits a value, for a first look (sieve.cuh). error [rows]: what its logits miss, for an input whose norm is 1; most: the largest of each 32 rows. coarse == nullptr: there is none
struct Sieve { const uint8_t* coarse = nullptr; const float *error = nullptr, *most = nullptr; };
constexpr size_t COARSE_WAVE = 32 * 9 * 16, COARSE_GROUP = 8 * COARSE_WAVE + 64 * 4;  // 64 rows: 580 bytes each, instead of 1680
constexpr float MARGIN = 9.f;  // a row this many times its error below the bar is out
constexpr int FOUND = 4096;    // rows that reach the bar: k and a few, more when many logits are nearly the same
// The places of the tokens from number `first` on, for the kernels of the experts: k_route, k_expert_up and k_expert_down take LOT of them at most
inline Mixed from_token(const Mixed& m, int first) { return {m.x + first * N, m.s + first * 64, m.f + first * N}; }
inline Hidden from_token(const Hidden& h, int first) { return {h.x + first * 4096, h.s + first * 256, h.lent + (size_t)(first / LOT) * (LOT - 1) * 16384}; }
inline Streams from_token(const Streams& s, int first) { return {s.x + first * 8192, s.s + first * 256, s.ss + first * 256, s.r + first * 8192}; }
struct DraftIn { uint8_t* x; uint32_t* s; };  // what it starts from: x [t][5][2048], the four streams and the token, s [t][5][64]
constexpr int DRAFT_CELLS = 2048;             // it sees the last ones

// ---- kept from a step to the next ----
struct Replay { float *k, *d, *g; };                // what the tokens of a step do to the recurrent state, S = g S + k d: k [t][2048] before its norm, d [t][4096] times that norm, g [t][32]
struct Replays { Replay sure, prev, next; int settled; };  // those of the step before the last one (the first `settled` of them stay), of the last one, and of this one
struct QsaState { KvPool kv; float *ring, *pooled; };  // ring [RING][128] the last raw keys of the index, pooled [blocks][128]
// tag: number of the step, written last; pos: place of its first token; keep: how many tokens of the step before were kept; cell: the place of each token, pos + t except for the drafter
struct Step { uint32_t tag; int32_t pos, keep, width, cell[WIDEST]; };

// The order of the loads. A group that asked for its weights as soon as it has a place on the card would put them behind 26 MB of other requests, 30 us of queue, and the stage everybody waits for
// would share the memory with those that come long after it. So the groups (of eight waves) of a step stand in line in the order of the launches, and a group asks once all those before it but
// `window` have their weights.
// The experts have a line of their own: which ones are wanted is known late, and nobody else has to wait for that. They go first, the others share what they leave of the window.
// done: {waves of the line that have their weights, waves of the experts that asked for them, waves of the experts that have them, places of the experts nobody had to take}, since the beginning.
constexpr uint32_t WINDOW = 20, EXPERT_WINDOW = 32;
constexpr int EARLY = 32;  // this many groups of the big matrices of a layer are launched before the experts of the layer before: they load while the router makes up its mind. 128 of them at four tokens: the experts find no place
constexpr int NEAR_STEP = 1;  // the recurrent states stay in the 96 MB cache of the card in the steps of up to so many tokens. What the stages of a wider one hand over to each other fills it
struct Turn { uint32_t* done; uint32_t first, size, window; };  // first: place in the line of the first group of the launch; size: the places a group takes, one per 70 KB it loads

// How the tokens are drawn: the engine's own chain (strata/kernels/sampler.hpp). top_k == 0: the largest logit. last_n: how many of the last tokens the penalties count, itself included.
struct Draw {
    int top_k = 0; float top_p = 1.f, min_p = 0.f, temperature = 0.f; int min_keep = 1; uint64_t seed = 0;
    int last_n = 0; float repeat = 1.f, freq = 0.f, present = 0.f;
    bool operator==(const Draw&) const = default;
};
constexpr int MOST_DRAWN = 64;             // the widest list
constexpr int MOST_SAID = 64, SAID = 128;  // the longest look back; the ring of the last tokens, by position: that and two steps of eight
constexpr int MOST_GROUPS = 8192;          // of 32 logits

// ---- the memory the stages of a step hand over to each other ----
struct Places {
    Streams in[2];       // what the two hyper-connection reads of the layer take: 0 before the mixer, 1 before the experts
    uint32_t* low[2];
    Mixed mix[2];
    GdnIn g;
    Wide y;
    Routed r;
    Hidden h;
    SharedMid sh;
    QsaIn q;             // attention layers: instead of g
    AttnParts a;
    uint32_t *raw, *keys;  // the index: k_small's output [t][2][640] (keys 128, queries 512), the blocks completed by the step [t][128]
    uint32_t *scores, *sifted, *ids; int blocks;  // a long context: [t][blocks], [t][parts][BEST][2], [t][SLOTS], and a part and a token more where nobody looks
};
struct DraftPlaces { DraftIn in; Places p; Streams end; uint32_t* low; Mixed mix; uint32_t *rope, *best; };  // end, low, mix: the read of its head
// Cuts one block of bytes (EMPTY8 before a step) and two of words (EMPTY) into places, for `T` tokens. base == nullptr: only counts.
// tidy: the places with one reader, which empties them behind itself, while they are in the small cache of the card: one block for all the steps, that nobody else has to fill.
struct Carver {
    uint8_t* bytes; uint32_t *words, *tidy;
    size_t nb = 0, nw = 0, nt = 0;
    uint8_t* b(size_t n) { uint8_t* p = bytes ? bytes + nb : nullptr; nb += (n + 255) & ~(size_t)255; return p; }
    uint32_t* w(size_t n) { uint32_t* p = words ? words + nw : nullptr; nw += (n + 63) & ~(size_t)63; return p; }
    uint32_t* t(size_t n) { uint32_t* p = tidy ? tidy + nt : nullptr; nt += (n + 63) & ~(size_t)63; return p; }
    Streams streams(int T) { return {b((size_t)T * 8192), w((size_t)T * 256), w((size_t)T * 256), w((size_t)T * 8192)}; }
    Places layer(int T, bool attention = false, int cells = 0) {  // cells: how many the context has after the step, at most
        Places p{};
        for (int i = 0; i < 2; ++i) { p.in[i] = streams(T); p.low[i] = w((size_t)T * 4 * LOW_STRIDE); p.mix[i] = {b((size_t)T * 2048), w((size_t)T * 64), w((size_t)T * 2048)}; }
        if (attention) {
            p.q = {w((size_t)T * QSA_ROWS), w((size_t)T * 288)};
            p.a = {t((size_t)T * 16 * CHUNKS * 256), w((size_t)T * 16 * CHUNKS * 2)};
            p.raw = w((size_t)T * 2 * 640); p.keys = w((size_t)T * 128);
            if (cells > MOST_CELLS) { p.blocks = ((cells >> 2) + 127) & ~127; p.scores = w((size_t)T * p.blocks); p.sifted = w(((size_t)T * ((p.blocks + PART - 1) / PART) + 1) * BEST * 2); p.ids = w((size_t)(T + 1) * SLOTS); }
        } else p.g = {w((size_t)T * 12288), w((size_t)T * 128), w((size_t)T * 128)};
        p.y = {b((size_t)T * 4096), w((size_t)T * 128)};
        p.r = {w((size_t)T * 2 * 288), w((size_t)T * 48)};
        p.h = {b((size_t)T * 4096), w((size_t)T * 256), t((size_t)(T - (T + LOT - 1) / LOT) * 16384)};
        p.sh = {b((size_t)T * 512), w((size_t)T * 32), w((size_t)T * 2048)};
        return p;
    }
    DraftPlaces draft(int T, uint32_t rows) {  // a pass of the drafter that takes T tokens and guesses one
        DraftPlaces d{};
        d.in = {b((size_t)T * 10240), w((size_t)T * 320)};
        d.p = layer(T, true); d.end = streams(1); d.low = w(4 * LOW_STRIDE); d.mix = {b(2048), w(64), w(2048)};
        d.rope = w((size_t)T * 64); d.best = w((size_t)((rows + 31) / 32) * 2);
        return d;
    }
};

}  // namespace strata::q4r
