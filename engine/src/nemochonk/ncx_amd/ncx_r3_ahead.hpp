// ncx_r3_ahead.hpp - decode windows launched ahead on AMD: the host queues all the kernels of a window without waiting once. NCX_R3_AHEAD=0 turns it off.
//
// In pool mode the experts a layer needs are known only once its router has run. The host used to wait for the ids of every MoE layer, start the copies of the missing
// experts on a second stream, then launch the experts behind an event of that stream: the card ran dry twice per layer, and on Windows a wait between two streams is a wait
// of the CPU that also flushes the first one.
// Here every kernel of the window is launched at once, on three queues, and a few words per layer hold them together:
//   st   step: write of what the residual is owed, reads of the layer (START); mixer, step, shared expert
//   sx   WAIT (`start`), router, choice, experts that are on the card, sum, up
//   sc   JOB (waits for the answer of the host), copy of the first matrices of the missing experts, their first half beside the copy of the second matrices, their second half
//   host between two launches, then until the last layer: reads the ids, picks the slots, writes the box of the layer
// The card keeps the table of the experts it holds. The choice looks its experts up there: those that are present start at once, the host lists the others with their copies.
// A small kernel that reads the results of a large one (choice, sum, step) is launched BESIDE it, and so are the second matrices of the experts: it takes its places at once and
// waits for the values themselves (r3wait::EMPTY), whichever queue they come from. Between two kernels launched the usual way the card loses the end of the slowest wave, the launch
// and the first load: 5 us on a quiet card, 15 to 20 when the other queue keeps it full.
// The routed experts start from the residual before the mixer, so the two chains of a layer do not depend on each other. Neither fills the card alone (small kernels, loads that
// wait for the memory): side by side they take 20 to 25 % less time than one after the other.
// A slot can be given away as soon as the ids of layer l are read: they come from a kernel behind the experts of every layer before l, and layer l marks its own slots first.
// The same kernels run the same experts on the same inputs: the tokens do not change.
//
// The link is the limit of a copy (80 to 90 us per expert), the experts on the card take 60 us or more: a copy beside them costs a fraction of its time.
//
// What waits or copies must not slow the kernels of st, and memory reads across PCIe do when they are VECTOR loads: a single wave that polls a word of the host with them
// made the trunk 40 to 60 % slower on a RX 7900 XTX, a copy kernel made of them twice as slow (they hold a cache several units share for the whole round trip, it seems).
// SCALAR loads go through another cache: 0 to 4 % for a gate, 6 to 15 % for a copy at the full speed of the link. st and sx only poll the memory of the card.
//
// The queues must sit on different pipes of the card. Two queues of one pipe take turns of 1.3 ms as soon as one of them waits with work behind its gate: see beside().
// st and sx must not share scratch memory either (alias_mix_exp, ncx_main.cu).
//
// A gate gives up after `LIMIT_MS` (Windows resets a driver whose card does not answer for 2 s) and raises `stop`, which opens every later gate at once.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "ncx_kernels.hpp"

namespace ncx {

constexpr int AHEAD_PAIRS = 80;        // 8 rows of 10 experts
constexpr int AHEAD_ID_BITS = 10;      // 512 experts per layer, and whether the card has it; the rest of the word is the number of the window
constexpr uint32_t AHEAD_TAGS = 1u << (32 - AHEAD_ID_BITS);
constexpr int AHEAD_COPY_WAVES = 128;  // of 256 bytes on their way each: enough for the whole link (PCIe 4.0 x16); more of them only slow the kernels of the other queues

struct alignas(64) AheadBox {  // one per MoE layer, mapped host memory
    uint32_t ids[AHEAD_PAIRS];                        // card -> host: window << 10 | on the card << 9 | expert
    alignas(64) uint32_t list;                        // host -> sc: the box is ready. Written last, read together with `n`
    uint32_t n;                                       // slabs to copy | entries of the table that change << 8 | pairs that wait for a copy << 16
    alignas(64) const uint8_t* src[AHEAD_PAIRS];      // addresses of the card
    uint8_t* dst[AHEAD_PAIRS];
    uint32_t bytes[AHEAD_PAIRS];
    uint32_t mid[AHEAD_PAIRS];                        // offset of the second matrix
    int32_t g[2 * AHEAD_PAIRS];                       // experts that come and experts whose slot they take, layer * 512 + expert
    ExpDesc d[2 * AHEAD_PAIRS];
    uint32_t late[AHEAD_PAIRS];                       // pair << 16 | expert
};
struct alignas(64) AheadCard {  // one per MoE layer, memory of the card
    uint32_t start[8];                                // st -> sx: the router may read this row
    alignas(64) uint32_t go;                          // sx -> sc: the latents are complete, the places of the results are empty
    alignas(64) int32_t here[AHEAD_PAIRS];            // (row, expert) pairs whose expert is on the card, -1 at the other places
};
struct alignas(64) AheadCtl {
    uint32_t stop, unused[31], noted[32];  // a gate gave up; when each kind of wait did (r3wait::note() writes behind `stop`)
    alignas(64) uint32_t drained;          // sc -> host: number of the last window whose copies are all done
};
struct AheadJob {  // the copies of one layer, in the memory of the card
    const uint8_t* src[AHEAD_PAIRS];
    uint8_t* dst[AHEAD_PAIRS];
    uint32_t bytes[AHEAD_PAIRS];
    uint32_t mid[AHEAD_PAIRS];
    int32_t nc, n_late;
    uint32_t late[AHEAD_PAIRS];
};

inline void ahead_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}
inline double ahead_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Least recently used slots of the pool, one list per (slot size, MoE layer, expert with or without a copy in RAM). pick() gives the slot Engine::pick_victim() would find by
// scanning the whole pool: inside a list the first slot is the oldest, and the weight of the age depends on the layer only.
class AheadLru {
public:
    bool ready = false;

    template <class Homeless>
    void build(int slots, int layers, int nexp, const std::vector<int>& slot_g, const std::vector<uint64_t>& last, const std::vector<uint32_t>& cap, const float* inv_weight, Homeless&& homeless) {
        n_layers = layers;
        n_exp = nexp;
        weight.assign(inv_weight, inv_weight + layers);
        caps.clear();
        for (int s = 0; s < slots; ++s) caps.push_back(cap[(size_t)s]);
        std::sort(caps.begin(), caps.end());
        caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
        const size_t lists = caps.size() * (size_t)(layers + 1) * 2;
        head.assign(lists, -1);
        tail.assign(lists, -1);
        prev.assign((size_t)slots, -1);
        next.assign((size_t)slots, -1);
        in.assign((size_t)slots, -1);
        cls.resize((size_t)slots);
        for (int s = 0; s < slots; ++s) cls[(size_t)s] = (int)(std::lower_bound(caps.begin(), caps.end(), cap[(size_t)s]) - caps.begin());
        std::vector<int> order((size_t)slots);
        for (int s = 0; s < slots; ++s) order[(size_t)s] = s;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return last[(size_t)a] != last[(size_t)b] ? last[(size_t)a] < last[(size_t)b] : a < b; });
        for (int s : order) {
            const int g = slot_g[(size_t)s];
            append(s, g < 0 ? list_of(cls[(size_t)s], layers, 0) : list_of(cls[(size_t)s], g / nexp, homeless(g) ? 1 : 0));
        }
        ready = true;
    }
    void touch(int s) {  // used now
        const int l = in[(size_t)s];
        if (tail[(size_t)l] == s) return;
        unlink(s);
        append(s, l);
    }
    void assign(int s, int g, bool homeless) {  // holds expert g from now on
        unlink(s);
        append(s, list_of(cls[(size_t)s], g / n_exp, homeless ? 1 : 0));
    }
    // `since`: the clock before the first use by the layer at hand, whose slots are not to be taken
    int pick(uint32_t need, uint64_t clock, uint64_t since, const std::vector<uint64_t>& last, bool keep_homeless) const {
        if (keep_homeless) {
            const int s = scan(need, clock, since, last, 1);
            if (s >= 0) return s;
        }
        return scan(need, clock, since, last, 2);
    }

private:
    int list_of(int c, int layer, int home) const { return (c * (n_layers + 1) + layer) * 2 + home; }
    void unlink(int s) {
        const int l = in[(size_t)s], a = prev[(size_t)s], b = next[(size_t)s];
        (a >= 0 ? next[(size_t)a] : head[(size_t)l]) = b;
        (b >= 0 ? prev[(size_t)b] : tail[(size_t)l]) = a;
    }
    void append(int s, int l) {
        in[(size_t)s] = l;
        prev[(size_t)s] = tail[(size_t)l];
        next[(size_t)s] = -1;
        (tail[(size_t)l] >= 0 ? next[(size_t)tail[(size_t)l]] : head[(size_t)l]) = s;
        tail[(size_t)l] = s;
    }
    int scan(uint32_t need, uint64_t clock, uint64_t since, const std::vector<uint64_t>& last, int homes) const {
        int best = -1, best_any = -1;
        double ba = -1.0, ba_any = -1.0;
        for (int c = (int)(std::lower_bound(caps.begin(), caps.end(), need) - caps.begin()); c < (int)caps.size(); ++c) {
            const bool exact = caps[(size_t)c] == need;
            int& b = exact ? best : best_any;
            double& a = exact ? ba : ba_any;
            for (int layer = 0; layer <= n_layers; ++layer)
                for (int h = 0; h < homes; ++h) {
                    const int s = head[(size_t)list_of(c, layer, h)];
                    if (s < 0) continue;
                    const uint64_t lu = last[(size_t)s];
                    if (layer < n_layers && lu >= since) continue;  // the oldest of the list belongs to the layer at hand: so do all the others
                    const double age = layer == n_layers ? 1e30 : (clock > lu ? (double)(clock - lu) : 0.0) * (double)weight[(size_t)layer];
                    if (age > a || (age == a && s < b)) { a = age; b = s; }
                }
            if (exact && best >= 0) return best;
        }
        return best_any;
    }
    int n_layers = 0, n_exp = 1;
    std::vector<float> weight;
    std::vector<uint32_t> caps;
    std::vector<int> head, tail, prev, next, in, cls;
};

// ncx_r3_ahead.cuh
void ahead_launch_job(const AheadBox* b, AheadCtl* c, uint32_t tag, int rows, uint32_t limit_ms, ExpDesc* tab, AheadJob* job, cudaStream_t sc);
void ahead_launch_copy(const AheadJob* job, int part, cudaStream_t sc);  // part 1 starts beside the kernel launched before it
void ahead_launch_open(uint32_t* word, uint32_t tag, cudaStream_t s);
void ahead_launch_wait(const uint32_t* word, AheadCtl* c, uint32_t tag, uint32_t limit_ms, cudaStream_t s);
void ahead_launch_start(const uint32_t* word, AheadCtl* c, uint32_t tag, uint32_t limit_ms, float* logits, int n, int rows, cudaStream_t s);
bool ahead_card_ok();

class R3Ahead {
public:
    static constexpr uint32_t LIMIT_MS = 1200;
    bool live = false;             // the window at hand goes this way
    int T = 0;
    int layers = 0;                // MoE layers of the model
    int launched = 0, served = 0;  // of the window at hand: layers whose IDS kernel is queued / whose ids the host has answered
    AheadLru lru;
    uint64_t clock_seen = 0;       // the clock of the pool at the end of the last window: another value = another path has used the pool
    bool warm[AHEAD_PAIRS / 10 + 1] = {};  // window sizes seen: the first one of each size goes the old way, so no kernel is loaded, and no scratch grown, behind a closed gate
    long windows = 0, copies = 0;
    cudaStream_t sx = nullptr;     // the queue of the routed experts
    cudaStream_t sc = nullptr;     // the queue of the copies

    AheadBox& box(int m) { return h_box[m]; }
    uint32_t window() const { return tag; }
    bool usable(cudaStream_t st, int n_layers, int n_exp) {
        if (state != 0) return state > 0;
        state = -1;
        if (r3_env("NCX_R3_AHEAD") == 0 || !ahead_card_ok()) return false;
        layers = n_layers;
        experts = n_exp;
        const size_t bytes = sizeof(AheadCtl) + (size_t)layers * sizeof(AheadBox), n_tab = (size_t)layers * (size_t)experts;
        void *h = nullptr, *d = nullptr, *ht = nullptr;
        if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess || cudaMalloc(&d_job, sizeof(AheadJob)) != cudaSuccess ||
            cudaMalloc(&d_tab, n_tab * sizeof(ExpDesc)) != cudaSuccess || cudaHostAlloc(&ht, n_tab * sizeof(ExpDesc), 0) != cudaSuccess ||
            cudaMalloc(&d_card, (size_t)layers * sizeof(AheadCard)) != cudaSuccess || cudaMemset(d_card, 0, (size_t)layers * sizeof(AheadCard)) != cudaSuccess ||
            cudaEventCreateWithFlags(&kick_st, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&kick_sx, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&kick_sc, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ncx] NCX_R3_AHEAD: no mapped memory, off\n");
            return false;
        }
        std::memset(h, 0, bytes);
        h_ctl = static_cast<AheadCtl*>(h);
        d_ctl = static_cast<AheadCtl*>(d);
        r3wait::stop_words[0] = &h_ctl->stop;
        h_tab = static_cast<ExpDesc*>(ht);
        h_box = reinterpret_cast<AheadBox*>(h_ctl + 1);
        d_box = reinterpret_cast<AheadBox*>(d_ctl + 1);
        std::vector<cudaStream_t> spare;
        for (int i = 0; i < 8 && !sc; ++i) {
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) break;
            if (!beside(st, s) || !beside(s, st)) spare.push_back(s);  // kept until the end of the search: a stream destroyed here would give its queue to the next one
            else if (!sx) sx = s;
            else if (beside(sx, s) && beside(s, sx)) sc = s;
            else spare.push_back(s);
        }
        const int tried = (int)spare.size() + 2;
        for (cudaStream_t s : spare) (void)hipStreamDestroy(s);  // each holds 13 MiB of the card
        if (!sc) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ncx] NCX_R3_AHEAD: no three queues that run side by side, off\n");
            sx = nullptr;  // the drafter takes both or none
            return false;
        }
        state = 1;
        std::fprintf(stderr, "[ncx] decode: windows launched ahead, routed experts and copies on queues of their own (%d tried; NCX_R3_AHEAD=0: layer by layer)\n", tried);
        return true;
    }

    void begin(int rows) {
        T = rows;
        launched = served = 0;
        if (tag != 0) {
            const double t0 = ahead_us();
            while (load(h_ctl->drained) != tag && !load(h_ctl->stop)) {  // the last copies of the window before: done long ago, or a few microseconds away
                ahead_pause();
                if (ahead_us() - t0 > 2e6) lost("the copies of a window never ended");
            }
        }
        if (++tag >= AHEAD_TAGS) {  // the words of the boxes are not all written by every window: none may look new after the numbers wrap
            tag = 1;
            std::memset(h_box, 0, (size_t)layers * sizeof(AheadBox));
            store(h_ctl->drained, 0);
        }
        ++windows;
        if (load(h_ctl->stop)) lost("a gate gave up");
    }
    // The table of the card says what `desc` says of every expert (base = nullptr: not in the pool). For the windows that follow one that did not come this way.
    template <class Desc>
    void load_table(Desc&& desc) {
        const int n = layers * experts;
        for (int g = 0; g < n; ++g) h_tab[g] = desc(g);
        if (cudaMemcpyAsync(d_tab, h_tab, (size_t)n * sizeof(ExpDesc), cudaMemcpyHostToDevice, sx) != cudaSuccess) lost("the table of the experts could not be sent");
    }
    // The next MoE layer is about to be launched; the calls below are about it.
    void layer() { ++launched; }
    AheadCard* card() { return d_card + (launched - 1); }
    int32_t* ids_word() { return reinterpret_cast<int32_t*>(d_box[launched - 1].ids); }
    uint32_t ids_tag() const { return tag << AHEAD_ID_BITS; }
    R3Lookup look() {
        AheadCard* k = card();
        R3Lookup l;
        l.tab = d_tab + (size_t)(launched - 1) * (size_t)experts;
        l.here = k->here;
        l.n_late = &d_job->n_late;
        l.late = d_job->late;
        l.go = &k->go;
        l.stop = &d_ctl->stop;
        l.tag = tag;
        l.limit_ms = LIMIT_MS;
        return l;
    }
    void sync(R3WideStep& s, bool router_waits) {
        s.stop = &d_ctl->stop;
        s.tag = tag;
        s.limit_ms = LIMIT_MS;
        if (router_waits) s.start = card()->start;
    }
    R3Beside patience() const { return {&d_ctl->stop, LIMIT_MS}; }
    void wait_start(float* logits, int n, int rows) { ahead_launch_start(card()->start, d_ctl, tag, LIMIT_MS, logits, n, rows, sx); }
    // On `sc`: the first matrices of the missing experts; then the second ones, beside the kernel launched in between.
    void copy_first() {
        ahead_launch_job(d_box + (launched - 1), d_ctl, tag, T, LIMIT_MS, d_tab, d_job, sc);
        ahead_launch_copy(d_job, 0, sc);
    }
    void copy_second() { ahead_launch_copy(d_job, 1, sc); }
    void copies_end() { if (launched == layers) ahead_launch_open(&d_ctl->drained, tag, sc); }
    void submit(cudaStream_t st) {
        send_launches(kick_st, st);
        if (launched > 0) { send_launches(kick_sx, sx); send_launches(kick_sc, sc); }
    }

    // The ids of the next layer to serve, when they have arrived; + 512: the card has the expert.
    bool arrived(int32_t* ids) {
        const AheadBox& b = h_box[served];
        const int n = T * 10;
        for (int p = n - 1; p >= 0; --p) {
            const uint32_t v = load(b.ids[p]);
            if ((v >> AHEAD_ID_BITS) != tag) return false;
            ids[p] = (int32_t)(v & ((1u << AHEAD_ID_BITS) - 1));
        }
        return true;
    }
    // The box of the layer at hand is written: opens its gate.
    void open() {
        AheadBox& b = h_box[served];
#if defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
        store(b.list, tag);
        ++served;
        copies += b.n & 0xffu;
    }
    void check() {
        if (load(h_ctl->stop)) lost("a gate gave up");
    }
    void check(double since) {
        check();
        if (ahead_us() - since > 5e6) lost("the router ids of a layer never came");
    }

private:
    static uint32_t load(const uint32_t& x) { return *const_cast<const volatile uint32_t*>(&x); }
    static void store(uint32_t& x, uint32_t v) { *const_cast<volatile uint32_t*>(&x) = v; }
    [[noreturn]] void lost(const char* what) {  // the recurrent states have been written with wrong rows: no way back
        std::fprintf(stderr, "[ncx] NCX_R3_AHEAD: %s (window %u, %d layers launched, %d served). NCX_R3_AHEAD=0 turns this path off.\n", what, tag, launched, served);
        r3wait::tell_stops();
        std::fflush(stderr);
        std::_Exit(9);
    }
    // Do kernels of `b` go through at full speed while `a` waits at a gate with work behind it? A queue may be the same one under another name (they wait for the gate then),
    // or share the pipe of the other, which turns to it every millisecond or so. Eight short kernels take 60 us on a queue of its own.
    bool beside(cudaStream_t a, cudaStream_t b) {
        AheadBox& x = h_box[0];
        double best = 1e30;
        for (int go = 0; go < 5; ++go) {
            const uint32_t t = AHEAD_TAGS + (++trial);
            ahead_launch_wait(&d_box[0].list, d_ctl, t, 60, a);
            for (int i = 0; i < 8; ++i) ahead_launch_open(&d_card[1].go, 0, a);
            send_launches(kick_st, a);
            const double t0 = ahead_us();
            while (ahead_us() - t0 < 300) ahead_pause();
            for (int i = 0; i < 8; ++i) ahead_launch_open(i < 7 ? &d_card[2].go : &d_ctl->drained, i < 7 ? 0 : t, b);
            send_launches(kick_sx, b);
            const double t1 = ahead_us();
            while (load(h_ctl->drained) != t && ahead_us() - t1 < 5000) ahead_pause();
            const double took = load(h_ctl->drained) == t ? ahead_us() - t1 : 1e30;
            store(x.list, t);
            (void)cudaStreamSynchronize(a);
            (void)cudaStreamSynchronize(b);
            const bool gave_up = load(h_ctl->stop) != 0;
            store(h_ctl->stop, 0);
            store(x.list, 0);
            store(h_ctl->drained, 0);
            if (gave_up || took > 1e29) return false;
            if (go) best = std::min(best, took);  // the first launch of a kernel loads it
        }
        return best < 400;
    }

    int state = 0;  // 0 = not tried yet, 1 = usable, -1 = off
    uint32_t tag = 0, trial = 0;
    AheadCtl *h_ctl = nullptr, *d_ctl = nullptr;
    AheadBox *h_box = nullptr, *d_box = nullptr;
    AheadCard* d_card = nullptr;
    AheadJob* d_job = nullptr;
    ExpDesc *d_tab = nullptr, *h_tab = nullptr;  // every expert of the model, layer after layer
    int experts = 0;                             // per layer
    cudaEvent_t kick_st = nullptr, kick_sx = nullptr, kick_sc = nullptr;
};

}  // namespace ncx
