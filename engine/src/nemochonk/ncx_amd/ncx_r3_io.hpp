// ncx_r3_io.hpp - small transfers between the host and the card through mapped memory, on AMD. NCX_R3_IO=0 turns it off.
//
// On Windows a copy of a few KiB by the copy engine costs far more than its bytes: the compute stream is flushed, the copy waits for it on another queue, and the next kernel waits
// for the copy, each time through the CPU: about 0.2 ms around every step of the drafter on a RX 7900 XTX, more than the step itself.
// Here a kernel of the same stream reads the bytes from mapped memory, or writes its result there next to a number the host watches. No copy engine, no wait of the runtime.
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "ncx_kernels.hpp"
#include "ncx_r3_chance.hpp"

namespace ncx {

constexpr int IO_ROWS = 8;             // decode windows
constexpr uint32_t IO_STEPS = 65536;

struct IoAmax {  // per row, memory of the card: the blocks of a row meet here
    unsigned long long best;           // order of the logit << 32 | ~index
    uint32_t arrived, pad;
};
struct IoDraw {  // per row, memory of the card: what the kernels of a drawn token leave to one another
    unsigned long long before, goal;   // the mass (or the number) of the tokens in front of `bin`, and the one wanted
    float top;                         // the largest logit
    uint32_t upto, bin, arrived;       // the last step kept; the bin that holds it
};
struct IoRoom {
    IoAmax* meet = nullptr;
    IoDraw* draw = nullptr;
    unsigned long long* hist = nullptr;  // 256 per row, zero between two uses
};

// ncx_r3_io.cuh
void io_launch_up(void* dst, const void* src, size_t bytes, cudaStream_t st);                                  // multiple of 4 bytes
// out[row] = tag << 32 | next token: the one with the largest logit (the first one), or one drawn (d.on()). `place`: where the token of row 0 goes in the text.
void io_launch_pick(const float* logits, int V, int rows, const Draw& d, uint32_t place, const IoRoom& m, unsigned long long* out, uint32_t tag, cudaStream_t st);

class R3Io {
public:
    static constexpr int SLOTS = 64;
    static constexpr size_t SLOT_BYTES = (size_t)IO_ROWS * 3072 * 2;

    bool usable() {
        if (state != 0) return state > 0;
        state = -1;
        if (r3_env("NCX_R3_IO") == 0) return false;
        void *h = nullptr, *d = nullptr;
        const size_t bytes = sizeof(Box) + (size_t)SLOTS * SLOT_BYTES;
        const size_t n_meet = IO_ROWS * sizeof(IoAmax), n_draw = IO_ROWS * sizeof(IoDraw), n_hist = (size_t)IO_ROWS * 256 * 8;
        uint8_t* c = nullptr;
        if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess || cudaMalloc(&c, n_hist + n_meet + n_draw) != cudaSuccess ||
            cudaMemset(c, 0, n_hist + n_meet + n_draw) != cudaSuccess || cudaEventCreateWithFlags(&kick, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ncx] NCX_R3_IO: no mapped memory, off\n");
            return false;
        }
        std::memset(h, 0, bytes);
        room.hist = reinterpret_cast<unsigned long long*>(c);
        room.meet = reinterpret_cast<IoAmax*>(c + n_hist);
        room.draw = reinterpret_cast<IoDraw*>(c + n_hist + n_meet);
        h_box = static_cast<Box*>(h);
        d_box = static_cast<Box*>(d);
        h_ring = reinterpret_cast<uint8_t*>(h_box + 1);
        d_ring = reinterpret_cast<uint8_t*>(d_box + 1);
        state = 1;
        return true;
    }

    // Queues `bytes` from the host to `dst`. The source may change as soon as this returns. false: too long for a slot, take the old way.
    bool up(void* dst, const void* src, size_t bytes, cudaStream_t st) {
        if (bytes == 0 || bytes > SLOT_BYTES || (bytes & 3) != 0) return false;
        if (sent - seen >= SLOTS) {  // the card may still have to read the oldest slot
            if (cudaStreamSynchronize(st) != cudaSuccess) lost("a stream failed");
            seen = sent;
        }
        const size_t at = (size_t)(sent++ % SLOTS) * SLOT_BYTES;
        std::memcpy(h_ring + at, src, bytes);
        io_launch_up(dst, d_ring + at, bytes, st);
        return true;
    }

    cudaEvent_t kicker() const { return kick; }

    uint32_t begin_head_pick(unsigned long long*& out_ptr) {
        amax_tag = next_tag();
        amax_sent = sent;
        out_ptr = d_box->amax;
        return amax_tag;
    }
    bool pick_wait_checked(int rows, int* out, cudaStream_t st) {
        pick_wait(rows, out, st);
        return out[0] != -1;
    }
    void pick(const float* logits, int V, int rows, const Draw& d, int place, cudaStream_t st) {
        amax_tag = next_tag();
        amax_sent = sent;
        io_launch_pick(logits, V, rows, d, (uint32_t)place, room, d_box->amax, amax_tag, st);
    }
    void pick_wait(int rows, int* out, cudaStream_t st) {
        wait(st, [&] {
            for (int r = 0; r < rows; ++r) {
                const unsigned long long v = *const_cast<const volatile unsigned long long*>(&h_box->amax[r]);
                if ((uint32_t)(v >> 32) != amax_tag) return false;
                out[r] = (int)(uint32_t)v;
            }
            return true;
        });
        seen = std::max(seen, amax_sent);
    }

    // Where the head of the drafter writes its result, and the number that goes with it.
    MtpDraftBox* draft_box() { return &d_box->draft; }
    struct Ticket { uint32_t tag = 0; unsigned long long sent = 0; };
    Ticket draft_ticket() { return {next_tag(), sent}; }
    MtpDraftBox draft_wait(const Ticket& t, cudaStream_t st) {
        MtpDraftBox r{};
        wait(st, [&] {
            if (*const_cast<const volatile uint32_t*>(&h_box->draft.tag) != t.tag) return false;
            std::atomic_thread_fence(std::memory_order_acquire);
            r = h_box->draft;
            return r.tag == t.tag;
        });
        seen = std::max(seen, t.sent);
        return r;
    }
    uint32_t draft_tag() { return (last_draft = draft_ticket()).tag; }
    MtpDraftBox draft_wait(cudaStream_t st) { return draft_wait(last_draft, st); }

    void submit(cudaStream_t st) { send_launches(kick, st); }

private:
    struct alignas(64) Box {
        alignas(64) unsigned long long amax[IO_ROWS];
        alignas(64) MtpDraftBox draft;
    };
    template <class Seen>
    void wait(cudaStream_t st, Seen&& there) {
        submit(st);
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned n = 1; !there(); ++n) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
            if ((n & 4095) != 0 || std::chrono::steady_clock::now() - t0 < std::chrono::seconds(4)) continue;
            if (cudaStreamSynchronize(st) != cudaSuccess) lost("a stream failed");
            if (there()) return;
            lost("a result never came");
        }
    }
    [[noreturn]] void lost(const char* what) {
        std::fprintf(stderr, "[ncx] NCX_R3_IO: %s. NCX_R3_IO=0 turns this path off.\n", what);
        std::fflush(stderr);
        std::_Exit(9);
    }
    uint32_t next_tag() { return ++tag ? tag : ++tag; }

    int state = 0;  // 0 = not tried yet, 1 = usable, -1 = off
    uint32_t tag = 0, amax_tag = 0;
    Ticket last_draft;
    unsigned long long sent = 0, seen = 0, amax_sent = 0;  // slots given to the card / known to have been read
    Box *h_box = nullptr, *d_box = nullptr;
    uint8_t *h_ring = nullptr, *d_ring = nullptr;
    IoRoom room;
    cudaEvent_t kick = nullptr;
};

}  // namespace ncx
