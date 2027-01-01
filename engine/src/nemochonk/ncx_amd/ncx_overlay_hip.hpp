// ncx_overlay_hip.hpp - the KV cache laid over the end of the expert pool, on AMD (HIP virtual memory management). NCX_ELASTIC_KV=0 turns it off.
//
// K, V and the indexer keys of the whole context take 10 KiB per token in bf16: 5 GiB for 524288 tokens, nearly all of it empty while a conversation is short.
// The chunks behind them are created once, at start, and mapped twice: in the arrays of the KV, each contiguous in virtual memory, and behind the memory of the pool,
// contiguous with it. The pool keeps experts in the chunks that the context has not reached. The chunks of the highest positions come first there and those of the
// lowest ones last, so the pool only ever shrinks from its end. Growing is bookkeeping: no allocation, no driver call, no address that moves.
//
// Nothing in the card knows who a chunk belongs to: a row written before the pool has given its chunk up lands in the weights of an expert. So Engine::ensure_kv_for()
// comes before every write to the KV, and only Engine::reset() gives rows back.
//
// Included by ncx_kvarena.hpp, in place of the CUDA classes of the same names.
#pragma once
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ncx {
namespace vm {

constexpr size_t CHUNK = (size_t)2 << 20;  // what the KV and the pool pass to each other: 4096 rows of K or V, 8192 indexer keys (bf16)
constexpr size_t PIECE = (size_t)1 << 30;  // the pool's own memory is made of pieces of that size at most

typedef hipMemGenericAllocationHandle_t Handle;

inline hipMemAllocationProp prop(int dev) {
    hipMemAllocationProp p = {};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
inline uint8_t* reserve(size_t bytes) {
    void* p = nullptr;
    return hipMemAddressReserve(&p, bytes, 0, nullptr, 0) == hipSuccess ? static_cast<uint8_t*>(p) : nullptr;
}
inline Handle create(int dev, size_t bytes) {
    hipMemAllocationProp p = prop(dev);
    Handle h = nullptr;
    return hipMemCreate(&h, bytes, &p, 0) == hipSuccess ? h : nullptr;
}
inline bool map(int dev, uint8_t* at, size_t bytes, Handle h) {
    if (hipMemMap(at, bytes, 0, h, 0) != hipSuccess) return false;
    hipMemAccessDesc d = {};
    d.location = prop(dev).location;
    d.flags = hipMemAccessFlagsProtReadWrite;
    if (hipMemSetAccess(at, bytes, &d, 1) == hipSuccess) return true;
    (void)hipMemUnmap(at, bytes);
    return false;
}

// x -> 3 x + 1 in place over two chunks, read by their first addresses (0, 1) and written by the second ones (1, 0)
__global__ void k_vm_check(const uint32_t* first, uint32_t* second, int words) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < 2 * words; i += (int)(gridDim.x * blockDim.x))
        second[i < words ? i + words : i - words] = first[i] * 3u + 1u;
}

// What the overlay relies on: chunks with memory of their own (some runtimes for Windows map them all to the same one), a chunk that can sit at two addresses, copies that
// run from one chunk into the next. nullptr = all of it holds, otherwise what does not.
inline const char* check(int dev) {
    int has = 0;
    size_t gran = 0;
    hipMemAllocationProp p = prop(dev);
    if (hipDeviceGetAttribute(&has, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || !has) return "this card has no virtual memory management";
    if (hipMemGetAllocationGranularity(&gran, &p, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0 || CHUNK % gran != 0) return "memory cannot be mapped by 2 MiB";
    uint8_t* at = reserve(4 * CHUNK);
    if (!at) return "no address range could be reserved";
    const char* why = nullptr;
    Handle h[2] = {create(dev, CHUNK), create(dev, CHUNK)};
    const int which[4] = {0, 1, 1, 0};
    int n = 0;
    while (n < 4 && h[which[n]] && map(dev, at + (size_t)n * CHUNK, CHUNK, h[which[n]])) ++n;
    if (n < 4) why = n < 2 ? "chunks cannot be mapped" : "a chunk cannot be mapped twice";
    uint32_t* host = nullptr;
    if (!why && hipHostMalloc(&host, 2 * CHUNK, 0) != hipSuccess) why = "no pinned memory for the self-test";
    if (!why) {
        const int words = (int)(CHUNK / 4);
        auto word = [](int i) { return (uint32_t)i * 2654435761u; };
        for (int i = 0; i < 2 * words; ++i) host[i] = word(i);
        bool ok = hipMemcpyAsync(at, host, 2 * CHUNK, hipMemcpyHostToDevice, nullptr) == hipSuccess;
        k_vm_check<<<64, 256>>>(reinterpret_cast<const uint32_t*>(at), reinterpret_cast<uint32_t*>(at + 2 * CHUNK), words);
        for (int side = 0; side < 2 && ok; ++side) {
            ok = hipDeviceSynchronize() == hipSuccess;
            std::memset(host, 0, 2 * CHUNK);
            ok = ok && hipMemcpyAsync(host, at + (size_t)side * 2 * CHUNK, 2 * CHUNK, hipMemcpyDeviceToHost, nullptr) == hipSuccess && hipDeviceSynchronize() == hipSuccess;
            for (int i = 0; i < 2 * words && ok; ++i) ok = host[side == 0 ? i : i < words ? i + words : i - words] == word(i) * 3u + 1u;
        }
        if (!ok) why = "chunks share their memory, or do not show the same content at their two addresses";
    }
    if (host) (void)hipHostFree(host);
    while (n-- > 0) (void)hipMemUnmap(at + (size_t)n * CHUNK, CHUNK);
    for (Handle x : h) if (x) (void)hipMemRelease(x);
    (void)hipMemAddressFree(at, 4 * CHUNK);
    return why;
}

}  // namespace vm

// The arrays of the KV. They are backed for the whole context from the start, but only their first rows() rows are the KV's to use: the other chunks are lent to the pool.
// Nothing is unmapped at exit: that takes longer than the end of the process, which does it as well.
class KvArena {
public:
    struct Chunk {
        vm::Handle h;
        size_t rows;  // the KV needs the chunk once it holds that many rows
    };

    // max_rows: the context. The first `rest` rows are never lent, so a short conversation takes nothing back.
    void init(int dev, size_t max_rows, size_t rest) {
        dev_ = dev;
        max_ = max_rows;
        rest_ = rows_ = std::min(rest, max_rows);
    }
    // One more array, not zeroed. nullptr = the card has no room for it; the arrays made before stay as they are.
    uint8_t* add(size_t row_bytes) {
        const size_t n = (max_ * row_bytes + vm::CHUNK - 1) / vm::CHUNK, had = chunks_.size();
        uint8_t* at = vm::reserve(n * vm::CHUNK);
        if (!at) return nullptr;
        for (size_t i = 0; i < n; ++i) {
            const vm::Handle h = vm::create(dev_, vm::CHUNK);
            if (h && vm::map(dev_, at + i * vm::CHUNK, vm::CHUNK, h)) {
                chunks_.push_back({h, i * vm::CHUNK / row_bytes + 1});
                continue;
            }
            if (h) (void)hipMemRelease(h);
            while (i-- > 0) {
                (void)hipMemUnmap(at + i * vm::CHUNK, vm::CHUNK);
                (void)hipMemRelease(chunks_[had + i].h);
            }
            chunks_.resize(had);
            (void)hipMemAddressFree(at, n * vm::CHUNK);
            return nullptr;
        }
        return at;
    }

    size_t rows() const { return rows_; }
    size_t rest() const { return rest_; }
    void ensure(size_t rows) { rows_ = std::max(rows_, std::min(rows, max_)); }
    void shrink(size_t rows) { rows_ = std::min(rows_, std::max(rows, rest_)); }

    const std::vector<Chunk>& chunks() const { return chunks_; }
    size_t mapped_bytes() const {  // what the KV holds now
        size_t n = 0;
        for (const Chunk& c : chunks_) n += c.rows <= rows_;
        return n * vm::CHUNK;
    }
    size_t reserved_bytes() const { return chunks_.size() * vm::CHUNK; }  // what it holds at the end of the context

private:
    int dev_ = 0;
    size_t max_ = 0, rest_ = 0, rows_ = 0;
    std::vector<Chunk> chunks_;
};

// The pool of experts: memory of its own, then the chunks lent by the KV, all of it contiguous.
class PoolArena {
public:
    // False = nothing is left allocated: the caller tries a smaller pool, or a plain one.
    bool init(int dev, size_t own_bytes, const KvArena& kv) {
        std::vector<KvArena::Chunk> lent;
        for (const KvArena::Chunk& c : kv.chunks())
            if (c.rows > kv.rest()) lent.push_back(c);
        std::stable_sort(lent.begin(), lent.end(), [](const KvArena::Chunk& a, const KvArena::Chunk& b) { return a.rows > b.rows; });
        const size_t own = own_bytes / vm::CHUNK * vm::CHUNK, total = own + lent.size() * vm::CHUNK;
        uint8_t* at = own > 0 ? vm::reserve(total) : nullptr;
        if (!at) return false;
        std::vector<vm::Handle> made;
        size_t done = 0;
        bool ok = true;
        while (ok && done < own) {
            const size_t n = std::min(vm::PIECE, own - done);
            const vm::Handle h = vm::create(dev, n);
            ok = h && vm::map(dev, at + done, n, h);
            if (ok) { made.push_back(h); done += n; }
            else if (h) (void)hipMemRelease(h);
        }
        size_t k = 0;
        while (ok && k < lent.size()) {
            ok = vm::map(dev, at + own + k * vm::CHUNK, vm::CHUNK, lent[k].h);
            if (ok) ++k;
        }
        if (!ok) {
            while (k-- > 0) (void)hipMemUnmap(at + own + k * vm::CHUNK, vm::CHUNK);
            for (size_t i = 0; i < made.size(); ++i) {
                (void)hipMemUnmap(at + i * vm::PIECE, std::min(vm::PIECE, own - i * vm::PIECE));
                (void)hipMemRelease(made[i]);
            }
            (void)hipMemAddressFree(at, total);
            return false;
        }
        base_ = at;
        own_ = own;
        end_ = total;
        lent_.clear();
        for (const KvArena::Chunk& c : lent) lent_.push_back(c.rows);
        return true;
    }

    uint8_t* base() const { return base_; }
    size_t own_bytes() const { return own_; }                                            // never given up
    size_t reserved_bytes() const { return own_ + lent_.size() * vm::CHUNK; }            // the pool when nothing is taken back
    size_t mapped_bytes() const { return end_; }                                         // where it ends now
    size_t end_for(size_t rows) const {                                                  // where it has to end for the KV to hold `rows` rows
        const auto it = std::partition_point(lent_.begin(), lent_.end(), [&](size_t r) { return r > rows; });
        return own_ + (size_t)(it - lent_.begin()) * vm::CHUNK;
    }
    // Keeps the first `keep` bytes and gives up the whole chunks behind them. Returns the bytes given up.
    size_t trim_to(size_t keep) {
        const size_t before = end_;
        end_ = std::min(end_, std::max(own_, (keep + vm::CHUNK - 1) / vm::CHUNK * vm::CHUNK));
        return before - end_;
    }
    size_t grow_to(size_t target) { return end_ = std::max(end_, std::min(target, reserved_bytes())); }

private:
    uint8_t* base_ = nullptr;
    size_t own_ = 0, end_ = 0;
    std::vector<size_t> lent_;  // KvArena::Chunk::rows of the chunks behind the pool's own memory, highest first
};

}  // namespace ncx
