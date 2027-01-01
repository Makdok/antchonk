// ncx_card_hip.hpp - card memory for the small buffers (HIP only).
//
// The HIP runtime serves every allocation of at most 4 MiB from 64 MiB chunks of its own and rounds it up to a power of two. The trunk of the model
// alone asks for some 1,500 of them, and about a third of that memory is lost: 266 MiB, the room of a hundred experts. card_alloc() cuts them out of
// blocks of its own, to the next 4 KiB. Larger buffers go to the runtime as before, and so does everything when a block cannot be had.
// NCX_CARD_BLOCKS=0: the runtime's allocator for everything.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ncx {

class CardBlocks {
public:
    static CardBlocks& one() {
        static CardBlocks* b = new CardBlocks;  // never destroyed: the runtime may be gone by then
        return *b;
    }

    hipError_t get(void** p, size_t n) {
        if (!on_ || n == 0 || n > SMALL) return hipMalloc(p, n);
        const size_t need = (n + GRAIN - 1) & ~(GRAIN - 1);
        std::lock_guard<std::mutex> lock(mu_);
        int block = -1;
        size_t at = 0, gap = ~size_t{0};
        for (size_t b = 0; b < blocks_.size(); ++b)
            for (const auto& g : blocks_[b].gaps)
                if (g.second >= need && g.second < gap) { block = static_cast<int>(b); at = g.first; gap = g.second; }
        if (block < 0) {
            void* base = nullptr;
            if (hipMalloc(&base, BLOCK) != hipSuccess) {
                (void)hipGetLastError();
                return hipMalloc(p, n);
            }
            blocks_.push_back(Block{static_cast<uint8_t*>(base), {{0, BLOCK}}});
            block = static_cast<int>(blocks_.size()) - 1;
            at = 0;
            gap = BLOCK;
        }
        Block& k = blocks_[static_cast<size_t>(block)];
        k.gaps.erase(at);
        if (gap > need) k.gaps[at + need] = gap - need;
        *p = k.base + at;
        given_[*p] = Given{block, at, need};
        used_ += need;
        return hipSuccess;
    }

    hipError_t put(void* p) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            const auto it = given_.find(p);
            if (it != given_.end()) {
                const hipError_t e = hipDeviceSynchronize();  // as hipFree() does: a kernel in flight may still use it
                if (e != hipSuccess) return e;
                const Given g = it->second;
                given_.erase(it);
                used_ -= g.size;
                auto& gaps = blocks_[static_cast<size_t>(g.block)].gaps;
                auto here = gaps.emplace(g.at, g.size).first;
                if (const auto next = std::next(here); next != gaps.end() && here->first + here->second == next->first) {
                    here->second += next->second;
                    gaps.erase(next);
                }
                if (here != gaps.begin()) {
                    const auto before = std::prev(here);
                    if (before->first + before->second == here->first) {
                        before->second += here->second;
                        gaps.erase(here);
                    }
                }
                return hipSuccess;
            }
        }
        return hipFree(p);
    }

    size_t held() const { return blocks_.size() * BLOCK; }
    size_t used() const { return used_; }
    size_t count() const { return given_.size(); }

private:
    static constexpr size_t SMALL = size_t{4} << 20, BLOCK = size_t{32} << 20, GRAIN = 4096;
    struct Block {
        uint8_t* base;
        std::map<size_t, size_t> gaps;  // offset -> length
    };
    struct Given {
        int block;
        size_t at, size;
    };
    CardBlocks() {
        const char* v = std::getenv("NCX_CARD_BLOCKS");
        on_ = !(v && std::atoi(v) == 0);
    }
    bool on_ = true;
    std::mutex mu_;
    std::vector<Block> blocks_;
    std::unordered_map<void*, Given> given_;
    size_t used_ = 0;
};

template <typename T>
inline hipError_t card_alloc(T** p, size_t n) {
    void* q = nullptr;
    const hipError_t e = CardBlocks::one().get(&q, n);
    *p = static_cast<T*>(q);
    return e;
}
inline hipError_t card_free(void* p) { return CardBlocks::one().put(p); }

}  // namespace ncx

// The files of this folder name the calls by the names of CUDA: here they get the blocks.
#undef cudaMalloc
#define cudaMalloc(p, n) ::ncx::card_alloc((p), (n))
#undef cudaFree
#define cudaFree(p) ::ncx::card_free(const_cast<void*>(static_cast<const void*>(p)))
#endif
