#pragma once
#include "mflashkv/batch.hpp"
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>

namespace mflashkv::hcu::torch_detail {
// Software descriptors, not NVMe queue entries. Limit scratch space per open link.
inline constexpr uint32_t kMaxPages = 32768;
enum class ReadMode : int { Batch = 0, Window = 1, Shuffled = 2 };

// Owned by a single serialized session. Only the length affects the permutation:
// tensor pointers, page lists and relative offsets must be rebound on every call.
class ReadOrder {
    uint32_t order_[kMaxPages];
    uint32_t cached_ = 0;

public:
    void prepare(IoRequest* items, uint32_t count, uint64_t first, const uint64_t* pages,
                 uint8_t* dst, ReadMode mode) {
        const bool shuffle = mode == ReadMode::Shuffled && count > 1;
        if (shuffle && cached_ != count) {
            std::iota(order_, order_ + count, 0u);
            std::mt19937 rng(1791);
            std::shuffle(order_, order_ + count, rng);
            cached_ = count;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t j = shuffle ? order_[i] : i;
            items[i] = {pages ? pages[j] : first + j, dst + std::size_t(j) * kBlockBytes, 0};
        }
    }
};
} // namespace mflashkv::hcu::torch_detail
