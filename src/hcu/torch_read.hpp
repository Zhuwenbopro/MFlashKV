#pragma once
#include "mflashkv/batch.hpp"
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>

namespace mflashkv::hcu::torch_detail {
// Software descriptors, not NVMe queue entries. Limit scratch space per open link.
inline constexpr uint32_t kMaxPages = 32768;
inline constexpr uint32_t kStripeDisks = 4;
enum class ReadMode : int { Batch = 0, Window = 1, Shuffled = 2 };

// Batch mode admits only one NVMe wave per link. Windowed modes refill
// slots in the kernel and can consume the full descriptor workspace.
inline uint32_t request_limit(ReadMode mode, uint32_t depth) {
    return mode == ReadMode::Batch ? std::min<uint32_t>(kMaxPages, depth - 1) : kMaxPages;
}

// Owned by a single serialized session. Only the length affects the permutation:
// tensor pointers, page lists and relative offsets must be rebound on every call.
class ReadOrder {
    uint32_t order_[kMaxPages];
    uint32_t cached_ = 0;

public:
    const uint32_t* permutation(uint32_t count, ReadMode mode) {
        const bool shuffle = mode == ReadMode::Shuffled && count > 1;
        if (shuffle && cached_ != count) {
            std::iota(order_, order_ + count, 0u);
            std::mt19937 rng(1791);
            std::shuffle(order_, order_ + count, rng);
            cached_ = count;
        }
        return shuffle ? order_ : nullptr;
    }

    void prepare(IoRequest* items, uint32_t count, uint64_t first, const uint64_t* pages,
                 uint8_t* dst, ReadMode mode) {
        const auto* order = permutation(count, mode);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t j = order ? order[i] : i;
            items[i] = {pages ? pages[j] : first + j, dst + std::size_t(j) * kBlockBytes, 0};
        }
    }
};

struct StripeAddress {
    uint32_t disk;
    uint64_t block;
};

// Divide before multiplying so even a stripe wider than UINT64_MAX / 4 is safe.
inline StripeAddress stripe_address(uint64_t page, uint64_t stripe) {
    const uint64_t stripe_id = page / stripe;
    return {uint32_t(stripe_id % kStripeDisks), stripe_id / kStripeDisks * stripe + page % stripe};
}

struct StripeRequests {
    IoRequest* items;
    ReadOrder* order;
    uint32_t limit;
    uint32_t count;
};

// Split before a request would exceed its peer's limit. Each queue can
// reorder its descriptors without changing the logical destination order.
inline uint32_t prepare_striped(StripeRequests (&peers)[kStripeDisks], const uint64_t* pages,
                                uint64_t remaining, uint64_t stripe, uint8_t* dst, ReadMode mode) {
    for (auto& peer : peers)
        peer.count = 0;
    uint32_t chunk = 0;
    for (; chunk < remaining; ++chunk) {
        auto& peer = peers[stripe_address(pages[chunk], stripe).disk];
        if (peer.count == peer.limit)
            break;
        ++peer.count;
    }
    const uint32_t* order[kStripeDisks];
    for (uint32_t disk = 0; disk < kStripeDisks; ++disk)
        order[disk] = peers[disk].order->permutation(peers[disk].count, mode);
    uint32_t next[kStripeDisks]{};
    for (uint32_t i = 0; i < chunk; ++i) {
        const auto [disk, block] = stripe_address(pages[i], stripe);
        const uint32_t pos = next[disk]++;
        const uint32_t slot = order[disk] ? order[disk][pos] : pos;
        peers[disk].items[slot] = {block, dst + std::size_t(i) * kBlockBytes, 0};
    }
    return chunk;
}
} // namespace mflashkv::hcu::torch_detail
