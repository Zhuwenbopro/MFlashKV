#include "torch_read.hpp"
#include <cassert>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::hcu::torch_detail;

int main() {
    ReadOrder plan;
    std::vector<IoRequest> items(kMaxPages);
    std::vector<uint64_t> offsets(kMaxPages);
    std::vector<uint8_t> dst(size_t(kMaxPages) * kBlockBytes + 1);
    for (uint32_t i = 0; i < kMaxPages; ++i)
        offsets[i] = (i * 19u) % 1031;
    for (auto n : {1u, 1023u, 1024u, 1025u, kMaxPages, 7u, kMaxPages}) {
        for (auto mode : {ReadMode::Shuffled, ReadMode::Window, ReadMode::Batch}) {
            for (bool gather : {false, true}) {
                auto* base = dst.data() + unsigned(gather);
                plan.prepare(items.data(), n, 101, gather ? offsets.data() : nullptr, base, mode);
                std::vector<bool> seen(n);
                bool moved = false;
                for (uint32_t i = 0; i < n; ++i) {
                    const auto& item = items[i];
                    const auto diff = item.address - base;
                    assert(diff >= 0 && diff % kBlockBytes == 0);
                    const auto j = std::size_t(diff) / kBlockBytes;
                    assert(j < n && !seen[j] && !item.lkey);
                    assert(item.block_id == (gather ? offsets[j] : 101 + j));
                    seen[j] = true;
                    moved |= j != i;
                }
                if (mode != ReadMode::Shuffled)
                    assert(!moved);
                else if (n >= 1023)
                    assert(moved);
            }
        }
    }
}
