#pragma once
// One deterministic 5.11 sequence per policy. Relative block IDs only.
#include "hcu_read_order.h"
#include <array>
#include <vector>

namespace mix {
constexpr uint32_t pages = 262144, capacity = 8192, chunks = pages / capacity;
constexpr uint32_t rounds = 112, batches = 2 * chunks + rounds * 8;
constexpr uint32_t sizes[] = {1,2,4,8,16,32,64,128,256,512,1022,1023,1024,1025,1536,2049};
struct Step {
    bool write;
    uint32_t count, start;
};
constexpr uint32_t cold(uint32_t r) { return 4096 + (7919 * r + 341) % 254000; }
constexpr Step step(uint32_t seq) {
    if (seq <= chunks) return {true, capacity, (seq - 1) * capacity};
    if (seq > batches - chunks) return {false, capacity, (batches - seq) * capacity};
    const uint32_t i = seq - chunks - 1, r = i / 8, part = i % 8;
    const uint32_t n = sizes[(7 * r + 11) % 16];
    // Write [0,n), then overwrite its upper half and revisit the mixed versions.
    // Other reads include a previous round's cold region and untouched seed pages.
    switch (part) {
        case 0: return {bool(r % 2), n, 0};
        case 1: return {true, n, 0};
        case 2: return {true, n, n / 2};
        case 3: return {false, n, 0};
        case 4: return {true, n, cold(r)};
        case 5: return {false, n, cold((r + rounds - 1) % rounds)};
        case 6: return {false, n, cold(r)};
        default: return {false, n, n / 2};
    }
}
struct Counts {
    uint32_t writes = 0, reads = 0, flushes = 0, bells = 0;
    constexpr void add(Step s, bool batch_flush) {
        (s.write ? writes : reads) += s.count;
        const bool flush = s.write && batch_flush;
        flushes += flush;
        bells += (s.count + 1022) / 1023 + flush;
    }
    constexpr uint32_t total() const { return writes + reads + flushes; }
};
constexpr Counts counts(bool batch_flush) {
    Counts c{};
    for (uint32_t i = 1; i <= batches; ++i) c.add(step(i), batch_flush);
    return c;
}
static_assert(batches == 960 && counts(true).writes == 472347 && counts(true).reads == 539253);
static_assert(counts(false).bells == 1752 && counts(true).flushes == 424 && counts(true).total() == 1012024);

struct Layout {
    std::vector<uint32_t> disk = std::vector<uint32_t>(pages);
    std::array<uint32_t, capacity> slots{};
    bool init() {
        rp_order(disk.data(), pages, RP_LBA_SEED);
        rp_order(slots.data(), capacity, RP_DST_SEED);
        std::vector<bool> seen(pages);
        for (uint32_t i = 0; i < pages; ++i) {
            const auto b = disk[i];
            if (b >= pages || seen[b] || (i && (disk[i-1] + 1 == b || b + 1 == disk[i-1]))) return false;
            seen[b] = true;
        }
        std::array<bool, capacity> used{};
        for (auto i : slots) {
            if (i >= capacity || used[i]) return false;
            used[i] = true;
        }
        for (uint32_t seq = 1; seq <= batches; ++seq) {
            auto s = step(seq);
            if (!s.count || s.count > capacity || s.start > pages - s.count) return false;
        }
        return true;
    }
    uint32_t block(Step s, uint32_t i) const {
        return disk[s.start + (s.write ? i : s.count - 1 - i)];
    }
    uint32_t slot(uint32_t seq, uint32_t i) const { return slots[(seq * 719 + i) % capacity]; }
};

// Tag each 64-byte sector with the physical block's relative index and the
// batch that last wrote it. The other words change with page, version and mode.
inline void pattern(uint32_t* dest, uint32_t mode, uint32_t block, uint32_t version) {
    const uint32_t seed = (block * 0x85ebca6bu + (mode << 24)) ^ (version * 0xa511e9b3u);
    for (uint32_t j = 0; j < 1024; j += 16) {
        dest[j] = block;
        dest[j+1] = (mode << 24) | (version << 8) | (j / 16);
        for (uint32_t k = 2; k < 16; ++k)
            dest[j+k] = seed ^ ((j+k) * 0x9e3779b9u);
    }
}
} // namespace mix
