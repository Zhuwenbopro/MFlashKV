// Physical slot layout used by load_cache_to_device_buffer_dsv4_mla.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <new>
#include <vector>

namespace mflashkv::c4 {
using u32 = uint32_t;
using u64 = uint64_t;
constexpr u32 Block = 4096, Page = 64, Value = 576, Scale = 8;
constexpr u32 Row = ((Value + Scale) * Page + Value - 1) / Value * Value;
static_assert(Row == 37440 && Row % 64 == 0 && Value % 64 == 0);

// First byte of the value, optional next block base and first byte of
// the scale in the compact staging tensor. dst is a physical C4 slot.
struct Item {
    u32 first, second, scale, dst;
};
static_assert(sizeof(Item) == 16);

#ifdef __HIPCC__
#define MF_C4_INLINE __host__ __device__ __forceinline__
#else
#define MF_C4_INLINE inline
#endif
MF_C4_INLINE u64 value_offset(u64 id) {
    return id / Page * Row + id % Page * Value;
}
MF_C4_INLINE u64 scale_offset(u64 id) {
    return id / Page * Row + Page * Value + id % Page * Scale;
}
MF_C4_INLINE u32 staged_value(const Item& item, u32 byte) {
    const u32 within = item.first % Block + byte;
    return within < Block ? item.first + byte : item.second + (within - Block);
}
#undef MF_C4_INLINE

struct Ref {
    u32 page, item, field;
};

// rows are contiguous CPU snapshots. Ignore padded requests and unused
// columns, whose contents can be stale. Outputs have capacity rows * width
// items and three times as many 4 KiB page IDs.
inline int map(const int64_t* src, const int32_t* dst, const int32_t* counts,
               u32 rows, u32 width, int32_t real, u32 blocks, u64 dst_bytes,
               Item* items, u32* pages, u32* sizes) {
    if (!src || !dst || !counts || !items || !pages || !sizes ||
        !width || !rows || real < 0 || u32(real) > rows || !blocks ||
        u64(rows) * width > (u64(1) << 32) / (3 * Block))
        return -EINVAL;
    sizes[0] = sizes[1] = 0;
    const u64 src_slots = u64(blocks) * Block / Row * Page;
    const u64 dst_slots = dst_bytes / Row * Page;
    // Reuse workspace across calls. Sorting the at-most-three references
    // per token reproduces the original np.unique page order exactly.
    thread_local std::vector<Ref> refs;
    thread_local std::vector<u32> destinations;
    refs.clear();
    destinations.clear();
    u32 n = 0;
    try {
        for (int32_t r = 0; r < real; ++r) {
            if (counts[r] < 0 || u32(counts[r]) > width)
                return -EINVAL;
            for (int32_t i = 0; i < counts[r]; ++i) {
                const u32 p = u32(r) * width + u32(i);
                if (u64(src[p]) >= src_slots || u64(dst[p]) >= dst_slots)
                    return -ERANGE;
                const u64 value = value_offset(src[p]), scale = scale_offset(src[p]);
                items[n] = {u32(value % Block), 0, u32(scale % Block), u32(dst[p])};
                refs.push_back({u32(value / Block), n, 0});
                if (value % Block + Value > Block)
                    refs.push_back({u32(value / Block + 1), n, 1});
                refs.push_back({u32(scale / Block), n, 2});
                destinations.push_back(u32(dst[p]));
                ++n;
            }
        }
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    std::sort(destinations.begin(), destinations.end());
    if (std::adjacent_find(destinations.begin(), destinations.end()) != destinations.end())
        return -EEXIST;
    std::sort(refs.begin(), refs.end(), [](const Ref& a, const Ref& b) {
        return a.page < b.page;
    });
    u32 used = 0;
    for (const auto& ref : refs) {
        if (!used || pages[used - 1] != ref.page)
            pages[used++] = ref.page;
        Item& item = items[ref.item];
        const auto base = (used - 1) * Block;
        if (!ref.field)
            item.first += base;
        else if (ref.field == 1)
            item.second = base;
        else
            item.scale += base;
    }
    sizes[0] = n;
    sizes[1] = used;
    return 0;
}
} // namespace mflashkv::c4
