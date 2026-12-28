// g++ -std=c++17 -O2 tests/hcu/hisparse_c4.cpp -o /tmp/c4test && /tmp/c4test
#include "../../src/hcu/hisparse_c4.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <set>

#ifdef NDEBUG
#error "C4 CPU regression needs assertions"
#endif

int main() {
    using namespace mflashkv::c4;
    constexpr u32 blocks = 1024, width = 128, rows = 3, cap = width * rows;
    constexpr u32 slots = blocks * Block / Row * Page;
    constexpr u32 buffer = Row * 5;
    std::mt19937 gen(5904);
    std::vector<uint8_t> host(blocks * Block), stage(3 * cap * Block);
    std::vector<uint8_t> dst(buffer + 2 * Block), ref;
    for (auto& x : host) x = uint8_t(gen());
    Item items[cap];
    u32 pages[3 * cap], sizes[2];
    int32_t counts[rows] = {0, 0, -1}, out[cap];
    int64_t src[cap];
    auto plan = [&](int real = 2) {
        return mflashkv::c4::map(src, out, counts, rows, width, real, blocks, buffer,
                                  items, pages, sizes);
    };
    for (u32 r = 0; r < 130; ++r) {
        std::fill(dst.begin(), dst.end(), uint8_t(r ^ 0xa5));
        ref = dst;
        std::set<u32> used;
        std::iota(out, out + cap, 0);
        std::shuffle(out, out + 2 * width, gen);
        counts[0] = r == 129 ? width : r;
        counts[1] = r == 129 ? width : width - r;
        std::fill_n(src, cap, -1);
        for (int row = 0; row < 2; ++row) {
            for (int i = 0; i < counts[row]; ++i) {
                const u32 where = row * width + i;
                const u32 s = i == 0 ? slots - 1 : (r % 2 ? gen() % slots : i);
                const u32 d = out[where];
                src[where] = s;
                // Byte oracle independent of the planner's page calculation.
                for (int sc = 0; sc < 2; ++sc) {
                    const auto pos = [sc](u32 id) {
                        return (id >> 6) * 37440 + (sc ? 36864 + (id & 63) * 8 : (id & 63) * 576);
                    };
                    const u32 n = sc ? 8 : 576;
                    std::memcpy(ref.data() + Block + pos(d), host.data() + pos(s), n);
                    used.insert(pos(s) / Block);
                    used.insert((pos(s) + n - 1) / Block);
                }
            }
        }
        assert(plan() == 0);
        assert(sizes[0] == u32(counts[0] + counts[1]) && sizes[1] == used.size());
        assert(std::equal(used.begin(), used.end(), pages));
        for (u32 i = 0; i < sizes[1]; ++i)
            std::memcpy(stage.data() + i * Block, host.data() + pages[i] * Block, Block);
        for (u32 i = 0; i < sizes[0]; ++i) {
            const auto& t = items[i];
            for (u32 k = 0; k < Value; k += 16)
                std::memcpy(dst.data() + Block + value_offset(t.dst) + k,
                            stage.data() + staged_value(t, k), 16);
            std::memcpy(dst.data() + Block + scale_offset(t.dst), stage.data() + t.scale, 8);
        }
        assert(dst == ref);
    }
    assert(plan(0) == 0 && !sizes[0] && !sizes[1]);
    assert(plan(4) == -EINVAL && plan(-1) == -EINVAL);
    assert(plan(3) == -EINVAL); // Last row has a stale count and is usually inactive.
    counts[0] = width + 1;
    assert(plan(1) == -EINVAL);
    counts[0] = 2;
    src[1] = slots;
    assert(plan(1) == -ERANGE);
    src[1] = -1;
    assert(plan(1) == -ERANGE);
    src[1] = 0;
    out[1] = 5 * Page;
    assert(plan(1) == -ERANGE);
    out[1] = out[0];
    assert(plan(1) == -EEXIST);
    std::puts("PASS C4 compact maps, 130 mixed plans, split values, scales, guards, invalid slots");
}
