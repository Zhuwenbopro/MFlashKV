// CPU only. Pass a synthetic 1 GiB final image via stdin for each policy.
#include "hcu_mix_plan.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    using namespace mix;
    if (argc != 2 || std::strlen(argv[1]) != 1 || *argv[1] < '1' || *argv[1] > '3') return 2;
    const uint32_t mode = *argv[1] - '0';
    Layout layout;
    if (!layout.init()) return 3;
    std::vector<uint32_t> v(pages), seen(pages), readback(pages);
    std::array<uint32_t, capacity> slots{};
    uint32_t overwritten = 0, old = 0, mixed = 0, repeated = 0;
    for (uint32_t seq = 1; seq <= batches; ++seq) {
        const auto s = step(seq);
        bool multiple = false;
        const auto first = v[layout.block(s,0)];
        for (uint32_t i = 0; i < s.count; ++i) {
            const auto b = layout.block(s,i), id = layout.slot(seq,i);
            if (b >= pages || id >= capacity || slots[id] == seq || seen[b] == seq) return 4;
            slots[id] = seen[b] = seq;
            if (s.write) {
                overwritten += v[b] != 0;
                repeated += v[b] && readback[b] != v[b];
                v[b] = seq;
            } else {
                if (!v[b] || v[b] >= seq) return 5;
                if (seq <= batches - chunks) {
                    multiple |= v[b] != first;
                    old += v[b] + 1 < seq;
                }
                readback[b] = v[b];
            }
        }
        mixed += multiple;
    }
    if (readback != v || overwritten != 210203 || !old || !mixed || !repeated) return 6;
    uint32_t expected[1024], actual[1024];
    for (uint32_t b = 0; b < pages; ++b) {
        pattern(expected, mode, b, v[b]);
        if (std::fread(actual, sizeof(actual), 1, stdin) != 1 ||
            std::memcmp(expected, actual, sizeof(actual))) return 7;
    }
    if (std::fgetc(stdin) != EOF || std::ferror(stdin)) return 8;
    std::printf("PASS mix reference mode=%u overwritten=%u replaced_before_read=%u "
                "delayed_reads=%u multi_version_batches=%u\n", mode, overwritten, repeated, old, mixed);
}
