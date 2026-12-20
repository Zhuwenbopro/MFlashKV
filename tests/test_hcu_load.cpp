// CPU only. Compare the final image from stdin after replaying every request.
#include "hcu_mix_plan.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    using namespace mix;
    if (argc != 2 || std::strlen(argv[1]) != 1 || *argv[1] < '1' || *argv[1] > '3') return 2;
    const uint32_t mode = *argv[1] - '0', passes = mode == 2 ? 1 : 64;
    static_assert(batches * 64 <= 0xffff && chunks == 32);
    Layout layout;
    if (!layout.init()) return 3;

    // Keep the physical model across pass boundaries. The logical oracle
    // starts empty each pass, so a stale read from an earlier pass fails.
    std::vector<uint32_t> media(pages), last(pages), readback(pages), seen(pages);
    std::array<uint32_t, capacity> slots{};
    Counts totals{};
    uint32_t overwritten = 0, repeated = 0, delayed = 0, mixed = 0;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const auto base = pass * batches;
        std::fill(last.begin(), last.end(), 0);
        for (uint32_t local = 1; local <= batches; ++local) {
            const auto seq = base + local;
            const auto s = step(local);
            totals.add(s, mode == 3);
            const bool fill = local <= chunks, verify = local > batches - chunks;
            if ((fill && (!s.write || s.count != capacity || s.start != (local - 1) * capacity)) ||
                (verify && (s.write || s.count != capacity || s.start != (batches - local) * capacity)))
                return 4;
            uint32_t first = 0;
            bool multiple = false;
            for (uint32_t i = 0; i < s.count; ++i) {
                const auto b = layout.block(s, i), slot = layout.slot(seq, i);
                const auto pos = s.start + (s.write ? i : s.count - 1 - i);
                if (b >= pages || b != layout.disk[pos] || slot >= capacity ||
                    seen[b] == seq || slots[slot] == seq) return 5;
                seen[b] = slots[slot] = seq;
                if (s.write) {
                    overwritten += media[b] != 0;
                    repeated += media[b] && readback[b] != media[b];
                    media[b] = seq;
                    last[pos] = local;
                } else {
                    if (!last[pos] || last[pos] >= local || media[b] != base + last[pos]) {
                        std::fprintf(stderr, "read mismatch seq=%u block=%u expected=%u actual=%u\n",
                                     seq, b, base + last[pos], media[b]);
                        return 6;
                    }
                    if (!verify) {
                        if (!i) first = last[pos];
                        multiple |= last[pos] != first;
                        delayed += last[pos] + 1 < local;
                    }
                    readback[b] = media[b];
                }
            }
            mixed += multiple;
        }
        if (readback != media) return 7;
    }
    if (totals.writes != passes * 472347 || totals.reads != passes * 539253 ||
        totals.flushes != (mode == 3 ? passes * 424 : 0) ||
        totals.bells != passes * 1752 + totals.flushes || overwritten != totals.writes - pages ||
        repeated != passes * 100660 || delayed != passes * 246638 || mixed != passes * 201) return 8;

    uint32_t expected[1024], actual[1024];
    for (uint32_t b = 0; b < pages; ++b) {
        pattern(expected, mode, b, media[b]);
        if (std::fread(actual, sizeof(actual), 1, stdin) != 1 ||
            std::memcmp(actual, expected, sizeof(actual))) {
            std::fprintf(stderr, "final image mismatch block=%u version=%u\n", b, media[b]);
            return 9;
        }
    }
    if (std::fgetc(stdin) != EOF || std::ferror(stdin)) return 10;
    std::printf("PASS load reference mode=%u passes=%u batches=%u writes=%u reads=%u "
                "flushes=%u hdp=%u overwritten=%u replaced_before_read=%u delayed_reads=%u "
                "multi_version_batches=%u\n", mode, passes, passes * batches, totals.writes,
                totals.reads, totals.flushes, totals.bells, overwritten, repeated, delayed, mixed);
}
