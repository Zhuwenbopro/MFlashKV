// CPU-only test of the exact same dword-to-lane mapping and comparison.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../include/ro.h"
using U = uint32_t;
constexpr U D = RO_QD;
static_assert(D == 2048);
struct alignas(64) Cmd {
    U dw[16];
};
struct alignas(4096) Rings {
    Cmd sq[D];
};
#include "../src/verify_lane.hpp"
static void require(bool x) {
    if (!x)
        std::abort();
}
int main() {
    Rings r{};
    for (U n : {4u, 8u, 16u, 32u, 64u}) {
        unsigned long long flips = 0, nominal = 0;
        // With multiple groups in a batch, lane_diff is called on individual
        // 64-command tiles. Sweep every possible physical start for that tile.
        for (U first = 0; first < D; first++) {
            U expected[64 * 16]{};
            for (U j = 0; j < n; j++) {
                U* row = expected + 16 * j;
                row[0] = 2u | (((0xfffau + first + j) & 65535u) << 16);
                row[1] = 1;
                row[6] = 0x111000u + 4096 * j;
                row[7] = 0x423;
                row[10] = MF_WINDOW_LBA + 8 * j;
                row[12] = 7;
                memcpy(r.sq[(first + j) % D].dw, row, 64);
            }
            auto check = [&](int bad, U mask) {
                U hits = 0;
                for (U lane = 0; lane < 64; lane++) {
                    U v = lane_diff(&r, expected, first, n, lane);
                    if (v) {
                        hits++;
                        require(bad >= 0 && U(bad) % 64 == lane && v == mask);
                    }
                }
                require(hits == (bad < 0 ? 0u : 1u));
            };
            check(-1, 0);
            nominal++;
            // Single-bit exhaustive checks start at a page boundary,
            // inside a page, and immediately before wrapping the ring.
            if (first != 0 && first != D / 2 - 3 && first != D - 1)
                continue;
            for (U w = 0; w < 16 * n; w++)
                for (U bit = 0; bit < 32; bit++) {
                    U& target = r.sq[(first + w / 16) % D].dw[w % 16];
                    U mask = 1u << bit;
                    target ^= mask;
                    check(w, mask);
                    target ^= mask;
                    flips++;
                }
            // Two identical errors handled by the same lane must not cancel.
            if (n >= 8) {
                r.sq[first].dw[2] ^= 8;
                r.sq[(first + 4) % D].dw[2] ^= 8;
                check(2, 8);
            }
        }
        printf("PASS tile=%u offsets=%llu rejected_single_bit_errors=%llu\n", n, nominal, flips);
    }
}
