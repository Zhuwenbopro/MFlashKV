#pragma once
// Stage 5.8 private, read-only test plan. Short runs use the PR #33 list.
// Long runs exercise an entire shuffled 1 GiB window (including warmup).
#include "hcu_read_order.h"
#include <array>
namespace s58 {
struct Case {
    unsigned round, qd, mode;
};
constexpr const char* names[] = {"base","cq","free","both","slot0","slot3","long0","long3"};
constexpr unsigned variants[] = {0,1,2,3,0,3,0,3};
constexpr auto plan = [] {
    std::array<Case,252> a{};
    unsigned pos = 0;
    for (unsigned r = 0; r < 5; ++r) {
        for (unsigned j = 0; j < 8; ++j) {
            const auto qd = s57::sizes[(3*r + (r%2 ? 7-j : j)) % 8];
            for (unsigned k = 0; k < 6; ++k)
                a[pos++] = {r+1,qd,(r+j+(r%2 ? 5-k : k))%6};
        }
    }
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned k = 0; k < 2; ++k)
                a[pos++] = {r+1, (r+j)%2 ? 1023u : 512u, 6+(r+j+k)%2};
    return a;
}();
constexpr unsigned length(unsigned qd, unsigned mode) {
    return mode >= 6 ? MFH_BLOCKS : s57::timed + 4 * qd;
}
constexpr uint32_t budget = [] {
    uint32_t sum = 0;
    for (const auto& c : plan) sum += length(c.qd,c.mode);
    return sum;
}();
static_assert(budget == 5355648 && budget <= MFH_MAX_BUDGET);

inline std::vector<uint32_t> long_order(uint32_t n, uint32_t seed) {
    std::vector<uint32_t> v(n);
    rp_order(v.data(),n,seed);
    return v;
}
} // namespace s58
