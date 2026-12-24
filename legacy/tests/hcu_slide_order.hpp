#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
// Reproduce MiniMax-AI/MFlashKV 17bd23b examples/hip/local_latency.cc,
// including the 4*QD prefix. Timing excludes this prefix, IO budget includes it.
namespace s57 {
constexpr uint32_t sizes[] = {1,16,32,64,128,256,512,1023};
constexpr uint32_t timed = 8192;
inline std::vector<uint32_t> offsets(uint32_t qd) {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<uint64_t> pick(0, 262143);
    std::vector<uint32_t> v(timed + 4 * qd);
    for (auto& b : v) b = uint32_t(pick(rng));
    return v;
}
inline std::vector<uint32_t> targets(uint32_t n) {
    std::vector<uint32_t> v(n);
    std::iota(v.begin(), v.end(), 0u);
    std::mt19937_64 rng(19330818);
    std::shuffle(v.begin(), v.end(), rng);
    return v;
}
} // namespace s57
