#pragma once
#include <array>
#include <cstdint>
namespace s59 {
#if defined(S59_ORDERING) && S59_ORDERING
enum Mode : uint32_t { Io, Compute, Serial, Split, Dual, Wave, PostedFirst, Lead };
inline constexpr const char* names[] = {"io","compute","serial","split","dual","wave","posted","lead"};
#else
enum Mode : uint32_t { Io, Compute, Serial, Split, Dual, Wave };
inline constexpr const char* names[] = {"io","compute","serial","split","dual","wave"};
#endif
struct Job {
    uint32_t round, qd, n, reps;
    Mode mode;
};
#if defined(S59_ORDERING) && S59_ORDERING
inline constexpr auto plan = [] {
    std::array<Job,84> a{};
    unsigned pos = 0;
    for (unsigned r = 0; r < 5; ++r) {
        constexpr Mode small[] = {Io,Compute,Serial,Dual,PostedFirst,Lead};
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned k = 0; k < 6; ++k)
                a[pos++] = {r+1,(r+j)%2 ? 1023u : 512u,8192u,1u,small[(r+j+(r%2 ? 5-k : k))%6]};
    }
    for (unsigned r = 0; r < 3; ++r) {
        constexpr Mode large[] = {Serial,Dual,PostedFirst,Lead};
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned k = 0; k < 4; ++k)
                a[pos++] = {r+1,(r+j)%2 ? 1023u : 512u,262144u,24u,large[(r+j+k)%4]};
    }
    return a;
}();
inline constexpr uint32_t planned_reads = 6701056;
#else
inline constexpr auto plan = [] {
    std::array<Job,123> a{};
    unsigned pos = 0;
    for (unsigned r = 0; r < 5; ++r) {
        for (unsigned size = 0; size < 2; ++size) {
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned qd = (r+j)%2 ? 1023 : 512;
                for (unsigned k = 0; k < 5; ++k) {
                    const auto m = Mode((r+j+(r%2 ? 4-k : k))%5);
                    a[pos++] = {r+1,qd,size ? 262144u : 8192u,size ? 24u : 1u,m};
                }
            }
        }
        a[pos++] = {r+1,1023,262144,24,Wave};
    }
    for (unsigned r = 0; r < 3; ++r) {
        constexpr Mode extra[] = {Compute,Serial,Dual};
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned k = 0; k < 3; ++k)
                a[pos++] = {r+1,512,262144,(r+j)%2 ? 48u : 8u,extra[(r+j+k)%3]};
    }
    return a;
}();
inline constexpr uint32_t planned_reads = 15269888;
#endif
inline constexpr uint32_t budget = [] {
    uint32_t total = 0;
    for (const auto& j : plan)
        if (j.mode != Compute) total += j.n;
    return total;
}();
static_assert(budget == planned_reads && budget <= MFH_MAX_BUDGET);
} // namespace s59
