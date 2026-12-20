#pragma once
// Test-only readers for ABI 3. The no-copy control consumes completions but
// never delivers application data. It cannot be selected by the public API.
#include "mflashkv/detail/hcu_queue.hpp"
#include <array>

namespace rp {
using namespace mflashkv;
namespace d = mflashkv::hcu::detail;
struct Case {
    const char* name;
    uint32_t n;
    uint32_t start;
    bool sink;
    int kind;
};
struct Timing {
    uint64_t post, poll, check, copy, other, loops, ready, empty;
};
constexpr auto plan = [] {
    std::array<Case, 164> all{};
    constexpr Case full[]{
        {"warm", 262144, 0, false, 0},
        {"base", 262144, 0, false, 11},
        {"opt", 262144, 0, false, 0},
        {"raw", 262144, 0, true, 1},
        {"wide", 262144, 0, false, 12},
        {"wraw", 262144, 0, true, 13},
        {"topt", 262144, 0, false, 14},
        {"twide", 262144, 0, false, 15},
        {"base", 262144, 0, false, 11},
        {"twide", 262144, 0, false, 15},
        {"topt", 262144, 0, false, 14},
        {"wraw", 262144, 0, true, 13},
        {"wide", 262144, 0, false, 12},
        {"raw", 262144, 0, true, 1},
        {"opt", 262144, 0, false, 0},
        {"raw", 262144, 0, true, 1},
        {"wide", 262144, 0, false, 12},
        {"wraw", 262144, 0, true, 13},
        {"topt", 262144, 0, false, 14},
        {"twide", 262144, 0, false, 15},
        {"base", 262144, 0, false, 11},
        {"opt", 262144, 0, false, 0},
        {"raw", 262144, 0, true, 1},
        {"opt", 262144, 0, false, 0},
        {"base", 262144, 0, false, 11},
        {"twide", 262144, 0, false, 15},
        {"topt", 262144, 0, false, 14},
        {"wraw", 262144, 0, true, 13},
        {"wide", 262144, 0, false, 12},
        {"wraw", 262144, 0, true, 13},
        {"topt", 262144, 0, false, 14},
        {"twide", 262144, 0, false, 15},
        {"base", 262144, 0, false, 11},
        {"opt", 262144, 0, false, 0},
        {"raw", 262144, 0, true, 1},
        {"wide", 262144, 0, false, 12},
    };
    uint32_t i = 0;
    for (auto c : full) all[i++] = c;
    for (uint32_t j = 0; j < 128; ++j)
        all[i++] = {"batch64", 64, 64 * j, false, 0};
    return all;
}();
constexpr uint32_t budget = [] {
    uint32_t n = 0;
    for (const auto& c : plan) n += c.n;
    return n;
}();

struct Tape {
    Timing t;
    uint64_t last;
};

// Times are leader intervals, not a sum over threads. DMA can overlap any
// interval. Post covers follow-up waves only. Empty polls keep their own count.
template <int Width, int Limit, bool Vector, bool Sink, bool Trace, bool Prefetch>
struct Path {
    static constexpr uint32_t lanes = Width, scan = Limit;
    Tape* tape;
    __device__ __forceinline__ void stamp(d::Step step, uint32_t n = 0) {
        if constexpr (Trace) {
            if (!threadIdx.x) {
                asm volatile("" ::: "memory");
                const uint64_t now = wall_clock64();
                asm volatile("" ::: "memory");
                auto& t = tape->t;
                const uint64_t delta = now - tape->last;
                if (step == d::Step::Post) t.post += delta;
                if (step == d::Step::Poll) {
                    t.poll += delta;
                    t.ready += n;
                    t.empty += !n;
                    ++t.loops;
                }
                if (step == d::Step::Check) t.check += delta;
                if (step == d::Step::Copy) t.copy += delta;
                if (step == d::Step::End) t.other += delta;
                tape->last = now;
            }
        }
        return;
    }
    __device__ __forceinline__ void move(uint8_t* dst, const uint8_t* src, uint32_t lane, uint32_t width) const {
        if constexpr (!Sink) {
            if constexpr (Prefetch) {
                d::DefaultRead{}.move(dst, src, lane, width);
                return;
            }
            if constexpr (Vector) {
                if (((uintptr_t(dst) | uintptr_t(src)) & 15u) == 0) {
                    auto* out = reinterpret_cast<uint4*>(dst);
                    const auto* in = reinterpret_cast<const uint4*>(src);
#pragma unroll
                    for (unsigned i = 0; i < 256 / Width; ++i)
                        out[lane + i * Width] = in[lane + i * Width];
                    return;
                }
            }
            d::copy_page(dst, src, lane, width);
        }
        return;
    }
};
template <int Kind>
__global__ __launch_bounds__(512) void consume(const IoBatch* b, Timing* tm) {
    __shared__ d::Scratch scratch;
    Tape tape{};
    constexpr int width = Kind == 4 ? 128 : (Kind == 3 || Kind == 6 || Kind == 9) ? 64 : 32;
    constexpr bool vec = (Kind >= 2 && Kind <= 4) || Kind == 6 || Kind == 9;
    constexpr bool sink = Kind == 1 || Kind == 8 || Kind == 13;
    constexpr int scan = (Kind == 5 || Kind == 6) ? 128 : 1024;
    using Reader = Path<width, scan, vec, sink, ((Kind >= 7 && Kind <= 9) || Kind >= 14), Kind == 10 || Kind >= 14>;
    d::finish(*b, Operation::Read, {threadIdx.x, blockDim.x, &scratch}, Reader{&tape});
    if constexpr ((Kind >= 7 && Kind <= 9) || Kind >= 14)
        if (!threadIdx.x) *tm = tape.t;
    return;
}
// Diagnostic change to first-wave preparation only. Doorbell ownership,
// HDP ordering, depth and validation are shared with the standard entry.
__global__ __launch_bounds__(512) void wide_submit(const IoBatch* b) {
    __shared__ d::Scratch scratch;
    d::issue(*b, Operation::Read, {threadIdx.x, blockDim.x, &scratch});
    return;
}
inline int launch(int kind, const IoBatch* b, hipStream_t stream, Timing* tm) {
    if (kind < 0 || kind > 15) return 1;
    if (kind == 12 || kind == 13 || kind == 15) {
        wide_submit<<<1,512,0,stream>>>(b);
        if (hipGetLastError() != hipSuccess) return 1;
    } else if (hcu::read_submit(b, 1, stream)) return 1;
    switch (kind) {
        case 0: return hcu::read_wait(b, 1, stream);
        case 1: consume<1><<<1,512,0,stream>>>(b,tm); break;
        case 2: consume<2><<<1,512,0,stream>>>(b,tm); break;
        case 3: consume<3><<<1,512,0,stream>>>(b,tm); break;
        case 4: consume<4><<<1,512,0,stream>>>(b,tm); break;
        case 5: consume<5><<<1,512,0,stream>>>(b,tm); break;
        case 6: consume<6><<<1,512,0,stream>>>(b,tm); break;
        case 7: consume<7><<<1,512,0,stream>>>(b,tm); break;
        case 8: consume<8><<<1,512,0,stream>>>(b,tm); break;
        case 9: consume<9><<<1,512,0,stream>>>(b,tm); break;
        case 10: consume<10><<<1,512,0,stream>>>(b,tm); break;
        case 11: consume<11><<<1,512,0,stream>>>(b,tm); break;
        case 12: return hcu::read_wait(b, 1, stream);
        case 13: consume<1><<<1,512,0,stream>>>(b,tm); break;
        case 14:
        case 15: consume<14><<<1,512,0,stream>>>(b,tm); break;
        default: return 1;
    }
    return hipGetLastError() != hipSuccess;
}
} // namespace rp
