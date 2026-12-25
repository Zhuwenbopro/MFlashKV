#pragma once
#include "hip_runtime_api.h"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

// One simulated CTA at a time. No HIP runtime, driver, MMIO or network.
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __HIP_MEMORY_SCOPE_SYSTEM 0
#define __hip_atomic_load(ptr, order, scope) __atomic_load_n(ptr, order)
// Let a RAM controller observe MMIO stores and post a new CQE after ring wrap.
std::function<void(uint32_t*, uint32_t)> on_store;
void __hip_atomic_store(uint32_t* ptr, uint32_t val, int order, int) {
    __atomic_store_n(ptr, val, order);
    if (on_store) on_store(ptr, val);
}
#define __builtin_amdgcn_s_memrealtime wall_clock64
#define __ffsll __builtin_ffsll
#define __popcll __builtin_popcountll
#define __clzll __builtin_clzll
using std::min;
using std::max;
struct Index { uint32_t x; };
thread_local Index threadIdx{};
Index blockIdx{}, blockDim{64};
std::barrier barrier(64);
std::atomic<uint64_t> ticks{1};
uint64_t tick_step = 0; // Enable only when waiting for a deliberately missing CQE.
uint64_t wall_clock64() { return ticks.fetch_add(tick_step, std::memory_order_relaxed); }
void __syncthreads() { barrier.arrive_and_wait(); }
void __syncwarp() { __syncthreads(); }
uint32_t __lane_id() { return threadIdx.x; }
void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }
uint32_t atomicOr(uint32_t* p, uint32_t x) { return std::atomic_ref(*p).fetch_or(x); }
uint32_t atomicAdd(uint32_t* p, uint32_t x) { return std::atomic_ref(*p).fetch_add(x); }
void atomicMin(uint32_t* p, uint32_t x) {
    std::atomic_ref v(*p);
    auto old = v.load();
    while (old > x && !v.compare_exchange_weak(old, x)) {}
}
template <class T> T __shfl(T value, int src) {
    static T slot;
    if (threadIdx.x == uint32_t(src)) slot = value;
    __syncthreads();
    T copy = slot;
    __syncthreads();
    return copy;
}
uint64_t __ballot(bool value) {
    static std::atomic<uint64_t> mask;
    if (!threadIdx.x) mask.store(0);
    __syncthreads();
    if (value) mask.fetch_or(1ULL << threadIdx.x);
    __syncthreads();
    const auto result = mask.load();
    __syncthreads();
    return result;
}
bool __any(bool value) { return __ballot(value) != 0; }

enum hipError_t { hipSuccess, hipErrorStreamCaptureInvalidated, hipErrorStreamCaptureUnsupported };
constexpr int hipDeviceAttributeWallClockRate = 1;
hipError_t hipDeviceGetAttribute(int* khz, int, int) { *khz = 25000; return hipSuccess; }
hipError_t hipGetLastError() { return hipSuccess; }
using dim3 = Index;
template<class F, class... Args>
void hipLaunchKernelGGL(F kernel, dim3 grid, dim3 block, int, hipStream_t, Args... args) {
    blockDim = block;
    for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x) {
        std::vector<std::jthread> workers;
        for (uint32_t lane = 0; lane < blockDim.x; ++lane)
            workers.emplace_back([=] { threadIdx.x = lane; kernel(args...); });
    }
}
