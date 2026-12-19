// C++20 host-only logic test. No driver, controller, HIP runtime or block device.
// Reuse the exact issue and verifier kernel source, substituting CPU threads
// for lanes and atomics for doorbells. No timing conclusions are possible.
#include <atomic>
#include <barrier>
#include <thread>
#include <chrono>
#include <cassert>
#include <array>
#include <cstdint>
#include <functional>
#define MF_HOST_WAVE
#define __host__
#define __device__
#define __global__
#define __shared__ static
#define __hip_atomic_load(p, o, s) __atomic_load_n(p, o)
static bool inject_sqe = false;
static std::function<void(std::uint32_t*, std::uint32_t)> on_bell;
static void host_store(std::uint32_t* p, std::uint32_t v, int order) {
    __atomic_store_n(p, v, order);
    if (on_bell)
        on_bell(p, v);
}
static void host_store(std::uint64_t* p, std::uint64_t v, int order) {
    __atomic_store_n(p, v, order);
}
#define __hip_atomic_store(p, v, o, s) host_store(p, v, o)
#define atomicOr(p, v) __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST)
static std::barrier wave_barrier(64);
static void __syncthreads() {
    wave_barrier.arrive_and_wait();
}
static void __threadfence_system() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
#define __builtin_amdgcn_s_sleep(n) std::this_thread::yield()
static uint64_t wall_clock64() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
struct Index {
    unsigned x;
};
static thread_local Index threadIdx;
static thread_local Index blockDim{64};
// The kernel calls wave intrinsics in converged control flow. The second
// barrier keeps the next vote or shuffle from overwriting a slower reader.
static unsigned long long __ballot(int predicate) {
    static unsigned votes[256];
    votes[threadIdx.x] = predicate != 0;
    __syncthreads();
    unsigned long long mask = 0;
    for (unsigned k = 0; k < 64; k++)
        mask |= static_cast<unsigned long long>(votes[(threadIdx.x & ~63u) + k]) << k;
    __syncthreads();
    return mask;
}
static std::uint32_t __shfl_up(std::uint32_t x, unsigned delta, int width = 64) {
    static std::uint32_t values[64];
    assert(width > 0 && width <= 64 && !(width & (width - 1)));
    const unsigned lane = threadIdx.x;
    values[lane] = x;
    __syncthreads();
    const auto value = values[lane % unsigned(width) >= delta ? lane - delta : lane];
    __syncthreads();
    return value;
}

static std::uint32_t __shfl(std::uint32_t x, unsigned from, int width = 64) {
    static std::uint32_t values[64];
    assert(width == 64 && from < 64);
    values[threadIdx.x] = x;
    __syncthreads();
    const auto value = values[from];
    __syncthreads();
    return value;
}
static unsigned atomicCAS(unsigned* p, unsigned expected, unsigned next) {
    __atomic_compare_exchange_n(p, &expected, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return expected;
}
