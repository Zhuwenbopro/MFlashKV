#include <hip/hip_runtime.h>
#include "mflashkv/hcu.hpp"
#ifndef MFLASHKV_HCU_LOCAL_ONLY
#include "batch.hpp"
#else
#include "local_only.hpp"
#endif
#include "local.hpp"
#include "dispatch.hpp"
#include "window.hpp"
#include <cstdio>

namespace mflashkv::hcu {
namespace {
template <class Group>
__device__ inline void issue_impl(const IoBatch* batches, Operation op, WritePolicy policy, const Group& lanes) {
    const auto b = batches[blockIdx.x];
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->remote.nvme.depth);
    if (!lanes.rank) {
        q->state.submit.count = 0;
        q->state.write_policy = policy;
    }
    __syncthreads();
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        (policy == WritePolicy::Fua || q->transport == LinkTransport::Local) &&
        detail::post_link(q, lanes, op, b.requests.items, wave, b.results))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + lanes.rank; i < min(count, b.requests.capacity); i += lanes.size)
        b.results[i] = {code, 0, 0, 0};
}

template <bool Pipelined, class Group>
__device__ inline void finish_impl(const IoBatch* batches, const Group& lanes) {
    __shared__ uint32_t seen[(kQueueDepth + 31) / 32];
    const auto b = batches[blockIdx.x];
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    const bool batch_flush = wave.op == Operation::Write && q->state.write_policy == WritePolicy::BatchFlush;
    uint32_t first = 0;
    detail::WaveResult status;
    for (;;) {
        auto* results = b.results + first;
        status = detail::complete_link<Pipelined>(q, lanes, wave, b.requests.items + first, results, seen);
        if (status == detail::WaveResult::TransportError) {
            for (uint32_t i = lanes.rank; i < wave.count; i += lanes.size)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::WaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        if (!detail::post_link(q, lanes, wave.op, b.requests.items + first, next, b.results + first))
            break;
        wave = q->state.submit;
    }
    if (batch_flush) {
        const bool drained = first == total && status == detail::WaveResult::Success;
        if (drained)
            status = detail::local::flush_local(q, b.results, seen);
        if (!drained || status != detail::WaveResult::Success) {
            // Never report durability for an unflushed wave. Preserve data
            // errors and unissued requests, including a rejected later wave.
            __syncthreads();
            const IoStatus error = drained && status == detail::WaveResult::NvmeError
                                       ? b.results[0]
                                       : IoStatus{IoCode::TransportError, 0, 0, 0};
            for (uint64_t i = lanes.rank; i < first; i += lanes.size)
                if (b.results[i].code == IoCode::Success)
                    b.results[i] = error;
        }
    }
    if (!lanes.rank) {
        if (status == detail::WaveResult::TransportError ||
            (batch_flush && status == detail::WaveResult::NvmeError)) {
            q->state.fault = 1;
            ++q->statistics.failures;
        }
        q->state.submit.count = 0;
    }
}

__global__ void issue(const IoBatch* batches, Operation op, WritePolicy policy) {
    issue_impl(batches, op, policy, detail::group());
}

template <bool Pipelined> __global__ void finish(const IoBatch* batches) {
    finish_impl<Pipelined>(batches, detail::group());
}

#ifdef MFLASHKV_CPU_TEST
constexpr uint32_t kWriteThreads = 64; // RAM harness has a 64-party barrier.
#else
constexpr uint32_t kWriteThreads = 512;
#endif
static_assert(kWriteThreads % detail::local::kLanes == 0);

#if defined(__HIP__)
__launch_bounds__(kWriteThreads)
#endif
__global__ void issue_grouped(const IoBatch* batches, WritePolicy policy) {
    __shared__ detail::local::Scratch scratch;
    issue_impl(batches, Operation::Write, policy, detail::local::group(&scratch));
}

#if defined(__HIP__)
__launch_bounds__(kWriteThreads)
#endif
__global__ void finish_grouped(const IoBatch* batches) {
    __shared__ detail::local::Scratch scratch;
    finish_impl<false>(batches, detail::local::group(&scratch));
}

#if defined(__HIP__)
__launch_bounds__(512)
#endif
__global__ void windowed_read(const IoBatch* batches, uint32_t window) {
    __shared__ detail::local::WindowScratch scratch;
    detail::local::read_window(batches[blockIdx.x], window, scratch);
}

bool valid_write_policy(WritePolicy policy) {
    return policy == WritePolicy::Normal || policy == WritePolicy::Fua || policy == WritePolicy::BatchFlush;
}

int launch_status(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    if (e == hipErrorStreamCaptureInvalidated || e == hipErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}
} // namespace

namespace detail {
// s_memrealtime counts at the device's wall-clock rate, which HIP reports in kHz.
// Reading that attribute beats timing a spin loop: it is exact, and it costs no
// warm-up launch. The host converts its timeout once, so the device never divides.
int clock_ticks_per_ns(int gpu, double* ticks_per_ns) {
    if (!ticks_per_ns)
        return -EINVAL;
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, gpu) != hipSuccess || khz <= 0) {
        std::fprintf(stderr, "mflashkv: hipDeviceAttributeWallClockRate unavailable (%d kHz)\n", khz);
        return -ENOTSUP;
    }
    *ticks_per_ns = double(khz) / 1.0e6;
    return 0;
}
} // namespace detail

int read_windowed_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, uint32_t window) {
    if (!n)
        return 0;
    if (!batches || !window || window > kMaxWaveRequests)
        return -EINVAL;
    hipLaunchKernelGGL(windowed_read, dim3(n), dim3(detail::local::kWindowThreads), 0, stream, batches, window);
    return launch_status(hipGetLastError());
}

int submit_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    hipLaunchKernelGGL(issue, dim3(n), dim3(64), 0, stream, batches, op, WritePolicy::Fua);
    return launch_status(hipGetLastError());
}

int submit_write_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, WritePolicy policy) {
    if (!n)
        return 0;
    if (!batches || !valid_write_policy(policy))
        return -EINVAL;
    hipLaunchKernelGGL(issue, dim3(n), dim3(64), 0, stream, batches, Operation::Write, policy);
    return launch_status(hipGetLastError());
}

int submit_grouped_writes(const IoBatch* batches, uint32_t n, hipStream_t stream, WritePolicy policy) {
    if (!n)
        return 0;
    if (!batches || !valid_write_policy(policy))
        return -EINVAL;
    hipLaunchKernelGGL(issue_grouped, dim3(n), dim3(kWriteThreads), 0, stream, batches, policy);
    return launch_status(hipGetLastError());
}

int finish_grouped_writes(const IoBatch* batches, uint32_t n, hipStream_t stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    hipLaunchKernelGGL(finish_grouped, dim3(n), dim3(kWriteThreads), 0, stream, batches);
    return launch_status(hipGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    switch (policy) {
    case ReadPolicy::Fused:
        hipLaunchKernelGGL(finish<false>, dim3(n), dim3(64), 0, stream, batches);
        break;
    case ReadPolicy::Pipelined:
        hipLaunchKernelGGL(finish<true>, dim3(n), dim3(64), 0, stream, batches);
        break;
    default:
        return -EINVAL;
    }
    return launch_status(hipGetLastError());
}
} // namespace mflashkv::hcu
