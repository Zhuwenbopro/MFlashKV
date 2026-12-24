// Host launchers are enqueue-only. Capture submit and wait on the same stream
// or provide an explicit event/graph edge, exactly as with upstream IoBatch.
#include "mflashkv/hcu_lab.hpp"
#include "mflashkv/detail/hcu_queue.hpp"
#include <cerrno>

namespace mflashkv::hcu {
#if HCU_DIRECT
#if MFH_STRESS_1G
inline namespace direct_rw_v3 {
#else
inline namespace direct_v2 {
#endif
#endif
namespace {
#ifndef HCU_WIDE_READ_SUBMIT
#define HCU_WIDE_READ_SUBMIT 0
#endif
#if HCU_WIDE_READ_SUBMIT != 0 && HCU_WIDE_READ_SUBMIT != 1
#error "HCU_WIDE_READ_SUBMIT must be 0 or 1"
#endif
#if HCU_WIDE_READ_SUBMIT && !(HCU_DIRECT && MFH_READ_1G)
#error "Wide read submission requires the 1 GiB direct read-only profile"
#endif
// A grouped write stages up to 16 pages in one CTA, including the first wave.
// DTK otherwise assumes a maximum of 256 threads for the 512-thread wait CTA.
template <Operation Op, bool Finish>
inline constexpr uint32_t kThreads = Finish || (HCU_WIDE_READ_SUBMIT && Op == Operation::Read) ||
                                         (Op == Operation::Write && detail::kWritePath == detail::WritePath::Grouped)
                                         ? kFinishThreads : kSubmitThreads;

template <Operation Op, bool Finish>
__global__ __launch_bounds__((kThreads<Op, Finish>)) void local_io(const IoBatch* batches) {
    __shared__ detail::Scratch scratch;
    const detail::Group g{threadIdx.x, blockDim.x, &scratch};
    const auto& batch = batches[blockIdx.x];
    if constexpr (Finish)
        detail::finish(batch, Op, g);
    else
        detail::issue(batch, Op, g);
    return;
}

template <Operation Op, bool Finish>
int enqueue(const IoBatch* batches, uint32_t n, hipStream_t stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
#if HCU_DIRECT
    // One exclusive QID per live session. Never launch two CTAs on this QID.
    if (n != 1)
        return -EINVAL;
#endif
    local_io<Op, Finish><<<n, kThreads<Op, Finish>, 0, stream>>>(batches);
    const auto rc = hipGetLastError();
    if (rc == hipErrorStreamCaptureInvalidated || rc == hipErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return rc == hipSuccess ? 0 : -EIO;
}
} // namespace

int read_submit(const IoBatch* b, uint32_t n, hipStream_t stream) {
    return enqueue<Operation::Read, false>(b, n, stream);
}
#if HCU_DIRECT && MFH_READ_1G && !HCU_SQE_CHECK
namespace {
__global__ __launch_bounds__(kFinishThreads) void window_issue(const IoBatch* batch, uint32_t window) {
    __shared__ detail::Scratch scratch;
    detail::issue(*batch, Operation::Read, {threadIdx.x, blockDim.x, &scratch}, window);
    return;
}
} // namespace
int read_submit(const IoBatch* b, uint32_t n, hipStream_t stream, uint32_t window) {
    if (!n) return 0;
    if (!b || n != 1 || !window || window > kMaxWave) return -EINVAL;
    window_issue<<<1, kFinishThreads, 0, stream>>>(b, window);
    const auto rc = hipGetLastError();
    if (rc == hipErrorStreamCaptureInvalidated || rc == hipErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return rc == hipSuccess ? 0 : -EIO;
}
#endif
int read_wait(const IoBatch* b, uint32_t n, hipStream_t stream) {
    return enqueue<Operation::Read, true>(b, n, stream);
}
int write_submit(const IoBatch* b, uint32_t n, hipStream_t stream) {
    return enqueue<Operation::Write, false>(b, n, stream);
}
int write_wait(const IoBatch* b, uint32_t n, hipStream_t stream) {
    return enqueue<Operation::Write, true>(b, n, stream);
}
#if HCU_DIRECT
} // direct profile
#endif
} // namespace mflashkv::hcu
