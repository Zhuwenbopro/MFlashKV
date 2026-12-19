// Host launchers are enqueue-only. Capture submit and wait on the same stream
// or provide an explicit event/graph edge, exactly as with upstream IoBatch.
#include "mflashkv/hcu.hpp"
#include "mflashkv/detail/hcu_queue.hpp"
#include <cerrno>

namespace mflashkv::hcu {
#if HCU_DIRECT
inline namespace direct_v1 {
#endif
namespace {
// DTK otherwise assumes a maximum of 256 threads for the 512-thread wait CTA.
template <bool Finish>
inline constexpr uint32_t kThreads = Finish ? kFinishThreads : kSubmitThreads;

template <Operation Op, bool Finish>
__global__ __launch_bounds__(kThreads<Finish>) void local_io(const IoBatch* batches) {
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
    local_io<Op, Finish><<<n, kThreads<Finish>, 0, stream>>>(batches);
    const auto rc = hipGetLastError();
    if (rc == hipErrorStreamCaptureInvalidated || rc == hipErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return rc == hipSuccess ? 0 : -EIO;
}
} // namespace

int read_submit(const IoBatch* b, uint32_t n, hipStream_t stream) {
    return enqueue<Operation::Read, false>(b, n, stream);
}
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
} // inline namespace direct_v1
#endif
} // namespace mflashkv::hcu
