// Host launchers are enqueue-only. Capture submit and wait on the same stream
// or provide an explicit event/graph edge, exactly as with upstream IoBatch.
#include "mflashkv/hcu.hpp"
#include "mflashkv/detail/hcu_queue.hpp"
#include <cerrno>

namespace mflashkv::hcu {
namespace {
template <Operation Op, bool Finish>
__global__ void local_io(const IoBatch* batches) {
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
    constexpr uint32_t threads = Finish ? kFinishThreads : kSubmitThreads;
    local_io<Op, Finish><<<n, threads, 0, stream>>>(batches);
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
} // namespace mflashkv::hcu
