// Private ctypes ABI. The Python owner serializes calls, selects the HCU and keeps the
// Tensor alive through synchronization. Only request metadata crosses host memory.
#include "mflashkv/hcu.hpp"
#include "torch_read.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>

namespace {
using namespace mflashkv;
namespace io = mflashkv::hcu;
using namespace io::torch_detail;

thread_local char error[256];

int fail(int rc, const char* what) {
    std::snprintf(error, sizeof(error), "%s: %s (%d)", what, std::strerror(-rc), rc);
    return rc;
}

int check(hipError_t e, const char* what) {
    if (e == hipSuccess)
        return 0;
    std::snprintf(error, sizeof(error), "%s: %s", what, hipGetErrorString(e));
    return e == hipErrorOutOfMemory ? -ENOMEM : -EIO;
}

// Bounded workspace even for tensors larger than a single queue. Never stage the payload.
struct Metadata {
    IoBatch batch;
    uint32_t count;
    IoRequest items[kMaxPages];
    IoStatus results[kMaxPages];
};
struct Session {
    io::IoLink link;
    int gpu;
    bool failed = false;
    ReadOrder order;
    Metadata host;
    Metadata* dev = nullptr;
};

int current_device(int gpu) {
    int current;
    if (int rc = check(hipGetDevice(&current), "hipGetDevice"))
        return rc;
    return current == gpu ? 0 : fail(-EXDEV, "current device does not own the queue");
}

int check_tensor(int gpu, void* ptr, uint64_t bytes) {
    const auto begin = reinterpret_cast<uintptr_t>(ptr);
    if (!ptr || !bytes || bytes % kBlockBytes || bytes > UINTPTR_MAX - begin)
        return fail(-EINVAL, "expected a nonempty whole number of 4 KiB blocks");
    hipPointerAttribute_t attr{};
    if (int rc = check(hipPointerGetAttributes(&attr, ptr), "hipPointerGetAttributes"))
        return rc;
    if (attr.type != hipMemoryTypeDevice || attr.isManaged || attr.device != gpu)
        return fail(-EXDEV, "expected device memory on the queue's HCU");
    hipDeviceptr_t base = nullptr;
    size_t size = 0;
    if (int rc = check(hipMemGetAddressRange(&base, &size, hipDeviceptr_t(ptr)), "hipMemGetAddressRange"))
        return rc;
    const auto start = reinterpret_cast<uintptr_t>(base);
    if (begin < start || begin - start > size || bytes > size - (begin - start))
        return fail(-ERANGE, "tensor outside HIP allocation");
    return 0;
}

int transfer(Session& s, uint64_t first, const uint64_t* pages, uint8_t* data, uint32_t count,
             hipStream_t stream, bool write, ReadMode mode) {
    auto& h = s.host;
    auto* d = s.dev;
    h.count = count;
    h.batch = {s.link.device, {d->items, &d->count, count}, d->results};
    s.order.prepare(h.items, count, first, pages, data, mode);
    const size_t input_bytes = offsetof(Metadata, items) + count * sizeof(IoRequest);
    const size_t result_bytes = count * sizeof(IoStatus);
    int rc = check(hipMemcpyAsync(d, &h, input_bytes, hipMemcpyHostToDevice, stream), "upload requests");
    if (!rc)
        rc = check(hipMemsetAsync(d->results, 0, result_bytes, stream), "reset results");
    const bool window = !write && mode != ReadMode::Batch;
    if (!rc && window) {
        rc = io::read_windowed_batches(&d->batch, 1, stream, s.link.remote.nvme.depth - 1);
        if (rc)
            fail(rc, "read_windowed_batches");
    } else if (!rc) {
        rc = write ? io::submit_grouped_writes(&d->batch, 1, stream, io::WritePolicy::Fua)
                   : io::submit_batches(&d->batch, 1, stream, Operation::Read);
        if (rc)
            fail(rc, "submit");
    }
    if (!rc && !window) {
        rc = write ? io::finish_grouped_writes(&d->batch, 1, stream)
                   : io::finish_batches(&d->batch, 1, stream);
        if (rc)
            fail(rc, "finish");
    }
    if (!rc)
        rc = check(hipMemcpyAsync(h.results, d->results, result_bytes, hipMemcpyDeviceToHost, stream),
                   "download results");
    // Even after a launch error, drain previously queued accesses before releasing the Tensor.
    if (int sync = check(hipStreamSynchronize(stream), "hipStreamSynchronize"))
        return sync;
    if (rc)
        return rc;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& r = h.results[i];
        if (r.code != IoCode::Success) {
            std::snprintf(error, sizeof(error), "%s relative block %llu: IoCode=%u NVMe SCT=%u SC=%u",
                          write ? "write" : "read", static_cast<unsigned long long>(h.items[i].block_id),
                          unsigned(r.code), unsigned(r.nvme_sct), unsigned(r.nvme_sc));
            return -EIO;
        }
    }
    return 0;
}
} // namespace

extern "C" const char* mf_torch_last_error() {
    return error;
}

// A release error leaves the handle available for a close retry.
extern "C" int mf_torch_close(void** handle) {
    if (!handle || !*handle)
        return 0;
    auto* s = static_cast<Session*>(*handle);
    s->failed = true;
    if (int rc = current_device(s->gpu))
        return rc;
    if (s->link.resources) {
        if (int rc = io::close_link(&s->link))
            return fail(rc, "close_link");
    }
    if (s->dev) {
        if (int rc = check(hipFree(s->dev), "hipFree"))
            return rc;
    }
    delete s;
    *handle = nullptr;
    return 0;
}

extern "C" int mf_torch_open(const char* target_device, int device, uint32_t index, uint32_t qid,
                             uint64_t first_block, uint64_t block_count, void** out) {
    // LocalLinkOptions interprets a zero count as the rest of the namespace. Never allow that here.
    if (!out || *out || !target_device || !*target_device || device < 0 || index >= MFLASHKV_MAX_TARGETS ||
        !qid || qid > MFLASHKV_QPS || !block_count || block_count > UINT64_MAX - first_block)
        return fail(-EINVAL, "invalid target, QID or block extent");
    if (int rc = current_device(device))
        return rc;
    auto* s = new (std::nothrow) Session;
    if (!s)
        return fail(-ENOMEM, "allocate session");
    *out = s;
    s->gpu = device;
    const io::LocalLinkOptions options{device, target_device, index, qid, first_block, block_count};
    int rc = io::open_local_link(options, &s->link);
    if (rc)
        fail(rc, "open_local_link");
    else if (s->link.remote.memory.buffer_kind != MFLASHKV_BUFFER_HBM)
        rc = fail(-ENOTSUP, "requires HBM target");
    else
        rc = check(hipMalloc(reinterpret_cast<void**>(&s->dev), sizeof(Metadata)), "allocate metadata");
    if (rc) {
        if (int cleanup = mf_torch_close(out))
            return cleanup;
    }
    return rc;
}

static int checked_io(void* handle, void* data, uint64_t nbytes, uint64_t relative_block,
                      const uint64_t* pages, void* stream, bool write, ReadMode mode) {
    auto* s = static_cast<Session*>(handle);
    if (!s || s->failed || (write && (pages || mode != ReadMode::Batch)))
        return fail(-EINVAL, "invalid operation or closed/faulted queue");
    const auto& nv = s->link.remote.nvme;
    const uint64_t blocks = nbytes / kBlockBytes;
    if (pages && relative_block)
        return fail(-EINVAL, "page list and offset are mutually exclusive");
    if (!pages && (relative_block >= nv.block_count || blocks > nv.block_count - relative_block))
        return fail(-ERANGE, "tensor exceeds reserved SSD extent");
    if (int rc = current_device(s->gpu))
        return rc;
    auto st = static_cast<hipStream_t>(stream);
    if (st) {
        hipStreamCaptureStatus status{};
        if (int rc = check(hipStreamIsCapturing(st, &status), "hipStreamIsCapturing"))
            return rc;
        if (status != hipStreamCaptureStatusNone)
            return fail(-ENOTSUP, "synchronous SSD I/O cannot be captured");
    }
    if (int rc = check_tensor(s->gpu, data, nbytes))
        return rc;
    // Validate the entire gather before any chunk can overwrite the destination.
    if (pages) {
        for (uint64_t i = 0; i < blocks; ++i)
            if (pages[i] >= nv.block_count)
                return fail(-ERANGE, "page outside reserved SSD extent");
    }
    const uint32_t limit = mode == ReadMode::Batch ? std::min<uint32_t>(kMaxPages, nv.depth - 1) : kMaxPages;
    for (uint64_t done = 0; done < blocks;) {
        const auto count = uint32_t(std::min<uint64_t>(blocks - done, limit));
        auto* ptr = static_cast<uint8_t*>(data) + done * kBlockBytes;
        if (int rc = transfer(*s, relative_block + done, pages ? pages + done : nullptr, ptr,
                              count, st, write, mode)) {
            s->failed = true;
            return rc;
        }
        done += count;
    }
    return 0;
}

extern "C" int mf_torch_io(void* handle, void* data, uint64_t nbytes, uint64_t relative_block,
                           void* stream, int write) {
    if (write != 0 && write != 1)
        return fail(-EINVAL, "invalid operation");
    return checked_io(handle, data, nbytes, relative_block, nullptr, stream, write, ReadMode::Batch);
}

extern "C" int mf_torch_read(void* handle, void* data, uint64_t nbytes, uint64_t relative_block,
                             const uint64_t* pages, void* stream, int mode) {
    if (mode < int(ReadMode::Batch) || mode > int(ReadMode::Shuffled))
        return fail(-EINVAL, "invalid read mode");
    return checked_io(handle, data, nbytes, relative_block, pages, stream, false, ReadMode(mode));
}
