// Private ctypes ABI. The Python owner serializes calls, selects the HCU and keeps the
// Tensor alive through synchronization. Only request metadata crosses host memory.
#include "mflashkv/hcu.hpp"
#include "torch_read.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>

// Implemented by metadata_xfer.hip, linked only into the torch bridge.
extern "C" hipError_t mf_metadata_xfer(void* dst, const void* src, size_t bytes,
                                       void* clear, size_t zero, hipStream_t stream);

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
    IoBatch batches[kStripeDisks];
    uint32_t count;
    IoRequest items[kMaxPages];
    IoStatus results[kMaxPages];
};
static_assert(offsetof(Metadata, items) % 8 == 0 && sizeof(IoRequest) % 8 == 0 && sizeof(IoStatus) % 8 == 0);
static_assert(std::is_trivially_destructible_v<Metadata>);

struct Session {
    io::IoLink link;
    int gpu;
    bool failed = false;
    ReadOrder order;
    Metadata pageable;
    Metadata* dev = nullptr;
    // Two addresses for the same optional coherent host allocation.
    Metadata* pinned = nullptr;
    Metadata* mapped = nullptr;

    Metadata& host(bool write) { return !write && pinned ? *pinned : pageable; }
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

int check_stream(hipStream_t stream) {
    if (!stream)
        return 0;
    hipStreamCaptureStatus status{};
    if (int rc = check(hipStreamIsCapturing(stream, &status), "hipStreamIsCapturing"))
        return rc;
    return status == hipStreamCaptureStatusNone ? 0 : fail(-ENOTSUP, "synchronous SSD I/O cannot be captured");
}

// The first active link owns the contiguous device array of batch descriptors.
// All links keep their own request/count/status arrays. One CTA handles each
// active link, including its completion polling and window refills.
int run_prepared(Session* const* active, uint32_t n, hipStream_t stream, bool write, ReadMode mode) {
    auto* batches = active[0]->dev->batches;
    for (uint32_t j = 0; j < n; ++j) {
        auto& s = *active[j];
        auto* d = s.dev;
        active[0]->host(write).batches[j] = {
            s.link.device, {d->items, &d->count, s.host(write).count}, d->results
        };
    }
    int rc = 0;
    for (uint32_t j = 0; j < n && !rc; ++j) {
        auto& s = *active[j];
        auto& h = s.host(write);
        auto* d = s.dev;
        const size_t input_bytes = offsetof(Metadata, items) + h.count * sizeof(IoRequest);
        const size_t result_bytes = h.count * sizeof(IoStatus);
        if (!write && s.mapped) {
            rc = check(mf_metadata_xfer(d, s.mapped, input_bytes, d->results, result_bytes, stream),
                       "stage read requests");
        } else {
            rc = check(hipMemcpyAsync(d, &h, input_bytes, hipMemcpyHostToDevice, stream), "upload requests");
            if (!rc)
                rc = check(hipMemsetAsync(d->results, 0, result_bytes, stream), "reset results");
        }
    }
    const bool window = !write && mode != ReadMode::Batch;
    if (!rc && window) {
        // The kernel clamps the window independently to each endpoint's depth - 1.
        rc = io::read_windowed_batches(batches, n, stream, io::kMaxWaveRequests);
        if (rc)
            fail(rc, "read_windowed_batches");
    } else if (!rc) {
        rc = write ? io::submit_grouped_writes(batches, n, stream, io::WritePolicy::Fua)
                   : io::submit_batches(batches, n, stream, Operation::Read);
        if (rc)
            fail(rc, "submit");
    }
    if (!rc && !window) {
        rc = write ? io::finish_grouped_writes(batches, n, stream)
                   : io::finish_batches(batches, n, stream);
        if (rc)
            fail(rc, "finish");
    }
    for (uint32_t j = 0; j < n && !rc; ++j) {
        auto& s = *active[j];
        auto& h = s.host(write);
        const size_t bytes = h.count * sizeof(IoStatus);
        if (!write && s.mapped) {
            rc = check(mf_metadata_xfer(s.mapped->results, s.dev->results, bytes, nullptr, 0, stream),
                       "collect read results");
        } else {
            rc = check(hipMemcpyAsync(h.results, s.dev->results, bytes, hipMemcpyDeviceToHost, stream),
                       "download results");
        }
    }
    // Even after a launch error, drain previously queued accesses before releasing the Tensor.
    if (int sync = check(hipStreamSynchronize(stream), "hipStreamSynchronize"))
        return sync;
    if (rc)
        return rc;
    for (uint32_t j = 0; j < n; ++j) {
        auto& h = active[j]->host(write);
        for (uint32_t i = 0; i < h.count; ++i) {
            const auto& r = h.results[i];
            if (r.code != IoCode::Success) {
                std::snprintf(error, sizeof(error), "SSD %u %s relative block %llu: IoCode=%u NVMe SCT=%u SC=%u",
                              active[j]->link.remote.nvme.ssd_id, write ? "write" : "read",
                              static_cast<unsigned long long>(h.items[i].block_id),
                              unsigned(r.code), unsigned(r.nvme_sct), unsigned(r.nvme_sc));
                return -EIO;
            }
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
        s->dev = nullptr;
    }
    if (s->pinned) {
        if (int rc = check(hipHostFree(s->pinned), "hipHostFree"))
            return rc;
        s->pinned = s->mapped = nullptr;
    }
    delete s;
    *handle = nullptr;
    return 0;
}

static int open_session(const char* target_device, int device, uint32_t index, uint32_t qid,
                        uint64_t first_block, uint64_t block_count, void** out, bool kernel_metadata) {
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
    if (!rc && kernel_metadata) {
        void* host = nullptr;
        rc = check(hipHostMalloc(&host, sizeof(Metadata), hipHostMallocMapped | hipHostMallocCoherent),
                   "allocate pinned read metadata");
        if (!rc) {
            s->pinned = ::new (host) Metadata{};
            void* mapped = nullptr;
            rc = check(hipHostGetDevicePointer(&mapped, host, 0), "map read metadata");
            if (!rc)
                s->mapped = static_cast<Metadata*>(mapped);
        }
    }
    if (rc) {
        if (int cleanup = mf_torch_close(out))
            return cleanup;
    }
    return rc;
}

extern "C" int mf_torch_open(const char* target_device, int device, uint32_t index, uint32_t qid,
                             uint64_t first_block, uint64_t block_count, void** out) {
    return open_session(target_device, device, index, qid, first_block, block_count, out, false);
}

extern "C" int mf_torch_open_kernel_metadata(const char* target_device, int device, uint32_t index,
                                             uint32_t qid, uint64_t first_block, uint64_t block_count, void** out) {
    return open_session(target_device, device, index, qid, first_block, block_count, out, true);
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
    if (int rc = check_stream(st))
        return rc;
    if (int rc = check_tensor(s->gpu, data, nbytes))
        return rc;
    // Validate the entire gather before any chunk can overwrite the destination.
    if (pages) {
        for (uint64_t i = 0; i < blocks; ++i)
            if (pages[i] >= nv.block_count)
                return fail(-ERANGE, "page outside reserved SSD extent");
    }
    const uint32_t limit = request_limit(mode, nv.depth);
    for (uint64_t done = 0; done < blocks;) {
        const auto count = uint32_t(std::min<uint64_t>(blocks - done, limit));
        auto* ptr = static_cast<uint8_t*>(data) + done * kBlockBytes;
        auto& host = s->host(write);
        host.count = count;
        s->order.prepare(host.items, count, relative_block + done, pages ? pages + done : nullptr, ptr, mode);
        if (int rc = run_prepared(&s, 1, st, write, mode)) {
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

extern "C" int mf_torch_read_striped(void* const* handles, uint32_t n, void* data, uint64_t nbytes,
                                    const uint64_t* pages, uint64_t stripe, void* stream, int mode) {
    if (!handles || n != kStripeDisks || !pages || !stripe ||
        mode < int(ReadMode::Batch) || mode > int(ReadMode::Shuffled))
        return fail(-EINVAL, "invalid striped read");
    Session* peers[kStripeDisks];
    StripeRequests requests[kStripeDisks];
    for (uint32_t j = 0; j < n; ++j) {
        auto* s = static_cast<Session*>(handles[j]);
        if (!s || s->failed || !s->dev)
            return fail(-EINVAL, "closed or faulted stripe queue");
        if (j && s->gpu != peers[0]->gpu)
            return fail(-EXDEV, "stripe queues must share one HCU");
        for (uint32_t k = 0; k < j; ++k)
            if (peers[k]->link.remote.nvme.ssd_id == s->link.remote.nvme.ssd_id)
                return fail(-EINVAL, "striping requires distinct SSD indices");
        peers[j] = s;
        requests[j] = {s->host(false).items, &s->order, request_limit(ReadMode(mode), s->link.remote.nvme.depth), 0};
    }
    const int gpu = peers[0]->gpu;
    if (int rc = current_device(gpu))
        return rc;
    const auto st = static_cast<hipStream_t>(stream);
    if (int rc = check_stream(st))
        return rc;
    if (int rc = check_tensor(gpu, data, nbytes))
        return rc;
    const uint64_t count = nbytes / kBlockBytes;
    // A late invalid logical offset must not leave an earlier chunk modified.
    for (uint64_t i = 0; i < count; ++i) {
        const auto [disk, block] = stripe_address(pages[i], stripe);
        if (block >= peers[disk]->link.remote.nvme.block_count)
            return fail(-ERANGE, "logical page outside striped SSD extents");
    }
    for (uint64_t done = 0; done < count;) {
        const uint32_t chunk = prepare_striped(requests, pages + done, count - done, stripe,
                                              static_cast<uint8_t*>(data) + done * kBlockBytes,
                                              ReadMode(mode));
        Session* active[kStripeDisks];
        uint32_t used = 0;
        for (uint32_t j = 0; j < n; ++j) {
            if (!requests[j].count)
                continue;
            peers[j]->host(false).count = requests[j].count;
            active[used++] = peers[j];
        }
        if (int rc = run_prepared(active, used, st, false, ReadMode(mode))) {
            // A stream-level error cannot identify which active queues finished.
            for (uint32_t j = 0; j < used; ++j)
                active[j]->failed = true;
            return rc;
        }
        done += chunk;
    }
    return 0;
}
