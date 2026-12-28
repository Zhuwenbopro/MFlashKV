#include "queue.hpp"

#include <fcntl.h>
#include <memory>
#include <new>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using namespace mflashkv;

struct Mapping {
    uint8_t* base = nullptr;
    size_t length = 0;

    int map(int fd, off_t offset, size_t bytes)
    {
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
        if (p == MAP_FAILED) return -errno;
        base = static_cast<uint8_t*>(p);
        length = bytes;
        return 0;
    }

    int release()
    {
        return length && munmap(base, length) ? -errno : 0;
    }
};

struct Doorbells {
    volatile uint32_t* sq = nullptr;
    volatile uint32_t* cq = nullptr;

    void submit(uint32_t tail) { *sq = tail; }
    void ack(uint32_t head) { *cq = head; }
};

struct Handle {
    pid_t owner = getpid();
    int fd = -1;
    host::Queue queue;
    Mapping db, rings, data;
    Doorbells bells;

    int configure(const char* target, uint32_t index, uint32_t qid)
    {
        if (sysconf(_SC_PAGESIZE) != kBlockBytes) return -EOPNOTSUPP;
        fd = open(target, O_RDWR | O_CLOEXEC);
        if (fd < 0) return -errno;

        mflashkv_local_claim claim{};
        auto& request = claim.target;
        auto& e = request.endpoint;
        request.index = index;
        request.qid = qid;
        if (ioctl(fd, MFLASHKV_LOCAL_QUERY, &claim)) return -errno;
        if (request.state != MFLASHKV_NVME_READY)
            return request.state == MFLASHKV_LOCAL_RETIRED ? -ESTALE : -EBUSY;
        int rc = host::validate(e, qid, queue.first, queue.count);
        if (rc) return rc;
        if (ioctl(fd, MFLASHKV_LOCAL_CLAIM, &claim)) return -errno;
        if (request.state != MFLASHKV_CONNECTED) return -EPROTO;
        rc = host::validate(e, qid, queue.first, queue.count);
        if (rc) return rc;

        if (!e.sqdb.bytes || e.sqdb.bytes % kBlockBytes || e.sqdb.addr >= kBlockBytes ||
            !e.db_stride || (e.sqdb.addr | e.db_stride) % sizeof(uint32_t) ||
            e.cqdb.addr != e.sqdb.addr + e.db_stride || e.cqdb.addr > e.sqdb.bytes - 4)
            return -EPROTO;
        rc = db.map(fd, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes);
        if (rc) return rc;
        const size_t sq_bytes = e.depth * sizeof(nvme::Command);
        rc = rings.map(fd, MFLASHKV_LOCAL_QUEUE_OFFSET,
                       sq_bytes + e.depth * sizeof(nvme::Completion));
        if (rc) return rc;
        rc = data.map(fd, MFLASHKV_LOCAL_DATA_OFFSET, e.depth * kBlockBytes);
        if (rc) return rc;

        bells.sq = reinterpret_cast<volatile uint32_t*>(db.base + e.sqdb.addr);
        bells.cq = reinterpret_cast<volatile uint32_t*>(db.base + e.cqdb.addr);
        queue.ep = e;
        queue.sq = reinterpret_cast<nvme::Command*>(rings.base);
        queue.cq = reinterpret_cast<nvme::Completion*>(rings.base + sq_bytes);
        queue.pool = data.base;
        return 0;
    }

    int release()
    {
        // Leave controller teardown to the owner. The last file reference,
        // including any mapping, retires this QID permanently for this target.
        int rc = 0;
        for (auto* mapping : {&data, &rings, &db}) {
            int err = mapping->release();
            if (!rc) rc = err;
        }
        if (fd >= 0 && close(fd) && !rc) rc = -errno;
        return rc;
    }
};
} // namespace

// Private synchronous ctypes ABI. The Python handle serializes I/O and close.
extern "C" int mf_host_open(const char* path, uint32_t index, uint32_t qid, uint64_t first,
                            uint64_t count, int writable, uint32_t timeout_ms, void** out)
{
    if (!out || *out || !path || !*path || index >= MFLASHKV_MAX_TARGETS ||
        !qid || qid > MFLASHKV_QPS || !count || !timeout_ms || (writable & ~1))
        return -EINVAL;
    std::unique_ptr<Handle> handle(new (std::nothrow) Handle);
    if (!handle) return -ENOMEM;
    handle->queue.first = first;
    handle->queue.count = count;
    handle->queue.writable = writable;
    handle->queue.timeout_ms = timeout_ms;
    int rc = handle->configure(path, index, qid);
    if (rc) {
        handle->release();
        return rc;
    }
    *out = handle.release();
    return 0;
}

extern "C" int mf_host_io(void* opaque, void* data, uint64_t bytes, uint64_t offset,
                          const uint64_t* pages, int write)
{
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle || (write & ~1)) return -EINVAL;
    if (getpid() != handle->owner) return -ECHILD;
    return handle->queue.transfer(data, bytes, offset, pages, write, handle->bells);
}

// bytes describes the full destination tensor, n only this queue's reads.
extern "C" int mf_host_read_pages_scatter(void* opaque, void* data, uint64_t bytes,
                                          const uint64_t* pages, const uint64_t* destinations,
                                          uint64_t n)
{
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle) return -EINVAL;
    if (getpid() != handle->owner) return -ECHILD;
    return handle->queue.read_scatter(data, bytes, pages, destinations, n, handle->bells);
}

// Keep the existing mf_host_io write path unconditionally FUA.
extern "C" int mf_host_write_normal(void* opaque, void* data, uint64_t bytes, uint64_t offset)
{
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle) return -EINVAL;
    if (getpid() != handle->owner) return -ECHILD;
    return handle->queue.transfer(data, bytes, offset, nullptr, true, handle->bells, false);
}

extern "C" int mf_host_flush(void* opaque)
{
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle) return -EINVAL;
    if (getpid() != handle->owner) return -ECHILD;
    return handle->queue.flush(handle->bells);
}

extern "C" int mf_host_close(void** opaque)
{
    if (!opaque || !*opaque) return 0;
    auto* handle = static_cast<Handle*>(*opaque);
    if (getpid() != handle->owner) return -ECHILD;
    int rc = handle->release();
    delete handle;
    *opaque = nullptr;
    return rc;
}
