#pragma once

#include <mflashkv/batch.hpp>
#include <mflashkv/local_uapi.h>
#include <mflashkv/nvme.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <new>

namespace mflashkv::host {

// Validate the non-consuming QUERY before spending a one-shot local CLAIM.
// Namespace capacity is expressed in LBAs, user extents in 4 KiB pages.
inline int validate(const mflashkv_endpoint& e, uint32_t qid, uint64_t first, uint64_t count)
{
    if (e.abi != MFLASHKV_ABI || e.qid != qid || !e.nsid ||
        e.depth < 256 || e.depth > MFLASHKV_DEPTH || (e.depth & (e.depth - 1)) ||
        e.buffer_slots != e.depth || e.lba_bytes < 512 || kBlockBytes % e.lba_bytes)
        return -EPROTO;
    if (e.buffer_kind != MFLASHKV_BUFFER_DRAM) return -EOPNOTSUPP;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (!count || first >= total || count > total - first) return -ERANGE;
    for (uint32_t i = 0; i < e.depth; ++i)
        if (!e.data_dma[i] || e.data_dma[i] % kBlockBytes) return -EPROTO;
    return 0;
}

// The local target provides fresh, zeroed queues and coherent DRAM slots.
// Only the claiming process may drive them. The caller serializes all access.
struct Queue {
    mflashkv_endpoint ep{};
    nvme::Command* sq = nullptr;
    volatile nvme::Completion* cq = nullptr;
    uint8_t* pool = nullptr;
    uint64_t first = 0, count = 0;
    uint32_t timeout_ms = 0;
    bool writable = false;
    uint32_t tail = 0, head = 0;
    uint16_t phase = 1, next_cid = 0;
    bool poisoned = false;

    template <class Bells>
    int transfer(void* data, uint64_t bytes, uint64_t offset, const uint64_t* pages,
                 bool write, Bells& bells, bool fua = true)
    {
        if (poisoned) return -EIO;
        if (!data || !bytes || bytes > SIZE_MAX || bytes % kBlockBytes) return -EINVAL;
        if (write && !writable) return -EROFS;
        const uint64_t n = bytes / kBlockBytes;
        if (pages) {
            if (write || offset) return -EINVAL;
            // A gather may be larger than the extent when pages repeat.
            for (uint64_t i = 0; i < n; ++i)
                if (pages[i] >= count) return -ERANGE;
        } else if (offset >= count || n > count - offset) {
            return -ERANGE;
        }
        return issue(data, n, offset, pages, nullptr, write, bells, fua);
    }

    template <class Bells>
    int read_scatter(void* data, uint64_t bytes, const uint64_t* pages,
                     const uint64_t* destinations, uint64_t n, Bells& bells)
    {
        if (poisoned) return -EIO;
        if (!data || !bytes || bytes > SIZE_MAX || bytes % kBlockBytes) return -EINVAL;
        if (!n) return 0;
        if (!pages || !destinations) return -EINVAL;
        const uint64_t capacity = bytes / kBlockBytes;
        if (n > capacity) return -ERANGE;
        // Validate the complete batch before ringing the first doorbell.
        // Ordered stripe destinations need no scratch allocation or sort.
        bool ordered = true;
        for (uint64_t i = 0; i < n; ++i) {
            if (pages[i] >= count || destinations[i] >= capacity) return -ERANGE;
            if (i && destinations[i] <= destinations[i - 1]) ordered = false;
        }
        if (!ordered) {
            std::unique_ptr<uint64_t[]> sorted(new (std::nothrow) uint64_t[n]);
            if (!sorted) return -ENOMEM;
            std::copy_n(destinations, n, sorted.get());
            std::sort(sorted.get(), sorted.get() + n);
            if (std::adjacent_find(sorted.get(), sorted.get() + n) != sorted.get() + n)
                return -EINVAL;
        }
        return issue(data, n, 0, pages, destinations, false, bells, false);
    }

private:
    template <class Bells>
    int issue(void* data, uint64_t n, uint64_t offset, const uint64_t* pages,
              const uint64_t* destinations, bool write, Bells& bells, bool fua)
    {
        auto* buffer = static_cast<uint8_t*>(data);
        for (uint64_t done = 0; done < n;) {
            const uint32_t wave = std::min<uint64_t>(n - done, ep.depth - 1);
            const size_t size = wave * kBlockBytes;
            if (write) std::memcpy(pool, buffer + done * kBlockBytes, size);
            for (uint32_t i = 0; i < wave; ++i) {
                const uint64_t block = first + (pages ? pages[done + i] : offset + done + i);
                nvme::Command cmd{};
                nvme::fill_rw(cmd, write ? nvme::kWrite : nvme::kRead,
                              nvme::advance_cid(next_cid, i), ep.nsid, ep.data_dma[i],
                              block, kBlockBytes / ep.lba_bytes, fua);
                sq[tail] = cmd;
                tail = nvme::ring_advance(tail, 1, ep.depth);
            }
            const int rc = submit_and_drain(wave, bells);
            if (rc) return rc;
            if (destinations) {
                // Staging slots follow submission order even for out-of-order
                // completions. Copy contiguous runs (e.g. 16 pages per stripe).
                for (uint32_t begin = 0; begin < wave;) {
                    uint32_t end = begin + 1;
                    while (end < wave &&
                           destinations[done + end] == destinations[done + end - 1] + 1)
                        ++end;
                    std::memcpy(buffer + destinations[done + begin] * kBlockBytes,
                                pool + begin * kBlockBytes, (end - begin) * kBlockBytes);
                    begin = end;
                }
            } else if (!write) {
                std::memcpy(buffer + done * kBlockBytes, pool, size);
            }
            done += wave;
        }
        return 0;
    }

public:
    template <class Bells>
    int flush(Bells& bells)
    {
        if (poisoned) return -EIO;
        if (!writable) return -EROFS;
        // Each previous transfer has already drained this QID. Issue a
        // separate namespace Flush and wait for its own completion.
        nvme::Command cmd{};
        cmd.opcode = nvme::kFlush;
        cmd.cid = next_cid;
        cmd.nsid = ep.nsid;
        sq[tail] = cmd;
        tail = nvme::ring_advance(tail, 1, ep.depth);
        return submit_and_drain(1, bells);
    }

private:
    template <class Bells>
    int submit_and_drain(uint32_t wave, Bells& bells)
    {
        // Publish both payloads and SQEs before writing the MMIO doorbell.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        bells.submit(tail);
        const int rc = drain(wave, bells);
        if (rc) {
            // There may still be DMA in flight. Never recycle these slots.
            poisoned = true;
            return rc;
        }
        next_cid = nvme::advance_cid(next_cid, wave);
        return 0;
    }

    template <class Bells>
    int drain(uint32_t wave, Bells& bells)
    {
        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        bool seen[MFLASHKV_DEPTH]{};
        int rc = 0;
        for (uint32_t i = 0; i < wave; ++i) {
            const volatile auto& entry = cq[head];
            uint16_t status;
            // The SSD writes the phase bit last. Acquire before reading the
            // remaining CQ fields or consuming payloads from coherent memory.
            while (((status = __atomic_load_n(&entry.status, __ATOMIC_ACQUIRE)) & 1u) != phase) {
                if (Clock::now() >= deadline) return -ETIMEDOUT;
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
            const uint32_t slot = nvme::cid_slot(entry.cid, next_cid);
            if (slot >= wave || seen[slot] || entry.sq_id != ep.qid || entry.sq_head >= ep.depth)
                return -EPROTO;
            seen[slot] = true;
            if (status >> 1) rc = -EIO; // Drain other commands even on a device error.
            head = nvme::ring_advance(head, 1, ep.depth);
            if (!head) phase ^= 1;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        bells.ack(head);
        return rc;
    }
};

} // namespace mflashkv::host
