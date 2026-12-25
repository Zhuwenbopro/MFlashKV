#pragma once
// Local HBM read scheduler. One CTA owns one QID until it has drained.
// Adapted from legacy/include/mflashkv/detail/hcu_window.hpp.
#include "local.hpp"

namespace mflashkv::hcu::detail::local {
#ifdef MFLASHKV_CPU_TEST
inline constexpr uint32_t kWindowThreads = 64; // RAM harness uses a 64-party barrier
#else
inline constexpr uint32_t kWindowThreads = 512;
#endif

struct WindowScratch {
    Scratch block;
    uint32_t active[kQueueDepth], tag[kQueueDepth], ready[kQueueDepth];
    uint32_t seen[(kQueueDepth + 31) / 32];
    uint64_t completion[kQueueDepth];
    uint32_t invalid, expired;
};

__device__ inline void post_read(DeviceLink* q, const IoRequest& request, uint32_t pos, uint32_t slot,
                                 uint16_t cid) {
    const auto& nv = q->remote.nvme;
    const auto& mem = q->remote.memory;
    nvme::Command cmd{};
    nvme::fill_rw(cmd, nvme::kRead, cid, nv.nsid, mem.data_dma[slot], nv.first_block + request.block_id,
                  kBlockBytes / nv.lba_bytes);
    reinterpret_cast<nvme::Command*>(mem.sq.addr)[pos] = cmd;
}

// Publish stores from every hardware wave before the leader flushes HDP and rings SQ.
__device__ inline void publish_window(DeviceLink* q, uint32_t lane, uint32_t tail) {
    sync();
    __threadfence_system();
    sync();
    if (!lane)
        publish_sq(q, tail);
    sync();
}

__device__ inline void read_window(const IoBatch& b, uint32_t requested, WindowScratch& w) {
    const Lanes L = group(&w.block);
    const uint32_t lane = L.rank;
    auto* q = static_cast<DeviceLink*>(b.link);
    const auto& r = b.requests;
    const uint32_t total = *r.count;
    if (!total)
        return;
    const auto& nv = q->remote.nvme;
    const auto& mem = q->remote.memory;
    auto& cursor = q->state.nvme;
    const uint32_t depth = nv.depth;
    bool reject = q->transport != LinkTransport::Local || mem.buffer_kind != MFLASHKV_BUFFER_HBM ||
                  !valid_queue_depth(depth) || nv.buffer_slots < depth || q->state.submit.count ||
                  cursor.sq_tail != cursor.cq_head || cursor.cq_head >= depth || cursor.cq_phase > 1 ||
                  cursor.next_cid == 65535 || !r.items || total > r.capacity;
    if (!reject) {
        for (uint64_t i = lane; i < total; i += L.size) {
            const auto& item = r.items[i];
            reject |= !item.address || item.lkey || item.block_id >= nv.block_count;
        }
    }
    if (any(L, reject) || q->state.fault) {
        const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
        for (uint64_t i = lane; i < min(total, r.capacity); i += L.size)
            b.results[i] = {code, 0, 0, 0};
        return;
    }

    // Relative CIDs interleave generation and slot. Leave 0xffff unused, even
    // when the absolute CID wraps. No assumption of physically contiguous slots.
    const uint32_t width = min(total, min(requested, depth - 1));
    // All valid endpoint depths are powers of two.
    const uint32_t mask = depth - 1, period = 65535u & ~mask;
    const uint16_t base = cursor.next_cid;
    uint32_t head = cursor.cq_head, tail = cursor.sq_tail, phase = cursor.cq_phase;
    const auto* cq = reinterpret_cast<const nvme::Completion*>(mem.cq.addr);
    for (uint32_t slot = lane; slot < width; slot += L.size) {
        w.active[slot] = slot;
        w.tag[slot] = slot;
        post_read(q, r.items[slot], (tail + slot) & mask, slot, nvme::advance_cid(base, slot));
    }
    if (!lane) {
        w.invalid = 0;
        w.block.errors = 0;
    }
    tail = (tail + width) & mask;
    publish_window(q, lane, tail);
    uint64_t last = wall_clock64();
    uint32_t issued = width, done = 0, sqdb = 1, cqdb = 0;
    uint64_t polls = 0;
    constexpr uint32_t idle = UINT32_MAX;
    while (done < issued) {
        const uint32_t live = issued - done;
        if (!lane) {
            w.block.prefix = live;
            w.expired = wall_clock64() - last > q->timeout_ticks;
        }
        if (lane < depth / 32)
            w.seen[lane] = 0;
        sync();
        if (w.expired)
            break;
        ++polls;
        // Snapshot each CQE exactly once. Only consume the continuous prefix.
        for (uint32_t j = lane; j < live; j += L.size) {
            const uint64_t word = cqe_word(cq + ((head + j) & mask));
            w.completion[j] = word;
            const bool hole = ((word >> 48) & 1u) != (phase ^ uint32_t(head + j >= depth));
#if defined(__HIP_DEVICE_COMPILE__)
            const auto holes = __ballot(hole);
            if (holes && !(lane % warpSize))
                atomicMin(&w.block.prefix, j + uint32_t(__builtin_ctzll(holes)));
#else
            if (hole)
                atomicMin(&w.block.prefix, j);
#endif
        }
        sync();
        const uint32_t count = w.block.prefix;
        sync();
        if (!count)
            continue;

        for (uint32_t j = lane; j < count; j += L.size) {
            const uint64_t word = w.completion[j];
            const uint32_t tag = nvme::cid_slot(uint16_t(word >> 32), base);
            const uint32_t slot = tag & mask, bit = 1u << (slot % 32);
            if (slot >= width || uint16_t(word >> 16) != nv.qid || uint16_t(word) >= depth ||
                tag != w.tag[slot] || w.active[slot] >= issued ||
                (atomicOr(&w.seen[slot / 32], bit) & bit)) {
                atomicOr(&w.invalid, 1u);
                continue;
            }
            w.ready[j] = slot;
        }
        sync();
        if (w.invalid)
            break;
        phase ^= uint32_t(head + count >= depth);
        head = (head + count) & mask;
        if (!lane)
            nvme_doorbell(mem.cqdb.addr, head);
        ++cqdb;
        const Lanes page{lane % kLanes, kLanes, L.shared};
        for (uint32_t j = lane / kLanes; j < count; j += L.size / kLanes) {
            const uint32_t slot = w.ready[j], id = w.active[slot];
            const uint32_t status = uint32_t(w.completion[j] >> 48);
            if (!(status >> 1))
                copy_page(page, r.items[id].address, slot_address(q, slot));
            if (!page.rank && (status >> 1))
                atomicAdd(&w.block.errors, 1u);
            if (!page.rank)
                b.results[id] = status >> 1 ? IoStatus{IoCode::NvmeError, uint8_t((status >> 9) & 7),
                                                        uint8_t(status >> 1), 0}
                                             : IoStatus{IoCode::Success, 0, 0, 0};
        }
        sync();
        // A slot becomes free only after every lane has finished copying its page.
        done += count;
        const uint32_t refill = min(count, total - issued);
        for (uint32_t j = lane; j < count; j += L.size) {
            const uint32_t slot = w.ready[j];
            if (j >= refill) {
                w.active[slot] = idle;
                continue;
            }
            const uint32_t id = issued + j;
            w.active[slot] = id;
            const uint32_t next = w.tag[slot] + depth;
            w.tag[slot] = next >= period ? next - period : next;
            post_read(q, r.items[id], (tail + j) & mask, slot, nvme::advance_cid(base, w.tag[slot]));
        }
        if (refill) {
            issued += refill;
            tail = (tail + refill) & mask;
            publish_window(q, lane, tail);
            ++sqdb;
        } else {
            sync();
        }
        last = wall_clock64();
    }

    const bool fault = done != total;
    if (fault) {
        for (uint32_t slot = lane; slot < width; slot += L.size) {
            if (w.active[slot] != idle)
                b.results[w.active[slot]] = {IoCode::TransportError, 0, 0, 0};
        }
        for (uint64_t i = uint64_t(issued) + lane; i < total; i += L.size)
            b.results[i] = {IoCode::TransportError, 0, 0, 0};
    }
    sync();
    if (!lane) {
        if (fault) {
            q->state.fault = 1;
            ++q->statistics.failures;
        }
        cursor = {tail, head, phase, nvme::advance_cid(base, issued % 65535u)};
        q->statistics.nvme_submitted += issued;
        q->statistics.data_reads += done - w.block.errors;
        q->statistics.cq_reads += polls;
        q->statistics.sq_doorbells += sqdb;
        q->statistics.cq_doorbells += cqdb;
        ++q->statistics.batches;
    }
}
} // namespace mflashkv::hcu::detail::local
