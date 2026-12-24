#pragma once
// Included inside hcu::detail by hcu_queue.hpp for direct, read-only HIP.
// Resume a validated, reserved first window. No allocation, second charge,
// or SQE readback. One CTA owns this QID through the final acknowledgement.
HCU_INLINE void window_copy(uint8_t* dst, const uint8_t* src, uint32_t lane) {
    if ((uintptr_t(dst) | uintptr_t(src)) & 7u) {
        copy_page(dst, src, lane, 32);
        return;
    }
    const auto* from = reinterpret_cast<const uint64_t*>(src) + lane;
    auto* to = reinterpret_cast<uint64_t*>(dst) + lane;
    uint64_t tmp[16];
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) tmp[i] = from[i * 32];
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) to[i * 32] = tmp[i];
    return;
}

HCU_INLINE void finish_window(Link& q, Group g) {
    static_assert(kDepth == 1024 && kFinishThreads == 512 && kBlockBytes == 4096);
    const auto& p = q.pending;
    const uint32_t width = p.issued, base = p.base_cid, lane = g.rank;
    if (!width || width > kMaxWave || width > p.count || p.count > p.capacity ||
        p.op != Operation::Read || q.grant.policy != MFH_READ_ONLY ||
        base >= 65535 || q.next_cid != nvme::advance_cid(uint16_t(base), width) ||
        q.cq_head >= kDepth || q.cq_phase > 1 || !q.poll_limit ||
        q.sq_tail != nvme::ring_advance(q.cq_head, width, kDepth) || g.size != kFinishThreads) {
        fail(q, g, Fault::Protocol);
        return;
    }
    auto& scratch = *g.scratch;
    auto& w = scratch.window;
    const auto v = view(q);
    constexpr uint32_t none = UINT32_MAX;
    for (uint32_t s = lane; s < width; s += kFinishThreads) {
        w.active[s] = s;
        w.tag[s] = s;
    }
    if (!lane) {
        w.invalid = 0;
        w.stop_refill = 0;
    }
    uint32_t head = q.cq_head, tail = q.sq_tail, phase = q.cq_phase;
    uint32_t issued = width, done = 0, empty = 0, sqdb = 0, cqdb = 0;
    Fault fault = Fault::None;
    while (done < issued) {
        const uint32_t live = issued - done;
        if (!lane) scratch.prefix = live;
        if (lane < kDepth / 32) scratch.seen[lane] = 0;
        g.sync();
        for (uint32_t j = lane; j < live; j += kFinishThreads) {
            const auto word = acquire_cqe(v.cq[(head + j) % kDepth]);
            scratch.completion[j] = word;
            const uint32_t expected = phase ^ uint32_t(head + j >= kDepth);
            const auto holes = __ballot(((word >> 48) & 1u) != expected);
            if (holes && !(lane % warpSize))
                g.minimize(j + uint32_t(__builtin_ctzll(holes)));
        }
        g.sync();
        const uint32_t count = scratch.prefix;
        if (!count) {
            g.sync();
            if (++empty >= q.poll_limit) {
                fault = Fault::Timeout;
                break;
            }
            continue;
        }
        empty = 0;
        for (uint32_t j = lane; j < count; j += kFinishThreads) {
            const auto word = scratch.completion[j];
            // Relative CIDs recover the initial post() mapping even if
            // base + slot crossed 0xffff. Subsequent tags are slot-local.
            const uint32_t tag = nvme::cid_slot(uint16_t(word >> 32), uint16_t(base));
            const uint32_t s = tag % kDepth;
            if (s >= width || uint16_t(word) >= kDepth || uint16_t(word >> 16) != kQid ||
                w.tag[s] != tag || w.active[s] >= issued ||
                (g.mark(&scratch.seen[s / 32], 1u << (s % 32)) & (1u << (s % 32)))) {
                g.mark(&w.invalid, 1u);
                continue;
            }
            if (word >> 49) g.mark(&w.stop_refill, 1u);
            w.ready[j] = s;
        }
        g.sync();
        if (w.invalid) {
            fault = Fault::InvalidCompletion;
            break;
        }
        phase ^= uint32_t(head + count >= kDepth);
        head = (head + count) % kDepth;
        if (!lane) ring(v.cq_db, head);
        ++cqdb;
        for (uint32_t j = lane / 32; j < count; j += kFinishThreads / 32) {
            const auto status = status_of(uint32_t(scratch.completion[j] >> 48));
            const uint32_t s = w.ready[j], id = w.active[s];
            if (status.code == IoCode::Success)
                window_copy(p.items[id].address, v.slots[s], lane % 32);
            if (!(lane % 32)) p.results[id] = status;
        }
        g.sync();
        // Until the final partial refill every retired slot is used again.
        // The ready list itself is the free list. Never recycle before copy.
        done += count;
        const uint32_t unissued = p.count - issued;
        const uint32_t post_count = w.stop_refill ? 0 : (count < unissued ? count : unissued);
        for (uint32_t j = lane; j < count; j += kFinishThreads) {
            const uint32_t s = w.ready[j];
            if (j >= post_count) {
                w.active[s] = none;
                continue;
            }
            const uint32_t id = issued + j;
            w.active[s] = id;
            w.tag[s] = (w.tag[s] + kDepth) % (63 * kDepth);
            nvme::Command cmd{};
            nvme::fill_rw(cmd, nvme::kRead, nvme::advance_cid(uint16_t(base), w.tag[s]), 1,
                          slot_dma(q, s), p.items[id].block_id, kLbas);
            cmd.slba += q.grant.lba0;
            v.sq[(tail + j) % kDepth] = cmd;
            p.results[id] = {IoCode::Pending};
        }
        if (post_count) {
            g.sync();
            __threadfence_system();
            g.sync();
            issued += post_count;
            tail = (tail + post_count) % kDepth;
            if (!lane) {
                flush_hdp(q.hdp);
                ring(v.sq_db, tail);
            }
            ++sqdb;
        }
        g.sync();
    }
    if (fault != Fault::None) {
        for (uint32_t s = lane; s < width; s += kFinishThreads)
            if (w.active[s] != none) p.results[w.active[s]] = {IoCode::TransportError};
    }
    g.sync();
    if (!lane) {
        if (fault != Fault::None) q.fault = fault;
        q.sq_tail = tail;
        q.cq_head = head;
        q.cq_phase = phase;
        q.next_cid = nvme::advance_cid(uint16_t(base), issued);
        q.stats.reads += issued - width;
        q.stats.sq_doorbells += sqdb;
        q.stats.hdp_flushes += sqdb;
        q.stats.cq_doorbells += cqdb;
    }
    return;
}
