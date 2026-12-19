#pragma once
// Shared by the CPU model and the HIP kernels. Scheduling and CQ traversal
// follow MiniMax-AI/MFlashKV HIP #33, src/hip/{batch_kernels.hip,local.hpp}.
#include "hcu_group.hpp"
namespace mflashkv::hcu::detail {
struct QueueView {
    nvme::Command* sq;
    nvme::Completion* cq;
    uint8_t (*slots)[kBlockBytes];
    uint32_t *sq_db, *cq_db;
};
} // namespace mflashkv::hcu::detail
#if HCU_DIRECT
#include "hcu_direct.hpp"
#else
#include "hcu_sim.hpp"
#endif

namespace mflashkv::hcu::detail {
HCU_INLINE void fail(Link& q, Group g, Fault why) {
    g.sync();
    if (!g.rank && q.fault == Fault::None)
        q.fault = why;
    g.sync();
    return;
}

HCU_INLINE nvme::Command command(const Link& q, uint32_t first, uint32_t i, bool flush) {
    nvme::Command cmd{};
    cmd.nsid = 1;
    cmd.cid = nvme::advance_cid(uint16_t(q.next_cid), i);
    if (!flush) {
        const auto& p = q.pending;
        const bool write = p.op == Operation::Write;
        nvme::fill_rw(cmd, write ? nvme::kWrite : nvme::kRead, cmd.cid, 1, slot_dma(q, i),
                      p.items[first + i].block_id, kLbas);
#if HCU_DIRECT
        cmd.slba += q.grant.lba0;
#endif
        cmd.control = write && p.policy == WritePolicy::Fua ? nvme::kForceUnitAccess : 0;
    }
    return cmd;
}

#if HCU_SQE_CHECK
HCU_INLINE bool mismatch(const nvme::Command& stored, const nvme::Command& expected) {
    const auto* src = reinterpret_cast<const volatile uint8_t*>(&stored);
    const auto* ref = reinterpret_cast<const uint8_t*>(&expected);
    uint32_t diff = 0;
    for (uint32_t k = 0; k < sizeof(expected); ++k)
        diff |= src[k] ^ ref[k];
    return diff != 0;
}
#endif

// At most one wave is outstanding. Use a dedicated command (and CID) for Flush.
HCU_INLINE bool post(Link& q, Group g, uint32_t first, bool flush = false) {
    auto& p = q.pending;
    const auto s = view(q);
    const uint32_t n = flush ? 1 : nvme::wave_size(p.count - first, kDepth);
    const uint32_t start = q.sq_tail;
    if (!flush) {
        bool invalid = false;
        for (uint32_t i = g.rank; i < n; i += g.size) {
            const auto& r = p.items[first + i];
            invalid |= !r.address || r.lkey != 0 || r.block_id >= q.block_count;
        }
        if (g.any(invalid))
            return false;
        if (p.op == Operation::Write) {
            for (uint32_t i = 0; i < n; ++i)
                copy_page(s.slots[i], p.items[first + i].address, g.rank, g.size);
        }
    }
    for (uint32_t i = g.rank; i < n; i += g.size) {
        s.sq[nvme::ring_advance(start, i, kDepth)] = command(q, first, i, flush);
        if (!flush)
            p.results[first + i] = {IoCode::Pending};
    }
    g.sync();
#if !HCU_DIRECT
    // Test-only corruption between construction and publication.
    if (q.inject_sqe && !g.rank)
        s.sq[start].slba = uint64_t(q.block_count) * kLbas;
#endif
#if HCU_SQE_CHECK
    g.sync();
    bool bad = false;
    for (uint32_t i = g.rank; i < n; i += g.size)
        bad |= mismatch(s.sq[nvme::ring_advance(start, i, kDepth)], command(q, first, i, flush));
    if (!g.rank)
        q.stats.sqe_checks += n;
    if (g.any(bad)) {
        fail(q, g, Fault::SqeMismatch);
        if (!flush)
            for (uint32_t i = g.rank; i < n; i += g.size)
                p.results[first + i] = {IoCode::TransportError};
        g.sync();
        // A failed first wave never reached its doorbell. Retire the batch
        // here since finish() skips faulted links. Later waves and Flush
        // already run inside finish(), which still needs the batch results.
        if (!first && !flush) {
            if (!g.rank)
                q.pending = {};
            g.sync();
        }
        return false;
    }
#endif
#if HCU_DIRECT && defined(__HIP__)
    // All SQE and payload producers participate before the leader rings MMIO.
    __threadfence_system();
    g.sync();
#endif
    if (!g.rank) {
        const uint32_t tail = nvme::ring_advance(start, n, kDepth);
        ring(s.sq_db, tail);
        p.issued = n;
        p.base_cid = q.next_cid;
        q.next_cid = nvme::advance_cid(uint16_t(q.next_cid), n);
        q.sq_tail = tail;
        ++q.stats.sq_doorbells;
        if (flush)
            ++q.stats.flushes;
        else if (p.op == Operation::Write)
            q.stats.writes += n;
        else
            q.stats.reads += n;
    }
    g.sync();
#if !HCU_DIRECT
    simulate(q, g, start, n, flush);
#endif
    return true;
}

HCU_INLINE IoStatus status_of(uint32_t status) {
    if (status >> 1)
        return {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1), 0};
    return {IoCode::Success};
}

// For an external producer, validate and consume the same acquired word.
// A later DMA store must never supply an unchecked CID for the slot copy.
HCU_INLINE uint64_t completed_word([[maybe_unused]] const QueueView& s,
                                   [[maybe_unused]] Group g, uint32_t pos) {
#if HCU_DIRECT
    return g.scratch->completion[pos];
#else
    return acquire_cqe(s.cq[pos]);
#endif
}

// Consume a contiguous prefix in CQ order. CID (not the CQ offset) selects the
// destination of each completion, including across both kinds of ring wrap.
HCU_INLINE IoStatus drain(Link& q, Group g, uint32_t first, bool flush = false) {
    auto& p = q.pending;
    const auto s = view(q);
    const uint32_t n = p.issued;
    const uint32_t head = q.cq_head, phase = q.cq_phase;
    for (uint32_t i = g.rank; i < (n + 31) / 32; i += g.size)
        g.scratch->seen[i] = 0;
    uint32_t done = 0, empty_polls = 0;
    IoStatus result{IoCode::Success};
    while (done < n) {
        if (!g.rank)
            g.scratch->prefix = n;
        g.sync();
        for (uint32_t j = done + g.rank; j < n; j += g.size) {
            const uint32_t pos = head + j;
            const auto word = acquire_cqe(s.cq[pos % kDepth]);
            if (((word >> 48) & 1) != (phase ^ (pos >= kDepth))) {
                g.minimize(j);
                break;
            }
#if HCU_DIRECT
            g.scratch->completion[pos % kDepth] = word;
#endif
        }
        g.sync();
        const uint32_t end = g.scratch->prefix;
        g.sync();
        if (end == done) {
            if (++empty_polls >= q.poll_limit) {
                fail(q, g, Fault::Timeout);
                return {IoCode::TransportError};
            }
            continue;
        }
        empty_polls = 0;
        bool bad = false, errors = false;
        for (uint32_t j = done + g.rank; j < end; j += g.size) {
            const uint64_t word = completed_word(s, g, (head + j) % kDepth);
            const uint32_t i = nvme::cid_slot(uint16_t(word >> 32), uint16_t(p.base_cid));
            if (uint16_t(word) >= kDepth || uint16_t(word >> 16) != kQid || i >= n) {
                bad = true;
                continue;
            }
            const uint32_t mask = 1u << (i % 32);
            bad |= (g.mark(&g.scratch->seen[i / 32], mask) & mask) != 0;
            errors |= (word >> 49) != 0;
        }
        if (g.any(bad)) {
            fail(q, g, Fault::InvalidCompletion);
            return {IoCode::TransportError};
        }
        if (g.any(errors))
            result.code = IoCode::NvmeError;
        // All lanes see the same flush status. Successful reads are copied by
        // one logical 32-thread group per slot, including on wave64.
        if (flush) {
            result = status_of(uint32_t(completed_word(s, g, head) >> 48));
        } else {
            const uint32_t lanes = g.size == 1 ? 1 : kSubmitThreads;
            for (uint32_t j = done + g.rank / lanes; j < end; j += g.size / lanes) {
                const uint64_t word = completed_word(s, g, (head + j) % kDepth);
                const uint32_t i = nvme::cid_slot(uint16_t(word >> 32), uint16_t(p.base_cid));
                const IoStatus status = status_of(uint32_t(word >> 48));
                if (status.code == IoCode::Success && p.op == Operation::Read)
                    copy_page(p.items[first + i].address, s.slots[i], g.rank % lanes, lanes);
                if (g.rank % lanes == 0)
                    p.results[first + i] = status;
            }
        }
        g.sync();
        done = end;
    }
    if (!g.rank) {
        q.cq_head = nvme::ring_advance(head, n, kDepth);
        q.cq_phase = phase ^ (head + n >= kDepth);
        ring(s.cq_db, q.cq_head);
        ++q.stats.cq_doorbells;
    }
    g.sync();
    return result;
}

// Never touch an unvalidated direct descriptor. The caller must always supply
// its live session link. Without a link, even count could point at MMIO.
HCU_INLINE void reject(const IoBatch& b, Group g) {
#if HCU_DIRECT
    if (!b.link)
        return;
#endif
    if (b.results && b.requests.count)
        for (uint64_t i = g.rank; i < b.requests.capacity && i < *b.requests.count; i += g.size)
            b.results[i] = {IoCode::TransportError};
    return;
}

HCU_INLINE void issue(const IoBatch& b, Operation op, Group g) {
    if (!b.link) {
        reject(b, g);
        return;
    }
    auto& q = *static_cast<Link*>(b.link);
    const auto& r = b.requests;
    if (q.pending.active) {
        fail(q, g, Fault::Protocol);
        return;
    }
#if HCU_DIRECT
    if (!descriptors_ok(q, b) || (*r.count && results_alias_page(b, *r.count, g))) {
        fail(q, g, Fault::InvalidLink);
        return;
    }
#endif
    if (!r.count || !valid_endpoint(q) || !q.block_count || q.block_count > kMaxBlocks ||
        q.next_cid >= 65535 || q.sq_tail >= kDepth || q.cq_head >= kDepth || q.cq_phase > 1 ||
        q.policy > WritePolicy::BatchFlush || !q.poll_limit || (*r.count && (!r.items || !b.results))) {
        reject(b, g);
        fail(q, g, Fault::InvalidLink);
        return;
    }
    const uint32_t n = *r.count;
    const IoCode initial = q.fault == Fault::None ? IoCode::NotCompleted : IoCode::TransportError;
    for (uint64_t i = g.rank; i < n && i < r.capacity; i += g.size)
        b.results[i] = {initial};
    g.sync();
    if (!n || q.fault != Fault::None)
        return;
#if HCU_DIRECT
    if (!reserve(q, b, n, op, g)) {
        reject(b, g);
        fail(q, g, Fault::Denied);
        return;
    }
#endif
    if (!g.rank)
        q.pending = {r.items, b.results, r.count, n, r.capacity, 0, 0, op, q.policy, true};
    g.sync();
    if (n <= r.capacity)
        post(q, g, 0);
}

HCU_INLINE void finish(const IoBatch& b, Operation op, Group g) {
    if (!b.link) {
        reject(b, g);
        return;
    }
    auto& q = *static_cast<Link*>(b.link);
    const auto& p = q.pending;
    if (q.fault != Fault::None)
        return;
#if HCU_DIRECT
    if (!descriptors_ok(q, b)) {
        fail(q, g, Fault::InvalidLink);
        return;
    }
#endif
    if (!p.active && b.requests.count && !*b.requests.count)
        return;
    if (!p.active || p.op != op || p.items != b.requests.items || p.results != b.results ||
        p.count_ptr != b.requests.count || p.count != *p.count_ptr || p.capacity != b.requests.capacity ||
        p.policy != q.policy) {
        fail(q, g, Fault::Protocol);
        return;
    }
    uint32_t first = 0;
    if (p.issued) {
        for (;;) {
            const auto status = drain(q, g, first);
            if (status.code == IoCode::TransportError) {
                for (uint32_t i = g.rank; i < p.issued; i += g.size)
                    if (p.results[first + i].code == IoCode::Pending)
                        p.results[first + i] = status;
                break;
            }
            if (status.code != IoCode::Success)
                break;
            first += p.issued;
            if (first == p.count || !post(q, g, first))
                break;
        }
        // A failed Flush cannot leave a success visible for a write whose
        // requested completion contract included this namespace flush.
        if (op == Operation::Write && p.policy == WritePolicy::BatchFlush) {
            g.sync();
            IoStatus flush{IoCode::NotCompleted};
            if (first == p.count)
                flush = post(q, g, first, true) ? drain(q, g, first, true) : IoStatus{IoCode::TransportError};
            if (flush.code != IoCode::Success)
                for (uint64_t i = g.rank; i < p.count; i += g.size)
                    if (p.results[i].code == IoCode::Success)
                        p.results[i] = flush;
        }
    }
    g.sync();
    if (!g.rank)
        q.pending = {};
    g.sync();
}
} // namespace mflashkv::hcu::detail
#undef HCU_INLINE
