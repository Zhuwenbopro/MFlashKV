#pragma once
// Direct transport. All CPU tests use aligned process memory and synthetic grants.
// HIP builds obtain the mapping and the DMA address from a live Session.
namespace mflashkv::hcu::detail {
inline constexpr uint32_t kQid = MFH_QID;
inline constexpr uint32_t kLbas = kBlockBytes / 512;
static_assert(sizeof(nvme::Command) * kDepth == MFH_SQ_BYTES &&
              sizeof(nvme::Completion) * kDepth == MFH_CQ_BYTES);

HCU_INLINE bool valid_endpoint(const Link& q) {
    return direct_mapping_ok(q.hbm, q.db, q.hdp) &&
           mfh_grant_ok(&q.grant) && q.block_count == q.grant.blocks &&
           q.policy == direct_policy(q.grant.policy) && q.remaining <= q.grant.budget;
}

// One leader per SQ doorbell. Order the HDP write and readback before MMIO.
// The readback value is not a status code. CQ acknowledgments skip this step.
HCU_INLINE void flush_hdp(uint32_t* reg) {
#if defined(__HIP__)
    __threadfence_system();
    __hip_atomic_store(reg, uint32_t(1), __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    (void)__hip_atomic_load(reg, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
    __atomic_store_n(reg, uint32_t(1), __ATOMIC_SEQ_CST);
    (void)__atomic_load_n(reg, __ATOMIC_SEQ_CST);
#endif
    return;
}

// The HCU addresses the peer allocation via virtual pointers. Only the SSD
// consumes the DMA addresses. A PCI bus address must never be dereferenced.
HCU_INLINE QueueView view(Link& q) {
    auto* db = q.db + 2 * kQid;
    return {reinterpret_cast<nvme::Command*>(q.hbm + MFH_SQ_OFFSET),
            reinterpret_cast<nvme::Completion*>(q.hbm + MFH_CQ_OFFSET),
            reinterpret_cast<uint8_t (*)[kBlockBytes]>(q.hbm + MFH_DATA_OFFSET), db, db + 1};
}

HCU_INLINE uint64_t slot_dma(const Link& q, uint32_t i) {
    return q.grant.dma_base + MFH_DATA_OFFSET + uint64_t(i) * kBlockBytes;
}

HCU_INLINE bool intersects(uintptr_t a, uint64_t size, const void* b, uint64_t length) {
    const auto addr = uintptr_t(b);
    if (!size || !length)
        return false;
    return a < addr ? addr - a < size : a - addr < length;
}

HCU_INLINE bool app_range(const Link& q, const IoBatch& b, uintptr_t ptr, uint64_t size) {
    return ptr && ptr <= UINTPTR_MAX - size &&
           !intersects(ptr, size, q.hbm, PEER_BYTES) && !intersects(ptr, size, q.db, MFH_PAGE) &&
           !intersects(ptr, size, q.hdp, sizeof(*q.hdp)) &&
           !intersects(ptr, size, &q, sizeof(q)) && !intersects(ptr, size, &b, sizeof(b));
}

// Check descriptor spans before even reading count or clearing old results.
// A malformed result pointer must not turn error reporting into a BAR write.
HCU_INLINE bool descriptors_ok(const Link& q, const IoBatch& b) {
    const auto& r = b.requests;
    const uint64_t in = uint64_t(r.capacity) * sizeof(IoRequest);
    const uint64_t out = uint64_t(r.capacity) * sizeof(IoStatus);
    if (!valid_endpoint(q) || uintptr_t(r.count) % alignof(uint32_t) ||
        !app_range(q, b, uintptr_t(r.count), sizeof(*r.count)))
        return false;
    if (!r.items || !b.results)
        return !*r.count;
    return !(uintptr_t(r.items) % alignof(IoRequest)) && !(uintptr_t(b.results) % alignof(IoStatus)) &&
           app_range(q, b, uintptr_t(r.items), in) && app_range(q, b, uintptr_t(b.results), out) &&
           !intersects(uintptr_t(b.results), out, r.items, in) &&
           !intersects(uintptr_t(b.results), out, r.count, sizeof(*r.count)) &&
           !intersects(uintptr_t(r.items), in, r.count, sizeof(*r.count));
}

HCU_INLINE bool results_alias_page(const IoBatch& b, uint32_t n, Group g) {
    const auto& r = b.requests;
    bool overlap = false;
    for (uint64_t i = g.rank; i < n && i < r.capacity; i += g.size)
        overlap |= intersects(uintptr_t(r.items[i].address), kBlockBytes, b.results,
                              uint64_t(r.capacity) * sizeof(IoStatus));
    return g.any(overlap);
}

// One grant spans multiple graph replays. Validate even the final wave before
// publishing the first. A failed or timed-out command is never refunded.
HCU_INLINE bool reserve(Link& q, const IoBatch& b, uint32_t n, Operation op, Group g) {
    const bool write = op == Operation::Write;
    const auto& r = b.requests;
    const uint64_t charge = uint64_t(n) + (write && q.policy == WritePolicy::BatchFlush);
    if (n > r.capacity || charge > q.remaining || q.sq_tail != q.cq_head ||
        (write && (q.grant.policy == MFH_READ_ONLY || n > q.block_count)))
        return false;
    if (write) {
        for (uint32_t i = g.rank; i < (MFH_BLOCKS + 31) / 32; i += g.size)
            g.scratch->targets[i] = 0;
        g.sync();
    }
    bool bad = false;
    for (uint32_t i = g.rank; i < n; i += g.size) {
        const auto& req = r.items[i];
        const auto ptr = uintptr_t(req.address);
        if (!app_range(q, b, ptr, kBlockBytes) || req.lkey || req.block_id >= q.block_count ||
            intersects(ptr, kBlockBytes, r.items, uint64_t(r.capacity) * sizeof(IoRequest)) ||
            intersects(ptr, kBlockBytes, r.count, sizeof(*r.count))) {
            bad = true;
            continue;
        }
        if (write) {
            const uint32_t bit = 1u << (req.block_id % 32);
            bad |= (g.mark(&g.scratch->targets[req.block_id / 32], bit) & bit) != 0;
        }
    }
    if (g.any(bad))
        return false;
    if (!g.rank)
        q.remaining -= uint32_t(charge);
    g.sync();
    return true;
}
} // namespace mflashkv::hcu::detail
