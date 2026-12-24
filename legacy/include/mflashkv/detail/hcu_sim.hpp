#pragma once
// In-memory endpoint. It runs inline after SQ publication, so forward progress
// cannot depend on a second CTA being resident. There is no MMIO or physical DMA.
namespace mflashkv::hcu::detail {
inline constexpr uint32_t kQid = 2;
inline constexpr uint32_t kLbas = kBlockBytes / 512;
HCU_INLINE uint64_t slot_token(uint32_t slot) {
    return uint64_t(slot + 1) * kBlockBytes;
}
HCU_INLINE uint64_t slot_dma(const Link&, uint32_t slot) {
    return slot_token(slot);
}
HCU_INLINE bool valid_endpoint(const Link& q) {
    return q.storage && q.media;
}
HCU_INLINE QueueView view(Link& q) {
    auto& s = *q.storage;
    return {s.sq, s.cq, s.slots, &s.sq_db, &s.cq_db};
}

HCU_INLINE bool valid_sim_io(const nvme::Command& cmd, const Link& q, uint32_t i) {
    return cmd.nsid == 1 && cmd.cid != 0xffff && cmd.prp1 == slot_token(i) &&
           cmd.slba % kLbas == 0 && cmd.slba / kLbas < q.block_count && cmd.nlb == kLbas - 1 &&
           ((cmd.opcode == nvme::kRead && !cmd.control) ||
            (cmd.opcode == nvme::kWrite && (!cmd.control || cmd.control == nvme::kForceUnitAccess)));
}

HCU_INLINE void simulate(Link& q, Group g, uint32_t start, uint32_t n, bool flush) {
    auto& s = *q.storage;
    // Each command uses its own slot. As in #33, caller guarantees disjoint write targets.
    const uint32_t lanes = g.size == 1 ? 1 : kSubmitThreads;
    for (uint32_t i = g.rank / lanes; i < n; i += g.size / lanes) {
        const auto& cmd = s.sq[nvme::ring_advance(start, i, kDepth)];
        if (!flush && valid_sim_io(cmd, q, i)) {
            auto* page = q.media + (cmd.slba / kLbas) * kBlockBytes;
            if (cmd.opcode == nvme::kRead)
                copy_page(s.slots[i], page, g.rank % lanes, lanes);
            else
                copy_page(page, s.slots[i], g.rank % lanes, lanes);
        }
    }
    g.sync();
    for (uint32_t j = g.rank; j < n; j += g.size) {
        const uint32_t i = q.reverse ? n - 1 - j : j;
        const auto& cmd = s.sq[nvme::ring_advance(start, i, kDepth)];
        const bool ok = flush ? (!q.inject_flush_error && !cmd.opcode && cmd.nsid == 1 && !cmd.slba)
                              : valid_sim_io(cmd, q, i);
        const uint32_t pos = q.cq_head + j;
        const uint32_t phase = q.cq_phase ^ (pos >= kDepth);
        s.cq[pos % kDepth] = {0, 0, uint16_t(q.sq_tail), uint16_t(kQid), cmd.cid,
                             uint16_t(phase | (ok ? 0u : 2u))};
    }
    g.sync();
    return;
}
} // namespace mflashkv::hcu::detail
