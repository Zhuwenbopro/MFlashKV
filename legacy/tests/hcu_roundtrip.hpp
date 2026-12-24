#pragma once
// One pass over the private 8 MiB window per policy. This code never opens a device.
#include "hcu_multi.hpp"

namespace rt {
using namespace mflashkv;
using multi::Batch;
using multi::Bytes;
constexpr std::array<uint32_t, 12> kPlan{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1023, 2};
static_assert([] {
    uint32_t count = 0;
    for (auto n : kPlan) {
        if (!n || n >= MFH_DEPTH)
            return false;
        count += n;
    }
    return count == MFH_BLOCKS;
}());
constexpr uint32_t budget(uint32_t mode) {
    return 2 * MFH_BLOCKS + (mode == MFH_BATCH_FLUSH ? kPlan.size() : 0);
}

// Generate independently from the supervisor's reference file. Keep all physical
// identifiers and offsets in the private profile. Page data is entirely synthetic.
inline void fill(Bytes& ref, uint32_t mode) {
    for (uint32_t page = 0; page < MFH_BLOCKS; ++page) {
        for (uint32_t j = 0; j < MFH_PAGE / 4; ++j) {
            uint32_t word = ((0x544b0000u ^ (mode << 24)) + page * 0x85ebca6bu) ^ (j * 0x9e3779b9u);
            std::memcpy(ref.data() + page * MFH_PAGE + 4 * j, &word, sizeof(word));
        }
    }
    return;
}

inline void prepare(Batch& b, Batch* device, hcu::Link* link, const Bytes& ref,
                    Bytes& poison, uint32_t first, uint32_t n, bool write) {
    multi::prepare(b, device, link, ref, poison, first, n);
    for (uint32_t i = 0; i < n; ++i) {
        // Reverse the read order relative to the write. Poison every active
        // slot again so a dropped DMA cannot pass by returning the last write.
        const auto id = multi::block(first + (write ? i : n - 1 - i));
        b.requests[i].block_id = id;
        const auto* page = ref.data() + id * MFH_PAGE;
        for (uint32_t j = 0; j < MFH_PAGE; ++j) {
            poison[i * MFH_PAGE + j] = page[j] ^ 0xff;
            b.dest[n - 1 - i][j] = page[j] ^ (write ? 0 : 0x55);
        }
    }
    return;
}

inline bool link_ok(const hcu::Link& q, const hcu::Link& initial, uint32_t writes, uint32_t reads,
                    uint32_t flushes, uint32_t bells) {
    const auto mode = initial.grant.policy;
    const auto& t = q.stats;
    const auto total = reads + writes + flushes;
    return mode >= MFH_NORMAL && mode <= MFH_BATCH_FLUSH && initial.grant.budget == budget(mode) &&
           initial.grant.lba0 == MFH_RW_LBA && q.policy == hcu::direct_policy(mode) &&
           q.fault == hcu::Fault::None && !q.pending.active && q.block_count == MFH_BLOCKS &&
           q.hbm == initial.hbm && q.db == initial.db && q.poll_limit == initial.poll_limit &&
           !std::memcmp(&q.grant, &initial.grant, sizeof(q.grant)) && q.remaining == budget(mode) - total &&
           q.sq_tail == total % MFH_DEPTH && q.cq_head == q.sq_tail && q.next_cid == total % 65535 &&
           q.cq_phase == (1 ^ ((total / MFH_DEPTH) & 1)) && t.sqe_checks == total &&
           t.reads == reads && t.writes == writes && t.flushes == flushes &&
           q.hdp && q.hdp == initial.hdp && t.hdp_flushes == bells &&
           t.sq_doorbells == bells && t.cq_doorbells == bells;
}

inline bool verify(const Batch& b, const hcu::Link& q, const hcu::Link& initial,
                   const Bytes& ref, const uint8_t* peer, Bytes& shadow, uint32_t first,
                   uint32_t n, uint32_t pair, bool write, uint32_t& reordered) {
    const auto mode = initial.grant.policy;
    const uint32_t flushes = mode == MFH_BATCH_FLUSH ? pair : 0;
    const uint32_t extra = write && mode == MFH_BATCH_FLUSH;
    const uint32_t bells = 2 * pair - unsigned(write) + flushes;
    const uint32_t written = first + n, read = write ? first : written;
    if (!pair || pair > kPlan.size() || kPlan[pair - 1] != n || b.count != n ||
        !link_ok(q, initial, written, read, flushes, bells) ||
        !multi::filled(b.before, 0xa5) || !multi::filled(b.after, 0x5a))
        return false;
    const uint32_t base = written + read + flushes - n - extra;
    std::array<bool, MFH_DEPTH> seen{};
    uint32_t fetched = 0;
    reordered = 0;
    for (uint32_t i = 0; i < n + extra; ++i) {
        const uint32_t pos = (base + i) % MFH_DEPTH;
        nvme::Command sq{};
        sq.nsid = 1;
        sq.cid = (base + i) % 65535;
        if (i < n) {
            const auto& r = b.results[i];
            const uint32_t id = (2047 + 73 * (first + (write ? i : n - 1 - i))) % 2048;
            const auto slot = MFH_DATA_OFFSET + i * MFH_PAGE;
            auto* page = ref.data() + id * MFH_PAGE;
            if (r.code != IoCode::Success || r.nvme_sc || r.nvme_sct ||
                b.requests[i].block_id != id || b.requests[i].lkey ||
                std::memcmp(page, b.dest[n - 1 - i].data(), MFH_PAGE) ||
                std::memcmp(page, peer + slot, MFH_PAGE)) {
                std::fprintf(stderr, "page/result mismatch i=%u code=%u SC=%u SCT=%u\n", i,
                             unsigned(r.code), unsigned(r.nvme_sc), unsigned(r.nvme_sct));
                return false;
            }
            std::memcpy(shadow.data() + slot, page, MFH_PAGE);
            sq.opcode = write ? 1 : 2;
            sq.prp1 = initial.grant.dma_base + slot;
            sq.slba = MFH_RW_LBA + uint64_t(id) * 8;
            sq.nlb = 7;
            sq.control = write && mode == MFH_FUA ? 0x4000 : 0;
        }
        // A Flush consumes its own CID and has no LBA, control bits or PRP.
        std::memcpy(shadow.data() + MFH_SQ_OFFSET + pos * sizeof(sq), &sq, sizeof(sq));
        nvme::Completion cq{};
        const auto offset = MFH_CQ_OFFSET + pos * sizeof(cq);
        std::memcpy(&cq, peer + offset, sizeof(cq));
        const uint32_t idx = (cq.cid + 65535u - base % 65535u) % 65535u;
        const uint32_t head = (cq.sq_head + MFH_DEPTH - base % MFH_DEPTH) % MFH_DEPTH;
        if (cq.cid == 65535 || cq.sq_id != 2 || cq.sq_head >= MFH_DEPTH ||
            cq.status != (1 ^ (((base + i) / MFH_DEPTH) & 1)))
            return false;
        if (i < n) {
            if (idx >= n || seen[idx] || head <= idx || head < fetched || head > n)
                return false;
            seen[idx] = true;
            fetched = head;
            reordered += idx != i;
        } else if (idx != n || cq.sq_head != (pos + 1) % MFH_DEPTH) {
            return false;
        }
        std::memcpy(shadow.data() + offset, &cq, sizeof(cq));
    }
    for (uint32_t i = n; i < hcu::kMaxWave; ++i)
        if (b.results[i].code != IoCode::NotCompleted || !multi::filled(b.dest[i], 0x3c))
            return false;
    return fetched == n && !std::memcmp(shadow.data(), peer, PEER_BYTES);
}
} // namespace rt
