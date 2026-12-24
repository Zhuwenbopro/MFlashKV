#pragma once
// Host-side oracle shared by the supervised HIP reader and an in-memory CPU test.
#include "mflashkv/hcu_lab.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

namespace multi {
using namespace mflashkv;
using Bytes = std::vector<uint8_t>;
using Page = std::array<uint8_t, MFH_PAGE>;
constexpr auto kPlan = [] {
    std::array<uint32_t, 75> plan{};
    for (unsigned i = 0; i < 9; ++i)
        plan[i] = 2u << i;
    for (unsigned i = 9; i < 73; ++i)
        plan[i] = 1023;
    plan[73] = 64;
    plan[74] = 2;
    return plan;
}();
constexpr uint32_t kBudget = [] {
    uint32_t total = 0;
    for (auto n : kPlan) {
        if (!n || n > hcu::kMaxWave)
            return 0u;
        total += n;
    }
    return total;
}();
static_assert(kBudget == 66560 && kBudget == 65 * MFH_DEPTH);
static_assert(MFH_BLOCKS == 2048 && MFH_DEPTH == 1024 && MFH_PAGE == 4096);

struct Batch {
    IoBatch batch;
    IoRequest requests[hcu::kMaxWave];
    uint32_t count;
    IoStatus results[hcu::kMaxWave];
    Page before, dest[hcu::kMaxWave], after;
};
static_assert(sizeof(Batch) < 5 * 1024 * 1024 && std::is_trivially_copyable_v<Batch>);

// Visit all 2048 blocks before repeating, independently of the SQ index. Reverse
// the application page order to catch a copy indexed by SQ position or CID.
inline uint32_t block(uint32_t seq) { return (73 * seq + 2047) % MFH_BLOCKS; }
inline void prepare(Batch& b, Batch* device, hcu::Link* link, const Bytes& ref,
                    Bytes& poison, uint32_t base, uint32_t n) {
    b.count = n;
    b.batch = {link, {device->requests, &device->count, n}, device->results};
    b.before.fill(0xa5);
    b.after.fill(0x5a);
    for (uint32_t i = 0; i < hcu::kMaxWave; ++i) {
        b.results[i] = {IoCode::NotCompleted};
        if (i >= n) {
            b.dest[i].fill(0x3c);
            b.requests[i] = {};
            continue;
        }
        const auto id = block(base + i);
        const uint32_t dst = n - 1 - i;
        b.requests[i] = {id, reinterpret_cast<uint8_t*>(&device->dest[dst]), 0};
        for (uint32_t j = 0; j < MFH_PAGE; ++j) {
            const auto byte = ref[id * MFH_PAGE + j];
            poison[i * MFH_PAGE + j] = byte ^ 0xff;
            b.dest[dst][j] = byte ^ 0x55;
        }
    }
    return;
}

inline bool filled(const Page& p, uint8_t v) {
    return std::all_of(p.begin(), p.end(), [v](uint8_t x) { return x == v; });
}

inline bool link_ok(const hcu::Link& q, const hcu::Link& initial, uint32_t total, uint32_t batches) {
    const auto& t = q.stats;
    return q.fault == hcu::Fault::None && !q.pending.active && q.remaining == kBudget - total &&
           q.sq_tail == total % MFH_DEPTH && q.cq_head == q.sq_tail &&
           q.cq_phase == (1 ^ ((total / MFH_DEPTH) & 1)) && q.next_cid == total % 65535 &&
           t.reads == total && !t.writes && !t.flushes && t.sq_doorbells == batches &&
           q.hdp && q.hdp == initial.hdp && t.hdp_flushes == batches &&
           t.cq_doorbells == batches && t.sqe_checks == total && q.hbm == initial.hbm &&
           q.db == initial.db && q.block_count == MFH_BLOCKS && q.policy == hcu::WritePolicy::Normal &&
           q.poll_limit == initial.poll_limit && !std::memcmp(&q.grant, &initial.grant, sizeof(q.grant));
}

// The previous shadow keeps every byte outside the active SQ, CQ and slots
// unchanged, even on the two smaller batches after the CID rollover.
inline bool verify(const Batch& b, const hcu::Link& q, const hcu::Link& initial,
                   const Bytes& ref, const uint8_t* peer, Bytes& shadow, uint32_t base,
                   uint32_t n, uint32_t batch_number, uint32_t& reordered) {
    if (!batch_number || batch_number > kPlan.size() || n != kPlan[batch_number - 1] ||
        b.count != n || !link_ok(q, initial, base + n, batch_number) ||
        !filled(b.before, 0xa5) || !filled(b.after, 0x5a))
        return false;
    std::array<bool, MFH_DEPTH> seen{};
    reordered = 0;
    uint32_t consumed = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t pos = (base + i) % MFH_DEPTH;
        const auto id = block(base + i);
        const auto& r = b.results[i];
        const auto* page = ref.data() + id * MFH_PAGE;
        const auto slot = MFH_DATA_OFFSET + i * MFH_PAGE;
        if (r.code != IoCode::Success || r.nvme_sc || r.nvme_sct || b.requests[i].block_id != id ||
            b.requests[i].lkey || std::memcmp(page, b.dest[n - 1 - i].data(), MFH_PAGE) ||
            std::memcmp(page, peer + slot, MFH_PAGE)) {
            std::fprintf(stderr, "data/result mismatch i=%u code=%u SC=%u SCT=%u\n", i,
                         unsigned(r.code), unsigned(r.nvme_sc), unsigned(r.nvme_sct));
            return false;
        }
        std::memcpy(shadow.data() + slot, page, MFH_PAGE);
        nvme::Command sq{};
        sq.opcode = 2;
        sq.nsid = 1;
        sq.cid = (base + i) % 65535;
        sq.prp1 = initial.grant.dma_base + slot;
        sq.slba = MF_WINDOW_LBA + uint64_t(id) * 8;
        sq.nlb = 7;
        std::memcpy(shadow.data() + MFH_SQ_OFFSET + pos * sizeof(sq), &sq, sizeof(sq));

        nvme::Completion cq{};
        const auto offset = MFH_CQ_OFFSET + pos * sizeof(cq);
        std::memcpy(&cq, peer + offset, sizeof(cq));
        const auto idx = (cq.cid + 65535u - base % 65535u) % 65535u;
        const auto head = (cq.sq_head + MFH_DEPTH - base % MFH_DEPTH) % MFH_DEPTH;
        // SQHD may advance in jumps or repeat. The CID must already have been fetched.
        if (cq.cid == 65535 || idx >= n || seen[idx] || cq.sq_id != 2 ||
            cq.status != (1 ^ (((base + i) / MFH_DEPTH) & 1)) || cq.sq_head >= MFH_DEPTH ||
            head <= idx || head < consumed || head > n) {
            std::fprintf(stderr, "CQ mismatch pos=%u CID=%u QID=%u SQHD=%u status=%u\n", pos,
                         unsigned(cq.cid), unsigned(cq.sq_id), unsigned(cq.sq_head), unsigned(cq.status));
            return false;
        }
        seen[idx] = true;
        consumed = head;
        reordered += idx != i;
        std::memcpy(shadow.data() + offset, &cq, sizeof(cq));
    }
    for (uint32_t i = n; i < hcu::kMaxWave; ++i)
        if (b.results[i].code != IoCode::NotCompleted || !filled(b.dest[i], 0x3c))
            return false;
    return consumed == n && !std::memcmp(shadow.data(), peer, PEER_BYTES);
}
} // namespace multi
