// CPU-only end-to-end check of the supervised reader's batch plan and verifier.
#include "hcu_multi.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>

using namespace mflashkv;
namespace {
struct alignas(4096) Peer {
    uint8_t data[6 * 1024 * 1024];
    nvme::Command sq[1024];
    nvme::Completion cq[1024];
    uint8_t suffix[2 * 1024 * 1024 - 1024 * 80];
};
static_assert(sizeof(Peer) == PEER_BYTES && offsetof(Peer, sq) == MFH_SQ_OFFSET &&
              offsetof(Peer, cq) == MFH_CQ_OFFSET);

// Consume only the wire image. Complete in reverse order, including across ring
// and CID boundaries, after fetching the whole SQ prefix (one shared SQHD).
void serve(Peer& p, const multi::Bytes& disk, uint32_t base, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const auto& cmd = p.sq[(base + i) % 1024];
        assert(cmd.opcode == 2 && cmd.nsid == 1 && cmd.nlb == 7 && cmd.cid == (base + i) % 65535);
        assert(cmd.prp1 == MF_BAR_START + (1 + i) * 4096 && !cmd.prp2);
        assert(cmd.slba >= MF_WINDOW_LBA && cmd.slba < MF_WINDOW_LBA + 16384 && !(cmd.slba % 8));
        std::memcpy(p.data + (cmd.prp1 - MF_BAR_START), disk.data() + (cmd.slba - MF_WINDOW_LBA) * 512, 4096);
    }
    for (uint32_t j = 0; j < n; ++j) {
        auto& cq = p.cq[(base + j) % 1024];
        cq.sq_head = (base + n) % 1024;
        cq.sq_id = 2;
        cq.cid = p.sq[(base + n - 1 - j) % 1024].cid;
        cq.status = 1 ^ (((base + j) / 1024) & 1);
    }
}
} // namespace

int main() {
    auto peer = std::make_unique<Peer>();
    auto* image = reinterpret_cast<uint8_t*>(peer.get());
    alignas(4096) uint32_t db[1024]{};
    uint32_t hdp = 0;
    const mfh_grant grant{MF_WINDOW_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, 1024, 2, 4, 2048,
                          MFH_READ_ONLY, multi::kBudget};
    hcu::Link q{};
    assert(hcu::bind_direct(q, grant, image, db, &hdp, 1000000));
    const auto initial = q;
    multi::Bytes disk(2048 * 4096), poison(1023 * 4096), shadow(PEER_BYTES);
    for (size_t i = 0; i < disk.size(); ++i)
        disk[i] = uint8_t(i ^ ((i / 4096) >> (i % 2 ? 0 : 8)));
    auto b = std::make_unique<multi::Batch>();
    uint32_t base = 0, batch = 0;
    for (uint32_t n : multi::kPlan) {
        ++batch;
        assert(n >= 2 && n <= 1023);
        multi::prepare(*b, b.get(), &q, disk, poison, base, n);
        std::memcpy(image + MFH_DATA_OFFSET, poison.data(), n * 4096);
        hcu::cpu::read_submit(b->batch);
        assert(db[4] == (base + n) % 1024 && db[5] == base % 1024);
        assert(q.hdp == &hdp && hdp == 1 && q.stats.hdp_flushes == batch);
        hdp = 0;
        serve(*peer, disk, base, n);
        hcu::cpu::read_wait(b->batch);
        assert(db[5] == db[4] && !hdp && q.stats.hdp_flushes == batch);
        if (!base) {
            auto reject = [&](auto& field, auto bad) {
                const auto saved = field;
                auto scratch = shadow;
                uint32_t ignored = 0;
                field = bad;
                assert(!multi::verify(*b, q, initial, disk, image, scratch, base, n, batch, ignored));
                field = saved;
            };
            reject(image[0], 1);
            reject(q.hdp, nullptr);
            reject(q.stats.hdp_flushes, 0);
            reject(peer->cq[0].cid, peer->cq[1].cid);
            reject(peer->cq[0].status, 0);
            reject(b->requests[0].address[0], b->requests[0].address[0] ^ 1);
        }
        uint32_t reordered = 0;
        assert(multi::verify(*b, q, initial, disk, image, shadow, base, n, batch, reordered));
        assert(reordered > 0);
        base += n;
    }
    assert(base == 66560 && batch == 75 && q.remaining == 0 && q.next_cid == 1025);
    std::puts("PASS CPU multi-read: 75 batches, 65 queue wraps, 1 CID wrap, six corruptions rejected");
}
