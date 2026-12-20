// CPU-only controller. It consumes the wire image, never Link or application buffers.
#include "hcu_roundtrip.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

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

struct Controller {
    std::unique_ptr<Peer> peer = std::make_unique<Peer>();
    alignas(4096) uint32_t db[1024]{};
    uint32_t hdp = 0;
    rt::Bytes disk = rt::Bytes(2048 * 4096, 0xa5);
    std::array<bool, 2048> written{};
    uint32_t seq = 0;

    void serve(uint32_t n, uint8_t opcode, uint32_t mode) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (__atomic_load_n(&db[4], __ATOMIC_ACQUIRE) == seq % 1024) {
            assert(std::chrono::steady_clock::now() < deadline);
            std::this_thread::yield();
        }
        const auto tail = (seq + n) % 1024;
        assert(__atomic_load_n(&db[4], __ATOMIC_ACQUIRE) == tail);
        // Re-arm the mock for each SQ publication, including standalone Flush.
        assert(__atomic_exchange_n(&hdp, 0, __ATOMIC_ACQ_REL) == 1);
        assert(__atomic_load_n(&db[5], __ATOMIC_ACQUIRE) == seq % 1024);
        for (uint32_t i = 0; i < n; ++i) {
            const auto& cmd = peer->sq[(seq + i) % 1024];
            nvme::Command expected{};
            expected.opcode = opcode;
            expected.nsid = 1;
            expected.cid = (seq + i) % 65535;
            if (opcode) {
                assert(cmd.slba >= MFH_RW_LBA && cmd.slba < MFH_RW_LBA + 16384 && !(cmd.slba % 8));
                expected.slba = cmd.slba;
                expected.prp1 = MF_BAR_START + (1 + i) * 4096;
                expected.nlb = 7;
                expected.control = opcode == 1 && mode == MFH_FUA ? 0x4000 : 0;
            }
            assert(!std::memcmp(&cmd, &expected, sizeof(cmd)));
            if (!opcode)
                continue;
            const auto id = (cmd.slba - MFH_RW_LBA) / 8;
            auto* block = disk.data() + id * 4096;
            auto* slot = peer->data + (cmd.prp1 - MF_BAR_START);
            if (opcode == 1) {
                assert(!written[id]);
                written[id] = true;
                std::memcpy(block, slot, 4096);
            } else {
                assert(written[id]);
                std::memcpy(slot, block, 4096);
            }
        }
        // Reverse CID order, after fetching all commands in this doorbell.
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t cid = (seq + n - 1 - i) % 65535;
            const uint64_t phase = 1 ^ (((seq + i) / 1024) & 1);
            const uint64_t word = tail | (2u << 16) | (cid << 32) | (phase << 48);
            auto* dst = reinterpret_cast<uint64_t*>(&peer->cq[(seq + i) % 1024]) + 1;
            __atomic_store_n(dst, word, __ATOMIC_RELEASE);
        }
        seq += n;
    }
};

void check(uint32_t mode) {
    Controller ctl;
    auto* image = reinterpret_cast<uint8_t*>(ctl.peer.get());
    const mfh_grant grant{MFH_RW_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, 1024, 2, 4, 2048,
                          mode, rt::budget(mode)};
    hcu::Link q{};
    assert(hcu::bind_direct(q, grant, image, ctl.db, &ctl.hdp, 100000000));
    const auto initial = q;
    rt::Bytes ref(ctl.disk.size()), poison(1023 * 4096), shadow(PEER_BYTES);
    rt::fill(ref, mode);
    auto b = std::make_unique<rt::Batch>();
    uint32_t first = 0, pair = 0;
    for (uint32_t n : rt::kPlan) {
        ++pair;
        assert(n && n <= 1023);
        for (bool write : {true, false}) {
            rt::prepare(*b, b.get(), &q, ref, poison, first, n, write);
            std::memcpy(image + MFH_DATA_OFFSET, poison.data(), n * 4096);
            std::thread controller([&] {
                ctl.serve(n, write ? 1 : 2, mode);
                if (write && mode == MFH_BATCH_FLUSH)
                    ctl.serve(1, 0, mode);
            });
            if (write) {
                hcu::cpu::write_submit(b->batch);
                hcu::cpu::write_wait(b->batch);
            } else {
                hcu::cpu::read_submit(b->batch);
                hcu::cpu::read_wait(b->batch);
            }
            controller.join();
            assert(ctl.db[5] == ctl.seq % 1024 && ctl.db[4] == ctl.db[5]);
            assert(q.hdp == &ctl.hdp && !ctl.hdp && q.stats.hdp_flushes == q.stats.sq_doorbells);
            uint32_t reordered = 0;
            auto verify = [&](rt::Bytes& previous) {
                return rt::verify(*b, q, initial, ref, image, previous, first, n, pair, write, reordered);
            };
            if (pair == 1) {
                auto reject = [&](auto& field, auto mask) {
                    auto scratch = shadow;
                    field ^= mask;
                    assert(!verify(scratch));
                    field ^= mask;
                };
                if (write) {
                    reject(ctl.peer->sq[0].control, 0x4000);
                    reject(q.stats.hdp_flushes, 1);
                    if (mode == MFH_BATCH_FLUSH)
                        reject(ctl.peer->cq[1].status, 2);
                } else {
                    reject(b->requests[0].address[0], 1);
                    reject(image[0], 1);
                }
            }
            assert(verify(shadow));
        }
        first += n;
    }
    assert(first == 2048 && ctl.disk == ref && !q.remaining);
    assert(ctl.seq == 4096 + (mode == MFH_BATCH_FLUSH ? pair : 0));
    assert(q.stats.hdp_flushes == (mode == MFH_BATCH_FLUSH ? 36u : 24u));
    for (bool written : ctl.written)
        assert(written);
}
} // namespace

int main() {
    for (uint32_t mode : {MFH_NORMAL, MFH_FUA, MFH_BATCH_FLUSH})
        check(mode);
    std::puts("PASS CPU roundtrip: 3 policies, 2048 unique pages each, reverse CQ, corruption checks");
}
