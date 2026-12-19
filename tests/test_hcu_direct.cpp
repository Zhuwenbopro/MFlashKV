// CPU only. The direct transport sees synthetic DMA addresses and a private
// doorbell page. Only the independent controller below may publish a CQE.
#include "mflashkv/hcu.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::hcu;

namespace {
constexpr uint32_t depth = 1024, limit = 1023, page = 4096;
constexpr uint32_t sq_db = 4, cq_db = 5; // QID 2 within the 4-byte-stride doorbell page
constexpr uint32_t sentinel = 0xdeadbeef;
constexpr uint64_t dma_base = MF_BAR_END - PEER_BYTES; // Last legal mapping, distinct from BAR start.

// Define physical offsets independently from the device pointer calculations.
struct alignas(page) Region {
    uint8_t guard[page];
    uint8_t slots[depth][page];
    uint8_t gap[6 * 1024 * 1024 - (depth + 1) * page];
    nvme::Command sq[depth];
    nvme::Completion cq[depth];
    uint8_t tail[2 * 1024 * 1024 - depth * 80];
};
static_assert(sizeof(Region) == PEER_BYTES && offsetof(Region, slots) == MFH_DATA_OFFSET);
static_assert(offsetof(Region, sq) == MFH_SQ_OFFSET && offsetof(Region, cq) == MFH_CQ_OFFSET);
static_assert(MFH_RW_LBA > UINT32_MAX && MF_BAR_START > UINT32_MAX);

struct Fixture {
    std::unique_ptr<Region> hbm = std::make_unique<Region>();
    alignas(page) uint32_t db[page / 4];
    Link link{};
    uint32_t count = depth;
    alignas(64) IoRequest requests[depth]{};
    IoStatus results[depth]{};
    IoBatch batch{&link, {requests, &count, depth}, results};
    std::vector<uint8_t> app;
    mfh_grant grant;

    Fixture(uint32_t policy, uint32_t budget, uint32_t polls = 100000000)
        : app(depth * page),
          grant{policy == MFH_READ_ONLY ? MF_WINDOW_LBA : MFH_RW_LBA, dma_base, MFH_ABI,
                PEER_BYTES, depth, 2, 4, 2048, policy, budget} {
        std::fill_n(db, page / 4, sentinel);
        db[sq_db] = db[cq_db] = 0;
        assert(bind_direct(link, grant, hbm.get(), db, polls));
        for (uint32_t i = 0; i < depth; ++i) {
            requests[i] = {(73 * i + 2047) % 2048, app.data() + i * page, 0};
            results[i].code = IoCode::Success; // A failed replay must remove stale successes.
        }
    }

    void check(IoCode code, uint32_t pos) const {
        for (uint32_t i = 0; i < std::min(count, depth); ++i)
            assert(results[i].code == code);
        assert(!link.pending.active);
        for (uint32_t i = 0; i < page / 4; ++i)
            assert(db[i] == ((i == sq_db || i == cq_db) ? pos : sentinel));
    }

    void complete(uint32_t pos, uint32_t head, uint32_t cid, uint32_t qid = 2, uint32_t sc = 0) {
        const uint32_t phase = 1 ^ ((pos / depth) & 1);
        const uint64_t word = head | (uint64_t(qid) << 16) | (uint64_t(cid) << 32) |
                              (uint64_t(phase | (sc << 1)) << 48);
        auto* address = reinterpret_cast<uint64_t*>(&hbm->cq[pos % depth]) + 1;
        __atomic_store_n(address, word, __ATOMIC_RELEASE);
    }

    // The controller never inspects Link or any application buffer. The SQ
    // release orders commands and payloads, the CQ release orders read data.
    void serve(uint32_t start, uint32_t first, uint32_t n, uint8_t opcode, uint8_t* media) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (__atomic_load_n(&db[sq_db], __ATOMIC_ACQUIRE) == start % depth) {
            assert(std::chrono::steady_clock::now() < deadline);
            std::this_thread::yield();
        }
        const uint32_t tail = (start + n) % depth;
        assert(__atomic_load_n(&db[sq_db], __ATOMIC_ACQUIRE) == tail);
        assert(__atomic_load_n(&db[cq_db], __ATOMIC_ACQUIRE) == start % depth);
        for (uint32_t i = 0; i < n; ++i) {
            const auto& cmd = hbm->sq[(start + i) % depth];
            nvme::Command expected{};
            expected.opcode = opcode;
            expected.nsid = 1;
            expected.cid = (start + i) % 65535;
            if (opcode) {
                expected.prp1 = dma_base + (1 + i) * page;
                expected.slba = grant.lba0 + 8 * ((73 * (first + i) + 2047) % 2048);
                expected.nlb = 7;
                expected.control = opcode == 1 && grant.policy == MFH_FUA ? 0x4000 : 0;
            }
            assert(!std::memcmp(&cmd, &expected, sizeof(cmd)));
            if (opcode) {
                auto* block = media + ((cmd.slba - grant.lba0) / 8) * page;
                auto* slot = hbm->slots[i];
                if (opcode == 1)
                    std::memcpy(block, slot, page);
                else
                    std::memcpy(slot, block, page);
            }
        }
        for (uint32_t j = 0; j < n; ++j)
            complete(start + j, tail, (start + n - j - 1) % 65535); // Reverse CID order.
    }
};

void roundtrip(uint32_t policy) {
    const uint32_t flush = policy == MFH_BATCH_FLUSH, total = 2 * depth + flush;
    Fixture f(policy, total);
    std::vector<uint8_t> disk(2048 * page, 0x5a);
    for (uint32_t i = 0; i < depth; ++i)
        for (uint32_t j = 0; j < page; ++j)
            f.app[i * page + j] = uint8_t(j ^ (j & 1 ? i : i >> 8));
    const auto expected = f.app;
    cpu::write_submit(f.batch);
    assert(f.db[sq_db] == limit && !f.db[cq_db] && f.link.remaining == depth);
    assert(f.results[limit - 1].code == IoCode::Pending && f.results[limit].code == IoCode::NotCompleted);
    std::thread controller([&] {
        f.serve(0, 0, limit, 1, disk.data());
        f.serve(limit, limit, 1, 1, disk.data());
        if (flush)
            f.serve(depth, 0, 1, 0, disk.data());
        f.serve(depth + flush, 0, limit, 2, disk.data());
        f.serve(depth + flush + limit, limit, 1, 2, disk.data());
    });
    cpu::write_wait(f.batch);
    assert(f.link.fault == Fault::None && f.app == expected);
    f.check(IoCode::Success, flush);
    std::memset(f.hbm->slots, 0x66, sizeof(f.hbm->slots));
    std::fill(f.app.begin(), f.app.end(), 0xa5);
    cpu::read_submit(f.batch);
    assert(!f.link.remaining);
    cpu::read_wait(f.batch);
    controller.join();
    f.check(IoCode::Success, flush);
    assert(f.link.fault == Fault::None && f.app == expected);
    const auto& s = f.link.stats;
    assert(s.reads == depth && s.writes == depth && s.flushes == flush);
    assert(s.sq_doorbells == 4 + flush && s.cq_doorbells == 4 + flush);
    assert(s.sqe_checks == (HCU_SQE_CHECK ? total : 0));
    assert(f.link.cq_phase == 1 && f.link.next_cid == total);
    // A subsequent batch must not replenish the session grant.
    f.count = 1;
    cpu::read_submit(f.batch);
    cpu::read_wait(f.batch);
    assert(f.link.fault == Fault::Denied && s.sq_doorbells == 4 + flush);
    f.check(IoCode::TransportError, flush);
}

void denied() {
    {
        Fixture f(MFH_READ_ONLY, 1);
        Link q{};
        assert(!bind_direct(q, f.grant, f.hbm.get(), f.hbm->tail, 1));
        assert(!bind_direct(q, f.grant, f.hbm->guard + 1, f.db, 1));
        assert(!bind_direct(q, f.grant, f.hbm.get(), f.db + 1, 1));
        assert(!bind_direct(q, f.grant, f.hbm.get(), f.db, 0));
    }
    for (int kind = 0; kind < 7; ++kind) {
        const uint32_t policy = kind == 0 ? MFH_READ_ONLY : kind == 1 ? MFH_BATCH_FLUSH : MFH_NORMAL;
        Fixture f(policy, kind == 3 ? depth + 1 : depth);
        if (kind == 2)
            f.requests[limit].block_id = 2048; // A bad second wave must veto the first.
        if (kind == 3)
            ++f.count;
        if (kind == 4)
            f.requests[limit].block_id = f.requests[0].block_id;
        if (kind == 5)
            f.requests[limit].address = f.hbm->gap + sizeof(f.hbm->gap) - 8;
        if (kind == 6)
            f.requests[limit].address = reinterpret_cast<uint8_t*>(f.db);
        cpu::write_submit(f.batch);
        cpu::write_wait(f.batch);
        f.check(IoCode::TransportError, 0);
        assert(f.link.fault == Fault::Denied && !f.link.stats.sq_doorbells);
        assert(f.link.remaining == f.grant.budget && !f.hbm->sq[0].opcode);
    }
}

void bad_descriptors() {
    for (bool write : {false, true}) {
        Fixture f(MFH_NORMAL, depth);
        f.requests[limit].address = reinterpret_cast<uint8_t*>(f.results);
        const auto operation = write ? cpu::write_submit : cpu::read_submit;
        operation(f.batch);
        assert(f.link.fault == Fault::InvalidLink && f.link.remaining == depth);
        f.check(IoCode::Success, 0); // No result stores into an application page.
    }
    // Even clearing stale statuses could ring an unintended doorbell. A bad
    // descriptor must stop before reading its count or writing any results.
    {
        Fixture f(MFH_READ_ONLY, 1);
        f.count = f.batch.requests.capacity = 1;
        f.batch.link = nullptr;
        f.batch.results = reinterpret_cast<IoStatus*>(f.db);
        cpu::read_submit(f.batch);
        cpu::read_wait(f.batch);
        f.check(IoCode::Success, 0);
    }
    for (int kind = 0; kind < 9; ++kind) {
        Fixture f(MFH_READ_ONLY, 1);
        f.count = f.batch.requests.capacity = 1;
        void* alias[] = {f.db, f.hbm->sq, f.requests, &f.link, f.results};
        if (kind < 4)
            f.batch.results = static_cast<IoStatus*>(alias[kind]);
        else
            f.batch.requests.count = static_cast<uint32_t*>(alias[kind - 4]);
        cpu::read_submit(f.batch);
        cpu::read_wait(f.batch);
        assert(f.link.fault == Fault::InvalidLink && f.link.remaining == 1);
        f.check(IoCode::Success, 0); // Stale status intentionally untouched on descriptor failure.
        assert(!std::memcmp(&f.link.grant, &f.grant, sizeof(f.grant)));
        assert(f.requests[0].block_id == 2047 && f.requests[0].address == f.app.data());
        const nvme::Command zero{};
        assert(!std::memcmp(f.hbm->sq, &zero, sizeof(zero)));
    }
}

void read_one() {
    for (int kind = 0; kind < 4; ++kind) {
        Fixture f(MFH_READ_ONLY, 1, 4);
        f.count = 1;
        cpu::read_submit(f.batch);
        assert(f.db[sq_db] == 1 && !f.db[cq_db] && !f.link.remaining);
        const auto& cmd = f.hbm->sq[0];
        assert(cmd.opcode == 2 && cmd.slba == MF_WINDOW_LBA + 2047 * 8 && cmd.prp1 == dma_base + page);
        std::memset(f.hbm->slots[0], 0xcc, page);
        if (kind != 2)
            f.complete(0, 1, cmd.cid, kind == 1 ? 1 : 2, kind == 3 ? 0x81 : 0);
        cpu::read_wait(f.batch);
        assert(!f.link.pending.active && !f.link.remaining);
        if (!kind || kind == 3) {
            assert(f.link.fault == Fault::None && f.db[cq_db] == 1);
            assert(f.results[0].code == (kind ? IoCode::NvmeError : IoCode::Success));
            assert(f.results[0].nvme_sc == (kind ? 0x81 : 0));
        } else {
            assert(f.link.fault == (kind == 1 ? Fault::InvalidCompletion : Fault::Timeout));
            assert(f.results[0].code == IoCode::TransportError && !f.db[cq_db]);
        }
        assert(std::all_of(f.app.begin(), f.app.begin() + page,
                           [kind](auto v) { return v == (kind ? 0 : 0xcc); }));
    }
}

void reversed_error() {
    Fixture f(MFH_READ_ONLY, 2, 4);
    f.count = 2;
    cpu::read_submit(f.batch);
    std::memset(f.hbm->slots[0], 0x32, page);
    std::memset(f.hbm->slots[1], 0x65, page);
    // The first CQE fails the second request. Never copy that slot.
    f.complete(0, 2, 1, 2, 0x81);
    f.complete(1, 2, 0);
    cpu::read_wait(f.batch);
    assert(f.link.fault == Fault::None && f.db[cq_db] == 2);
    assert(f.results[0].code == IoCode::Success && !f.results[0].nvme_sc);
    assert(f.results[1].code == IoCode::NvmeError && f.results[1].nvme_sc == 0x81);
    assert(std::all_of(f.app.begin(), f.app.begin() + page, [](auto x) { return x == 0x32; }));
    assert(std::all_of(f.app.begin() + page, f.app.end(), [](auto x) { return !x; }));
}
} // namespace

int main() {
    read_one();
    reversed_error();
    denied();
    bad_descriptors();
    for (uint32_t policy : {MFH_NORMAL, MFH_FUA, MFH_BATCH_FLUSH})
        roundtrip(policy);
    std::printf("CPU DIRECT PASS sqe_check=%d qid=2 waves=1023+1 reverse=1 policies=3\n", int(HCU_SQE_CHECK));
}
