// CPU only. The direct transport sees synthetic DMA addresses and a private
// doorbell page. Only the independent controller below may publish a CQE.
#include "mflashkv/hcu_lab.hpp"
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
    alignas(page) uint32_t hdp = 0;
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
        assert(bind_direct(link, grant, hbm.get(), db, &hdp, polls));
        assert(link.hdp == &hdp && !hdp && !link.stats.hdp_flushes);
        for (uint32_t i = 0; i < depth; ++i) {
            requests[i] = {(73 * i + 2047) % 2048, app.data() + i * page, 0};
            results[i].code = IoCode::Success; // A failed replay must remove stale successes.
        }
    }

    void check(IoCode code, uint32_t pos) const {
        for (uint32_t i = 0; i < std::min(count, depth); ++i)
            assert(results[i].code == code);
        assert(!link.pending.active);
        assert(link.stats.hdp_flushes == link.stats.sq_doorbells);
        if (!link.stats.sq_doorbells)
            assert(!hdp);
        for (uint32_t i = 0; i < page / 4; ++i)
            assert(db[i] == ((i == sq_db || i == cq_db) ? pos : sentinel));
    }

    void complete(uint32_t pos, uint32_t head, uint32_t cid, uint32_t qid = 2,
                  uint32_t sc = 0, uint32_t sct = 0) {
        const uint32_t phase = 1 ^ ((pos / depth) & 1);
        const uint64_t word = head | (uint64_t(qid) << 16) | (uint64_t(cid) << 32) |
                              (uint64_t(phase | (sc << 1) | (sct << 9)) << 48);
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
        // Consume the mock register so the next wave needs its own HDP store.
        assert(__atomic_exchange_n(&hdp, 0, __ATOMIC_ACQ_REL) == 1);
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
    assert(f.hdp == 1 && f.link.stats.hdp_flushes == 1);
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
    assert(s.hdp_flushes == 4 + flush && !f.hdp);
    assert(s.sqe_checks == (HCU_SQE_CHECK ? total : 0));
    assert(f.link.cq_phase == 1 && f.link.next_cid == total);
    // A subsequent batch must not replenish the session grant.
    f.count = 1;
    cpu::read_submit(f.batch);
    cpu::read_wait(f.batch);
    assert(f.link.fault == Fault::Denied && s.sq_doorbells == 4 + flush);
    assert(!f.hdp);
    f.check(IoCode::TransportError, flush);
}

void denied() {
    {
        Fixture f(MFH_READ_ONLY, 1);
        Link q{};
        assert(!bind_direct(q, f.grant, f.hbm.get(), f.hbm->tail, &f.hdp, 1));
        assert(!bind_direct(q, f.grant, f.hbm->guard + 1, f.db, &f.hdp, 1));
        assert(!bind_direct(q, f.grant, f.hbm.get(), f.db + 1, &f.hdp, 1));
        assert(!bind_direct(q, f.grant, f.hbm.get(), f.db, &f.hdp, 0));
        uint32_t* invalid[] = {nullptr, reinterpret_cast<uint32_t*>(uintptr_t(&f.hdp) + 1),
                               reinterpret_cast<uint32_t*>(UINTPTR_MAX - 3),
                               f.db + sq_db, reinterpret_cast<uint32_t*>(f.hbm->tail)};
        f.count = 1;
        for (auto* reg : invalid) {
            assert(!bind_direct(q, f.grant, f.hbm.get(), f.db, reg, 1));
            // Corruption after host validation must also fail on the issue path.
            f.link.hdp = reg;
            cpu::read_submit(f.batch);
            assert(f.link.fault == Fault::InvalidLink && f.link.remaining == 1);
            assert(!f.link.stats.sq_doorbells && !f.hbm->sq[0].opcode);
            f.check(IoCode::Success, 0);
            f.link.fault = Fault::None;
        }
    }
    for (int kind = 0; kind < 8; ++kind) {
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
        if (kind == 7)
            f.requests[limit].address = reinterpret_cast<uint8_t*>(&f.hdp);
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
    for (int kind = 0; kind < 12; ++kind) {
        Fixture f(MFH_READ_ONLY, 1);
        f.count = f.batch.requests.capacity = 1;
        void* alias[] = {f.db, f.hbm->sq, f.requests, &f.link, &f.hdp, f.results};
        if (kind < 5)
            f.batch.results = static_cast<IoStatus*>(alias[kind]);
        else if (kind == 11)
            f.batch.requests.items = reinterpret_cast<IoRequest*>(&f.hdp);
        else
            f.batch.requests.count = static_cast<uint32_t*>(alias[kind - 5]);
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
        assert(f.hdp == 1 && f.link.stats.hdp_flushes == 1);
        f.hdp = 0;
        const auto& cmd = f.hbm->sq[0];
        assert(cmd.opcode == 2 && cmd.slba == MF_WINDOW_LBA + 2047 * 8 && cmd.prp1 == dma_base + page);
        std::memset(f.hbm->slots[0], 0xcc, page);
        if (kind != 2)
            f.complete(0, 1, cmd.cid, kind == 1 ? 1 : 2, kind == 3 ? 0x81 : 0);
        cpu::read_wait(f.batch);
        assert(!f.link.pending.active && !f.link.remaining);
        assert(!f.hdp && f.link.stats.hdp_flushes == 1); // CQ doorbell never flushes HDP.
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

// Replay the two observed CQ[5] values. A successful status with the old CID
// must never complete the current batch, even if SQ[5] now looks correct.
void stale_flush() {
    for (uint32_t dw3 : {0x00170000u, 0x00015a5au, 0x00010005u}) {
        Fixture f(MFH_BATCH_FLUSH, 8, 4);
        f.count = 1;
        cpu::write_submit(f.batch);
        f.complete(0, 1, 0);
        f.complete(1, 2, 1);
        cpu::write_wait(f.batch);
        f.check(IoCode::Success, 2);
        cpu::read_submit(f.batch);
        f.complete(2, 3, 2);
        cpu::read_wait(f.batch);
        f.check(IoCode::Success, 3);
        f.count = 2;
        f.requests[0].block_id = 72;
        f.requests[1].block_id = 145;
        cpu::write_submit(f.batch);
        f.complete(3, 5, 3);
        f.complete(4, 5, 4);
        f.complete(5, 6, dw3 & 0xffff, 2, dw3 >> 17);
        cpu::write_wait(f.batch);
        const auto& flush = f.hbm->sq[5];
        assert(flush.opcode == 0 && flush.nsid == 1 && flush.cid == 5);
        assert(f.link.remaining == 2 && f.link.next_cid == 6 && !f.link.pending.active);
        assert(f.link.stats.hdp_flushes == 5 && f.link.stats.flushes == 2);
        if (dw3 == 0x00010005u) {
            assert(f.link.fault == Fault::None);
            f.check(IoCode::Success, 6);
        } else {
            assert(f.link.fault == Fault::InvalidCompletion);
            assert(f.db[sq_db] == 6 && f.db[cq_db] == 5 && f.link.cq_head == 5);
            assert(f.results[0].code == IoCode::TransportError && f.results[1].code == IoCode::TransportError);
        }
    }
}

// A second write already queued on the same stream must not publish anything.
// Leave enough budget even for a one-page BatchFlush, and seed a stale success.
void rejected_replay(Fixture& f, Fault why) {
    const auto before = f.link;
    assert(before.fault == why && !before.pending.active && before.remaining == 2);
    f.count = 1;
    f.results[0] = {IoCode::Success};
    f.hdp = 0;
    cpu::write_submit(f.batch);
    cpu::write_wait(f.batch);
    const auto& q = f.link;
    assert(q.fault == why && !q.pending.active && q.remaining == before.remaining);
    assert(f.results[0].code == IoCode::TransportError && !f.hdp);
    assert(q.sq_tail == before.sq_tail && q.cq_head == before.cq_head);
    assert(f.db[sq_db] == q.sq_tail && f.db[cq_db] == q.cq_head);
    assert(q.next_cid == before.next_cid && q.cq_phase == before.cq_phase);
    assert(q.stats.writes == before.stats.writes && q.stats.flushes == before.stats.flushes);
    assert(q.stats.sq_doorbells == before.stats.sq_doorbells &&
           q.stats.cq_doorbells == before.stats.cq_doorbells &&
           q.stats.hdp_flushes == before.stats.hdp_flushes);
}

void write_sqhd(uint32_t policy) {
    // Start one entry before the ring wraps. CID 0 is slot 1 after the
    // 65534 -> 0 wrap. Its SQHD must show at least two and at most three
    // consumed commands. All four tested SQHD values are inside the ring.
    constexpr uint32_t start = depth - 1;
    const uint32_t flush = policy == MFH_BATCH_FLUSH;
    for (uint32_t fetched : {0u, 1u, 2u, 4u}) {
        Fixture f(policy, 3 + flush + 2, 4);
        f.count = 3;
        f.link.sq_tail = f.link.cq_head = f.db[sq_db] = f.db[cq_db] = start;
        f.link.next_cid = 65534;
        cpu::write_submit(f.batch);
        assert(f.db[sq_db] == 2 && f.db[cq_db] == start);
        f.complete(start, (start + fetched) % depth, 0);
        f.complete(start + 1, 1, 65534); // Repeated SQHD is legal.
        f.complete(start + 2, 2, 1);
        if (flush)
            f.complete(start + 3, 3, 2);
        cpu::write_wait(f.batch);
        if (fetched == 2) {
            assert(f.link.fault == Fault::None && !f.link.cq_phase && f.link.stats.flushes == flush);
            f.check(IoCode::Success, 2 + flush);
        } else {
            assert(f.link.stats.writes == 3 && !f.link.stats.flushes);
            assert(f.db[sq_db] == 2 && f.db[cq_db] == start && !f.link.stats.cq_doorbells);
            for (uint32_t i = 0; i < f.count; ++i)
                assert(f.results[i].code == IoCode::TransportError);
            rejected_replay(f, Fault::InvalidCompletion);
        }
    }
}

void write_error(uint32_t policy) {
    const bool batch_flush = policy == MFH_BATCH_FLUSH;
    for (bool second_wave : {false, true}) {
        Fixture f(policy, depth + unsigned(batch_flush) + 2, 4);
        cpu::write_submit(f.batch);
        assert(f.db[sq_db] == limit && f.results[limit].code == IoCode::NotCompleted);
        // An SC-only failure in the first wave must prevent the second.
        // An SCT-only failure in the second must invalidate prior BatchFlush successes.
        const uint32_t failed = second_wave ? limit : 700;
        for (uint32_t j = 0; j < limit; ++j) {
            const uint32_t slot = limit - 1 - j;
            f.complete(j, limit, slot, 2, slot == failed ? 0x81 : 0);
        }
        if (second_wave)
            f.complete(limit, 0, limit, 2, 0, 2);
        cpu::write_wait(f.batch);
        const uint32_t issued = limit + unsigned(second_wave);
        const auto& q = f.link;
        assert(q.stats.writes == issued && !q.stats.flushes && q.next_cid == issued);
        assert(q.stats.sq_doorbells == 1u + second_wave && q.stats.cq_doorbells == q.stats.sq_doorbells);
        assert(q.stats.hdp_flushes == q.stats.sq_doorbells);
        assert(q.cq_head == issued % depth && q.sq_tail == q.cq_head && q.cq_phase == !second_wave);
        for (uint32_t i = 0; i < depth; ++i) {
            const auto& r = f.results[i];
            if (i == failed) {
                assert(r.code == IoCode::NvmeError && r.nvme_sc == (second_wave ? 0 : 0x81));
                assert(r.nvme_sct == (second_wave ? 2 : 0));
            } else if (i >= issued) {
                assert(r.code == IoCode::NotCompleted);
            } else {
                assert(r.code == (batch_flush ? IoCode::TransportError : IoCode::Success));
            }
        }
        rejected_replay(f, Fault::WriteError);
    }
}

void flush_error() {
    for (Fault why : {Fault::WriteError, Fault::InvalidCompletion, Fault::Timeout}) {
        Fixture f(MFH_BATCH_FLUSH, 5, 4);
        f.count = 2;
        cpu::write_submit(f.batch);
        f.complete(0, 2, 1);
        f.complete(1, 2, 0);
        if (why == Fault::WriteError)
            f.complete(2, 3, 2, 2, 0x80, 2);
        else if (why == Fault::InvalidCompletion)
            f.complete(2, 2, 2); // Correct CID, but SQHD did not consume the Flush.
        cpu::write_wait(f.batch);
        const bool consumed = why == Fault::WriteError;
        const auto& q = f.link;
        assert(q.stats.writes == 2 && q.stats.flushes == 1 && q.next_cid == 3);
        assert(q.stats.sq_doorbells == 2 && q.stats.hdp_flushes == 2 &&
               q.stats.cq_doorbells == 1u + consumed);
        assert(q.sq_tail == 3 && q.cq_head == 2u + consumed);
        for (uint32_t i = 0; i < f.count; ++i) {
            const auto& r = f.results[i];
            assert(r.code == (consumed ? IoCode::NvmeError : IoCode::TransportError));
            assert(r.nvme_sc == (consumed ? 0x80 : 0) && r.nvme_sct == (consumed ? 2 : 0));
        }
        rejected_replay(f, why);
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
    stale_flush();
    flush_error();
    reversed_error();
    denied();
    bad_descriptors();
    for (uint32_t policy : {MFH_NORMAL, MFH_FUA, MFH_BATCH_FLUSH}) {
        roundtrip(policy);
        write_sqhd(policy);
        write_error(policy);
    }
    std::printf("CPU DIRECT PASS sqe_check=%d qid=2 waves=1023+1 reverse=1 policies=3\n", int(HCU_SQE_CHECK));
}
