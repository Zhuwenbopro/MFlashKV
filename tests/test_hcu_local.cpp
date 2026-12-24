// CPU-only conformance tests. All queue, staging and media addresses are process memory.
#include "mflashkv/hcu_lab.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::hcu;

namespace {
constexpr uint32_t depth = 1024, limit = depth - 1, page = 4096;
constexpr uint8_t poison = 0xa5;
static_assert(kDepth == depth && kMaxWave == limit && kBlockBytes == page);
static_assert(Link{}.policy == WritePolicy::Normal);

struct Fixture {
    std::unique_ptr<Storage> q = std::make_unique<Storage>();
    Link link{};
    uint32_t count;
    std::vector<uint8_t> media, app;
    std::vector<IoRequest> items;
    std::vector<IoStatus> results;
    IoBatch batch;

    explicit Fixture(uint32_t n)
        : count(n), media((n + 1) * page), app(n * (page + 1) + 2, poison), items(n), results(n + 1),
          batch{&link, {items.data(), &count, n}, results.data()} {
        link.storage = q.get();
        link.media = media.data();
        link.block_count = n + 1;
        link.poll_limit = 4;
        link.next_cid = 65534;
        results[n].code = IoCode::Success; // Outside the caller's capacity.
        for (uint32_t i = 0; i < n; ++i)
            items[i] = {n - i, app.data() + 1 + i * (page + 1), 0};
    }

    void check_codes(uint32_t begin, uint32_t end, IoCode code) const {
        for (uint32_t i = begin; i < end; ++i)
            assert(results[i].code == code);
        assert(results.back().code == IoCode::Success);
    }
};

void roundtrip(uint32_t n, WritePolicy policy, bool reverse) {
    Fixture f(n);
    auto& link = f.link;
    auto& stats = link.stats;
    link.policy = policy;
    link.reverse = reverse;
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < page; ++j)
            f.items[i].address[j] = uint8_t(31 * j + (j & 1 ? i : i >> 8));
    const auto original = f.app;
    const uint32_t first = std::min(n, limit), waves = (n + limit - 1) / limit;
    const uint32_t flush = n && policy == WritePolicy::BatchFlush;

    cpu::write_submit(f.batch);
    f.check_codes(0, first, IoCode::Pending);
    f.check_codes(first, n, IoCode::NotCompleted);
    assert(stats.sq_doorbells == (n != 0) && !stats.cq_doorbells && !stats.flushes);
    assert(link.sq_tail == first && link.cq_head == 0);
    assert(f.q->sq_db == first && !f.q->cq_db);
    for (uint32_t i = 0; i < first; ++i) {
        const auto& cmd = f.q->sq[i];
        assert(cmd.opcode == 1 && cmd.nsid == 1 && cmd.nlb == 7 && cmd.slba == 8 * (n - i));
        assert(cmd.cid == (65534 + i) % 65535);
        assert(cmd.prp1 == (i + 1) * page && !cmd.prp2);
        assert(cmd.control == (policy == WritePolicy::Fua ? 0x4000 : 0));
        const uint32_t slot = reverse ? first - i - 1 : i;
        assert(f.q->cq[i].cid == (65534 + slot) % 65535);
    }
    cpu::write_wait(f.batch);
    f.check_codes(0, n, IoCode::Success);
    assert(link.fault == Fault::None && stats.writes == n && stats.flushes == flush);
    assert(stats.sq_doorbells == waves + flush && stats.cq_doorbells == waves + flush);
    if (flush) {
        const auto& cmd = f.q->sq[n % depth];
        assert(!cmd.opcode && cmd.nsid == 1 && cmd.cid == (65534 + n) % 65535);
        assert(!cmd.control && !cmd.nlb && !cmd.slba && !cmd.prp1 && !cmd.prp2);
    }
    assert(f.app == original);
    assert(std::all_of(f.media.begin(), f.media.begin() + page, [](auto v) { return !v; }));
    for (uint32_t i = 0; i < n; ++i)
        assert(!std::memcmp(f.items[i].address, f.media.data() + (n - i) * page, page));

    // Stale write slots cannot stand in for an actual transfer from the simulated media.
    std::memset(f.q->slots, 0x66, sizeof(f.q->slots));
    std::fill(f.app.begin(), f.app.end(), poison);
    cpu::read_submit(f.batch);
    f.check_codes(0, first, IoCode::Pending);
    f.check_codes(first, n, IoCode::NotCompleted);
    assert(std::all_of(f.app.begin(), f.app.end(), [](auto v) { return v == poison; }));
    cpu::read_wait(f.batch);
    f.check_codes(0, n, IoCode::Success);
    assert(link.fault == Fault::None && f.app == original); // Includes guards around unaligned pages.
    const uint32_t commands = 2 * n + flush, bells = 2 * waves + flush;
    assert(stats.reads == n && stats.writes == n && stats.flushes == flush);
    assert(stats.sq_doorbells == bells && stats.cq_doorbells == bells);
    assert(stats.sqe_checks == (HCU_SQE_CHECK ? commands : 0));
    assert(link.sq_tail == commands % depth && link.cq_head == commands % depth);
    assert(f.q->sq_db == link.sq_tail && f.q->cq_db == link.cq_head && !link.pending.active);
    assert(link.cq_phase == (1u ^ ((commands / depth) & 1)));
    assert(link.next_cid == (65534 + commands) % 65535);
}

// Keep the same queue, requests and result buffers across changing device counts.
// Drive an entire CID cycle so the wrap is tested without a high initial seed.
void reuse_link() {
    Fixture f(1025);
    f.link.next_cid = 0;
    f.link.sq_tail = f.link.cq_head = 997;
    uint32_t total = 0, waves = 0;
    for (uint32_t round = 0; round < 18; ++round) {
        for (uint32_t n : {1025u, 0u, 1023u, 973u, 1024u}) {
            f.count = n;
            f.link.reverse = (round & 1) != 0;
            for (uint32_t i = 0; i < n; ++i) {
                f.items[i].block_id = (i * 7 + round) % 1025;
                auto* block = f.media.data() + f.items[i].block_id * page;
                block[0] = uint8_t(i ^ round);
                block[page - 1] = uint8_t(i / 256 + round);
            }
            cpu::read_submit(f.batch);
            cpu::read_wait(f.batch);
            f.check_codes(0, n, IoCode::Success);
            for (uint32_t i = 0; i < n; ++i) {
                assert(f.items[i].address[0] == uint8_t(i ^ round));
                assert(f.items[i].address[page - 1] == uint8_t(i / 256 + round));
            }
            total += n;
            waves += (n + limit - 1) / limit;
            assert(!f.link.pending.active && f.link.fault == Fault::None);
            assert(f.link.next_cid == total % 65535 && f.link.cq_head == (997 + total) % depth);
            assert(f.link.cq_phase == (1u ^ ((997 + total) / depth & 1u)));
            assert(f.link.stats.sq_doorbells == waves && f.link.stats.cq_doorbells == waves);
        }
    }
    assert(total > 65535);
}

void rejected_requests() {
    for (unsigned kind = 0; kind < 4; ++kind) {
        Fixture f(2);
        f.results[0].code = f.results[1].code = IoCode::Success;
        if (kind == 0)
            ++f.count;
        else if (kind == 1)
            f.items[1].address = nullptr;
        else if (kind == 2)
            f.items[1].lkey = 1;
        else
            f.items[1].block_id = f.link.block_count;
        cpu::write_submit(f.batch);
        cpu::write_wait(f.batch);
        f.check_codes(0, 2, IoCode::NotCompleted);
        assert(!f.link.stats.sq_doorbells && !f.link.stats.cq_doorbells);
    }
    // A rejected second wave must not lose earlier successes or submit its valid prefix.
    Fixture f(limit + 2);
    f.items.back().block_id = f.link.block_count;
    cpu::read_submit(f.batch);
    cpu::read_wait(f.batch);
    f.check_codes(0, limit, IoCode::Success);
    f.check_codes(limit, f.count, IoCode::NotCompleted);
    assert(f.link.stats.sq_doorbells == 1 && f.link.stats.cq_doorbells == 1);
}

void completion_error() {
    Fixture f(limit + 1);
    f.link.reverse = true;
    cpu::read_submit(f.batch);
    f.q->cq[0].status |= (2u << 9) | (0x81u << 1);
    cpu::read_wait(f.batch);
    assert(f.link.fault == Fault::None && f.link.stats.cq_doorbells == 1 && f.link.stats.sq_doorbells == 1);
    f.check_codes(0, limit - 1, IoCode::Success);
    const auto& failed = f.results[limit - 1];
    assert(failed.code == IoCode::NvmeError && failed.nvme_sct == 2 && failed.nvme_sc == 0x81);
    f.check_codes(limit, f.count, IoCode::NotCompleted);
    for (uint32_t i = 0; i < f.count; ++i)
        for (uint32_t j = 0; j < page; ++j)
            assert(f.items[i].address[j] == (i < limit - 1 ? 0 : poison));
}

void corrupt_completions() {
    for (unsigned kind = 0; kind < 6; ++kind) {
        Fixture f(3);
        cpu::read_submit(f.batch);
        auto& bad = f.q->cq[1];
        switch (kind) {
        case 0:
            bad.cid = f.q->cq[0].cid;
            break;
        case 1:
            bad.cid = 0xffff;
            break;
        case 2:
            bad.cid = 2; // The active CIDs are 65534, 0, 1.
            break;
        case 3:
            bad.sq_id ^= 1;
            break;
        case 4:
            bad.sq_head = depth;
            break;
        case 5:
            bad.status ^= 1; // A stale slot hides a valid later CQE until timeout.
            break;
        }
        cpu::read_wait(f.batch);
        assert(f.link.fault == (kind == 5 ? Fault::Timeout : Fault::InvalidCompletion));
        assert(!f.link.stats.cq_doorbells);
        assert(f.results[1].code == IoCode::TransportError);
        cpu::read_submit(f.batch);
        assert(f.link.stats.sq_doorbells == 1);
    }
}

void write_errors() {
    // Three links share immutable write pages. Each link has its own queue and media.
    Fixture f(1), g(depth), ok(depth);
    f.link.inject_sqe = true;
    g.link.policy = WritePolicy::BatchFlush;
    g.link.inject_flush_error = true;
    for (uint32_t i = 0; i < depth; ++i) {
        std::memset(ok.items[i].address, uint8_t(1 + i % 255), page);
        g.items[i].address = ok.items[i].address;
    }
    f.items[0].address = ok.items[0].address;
    for (auto op : {cpu::write_submit, cpu::write_wait}) {
        std::thread bad_command(op, f.batch), failed_flush(op, g.batch);
        op(ok.batch);
        bad_command.join();
        failed_flush.join();
    }
    assert(!f.link.pending.active);
    assert(!g.link.pending.active && !ok.link.pending.active);
    if (HCU_SQE_CHECK)
        assert(f.link.fault == Fault::SqeMismatch && !f.link.stats.sq_doorbells &&
               f.results[0].code == IoCode::TransportError);
    else
        assert(f.link.fault == Fault::None && f.results[0].code == IoCode::NvmeError &&
               f.link.stats.sq_doorbells == 1);
    assert(f.link.stats.cq_doorbells == f.link.stats.sq_doorbells);
    assert(std::all_of(f.media.begin(), f.media.end(), [](auto v) { return !v; }));
    if (HCU_SQE_CHECK) {
        f.link.inject_sqe = false;
        cpu::write_submit(f.batch);
        assert(f.link.fault == Fault::SqeMismatch && !f.link.pending.active && !f.link.stats.sq_doorbells);
    }
    assert(g.link.fault == Fault::None && ok.link.fault == Fault::None);
    g.check_codes(0, g.count, IoCode::NvmeError);
    assert(g.link.stats.sq_doorbells == 3 && g.link.stats.cq_doorbells == 3);
    ok.check_codes(0, ok.count, IoCode::Success);
    assert(ok.link.stats.sq_doorbells == 2 && ok.link.stats.cq_doorbells == 2);
    assert(ok.media == g.media);
    for (uint32_t i = 0; i < depth; ++i) {
        assert(g.results[i].nvme_sc == 1);
        assert(!std::memcmp(ok.media.data() + ok.items[i].block_id * page, ok.items[i].address, page));
    }
    std::puts("CPU independent links PASS bad_sqe=1 flush_errors=1024 normal_ok=1024");

    // A failed write stops later waves. Siblings must not claim Flush success.
    Fixture h(limit + 1);
    h.link.policy = WritePolicy::BatchFlush;
    cpu::write_submit(h.batch);
    h.q->cq[0].status |= 2;
    cpu::write_wait(h.batch);
    assert(h.results[0].code == IoCode::NvmeError && h.link.stats.sq_doorbells == 1);
    h.check_codes(1, h.count, IoCode::NotCompleted);
    assert(!h.link.stats.flushes);
#if HCU_SQE_CHECK
    // Arm corruption only after the first wave. finish() still needs its
    // results to revoke success if the next wave or the Flush cannot issue.
    for (uint32_t n : {limit, depth}) {
        Fixture late(n);
        late.link.policy = WritePolicy::BatchFlush;
        cpu::write_submit(late.batch);
        late.link.inject_sqe = true;
        cpu::write_wait(late.batch);
        assert(late.link.fault == Fault::SqeMismatch && !late.link.pending.active);
        assert(late.link.stats.sq_doorbells == 1 && late.link.stats.cq_doorbells == 1);
        assert(!late.link.stats.flushes);
        if (n == limit)
            late.check_codes(0, n, IoCode::TransportError);
        else {
            late.check_codes(0, limit, IoCode::NotCompleted);
            late.check_codes(limit, n, IoCode::TransportError);
        }
    }
#endif
}

void lifecycle_errors() {
    for (unsigned kind = 0; kind < 3; ++kind) {
        Fixture f(2);
        f.results[0].code = f.results[1].code = IoCode::Success;
        if (kind == 0)
            f.batch.link = nullptr;
        else if (kind == 1)
            f.link.storage = nullptr;
        else
            f.link.media = nullptr;
        cpu::read_submit(f.batch);
        cpu::read_wait(f.batch);
        f.check_codes(0, 2, IoCode::TransportError);
        assert(!f.link.stats.sq_doorbells);
        assert(kind == 0 || f.link.fault == Fault::InvalidLink);
    }
    for (unsigned kind = 0; kind < 4; ++kind) {
        Fixture f(1);
        cpu::read_submit(f.batch);
        if (kind == 0)
            cpu::read_submit(f.batch);
        else if (kind == 1)
            cpu::write_wait(f.batch);
        else {
            if (kind == 2)
                f.count = 0;
            else
                f.batch.results = nullptr;
            cpu::read_wait(f.batch);
        }
        assert(f.link.fault == Fault::Protocol && f.link.stats.sq_doorbells == 1);
        assert(!f.link.stats.cq_doorbells);
    }
}
} // namespace

int main() {
    for (uint32_t n : {0u, 1u, 1023u, 1024u, 1025u, 2047u})
        for (auto policy : {WritePolicy::Normal, WritePolicy::Fua, WritePolicy::BatchFlush})
            roundtrip(n, policy, n != 1023);
    reuse_link();
    rejected_requests();
    completion_error();
    corrupt_completions();
    write_errors();
    lifecycle_errors();
    std::printf("HCU LOCAL CPU PASS depth=1024 max_wave=1023 sqe_check=%d\n", int(HCU_SQE_CHECK));
}
