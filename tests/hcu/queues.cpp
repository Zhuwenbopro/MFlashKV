// Exercise the real wave schedulers and CQ decoders against RAM rings.
#define MFLASHKV_CPU_TEST 1
#include "batch_kernels.hip"
#include <cassert>
#include <cstring>
#include <memory>

using namespace mflashkv;
namespace io = mflashkv::hcu;
constexpr uint32_t depth = io::kQueueDepth;

// Keep the HIP local-link entry points source-compatible, including parameter order.
using Context = io::IoContext;
using Link = io::IoLink;
using Stream = hipStream_t;
using io::WritePolicy;
static_assert(std::is_same_v<decltype(io::create_context), int(const io::ContextOptions&, Context**)>);
static_assert(std::is_same_v<decltype(io::register_buffer), int(Context*, void*, size_t, io::IoBuffer*)>);
static_assert(std::is_same_v<decltype(io::unregister_buffer), int(io::IoBuffer*)>);
static_assert(std::is_same_v<decltype(io::prepare_link), int(Context*, const io::LinkOptions&, Link*, mflashkv_endpoint*)>);
static_assert(std::is_same_v<decltype(io::open_local_link), int(const io::LocalLinkOptions&, Link*)>);
static_assert(std::is_same_v<decltype(io::activate_link), int(Link*)>);
static_assert(std::is_same_v<decltype(io::query_link_state), int(const Link*, io::LinkLifecycle*)>);
static_assert(std::is_same_v<decltype(io::close_link), int(Link*)>);
static_assert(std::is_same_v<decltype(io::close_context), int(Context**)>);
static_assert(std::is_same_v<decltype(io::submit_batches), int(const IoBatch*, uint32_t, Stream, Operation)>);
static_assert(std::is_same_v<decltype(io::submit_write_batches), int(const IoBatch*, uint32_t, Stream, WritePolicy)>);
static_assert(std::is_same_v<decltype(io::finish_batches), int(const IoBatch*, uint32_t, Stream, io::ReadPolicy)>);
static_assert(std::is_same_v<decltype(io::read_windowed_batches), int(const IoBatch*, uint32_t, Stream, uint32_t)>);
static_assert(io::ContextOptions{}.nic_queue_depth == 256 && io::LocalLinkOptions{}.qid == 1);

struct Queue {
    io::DeviceLink link{};
    io::LocalStorage storage{};
    io::detail::RdmaQueue qp{};
    alignas(64) uint8_t send[64 * depth]{}, completions[64 * depth]{};
    uint32_t sqdb{}, cqdb{}, flush{}, count = 1;
    uint64_t uar{};
    uint8_t slots[depth][kBlockBytes]{}, pages[depth][kBlockBytes]{};
    IoRequest items[depth]{};
    IoStatus results[depth]{};
    IoBatch batch{&link, {items, &count, depth}, results};
    Queue(uint32_t qid, bool remote) {
        auto& r = link.remote;
        r.nvme = {0, 1, qid, 512, (depth + 16) * 8, depth, depth, 16, depth};
        link.timeout_ticks = 100;
        link.transport = remote ? io::LinkTransport::RoCE : io::LinkTransport::Local;
        link.hdp = &flush;
        link.local.storage = &storage;
        r.memory.sq.addr = uintptr_t(storage.nvme_sq_staging);
        r.memory.cq.addr = uintptr_t(storage.nvme_cq_snapshot);
        r.memory.sqdb.addr = uintptr_t(&sqdb);
        r.memory.cqdb.addr = uintptr_t(&cqdb);
        r.memory.data.addr = uintptr_t(slots);
        if (remote) {
            r.connection = &qp;
            qp.nic = {send, depth, depth - 1, 7, 7 << 8, &sqdb, &uar,
                      {completions, depth, depth - 1, 64, 0, &cqdb}};
        }
        for (uint32_t i = 0; i < depth; ++i) {
            items[i] = {i, pages[i], remote ? 17u : 0u};
            r.memory.data_dma[i] = uintptr_t(slots[i]);
            storage.nvme_cq_snapshot[i] = {0, 0, uint16_t((i+1)%depth), uint16_t(qid), uint16_t(i), 1};
        }
    }
};

void test_write_policies() {
    assert(io::submit_write_batches(nullptr, 0, nullptr, WritePolicy::BatchFlush) == 0);
    assert(io::submit_write_batches(nullptr, 1, nullptr, WritePolicy::Normal) == -EINVAL);
    auto q = std::make_unique<Queue>(2, false);
    assert(io::submit_write_batches(&q->batch, 1, nullptr, WritePolicy(9)) == -EINVAL);
    q->count = 0;
    assert(io::submit_write_batches(&q->batch, 1, nullptr, WritePolicy::BatchFlush) == 0);
    assert(io::finish_batches(&q->batch, 1, nullptr) == 0);
    const auto& stats = q->link.statistics;
    assert(!stats.nvme_submitted && !stats.sq_doorbells && !stats.cq_doorbells && !q->flush);
    q->count = 2;
    q->pages[1][101] = 91;
    auto peer = std::make_unique<Queue>(3, true);
    IoBatch both[]{q->batch, peer->batch};
    for (auto policy : {WritePolicy::Normal, WritePolicy::Fua, WritePolicy::BatchFlush}) {
        const bool fua = policy == WritePolicy::Fua;
        const unsigned first = q->sqdb;
        peer->results[0].code = IoCode::Success;
        assert(io::submit_write_batches(both, fua ? 1 : 2, nullptr, policy) == 0);
        assert(q->sqdb == first + 2 && q->slots[1][101] == 91);
        for (unsigned i = first; i < first + 2; ++i) {
            const auto& cmd = q->storage.nvme_sq_staging[i];
            assert(cmd.opcode == nvme::kWrite && cmd.control == (fua ? nvme::kForceUnitAccess : 0));
        }
        assert(io::finish_batches(both, fua ? 1 : 2, nullptr) == 0);
        const auto end = first + 2 + (policy == WritePolicy::BatchFlush);
        assert(q->sqdb == end && q->cqdb == end && stats.nvme_submitted == end);
        assert(q->results[0].code == IoCode::Success && q->results[1].code == IoCode::Success);
        if (!fua) {
            assert(peer->results[0].code == IoCode::NotCompleted && !peer->link.state.fault);
            assert(!peer->uar && !peer->link.statistics.nvme_submitted);
        }
    }
    // Old callers still get per-command FUA after an explicit BatchFlush on this same link.
    assert(io::submit_batches(&q->batch, 1, nullptr, Operation::Write) == 0);
    assert(q->storage.nvme_sq_staging[7].control == nvme::kForceUnitAccess);
    assert(io::finish_batches(&q->batch, 1, nullptr) == 0);
    assert(q->cqdb == 9 && stats.nvme_submitted == 9 && stats.batches == 4);
    assert(io::submit_write_batches(&peer->batch, 1, nullptr, WritePolicy::Fua) == 0);
    assert(peer->uar && peer->storage.nvme_sq_staging[0].control == nvme::kForceUnitAccess);
    assert(io::finish_batches(&peer->batch, 1, nullptr) == 0);
    assert(peer->results[0].code == IoCode::Success && peer->link.statistics.nvme_submitted == 1);
}

void test_flush_wrap(bool grouped) {
    // Two data waves, then one namespace Flush. The Flush reuses SQ and CQ position 0.
    auto q = std::make_unique<Queue>(3, false);
    auto* sq = q->storage.nvme_sq_staging;
    auto* cq = q->storage.nvme_cq_snapshot;
    q->count = depth;
    q->pages[0][71] = 15;
    q->pages[depth - 2][92] = 37;
    q->pages[depth - 1][71] = 23;
    q->link.remote.nvme.nsid = 17;
    q->link.state.nvme.next_cid = 65536 - depth;
    for (unsigned i = 0; i < depth; ++i)
        cq[i].cid = uint16_t((65536 - depth + i) % 65535u);
    unsigned hdp = 0, sqs = 0, cqs = 0;
    on_store = [&](uint32_t* reg, uint32_t value) {
        if (reg == &q->flush) ++hdp;
        if (reg == &q->cqdb) ++cqs;
        if (reg != &q->sqdb) return;
        assert(cqs == sqs && hdp == sqs + 1);
        if (++sqs == 3) {
            assert(value == 1 && q->cqdb == 0);
            nvme::Command expected{};
            expected.opcode = nvme::kFlush;
            expected.nsid = 17;
            expected.cid = 1;
            assert(std::memcmp(&sq[0], &expected, sizeof(expected)) == 0);
            cq[0] = {0, 0, 1, 3, 1, 0};
        }
    };
    const auto submit = grouped ? io::submit_grouped_writes : io::submit_write_batches;
    assert(submit(&q->batch, 1, nullptr, WritePolicy::BatchFlush) == 0);
    assert(q->slots[0][71] == 15 && q->slots[depth - 2][92] == 37);
    assert(q->sqdb == depth - 1 && sqs == 1 && !cqs);
    assert(sq[0].opcode == nvme::kWrite && !sq[0].control);
    if (grouped)
        assert(io::finish_grouped_writes(&q->batch, 1, nullptr) == 0);
    else
        assert(io::finish_batches(&q->batch, 1, nullptr, io::ReadPolicy::Pipelined) == 0);
    assert(q->slots[0][71] == 23);
    on_store = {};
    assert(sqs == 3 && cqs == 3 && hdp == 3);
    assert(sq[depth - 1].opcode == nvme::kWrite && !sq[depth - 1].cid && !sq[depth - 1].control);
    const auto& s = q->link.statistics;
    const auto& cursor = q->link.state.nvme;
    assert(s.nvme_submitted == depth + 1 && s.sq_doorbells == 3 && s.cq_doorbells == 3 && s.batches == 2);
    assert(cursor.next_cid == 2 && !cursor.cq_phase && cursor.sq_tail == 1 && cursor.cq_head == 1);
    assert(!q->link.state.fault && !q->link.state.submit.count && !s.failures && !s.data_reads);
    for (auto& item : q->results) assert(item.code == IoCode::Success);

    q->count = 1;
    cq[1] = {0, 0, 2, 3, 2, 0};
    q->slots[0][0] = 77;
    assert(io::submit_batches(&q->batch, 1, nullptr, Operation::Read) == 0);
    assert(io::finish_batches(&q->batch, 1, nullptr) == 0);
    assert(sq[1].opcode == nvme::kRead && !sq[1].control && sq[1].cid == 2);
    assert(q->pages[0][0] == 77 && s.data_reads == 1 && s.nvme_submitted == depth + 2);
}

void test_grouped_policies() {
    for (auto policy : {WritePolicy::Normal, WritePolicy::Fua, WritePolicy::BatchFlush}) {
        auto q = std::make_unique<Queue>(2, false);
        auto peer = std::make_unique<Queue>(3, true);
        IoBatch pair[]{q->batch, peer->batch};
        q->pages[0][3] = 42;
        peer->results[0].code = IoCode::Success;
        assert(io::submit_grouped_writes(pair, 2, nullptr, policy) == 0);
        assert(q->slots[0][3] == 42 && q->sqdb == 1);
        assert(q->storage.nvme_sq_staging[0].control ==
               (policy == WritePolicy::Fua ? nvme::kForceUnitAccess : 0));
        assert(io::finish_grouped_writes(pair, 2, nullptr) == 0);
        assert(q->results[0].code == IoCode::Success && q->cqdb == (policy == WritePolicy::BatchFlush ? 2u : 1u));
        assert(!peer->uar && !peer->link.statistics.nvme_submitted && !peer->link.state.fault);
        assert(peer->results[0].code == IoCode::NotCompleted);
    }
}

void test_flush_errors(bool grouped) {
    const auto submit = grouped ? io::submit_grouped_writes : io::submit_write_batches;
    auto finish = [grouped](const IoBatch* b) {
        return grouped ? io::finish_grouped_writes(b, 1, nullptr) : io::finish_batches(b, 1, nullptr);
    };
    // A rejected or failed data wave must never be followed by a Flush.
    for (bool rejected : {false, true}) {
        auto q = std::make_unique<Queue>(2, false);
        q->count = depth;
        if (rejected) q->items[depth - 1].block_id = depth;
        else q->storage.nvme_cq_snapshot[1].status = 1 | (2 << 9) | (4 << 1);
        assert(submit(&q->batch, 1, nullptr, WritePolicy::BatchFlush) == 0);
        assert(finish(&q->batch) == 0);
        const auto& s = q->link.statistics;
        assert(s.nvme_submitted == depth - 1 && s.sq_doorbells == 1 && s.cq_doorbells == 1);
        assert(q->link.state.fault == !rejected && s.failures == !rejected);
        for (unsigned i = 0; i < depth - 1; ++i) {
            const auto& r = q->results[i];
            if (i == 1 && !rejected) assert(r.code == IoCode::NvmeError && r.nvme_sct == 2 && r.nvme_sc == 4);
            else assert(r.code == IoCode::TransportError);
        }
        assert(q->results[depth - 1].code == IoCode::NotCompleted);
    }

    // Even after all data CQEs succeed, a failed Flush invalidates the entire batch.
    enum Fault { Status, StatusTypeOnly, BadCid, BadHead, Timeout };
    for (auto fault : {Status, StatusTypeOnly, BadCid, BadHead, Timeout}) {
        auto q = std::make_unique<Queue>(1, false);
        q->count = 3;
        auto& cqe = q->storage.nvme_cq_snapshot[3];
        const bool nvme_error = fault == Status || fault == StatusTypeOnly;
        const unsigned sc = fault == Status ? 4 : 0;
        if (nvme_error) cqe.status = 1 | (2 << 9) | (sc << 1);
        if (fault == BadCid) cqe.cid = 2;
        if (fault == BadHead) cqe.sq_head = 3; // in range but predates the Flush
        if (fault == Timeout) cqe.status = 0;
        assert(submit(&q->batch, 1, nullptr, WritePolicy::BatchFlush) == 0);
        if (fault == Timeout) tick_step = 1;
        assert(finish(&q->batch) == 0);
        tick_step = 0;
        const auto& s = q->link.statistics;
        assert(q->link.state.fault && s.failures == 1 && !q->link.state.submit.count);
        assert(s.nvme_submitted == 4 && s.sq_doorbells == 2 && s.batches == 1);
        for (unsigned i = 0; i < q->count; ++i) {
            const auto& r = q->results[i];
            if (nvme_error) assert(r.code == IoCode::NvmeError && r.nvme_sct == 2 && r.nvme_sc == sc);
            else assert(r.code == IoCode::TransportError);
        }
        assert(io::submit_batches(&q->batch, 1, nullptr, Operation::Write) == 0);
        assert(io::finish_batches(&q->batch, 1, nullptr) == 0);
        assert(s.nvme_submitted == 4 && s.failures == 1 && q->results[0].code == IoCode::TransportError);
    }
}

int main() {
    test_write_policies();
    assert(io::submit_grouped_writes(nullptr, 0, nullptr, WritePolicy::BatchFlush) == 0);
    assert(io::submit_grouped_writes(nullptr, 1, nullptr, WritePolicy::Normal) == -EINVAL);
    IoBatch invalid{};
    assert(io::submit_grouped_writes(&invalid, 1, nullptr, WritePolicy(9)) == -EINVAL);
    assert(io::finish_grouped_writes(nullptr, 0, nullptr) == 0);
    assert(io::finish_grouped_writes(nullptr, 1, nullptr) == -EINVAL);
    test_flush_wrap(false);
    test_flush_wrap(true);
    test_grouped_policies();
    test_flush_errors(false);
    test_flush_errors(true);
    std::puts("PASS write policies, BatchFlush order, wrap, rejection, errors and timeout");
    assert(io::submit_batches(nullptr, 0, nullptr, Operation::Read) == 0);
    assert(io::finish_batches(nullptr, 0, nullptr) == 0);
    assert(io::submit_batches(nullptr, 1, nullptr, Operation::Read) == -EINVAL);
    assert(io::finish_batches(nullptr, 1, nullptr) == -EINVAL);
    IoBatch empty{};
    assert(io::submit_batches(&empty, 1, nullptr, Operation(9)) == -EINVAL);
    assert(io::finish_batches(&empty, 1, nullptr, io::ReadPolicy(9)) == -EINVAL);
    static_assert(io::valid_queue_depth(256));
    static_assert(!io::valid_queue_depth(128));
    {
        // Slots 1 and 0 retire out of order. Each is immediately refilled
        // with a new generation. Rejoin the ordinary API at the next CID.
        auto w = std::make_unique<Queue>(2, false);
        w->link.remote.memory.buffer_kind = MFLASHKV_BUFFER_HBM;
        auto* cq = w->storage.nvme_cq_snapshot;
        w->count = 4;
        cq[0].cid = 1;
        cq[1].cid = 0;
        cq[2].cid = depth;
        cq[3].cid = depth + 1;
        w->slots[0][1] = 42;
        w->slots[1][1] = 77;
        assert(io::read_windowed_batches(&w->batch, 1, nullptr, 2) == 0);
        assert(w->link.statistics.data_reads == 4 && w->link.statistics.sq_doorbells == 2);
        assert(w->pages[2][1] == 77 && w->pages[3][1] == 42 && !w->link.state.fault);
        w->count = 1;
        assert(io::submit_batches(&w->batch, 1, nullptr, Operation::Read) == 0);
        assert(io::finish_batches(&w->batch, 1, nullptr) == 0);
        assert(w->link.state.nvme.cq_head == 5 && w->link.state.nvme.next_cid == 5);
        assert(w->results[0].code == IoCode::Success && !w->link.state.fault);
    }
    {
        auto left = std::make_unique<Queue>(1, false);
        auto right = std::make_unique<Queue>(2, false);
        IoBatch pair[]{left->batch, right->batch};
        left->slots[0][7] = 41;
        right->slots[0][7] = 42;
        assert(io::submit_batches(pair, 2, nullptr, Operation::Read) == 0);
        assert(left->sqdb == 1 && right->sqdb == 1);
        assert(io::finish_batches(pair, 2, nullptr) == 0);
        assert(left->pages[0][7] == 41 && right->pages[0][7] == 42);
        left->storage.nvme_cq_snapshot[1].sq_id = 2; // another link's CQE
        assert(io::submit_batches(pair, 2, nullptr, Operation::Read) == 0);
        assert(io::finish_batches(pair, 2, nullptr, io::ReadPolicy::Pipelined) == 0);
        assert(left->results[0].code == IoCode::TransportError && left->link.state.fault);
        assert(right->results[0].code == IoCode::Success && !right->link.state.fault);
    }
    auto a = std::make_unique<Queue>(1, false);
    auto b = std::make_unique<Queue>(2, true);
    IoBatch both[]{a->batch, b->batch};
    a->count = depth;
    a->items[depth-1].block_id = depth; // invalid second wave
    a->slots[0][13] = 42;
    b->count = 2;
    assert(io::submit_batches(both, 2, nullptr, Operation::Read) == 0);
    assert(a->sqdb == depth-1 && a->flush == 1 && b->uar != 0);
    assert(b->storage.nvme_sq_staging[1].slba == (16 + 1) * 8);
    assert(a->results[0].code == IoCode::Pending && b->results[1].code == IoCode::Pending);
    b->completions[63] = 0xd0; // injected mlx5 request error
    assert(io::finish_batches(both, 2, nullptr) == 0);
    assert(a->pages[0][13] == 42 && a->cqdb == depth-1 && !a->link.state.fault);
    for (unsigned i = 0; i < depth-1; ++i) assert(a->results[i].code == IoCode::Success);
    assert(a->results[depth-1].code == IoCode::NotCompleted);
    assert(b->results[0].code == IoCode::TransportError && b->results[1].code == IoCode::TransportError);
    assert(b->link.state.fault && b->link.statistics.failures == 1);

    a->count = 1;
    a->pages[0][0] = 99;
    assert(io::submit_batches(both, 1, nullptr, Operation::Write) == 0);
    assert(a->slots[0][0] == 99 && a->sqdb == 0);
    assert(a->storage.nvme_sq_staging[depth-1].control == nvme::kForceUnitAccess);
    assert(io::finish_batches(both, 1, nullptr, io::ReadPolicy::Pipelined) == 0);
    assert(a->results[0].code == IoCode::Success && a->link.state.nvme.cq_phase == 0);
    a->count = depth + 1;
    assert(io::submit_batches(both, 1, nullptr, Operation::Read) == 0);
    assert(io::finish_batches(both, 1, nullptr) == 0);
    for (auto& s : a->results) assert(s.code == IoCode::NotCompleted);
    assert(!a->link.state.fault && a->sqdb == 0);

    auto c = std::make_unique<Queue>(3, true);
    c->count = 2;
    c->storage.nvme_cq_snapshot[1].status = 1 | (2 << 9) | (4 << 1);
    assert(io::submit_batches(&c->batch, 1, nullptr, Operation::Read) == 0);
    assert(io::finish_batches(&c->batch, 1, nullptr, io::ReadPolicy::Pipelined) == 0);
    assert(c->results[0].code == IoCode::Success && c->results[1].code == IoCode::NvmeError);
    assert(c->results[1].nvme_sct == 2 && c->results[1].nvme_sc == 4 && !c->link.state.fault);
    assert(io::submit_batches(&c->batch, 1, nullptr, Operation::Read) == 0);
    ticks += 101;
    assert(io::finish_batches(&c->batch, 1, nullptr) == 0);
    assert(c->link.state.fault && c->results[0].code == IoCode::TransportError);
    std::puts("PASS batch API, two local QIDs, mixed links, isolation, wave rejection, FUA, wrap, NVMe status, deadline");
}
