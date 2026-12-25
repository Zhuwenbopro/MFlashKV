// Exercise the real wave schedulers and CQ decoders against RAM rings.
#define MFLASHKV_CPU_TEST 1
#include "batch_kernels.hip"
#include <cassert>
#include <memory>

using namespace mflashkv;
namespace io = mflashkv::hcu;
constexpr uint32_t depth = io::kQueueDepth;

// Keep the HIP local-link entry points source-compatible, including parameter order.
using Context = io::IoContext;
using Link = io::IoLink;
using Stream = hipStream_t;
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

int main() {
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
