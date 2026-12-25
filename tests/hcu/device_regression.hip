// Test the production HIP kernels against two HBM-resident rings. Both
// doorbells and the HDP register are ordinary memory. No SSD or target needed.
#include "mflashkv/hcu.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>

namespace io = mflashkv::hcu;
using namespace mflashkv;
namespace {
constexpr unsigned D = 256;
static_assert(io::kQueueDepth >= D);
template <unsigned Depth> struct TestRing {
    io::DeviceLink link;
    io::LocalStorage storage;
    uint32_t sqdb, cqdb, flush, count;
    IoRequest requests[Depth];
    IoStatus results[Depth + 1]; // Last entry is a guard for the capacity test.
    alignas(4096) uint8_t pages[Depth][kBlockBytes], slots[Depth][kBlockBytes];
};
using Ring = TestRing<D>;
struct Fixture {
    Ring q[2];
    IoBatch batches[2];
};
template <unsigned Depth> struct SingleFixture {
    TestRing<Depth> ring;
    IoBatch batch;
    alignas(16) uint8_t unaligned[kBlockBytes + 1];
};

const char* test = "launch";
#define CHECK(e) do { if (!(e)) { \
    std::fprintf(stderr, "FAIL %s line %d: %s\n", test, __LINE__, #e); \
    std::exit(1); \
} } while (0)
#define HIP(e) CHECK((e) == hipSuccess)

template <unsigned Depth> void init_ring(TestRing<Depth>& a, TestRing<Depth>* p, unsigned j) {
    static_assert(Depth <= io::kQueueDepth);
    auto& link = a.link;
    auto& m = link.remote.memory;
    link.transport = io::LinkTransport::Local;
    link.hdp = &p->flush;
    link.local.storage = &p->storage;
    link.timeout_ticks = 25000000;
    link.remote.nvme = {0, 1, j + 1, 512, Depth * 8, Depth, Depth, 0, Depth};
    m.buffer_kind = MFLASHKV_BUFFER_HBM;
    m.sq.addr = uintptr_t(p->storage.nvme_sq_staging);
    m.cq.addr = uintptr_t(p->storage.nvme_cq_snapshot);
    m.sqdb.addr = uintptr_t(&p->sqdb);
    m.cqdb.addr = uintptr_t(&p->cqdb);
    m.data.addr = uintptr_t(p->slots);
    a.count = 2;
    // Pre-populate the CQ as if an SSD had already completed these commands.
    for (unsigned i = 0; i < Depth; ++i) {
        m.data_dma[i] = uintptr_t(p->slots[i]);
        a.requests[i] = {i, p->pages[i], 0};
        a.slots[i][0] = uint8_t(10 + i + 41 * j);
        a.storage.nvme_cq_snapshot[i] = {0, 0, uint16_t((i + 1) % Depth), uint16_t(j + 1), uint16_t(i), 1};
    }
    return;
}

// First exercise 16 page groups plus one page, then fill the queue so the
// Flush wraps the doorbells. Request 16 uses an unaligned source in both cases.
void test_grouped_write() {
    constexpr unsigned depth = io::kQueueDepth;
    using Full = SingleFixture<depth>;
    Full* d = nullptr;
    test = "grouped BatchFlush copy";
    HIP(hipMalloc(reinterpret_cast<void**>(&d), sizeof(*d)));
    for (unsigned n : {17u, depth - 1}) {
        auto h = std::make_unique<Full>();
        auto& a = h->ring;
        auto* p = &d->ring;
        init_ring(a, p, 0);
        h->batch = {&p->link, {p->requests, &p->count, depth}, p->results};
        a.count = n;
        std::memset(a.slots, 0xa5, sizeof(a.slots));
        for (unsigned i = 0; i < n; ++i) {
            const unsigned src = n - 1 - i;
            for (unsigned b = 0; b < kBlockBytes; ++b)
                a.pages[src][b] = uint8_t(((b & 1) ? src >> 8 : src) ^ (b * 17 + (b >> 8)));
            a.requests[i] = {src, p->pages[src], 0};
        }
        std::memcpy(h->unaligned + 1, a.pages[a.requests[16].block_id], kBlockBytes);
        a.requests[16].address = d->unaligned + 1;
        HIP(hipMemcpy(d, h.get(), sizeof(*d), hipMemcpyHostToDevice));
        CHECK(!io::submit_grouped_writes(&d->batch, 1, nullptr, io::WritePolicy::BatchFlush));
        CHECK(!io::finish_grouped_writes(&d->batch, 1, nullptr));
        HIP(hipDeviceSynchronize());
        HIP(hipMemcpy(h.get(), d, sizeof(*d), hipMemcpyDeviceToHost));
        const auto& stats = a.link.statistics;
        CHECK(!a.link.state.fault && !a.link.state.submit.count && !stats.failures);
        CHECK(stats.batches == 1 && stats.nvme_submitted == n + 1 && !stats.data_reads);
        CHECK(stats.sq_doorbells == 2 && stats.cq_doorbells == 2);
        CHECK(a.sqdb == (n + 1) % depth && a.cqdb == a.sqdb);
        CHECK(a.link.state.nvme.cq_phase == unsigned(n + 1 < depth));
        const auto* sq = a.storage.nvme_sq_staging;
        for (unsigned i = 0; i < n; ++i) {
            CHECK(a.results[i].code == IoCode::Success);
            CHECK(sq[i].opcode == nvme::kWrite && !sq[i].control && sq[i].cid == i);
            CHECK(sq[i].prp1 == a.link.remote.memory.data_dma[i] && sq[i].slba == 8 * (n - 1 - i));
            CHECK(!std::memcmp(a.slots[i], a.pages[n - 1 - i], kBlockBytes));
        }
        CHECK(sq[n].opcode == nvme::kFlush && sq[n].cid == n && !sq[n].prp1);
        CHECK(a.results[n].code == IoCode::NotCompleted);
        for (auto byte : a.slots[n])
            CHECK(byte == 0xa5);
    }
    HIP(hipFree(d));
    std::puts("PASS grouped BatchFlush full-page staging, unaligned input, tail guard and wraparound");
}

// With 512 lanes, a full 1023-entry prefix takes two passes over the CQ.
// The seen bitmap must span both passes, including positions 0 and 512.
template <unsigned Depth> void test_full_window() {
    constexpr unsigned n = Depth - 1;
    using LargeFixture = SingleFixture<Depth>;
    LargeFixture* d = nullptr;
    test = "window 1023";
    HIP(hipMalloc(reinterpret_cast<void**>(&d), sizeof(*d)));
    for (bool duplicate : {false, true}) {
        test = duplicate ? "window duplicate CID across passes" : "window 1023 full copy";
        auto h = std::make_unique<LargeFixture>();
        auto& a = h->ring;
        auto* p = &d->ring;
        init_ring(a, p, 0);
        h->batch = {&p->link, {p->requests, &p->count, Depth}, p->results};
        a.count = n;
        a.storage.nvme_cq_snapshot[n].status = 0;
        for (unsigned s = 0; s < n; ++s)
            for (unsigned i = 0; i < kBlockBytes; ++i)
                a.slots[s][i] = uint8_t(((i & 1) ? s >> 8 : s) ^ (17 * i));
        if (duplicate)
            a.storage.nvme_cq_snapshot[512].cid = 0;
        auto run = [&] {
            HIP(hipMemcpy(d, h.get(), sizeof(*d), hipMemcpyHostToDevice));
            CHECK(!io::read_windowed_batches(&d->batch, 1, nullptr, n));
            HIP(hipDeviceSynchronize());
            HIP(hipMemcpy(h.get(), d, sizeof(*d), hipMemcpyDeviceToHost));
        };
        run();
        const auto& stats = a.link.statistics;
        CHECK(stats.nvme_submitted == n && stats.sq_doorbells == 1 && a.sqdb == n);
        CHECK(!a.link.state.submit.count && a.results[n].code == IoCode::NotCompleted);
        if (duplicate) {
            CHECK(a.link.state.fault && stats.failures == 1 && !stats.data_reads && !stats.cq_doorbells);
            for (unsigned i = 0; i < n; ++i)
                CHECK(a.results[i].code == IoCode::TransportError);
            a.storage.nvme_cq_snapshot[512].cid = 512;
            run();
            CHECK(a.link.state.fault && stats.nvme_submitted == n && stats.sq_doorbells == 1);
        } else {
            CHECK(!a.link.state.fault && !stats.failures && stats.data_reads == n);
            CHECK(stats.cq_doorbells == 1 && a.cqdb == n && a.link.state.nvme.next_cid == n);
            for (unsigned i = 0; i < n; ++i) {
                CHECK(a.results[i].code == IoCode::Success);
                CHECK(!std::memcmp(a.pages[i], a.slots[i], kBlockBytes));
            }
        }
    }
    HIP(hipFree(d));
    std::puts("PASS window 1023-page copy and duplicate CID across passes");
}
} // namespace

int main() {
    Fixture* d = nullptr;
    HIP(hipSetDevice(0));
    HIP(hipMalloc(reinterpret_cast<void**>(&d), sizeof(*d)));
    {
        io::IoLink link;
        io::LinkLifecycle state{};
        CHECK(io::query_link_state(&link, &state) == 0 && state == io::LinkLifecycle::Empty);
        CHECK(io::activate_link(&link) == -EINVAL);
        CHECK(io::close_link(&link) == 0);
        link.transport = io::LinkTransport::Local;
        link.device = &d->q[0].link;
        CHECK(io::activate_link(&link) == -EINVAL);
    }
    std::unique_ptr<Fixture> h;
    auto reset = [&](const char* name) {
        test = name;
        h = std::make_unique<Fixture>();
        for (unsigned j = 0; j < 2; ++j) {
            auto* p = &d->q[j];
            init_ring(h->q[j], p, j);
            h->batches[j] = {&p->link, {p->requests, &p->count, D}, p->results};
        }
    };
    auto upload = [&] { HIP(hipMemcpy(d, h.get(), sizeof(*d), hipMemcpyHostToDevice)); };
    auto download = [&] { HIP(hipMemcpy(h.get(), d, sizeof(*d), hipMemcpyDeviceToHost)); };
    auto execute = [&](unsigned n = 2, Operation op = Operation::Read) {
        upload();
        CHECK(!io::submit_batches(d->batches, n, nullptr, op));
        CHECK(!io::finish_batches(d->batches, n, nullptr, io::ReadPolicy::Pipelined));
        HIP(hipDeviceSynchronize());
        download();
        if (n == 2) {
            const auto& b = h->q[1];
            CHECK(!b.link.state.fault && b.sqdb == 2 && b.cqdb == 2);
            CHECK(b.results[0].code == IoCode::Success && b.results[1].code == IoCode::Success);
            if (op == Operation::Read)
                CHECK(b.pages[0][0] == 51 && b.pages[1][0] == 52);
        }
    };
    CHECK(io::submit_batches(nullptr, 1, nullptr, Operation::Read) == -EINVAL);
    CHECK(io::finish_batches(nullptr, 1, nullptr) == -EINVAL);
    CHECK(!io::submit_batches(nullptr, 0, nullptr, Operation::Read));
    CHECK(!io::finish_batches(nullptr, 0, nullptr));
    CHECK(io::submit_batches(d->batches, 1, nullptr, Operation(255)) == -EINVAL);
    CHECK(io::finish_batches(d->batches, 1, nullptr, io::ReadPolicy(255)) == -EINVAL);
    CHECK(!io::read_windowed_batches(nullptr, 0, nullptr, 1));
    CHECK(io::read_windowed_batches(nullptr, 1, nullptr, 1) == -EINVAL);
    CHECK(io::read_windowed_batches(d->batches, 1, nullptr, 0) == -EINVAL);
    CHECK(io::read_windowed_batches(d->batches, 1, nullptr, io::kMaxWaveRequests + 1) == -EINVAL);

    auto fault = [&](const char* name, auto inject, bool partial = false) {
        reset(name);
        auto& a = h->q[0];
        inject(a, a.storage.nvme_cq_snapshot);
        execute();
        CHECK(a.link.state.fault && a.link.statistics.failures == 1);
        CHECK(a.results[a.count - 1].code == IoCode::TransportError);
        if (partial)
            CHECK(a.results[0].code == IoCode::Success && a.pages[0][0] == 10);
        const auto posted = a.link.statistics.nvme_submitted;
        execute(1);
        CHECK(a.link.statistics.nvme_submitted == posted && a.results[0].code == IoCode::TransportError);
        std::printf("PASS %s, peer isolation and fault latch\n", test);
    };
    fault("wrong QID", [](Ring&, auto* cq) { cq[1].sq_id = 2; });
    fault("CID out of range", [](Ring&, auto* cq) { cq[1].cid = 3; });
    fault("duplicate CID", [](Ring&, auto* cq) { cq[1].cid = 0; });
    fault("invalid SQ head", [](Ring&, auto* cq) { cq[1].sq_head = D; });
    fault("reserved CID", [](Ring&, auto* cq) { cq[1].cid = 65535; });
    fault("duplicate across lanes", [](Ring& a, auto* cq) {
        a.count = 98;
        cq[97].cid = 1;
    });
    fault("stale phase", [](Ring& a, auto* cq) {
        cq[1].status = 0;
        a.link.timeout_ticks = 125000;
    }, true);

    auto reject = [&](const char* name, auto inject) {
        reset(name);
        auto& a = h->q[0];
        inject(a);
        for (auto& status : a.results)
            status.code = IoCode::Success;
        execute();
        CHECK(!a.link.state.fault && !a.sqdb && !a.link.statistics.nvme_submitted);
        for (unsigned i = 0; i < a.count && i < D; ++i)
            CHECK(a.results[i].code == IoCode::NotCompleted);
        CHECK(a.results[D].code == IoCode::Success);
    };
    reject("bad block", [](Ring& a) { a.requests[1].block_id = D; });
    reject("null page", [](Ring& a) { a.requests[1].address = nullptr; });
    reject("unexpected lkey", [](Ring& a) { a.requests[1].lkey = 1; });
    reject("count over capacity", [](Ring& a) { a.count = D + 1; });

    reset("out of order");
    std::swap(h->q[0].storage.nvme_cq_snapshot[0], h->q[0].storage.nvme_cq_snapshot[1]);
    execute();
    CHECK(h->q[0].pages[0][0] == 10 && h->q[0].pages[1][0] == 11 && !h->q[0].link.state.fault);
    for (auto op : {Operation::Read, Operation::Write}) {
        reset("NVMe status");
        auto& a = h->q[0];
        a.count = D;
        a.storage.nvme_cq_snapshot[1].status = 1u | (2u << 9) | (4u << 1);
        execute(2, op);
        CHECK(a.results[0].code == IoCode::Success && a.results[1].code == IoCode::NvmeError);
        CHECK(a.results[1].nvme_sct == 2 && a.results[1].nvme_sc == 4);
        CHECK(!a.link.state.fault && a.results[D - 1].code == IoCode::NotCompleted);
        CHECK(a.link.statistics.nvme_submitted == D - 1 && a.cqdb == D - 1);
        a.count = 1;
        execute(1, op);
        CHECK(a.results[0].code == IoCode::Success && !a.link.state.fault && a.cqdb == 0);
    }
    reset("invalid second wave");
    h->q[0].count = D;
    h->q[0].requests[D - 1].block_id = D;
    execute();
    CHECK(h->q[0].results[D - 2].code == IoCode::Success &&
          h->q[0].results[D - 1].code == IoCode::NotCompleted && !h->q[0].link.state.fault);
    std::puts("PASS invalid inputs, capacity guard, reordered completions, SC/SCT, skipped waves and reuse");

    for (auto policy : {io::WritePolicy::Normal, io::WritePolicy::Fua, io::WritePolicy::BatchFlush}) {
        reset("explicit write policy");
        auto& a = h->q[0];
        const bool flush = policy == io::WritePolicy::BatchFlush;
        const unsigned count = flush ? 3 : 2;
        // An error on QID 2's Flush must not affect QID 1.
        h->q[1].storage.nvme_cq_snapshot[2].status = 1 | (2 << 9) | (4 << 1);
        upload();
        CHECK(!io::submit_write_batches(d->batches, 2, nullptr, policy));
        CHECK(!io::finish_batches(d->batches, 2, nullptr));
        HIP(hipDeviceSynchronize());
        download();
        for (unsigned i = 0; i < 2; ++i) {
            const auto& cmd = a.storage.nvme_sq_staging[i];
            CHECK(cmd.opcode == nvme::kWrite && cmd.control == (policy == io::WritePolicy::Fua ? nvme::kForceUnitAccess : 0));
            CHECK(a.results[i].code == IoCode::Success);
            const auto& peer = h->q[1].results[i];
            CHECK(peer.code == (flush ? IoCode::NvmeError : IoCode::Success));
            if (flush)
                CHECK(peer.nvme_sct == 2 && peer.nvme_sc == 4);
        }
        CHECK(a.sqdb == count && a.cqdb == count && a.link.statistics.nvme_submitted == count);
        CHECK(!a.link.state.fault && !a.link.state.submit.count);
        CHECK(h->q[1].link.state.fault == unsigned(flush) && h->q[1].link.statistics.failures == unsigned(flush));
        if (flush) {
            const auto& cmd = a.storage.nvme_sq_staging[2];
            CHECK(cmd.opcode == nvme::kFlush && cmd.nsid == 1 && cmd.cid == 2 && !cmd.prp1 && !cmd.control);
        }
    }
    std::puts("PASS write policies, Flush status propagation and peer isolation");

    reset("grouped write validation before staging");
    h->q[0].count = D - 1;
    h->q[0].requests[D - 2].block_id = D;
    h->q[1].link.transport = io::LinkTransport::RoCE;
    for (auto& a : h->q) {
        std::memset(a.slots, 0xa5, sizeof(a.slots));
        for (auto& result : a.results)
            result.code = IoCode::Success;
    }
    upload();
    CHECK(!io::submit_grouped_writes(d->batches, 2, nullptr, io::WritePolicy::BatchFlush));
    CHECK(!io::finish_grouped_writes(d->batches, 2, nullptr));
    HIP(hipDeviceSynchronize());
    download();
    for (const auto& a : h->q) {
        CHECK(!a.link.state.fault && !a.link.statistics.nvme_submitted && !a.link.state.submit.count);
        CHECK(!a.sqdb && !a.cqdb && !a.flush && a.results[a.count].code == IoCode::Success);
        for (unsigned i = 0; i < a.count; ++i) {
            CHECK(a.results[i].code == IoCode::NotCompleted);
            for (auto byte : a.slots[i])
                CHECK(byte == 0xa5);
        }
    }
    std::puts("PASS grouped writes reject invalid tail and RoCE without staging or submission");

    auto window = [&](unsigned width, unsigned n = 2) {
        upload();
        CHECK(!io::read_windowed_batches(d->batches, n, nullptr, width));
        HIP(hipDeviceSynchronize());
        download();
        if (n == 2) {
            const auto& peer = h->q[1];
            CHECK(!peer.link.state.fault && !peer.link.state.submit.count);
            CHECK(peer.sqdb == 2 && peer.cqdb == 2 && peer.link.statistics.nvme_submitted == 2);
            CHECK(peer.results[0].code == IoCode::Success && peer.results[1].code == IoCode::Success);
            CHECK(peer.pages[0][0] == 51 && peer.pages[1][0] == 52);
        }
    };
    // Initial slots 0,1,2. CQ order 2,0,1 then 5,3,4 then 7,6 (request IDs).
    // Each refill borrows slots in completion order, including a failed read's slot.
    for (bool inject_error : {false, true}) {
        reset(inject_error ? "window NVMe error" : "window reordered refills");
        auto& a = h->q[0];
        constexpr unsigned head = D - 2, base = 65534, start = 37;
        constexpr unsigned slot[] = {0, 1, 2, 2, 0, 1, 1, 2};
        constexpr unsigned order[] = {2, 0, 1, 5, 3, 4, 7, 6};
        a.count = 8;
        a.link.state.nvme = {head, head, 1, base};
        a.link.remote.nvme.first_block = start;
        a.link.remote.nvme.ns_lbas = (start + D) * 8;
        for (unsigned s = 0; s < 3; ++s)
            for (unsigned i = 0; i < kBlockBytes; ++i)
                a.slots[s][i] = uint8_t(1 + 37 * s + i);
        auto cid = [&](unsigned id) { return uint16_t((base + slot[id] + (id / 3) * D) % 65535u); };
        for (unsigned i = 0; i < a.count; ++i) {
            a.requests[i].block_id = D - 1 - i;
            const unsigned pos = (head + i) % D;
            const unsigned sc = inject_error && !i ? (2u << 9) | (4u << 1) : 0;
            a.storage.nvme_cq_snapshot[pos] = {0, 0, uint16_t((pos + 1) % D), 1, cid(order[i]),
                                               uint16_t(sc | (head + i < D))};
        }
        window(3);
        const auto& state = a.link.state;
        CHECK(!state.fault && !state.submit.count && state.nvme.next_cid == 7);
        CHECK(state.nvme.sq_tail == 6 && state.nvme.cq_head == 6 && !state.nvme.cq_phase);
        CHECK(a.flush == 1 && a.sqdb == 6 && a.cqdb == 6 && a.link.statistics.nvme_submitted == 8);
        CHECK(a.link.statistics.sq_doorbells == 3 && a.link.statistics.cq_doorbells == 3);
        CHECK(a.link.statistics.batches == 1 && a.link.statistics.data_reads == 8u - inject_error);
        for (unsigned i = 0; i < a.count; ++i) {
            const auto& cmd = a.storage.nvme_sq_staging[(head + i) % D];
            CHECK(cmd.opcode == nvme::kRead && cmd.cid == cid(i) && cmd.nsid == 1);
            CHECK(cmd.slba == (start + a.requests[i].block_id) * 8 && cmd.nlb == 7);
            CHECK(cmd.prp1 == a.link.remote.memory.data_dma[slot[i]]);
            const auto& result = a.results[i];
            if (inject_error && i == 2) {
                CHECK(result.code == IoCode::NvmeError && result.nvme_sct == 2 && result.nvme_sc == 4);
                for (auto byte : a.pages[i])
                    CHECK(!byte);
            } else {
                CHECK(result.code == IoCode::Success && !result.nvme_sct && !result.nvme_sc);
                CHECK(!std::memcmp(a.pages[i], a.slots[slot[i]], kBlockBytes));
            }
        }
    }
    reset("window single slot tag rollover");
    {
        auto& a = h->q[0];
        a.count = D;
        // 255 generations of a single slot consume every valid tag for depth 256.
        for (unsigned i = 0; i < D; ++i)
            a.storage.nvme_cq_snapshot[i].cid = uint16_t(i == 255 ? 0 : i * D);
        window(1, 1);
        CHECK(!a.link.state.fault && !a.link.state.submit.count && !a.link.state.nvme.cq_phase);
        CHECK(!a.sqdb && !a.cqdb && a.link.state.nvme.next_cid == D);
        CHECK(a.link.statistics.sq_doorbells == D && a.link.statistics.cq_doorbells == D);
        CHECK(a.link.statistics.batches == 1 && a.link.statistics.data_reads == D);
        for (unsigned i = 0; i < D; ++i) {
            CHECK(a.results[i].code == IoCode::Success && a.pages[i][0] == 10);
            CHECK(a.storage.nvme_sq_staging[i].cid == a.storage.nvme_cq_snapshot[i].cid);
        }
    }
    std::puts("PASS window reordered refills, NVMe error, CID, tag and phase rollover");

    auto reject_window = [&](const char* name, auto inject) {
        reset(name);
        auto& a = h->q[0];
        a.count = 4;
        inject(a);
        for (auto& status : a.results)
            status.code = IoCode::Success;
        window(2);
        CHECK(!a.link.state.fault && !a.link.state.submit.count && !a.link.statistics.nvme_submitted);
        CHECK(!a.link.statistics.batches && !a.link.statistics.data_reads);
        CHECK(!a.sqdb && !a.cqdb && !a.flush);
        for (unsigned i = 0; i < a.count && i < D; ++i)
            CHECK(a.results[i].code == IoCode::NotCompleted);
        CHECK(a.results[D].code == IoCode::Success);
    };
    reject_window("window bad future request", [](Ring& a) { a.requests[3].block_id = D; });
    reject_window("window null page", [](Ring& a) { a.requests[1].address = nullptr; });
    reject_window("window unexpected lkey", [](Ring& a) { a.requests[1].lkey = 1; });
    reject_window("window capacity", [](Ring& a) { a.count = D + 1; });
    reject_window("window RoCE", [](Ring& a) { a.link.transport = io::LinkTransport::RoCE; });
    reject_window("window DRAM", [](Ring& a) { a.link.remote.memory.buffer_kind = MFLASHKV_BUFFER_DRAM; });

    auto window_fault = [&](const char* name, auto inject, unsigned completed = 0) {
        reset(name);
        auto& a = h->q[0];
        a.count = 5;
        auto* cq = a.storage.nvme_cq_snapshot;
        for (unsigned i = 0; i < a.count; ++i)
            cq[i].cid = uint16_t((i / 2) * D + i % 2);
        inject(a, cq);
        window(2);
        CHECK(a.link.state.fault && !a.link.state.submit.count && a.link.statistics.failures == 1);
        CHECK(a.link.statistics.data_reads == completed);
        for (unsigned i = 0; i < a.count; ++i) {
            CHECK(a.results[i].code == (i < completed ? IoCode::Success : IoCode::TransportError));
            CHECK(a.pages[i][0] == (i < completed ? 10 + i % 2 : 0));
        }
        const auto submitted = a.link.statistics.nvme_submitted;
        // A stale second CQE must not prevent the first retired slot from
        // being refilled. The batch has only five requests in total.
        CHECK(submitted == (completed < 4 ? completed + 2 : a.count));
        window(2, 1);
        CHECK(a.link.state.fault && a.link.statistics.nvme_submitted == submitted);
        for (unsigned i = 0; i < a.count; ++i)
            CHECK(a.results[i].code == IoCode::TransportError);
    };
    window_fault("window wrong QID", [](Ring&, auto* cq) { cq[1].sq_id = 2; });
    window_fault("window bad SQ head", [](Ring&, auto* cq) { cq[1].sq_head = D; });
    window_fault("window duplicate CID", [](Ring&, auto* cq) { cq[1].cid = 0; });
    window_fault("window reserved CID", [](Ring&, auto* cq) { cq[1].cid = 65535; });
    window_fault("window stale generation", [](Ring&, auto* cq) { cq[2].cid = 0; }, 2);
    window_fault("window inactive slot", [](Ring&, auto* cq) { cq[4].cid = D + 1; }, 4);
    window_fault("window timeout", [](Ring& a, auto* cq) {
        cq[1].status = 0;
        a.link.timeout_ticks = 125000;
    }, 1);
    std::puts("PASS window invalid inputs, fault isolation, latch, stale generation and partial timeout");

    // Capture once. The device addresses and grid stay fixed, only counts and
    // ring contents change. D requests require a second wave with one slot.
    test = "dynamic graph";
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (bool windowed : {false, true}) {
        test = windowed ? "window dynamic graph" : "dynamic graph";
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        if (windowed) {
            CHECK(!io::read_windowed_batches(d->batches, 2, stream, io::kMaxWaveRequests));
        } else {
            CHECK(!io::submit_batches(d->batches, 2, stream, Operation::Read));
            CHECK(!io::finish_batches(d->batches, 2, stream));
        }
        HIP(hipStreamEndCapture(stream, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (unsigned count : {0u, 1u, 67u, D - 1, D, 0u}) {
            reset(test);
            h->q[0].count = count;
            h->q[1].count = D - count;
            // The runtime depth caps the window at D-1. Slot zero is reused
            // with tag D, while the non-windowed path uses sequential CIDs.
            if (windowed)
                for (auto& a : h->q)
                    a.storage.nvme_cq_snapshot[D - 1].cid = D;
            upload();
            HIP(hipGraphLaunch(exec, stream));
            HIP(hipStreamSynchronize(stream));
            download();
            for (const auto& a : h->q) {
                CHECK(!a.link.state.fault && a.link.statistics.nvme_submitted == a.count);
                CHECK(a.sqdb == a.count % D && a.cqdb == a.sqdb && !a.link.state.submit.count);
                if (windowed) {
                    CHECK(a.link.statistics.batches == unsigned(a.count != 0));
                    CHECK(a.link.statistics.data_reads == a.count);
                    CHECK(a.link.state.nvme.next_cid == a.count);
                    CHECK(a.link.state.nvme.cq_phase == unsigned(a.count < D));
                }
                for (unsigned i = 0; i < a.count; ++i) {
                    CHECK(a.results[i].code == IoCode::Success);
                    CHECK(a.pages[i][0] == a.slots[i % (D - 1)][0]);
                }
            }
        }
        HIP(hipGraphExecDestroy(exec));
        HIP(hipGraphDestroy(graph));
    }
    HIP(hipStreamDestroy(stream));
    HIP(hipFree(d));
    std::puts("PASS wave and window HIP Graph, two independent counts, zero requests and wraparound");
    test_grouped_write();
    if constexpr (io::kQueueDepth >= 1024)
        test_full_window<1024>();
}
