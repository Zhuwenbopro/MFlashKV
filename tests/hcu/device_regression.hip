// Test the production HIP kernels against two HBM-resident rings. Both
// doorbells and the HDP register are ordinary memory. No SSD or target needed.
#include "mflashkv/hcu.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>

namespace io = mflashkv::hcu;
using namespace mflashkv;
namespace {
constexpr unsigned D = 256;
static_assert(io::kQueueDepth >= D);
struct Ring {
    io::DeviceLink link;
    io::LocalStorage storage;
    uint32_t sqdb, cqdb, flush, count;
    IoRequest requests[D];
    IoStatus results[D + 1]; // Last entry is a guard for the capacity test.
    alignas(4096) uint8_t pages[D][kBlockBytes], slots[D][kBlockBytes];
};
struct Fixture {
    Ring q[2];
    IoBatch batches[2];
};

const char* test = "launch";
#define CHECK(e) do { if (!(e)) { \
    std::fprintf(stderr, "FAIL %s line %d: %s\n", test, __LINE__, #e); \
    std::exit(1); \
} } while (0)
#define HIP(e) CHECK((e) == hipSuccess)

void init_ring(Ring& a, Ring* p, unsigned j) {
    auto& link = a.link;
    auto& m = link.remote.memory;
    link.transport = io::LinkTransport::Local;
    link.hdp = &p->flush;
    link.local.storage = &p->storage;
    link.timeout_ticks = 25000000;
    link.remote.nvme = {0, 1, j + 1, 512, D * 8, D, D, 0, D};
    m.buffer_kind = MFLASHKV_BUFFER_HBM;
    m.sq.addr = uintptr_t(p->storage.nvme_sq_staging);
    m.cq.addr = uintptr_t(p->storage.nvme_cq_snapshot);
    m.sqdb.addr = uintptr_t(&p->sqdb);
    m.cqdb.addr = uintptr_t(&p->cqdb);
    m.data.addr = uintptr_t(p->slots);
    a.count = 2;
    // Pre-populate the CQ as if an SSD had already completed these commands.
    for (unsigned i = 0; i < D; ++i) {
        m.data_dma[i] = uintptr_t(p->slots[i]);
        a.requests[i] = {i, p->pages[i], 0};
        a.slots[i][0] = uint8_t(10 + i + 41 * j);
        a.storage.nvme_cq_snapshot[i] = {0, 0, uint16_t((i + 1) % D), uint16_t(j + 1), uint16_t(i), 1};
    }
    return;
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

    // Capture once. The device addresses and grid stay fixed, only counts and
    // ring contents change. D requests require a second wave with one slot.
    test = "dynamic graph";
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(!io::submit_batches(d->batches, 2, stream, Operation::Read));
    CHECK(!io::finish_batches(d->batches, 2, stream));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (unsigned count : {0u, 1u, 67u, D - 1, D, 0u}) {
        reset("dynamic graph");
        h->q[0].count = count;
        h->q[1].count = D - count;
        upload();
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        download();
        for (const auto& a : h->q) {
            CHECK(!a.link.state.fault && a.link.statistics.nvme_submitted == a.count);
            CHECK(a.sqdb == a.count % D && a.cqdb == a.sqdb && !a.link.state.submit.count);
            for (unsigned i = 0; i < a.count; ++i) {
                CHECK(a.results[i].code == IoCode::Success);
                CHECK(a.pages[i][0] == a.slots[i % (D - 1)][0]);
            }
        }
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(stream));
    HIP(hipFree(d));
    std::puts("PASS HIP Graph, two independent counts, zero requests and wraparound");
}
