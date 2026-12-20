// Public ABI 3 overlap path. Only private HBM, fake doorbells and generated
// page data are used. The graph and the eager path use the same two launches.
#include "hcu_mock_controller.hpp"
#include "hcu_read_order.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {
using namespace mflashkv;
using namespace hcu_mock;
struct Work {
    IoBatch batch;
    uint32_t n;
    IoRequest items[pages];
    IoStatus results[pages];
    uint32_t lba[pages], order[pages], cids[pages], retire[depth];
    Report report;
    hcu::Link after_submit;
    uint32_t bad_initial, doorbells[2];
};

// Between submit and wait. The mock can already post CQEs, but no request
// may have been delivered yet. This kernel also runs inside graph capture.
__global__ void observe(Work* w, const hcu::Link* link, const uint32_t* db) {
    const auto& p = link->pending;
    if (!threadIdx.x) {
        w->after_submit = *link;
        w->doorbells[0] = db[4];
        w->doorbells[1] = db[5];
    }
    for (uint32_t i = threadIdx.x; i < w->n; i += blockDim.x)
        if (w->results[i].code != (i < p.issued ? IoCode::Pending : IoCode::NotCompleted))
            atomicAdd(&w->bad_initial, 1u);
    return;
}

struct Trial {
    uint32_t qd, n;
    Injection inject = Good;
    bool unaligned = false;
};

bool check_queue(const Trial& c, const Work& w, const hcu::Link& before, const hcu::Link& q,
                 const uint32_t* db, Cursor cursor, uint32_t& done, uint32_t& issued) {
    const auto& r = w.report;
    const auto& initial = w.after_submit;
    const auto& p = initial.pending;
    const auto& old = before.stats;
    const auto& t = q.stats;
    const uint32_t width = std::min(c.qd, c.n);
    if (w.bad_initial || r.bad_db || r.bad_sqe || r.early_reuse || r.stalled ||
        !p.active || !p.sliding || p.op != Operation::Read || p.count != c.n || p.issued != width ||
        p.base_cid != cursor.base || p.capacity != pages || p.items != w.batch.requests.items ||
        p.count_ptr != w.batch.requests.count || p.results != w.batch.results ||
        initial.fault != hcu::Fault::None || initial.remaining != before.remaining - c.n ||
        initial.sq_tail != (cursor.pos + width) % depth || initial.cq_head != before.cq_head ||
        initial.cq_phase != before.cq_phase || initial.next_cid != (cursor.base + width) % 65535 ||
        initial.stats.sq_doorbells != old.sq_doorbells + 1 || initial.stats.hdp_flushes != old.hdp_flushes + 1 ||
        initial.stats.cq_doorbells != old.cq_doorbells || initial.stats.reads != old.reads + width ||
        w.doorbells[0] != initial.sq_tail || w.doorbells[1] != initial.cq_head)
        return false;

    hcu::Fault fault = hcu::Fault::None;
    if (positive(c.inject)) {
        done = issued = c.n;
        if (r.emitted != c.n || (width > 1 && !r.reversed))
            return false;
    } else if (c.inject == BadStatus) {
        done = issued = width;
        if (r.emitted != width)
            return false;
    } else {
        fault = c.inject == Timeout ? hcu::Fault::Timeout : hcu::Fault::InvalidCompletion;
        const uint32_t duplicate = c.inject == CrossDuplicate ? duplicate_pos : c.inject == Duplicate ? 1 : 0;
        done = (db[1] + depth - before.cq_head) % depth;
        issued = width + done;
        if (done < cursor.fault_after || done > cursor.fault_after + duplicate ||
            r.emitted != cursor.fault_after + (c.inject == Timeout ? 0 : duplicate + 1))
            return false;
    }
    if (q.pending.active || q.pending.sliding || q.fault != fault || q.remaining != initial.remaining ||
        q.sq_tail != (cursor.pos + issued) % depth || q.cq_head != (cursor.pos + done) % depth ||
        q.next_cid != (cursor.base + issued) % 65535 || q.cq_phase != (1 ^ (((cursor.pos + done) / depth) & 1u)) ||
        db[0] != q.sq_tail || db[1] != q.cq_head || t.reads != old.reads + issued || t.writes || t.flushes ||
        t.sqe_checks || t.sq_doorbells != t.hdp_flushes || t.sq_doorbells < initial.stats.sq_doorbells ||
        (t.sq_doorbells == initial.stats.sq_doorbells) != (issued == width) ||
        (t.cq_doorbells > old.cq_doorbells) != (done != 0) ||
        std::memcmp(&q.grant, &before.grant, sizeof(q.grant)))
        return false;
    uint32_t tags[depth]{};
    for (uint32_t i = 0; i < r.emitted; ++i) {
        const uint32_t cid = w.cids[i];
        const uint32_t tag = (cid + 65535 - cursor.base) % 65535, slot = tag % depth;
        if (cid == 65535 || slot >= width || (i < width && slot != i) || tag != tags[slot] + slot)
            return false;
        tags[slot] = (tags[slot] + depth) % (63 * depth);
    }
    return true;
}

bool check_data(const Trial& c, const Work& w, const uint32_t* order, const uint32_t* lba,
                const std::vector<uint8_t>& actual, uint32_t done, uint32_t issued) {
    const auto offset = MFH_PAGE + unsigned(c.unaligned);
    const auto clean = [](uint8_t b) { return b == 0x3c; };
    if (!std::all_of(actual.data(), actual.data() + offset, clean) ||
        !std::all_of(actual.data() + offset + size_t(c.n) * MFH_PAGE, actual.data() + actual.size(), clean))
        return false;
    uint32_t expected[words];
    for (uint32_t i = 0; i < c.n; ++i) {
        const bool error = c.inject == BadStatus && i + 1 == done;
        const IoCode want = error ? IoCode::NvmeError : i < done ? IoCode::Success :
                            i < issued ? IoCode::TransportError : IoCode::NotCompleted;
        const auto& s = w.results[i];
        const auto* page = actual.data() + offset + size_t(order[i]) * MFH_PAGE;
        if (s.code != want || s.nvme_sc != unsigned(error) || s.nvme_sct) {
            std::fprintf(stderr, "BAD status i=%u code=%u expected=%u sc=%u sct=%u\n", i,
                         unsigned(s.code), unsigned(want), unsigned(s.nvme_sc), unsigned(s.nvme_sct));
            return false;
        }
        if (want != IoCode::Success) {
            if (!std::all_of(page, page + MFH_PAGE, clean))
                return false;
        } else {
            for (uint32_t j = 0; j < words; ++j)
                expected[j] = 0xb0000000u + lba[i] * words + j;
            if (std::memcmp(page, expected, sizeof(expected)))
                return false;
        }
    }
    return true;
}

#define TRY(call) do { const auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); return 2; } } while (0)
#define REQUIRE(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 3; } } while (0)
} // namespace


int main() {
    TRY(hipSetDevice(0));
    char bus[64]{};
    hipDeviceProp_t props{};
    TRY(hipDeviceGetPCIBusId(bus, sizeof(bus), 0));
    TRY(hipGetDeviceProperties(&props, 0));
    REQUIRE(!std::strcmp(bus, MF_HCU_PCI) && props.hdpMemFlushCntl && props.warpSize == 64 &&
            !std::strncmp(props.gcnArchName, "gfx938", 6) && props.concurrentKernels);
    hipStream_t stream{}, model{};
    TRY(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    TRY(hipStreamCreateWithFlags(&model, hipStreamNonBlocking));
    Work* w = nullptr;
    hcu::Link* link = nullptr;
    uint8_t* app = nullptr;
    void *peer = nullptr, *db = nullptr;
    TRY(hipMalloc(&w, sizeof(Work)));
    TRY(hipMalloc(&link, sizeof(hcu::Link)));
    TRY(hipMalloc(&app, bytes));
    TRY(hipExtMallocWithFlags(&peer, PEER_BYTES, hipDeviceMallocUncached));
    TRY(hipExtMallocWithFlags(&db, MFH_PAGE, hipDeviceMallocUncached));
    auto* mem = static_cast<uint8_t*>(peer);
    auto* bells = static_cast<uint32_t*>(db);
    auto in = std::make_unique<Work>();
    auto out = std::make_unique<Work>();
    std::vector<uint8_t> actual(bytes);

    auto reset = [&](uint32_t budget, uint32_t polls = 2000000) -> int {
        const mfh_grant grant{MFH_RO_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, depth, 2, 4,
                              MFH_BLOCKS, MFH_READ_ONLY, budget};
        hcu::Link q{};
        REQUIRE(hcu::bind_direct(q, grant, peer, db, props.hdpMemFlushCntl, polls));
        q.next_cid = 65530;
        TRY(hipMemset(peer, 0, PEER_BYTES));
        TRY(hipMemset(db, 0, MFH_PAGE));
        TRY(hipMemcpy(link, &q, sizeof(q), hipMemcpyHostToDevice));
        return 0;
    };
    auto prepare = [&](Trial c) {
        rp_order(in->lba, c.n, RP_LBA_SEED);
        rp_order(in->order, c.n, RP_DST_SEED);
        in->n = c.n;
        in->batch = {link, {w->items, &w->n, pages}, w->results};
        for (uint32_t i = 0; i < c.n; ++i) {
            in->items[i] = {in->lba[i], app + MFH_PAGE + unsigned(c.unaligned) +
                                          size_t(in->order[i]) * MFH_PAGE, 0};
            in->results[i] = {IoCode::Success};
        }
    };
    auto run = [&](Trial c, hipGraphExec_t graph) -> int {
        prepare(c);
        hcu::Link before{}, q{};
        TRY(hipMemcpy(&before, link, sizeof(before), hipMemcpyDeviceToHost));
        const bool prefix = c.inject == BadCid || c.inject == BadQid || c.inject == Timeout;
        const Cursor cursor{before.cq_head + (before.cq_phase ^ 1u) * depth,
                            before.next_cid, c.n, prefix ? 13u : 0u, true};
        TRY(hipMemset(app, 0x3c, bytes));
        TRY(hipMemset(mem + MFH_DATA_OFFSET, 0xcc, depth * MFH_PAGE));
        TRY(hipMemcpy(w, in.get(), sizeof(Work), hipMemcpyHostToDevice));
        TRY(hipDeviceSynchronize());
        if (!graph) {
            // Must finish and expose the first SQ window without a controller.
            REQUIRE(!hcu::read_submit(&w->batch, 1, stream, c.qd));
            observe<<<1, 64, 0, stream>>>(w, link, bells);
            TRY(hipGetLastError());
            TRY(hipStreamSynchronize(stream));
        }
        controller<Work><<<1, 64, 0, model>>>(w, mem, bells, std::min(c.n, c.qd), c.inject, cursor);
        TRY(hipGetLastError());
        if (graph)
            TRY(hipGraphLaunch(graph, stream));
        else
            REQUIRE(!hcu::read_wait(&w->batch, 1, stream));
        TRY(hipStreamSynchronize(stream));
        TRY(hipStreamSynchronize(model));
        uint32_t end[2]{}, done = 0, issued = 0;
        TRY(hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(out.get(), w, sizeof(Work), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(end, bells + 4, sizeof(end), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(actual.data(), app, bytes, hipMemcpyDeviceToHost));
        if (!check_queue(c, *out, before, q, end, cursor, done, issued)) {
            const auto& r = out->report;
            std::fprintf(stderr, "FAIL queue qd=%u n=%u inj=%u fault=%u sq=%u cq=%u emitted=%u "
                         "stalled=%u db=%u sqe=%u reuse=%u init=%u\n", c.qd, c.n,
                         unsigned(c.inject), unsigned(q.fault), end[0], end[1], r.emitted,
                         r.stalled, r.bad_db, r.bad_sqe, r.early_reuse, out->bad_initial);
            return 3;
        }
        REQUIRE(check_data(c, *out, in->order, in->lba, actual, done, issued));
        std::printf("OK qd=%u n=%u inj=%u unaligned=%d graph=%d done=%u issued=%u\n",
                    c.qd, c.n, unsigned(c.inject), int(c.unaligned), int(graph != nullptr), done, issued);
        return 0;
    };

    REQUIRE(hcu::read_submit(&w->batch, 1, stream, 0) == -EINVAL);
    REQUIRE(hcu::read_submit(&w->batch, 1, stream, depth) == -EINVAL);
    REQUIRE(hcu::read_submit(&w->batch, 2, stream, 64) == -EINVAL);
    REQUIRE(hcu::read_submit(nullptr, 1, stream, 64) == -EINVAL);
    constexpr Trial trials[] = {
        {1, pages}, {16, pages}, {64, pages, Good, true}, {1023, pages, Hole}, {64, 3},
        {64, 2051, BadStatus}, {64, 2051, BadCid}, {64, 2051, BadQid}, {64, 2051, Duplicate},
        {64, 2051, Timeout}, {1023, 4097, CrossDuplicate}
    };
    for (auto c : trials) {
        REQUIRE(!reset(c.n, c.inject == Timeout ? 100000 : 2000000));
        REQUIRE(!run(c, nullptr));
    }
    // Reject even a bad page beyond the first window. Changing the device
    // count after submit must fail before wait attempts to consume any CQE.
    enum Reject { Block, Peer, Budget, Protocol, Empty };
    for (auto test : {Block, Peer, Budget, Protocol, Empty}) {
        const uint32_t budget = test == Budget ? 64 : 65;
        REQUIRE(!reset(budget));
        prepare({64, test == Empty ? 0u : 65u});
        if (test == Block) in->items[64].block_id = 1ull << 32;
        if (test == Peer) in->items[64].address = mem;
        TRY(hipMemcpy(w, in.get(), sizeof(Work), hipMemcpyHostToDevice));
        TRY(hipDeviceSynchronize());
        REQUIRE(!hcu::read_submit(&w->batch, 1, stream, 64));
        TRY(hipStreamSynchronize(stream));
        if (test == Protocol) {
            const uint32_t changed = 64;
            TRY(hipMemcpy(&w->n, &changed, sizeof(changed), hipMemcpyHostToDevice));
        }
        REQUIRE(!hcu::read_wait(&w->batch, 1, stream));
        TRY(hipStreamSynchronize(stream));
        hcu::Link q{};
        TRY(hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost));
        const bool posted = test == Protocol;
        REQUIRE(q.fault == (posted ? hcu::Fault::Protocol : test == Empty ? hcu::Fault::None : hcu::Fault::Denied));
        REQUIRE(q.remaining == (posted ? 0 : budget) && q.stats.sq_doorbells == unsigned(posted) &&
                q.stats.hdp_flushes == unsigned(posted) && !q.stats.cq_doorbells &&
                q.stats.reads == (posted ? 64u : 0u) && !q.stats.sqe_checks && !q.stats.writes && !q.stats.flushes);
        if (!posted) REQUIRE(!q.pending.active);
    }
    std::puts("OK invalid-window range budget protocol empty");

    // Reuse queue state and device pointers while changing the device count.
    REQUIRE(!reset(pages + 1301));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    TRY(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    REQUIRE(!hcu::read_submit(&w->batch, 1, stream, 64));
    observe<<<1, 64, 0, stream>>>(w, link, bells);
    TRY(hipGetLastError());
    REQUIRE(!hcu::read_wait(&w->batch, 1, stream));
    TRY(hipStreamEndCapture(stream, &graph));
    TRY(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    REQUIRE(!run({64, pages}, exec));
    REQUIRE(!run({64, 1301}, exec));
    TRY(hipGraphExecDestroy(exec));
    TRY(hipGraphDestroy(graph));
    TRY(hipStreamDestroy(model));
    TRY(hipStreamDestroy(stream));
    TRY(hipFree(db));
    TRY(hipFree(peer));
    TRY(hipFree(app));
    TRY(hipFree(link));
    TRY(hipFree(w));
    std::puts("PASS OVERLAP MOCK");
    return 0;
}
