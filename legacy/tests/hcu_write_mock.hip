// ABI 2 write fault tests. All queues and doorbells are HIP allocations.
// The model never dereferences a PRP, maps a BAR or opens a storage device.
#include "mflashkv/hcu_lab.hpp"
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {
using namespace mflashkv;
namespace io = mflashkv::hcu;
constexpr uint32_t pages = 2051, depth = 1024, wave = 1023, waves = 3, words = 1024;
constexpr size_t bytes = size_t(pages + 2) * MFH_PAGE;
static_assert(HCU_DIRECT && MFH_STRESS_1G && !HCU_SQE_CHECK && MFH_ABI == 2);
static_assert(MFH_QID == 2 && MFH_DEPTH == depth && MFH_BLOCKS == 262144 && MFH_PAGE == 4096);
static_assert(pages == 2 * wave + 5);

enum Injection : uint32_t { Good, Status, WrongCid, Duplicate, Missing, StaleHead, BeyondTail, Expired };
struct Trial {
    uint32_t policy;
    Injection inject = Good;
    uint32_t at = waves; // 0..2 data, 3 Flush
    bool skew = false;
};
struct Report {
    uint32_t timeout, bad_db, bad_sqe, bad_data, bad_initial, observed;
};
struct Work {
    IoBatch batch, next;
    uint32_t count, next_count;
    IoRequest items[pages];
    IoStatus results[pages], rejected[2];
    io::Link initial;
    Report report;
};

__host__ __device__ constexpr uint32_t block(uint32_t i) {
    return (i * 142063u + 262143u) % MFH_BLOCKS;
}
__host__ __device__ constexpr uint32_t pattern(uint32_t i, uint32_t j, uint32_t epoch) {
    if (!(j % 16)) return (epoch << 16) | (j / 16);
    if (j % 16 == 1) return block(i);
    return 0xb0000000u ^ (block(i) * words + j) ^ (epoch * 0x1a871593u);
}
__host__ __device__ constexpr uint32_t length(uint32_t k) {
    return k < 2 ? wave : k == 2 ? pages - 2 * wave : 1;
}
__host__ __device__ constexpr uint32_t sc(uint32_t k) { return k == 1 ? 0 : 0x81u + k; }
__host__ __device__ constexpr uint32_t sct(uint32_t k) { return k == 0 ? 0 : 2; }

// Check the actual handoff, including all later requests awaiting re-post.
__global__ void observe(Work* w, const io::Link* link) {
    if (!threadIdx.x)
        w->initial = *link;
    for (uint32_t i = threadIdx.x; i < pages; i += blockDim.x)
        if (w->results[i].code != (i < wave ? IoCode::Pending : IoCode::NotCompleted))
            atomicAdd(&w->report.bad_initial, 1u);
    return;
}

// Independent expected positions, CIDs and slot contents. Acknowledge each
// entire wave in reverse order only after inspecting every 32-bit word.
__global__ void controller(Work* w, uint8_t* peer, uint32_t* db, Trial c,
                           uint32_t start, uint32_t base, uint32_t epoch) {
    __shared__ uint32_t ready;
    const auto* sq = reinterpret_cast<const volatile nvme::Command*>(peer + MFH_SQ_OFFSET);
    const auto* data = reinterpret_cast<const uint32_t*>(peer + MFH_DATA_OFFSET);
    auto* cq = reinterpret_cast<nvme::Completion*>(peer + MFH_CQ_OFFSET);
    for (uint32_t k = 0; k < waves + unsigned(c.policy == MFH_BATCH_FLUSH); ++k) {
        const bool flush = k == waves, fail = c.inject != Good && k == c.at;
        const uint32_t first = flush ? pages : k * wave, n = length(k);
        const uint32_t seq = start + first, tail = (seq + n) % depth;
        if (!threadIdx.x) {
            ready = 0;
            for (uint32_t attempt = 0; attempt < 5000000; ++attempt)
                if (__hip_atomic_load(db + 4, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == tail) {
                    ready = 1;
                    break;
                }
            if (!ready)
                w->report.timeout = k + 1;
            if (__hip_atomic_load(db + 5, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq % depth)
                ++w->report.bad_db;
        }
        __syncthreads();
        if (!ready)
            return;
        for (uint32_t s = threadIdx.x; s < n; s += blockDim.x) {
            const auto& cmd = sq[(seq + s) % depth];
            const uint64_t prp = MF_BAR_START + MFH_DATA_OFFSET + uint64_t(s) * MFH_PAGE;
            const uint64_t slba = MFH_RW_LBA + uint64_t(block(first + s)) * 8;
            if (cmd.cid != (base + first + s) % 65535 || cmd.nsid != 1 || cmd.opcode != unsigned(!flush) ||
                cmd.control != (!flush && c.policy == MFH_FUA ? 0x4000u : 0u) ||
                cmd.prp1 != (flush ? 0 : prp) || cmd.slba != (flush ? 0 : slba) || cmd.nlb != (flush ? 0 : 7) ||
                cmd.flags || cmd.prp2 || cmd.reserved || cmd.metadata || cmd.dsmgmt ||
                cmd.reftag || cmd.apptag || cmd.appmask)
                atomicAdd(&w->report.bad_sqe, 1u);
        }
        uint32_t bad = 0;
        if (!flush)
            for (uint32_t j = threadIdx.x; j < n * words; j += blockDim.x)
                bad += data[j] != pattern(first + j / words, j % words, epoch);
        if (bad)
            atomicAdd(&w->report.bad_data, bad);
        if (!threadIdx.x)
            w->report.observed = k + 1;
        __syncthreads();
        if (fail && c.inject == Missing)
            return;
        for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
            const uint32_t slot = n - 1 - j;
            uint32_t cid = (base + first + slot) % 65535, head = tail;
            uint32_t status = 1 ^ (((seq + j) / depth) & 1u);
            if (fail) {
                if (c.inject == Status && slot == (flush ? 0u : 1u))
                    status |= (sc(k) << 1) | (sct(k) << 9);
                if (c.inject == WrongCid)
                    cid = (cid + 1) % 65535;
                if (c.inject == Duplicate && j == 1)
                    cid = (cid + 1) % 65535;
                if (c.inject == StaleHead)
                    head = (seq + slot) % depth;
                if (c.inject == BeyondTail)
                    head = (tail + 1) % depth;
            }
            const uint64_t word = head | (2ull << 16) | (uint64_t(cid) << 32) | (uint64_t(status) << 48);
            auto* out = reinterpret_cast<uint64_t*>(cq + (seq + j) % depth) + 1;
            __hip_atomic_store(out, word, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        if (fail)
            return;
    }
    return;
}

bool verify(Trial c, const Work& w, const io::Link& before, const io::Link& q, const uint32_t* db) {
    const bool batch = c.policy == MFH_BATCH_FLUSH, fail = c.inject != Good;
    const bool transport = fail && c.inject != Status;
    const uint32_t charge = pages + unsigned(batch);
    const uint32_t flush = batch && (!fail || c.at == waves);
    const uint32_t nw = fail && c.at < waves ? c.at + 1 : waves;
    const uint32_t writes = nw == waves ? pages : nw * wave, commands = writes + flush;
    const uint32_t ack = commands - (transport ? length(c.at) : 0);
    const io::Fault fault = !fail ? io::Fault::None : c.inject == Status ? io::Fault::WriteError :
                            (c.inject == Missing || c.inject == Expired) ? io::Fault::Timeout :
                            io::Fault::InvalidCompletion;
    const auto& initial = w.initial;
    const auto& p = initial.pending;
    const auto& old = before.stats;
    const auto& t = q.stats;
    const auto& r = w.report;
    if (r.timeout || r.bad_db || r.bad_sqe || r.bad_data || r.bad_initial || r.observed != nw + flush ||
        !p.active || p.op != Operation::Write || p.issued != wave || p.count != pages ||
        p.policy != before.policy || p.base_cid != before.next_cid || initial.fault != io::Fault::None ||
        initial.remaining != before.remaining - charge || initial.stats.writes != old.writes + wave ||
        initial.stats.sq_doorbells != old.sq_doorbells + 1 || initial.stats.hdp_flushes != old.hdp_flushes + 1 ||
        initial.sq_tail != (before.sq_tail + wave) % depth || initial.cq_head != before.cq_head ||
        q.pending.active || q.fault != fault || q.remaining != initial.remaining ||
        q.sq_tail != (before.sq_tail + commands) % depth || q.cq_head != (before.cq_head + ack) % depth ||
        db[0] != q.sq_tail || db[1] != q.cq_head || q.next_cid != (before.next_cid + commands) % 65535 ||
        q.cq_phase != (before.cq_phase ^ (((before.cq_head + ack) / depth) & 1u)) ||
        t.sq_doorbells != old.sq_doorbells + nw + flush || t.hdp_flushes != t.sq_doorbells ||
        t.cq_doorbells != old.cq_doorbells + nw + flush - unsigned(transport) ||
        t.writes != old.writes + writes || t.flushes != old.flushes + flush || t.reads || t.sqe_checks ||
        std::memcmp(&q.grant, &before.grant, sizeof(q.grant)))
        return false;
    for (uint32_t i = 0; i < pages; ++i) {
        const auto& s = w.results[i];
        const bool nvme = c.inject == Status && (flush || i == c.at * wave + 1);
        const bool lost = fail && (batch || (transport && i >= c.at * wave));
        const IoCode expected = i >= writes ? IoCode::NotCompleted : nvme ? IoCode::NvmeError :
                                lost ? IoCode::TransportError : IoCode::Success;
        if (s.code != expected || s.nvme_sc != (nvme ? sc(c.at) : 0) || s.nvme_sct != (nvme ? sct(c.at) : 0)) {
            std::fprintf(stderr, "FAIL i=%u code=%u expected=%u sc=%u sct=%u\n", i, unsigned(s.code),
                         unsigned(expected), unsigned(s.nvme_sc), unsigned(s.nvme_sct));
            return false;
        }
    }
    if (fail)
        for (const auto& s : w.rejected)
            if (s.code != IoCode::TransportError || s.nvme_sc || s.nvme_sct)
                return false;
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
    io::Link* link = nullptr;
    uint8_t* app = nullptr;
    void *peer = nullptr, *db = nullptr;
    TRY(hipMalloc(&w, sizeof(Work)));
    TRY(hipMalloc(&link, sizeof(io::Link)));
    TRY(hipMalloc(&app, bytes));
    TRY(hipExtMallocWithFlags(&peer, PEER_BYTES, hipDeviceMallocUncached));
    TRY(hipExtMallocWithFlags(&db, MFH_PAGE, hipDeviceMallocUncached));
    auto* mem = static_cast<uint8_t*>(peer);
    auto* bells = static_cast<uint32_t*>(db);
    auto in = std::make_unique<Work>(), out = std::make_unique<Work>();
    in->batch = {link, {w->items, &w->count, pages}, w->results};
    in->count = pages;
    in->next = {link, {w->items, &w->next_count, 2}, w->rejected};
    in->next_count = 2;
    std::vector<uint8_t> image(bytes), actual(bytes);
    uint32_t epoch = 0;

    auto submit = [&]() -> int {
        REQUIRE(!io::write_submit(&w->batch, 1, stream));
        observe<<<1, 64, 0, stream>>>(w, link);
        TRY(hipGetLastError());
        return 0;
    };
    auto run = [&](Trial c, hipGraphExec_t graph = nullptr, bool reuse = false) -> int {
        ++epoch;
        io::Link before{}, q{};
        if (!reuse) {
            const mfh_grant grant{MFH_RW_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, depth, 2, 4,
                                  MFH_BLOCKS, c.policy, 128 * (pages + 1)};
            REQUIRE(io::bind_direct(before, grant, peer, db, props.hdpMemFlushCntl, 2000000));
            REQUIRE(before.write_timeout_ticks == 125000000);
            if (c.inject == Missing)
                before.write_timeout_ticks = 12500000;
            if (c.inject == Expired)
                before.write_timeout_ticks = 1;
            before.next_cid = 65530;
            TRY(hipMemset(peer, 0, PEER_BYTES));
            TRY(hipMemset(db, 0, MFH_PAGE));
            TRY(hipMemcpy(link, &before, sizeof(before), hipMemcpyHostToDevice));
        } else {
            TRY(hipMemcpy(&before, link, sizeof(before), hipMemcpyDeviceToHost));
            REQUIRE(before.grant.policy == c.policy && before.fault == io::Fault::None);
        }
        std::memset(image.data(), 0x3c, bytes);
        for (uint32_t i = 0; i < pages; ++i) {
            const size_t offset = (1 + (i * 32 + 17) % pages) * MFH_PAGE + unsigned(c.skew);
            in->items[i] = {block(i), app + offset, 0};
            in->results[i] = {IoCode::NvmeError, 7, 0xff, 0};
            uint32_t data[words];
            for (uint32_t j = 0; j < words; ++j)
                data[j] = pattern(i, j, epoch);
            std::memcpy(image.data() + offset, data, sizeof(data));
        }
        TRY(hipMemcpy(app, image.data(), bytes, hipMemcpyHostToDevice));
        TRY(hipMemcpy(w, in.get(), sizeof(Work), hipMemcpyHostToDevice));
        TRY(hipDeviceSynchronize());
        const uint32_t start = before.cq_head + (before.cq_phase ^ 1u) * depth;
        auto respond = [&]() -> int {
            controller<<<1, 128, 0, model>>>(w, mem, bells, c, start, before.next_cid, epoch);
            TRY(hipGetLastError());
            return 0;
        };
        if (graph)
            TRY(hipGraphLaunch(graph, stream));
        else {
            REQUIRE(!submit());
            if (c.inject == Expired) {
                // All CQEs are valid before wait starts. An empty-poll limit
                // alone would incorrectly accept this overdue first wave.
                TRY(hipStreamSynchronize(stream));
                REQUIRE(!respond());
                TRY(hipStreamSynchronize(model));
            }
            REQUIRE(!io::write_wait(&w->batch, 1, stream));
        }
        // No host result checks between batches. The second has valid
        // descriptors and budget, so only a latched fault can suppress it.
        if (c.inject != Good) {
            REQUIRE(!io::write_submit(&w->next, 1, stream));
            REQUIRE(!io::write_wait(&w->next, 1, stream));
        }
        if (c.inject != Expired)
            REQUIRE(!respond());
        TRY(hipStreamSynchronize(stream));
        TRY(hipStreamSynchronize(model));
        uint32_t end[2]{};
        TRY(hipMemcpy(end, bells + 4, sizeof(end), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(out.get(), w, sizeof(Work), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(actual.data(), app, bytes, hipMemcpyDeviceToHost));
        const auto& r = out->report;
        const bool ok = verify(c, *out, before, q, end) && actual == image;
        std::printf("%s policy=%u inject=%u wave=%u skew=%u graph=%u observed=%u fault=%u "
                    "tail=%u head=%u timeout=%u db=%u sqe=%u data=%u init=%u\n",
                    ok ? "OK" : "FAIL", c.policy, unsigned(c.inject), c.at, unsigned(c.skew),
                    unsigned(graph != nullptr), r.observed, unsigned(q.fault), end[0], end[1],
                    r.timeout, r.bad_db, r.bad_sqe, r.bad_data, r.bad_initial);
        std::fflush(stdout);
        return ok ? 0 : 4;
    };

    constexpr Trial trials[] = {
        {MFH_NORMAL}, {MFH_FUA}, {MFH_BATCH_FLUSH}, {MFH_NORMAL, Good, 3, true},
        {MFH_NORMAL, Status, 0}, {MFH_FUA, Status, 1}, {MFH_NORMAL, Status, 2},
        {MFH_BATCH_FLUSH, Status, 0}, {MFH_BATCH_FLUSH, Status, 1}, {MFH_BATCH_FLUSH, Status, 2},
        {MFH_BATCH_FLUSH, Status}, {MFH_BATCH_FLUSH, WrongCid}, {MFH_BATCH_FLUSH, Missing},
        {MFH_BATCH_FLUSH, StaleHead}, {MFH_BATCH_FLUSH, StaleHead, 1}, {MFH_BATCH_FLUSH, BeyondTail, 2},
        {MFH_BATCH_FLUSH, Duplicate, 1}, {MFH_NORMAL, Expired, 0}
    };
    for (auto c : trials)
        REQUIRE(!run(c));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    TRY(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    REQUIRE(!submit());
    REQUIRE(!io::write_wait(&w->batch, 1, stream));
    TRY(hipStreamEndCapture(stream, &graph));
    TRY(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    REQUIRE(!run({MFH_BATCH_FLUSH, Good, 3, true}, exec));
    REQUIRE(!run({MFH_BATCH_FLUSH, Status, 3, true}, exec, true));
    // Do not reinitialize the queue or graph within a policy. Each series
    // crosses the CID wrap four more times and alternates page alignment.
    for (uint32_t policy : {MFH_NORMAL, MFH_BATCH_FLUSH, MFH_FUA}) {
        for (unsigned i = 0; i < 128; ++i)
            REQUIRE(!run({policy, Good, 3, bool(i & 1)}, exec, i != 0));
    }
    TRY(hipGraphExecDestroy(exec));
    TRY(hipGraphDestroy(graph));
    TRY(hipStreamDestroy(model));
    TRY(hipStreamDestroy(stream));
    TRY(hipFree(db));
    TRY(hipFree(peer));
    TRY(hipFree(app));
    TRY(hipFree(link));
    TRY(hipFree(w));
    std::printf("PASS WRITE MOCK cases=%u pages=%u graph=386 reuse=128x3\n", epoch, pages);
    return 0;
}
