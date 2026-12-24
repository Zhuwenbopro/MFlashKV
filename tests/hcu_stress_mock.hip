// Stage 5.5 smoke test. All queues, doorbells, simulated media and application
// pages are private HIP allocations. PRPs and LBAs are compared as numbers only.
#include "mflashkv/hcu_lab.hpp"
#include <cstdio>
#include <cstring>

namespace {
using namespace mflashkv;
namespace io = mflashkv::hcu;
constexpr uint32_t pages = 262144, depth = 1024, wave = depth - 1, budget = 2 * pages + 1;
constexpr uint32_t waves = (pages + wave - 1) / wave;
constexpr size_t bytes = size_t(pages) * 4096;
static_assert(HCU_DIRECT && !HCU_SQE_CHECK && MFH_STRESS_1G && MFH_ABI == 2);
static_assert(MFH_BLOCKS == pages && MFH_DEPTH == depth && MFH_QID == 2 && MFH_PAGE == 4096);

struct Sample {
    uint32_t first, last;
};
struct Report {
    uint32_t timeout_wave, bad_db, bad_sqe, bad_data, bad_result, waves_done;
};
struct Work {
    IoBatch batch;
    uint32_t count;
    Report report;
    IoRequest items[pages];
    IoStatus results[pages];
    Sample media[pages];
};

__device__ Sample stamp(uint32_t page) {
    return {page ^ 0x51cc0000u, page ^ 0x9d1a0000u};
}
__device__ bool matches(const Sample& s, uint32_t page) {
    const auto expected = stamp(page);
    return s.first == expected.first && s.last == expected.last;
}

__global__ void prepare(Work* w, io::Link* link, uint32_t* app, bool write) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) {
        w->count = pages;
        w->batch = {link, {w->items, &w->count, pages}, w->results};
    }
    const uint32_t block = write ? i : pages - 1 - i;
    auto* buffer = app + i * 1024;
    w->items[i] = {block, reinterpret_cast<uint8_t*>(buffer), 0};
    const auto data = stamp(block);
    buffer[0] = write ? data.first : 0;
    buffer[1023] = write ? data.last : 0;
    w->results[i] = {IoCode::NotCompleted};
    return;
}

// A separate stream runs this single CTA. Publish the final two CQ dwords
// atomically in reverse request order, using the absolute CQ index for phase.
__global__ void controller(Work* w, uint8_t* peer, uint32_t* db, bool write) {
    __shared__ uint32_t ready;
    const auto* sq = reinterpret_cast<const nvme::Command*>(peer + MFH_SQ_OFFSET);
    auto* cq = reinterpret_cast<nvme::Completion*>(peer + MFH_CQ_OFFSET);
    const uint32_t base = write ? 0 : pages + 1;
    for (uint32_t k = 0; k < waves + unsigned(write); ++k) {
        const bool flush = k == waves;
        const uint32_t first = flush ? pages : k * wave;
        const uint32_t n = flush ? 1 : (pages - first < wave ? pages - first : wave);
        const uint32_t seq = base + first, tail = (seq + n) % depth;
        if (!threadIdx.x) {
            ready = 0;
            for (uint32_t tries = 0; tries < 5000000; ++tries) {
                if (__hip_atomic_load(db + 4, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == tail) {
                    ready = 1;
                    break;
                }
            }
            if (!ready)
                w->report.timeout_wave = k + 1;
            if (__hip_atomic_load(db + 5, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq % depth)
                ++w->report.bad_db;
        }
        __syncthreads();
        if (!ready)
            return;
        for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
            const uint32_t slot = n - 1 - j;
            const uint32_t block = write ? first + slot : pages - 1 - (first + slot);
            const auto& cmd = sq[(seq + slot) % depth];
            const uint32_t cid = (seq + slot) % 65535;
            const uint64_t prp = MF_BAR_START + MFH_DATA_OFFSET + uint64_t(slot) * 4096;
            if (cmd.cid != cid || cmd.nsid != 1 || cmd.opcode != (flush ? 0 : write ? 1 : 2) ||
                cmd.control || cmd.flags || cmd.prp1 != (flush ? 0 : prp) || cmd.prp2 ||
                cmd.slba != (flush ? 0 : MFH_RW_LBA + uint64_t(block) * 8) || cmd.nlb != (flush ? 0 : 7) ||
                cmd.reserved || cmd.metadata || cmd.dsmgmt || cmd.reftag || cmd.apptag || cmd.appmask)
                atomicAdd(&w->report.bad_sqe, 1u);
            if (!flush) {
                auto* buf = reinterpret_cast<uint32_t*>(peer + MFH_DATA_OFFSET + slot * 4096);
                if (write) {
                    const Sample data{buf[0], buf[1023]};
                    if (!matches(data, block))
                        atomicAdd(&w->report.bad_data, 1u);
                    w->media[block] = data;
                } else {
                    const Sample data = w->media[block];
                    buf[0] = data.first;
                    buf[1023] = data.last;
                }
            }
            const uint64_t phase = 1 ^ (((seq + j) / depth) & 1u);
            const uint64_t word = tail | (2ull << 16) | (uint64_t(cid) << 32) | (phase << 48);
            auto* out = reinterpret_cast<uint64_t*>(cq + ((seq + j) % depth)) + 1;
            __hip_atomic_store(out, word, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        if (!threadIdx.x)
            w->report.waves_done = k + 1;
    }
    return;
}

__global__ void verify(Work* w, const uint32_t* app, bool write) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto& r = w->results[i];
    const auto* buffer = app + i * 1024;
    if (r.code != IoCode::Success || r.nvme_sct || r.nvme_sc)
        atomicAdd(&w->report.bad_result, 1u);
    if (!matches({buffer[0], buffer[1023]}, write ? i : pages - 1 - i))
        atomicAdd(&w->report.bad_data, 1u);
    return;
}

#define TRY(call) do { const auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); return 2; } } while (0)
} // namespace

int main() {
    TRY(hipSetDevice(0));
    char bus[64]{};
    hipDeviceProp_t props{};
    TRY(hipDeviceGetPCIBusId(bus, sizeof(bus), 0));
    TRY(hipGetDeviceProperties(&props, 0));
    if (std::strcmp(bus, MF_HCU_PCI) || !props.hdpMemFlushCntl || props.warpSize != 64 ||
        std::strncmp(props.gcnArchName, "gfx938", 6) || !props.concurrentKernels)
        return 3;
    hipStream_t stream{}, model{};
    TRY(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    TRY(hipStreamCreateWithFlags(&model, hipStreamNonBlocking));
    Work* w = nullptr;
    io::Link* link = nullptr;
    uint32_t* app = nullptr;
    void *peer = nullptr, *db = nullptr;
    TRY(hipMalloc(&w, sizeof(Work)));
    TRY(hipMalloc(&link, sizeof(io::Link)));
    TRY(hipMalloc(&app, bytes));
    TRY(hipExtMallocWithFlags(&peer, PEER_BYTES, hipDeviceMallocUncached));
    TRY(hipExtMallocWithFlags(&db, MFH_PAGE, hipDeviceMallocUncached));
    TRY(hipMemset(peer, 0, PEER_BYTES));
    TRY(hipMemset(db, 0, MFH_PAGE));
    TRY(hipMemset(app, 0x6b, bytes));
    const mfh_grant g{MFH_RW_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, depth, 2, 4, pages, MFH_BATCH_FLUSH, budget};
    io::Link q{};
    if (!io::bind_direct(q, g, peer, db, props.hdpMemFlushCntl, 2000000))
        return 4;
    TRY(hipMemcpy(link, &q, sizeof(q), hipMemcpyHostToDevice));
    auto* mem = static_cast<uint8_t*>(peer);
    auto* bells = static_cast<uint32_t*>(db);
    for (int pass = 0; pass < 2; ++pass) {
        const bool write = !pass;
        TRY(hipMemset(&w->report, 0, sizeof(Report)));
        TRY(hipMemset(mem + MFH_DATA_OFFSET, 0xcc, depth * MFH_PAGE));
        TRY(hipDeviceSynchronize());
        prepare<<<pages / 256, 256, 0, stream>>>(w, link, app, write);
        TRY(hipGetLastError());
        auto submit = write ? io::write_submit : io::read_submit;
        auto wait = write ? io::write_wait : io::read_wait;
        if (submit(&w->batch, 1, stream))
            return 5;
        TRY(hipStreamSynchronize(stream));
        controller<<<1, 64, 0, model>>>(w, mem, bells, write);
        TRY(hipGetLastError());
        if (wait(&w->batch, 1, stream))
            return 6;
        TRY(hipStreamSynchronize(model));
        TRY(hipStreamSynchronize(stream));
        verify<<<pages / 256, 256, 0, stream>>>(w, app, write);
        TRY(hipGetLastError());
        TRY(hipStreamSynchronize(stream));
        Report r{};
        uint32_t db_end[2]{};
        TRY(hipMemcpy(&r, &w->report, sizeof(r), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(db_end, bells + 4, sizeof(db_end), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost));
        const uint32_t commands = write ? pages + 1 : budget;
        const uint32_t doorbells = write ? waves + 1 : 2 * waves + 1;
        const auto& t = q.stats;
        const bool ok = !r.timeout_wave && !r.bad_db && !r.bad_sqe && !r.bad_data && !r.bad_result &&
                        r.waves_done == waves + unsigned(write) && q.fault == io::Fault::None && !q.pending.active &&
                        q.remaining == budget - commands && q.sq_tail == commands % depth && q.cq_head == q.sq_tail &&
                        db_end[0] == q.sq_tail && db_end[1] == q.cq_head && q.next_cid == commands % 65535 &&
                        q.cq_phase == (1 ^ ((commands / depth) & 1u)) && t.flushes == 1 && t.writes == pages &&
                        t.reads == (write ? 0 : pages) && !t.sqe_checks && t.hdp_flushes == doorbells &&
                        t.sq_doorbells == doorbells && t.cq_doorbells == doorbells;
        std::printf("mock op=%c waves=%u timeout=%u bad_db=%u bad_sqe=%u bad_data=%u bad_result=%u "
                    "fault=%u tail=%u head=%u next_cid=%u hdp=%llu %s\n", write ? 'W' : 'R', r.waves_done,
                    r.timeout_wave, r.bad_db, r.bad_sqe, r.bad_data, r.bad_result, unsigned(q.fault), q.sq_tail,
                    q.cq_head, q.next_cid, (unsigned long long)t.hdp_flushes, ok ? "OK" : "FAIL");
        if (!ok)
            return 7;
    }
    TRY(hipFree(db));
    TRY(hipFree(peer));
    TRY(hipFree(app));
    TRY(hipFree(link));
    TRY(hipFree(w));
    TRY(hipStreamDestroy(model));
    TRY(hipStreamDestroy(stream));
    std::puts("PASS mock 1GiB each way pages=262144 reverse_CQ=1 flush=1 ring_wraps=512 cid_wraps=8 "
              "sqe_checks=0 hdp=515 sample=first+last");
    return 0;
}
