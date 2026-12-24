// Exercise the ABI 3 read variants with private HBM queues and fake doorbells.
// There is no Session, SSD or BAR mapping. PRPs are checked only as numbers.
#include "mflashkv/hcu_lab.hpp"
#include "hcu_read_variants.hpp"
#include "hcu_read_order.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {
using namespace mflashkv;
constexpr uint32_t pages = 65537, depth = 1024, wave = depth - 1;
constexpr uint32_t waves = (pages + wave - 1) / wave, words = 4096 / sizeof(uint32_t);
constexpr size_t count = size_t(pages) * words, bytes = (count + 2 * words) * sizeof(uint32_t);
constexpr uint32_t poison = 0x3c3c3c3cu;
static_assert(HCU_DIRECT && !HCU_SQE_CHECK && MFH_READ_1G && MFH_ABI == 3 && !MFH_RW_LBA);
static_assert(MFH_BLOCKS >= pages && MFH_DEPTH == depth && MFH_QID == 2 && MFH_PAGE == 4096);
static_assert(waves == 65 && pages % 65535 == 2 && pages % depth == 1);

struct Report {
    uint32_t timeout, bad_db, bad_sqe, done;
};
struct Work {
    IoBatch batch;
    uint32_t n;
    Report report;
    rp::Timing timer;
    uint32_t lba[pages];
    IoRequest items[pages];
    IoStatus results[pages];
};

// Only address private slots by their expected position, even on a bad SQE.
// Decode each actual SLBA into an injective (page, word) pattern. The host
// derives its reference separately from the two permutations, never the SQ.
__global__ void controller(Work* w, uint8_t* peer, uint32_t* db) {
    __shared__ uint32_t ready;
    const auto* sq = reinterpret_cast<const volatile nvme::Command*>(peer + MFH_SQ_OFFSET);
    auto* cq = reinterpret_cast<nvme::Completion*>(peer + MFH_CQ_OFFSET);
    auto* data = reinterpret_cast<uint32_t*>(peer + MFH_DATA_OFFSET);
    for (uint32_t k = 0; k < waves; ++k) {
        const uint32_t first = k * wave, n = pages - first < wave ? pages - first : wave;
        const uint32_t tail = (first + n) % depth;
        if (!threadIdx.x) {
            ready = 0;
            for (uint32_t tries = 0; tries < 5000000; ++tries) {
                if (__hip_atomic_load(db + 4, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == tail) {
                    ready = 1;
                    break;
                }
            }
            if (!ready)
                w->report.timeout = k + 1;
            if (__hip_atomic_load(db + 5, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != first % depth)
                ++w->report.bad_db;
        }
        __syncthreads();
        if (!ready)
            return;
        for (uint32_t slot = threadIdx.x; slot < n; slot += blockDim.x) {
            const auto& cmd = sq[(first + slot) % depth];
            const uint64_t prp = MF_BAR_START + MFH_DATA_OFFSET + uint64_t(slot) * 4096;
            const uint64_t slba = MFH_RO_LBA + uint64_t(w->lba[first + slot]) * 8;
            if (cmd.opcode != 2 || cmd.nsid != 1 || cmd.cid != (first + slot) % 65535 ||
                cmd.prp1 != prp || cmd.prp2 || cmd.slba != slba || cmd.nlb != 7 || cmd.control ||
                cmd.flags || cmd.reserved || cmd.metadata || cmd.dsmgmt || cmd.reftag || cmd.apptag || cmd.appmask)
                atomicAdd(&w->report.bad_sqe, 1u);
        }
        for (uint32_t slot = 0; slot < n; ++slot) {
            const uint32_t block = uint32_t((sq[(first + slot) % depth].slba - MFH_RO_LBA) / 8);
            for (uint32_t j = threadIdx.x; j < words; j += blockDim.x)
                data[slot * words + j] = 0xb0000000u + (block << 10) + j;
        }
        __threadfence_system();
        __syncthreads();
        // CQ offsets determine phase. Reversed CIDs determine source slots.
        for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
            const uint32_t pos = first + j;
            const uint64_t phase = 1 ^ ((pos / depth) & 1u);
            const uint64_t cid = (first + n - 1 - j) % 65535;
            const uint64_t entry = tail | (2ull << 16) | (cid << 32) | (phase << 48);
            auto* out = reinterpret_cast<uint64_t*>(cq + pos % depth) + 1;
            __hip_atomic_store(out, entry, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        if (!threadIdx.x)
            w->report.done = k + 1;
    }
    return;
}

bool valid(const hcu::Link& q, const Work& result, const uint32_t* db, int kind) {
    const auto& r = result.report;
    const auto& t = q.stats;
    const auto& tm = result.timer;
    if (r.timeout || r.bad_db || r.bad_sqe || r.done != waves || q.fault != hcu::Fault::None ||
        q.pending.active || q.remaining || q.sq_tail != pages % depth || q.cq_head != q.sq_tail ||
        db[0] != q.sq_tail || db[1] != q.cq_head || q.next_cid != pages % 65535 ||
        q.cq_phase != (1 ^ ((pages / depth) & 1u)) || t.sqe_checks || t.writes || t.flushes ||
        t.reads != pages || t.sq_doorbells != waves || t.cq_doorbells != waves || t.hdp_flushes != waves)
        return false;
    if (kind >= 7 && kind <= 9 && (tm.ready != pages || tm.loops < tm.empty + waves))
        return false;
    for (const auto& s : result.results)
        if (s.code != IoCode::Success || s.nvme_sc || s.nvme_sct)
            return false;
    return true;
}

bool untouched(const uint32_t* p, size_t len) {
    return std::all_of(p, p + len, [](uint32_t x) { return x == poison; });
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
    hcu::Link* link = nullptr;
    uint32_t* app = nullptr;
    void *peer = nullptr, *db = nullptr;
    TRY(hipMalloc(&w, sizeof(Work)));
    TRY(hipMalloc(&link, sizeof(hcu::Link)));
    TRY(hipMalloc(&app, bytes));
    TRY(hipExtMallocWithFlags(&peer, PEER_BYTES, hipDeviceMallocUncached));
    TRY(hipExtMallocWithFlags(&db, MFH_PAGE, hipDeviceMallocUncached));
    const mfh_grant grant{MFH_RO_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, depth, 2, 4,
                          MFH_BLOCKS, MFH_READ_ONLY, pages};
    hcu::Link initial{};
    if (!hcu::bind_direct(initial, grant, peer, db, props.hdpMemFlushCntl, 2000000))
        return 4;

    auto input = std::make_unique<Work>();
    auto result = std::make_unique<Work>();
    std::vector<uint32_t> dst(pages), expected(count), actual(count + 2 * words);
    rp_order(input->lba, pages, RP_LBA_SEED);
    rp_order(dst.data(), pages, RP_DST_SEED);
    input->n = pages;
    input->batch = {link, {w->items, &w->n, pages}, w->results};
    for (uint32_t i = 0; i < pages; ++i) {
        const uint32_t block = input->lba[i], offset = dst[i] * words;
        input->items[i] = {block, reinterpret_cast<uint8_t*>(app + words + offset), 0};
        for (uint32_t j = 0; j < words; ++j)
            expected[offset + j] = 0xb0000000u + block * words + j;
    }
    auto* mem = static_cast<uint8_t*>(peer);
    auto* bells = static_cast<uint32_t*>(db);
    for (int kind = 0; kind <= 15; ++kind) {
        const bool sink = kind == 1 || kind == 8 || kind == 13;
        TRY(hipMemset(peer, 0, PEER_BYTES));
        TRY(hipMemset(mem + MFH_DATA_OFFSET, 0xcc, wave * MFH_PAGE));
        TRY(hipMemset(db, 0, MFH_PAGE));
        TRY(hipMemset(app, 0x3c, bytes));
        TRY(hipMemcpy(link, &initial, sizeof(initial), hipMemcpyHostToDevice));
        TRY(hipMemcpy(w, input.get(), sizeof(Work), hipMemcpyHostToDevice));
        TRY(hipDeviceSynchronize());
        controller<<<1, 64, 0, model>>>(w, mem, bells);
        TRY(hipGetLastError());
        if (rp::launch(kind, &w->batch, stream, &w->timer))
            return 5;
        TRY(hipStreamSynchronize(model));
        TRY(hipStreamSynchronize(stream));
        hcu::Link q{};
        uint32_t db_end[2]{};
        TRY(hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(result.get(), w, sizeof(Work), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(db_end, bells + 4, sizeof(db_end), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(actual.data(), app, bytes, hipMemcpyDeviceToHost));
        const auto* body = actual.data() + words;
        const bool data = sink ? untouched(body, count) : !std::memcmp(body, expected.data(), count * sizeof(uint32_t));
        const bool guards = untouched(actual.data(), words) && untouched(body + count, words);
        if (!valid(q, *result, db_end, kind) || !data || !guards) {
            const auto& r = result->report;
            std::fprintf(stderr, "FAIL mock kind=%d waves=%u timeout=%u bad_db=%u bad_sqe=%u fault=%u "
                         "tail=%u head=%u next_cid=%u data=%u guards=%u\n", kind, r.done, r.timeout,
                         r.bad_db, r.bad_sqe, unsigned(q.fault), q.sq_tail, q.cq_head, q.next_cid,
                         unsigned(data), unsigned(guards));
            return 6;
        }
    }
    TRY(hipFree(db));
    TRY(hipFree(peer));
    TRY(hipFree(app));
    TRY(hipFree(link));
    TRY(hipFree(w));
    TRY(hipStreamDestroy(model));
    TRY(hipStreamDestroy(stream));
    std::puts("PASS mock read kinds=0..15 pages_each=65537 waves_each=65 reverse_CQ=1 shuffled_LBA_dst=1 "
              "all_words=match sink_1_8_13=untouched guards=clean");
    return 0;
}
