// One real sliding reader CTA and one private HBM controller CTA. No Session,
// device file, real doorbell mapping, or dereference of PRP/bus addresses.
#include "mflashkv/hcu_lab.hpp"
#include "hcu_slide.hpp"
#include "hcu_mock_controller.hpp"
#include "hcu_read_order.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>


namespace {
using namespace mflashkv;
using namespace hcu_mock;
struct Work {
    s57::Stats stats;
    s57::Time stamps[pages];
    uint32_t lba[pages], order[pages], cids[pages], retire[depth];
    Report report;
};

bool valid(const hcu::Link& q, const Work& w, const uint32_t* db, uint32_t qd, Injection inject) {
    const auto& r = w.report;
    const auto& s = w.stats;
    const auto& t = q.stats;
    if (r.stalled || r.bad_db || r.bad_sqe || r.early_reuse || t.sqe_checks || t.writes || t.flushes)
        return false;
    if (!positive(inject)) {
        // A live multi-wave snapshot may split the valid prefix. The CQE at
        // the duplicate offset itself must never be copied or acknowledged.
        const uint32_t allowed = inject == CrossDuplicate ? duplicate_pos : inject == Duplicate ? 1 : 0;
        const uint32_t emitted = inject == Timeout ? 0 : inject == CrossDuplicate ? duplicate_pos + 1 :
                                 inject == Duplicate ? 2 : 1;
        const bool expected = inject == Timeout ?
            (s.error == 4 && q.fault == hcu::Fault::Timeout) :
            (s.error == 3 && q.fault == hcu::Fault::InvalidCompletion);
        return expected && r.emitted == emitted && s.done <= allowed && s.issued == qd + s.done &&
               db[0] == s.issued % depth && db[1] == s.done % depth && q.sq_tail == db[0] && q.cq_head == db[1] &&
               q.cq_phase == 1 && t.reads == s.issued && t.hdp_flushes == s.sqdb;
    }
    if (s.error || s.issued != pages || s.done != pages || r.emitted != pages || !r.chunks ||
        (inject == Hole && s.burst <= 512) ||
        (qd > 1 && !r.reversed) || q.fault != hcu::Fault::None || q.pending.active || q.remaining ||
        q.sq_tail != pages % depth || q.cq_head != q.sq_tail || db[0] != q.sq_tail || db[1] != q.cq_head ||
        q.next_cid != pages % 65535 || q.cq_phase != (1 ^ ((pages / depth) & 1u)) ||
        !s.sqdb || !s.cqdb || t.reads != pages || t.sq_doorbells != s.sqdb ||
        t.cq_doorbells != s.cqdb || t.hdp_flushes != s.sqdb)
        return false;
    for (const auto& stamp : w.stamps)
        if (stamp.submit > stamp.cqe || stamp.cqe > stamp.done || !stamp.done)
            return false;
    return true;
}

bool check_injection(const Work& w, const uint32_t* actual) {
    // Error tests use identity destination order. Only acknowledged prefix
    // pages may change, including when SQ tail has wrapped during a refill.
    const uint32_t prefix = w.stats.done;
    if (prefix > duplicate_pos)
        return false;
    for (size_t j = 0; j < count + 2 * words; ++j) {
        const uint32_t expect = j >= words && j < (prefix + 1) * words ?
            0xb0000000u + w.lba[j / words - 1] * words + uint32_t(j % words) : poison;
        if (actual[j] != expect)
            return false;
    }
    return true;
}

bool check_app(const Work& w, const uint32_t* actual, uint32_t qd, bool scatter) {
    // For the slot-only control, replay actual assignment in SQ order. Each
    // slot should retain the last full page delivered to that slot.
    std::vector<uint32_t> last(depth, UINT32_MAX);
    for (uint32_t i = 0; i < pages; ++i) {
        const uint32_t slot = w.cids[i] & 1023u;
        if (slot >= qd || w.stamps[i].slot != slot ||
            (last[slot] != UINT32_MAX && w.stamps[last[slot]].done > w.stamps[i].submit) ||
            w.cids[i] != (last[slot] == UINT32_MAX ? slot : (w.cids[last[slot]] + depth) % (63 * depth)))
            return false;
        last[slot] = i;
    }
    const uint32_t delivered = scatter ? pages : qd;
    for (uint32_t i = 0; i < delivered; ++i) {
        const uint32_t req = scatter ? i : last[i];
        if (req == UINT32_MAX)
            return false;
        const uint32_t start = 0xb0000000u + w.lba[req] * words;
        for (uint32_t j = 0; j < words; ++j)
            if (actual[((scatter ? w.order[i] : i) + 1) * words + j] != start + j)
                return false;
    }
    const auto clean = [](uint32_t x) { return x == poison; };
    return std::all_of(actual, actual + words, clean) &&
           std::all_of(actual + (delivered + 1) * words, actual + count + 2 * words, clean);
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
    auto input = std::make_unique<Work>();
    auto result = std::make_unique<Work>();
    std::vector<uint32_t> actual(count + 2 * words);
    rp_order(input->lba, pages, RP_LBA_SEED);
    rp_order(input->order, pages, RP_DST_SEED);
    auto* mem = static_cast<uint8_t*>(peer);
    auto* bells = static_cast<uint32_t*>(db);
    struct Trial { uint32_t qd; bool scatter; Injection inject; };
    constexpr Trial trials[] = {
        {1,true,Good}, {16,true,Good}, {32,true,Good}, {64,true,Good}, {128,true,Good},
        {256,true,Good}, {512,true,Good}, {1023,true,Good}, {64,false,Good}, {1023,false,Good},
        {64,true,BadCid}, {64,true,BadQid}, {64,true,BadStatus}, {64,true,Duplicate}, {64,true,Timeout},
#if S58_PROBE
        {1023,true,Hole}, {1023,true,CrossDuplicate},
#endif
    };
    const auto run = [&](auto tag, const Trial& c) -> int {
        constexpr unsigned mode = decltype(tag)::value;
        hcu::Link q{};
        if (!hcu::bind_direct(q, grant, peer, db, props.hdpMemFlushCntl, 2000000))
            return 4;
        TRY(hipMemset(peer, 0, PEER_BYTES));
        TRY(hipMemset(mem + MFH_DATA_OFFSET, 0xcc, (depth - 1) * MFH_PAGE));
        TRY(hipMemset(db, 0, MFH_PAGE));
        TRY(hipMemset(app, 0x3c, bytes));
        TRY(hipMemcpy(link, &q, sizeof(q), hipMemcpyHostToDevice));
        TRY(hipMemcpy(w, input.get(), sizeof(Work), hipMemcpyHostToDevice));
        TRY(hipDeviceSynchronize());
        controller<Work><<<1, 64, 0, model>>>(w, mem, bells, c.qd, c.inject, Cursor{});
        TRY(hipGetLastError());
#if S58_PROBE
        s57::sliding<mode><<<1, 512, 0, stream>>>(link, c.qd, pages, w->lba,
#else
        s57::sliding<<<1, 512, 0, stream>>>(link, c.qd, pages, w->lba,
#endif
            reinterpret_cast<uint8_t*>(app + words), c.scatter, w->stamps, &w->stats,
            positive(c.inject) && c.scatter ? w->order : nullptr, c.inject == Timeout ? 2500000ull : 500000000ull);
        TRY(hipGetLastError());
        TRY(hipStreamSynchronize(model));
        TRY(hipStreamSynchronize(stream));
        uint32_t db_end[2]{};
        TRY(hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(result.get(), w, sizeof(Work), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(db_end, bells + 4, sizeof(db_end), hipMemcpyDeviceToHost));
        TRY(hipMemcpy(actual.data(), app, bytes, hipMemcpyDeviceToHost));
        const auto& r = result->report;
        const auto& s = result->stats;
        const bool data = positive(c.inject) ? check_app(*result, actual.data(), c.qd, c.scatter) :
            check_injection(*result, actual.data());
        if (!valid(q, *result, db_end, c.qd, c.inject) || !data ||
            std::memcmp(result->lba, input->lba, sizeof(input->lba)) ||
            std::memcmp(result->order, input->order, sizeof(input->order))) {
            std::fprintf(stderr, "FAIL mode=%u qd=%u scatter=%u inject=%u stalled=%u bad_db=%u bad_sqe=%u "
                         "reuse=%u emitted=%u err=%u issued=%u done=%u tail=%u head=%u data=%u\n",
                         mode, c.qd, unsigned(c.scatter), unsigned(c.inject), r.stalled, r.bad_db, r.bad_sqe,
                         r.early_reuse, r.emitted, s.error, s.issued, s.done, db_end[0], db_end[1], unsigned(data));
            return 6;
        }
        std::printf("OK qd=%u scatter=%u inject=%u err=%u emitted=%u chunks=%u reversed=%u SQDB=%u CQDB=%u",
                    c.qd, unsigned(c.scatter), unsigned(c.inject), s.error, r.emitted, r.chunks, r.reversed,
                    s.sqdb, s.cqdb);
        if (S58_PROBE) std::printf(" mode=%u done=%u burst=%u", mode, s.done, s.burst);
        std::putchar('\n');
        std::fflush(stdout);
        return 0;
    };
    const auto suite = [&](auto tag) {
        for (const auto& c : trials)
            if (const int rc = run(tag, c)) return rc;
        return 0;
    };
    if (const int rc = suite(std::integral_constant<unsigned, 0>{})) return rc;
#if S58_PROBE
    if (const int rc = suite(std::integral_constant<unsigned, 1>{})) return rc;
    if (const int rc = suite(std::integral_constant<unsigned, 2>{})) return rc;
    if (const int rc = suite(std::integral_constant<unsigned, 3>{})) return rc;
#endif
    TRY(hipFree(db));
    TRY(hipFree(peer));
    TRY(hipFree(app));
    TRY(hipFree(link));
    TRY(hipFree(w));
    TRY(hipStreamDestroy(model));
    TRY(hipStreamDestroy(stream));
#if S58_PROBE
    std::puts("PASS mock sliding modes=4 cases=68 per_mode=17 hole=1 duplicate512=1 pages_each=12281");
#else
    std::puts("PASS mock sliding scatter=8 slot_only=2 negative=5 pages_each=12281");
#endif
    return 0;
}
