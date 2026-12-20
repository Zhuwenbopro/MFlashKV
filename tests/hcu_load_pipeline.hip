// Replay the same groups of eight graphs as the continuous load. All media,
// queue storage and doorbells belong to this process. No Session or SSD.
#if !HCU_LOAD_MOCK
#error "The pipeline test only supports private HBM"
#endif
#define main private_main_512
#include "hcu_load.hip"
#undef main

namespace {
constexpr uint32_t width = 8;
static_assert(batches == 960 && batches % width == 0 && capacity == mixmock::capacity);

struct Pipeline : Test {
    hipStream_t drive = nullptr;
    mixmock::Work* work = nullptr;
    std::array<mixmock::Work, width> host{};
    uint32_t* media = nullptr;
    void *peer = nullptr, *db = nullptr;
    hcu::Link* link = nullptr;

    bool setup(uint32_t policy) {
        REQUIRE(plan(policy) && cycles == 2 && h->limit == 1920);
        HIP(hipSetDevice(0));
        char bus[64]{};
        hipDeviceProp_t props{};
        HIP(hipDeviceGetPCIBusId(bus, sizeof(bus), 0));
        HIP(hipGetDeviceProperties(&props, 0));
        REQUIRE(!strcasecmp(bus, MF_HCU_PCI) && !std::strncmp(props.gcnArchName, "gfx938", 6) &&
                props.warpSize == 64 && props.concurrentKernels && props.hdpMemFlushCntl);
        REQUIRE(init());
        HIP(hipStreamCreateWithFlags(&drive, hipStreamNonBlocking));
        HIP(hipMalloc(&work, sizeof(host)));
        HIP(hipMalloc(&link, sizeof(*link)));
        HIP(hipMalloc(&media, size_t(pages) * MFH_PAGE));
        HIP(hipExtMallocWithFlags(&peer, PEER_BYTES, hipDeviceMallocUncached));
        HIP(hipExtMallocWithFlags(&db, MFH_PAGE, hipDeviceMallocUncached));
        HIP(hipMemset(media, 0, size_t(pages) * MFH_PAGE));
        HIP(hipMemset(peer, 0, PEER_BYTES));
        HIP(hipMemset(db, 0, MFH_PAGE));
        const mfh_grant grant{MFH_RW_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, MFH_DEPTH,
                              MFH_QID, MFH_DB_STRIDE, pages, mode, allowance(mode)};
        REQUIRE(hcu::bind_direct(h->initial, grant, peer, db, props.hdpMemFlushCntl, 100000000));
        h->batch = {link, {w->req, &w->count, capacity}, w->result};
        h->app = app;
        HIP(hipMemcpy(link, &h->initial, sizeof(*link), hipMemcpyHostToDevice));
        HIP(hipMemcpy(w, h.get(), sizeof(Work), hipMemcpyHostToDevice));
        HIP(hipDeviceSynchronize());
        return state(link, {}, 0);
    }

    bool replay() {
        Counts done{};
        for (uint32_t first = 0; first < h->limit; first += width) {
            std::array<Step, width> steps{};
            for (uint32_t j = 0; j < width; ++j) {
                const auto s = steps[j] = step((first + j) % batches + 1);
                REQUIRE(s.count && s.count <= capacity && graphs[kind(s)]);
                host[j].report = {};
                for (uint32_t i = 0; i < s.count; ++i)
                    host[j].blocks[i] = layout.block(s, i);
            }
            HIP(hipMemcpy(work, host.data(), sizeof(host), hipMemcpyHostToDevice));
            // No intermediate synchronization or memory transfer between
            // launches. Each stream observes its own eight tasks in order.
            for (uint32_t j = 0; j < width; ++j) {
                const auto s = steps[j];
                mixmock::controller<<<1, 512, 0, drive>>>(
                    work + j, static_cast<uint8_t*>(peer), static_cast<uint32_t*>(db),
                    media, mode, done.total(), s.count, s.write);
                HIP(hipGetLastError());
                done.add(s, mode == MFH_BATCH_FLUSH);
            }
            for (const auto s : steps)
                HIP(hipGraphLaunch(graphs[kind(s)], stream));
            HIP(hipStreamSynchronize(stream));
            HIP(hipStreamSynchronize(drive));
            HIP(hipMemcpy(host.data(), work, sizeof(host), hipMemcpyDeviceToHost));
            uint32_t bells[2]{};
            HIP(hipMemcpy(bells, static_cast<uint32_t*>(db) + 4, sizeof(bells), hipMemcpyDeviceToHost));
            const bool valid = state(link, done, first + width);
            for (uint32_t j = 0; j < width; ++j) {
                const auto& r = host[j].report;
                Counts want{};
                want.add(steps[j], mode == MFH_BATCH_FLUSH);
                if (r.timeout || r.bad_db || r.bad_sqe || r.commands != want.total() || r.bells != want.bells) {
                    std::fprintf(stderr, "model seq=%u timeout=%u db=%u sqe=%u commands=%u bells=%u\n",
                                 first+j+1, r.timeout, r.bad_db, r.bad_sqe, r.commands, r.bells);
                    return false;
                }
            }
            REQUIRE(valid && bells[0] == done.total() % MFH_DEPTH && bells[1] == bells[0]);
        }
        REQUIRE(empty(0, MFH_DATA_OFFSET));
        REQUIRE(empty(MFH_DATA_OFFSET + hcu::kMaxWave * MFH_PAGE, MFH_SQ_OFFSET));
        REQUIRE(empty(MFH_CQ_OFFSET + MFH_CQ_BYTES, PEER_BYTES));
        HIP(hipMemcpy(h->trace, w->trace, h->limit * sizeof(Trace), hipMemcpyDeviceToHost));
        Counts expected{};
        for (uint32_t id = 0; id < h->limit; ++id) {
            const auto s = step(id % batches + 1);
            const auto& t = h->trace[id];
            expected.add(s, mode == MFH_BATCH_FLUSH);
            REQUIRE(t.seq == id + 1 && t.n == s.count && t.write == s.write &&
                    t.tail == expected.total() % MFH_DEPTH && t.cid == expected.total() % 65535 &&
                    t.hdp == expected.bells);
        }
        return true;
    }

    bool shutdown() {
        bool ok = retire();
        if (drive) {
            ok &= hipStreamSynchronize(drive) == hipSuccess;
            ok &= hipStreamDestroy(drive) == hipSuccess;
        }
        if (db) ok &= hipFree(db) == hipSuccess;
        if (peer) ok &= hipFree(peer) == hipSuccess;
        if (media) ok &= hipFree(media) == hipSuccess;
        if (link) ok &= hipFree(link) == hipSuccess;
        if (work) ok &= hipFree(work) == hipSuccess;
        return release() && ok;
    }
};
} // namespace

int main() {
    const rlimit lim{0, 0};
    if (setrlimit(RLIMIT_CORE, &lim)) return 2;
    for (uint32_t mode : {MFH_NORMAL, MFH_BATCH_FLUSH}) {
        Pipeline test;
        const bool passed = test.setup(mode) && test.replay();
        if (!test.shutdown() || !passed) return 5;
        std::printf("PASS PIPE mode=%u batches=%u\n", mode, test.h->limit);
        std::fflush(stdout);
    }
    return 0;
}
