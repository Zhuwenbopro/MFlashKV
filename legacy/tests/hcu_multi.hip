// Stage 5.3. One supervised read-only session, no binding, retry or device reset.
#include "mflashkv/hcu_session.hpp"
#include "hcu_multi.hpp"
#include "hcu_supervised.hpp"
#include <memory>

namespace {
using namespace multi;
using namespace supervised;
static_assert(HCU_DIRECT == 1 && HCU_SQE_CHECK == 1 && MFH_RW_LBA == 0);

struct Buffers {
    Bytes ref = Bytes(MFH_BLOCKS * MFH_PAGE);
    Bytes poison = Bytes(hcu::kMaxWave * MFH_PAGE);
    Bytes peer = Bytes(PEER_BYTES), shadow = Bytes(PEER_BYTES);
    Batch host{};
};

bool run(hcu::Link* link, Batch* d, hipStream_t stream, Buffers& mem) {
    hcu::Link initial{}, q{};
    if (!link || hipMemcpy(&initial, link, sizeof(initial), hipMemcpyDeviceToHost) != hipSuccess ||
        !mfh_grant_ok(&initial.grant) || initial.grant.policy != MFH_READ_ONLY ||
        initial.grant.budget != kBudget || !initial.hbm || !initial.db || !link_ok(initial, initial, 0, 0))
        return false;
    uint32_t base = 0, batch = 0, moved = 0;
    auto& b = mem.host;
    for (uint32_t n : kPlan) {
        ++batch;
        if (!monitored())
            return false;
        prepare(b, d, link, mem.ref, mem.poison, base, n);
        if (hipMemcpy(d, &b, sizeof(b), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(initial.hbm + MFH_DATA_OFFSET, mem.poison.data(), n * MFH_PAGE,
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipDeviceSynchronize() != hipSuccess || !permit())
            return false;
        if (hcu::read_submit(&d->batch, 1, stream) || hcu::read_wait(&d->batch, 1, stream) ||
            hipStreamSynchronize(stream) != hipSuccess ||
            hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        uint32_t reordered = 0;
        if (q.fault != hcu::Fault::None || q.pending.active || !monitored() ||
            hipMemcpy(&b, d, sizeof(b), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(mem.peer.data(), initial.hbm, PEER_BYTES, hipMemcpyDeviceToHost) != hipSuccess ||
            !verify(b, q, initial, mem.ref, mem.peer.data(), mem.shadow, base, n, batch, reordered)) {
            std::fprintf(stderr, "FAIL batch=%u n=%u base=%u fault=%u tail=%u head=%u remaining=%u\n",
                         batch, n, base, unsigned(q.fault), q.sq_tail, q.cq_head, q.remaining);
            return false;
        }
        base += n;
        moved += reordered;
        std::printf("OK batch=%u n=%u reads=%u tail=%u head=%u phase=%u next_cid=%u reordered=%u\n",
                    batch, n, base, q.sq_tail, q.cq_head, q.cq_phase, q.next_cid, reordered);
        std::fflush(stdout);
    }
    std::printf("fault=%u reads=%llu writes=%llu flushes=%llu SQDB=%llu CQDB=%llu checks=%llu "
                "remaining=%u reordered=%u\n", unsigned(q.fault), (unsigned long long)q.stats.reads,
                (unsigned long long)q.stats.writes, (unsigned long long)q.stats.flushes,
                (unsigned long long)q.stats.sq_doorbells, (unsigned long long)q.stats.cq_doorbells,
                (unsigned long long)q.stats.sqe_checks, q.remaining, moved);
    return base == kBudget && !q.remaining && monitored();
}
} // namespace

int main(int argc, char** argv) {
    const rlimit limit{0, 0};
    if (argc != 2 || std::strcmp(argv[1], "--supervised-multi-read") || setrlimit(RLIMIT_CORE, &limit))
        return 2;
    auto mem = std::make_unique<Buffers>();
    if (!reference(mem->ref))
        return 3;
    Batch* d = nullptr;
    hipStream_t stream{};
    if (hipSetDevice(0) != hipSuccess || hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess ||
        hipMalloc(&d, sizeof(Batch)) != hipSuccess || !monitored())
        return 4;
    hcu::Session session;
    const int setup = session.open(kBudget, 1000000, MFH_READ_ONLY);
    if (session.retained())
        quarantine();
    const bool ok = !setup && run(session.link(), d, stream, *mem);
    const int stop = session.close();
    if (session.retained())
        quarantine();
    std::printf("session_open=%d close=%d\n", setup, stop);
    if (!setup && !stop)
        std::puts("MFH_STOP confirmed");
    if (hipStreamDestroy(stream) != hipSuccess || hipFree(d) != hipSuccess || !ok || stop || !monitored())
        return 5;
    std::puts("PASS MULTI READ QID=2 pages=66560 batches=75 max_qd=1023 slot=match dst=match guards=clean");
    return 0;
}
