// One externally supervised, budgeted session. Use only with an independently
// backed up scratch window and a matching supervisor on a separate system disk.
#include "mflashkv/hcu_session.hpp"
#include "hcu_roundtrip.hpp"
#include "hcu_supervised.hpp"
#include <chrono>
#include <memory>

namespace {
using namespace rt;
using namespace supervised;
static_assert(HCU_DIRECT == 1 && HCU_SQE_CHECK == 1 && MFH_RW_LBA != 0);
using Clock = std::chrono::steady_clock;

struct Buffers {
    Bytes ref = Bytes(MFH_BLOCKS * MFH_PAGE);
    Bytes poison = Bytes(hcu::kMaxWave * MFH_PAGE);
    Bytes peer = Bytes(PEER_BYTES), shadow = Bytes(PEER_BYTES);
    Batch host{};
};

// A rejected Flush is terminal. Compare the HCU's latched word with later HBM
// snapshots, without consuming the CQE, ringing a doorbell or retrying I/O.
void inspect_flush(const hcu::Link& initial, const hcu::Link& q, const Bytes& prior) {
    if (q.fault != hcu::Fault::InvalidCompletion || q.cq_head >= MFH_DEPTH ||
        q.sq_tail != (q.cq_head + 1) % MFH_DEPTH || !q.stats.flushes || !monitored())
        return;
    const uint32_t pos = q.cq_head;
    const auto cq_offset = MFH_CQ_OFFSET + pos * sizeof(nvme::Completion);
    const auto sq_offset = MFH_SQ_OFFSET + pos * sizeof(nvme::Command);
    uint32_t prev[4]{}, sq[16]{};
    std::memcpy(prev, prior.data() + cq_offset, sizeof(prev));
    for (unsigned delay : {0u, 1000u, 10000u}) {
        if (delay)
            usleep(delay);
        uint32_t cq[4]{};
        if (!monitored() || hipMemcpy(cq, initial.hbm + cq_offset, sizeof(cq), hipMemcpyDeviceToHost) != hipSuccess)
            return;
        std::fprintf(stderr, "HBM CQ pos=%u delay_us=%u dw3=%08x dw2=%08x prior_dw3=%08x prior_dw2=%08x\n",
                     pos, delay, cq[3], cq[2], prev[3], prev[2]);
    }
    if (hipMemcpy(sq, initial.hbm + sq_offset, sizeof(sq), hipMemcpyDeviceToHost) != hipSuccess)
        return;
    std::fprintf(stderr, "HBM SQ pos=%u dw0=%08x dw1=%08x dw10=%08x dw11=%08x dw12=%08x "
                         "next_cid=%u phase=%u flushes=%llu\n", pos, sq[0], sq[1], sq[10], sq[11], sq[12],
                 q.next_cid, q.cq_phase, (unsigned long long)q.stats.flushes);
    for (int delta : {-2, -1, 1}) {
        const uint32_t idx = (pos + MFH_DEPTH + delta) % MFH_DEPTH;
        uint32_t cq[4]{};
        if (hipMemcpy(cq, initial.hbm + MFH_CQ_OFFSET + idx * sizeof(nvme::Completion),
                      sizeof(cq), hipMemcpyDeviceToHost) != hipSuccess)
            return;
        std::fprintf(stderr, "HBM nearby CQ pos=%u dw3=%08x dw2=%08x\n", idx, cq[3], cq[2]);
    }
    return;
}

bool run(hcu::Link* link, Batch* d, hipStream_t stream, Buffers& mem, uint32_t mode) {
    hcu::Link initial{}, q{};
    if (!link || hipMemcpy(&initial, link, sizeof(initial), hipMemcpyDeviceToHost) != hipSuccess ||
        !mfh_grant_ok(&initial.grant) || initial.grant.policy != mode || !initial.hbm || !initial.db ||
        !link_ok(initial, initial, 0, 0, 0, 0))
        return false;
    // Keep the stale-SQE discriminator in the supervised test only. This is
    // an unsubmitted, valid, LBA-free Flush, overwritten by pair 2's Flush.
    if (mode == MFH_BATCH_FLUSH) {
        nvme::Command marker{}, checked{};
        marker.cid = 0x5a5a;
        marker.nsid = 1;
        const auto offset = MFH_SQ_OFFSET + 5 * sizeof(marker);
        if (!monitored() ||
            hipMemcpy(initial.hbm + offset, &marker, sizeof(marker), hipMemcpyHostToDevice) != hipSuccess ||
            hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(&checked, initial.hbm + offset, sizeof(checked), hipMemcpyDeviceToHost) != hipSuccess ||
            std::memcmp(&checked, &marker, sizeof(marker)))
            return false;
        std::memcpy(mem.shadow.data() + offset, &marker, sizeof(marker));
    }
    auto& b = mem.host;
    uint32_t first = 0, pair = 0;
    for (uint32_t n : kPlan) {
        ++pair;
        for (bool write : {true, false}) {
            if (!monitored())
                return false;
            prepare(b, d, link, mem.ref, mem.poison, first, n, write);
            if (hipMemcpy(d, &b, sizeof(b), hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(initial.hbm + MFH_DATA_OFFSET, mem.poison.data(), n * MFH_PAGE,
                          hipMemcpyHostToDevice) != hipSuccess ||
                hipDeviceSynchronize() != hipSuccess || !permit())
                return false;
            auto start = Clock::now();
            auto submit = write ? hcu::write_submit : hcu::read_submit;
            auto wait = write ? hcu::write_wait : hcu::read_wait;
            if (submit(&d->batch, 1, stream) || wait(&d->batch, 1, stream) ||
                hipStreamSynchronize(stream) != hipSuccess)
                return false;
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
            uint32_t moved = 0;
            if (hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost) != hipSuccess ||
                q.fault != hcu::Fault::None || q.pending.active || !monitored() ||
                hipMemcpy(&b, d, sizeof(b), hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(mem.peer.data(), initial.hbm, PEER_BYTES, hipMemcpyDeviceToHost) != hipSuccess ||
                !verify(b, q, initial, mem.ref, mem.peer.data(), mem.shadow, first, n, pair, write, moved)) {
                std::fprintf(stderr, "FAIL pair=%u op=%c n=%u fault=%u tail=%u head=%u remaining=%u\n",
                             pair, write ? 'W' : 'R', n, unsigned(q.fault), q.sq_tail, q.cq_head, q.remaining);
                if (write && mode == MFH_BATCH_FLUSH)
                    inspect_flush(initial, q, mem.shadow);
                return false;
            }
            if (mode == MFH_BATCH_FLUSH && pair == 2 && write) {
                nvme::Completion cq{};
                std::memcpy(&cq, mem.peer.data() + MFH_CQ_OFFSET + 5 * sizeof(cq), sizeof(cq));
                std::printf("SQ[5] preset=0x5a5a CQ[5] cid=%u status=0x%x\n", unsigned(cq.cid), unsigned(cq.status));
            }
            std::printf("OK pair=%u op=%c n=%u tail=%u head=%u phase=%u next_cid=%u remaining=%u "
                        "reordered=%u host_us=%lld\n", pair, write ? 'W' : 'R', n, q.sq_tail, q.cq_head,
                        q.cq_phase, q.next_cid, q.remaining, moved, (long long)us);
            std::fflush(stdout);
        }
        first += n;
    }
    std::printf("mode=%u fault=%u reads=%llu writes=%llu flushes=%llu SQDB=%llu CQDB=%llu checks=%llu "
                "hdp=%llu remaining=%u\n", mode, unsigned(q.fault), (unsigned long long)q.stats.reads,
                (unsigned long long)q.stats.writes, (unsigned long long)q.stats.flushes,
                (unsigned long long)q.stats.sq_doorbells, (unsigned long long)q.stats.cq_doorbells,
                (unsigned long long)q.stats.sqe_checks, (unsigned long long)q.stats.hdp_flushes, q.remaining);
    return first == MFH_BLOCKS && !q.remaining && monitored();
}
} // namespace

int main(int argc, char** argv) {
    const rlimit limit{0, 0};
    if (argc != 3 || std::strcmp(argv[1], "--supervised-roundtrip") ||
        std::strlen(argv[2]) != 1 || argv[2][0] < '1' || argv[2][0] > '3' || setrlimit(RLIMIT_CORE, &limit))
        return 2;
    uint32_t mode = argv[2][0] - '0';
    auto mem = std::make_unique<Buffers>();
    if (!reference(mem->ref))
        return 3;
    fill(mem->peer, mode);
    if (mem->peer != mem->ref)
        return 3;
    Batch* d = nullptr;
    hipStream_t stream{};
    if (hipSetDevice(0) != hipSuccess || hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess ||
        hipMalloc(&d, sizeof(Batch)) != hipSuccess || !monitored())
        return 4;
    hcu::Session session;
    const int setup = session.open(budget(mode), 100000000, mode);
    if (session.retained())
        quarantine();
    const bool ok = !setup && run(session.link(), d, stream, *mem, mode);
    const int stop = session.close();
    if (session.retained())
        quarantine();
    std::printf("session_open=%d close=%d\n", setup, stop);
    if (!setup && !stop)
        std::puts("MFH_STOP confirmed");
    if (hipStreamDestroy(stream) != hipSuccess || hipFree(d) != hipSuccess || !ok || stop || !monitored())
        return 5;
    std::puts("PASS ROUNDTRIP QID=2 pairs=12 pages=2048 max_qd=1023 slot=match app=match guards=clean");
    return 0;
}
