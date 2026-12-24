// Stage 5.6. Supervised, read-only 1 GiB probe with a verified zero reference.
// Sink cases collect completions without delivering data to application pages.
#include "mflashkv/hcu_session.hpp"
#include "hcu_read_variants.hpp"
#include "hcu_read_order.h"
#include "hcu_supervised.hpp"
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <vector>

#if defined(HCU_WIDE_READ_SUBMIT) && HCU_WIDE_READ_SUBMIT
#error "The comparison probe requires the default 32-thread read_submit entry"
#endif

namespace {
using namespace mflashkv;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
static_assert(HCU_DIRECT && !HCU_SQE_CHECK && MFH_READ_1G && MFH_ABI == 3 && !MFH_RW_LBA);
static_assert(MFH_BLOCKS == 262144 && hcu::kMaxWave == 1023 && MFH_PAGE == 4096);
static_assert([] {
    uint64_t total = 0;
    for (const auto& c : rp::plan) {
        if (!c.n || c.n > MFH_BLOCKS || c.start > MFH_BLOCKS - c.n)
            return false;
        total += c.n;
    }
    return total && total == rp::budget && total <= MFH_MAX_BUDGET;
}());
constexpr size_t window = size_t(MFH_BLOCKS) * MFH_PAGE;
constexpr size_t slot_bytes = hcu::kMaxWave * MFH_PAGE;
constexpr uint32_t polls = 100000000;

struct Control {
    IoBatch batch{};
    uint32_t count = 0;
};

struct Device {
    Control* ctl = nullptr;
    IoRequest* req = nullptr;
    IoStatus* status = nullptr;
    uint8_t* app = nullptr;
    rp::Timing* timer = nullptr;
    hipStream_t stream = nullptr;

    bool init() {
        int khz = 0;
        return hipSetDevice(0) == hipSuccess &&
               hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0) == hipSuccess && khz == 25000 &&
               hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess &&
               hipMalloc(&ctl, sizeof(Control)) == hipSuccess &&
               hipMalloc(&req, MFH_BLOCKS * sizeof(IoRequest)) == hipSuccess &&
               hipMalloc(&status, MFH_BLOCKS * sizeof(IoStatus)) == hipSuccess &&
               hipMalloc(&timer, sizeof(rp::Timing)) == hipSuccess &&
               hipMalloc(&app, window + 2 * MFH_PAGE) == hipSuccess &&
               hipMemset(app, 0xa5, window + 2 * MFH_PAGE) == hipSuccess &&
               hipDeviceSynchronize() == hipSuccess;
    }
    bool release() {
        bool ok = true;
        if (stream) ok &= hipStreamDestroy(stream) == hipSuccess;
        if (app) ok &= hipFree(app) == hipSuccess;
        if (timer) ok &= hipFree(timer) == hipSuccess;
        if (status) ok &= hipFree(status) == hipSuccess;
        if (req) ok &= hipFree(req) == hipSuccess;
        if (ctl) ok &= hipFree(ctl) == hipSuccess;
        return ok;
    }
};

struct Host {
    Bytes ref = Bytes(window), actual = Bytes(window + 2 * MFH_PAGE);
    Bytes peer = Bytes(PEER_BYTES), poison = Bytes(4u << 20, 0x3c);
    std::vector<IoRequest> req = std::vector<IoRequest>(MFH_BLOCKS);
    std::vector<IoStatus> status = std::vector<IoStatus>(MFH_BLOCKS);
    std::vector<uint32_t> lba = std::vector<uint32_t>(MFH_BLOCKS), dest = std::vector<uint32_t>(MFH_BLOCKS);

    bool load() {
        rp_order(lba.data(), MFH_BLOCKS, RP_LBA_SEED);
        rp_order(dest.data(), MFH_BLOCKS, RP_DST_SEED);
        for (const auto* order : {&lba, &dest}) {
            std::vector<bool> seen(MFH_BLOCKS);
            for (size_t i = 0; i < MFH_BLOCKS; ++i) {
                const auto id = (*order)[i];
                if (id >= MFH_BLOCKS || seen[id] ||
                    (i && (id + 1 == (*order)[i - 1] || id == (*order)[i - 1] + 1)))
                    return false;
                seen[id] = true;
            }
        }
        // actual is zero-initialized and has not been used for D2H copies yet.
        return supervised::reference(ref) && !std::memcmp(ref.data(), actual.data(), window);
    }

    bool prepare(Device& d, hcu::Link* link, uint8_t* hbm, const rp::Case& c) {
        const size_t bytes = size_t(c.n) * MFH_PAGE;
        auto* dst = d.app + MFH_PAGE;
        for (uint32_t i = 0; i < c.n; ++i) {
            const auto j = c.start + i;
            req[i] = {lba[j], dst + size_t(dest[j]) * MFH_PAGE, 0};
        }
        Control ctl{{link, {d.req, &d.ctl->count, c.n}, d.status}, c.n};
        if (c.n != MFH_BLOCKS)
            for (uint32_t i = 0; i < c.n; ++i)
                if (hipMemset(req[i].address, 0x3c, MFH_PAGE) != hipSuccess)
                    return false;
        return hipMemcpy(d.ctl, &ctl, sizeof(ctl), hipMemcpyHostToDevice) == hipSuccess &&
               hipMemcpy(d.req, req.data(), c.n * sizeof(IoRequest), hipMemcpyHostToDevice) == hipSuccess &&
               hipMemset(d.status, 0xff, c.n * sizeof(IoStatus)) == hipSuccess &&
               hipMemset(d.timer, 0, sizeof(rp::Timing)) == hipSuccess &&
               (c.n != MFH_BLOCKS || hipMemset(dst, 0x3c, bytes) == hipSuccess) &&
               hipMemset(dst + window, 0xa5, MFH_PAGE) == hipSuccess &&
               hipMemset(hbm + MFH_DATA_OFFSET, 0xcc, slot_bytes) == hipSuccess &&
               hipDeviceSynchronize() == hipSuccess;
    }

    bool check_data(const Device& d, const hcu::Link& q, const rp::Case& c) {
        const size_t bytes = size_t(c.n) * MFH_PAGE;
        if (hipMemcpy(status.data(), d.status, c.n * sizeof(IoStatus), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (uint32_t i = 0; i < c.n; ++i) {
            const auto& s = status[i];
            if (s.code != IoCode::Success || s.nvme_sc || s.nvme_sct) {
                std::fprintf(stderr, "BAD index=%u code=%u sc=%u sct=%u\n", i, unsigned(s.code),
                             unsigned(s.nvme_sc), unsigned(s.nvme_sct));
                return false;
            }
        }
        if (c.n == MFH_BLOCKS) {
            if (hipMemcpy(actual.data(), d.app, bytes + 2 * MFH_PAGE, hipMemcpyDeviceToHost) != hipSuccess)
                return false;
        } else {
            if (hipMemcpy(actual.data(), d.app, MFH_PAGE, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(actual.data() + MFH_PAGE + bytes, d.app + MFH_PAGE + window, MFH_PAGE,
                          hipMemcpyDeviceToHost) != hipSuccess)
                return false;
            for (uint32_t i = 0; i < c.n; ++i)
                if (hipMemcpy(actual.data() + (size_t(i) + 1) * MFH_PAGE, req[i].address, MFH_PAGE,
                              hipMemcpyDeviceToHost) != hipSuccess)
                    return false;
        }
        const auto* app = actual.data() + MFH_PAGE;
        const auto guard = [](const uint8_t* p) {
            return std::all_of(p, p + MFH_PAGE, [](uint8_t b) { return b == 0xa5; });
        };
        if (!guard(actual.data()) || !guard(app + bytes))
            return false;
        if (c.sink) {
            for (size_t pos = 0; pos < bytes; pos += poison.size())
                if (std::memcmp(app + pos, poison.data(), std::min(bytes - pos, poison.size())))
                    return false;
        } else if (std::memcmp(app, ref.data(), bytes)) {
            return false;
        }

        // Check all slots touched by the case, including the final partial
        // wave. A zero reference is invariant under the two permutations.
        // Skip the actual SQ and CQ rings when inspecting the guard regions.
        constexpr size_t pad = MFH_DATA_OFFSET + slot_bytes, end = MFH_CQ_OFFSET + MFH_CQ_BYTES;
        const size_t used = std::min(bytes, slot_bytes);
        if (hipMemcpy(peer.data(), q.hbm, MFH_SQ_OFFSET, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(peer.data() + end, q.hbm + end, PEER_BYTES - end, hipMemcpyDeviceToHost) != hipSuccess ||
            std::memcmp(peer.data(), ref.data(), MFH_DATA_OFFSET + used) ||
            std::memcmp(peer.data() + pad, ref.data(), MFH_SQ_OFFSET - pad) ||
            std::memcmp(peer.data() + end, ref.data(), PEER_BYTES - end))
            return false;
        return std::all_of(peer.data() + MFH_DATA_OFFSET + used, peer.data() + pad,
                           [](uint8_t b) { return b == 0xcc; });
    }
};

struct Totals {
    uint32_t reads = 0, bells = 0;
    bool valid(const hcu::Link& q, const hcu::Link& initial) const {
        const auto& t = q.stats;
        return mfh_grant_ok(&q.grant) && q.grant.policy == MFH_READ_ONLY && q.grant.budget == rp::budget &&
               !std::memcmp(&q.grant, &initial.grant, sizeof(q.grant)) && q.hbm && q.hbm == initial.hbm &&
               q.hdp && q.hdp == initial.hdp && q.db && q.db == initial.db && q.poll_limit == polls &&
               q.block_count == MFH_BLOCKS && q.policy == hcu::direct_policy(MFH_READ_ONLY) &&
               q.fault == hcu::Fault::None && !q.pending.active && q.remaining == rp::budget - reads &&
               q.sq_tail == reads % MFH_DEPTH && q.cq_head == q.sq_tail && q.next_cid == reads % 65535 &&
               q.cq_phase == (1 ^ ((reads / MFH_DEPTH) & 1)) && !t.sqe_checks && t.hdp_flushes == bells &&
               t.sq_doorbells == bells && t.cq_doorbells == bells && !t.writes && t.reads == reads && !t.flushes;
    }
};

bool run(hcu::Link* link, Device& d, Host& host) {
    hcu::Link initial{}, q{};
    Totals t{};
    if (!link || hipMemcpy(&initial, link, sizeof(initial), hipMemcpyDeviceToHost) != hipSuccess ||
        !t.valid(initial, initial))
        return false;
    uint32_t i = 0;
    for (const auto& c : rp::plan) {
        ++i;
        if (!supervised::monitored() || !host.prepare(d, link, initial.hbm, c) || !supervised::permit())
            return false;
        const auto begin = Clock::now();
        if (rp::launch(c.kind, &d.ctl->batch, d.stream, d.timer) || hipStreamSynchronize(d.stream) != hipSuccess)
            return false;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - begin).count();
        rp::Timing tm{};
        t.reads += c.n;
        t.bells += (c.n + hcu::kMaxWave - 1) / hcu::kMaxWave;
        if (!supervised::monitored() || hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost) != hipSuccess ||
            !t.valid(q, initial) || hipMemcpy(&tm, d.timer, sizeof(tm), hipMemcpyDeviceToHost) != hipSuccess ||
            !host.check_data(d, q, c) || !supervised::monitored()) {
            std::fprintf(stderr, "FAIL i=%u id=%s n=%u fault=%u tail=%u head=%u next_cid=%u remaining=%u "
                         "hdp=%" PRIu64 " host_us=%lld\n", i, c.name, c.n, unsigned(q.fault), q.sq_tail,
                         q.cq_head, q.next_cid, q.remaining, q.stats.hdp_flushes, (long long)us);
            return false;
        }
        std::printf("OK i=%u id=%s n=%u random=%u sink=%u host_us=%lld post=%" PRIu64 " poll=%" PRIu64
                    " check=%" PRIu64 " copy=%" PRIu64 " other=%" PRIu64 " loops=%" PRIu64 " ready=%" PRIu64
                    " empty=%" PRIu64 "\n", i, c.name, c.n, 1u, unsigned(c.sink), (long long)us,
                    tm.post, tm.poll, tm.check, tm.copy, tm.other, tm.loops, tm.ready, tm.empty);
        std::fflush(stdout);
    }
    if (t.reads != rp::budget || q.remaining || !supervised::monitored())
        return false;
    std::printf("TOTAL reads=%u bells=%u hdp=%" PRIu64 " checks=0 writes=0 flushes=0 remaining=0\n",
                t.reads, t.bells, q.stats.hdp_flushes);
    return true;
}
} // namespace

int main(int argc, char** argv) {
    const rlimit limit{0, 0};
    if (argc != 2 || std::strcmp(argv[1], "--supervised-probe") || setrlimit(RLIMIT_CORE, &limit))
        return 2;
    Host host;
    if (!host.load())
        return 3;
    Device dev;
    if (!dev.init() || !supervised::monitored()) {
        dev.release();
        return 4;
    }
    hcu::Session session;
    const int setup = session.open(rp::budget, polls, MFH_READ_ONLY);
    if (session.retained())
        supervised::quarantine();
    const bool ok = !setup && run(session.link(), dev, host);
    const int stop = session.close();
    if (session.retained())
        supervised::quarantine();
    std::printf("session_open=%d close=%d\n", setup, stop);
    if (!setup && !stop)
        std::puts("MFH_STOP confirmed");
    if (!dev.release() || !ok || stop || !supervised::monitored())
        return 5;
    std::puts("PASS READ PROBE");
    return 0;
}
