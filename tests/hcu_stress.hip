// Stage 5.5. One supervised session, one explicit 1 GiB window, no SQE readback.
// All timing excludes preparation, supervision, D2H validation and reference checks.
#include "mflashkv/hcu_session.hpp"
#include "hcu_supervised.hpp"
#ifndef HCU_SCATTER_WRITE
#define HCU_SCATTER_WRITE 0
#endif
#if HCU_SCATTER_WRITE
#include "hcu_read_order.h"
#include "mflashkv/detail/hcu_queue.hpp"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <vector>

namespace {
using namespace mflashkv;
using namespace supervised;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
static_assert(HCU_DIRECT && !HCU_SQE_CHECK && MFH_STRESS_1G && MFH_ABI == 2 && MFH_RW_LBA);
static_assert(MFH_BLOCKS == 262144 && hcu::kMaxWave == 1023 && MFH_PAGE == 4096);
constexpr size_t window = size_t(MFH_BLOCKS) * MFH_PAGE;
constexpr std::array<uint32_t, 14> sizes{1,2,4,8,16,32,64,128,256,1024,4096,16384,65536,262144};
constexpr bool compare(uint32_t n) {
    return HCU_SCATTER_WRITE && (n == 64 || n == 256 || n == 1024 || n == 16384);
}
[[maybe_unused]] constexpr bool baseline(uint32_t n, uint32_t rep) {
    return compare(n) && (rep == 0 || rep == 3 || rep == 4);
}
constexpr uint32_t repeats(uint32_t n) {
    return n == MFH_BLOCKS ? 1 : n == 65536 ? 2 : compare(n) ? 6 : 3;
}
constexpr uint32_t waves(uint32_t n) { return (n + hcu::kMaxWave - 1) / hcu::kMaxWave; }
#if HCU_SCATTER_WRITE
constexpr uint32_t pages = 512445, pairs = 51, data_bells = 1098;
namespace d = hcu::detail;
static_assert(d::kWritePath == d::WritePath::Grouped);
template <bool Wait>
__global__ __launch_bounds__((Wait ? 512 : 32)) void hip_control(const IoBatch* batch) {
    __shared__ d::Scratch scratch;
    d::Group g{threadIdx.x,blockDim.x,&scratch};
    if constexpr (Wait) d::finish<d::WritePath::Hip>(*batch, Operation::Write, g);
    else d::issue<d::WritePath::Hip>(*batch, Operation::Write, g);
    return;
}
template <bool Wait>
int hip_enqueue(const IoBatch* batch, uint32_t n, hipStream_t stream) {
    if (n != 1 || !batch) return -EINVAL;
    hip_control<Wait><<<1,(Wait ? 512 : 32),0,stream>>>(batch);
    return hipGetLastError() == hipSuccess ? 0 : -EIO;
}
#else
constexpr uint32_t pages = 459261, pairs = 39, data_bells = 972;
#endif
static_assert([] {
    uint32_t p = 0, r = 0, b = 0;
    for (auto n : sizes) {
        p += repeats(n) * n;
        r += repeats(n);
        b += repeats(n) * waves(n) * 2;
    }
    return p == pages && r == pairs && b == data_bells && p * 2 + r <= MFH_MAX_BUDGET;
}());
constexpr uint32_t budget(uint32_t mode) {
    return 2 * pages + (mode == MFH_BATCH_FLUSH ? pairs : 0);
}

struct Control {
    IoBatch batch{};
    uint32_t count = 0;
};

struct Device {
    Control* d = nullptr;
    IoRequest* req = nullptr;
    IoStatus* status = nullptr;
    uint8_t* app = nullptr;
    hipStream_t stream = nullptr;
    bool init() {
        return hipSetDevice(0) == hipSuccess &&
               hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess &&
               hipMalloc(&d, sizeof(Control)) == hipSuccess &&
               hipMalloc(&req, sizeof(IoRequest) * MFH_BLOCKS) == hipSuccess &&
               hipMalloc(&status, sizeof(IoStatus) * MFH_BLOCKS) == hipSuccess &&
               hipMalloc(&app, window + 2 * MFH_PAGE) == hipSuccess &&
               hipMemset(app, 0xa5, window + 2 * MFH_PAGE) == hipSuccess &&
               hipDeviceSynchronize() == hipSuccess;
    }
    bool release() {
        bool ok = true;
        if (stream) ok &= hipStreamDestroy(stream) == hipSuccess;
        if (app) ok &= hipFree(app) == hipSuccess;
        if (req) ok &= hipFree(req) == hipSuccess;
        if (status) ok &= hipFree(status) == hipSuccess;
        if (d) ok &= hipFree(d) == hipSuccess;
        return ok;
    }
};

struct Host {
    Bytes final = Bytes(window), expected = Bytes(window), actual = Bytes(window);
    Bytes scratch = Bytes(PEER_BYTES);
    std::vector<IoRequest> req = std::vector<IoRequest>(MFH_BLOCKS);
    std::vector<IoStatus> status = std::vector<IoStatus>(MFH_BLOCKS);
#if HCU_SCATTER_WRITE
    std::vector<uint32_t> blocks = std::vector<uint32_t>(MFH_BLOCKS);
    std::vector<uint32_t> order = std::vector<uint32_t>(MFH_BLOCKS);
    bool shuffle() {
        rp_order(blocks.data(),MFH_BLOCKS,RP_LBA_SEED);
        std::vector<bool> seen(MFH_BLOCKS);
        for (uint32_t i = 0; i < MFH_BLOCKS; ++i) {
            const auto b = blocks[i];
            if (b >= MFH_BLOCKS || seen[b] ||
                (i && (b + 1 == blocks[i-1] || b == blocks[i-1] + 1))) return false;
            seen[b] = true;
        }
        return true;
    }
#endif
    uint32_t block(uint32_t i) const {
#if HCU_SCATTER_WRITE
        return blocks[i];
#else
        return i;
#endif
    }
    uint32_t slot(uint32_t i) const {
#if HCU_SCATTER_WRITE
        return order[i];
#else
        return i;
#endif
    }
    // Every pass changes even the overlapping prefix. The last pass matches
    // the independently generated full-window image on the supervisor.
    bool generate(uint32_t mode, uint32_t pair, uint32_t n) {
        const auto salt = (pairs - pair) * 0x01010101u;
#if HCU_SCATTER_WRITE
        rp_order(order.data(),n,RP_DST_SEED);
        std::vector<bool> used(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (order[i] >= n || used[order[i]]) return false;
            used[order[i]] = true;
        }
#endif
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t seed = (0x554b0000u ^ (mode << 24)) + block(i) * 0x85ebca6bu;
            auto* dest = expected.data() + size_t(slot(i)) * MFH_PAGE;
            for (uint32_t j = 0; j < 1024; ++j) {
                uint32_t word = seed ^ (j * 0x9e3779b9u) ^ salt;
#if HCU_SCATTER_WRITE
                // Keep the last full-window image independently reproducible
                // by the existing supervisor, mark every earlier 64 B sector.
                if (pair != pairs && !(j % 16)) word = (mode << 24) | (pair << 8) | (j / 16);
                if (pair != pairs && j % 16 == 1) word = block(i);
#endif
                std::memcpy(dest + 4*j, &word, sizeof(word));
            }
            if (pair == pairs && std::memcmp(dest,final.data()+size_t(block(i))*MFH_PAGE,MFH_PAGE))
                return false;
        }
        return (pair == pairs) == (n == MFH_BLOCKS);
    }
    bool check_fill(const uint8_t* ptr, size_t length, uint8_t value) {
        return length <= scratch.size() &&
               hipMemcpy(scratch.data(), ptr, length, hipMemcpyDeviceToHost) == hipSuccess &&
               std::all_of(scratch.begin(), scratch.begin() + length, [value](uint8_t b) { return b == value; });
    }
    bool check_data(Device& device, const hcu::Link& q, uint32_t n, bool write) {
        const size_t bytes = size_t(n) * MFH_PAGE;
        if (hipMemcpy(status.data(), device.status, n * sizeof(IoStatus), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(actual.data(), device.app + MFH_PAGE, bytes, hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (uint32_t i = 0; i < n; ++i) {
            auto& s = status[i];
            if (s.code != IoCode::Success || s.nvme_sc || s.nvme_sct ||
                std::memcmp(actual.data() + size_t(i) * MFH_PAGE, expected.data() + size_t(i) * MFH_PAGE, MFH_PAGE)) {
                std::fprintf(stderr, "BAD index=%u code=%u sc=%u sct=%u\n", i, unsigned(s.code),
                             unsigned(s.nvme_sc), unsigned(s.nvme_sct));
                return false;
            }
        }
        const auto last = (n - 1) % hcu::kMaxWave + 1;
        if (hipMemcpy(scratch.data(), q.hbm + MFH_DATA_OFFSET, size_t(last) * MFH_PAGE,
                      hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (uint32_t i = 0; i < last; ++i) {
            const auto id = slot(write ? n - last + i : last - 1 - i);
            if (std::memcmp(scratch.data() + size_t(i) * MFH_PAGE, expected.data() + size_t(id) * MFH_PAGE, MFH_PAGE))
                return false;
        }
        constexpr auto pad = MFH_DATA_OFFSET + hcu::kMaxWave * MFH_PAGE;
        constexpr auto end = MFH_CQ_OFFSET + MFH_CQ_BYTES;
        return check_fill(device.app, MFH_PAGE, 0xa5) &&
               check_fill(device.app + MFH_PAGE + bytes, MFH_PAGE, 0xa5) &&
               check_fill(q.hbm, MFH_DATA_OFFSET, 0) &&
               check_fill(q.hbm + pad, MFH_SQ_OFFSET - pad, 0) &&
               check_fill(q.hbm + end, PEER_BYTES - end, 0);
    }
};

struct Totals {
    uint32_t written = 0, read = 0, flushed = 0, bells = 0;
    bool valid(const hcu::Link& q, const hcu::Link& initial, uint32_t mode) const {
        const auto& t = q.stats;
        const auto commands = written + read + flushed;
        return mfh_grant_ok(&q.grant) && q.grant.policy == mode && q.grant.budget == budget(mode) &&
               !std::memcmp(&q.grant, &initial.grant, sizeof(q.grant)) && q.hbm && q.hbm == initial.hbm &&
               q.hdp && q.hdp == initial.hdp && q.db && q.db == initial.db &&
               q.block_count == MFH_BLOCKS && q.policy == hcu::direct_policy(mode) &&
               q.fault == hcu::Fault::None && !q.pending.active && q.remaining == budget(mode) - commands &&
               q.sq_tail == commands % MFH_DEPTH && q.cq_head == q.sq_tail && q.next_cid == commands % 65535 &&
               q.cq_phase == (1 ^ ((commands / MFH_DEPTH) & 1)) && !t.sqe_checks && t.hdp_flushes == bells &&
               t.sq_doorbells == bells && t.cq_doorbells == bells && t.writes == written &&
               t.reads == read && t.flushes == flushed;
    }
};

bool run(hcu::Link* link, Device& dev, Host& host, uint32_t mode) {
    hcu::Link initial{}, q{};
    Totals t{};
    if (!link || hipMemcpy(&initial, link, sizeof(initial), hipMemcpyDeviceToHost) != hipSuccess ||
        !t.valid(initial, initial, mode))
        return false;
    uint32_t pair = 0;
    for (auto n : sizes) {
        for (uint32_t rep = 0; rep < repeats(n); ++rep) {
            if (!monitored() || !host.generate(mode, ++pair, n))
                return false;
            for (bool write : {true, false}) {
                const size_t bytes = size_t(n) * MFH_PAGE;
                auto* dst = dev.app + MFH_PAGE;
                for (uint32_t i = 0; i < n; ++i) {
                    const auto id = write ? i : n - 1 - i;
                    host.req[i] = {host.block(id), dst + size_t(host.slot(id)) * MFH_PAGE, 0};
                }
                Control ctl{{link, {dev.req, &dev.d->count, n}, dev.status}, n};
                if (!monitored() ||
                    hipMemcpy(dev.d, &ctl, sizeof(ctl), hipMemcpyHostToDevice) != hipSuccess ||
                    hipMemcpy(dev.req, host.req.data(), n * sizeof(IoRequest), hipMemcpyHostToDevice) != hipSuccess ||
                    (write ? hipMemcpy(dst, host.expected.data(), bytes, hipMemcpyHostToDevice) :
                             hipMemset(dst, 0x3c, bytes)) != hipSuccess ||
                    hipMemset(initial.hbm + MFH_DATA_OFFSET, 0xcc, hcu::kMaxWave * MFH_PAGE) != hipSuccess ||
                    hipDeviceSynchronize() != hipSuccess || !permit())
                    return false;
                auto submit = write ? hcu::write_submit : hcu::read_submit;
                auto wait = write ? hcu::write_wait : hcu::read_wait;
#if HCU_SCATTER_WRITE
                if (write && baseline(n,rep)) {
                    submit = hip_enqueue<false>;
                    wait = hip_enqueue<true>;
                }
#endif
                const auto begin = Clock::now();
                if (submit(&dev.d->batch, 1, dev.stream) || wait(&dev.d->batch, 1, dev.stream) ||
                    hipStreamSynchronize(dev.stream) != hipSuccess)
                    return false;
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - begin).count();
                const bool flush = write && mode == MFH_BATCH_FLUSH;
                t.written += write ? n : 0;
                t.read += write ? 0 : n;
                t.flushed += flush;
                t.bells += waves(n) + unsigned(flush);
                if (hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost) != hipSuccess ||
                    !monitored() || !t.valid(q, initial, mode) || !host.check_data(dev, q, n, write)) {
                    std::fprintf(stderr, "FAIL pair=%u op=%c n=%u fault=%u tail=%u head=%u next_cid=%u "
                                  "remaining=%u hdp=%llu host_us=%lld\n", pair, write ? 'W' : 'R', n,
                                  unsigned(q.fault), q.sq_tail, q.cq_head, q.next_cid, q.remaining,
                                  (unsigned long long)q.stats.hdp_flushes, (long long)us);
                    return false;
                }
                std::printf("OK pair=%u op=%c n=%u waves=%u tail=%u phase=%u next_cid=%u remaining=%u "
                            "hdp=%u host_us=%lld\n", pair, write ? 'W' : 'R', n, waves(n), q.sq_tail,
                            q.cq_phase, q.next_cid, q.remaining, t.bells, (long long)us);
                std::fflush(stdout);
            }
        }
    }
    std::printf("mode=%u fault=0 reads=%u writes=%u flushes=%u SQDB=%u CQDB=%u checks=0 hdp=%u remaining=%u\n",
                mode, t.read, t.written, t.flushed, t.bells, t.bells, t.bells, q.remaining);
    return pair == pairs && t.read == pages && t.written == pages && !q.remaining && monitored();
}
} // namespace

int main(int argc, char** argv) {
    const rlimit limit{0, 0};
    if (argc != 3 || std::strcmp(argv[1], "--supervised-stress") ||
        std::strlen(argv[2]) != 1 || argv[2][0] < '1' || argv[2][0] > '3' || setrlimit(RLIMIT_CORE, &limit))
        return 2;
    const uint32_t mode = argv[2][0] - '0';
    Host host;
#if HCU_SCATTER_WRITE
    if (!host.shuffle()) return 3;
#endif
    if (!reference(host.final) || !host.generate(mode, pairs, MFH_BLOCKS))
        return 3;
    Device dev;
    if (!dev.init() || !monitored()) {
        dev.release();
        return 4;
    }
    hcu::Session session;
    const int setup = session.open(budget(mode), 100000000, mode);
    if (session.retained())
        quarantine();
    const bool ok = !setup && run(session.link(), dev, host, mode);
    const int stop = session.close();
    if (session.retained())
        quarantine();
    std::printf("session_open=%d close=%d\n", setup, stop);
    if (!setup && !stop)
        std::puts("MFH_STOP confirmed");
    if (!dev.release() || !ok || stop || !monitored())
        return 5;
#if HCU_SCATTER_WRITE
    std::puts("PASS SCATTER QID=2 pairs=51 pages=512445 max_qd=1023 max_batch=262144 app=match guards=clean");
#else
    std::puts("PASS STRESS QID=2 pairs=39 pages=459261 max_qd=1023 max_batch=262144 app=match guards=clean");
#endif
    return 0;
}
