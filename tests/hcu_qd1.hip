// A supervised, one-page READ only. No controller binding or recovery here.
// The private working directory and reference belong to the external supervisor.
#include "mflashkv/hcu_session.hpp"
#include <hip/hip_runtime.h>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/magic.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::hcu;
namespace {
static_assert(HCU_DIRECT == 1 && HCU_SQE_CHECK == 1 && MFH_RW_LBA == 0);
using Page = std::array<uint8_t, MFH_PAGE>;
struct Batch {
    IoBatch batch;
    IoRequest request;
    uint32_t count;
    IoStatus result;
    Page before, dest, after;
};

bool monitored() {
    struct stat s{};
    if (lstat("ABORT", &s) == 0 || errno != ENOENT)
        return false;
    int fd = open("monitor.pid", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0)
        return false;
    char pid[24]{};
    const auto n = read(fd, pid, sizeof(pid) - 1);
    close(fd);
    int p = 0;
    return n > 0 && std::sscanf(pid, "%d", &p) == 1 && p > 1 && !kill(p, 0) &&
           !lstat("monitor.ready", &s) && S_ISREG(s.st_mode) && !s.st_uid;
}

bool reference(Page& out) {
    struct stat s{};
    struct statfs fs{};
    if (getuid() || geteuid() || stat(".", &s) || s.st_uid || (s.st_mode & 0077) ||
        statfs(".", &fs) || fs.f_type != TMPFS_MAGIC || !monitored())
        return false;
    const int fd = open("ref.bin", O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        return false;
    const bool ok = !fstat(fd, &s) && S_ISREG(s.st_mode) && !s.st_uid && !(s.st_mode & 0077) &&
                    s.st_size == MFH_PAGE && read(fd, out.data(), out.size()) == MFH_PAGE;
    close(fd);
    return ok;
}

[[noreturn]] void quarantine() {
    std::fprintf(stderr, "QUARANTINE pid=%d retain HIP, peer and controller ownership\n", getpid());
    std::fflush(nullptr);
    for (;;)
        pause();
}

bool check_image(const Page& ref, const Batch& b, const io::Link& q, const io::Link& initial,
                 const std::vector<uint8_t>& peer) {
    const auto& t = q.stats;
    const auto& r = b.result;
    if (q.fault != io::Fault::None || q.pending.active || q.remaining || q.sq_tail != 1 ||
        q.cq_head != 1 || q.next_cid != 1 || q.cq_phase != 1 || t.reads != 1 || t.writes || t.flushes ||
        t.sq_doorbells != 1 || t.cq_doorbells != 1 || t.sqe_checks != 1 || q.hbm != initial.hbm ||
        q.db != initial.db || std::memcmp(&q.grant, &initial.grant, sizeof(q.grant)) ||
        r.code != IoCode::Success || r.nvme_sc || r.nvme_sct || b.count != 1)
        return false;
    nvme::Command expected{};
    expected.opcode = 2;
    expected.nsid = 1;
    expected.slba = MF_WINDOW_LBA;
    expected.nlb = 7;
    expected.prp1 = initial.grant.dma_base + MFH_DATA_OFFSET;
    nvme::Completion cq{};
    std::memcpy(&cq, peer.data() + MFH_CQ_OFFSET, sizeof(cq));
    if (std::memcmp(&expected, peer.data() + MFH_SQ_OFFSET, sizeof(expected)) ||
        cq.cid || cq.sq_id != 2 || cq.sq_head != 1 || cq.status != 1 ||
        std::memcmp(ref.data(), peer.data() + MFH_DATA_OFFSET, ref.size()) || b.dest != ref)
        return false;
    for (size_t i = 0; i < ref.size(); ++i)
        if (b.before[i] != 0xa5 || b.after[i] != 0x5a)
            return false;
    for (size_t i = 0; i < peer.size(); ++i)
        if (peer[i] && !(i >= MFH_DATA_OFFSET && i < MFH_DATA_OFFSET + MFH_PAGE) &&
            !(i >= MFH_SQ_OFFSET && i < MFH_SQ_OFFSET + sizeof(expected)) &&
            !(i >= MFH_CQ_OFFSET && i < MFH_CQ_OFFSET + sizeof(cq)))
            return false;
    return true;
}

bool read_once(io::Session& session, Batch* d, hipStream_t stream, const Page& ref,
               std::vector<uint8_t>& peer) {
    io::Link initial{}, q{};
    Batch b{};
    auto* link = session.link();
    if (!link || hipMemcpy(&initial, link, sizeof(initial), hipMemcpyDeviceToHost) != hipSuccess ||
        !mfh_grant_ok(&initial.grant) || initial.grant.policy != MFH_READ_ONLY ||
        initial.grant.budget != 1 || initial.remaining != 1 || initial.next_cid ||
        initial.sq_tail || initial.cq_head || initial.cq_phase != 1 || !initial.hbm || !initial.db)
        return false;
    b.count = 1;
    b.batch = {link, {&d->request, &d->count, 1}, &d->result};
    b.request = {0, reinterpret_cast<uint8_t*>(&d->dest), 0};
    b.before.fill(0xa5);
    b.after.fill(0x5a);
    Page poison{};
    for (size_t i = 0; i < ref.size(); ++i) {
        poison[i] = ref[i] ^ 0xff;
        b.dest[i] = ref[i] ^ 0x55;
    }
    if (hipMemcpy(d, &b, sizeof(b), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(initial.hbm + MFH_DATA_OFFSET, poison.data(), poison.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess || !monitored())
        return false;
    // Once submitted, always run the matching wait. There is no retry or second command.
    if (io::read_submit(&d->batch, 1, stream) || io::read_wait(&d->batch, 1, stream) ||
        hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(&b, d, sizeof(b), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    std::printf("fault=%u result=%u SC=%u SCT=%u reads=%llu SQDB=%llu CQDB=%llu checks=%llu\n",
                unsigned(q.fault), unsigned(b.result.code), unsigned(b.result.nvme_sc), unsigned(b.result.nvme_sct),
                (unsigned long long)q.stats.reads, (unsigned long long)q.stats.sq_doorbells,
                (unsigned long long)q.stats.cq_doorbells, (unsigned long long)q.stats.sqe_checks);
    if (q.fault != io::Fault::None || q.pending.active || !monitored() ||
        hipMemcpy(peer.data(), initial.hbm, peer.size(), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    return check_image(ref, b, q, initial, peer);
}
} // namespace

int main(int argc, char** argv) {
    const rlimit limit{0, 0};
    if (argc != 2 || std::strcmp(argv[1], "--supervised-qd1-read") || setrlimit(RLIMIT_CORE, &limit))
        return 2;
    Page ref{};
    if (!reference(ref))
        return 3;
    std::vector<uint8_t> peer(PEER_BYTES);
    Batch* d = nullptr;
    hipStream_t stream{};
    if (hipSetDevice(0) != hipSuccess || hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess ||
        hipMalloc(&d, sizeof(Batch)) != hipSuccess || !monitored())
        return 4;
    io::Session session;
    const int setup = session.open(1, 1000000, MFH_READ_ONLY);
    if (session.retained())
        quarantine();
    const bool ok = !setup && read_once(session, d, stream, ref, peer);
    const int stop = session.close();
    if (session.retained())
        quarantine();
    std::printf("session_open=%d close=%d\n", setup, stop);
    if (!setup && !stop)
        std::puts("MFH_STOP confirmed");
    if (hipStreamDestroy(stream) != hipSuccess || hipFree(d) != hipSuccess || !ok || stop || !monitored())
        return 5;
    std::puts("PASS QD1 READ QID=2 pages=1 bytes=4096 SQE=1 CQE=1 slot=match dst=match guards=clean");
    return 0;
}
