// Opt-in, destructive test for dedicated local HBM targets. See docs/hcu-batchflush.md.
// A separate supervisor owns backup, device lifecycle, native verification and recovery.
#include "write_plan.hpp"
#include "mflashkv/hcu.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace mflashkv;
namespace io = mflashkv::hcu;
using namespace write_bench;
constexpr unsigned Depth = 1024;
constexpr unsigned Q = 2, Width = 512, Step = Q * Width, Reps = 64, Rounds = 4;
constexpr unsigned Pages = Step * Reps, Qids[] = {2, 1};
constexpr size_t ImageBytes = size_t(B) * N, RoundBytes = size_t(B) * Pages;
static_assert(kBlockBytes == B && io::kQueueDepth >= Depth && Pages * Rounds == N);
static_assert(sizeof(unsigned) == 4 && std::chrono::steady_clock::is_steady);
struct alignas(4096) Arena {
    uint8_t data[Pages][B];
    IoRequest req[Pages];
    IoStatus res[Pages];
    IoBatch batches[Reps * Q];
    uint32_t count;
};
struct Sample {
    long long start = 0, end = 0;
};
struct Disk {
    Target target{};
    unsigned index = 0;
    int cpu = -1;
    ino_t ino = 0;
    dev_t dev = 0;
    const uint8_t* image = nullptr;
    Arena* a = nullptr;
    hipStream_t stream = nullptr;
    io::IoLink links[Q];
    std::vector<uint8_t> data;
    Sample samples[Reps]{};
};
void hipcheck(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(hipGetErrorString(e));
}
void check(int rc, const char* what) {
    if (rc)
        throw std::runtime_error(std::string(what) + " rc=" + std::to_string(rc));
}
void copy(void* dst, const void* src, size_t bytes, bool h2d = true) {
    hipcheck(hipMemcpy(dst, src, bytes, h2d ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost));
}
void not_cancelled() {
    require(access("CANCEL", F_OK) < 0 && errno == ENOENT, "cancelled");
}
long long nanos() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
std::vector<std::string> params(const char* name) {
    std::ifstream f(std::string("/sys/module/mflashkv_target/parameters/") + name);
    std::string line, p;
    require(bool(std::getline(f, line)) && !line.empty() && line.back() != ',', "module parameter");
    std::istringstream tokens(line);
    std::vector<std::string> v;
    while (std::getline(tokens, p, ','))
        v.push_back(p);
    return v;
}
void bind_inputs(Disk* disks, const Plan& plan) {
    not_cancelled();
    auto bdfs = params("bdfs"), serials = params("serials");
    require(bdfs.size() == plan.targets.size() && serials.size() == bdfs.size(), "wrong provisioned targets");
    for (unsigned j = 0; j < plan.targets.size(); ++j) {
        Disk& d = disks[j];
        d.target = plan.targets[j];
        d.index = target_index(d.target, bdfs, serials);
        int fd = int(d.target.fd);
        struct stat st{};
        const int flags = fcntl(fd, F_GETFL);
        require(flags >= 0 && (flags & O_ACCMODE) == O_RDONLY && fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                    st.st_size == off_t(ImageBytes),
                "bad pattern FD");
        d.ino = st.st_ino;
        d.dev = st.st_dev;
        for (unsigned k = 0; k < j; ++k)
            require(disks[k].ino != d.ino || disks[k].dev != d.dev, "duplicate pattern file");
        void* image = mmap(nullptr, ImageBytes, PROT_READ, MAP_PRIVATE, fd, 0);
        require(image != MAP_FAILED, "mmap");
        d.image = static_cast<const uint8_t*>(image);
        close(fd);
        d.data.resize(RoundBytes);
        std::fprintf(stderr, "TARGET disk=%u index=%u bdf=%s cpu=%d first_block=%llu\n", d.target.slot,
                     d.index, d.target.bdf.c_str(), d.cpu, (unsigned long long)d.target.first);
    }
}

void mark_started() {
    not_cancelled();
    // A failed run must go through recovery, never a second launch in the same directory.
    int fd = open("write.started", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    require(fd >= 0, "cannot create write.started (already attempted?)");
    require(close(fd) == 0, "close write.started");
}
void open_links(Disk& d) {
    for (unsigned q = 0; q < Q; ++q) {
        io::LocalLinkOptions opt;
        opt.gpu = 0;
        opt.index = d.index;
        opt.qid = Qids[q];
        opt.first_block = d.target.first;
        opt.block_count = N;
        auto& link = d.links[q];
        check(io::open_local_link(opt, &link), "open");
        const auto& nv = link.remote.nvme;
        require(link.device && link.transport == io::LinkTransport::Local &&
                    link.remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM && nv.qid == Qids[q] &&
                    nv.ssd_id == d.index && nv.nsid == 1 && nv.depth == Depth &&
                    nv.ns_lbas == d.target.ns_lbas && nv.lba_bytes == d.target.lba_bytes &&
                    nv.first_block == d.target.first && nv.block_count == N,
                "geometry");
    }
}
// Counts are per QID. Each dual-queue batch sends 512 writes and one
// namespace Flush on each QID; the reverse read has no extra command.
void audit(const Disk& d, unsigned wr, unsigned rd) {
    const unsigned reads = rd * Width, writes = wr * Width;
    const unsigned ops = reads + writes + wr, bells = rd + 2 * wr;
    for (unsigned q = 0; q < Q; ++q) {
        io::DeviceLink l{};
        copy(&l, d.links[q].device, sizeof l, false);
        const auto& c = l.state.nvme;
        const auto& s = l.statistics;
        require(l.remote.nvme.qid == Qids[q] && l.remote.nvme.ssd_id == d.index &&
                    l.remote.nvme.first_block == d.target.first && l.remote.nvme.block_count == N &&
                    !l.state.fault && !l.state.submit.count && !s.failures && s.data_reads == reads &&
                    s.nvme_submitted == ops && s.batches == wr + rd && s.sq_doorbells == bells &&
                    s.cq_doorbells == bells && c.cq_head == ops % Depth && c.sq_tail == c.cq_head &&
                    c.cq_phase == (1 ^ ((ops / Depth) & 1)) && c.next_cid == ops % 65535,
                "queue audit");
        if (wr == Rounds * Reps && rd == wr)
            std::fprintf(stderr, "disk=%u QID%u W=%u R=%u flush=%u SQ=CQ=%u\n", d.target.slot, Qids[q],
                         writes, reads, wr, bells);
    }
}
void issue_write(Disk& d, unsigned rep) {
    auto* b = d.a->batches + rep * Q;
    check(io::submit_grouped_writes(b, Q, d.stream, io::WritePolicy::BatchFlush), "submit grouped");
    check(io::finish_grouped_writes(b, Q, d.stream), "finish grouped");
    hipcheck(hipStreamSynchronize(d.stream));
}
void prepare(Disk& d, unsigned round, const std::vector<unsigned>& order, bool reverse) {
    not_cancelled();
    Arena* a = d.a;
    const unsigned base = (round - 1) * Pages;
    std::vector<IoRequest> req(Pages), actual(Pages);
    IoBatch batches[Reps * Q]{};
    for (unsigned i = 0; i < Pages; ++i) {
        const unsigned k = order.at(base + (reverse ? Pages - 1 - i : i));
        require(k < N, "block range");
        req[i] = {k, a->data[i], 0};
        if (!reverse)
            std::memcpy(d.data.data() + size_t(i) * B, d.image + size_t(k) * B, B);
    }
    for (unsigned b = 0; b < Reps * Q; ++b)
        batches[b] = {d.links[b % Q].device, {a->req + b * Width, &a->count, Width}, a->res + b * Width};
    copy(a->req, req.data(), sizeof(a->req));
    copy(a->batches, batches, sizeof batches);
    if (reverse)
        hipcheck(hipMemset(a->data, 0xa5, RoundBytes));
    else
        copy(a->data, d.data.data(), RoundBytes);
    hipcheck(hipMemset(a->res, 0, sizeof(a->res)));
    hipcheck(hipDeviceSynchronize());
    copy(actual.data(), a->req, sizeof(a->req), false);
    for (unsigned i = 0; i < Pages; ++i)
        require(actual[i].block_id == req[i].block_id && actual[i].address == req[i].address &&
                    !actual[i].lkey,
                "descriptor readback");
    if (round == 1 && !reverse) {
        // Load the HIP code object before timing. A zero request count never
        // posts an SQE, touches SSD data or consumes a slot.
        const unsigned zero = 0;
        copy(&a->count, &zero, sizeof zero);
        issue_write(d, 0);
        audit(d, 0, 0);
    }
    unsigned actual_count = 0;
    copy(&a->count, &Width, sizeof Width);
    copy(&actual_count, &a->count, sizeof actual_count, false);
    require(actual_count == Width, "count readback");
}
void check_status(const Disk& d, unsigned round, bool read) {
    std::vector<IoStatus> status(Pages);
    copy(status.data(), d.a->res, sizeof(d.a->res), false);
    for (unsigned i = 0; i < Pages; ++i) {
        const auto& s = status[i];
        if (s.code != IoCode::Success || s.nvme_sct || s.nvme_sc) {
            std::fprintf(stderr, "ERROR disk=%u round=%u read=%d i=%u code=%u sct=%u sc=%u\n", d.target.slot,
                         round, int(read), i, unsigned(s.code), unsigned(s.nvme_sct), unsigned(s.nvme_sc));
            throw std::runtime_error("I/O status");
        }
    }
}
// One pinned host worker per disk. No host synchronization between disks in
// the timed loop. Host CLOCK_MONOTONIC timestamps are comparable across workers.
void write_round(Disk* disks, unsigned nd) {
    std::atomic<unsigned> ready{0};
    std::atomic<bool> go{false}, failed{false};
    std::exception_ptr errors[MaxDisks]{};
    std::thread workers[MaxDisks];
    auto worker = [&](unsigned j) {
        try {
            Disk& d = disks[j];
            cpu_set_t cpus;
            CPU_ZERO(&cpus);
            CPU_SET(d.cpu, &cpus);
            check(pthread_setaffinity_np(pthread_self(), sizeof cpus, &cpus), "pin CPU");
            hipcheck(hipSetDevice(0));
            hipcheck(hipStreamSynchronize(d.stream));
            ready.fetch_add(1);
            while (!go.load() && !failed.load())
                std::this_thread::yield();
            for (unsigned i = 0; i < Reps; ++i) {
                if (failed.load())
                    return;
                not_cancelled();
                auto& t = d.samples[i];
                t.start = nanos();
                issue_write(d, i);
                t.end = nanos();
                require(t.end > t.start, "clock");
            }
        } catch (...) {
            errors[j] = std::current_exception();
            failed.store(true);
        }
    };
    try {
        for (unsigned j = 0; j < nd; ++j)
            workers[j] = std::thread(worker, j);
        while (ready.load() != nd && !failed.load())
            std::this_thread::yield();
        go.store(true);
    } catch (...) {
        failed.store(true);
        for (auto& w : workers)
            if (w.joinable())
                w.join();
        throw;
    }
    for (unsigned j = 0; j < nd; ++j)
        workers[j].join();
    for (auto& error : errors)
        if (error)
            std::rethrow_exception(error);
}
void readback(Disk& d, unsigned round, const std::vector<unsigned>& order) {
    prepare(d, round, order, true);
    for (unsigned i = 0; i < Reps; ++i) {
        not_cancelled();
        auto* b = d.a->batches + i * Q;
        check(io::submit_batches(b, Q, d.stream, Operation::Read), "read");
        check(io::finish_batches(b, Q, d.stream), "finish read");
    }
    hipcheck(hipStreamSynchronize(d.stream));
    check_status(d, round, true);
    audit(d, round * Reps, round * Reps);
    std::vector<uint8_t> got(RoundBytes);
    copy(got.data(), d.a->data, RoundBytes, false);
    for (unsigned i = 0; i < Pages; ++i)
        require(!std::memcmp(got.data() + size_t(i) * B, d.data.data() + size_t(Pages - 1 - i) * B, B),
                "reverse readback");
}
} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool probe = argc == 2 && !std::strcmp(argv[1], "--probe");
    if (!probe && !(argc == 2 && !std::strcmp(argv[1], "--write-scratch"))) {
        std::fprintf(stderr, "Usage: write_hbm_mq --probe | --write-scratch\n"
                             "WARNING: --write-scratch overwrites 1 GiB per target in armed.once. "
                             "External backup and recovery required.\n");
        return 2;
    }
    Disk disks[MaxDisks]{};
    bool device_selected = false;
    int rc = 0;
    try {
        Plan plan;
        if (!probe) {
            not_cancelled();
            std::ifstream file("armed.once");
            plan = read_plan(file);
        }
        const unsigned nd = probe ? MaxDisks : unsigned(plan.targets.size());
        int ng = 0;
        hipcheck(hipGetDeviceCount(&ng));
        require(ng == 1, "GPU count");
        hipcheck(hipSetDevice(0));
        device_selected = true;
        char pci[64]{};
        hipcheck(hipDeviceGetPCIBusId(pci, sizeof pci, 0));
        require(probe || !strcasecmp(pci, plan.hcu.c_str()), "wrong HCU");
        cpu_set_t mask;
        CPU_ZERO(&mask);
        require(!sched_getaffinity(0, sizeof mask, &mask), "affinity");
        std::vector<int> cpus;
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &mask))
                cpus.push_back(i);
        require(probe || cpus.size() >= nd, "one CPU needed per stream");
        for (unsigned j = 0; j < nd; ++j) {
            auto& d = disks[j];
            if (!probe)
                d.cpu = cpus[cpus.size() - j - 1];
            hipcheck(hipMalloc(reinterpret_cast<void**>(&d.a), sizeof(Arena)));
            hipcheck(hipStreamCreateWithFlags(&d.stream, hipStreamNonBlocking));
        }
        std::fprintf(stderr, "HCU %s streams=%u arena_bytes=%zu pages_per_disk=%u\n", pci, nd,
                     sizeof(Arena) * nd, N);
        if (!probe) {
            bind_inputs(disks, plan);
            std::ifstream f("order.bin", std::ios::binary);
            std::vector<unsigned> order(N), seen(N);
            f.read(reinterpret_cast<char*>(order.data()), N * sizeof(unsigned));
            require(bool(f) && f.peek() == EOF && !f.bad(), "order file");
            for (unsigned k : order)
                require(k < N && !seen[k]++, "page outside span or duplicated");
            mark_started();
            for (unsigned j = 0; j < nd; ++j)
                open_links(disks[j]);
            std::puts("disk,round,rep,first,count,start_ns,end_ns,write_ns");
            for (unsigned round = 1; round <= Rounds; ++round) {
                for (unsigned j = 0; j < nd; ++j)
                    prepare(disks[j], round, order, false);
                write_round(disks, nd);
                long long first = disks[0].samples[0].start, last = 0;
                for (unsigned j = 0; j < nd; ++j) {
                    auto& d = disks[j];
                    first = std::min(first, d.samples[0].start);
                    last = std::max(last, d.samples[Reps - 1].end);
                    check_status(d, round, false);
                    audit(d, round * Reps, (round - 1) * Reps);
                    for (unsigned k = 0; k < Reps; ++k) {
                        const auto& t = d.samples[k];
                        std::printf("%u,%u,%u,%u,%u,%lld,%lld,%lld\n", d.target.slot, round, k,
                                    (round - 1) * Pages + k * Step, Step, t.start, t.end, t.end - t.start);
                    }
                }
                std::fprintf(stderr, "WALL round=%u disks=%u bytes=%zu wall_ns=%lld\n", round, nd,
                             nd * RoundBytes, last - first);
                for (unsigned j = 0; j < nd; ++j) {
                    readback(disks[j], round, order);
                    std::fprintf(stderr, "VERIFIED disk=%u round=%u pages=%u total=%u\n",
                                 disks[j].target.slot, round, Pages, round * Pages);
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        rc = 1;
    }
    if (device_selected && hipDeviceSynchronize() != hipSuccess)
        rc = 2;
    for (auto& d : disks) {
        for (unsigned q = Q; q > 0; --q) {
            auto& link = d.links[q - 1];
            if (link.resources && io::close_link(&link))
                rc = 3;
        }
        if (d.stream && hipStreamDestroy(d.stream) != hipSuccess)
            rc = 4;
        if (d.a && hipFree(d.a) != hipSuccess)
            rc = 5;
        if (d.image && munmap(const_cast<uint8_t*>(d.image), ImageBytes))
            rc = 6;
    }
    if (std::fflush(stdout) != 0 || std::ferror(stdout))
        rc = 7;
    std::fprintf(stderr, "CLOSED rc=%d\n", rc);
    return rc;
}
