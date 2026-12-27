// Supervised 8 HCU x 4 SSD client. A separate supervisor must validate the offline
// ranges, take backups, own the target and restore through the native driver.
// --probe does not open the target. --read-zero never submits a write.
// --write-scratch FD0 FD1 FD2 FD3 requires 4 distinct read-only 1 GiB files.
// armed.once: eight HIP BDFs in ordinal order, then four rows in Target/FD
// order: slot bdf serial first_block ns_lbas. Block units are 4 KiB, LBAs 512 B.
#include "mflashkv/hcu.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::hcu;
namespace {
constexpr unsigned Cards = 8, Block = 4096, Total = 262144, PerCard = Total / Cards;
constexpr unsigned Disks = 4, Pairs = Cards * Disks, Guard = 1024;
constexpr unsigned WritePages = 512, ReadPages = 4096, Window = 512;
constexpr unsigned MaxBatches = PerCard / WritePages;
constexpr size_t ImageBytes = size_t(Block) * Total;
static_assert(kBlockBytes == Block && io::kQueueDepth == 1024 && Total == PerCard * Cards);
static_assert((PerCard / 2) % ReadPages == 0 && ReadPages % WritePages == 0);
static_assert(std::chrono::steady_clock::is_steady);

struct alignas(4096) Arena {
    uint8_t pages[PerCard][Block];
    IoRequest requests[PerCard];
    IoStatus results[PerCard];
    IoBatch batches[MaxBatches];
    uint32_t count;
};
struct Sample { long long begin, end; };
struct Target {
    unsigned slot = 0;
    std::string bdf, serial;
    uint64_t first = 0, lbas = 0;
    const uint8_t* image = nullptr;
    ino_t inode = 0;
    dev_t dev = 0;
};
using Targets = std::array<Target, Disks>;
struct Pair {
    unsigned gpu = 0, qid = 0, cpu = 0, index = 0;
    const Target* disk = nullptr;
    char bdf[64]{};
    hipStream_t stream = nullptr;
    Arena* a = nullptr;
    io::IoLink link;
    unsigned written = 0, read = 0, flushes = 0, batches = 0;
    Sample samples[MaxBatches]{};
};
using Team = std::array<Pair, Pairs>;
struct Plan {
    unsigned source, pages;
    bool write;
    unsigned width() const { return write ? WritePages : ReadPages; }
    unsigned reps() const { return pages / width(); }
};
enum class Phase { Zero, Write, Mixed, Cross };
const char* name(Phase p) {
    switch (p) {
    case Phase::Zero: return "zero";
    case Phase::Write: return "write";
    case Phase::Mixed: return "mixed";
    case Phase::Cross: return "cross";
    }
    throw std::runtime_error("phase");
}
Plan plan(Phase p, unsigned round, unsigned g) {
    if (p == Phase::Cross) return {(g + round) % Cards, PerCard, false};
    if (p == Phase::Mixed) {
        // Round 1: even cards re-write their own first half, odd cards
        // cross-read another odd card. Round 2 swaps the roles.
        bool write = (g % 2 == round - 1);
        return {write ? g : (g + 2) % Cards, PerCard / 2, write};
    }
    return {g, PerCard, p == Phase::Write};
}
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
void checked(int rc, const char* msg) {
    if (rc) throw std::runtime_error(std::string(msg) + " rc=" + std::to_string(rc));
}
void hc(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}
void upload(void* dst, const void* src, size_t bytes) {
    hc(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}
void download(void* dst, const void* src, size_t bytes) {
    hc(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost));
}
void active() {
    struct stat st{};
    require(lstat("CANCEL", &st) < 0 && errno == ENOENT, "cancelled");
}
long long nanos() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::string param(const char* name) {
    std::ifstream f(std::string("/sys/module/mflashkv_target/parameters/") + name);
    std::string line;
    require(bool(std::getline(f, line)) && f.peek() == EOF, "module parameter");
    return line;
}
void allocate(Team& cards, const Targets& disks, bool probe) {
    int count = 0;
    hc(hipGetDeviceCount(&count));
    require(count == int(Cards), "need 8 visible HCUs");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    require(!sched_getaffinity(0, sizeof mask, &mask), "CPU affinity");
    std::vector<unsigned> cpus;
    for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &mask)) cpus.push_back(i);
    require(!cpus.empty() && (probe || cpus.size() >= Pairs), "need 32 CPUs");
    for (unsigned i = 0; i < Pairs; ++i) {
        auto& c = cards[i];
        c.gpu = i % Cards;
        c.qid = c.gpu + 1;
        c.index = i / Cards;
        c.disk = &disks[c.index];
        c.cpu = cpus[cpus.size() - 1 - i % cpus.size()];
        hc(hipSetDevice(c.gpu));
        hc(hipDeviceGetPCIBusId(c.bdf, sizeof c.bdf, c.gpu));
        if (!c.index) {
            for (unsigned j = 0; j < i; ++j)
                require(strcasecmp(c.bdf, cards[j].bdf) != 0, "duplicate HCU BDF");
            std::fprintf(stderr, "HCU gpu=%u bdf=%s qid=%u streams=%u arena_bytes=%zu pages_per_disk=%u\n",
                         c.gpu, c.bdf, c.qid, Disks, Disks * sizeof(Arena), PerCard);
        } else require(!strcasecmp(c.bdf, cards[c.gpu].bdf), "unstable HIP identity");
        hc(hipMalloc(reinterpret_cast<void**>(&c.a), sizeof(Arena)));
        hc(hipStreamCreateWithFlags(&c.stream, hipStreamNonBlocking));
    }
}
uint64_t number(const std::string& s) {
    require(!s.empty() && s.find_first_not_of("0123456789") == std::string::npos, "invalid integer");
    return std::stoull(s);
}
void arm(const Team& cards, Targets& disks, bool zero) {
    active();
    require(param("queue_count") == "8", "need 8 queues per SSD");
    std::ifstream f("armed.once");
    std::string bdf, bdfs, serials;
    for (unsigned g = 0; g < Cards; ++g)
        require(bool(f >> bdf) && !strcasecmp(cards[g].bdf, bdf.c_str()), "HCU BDF/order");
    for (unsigned i = 0; i < Disks; ++i) {
        auto& d = disks[i];
        std::string slot, first, lbas;
        require(bool(f >> slot >> d.bdf >> d.serial >> first >> lbas), "missing target");
        require(number(slot) < 7, "invalid slot or system disk");
        d.slot = unsigned(number(slot));
        d.first = number(first);
        d.lbas = number(lbas);
        const uint64_t blocks = d.lbas / 8;
        require(d.first >= Guard && d.first < blocks && blocks - d.first >= Total + Guard,
                "test range and guards outside namespace");
        require(d.bdf.size() == 12 && d.bdf.find(',') == std::string::npos &&
                !d.serial.empty() && d.serial.find(',') == std::string::npos, "bad target identity");
        for (unsigned j = 0; j < i; ++j)
            require(disks[j].slot != d.slot && strcasecmp(disks[j].bdf.c_str(), d.bdf.c_str()) &&
                    disks[j].serial != d.serial, "duplicate target");
        if (i) { bdfs += ','; serials += ','; }
        bdfs += d.bdf;
        serials += d.serial;
        std::fprintf(stderr, "TARGET index=%u disk=%u bdf=%s first_block=%llu ns_lbas=%llu\n",
                     i, d.slot, d.bdf.c_str(), (unsigned long long)d.first, (unsigned long long)d.lbas);
    }
    require(!(f >> bdf) && f.eof(), "extra fields in armed.once");
    require(param("bdfs") == bdfs && param("serials") == serials, "target identity or order mismatch");
    struct stat st{};
    require(lstat("write.started", &st) < 0 && errno == ENOENT, "write already attempted");
    int fd = open(zero ? "read.started" : "write.started", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    require(fd >= 0 && close(fd) == 0, "session already attempted");
}
void pattern(Targets& disks, unsigned index, const char* argument) {
    const uint64_t value = number(argument);
    require(value > 2 && value < 1048576, "pattern FD");
    const int fd = int(value);
    struct stat st{};
    require(!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == off_t(ImageBytes) &&
            (fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY, "pattern must be a read-only 1 GiB file");
    for (unsigned i = 0; i < index; ++i)
        require(disks[i].dev != st.st_dev || disks[i].inode != st.st_ino, "duplicate pattern file");
    void* m = mmap(nullptr, ImageBytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    require(m != MAP_FAILED, "pattern mmap");
    auto& d = disks[index];
    d.dev = st.st_dev;
    d.inode = st.st_ino;
    d.image = static_cast<const uint8_t*>(m);
}
void check_geometry(const io::RemoteNvme& n, const Pair& c) {
    require(n.ssd_id == c.index && n.nsid == 1 && n.qid == c.qid && n.depth == 1024 &&
            n.buffer_slots == 1024 && n.lba_bytes == 512 && n.ns_lbas == c.disk->lbas &&
            n.first_block == c.disk->first && n.block_count == Total, "SSD geometry or QID");
}
void audit(const Pair& c) {
    io::DeviceLink link{};
    download(&link, c.link.device, sizeof link);
    check_geometry(link.remote.nvme, c);
    const auto& s = link.statistics;
    const auto& n = link.state.nvme;
    const unsigned ops = c.read + c.written + c.flushes;
    require(link.transport == io::LinkTransport::Local && link.remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM &&
            !link.state.fault && !link.state.submit.count && !s.failures && s.data_reads == c.read &&
            s.nvme_submitted == ops && s.batches == c.batches && n.sq_tail == ops % 1024 &&
            n.cq_head == n.sq_tail && n.cq_phase == (1 ^ ((ops / 1024) & 1)) &&
            n.next_cid == ops % 65535 && s.sq_doorbells >= c.batches + c.flushes &&
            s.cq_doorbells >= c.batches + c.flushes && s.sq_doorbells <= ops && s.cq_doorbells <= ops,
            "queue counters or state");
}
void connect(Pair& c) {
    active();
    hc(hipSetDevice(c.gpu));
    io::LocalLinkOptions o;
    o.gpu = c.gpu;
    o.index = c.index;
    o.qid = c.qid;
    // A QID is claimed once. Reads span the common scratch range. Write
    // descriptors are narrowed to this card and verified in HBM before issue.
    o.first_block = c.disk->first;
    o.block_count = Total;
    checked(io::open_local_link(o, &c.link), "open_local_link");
    check_geometry(c.link.remote.nvme, c);
    require(c.link.device && c.link.transport == io::LinkTransport::Local &&
            c.link.remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM, "HBM expected");
    audit(c);
    std::fprintf(stderr, "OPEN gpu=%u disk=%u qid=%u bdf=%s cpu=%u first=%llu pages=%u\n",
                 c.gpu, c.disk->slot, c.qid, c.bdf, c.cpu,
                 (unsigned long long)(c.disk->first + c.gpu * PerCard), PerCard);
}
void issue(const Pair& c, bool write, unsigned rep) {
    auto* batch = c.a->batches + rep;
    if (write) {
        checked(io::submit_grouped_writes(batch, 1, c.stream, io::WritePolicy::BatchFlush), "submit");
        checked(io::finish_grouped_writes(batch, 1, c.stream), "finish");
    } else {
        checked(io::read_windowed_batches(batch, 1, c.stream, Window), "windowed_read");
    }
    hc(hipStreamSynchronize(c.stream));
}
void prepare(Pair& c, Plan p, unsigned seed, const uint8_t* image, std::vector<uint8_t>& scratch) {
    active();
    hc(hipSetDevice(c.gpu));
    require(p.source < Cards && (!p.write || (image && p.source == c.gpu)) &&
            p.pages && p.pages <= PerCard && p.pages % p.width() == 0 &&
            p.reps() <= MaxBatches, "unsafe plan");
    auto* a = c.a;
    const unsigned base = p.source * PerCard;
    const size_t bytes = size_t(p.pages) * Block;
    if (p.write) {
        const auto* src = image + size_t(base) * Block;
        upload(a->pages, src, bytes);
        download(scratch.data(), a->pages, bytes);
        require(!std::memcmp(scratch.data(), src, bytes), "write data upload");
    } else {
        hc(hipMemset(a->pages, 0xa5, bytes));
    }
    hc(hipMemset(a->results, 0, p.pages * sizeof(IoStatus)));
    std::vector<unsigned> order(p.pages);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 rng(seed + c.index * Cards + c.gpu);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<IoRequest> req(p.pages);
    std::vector<IoBatch> batch(p.reps());
    for (unsigned i = 0; i < p.pages; ++i)
        req[i] = {base + order[i], a->pages[order[i]], 0};
    for (unsigned i = 0; i < p.reps(); ++i) {
        unsigned off = i * p.width();
        batch[i] = {c.link.device, {a->requests + off, &a->count, p.width()}, a->results + off};
    }
    upload(a->requests, req.data(), req.size() * sizeof(IoRequest));
    upload(a->batches, batch.data(), batch.size() * sizeof(IoBatch));
    if (!c.batches) {
        // Code-object warm-up. Empty counts never submit an NVMe command.
        const unsigned zero = 0;
        upload(&a->count, &zero, sizeof zero);
        issue(c, false, 0);
        if (image) issue(c, true, 0);
    }
    unsigned width = p.width(), got = 0;
    upload(&a->count, &width, sizeof width);
    hc(hipDeviceSynchronize());
    download(&got, &a->count, sizeof got);
    download(req.data(), a->requests, req.size() * sizeof(IoRequest));
    download(batch.data(), a->batches, batch.size() * sizeof(IoBatch));
    require(got == width, "count readback");
    std::vector<unsigned char> seen(p.pages, 0);
    for (unsigned i = 0; i < p.pages; ++i) {
        const auto& r = req[i];
        const unsigned k = order[i];
        require(k < p.pages && !seen[k]++ && r.block_id == base + k &&
                r.block_id < Total && (!p.write || r.block_id / PerCard == c.gpu) &&
                r.address == a->pages[k] && !r.lkey, "request or write range readback");
    }
    for (unsigned i = 0; i < batch.size(); ++i) {
        const auto& b = batch[i];
        require(b.link == c.link.device && b.requests.items == a->requests + i * width &&
                b.requests.capacity == width && b.requests.count == &a->count &&
                b.results == a->results + i * width, "batch readback");
    }
    audit(c);
}
void run(Team& cards, const std::array<Plan, Pairs>& plans) {
    std::atomic<unsigned> ready{0};
    std::atomic<bool> go{false}, failed{false};
    std::thread workers[Pairs];
    std::exception_ptr errors[Pairs]{};
    auto worker = [&](unsigned i) {
        try {
            Pair& c = cards[i];
            const auto p = plans[i];
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(c.cpu, &mask);
            checked(pthread_setaffinity_np(pthread_self(), sizeof mask, &mask), "affinity");
            hc(hipSetDevice(c.gpu));
            hc(hipStreamSynchronize(c.stream));
            active();
            ++ready;
            while (!go.load() && !failed.load()) std::this_thread::yield();
            for (unsigned b = 0; b < p.reps(); ++b) {
                if (failed.load()) return;
                active();
                auto& t = c.samples[b];
                t.begin = nanos();
                issue(c, p.write, b);
                t.end = nanos();
                require(t.end > t.begin, "timing");
            }
        } catch (...) {
            errors[i] = std::current_exception();
            failed.store(true);
        }
    };
    try {
        for (unsigned i = 0; i < Pairs; ++i) workers[i] = std::thread(worker, i);
        while (ready.load() != Pairs && !failed.load()) std::this_thread::yield();
        go.store(true);
    } catch (...) {
        failed.store(true);
        for (auto& w : workers) if (w.joinable()) w.join();
        throw;
    }
    for (auto& w : workers) w.join();
    for (auto& e : errors) if (e) std::rethrow_exception(e);
}
void verify(Pair& c, Plan p, const uint8_t* image, std::vector<uint8_t>& scratch) {
    hc(hipSetDevice(c.gpu));
    std::vector<IoStatus> res(p.pages);
    download(res.data(), c.a->results, res.size() * sizeof(IoStatus));
    for (unsigned i = 0; i < p.pages; ++i) {
        const auto& s = res[i];
        if (s.code != IoCode::Success || s.nvme_sct || s.nvme_sc) {
            std::fprintf(stderr, "STATUS gpu=%u disk=%u pos=%u code=%u sct=%u sc=%u\n",
                         c.gpu, c.disk->slot, i, unsigned(s.code), unsigned(s.nvme_sct), unsigned(s.nvme_sc));
            throw std::runtime_error("I/O status");
        }
    }
    c.batches += p.reps();
    if (p.write) {
        c.written += p.pages;
        c.flushes += p.reps();
    } else {
        c.read += p.pages;
        const size_t bytes = size_t(p.pages) * Block;
        download(scratch.data(), c.a->pages, bytes);
        const uint8_t zeros[Block]{};
        for (unsigned i = 0; i < p.pages; ++i) {
            const unsigned k = p.source * PerCard + i;
            auto* actual = scratch.data() + size_t(i) * Block;
            const auto* expect = image ? image + size_t(k) * Block : zeros;
            if (std::memcmp(actual, expect, Block)) {
                size_t bad = 0;
                for (unsigned j = 0; j < Block; ++j) bad += (actual[j] != expect[j]);
                std::fprintf(stderr, "MISMATCH gpu=%u disk=%u source=%u block=%llu bad_bytes=%zu\n",
                             c.gpu, c.disk->slot, p.source, (unsigned long long)(c.disk->first + k), bad);
                throw std::runtime_error("read verification");
            }
        }
    }
    audit(c);
}
void phase(Team& cards, Phase kind, unsigned round, std::vector<uint8_t>& scratch) {
    std::array<Plan, Pairs> plans{};
    for (unsigned i = 0; i < Pairs; ++i) {
        auto& c = cards[i];
        const auto* image = c.disk->image;
        require((kind == Phase::Zero) == !image, "read-only mode");
        auto p = plans[i] = plan(kind, round, c.gpu);
        require(!p.write || image, "read-only mode");
        prepare(c, p, 20261227u + 1000u * unsigned(kind) + round * Pairs, image, scratch);
    }
    // No host-to-device payload transfers overlap any measured I/O.
    std::fprintf(stderr, "BEGIN phase=%s round=%u\n", name(kind), round);
    run(cards, plans);
    long long start = cards[0].samples[0].begin, end = 0;
    unsigned total = 0;
    for (unsigned i = 0; i < Pairs; ++i) {
        auto& c = cards[i];
        const auto p = plans[i];
        verify(c, p, c.disk->image, scratch);
        total += p.pages;
        start = std::min(start, c.samples[0].begin);
        end = std::max(end, c.samples[p.reps()-1].end);
        std::fprintf(stderr, "VERIFIED phase=%s round=%u gpu=%u disk=%u qid=%u op=%c source=%u pages=%u W=%u R=%u flush=%u\n",
                     name(kind), round, c.gpu, c.disk->slot, c.qid, p.write ? 'W' : 'R', p.source, p.pages,
                     c.written, c.read, c.flushes);
    }
    // Commit a round only after all 32 streams have passed.
    for (unsigned i = 0; i < Pairs; ++i) {
        const auto& c = cards[i];
        const auto p = plans[i];
        for (unsigned b = 0; b < p.reps(); ++b) {
            const auto& t = c.samples[b];
            std::printf("%s,%u,%u,%u,%u,%c,%u,%u,%u,%lld,%lld\n", name(kind), round, c.gpu, c.disk->slot,
                        c.qid, p.write ? 'W' : 'R', p.source, b, p.width(), t.begin, t.end);
        }
    }
    require(!fflush(stdout) && !ferror(stdout), "write CSV");
    std::fprintf(stderr, "WALL phase=%s round=%u pages=%u wall_ns=%lld\n", name(kind), round, total, end-start);
    active();
}
} // namespace

int main(int argc, char** argv) {
    Targets disks{};
    Team cards{};
    int rc = 0;
    try {
        const bool probe = argc == 2 && !std::strcmp(argv[1], "--probe");
        const bool zero = argc == 2 && !std::strcmp(argv[1], "--read-zero");
        const bool write = argc == 2 + int(Disks) && !std::strcmp(argv[1], "--write-scratch");
        require(probe || zero || write, "expected --probe, --read-zero or --write-scratch FD0 FD1 FD2 FD3");
        allocate(cards, disks, probe);
        if (!probe) {
            if (write)
                for (unsigned i = 0; i < Disks; ++i) pattern(disks, i, argv[2+i]);
            arm(cards, disks, zero);
            std::vector<uint8_t> scratch(size_t(PerCard) * Block);
            for (auto& c : cards) connect(c);
            std::puts("phase,round,gpu,disk,qid,op,source,rep,pages,start_ns,end_ns");
            if (zero) {
                phase(cards, Phase::Zero, 1, scratch);
            } else {
                phase(cards, Phase::Write, 1, scratch);
                for (unsigned r = 1; r <= 2; ++r) phase(cards, Phase::Mixed, r, scratch);
                for (unsigned r = 1; r < Cards; ++r) phase(cards, Phase::Cross, r, scratch);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        rc = 1;
    }
    for (auto& c : cards) {
        if (!c.a) continue;
        if (hipSetDevice(c.gpu) != hipSuccess || hipDeviceSynchronize() != hipSuccess) rc = 2;
    }
    for (auto& c : cards) {
        if (!c.a) continue;
        if (hipSetDevice(c.gpu) != hipSuccess) { rc = 2; continue; }
        if (c.link.resources && io::close_link(&c.link)) rc = 3;
        if (c.stream && hipStreamDestroy(c.stream) != hipSuccess) rc = 4;
        if (hipFree(c.a) != hipSuccess) rc = 5;
    }
    for (auto& d : disks)
        if (d.image && munmap(const_cast<uint8_t*>(d.image), ImageBytes)) rc = 6;
    std::fprintf(stderr, "CLOSED rc=%d\n", rc);
    return rc;
}
