// Offline host-client contract test only. No GPU/SSD runtime, device driver,
// hardware queue, DMA transfer, or device kernel is linked or emulated here.
#include "mflashkv/hcu.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <vector>

#ifdef NDEBUG
#error "This test requires assertions"
#endif

using namespace mflashkv;
namespace io = mflashkv::hcu;
namespace {
constexpr unsigned N = 8, D = 4, P = 32768, Page = 4096;
constexpr unsigned start(unsigned d) { return (d + 3) * 1048576; }
constexpr uint64_t capacity(unsigned d) { return (1ULL << 28) - 4096*d; }
thread_local unsigned gpu = N;
struct State {
    uint8_t* arena = nullptr;
    size_t bytes = 0;
    io::DeviceLink* link = nullptr;
    const IoBatch* pending = nullptr;
    unsigned batches = 0;
    std::array<unsigned char, P> seen{};
    bool contains(const void* ptr, size_t size) const {
        auto p = uintptr_t(ptr);
        return (p >= uintptr_t(arena) && size <= bytes && p - uintptr_t(arena) <= bytes-size) ||
            (link && ptr == link && size == sizeof(*link));
    }
};
State state[N][D];
unsigned arenas[N], streams[N];
std::vector<uint8_t> disks[D];
State& current(const void* p, size_t n) {
    assert(gpu < N);
    for (auto& c : state[gpu])
        if (c.contains(p,n)) return c;
    std::abort();
}
struct Stage { unsigned owner, pages, first; bool write; };
bool zero() { return !!std::getenv("MOCK_ZERO"); }
// An independent batch-by-batch oracle, indexed by calls observed per QID.
Stage oracle(unsigned g, unsigned batch) {
    if (zero()) {
        assert(batch < 8);
        return {g, P, 0, false};
    }
    if (batch < 64) return {g, P, 0, true};
    if (batch < 100) {
        if (!(g & 1)) {
            if (batch < 96) return {g, P/2, 64, true};
            return {(g+2)%N, P/2, 96, false};
        }
        if (batch < 68) return {(g+2)%N, P/2, 64, false};
        return {g, P/2, 68, true};
    }
    assert(batch < 156);
    unsigned offset = (batch-100) / 8;
    return {(g+1+offset)%N, P, 100+offset*8, false};
}
State& valid(const IoBatch* b, uint32_t n, hipStream_t stream) {
    assert(gpu < N && stream->gpu == gpu && n == 1);
    assert(stream->index < D);
    auto& c = state[gpu][stream->index];
    assert(c.link && c.contains(b, sizeof *b) && b->link == c.link);
    assert(c.contains(b->requests.count, sizeof(uint32_t)));
    return c;
}
void transfer(const IoBatch* b, bool write, unsigned d) {
    auto& c = state[gpu][d];
    unsigned width = *b->requests.count;
    if (!width) return;
    auto s = oracle(gpu, c.batches);
    assert(write == s.write && width == (write ? 512 : 4096));
    assert(b->requests.capacity == width);
    assert(c.contains(b->requests.items, width * sizeof(IoRequest)));
    assert(c.contains(b->results, width * sizeof(IoStatus)));
    if (c.batches == s.first) c.seen.fill(0);
    for (unsigned i = 0; i < width; ++i) {
        const auto& r = b->requests.items[i];
        assert(!r.lkey && c.contains(r.address, Page));
        assert(r.block_id / P == s.owner && r.block_id % P < s.pages);
        assert(!write || r.block_id/P == gpu);
        assert(!c.seen[r.block_id % P]);
        c.seen[r.block_id % P] = 1;
        auto* data = disks[d].data() + r.block_id * Page;
        const uint64_t expected = d * N * P + r.block_id + 1;
        uint64_t tag = 0;
        if (write) {
            std::memcpy(&tag, r.address, sizeof tag);
            assert(tag == expected);
            std::memcpy(data, r.address, Page);
        } else {
            std::memcpy(&tag, data, sizeof tag);
            assert(tag == (zero() ? 0 : expected));
            std::memcpy(r.address, data, Page);
            if (gpu == 4 && d == 2 && c.batches == (zero() ? 0u : 100u) && !i && std::getenv("MOCK_CORRUPT"))
                r.address[3792] ^= 0x80;  // silent corruption despite a good completion
        }
        b->results[i] = {IoCode::Success, 0, 0, 0};
    }
    if (++c.batches == s.first + s.pages/width)
        for (unsigned k = 0; k < s.pages; ++k) assert(c.seen[k] == 1);
    auto& stats = c.link->statistics;
    stats.batches++;
    stats.nvme_submitted += width + unsigned(write);
    if (!write) stats.data_reads += width;
    stats.sq_doorbells += write ? 2 : width/512;
    stats.cq_doorbells = stats.sq_doorbells;
    auto& pos = c.link->state.nvme;
    pos.sq_tail = pos.cq_head = stats.nvme_submitted % 1024;
    pos.cq_phase = 1 ^ ((stats.nvme_submitted/1024) & 1);
    pos.next_cid = stats.nvme_submitted % 65535;
}
} // namespace

// Simulate CPU affinity so hosts with fewer than 32 logical CPUs can
// still run all 32 worker threads in the original client.
extern "C" int __wrap_sched_getaffinity(pid_t, size_t bytes, cpu_set_t* mask) {
    assert(bytes == sizeof(cpu_set_t));
    CPU_ZERO(mask);
    for (unsigned i = 0; i < N*D; ++i) CPU_SET(i,mask);
    return 0;
}
extern "C" int __wrap_pthread_setaffinity_np(pthread_t, size_t bytes, const cpu_set_t* mask) {
    assert(bytes == sizeof(cpu_set_t) && CPU_COUNT(mask) == 1);
    return 0;
}

const char* hipGetErrorString(hipError_t) { return "RAM-only HIP mock"; }
hipError_t hipGetDeviceCount(int* n) { *n = N; return hipSuccess; }
hipError_t hipDeviceGetPCIBusId(char* p, int bytes, int g) {
    std::snprintf(p, bytes, "0000:%02x:00.0", 16 + g);
    return hipSuccess;
}
hipError_t hipSetDevice(int g) { assert(g >= 0 && g < int(N)); gpu = g; return hipSuccess; }
hipError_t hipDeviceSynchronize() { assert(gpu < N); return hipSuccess; }
hipError_t hipMalloc(void** p, size_t bytes) {
    assert(gpu < N && arenas[gpu] < D);
    auto& c = state[gpu][arenas[gpu]++];
    assert(!c.arena);
    c.arena = static_cast<uint8_t*>(std::aligned_alloc(4096, bytes));
    assert(c.arena);
    *p = c.arena;
    c.bytes = bytes;
    return hipSuccess;
}
hipError_t hipFree(void* p) {
    auto& c = current(p,1);
    assert(c.arena == p && !c.link);
    std::free(p);
    c.arena = nullptr;
    return hipSuccess;
}
hipError_t hipMemcpy(void* dst, const void* src, size_t n, hipMemcpyKind k) {
    current(k == hipMemcpyHostToDevice ? dst : src, n);
    std::memcpy(dst, src, n);
    return hipSuccess;
}
hipError_t hipMemset(void* p, int v, size_t n) {
    current(p, n);
    std::memset(p, v, n);
    return hipSuccess;
}
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned flags) {
    assert(flags == hipStreamNonBlocking);
    assert(gpu < N && streams[gpu] < D);
    *s = new MockStream{gpu,streams[gpu]++};
    return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t s) { assert(s->gpu == gpu); delete s; return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t s) { assert(s->gpu == gpu); return hipSuccess; }
namespace mflashkv::hcu {
int open_local_link(const LocalLinkOptions& o, IoLink* l) {
    unsigned index = o.index;
    assert(gpu == unsigned(o.gpu) && index < D && o.qid == gpu + 1);
    assert(o.first_block == start(index) && o.block_count == N*P && !state[gpu][index].link);
    if (disks[index].empty()) disks[index].resize(size_t(N)*P*Page);
    l->transport = LinkTransport::Local;
    l->remote.nvme = {index, 1, o.qid, 512, capacity(index), 1024, 1024, start(index), N*P};
    if (index == 1 && gpu == 2 && std::getenv("MOCK_BAD_QID"))
        l->remote.nvme.qid += 1;
    l->remote.memory.buffer_kind = MFLASHKV_BUFFER_HBM;
    auto* d = new DeviceLink{};
    l->resources = reinterpret_cast<detail::LinkResources*>(d);
    state[gpu][index].link = l->device = d;
    d->transport = l->transport;
    d->remote.memory = l->remote.memory;
    d->remote.nvme = l->remote.nvme;
    return 0;
}
int close_link(IoLink* l) {
    auto& c = state[gpu][l->remote.nvme.ssd_id];
    assert(c.link == l->device && !c.pending);
    if (std::getenv("MOCK_BAD_QID"))
        assert(!c.batches);
    else
        assert(c.batches == (zero() ? 8u : (std::getenv("MOCK_CORRUPT") ? 108u : 156u)));
    delete c.link;
    c.link = l->device = nullptr;
    l->resources = nullptr;
    return 0;
}
int submit_grouped_writes(const IoBatch* b, uint32_t n, hipStream_t s, WritePolicy p) {
    auto& c = valid(b,n,s);
    assert(!zero() && !c.pending && p == WritePolicy::BatchFlush);
    c.pending = b;
    return 0;
}
int finish_grouped_writes(const IoBatch* b, uint32_t n, hipStream_t s) {
    auto& c = valid(b,n,s);
    assert(c.pending == b);
    c.pending = nullptr;
    transfer(b, true, s->index);
    return 0;
}
int read_windowed_batches(const IoBatch* b, uint32_t n, hipStream_t s, uint32_t w) {
    auto& c = valid(b,n,s);
    assert(!c.pending && w == 512);
    transfer(b, false, s->index);
    return 0;
}
} // namespace mflashkv::hcu
