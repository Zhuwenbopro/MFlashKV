// Run only against a simulated namespace in private HBM. No controller, BAR or driver setup.
#include <hip/hip_runtime.h>
#include "mflashkv/hcu.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace io = mflashkv::hcu;
using namespace mflashkv;

// Deliberately independent of the implementation's wave and CID arithmetic.
constexpr uint32_t depth = 1024, capacity = 1026, blocks = 2048, first_cid = 65000;
constexpr size_t page = 4096, bytes = capacity * page;
#if HCU_SQE_CHECK
constexpr bool debug_sqe = true;
#else
constexpr bool debug_sqe = false;
#endif

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void hip_check(hipError_t rc, const char* name) {
    if (rc != hipSuccess)
        throw std::runtime_error(std::string(name) + ": " + hipGetErrorString(rc));
}
#define HIP(call) hip_check((call), #call)

struct Free {
    void operator()(void* p) const { (void)hipFree(p); }
};
template <class T> std::unique_ptr<T, Free> allocate(size_t n = 1, bool uncached = false) {
    void* p = nullptr;
    if (uncached)
        HIP(hipExtMallocWithFlags(&p, n * sizeof(T), hipDeviceMallocUncached));
    else
        HIP(hipMalloc(&p, n * sizeof(T)));
    return std::unique_ptr<T, Free>(static_cast<T*>(p));
}

struct Input {
    uint32_t count;
    IoBatch write, read;
    IoRequest src[capacity], dst[capacity];
    IoStatus written[capacity], loaded[capacity];
};

// Compare the SQ image left by each replay, including commands on both sides of a wrap.
struct Expected {
    struct Entry {
        uint32_t opcode = 0, cid = 0, control = 0;
    };
    std::array<Entry, depth> sq{};
    uint64_t requests = 0, waves = 0, flushes = 0, cmds = 0;
    void add(uint32_t opcode, uint32_t control = 0) {
        sq[cmds % depth] = {opcode, uint32_t((first_cid + cmds) % 65535), control};
        ++cmds;
        return;
    }
    void advance(uint32_t n, io::WritePolicy policy) {
        requests += n;
        waves += (n + depth - 2) / (depth - 1);
        for (uint32_t j = 0; j < n; ++j)
            add(1, policy == io::WritePolicy::Fua ? (1u << 14) : 0);
        if (n && policy == io::WritePolicy::BatchFlush) {
            add(0);
            ++flushes;
        }
        for (uint32_t j = 0; j < n; ++j)
            add(2);
        return;
    }
    void verify(const io::Link& q, const nvme::Command* ring) const {
        check(q.fault == io::Fault::None && !q.pending.active, "link fault or incomplete wait");
        check(q.sq_tail == cmds % depth && q.cq_head == cmds % depth, "SQ/CQ position");
        check(q.cq_phase == (1u ^ ((cmds / depth) & 1u)), "CQ phase");
        check(q.next_cid == (first_cid + cmds) % 65535, "CID wrap");
        const auto& s = q.stats;
        check(s.reads == requests && s.writes == requests && s.flushes == flushes, "command counters");
        check(s.sq_doorbells == 2 * waves + flushes && s.cq_doorbells == s.sq_doorbells, "doorbells");
        check(s.sqe_checks == (debug_sqe ? cmds : 0), "debug SQE check count");
        for (uint32_t j = 0; j < depth; ++j)
            check(ring[j].cid == sq[j].cid && ring[j].opcode == sq[j].opcode &&
                      ring[j].control == sq[j].control,
                  "SQ command ID, opcode or FUA mismatch");
        return;
    }
};

void run(io::WritePolicy policy, const char* label) {
    auto storage = allocate<io::Storage>(1, true);
    auto media = allocate<uint8_t>(blocks * page);
    auto src = allocate<uint8_t>(bytes);
    auto dst = allocate<uint8_t>(bytes);
    auto device = allocate<Input>();
    auto link = allocate<io::Link>();
    io::Link q{};
    q.storage = storage.get();
    q.media = media.get();
    q.block_count = blocks;
    q.policy = policy;
    q.next_cid = first_cid;
    q.reverse = policy != io::WritePolicy::Normal;
    HIP(hipMemset(storage.get(), 0, sizeof(io::Storage)));
    HIP(hipMemset(media.get(), 0x5a, blocks * page));
    HIP(hipMemcpy(link.get(), &q, sizeof(q), hipMemcpyHostToDevice));
    HIP(hipDeviceSynchronize());

    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Input* d = device.get();
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    check(io::write_submit(&d->write, 1, stream) == 0, "write_submit");
    check(io::write_wait(&d->write, 1, stream) == 0, "write_wait");
    check(io::read_submit(&d->read, 1, stream) == 0, "read_submit");
    check(io::read_wait(&d->read, 1, stream) == 0, "read_wait");
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    auto in = std::make_unique<Input>();
    std::vector<uint8_t> source(bytes), actual(bytes), wanted(bytes);
    std::vector<uint8_t> image(blocks * page, 0x5a), disk(image.size());
    std::array<nvme::Command, depth> ring{};
    Expected expected;
    uint32_t epoch = 0;
    // The small batch leaves both the writes and the CID wrap visible in the SQ.
    for (uint32_t n : {0u, 271u, 1023u, 1024u, 1025u, 0u}) {
        ++epoch;
        in->count = n;
        in->write = {link.get(), {d->src, &d->count, capacity}, d->written};
        in->read = {link.get(), {d->dst, &d->count, capacity}, d->loaded};
        std::fill(wanted.begin(), wanted.end(), 0xa5);
        for (uint32_t i = 0; i < capacity; ++i) {
            in->written[i] = in->loaded[i] = {IoCode::NvmeError, 1, 0xee, 0};
            const uint32_t block = (509 * i + 23 * epoch) % blocks;
            in->src[i] = {block, src.get() + i * page, 0};
            if (i >= n)
                continue;
            // Reverse the destination order so a stale staging buffer cannot pass the test.
            const uint32_t out = n - i - 1;
            in->dst[out] = {block, dst.get() + out * page, 0};
            uint8_t* data = source.data() + i * page;
            for (size_t j = 0; j < page; ++j)
                data[j] = uint8_t((j & 1 ? i : i >> 8) + 19 * j + (j >> 8) + epoch * 41);
            std::memcpy(image.data() + block * page, data, page);
            std::memcpy(wanted.data() + out * page, data, page);
        }
        HIP(hipMemcpyAsync(d, in.get(), sizeof(Input), hipMemcpyHostToDevice, stream));
        HIP(hipMemcpyAsync(src.get(), source.data(), bytes, hipMemcpyHostToDevice, stream));
        HIP(hipMemsetAsync(dst.get(), 0xa5, bytes, stream));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        HIP(hipMemcpy(&q, link.get(), sizeof(q), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(ring.data(), storage->sq, sizeof(ring), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(in.get(), d, sizeof(Input), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(actual.data(), dst.get(), bytes, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(disk.data(), media.get(), disk.size(), hipMemcpyDeviceToHost));
        expected.advance(n, policy);
        expected.verify(q, ring.data());
        for (uint32_t i = 0; i < capacity; ++i)
            for (const auto& status : {in->written[i], in->loaded[i]}) {
                if (i < n)
                    check(status.code == IoCode::Success && !status.nvme_sc && !status.nvme_sct, "I/O status");
                else
                    check(status.code == IoCode::NvmeError && status.nvme_sc == 0xee, "inactive result");
            }
        check(actual == wanted, "read payload or tail guard");
        check(disk == image, "simulated namespace image");
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(stream));
    std::printf("PASS policy=%s debug=%u replays=%u counts=0,271,1023,1024,1025,0 "
                "pages_per_op=%llu flush=%llu SQDB=%llu CQDB=%llu sqe_checks=%llu\n",
                label, unsigned(debug_sqe), epoch, (unsigned long long)q.stats.reads,
                (unsigned long long)q.stats.flushes, (unsigned long long)q.stats.sq_doorbells,
                (unsigned long long)q.stats.cq_doorbells, (unsigned long long)q.stats.sqe_checks);
    return;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 || std::strcmp(argv[1], "--simulate"))
        return 2;
    try {
        HIP(hipSetDevice(0));
        hipDeviceProp_t props{};
        char bus[64]{};
        HIP(hipGetDeviceProperties(&props, 0));
        HIP(hipDeviceGetPCIBusId(bus, sizeof(bus), 0));
        check(!std::strncmp(props.gcnArchName, "gfx938", 6) && props.warpSize == 64, "expected gfx938 wave64");
        std::printf("HBM simulation only, PCI=%s arch=%s\n", bus, props.gcnArchName);
        run(io::WritePolicy::Normal, "Normal");
        run(io::WritePolicy::Fua, "FUA");
        run(io::WritePolicy::BatchFlush, "BatchFlush");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
