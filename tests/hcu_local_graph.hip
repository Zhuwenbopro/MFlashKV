// Run only against a simulated namespace in private HBM. No controller, BAR or driver setup.
#include <hip/hip_runtime.h>
#include "mflashkv/hcu_lab.hpp"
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

void run(io::WritePolicy policy, const char* label, uint32_t rounds) {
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
    // Keep one graph and link alive through every queue and CID wrap.
    constexpr std::array<uint32_t, 6> counts{0, 271, 1023, 1024, 1025, 0};
    const uint32_t replays = rounds * counts.size();
    for (uint32_t epoch = 1; epoch <= replays; ++epoch) {
        const uint32_t n = counts[(epoch - 1) % counts.size()];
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
                "pages_per_op=%llu flush=%llu SQDB=%llu CQDB=%llu sqe_checks=%llu "
                "ring_wraps=%u cid_wraps=%u\n",
                label, unsigned(debug_sqe), replays, (unsigned long long)q.stats.reads,
                (unsigned long long)q.stats.flushes, (unsigned long long)q.stats.sq_doorbells,
                (unsigned long long)q.stats.cq_doorbells, (unsigned long long)q.stats.sqe_checks,
                unsigned(expected.cmds / depth), unsigned((first_cid + expected.cmds) / 65535));
    return;
}

// Mutate only the simulated queue in private HBM. A bad first wave must
// neither acknowledge the CQ nor issue the 1024th request.
void bad_completion(bool missing) {
    auto storage = allocate<io::Storage>(1, true);
    auto media = allocate<uint8_t>(depth * page);
    auto dst = allocate<uint8_t>(bytes);
    auto device = allocate<Input>();
    auto link = allocate<io::Link>();
    io::Link q{};
    q.storage = storage.get();
    q.media = media.get();
    q.block_count = depth;
    q.poll_limit = 4;
    auto in = std::make_unique<Input>();
    Input* d = device.get();
    in->count = depth;
    in->read = {link.get(), {d->dst, &d->count, capacity}, d->loaded};
    // The unissued request must not retain a stale success from a previous replay.
    in->loaded[depth - 1] = {IoCode::Success};
    for (uint32_t i = 0; i < depth; ++i)
        in->dst[i] = {i, dst.get() + i * page, 0};
    HIP(hipMemset(storage.get(), 0, sizeof(io::Storage)));
    HIP(hipMemset(media.get(), 0x5a, depth * page));
    HIP(hipMemset(dst.get(), 0xa5, bytes));
    HIP(hipMemcpy(link.get(), &q, sizeof(q), hipMemcpyHostToDevice));
    HIP(hipMemcpy(d, in.get(), sizeof(Input), hipMemcpyHostToDevice));
    HIP(hipDeviceSynchronize());

    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    check(io::read_submit(&d->read, 1, stream) == 0, "fault submit");
    // Slot 1023 is outside the first wave and still has phase zero.
    auto* cq = storage->cq;
    HIP(hipMemcpyAsync(cq + (missing ? 0 : 1), cq + (missing ? depth - 1 : 0),
                       sizeof(nvme::Completion), hipMemcpyDeviceToDevice, stream));
    check(io::read_wait(&d->read, 1, stream) == 0, "fault wait");
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphLaunch(exec, stream));
    HIP(hipStreamSynchronize(stream));
    HIP(hipGraphExecDestroy(exec));
    HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(stream));
    HIP(hipMemcpy(&q, link.get(), sizeof(q), hipMemcpyDeviceToHost));
    HIP(hipMemcpy(in.get(), d, sizeof(Input), hipMemcpyDeviceToHost));
    std::vector<uint8_t> out(bytes);
    HIP(hipMemcpy(out.data(), dst.get(), bytes, hipMemcpyDeviceToHost));
    check(q.fault == (missing ? io::Fault::Timeout : io::Fault::InvalidCompletion), "wrong CQ fault");
    check(!q.pending.active && q.stats.reads == depth - 1 && q.stats.sq_doorbells == 1 &&
              !q.stats.cq_doorbells && q.sq_tail == depth - 1 && !q.cq_head, "fault not contained");
    for (uint32_t i = 0; i < depth; ++i)
        check(in->loaded[i].code == (i == depth - 1 ? IoCode::NotCompleted : IoCode::TransportError),
              "wrong failure extent");
    check(std::all_of(out.begin(), out.end(), [](uint8_t v) { return v == 0xa5; }), "fault wrote data");
    std::printf("PASS fault=%s debug=%u SQDB=1 CQDB=0 failed=1023 unissued=1 dst_unchanged=1\n",
                missing ? "missing_phase" : "duplicate_cid", unsigned(debug_sqe));
    return;
}

// One launch, three distinct queues. The source pages are shared read-only.
// A bad SQE and a failed Flush must not prevent the third CTA from succeeding.
void isolated_writes() {
    constexpr unsigned nlinks = 3;
    constexpr size_t span = depth * page;
    auto storage = allocate<io::Storage>(nlinks, true);
    auto media = allocate<uint8_t>(nlinks * span);
    auto source = allocate<uint8_t>(span);
    auto links = allocate<io::Link>(nlinks);
    auto batches = allocate<IoBatch>(nlinks);
    auto counts = allocate<uint32_t>(nlinks);
    auto items = allocate<IoRequest>(depth);
    auto results = allocate<IoStatus>(nlinks * depth);
    io::Link q[nlinks]{};
    IoBatch b[nlinks]{};
    const uint32_t count[nlinks] = {1, depth, depth};
    std::vector<IoRequest> req(depth);
    std::vector<IoStatus> status(nlinks * depth);
    std::vector<uint8_t> src(span), image(nlinks * span);
    for (uint32_t i = 0; i < depth; ++i) {
        req[i] = {i, source.get() + i * page, 0};
        for (size_t j = 0; j < page; ++j)
            src[i * page + j] = uint8_t((j & 1 ? i : i >> 8) ^ j);
    }
    for (unsigned i = 0; i < nlinks; ++i) {
        q[i].storage = storage.get() + i;
        q[i].media = media.get() + i * span;
        q[i].block_count = depth;
        b[i] = {links.get() + i, {items.get(), counts.get() + i, depth}, results.get() + i * depth};
    }
    q[0].inject_sqe = true;
    q[1].policy = io::WritePolicy::BatchFlush;
    q[1].inject_flush_error = true;
    HIP(hipMemset(storage.get(), 0, nlinks * sizeof(io::Storage)));
    HIP(hipMemset(media.get(), 0x5a, image.size()));
    HIP(hipMemcpy(source.get(), src.data(), span, hipMemcpyHostToDevice));
    HIP(hipMemcpy(links.get(), q, sizeof(q), hipMemcpyHostToDevice));
    HIP(hipMemcpy(batches.get(), b, sizeof(b), hipMemcpyHostToDevice));
    HIP(hipMemcpy(counts.get(), count, sizeof(count), hipMemcpyHostToDevice));
    HIP(hipMemcpy(items.get(), req.data(), depth * sizeof(IoRequest), hipMemcpyHostToDevice));
    HIP(hipMemcpy(results.get(), status.data(), status.size() * sizeof(IoStatus), hipMemcpyHostToDevice));
    HIP(hipDeviceSynchronize());
    hipStream_t stream{};
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(io::write_submit(batches.get(), nlinks, stream) == 0, "multi-link submit");
    check(io::write_wait(batches.get(), nlinks, stream) == 0, "multi-link wait");
    HIP(hipStreamSynchronize(stream));
    HIP(hipStreamDestroy(stream));
    HIP(hipMemcpy(q, links.get(), sizeof(q), hipMemcpyDeviceToHost));
    HIP(hipMemcpy(status.data(), results.get(), status.size() * sizeof(IoStatus), hipMemcpyDeviceToHost));
    HIP(hipMemcpy(image.data(), media.get(), image.size(), hipMemcpyDeviceToHost));
    check(!q[0].pending.active && q[0].fault == (debug_sqe ? io::Fault::SqeMismatch : io::Fault::None) &&
              q[0].stats.sqe_checks == (debug_sqe ? 1 : 0) &&
              q[0].stats.sq_doorbells == (debug_sqe ? 0 : 1) &&
              q[0].stats.cq_doorbells == q[0].stats.sq_doorbells &&
              status[0].code == (debug_sqe ? IoCode::TransportError : IoCode::NvmeError),
          "corrupt SQE not caught at expected stage");
    check(std::all_of(image.begin(), image.begin() + span, [](uint8_t v) { return v == 0x5a; }),
          "corrupt SQE modified simulated media");
    for (unsigned i = 1; i < nlinks; ++i) {
        const auto& s = q[i].stats;
        check(q[i].fault == io::Fault::None && !q[i].pending.active && s.writes == depth &&
                  s.flushes == (i == 1 ? 1 : 0) && s.sq_doorbells == 2 + s.flushes &&
                  s.cq_doorbells == s.sq_doorbells, "multi-link completion");
        for (unsigned j = 0; j < depth; ++j)
            check(status[i * depth + j].code == (i == 1 ? IoCode::NvmeError : IoCode::Success) &&
                      status[i * depth + j].nvme_sc == (i == 1 ? 1 : 0),
                  "unexpected cross-link result");
        check(std::equal(src.begin(), src.end(), image.begin() + i * span), "multi-link media");
    }
    std::printf("PASS independent_links=3 debug=%u bad_sqe=%s flush_errors=1024 normal_ok=1024\n",
                unsigned(debug_sqe), debug_sqe ? "before_doorbell" : "simulator_rejected");
    return;
}
} // namespace

int main(int argc, char** argv) {
    if ((argc != 2 && argc != 3) || std::strcmp(argv[1], "--simulate") ||
        (argc == 3 && std::strcmp(argv[2], "--stress")))
        return 2;
    try {
        HIP(hipSetDevice(0));
        hipDeviceProp_t props{};
        char bus[64]{};
        HIP(hipGetDeviceProperties(&props, 0));
        HIP(hipDeviceGetPCIBusId(bus, sizeof(bus), 0));
        check(!std::strncmp(props.gcnArchName, "gfx938", 6) && props.warpSize == 64, "expected gfx938 wave64");
        std::printf("HBM simulation only, PCI=%s arch=%s\n", bus, props.gcnArchName);
        const uint32_t rounds = argc == 3 ? 20 : 1;
        run(io::WritePolicy::Normal, "Normal", rounds);
        run(io::WritePolicy::Fua, "FUA", rounds);
        run(io::WritePolicy::BatchFlush, "BatchFlush", rounds);
        bad_completion(false);
        bad_completion(true);
        isolated_writes();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
