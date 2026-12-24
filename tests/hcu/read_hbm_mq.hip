// Read-only, four local QIDs on one SSD. Run only on an authorized zero-filled window.
// All I/O buffers, test patterns and comparisons stay on device. Only summaries return.
#include <hip/hip_runtime.h>
#include "mflashkv/hcu.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace mflashkv;
namespace io = mflashkv::hcu;
constexpr unsigned Q = 4, N = 1041, B = kBlockBytes, PerLink = 65536;
struct Summary {
    io::LinkStatistics stats;
    io::NvmeState state;
    unsigned fault, pending, errors;
};
struct Work {
    IoBatch batch[Q];
    IoRequest items[Q][N];
    IoStatus status[Q][N];
    uint32_t count[Q];
    Summary summary[Q];
    alignas(4096) uint8_t data[Q][N][B];
};

__global__ void prepare(Work* w, unsigned n, unsigned offset, bool reject) {
    const unsigned q = blockIdx.y, i = blockIdx.x, lane = threadIdx.x;
    auto* link = static_cast<io::DeviceLink*>(w->batch[q].link);
    if (!i && !lane) {
        w->count[q] = n;
        w->summary[q].errors = 0;
    }
    if (!lane) {
        const bool invalid = reject && q == 0 && i == 0;
        w->items[q][i] = {invalid ? PerLink : offset + i, w->data[q][i], 0};
        w->status[q][i] = {IoCode::Pending, 0, 0, 0};
    }
    auto* slots = reinterpret_cast<uint8_t*>(link->remote.memory.data.addr);
    for (unsigned j = lane; j < B; j += blockDim.x) {
        w->data[q][i][j] = 0x61 + q;
        if (i < link->remote.nvme.depth - 1)
            slots[i * B + j] = 0xb1 + q;
    }
    return;
}

__global__ void verify(Work* w, unsigned n, bool reject) {
    const unsigned q = blockIdx.y, i = blockIdx.x, lane = threadIdx.x;
    const auto* link = static_cast<const io::DeviceLink*>(w->batch[q].link);
    const auto& nv = link->remote.nvme;
    const auto& mem = link->remote.memory;
    const bool skipped = reject && q == 0;
    const auto* slots = reinterpret_cast<const uint8_t*>(mem.data.addr);
    bool bad = false;
    for (unsigned j = lane; j < B; j += blockDim.x) {
        bad |= w->data[q][i][j] != (skipped ? 0x61 + q : 0);
        if (i < nv.depth - 1)
            bad |= slots[i * B + j] != (skipped ? 0xb1 + q : 0);
    }
    if (!lane) {
        const auto& st = w->status[q][i];
        bad |= st.code != (skipped ? IoCode::NotCompleted : IoCode::Success) || st.nvme_sc || st.nvme_sct;
        // Inspect every SQE still resident in the ring, including after wrap.
        if (!skipped && i + nv.depth >= n) {
            const auto tail = link->state.nvme.sq_tail;
            const auto pos = (tail + nv.depth - (n - i)) % nv.depth;
            const auto& cmd = reinterpret_cast<const nvme::Command*>(mem.sq.addr)[pos];
            const auto lbas = B / nv.lba_bytes;
            const auto first = link->statistics.nvme_submitted - n;
            bad |= cmd.opcode != nvme::kRead || cmd.nsid != nv.nsid || cmd.nlb + 1u != lbas ||
                   cmd.slba != (nv.first_block + w->items[q][i].block_id) * lbas ||
                   cmd.cid != (first + i) % 65535u || cmd.prp1 != mem.data_dma[i % (nv.depth - 1)] ||
                   cmd.prp2 || cmd.control;
        }
        if (!i) {
            auto& out = w->summary[q];
            out.stats = link->statistics;
            out.state = link->state.nvme;
            out.fault = link->state.fault;
            out.pending = link->state.submit.count;
        }
    }
    if (bad)
        atomicAdd(&w->summary[q].errors, 1u);
    return;
}

static void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
static void hip_ok(hipError_t rc) { require(rc == hipSuccess, hipGetErrorString(rc)); }
static void api(int rc, const char* where) {
    if (rc) {
        std::fprintf(stderr, "%s returned %d\n", where, rc);
        throw std::runtime_error(where);
    }
}
int main(int argc, char** argv) {
    std::setbuf(stdout, nullptr);
    if (argc != 2 && argc != 4) {
        std::fprintf(stderr, "read_hbm_mq GPU_BDF [--read-zero-1g FIRST_4K_BLOCK]\n");
        return 2;
    }
    io::IoLink links[Q];
    Work* d = nullptr;
    int result = 0;
    try {
        hip_ok(hipSetDevice(0));
        char pci[32]{};
        hip_ok(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
        hipDeviceProp_t p{};
        hip_ok(hipGetDeviceProperties(&p, 0));
        require(!std::strcmp(pci, argv[1]) && !std::strncmp(p.gcnArchName, "gfx938", 6) &&
                p.warpSize == 64 && p.hdpMemFlushCntl, "unexpected HCU");
        hip_ok(hipMalloc(reinterpret_cast<void**>(&d), sizeof(Work)));
        hip_ok(hipMemset(d, 0, sizeof(Work)));
        hip_ok(hipDeviceSynchronize());
        std::printf("HCU=%s arch=%s VRAM test allocation=%zu\n", pci, p.gcnArchName, sizeof(Work));
        if (argc == 2) {
            hip_ok(hipFree(d));
            return 0;
        }
        char* end = nullptr;
        errno = 0;
        const uint64_t first = std::strtoull(argv[3], &end, 10);
        require(!std::strcmp(argv[2], "--read-zero-1g") && !errno && argv[3][0] && !*end &&
                first <= UINT64_MAX - Q * PerLink, "invalid test window");
        IoBatch batches[Q]{};
        unsigned totals[Q]{}, rings[Q]{};
        for (unsigned q = 0; q < Q; ++q) {
            io::LocalLinkOptions o{};
            o.index = 0;
            o.qid = q + 1;
            o.first_block = first + q * PerLink;
            o.block_count = PerLink;
            api(io::open_local_link(o, &links[q]), "open_local_link");
            const auto& nv = links[q].remote.nvme;
            const auto& m = links[q].remote.memory;
            require(nv.ssd_id == 0 && nv.nsid == 1 && nv.qid == q + 1 && nv.first_block == o.first_block &&
                    nv.block_count == o.block_count && m.buffer_kind == MFLASHKV_BUFFER_HBM &&
                    m.cq.addr == m.sq.addr + MFLASHKV_SQ_BYTES && m.data.addr == m.sq.addr + MFLASHKV_QUEUE_BYTES,
                    "unexpected endpoint or DDR fallback");
            for (unsigned j = 0; j < q; ++j)
                require(links[j].remote.memory.sq.addr != m.sq.addr &&
                        links[j].remote.memory.data_dma[0] != m.data_dma[0], "aliased QIDs");
            std::printf("opened qid=%u depth=%u first=%lu HBM\n", nv.qid, nv.depth, nv.first_block);
            batches[q] = {links[q].device, {d->items[q], &d->count[q], N}, d->status[q]};
        }
        hip_ok(hipMemcpy(d->batch, batches, sizeof(batches), hipMemcpyHostToDevice));
        io::LocalLinkOptions duplicate{};
        duplicate.first_block = first;
        duplicate.block_count = PerLink;
        io::IoLink extra;
        const int dup = io::open_local_link(duplicate, &extra);
        if (!dup)
            api(io::close_link(&extra), "close duplicate");
        require(dup == -EBUSY, "duplicate claim");
        std::puts("duplicate QID returned EBUSY");
        unsigned round = 0;
        auto read = [&](unsigned active, unsigned n, unsigned offset, bool reject = false) {
            require(n && n <= N && offset + n <= PerLink, "request range");
            const dim3 grid(n, active);
            hipLaunchKernelGGL(prepare, grid, dim3(128), 0, nullptr, d, n, offset, reject);
            hip_ok(hipGetLastError());
            api(io::submit_batches(d->batch, active, nullptr, Operation::Read), "submit_batches");
            api(io::finish_batches(d->batch, active, nullptr,
                round % 2 ? io::ReadPolicy::Pipelined : io::ReadPolicy::Fused), "finish_batches");
            hipLaunchKernelGGL(verify, grid, dim3(128), 0, nullptr, d, n, reject);
            hip_ok(hipGetLastError());
            hip_ok(hipDeviceSynchronize());
            Summary report[Q];
            hip_ok(hipMemcpy(report, d->summary, active * sizeof(Summary), hipMemcpyDeviceToHost));
            ++round;
            for (unsigned q = 0; q < active; ++q) {
                const unsigned depth = links[q].remote.nvme.depth;
                if (!reject || q) {
                    totals[q] += n;
                    rings[q] += (n + depth - 2) / (depth - 1);
                }
                const auto& s = report[q];
                const auto& t = s.stats;
                const auto& a = s.state;
                const bool ok = !s.errors && !s.fault && !s.pending && !t.failures &&
                    t.nvme_submitted == totals[q] && t.data_reads == totals[q] &&
                    t.sq_doorbells == rings[q] && t.cq_doorbells == rings[q] &&
                    a.cq_head == totals[q] % depth && a.sq_tail == a.cq_head &&
                    a.next_cid == totals[q] % 65535 && a.cq_phase == (1u ^ ((totals[q] / depth) & 1u));
                if (!ok || round <= 7 || offset + n == PerLink)
                    std::printf("round=%u qid=%u reads=%lu sqdb=%lu cqdb=%lu head=%u phase=%u cid=%u "
                                "errors=%u fault=%u failures=%lu\n", round, q + 1, t.nvme_submitted,
                                t.sq_doorbells, t.cq_doorbells, a.cq_head, a.cq_phase, a.next_cid,
                                s.errors, s.fault, t.failures);
                require(ok, "HBM data, SQE, completion or ring state mismatch");
            }
        };
        read(1, 1, 0);
        read(2, 31, 1);
        read(4, 1, 2, true);
        read(4, 127, 3);
        read(4, 257, 4);
        read(4, N, 5);
        read(4, N, 6);
        for (unsigned offset = 0; offset < PerLink; offset += 1024)
            read(Q, 1024, offset);
        unsigned total = 0;
        for (unsigned count : totals)
            total += count;
        std::printf("PASS HBM read rounds=%u requests=%u bytes=%lu unique_bytes=%lu\n",
                    round, total, uint64_t(total) * B, uint64_t(Q) * PerLink * B);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        result = 1;
    }
    for (auto& l : links)
        if (l.resources && io::close_link(&l))
            result = 2;
    if (d && hipFree(d) != hipSuccess)
        result = 2;
    return result;
}
