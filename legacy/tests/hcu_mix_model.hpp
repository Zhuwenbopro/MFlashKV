#pragma once
// Stage 5.11. Private HIP buffers stand in for SQ/CQ, doorbells and the
// entire namespace window. Never map or dereference any DMA address.
#include "mflashkv/hcu_lab.hpp"
#include <bitset>
#include <cstdio>
#include <cstring>
#include <strings.h>

namespace mixmock {
using namespace mflashkv;
static_assert(HCU_DIRECT && MFH_STRESS_1G && (MFH_ABI == 2 || MFH_ABI == 4) && !HCU_SQE_CHECK);
static_assert(MFH_DEPTH == 1024 && MFH_QID == 2 && MFH_BLOCKS == 262144 && MFH_PAGE == 4096);
constexpr uint32_t capacity = 8192, wave = MFH_DEPTH - 1, words = MFH_PAGE / sizeof(uint32_t);

struct Report {
    uint32_t timeout, bad_db, bad_sqe, commands, bells;
};
struct Work {
    Report report;
    uint32_t blocks[capacity];
};

// Use independent absolute positions across batches and both wrap points.
// Each slot is addressed exclusively by the host's checked block number.
__global__ __launch_bounds__(512) void controller(Work* w, uint8_t* peer, uint32_t* db, uint32_t* media,
                                                 uint32_t policy, uint32_t base, uint32_t n, bool write) {
    __shared__ uint32_t ready, bad;
    const auto* sq = reinterpret_cast<const volatile nvme::Command*>(peer + MFH_SQ_OFFSET);
    auto* cq = reinterpret_cast<nvme::Completion*>(peer + MFH_CQ_OFFSET);
    auto* data = reinterpret_cast<uint32_t*>(peer + MFH_DATA_OFFSET);
    const uint32_t count = n + uint32_t(write && policy == MFH_BATCH_FLUSH);
    for (uint32_t first = 0; first < count;) {
        const bool flush = first == n;
        const uint32_t take = flush ? 1 : (n - first < wave ? n - first : wave);
        const uint32_t seq = base + first, head = seq % MFH_DEPTH, tail = (seq + take) % MFH_DEPTH;
        if (!threadIdx.x) {
            ready = bad = 0;
            const auto begin = wall_clock64();
            do {
                const auto door = __hip_atomic_load(db + 4, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (door == tail) {
                    ready = 1;
                    break;
                }
                if (door != head) {
                    ++w->report.bad_db;
                    break;
                }
            } while (wall_clock64() - begin < 125000000ull);
            if (!ready)
                w->report.timeout = first + 1;
            if (__hip_atomic_load(db + 5, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != head) {
                ++w->report.bad_db;
                ready = 0;
            }
        }
        __syncthreads();
        if (!ready) return;
        for (uint32_t s = threadIdx.x; s < take; s += blockDim.x) {
            const auto& c = sq[(seq + s) % MFH_DEPTH];
            const uint32_t b = flush ? 0 : w->blocks[first + s];
            const uint64_t slba = MFH_RW_LBA + uint64_t(b) * 8;
            const uint64_t prp = MF_BAR_START + MFH_DATA_OFFSET + uint64_t(s) * MFH_PAGE;
            if (b >= MFH_BLOCKS || c.opcode != (flush ? 0 : write ? 1 : 2) || c.nsid != 1 ||
                c.cid != (seq + s) % 65535 || c.control != (write && policy == MFH_FUA ? 0x4000 : 0) ||
                c.prp1 != (flush ? 0 : prp) || c.slba != (flush ? 0 : slba) || c.nlb != (flush ? 0 : 7) ||
                c.flags || c.reserved || c.metadata || c.prp2 || c.dsmgmt || c.reftag || c.apptag || c.appmask)
                atomicAdd(&bad, 1u);
        }
        __syncthreads();
        if (!flush && !bad) {
            for (uint32_t i = threadIdx.x; i < take * words; i += blockDim.x) {
                const uint32_t offset = w->blocks[first + i / words] * words + i % words;
                if (write) media[offset] = data[i];
                else data[i] = media[offset];
            }
        }
        // All payload writes precede the first CQE release. A malformed
        // wave gets error completions and cannot modify the model media.
        __threadfence_system();
        __syncthreads();
        if (!threadIdx.x) {
            w->report.bad_sqe += bad;
            w->report.commands += take;
            ++w->report.bells;
        }
        for (uint32_t j = threadIdx.x; j < take; j += blockDim.x) {
            const uint32_t cid = (seq + take - 1 - j) % 65535;
            const uint32_t phase = 1 ^ (((seq + j) / MFH_DEPTH) & 1u);
            const uint64_t entry = tail | (2ull << 16) | (uint64_t(cid) << 32) |
                                   (uint64_t(phase | (bad ? 2u : 0u)) << 48);
            auto* out = reinterpret_cast<uint64_t*>(cq + (seq + j) % MFH_DEPTH) + 1;
            __hip_atomic_store(out, entry, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        const bool failed = bad != 0;
        __syncthreads();
        if (failed) return;
        first += take;
    }
    return;
}

struct Model {
    hcu::Link* link = nullptr;
    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    bool init(uint32_t policy, uint32_t budget) {
        if (stream_ || !budget || budget > MFH_MAX_BUDGET ||
            policy < MFH_NORMAL || policy > MFH_BATCH_FLUSH) return false;
        int device = -1, khz = 0;
        char bus[64]{};
        hipDeviceProp_t props{};
        if (hipGetDevice(&device) != hipSuccess || hipDeviceGetPCIBusId(bus, sizeof(bus), device) != hipSuccess ||
            hipGetDeviceProperties(&props, device) != hipSuccess || strcasecmp(bus, MF_HCU_PCI) ||
            std::strncmp(props.gcnArchName, "gfx938", 6) || props.warpSize != 64 ||
            !props.hdpMemFlushCntl || !props.concurrentKernels ||
            hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz != 25000)
            return false;
        constexpr size_t bytes = size_t(MFH_BLOCKS) * MFH_PAGE;
        const mfh_grant grant{MFH_RW_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, MFH_DEPTH, 2, 4,
                              MFH_BLOCKS, policy, budget};
        hcu::Link q{};
        if (hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess ||
            hipMalloc(&link, sizeof(*link)) != hipSuccess || hipMalloc(&work_, sizeof(*work_)) != hipSuccess ||
            hipMalloc(&media_, bytes) != hipSuccess ||
            hipExtMallocWithFlags(&peer_, PEER_BYTES, hipDeviceMallocUncached) != hipSuccess ||
            hipExtMallocWithFlags(&db_, MFH_PAGE, hipDeviceMallocUncached) != hipSuccess ||
            !hcu::bind_direct(q, grant, peer_, db_, props.hdpMemFlushCntl, 100000000) ||
            hipMemset(peer_, 0, PEER_BYTES) != hipSuccess || hipMemset(db_, 0, MFH_PAGE) != hipSuccess ||
            hipMemset(media_, 0, bytes) != hipSuccess ||
            hipMemcpy(link, &q, sizeof(q), hipMemcpyHostToDevice) != hipSuccess ||
            hipDeviceSynchronize() != hipSuccess) {
            close();
            return false;
        }
        policy_ = policy;
        budget_ = budget;
        issued_ = 0;
        return true;
    }

    bool start(const IoRequest* host_requests, uint32_t n, bool write, uint32_t total_before) {
        const uint32_t flush = write && policy_ == MFH_BATCH_FLUSH;
        if (!link || active_ || !host_requests || !n || n > capacity || total_before != issued_ ||
            n + flush > budget_ - issued_) return false;
        Work in{};
        std::bitset<MFH_BLOCKS> seen;
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t block = host_requests[i].block_id;
            if (block >= MFH_BLOCKS || (write && seen[block])) return false;
            seen[block] = true;
            in.blocks[i] = uint32_t(block);
        }
        if (hipMemcpy(work_, &in, sizeof(in), hipMemcpyHostToDevice) != hipSuccess) return false;
        controller<<<1, 512, 0, stream_>>>(work_, static_cast<uint8_t*>(peer_), static_cast<uint32_t*>(db_),
                                           media_, policy_, issued_, n, write);
        if (hipGetLastError() != hipSuccess) return false;
        active_ = true;
        expected_ = n + flush;
        bells_ = (n + wave - 1) / wave + flush;
        return true;
    }

    bool finish() {
        if (!active_ || hipStreamSynchronize(stream_) != hipSuccess) return false;
        Report r{};
        uint32_t end[2]{};
        if (hipMemcpy(&r, &work_->report, sizeof(r), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(end, static_cast<uint32_t*>(db_) + 4, sizeof(end), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        const auto tail = (issued_ + expected_) % MFH_DEPTH;
        if (r.timeout || r.bad_db || r.bad_sqe || r.commands != expected_ || r.bells != bells_ ||
            end[0] != tail || end[1] != tail) {
            std::fprintf(stderr, "model base=%u timeout=%u bad_db=%u bad_sqe=%u commands=%u bells=%u SQ=%u CQ=%u\n",
                         issued_, r.timeout, r.bad_db, r.bad_sqe, r.commands, r.bells, end[0], end[1]);
            return false;
        }
        issued_ += expected_;
        active_ = false;
        return true;
    }

    bool close() {
        bool ok = !active_;
        if (stream_) {
            ok &= hipStreamSynchronize(stream_) == hipSuccess;
            ok &= hipStreamDestroy(stream_) == hipSuccess;
            stream_ = nullptr;
        }
        if (db_) ok &= hipFree(db_) == hipSuccess;
        if (peer_) ok &= hipFree(peer_) == hipSuccess;
        if (media_) ok &= hipFree(media_) == hipSuccess;
        if (work_) ok &= hipFree(work_) == hipSuccess;
        if (link) ok &= hipFree(link) == hipSuccess;
        db_ = peer_ = nullptr;
        media_ = nullptr;
        work_ = nullptr;
        link = nullptr;
        active_ = false;
        return ok;
    }

  private:
    hipStream_t stream_ = nullptr;
    void *peer_ = nullptr, *db_ = nullptr;
    Work* work_ = nullptr;
    uint32_t* media_ = nullptr;
    uint32_t policy_ = 0, budget_ = 0, issued_ = 0, expected_ = 0, bells_ = 0;
    bool active_ = false;
};
} // namespace mixmock
