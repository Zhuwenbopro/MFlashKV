#pragma once
// HCU local I/O v1. The default build uses private memory only.
// Batch and NVMe layouts: MiniMax-AI/MFlashKV 17bd23b, LICENSES/MiniMax-AI-MIT.txt.
#include "batch.hpp"
#include "nvme.hpp"
#ifndef HCU_DIRECT
#define HCU_DIRECT 0
#endif
#if HCU_DIRECT
#include <hcu_endpoint.h>
#endif
#if defined(__HIP__)
#include <hip/hip_runtime.h>
#endif

#ifndef HCU_SQE_CHECK
#define HCU_SQE_CHECK 0
#endif
static_assert(HCU_SQE_CHECK == 0 || HCU_SQE_CHECK == 1);

namespace mflashkv::hcu {
inline constexpr uint32_t kDepth = 1024;
inline constexpr uint32_t kMaxWave = kDepth - 1;
inline constexpr uint32_t kSubmitThreads = 32;
inline constexpr uint32_t kFinishThreads = 16 * kSubmitThreads;
#if HCU_DIRECT && (MFH_STRESS_1G || MFH_READ_1G)
inline constexpr uint32_t kMaxBlocks = MFH_BLOCKS;
#else
inline constexpr uint32_t kMaxBlocks = 4096;
#endif

enum class WritePolicy : uint32_t { Normal, Fua, BatchFlush };
enum class Fault : uint32_t { None, InvalidLink, Protocol, SqeMismatch, InvalidCompletion, Timeout, Denied, WriteError };

struct Counters {
    uint64_t sq_doorbells = 0, cq_doorbells = 0;
    uint64_t reads = 0, writes = 0, flushes = 0, sqe_checks = 0;
#if HCU_DIRECT
    uint64_t hdp_flushes = 0; // SQ publication, independent of NVMe Flush
#endif
};

// Zero-initialize before first use. Slot addresses and doorbells are synthetic.
// Never use a BAR, a physical address or a block device for any of these fields.
struct alignas(kBlockBytes) Storage {
    nvme::Command sq[kDepth];
    nvme::Completion cq[kDepth];
    uint8_t slots[kDepth][kBlockBytes];
    uint32_t sq_db, cq_db;
};

struct Pending {
    const IoRequest* items = nullptr;
    IoStatus* results = nullptr;
    const uint32_t* count_ptr = nullptr;
    uint32_t count = 0, capacity = 0, issued = 0, base_cid = 0;
    Operation op = Operation::Read;
    WritePolicy policy = WritePolicy::Normal;
    bool active = false;
    bool sliding = false;
};

// Use one exclusive Link and Storage per batch. Freeze the configuration, request
// descriptors, counts and write sources until wait completes. Writes within one
// batch must target distinct blocks, and read destinations must not overlap.
#if HCU_DIRECT
// Distinct link type and launch symbols prevent linking a simulator against
// a descriptor containing live doorbells, or the reverse.
#if MFH_STRESS_1G
inline namespace direct_rw_v3 {
#else
inline namespace direct_v2 {
#endif
#endif
struct Link : IoLinkDevice {
#if HCU_DIRECT
    mfh_grant grant{};
    uint8_t* hbm = nullptr;
    uint32_t* db = nullptr;
    uint32_t* hdp = nullptr; // DTK's per-device HDP flush register
    uint32_t remaining = 0;
#else
    Storage* storage = nullptr;
    uint8_t* media = nullptr; // block_count * 4096 bytes, disjoint from request buffers
#endif
    uint32_t block_count = 0;
    WritePolicy policy = WritePolicy::Normal;
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1, next_cid = 0;
    Fault fault = Fault::None;
    Counters stats{};
    Pending pending{};
    uint32_t poll_limit = 1024;
#if HCU_DIRECT && MFH_STRESS_1G
    // 5 s at 25 MHz for synthetic gfx938 queues. Session uses the reported rate.
    uint64_t write_timeout_ticks = 125000000, write_start = 0;
#endif
#if !HCU_DIRECT
    bool reverse = false, inject_sqe = false, inject_flush_error = false;
#endif
};
static_assert(std::is_trivially_copyable_v<Link> && std::is_trivially_copyable_v<Storage>);

#if HCU_DIRECT
static_assert(sizeof(mfh_setup) == 144 && sizeof(mfh_grant) == 48);
static_assert(kDepth == MFH_DEPTH && kBlockBytes == MFH_PAGE && MFH_BLOCKS <= kMaxBlocks);
static_assert(MFH_DATA_OFFSET >= MFH_PAGE && MFH_DATA_OFFSET + kDepth * kBlockBytes + MFH_PAGE <= MFH_SQ_OFFSET);
static_assert(MFH_CQ_OFFSET + MFH_CQ_BYTES + MFH_PAGE <= PEER_BYTES);
static_assert((2 * MFH_QID + 2) * MFH_DB_STRIDE <= MFH_PAGE);

#if defined(__HIP__)
__host__ __device__
#endif
inline WritePolicy direct_policy(uint32_t mode) {
    return mode == MFH_FUA ? WritePolicy::Fua :
           mode == MFH_BATCH_FLUSH ? WritePolicy::BatchFlush : WritePolicy::Normal;
}

#if defined(__HIP__)
__host__ __device__
#endif
inline bool direct_mapping_ok(const void* hbm, const void* doorbells, const uint32_t* hdp) {
    const uintptr_t base = uintptr_t(hbm), db = uintptr_t(doorbells), reg = uintptr_t(hdp);
    return base && db && reg && !(base % MFH_PAGE) && !(db % MFH_PAGE) && !(reg % alignof(uint32_t)) &&
           base <= UINTPTR_MAX - PEER_BYTES && db <= UINTPTR_MAX - MFH_PAGE &&
           reg <= UINTPTR_MAX - sizeof(*hdp) &&
           (base + PEER_BYTES <= db || db + MFH_PAGE <= base) &&
           (reg + sizeof(*hdp) <= base || reg >= base + PEER_BYTES) &&
           (reg + sizeof(*hdp) <= db || reg >= db + MFH_PAGE);
}

// Initialize a fresh, stopped link only. The session owns all backing memory.
inline bool bind_direct(Link& out, const mfh_grant& grant, void* hbm, void* doorbells,
                        uint32_t* hdp, uint32_t polls) {
    if (!polls || !mfh_grant_ok(&grant) || !direct_mapping_ok(hbm, doorbells, hdp))
        return false;
    out = Link{};
    out.hbm = static_cast<uint8_t*>(hbm);
    out.db = static_cast<uint32_t*>(doorbells);
    out.hdp = hdp;
    out.grant = grant;
    out.remaining = grant.budget;
    out.policy = direct_policy(grant.policy);
    out.block_count = grant.blocks;
    out.poll_limit = polls;
    return true;
}
#endif

#if defined(__HIP__)
// Enqueue only. n counts links. The device count on each link can span waves.
// Check stream completion, link.fault and each IoStatus before using read data.
int read_submit(const IoBatch* batches, uint32_t n, hipStream_t stream);
#if HCU_DIRECT && MFH_READ_1G && !HCU_SQE_CHECK
// Opt in on the read-only profile. Post min(count, window) now. The same
// read_wait drives refills. Enqueue both on an independent I/O stream for
// continuous progress during compute, joining it before consuming the batch.
int read_submit(const IoBatch* batches, uint32_t n, hipStream_t stream, uint32_t window);
#endif
int read_wait(const IoBatch* batches, uint32_t n, hipStream_t stream);
int write_submit(const IoBatch* batches, uint32_t n, hipStream_t stream);
int write_wait(const IoBatch* batches, uint32_t n, hipStream_t stream);
#endif
#if HCU_DIRECT
} // direct profile
#endif
} // namespace mflashkv::hcu

#if !defined(__HIP__)
#include "detail/hcu_queue.hpp"
namespace mflashkv::hcu::cpu {
inline void read_submit(const IoBatch& b) {
    detail::Scratch scratch{};
    detail::issue(b, Operation::Read, {0, 1, &scratch});
}
inline void read_wait(const IoBatch& b) {
    detail::Scratch scratch{};
    detail::finish(b, Operation::Read, {0, 1, &scratch});
}
inline void write_submit(const IoBatch& b) {
    detail::Scratch scratch{};
    detail::issue(b, Operation::Write, {0, 1, &scratch});
}
inline void write_wait(const IoBatch& b) {
    detail::Scratch scratch{};
    detail::finish(b, Operation::Write, {0, 1, &scratch});
}
} // namespace mflashkv::hcu::cpu
#endif
