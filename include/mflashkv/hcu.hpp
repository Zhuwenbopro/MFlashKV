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
inline constexpr uint32_t kMaxBlocks = 4096;

enum class WritePolicy : uint32_t { Normal, Fua, BatchFlush };
enum class Fault : uint32_t { None, InvalidLink, Protocol, SqeMismatch, InvalidCompletion, Timeout, Denied };

struct Counters {
    uint64_t sq_doorbells = 0, cq_doorbells = 0;
    uint64_t reads = 0, writes = 0, flushes = 0, sqe_checks = 0;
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
};

// Use one exclusive Link and Storage per batch. Freeze the configuration, request
// descriptors, counts and write sources until wait completes. Writes within one
// batch must target distinct blocks, and read destinations must not overlap.
#if HCU_DIRECT
// Distinct link type and launch symbols prevent linking a simulator against
// a descriptor containing live doorbells, or the reverse.
inline namespace direct_v1 {
#endif
struct Link : IoLinkDevice {
#if HCU_DIRECT
    mfh_grant grant{};
    uint8_t* hbm = nullptr;
    uint32_t* db = nullptr;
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

// Initialize a fresh, stopped link only. The session owns all backing memory.
inline bool bind_direct(Link& out, const mfh_grant& grant, void* hbm, void* doorbells, uint32_t polls) {
    const uintptr_t base = uintptr_t(hbm), db = uintptr_t(doorbells);
    if (!polls || !mfh_grant_ok(&grant) || !base || !db || base % MFH_PAGE || db % MFH_PAGE ||
        base > UINTPTR_MAX - PEER_BYTES || db > UINTPTR_MAX - MFH_PAGE ||
        (db < base + PEER_BYTES && base < db + MFH_PAGE))
        return false;
    out = Link{};
    out.hbm = static_cast<uint8_t*>(hbm);
    out.db = static_cast<uint32_t*>(doorbells);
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
int read_wait(const IoBatch* batches, uint32_t n, hipStream_t stream);
int write_submit(const IoBatch* batches, uint32_t n, hipStream_t stream);
int write_wait(const IoBatch* batches, uint32_t n, hipStream_t stream);
#endif
#if HCU_DIRECT
} // inline namespace direct_v1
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
