#pragma once
// HCU local I/O v1. Only the in-memory transport is available in this build.
// Batch and NVMe layouts: MiniMax-AI/MFlashKV 17bd23b, LICENSES/MiniMax-AI-MIT.txt.
#include "batch.hpp"
#include "nvme.hpp"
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
enum class Fault : uint32_t { None, InvalidLink, Protocol, SqeMismatch, InvalidCompletion, Timeout };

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
struct Link : IoLinkDevice {
    Storage* storage = nullptr;
    uint8_t* media = nullptr; // block_count * 4096 bytes, disjoint from request buffers
    uint32_t block_count = 0;
    WritePolicy policy = WritePolicy::Normal;
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1, next_cid = 0;
    Fault fault = Fault::None;
    Counters stats{};
    Pending pending{};
    uint32_t poll_limit = 1024;
    bool reverse = false, inject_sqe = false, inject_flush_error = false;
};
static_assert(std::is_trivially_copyable_v<Link> && std::is_trivially_copyable_v<Storage>);

#if defined(__HIP__)
// Enqueue only. n counts links. The device count on each link can span waves.
// Check stream completion, link.fault and each IoStatus before using read data.
int read_submit(const IoBatch* batches, uint32_t n, hipStream_t stream);
int read_wait(const IoBatch* batches, uint32_t n, hipStream_t stream);
int write_submit(const IoBatch* batches, uint32_t n, hipStream_t stream);
int write_wait(const IoBatch* batches, uint32_t n, hipStream_t stream);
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
