#pragma once
#include "batch.hpp"
#include "nvme.hpp"
#include "target_uapi.h"
#include <cstdint>

struct ibv_qp;
struct ibv_cq;
struct ibv_mr;

// Compile-time capacity. Each link uses the depth reported by its endpoint.
#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH 2048
#endif

namespace mflashkv::hcu {
enum class WritePolicy : uint32_t { Normal, Fua, BatchFlush };

struct IoContext;
namespace detail {
enum class WaveResult { Success, NvmeError, TransportError };
struct LinkResources;
struct RdmaQueue;
} // namespace detail

inline constexpr uint32_t kQueueDepth = MFLASHKV_IO_DEPTH;
// Maximum requests in one device submit on one QP. IoBatch may issue several waves.
inline constexpr uint32_t kMaxWaveRequests = kQueueDepth - 1;
static_assert(kQueueDepth == 256 || kQueueDepth == 512 || kQueueDepth == 1024 || kQueueDepth == 2048,
              "The target supports NVMe queue depths 256, 512, 1024 and 2048.");
// A link's actual depth: one the target supports and this build can hold.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}

struct LinkStatistics {
    uint64_t nvme_submitted = 0;
    uint64_t cq_reads = 0;   // snapshot rounds; a wrapped snapshot has two WQEs
    uint64_t data_reads = 0; // 4 KiB page fetches, including retries; not WQEs
    uint64_t sq_doorbells = 0;
    uint64_t cq_doorbells = 0;
    uint64_t rdma_ops = 0;
    uint64_t batches = 0;
    uint64_t failures = 0;
};

struct alignas(4096) LocalStorage {
    nvme::Command nvme_sq_staging[kQueueDepth];
    nvme::Completion nvme_cq_snapshot[kQueueDepth];
    uint32_t sq_doorbell_value;
    uint32_t cq_doorbell_value;
};
struct RemoteNvme {
    uint32_t ssd_id = 0; // application-assigned identity of one SSD/namespace
    uint32_t nsid = 0;
    uint32_t qid = 0;
    uint32_t lba_bytes = 0;
    uint64_t ns_lbas = 0;
    uint32_t depth = 0;
    uint32_t buffer_slots = 0;
    uint64_t first_block = 0;
    uint64_t block_count = 0;
};
struct RemoteMemory {
    mflashkv_region sq{}, cq{}, data{}, sqdb{}, cqdb{};
    uint64_t data_dma[kQueueDepth]{};
    uint32_t buffer_kind = 0;
};
struct NicPeer {
    uint32_t qpn = 0;
    uint8_t gid[16]{};
};

struct LinkLocalDevice {
    LocalStorage* storage = nullptr;
    uint32_t lkey = 0;
};
struct LinkRemoteDevice {
    RemoteNvme nvme{};
    RemoteMemory memory{};
    // Physically local NIC QP, logically dedicated to this remote.
    detail::RdmaQueue* connection = nullptr;
};
struct NvmeState {
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1;
    uint16_t next_cid = 0;
};
struct NicState {
    uint64_t sq_reclaim_index = 0;
    uint32_t sq_pending_blocks = 0; // WQEBBs, not the number of WQEs
};
struct SubmitState {
    uint32_t count = 0; // zero when no wave is in flight
    uint16_t base_cid = 0;
    Operation op = Operation::Read;
    // s_memrealtime ticks, not nanoseconds: the host converts timeout_ns once
    // at prepare_link so the device never has to divide.
    uint64_t deadline = 0;
};
struct LinkStateDevice {
    NvmeState nvme{};
    NicState nic{};
    SubmitState submit{};
    uint32_t fault = 0;
    WritePolicy write_policy = WritePolicy::Fua; // retained across all waves until finish
};
enum class LinkTransport : uint32_t { None, RoCE, Local };
struct DeviceLink : IoLinkDevice {
    LinkTransport transport = LinkTransport::RoCE;
    uint32_t* hdp = nullptr;
    uint64_t link_id = 0, timeout_ticks = 0;
    uint64_t timeout_ns = 0, wall_clock_hz = 0;
    uint32_t rd_atomic = 0;
    LinkLocalDevice local{};
    LinkRemoteDevice remote{};
    LinkStateDevice state{};
    LinkStatistics statistics{};
};

enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };
struct LinkLocal {
    LocalStorage* storage = nullptr; // library-owned GPU command/completion staging only
    ibv_mr* mr = nullptr;            // registration for that control storage, not payload
};
struct LinkConnection {
    NicPeer peer{}, self{};
    ibv_qp* local_qp = nullptr;
    ibv_cq* local_cq = nullptr;
};
struct LinkRemote {
    LinkConnection connection{};
    RemoteNvme nvme{};
    RemoteMemory memory{};
};
// Host descriptor, not a GPU object. Fields are inspectable but library-managed.
// Explicit close is required; the context retains cleanup records on failures.
// Each payload request supplies its own registered address and lkey.
struct IoLink {
    LinkTransport transport = LinkTransport::None;
    IoContext* context = nullptr;
    uint64_t link_id = 0;
    LinkLocal local{};
    LinkRemote remote{};
    DeviceLink* device = nullptr;
    detail::LinkResources* resources = nullptr; // implementation-owned identity
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};
} // namespace mflashkv::hcu
