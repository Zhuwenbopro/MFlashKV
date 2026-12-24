#pragma once
#include "queue_dev.hpp"
#include "verbs_dev.hpp"
#include "mflashkv/batch.hpp"
#include <cerrno>

namespace mflashkv::hcu::detail {
// Each CTA dedicates one wave to one link; its leader rings and retires NIC work.
//
// CUDA's warp is 32 lanes; a gfx938 wavefront is 64. Every mask below is therefore
// 64-bit, __ballot returns a 64-bit value, and the resume-prefix scan uses __ffsll.
struct Lanes {
    uint64_t mask;
    uint32_t rank, size, leader;
};
__device__ __forceinline__ Lanes group() {
    const uint32_t size = blockDim.x >= 64 ? 64u : blockDim.x;
    const uint64_t mask = size == 64 ? ~0ull : ((1ull << size) - 1ull);
    return {mask, __lane_id(), size, 0u};
}
__device__ __forceinline__ void sync(const Lanes&) {
    __syncwarp();
}
// A broadcast is also a memory barrier among the lanes: the leader's queue
// updates that precede it are visible to the others afterwards (a shuffle
// alone orders execution, not memory).
__device__ __forceinline__ int bcast(const Lanes&, int v) {
    __syncwarp();
    return __shfl(v, 0);
}
__device__ __forceinline__ uint64_t bcast(const Lanes&, uint64_t v) {
    __syncwarp();
    return __shfl(v, 0);
}
__device__ __forceinline__ uint64_t now_ticks() {
    return __builtin_amdgcn_s_memrealtime();
}
// Writes one WQE at SQ entry `pi`; the caller accounts stats.rdma_ops and
// submits. signal=false posts an unsignaled WQE (a CQE is generated only on
// error); the caller retires it with the signaled WQE that ends the window.
__device__ __forceinline__ void prepare(DeviceLink* q, uint32_t pi, bool write, mflashkv_region r,
                                        uint32_t off, void* local, uint32_t key, uint32_t bytes,
                                        bool signal = true, bool fence = false) {
    const auto& n = q->remote.connection->nic;
    const uint8_t fm_ce_se =
        uint8_t((signal ? kCeCqeAlways : kCeOnError) | (fence ? kFmFence : 0));
    auto* w = wqe_ptr(n, pi);
    store_segment(w + 0, make_ctrl(pi, write ? kOpRdmaWrite : kOpRdmaRead, fm_ce_se, n.sq_num_shift8,
                                   bytes ? 3 : 2, 0));
    store_segment(w + 1, make_raddr(r.addr + off, r.rkey));
    store_segment(w + 2, make_data(uint64_t(local), key, bytes));
}
// Leader only: the doorbell orders every lane's WQE stores that happened
// before the sync preceding it (the release fence in submit is cumulative).
__device__ __forceinline__ void submit_wqes(DeviceLink* q, uint32_t pi) {
    submit(q->remote.connection->nic, pi);
}
// Leader: one WQE at the next free SQ entry (pi + posted). An unsignaled
// entry is retired by the CQE of the next signaled one; the caller rings.
__device__ __forceinline__ void enqueue(DeviceLink* q, const Lanes& L, bool write, mflashkv_region r,
                                        uint32_t off, void* local, uint32_t key, uint32_t bytes,
                                        bool signal, bool fence = false) {
    if (L.rank == 0) {
        prepare(q, uint32_t(q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks), write, r, off,
                local, key, bytes, signal, fence);
        q->statistics.rdma_ops++;
        ++q->state.nic.sq_pending_blocks;
    }
}
__device__ __forceinline__ void ring(DeviceLink* q, const Lanes& L) {
    if (L.rank == 0)
        submit_wqes(q, uint32_t(q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks));
    sync(L);
}
// One WQE covers consecutive remote slots. Each local SGE carries its own address and key.
// Segments are written cooperatively: lane s handles segment s, s + size, ... .
__device__ __forceinline__ uint32_t prepare_sgl(const Lanes& L, DeviceLink* q, uint32_t pi,
                                                const IoRequest* reqs, uint32_t first, uint32_t n,
                                                bool signal, bool write, bool fence = false) {
    const auto& nic = q->remote.connection->nic;
    const uint32_t ds = 2 + n;
    for (uint32_t s = L.rank; s < ds; s += L.size) {
        auto* w = wqe_ptr(nic, pi + s / 4);
        Segment seg;
        if (s == 0) {
            const uint8_t fm_ce_se =
                uint8_t((signal ? kCeCqeAlways : kCeOnError) | (fence ? kFmFence : 0));
            seg = make_ctrl(pi, write ? kOpRdmaWrite : kOpRdmaRead, fm_ce_se, nic.sq_num_shift8, ds, 0);
        } else if (s == 1) {
            seg = make_raddr(q->remote.memory.data.addr + uint64_t(first) * 4096,
                             q->remote.memory.data.rkey);
        } else {
            const auto& req = reqs[first + s - 2];
            seg = make_data(uint64_t(req.address), req.lkey, 4096);
        }
        store_segment(w + (s % 4), seg);
    }
    if (L.rank == 0)
        q->statistics.rdma_ops++;
    return (ds + 3) / 4;
}
// Exactly one nonblocking RNIC CQ check by the leader, result broadcast. No
// unbounded poll helper is used. One CQE retires `wqes` SQ entries, or
// everything posted when wqes is 0: the signaled WQE plus the unsignaled
// ones posted before it (one RC QP completes in order).
__device__ __forceinline__ int finish(DeviceLink* q, const Lanes& L, uint32_t wqes = 0) {
    int rc = 0;
    if (L.rank == 0) {
        auto& cq = q->remote.connection->nic.cq_sq;
        rc = poll_one_cq(cq);
        if (!rc) {
            update_cq_dbrec(cq);
            const uint32_t n = wqes ? wqes : q->state.nic.sq_pending_blocks;
            q->state.nic.sq_reclaim_index += n;
            q->state.nic.sq_pending_blocks -= n;
        }
    }
    return bcast(L, rc);
}
// Queue SQ publication without waiting on the GPU. Ordered target MRs and
// their peer-DMA visibility contract are still required: the small Read is
// the PCIe ordering round trip, and the fenced doorbell waits for it on NIC.
// No success CQE is requested here. The first finish publication ends in a
// signaled WQE and retires this entire chain, including any unsignaled error.
__device__ __forceinline__ void publish_nvme_sq(DeviceLink* q, const Lanes& L, unsigned char* sq,
                                                uint32_t count, uint32_t first) {
    enqueue(q, L, true, q->remote.memory.sq, q->state.nvme.sq_tail * 64, sq, q->local.lkey, first * 64,
            false);
    if (count > first)
        enqueue(q, L, true, q->remote.memory.sq, 0, sq + first * 64, q->local.lkey, (count - first) * 64,
                false);
    const uint32_t last_off = ((q->state.nvme.sq_tail + count - 1) % q->remote.nvme.depth) * 64;
    auto* backend = q->remote.connection;
    enqueue(q, L, false, q->remote.memory.sq, last_off, &backend->ordering_scratch, backend->lkey,
            sizeof(backend->ordering_scratch), false);
    enqueue(q, L, true, q->remote.memory.sqdb, 0, &q->local.storage->sq_doorbell_value, q->local.lkey, 4,
            false, true);
    ring(q, L);
}
} // namespace mflashkv::hcu::detail
