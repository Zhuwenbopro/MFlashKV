#pragma once
// Synthetic controller used by the 5.8 and 5.9 private HBM tests only.
#include "mflashkv/hcu_lab.hpp"

namespace hcu_mock {
using namespace mflashkv;
constexpr uint32_t pages = 12281, depth = 1024, words = 1024;
constexpr size_t count = size_t(pages) * words, bytes = (count + 2 * words) * sizeof(uint32_t);
constexpr uint32_t poison = 0x3c3c3c3cu;
static_assert(HCU_DIRECT && !HCU_SQE_CHECK && MFH_READ_1G && MFH_ABI == 3 && !MFH_RW_LBA);
static_assert(MFH_BLOCKS >= pages && MFH_DEPTH == depth && MFH_QID == 2 && MFH_PAGE == 4096);
enum Injection : uint32_t { Good, BadCid, BadQid, BadStatus, Duplicate, Timeout, Hole, CrossDuplicate };
constexpr uint32_t fragment = 769, missing = 255, duplicate_pos = 512;
static_assert(fragment + missing == depth && fragment - missing > 512);
__host__ __device__ constexpr bool positive(Injection inject) {
    return inject == Good || inject == Hole;
}
struct Report {
    uint32_t stalled, bad_db, bad_sqe, early_reuse, emitted, chunks, reversed;
};
// A second replay starts at the previous head/phase, with a new CID origin.
// Position includes the phase bit. No public kernel state is changed here.
struct Cursor {
    uint32_t pos = 0, base = 0, size = pages, fault_after = 0;
    bool drain_status = false;
};

__device__ inline void publish(nvme::Completion* cq, uint32_t pos, uint32_t head, uint32_t cid,
                        uint32_t qid = 2, uint32_t status = 0) {
    const uint32_t phase = 1 ^ ((pos / depth) & 1u);
    const uint64_t entry = head | (uint64_t(qid) << 16) | (uint64_t(cid) << 32) |
                           (uint64_t(status | phase) << 48);
    auto* out = reinterpret_cast<uint64_t*>(cq + pos % depth) + 1;
    __hip_atomic_store(out, entry, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    return;
}

// Each observed SQ tail can contain more than one doorbell. Fetch only part
// of the visible prefix and reverse completion order inside that fragment.
// Absolute CQ ordinals track each slot until its completion is acknowledged.
template <class Work>
__global__ void controller(Work* w, uint8_t* peer, uint32_t* db, uint32_t qd, Injection inject,
                           Cursor start) {
    __shared__ uint32_t take, retired;
    const auto* sq = reinterpret_cast<const volatile nvme::Command*>(peer + MFH_SQ_OFFSET);
    auto* cq = reinterpret_cast<nvme::Completion*>(peer + MFH_CQ_OFFSET);
    auto* data = reinterpret_cast<uint32_t*>(peer + MFH_DATA_OFFSET);
    const uint32_t limit = qd == 1 ? 1 : qd < 32 ? 7 : qd < 128 ? 13 : 31;
    uint32_t first = 0, ack = 0;
    while (first < start.size) {
        // Faults may follow a good, reversed prefix. Wait for the refill
        // before injecting so its outstanding slots must also be retired.
        const bool fault = !positive(inject) && first >= start.fault_after;
        const uint32_t pos = start.pos + first;
        const bool gap = inject == Hole && first == fragment;
        const uint32_t required = inject == BadStatus && start.drain_status ? qd :
                                  inject == Hole && first <= fragment ? fragment :
                                  inject == CrossDuplicate ? duplicate_pos + 1 : inject == Duplicate ? 2 : 1;
        if (!threadIdx.x) {
            take = 0;
            for (uint32_t tries = 0; tries < 5000000; ++tries) {
                const uint32_t tail = __hip_atomic_load(db + 4, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                const uint32_t head = __hip_atomic_load(db + 5, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                ack += (head + depth - (start.pos + ack) % depth) % depth;
                const uint32_t avail = (tail + depth - pos % depth) % depth;
                if (head >= depth || tail >= depth || ack > first || first + avail > start.size ||
                    first + avail - ack > qd || first - ack >= depth) {
                    ++w->report.bad_db;
                    break;
                }
                const uint32_t room = depth - 1 - (first - ack);
                if (avail < required || room < required || (fault && first && avail < qd))
                    continue;
                take = avail < limit ? avail : limit;
                if (take > room)
                    take = room;
                if (fault || required > 1)
                    take = required;
                if (!fault && !positive(inject) && take > start.fault_after - first)
                    take = start.fault_after - first;
                break;
            }
            retired = ack;
            if (!take)
                w->report.stalled = first + 1;
        }
        __syncthreads();
        const uint32_t n = take;
        if (!n || (fault && inject == Timeout))
            return;
        const uint32_t next = first + n, sqhd = (pos + n) % depth;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t seq = first + i;
            const auto& cmd = sq[(pos + i) % depth];
            const uint32_t cid = cmd.cid, slot = nvme::cid_slot(uint16_t(cid), uint16_t(start.base)) & 1023u;
            w->cids[seq] = cid;
            const uint64_t prp = MF_BAR_START + MFH_DATA_OFFSET + uint64_t(slot) * 4096;
            const uint64_t slba = MFH_RO_LBA + uint64_t(w->lba[seq]) * 8;
            if (cmd.opcode != 2 || cmd.nsid != 1 || cid == 65535 || slot >= qd ||
                cmd.prp1 != prp || cmd.prp2 || cmd.slba != slba || cmd.nlb != 7 || cmd.control ||
                cmd.flags || cmd.reserved || cmd.metadata || cmd.dsmgmt || cmd.reftag || cmd.apptag || cmd.appmask)
                atomicAdd(&w->report.bad_sqe, 1u);
            const uint32_t previous = atomicExch(w->retire + slot, next - i);
            if (previous > retired)
                atomicAdd(&w->report.early_reuse, 1u);
        }
        __syncthreads();
        for (uint32_t i = 0; i < n; ++i) {
            const auto& cmd = sq[(pos + i) % depth];
            const uint32_t slot = nvme::cid_slot(cmd.cid, uint16_t(start.base)) & 1023u;
            const uint32_t block = uint32_t((cmd.slba - MFH_RO_LBA) / 8);
            for (uint32_t j = threadIdx.x; j < words; j += blockDim.x)
                data[slot * words + j] = 0xb0000000u + (block << 10) + j;
        }
        __threadfence_system();
        __syncthreads();
        if (fault) {
            if (inject == BadStatus && start.drain_status) {
                // Fail the last request first; the remaining, already posted
                // reads must drain normally, without issuing replacements.
                if (!threadIdx.x) {
                    publish(cq, pos, sqhd, w->cids[next - 1], 2, 2);
                    w->report.emitted = next;
                }
                __syncthreads();
                for (uint32_t j = threadIdx.x + 1; j < n; j += blockDim.x)
                    publish(cq, pos + j, sqhd, w->cids[next - 1 - j]);
                return;
            }
            if (inject == CrossDuplicate) {
                // Gate the entire 513-entry prefix on CQ[0]. Lane 0 must catch
                // the repeated tag even when it arrives on its second pass.
                for (uint32_t j = 1 + threadIdx.x; j < n; j += blockDim.x)
                    publish(cq, pos + j, sqhd, w->cids[first + (j == duplicate_pos ? 0 : j)]);
                __threadfence_system();
                __syncthreads();
                // Leave later entries visible for multiple poll iterations
                // before exposing the gate, even on a partial live snapshot.
                const auto begin = wall_clock64();
                while (wall_clock64() - begin < 25000u)
                    asm volatile("" ::: "memory");
            }
            if (!threadIdx.x) {
                const uint32_t cid = w->cids[first];
                // Put the second duplicate in place before exposing the first.
                if (inject == Duplicate)
                    publish(cq, pos + 1, sqhd, cid);
                publish(cq, pos, sqhd, inject == BadCid ? nvme::advance_cid(uint16_t(cid), depth) : cid,
                        inject == BadQid ? 1 : 2, inject == BadStatus ? 2 : 0);
                w->report.emitted = next;
            }
            return;
        }
        for (uint32_t j = threadIdx.x; j < n; j += blockDim.x)
            if (!gap || j != missing)
                publish(cq, pos + j, sqhd, w->cids[next - 1 - j]);
        __syncthreads();
        if (gap && !threadIdx.x) {
            // Leave CQ[0] in its previous phase across the first wrap. All
            // later CQEs are already valid. No acknowledgement may skip it.
            const uint32_t target = first + missing;
            for (uint32_t tries = 0; tries < 5000000 && ack < target; ++tries) {
                const uint32_t head = __hip_atomic_load(db + 5, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                ack += (head + depth - (start.pos + ack) % depth) % depth;
            }
            if (ack != target)
                ++w->report.bad_db;
            publish(cq, start.pos + target, sqhd, w->cids[next - 1 - missing]);
        }
        __syncthreads();
        if (!threadIdx.x) {
            ++w->report.chunks;
            w->report.reversed += n > 1;
            w->report.emitted = next;
        }
        first = next;
    }
    return;
}
} // namespace hcu_mock
