#pragma once
// Stages 5.7 and 5.8, test kernels only. Adapted from MiniMax-AI/MFlashKV 17bd23b,
// examples/hip/local_latency.cc (LICENSES/MiniMax-AI-MIT.txt).
// A single CTA owns the QID. A slot is recyclable only after its copy barrier.
#include "mflashkv/hcu_lab.hpp"
#include "mflashkv/detail/hcu_queue.hpp"

// Rebuild the R1 baseline with -DS57_COPY_R1=1. In this kernel DTK can
// split byte-pointer memcpy loads even when the caller knows the alignment.
#ifndef S57_COPY_R1
#define S57_COPY_R1 0
#endif

#ifndef S58_PROBE
#define S58_PROBE 0
#endif
namespace s57 {
using namespace mflashkv;
namespace d = hcu::detail;
static_assert(HCU_DIRECT && MFH_READ_1G && MFH_ABI == 3 && !MFH_RW_LBA && !HCU_SQE_CHECK);
static_assert(MFH_DEPTH == 1024 && MFH_PAGE == 4096 && MFH_BLOCKS == 262144);
constexpr uint32_t limit = 12288, depth57 = MFH_DEPTH, none = 0xffffffffu;
struct Time { uint64_t submit, cqe, done; uint32_t slot; };
struct Stats { uint32_t error, issued, done, loops, empty, sqdb, cqdb, burst; };
struct Window {
    uint64_t snapshot[depth57];
    uint32_t active[depth57], cid[depth57], ready[depth57], free_slot[depth57];
    uint32_t head, tail, released, posted, first, free_count, stop, invalid;
#if S58_PROBE
    uint32_t prefix, issued, claimed[depth57 / 32];
    uint64_t copied_at;
#endif
};

__device__ inline uint64_t now() {
    asm volatile("" ::: "memory");
    uint64_t t = wall_clock64();
    asm volatile("" ::: "memory");
    return t;
}

// The host supplies disjoint private arrays, immutable for this entire launch.
// order is optional for tagged tests. For application scatter it indexes a
// permutation of n distinct destination pages. The default mirrors PR #33.
#if S58_PROBE
// Bit 0 validates CQ entries in parallel. Bit 1 returns slots in parallel.
// Neither variant changes the owner of the queue or the submission order.
template <unsigned Variant>
#endif
__global__ __launch_bounds__(512) void sliding(hcu::Link* link, uint32_t qd, uint32_t n,
        const uint32_t* blocks, uint8_t* dst, bool scatter, Time* stamps, Stats* out,
        const uint32_t* order = nullptr, uint64_t timeout_ticks = 500000000ull) {
#if S58_PROBE
    static_assert(Variant < 4);
    constexpr uint32_t allowed = MFH_BLOCKS;
#else
    constexpr uint32_t allowed = limit;
#endif
    __shared__ Window w;
    const uint32_t lane = threadIdx.x;
    if (!link || !out || gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        blockDim.y != 1 || blockDim.z != 1) return;
    auto& q = *link;
    if (blockDim.x != 512 || !qd || qd >= depth57 || n < qd || n > allowed ||
        !d::valid_endpoint(q) || q.grant.policy != MFH_READ_ONLY || q.pending.active ||
        q.fault != hcu::Fault::None || q.cq_phase > 1 || q.cq_head != q.sq_tail ||
        q.cq_head >= depth57 || q.next_cid >= 65535 || n > q.remaining ||
        !blocks || !dst || !stamps || !timeout_ticks || timeout_ticks > 500000000ull) {
        if (!lane) out->error = 1;
        return;
    }
    const auto v = d::view(q);
    Stats st{};
    if (!lane) {
        w.invalid = 0;
        w.free_count = qd;
        w.head = q.cq_head;
        w.tail = q.sq_tail;
        w.stop = 0;
#if S58_PROBE
        if constexpr (Variant & 1u) {
            w.prefix = qd;
            w.issued = 0;
        }
#endif
    }
    __syncthreads();
    for (uint32_t i = lane; i < n; i += 512)
        if (blocks[i] >= MFH_BLOCKS || (scatter && order && order[i] >= n)) atomicOr(&w.invalid, 1u);
    for (uint32_t s = lane; s < qd; s += 512) {
        w.active[s] = none;
        w.cid[s] = s;
        w.free_slot[s] = qd - 1 - s;
    }
    __syncthreads();
    if (w.invalid) {
        if (!lane) { out->error = 2; q.fault = hcu::Fault::Denied; }
        return;
    }
    uint32_t phase = q.cq_phase;
    if (!lane) q.remaining -= n;
    __syncthreads();
    const uint64_t start = now();
    for (;;) {
        const uint32_t head = w.head, prior_phase = phase;
        for (uint32_t j = lane; j < qd; j += 512) {
            const uint64_t word = d::acquire_cqe(v.cq[(head + j) % depth57]);
            w.snapshot[j] = word;
#if S58_PROBE
            if constexpr (Variant & 1u) {
                // One reduction per hardware wave. Ignore CQEs beyond the
                // first phase mismatch, including when the snapshot wraps.
                const uint32_t expected = phase ^ uint32_t(head + j >= depth57);
                const auto holes = __ballot(((word >> 48) & 1u) != expected);
                if (holes && !(lane % 64))
                    atomicMin(&w.prefix, (j & ~63u) + uint32_t(__builtin_ctzll(holes)));
            }
#endif
        }
#if S58_PROBE
        if constexpr (Variant & 1u)
            if (lane < depth57 / 32) w.claimed[lane] = 0;
#endif
        __syncthreads();
        uint32_t count = 0;
#if S58_PROBE
        if constexpr (Variant & 1u) {
            count = w.prefix;
            for (uint32_t j = lane; j < count; j += 512) {
                const uint64_t word = w.snapshot[j];
                const uint32_t cid = uint16_t(word >> 32), s = cid % depth57;
                if (s >= qd || uint16_t(word) >= depth57 || uint16_t(word >> 16) != MFH_QID ||
                    (word >> 49)) {
                    atomicOr(&w.invalid, 1u);
                    continue;
                }
                // One claim per slot for the whole prefix (both 512-entry
                // halves). Only its winner may touch the generation/tag.
                const uint32_t mask = 1u << (s % 32);
                if (atomicOr(&w.claimed[s / 32], mask) & mask) {
                    atomicOr(&w.invalid, 1u);
                    continue;
                }
                const uint32_t id = w.active[s];
                if (cid != w.cid[s] || id == none || id >= w.issued) {
                    atomicOr(&w.invalid, 1u);
                    continue;
                }
                stamps[id].cqe = now();
                w.ready[j] = s;
                w.cid[s] = (cid + depth57) % (63 * depth57);
            }
            __syncthreads();
            if (head + count >= depth57) phase ^= 1u;
            if (!lane) {
                if (w.invalid || count > st.issued - st.done) st.error = 3;
                else w.head = (head + count) % depth57;
            }
        } else
#endif
        if (!lane) {
            for (; count < qd; ++count) {
                const uint64_t word = w.snapshot[count];
                const uint32_t status = uint32_t(word >> 48);
                if ((status & 1u) != phase) break;
                const uint32_t cid = uint16_t(word >> 32), s = cid % depth57;
                if (s >= qd || uint16_t(word) >= depth57 || uint16_t(word >> 16) != MFH_QID ||
                    (status >> 1) || cid != w.cid[s] || w.active[s] == none ||
                    w.active[s] >= st.issued || st.done + count >= st.issued) {
                    st.error = 3;
                    break;
                }
                stamps[w.active[s]].cqe = now();
                w.ready[count] = s;
                // Tag generations in the high bits. Invalidate a duplicate
                // immediately, including two entries in the same snapshot.
                w.cid[s] = (cid + depth57) % (63 * depth57);
                if (++w.head == depth57) { w.head = 0; phase ^= 1u; }
            }
        }
        if (!lane) {
            if ((++st.loops & 1023u) == 0 && !st.error && now() - start > timeout_ticks) st.error = 4;
            if (st.error) {
                // Leave head and phase at the last acknowledged prefix.
                w.head = head;
                phase = prior_phase;
                w.stop = 1;
            } else if (count) {
                d::ring(v.cq_db, w.head);
                ++st.cqdb;
                if (count > st.burst) st.burst = count;
            } else ++st.empty;
            w.released = count;
        }
        __syncthreads();
        if (w.stop) break;
        const uint32_t released = w.released;
        for (uint32_t j = lane / 32; j < released; j += 16) {
            const uint32_t s = w.ready[j], id = w.active[s];
            const uint32_t page = scatter ? (order ? order[id] : id) : s;
#if S57_COPY_R1
            d::DefaultRead{}.move(dst + size_t(page) * 4096, v.slots[s], lane % 32, 32);
#else
            // PR #33 copy_page fast path. Both base pointers are page-aligned
            // for this harness. Keep a safe path for byte-aligned pointers.
            auto* to = dst + size_t(page) * 4096;
            const auto* from = v.slots[s];
            if ((uintptr_t(to) | uintptr_t(from)) & 7u) {
                d::copy_page(to, from, lane % 32, 32);
            } else {
                const auto* src64 = reinterpret_cast<const uint64_t*>(from) + lane % 32;
                auto* dst64 = reinterpret_cast<uint64_t*>(to) + lane % 32;
                uint64_t tmp[16];
#pragma unroll
                for (unsigned k = 0; k < 16; ++k) tmp[k] = src64[k * 32];
#pragma unroll
                for (unsigned k = 0; k < 16; ++k) dst64[k * 32] = tmp[k];
            }
#endif
        }
        __syncthreads();
#if S58_PROBE
        if constexpr (Variant & 2u) {
            // All copy groups have retired. Broadcast a single delivery
            // timestamp and allocate a disjoint range of the same LIFO.
            if (!lane) {
                w.copied_at = now();
                w.free_count += released;
            }
            __syncthreads();
            for (uint32_t j = lane; j < released; j += 512) {
                const uint32_t s = w.ready[j];
                stamps[w.active[s]].done = w.copied_at;
                w.active[s] = none;
                w.free_slot[w.free_count - released + j] = s;
            }
        } else
#endif
        if (!lane) {
            const uint64_t t = now();
            for (uint32_t j = 0; j < released; ++j) {
                const uint32_t s = w.ready[j];
                stamps[w.active[s]].done = t;
                w.active[s] = none;
                w.free_slot[w.free_count++] = s;
            }
        }
        if (!lane) {
            st.done += released;
            w.posted = w.free_count < n - st.issued ? w.free_count : n - st.issued;
            w.first = st.issued;
        }
        __syncthreads();
        const uint32_t posted = w.posted;
        if (posted) {
            const uint32_t first = w.first, tail = w.tail, free_count = w.free_count;
            for (uint32_t j = lane; j < posted; j += 512) {
                const uint32_t s = w.free_slot[free_count - 1 - j], id = first + j;
                nvme::Command cmd{};
                nvme::fill_rw(cmd, nvme::kRead, uint16_t(w.cid[s]), 1, d::slot_dma(q, s), blocks[id], 8);
                cmd.slba += q.grant.lba0;
                w.active[s] = id;
                stamps[id].slot = s;
                v.sq[(tail + j) % depth57] = cmd;
                stamps[id].submit = now();
            }
            __syncthreads();
            __threadfence_system();
            __syncthreads();
            if (!lane) {
                w.free_count -= posted;
                st.issued += posted;
                w.tail = (tail + posted) % depth57;
                d::flush_hdp(q.hdp);
                d::ring(v.sq_db, w.tail);
                ++st.sqdb;
            }
        }
#if S58_PROBE
        if constexpr (Variant & 1u) {
            if (!lane) {
                w.prefix = qd;
                w.issued = st.issued;
            }
        }
#endif
        if (!lane && st.done == n) w.stop = 1;
        __syncthreads();
        if (w.stop) break;
    }
    if (!lane) {
        if (st.error) q.fault = st.error == 4 ? hcu::Fault::Timeout : hcu::Fault::InvalidCompletion;
        q.sq_tail = w.tail;
        q.cq_head = w.head;
        q.cq_phase = phase;
        q.next_cid = (q.next_cid + st.issued) % 65535;
        q.stats.sq_doorbells += st.sqdb;
        q.stats.cq_doorbells += st.cqdb;
        q.stats.hdp_flushes += st.sqdb;
        q.stats.reads += st.issued;
        *out = st;
    }
}
} // namespace s57
