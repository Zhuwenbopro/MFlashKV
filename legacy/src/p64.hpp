#pragma once
// Single owner, QID 1, 2048 entries. One wave per launch, up to 1024 READs per batch.
// Device publication follows the MFlashKV HIP #33 release/acquire protocol.
#ifndef MF_HOST_WAVE
#include <hip/hip_runtime.h>
#endif
#include <cstdint>
#include <cstddef>
#include "../include/ro.h"
using U = uint32_t;
using L = uint64_t;
constexpr U P = 4096, D = RO_QD, W = P / 4, N = NREADS, START = PEER_SKIP / 4, MAX = 4096, SLOTS = 1024,
            WINDOW = 2048;
static_assert(D == 2048 && N == 8 && START + N * W < PEER_BYTES / 4);
struct alignas(64) Cmd {
    U dw[16];
};
struct alignas(16) Cqe {
    L unused, word;
};
struct alignas(4096) Rings {
    Cmd sq[D];
    Cqe cq[D];
};
static_assert(sizeof(Rings) == NPAGES * 4096 && offsetof(Rings, cq) == 32 * 4096 && sizeof(Cmd) == 64 &&
              sizeof(Cqe) == 16);
struct Map {
    L dma[N];
};
__host__ __device__ static inline U page(U i) {
    return (i + i / D) % N;
}
__host__ __device__ static inline Cmd make(U i, Map m) {
    const L allowed[N] = RO_LBAS;
    U k = page(i);
    L addr = m.dma[k], lba = allowed[k];
    Cmd c{};
    c.dw[0] = ((RO_TAG + i) << 16) | 2u;
    c.dw[1] = 1;
    c.dw[6] = U(addr);
    c.dw[7] = U(addr >> 32);
    c.dw[10] = U(lba);
    c.dw[11] = U(lba >> 32);
    c.dw[12] = 7;
    return c;
}
__device__ static inline void bell(U* addr, U value) {
    __threadfence_system();
    __hip_atomic_store(addr, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence_system();
    return;
}
__device__ static inline L load_cqe(const L* addr) {
    return __hip_atomic_load(addr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void templates(Rings* r, Map m) {
    if (threadIdx.x < N)
        r->sq[threadIdx.x] = make(threadIdx.x, m);
    __threadfence_system();
    return;
}
// first is the running SQ/CQ sequence, including wraps. dma points to
// slot zero, one guard page past the start of the mapped HBM allocation.
// timeout and timestamps are wall_clock64 ticks, not core cycles.
struct Plan {
    U first, seq, qd, batches, poison;
    L dma, timeout;
};
struct Record {
    L begin, posted, ready, checked;
    U rc, which, retired, order;
    L first_db;
    U bells, early;
};
__host__ __device__ inline U blockno(U seq, U j) {
    return 2 * ((seq * 79 + 137 + 613 * j) & 1023) + (seq & 1);
}
__host__ __device__ inline U slot(U seq, U j) {
    return (191 * j + seq * 7) & 1023;
}
__host__ __device__ inline U cid(U i) {
    return (RO_TAG + i) & 0xffffu;
}
__host__ __device__ inline U phase(U i) {
    return 1u ^ ((i / D) & 1);
}
__host__ __device__ inline Cmd fill(U i, U s, U j, L base) {
    Cmd c{};
    L a = base + P * slot(s, j), l = MF_WINDOW_LBA + 8ull * blockno(s, j);
    c.dw[0] = (cid(i) << 16) | 2;
    c.dw[1] = 1;
    c.dw[6] = U(a);
    c.dw[7] = U(a >> 32);
    c.dw[10] = U(l);
    c.dw[11] = U(l >> 32);
    c.dw[12] = 7;
    return c;
}
__host__ __device__ inline U expected_mask(U n, U k) {
    const U count = n - 32 * k;
    return count >= 32 ? ~0u : (~0u >> (32 - count));
}
__host__ __device__ inline U verify_cqe(L v, U b, U n, U j, U* seen, U& head, U& order) {
    U index = ((v >> 32) - cid(b)) & 65535, h = v & 65535, advance = (h - b) & (D - 1);
    if ((v >> 48) != phase(b + j) || ((v >> 16) & 65535) != 1 || h >= D)
        return 5;
    if (index >= n || (seen[index >> 5] & (1u << (index & 31))))
        return 6;
    if (advance < head || advance > n || advance < index + 1)
        return 7;
    seen[index >> 5] |= 1u << (index & 31);
    head = advance;
    order += (index != j);
    return 0;
}
#include "verify_lane.hpp"
#include "cq_finish.hpp"
static_assert(D == 2048 && sizeof(U) == 4 && sizeof(Cmd) == 16 * sizeof(U));
// Issue complete, checked windows. No live SQE is overwritten: n<=1024,
// D=2048 and each batch begins with the previous batch fully drained.
// For the one-bell control we use the same 64-entry generation windows.
template <U Stride, bool Inject>
__device__ inline void submit_series(Rings* r, U* db, U* expected, U b, U n, U s, L dma, U& fault, Record& x,
                                     U* abortFlag, L begin, L limit, U trial) {
    static_assert(Stride == 0 || Stride == 32 || Stride == 64);
    constexpr U width = Stride == 32 ? 32 : 64;
    const U lane = threadIdx.x;
    U early = 0, nb = 0;
    for (U off = 0; off < n; off += width) {
        const U j = off + lane;
        U rc = 0;
        // Inspect up to a wave of previously submitted completions without
        // waiting or acknowledging any. Never inspect an unposted command
        // as complete. Recheck every CQE in finish_wave, including all
        // cross-segment CID and SQHD invariants, before the only CQ ack.
        L sample = 0;
        const U probe = early + lane;
        if (Stride && probe < off)
            sample = load_cqe(&r->cq[(b + probe) % D].word);
        if (lane < width) {
            const U i = b + j, pos = i % D;
            const L old = load_cqe(&r->cq[pos].word);
            if (((old >> 48) & 1) == phase(i))
                rc = 2;
            Cmd c = fill(i, s, j, dma);
#pragma unroll
            for (U k = 0; k < 16; k++) {
                expected[16 * lane + k] = c.dw[k];
                if (Inject && trial == 1 + j * 16 + k)
                    c.dw[k] ^= 1u << (trial & 31);
            }
            r->sq[pos] = c;
            __threadfence_system();
        }
        if (Stride && off) {
            const bool visible = probe < off && ((sample >> 48) & 1) == phase(b + probe);
            const L missing = ~L(__ballot(visible));
            early += missing ? U(__builtin_ctzll(missing)) : 64u;
            if (visible) {
                const U h = U(sample) & 65535u, dist = (h - b) & (D - 1);
                const U idx = (U(sample >> 32) - cid(b)) & 65535u;
                if ((sample >> 48) != phase(b + probe) || ((sample >> 16) & 65535) != 1 || h >= D)
                    rc = 5;
                else if (idx >= off)
                    rc = 6;
                else if (dist > off || dist < idx + 1)
                    rc = 7;
            }
        }
        __syncthreads();
        if (lane_diff(r, expected, b + off, width, lane))
            rc = 3;
        const bool ring = Stride || off + width == n;
        if (!lane && ring) {
            if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
                rc = 9;
            else if (wall_clock64() - begin > limit)
                rc = 4;
        }
        const L bad = __ballot(rc != 0);
        if (bad) {
            const U first = U(__builtin_ctzll(bad));
            if (lane == first) {
                fault = rc;
                x.which = (rc >= 5 && rc <= 7) ? probe : off + (lane >> 4);
            }
            return;
        }
        if (!lane && ring) {
            bell(db + 2, (b + off + width) % D);
            ++nb;
            if (nb == 1 || off + width == n) {
                const L now = wall_clock64();
                if (nb == 1)
                    x.first_db = now;
                if (off + width == n) {
                    x.posted = now;
                    x.early = early;
                }
            }
            x.bells = nb;
        }
        __syncthreads();
    }
    return;
}
// issue<64> is the P64 path. Strides 0 and 32 are offline controls.
// One 64-lane workgroup exclusively owns this queue pair.
template <U Stride>
__global__ void issue(Rings* r, U* db, volatile U* dst, const U* ref, const Plan* plan, Record* out, L* words,
                      U* abortFlag) {
    const U lane = threadIdx.x;
    const Plan p = *plan;
    const U n = p.qd;
    __shared__ U fault;
    __shared__ U expected[64 * 16];
    __shared__ U cq_seen[32];
    __shared__ L begin;
    if (!lane)
        fault = 0;
    __syncthreads();
    if (blockDim.x != 64 || (n < 128 || n > SLOTS || (n & (n - 1))) || p.batches > MAX / n || !p.batches ||
        p.dma % 4096 || p.dma < MF_BAR_START || p.dma > MF_BAR_END - SLOTS * P) {
        if (!lane)
            out[0].rc = 1;
        return;
    }
    for (U t = 0; t < p.batches; t++) {
        Record& x = out[t];
        const U s = p.seq + t, b = p.first + t * n;
        if (p.poison) {
            for (U j = 0; j < n; j++)
                for (U v = lane; v < W; v += 64)
                    dst[START + slot(s, j) * W + v] = ~ref[blockno(s, j) * W + v];
            __threadfence_system();
        }
        __syncthreads();
        if (!lane) {
            if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
                fault = 9;
            begin = wall_clock64();
            x.begin = begin;
        }
        if (lane < 32)
            cq_seen[lane] = 0;
        __syncthreads();
        if (!fault)
            submit_series<Stride, false>(r, db, expected, b, n, s, p.dma, fault, x, abortFlag, begin,
                                         p.timeout, 0);
        __syncthreads();
        if (!fault)
            finish_wave(r, b, n, begin, p.timeout, cq_seen, fault, x, words + t * n, db);
        __syncthreads();
        if (!fault) {
            __threadfence_system();
            for (U j = 0; j < n; j++)
                for (U v = lane; v < W; v += 64)
                    if (dst[START + slot(s, j) * W + v] != ref[blockno(s, j) * W + v])
                        atomicOr(&fault, 16u);
        }
        __syncthreads();
        if (!lane) {
            x.rc = fault;
            x.checked = wall_clock64();
        }
        __syncthreads();
        if (fault)
            return;
    }
}
