#pragma once
// Shared by the guarded benchmark, the in-memory session and their CPU tests.
#include "../include/rw.h"
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#ifndef MF_HOST_WAVE
#include <hip/hip_runtime.h>
#endif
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
static_assert(PEER_SKIP + P * SLOTS + P <= RING_OFFSET && RING_OFFSET % P == 0 &&
              RING_OFFSET + sizeof(Rings) + P <= PEER_BYTES && sizeof(Rings) == RING_BYTES);
constexpr L END_LBA = RW_LBA0 + RW_SECTORS;
static_assert(8 * WINDOW == RW_SECTORS);
__device__ static inline void bell(U* addr, U value) {
    __threadfence_system();
    __hip_atomic_store(addr, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence_system();
    return;
}
__device__ static inline L load_cqe(const L* addr) {
    return __hip_atomic_load(addr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
struct Stamps {
    L before[20], after[20], seen[SLOTS], anchor, ack1, ack2, fb, fa, fs, fack1, fack2, fw, checkstart,
        preend;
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
__host__ __device__ inline Cmd fill(U i, U s, U j, L base, U write = 0) {
    Cmd c{};
    L a = base + P * slot(s, j), l = RW_LBA0 + 8ull * blockno(s, j);
    c.dw[0] = (cid(i) << 16) | (write ? 1u : 2u);
    c.dw[1] = 1;
    c.dw[6] = U(a);
    c.dw[7] = U(a >> 32);
    c.dw[10] = U(l);
    c.dw[11] = U(l >> 32);
    c.dw[12] = 7u | (write == MF_FUA ? (1u << 30) : 0u);
    return c;
}
// Mode 1: FUA. 2: normal. 3: normal, then a single NSID 1 Flush.
__host__ __device__ inline Cmd flush_cmd(U i) {
    Cmd c{};
    c.dw[0] = cid(i) << 16;
    c.dw[1] = 1;
    return c;
}
__host__ __device__ inline L flush_completion(U i) {
    return L((i + 1) % D) | (2ull << 16) | (L(cid(i)) << 32) | (L(phase(i)) << 48);
}
__host__ __device__ inline bool valid_flush(const volatile U* dw, U i) {
    for (U k = 0; k < 16; k++)
        if (dw[k] != (k == 0 ? (((0x4100u + i) & 65535) << 16) : (k == 1 ? 1u : 0u)))
            return false;
    return true;
}
__host__ __device__ inline U expected_mask(U n, U k) {
    const U count = n - 32 * k;
    return count >= 32 ? ~0u : (~0u >> (32 - count));
}
__host__ __device__ inline U verify_cqe(L v, U b, U n, U j, U* seen, U& head, U& order, U qid = 1) {
    U index = ((v >> 32) - cid(b)) & 65535, h = v & 65535, advance = (h - b) & (D - 1);
    if ((v >> 48) != phase(b + j) || ((v >> 16) & 65535) != qid || h >= D)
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
#include "../src/verify_lane.hpp"
#include "cq_finish.hpp"
