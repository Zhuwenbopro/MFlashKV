// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include "queue_dev.hpp"
#include <cerrno>
#include <cstdint>

// Device-side mlx5 verbs. Replaces DOCA GPUNetIO's doca_gpu_dev_verbs_* helpers with
// the equivalent handful of 16-byte WQE segment stores, one CQ poll and one doorbell.
//
// Every encoding below is taken from the mlx5 PRM, not guessed:
//
//   ctrl seg [16 B]:
//     [0..4)   be32  (wqe_index << 8) | opcode
//     [4..8)   be32   qpn << 8 | ds          (ds = number of 16 B segments)
//     [8..12)  00 00 00 fm_ce_se
//     [12..16) be32  imm
//   fm_ce_se: fm = bits 7..5, ce = bits 3..2, se = bit 1
//     ce = 2  -> a CQE is always generated
//     ce = 0  -> a CQE is generated only on error
//     fm = 2  -> fence
//
//   raddr seg [16 B]: be64 raddr | be32 rkey | 4 reserved
//   data  seg [16 B]: be32 byte_count | be32 lkey | be64 addr
//
//   CQE [64 B]: byte 63 = opcode(bits 7..4) | se(bit 1) | owner(bit 0)
//     every slot starts as 0xf1 (opcode INVALID, owner 1), so an untouched slot is
//     never mistaken for a completion. A slot is ours when its owner bit equals the
//     wrap parity of the consumer index, which is what rdma-core's own poll does.
namespace mflashkv::hcu::detail {

// --- ctrl-segment fm_ce_se flags -------------------------------------------
inline constexpr uint8_t kCeCqeAlways = 0x2u << 2;
inline constexpr uint8_t kCeOnError = 0x0u << 2;
inline constexpr uint8_t kFmFence = 0x2u << 5;

// --- opcodes ----------------------------------------------------------------
inline constexpr uint8_t kOpRdmaWrite = 0x08;
inline constexpr uint8_t kOpRdmaRead = 0x10;

// --- CQE opcodes ------------------------------------------------------------
inline constexpr uint8_t kCqeReqErr = 13;
inline constexpr uint8_t kCqeInvalid = 15;
inline constexpr uint8_t kCqeOwnerMask = 1;

// One 16-byte WQE segment as the NIC reads it: an opaque byte image held in four
// words so every store is naturally aligned.
struct alignas(16) Segment {
    uint32_t w[4];
};

// Plain volatile stores. On gfx938 a non-temporal hint buys nothing on a write the
// NIC is about to read, and the system-scope fence before the doorbell is what
// actually establishes the visibility contract.
__device__ __forceinline__ void store_word(volatile uint32_t* dst, uint32_t v) {
    *dst = v;
}
__device__ __forceinline__ void store_segment(Segment* dst, const Segment& v) {
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(dst);
    p[0] = v.w[0];
    p[1] = v.w[1];
    p[2] = v.w[2];
    p[3] = v.w[3];
}

// The SQ ring slot holding the WQE at index `pi`.
__device__ __forceinline__ Segment* wqe_ptr(const NicQueue& n, uint32_t pi) {
    return reinterpret_cast<Segment*>(n.sq_wqe_daddr + (uint64_t(pi & n.sq_wqe_mask) << 6));
}

// --- segment builders -------------------------------------------------------
__device__ __forceinline__ Segment make_ctrl(uint32_t pi, uint8_t opcode, uint8_t fm_ce_se,
                                             uint32_t qpn_shift8, uint32_t ds, uint32_t imm) {
    Segment s{};
    s.w[0] = __builtin_bswap32((pi << 8) | opcode);
    s.w[1] = __builtin_bswap32(qpn_shift8 | (ds & 0x3fu));
    s.w[2] = uint32_t(fm_ce_se) << 24; // three reserved bytes, then fm_ce_se
    s.w[3] = __builtin_bswap32(imm);
    return s;
}

__device__ __forceinline__ Segment make_raddr(uint64_t raddr, uint32_t rkey) {
    Segment s{};
    const uint64_t be = __builtin_bswap64(raddr);
    s.w[0] = uint32_t(be);
    s.w[1] = uint32_t(be >> 32);
    s.w[2] = __builtin_bswap32(rkey);
    s.w[3] = 0;
    return s;
}

__device__ __forceinline__ Segment make_data(uint64_t laddr, uint32_t lkey, uint32_t bytes) {
    Segment s{};
    s.w[0] = __builtin_bswap32(bytes);
    s.w[1] = __builtin_bswap32(lkey);
    const uint64_t be = __builtin_bswap64(laddr);
    s.w[2] = uint32_t(be);
    s.w[3] = uint32_t(be >> 32);
    return s;
}

// --- submit -----------------------------------------------------------------
// A doorbell is the head of a ctrl segment: be32(index << 8) then be32(qpn << 8),
// written as one aligned 64-bit store into the UAR. The DBREC holds the low 16 bits
// of the producer index, big endian.
__device__ __forceinline__ void submit(NicQueue& n, uint32_t pi) {
    // The WQE stores above must be visible system-wide before the NIC is told to look.
    __threadfence_system();
    store_word(n.sq_dbrec, __builtin_bswap32(pi & 0xffffu));
    __threadfence_system();
    Segment db{};
    db.w[0] = __builtin_bswap32(pi << 8);
    db.w[1] = __builtin_bswap32(n.sq_num_shift8);
    db.w[2] = 0;
    db.w[3] = 0;
    // Both halves go out as a single 64-bit store; the upper half is don't-care.
    const uint64_t v = uint64_t(db.w[0]) | (uint64_t(db.w[1]) << 32);
    *reinterpret_cast<volatile uint64_t*>(n.sq_db) = v;
}

// --- completion -------------------------------------------------------------
// One non-blocking check at the current consumer index. 0 when a completion was
// retired, EBUSY when the NIC has not posted yet, -EIO on an error completion.
// cqe_ci advances only on success. Byte 63 is read last: the NIC writes that word
// after the body, so a matching owner bit is what makes the body safe to trust.
__device__ __forceinline__ int poll_one_cq(NicCq& cq) {
    const uint32_t ci = cq.cqe_ci;
    const uint32_t idx = ci & cq.cqe_mask;
    const auto* slot = cq.cqe_daddr + uint64_t(idx) * cq.cqe_size;
    const uint8_t op_own = *reinterpret_cast<const volatile uint8_t*>(slot + 63);
    // Wrap parity: bit `cqe_num` of the consumer index.
    const uint32_t expect_owner = (ci & cq.cqe_num) ? 1u : 0u;
    if ((op_own & kCqeOwnerMask) != expect_owner)
        return EBUSY;
    const uint8_t opcode = uint8_t(op_own >> 4);
    // A slot still carrying its initial 0xf1 is not a completion.
    if (opcode == kCqeInvalid)
        return EBUSY;
    __threadfence_system();
    cq.cqe_ci = ci + 1;
    return opcode == kCqeReqErr ? -EIO : 0;
}

// The NIC keeps only the low 24 bits of the CQ consumer index.
__device__ __forceinline__ void update_cq_dbrec(NicCq& cq) {
    store_word(cq.dbrec, __builtin_bswap32(cq.cqe_ci & 0xffffffu));
}

} // namespace mflashkv::hcu::detail
