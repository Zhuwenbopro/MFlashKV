/* Shared 64-bit Linux ABI for a single trusted HCU queue. No implicit write grant. */
#pragma once
#include "ro.h"

/* Large media windows require a matching driver and client. The peer
 * allocation and queue depth are unchanged in all profiles. */
#ifndef MFH_STRESS_1G
#define MFH_STRESS_1G 0
#endif
#ifndef MFH_READ_1G
#define MFH_READ_1G 0
#endif
#ifndef MFH_CONTINUOUS_1G
#define MFH_CONTINUOUS_1G 0
#endif
#if MFH_CONTINUOUS_1G != 0 && MFH_CONTINUOUS_1G != 1
#error "MFH_CONTINUOUS_1G must be 0 or 1"
#endif
#if MFH_CONTINUOUS_1G
#if MFH_STRESS_1G != 1 || !(defined(MF_LAB) || defined(__KERNEL__)) || \
    !defined(MFH_DIRECT_WRITES) || MFH_DIRECT_WRITES != 1
#error "Continuous replay requires the explicitly authorized 1 GiB write site"
#endif
#endif
#if MFH_READ_1G != 0 && MFH_READ_1G != 1
#error "MFH_READ_1G must be 0 or 1"
#endif
#if MFH_READ_1G
#if MFH_STRESS_1G || (defined(MFH_DIRECT_WRITES) && MFH_DIRECT_WRITES)
#error "The 1 GiB read profile cannot enable writes"
#endif
#define MFH_ABI 3u
#define MFH_BLOCKS 262144u
#if defined(MF_LAB) || defined(__KERNEL__)
/* NSZE counts 512-byte LBAs. Validate the span before subtracting it. */
#if !defined(MFH_READ_LBA) || !MFH_READ_LBA || (MFH_READ_LBA % 8) || \
    MF_NS_BLOCKS < MFH_BLOCKS * 8ULL || MFH_READ_LBA > MF_NS_BLOCKS - MFH_BLOCKS * 8ULL
#error "The 1 GiB read profile requires an explicit aligned in-namespace MFH_READ_LBA"
#endif
#elif !defined(MFH_READ_LBA)
#define MFH_READ_LBA 0x100010000ULL /* Synthetic CPU mapping only. */
#endif
#elif MFH_STRESS_1G == 1
#if MFH_CONTINUOUS_1G
#define MFH_ABI 4u
#else
#define MFH_ABI 2u
#endif
#define MFH_BLOCKS 262144u
#elif MFH_STRESS_1G == 0
#define MFH_ABI 1u
#define MFH_BLOCKS 2048u
#else
#error "MFH_STRESS_1G must be 0 or 1"
#endif
#define MFH_QID 2u
#define MFH_DEPTH 1024u
#define MFH_PAGE 4096u
#define MFH_DB_STRIDE 4u
#if MFH_READ_1G
#define MFH_MAX_BUDGET (1u << 24)
#define MFH_RO_LBA MFH_READ_LBA
#else
#if MFH_CONTINUOUS_1G
/* ABI 4 repeats the same scattered plan in the existing guarded window.
 * Each BatchFlush pass includes 424 additional NVMe commands. */
#define MFH_CONTINUOUS_NORMAL_BUDGET (64u * 1011600u)
#define MFH_CONTINUOUS_FUA_BUDGET 1011600u
#define MFH_CONTINUOUS_FLUSH_BUDGET (64u * 1012024u)
#define MFH_MAX_BUDGET MFH_CONTINUOUS_FLUSH_BUDGET
#else
#define MFH_MAX_BUDGET (1u << 20)
#endif
#define MFH_RO_LBA MF_WINDOW_LBA
#endif
#define MFH_DATA_OFFSET PEER_SKIP
#define MFH_SQ_OFFSET (6u * 1024u * 1024u)
#define MFH_SQ_BYTES (MFH_DEPTH * 64u)
#define MFH_CQ_OFFSET (MFH_SQ_OFFSET + MFH_SQ_BYTES)
#define MFH_CQ_BYTES (MFH_DEPTH * 16u)

#define MFH_READ_ONLY 0u
#define MFH_NORMAL 1u
#define MFH_FUA 2u
#define MFH_BATCH_FLUSH 3u

#if defined(MF_LAB) || defined(__KERNEL__)
/* Neither the old RW setup nor a module parameter alone authorizes this ABI. */
#if defined(MFH_DIRECT_WRITES) && MFH_DIRECT_WRITES != 0 && MFH_DIRECT_WRITES != 1
#error "MFH_DIRECT_WRITES must be 0 or 1"
#endif
#if defined(MFH_DIRECT_WRITES) && MFH_DIRECT_WRITES == 1
/* NSZE counts 512-byte LBAs. Leave a 4 MiB guard at each end. Check
 * namespace size first so subtracting the upper bound cannot underflow. */
#if MF_RW_LAB_ENABLED != 1 || !defined(MF_RW_LBA) || (MF_RW_LBA % 8) || MF_RW_LBA <= 8192ULL || \
    MF_NS_BLOCKS < MFH_BLOCKS * 8ULL + 16384ULL || MF_RW_LBA > MF_NS_BLOCKS - MFH_BLOCKS * 8ULL - 8192ULL
#error "HCU direct writes require an explicit aligned window with two 4 MiB guards"
#endif
#define MFH_RW_LBA MF_RW_LBA
#elif MFH_STRESS_1G
#error "The 1 GiB stress profile requires explicit HCU direct write authorization"
#else
#define MFH_RW_LBA 0ULL
#endif
#else
#if defined(__HIP__)
#error "Physical HCU builds require an explicit site profile"
#endif
/* Ordinary CPU memory only. The high word exercises SLBA carry. */
#if MFH_READ_1G
#define MFH_RW_LBA 0ULL
#else
#define MFH_RW_LBA 0x100010000ULL
#endif
#endif

struct mfh_grant {
    __u64 lba0, dma_base;
    __u32 abi, bytes, depth, qid, db_stride, blocks, policy, budget;
};
struct mfh_setup {
    struct ro_profile profile;
    __u64 va;
    struct mfh_grant grant;
};
#define MFH_SETUP _IOWR('M', 100, struct mfh_setup)
#define MFH_ARM _IO('M', 101)
#define MFH_STOP _IO('M', 102)

#if defined(__HIP__)
#define MFH_HD __attribute__((host)) __attribute__((device))
#else
#define MFH_HD
#endif
MFH_HD static inline int mfh_shape_ok(const struct mfh_grant* g) {
#if MFH_CONTINUOUS_1G
    if (!((g->policy == MFH_NORMAL && g->budget == MFH_CONTINUOUS_NORMAL_BUDGET) ||
          (g->policy == MFH_FUA && g->budget == MFH_CONTINUOUS_FUA_BUDGET) ||
          (g->policy == MFH_BATCH_FLUSH && g->budget == MFH_CONTINUOUS_FLUSH_BUDGET)))
        return 0;
#endif
    return g->abi == MFH_ABI && g->bytes == PEER_BYTES && g->depth == MFH_DEPTH &&
           g->qid == MFH_QID && g->db_stride == MFH_DB_STRIDE && g->blocks == MFH_BLOCKS &&
           g->budget && g->budget <= MFH_MAX_BUDGET && g->policy <= MFH_BATCH_FLUSH &&
           (!MFH_STRESS_1G || g->policy != MFH_READ_ONLY) &&
           (!MFH_READ_1G || g->policy == MFH_READ_ONLY) &&
           g->lba0 && g->lba0 == (g->policy == MFH_READ_ONLY ? MFH_RO_LBA : MFH_RW_LBA);
}
MFH_HD static inline int mfh_grant_ok(const struct mfh_grant* g) {
    return mfh_shape_ok(g) && !(g->dma_base % MFH_PAGE) && g->dma_base >= MF_BAR_START &&
           g->dma_base <= MF_BAR_END - PEER_BYTES;
}
#undef MFH_HD

#if defined(MF_LAB) || defined(__KERNEL__)
static inline int mfh_request_ok(const struct mfh_setup* s, __u32 policy, __u32 budget) {
    return !__builtin_memcmp(&s->profile, &lab_profile, sizeof(s->profile)) &&
           s->va && !(s->va % MFH_PAGE) && s->va <= ~0ULL - PEER_BYTES &&
           s->grant.policy == policy && s->grant.budget == budget && !s->grant.dma_base &&
           mfh_shape_ok(&s->grant);
}
#ifndef __KERNEL__
static inline int mfh_init_request(struct mfh_setup* s, __u64 va, __u32 policy, __u32 budget) {
    __builtin_memset(s, 0, sizeof(*s));
    s->profile = lab_profile;
    s->va = va;
    s->grant.lba0 = policy == MFH_READ_ONLY ? MFH_RO_LBA : MFH_RW_LBA;
    s->grant.abi = MFH_ABI;
    s->grant.bytes = PEER_BYTES;
    s->grant.depth = MFH_DEPTH;
    s->grant.qid = MFH_QID;
    s->grant.db_stride = MFH_DB_STRIDE;
    s->grant.blocks = MFH_BLOCKS;
    s->grant.policy = policy;
    s->grant.budget = budget;
    return mfh_request_ok(s, policy, budget);
}
static inline int mfh_response_ok(const struct mfh_setup* request, const struct mfh_setup* response) {
    struct mfh_setup expected = *request;
    if (!mfh_request_ok(request, request->grant.policy, request->grant.budget) ||
        !mfh_grant_ok(&response->grant))
        return 0;
    expected.grant.dma_base = response->grant.dma_base;
    return !__builtin_memcmp(&expected, response, sizeof(expected));
}
#endif
#endif
