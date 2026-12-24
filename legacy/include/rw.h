// QID 2 uses HBM. This is a distinct ABI from the original DDR-only driver.
#pragma once
#include "ro.h"

#define RING_OFFSET (6u * 1024u * 1024u)
#define RING_BYTES (NPAGES * 4096u)
#define RW_SECTORS 16384ULL
#define RW_GUARD_SECTORS 8192ULL
#if defined(MF_LAB) || defined(__KERNEL__)
/* An existing read-only configuration must never authorize writes. */
#if MF_RW_LAB_ENABLED != 1 || !defined(MF_RW_LBA) || (MF_RW_LBA % 8) || MF_RW_LBA <= RW_GUARD_SECTORS ||     \
    MF_NS_BLOCKS < RW_SECTORS + 2 * RW_GUARD_SECTORS ||                                                      \
    MF_RW_LBA > MF_NS_BLOCKS - RW_SECTORS - RW_GUARD_SECTORS
#error "Supply an explicit, guarded 8 MiB MF_RW_LBA window in private mf_site.h"
#endif
#define RW_LBA0 MF_RW_LBA
#else
/* Exercise both SLBA words even when running entirely in memory. */
#define RW_LBA0 0x100010000ULL
#endif
#define RW_SALT 0x7c31d9a5u
/* 0 is reserved for read SQEs. Compare is a benchmark schedule only. */
enum WritePolicy { MF_FUA = 1, MF_NORMAL = 2, MF_BATCH_FLUSH = 3 };
#define MF_COMPARE 4u
#define PAIRS 8u
struct rw_check {
    __u32 first, seq, n, ordinal, mode;
};
struct rw_setup {
    struct ro_profile profile;
    __u64 rw_lba, base, va;
    __u32 bytes, policy;
    __u64 prp[NREADS], sq_hbm, cq_hbm;
    __u32 db_bytes, reserved;
};
/* No ioctl number shared with the read-only device. */
#define RW_SETUP _IOWR('M', 90, struct rw_setup)
#define RW_VALIDATE _IO('M', 91)
#define RW_ARM _IO('M', 92)
#define RW_CHECK _IOW('M', 93, struct rw_check)
#define RW_STOP _IO('M', 94)
