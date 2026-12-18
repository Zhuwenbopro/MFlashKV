#pragma once
#include <linux/types.h>
#include <linux/ioctl.h>
#define NREADS 8
#define RO_QD 2048
/* Shared with struct Rings. Both queues use physically contiguous PRP1
 * storage, 4 KiB pages, and a single QID with one unused slot or more. */
#define RO_SQ_PAGES (RO_QD * 64 / 4096)
#define RO_CQ_PAGES (RO_QD * 16 / 4096)
#define NPAGES (RO_SQ_PAGES + RO_CQ_PAGES)
#define PEER_BYTES (8u * 1024u * 1024u)
#define PEER_SKIP 4096u
#define RO_TAG 0x4100
/* No live identity or address range is built into the public tree. */
#if defined(MF_LAB) || defined(__KERNEL__)
#include <mf_site.h>
#if MF_LAB_ENABLED != 1 || !MF_BAR_START || MF_BAR_END <= MF_BAR_START ||                                    \
    MF_BAR_END - MF_BAR_START < PEER_BYTES || (MF_BAR_START % 4096) || !MF_WINDOW_LBA ||                     \
    (MF_WINDOW_LBA % 8) || MF_NS_BLOCKS < 16384 || MF_WINDOW_LBA > MF_NS_BLOCKS - 16384
#error "Invalid or missing site-specific read-only lab configuration"
#endif
#else
/* Synthetic bus addresses and logical blocks, never used with a controller. */
#define MF_BAR_START 0x100000000ULL
#define MF_BAR_END 0x110000000ULL
#define MF_WINDOW_LBA 0x10000ULL
#endif

/* Eight trusted SQE templates, all relative to the same 8 MiB test window. */
#define RO_LBAS                                                                                              \
    {MF_WINDOW_LBA + 3464, MF_WINDOW_LBA + 11440, MF_WINDOW_LBA + 3032, MF_WINDOW_LBA + 11008,               \
     MF_WINDOW_LBA + 2600, MF_WINDOW_LBA + 10576, MF_WINDOW_LBA + 2168, MF_WINDOW_LBA + 10144}
/* A stale module configured for a different SSD must reject SETUP before
 * touching either PCI function. Both sides construct this independently. */
struct ro_profile {
    __u64 window_lba, ns_blocks, bar_start, bar_end;
    char ssd[13], hcu[13], serial[21], firmware[9];
};
#if defined(MF_LAB) || defined(__KERNEL__)
static const struct ro_profile lab_profile = {MF_WINDOW_LBA, MF_NS_BLOCKS, MF_BAR_START, MF_BAR_END,
                                              MF_LAB_PCI,    MF_HCU_PCI,   MF_LAB_SN,    MF_LAB_FW};
#endif
struct ro_setup {
    __u64 base, va;
    struct ro_profile profile;
    __u32 bytes;
    __u32 flags;
    __u64 prp[NREADS];
    __u32 db_bytes;
    __u32 reserved;
};
/* The ioctl number includes the size of the profile-aware ABI. */
#define RO_SETUP _IOWR('M', 85, struct ro_setup)
#define RO_ARM _IO('M', 82)
#define RO_STOP _IO('M', 84)
