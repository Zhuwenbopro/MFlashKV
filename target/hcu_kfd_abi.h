// Private to the DTK HBM owner and Target. Public link and DMA-BUF ABIs stay unchanged.
#pragma once
#include "mflashkv/local_uapi.h"

// Round the fixed SQ, CQ and slot layout up to a 64 KiB GPU page.
#define MFLASHKV_KFD_BYTES ((MFLASHKV_HBM_BYTES + 65535U) & ~65535U)
struct mflashkv_kfd_hbm {
    __u32 index, qid;
    __u64 va;
    __u16 domain;
    __u8 bus, devfn;
    __u32 reserved;
    struct mflashkv_local_ipc ipc;
};
#define MFLASHKV_LOCAL_SET_KFD _IOW('G', 32, struct mflashkv_kfd_hbm)
