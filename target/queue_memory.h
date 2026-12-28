#pragma once
#ifdef __KERNEL__
#include <linux/errno.h>
#else
#include <errno.h>
#endif
#include "mflashkv/target_uapi.h"

/* Validate the entire module-wide layout before taking over any controller.
 * QID 1 stays HBM in mixed mode. List entries use one-based NVMe QIDs. */
static inline int mflashkv_queue_kinds(unsigned int hbm, unsigned int count,
    const unsigned int *dram_qids, unsigned int ndram, unsigned int *kinds)
{
    unsigned int i;

    if (!kinds || !count || count > MFLASHKV_QPS ||
        (ndram && (!hbm || !dram_qids || ndram >= count)))
        return -EINVAL;
#ifndef MFLASHKV_HCU_KFD
    if (ndram)
        return -EOPNOTSUPP;
#endif
    for (i = 0; i < count; ++i)
        kinds[i] = hbm ? MFLASHKV_BUFFER_HBM : MFLASHKV_BUFFER_DRAM;
    for (i = 0; i < ndram; ++i) {
        unsigned int qid = dram_qids[i];
        if (qid <= 1 || qid > count || kinds[qid - 1] == MFLASHKV_BUFFER_DRAM)
            return -EINVAL;
        kinds[qid - 1] = MFLASHKV_BUFFER_DRAM;
    }
    return 0;
}
