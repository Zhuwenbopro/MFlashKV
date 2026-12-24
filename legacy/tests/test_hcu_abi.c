// No real PCI identities, kernel calls or memlock required.
#include "hcu_endpoint.h"
#include "rw.h"
#include <assert.h>
#include <stdio.h>

_Static_assert(sizeof(struct mfh_setup) == 144 && sizeof(struct mfh_grant) == 48, "ABI size");
_Static_assert(_IOC_SIZE(MFH_SETUP) == sizeof(struct mfh_setup), "ioctl size");
_Static_assert(MFH_SETUP != RW_SETUP && MFH_ARM != RW_ARM && MFH_STOP != RW_STOP, "old RW ABI");
_Static_assert(MFH_SETUP != RO_SETUP && MFH_ARM != RO_ARM && MFH_STOP != RO_STOP, "old RO ABI");

int main(void) {
    const __u64 va = 0x700000000ULL;
    struct mfh_setup req, reply;
    assert(!mfh_init_request(&req, va + 1, MFH_READ_ONLY, 1));
    assert(!mfh_init_request(&req, ~0xfffULL, MFH_READ_ONLY, 1));
    assert(!mfh_init_request(&req, va, MFH_READ_ONLY, 0));
    assert(!mfh_init_request(&req, va, MFH_READ_ONLY, MFH_MAX_BUDGET + 1));
    assert(!mfh_init_request(&req, va, 4, 1));
    for (unsigned policy = MFH_READ_ONLY; policy <= MFH_BATCH_FLUSH; ++policy) {
        int allowed = mfh_init_request(&req, va, policy, 2050);
        if (policy != MFH_READ_ONLY && !MFH_DIRECT_WRITES) {
            assert(!allowed);
            continue;
        }
        assert(allowed && req.grant.lba0 == (policy ? MF_RW_LBA : MF_WINDOW_LBA));
        assert(mfh_request_ok(&req, policy, 2050));
        assert(!mfh_request_ok(&req, policy, 2049) && !mfh_request_ok(&req, policy ^ 1, 2050));
        assert(!mfh_grant_ok(&req.grant));
        reply = req;
        reply.grant.dma_base = MF_BAR_END - PEER_BYTES;
        assert(mfh_response_ok(&req, &reply) && !mfh_request_ok(&reply, policy, 2050));
        // Only the aligned peer DMA base is allowed to change on reply.
        for (unsigned i = 0; i < sizeof(reply); ++i) {
            struct mfh_setup modified = reply;
            ((unsigned char*)&modified)[i] ^= 1;
            assert(mfh_response_ok(&req, &modified) ==
                   (mfh_grant_ok(&modified.grant) && modified.grant.dma_base != reply.grant.dma_base));
        }
        reply.grant.dma_base += MFH_PAGE;
        assert(!mfh_response_ok(&req, &reply));
        reply.grant.dma_base = MF_BAR_START - MFH_PAGE;
        assert(!mfh_response_ok(&req, &reply));
        req.profile.ssd[0] ^= 1;
        assert(!mfh_request_ok(&req, policy, 2050));
    }
    printf("HCU ABI PASS direct_writes=%d setup=%zu\n", MFH_DIRECT_WRITES, sizeof(req));
    return 0;
}
