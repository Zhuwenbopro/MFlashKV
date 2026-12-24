#!/usr/bin/env bash
# The ABI is shared with Kbuild. Exercise its checks as C without a driver.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/{mf_site.h,abi}; rmdir "$tmp"' EXIT
cat >"$tmp/mf_site.h" <<'EOF'
#define MF_LAB_ENABLED 1
#define MF_LAB_PCI "ffff:ff:1f.8"
#define MF_HCU_PCI "ffff:ff:1f.9"
#define MF_LAB_SN "invalid"
#define MF_LAB_FW "invalid!"
#ifndef MF_NS_BLOCKS
#define MF_NS_BLOCKS 0x200000000ULL
#endif
#define MF_WINDOW_LBA 0x10000ULL
#define MF_BAR_START 0x100000000ULL
#define MF_BAR_END 0x110000000ULL
EOF
common=(-Iinclude -I"$tmp" -std=gnu11 -Wall -Wextra -Werror -DMF_LAB=1)
for writes in 0 1; do
    "${CC:-gcc}" "${common[@]}" -DMF_RW_LAB_ENABLED=1 -DMF_RW_LBA=0x100010000ULL \
        -DMFH_DIRECT_WRITES="$writes" tests/test_hcu_abi.c -o "$tmp/abi"
    "$tmp/abi"
done
deny() {
    if "${CC:-gcc}" "${common[@]}" -DMFH_DIRECT_WRITES=1 "$@" -x c -fsyntax-only - \
        <<< '#include "hcu_endpoint.h"' 2>/dev/null; then
        echo 'Unexpected invalid HCU profile acceptance' >&2
        exit 1
    fi
}
deny
deny -DMF_RW_LBA=0x100010000ULL
deny -DMF_RW_LAB_ENABLED=1
for lba in 0 8 0x100010001ULL 0x1ffffc000ULL 0xfffffffffffffff8ULL; do
    deny -DMF_RW_LAB_ENABLED=1 "-DMF_RW_LBA=$lba"
done
stress=(-DMFH_STRESS_1G=1 -DMF_RW_LAB_ENABLED=1)
deny "${stress[@]}" -UMFH_DIRECT_WRITES -DMF_RW_LBA=0x100010000ULL
deny "${stress[@]}" -UMFH_DIRECT_WRITES -DMFH_DIRECT_WRITES=0 -DMF_RW_LBA=0x100010000ULL
deny -DMFH_STRESS_1G=2 -DMF_RW_LAB_ENABLED=1 -DMF_RW_LBA=0x100010000ULL
deny "${stress[@]}" -DMF_NS_BLOCKS=0x20000ULL -DMF_RW_LBA=0x10000ULL
for lba in 8192ULL 0x100010001ULL 0x1ffdfe008ULL 0xfffffffffffffff8ULL; do
    deny "${stress[@]}" "-DMF_RW_LBA=$lba"
done
# Both builds use the same site and the last allowed 1 GiB base. Swapping
# the ABI version or window size alone must also fail before SETUP.
for wide in 0 1; do
    "${CC:-gcc}" "${common[@]}" -DMFH_DIRECT_WRITES=1 -DMF_RW_LAB_ENABLED=1 \
        -DMFH_STRESS_1G="$wide" -DMF_RW_LBA=0x1ffdfe000ULL -x c - -o "$tmp/abi" <<'EOF'
#include "hcu_endpoint.h"
#include <assert.h>
int main(void) {
    struct mfh_setup request, reply;
    const __u64 va = 0x700000000ULL;
    const __u32 budget = 2u * MFH_BLOCKS + 1u;
    assert(MFH_BLOCKS == (MFH_STRESS_1G ? 262144u : 2048u));
    assert(MFH_ABI == (MFH_STRESS_1G ? 2u : 1u));
    assert(MFH_MAX_BUDGET == (1u << 20));
    assert(MFH_RO_LBA == MF_WINDOW_LBA);
    assert(mfh_init_request(&request, va, MFH_READ_ONLY, 1) == !MFH_STRESS_1G);
    for (unsigned p = MFH_NORMAL; p <= MFH_BATCH_FLUSH; ++p) {
        assert(!mfh_init_request(&request, va, p, 64742400u));
        assert(!mfh_init_request(&request, va, p, 64769536u));
        assert(mfh_init_request(&request, va, p, budget));
        assert(request.grant.lba0 == MF_RW_LBA && request.grant.blocks == MFH_BLOCKS);
        reply = request;
        reply.grant.dma_base = MF_BAR_START;
        assert(mfh_response_ok(&request, &reply));
        request.grant.abi = reply.grant.abi = 4u;
        assert(!mfh_request_ok(&request, p, budget) && !mfh_grant_ok(&reply.grant));
        request.grant.abi = reply.grant.abi = MFH_STRESS_1G ? 1u : 2u;
        assert(!mfh_request_ok(&request, p, budget) && !mfh_grant_ok(&reply.grant));
        request.grant.abi = reply.grant.abi = MFH_ABI;
        request.grant.blocks = reply.grant.blocks = MFH_STRESS_1G ? 2048u : 262144u;
        assert(!mfh_request_ok(&request, p, budget) && !mfh_grant_ok(&reply.grant));
        request.grant.abi = reply.grant.abi = 3;
        request.grant.blocks = reply.grant.blocks = 262144;
        request.grant.policy = reply.grant.policy = MFH_READ_ONLY;
        request.grant.lba0 = reply.grant.lba0 = MF_WINDOW_LBA;
        assert(!mfh_request_ok(&request, MFH_READ_ONLY, budget) && !mfh_grant_ok(&reply.grant));
    }
    return 0;
}
EOF
    "$tmp/abi"
done
echo 'HCU ABI PASS 8 MiB and 1 GiB write grants isolated'
echo 'HCU ABI PASS absent, misaligned, unguarded and overflowing write windows denied'

# Opt-in ABI 3 keeps the legacy read profile intact and uses its own LBA.
ro=(-UMFH_DIRECT_WRITES -DMFH_READ_1G=1)
deny "${ro[@]}"
deny "${ro[@]}" -DMF_NS_BLOCKS=0x20000ULL -DMFH_READ_LBA=0x10000ULL
deny -UMFH_DIRECT_WRITES -DMFH_READ_1G=2 -DMFH_READ_LBA=0x10000ULL
for lba in 0 9 0x1ffe00008ULL 0xfffffffffffffff8ULL; do
    deny "${ro[@]}" "-DMFH_READ_LBA=$lba"
done
deny -DMFH_READ_1G=1 -DMFH_READ_LBA=0x10000ULL -DMF_RW_LAB_ENABLED=1 -DMF_RW_LBA=0x100010000ULL
deny "${stress[@]}" -DMFH_READ_1G=1 -DMFH_READ_LBA=0x10000ULL -DMF_RW_LBA=0x100010000ULL
deny "${ro[@]}" -DMFH_STRESS_1G=1 -DMFH_READ_LBA=0x10000ULL
"${CC:-gcc}" "${common[@]}" "${ro[@]}" -DMFH_READ_LBA=0x1ffe00000ULL -x c - -o "$tmp/abi" <<'EOF'
#include "hcu_endpoint.h"
#include <assert.h>
int main(void) {
    struct mfh_setup request, reply;
    const __u64 va = 0x700000000ULL;
    const __u32 budget = MFH_MAX_BUDGET;
    assert(MFH_ABI == 3 && MFH_BLOCKS == 262144 && !MFH_RW_LBA);
    assert(budget == (1u << 24) && MFH_READ_LBA + MFH_BLOCKS * 8ULL == MF_NS_BLOCKS);
    assert(!mfh_init_request(&request, va, MFH_READ_ONLY, 0));
    assert(!mfh_init_request(&request, va, MFH_READ_ONLY, budget + 1));
    assert(mfh_init_request(&request, va, MFH_READ_ONLY, budget));
    assert(request.grant.lba0 == MFH_READ_LBA && request.profile.window_lba == MF_WINDOW_LBA);
    reply = request;
    reply.grant.dma_base = MF_BAR_START;
    assert(mfh_response_ok(&request, &reply));
    for (unsigned other = 1; other <= 4; ++other) {
        if (other == MFH_ABI) continue;
        reply.grant.abi = other;
        assert(!mfh_grant_ok(&reply.grant) && !mfh_response_ok(&request, &reply));
    }
    reply.grant.abi = MFH_ABI;
    reply.grant.lba0 = MF_WINDOW_LBA;
    assert(!mfh_grant_ok(&reply.grant) && !mfh_response_ok(&request, &reply));
    reply.grant.lba0 = MFH_READ_LBA;
    for (unsigned p = MFH_NORMAL; p <= MFH_BATCH_FLUSH; ++p) {
        assert(!mfh_init_request(&request, va, p, budget));
        request.grant.lba0 = MFH_READ_LBA;
        reply.grant.policy = p;
        assert(!mfh_request_ok(&request, p, budget) && !mfh_grant_ok(&reply.grant));
    }
    return 0;
}
EOF
"$tmp/abi"
echo 'HCU ABI PASS 1 GiB read-only grant isolated, bounded, all write modes denied'

# ABI 4 uses the same guarded window as ABI 2. Both the driver and the
# device-side Link must reject any other policy/budget combination.
continuous=("${stress[@]}" -DMFH_CONTINUOUS_1G=1)
deny -DMFH_CONTINUOUS_1G=1 -DMF_RW_LAB_ENABLED=1 -DMF_RW_LBA=0x100010000ULL
deny "${stress[@]}" -DMFH_CONTINUOUS_1G=2 -DMF_RW_LBA=0x100010000ULL
deny "${continuous[@]}" -UMFH_DIRECT_WRITES -DMF_RW_LBA=0x100010000ULL
deny "${continuous[@]}" -UMFH_DIRECT_WRITES -DMFH_DIRECT_WRITES=0 -DMF_RW_LBA=0x100010000ULL
deny "${continuous[@]}" -UMF_RW_LAB_ENABLED -DMF_RW_LBA=0x100010000ULL
deny "${continuous[@]}" -DMFH_READ_1G=1 -DMFH_READ_LBA=0x10000ULL -DMF_RW_LBA=0x100010000ULL
deny "${continuous[@]}" -DMF_NS_BLOCKS=0x20000ULL -DMF_RW_LBA=0x10000ULL
deny "${continuous[@]}"
for lba in 8192ULL 0x100010001ULL 0x1ffdfe008ULL 0xfffffffffffffff8ULL; do
    deny "${continuous[@]}" "-DMF_RW_LBA=$lba"
done
"${CC:-gcc}" "${common[@]}" "${continuous[@]}" -DMFH_DIRECT_WRITES=1 \
    -DMF_RW_LBA=0x1ffdfe000ULL -x c - -o "$tmp/abi" <<'EOF'
#include "hcu_endpoint.h"
#include <assert.h>
int main(void) {
    const __u64 va = 0x700000000ULL;
    const __u32 allowed[] = {0u, 64742400u, 1011600u, 64769536u};
    struct mfh_setup request, reply;
    assert(MFH_ABI == 4 && MFH_BLOCKS == 262144 && MFH_DEPTH == 1024);
    assert(MFH_MAX_BUDGET == 64769536u && MFH_RW_LBA == MF_RW_LBA);
    assert(MFH_RW_LBA + MFH_BLOCKS * 8ULL + 8192ULL == MF_NS_BLOCKS);
    assert(!mfh_init_request(&request, va, MFH_READ_ONLY, allowed[MFH_FUA]));
    assert(!mfh_init_request(&request, va, 4, allowed[MFH_BATCH_FLUSH]));
    for (__u32 p = MFH_NORMAL; p <= MFH_BATCH_FLUSH; ++p) {
        const __u32 n = allowed[p];
        assert(!mfh_init_request(&request, va, p, 0));
        assert(!mfh_init_request(&request, va, p, n + 1));
        assert(!mfh_init_request(&request, va, p, n - 1));
        assert(!mfh_init_request(&request, va, p, 0xffffffffu));
        assert(mfh_init_request(&request, va, p, n));
        reply = request;
        reply.grant.dma_base = MF_BAR_START;
        assert(mfh_response_ok(&request, &reply));
        assert(!mfh_request_ok(&request, p, n - 1));
        for (__u32 q = MFH_NORMAL; q <= MFH_BATCH_FLUSH; ++q) {
            struct mfh_setup forged = request;
            forged.grant.budget = allowed[q];
            reply.grant.budget = allowed[q];
            assert(mfh_request_ok(&forged, p, allowed[q]) == (q == p));
            assert(mfh_grant_ok(&reply.grant) == (q == p));
            assert(mfh_response_ok(&request, &reply) == (q == p));
        }
        reply.grant.budget = n;
        for (__u32 old = 1; old <= 3; ++old) {
            request.grant.abi = reply.grant.abi = old;
            assert(!mfh_request_ok(&request, p, n) && !mfh_grant_ok(&reply.grant));
        }
        request.grant.abi = reply.grant.abi = MFH_ABI;
        request.grant.lba0 += 8;
        reply.grant.lba0 += 8;
        assert(!mfh_request_ok(&request, p, n) && !mfh_grant_ok(&reply.grant));
    }
    return 0;
}
EOF
"$tmp/abi"
echo 'HCU ABI PASS continuous replay requires explicit site, fixed per-policy counts and original guards'
