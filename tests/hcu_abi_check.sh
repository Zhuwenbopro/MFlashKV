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
#define MF_NS_BLOCKS 0x200000000ULL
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
        echo 'Unexpected write profile acceptance' >&2
        exit 1
    fi
}
deny
deny -DMF_RW_LBA=0x100010000ULL
deny -DMF_RW_LAB_ENABLED=1
for lba in 0 8 0x100010001ULL 0x1ffffc000ULL 0xfffffffffffffff8ULL; do
    deny -DMF_RW_LAB_ENABLED=1 "-DMF_RW_LBA=$lba"
done
echo 'HCU ABI PASS absent, misaligned, unguarded and overflowing write windows denied'
