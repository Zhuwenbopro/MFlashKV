#!/bin/bash
# Compile-only ABI tests. No lab configuration, controller or HIP runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'unlink "$dir/mf_site.h"; rmdir "$dir"' EXIT

# Dummy identities and a virtual namespace only. A valid read-only profile
# must not implicitly enable the HBM read/write build.
cat >"$dir/mf_site.h" <<'EOF'
#define MF_LAB_ENABLED 1
#define MF_LAB_PCI "invalid-ssd"
#define MF_HCU_PCI "invalid-hcu"
#define MF_LAB_SN "invalid"
#define MF_LAB_FW "invalid!"
#define MF_NS_BLOCKS 0x40000ULL
#define MF_WINDOW_LBA 0x10000ULL
#define MF_BAR_START 0x100000000ULL
#define MF_BAR_END 0x110000000ULL
EOF

check_abi() {
    g++ -std=c++20 -x c++ -fsyntax-only -I"$dir" -DMF_LAB=1 "$@" - <<'EOF'
#include "include/rw.h"
static_assert(RW_SETUP != RO_SETUP && RW_STOP != RO_STOP && RW_ARM != RO_ARM);
static_assert(_IOC_SIZE(RW_SETUP) == sizeof(rw_setup));
static_assert(_IOC_SIZE(RW_CHECK) == sizeof(rw_check));
static_assert(RW_LBA0 == 0x20000ULL);
EOF
}
reject_config() {
    local message
    if message=$(check_abi "$@" 2>&1); then
        echo "Unexpectedly accepted an invalid write profile" >&2
        exit 1
    fi
    [[ "$message" == *"Supply an explicit, guarded"* ]] || { echo "$message" >&2; exit 1; }
}
check_abi -DMF_RW_LAB_ENABLED=1 -DMF_RW_LBA=0x20000ULL
reject_config
reject_config -DMF_RW_LBA=0x20000ULL
reject_config -DMF_RW_LAB_ENABLED=1
for lba in 0 8 0x20001ULL 0x3c000ULL 0xfffffffffffffff8ULL; do
    reject_config -DMF_RW_LAB_ENABLED=1 "-DMF_RW_LBA=$lba"
done
echo 'SITE PASS absent, unaligned, unguarded and overflowing ranges denied'
