#!/usr/bin/env bash
# No HIP runtime, privileged operations or block devices.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
out=$(mktemp -d)
trap 'rm -f "$out"/scalar "$out"/cta "$out"/direct "$out"/multi "$out"/roundtrip; rmdir "$out"' EXIT
for check in 0 1; do
    common=(-Iinclude -DHCU_SQE_CHECK="$check" -Wall -Wextra -Werror)
    for san in 0 1; do
        flags=(-O3)
        if ((san)); then
            flags=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie)
        fi
        echo "CPU scalar, SQE check=$check ASan/UBSan=$san"
        "${CXX:-g++}" -std=c++17 -pthread "${common[@]}" "${flags[@]}" tests/test_hcu_local.cpp -o "$out/scalar"
        UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=halt_on_error=1 timeout 90 "$out/scalar"
        "${CXX:-g++}" -std=c++17 -pthread "${common[@]}" "${flags[@]}" -DHCU_DIRECT=1 \
            tests/test_hcu_direct.cpp -o "$out/direct"
        UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=halt_on_error=1 timeout 90 "$out/direct"
        if ((check)); then
            "${CXX:-g++}" -std=c++17 "${common[@]}" "${flags[@]}" -DHCU_DIRECT=1 \
                tests/test_hcu_multi.cpp -o "$out/multi"
            UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=halt_on_error=1 timeout 90 "$out/multi"
            "${CXX:-g++}" -std=c++17 -pthread "${common[@]}" "${flags[@]}" -DHCU_DIRECT=1 \
                tests/test_hcu_roundtrip.cpp -o "$out/roundtrip"
            UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=halt_on_error=1 timeout 90 "$out/roundtrip"
        fi
    done
    echo "CPU CTA, SQE check=$check"
    "${CXX:-g++}" -std=c++20 -O2 -pthread "${common[@]}" tests/test_hcu_cta.cpp -o "$out/cta"
    timeout 90 "$out/cta"
    "${CXX:-g++}" -std=c++20 -O2 -pthread "${common[@]}" -DHCU_DIRECT=1 tests/test_hcu_cta.cpp -o "$out/cta"
    timeout 90 "$out/cta"
done
