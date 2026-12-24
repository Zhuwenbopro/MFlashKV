#!/bin/bash
# Linux x86 C++ only. The test binaries use synthetic pages in process memory.
set -euo pipefail
ulimit -c 0
export UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=halt_on_error=1
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'for f in "$dir"/{test_words,test_wave,test_rw,test_session}; do if [[ -f "$f" ]]; then unlink "$f"; fi; done; rmdir "$dir"' EXIT
for san in 0 1; do
    flags=(-O3 -Wall -Wextra -Werror -Wno-unknown-pragmas)
    if ((san)); then flags=(-O2 -g -fsanitize=address,undefined -no-pie); fi
    echo "ASan + UBSan = $san"
    for test in test_words test_wave test_rw test_session; do
        echo "Running $test"
        g++ -std=c++20 -pthread "$test.cpp" -o "$dir/$test" "${flags[@]}"
        timeout 240 "$dir/$test"
    done
    echo "P64 + RW + SESSION HOST PASS san=$san qd=128/256/512/1024 strides=0/32/64"
done
