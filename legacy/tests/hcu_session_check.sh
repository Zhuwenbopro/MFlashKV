#!/usr/bin/env bash
# Build the real host session against an in-process HIP stub and wrapped Linux
# calls. Refuse to execute if any device access symbol escaped wrapping.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/{session,mf_site.h,hip/hip_runtime.h}; rmdir "$tmp"/hip "$tmp"' EXIT
mkdir "$tmp/hip"
cat >"$tmp/mf_site.h" <<'SITE'
#define MF_LAB_ENABLED 1
#define MF_LAB_PCI "ffff:ff:1f.8"
#define MF_HCU_PCI "ffff:ff:1f.9"
#define MF_LAB_SN "invalid"
#define MF_LAB_FW "invalid!"
#define MF_NS_BLOCKS 0x40000ULL
#define MF_WINDOW_LBA 0x10000ULL
#define MF_BAR_START 0x100000000ULL
#define MF_BAR_END 0x110000000ULL
SITE
cat >"$tmp/hip/hip_runtime.h" <<'HIP'
#pragma once
#include <cassert>
#include <cstring>
#include <string>
using Link = mflashkv::hcu::Link;
alignas(4096) static unsigned char peer[PEER_BYTES], bar[4096], alias_db[4096];
static Link image;
static std::string events;
static char fault;
static int current;
static int step(char c) {
    events += c;
    if (c != fault)
        return 0;
    errno = EIO;
    return -1;
}
enum { hipSuccess, hipDeviceMallocUncached, hipHostRegisterMapped, hipMemcpyHostToDevice,
       hipHostRegisterIoMemory };
static uint32_t hdp;
struct hipDeviceProp_t {
    int warpSize = 64;
    char gcnArchName[24] = "gfx938:xnack-";
    uint32_t* hdpMemFlushCntl = &hdp;
};
int hipGetDevice(int* d) { *d = current; return 0; }
int hipDeviceGetPCIBusId(char* s, int, int) { std::strcpy(s, fault == 'B' ? "wrong" : MF_HCU_PCI); return 0; }
int hipGetDeviceProperties(hipDeviceProp_t* p, int) {
    if (fault == 'Z')
        p->hdpMemFlushCntl = nullptr;
    if (fault == 'I')
        p->hdpMemFlushCntl = reinterpret_cast<uint32_t*>(uintptr_t(&hdp) + 1);
    return 0;
}
int hipExtMallocWithFlags(void** p, size_t n, int flags) {
    assert(n == sizeof(peer) && flags == hipDeviceMallocUncached);
    std::memset(peer, 0xa5, n);
    *p = peer;
    return 0;
}
int hipMalloc(Link** p, size_t n) { assert(n == sizeof(image)); *p = &image; return 0; }
int hipMemset(void* p, int c, size_t n) { std::memset(p, c, n); return 0; }
int hipDeviceSynchronize() { return step('S'); }
int hipHostRegister(void* p, size_t n, int f) {
    assert(p == bar && n == sizeof(bar) && f == (hipHostRegisterMapped | hipHostRegisterIoMemory));
    return step('R');
}
int hipHostGetDevicePointer(void** p, void* v, int) {
    assert(v == bar);
    *p = alias_db;
    return step('P');
}
int hipMemcpy(void* d, const void* s, size_t n, int kind) {
    assert(d == &image && n == sizeof(image) && kind == hipMemcpyHostToDevice);
    std::memcpy(d, s, n);
    return step('C');
}
int hipHostUnregister(void* p) { assert(p == bar); return step('U'); }
int hipFree(void* p) { assert(p == peer || p == &image); return step(p == peer ? 'H' : 'L'); }
HIP
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -I. -Iinclude -I"$tmp" -DMF_LAB=1 -DHCU_DIRECT=1 \
    -Wl,--wrap=open,--wrap=ioctl,--wrap=close,--wrap=mmap,--wrap=munmap -x c++ - -o "$tmp/session" <<'CPP'
#include <cerrno>
#include <cstdarg>
#include "src/hcu_session.hip"
extern "C" int __wrap_open(const char* path, int flags, ...) {
    assert(!std::strcmp(path, "/dev/mfhcu") && (flags & O_CLOEXEC));
    return step('O') ? -1 : 42;
}
extern "C" int __wrap_ioctl(int fd, unsigned long cmd, ...) {
    assert(fd == 42);
    if (cmd == MFH_SETUP) {
        va_list ap;
        va_start(ap, cmd);
        auto* s = va_arg(ap, mfh_setup*);
        va_end(ap);
        assert(mfh_request_ok(s, MFH_READ_ONLY, 10) && s->va == uintptr_t(peer));
        for (auto v : peer)
            assert(!v);
        s->grant.dma_base = MF_BAR_START;
        if (fault == 'X')
            ++s->grant.budget;
        return step('Q');
    }
    assert(cmd == MFH_ARM || cmd == MFH_STOP);
    return step(cmd == MFH_ARM ? 'A' : 'T');
}
extern "C" void* __wrap_mmap(void*, size_t n, int prot, int flags, int fd, off_t offset) {
    assert(n == sizeof(bar) && prot == (PROT_READ | PROT_WRITE) && flags == MAP_SHARED && fd == 42 && !offset);
    return step('M') ? MAP_FAILED : bar;
}
extern "C" int __wrap_munmap(void* p, size_t n) { assert(p == bar && n == sizeof(bar)); return step('N'); }
extern "C" int __wrap_close(int fd) { assert(fd == 42); return step('F'); }

int main() {
    using mflashkv::hcu::Session;
    // The order records sync, open, setup, arm, map, register, get alias, copy, sync.
    const std::string start = "SOQAMRPCS";
    // Teardown must synchronize, unregister, unmap, STOP, close, free link and HBM.
    const std::string end = "SUNTFLH";
    for (const auto& [where, expected] : std::initializer_list<std::pair<char, const char*>>{
             {'B', ""}, {'Z', ""}, {'I', ""},
             {'O', "SOSLH"}, {'Q', "SOQSTFLH"}, {'X', "SOQSTFLH"},
             {'A', "SOQASTFLH"}, {'M', "SOQAMSTFLH"}, {'R', "SOQAMRSNTFLH"},
             {'P', "SOQAMRPSUNTFLH"}, {'C', "SOQAMRPCSUNTFLH"}}) {
        fault = where;
        events.clear();
        Session s;
        assert(s.open(10, 64) < 0 && !s.retained() && !s.link());
        assert(events == expected && s.close() == 0 && s.open(10, 64) == -EALREADY);
    }
    for (char where : std::string("-SUNT")) {
        fault = 0;
        events.clear();
        Session s;
        assert(!s.open(10, 64) && s.link() == &image && events == start);
        assert(image.hbm == peer && image.db == reinterpret_cast<uint32_t*>(alias_db));
        assert(image.hdp == &hdp && !hdp && !image.stats.hdp_flushes);
        assert(image.remaining == 10 && image.poll_limit == 64 && image.grant.policy == MFH_READ_ONLY);
        assert(s.open(10, 64) == -EALREADY);
        fault = where;
        if (where == '-') {
            assert(!s.close() && !s.retained() && !s.close() && events == start + end);
        } else {
            assert(s.close() < 0 && s.retained() && s.close() == -EOWNERDEAD);
            assert(events == start + end.substr(0, end.find(where) + 1));
        }
        assert(!s.link() && s.open(10, 64) == -EALREADY);
    }
    events.clear();
    Session read_only;
    assert(read_only.open(10, 64, MFH_NORMAL) == -EPERM && events.empty());
    std::puts("HCU SESSION CPU PASS stale_reply=1 setup_failures=10 teardown_stops=4 reuse_denied=1");
}
CPP
symbols=$(nm -u "$tmp/session")
if grep -E ' U (open(64)?|ioctl|close|mmap(64)?|munmap)(@|$)' <<<"$symbols"; then
    echo "Unwrapped device call" >&2
    exit 1
fi
"$tmp/session"
