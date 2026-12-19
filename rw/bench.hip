// Restricted prototype: QID 2 HBM only during real I/O. One fixed 8 MiB window.
// Device publication follows the MFlashKV HIP #33 release/acquire protocol.
#include <hip/hip_runtime.h>
#include <sys/ioctl.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <set>
#include <string>
#include <vector>
#include <cerrno>
#include "io.hpp"

template <U Stride> __global__ void segment_cases(Rings* dummy, U* result, U n, U start) {
    negative<Stride>(dummy, result, n, start);
    return;
}
// Reverse completions and fault cases in emulated memory only. Test both
// CID wrap (0xbf00) and ring phase changes (D) with independent origins.
__global__ void cq_cases(Rings* dummy, U* result, U n, L timeout, U origin, U qid = 1) {
    __shared__ U seen[32], fault;
    __shared__ L saved[1024];
    const U t = blockIdx.x, lane = threadIdx.x, b = origin - n / 2;
    U* db = result + 4 * t;
    Rings* r = dummy + t;
    if (lane < 32)
        seen[lane] = 0;
    if (!lane)
        fault = 0;
    for (U j = lane; j < n; j += 64) {
        U status = phase(b + j), queue = qid, id = cid(b + (t == 0 ? n - 1 - j : j));
        U head = (b + n) % D;
        if (t == 1 && j == 0)
            status ^= 1;
        if (t == 2 && j == n / 2)
            status ^= 1;
        if (t == 3 && j == 1)
            status |= 2;
        if (t == 4 && j == 1)
            queue = 3 - qid;
        if (t == 5 && j == 1)
            id = cid(b);
        if (t == 6 && j == 1)
            id = cid(b + n);
        if (t == 7 && j == 1)
            head = (b + n - 1) % D;
        if (t == 8 && j == 1)
            head = D;
        if (t == 9 && j == 1)
            head = (b + n + 1) % D;
        if (t == 10 && j == n - 1)
            id = cid(b);
        if (t == 11 && j == (n > 64 ? 64u : n / 2))
            head = (b + n - 1) % D;
        r->cq[(b + j) % D].word = L(head) | (L(queue) << 16) | (L(id) << 32) | (L(status) << 48);
        __threadfence_system();
    }
    __syncthreads();
    Record x{};
    finish_wave(r, b, n, wall_clock64(), timeout, seen, fault, x, saved, db, qid);
    __syncthreads();
    if (!lane) {
        db[0] = fault;
        db[1] = x.retired;
        db[2] = x.order;
    }
    return;
}
static void check(bool b, const char* what) {
    if (!b)
        throw std::runtime_error(what);
}
#define HIP(x)                                                                                               \
    do {                                                                                                     \
        auto e = (x);                                                                                        \
        if (e != hipSuccess) {                                                                               \
            fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e));                                           \
            throw std::runtime_error(#x);                                                                    \
        }                                                                                                    \
    } while (0)
static U ref[WINDOW * W], expected[PEER_BYTES / 4], copyback[PEER_BYTES / 4];
static Record trace[MAX];
static L words[MAX];
static U simulated_media[WINDOW * W];
static void set_page(U block, U gen) {
    U* w = ref + block * W;
    U seed = RW_SALT ^ gen * 0x9e3779b9u ^ block * 0x85ebca6bu;
    w[0] = RW_SALT;
    w[1] = block;
    w[2] = gen;
    w[3] = seed;
    for (U i = 4; i < W; i++)
        w[i] = (seed + i * 0x27d4eb2du) ^ (i * 0x632be59bu);
    return;
}
static void validate_command(const Cmd& cmd, U first, U seq, U j, L base, U write) {
    const L page = 2 * ((seq * 79 + 137 + j * 613) % 1024) + seq % 2;
    const L a = base + 4096ull * ((j * 191 + seq * 7) % 1024);
    const L lba = RW_LBA0 + 8 * page;
    const U d[16] = {(((0x4100 + first + j) & 65535) << 16) | (write ? 1u : 2u),
                     1,
                     0,
                     0,
                     0,
                     0,
                     U(a),
                     U(a >> 32),
                     0,
                     0,
                     U(lba),
                     U(lba >> 32),
                     write == MF_FUA ? 0x40000007u : 7u,
                     0,
                     0,
                     0};
    check(!memcmp(&cmd, d, 64) && lba >= RW_LBA0 && lba + 8 <= RW_LBA0 + 8 * WINDOW, "invalid I/O command");
    return;
}
using Clock = std::chrono::steady_clock;
static bool stop() {
    return access("ABORT", F_OK) == 0 || errno != ENOENT;
}
[[noreturn]] static void hold(const char* s) {
    fprintf(stderr, "QUARANTINE %s: pid=%d, keep HBM and controller pinned\n", s, getpid());
    for (;;)
        sleep(60);
}
int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    Options opt;
    if (argc < 2 || !parse_options(argc - 2, argv + 2, opt)) {
        fprintf(stderr, "Invalid or duplicate option, stopped before device access.\n");
        return 2;
    }
    const U policy = opt.policy;
    const bool strict = opt.strict;
    const U span = policy == MF_COMPARE ? 4u : 2u;
    printf("POLICY %u\nVALIDATION %s\n", policy, strict ? "Strict" : "Default");
#ifdef MF_LAB
    const bool ro = !strcmp(argv[1], "--wrap-read-only");
    const bool real = ro || !strcmp(argv[1], "--bound-rw");
#else
    constexpr bool real = false, ro = false;
    if (strcmp(argv[1], "--simulate")) {
        fprintf(stderr, "This build only accepts --simulate.\n");
        return 2;
    }
#endif
    int fd = -1, ok = 0, rate = 0;
    void* mm = MAP_FAILED;
    void* view = MAP_FAILED;
    bool registered = false, started = false;
    bool inflight = false;
    try {
        check(real || !strcmp(argv[1], "--simulate"), "argument");
        if (real) {
            int f = open("ref.bin", O_RDONLY | O_NOFOLLOW);
            struct stat st{};
            check(f >= 0 && fstat(f, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == sizeof(ref) &&
                      read(f, ref, sizeof(ref)) == sizeof(ref) && !close(f),
                  "load reference");
        }
        memcpy(simulated_media, ref, sizeof(ref));
        char bus[64] = {};
        hipDeviceProp_t props{};
        HIP(hipSetDevice(0));
        HIP(hipDeviceGetPCIBusId(bus, 64, 0));
        HIP(hipGetDeviceProperties(&props, 0));
#ifdef MF_LAB
        if (real)
            check(!strcasecmp(bus, MF_HCU_PCI), "HCU PCI identity");
#endif
        check(!strncmp(props.gcnArchName, "gfx938", 6) && props.warpSize == 64, "wrong HCU");
        HIP(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, 0));
        check(rate == 25000, "clock");
        printf("mode=%s hcu=%s rate_khz=%d QID=2 QD=1/4/16/64/128/256/512/1024 depth=2048\n",
               real ? "SSD" : "emulation", bus, rate);
        constexpr U depths[] = {128, 256, 512, 1024};

        // The controller requires contiguous queues. Request a single
        // aligned anonymous THP. Verify all forty PFNs after HIP pinning;
        // the kernel checks them again before starting the controller.
        constexpr size_t huge = 2u << 20;
        void* zone = mmap(nullptr, 2 * huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(zone != MAP_FAILED, "THP allocation");
        auto* r = reinterpret_cast<Rings*>((uintptr_t(zone) + huge - 1) & ~(huge - 1));
        check(!madvise(r, huge, MADV_HUGEPAGE), "THP advice");
        memset(r, 0, huge);
        check(!mlock(r, huge), "THP pin");
        Rings* dev = nullptr;
        U *dst = nullptr, *gold = nullptr, *db = nullptr, *fake = nullptr, *fake_data = nullptr;
        Record* log = nullptr;
        HIP(hipHostRegister(r, huge, hipHostRegisterMapped));
        HIP(hipHostGetDevicePointer((void**)&dev, r, 0));
        if (real) {
            int pf = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
            L pfns[NPAGES]{};
            check(pf >= 0 && pread(pf, pfns, sizeof(pfns), (uintptr_t(r) / P) * 8) == sizeof(pfns) &&
                      !close(pf),
                  "PFN read");
            constexpr L mask = (1ull << 55) - 1;
            for (U k = 0; k < NPAGES; k++)
                check((pfns[k] >> 63) && (pfns[0] & mask) && (pfns[k] & mask) == (pfns[0] & mask) + k,
                      "queue PFN gap");
            puts("QUEUE PASS depth=2048 SQ_pages=32 CQ_pages=8 physically_contiguous=1");
        }
        HIP(hipMalloc(&log, sizeof(trace)));
        HIP(hipMemset(log, 0, sizeof(trace)));
        HIP(hipMalloc(&gold, sizeof(ref)));
        HIP(hipMemcpy(gold, ref, sizeof(ref), hipMemcpyHostToDevice));
        if (real) {
            HIP(hipExtMallocWithFlags((void**)&dst, PEER_BYTES, hipDeviceMallocUncached));
            HIP(hipMemset(dst, 0xa5, PEER_BYTES));
        } else {
            HIP(hipHostMalloc((void**)&fake, 4096, hipHostMallocCoherent | hipHostMallocMapped));
            HIP(hipHostMalloc((void**)&fake_data, PEER_BYTES, hipHostMallocCoherent | hipHostMallocMapped));
            memset(fake, 0, 4096);
            memset(fake_data, 0xa5, PEER_BYTES);
            HIP(hipHostGetDevicePointer((void**)&db, fake, 0));
            HIP(hipHostGetDevicePointer((void**)&dst, fake_data, 0));
        }
        HIP(hipDeviceSynchronize());
        if (!real) {
            Rings* dummy = nullptr;
            U* dcase = nullptr;
            U got[514];
            HIP(hipHostMalloc((void**)&dummy, 257 * sizeof(Rings),
                              hipHostMallocCoherent | hipHostMallocMapped));
            Rings* mapped = nullptr;
            HIP(hipHostGetDevicePointer((void**)&mapped, dummy, 0));
            HIP(hipMalloc(&dcase, sizeof(got)));
            for (U n : depths) {
                for (U arm = 0; arm < 3; arm++) {
                    for (U start = 0; start <= 16 * n; start += 256) {
                        U trials = std::min(256u, 16 * n + 1 - start);
                        HIP(hipMemset(dcase, 0, sizeof(got)));
                        if (arm == 0)
                            verifier_cases<<<trials, 64>>>(mapped, dcase, n, start);
                        else if (arm == 1)
                            segment_cases<32><<<trials, 64>>>(mapped, dcase, n, start);
                        else
                            segment_cases<64><<<trials, 64>>>(mapped, dcase, n, start);
                        HIP(hipGetLastError());
                        HIP(hipDeviceSynchronize());
                        HIP(hipMemcpy(got, dcase, sizeof(got), hipMemcpyDeviceToHost));
                        for (U k = 0; k < trials; k++) {
                            if (start + k == 0)
                                check(got[0] == 0 && got[1] == 1, "valid SQE rejected");
                            else
                                check(got[2 * k] == 3 && got[2 * k + 1] == 0,
                                      "invalid SQE or partial tail exposed");
                        }
                    }
                    if (!arm)
                        printf("NEGATIVE PASS qd=%u rejected=%u doorbells=0\n", n, 16 * n);
                    else
                        printf("SEGMENT PASS qd=%u stride=%u rejected=%u bad_tails=0\n", n, 32 * arm, 16 * n);
                }
            }
            for (U n : depths) {
                for (U origin : {0xbf00u, D}) {
                    HIP(hipMemset(dcase, 0xff, sizeof(got)));
                    cq_cases<<<12, 64>>>(mapped, dcase, n, L(rate) * 5, origin);
                    HIP(hipGetLastError());
                    HIP(hipDeviceSynchronize());
                    HIP(hipMemcpy(got, dcase, sizeof(got), hipMemcpyDeviceToHost));
                    check(!got[0] && got[1] == n && got[2] == n && got[3] == (origin + n / 2) % D,
                          "reverse CQ wrap");
                    constexpr U rc[] = {0, 4, 4, 5, 5, 6, 6, 7, 5, 7, 6, 7};
                    for (U t = 1; t < 12; t++) {
                        check(!got[4 * t + 1] && got[4 * t + 3] == ~0u, "fault did not suppress CQDB");
                        if (got[4 * t] != rc[t])
                            fprintf(stderr,
                                    "CQ test case %u qd=%u observed rc=%u expected=%u ack=unchanged\n", t, n,
                                    got[4 * t], rc[t]);
                        check(got[4 * t] == rc[t], "CQ diagnostic mismatch");
                    }
                }
                printf("CQ TEST PASS qd=%u reverse=1 rejected=11 fault_acks=0\n", n);
            }
            HIP(hipHostFree(dummy));
            // No SSD or MMIO: exercise a real uncached HBM allocation with
            // fake doorbells and QID 2 completion words before takeover.
            Rings* uncached = nullptr;
            HIP(hipExtMallocWithFlags((void**)&uncached, PEER_BYTES, hipDeviceMallocUncached));
            HIP(hipMemset(uncached, 0, PEER_BYTES));
            HIP(hipDeviceSynchronize());
            for (U n : depths) {
                HIP(hipMemset(dcase, 0xff, sizeof(got)));
                cq_cases<<<12, 64>>>(uncached, dcase, n, L(rate) * 5, D, 2);
                HIP(hipGetLastError());
                HIP(hipDeviceSynchronize());
                HIP(hipMemcpy(got, dcase, sizeof(got), hipMemcpyDeviceToHost));
                check(!got[0] && got[1] == n && got[2] == n && got[3] == n / 2, "HBM CQ wrap");
                constexpr U reasons[] = {0, 4, 4, 5, 5, 6, 6, 7, 5, 7, 6, 7};
                for (U t = 1; t < 12; t++)
                    check(got[4 * t] == reasons[t] && !got[4 * t + 1] && got[4 * t + 3] == ~0u,
                          "HBM bad completion acknowledged");
                for (U start : {0u, n * 16 - 15}) {
                    HIP(hipMemset(dcase, 0xff, sizeof(got)));
                    segment_cases<64><<<16, 64>>>(uncached, dcase, n, start);
                    HIP(hipGetLastError());
                    HIP(hipDeviceSynchronize());
                    HIP(hipMemcpy(got, dcase, sizeof(got), hipMemcpyDeviceToHost));
                    for (U k = 0; k < 16; k++)
                        check(start + k ? (got[2 * k] == 3 && got[2 * k + 1] == 0)
                                        : (got[2 * k] == 0 && got[2 * k + 1] == 1),
                              "HBM bad SQE exposed");
                }
            }
            HIP(hipFree(uncached));
            HIP(hipFree(dcase));
            puts("UNCACHED PASS stride=64 CQ_QID=2");
        }
        Map m{};
        auto* hq = reinterpret_cast<Rings*>(dst + RING_OFFSET / 4);
        check((uintptr_t(hq) % P) == 0 && hq != dev, "HBM queue placement");
        clear_rings<<<1, 64>>>(hq);
        HIP(hipGetLastError());
        HIP(hipDeviceSynchronize());
        Rings* qr[2] = {dev, hq};
        static Rings image[2]{}, snapshot_hbm{};
        memset(expected, 0xa5, PEER_BYTES);
        auto verify_rings = [&](const char* stage) {
            check(!memcmp(&image[0], r, sizeof(Rings)), "DDR SQ/CQ mismatch");
            HIP(hipMemcpy(&snapshot_hbm, hq, sizeof(Rings), hipMemcpyDeviceToHost));
            check(!memcmp(&image[1], &snapshot_hbm, sizeof(Rings)), "queue 2 mismatch");
            memcpy(expected + RING_OFFSET / 4, &image[1], sizeof(Rings));
            HIP(hipMemcpy(copyback, dst, PEER_BYTES, hipMemcpyDeviceToHost));
            check(!memcmp(expected, copyback, PEER_BYTES), "initial data, queue or guard mismatch");
            printf("RING IMAGE PASS %s full_bytes=%u\n", stage, PEER_BYTES);
        };
        verify_rings("clear");
        if (real) {
#ifdef MF_LAB
            rw_setup b{};
            b.profile = lab_profile;
            b.rw_lba = RW_LBA0;
            b.policy = ro ? 0u : policy;
            b.base = (uintptr_t)r;
            b.va = (uintptr_t)dst;
            b.bytes = PEER_BYTES;
            fd = open("/dev/mf33rw", O_RDWR | O_CLOEXEC);
            check(fd >= 0, "driver open");
            started = true;
            check(ioctl(fd, RW_SETUP, &b) == 0 && b.db_bytes == 4, "SETUP or stride");
            check(b.sq_hbm == b.prp[0] - PEER_SKIP + RING_OFFSET &&
                      b.cq_hbm == b.sq_hbm + offsetof(Rings, cq) && b.sq_hbm % P == 0 &&
                      b.cq_hbm <= MF_BAR_END - sizeof(Rings::cq),
                  "HBM peer queue addresses");
            for (U k = 0; k < N; k++) {
                check(b.prp[k] >= MF_BAR_START && b.prp[k] < MF_BAR_END && !(b.prp[k] % 4096), "bad PRP");
                for (U j = 0; j < k; j++)
                    check(b.prp[k] != b.prp[j], "duplicate PRP");
                m.dma[k] = b.prp[k];
            }
#endif
        } else
            for (U k = 0; k < N; k++)
                m.dma[k] = MF_BAR_START + (k + 1) * P;
        for (U a = 0; a < 2; a++) {
            templates<<<1, N>>>(qr[a], m);
            HIP(hipGetLastError());
            HIP(hipDeviceSynchronize());
            for (U i = 0; i < N; i++)
                image[a].sq[i] = make(i, m);
        }
        verify_rings("templates");
        if (real)
            check(!ioctl(fd, RW_VALIDATE), "template comparison");
        for (U a = 0; a < 2; a++) {
            clear_rings<<<1, 64>>>(qr[a]);
            HIP(hipGetLastError());
            memset(&image[a], 0, sizeof(Rings));
        }
        HIP(hipDeviceSynchronize());
        verify_rings("zero");
        check(!stop(), "abort before ARM");
        if (real) {
            check(!ioctl(fd, RW_ARM), "ARM");
            mm = mmap(nullptr, P, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            check(mm != MAP_FAILED, "mmap");
            HIP(hipHostRegister(mm, P, hipHostRegisterMapped | hipHostRegisterIoMemory));
            registered = true;
            HIP(hipHostGetDevicePointer((void**)&db, mm, 0));
            check(db && uintptr_t(db) % 4096 == 0, "MMIO alignment");
            view = mmap(nullptr, sizeof(Rings::cq), PROT_READ, MAP_SHARED, fd, P);
            check(view != MAP_FAILED, "observer CQ map");
            puts("MMIO registered: DDR SQDB +8 CQDB +12 HBM SQDB +16 CQDB +20");
        }
        verify_rings("armed");
        for (U b = 0; b < sizeof(*r); b++)
            check(!((uint8_t*)r)[b], "nonempty rings");
        for (U j = 0; j < N; j++)
            check(m.dma[j] == m.dma[0] + j * P, "noncontiguous PRPs");
        check(m.dma[0] >= MF_BAR_START && m.dma[0] <= MF_BAR_END - SLOTS * P, "HBM range");
        memset(expected, 0xa5, PEER_BYTES);
        auto guard = [&](const bool* active = nullptr) {
            memcpy(expected + RING_OFFSET / 4, &image[1], sizeof(Rings));
            guard_regions(active, [&](U first, U last) {
                HIP(hipMemcpy(copyback + first, dst + first, (last - first) * sizeof(U),
                              hipMemcpyDeviceToHost));
                check(!memcmp(expected + first, copyback + first, (last - first) * sizeof(U)),
                      "HBM guard, queues or data mismatch");
            });
            check(!memcmp(&image[0], r, sizeof(Rings)), "DDR queue mismatch");
        };
        guard();
        Stamps* ds = nullptr;
        HIP(hipMalloc(&ds, sizeof(Stamps)));
        Plan* dp = nullptr;
        L* dq = nullptr;
        U *alarm = nullptr, *da = nullptr;
        HIP(hipMalloc(&dp, sizeof(Plan)));
        HIP(hipMalloc(&dq, sizeof(words)));
        HIP(hipHostMalloc(&alarm, 4096, hipHostMallocCoherent | hipHostMallocMapped));
        HIP(hipHostGetDevicePointer((void**)&da, alarm, 0));
        *alarm = 0;
        U* results = nullptr;
        if (strict) {
            HIP(hipMalloc(&results, 2 * SLOTS * sizeof(U)));
        }
        constexpr U qs[] = {1, 4, 16, 64, 128, 256, 512, 1024};
        hipStream_t stream{};
        hipGraph_t graph[10]{};
        hipGraphExec_t executable[10]{};
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        for (U arm = 0; arm < 2; arm++) {
            HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            issue<64><<<1, 64, 0, stream>>>(qr[arm], db, dst, gold, dp, log, dq, da);
            HIP(hipGetLastError());
            HIP(hipStreamEndCapture(stream, &graph[arm]));
            HIP(hipGraphInstantiate(&executable[arm], graph[arm], nullptr, nullptr, 0));
        }
        if (!strict) {
            HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            // One node. A default write cannot dereference the source or reference.
            issue<64, Path::Write><<<1, 64, 0, stream>>>(hq, db, nullptr, nullptr, dp, log, dq, da);
            HIP(hipGetLastError());
            HIP(hipStreamEndCapture(stream, &graph[2]));
            HIP(hipGraphInstantiate(&executable[2], graph[2], nullptr, nullptr, 0));
        } else
            for (U k = 0; k < 8; k++) {
                HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                begin_checked<<<1, 64, 0, stream>>>(dp, log, da);
                HIP(hipGetLastError());
                compare_pages<false><<<qs[k], PAGE_WORKERS, 0, stream>>>(dst, gold, dp, log, results);
                HIP(hipGetLastError());
                issue<64, Path::Strict><<<1, 64, 0, stream>>>(hq, db, dst, gold, dp, log, dq, da, results);
                HIP(hipGetLastError());
                compare_pages<true><<<qs[k], PAGE_WORKERS, 0, stream>>>(dst, gold, dp, log, results);
                HIP(hipGetLastError());
                finish_checked<<<1, 64, 0, stream>>>(dp, log, results, da);
                HIP(hipGetLastError());
                HIP(hipStreamEndCapture(stream, &graph[2 + k]));
                HIP(hipGraphInstantiate(&executable[2 + k], graph[2 + k], nullptr, nullptr, 0));
            }
        // Offline only: corrupt one word in every other page. Across four
        // passes cover every possible within-page position and both phases.
        if (!real && strict) {
            Plan z{154624, 10007, 1024, 1, 0, m.dma[0], L(rate) * 500, 2, 3, 1, ds, da + 16};
            Record good{};
            good.begin = 1;
            good.retired = z.qd;
            HIP(hipMemcpy(dp, &z, sizeof(z), hipMemcpyHostToDevice));
            HIP(hipMemcpy(log, &good, sizeof(good), hipMemcpyHostToDevice));
            U votes[2 * SLOTS]{};
            for (U pass = 0; pass < 4; pass++) {
                memset(fake_data + START, 0, SLOTS * P);
                for (U j = 0; j < z.qd; j++)
                    if ((j + pass) % 2)
                        fake_data[START + W * slot(z.seq, j) + ((j + pass / 2) % W)] ^= 1u << (j % 32);
                HIP(hipMemset(results, 0x55, sizeof(votes)));
                compare_pages<false><<<z.qd, PAGE_WORKERS>>>(dst, gold, dp, log, results);
                HIP(hipGetLastError());
                compare_pages<true><<<z.qd, PAGE_WORKERS>>>(dst, gold, dp, log, results);
                HIP(hipGetLastError());
                HIP(hipDeviceSynchronize());
                HIP(hipMemcpy(votes, results, sizeof(votes), hipMemcpyDeviceToHost));
                for (U j = 0; j < z.qd; j++)
                    for (U post = 0; post < 2; post++)
                        check(votes[post * SLOTS + j] == ((j + pass) % 2 ? 0u : mark(z.first, j, post)),
                              "bad multi-wave page vote");
            }
            memset(fake_data + START, 0xa5, SLOTS * P);
            guard();
            puts("MULTIWAVE PASS pages=1024 waves_per_page=4 before_after=2 corrupt=4096 clean=4096");
        }
        U total = 0, misorder = 0, reads = 0, writes = 0, wa = 0, serial = 0, flushes = 0;
        bool gold_dirty = false;
        auto run = [&](U n, U seq, U write, U side, U pair, U gen) {
            const U count = 1;
            constexpr U arm = 1, qid = 2;
            check(n && n <= SLOTS && !(n & (n - 1)) && count && count <= MAX / n, "mode");
            const U step = std::min(n, 64u);
            Rings& mirror = image[arm];
            U* fdb = real ? nullptr : fake + 2;
            Rings* fr = real ? nullptr : reinterpret_cast<Rings*>(fake_data + RING_OFFSET / 4);
            check(!stop(), "external abort");
            const bool measure = count == 1;
            const U len = n * count;
            check(len <= D && !(ro && write), "no overlap / read-only phase");
            const U reps = real ? PAIRS : 2u, rr = (wa / span) % reps, kk = wa / (span * reps);
            const bool flush = write == MF_BATCH_FLUSH;
            check(!write || (write == policy_for(policy, kk, rr, (wa % span) / 2) && gen == 40000 + wa),
                  "schedule");
            check(total < 1000000000u &&
                      (!write || (wa < 8 * span * reps && seq == 10000 + 11 * rr + kk &&
                                  valid_write(seq, n, qid, count) && writes <= 2005 * span * reps - n)),
                  "plan restricted");
            Plan p{total, seq, n, count, U(!measure), m.dma[0], L(rate) * 500, qid, U(write), 1};
            bool active[SLOTS]{};
            const bool* skip = write && !strict ? active : nullptr;
            if (write) {
                check(measure, "one write batch");
                std::set<U> pages, slots;
                for (U j = 0; j < n; j++) {
                    U page = blockno(seq, j);
                    check(page < WINDOW && pages.insert(page).second && slots.insert(slot(seq, j)).second,
                          "duplicate page or PRP");
                    active[slot(seq, j)] = true;
                    set_page(page, gen);
                }
                gold_dirty = true;
            }
            // Reference data is consumed by reads and strict validation only.
            if (gold_dirty && !skip) {
                HIP(hipMemcpy(gold, ref, sizeof(ref), hipMemcpyHostToDevice));
                gold_dirty = false;
            }
            if (measure) {
                std::fill(expected, expected + PEER_BYTES / 4, 0x5a5a0000u + seq);
                for (U j = 0; j < n; j++)
                    for (U k = 0; k < W; k++)
                        expected[START + W * slot(seq, j) + k] =
                            (write ? 0u : ~0u) ^ ref[W * blockno(seq, j) + k];
                // Never overwrite a live I/O queue, even during DDR trials.
                constexpr U after = RING_OFFSET + sizeof(Rings);
                HIP(hipMemcpy(dst, expected, RING_OFFSET, hipMemcpyHostToDevice));
                HIP(hipMemcpy(dst + after / 4, expected + after / 4, PEER_BYTES - after,
                              hipMemcpyHostToDevice));
                guard(skip);
            }
            {
                stage_write<<<1, 64>>>(hq, p);
                HIP(hipGetLastError());
                HIP(hipDeviceSynchronize());
                for (U t = 0; t < count; t++)
                    for (U j = 0; j < n; j++) {
                        U i = total + t * n + j;
                        Cmd c = fill(i, seq + t, j, m.dma[0], write);
                        validate_command(c, total + t * n, seq + t, j, m.dma[0], write);
                        mirror.sq[i % D] = c;
                    }
                if (flush) {
                    auto& f = mirror.sq[(total + n) % D];
                    f = flush_cmd(total + n);
                    check(valid_flush(f.dw, total + n), "flush template");
                }
                guard(skip);
                if (real && write) {
                    rw_check w{total, seq, n, wa, write};
                    check(!stop() && !ioctl(fd, RW_CHECK, &w), "independent HBM write authorization");
                }
            }
            const bool cpu = side == 0;
            auto now = []() -> L {
                timespec t{};
                clock_gettime(CLOCK_MONOTONIC_RAW, &t);
                return L(t.tv_sec) * 1000000000ull + L(t.tv_nsec);
            };
            auto* cpu_db = real ? static_cast<volatile U*>(mm) + 4 : fake + 4;
            const volatile Cqe* cq = real ? static_cast<const volatile Cqe*>(view) : fr->cq;
            static Stamps host{}, device{};
            static L passive[SLOTS]{}, absent[SLOTS]{};
            memset(&host, 0, sizeof(host));
            memset(&device, 0, sizeof(device));
            memset(passive, 0, sizeof(passive));
            memset(absent, 0, sizeof(absent));
            memset(words, 0, sizeof(words));
            memset(trace, 0, sizeof(Record));
            check(!stop(), "external abort before submission");
            check(total % D + n <= D, "batch must not straddle ring");
            for (U j = 0; j < n + U(flush); j++) {
                L v = cq[(total + j) % D].word;
                check(v == mirror.cq[(total + j) % D].word && ((v >> 48) & 1) != phase(total + j),
                      "old CQ mismatch");
            }
            memset(alarm, 0, P);
            p.clock = ds;
            p.gate = da + 16;
            HIP(hipMemcpy(dp, &p, sizeof(p), hipMemcpyHostToDevice));
            HIP(hipMemset(log, 0, sizeof(Record)));
            HIP(hipMemset(ds, 0, sizeof(Stamps)));
            if (strict && write && !cpu)
                HIP(hipMemset(results, 0, 2 * SLOTS * sizeof(U)));
            HIP(hipMemset(dq, 0, n * sizeof(L)));
            HIP(hipDeviceSynchronize());
            check(!stop(), "pre-launch abort");
            U* gate = alarm + 16;
            L lo = 0, hi = 0, maxgap = 0, prevtime = 0;
            U got = 0, emu = 0, host_seen[32]{}, hhead = 0, horder = 0, hrc = 0;
            auto fake_consume = [&](U upto) {
                if (real || emu == upto || emu == n)
                    return;
                check(upto > emu && upto <= n && !(upto % step) && fdb[3] == total % D, "simulated tail");
                for (U j = emu; j < upto; j++) {
                    const Cmd& c = fr->sq[(total + j) % D];
                    validate_command(c, total, seq, j, m.dma[0], write);
                    const L lba = L(c.dw[10]) | (L(c.dw[11]) << 32);
                    U* disk = simulated_media + W * ((lba - RW_LBA0) / 8);
                    U* payload = fake_data + START + W * slot(seq, j);
                    if (write)
                        memcpy(disk, payload, P);
                    else
                        memcpy(payload, disk, P);
                }
                for (U j = emu; j < upto; j++) {
                    L v = L((total + upto) % D) | (L(qid) << 16) |
                          (L(cid(total + emu + upto - 1 - j)) << 32) | (L(phase(total + j)) << 48);
                    __atomic_store_n(&fr->cq[(total + j) % D].word, v, __ATOMIC_RELEASE);
                }
                emu = upto;
            };
            auto post_cpu = [&](unsigned reg, U tail, L& before, L& after) {
                before = now();
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                cpu_db[reg] = tail;
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                after = now();
            };
            const L t0 = now();
            if (!cpu) {
                const U graphId = write ? (strict ? 2 + (seq - 10000) % 11 : 2) : arm;
                check(!write || !strict || (graphId < 10 && qs[graphId - 2] == n), "graph selection");
                HIP(hipGraphLaunch(executable[graphId], stream));
                inflight = true;
                while (!__atomic_load_n(gate, __ATOMIC_ACQUIRE)) {
                    if (now() - t0 > 500000000ull || stop()) {
                        hrc = 12;
                        break;
                    }
                }
                if (hrc)
                    __atomic_store_n(alarm, 1u, __ATOMIC_RELEASE);
                lo = now();
                __atomic_store_n(gate + 1, 1u, __ATOMIC_RELEASE);
                while (!__atomic_load_n(gate + 2, __ATOMIC_ACQUIRE)) {
                    if (now() - lo > 500000000ull) {
                        hrc = 12;
                        break;
                    }
                }
                hi = now();
            } else {
                host.anchor = lo = hi = now();
                trace[0].begin = lo;
                for (U j = 0; j < n; j += step) {
                    if (stop() || now() - lo > 500000000ull) {
                        hrc = 9;
                        break;
                    }
                    U pos = j / step;
                    post_cpu(0, (total + j + step) % D, host.before[pos], host.after[pos]);
                    trace[0].bells++;
                    fake_consume(j + step);
                }
                trace[0].first_db = host.after[0];
                trace[0].posted = host.after[n / step - 1];
            }
            L lastcheck = hi;
            while (!hrc && got < n) {
                if (!real && !cpu)
                    fake_consume((__atomic_load_n(fdb + 2, __ATOMIC_ACQUIRE) - total) & (D - 1));
                const L lower = now();
                L word = cq[(total + got) % D].word;
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                L ts = now();
                if (prevtime)
                    maxgap = std::max(maxgap, ts - prevtime);
                prevtime = ts;
                if (((word >> 48) & 1) == phase(total + got)) {
                    passive[got] = word;
                    host.seen[got] = ts;
                    hrc = verify_cqe(word, total, n, got, host_seen, hhead, horder, 2);
                    if (!hrc)
                        got++;
                } else
                    absent[got] = lower;
                if (ts - lastcheck >= 100000) {
                    lastcheck = ts;
                    if (stop() || (!cpu && __atomic_load_n(alarm, __ATOMIC_ACQUIRE)))
                        hrc = 9;
                }
                if (ts - lo > 500000000ull)
                    hrc = 4;
            }
            if (!hrc && (hhead != n || got != n))
                hrc = 7;
            if (cpu) {
                if (!hrc) {
                    post_cpu(1, (total + n) % D, host.ack1, host.ack2);
                    memcpy(words, passive, n * sizeof(L));
                    trace[0].retired = n;
                    trace[0].order = horder;
                    trace[0].ready = host.ack2;
                    trace[0].checked = now();
                }
            }
            L fmiss = 0;
            if (flush && !hrc) {
                U i = total + n, pos = i % D, tail = (i + 1) % D;
                if (cpu) {
                    if (stop() || now() - lo > 500000000ull)
                        hrc = 9;
                    else
                        post_cpu(0, tail, host.fb, host.fa);
                }
                if (!real && !hrc) {
                    while (__atomic_load_n(fdb + 2, __ATOMIC_ACQUIRE) != tail) {
                        if (now() - lo > 500000000ull || stop()) {
                            hrc = 4;
                            break;
                        }
                    }
                    if (!hrc && (emu != n || fdb[3] != pos || !valid_flush(fr->sq[pos].dw, i)))
                        hrc = 13;
                    if (!hrc)
                        __atomic_store_n(&fr->cq[pos].word, flush_completion(i), __ATOMIC_RELEASE);
                }
                while (!hrc) {
                    L lower = now();
                    L word = cq[pos].word;
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    L ts = now();
                    maxgap = std::max(maxgap, ts - prevtime);
                    prevtime = ts;
                    if (ts - lastcheck >= 100000) {
                        lastcheck = ts;
                        if (stop() || (!cpu && __atomic_load_n(alarm, __ATOMIC_ACQUIRE)))
                            hrc = 9;
                    }
                    if (ts - lo > 500000000ull)
                        hrc = 4;
                    if (((word >> 48) & 1) == phase(i)) {
                        host.fw = word;
                        host.fs = ts;
                        if (word != flush_completion(i))
                            hrc = 14;
                        if (cpu && !hrc)
                            post_cpu(1, tail, host.fack1, host.fack2);
                        break;
                    }
                    fmiss = lower;
                }
            }
            if (cpu) {
                trace[0].rc = hrc;
                trace[0].which = got;
            } else {
                if (hrc)
                    __atomic_store_n(alarm, 1u, __ATOMIC_RELEASE);
                HIP(hipStreamSynchronize(stream));
                inflight = false;
                HIP(hipMemcpy(trace, log, sizeof(Record), hipMemcpyDeviceToHost));
                HIP(hipMemcpy(words, dq, n * sizeof(L), hipMemcpyDeviceToHost));
                HIP(hipMemcpy(&device, ds, sizeof(Stamps), hipMemcpyDeviceToHost));
            }
            L ns = now() - t0;
            const Stamps& owner = cpu ? host : device;
            const U id = serial++;
            const char* which = cpu ? "CPU" : "HCU";
            printf("BATCH id=%u owner=%s op=%c pair=%u qd=%u seq=%u gen=%u first=%u lo=%llu hi=%llu "
                   "anchor=%llu gap=%llu host_rc=%u owner_rc=%u got=%u bells=%u mode=%u\n",
                   id, which, write ? 'W' : 'R', pair, n, seq, gen, total, (unsigned long long)lo,
                   (unsigned long long)hi, (unsigned long long)owner.anchor, (unsigned long long)maxgap, hrc,
                   trace[0].rc, got, trace[0].bells, write);
            for (U k = 0; k < n / step; k++)
                if (owner.before[k])
                    printf("SQ %u %u %u %llu %llu\n", id, k, (total + (k + 1) * step) % D,
                           (unsigned long long)owner.before[k], (unsigned long long)owner.after[k]);
            for (U j = 0; j < n; j++) {
                printf("CQ %u %u %016llx %llu %llu %llu %016llx\n", id, j, (unsigned long long)passive[j],
                       (unsigned long long)absent[j], (unsigned long long)host.seen[j],
                       (unsigned long long)device.seen[j], (unsigned long long)words[j]);
            }
            printf("ACK %u %llu %llu\n", id, (unsigned long long)owner.ack1, (unsigned long long)owner.ack2);
            if (flush) {
                printf("FLUSH %u %llu %llu %llu %llu %llu %016llx %llu %llu %016llx\n", id,
                       (unsigned long long)owner.fb, (unsigned long long)owner.fa,
                       (unsigned long long)owner.fs, (unsigned long long)owner.fack1,
                       (unsigned long long)owner.fack2, (unsigned long long)owner.fw,
                       (unsigned long long)fmiss, (unsigned long long)host.fs, (unsigned long long)host.fw);
                check(owner.fb >= owner.ack2 && owner.fa >= owner.fb && owner.fs >= owner.fa &&
                          owner.fack1 >= owner.fs && owner.fack2 >= owner.fack1 &&
                          host.fs >= host.seen[n - 1] && owner.fw == flush_completion(total + n) &&
                          owner.fw == host.fw,
                      "flush observer");
                mirror.cq[(total + n) % D].word = owner.fw;
                flushes++;
            }
            if (!cpu && write) {
                const auto& w = trace[0];
                check(w.begin >= device.anchor && w.begin <= device.before[0] &&
                          w.checked >= (flush ? device.fack2 : device.ack2) && w.retired == n &&
                          (strict || (!device.preend && !device.checkstart)),
                      "write timing or validation mode");
                printf("WRITE_TIME %u %llu %llu\n", id, (unsigned long long)w.begin,
                       (unsigned long long)w.checked);
            }
            if (strict && !cpu && write) {
                printf("MULTI %u %u %llu %llu\n", id, 4 * n, (unsigned long long)trace[0].begin,
                       (unsigned long long)device.preend);
                check(trace[0].begin >= device.anchor && device.preend > trace[0].begin &&
                          device.before[0] >= device.preend,
                      "multiwave validation missing");
                printf("VERIFY %u %llu %llu\n", id, (unsigned long long)device.checkstart,
                       (unsigned long long)trace[0].checked);
                check(device.checkstart && device.checkstart >= (flush ? device.fack2 : device.ack2) &&
                          trace[0].checked > device.checkstart,
                      "late payload verification timing");
            }
            check(!hrc && !trace[0].rc && got == n && owner.ack1 && owner.ack2 && owner.anchor &&
                      !memcmp(passive, words, n * sizeof(L)),
                  "owner or CQ observer failed");
            for (U k = 0; k < n / step; k++)
                check(owner.before[k] && owner.before[k] <= owner.after[k], "SQ timestamps");
            for (U j = 0; j < n; j++)
                check(host.seen[j] && owner.seen[j], "CQ timestamps");
            for (U t = 0; t < count; t++) {
                const auto& x = trace[t];
                U b = total + n * t, seen[32]{}, head = 0, order = 0;
                if (x.rc || x.retired != n) {
                    fprintf(stderr, "fault qd=%u b=%u rc=%u index=%u cqe=%016llx\n", n, b, x.rc, x.which,
                            (unsigned long long)words[t * n + (x.which % n)]);
                    const U z = (b + x.which) % D;
                    fprintf(stderr, "slot=%u expected_first=%04x expected_phase=%u bells=%u\n", z, cid(b),
                            phase(b + x.which), x.bells);
                    throw std::runtime_error("HCU validation");
                }
                check(x.ready > x.posted && x.posted >= x.first_db && x.first_db > x.begin &&
                          x.checked >= x.ready,
                      "timing");
                const U pre = std::min(n, D - b % D), rest = n - pre;
                const U nb = (pre + 63) / 64 + (rest + 63) / 64;
                const U last = 1 + ((rest ? rest : pre) - 1) % 64;
                check(x.bells == nb && x.early <= n - last &&
                          (nb > 1 ? x.posted > x.first_db : x.posted == x.first_db),
                      "partial submission");
                for (U j = 0; j < n; j++) {
                    U pos = (b + j) % D;
                    L v = words[t * n + j];
                    check(!verify_cqe(v, b, n, j, seen, head, order, qid), "host completion");
                    mirror.sq[pos] = fill(b + j, seq + t, j, m.dma[0], write);
                    mirror.cq[pos].word = v;
                    validate_command(mirror.sq[pos], b, seq + t, j, m.dma[0], write);
                    if (!write)
                        memcpy(expected + START + W * slot(seq + t, j), ref + W * blockno(seq + t, j), P);
                }
                for (U k = 0; k < (n + 31) / 32; k++)
                    check(seen[k] == expected_mask(n, k), "CID mask");
                check(head == n && order == x.order, "batch");
                misorder += order;
            }
            if (!real) {
                check(fdb[3] == (total + len + U(flush)) % D, "emulation ack");
                check(!fake[0] && !fake[1] && !fake[2] && !fake[3], "inactive doorbell changed");
            }
            guard(skip);
            if (!real && !write)
                check(!memcmp(ref, simulated_media, sizeof(ref)), "emulated storage");
            if (write) {
                wa++;
                writes += len;
            } else
                reads += len;
            L ticks = 0, peak = 0, done = 0;
            for (U t = 0; t < count; t++) {
                L us = trace[t].ready - trace[t].begin;
                ticks += us;
                peak = std::max(peak, us);
                done += trace[t].checked - trace[t].begin;
            }
            printf(
                "PASS op=%c qd=%u count=%u seq=%u first=%u ticks=%llu max=%llu checked=%llu graph_ns=%lld\n",
                write ? 'W' : 'R', n, count, seq, total, (unsigned long long)ticks, (unsigned long long)peak,
                (unsigned long long)done, (long long)ns);
            total += len + U(flush);
            check(!stop(), "external abort");
        };
        // Negative unit checks, no device access. During emulation, also
        // exercise CID wrap with the same physical SQ/CQ start and phase.
        {
            U a[32]{}, h = 0, o = 0;
            L v = 1 | (1ull << 16) | (L(RO_TAG) << 32) | (1ull << 48);
            check(!verify_cqe(v, 0, 1, 0, a, h, o) && verify_cqe(v, 0, 1, 0, a, h, o), "duplicate CID");
            for (L mask : {1ull << 32, 1ull << 49, 1ull << 16, 1ull, 1ull << 48}) {
                a[0] = h = o = 0;
                check(verify_cqe(v ^ mask, 0, 1, 0, a, h, o), "corrupt CQE");
            }
        }
        // All measured windows fit before the end of the ring. A small
        // read-only alignment step avoids giving either arm a split tail.
        const U origin = total;
        const U repeats = real ? PAIRS : 2u;
        U padding = 0;
        printf("SCHEDULE read_only=%u pairs=%u QID=2 depth=2048 step=64\n", ro, repeats);
        auto pad = [&](U n) {
            while (total % D + n > D) {
                U gap = D - total % D;
                U len = 1u << (31 - __builtin_clz(gap));
                run(len, 70000 + padding++, 0, 1, 999, 0);
            }
        };
        for (U k = 0; k < 8; k++) {
            const U n = qs[k];
            for (U r = 0; r < repeats; r++) {
                const U seq = 10000 + r * 11 + k;
                for (U m0 = 0; m0 < span / 2; m0++)
                    for (U place = 0; place < 2; place++) {
                        const U mode = policy_for(policy, k, r, m0);
                        const U side = (r + k + mode - 1 + place) & 1;
                        const U gen = 40000 + (k * repeats + r) * span + 2 * m0 + place;
                        pad(n);
                        run(n, seq, ro ? 0u : mode, side, r, gen);
                        if (ro && mode == MF_BATCH_FLUSH)
                            run(1, 80000 + gen, 0, side, 997, 0); // one read as stand-in for Flush
                        // Separate command and timer. Never overlap or charge this
                        // full SSD read/compare to the preceding write, even on wrap.
                        pad(n);
                        run(n, seq, 0, side, r, gen);
                        if (!ro)
                            printf("READBACK gen=%u id=%u qd=%u PASS\n", gen, serial - 1, n);
                    }
                printf("PAIR PASS qd=%u rep=%u reads=%u writes=%u\n", n, r, reads, writes);
            }
        }
        pad(1024);
        run(1024, 30000, 0, 0, 998, 0);
        pad(1024);
        run(1024, 30001, 0, 1, 998, 0);
        check(
            total == reads + writes + flushes &&
                (ro ? (!writes && !flushes)
                    : (writes == 2005 * span * repeats &&
                       flushes == ((policy == MF_BATCH_FLUSH || policy == MF_COMPARE) ? 16 * repeats : 0u))),
            "budget");
        if (real && !ro)
            check(writes == 2005 * span * PAIRS && wa == 8 * span * PAIRS, "write count");
        for (U i = 0; i < (strict ? 10u : 3u); i++) {
            HIP(hipGraphExecDestroy(executable[i]));
            HIP(hipGraphDestroy(graph[i]));
        }
        HIP(hipStreamDestroy(stream));
        printf("%s reads=%u writes=%u batches=%u flushes=%u wraps=%u cidwraps=%u reordered=%u\n",
               real ? "ALL PASS" : "SIM PASS", reads, writes, wa, flushes, (total - origin) / D,
               (total + RO_TAG) / 65536, misorder);
        ok = 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "STOP %s errno=%d\n", e.what(), errno);
    }
    if (real && started) {
        if (inflight && hipDeviceSynchronize() != hipSuccess)
            hold("kernel state unknown");
        if (view != MAP_FAILED && munmap(view, sizeof(Rings::cq)))
            hold("observer unmap failed");
        if (registered && hipHostUnregister(mm) != hipSuccess)
            hold("BAR mapping busy");
        if (mm != MAP_FAILED && munmap(mm, P))
            hold("BAR unmap failed");
        if (ioctl(fd, RW_STOP))
            hold("STOP failed");
        puts("RW_STOP confirmed");
        if (close(fd))
            return 4;
    }
    return ok ? 0 : 3;
}
