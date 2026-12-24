// Lab builds require a matching allowlisted driver. The default build only
// accepts --simulate, where even the doorbells are allocated in host RAM.
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <set>
#include <string>
#include <cerrno>
#include "p64.hpp"
#include "../tests/inject.hpp"

template <U Stride> __global__ void segment_cases(Rings* dummy, U* result, U n, U start) {
    negative<Stride>(dummy, result, n, start);
    return;
}
// Reverse completions and fault cases in emulated memory only. Test both
// CID wrap (0xbf00) and ring phase changes (D) with independent origins.
__global__ void cq_cases(Rings* dummy, U* result, U n, L timeout, U origin) {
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
        U status = phase(b + j), queue = 1, id = cid(b + (t == 0 ? n - 1 - j : j));
        U head = (b + n) % D;
        if (t == 1 && j == 0)
            status ^= 1;
        if (t == 2 && j == n / 2)
            status ^= 1;
        if (t == 3 && j == 1)
            status |= 2;
        if (t == 4 && j == 1)
            queue = 2;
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
    finish_wave(r, b, n, wall_clock64(), timeout, seen, fault, x, saved, db);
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
#ifdef MF_LAB
// The supervisor supplies a private, read-only reference in a tmpfs working
// directory. The benchmark never opens a raw namespace or creates a snapshot.
static void load_reference() {
    struct stat st{};
    int f = open("ref.bin", O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    check(f >= 0 && fstat(f, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == 0 && !(st.st_mode & 0077) &&
              st.st_size == sizeof(ref),
          "invalid reference file");
    check(read(f, ref, sizeof(ref)) == sizeof(ref) && !close(f), "load reference");
    std::set<std::string> unique;
    for (U k = 0; k < WINDOW; k++)
        check(unique.emplace((const char*)(ref + k * W), P).second, "reference alias");
    return;
}
#endif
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
#ifdef MF_LAB
    const bool real = argc == 2 && !strcmp(argv[1], "--read");
#else
    constexpr bool real = false;
#endif
    if (!real && (argc != 2 || strcmp(argv[1], "--simulate"))) {
        fprintf(stderr, "Usage: %s --simulate\n", argv[0]);
        return 2;
    }
    int fd = -1, ok = 0, rate = 0;
    void* mm = MAP_FAILED;
    bool registered = false, started = false;
    bool inflight = false;
    try {
#ifdef MF_LAB
        if (real) {
            check(geteuid() == 0 && !stop(), "lab run not authorized or aborted");
            load_reference();
        }
#endif
        if (!real)
            for (U i = 0; i < WINDOW * W; i++)
                ref[i] = i * 32771u + 9127u;
        hipDeviceProp_t props{};
        HIP(hipSetDevice(0));
        HIP(hipGetDeviceProperties(&props, 0));
        check(!strncmp(props.gcnArchName, "gfx938", 6) && props.warpSize == 64, "expected gfx938 wave64");
#ifdef MF_LAB
        if (real) {
            char bus[64] = {};
            HIP(hipDeviceGetPCIBusId(bus, 64, 0));
            check(!strcasecmp(bus, MF_HCU_PCI), "wrong HCU");
        }
#endif
        HIP(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, 0));
        check(rate > 0 && (!real || rate == 25000), "clock");
        printf("mode=%s rate_khz=%d QID=1 QD=128/256/512/1024 depth=2048\n", real ? "SSD" : "emulation",
               rate);
        constexpr U depths[] = {128, 256, 512, 1024};
        constexpr const char* tags[] = {"FULL", "P32", "P64"};
        Rings *r = nullptr, *dev = nullptr;
        U *dst = nullptr, *gold = nullptr, *db = nullptr, *fake = nullptr, *fake_data = nullptr;
        Record* log = nullptr;
#ifdef MF_LAB
        if (real) {
            // PC=1 requires contiguous queues. Check every PFN after HIP
            // registration. The driver repeats that check before controller setup.
            constexpr size_t huge = 2u << 20;
            void* zone = mmap(nullptr, 2 * huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            check(zone != MAP_FAILED, "THP allocation");
            r = reinterpret_cast<Rings*>((uintptr_t(zone) + huge - 1) & ~(huge - 1));
            check(!madvise(r, huge, MADV_HUGEPAGE), "THP advice");
            memset(r, 0, huge);
            check(!mlock(r, huge), "THP pin");
            HIP(hipHostRegister(r, huge, hipHostRegisterMapped));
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
#endif
        if (!real) {
            HIP(hipHostMalloc((void**)&r, sizeof(Rings), hipHostMallocCoherent | hipHostMallocMapped));
            check(uintptr_t(r) % alignof(Rings) == 0, "emulated ring alignment");
            memset(r, 0, sizeof(Rings));
        }
        HIP(hipHostGetDevicePointer((void**)&dev, r, 0));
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
            HIP(hipFree(dcase));
            HIP(hipHostFree(dummy));
        }
        Map m{};
        if (real) {
            check(!stop(), "external abort before setup");
            ro_setup b{};
#ifdef MF_LAB
            b.profile = lab_profile;
#endif
            b.base = (uintptr_t)r;
            b.va = (uintptr_t)dst;
            b.bytes = PEER_BYTES;
            fd = open("/dev/mf33ro", O_RDWR | O_CLOEXEC);
            check(fd >= 0, "driver open");
            started = true;
            check(ioctl(fd, RO_SETUP, &b) == 0 && b.db_bytes == 4, "SETUP or stride");
            for (U k = 0; k < N; k++) {
                check(b.prp[k] >= MF_BAR_START && b.prp[k] < MF_BAR_END && !(b.prp[k] % 4096), "bad PRP");
                for (U j = 0; j < k; j++)
                    check(b.prp[k] != b.prp[j], "duplicate PRP");
                m.dma[k] = b.prp[k];
            }
        } else
            for (U k = 0; k < N; k++)
                m.dma[k] = MF_BAR_START + (k + 1) * P;
        templates<<<1, N>>>(dev, m);
        HIP(hipGetLastError());
        HIP(hipDeviceSynchronize());
        for (U i = 0; i < N; i++) {
            auto c = make(i, m);
            check(!memcmp(&r->sq[i], &c, 64), "template mismatch");
        }
        if (real) {
            check(!stop() && !ioctl(fd, RO_ARM), "ARM");
            mm = mmap(nullptr, P, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            check(mm != MAP_FAILED, "mmap");
            HIP(hipHostRegister(mm, P, hipHostRegisterMapped | hipHostRegisterIoMemory));
            registered = true;
            HIP(hipHostGetDevicePointer((void**)&db, mm, 0));
            check(db && uintptr_t(db) % 4096 == 0, "MMIO alignment");
            puts("MMIO registered: QID1 SQDB +8 CQDB +12");
        } else
            memset(r, 0, sizeof(*r));
        for (U b = 0; b < sizeof(*r); b++)
            check(!((uint8_t*)r)[b], "nonempty rings");
        for (U j = 0; j < N; j++)
            check(m.dma[j] == m.dma[0] + j * P, "noncontiguous PRPs");
        check(m.dma[0] >= MF_BAR_START && m.dma[0] + SLOTS * P <= MF_BAR_END, "HBM range");
        memset(expected, 0xa5, PEER_BYTES);
        Plan* dp = nullptr;
        L* dq = nullptr;
        U *alarm = nullptr, *da = nullptr;
        HIP(hipMalloc(&dp, sizeof(Plan)));
        HIP(hipMalloc(&dq, sizeof(words)));
        HIP(hipHostMalloc(&alarm, 4096, hipHostMallocCoherent | hipHostMallocMapped));
        HIP(hipHostGetDevicePointer((void**)&da, alarm, 0));
        *alarm = 0;
        hipStream_t stream{};
        hipGraph_t graph[3]{};
        hipGraphExec_t executable[3]{};
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        for (U arm = 0; arm < 3; arm++) {
            HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            if (arm == 0)
                issue<0><<<1, 64, 0, stream>>>(dev, db, dst, gold, dp, log, dq, da);
            else if (arm == 1)
                issue<32><<<1, 64, 0, stream>>>(dev, db, dst, gold, dp, log, dq, da);
            else
                issue<64><<<1, 64, 0, stream>>>(dev, db, dst, gold, dp, log, dq, da);
            HIP(hipGetLastError());
            HIP(hipStreamEndCapture(stream, &graph[arm]));
            HIP(hipGraphInstantiate(&executable[arm], graph[arm], nullptr, nullptr, 0));
        }
        U total = 0, serial = 1, misorder = 0;
        Rings mirror{};
        auto run = [&](U n, U count, U rep, U seq, U arm) {
            check(arm < 3 && (!real || arm == 2), "mode");
            const U step = arm ? arm * 32 : n;
            check(!stop(), "external abort");
            const bool measure = rep > 0;
            const U len = n * count;
            check(len > 0 && len <= MAX && total < 1000000000u, "plan");
            Plan p{total, seq, n, count, U(!measure), m.dma[0], L(rate) * 500};
            if (measure) {
                std::fill(expected, expected + PEER_BYTES / 4, 0x5a5a0000u + seq);
                for (U j = 0; j < n; j++)
                    for (U k = 0; k < W; k++)
                        expected[START + W * slot(seq, j) + k] = ~ref[W * blockno(seq, j) + k];
                HIP(hipMemcpy(dst, expected, PEER_BYTES, hipMemcpyHostToDevice));
                HIP(hipMemcpy(copyback, dst, PEER_BYTES, hipMemcpyDeviceToHost));
                check(!memcmp(expected, copyback, PEER_BYTES), "prefill check");
            }
            HIP(hipMemcpy(dp, &p, sizeof(p), hipMemcpyHostToDevice));
            // A failed segment may leave the tail of the CQ log unwritten.
            HIP(hipMemset(dq, 0, len * sizeof(L)));
            HIP(hipMemset(log, 0, count * sizeof(Record)));
            HIP(hipDeviceSynchronize());
            const auto t0 = Clock::now();
            inflight = true;
            HIP(hipGraphLaunch(executable[arm], stream));
            if (!real) {
                for (U t = 0; t < count; t++) {
                    U b = total + n * t;
                    auto until = Clock::now() + std::chrono::seconds(2);
                    U previous = 0;
                    while (previous < n) {
                        U upto = (__atomic_load_n(fake + 2, __ATOMIC_ACQUIRE) - b) & (D - 1);
                        if (upto == previous) {
                            check(Clock::now() < until, "emulated SQ timeout");
                            continue;
                        }
                        check(upto > previous && upto <= n && !(upto % step) &&
                                  __atomic_load_n(fake + 3, __ATOMIC_ACQUIRE) == b % D,
                              "emulation doorbell");
                        // The fake consumer may see several consecutive tail
                        // updates together. It can only touch published slots.
                        for (U j = previous; j < upto; j++) {
                            auto c = fill(b + j, seq + t, j, m.dma[0]);
                            check(!memcmp(&c, &r->sq[(b + j) % D], 64), "emulation SQE");
                            memcpy(fake_data + START + W * slot(seq + t, j), ref + W * blockno(seq + t, j),
                                   P);
                        }
                        for (U j = previous; j < upto; j++) {
                            L v = L((b + upto) % D) | (1ull << 16) |
                                  (L(cid(b + previous + upto - 1 - j)) << 32) | (L(phase(b + j)) << 48);
                            __atomic_store_n(&r->cq[(b + j) % D].word, v, __ATOMIC_RELEASE);
                        }
                        previous = upto;
                    }
                }
            } else {
                while (hipStreamQuery(stream) == hipErrorNotReady) {
                    if (stop())
                        __atomic_store_n(alarm, 1u, __ATOMIC_RELEASE);
                    usleep(500);
                }
            }
            HIP(hipStreamSynchronize(stream));
            inflight = false;
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
            HIP(hipMemcpy(trace, log, count * sizeof(Record), hipMemcpyDeviceToHost));
            HIP(hipMemcpy(words, dq, len * sizeof(L), hipMemcpyDeviceToHost));
            for (U t = 0; t < count; t++) {
                const auto& x = trace[t];
                U b = total + n * t, seen[32]{}, head = 0, order = 0;
                if (x.rc || x.retired != n) {
                    fprintf(stderr, "fault qd=%u b=%u rc=%u index=%u cqe=%016llx\n", n, b, x.rc, x.which,
                            (unsigned long long)words[t * n + (x.which % n)]);
                    throw std::runtime_error("HCU validation");
                }
                check(x.ready > x.posted && x.posted >= x.first_db && x.first_db > x.begin &&
                          x.checked >= x.ready,
                      "timing");
                check(x.bells == n / step && x.early <= n - step &&
                          (arm ? x.posted > x.first_db : x.posted == x.first_db),
                      "partial submission");
                for (U j = 0; j < n; j++) {
                    U pos = (b + j) % D;
                    L v = words[t * n + j];
                    check(!verify_cqe(v, b, n, j, seen, head, order), "host completion");
                    mirror.sq[pos] = fill(b + j, seq + t, j, m.dma[0]);
                    mirror.cq[pos].word = v;
                    memcpy(expected + START + W * slot(seq + t, j), ref + W * blockno(seq + t, j), P);
                }
                for (U k = 0; k < (n + 31) / 32; k++)
                    check(seen[k] == expected_mask(n, k), "CID mask");
                check(head == n && order == x.order, "batch");
                misorder += order;
            }
            if (!real)
                check(fake[3] == (total + len) % D, "emulation ack");
            check(!memcmp(&mirror.sq, r->sq, sizeof(mirror.sq)), "host SQ snapshot");
            for (U z = 0; z < D; z++)
                check(mirror.cq[z].word == r->cq[z].word, "host CQ snapshot");
            HIP(hipMemcpy(copyback, dst, PEER_BYTES, hipMemcpyDeviceToHost));
            check(!memcmp(expected, copyback, PEER_BYTES), "full guard or data");
            if (measure) {
                const auto& x = trace[0];
                printf("%s qd=%u rep=%u seq=%u warm=%u ready_ticks=%llu checked_ticks=%llu graph_ns=%lld "
                       "wait_ticks=%llu order=%u first_ticks=%llu bells=%u early=%u\n",
                       tags[arm], n, rep, seq, seq <= 8, (unsigned long long)(x.ready - x.begin),
                       (unsigned long long)(x.checked - x.begin), (long long)ns,
                       (unsigned long long)(x.ready - x.posted), x.order,
                       (unsigned long long)(x.first_db - x.begin), x.bells, x.early);
            }
            total += len;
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
        if (!real)
            total = 0xb000u;
        const U initial_total = total;
        for (U n : depths) {
            printf("START qd=%u total=%u\n", n, total);
            auto advance = [&](U batches, U arm) {
                run(n, batches, 0, serial, arm);
                serial += batches;
            };
            for (U arm : {0u, 2u, 1u}) {
                if (real && arm != 2)
                    continue;
                advance(1, arm);
                advance(D / n - 1, arm);
                advance(D / n, arm);
                printf("ARM PILOT qd=%u mode=%s reads=%u total=%u\n", n, tags[arm], 2 * D, total);
            }
            printf("PILOT PASS qd=%u total=%u\n", n, total);
            const auto start = Clock::now();
            const U begin = total, prior = misorder;
            for (U arm : {2u, 1u}) {
                if (real && arm != 2)
                    continue;
                for (U it = 0; it < (real ? 4u : 1u); it++)
                    advance(MAX / n, arm);
                printf("ARM STRESS qd=%u mode=%s reads=%u total=%u\n", n, tags[arm], real ? 4 * MAX : MAX,
                       total);
            }
            const double duration = std::chrono::duration<double>(Clock::now() - start).count();
            printf("STRESS PASS qd=%u seconds=%.3f reads=%u total=%u wraps=%u reordered=%u\n", n, duration,
                   total - begin, total, total / D, misorder - prior);
            // Match the original 8 warmup + 64 measured sequences per round.
            // Only launch issue<64> on hardware. Exercise all arms in simulation.
            for (U rep = 1; rep <= (real ? 3u : 1u); rep++) {
                for (U seq = 1; seq <= (real ? 72u : 3u); seq++) {
                    if (real)
                        run(n, 1, rep, seq, 2);
                    else
                        for (U arm : {0u, 1u, 2u})
                            run(n, 1, rep, seq, arm);
                }
                printf("BENCH PASS qd=%u rep=%u total=%u\n", n, rep, total);
            }
        }
        for (U i = 0; i < 3; i++) {
            HIP(hipGraphExecDestroy(executable[i]));
            HIP(hipGraphDestroy(graph[i]));
        }
        HIP(hipStreamDestroy(stream));
        printf("%s reads=%u wraps=%u cidwraps=%u reordered=%u\n", real ? "ALL PASS" : "SIM PASS",
               total - initial_total, total / D - initial_total / D,
               (total + RO_TAG) / 65536 - (initial_total + RO_TAG) / 65536, misorder);
        ok = 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "STOP %s errno=%d\n", e.what(), errno);
    }
    if (real && started) {
        if (inflight && hipDeviceSynchronize() != hipSuccess)
            hold("kernel state unknown");
        if (registered && hipHostUnregister(mm) != hipSuccess)
            hold("BAR mapping busy");
        if (mm != MAP_FAILED && munmap(mm, P))
            hold("BAR unmap failed");
        if (ioctl(fd, RO_STOP))
            hold("STOP failed");
        puts("RO_STOP confirmed");
        if (close(fd))
            return 4;
    }
    return ok ? 0 : 3;
}
