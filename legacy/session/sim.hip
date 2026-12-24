// Only a private hipMalloc arena. No SSD, driver control IOCTL or PCI mappings.
#include "audit.hpp"
#include <unistd.h>
#include <cerrno>
#include <chrono>
#define HIP(call)                                                                                            \
    do {                                                                                                     \
        auto e = (call);                                                                                     \
        if (e != hipSuccess) {                                                                               \
            fprintf(stderr, "%s %s\n", #call, hipGetErrorString(e));                                         \
            throw std::runtime_error(#call);                                                                 \
        }                                                                                                    \
    } while (0)
static bool aborted() {
    return !access("ABORT", F_OK) || errno != ENOENT;
}
static bool parse(int argc, char** argv, Grant& g) {
    if (argc < 2 || strcmp(argv[1], "--simulate"))
        return false;
    U used = 0;
    for (int i = 2; i < argc; i++) {
        U option = 0;
        if (!strcmp(argv[i], "--sqe-check=on")) {
            option = 1;
            g.readback = 1;
        }
        if (!strcmp(argv[i], "--sqe-check=off")) {
            option = 1;
            g.readback = 0;
        }
        if (!strcmp(argv[i], "--strict-verify")) {
            option = 2;
            g.strict = 1;
        }
        if (!strcmp(argv[i], "--write-policy=Normal")) {
            option = 4;
            g.policy = MF_NORMAL;
        }
        if (!strcmp(argv[i], "--write-policy=FUA")) {
            option = 4;
            g.policy = MF_FUA;
        }
        if (!strcmp(argv[i], "--write-policy=BatchFlush")) {
            option = 4;
            g.policy = MF_BATCH_FLUSH;
        }
        if (!strcmp(argv[i], "--rounds=32")) {
            option = 8;
            g.rounds = 32;
        }
        if (!strcmp(argv[i], "--rounds=1")) {
            option = 8;
            g.rounds = 1;
        }
        if (!option || (option & used))
            return false;
        used |= option;
    }
    g.budget = g.rounds * 2005;
    return allowed(g);
}
int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    Grant g{};
    if (!parse(argc, argv, g))
        return 2;
    try {
        require(!aborted(), "preflight stop");
        HIP(hipSetDevice(0));
        char bus[64]{};
        hipDeviceProp_t props{};
        int rate = 0;
        HIP(hipDeviceGetPCIBusId(bus, sizeof(bus), 0));
        HIP(hipGetDeviceProperties(&props, 0));
        HIP(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, 0));
        require(!strncmp(props.gcnArchName, "gfx938", 6) && props.warpSize == 64 &&
                    props.multiProcessorCount >= 6 && rate == 25000,
                "unexpected HCU");
        auto h = std::make_unique<Arena>();
        prepare(*h);
        Arena* a = nullptr;
        HIP(hipMalloc(&a, sizeof(Arena)));
        HIP(hipMemcpy(a, h.get(), sizeof(Arena), hipMemcpyHostToDevice));
        U *stop = nullptr, *mapped = nullptr;
        HIP(hipHostMalloc(&stop, 4096, hipHostMallocCoherent | hipHostMallocMapped));
        HIP(hipHostGetDevicePointer((void**)&mapped, stop, 0));
        __atomic_store_n(stop, 0u, __ATOMIC_RELEASE);
        hipStream_t s{};
        HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        printf("SIMULATION ONLY HCU=%s qd=1/4/16/64/128/256/512/1024 qid=2 step=64 arena_bytes=%zu sqe=%u "
               "strict=%u policy=%u rounds=%u\n",
               bus, sizeof(Arena), g.readback, g.strict, g.policy, g.rounds);
        require(!aborted(), "launch aborted");
        const U blocks = g.strict ? 6 : 2;
        auto t = std::chrono::steady_clock::now();
        if (g.readback)
            session<true><<<blocks, 64, 0, s>>>(a, g, mapped);
        else
            session<false><<<blocks, 64, 0, s>>>(a, g, mapped);
        HIP(hipGetLastError());
        bool cancel = false;
        for (;;) {
            const hipError_t result = hipStreamQuery(s);
            if (result == hipSuccess)
                break;
            if (result != hipErrorNotReady) {
                __atomic_store_n(stop, 1u, __ATOMIC_RELEASE);
                HIP(result);
            }
            if (aborted() || std::chrono::steady_clock::now() - t > std::chrono::seconds(40)) {
                cancel = true;
                __atomic_store_n(stop, 1u, __ATOMIC_RELEASE);
            }
            usleep(100);
        }
        HIP(hipStreamSynchronize(s));
        HIP(hipMemcpy(h.get(), a, sizeof(Arena), hipMemcpyDeviceToHost));
        auto& z = h->st;
        printf("DONE state=%u rc=%u peer_rc=%u last_batch=%u W=%u R=%u simulated_commands=%u\n", z.state,
               z.rc, z.sim_error, z.where, z.written, z.read, z.consumed);
        require(!cancel && !aborted() && !__atomic_load_n(stop, __ATOMIC_ACQUIRE), "session stop");
        audit(*h, g);
        for (U i = 0; i < z.batches; i++) {
            const auto& x = z.samples[i];
            printf("BATCH %u qd=%u first=%u wbells=%u write_start=%llu write_end=%llu read_start=%llu "
                   "read_end=%llu\n",
                   i, x.qd, x.first, x.write_bells, (unsigned long long)x.begin, (unsigned long long)x.end,
                   (unsigned long long)x.read_begin, (unsigned long long)x.read_end);
        }
        HIP(hipStreamDestroy(s));
        HIP(hipFree(a));
        HIP(hipHostFree(stop));
        require(!aborted(), "monitor stopped");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "STOP %s\n", e.what());
        return 3;
    }
}
