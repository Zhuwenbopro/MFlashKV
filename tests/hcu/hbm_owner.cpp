// CPU-only KFD owner test. Each child starts with fresh owner and signal state.
#define MFLASHKV_CPU_TEST
#define MFLASHKV_HCU_KFD
#include <hip/hip_runtime.h>
#include "../../target/hcu_kfd_abi.h"
#include "../../target/queue_memory.h"
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <sstream>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef NDEBUG
#error "This test requires assertions"
#endif

static int gpu = -1, stop_calls, bind_error;
static unsigned fail_qid;
static unsigned initialized = 8, kinds[MFLASHKV_QPS];
static bool opened, pinned;
static std::string bindings(8, '-');
static std::map<void*, int> allocations;

struct hipUUID { char bytes[16]; };
struct hipIpcMemHandle_t { char bytes[64]; };
constexpr int hipDeviceMallocUncached = 1;
const char* hipGetErrorString(hipError_t) { return "mock"; }
hipError_t hipGetDeviceCount(int* count) { *count = 8; return hipSuccess; }
hipError_t hipSetDevice(int device) {
    assert(device >= 0 && device < 8);
    gpu = device;
    return hipSuccess;
}
hipError_t hipExtMallocWithFlags(void** ptr, size_t bytes, int flags) {
    assert(gpu >= 0 && bytes == MFLASHKV_KFD_BYTES && flags == hipDeviceMallocUncached);
    *ptr = new char[bytes];
    allocations[*ptr] = gpu;
    return hipSuccess;
}
hipError_t hipMemset(void*, int, size_t) { return hipSuccess; }
hipError_t hipDeviceSynchronize() { return hipSuccess; }
hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* ipc, void* ptr) {
    assert(allocations.at(ptr) == gpu);
    std::memset(ipc, gpu + 1, sizeof(*ipc));
    return hipSuccess;
}
hipError_t hipDeviceGetUuid(hipUUID* uuid, int device) {
    assert(device == gpu);
    std::memset(uuid, gpu + 2, sizeof(*uuid));
    return hipSuccess;
}
hipError_t hipDeviceGetPCIBusId(char* pci, int size, int device) {
    assert(device == gpu);
    std::snprintf(pci, size, "0000:%02x:00.0", 0xb0 + gpu);
    return hipSuccess;
}
hipError_t hipFree(void* ptr) {
    assert(!pinned && allocations.at(ptr) == gpu);
    allocations.erase(ptr);
    delete[] static_cast<char*>(ptr);
    return hipSuccess;
}

static int mock_open(const char*, int) {
    assert(!opened);
    opened = true;
    return 101;
}
static int mock_close(int fd) {
    assert(fd == 101 && opened && !pinned);
    opened = false;
    return 0;
}
static int mock_ioctl(int fd, unsigned long op, mflashkv_kfd_hbm* k) {
    assert(fd == 101 && opened && op == MFLASHKV_LOCAL_SET_KFD && k->index == 0);
    assert(k->qid >= 1 && k->qid <= initialized && bindings[k->qid - 1] == '-');
    assert(kinds[k->qid - 1] == MFLASHKV_BUFFER_HBM);
    assert(allocations.at(reinterpret_cast<void*>(k->va)) == gpu);
    assert(k->bus == 0xb0 + gpu && !k->devfn && !k->domain);
    assert(k->ipc.gpu_uuid[0] == gpu + 2 && k->ipc.ipc_handle[0] == gpu + 1);
    if (k->qid == fail_qid) {
        if (bind_error == EIO) pinned = true; // KFD could not roll back the pin.
        errno = bind_error;
        return -1;
    }
    pinned = true;
    bindings[k->qid - 1] = '0' + gpu;
    return 0;
}
static int mock_ioctl(int fd, unsigned long op, mflashkv_request* r) {
    assert(fd == 101 && opened && r->index == 0);
    if (op == MFLASHKV_QUERY) {
        assert(r->qid >= 1 && r->qid <= initialized);
        r->initialized_qps = initialized;
        r->endpoint.abi = MFLASHKV_ABI;
        r->endpoint.qid = r->qid;
        r->endpoint.buffer_kind = kinds[r->qid - 1];
        return 0;
    }
    assert(op == MFLASHKV_STOP && pinned);
    if (++stop_calls == 1) { errno = EBUSY; return -1; } // Link still claimed.
    pinned = false;
    return 0;
}

#define open mock_open
#define close mock_close
#define ioctl mock_ioctl
#define sleep(seconds) std::raise(SIGTERM)
#define main owner_main
#include "../../target/target_hbm_hip.cc"
#undef main
#undef sleep
#undef ioctl
#undef close
#undef open

static void check(const char* args, int expected, const char* mapping = "--------",
                  unsigned fail = 0, int error = 0) {
    int output[2];
    assert(pipe(output) == 0);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        alarm(3);
        close(output[0]);
        assert(dup2(output[1], STDOUT_FILENO) >= 0);
        assert(dup2(output[1], STDERR_FILENO) >= 0);
        close(output[1]);
        fail_qid = fail;
        bind_error = error;
        std::istringstream words(args);
        std::vector<std::string> tokens{"target_hbm_hip"};
        for (std::string word; words >> word;) tokens.push_back(word);
        std::vector<char*> argv;
        for (auto& word : tokens) argv.push_back(word.data());
        argv.push_back(nullptr);
        const int rc = owner_main(int(tokens.size()), argv.data());
        assert(rc == expected && bindings == mapping);
        assert(!opened && !pinned && allocations.empty());
        assert(stop_calls == (expected == 0 || error == EIO ? 2 : 0));
        std::fflush(stdout);
        _exit(0);
    }
    close(output[1]);
    std::string log;
    char buf[1024];
    for (ssize_t n; (n = read(output[0], buf, sizeof(buf))) > 0;) log.append(buf, n);
    close(output[0]);
    int status = 0;
    assert(waitpid(child, &status, 0) == child);
    const bool ready = log.find("HBM READY:") != std::string::npos;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || ready != (expected == 0)) {
        std::fprintf(stderr, "Failed owner test: %s\n%s", args, log.c_str());
        std::abort();
    }
}

int main() {
    assert(!mflashkv_queue_kinds(1, initialized, nullptr, 0, kinds));
    check("3 0", 0, "33333333");
    check("3 0 3 1", 0, "3-3-----");
    check("--multi 0 5:4 1:2 3:1 1:7", 0, "31-5--1-");
    check("--multi 0 0:1 1:2 2:3 3:4 4:5 5:6 6:7 7:8", 0, "01234567");
    for (auto args : {"--multi 0", "--multi 0 :1", "--multi 0 1:", "--multi 0 2:3:4",
                      "--multi 0 1:0", "--multi 0 1:2 4:2", "3 0 1 1"})
        check(args, 2);
    check("--multi 0 1:1 8:2", 1);
    check("--multi 0 1:1 2:9", 1);
    check("--multi 0 0:1", 1, "--------", 1, EBUSY);
    check("--multi 0 0:1", 1, "--------", 1, EIO);
    check("--multi 0 0:1 1:2 2:3", 1, "01------", 3, EIO);

    const unsigned dram[] = {2, 4, 2};
    assert(mflashkv_queue_kinds(1, initialized, dram, 3, kinds) == -EINVAL);
    assert(mflashkv_queue_kinds(0, initialized, dram, 1, kinds) == -EINVAL);
    for (unsigned invalid : {0u, 1u, initialized + 1})
        assert(mflashkv_queue_kinds(1, initialized, &invalid, 1, kinds) == -EINVAL);
    assert(!mflashkv_queue_kinds(1, initialized, dram, 2, kinds));
    check("3 0", 0, "3-3-3333");
    check("--multi 0 2:3 4:1", 0, "4-2-----");
    initialized = 2;
    assert(!mflashkv_queue_kinds(1, initialized, dram, 1, kinds));
    assert(kinds[0] == MFLASHKV_BUFFER_HBM && kinds[1] == MFLASHKV_BUFFER_DRAM);
    check("0 0 1", 0, "0-------");
    check("--multi 0 4:1", 0, "4-------");
    check("4 0", 0, "4-------");
    check("4 0 2", 1);
    check("--multi 0 4:1 2:2", 1); // Reject before the first KFD bind or STOP.
    assert(!mflashkv_queue_kinds(0, initialized, nullptr, 0, kinds));
    check("4 0", 1);
    std::puts("KFD owner CPU regression passed");
}
