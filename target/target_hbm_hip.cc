/* Allocation owner only, for AMD GPUs: no per-I/O work or HIP kernels on staging buffers.
 * The HIP counterpart of target_hbm.c. */
#include <hip/hip_runtime.h>
#ifdef MFLASHKV_HCU_KFD
#include "hcu_kfd_abi.h"
#else
#include <hsa/hsa_ext_amd.h>
#endif
#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "mflashkv/local_uapi.h"

static volatile sig_atomic_t stopping;
static void stop_signal(int) { stopping = 1; return; }
static bool hip_ok(hipError_t status, const char* operation) {
    if (status == hipSuccess)
        return true;
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
    return false;
}
/* The initiator opens the allocation through the HIP IPC handle and checks the GPU UUID. */
static bool bind_hbm(int fd, int gpu, void* buffer, mflashkv_hbm_request request, bool& needs_stop) {
    mflashkv_local_hbm h{};
    hipIpcMemHandle_t ipc;
    hipUUID uuid;
    static_assert(sizeof(uuid.bytes) == sizeof(h.ipc.gpu_uuid), "HIP UUID size");
    static_assert(sizeof(ipc) == sizeof(h.ipc.ipc_handle), "HIP IPC handle size");
    h.target = request;
    if (!hip_ok(hipIpcGetMemHandle(&ipc, buffer), "export local queues and slots") ||
        !hip_ok(hipDeviceGetUuid(&uuid, gpu), "get GPU UUID"))
        return false;
    std::memcpy(h.ipc.gpu_uuid, uuid.bytes, sizeof(h.ipc.gpu_uuid));
    std::memcpy(h.ipc.ipc_handle, &ipc, sizeof(ipc));
#ifdef MFLASHKV_HCU_KFD
    mflashkv_kfd_hbm k{};
    char pci[32]{};
    unsigned domain, bus, device, function;
    if (!hip_ok(hipDeviceGetPCIBusId(pci, sizeof(pci), gpu), "get HCU BDF") ||
        std::sscanf(pci, "%x:%x:%x.%x", &domain, &bus, &device, &function) != 4 ||
        domain > 65535 || bus > 255 || device > 31 || function > 7)
        return false;
    k.index = request.index;
    k.qid = request.qid;
    k.va = reinterpret_cast<uintptr_t>(buffer);
    k.domain = domain;
    k.bus = bus;
    k.devfn = (device << 3) | function;
    k.ipc = h.ipc;
    const int rc = ioctl(fd, MFLASHKV_LOCAL_SET_KFD, &k);
    // A failed KFD rollback can leave a peer pinned even on the first bind.
    // EBUSY from another owner must never trigger a controller stop.
    if (rc && errno == EIO)
        needs_stop = true;
#else
    const int rc = ioctl(fd, MFLASHKV_LOCAL_SET_HBM, &h);
#endif
    if (rc) {
        std::perror("bind HBM");
        return false;
    }
    needs_stop = true;
#ifdef MFLASHKV_HCU_KFD
    std::printf("KFD HBM: index=%u qid=%u uncached=1 bytes=%zu gpu=%d bdf=%04x:%02x:%02x.%x\n",
                request.index, request.qid, size_t(MFLASHKV_KFD_BYTES), gpu, domain, bus, device, function);
#endif
    return true;
}
static int number(const char* text, int maximum, const char** after_colon = nullptr) {
    char* end;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno || end == text || *end != (after_colon ? ':' : '\0') || value < 0 || value > maximum)
        return -1;
    if (after_colon)
        *after_colon = end + 1;
    return int(value);
}
int main(int argc, char** argv) {
#ifdef MFLASHKV_HCU_KFD
    const size_t bytes = MFLASHKV_KFD_BYTES;
#else
    const size_t bytes = MFLASHKV_HBM_BYTES;
#endif
    static void* buffers[MFLASHKV_QPS];
    int queue_gpu[MFLASHKV_QPS];
    std::fill_n(queue_gpu, MFLASHKV_QPS, -1);
    static mflashkv_request request;
    bool needs_stop = false;
    int fd = -1, result = 1;
    unsigned int count = 0;
    const bool multi = argc > 1 && !std::strcmp(argv[1], "--multi");
    if (argc < 3 || (multi && argc == 3)) {
        std::fprintf(stderr, "target_hbm_hip GPU INDEX [QID ...]\n"
                             "target_hbm_hip --multi INDEX GPU:QID [GPU:QID ...]\n");
        return 2;
    }
    const int single_gpu = multi ? -1 : number(argv[1], 65535);
    const int index = number(argv[2], MFLASHKV_MAX_TARGETS - 1);
    if ((!multi && single_gpu < 0) || index < 0)
        return 2;
    for (int n = 3; n < argc; n++) {
        const char* text = argv[n];
        const int gpu = multi ? number(text, 65535, &text) : single_gpu;
        const int qid = number(text, MFLASHKV_QPS);
        if (gpu < 0 || qid <= 0 || queue_gpu[qid - 1] >= 0)
            return 2;
        queue_gpu[qid - 1] = gpu;
    }
    struct sigaction action {};
    action.sa_handler = stop_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);
    // All HBM QIDs of one controller share the same KFD owner process and file.
    // The HIP device and IPC allocation, however, are specific to each QID.
    {
        const char* device = std::getenv("MFLASHKV_TARGET_DEVICE");
        fd = open(device ? device : "/dev/mflashkv_target", O_RDWR | O_CLOEXEC);
    }
    if (fd < 0) {
        std::perror("open target");
        goto cleanup;
    }
    {
        int visible = 0;
        if (!hip_ok(hipGetDeviceCount(&visible), "get visible GPU count"))
            goto cleanup;
        request.index = index;
        request.qid = 1;
        if (ioctl(fd, MFLASHKV_QUERY, &request)) {
            std::perror("query target queues");
            goto cleanup;
        }
        if (!request.initialized_qps || request.initialized_qps > MFLASHKV_QPS) {
            std::fprintf(stderr, "invalid initialized queue count: %u\n", request.initialized_qps);
            goto cleanup;
        }
        const unsigned int initialized = request.initialized_qps;
        const bool select_all = argc == 3;
        if (select_all)
            std::fill_n(queue_gpu, initialized, single_gpu);
        bool selected = false;
        for (unsigned int i = 0; i < MFLASHKV_QPS; ++i) {
            if (queue_gpu[i] < 0)
                continue;
            if (i >= initialized || queue_gpu[i] >= visible) {
                std::fprintf(stderr, "unavailable GPU or QID: gpu=%d index=%d qid=%u\n", queue_gpu[i], index, i+1);
                goto cleanup;
            }
#ifdef MFLASHKV_HCU_KFD
            // Validate the whole plan before binding anything. A partial bind
            // would require STOP, which also affects the controller's DRAM users.
            request.qid = i + 1;
            if (i && ioctl(fd, MFLASHKV_QUERY, &request)) {
                std::perror("query target QID");
                goto cleanup;
            }
            const auto& ep = request.endpoint;
            if (request.initialized_qps != initialized || ep.abi != MFLASHKV_ABI || ep.qid != i + 1) {
                std::fprintf(stderr, "invalid target endpoint: index=%d qid=%u\n", index, i + 1);
                goto cleanup;
            }
            if (select_all && ep.buffer_kind == MFLASHKV_BUFFER_DRAM) {
                queue_gpu[i] = -1;
                continue;
            }
            if (ep.buffer_kind != MFLASHKV_BUFFER_HBM) {
                std::fprintf(stderr, "expected HBM queue: index=%d qid=%u\n", index, i + 1);
                goto cleanup;
            }
#endif
            selected = true;
        }
        if (!selected) {
            std::fprintf(stderr, "no HBM queues on index=%d\n", index);
            goto cleanup;
        }
    }
    for (unsigned int i = 0; i < MFLASHKV_QPS; i++)
        if (queue_gpu[i] >= 0) {
            const int gpu = queue_gpu[i];
            mflashkv_hbm_request h{};
            h.index = index;
            h.qid = i + 1;
            h.dma_buf_fd = -1;
            if (stopping || !hip_ok(hipSetDevice(gpu), "select queue GPU"))
                goto cleanup;
#ifdef MFLASHKV_HCU_KFD
            if (!hip_ok(hipExtMallocWithFlags(&buffers[i], bytes, hipDeviceMallocUncached), "uncached HBM"))
                goto cleanup;
#else
            if (!hip_ok(hipMalloc(&buffers[i], bytes), "hipMalloc"))
                goto cleanup;
#endif
            if (!hip_ok(hipMemset(buffers[i], 0, MFLASHKV_QUEUE_BYTES), "initialize SQ/CQ") ||
                !hip_ok(hipMemset(static_cast<char*>(buffers[i]) + MFLASHKV_QUEUE_BYTES, 0xa5, MFLASHKV_DATA_BYTES),
                        "initialize HBM data") ||
                !hip_ok(hipDeviceSynchronize(), "initialize synchronization"))
                goto cleanup;
#ifdef MFLASHKV_HCU_KFD
            if (!bind_hbm(fd, gpu, buffers[i], h, needs_stop))
                goto cleanup;
#else
            uint64_t offset = 0;
            /* The runtime exports the whole allocation, which it may have rounded up.
             * The target uses the first MFLASHKV_HBM_BYTES of the DMA-BUF. */
            if (hsa_amd_portable_export_dmabuf(buffers[i], bytes, &h.dma_buf_fd, &offset) != HSA_STATUS_SUCCESS ||
                offset) {
                std::fprintf(stderr, "export GPU DMA-BUF failed or is not at the start of its buffer\n");
                if (h.dma_buf_fd >= 0)
                    (void)hsa_amd_portable_close_dmabuf(h.dma_buf_fd);
                goto cleanup;
            }
            const bool ok = bind_hbm(fd, gpu, buffers[i], h, needs_stop);
            (void)hsa_amd_portable_close_dmabuf(h.dma_buf_fd);
            if (!ok)
                goto cleanup;
#endif
            ++count;
        }
    if (stopping)
        goto cleanup;
    if (multi)
        std::printf("HBM READY: gpu=multi index=%d buffers=%u bytes=%zu export=hip\n", index, count, count * bytes);
    else
        std::printf("HBM READY: gpu=%d index=%d buffers=%u bytes=%zu export=hip\n",
                    single_gpu, index, count, count * bytes);
    std::fflush(stdout);
    result = 0;
    while (!stopping) {
        unsigned int i = 0;
        sleep(1);
        request.index = index;
        while (i < MFLASHKV_QPS && queue_gpu[i] < 0)
            i++;
        request.qid = i + 1;
        if (ioctl(fd, MFLASHKV_QUERY, &request)) {
            if (errno != ENODEV) {
                std::perror("query HBM target");
                result = 1;
            }
            break;
        }
    }
cleanup:
    /* Never release the allocation while SSD/RNIC DMA could still use it.
     * A failed stop deliberately keeps this owner alive for recovery. */
    if (needs_stop) {
        std::memset(&request, 0, sizeof(request));
        request.index = index;
        while (ioctl(fd, MFLASHKV_STOP, &request)) {
            std::perror("HBM stop failed; allocation retained, retrying");
            sleep(1);
        }
    }
    if (fd >= 0)
        close(fd);
    for (unsigned int i = 0; i < MFLASHKV_QPS; i++)
        if (buffers[i] && (!hip_ok(hipSetDevice(queue_gpu[i]), "select GPU for release") ||
                           !hip_ok(hipFree(buffers[i]), "hipFree")))
            result = 1;
    return result;
}
