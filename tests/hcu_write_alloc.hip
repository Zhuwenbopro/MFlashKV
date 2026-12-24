// Allocation-only check for the ABI 2 scatter client and Session. No MMIO or SSD.
#include "mflashkv/hcu_lab.hpp"
#include <cstdio>
#include <cstring>
#include <strings.h>

using namespace mflashkv;
static_assert(HCU_DIRECT && MFH_STRESS_1G && MFH_ABI == 2 && MFH_PAGE == 4096);
struct Control {
    IoBatch batch{};
    uint32_t count = 0;
};

static int check(hipError_t rc, const char* step) {
    if (rc == hipSuccess) return 0;
    std::fprintf(stderr, "scatter allocation step=%s rc=%d %s\n", step, int(rc), hipGetErrorString(rc));
    return rc == hipErrorOutOfMemory ? 12 : 11;
}

int main() {
    hipDeviceProp_t x{};
    char bdf[64]{};
    if (hipSetDevice(0) != hipSuccess || hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0) != hipSuccess ||
        hipGetDeviceProperties(&x, 0) != hipSuccess || strcasecmp(bdf, MF_HCU_PCI) ||
        std::strncmp(x.gcnArchName, "gfx938", 6) || x.warpSize != 64 || !x.hdpMemFlushCntl)
        return 10;
    void *ctl = nullptr, *req = nullptr, *status = nullptr, *app = nullptr, *peer = nullptr, *link = nullptr;
    constexpr size_t bytes = size_t(MFH_BLOCKS + 2) * MFH_PAGE;
    hipStream_t stream = nullptr;
    int rc = 0;
    // Match the allocation order of hcu_stress.hip and Session::start.
#define STEP(call) do { if (!rc) rc = check(call, #call); } while (0)
    STEP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    STEP(hipMalloc(&ctl, sizeof(Control)));
    STEP(hipMalloc(&req, sizeof(IoRequest) * MFH_BLOCKS));
    STEP(hipMalloc(&status, sizeof(IoStatus) * MFH_BLOCKS));
    STEP(hipMalloc(&app, bytes));
    STEP(hipMemset(app, 0xa5, bytes));
    STEP(hipDeviceSynchronize());
    STEP(hipExtMallocWithFlags(&peer, PEER_BYTES, hipDeviceMallocUncached));
    STEP(hipMalloc(&link, sizeof(hcu::Link)));
    STEP(hipMemset(peer, 0, PEER_BYTES));
    STEP(hipDeviceSynchronize());
#undef STEP
    if (!rc && (!peer || (reinterpret_cast<size_t>(peer) & (MFH_PAGE - 1)))) rc = 14;
    if (stream && hipStreamDestroy(stream) != hipSuccess) rc = 14;
    void* buffers[]{link, peer, app, status, req, ctl};
    for (auto* p : buffers)
        if (p && hipFree(p) != hipSuccess) rc = 14;
    if (!rc) std::printf("PASS scatter allocation app=%zu peer=%zu released\n", bytes, size_t(PEER_BYTES));
    return rc;
}
