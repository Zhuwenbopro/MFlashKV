// Host-side setup and teardown only. No binding, module loading or I/O submission.
#include "mflashkv/hcu_session.hpp"
#include <hip/hip_runtime.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mflashkv::hcu {
Session::~Session() {
    if (state_ == State::Active && owner_ == getpid() && close())
        std::fprintf(stderr, "mfhcu: implicit close failed, check controller and DMA state\n");
}

Link* Session::link() const {
    return state_ == State::Active && owner_ == getpid() ? link_ : nullptr;
}

int Session::open(uint32_t budget, uint32_t poll_limit, uint32_t policy) {
    if (state_ != State::Fresh)
        return -EALREADY;
    owner_ = getpid();
    state_ = State::Starting;
    const int rc = start(budget, poll_limit, policy);
    if (rc) {
        const int cleanup = close();
        return cleanup ? cleanup : rc;
    }
    state_ = State::Active;
    return 0;
}

int Session::start(uint32_t budget, uint32_t poll_limit, uint32_t policy) {
    if (!budget || budget > MFH_MAX_BUDGET || !poll_limit || policy > MFH_BATCH_FLUSH ||
        sysconf(_SC_PAGESIZE) != MFH_PAGE)
        return -EINVAL;
    if (policy != MFH_READ_ONLY && !MFH_RW_LBA)
        return -EPERM;
    char bus[64]{};
    hipDeviceProp_t props{};
    if (hipGetDevice(&device_) != hipSuccess ||
        hipDeviceGetPCIBusId(bus, sizeof(bus), device_) != hipSuccess ||
        hipGetDeviceProperties(&props, device_) != hipSuccess)
        return -EIO;
    const auto* arch = props.gcnArchName;
    if (strcasecmp(bus, MF_HCU_PCI) || props.warpSize != 64 || std::strncmp(arch, "gfx938", 6) ||
        (arch[6] && arch[6] != ':') || !props.hdpMemFlushCntl ||
        uintptr_t(props.hdpMemFlushCntl) % alignof(uint32_t))
        return -ENODEV;

    if (hipExtMallocWithFlags(&peer_, PEER_BYTES, hipDeviceMallocUncached) != hipSuccess)
        return -ENOMEM;
    mfh_setup request{};
    if (!mfh_init_request(&request, reinterpret_cast<uintptr_t>(peer_), policy, budget))
        return -EINVAL;
    if (hipMalloc(&link_, sizeof(Link)) != hipSuccess)
        return -ENOMEM;
    if (hipMemset(peer_, 0, PEER_BYTES) != hipSuccess || hipDeviceSynchronize() != hipSuccess)
        return -EIO;

    // After SETUP is attempted even a failed reply requires STOP. The driver
    // can already own the controller and peer mapping when copy_to_user fails.
    fd_ = ::open("/dev/mfhcu", O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd_ < 0)
        return -errno;
    mfh_setup response = request;
    if (ioctl(fd_, MFH_SETUP, &response))
        return -errno;
    if (!mfh_response_ok(&request, &response))
        return -EPROTO;
    if (ioctl(fd_, MFH_ARM))
        return -errno;

    void* bar = mmap(nullptr, MFH_PAGE, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (bar == MAP_FAILED)
        return -errno;
    page_ = bar;
    mapped_ = true;
    if (!page_ ||
        hipHostRegister(page_, MFH_PAGE, hipHostRegisterMapped | hipHostRegisterIoMemory) != hipSuccess)
        return -EIO;
    registered_ = true;
    void* db = nullptr;
    if (hipHostGetDevicePointer(&db, page_, 0) != hipSuccess)
        return -EIO;
    Link image{};
    if (!bind_direct(image, response.grant, peer_, db, props.hdpMemFlushCntl, poll_limit))
        return -EPROTO;
#if MFH_STRESS_1G
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device_) != hipSuccess || khz <= 0)
        return -ENODEV;
    image.write_timeout_ticks = uint64_t(khz) * 5000;
#endif
    if (hipMemcpy(link_, &image, sizeof(image), hipMemcpyHostToDevice) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess)
        return -EIO;
    return 0;
}

int Session::close() {
    if (state_ == State::Fresh || state_ == State::Closed)
        return 0;
    if (owner_ != getpid())
        return -EPERM;
    if (retained())
        return -EOWNERDEAD;
    // Hide link() immediately. Stop at the first uncertain ownership boundary.
    state_ = State::Retained;
    if (peer_) {
        int current = -1;
        if (hipGetDevice(&current) != hipSuccess || current != device_)
            return -EXDEV;
        if (hipDeviceSynchronize() != hipSuccess)
            return -EIO;
    }
    if (registered_ && hipHostUnregister(page_) != hipSuccess)
        return -EBUSY;
    registered_ = false;
    if (mapped_ && munmap(page_, MFH_PAGE))
        return -errno;
    mapped_ = false;
    page_ = nullptr;
    if (fd_ >= 0 && ioctl(fd_, MFH_STOP))
        return -errno;
    // Only successful STOP proves the controller is quiet and KFD has
    // released the peer mapping. Do not retry a failed Linux close(2).
    const int rc = fd_ >= 0 && ::close(fd_) ? -errno : 0;
    fd_ = -1;
    if (link_ && hipFree(link_) != hipSuccess)
        return -EIO;
    link_ = nullptr;
    if (peer_ && hipFree(peer_) != hipSuccess)
        return -EIO;
    peer_ = nullptr;
    state_ = State::Closed;
    return rc;
}
} // namespace mflashkv::hcu
