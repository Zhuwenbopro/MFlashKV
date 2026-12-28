// CPU-only fixture for the real ctypes bridge. Build from the repository root:
// c++ -std=c++17 -DMFLASHKV_CPU_TEST -Itests/hcu -Iinclude -Isrc/hcu tests/hcu/torch_striped.cpp
#include "mflashkv/hcu.hpp"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::hcu;

// Substitutes for HIP and NVMe only. Metadata, slicing, lockstep launches,
// destination addresses, error propagation and the public C ABI are real.
using hipDeviceptr_t = void*;
enum hipError_t { hipSuccess, hipErrorOutOfMemory, hipErrorUnknown };
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
enum hipStreamCaptureStatus { hipStreamCaptureStatusNone, hipStreamCaptureStatusActive };
constexpr int hipMemoryTypeDevice = 1;
constexpr unsigned hipHostMallocMapped = 2, hipHostMallocCoherent = 4;
struct hipPointerAttribute_t { int type = hipMemoryTypeDevice, isManaged = 0, device = 0; };

namespace {
char mock_stream;
std::vector<uint8_t> tensor;
std::vector<uint32_t> launches;
int failed_ssd = -1;
bool capture = false, upload_error = false;
uint32_t syncs = 0;
int device_allocations = 0, pinned_allocations = 0;
bool fail_pin = false, fail_map = false, fail_release = false, fail_status = false;
unsigned copies = 0, stages = 0, downloads = 0;
DeviceLink links[4];

const char* hipGetErrorString(hipError_t) { return "mock error"; }
hipError_t hipGetDevice(int* device) { *device = 0; return hipSuccess; }
hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus* result) {
    assert(stream == &mock_stream);
    *result = capture ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone;
    return hipSuccess;
}
hipError_t hipPointerGetAttributes(hipPointerAttribute_t*, void*) { return hipSuccess; }
hipError_t hipMemGetAddressRange(void** base, size_t* size, void*) {
    *base = tensor.data();
    *size = tensor.size();
    return hipSuccess;
}
hipError_t hipMalloc(void** out, size_t size) {
    *out = std::aligned_alloc(64, size);
    if (*out)
        ++device_allocations;
    return *out ? hipSuccess : hipErrorOutOfMemory;
}
hipError_t hipFree(void* ptr) {
    std::free(ptr);
    --device_allocations;
    return hipSuccess;
}
hipError_t hipHostMalloc(void** out, size_t size, unsigned flags) {
    assert(flags == (hipHostMallocMapped | hipHostMallocCoherent));
    if (fail_pin)
        return hipErrorOutOfMemory;
    *out = std::aligned_alloc(64, size);
    if (*out)
        ++pinned_allocations;
    return *out ? hipSuccess : hipErrorOutOfMemory;
}
hipError_t hipHostGetDevicePointer(void** mapped, void* host, unsigned flags) {
    assert(!flags && host);
    if (fail_map)
        return hipErrorUnknown;
    *mapped = host;
    return hipSuccess;
}
hipError_t hipHostFree(void* host) {
    if (fail_release)
        return hipErrorUnknown;
    std::free(host);
    --pinned_allocations;
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, hipMemcpyKind kind, hipStream_t stream) {
    assert(stream == &mock_stream);
    ++copies;
    if (upload_error && kind == hipMemcpyHostToDevice)
        return hipErrorUnknown;
    std::memcpy(dst, src, size);
    return hipSuccess;
}
hipError_t hipMemsetAsync(void* dst, int value, size_t size, hipStream_t stream) {
    assert(stream == &mock_stream);
    std::memset(dst, value, size);
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t stream) {
    assert(stream == &mock_stream);
    ++syncs;
    return hipSuccess;
}
} // namespace

#include "torch_bridge.cc"

extern "C" hipError_t mf_metadata_xfer(void* dst, const void* src, size_t bytes,
                                       void* clear, size_t zero, hipStream_t stream) {
    assert(stream == &mock_stream && src && dst);
    assert(bytes && bytes % 8 == 0 && zero % 8 == 0);
    if (zero) {
        ++stages;
        assert(clear);
        if (upload_error)
            return hipErrorUnknown;
        std::memset(clear, 0, zero);
    } else {
        ++downloads;
        assert(!clear);
        if (fail_status)
            return hipErrorUnknown;
    }
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}

namespace mflashkv::hcu {
int open_local_link(const LocalLinkOptions& opts, IoLink* link) {
    assert(opts.index < 4);
    link->device = &links[opts.index];
    link->remote.memory.buffer_kind = MFLASHKV_BUFFER_HBM;
    link->remote.nvme.ssd_id = opts.index;
    link->remote.nvme.depth = 256u << opts.index;
    link->remote.nvme.block_count = opts.block_count;
    return 0;
}
int close_link(IoLink*) { return 0; }
int read_windowed_batches(const IoBatch* b, uint32_t n, hipStream_t stream, uint32_t window) {
    assert(stream == &mock_stream && window == kMaxWaveRequests);
    launches.push_back(n);
    bool seen[4]{};
    for (uint32_t j = 0; j < n; ++j) {
        const auto disk = static_cast<DeviceLink*>(b[j].link) - links;
        assert(disk >= 0 && disk < 4 && !seen[disk]);
        seen[disk] = true;
        const auto& req = b[j].requests;
        assert(*req.count == req.capacity && req.capacity && req.capacity <= 32768);
        for (uint32_t i = 0; i < req.capacity; ++i) {
            const auto& item = req.items[i];
            assert(item.block_id < 1024 && !item.lkey);
            assert(item.address >= tensor.data() && item.address + kBlockBytes <= tensor.data() + tensor.size());
            const uint64_t marker = disk * 1024 + item.block_id;
            std::memcpy(item.address, &marker, sizeof(marker));
            auto& result = b[j].results[i];
            assert(result.code == IoCode::Pending);
            result.code = disk == failed_ssd ? IoCode::NvmeError : IoCode::Success;
        }
    }
    return 0;
}
int submit_batches(const IoBatch* b, uint32_t n, hipStream_t stream, Operation op) {
    assert(op == Operation::Read);
    for (uint32_t j = 0; j < n; ++j) {
        const auto disk = static_cast<DeviceLink*>(b[j].link) - links;
        assert(disk >= 0 && disk < 4);
        assert(*b[j].requests.count < (256u << disk));
    }
    return read_windowed_batches(b, n, stream, kMaxWaveRequests);
}
int finish_batches(const IoBatch*, uint32_t, hipStream_t, ReadPolicy) { return 0; }
int submit_grouped_writes(const IoBatch*, uint32_t, hipStream_t, WritePolicy) { return -ENOTSUP; }
int finish_grouped_writes(const IoBatch*, uint32_t, hipStream_t) { return -ENOTSUP; }
} // namespace mflashkv::hcu

static void test_stripes(unsigned kernel_mask) {
    void* peers[4]{};
    const uint32_t index[] = {3, 1, 0, 2};
    failed_ssd = -1;
    upload_error = false;
    copies = stages = downloads = 0;
    int expected_pinned = 0;
    for (uint32_t j = 0; j < 4; ++j) {
        const bool kernel = (kernel_mask >> j) & 1;
        const auto open = kernel ? mf_torch_open_kernel_metadata : mf_torch_open;
        assert(!open("mock", 0, index[j], 1, 700, 1024, &peers[j]));
        expected_pinned += kernel;
    }
    assert(device_allocations == 4 && pinned_allocations == expected_pinned);
    std::vector<uint64_t> offsets;
    auto run = [&](uint64_t stripe, int mode) {
        tensor.assign(offsets.size() * kBlockBytes, 0xff);
        launches.clear();
        const auto start = syncs;
        const int rc = mf_torch_read_striped(peers, 4, tensor.data(), tensor.size(), offsets.data(),
                                             stripe, &mock_stream, mode);
        if (!rc) {
            assert(syncs == start + launches.size());
            for (size_t i = 0; i < offsets.size(); ++i) {
                uint64_t value;
                std::memcpy(&value, tensor.data() + i * kBlockBytes, sizeof(value));
                const auto p = offsets[i];
                const uint64_t want = index[(p / stripe) % 4] * 1024 +
                                      (p / (4 * stripe)) * stripe + p % stripe;
                assert(value == want);
            }
        }
        return rc;
    };
    for (auto stride : {1u, 3u, 16u}) {
        for (int mode : {0, 1, 2}) {
            offsets.resize(2049);
            for (size_t i = 0; i < offsets.size(); ++i)
                offsets[i] = (i * 23) % 3000;
            offsets[3] = offsets[7];
            assert(!run(stride, mode) && launches.front() == 4);
            assert(mode == 0 ? launches.size() > 1 : launches.size() == 1);
        }
    }
    // Fill each distinct depth to its own depth - 1 in one launch. Exceed
    // each peer in turn. Only batch mode must split at this boundary.
    offsets.clear();
    for (uint32_t j = 0; j < 4; ++j)
        offsets.insert(offsets.end(), (256u << index[j]) - 1, j * 16);
    assert(!run(16, 0) && launches == std::vector<uint32_t>{4});
    for (uint32_t j = 0; j < 4; ++j) {
        offsets.push_back(j * 16);
        assert(!run(16, 0) && launches == std::vector<uint32_t>({4, 1}));
        assert(!run(16, 1) && launches == std::vector<uint32_t>{4});
        assert(!run(16, 2) && launches == std::vector<uint32_t>{4});
        offsets.pop_back();
    }
    offsets = {63, 48, 63};
    assert(!run(16, 2) && launches == std::vector<uint32_t>{1});
    assert(run(0, 2) == -EINVAL && launches.empty());
    capture = true;
    assert(run(16, 2) == -ENOTSUP && launches.empty());
    capture = false;
    offsets.assign(32769, 16);
    offsets.back() = 4096;
    assert(run(16, 2) == -ERANGE && launches.empty() && tensor[0] == 0xff);
    offsets.back() = 16;
    assert(!run(16, 2) && launches == std::vector<uint32_t>({1, 1}));
    assert(stages == downloads);
    assert((stages > 0) == (expected_pinned != 0));
    assert((copies > 0) == (expected_pinned != 4));
    offsets = {16, 48};
    failed_ssd = index[1];
    const auto start = syncs;
    assert(run(16, 2) == -EIO && syncs == start + 1);
    assert(run(16, 2) == -EINVAL && launches.empty());
    // Unused queues are still usable and even a failed upload must drain.
    upload_error = true;
    assert(mf_torch_read(peers[0], tensor.data(), kBlockBytes, 0, nullptr, &mock_stream, 2) == -EIO);
    assert(syncs == start + 2);
    for (auto& peer : peers)
        assert(!mf_torch_close(&peer) && !peer);
    assert(device_allocations == 0 && pinned_allocations == 0);
}

static void test_kernel_lifetime() {
    void* handle = nullptr;
    auto open = [&]() { return mf_torch_open_kernel_metadata("mock", 0, 1, 1, 700, 1024, &handle); };
    fail_pin = true;
    assert(open() == -ENOMEM && !handle);
    fail_pin = false;
    fail_map = true;
    assert(open() == -EIO && !handle);
    fail_map = false;
    assert(!device_allocations && !pinned_allocations);
    assert(!open() && handle);
    failed_ssd = -1;
    upload_error = false;
    copies = stages = downloads = 0;
    tensor.assign(kBlockBytes, 0xff);
    auto read = [&]() {
        return mf_torch_read(handle, tensor.data(), tensor.size(), 19, nullptr, &mock_stream, 2);
    };
    for (int i = 0; i < 3; ++i) {
        assert(!read());
        uint64_t value;
        std::memcpy(&value, tensor.data(), sizeof(value));
        assert(value == 1024 + 19);
    }
    assert(stages == 3 && downloads == 3 && copies == 0 && pinned_allocations == 1);
    fail_status = true;
    const auto start = syncs;
    assert(read() == -EIO && syncs == start + 1);
    assert(read() == -EINVAL && syncs == start + 1);
    fail_status = false;
    fail_release = true;
    assert(mf_torch_close(&handle) == -EIO && handle && !device_allocations && pinned_allocations == 1);
    fail_release = false;
    assert(!mf_torch_close(&handle) && !handle && !device_allocations && !pinned_allocations);
    // A kernel-enabled queue still submits writes through the original copy path.
    assert(!open());
    copies = stages = downloads = 0;
    assert(mf_torch_io(handle, tensor.data(), tensor.size(), 2, &mock_stream, 1) == -ENOTSUP);
    assert(copies == 1 && !stages && !downloads);
    assert(!mf_torch_close(&handle) && !handle && !device_allocations && !pinned_allocations);
}

int main() {
    test_stripes(0);
    test_stripes(0xf);
    test_stripes(0x5);
    test_kernel_lifetime();
}
