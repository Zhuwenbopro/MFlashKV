// Tests the exact HIP control path with nonzero descriptors and guard bytes.
// No NVMe, peer access, KFD registration or model is required.
#include <hip/hip_runtime.h>
#include "../../src/hcu/torch_read.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" hipError_t mf_metadata_xfer(void* dst, const void* src, size_t bytes,
                                       void* clear, size_t zero, hipStream_t stream);

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(rc));
        std::abort();
    }
}

int main() {
    using namespace mflashkv;
    using namespace mflashkv::hcu::torch_detail;
    constexpr size_t prefix = kStripeDisks * sizeof(IoBatch) + 8;
    constexpr size_t offset = prefix + kMaxPages * sizeof(IoRequest) + 64;
    constexpr size_t capacity = offset + kMaxPages * sizeof(IoStatus) + 64;
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    void *host, *mapped, *device;
    check(hipHostMalloc(&host, capacity, hipHostMallocMapped | hipHostMallocCoherent));
    check(hipHostGetDevicePointer(&mapped, host, 0));
    check(hipMalloc(&device, capacity));
    auto* h = static_cast<uint8_t*>(host);
    auto* m = static_cast<uint8_t*>(mapped);
    auto* d = static_cast<uint8_t*>(device);
    std::vector<uint8_t> expected(capacity), image(capacity);
    for (uint32_t n : {1u, 33u, 512u, 1023u, 1024u, 2048u, 4096u, kMaxPages, 7u}) {
        const size_t bytes = prefix + n * sizeof(IoRequest);
        const size_t results = n * sizeof(IoStatus);
        std::memset(h, 0x35, capacity);
        for (size_t i = 0; i < bytes; ++i)
            h[i] = 1 + (i * 11 + n) % 255;
        std::fill(expected.begin(), expected.end(), 0xab);
        std::memcpy(expected.data(), h, bytes);
        std::memset(expected.data() + offset, 0, results);
        check(hipMemsetAsync(d, 0xab, capacity, stream));
        check(mf_metadata_xfer(d, m, bytes, d + offset, results, stream));
        check(hipStreamSynchronize(stream));
        check(hipMemcpy(image.data(), d, capacity, hipMemcpyDeviceToHost));
        assert(image == expected);
        for (size_t i = 0; i < results; ++i)
            expected[offset + i] = 1 + (i * 7 + n) % 255;
        check(hipMemcpy(d + offset, expected.data() + offset, results, hipMemcpyHostToDevice));
        check(mf_metadata_xfer(m + offset, d + offset, results, nullptr, 0, stream));
        check(hipStreamSynchronize(stream));
        assert(std::memcmp(h, expected.data(), bytes) == 0);
        assert(std::memcmp(h + offset, expected.data() + offset, results) == 0);
        auto guard = [](uint8_t v) { return v == 0x35; };
        assert(std::all_of(h + bytes, h + offset, guard));
        assert(std::all_of(h + offset + results, h + capacity, guard));
    }
    assert(mf_metadata_xfer(d, m, 7, nullptr, 0, stream) == hipErrorInvalidValue);
    assert(mf_metadata_xfer(d, m, 8, nullptr, 8, stream) == hipErrorInvalidValue);
    check(hipFree(d));
    check(hipHostFree(h));
    check(hipStreamDestroy(stream));
}
