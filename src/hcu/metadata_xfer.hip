// Tiny control messages only. This kernel never sees a queue, tensor or disk.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>

namespace {
__global__ void metadata_xfer(uint8_t* dst, const uint8_t* src, uint32_t n,
                              uint8_t* clear, uint32_t m) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t value;
        __builtin_memcpy(&value, src + size_t(i) * 8, 8);
        __builtin_memcpy(dst + size_t(i) * 8, &value, 8);
    }
    if (i < m)
        __builtin_memset(clear + size_t(i) * 8, 0, 8);
}
} // namespace

extern "C" hipError_t mf_metadata_xfer(void* dst, const void* src, size_t bytes,
                                       void* clear, size_t zero, hipStream_t stream) {
    if (!dst || !src || !bytes || (zero && !clear) ||
        ((bytes | zero) & 7) || bytes > (1u << 24) || zero > (1u << 24))
        return hipErrorInvalidValue;
    unsigned int n = bytes / 8, m = zero / 8;
    const auto blocks = ((n > m ? n : m) + 255) / 256;
    metadata_xfer<<<blocks, 256, 0, stream>>>(
        static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), n,
        static_cast<uint8_t*>(clear), m);
    return hipGetLastError();
}
