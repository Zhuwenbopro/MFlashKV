// Standalone HIP bridge for the DSV4 C4 missing-token replay. No libtorch.
#include <hip/hip_runtime.h>
#include "hisparse_c4.hpp"

namespace {
using namespace mflashkv::c4;

__global__ void scatter_c4(const uint8_t* stage, uint8_t* dst, const Item* entries) {
    // One gfx938 wave per token. C4 starts and block boundaries are aligned
    // to 64 bytes. A 16-byte lane never straddles two staging pages.
    const Item item = entries[blockIdx.x];
    const u32 lane = threadIdx.x;
    if (lane < Value / 16) {
        const u32 src = staged_value(item, lane * 16);
        const u64 out = value_offset(item.dst) + lane * 16;
        *reinterpret_cast<uint4*>(dst + out) = *reinterpret_cast<const uint4*>(stage + src);
    } else if (lane == Value / 16) {
        *reinterpret_cast<u64*>(dst + scale_offset(item.dst)) =
            *reinterpret_cast<const u64*>(stage + item.scale);
    }
}
} // namespace

extern "C" int mf_c4_map(const int64_t* src, const int32_t* dst, const int32_t* counts,
                          uint32_t rows, uint32_t width, int32_t real, uint32_t blocks,
                          uint64_t dst_bytes, mflashkv::c4::Item* items,
                          uint32_t* pages, uint32_t* sizes) {
    return mflashkv::c4::map(src, dst, counts, rows, width, real, blocks, dst_bytes,
                             items, pages, sizes);
}

extern "C" int mf_c4_scatter(const void* stage, void* dst, const void* entries,
                              uint32_t count, hipStream_t stream) {
    if (!stage || !dst || !entries || !count ||
        ((uintptr_t(stage) | uintptr_t(dst)) & 15u))
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(scatter_c4, dim3(count), dim3(64), 0, stream,
                       static_cast<const uint8_t*>(stage), static_cast<uint8_t*>(dst),
                       static_cast<const mflashkv::c4::Item*>(entries));
    return hipGetLastError();
}

extern "C" const char* mf_c4_error(int status) {
    return hipGetErrorString(static_cast<hipError_t>(status));
}
