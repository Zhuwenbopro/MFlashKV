#pragma once
// The scheduler uses one gfx938 wavefront per link, including in local-only builds.
namespace mflashkv::hcu::detail {
struct Lanes { uint32_t rank, size; };
__device__ inline Lanes group() { return {threadIdx.x, blockDim.x}; }
} // namespace mflashkv::hcu::detail
