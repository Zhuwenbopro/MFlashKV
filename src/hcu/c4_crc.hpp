// IEEE CRC-32 of exactly one 4 KiB block, matching zlib.crc32(data).
#pragma once
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define MF_CRC4K_FN __device__ __forceinline__
#define MF_CRC4K_TABLE __device__ __constant__
#define MF_CRC4K_HD __host__ __device__
#else
#define MF_CRC4K_FN inline
#define MF_CRC4K_TABLE
#define MF_CRC4K_HD
#endif

namespace mf_crc4k_detail {
// Reflected representation: bit 31 is the multiplicative identity.
MF_CRC4K_HD constexpr uint32_t step(uint32_t x) {
    return (x >> 1) ^ ((0u - (x & 1u)) & 0xedb88320u);
}

struct Tables {
    uint32_t slice[16][256]{};
    uint32_t weight[256]{};

    MF_CRC4K_HD constexpr Tables() {
        for (unsigned b = 0; b < 256; ++b) {
            uint32_t x = b;
            for (unsigned k = 0; k < 8; ++k)
                x = step(x);
            slice[0][b] = x;
        }
        for (unsigned k = 1; k < 16; ++k)
            for (unsigned b = 0; b < 256; ++b) {
                const uint32_t x = slice[k - 1][b];
                slice[k][b] = (x >> 8) ^ slice[0][x & 255u];
            }
        // Append 16 zero bytes for each fragment to our right.
        weight[255] = 0x80000000u;
        for (int i = 254; i >= 0; --i) {
            const uint32_t x = weight[i + 1];
            weight[i] = slice[15][x & 255u] ^ slice[14][(x >> 8) & 255u] ^
                        slice[13][(x >> 16) & 255u] ^ slice[12][x >> 24];
        }
    }
};

static MF_CRC4K_TABLE constexpr Tables tables{};

static MF_CRC4K_FN uint32_t contribution(const uint8_t* data, unsigned lane) {
    // Only the first fragment receives the initial all-ones state. The
    // remaining fragments contribute linearly, before the final complement.
    const uint8_t* p = data + 16 * lane;
    uint32_t crc = 0;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned byte = p[i] ^ (lane == 0 && i < 4 ? 255u : 0u);
        crc ^= tables.slice[15 - i][byte];
    }
    uint32_t x = tables.weight[lane];
    uint32_t result = 0;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned i = 0; i < 32; ++i) {
        result ^= (0u - (crc >> 31)) & x;
        crc <<= 1;
        x = step(x);
    }
    return result;
}
} // namespace mf_crc4k_detail

// All 256 threads must enter with the same pointer. The input may also be
// a shared-memory tile filled cooperatively immediately before this call.
static MF_CRC4K_FN uint32_t mf_crc4k(const uint8_t* data) {
#if defined(__HIPCC__) || defined(__CUDACC__)
    __shared__ uint32_t partial[256];
    const unsigned lane = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    __syncthreads();
    partial[lane] = mf_crc4k_detail::contribution(data, lane);
#pragma unroll
    for (unsigned stride = 128; stride; stride >>= 1) {
        __syncthreads();
        if (lane < stride)
            partial[lane] ^= partial[lane + stride];
    }
    __syncthreads();
    return ~partial[0];
#else
    // Host-only builds use the same weights and byte transforms for tests.
    uint32_t result = 0;
    for (unsigned lane = 0; lane < 256; ++lane)
        result ^= mf_crc4k_detail::contribution(data, lane);
    return ~result;
#endif
}

#undef MF_CRC4K_FN
#undef MF_CRC4K_TABLE
#undef MF_CRC4K_HD
