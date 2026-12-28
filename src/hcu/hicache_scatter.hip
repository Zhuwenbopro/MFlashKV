// Private ABI for python/mflashkv/scatter.py. No libtorch dependency.
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
constexpr u32 kCopyTile = 16384;
constexpr u32 kCrcTile = 4096;
constexpr u32 kLanes = 64;
constexpr u32 kChunk = kCrcTile / kLanes;
static_assert(kChunk == (1u << 6));

// Torch int64 rows. end is the exclusive prefix sum of tiles. One grid
// covers all requests, including when lengths differ by orders of magnitude.
struct Job {
    u64 src, dst, bytes, end;
};
static_assert(sizeof(Job) == 32);

__device__ __forceinline__ u32 locate(const Job* jobs, u32 count, u64 tile) {
    u32 lo = 0, hi = count;
    while (lo < hi) {
        const u32 mid = lo + (hi - lo) / 2;
        if (jobs[mid].end <= tile)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

__global__ void copy_kernel(const Job* jobs, u32 count) {
    // Empty copies have been removed, so a one-tile job list has direct indexing.
    const u32 row = count == gridDim.x ? blockIdx.x : locate(jobs, count, blockIdx.x);
    const u64 tile = blockIdx.x - (row ? jobs[row - 1].end : 0);
    const Job j = jobs[row];
    const u64 off = tile * kCopyTile;
    const u32 n = j.bytes - off < kCopyTile ? u32(j.bytes - off) : kCopyTile;
    const auto* src = reinterpret_cast<const uint8_t*>(j.src + off);
    auto* dst = reinterpret_cast<uint8_t*>(j.dst + off);
    const u32 lane = threadIdx.x;
    u32 done = 0;
    if (((j.src | j.dst) & 15u) == 0) {
        for (u32 i = lane; i < n / 16; i += blockDim.x)
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        done = n & ~15u;
    } else if (((j.src | j.dst) & 3u) == 0) {
        for (u32 i = lane; i < n / 4; i += blockDim.x)
            reinterpret_cast<u32*>(dst)[i] = reinterpret_cast<const u32*>(src)[i];
        done = n & ~3u;
    }
    for (u32 i = done + lane; i < n; i += blockDim.x)
        dst[i] = src[i];
}

using Matrix = u32[4][256];
struct CrcTables {
    u32 slice[16][256];
    Matrix shift[32];
};

// The four byte lookups implement a 32x32 binary matrix times a CRC vector.
__host__ __device__ __forceinline__ u32 apply_matrix(const Matrix& m, u32 x) {
    return m[0][x & 255] ^ m[1][(x >> 8) & 255] ^ m[2][(x >> 16) & 255] ^ m[3][x >> 24];
}

void make_tables(CrcTables& t) {
    for (u32 b = 0; b < 256; ++b) {
        u32 x = b;
        for (u32 i = 0; i < 8; ++i)
            x = (x >> 1) ^ ((x & 1) ? 0xedb88320u : 0u);
        t.slice[0][b] = x;
    }
    for (u32 i = 1; i < 16; ++i) {
        for (u32 b = 0; b < 256; ++b) {
            const u32 x = t.slice[i - 1][b];
            t.slice[i][b] = t.slice[0][x & 255] ^ (x >> 8);
        }
    }
    // shift[k] appends 2^k zero bytes to the uncomplemented linear state.
    for (u32 i = 0; i < 4; ++i) {
        for (u32 b = 0; b < 256; ++b) {
            const u32 x = b << (8 * i);
            t.shift[0][i][b] = t.slice[0][x & 255] ^ (x >> 8);
        }
    }
    for (u32 k = 1; k < 32; ++k)
        for (u32 i = 0; i < 4; ++i)
            for (u32 b = 0; b < 256; ++b)
                t.shift[k][i][b] = apply_matrix(t.shift[k - 1], t.shift[k - 1][i][b]);
}

__device__ __forceinline__ u32 shift_bytes(const CrcTables& t, u32 crc, u32 bytes) {
    while (bytes) {
        const u32 k = __builtin_ctz(bytes);
        crc = apply_matrix(t.shift[k], crc);
        bytes &= bytes - 1;
    }
    return crc;
}

// gfx938 is little endian. Each 16-byte update folds the state into the
// first word before the independent slicing-by-16 lookups.
__device__ __forceinline__ u32 slice_word(const CrcTables& t, u32 first, u32 x) {
    return t.slice[first + 3][x & 255] ^ t.slice[first + 2][(x >> 8) & 255] ^
           t.slice[first + 1][(x >> 16) & 255] ^ t.slice[first][x >> 24];
}

__device__ __forceinline__ u32 chunk_crc(const CrcTables& t, const uint8_t* p, u32 n) {
    u32 state = ~0u;
    if (n == kChunk && !(reinterpret_cast<uintptr_t>(p) & 15)) {
        const auto* words = reinterpret_cast<const uint4*>(p);
        #pragma unroll
        for (u32 i = 0; i < kChunk / 16; ++i) {
            const uint4 v = words[i];
            state = slice_word(t, 12, state ^ v.x) ^ slice_word(t, 8, v.y) ^
                    slice_word(t, 4, v.z) ^ slice_word(t, 0, v.w);
        }
    } else {
        for (u32 i = 0; i < n; ++i)
            state = (state >> 8) ^ t.slice[0][(state ^ p[i]) & 255];
    }
    return ~state;
}

__global__ void crc_kernel(const Job* jobs, u32 count, const CrcTables* table, u32* output) {
    const u32 page = locate(jobs, count, blockIdx.x);
    const u64 tile = blockIdx.x - (page ? jobs[page - 1].end : 0);
    const Job j = jobs[page];
    const u64 off = tile * kCrcTile;
    const u32 n = j.bytes - off < kCrcTile ? u32(j.bytes - off) : kCrcTile;
    const u32 lane = threadIdx.x;
    const u32 start = lane * kChunk;
    u32 crc = 0;
    if (start < n)
        crc = chunk_crc(*table, reinterpret_cast<const uint8_t*>(j.src + off + start),
                        n - start < kChunk ? n - start : kChunk);

    // zlib CRC(A || B) = shift(CRC(A), len(B)) XOR CRC(B).
    // Every lane reaches every shuffle, including lanes past the last byte.
    #pragma unroll
    for (u32 level = 0; level < 6; ++level) {
        const u32 step = 1u << level;
        const u32 right = __shfl(crc, (lane + step) & (kLanes - 1), kLanes);
        const u32 split = start + step * kChunk;
        if (!(lane & (2 * step - 1)) && split < n) {
            const u32 shifted = n - split >= step * kChunk
                ? apply_matrix(table->shift[level + 6], crc)
                : shift_bytes(*table, crc, n - split);
            crc = shifted ^ right;
        }
    }
    if (lane == 0) {
        // Shifting each tile by its suffix makes the final XOR order independent.
        const u32 suffix = u32(j.bytes - off - n);
        atomicXor(output + page, shift_bytes(*table, crc, suffix));
    }
}

__global__ void unpack_jobs(const Job* mapped, Job* copy_jobs, Job* crc_jobs,
                            u32* results, u32 count) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        copy_jobs[i] = mapped[2 * i];
        if (crc_jobs) {
            crc_jobs[i] = mapped[2 * i + 1];
            results[i] = 0;
        }
    }
}

__global__ void publish_crc(u32* mapped, const u32* results, u32 count) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        mapped[i] = results[i];
}
} // namespace

extern "C" size_t mf_scatter_tables(void* host) {
    if (host)
        make_tables(*static_cast<CrcTables*>(host));
    return sizeof(CrcTables);
}

extern "C" const char* mf_scatter_error(int status) {
    return hipGetErrorString(static_cast<hipError_t>(status));
}

extern "C" int mf_scatter_copy(const void* rows, u32 count, u32 tiles, hipStream_t stream) {
    if (!rows || !count || !tiles)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(copy_kernel, dim3(tiles), dim3(256), 0, stream,
                       static_cast<const Job*>(rows), count);
    return hipGetLastError();
}

extern "C" int mf_scatter_crc32(const void* rows, u32 count, u32 tiles,
                                const void* table, void* output, hipStream_t stream) {
    if (!rows || !count || !tiles || !table || !output)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(crc_kernel, dim3(tiles), dim3(kLanes), 0, stream,
                       static_cast<const Job*>(rows), count,
                       static_cast<const CrcTables*>(table), static_cast<u32*>(output));
    return hipGetLastError();
}


// Only this library-owned buffer is mapped. The device never sees addresses
// of the caller's HiCache DDR pages, which may be ordinary pageable memory.
extern "C" int mf_scatter_mirror_alloc(size_t bytes, void** host, void** mapped) {
    if (!bytes || !host || !mapped || host == mapped)
        return hipErrorInvalidValue;
    *host = *mapped = nullptr;
    auto rc = hipHostMalloc(host, bytes, hipHostMallocMapped | hipHostMallocCoherent);
    if (rc != hipSuccess)
        return rc;
    rc = hipHostGetDevicePointer(mapped, *host, 0);
    if (rc != hipSuccess || !*mapped) {
        hipHostFree(*host);
        *host = *mapped = nullptr;
        return rc == hipSuccess ? hipErrorInvalidValue : rc;
    }
    return hipSuccess;
}

extern "C" int mf_scatter_mirror_free(void* host) {
    return hipHostFree(host);
}

// The scratch buffers are owned by a single, serialized Mirror. The device
// reads one compact list from mapped host memory; copy and CRC descriptors
// then reside in HBM. CRC outputs are reduced in HBM, never atomically on DDR.
extern "C" int mf_scatter_mirror(void* mapped, void* scratch, u32 capacity, u32 count,
                                 u32 copy_tiles, u32 crc_tiles, const void* table, hipStream_t stream) {
    if (!mapped || !scratch || !count || count > capacity || capacity > (1u << 20) ||
        !copy_tiles || !crc_tiles || !table || !stream)
        return hipErrorInvalidValue;
    auto* host = static_cast<Job*>(mapped);
    auto* copies = static_cast<Job*>(scratch);
    auto* checks = copies + capacity;
    auto* results = reinterpret_cast<u32*>(checks + capacity);
    auto* published = reinterpret_cast<u32*>(host + 2 * capacity);
    const unsigned int groups = (count + 127) / 128;
    unpack_jobs<<<groups, 128, 0, stream>>>(host, copies, checks, results, count);
    hipError_t rc = hipGetLastError();
    if (rc == hipSuccess) {
        copy_kernel<<<copy_tiles, 256, 0, stream>>>(copies, count);
        rc = hipGetLastError();
    }
    if (rc == hipSuccess) {
        crc_kernel<<<crc_tiles, kLanes, 0, stream>>>(checks, count,
            static_cast<const CrcTables*>(table), results);
        rc = hipGetLastError();
    }
    if (rc == hipSuccess) {
        publish_crc<<<groups, 128, 0, stream>>>(published, results, count);
        rc = hipGetLastError();
    }
    // Drain on every exit after launch so host slots cannot be recycled early.
    const hipError_t done = hipStreamSynchronize(stream);
    return done == hipSuccess ? rc : done;
}

// Separate entry point preserves the checked ABI and permits feature detection.
// Copy descriptors keep the same stride. No CRC descriptor or result is accessed.
extern "C" int mf_scatter_mirror_copy(const void* mapped, void* scratch, u32 capacity,
                                      u32 count, u32 copy_tiles, hipStream_t stream) {
    if (!mapped || !scratch || !count || count > capacity || capacity > (1u << 20) ||
        !copy_tiles || !stream)
        return hipErrorInvalidValue;
    auto* copies = static_cast<Job*>(scratch);
    unpack_jobs<<<(count + 127) / 128, 128, 0, stream>>>(
        static_cast<const Job*>(mapped), copies, nullptr, nullptr, count);
    hipError_t rc = hipGetLastError();
    if (rc == hipSuccess) {
        copy_kernel<<<copy_tiles, 256, 0, stream>>>(copies, count);
        rc = hipGetLastError();
    }
    const hipError_t done = hipStreamSynchronize(stream);
    return done == hipSuccess ? rc : done;
}
