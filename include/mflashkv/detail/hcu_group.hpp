#pragma once
// Block collectives only. A logical copy group is 32 lanes even on wave64.
#if defined(__HIP__)
#define HCU_INLINE __device__ inline
#else
#define HCU_INLINE inline
#endif
namespace mflashkv::hcu::detail {
struct Scratch {
    uint32_t seen[(kDepth + 31) / 32];
#if HCU_DIRECT
    union {
        uint32_t targets[(MFH_BLOCKS + 31) / 32];
#if MFH_READ_1G && !HCU_SQE_CHECK && defined(__HIP__)
        // Read wait and write reservation never run in the same CTA.
        struct {
            uint32_t active[kDepth], tag[kDepth], ready[kDepth];
            uint32_t invalid, stop_refill;
        } window;
#endif
    };
    uint64_t completion[kDepth];
#endif
    uint32_t flag, prefix;
};

struct Group {
    uint32_t rank, size;
    Scratch* scratch;
#if !defined(__HIP__)
    void* barrier = nullptr;
    void (*arrive)(void*) = nullptr;
#endif
    HCU_INLINE void sync() const {
#if defined(__HIP__)
        __syncthreads();
#else
        if (arrive)
            arrive(barrier);
#endif
        return;
    }

    HCU_INLINE static uint32_t mark(uint32_t* p, uint32_t bits) {
#if defined(__HIP__)
        return atomicOr(p, bits);
#else
        return __atomic_fetch_or(p, bits, __ATOMIC_RELAXED);
#endif
    }

    HCU_INLINE bool any(bool bad) const {
        if (!rank)
            scratch->flag = 0;
        sync();
        if (bad)
            mark(&scratch->flag, 1);
        sync();
        const bool result = scratch->flag != 0;
        sync();
        return result;
    }

    HCU_INLINE void minimize(uint32_t value) const {
#if defined(__HIP__)
        atomicMin(&scratch->prefix, value);
#else
        uint32_t prev = __atomic_load_n(&scratch->prefix, __ATOMIC_RELAXED);
        while (value < prev && !__atomic_compare_exchange_n(
                   &scratch->prefix, &prev, value, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
        return;
    }
};

HCU_INLINE void ring(uint32_t* db, uint32_t value) {
#if defined(__HIP__)
    __threadfence_system();
    __hip_atomic_store(db, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    __atomic_store_n(db, value, __ATOMIC_RELEASE);
#endif
    return;
}

HCU_INLINE uint64_t acquire_cqe(const nvme::Completion& c) {
#if defined(__HIP__)
    return __hip_atomic_load(reinterpret_cast<const uint64_t*>(&c) + 1,
                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif HCU_DIRECT
    return __atomic_load_n(reinterpret_cast<const uint64_t*>(&c) + 1, __ATOMIC_ACQUIRE);
#else
    uint64_t word;
    __builtin_memcpy(&word, &c.sq_head, sizeof(word));
    return word;
#endif
}

HCU_INLINE void copy_page(uint8_t* dst, const uint8_t* src, uint32_t rank, uint32_t lanes) {
    if (((uintptr_t(dst) | uintptr_t(src)) & 7u) == 0) {
        for (uint32_t j = rank; j < kBlockBytes / 8; j += lanes)
            __builtin_memcpy(dst + 8 * j, src + 8 * j, 8);
    } else {
        for (uint32_t j = rank; j < kBlockBytes; j += lanes)
            dst[j] = src[j];
    }
    return;
}
} // namespace mflashkv::hcu::detail
