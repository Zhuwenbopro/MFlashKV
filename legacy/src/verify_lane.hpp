#pragma once
// One wave of 64 lanes. A 16-lane subgroup checks all 16 dwords of one
// command. Process up to 64 commands per call. Compare every word, including reserved 0s.
// Caller synchronizes all lanes after the producer system fences and again
// after reducing faults, before ringing the SQ doorbell.
#if defined(__HIPCC__) || defined(__HIP__)
#define MF_INLINE __device__ __forceinline__
#else
#define MF_INLINE inline
#endif
MF_INLINE U lane_diff(const Rings* r, const U* expected, U first, U n, U lane) {
    U diff = 0;
    const U k = lane & 15, first_cmd = lane >> 4;
#pragma unroll 4
    for (U stripe = 0; stripe < (n + 3) / 4; stripe++) {
        U j = first_cmd + 4 * stripe;
        if (j < n) {
            const volatile U* p = r->sq[(first + j) & (D - 1)].dw;
            diff |= p[k] ^ expected[16 * j + k];
        }
    }
    return diff;
}
#undef MF_INLINE
