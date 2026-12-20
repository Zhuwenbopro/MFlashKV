#pragma once
#include <stdint.h>
// Deterministic shuffle. The two 1 GiB permutations are independent.
// Neither has adjacent entries one 4 KiB page apart, in either direction.
#define RP_LBA_SEED 20261221u
#define RP_DST_SEED 19330818u
static inline void rp_order(uint32_t* order, uint32_t count, uint32_t seed) {
    for (uint32_t i = 0; i < count; ++i)
        order[i] = i;
    for (uint32_t i = count; i > 1; --i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        const uint32_t j = (uint32_t)(((uint64_t)seed * i) >> 32);
        const uint32_t tmp = order[i - 1];
        order[i - 1] = order[j];
        order[j] = tmp;
    }
    return;
}
