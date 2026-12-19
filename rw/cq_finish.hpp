#pragma once
// One 64-lane wave handles contiguous windows of up to 64 completions.
// Cached ready words never allow skipping a stale phase. Check SQHD at
// window boundaries as well as within a window. Ring the CQDB once only.
__device__ inline void finish_wave(const Rings* r, U b, U n, L begin, L limit, U* seen, U& fault, Record& x,
                                   L* words, U* db, U qid = 1, Stamps* stamp = nullptr, U* alarm = nullptr) {
    const U lane = threadIdx.x;
    U head = 0, order = 0;
    for (U start = 0; start < n; start += 64) {
        const U count = (n - start < 64 ? n - start : 64), j = start + lane;
        const L full = ~L(0) >> (64 - count);
        U done = 0, advance = 0;
        L word = 0;
        bool have = false;
        while (done < count) {
            if (lane < count && !have) {
                word = load_cqe(&r->cq[(b + j) % D].word);
                have = U((word >> 48) & 1) == phase(b + j);
                if (have && stamp && !stamp->seen[j])
                    stamp->seen[j] = wall_clock64();
            }
            const L missing = full & ~L(__ballot(have));
            const U prefix = missing ? U(__builtin_ctzll(missing)) : count;
            const U idx = U((word >> 32) - cid(b)) & 65535u;
            const U h = U(word) & 65535u;
            advance = (h - b) & (D - 1);
            const U previous = __shfl_up(advance, 1, 64);
            U rc = 0;
            if (have) {
                if ((word >> 48) != phase(b + j) || ((word >> 16) & 65535) != qid || h >= D)
                    rc = 5;
                else if (idx >= n)
                    rc = 6;
                else if (advance > n || advance < idx + 1)
                    rc = 7;
            }
            if (!rc && lane >= done && lane < prefix) {
                if (advance < (lane ? previous : head) || (j == n - 1 && advance != n))
                    rc = 7;
                else {
                    const U bit = 1u << (idx & 31);
                    if (atomicOr(seen + (idx >> 5), bit) & bit)
                        rc = 6;
                }
            }
            if (!lane && !rc && wall_clock64() - begin > limit)
                rc = 4;
            if (!lane && !rc && alarm &&
                __hip_atomic_load(alarm, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
                rc = 9;
            const L bad = __ballot(rc != 0);
            if (bad) {
                // One malformed head can also make its successor look
                // regressive. Error codes are enums, not independent bits.
                const U first = U(__builtin_ctzll(bad));
                if (lane == first)
                    fault = rc;
                if (!lane)
                    x.which = start + first;
                if (lane < count)
                    words[j] = word;
                return;
            }
            done = prefix;
            if (missing)
                __builtin_amdgcn_s_sleep(1);
        }
        if (lane < count)
            words[j] = word;
        order += U(__builtin_popcountll(__ballot(lane < count && ((U(word >> 32) - cid(b)) & 65535u) != j)));
        if (start + 64 < n)
            head = __shfl(advance, 63, 64);
    }
    __syncthreads();
    const bool incomplete = lane < (n + 31) / 32 && seen[lane] != expected_mask(n, lane);
    if (__ballot(incomplete)) {
        if (!lane)
            fault = 8;
        return;
    }
    if (!lane) {
        if (stamp)
            stamp->ack1 = wall_clock64();
        bell(db + 3, (b + n) % D);
        if (stamp)
            stamp->ack2 = wall_clock64();
        x.ready = wall_clock64();
        x.retired = n;
        x.order = order;
    }
}
