#pragma once
#if defined(MF_LAB) || defined(__KERNEL__)
#error "The one-grant session is simulation-only"
#endif
#include "../rw/common.hpp"
// Verify in registers independently of the optional memory readback.
constexpr L TOKEN_BASE = 0x100000000ull; // byte offset tokens for a memory array
__host__ __device__ inline bool authorized(const Cmd& c, U i, U s, U j, U op) {
    const L blk = ((79ull * s + 137 + 613ull * j) % 1024) * 2 + s % 2;
    const L lba = RW_LBA0 + 8 * blk;
    const L a = TOKEN_BASE + 4096ull * ((191ull * j + 7ull * s) % 1024);
    return op <= 3 && c.dw[0] == ((((0x4100u + i) & 65535) << 16) | (op ? 1u : 2u)) && c.dw[1] == 1 &&
           !(c.dw[2] | c.dw[3] | c.dw[4] | c.dw[5] | c.dw[8] | c.dw[9] | c.dw[13] | c.dw[14] | c.dw[15]) &&
           lba >= RW_LBA0 && lba + 8 <= END_LBA && c.dw[10] == U(lba) && c.dw[11] == U(lba >> 32) &&
           c.dw[6] == U(a) && c.dw[7] == U(a >> 32) && c.dw[12] == (op == MF_FUA ? 0x40000007u : 7u);
}
template <bool Readback>
__device__ inline void submit_series(Rings* r, U* db, U* expected, U b, U n, U s, L dma, U& fault, Record& x,
                                     U* abortFlag, L begin, L limit, U qid, U write, Stamps* stamp) {
    constexpr U Stride = 64;
    static_assert(Stride == 0 || Stride == 32 || Stride == 64);
    constexpr U capacity = Stride == 32 ? 32 : 64;
    U width = 0;
    const U lane = threadIdx.x;
    U early = 0, nb = 0;
    for (U off = 0; off < n; off += width) {
        width = n - off < capacity ? n - off : capacity;
        const U left = D - ((b + off) % D);
        if (left < width) {
            if (!lane)
                fault = 1;
            return;
        }
        const U j = off + lane;
        U rc = 0;
        // Inspect up to a wave of previously submitted completions without
        // waiting or acknowledging any. Never inspect an unposted command
        // as complete. Recheck every CQE in finish_wave, including all
        // cross-segment CID and SQHD invariants, before the only CQ ack.
        L sample = 0;
        const U probe = early + lane;
        if (Stride && probe < off)
            sample = load_cqe(&r->cq[(b + probe) % D].word);
        if (lane < width) {
            const U i = b + j, pos = i % D;
            const L old = load_cqe(&r->cq[pos].word);
            if (((old >> 48) & 1) == phase(i))
                rc = 2;
            Cmd c = fill(i, s, j, dma, write);
            if (!authorized(c, i, s, j, write))
                rc = 11;
            if constexpr (Readback) {
#pragma unroll
                for (U k = 0; k < 16; k++)
                    expected[16 * lane + k] = c.dw[k];
            }
            r->sq[pos] = c;
#ifdef MF_HOST_WAVE
            if (!j && inject_sqe)
                r->sq[pos].dw[10] ^= 1u << 21;
#endif
            __threadfence_system();
        }
        if (Stride && off) {
            const bool visible = probe < off && ((sample >> 48) & 1) == phase(b + probe);
            const L missing = ~L(__ballot(visible));
            early += missing ? U(__builtin_ctzll(missing)) : 64u;
            if (visible) {
                if (stamp && !stamp->seen[probe])
                    stamp->seen[probe] = wall_clock64();
                const U h = U(sample) & 65535u, dist = (h - b) & (D - 1);
                const U idx = (U(sample >> 32) - cid(b)) & 65535u;
                if ((sample >> 48) != phase(b + probe) || ((sample >> 16) & 65535) != qid || h >= D)
                    rc = 5;
                else if (idx >= off)
                    rc = 6;
                else if (dist > off || dist < idx + 1)
                    rc = 7;
            }
        }
        __syncthreads();
        if constexpr (Readback) {
            if (lane_diff(r, expected, b + off, width, lane))
                rc = 3;
        }
        const bool ring = Stride || off + width == n;
        if (!lane && ring) {
            if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
                rc = 9;
            else if (wall_clock64() - begin > limit)
                rc = 4;
        }
        const L bad = __ballot(rc != 0);
        if (bad) {
            const U first = U(__builtin_ctzll(bad));
            if (lane == first) {
                fault = rc;
                x.which = (rc >= 5 && rc <= 7) ? probe : off + (lane >> 4);
            }
            return;
        }
        if (!lane && ring) {
            if (stamp)
                stamp->before[nb] = wall_clock64();
            bell(db + 2 * qid, (b + off + width) % D);
            if (stamp)
                stamp->after[nb] = wall_clock64();
            ++nb;
            if (nb == 1 || off + width == n) {
                const L now = wall_clock64();
                if (nb == 1)
                    x.first_db = now;
                if (off + width == n) {
                    x.posted = now;
                    x.early = early;
                }
            }
            x.bells = nb;
        }
        __syncthreads();
    }
    return;
}
