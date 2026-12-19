#pragma once
#include "common.hpp"
struct Map {
    L dma[N];
};
__host__ __device__ static inline U page(U i) {
    return (i + i / D) % N;
}
__host__ __device__ static inline Cmd make(U i, Map m) {
    const L allowed[N] = RO_LBAS;
    U k = page(i);
    L addr = m.dma[k], lba = allowed[k];
    Cmd c{};
    c.dw[0] = ((RO_TAG + i) << 16) | 2u;
    c.dw[1] = 1;
    c.dw[6] = U(addr);
    c.dw[7] = U(addr >> 32);
    c.dw[10] = U(lba);
    c.dw[11] = U(lba >> 32);
    c.dw[12] = 7;
    return c;
}
__global__ void clear_rings(Rings* q) {
    for (U j = threadIdx.x; j < RO_QD; j += 64) {
        q->sq[j] = Cmd{};
        q->cq[j] = Cqe{};
    }
    __threadfence_system();
    return;
}
__global__ void templates(Rings* r, Map m) {
    if (threadIdx.x < N)
        r->sq[threadIdx.x] = make(threadIdx.x, m);
    __threadfence_system();
    return;
}
// The measured batches have the exact block and slot order of P1 pattern=0.
static inline U parse_policy(const char* arg = nullptr) {
    if (!arg || !strcmp(arg, "--write-policy=Normal"))
        return MF_NORMAL;
    if (!strcmp(arg, "--write-policy=FUA"))
        return MF_FUA;
    if (!strcmp(arg, "--write-policy=BatchFlush"))
        return MF_BATCH_FLUSH;
    if (!strcmp(arg, "--compare"))
        return MF_COMPARE;
    return 0;
}
struct Options {
    U policy = MF_NORMAL;
    bool strict = false;
};
static inline bool parse_options(int count, const char* const* args, Options& out) {
    bool specified = false;
    out = Options{};
    for (int i = 0; i < count; i++) {
        if (!strcmp(args[i], "--strict-verify")) {
            if (out.strict)
                return false;
            out.strict = true;
        } else {
            if (specified || !(out.policy = parse_policy(args[i])))
                return false;
            specified = true;
        }
    }
    return true;
}
static inline U policy_for(U policy, U k, U repeat, U position) {
    return policy == MF_COMPARE ? 2 + (k + repeat / 2 + position) % 2 : policy;
}
struct Plan {
    U first, seq, qd, batches, poison;
    L dma, timeout;
    U qid = 1, write = 0, staged = 0;
    Stamps* clock = nullptr;
    U* gate = nullptr;
};
__host__ __device__ inline bool valid_write(U seq, U n, U queue, U count) {
    if (queue != 2 || count != 1 || seq < 10000 || seq >= 10000 + 11 * PAIRS)
        return false;
    constexpr U sizes[] = {1, 4, 16, 64, 128, 256, 512, 1024};
    const U k = (seq - 10000) % 11;
    return k < 8 && sizes[k] == n;
}
// Half-open word ranges. Never skip queues, guards, or unused data slots.
// Readback, initialization and strict writes pass nullptr to check everything.
template <class Check> static inline void guard_regions(const bool* skip, Check check) {
    U first = 0;
    if (skip)
        for (U j = 0; j < SLOTS; j++)
            if (skip[j]) {
                const U start = START + j * W;
                if (first < start)
                    check(first, start);
                first = start + W;
            }
    check(first, PEER_BYTES / sizeof(U));
    return;
}
// Publish nothing here. CPU and kernel driver check the exact device bytes
// before issue<64> is allowed to ring; issue rechecks all 16 words per SQE.
__global__ void stage_write(Rings* r, Plan p) {
    if (p.qd && p.batches && p.batches <= D / p.qd &&
        (!p.write ||
         (p.write >= MF_FUA && p.write <= MF_BATCH_FLUSH && valid_write(p.seq, p.qd, p.qid, p.batches)))) {
        for (U t = 0; t < p.batches; t++)
            for (U j = threadIdx.x; j < p.qd; j += 64) {
                U i = p.first + t * p.qd + j;
                r->sq[i % D] = fill(i, p.seq + t, j, p.dma, p.write);
            }
        if (p.write == MF_BATCH_FLUSH && !threadIdx.x)
            r->sq[(p.first + p.qd) % D] = flush_cmd(p.first + p.qd);
        __threadfence_system();
    }
    return;
}
static_assert(D == 2048 && sizeof(U) == 4 && sizeof(Cmd) == 16 * sizeof(U));
// Issue complete, checked windows. No live SQE is overwritten: n<=1024,
// D=2048 and each batch begins with the previous batch fully drained.
// For the one-bell control we use the same 64-entry generation windows.
template <U Stride, bool Inject>
__device__ inline void submit_series(Rings* r, U* db, U* expected, U b, U n, U s, L dma, U& fault, Record& x,
                                     U* abortFlag, L begin, L limit, U trial, U qid = 1, U write = 0,
                                     U staged = 0, Stamps* stamp = nullptr) {
    static_assert(Stride == 0 || Stride == 32 || Stride == 64);
    constexpr U capacity = Stride == 32 ? 32 : 64;
    U width = 0;
    const U lane = threadIdx.x;
    U early = 0, nb = 0;
    for (U off = 0; off < n; off += width) {
        width = n - off < capacity ? n - off : capacity;
        const U left = D - ((b + off) % D);
        if (staged && left < width)
            width = left;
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
#pragma unroll
            for (U k = 0; k < 16; k++) {
                expected[16 * lane + k] = c.dw[k];
                if (Inject && trial == 1 + j * 16 + k)
                    c.dw[k] ^= 1u << (trial & 31);
            }
            if (!write && !staged)
                r->sq[pos] = c;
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
        if (lane_diff(r, expected, b + off, width, lane))
            rc = 3;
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
        // Never let one doorbell include both the end and start of the ring.
        // Observe the last pre-wrap completion before publishing slot zero.
        if (staged && left == width && off + width < n) {
            if (!lane) {
                L v = 0;
                do {
                    v = load_cqe(&r->cq[D - 1].word);
                    if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
                        fault = 9;
                        break;
                    }
                    if (wall_clock64() - begin > limit) {
                        fault = 4;
                        break;
                    }
                } while (((v >> 48) & 1) != phase(b + off + width - 1));
                if (!fault && ((v >> 48) != phase(b + off + width - 1) || ((v >> 16) & 65535) != qid ||
                               ((U(v >> 32) - cid(b)) & 65535u) >= off + width || (v & 65535) != 0))
                    fault = 10;
                if (fault)
                    x.which = off + width - 1;
            }
            __syncthreads();
            if (fault)
                return;
        }
    }
    return;
}
// One block of four 64-lane waves per 4 KiB page. Each lane compares
// four coalesced words. A page can pass only if all four wave votes pass.
constexpr U PAGE_WORKERS = 256;
static_assert(W == 4 * PAGE_WORKERS && SLOTS == 1024);
__host__ __device__ inline U payload_diff(const volatile U* src, const U* gold, U tid) {
    U delta = 0;
#pragma unroll
    for (U k = 0; k < 4; k++) {
        U v = tid + PAGE_WORKERS * k;
        delta |= src[v] ^ gold[v];
    }
    return delta;
}
__host__ __device__ inline U mark(U first, U j, bool post) {
    return (post ? 0xc0000000u : 0x80000000u) | (first << 10) | j;
}
__host__ __device__ inline bool active_write(const Plan& p) {
    return (p.write >= MF_FUA && p.write <= MF_BATCH_FLUSH) && p.staged && !p.poison && p.clock && p.gate &&
           p.first < (1u << 20) && p.first % D + p.qd <= D && valid_write(p.seq, p.qd, p.qid, p.batches);
}
__device__ inline bool missing_page(const Plan& p, const U* results, bool post, U lane) {
    U diff = 0;
    for (U j = lane; j < p.qd; j += 64)
        diff |= results[(post ? SLOTS : 0) + j] ^ mark(p.first, j, post);
    return __ballot(diff != 0) != 0;
}
__global__ void begin_checked(const Plan* plan, Record* out, U* abortFlag) {
    if (threadIdx.x)
        return;
    const Plan p = *plan;
    if (!active_write(p)) {
        out->rc = 1;
        return;
    }
    const L wait = wall_clock64();
    __hip_atomic_store(p.gate, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (!__hip_atomic_load(p.gate + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
        if (wall_clock64() - wait > p.timeout) {
            out->rc = 12;
            break;
        }
    }
    p.clock->anchor = wall_clock64();
    __hip_atomic_store(p.gate + 2, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
        out->rc = 9;
    out->begin = wall_clock64();
}
template <bool Post>
__global__ void compare_pages(const volatile U* dst, const U* ref, const Plan* plan, const Record* out,
                              U* results) {
    const Plan p = *plan;
    const U j = blockIdx.x, t = threadIdx.x;
    if (!active_write(p) || gridDim.x != p.qd || blockDim.x != PAGE_WORKERS || j >= p.qd || out->rc ||
        !out->begin || (Post && out->retired != p.qd))
        return;
    __shared__ U passed[4];
    U delta = payload_diff(dst + START + slot(p.seq, j) * W, ref + blockno(p.seq, j) * W, t);
    const L bad = __ballot(delta != 0);
    if (!(t % 64))
        passed[t / 64] = bad == 0;
    __syncthreads();
    if (!t) {
        const bool ok = passed[0] && passed[1] && passed[2] && passed[3];
        results[(Post ? SLOTS : 0) + j] = ok ? mark(p.first, j, Post) : 0;
    }
}
__global__ void finish_checked(const Plan* plan, Record* out, const U* results, U* abortFlag) {
    const Plan p = *plan;
    const U lane = threadIdx.x;
    if (!active_write(p) || out->rc)
        return;
    const bool bad = missing_page(p, results, true, lane);
    if (!lane) {
        if (bad || out->retired != p.qd || !p.clock->checkstart)
            out->rc = 16;
        else if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
            out->rc = 9;
        out->checked = wall_clock64();
        if (out->checked - out->begin > p.timeout)
            out->rc = 4;
    }
}
enum class Path { Read, Write, Strict };
template <U Stride, Path Mode = Path::Read>
__global__ void issue(Rings* r, U* db, volatile U* dst, const U* ref, const Plan* plan, Record* out, L* words,
                      U* abortFlag, const U* results = nullptr) {
    constexpr bool Multi = Mode == Path::Strict;
    const U lane = threadIdx.x;
    const Plan p = *plan;
    const U n = p.qd;
    __shared__ U fault;
    __shared__ U expected[64 * 16];
    __shared__ U cq_seen[32];
    __shared__ L begin;
    if (!lane)
        fault = 0;
    __syncthreads();
    if ((p.qid != 1 && p.qid != 2) || blockDim.x != 64 || (!n || n > SLOTS || (n & (n - 1))) ||
        p.batches > MAX / n || !p.batches || (p.staged && p.batches > D / n) ||
        (p.write &&
         (p.write < MF_FUA || p.write > MF_BATCH_FLUSH || (p.write == MF_BATCH_FLUSH && !p.clock) ||
          p.poison || !valid_write(p.seq, n, p.qid, p.batches))) ||
        p.dma % 4096 || p.dma < MF_BAR_START || p.dma > MF_BAR_END - SLOTS * P) {
        if (!lane)
            out[0].rc = 1;
        return;
    }
    // A read graph must never publish a write or vice versa. Both write paths
    // require a staged, bounded plan. Only Strict consumes page vote buffers.
    if ((Mode == Path::Read ? p.write != 0 : !active_write(p))) {
        if (!lane)
            out->rc = 1;
        return;
    }
    // Graph node boundaries provide global synchronization across pages.
    // Only this 64-lane node can access the NVMe doorbells.
    if (Multi && (!results || out->rc || !out->begin)) {
        if (!lane)
            __hip_atomic_store(abortFlag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        return;
    }
    // Align the device wall counter to a host CLOCK_MONOTONIC_RAW bracket.
    if (!Multi && p.clock) {
        if (!lane) {
            const L wait = wall_clock64();
            __hip_atomic_store(p.gate, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (!__hip_atomic_load(p.gate + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
                if (wall_clock64() - wait > p.timeout) {
                    fault = 12;
                    break;
                }
            }
            p.clock->anchor = wall_clock64();
            __hip_atomic_store(p.gate + 2, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        if (fault) {
            if (!lane)
                out[0].rc = fault;
            return;
        }
    }
    for (U t = 0; t < p.batches; t++) {
        Record& x = out[t];
        const U s = p.seq + t, b = p.first + t * n;
        if (Mode == Path::Read && p.poison) {
            for (U j = 0; j < n; j++)
                for (U v = lane; v < W; v += 64)
                    dst[START + slot(s, j) * W + v] = ~ref[blockno(s, j) * W + v];
            __threadfence_system();
        }
        __syncthreads();
        if (!lane) {
            if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
                fault = 9;
            begin = Multi ? x.begin : wall_clock64();
            x.begin = begin;
        }
        if (lane < 32)
            cq_seen[lane] = 0;
        __syncthreads();
        if (Multi) {
            const bool missing = missing_page(p, results, false, lane);
            if (!lane) {
                p.clock->preend = wall_clock64();
                if (missing) {
                    fault = 32;
                    __hip_atomic_store(abortFlag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            __threadfence_system();
        } else if (p.write) {
            // Keep the system fence for staged SQEs and payload visibility.
            __threadfence_system();
        }
        __syncthreads();
        if (!fault)
            submit_series<Stride, false>(r, db, expected, b, n, s, p.dma, fault, x, abortFlag, begin,
                                         p.timeout, 0, p.qid, p.write, p.staged, p.clock);
        __syncthreads();
        if (!fault)
            finish_wave(r, b, n, begin, p.timeout, cq_seen, fault, x, words + t * n, db + 2 * (p.qid - 1),
                        p.qid, p.clock, abortFlag);
        __syncthreads();
        if (p.write == MF_BATCH_FLUSH && !lane && !fault) {
            const U i = b + n, pos = i % D, tail = (i + 1) % D;
            auto& st = *p.clock;
            if (!valid_flush(r->sq[pos].dw, i) || ((load_cqe(&r->cq[pos].word) >> 48) & 1) == phase(i))
                fault = 13;
            else if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
                fault = 9;
            else if (wall_clock64() - begin > p.timeout)
                fault = 4;
            else {
                st.fb = wall_clock64();
                bell(db + 2 * p.qid, tail);
                st.fa = wall_clock64();
                for (;;) {
                    L v = load_cqe(&r->cq[pos].word);
                    L when = wall_clock64();
                    if (when - begin > p.timeout) {
                        fault = 4;
                        break;
                    }
                    if (__hip_atomic_load(abortFlag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
                        fault = 9;
                        break;
                    }
                    if (((v >> 48) & 1) == phase(i)) {
                        st.fs = when;
                        st.fw = v;
                        if (v != flush_completion(i)) {
                            fault = 14;
                            break;
                        }
                        st.fack1 = wall_clock64();
                        bell(db + 2 * p.qid + 1, tail);
                        st.fack2 = wall_clock64();
                        break;
                    }
                }
            }
        }
        __syncthreads();
        // The strict postcheck begins only after the last required CQ ACK.
        if (Multi && !lane && !fault)
            p.clock->checkstart = wall_clock64();
        __syncthreads();
        if (Mode == Path::Read && !fault) {
            __threadfence_system();
            for (U j = 0; j < n; j++)
                for (U v = lane; v < W; v += 64)
                    if (dst[START + slot(s, j) * W + v] != ref[blockno(s, j) * W + v])
                        atomicOr(&fault, 16u);
        }
        __syncthreads();
        if (!lane) {
            x.rc = fault;
            if (!Multi)
                x.checked = wall_clock64();
            if (Mode != Path::Read && fault)
                __hip_atomic_store(abortFlag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        if (fault)
            return;
    }
}
// Inject a single DW error at successive positions. The fake register
// block resides outside all tested SQ positions, never in the BAR.
// The last successful SQDB MUST equal the end of the previous good
// segment. No segment containing the poisoned word may be exposed.
template <U Stride> __device__ inline void negative(Rings* dummy, U* result, U n, U start) {
    __shared__ U expected[64 * 16];
    __shared__ U fault;
    const U lane = threadIdx.x, idx = blockIdx.x, trial = start + idx, first = D - n / 2;
    Rings* r = dummy + idx;
    U* fake = r->sq[D / 2].dw;
    if (!lane) {
        fault = 0;
        fake[0] = 0;
        fake[2] = first % D;
        fake[3] = first % D;
    }
    for (U j = lane; j < n; j += 64)
        r->cq[(first + j) % D].word = L(1 ^ phase(first + j)) << 48;
    __threadfence_system();
    __syncthreads();
    Record x{};
    submit_series<Stride, true>(r, fake, expected, first, n, 19, (MF_BAR_START + PEER_SKIP), fault, x, fake,
                                wall_clock64(), ~L(0), trial);
    __syncthreads();
    if (!lane) {
        const U step = Stride ? Stride : n;
        const U count = trial ? ((trial - 1) / 16) / step : n / step;
        const bool correct =
            fake[2] == (first + count * step) % D && x.bells == count && fake[3] == first % D;
        result[2 * idx] = correct ? fault : 99;
        result[2 * idx + 1] = U(fake[2] == (first + n) % D);
    }
    return;
}
__global__ void verifier_cases(Rings* dummy, U* result, U n, U start) {
    negative<0>(dummy, result, n, start);
    return;
}
