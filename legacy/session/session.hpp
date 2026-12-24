#pragma once
#include "queue.hpp"
// Simulation capabilities are by-value kernel arguments. The only memory
// operand is a private simulation arena. There is no PCI/MMIO path here.
constexpr U MaxRounds = 32, K = 8, MaxBatches = K * MaxRounds, MaxWrites = 64160;
constexpr U Guard = 1024 * W;
#ifdef MF_HOST_WAVE
constexpr L Limit = 5000000000ull;
#else
constexpr L Limit = 12500000ull; // 500 ms at the checked 25 MHz device clock
#endif
struct Grant {
    L base = RW_LBA0, end = END_LBA, token = TOKEN_BASE;
    U qid = 2, ns = 1, depth = D, rounds = 1, policy = MF_NORMAL;
    U budget = 2005, readback = 1, strict = 0;
};
__host__ __device__ inline bool allowed(const Grant& g) {
    return g.base == RW_LBA0 && g.end == END_LBA && g.token == TOKEN_BASE && g.qid == 2 && g.ns == 1 &&
           g.depth == 2048 && g.rounds && g.rounds <= MaxRounds && g.policy >= MF_FUA &&
           g.policy <= MF_BATCH_FLUSH && g.readback <= 1 && g.strict <= 1 && g.budget == 2005 * g.rounds &&
           g.budget <= MaxWrites;
}
__host__ __device__ inline U count_of(U i) {
    constexpr U counts[] = {1, 4, 16, 64, 128, 256, 512, 1024};
    return counts[i % K];
}
__host__ __device__ inline U seq_of(U i) {
    return 10000 + 11 * (i / K) + i % K;
}
__host__ __device__ inline U pattern(U page, U gen, U k) {
    if (!gen)
        return 0;
    const U seed = RW_SALT ^ (gen * 0x9e3779b9u) ^ (page * 0x85ebca6bu);
    return k == 0   ? RW_SALT
           : k == 1 ? page
           : k == 2 ? gen
           : k == 3 ? seed
                    : (seed + k * 0x27d4eb2du) ^ (k * 0x632be59bu);
}
struct Sample {
    L begin, end, read_begin, read_end;
    U qd, first, gen, write_bells;
};
struct Stats {
    U state, rc, where, batches, write_ops, read_ops, pad_ops, flushes, sq, cq, verified, strict_votes,
        checks;
    U consumed, written, read, flushed, sim_error;
    Sample samples[MaxBatches];
};
struct Arena {
    Stats st;
    U db[6], ticket, proof[4], version[WINDOW];
    Rings ring;
    L words[SLOTS];
    U before[W], data[SLOTS * W], after[W];
    U media[2 * Guard + WINDOW * W];
};
__device__ inline U get(const U* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline void put(U* p, U x) {
    __hip_atomic_store(p, x, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    return;
}
__device__ inline void pause_poll() {
    __builtin_amdgcn_s_sleep(1);
    return;
}
__device__ inline bool expired(L start) {
    return wall_clock64() - start > Limit;
}
__device__ inline void poll_error(U* stop, U& rc, L start) {
    if (get(stop))
        rc = 9;
    else if (expired(start))
        rc = 4;
    return;
}
// Workers compare independently generated words. Ticket 2*i+1 is pre-write;
// 2*i+2 is post-ACK (including Flush). A stale proof cannot pass.
__device__ inline void request_proof(Arena* a, U* stop, U ticket, U& fault) {
    if (threadIdx.x == 0 && !fault) {
        L start = wall_clock64();
        put(&a->ticket, ticket);
        for (U k = 0; k < 4 && !fault; k++) {
            while (!fault) {
                U result = get(&a->proof[k]);
                if (result == ticket)
                    break;
                if (result == (ticket | 0x80000000u)) {
                    fault = 16;
                    break;
                }
                poll_error(stop, fault, start);
                pause_poll();
            }
        }
        if (!fault)
            a->st.strict_votes += 4;
    }
    __syncthreads();
    return;
}
// Publish a single stop decision to the entire wave. No lane may be
// recording the next error while another still selects the previous branch.
__device__ inline bool stopped(const U& fault) {
    __syncthreads();
    const bool failed = fault != 0;
    __syncthreads();
    return failed;
}
// One-shot gate. Re-entry, even after an abort, cannot publish a command.
template <bool Readback> __device__ void owner(Arena* a, Grant g, U* stop) {
    const U lane = threadIdx.x;
    __shared__ U fault, seen[32], expected[Readback ? 1024 : 1];
    __shared__ L start;
    __shared__ Record x;
    Stats& z = a->st;
    if (!lane) {
        fault = 0;
        if (atomicCAS(&z.state, 0u, 1u) != 0)
            fault = 21;
        else if (!allowed(g) || g.readback != U(Readback) || blockDim.x != 64 || z.batches ||
                 get(a->db + 4) || get(a->db + 5))
            fault = 22;
        else if (get(stop))
            fault = 9;
    }
    __syncthreads();
    U b = 0;
    // Keep b local to each lane. Only lane 0 writes the public counters.
    for (U i = 0; i < g.rounds * K && !stopped(fault); i++) {
        const U n = count_of(i), seq = seq_of(i), gen = 40000 + i;
        auto& sample = z.samples[i];
        if (!lane) {
            z.where = i;
            if (n > SLOTS || z.write_ops > g.budget - n || z.batches != i)
                fault = 23;
        }
        __syncthreads();
        for (U pass = 0; pass < 2 && !stopped(fault); pass++) {
            // Optional alignment reads are bounded and outside write timing.
            for (U align = 1;; align = 0) {
                if (align && b % D + n <= D)
                    continue;
                const U len = align ? D - b % D : n;
                const U op = (align || pass) ? 0u : g.policy;
                const bool flush = op == MF_BATCH_FLUSH;
                if (!lane) {
                    x = Record{};
                    if (!len || len > SLOTS || b % D + len > D || b >= (1u << 20))
                        fault = 23;
                    if (get(stop))
                        fault = 9;
                }
                for (U k = lane; k < 32; k += 64)
                    seen[k] = 0;
                __syncthreads();
                if (stopped(fault))
                    break;
                // Write source construction and read poisoning are not timed.
                for (U j = 0; j < len; j++) {
                    U page = blockno(seq, j), base = W * slot(seq, j);
                    for (U k = lane; k < W; k += 64)
                        a->data[base + k] = op ? pattern(page, gen, k) : ~pattern(page, a->version[page], k);
                }
                __threadfence_system();
                __syncthreads();
                if (!lane) {
                    start = wall_clock64();
                    if (op) {
                        sample.begin = start;
                        sample.qd = n;
                        sample.first = b;
                        sample.gen = gen;
                    } else if (!align)
                        sample.read_begin = start;
                }
                __syncthreads();
                if (op && g.strict)
                    request_proof(a, stop, 2 * i + 1, fault);
                if (stopped(fault))
                    break;
                submit_series<Readback>(&a->ring, a->db, expected, b, len, seq, g.token, fault, x, stop,
                                        start, Limit, g.qid, op, nullptr);
                __syncthreads();
                if (!stopped(fault))
                    finish_wave(&a->ring, b, len, start, Limit, seen, fault, x, a->words, a->db + 2, 2,
                                nullptr, stop);
                __syncthreads();
                if (!lane && !fault) {
                    if (x.retired != len || x.bells != (len + 63) / 64)
                        fault = 24;
                    z.sq += x.bells;
                    z.cq++;
                    if (Readback)
                        z.checks += len;
                    if (op)
                        sample.write_bells = x.bells;
                }
                __syncthreads();
                if (!lane && flush && !fault) {
                    const U t = b + len, pos = t % D, tail = (t + 1) % D;
                    auto cmd = flush_cmd(t);
                    if (!valid_flush(cmd.dw, t) || ((load_cqe(&a->ring.cq[pos].word) >> 48) & 1) == phase(t))
                        fault = 13;
                    if (!fault) {
                        a->ring.sq[pos] = cmd;
                        __threadfence_system();
                        if constexpr (Readback) {
                            if (!valid_flush(a->ring.sq[pos].dw, t))
                                fault = 13;
                            z.checks++;
                        }
                    }
                    if (!fault)
                        poll_error(stop, fault, start);
                    if (!fault) {
                        bell(a->db + 4, tail);
                        z.sq++;
                        while (!fault) {
                            L v = load_cqe(&a->ring.cq[pos].word);
                            poll_error(stop, fault, start);
                            if (!fault && ((v >> 48) & 1) == phase(t)) {
                                if (v != flush_completion(t)) {
                                    fault = 14;
                                    break;
                                }
                                bell(a->db + 5, tail);
                                z.cq++;
                                z.flushes++;
                                break;
                            }
                            pause_poll();
                        }
                    }
                }
                __syncthreads();
                if (stopped(fault))
                    break;
                if (op && g.strict)
                    request_proof(a, stop, 2 * i + 2, fault);
                if (stopped(fault))
                    break;
                if (!lane) {
                    poll_error(stop, fault, start);
                    if (op) {
                        sample.end = wall_clock64();
                        z.write_ops += len;
                    }
                }
                __syncthreads();
                if (stopped(fault))
                    break;
                if (op) {
                    for (U j = lane; j < len; j += 64)
                        a->version[blockno(seq, j)] = gen;
                } else {
                    U delta = 0;
                    for (U j = 0; j < len; j++) {
                        U page = blockno(seq, j), base = W * slot(seq, j);
                        U ver = align ? a->version[page] : gen;
                        for (U k = lane; k < W; k += 64)
                            delta |= a->data[base + k] ^ pattern(page, ver, k);
                    }
                    const L bad = __ballot(delta != 0);
                    if (!lane) {
                        if (bad)
                            fault = 17;
                        else if (align)
                            z.pad_ops += len;
                        else {
                            sample.read_end = wall_clock64();
                            z.read_ops += len;
                            z.verified += len;
                            z.batches++;
                        }
                    }
                }
                __syncthreads();
                b += len + U(flush);
                if (stopped(fault) || !align)
                    break;
            }
        }
    }
    __syncthreads();
    if (!lane) {
        if (!fault &&
            (get(stop) || z.write_ops != g.budget || z.read_ops != g.budget || z.batches != g.rounds * K ||
             z.flushes != (g.policy == MF_BATCH_FLUSH ? z.batches : 0u) || z.checks != (Readback ? b : 0u) ||
             z.strict_votes != (g.strict ? z.batches * 8 : 0u)))
            fault = 25;
        if (fault) {
            z.rc = fault;
            put(stop, 1);
        }
        put(&z.state, fault ? 3u : 2u);
    }
    return;
}

// Mock controller only. Bounds checks here protect the simulator; they cannot
// protect a physical disk if a published SQE were corrupted in memory.
#ifdef MF_HOST_WAVE
constexpr U Workers = 1;
static int inject = 0;
__device__ inline void peer_sync() {}
#else
constexpr U Workers = 64;
__device__ inline void peer_sync() {
    __syncthreads();
    return;
}
#endif
__device__ void proof_worker(Arena* a, Grant g, U* stop, U group) {
    const U lane = threadIdx.x;
    __shared__ U ticket;
#ifdef MF_HOST_WAVE
    // CPU uses one worker thread per group, with a private ticket.
    U local = 0;
    U& tag = local;
    (void)ticket;
#else
    U& tag = ticket;
#endif
    for (U work = 1; work <= g.rounds * K * 2; work++) {
        if (!lane) {
            L start = wall_clock64();
            tag = 0;
            while (!get(stop)) {
                if (get(&a->ticket) == work) {
                    tag = work;
                    break;
                }
                if (expired(start)) {
                    put(stop, 1);
                    break;
                }
                pause_poll();
            }
        }
        peer_sync();
        if (!tag)
            return;
        const U i = (work - 1) / 2, s = seq_of(i);
        U diff = 0;
        for (U j = 0; j < count_of(i); j++) {
            const U page = blockno(s, j), base = W * slot(s, j);
            for (U k = group * 256 + lane; k < (group + 1) * 256; k += Workers)
                diff |= a->data[base + k] ^ pattern(page, 40000 + i, k);
        }
#ifdef MF_HOST_WAVE
        const bool bad = diff != 0;
#else
        const bool bad = __ballot(diff != 0) != 0;
#endif
        if (!lane)
            put(&a->proof[group], work | (bad ? 0x80000000u : 0u));
        peer_sync();
    }
    return;
}
__host__ __device__ inline bool decode(const Cmd& c, U b, const Grant& g, U& opcode, U& page, U& dest) {
    opcode = c.dw[0] & 65535;
    if ((c.dw[0] >> 16) != ((b + 0x4100) & 65535) || c.dw[1] != 1)
        return false;
    if (!opcode)
        return g.policy == MF_BATCH_FLUSH && valid_flush(c.dw, b);
    const L addr = c.dw[6] | (L(c.dw[7]) << 32), lba = c.dw[10] | (L(c.dw[11]) << 32);
    if ((opcode != 1 && opcode != 2) ||
        (c.dw[2] | c.dw[3] | c.dw[4] | c.dw[5] | c.dw[8] | c.dw[9] | c.dw[13] | c.dw[14] | c.dw[15]) ||
        c.dw[12] != (opcode == 1 && g.policy == MF_FUA ? 0x40000007u : 7u) || lba < RW_LBA0 ||
        lba > END_LBA - 8 || lba % 8 || addr < TOKEN_BASE || addr > TOKEN_BASE + (SLOTS - 1) * 4096ull ||
        addr % 4096)
        return false;
    page = U((lba - RW_LBA0) / 8);
    dest = U((addr - TOKEN_BASE) / 4096);
    return true;
}
__device__ void controller(Arena* a, Grant g, U* stop) {
    const U lane = threadIdx.x;
    __shared__ U tail;
    __shared__ U page, slot_id, op;
    U b = 0;
    for (;;) {
        if (!lane) {
            L start = wall_clock64();
            tail = D;
            for (;;) {
                if (get(stop) || get(&a->st.state) >= 2)
                    break;
                const U t = get(a->db + 4);
                if (t != b % D) {
                    tail = t;
                    break;
                }
                if (expired(start)) {
                    a->st.sim_error = 40;
                    put(stop, 1);
                    break;
                }
                pause_poll();
            }
        }
        peer_sync();
        if (tail == D)
            return;
        const U avail = (tail - b) & (D - 1);
        for (U j = 0; j < avail; j++) {
            if (!lane) {
                const auto cmd = a->ring.sq[b % D];
                if (!decode(cmd, b, g, op, page, slot_id) || (op == 1 && a->st.written >= g.budget)) {
                    a->st.sim_error = 41;
                    put(stop, 1);
                    op = 3;
                }
            }
            peer_sync();
            if (op == 3)
                return;
            if (op) {
                auto* disk = a->media + Guard + W * page;
                auto* buf = a->data + W * slot_id;
                for (U k = lane; k < W; k += Workers) {
                    if (op == 1)
                        disk[k] = buf[k];
                    else
                        buf[k] = disk[k];
                }
                __threadfence_system();
            }
            peer_sync();
            if (!lane) {
                if (op == 1)
                    a->st.written++;
                else if (op == 2)
                    a->st.read++;
                else
                    a->st.flushed++;
                a->st.consumed++;
                L value = L((b + 1) % D) | (2ull << 16) | (L(cid(b)) << 32) | (L(phase(b)) << 48);
#ifdef MF_HOST_WAVE
                if (inject == 1 && b == 0)
                    value |= 2ull << 48;
                if (inject == 2 && b == 0)
                    value ^= 1ull << 32;
                if (inject == 3 && b == 0)
                    value ^= 1ull << 16;
                if (inject == 4 && op == 2)
                    a->data[W * slot_id + 100] ^= 1;
                if (inject == 5 && !op)
                    value |= 2ull << 48;
                if (inject == 6 && !b)
                    put(stop, 1);
                if (inject == 7 && op == 1)
                    a->data[W * slot_id + 999] ^= 1;
                if (inject == 8 && b == 0)
                    value &= ~65535ull;
#endif
                __hip_atomic_store(&a->ring.cq[b % D].word, value, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            peer_sync();
            b++;
        }
    }
}
#ifndef MF_HOST_WAVE
template <bool Readback> __global__ void session(Arena* a, Grant g, U* stop) {
    if (blockIdx.x == 0)
        owner<Readback>(a, g, stop);
    else if (blockIdx.x == 1)
        controller(a, g, stop);
    else
        proof_worker(a, g, stop, blockIdx.x - 2);
    return;
}
#endif
