// C++20 host-only logic test. No driver, controller, HIP runtime or block device.
// Reuse the exact issue and verifier kernel source, substituting CPU threads
// for lanes and atomics for doorbells. No timing conclusions are possible.
#include <set>
#include <atomic>
#include <barrier>
#include <thread>
#include <chrono>
#include <cassert>
#include <array>
#include <cstdint>
#include <functional>
#define MF_HOST_WAVE
#define __host__
#define __device__
#define __global__
#define __shared__ static
// A controlled stale CQ slot. Fill it only after the actual polling path
// has observed a hole twice, excluding the pre-publication phase check.
static std::uint64_t* tracked_hole = nullptr;
static std::uint64_t delayed_word = 0;
static std::atomic<bool> hole_armed{false};
static std::atomic<unsigned> hole_polls{0};
template <class T> static T host_load(const T* p, int order) {
    T v = __atomic_load_n(p, order);
    if (static_cast<const void*>(p) == tracked_hole && hole_armed.load(std::memory_order_acquire)) {
        if (hole_polls.fetch_add(1, std::memory_order_relaxed) == 1) {
            assert((std::uint64_t(v) ^ delayed_word) & (1ull << 48));
            __atomic_store_n(tracked_hole, delayed_word, __ATOMIC_RELEASE);
        }
    }
    return v;
}
#define __hip_atomic_load(p, o, s) host_load(p, o)
static std::function<void(std::uint32_t*, std::uint32_t)> on_bell;
static void host_store(std::uint32_t* p, std::uint32_t v, int order) {
    __atomic_store_n(p, v, order);
    if (on_bell)
        on_bell(p, v);
}
#define __hip_atomic_store(p, v, o, s) host_store(p, v, o)
#define atomicOr(p, v) __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST)
static std::barrier wave_barrier(64);
static std::barrier page_barrier(256);
static thread_local bool page_group = false;
static void __syncthreads() {
    (page_group ? page_barrier : wave_barrier).arrive_and_wait();
}
static void __threadfence_system() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
#define __builtin_amdgcn_s_sleep(n) std::this_thread::yield()
static uint64_t wall_clock64() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
struct Index {
    unsigned x;
};
static thread_local Index threadIdx, blockIdx;
static thread_local Index blockDim{64}, gridDim{1};
// The kernel calls wave intrinsics in converged control flow. The second
// barrier keeps the next vote or shuffle from overwriting a slower reader.
static unsigned long long __ballot(int predicate) {
    static unsigned votes[256];
    votes[threadIdx.x] = predicate != 0;
    __syncthreads();
    unsigned long long mask = 0;
    for (unsigned k = 0; k < 64; k++)
        mask |= static_cast<unsigned long long>(votes[(threadIdx.x & ~63u) + k]) << k;
    __syncthreads();
    return mask;
}
static std::uint32_t __shfl_up(std::uint32_t x, unsigned delta, int width = 64) {
    static std::uint32_t values[64];
    assert(width > 0 && width <= 64 && !(width & (width - 1)));
    const unsigned lane = threadIdx.x;
    values[lane] = x;
    __syncthreads();
    const auto value = values[lane % unsigned(width) >= delta ? lane - delta : lane];
    __syncthreads();
    return value;
}
static std::uint32_t __shfl(std::uint32_t x, unsigned from, int width = 64) {
    static std::uint32_t values[64];
    assert(width == 64 && from < 64);
    values[threadIdx.x] = x;
    __syncthreads();
    const auto value = values[from];
    __syncthreads();
    return value;
}
#include "../rw/io.hpp"
template <class Fn> void wave(Fn fn) {
    std::array<std::thread, 64> lanes;
    for (U k = 0; k < 64; k++)
        lanes[k] = std::thread([=] {
            threadIdx.x = k;
            fn();
        });
    for (auto& t : lanes)
        t.join();
}
static U gold[WINDOW * W];
alignas(4096) static U hbm[PEER_BYTES / 4];
static U test_qid = 1;
static_assert(D == 2048 && sizeof(Rings) == NPAGES * 4096 && SLOTS == 1024);
static Rings dummy[2];
static U status[4];
static void initial_cq(Rings& r, U first) {
    for (U j = 0; j < D; j++) {
        const U i = first + j;
        // Before this batch, each entry still presents its prior phase.
        r.cq[i % D].word = L((i / D) & 1) << 48;
    }
}
enum class Case {
    early,
    partial,
    reverse,
    late_hole,
    stale_first,
    stale_last,
    silent,
    duplicate,
    regression,
    bad_status,
    foreign_queue,
    bad_cid,
    head_oob,
    abort_before,
    stale_before,
    abort_mid,
    early_status,
    future_cid,
    future_head
};
// Inline fake SSD, invoked after each SQDB release. Recording only the last
// SQ tail would miss back-to-back rings. No SQE or payload is consumed until
// its own doorbell has actually been written.
template <unsigned Stride> void exercise(U n, U first, Case kind) {
    static_assert(Stride == 0 || Stride == 32 || Stride == 64);
    const U stride = Stride ? Stride : n;
    assert(n % stride == 0 && n <= SLOTS);
    const bool reordered = kind == Case::early || kind == Case::partial || kind == Case::reverse;
    const bool success = reordered || kind == Case::late_hole;
    const bool timeout = kind == Case::stale_first || kind == Case::stale_last || kind == Case::silent;
    const bool before = kind == Case::abort_before || kind == Case::stale_before;
    const bool mid = kind == Case::abort_mid || kind == Case::early_status || kind == Case::future_head ||
                     kind == Case::future_cid;
    assert(!mid || stride < n);
    const U batches = reordered ? 3u : 1u;
    Plan p{first, 17, n, batches, 1, (MF_BAR_START + PEER_SKIP), timeout ? 150000000ull : 5000000000ull};
    p.qid = test_qid;
    Rings local{};
    Rings& r = test_qid == 1 ? local : *::new (hbm + RING_OFFSET / 4) Rings{};
    initial_cq(r, first);
    U regs[6] = {}, *db = regs + 2 * (test_qid - 1);
    db[2] = db[3] = first % D;
    U abort_flag = kind == Case::abort_before;
    Record result[3]{};
    L words[3 * SLOTS]{}, expected[3 * SLOTS]{};
    U acks = 0, submitted = 0, sqdb = 0, early_cqe = 0;
    if (kind == Case::stale_before)
        r.cq[first % D].word ^= 1ull << 48;
    hole_polls = 0;
    hole_armed = false;
    tracked_hole = nullptr;
    const U hole = kind == Case::stale_first
                       ? 0
                       : (kind == Case::stale_last || kind == Case::bad_status ? n - 1 : n / 2);
    if (kind == Case::late_hole)
        tracked_hole = &r.cq[(first + hole) % D].word;

    on_bell = [&](U* addr, U val) {
        assert(threadIdx.x == 0 && acks < batches && db[0] == 0 && db[1] == 0);
        const U b = first + acks * n, seq = p.seq + acks;
        if (addr == db + 3) {
            assert(success && submitted == n && val == (b + n) % D && db[2] == val);
            if (kind == Case::late_hole)
                assert(hole_polls.load() >= 3);
            acks++;
            submitted = 0;
            return;
        }
        assert(addr == db + 2 && db[3] == b % D && !before && (!mid || !sqdb));
        const U off = submitted, end = off + stride;
        assert(end <= n && val == (b + end) % D);
        submitted = end;
        sqdb++;
        if (kind == Case::abort_mid)
            __atomic_store_n(&abort_flag, 1u, __ATOMIC_RELEASE);
        for (U j = off; j < end; j++) {
            const U block = 2 * ((seq * 79 + 137 + 613 * j) % 1024) + (seq & 1);
            const U page_index = (191 * j + seq * 7) % 1024;
            const L a = p.dma + 4096 * page_index;
            U cmd[16] = {2 | (U((0x4100 + b + j) & 65535) << 16),
                         1,
                         0,
                         0,
                         0,
                         0,
                         U(a),
                         U(a >> 32),
                         0,
                         0,
                         U(RW_LBA0 + 8 * block),
                         U((RW_LBA0 + 8 * block) >> 32),
                         7,
                         0,
                         0,
                         0};
            assert(!memcmp(&r.sq[(b + j) % D], cmd, 64));
            U* dest = hbm + START + page_index * W;
            for (U k = 0; k < W; k++)
                assert(dest[k] == ~gold[block * W + k]);
            memcpy(dest, gold + block * W, P);
        }
        if (kind == Case::silent || kind == Case::abort_mid)
            return;
        const bool immediate = kind == Case::early || kind == Case::partial || mid;
        if (!immediate && end < n)
            return;
        // In early mode reverse each announced group with a correspondingly
        // advancing SQHD. In reverse mode complete all in global reverse order
        // after the final SQDB, including CIDs from different groups.
        const U start = kind == Case::partial && off ? off - stride / 2 : immediate ? off : 0;
        const U limit = kind == Case::partial && end < n ? end - stride / 2 : end;
        for (U j = start; j < limit; j++) {
            U head = (b + end) % D, qid = test_qid, status_word = 1 ^ (((b + j) / D) & 1);
            const U index = kind == Case::partial ? (j / stride + 1) * stride - 1 - j % stride
                            : reordered           ? (start + end - 1 - j)
                                                  : j;
            U id = (0x4100 + b + index) & 65535;
            if (mid && j == 0) {
                if (kind == Case::early_status)
                    status_word |= 2;
                if (kind == Case::future_cid)
                    id = (0x4100 + b + end) & 65535;
                if (kind == Case::future_head)
                    head = (b + end + 1) % D;
            }
            if (j == hole) {
                if (timeout)
                    continue;
                if (kind == Case::duplicate)
                    id = (0x4100 + b) & 65535;
                if (kind == Case::regression)
                    head = (b + n - 1) % D;
                if (kind == Case::bad_status)
                    status_word |= 2;
                if (kind == Case::foreign_queue)
                    qid = 3 - test_qid;
                if (kind == Case::bad_cid)
                    id = (0x4100 + b + n) & 65535;
                if (kind == Case::head_oob)
                    head += D;
            }
            const L v = L(head) | (L(qid) << 16) | (L(id) << 32) | (L(status_word) << 48);
            expected[acks * n + j] = v;
            if (j == hole && kind == Case::late_hole) {
                delayed_word = v;
                continue;
            }
            __atomic_store_n(&r.cq[(b + j) % D].word, v, __ATOMIC_RELEASE);
            if (end < n)
                early_cqe++;
        }
        if (kind == Case::late_hole)
            hole_armed.store(true, std::memory_order_release);
    };
    wave([&] { issue<Stride>(&r, regs, hbm, gold, &p, result, words, &abort_flag); });
    assert(!regs[0] && !regs[1] && !regs[2 * (3 - test_qid)] && !regs[2 * (3 - test_qid) + 1]);
    on_bell = nullptr;
    tracked_hole = nullptr;
    hole_armed = false;
    if (success) {
        assert(acks == batches && !submitted && sqdb == batches * (n / stride));
        assert(db[2] == (first + n * batches) % D && db[2] == db[3]);
        const U early = kind == Case::early     ? n - stride
                        : kind == Case::partial ? n - stride - stride / 2
                                                : 0;
        assert(early_cqe == early * batches);
        for (U t = 0; t < batches; t++) {
            const Record& x = result[t];
            assert(!x.rc && x.retired == n && x.order == (reordered ? n : 0u) && x.bells == n / stride);
            assert(x.early == early);
            assert(x.begin <= x.first_db && x.first_db <= x.posted && x.posted <= x.ready &&
                   x.ready <= x.checked);
            if (stride < n)
                assert(x.first_db < x.posted);
        }
        assert(!memcmp(words, expected, batches * n * sizeof(L)));
    } else {
        const U expected_sq = before ? 0 : mid ? 1 : n / stride;
        const U rc = (kind == Case::abort_before || kind == Case::abort_mid)                          ? 9
                     : kind == Case::stale_before                                                     ? 2
                     : timeout                                                                        ? 4
                     : (kind == Case::regression || kind == Case::future_head)                        ? 7
                     : (kind == Case::bad_cid || kind == Case::duplicate || kind == Case::future_cid) ? 6
                                                                                                      : 5;
        if (result[0].rc != rc)
            fprintf(stderr, "QD=%u stride=%u case=%u rc=%u expected=%u\n", n, Stride, U(kind), result[0].rc,
                    rc);
        assert(result[0].rc == rc && !result[0].retired);
        assert(sqdb == expected_sq && db[2] == (first + expected_sq * stride) % D);
        assert(!acks && db[3] == first % D);
    }
}
template <unsigned Stride> void suite(U n) {
    const U stride = Stride ? Stride : n;
    const U first = 2 * D - n / 2 - 1;
    // Unaligned positions put phase and CID flips *within* a group.
    for (U origin : {first, 0xbf00u - n / 2 - 1}) {
        exercise<Stride>(n, origin, Case::early);
        exercise<Stride>(n, origin, Case::reverse);
    }
    for (auto kind : {Case::late_hole, Case::stale_first, Case::stale_last, Case::silent, Case::duplicate,
                      Case::regression, Case::bad_status, Case::foreign_queue, Case::bad_cid, Case::head_oob,
                      Case::abort_before, Case::stale_before})
        exercise<Stride>(n, first, kind);
    if constexpr (Stride != 0) {
        exercise<Stride>(n, first, Case::partial);
        for (auto kind : {Case::abort_mid, Case::early_status, Case::future_cid, Case::future_head})
            exercise<Stride>(n, first, kind);
        printf("QD=%u stride=%u partial_prefix=PASS abort_after_SQDB1=PASS bad_early_status=PASS "
               "future_CID=PASS future_SQHD=PASS later_SQDB=0 CQDB=0\n",
               n, Stride);
    }
    printf("QD=%u stride=%u SQDB_per_batch=%u CQDB_per_batch=1 "
           "early_CQE_per_batch=%u ring_wrap=1 CID_wrap=1 reverse=1 delayed_hole=1 "
           "CQ_faults=9 preflight_faults=2 false_acks=0 PASS\n",
           n, Stride, n / stride, n - stride);
}
static void write_suite() {
    U counts[] = {1, 4, 16, 64, 128, 256, 512, 1024};
    unsigned writes = 0;
    assert(parse_policy() == MF_NORMAL && parse_policy("--write-policy=Normal") == MF_NORMAL);
    assert(parse_policy("--write-policy=FUA") == MF_FUA &&
           parse_policy("--write-policy=BatchFlush") == MF_BATCH_FLUSH);
    assert(!parse_policy("--write-policy=none") && parse_policy("--compare") == MF_COMPARE);
    for (U mode = 1; mode <= 3; mode++)
        for (U arm = 0; arm < 2; arm++)
            for (U epoch = 0; epoch < PAIRS; epoch++)
                for (U k = 0; k < 8; k++) {
                    U n = counts[k], seq = 10000 + epoch * 11 + k;
                    assert(valid_write(seq, n, 2, 1));
                    assert(!valid_write(seq, n, 1, 1) && !valid_write(seq, n, 2, 2) &&
                           !valid_write(seq, n + 1, 2, 1));
                    std::set<L> lbas, dmas;
                    for (U j = 0; j < n; j++) {
                        auto c = fill(65535 + j, seq, j, (MF_BAR_START + PEER_SKIP), mode);
                        L lba = c.dw[10] | (L(c.dw[11]) << 32), dma = c.dw[6] | (L(c.dw[7]) << 32);
                        assert(lba >= RW_LBA0 && lba + 8 <= RW_LBA0 + 16384 && lba % 8 == 0);
                        assert(dma >= (MF_BAR_START + PEER_SKIP) &&
                               dma < (MF_BAR_START + PEER_SKIP + SLOTS * P) && !(dma & 4095));
                        assert(c.dw[0] % 65536 == 1 && c.dw[12] == (mode == 1 ? 0x40000007 : 7) &&
                               c.dw[1] == 1);
                        assert(lbas.insert(lba).second && dmas.insert(dma).second);
                        writes++;
                    }
                }
    assert(writes == 96240 && !valid_write(0, 1, 2, 1) && !valid_write(10440, 1, 2, 1));
    // Corrupt each dword before the first write, including FUA, LBA and PRP,
    // plus an unstaged command, an invalid plan, and a stop flag. No real MMIO.
    for (unsigned mode = 0; mode < 19; mode++) {
        auto& r = dummy[0];
        memset(&r, 0, sizeof(r));
        U regs[6]{}, alarm = 0, gate[3] = {0, 1, 0};
        Stamps clock{};
        Plan p{0, 10000, 1, 1, 0, (MF_BAR_START + PEER_SKIP), 5000000000ull, 2, 2, 1, &clock, gate};
        memcpy(hbm + START + W * slot(p.seq, 0), gold + W * blockno(p.seq, 0), 4096);
        wave([&] { stage_write(&r, p); });
        if (mode < 16)
            r.sq[0].dw[mode] ^= mode == 12 ? 1u << 30 : 1;
        if (mode == 16)
            p.staged = 0;
        if (mode == 17)
            p.seq = 10440;
        if (mode == 18)
            alarm = 1;
        Record rec{};
        L word = 0;
        on_bell = [&](U* ptr, U) { assert(ptr == gate || ptr == gate + 2 || ptr == &alarm); };
        wave([&] { issue<64, Path::Write>(&r, regs, nullptr, nullptr, &p, &rec, &word, &alarm); });
        on_bell = nullptr;
        assert(rec.rc == (mode < 16 ? 3u : mode <= 17 ? 1u : 9u));
        for (U v : regs)
            assert(!v);
    }
    for (U i : {0u, 2047u, 2048u, 65535u, 131072u}) {
        Cmd c = flush_cmd(i);
        assert(valid_flush(c.dw, i));
        for (U k = 0; k < 16; k++) {
            auto bad = c;
            bad.dw[k] ^= 1;
            assert(!valid_flush(bad.dw, i));
        }
    }
    printf("WRITE PASS plans=384 FUA=32080 plain=32080 batch_flush=32080 bad_flush=80 malformed=19 "
           "unintended_bells=0\n");
}
// Stand-in controller. Simulate corruption exactly when the Flush CQ is
// acknowledged, a malformed Flush SQE/CQE, a stop, and stale data before SQ.
// Exercise the device's exact block vote with four independent 64-bit masks.
static void test_block_vote() {
    U gate[3]{}, results[2 * SLOTS]{};
    Stamps st{};
    Plan p{154624, 10007, 1024, 1, 0, (MF_BAR_START + PEER_SKIP), 5000000000ull, 2, 3, 1, &st, gate};
    Record rec{};
    rec.begin = 1;
    rec.retired = 1024;
    constexpr unsigned cases[] = {0, 63, 64, 127, 128, 191, 192, 255, 256, 640, 1023, W};
    unsigned j = 1023;
    auto* src = hbm + START + slot(p.seq, j) * W;
    memcpy(src, gold + W * blockno(p.seq, j), 4096);
    std::array<std::thread, PAGE_WORKERS> workers;
    for (U t = 0; t < PAGE_WORKERS; t++)
        workers[t] = std::thread([&, t] {
            page_group = true;
            blockDim.x = PAGE_WORKERS;
            gridDim.x = 1024;
            blockIdx.x = j;
            threadIdx.x = t;
            for (U i : cases) {
                if (!t) {
                    if (i < W)
                        src[i] ^= 1u;
                    results[j] = results[SLOTS + j] = 0x55555555u;
                }
                __syncthreads();
                compare_pages<false>(hbm, gold, &p, &rec, results);
                __syncthreads();
                compare_pages<true>(hbm, gold, &p, &rec, results);
                __syncthreads();
                if (!t) {
                    assert(results[j] == (i < W ? 0u : mark(p.first, j, false)));
                    assert(results[SLOTS + j] == (i < W ? 0u : mark(p.first, j, true)));
                    if (i < W)
                        src[i] ^= 1u;
                }
                __syncthreads();
            }
        });
    for (auto& t : workers)
        t.join();
    puts("MW BLOCK PASS 256 workers 4 masks 22 faults 2 valid");
}
static void test_payload_coverage() {
    U src[W]{}, ref[W]{};
    for (U i = 0; i < W; i++) {
        ref[i] ^= 1u << (i % 32);
        for (U t = 0; t < PAGE_WORKERS; t++)
            assert(bool(payload_diff(src, ref, t)) == (i % PAGE_WORKERS == t));
        ref[i] = 0;
    }
    U results[2 * SLOTS]{};
    Plan p{};
    p.first = 154624;
    p.qd = 1024;
    for (U j = 0; j < p.qd; j++) {
        results[j] = mark(p.first, j, false);
        results[SLOTS + j] = mark(p.first, j, true);
    }
    for (U post : {0u, 1u})
        for (U x : {0u, 63u, 64u, 1023u, 1024u}) {
            if (x < p.qd)
                results[post * SLOTS + x] ^= 1u << 10;
            wave([&] {
                auto failed = missing_page(p, results, post, threadIdx.x);
                assert(failed == (x < p.qd));
            });
            if (x < p.qd)
                results[post * SLOTS + x] ^= 1u << 10;
        }
    puts("MW COVERAGE PASS 1024 single-word errors and 8 stale page proofs");
}
static void after_flush_suite() {
    for (U test = 0; test < 9; test++) {
        auto& r = dummy[0];
        memset(&r, 0, sizeof(r));
        initial_cq(r, D - 1);
        U regs[6]{}, alarm = 0, gate[3] = {0, 1, 0};
        Stamps st{};
        Plan p{D - 1, 10000, 1, 1, 0, (MF_BAR_START + PEER_SKIP), 5000000000ull, 2, 3, 1, &st, gate};
        auto* src = hbm + START + W * slot(p.seq, 0);
        memcpy(src, gold + W * blockno(p.seq, 0), 4096);
        wave([&] { stage_write(&r, p); });
        if (test == 2)
            r.sq[0].dw[12] = 7;
        if (test == 5)
            src[W - 1] ^= 1;
        Record rec{};
        L word = 0;
        U rings = 0;
        on_bell = [&](U* ptr, U tail) {
            if (ptr == gate || ptr == gate + 2 || ptr == &alarm)
                return;
            assert(!st.checkstart);
            if (rings == 0) {
                assert(ptr == regs + 4 && !tail && r.sq[D - 1].dw[12] == 7);
                __atomic_store_n(&r.cq[D - 1].word, flush_completion(D - 1), __ATOMIC_RELEASE);
            } else if (rings == 1) {
                assert(ptr == regs + 5 && !tail);
                if (test == 4)
                    __atomic_store_n(&alarm, 1u, __ATOMIC_RELEASE);
            } else if (rings == 2) {
                assert(ptr == regs + 4 && tail == 1 && valid_flush(r.sq[0].dw, D));
                __atomic_store_n(&r.cq[0].word, flush_completion(D) ^ (test == 3 ? 1ull << 32 : 0ull),
                                 __ATOMIC_RELEASE);
            } else {
                assert(rings == 3 && ptr == regs + 5 && tail == 1);
                if (test == 1)
                    src[W - 1] ^= 1;
            }
            rings++;
        };
        U results[2 * SLOTS]{};
        auto compare = [&](bool post) {
            U d = 0;
            for (U t = 0; t < PAGE_WORKERS; t++)
                d |= payload_diff(src, gold + W * blockno(p.seq, 0), t);
            results[post ? SLOTS : 0] = d ? 0 : mark(p.first, 0, post);
        };
        wave([&] { begin_checked(&p, &rec, &alarm); });
        compare(false);
        if (test == 6)
            results[0] = 0;
        if (test == 7)
            results[0] = mark(p.first - 1, 0, false);
        wave([&] { issue<64, Path::Strict>(&r, regs, hbm, gold, &p, &rec, &word, &alarm, results); });
        if (!rec.rc)
            compare(true);
        if (test == 8)
            results[SLOTS] = results[0];
        wave([&] { finish_checked(&p, &rec, results, &alarm); });
        on_bell = nullptr;
        constexpr U rc[] = {0, 16, 13, 14, 9, 32, 32, 32, 16}, dbs[] = {4, 4, 2, 3, 2, 0, 0, 0, 4};
        assert(rec.rc == rc[test] && rings == dbs[test]);
        if (test < 2 || test == 8)
            assert(st.checkstart >= st.fack2 && st.fack2 >= st.fs && st.fs >= st.fb && st.fb >= st.ack2 &&
                   st.ack2);
        else
            assert(!st.checkstart);
    }
    puts("AFTER FLUSH PASS ring_wrap=1 post_ack_corruption_detected=1 rejected=8");
}
static void default_write_suite() {
    Options o;
    const char* flags[] = {"--strict-verify", "--compare", "--write-policy=FUA"};
    assert(parse_options(0, nullptr, o) && !o.strict && o.policy == MF_NORMAL);
    assert(parse_options(1, flags, o) && o.strict && o.policy == MF_NORMAL);
    assert(parse_options(2, flags, o) && o.strict && o.policy == MF_COMPARE);
    assert(!parse_options(2, flags + 1, o));
    const char* invalid[] = {"--strict-verify", "--strict-verify", "--unchecked"};
    assert(!parse_options(2, invalid, o) && !parse_options(1, invalid + 2, o));
    const char* valid[] = {"--write-policy=BatchFlush", "--strict-verify"};
    assert(parse_options(2, valid, o) && o.strict && o.policy == MF_BATCH_FLUSH);
    for (U n : {0u, 1u, 4u, 16u, 64u, 128u, 256u, 512u, 1024u}) {
        bool skip[SLOTS]{};
        for (U j = 0; j < n; j++)
            skip[slot(10007, j)] = true;
        U last = 0, words = 0;
        guard_regions(n ? skip : nullptr, [&](U lo, U end) {
            assert(lo >= last && end > lo && end <= PEER_BYTES / sizeof(U));
            for (U k = lo; k < end; k += W)
                assert(k < START || k >= START + SLOTS * W || !skip[(k - START) / W]);
            last = end;
            words += end - lo;
        });
        assert(last == PEER_BYTES / sizeof(U) && words + n * W == last);
    }
    // A completion-only write has no access to either data pointer.
    // Simulate SQ wrap, a malformed CQE, and a wrong Flush CID.
    for (U mode : {MF_NORMAL, MF_FUA, MF_BATCH_FLUSH})
        for (U test = 0; test < (mode == MF_BATCH_FLUSH ? 7u : 6u); test++) {
            auto& r = dummy[0];
            memset(&r, 0, sizeof(r));
            initial_cq(r, D - 1);
            U regs[6]{}, alarm = 0, gate[3] = {0, 1, 0}, rings = 0;
            Stamps st{};
            Record rec{};
            L word = 0;
            Plan p{D - 1, 10000, 1, 1, 0, (MF_BAR_START + PEER_SKIP), 5000000000ull, 2, mode, 1, &st, gate};
            wave([&] { stage_write(&r, p); });
            on_bell = [&](U* ptr, U tail) {
                if (ptr == gate || ptr == gate + 2 || ptr == &alarm)
                    return;
                if (!rings) {
                    assert(ptr == regs + 4 && !tail);
                    L v = flush_completion(D - 1);
                    if (test == 1)
                        v ^= 2ull << 48;
                    if (test == 2)
                        v ^= 1ull << 16;
                    if (test == 3)
                        v ^= 1ull << 32;
                    if (test == 4)
                        v |= D;
                    if (test == 5)
                        v |= D - 1;
                    __atomic_store_n(&r.cq[D - 1].word, v, __ATOMIC_RELEASE);
                } else if (rings == 1)
                    assert(ptr == regs + 5 && !tail);
                else if (rings == 2) {
                    assert(ptr == regs + 4 && tail == 1 && valid_flush(r.sq[0].dw, D));
                    __atomic_store_n(&r.cq[0].word, flush_completion(D) ^ (test == 6 ? 1ull << 32 : 0ull),
                                     __ATOMIC_RELEASE);
                } else
                    assert(rings == 3 && ptr == regs + 5 && tail == 1);
                rings++;
            };
            wave([&] { issue<64, Path::Write>(&r, regs, nullptr, nullptr, &p, &rec, &word, &alarm); });
            on_bell = nullptr;
            const U rc[] = {0, 5, 5, 6, 5, 7, 14};
            assert(rec.rc == rc[test] && !st.preend && !st.checkstart);
            assert(rings == (test ? (test == 6 ? 3u : 1u) : (mode == MF_BATCH_FLUSH ? 4u : 2u)));
            if (!test)
                assert(rec.retired == 1 && st.ack2 &&
                       rec.checked >= (mode == MF_BATCH_FLUSH ? st.fack2 : st.ack2));
        }
    puts("DEFAULT WRITE PASS null_payload=1 policies=3 rejected=16 guard_regions=9");
}
static void tail_suite() {
    for (U scenario : {0u, 1u, 2u, 3u}) {
        constexpr U b = 8191, n = 128;
        auto& r = dummy[0];
        memset(&r, 0, sizeof(r));
        initial_cq(r, b);
        U regs[6] = {0, 0, 0, 0, b % D, b % D}, alarm = 0;
        Plan p{b, 50001, n, 1, 1, (MF_BAR_START + PEER_SKIP), 5000000000ull, 2, 0, 1};
        wave([&] { stage_write(&r, p); });
        if (scenario == 1)
            r.sq[2047].dw[0] ^= (2048u << 16);
        Record rec{};
        L words[128] = {};
        U bells = 0, acks = 0, prior = 0;
        on_bell = [&](U* addr, U tail) {
            if (addr == regs + 5) {
                assert(!scenario && tail == 127);
                acks++;
                return;
            }
            constexpr U tails[] = {0, 64, 127};
            assert(addr == regs + 4 && bells < 3 && tail == tails[bells]);
            bells++;
            const U end = (tail - b) % D;
            for (U j = prior; j < end; j++) {
                U id = cid(b + j);
                if (j == 0 && scenario == 2)
                    id = 0x58ff;
                if (j == 3 && scenario == 3)
                    id = 0x58ff;
                memcpy(hbm + START + slot(p.seq, j) * W, gold + blockno(p.seq, j) * W, 4096);
                L v = tail | (2ull << 16) | (L(id) << 32) | (L(phase(b + j)) << 48);
                __atomic_store_n(&r.cq[(b + j) % D].word, v, __ATOMIC_RELEASE);
            }
            prior = end;
        };
        wave([&] { issue<64>(&r, regs, hbm, gold, &p, &rec, words, &alarm); });
        on_bell = nullptr;
        constexpr U codes[] = {0, 3, 10, 6};
        assert(rec.rc == codes[scenario]);
        assert(acks == !scenario && bells == (scenario == 1   ? 0u
                                              : scenario == 2 ? 1u
                                              : scenario == 3 ? 2u
                                                              : 3u));
    }
    printf("WRAP PASS first=8191 tails=0/64/127 old_cid=0x58ff rejected=3 bad_ack=0\n");
}
int main() {
    setbuf(stdout, nullptr);
    wave([] {
        const unsigned i = threadIdx.x;
        auto mask = __ballot(i == 63 || i == 0);
        assert(mask == ((1ull << 63) | 1ull));
        auto prev = __shfl_up(i, 1);
        assert(prev == (i ? i - 1 : i));
        prev = __shfl_up(i, 2, 16);
        assert(prev == (i % 16 >= 2 ? i - 2 : i));
        assert(__shfl(i, 63, 64) == 63);
    });
    for (U i = 0; i < W * WINDOW; i++)
        gold[i] = i * 7919 + 11;
    write_suite();
    default_write_suite();
    test_payload_coverage();
    test_block_vote();
    after_flush_suite();
    tail_suite();
    for (U n : {128u, 256u, 512u, 1024u}) {
        // Keep the CPU run short. Include block offset >0, boundary
        // dwords of every command group, and the very last dword.
        std::set<U> trials{0, 1, 2, 7, 8, 11, 13, 16, 16 * n - 1, 16 * n};
        for (U start = 32; start < n; start += 32) {
            trials.insert(16 * start);
            trials.insert(16 * start + 1);
        }
        for (U stride : {0u, 32u, 64u})
            wave([&] {
                for (U t : trials) {
                    const U b = t ? 1 : 0;
                    blockIdx.x = b;
                    if (!threadIdx.x) {
                        status[2 * b] = ~U(0);
                        status[2 * b + 1] = 0;
                    }
                    __syncthreads();
                    if (stride == 0)
                        verifier_cases(dummy, status, n, t - b);
                    else if (stride == 32)
                        negative<32>(dummy, status, n, t - b);
                    else
                        negative<64>(dummy, status, n, t - b);
                    __syncthreads();
                    if (!threadIdx.x) {
                        assert(status[2 * b] == (t ? 3u : 0u));
                        assert(status[2 * b + 1] == (t ? 0u : 1u));
                    }
                    __syncthreads();
                }
            });
        printf("CPU model QD=%u negative_per_stride=%zu strides=3 exposed_bad_segments=0 PASS\n", n,
               trials.size() - 1);
        for (U queue : {1u, 2u}) {
            test_qid = queue;
            suite<64>(n);
            printf("QD=%u QID=%u P64 independent doorbells PASS\n", n, queue);
        }
    }
}
