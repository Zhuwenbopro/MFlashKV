// C++20 host-only logic test. No driver, controller, HIP runtime or block device.
// Reuse the exact issue and verifier kernel source, substituting CPU threads
// for lanes and atomics for doorbells. No timing conclusions are possible.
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
static void __syncthreads() {
    wave_barrier.arrive_and_wait();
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
static constexpr Index blockDim{64};
// The kernel calls wave intrinsics in converged control flow. The second
// barrier keeps the next vote or shuffle from overwriting a slower reader.
static unsigned long long __ballot(int predicate) {
    static unsigned votes[64];
    votes[threadIdx.x] = predicate != 0;
    __syncthreads();
    unsigned long long mask = 0;
    for (unsigned k = 0; k < 64; k++)
        mask |= static_cast<unsigned long long>(votes[k]) << k;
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
#include <cstdio>
#include <cstring>
#include <set>
#include "../src/p64.hpp"
#include "inject.hpp"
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
static U gold[WINDOW * W], hbm[PEER_BYTES / 4];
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
    corrupt_data,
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
    const U batches = reordered || kind == Case::corrupt_data ? 3u : 1u;
    Plan p{first, 17, n, batches, 1, (MF_BAR_START + PEER_SKIP), timeout ? 150000000ull : 5000000000ull};
    Rings r{};
    initial_cq(r, first);
    U db[4] = {0, 0, first % D, first % D}, abort_flag = kind == Case::abort_before;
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
            assert((success || kind == Case::corrupt_data) && submitted == n && val == (b + n) % D &&
                   db[2] == val);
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
                         U(MF_WINDOW_LBA + 8 * block),
                         0,
                         7,
                         0,
                         0,
                         0};
            assert(!memcmp(&r.sq[(b + j) % D], cmd, 64));
            U* dest = hbm + START + page_index * W;
            for (U k = 0; k < W; k++)
                assert(dest[k] == ~gold[block * W + k]);
            memcpy(dest, gold + block * W, P);
            if (kind == Case::corrupt_data && j == n - 1)
                dest[W - 1] ^= 1;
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
            U head = (b + end) % D, qid = 1, status_word = 1 ^ (((b + j) / D) & 1);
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
                    qid = 2;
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
    wave([&] { issue<Stride>(&r, db, hbm, gold, &p, result, words, &abort_flag); });
    on_bell = nullptr;
    tracked_hole = nullptr;
    hole_armed = false;
    if (kind == Case::corrupt_data) {
        // Payload verification follows CQDB. The next batch must not start.
        assert(result[0].rc == 16 && result[0].retired == n && result[1].begin == 0);
        assert(acks == 1 && sqdb == n / stride && db[2] == db[3]);
    } else if (success) {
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
        exercise<Stride>(n, first, Case::corrupt_data);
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
        suite<0>(n);
        suite<32>(n);
        suite<64>(n);
    }
}
