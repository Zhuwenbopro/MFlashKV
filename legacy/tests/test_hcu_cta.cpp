// Exercise the actual block-wide barriers and lane partition on CPU memory.
#include "mflashkv/hcu_lab.hpp"
#include <algorithm>
#include <barrier>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <latch>
#include <memory>
#include <thread>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::hcu;

namespace {
void sync_block(void* barrier) {
    static_cast<std::barrier<>*>(barrier)->arrive_and_wait();
}

void run_block(const IoBatch& batch, Operation op, bool submit) {
    static_assert(io::kSubmitThreads == 32 && io::kFinishThreads == 512);
    const uint32_t size = submit ? io::kSubmitThreads : io::kFinishThreads;
    std::barrier<> barrier(size);
    io::detail::Scratch shared{};
    auto lane = [&](uint32_t rank) {
        io::detail::Group g{rank, size, &shared, &barrier, sync_block};
        if (submit)
            io::detail::issue(batch, op, g);
        else
            io::detail::finish(batch, op, g);
    };
    // If a cgroup limits threads, no partial block may enter the barrier.
    std::latch ready(1);
    bool started = false;
    std::vector<std::jthread> workers;
    workers.reserve(size - 1);
    try {
        for (uint32_t rank = 1; rank < size; ++rank)
            workers.emplace_back([&, rank] {
                ready.wait();
                if (started)
                    lane(rank);
            });
    } catch (...) {
        ready.count_down();
        throw;
    }
    started = true;
    ready.count_down();
    lane(0);
}
} // namespace

int main() {
#if HCU_DIRECT
    // Exercise the production DMA consumer with the exact two block sizes,
    // using CPU memory. The mock SSD completes between the two blocks.
    struct alignas(4096) Peer { uint8_t bytes[PEER_BYTES]; };
    auto peer = std::make_unique<Peer>();
    auto* base = peer->bytes;
    alignas(4096) uint32_t db[1024]{};
    uint32_t hdp = 0;
    const uint32_t n = 1023, start = 991, cid = 65530, tail = (start + n) % 1024;
    io::Link link{};
    const mfh_grant grant{MFH_RW_LBA, MF_BAR_START, MFH_ABI, PEER_BYTES, 1024, 2, 4, 2048, MFH_NORMAL, n * 2};
    assert(io::bind_direct(link, grant, base, db, &hdp, 10));
    link.sq_tail = link.cq_head = db[4] = db[5] = start;
    link.next_cid = cid;
    std::vector<uint8_t> app(n * kBlockBytes);
    std::vector<IoRequest> requests(n);
    std::vector<IoStatus> results(n);
    const IoBatch batch{&link, {requests.data(), &n, n}, results.data()};
    for (uint32_t i = 0; i < n; ++i)
        requests[i] = {i, app.data() + i * kBlockBytes, 0};
    run_block(batch, Operation::Read, true);
    assert(db[4] == tail && db[5] == start && link.remaining == n && link.fault == io::Fault::None);
    assert(link.hdp == &hdp && hdp == 1 && link.stats.hdp_flushes == 1);
    hdp = 0;
    auto* cq = reinterpret_cast<nvme::Completion*>(base + MFH_CQ_OFFSET);
    for (uint32_t j = 0; j < n; ++j) {
        const auto i = n - j - 1;
        auto* slot = base + MFH_DATA_OFFSET + i * kBlockBytes;
        for (uint32_t k = 0; k < kBlockBytes; ++k)
            slot[k] = uint8_t((k & 1 ? i : i >> 8) ^ k);
        cq[(start + j) % 1024] = {0, 0, tail, 2, uint16_t((cid + i) % 65535), uint16_t(start + j < 1024)};
    }
    run_block(batch, Operation::Read, false);
    assert(link.fault == io::Fault::None && !link.pending.active && db[5] == tail && link.cq_phase == 0);
    assert(!hdp && link.stats.hdp_flushes == 1);
    for (uint32_t i = 0; i < n; ++i) {
        assert(results[i].code == IoCode::Success);
        assert(!std::memcmp(requests[i].address, base + MFH_DATA_OFFSET + i * kBlockBytes, kBlockBytes));
    }
    // Two lane groups attempt to reserve one write target. Reject the entire batch.
    requests.back().block_id = requests[0].block_id;
    run_block(batch, Operation::Write, true);
    assert(link.fault == io::Fault::Denied && link.remaining == n && db[4] == tail);
    assert(!hdp && link.stats.hdp_flushes == 1);
    for (const auto& result : results)
        assert(result.code == IoCode::TransportError);
    std::puts("CPU DIRECT CTA PASS submit=32 finish=512 reverse=1 ring_wrap=1 cid_wrap=1 duplicate_write_denied=1");
#else
    constexpr uint32_t n = 1025, blocks = 2048, start_cid = 65000;
    auto storage = std::make_unique<io::Storage>();
    std::vector<uint8_t> media(blocks * kBlockBytes), src(n * kBlockBytes), dst(n * kBlockBytes, 0xa5);
    std::vector<IoRequest> requests(n);
    std::vector<IoStatus> results(n);
    io::Link link{};
    link.storage = storage.get();
    link.media = media.data();
    link.block_count = blocks;
    link.next_cid = start_cid;
    link.reverse = true;
    link.policy = io::WritePolicy::BatchFlush;
    const IoBatch batch{&link, {requests.data(), &n, n}, results.data()};
    for (uint32_t i = 0; i < n; ++i) {
        auto* p = src.data() + i * kBlockBytes;
        requests[i] = {(197 * i + 63) % blocks, p, 0};
        for (uint32_t j = 0; j < kBlockBytes; ++j)
            p[j] = uint8_t((j & 1 ? i : i >> 8) ^ j ^ (j >> 8));
    }

    for (auto op : {Operation::Write, Operation::Read}) {
        if (op == Operation::Read) {
            std::reverse(requests.begin(), requests.end());
            for (uint32_t i = 0; i < n; ++i)
                requests[i].address = dst.data() + i * kBlockBytes;
        }
        run_block(batch, op, true);
        assert(link.fault == io::Fault::None && link.stats.sq_doorbells == link.stats.cq_doorbells + 1);
        for (uint32_t i = 0; i < n; ++i)
            assert(results[i].code == (i < 1023 ? IoCode::Pending : IoCode::NotCompleted));
        assert(std::all_of(dst.begin(), dst.end(), [](uint8_t v) { return v == 0xa5; }));
        run_block(batch, op, false);
        assert(link.fault == io::Fault::None);
        for (uint32_t i = 0; i < n; ++i) {
            assert(results[i].code == IoCode::Success);
            const auto* expected = src.data() + (op == Operation::Write ? i : n - 1 - i) * kBlockBytes;
            assert(!std::memcmp(media.data() + requests[i].block_id * kBlockBytes, expected, kBlockBytes));
            assert(!std::memcmp(requests[i].address, expected, kBlockBytes));
        }
    }
    // Two waves in each direction plus a single Flush. Two queue wraps and one CID wrap.
    assert(link.stats.sq_doorbells == 5 && link.stats.cq_doorbells == 5 && link.stats.flushes == 1);
    assert(link.sq_tail == 3 && link.cq_head == 3 && link.cq_phase == 1);
    assert(link.next_cid == (start_cid + 2 * n + 1) % 65535);
    std::puts("CPU CTA PASS submit=32 finish=512 pages=1025 waves=1023+2 reverse=1 flush=1");
#if HCU_SQE_CHECK
    // Reuse a link with old successes and nonzero queue positions. No write
    // or Flush may be published after the first command fails the readback.
    link.inject_sqe = true;
    const auto before = media;
    run_block(batch, Operation::Write, true);
    assert(link.fault == io::Fault::SqeMismatch && !link.pending.active);
    run_block(batch, Operation::Write, false);
    assert(link.fault == io::Fault::SqeMismatch && !link.pending.active);
    assert(link.stats.sq_doorbells == 5 && link.stats.cq_doorbells == 5 && link.stats.flushes == 1);
    assert(link.sq_tail == 3 && link.cq_head == 3 && media == before);
    for (uint32_t i = 0; i < n; ++i)
        assert(results[i].code == (i < 1023 ? IoCode::TransportError : IoCode::NotCompleted));
    std::puts("CPU CTA PASS corrupt_sqe=1 unpublished=1023 unissued=2 pending=0");
#endif
#endif
}
