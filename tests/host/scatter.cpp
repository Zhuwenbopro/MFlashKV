// g++ -std=c++17 -O2 -pthread -Iinclude -Isrc/host tests/host/scatter.cpp -o /tmp/test_scatter
#include "queue.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

using namespace mflashkv;

namespace {
constexpr unsigned disks = 4, stripe = 16, depth = 256, pages = 520;
struct Controller {
    unsigned disk;
    host::Queue q;
    std::vector<nvme::Command> sq{depth};
    std::vector<nvme::Completion> cq{depth};
    std::vector<uint8_t> pool = std::vector<uint8_t>(depth * kBlockBytes);
    uint32_t head = 0, completed = 0;
    bool fail = false;

    explicit Controller(unsigned index) : disk(index) {
        q.ep.qid = 2;
        q.ep.depth = depth;
        q.ep.nsid = 1;
        q.ep.lba_bytes = 512;
        q.sq = sq.data();
        q.cq = cq.data();
        q.pool = pool.data();
        q.first = (1ull << 39) + 3;
        q.count = 257;
        q.next_cid = 65520;
        q.timeout_ms = 100;
        for (unsigned i = 0; i < depth; ++i) q.ep.data_dma[i] = (i + 1) * 8192ull;
    }

    static uint8_t pattern(unsigned disk, uint64_t page) {
        return 1 + (disk * 47 + page * 17) % 253;
    }

    void submit(uint32_t tail) {
        const unsigned n = (depth + tail - head) % depth;
        assert(n);
        for (unsigned i = n; i-- > 0;) {
            const auto& cmd = sq[(head + i) % depth];
            assert(cmd.opcode == nvme::kRead && !cmd.control && cmd.prp1 == q.ep.data_dma[i]);
            const auto page = cmd.slba / 8 - q.first;
            assert(page < q.count);
            std::memset(pool.data() + i * kBlockBytes, pattern(disk, page), kBlockBytes);
            auto& c = cq[completed % depth];
            c.cid = cmd.cid;
            c.sq_id = q.ep.qid;
            c.sq_head = tail;
            c.status = (1 ^ ((completed / depth) & 1)) | (fail ? 2 : 0);
            ++completed;
        }
        head = tail;
    }
    void ack(uint32_t new_head) { assert(new_head == completed % depth); }
};
} // namespace

int main() {
    // 255 requests per wave splits a 64 KiB stripe across two completions.
    const auto bytes = (2 + disks * (pages + stripe)) * kBlockBytes;
    std::vector<uint8_t> data(bytes, 0x5a), ref = data;
    std::array<std::thread, disks> workers;
    for (unsigned d = 0; d < disks; ++d) {
        std::vector<uint64_t> src, dst;
        for (unsigned i = 0; i < pages; ++i) {
            src.push_back((i * 71 + d) % 257);
            dst.push_back(1 + (i / stripe * disks + d) * stripe + i % stripe);
            std::memset(ref.data() + dst.back() * kBlockBytes,
                        Controller::pattern(d, src.back()), kBlockBytes);
        }
        if (d & 1) {
            std::reverse(src.begin(), src.end());
            std::reverse(dst.begin(), dst.end());
        }
        workers[d] = std::thread([&, d, src, dst] {
            Controller ctrl(d);
            assert(!ctrl.q.read_scatter(data.data(), bytes, src.data(), dst.data(), pages, ctrl));
            assert(ctrl.completed == pages);
        });
    }
    for (auto& t : workers) t.join();
    assert(data == ref);

    Controller ctrl(0);
    std::vector<uint64_t> src(pages, 0), dst(pages);
    for (unsigned i = 0; i < pages; ++i) dst[i] = i;
    auto read = [&] { return ctrl.q.read_scatter(data.data(), bytes, src.data(), dst.data(), pages, ctrl); };
    assert(!ctrl.q.read_scatter(data.data(), bytes, nullptr, nullptr, 0, ctrl));
    dst.back() = dst.front();
    assert(read() == -EINVAL);
    dst.back() = bytes / kBlockBytes;
    assert(read() == -ERANGE);
    dst.back() = pages - 1;
    src.back() = ctrl.q.count;
    assert(read() == -ERANGE);
    assert(!ctrl.completed && !ctrl.q.poisoned && data == ref);
    src.back() = 0;
    ctrl.fail = true;
    assert(read() == -EIO && ctrl.q.poisoned && data == ref);
    assert(read() == -EIO && ctrl.completed == depth - 1);
    std::puts("PASS four host queues, striped scatter, CID wrap, reversed completions, guards and errors");
}
