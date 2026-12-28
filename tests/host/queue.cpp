#include "queue.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace mflashkv;

namespace {
enum class Fault { None, Timeout, Device, Duplicate, UnknownCid, WrongQueue, BadHead };

// Model DMA and MMIO synchronously. Complete commands in reverse order and
// use non-contiguous bus addresses so assuming contiguous DMA fails the test.
struct Controller {
    host::Queue q;
    std::vector<nvme::Command> sq;
    std::vector<nvme::Completion> cq;
    std::vector<uint8_t> pool, disk;
    uint32_t sq_head = 0, cq_tail = 0, phase = 1;
    uint32_t submitted = 0, acknowledged = 0;
    uint32_t flushes = 0;
    bool expect_fua = true;
    Fault fault = Fault::None;

    Controller(uint32_t depth = 256, uint32_t lba = 512)
        : sq(depth), cq(depth), pool(depth * kBlockBytes), disk((depth + 7) * kBlockBytes)
    {
        q.sq = sq.data();
        q.cq = cq.data();
        q.pool = pool.data();
        q.first = (1ull << 40) + 17;
        q.count = disk.size() / kBlockBytes;
        q.writable = true;
        q.timeout_ms = 5;
        auto& e = q.ep;
        e.abi = MFLASHKV_ABI;
        e.nsid = 13;
        e.qid = 2;
        e.depth = e.buffer_slots = depth;
        e.lba_bytes = lba;
        e.ns_blocks = (q.first + q.count) * (kBlockBytes / lba);
        for (uint32_t i = 0; i < depth; ++i)
            e.data_dma[i] = 0x100000000ull + 8192u * i;
        assert(host::validate(e, 2, q.first, q.count) == 0);
    }

    void submit(uint32_t tail)
    {
        assert(submitted++ == acknowledged);
        const uint32_t n = (tail + q.ep.depth - sq_head) % q.ep.depth;
        assert(n && n < q.ep.depth);
        const uint32_t lbas = kBlockBytes / q.ep.lba_bytes;
        for (uint32_t i = n; i-- > 0;) {
            const auto& cmd = sq[(sq_head + i) % q.ep.depth];
            if (cmd.opcode == nvme::kFlush) {
                assert(n == 1);
                nvme::Command expected{};
                expected.opcode = nvme::kFlush;
                expected.nsid = q.ep.nsid;
                expected.cid = q.next_cid;
                assert(!std::memcmp(&cmd, &expected, sizeof(cmd)));
                ++flushes;
            } else {
                assert(cmd.nsid == q.ep.nsid && cmd.nlb + 1u == lbas);
                assert(cmd.cid != 0xffff && !cmd.flags && !cmd.metadata && !cmd.prp2);
                assert(cmd.prp1 == q.ep.data_dma[i] && cmd.slba % lbas == 0);
                const uint64_t block = cmd.slba / lbas - q.first;
                assert(block < q.count);
                auto* page = disk.data() + block * kBlockBytes;
                auto* slot = pool.data() + i * kBlockBytes;
                if (cmd.opcode == nvme::kWrite) {
                    assert(cmd.control == (expect_fua ? nvme::kForceUnitAccess : 0));
                    std::memcpy(page, slot, kBlockBytes);
                } else {
                    assert(cmd.opcode == nvme::kRead && !cmd.control);
                    std::memcpy(slot, page, kBlockBytes);
                }
            }
            if (fault == Fault::Timeout) continue;
            auto& c = cq[cq_tail];
            c.cid = cmd.cid;
            c.sq_id = q.ep.qid;
            c.sq_head = tail;
            c.status = phase;
            if (fault == Fault::Device && i == n - 1) c.status |= 2;
            if (fault == Fault::Duplicate) c.cid = sq[sq_head].cid;
            if (fault == Fault::UnknownCid) c.cid = 0xffff;
            if (fault == Fault::WrongQueue) ++c.sq_id;
            if (fault == Fault::BadHead) c.sq_head = q.ep.depth;
            cq_tail = (cq_tail + 1) % q.ep.depth;
            if (!cq_tail) phase ^= 1;
        }
        sq_head = tail;
    }

    void ack(uint32_t head)
    {
        assert(++acknowledged == submitted && head == cq_tail);
    }
};

void round_trip(uint32_t depth, uint32_t lba)
{
    Controller device(depth, lba);
    auto& q = device.q;
    q.next_cid = 65530; // wrap CID during first wave
    const size_t size = (q.count - 1) * kBlockBytes;
    std::vector<uint8_t> input(size), output(size);
    for (size_t i = 0; i < size; ++i)
        input[i] = 1 + (i * 17 + i / kBlockBytes * 23) % 255;
    assert(!q.transfer(input.data(), size, 1, nullptr, true, device));
    assert(device.submitted == 2);
    assert(!std::memcmp(device.disk.data() + kBlockBytes, input.data(), size));
    for (size_t i = 0; i < kBlockBytes; ++i) assert(!device.disk[i]);
    std::fill(device.pool.begin(), device.pool.end(), 0);
    assert(!q.transfer(output.data(), size, 1, nullptr, false, device));
    assert(input == output);
    assert(q.tail == device.sq_head && q.phase == device.phase);

    std::vector<uint64_t> offsets(q.count + 13);
    output.resize(offsets.size() * kBlockBytes);
    for (size_t i = 0; i < offsets.size(); ++i)
        offsets[i] = (i * 41) % q.count;
    offsets.back() = offsets.front() = q.count - 1;
    assert(!q.transfer(output.data(), output.size(), 0, offsets.data(), false, device));
    for (size_t i = 0; i < offsets.size(); ++i)
        assert(!std::memcmp(output.data() + i * kBlockBytes,
                            device.disk.data() + offsets[i] * kBlockBytes, kBlockBytes));
    assert(q.head == device.cq_tail && q.phase == device.phase);
}

void normal_then_flush()
{
    Controller device;
    auto& q = device.q;
    // Arrange for the final Flush to wrap both rings and the command ID.
    q.next_cid = 65535 - q.ep.depth;
    std::vector<uint8_t> input((q.ep.depth - 1) * kBlockBytes, 0x87), output(input.size());
    device.expect_fua = false;
    assert(!q.transfer(input.data(), input.size(), 0, nullptr, true, device, false));
    assert(device.submitted == 1 && device.acknowledged == 1 && !device.flushes);
    assert(q.next_cid == 65534 && q.phase == 1);
    assert(!q.flush(device));
    assert(device.submitted == 2 && device.acknowledged == 2 && device.flushes == 1);
    assert(!q.tail && !q.head && !q.phase && !q.next_cid);
    assert(!q.transfer(output.data(), output.size(), 0, nullptr, false, device));
    assert(input == output);
    // The optional write path must never change subsequent default writes.
    device.expect_fua = true;
    assert(!q.transfer(input.data(), kBlockBytes, 1, nullptr, true, device));
    assert(!q.flush(device));
    assert(device.flushes == 2);
}

void reject_invalid()
{
    Controller device;
    auto& q = device.q;
    auto e = q.ep;
    assert(host::validate(e, 2, q.first, q.count + 1) == -ERANGE);
    assert(host::validate(e, 2, UINT64_MAX, 2) == -ERANGE);
    e.buffer_kind = MFLASHKV_BUFFER_HBM;
    assert(host::validate(e, 2, q.first, q.count) == -EOPNOTSUPP);
    e = q.ep;
    e.data_dma[3] += 1;
    assert(host::validate(e, 2, q.first, q.count) == -EPROTO);
    e.lba_bytes = 0;
    assert(host::validate(e, 2, q.first, q.count) == -EPROTO);
    std::vector<uint8_t> b(device.disk.size());
    std::vector<uint64_t> pages(q.count, 0);
    pages.back() = q.count;
    assert(q.transfer(b.data(), b.size(), 0, pages.data(), false, device) == -ERANGE);
    assert(q.transfer(b.data(), b.size(), 0, pages.data(), true, device) == -EINVAL);
    assert(q.transfer(b.data(), b.size(), UINT64_MAX, nullptr, true, device) == -ERANGE);
    assert(q.transfer(b.data(), b.size(), 1, nullptr, true, device) == -ERANGE);
    assert(q.transfer(b.data(), 1, 0, nullptr, false, device) == -EINVAL);
    q.writable = false;
    assert(q.transfer(b.data(), kBlockBytes, 0, nullptr, true, device) == -EROFS);
    assert(q.transfer(b.data(), kBlockBytes, 0, nullptr, true, device, false) == -EROFS);
    assert(q.flush(device) == -EROFS);
    assert(!device.submitted && !q.poisoned);
}

void fail_closed(Fault fault, int expected)
{
    Controller device;
    device.fault = fault;
    std::vector<uint8_t> b(3 * kBlockBytes, 0xa5);
    auto& q = device.q;
    assert(q.transfer(b.data(), b.size(), 0, nullptr, false, device) == expected);
    assert(q.poisoned && device.acknowledged == (fault == Fault::Device));
    assert(q.transfer(b.data(), b.size(), 0, nullptr, true, device) == -EIO);
    assert(q.flush(device) == -EIO);
    assert(device.submitted == 1);
    for (auto byte : b) assert(byte == 0xa5);
}

void flush_failure(Fault fault, int expected)
{
    Controller device;
    device.fault = fault;
    auto& q = device.q;
    assert(q.flush(device) == expected);
    assert(q.poisoned && device.flushes == 1);
    assert(q.flush(device) == -EIO);
    std::vector<uint8_t> b(kBlockBytes, 0x77);
    assert(q.transfer(b.data(), b.size(), 0, nullptr, true, device, false) == -EIO);
    assert(q.transfer(b.data(), b.size(), 0, nullptr, false, device) == -EIO);
    assert(device.submitted == 1);
}
} // namespace

int main()
{
    round_trip(256, 512);
    round_trip(512, 1024);
    round_trip(1024, 2048);
    round_trip(2048, 4096);
    normal_then_flush();
    flush_failure(Fault::Timeout, -ETIMEDOUT);
    flush_failure(Fault::Device, -EIO);
    flush_failure(Fault::WrongQueue, -EPROTO);
    reject_invalid();
    fail_closed(Fault::Timeout, -ETIMEDOUT);
    fail_closed(Fault::Device, -EIO);
    for (auto fault : {Fault::Duplicate, Fault::UnknownCid, Fault::WrongQueue, Fault::BadHead})
        fail_closed(fault, -EPROTO);
    std::puts("Host queue simulator passed");
}
