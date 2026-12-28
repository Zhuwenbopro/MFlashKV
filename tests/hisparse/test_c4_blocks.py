"""Offline byte-level checks. No SSD, model, HCU or PyTorch required."""

import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mflashkv.c4_blocks import (
    BLOCK_BYTES, ROW_BLOCKS, ROW_BYTES, SCALE_BYTES, SLOTS, VALUE_BYTES,
    HostSSD, MemorySSD, pack_row, unpack_block,
)


class CodecTest(unittest.TestCase):
    def test_physical_layout_and_padding(self):
        self.assertEqual((BLOCK_BYTES, ROW_BYTES, ROW_BLOCKS, SLOTS, VALUE_BYTES, SCALE_BYTES),
                         (4096, 37440, 10, 64, 576, 8))
        src = random.Random(1711).randbytes(37440)
        expected = bytearray(40960)
        for slot in range(64):
            block, pos = divmod(slot, 7)
            value = 4096 * block + 576 * pos
            scale = 4096 * block + 4032 + 8 * pos
            expected[value:value + 576] = src[576 * slot:576 * (slot + 1)]
            start = 36864 + 8 * slot
            expected[scale:scale + 8] = src[start:start + 8]
        packed = pack_row(src)
        self.assertIsInstance(packed, bytes)
        self.assertEqual(packed, expected)
        self.assertEqual(pack_row(src[:-64] + bytes(64)), packed)

    def test_partial_unpack_preserves_every_other_byte(self):
        src = random.Random(2929).randbytes(37440)
        packed = memoryview(pack_row(src))
        guarded = bytearray([0xAD]) * (37440 + 2)
        row = memoryview(guarded)[1:-1]
        expected = bytearray(row)
        for g in (9, 0, 8, 2, 1, 7, 6, 3, 4, 5, 9):
            unpack_block(packed[g * 4096:(g + 1) * 4096], g, row)
            for j in range(g * 7, min(64, g * 7 + 7)):
                for pos, size in [(576 * j, 576), (36864 + 8 * j, 8)]:
                    expected[pos:pos + size] = src[pos:pos + size]
            self.assertEqual(row, expected)
        self.assertEqual(row[:37376], src[:37376])
        self.assertEqual((guarded[0], guarded[-1]), (0xAD, 0xAD))

    def test_invalid_inputs_never_mutate_row(self):
        row = bytearray(ROW_BYTES)
        block = bytes([0x6D]) * BLOCK_BYTES
        for invalid in (-1, 10, True, 1.0):
            with self.assertRaises(ValueError):
                unpack_block(block, invalid, row)
        for n in (ROW_BYTES - 1, ROW_BYTES + 1):
            with self.assertRaises(ValueError):
                pack_row(bytes(n))
            with self.assertRaises(ValueError):
                unpack_block(block, 2, bytearray(n))
        with self.assertRaises(TypeError):
            unpack_block(block, 2, bytes(row))
        with self.assertRaises(ValueError):
            pack_row(memoryview(bytes(ROW_BYTES * 2))[::2])
        with self.assertRaises(ValueError):
            unpack_block(block[:-1], 2, row)
        self.assertEqual(row, bytes(ROW_BYTES))


class MemoryTest(unittest.TestCase):
    def test_sparse_snapshot_overwrite_and_repeat(self):
        disk = MemorySSD(2**36)
        first = disk.block_count - 3
        a, b, c = (bytes([x]) * BLOCK_BYTES for x in (1, 2, 3))
        src = bytearray(a + b + c)
        disk.write_blocks(first, src)
        src[0] = 0
        disk.write_blocks(first + 1, c)
        self.assertEqual(disk.read_blocks(first + i for i in [2, 0, 1, 0]), c + a + c + a)
        self.assertEqual(disk.read_blocks([]), b"")
        with self.assertRaises(OSError):
            disk.read_blocks([first, 0])

    def test_invalid_range_rejected_before_write(self):
        for n in (True, 0, -1, 0.5):
            with self.assertRaises(ValueError):
                MemorySSD(n)
        disk = MemorySSD(2)
        original = bytes([8]) * BLOCK_BYTES
        disk.write_blocks(1, original)
        for offset in (-1, 2, False, 0.5):
            with self.assertRaises(ValueError):
                disk.read_blocks([1, offset])
            with self.assertRaises(ValueError):
                disk.write_blocks(offset, original)
        for size in (0, BLOCK_BYTES - 1, BLOCK_BYTES + 1, 2 * BLOCK_BYTES):
            with self.assertRaises(ValueError):
                disk.write_blocks(1, bytes(size))
        self.assertEqual(disk.read_blocks([1]), original)


class HostTest(unittest.TestCase):
    def setUp(self):
        # Exercise the real byte buffers and offset contract without loading torch.
        shim = SimpleNamespace(uint8=object(), frombuffer=lambda buf, dtype: memoryview(buf))
        shim_patch = patch.dict(sys.modules, {"torch": shim})
        shim_patch.start()
        self.addCleanup(shim_patch.stop)

    def test_host_gather(self):
        backing = MemorySSD(10)
        writer = SimpleNamespace(_count=10, write=lambda t, offset: backing.write_blocks(offset, t))
        calls = []

        def gather(tensor, offsets):
            calls.append(offsets)
            tensor[:] = backing.read_blocks(offsets)

        view = HostSSD(writer, first_block=7, reader=SimpleNamespace(read_pages_into=gather))
        self.assertEqual(view.block_count, 3)
        data = random.Random(40).randbytes(3 * BLOCK_BYTES)
        view.write_blocks(0, data)
        self.assertEqual(view.read_blocks([1, 0, 1]), backing.read_blocks([8, 7, 8]))
        self.assertEqual(view.read_blocks([]), b"")
        with self.assertRaises(ValueError):
            view.read_blocks([0, 3])
        self.assertEqual(calls, [[8, 7, 8]])

    def test_dp_extent_and_contiguous_reads(self):
        backing = MemorySSD(128)
        calls = []

        def read(tensor, offset):
            size = len(tensor) // BLOCK_BYTES
            calls.append((offset, size))
            tensor[:] = backing.read_blocks(range(offset, offset + size))

        writer = SimpleNamespace(start=64, end=80, read_into=read,
                                 write=lambda t, offset: backing.write_blocks(offset, t))
        disk = HostSSD(writer)
        self.assertEqual((disk.first_block, disk.block_count), (64, 16))
        data = random.Random(1090).randbytes(4 * BLOCK_BYTES)
        disk.write_blocks(12, data)
        self.assertEqual(backing.read_blocks(range(76, 80)), data)
        self.assertEqual(disk.read_blocks([15, 12, 13, 14, 15]), data[-BLOCK_BYTES:] + data)
        self.assertEqual(calls, [(79, 1), (76, 4)])
        with self.assertRaises(ValueError):
            disk.write_blocks(13, data)
        with self.assertRaises(ValueError):
            HostSSD(writer, first_block=63)
        with self.assertRaises(ValueError):
            HostSSD(writer, 17)
        with self.assertRaises(ValueError):
            HostSSD(writer, reader=SimpleNamespace(device_read=True))


if __name__ == "__main__":
    unittest.main()
