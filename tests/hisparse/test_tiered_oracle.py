"""Check the public C4 pool against an unbounded, unpacked KV dictionary."""

import random
import unittest

import numpy as np

from mflashkv.c4_blocks import MemorySSD
from mflashkv.tiered_c4 import TieredC4Pool


class CountingSSD(MemorySSD):
    def __init__(self, block_count):
        super().__init__(block_count)
        self.read_count = 0

    def read_blocks(self, indices):
        data = super().read_blocks(indices)
        self.read_count += len(data) // 4096
        return data


class TieredOracleTest(unittest.TestCase):
    def setUp(self):
        self.disk = CountingSSD(32 * 3 * 10)
        self.pool = TieredC4Pool(layers=3, logical_pages=32, ddr_rows_per_layer=6,
                                 max_open_pages=3, storage=self.disk)
        self.addCleanup(self.pool.close)
        self.kv = {}
        self.data_rng = np.random.default_rng(8964)

    def append(self, slots):
        data = self.data_rng.integers(0, 256, (3, len(slots), 584), dtype=np.uint8)
        for i, slot in enumerate(slots):
            self.assertNotIn(slot, self.kv)
            self.kv[slot] = data[:, i, :].copy()
        self.pool.append(slots, data)
        data.fill(0)  # Reuse the caller's buffer immediately.

    def check_read(self, layer, slots):
        expected = np.stack([self.kv[slot][layer] for slot in slots])
        actual = self.pool.read(layer, slots)
        self.assertEqual(actual.dtype, np.uint8)
        np.testing.assert_array_equal(actual, expected)

    def test_interleaved_requests(self):
        rng = random.Random(1927)
        # Each request has at most one open tail. Keep every valid byte in the
        # oracle regardless of where or how the pool chooses to store it.
        requests = [[], [], []]
        stale = []
        for step in range(240):
            with self.subTest(step=step):
                streams = []
                for pages in requests:
                    if pages and (len(pages) >= 9 or rng.randrange(28) == 0):
                        self.pool.release([h for h, _ in pages])
                        for h, size in pages:
                            stale.append(h * 64 + rng.randrange(size))
                            for i in range(size):
                                del self.kv[h * 64 + i]
                        pages.clear()
                    if not pages or pages[-1][1] == 64:
                        h, = self.pool.allocate(1)
                        pages.append((h, 0))
                    h, start = pages[-1]
                    stop = min(64, start + rng.choice([1, 6, 7, 8, 31, 63, 64]))
                    pages[-1] = (h, stop)
                    streams.append(iter(range(h * 64 + start, h * 64 + stop)))

                # Randomly interleave three monotonically increasing appends.
                slots = []
                while streams:
                    stream = rng.choice(streams)
                    slot = next(stream, None)
                    if slot is None:
                        streams.remove(stream)
                    else:
                        slots.append(slot)
                self.append(slots)
                sample = rng.choices(list(self.kv), k=40) + [slots[-1], slots[0]] * 2
                for layer in rng.sample(range(3), 3):
                    self.check_read(layer, sample)
                if stale:
                    with self.assertRaises(ValueError):
                        self.pool.read(0, [rng.choice(stale)])
        self.assertTrue(stale)
        self.assertGreater(self.disk.read_count, 0)
        for pages in requests:
            self.pool.release([h for h, _ in pages])

    def test_reuse_all_pages_and_reject_previous_generation(self):
        # Force reuse regardless of the free list's ordering.
        old = self.pool.allocate(32)
        for h in old:
            self.append(list(range(h * 64, h * 64 + 64)))
        self.pool.release(old)
        self.kv.clear()
        new = self.pool.allocate(32)
        self.assertTrue(set(old).isdisjoint(new))
        for h in new:
            self.append(list(range(h * 64, h * 64 + 64)))
        for h in old:
            with self.assertRaises(ValueError):
                self.pool.read(2, [h * 64 + 63])
        # Cross the row and every 7-record disk boundary, including scales.
        for layer in range(3):
            for h in reversed(new):
                self.check_read(layer, list(range(h * 64 + 63, h * 64 - 1, -1)))
        self.pool.release(new)


if __name__ == "__main__":
    unittest.main()
