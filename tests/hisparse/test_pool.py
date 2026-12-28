import unittest

import numpy as np

from mflashkv import MemorySSD, TieredC4Pool


def make_pool(disk=None, writers=1):
    return TieredC4Pool(layers=2, logical_pages=6, ddr_rows_per_layer=writers+2,
                        max_open_pages=writers, storage=disk or MemorySSD(120),
                        read_batch_blocks=2)


class FaultDisk(MemorySSD):
    fail_write = False
    bad_read = False

    def write_blocks(self, first, data):
        if self.fail_write:
            super().write_blocks(first, data[:4096])
            raise OSError("injected partial write")
        super().write_blocks(first, data)

    def read_blocks(self, ids):
        data = super().read_blocks(ids)
        return bytes([data[0] ^ 1]) + data[1:] if self.bad_read else data


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.data = np.random.default_rng(73).integers(256, size=(2, 256, 584), dtype=np.uint8)

    def test_independent_lru_and_partial_validity(self):
        p = make_pool()
        pages = p.allocate(3)
        p.append(range(128), self.data[:, :128])
        p.read(0, [0])
        p.append(range(128, 192), self.data[:, 128:192])
        self.assertEqual(p.stats()["evictions"], 2)
        p.read(0, [0])
        p.read(1, [64])
        self.assertEqual(p.stats()["read_blocks"], 0)
        # Page 1 was evicted only from layer 0. Read a single block twice.
        ids = [64, 70, 64, 65]
        np.testing.assert_array_equal(p.read(0, ids), self.data[0, ids])
        p.read(0, [66])
        self.assertEqual(p.stats()["read_blocks"], 1)
        p.read(0, [71])
        self.assertEqual(p.stats()["read_blocks"], 2)
        p.release(pages)
        self.assertEqual(p.available_pages, 6)
        p.close()

    def test_plan_order_overrides_io_order_in_oversized_batch(self):
        p = make_pool()
        pages = p.allocate(4)
        p.append(range(256), self.data)
        # Two cache rows. A, B, C, A must leave C then A, even though
        # C is a hit, both A accesses share a block and B is a miss.
        ids = [0, 64, 128, 1]
        np.testing.assert_array_equal(p.read(0, ids), self.data[0, ids])
        self.assertEqual(p.stats()["read_blocks"], 2)
        p.read(0, [192])  # evicts C
        p.read(0, [2])    # A still cached
        self.assertEqual(p.stats()["read_blocks"], 3)
        p.read(0, [128])
        self.assertEqual(p.stats()["read_blocks"], 4)
        # Last access is a hit, the two earlier misses must not evict it.
        ids = [0, 64, 128]
        np.testing.assert_array_equal(p.read(0, ids), self.data[0, ids])
        n = p.stats()["read_blocks"]
        p.read(0, [64, 128])
        self.assertEqual(p.stats()["read_blocks"], n)
        p.release(pages)
        p.close()

    def test_release_drops_only_its_simulated_blocks(self):
        disk = MemorySSD(120)
        p = make_pool(disk)
        a, b = p.allocate(2)
        p.append(range(128), self.data[:, :128])
        retained = disk.read_blocks([20, 39])
        p.release([a])
        for addr in (0, 19):
            with self.assertRaises(OSError):
                disk.read_blocks([addr])
        self.assertEqual(disk.read_blocks([20, 39]), retained)
        p.release([b])
        p.close()

    def test_uncommitted_row_survives_failure_and_retry(self):
        d = FaultDisk(120)
        p = make_pool(d)
        d.fail_write = True
        a, b = p.allocate(2)
        with self.assertRaisesRegex(OSError, "partial"):
            p.append(range(64), self.data[:, :64])
        np.testing.assert_array_equal(p.read(1, [63]), self.data[1, [63]])
        self.assertEqual(p.stats()["open_pages"], 1)
        with self.assertRaises(MemoryError):
            p.append([64], self.data[:, 64:65])
        d.fail_write = False
        p.retry_writes()
        p.append([64], self.data[:, 64:65])
        self.assertEqual(p.stats()["written_blocks"], 20)
        p.release([a, b])
        p.close()

    def test_corrupt_ssd_result_not_published(self):
        d = FaultDisk(120)
        p = make_pool(d)
        pages = p.allocate(4)
        p.append(range(256), self.data)
        d.bad_read = True
        with self.assertRaisesRegex(OSError, "checksum"):
            p.read(0, [4])
        d.bad_read = False
        np.testing.assert_array_equal(p.read(0, [4]), self.data[0, [4]])
        self.assertEqual(p.stats()["read_blocks"], 2)
        p.release(pages)
        p.close()

    def test_capacity_stale_generation_and_atomic_validation(self):
        with self.assertRaises(ValueError):
            make_pool(MemorySSD(119))
        p = make_pool()
        a, b = p.allocate(2)
        with self.assertRaises(MemoryError):
            p.allocate(5)
        with self.assertRaises(ValueError):
            p.append([0, 2], self.data[:, :2])
        with self.assertRaises(MemoryError):
            p.append([0, 64], self.data[:, :2])
        with self.assertRaises(ValueError):
            p.read(1, [0])
        p.append([0], self.data[:, :1])
        with self.assertRaises(ValueError):
            p.release([a, a])
        with self.assertRaises(RuntimeError):
            p.close()
        p.release([a])
        c, = p.allocate(1)
        self.assertNotEqual(c, a)
        p.append([64*c], self.data[:, 1:2])
        with self.assertRaises(ValueError):
            p.read(1, [64*a])
        p.release([b, c])
        p.close()
        with self.assertRaises(RuntimeError):
            p.allocate(1)


if __name__ == "__main__":
    unittest.main()
