"""CPU-only swap plans for the SGLang C4 adapter. No SGLang or HCU required."""

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from mflashkv.sglang_hisparse import TieredC4HostPool


def copy_slot(source, src, expected, dst):
    """Independent byte oracle for the native, padded device layout."""
    sr, sc = divmod(src, 64)
    dr, dc = divmod(dst, 64)
    for base, width in ((0, 576), (64 * 576, 8)):
        a, b = base + sc * width, base + dc * width
        expected[dr, b:b + width] = source[sr, a:a + width]


@unittest.skipIf(torch is None, "CPU PyTorch is required")
class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(812)
        self.device = SimpleNamespace(
            page_size=64, bytes_per_page_padded=37440,
            kv_buffer=[torch.from_numpy(self.random_rows()) for _ in range(2)],
        )

    def random_rows(self):
        return self.rng.integers(0, 256, (8, 37440), dtype=np.uint8)

    def pool(self, pages, requests):
        # Exactly one clean row per layer forces sealed pages through MemorySSD.
        pool = TieredC4HostPool(config={"ddr_rows_per_layer": requests + 1},
                                device_pool=self.device, num_host_pages=pages,
                                max_requests=requests)
        self.addCleanup(pool.destroy)
        return pool

    def scatter(self, n):
        return self.rng.choice(8 * 64, n, replace=False).tolist()

    def plan(self, sources, destinations):
        # Poison both the unused suffix of each row and the padded request.
        width = max(map(len, sources)) + 1
        shape = (len(sources) + 1, width)
        src = torch.full(shape, -1, dtype=torch.int64)
        dst = torch.full(shape, -1, dtype=torch.int32)
        for r, (s, d) in enumerate(zip(sources, destinations)):
            self.assertEqual(len(s), len(d))
            src[r, :len(s)] = torch.as_tensor(s, dtype=src.dtype)
            dst[r, :len(d)] = torch.as_tensor(d, dtype=dst.dtype)
        return dict(miss_src=src, miss_dst=dst,
                    miss_count=torch.tensor([len(s) for s in sources] + [width + 1],
                                            dtype=torch.int32),
                    num_real_reqs=torch.tensor([len(sources)], dtype=torch.int32))

    def check_fill(self, pool, plan, pairs):
        for layer, buf in enumerate(self.device.kv_buffer):
            dest = self.random_rows()
            expected = dest.copy()
            for src, dst in pairs:
                copy_slot(buf.numpy(), src, expected, dst)
            pool.fill_misses(layer_id=layer, device_buffer=torch.from_numpy(dest), **plan)
            # Includes scales, untouched destinations and the final 64 bytes of each row.
            np.testing.assert_array_equal(dest, expected)

    def test_one_slot_per_request(self):
        for n in (63, 64, 65, 128):
            with self.subTest(requests=n):
                pool = self.pool(n, n)
                pages = pool.alloc_page(n)
                starts = pages[::64][self.rng.permutation(n).tolist()]
                src, dst = self.scatter(n), self.scatter(n)
                pool.backup_from_device_all_layer(self.device, starts, torch.tensor(src))
                self.assertEqual(pool.stats()["open_pages"], n)
                self.assertEqual(pool.stats()["written_blocks"], 0)
                plan = self.plan(starts[:, None].tolist(), [[i] for i in dst])
                self.check_fill(pool, plan, list(zip(src, dst)))
                self.assertEqual(pool.free(pages), n * 64)
                self.assertEqual(pool.available_size(), n * 64)

    def test_mixed_lengths_and_cross_chunk_backup(self):
        lengths = [63, 64, 65, 128]
        pool = self.pool(6, len(lengths))
        pages = [pool.alloc(n) for n in lengths]
        slots = torch.cat([page[:n] for page, n in zip(pages, lengths)])
        src, dst = self.scatter(len(slots)), self.scatter(len(slots))
        # 320 records in one call crosses the adapter's 256-record chunk.
        pool.backup_from_device_all_layer(self.device, slots, torch.tensor(src))
        order = [self.rng.permutation(n).tolist() for n in lengths]
        targets = torch.tensor(dst).split(lengths)
        plan = self.plan([p[o].tolist() for p, o in zip(pages, order)],
                         [t[o].tolist() for t, o in zip(targets, order)])
        self.check_fill(pool, plan, list(zip(src, dst)))
        self.assertGreater(pool.stats()["read_blocks"], 0)
        self.assertEqual(pool.stats()["open_pages"], 2)
        for page in pages:
            pool.free(page)
        self.assertEqual(pool.available_size(), 6 * 64)

    def test_empty_and_duplicate_plans(self):
        pool = self.pool(1, 1)
        self.check_fill(pool, self.plan([[], []], [[], []]), [])
        padded = self.plan([[-1]], [[-1]])
        padded["num_real_reqs"].zero_()
        self.check_fill(pool, padded, [])
        pages = pool.alloc(1)
        pool.backup_from_device_all_layer(self.device, pages[:1], torch.tensor([127]))
        slot = pages[0].item()
        self.check_fill(pool, self.plan([[slot], [], [slot]], [[63], [], [64]]),
                        [(127, 63), (127, 64)])
        # Repeated sources are legal. Two writes to the same destination are not.
        plan = self.plan([[slot], [slot]], [[6], [6]])
        self.expect_rejection(pool, plan)
        pool.free(pages)

    def expect_rejection(self, pool, plan):
        dest = self.random_rows()
        expected = dest.copy()
        with self.assertRaises(ValueError):
            pool.fill_misses(layer_id=0, device_buffer=torch.from_numpy(dest), **plan)
        np.testing.assert_array_equal(dest, expected)

    def test_stale_plan_after_reallocation(self):
        pool = self.pool(1, 1)
        old = pool.alloc(64)
        pool.backup_from_device_all_layer(self.device, old, torch.arange(64))
        stale = self.plan([[old[63].item()]], [[255]])
        self.check_fill(pool, stale, [(63, 255)])
        self.assertIsNone(pool.alloc(1))
        pool.free(old)
        new = pool.alloc(64)
        self.assertNotEqual(old[0].item(), new[0].item())
        pool.backup_from_device_all_layer(self.device, new, torch.arange(64, 128))
        self.expect_rejection(pool, stale)
        self.expect_rejection(pool, self.plan([[new[0].item(), old[63].item()]], [[1, 2]]))
        self.check_fill(pool, self.plan([[new[63].item()]], [[255]]), [(127, 255)])
        pool.free(new)


if __name__ == "__main__":
    unittest.main()
