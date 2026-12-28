"""CPU simulation of DirectStorage, including both batched read queues."""

import unittest
import zlib
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from mflashkv import hicache_direct as direct
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

if __package__:
    from .test_hicache import MemoryQueue, Pool, config, slots
    from .test_stage import CpuScatter, group, submit, transfer
    from .test_stage import Pool as StagePool
else:  # python -m unittest discover -s tests/hicache
    from test_hicache import MemoryQueue, Pool, config, slots
    from test_stage import CpuScatter, group, submit, transfer
    from test_stage import Pool as StagePool


class PagePool(StagePool):
    def __init__(self, width):
        super().__init__(width=width)
        self.size = len(self.kv_buffer) * self.page_size

    def get_data_page(self, index, flat=True):
        return self.kv_buffer[index // self.page_size].flatten()

    def set_from_flat_data_page(self, index, page):
        self.get_data_page(index).copy_(page)


class Reader:
    def __init__(self, queue):
        self.queue = queue
        self.reads = []
        self.corrupt = False
        self.close = Mock()

    def read_pages_into(self, data, offsets):
        self.reads.append(list(offsets))
        data.copy_(self.queue.disk[offsets].flatten())
        if self.corrupt:
            data[-1] ^= 1  # Damage only the padding in the final 4 KiB block.
        return data


class DirectTest(unittest.TestCase):
    def setUp(self):
        self.queue = MemoryQueue()
        self.queue.read_into = Mock(wraps=self.queue.read_into)
        self.ddr, self.hbm = Reader(self.queue), Reader(self.queue)
        self.scatter = CpuScatter()
        self.scatter.crc32 = Mock(
            side_effect=lambda checks: [
                zlib.crc32(data[start : start + size].numpy())
                for data, start, size in checks
            ]
        )
        cuda = SimpleNamespace(
            current_device=lambda: 0,
            device=nullcontext,
            stream=nullcontext,
            Stream=Mock,
        )
        cpu = SimpleNamespace(
            cuda=cuda,
            uint8=torch.uint8,
            empty=lambda size, *, device, dtype: torch.empty(size, dtype=dtype),
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(direct, "torch", cpu))
        stack.enter_context(patch.object(direct, "install_controller_hook"))
        stack.enter_context(patch.object(direct, "Scatter", return_value=self.scatter))
        self.host = stack.enter_context(
            patch("mflashkv.host.HostStorage", return_value=self.ddr)
        )
        self.hcu = stack.enter_context(
            patch.object(direct, "HcuStorage", return_value=self.hbm)
        )

    def backend(self, **options):
        params = {
            "device": 0,
            "library": "hcu",
            "scatter_library": "copy",
            "host_read_qid": 3,
            **options,
        }
        cfg = config(library="host", direct=params)
        backend = direct.DirectStorage(cfg, storage=self.queue)
        self.addCleanup(backend.close)
        return backend

    def seed(self, **options):
        backend = self.backend(**options)
        # Distinct page widths occupy two blocks and one block respectively.
        self.pools = {
            PoolName.DEEPSEEK_V4_C4: PagePool(2052),
            PoolName.SWA: PagePool(36),
        }
        anchor = Pool(0)
        pools = group(kv=anchor, **self.pools)
        pools.layout = "page_first_direct"
        backend.register_mem_pool_host(pools)
        self.expected, self.requests = {}, []
        for name, pool in self.pools.items():
            backend.register_mem_host_pool_v2(pool, name)
            for i, row in enumerate(pool.kv_buffer):
                row.copy_(
                    (
                        torch.arange(row.numel()).reshape_as(row)
                        + i * 19
                        + pool.item_bytes
                    )
                    % 251
                    + 1
                )
            write = PoolTransfer(
                name, keys=list("abc"), host_indices=slots(pool, 6, 2, 4)
            )
            self.assertEqual(backend.batch_set_v2([write]), {name: [True] * 3})
            expected = torch.full_like(pool.kv_buffer, 0xEF)
            expected[[1, 2, 7]] = pool.kv_buffer[[4, 2, 6]]
            self.expected[name] = expected
            pool.kv_buffer.fill_(0xEF)
            self.requests.append(
                PoolTransfer(name, keys=list("cba"), host_indices=slots(pool, 1, 2, 7))
            )
        self.assertEqual(
            backend.batch_set_v1(list("abc"), slots(anchor, 0, 1, 2)), [True] * 3
        )
        return backend

    def read(self, backend):
        result = backend.batch_get_v2(self.requests)
        self.assertEqual(result, {name: [True] * 3 for name in self.pools})
        for name, pool in self.pools.items():
            self.assertTrue(torch.equal(pool.kv_buffer, self.expected[name]))

    def test_ddr_gather_same_offsets_and_no_stage(self):
        backend = self.seed(route="host")
        self.read(backend)
        self.host.assert_called_once_with(
            library="host",
            first_block=4096,
            block_count=64,
            index=0,
            qid=3,
            writable=False,
        )
        self.assertEqual(self.ddr.reads, [[4, 5, 2, 3, 0, 1, 8, 7, 6]])
        self.assertFalse(self.hbm.reads)
        self.queue.read_into.assert_not_called()
        self.scatter.crc32.assert_not_called()
        self.assertEqual(backend._stage.used, 0)

    def test_direct_gather_mirrors_and_scatters_to_both_pools(self):
        backend = self.seed(min_bytes=9 * 4096)
        self.read(backend)
        self.assertEqual(self.hcu.call_args.kwargs["qid"], 1)
        self.assertFalse(self.hcu.call_args.kwargs["writable"])
        self.assertEqual(self.hbm.reads, [[4, 5, 2, 3, 0, 1, 8, 7, 6]])
        self.assertFalse(self.ddr.reads)
        self.queue.read_into.assert_not_called()
        self.scatter.crc32.assert_called_once()
        loads = [transfer(p, [7, 1], [5, 3]) for p in self.pools.values()]
        for pool in self.pools.values():
            pool.kv_buffer.zero_()
        submit(backend.mflashkv_prepare_load(loads, 2), 2)
        self.assertEqual(self.scatter.calls, 1)
        for name, pool in self.pools.items():
            self.assertEqual(pool.fallback_calls, 0)
            for layer, buf in enumerate(pool.buffers):
                self.assertTrue(
                    torch.equal(buf[[5, 3]], self.expected[name][[7, 1], layer, 0])
                )
        backend.clear()
        self.assertEqual(backend._stage.used, 0)
        self.assertFalse(backend.exists("a"))

    def test_small_batch_uses_ddr_and_corrupt_padding_retries_on_writer(self):
        backend = self.seed(min_bytes=9 * 4096 + 1)
        self.ddr.corrupt = True
        with self.assertLogs("mflashkv.hicache_direct", "ERROR") as logs:
            self.read(backend)
        self.assertIn("CRC mismatch", logs.output[0])
        self.assertEqual(len(self.ddr.reads), 1)
        self.assertFalse(self.hbm.reads)
        self.assertEqual(self.queue.read_into.call_count, 6)
        self.assertEqual(backend._stage.used, 0)

    def test_persistent_corruption_invalidates_whole_hash(self):
        backend = self.seed(route="host")
        name = PoolName.SWA
        self.queue.disk[backend.block_offsets("c", name)[0], 1] ^= 1
        with self.assertLogs("mflashkv", "ERROR"):
            result = backend.batch_get_v2([self.requests[1]])
        self.assertFalse(result[name][0])
        self.assertTrue((self.pools[name].kv_buffer[1] == 0xEF).all())
        self.assertFalse(backend.exists("c"))
        self.assertTrue(backend.exists("b"))
        self.assertEqual(backend._stage.used, 0)

    def test_bad_direct_read_clears_old_slots_before_retry(self):
        backend = self.seed()
        self.read(backend)
        self.assertGreater(backend._stage.used, 0)
        self.hbm.corrupt = True
        with self.assertLogs("mflashkv.hicache_direct", "ERROR") as logs:
            self.read(backend)
        self.assertIn("CRC mismatch", logs.output[0])
        self.assertEqual(backend._stage.used, 0)
        self.assertEqual(self.queue.read_into.call_count, 6)

    def test_qid_conflict_rejected_before_open(self):
        for qid in (1, 2):
            with (
                self.subTest(qid=qid),
                self.assertRaisesRegex(ValueError, "independent"),
            ):
                self.backend(host_read_qid=qid)
        self.host.assert_not_called()
        self.hcu.assert_not_called()
        self.assertTrue(self.queue.closed)

    def test_partial_open_releases_host_queues(self):
        self.hcu.side_effect = OSError("open failed")
        with self.assertRaisesRegex(OSError, "open failed"):
            self.backend()
        self.ddr.close.assert_called_once()
        self.assertTrue(self.queue.closed)

    def test_close_is_idempotent_after_hcu_error(self):
        backend = self.backend()
        self.hbm.close.side_effect = OSError("close failed")
        with self.assertRaisesRegex(OSError, "close failed"):
            backend.close()
        self.assertTrue(self.queue.closed)
        backend.close()
        self.ddr.close.assert_called_once()
        self.hbm.close.assert_called_once()

    def test_host_reader_close_error_still_releases_writer(self):
        backend = self.backend()
        self.ddr.close.side_effect = OSError("host close failed")
        with self.assertRaisesRegex(OSError, "host close failed"):
            backend.close()
        self.assertTrue(self.queue.closed)
        self.hbm.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
