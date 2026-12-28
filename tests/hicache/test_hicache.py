"""CPU tests with SGLang installed. No driver, server, GPU or SSD needed."""

import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import torch
from mflashkv.hicache import MFlashKVStorage
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)


class MemoryQueue:
    def __init__(self, blocks=64):
        self.disk = torch.full((blocks, 4096), 0xFE, dtype=torch.uint8)
        self.fail = False
        self.closed = False

    def _view(self, tensor, offset):
        assert not self.closed and tensor.dtype == torch.uint8
        assert tensor.numel() and not tensor.numel() % 4096
        assert offset >= 0 and offset + tensor.numel() // 4096 <= len(self.disk)
        return self.disk[offset:].flatten()[: tensor.numel()]

    def write(self, tensor, *, offset):
        self._view(tensor, offset).copy_(tensor)
        if self.fail:
            raise OSError("write failed after DMA")

    def read_into(self, tensor, *, offset):
        tensor.copy_(self._view(tensor, offset))
        if self.fail:
            raise OSError("read failed after DMA")
        return tensor

    def close(self):
        self.closed = True


class Pool:
    def __init__(self, width, page_size=4, dtype=torch.uint8):
        self.size_per_token = width
        self.page_size = page_size
        self.size = page_size * 8
        data = torch.arange(width * 8, dtype=torch.int32).reshape(8, width)
        self.data = ((data % 241) + 1).to(dtype)

    def get_data_page(self, index, flat=True):
        return self.data[index // self.page_size]

    def get_dummy_flat_data_page(self):
        return torch.empty_like(self.data[0])

    def set_from_flat_data_page(self, index, page):
        self.data[index // self.page_size].copy_(page)


def config(rank=0, **extra):
    params = {
        "first_block": 4096,
        "block_count": 64,
        "writable": True,
        "interface_v1": 1,
    }
    params.update(extra)
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        dp_rank=rank,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=False,
        model_name="test",
        extra_config=params,
    )


def slots(pool, *pages):
    return torch.cat(
        [torch.arange(p * pool.page_size, (p + 1) * pool.page_size) for p in pages]
    )


class HiCacheTest(unittest.TestCase):
    def setUp(self):
        self.queue = MemoryQueue()

    def backend(self, **opts):
        storage = MFlashKVStorage(config(**opts), {}, storage=self.queue)
        self.addCleanup(storage.close)
        return storage

    def test_dp_rank_fallback_partitions_and_physical_offsets(self):
        runtime = SimpleNamespace(
            get_attention_dp_rank=lambda: 7, is_dp_attention_enabled=lambda: True
        )
        with patch.dict("sys.modules", {"sglang.srt.layers.dp_attention": runtime}):
            end = self.backend(rank=None, dp_size=8, block_count=63)
        start = self.backend(dp_size=8, block_count=63)
        self.assertTrue(start.set("x", torch.tensor([1])))
        self.assertTrue(end.set("x", torch.tensor([2])))
        self.assertEqual(start.block_offsets("x"), [0])
        self.assertEqual(end.block_offsets("x"), [49])
        self.assertEqual(start.get("x").item(), 1)
        self.assertEqual(end.get("x").item(), 2)
        self.assertTrue((self.queue.disk[56:] == 0xFE).all())

    def test_active_rank_only_and_dynamic_factory(self):
        from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory

        cfg = config(
            rank=1,
            dp_size=8,
            active_dp_rank=0,
            library="unused",
            socket_path="unused",
            backend_name="mflashkv",
            module_path="mflashkv.hicache",
            class_name="MFlashKVStorage",
        )
        inactive = StorageBackendFactory.create_backend("dynamic", cfg, Pool(1))
        self.addCleanup(inactive.close)
        self.assertFalse(inactive.set("x", torch.tensor([8])))
        self.assertFalse(inactive.exists("x"))
        self.assertIsNone(inactive.get("x"))
        active = self.backend(rank=0, dp_size=8, active_dp_rank=0)
        self.assertTrue(active.set("x", torch.ones(4096 * 9, dtype=torch.uint8)))
        self.assertEqual(active.block_offsets("x"), list(range(9)))

    def test_proxy_receives_global_range_and_rank_relative_offset(self):
        cfg = config(rank=3, dp_size=8, socket_path="test.sock")
        with patch("mflashkv.proxy.ProxyStorage", return_value=self.queue) as factory:
            storage = MFlashKVStorage(cfg, {})
        self.addCleanup(storage.close)
        factory.assert_called_once_with(
            socket_path="test.sock",
            library=None,
            first_block=4096,
            block_count=64,
            index=0,
            qid=2,
            writable=True,
        )
        self.assertTrue(storage.set("x", torch.tensor([7])))
        self.assertEqual(storage.block_offsets("x"), [24])
        self.assertEqual(self.queue.disk[24, 0].item(), 7)

    def test_reject_unsafe_configs(self):
        for opts in (
            {"rank": 8, "dp_size": 8},
            {"active_dp_rank": -1},
            {"rank": True},
            {"writable": 1},
            {"dp_size": 0},
            {"first_block": -1},
            {"block_count": 2, "dp_size": 8},
            {"first_block": 2**64 - 1},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.backend(**opts)
        for axis in ("tp_size", "pp_size", "attn_cp_size"):
            cfg = config()
            setattr(cfg, axis, 2)
            with self.assertRaises(ValueError):
                MFlashKVStorage(cfg, storage=self.queue)

    def test_full_pool_nonzero_bfloat16_and_metrics(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        storage = self.backend(metrics_file=str(Path(tmp.name) / "rank-{rank}.jsonl"))
        pool = Pool(2049, dtype=torch.bfloat16)
        storage.register_mem_pool_host(pool)
        expected = pool.data[[6, 2]].clone()
        self.assertEqual(
            storage.batch_set_v1(["a", "b"], slots(pool, 6, 2)), [True, True]
        )
        self.assertEqual(storage.block_offsets("a"), [0, 1])
        self.assertEqual(storage.block_offsets("b"), [2, 3])
        self.assertTrue((self.queue.disk[1, 2:] == 0).all())
        pool.data.zero_()
        self.assertEqual(
            storage.batch_get_v1(["b", "a"], slots(pool, 0, 5)), [True, True]
        )
        self.assertTrue(torch.equal(pool.data[[5, 0]], expected))
        self.assertEqual(storage.batch_exists(["a", "absent", "b"]), 1)
        path = Path(tmp.name) / "rank-0.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["op"] for r in rows], ["set", "get", "exists"])
        self.assertEqual([r["blocks"] for r in rows], [4, 4, 0])
        self.assertEqual([r["bytes"] for r in rows], [8196, 8196, 0])
        self.assertEqual([r["hits"] for r in rows], [2, 2, 1])

    def test_deepseek_v4_round_trip_and_noncontiguous_checkpoints(self):
        storage = self.backend()
        anchor = Pool(0, page_size=256)
        storage.register_mem_pool_host(
            SimpleNamespace(anchor_entry=SimpleNamespace(host_pool=anchor))
        )
        storage.register_mem_host_pool_v2(anchor, PoolName.KV)
        keys = ["a", "b", "c", "d", "e"]
        full = (
            PoolName.DEEPSEEK_V4_C4,
            PoolName.DEEPSEEK_V4_C4_INDEXER,
            PoolName.DEEPSEEK_V4_C128,
        )
        tails = (
            PoolName.SWA,
            PoolName.DEEPSEEK_V4_C4_STATE,
            PoolName.DEEPSEEK_V4_C4_INDEXER_STATE,
        )
        transfers, queries, expected = [], [], {}
        for i, name in enumerate(full + tails):
            pool = Pool(4101 + i, page_size=256 if name in full else 128)
            pool.data.add_(i)
            storage.register_mem_host_pool_v2(pool, name)
            # SWA has endpoints 2 and 5, states have 2, 3 and 4.
            which = (
                keys
                if name in full
                else (list("abde") if name == PoolName.SWA else list("abcd"))
            )
            pages = [5, 1, 7, 2, 0][: len(which)]
            expected[name] = pool.data[pages].clone()
            transfers.append(
                PoolTransfer(name, keys=which, host_indices=slots(pool, *pages))
            )
            query = PoolTransfer(name)
            if name in tails:
                query.hit_policy = PoolHitPolicy.TRAILING_PAGES
                query.keys = keys[-2:]
            queries.append(query)
        answer = storage.batch_set_v2(transfers)
        self.assertTrue(all(all(mask) for mask in answer.values()))
        self.assertEqual(storage.batch_exists(keys), 0)
        pos = slots(anchor, 5, 1, 7, 2, 0)
        self.assertTrue(all(storage.batch_set_v1(keys, pos)))
        self.assertEqual(storage.block_offsets("a"), [])
        self.assertNotEqual(
            storage.block_offsets("a", full[0]), storage.block_offsets("a", full[1])
        )
        hit = storage.batch_exists_v2(keys, queries)
        self.assertEqual(hit.restorable_prefix_pages, [1, 2])
        self.assertEqual(hit.kv_hit_pages, 2)
        self.assertEqual(hit.extra_pool_hit_pages[PoolName.SWA], 5)
        self.assertEqual(hit.extra_pool_hit_pages[tails[1]], 4)
        self.assertTrue(all(storage.batch_get_v1(keys, pos)))
        for t in transfers:
            pool = storage.registered_pools[t.name]
            pool.data.zero_()
            t.host_indices = slots(pool, *range(len(t.keys)))
        ok = storage.batch_get_v2(transfers)
        for t in transfers:
            self.assertTrue(all(ok[t.name]))
            pool = storage.registered_pools[t.name]
            self.assertTrue(torch.equal(pool.data[: len(t.keys)], expected[t.name]))
        missing = PoolTransfer(PoolName.DRAFT)
        self.assertEqual(storage.batch_exists_v2(keys, [missing]).kv_hit_pages, 0)

    def test_corrupt_sidecar_never_published(self):
        storage = self.backend()
        anchor, pool = Pool(0), Pool(4095)
        storage.register_mem_pool_host(anchor)
        storage.register_mem_host_pool_v2(pool, PoolName.SWA)
        t = PoolTransfer(PoolName.SWA, keys=["x"], host_indices=slots(pool, 3))
        self.assertFalse(storage.batch_set_v1(["x"], slots(anchor, 0))[0])
        self.assertEqual(storage.batch_set_v2([t])[t.name], [True])
        self.assertTrue(storage.batch_set_v1(["x"], slots(anchor, 0))[0])
        self.queue.disk[0, 101] ^= 1
        pool.data.zero_()
        with self.assertLogs("mflashkv.hicache", "ERROR"):
            self.assertEqual(storage.batch_get_v2([t])[t.name], [False])
        self.assertEqual(pool.data.sum().item(), 0)
        self.assertFalse(storage.exists("x"))
        self.assertEqual(storage.batch_exists_v2(["x"], [t]).kv_hit_pages, 0)

    def test_sglang_0518_hybrid_controller(self):
        """Exercise the installed backup and prefetch path without CUDA processes."""
        from sglang.srt.mem_cache import memory_pool_host as pools
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
            PrefetchOperation,
            StorageOperation,
        )

        if not hasattr(pools, "HostPoolGroup"):
            self.skipTest("specific to the SGLang 0.5.18 hybrid controller")
        backend = self.backend()
        ctl = HybridCacheController.__new__(HybridCacheController)
        ctl.storage_backend = backend
        ctl.prefetch_sync_queue = Queue()
        ctl.page_size = 256
        ctl.page_set_func = ctl._page_set_zero_copy
        ctl.page_get_func = ctl._page_get_zero_copy
        ctl.backup_skip = ctl.has_draft = False
        keys = ["a", "b", "c"]
        ctl.get_hash_str = lambda *args, **kwargs: keys
        anchor = pools.LogicalHostPool(4 * 256, 256, "page_first_direct")
        entries = [pools.PoolEntry(PoolName.KV, anchor, None, None, True)]
        full = (
            PoolName.DEEPSEEK_V4_C4,
            PoolName.DEEPSEEK_V4_C4_INDEXER,
            PoolName.DEEPSEEK_V4_C128,
        )
        states = (PoolName.DEEPSEEK_V4_C4_STATE, PoolName.DEEPSEEK_V4_C4_INDEXER_STATE)
        expected = {}
        # Bypass device pointer construction. Use the real host-pool serializers.
        for i, name in enumerate((*full, PoolName.SWA, *states)):
            cls = (
                pools.DeepSeekV4StateHostPool
                if name in states
                else pools.DeepSeekV4PagedHostPool
            )
            p = cls.__new__(cls)
            p.item_bytes = p.state_page_bytes = 1023 + i
            p.size = 1024
            p.slot_page_size = p.swa_page_size = p.page_size = 256
            p.layout, p.layer_num, p.dtype = "page_first_direct", 2, torch.uint8
            p.device, p.pin_memory = "cpu", False
            p.kv_buffer = torch.randint(1, 256, (4, 2, 1, p.item_bytes), dtype=p.dtype)
            expected[name] = p.kv_buffer.clone()
            entries.append(pools.PoolEntry(name, p, None, None))
        ctl.mem_pool_host = pools.HostPoolGroup(entries)
        backend.register_mem_pool_host(ctl.mem_pool_host)
        for e in entries:
            backend.register_mem_host_pool_v2(e.host_pool, e.name)

        def transfers(start):
            out = [
                PoolTransfer(
                    PoolName.SWA,
                    keys=["c"],
                    host_indices=torch.arange(start, start + 256),
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]
            out.extend(
                PoolTransfer(name, indices_from_pool=PoolName.KV) for name in full
            )
            out.extend(
                PoolTransfer(
                    name,
                    keys=["c"],
                    indices_from_pool=PoolName.SWA,
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
                for name in states
            )
            return out

        tokens = list(range(768))
        write = StorageOperation(
            torch.arange(768), tokens, hash_value=keys, pool_transfers=transfers(512)
        )
        ctl._page_backup(write)
        self.assertEqual(write.completed_tokens, len(tokens))
        self.assertEqual(
            sum(write.pool_storage_result.extra_pool_hit_pages.values()), 12
        )
        for e in entries[1:]:
            e.host_pool.kv_buffer.zero_()
        read = PrefetchOperation("probe", tokens, pool_transfers=transfers(768))
        read.hash_value, read.storage_hit_count = ctl._storage_hit_query(read)
        self.assertEqual(read.storage_hit_count, len(tokens))
        read.host_indices = torch.arange(256, 1024)
        ctl._page_transfer(read)
        self.assertEqual(ctl.prefetch_sync_queue.get_nowait().completed_tokens, 768)
        self.assertEqual(
            sum(ctl.prefetch_sync_queue.get_nowait().pool_hits.values()), 3
        )
        for e in entries[1:]:
            start = 0 if e.name in full else 2
            self.assertTrue(
                torch.equal(
                    e.host_pool.kv_buffer[start + 1 :], expected[e.name][start:3]
                )
            )

    def test_bad_indices_do_not_alias_other_host_pages(self):
        storage = self.backend()
        pool = Pool(43)
        storage.register_mem_pool_host(pool)
        for indices in (
            torch.arange(1, 5),
            torch.tensor([0, 1, 2, 4]),
            torch.arange(3),
            torch.arange(32, 36),
            torch.arange(-4, 0),
            torch.arange(4).float(),
        ):
            with (
                self.subTest(indices=indices),
                self.assertLogs("mflashkv.hicache", "ERROR"),
            ):
                self.assertEqual(storage.batch_set_v1(["x"], indices), [False])
        self.assertTrue((self.queue.disk == 0xFE).all())
        self.assertFalse(storage.exists("x"))

    def test_lru_eviction_dma_failure_and_clear(self):
        storage = self.backend(block_count=3)
        payload = torch.ones(4096, dtype=torch.uint8)
        self.assertTrue(storage.batch_set(["a", "b", "c"], [payload] * 3))
        self.assertTrue(torch.equal(storage.get("a"), payload))
        self.assertTrue(storage.set("d", payload))
        self.assertFalse(storage.exists("b"))
        self.assertEqual(storage.block_offsets("d"), [1])
        self.assertFalse(storage.set("too-big", payload.repeat(4)))
        self.queue.fail = True
        target = torch.zeros_like(payload)
        with self.assertLogs("mflashkv.hicache", "ERROR"):
            self.assertIsNone(storage.get("a", target))
            self.assertFalse(storage.set("a", payload * 4))
        self.assertEqual(target.sum().item(), 0)
        self.assertFalse(storage.exists("a"))
        self.queue.fail = False
        self.assertTrue(storage.set("new", payload.repeat(3)))
        self.assertEqual(storage.block_offsets("new"), [0, 1, 2])
        before = self.queue.disk.clone()
        storage.clear()
        self.assertFalse(storage.exists("new"))
        self.assertTrue(torch.equal(before, self.queue.disk))
        storage.close()
        self.assertTrue(self.queue.closed)
        self.assertFalse(storage.set("x", payload))


if __name__ == "__main__":
    unittest.main()
