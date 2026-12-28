"""Race between prefix discovery, a competing write and hybrid pool reads."""

import io
import json
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from mflashkv import hicache_direct as direct
from mflashkv.hicache import MFlashKVStorage
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

if __package__:
    from .test_direct import PagePool
    from .test_hicache import MemoryQueue, Pool, config, slots
    from .test_multi_dp import options
    from .test_stripe import Disk
else:
    from test_direct import PagePool
    from test_hicache import MemoryQueue, Pool, config, slots
    from test_multi_dp import options
    from test_stripe import Disk


class StaleLookupTest(unittest.TestCase):
    def test_discovery_refreshes_only_joint_prefix_without_pinning(self):
        store = MFlashKVStorage(config(block_count=6), storage=MemoryQueue(6))
        self.addCleanup(store.close)
        page = torch.full((4096,), 17, dtype=torch.uint8)
        name = PoolName.DEEPSEEK_V4_C4
        pool = Pool(4096)
        store.register_mem_host_pool_v2(pool, name)
        t = PoolTransfer(name, keys=["a", "b"], host_indices=slots(pool, 0, 1))
        self.assertEqual(store.batch_set_v2([t]), {name: [True, True]})
        for key in "abcd":
            self.assertTrue(store.set(key, page))
        result = store.batch_exists_v2(list("abcd"), [PoolTransfer(name)])
        self.assertEqual(result.kv_hit_pages, 2)
        self.assertTrue(store.set("e", page))
        self.assertEqual(set(store._pages), set("abde"))
        # Cancel the prefetch. Neither a release nor a later read is required.
        for key in "fghij":
            self.assertTrue(store.set(key, page))
        self.assertEqual(set(store._pages), set("efghij"))

    def seed(self, *, single=False):
        cfg = options()
        cfg["block_count"] = 36 * (1 if single else 8)
        if single:
            cfg.update(active_dp_rank=5)
            cfg["direct"] = dict(device=5, qid=6, library="hcu", scatter_library="copy")
        cuda = SimpleNamespace(current_device=lambda: 5, device_count=lambda: 8,
                               device=nullcontext, stream=nullcontext, Stream=Mock)
        with (
            patch.object(direct, "torch", SimpleNamespace(cuda=cuda)),
            patch.object(direct, "Scatter"),
            patch.object(direct, "HcuStorage"),
            patch.object(direct, "install_controller_hook"),
            patch("mflashkv.proxy.ProxyStorage", Disk),
        ):
            store = direct.DirectStorage(config(rank=5, **cfg))
        self.addCleanup(store.close)
        self.store = store
        self.keys = [f"page-{i}" for i in range(18)]
        self.indices = torch.arange(18 * 4)
        anchor = Pool(0)
        anchor.size, anchor.data = 72, torch.empty((18, 0), dtype=torch.uint8)
        store.register_mem_host_pool_v2(anchor, PoolName.KV)
        self.pools, self.transfers = {}, []
        for i, name in enumerate((PoolName.DEEPSEEK_V4_C4, PoolName.DEEPSEEK_V4_C128)):
            pool = PagePool(2048)
            pool.size = 72
            pool.kv_buffer = torch.full((18, 2, 1, 2048), i + 1, dtype=torch.uint8)
            self.pools[name] = pool
            store.register_mem_host_pool_v2(pool, name)
            self.transfers.append(PoolTransfer(name, keys=self.keys, host_indices=self.indices))
        self.assertTrue(all(all(v) for v in store.batch_set_v2(self.transfers).values()))
        self.assertTrue(all(store.batch_set_v1(self.keys, self.indices)))
        self.assertEqual(store.batch_exists_v2(self.keys, self.transfers).kv_hit_pages, 18)
        store._storage.read_into = Mock(wraps=store._storage.read_into)
        store._hcu.read_pages_into = Mock()
        store._trace = io.StringIO()
        store._metrics = io.StringIO()
        for pool in self.pools.values():
            pool.kv_buffer.zero_()
            store._stage.insert(torch.ones(4096, dtype=torch.uint8), [(pool, 0, 0)])

    def assert_stale(self, missing):
        store = self.store
        before = store._blocks
        masks = store.batch_get_v2(self.transfers)
        self.assertEqual(masks, {name: [False] * 18 for name in self.pools})
        self.assertEqual(store._blocks, before)
        self.assertEqual(store._stage.used, 0)
        store._hcu.read_pages_into.assert_not_called()
        store._storage.read_into.assert_not_called()
        self.assertFalse(any(pool.kv_buffer.any() for pool in self.pools.values()))
        event = json.loads(store._trace.getvalue())
        self.assertEqual((event["op"], event["rank"], event["blocks"]), ("stale", 5, 0))
        self.assertEqual(event["hits"], {str(name): 0 for name in self.pools})
        self.assertEqual(event["missing"], dict(zip(self.pools, missing)))
        stats = [json.loads(line) for line in store._metrics.getvalue().splitlines()]
        self.assertEqual(
            [(r["pool"], r["missing"]) for r in stats if r.get("stale")],
            list(zip(self.pools, missing)),
        )
        for row in stats[-2:]:
            self.assertEqual((row["op"], row["pages"], row["hits"], row["bytes"],
                              row["blocks"]), ("get", 18, 0, 0, 0))

    def test_eighteen_to_thirteen_anchors_never_reads_the_remaining_sidecars(self):
        self.seed()
        self.assertTrue(self.store.set("other", torch.ones(5 * 4096, dtype=torch.uint8)))
        self.assertEqual(sum(self.store.batch_get_v1(self.keys, self.indices)), 13)
        self.assert_stale([5, 5])

    def test_one_missing_sidecar_after_v1_invalidates_even_a_complete_pool(self):
        self.seed()
        self.assertTrue(all(self.store.batch_get_v1(self.keys, self.indices)))
        self.assertTrue(self.store.set("other", torch.ones(4096, dtype=torch.uint8)))
        # A new backup has restored only the first component of the evicted key.
        name = self.transfers[0].name
        t = PoolTransfer(name, keys=self.keys[:1], host_indices=self.indices[:4])
        self.assertEqual(self.store.batch_set_v2([t]), {name: [True]})
        self.assert_stale([0, 1])

    def test_single_active_rank_preserves_partial_host_results(self):
        self.seed(single=True)
        self.assertTrue(self.store.set("other", torch.ones(5 * 4096, dtype=torch.uint8)))
        result = self.store.batch_get_v2(self.transfers)
        self.assertEqual([sum(mask) for mask in result.values()], [13, 13])
        self.assertEqual(self.store._storage.read_into.call_count, 26)
        self.assertEqual(json.loads(self.store._trace.getvalue())["op"], "host")
