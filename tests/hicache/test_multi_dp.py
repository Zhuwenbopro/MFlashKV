"""Eight independent HiCache workers sharing four simulated proxy-owned SSDs."""

import json
import tempfile
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from mflashkv import hicache_direct as direct
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

if __package__:
    from .test_direct import PagePool
    from .test_hicache import config, slots
else:
    from test_direct import PagePool
    from test_hicache import config, slots


def options():
    return dict(
        dp_size=8, qid=9, library="host", block_count=65 * 8 + 5,
        stripe_members=[
            dict(index=i, first_block=4096 + 16 * i, block_count=144,
                 socket_path=f"/private/{i}.sock")
            for i in range(4)
        ],
        direct=dict(devices=list(range(8)), qids=list(range(1, 9)),
                    library="hcu", scatter_library="scatter"),
    )


class MultiDpTest(unittest.TestCase):
    def setUp(self):
        self.device = 0
        self.disks = torch.zeros((4, 144, 4096), dtype=torch.uint8)
        self.fallbacks = []
        self.reads = {}
        self.fail = False
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cuda = SimpleNamespace(
            current_device=lambda: self.device, device_count=lambda: 8,
            device=nullcontext, stream=nullcontext, Stream=Mock,
        )
        cpu = SimpleNamespace(
            cuda=cuda, uint8=torch.uint8,
            empty=lambda size, *, device, dtype: torch.empty(size, dtype=dtype),
        )
        scatter = SimpleNamespace(
            crc32=lambda checks: [
                zlib.crc32(data[start:start + size].numpy())
                for data, start, size in checks
            ]
        )
        stack.enter_context(patch.object(direct, "torch", cpu))
        stack.enter_context(patch.object(direct, "install_controller_hook"))
        stack.enter_context(patch.object(direct, "Scatter", return_value=scatter))
        self.host = stack.enter_context(patch("mflashkv.host.HostStorage"))
        self.proxy = stack.enter_context(patch("mflashkv.proxy.ProxyStorage", side_effect=self.writer))
        self.hcu = stack.enter_context(patch.object(direct, "HcuStorage", side_effect=self.reader))

    def writer(self, *, index, socket_path, qid, writable, **kwargs):
        self.assertTrue(writable)
        self.assertEqual(qid, 9)
        self.assertEqual(socket_path, f"/private/{index}.sock")
        disk = self.disks[index]

        def read_into(data, *, offset):
            self.fallbacks.append(index)
            data.copy_(disk[offset:offset + len(data)])

        def write(data, *, offset):
            disk[offset:offset + len(data)].copy_(data)

        return SimpleNamespace(write=write, read_into=read_into, close=Mock())

    def reader(self, *, index, qid, device, first_block, block_count, writable, **kwargs):
        self.assertFalse(writable)
        self.assertEqual(first_block, 4096 + 16 * index)
        self.assertEqual(block_count, 144)

        def gather(data, offsets, *, peers, stripe_blocks):
            if self.fail:
                raise OSError("simulated read failure")
            self.assertEqual(stripe_blocks, 16)
            self.assertEqual([(p.index, p.qid, p.device) for p in peers],
                             [(i, qid, device) for i in range(4)])
            self.reads[device] = (qid, list(offsets))
            for row, b in zip(data.view(-1, 4096), offsets, strict=True):
                row.copy_(self.disks[b // 16 % 4, b // 64 * 16 + b % 16])
            return data

        return SimpleNamespace(read_striped_into=gather, index=index, qid=qid,
                               device=device, close=Mock())

    def backend(self, rank, cfg):
        self.device = rank
        worker = direct.DirectStorage(config(rank=rank, **cfg))
        self.addCleanup(worker.close)
        return worker

    def test_metadata_mode_only_applies_to_hcu_readers(self):
        for mode in ("copy", "kernel"):
            cfg = options()
            cfg["direct"]["host_read_qids"] = list(range(10, 18))
            if mode != "copy":
                cfg["direct"]["metadata_mode"] = mode
            self.hcu.reset_mock()
            self.host.reset_mock()
            self.backend(3, cfg)
            self.assertEqual([call.kwargs["metadata_mode"] for call in self.hcu.call_args_list], [mode] * 4)
            self.assertEqual(self.host.call_count, 4)
            for call in self.host.call_args_list:
                self.assertNotIn("metadata_mode", call.kwargs)

    def test_independent_host_readers_and_route_switch(self):
        cfg = options()
        route = self.root / "route"
        host_qids = list(range(17, 9, -1))
        cfg["direct"].update(host_read_qids=host_qids, route_file=str(route),
                             trace=str(self.root / "direct-{rank}.jsonl"))
        route.write_text("stripe-direct")
        calls = {}

        def host_reader(*, index, qid, first_block, block_count, writable, library):
            self.assertFalse(writable)
            self.assertEqual((first_block, block_count, library), (4096 + 16 * index, 144, "host"))

            def scatter(data, offsets, destinations):
                calls[qid, index] = list(zip(offsets, destinations, strict=True))
                data.view(-1, 4096)[destinations] = self.disks[index, offsets]

            return SimpleNamespace(read_pages_scatter=scatter, close=Mock())

        self.host.side_effect = host_reader
        workers = [self.backend(r, cfg) for r in range(8)]
        name = PoolName.DEEPSEEK_V4_C4
        jobs = []
        for w in workers:
            buf = PagePool(65 * 2048)
            w.register_mem_host_pool_v2(buf, name)
            row = buf.kv_buffer[0]
            row.view(65, 4096).copy_(torch.arange(65).view(-1, 1) + 1 + w.rank * 20)
            t = PoolTransfer(name, keys=["same-key"], host_indices=slots(buf, 0))
            self.assertEqual(w.batch_set_v2([t]), {name: [True]})
            jobs.append((row, row.clone(), t))

        def read(w):
            row, expected, t = jobs[w.rank]
            row.zero_()
            self.assertEqual(w.batch_get_v2([t]), {name: [True]})
            self.assertTrue(torch.equal(row, expected))

        with ThreadPoolExecutor(max_workers=8) as pool:
            for target in ("direct", "host", "direct"):
                route.write_text("stripe-" + target)
                list(pool.map(read, workers))
                self.assertTrue(all((w._stage.used > 0) == (target == "direct") for w in workers))
        self.assertFalse(self.fallbacks)
        self.assertEqual((self.host.call_count, self.hcu.call_count), (32, 32))
        for r, qid in enumerate(host_qids):
            events = [json.loads(line) for line in
                      (self.root / f"direct-{r}.jsonl").read_text().splitlines()]
            self.assertEqual([e["op"] for e in events], ["open", "direct", "host", "direct"])
            self.assertEqual((events[0]["qid"], events[0]["host_qid"]), (r + 1, qid))
            for i in range(4):
                self.assertEqual(calls[qid, i], [(b // 64 * 16 + b % 16, b - 65 * r)
                                                for b in range(65 * r, 65 * (r + 1))
                                                if b // 16 % 4 == i])

    def test_shared_disks_global_offsets_and_rank_local_clear(self):
        cfg = options()
        cfg["direct"]["trace"] = str(self.root / "direct-{rank}.jsonl")
        cfg["metrics_file"] = str(self.root / "stats-{rank}.jsonl")
        workers = [self.backend(r, cfg) for r in range(8)]
        name = PoolName.DEEPSEEK_V4_C4

        def run(w):
            # Partitions start off-stripe and have a nonzero remainder.
            pool = PagePool(65 * 2048)
            w.register_mem_host_pool_v2(pool, name)
            pool.kv_buffer[0].fill_(w.rank + 1)
            t = PoolTransfer(name, keys=["same-key"], host_indices=slots(pool, 0))
            self.assertEqual(w.batch_set_v2([t]), {name: [True]})
            return pool, t

        with ThreadPoolExecutor(max_workers=8) as pool:
            work = list(pool.map(run, workers))

            def read(w):
                buf, t = work[w.rank]
                buf.kv_buffer[0].zero_()
                self.assertEqual(w.batch_get_v2([t]), {name: [True]})
                self.assertTrue((buf.kv_buffer[0] == w.rank + 1).all())

            list(pool.map(read, workers))
        self.assertEqual(self.proxy.call_count, 32)
        self.assertEqual(self.hcu.call_count, 32)
        self.assertFalse(self.fallbacks)
        for r, w in enumerate(workers):
            offsets = list(range(r * 65, (r + 1) * 65))
            self.assertEqual(w.block_offsets("same-key", name), offsets)
            self.assertEqual(self.reads[r], (r + 1, offsets))
            events = [json.loads(line) for line in
                      (self.root / f"direct-{r}.jsonl").read_text().splitlines()]
            self.assertEqual([(e["op"], e["rank"]) for e in events],
                             [("open", r), ("direct", r)])
            self.assertEqual(events[0]["qid"], r + 1)
            self.assertEqual(sum(events[1]["disk_blocks"]), 65)
            for bad in (r * 65 - 1, (r + 1) * 65):
                data = torch.ones(4096, dtype=torch.uint8)
                with self.assertRaises(ValueError):
                    w._storage.write(data, offset=bad)
                with self.assertRaises(ValueError):
                    w._hcu.read_pages_into(data, [bad])
        workers[2].clear()
        self.assertEqual(workers[2]._free, [(130, 65)])
        self.assertEqual(workers[2]._stage.used, 0)
        self.assertGreater(workers[3]._stage.used, 0)
        self.assertEqual(workers[3].block_offsets("same-key", name)[0], 195)
        self.fail = True
        with self.assertLogs("mflashkv.hicache_direct", "ERROR"):
            read(workers[3])
        self.assertEqual(sorted(self.fallbacks), list(range(4)))
        self.host.assert_not_called()

    def test_bad_rank_map_rejected_before_claim(self):
        for update in (
            dict(device=0), dict(qid=1), dict(host_read_qid=10),
            dict(devices=None), dict(devices=[0] * 8), dict(devices=list(range(7))),
            dict(devices=[*range(7), 8]), dict(devices=[*range(7), True]),
            dict(qids=None), dict(qids=[1] * 8), dict(qids=list(range(1, 8))),
            dict(qids=[*range(1, 8), 9]), dict(qids=list(range(8))),
            dict(qids=[*range(1, 8), 161]), dict(trace="shared.jsonl"),
            dict(host_read_qids=None), dict(host_read_qids=[]),
            dict(host_read_qids=[10] * 8), dict(host_read_qids=list(range(10, 17))),
            dict(host_read_qids=[*range(10, 17), 2]), dict(host_read_qids=[*range(10, 17), 9]),
            dict(host_read_qids=[*range(10, 17), 161]), dict(host_read_qids=[*range(10, 17), True]),
            dict(qids=list(range(2, 9)) + [18], host_read_qids=[*range(10, 17), 1]),
        ):
            cfg = options()
            cfg["direct"].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.backend(0, cfg)
        for update in (dict(active_dp_rank=0), dict(qid=1), dict(qid=161), dict(host_read_qids=[]),
                       dict(metrics_file="stats.jsonl")):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.backend(0, {**options(), **update})
        cfg = options()
        cfg["stripe_members"][0]["host_read_qids"] = list(range(10, 18))
        with self.assertRaises(ValueError):
            self.backend(0, cfg)
        with self.assertRaises(ValueError):
            self.backend(0, {**options(), "active_dp_rank": 0,
                             "direct": dict(device=0, host_read_qids=[10])})
        for missing in (1, 4):
            cfg = options()
            for member in cfg["stripe_members"][:missing]:
                del member["socket_path"]
            with self.assertRaises(ValueError):
                self.backend(0, cfg)
        self.proxy.assert_not_called()
        self.host.assert_not_called()
        self.hcu.assert_not_called()

    def test_runtime_rank_and_permuted_queues(self):
        cfg = options()
        cfg["direct"]["devices"].reverse()
        cfg["direct"]["qids"] = [2, 3, 4, 5, 6, 7, 8, 1]
        runtime = SimpleNamespace(
            get_attention_dp_rank=lambda: 5, is_dp_attention_enabled=lambda: True
        )
        with patch.dict("sys.modules", {"sglang.srt.layers.dp_attention": runtime}):
            with self.assertRaisesRegex(ValueError, "does not own"):
                direct.DirectStorage(config(rank=None, **cfg))
            self.hcu.assert_not_called()
            self.device = 2
            worker = direct.DirectStorage(config(rank=None, **cfg))
            self.addCleanup(worker.close)
        self.assertEqual((worker.rank, worker._start), (5, 325))
        self.assertEqual([(h.device, h.qid) for h in worker._hcu.handles], [(2, 7)] * 4)

    def test_single_active_rank_keeps_full_extent(self):
        cfg = options()
        cfg.update(active_dp_rank=3)
        cfg["direct"] = dict(device=3, qid=1, library="hcu", scatter_library="scatter",
                             trace=self.root / "one.jsonl")
        inactive = self.backend(4, cfg)
        self.assertIsNone(inactive._storage)
        self.proxy.assert_not_called()
        self.hcu.assert_not_called()
        active = self.backend(3, cfg)
        self.assertEqual((active._start, active._capacity), (0, cfg["block_count"]))
        self.assertEqual([(h.device, h.qid) for h in active._hcu.handles], [(3, 1)] * 4)
        self.assertTrue(active.set("x", torch.tensor([7])))
        self.assertEqual(active.block_offsets("x"), [0])

    def test_partial_open_closes_only_new_readers_and_proxy_clients(self):
        handles = []

        def claim(**kwargs):
            if kwargs["index"] == 2:
                raise OSError("QID busy")
            h = self.reader(**kwargs)
            handles.append(h)
            return h

        clients = [Mock() for _ in range(4)]
        self.proxy.side_effect = clients
        self.hcu.side_effect = claim
        with self.assertRaisesRegex(OSError, "QID busy"):
            self.backend(7, options())
        self.assertEqual(len(handles), 2)
        for obj in handles + clients:
            obj.close.assert_called_once()
        self.host.assert_not_called()
