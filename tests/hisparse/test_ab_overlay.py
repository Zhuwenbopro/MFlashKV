"""Exercise generated A/B code on CPU. MFLASHKV_SGLANG_SRT overrides the lab snapshot."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixtures = load(Path(__file__).with_name("test_overlay.py"))
ab = load(fixtures.ROOT / "examples/hcu/hisparse_ab_overlay.py")


class Tensor(np.ndarray):
    def expand_as(self, other):
        return np.broadcast_to(self, other.shape)


class Host:
    class Pool:
        def _fetch(self, *args):
            self.read = True

    def __init__(self):
        self.counters = dict(ddr_hits=11, ssd_misses=12, read_blocks=13)
        self._pool = self.Pool()

    def stats(self):
        return self.counters.copy()

    def fill_misses(self, **kwargs):
        if len(kwargs["miss_count"]) > 1:
            self._pool._fetch(0, {"a": [(1, 3), (2, 5)], "b": [(3, 2)]}, None, None)
        self.counters.update(ddr_hits=12, ssd_misses=15, read_blocks=15)


class Trace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.torch = NS(
            distributed=NS(get_rank=lambda: 5),
            stack=lambda tensors, dim: np.stack(tensors, axis=dim),
            cat=Mock(side_effect=lambda tensors, dim: NS(cpu=lambda: np.concatenate(tensors, axis=dim))),
        )
        self.env = dict(torch=self.torch)
        exec(ab.TRACE_SOURCE, self.env)
        self.host = Host()
        self.trace = self.create()
        self.req = NS(req_pool_idx=1, rid="real-A", origin_input_ids=range(4000), output_ids=[3, 7])

    def create(self, tiered=False):
        return self.env["_ABTrace"](self.directory, 5, 5, self.host, tiered, 4, 8)

    def events(self, name):
        lines = self.trace.path.read_text(encoding="utf8").splitlines()
        return [row for row in map(json.loads, lines) if row["event"] == name]

    def test_native_async_snapshot_short_newest_padding_and_reuse(self):
        self.assertEqual(self.trace.path.name, f"hisparse-native-rank5-pid{os.getpid()}.jsonl")
        req2 = NS(req_pool_idx=2, rid="real-B", origin_input_ids=range(8), output_ids=[4])
        self.trace.start(self.req)
        self.trace.start(req2)
        locs = np.array([[2, 8, 4, 5], [0, -1, -1, -1], [-1] * 4])
        counts = np.array([2, 0, 4987])
        real = np.array([2]).view(Tensor)
        for layer in (0, 1, 0):
            self.trace.record(layer, np.array([1, 2, 1]), np.array([1000, 2, 999]),
                              locs, counts, real, None)
        locs[:] = counts[:] = real[:] = -1
        self.torch.cat.assert_not_called()
        self.assertEqual(self.trace.path.stat().st_size, 0)
        self.trace.finish(self.req)
        self.torch.cat.assert_called_once()
        rows = self.events("layer")
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["step"] for r in rows], [1, 1, 1, 1, 2, 2])
        for i, row in enumerate(rows):
            actual = (row["valid_topk"], row["hbm_hits"], row["miss_count"],
                      row["ddr_hits"], row["ssd_misses"], row["read_blocks"])
            self.assertEqual(actual, (1, 1, 0, 0, 0, 0) if i % 2 else (4, 2, 2, 2, 0, 0))
        self.req.rid = "reuse"
        self.trace.start(self.req)
        self.trace.finish(self.req)
        self.trace.finish(req2)
        self.assertEqual([(r["rid"], r["admission"], r["steps"]) for r in self.events("end")],
                         [("real-A", 1, 2), ("reuse", 3, 0), ("real-B", 2, 2)])

    def test_memory_delta_and_coalesced_multi_request_read(self):
        self.trace = self.create(True)
        io = self.trace.fill(miss_count=[3, 1, 888])
        self.assertTrue(self.host._pool.read)
        self.assertNotIn("_fetch", vars(self.host._pool))
        self.assertEqual(self.trace._io_rows([3, 1], io), [[1, 2, 1], [0, 1, 1]])
        self.assertEqual(self.trace._io_rows([4], io), [(1, 3, 2)])
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            self.trace._io_rows([3], io)
        with self.assertRaisesRegex(RuntimeError, "shared"):
            self.trace._io_rows([2, 2], io)
        self.host.fill_misses = Mock(side_effect=OSError("disk"))
        with self.assertRaises(OSError):
            self.trace.fill(miss_count=[3, 1])
        self.assertNotIn("_fetch", vars(self.host._pool))


@unittest.skipUnless(fixtures.SRT.is_dir(), "set MFLASHKV_SGLANG_SRT to the unmodified image srt")
class Generated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "paired"
            ab.build(fixtures.SRT, dest)
            files = {p.relative_to(dest).as_posix(): p.read_text(encoding="utf8")
                     for p in dest.rglob("*.py")}
        if set(files) != {ab.base.RUNNER, ab.base.COORDINATOR, ab.base.SCHEDULER, ab.base.PROCESSOR}:
            raise AssertionError("unexpected mount set")
        cls.coordinator = fixtures.load_methods(
            files[ab.base.COORDINATOR], "HiSparseCoordinator", "__init__", "_init_shared_index_prefetch",
            "_run_swap_in_kernel", "swap_in_selected_pages", "flush_ab_trace",
        )
        cls.runner = fixtures.load_methods(files[ab.base.RUNNER], "ModelRunner",
                                           "maybe_init_hisparse_coordinator")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = temp.name
        f = self.f = fixtures.Runtime()
        f.coordinator = self.coordinator
        f.setUp()
        f.cls._mf_ab = None
        f.torch.distributed.get_rank.return_value = 1
        exec(ab.TRACE_SOURCE, f.env)

    def test_native_enabled_disabled_and_bench(self):
        f = self.f
        args = NS(size=lambda dim: 2), None, None, 0
        disabled = f.create()
        self.assertFalse(hasattr(disabled, "_miss_count"))
        disabled.swap_in_selected_pages(*args)
        self.assertNotIn("miss_count", f.kernel.call_args.kwargs)
        coord = f.create(ab_trace=(self.directory, 1, 1))
        self.assertEqual(coord._miss_src.shape, (5, 128))
        trace = coord._mf_ab
        trace.record = Mock()
        trace.start(NS(rid="bench-123", req_pool_idx=1))
        coord.swap_in_selected_pages(*args)
        self.assertNotIn("miss_count", f.kernel.call_args.kwargs)
        trace.record.assert_not_called()
        req = NS(rid="trace-123", req_pool_idx=1, origin_input_ids=[2], output_ids=[])
        trace.start(req)
        coord.swap_in_selected_pages(*args)
        plan = f.kernel.call_args.kwargs
        self.assertFalse(plan["skip_io"])
        self.assertIn("miss_count", plan)
        trace.record.assert_called_once()
        f.host.fill_misses.assert_not_called()
        trace.finish(req)
        coord.swap_in_selected_pages(*args)
        self.assertNotIn("miss_count", f.kernel.call_args.kwargs)
        coord.flush_ab_trace()

    def test_tiered_keeps_plan_and_refill_for_bench(self):
        f = self.f
        coord = f.create({}, ab_trace=(self.directory, 1, 1))
        trace = coord._mf_ab
        trace.record = Mock()
        trace.start(NS(rid="bench-4", req_pool_idx=2))
        coord.swap_in_selected_pages(NS(size=lambda dim: 2), None, None, 0)
        self.assertTrue(f.kernel.call_args.kwargs["skip_io"])
        self.assertIn("miss_count", f.kernel.call_args.kwargs)
        f.host.fill_misses.assert_called_once()
        trace.record.assert_not_called()

    def test_runner_env_and_native_eager_guard(self):
        config = NS(top_k=128, device_buffer_size=1024, host_to_device_ratio=4,
                    swap_in_block_size=960, sparse_extra_config={})
        runner = NS(enable_hisparse=True, is_generation=True, is_draft_worker=False,
                    server_args=NS(enable_cp_cache_layer_split=False),
                    ps=NS(pp_size=1, tp_rank=4, dp_rank=4),
                    spec_algorithm=NS(is_speculative=lambda: False),
                    model_config=NS(hf_text_config=NS(index_topk=512)), tp_group=NS(cpu_group=None),
                    req_to_token_pool=self.f.requests, token_to_kv_pool_allocator=self.f.alloc,
                    device="cuda")
        env = dict(cuda_graph_fully_disabled=lambda: False, get_schedule=lambda: NS(enable_mixed_chunk=False),
                   get_memory=lambda: NS(disable_radix_cache=True, enable_hierarchical_cache=False),
                   get_parallel=lambda: NS(enable_dp_attention=False))
        exec(self.runner, env)
        create = Mock()
        with patch.dict("sys.modules", {
            "sglang.srt.managers.hisparse_coordinator": NS(
                HiSparseCoordinator=create, resolve_shared_index_layers=lambda **kw: None),
            "sglang.srt.mem_cache.sparsity": NS(parse_hisparse_config=lambda args: config),
            "sglang.srt.runtime_context": NS(get_disagg=lambda: NS(disaggregation_mode="null")),
        }), patch.dict(os.environ, {"MFLASHKV_AB_TRACE_DIR": ""}):
            init = env["maybe_init_hisparse_coordinator"]
            init(runner)
            self.assertIsNone(create.call_args.kwargs["ab_trace"])
            os.environ["MFLASHKV_AB_TRACE_DIR"] = self.directory
            with self.assertRaisesRegex(ValueError, "graph"):
                init(runner)
            env["cuda_graph_fully_disabled"] = lambda: True
            init(runner)
            self.assertEqual(create.call_args.kwargs["ab_trace"], (self.directory, 4, 4))


class NativePin(unittest.TestCase):
    def test_scope_and_address_check(self):
        old = object()
        common = NS(ALLOC_MEMORY_FUNCS={"cuda:1": old}, alloc_with_pin_memory=object(),
                    kernel_accessible_host_ptr=lambda buf: buf.alias)
        buf = NS(device="cuda:1", is_pinned=lambda: True, data_ptr=lambda: 123, alias=123)

        def construct(**kwargs):
            self.assertIs(common.ALLOC_MEMORY_FUNCS["cuda:1"], common.alloc_with_pin_memory)
            return NS(kv_buffer=[buf], pin_memory=True)

        env = dict(_is_hip=True, logger=Mock(), DeepSeekV4PagedHostPool=construct,
                   torch=NS(distributed=NS(get_rank=lambda: 1)))
        exec(ab.NATIVE_PIN_SOURCE, env)
        with patch.dict("sys.modules", {"sglang.srt.mem_cache.pool_host": NS(common=common)}):
            create = env["_ab_native_c4"]
            self.assertFalse(create(device_buffers=[buf]).pin_memory)
            self.assertIs(common.ALLOC_MEMORY_FUNCS["cuda:1"], old)
            buf.alias = 456
            with self.assertRaisesRegex(RuntimeError, "device-accessible"):
                create(device_buffers=[buf])
            self.assertIs(common.ALLOC_MEMORY_FUNCS["cuda:1"], old)


if __name__ == "__main__":
    unittest.main()
