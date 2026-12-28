"""Exercise the private locality sampler and offline analysis without hardware."""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SRT = Path(os.environ.get("MFLASHKV_SGLANG_SRT",
                          ROOT.parent.parent / "outputs/hcu-clone/hisparse-plan/sglang/srt"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples/hcu" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


local = load("hisparse_locality")
overlay = load("hisparse_locality_overlay")
ab = load("hisparse_ab_overlay")


class Positions(unittest.TestCase):
    def test_inverse_join_preserves_logical_positions_and_flat_batch_offsets(self):
        # Logical compressed indices, returned physical slots, plan destinations.
        raw = [6, 4, 99, -1, 901, 702, 600, -1, 702, 901, -9999, -1]
        data = overlay._local_positions(raw, 100, 3, 2, 20, {0, 21}, 1, 1)
        self.assertEqual(data, dict(topk_pos=[6, 4, 99], hbm_miss_pos=[4, 6], ssd_miss_pos=[6]))
        with self.assertRaises(RuntimeError):
            overlay._local_positions(raw, 99, 3, 2, 20, None, 0, 0)
        with self.assertRaises(RuntimeError):
            overlay._local_positions(raw, 100, 3, 2, 20, {20, 21}, 2, 2)

    def test_layout_boundaries_and_retention(self):
        self.assertEqual(local.same_blocks([0, 6, 7, 62, 63, 64, 65]), 5)
        sets = [{1, 2}, {2, 3}, {1, 2}, set(), set(), set(), {1}, {1}]
        layout = Counter()
        pairs = [Counter() for _ in range(7)]
        local.accumulate(layout, pairs, sets, length=10)
        self.assertEqual((layout["items"], layout["same_blocks"]), (8, 5))
        self.assertEqual((layout["prev"], layout["keep7"]), (6, 4))
        self.assertEqual(layout["peak_group_blocks"], 3)
        pair = local.overlap(pairs[0])
        self.assertEqual((pair["overlap_pct"], pair["random_pct"]), (50, 20))
        self.assertIsNone(local.overlap(pairs[3])["overlap_pct"])


class Tensor(np.ndarray):
    def expand_as(self, other):
        return np.broadcast_to(self, other.shape)

    def cpu(self):
        return self


class Host:
    class Pool:
        def _fetch(self, *args):
            pass

    def __init__(self):
        self._pool = self.Pool()
        self.counters = Counter()

    def stats(self):
        return self.counters.copy()

    def fill_misses(self, **kwargs):
        self._pool._fetch(0, {"one-block": [(0, 4), (1, 6)]}, None, None)
        self.counters.update(ddr_hits=0, ssd_misses=2, read_blocks=1)


@unittest.skipUnless(SRT.is_dir(), "set MFLASHKV_SGLANG_SRT to tested SRT directory")
class Generated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as temp:
            src, dst = Path(temp) / "ab", Path(temp) / "local"
            ab.build(SRT, src, native_torch_pin=True)
            before = {p: p.read_bytes() for p in src.rglob("*.py")}
            overlay.build(src, dst)
            if len(before) != 4 or any(p.read_bytes() != contents for p, contents in before.items()):
                raise AssertionError("generated A/B overlay changed")
            source = (dst / ab.base.COORDINATOR).read_text(encoding="utf-8")
        cls.source = source[source.index("import json as _ab_json"):source.index("class HiSparseCoordinator:")]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.torch = NS(
            distributed=NS(get_rank=lambda: 0),
            cuda=NS(is_current_stream_capturing=lambda: False),
            stack=lambda xs, dim: np.stack(xs, axis=dim).view(Tensor),
            cat=lambda xs, dim: np.concatenate(xs, axis=dim).view(Tensor),
        )
        env = dict(torch=self.torch)
        exec(self.source, env)
        self.trace = env["_ABTrace"]

    def collect(self, memory):
        trace = self.trace(self.path, 0, 0, Host(), memory, 4, 8)
        req = NS(req_pool_idx=5, rid="local-test", origin_input_ids=range(400), output_ids=[0, 1])
        trace.start(NS(req_pool_idx=5, rid="bench-ignore"))
        self.assertFalse(trace.active)
        trace.start(req)
        # The padded row carries invalid counts and destinations. The active row
        # also retains invalid columns after the end of the plan.
        for layer in (0, 1, 0, 1):
            counts = np.array([2, 12345])
            raw = np.array([[6, 4, 99, 30], [-999] * 4])
            locs = np.array([[900, 800, 998, 23], [-1] * 4])
            dst = np.array([[800, 900, -99, -99], [-1] * 4])
            io = trace.fill(miss_count=counts) if memory else None
            trace.record(layer, np.array([5, 5]), np.array([100, 0]), locs, counts,
                         np.array([1]).view(Tensor), io, raw, dst)
            raw[:] = locs[:] = dst[:] = counts[:] = -1
        trace.finish(req)
        return trace

    def test_native_ignores_padding_and_extra_forward(self):
        trace = self.collect(False)
        data = local.evaluate(self.path, layers=2)
        self.assertEqual([d["kind"] for d in data["layout"]], ["topk", "hbm_miss"])
        self.assertEqual(data["layout"][0]["items"], 8)
        self.assertEqual(data["layout"][1]["items"], 4)
        self.assertEqual(data["requests"][0]["steps"], 1)
        self.assertEqual(data["requests"][0]["scheduled"], 2)
        layer = json.loads(trace.path.read_text().splitlines()[1])
        self.assertEqual(layer["hbm_miss_pos"], [4, 6])
        self.assertIsNone(layer["ssd_miss_pos"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            local.evaluate(self.path, layers=3)

    def test_memoryssd_true_fetch_and_single_request(self):
        trace = self.collect(True)
        data = local.evaluate(self.path, layers=2)
        self.assertEqual(data["layout"][2]["items"], 4)
        self.assertEqual(data["layout"][2]["same_blocks"], 2)
        self.assertEqual(data["layout"][2]["keep7"], 2)  # Two distinct positions across both layers.
        self.assertEqual(data["layout"][2]["overlap_pct"], 100)
        io = trace.fill(miss_count=[2])
        self.assertEqual(trace._io_rows([2], io), [[0, 2, 1]])
        self.assertEqual(io[1], [(0, 1)])
        with self.assertRaisesRegex(RuntimeError, "shared"):
            trace._io_rows([1, 1], io)

    def test_graph_capture_is_rejected(self):
        trace = self.trace(self.path, 0, 0, Host(), False, 4, 8)
        self.torch.cuda.is_current_stream_capturing = lambda: True
        with self.assertRaisesRegex(RuntimeError, "eager-only"):
            trace.record(*([None] * 9))


if __name__ == "__main__":
    unittest.main()
