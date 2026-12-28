"""Exercise the optional HBM byte oracle using real adapter calls on CPU."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from mflashkv.sglang_hisparse import TieredC4HostPool

    path = Path(__file__).resolve().parents[2] / "examples/hcu/hisparse_ab_verify.py"
    spec = importlib.util.spec_from_file_location("hisparse_ab_verify", path)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)


@unittest.skipIf(torch is None, "CPU PyTorch is required")
class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.ab = oracle.C4ABVerifier()

    def test_other_waves_do_not_touch_tensors(self):
        for rid in ("trace-0", "bench-1", "warmup"):
            self.ab.begin(rid)
            self.assertFalse(self.ab.active)
            self.ab.capture(None, None, None)
            self.ab.check(layer_id=None, device_buffer=None, miss_src=None,
                          miss_dst=None, miss_count=None, num_real_reqs=None)
            self.assertIsNone(self.ab.end(rid))
        self.assertEqual(self.ab.stats()["fill_calls"], 0)

    def setup_wave(self):
        self.ab.begin("verify-0")
        self.ab.begin("verify-1")
        rng = np.random.default_rng(89)
        self.device = SimpleNamespace(
            page_size=64, bytes_per_page_padded=37440,
            kv_buffer=[torch.from_numpy(rng.integers(0, 256, (4, 37440), dtype=np.uint8))
                       for _ in range(2)],
        )
        self.host = TieredC4HostPool(
            config={"backend": "memory", "ddr_rows_per_layer": 3},
            device_pool=self.device, num_host_pages=3, max_requests=2,
        )
        self.addCleanup(self.host.destroy)
        slots = self.host.alloc(132)
        # Force nonzero generations so the oracle must use the virtual IDs.
        self.host.free(slots)
        slots = self.host.alloc(132)
        physical = torch.from_numpy(rng.permutation(256)[:132])
        for part in (slice(0, 128), slice(128, 132)):
            self.ab.capture(self.device, slots[part], physical[part])
            self.host.backup_from_device_all_layer(self.device, slots[part], physical[part])
        for buf in self.device.kv_buffer:
            buf.fill_(0xAA)
        self.plan = dict(
            miss_src=torch.tensor([[slots[63], slots[6], slots[7]],
                                   [slots[64], slots[131], -1], [-1, -1, -1]]),
            miss_dst=torch.tensor([[127, 0, 91], [63, 190, -1], [-1, -1, -1]],
                                  dtype=torch.int32),
            miss_count=torch.tensor([3, 2, 999], dtype=torch.int32),
            num_real_reqs=torch.tensor([2], dtype=torch.int32),
        )

    def test_mixed_fill_and_release(self):
        self.setup_wave()
        for layer, buf in enumerate(self.device.kv_buffer):
            args = dict(layer_id=layer, device_buffer=buf, **self.plan)
            self.host.fill_misses(**args)
            self.ab.check(**args)
        self.assertGreater(self.host.stats()["read_blocks"], 0)
        self.assertGreater(self.host.stats()["ddr_hits"], 0)
        self.assertIsNone(self.ab.end("verify-0"))
        self.assertTrue(self.ab.active)
        self.plan["miss_count"][:2] = 0
        self.ab.check(layer_id=1, device_buffer=buf, **self.plan)
        result = json.loads(json.dumps(self.ab.end("verify-1")))
        self.assertFalse(self.ab.active)
        self.assertFalse(self.ab._reference)
        self.assertEqual(result["requests"], 2)
        self.assertEqual(result["captured_slots"], 2 * 132)
        self.assertEqual(result["fill_calls"], 3)
        self.assertEqual(result["checked_slots"], 10)
        self.assertEqual(result["checked_bytes"], 10 * 584)
        self.assertEqual(result["mismatches"], 0)
        self.assertEqual(result["by_layer"]["1"]["fill_calls"], 2)
        self.ab.begin("verify-2")
        self.assertEqual(self.ab.stats()["captured_slots"], 0)
        self.ab.end("verify-2")

    def test_corrupt_value_and_scale(self):
        self.setup_wave()
        buf = self.device.kv_buffer[1]
        args = dict(layer_id=1, device_buffer=buf, **self.plan)
        self.host.fill_misses(**args)
        # Slot 127 ends both contiguous sections on physical row 1.
        for end, field in ((64 * 576, r"value\[575\]"), (64 * 584, r"scale\[7\]")):
            buf[1, end - 1] ^= 1
            with self.assertRaisesRegex(RuntimeError, rf"layer=1 .*dst=127 {field} "):
                self.ab.check(**args)
            buf[1, end - 1] ^= 1
        self.assertEqual(self.ab.stats()["mismatches"], 2)
        self.plan["miss_src"][0, 0] = 2**34
        with self.assertRaisesRegex(RuntimeError, "missing C4 reference"):
            self.ab.check(**args)


if __name__ == "__main__":
    unittest.main()
