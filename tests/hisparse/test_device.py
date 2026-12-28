"""Offline checks for the optional device-only decode path."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from mflashkv.device_c4 import DeviceC4HostPool, _dimensions

ROOT = Path(__file__).resolve().parents[2]
SRT = Path(
    os.environ.get(
        "MFLASHKV_SGLANG_SRT",
        ROOT.parent.parent / "outputs/hcu-clone/hisparse-plan/sglang/srt",
    )
)


@unittest.skipIf(torch is None, "PyTorch required")
class DeviceContract(unittest.TestCase):
    def test_config(self):
        for budget, rows in [(128, 170), (256, 341)]:
            cfg = dict(
                backend="hcu_memory", ddr_budget_mib_per_dp=budget, ssd_budget_mib_per_dp=420
            )
            self.assertEqual(_dimensions(cfg, 512, 21, 5, 512), (rows, 5, 2560))
            for bad in (
                dict(backend="memory"),
                dict(backend="external"),
                dict(max_open_pages=4),
                dict(ddr_rows_per_layer=100),
                dict(ssd_budget_mib_per_dp=419),
                dict(physical=True),
                dict(ddr_budget_mib_per_dp=1),
            ):
                with self.assertRaises(ValueError):
                    _dimensions({**cfg, **bad}, 512, 21, 5, 512)

    def test_launch_does_not_read_plan_values(self):
        pool = DeviceC4HostPool.__new__(DeviceC4HostPool)
        pool._dev = [torch.empty(1)]
        pool.device = torch.device("cpu")
        pool.layer_num = 1
        pool._state = NS(capacity=8)
        pool._lib = NS(mf_device_fill=Mock(return_value=0))
        pool._ptr = object()
        pool._strict = True
        pool._stream = lambda: 1234
        plan = dict(
            layer_id=0,
            device_buffer=pool._dev[0],
            miss_src=torch.empty((2, 4), dtype=torch.int64),
            miss_dst=torch.empty((2, 4), dtype=torch.int32),
            miss_count=torch.empty(2, dtype=torch.int32),
            num_real_reqs=torch.empty(1, dtype=torch.int32),
        )
        with (
            patch.object(torch.Tensor, "item", side_effect=AssertionError),
            patch.object(torch.Tensor, "tolist", side_effect=AssertionError),
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError),
        ):
            pool.fill_misses(**plan)
        args = pool._lib.mf_device_fill.call_args.args
        self.assertEqual(args[2:7], tuple(x.data_ptr() for x in list(plan.values())[1:]))
        self.assertEqual(args[-4:], (2, 4, True, 1234))
        for bad in (
            dict(miss_dst=plan["miss_src"]),
            dict(device_buffer=torch.empty(1)),
            dict(layer_id=-1),
            dict(num_real_reqs=plan["miss_count"]),
            dict(miss_src=plan["miss_src"].T),
            dict(miss_count=plan["miss_count"][:1]),
        ):
            with self.assertRaises(ValueError):
                pool.fill_misses(**{**plan, **bad})
        pool._lib.mf_device_fill.assert_called_once()


@unittest.skipUnless(SRT.is_dir(), "set MFLASHKV_SGLANG_SRT to the original image srt")
class DeviceOverlay(unittest.TestCase):
    def test_isolated_device_path(self):
        spec = importlib.util.spec_from_file_location(
            "device_overlay", ROOT / "examples/hcu/hisparse_device_overlay.py"
        )
        overlay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(overlay)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "device"
            overlay.build(SRT, out)
            runner = (out / overlay.base.RUNNER).read_text(encoding="utf8")
            self.assertIn('check_backend("decode", "full")', runner)
            self.assertIn('check_backend("prefill", "disabled")', runner)
            self.assertIn('!= "hcu_memory"', runner)
            coordinator = (out / overlay.base.COORDINATOR).read_text(encoding="utf8")
            self.assertIn("DeviceC4HostPool(", coordinator)
            self.assertIn("finish_event.wait(self.decode_producer_stream)", coordinator)
            self.assertIn("skip_io=self._mf_tiered or self.skip_io", coordinator)
            self.assertIn("self.mem_pool_host.fill_misses(", coordinator)
            self.assertNotIn("TieredC4HostPool(", coordinator)
            with self.assertRaises(FileExistsError):
                overlay.build(SRT, out)


if __name__ == "__main__":
    unittest.main()
