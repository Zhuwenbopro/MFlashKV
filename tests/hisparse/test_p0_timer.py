"""CPU checks for isolated measurement, no HCU or installed SGLang required."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[2]
SRT = Path(os.environ.get("MFLASHKV_SGLANG_SRT",
                          ROOT.parent.parent / "outputs/hcu-clone/hisparse-plan/sglang/srt"))
EXAMPLES = ROOT / "examples/hcu"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES/(name+".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


probe = load("hisparse_p0_overlay")
timer = load("hisparse_p0_timer")


class Probes(unittest.TestCase):
    def test_burst(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = timer.Wave(Path(tmp)/"rank0.jsonl", True)
            self.assertFalse(w.start("bench-four-B256-b4-r1-i2"))
            self.assertFalse(w.start("trace-four-B256-b4-r1-i2"))
            self.assertFalse(w.start("verify-four-B256-b4-r1-i2"))
            group = "coarse-four-B256-b4-r1"
            a, b = group+"-i0", group+"-i1"
            self.assertTrue(w.start(a))
            self.assertTrue(w.start(b))
            with self.assertRaises(RuntimeError):
                w.start("bench-other")
            r = w.begin(0, 4)
            w.plan(r)
            w.end(r)
            w.finish(a)
            self.assertFalse(w.path.exists())
            w.finish(b)
            row = json.loads(w.path.read_text())
            self.assertEqual(row["group"], group)
            self.assertEqual(len(row["rows"]), 1)
            self.assertEqual(row["rows"][0]["active"], 2)
            self.assertFalse(w.active)

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_deferred_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = timer.Wave(Path(tmp)/"rank0.jsonl", True)
            with patch.object(torch.cuda, "Event") as event, patch.object(torch.cuda, "synchronize") as sync:
                event.return_value.elapsed_time.return_value = 1.25
                rid = "detail-four-B128-b4-r1-i0"
                w.start(rid)
                r = w.begin(0, 4)
                w.plan(r)
                r["markers"][2].record()
                r["miss"] = 3
                w.end(r)
                sync.assert_not_called()
                w.finish(rid)
                sync.assert_called_once()
                row = json.loads(w.path.read_text())["rows"][0]
                self.assertEqual(row["refill_event_us"], 1250)
                self.assertEqual(row["plan_event_us"], 1250)

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_instrumented_agrees_with_baseline(self):
        from mflashkv import tiered_c4, sglang_hisparse
        tg, hg = dict(vars(tiered_c4)), dict(vars(sglang_hisparse))
        if hasattr(tiered_c4.TieredC4Pool, 'timed_read'):
            # Already transformed in the isolated experimental copy.
            instrumented = sglang_hisparse.TieredC4HostPool
        else:
            exec(probe.pool(Path(tiered_c4.__file__).read_text(encoding="utf8")), tg)
            exec(probe.host(Path(sglang_hisparse.__file__).read_text(encoding="utf8")), hg)
            hg['TieredC4Pool'] = tg['TieredC4Pool']
            instrumented = hg['TieredC4HostPool']
        rng = np.random.default_rng(776)
        buf = torch.from_numpy(rng.integers(0, 256, (8, 37440), dtype=np.uint8))
        device = NS(page_size=64, bytes_per_page_padded=37440, kv_buffer=[buf])
        for detail in (False, True):
            for rows in (2, 7):
                hosts = [cls(config=dict(ddr_rows_per_layer=rows), device_pool=device,
                             num_host_pages=5, max_requests=1)
                         for cls in (sglang_hisparse.TieredC4HostPool, instrumented)]
                for h in hosts:
                    slots = h.alloc_page(5)
                    h.backup_from_device_all_layer(device, slots, torch.arange(len(slots)))
                for s in [[0,1,63,64,150,255,274,64], [266,0,300,283], [], [260,61,11,300]]:
                    dest = [torch.zeros_like(buf), torch.zeros_like(buf)]
                    src = slots[torch.tensor(s, dtype=torch.long)]
                    args = dict(layer_id=0, miss_src=src[None,:],
                                miss_dst=torch.arange(len(s),dtype=torch.int32)[None,:],
                                miss_count=torch.tensor([len(s)]), num_real_reqs=torch.tensor(1))
                    hosts[0].fill_misses(device_buffer=dest[0], **args)
                    r = dict(detail=detail, markers=[Mock() for _ in range(4)])
                    hosts[1].timed_fill(r, device_buffer=dest[1], **args)
                    self.assertTrue(torch.equal(*dest))
                    self.assertEqual(hosts[0].stats(), hosts[1].stats())
                    self.assertEqual(r.get("ssd",0)+r.get("ddr",0),len(s))
                    if s:
                        self.assertEqual(r.get("blocks",0)>0, rows==2)
                        self.assertGreaterEqual(r["read_ns"], r.get("fetch_ns",0))
                for h in hosts:
                    h.destroy()

    @unittest.skipUnless(SRT.is_dir(), "requires pinned 0.5.18 SRT")
    def test_build(self):
        ab = load("hisparse_ab_overlay")
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/"overlay"
            ab.build(SRT, dst, native_torch_pin=True)
            source = (dst/ab.base.COORDINATOR).read_text(encoding="utf8")
            timed = probe.coordinator(source)
            compile(timed,"coordinator","exec")
            self.assertEqual(timed.count("timer.end(rec)"),1)
            self.assertIn("timer.finish(str(req.rid))", timed)
            self.assertIn("if timing:", timed)
            with self.assertRaises(ValueError):
                probe.coordinator(source.replace("swap_in_fn(", "changed("))
