"""Batch-level timer for isolated burst runs. No synchronization in the measured loop."""
from time import perf_counter_ns as now
import json
from pathlib import Path


class Wave:
    def __init__(self, path, tiered):
        self.path = Path(path).with_suffix(".p0")
        self.tiered = tiered
        self.active = set()
        self.group = None
        self.rows = []
        self.backups = []
        self.detail = False

    def start(self, rid):
        # Each client uses <arm>-...-i<index>. Warmup/bench/trace bypass all probes.
        group = rid.rsplit("-i", 1)[0]
        if self.active and self.group != group:
            raise RuntimeError("timing requires isolated bursts")
        if not rid.startswith(("coarse-", "detail-")):
            return False
        if rid in self.active:
            raise RuntimeError("duplicate timer admission")
        self.group = group
        self.detail = rid.startswith("detail-")
        self.active.add(rid)
        return True

    def begin(self, layer, padded):
        r = dict(layer=int(layer), padded=int(padded), active=len(self.active),
                 seq=len(self.rows), detail=self.detail)
        if self.detail:
            import torch
            r["markers"] = [torch.cuda.Event(enable_timing=True)
                            for _ in range(4 if self.tiered else 2)]
            r["markers"][0].record()
        r["t0"] = now()
        return r

    def plan(self, r):
        r["plan_ns"] = now() - r["t0"]
        if self.detail:
            r["markers"][1].record()

    def end(self, r):
        if self.detail and self.tiered and r.get("miss", 0):
            r["markers"][3].record()
        r["wall_ns"] = now() - r.pop("t0")
        self.rows.append(r)

    def backup(self, start, count):
        self.backups.append(dict(before=len(self.rows), n=int(count), wall_ns=now()-start))

    def finish(self, rid):
        if rid not in self.active:
            return False
        self.active.remove(rid)
        if self.active:
            return True
        # Only read events after the wave. Every marker is on the actual caller stream.
        if self.detail:
            import torch
            torch.cuda.synchronize()
            for r in self.rows:
                ev = r.pop("markers")
                r["plan_event_us"] = ev[0].elapsed_time(ev[1]) * 1000
                if self.tiered and r.get("miss", 0):
                    r["refill_event_us"] = ev[2].elapsed_time(ev[3]) * 1000
                    r["swap_event_us"] = ev[0].elapsed_time(ev[3]) * 1000
        with self.path.open("a", encoding="utf8") as f:
            json.dump(dict(group=self.group, tiered=self.tiered, rows=self.rows,
                           backups=self.backups), f, separators=(",", ":"))
            f.write("\n")
        self.rows.clear()
        self.backups.clear()
        self.group = None
        return True
