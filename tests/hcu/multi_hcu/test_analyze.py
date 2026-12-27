"""CPU-only checks for the eight-HCU, four-SSD trace analyzer."""
import csv
import tempfile
import unittest
from pathlib import Path

import analyze


def fixture(root, zero=False):
    # Stagger 32 links by 1 ms. Each runs for 64 ms, doubled on mixed round 2.
    # Separate rounds by idle time that must not enter bandwidth denominators.
    cards, disks = range(8), range(4)
    log = [f"HCU gpu={g} bdf=0000:1{g}:00.0 qid={g+1} streams=4 arena_bytes=1 pages_per_disk=32768"
           for g in cards]
    for d in disks:
        log.append(f"TARGET index={d} disk={d} bdf=0000:2{d}:00.0 first_block=4096 ns_lbas=4194304")
        for g in cards:
            log.append(f"OPEN gpu={g} disk={d} qid={g+1} bdf=0000:1{g}:00.0 cpu={8*d+g} "
                       f"first={4096+32768*g} pages=32768")
    phases = [("write", 1), ("mixed", 1), ("mixed", 2)] + [("cross", r) for r in range(1, 8)]
    totals = [{"W": 0, "R": 0} for _ in range(32)]
    with (root / "latency.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("phase,round,gpu,disk,qid,op,source,rep,pages,start_ns,end_ns".split(","))
        for epoch, (phase, r) in enumerate([("zero", 1)] if zero else phases, 1):
            tag = f"phase={phase} round={r}"
            log.append("BEGIN " + tag)
            mixed = phase == "mixed"
            pages = 16384 if mixed else 32768
            span = 128_000_000 if mixed and r == 2 else 64_000_000
            for i, counts in enumerate(totals):
                d, g = divmod(i, 8)
                writing = phase == "write" or (mixed and g % 2 != r % 2)
                op, batch = ("W", 512) if writing else ("R", 4096)
                shift = r if phase == "cross" else 2 if mixed and not writing else 0
                src = (g + shift) % 8
                reps = pages // batch
                for j in range(reps):
                    start = epoch * 10**9 + i * 10**6 + j * (span // reps)
                    writer.writerow([phase, r, g, d, g+1, op, src, j, batch, start, start + span // reps])
                counts[op] += pages
                log.append(f"VERIFIED {tag} gpu={g} disk={d} qid={g+1} op={op} source={src} "
                           f"pages={pages} W={counts['W']} R={counts['R']} flush={counts['W']//512}")
            log.append(f"WALL {tag} pages={pages*32} wall_ns={span+31_000_000}")
    (root / "client.log").write_text("\n".join(log + ["CLOSED rc=0", ""]))


class TestMultiHcu(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bandwidth_and_cross_reads(self):
        fixture(self.root)
        rows = analyze.analyze(self.root, require_log=True)
        self.assertEqual(len(rows), 3 * (8 + 4 + 1 + 32))
        totals = {x["phase"]: x for x in rows if x["scope"] == "total"}
        write = totals["write"]
        self.assertEqual(write["wall_ns"], 95_000_000)
        self.assertEqual(write["all_batch_ns"], 33_000_000)
        self.assertAlmostEqual(write["GiB_s"], 4 / .095, places=6)
        mixed = totals["mixed"]
        self.assertEqual(mixed["wall_ns"], 254_000_000)
        for op in ("read", "write"):
            self.assertAlmostEqual(mixed[op + "_GiB_s"], 2 / .254, places=6)
        gpu = next(x for x in rows if x["phase"] == "mixed" and x["scope"] == "gpu" and x["gpu"] == 0)
        self.assertAlmostEqual(gpu["write_GiB_s"], .25 / .088, places=6)
        self.assertAlmostEqual(gpu["read_GiB_s"], .25 / .152, places=6)
        self.assertAlmostEqual(gpu["contrib_GiB_s"], .5 / .254, places=6)
        self.assertEqual(totals["cross"]["wall_ns"], 7 * 95_000_000)
        with (self.root / "cross_matrix.csv").open(newline="") as src:
            matrix = list(csv.DictReader(src))
        self.assertEqual(len(matrix), 224)
        self.assertTrue(all(x["verified_log"] == "1" and x["pages"] == "32768" for x in matrix))
        self.assertEqual({(int(x["disk"]), int(x["reader"]), int(x["source"])) for x in matrix},
                         {(d, g, s) for d in range(4) for g in range(8) for s in range(8) if s != g})

    def test_zero_only(self):
        fixture(self.root, zero=True)
        rows = analyze.analyze(self.root, zero=True, require_log=True)
        disks = [x for x in rows if x["scope"] == "disk"]
        self.assertEqual(len(disks), 4)
        for row in disks:
            self.assertEqual(row["write_pages"], 0)
            self.assertAlmostEqual(row["read_GiB_s"], 1 / .071, places=6)
        self.assertFalse((self.root / "cross_matrix.csv").exists())

    def test_reject_invalid_trace(self):
        fixture(self.root)
        for file, old, new in [
            ("latency.csv", "cross,1,0,0,1,R,1,", "cross,1,0,0,1,R,0,"),
            ("latency.csv", "write,1,0,0,1,W,", "write,1,0,0,2,W,"),
            ("latency.csv", "1001000000,1002000000", "1000999999,1002000000"),
            ("client.log", "VERIFIED phase=cross", "MISSING phase=cross"),
            ("client.log", "flush=96", "flush=95"),
            ("client.log", "wall_ns=95000000", "wall_ns=94999999"),
            ("client.log", "CLOSED rc=0", "CLOSED rc=1"),
        ]:
            with self.subTest(change=old):
                path = self.root / file
                original = path.read_text()
                self.assertIn(old, original)
                path.write_text(original.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    analyze.analyze(self.root, require_log=True)
                self.assertFalse((self.root / "summary.csv").exists())
                path.write_text(original)


if __name__ == "__main__":
    unittest.main()
