"""CPU-only checks for the multi-stream BatchFlush accounting."""
import csv
import tempfile
import unittest
from pathlib import Path

import analyze_writes as writes


def fixture(directory):
    # Two interleaved streams, with different spans and a gap between rounds.
    log = [
        "HCU 0000:A0:00.0 streams=2 arena_bytes=548421632 pages_per_disk=262144",
        "TARGET disk=4294967295 index=1 bdf=0000:AB:00.0 cpu=7 first_block=4294967296",
        "TARGET disk=0 index=0 bdf=0000:ac:00.0 cpu=6 first_block=10",
    ]
    slots = (4294967295, 0)
    with (directory / "latency.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(writes.EXPECTED)
        for r in range(1, 5):
            for i in range(64):
                for disk, offset, duration in [(slots[0], 0, 10000), (slots[1], 4000, 12000)]:
                    start = r * 5000000 + i * 20000 + offset
                    writer.writerow([disk, r, i, ((r - 1) * 64 + i) * 1024, 1024,
                                     start, start + duration, duration])
            log.append(f"WALL round={r} disks=2 bytes=536870912 wall_ns=1276000")
            for disk in slots:
                log.append(f"VERIFIED disk={disk} round={r} pages=65536 total={r * 65536}")
    for disk in slots:
        for qid in [2, 1]:
            log.append(f"disk={disk} QID{qid} W=131072 R=131072 flush=256 SQ=CQ=768")
    log.append("CLOSED rc=0")
    (directory / "client.log").write_text("\n".join(log) + "\n")


class TestWrites(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        fixture(self.run_dir)

    def test_accounting(self):
        first, second, total = writes.analyze(self.run_dir)
        self.assertEqual([first["disk"], second["disk"]], [4294967295, 0])
        self.assertEqual(first["span_ns"], 4 * 1270000)
        self.assertEqual(second["span_ns"], 4 * 1272000)
        self.assertEqual(total["wall_ns"], 4 * 1276000)
        self.assertEqual(total["all_span_ns"], 4 * 1266000)
        self.assertEqual(total["all_batch_ns"], 4 * 64 * 6000)
        self.assertAlmostEqual(total["GiB_s"], 2e9 / total["wall_ns"], places=6)
        self.assertAlmostEqual(first["contrib_GiB_s"], total["GiB_s"] / 2, places=5)
        self.assertEqual((total["p50_us"], total["p95_us"], total["p99_us"]), (11, 12, 12))
        with (self.run_dir / "rounds.csv").open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 12)
        ordered = writes.analyze(self.run_dir, [0, 4294967295])
        self.assertEqual(ordered[0]["disk"], 0)
        for slots in ([0], [0, 0], [0, 10]):
            with self.assertRaises(ValueError):
                writes.analyze(self.run_dir, slots)

    def test_invalid_run(self):
        for name, old, new in [
            ("client.log", "CLOSED rc=0", "CLOSED rc=2"),
            ("client.log", "disk=4294967295 index", "disk=4294967296 index"),
            ("client.log", "first_block=10", "first_block=0"),
            ("client.log", "0000:ac:00.0", "0000:ab:00.0"),
            ("client.log", "flush=256", "flush=255"),
            ("client.log", "VERIFIED", "MISSING"),
            ("client.log", "wall_ns=1276000", "wall_ns=1275000"),
            ("latency.csv", "5000000,5010000", "5000000,5010001"),
            ("latency.csv", "5020000,5030000", "5000001,5010001"),
            ("latency.csv", ",1,0,0,1024,", ",1,1,0,1024,"),
        ]:
            with self.subTest(change=new):
                path = self.run_dir / name
                original = path.read_text()
                self.assertIn(old, original)
                path.write_text(original.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    writes.analyze(self.run_dir)
                self.assertFalse((self.run_dir / "summary.csv").exists())
                path.write_text(original)


if __name__ == "__main__":
    unittest.main()
