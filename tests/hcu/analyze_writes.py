"""Validate client.log and latency.csv and write summary.csv and rounds.csv.

Run offline in a trusted results directory. These checks establish successful
client I/O and readback only. Restoring SSD contents is a separate operation.
Each denominator sums timed round durations, excluding the readback gaps.
GiB_s uses each disk's own span. contrib_GiB_s and TOTAL use the common wall.
TOTAL latencies pool independent 4 MiB batches. P50 is the median, P95/P99
use nearest rank. all_batch_pct excludes the gaps between stream submissions.
"""
import argparse
import csv
import math
import re
import statistics
from pathlib import Path

BDF = r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]"
ROUNDS, REPS, QUEUES, WIDTH, PAGE = 4, 64, 2, 512, 4096
STEP = QUEUES * WIDTH
PAGES = STEP * REPS
EXPECTED = "disk,round,rep,first,count,start_ns,end_ns,write_ns".split(",")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def slot_id(text):
    if not re.fullmatch("[0-9]+", text) or int(text) >= 2**32:
        raise ValueError(f"invalid slot {text!r}")
    return int(text)


def read_targets(lines, expected):
    check([s for s in lines if s.startswith("CLOSED")] == ["CLOSED rc=0"] and
          lines[-1] == "CLOSED rc=0", "no unique successful close")
    check(not any(s.startswith(("FAIL", "ERROR")) for s in lines), "client reported an error")
    targets = {}
    bdfs = set()
    for line in lines:
        if not line.startswith("TARGET "):
            continue
        m = re.fullmatch(rf"TARGET disk=([0-9]+) index=([0-9]+) bdf=({BDF}) "
                         r"cpu=([0-9]+) first_block=([0-9]+)", line, re.I)
        check(m, f"invalid target {line}")
        disk, index, address, cpu, block = m.groups()
        disk = slot_id(disk)
        check(disk not in targets and address.lower() not in bdfs, f"duplicate target {line}")
        check(0 < int(block) <= 2**64 - PAGES * ROUNDS, f"invalid window {line}")
        bdfs.add(address.lower())
        targets[disk] = (int(index), int(cpu))

    nd = len(targets)
    check(1 <= nd <= 4, "expected one to four targets")
    check({idx for idx, cpu in targets.values()} == set(range(nd)), "target index mapping")
    check(len({cpu for idx, cpu in targets.values()}) == nd, "worker CPU collision")
    hcu = [s for s in lines if s.startswith("HCU ")]
    check(len(hcu) == 1 and re.fullmatch(
        rf"HCU {BDF} streams={nd} arena_bytes=[1-9][0-9]* pages_per_disk={ROUNDS * PAGES}",
        hcu[0], re.I), "HCU or stream count")
    check(hcu[0].split()[1].lower() not in bdfs, "HCU listed as SSD")
    if expected is not None:
        check(len(expected) == nd and set(expected) == set(targets), "unexpected or duplicate slots")
        return {disk: targets[disk] for disk in expected}
    return targets


def load_batches(path, slots):
    batches = {(r, d): [] for r in range(1, ROUNDS + 1) for d in slots}
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        check(next(reader, None) == EXPECTED, "unexpected latency.csv header")
        for line, values in enumerate(reader, 2):
            check(len(values) == len(EXPECTED) and all(re.fullmatch("[0-9]+", x) for x in values),
                  f"bad fields at line {line}")
            d, r, i, first, count, start, end, ns = map(int, values)
            seq = batches.get((r, d))
            check(seq is not None and i == len(seq) and i < REPS, f"bad disk/round/rep at line {line}")
            check(first == (r - 1) * PAGES + i * STEP and count == STEP, f"page range at line {line}")
            check(0 < start < end and end - start == ns, f"bad clock at line {line}")
            check(not seq or seq[-1][1] <= start, f"overlap on SSD{d} at line {line}")
            seq.append((start, end))
    for key, seq in batches.items():
        check(len(seq) == REPS, f"incomplete round/disk {key}")
    return batches


def audit_client(lines, slots, batches):
    def records(prefix):
        return [s for s in lines if s.startswith(prefix)]

    nd = len(slots)
    n = ROUNDS * REPS
    qid_lines = [f"disk={d} QID{q} W={n * WIDTH} R={n * WIDTH} flush={n} SQ=CQ={3 * n}"
                 for d in slots for q in (1, 2)]
    check(sorted(records("disk=")) == sorted(qid_lines), "per-QID command or doorbell counts")
    verified, walls = [], []
    last_end = 0
    for r in range(1, ROUNDS + 1):
        start = min(batches[r, d][0][0] for d in slots)
        end = max(batches[r, d][-1][1] for d in slots)
        check(start >= last_end, f"round {r} overlaps prior round")
        last_end = end
        walls.append(f"WALL round={r} disks={nd} bytes={nd * PAGES * PAGE} wall_ns={end-start}")
        verified.extend(f"VERIFIED disk={d} round={r} pages={PAGES} total={r * PAGES}" for d in slots)
    check(records("WALL ") == walls, "client WALL differs from batch timestamps or page counts")
    check(sorted(records("VERIFIED ")) == sorted(verified), "missing or duplicate verified readback")


def overlap(seqs):
    # Integrate the time with one active timed batch on every disk.
    events = sorted((t, delta) for seq in seqs for a, b in seq for t, delta in ((a, 1), (b, -1)))
    active = total = prev = 0
    for t, delta in events:
        if active == len(seqs):
            total += t - prev
        active += delta
        prev = t
    return total


def summarize(rounds, batches, targets):
    slots = list(targets)
    wall = all_span = all_batch = start_skew = end_skew = 0
    for r in rounds:
        seqs = [batches[r, d] for d in slots]
        starts = [seq[0][0] for seq in seqs]
        ends = [seq[-1][1] for seq in seqs]
        wall += max(ends) - min(starts)
        all_span += max(0, min(ends) - max(starts))
        all_batch += overlap(seqs)
        start_skew = max(start_skew, max(starts) - min(starts))
        end_skew = max(end_skew, max(ends) - min(ends))
    check(0 <= all_batch <= all_span <= wall, "overlap accounting")
    rows = []
    for d in [*slots, "TOTAL"]:
        ds = slots if d == "TOTAL" else [d]
        seqs = [batches[r, disk] for r in rounds for disk in ds]
        span = wall if d == "TOTAL" else sum(s[-1][1] - s[0][0] for s in seqs)
        us = sorted((b - a) / 1000 for seq in seqs for a, b in seq)
        pages = len(us) * STEP
        mib = pages * PAGE / 2**20
        idx, cpu = targets.get(d, ("", ""))

        def pct(p):
            return us[math.ceil(p * len(us)) - 1]

        rows.append(dict(
            round=rounds[0] if len(rounds) == 1 else "ALL", disk=d, index=idx, cpu=cpu,
            disks=len(slots), samples=len(us), pages=pages, MiB=mib, span_ns=span, wall_ns=wall,
            GiB_s=round(mib * 1e9 / span / 1024, 6), MiB_s=round(mib * 1e9 / span, 3),
            IOPS=round(pages * 1e9 / span, 1), contrib_GiB_s=round(mib * 1e9 / wall / 1024, 6),
            contrib_MiB_s=round(mib * 1e9 / wall, 3), contrib_IOPS=round(pages * 1e9 / wall, 1),
            mean_us=round(statistics.mean(us), 3), p50_us=round(statistics.median(us), 4),
            p95_us=pct(.95), p99_us=pct(.99), max_us=us[-1],
            start_skew_us=start_skew / 1000, end_skew_us=end_skew / 1000,
            all_span_ns=all_span, all_span_pct=round(100 * all_span / wall, 4),
            all_batch_ns=all_batch, all_batch_pct=round(100 * all_batch / wall, 4)))
    return rows


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(directory, slots=None):
    lines = (directory / "client.log").read_text(encoding="utf-8").strip().splitlines()
    targets = read_targets(lines, slots)
    batches = load_batches(directory / "latency.csv", targets)
    audit_client(lines, targets, batches)
    rounds = range(1, ROUNDS + 1)
    summary = summarize(rounds, batches, targets)
    per_round = [row for r in rounds for row in summarize([r], batches, targets)]
    save(directory / "summary.csv", summary)
    save(directory / "rounds.csv", per_round)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", metavar="RUN_DIR", type=Path)
    parser.add_argument("--slots", nargs="+", type=slot_id,
                        help="require this exact set of disk IDs and report in the given order")
    args = parser.parse_args()
    try:
        summary = analyze(args.run_dir, args.slots)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    for row in summary:
        print(row["disk"], "GiB/s", row["GiB_s"], "contrib", row["contrib_GiB_s"],
              "4MiB us mean/p50/p95/p99/max", *(row[k] for k in ("mean_us", "p50_us", "p95_us", "p99_us", "max_us")))
    t = summary[-1]
    print("wall ns", t["wall_ns"], "overlap % span/batch", t["all_span_pct"], t["all_batch_pct"],
          "worst start skew us", t["start_skew_us"])


if __name__ == "__main__":
    main()
