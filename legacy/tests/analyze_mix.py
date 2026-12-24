"""Audit 5.11 mixed-I/O client logs and report host timings per batch.

Read normal.log, batchflush.log and fua.log from one folder. This checks the
client's plan and counters. Independent media verification and restoration
records belong to the supervisor. Timing percentiles are over batches, not
individual NVMe requests. P50 is the median, P95 and P99 use nearest rank.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

POLICIES = {"normal": 1, "batchflush": 3, "fua": 2}
SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1022, 1023, 1024, 1025, 1536, 2049)


def plan():
    for _ in range(32):
        yield "fill", "", "", "W", 8192
    for r in range(112):
        n = SIZES[(7 * r + 11) % len(SIZES)]
        for step, op in enumerate("WWWRWRRR" if r % 2 else "RWWRWRRR"):
            yield "mixed", r, step, op, n
    for _ in range(32):
        yield "verify", "", "", "R", 8192


def audit(policy, path):
    lines = path.read_text(encoding="ascii").splitlines()
    mode = POLICIES[policy]
    if len(lines) != 963:
        raise ValueError(f"{path} expected 960 batches and 3 footer lines, got {len(lines)} lines")
    # Pin totals separately from the sequence generator to detect plan drift.
    budget = 1011600 + (424 if mode == 3 else 0)
    writes = reads = flushes = hdp = 0
    batches = []
    for seq, (stage, r, step, op, n) in enumerate(plan(), 1):
        if op == "W":
            writes += n
        else:
            reads += n
        flush = int(mode == 3 and op == "W")
        flushes += flush
        waves = (n + 1022) // 1023
        hdp += waves + flush
        issued = writes + reads + flushes
        remaining = budget - issued
        wraps, tail = divmod(issued, 1024)
        phase = 1 ^ (wraps & 1)
        cid_wraps, cid = divmod(issued, 65535)
        prefix = (
            f"OK seq={seq} op={op} n={n} tail={tail} phase={phase} cid={cid} "
            f"remaining={remaining} hdp={hdp} host_us="
        )
        line = lines[seq - 1]
        if not line.startswith(prefix):
            raise ValueError(f"{path}:{seq} invalid batch or counters, expected {prefix}<us>")
        raw = line[len(prefix):]
        if not raw.isdigit() or raw[0] == "0" or len(raw) > 19 or int(raw) >= 2**63:
            raise ValueError(f"{path}:{seq} expected positive integer microseconds")
        us = int(raw)
        batches.append(dict(policy=policy, mode=mode, seq=seq, stage=stage, round=r, step=step,
                            op=op, n=n, waves=waves, flush=flush, issued=issued, tail=tail,
                            phase=phase, cid=cid, remaining=remaining, hdp=hdp,
                            queue_wraps=wraps, cid_wraps=cid_wraps, host_us=us, over_100ms=int(us > 100000)))
    if (len(batches), writes, reads, remaining, hdp - flushes) != (960, 472347, 539253, 0, 1752):
        raise ValueError(f"{path} inconsistent plan totals")
    footer = [
        "session_open=0 close=0",
        "MFH_STOP confirmed",
        f"PASS MIX mode={mode} batches=960 writes={writes} reads={reads} flushes={flushes} "
        f"hdp={hdp} checks=0 graph=960",
    ]
    if lines[960:] != footer:
        raise ValueError(f"{path} invalid totals, session or STOP record")
    totals = dict(policy=policy, mode=mode, batches=len(batches), writes=writes, reads=reads,
                  flushes=flushes, commands=issued, hdp=hdp, queue_wraps=wraps, cid_wraps=cid_wraps,
                  over_100ms=sum(b["over_100ms"] for b in batches))
    return totals, batches


def summarize(batches, by_size=False):
    groups = defaultdict(list)
    keys = ("policy", "stage", "op") + (("n",) if by_size else ())
    for row in batches:
        groups[tuple(row[key] for key in keys)].append(row)
    for label, samples in groups.items():
        us = sorted(row["host_us"] for row in samples)
        count = len(us)
        yield dict(zip(keys, label), batches=count, pages=sum(row["n"] for row in samples),
                   p50_us=median(us), p95_us=us[(95 * count - 1) // 100],
                   p99_us=us[(99 * count - 1) // 100], max_us=us[-1],
                   max_seq=max(samples, key=lambda row: row["host_us"])["seq"],
                   over_100ms=sum(row["over_100ms"] for row in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    totals, batches = [], []
    for policy in POLICIES:
        total, rows = audit(policy, folder / f"{policy}.log")
        totals.append(total)
        batches.extend(rows)
    summary = list(summarize(batches))
    for name, data in (("totals", totals), ("batches", batches), ("summary", summary),
                       ("sizes", list(summarize(batches, by_size=True)))):
        with (folder / f"mix_{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    for total in totals:
        print("PASS " + " ".join(f"{k}={v}" for k, v in total.items()))
    print("Host batch latency in microseconds, P50 median, P95/P99 nearest rank")
    for row in summary:
        print(("{policy:10} {stage:6} {op} batches={batches} p50={p50_us} p95={p95_us} "
               "p99={p99_us} max={max_us} seq={max_seq} >100ms={over_100ms}").format(**row))


if __name__ == "__main__":
    main()
