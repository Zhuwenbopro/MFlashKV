"""Validate 5.12 device traces in normal.bin, batchflush.bin and fua.bin.

Each 48-byte record holds three 25 MHz wall-clock samples and six queue
fields. The I/O interval covers submit, wait and their scheduling. It cannot
measure internal SSD utilization. A gap extends from the previous io_end
to this io_begin, including preparation and scheduling. Only the first
batch of the session has no incoming gap. Overall and per-pass spans start
at the first begin and end at the last io_end of the respective interval.

The supervisor checks data integrity, device health, STOP and restoration
independently. This script validates the replay schedule and timestamps.
"""
import argparse
import csv
import struct
from collections import defaultdict, namedtuple
from pathlib import Path
from statistics import median

if __package__:
    from .analyze_mix import plan
else:
    from analyze_mix import plan


PASSES = {"normal": 64, "batchflush": 64, "fua": 1}
RECORD = struct.Struct("<QQQIIIIII")
SCHEDULE = tuple(plan())
HZ = 25_000_000
TICKS_PER_US = HZ // 1_000_000
PAGES_PER_GIB = 1 << 18
Batch = namedtuple("Batch", "seq stage op n begin io_begin io_end tail cid hdp gap")


def audit(policy, path):
    """Return checked records for one complete session, including pass boundaries."""
    count = PASSES[policy]
    size = count * 960 * RECORD.size
    if path.stat().st_size != size:
        raise ValueError(f"{path} expected {size} bytes, got {path.stat().st_size}")
    raw = path.read_bytes()
    if len(raw) != size:
        raise ValueError(f"{path} changed while reading")
    records = RECORD.iter_unpack(raw)
    if len(SCHEDULE) != 960:
        raise ValueError("expected 960 batches per pass")
    issued = hdp = 0
    previous = None
    batches = []
    for cycle in range(1, count + 1):
        writes = reads = flushes = waves = 0
        for stage, _, _, op, n in SCHEDULE:
            begin, start, end, seq, pages, write, tail, cid, bells = next(records)
            expected_seq = len(batches) + 1
            flush = int(policy == "batchflush" and op == "W")
            wave = (n + 1022) // 1023
            issued += n + flush
            hdp += wave + flush
            expected = (expected_seq, n, int(op == "W"), issued % 1024, issued % 65535, hdp)
            actual = (seq, pages, write, tail, cid, bells)
            if actual != expected:
                raise ValueError(f"{path} record {expected_seq} expected {expected}, got {actual}")
            if not (begin <= start < end) or (previous is not None and begin < previous):
                raise ValueError(f"{path} record {seq} invalid ticks {previous}, {begin}, {start}, {end}")
            gap = None if previous is None else start - previous
            batches.append(Batch(seq, stage, op, n, begin, start, end, tail, cid, hdp, gap))
            previous = end
            writes += n if write else 0
            reads += 0 if write else n
            waves += wave
            flushes += flush
        if (writes, reads, waves, flushes) != (472347, 539253, 1752, 424 if policy == "batchflush" else 0):
            raise ValueError(f"{path} pass {cycle} inconsistent plan totals")
    return batches


def latency(rows):
    # Use integer ticks through the percentile calculation. P50 uses the
    # median and P99 uses nearest rank. For subsets, group by the receiving
    # batch and never treat intervening batches as idle time.
    io = sorted(b.io_end - b.io_begin for b in rows)
    gaps = sorted(b.gap for b in rows if b.gap is not None)
    return dict(
        batches=len(io),
        io_s=sum(io) / HZ,
        io_p50_us=median(io) / TICKS_PER_US,
        io_p99_us=io[(99 * len(io) - 1) // 100] / TICKS_PER_US,
        io_max_us=io[-1] / TICKS_PER_US,
        io_max_seq=max(rows, key=lambda b: b.io_end - b.io_begin).seq,
        over_100ms=sum(t > HZ // 10 for t in io),
        gaps=len(gaps),
        gap_p99_us=gaps[(99 * len(gaps) - 1) // 100] / TICKS_PER_US if gaps else "",
        gap_max_us=gaps[-1] / TICKS_PER_US if gaps else "",
        gap_max_seq=max(rows, key=lambda b: -1 if b.gap is None else b.gap).seq if gaps else "",
    )


def interval(policy, rows):
    """Throughput counts data pages once in each direction and excludes Flush."""
    duration = rows[-1].io_end - rows[0].begin
    io = sum(b.io_end - b.io_begin for b in rows)
    writes = sum(b.n for b in rows if b.op == "W")
    reads = sum(b.n for b in rows if b.op == "R")
    flushes = sum(b.op == "W" for b in rows) if policy == "batchflush" else 0
    commands = writes + reads + flushes
    hdp = sum((b.n + 1022) // 1023 for b in rows) + flushes
    gib = (writes + reads) / PAGES_PER_GIB
    return dict(policy=policy, first_seq=rows[0].seq, last_seq=rows[-1].seq,
                writes=writes, reads=reads, flushes=flushes, commands=commands, hdp=hdp,
                data_gib=gib, elapsed_s=duration / HZ, gib_s=gib * HZ / duration,
                io_pct=100 * io / duration, **latency(rows))


def groups(traces, by_size=False):
    for policy, batches in traces.items():
        data = defaultdict(list)
        for b in batches:
            data[(b.stage, b.op, b.n if by_size else None)].append(b)
        for (stage, op, n), rows in data.items():
            yield dict(policy=policy, stage=stage, op=op, **({"n": n} if by_size else {}),
                       pages=sum(b.n for b in rows), **latency(rows))


def detail(traces):
    for policy, batches in traces.items():
        for b in batches:
            yield dict(policy=policy, pass_id=(b.seq - 1) // 960 + 1, seq=b.seq, stage=b.stage,
                       op=b.op, n=b.n, tail=b.tail, cid=b.cid, hdp=b.hdp,
                       begin=b.begin, io_begin=b.io_begin, io_end=b.io_end,
                       io_us=(b.io_end - b.io_begin) / TICKS_PER_US,
                       gap_us="" if b.gap is None else b.gap / TICKS_PER_US)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    traces = {p: audit(p, folder / f"{p}.bin") for p in PASSES}
    totals, passes = [], []
    for policy, rows in traces.items():
        total = interval(policy, rows)
        total.update(queue_wraps=total["commands"] // 1024, cid_wraps=total["commands"] // 65535)
        totals.append(total)
        for i in range(PASSES[policy]):
            passes.append(dict(pass_id=i + 1, **interval(policy, rows[960*i:960*(i+1)])))

    for name, data in (("totals", totals), ("passes", passes), ("summary", groups(traces)),
                       ("sizes", groups(traces, True)), ("batches", detail(traces))):
        it = iter(data)
        first = next(it)
        with (folder / f"load_{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(it)
    print("25 MHz device clock. I/O includes submit, wait and scheduling. SSD busy time is unmeasured.")
    print("Incoming gaps include inter-pass boundaries. P50 median, P99 nearest rank.")
    for t in totals:
        print(("PASS {policy} batches={batches} duration={elapsed_s:.6f}s data={data_gib:.3f}GiB "
               "rate={gib_s:.3f}GiB/s io={io_pct:.3f}% io_us(p50/p99/max)="
               "{io_p50_us}/{io_p99_us}/{io_max_us} >100ms={over_100ms} "
               "gap_us(p99/max)={gap_p99_us}/{gap_max_us}").format(**t))


if __name__ == "__main__":
    main()
