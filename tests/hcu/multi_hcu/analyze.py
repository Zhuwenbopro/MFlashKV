"""Audit the saved 8 HCU x 4 SSD benchmark and compute payload bandwidth.

Run python -B analyze.py RUN_DIR --require-log [--zero] [--slots D D D D].
If slots are omitted, report the four physical disk numbers in trace order.
The input files are latency.csv and, when available, client.log. This checks
the client protocol, not the independent native readback or backup recovery.

summary.csv and rounds.csv include scopes gpu, disk, total, and link.
For a scope, span_ns covers its earliest start through latest end per round,
summed over rounds. GiB_s uses this span. Directional rates use spans of that
scope in rounds with the given direction. For disk and total in mixed mode,
both rates therefore use the same denominator. *_contrib_GiB_s always uses
wall_ns (elapsed time across all 32 links), excluding time between rounds.
Latency is per host-timed batch, not per page. Overlap is also host-timed:
all_batch_pct covers all links in the given scope, all_gpu_pct and all_disk_pct
require at least one timed batch for each GPU or disk in that scope. These
intervals include waits and do not measure the utilization of a device.
"""
import argparse
import csv
import re
import statistics
from pathlib import Path

GPUS = range(8)
HEADER = "phase,round,gpu,disk,qid,op,source,rep,pages,start_ns,end_ns".split(",")
PHASES = (("write", 1), ("mixed", 2), ("cross", 7))
ZERO = (("zero", 1),)
WIDTH = {"W": 512, "R": 4096}
PAGES = 32768


def check(ok, message):
    if not ok:
        raise ValueError(message)


def plan(phase, r, gpu):
    """Direction, source HCU's region on this SSD, batches per link."""
    if phase == "zero":
        return "R", gpu, 8
    if phase == "write":
        return "W", gpu, 64
    if phase == "cross":
        return "R", (gpu + r) % 8, 8
    if gpu % 2 == r - 1:
        return "W", gpu, 32
    return "R", (gpu + 2) % 8, 4


def load(path, phases, slots):
    trace = {(p, r): {} for p, n in phases for r in range(1, n+1)}
    disks = []
    with path.open(encoding="utf-8", newline="") as src:
        lines = csv.reader(src)
        check(next(lines, None) == HEADER, "unexpected latency.csv header")
        for i, fields in enumerate(lines, 2):
            check(len(fields) == len(HEADER), f"bad number of fields at line {i}")
            p, op = fields[0], fields[5]
            nums = fields[1:5] + fields[6:]
            check(all(s.isdecimal() for s in nums), f"bad integer at line {i}")
            r, g, d, qid, source, rep, pages, start, end = map(int, nums)
            check((p, r) in trace and g in GPUS and qid == g + 1 and 0 <= d <= 6,
                  f"bad phase, round, gpu, qid or disk at line {i}")
            if d not in disks:
                disks.append(d)
                check(len(disks) <= 4, "more than four disks")
            direction, owner, reps = plan(p, r, g)
            check((direction, owner, WIDTH[direction]) == (op, source, pages),
                  f"wrong op, source or pages at line {i}")
            batches = trace[p, r].setdefault((g, d), [None] * reps)
            check(rep < reps and batches[rep] is None, f"bad or duplicate batch at line {i}")
            check(0 < start < end, f"invalid time at line {i}")
            batches[rep] = start, end
    check(len(disks) == 4, "expected four physical SSDs")
    if slots is not None:
        check(sorted(slots) == sorted(disks), f"expected {slots}, got {disks}")
        disks = list(slots)
    links = [(g, d) for d in disks for g in GPUS]
    previous = 0
    for (p, r), seqs in trace.items():
        check(set(seqs) == set(links), f"incomplete 8 x 4 matrix for {p} round {r}")
        for (g, d), seq in seqs.items():
            tag = f"{p} round {r} gpu={g} disk={d}"
            check(all(seq), "missing batch in " + tag)
            check(all(a[1] <= b[0] for a, b in zip(seq, seq[1:])),
                  "overlapping or reordered batches in " + tag)
        check(min(s[0][0] for s in seqs.values()) >= previous, f"reordered/overlapping round {p} {r}")
        previous = max(s[-1][1] for s in seqs.values())
    return trace, disks, links


def verify_client(path, trace, links):
    """Match OPEN, VERIFIED counters and WALL records to all measured batches."""
    lines = path.read_text(encoding="utf-8").splitlines()
    check(lines and lines[-1] == "CLOSED rc=0", "no successful client close")
    check(not any(s.startswith(("FAIL", "STATUS", "MISMATCH", "ERROR")) for s in lines),
          "client reported an error")
    bdf = r"([\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7])"
    def records(prefix, pattern):
        for line in lines:
            if line.startswith(prefix + " "):
                m = re.fullmatch(prefix + " " + pattern, line)
                check(m, "invalid client record: " + line)
                yield m

    buses, targets, addresses = {}, {}, set()
    for m in records("HCU", r"gpu=(\d+) bdf=" + bdf + r" qid=(\d+) streams=4 arena_bytes=\d+ pages_per_disk=32768"):
        g, bus = int(m[1]), m[2].lower()
        check(g in GPUS and g not in buses and int(m[3]) == g+1 and bus not in addresses,
              "bad HCU identity or queue")
        buses[g] = bus
        addresses.add(bus)
    for m in records("TARGET", r"index=(\d+) disk=(\d+) bdf=" + bdf + r" first_block=(\d+) ns_lbas=(\d+)"):
        idx, d, bus = int(m[1]), int(m[2]), m[3].lower()
        first, lbas = int(m[4]), int(m[5])
        check(d not in targets and idx == len(targets) and bus not in addresses,
              "bad target identity or index")
        check(1024 <= first and first + 8*PAGES + 1024 <= lbas // 8, "target range exceeds namespace")
        targets[d] = first
        addresses.add(bus)
    check(set(buses) == set(GPUS) and set(targets) == {d for _, d in links}, "incomplete targets")
    opens, cpus = set(), set()
    for m in records("OPEN", r"gpu=(\d+) disk=(\d+) qid=(\d+) bdf=" + bdf + r" cpu=(\d+) first=(\d+) pages=32768"):
        g, d, qid, cpu, first = map(int, m.group(1, 2, 3, 5, 6))
        check((g,d) in links and (g,d) not in opens and qid == g+1 and buses[g] == m[4].lower(),
              "bad OPEN identity")
        check(first == targets[d] + g * PAGES and cpu not in cpus, "bad region or duplicate worker core")
        opens.add((g,d))
        cpus.add(cpu)
    check(opens == set(links), "incomplete or duplicate device map")
    entries = iter(s for s in lines if s.startswith(("BEGIN ", "VERIFIED ", "WALL ", "CLOSED ")))
    counts = {link: {"W": 0, "R": 0, "flush": 0} for link in links}
    for (p, r), seqs in trace.items():
        tag = f"phase={p} round={r}"
        check(next(entries, None) == "BEGIN " + tag, "bad BEGIN " + tag)
        expected = set()
        total = 0
        for g, d in links:
            op, source, reps = plan(p, r, g)
            pages = reps * WIDTH[op]
            total += pages
            c = counts[g, d]
            c[op] += pages
            if op == "W":
                c["flush"] += reps
            expected.add(f"VERIFIED {tag} gpu={g} disk={d} qid={g+1} op={op} source={source} "
                         f"pages={pages} W={c['W']} R={c['R']} flush={c['flush']}")
        for _ in links:
            line = next(entries, None)
            check(line in expected, f"{tag}: bad or missing verification record {line!r}")
            expected.remove(line)
        wall = max(s[-1][1] for s in seqs.values()) - min(s[0][0] for s in seqs.values())
        check(next(entries, None) == f"WALL {tag} pages={total} wall_ns={wall}", "bad WALL " + tag)
    check(list(entries) == ["CLOSED rc=0"], "unexpected client records")


def overlap(phase, r, group, seqs):
    """Sweep non-overlapping per-link batch intervals, counting each device once."""
    events = sorted((t, delta, g, d) for g, d in group for a, b in seqs[g, d]
                    for t, delta in ((a, 1), (b, -1)))
    gpu = {g: 0 for g, d in group}
    disk = {d: 0 for g, d in group}
    active = {"R": 0, "W": 0}
    elapsed = dict(all_batch=0, all_gpu=0, all_disk=0, rw_overlap=0)
    prev = events[0][0]
    for t, delta, g, d in events:
        dt = t - prev
        if sum(active.values()) == len(group):
            elapsed["all_batch"] += dt
        if all(gpu.values()):
            elapsed["all_gpu"] += dt
        if all(disk.values()):
            elapsed["all_disk"] += dt
        if all(active.values()):
            elapsed["rw_overlap"] += dt
        gpu[g] += delta
        disk[d] += delta
        active[plan(phase, r, g)[0]] += delta
        prev = t
    return elapsed


def rate(pages, ns):
    return round(pages * 10**9 / (ns * 262144), 6) if ns else ""


def summarize(phase, selected, trace, scope, group, gpu, disk):
    wall = span = start_skew = end_skew = 0
    times = dict(all_span=0, all_batch=0, all_gpu=0, all_disk=0, rw_overlap=0)
    by_op = {"R": [], "W": []}
    spans = {"R": 0, "W": 0}
    sources = set()
    for r in selected:
        seqs = trace[phase, r]
        starts = [seqs[link][0][0] for link in group]
        ends = [seqs[link][-1][1] for link in group]
        duration = max(ends) - min(starts)
        wall += max(s[-1][1] for s in seqs.values()) - min(s[0][0] for s in seqs.values())
        span += duration
        shared = max(0, min(ends) - max(starts))
        times["all_span"] += shared
        measured = overlap(phase, r, group, seqs)
        check(measured["all_batch"] <= shared <= duration, "invalid timed overlap")
        for key, value in measured.items():
            check(0 <= value <= duration, "invalid " + key)
            times[key] += value
        start_skew = max(start_skew, max(starts) - min(starts))
        end_skew = max(end_skew, max(ends) - min(ends))
        directions = set()
        for g, d in group:
            op, source, _ = plan(phase, r, g)
            sources.add(source)
            directions.add(op)
            by_op[op].extend(b-a for a, b in seqs[g, d])
        for op in directions:
            spans[op] += duration

    pages = sum(len(by_op[op]) * w for op, w in WIDTH.items())
    row = dict(phase=phase, round=selected[0] if len(selected) == 1 else "ALL", scope=scope,
               gpu=gpu, disk=disk, qid=gpu+1 if isinstance(gpu, int) else "", links=len(group),
               source="|".join(map(str, sorted(sources))), pages=pages, MiB=pages/256,
               span_ns=span, wall_ns=wall, GiB_s=rate(pages, span), contrib_GiB_s=rate(pages, wall))
    for op, name in (("R", "read"), ("W", "write")):
        values = sorted(by_op[op])
        n = len(values)
        op_pages = n * WIDTH[op]
        stats = dict(batches=n, pages=op_pages, GiB_s=rate(op_pages, spans[op]),
                     contrib_GiB_s=rate(op_pages, wall), p50_us=statistics.median(values)/1000 if n else "",
                     p95_us=values[(95*n-1)//100]/1000 if n else "",
                     p99_us=values[(99*n-1)//100]/1000 if n else "")
        row.update({name + "_" + k: v for k, v in stats.items()})
    for key, ns in times.items():
        row[key + "_ns"] = ns
        row[key + "_pct"] = round(100 * ns / span, 4)
    row.update(start_skew_us=start_skew/1000, end_skew_us=end_skew/1000)
    return row


def groups(disks, links):
    for g in GPUS:
        yield "gpu", [(g, d) for d in disks], g, ""
    for d in disks:
        yield "disk", [(g, d) for g in GPUS], "", d
    yield "total", links, "TOTAL", "TOTAL"
    for g, d in links:
        yield "link", [(g, d)], g, d


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, zero=False, require_log=False, slots=None):
    phases = ZERO if zero else PHASES
    trace, disks, links = load(root / "latency.csv", phases, slots)
    path = root / "client.log"
    verified = require_log or path.exists()
    if verified:
        verify_client(path, trace, links)
    summary, details = [], []
    for phase, count in phases:
        selected = range(1, count+1)
        for group in groups(disks, links):
            summary.append(summarize(phase, selected, trace, *group))
        for r in selected:
            for group in groups(disks, links):
                details.append(summarize(phase, [r], trace, *group))
    if not zero:
        cross = [dict(disk=x["disk"], reader=x["gpu"], source=int(x["source"]), qid=x["qid"],
                      round=x["round"], pages=x["pages"], GiB_s=x["GiB_s"], verified_log=int(verified))
                 for x in details if x["scope"] == "link" and x["phase"] == "cross"]
        expected = {(d, g, s) for g, d in links for s in GPUS if s != g}
        check(len(cross) == len(expected) and {(x["disk"], x["reader"], x["source"]) for x in cross} == expected
              and all(x["pages"] == PAGES for x in cross), "incomplete cross-read coverage")
        save(root / "cross_matrix.csv", cross)
    save(root / "summary.csv", summary)
    save(root / "rounds.csv", details)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--zero", action="store_true", help="audit the separate zero-read run")
    parser.add_argument("--require-log", action="store_true", help="require client.log in RUN_DIR")
    parser.add_argument("--slots", type=int, nargs=4, help="require these four disk numbers")
    args = parser.parse_args()
    try:
        result = analyze(args.run_dir, args.zero, args.require_log, args.slots)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print("phase scope id GiB/s read_GiB/s write_GiB/s contribution_GiB/s")
    for row in result:
        if row["scope"] == "link":
            continue
        print(row["phase"], row["scope"], row["gpu"] if row["gpu"] != "" else row["disk"],
              row["GiB_s"], row["read_GiB_s"] or "-", row["write_GiB_s"] or "-", row["contrib_GiB_s"])
        if row["scope"] == "total":
            print("  wall ms", row["wall_ns"]/1e6, "batch overlap % for 32 links / 8 HCUs / 4 SSDs / R+W",
                  row["all_batch_pct"], row["all_gpu_pct"], row["all_disk_pct"], row["rw_overlap_pct"])
