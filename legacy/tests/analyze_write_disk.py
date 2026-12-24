"""Audit and summarize 5.10 --supervised-stress logs from the scatter build."""
import argparse
import csv
from pathlib import Path
from statistics import median

SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096, 16384, 65536, 262144)
COMPARE = {64, 256, 1024, 16384}
POLICIES = {"normal": 1, "batchflush": 3, "fua": 2}


def plan():
    # Keep in sync with tests/hcu_stress.hip. The log does not label kernels.
    for n in SIZES:
        if n in COMPARE:
            variants = ("hip", "grouped", "grouped", "hip", "hip", "grouped")
        else:
            variants = ("grouped",) * {65536: 2, 262144: 1}.get(n, 3)
        yield from ((n, variant) for variant in variants)


def audit(policy, path):
    lines = path.read_text(encoding="utf-8").splitlines()
    mode = POLICIES[policy]
    flushes = 51 if mode == 3 else 0
    issued = bells = 0
    rows = []
    for pair, (n, variant) in enumerate(plan(), 1):
        waves = (n + 1022) // 1023
        times = []
        for op in "WR":
            extra = int(op == "W" and mode == 3)
            issued += n + extra
            bells += waves + extra
            prefix = (
                f"OK pair={pair} op={op} n={n} waves={waves} tail={issued % 1024} "
                f"phase={1 ^ ((issued // 1024) & 1)} next_cid={issued % 65535} "
                f"remaining={1024890 + flushes - issued} hdp={bells} host_us="
            )
            line = (pair - 1) * 2 + len(times)
            if line >= len(lines) or not lines[line].startswith(prefix):
                raise ValueError(f"{path}:{line + 1} invalid batch or counters")
            value = lines[line][len(prefix):]
            if not value.isascii() or not value.isdigit() or value.startswith("0"):
                raise ValueError(f"{path}:{line + 1} invalid duration")
            times.append(int(value))
        rows.append((policy, pair, n, variant, *times))
    footer = [
        f"mode={mode} fault=0 reads=512445 writes=512445 flushes={flushes} "
        f"SQDB={bells} CQDB={bells} checks=0 hdp={bells} remaining=0",
        "session_open=0 close=0",
        "MFH_STOP confirmed",
        "PASS SCATTER QID=2 pairs=51 pages=512445 max_qd=1023 max_batch=262144 app=match guards=clean",
    ]
    if len(rows) != 51 or issued != 1024890 + flushes or bells != 1098 + flushes or lines[102:] != footer:
        raise ValueError(f"{path} invalid totals or stop record")
    return rows


def summarize(rows):
    for policy in POLICIES:
        for n in SIZES:
            samples = [r for r in rows if r[0] == policy and r[2] == n]
            hip = [r[4] for r in samples if r[3] == "hip"]
            group = [r[4] for r in samples if r[3] == "grouped"]
            duration = median(group)
            yield (policy, n, len(group), duration, min(group), max(group),
                   n * 1e6 / (262144 * duration), len(hip), median(hip) if hip else "",
                   median(hip) / duration if hip else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder containing normal.log, batchflush.log, fua.log")
    folder = parser.parse_args().folder
    rows = [row for policy in POLICIES for row in audit(policy, folder / f"{policy}.log")]
    summary = list(summarize(rows))
    for name, fields, data in [
        ("pairs", "policy pair pages write_path write_us read_us", rows),
        ("disk", "policy pages runs grouped_us min_us max_us GiB_s hip_runs hip_us speedup_vs_hip", summary),
    ]:
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(fields.split())
            writer.writerows(data)
    print("PASS 153 pairs, 1537335 writes and reads each, 51 flushes, 3345 HDP flushes")
    for policy, n, count, duration, low, high, speed, _, baseline, ratio in summary:
        comparison = f", HIP {baseline} us, {ratio:.4g}x" if baseline else ""
        print(f"{policy:10} {n:6} pages x{count} grouped {duration} us [{low}, {high}] "
              f"{speed:.5g} GiB/s{comparison}")


if __name__ == "__main__":
    main()
