"""Recompute the ABI 2 private-controller write staging comparison."""
import argparse
import csv
from pathlib import Path
from statistics import median


def summarize(source):
    reader = csv.DictReader(source)
    if reader.fieldnames != 'n round mode full submit_ns wait_ns total_ns hdp'.split():
        raise ValueError('unexpected columns')
    modes = ('legacy', 'hip', 'groups', 'wide')
    fields = ('submit_ns', 'wait_ns', 'total_ns')
    for n in (1, 64, 1023, 1024, 8192, 65536, 262144):
        samples = {key: [] for key in modes}
        for r in range(1 + (8 if n < 262144 else 4)):
            for j in range(4):
                row = next(reader, None)
                mode = modes[(j+r) % 4]
                if not row or row['mode'] != mode or None in row or any(
                        int(row[k]) != v for k, v in (
                            ('n', n), ('round', r), ('full', int(not r)), ('hdp', (n+1022)//1023))):
                    raise ValueError('bad sample order, checks or HDP count at row %s' % reader.line_num)
                times = tuple(int(row[k]) for k in fields)
                if min(times) <= 0 or any(t % 40 for t in times) or sum(times[:2]) != times[2]:
                    raise ValueError('bad timings at row %s' % reader.line_num)
                if r:
                    samples[mode].append(times)
        for mode in modes:
            timings = samples[mode]
            totals = [t[2] for t in timings]
            yield (n, mode, len(timings), *(median(s)/1000 for s in zip(*timings)),
                   min(totals)/1000, max(totals)/1000,
                   median(t[2] for t in samples['hip']) / median(totals))
    if next(reader, None) is not None:
        raise ValueError('extra rows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    with (folder/'bench.csv').open(newline='') as source:
        rows = list(summarize(source))
    with (folder/'summary.csv').open('w', newline='') as dest:
        writer = csv.writer(dest, lineterminator='\n')
        writer.writerow('pages mode runs submit_us wait_us total_us min_us max_us speedup_vs_hip'.split())
        writer.writerows(rows)
    print('PASS private HBM only, 28 full checks, 208 measured trials')
    for n, mode, count, _, _, duration, fastest, slowest, gain in rows:
        if mode == 'wide':
            print('%7d pages n=%d grouped %.2f us [%.2f, %.2f] %.2fx vs HIP staging' %
                  (n, count, duration, fastest, slowest, gain))


if __name__ == '__main__':
    main()
