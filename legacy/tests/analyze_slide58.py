#!/usr/bin/env python3
"""Recompute the read-only stage 5.8 experiment, independently of the host.

Run in the directory containing probe/, with the short-run pages-*.bin in
native/ or bench/native/ (override with --pages-dir). No third-party imports.
Keep timestamps for only one case. The output aggregates per-run statistics
by their median, never by pooling requests from different runs.
"""
import argparse
import csv
import struct
from array import array
from pathlib import Path
from statistics import median

QDS = (1, 16, 32, 64, 128, 256, 512, 1023)
SHORT = ('base', 'cq', 'free', 'both', 'slot0', 'slot3')
LONG = ('long0', 'long3')
PAGES = 262144
TIMED = 8192
HEADER = 'case_id,request,warm,block,slot,dst,submit_ns,cqe_ns,done_ns'
KEYS = 'mode qd unit reads samples all_reads'.split()
METRICS = ('elapsed_us cq_p50_us cq_p99_us done_p50_us done_p99_us kiops gib_s '
           'paired_done_cqe_p50_us group_cqe_span_p50_us complete_groups '
           'elapsed_all_us gib_s_all sqdb cqdb loops empty burst').split()


def check(ok, *details):
    if not ok:
        raise ValueError(' '.join(map(str, details)))


def schedule():
    for q in QDS:
        for mode in SHORT:
            yield q, mode, 5, TIMED + 4 * q
        if q in (512, 1023):
            for mode in LONG:
                yield q, mode, 3, PAGES


def short_pages(folder):
    if folder is None:
        folder = next((p for p in (Path('native'), Path('bench/native'))
                       if (p / 'pages-1.bin').is_file()), None)
    check(folder is not None, 'missing pages-*.bin, specify --pages-dir')
    blocks = {}
    for q in QDS:
        file = folder / 'pages-{}.bin'.format(q)
        raw = file.read_bytes()
        n = TIMED + 4 * q
        check(len(raw) == 4 * n, file, 'unexpected page file length')
        blocks[q] = struct.unpack('<{}I'.format(n), raw)
        check(max(blocks[q]) < PAGES, file, 'page outside 1 GiB')
    for q, seq in blocks.items():
        check(seq == blocks[QDS[-1]][:len(seq)], 'inconsistent short address prefix qd', q)
    return blocks


def fields(line):
    pairs = [p.split('=', 1) for p in line.split()[1:]]
    info = {k: v if k == 'mode' else int(v) for k, v in pairs}
    check(len(info) == len(pairs), 'duplicate field', line)
    return info


def host_cases():
    lines = Path('probe/reader.log').read_text().splitlines()
    runs = [fields(s) for s in lines if s.startswith('OK ')]
    expected = {(r, q, m): n for q, m, rounds, n in schedule() for r in range(1, rounds + 1)}
    for i, a in enumerate(runs, 1):
        key = (a['round'], a['qd'], a['mode'])
        check(i == a['i'] and key in expected, 'unexpected case', i, a)
        check(a['n'] == expected.pop(key), 'case', i, 'incorrect read count')
    check(not expected, 'missing cases', list(expected)[:5])
    reads, sq, cq = (sum(a[k] for a in runs) for k in ('n', 'sqdb', 'cqdb'))
    totals = [fields(s) for s in lines if s.startswith('TOTAL reads=')]
    check(totals == [dict(reads=reads, sqdb=sq, cqdb=cq, hdp=sq, checks=0, writes=0,
                          flushes=0, remaining=0)], 'inconsistent TOTAL', totals)
    for marker in ('session_open=0 close=0', 'MFH_STOP confirmed', 'PASS READ SLIDE58'):
        check(lines.count(marker) == 1, 'missing or duplicate footer', marker)
    return runs


def record_order(orders, key, sequence):
    # Exact byte equality after the in-range, no-duplicate tests. Long runs
    # share one order across depths. Short destination order depends on n.
    raw = sequence.tobytes()
    check(orders.setdefault(key, raw) == raw, 'permutation changed for', key)


def check_groups(a, groups, submits, warm):
    """Reconstruct initial fill, releases, and refills sorted by done time."""
    q, n, case = a['qd'], a['n'], a['i']
    # Every request in a release shares the leader's post-copy timestamp.
    times = sorted(groups)
    check(a['empty'] >= 0 and a['loops'] - a['empty'] == a['cqdb'] == len(times),
          'case', case, 'CQ doorbell/loop mismatch')
    check(a['burst'] == max(v[0] for v in groups.values()) <= q,
          'case', case, 'burst mismatch')
    start, issued, sqdb, previous = 0, q, 1, 0
    first = next(t for t in times if groups[t][4] >= warm)
    last = next(t for t in reversed(times) if groups[t][4] >= warm)
    spans = []
    for t in times:
        size, earliest, latest, lo, hi = groups[t]
        check(previous <= earliest <= latest <= t and hi < issued,
              'case', case, 'out-of-order completion group at', t)
        # One submission may span many lanes. Within that fill, request
        # index order does not imply timestamp order.
        if start < issued:
            chunk = submits[start:issued]
            check(previous <= min(chunk) and max(chunk) <= earliest,
                  'case', case, 'bad fill timing at', start, issued)
        # Drop both edges of the timed window and all groups that include
        # even one warmup request, including late warmup completions.
        if first < t < last and lo >= warm:
            spans.append(latest - earliest)
        start, previous = issued, t
        if issued < n:
            issued = min(n, issued + size)
            sqdb += 1
    check(issued == n and sqdb == a['sqdb'], 'case', case, 'SQ doorbell mismatch', sqdb)
    check(spans, 'case', case, 'no interior completion groups')
    return median(spans), len(spans), last, times[-1]


def percentiles(samples):
    samples.sort()
    return tuple(samples[p * (len(samples) - 1) // 100] for p in (50, 99))


def replay(a, rows, blocks, orders):
    case, q, mode, n = a['i'], a['qd'], a['mode'], a['n']
    warm, long_run, slots = 4 * q, mode in LONG, mode.startswith('slot')
    prior, submits, groups = [0] * q, array('Q'), {}
    seen_src, seen_dst = bytearray(n), bytearray(n)
    src_order, dst_order = array('I'), array('I')
    cqs, lat, paired = [], [], []
    for i in range(n):
        raw = next(rows, None)
        check(raw is not None and len(raw) == 9, 'case', case, 'missing/bad sample', i)
        cid, idx, pre, block, slot, dst, submit, cqe, done = map(int, raw)
        check(cid == case and i == idx and pre == int(i < warm),
              'case', case, 'bad request/warmup', i)
        if long_run:
            check(0 <= block < n and not seen_src[block], 'case', case, 'bad LBA', i, block)
            seen_src[block] = 1
            src_order.append(block)
        else:
            check(block == blocks[i], 'case', case, 'unexpected block', i, block)
        check(0 <= slot < q and prior[slot] <= submit, 'case', case, 'slot overlap', i, slot)
        if slots:
            check(dst == slot, 'case', case, 'destination differs from slot', i)
        else:
            check(0 <= dst < n and not seen_dst[dst], 'case', case, 'bad destination', i, dst)
            seen_dst[dst] = 1
            dst_order.append(dst)
        check(0 < submit <= cqe <= done and not (submit % 40 or cqe % 40 or done % 40),
              'case', case, 'invalid 25 MHz clock stamps', i)
        prior[slot] = done
        submits.append(submit)
        g = groups.get(done)
        if g is None:
            groups[done] = [1, cqe, cqe, i, i]
        else:
            g[0] += 1
            g[1] = min(g[1], cqe)
            g[2] = max(g[2], cqe)
            g[4] = i
        if i >= warm:
            cqs.append(cqe - submit)
            lat.append(done - submit)
            paired.append(done - cqe)
    check(min(prior) > 0, 'case', case, 'unexercised slots')
    if long_run:
        record_order(orders, 'long_lba', src_order)
    if not slots:
        record_order(orders, ('dst', n), dst_order)
    span, complete, last, last_all = check_groups(a, groups, submits, warm)
    elapsed, elapsed_all = last - submits[warm], last_all - submits[0]
    check(elapsed > 0 and elapsed_all > 0, 'case', case, 'invalid duration')
    c50, c99 = percentiles(cqs)
    d50, d99 = percentiles(lat)
    paired50 = percentiles(paired)[0]
    for key, val in dict(ns=elapsed, cq50=c50, cq99=c99, p50=d50, p99=d99).items():
        check(a[key] == val, 'case', case, key, 'reported', a[key], 'recomputed', val)
    count = n - warm
    result = dict(mode=mode, qd=q, unit='request', reads=count, samples=count, all_reads=n,
                  round=a['round'], case_id=case, elapsed_us=elapsed / 1e3,
                  cq_p50_us=c50 / 1e3, cq_p99_us=c99 / 1e3,
                  done_p50_us=d50 / 1e3, done_p99_us=d99 / 1e3,
                  kiops=count * 1e6 / elapsed, gib_s=count * 1e9 / (PAGES * elapsed),
                  paired_done_cqe_p50_us=paired50 / 1e3,
                  group_cqe_span_p50_us=span / 1e3, complete_groups=complete,
                  elapsed_all_us=elapsed_all / 1e3, gib_s_all=n * 1e9 / (PAGES * elapsed_all))
    for key in ('sqdb', 'cqdb', 'loops', 'empty', 'burst'):
        result[key] = a[key]
    return result


def write(path, columns, rows):
    with open(path, 'w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        out.writeheader()
        for row in rows:
            item = row.copy()
            for k in METRICS:
                if isinstance(item[k], float):
                    item[k] = format(item[k], '.3f' if k.endswith('_us') else '.6f')
            out.writerow(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages-dir', type=Path)
    blocks = short_pages(parser.parse_args().pages_dir)
    cases = host_cases()
    orders, runs, summary = {}, [], []
    with open('probe/samples.csv', newline='') as f:
        rows = csv.reader(f)
        check(next(rows, None) == HEADER.split(','), 'unexpected samples header')
        for a in cases:
            runs.append(replay(a, rows, blocks[a['qd']], orders))
        check(next(rows, None) is None, 'extra samples')
    for q, mode, rounds, n in schedule():
        group = [r for r in runs if r['qd'] == q and r['mode'] == mode]
        check(len(group) == rounds and group[0]['all_reads'] == n, 'bad group', q, mode)
        item = {k: group[0][k] for k in KEYS}
        item['rounds'] = rounds
        for k in METRICS:
            item[k] = median(r[k] for r in group)
        summary.append(item)
    write('runs.csv', KEYS + ['round', 'case_id'] + METRICS, runs)
    write('summary.csv', KEYS + ['rounds'] + METRICS, summary)
    print('PASS runs={} groups={} hcu_reads={}'.format(
        len(runs), len(summary), sum(a['n'] for a in cases)))


if __name__ == '__main__':
    main()
