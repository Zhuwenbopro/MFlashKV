#!/usr/bin/env python3
"""Offline stage 5.7 replay. Run from the directory containing probe/ and native/.

All percentiles are lower order statistics, as in hcu_slide.hip. Waves log
one batch duration and its first block only. The CPU logs userspace AIO
completion, with no separate CQ timestamp. Both have empty CQ columns.
"""
import csv
import struct
from collections import Counter
from pathlib import Path
from statistics import median

QDS = (1, 16, 32, 64, 128, 256, 512, 1023)
MODES = ('sliding', 'scatter', 'wave')
ROUNDS = (1, 2, 3)
READS = 8192
HCU = 'case_id,request,warm,block,slot,dst,submit_ns,cqe_ns,done_ns'
CPU = 'qd,request,warmup,page,submit_ns,done_ns,latency_ns'
KEYS = 'mode qd unit reads samples'.split()
METRICS = 'elapsed_us cq_p50_us cq_p99_us done_p50_us done_p99_us kiops gib_s'.split()


def check(ok, *context):
    if not ok:
        raise ValueError(' '.join(map(str, context)))


def pages():
    result = {}
    for q in QDS:
        path = Path('native/pages-{}.bin'.format(q))
        n = READS + 4 * q
        raw = path.read_bytes()
        check(len(raw) == n * 4, path, 'bad length')
        data = struct.unpack('<{}I'.format(n), raw)
        check(max(data) < 262144, path, 'out of bounds')
        result[q] = data
    # The seed and the distribution are reinitialized for each depth.
    for q, v in result.items():
        check(v == result[QDS[-1]][:len(v)], 'different address prefix qd', q)
    return result


def parse_fields(line):
    pairs = [part.split('=', 1) for part in line.split()[1:]]
    result = {k: v if k == 'mode' else int(v) for k, v in pairs}
    check(len(result) == len(pairs), 'duplicate key', line)
    return result


def host_runs():
    lines = Path('probe/reader.log').read_text().splitlines()
    rows = [parse_fields(s) for s in lines if s.startswith('OK ')]
    check(len(rows) == 72, 'expected 72 OK lines, found', len(rows))
    expected = {(r, q, m) for r in ROUNDS for q in QDS for m in MODES}
    check({(a['round'], a['qd'], a['mode']) for a in rows} == expected, 'incomplete HCU matrix')
    check([a['i'] for a in rows] == list(range(1, 73)), 'incorrect HCU case order')
    reads, sq, cq = (sum(a[k] for a in rows) for k in ('n', 'sqdb', 'cqdb'))
    check(reads == 662952, 'wrong HCU read count', reads)
    total = [parse_fields(s) for s in lines if s.startswith('TOTAL reads=')]
    if total:
        check(total == [dict(reads=reads, sqdb=sq, cqdb=cq, hdp=sq, checks=0,
                             writes=0, flushes=0, remaining=0)], 'TOTAL mismatch', total)
    return rows


def values(f, header):
    reader = csv.reader(f)
    check(next(reader, None) == header.split(','), f.name, 'incorrect header')
    for row in reader:
        yield tuple(map(int, row))


def percentiles(ns):
    if not ns:
        return 0, 0
    ns.sort()
    return tuple(ns[(len(ns) - 1) * p // 100] for p in (50, 99))


def metrics(mode, q, r, elapsed, lat, cq, host=None):
    wave = mode == 'wave'
    samples = READS // q if wave else READS
    reads = samples * q if wave else samples
    check(elapsed > 0 and len(lat) == samples, mode, q, r, 'invalid elapsed/samples')
    p50, p99 = percentiles(lat)
    c50, c99 = percentiles(cq)
    if host is not None:
        stats = dict(ns=elapsed, p50=p50, p99=p99, cq50=c50, cq99=c99)
        for key, value in stats.items():
            check(host[key] == value, 'case', host['i'], key, 'host', host[key], 'raw', value)
    return dict(mode=mode, qd=q, round=r, case_id=host['i'] if host else '',
                unit='batch' if wave else 'request', samples=samples, reads=reads,
                elapsed_us=elapsed / 1e3, done_p50_us=p50 / 1e3, done_p99_us=p99 / 1e3,
                cq_p50_us=c50 / 1e3 if cq else '', cq_p99_us=c99 / 1e3 if cq else '',
                kiops=reads * 1e6 / elapsed, gib_s=reads * 4096 * 1e9 / (elapsed * 2**30))


def hcu_run(a, rows, blocks, permutations):
    case, q, mode = a['i'], a['qd'], a['mode']
    warm, wave = 4 * q, mode == 'wave'
    step = q if wave else 1
    n = warm + READS // step * step
    check(a['n'] == n, 'wrong n case', case)
    prior, dst, groups = [0] * q, [], Counter()
    lat, cq, start, last = [], [], 0, 0
    for i in range(0, n, step):
        raw = next(rows, None)
        check(raw is not None and raw[:4] == (case, i, int(i < warm), blocks[i]),
              'HCU case/order/offset mismatch', case, i, raw)
        slot, target, submit, cqe, done = raw[4:]
        if wave:
            check(raw[4:8] == (-1, -1, 0, 0) and done > 0, 'bad wave', case, i)
        else:
            check(0 <= slot < q and prior[slot] <= submit, 'slot overlap', case, i, slot)
            check(0 < submit <= cqe <= done and not (submit % 40 or cqe % 40 or done % 40),
                  'bad timestamp', case, i)
            prior[slot] = done
            groups[done] += 1
            if mode == 'scatter':
                dst.append(target)
            else:
                check(target == slot, 'sliding destination', case, i)
        if i == warm:
            start = submit
        if i >= warm:
            lat.append(done - submit)
            if not wave:
                cq.append(cqe - submit)
                last = max(last, done)
    if wave:
        check(a['sqdb'] == a['cqdb'] == n // q, 'wave doorbells', case)
        elapsed = sum(lat)
    else:
        check(min(prior) > 0, 'unused slots', case)
        if mode == 'scatter':
            check(sorted(dst) == list(range(n)), 'bad scatter permutation', case)
            check(permutations.setdefault(q, dst) == dst, 'scatter changed across rounds', case)
        # The leader stamps every released group once. First fill = one
        # SQ doorbell, then one refill per release until all are submitted.
        issued, sqdb = q, 1
        for t in sorted(groups):
            if issued < n:
                issued += min(n - issued, groups[t])
                sqdb += 1
        check(a['loops'] - a['empty'] == a['cqdb'] == len(groups) and
              a['burst'] == max(groups.values()) <= q and a['sqdb'] == sqdb,
              'group/doorbell accounting', case)
        elapsed = last - start
    return metrics(mode, q, a['round'], elapsed, lat, cq, a)


def cpu_run(r, q, blocks):
    name = 'native/cpu-{}-{}.csv'.format(r, q)
    warm, lat, submitted, completed = 4 * q, [], [], []
    with open(name, newline='') as f:
        rows = values(f, CPU)
        for i, page in enumerate(blocks):
            row = next(rows, None)
            check(row is not None and row[:4] == (q, i, int(i < warm), page),
                  name, 'order/offset mismatch', i, row)
            submit, done, dt = row[4:]
            check(0 < submit <= done and done - submit == dt, name, 'bad timestamp', i)
            submitted.append(submit)
            completed.append(done)
            if i >= warm:
                lat.append(dt)
        check(next(rows, None) is None, name, 'extra rows')
    check(sorted(submitted) == submitted, name, 'submit order')
    check(all(a <= b for a, b in zip(sorted(completed), submitted[q:])), name, 'QD exceeded')
    elapsed = max(completed[warm:]) - submitted[warm]
    return metrics('cpu', q, r, elapsed, lat, [])


def verify_cpu_log(runs):
    path = Path('native/result.log')
    if not path.exists():
        return
    expected = {(x['round'], x['qd']): x for x in runs if x['mode'] == 'cpu'}
    for line in path.read_text().splitlines():
        if ' PASS native57 ' not in line:
            continue
        entries = line.replace(' PASS native57 ', ' ').split()
        fields = dict(p.split('=', 1) for p in entries)
        q = int(fields['qd'])
        key = (int(fields['round']), q)
        check(key in expected and len(fields) == len(entries), path, 'unexpected run', line)
        raw = expected.pop(key)
        criteria = dict(bytes=str(4096 * READS), bs='4096', reads=str(READS), backend='aio',
                        warmup=str(4 * q), zero='1', host_us=format(raw['elapsed_us'], '.3f'),
                        kiops=format(raw['kiops'], '.3f'), p50_us=format(raw['done_p50_us'], '.3f'),
                        p99_us=format(raw['done_p99_us'], '.3f'))
        for k, v in criteria.items():
            check(fields[k] == v, path, key, k, 'logged', fields[k], 'raw', v)
    check(not expected, path, 'missing CPU results', list(expected))


def write(path, fields, rows):
    with open(path, 'w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        out.writeheader()
        for row in rows:
            item = row.copy()
            for k in METRICS:
                if item[k] != '':
                    item[k] = format(item[k], '.3f' if k.endswith('_us') else '.6f')
            out.writerow(item)


def main():
    blocks, permutations, runs = pages(), {}, []
    with open('probe/samples.csv', newline='') as f:
        rows = values(f, HCU)
        for a in host_runs():
            runs.append(hcu_run(a, rows, blocks[a['qd']], permutations))
        check(next(rows, None) is None, f.name, 'extra rows')
    runs.extend(cpu_run(r, q, blocks[q]) for r in ROUNDS for q in QDS)
    verify_cpu_log(runs)
    summary = []
    for q in QDS:
        for mode in MODES + ('cpu',):
            group = [x for x in runs if x['mode'] == mode and x['qd'] == q]
            check(sorted(x['round'] for x in group) == list(ROUNDS), 'bad rounds', q, mode)
            item = {k: group[0][k] for k in KEYS}
            item['rounds'] = len(group)
            for k in METRICS:
                item[k] = median(x[k] for x in group) if group[0][k] != '' else ''
            summary.append(item)
    write('runs.csv', KEYS + ['round', 'case_id'] + METRICS, runs)
    write('summary.csv', KEYS + ['rounds'] + METRICS, summary)
    print('PASS runs={} groups={} hcu_reads=662952 cpu_reads={}'.format(
          len(runs), len(summary), len(ROUNDS) * sum(map(len, blocks.values()))))


if __name__ == '__main__':
    main()
