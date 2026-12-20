#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline audit of stage 5.9. Usage: python3 tests/analyze_overlap.py build/overlap59"""
import argparse
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

MODES = ('io', 'compute', 'serial', 'split', 'dual', 'wave')
ORDER_MODES = ('io', 'compute', 'serial', 'dual', 'posted', 'lead')
STAMPS = 'begin submit_begin posted wait_begin wait_end compute_begin compute_end joined'.split()
HEADER = 'i round mode qd n reps host_ns enqueue_ns'.split() + STAMPS + ['sqdb', 'cqdb']
TICK_NS = 40
READS = 15269888
ORDER_READS = 6701056


def plan():
    """Mirror tests/hcu_overlap_plan.hpp, including its interleaved dispatch order."""
    for r in range(5):
        for n, reps in ((8192, 1), (262144, 24)):
            for j in range(2):
                qd = 1023 if (r + j) % 2 else 512
                for k in range(5):
                    mode = MODES[(r + j + (4 - k if r % 2 else k)) % 5]
                    yield r + 1, mode, qd, n, reps
        yield r + 1, 'wave', 1023, 262144, 24
    for r in range(3):
        for j in range(2):
            reps = 48 if (r + j) % 2 else 8
            for k in range(3):
                yield r + 1, ('compute', 'serial', 'dual')[(r + j + k) % 3], 512, 262144, reps


def ordering_plan():
    """Separate S59_ORDERING build. Sample IDs start at one again."""
    for r in range(5):
        for j in range(2):
            for k in range(6):
                mode = ORDER_MODES[(r + j + (5 - k if r % 2 else k)) % 6]
                yield r + 1, mode, 1023 if (r + j) % 2 else 512, 8192, 1
    for r in range(3):
        for j in range(2):
            for k in range(4):
                mode = ORDER_MODES[2 + (r + j + k) % 4]
                yield r + 1, mode, 1023 if (r + j) % 2 else 512, 262144, 24


def require(condition, *message):
    if not condition:
        raise ValueError(' '.join(map(str, message)))


def read_samples(source, ordering=False):
    rows = csv.reader(source, strict=True)
    require(next(rows, None) == HEADER, 'unexpected samples.csv header')
    samples = []
    total = 0
    jobs = ordering_plan() if ordering else plan()
    for i, job in enumerate(jobs, 1):
        row = next(rows, None)
        require(row and len(row) == len(HEADER), 'sample', i, 'missing or malformed')
        a = dict(zip(HEADER, row))
        for key, value in a.items():
            if key != 'mode':
                require(re.fullmatch(r'[0-9]{1,20}', value) and int(value) < 2 ** 64,
                        'sample', i, 'expected an unsigned integer in', key)
                a[key] = int(value)
        actual = tuple(a[k] for k in ('round', 'mode', 'qd', 'n', 'reps'))
        require(a['i'] == i and actual == job, 'sample', i, 'expected', job, 'got', a['i'], actual)
        mode, n, qd = a['mode'], a['n'], a['qd']
        io = mode != 'compute'
        compute = mode not in ('io', 'wave')
        require(0 < a['enqueue_ns'] <= a['host_ns'], 'sample', i, 'invalid host timing')
        b, sb, posted, wb, we, cb, ce, end = (a[k] for k in STAMPS)
        require(0 < b < end, 'sample', i, 'invalid device span')
        if io:
            require(b <= sb < posted <= wb < we <= end, 'sample', i, 'I/O markers out of order')
            least = (n + qd - 1) // qd
            for key in ('sqdb', 'cqdb'):
                require(least <= a[key] <= n and (mode != 'wave' or a[key] == least),
                        'sample', i, 'bad doorbell count', key, a[key])
            total += n
        else:
            require(not any((sb, posted, wb, we, a['sqdb'], a['cqdb'])),
                    'sample', i, 'I/O activity in compute-only run')
        if compute:
            require(b <= cb < ce <= end, 'sample', i, 'compute markers out of order')
        else:
            require(cb == ce == 0, 'sample', i, 'unexpected compute markers')
        if mode == 'serial':
            require(we <= cb, 'sample', i, 'serial operation overlap')
        if mode == 'split':
            require(posted <= cb and ce <= wb, 'sample', i, 'split compute outside gap')
        if mode in ('posted', 'lead'):
            gap = 1250 if mode == 'lead' else 0
            require(cb >= posted + gap, 'sample', i, mode, 'compute started before required delay')
        # Subtract absolute ticks as Python integers before converting to milliseconds.
        # JavaScript numbers cannot losslessly round-trip arbitrary 64-bit clocks.
        ticks = [sb, posted, wb, we, cb, ce, end]
        a['markers'] = [(t - b) * TICK_NS / 1e6 if t else None for t in ticks]
        a['host_ms'] = a['host_ns'] / 1e6
        a['enqueue_ms'] = a['enqueue_ns'] / 1e6
        a['wait_ms'] = (we - wb) * TICK_NS / 1e6
        a['gemm_ms'] = (ce - cb) * TICK_NS / 1e6
        a['intersection_ms'] = max(0, min(we, ce) - max(wb, cb)) * TICK_NS / 1e6
        samples.append(a)
    require(next(rows, None) is None, 'extra sample after the scheduled jobs')
    expected = (84, ORDER_READS) if ordering else (123, READS)
    require((len(samples), total) == expected, 'inconsistent schedule or read budget', total)
    return samples


def grouped_runs(samples):
    grouped = defaultdict(lambda: defaultdict(list))
    for a in samples:
        grouped[(a['n'], a['qd'], a['reps'])][a['mode']].append(a)
    return grouped


def host_statistics(s, modes, columns):
    for mode in columns:
        runs = modes.get(mode, [])
        host = [a['host_ms'] for a in runs]
        s[mode + '_samples'] = len(runs)
        s[mode + '_ms'] = median(host) if runs else None
        s[mode + '_min_ms'] = min(host) if runs else None
        s[mode + '_max_ms'] = max(host) if runs else None
        s[mode + '_enqueue_ms'] = median(a['enqueue_ms'] for a in runs) if runs else None


def make_case(s, modes):
    visible = ('i', 'round', 'reps', 'markers', 'host_ms', 'enqueue_ms', 'sqdb', 'cqdb',
               'intersection_ms')
    traces = {mode: [{key: a[key] for key in visible} for a in runs]
              for mode, runs in modes.items()}
    return dict(summary=s, runs=traces)


def summarize(samples):
    grouped = grouped_runs(samples)
    cases = []
    for (n, qd, reps), observations in sorted(grouped.items()):
        # The two extra workloads only ran compute, serial, dual. Never insert
        # fictitious I/O samples or treat the five reference runs as matched pairs.
        source = reps if 'io' in observations else 24
        modes = dict(observations)
        modes['io'] = grouped[n, qd, source]['io']
        s = dict(n=n, qd=qd, reps=reps, io_plan_reps=source, io_borrowed=int(source != reps))
        host_statistics(s, modes, MODES)
        for mode in ('io', 'wave'):
            duration = s[mode + '_ms']
            s[mode + '_gib_s'] = n / 262144.0 * 1000 / duration if duration else None
        serial, dual = s['serial_ms'], s['dual_ms']
        saved = serial - dual
        s.update(saved_ms=saved, speedup=serial / dual, saving_pct=100 * saved / serial,
                 overlap_fraction=saved / min(s['io_ms'], s['compute_ms']))
        for key in ('wait_ms', 'gemm_ms', 'intersection_ms'):
            s['dual_' + key] = median(a[key] for a in modes['dual'])
        s['dual_intersecting_runs'] = sum(a['intersection_ms'] > 0 for a in modes['dual'])
        cases.append(make_case(s, modes))
    return cases


def summarize_ordering(samples):
    """Only compare runs from this supplementary experiment."""
    cases = []
    for (n, qd, reps), modes in sorted(grouped_runs(samples).items()):
        s = dict(n=n, qd=qd, reps=reps)
        host_statistics(s, modes, ORDER_MODES)
        shorter = min(s['io_ms'], s['compute_ms']) if 'io' in modes else None
        for mode in ORDER_MODES[2:]:
            runs = modes[mode]
            prefix = mode + '_'
            if mode != 'serial':
                duration = s[mode + '_ms']
                saved = s['serial_ms'] - duration
                s[prefix + 'saved_ms'] = saved
                s[prefix + 'speedup'] = s['serial_ms'] / duration
                s[prefix + 'saving_pct'] = 100 * saved / s['serial_ms']
                s[prefix + 'overlap_fraction'] = saved / shorter if shorter else None
                s[prefix + 'saved_vs_dual_ms'] = s['dual_ms'] - duration
            for key in ('wait_ms', 'gemm_ms', 'intersection_ms'):
                s[prefix + key] = median(a[key] for a in runs)
            s[prefix + 'intersecting_runs'] = sum(a['intersection_ms'] > 0 for a in runs)
            # Use the signed difference on each sample before taking a median.
            for marker in ('posted', 'wait_begin'):
                delta = [a['compute_begin'] - a[marker] for a in runs]
                s[prefix + 'compute_after_' + marker + '_us'] = median(delta) * TICK_NS / 1000
                s[prefix + 'compute_before_' + marker + '_runs'] = sum(t < 0 for t in delta)
        cases.append(make_case(s, modes))
    return cases


def write_summary(dest, cases):
    columns = list(cases[0]['summary'])
    writer = csv.DictWriter(dest, columns, lineterminator='\n')
    writer.writeheader()
    for case in cases:
        writer.writerow({k: format(v, '.9f') if isinstance(v, float) else v
                         for k, v in case['summary'].items()})


def render(cases, ordering=None):
    table = io.StringIO()
    write_summary(table, cases)
    page = PAGE.replace('/*DATA*/', json.dumps(cases, allow_nan=False, separators=(',', ':')))
    page = page.replace('/*CSV*/', json.dumps(table.getvalue()))
    if ordering is not None:
        extra = io.StringIO()
        write_summary(extra, ordering)
        chart = ORDERING_VIEW.replace('/*ORDER_DATA*/', json.dumps(ordering, allow_nan=False,
                                                                   separators=(',', ':')))
        chart = chart.replace('/*ORDER_CSV*/', json.dumps(extra.getvalue()))
        page = page.replace('123 次运行', '123 次运行 · <a href="#ordering">另有 84 次调度补测 ↓</a>')
        page = page.replace('<section id="method">', chart + '<section id="method">')
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='directory containing samples.csv')
    parser.add_argument('--ordering', type=Path, help='directory with independent S59_ORDERING samples.csv')
    args = parser.parse_args()
    folder = args.folder
    try:
        with (folder / 'samples.csv').open(encoding='utf-8-sig', newline='') as source:
            samples = read_samples(source)
        cases = summarize(samples)
        ordering = None
        if args.ordering is not None:
            with (args.ordering / 'samples.csv').open(encoding='utf-8-sig', newline='') as source:
                supplemental = read_samples(source, ordering=True)
            ordering = summarize_ordering(supplemental)
        page = render(cases, ordering)
        if ordering is not None:
            with (args.ordering / 'summary.csv').open('w', encoding='utf-8', newline='') as dest:
                write_summary(dest, ordering)
        with (folder / 'summary.csv').open('w', encoding='utf-8', newline='') as dest:
            write_summary(dest, cases)
        (folder / 'read59.html').write_text(page, encoding='utf-8')
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print('PASS samples={} reads={} groups={} output={}'.format(len(samples), READS, len(cases), folder))
    if ordering is not None:
        print('PASS ordering samples={} reads={} groups={} output={}'.format(
            len(supplemental), ORDER_READS, len(ordering), args.ordering))


ORDERING_VIEW = r"""
<section id="ordering">
<div class="head"><div><div class="tag">5.9  /  调度补测 · 84 次独立运行</div>
<h2>先发出首批读取，再开始计算，能否缩短总耗时？</h2></div>
<button id="order-download">导出补测 CSV ↓</button></div>
<p class="explain">普通双流允许计算先启动。<b>先提交</b>（posted）让计算流等待首批提交后的事件。<b>再延时</b>（lead）在事件后多等 50 µs，给 I/O 流更多启动时间。额外延时计入主机总耗时。</p>
<div class="table"><table><thead><tr><th>读取量</th><th>QD</th><th>计算次数</th><th>串行 ms</th><th>普通双流 ms</th><th>先提交 ms</th><th>再延时 ms</th><th>先提交加速比</th><th>再延时加速比</th></tr></thead>
<tbody id="order-table"></tbody></table></div>
<p class="note">点击读取量切换条件。加速比以补测同组串行中位数为基线。短批 5 轮，长批 3 轮。样本号从 1 重新开始，与上方原实验分开统计。</p>
<div class="head explain"><h3 id="order-name"></h3><label>设备时间线 <select id="order-round"></select></label></div>
<p id="order-baseline" class="note"></p>
<div class="table"><table><thead><tr><th>模式</th><th>较串行省 ms</th><th>较普通双流省 ms</th><th>计算起点偏移 µs</th><th>提前计算轮次</th><th>读等待 ms</th><th>交集 ms</th><th>节省 / 较短单项</th></tr></thead>
<tbody id="order-effects"></tbody></table></div>
<p class="note">计算起点偏移取每次计算开始与首批提交完成标记之差的中位数，负值表示计算先启动。节省为负表示耗时增加。表格始终展示各模式中位数。</p>
<div id="order-traces" aria-live="polite"></div>
<p class="note explain">时间线按各自设备起点对齐，同一刻度下对照独立运行。蓝色表示读等待，紫色表示计算，竖线表示首批提交完成。默认各取主机耗时为中位数的一轮，不同模式可能来自不同轮次。标记区间交叠不能单独证明实际硬件并行。</p>
<details><summary>查看该条件全部补测样本</summary>
<div class="table"><table><thead><tr><th>模式</th><th>样本</th><th>轮次</th><th>主机 ms</th><th>入队 ms</th><th>设备 ms</th><th>计算起点偏移 µs</th><th>交集 ms</th><th>SQ / CQ 门铃</th></tr></thead>
<tbody id="order-raw"></tbody></table></div></details>
<p class="note explain">补测按 S59_ORDERING 计划单独核验，共 6,701,056 条读请求。先提交模式要求计算不早于首批提交完成标记，再延时模式额外要求两者至少相隔 1,250 个设备时钟周期。</p>
</section>
<script>
document.addEventListener('DOMContentLoaded',()=>{
  const data=/*ORDER_DATA*/;
  const schedule=['serial','dual','posted','lead'];
  const title={...names,dual:'普通双流',posted:'先提交',lead:'再延时'};
  let index=0;
  const choice=el('order-round');
  el('order-table').innerHTML=data.map(({summary:s},i)=>'<tr>'+cells([
    '<button data-idx="'+i+'" aria-label="补测 '+label(s)+'">'+volume(s)+'</button>',s.qd,s.reps,
    ...schedule.map(k=>fmt(s[k+'_ms'])),rate(s.posted_speedup),rate(s.lead_speedup)])+'</tr>').join('');
  for(const button of el('order-table').querySelectorAll('button')){
    button.closest('tr').style.cursor='pointer';
    button.closest('tr').onclick=()=>change(+button.dataset.idx);
  }
  function change(i){
    index=i;
    const {summary:s,runs}=data[i];
    for(const b of el('order-table').querySelectorAll('button')){
      b.setAttribute('aria-pressed',+b.dataset.idx===i);
      b.closest('tr').style.background=+b.dataset.idx===i?'var(--pale)':'';
    }
    el('order-name').textContent=label(s);
    el('order-baseline').textContent=s.io_samples?'本组仅读 '+ms(s.io_ms)+'，仅计算 '+ms(s.compute_ms)+'。':
      '长批补测没有仅读和仅计算样本，归一化节省比例留空。';
    choice.innerHTML='<option value="0">各模式中位样本</option>'+runs.dual.map(r=>
      '<option value="'+r.round+'">第 '+r.round+' 轮</option>').join('');
    choice.value='0';
    el('order-effects').innerHTML=schedule.slice(1).map(k=>{
      const frac=s[k+'_overlap_fraction'];
      return '<tr>'+cells([title[k],fmt(s[k+'_saved_ms']),fmt(s[k+'_saved_vs_dual_ms']),
        fmt(s[k+'_compute_after_posted_us'],2),s[k+'_compute_before_posted_runs']+' / '+s[k+'_samples'],
        fmt(s[k+'_wait_ms']),fmt(s[k+'_intersection_ms']),frac===null?'—':pct(frac)])+'</tr>';
    }).join('');
    el('order-raw').innerHTML=Object.keys(title).filter(k=>runs[k]).map(k=>runs[k].map(r=>{
      const [,posted,,,cb,,end]=r.markers;
      return '<tr>'+cells([title[k],'#'+r.i,r.round,fmt(r.host_ms),fmt(r.enqueue_ms),fmt(end),
        cb===null||posted===null?'—':fmt(1000*(cb-posted),2),fmt(r.intersection_ms),r.sqdb+' / '+r.cqdb])+'</tr>';
    }).join('')).join('');
    draw();
  }
  function draw(){
    const {runs}=data[index];
    const selected=schedule.map(k=>{
      const rows=runs[k];
      return +choice.value?rows.find(r=>r.round===+choice.value):
        rows.slice().sort((a,b)=>a.host_ms-b.host_ms)[Math.floor(rows.length/2)];
    });
    const max=Math.max(...selected.map(r=>r.markers[6]));
    const x=t=>100*t/max+'%';
    const ticks=[0,.25,.5,.75,1].map(f=>'<span>'+fmt(max*f,2)+'</span>').join('');
    el('order-traces').innerHTML='<div class="lane axis explain"><span>设备时间</span><div class="ticks">'+ticks+'</div><span>主机 ms</span></div>'+
      selected.map((r,i)=>{
        const [,posted,wb,we,cb,ce]=r.markers;
        const stripe=(a,b,y,color)=>'<span class="part" style="top:'+y+'%;height:42%;left:'+x(a)+
          ';width:'+x(b-a)+';background:'+color+'" title="'+fmt(a,5)+' – '+fmt(b,5)+' ms"></span>';
        return '<div class="lane"><span>'+title[schedule[i]]+' <small>#'+r.i+'</small></span>'+
          '<span class="track" style="height:34px">'+stripe(wb,we,3,colors.io)+stripe(cb,ce,55,colors.compute)+
          '<span class="part" style="left:'+x(posted)+';border-left:2px solid #142c42" title="首批提交完成 '+fmt(posted,5)+' ms"></span></span>'+
          '<span>'+fmt(r.host_ms)+'</span></div>';
      }).join('');
  }
  choice.onchange=draw;
  el('order-download').onclick=()=>{
    const url=URL.createObjectURL(new Blob([/*ORDER_CSV*/],{type:'text/csv;charset=utf-8'}));
    const a=document.createElement('a');a.href=url;a.download='ordering-summary.csv';a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  change(0);
});
</script>
"""



PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>5.9 · HCU 读取与计算重叠</title>
<style>
:root{--ink:#152b42;--muted:#52687b;--line:#d8e0e8;--accent:#006c67;--pale:#e4f4f0;--warn:#a7431f}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f8;color:var(--ink);font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1190px;margin:auto;padding:32px 26px}
header{display:flex;justify-content:space-between;align-items:center;gap:20px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,3.6vw,37px);line-height:1.4;letter-spacing:-.02em}
h2{font-size:19px}h3{font-size:16px}
small,.note,footer{color:var(--muted);font-size:13px}
section{margin-top:20px;padding:22px 25px;background:white;border:1px solid var(--line);border-radius:15px}
.tag{font-size:12px;letter-spacing:.11em;color:var(--accent);font-weight:bold;margin-bottom:4px}
button,select{cursor:pointer;font:inherit;color:inherit;background:white;border:1px solid var(--line);border-radius:7px;padding:6px 12px}
button:focus-visible,select:focus-visible{outline:3px solid #007b9e;outline-offset:1px}
button:hover,select:hover{border-color:var(--accent)}
.head{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
#insight{margin:15px 0 8px;font-size:16px}
#insight strong{color:var(--accent)}
.table{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:14px}
th{font-size:13px;font-weight:500;color:var(--muted)}
td,th{padding:9px 10px;border-bottom:1px solid #e6ebef}
td:first-child,th:first-child{text-align:left;padding-left:8px}
#matrix tr{cursor:pointer}
#matrix tr:hover{background:#f5f9fa}#matrix tr.active{background:var(--pale);box-shadow:inset 3px 0 var(--accent)}
#matrix button{background:transparent;border:none;padding:0 5px;font-weight:600}
.speed{color:var(--accent);font-weight:700}.loss{color:var(--warn)}
.table+.note,.explain{margin-top:12px}
#detail{background:#102d43;color:#fff;padding:20px 25px;border-radius:15px 15px 0 0}
#detail .note{color:#c6d8e3}
#name{font-size:18px}
#stats{display:grid;grid-template-columns:repeat(4,1fr);margin-top:15px;gap:12px}
#stats div{border-left:2px solid #4ea5a5;padding-left:12px;font-size:13px;color:#c6d8e3}
#stats b{display:block;font-size:24px;color:white}
#views{padding:0;overflow:hidden}
.chart{padding:20px 25px}
.chart+.chart{border-top:1px solid var(--line)}
#bars{margin:12px 0 8px}
.bar{width:100%;display:grid;grid-template-columns:110px 1fr 93px 145px;align-items:center;gap:12px;border:1px solid transparent;font-size:14px;text-align:right;padding:7px 9px}
.bar[aria-pressed=true]{border-color:#9acbc4;background:#f1faf8}
.bar:hover{background:#f4f8fb}
.bar span:first-child{text-align:left}
.track{position:relative;height:18px;border-radius:4px;background:#eff3f6}
.fill,.range,.part{position:absolute}
.fill{height:100%;left:0;border-radius:4px}
.range{top:5px;height:8px;border-inline:2px solid #172f41;background:linear-gradient(transparent 3px,#172f41 3px,#172f41 5px,transparent 5px)}
#timeline{margin-top:14px}
.lane{display:grid;grid-template-columns:110px 1fr 93px;align-items:center;gap:12px;padding:5px 9px;font-size:14px}
.lane span:last-child{text-align:right}
.axis{font-size:12px;color:var(--muted)}
.axis .ticks{display:flex;justify-content:space-between}
.lane .track{height:22px;background:repeating-linear-gradient(90deg,#d8e0e8 0 1px,#f2f5f8 1px 25%)}
.part{height:100%;min-width:1px;border-radius:3px}
#meta{margin-top:10px;color:var(--muted);font-size:13px}
#sample{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
details{margin-top:14px}summary{cursor:pointer;color:var(--accent);font-weight:600}
#method p{margin-top:8px;color:#344d63}
code{font-size:13px;color:var(--accent)}
footer{padding:16px 5px}
@media(max-width:720px){
main{padding:16px 10px}section,.chart,#detail{padding:16px 12px}
#stats{grid-template-columns:1fr 1fr}#stats b{font-size:21px}
header{align-items:flex-start;flex-wrap:wrap;gap:8px}
.bar,.lane{grid-template-columns:80px 1fr 75px;gap:6px;font-size:13px;padding:7px 2px}
.bar small{display:none}.axis .ticks span:nth-child(even){display:none}.axis{font-size:11px}
td,th{padding:8px}
}
@media print{body{background:white}main{padding:0}section,.chart{break-inside:avoid}*{print-color-adjust:exact}#views{break-inside:auto}}
</style>
<main>
<header><div><div class="tag">HCU  ·  NVMe  /  实验 5.9</div>
<h1>双流能节省多少等待时间？</h1>
<p class="note">单盘 4 KiB 离散读 × 独立 FP32 SGEMM（4096³） · 正式读接口 · 123 次运行</p></div>
<button id="download">导出汇总 CSV ↓</button></header>
<section>
<div class="head"><h2>串行与双流的主机总耗时</h2><small>单位为 ms，各模式独立取中位数</small></div>
<p id="insight"></p>
<div class="table"><table>
<thead><tr><th>读取量</th><th>QD</th><th>计算次数</th><th>串行</th><th>双流</th><th>节省</th><th>加速比</th><th>节省 / 较短单项</th><th>设备区间交集</th></tr></thead>
<tbody id="matrix"></tbody></table></div>
<p class="note">选择任一行查看逐轮数据。带 * 的两组各测 3 轮，仅读基线借用同读取量、QD512、计划计算 24 次的 5 轮结果。其余各组测 5 轮。各模式是独立运行，未做样本配对。</p>
</section>
<section id="views">
<div id="detail" aria-live="polite"><h2 id="name"></h2><div id="stats"></div></div>
<div class="chart">
<div class="head"><h2>各模式主机耗时</h2><small>条长为中位数，黑线为最小值至最大值，越短越快</small></div>
<div id="bars"></div><p id="source" class="note"></p>
</div>
<div class="chart">
<div class="head"><h2>单次运行的设备时间线</h2><div id="sample"><label for="round" id="mode"></label><select id="round"></select></div></div>
<p class="note">点选上方条形切换模式。默认展示该模式主机耗时处于中位数的那一轮。各条带使用同一次运行的设备时钟。</p>
<div id="timeline"></div><p id="meta"></p>
<details><summary>展开本模式全部样本</summary>
<div class="table"><table><thead><tr><th>样本</th><th>轮次</th><th>主机 ms</th><th>入队 ms</th><th>设备 ms</th><th>交集 ms</th><th>SQ 门铃</th><th>CQ 门铃</th></tr></thead>
<tbody id="raw"></tbody></table></div></details>
</div>
</section>
<section id="method"><h2>如何读这张图</h2>
<p><b>主机时间。</b> 从开始入队到两流汇合后的单次同步返回，包含 HIP 启动、正式接口在设备侧准备并提交读取、等待与搬运、独立计算和汇合。请求数组准备及上传、结果校验和会话开关在计时区间外。入队时间已包含在主机总耗时内。</p>
<p><b>调度。</b> 串行在读等待完成后计算。拆分将计算插入同一流的首次提交与等待之间，首批请求可能已在 SSD 上推进，后续补发要等计算结束。双流把读提交和等待放在 I/O 流，主流独立计算并汇合。分批仅读为原三参数接口对照，只测 1 GiB、QD1023。仅读及分批仅读均执行 0 次计算，仅计算模式读取 0 页。</p>
<p><b>节省与加速。</b> 节省为串行减双流，加速比为串行除以双流。节省再除以仅读与仅计算中较短的一项，衡量可隐藏时间中实际省下的比例。不同运行的波动可能让比例小于 0 或超过 100%，这里保留原值。</p>
<p><b>区间交集。</b> 通过 25 MHz 设备时钟（40 ns / tick）求每轮 <code>read_wait</code> 和计算起止标记的交集，再取中位数。这些标记围住的区间含排队与调度等待，交集只能辅助判断两流重叠，无法单独证明 SSD DMA 和矩阵指令同时执行。</p>
<p><b>适用范围。</b> 在同一 1 GiB 全零介质区间离散读取，目标页单独打散。全零参考可检验覆盖，无法分辨零页之间的错配。独立 SGEMM 不消费读取结果，本演示没有测量真实模型的推理加速。</p>
</section>
<footer>来源为 samples.csv · 依照 hcu_overlap_plan.hpp 核对 123 次计划、15,269,888 条读请求、门铃计数范围和时间戳顺序。</footer>
</main>
<script>
'use strict';
const cases=/*DATA*/;
const names={io:'仅读',compute:'仅计算',wave:'分批仅读',serial:'串行',split:'拆分',dual:'双流'};
const colors={io:'#4276ab',compute:'#8965b4',wave:'#94a8b8',serial:'#5c7087',split:'#cc8c38',dual:'#009384'};
const el=id=>document.getElementById(id),fmt=(x,n=3)=>x.toFixed(n),ms=x=>fmt(x)+' ms';
const pct=x=>fmt(x*100,1)+'%',rate=x=>fmt(x,2)+'×';
const volume=s=>s.n===8192?'32 MiB':'1 GiB';
const label=s=>volume(s)+' · QD'+s.qd+' · SGEMM × '+s.reps;
const cells=xs=>xs.map(x=>'<td>'+x+'</td>').join('');
let current=0,mode='dual';
function overview(){
  const best=cases.map(c=>c.summary).sort((a,b)=>b.speedup-a.speedup)[0];
  const small=cases.filter(c=>c.summary.n===8192).map(c=>c.summary.saving_pct);
  el('insight').innerHTML='最高加速比为 <strong>'+rate(best.speedup)+'</strong>，对应 '+label(best)+'。主实验中 32 MiB 两组耗时降幅为 '+small.map(x=>fmt(x,2)+'%').join(' 和 ')+'。';
  el('matrix').innerHTML=cases.map(({summary:s},i)=>'<tr data-idx="'+i+'">'+cells([
    '<button aria-label="查看 '+label(s)+'">'+volume(s)+'</button>',s.qd,s.reps+(s.io_borrowed?' *':''),
    fmt(s.serial_ms),fmt(s.dual_ms),fmt(s.saved_ms),
    '<span class="speed '+(s.speedup<1?'loss':'')+'">'+rate(s.speedup)+'</span>',
    pct(s.overlap_fraction),fmt(s.dual_intersection_ms)])+'</tr>').join('');
  for(const tr of el('matrix').rows)tr.onclick=()=>selectCase(+tr.dataset.idx);
}
function selectCase(i){
  current=i;
  const {summary:s,runs}=cases[i];
  for(const tr of el('matrix').rows){
    tr.classList.toggle('active',+tr.dataset.idx===i);
    tr.querySelector('button').setAttribute('aria-pressed',+tr.dataset.idx===i);
  }
  el('name').textContent=label(s)+'  ·  '+s.dual_samples+' 轮';
  el('stats').innerHTML=[['主机节省',ms(s.saved_ms)],['加速比',rate(s.speedup)],['总耗时降幅',fmt(s.saving_pct,1)+'%'],['等待与计算有交集',s.dual_intersecting_runs+' / '+s.dual_samples+' 轮']].map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
  const keys=Object.keys(names).filter(k=>runs[k]);
  const max=Math.max(...keys.map(k=>s[k+'_max_ms']))*1.01;
  const pos=x=>100*x/max+'%';
  el('bars').innerHTML=keys.map(k=>{
    const a=s[k+'_min_ms'],b=s[k+'_max_ms'],m=s[k+'_ms'];
    return '<button class="bar" data-mode="'+k+'" title="'+names[k]+' · '+runs[k].length+' 轮 · '+ms(m)+'">'+
      '<span>'+names[k]+(k==='io'&&s.io_borrowed?' *':'')+'</span>'+
      '<span class="track"><span class="fill" style="background:'+colors[k]+';width:'+pos(m)+'"></span>'+
      '<span class="range" style="left:'+pos(a)+';width:'+pos(b-a)+'"></span></span>'+
      '<b>'+ms(m)+'</b><small>'+fmt(a)+' – '+fmt(b)+'</small></button>';
  }).join('');
  for(const bar of el('bars').children)bar.onclick=()=>selectMode(bar.dataset.mode);
  el('source').textContent='仅读的主机口径带宽 '+fmt(s.io_gib_s,2)+' GiB/s。'+
    (s.wave_samples?'同组分批仅读 '+fmt(s.wave_gib_s,2)+' GiB/s。':'')+
    (s.io_borrowed?'* 仅读借用 QD512、计划计算 24 次的 5 轮数据。该组未测拆分。':'');
  selectMode('dual');
}
function selectMode(k){
  mode=k;
  for(const bar of el('bars').children)bar.setAttribute('aria-pressed',bar.dataset.mode===mode);
  const runs=cases[current].runs[mode];
  const mid=runs.slice().sort((a,b)=>a.host_ms-b.host_ms)[Math.floor(runs.length/2)];
  el('mode').textContent=names[k]+(k==='io'&&cases[current].summary.io_borrowed?'（借用）':'');
  el('round').innerHTML=runs.map((r,i)=>'<option value="'+i+'" '+(r===mid?'selected':'')+'>第 '+r.round+' 轮 · #'+r.i+'</option>').join('');
  el('raw').innerHTML=runs.map(r=>'<tr>'+cells(['#'+r.i,r.round,fmt(r.host_ms),fmt(r.enqueue_ms),fmt(r.markers[6]),fmt(r.intersection_ms),r.sqdb,r.cqdb])+'</tr>').join('');
  drawSample();
}
function drawSample(){
  const r=cases[current].runs[mode][+el('round').value];
  const [sb,posted,wb,we,cb,ce,end]=r.markers;
  function lane(name,start,stop,color){
    if(start===null)return '';
    const duration=Math.max(0,stop-start);
    const part=duration?'<span class="part" style="left:'+100*start/end+'%;width:'+100*duration/end+'%;background:'+color+'" title="'+fmt(start,5)+' – '+fmt(stop,5)+' ms"></span>':'';
    return '<div class="lane"><span>'+name+'</span><span class="track">'+part+'</span><span>'+ms(duration)+'</span></div>';
  }
  const ticks=[0,.25,.5,.75,1].map(f=>'<span>'+fmt(end*f,2)+'</span>').join('');
  el('timeline').innerHTML='<div class="lane axis"><span>相对起点</span><div class="ticks">'+ticks+'</div><span>ms</span></div>'+
    lane('提交准备',sb,posted,'#8ab9dc')+lane('读等待',wb,we,colors.io)+lane('独立计算',cb,ce,colors.compute)+
    (cb===null||wb===null?'':lane('区间交集',Math.max(wb,cb),Math.min(we,ce),colors.dual));
  el('meta').textContent='样本 #'+r.i+' · 主机 '+ms(r.host_ms)+' · 入队 '+ms(r.enqueue_ms)+' · 设备起点到汇合 '+ms(end)+
    ' · SQ / CQ 门铃 '+r.sqdb+' / '+r.cqdb;
}
el('round').onchange=drawSample;
el('download').onclick=()=>{
  const url=URL.createObjectURL(new Blob([/*CSV*/],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download='summary.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
overview();
selectCase(cases.findIndex(c=>c.summary.qd===512&&c.summary.reps===24));
</script></html>"""


if __name__ == '__main__':
    main()
