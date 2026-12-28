"""Analyze a locality-only trace from hisparse_locality_overlay.py.

python -B hisparse_locality.py A4/trace B128/trace --out analysis

Each input directory describes one wave. No torch, weights or device required.
"""
import argparse
from array import array
from collections import Counter, defaultdict
import csv
import json
from math import prod
from pathlib import Path


KINDS = ("topk", "hbm_miss", "ssd_miss")
METHOD = dict(
    unit="A position is a request-relative compressed C4 index. Match only within one request and decode step.",
    adjacent="Sum of intersections / total next-layer positions. Jaccard uses total union. "
             "C4 indices 0..20 correspond to model layers 2,4,...,42 for the 0731 model.",
    random="Independent uniform subsets of observed sizes drawn from the same c4_len. "
           "Expected intersection = previous_count * next_count / c4_len. "
           "This null model ignores eligibility, temporal locality and forced newest-slot hits.",
    same_blocks="Per layer, 64 consecutive positions per row. Seven values and scales per "
                "4096-byte block, final slot 63 in its own block. No cross-step staging.",
    cross="Group adjacent C4 layers [0..6], [7..13], [14..20]. Each block stores "
          "one logical position across a group. Hold neither blocks nor predictions across steps. "
          "No lookahead. Read on first demand. no_hold rereads on every layer; prev holds "
          "only blocks used in the immediately preceding layer; keep7 retains through group end.",
    bounds="Freeze the observed demand set. Repacking may change DDR promotion and future misses. "
           "Only same_blocks for ssd_miss is checked against MemorySSD read counters. "
           "Native has no SSD misses. TopK and HBM-miss rows are hypothetical block demands. "
           "No device latency, bandwidth, write cost or scheduler speedup is inferred.",
    tail="Use steps 1..output_tokens-1. Drop a possible extra scheduled final forward.",
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def pct(a, b):
    return 100 * a / b if b else None


def same_blocks(positions):
    return len({(p // 64, p % 64 // 7) for p in positions})


def read_wave(path, layers):
    """Pack integer columns to avoid retaining millions of Python integer objects."""
    requests = {}
    files = [path] if path.is_file() else sorted(path.glob("hisparse-*.jsonl"))
    for f in files:
        with f.open(encoding="utf-8") as stream:
            for line in stream:
                e = json.loads(line)
                if not e.get("rid", "").startswith("local-"):
                    continue
                key = (e["rank"], e["pid"], e["admission"], e["rid"])
                if e["event"] == "start":
                    check(key not in requests, f"duplicate admission {key}")
                    requests[key] = dict(meta=e, steps=defaultdict(dict))
                    continue
                check(key in requests and "end" not in requests[key], f"orphan event {key}")
                req = requests[key]
                if e["event"] == "end":
                    req["end"] = e
                    continue
                check(e["event"] == "layer", f"unexpected event {key}")
                step, layer, length = e["step"], e["layer_id"], e["c4_len"]
                where = f"{key} step {step} layer {layer}"
                check(0 <= layer < layers and step >= 1 and length > 0, where)
                check(layer not in req["steps"][step], f"duplicate {where}")
                check(e["backend"] == req["meta"]["backend"], f"changed backend {where}")
                top, hbm, ssd = (e[k + "_pos"] for k in KINDS)
                check(len(top) == len(set(top)) == e["valid_topk"] <= e["top_k"]
                      and all(0 <= p < length for p in top), f"invalid TopK {where}")
                check(len(hbm) == len(set(hbm)) == e["miss_count"] == len(top) - e["hbm_hits"]
                      and set(hbm).issubset(top), f"invalid miss set {where}")
                check(e["ddr_hits"] + e["ssd_misses"] == len(hbm), f"invalid DDR count {where}")
                fields = [top, hbm]
                if e["backend"] == "native":
                    check(ssd is None and e["read_blocks"] == e["ssd_misses"] == 0, where)
                else:
                    check(e["backend"] == "memory" and ssd is not None, where)
                    check(len(ssd) == len(set(ssd)) == e["ssd_misses"]
                          and set(ssd).issubset(hbm) and same_blocks(ssd) == e["read_blocks"],
                          f"invalid MemorySSD reads {where}")
                    fields.append(ssd)
                req["steps"][step][layer] = (length, [array("I", seq) for seq in fields])
    check(requests, f"no local- admissions in {path}")
    check(len({key[-1] for key in requests}) == len(requests), "duplicate or retracted request ID")
    for key, r in requests.items():
        check("end" in r, f"unfinished request {key}")
        count = r["end"]["output_tokens"] - 1
        n = r["end"]["steps"]
        check(count > 0 and n in (count, count + 1) and sorted(r["steps"]) == list(range(1, n + 1)),
              f"unexpected decode length {key}")
        for step, group in r["steps"].items():
            check(set(group) == set(range(layers)) and len({v[0] for v in group.values()}) == 1,
                  f"incomplete or inconsistent layers {key} step {step}")
        if n > count:
            del r["steps"][n]
    return requests


def accumulate(layout, pairs, sets, length):
    """One scope, one request and one step. Each group begins with empty staging."""
    layout["steps"] += 1
    layout["items"] += sum(map(len, sets))
    layout["same_blocks"] += sum(same_blocks(s) for s in sets)
    for i, (a, b) in enumerate(zip(sets, sets[1:])):
        pair = pairs[i]
        pair.update(observations=1, previous=len(a), following=len(b),
                    shared=len(a & b), union=len(a | b), random_shared=len(a) * len(b) / length)
    for i in range(0, len(sets), 7):
        group = sets[i:i + 7]
        touched = set().union(*group)
        layout["keep7"] += len(touched)
        layout["peak_group_blocks"] = max(layout["peak_group_blocks"], len(touched))
        layout["prev"] += len(group[0]) + sum(len(b - a) for a, b in zip(group, group[1:]))
        layout["random_keep7"] += length * (1 - prod(1 - len(s) / length for s in group))


def overlap(total):
    return dict(**total, overlap_pct=pct(total["shared"], total["following"]),
                random_pct=pct(total["random_shared"], total["following"]),
                jaccard_pct=pct(total["shared"], total["union"]))


def evaluate(path, layers=21):
    reqs = read_wave(path, layers)
    arm = path.parent.name if path.name == "trace" else path.name
    result = dict(layout=[], adjacent=[], requests=[])
    configs = {(r["meta"]["backend"], r["meta"]["hot_size"], r["meta"]["top_k"])
               for r in reqs.values()}
    check(len(configs) == 1, f"mixed settings in {path}")
    backend, hot, top_k = configs.pop()
    kinds = KINDS[:2] if backend == "native" else KINDS
    layouts = [Counter() for k in kinds]
    pairs = [[Counter() for _ in range(layers - 1)] for k in kinds]
    for req in reqs.values():
        meta = req["meta"]
        counts = Counter()
        for group in req["steps"].values():
            length = group[0][0]
            for n, kind in enumerate(kinds):
                sets = [set(group[i][1][n]) for i in range(layers)]
                counts[kind] += sum(map(len, sets))
                accumulate(layouts[n], pairs[n], sets, length)
        result["requests"].append(dict(arm=arm, rid=meta["rid"], rank=meta["rank"],
                                       prompt_tokens=meta["prompt_tokens"], steps=len(req["steps"]),
                                       scheduled=req["end"]["steps"], **counts))
    for kind, layout, layer_pairs in zip(kinds, layouts, pairs):
        key = dict(arm=arm, backend=backend, top_k=top_k, hot=hot, kind=kind)
        total = Counter()
        for i, pair in enumerate(layer_pairs):
            total.update(pair)
            result["adjacent"].append(dict(**key, c4_from=i, c4_to=i + 1,
                                           same_group=(i // 7 == (i + 1) // 7), **overlap(pair)))
        row = dict(**key, requests=len(reqs), **layout, **overlap(total))
        row["no_hold"] = row["items"]
        for mode in ("same_blocks", "no_hold", "prev", "keep7"):
            row[f"{mode}_mib"] = row[mode] / 256
            row[f"{mode}_saved_pct"] = pct(row["same_blocks"] - row[mode], row["same_blocks"])
        result["layout"].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=21)
    args = parser.parse_args()
    check(args.layers > 1, "need at least two C4 layers")
    results = [evaluate(p.resolve(), args.layers) for p in args.traces]
    args.out.mkdir(parents=True, exist_ok=True)
    combined = {"method": METHOD}
    for name in ("layout", "adjacent", "requests"):
        rows = combined[name] = [row for result in results for row in result[name]]
        with (args.out / f"locality-{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "locality.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    for row in combined["layout"]:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
