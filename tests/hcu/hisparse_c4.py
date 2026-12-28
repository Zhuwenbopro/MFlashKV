"""Paired DeepSeek V4 C4 miss replay with the installed SGLang kernels.

Synthetic TopK microbenchmark only. No model, attention or server. Reads one
caller-selected extent, or substitutes HBM for the SSD with --memory.
Provide dsv4_lab.py through --lab-dir or PYTHONPATH.
"""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch

from mflashkv import HcuStorage
from mflashkv.hisparse_c4 import Dsv4Replay


class MemoryReplay:
    def __init__(self, source):
        self.src = source.to("cuda:0").view(-1, 4096)

    def read_pages_into(self, out, offsets):
        idx = torch.tensor(offsets, dtype=torch.int64, device="cuda:0")
        out.view(-1, 4096).copy_(self.src.index_select(0, idx))
        torch.cuda.current_stream(0).synchronize()


def _baseline(lab, store, plan, exported, io, target):
    """Same CPU export, NumPy mapping and index-based scatter as dsv4_lab."""
    start = clock()
    for name, buf in exported.items():
        buf.copy_(plan[name], non_blocking=True)
    lab._sync()
    n = exported["miss_count"].item()
    src = exported["miss_src"][0, :n].numpy()
    dst = exported["miss_dst"][0, :n].numpy()
    snap = clock()
    pages, indices = lab._mapping(src, dst)
    gather, scatter = lab._gpu(indices).unbind(0)
    stage = io[lab.BLOCK:(len(pages) + 1) * lab.BLOCK]
    lab._sync()
    mapped = clock()
    store.read_pages_into(stage, pages)
    lab._sync()
    read = clock()
    selected = stage.view(torch.int64).index_select(0, gather)
    target.view(torch.int64).index_copy_(0, scatter, selected)
    lab._sync()
    end = clock()
    return pages, src, dst, dict(export=snap - start, map_upload=mapped - snap,
                                 ssd_io=read - mapped, ssd_scatter=end - read)


def _verify_stage(lab, io, pages, raw, guard):
    n = len(pages)
    snapshot = io.cpu().numpy().reshape(-1, lab.BLOCK)
    lab._require(np.all(snapshot[0] == guard) and np.all(snapshot[1 + n:] == guard),
                 "staging guard modified")
    lab._require(np.array_equal(snapshot[1:1 + n], raw.reshape(-1, lab.BLOCK)[pages]),
                 "staged blocks differ from the CPU reference")


@torch.inference_mode()
def run(store, source, check, *, lab, replay, rounds=24, warmup=2):
    """Accept the original lab's Reader or MemoryReplay and a CPU reference."""
    lab._require(source.device.type == "cpu" and source.dtype == torch.uint8
                 and source.is_contiguous() and source.shape == (lab.SIZE,),
                 "expected a contiguous CPU uint8 reference for the entire extent")
    planner, copy = lab._kernels()
    host = source if source.is_pinned() else source.pin_memory()
    state, plan, locs, initial, lru = lab._setup(host, lab.SLOTS)
    exported = {k: torch.empty_like(plan[k], device="cpu", pin_memory=True)
                for k in ("miss_src", "miss_dst", "miss_count")}
    block = lab.BLOCK
    bufs = {key: torch.empty(lab.NBUF + 2 * block, device=lab.DEVICE, dtype=torch.uint8)
            for key in ("ddr", "ssd", "fast")}
    dst = {k: buf[block:-block] for k, buf in bufs.items()}
    io = torch.empty_like(replay.staging)
    raw = source.numpy()
    rng = np.random.default_rng(lab.SEED)
    orders = list(itertools.permutations(bufs))
    results, total_pages = [], 0
    for n in (1, 8, 32, 128):
        for case in ("clustered", "scattered"):
            samples, counts = [], []
            for r in range(-warmup, rounds):
                lab._require(check() is not False, "cancelled")
                cold = lab._cold(rng, n, case)
                topk = np.r_[np.arange(lab.K - n, dtype=np.int32), cold]
                rng.shuffle(topk)
                missing = topk[topk >= lab.HOT]
                targets = locs[lab.K - n:lab.K]
                expected_locs = topk.copy()
                expected_locs[topk < lab.HOT] = locs[topk[topk < lab.HOT]]
                expected_locs[topk >= lab.HOT] = targets
                gpu_topk = lab._gpu(topk[None])
                guard = 0xA5 if r % 2 else 0x5A
                for buf in (*bufs.values(), io, replay.staging):
                    buf.fill_(guard)
                state["device_buffer_tokens"].copy_(initial)
                state["lru_slots"].copy_(lru)
                lab._sync()
                start = clock()
                planner(**state, top_k_tokens=gpu_topk, device_buffer=dst["ddr"])
                lab._sync()
                times = dict(plan=clock() - start)
                for route in orders[r % len(orders)]:
                    begin = clock()
                    if route == "ddr":
                        lab._replay(copy, plan, host, dst["ddr"])
                        lab._sync()
                        times["ddr_replay"] = clock() - begin
                    elif route == "ssd":
                        pages, src, out, phases = _baseline(lab, store, plan, exported, io, dst["ssd"])
                        times["ssd_after_plan"] = clock() - begin
                        times.update(phases)
                    else:
                        fast = replay.replay(store, plan, dst["fast"])
                        times["fast_after_plan"] = clock() - begin
                        for name in ("export", "map", "ssd_io", "scatter"):
                            times["fast_" + name] = fast[name + "_ns"]
                times["ddr_total"] = times["plan"] + times["ddr_replay"]
                times["ssd_total"] = times["plan"] + times["ssd_after_plan"]
                times["fast_total"] = times["plan"] + times["fast_after_plan"]
                lab._require(fast["misses"] == n and fast["pages"] == pages
                             and np.array_equal(src, missing) and np.array_equal(out, targets),
                             "C4 plan or sorted 4 KiB page list mismatch")
                lab._require(np.array_equal(state["top_k_device_locs"][0].cpu().numpy(),
                                            expected_locs), "TopK slot mismatch")
                expected = lab._reference(raw, missing, targets, guard)
                for name, buf in bufs.items():
                    lab._require(np.array_equal(buf.cpu().numpy(), expected),
                                 f"{name} payload or guard mismatch {case} n={n} r={r}")
                for stage in (io, replay.staging):
                    _verify_stage(lab, stage, pages, raw, guard)
                total_pages += 2 * len(pages)
                if r >= 0:
                    samples.append(times)
                    counts.append(len(pages))
            latency = {}
            for phase in samples[0]:
                p50, p95 = lab._summary([s[phase] for s in samples], 1000)
                latency[phase] = dict(p50_us=p50, p95_us=p95)
            results.append(dict(case=case, misses=n, useful_bytes=n * lab.ITEM,
                                ssd_pages_per_round=counts, samples_ns=samples, latency=latency,
                                read_amplification=sum(counts) * block / (rounds * n * lab.ITEM)))
    return dict(results=results, seed=lab.SEED, top_k=lab.K, hot_slots=lab.HOT, batch=1,
                model_inference=False, synthetic_topk=True, source_all_zero=not bool(raw.any()),
                measured_rounds=rounds, warmup_rounds=warmup, guards_and_payloads_verified=True,
                blocks_read_both_replays_including_warmup=total_pages,
                timing="Wall clock through stream completion. One real SGLang skip_io plan, "
                       "rotating DDR/NumPy/compact replay order. fast_scatter includes upload. "
                       "Excludes setup, TopK generation and checks. Equal page contents can "
                       "mask incorrect reads. No model or attention execution.")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--library-c4", required=True)
    ap.add_argument("--lab-dir", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--library-hbm")
    group.add_argument("--memory", action="store_true")
    ap.add_argument("--first-block", type=int)
    ap.add_argument("--block-count", type=int)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--qid", type=int, default=1)
    ap.add_argument("--pattern", type=Path, help="Existing reference bytes, never written to SSD")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--cancel-file", type=Path, default=Path("/gate/CANCEL"))
    ap.add_argument("--output", type=Path, help="New JSON file including raw samples")
    args = ap.parse_args()
    if not args.memory and (args.first_block is None or args.first_block < 0 or
                            args.block_count is None):
        ap.error("SSD access requires --first-block and --block-count")
    if args.rounds < 1 or args.warmup < 0:
        ap.error("expected positive rounds and nonnegative warmup")
    if args.output and args.output.exists():
        ap.error("output file already exists")
    if args.lab_dir:
        spec = importlib.util.spec_from_file_location("dsv4_lab", args.lab_dir / "dsv4_lab.py")
    else:
        spec = importlib.util.find_spec("dsv4_lab")
    if spec is None:
        ap.error("provide --lab-dir containing dsv4_lab.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    blocks = args.block_count if args.block_count is not None else 32768
    # Only this private module instance uses the selected test extent.
    lab.SIZE = blocks * lab.BLOCK
    lab.SLOTS = lab.SIZE // lab.ROW * lab.PAGE
    if not 261 <= lab.SLOTS // lab.PAGE or blocks > 32768:
        ap.error("select 261 or more full C4 rows and at most 128 MiB")
    if args.pattern and args.pattern.stat().st_size != lab.SIZE:
        ap.error("reference must span exactly the selected region")

    def check():
        if args.cancel_file.exists():
            raise RuntimeError("cancelled")
        return True

    check()
    info = lab.preflight()
    replay = Dsv4Replay(library=args.library_c4, block_count=blocks, device=0)
    source = torch.empty(lab.SIZE, dtype=torch.uint8, device="cpu", pin_memory=True)
    if args.pattern:
        with args.pattern.open("rb") as f:
            if f.readinto(source.numpy()) != lab.SIZE or f.read(1):
                raise ValueError("reference length changed during read")
    settings = dict(lab=lab, replay=replay, rounds=args.rounds, warmup=args.warmup)
    check()
    if args.memory:
        if not args.pattern:
            source.numpy()[:] = np.random.default_rng(lab.SEED).integers(
                0, 256, size=lab.SIZE, dtype=np.uint8)
        report = run(MemoryReplay(source), source, check, **settings)
    else:
        with HcuStorage(library=args.library_hbm, index=args.index, qid=args.qid, device=0,
                        first_block=args.first_block, block_count=blocks, writable=False,
                        read_mode="shuffled") as store:
            if not args.pattern:
                snapshot = torch.empty_like(source, device="cuda:0")
                store.read_into(snapshot)
                source.copy_(snapshot)
                del snapshot
            report = run(store, source, check, **settings)
    report.update(info, backend="memory" if args.memory else "ssd", first_block=args.first_block,
                  block_count=blocks, reference="file" if args.pattern else (
                      "generated" if args.memory else "untimed SSD snapshot"))
    if args.output:
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    for row in report["results"]:
        row.pop("samples_ns")
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
