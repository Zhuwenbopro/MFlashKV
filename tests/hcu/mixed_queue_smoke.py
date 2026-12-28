"""Check target 0 QID 1 (HBM) and QID 2 (DRAM) on one reserved zero extent.

Run with PYTHONPATH=python and one visible HCU. The caller owns exclusive
access, backups, guard checks and restoration, including after a failed write.
No SSD writes occur unless --write-verified is explicitly supplied.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns

import torch

from mflashkv import BLOCK_BYTES, HcuStorage
from mflashkv.host import HostStorage


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--library-hbm", type=Path, required=True)
    parser.add_argument("--library-host", type=Path, required=True)
    parser.add_argument("--first-block", type=int, required=True)
    parser.add_argument("--block-count", type=int, required=True)
    parser.add_argument("--pattern", type=Path, help="Exact binary payload for both writes")
    parser.add_argument("--write-verified", action="store_true",
                        help="Write the supplied payload twice after both paths verify zeroes")
    args = parser.parse_args()
    if args.first_block < 0 or not 1 <= args.block_count <= 32768 or (
            args.first_block + args.block_count >= 2**64):
        parser.error("expected a valid 4 KiB block range of at most 32768 blocks")
    if args.write_verified and not args.pattern:
        parser.error("--write-verified requires --pattern")
    for path in (args.library_hbm, args.library_host):
        if not path.is_file():
            parser.error(f"missing library {path}")
    return args


def load_pattern(path, size):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"expected a regular pattern file of exactly {size} bytes")
    data = bytearray(size)
    with path.open("rb") as f:
        if f.readinto(data) != size or f.read(1):
            raise ValueError("pattern length changed during read")
    pattern = torch.frombuffer(data, dtype=torch.uint8)
    if not pattern.view(-1, BLOCK_BYTES).any(dim=1).all().item():
        raise ValueError("every pattern page must contain nonzero data")
    log("pattern_loaded", bytes=size, sha256=hashlib.sha256(data).hexdigest())
    return pattern


def verify(stage, actual, expected):
    actual = actual.cpu()
    if not torch.equal(actual, expected):
        pos = (actual != expected).to(torch.uint8).argmax().item()
        raise RuntimeError(f"{stage} mismatch at extent byte {pos} "
                           f"(relative block {pos // BLOCK_BYTES})")
    log("verified", stage=stage, bytes=actual.numel())


def concurrent_read(hbm, host, gpu_out, cpu_out, expected):
    # Invert every expected byte so an untouched destination always fails.
    gpu_out.copy_(expected).bitwise_not_()
    cpu_out.copy_(expected).bitwise_not_()
    torch.cuda.synchronize(0)
    barrier = Barrier(2, timeout=30)

    def read(queue, out):
        barrier.wait()
        start = perf_counter_ns()
        queue.read_into(out, offset=0)
        return start, perf_counter_ns()

    with ThreadPoolExecutor(max_workers=2) as pool:
        dev = pool.submit(read, hbm, gpu_out)
        cpu = pool.submit(read, host, cpu_out)
        t0, t1 = dev.result()
        t2, t3 = cpu.result()
    log("concurrent_read", hbm_ms=(t1 - t0) / 1e6, host_ms=(t3 - t2) / 1e6,
        wall_ms=(max(t1, t3) - min(t0, t2)) / 1e6,
        api_overlap_ms=max(0, min(t1, t3) - max(t0, t2)) / 1e6)
    verify("concurrent_host", cpu_out, expected)
    verify("concurrent_hbm_vs_host", gpu_out, cpu_out)


def main():
    args = parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible HCU in HIP PyTorch")
    size = args.block_count * BLOCK_BYTES
    opts = dict(index=0, first_block=args.first_block, block_count=args.block_count,
                writable=args.write_verified)
    log("start", **opts, bytes_per_transfer=size, device=0, hbm_qid=1, host_qid=2)
    pattern = load_pattern(args.pattern, size) if args.write_verified else None
    expected = torch.zeros(size, dtype=torch.uint8, device="cpu")
    cpu_out = torch.full_like(expected, 0x5A)
    gpu_out = torch.full_like(expected, 0xA5, device="cuda:0")
    gpu_pattern = pattern.to("cuda:0") if pattern is not None else None
    with HcuStorage(library=args.library_hbm, device=0, qid=1, **opts) as hbm, \
            HostStorage(library=args.library_host, qid=2, **opts) as host:
        hbm.read_into(gpu_out, offset=0)
        verify("initial_hbm_zero", gpu_out, expected)
        host.read_into(cpu_out, offset=0)
        verify("initial_host_zero", cpu_out, expected)
        if args.write_verified:
            expected = pattern
            verify("hbm_write_source", gpu_pattern, expected)
            gpu_out.copy_(gpu_pattern).bitwise_not_()
            log("write_begin", qid=2, blocks=args.block_count)
            host.write(pattern, offset=0)
            hbm.read_into(gpu_out, offset=0)
            verify("host_write_hbm_read", gpu_out, expected)
            cpu_out.copy_(pattern).bitwise_not_()
            log("write_begin", qid=1, blocks=args.block_count)
            hbm.write(gpu_pattern, offset=0)
            host.read_into(cpu_out, offset=0)
            verify("hbm_write_host_read", cpu_out, expected)
        concurrent_read(hbm, host, gpu_out, cpu_out, expected)
    log("PASS", expected_fua_commands=2 * args.block_count if args.write_verified else 0,
        external_restore_required=args.write_verified)


if __name__ == "__main__":
    main()
