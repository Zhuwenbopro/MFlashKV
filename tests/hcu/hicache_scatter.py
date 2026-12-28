"""Standalone gfx938 tests, without SSD access. Run with PYTHONPATH=python."""

import argparse
import json
import time
import zlib

import torch

from mflashkv.scatter import Scatter


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def rejected(fn):
    try:
        fn()
    except (ValueError, TypeError):
        return
    raise RuntimeError("invalid transfer was accepted")


def check_crc(op, cpu, gpu):
    spans = [(0, n) for n in (0, 1, 63, 64, 65, 4095, 4096, 4097, 40960, 8 << 20)]
    spans += [(3, 17111), (12, 65536), (0, 0), (21, (1 << 20) + 57)]
    spans += [(i * 256, 40960 + i * 61) for i in range(256)]
    ref = memoryview(cpu.numpy())
    expected = [zlib.crc32(ref[start:start + n]) for start, n in spans]
    actual = op.crc32([(gpu, start, n) for start, n in spans])
    check(actual == expected, "mixed-size CRC32 results differ from zlib")
    check(op.crc32([]) == [] and op.crc32([(gpu, 0, 0)]) == [0], "empty CRC32")
    rejected(lambda: op.crc32([(gpu, 0, cpu.numel() + 1)]))
    rejected(lambda: op.crc32([(cpu, 0, 4)]))
    rejected(lambda: op.crc32([(gpu, -1, 4)]))
    rejected(lambda: op.crc32([(gpu[::2], 0, 4)]))
    return len(spans)


def check_copies(op, cpu, gpu):
    # Offsets count bytes even for fp32/bf16 views. Leave guard bytes untouched.
    target = torch.full((1 << 19,), 0x5A, device=gpu.device, dtype=torch.uint8)
    expected = torch.full((1 << 19,), 0x5A, device="cpu", dtype=torch.uint8)
    dst = target.view(torch.float32)
    src = gpu.view(torch.bfloat16)
    spans = [(32, 16, 65536), (4, 65556, 16391), (7, 82001, 4097),
             (32, 91000, 13), (3, 100003, 1), (0, target.numel(), 0)]
    for a, b, n in spans:
        expected[b:b + n] = cpu[a:a + n]
    op.copy([(src, a, dst, b, n) for a, b, n in spans])
    check(torch.equal(target.cpu(), expected), "mixed dtype or unaligned copy mismatch")
    op.copy([])
    op.copy([(src, 0, dst, 0, 0)])
    rejected(lambda: op.copy([(src, 0, dst, -1, 1)]))
    rejected(lambda: op.copy([(src, 0, dst, target.numel(), 1)]))
    rejected(lambda: op.copy([(src, True, dst, 0, 1)]))
    rejected(lambda: op.copy([(src, 0, dst, 0, 16), (gpu, 0, target[1:], 0, 2)]))
    rejected(lambda: op.copy([(src, 2, gpu[1:], 0, 16)]))
    rejected(lambda: op.copy([(gpu, 1, dst, 0, 8), (target, 4, dst, 32, 8)]))
    check(torch.equal(target.cpu(), expected), "invalid request modified a destination")


def check_stream(op, cpu, device):
    # Drop the source reference on its allocation stream before the consumer
    # stream is drained. The allocator must retain the storage until completion.
    default = torch.cuda.current_stream(device)
    other = torch.cuda.Stream(device=device)
    src = cpu[:1 << 20].to(device)
    dst = torch.zeros_like(src)
    other.wait_stream(default)
    with torch.cuda.stream(other):
        op.copy([(src, 0, dst, 0, src.numel())])
    del src
    scratch = torch.zeros_like(dst)
    default.wait_stream(other)
    check(torch.equal(dst.cpu(), cpu[:dst.numel()]), "consumer stream lost its source")
    del scratch


def measure(op, gpu, pages, length, iterations):
    out = torch.empty_like(gpu[:pages * length])
    reads = [(gpu, i * length, length) for i in range(pages)]
    copies = [(gpu, i * length, out, i * length, length) for i in range(pages)]
    result = {}
    for name, call in (("crc32", lambda: op.crc32(reads)), ("copy", lambda: op.copy(copies))):
        stream = torch.cuda.current_stream(gpu.device)
        call()
        stream.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            call()
        stream.synchronize()
        elapsed = (time.perf_counter() - start) / iterations
        result[name + "_ms"] = elapsed * 1000
        result[name + "_GBps"] = pages * length / elapsed / 1e9
    check(torch.equal(out, gpu[:out.numel()]), "multi-page copy mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--pages", type=int, default=64)
    parser.add_argument("--page-bytes", type=int, default=262144)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if min(args.pages, args.page_bytes, args.iterations) < 1:
        parser.error("pages, page bytes and iterations must be positive")
    op = Scatter(library=args.library, device=args.device)
    device = torch.device("cuda", args.device)
    size = max(8 << 20, args.pages * args.page_bytes)
    cpu = torch.randint(0, 256, ((size + 1) & ~1,), dtype=torch.uint8, device="cpu",
                        generator=torch.Generator().manual_seed(512))
    with torch.cuda.device(device):
        gpu = cpu.to(device)
        checked = check_crc(op, cpu, gpu)
        check_copies(op, cpu, gpu)
        check_stream(op, cpu, device)
        timings = measure(op, gpu, args.pages, args.page_bytes, args.iterations)
    print(json.dumps(dict(result="PASS", crc_pages_checked=checked, pages=args.pages,
                          page_bytes=args.page_bytes, **timings)), flush=True)


if __name__ == "__main__":
    main()
