"""Four 64 KiB striped NVMe extents for the synchronous HiCache transport.

All offsets are logical 4 KiB blocks. A contiguous span becomes at most one
contiguous I/O per member, including spans with unaligned heads and tails.
The owning cache directory lock serializes layout changes and page lifetimes.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

import torch

from .storage import BLOCK_BYTES, _integer

STRIPE_BLOCKS = 16
MEMBERS = 4
MAX_QID = 160  # MFLASHKV_QPS, include/mflashkv/target_uapi.h


def split_span(offset, count):
    """Yield (disk, member-relative LBA, buffer start, length) in block units."""
    pos = 0
    while pos < count:
        chunk, within = divmod(offset + pos, STRIPE_BLOCKS)
        row, disk = divmod(chunk, MEMBERS)
        n = min(STRIPE_BLOCKS - within, count - pos)
        yield disk, row * STRIPE_BLOCKS + within, pos, n
        pos += n


def member_counts(pages):
    counts = [0] * MEMBERS
    for page in pages:
        for disk, _, _, n in split_span(page.offset, page.blocks):
            counts[disk] += n
    return counts


def validate_members(cfg):
    members = cfg["stripe_members"]
    if not isinstance(members, list) or len(members) != MEMBERS:
        raise ValueError("stripe_members requires exactly four reserved SSD ranges")
    shared = cfg.get("dp_size", 1) > 1 and cfg.get("active_dp_rank") is None
    if shared:
        _integer("shared DRAM qid", cfg.get("qid"), 2, MAX_QID)
    count = _integer("block_count", cfg["block_count"], 1)
    seen = set()
    for i, m in enumerate(members):
        if shared and any(k in m for k in ("qid", "device", "host_read_qid", "qids", "devices")):
            raise ValueError("configure shared and direct QIDs once for all members")
        idx = _integer("index", m["index"], maximum=(1 << 32) - 1)
        first = _integer("first_block", m["first_block"])
        length = _integer("block_count", m["block_count"], 1, (1 << 64) - first - 1)
        full, tail = divmod(count, MEMBERS * STRIPE_BLOCKS)
        needed = full * STRIPE_BLOCKS + min(max(tail - i * STRIPE_BLOCKS, 0), STRIPE_BLOCKS)
        if idx in seen or length < needed or first % STRIPE_BLOCKS:
            raise ValueError("duplicate index, unaligned base or undersized stripe member")
        seen.add(idx)
    if cfg.get("index", 0) != members[0]["index"] or cfg["first_block"] != members[0]["first_block"]:
        raise ValueError("the top-level index and first_block must identify member zero")
    if "socket_path" in cfg:
        raise ValueError("use per-member socket_path for stripes")
    sockets = [m["socket_path"] for m in members if "socket_path" in m]
    if shared and len(sockets) != MEMBERS:
        raise ValueError("striped multi-DP requires a shared proxy for every member")
    if sockets and (len(set(sockets)) != MEMBERS or not all(sockets)):
        raise ValueError("provide four distinct private sockets or none")
    return members


def _open_all(factory, members):
    with ExitStack() as stack:
        handles = []
        for m in members:
            h = factory(**m)
            stack.callback(h.close)
            handles.append(h)
        return handles, stack.pop_all()


class StripeStorage:
    """Synchronous CPU writer and fallback reader. No redundant disk copies."""

    def __init__(self, cfg, *, rank=None):
        members = validate_members(cfg)
        self.ranges = [{k: m[k] for k in ("index", "first_block", "block_count")} for m in members]
        self.count = cfg["block_count"]
        self.start, self.end = 0, self.count
        if cfg.get("dp_size", 1) > 1 and cfg.get("active_dp_rank") is None:
            # Keep global offsets all the way into split_span and the HBM gather.
            # Both the writer proxy and the reader open the full member extents.
            size = _integer("dp_size", cfg["dp_size"], 2, self.count)
            rank = _integer("dp_rank", rank, maximum=size - 1)
            capacity = self.count // size
            self.start = rank * capacity
            self.end = self.start + capacity
        self.route_file = (cfg.get("direct") or {}).get("route_file")
        self.reset_layout()
        if "socket_path" in members[0]:
            from .proxy import ProxyStorage as Writer
        else:
            from .host import HostStorage as Writer
        params = [dict(r, library=cfg["library"], qid=cfg.get("qid", 2), writable=True)
                  for r in self.ranges]
        for p, m in zip(params, members):
            if "socket_path" in m:
                p["socket_path"] = m["socket_path"]
        with ExitStack() as stack:
            self.handles, resources = _open_all(Writer, params)
            stack.callback(resources.close)
            self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=MEMBERS, thread_name_prefix="mf-stripe"))
            self.resources = stack.pop_all()

    def reset_layout(self):
        self._layout = None

    def layout(self, route=None):
        if self._layout is not None and route is None:
            return self._layout
        if route is None:
            route = Path(self.route_file).read_text().strip() if self.route_file else "direct"
        mode, sep, target = route.rpartition("-")
        if not sep:
            mode = "stripe"
        if mode not in ("stripe", "single") or target not in ("direct", "host"):
            raise ValueError("invalid stripe route")
        if self._layout and self._layout != mode:
            raise RuntimeError("cannot change stripe layout without clearing the directory")
        if mode == "single" and self.count > self.ranges[0]["block_count"]:
            raise ValueError("member zero cannot contain the requested single-disk layout")
        self._layout = mode
        return mode

    def run(self, fn, jobs):
        futures = []
        try:
            for job in jobs:
                futures.append(self.pool.submit(fn, *job))
        finally:
            # A failed submit or I/O cannot leave work targeting a reused buffer.
            if futures:
                wait(futures)
        for future in futures:
            future.result()

    @torch.inference_mode()
    def _part(self, disk, data, spans, write):
        first = spans[0][0]
        size = sum(n for _, _, n in spans)
        if len(spans) == 1:
            buf = data.narrow(0, spans[0][1], size)
        else:
            buf = torch.empty((size, BLOCK_BYTES), dtype=torch.uint8, device="cpu")
        if write:
            if len(spans) > 1:
                src, dst = data.numpy(), buf.numpy()
                for block, pos, n in spans:
                    dst[block-first:block-first+n] = src[pos:pos+n]
            self.handles[disk].write(buf, offset=first)
        else:
            self.handles[disk].read_into(buf, offset=first)
            if len(spans) > 1:
                src, dst = buf.numpy(), data.numpy()
                for block, pos, n in spans:
                    dst[pos:pos+n] = src[block-first:block-first+n]

    def _io(self, data, offset, write):
        from .host import _size
        size = _size(data, write) // BLOCK_BYTES
        _integer("offset", offset, self.start, self.end - size)
        if self.layout() == "single":
            method = self.handles[0].write if write else self.handles[0].read_into
            method(data, offset=offset)
            return
        raw = data.reshape(-1).view(torch.uint8).view(-1, BLOCK_BYTES)
        parts = [[] for _ in self.handles]
        for disk, block, pos, n in split_span(offset, size):
            parts[disk].append((block, pos, n))
        if not write:
            torch.autograd.graph.increment_version(data)
        self.run(self._part, [(d, raw, p, write) for d, p in enumerate(parts) if p])

    def write(self, tensor, *, offset=0):
        self._io(tensor, offset, True)

    def read_into(self, tensor, *, offset=0):
        self._io(tensor, offset, False)
        return tensor

    def close(self):
        self.resources.close()


class StripeReader:
    """Separate read QIDs. GPU uses one batched launch, CPU uses four workers."""

    def __init__(self, writer, factory, *, device_read, **kwargs):
        self.writer = writer
        self.device_read = device_read
        params = [dict(r, writable=False, **kwargs) for r in writer.ranges]
        self.handles, self.resources = _open_all(factory, params)

    @torch.inference_mode()
    def _scatter(self, disk, tensor, offsets, destinations):
        self.handles[disk].read_pages_scatter(tensor, offsets, destinations)

    def read_pages_into(self, tensor, offsets):
        if tensor.nbytes != len(offsets) * BLOCK_BYTES or not offsets:
            raise ValueError("one offset per 4 KiB destination required")
        for block in offsets:
            _integer("offset", block, self.writer.start, self.writer.end - 1)
        if self.writer.layout() == "single":
            return self.handles[0].read_pages_into(tensor, offsets)
        if self.device_read:
            return self.handles[0].read_striped_into(
                tensor, offsets, peers=self.handles, stripe_blocks=STRIPE_BLOCKS
            )
        parts = [([], []) for _ in self.handles]
        for pos, b in enumerate(offsets):
            chunk, within = divmod(b, STRIPE_BLOCKS)
            row, disk = divmod(chunk, MEMBERS)
            parts[disk][0].append(row * STRIPE_BLOCKS + within)
            parts[disk][1].append(pos)
        self.writer.run(self._scatter, [(i, tensor, src, dst)
                                       for i, (src, dst) in enumerate(parts) if src])
        return tensor

    def close(self):
        self.resources.close()
