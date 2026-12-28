"""Synchronous C4 backing pool with stable virtual slots and per-layer DDR LRU.

The storage namespace belongs to one DP. Storage is borrowed by the pool.
Writes are append-only. Requests must release all their pages at termination.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from threading import RLock
from zlib import crc32

import numpy as np

from .c4_blocks import (
    BLOCK_BYTES, ROW_BLOCKS, ROW_BYTES, SCALE_BYTES, SLOTS, SLOTS_PER_BLOCK,
    VALUE_BYTES, MemorySSD, pack_row, unpack_block,
)

ITEM_BYTES = VALUE_BYTES + SCALE_BYTES
SCALE_BASE = SLOTS * VALUE_BYTES
ALL_GROUPS = (1 << ROW_BLOCKS) - 1


@dataclass
class _Page:
    first_block: int
    count: int = 0
    writer: int | None = None
    checksums: np.ndarray | None = None


@dataclass
class _Line:
    row: int
    valid: int = 0


def _ids(indices):
    result = []
    for i in indices:
        if not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)) or i < 0:
            raise ValueError("expected nonnegative integer indices")
        result.append(int(i))
    return result


class TieredC4Pool:
    """One open row per incomplete page across all layers; clean LRU rows per layer.

    A page handle is generation * logical_pages + page_id. Multiplying by 64
    gives the first virtual slot. Never use a virtual slot as a DDR pointer.
    All storage calls and page lifetimes are serialized in this reference backend.
    """

    def __init__(self, *, layers, logical_pages, ddr_rows_per_layer, max_open_pages,
                 storage, arena=None, read_batch_blocks=128):
        for n in (layers, logical_pages, ddr_rows_per_layer, max_open_pages, read_batch_blocks):
            if type(n) is not int or n <= 0:
                raise ValueError("positive integer sizes required")
        if ddr_rows_per_layer <= max_open_pages:
            raise ValueError("reserve at least one clean LRU row per layer")
        if storage.block_count < logical_pages * layers * ROW_BLOCKS:
            raise ValueError("SSD extent cannot back the logical pool")
        self.layers = layers
        self.logical_pages = logical_pages
        self.storage = storage
        self.read_batch_blocks = read_batch_blocks
        self._lock = RLock()
        shape = (layers, ddr_rows_per_layer, ROW_BYTES)
        if arena is None:
            arena = np.empty(shape, dtype=np.uint8)
        if (arena.shape != shape or arena.dtype != np.uint8 or
                not arena.flags.c_contiguous or not arena.flags.writeable):
            raise ValueError("invalid native C4 DDR arena")
        self._arena = arena
        self._free = list(reversed(range(logical_pages)))
        self._page_handles = {}
        self._writers = list(range(max_open_pages))
        self._lru = [OrderedDict() for _ in range(layers)]
        self._first_cache = max_open_pages
        self._spare = [list(range(max_open_pages, ddr_rows_per_layer)) for _ in range(layers)]
        self._counters = Counter()
        self._closed = False

    def _check(self):
        if self._closed:
            raise RuntimeError("C4 pool is closed")

    def _lookup(self, handle):
        page = self._page_handles.get(handle)
        if page is None:
            raise ValueError("unallocated or stale C4 page")
        return page

    @property
    def available_pages(self):
        with self._lock:
            self._check()
            return len(self._free)

    def allocate(self, n_pages):
        with self._lock:
            self._check()
            if type(n_pages) is not int or n_pages < 0:
                raise ValueError("invalid page count")
            if n_pages > len(self._free):
                raise MemoryError("C4 logical pool exhausted")
            handles = [self._free.pop() for _ in range(n_pages)]
            for handle in handles:
                self._page_handles[handle] = _Page(
                    (handle % self.logical_pages) * self.layers * ROW_BLOCKS)
            return handles

    def release(self, handles):
        handles = _ids(handles)
        with self._lock:
            self._check()
            if len(set(handles)) != len(handles):
                raise ValueError("duplicate page release")
            for handle in handles:
                self._lookup(handle)
            for handle in handles:
                page = self._page_handles.pop(handle)
                if page.count == SLOTS and isinstance(self.storage, MemorySSD):
                    self.storage.forget(page.first_block, self.layers * ROW_BLOCKS)
                if page.writer is not None:
                    self._writers.append(page.writer)
                for layer, cache in enumerate(self._lru):
                    line = cache.pop(handle, None)
                    if line is not None:
                        self._spare[layer].append(line.row)
                self._free.append(handle + self.logical_pages)

    def _touch(self, layer, handle):
        cache = self._lru[layer]
        if handle in cache:
            cache.move_to_end(handle)
            return cache[handle]
        if self._spare[layer]:
            row = self._spare[layer].pop()
        else:
            _, old = cache.popitem(last=False)
            row = old.row
            self._counters["evictions"] += 1
        cache[handle] = _Line(row)
        return cache[handle]

    def _seal(self, handle, page):
        """Publish all layers together. A failed write leaves the DDR source readable."""
        source = self._arena[:, page.writer]
        payload = b"".join(pack_row(row) for row in source)
        blocks = memoryview(payload)
        checksums = np.fromiter(
            (crc32(blocks[i:i + BLOCK_BYTES]) for i in range(0, len(blocks), BLOCK_BYTES)),
            dtype=np.uint32,
        )
        try:
            self.storage.write_blocks(page.first_block, payload)
        except Exception:
            self._counters["write_errors"] += 1
            raise
        page.checksums = checksums
        self._counters["written_blocks"] += len(checksums)
        for layer in range(self.layers):
            line = self._touch(layer, handle)
            self._arena[layer, line.row] = source[layer]
            line.valid = ALL_GROUPS
        self._writers.append(page.writer)
        page.writer = None

    def retry_writes(self):
        with self._lock:
            self._check()
            for handle, page in self._page_handles.items():
                if page.writer is not None and page.count == SLOTS:
                    self._seal(handle, page)

    def append(self, slots, data):
        """Append [layer, item, 584] bytes. Validate the entire batch before copying.

        On storage failure, the accepted prefix including the failed row remains
        readable. Retry sealed writes or abort the request; never replay the append.
        """
        slots = _ids(slots)
        if data.shape != (self.layers, len(slots), ITEM_BYTES) or data.dtype != np.uint8:
            raise ValueError("expected uint8 [layers, slots, 584]")
        with self._lock:
            self._check()
            pending = {}
            for i, slot in enumerate(slots):
                handle, offset = divmod(slot, SLOTS)
                page = self._lookup(handle)
                indices = pending.setdefault(handle, [])
                if offset != page.count + len(indices):
                    raise ValueError("C4 writes must append in order within each page")
                indices.append(i)
            # Finish existing rows first. This permits a prefill larger than DDR.
            full, tails = [], []
            for handle, indices in pending.items():
                page = self._page_handles[handle]
                target = full if page.count + len(indices) == SLOTS else tails
                target.append((handle, page, indices))
            full.sort(key=lambda job: job[1].writer is None)
            available = len(self._writers) + sum(p.writer is not None for _, p, _ in full)
            need = sum(p.writer is None for _, p, _ in tails)
            if available < need or (full and not available):
                raise MemoryError("C4 write area full; cannot evict incomplete data")
            for handle, page, indices in full + tails:
                if page.writer is None:
                    page.writer = self._writers.pop()
                row = self._arena[:, page.writer]
                a, b = page.count, page.count + len(indices)
                part = data[:, indices]
                row[:, a * VALUE_BYTES:b * VALUE_BYTES] = part[:, :, :VALUE_BYTES].reshape(self.layers, -1)
                row[:, SCALE_BASE + a * SCALE_BYTES:SCALE_BASE + b * SCALE_BYTES] = (
                    part[:, :, VALUE_BYTES:].reshape(self.layers, -1))
                page.count = b
                if b == SLOTS:
                    self._seal(handle, page)

    def _fetch(self, layer, missing, out, bypass):
        """Fetch distinct blocks. A batch may exceed the entire LRU capacity."""
        requests = list(missing.items())
        scratch = np.empty(ROW_BYTES, dtype=np.uint8) if bypass else None
        for start in range(0, len(requests), self.read_batch_blocks):
            batch = requests[start:start + self.read_batch_blocks]
            addresses, sums = [], []
            for (handle, group), _ in batch:
                page = self._page_handles[handle]
                j = layer * ROW_BLOCKS + group
                addresses.append(page.first_block + j)
                sums.append(page.checksums[j])
            buf = memoryview(self.storage.read_blocks(addresses)).cast("B")
            self._counters["read_blocks"] += len(batch)
            if len(buf) != len(batch) * BLOCK_BYTES:
                raise OSError("short SSD read")
            for i, ((handle, group), entries) in enumerate(batch):
                block = buf[i * BLOCK_BYTES:(i + 1) * BLOCK_BYTES]
                if crc32(block) != sums[i]:
                    self._counters["crc_errors"] += 1
                    raise OSError(f"C4 checksum mismatch at block {addresses[i]}")
                if handle in bypass:
                    # Only this block is used before reusing the temporary row.
                    row = scratch
                    unpack_block(block, group, row)
                else:
                    line = self._touch(layer, handle)
                    row = self._arena[layer, line.row]
                    unpack_block(block, group, row)
                    line.valid |= 1 << group
                for pos, offset in entries:
                    self._copy(row, offset, out[pos])

    @staticmethod
    def _copy(row, offset, dst):
        value = offset * VALUE_BYTES
        scale = SCALE_BASE + offset * SCALE_BYTES
        dst[:VALUE_BYTES] = row[value:value + VALUE_BYTES]
        dst[VALUE_BYTES:] = row[scale:scale + SCALE_BYTES]

    def read(self, layer, slots):
        """Read the requested keys in order, including duplicates, into an owned array."""
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise ValueError("invalid C4 layer")
        slots = _ids(slots)
        out = np.empty((len(slots), ITEM_BYTES), dtype=np.uint8)
        with self._lock:
            self._check()
            cache = self._lru[layer]
            missing = {}
            recent = OrderedDict()
            # Copy all hits before reusing any slot for a miss.
            for pos, slot in enumerate(slots):
                handle, offset = divmod(slot, SLOTS)
                page = self._lookup(handle)
                if offset >= page.count:
                    raise ValueError("unwritten C4 slot")
                if page.writer is not None:
                    row = page.writer
                else:
                    group = offset // SLOTS_PER_BLOCK
                    recent[handle] = None
                    recent.move_to_end(handle)
                    line = cache.get(handle)
                    if line is None or not (line.valid & (1 << group)):
                        missing.setdefault((handle, group), []).append((pos, offset))
                        continue
                    row = line.row
                self._copy(self._arena[layer, row], offset, out[pos])
            misses = sum(map(len, missing.values()))
            self._counters["ddr_hits"] += len(slots) - misses
            self._counters["ssd_misses"] += misses
            # Recency follows each page's last plan entry, independently of
            # hit status, coalescing and I/O order. Avoid promoting pages that
            # would be evicted again within this batch.
            bypass = set()
            capacity = len(cache) + len(self._spare[layer])
            while len(recent) > capacity:
                bypass.add(recent.popitem(last=False)[0])
            for handle in recent:
                if handle in cache:
                    cache.move_to_end(handle)
            if missing:
                self._fetch(layer, missing, out, bypass)
                for handle in recent:
                    cache.move_to_end(handle)
            return out

    def stats(self):
        with self._lock:
            return dict(
                {k: self._counters[k] for k in (
                    "ddr_hits", "ssd_misses", "written_blocks", "read_blocks",
                    "evictions", "write_errors", "crc_errors")},
                allocated_pages=len(self._page_handles),
                open_pages=self._first_cache - len(self._writers),
                cached_rows=sum(map(len, self._lru)),
                ddr_arena_bytes=self._arena.nbytes,
            )

    def close(self):
        with self._lock:
            if self._closed:
                return
            if self._page_handles:
                raise RuntimeError("release active C4 pages before closing")
            self._closed = True
            self._arena = None
