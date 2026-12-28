"""Opt-in SGLang 0.5.18 DeepSeek V4 adapter for the synchronous C4 pool.

The model owns all HBM slots. The adapter never uses a virtual slot to index a
physical tensor. The overlay passes only the memory backend; physical I/O is an
explicitly injected test dependency, never inferred from a device path.
"""
from __future__ import annotations

import logging

import numpy as np
import torch

from .c4_blocks import BLOCK_BYTES, ROW_BLOCKS, ROW_BYTES, SLOTS, VALUE_BYTES, MemorySSD
from .tiered_c4 import ITEM_BYTES, SCALE_BASE, TieredC4Pool

log = logging.getLogger(__name__)


def _indices(t):
    if t.dtype not in (torch.int32, torch.int64) or t.ndim != 1:
        raise ValueError("expected a vector of signed integer slots")
    return t.detach().cpu().long()


def _views(buf):
    if (buf.dtype != torch.uint8 or buf.ndim != 2 or buf.size(1) != ROW_BYTES
            or not buf.is_contiguous()):
        raise ValueError("expected contiguous [pages, 37440] uint8 C4 rows")
    return (buf[:, :SCALE_BASE].view(-1, SLOTS, VALUE_BYTES),
            buf[:, SCALE_BASE:SLOTS * ITEM_BYTES].view(-1, SLOTS, 8))


def _physical(slots, buf, *, unique=False):
    if slots.numel() and (int(slots.min()) < 0 or int(slots.max()) >= len(buf) * SLOTS):
        raise ValueError("device slot outside C4 tensor")
    if unique and torch.unique(slots).numel() != slots.numel():
        raise ValueError("duplicate C4 refill destination")
    locs = slots.to(buf.device)
    return locs // SLOTS, locs % SLOTS


class TieredC4HostPool:
    page_size = SLOTS
    slot_page_size = SLOTS
    layout = "layer_first"

    def __init__(self, *, config, device_pool, num_host_pages, max_requests, storage=None):
        options = dict(config)
        backend = options.pop("backend", "memory")
        if (backend, storage is None) not in (("memory", True), ("external", False)):
            raise ValueError("use backend=memory or explicitly inject external block storage")
        if device_pool.page_size != SLOTS or device_pool.bytes_per_page_padded != ROW_BYTES:
            raise ValueError("unsupported C4 layout")
        self.layer_num = len(device_pool.kv_buffer)
        if not self.layer_num or not num_host_pages:
            raise ValueError("empty C4 pool")
        for buf in device_pool.kv_buffer:
            _views(buf)
        writers = options.pop("max_open_pages", max_requests)
        if type(writers) is not int or writers < max_requests:
            raise ValueError("one write row per concurrent request is required")
        rows = options.pop("ddr_rows_per_layer", None)
        mib = options.pop("ddr_budget_mib_per_dp", None)
        if (rows is None) == (mib is None):
            raise ValueError("choose exactly one DDR row count or arena budget")
        if mib is not None:
            if type(mib) is not int or mib <= 0:
                raise ValueError("invalid DDR arena budget")
            rows = (mib << 20) // (self.layer_num * ROW_BYTES)
        if type(rows) is not int or rows <= writers:
            raise ValueError("C4 DDR arena needs writer rows and at least one LRU row")
        required = num_host_pages * self.layer_num * ROW_BLOCKS
        budget = options.pop("ssd_budget_mib_per_dp", None)
        if budget is not None and (type(budget) is not int or budget * 256 < required):
            raise ValueError("insufficient SSD budget for all virtual C4 pages")
        if options:
            raise ValueError(f"unknown MFlashKV options: {sorted(options)}")
        if storage is None:
            storage = MemorySSD(required)
        self.size = num_host_pages * SLOTS
        # The planner gets real CPU tensors but never dereferences virtual IDs.
        # Transfer to/from the device is explicit and uses the current stream.
        self._arena = torch.empty((self.layer_num, rows, ROW_BYTES), dtype=torch.uint8,
                                  device="cpu")
        self.kv_buffer = list(self._arena.unbind())
        self._pool = TieredC4Pool(layers=self.layer_num, logical_pages=num_host_pages,
                                  ddr_rows_per_layer=rows, max_open_pages=writers,
                                  storage=storage, arena=self._arena.numpy())
        self._owned = set()
        self._fills = 0
        log.info("MFlashKV C4 %s, virtual_pages=%d arena_bytes=%d writer_rows=%d",
                 backend, num_host_pages, self._arena.numel(), writers)

    # Reuse the pinned image's virtual page bookkeeping without a second HostPool.
    def _round_up_to_page_size(self, n):
        return (n + SLOTS - 1) // SLOTS * SLOTS

    def alloc_page(self, num_pages):
        return self.alloc(num_pages * SLOTS)

    def alloc_paged_token_slots(self, *args, **kwargs):
        from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin
        return HiSparseHostPoolMixin.alloc_paged_token_slots(self, *args, **kwargs)

    def allocated_host_indices(self, *args, **kwargs):
        from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin
        return HiSparseHostPoolMixin.allocated_host_indices(self, *args, **kwargs)

    def available_size(self):
        return self._pool.available_pages * SLOTS

    def alloc(self, need_size):
        if type(need_size) is not int or need_size < 0:
            raise ValueError("invalid allocation size")
        try:
            handles = self._pool.allocate(self._round_up_to_page_size(need_size) // SLOTS)
        except MemoryError:
            return None
        self._owned.update(handles)
        bases = torch.tensor(handles, dtype=torch.int64, device="cpu")[:, None] * SLOTS
        return (bases + torch.arange(SLOTS, device="cpu")).flatten()

    def free(self, indices):
        slots = _indices(indices)
        if slots.numel() % SLOTS:
            raise ValueError("partial C4 page release")
        rows = slots.view(-1, SLOTS)
        if (torch.any(rows[:, 0] % SLOTS) or
                not torch.equal(rows, rows[:, :1] + torch.arange(SLOTS, device="cpu"))):
            raise ValueError("misaligned C4 page release")
        handles = (rows[:, 0] // SLOTS).tolist()
        self._pool.release(handles)
        self._owned.difference_update(handles)
        log.info("MFlashKV C4 release pages=%d counters=%s", len(handles), self.stats())
        return slots.numel()

    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices,
                                     io_backend="kernel"):
        virtual, device = _indices(host_indices), _indices(device_indices)
        buffers = device_pool.kv_buffer
        if len(buffers) != self.layer_num or len(virtual) != len(device):
            raise ValueError("C4 backup shape mismatch")
        # A batch of 64 independent requests is not necessarily a complete page.
        # Process bounded chunks even when a single prefill exceeds the DDR arena.
        for start in range(0, len(device), 256):
            part = device[start:start + 256]
            rows, cols = _physical(part, buffers[0])
            data = np.empty((self.layer_num, len(part), ITEM_BYTES), dtype=np.uint8)
            for layer, buf in enumerate(buffers):
                v, s = _views(buf)
                data[layer] = torch.cat((v[rows, cols], s[rows, cols]), dim=1).cpu().numpy()
            self._pool.append(virtual[start:start + len(part)].tolist(), data)

    def _scatter(self, layer, dst, virtual, physical):
        if not len(virtual):
            return
        if dst.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("synchronous C4 refill is not graph-safe")
        rows, cols = _physical(physical, dst, unique=True)
        values, scales = _views(dst)
        data = self._pool.read(layer, virtual.tolist())
        src = torch.from_numpy(data).to(dst.device)
        values[rows, cols] = src[:, :VALUE_BYTES]
        scales[rows, cols] = src[:, VALUE_BYTES:]
        # On the same stream Attention is ordered after the two scatters.

    def load_to_device_per_layer(self, device_pool, host_indices, device_indices,
                                 layer_id, io_backend="kernel"):
        src, dst = _indices(host_indices), _indices(device_indices)
        if len(src) != len(dst):
            raise ValueError("invalid C4 transfer")
        self._scatter(layer_id, device_pool.kv_buffer[layer_id], src, dst)

    def fill_misses(self, *, layer_id, device_buffer, miss_src, miss_dst,
                    miss_count, num_real_reqs):
        real = int(num_real_reqs.item())
        if (miss_src.ndim != 2 or miss_src.shape != miss_dst.shape
                or miss_count.shape != (len(miss_src),) or not 0 <= real <= len(miss_src)):
            raise ValueError("malformed C4 miss plan")
        counts = _indices(miss_count[:real])
        width = miss_src.size(1)
        if torch.any(counts < 0) or torch.any(counts > width):
            raise ValueError("invalid C4 miss count")
        self._fills += 1
        if not torch.any(counts):
            return
        mask = torch.arange(width, device="cpu")[None, :] < counts[:, None]
        src = _indices(miss_src[:real].cpu()[mask])
        dst = _indices(miss_dst[:real].cpu()[mask])
        self._scatter(layer_id, device_buffer, src, dst)

    def stats(self):
        return dict(self._pool.stats(), fill_calls=self._fills)

    def destroy(self):
        if self._pool is not None:
            self._pool.release(list(self._owned))
            self._owned.clear()
            self._pool.close()
            self._pool = self._arena = None
            self.kv_buffer = []
