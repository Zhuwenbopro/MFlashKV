"""Short-lived HBM copies of SSD-prefetched HiCache pages (SGLang 0.5.18)."""

from __future__ import annotations

import functools
import threading
from collections import OrderedDict

import torch


def _rows(indices, page_size):
    if indices is None or indices.device.type != "cpu" or indices.ndim != 1:
        return None
    if indices.dtype not in (torch.int32, torch.int64):
        return None
    if not indices.numel() or indices.numel() % page_size:
        return None
    # This is exactly the row selection used in DeepSeekV4*HostPool.
    tokens = indices.view(-1, page_size).tolist()
    starts = [row[0] for row in tokens]
    if any(row != list(range(row[0], row[0] + page_size)) for row in tokens):
        return None
    if any(i < 0 or i % page_size for i in starts):
        return None
    return [i // page_size for i in starts]


class _Launch:
    """Submitted inside SGLang's load stream, after its producer event."""

    def __init__(self, scatter, jobs):
        self.scatter = scatter
        self.jobs = jobs

    def run(self):
        if self.jobs:
            with torch.inference_mode():
                self.scatter.copy(self.jobs)
            self.jobs = []


class _DeviceSource:
    def __init__(self, pool, launch):
        self.layer_num = pool.layer_num
        self.launch = launch

    def load_to_device_per_layer(self, *args, **kwargs):
        self.launch.run()


class StagedPages:
    """One-shot fast path. The host mirror remains valid on a miss or eviction.

    The stage owns whole contiguous batches. A partially invalidated batch
    counts against the byte limit until its last live row has gone away.
    """

    def __init__(self, limit, scatter):
        self.limit = limit
        self.scatter = scatter
        self.lock = threading.Lock()
        self.batches = OrderedDict()
        self.used = 0
        self.rows = {}
        self.hooks = []

    def _drop(self, key):
        entry = self.rows.pop(key, None)
        if entry is None:
            return
        tensor, _ = entry
        keys = self.batches[id(tensor)]
        keys.remove(key)
        if not keys:
            self.used -= tensor.nbytes
            del self.batches[id(tensor)]

    def _forget(self, batch):
        for key in tuple(self.batches[batch]):
            self._drop(key)

    def clear(self):
        with self.lock:
            self.batches.clear()
            self.used = 0
            self.rows.clear()

    def insert(self, tensor, locations):
        """locations are (host pool, row, byte offset in tensor)."""
        with self.lock:
            if id(tensor) in self.batches:
                self._forget(id(tensor))
            for pool, row, _ in locations:
                self._drop((id(pool), row))
            if tensor.nbytes > self.limit or not locations:
                return
            while self.used + tensor.nbytes > self.limit:
                self._forget(next(iter(self.batches)))
            keys = set()
            for pool, row, offset in locations:
                key = (id(pool), row)
                keys.add(key)
                self.rows[key] = tensor, offset
            self.batches[id(tensor)] = keys
            self.used += tensor.nbytes

    def invalidate(self, pool, indices):
        with self.lock:
            if not self.rows:
                return
            if not any(k[0] == id(pool) for k in self.rows):
                return
            size = pool.page_size
            rows = _rows(indices, size)
            if rows is None:
                # Includes token-granular copies and non-CPU index vectors.
                for k in list(self.rows):
                    if k[0] == id(pool):
                        self._drop(k)
            else:
                for row in rows:
                    self._drop((id(pool), row))

    def watch(self, group):
        # The logical anchor owns the C4/C128 rows; SWA owns state rows.
        # Invalidate conservatively on release, before any slot can be reused.
        def wrap(pool, name, before):
            if not hasattr(pool, name):
                return
            method = getattr(pool, name)

            @functools.wraps(method)
            def checked(*args, **kwargs):
                before(*args, **kwargs)
                return method(*args, **kwargs)

            self.hooks.append((pool, name, method, checked))
            setattr(pool, name, checked)

        def reset(*args, **kwargs):
            self.clear()

        def swa(entry):
            return str(entry.name) == "swa" or str(entry.name).endswith("_state")

        for entry in group.entries:
            pool = entry.host_pool
            for name in ("clear", "destroy"):
                wrap(pool, name, reset)
            if entry is group.anchor_entry or str(entry.name) == "swa":
                related = tuple(e.host_pool for e in group.entries if swa(e) == swa(entry))

                def release(indices, *args, _related=related, **kwargs):
                    if indices is not None and not indices.numel():
                        return
                    for other in _related:
                        self.invalidate(other, indices)

                wrap(pool, "free", release)

            def writing(device_pool, host_indices, *args, _pool=pool, **kwargs):
                self.invalidate(_pool, host_indices)

            wrap(pool, "backup_from_device_all_layer", writing)

    def close(self):
        for pool, name, old, new in reversed(self.hooks):
            if getattr(pool, name) is new:
                setattr(pool, name, old)
        self.hooks.clear()
        self.clear()

    def _plan(self, transfer, layers):
        pool = transfer.host_pool
        buffers = getattr(pool, "device_buffers", None)
        if buffers is None:
            buffers = getattr(pool, "device_page_views", None)
        if not buffers or getattr(pool, "layout", None) != "page_first_direct":
            return None
        src = _rows(transfer.host_indices, pool.page_size)
        dst = _rows(transfer.device_indices, pool.page_size)
        if not src or not dst or len(src) != len(dst) or len(set(dst)) != len(dst):
            return None
        keys = [(id(pool), i) for i in src]
        if any(k not in self.rows for k in keys):
            return None
        width = getattr(pool, "item_bytes", None) or pool.state_page_bytes
        if pool.kv_buffer[0].nbytes != width * pool.layer_num:
            return None
        jobs = []
        for layer in range(layers):
            local = transfer.layer_mapper(layer) if transfer.layer_mapper else layer
            if local is None or (transfer.layer_mapper is None and local >= pool.layer_num):
                continue
            if not 0 <= local < len(buffers):
                return None
            buf = buffers[local]
            if (not buf.is_contiguous() or buf.ndim < 2 or buf[0].nbytes != width
                    or max(dst) >= len(buf)):
                return None
            for key, row in zip(keys, dst):
                stage, base = self.rows[key]
                jobs.append((stage, base + local * width, buf, row * width, width))
        return (jobs, keys) if jobs else None

    def prepare(self, transfers, layers):
        """Keep unfused transfers on the stock engine. Respect draft mappings."""
        with self.lock:
            if not self.rows:
                return transfers, 0, 0
            result = list(transfers)
            launch = _Launch(self.scatter, [])
            consumed = set()
            for i, t in enumerate(transfers):
                plan = self._plan(t, layers)
                if plan:
                    jobs, keys = plan
                    launch.jobs.extend(jobs)
                    consumed.update(keys)
                    result[i] = t._replace(host_pool=_DeviceSource(t.host_pool, launch))
            for key in consumed:
                self._drop(key)
            return result, len(launch.jobs), sum(job[-1] for job in launch.jobs)


_install_lock = threading.Lock()


def install_controller_hook():
    """Adapt only loads from controllers that have attached our backend."""
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )

    with _install_lock:
        original = HybridCacheController._l2_load_transfers
        if getattr(original, "_mflashkv", False):
            return

        @functools.wraps(original)
        def resolve(controller, *args, **kwargs):
            transfers = original(controller, *args, **kwargs)
            backend = getattr(controller, "storage_backend", None)
            prepare = getattr(backend, "mflashkv_prepare_load", None)
            if prepare is not None and controller.io_backend == "direct":
                return prepare(transfers, controller.layer_num)
            return transfers

        resolve._mflashkv = True
        HybridCacheController._l2_load_transfers = resolve
