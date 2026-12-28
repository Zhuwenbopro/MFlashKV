"""SGLang dynamic HiCache backend for one explicitly reserved SSD extent.

Use interface_v1=1. Physical pages are stored as flat host-pool bytes with
zero padding to 4 KiB. The directory is per worker and per attachment, so
the caller must route repeated requests to the same attention DP rank. A
restart starts cold. Neither clear() nor close() erases or restores the SSD.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass

import torch
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    PoolHitPolicy,
    PoolName,
    PoolTransferResult,
)

from .storage import BLOCK_BYTES, _integer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Page:
    offset: int
    nbytes: int
    crc: int
    dtype: torch.dtype

    @property
    def blocks(self):
        return (self.nbytes + BLOCK_BYTES - 1) // BLOCK_BYTES


def _rank(config, dp_size):
    for axis in ("tp", "pp", "attn_cp"):
        if getattr(config, axis + "_size") != 1 or getattr(config, axis + "_rank") != 0:
            raise ValueError("requires attention TP=1, PP=1 and attention CP=1")
    rank = getattr(config, "dp_rank", None)
    if rank is None:
        # SGLang 0.5.18 sets CacheController.dp_rank but omits it when
        # constructing HiCacheStorageConfig. Ask the same runtime directly.
        from sglang.srt.layers.dp_attention import (
            get_attention_dp_rank,
            is_dp_attention_enabled,
        )

        if dp_size > 1 and not is_dp_attention_enabled():
            raise ValueError("dp_size > 1 requires SGLang DP attention")
        rank = get_attention_dp_rank() if is_dp_attention_enabled() else 0
    return _integer("dp_rank", rank, maximum=dp_size - 1)


def _page_starts(pool, indices, count):
    size = pool.page_size
    if (
        indices is None
        or indices.dtype not in (torch.int32, torch.int64)
        or indices.ndim != 1
        or indices.numel() != count * size
    ):
        raise ValueError("expected one complete host index range per key")
    rows = indices.reshape(count, size).tolist()
    for row in rows:
        start = row[0]
        if (
            start < 0
            or start % size
            or start + size > pool.size
            or row != list(range(start, start + size))
        ):
            raise ValueError("invalid host page alignment, indices or bounds")
    return [row[0] for row in rows]


class MFlashKVStorage(HiCacheStorage):
    """One process-local LRU of complete page hashes across all HiCache pools.

    first_block and block_count describe the *whole* authorized range in
    4 KiB blocks. Workers split it evenly by dp_size. With active_dp_rank
    set, just that worker gets the entire range, all others miss. All offsets
    passed to the transport are relative to the whole range's first_block.
    The optional storage argument injects a synchronous CPU tensor transport.
    """

    def __init__(self, storage_config, kwargs=None, *, storage=None):
        cfg = storage_config.extra_config or {}
        dp_size = _integer("dp_size", cfg.get("dp_size", 1), 1)
        self.rank = _rank(storage_config, dp_size)
        active = cfg.get("active_dp_rank")
        if active is not None:
            _integer("active_dp_rank", active, maximum=dp_size - 1)
        first = _integer("first_block", cfg["first_block"])
        count = _integer("block_count", cfg["block_count"], 1, (1 << 64) - 1 - first)
        if cfg.get("writable") is not True:
            raise ValueError("HiCache requires an explicitly writable reserved range")
        self._capacity = count if active is not None else count // dp_size
        if not self._capacity:
            raise ValueError("block_count must cover every DP partition")
        self._start = 0 if active is not None else self.rank * self._capacity
        self._lock = threading.RLock()
        self._pages: OrderedDict[str, dict[str, _Page]] = OrderedDict()
        self.clear()
        self.registered_pools = {}
        self._metrics = None
        path = cfg.get("metrics_file")
        if path:
            if dp_size > 1 and active is None and "stripe_members" in cfg and "{rank}" not in path:
                raise ValueError("striped multi-DP metrics_file needs {rank}")
            path = path.format(rank=self.rank)
        self._storage = None
        self._blocks = 0
        if active is None or active == self.rank:
            if storage is None:
                params = {
                    "first_block": first,
                    "block_count": count,
                    "index": cfg.get("index", 0),
                    "qid": cfg.get("qid", 2),
                    "writable": True,
                }
                if "stripe_members" in cfg:
                    from .stripe import StripeStorage

                    storage = StripeStorage(cfg, rank=self.rank)
                elif "socket_path" in cfg:
                    from .proxy import ProxyStorage

                    if not cfg["socket_path"]:
                        raise ValueError("socket_path cannot be empty")
                    storage = ProxyStorage(
                        socket_path=cfg["socket_path"],
                        library=cfg.get("library"),
                        **params,
                    )
                else:
                    if dp_size > 1 and active is None:
                        raise ValueError(
                            "multiple active ranks require a shared QID proxy"
                        )
                    from .host import HostStorage

                    storage = HostStorage(library=cfg["library"], **params)
            self._storage = storage
        if path:
            try:
                # The controller owns the stream until detach_storage_backend.
                self._metrics = open(path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
            except OSError:
                self.close()
                raise
        logger.info(
            "MFlashKV HiCache rank=%d active=%s offset=%d blocks=%d",
            self.rank,
            self._storage is not None,
            self._start,
            self._capacity,
        )

    def register_mem_pool_host(self, mem_pool_host):
        super().register_mem_pool_host(mem_pool_host)
        anchor = getattr(mem_pool_host, "anchor_entry", None)
        self.registered_pools[PoolName.KV] = (
            anchor.host_pool if anchor else mem_pool_host
        )

    def clear(self):
        with self._lock:
            self._pages.clear()
            self._free = [(self._start, self._capacity)]
            storage = getattr(self, "_storage", None)
            if storage is not None and hasattr(storage, "reset_layout"):
                storage.reset_layout()
        return True

    def close(self):
        with self._lock:
            self.clear()
            try:
                if self._metrics is not None:
                    stream, self._metrics = self._metrics, None
                    stream.close()
            finally:
                if self._storage is not None:
                    transport, self._storage = self._storage, None
                    transport.close()

    def block_offsets(self, key, pool="kv"):
        """Snapshot for HBM cross-reads while the cache is quiescent.

        Raises KeyError on a miss. A logical anchor has no backing blocks.
        The final block of a physical page can contain zero padding.
        """
        with self._lock:
            page = self._pages[key][pool]
            return list(range(page.offset, page.offset + page.blocks))

    def _discard(self, key):
        # Invalidate all components together, including the logical KV marker.
        for page in self._pages.pop(key, {}).values():
            if page.blocks:
                self._free.append((page.offset, page.blocks))
        merged = []
        for start, size in sorted(self._free):
            if merged and sum(merged[-1]) == start:
                prev, length = merged.pop()
                start, size = prev, length + size
            merged.append((start, size))
        self._free = merged

    def _reserve(self, key, blocks):
        siblings = self._pages.get(key, {})
        if blocks + sum(page.blocks for page in siblings.values()) > self._capacity:
            return None
        while True:
            for i, (start, length) in enumerate(self._free):
                if length >= blocks:
                    if length == blocks:
                        self._free.pop(i)
                    else:
                        self._free[i] = (start + blocks, length - blocks)
                    return start
            victim = next((k for k in self._pages if k != key), None)
            if victim is None:
                return None
            self._discard(victim)

    def _write(self, key, name, value, *, logical=False):
        if self._storage is None:
            return False
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise ValueError("HiCache storage needs a CPU tensor")
        data = value.detach().contiguous().reshape(-1).view(torch.uint8)
        size = data.numel()
        old = self._pages.get(key, {}).get(name)
        if old and (old.nbytes != size or old.dtype != value.dtype):
            raise ValueError("page format changed for an existing hash")
        if not size:
            # V4 writes physical sidecars before its zero-byte FULL anchor.
            # Never publish a stand-alone hit if all physical writes failed.
            if not logical or not self._pages.get(key):
                return False
            self._pages[key][name] = _Page(0, 0, 0, value.dtype)
        else:
            blocks = (size + BLOCK_BYTES - 1) // BLOCK_BYTES
            if blocks > self._capacity:
                return False
            if size % BLOCK_BYTES:
                padded = torch.empty(
                    blocks * BLOCK_BYTES, dtype=torch.uint8, device="cpu"
                )
                padded[:size].copy_(data)
                padded[size:].zero_()
                data = padded
            checksum = zlib.crc32(data.numpy())
            offset = old.offset if old else self._reserve(key, blocks)
            if offset is None:
                return False
            page = _Page(offset, size, checksum, value.dtype)
            # Track the reservation under the same lock as I/O. Even a partial
            # overwrite must release its extent and invalidate the entire hash.
            self._pages.setdefault(key, {})[name] = page
            try:
                self._storage.write(data, offset=offset)
                self._blocks += blocks
            except Exception:
                self._discard(key)
                raise
        self._pages.move_to_end(key)
        return True

    def _read(self, key, name, target):
        page = self._pages.get(key, {}).get(name)
        if page is None:
            return None
        if target is not None and (
            target.device.type != "cpu"
            or not target.is_contiguous()
            or target.nbytes != page.nbytes
        ):
            raise ValueError("wrong destination for HiCache page")
        data = torch.empty(page.blocks * BLOCK_BYTES, dtype=torch.uint8, device="cpu")
        if page.blocks:
            self._storage.read_into(data, offset=page.offset)
            self._blocks += page.blocks
            if zlib.crc32(data.numpy()) != page.crc:
                self._discard(key)
                raise OSError(f"CRC mismatch for pool {name}")
        self._pages.move_to_end(key)
        data = data[: page.nbytes]
        if target is None:
            return data.view(page.dtype)
        target.reshape(-1).view(torch.uint8).copy_(data)
        return target

    def _record(self, op, name, pages, hits, size, start, before, **details):
        if self._metrics is None:
            return
        row = {
            "rank": self.rank,
            "op": op,
            "pool": str(name),
            "pages": pages,
            "hits": hits,
            "bytes": size,
            "blocks": self._blocks - before,
            "elapsed_ms": (time.perf_counter() - start) * 1000,
            **details,
        }
        try:
            self._metrics.write(json.dumps(row) + "\n")
        except OSError:
            logger.exception("MFlashKV metrics write failed")

    def _transfer(self, op, name, keys, indices):
        if not keys:
            return []
        with self._lock:
            start, before = time.perf_counter(), self._blocks
            ok = [False] * len(keys)
            size = 0
            try:
                pool = self.registered_pools[name]
                starts = _page_starts(pool, indices, len(keys))
                if op == "get" and len(set(starts)) != len(starts):
                    raise ValueError("overlapping destination pages")
                logical = (
                    name == PoolName.KV and getattr(pool, "size_per_token", None) == 0
                )
                for i, (key, slot) in enumerate(zip(keys, starts)):
                    if self._storage is None:
                        break
                    if op == "set":
                        data = pool.get_data_page(slot, flat=True)
                        ok[i] = self._write(key, name, data, logical=logical)
                    elif name in self._pages.get(key, {}):
                        # The temporary buffer is already a checked flat page.
                        # Avoid allocating and copying a second pinned page.
                        data = self._read(key, name, None)
                        pool.set_from_flat_data_page(slot, data)
                        ok[i] = True
                    if ok[i]:
                        size += data.nbytes
            except Exception:
                # The controller consumes a per-page success mask. Do not let a
                # transport or pool failure kill its backup/prefetch threads.
                logger.exception("MFlashKV %s failed for %s", op, name)
            self._record(op, name, len(keys), sum(ok), size, start, before)
            return ok

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        return self._transfer("set", PoolName.KV, keys, host_indices)

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        return self._transfer("get", PoolName.KV, keys, host_indices)

    def batch_set_v2(self, transfers, extra_info=None):
        return {
            t.name: self._transfer("set", t.name, t.keys or [], t.host_indices)
            for t in transfers
        }

    def batch_get_v2(self, transfers, extra_info=None):
        return {
            t.name: self._transfer("get", t.name, t.keys or [], t.host_indices)
            for t in transfers
        }

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        with self._lock:
            start, before = time.perf_counter(), self._blocks
            n = next(
                (
                    i
                    for i, k in enumerate(keys)
                    if PoolName.KV not in self._pages.get(k, {})
                ),
                len(keys),
            )
            boundaries = {PoolName.KV: n}
            valid = set(range(1, n + 1))
            for transfer in pool_transfers or ():
                name = transfer.name
                if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                    window = n
                elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                    window = len(transfer.keys or ()) or 1
                else:
                    raise ValueError(f"unknown hit policy {transfer.hit_policy}")
                # A trailing window can be complete at pages 3 and 7 but not
                # at 4. Intersect exact checkpoints across SWA and state pools.
                run = 0
                checkpoints = set()
                for i, key in enumerate(keys[:n], 1):
                    run = run + 1 if name in self._pages[key] else 0
                    if run >= min(i, window):
                        checkpoints.add(i)
                boundaries[name] = max(checkpoints, default=0)
                valid.intersection_update(checkpoints)
                self._record(
                    "exists", name, len(keys), boundaries[name], 0, start, before
                )
            restored = sorted(valid)
            count = restored[-1] if restored else 0
            # Discovery and transfer run on different controller threads.
            # Refresh only the jointly restorable prefix. A cancelled lookup
            # has no release callback, so these entries must remain evictable.
            for key in keys[:count]:
                self._pages.move_to_end(key)
            self._record("exists", PoolName.KV, len(keys), count, 0, start, before)
            return PoolTransferResult(count, boundaries, restored)

    def batch_exists(self, keys, extra_info=None):
        return self.batch_exists_v2(keys).kv_hit_pages

    def exists(self, key):
        return bool(self.batch_exists([key]))

    # SGLang's dynamic backend can also issue the generic tensor calls for
    # draft pages, appending ".draft" to its opaque prefix hash.
    def get(self, key, target_location=None, target_sizes=None):
        with self._lock:
            try:
                return self._read(key, PoolName.KV, target_location)
            except (OSError, EOFError, RuntimeError, ValueError):
                logger.exception("MFlashKV get failed")
                return None

    def set(self, key, value=None, target_location=None, target_sizes=None):
        with self._lock:
            try:
                return self._write(key, PoolName.KV, value)
            except (OSError, EOFError, RuntimeError, ValueError):
                logger.exception("MFlashKV set failed")
                return False

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        if target_locations is None:
            target_locations = [None] * len(keys)
        return [self.get(k, t) for k, t in zip(keys, target_locations, strict=True)]

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        if values is None or len(keys) != len(values):
            return False
        return all(self.set(k, v) for k, v in zip(keys, values))
