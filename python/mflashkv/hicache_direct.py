"""Optional SSD-to-HBM prefetch for the SGLang 0.5.18 DeepSeek V4 pools."""

from __future__ import annotations

import json
import logging
import threading
import time
import zlib
from contextlib import ExitStack
from pathlib import Path

import torch
from sglang.srt.mem_cache.hicache_storage import PoolName

from .hicache import MFlashKVStorage, _page_starts
from .scatter import Scatter
from .stage import StagedPages, install_controller_hook
from .storage import BLOCK_BYTES, HcuStorage, _integer

log = logging.getLogger(__name__)


class DirectStorage(MFlashKVStorage):
    """Prefetch physical V4 pages to HBM, with a coherent L2 mirror.

    The CPU transport is still the only writer. A hit is issued through the
    read-only HBM QID. An unmodified HiCache host page may outlive a canceled
    prefetch or staged copy, so the DDR mirror is complete before announcing
    success. Only the device scatter consumes the short-lived staging tensor.
    """

    def __init__(self, storage_config, kwargs=None, *, storage=None):
        self._stage = self._hcu = self._trace = self._host_reader = None
        self._trace_lock = threading.Lock()
        super().__init__(storage_config, kwargs, storage=storage)
        if self._storage is None:
            return
        cfg = storage_config.extra_config
        try:
            direct = cfg["direct"]
            if cfg.get("dp_size", 1) > 1 and cfg.get("active_dp_rank") != self.rank:
                raise ValueError("one HBM QID requires a single active DP rank")
            if direct.get("qid", 1) == cfg.get("qid", 2):
                raise ValueError("HBM and DRAM QIDs must differ")
            self._route = direct.get("route", "direct")
            if self._route not in ("host", "direct"):
                raise ValueError("expected host or direct")
            self._route_file = direct.get("route_file")
            if "host_read_qid" in direct:
                from .host import HostStorage

                qid = direct["host_read_qid"]
                if qid in (cfg.get("qid", 2), direct.get("qid", 1)):
                    raise ValueError("the optional host read queue must be independent")
                self._host_reader = HostStorage(
                    library=cfg["library"], first_block=cfg["first_block"],
                    block_count=cfg["block_count"], index=cfg.get("index", 0),
                    qid=qid, writable=False,
                )
            self._limit = _integer("max_bytes", direct.get("max_bytes", 128 << 20), 4096)
            self._minimum = _integer("min_bytes", direct.get("min_bytes", 0))
            self._device = _integer("device", direct["device"])
            if torch.cuda.current_device() != self._device:
                raise ValueError("the DP worker does not own the specified HCU")
            if direct.get("trace"):
                self._trace = open(direct["trace"], "a", encoding="utf-8", buffering=1)
            with torch.cuda.device(self._device):
                self._stream = torch.cuda.Stream(device=self._device)
                self._mirror = torch.cuda.Stream(device=self._device)
                self._scatter = Scatter(library=direct["scatter_library"], device=self._device)
                self._stage = StagedPages(self._limit, self._scatter)
                install_controller_hook()
                self._hcu = HcuStorage(
                    library=direct["library"], device=self._device,
                    first_block=cfg["first_block"], block_count=cfg["block_count"],
                    qid=direct.get("qid", 1), index=cfg.get("index", 0),
                    read_mode=direct.get("read_mode", "shuffled"), writable=False,
                )
                self._event("open", device=self._device, limit=self._limit)
        except Exception:
            self.close()
            raise

    def _event(self, op, **values):
        with self._trace_lock:
            if self._trace is not None:
                try:
                    self._trace.write(json.dumps(dict(op=op, at=time.time(), **values)) + "\n")
                except OSError:
                    log.exception("MFlashKV trace write failed")

    def register_mem_pool_host(self, mem_pool_host):
        super().register_mem_pool_host(mem_pool_host)
        if self._stage is None:
            return
        if mem_pool_host.layout != "page_first_direct" or not hasattr(mem_pool_host, "entries"):
            raise ValueError("direct mode requires DeepSeek V4 page_first_direct")
        self._stage.watch(mem_pool_host)

    def clear(self):
        with self._lock:
            if self._stage is not None:
                self._stage.clear()
            return super().clear()

    def close(self):
        # Retire every QID even if one of the close operations raises.
        with self._lock, ExitStack() as cleanup:
            cleanup.callback(super().close)
            with self._trace_lock:
                if self._trace is not None:
                    cleanup.callback(self._trace.close)
                    self._trace = None
            for attr in ("_host_reader", "_hcu", "_stage"):
                resource = getattr(self, attr)
                if resource is not None:
                    cleanup.callback(resource.close)
                    setattr(self, attr, None)

    def mflashkv_prepare_load(self, transfers, layers):
        stage = self._stage
        if stage is None:
            return transfers
        result, jobs, size = stage.prepare(transfers, layers)
        self._event("load", transfers=len(transfers), jobs=jobs, device_bytes=size)
        return result

    def _plan(self, transfers):
        plans = []
        total = 0
        seen = set()
        for t in transfers:
            pool = self.registered_pools[t.name]
            if (t.name == PoolName.KV or pool.layout != "page_first_direct"
                    or pool.kv_buffer is None or not t.keys):
                return None
            starts = _page_starts(pool, t.host_indices, len(t.keys))
            width = pool.kv_buffer[0].nbytes
            stride = (width + BLOCK_BYTES - 1) // BLOCK_BYTES * BLOCK_BYTES
            rows = []
            pages = []
            for key, slot in zip(t.keys, starts):
                page = self._pages.get(key, {}).get(t.name)
                if page is None or page.nbytes != width:
                    return None
                row = slot // pool.page_size
                if (id(pool), row) in seen:
                    raise ValueError("overlapping HiCache host destinations")
                seen.add((id(pool), row))
                rows.append(row)
                pages.append(page)
            plans.append((t, pool, rows, pages, width, stride, total))
            total += len(rows) * stride
        return (plans, total) if 0 < total <= self._limit else None

    @staticmethod
    @torch.inference_mode()
    def _mirror_rows(pool, rows, data, width, stride, base):
        # Group contiguous destination runs. Copy only the useful bytes, never
        # expose padding to adjacent host pages.
        end = base + len(rows) * stride
        src = data[base:end].view(len(rows), stride)[:, :width]
        dest = pool.kv_buffer.view(torch.uint8).view(len(pool.kv_buffer), width)
        i = 0
        while i < len(rows):
            j = i + 1
            while j < len(rows) and rows[j] == rows[i] + j - i:
                j += 1
            dest[rows[i]:rows[i] + j - i].copy_(src[i:j], non_blocking=True)
            i = j

    def _read_group(self, plans, size, waited_ms, device):
        start = time.perf_counter()
        data = torch.empty(size, device=self._device if device else "cpu", dtype=torch.uint8)
        offsets, checks, locations, want = [], [], [], []
        for t, pool, rows, pages, width, stride, base in plans:
            for i, (key, row, page) in enumerate(zip(t.keys, rows, pages)):
                self._pages.move_to_end(key)
                offsets.extend(range(page.offset, page.offset + page.blocks))
                pos = base + i * stride
                checks.append((data, pos, stride))
                locations.append((pool, row, pos))
                want.append(page.crc)
        begin = time.perf_counter()
        reader = self._hcu if device else self._host_reader
        reader.read_pages_into(data, offsets)
        after_read = time.perf_counter()
        if device:
            try:
                with torch.cuda.stream(self._mirror):
                    for _, pool, rows, _, width, stride, base in plans:
                        self._mirror_rows(pool, rows, data, width, stride, base)
                actual = self._scatter.crc32(checks)
            finally:
                # No stale DMA into slots reused after cancellation or fallback.
                self._mirror.synchronize()
        else:
            view = memoryview(data.numpy())
            actual = [zlib.crc32(view[p:p+n]) for _, p, n in checks]
        if actual != want:
            raise OSError("SSD prefetch CRC mismatch")
        if device:
            self._stage.insert(data, locations)
        else:
            for _, pool, rows, _, width, stride, base in plans:
                self._mirror_rows(pool, rows, data, width, stride, base)
        elapsed = (time.perf_counter() - start) * 1000
        self._event("direct" if device else "host", blocks=len(offsets), pages=len(want), crc_ok=True, wait_ms=waited_ms,
                    io_ms=(after_read - begin) * 1000, elapsed_ms=elapsed,
                    extents=[[p.offset, p.blocks, p.crc] for plan in plans for p in plan[3]])
        for t, pool, rows, pages, width, stride, base in plans:
            before = self._blocks
            self._blocks += len(rows) * stride // BLOCK_BYTES
            self._record("get", t.name, len(rows), len(rows), len(rows) * width, start, before)
        return {t.name: [True] * len(rows) for t, _, rows, *_ in plans}

    def batch_get_v2(self, transfers, extra_info=None):
        queued = time.perf_counter()
        with self._lock:
            if self._stage is None or not transfers:
                return super().batch_get_v2(transfers, extra_info)
            # Hold the directory lock across DMA. Never reuse a mapped LBA
            # until the read has completed or failed and the QID is quiescent.
            waited_ms = (time.perf_counter() - queued) * 1000
            for t in transfers:
                pool = self.registered_pools.get(t.name)
                if pool is not None:
                    self._stage.invalidate(pool, t.host_indices)
            try:
                # Optional private control file for paired, quiescent A/B runs.
                route = Path(self._route_file).read_text().strip() if self._route_file else self._route
                if route not in ("host", "direct"):
                    raise ValueError("expected direct or host")
                plan = self._plan(transfers)
                if plan:
                    if route == "direct" and plan[1] >= self._minimum:
                        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
                            return self._read_group(*plan, waited_ms, True)
                    if self._host_reader is not None:
                        return self._read_group(*plan, waited_ms, False)
            except Exception as exc:
                self._event("fallback", error=str(exc))
                log.exception("MFlashKV batched prefetch failed; retrying validated host copy")
            start = time.perf_counter()
            result = super().batch_get_v2(transfers, extra_info)
            self._event("host", wait_ms=waited_ms, elapsed_ms=(time.perf_counter() - start) * 1000)
            return result
