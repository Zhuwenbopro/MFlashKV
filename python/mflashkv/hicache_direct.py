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
from .scatter import CRC_SKIPPED, KernelMirror, Scatter
from .stage import StagedPages, install_controller_hook
from .storage import BLOCK_BYTES, HcuStorage, _integer
from .stripe import MAX_QID, StripeReader, StripeStorage, member_counts

log = logging.getLogger(__name__)


def _multi_dp(cfg):
    """Validate the entire rank map before any worker can claim a queue."""
    size = _integer("dp_size", cfg.get("dp_size", 1), 1)
    direct = cfg.get("direct") or {}
    if "host_read_qids" in cfg or any("host_read_qids" in m for m in cfg.get("stripe_members", [])):
        raise ValueError("configure host_read_qids only under direct")
    if size == 1 or cfg.get("active_dp_rank") is not None:
        if any(k in direct for k in ("devices", "qids", "host_read_qids")):
            raise ValueError("per-rank devices and QIDs require multiple active DP ranks")
        return False
    if "stripe_members" not in cfg:
        raise ValueError("multiple active direct readers require striped storage")
    if (any(k in direct for k in ("device", "qid", "host_read_qid"))
            or any(k in cfg for k in ("device", "devices", "qids", "host_read_qid"))):
        raise ValueError("use direct.devices and direct.qids with one top-level proxy qid")
    writer = _integer("shared DRAM qid", cfg.get("qid"), 2, MAX_QID)
    devices, qids = direct.get("devices"), direct.get("qids")
    for key, values in (("devices", devices), ("qids", qids)):
        if not isinstance(values, list) or len(values) != size:
            raise ValueError(f"direct.{key} needs one entry per DP rank")
    for qid in qids:
        _integer("direct qid", qid, 1, MAX_QID)
    host_qids = direct.get("host_read_qids", [])
    if "host_read_qids" in direct:
        if not isinstance(host_qids, list) or len(host_qids) != size:
            raise ValueError("direct.host_read_qids needs one entry per DP rank")
        for qid in host_qids:
            _integer("host read qid", qid, 2, MAX_QID)
    if len({writer, *qids, *host_qids}) != 1 + size + len(host_qids):
        raise ValueError("HBM, host read and shared writer QIDs must be distinct per SSD")
    visible = torch.cuda.device_count()
    for device in devices:
        _integer("direct device", device, maximum=visible - 1)
    if len(set(devices)) != size:
        raise ValueError("each DP rank requires a distinct visible HCU")
    trace = direct.get("trace")
    if trace and ("{rank}" not in trace or trace == cfg.get("metrics_file")):
        raise ValueError("direct.trace needs a separate per-rank path with {rank}")
    return True


class DirectStorage(MFlashKVStorage):
    """Prefetch physical V4 pages to HBM, with a coherent L2 mirror.

    The CPU transport is still the only writer. Reads may use a dedicated
    HBM or DRAM QID. An unmodified HiCache host page may outlive a canceled
    prefetch or staged copy, so the DDR mirror is complete before announcing
    success. Only the device scatter consumes the short-lived staging tensor.
    """

    def __init__(self, storage_config, kwargs=None, *, storage=None):
        cfg = storage_config.extra_config or {}
        direct = cfg.get("direct") or {}
        self._verify_crc = direct.get("verify_crc", True)
        if type(self._verify_crc) is not bool:
            raise ValueError("direct.verify_crc must be a boolean")
        mirror_mode = direct.get("mirror_mode", "copy")
        if mirror_mode not in ("copy", "kernel"):
            raise ValueError("direct.mirror_mode must be 'copy' or 'kernel'")
        self._kernel_mirror = None
        shared = _multi_dp(cfg)
        self._shared_readers = shared
        if shared and storage is not None:
            raise ValueError("multi-DP direct reads require the configured stripe proxies")
        self._stage = self._hcu = self._trace = self._host_reader = None
        self._trace_lock = threading.Lock()
        super().__init__(storage_config, kwargs, storage=storage)
        if self._storage is None:
            return
        try:
            direct = cfg["direct"]
            device = direct["devices"][self.rank] if shared else direct["device"]
            qid = direct["qids"][self.rank] if shared else direct.get("qid", 1)
            if qid == cfg.get("qid", 2):
                raise ValueError("HBM and DRAM QIDs must differ")
            self._route = direct.get("route", "direct")
            if self._route not in ("host", "direct"):
                raise ValueError("expected host or direct")
            self._route_file = direct.get("route_file")
            self._device = _integer("device", device)
            if torch.cuda.current_device() != self._device:
                raise ValueError("the DP worker does not own the specified HCU")
            host_qid = None
            if "host_read_qids" in direct or "host_read_qid" in direct:
                from .host import HostStorage

                host_qid = direct["host_read_qids"][self.rank] if shared else direct["host_read_qid"]
                if host_qid in (cfg.get("qid", 2), qid):
                    raise ValueError("the optional host read queue must be independent")
                self._host_reader = self._open_reader(
                    HostStorage, cfg, device_read=False, library=cfg["library"], qid=host_qid
                )
            self._limit = _integer("max_bytes", direct.get("max_bytes", 128 << 20), 4096)
            self._minimum = _integer("min_bytes", direct.get("min_bytes", 0))
            if direct.get("trace"):
                trace = direct["trace"]
                if shared:
                    trace = trace.format(rank=self.rank)
                self._trace = open(trace, "a", encoding="utf-8", buffering=1)
            with torch.cuda.device(self._device):
                self._stream = torch.cuda.Stream(device=self._device)
                self._mirror = torch.cuda.Stream(device=self._device)
                self._scatter = Scatter(library=direct["scatter_library"], device=self._device)
                if mirror_mode == "kernel":
                    try:
                        self._kernel_mirror = KernelMirror(self._scatter, self._limit)
                    except NotImplementedError as exc:
                        log.warning("%s; using copy mirror", exc)
                self._stage = StagedPages(self._limit, self._scatter)
                install_controller_hook()
                self._hcu = self._open_reader(
                    HcuStorage, cfg, device_read=True,
                    library=direct["library"], device=self._device,
                    qid=qid,
                    read_mode=direct.get("read_mode", "shuffled"),
                    metadata_mode=direct.get("metadata_mode", "copy"),
                )
                self._event("open", device=self._device, limit=self._limit,
                            qid=qid, host_qid=host_qid, start=self._start, capacity=self._capacity)
        except Exception:
            self.close()
            raise

    def _open_reader(self, factory, cfg, *, device_read, **kwargs):
        if isinstance(self._storage, StripeStorage):
            return StripeReader(self._storage, factory, device_read=device_read, **kwargs)
        return factory(first_block=cfg["first_block"], block_count=cfg["block_count"],
                       index=cfg.get("index", 0), writable=False, **kwargs)

    def _event(self, op, **values):
        with self._trace_lock:
            if self._trace is not None:
                try:
                    self._trace.write(json.dumps(dict(op=op, at=time.time(), rank=self.rank, **values)) + "\n")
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
            for attr in ("_host_reader", "_hcu", "_stage", "_kernel_mirror"):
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
        # Only direct SSD-to-HBM payload CRC is optional. The transport above
        # still verifies completion status, and host reads always verify CRC.
        verify = not device or self._verify_crc
        actual = None
        if device and self._kernel_mirror is not None:
            mirror_pages = [
                (pool.kv_buffer, row * width, base + i * stride, width, stride)
                for _, pool, rows, _, width, stride, base in plans
                for i, row in enumerate(rows)
            ]
            actual = self._kernel_mirror.run(data, mirror_pages, want, verify_crc=verify)
            if not verify and actual is not None and actual is not CRC_SKIPPED:
                raise RuntimeError("unexpected unchecked kernel mirror result")
        used_kernel = actual is not None
        if device and not used_kernel:
            try:
                with torch.cuda.stream(self._mirror):
                    for _, pool, rows, _, width, stride, base in plans:
                        self._mirror_rows(pool, rows, data, width, stride, base)
                if verify:
                    actual = self._scatter.crc32(checks)
            finally:
                # No stale DMA into slots reused after cancellation or fallback.
                self._mirror.synchronize()
        elif not device:
            view = memoryview(data.numpy())
            actual = [zlib.crc32(view[p:p+n]) for _, p, n in checks]
        if verify and actual != want:
            raise OSError("SSD prefetch CRC mismatch")
        if device:
            self._stage.insert(data, locations)
        else:
            for _, pool, rows, _, width, stride, base in plans:
                self._mirror_rows(pool, rows, data, width, stride, base)
        elapsed = (time.perf_counter() - start) * 1000
        placement = {}
        if isinstance(getattr(self, "_storage", None), StripeStorage):
            layout = self._storage.layout()
            blocks = (member_counts(p for plan in plans for p in plan[3])
                      if layout == "stripe" else [len(offsets), 0, 0, 0])
            placement = dict(layout=layout, disk_blocks=blocks)
        if device:
            placement["mirror_mode"] = "kernel" if used_kernel else "copy"
        self._event("direct" if device else "host", blocks=len(offsets), pages=len(want),
                    crc_checked=verify, crc_ok=True if verify else None, wait_ms=waited_ms, **placement,
                    io_ms=(after_read - begin) * 1000, elapsed_ms=elapsed,
                    extents=[[p.offset, p.blocks, p.crc] for plan in plans for p in plan[3]])
        for t, pool, rows, pages, width, stride, base in plans:
            before = self._blocks
            self._blocks += len(rows) * stride // BLOCK_BYTES
            self._record("get", t.name, len(rows), len(rows), len(rows) * width, start, before)
        return {t.name: [True] * len(rows) for t, _, rows, *_ in plans}

    def _stale_group(self, transfers, start, waited_ms):
        # The controller still requests all KV sidecars after a short v1
        # anchor read. A missing V4 page invalidates this whole hybrid batch.
        # Check under the same lock as DMA, including for host-routed groups.
        missing = {
            t.name: sum(t.name not in self._pages.get(k, {}) for k in t.keys)
            for t in transfers if t.keys and t.name != PoolName.KV
        }
        if not any(missing.values()):
            return None
        result = {t.name: [False] * len(t.keys or ()) for t in transfers}
        self._event(
            "stale", wait_ms=waited_ms, blocks=0,
            pages=sum(map(len, result.values())),
            missing={str(name): n for name, n in missing.items()},
            hits={str(name): 0 for name in result},
        )
        for name, mask in result.items():
            self._record("get", name, len(mask), 0, 0, start, self._blocks,
                         stale=True, missing=missing.get(name, 0))
        return result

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
            if self._shared_readers:
                stale = self._stale_group(transfers, queued, waited_ms)
                if stale is not None:
                    return stale
            try:
                # Optional private control file for paired, quiescent A/B runs.
                route = Path(self._route_file).read_text().strip() if self._route_file else self._route
                if isinstance(getattr(self, "_storage", None), StripeStorage):
                    self._storage.layout(route)
                    route = route.rpartition("-")[2]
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
