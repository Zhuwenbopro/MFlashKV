"""Opt-in HIP C4 storage. Only fill_misses is in the model's captured region.

A coordinator owns one pool. Lifecycle operations must be ordered before/after
replay by stream dependencies. The packed medium here is mapped host memory.
There is no file descriptor, SSD driver or physical device fallback.
"""

from __future__ import annotations

import ctypes as C
import logging
import os

import torch

from .c4_blocks import BLOCK_BYTES, ROW_BLOCKS, ROW_BYTES, SLOTS
from .sglang_hisparse import TieredC4HostPool, _indices, _views

log = logging.getLogger(__name__)
P, Int = C.c_void_p, C.c_int
_FIELDS = (
    "ddr disk buffers pages lists stack sealed checksums heads pending order seen items stage stats fault"
).split()
_STATS = (
    "ddr_hits ssd_misses read_blocks evictions written_blocks fill_calls crc_errors appends".split()
)


class _Pool(C.Structure):
    _fields_ = [(k, P) for k in _FIELDS] + [
        (k, Int) for k in "layers logical rows reserve dst_slots capacity".split()
    ]


def _load():
    path = os.environ.get("MFLASHKV_C4_DEVICE_LIB")
    if not path or not os.path.isabs(path):
        raise ValueError(
            "set MFLASHKV_C4_DEVICE_LIB to the absolute path of libmflashkv_c4_device.so"
        )
    lib = C.CDLL(path)
    lib.mf_device_abi.restype = C.c_size_t
    if lib.mf_device_abi() != C.sizeof(_Pool):
        raise RuntimeError("incompatible C4 device library")
    lib.mf_device_error.restype = C.c_char_p
    lib.mf_device_map.argtypes = [P, C.POINTER(P)]
    lib.mf_device_init.argtypes = [P, P]
    lib.mf_device_claim.argtypes = [P, P, Int, P]
    lib.mf_device_release.argtypes = [P, P, Int, P]
    lib.mf_device_append.argtypes = [P, P, P, Int, P]
    lib.mf_device_fill.argtypes = [P, Int, P, P, P, P, P, Int, Int, Int, P]
    return lib


def _dimensions(config, logical, layers, requests, width):
    opts = dict(config)
    if opts.pop("backend", None) != "hcu_memory":
        raise ValueError("device pool requires hcu_memory")
    reserve = opts.pop("max_open_pages", requests)
    mib = opts.pop("ddr_budget_mib_per_dp", None)
    rows = opts.pop("ddr_rows_per_layer", None)
    extent = opts.pop("ssd_budget_mib_per_dp", None)
    if opts or (rows is None) == (mib is None):
        raise ValueError("choose one DDR budget and no unknown options")
    dims = [logical, layers, requests, width, reserve, rows if mib is None else mib]
    if any(type(a) is not int or a <= 0 for a in dims) or reserve < requests:
        raise ValueError("invalid pool dimensions")
    rows = rows if mib is None else (mib << 20) // (layers * ROW_BYTES)
    if rows <= reserve:
        raise ValueError("no clean cache rows")
    if extent is not None and (
        type(extent) is not int or extent * 256 < logical * layers * ROW_BLOCKS
    ):
        raise ValueError("undersized simulated SSD extent")
    if max(layers * logical * ROW_BLOCKS, layers * rows, width * requests) >= 2**31:
        raise ValueError("invalid device indexing range")
    return rows, reserve, requests * width


class DeviceC4HostPool:
    page_size = slot_page_size = SLOTS
    layout = "layer_first"
    _round_up_to_page_size = TieredC4HostPool._round_up_to_page_size
    alloc_page = TieredC4HostPool.alloc_page
    alloc_paged_token_slots = TieredC4HostPool.alloc_paged_token_slots
    allocated_host_indices = TieredC4HostPool.allocated_host_indices

    def __init__(
        self, *, config, device_pool, num_host_pages, max_requests, top_k=512, _strict=True
    ):
        if (
            not torch.version.hip
            or device_pool.page_size != SLOTS
            or device_pool.bytes_per_page_padded != ROW_BYTES
        ):
            raise ValueError("requires HIP and native C4 64-slot rows")
        self._dev = list(device_pool.kv_buffer)
        L = self.layer_num = len(self._dev)
        N = self._logical = num_host_pages
        R, W, K = _dimensions(config, N, L, max_requests, top_k)
        dev = self.device = self._dev[0].device
        if dev.type != "cuda" or dev.index != torch.cuda.current_device():
            raise ValueError("select the owning HIP device before construction")
        for buf in self._dev:
            _views(buf)
            if buf.device != dev or buf.size() != self._dev[0].size() or buf.data_ptr() % 16:
                raise ValueError("inconsistent or unaligned C4 buffers")
        self._strict = bool(_strict)
        self.size = N * SLOTS
        self._free = list(reversed(range(N)))
        self._owned = set()
        self._lib = _load()
        self._closed = False
        self._arena = torch.empty(
            (L, R, ROW_BYTES), device="cpu", pin_memory=True, dtype=torch.uint8
        )
        self.kv_buffer = list(self._arena.unbind())
        # Zero the padding of all ten blocks, including the one-slot tail.
        self._disk = torch.zeros(
            (N, L, ROW_BLOCKS, BLOCK_BYTES), device="cpu", pin_memory=True, dtype=torch.uint8
        )
        slots = len(self._dev[0]) * SLOTS
        self._work = {}

        def reserve(name, shape, dtype=torch.int32):
            self._work[name] = torch.zeros(shape, dtype=dtype, device=dev)

        self._work["buffers"] = torch.tensor(
            [b.data_ptr() for b in self._dev], dtype=torch.int64, device=dev
        )
        reserve("pages", (L, N, 8))
        reserve("lists", (L, 6))
        reserve("stack", (L, R))
        reserve("sealed", (L, N))
        reserve("checksums", (N, L, ROW_BLOCKS))
        reserve("heads", (N, ROW_BLOCKS))
        reserve("pending", 1 + 2 * K)
        reserve("order", N)
        reserve("seen", slots)
        reserve("items", (K, 4))
        reserve("stage", (K, BLOCK_BYTES), torch.uint8)
        reserve("stats", len(_STATS), torch.int64)
        reserve("fault", 1)
        args = {k: t.data_ptr() for k, t in self._work.items()}
        for key, t in [("ddr", self._arena), ("disk", self._disk)]:
            alias = P()
            self._ok(self._lib.mf_device_map(t.data_ptr(), C.byref(alias)))
            if not alias.value or alias.value % 16:
                raise RuntimeError("invalid device address for pinned storage")
            args[key] = alias.value
        self._state = _Pool(*(args[k] for k in _FIELDS), L, N, R, W, slots, K)
        self._ptr = C.byref(self._state)
        self._ok(self._lib.mf_device_init(self._ptr, self._stream()))
        log.info(
            "MFlashKV HCU C4 ready: layers=%d logical=%d rows=%d writers=%d capacity=%d",
            L,
            N,
            R,
            W,
            K,
        )

    def _ok(self, rc):
        if rc:
            raise RuntimeError(self._lib.mf_device_error(rc).decode())

    def _stream(self):
        if self._closed or torch.cuda.current_device() != self.device.index:
            raise RuntimeError("closed pool or incorrect current HIP device")
        return torch.cuda.current_stream(self.device).cuda_stream

    def available_size(self):
        return len(self._free) * SLOTS

    def alloc(self, need_size):
        if self._closed or type(need_size) is not int or need_size < 0:
            raise ValueError("invalid allocation")
        count = self._round_up_to_page_size(need_size) // SLOTS
        if count > len(self._free):
            return None
        ids = self._free[-count:][::-1] if count else []
        handles = torch.tensor(ids, device=self.device, dtype=torch.int64)
        self._ok(self._lib.mf_device_claim(self._ptr, handles.data_ptr(), count, self._stream()))
        if count:
            del self._free[-count:]
        self._owned.update(ids)
        return (
            torch.tensor(ids, device="cpu", dtype=torch.int64)[:, None] * SLOTS
            + torch.arange(SLOTS, device="cpu")
        ).flatten()

    def free(self, indices):
        # Called once per release outside capture. Ensure a generation cannot
        # be recycled while a previous request still owns the same row.
        slots = _indices(indices)
        if slots.numel() % SLOTS:
            raise ValueError("partial release")
        rows = slots.view(-1, SLOTS)
        ids = (rows[:, 0] // SLOTS).tolist()
        if (
            len(set(ids)) != len(ids)
            or not set(ids).issubset(self._owned)
            or not torch.equal(
                rows, (rows[:, :1] // SLOTS) * SLOTS + torch.arange(SLOTS, device="cpu")
            )
        ):
            raise ValueError("invalid or stale page release")
        handles = torch.tensor(ids, device=self.device, dtype=torch.int64)
        self._ok(
            self._lib.mf_device_release(self._ptr, handles.data_ptr(), len(ids), self._stream())
        )
        self.check()
        self._owned.difference_update(ids)
        self._free.extend(i + self._logical for i in ids)
        log.info("MFlashKV device release pages=%d stats=%s", len(ids), self.stats())
        return slots.numel()

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend="kernel"
    ):
        if len(device_pool.kv_buffer) != self.layer_num or any(
            a.data_ptr() != b.data_ptr() for a, b in zip(device_pool.kv_buffer, self._dev)
        ):
            raise ValueError("C4 source buffers changed")
        if any(t.dtype not in (torch.int32, torch.int64) for t in (host_indices, device_indices)):
            raise ValueError("expected integer C4 slots")
        dst, src = [
            t.to(device=self.device, dtype=torch.int64).contiguous()
            for t in (host_indices, device_indices)
        ]
        if dst.ndim != 1 or src.shape != dst.shape or len(dst) > self.size:
            raise ValueError("invalid C4 append")
        stream = torch.cuda.current_stream(self.device)
        dst.record_stream(stream)
        src.record_stream(stream)
        self._ok(
            self._lib.mf_device_append(
                self._ptr, dst.data_ptr(), src.data_ptr(), len(src), self._stream()
            )
        )

    def fill_misses(
        self, *, layer_id, device_buffer, miss_src, miss_dst, miss_count, num_real_reqs
    ):
        # Metadata tests use only static tensor properties. No host value reads,
        # device allocations, host callbacks or current-stream synchronization.
        if type(layer_id) is not int or not 0 <= layer_id < self.layer_num:
            raise ValueError("invalid C4 layer")
        plan = (miss_src, miss_dst, miss_count, num_real_reqs)
        if (
            device_buffer.data_ptr() != self._dev[layer_id].data_ptr()
            or any(t.device != self.device or not t.is_contiguous() for t in plan)
            or tuple(t.dtype for t in plan) != (torch.int64, torch.int32, torch.int32, torch.int32)
            or miss_src.ndim != 2
            or miss_src.shape != miss_dst.shape
            or miss_count.shape != (len(miss_src),)
            or num_real_reqs.numel() != 1
            or miss_src.numel() > self._state.capacity
        ):
            raise ValueError("invalid device C4 plan or changed destination")
        self._ok(
            self._lib.mf_device_fill(
                self._ptr,
                layer_id,
                device_buffer.data_ptr(),
                *(t.data_ptr() for t in plan),
                *miss_src.shape,
                self._strict,
                self._stream(),
            )
        )

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend="kernel"
    ):
        # Short sequence preload is a lifecycle operation, outside the graph.
        if (
            host_indices.ndim != 1
            or host_indices.shape != device_indices.shape
            or any(
                t.dtype not in (torch.int32, torch.int64) for t in (host_indices, device_indices)
            )
        ):
            raise ValueError("invalid preload")
        if device_indices.dtype == torch.int64:
            # Preserve invalid locations as invalid instead of truncating to int32.
            device_indices = torch.where(
                (device_indices >= 0) & (device_indices < self._state.dst_slots), device_indices, -1
            )
        real = torch.ones(1, device=self.device, dtype=torch.int32)
        for i in range(0, len(host_indices), self._state.capacity):
            s = slice(i, i + self._state.capacity)
            self.fill_misses(
                layer_id=layer_id,
                device_buffer=device_pool.kv_buffer[layer_id],
                miss_src=host_indices[s].to(self.device, torch.int64).contiguous()[None, :],
                miss_dst=device_indices[s].to(self.device, torch.int32).contiguous()[None, :],
                miss_count=torch.tensor(
                    [len(host_indices[s])], device=self.device, dtype=torch.int32
                ),
                num_real_reqs=real,
            )

    def check(self):
        error = int(self._work["fault"].item())
        if error:
            raise RuntimeError(f"device C4 latched error {error}; discard this worker")

    def stats(self):
        return dict(
            zip(_STATS, self._work["stats"].tolist()),
            allocated_pages=len(self._owned),
            ddr_arena_bytes=self._arena.numel(),
            fault=int(self._work["fault"].item()),
        )

    def destroy(self):
        if self._closed:
            return
        torch.cuda.synchronize(self.device)
        self._closed = True
        self._work.clear()
        self.kv_buffer.clear()
        self._arena = self._disk = None
        self._dev.clear()
