"""Read-only SSD replay for a DeepSeek V4 C4 HiSparse miss plan."""
import ctypes as C
import os
import threading
from pathlib import Path
from time import perf_counter_ns as clock

import torch

from .storage import BLOCK_BYTES, _integer

ROW_BYTES = 37440


class Dsv4Replay:
    """One layer of physical C4 rows, packed from relative SSD block zero.

    Supply the plan produced by load_cache_to_device_buffer_dsv4_mla with
    skip_io=True. The caller must not expose the updated slot table until
    replay succeeds. On failure discard the plan and undo the planner's LRU
    updates or reset the request before running attention.
    """

    def __init__(self, *, library, block_count, top_k=128, max_requests=1, device=0):
        self._blocks = _integer("block_count", block_count, 1, 2**32 - 1)
        self._width = _integer("top_k", top_k, 1)
        self._rows = _integer("max_requests", max_requests, 1)
        capacity = self._width * self._rows
        if capacity * 3 * BLOCK_BYTES > 2**32 or block_count * BLOCK_BYTES < ROW_BYTES:
            raise ValueError("unsupported staging size or incomplete C4 extent")
        self._device = torch.device("cuda", _integer("device", device))
        if not torch.version.hip:
            raise RuntimeError("Dsv4Replay requires HIP PyTorch")
        lib = self._lib = C.CDLL(os.fspath(Path(library).resolve(strict=True)))
        ptr, u32 = C.c_void_p, C.c_uint32
        lib.mf_c4_map.argtypes = [ptr, ptr, ptr, u32, u32, C.c_int32, u32, C.c_uint64,
                                  ptr, ptr, ptr]
        lib.mf_c4_scatter.argtypes = [ptr, ptr, ptr, u32, ptr]
        lib.mf_c4_error.argtypes = [C.c_int]
        lib.mf_c4_error.restype = C.c_char_p
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._pages = (u32 * (3 * capacity))()
        self._sizes = (u32 * 2)()
        with torch.cuda.device(self._device):
            layout = {
                "miss_src": ((max_requests, top_k), torch.int64),
                "miss_dst": ((max_requests, top_k), torch.int32),
                "miss_count": ((max_requests,), torch.int32),
                "num_real_reqs": ((1,), torch.int32),
            }
            self._cpu = {
                k: torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                for k, (shape, dtype) in layout.items()
            }
            self._items = torch.empty((capacity, 4), dtype=torch.int32, device="cpu",
                                      pin_memory=True)
            self._gpu_items = torch.empty_like(self._items, device=self._device)
            # The outer two pages are sentinels for the paired lab experiment.
            self.staging = torch.empty((3 * capacity + 2) * BLOCK_BYTES, dtype=torch.uint8,
                                       device=self._device)

    def _snapshot(self, plan, stream):
        rows = plan["miss_src"].size(0)
        if not 1 <= rows <= self._rows:
            raise ValueError("invalid miss plan batch size")
        copies = []
        for name, host in self._cpu.items():
            if name == "num_real_reqs" and plan.get(name) is None:
                continue
            src = plan[name]
            buf = host if rows == self._rows or name == "num_real_reqs" else host[:rows]
            if (src.device != self._device or src.dtype != buf.dtype or
                    src.layout != torch.strided or src.shape != buf.shape):
                raise ValueError(f"invalid {name} shape, device or dtype")
            copies.append((buf, src))
        try:
            for buf, src in copies:
                buf.copy_(src, non_blocking=True)
        finally:
            stream.synchronize()
        real = self._cpu["num_real_reqs"].item() if plan.get("num_real_reqs") is not None else rows
        return rows, real

    def replay(self, store, plan, device_buffer):
        """Read via HcuStorage.read_pages_into and synchronously fill the misses.

        Addresses are relative to the caller-reserved extent on store. Return
        page IDs and wall-clock phases in ns for comparison with dsv4_lab.
        Source and destination slots are physical, not logical TopK token IDs.
        """
        if self._pid != os.getpid():
            raise RuntimeError("Dsv4Replay cannot be shared across fork")
        start = clock()
        with self._lock, torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("SSD replay cannot run inside graph capture")
            dst = device_buffer
            if (dst.device != self._device or dst.layout != torch.strided or
                    not dst.is_contiguous() or dst.is_quantized or dst.is_conj() or
                    dst.is_neg() or dst.requires_grad or dst.data_ptr() % 16 or
                    (dst.is_inference() and not torch.is_inference_mode_enabled())):
                raise ValueError("expected aligned, writable, contiguous HCU storage")
            dst_bytes = dst.numel() * dst.element_size()
            if (dst.data_ptr() < self.staging.data_ptr() + self.staging.numel() and
                    self.staging.data_ptr() < dst.data_ptr() + dst_bytes):
                raise ValueError("destination overlaps SSD staging")
            stream = torch.cuda.current_stream(self._device)
            rows, real = self._snapshot(plan, stream)
            snap = clock()
            rc = self._lib.mf_c4_map(
                self._cpu["miss_src"].data_ptr(), self._cpu["miss_dst"].data_ptr(),
                self._cpu["miss_count"].data_ptr(), rows, self._width, real, self._blocks,
                dst_bytes, self._items.data_ptr(), self._pages, self._sizes,
            )
            if rc:
                raise OSError(-rc, f"invalid C4 miss plan ({os.strerror(-rc)})")
            count, npage = self._sizes
            pages = self._pages[:npage]
            stage = self.staging[BLOCK_BYTES:(npage + 1) * BLOCK_BYTES]
            mapped = clock()
            if count:
                store.read_pages_into(stage, pages)
            read = clock()
            if count:
                try:
                    self._gpu_items[:count].copy_(self._items[:count], non_blocking=True)
                    torch.autograd.graph.increment_version(dst)
                    rc = self._lib.mf_c4_scatter(stage.data_ptr(), dst.data_ptr(),
                                                self._gpu_items.data_ptr(), count,
                                                stream.cuda_stream)
                    if rc:
                        raise RuntimeError(self._lib.mf_c4_error(rc).decode(errors="replace"))
                finally:
                    stream.synchronize()
            done = clock()
            return dict(misses=count, pages=pages, export_ns=snap - start, map_ns=mapped - snap,
                        ssd_io_ns=read - mapped, scatter_ns=done - read, total_ns=done - start)
