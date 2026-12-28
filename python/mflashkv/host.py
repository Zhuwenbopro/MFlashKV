"""Synchronous CPU tensor access through a local MFlashKV DRAM queue."""

import ctypes as C
import os
import threading
from array import array
from pathlib import Path

import torch

from .storage import BLOCK_BYTES, _integer, _U64_MAX


def _load_library(path):
    lib = C.CDLL(os.fspath(Path(path).expanduser().resolve(strict=True)))
    ptr, u64, u32 = C.c_void_p, C.c_uint64, C.c_uint32
    lib.mf_host_open.argtypes = [
        C.c_char_p, u32, u32, u64, u64, C.c_int, u32, C.POINTER(ptr)
    ]
    lib.mf_host_io.argtypes = [ptr, ptr, u64, u64, C.POINTER(u64), C.c_int]
    if hasattr(lib, "mf_host_read_pages_scatter"):
        lib.mf_host_read_pages_scatter.argtypes = [
            ptr, ptr, u64, C.POINTER(u64), C.POINTER(u64), u64
        ]
    lib.mf_host_close.argtypes = [C.POINTER(ptr)]
    # Older libraries still support the default per-command FUA path.
    if hasattr(lib, "mf_host_write_normal"):
        lib.mf_host_write_normal.argtypes = [ptr, ptr, u64, u64]
    if hasattr(lib, "mf_host_flush"):
        lib.mf_host_flush.argtypes = [ptr]
    return lib


def _check(operation, rc):
    if rc:
        raise OSError(-rc, f"MFlashKV host {operation} failed ({os.strerror(-rc)})")


def _size(tensor, write):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("expected a torch.Tensor")
    if tensor.device.type != "cpu" or tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError("expected a contiguous strided CPU tensor")
    if tensor.is_conj() or tensor.is_neg() or tensor.is_quantized:
        raise ValueError("expected plain tensor storage without lazy view bits")
    if not write and tensor.requires_grad:
        raise ValueError("read_into cannot overwrite a tensor requiring gradients")
    if not write and tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise ValueError("read_into on an inference tensor requires inference mode")
    size = tensor.numel() * tensor.element_size()
    if not size or size % BLOCK_BYTES:
        raise ValueError("tensor size must be a positive multiple of 4096 bytes")
    return size


def _indices(values, limit):
    for value in values:
        if type(value) is not int or not 0 <= value < limit:
            raise ValueError("invalid 4 KiB block index")
    # Build a dense uint64 buffer without one ctypes assignment per entry.
    return (C.c_uint64 * len(values)).from_buffer(array("Q", values))


class HostStorage:
    """One exclusive DRAM QID and a caller-reserved range of 4 KiB SSD blocks.

    Use as a context manager inside one process. Closing retires the QID until
    the target is recreated. Offsets are block numbers relative to first_block.
    Each I/O stages through the target's CPU slots. The caller must finish any
    asynchronous tensor copies before calling and avoid concurrent mutation.
    A failed NVMe command or timeout disables further I/O on the queue.

    The default write_mode="fua" requests persistence on each write command.
    With "normal", completed writes may still reside in volatile SSD cache.
    Call flush() explicitly when durability is required, including before
    close() if needed. Closing a handle does not issue an implicit Flush.
    """

    def __init__(self, *, library, first_block, block_count, index=0, qid=2,
                 writable=False, target="/dev/mflashkv_target", timeout_ms=30000,
                 write_mode="fua"):
        _integer("index", index, maximum=(1 << 32) - 1)
        _integer("qid", qid, 1, (1 << 32) - 1)
        _integer("timeout_ms", timeout_ms, 1, (1 << 32) - 1)
        _integer("first_block", first_block)
        self._count = _integer("block_count", block_count, 1, _U64_MAX - first_block)
        if type(writable) is not bool:
            raise TypeError("writable must be bool")
        if not isinstance(write_mode, str) or write_mode not in ("fua", "normal"):
            raise ValueError("write_mode must be 'fua' or 'normal'")
        path = os.fsencode(target)
        if not path or b"\x00" in path:
            raise ValueError("invalid target path")
        self._writable = writable
        self._lib = _load_library(library)
        self._write_mode = write_mode
        # Check both capabilities before consuming a one-shot queue claim.
        if write_mode == "normal" and not (
            hasattr(self._lib, "mf_host_write_normal") and hasattr(self._lib, "mf_host_flush")
        ):
            raise RuntimeError("write_mode='normal' requires an updated MFlashKV host library")
        self._handle = C.c_void_p()
        self._lock = threading.Lock()
        self._pid = os.getpid()
        _check("open", self._lib.mf_host_open(
            path, index, qid, first_block, block_count, int(writable),
            timeout_ms, C.byref(self._handle)
        ))

    def _check_owner(self):
        if os.getpid() != self._pid:
            raise RuntimeError("HostStorage cannot be shared across fork")

    def _io(self, tensor, offset, *, write, offsets=None):
        self._check_owner()
        with self._lock:
            if not self._handle:
                raise RuntimeError("HostStorage is closed")
            if write and not self._writable:
                raise PermissionError("the SSD extent was opened read-only")
            size = _size(tensor, write)
            _integer("offset", offset)
            pages = None
            if offsets is None:
                if offset + size // BLOCK_BYTES > self._count:
                    raise ValueError("tensor exceeds the reserved SSD range")
            else:
                if len(offsets) != size // BLOCK_BYTES:
                    raise ValueError("expected one offset per 4096 bytes of output")
                for page in offsets:
                    _integer("page offset", page, maximum=self._count - 1)
                pages = (C.c_uint64 * len(offsets))(*offsets)
            ptr = tensor.data_ptr()
            if write and self._write_mode == "normal":
                _check("write", self._lib.mf_host_write_normal(self._handle, ptr, size, offset))
                return
            if not write:
                # Even failed reads can have overwritten earlier waves.
                torch.autograd.graph.increment_version(tensor)
            _check("write" if write else "read", self._lib.mf_host_io(
                self._handle, ptr, size, offset, pages, int(write)
            ))

    def write(self, tensor, *, offset=0):
        """Write raw bytes using the selected write mode. Errors may leave partial writes."""
        self._io(tensor, offset, write=True)

    def flush(self):
        """Wait for a namespace Flush after prior writes on this handle have completed."""
        self._check_owner()
        with self._lock:
            if not self._handle:
                raise RuntimeError("HostStorage is closed")
            if not self._writable:
                raise PermissionError("the SSD extent was opened read-only")
            if not hasattr(self._lib, "mf_host_flush"):
                raise RuntimeError("flush requires an updated MFlashKV host library")
            _check("flush", self._lib.mf_host_flush(self._handle))

    def read_into(self, tensor, *, offset=0):
        """Read consecutive blocks. Discard the destination on I/O failure."""
        self._io(tensor, offset, write=False)
        return tensor

    def read_pages_into(self, tensor, offsets):
        """Read relative blocks in the requested order, allowing repeated offsets."""
        self._io(tensor, 0, write=False, offsets=tuple(offsets))
        return tensor

    def read_pages_scatter(self, tensor, offsets, destinations):
        """Read relative SSD blocks into selected 4 KiB blocks of a CPU tensor.

        Source blocks can repeat. Destination indices must be unique. Different
        handles may fill the same tensor concurrently only if their destination
        sets are disjoint. Wait for all handles before consuming or recycling it.
        Discard the result of the whole batch if any handle fails.
        """
        self._check_owner()
        offsets, destinations = tuple(offsets), tuple(destinations)
        with self._lock:
            if not self._handle:
                raise RuntimeError("HostStorage is closed")
            size = _size(tensor, write=False)
            n = len(offsets)
            if n != len(destinations) or n > size // BLOCK_BYTES:
                raise ValueError("expected one distinct destination per source block")
            if not n:
                return tensor
            if not hasattr(self._lib, "mf_host_read_pages_scatter"):
                raise RuntimeError("read_pages_scatter requires an updated MFlashKV host library")
            pages = _indices(offsets, self._count)
            targets = _indices(destinations, size // BLOCK_BYTES)
            if len(set(destinations)) != n:
                raise ValueError("duplicate scatter destination")
            torch.autograd.graph.increment_version(tensor)
            _check("scatter read", self._lib.mf_host_read_pages_scatter(
                self._handle, tensor.data_ptr(), size, pages, targets, n
            ))
        return tensor

    def close(self):
        self._check_owner()
        with self._lock:
            if self._handle:
                _check("close", self._lib.mf_host_close(C.byref(self._handle)))

    def __enter__(self):
        self._check_owner()
        if not self._handle:
            raise RuntimeError("HostStorage is closed")
        return self

    def __exit__(self, *_):
        self.close()
