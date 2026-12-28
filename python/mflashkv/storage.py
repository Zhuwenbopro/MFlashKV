"""Bounded access to one preconfigured MFlashKV HBM queue."""

import ctypes as C
import os
import threading
from pathlib import Path

import torch

BLOCK_BYTES = 4096
_U64_MAX = (1 << 64) - 1
_READ_MODES = {"batch": 0, "window": 1, "shuffled": 2}


def _read_mode(value):
    if not isinstance(value, str) or value not in _READ_MODES:
        raise ValueError("read_mode must be 'batch', 'window' or 'shuffled'")
    return _READ_MODES[value]


def _integer(name, value, minimum=0, maximum=_U64_MAX):
    # ctypes silently wraps out-of-range integer arguments.
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _load_library(path):
    lib = C.CDLL(os.fspath(Path(path).expanduser().resolve(strict=True)))
    ptr, u64, u32 = C.c_void_p, C.c_uint64, C.c_uint32
    lib.mf_torch_open.argtypes = [
        C.c_char_p, C.c_int, u32, u32, u64, u64, C.POINTER(ptr)
    ]
    lib.mf_torch_io.argtypes = [ptr, ptr, u64, u64, ptr, C.c_int]
    lib.mf_torch_read.argtypes = [ptr, ptr, u64, u64, C.POINTER(u64), ptr, C.c_int]
    lib.mf_torch_close.argtypes = [C.POINTER(ptr)]
    lib.mf_torch_last_error.argtypes = []
    lib.mf_torch_last_error.restype = C.c_char_p
    return lib


def _check(lib, rc):
    if rc:
        raise OSError(-rc, lib.mf_torch_last_error().decode(errors="replace"))


def _validate_tensor(tensor, device, offset, count, *, write):
    _integer("offset", offset)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("expected a torch.Tensor")
    if not tensor.is_cuda or tensor.device.index != device:
        raise ValueError(f"expected an HCU tensor on cuda:{device}")
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError("expected a contiguous strided tensor")
    if tensor.is_conj() or tensor.is_neg() or tensor.is_quantized:
        raise ValueError("expected plain tensor storage without lazy view bits")
    if not write and tensor.requires_grad:
        raise ValueError("read_into cannot overwrite a tensor requiring gradients")
    if not write and tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise ValueError("read_into on an inference tensor requires inference mode")
    size = tensor.numel() * tensor.element_size()
    if not size or size % BLOCK_BYTES:
        raise ValueError("tensor size must be a positive multiple of 4096 bytes")
    if count is not None and offset + size // BLOCK_BYTES > count:
        raise ValueError("tensor exceeds the reserved SSD range")
    return size


def _check_capture():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("synchronous MFlashKV I/O cannot run during graph capture")


class HcuStorage:
    """One exclusive QID and caller-reserved range of 4 KiB SSD blocks.

    Use as a context manager. Offsets are relative to first_block. Operations
    wait for the current PyTorch stream and check all completions before return.
    The caller owns cross-stream ordering, disk allocation and recovery.

    Read modes are "batch" (synchronous waves), "window" (sliding window)
    and "shuffled" (sliding window with reordered requests, the default).
    Reordering never changes the destination page of a request.
    """

    def __init__(self, *, library, device, first_block, block_count,
                 index=0, qid=1, writable=False, target="/dev/mflashkv_target",
                 read_mode="shuffled"):
        self._device = _integer("device", device, maximum=(1 << 31) - 1)
        _integer("index", index, maximum=(1 << 32) - 1)
        _integer("qid", qid, 1, (1 << 32) - 1)
        _integer("first_block", first_block)
        self._count = _integer("block_count", block_count, 1, _U64_MAX - first_block)
        self._read_mode = _read_mode(read_mode)
        if type(writable) is not bool:
            raise TypeError("writable must be bool")
        path = os.fsencode(target)
        if not path or b"\x00" in path:
            raise ValueError("invalid target path")
        if not torch.version.hip:
            raise RuntimeError("HcuStorage requires a HIP build of PyTorch")
        self._writable = writable
        self._lib = _load_library(library)
        self._handle = C.c_void_p()
        self._lock = threading.Lock()
        self._pid = os.getpid()
        with torch.cuda.device(device):
            _check_capture()
            rc = self._lib.mf_torch_open(
                path, device, index, qid, first_block, block_count, C.byref(self._handle)
            )
            if rc and self._handle:
                self.close()
            _check(self._lib, rc)

    def _check_owner(self):
        if os.getpid() != self._pid:
            raise RuntimeError("HcuStorage cannot be shared across fork")

    def _io(self, tensor, offset, *, write, offsets=None, read_mode=None):
        self._check_owner()
        with self._lock:
            if not self._handle:
                raise RuntimeError("HcuStorage is closed")
            if write and not self._writable:
                raise PermissionError("the SSD extent was opened read-only")
            # With repeated page indices the output may be larger than the extent.
            count = self._count if offsets is None else None
            size = _validate_tensor(tensor, self._device, offset, count, write=write)
            mode = self._read_mode if read_mode is None else _read_mode(read_mode)
            pages = None
            if offsets is not None:
                if len(offsets) != size // BLOCK_BYTES:
                    raise ValueError("expected one offset per 4096 bytes of output")
                for page in offsets:
                    _integer("page offset", page, maximum=self._count - 1)
                pages = (C.c_uint64 * len(offsets))(*offsets)
            with torch.cuda.device(self._device):
                _check_capture()
                stream = torch.cuda.current_stream(self._device).cuda_stream
                ptr = tensor.data_ptr()
                if write:
                    _check(self._lib, self._lib.mf_torch_io(
                        self._handle, ptr, size, offset, stream, 1
                    ))
                else:
                    # External writes bypass PyTorch's normal in-place dispatch.
                    # An I/O error can leave a partially modified destination.
                    torch.autograd.graph.increment_version(tensor)
                    _check(self._lib, self._lib.mf_torch_read(
                        self._handle, ptr, size, offset, pages, stream, mode
                    ))

    def write(self, tensor, *, offset=0):
        """Write raw tensor bytes with per-command FUA. Partial writes are possible on error."""
        self._io(tensor, offset, write=True)

    def read_into(self, tensor, *, offset=0, read_mode=None):
        """Overwrite the supplied tensor. Discard its contents on any I/O failure."""
        self._io(tensor, offset, write=False, read_mode=read_mode)
        return tensor

    def read_pages_into(self, tensor, offsets, *, read_mode=None):
        """Read one relative 4 KiB page per output page in the given order.

        Repeated offsets are allowed. Pass read_mode to override the handle
        default for this call only. Discard the entire output on I/O failure.
        """
        self._io(tensor, 0, write=False, offsets=tuple(offsets), read_mode=read_mode)
        return tensor

    def close(self):
        self._check_owner()
        with self._lock:
            if self._handle:
                with torch.cuda.device(self._device):
                    _check_capture()
                    _check(self._lib, self._lib.mf_torch_close(C.byref(self._handle)))

    def __enter__(self):
        self._check_owner()
        if not self._handle:
            raise RuntimeError("HcuStorage is closed")
        return self

    def __exit__(self, *_):
        self.close()
