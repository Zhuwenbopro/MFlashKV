"""Stream-ordered HCU copies and page CRC32 for HiCache device pools."""

import ctypes as C
import os
from pathlib import Path

import torch


def _library(path):
    lib = C.CDLL(os.fspath(Path(path).expanduser().resolve(strict=True)))
    ptr, u32 = C.c_void_p, C.c_uint32
    lib.mf_scatter_tables.argtypes = [ptr]
    lib.mf_scatter_tables.restype = C.c_size_t
    lib.mf_scatter_copy.argtypes = [ptr, u32, u32, ptr]
    lib.mf_scatter_crc32.argtypes = [ptr, u32, u32, ptr, ptr, ptr]
    lib.mf_scatter_error.argtypes = [C.c_int]
    lib.mf_scatter_error.restype = C.c_char_p
    return lib


def _check_ranges(ranges):
    # Overlapping reads are fine. A write must be disjoint from every other
    # range, even across distinct views of the same allocation.
    last_end = write_end = 0
    for start, end, write in sorted(ranges):
        if start < (last_end if write else write_end):
            raise ValueError("overlapping scatter destination")
        last_end = max(last_end, end)
        if write:
            write_end = end


def _descriptors(rows, tiles, device):
    if len(rows) > 0xFFFFFFFF or tiles > 0x7FFFFFFF:
        raise ValueError("batch exceeds HIP grid limits")
    # PyTorch retains its pinned source until the asynchronous H2D completes.
    host = torch.tensor(rows, dtype=torch.int64, device="cpu", pin_memory=True)
    return host.to(device, non_blocking=True)


class _Buffers:
    """Resolve a tensor once per batch, never reuse its address across calls."""

    def __init__(self, device, stream):
        self.device = device
        self.stream = stream
        self.cache = {}
        self.outputs = {}

    def address(self, tensor, offset, length, write=False):
        key = id(tensor)
        entry = self.cache.get(key)
        if entry is None:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("expected a torch.Tensor")
            if tensor.device != self.device:
                raise ValueError(f"expected an HCU tensor on {self.device}")
            if tensor.layout != torch.strided or not tensor.is_contiguous():
                raise ValueError("expected contiguous strided storage")
            if tensor.is_quantized or tensor.is_conj() or tensor.is_neg():
                raise ValueError("expected plain tensor storage")
            entry = (tensor, tensor.data_ptr(), tensor.numel() * tensor.element_size())
            self.cache[key] = entry
            tensor.record_stream(self.stream)
        _, base, capacity = entry
        if type(offset) is not int or type(length) is not int:
            raise TypeError("byte offsets and lengths must be integers")
        if offset < 0 or length < 0 or offset + length > capacity:
            raise ValueError("byte range exceeds tensor")
        if write and length and key not in self.outputs:
            if tensor.requires_grad:
                raise ValueError("cannot write to a tensor requiring gradients")
            if tensor.is_inference() and not torch.is_inference_mode_enabled():
                raise ValueError("writing inference tensors requires inference mode")
            self.outputs[key] = tensor
        return base + offset


class Scatter:
    """Raw byte operations on contiguous tensors on one gfx938.

    Both methods use the caller's current stream for this device. Order any
    producer on another stream before the call, and wait for outstanding
    copies before consuming or reusing the buffers on a different stream.
    """

    def __init__(self, *, library, device=0):
        if type(device) is not int or device < 0:
            raise ValueError("device must be a nonnegative integer")
        if not torch.version.hip:
            raise RuntimeError("Scatter requires a HIP build of PyTorch")
        self._pid = os.getpid()
        self._device = torch.device("cuda", device)
        self._lib = _library(library)
        with torch.cuda.device(self._device):
            self._stream()
            props = torch.cuda.get_device_properties(self._device)
            if getattr(props, "warp_size", 64) != 64:
                raise RuntimeError("Scatter requires a 64-lane device")
            size = self._lib.mf_scatter_tables(None)
            table = torch.empty(size, dtype=torch.uint8, device="cpu")
            self._lib.mf_scatter_tables(table.data_ptr())
            # A blocking upload makes this immutable table usable on all streams.
            self._table = table.to(self._device)

    def _stream(self):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Scatter does not support graph capture")
        return torch.cuda.current_stream(self._device)

    def _check(self, rc):
        if rc:
            raise RuntimeError(self._lib.mf_scatter_error(rc).decode(errors="replace"))

    def crc32(self, pages):
        """Return zlib-compatible CPU integers for (tensor, byte_offset, nbytes).

        Include padding in nbytes if it is part of the cached representation.
        This call waits for the CRC results on the current stream.
        """
        if os.getpid() != self._pid:
            raise RuntimeError("Scatter cannot be shared across fork")
        with torch.cuda.device(self._device):
            stream = self._stream()
            buffers = _Buffers(self._device, stream)
            rows = []
            tiles = 0
            for tensor, offset, length in pages:
                ptr = buffers.address(tensor, offset, length)
                if length > 0xFFFFFFFF:
                    raise ValueError("CRC32 page exceeds 4 GiB - 1")
                tiles += (length + 4095) // 4096
                rows.append((ptr, 0, length, tiles))
            if not tiles:
                return [0] * len(rows)
            jobs = _descriptors(rows, tiles, self._device)
            out = torch.zeros(len(rows), dtype=torch.int32, device=self._device)
            self._table.record_stream(stream)
            self._check(self._lib.mf_scatter_crc32(
                jobs.data_ptr(), len(rows), tiles, self._table.data_ptr(),
                out.data_ptr(), stream.cuda_stream
            ))
            return [x & 0xFFFFFFFF for x in out.cpu().tolist()]

    def copy(self, transfers):
        """Enqueue a single kernel for (src, src_byte, dst, dst_byte, nbytes).

        Source ranges may repeat. Every destination must be disjoint from all
        other ranges. Tensor dtype does not change the raw byte representation.
        The PyTorch allocator tracks all tensors on the launch stream.
        """
        if os.getpid() != self._pid:
            raise RuntimeError("Scatter cannot be shared across fork")
        with torch.cuda.device(self._device):
            stream = self._stream()
            buffers = _Buffers(self._device, stream)
            rows, ranges = [], []
            tiles = 0
            for src, src_offset, dst, dst_offset, length in transfers:
                a = buffers.address(src, src_offset, length)
                b = buffers.address(dst, dst_offset, length, write=True)
                if length:
                    ranges.append((a, a + length, False))
                    ranges.append((b, b + length, True))
                    tiles += (length + 16383) // 16384
                    rows.append((a, b, length, tiles))
            if not rows:
                return
            _check_ranges(ranges)
            jobs = _descriptors(rows, tiles, self._device)
            # External stores bypass the normal PyTorch in-place dispatch.
            torch.autograd.graph.increment_version(list(buffers.outputs.values()))
            self._check(self._lib.mf_scatter_copy(
                jobs.data_ptr(), len(rows), tiles, stream.cuda_stream
            ))
