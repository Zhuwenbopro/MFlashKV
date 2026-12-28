"""Local, synchronous, bounded bridge for a single owner of one DRAM QID.

The model workers need a private Unix socket, not the raw controller device.
Clients sharing the socket must be mutually trusted and partition the extent.
No caching, replays, or automatic retries of ambiguous writes.
"""
import logging
import os
import socket
import struct
import threading
from pathlib import Path

import torch

from .storage import BLOCK_BYTES, _integer

_HEADER = struct.Struct("!4sBIIQQQI")
_MAGIC = b"MFK1"
_MAX = 64 << 20
_LOG = logging.getLogger(__name__)


def _range(index, qid, first_block, block_count):
    _integer("index", index, maximum=2**32 - 1)
    _integer("qid", qid, 1, 2**32 - 1)
    _integer("first_block", first_block)
    _integer("block_count", block_count, 1, 2**64 - 1 - first_block)
    return index, qid, first_block, block_count


def _receive(sock, dst):
    while dst:
        n = sock.recv_into(dst)
        if not n:
            raise EOFError("short MFlashKV response or disconnected client")
        dst = dst[n:]


def _view(tensor):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
        raise ValueError("expected a CPU Tensor")
    if tensor.layout != torch.strided or tensor.is_quantized:
        raise ValueError("expected a non-quantized strided CPU tensor")
    if not tensor.is_contiguous() or tensor.requires_grad or tensor.is_conj() or tensor.is_neg():
        raise ValueError("expected contiguous raw bytes without autograd")
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


class ProxyStorage:
    """Offsets are 4 KiB blocks relative to first_block, as in HostStorage."""

    def __init__(self, *, socket_path, first_block, block_count, index=0,
                 qid=2, writable=False, library=None, timeout_ms=30000):
        self._spec = _range(index, qid, first_block, block_count)
        self._socket_path = os.fspath(socket_path)
        if type(writable) is not bool:
            raise TypeError("writable must be a bool")
        self._writable = writable
        self._timeout = _integer("timeout_ms", timeout_ms, 1) / 1000
        self._lock = threading.Lock()
        self._closed = False

    def _io(self, tensor, offset, write):
        view = _view(tensor)
        _integer("offset", offset)
        if not view or len(view) % BLOCK_BYTES or offset + len(view) // BLOCK_BYTES > self._spec[-1]:
            raise ValueError("unaligned or out-of-range I/O")
        if write and not self._writable:
            raise PermissionError("read-only storage")
        if not write and tensor.is_inference() and not torch.is_inference_mode_enabled():
            raise RuntimeError("inference tensor outside inference mode")
        with self._lock:
            if self._closed:
                raise RuntimeError("storage closed")
            if not write:
                torch.autograd.graph.increment_version(tensor)
            while view:
                chunk = view[:_MAX]
                with socket.socket(socket.AF_UNIX) as sock:
                    sock.settimeout(self._timeout)
                    sock.connect(self._socket_path)
                    sock.sendall(_HEADER.pack(_MAGIC, write, *self._spec, offset, len(chunk)))
                    if write:
                        sock.sendall(chunk)
                    if sock.recv(1) != b"\x01":
                        raise OSError("MFlashKV host I/O failed")
                    if not write:
                        _receive(sock, chunk)
                offset += len(chunk) // BLOCK_BYTES
                view = view[len(chunk):]
        return tensor

    def read_into(self, tensor, *, offset=0):
        return self._io(tensor, offset, False)

    def write(self, tensor, *, offset=0):
        self._io(tensor, offset, True)

    def close(self):
        with self._lock:
            self._closed = True


def serve(storage, *, socket_path, first_block, block_count, stop, index=0,
          qid=2, writable=False, ready=None, timeout=30):
    """Run one serialized owner until stop.is_set(). Caller closes storage.

    Create the parent directory privately before granting clients access.
    A fresh socket path is required. No network listener or deserialization.
    """
    spec = _range(index, qid, first_block, block_count)
    path = Path(socket_path)
    if path.parent.stat().st_mode & 0o077:
        raise PermissionError("socket requires a private directory")
    if type(writable) is not bool:
        raise TypeError("writable must be a bool")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(os.fspath(path))
        try:
            path.chmod(0o600)
            listener.listen(32)
            listener.settimeout(0.25)
            if ready is not None:
                ready.set()
            while not stop.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(timeout)
                    try:
                        header = bytearray(_HEADER.size)
                        _receive(conn, memoryview(header))
                        magic, write, *identity, offset, size = _HEADER.unpack(header)
                        if (magic != _MAGIC or tuple(identity) != spec or write not in (0, 1)
                                or (write and not writable) or not 0 < size <= _MAX
                                or size % BLOCK_BYTES or offset + size // BLOCK_BYTES > block_count):
                            raise ValueError("invalid I/O descriptor")
                        buf = torch.empty(size, dtype=torch.uint8, device="cpu")
                        if write:
                            _receive(conn, _view(buf))
                            storage.write(buf, offset=offset)
                        else:
                            storage.read_into(buf, offset=offset)
                        conn.sendall(b"\x01")
                        if not write:
                            conn.sendall(_view(buf))
                    except (OSError, EOFError, ValueError, RuntimeError):
                        _LOG.exception("host queue request failed")
                        # Close on any error, including a partially sent read.
        finally:
            path.unlink()
