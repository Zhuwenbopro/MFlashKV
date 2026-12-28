"""Exercise the real AF_UNIX proxy with an in-memory CPU tensor backing store."""

import os
import socket
import tempfile
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from mflashkv import BLOCK_BYTES, proxy


class MemoryStorage:
    def __init__(self, count):
        self.data = torch.zeros(count * BLOCK_BYTES, dtype=torch.uint8)
        self.calls = []

    def _slice(self, tensor, offset, op):
        if tensor.device.type != "cpu" or tensor.dtype != torch.uint8:
            raise ValueError("unexpected storage buffer")
        start = offset * BLOCK_BYTES
        self.calls.append((op, offset, tensor.numel()))
        return self.data.narrow(0, start, tensor.numel())

    def write(self, tensor, *, offset=0):
        self._slice(tensor, offset, "write").copy_(tensor)

    def read_into(self, tensor, *, offset=0):
        return tensor.copy_(self._slice(tensor, offset, "read"))


@unittest.skipUnless(hasattr(socket, "AF_UNIX") and os.name == "posix", "needs Unix sockets")
class ProxyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "queue.sock"
        self.spec = dict(socket_path=self.path, first_block=2**34 + 3, block_count=8,
                         index=1, qid=3)
        self.storage = MemoryStorage(self.spec["block_count"])

    @contextmanager
    def owner(self, *, writable=True):
        ready, stop = threading.Event(), threading.Event()
        with ThreadPoolExecutor(max_workers=1) as worker:
            task = worker.submit(proxy.serve, self.storage, **self.spec, writable=writable,
                                 stop=stop, ready=ready, timeout=2)
            try:
                if not ready.wait(3):
                    if task.done():
                        task.result()
                    self.fail("owner failed to bind the socket")
                self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
                yield
            finally:
                stop.set()
                task.result(timeout=5)
        self.assertFalse(self.path.exists())

    def client(self, **options):
        return proxy.ProxyStorage(**{**self.spec, **options}, timeout_ms=3000)

    def test_chunked_round_trip(self):
        source = torch.arange(1, 5 * BLOCK_BYTES // 2 + 1, dtype=torch.int16).view(5, -1)
        out = torch.empty_like(source)
        # Force multiple messages and a shorter final chunk without allocating 64 MiB.
        with patch.object(proxy, "_MAX", 2 * BLOCK_BYTES), self.owner():
            writer = self.client(writable=True)
            reader = self.client()
            self.assertIsNone(writer.write(source, offset=3))
            before = out._version
            self.assertIs(reader.read_into(out, offset=3), out)
            self.assertEqual(out._version, before + 1)
            self.assertTrue(torch.equal(out, source))
            self.assertFalse(self.storage.data[:3 * BLOCK_BYTES].any())
            self.assertEqual(self.storage.calls, [
                (op, offset, size * BLOCK_BYTES)
                for op in ("write", "read") for offset, size in ((3, 2), (5, 2), (7, 1))
            ])
            writer.close()
            writer.close()
            with self.assertRaises(RuntimeError):
                writer.write(source)
            reader.close()

    def test_client_validation_before_connect(self):
        # No listener. Invalid requests must be rejected before touching a socket.
        data = torch.empty(BLOCK_BYTES, dtype=torch.uint8)
        client = self.client()
        with self.assertRaises(PermissionError):
            client.write(data)
        for offset in (-1, True, 8, 2**64):
            with self.assertRaises(ValueError):
                client.read_into(data, offset=offset)
        for bad in (data[:0], data[1:], data.view(2, -1).t(),
                    torch.empty(1024, requires_grad=True), data.to("meta")):
            with self.assertRaises(ValueError):
                client.read_into(bad)
        with self.assertRaises(ValueError):
            self.client(first_block=2**64 - 1)

    def test_reject_sparse_and_quantized_before_view(self):
        client = self.client(writable=True)
        sparse = torch.zeros(BLOCK_BYTES // 4, dtype=torch.float32).to_sparse()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"torch\.quantize_per_tensor, .*deprecated", UserWarning)
            quantized = torch.quantize_per_tensor(torch.zeros(BLOCK_BYTES), 1.0, 0, torch.qint8)
        for tensor in (sparse, quantized):
            for operation in (client.read_into, client.write):
                with self.subTest(layout=tensor.layout, dtype=tensor.dtype, op=operation.__name__):
                    with self.assertRaisesRegex(ValueError, "non-quantized strided"):
                        operation(tensor)

    def test_owner_enforces_read_only(self):
        data = torch.full((BLOCK_BYTES,), 7, dtype=torch.uint8)
        with self.owner(writable=False):
            client = self.client(writable=True)
            with self.assertLogs(proxy.__name__, "ERROR"), self.assertRaises(OSError):
                client.write(data)
            self.assertFalse(self.storage.calls)
            client.read_into(data)
            self.assertFalse(data.any())

    def test_owner_requires_private_directory(self):
        self.path.parent.chmod(0o755)
        try:
            stop = threading.Event()
            stop.set()
            with self.assertRaises(PermissionError):
                proxy.serve(self.storage, **self.spec, stop=stop)
        finally:
            self.path.parent.chmod(0o700)
        self.assertFalse(self.path.exists())

    def test_backend_error_does_not_replay_write(self):
        data = torch.full((BLOCK_BYTES,), 17, dtype=torch.uint8)
        with self.owner():
            client = self.client(writable=True)
            with patch.object(self.storage, "write", side_effect=OSError("ambiguous write")) as write:
                with self.assertLogs(proxy.__name__, "ERROR"), self.assertRaises(OSError):
                    client.write(data)
                write.assert_called_once()
            client.read_into(data)
            self.assertFalse(data.any())

    def test_owner_rejects_bad_descriptors_and_incomplete_writes(self):
        data = torch.empty(BLOCK_BYTES, dtype=torch.uint8)
        with self.owner():
            for options in (dict(index=2), dict(qid=1), dict(first_block=0), dict(block_count=9)):
                with self.assertLogs(proxy.__name__, "ERROR"), self.assertRaises(OSError):
                    self.client(**options).read_into(data)
            # Bypass client validation to check the owner's independent bounds.
            for offset, size, payload in ((7, 2 * BLOCK_BYTES, b""), (0, 7, b""),
                                          (0, proxy._MAX + 1, b""), (2, BLOCK_BYTES, b"short")):
                with self.assertLogs(proxy.__name__, "ERROR"), socket.socket(socket.AF_UNIX) as conn:
                    conn.settimeout(3)
                    conn.connect(str(self.path))
                    conn.sendall(proxy._HEADER.pack(proxy._MAGIC, 1, 1, 3,
                                                    self.spec["first_block"], 8, offset, size)
                                 + payload)
                    conn.shutdown(socket.SHUT_WR)
                    self.assertEqual(conn.recv(1), b"")
            self.assertFalse(self.storage.calls)
            self.client().read_into(data, offset=7)
            self.assertFalse(data.any())

    def test_concurrent_clients(self):
        workers = self.spec["block_count"]
        barrier = threading.Barrier(workers, timeout=5)

        def exercise(rank):
            client = self.client(writable=True)
            src = torch.full((BLOCK_BYTES,), rank + 1, dtype=torch.uint8)
            client.write(src, offset=rank)
            barrier.wait()
            dest = torch.empty_like(src)
            client.read_into(dest, offset=rank)
            client.close()
            self.assertTrue(torch.equal(src, dest))

        with self.owner(), ThreadPoolExecutor(max_workers=workers) as clients:
            list(clients.map(exercise, range(workers)))
        self.assertEqual(len(self.storage.calls), workers * 2)


if __name__ == "__main__":
    unittest.main()
