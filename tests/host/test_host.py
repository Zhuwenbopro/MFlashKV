"""CPU PyTorch contract tests, no target driver or SSD needed."""

import ctypes as C
import errno
import unittest
from unittest.mock import Mock, patch

import torch

from mflashkv import BLOCK_BYTES
from mflashkv.host import HostStorage


class HostStorageTest(unittest.TestCase):
    def setUp(self):
        self.opts = dict(library="unused", first_block=2**33, block_count=3)
        self.lib = Mock()

        def handle(out, value):
            C.cast(out, C.POINTER(C.c_void_p))[0] = value
            return 0

        self.lib.mf_host_open.side_effect = lambda *args: handle(args[-1], 73)
        self.lib.mf_host_close.side_effect = lambda out: handle(out, None)
        self.disk = C.create_string_buffer(3 * BLOCK_BYTES)

        def io(h, data, size, offset, pages, write):
            self.assertEqual(h.value, 73)
            for i in range(size // BLOCK_BYTES):
                page = pages[i] if pages is not None else offset + i
                self.assertIn(page, range(3))
                buf = data + i * BLOCK_BYTES
                slot = C.addressof(self.disk) + page * BLOCK_BYTES
                if write:
                    C.memmove(slot, buf, BLOCK_BYTES)
                else:
                    C.memmove(buf, slot, BLOCK_BYTES)
            return 0

        self.lib.mf_host_io.side_effect = io
        self.lib.mf_host_write_normal.side_effect = lambda *args: io(*args, None, 1)
        self.lib.mf_host_flush.return_value = 0
        loader = patch("mflashkv.host._load_library", return_value=self.lib)
        loader.start()
        self.addCleanup(loader.stop)

    def test_raw_bytes_and_repeated_gather(self):
        src = torch.arange(1, BLOCK_BYTES + 1, dtype=torch.int16).reshape(2, -1)
        out = torch.empty_like(src)
        with HostStorage(**self.opts, writable=True) as storage:
            self.assertEqual(self.lib.mf_host_open.call_args.args[:-1],
                             (b"/dev/mflashkv_target", 0, 2, 2**33, 3, 1, 30000))
            self.assertIsNone(storage.write(src, offset=1))
            before = out._version
            self.assertIs(storage.read_into(out, offset=1), out)
            self.assertEqual(out._version, before + 1)
            self.assertTrue(torch.equal(out, src))
            gather = torch.empty((4, src.size(1)), dtype=src.dtype)
            self.assertIs(storage.read_pages_into(gather, iter([2, 1, 2, 2])), gather)
            self.assertTrue(torch.equal(gather, src[[1, 0, 1, 1]]))
        storage.close()
        self.lib.mf_host_close.assert_called_once()
        self.lib.mf_host_write_normal.assert_not_called()
        self.lib.mf_host_flush.assert_not_called()
        with self.assertRaises(RuntimeError):
            storage.read_into(out)

    def test_normal_write_and_explicit_flush(self):
        src = torch.full((BLOCK_BYTES,), 77, dtype=torch.uint8)
        out = torch.empty_like(src)
        with HostStorage(**self.opts, writable=True, write_mode="normal") as storage:
            self.assertIsNone(storage.write(src, offset=2))
            self.lib.mf_host_io.assert_not_called()
            self.lib.mf_host_write_normal.assert_called_once_with(
                storage._handle, src.data_ptr(), BLOCK_BYTES, 2
            )
            self.lib.mf_host_flush.assert_not_called()
            self.assertIsNone(storage.flush())
            self.lib.mf_host_flush.assert_called_once_with(storage._handle)
            storage.read_into(out, offset=2)
            self.assertTrue(torch.equal(src, out))
            with self.assertRaises(ValueError):
                storage.write(src, offset=3)
            with patch("mflashkv.host.os.getpid", return_value=-1):
                with self.assertRaises(RuntimeError):
                    storage.flush()
        with self.assertRaises(RuntimeError):
            storage.flush()
        self.lib.mf_host_flush.assert_called_once()

    def test_flush_error(self):
        self.lib.mf_host_flush.return_value = -errno.ETIMEDOUT
        with HostStorage(**self.opts, writable=True, write_mode="fua") as storage:
            with self.assertRaises(OSError) as exc:
                storage.flush()
            self.assertEqual(exc.exception.errno, errno.ETIMEDOUT)
        self.lib.mf_host_flush.assert_called_once()

    def test_legacy_library(self):
        del self.lib.mf_host_flush
        with self.assertRaises(RuntimeError):
            HostStorage(**self.opts, writable=True, write_mode="normal")
        del self.lib.mf_host_write_normal
        self.lib.mf_host_open.assert_not_called()
        with HostStorage(**self.opts, writable=True) as storage:
            storage.write(torch.full((BLOCK_BYTES,), 55, dtype=torch.uint8))
            self.assertEqual(self.lib.mf_host_io.call_args.args[-1], 1)
            with self.assertRaises(RuntimeError):
                storage.flush()

    def test_validate_before_io(self):
        data = torch.empty(BLOCK_BYTES, dtype=torch.uint8)
        with HostStorage(**self.opts) as storage:
            with self.assertRaises(PermissionError):
                storage.write(data)
            with self.assertRaises(PermissionError):
                storage.flush()
            self.lib.mf_host_flush.assert_not_called()
            for offset in (-1, True, 3, 2**64):
                with self.assertRaises(ValueError):
                    storage.read_into(data, offset=offset)
            for offsets in ([0, 1], [-1], [3], [False], []):
                with self.assertRaises(ValueError):
                    storage.read_pages_into(data, offsets)
            for bad in (data[1:], data[:0], data.view(2, -1).t(),
                        torch.empty(BLOCK_BYTES, device="meta"),
                        torch.empty(1024, requires_grad=True)):
                with self.assertRaises(ValueError):
                    storage.read_into(bad)
            with torch.inference_mode():
                inference = torch.empty_like(data)
            with self.assertRaises(ValueError):
                storage.read_into(inference)
            with patch("mflashkv.host.os.getpid", return_value=-1):
                with self.assertRaises(RuntimeError):
                    storage.read_into(data)
                with self.assertRaises(RuntimeError):
                    storage.close()
            self.lib.mf_host_io.assert_not_called()

    def test_limits(self):
        for key, value in (("first_block", 2**64 - 1), ("block_count", 0),
                           ("index", -1), ("qid", 0), ("timeout_ms", 2**32),
                           ("timeout_ms", 0), ("target", b"a\x00b")):
            with self.assertRaises(ValueError):
                HostStorage(**{**self.opts, key: value})
        with self.assertRaises(TypeError):
            HostStorage(**self.opts, writable=1)
        for mode in (None, False, [], "invalid"):
            with self.assertRaises(ValueError):
                HostStorage(**self.opts, write_mode=mode)
        self.lib.mf_host_open.assert_not_called()

    def test_failure_and_version(self):
        data = torch.empty(BLOCK_BYTES, dtype=torch.uint8)
        with HostStorage(**self.opts) as storage:
            self.lib.mf_host_io.side_effect = None
            self.lib.mf_host_io.return_value = -errno.ETIMEDOUT
            before = data._version
            with self.assertRaises(OSError) as exc:
                storage.read_into(data)
            self.assertEqual(exc.exception.errno, errno.ETIMEDOUT)
            self.assertEqual(data._version, before + 1)


if __name__ == "__main__":
    unittest.main()
