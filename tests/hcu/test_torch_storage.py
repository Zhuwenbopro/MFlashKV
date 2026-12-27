"""PyTorch API contract tests. No HCU, kernel module or SSD required."""

import ctypes
import errno
import unittest
from contextlib import ExitStack, nullcontext
from unittest.mock import Mock, patch

import torch
from mflashkv import HcuStorage, storage


class StorageTest(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.lib = Mock()
        self.lib.mf_torch_io.return_value = 0
        self.lib.mf_torch_last_error.return_value = b"mock I/O failure"

        def set_handle(out, value):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = value
            return 0

        self.lib.mf_torch_open.side_effect = lambda *args: set_handle(args[-1], 17)
        self.lib.mf_torch_close.side_effect = lambda out: set_handle(out, None)
        ctx.enter_context(patch.object(storage, "_load_library", return_value=self.lib))
        ctx.enter_context(patch.object(torch.version, "hip", "mock"))
        ctx.enter_context(patch.object(torch.cuda, "device", return_value=nullcontext()))
        self.capture = ctx.enter_context(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        ctx.enter_context(patch.object(torch.cuda, "current_stream", return_value=Mock(cuda_stream=99)))
        self.bump = ctx.enter_context(patch.object(torch.autograd.graph, "increment_version"))
        self.opts = dict(device=2, first_block=2048, block_count=8, library="unused")

    def tensor(self, n=2048, device=2):
        x = Mock(spec=torch.Tensor)
        x.is_cuda = True
        x.device = torch.device("cuda", device)
        x.layout = torch.strided
        x.is_contiguous.return_value = True
        x.requires_grad = x.is_quantized = False
        x.is_conj.return_value = x.is_neg.return_value = x.is_inference.return_value = False
        x.numel.return_value = n
        x.element_size.return_value = 2
        x.data_ptr.return_value = 0x40000
        return x

    def test_bounds_before_ctypes_conversion(self):
        for key, value in (("first_block", -1), ("first_block", 2**64-1),
                           ("device", -1), ("qid", 0), ("index", 2**32),
                           ("block_count", 0), ("block_count", True)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                HcuStorage(**{**self.opts, key: value})
        with self.assertRaises(TypeError):
            HcuStorage(**self.opts, writable="False")
        self.lib.mf_torch_open.assert_not_called()

    def test_stream_offset_and_close(self):
        x = self.tensor(4096)
        with HcuStorage(**self.opts, writable=True) as q:
            q.write(x, offset=6)
            self.lib.mf_torch_io.assert_called_with(q._handle, 0x40000, 8192, 6, 99, 1)
            self.bump.assert_not_called()
            self.assertIs(q.read_into(x, offset=1), x)
            self.lib.mf_torch_io.assert_called_with(q._handle, 0x40000, 8192, 1, 99, 0)
            self.bump.assert_called_once_with(x)
        q.close()
        self.lib.mf_torch_close.assert_called_once()
        with self.assertRaises(RuntimeError):
            q.read_into(x)

    def test_reject_unsafe_io(self):
        with HcuStorage(**self.opts) as q:
            with self.assertRaises(PermissionError):
                q.write(self.tensor())
            for offset in (-1, 7, 2**64, False):
                with self.assertRaises(ValueError):
                    q.read_into(self.tensor(4096), offset=offset)
            for tensor in (self.tensor(0), self.tensor(2049), self.tensor(device=1),
                           torch.empty(4096, dtype=torch.uint8)):
                with self.assertRaises(ValueError):
                    q.read_into(tensor)
            x = self.tensor()
            x.is_contiguous.return_value = False
            with self.assertRaises(ValueError):
                q.read_into(x)
            self.capture.return_value = True
            with self.assertRaises(RuntimeError):
                q.read_into(self.tensor())
            self.capture.return_value = False
        self.lib.mf_torch_io.assert_not_called()

    def test_io_error_propagates_and_releases_queue(self):
        self.lib.mf_torch_io.return_value = -errno.EIO
        with self.assertRaises(OSError) as error:
            with HcuStorage(**self.opts) as q:
                q.read_into(self.tensor())
        self.assertEqual(error.exception.errno, errno.EIO)
        self.lib.mf_torch_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
