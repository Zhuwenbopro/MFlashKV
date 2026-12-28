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
        self.lib.mf_torch_read.return_value = 0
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
        for mode in (None, 1, True, "bad", []):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                HcuStorage(**self.opts, read_mode=mode)
        self.lib.mf_torch_open.assert_not_called()

    def test_metadata_is_selected_once_per_queue(self):
        kernel = self.lib.mf_torch_open_kernel_metadata
        kernel.side_effect = self.lib.mf_torch_open.side_effect
        with HcuStorage(**self.opts, metadata_mode="kernel", writable=True) as q:
            self.lib.mf_torch_open.assert_not_called()
            x = self.tensor()
            q.read_into(x)
            q.read_pages_into(x, [5])
            q.write(x)
            self.assertEqual(self.lib.mf_torch_read.call_count, 2)
            self.lib.mf_torch_io.assert_called_once_with(q._handle, 0x40000, 4096, 0, 99, 1)
        kernel.assert_called_once()
        self.assertEqual(kernel.call_args.args[:-1], (b"/dev/mflashkv_target", 2, 0, 1, 2048, 8))
        self.lib.mf_torch_close.assert_called_once()

    def test_metadata_rejects_invalid_modes_and_old_library(self):
        for value in ("", "Kernel", "auto", None, True, []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "metadata_mode"):
                HcuStorage(**self.opts, metadata_mode=value)
        self.lib.mf_torch_open_kernel_metadata.assert_not_called()
        self.lib.mf_torch_open.assert_not_called()
        del self.lib.mf_torch_open_kernel_metadata
        with self.assertRaisesRegex(RuntimeError, "updated"):
            HcuStorage(**self.opts, metadata_mode="kernel")
        self.lib.mf_torch_open.assert_not_called()
        with HcuStorage(**self.opts), HcuStorage(**self.opts, metadata_mode="copy"):
            self.assertEqual(self.lib.mf_torch_open.call_count, 2)

    def test_metadata_retries_partial_open_cleanup(self):
        def failed(*args):
            self.lib.mf_torch_open.side_effect(*args)
            return -errno.EIO

        self.lib.mf_torch_open_kernel_metadata.side_effect = failed
        with self.assertRaises(OSError) as error:
            HcuStorage(**self.opts, metadata_mode="kernel")
        self.assertEqual(error.exception.errno, errno.EIO)
        self.lib.mf_torch_close.assert_called_once()
        self.lib.mf_torch_open.assert_not_called()

    def test_stream_offset_and_close(self):
        x = self.tensor(4096)
        with HcuStorage(**self.opts, writable=True) as q:
            q.write(x, offset=6)
            self.lib.mf_torch_io.assert_called_with(q._handle, 0x40000, 8192, 6, 99, 1)
            self.bump.assert_not_called()
            self.assertIs(q.read_into(x, offset=1), x)
            self.lib.mf_torch_read.assert_called_with(q._handle, 0x40000, 8192, 1, None, 99, 2)
            self.bump.assert_called_once_with(x)
        q.close()
        self.lib.mf_torch_close.assert_called_once()
        with self.assertRaises(RuntimeError):
            q.read_into(x)
        with self.assertRaises(RuntimeError):
            q.read_pages_into(x, [0, 1])

    def test_read_mode_override_is_per_call(self):
        x = self.tensor()
        with HcuStorage(**self.opts, read_mode="window") as q:
            for mode, code in (("batch", 0), ("shuffled", 2), (None, 1)):
                q.read_into(x, offset=7, read_mode=mode)
                self.lib.mf_torch_read.assert_called_with(q._handle, 0x40000, 4096, 7, None, 99, code)
        self.lib.mf_torch_io.assert_not_called()

    def test_gather_preserves_order_duplicates_and_large_lists(self):
        with HcuStorage(**self.opts, read_mode="batch") as q:
            for offsets, mode, code in (([7, 1, 7], None, 0), ([3, 0] * 1025, "shuffled", 2)):
                x = self.tensor(2048 * len(offsets))
                self.assertIs(q.read_pages_into(x, iter(offsets), read_mode=mode), x)
                handle, ptr, size, offset, pages, stream, actual_mode = self.lib.mf_torch_read.call_args.args
                self.assertIs(handle, q._handle)
                self.assertEqual((ptr, size, offset, stream, actual_mode),
                                 (0x40000, 4096 * len(offsets), 0, 99, code))
                self.assertEqual(list(pages), offsets)
                self.bump.assert_called_with(x)
        self.lib.mf_torch_io.assert_not_called()

    def test_reject_invalid_pages_and_modes_before_mutation(self):
        x = self.tensor(4096)
        with HcuStorage(**self.opts) as q:
            for offsets in ([], [0], [1, 2, 3], [0, -1], [0, 8], [0, True], [0, 2**64]):
                with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                    q.read_pages_into(x, offsets)
            with self.assertRaises(TypeError):
                q.read_pages_into(x, None)
            with self.assertRaises(ValueError):
                q.read_into(x, read_mode="wrong")
            with self.assertRaises(ValueError):
                q.read_pages_into(x, [0, 1], read_mode=False)
            x.requires_grad = True
            with self.assertRaises(ValueError):
                q.read_pages_into(x, [0, 1])
            x.requires_grad = False
            self.capture.return_value = True
            with self.assertRaises(RuntimeError):
                q.read_pages_into(x, [0, 1])
            self.capture.return_value = False
        self.bump.assert_not_called()
        self.lib.mf_torch_read.assert_not_called()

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
        self.lib.mf_torch_read.assert_not_called()

    def test_io_error_propagates_and_releases_queue(self):
        self.lib.mf_torch_read.return_value = -errno.EIO
        with self.assertRaises(OSError) as error:
            with HcuStorage(**self.opts) as q:
                q.read_into(self.tensor())
        self.assertEqual(error.exception.errno, errno.EIO)
        self.lib.mf_torch_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
