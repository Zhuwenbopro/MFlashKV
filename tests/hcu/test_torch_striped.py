"""Striped read contract. The HIP library and HCU tensor are mocked."""

import ctypes as C
import errno
import unittest
from contextlib import ExitStack, nullcontext
from unittest.mock import Mock, patch

import torch

from mflashkv import HcuStorage, storage


class StripedTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.lib = Mock()
        self.lib.mf_torch_read_striped.return_value = 0
        self.lib.mf_torch_last_error.return_value = b"read failed"

        def handle(out, n):
            C.cast(out, C.POINTER(C.c_void_p))[0] = n
            return 0

        self.lib.mf_torch_open.side_effect = lambda *args: handle(args[-1], 20 + args[2])
        self.lib.mf_torch_close.side_effect = lambda out: handle(out, None)
        stack.enter_context(patch.object(storage, "_load_library", return_value=self.lib))
        stack.enter_context(patch.object(torch.version, "hip", "mock"))
        stack.enter_context(patch.object(torch.cuda, "device", return_value=nullcontext()))
        stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=Mock(cuda_stream=99)))
        self.capture = stack.enter_context(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        self.bump = stack.enter_context(patch.object(torch.autograd.graph, "increment_version"))
        self.peers = [
            stack.enter_context(HcuStorage(
                library="unused", device=2, first_block=1000 + index, block_count=17, index=index
            ))
            for index in (5, 3, 0, 4)
        ]
        self.reader = self.peers[0].read_striped_into

    def tensor(self, pages):
        x = Mock(spec=torch.Tensor)
        x.device = torch.device("cuda", 2)
        x.layout, x.is_cuda = torch.strided, True
        x.is_contiguous.return_value = True
        x.requires_grad = x.is_quantized = False
        x.is_conj.return_value = x.is_neg.return_value = x.is_inference.return_value = False
        x.numel.return_value, x.element_size.return_value = pages * 4096, 1
        x.data_ptr.return_value = 0x50000
        return x

    def test_order_and_stream(self):
        offsets = [112, 16, 0, 15, 64, 80, 96, 16]
        x = self.tensor(len(offsets))
        self.assertIs(self.reader(x, iter(offsets), peers=self.peers), x)
        args = self.lib.mf_torch_read_striped.call_args.args
        self.assertEqual(list(args[0]), [25, 23, 20, 24])
        self.assertEqual(args[1:4], (4, 0x50000, len(offsets) * 4096))
        self.assertEqual(list(args[4]), offsets)
        self.assertEqual(args[5:], (16, 99, 2))
        self.bump.assert_called_once_with(x)
        self.lib.mf_torch_read.assert_not_called()

    def test_preflight(self):
        x = self.tensor(1)
        for peers in (self.peers[:3], self.peers[::-1], [self.peers[0]] * 4):
            with self.assertRaises(ValueError):
                self.reader(x, [0], peers=peers)
        for pages in ([0, 1], [True], [-1], [2**64], [65], [113]):
            with self.assertRaises(ValueError):
                self.reader(x, pages, peers=self.peers)
        for stripe in (0, True, -1, 2**64):
            with self.assertRaises(ValueError):
                self.reader(x, [0], peers=self.peers, stripe_blocks=stripe)
        with patch.object(self.peers[-1], "_device", 7), self.assertRaises(ValueError):
            self.reader(x, [0], peers=self.peers)
        with patch.object(self.peers[-1], "_pid", -1), self.assertRaises(RuntimeError):
            self.reader(x, [0], peers=self.peers)
        self.capture.return_value = True
        with self.assertRaises(RuntimeError):
            self.reader(x, [0], peers=self.peers)
        self.capture.return_value = False
        self.peers[-1].close()
        with self.assertRaises(RuntimeError):
            self.reader(x, [0], peers=self.peers)
        self.bump.assert_not_called()
        self.lib.mf_torch_read_striped.assert_not_called()

    def test_error_releases_all_locks(self):
        def failed(*args):
            self.assertTrue(all(q._lock.locked() for q in self.peers))
            return -errno.EIO

        self.lib.mf_torch_read_striped.side_effect = failed
        x = self.tensor(1)
        with self.assertRaises(OSError):
            self.reader(x, [67], stripe_blocks=1, peers=self.peers)
        self.bump.assert_called_once_with(x)
        self.assertFalse(any(q._lock.locked() for q in self.peers))


if __name__ == "__main__":
    unittest.main()
