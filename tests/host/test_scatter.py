"""CPU-only HostStorage scatter contract on a shared tensor."""
import ctypes as C
import errno
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock, patch

import torch

from mflashkv.host import BLOCK_BYTES, HostStorage


class ScatterTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.lib = Mock()
        stack.enter_context(patch("mflashkv.host._load_library", return_value=self.lib))

        def open_queue(path, index, qid, first, count, writable, timeout, ptr):
            C.cast(ptr, C.POINTER(C.c_void_p))[0] = index + 1
            return 0

        self.lib.mf_host_open.side_effect = open_queue
        self.lib.mf_host_close.return_value = 0
        self.handles = [
            stack.enter_context(HostStorage(library="unused", index=d, first_block=100,
                                            block_count=16))
            for d in range(4)
        ]

    def test_disjoint_stripes(self):
        barrier = threading.Barrier(4, timeout=5)
        out = torch.full((2 + 8 * 16, BLOCK_BYTES), 0xA5, dtype=torch.uint8)
        before = out._version

        def scatter(handle, ptr, capacity, src, dst, n):
            self.assertEqual(capacity, out.numel())
            barrier.wait()
            for i in range(n):
                C.memset(ptr + dst[i] * BLOCK_BYTES, 16 * handle.value + src[i], BLOCK_BYTES)
            return 0

        self.lib.mf_host_read_pages_scatter.side_effect = scatter
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = []
            for d, handle in enumerate(self.handles):
                ids = [1 + d * 16 + i + stripe * 64 for stripe in range(2) for i in range(16)]
                futures.append(pool.submit(handle.read_pages_scatter, out, list(range(16)) * 2, ids))
            for future in futures:
                self.assertIs(future.result(), out)
        self.assertEqual(out._version, before + 4)
        expected = [0xA5] + list(range(16, 80)) * 2 + [0xA5]
        self.assertTrue(torch.equal(out, torch.tensor(expected, dtype=torch.uint8)[:, None].expand_as(out)))

    def test_validation_and_legacy_library(self):
        q = self.handles[0]
        out = torch.empty(2 * BLOCK_BYTES, dtype=torch.uint8)
        before = out._version
        self.assertIs(q.read_pages_scatter(out, [], []), out)
        for src, dst in [([0], []), ([-1], [0]), ([16], [1]), ([False], [0]),
                         ([0], [1.0]), ([0], [-1]), ([0], [2]), ([0, 1], [1, 1]),
                         ([0], [2**64]), ([0, 0, 0], [0, 1, 2])]:
            with self.assertRaises(ValueError):
                q.read_pages_scatter(out, src, dst)
        self.lib.mf_host_read_pages_scatter.assert_not_called()
        self.assertEqual(out._version, before)
        self.lib.mf_host_read_pages_scatter.return_value = -errno.ETIMEDOUT
        with self.assertRaises(OSError):
            q.read_pages_scatter(out, [0], [0])
        self.assertEqual(out._version, before + 1)
        del self.lib.mf_host_read_pages_scatter
        with self.assertRaisesRegex(RuntimeError, "updated"):
            q.read_pages_scatter(out, [0], [0])


if __name__ == "__main__":
    unittest.main()
