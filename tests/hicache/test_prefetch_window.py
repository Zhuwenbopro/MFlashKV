import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mflashkv import prefetch_window as window


class TestWindow(unittest.TestCase):
    def setUp(self):
        self.started = []
        self.scheduler = SimpleNamespace(
            enable_hicache_storage=True, enable_waiting_queue_dfs_prefetch=False,
            server_args=SimpleNamespace(hicache_host_memory_mode="cache"),
            waiting_queue=[], _prefetch_kvcache=lambda req, **kw: self.started.append(req.rid))
        self.queue = self.scheduler.waiting_queue

    def enqueue(self, *ids):
        for rid in ids:
            req = SimpleNamespace(rid=rid)
            window.enqueue(self.scheduler, req, False)
            self.queue.append(req)

    @patch.object(window, "_WINDOW", 2)
    def test_priority_move_window_and_cancel(self):
        self.enqueue(0, 1, 2, 3)
        self.queue.reverse()
        window.advance(self.scheduler)
        window.advance(self.scheduler)
        self.assertEqual(self.started, [3, 2])
        self.assertTrue(window.pending(self.queue[2]))
        self.queue.pop(2)
        self.queue.pop(0)
        window.advance(self.scheduler)
        self.assertEqual(self.started, [3, 2, 0])
        self.assertFalse(any(map(window.pending, self.queue)))

    @patch.object(window, "_WINDOW", 0)
    def test_default(self):
        self.enqueue(1, 2, 3)
        self.assertEqual(self.started, [1, 2, 3])

    @patch.object(window, "_WINDOW", 2)
    def test_replay_switch_and_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy"
            with patch.object(window, "_POLICY", str(path)):
                path.write_text("baseline")
                self.enqueue(0)
                path.write_text("optimized")
                self.enqueue(1, 2)
                window.advance(self.scheduler)
                self.assertEqual(self.started, [0, 1])
                self.scheduler.enable_waiting_queue_dfs_prefetch = True
                self.enqueue(3)
                self.assertEqual(self.started, [0, 1, 3])
                window.enqueue(self.scheduler, self.queue[2], True)
                self.assertFalse(window.pending(self.queue[2]))
                self.assertEqual(self.started, [0, 1, 3, 2])
