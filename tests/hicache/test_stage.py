"""CPU-only HiCache staging tests. No SGLang installation or target needed."""

import unittest
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import torch
from mflashkv.stage import StagedPages, install_controller_hook


class Transfer(NamedTuple):
    host_pool: object
    device_pool: object
    host_indices: torch.Tensor
    device_indices: torch.Tensor
    layer_mapper: object = None
    is_draft: bool = False


def slots(pool, rows):
    return torch.tensor(
        [row * pool.page_size + i for row in rows for i in range(pool.page_size)],
        dtype=torch.int64,
    )


def transfer(pool, src, dst, mapper=None, draft=False):
    return Transfer(pool, None, slots(pool, src), slots(pool, dst), mapper, draft)


class Pool:
    """Byte-packed page_first_direct host rows and layer-major destinations."""

    layout = "page_first_direct"

    def __init__(self, layers=2, page_size=4, width=20, state=False):
        self.layer_num = layers
        self.page_size = page_size
        self.kv_buffer = torch.full((8, layers, 1, width), 0xEE, dtype=torch.uint8)
        self.buffers = [
            torch.full((8, width), 0xA5, dtype=torch.uint8) for _ in range(layers)
        ]
        if state:
            self.device_page_views = self.buffers
            self.state_page_bytes = width
        else:
            self.device_buffers = [b.view(torch.int32) for b in self.buffers]
            self.item_bytes = width
        self.fallback_calls = 0

    def load_to_device_per_layer(
        self, device_pool, host, device, layer, io_backend, *, is_draft
    ):
        self.fallback_calls += 1
        for h, d in zip(host[:: self.page_size], device[:: self.page_size]):
            self.buffers[layer][d // self.page_size].copy_(
                self.kv_buffer[h // self.page_size, layer, 0]
            )

    def backup_from_device_all_layer(self, device_pool, host_indices, *args):
        return len(host_indices)

    def free(self, indices):
        return len(indices)

    def clear(self):
        pass

    def destroy(self):
        pass


def group(**pools):
    entries = [SimpleNamespace(name=k, host_pool=v) for k, v in pools.items()]
    return SimpleNamespace(entries=entries, anchor_entry=entries[0])


class CpuScatter:
    """Copy the exact byte ranges requested by the real planner."""

    def __init__(self):
        self.calls = 0

    def copy(self, jobs):
        self.calls += 1
        for src, start, dst, offset, size in jobs:
            dst.view(torch.uint8).flatten().narrow(0, offset, size).copy_(
                src.narrow(0, start, size)
            )


def submit(transfers, layers):
    # Same callback order as L2TransferEngine.submit_host_to_device.
    for layer in range(layers):
        for t in transfers:
            local = t.layer_mapper(layer) if t.layer_mapper else layer
            if local is None or (not t.layer_mapper and local >= t.host_pool.layer_num):
                continue
            t.host_pool.load_to_device_per_layer(
                t.device_pool,
                t.host_indices,
                t.device_indices,
                local,
                "direct",
                is_draft=t.is_draft,
            )


def stage_rows(stage, *entries):
    """Store independent nonzero patterns and leave 4 KiB padding as a guard."""
    batch = torch.full((len(entries) * 4096,), 0xDD, dtype=torch.uint8)
    locations = []
    for i, (pool, row, seed) in enumerate(entries):
        start = i * 4096
        page = pool.kv_buffer[row]
        pattern = (torch.arange(page.numel(), dtype=torch.int32) + seed) % 251 + 1
        page.flatten().copy_(pattern)
        batch[start : start + page.numel()].copy_(page.flatten())
        locations.append((pool, row, start))
    stage.insert(batch, locations)


class StageTest(unittest.TestCase):
    def setUp(self):
        self.scatter = CpuScatter()
        self.stage = StagedPages(16 * 4096, self.scatter)
        self.addCleanup(self.stage.close)

    def test_one_shot_reordered_main_and_draft(self):
        swa = Pool(layers=5)
        stage_rows(self.stage, (swa, 2, 5), (swa, 6, 97))
        original = swa.kv_buffer.clone()
        swa.kv_buffer.zero_()  # A hidden host fallback would now copy zeros.
        loads = [
            transfer(swa, [6, 2], [1, 4], {0: 2, 2: 0, 3: 1}.get),
            transfer(swa, [6, 2], [1, 4], {0: 3}.get, draft=True),
            transfer(swa, [6, 2], [1, 4], {1: 4}.get, draft=True),
        ]
        planned, jobs, size = self.stage.prepare(loads, 4)
        self.assertEqual((jobs, size), (10, 200))
        self.assertEqual(self.scatter.calls, 0)
        self.assertEqual(self.stage.used, 0)
        submit(planned, 4)
        self.assertEqual((self.scatter.calls, swa.fallback_calls), (1, 0))
        for i, buf in enumerate(swa.buffers):
            expected = torch.full_like(buf, 0xA5)
            expected[[1, 4]] = original[[6, 2], i, 0]
            self.assertTrue(torch.equal(buf, expected))
        replay, jobs, size = self.stage.prepare(loads, 4)
        self.assertEqual((jobs, size), (0, 0))
        submit(replay, 4)
        self.assertEqual((self.scatter.calls, swa.fallback_calls), (1, 5))
        self.assertTrue(all(not buf[1].any() for buf in swa.buffers))

    def test_cross_pool_and_mixed_host_fallback(self):
        c4 = Pool(layers=2)
        state = Pool(layers=1, page_size=2, width=13, state=True)
        cold = Pool(layers=1)
        stage_rows(self.stage, (c4, 1, 15), (state, 1, 83), (cold, 1, 99))
        cold.kv_buffer[3].fill_(53)
        loads = [
            transfer(c4, [1], [2], {1: 0, 3: 1}.get),
            transfer(state, [1], [3], {1: 0}.get),
            transfer(cold, [1, 3], [6, 5]),
        ]
        planned, jobs, size = self.stage.prepare(loads, 4)
        self.assertEqual((jobs, size), (3, 53))
        self.assertIs(planned[2], loads[2])
        submit(planned, 4)
        self.assertEqual(self.scatter.calls, 1)
        self.assertTrue(torch.equal(c4.buffers[1][2], c4.kv_buffer[1, 1, 0]))
        self.assertTrue(torch.equal(state.buffers[0][3], state.kv_buffer[1, 0, 0]))
        self.assertTrue(
            torch.equal(cold.buffers[0][[6, 5]], cold.kv_buffer[[1, 3], 0, 0])
        )
        self.assertEqual(cold.fallback_calls, 1)

    def test_slot_reuse_keeps_queued_snapshot(self):
        pool = Pool(layers=1)
        stage_rows(self.stage, (pool, 3, 1))
        original = pool.kv_buffer[3].flatten().clone()
        old, _, _ = self.stage.prepare([transfer(pool, [3], [0])], 1)
        stage_rows(self.stage, (pool, 3, 50))
        stage_rows(self.stage, (pool, 3, 90))
        self.assertEqual(self.stage.used, 4096)
        new, _, _ = self.stage.prepare([transfer(pool, [3], [7])], 1)
        submit(old, 1)
        submit(new, 1)
        self.assertTrue(torch.equal(pool.buffers[0][0], original))
        self.assertTrue(torch.equal(pool.buffers[0][7], pool.kv_buffer[3].flatten()))

    def test_repeated_source_to_distinct_inference_rows(self):
        with torch.inference_mode():
            pool = Pool(layers=1)
            stage_rows(self.stage, (pool, 3, 27))
        load = transfer(pool, [3, 3], [4, 1])
        load = load._replace(host_indices=load.host_indices.int())
        planned, jobs, size = self.stage.prepare([load], 1)
        self.assertEqual((jobs, size), (2, 40))
        with torch.inference_mode(False):
            submit(planned, 1)
        for row in (4, 1):
            self.assertTrue(torch.equal(pool.buffers[0][row], pool.kv_buffer[3, 0, 0]))
        self.assertEqual(self.stage.used, 0)

    def test_capacity_counts_partial_batches_and_drops_oversize_replacements(self):
        stage = StagedPages(2 * 4096, self.scatter)
        pool = Pool()
        stage_rows(stage, (pool, 1, 1), (pool, 2, 2))
        stage.invalidate(pool, slots(pool, [1]))
        self.assertEqual(stage.used, 8192)
        stage_rows(stage, (pool, 3, 3))
        self.assertEqual(stage.used, 4096)
        self.assertEqual(stage.prepare([transfer(pool, [2], [1])], 2)[1], 0)
        stage_rows(stage, (pool, 3, 4), (pool, 4, 5), (pool, 5, 6))
        self.assertEqual(stage.used, 0)
        self.assertEqual(stage.prepare([transfer(pool, [3], [1])], 2)[1], 0)

    def test_reinserted_tensor_replaces_previous_directory(self):
        pool = Pool(layers=1)
        batch = torch.full((4096,), 73, dtype=torch.uint8)
        self.stage.insert(batch, [(pool, 0, 0), (pool, 1, 20)])
        self.stage.insert(batch, [(pool, 2, 40)])
        self.assertEqual(self.stage.used, batch.nbytes)
        for row in (0, 1):
            self.assertEqual(self.stage.prepare([transfer(pool, [row], [4])], 1)[1], 0)
        planned, jobs, size = self.stage.prepare([transfer(pool, [2], [4])], 1)
        self.assertEqual((jobs, size, self.stage.used), (1, 20, 0))
        submit(planned, 1)
        self.assertTrue((pool.buffers[0][4] == 73).all())

    def test_release_tracks_the_correct_allocator_and_ignores_empty_ranges(self):
        anchor, c4, indexer, c128 = Pool(), Pool(), Pool(), Pool()
        swa, state = Pool(page_size=2), Pool(page_size=2, state=True)
        self.stage.watch(
            group(
                kv=anchor,
                deepseek_v4_c4=c4,
                deepseek_v4_c4_indexer=indexer,
                deepseek_v4_c128=c128,
                swa=swa,
                deepseek_v4_c4_state=state,
            )
        )
        full = (c4, indexer, c128)
        for p in (*full, swa, state):
            stage_rows(self.stage, (p, 1, 5), (p, 4, 71))
        # On a non-overlapping prefix insert SGLang frees a zero-length slice.
        self.assertEqual(anchor.free(slots(anchor, [])), 0)
        self.assertEqual(anchor.free(slots(anchor, [1])), 4)
        for p in full:
            self.assertEqual(self.stage.prepare([transfer(p, [1], [2])], 2)[1], 0)
            self.assertEqual(self.stage.prepare([transfer(p, [4], [2])], 2)[1], 2)
        self.assertEqual(swa.free(slots(swa, [4])), 2)
        for p in (swa, state):
            self.assertEqual(self.stage.prepare([transfer(p, [4], [2])], 2)[1], 0)
            self.assertEqual(self.stage.prepare([transfer(p, [1], [2])], 2)[1], 2)
        self.assertEqual(self.stage.used, 0)

    def test_device_backup_reset_destroy_and_detach(self):
        anchor, c4 = Pool(), Pool()
        original = c4.backup_from_device_all_layer
        self.stage.watch(group(kv=anchor, deepseek_v4_c4=c4))
        stage_rows(self.stage, (c4, 2, 7), (c4, 4, 9))
        self.assertEqual(c4.backup_from_device_all_layer(None, slots(c4, [2])), 4)
        self.assertEqual(self.stage.prepare([transfer(c4, [2], [1])], 2)[1], 0)
        self.assertEqual(self.stage.prepare([transfer(c4, [4], [1])], 2)[1], 2)
        for reset in (anchor.clear, c4.destroy, self.stage.close):
            stage_rows(self.stage, (c4, 1, 55))
            reset()
            self.assertEqual(self.stage.used, 0)
        self.assertEqual(c4.backup_from_device_all_layer, original)
        self.assertEqual(self.stage.hooks, [])

    def test_invalid_or_partial_pages_stay_on_original_path(self):
        pool = Pool()
        stage_rows(self.stage, (pool, 1, 5), (pool, 2, 6))
        good = transfer(pool, [1], [2])
        for t in (
            transfer(pool, [1, 2], [2, 2]),
            transfer(pool, [1], [8]),
            transfer(pool, [1], [0], lambda _: 7),
            good._replace(host_indices=torch.tensor([4, 5, 6, 8])),
            good._replace(host_indices=good.host_indices.float()),
            good._replace(device_indices=torch.arange(3)),
            good._replace(device_indices=torch.arange(1, 5)),
            good._replace(host_indices=torch.empty(4, device="meta")),
        ):
            result, jobs, size = self.stage.prepare([t], 2)
            self.assertEqual((jobs, size), (0, 0))
            self.assertIs(result[0], t)
        pool.layout = "layer_first"
        self.assertIs(self.stage.prepare([good], 2)[0][0], good)
        self.stage.invalidate(pool, torch.tensor([4]))
        self.assertEqual(self.stage.used, 0)

    def test_controller_hook_is_idempotent_and_scoped(self):
        class Controller:
            io_backend = "direct"
            layer_num = 7
            storage_backend = None

            def _l2_load_transfers(self, transfers):
                return transfers

        path = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with patch.dict(
            "sys.modules", {path: SimpleNamespace(HybridCacheController=Controller)}
        ):
            install_controller_hook()
            first = Controller._l2_load_transfers
            install_controller_hook()
            self.assertIs(first, Controller._l2_load_transfers)
        ctl = Controller()
        self.assertEqual(ctl._l2_load_transfers(8), 8)
        ctl.storage_backend = SimpleNamespace(mflashkv_prepare_load=lambda x, n: x + n)
        self.assertEqual(ctl._l2_load_transfers(8), 15)
        ctl.io_backend = "kernel"
        self.assertEqual(ctl._l2_load_transfers(8), 8)


if __name__ == "__main__":
    unittest.main()
