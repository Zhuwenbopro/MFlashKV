"""Compare captured HIP C4 planner + refill against SGLang's eager fused swap.

PYTHONPATH=python MFLASHKV_C4_DEVICE_LIB=/work/libdevice.so \
    python -B tests/hisparse/smoke_device_swap.py --overlay-dir /work/device

Uses one HCU and a mapped in-memory backing store. No SSD access.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import smoke_swap as base
from smoke_swap import ACTIVE, BATCH, HISTORY, HOT, K, LAYERS, PAGES, PREFILL_ROW, SEQ, SLOTS


_STATE = ("lru_slots", "req_device_buffer_tokens", "req_device_buffer_token_locs")


class _Replay:
    """Keep the original smoke's oracle, replacing just its tiered invocation."""

    def __init__(self, torch, device, coordinator):
        self.obj = coordinator
        self.host = coordinator.mem_pool_host
        self.replays = 0
        self.graphs = []
        self.outputs = []
        self.inputs = (
            torch.tensor([*ACTIVE, 1], dtype=torch.int32, device=device),
            torch.zeros(BATCH, dtype=torch.int32, device=device),
            torch.full((BATCH, K), -1, dtype=torch.int32, device=device),
        )
        # A real graph-sized, entirely padded batch warms both JIT and refill
        # without changing the fixture's hot set or host LRU.
        coordinator.num_real_reqs.zero_()
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for layer in range(LAYERS):
                coordinator._run_swap_in_kernel(*self.inputs, layer)
        side.synchronize()
        self.host.check()
        warm = self.host.stats()
        if warm["fill_calls"] != LAYERS or warm["ddr_hits"] or warm["ssd_misses"]:
            raise AssertionError(f"unexpected warm-up activity: {warm}")
        for layer in range(LAYERS):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                output = coordinator._run_swap_in_kernel(*self.inputs, layer)
            if output.data_ptr() != coordinator.top_k_device_locs_buffer.data_ptr():
                raise AssertionError("captured output no longer aliases the coordinator")
            self.graphs.append(graph)
            self.outputs.append(output)
        side.synchronize()
        self.host.check()
        if self.host.stats() != warm:
            raise AssertionError("capture executed a host refill")
        self.pointers = self._pointers()
        # _exercise counts fills from step zero. Exclude only the already
        # verified warm-up and edge cases, preserving the device's raw counters.
        self.fill_offset = 0
        self.mem_pool_host = SimpleNamespace(stats=self._exercise_stats)

    def __getattr__(self, name):
        return getattr(self.obj, name)

    def _pointers(self):
        fields = (*_STATE, "req_to_host_pool", "num_real_reqs", "top_k_device_locs_buffer",
                  "_miss_src", "_miss_dst", "_miss_count")
        tensors = (*self.inputs, *self.outputs, *(getattr(self.obj, f) for f in fields),
                   *self.obj.mem_pool_device.kv_buffer, *self.host.kv_buffer)
        return tuple(t.data_ptr() for t in tensors)

    def _exercise_stats(self):
        stats = self.host.stats()
        stats["fill_calls"] -= self.fill_offset
        return stats

    def _run_swap_in_kernel(self, reqs, lengths, topk, layer):
        if self._pointers() != self.pointers:
            raise AssertionError("a captured tensor moved")
        for dst, src in zip(self.inputs, (reqs, lengths, topk)):
            if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                raise AssertionError("replay input incompatible with the captured plan")
            dst.copy_(src)
        self.graphs[layer].replay()
        self.host.check()
        self.replays += 1
        return self.outputs[layer]

    def close(self):
        for graph in self.graphs:
            graph.reset()


def _edge(torch, device, native, replay, locs, expected, *, empty):
    """First exercise short and long together. Finally ignore every stale row."""
    real = 0 if empty else len(ACTIVE)
    label = "all-padding" if empty else "short-long"
    reqs = torch.tensor([*ACTIVE, 1], dtype=torch.int32, device=device)
    lens = torch.tensor([K - 7, SEQ, 0], dtype=torch.int32, device=device)
    picks = np.full((BATCH, K), -1, dtype=np.int32)
    want = np.full_like(picks, -1)
    if not empty:
        for i, n in enumerate((K - 7, K)):
            picks[i, :n] = np.arange(n)
            want[i, :n] = locs[ACTIVE[i], :n]
    else:
        lens.zero_()
    topk = torch.from_numpy(picks).to(device)
    before = replay.host.stats()
    native.num_real_reqs.fill_(real)
    replay.num_real_reqs.fill_(real)
    for layer in range(LAYERS):
        # Padded planner rows need not be cleared. A consumer which ignores
        # the device-side active count would dereference these invalid slots.
        replay._miss_count.fill_(K)
        replay._miss_src.fill_(-1)
        replay._miss_dst.fill_(-1)
        for obj in (native, replay):
            obj.top_k_device_locs_buffer.fill_(123)
            out = obj._run_swap_in_kernel(reqs, lens, topk, layer)
            base._check_equal(f"{label}/{layer}/topk", out.cpu().numpy(), want)
            for j, buf in enumerate(obj.mem_pool_device.kv_buffer):
                base._check_equal(f"{label}/{layer}/HBM{j}", buf.cpu().numpy(), expected[j])
        for name in _STATE:
            base._check_equal(f"{label}/{layer}/{name}", getattr(replay, name).cpu().numpy(),
                              getattr(native, name).cpu().numpy())
    after = replay.host.stats()
    before["fill_calls"] += LAYERS
    if before != after:
        raise AssertionError(f"{label}: expected {before}, got {after}")


def _run(torch, device, cls):
    from mflashkv.device_c4 import DeviceC4HostPool

    history, expected, host_map, locs = base._initial_state(np.random.default_rng(base.SEED))
    pinned = [torch.from_numpy(layer).pin_memory() for layer in history]
    native = base._coordinator(torch, cls, device, base._device_pool(torch, device, expected),
                               SimpleNamespace(kv_buffer=pinned), host_map, locs, False)
    pool = base._device_pool(torch, device, expected)
    host = DeviceC4HostPool(
        config={"backend": "hcu_memory", "ddr_rows_per_layer": 5, "max_open_pages": BATCH},
        device_pool=pool, num_host_pages=PAGES, max_requests=BATCH,
    )
    allocated = []
    replay = None
    try:
        virtual = np.full_like(host_map, -1)
        for layer, buf in enumerate(pool.kv_buffer):
            buf[PREFILL_ROW:PREFILL_ROW + PAGES].copy_(pinned[layer])
        for i, r in enumerate(ACTIVE):
            slots = host.alloc(HISTORY)
            if slots is None or slots.numel() != HISTORY:
                raise AssertionError("virtual C4 allocation failed")
            allocated.append(slots)
            virtual[r] = slots.numpy()
            start = PREFILL_ROW * SLOTS + i * HISTORY
            src = torch.arange(start, start + SEQ, dtype=torch.int64, device=device)
            host.backup_from_device_all_layer(pool, slots[:SEQ].to(device), src, io_backend="kernel")
        host.check()
        for buf in pool.kv_buffer:
            buf[PREFILL_ROW:PREFILL_ROW + PAGES].fill_(0xA5)
        tiered = base._coordinator(torch, cls, device, pool, host, virtual, locs, True)
        replay = _Replay(torch, device, tiered)
        _edge(torch, device, native, replay, locs, expected, empty=False)
        replay.fill_offset = host.stats()["fill_calls"]
        result = base._exercise(torch, device, native, replay, history, host_map, locs, expected)
        _edge(torch, device, native, replay, locs, expected, empty=True)
        stats = host.stats()
        if (replay.replays != result["layer_steps"] + 2 * LAYERS
                or stats["fill_calls"] != LAYERS + replay.replays):
            raise AssertionError("expected one device refill per warm-up and per replay")
        result.update(stats=stats, graphs=len(replay.graphs), replays=replay.replays,
                      warmup_calls=LAYERS, short_long_steps=LAYERS, all_padding_steps=LAYERS)
        return result
    finally:
        try:
            torch.cuda.synchronize(device)
            if replay is not None:
                replay.close()
            for slots in allocated:
                host.free(slots)
        finally:
            host.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay-dir", type=Path)
    parser.add_argument("--device", type=int, default=0, help="visible HCU index")
    args = parser.parse_args()
    os.environ.setdefault("HIP_ENABLE_WARP_SYNC_BUILTINS", "1")
    import torch

    if not torch.version.hip:
        raise RuntimeError("this smoke requires a HIP build of PyTorch")
    device = torch.device("cuda", args.device)
    with torch.cuda.device(device), torch.inference_mode():
        result = _run(torch, device, base._coordinator_class(args.overlay_dir))
    print(json.dumps(dict(ok=True, backend="hcu_memory", top_k=K, hot=HOT, layers=LAYERS,
                          requests=len(ACTIVE), padded_batch=BATCH, **result), sort_keys=True))


if __name__ == "__main__":
    main()
