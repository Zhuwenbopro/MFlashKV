"""One-HCU SGLang 0.5.18 C4 swap check. The backing disk is always in memory.

PYTHONPATH=python python -B tests/hisparse/smoke_swap.py --overlay-dir /path/to/generated/srt

Omit --overlay-dir when the generated coordinator is already mounted in SGLang.
No model, distributed process group, SSD controller or target device is needed.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


K, HOT, LAYERS = 512, 1024, 2
SLOTS, ROW, VALUE, SCALE = 64, 37440, 576, 8
WIDTH = HOT + SLOTS
ACTIVE = (2, 0)  # Non-identity batch -> request mapping. Row 1 stays untouched.
BATCH = 3
HISTORY = 2112
SEQ = HISTORY - 5  # Two open DDR tails. The latest item lives in the extra HBM page.
PREFILL_ROW = 1 + BATCH * WIDTH // SLOTS
PAGES = len(ACTIVE) * HISTORY // SLOTS
SEED = 28571


def _coordinator_class(overlay_dir):
    if overlay_dir is None:
        from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    else:
        path = overlay_dir / "managers" / "hisparse_coordinator.py"
        name = "sglang.srt.managers._mf_smoke_hisparse_coordinator"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        HiSparseCoordinator = module.HiSparseCoordinator
    if "_mf_tiered" not in HiSparseCoordinator._run_swap_in_kernel.__code__.co_names:
        raise RuntimeError("missing MFlashKV coordinator overlay")
    return HiSparseCoordinator


def _copy_slots(dst, dst_slots, src, src_slots):
    """Independent native-layout oracle. Never copy padding or neighboring slots."""
    dr, dc = np.divmod(dst_slots, SLOTS)
    sr, sc = np.divmod(src_slots, SLOTS)
    for base, width in ((0, VALUE), (VALUE * SLOTS, SCALE)):
        fields = slice(base, base + width * SLOTS)
        out = dst[:, fields].reshape(len(dst), SLOTS, width)
        inp = src[:, fields].reshape(len(src), SLOTS, width)
        out[dr, dc] = inp[sr, sc]


def _initial_state(rng):
    history = rng.integers(0, 256, (LAYERS, PAGES, ROW), dtype=np.uint8)
    # Keep a guard row before and after the buffers. The prefill area is
    # overwritten after staging, so a read from a stale HBM source fails too.
    expected = np.full((LAYERS, PREFILL_ROW + PAGES + 1, ROW), 0xA5, dtype=np.uint8)
    host_map = np.full((BATCH, HISTORY), -1, dtype=np.int64)
    locs = np.arange(SLOTS, SLOTS + BATCH * WIDTH, dtype=np.int32).reshape(BATCH, WIDTH)
    for r in range(BATCH):
        rng.shuffle(locs[r, :HOT])
    for i, r in enumerate(ACTIVE):
        host_map[r] = i * HISTORY + np.arange(HISTORY)
        for layer in range(LAYERS):
            positions = np.r_[0:HOT, SEQ - 1]
            _copy_slots(expected[layer], locs[r, :HOT + 1], history[layer], host_map[r, positions])
    return history, expected, host_map, locs


def _device_pool(torch, device, data):
    return SimpleNamespace(
        kv_buffer=[torch.from_numpy(layer).to(device) for layer in data],
        page_size=SLOTS, bytes_per_page_padded=ROW, layer_num=LAYERS, device=device,
    )


def _coordinator(torch, cls, device, pool, host, host_map, locs, tiered):
    obj = cls.__new__(cls)
    obj._mf_tiered = tiered
    obj._mf_swap_failed = False
    obj.device, obj.top_k, obj.device_buffer_size = device, K, HOT
    obj.is_dsv4_hisparse, obj.skip_io = True, False
    obj.item_size_bytes, obj.swap_in_block_size = VALUE + SCALE, 256
    obj.mem_pool_device, obj.mem_pool_host = pool, host
    obj.req_to_host_pool = torch.from_numpy(host_map).to(device)
    tags = np.full((LAYERS, BATCH, WIDTH), -1, dtype=np.int32)
    tags[:, :, :HOT] = np.arange(HOT)
    obj.req_device_buffer_tokens = torch.from_numpy(tags).to(device)
    obj.req_device_buffer_token_locs = torch.from_numpy(locs).to(device).repeat(LAYERS, 1, 1)
    obj.lru_slots = torch.arange(HOT, dtype=torch.int16, device=device).repeat(LAYERS, BATCH, 1)
    obj.top_k_device_locs_buffer = torch.full((BATCH, K), -1, dtype=torch.int32, device=device)
    obj.num_real_reqs = torch.tensor([len(ACTIVE)], dtype=torch.int32, device=device)
    obj._init_shared_index_prefetch(None, LAYERS, BATCH)
    if tiered:
        # The kernel does not reset padded plan rows. Replaying one must fail.
        obj._miss_count.fill_(K)
        obj._miss_src.fill_(-1)
        obj._miss_dst.fill_(-1)
    return obj


def _topk_cases():
    yield "short", np.arange(K)
    yield "newest", np.r_[0:K - 1, SEQ - 1]
    yield "mixed", np.r_[0:K - 3, HOT + 6, SEQ - 2, SEQ - 1]
    # HOT+5 shares the block just fetched for HOT+6. HOT+7 needs another.
    neighbor = np.r_[0:K - 5, HOT + np.array([5, 7, 62, 63, 64])]
    yield "neighbor", neighbor
    yield "repeat", neighbor
    for start in (HOT, HOT + K, 0, K, HOT):
        yield f"range-{start}", np.arange(start, start + K)
    rng = np.random.default_rng(SEED + 1)
    for i in range(4):
        yield f"random-{i}", rng.choice(SEQ, size=K, replace=False)


def _check_equal(label, got, want):
    if got.shape != want.shape or got.dtype != want.dtype:
        raise AssertionError(f"{label}: {got.shape}/{got.dtype} vs {want.shape}/{want.dtype}")
    if not np.array_equal(got, want):
        index = np.unravel_index(np.argmax(got != want), got.shape)
        raise AssertionError(f"{label} mismatch at {index}: {got[index]} vs {want[index]}")


def _exercise(torch, device, native, tiered, history, host_map, locs, expected):
    rng = np.random.default_rng(SEED + 2)
    reqs = torch.tensor([*ACTIVE, 1], dtype=torch.int32, device=device)
    checks, mixed = 0, 0
    for name, selected in _topk_cases():
        seq = [HOT - 1, HOT, 0] if name == "short" else [SEQ, SEQ, 0]
        lengths = torch.tensor(seq, dtype=torch.int32, device=device)
        for layer in range(LAYERS):
            label = f"{name}/layer{layer}"
            picks = np.full((BATCH, K), -1, dtype=np.int32)
            for i in range(len(ACTIVE)):
                picks[i] = rng.permutation(selected)
            topk = torch.from_numpy(picks).to(device)
            before = tiered.mem_pool_host.stats()
            a = native._run_swap_in_kernel(reqs, lengths, topk, layer).cpu().numpy()
            b = tiered._run_swap_in_kernel(reqs, lengths, topk, layer).cpu().numpy()
            after = tiered.mem_pool_host.stats()
            hits = after["ddr_hits"] - before["ddr_hits"]
            misses = after["ssd_misses"] - before["ssd_misses"]
            mixed += int(hits > 0 and misses > 0)
            if name in ("short", "newest", "repeat") and (hits or misses):
                raise AssertionError(f"{label}: unexpected host lookup")
            if name == "mixed" and (hits != 2 or misses != 2):
                raise AssertionError(f"{label}: expected 2 tail hits and 2 cold misses, got {hits}/{misses}")
            if name == "neighbor" and (hits != 2 or misses != 8):
                raise AssertionError(f"{label}: partial DDR group lookup returned {hits}/{misses}")
            if hits + misses != int(tiered._miss_count[:len(ACTIVE)].sum().item()):
                raise AssertionError(f"{label}: lookup count differs from active plan")
            _check_equal(label + "/topk", b, a)
            if (a[len(ACTIVE):] != -1).any():
                raise AssertionError(f"{label}: populated padded request")
            for field in ("lru_slots", "req_device_buffer_tokens", "req_device_buffer_token_locs"):
                _check_equal(label + "/" + field, getattr(tiered, field).cpu().numpy(),
                             getattr(native, field).cpu().numpy())
            for i, r in enumerate(ACTIVE):
                if np.unique(a[i]).size != K or not np.isin(a[i], locs[r, :HOT + 1]).all():
                    raise AssertionError(f"{label}: invalid or duplicate destination in request {r}")
                _copy_slots(expected[layer], a[i], history[layer], host_map[r, picks[i]])
            for obj, arm in ((native, "fused"), (tiered, "tiered")):
                _check_equal(label + "/" + arm, obj.mem_pool_device.kv_buffer[layer].cpu().numpy(),
                             expected[layer])
            checks += 1
    if not mixed or not after["read_blocks"] or not after["evictions"]:
        raise AssertionError("no mixed read or no cache pressure")
    if after["fill_calls"] != checks or after["read_blocks"] >= after["ssd_misses"]:
        raise AssertionError("expected one fill per layer and coalesced SSD reads")
    return dict(layer_steps=checks, mixed_steps=mixed, stats=after)


def _run(torch, device, cls):
    from mflashkv.sglang_hisparse import TieredC4HostPool

    history, expected, host_map, locs = _initial_state(np.random.default_rng(SEED))
    pinned = [torch.from_numpy(x).pin_memory() for x in history]
    native = _coordinator(torch, cls, device, _device_pool(torch, device, expected),
                          SimpleNamespace(kv_buffer=pinned), host_map, locs, False)
    pool = _device_pool(torch, device, expected)
    host = TieredC4HostPool(
        config={"backend": "memory", "ddr_rows_per_layer": 5, "max_open_pages": BATCH},
        device_pool=pool, num_host_pages=PAGES, max_requests=BATCH,
    )
    allocated = []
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
        for buf in pool.kv_buffer:
            buf[PREFILL_ROW:PREFILL_ROW + PAGES].fill_(0xA5)
        tiered = _coordinator(torch, cls, device, pool, host, virtual, locs, True)
        result = _exercise(torch, device, native, tiered, history, host_map, locs, expected)
    finally:
        try:
            torch.cuda.synchronize(device)
            for slots in allocated:
                host.free(slots)
        finally:
            host.destroy()
    return result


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
        result = _run(torch, device, _coordinator_class(args.overlay_dir))
    print(json.dumps(dict(ok=True, backend="memory", top_k=K, hot=HOT, layers=LAYERS,
                          requests=len(ACTIVE), padded_batch=BATCH, **result), sort_keys=True))


if __name__ == "__main__":
    main()
