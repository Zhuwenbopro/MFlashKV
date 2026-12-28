"""Test helpers for real SGLang C4 planning and synthetic TopK replay.

All HCU allocations and SGLang JIT calls happen inside explicit test calls.
"""
from functools import lru_cache
from math import ceil
from statistics import median
from time import perf_counter_ns as clock

import numpy as np
import torch


SIZE, BLOCK = 128 << 20, 4096
PAGE, VALUE, SCALE = 64, 576, 8
ITEM = VALUE + SCALE
ROW = ceil(ITEM * PAGE / VALUE) * VALUE  # kvcacheio.cuh, 37440 B
SLOTS = SIZE // ROW * PAGE  # ignore the last partial C4 page
HOT, K = 256, 128
NBUF = (HOT // PAGE + 1) * ROW
DEVICE = "cuda:0"
SEED = 5904
WORDS = np.arange(VALUE // 8 + 1, dtype=np.int64)


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _sync():
    torch.cuda.current_stream(0).synchronize()


def _word_indices(slots):
    # 72 possibly split value words and one separately addressed scale word.
    row, col = np.divmod(slots.astype(np.int64), PAGE)
    base = row * (ROW // 8)
    words = (base + col * (VALUE // 8))[:, None] + WORDS
    words[:, -1] = base + PAGE * (VALUE // 8) + col
    return words


def _mapping(src, dst):
    words = _word_indices(src)
    # A value spans at most two blocks. Its scale may live in a third.
    pages = np.unique(words[:, [0, -2, -1]] // (BLOCK // 8))
    lut = np.empty(SIZE // BLOCK, dtype=np.int64)
    lut[pages] = np.arange(pages.size)
    block, within = np.divmod(words, BLOCK // 8)
    gather = lut[block] * (BLOCK // 8) + within
    indices = np.stack((gather.ravel(), _word_indices(dst).ravel()))
    return pages.tolist(), indices


def _reference(host, src, dst, guard):
    # Independent byte-slice oracle. Check both guard blocks, untouched hot
    # slots, the newest-token page and every padding byte in addition to KV.
    out = np.full(NBUF + 2 * BLOCK, guard, dtype=np.uint8)
    for s, d in zip(src.tolist(), dst.tolist()):
        sr, sc = divmod(s, PAGE)
        dr, dc = divmod(d, PAGE)
        for base, size in ((0, VALUE), (PAGE * VALUE, SCALE)):
            a = sr * ROW + base + sc * size
            b = BLOCK + dr * ROW + base + dc * size
            out[b:b + size] = host[a:a + size]
    return out


def _gpu(a):
    return torch.from_numpy(a).to(DEVICE)


def _setup(host, slots):
    tokens = np.arange(HOT + PAGE, dtype=np.int32)
    tokens[HOT:] = -1
    locs = np.arange(HOT + PAGE, dtype=np.int32)
    locs[:HOT] = (17 * locs[:HOT] + 5) % HOT  # non-contiguous physical slots
    lru = np.arange(HOT, dtype=np.int16)
    plan = dict(
        miss_src=torch.empty((1, K), dtype=torch.int64, device=DEVICE),
        miss_dst=torch.empty((1, K), dtype=torch.int32, device=DEVICE),
        miss_count=torch.empty(1, dtype=torch.int32, device=DEVICE),
        num_real_reqs=torch.ones(1, dtype=torch.int32, device=DEVICE),
    )
    state = dict(
        host_cache=host,
        device_buffer_tokens=_gpu(tokens[None]),
        host_cache_locs=torch.arange(slots, dtype=torch.int64, device=DEVICE)[None],
        device_buffer_locs=_gpu(locs[None]),
        top_k_device_locs=torch.empty((1, K), dtype=torch.int32, device=DEVICE),
        req_pool_indices=torch.zeros(1, dtype=torch.int32, device=DEVICE),
        seq_lens=torch.tensor([slots], dtype=torch.int32, device=DEVICE),
        lru_slots=_gpu(lru[None]),
        item_size_bytes=ITEM, num_top_k=K, hot_buffer_size=HOT,
        page_size=1, block_size=256, skip_io=True, **plan,
    )
    return state, plan, locs, _gpu(tokens[None]), _gpu(lru[None])


def _replay(copy, plan, host, dst):
    copy(**plan, host_cache=host, device_buffer=dst, item_size_bytes=ITEM,
         num_blocks=4, block_size=1024, is_dsv4_layout=True, skip_io=False)


@lru_cache(maxsize=1)
@torch.inference_mode()
def _kernels():
    from sglang.kernels.ops.kvcache.hisparse import (
        copy_cache_planned_mla as copy,
        load_cache_to_device_buffer_dsv4_mla as planner,
    )
    # Compile and exercise both specializations before touching a real store.
    host = torch.empty(8 * ROW, dtype=torch.uint8, pin_memory=True, device="cpu")
    host.numpy()[:] = np.random.default_rng(SEED).integers(
        0, 256, size=host.numel(), dtype=np.uint8)
    state, plan, locs, _, _ = _setup(host, 8 * PAGE)
    cold = np.array([263, 319, 320, 510], dtype=np.int32)
    topk = np.r_[np.arange(K - cold.size, dtype=np.int32), cold]
    buf = torch.full((NBUF + 2 * BLOCK,), 0xA5, dtype=torch.uint8, device=DEVICE)
    dst = buf[BLOCK:-BLOCK]
    planner(**state, top_k_tokens=_gpu(topk[None]), device_buffer=dst)
    expected_dst = locs[K - cold.size:K]
    _require(plan["miss_count"].item() == cold.size
             and np.array_equal(plan["miss_src"][0, :cold.size].cpu().numpy(), cold)
             and np.array_equal(plan["miss_dst"][0, :cold.size].cpu().numpy(), expected_dst),
             "C4 planner preflight failed")
    _replay(copy, plan, host, dst)
    ref = _reference(host.numpy(), cold, expected_dst, 0xA5)
    _require(np.array_equal(buf.cpu().numpy(), ref), "C4 replay preflight failed")
    return planner, copy


def preflight():
    _require(torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0,
             "one visible HCU required")
    planner, copy = _kernels()
    return dict(real_kernel_verified=True, planner=planner.__name__,
                ddr_backend=copy.__name__, layout="dsv4_c4_paged",
                slots_per_row=PAGE, row_bytes=ROW, value_bytes=VALUE,
                scale_bytes=SCALE, item_bytes=ITEM)


def _cold(rng, n, case):
    if case == "clustered":
        start = int(rng.integers(HOT, SLOTS - n))
        ids = np.arange(start, start + n, dtype=np.int32)
        rng.shuffle(ids)
    else:
        # Different C4 rows with at least one full intervening C4 row.
        rows = rng.choice(np.arange(HOT // PAGE, SLOTS // PAGE - 1, 2),
                          n, replace=False)
        ids = (rows * PAGE + rng.integers(PAGE, size=n)).astype(np.int32)
    return ids


def _summary(values, unit=1):
    v = sorted(values)
    return [median(v) / unit, v[ceil(len(v) * .95) - 1] / unit]
