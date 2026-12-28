"""Exercise the actual SGLang C4 allocator, coordinator and stream lifecycle on one HCU.

Only request metadata, prefill bytes, logical allocator and the SSD are synthetic.
No model weights or storage devices are opened.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import numpy as np

from smoke_swap import _coordinator_class


def run(torch, cls):
    from sglang.srt.mem_cache.allocator.hisparse import DeepSeekV4HiSparseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        DeepSeekV4TokenToKVPool, HiSparseC4DevicePool,
    )
    from mflashkv.sglang_hisparse import _views

    device = "cuda:0"
    layers, prompt, context = 2, 8192, 8448
    n = prompt // 4
    c4 = HiSparseC4DevicePool(3072, 64, torch.float8_e4m3fn, 448, 64, layers, device, False)
    kv = DeepSeekV4TokenToKVPool.__new__(DeepSeekV4TokenToKVPool)
    kv.c4_kv_pool = c4
    kv.c4_logical_size = context // 4
    logical = NS(_kvcache=kv, size_full=context, page_size=256,
                 need_sort=False, clear=lambda: None)
    allocator = DeepSeekV4HiSparseTokenToKVPoolAllocator(logical)
    full = torch.arange(256, context+256, dtype=torch.int64, device=device)
    table = NS(req_to_token=full.unsqueeze(0), max_context_len=context)
    co = cls(table, allocator, top_k=512, device_buffer_size=1024, device=device,
             tp_group=torch.distributed.group.WORLD, swap_in_block_size=256,
             mflashkv_config={"backend": "memory", "ddr_rows_per_layer": 4})
    host = co.mem_pool_host
    initial = allocator.hisparse_attn_allocator.available_size()
    rng = np.random.default_rng(33)
    req_cpu = torch.tensor([0], dtype=torch.int64)
    r = req_cpu.to(device)
    co.num_real_reqs.fill_(1)

    def stage(*, unstaged=False):
        req = NS(req_pool_idx=0, extend_range=NS(end=prompt), kv=NS(kv_allocated_len=prompt),
                 kv_committed_len=prompt, hisparse_staging=False, cache_protected_len=0)
        phys = allocator.hisparse_attn_allocator.alloc(n)
        compressed = c4.translate_loc_from_full_to_compressed(full[:prompt])
        allocator.full_to_hisparse_device_index_mapping[compressed] = phys
        if unstaged:
            return req, None
        data = rng.integers(256, size=(layers, n+1, 584), dtype=np.uint8)
        for i, buf in enumerate(c4.kv_buffer):
            val, scale = _views(buf)
            raw = torch.from_numpy(data[i, :n]).to(device)
            val[phys // 64, phys % 64] = raw[:, :576]
            scale[phys // 64, phys % 64] = raw[:, 576:]
        co.admit_request_into_staging(req)
        co.write_staging_stream.synchronize()
        return req, data

    def released():
        assert host.available_size() == host.size and not co.has_ongoing_staging()
        assert allocator.hisparse_attn_allocator.available_size() == initial
        assert not host.stats()["open_pages"] and not host.stats()["cached_rows"]

    try:
        req, _ = stage(unstaged=True)
        co._mf_release_unstaged_prefill(req)
        released()
        req, _ = stage()
        co.abort_staging_request(req)
        released()
        for attempt in range(2):
            req, data = stage()
            assert co.collect_ready_reqs() == [req]
            for step in range(1, 6):
                length = prompt + step
                req.kv.kv_allocated_len = length
                lens = torch.tensor([length], dtype=torch.int64)
                co.map_last_loc_to_buffer(lens.to(device), full[length-1:length], r, lens, req_cpu)
                co.wait_for_pending_backup()
                if step == 4:
                    loc = co.req_to_device_buffer[0, 1024]
                    for i, buf in enumerate(c4.kv_buffer):
                        val, scale = _views(buf)
                        raw = torch.from_numpy(data[i, n]).to(device)
                        val[loc // 64, loc % 64] = raw[:576]
                        scale[loc // 64, loc % 64] = raw[576:]
            torch.cuda.synchronize()
            extra = int(co.req_to_host_pool[0, n].item())
            for i, buf in enumerate(c4.kv_buffer):
                np.testing.assert_array_equal(host._pool.read(i, [extra])[0], data[i, n])
                picks = np.r_[1024:1535, n]
                idx = co.swap_in_selected_pages(r, torch.tensor([n+1], dtype=torch.int32, device=device),
                                                torch.tensor(picks[None], dtype=torch.int32, device=device), i)
                val, scale = _views(buf)
                ids = idx[0].long()
                actual = torch.cat((val[ids // 64, ids % 64], scale[ids // 64, ids % 64]), dim=1)
                np.testing.assert_array_equal(actual.cpu().numpy(), data[i, picks])
            if attempt:
                co.request_finished(req)
            else:
                co.retract_req(req)
            released()
        return dict(ok=True, actions=["early_prefill", "abort_staging", "retract", "finish"],
                    free_hbm_slots=initial, stats=host.stats())
    finally:
        co.destroy()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--overlay-dir", type=Path)
    args = cli.parse_args()
    os.environ.setdefault("HIP_ENABLE_WARP_SYNC_BUILTINS", "1")
    import torch

    if not torch.version.hip:
        raise RuntimeError("requires an HCU")
    with TemporaryDirectory() as temp, torch.cuda.device(0), torch.inference_mode():
        cls = _coordinator_class(args.overlay_dir)
        torch.distributed.init_process_group("gloo", rank=0, world_size=1,
                                             init_method=(Path(temp) / "group").as_uri())
        try:
            print(json.dumps(run(torch, cls), sort_keys=True))
        finally:
            torch.distributed.destroy_process_group()
