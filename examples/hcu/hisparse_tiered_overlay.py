"""Build read-only bind mounts for the tested HCU SGLang 0.5.18 image.

Pass the original sglang/srt directory and a new output directory. Mount each
generated file over its counterpart under srt. The hooks are opt-in via the
mflashkv object in --hisparse-config and require the mflashkv Python package.
"""
import argparse
import hashlib
from pathlib import Path
from textwrap import indent


RUNNER = "model_executor/model_runner.py"
COORDINATOR = "managers/hisparse_coordinator.py"
SCHEDULER = "managers/scheduler.py"
PROCESSOR = "managers/scheduler_components/batch_result_processor.py"

# Lock the four integration points and the separate C4 page ownership contract.
# Hash decoded UTF-8 with normalized line endings so local copies also work.
SOURCES = {
    RUNNER: "bf705786dc0d1ea708f46c24b1cd41e4b59f4ec8a9a95cd421bedde3d00da8b4",
    COORDINATOR: "55f7fcc2d8245de4e7683382096eabda13862ebadcc225173f9d14dd41974dd5",
    SCHEDULER: "385de9408d0e49a17ff37195c687b030273e382a977d220e7f761dce56cfa0b6",
    PROCESSOR: "b98ed6724387650aec3f4cdd0080a3cd28ca456f30ca4f4e1ea42a6adf6719c6",
    "mem_cache/allocator/hisparse.py": "ec75a199e4da40fc03bfb59f28bc0a1c5bd41b036e2e1cb54b81b1a0f9944fc0",
    "mem_cache/common.py": "c94ae260d2f75002a7e9bbce7b0a2b7c83b8446525b0192bf5b2528449ad7ae9",
    "mem_cache/chunk_cache.py": "4819830a78b66d94427e235d20883561cb2a965764407184452eeef56f38b549",
}


def replace(src, before, after):
    if src.count(before) != 1:
        raise RuntimeError(f"incompatible SGLang source around {before!r}")
    return src.replace(before, after)


def runner(src):
    anchor = "        hisparse_cfg = parse_hisparse_config(self.server_args)\n"
    src = replace(src, anchor, anchor + '''        mflashkv_config = hisparse_cfg.sparse_extra_config.get("mflashkv")
        if mflashkv_config is not None:
            from sglang.srt.runtime_context import get_disagg

            if not isinstance(mflashkv_config, dict):
                raise ValueError("hisparse_config.mflashkv must be a JSON object")
            if not self.is_generation or self.is_draft_worker or self.spec_algorithm.is_speculative():
                raise ValueError("MFlashKV HiSparse requires generation without speculation")
            if get_disagg().disaggregation_mode != "null" or self.ps.pp_size != 1:
                raise ValueError("MFlashKV HiSparse requires colocated prefill/decode and PP=1")
            if not cuda_graph_fully_disabled():
                raise ValueError("MFlashKV HiSparse requires --disable-decode-cuda-graph "
                                 "and --disable-prefill-cuda-graph")
            if get_schedule().enable_mixed_chunk or self.server_args.enable_cp_cache_layer_split:
                raise ValueError("MFlashKV HiSparse does not support mixed chunks or CP layer split")
            if not get_memory().disable_radix_cache or get_memory().enable_hierarchical_cache:
                raise ValueError("MFlashKV HiSparse requires --disable-radix-cache without HiCache")
''')
    anchor = "            swap_in_block_size=hisparse_cfg.swap_in_block_size,\n"
    return replace(src, anchor, anchor + "            mflashkv_config=mflashkv_config,\n")


def coordinator(src):
    anchor = "        shared_index_layers: Optional[List[bool]] = None,\n"
    src = replace(src, anchor, anchor + "        mflashkv_config=None,\n")
    anchor = "        if self.is_dsv4_hisparse:\n            self.mem_pool_device = self.token_to_kv_pool_allocator.hisparse_kvcache\n"
    src = replace(src, anchor, '''        self._mf_tiered = mflashkv_config is not None
        self._mf_swap_failed = False
        if self._mf_tiered:
            if not self.is_dsv4_hisparse or not _is_hip:
                raise ValueError("MFlashKV HiSparse requires DeepSeek V4 C4 on HIP")
            if self.skip_io or any(shared_index_layers or ()):
                raise ValueError("MFlashKV HiSparse disallows debug skip_io and shared-index prefetch")
            if not 0 < top_k <= device_buffer_size <= 32768:
                raise ValueError("invalid HiSparse top-k or int16 hot-slot count")
''' + anchor)
    start = src.index("            self.mem_pool_host = DeepSeekV4PagedHostPool(")
    native = src[start:src.index("            self.item_size_bytes = (", start)]
    src = replace(src, native, '''            if self._mf_tiered:
                from mflashkv.sglang_hisparse import TieredC4HostPool

                if device_buffer_size % page_size:
                    raise ValueError("C4 device buffer size must be a whole number of pages")
                self.mem_pool_host = TieredC4HostPool(
                    config=mflashkv_config,
                    device_pool=self.mem_pool_device,
                    num_host_pages=num_host_pages,
                    max_requests=self.req_to_token_pool.req_to_token.shape[0],
                )
            else:
''' + indent(native, "    "))
    # Reuse the exact dtypes and strides of the shared-index planner. The two
    # consumers are mutually exclusive and one workspace suffices in eager mode.
    start = src.index("        self._miss_src = torch.zeros(")
    allocation = src[start:src.index("        logger.info(", start)]
    anchor = "        if not self.enable_prefetch:\n            return\n"
    src = replace(src, anchor, "        if self._mf_tiered:\n" + indent(allocation, "    ") + anchor)
    anchor = "        top_k_indices = self.top_k_device_locs_buffer[:num_reqs]\n"
    src = replace(src, anchor, anchor + '''
        if self._mf_tiered:
            if self._mf_swap_failed:
                raise RuntimeError("C4 refill failed previously. Restart the worker before reuse.")
            # The planner publishes slot labels and LRU before IO. Leave the
            # worker unusable if either planning or synchronous refill raises.
            self._mf_swap_failed = True
            record_plan = True
''')
    src = replace(src, '''            skip_io=self.skip_io,
            **plan,
        )
        return top_k_indices
''', '''            skip_io=self._mf_tiered or self.skip_io,
            **plan,
        )
        if self._mf_tiered:
            self.mem_pool_host.fill_misses(
                layer_id=layer_id,
                device_buffer=self.mem_pool_device.kv_buffer[layer_id],
                num_real_reqs=self.num_real_reqs,
                **plan,
            )
            self._mf_swap_failed = False
        return top_k_indices
''')
    anchor = "    def abort_staging_request(self, req: Req) -> None:\n"
    return replace(src, anchor, '''    def _mf_release_unstaged_prefill(self, req: Req) -> None:
        # Before staging, physical C4 pages still belong to the prefill
        # mapping. ChunkCache releases only the logical and SWA pages.
        if req.req_pool_idx is None:
            return
        if req.hisparse_staging or self.req_device_buffer_size[req.req_pool_idx]:
            raise RuntimeError("C4 prefill ownership already transferred")
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        self.token_to_kv_pool_allocator.free_hisparse(
            self.req_to_token_pool.req_to_token[
                req.req_pool_idx, req.cache_protected_len : req.kv_committed_len
            ]
        )

''' + anchor)


def scheduler(src):
    anchor = "        inflight_reqs = {r for b in inflight_batches if b is not None for r in b.reqs}\n"
    src = replace(src, anchor, anchor + '''        if getattr(self.hisparse_coordinator, "_mf_tiered", False):
            # Use the ordinary to_finish path once the staging event is ready.
            inflight_reqs.update(act.req for act in self.hisparse_coordinator.ack_staging_queue)
''')
    anchor = "        if req.rid not in self._external_kv_cleanup_rids:\n            release_kv_cache(req, self.tree_cache, is_insert=False)\n"
    return replace(src, anchor, '''        if req.rid not in self._external_kv_cleanup_rids:
            if getattr(self.hisparse_coordinator, "_mf_tiered", False):
                self.hisparse_coordinator._mf_release_unstaged_prefill(req)
            release_kv_cache(req, self.tree_cache, is_insert=False)
''')


def processor(src):
    anchor = "                        self._maybe_collect_indexer_topk(req)\n                        release_kv_cache(req, self.tree_cache)\n"
    return replace(src, anchor, '''                        self._maybe_collect_indexer_topk(req)
                        if getattr(self.hisparse_coordinator, "_mf_tiered", False):
                            self.hisparse_coordinator._mf_release_unstaged_prefill(req)
                        release_kv_cache(req, self.tree_cache)
''')


def build(src, output):
    src, output = Path(src).resolve(), Path(output).resolve()
    if output == src or src in output.parents:
        raise ValueError("select an output directory outside srt")
    hooks = {RUNNER: runner, COORDINATOR: coordinator, SCHEDULER: scheduler, PROCESSOR: processor}
    changes = {}
    for name, expected in SOURCES.items():
        text = (src / name).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != expected:
            raise RuntimeError(f"incompatible SGLang source: {name}")
        if name in hooks:
            changes[name] = hooks[name](text)
            compile(changes[name], name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, text in changes.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.src, args.output)
