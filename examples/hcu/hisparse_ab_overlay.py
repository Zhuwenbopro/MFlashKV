"""Build the paired native / MemorySSD overlay for the locked 0.5.18 SRT.

Run hisparse_ab_overlay.py <srt> <new-directory> and bind the same four files
as hisparse_tiered_overlay.py. Set MFLASHKV_AB_TRACE_DIR to a writable mount.
Each worker creates hisparse-{native|memory}-rank<R>-pid<P>.jsonl. Use explicit
/generate rid values to select measured traffic and exclude warmup. For timing
send a separate, non-overlapping wave of requests with rid starting "bench-".
For a separate "verify-" wave on MemorySSD add examples/hcu to PYTHONPATH.
This compares refill bytes with the original device data in an independent copy.
Unset the environment variable to disable instrumentation for the whole run.
Pass --native-torch-pin on HCU when registered CPU addresses require translation.
The native kernels consume host tensor addresses directly, including in swap-in.

A layer row is one real decode invocation for one C4 layer and admission. Step
is 1-based per admission and layer, including any overlapped final forward.
Count nonnegative returned TopK locations, including the newest slot. HBM hits
are valid_topk - miss_count. Native always fills misses from DDR. MemorySSD
reports DDR hits, SSD token misses and coalesced 4 KiB reads separately.
"""
import argparse
import importlib.util
from pathlib import Path
import tempfile


_spec = importlib.util.spec_from_file_location(
    "_tiered_overlay", Path(__file__).with_name("hisparse_tiered_overlay.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
replace = base.replace


TRACE_SOURCE = r'''
import json as _ab_json
import os as _ab_os
from bisect import bisect_right as _ab_bisect
from itertools import accumulate as _ab_accumulate
from pathlib import Path as _ABPath


class _ABTrace:
    """Single scheduler thread. Snapshot reusable kernel outputs on its decode stream."""

    def __init__(self, directory, tp_rank, dp_rank, host, tiered, top_k, hot_size):
        rank = torch.distributed.get_rank()
        backend = "memory" if tiered else "native"
        pid = _ab_os.getpid()
        self.base = dict(rank=rank, tp_rank=tp_rank, dp_rank=dp_rank, pid=pid,
                         backend=backend, top_k=top_k, hot_size=hot_size)
        self.path = _ABPath(directory) / f"hisparse-{backend}-rank{rank}-pid{pid}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()
        self.host = host
        self.active = {}
        self.admission = 0
        self.pending = []
        self.rows = 0
        self.events = []
        self.verifier = None

    def begin_verify(self, req):
        if self.base["backend"] != "memory" or not str(req.rid).startswith("verify-"):
            return
        if self.verifier is None:
            from hisparse_ab_verify import C4ABVerifier
            self.verifier = C4ABVerifier()
        self.verifier.begin(req.rid)

    def start(self, req):
        rid = str(req.rid)
        if rid.startswith("bench-"):
            return
        slot = int(req.req_pool_idx)
        if slot in self.active:
            raise RuntimeError("HiSparse trace admission reused an active slot")
        self.admission += 1
        meta = dict(self.base, rid=rid, slot=slot, admission=self.admission,
                    prompt_tokens=len(req.origin_input_ids))
        self.active[slot] = (meta, {})
        self.events.append(dict(meta, event="start"))

    def finish(self, req):
        slot = int(req.req_pool_idx)
        if slot in self.active:
            self.flush()
            meta, steps = self.active.pop(slot)
            self.events.append(dict(meta, event="end", output_tokens=len(req.output_ids),
                                    steps=max(steps.values(), default=0)))
            if self.verifier is not None:
                summary = self.verifier.end(req.rid)
                if summary is not None:
                    self.events.append(dict(meta, event="verify", summary=summary))
                    self.verifier = None
            self._write()

    def fill(self, **kwargs):
        # Preserve the pool's joint read, recency and coalescing. For B>1
        # observe the flat positions already grouped by _fetch. Convert back
        # to request offsets only at flush, without another GPU -> CPU copy.
        before = self.host.stats()
        groups = []
        if len(kwargs["miss_count"]) > 1:
            pool = self.host._pool
            fetch = pool._fetch

            def observe(layer, missing, out, bypass):
                for entries in missing.values():
                    groups.append((entries[0][0], entries[-1][0], len(entries)))
                return fetch(layer, missing, out, bypass)

            pool._fetch = observe
            try:
                self.host.fill_misses(**kwargs)
            finally:
                del pool._fetch
        else:
            self.host.fill_misses(**kwargs)
        if self.verifier is not None:
            self.verifier.check(**kwargs)
        after = self.host.stats()
        delta = tuple(after[k] - before[k] for k in ("ddr_hits", "ssd_misses", "read_blocks"))
        return delta, groups

    @staticmethod
    def _io_rows(counts, io):
        if io is None:
            return [(n, 0, 0) for n in counts]
        (ddr, ssd, reads), groups = io
        if ddr + ssd != sum(counts):
            raise RuntimeError("C4 miss plan disagrees with host counters")
        if len(counts) == 1:
            return [(ddr, ssd, reads)]
        stops = list(_ab_accumulate(counts))
        rows = [[n, 0, 0] for n in counts]
        for first, last, n in groups:
            i = _ab_bisect(stops, first)
            if i >= len(rows) or last >= stops[i]:
                raise RuntimeError("C4 block shared between requests")
            rows[i][0] -= n
            rows[i][1] += n
            rows[i][2] += 1
        if len(groups) != reads or sum(r[1] for r in rows) != ssd:
            raise RuntimeError("C4 grouped reads disagree with host counters")
        return rows

    def record(self, layer, slots, lengths, locs, counts, real, io):
        # Stack on device before the next layer reuses locs, counts or real.
        # A short row can contain -1, newest is a valid HBM hit, and the
        # padded row's miss_count is undefined. Do not read scalars here.
        valid = (locs >= 0).sum(1)
        data = torch.stack((slots.reshape(-1), lengths.reshape(-1), valid,
                            counts, real.reshape(1).expand_as(counts)), dim=1)
        self.pending.append((layer, data, io))
        self.rows += len(counts)
        if self.rows >= 65536 or len(self.pending) >= 4096:
            self.flush()

    def flush(self):
        if self.pending:
            packed = torch.cat([x[1] for x in self.pending], dim=0).cpu().tolist()
            pos = 0
            for layer, data, io in self.pending:
                batch = packed[pos:pos + len(data)]
                pos += len(data)
                real = batch[0][4] if batch else 0
                if not 0 <= real <= len(batch):
                    raise RuntimeError("invalid HiSparse batch size")
                batch = batch[:real]
                ios = self._io_rows([r[3] for r in batch], io)
                for (slot, length, valid, misses, _), (ddr, ssd, reads) in zip(batch, ios):
                    if slot not in self.active:
                        continue
                    if not 0 <= misses <= valid or not 0 <= ddr <= misses:
                        raise RuntimeError("invalid C4 miss count")
                    meta, steps = self.active[slot]
                    steps[layer] = steps.get(layer, 0) + 1
                    self.events.append(dict(
                        meta, event="layer", layer_id=layer, step=steps[layer],
                        c4_len=length, valid_topk=valid, hbm_hits=valid - misses,
                        miss_count=misses, ddr_hits=ddr, ssd_misses=ssd, read_blocks=reads,
                    ))
            self.pending.clear()
            self.rows = 0
        self._write()

    def _write(self):
        if self.events:
            with self.path.open("a", encoding="utf-8") as f:
                for event in self.events:
                    f.write(_ab_json.dumps(event, separators=(",", ":")) + "\n")
            self.events.clear()

'''


def runner(src):
    anchor = """        if mflashkv_config is not None:
            from sglang.srt.runtime_context import get_disagg

            if not isinstance(mflashkv_config, dict):
"""
    src = replace(src, anchor, """        import os
        ab_dir = os.environ.get("MFLASHKV_AB_TRACE_DIR")
        if mflashkv_config is not None or ab_dir:
            from sglang.srt.runtime_context import get_disagg

            if mflashkv_config is not None and not isinstance(mflashkv_config, dict):
""")
    anchor = "            mflashkv_config=mflashkv_config,\n"
    return replace(src, anchor, anchor + """            ab_trace=(ab_dir, self.ps.tp_rank, self.ps.dp_rank) if ab_dir else None,
""")


NATIVE_PIN_SOURCE = r'''
def _ab_native_c4(**kwargs):
    """Build only the native C4 pool with the SRT PyTorch pinned allocator.

    The pinned image indexes the CPU tensor directly in both native C4 paths.
    Check address identity at initialization before any kernel can use it.
    """
    from sglang.srt.mem_cache.pool_host import common
    device = kwargs["device_buffers"][0].device
    if not _is_hip:
        raise RuntimeError("native torch pin fallback requires HIP")
    if torch.distributed.get_rank() == 0:
        # Inspect the original registration mode without dereferencing a CPU
        # pointer from an accelerator. The probe is released before pool init.
        probe = torch.empty((512, 37440), device="cpu", dtype=torch.uint8)
        common._cuda_host_register(probe)
        try:
            logger.info("C4 native registered address matches HCU alias: %s",
                        common.kernel_accessible_host_ptr(probe) == probe.data_ptr())
        finally:
            common._cuda_host_unregister(probe)
    # This worker initializes its pools sequentially. Restore the dispatch
    # table even if allocation fails. Other pools keep the image's allocator.
    table = common.ALLOC_MEMORY_FUNCS
    old = table.get(device)
    table[device] = common.alloc_with_pin_memory
    try:
        pool = DeepSeekV4PagedHostPool(**kwargs)
    finally:
        if old is None:
            table.pop(device, None)
        else:
            table[device] = old
    # HostKVCache.destroy uses this flag for explicit cudaHostUnregister.
    # Here the torch allocator owns registration and frees its own tensors.
    pool.pin_memory = False
    valid = sum(buf.is_pinned() and common.kernel_accessible_host_ptr(buf) == buf.data_ptr()
                for buf in pool.kv_buffer)
    logger.info("C4 native torch pinned rows with matching HCU address: %d/%d",
                valid, len(pool.kv_buffer))
    if valid != len(pool.kv_buffer):
        raise RuntimeError("native C4 requires device-accessible host addresses")
    return pool

'''


def coordinator(src, native_torch_pin=False):
    anchor = "class HiSparseCoordinator:\n"
    if native_torch_pin:
        src = replace(src, anchor, NATIVE_PIN_SOURCE + anchor)
        src = replace(src, "                self.mem_pool_host = DeepSeekV4PagedHostPool(",
                      "                self.mem_pool_host = _ab_native_c4(")
    src = replace(src, anchor, TRACE_SOURCE + anchor + "    _mf_ab = None\n\n")
    anchor = "        mflashkv_config=None,\n"
    src = replace(src, anchor, anchor + "        ab_trace=None,\n")
    src = replace(src, "        if self._mf_tiered:\n            if not self.is_dsv4_hisparse",
                  "        if self._mf_tiered or ab_trace:\n            if not self.is_dsv4_hisparse")
    anchor = "        self._init_shared_index_prefetch(\n"
    src = replace(src, anchor, """        if ab_trace:
            self._mf_ab = _ABTrace(*ab_trace, self.mem_pool_host, self._mf_tiered,
                                   self.top_k, self.device_buffer_size)

""" + anchor)
    src = replace(src, "        if self._mf_tiered:\n            self._miss_src = torch.zeros(",
                  "        if self._mf_tiered or self._mf_ab is not None:\n            self._miss_src = torch.zeros(")
    anchor = "    def admit_request_into_staging(self, req: Req) -> None:\n"
    src = replace(src, anchor, anchor + """        if self._mf_ab is not None:
            self._mf_ab.begin_verify(req)
""")
    for host, device in (("host_indices", "device_indices"), ("host_locs", "device_locs")):
        anchor = ("            self.mem_pool_host.backup_from_device_all_layer(\n"
                  "                self.mem_pool_device,\n"
                  f"                {host},\n                {device},\n")
        src = replace(src, anchor, f"""            if self._mf_ab is not None and self._mf_ab.verifier is not None:
                self._mf_ab.verifier.capture(self.mem_pool_device, {host}, {device})
""" + anchor)
    anchor = "        self.ack_staging_queue.append(HiSparseAct(start_event, finish_event, req))\n"
    src = replace(src, anchor, anchor + """        if self._mf_ab is not None:
            self._mf_ab.start(req)
""")
    anchor = "        req.hisparse_staging = False\n\n    def retract_req("
    src = replace(src, anchor, """        if self._mf_ab is not None:
            self.flush_ab_trace()
            self._mf_ab.finish(req)
""" + anchor)
    anchor = "        # Use kv_allocated_len (not seqlen): under speculative decoding the\n"
    src = replace(src, anchor, """        if self._mf_ab is not None:
            self._mf_ab.finish(req)

""" + anchor)
    anchor = "    def destroy(self) -> None:\n"
    src = replace(src, anchor, """    def flush_ab_trace(self):
        if self._mf_ab is not None:
            if self.decode_producer_stream is not None:
                device_module.current_stream().wait_stream(self.decode_producer_stream)
            self._mf_ab.flush()

""" + anchor + "        self.flush_ab_trace()\n")
    anchor = "        swap_in_fn = (\n"
    src = replace(src, anchor, """        trace = self._mf_ab
        if trace is not None:
            if trace.active:
                record_plan = True
            else:
                trace = None

""" + anchor)
    src = replace(src, "            self.mem_pool_host.fill_misses(\n", """            fill = self.mem_pool_host.fill_misses if trace is None else trace.fill
            io = fill(
""")
    anchor = "            self._mf_swap_failed = False\n        return top_k_indices\n"
    return replace(src, anchor, """            self._mf_swap_failed = False
        if trace is not None:
            trace.record(layer_id, req_pool_indices, compressed_seq_lens, top_k_indices,
                         plan["miss_count"], self.num_real_reqs, io if self._mf_tiered else None)
        return top_k_indices
""")


def build(src, output, native_torch_pin=False):
    src, output = Path(src).resolve(), Path(output).resolve()
    if output == src or src in output.parents:
        raise ValueError("select an output directory outside srt")
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp) / "paired"
        base.build(src, tmp)
        changes = {}
        for name in (base.RUNNER, base.COORDINATOR, base.SCHEDULER, base.PROCESSOR):
            text = (tmp / name).read_text(encoding="utf-8")
            if name == base.RUNNER:
                text = runner(text)
            if name == base.COORDINATOR:
                text = coordinator(text, native_torch_pin)
            compile(text, name, "exec")
            changes[name] = text
    output.mkdir(parents=True, exist_ok=False)
    for name, text in changes.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--native-torch-pin", action="store_true")
    args = cli.parse_args()
    build(args.src, args.output, args.native_torch_pin)
