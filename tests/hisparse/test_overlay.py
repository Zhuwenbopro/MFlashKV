"""Run the generated hooks against the original SGLang sources without HIP.

Set MFLASHKV_SGLANG_SRT to the unmodified srt directory outside the lab tree.
"""
import ast
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch


ROOT = Path(__file__).resolve().parents[2]
SRT = Path(os.environ.get(
    "MFLASHKV_SGLANG_SRT",
    ROOT.parent.parent / "outputs/hcu-clone/hisparse-plan/sglang/srt",
))
SPEC = importlib.util.spec_from_file_location(
    "tiered_overlay", ROOT / "examples/hcu/hisparse_tiered_overlay.py"
)
overlay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(overlay)


def load_methods(source, class_name, *names):
    """Compile the actual methods, substituting only runtime dependencies."""
    cls = next(n for n in ast.parse(source).body
               if isinstance(n, ast.ClassDef) and n.name == class_name)
    funcs = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in funcs} != set(names):
        raise AssertionError(f"missing method in {class_name}")
    return compile("from __future__ import annotations\n" +
                   ast.unparse(ast.Module(body=funcs, type_ignores=[])), class_name, "exec")


class Generation(unittest.TestCase):
    def test_bad_version_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "srt"
            output = Path(tmp) / "out"
            runner = src / overlay.RUNNER
            runner.parent.mkdir(parents=True)
            runner.write_text("unexpected = True\n", encoding="utf8")
            with self.assertRaisesRegex(RuntimeError, "model_runner.py"):
                overlay.build(src, output)
            self.assertFalse(output.exists())
            with self.assertRaises(ValueError):
                overlay.build(src, src / "nested")


@unittest.skipUnless(SRT.is_dir(), "set MFLASHKV_SGLANG_SRT to the original image srt")
class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            before = {p: (SRT / p).read_bytes() for p in overlay.SOURCES}
            overlay.build(SRT, dest)
            cls.files = {p.relative_to(dest).as_posix(): p.read_text(encoding="utf8")
                         for p in dest.rglob("*.py")}
            if any((SRT / p).read_bytes() != data for p, data in before.items()):
                raise AssertionError("generator changed input files")
        cls.coordinator = load_methods(
            cls.files[overlay.COORDINATOR], "HiSparseCoordinator", "__init__",
            "_run_swap_in_kernel", "_init_shared_index_prefetch", "swap_in_selected_pages",
            "_mf_release_unstaged_prefill",
        )
        cls.runner = load_methods(cls.files[overlay.RUNNER], "ModelRunner",
                                  "maybe_init_hisparse_coordinator")
        cls.abort = load_methods(cls.files[overlay.SCHEDULER], "Scheduler",
                                 "abort_request", "process_pending_chunked_abort")
        cls.prefill = load_methods(cls.files[overlay.PROCESSOR], "SchedulerBatchResultProcessor",
                                   "process_batch_result_prefill")

    def setUp(self):
        self.alloc = type("V4Allocator", (), {})()
        self.dev = NS(page_size=64, layer_num=2, kv_buffer=["gpu0", "gpu1"],
                      kv_cache_total_dim=584, store_dtype=NS(itemsize=1),
                      bytes_per_page_padded=37440)
        self.alloc.hisparse_kvcache = self.dev
        self.alloc.size_full = 8192
        self.alloc.compress_ratio = 4
        self.requests = NS(req_to_token=MagicMock(shape=(5, 8192)), max_context_len=8192)
        self.native = Mock(return_value=NS(kv_buffer=["native0", "native1"]))
        self.host = NS(kv_buffer=["ddr0", "ddr1"], fill_misses=Mock())
        self.tiered = Mock(return_value=self.host)
        self.kernel = Mock()
        self.torch = MagicMock()
        self.torch.zeros.side_effect = lambda shape, **kw: MagicMock(shape=shape, **kw)
        self.env = dict(torch=self.torch, _is_hip=True, device_module=MagicMock(),
                        _build_prefetch_groups=lambda layers: ({}, [0] * len(layers)),
                        envs=MagicMock(), DeepSeekV4HiSparseTokenToKVPoolAllocator=type(self.alloc),
                        DeepSeekV4PagedHostPool=self.native,
                        load_cache_to_device_buffer_dsv4_mla=self.kernel)
        self.env["envs"].SGLANG_DEBUG_HISPARSE_SKIP_IO.get.return_value = False
        exec(self.coordinator, self.env)
        self.cls = type("Coordinator", (), {k: v for k, v in self.env.items()
                        if k in self.coordinator.co_names and callable(v)})

    def create(self, config=None, **kwargs):
        with patch.dict("sys.modules", {
            "mflashkv.sglang_hisparse": NS(TieredC4HostPool=self.tiered)
        }):
            return self.cls(self.requests, self.alloc, 128, 256, "cuda", None,
                            mflashkv_config=config, **kwargs)

    def test_files_and_overwrite_protection(self):
        self.assertEqual(set(self.files), {
            overlay.RUNNER, overlay.COORDINATOR, overlay.SCHEDULER, overlay.PROCESSOR
        })
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            overlay.build(SRT, tmp)

    def test_opt_in_passes_logical_plan_to_synchronous_fill(self):
        config = {"test": True}
        coord = self.create(config)
        self.native.assert_not_called()
        self.tiered.assert_called_once_with(config=config, device_pool=self.dev,
                                            num_host_pages=32, max_requests=5)
        self.assertEqual(coord._miss_src.shape, (5, 128))
        self.assertEqual(coord._miss_dst.shape, (5, 128))
        self.assertEqual(coord._miss_count.shape, (5,))
        self.assertIs(coord._miss_src.dtype, self.torch.int64)
        self.assertIs(coord._miss_dst.dtype, self.torch.int32)
        self.assertIs(coord._miss_count.dtype, self.torch.int32)
        # Only two rows are live. Both calls must use the same sliced plan.
        order = []
        self.kernel.side_effect = lambda **kw: order.append("plan")
        self.host.fill_misses.side_effect = lambda **kw: order.append("fill")
        logits = object()
        result = coord.swap_in_selected_pages(NS(size=lambda dim: 2), None, logits, 1)
        self.assertEqual(order, ["plan", "fill"])
        plan = self.kernel.call_args.kwargs
        self.assertTrue(plan["skip_io"])
        self.assertIs(plan["host_cache_locs"], coord.req_to_host_pool)
        self.assertEqual(plan["host_cache"], "ddr1")
        self.assertIs(plan["top_k_tokens"], logits)
        self.assertIs(plan["top_k_device_locs"], result)
        coord._miss_src.__getitem__.assert_called_once_with(slice(None, 2))
        self.host.fill_misses.assert_called_once_with(
            layer_id=1, device_buffer="gpu1", num_real_reqs=coord.num_real_reqs,
            **{n: plan[n] for n in ("miss_src", "miss_dst", "miss_count")})

    def test_failed_io_blocks_reuse_after_lru_update(self):
        coord = self.create({})
        self.host.fill_misses.side_effect = OSError("disk")
        args = NS(size=lambda dim: 1), None, None, 0
        with self.assertRaises(OSError):
            coord.swap_in_selected_pages(*args)
        with self.assertRaisesRegex(RuntimeError, "previously"):
            coord.swap_in_selected_pages(*args)
        self.kernel.assert_called_once()

    def test_native_path_keeps_fused_copy(self):
        coord = self.create()
        self.tiered.assert_not_called()
        self.assertFalse(hasattr(coord, "_miss_src"))
        coord.swap_in_selected_pages(NS(size=lambda dim: 1), None, None, 0)
        plan = self.kernel.call_args.kwargs
        self.assertFalse(plan["skip_io"])
        self.assertNotIn("miss_src", plan)
        self.assertEqual(plan["host_cache"], "native0")
        self.host.fill_misses.assert_not_called()

    def test_reject_unsupported_coordinators(self):
        with self.assertRaisesRegex(ValueError, "shared-index"):
            self.create({}, shared_index_layers=[False, True])
        self.env["_is_hip"] = False
        with self.assertRaisesRegex(ValueError, "HIP"):
            self.create({})
        self.env["_is_hip"] = True
        self.env["DeepSeekV4HiSparseTokenToKVPoolAllocator"] = type("Other", (), {})
        with self.assertRaisesRegex(ValueError, "DeepSeek V4"):
            self.create({})
        self.tiered.assert_not_called()

    def test_runner_guards_and_config_forwarding(self):
        config = NS(top_k=128, device_buffer_size=1024, host_to_device_ratio=4,
                    swap_in_block_size=960, sparse_extra_config={"mflashkv": {}})
        runner = NS(enable_hisparse=True, is_generation=True, is_draft_worker=False,
                    server_args=NS(enable_cp_cache_layer_split=False), ps=NS(pp_size=1),
                    spec_algorithm=NS(is_speculative=lambda: False),
                    model_config=NS(hf_text_config=NS(index_topk=512)), tp_group=NS(cpu_group=None),
                    req_to_token_pool=self.requests, token_to_kv_pool_allocator=self.alloc,
                    device="cuda")
        mode = NS(disaggregation_mode="null")
        graph = NS(disabled=True)
        schedule = NS(enable_mixed_chunk=False)
        env = dict(cuda_graph_fully_disabled=lambda: graph.disabled, get_schedule=lambda: schedule,
                   get_memory=lambda: NS(disable_radix_cache=True, enable_hierarchical_cache=False),
                   get_parallel=lambda: NS(enable_dp_attention=False))
        exec(self.runner, env)
        create = Mock()
        with patch.dict("sys.modules", {
            "sglang.srt.managers.hisparse_coordinator": NS(
                HiSparseCoordinator=create, resolve_shared_index_layers=lambda **kw: None),
            "sglang.srt.mem_cache.sparsity": NS(parse_hisparse_config=lambda args: config),
            "sglang.srt.runtime_context": NS(get_disagg=lambda: mode),
        }):
            init = env["maybe_init_hisparse_coordinator"]
            for obj, name, value in (
                (runner.spec_algorithm, "is_speculative", lambda: True),
                (mode, "disaggregation_mode", "decode"),
                (runner.ps, "pp_size", 2),
                (schedule, "enable_mixed_chunk", True),
                (graph, "disabled", False),
            ):
                with self.subTest(name=name), patch.object(obj, name, value), self.assertRaises(ValueError):
                    init(runner)
            create.assert_not_called()
            init(runner)
            self.assertIs(create.call_args.kwargs["mflashkv_config"], config.sparse_extra_config["mflashkv"])
            self.assertEqual(create.call_args.kwargs["top_k"], 512)
            config.sparse_extra_config.clear()
            graph.disabled = False
            init(runner)
            self.assertIsNone(create.call_args.kwargs["mflashkv_config"])

    def test_staging_abort_defers_release_and_prefill_exit_releases_only_c4(self):
        coord = self.create({})
        req = Mock(rid="cancel-0", to_finish=None, req_pool_idx=3,
                   hisparse_staging=True, cache_protected_len=0, kv_committed_len=500)
        req.finished.return_value = False
        coord.ack_staging_queue.append(NS(req=req))
        scheduler = NS(chunked_req=None, mm_receiver=None, waiting_queue=[], dllm_config=None,
                       grammar_manager=Mock(), disaggregation_mode="null", ps=NS(pp_size=1),
                       running_batch=None, last_batch=None, hisparse_coordinator=coord)
        env = dict(FINISH_ABORT=lambda: "aborted", logger=Mock(),
                   DisaggregationMode=NS(PREFILL="prefill", DECODE="decode"))
        exec(self.abort, env)
        env["abort_request"](scheduler, NS(rid="cancel", abort_all=False))
        self.assertEqual(req.to_finish, "aborted")
        self.alloc.free_hisparse = Mock()
        with self.assertRaises(RuntimeError):
            coord._mf_release_unstaged_prefill(req)
        self.alloc.free_hisparse.assert_not_called()
        req.hisparse_staging = False
        coord.req_device_buffer_size = [0] * 5
        coord.decode_producer_stream = object()
        coord._mf_release_unstaged_prefill(req)
        self.requests.req_to_token.__getitem__.assert_called_once_with((3, slice(0, 500)))
        self.alloc.free_hisparse.assert_called_once()
        self.env["device_module"].current_stream().wait_stream.assert_called_once_with(
            coord.decode_producer_stream)

    def test_prefill_early_exits_free_c4_before_logical_slots_once(self):
        for path in ("first-token", "cancel-chunk"):
            with self.subTest(path=path):
                coord = self.create({})
                coord.req_device_buffer_size = [0] * 5
                order = []
                self.alloc.free_hisparse = lambda slots: order.append("c4")
                env = dict(release_kv_cache=lambda *a, **kw: order.append("logical"),
                           logger=Mock(), AbortReq=Mock(), DisaggregationMode=NS(PREFILL="prefill"))
                req = Mock(rid="r", req_pool_idx=1, hisparse_staging=False, cache_protected_len=0,
                           kv_committed_len=256, external_kv_abort_requested=False,
                           is_retracted=False, inflight_middle_chunks=0, grammar=None)
                if path == "first-token":
                    exec(self.prefill, env)
                    req.finished.side_effect = [False, True]
                    batch = Mock(reqs=[req], return_hidden_states=False, return_logprob=False)
                    result = Mock(auxiliary_host_output=None)
                    result.next_token_ids.tolist.return_value = [42]
                    env["process_batch_result_prefill"](
                        Mock(is_generation=True, hisparse_coordinator=coord), batch, result)
                else:
                    exec(self.abort, env)
                    sched = Mock(hisparse_coordinator=coord, chunked_req=req,
                                 _external_kv_chunked_abort_reqs={}, _external_kv_abort_rids=set(),
                                 _external_kv_cleanup_rids=set(), _pending_chunked_abort_req=req)
                    env["process_pending_chunked_abort"](sched)
                    env["process_pending_chunked_abort"](sched)
                self.assertEqual(order, ["c4", "logical"])


if __name__ == "__main__":
    unittest.main()
