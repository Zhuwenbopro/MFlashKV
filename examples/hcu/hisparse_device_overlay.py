"""Generate the isolated SGLang 0.5.18 overlay for the HCU C4 memory backend."""

import argparse
import importlib.util
from pathlib import Path
import tempfile

spec = importlib.util.spec_from_file_location(
    "_tiered", Path(__file__).with_name("hisparse_tiered_overlay.py")
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
replace = base.replace


def runner(src):
    return replace(
        src,
        """            if not cuda_graph_fully_disabled():
                raise ValueError("MFlashKV HiSparse requires --disable-decode-cuda-graph "
                                 "and --disable-prefill-cuda-graph")
""",
        """            from sglang.srt.model_executor.cuda_graph_config import (
                check_cuda_graph_backend as check_backend,
            )
            if mflashkv_config.get("backend") != "hcu_memory":
                raise ValueError("device C4 requires the hcu_memory backend")
            if not check_backend("prefill", "disabled") or not (
                    check_backend("decode", "full") or check_backend("decode", "disabled")):
                raise ValueError("select full or disabled decode and disabled prefill")
""",
    )


def coordinator(src):
    src = replace(
        src,
        "from mflashkv.sglang_hisparse import TieredC4HostPool",
        "from mflashkv.device_c4 import DeviceC4HostPool",
    )
    src = replace(
        src,
        "self.mem_pool_host = TieredC4HostPool(",
        "self.mem_pool_host = DeviceC4HostPool(\n                    top_k=top_k,",
    )
    # Staging of a *different* request can displace the clean rows that a
    # running decode uses. Serialize mutations, not just this request's reads.
    a = "        start_event.record()\n        with device_module.stream(self.write_staging_stream):\n"
    src = replace(
        src,
        a,
        """        if self._mf_tiered:
            self.wait_for_pending_backup()
            if self.decode_producer_stream is not None:
                device_module.current_stream().wait_stream(self.decode_producer_stream)
"""
        + a,
    )
    a = "        self.ack_staging_queue.append(HiSparseAct(start_event, finish_event, req))\n"
    return replace(
        src,
        a,
        """        if self._mf_tiered:
            finish_event.wait(device_module.current_stream())
            if self.decode_producer_stream is not None:
                finish_event.wait(self.decode_producer_stream)
"""
        + a,
    )


def build(src, output):
    src, output = Path(src).resolve(), Path(output).resolve()
    if output == src or src in output.parents:
        raise ValueError("select an output directory outside srt")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "base"
        base.build(src, root)
        files = {}
        for path in root.rglob("*.py"):
            name = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf8")
            if name == base.COORDINATOR:
                text = coordinator(text)
            if name == base.RUNNER:
                text = runner(text)
            compile(text, name, "exec")
            files[name] = text
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("output")
    args = parser.parse_args()
    build(args.src, args.output)
