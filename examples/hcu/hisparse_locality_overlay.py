"""Create a private eager-only locality overlay from a generated A/B overlay.

python -B hisparse_locality_overlay.py AB_DIRECTORY NEW_DIRECTORY

Mount its four files in place of the corresponding A/B files. Keep
MFLASHKV_AB_TRACE_DIR set. Only requests whose rid starts with local- are
sampled. Run a separate wave without concurrent benchmark requests. This
instrumentation adds copies, synchronization and logging to the decode path.
"""
import argparse
import inspect
from pathlib import Path


def _local_positions(raw, length, valid, misses, flat_base, on_ssd, nssd, reads):
    """Join plan destinations to original TopK positions within exactly one row."""
    width = len(raw) // 3
    if len(raw) != 3 * width or not 0 <= misses <= valid <= width:
        raise RuntimeError("invalid locality row")
    # A negative returned location denotes padding. A physical destination is
    # only an equality key. Never use it as a logical token or tensor index.
    lookup = {}
    for token, loc in zip(raw[:width], raw[width:2 * width]):
        if loc < 0:
            continue
        if not 0 <= token < length or loc in lookup:
            raise RuntimeError("invalid or ambiguous TopK position")
        lookup[loc] = token
    top = list(lookup.values())
    if len(top) != valid or len(set(top)) != valid:
        raise RuntimeError("inconsistent valid TopK")
    hbm = [lookup[loc] for loc in raw[2 * width:2 * width + misses]]
    if len(set(hbm)) != misses:
        raise RuntimeError("duplicate HBM miss destination")
    ssd = None
    if on_ssd is not None:
        ssd = [v for j, v in enumerate(hbm) if flat_base + j in on_ssd]
        blocks = {(v // 64, v % 64 // 7) for v in ssd}
        if len(ssd) != nssd or len(blocks) != reads:
            raise RuntimeError("SSD logical positions disagree with actual block reads")
    return dict(topk_pos=top, hbm_miss_pos=hbm, ssd_miss_pos=ssd)


def transform(src):
    def change(a, b):
        nonlocal src
        if src.count(a) != 1:
            raise ValueError(f"unexpected A/B overlay near {a!r}")
        src = src.replace(a, b)

    change("class _ABTrace:", inspect.getsource(_local_positions) + "\n\nclass _ABTrace:")
    change('        if rid.startswith("bench-"):', '        if not rid.startswith("local-"):')
    change("            self._mf_ab.begin_verify(req)", "            pass  # locality wave only")
    # Record the actual flattened request offsets associated with each _fetch
    # block. This also covers single-request decode after the batch shrinks.
    change('if len(kwargs["miss_count"]) > 1:', 'if len(kwargs["miss_count"]) > 0:')
    change("groups.append((entries[0][0], entries[-1][0], len(entries)))",
           "groups.append(tuple(pos for pos, _ in entries))")
    change("        if len(counts) == 1:\n            return [(ddr, ssd, reads)]\n", "")
    change("        for first, last, n in groups:", """        for group in groups:
            first, last, n = group[0], group[-1], len(group)""")
    change("def record(self, layer, slots, lengths, locs, counts, real, io):",
           """def record(self, layer, slots, lengths, locs, counts, real, io, top, dest):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("locality sampling is eager-only")""")
    anchor = "        self.pending.append((layer, data, io))"
    change(anchor, """        if top.shape != locs.shape or dest.shape != locs.shape:
            raise RuntimeError("locality workspace shape mismatch")
        data = torch.cat((data, top, locs, dest), dim=1)
""" + anchor)
    change("self.rows >= 65536 or len(self.pending) >= 4096", "self.rows >= 256 or len(self.pending) >= 64")
    change("                for (slot, length, valid, misses, _), (ddr, ssd, reads) in zip(batch, ios):",
           """                on_ssd = None if io is None else {p for g in io[1] for p in g}
                base = 0
                for row, (ddr, ssd, reads) in zip(batch, ios):
                    slot, length, valid, misses, _ = row[:5]
                    start, base = base, base + misses""")
    anchor = "                        miss_count=misses, ddr_hits=ddr, ssd_misses=ssd, read_blocks=reads,"
    change(anchor, anchor + """
                        **_local_positions(row[5:], length, valid, misses, start, on_ssd, ssd, reads),""")
    change('plan["miss_count"], self.num_real_reqs, io if self._mf_tiered else None)',
           '''plan["miss_count"], self.num_real_reqs, io if self._mf_tiered else None,
                         top_k_result, plan["miss_dst"])''')
    return src


def build(src, output):
    src, output = Path(src).resolve(), Path(output).resolve()
    if output == src or src in output.parents:
        raise ValueError("select a new directory outside the source overlay")
    files = {}
    for name in ("model_executor/model_runner.py", "managers/hisparse_coordinator.py",
                 "managers/scheduler.py", "managers/scheduler_components/batch_result_processor.py"):
        text = (src / name).read_text(encoding="utf-8")
        if name == "model_executor/model_runner.py" and (
            "if not cuda_graph_fully_disabled():" not in text or "MFLASHKV_AB_TRACE_DIR" not in text
        ):
            raise ValueError("expected the eager-only A/B runner")
        if name == "managers/hisparse_coordinator.py":
            text = transform(text)
        compile(text, name, "exec")
        files[name] = text
    output.mkdir(parents=True, exist_ok=False)
    for name, text in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ab_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.ab_directory, args.output)
