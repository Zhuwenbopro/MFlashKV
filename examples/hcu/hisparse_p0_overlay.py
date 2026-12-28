"""Add opt-in timers to a private copy of the A/B overlay and its Python pool.

Usage: python hisparse_p0_overlay.py <ab-overlay> <private-scripts/python/mflashkv>
Never run against a checkout. Only generated, instrumented copies are changed.
"""
import sys
from pathlib import Path


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"unexpected anchor {old!r} ({s.count(old)})")
    return s.replace(old, new)


def after(s, anchor, text):
    return once(s, anchor, anchor + text)


def before(s, anchor, text):
    return once(s, anchor, text + anchor)


def section(s, name, end):
    return s[s.index("    def "+name+"("):s.index("    def "+end+"(")]


def host(s):
    # Clone the adapter methods so the ordinary bench and trace paths stay intact.
    scatter = section(s, "_scatter", "load_to_device_per_layer")
    fill = section(s, "fill_misses", "stats")
    fill = once(fill, "def fill_misses(self, *,", "def timed_fill(self, rec, *,")
    fill = once(fill, "        real = int(num_real_reqs.item())", """        t = _ns()
        real = int(num_real_reqs.item())
        rec["sync_ns"] = _ns() - t
        rec["real"] = real
        t = _ns()""")
    fill = after(fill, "        self._fills += 1\n", """        rec["counts_ns"] = _ns() - t
        t = _ns()
""")
    fill = once(fill, "        self._scatter(layer_id, device_buffer, src, dst)", """        rec["vectors_ns"] = _ns() - t
        rec["miss"] = len(src)
        self._timed_scatter(rec, layer_id, device_buffer, src, dst)""")
    scatter = once(scatter, "def _scatter(self, layer,", "def _timed_scatter(self, rec, layer,")
    scatter = before(scatter, "        rows, cols = _physical", "        t = _ns()\n")
    scatter = once(scatter, "        data = self._pool.read(layer, virtual.tolist())", """        rec["dest_ns"] = _ns() - t
        t = _ns()
        data = self._pool.timed_read(layer, virtual.tolist(), rec)
        rec["read_ns"] = _ns() - t
        if rec["detail"]:
            rec["markers"][2].record()
        t = _ns()""")
    scatter = after(scatter, "        src = torch.from_numpy(data).to(dst.device)\n", """        rec["h2d_ns"] = _ns() - t
        t = _ns()
""")
    scatter = after(scatter, "        scales[rows, cols] = src[:, VALUE_BYTES:]\n",
                    '        rec["scatter_ns"] = _ns() - t\n')
    return before(s, "    def stats(self):", fill + scatter) + "\nfrom time import perf_counter_ns as _ns\n"


def pool(s):
    # Both passes collect read/fetch/backend totals. Only detail times inner loops.
    rd = section(s, "read", "stats")
    fetch = s[s.index("    def _fetch("):s.index("    @staticmethod\n    def _copy")]
    fetch = once(fetch, "def _fetch(self, layer, missing, out, bypass):",
                 "def _timed_fetch(self, layer, missing, out, bypass, rec):")
    fetch = after(fetch, "        requests = list(missing.items())\n", """        detail = rec["detail"]
        rec["blocks"] = len(requests)
        backend = checksum = promote = unpack = gather = 0
""")
    fetch = before(fetch, "            buf = memoryview(self.storage.read_blocks", "            tick = _ns()\n")
    fetch = before(fetch, '            self._counters["read_blocks"]', "            backend += _ns() - tick\n")
    fetch = before(fetch, "                block = buf[", "                if detail: tick = _ns()\n")
    fetch = before(fetch, "                if handle in bypass:", """                if detail:
                    stamp = _ns()
                    checksum += stamp - tick
""")
    fetch = once(fetch, "                    row = scratch\n                    unpack_block(block, group, row)",
                 "                    row = scratch")
    fetch = before(fetch, "                    unpack_block(block, group, row)", """                if detail:
                    tick = _ns()
                    promote += tick - stamp
""")
    fetch = once(fetch, "                    unpack_block(block, group, row)\n                    line.valid", """                unpack_block(block, group, row)
                if handle not in bypass:
                    line.valid""")
    fetch = before(fetch, "                for pos, offset in entries:", """                if detail:
                    stamp = _ns()
                    unpack += stamp - tick
""")
    fetch = after(fetch, "                    self._copy(row, offset, out[pos])\n", """                if detail: gather += _ns() - stamp
        rec.update(backend_ns=backend, crc_ns=checksum, promote_ns=promote,
                   unpack_ns=unpack, gather_ns=gather)
""")
    rd = once(rd, "def read(self, layer, slots):", "def timed_read(self, layer, slots, rec):")
    rd = after(rd, "            recent = OrderedDict()\n", """            hits = 0
            detail = rec["detail"]
            evicted = self._counters["evictions"]
""")
    rd = before(rd, "                self._copy(self._arena", "                if detail: tick = _ns()\n")
    rd = after(rd, "                self._copy(self._arena[layer, row], offset, out[pos])\n",
               "                if detail: hits += _ns() - tick\n")
    rd = after(rd, "            misses = sum(map(len, missing.values()))\n",
               '            rec.update(ddr_copy_ns=hits, ssd=misses, ddr=len(slots)-misses)\n')
    rd = once(rd, "                self._fetch(layer, missing, out, bypass)", """                start = _ns()
                self._timed_fetch(layer, missing, out, bypass, rec)
                rec["fetch_ns"] = _ns() - start""")
    rd = before(rd, "            return out", '            rec["evicted"] = self._counters["evictions"] - evicted\n')
    return before(s, "    def stats(self):", rd + fetch) + "\nfrom time import perf_counter_ns as _ns\n"


def coordinator(s):
    s = before(s, "class _ABTrace:", "from hisparse_p0_timer import Wave as _Wave, now as _ns\n\n")
    s = after(s, "        self.host = host\n        self.active = {}\n",
              "        self.timer = _Wave(self.path, tiered)\n")
    s = before(s, '        if rid.startswith("bench-"):', '        if self.timer.start(rid): return\n')
    s = after(s, '    def finish(self, req):\n', '        if self.timer.finish(str(req.rid)): return\n')
    s = before(s, '        swap_in_fn(\n', """        timer = self._mf_ab.timer if self._mf_ab is not None else None
        timing = timer is not None and timer.active
        if timing:
            rec = timer.begin(layer_id, num_reqs)
""")
    s = after(s, "            **plan,\n        )\n", """        if timing:
            timer.plan(rec)
""")
    s = before(s, "            io = fill(\n", """            if timing:
                from functools import partial
                fill = partial(self.mem_pool_host.timed_fill, rec)
""")
    s = before(s, "        if trace is not None:\n            trace.record(", """        if timing:
            timer.end(rec)
""")
    b = s.index("            self.mem_pool_host.backup_from_device_all_layer(", s.index("    def _eager_backup_previous_token("))
    e = s.index("\n            )\n", b) + len("\n            )\n")
    return s[:b] + """            timer = self._mf_ab.timer if self._mf_ab is not None else None
            if timer is not None and timer.active:
                t0 = _ns()
""" + s[b:e] + """            if timer is not None and timer.active:
                timer.backup(t0, len(host_locs))
""" + s[e:]


def build(overlay, module):
    files = {overlay / "managers/hisparse_coordinator.py": coordinator,
             module / "sglang_hisparse.py": host, module / "tiered_c4.py": pool}
    edits = {}
    for path, transform in files.items():
        data = transform(path.read_text(encoding="utf8"))
        compile(data, str(path), "exec")
        edits[path] = data
    for path, data in edits.items():
        path.write_bytes(data.encode("utf8"))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
