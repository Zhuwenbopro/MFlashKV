"""Generate four read-only bind-mount overlays for the tested SGLang 0.5.18 tree.

Pass the *srt* directory and a fresh output directory. Nothing in the source
tree is edited. Use the matching mflashkv.prefetch_window module on PYTHONPATH.
"""
import argparse
from pathlib import Path


def replace(src, before, after):
    if src.count(before) != 1:
        raise RuntimeError(f"incompatible SGLang source around {before!r}")
    return src.replace(before, after)


def scheduler(src):
    src = replace(src,
        "            self._prefetch_kvcache(req, is_retracted=is_retracted)\n"
        "            self.waiting_queue.append(req)",
        "            _mf.enqueue(self, req, is_retracted)\n"
        "            self.waiting_queue.append(req)")
    anchor = "        self.policy.calc_priority(self.waiting_queue, running_batch)\n"
    src = replace(src, anchor, anchor + "        _mf.advance(self)\n")
    anchor = "                prefetch_done = self.tree_cache.check_prefetch_progress(req.rid)\n"
    src = replace(src, anchor,
        "                if _mf.pending(req):\n"
        "                    continue\n" + anchor)
    anchor = "            res = adder.add_one_req(\n"
    start = src.index(anchor)
    end = src.index("\n            )\n", start) + len("\n            )\n")
    return replace(src, src[start:end], src[start:end] + "            _mf.admission(req, adder, res)\n")


def radix(src):
    anchor = "        self.prefetch_loaded_tokens_by_reqid[req_id] = loaded_from_storage\n"
    src = replace(src, anchor, anchor +
        '        _mf.event("insert", req_id, loaded=loaded_from_storage, matched=insert_result.prefix_len,\n'
        '                  node=insert_result.inserted_host_node, occupied=self.cache_controller.prefetch_tokens_occupied)\n')
    anchor = "            stats[\"declined_rate_limited\"] += 1\n            return\n"
    src = replace(src, anchor, '            _mf.event("rate_limit", req_id)\n' + anchor)
    anchor = "            mem_quota is not None and kv_tokens > mem_quota + result.delta\n        ):\n"
    src = replace(src, anchor, anchor +
        '            _mf.event("load_refused", getattr(req, "rid", None), reason="quota_or_threshold",\n'
        '                      node=node_id, tokens=kv_tokens, quota=mem_quota, delta=result.delta)\n')
    anchor = "            if result.num_tokens_evicted < needed:\n"
    src = replace(src, anchor, anchor +
        '                _mf.event("load_refused", getattr(req, "rid", None), reason="device_capacity",\n'
        '                          node=node_id, tokens=kv_tokens, needed=needed, freed=result.num_tokens_evicted)\n')
    anchor = "        if device_indices is None:\n"
    src = replace(src, anchor, anchor +
        '            _mf.event("load_refused", getattr(req, "rid", None), reason="allocator", node=node_id, tokens=kv_tokens)\n')
    anchor = "        # Commit the loaded KV back onto the node + apply its emitted actions.\n"
    return replace(src, anchor,
        '        _mf.event("load", getattr(req, "rid", None), node=node_id, tokens=kv_tokens)\n' + anchor)


def build(src, output):
    changes = {}
    for name in ("managers/scheduler.py", "mem_cache/unified_radix_cache.py",
                 "mem_cache/unified_cache/components/full_component.py",
                 "mem_cache/unified_cache/components/swa_component.py"):
        text = (src / name).read_text(encoding="utf-8")
        text = replace(text, "\nimport torch\n", "\nimport torch\nimport mflashkv.prefetch_window as _mf\n")
        if name.endswith("scheduler.py"):
            text = scheduler(text)
        elif name.endswith("radix_cache.py"):
            text = radix(text)
        else:
            pool = Path(name).stem.split("_")[0]
            anchor = "            host_freed = len(cd.host_value)\n"
            text = replace(text, anchor, anchor + f'            _mf.drop(node, "{pool}", host_freed)\n')
        compile(text, name, "exec")
        changes[name] = text
    output.mkdir(parents=True, exist_ok=False)
    for name, text in changes.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.src, args.output)
