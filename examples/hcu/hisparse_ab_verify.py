"""Optional byte oracle for isolated verify-* waves in the MemorySSD arm.

Call begin before staging, capture before each backup, check after each fill
on that same stream, and end on completion or cancellation. A wave must not
mix verification and other traffic on one DP. The last end releases the
reference and returns a JSON-serializable summary. Counters count layer-slots.
"""

import numpy as np
import torch


def _gather(buf, slots):
    """Snapshot the referenced HBM rows and decode their raw bytes on CPU."""
    if (buf.dtype != torch.uint8 or buf.ndim != 2 or buf.shape[1] != 37440
            or not buf.is_contiguous()):
        raise ValueError("expected packed C4 rows")
    slots = np.asarray(slots, dtype=np.int64)
    if np.any(slots < 0) or np.any(slots >= len(buf) * 64):
        raise ValueError("C4 verification slot outside device buffer")
    pages, rows = np.unique(slots // 64, return_inverse=True)
    indices = torch.as_tensor(pages, dtype=torch.int64, device=buf.device)
    raw = buf.detach().index_select(0, indices).cpu().numpy().view(np.uint64)
    # Independent of the adapter's tensor views and the pool's block codec.
    # 64 x 72 value words, then 64 scale words, then eight padding words.
    columns = (slots % 64)[:, None]
    words = columns * 72 + np.arange(73)
    words[:, -1] = 64 * 72 + columns[:, 0]
    return raw[rows[:, None], words].view(np.uint8)


class C4ABVerifier:
    def __init__(self):
        self._active = set()
        self._reference = {}
        self._layers = {}
        self._requests = 0

    @property
    def active(self):
        return bool(self._active)

    def begin(self, rid):
        rid = str(rid)
        if not rid.startswith("verify-"):
            if self.active:
                raise RuntimeError("mixed C4 verification and unverified traffic")
            return
        if not self.active:
            self._layers.clear()
            self._requests = 0
        if rid in self._active:
            raise RuntimeError(f"duplicate C4 verification request {rid}")
        self._active.add(rid)
        self._requests += 1

    def capture(self, device_pool, host_indices, device_indices):
        if not self.active:
            return
        virtual = host_indices.detach().cpu().tolist()
        physical = device_indices.detach().cpu().tolist()
        if len(virtual) != len(physical) or len(set(virtual)) != len(virtual):
            raise ValueError("invalid C4 verification backup indices")
        if any(s in self._reference for s in virtual):
            raise RuntimeError("C4 verification slot captured twice")
        buffers = device_pool.kv_buffer
        if not self._layers:
            self._layers = {
                i: dict(captured_slots=0, fill_calls=0, checked_slots=0,
                        checked_bytes=0, mismatches=0)
                for i in range(len(buffers))
            }
        if len(buffers) != len(self._layers):
            raise ValueError("changed C4 layer count")
        if not virtual:
            return
        records = np.stack([_gather(buf, physical) for buf in buffers], axis=1)
        self._reference.update(zip(virtual, records))
        for counters in self._layers.values():
            counters["captured_slots"] += len(virtual)

    def check(self, *, layer_id, device_buffer, miss_src, miss_dst,
              miss_count, num_real_reqs):
        if not self.active:
            return
        layer = int(layer_id)
        real = int(num_real_reqs.item())
        if (miss_src.ndim != 2 or miss_src.shape != miss_dst.shape
                or miss_count.shape != (len(miss_src),) or not 0 <= real <= len(miss_src)):
            raise ValueError("invalid C4 verification batch")
        counts = miss_count[:real].detach().cpu().tolist()
        if any(c < 0 or c > miss_src.shape[1] for c in counts):
            raise ValueError("invalid C4 verification miss count")
        counters = self._layers[layer]
        counters["fill_calls"] += 1
        if not sum(counts):
            return

        def flatten(tensor):
            rows = tensor[:real].detach().cpu().tolist()
            return [slot for row, n in zip(rows, counts) for slot in row[:n]]

        src, dst = flatten(miss_src), flatten(miss_dst)
        if len(set(dst)) != len(dst):
            raise ValueError(f"duplicate C4 verification destination in layer {layer}")
        try:
            expected = np.stack([self._reference[s][layer] for s in src])
        except KeyError as exc:
            raise RuntimeError(f"missing C4 reference layer={layer} vslot={exc.args[0]}") from exc
        actual = _gather(device_buffer, dst)
        different = expected != actual
        errors = int(np.count_nonzero(different))
        counters["checked_slots"] += len(src)
        counters["checked_bytes"] += actual.nbytes
        counters["mismatches"] += errors
        if errors:
            i, j = divmod(int(different.argmax()), 584)
            field, offset = ("value", j) if j < 576 else ("scale", j - 576)
            raise RuntimeError(
                f"C4 verification failed layer={layer} fill={counters['fill_calls']} "
                f"vslot={src[i]} dst={dst[i]} {field}[{offset}] "
                f"expected={expected[i, j]:02x} actual={actual[i, j]:02x} "
                f"mismatched_bytes={errors}"
            )

    def stats(self):
        summary = {key: sum(c[key] for c in self._layers.values())
                   for key in ("captured_slots", "fill_calls", "checked_slots",
                               "checked_bytes", "mismatches")}
        summary["requests"] = self._requests
        summary["by_layer"] = {str(i): c.copy() for i, c in self._layers.items()}
        return summary

    def end(self, rid):
        rid = str(rid)
        if rid not in self._active:
            return None
        self._active.remove(rid)
        if not self.active:
            self._reference.clear()
            return self.stats()
        return None
