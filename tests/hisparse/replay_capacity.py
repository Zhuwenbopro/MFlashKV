"""CPU correctness replay of a synthetic C4 workload against MemorySSD.

From the repository root:
  PYTHONPATH=python python tests/hisparse/replay_capacity.py --every 16

The 128 MiB limit covers native DDR rows including open tails. The in-memory
SSD, reference data, directory, and temporary buffers use additional RAM.
This script neither runs inference nor measures physical device performance.
"""

import argparse
import json

import numpy as np

from mflashkv.c4_blocks import MemorySSD
from mflashkv.tiered_c4 import TieredC4Pool


LAYERS, BATCH, PROMPT, STEPS = 21, 4, 16384, 128
TOP_K, HOT = 512, 1024
DDR_BYTES = 128 * 1024**2
ROWS = DDR_BYTES // (LAYERS * 37440)
PAGES = (PROMPT + STEPS + 255) // 256


def reference(layers, ids):
    """Regenerate 73 words per record from logical positions, independent of handles."""
    positions = np.asarray(ids, dtype=np.uint64)[None, :, None]
    layer = np.asarray(layers, dtype=np.uint64)[:, None, None]
    words = (layer << 40) + (positions << 8) + np.arange(73, dtype=np.uint64)
    words *= np.uint64(0x9E3779B97F4A7C15)
    words ^= words >> 29
    return words.view(np.uint8)


def misses(rng, hot, length):
    # A synthetic per-request hot set filters the 512 selected positions.
    # The newest position has its own HBM slot outside the replacement list.
    selected = rng.choice(length, TOP_K, replace=False)
    selected = selected[selected != length - 1]
    hit = np.isin(hot, selected)
    missing = selected[~np.isin(selected, hot)]
    hot[:] = np.concatenate((hot[~hit][len(missing):], missing, hot[hit]))
    return missing


def replay(every):
    rng = np.random.default_rng(1703)
    pool = TieredC4Pool(layers=LAYERS, logical_pages=BATCH * PAGES,
                        ddr_rows_per_layer=ROWS, max_open_pages=BATCH,
                        storage=MemorySSD(BATCH * PAGES * LAYERS * 10))
    handles = []
    try:
        for _ in range(BATCH):
            handles.append(pool.allocate(PAGES))
        # A reference ID identifies the request and the compressed position.
        # Slot translation is performed only when calling the implementation.
        vslots = [h * 64 + i for req in handles for h in req for i in range(64)]
        starts = np.arange(BATCH) * PAGES * 64

        def append(ids):
            pool.append([vslots[i] for i in ids], reference(range(LAYERS), ids))

        for start in starts:
            for pos in range(0, PROMPT // 4, 64):
                append(np.arange(start + pos, start + pos + 64))

        hot = np.tile(np.arange(HOT), (LAYERS, BATCH, 1))
        checked = 0
        sampled = []
        for step in range(1, STEPS + 1):
            seq_len = PROMPT + step
            # Mirror eager_backup_previous_token. The last new record stays
            # in the reserved device slot until the next decode step.
            if step > 1 and (seq_len - 1) % 4 == 0:
                append(starts + (seq_len - 1) // 4 - 1)
            if step != 1 and step != STEPS and step % every:
                continue
            sampled.append(step)
            for layer in range(LAYERS):
                ids = np.concatenate([
                    start + misses(rng, hot[layer, req], seq_len // 4)
                    for req, start in enumerate(starts)
                ])
                if ids.size:
                    got = pool.read(layer, [vslots[i] for i in ids])
                    np.testing.assert_array_equal(got, reference([layer], ids)[0])
                    checked += len(ids)

        stats = pool.stats()
        return dict(synthetic=True, storage="MemorySSD", seed=1703, layers=LAYERS,
                    requests=BATCH, prompt_tokens_each=PROMPT, decode_steps=STEPS,
                    sampled_topk_steps=sampled, top_k=TOP_K, hot_slots=HOT,
                    ddr_rows_per_layer=ROWS, ddr_row_bytes=ROWS * LAYERS * 37440,
                    full_prefill_row_bytes=BATCH * (PROMPT // 256) * LAYERS * 37440,
                    records_checked=checked, stats=stats)
    finally:
        for pages in handles:
            pool.release(pages)
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--every", type=int, default=16,
                        help="sample TopK and update synthetic hot sets every N steps")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be positive")
    print(json.dumps(replay(args.every), indent=2))
