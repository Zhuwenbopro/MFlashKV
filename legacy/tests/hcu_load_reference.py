"""Independent final media image for completed 5.12 passes, in relative LBA order."""
from pathlib import Path
import runpy


_mix = runpy.run_path(str(Path(__file__).resolve().with_name("hcu_mix_reference.py")))
schedule = _mix["schedule"]


def passes(mode):
    if type(mode) is not int or mode not in (1, 2, 3):
        raise ValueError("unknown mode")
    return 1 if mode == 2 else 64


def image(mode, completed_passes=None):
    import numpy as np

    limit = passes(mode)
    count = limit if completed_passes is None else completed_passes
    if type(count) is not int or not 1 <= count <= limit:
        raise ValueError("invalid completed pass count")

    # Each pass overwrites the entire permutation before the first read.
    # The final writers therefore differ only in their global batch numbers.
    steps = schedule()
    if len(steps) != 960 or any(steps[i] != ("W", 8192, i * 8192) for i in range(32)):
        raise ValueError("unexpected pass layout")
    versions = _mix["versions"]() + np.uint32((count - 1) * len(steps))
    if len(versions) != 262144 or count * len(steps) > 0xffff:
        raise ValueError("invalid window or version width")

    blocks = np.arange(len(versions), dtype="<u4")
    tag = np.uint32(mode << 24)
    seeds = (blocks * np.uint32(0x85ebca6b) + tag) ^ (versions * np.uint32(0xa511e9b3))
    offsets = np.arange(1024, dtype="<u4").reshape(64, 16) * np.uint32(0x9e3779b9)
    sectors = np.bitwise_xor(seeds[:, None, None], offsets)
    sectors[:, :, 0] = blocks[:, None]
    sectors[:, :, 1] = tag | (versions[:, None] << 8) | np.arange(64, dtype="<u4")
    return sectors.astype("<u4", copy=False).tobytes()
