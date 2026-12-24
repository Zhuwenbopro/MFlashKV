"""Independent 5.11 final-image reference. No device or file access."""
from functools import lru_cache


@lru_cache(maxsize=1)
def schedule():
    # zero-based offsets into the shuffled block vector
    steps = [("W", 8192, i) for i in range(0, 262144, 8192)]
    sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1022, 1023, 1024, 1025, 1536, 2049]
    cold = [4096 + (341 + 7919 * i) % 254000 for i in range(112)]
    for r in range(112):
        n = sizes[(11 + 7 * r) % len(sizes)]
        offsets = (0, 0, n // 2, 0, cold[r], cold[r - 1], cold[r], n // 2)
        ops = "WWWRWRRR" if r % 2 else "RWWRWRRR"
        steps.extend((op, n, base) for op, base in zip(ops, offsets))
    steps.extend(("R", 8192, i) for i in reversed(range(0, 262144, 8192)))
    return tuple(steps)


@lru_cache(maxsize=1)
def versions():
    import numpy as np

    ids = list(range(262144))
    state = 20261221
    for i in range(len(ids), 1, -1):
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        j = (state * i) >> 32
        ids[i - 1], ids[j] = ids[j], ids[i - 1]
    if len(set(ids)) != len(ids) or any(abs(a - b) == 1 for a, b in zip(ids, ids[1:])):
        raise ValueError("invalid block permutation")
    blocks = np.array(ids)
    v = np.zeros(len(ids), dtype="<u4")
    for seq, (op, n, base) in enumerate(schedule(), 1):
        if not (0 < n <= 8192 and 0 <= base <= len(ids) - n):
            raise ValueError("out-of-window plan")
        subset = blocks[base:base+n]
        if op == "W":
            v[subset] = seq
        elif not v[subset].all():
            raise ValueError("read before first write")
    v.setflags(write=False)
    return v


def image(mode):
    import numpy as np

    if mode not in (1, 2, 3):
        raise ValueError("unknown mode")
    v = versions()
    pages = np.arange(len(v), dtype="<u4")
    base = (pages * np.uint32(0x85ebca6b) + np.uint32(mode << 24)) ^ (v * np.uint32(0xa511e9b3))
    offsets = np.arange(1024, dtype="<u4") * np.uint32(0x9e3779b9)
    result = np.bitwise_xor(base[:, None], offsets)
    result[:, ::16] = pages[:, None]
    result[:, 1::16] = np.uint32(mode << 24) | (v[:, None] << 8) | np.arange(64, dtype="<u4")
    return result.astype("<u4", copy=False).tobytes()
