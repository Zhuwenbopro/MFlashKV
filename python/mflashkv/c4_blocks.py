"""DeepSeek V4 C4 row codec and synchronous, extent-relative block I/O."""

from threading import Lock


BLOCK_BYTES = 4096
ROW_BYTES = 37440
SLOTS = 64
VALUE_BYTES = 576
SCALE_BYTES = 8
SLOTS_PER_BLOCK = 7
ROW_BLOCKS = (SLOTS + SLOTS_PER_BLOCK - 1) // SLOTS_PER_BLOCK
_ROW_SCALES = SLOTS * VALUE_BYTES
_BLOCK_SCALES = SLOTS_PER_BLOCK * VALUE_BYTES


def _bytes_view(data, size=None):
    view = memoryview(data)
    if not view.c_contiguous:
        raise ValueError("expected a contiguous buffer")
    if size is not None and view.nbytes != size:
        raise ValueError(f"expected {size} bytes, got {view.nbytes}")
    return view.cast("B")


def _group_slices(group):
    # The last group has one slot. Its scale still starts at byte 4032.
    slot = group * SLOTS_PER_BLOCK
    count = min(SLOTS_PER_BLOCK, SLOTS - slot)
    value = slot * VALUE_BYTES
    scale = _ROW_SCALES + slot * SCALE_BYTES
    return (
        (slice(value, value + count * VALUE_BYTES), slice(0, count * VALUE_BYTES)),
        (slice(scale, scale + count * SCALE_BYTES),
         slice(_BLOCK_SCALES, _BLOCK_SCALES + count * SCALE_BYTES)),
    )


_GROUPS = tuple(_group_slices(i) for i in range(ROW_BLOCKS))


def pack_row(row) -> bytes:
    """Pack a complete native row. Zero-fill holes and ignore native padding."""
    src = _bytes_view(row, ROW_BYTES)
    out = bytearray(ROW_BLOCKS * BLOCK_BYTES)
    dst = memoryview(out)
    for group, fields in enumerate(_GROUPS):
        block = dst[group * BLOCK_BYTES:(group + 1) * BLOCK_BYTES]
        for native, packed in fields:
            block[packed] = src[native]
    return bytes(out)


def unpack_block(data, group, row) -> None:
    """Replace only the selected group's values and scales in a native row."""
    if type(group) is not int or not 0 <= group < ROW_BLOCKS:
        raise ValueError("invalid C4 group")
    src = _bytes_view(data, BLOCK_BYTES)
    dst = _bytes_view(row, ROW_BYTES)
    if dst.readonly:
        raise TypeError("expected a writable native row")
    for native, packed in _GROUPS[group]:
        dst[native] = src[packed]


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return value


def _write_view(first, data, block_count):
    view = _bytes_view(data)
    if not view or len(view) % BLOCK_BYTES:
        raise ValueError("expected a positive multiple of 4096 bytes")
    if _integer(first) + len(view) // BLOCK_BYTES > block_count:
        raise ValueError("write outside SSD extent")
    return view


def _check_indices(indices, block_count):
    blocks = tuple(indices)
    if any(_integer(i) >= block_count for i in blocks):
        raise ValueError("read outside SSD extent")
    return blocks


class MemorySSD:
    """Sparse mock backing store. Unwritten blocks fail, including on mixed reads."""

    def __init__(self, block_count):
        self.block_count = _integer(block_count, 1)
        self._blocks = {}
        self._lock = Lock()

    def write_blocks(self, first, data) -> None:
        view = _write_view(first, data, self.block_count)
        with self._lock:
            for i in range(len(view) // BLOCK_BYTES):
                self._blocks[first + i] = bytes(view[i * BLOCK_BYTES:(i + 1) * BLOCK_BYTES])

    def read_blocks(self, indices) -> bytes:
        blocks = _check_indices(indices, self.block_count)
        with self._lock:
            try:
                return b"".join(self._blocks[i] for i in blocks)
            except KeyError as exc:
                raise OSError(f"unwritten SSD block {exc.args[0]}") from exc

    def forget(self, first, count):
        """Drop simulated payloads on release. This never issues a disk command."""
        if _integer(first) + _integer(count) > self.block_count:
            raise ValueError("range outside SSD extent")
        with self._lock:
            for block in range(first, first + count):
                self._blocks.pop(block, None)


class HostSSD:
    """Borrow an open HostStorage or StripeStorage and optional CPU gather reader.

    Pool addresses start at zero. On StripeStorage the default base is the DP
    partition start. On HostStorage the base is relative to its opened extent.
    The caller owns queue lifetimes, flushes, validity tracking and checksums.
    """

    def __init__(self, storage, block_count=None, *, first_block=None, reader=None):
        start = getattr(storage, "start", 0)
        end = getattr(storage, "end", getattr(storage, "_count", None))
        self.first_block = start if first_block is None else _integer(first_block, start)
        if block_count is None:
            if end is None:
                raise ValueError("block_count is required for storage with unknown capacity")
            block_count = end - self.first_block
        self.block_count = _integer(block_count, 1)
        if end is not None and self.first_block + self.block_count > end:
            raise ValueError("requested range exceeds storage extent")
        self._storage = storage
        self._reader = storage if reader is None else reader
        if getattr(self._reader, "device_read", False):
            raise ValueError("HostSSD requires a CPU reader")

    def write_blocks(self, first, data) -> None:
        view = _write_view(first, data, self.block_count)
        import torch

        # PyTorch requires a writable source for frombuffer, even for writes.
        tensor = torch.frombuffer(bytearray(view) if view.readonly else view, dtype=torch.uint8)
        self._storage.write(tensor, offset=self.first_block + first)

    def read_blocks(self, indices) -> bytes:
        blocks = _check_indices(indices, self.block_count)
        if not blocks:
            return b""
        import torch

        out = bytearray(len(blocks) * BLOCK_BYTES)
        tensor = torch.frombuffer(out, dtype=torch.uint8)
        offsets = [self.first_block + i for i in blocks]
        gather = getattr(self._reader, "read_pages_into", None)
        if gather is not None:
            gather(tensor, offsets)
        else:
            # A StripeStorage without a separate reader only accepts contiguous I/O.
            i = 0
            while i < len(offsets):
                j = i + 1
                while j < len(offsets) and offsets[j] == offsets[j - 1] + 1:
                    j += 1
                self._reader.read_into(tensor[i * BLOCK_BYTES:j * BLOCK_BYTES], offset=offsets[i])
                i = j
        return bytes(out)
