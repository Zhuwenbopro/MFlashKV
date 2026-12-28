"""Local MFlashKV storage. Only the tensor backends require PyTorch."""

from importlib import import_module

_EXPORTS = {
    "HostStorage": "host",
    "HcuStorage": "storage",
    "BLOCK_BYTES": "c4_blocks",
    "MemorySSD": "c4_blocks",
    "TieredC4Pool": "tiered_c4",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
