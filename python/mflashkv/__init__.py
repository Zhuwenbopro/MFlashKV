"""Synchronous PyTorch I/O for local HCU-backed MFlashKV queues."""

from .storage import BLOCK_BYTES, HcuStorage

__all__ = ["BLOCK_BYTES", "HcuStorage"]
