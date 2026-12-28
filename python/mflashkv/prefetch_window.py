"""Per-scheduler waiting-queue lookahead for HiCache, with optional replay diagnostics.

The matching SGLang overlay calls enqueue once, advance after prioritization
and the existing prefetch progress check only for requests that have started.
There are no additional host locks or buffers to reclaim on cancellation.
"""
import json
import os
import sys
import time
from pathlib import Path

_WINDOW = int(os.getenv("MFLASHKV_PREFETCH_WINDOW", "0"))
_POLICY = os.getenv("MFLASHKV_REPLAY_POLICY")
_LOG = os.getenv("MFLASHKV_REPLAY_TRACE")
if _WINDOW < 0 or (_POLICY and not _WINDOW):
    raise ValueError("invalid MFlashKV prefetch window")

_pid = None
_file = None


def event(kind, rid=None, **fields):
    """Diagnostic stream per scheduler process. Never log prompt or page content."""
    global _pid, _file
    if not _LOG:
        return
    if _pid != os.getpid():
        _pid = os.getpid()
        _file = open(_LOG.format(pid=_pid), "a", encoding="utf8", buffering=1)  # noqa: SIM115
    _file.write(json.dumps(dict(at=time.time(), event=kind, rid=rid, **fields)) + "\n")


def enqueue(scheduler, req, retracted):
    # Only the ordinary, non-PD queue calls this hook. Never alter ownership
    # of retracted requests, external linkers, or buffer-only controllers.
    window = _WINDOW
    if window and _POLICY:
        policy = Path(_POLICY).read_text(encoding="ascii").strip()
        if policy not in ("baseline", "optimized"):
            raise ValueError("invalid MFlashKV replay policy")
        if policy == "baseline":
            window = 0
    if (retracted or not scheduler.enable_hicache_storage
            or scheduler.enable_waiting_queue_dfs_prefetch
            or scheduler.server_args.hicache_host_memory_mode != "cache"):
        window = 0
    event("enqueue", req.rid, window=window, queued=len(scheduler.waiting_queue))
    if window:
        req._mf_pending = window
    else:
        if getattr(req, "_mf_pending", 0):
            req._mf_pending = 0
        scheduler._prefetch_kvcache(req, is_retracted=retracted)


def advance(scheduler):
    if not _WINDOW:
        return
    # Include completed, still-unadmitted requests in the window. Otherwise
    # fast I/O can exhaust the host cache while the device is still full.
    for pos, req in enumerate(scheduler.waiting_queue):
        width = getattr(req, "_mf_pending", 0)
        if width and pos < width:
            scheduler._prefetch_kvcache(req)
            req._mf_pending = 0
            event("start", req.rid, position=pos)


def pending(req):
    return bool(_WINDOW and getattr(req, "_mf_pending", 0))


def admission(req, adder, result):
    if not _LOG:
        return
    added = bool(adder.can_run_list and adder.can_run_list[-1] is req)
    info = (added, str(result), int(req.storage_hit_length), int(req.host_hit_length),
            int(req.host_loaded_length), len(req.prefix_indices))
    if info != getattr(req, "_mf_last_result", None):
        req._mf_last_result = info
        event("admission", req.rid, added=added, result=info[1], storage=info[2],
              host=info[3], loaded=info[4], prefix=info[5])


def drop(node, component, tokens):
    if not _LOG:
        return
    # Attribute pressure to allocation or write-through by the call path.
    callers = []
    frame = sys._getframe(1)
    while frame and len(callers) < 14:
        callers.append(frame.f_code.co_name)
        frame = frame.f_back
    event("drop", node=int(node.id), pool=component, tokens=tokens, callers=callers)
