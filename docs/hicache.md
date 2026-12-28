# SGLang HiCache on a local MFlashKV SSD

[MFlashKVStorage](../python/mflashkv/hicache.py) is a dynamic L3 backend for the
SGLang 0.5.18 HiCache interfaces. On a hit, the SSD transfers data into host
DRAM slots. The proxy sends the bytes over a local Unix socket to the worker,
which verifies the page and populates the HiCache host pool. SGLang then loads
the page into HBM. Writes follow the reverse path. The HiCache `direct`
option below controls the **DDR ↔ HBM** copy.

The optional [DirectStorage backend](#direct-hbm-prefetch) uses the
[HcuStorage API](hcu-torch.md) for SSD → HBM and scatters into the model pools.
The default `MFlashKVStorage` uses **SSD ↔ DDR ↔ HBM** even on a mixed target.

## Prepare a private extent

- Follow the [target instructions](../target/README.md).
  Takeover requires an offline controller. Check its identity, every namespace,
  mounts, swap and other users first. Reserve a writable range and back up its
  original bytes and adjacent guards outside the controller. Writes can begin
  during model warmup.
- The example uses target index 0 and an unclaimed DRAM QID 2. Confirm
  `target/target_ctl query 0 2` reports `buffer=dram`. For mixed queues see
  [HBM and DRAM on one SSD](../target/README.md#hbm-and-dram-queues-on-the-same-ssd).
  QIDs isolate queue state only. Keep independent writers on disjoint ranges.
- Use matching Linux target headers, a C++17 compiler, PyTorch and NumPy.
  From the repository root, build the owner library and expose the Python
  package in both environments. Run the Python tests in the SGLang environment.

```bash
make -C src/host test
make -C target test-local
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests/host -v
python -m unittest discover -s tests/hicache -v
```

## Start the queue owner

Only this process needs access to `/dev/mflashkv_target` and `CAP_SYS_RAWIO`
for storage. Keep those privileges out of the model workers. Use a fresh
private directory shared at the same path with trusted workers running under
the same UID. The [proxy](../python/mflashkv/proxy.py) requires a private
parent directory and creates a mode 0600 socket. It checks the queue identity
and global extent on every request. **Any client with socket access can use
the entire authorized range.** DP partitioning is cooperative.

Export `MF_FIRST_BLOCK` as the absolute starting block and `MF_BLOCK_COUNT` as
the length of the approved extent, both in decimal 4096-byte blocks. The
example explicitly enables writes on the owner, proxy and backend. The
[HostStorage API](../python/mflashkv/host.py) and proxy default to read-only.

```bash
MF_RUN="$(mktemp -d)" || exit 1
export MF_RUN
echo "$MF_RUN"
python - <<'PY'
import json
import os
import signal
import threading
from pathlib import Path

from mflashkv.host import HostStorage
from mflashkv.proxy import serve

run = Path(os.environ["MF_RUN"])
spec = dict(
    index=0, qid=2, writable=True,
    first_block=int(os.environ["MF_FIRST_BLOCK"]),
    block_count=int(os.environ["MF_BLOCK_COUNT"]),
)
socket_path = str(run / "queue.sock")
config = dict(
    **spec, socket_path=socket_path, backend_name="mflashkv",
    module_path="mflashkv.hicache", class_name="MFlashKVStorage",
    interface_v1=1, dp_size=8, active_dp_rank=0,
    metrics_file=str(run / "hicache-{rank}.jsonl"),
)
(run / "hicache.json").write_text(json.dumps(config), encoding="utf-8")
stop = threading.Event()
for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, lambda *_: stop.set())
with HostStorage(library="build/host/libmflashkv_host.so", **spec) as storage:
    serve(storage, socket_path=socket_path, stop=stop, **spec)
PY
```

The owner serializes requests on one DRAM queue. Keep it running across worker
restarts. A single active worker can instead open the queue itself by omitting
`socket_path` and supplying an absolute `library` path in the JSON. That worker
needs raw device access and exclusive ownership of the QID.

## Attach the backend

In another shell, set `MF_RUN` to the printed directory and expose the Python
package as above. Use an existing Bash array `MODEL_ARGS` for the model and
parallelism settings. Remove `--disable-radix-cache`, the external linker and
duplicate cache flags. The example assumes DeepSeek V4 with TP8 and DP attention
over eight ranks. The backend requires attention TP1, PP1 and attention CP1.
Budget host memory across all ranks.

```bash
test -S "$MF_RUN/queue.sock" && \
python -m sglang.launch_server "${MODEL_ARGS[@]}" \
  --page-size 256 --enable-hierarchical-cache --enable-cache-report \
  --hicache-ratio 2 --hicache-write-policy write_through \
  --hicache-io-backend direct --hicache-mem-layout page_first_direct \
  --hicache-storage-backend dynamic --hicache-storage-prefetch-policy wait_complete \
  --hicache-storage-backend-extra-config "@$MF_RUN/hicache.json"
```

Set `dp_size` to the actual attention DP size. With `active_dp_rank=0`, DP0 owns
the full extent and other ranks skip storage. Omit `active_dp_rank` for equal
partitions of `floor(block_count / dp_size)` blocks. All clients pass the same
global extent to the proxy. Each worker has a private in-memory index keyed by
prefix hash and pool. Route repeated prefixes to the same rank. Detaching,
clearing the index or restarting a worker loses its entries.

DeepSeek V4 uses zero-byte logical KV anchors through v1. The v2 pools carry
C4, its indexer, C128, SWA and compression states as configured by SGLang.
Restoring a prefix requires contiguous full-page hits and matching trailing
windows. Physical pages are zero-padded to 4 KiB and checked with CRC32.
Use the optional per-rank JSONL log to distinguish `exists`, `set` and `get`.
For an isolated replay, wait for the writes, evict the prefix from L1 and L2
while keeping the backend attached, then repeat the request on DP0. Check
physical `get` records with positive `hits` and `blocks` alongside the request's
`meta_info.cached_tokens_details.storage` and compare output tokens on replay.
A logical anchor or an aggregate cache hit alone cannot establish an SSD read.

## Direct HBM prefetch

This experimental path targets the 0.5.18 DeepSeek V4 hybrid controller with
`page_first_direct`, DP attention, one active DP rank, and one SSD. The native
tree tries HBM and DDR first. For a storage hit,
[DirectStorage](../python/mflashkv/hicache_direct.py) gathers a group of
physical pages into HBM. A HIP kernel verifies the CRC32 of each padded page.
The backend mirrors the useful bytes into the allocated DDR slots while
checking the CRC. Both operations finish before reporting success. An
in-process hook on `HybridCacheController._l2_load_transfers` supplies HBM
sources to the original load stream. A single HIP launch scatters all eligible
rows, including the mapped draft layers. SGLang still orders the layer events.
The hook delegates unchanged for controllers without this backend. This uses
private version-specific methods and needs retesting on SGLang upgrades.

The DDR mirror keeps the tree valid if a prefetch is canceled or a staged
batch is evicted. A host allocation is still required. The direct path
therefore saves the second H2D load on a staging hit but does not eliminate
host storage. Stage entries are single-use and invalidated on host writes,
slot release or reset. Unsupported transfers keep using their host pages.
The staging limit bounds retained batches, excluding in-flight copies, the
incoming read and allocator overhead.

Build from the repository root. Run the scatter test on an available HCU
before opening the target.

```bash
make -C src/hcu LOCAL_ONLY=1 ARCH=gfx938 DEPTH=1024 torch-bridge hicache-scatter
export MF_HCU_LIB="$PWD/build/hcu-local/gfx938/d1024"
python tests/hcu/hicache_scatter.py --library "$MF_HCU_LIB/libmflashkv_scatter.so"
```

Provision QID 1 on the active worker's HCU, QID 2 for the CPU writer and,
optionally, QID 3 for in-process DDR gather reads. For that three-queue
configuration use `hbm=1 queue_count=3 dram_qids=2,3` with local KFD. The
HBM registration owner must stay alive until the model exits. The active
model process needs the local target device and `CAP_SYS_RAWIO`. Grant these
only in an isolated, trusted runtime. The read-only flag is an API contract,
not a hardware access boundary. Keep the proxy-only configuration for
untrusted workers.

With the QID 2 proxy running, create a separate configuration before launch.
All library and trace paths must be valid **inside the worker**.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

run = Path(os.environ["MF_RUN"])
lib = Path(os.environ["MF_HCU_LIB"])
cfg = json.loads((run / "hicache.json").read_text())
cfg.update(module_path="mflashkv.hicache_direct", class_name="DirectStorage",
           library=str(Path("build/host/libmflashkv_host.so").resolve()))
cfg["direct"] = dict(
    device=0, qid=1, route="direct", host_read_qid=3,
    library=str(lib / "libmflashkv_torch.so"),
    scatter_library=str(lib / "libmflashkv_scatter.so"),
    min_bytes=0, max_bytes=128 << 20, trace=str(run / "direct.jsonl"),
)
(run / "direct.json").write_text(json.dumps(cfg))
PY
```

Use `"@$MF_RUN/direct.json"` for the extra config. Remove `host_read_qid` if
only QIDs 1 and 2 exist. To reproduce the in-process CPU control set
`route="host"` with QID 3 configured. A private optional `route_file` with
one word (`direct` or `host`) overrides the route for paired experiments.
Switch only between quiescent requests. The size thresholds apply per group
of pools. A small group can use QID 3, while unsupported or oversized groups
use the regular CPU transport. Direct I/O errors retry through that transport
with CRC checks. Look for `fallback` events. Count `direct` events once per
group, then confirm the subsequent `load.device_bytes` for actual HBM scatter.
Per-pool elapsed times overlap for grouped transfers.

### Cache write policy

For a disposable, recomputable cache, the QID 2 owner can opt into
`HostStorage(..., write_mode="normal")`. In this mode the SSD can acknowledge
data in volatile storage. Call `storage.flush()` after draining submissions
and before closing the owner, including on orderly error exits. An explicit
flush only covers prior completed writes. Keep the default `"fua"` when
per-command durability is required. Neither mode makes the in-memory KV
directory persistent.

## Shutdown and recovery

Stop request admission, wait for outstanding requests and drain background
transfers before shutting down the workers. In particular, a worker with zero
active requests can still be copying host pages for backup. Freeing its pool
at that point can interrupt a write. For a controlled test with known fresh
prefixes, check every physical pool's successful page counts and the expected
number of completed logical KV writes in the JSONL log. The backend cannot
drain work still queued inside SGLang. Stop the workers before sending
SIGTERM to the proxy. Closing the owner retires the QID until controller
reinitialization. A timeout or failed write can leave partial data even with
per-command FUA. Stop I/O and inspect failures before reusing the range.
Follow the target shutdown procedure for all queues, restore the native driver,
verify the SSD identity, then restore, flush and independently verify any
original data and guards. Neither cache eviction nor process shutdown erases
cached bytes or restores a backup.
