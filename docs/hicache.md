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
windows. Physical pages are zero-padded to 4 KiB. Writes record a CRC32 for each
padded page. Host reads always check this value. Direct reads check it by default.
Use the optional per-rank JSONL log to distinguish `exists`, `set` and `get`.
For an isolated replay, wait for the writes, evict the prefix from L1 and L2
while keeping the backend attached, then repeat the request on DP0. Check
physical `get` records with positive `hits` and `blocks` alongside the request's
`meta_info.cached_tokens_details.storage` and compare output tokens on replay.
A logical anchor or an aggregate cache hit alone cannot establish an SSD read.

## Direct HBM prefetch

This experimental path targets the 0.5.18 DeepSeek V4 hybrid controller with
`page_first_direct` and DP attention. A single active DP rank can use one SSD
or [four striped SSDs](#four-way-striping). The striped layout also supports
[multiple active DP ranks](#eight-dp-ranks-on-four-ssds). The native
tree tries HBM and DDR first. For a storage hit,
[DirectStorage](../python/mflashkv/hicache_direct.py) gathers a group of
physical pages into HBM. The backend mirrors the useful bytes into allocated
DDR slots before reporting success. By default, it verifies each padded page
against the CRC32 recorded at write time. An in-process hook on
`HybridCacheController._l2_load_transfers` supplies HBM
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

### Optional compute kernels for control messages and DDR mirroring

The synchronous read API already uses a dedicated HIP stream. A separate
stream allows overlap but cannot guarantee when a HIP memory copy runs.
On the tested HCU stack a queued metadata copy sometimes waited for the
current Decode forward to finish. Pinning the buffer alone shifted the
wait to the stream synchronization.

Rebuild both `torch-bridge` and `hicache-scatter` from this tree for the
target HCU. Before starting the model, opt in with

```python
cfg["direct"].update(metadata_mode="kernel", mirror_mode="kernel")
```

Each option defaults to `"copy"`. To isolate the effects, enable one
option at a time using the same requests and the same prefetch window.

- `metadata_mode="kernel"` stages read descriptors and completion records
  with small kernels on the caller's stream. Each HCU queue owns about
  2.75 MiB of mapped, coherent host memory. This mode requires the new
  bridge entry point. It also works on a standalone `HcuStorage` reader.
  Writes retain their original copy and durability behavior.
- `mirror_mode="kernel"` uses a private, reusable DDR staging buffer.
  The HCU copies useful bytes into that buffer. If verification is enabled,
  it also computes CRC32 over each padded page. After synchronization and
  any requested checks, the CPU publishes the bytes into HiCache slots.
  The final CPU copy lets this path work with pageable pools. A missing
  mirror entry point or implicit default stream selects the copy path.
  The direct read trace reports the actual `mirror_mode`.

The mirror adds up to `max_bytes` of locked host memory plus 68 bytes per
4 KiB of capacity in both host memory (rounded up to a page) and HBM.
For a 128 MiB limit and four SSD queues, budget about 141.2 MiB of extra
locked memory per rank for both options and about 2.13 MiB of extra HBM.
Reserve adequate memlock headroom and close the backend to release it.
The SSD payload still lands in HBM and DDR retains its cache copy.

Validate on an idle device with the scatter test above and
`make -C src/hcu LOCAL_ONLY=1 ARCH=gfx938 DEPTH=1024 test-torch-metadata`
for the tested architecture. Check the end-to-end prefetch time, including
CRC and the DDR mirror, as well as TTFT and output throughput. A faster
descriptor upload alone does not establish a serving improvement.

### CRC on direct reads

The boolean `direct.verify_crc` defaults to `true`. Omit this field or set it
to `true` to verify each padded page on direct SSD-to-HBM reads with either
mirror mode. Successful checked reads report `crc_checked=true` and
`crc_ok=true`. For service validation, use a fresh cache so the requests
exercise the SSD path. Existing HBM and DDR hits bypass the SSD read check.

To measure CRC overhead in a controlled test, explicitly disable verification
before startup. A successful NVMe completion alone cannot detect a stale or
incorrect KV page. Unchecked data can propagate to both HBM and DDR.

```python
cfg["direct"]["verify_crc"] = False  # use false in JSON for this test only
```

Unchecked direct reads record `crc_checked=false` and `crc_ok=null`.
Writes still compute page checksums for future validation. Host reads and
host retries always validate the payload. NVMe status checks, address bounds, stream completion
and DDR mirroring remain enabled. The kernel mirror needs the updated scatter
library to skip CRC. With an older library, unchecked reads use the copy mirror.

### Four-way striping

The stripe adapter maps a logical 4 KiB block `b` to member `(b // 16) % 4`
and member-relative block `(b // 64) * 16 + b % 16`. Each member owns a
separately reserved 64 KiB-aligned extent. The member list order defines the
mapping for the entire lifetime of the directory. There is no redundancy.
If a member fails, discard failed reads and rebuild missing cache entries from
the model. Retrying through the CPU still needs the same members.

Rebuild both native libraries together with the Python package. For a
single active DP rank on each SSD,
provision the three QIDs described above, keep a registration owner alive,
and give its QID 2 proxy a distinct private socket. To use in-process writers
instead, omit all four socket paths. Never mix proxy and local writers.

Starting with the direct configuration above, supply the four validated
reservations in stripe order. Each tuple in `reservations` contains the
target controller index, first physical 4 KiB block, usable block count
and worker-visible socket path. The per-member ranges must match the
respective proxy configurations.

```python
assert len(reservations) == 4
members = [
    dict(index=i, first_block=first, block_count=count, socket_path=str(sock))
    for i, first, count, sock in reservations
]
cfg.pop("socket_path", None)
usable = min(m["block_count"] for m in members) // 16 * 16
cfg.update(stripe_members=members, index=members[0]["index"],
           first_block=members[0]["first_block"], block_count=4 * usable)
cfg["direct"].update(read_mode="shuffled", route="direct", host_read_qid=3)
```

The top-level block count limits the logical cache. `direct` issues a
windowed gather with one CTA per active member. The addresses already refer
to the correct positions in the destination tensor. `host` uses independent
CPU queues with disjoint destinations. Writes compact the consecutive
portion for each member and wait for all active writers before reporting
success. A partial write invalidates the complete key.

For a controlled comparison, cap the logical block count at `usable` and
configure a private `direct.route_file`. The four selections are
`single-direct`, `single-host`, `stripe-direct` and `stripe-host`.
Single mode uses member zero. Stop new requests, drain outstanding work,
flush the SGLang cache and clear the storage directory before atomically
changing the file. The first access pins the layout until the next clear.
The optional trace reports `layout` and `disk_blocks` in member order.

### Eight DP ranks on four SSDs

Use the same four reservations and socket paths on every worker. For each
SSD, configure the local KFD target with `hbm=1 queue_count=9 dram_qids=9`.
Start [one HBM owner per SSD](../target/README.md) with the following mapping
and keep it alive through worker shutdown. Wait for all four owners to be ready.

```bash
target/target_hbm_hip --multi "$INDEX" 0:1 1:2 2:3 3:4 4:5 5:6 6:7 7:8
```

Start one CPU proxy per SSD using QID 9, that member's full reserved range
and its private socket. Only the four proxies open the DRAM queues. Workers
share them for writes and CPU fallback reads. Each worker claims one
read-only HBM QID per SSD. All workers must see the same ordered HCU list.
For this example the owners see the same list as the workers.

Starting with the striped configuration above, apply these changes before
launching the model. Use one shared configuration file for all eight ranks.

```python
cfg.pop("active_dp_rank", None)
cfg.update(dp_size=8, qid=9, block_count=4 * usable,
           metrics_file=str(run / "stats-{rank}.jsonl"))
direct = cfg["direct"]
for key in ("device", "qid", "host_read_qid", "route_file"):
    direct.pop(key, None)
direct.update(devices=list(range(8)), qids=list(range(1, 9)), route="direct",
              trace=str(run / "direct-{rank}.jsonl"))
(run / "direct-dp8.json").write_text(json.dumps(cfg))
```

Use `"@$MF_RUN/direct-dp8.json"` for the extra config. The lists map
attention DP rank to visible device and to per-SSD QID. Each list must
contain one distinct entry per rank. The writer QID must be separate.
If logging is enabled, include `{rank}` in the trace and metrics filenames.
The trace's `open` event reports the device, QID and logical partition.

To compare host and direct reads on the same running server, provision
both sets of readers **before** starting the owners or workers. For each
SSD use `hbm=1 queue_count=17 dram_qids=9,10,11,12,13,14,15,16,17` in
place of the nine-queue configuration above. Keep the HBM mapping and
the shared writer on QID 9. Add the following settings before saving
the configuration file.

```python
route = run / "route"
route.write_text("stripe-host\n")
direct.update(host_read_qids=list(range(10, 18)), route_file=str(route))
```

Each rank claims one extra read-only DRAM queue per SSD. The optional
`direct.host_read_qids` list must contain one QID per rank, starting at
2 or higher, without duplicates or overlap with the HBM or writer QIDs.
The trace's `open` event reports that rank's DRAM read QID in `host_qid`
or null if absent. The host path gathers stripes into DDR before HiCache
loads them onto the device. The direct path uses HBM staging and retains
a DDR mirror. Keep the default `direct.verify_crc=true` for identical CRC
coverage on both paths during service validation. To switch between test groups,
drain all ranks and pending backups, flush the instance's cache and clear
its storage directory, then atomically replace `route` with a file containing
`stripe-direct` or `stripe-host`. Keep the queues open across groups.
Check the per-rank `host` and `direct` events and reject a comparison if
either group logged a fallback or used the wrong route.

Each rank owns `capacity = block_count // dp_size` consecutive logical
blocks beginning at `rank * capacity`. Stripe the **global** logical offset
across the four members. Any remainder at the end stays unused. Partition
checks apply to both read paths and to writes. The raw queues and sockets
still address whole member extents, so all participants must be trusted.
The directory, LRU, HBM staging and per-member worker threads are local to
each process. Clearing one rank leaves other workers' entries intact.
Drain all ranks and clear every directory before changing the layout or
reassigning ranges. Stop all model workers before flushing and stopping
the four CPU queue owners.

Send distinct conversations across attention DP ranks. Route a follow-up
to the same rank as its history, for example with `routed_dp_rank` in a
native SGLang generate request. The directories are independent. Replaying
all requests on rank zero only exercises one reader per SSD even with
eight ranks configured.

### Optional bounded HiCache prefetch

The tested SGLang 0.5.18 tree starts prefetching at enqueue. At high
concurrency a completed host insertion may be evicted before admission.
For this specific scheduler, the optional overlay below moves the start of
storage prefetch to the priority-ordered front of the waiting queue.
It counts both in-flight and completed requests until admission and does
not hold additional cache locks. It retains the existing wait-complete
check and all KV capacity checks. Use an isolated server with ordinary
cache mode, FCFS scheduling, DP attention and attention TP size one.

```bash
python examples/hcu/hicache_window_overlay.py "$SRT_DIR" "$RUN/overlay"
export MFLASHKV_PREFETCH_WINDOW=2
```

Use the installed `sglang/srt` directory as `SRT_DIR` and an unused output
path. The generator validates the four source edits and writes only under
the output path. Bind each generated file read-only over its corresponding
relative path in the test container's `sglang/srt` directory. Make the
matching `python/mflashkv` package visible on every worker's Python path.
The generator relies on this particular scheduler implementation. Inspect
the generated diff before applying to another version.

Leave the variable unset or use zero for the original launch timing.
Two requests per rank is an experimental starting point, not a universal
optimum. A smaller window may leave bandwidth unused or let a prefix leave
the SSD directory before lookup. To audit a replay, optionally set
`MFLASHKV_REPLAY_TRACE` to a private path ending in `events-{pid}.jsonl`.
The file includes request IDs, node IDs, admission outcomes and host frees,
so use non-sensitive replay IDs. `MFLASHKV_REPLAY_POLICY` optionally names
a test-only file containing `baseline` or `optimized` for A/B runs with a
positive window. Change it only after requests and storage work have drained.
Remove the four mounts and these variables to return to the original code.

### Cache write policy

For a disposable, recomputable cache, the CPU writer can opt into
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
