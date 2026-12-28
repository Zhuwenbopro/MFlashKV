# DeepSeek V4 HiSparse device-managed C4 storage

The optional `hcu_memory` backend moves the per-layer C4 refill path to HIP. It targets the pinned SGLang 0.5.18 HCU image supported by `hisparse_tiered_overlay.py`. It uses a separate generated overlay. The existing eager CPU reference, physical synchronous bridge and HiCache remain unchanged.

## Ownership and replay

HiSparse owns the HBM hot slots, device LRU, TopK indices and output mapping. Its native swap kernel runs with IO skipped internally, writing the source handles, destination slots and counts into persistent device tensors. The debug skip-IO flag must remain off. HiSparse passes these tensors and the dynamic real request count to `DeviceC4HostPool.fill_misses`. This call enqueues five kernels on the current PyTorch stream.

1. `classify` validates active entries, copies DDR hits into the old plan's destinations, and groups missing slots by (logical page, 4 KiB block). It ignores padding even when the old plan contains stale indices.
2. `recency` updates a separate per-layer DDR LRU in last-occurrence order. Pages outside the surviving working set bypass promotion. Hits are copied before any victims can be reused.
3. `fetch` reads distinct packed blocks from a mapped pinned host allocation into HBM scratch. Its grid is fixed for the graph bucket. Only the device reads the number of queued blocks.
4. `check_and_fill` verifies each CRC32, installs surviving blocks in DDR, then scatters all corresponding values and scales into the HBM locations chosen by HiSparse.
5. `enforce` resets the queue length. A sticky error traps the worker before attention can observe partial output. Only fault-injection tests disable the trap and inspect the latch directly.

The storage call does not read device values into Python. Capture records launches with stable addresses. Each replay consumes fresh indices and counts. The graph owner must retain the pool, all plan tensors and the destination buffers until the last replay finishes. A single pool uses shared scratch. Never overlap two fills on different streams.

Page allocation, admission, prefill staging, decode append, preload, release and telemetry are lifecycle operations outside the captured forward. Keep them ordered with replay. The overlay fences staging against both the producer and schedule streams, and preserves the coordinator's backup event dependency. Release waits before recycling a handle. Each new generation is claimed on device. The model is served with colocated prefill and decode, PP=1, no speculative decoding and shared-index prefetch disabled.

## Layout and capacity

A C4 row contains 64 compressed entries and occupies 37,440 bytes in native layout. The packed backing has 10 blocks of 4096 bytes per layer per logical page. A full block has seven 576-byte values followed by seven 8-byte scales. Offset 63 has its own tail block. DDR tracks a ten-bit valid mask per cached row. Writers reserve a separate native row for each active open page. The packed mirror of an open row is private scratch until seal. Checksums are computed at seal, so they detect subsequent corruption.

For 21 C4 layers, a DDR arena budget of 128 MiB or 256 MiB yields 170 or 341 rows per layer, including writers. The overall host allocation also includes a separate pinned MemorySSD extent of `logical_pages * layers * 10 * 4096` bytes. The SSD budget is an upper bound. HBM contains metadata and a bounded staging allocation of `max_requests * top_k * 4096` bytes. MemorySSD verifies routing and data correctness. It neither saves physical host RAM nor models NVMe latency.

## Build and verification

Run from the repository root in the experiment image. Select the appropriate device architecture.

```bash
export PYTHONPATH="$PWD/python:$PWD/examples/hcu:$PYTHONPATH"
export MFLASHKV_SGLANG_SRT=/usr/local/lib/python3.10/dist-packages/sglang/srt
make -C src/hcu hisparse-device BUILD="$PWD/build/c4" ARCH=gfx938
export MFLASHKV_C4_DEVICE_LIB="$PWD/build/c4/libmflashkv_c4_device.so"
export MF_CRC4K_HIPCC=/opt/dtk/bin/hipcc
python -B -m unittest discover -s tests/hisparse -v
overlay=$(mktemp -d)/device
python -B examples/hcu/hisparse_device_overlay.py "$MFLASHKV_SGLANG_SRT" "$overlay"
python -B tests/hisparse/smoke_device_pool.py
python -B tests/hisparse/smoke_device_swap.py --overlay-dir "$overlay"
```

For the full service bind-mount the four generated files read-only at the corresponding relative paths in the image's srt directory. Mount the absolute library and Python paths inside the container. Start with the model recipe and these additional settings.

```bash
export SGLANG_DISABLE_HISPARSE_PREFETCH=1 SGLANG_DEBUG_HISPARSE_SKIP_IO=0
export SGLANG_LOG_DECODE_GRAPH_KEY=1
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=0 SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
extra=(--enable-hisparse --disable-radix-cache --page-size 256
       --kv-cache-dtype fp8_e4m3 --cuda-graph-backend-prefill disabled
       --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 3 4
       --hisparse-config '{"top_k":512,"device_buffer_size":1024,"host_to_device_ratio":2,"swap_in_block_size":256,"mflashkv":{"backend":"hcu_memory","ddr_budget_mib_per_dp":128,"ssd_budget_mib_per_dp":1024}}')
```

Verify the live graph config and the target worker's actual replay log during the measured wave. Check output IDs and counters after release. Counts are cumulative per worker, including warmup, short preload and any extra scheduled decode work.

## Separate cross-layer study

Use the eager A/B overlay with the CPU memory reference for locality sampling only. Generate a fresh overlay with `python -B examples/hcu/hisparse_locality_overlay.py "$paired" "$locality"`. Enable `MFLASHKV_AB_TRACE_DIR` and send one wave with request IDs starting with `local-`. Run `python -B examples/hcu/hisparse_locality.py "$trace" --out analysis`. Each comparison is between two C4 layers at the same request and decode step, using request-relative compressed positions. This study freezes observed demand when estimating the effect of changing the block layout. It cannot predict a new DDR eviction sequence or physical SSD performance.

## Physical storage boundary

No SSD, driver, raw block device or file is opened by this backend. A physical path must replace mapped backing reads with device submission and completion, order DMA before CRC and scatter, and separately implement committed writes. The existing synchronous PyTorch bridge drains the stream and checks completions on the CPU, so it is unsuitable inside capture.
