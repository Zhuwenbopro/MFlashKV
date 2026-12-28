# SSD target configuration

The `mflashkv_target.ko` module manages the NVMe controller directly and needs exclusive access to an offline device. Before takeover, run `getconf PAGESIZE` on the SSD host and confirm it reports 4096. Verify the PCI bus, device and function (BDF), serial number and all namespaces on the controller. Check for active mounts, swap and other users, and record the native driver binding. Unbinding the native driver removes filesystem access through this controller. For the effects of takeover, writes and driver restoration, see [SSD access while the target module is active](../README.md#ssd-access-while-the-target-module-is-active).

For this HCU backend, see the [IoLink API and examples](../API_IOLINK.md) and [build instructions](../README.md#hcu).

## Shared controller parameters

| Parameter | Behavior |
|---|---|
| `bdfs`, `serials` | Entries at the same index identify one controller. The module accepts up to eight PCIe NVMe controllers and uses namespace ID (NSID) 1. |
| `vendor_ids` | Optional filter for all selected controllers. Omit it to allow any NVMe vendor, or supply up to 16 comma-separated PCI vendor IDs at module load. For example, `vendor_ids=0x144d,0x1cc4` allows only those two vendors. |
| `queue_depth`, `queue_depths` | The default depth is 256. Use the per-QID list to override individual depths. `queue_count` selects 1–160 NVMe I/O queue pairs per controller (default 160). The controller must support that count and the maximum configured depth. |

Each NVMe QID serves one initiator. The default verbs build supports local CUDA or HIP access and RoCE from CUDA, HIP or MUSA. `TRANSPORT=local` omits the verbs dependency. All builds use `target_ctl stop INDEX` after the initiators exit. Endpoint files contain access keys and must stay private.

All transports allocate DRAM data slots in physically contiguous 1 MiB chunks, preferring the SSD's NUMA node. Each chunk has one SSD DMA mapping and holds 256 consecutive 4 KiB slots. Queue memory is sized separately for each QID. Setup returns `ENOMEM` if a contiguous allocation fails and `EOPNOTSUPP` if the SSD mapping requires host synchronization.

| | CUDA, HIP and MUSA / verbs | Ascend / URMA |
|---|---|---|
| Build | `make target TRANSPORT=verbs` | `make target TRANSPORT=urma` |
| `hca` | `mlx5` RoCEv2 NIC on the SSD host | CPU URMA device that exports all target segments on the Ascend host |
| Endpoint selector | `gid_index` and `port` on that NIC | `urma_eid` on that CPU device |
| Queues and data slots | DRAM or GPU HBM. Use DRAM for MUSA. | DRAM at queue depth 256 for the AIV initiator |
| Connect | `target_ctl prepare`, exchange peer files, `target_ctl connect` | `target_ctl prepare-urma`, open the exported endpoint on the same host |

## CUDA and HIP / local

A trusted initiator with `CAP_SYS_RAWIO` claims one QID per open file. A different QID of the same controller can serve a RoCE initiator when verbs is enabled. Close all local links before stopping the controller. The doorbell mapping covers whole PCI BAR pages, which may include neighboring QIDs. The target owns the SSD DMA mappings for its DRAM or HBM slots. See the [local SSD example](../API_IOLINK.md#local-ssd) for setup and teardown.

With DRAM staging, the target maps all data slots in order into one virtual address range. CUDA registers that range once per link and maps the queues separately. HIP does the same with `hipHostRegister`.

### HCU local KFD

On DTK systems with the vendor KFD peer API, use the same local Target, HIP owner and application calls. Set `MF_SITE_DIR` to the absolute directory containing `hycu_peer.h` and `hycu.symvers` matching the loaded driver. The private headers stay outside the repository. Build the module and its owner together.

```sh
make target-hbm-hcu TRANSPORT=local KFD=1 MF_SITE_DIR="$MF_SITE_DIR"
make -C src/hcu read-hbm-mq LOCAL_ONLY=1 DEPTH=1024
```

Use the exclusive-controller checks above. For the read-only test, configure one offline SSD with `hbm=1 queue_count=4 queue_depth=1024 queue_depths=256,512,1024,1024`. Use the same visible HCU as device 0 in both processes. Run `target/target_hbm_hip 0 0 1 2 3 4` and wait for four KFD bindings and `HBM READY`. Keep the owner alive until every link closes. The driver creates each hardware queue pair on claim.

The owner allocates uncached HBM per QID. KFD maps it for the selected SSD. The driver checks all DMA segments against that HCU's BAR0 and requires contiguous SQ and CQ ranges. Unsupported mappings fail without a DRAM fallback. The SSD accesses the I/O rings and slots in HBM. The HCU moves each page between a slot and the application buffer in HBM. Host memory still holds control metadata and NVMe admin queues. This option is local only.

The [hardware test](../tests/hcu/read_hbm_mq.hip) requires an authorized, zero-filled 1 GiB window on index 0. Express the start as an absolute decimal 4 KiB block number. Without the last two arguments it only probes the selected HCU.

```sh
build/hcu-local/gfx938/d1024/read_hbm_mq "$HCU_BDF" --read-zero-1g "$FIRST_4K_BLOCK"
```

The test fills application pages and HBM slots with distinct nonzero values before each round. It checks both on the HCU and returns only status and counters. After the client exits, stop the owner with SIGTERM. It calls STOP and waits for the controller to quiesce before freeing HBM. Confirm successful shutdown before unloading the module and restoring the native driver. A revoked mapping or unverifiable release retains the module for recovery.

#### HBM and DRAM queues on the same SSD

For a local KFD build, use `hbm=1 queue_count=2 queue_depth=1024 dram_qids=2` to place QID 1 in HBM and QID 2 in host DRAM. Each queue has its own SQ, CQ and 4 KiB data slots. The comma-separated `dram_qids` list applies to every configured controller. Entries must be unique and in the range 2 through `queue_count`. The module rejects overrides without `hbm=1` or without KFD before taking over any SSD. Omitting the list preserves the uniform memory mode.

On target index 0, check both QIDs and start the owner for QID 1 on visible HIP device 4.

```sh
target/target_ctl query 0 1
target/target_ctl query 0 2
target/target_hbm_hip --multi 0 4:1
```

Expect `buffer=hbm` and `buffer=dram`, respectively. The DRAM queue exists at startup, so both queries initially report `created_qps=1 initialized_qps=2`. The HBM queue is created when its client claims it. The equivalent single-device owner command is `target/target_hbm_hip 4 0 1`. Omitting the QID list selects all HBM queues. An explicitly requested DRAM queue fails validation before the first KFD binding.

After `HBM READY`, each client uses a separate target file and checks `MFLASHKV_LOCAL_QUERY` before `MFLASHKV_LOCAL_CLAIM`. Only the HBM client gets an IPC handle. The DRAM client maps the queue and data regions described in [local_uapi.h](../include/mflashkv/local_uapi.h). Both clients map the doorbell region. A DRAM slot is temporary and can be reused after a completed I/O's payload has been consumed. Both queues access the same namespace, so coordinate write ranges and cache ownership between clients.

Stop submissions on **both queues**, drain outstanding work and release all client mappings and files before signaling the owner. A closed client QID stays retired until controller reinitialization. KFD revocation affects the entire SSD. Treat incomplete operations on either path as failed and keep the owner alive until STOP succeeds.

Run `make -C target test-local` for CPU-only queue policy, QUERY, CLAIM and mapping checks. `make test-hcu` also exercises mixed queue selection in the HIP owner.

#### Multiple HCUs on one controller

Run one owner per controller. All KFD registrations for that controller must share the same process and open target file. With `hbm=1 queue_count=8 queue_depth=1024` on an offline controller at target index 0, the following owner allocates one queue pair per visible HCU.

```sh
target/target_hbm_hip --multi 0 0:1 1:2 2:3 3:4 4:5 5:6 6:7 7:8
```

Each `GPU:QID` uses a zero-based HIP device ordinal in the owner's visibility list and a one-based controller QID. A GPU may appear several times with distinct QIDs. Check the PCI addresses in the `KFD HBM` lines and wait for `HBM READY` before opening any links. Each client claims its assigned QID on the matching physical HCU. A client restricted to one visible HCU uses its own ordinal 0. The local link checks the GPU UUID before claiming the queue.

**QIDs isolate queue state and staging slots only.** They share the SSD namespace. The client assigns disjoint write ranges in 4 KiB blocks with `LocalLinkOptions::first_block` and `block_count`. A zero count covers the remaining range. For cross-device verification, finish all writes and flushes before reading another card's blocks. Plan the read ranges in advance and enforce write bounds in the application if a link spans several regions. Back up the authorized test extent and its guards before takeover.

Drain all streams and close every client link before sending SIGTERM to the owner. It retries controller STOP while links are in use and frees allocations on their respective HCUs only after STOP succeeds. Keep the owner alive if shutdown stalls. After it exits successfully, unload the target, restore the native driver and verify the data. Restore any original bytes changed by the test and check the saved ranges and guards again.

`make test-hcu` runs the [CPU owner regression](../tests/hcu/hbm_owner.cpp) with simulated HIP allocations and target calls. It exercises queue assignments, invalid plans, partial registration and STOP retries without opening a device.

## CUDA, HIP and MUSA / verbs

The target uses OFED headers by default. Set `OFED=` to build against in-tree verbs headers. Supply `hca` (or `ssd_hcas`) and `gid_index` at module load for RoCE. Local access also works with both parameters omitted. `port` defaults to 1. On the initiator, CUDA and MUSA callers select the HCA and GID index. HIP callers select the HCA and rocm-xio chooses the GID on port 1.

| Parameter | Behavior |
|---|---|
| `path_mtu`, `traffic_class` | Set an MTU limit of 256, 512, 1024, 2048 or 4096 bytes. The default, 0, uses the local active MTU. CUDA and MUSA use the smaller of the initiator and target limits. HIP uses the initiator port's active MTU and rejects a lower target limit. Traffic class defaults to 0. |
| `rd_atomic` | Number of outstanding RDMA Read or Atomic operations per queue pair, from 1 to 16. Configure the same value on both ends. |
| `hbm` | The default, 0, places queues and data slots in DRAM. With `hbm=1`, import GPU DMA-BUFs on the SSD host for each QID in use. The SSD, NIC and GPU must support PCIe peer DMA on that platform. |

ABI version 6 carries the path MTU in a previously reserved field. Update both ends together and export fresh endpoint files. These files contain RDMA addresses and access keys for the connection. Transfer them over a controlled channel between the two hosts participating in the handshake. [Endpoint format](../include/mflashkv/target_uapi.h)

The verbs target maps each DRAM chunk for the RNIC and registers the chunks together as one data memory region.

For the verbs target, both `target_ctl prepare` and `target_ctl query` create endpoint files with mode 0600. If the QID was successfully prepared but the file write failed, export its current endpoint with `target_ctl query INDEX QID NEW_FILE`.

### Verbs target with HBM

For GPU-backed queues and slots, build with `make target-hbm` and add `hbm=1` when loading the module. Run `target/target_hbm "$TARGET_GPU" 0 1` for QID 1 or omit the QID list to select all initialized queues on controller 0. Wait for `HBM READY` before opening the links. Local HBM access uses CUDA IPC on that GPU. For an AMD GPU, build with `make target-hbm-hip` and run `target/target_hbm_hip` with the same arguments; local access then uses HIP IPC. A DMA-BUF supplied without an IPC handle can serve a RoCE QID. If HBM queue creation times out or receives a mismatched admin completion, stop and reinitialize that controller before creating another queue on it.

## Ascend / URMA

Build against the UBCORE and UDMA headers and symbols from the running kernel. Configure `hca=UDMA_DEVICE urma_eid=EID`. Each queue uses the same CPU device and EID. This backend accepts DRAM allocations and rejects `hbm=1` and per-SSD `ssd_hcas`.

Export each QID to a new file with `target/target_ctl prepare-urma INDEX QID endpoint.bin`. The endpoint carries NVMe geometry, SSD DMA addresses and a UDMA segment EID, extent, token ID and token value. If the file write fails after the queue is prepared, stop and reinitialize the target before preparing that QID again. [URMA endpoint format](../include/mflashkv/urma_uapi.h)

The driver registers the DRAM buffers and `pci_iomap` mappings with UBCORE `non_pin=1` and a kernel context. SQ and payload segments allow reads and writes. CQ allows reads. Each doorbell has a logical extent of four bytes and allows reads and writes. **The hardware grant covers an entire page, including adjacent doorbells.** Give these tokens only to the trusted queue owner. STOP revokes segments before freeing queues or unmapping BAR. If revocation fails, the mappings stay live for recovery.
