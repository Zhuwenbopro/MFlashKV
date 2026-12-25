# IoLink 和 IoBatch

公共头文件为 [mflashkv/hcu.hpp](include/mflashkv/hcu.hpp)。应用使用 `mflashkv::hcu`、`hipStream_t` 和 [共享描述符](include/mflashkv/batch.hpp)。以下函数均由主机调用。前后端的名字和参数请以头文件为准。参考版本 [MiniMax dd5f953](https://github.com/MiniMax-AI/MFlashKV/blob/dd5f95365746e640d414a53e303b31dc27c28cdf/API_IOLINK.md) 的 [HIP 头文件](https://github.com/MiniMax-AI/MFlashKV/blob/dd5f95365746e640d414a53e303b31dc27c28cdf/include/mflashkv/hip.hpp) 提供远端接口。HCU 还提供上游 CUDA 的本地入口 `open_local_link`。

## 接口速查

仅访问本地 SSD 时，打开每条 Link，构造设备上的批描述符，再按需多次提交和完成。结束时同步流、销毁引用这些 Link 的 Graph，再逐条关闭。只编译本地版本时不需要 RDMA 依赖。

| 主机调用 | 场景 | 参数与效果 | 容易出错的地方 |
|---|---|---|---|
| `create_context(opts, &ctx)` | RoCE | 从空指针开始，按 GPU 和 HCA 创建 mlx5 上下文与保护域 | 同一上下文上的主机调用由应用串行化 |
| `register_buffer(ctx, ptr, bytes, &buf)` | RoCE | 给已有设备内存注册 MR，返回 `buf.view` 中的地址、长度和 lkey | 页必须完全位于注册区内，使用与 Link 一致的上下文 |
| `unregister_buffer(&buf)` | RoCE | 注销 MR 并清理注册句柄 | 先等 DMA 完成并解除 Graph 引用，成功后由应用释放显存 |
| `prepare_link(ctx, opts, &link, &peer)` | RoCE | 输入 Target 的 endpoint、SSD 编号与块范围，创建 QP 并输出本端 peer，进入 Prepared | 需把 peer 交给 Target 完成连接 |
| `open_local_link(opts, &link)` | 本地 | 按 GPU、Target 控制器编号和 QID 认领队列，映射门铃及队列资源，返回 Ready 和 `link.device` | 不需要 ctx 或 MR。KFD 路径要求 HBM 管理进程存活 |
| `activate_link(&link)` | RoCE | Target 确认连接后，将 Prepared 切换到 Ready | 本地 Link 及重复激活均返回 `-EINVAL` |
| `query_link_state(&link, &state)` | 两者 | 读取主机生命周期 Empty、Prepared、Ready、Closing 或 RecoveryRequired | 不等待 I/O。同步后另查设备上的 `state.fault` |
| `submit_batches(d_batches, n, stream, op)` | 两者 | 向流提交内核，每条 Link 首次最多发出 `depth - 1` 个 4 KiB 请求 | `op` 为 Read 或 Write。每条 Link 从提交到完成由调用方独占 |
| `submit_write_batches(d_batches, n, stream, policy)` | 本地，RoCE 仅支持 Fua | 选用 Normal、Fua 或 BatchFlush 写入 | 每条非空 Link 独立完成，仍需调用 `finish_batches` |
| `submit_grouped_writes(d_batches, n, stream, policy)` | 本地 | 每条 Link 由一个 512 线程 CTA 分组搬运并提交首波写入 | 三种写策略均可使用，须配对调用 `finish_grouped_writes` |
| `finish_grouped_writes(d_batches, n, stream)` | 本地 | 回收完成项，分组搬运并提交后续波，按策略等待 Flush | 与提交使用同一组描述符，保持流顺序或显式依赖 |
| `finish_batches(d_batches, n, stream, policy)` | 两者 | 在流中处理完成队列、回填结果并继续剩余请求。读策略默认 Fused | 与提交使用同一组描述符和顺序依赖。返回 0 仅表示入流成功 |
| `read_windowed_batches(d_batches, n, stream, window)` | 本地 HBM | 一个内核完成首次提交、回收、补发和排空 | 每条 Link 独占一个 QID，读完后直接检查结果，无须调用 `finish_batches` |
| `close_link(&link)` | 两者 | 停止使用后释放单条链路资源 | 独占模式下已认领的 QID 不能直接重开。归还 Linux 驱动需要单独停止并卸载 Target |
| `close_context(&ctx)` | RoCE | 隔离网卡 QP，清理该上下文的 Link 和注册，成功后将指针置空 | 应用保留载荷内存所有权。清理未成功时保留资源，`-EOWNERDEAD` 要求进程退出 |

## Local SSD

使用 `LocalLinkOptions` 设置 `gpu`、`index`、`qid`、`first_block`、`block_count` 和 `timeout_ns`，再调用 `open_local_link(options, &link)`。默认 Target 设备为 `/dev/mflashkv_target`。每个 QID 单独打开，成功后 `link.transport == LinkTransport::Local`，`link.device` 可用于构造批次。

`first_block` 和请求的 `block_id` 均以 4 KiB 为单位。请求使用相对于该 Link 的块号。`block_count == 0` 表示从起点直到 namespace 末尾。请求地址指向 4 KiB 设备内存，`lkey` 为零。使用方必须保证不同写请求的块不重复，读目标不重叠。

独占离线控制器的准备和释放见 [Target 配置](target/README.md)。只在明确可覆盖的实验盘上使用写示例，写操作绕过文件系统。示例参数与上游 HIP 本地模式一致。

```text
read  --local GPU INDEX QID BLOCK_ID OUTPUT_FILE
write --local GPU INDEX QID BLOCK_ID INPUT_FILE
```

## RoCE

1. 用 `ContextOptions` 传入 `gpu` 和 `hca`，调用 `create_context(options, &context)`。目前支持 mlx5。省略 `provider` 时自动选择 mlx5，其他 provider 返回 `-ENOTSUP`。默认在端口 1 查找 RoCEv2 GID，优先选择 IPv4 映射地址。可显式指定扩展字段 `gid_index`、`port` 和 `path_mtu`。如果 HCA 有多个地址，请核对路由。
2. 在存储端为每个独立 QID 生成 endpoint。把它放入 `LinkOptions.endpoint`，调用 `prepare_link(context, options, &link, &peer)`。通过受控通道将 peer 交回 Target。对端确认连接成功后调用 `activate_link(&link)`。
3. 使用 `register_buffer(context, ptr, bytes, &buffer)` 注册载荷内存。请求的地址及 `lkey` 来自相应的 `buffer.view`。描述符、计数和结果数组无需注册。每个请求页必须完全落在对应注册范围内。
4. `nic_queue_depth` 默认 256，取 128 到 32768 之间的 2 的幂。它控制网卡队列，和 NVMe 的 DEPTH 分开配置。大批量离散请求若超出网卡队列容量会停止提交该波，结果为 NotCompleted。

```text
read  RUN_DIRECTORY GPU HCA BLOCK_ID
write RUN_DIRECTORY GPU HCA BLOCK_ID INPUT_FILE
```

## 批量读写

每条 Link 使用一份 `IoBatch{link.device, {d_items, d_count, capacity}, d_results}`。将各描述符放在连续的设备数组内。参数 `n` 是数组中的 Link 数量，设备端 `*d_count` 才是单条 Link 的请求数。同一执行不能重复使用相同 Link。完整构建可混合本地与远端 Link。每次提交指定一种操作。

```cpp
#include <mflashkv/hcu.hpp>

int enqueue_read(const mflashkv::IoBatch* batches, uint32_t n, hipStream_t stream) {
    namespace io = mflashkv::hcu;
    int rc = io::submit_batches(batches, n, stream, mflashkv::Operation::Read);
    if (rc) return rc;
    return io::finish_batches(batches, n, stream, io::ReadPolicy::Pipelined);
}
```

将操作改成 `Operation::Write` 即可提交逐条 FUA 写。完成函数的可选读策略默认为 Fused。本地两种读策略均按成功 CQE 搬运，RoCE 分别走合并读取和先取 CQ 的路径。完整示例见 [common.hpp](examples/hcu/common.hpp)、[read.cc](examples/hcu/read.cc) 和 [write.cc](examples/hcu/write.cc)。

## 本地写入策略

```cpp
int enqueue_write(const mflashkv::IoBatch* batches, uint32_t n, hipStream_t stream) {
    namespace io = mflashkv::hcu;
    int rc = io::submit_write_batches(batches, n, stream, io::WritePolicy::BatchFlush);
    if (rc) return rc;
    return io::finish_batches(batches, n, stream);
}
```

| WritePolicy | NVMe 数据写 | 成功条件 |
|---|---|---|
| `Normal` | 不设 FUA | 收到成功的写完成项。数据可能仍在 SSD 易失缓存中 |
| `Fua` | 每条写设置 FUA | 逐条等待带 FUA 的写完成，与原接口相同 |
| `BatchFlush` | 不设 FUA | 全部数据波成功后，再等该命名空间的 NVMe Flush 成功 |

一次调用指定一种策略。传入非法策略时非空调用返回 `-EINVAL`。Normal 和 BatchFlush 仅支持本地 Link。若描述符中包含 RoCE Link，该条不发命令，健康链路的容量内结果为 `NotCompleted`。其他本地 Link 独立执行。

BatchFlush 按非空 `IoBatch` 发一次 Flush。例如队深 1024 时，16,384 个请求分 17 波，最后仅追加一条 Flush。两条队列各有一个非空描述符时各发一条，即使它们属于同一命名空间。Flush 不提供跨队列原子性。它使用独立的 CID 和超时，计入 `nvme_submitted` 和相应门铃计数，不增加数据波数 `batches`。发布 SQ 前的 HDP 刷新用于让 SSD 看见命令和数据，无法替代 NVMe Flush。

若有数据波失败或后续波被拒绝，BatchFlush 跳过 Flush，保留具体数据错误和未发请求的状态，将已成功的页改为 `TransportError`。Flush 返回 NVMe 错误时，整批返回该错误的 SC/SCT。Flush 超时或完成项损坏时，整批返回 `TransportError`。BatchFlush 中的数据或 Flush 设备错误会置位 `state.fault`。部分写可能已经生效，不能据此推断原值仍在。

## 本地分组写入

下例将两条独立本地队列的写请求提交到同一个 HIP 流。`batches[0]` 和 `batches[1]` 分别引用独占不同 QID 的设备 Link。单队列时将两次调用的数量都改为 1。

```cpp
int enqueue_two_writes(const mflashkv::IoBatch* batches, hipStream_t stream) {
    namespace io = mflashkv::hcu;
    int rc = io::submit_grouped_writes(batches, 2, stream, io::WritePolicy::BatchFlush);
    if (rc) return rc;
    return io::finish_grouped_writes(batches, 2, stream);
}
```

两个函数都只向流中提交工作。每个内核启动 `n` 个 CTA，每个 CTA 的 512 个线程分成 16 组，每组 32 个线程协作搬运一页 4 KiB 数据。第 `g` 组负责当前波的第 `g`、`g + 16`、`g + 32` 等页。所有线程完成数据与 SQE 写入并执行系统栅栏后，线程 0 刷新 HDP 并敲 SQ 门铃。

首波由提交内核发出，完成内核在上一波排空后复用槽位，按同一方式发出下一波。队深 1024 时，单队列 64 MiB 需要 17 波。BatchFlush 在所有数据波成功后只追加一次 Flush，双队列则各自完成并刷新。提交和完成之间保持请求、计数、源页和描述符有效且不变，等流或事件完成后再检查逐页状态。

分组写只接受本地 Link。即使选择 Fua，RoCE 描述符也不发命令，健康链路容量内的请求返回 `NotCompleted`。其余策略语义和失败处理见[本地写入策略](#本地写入策略)。普通 64 线程写入及 RoCE 写入仍使用原接口。

## 本地 HBM 滑窗读

> **已知限制**：在 HCU 上并发执行四盘滑窗读和双流主机到设备（H2D）拷贝时，曾出现请求返回 `IoCode::Success` 但读出页与参考内容不一致的情况。原因尚未查明。请避免让这两类操作重叠执行。

每盘可以独立入流。例中每盘有两条不同的 Link，各用一个 QID。每条 Link 的设备计数可大于窗口，目标页之间不得重叠。调用方在初始化时建立四条非阻塞 HIP 流，准备好每盘两个连续的设备描述符。

```cpp
// d_batches[d] 指向该盘的两个 IoBatch。所有相关资源保持有效直到各流完成。
int read_four(const mflashkv::IoBatch* const d_batches[4], const hipStream_t streams[4]) {
    int rc = 0;
    for (unsigned d = 0; d < 4 && !rc; ++d)
        rc = mflashkv::hcu::read_windowed_batches(d_batches[d], 2, streams[d], 512);
    for (unsigned d = 0; d < 4; ++d)
        if (hipStreamSynchronize(streams[d]) != hipSuccess && !rc)
            rc = -EIO;
    return rc; // 调用方另查逐请求状态和 Link 故障。
}
```

- 非空批次的 `window` 范围为 1 到 `kMaxWaveRequests`。每条队列实际在途上限取窗口与运行时深度减一的较小值。设备侧计数为零时跳过该 Link。该入口可作为单个节点捕获进 HIP Graph。
- 同一 Link 在流依赖完成之前只能有一个使用者。禁止并发调用、重复描述符及与未完成的普通批次混用。一次滑窗调用结束后，正常 Link 可以接着用原有接口。流之间有数据依赖时由调用者建立事件依赖。
- 提交前检查请求范围和目标地址。非本地 HBM 或无效批次在容量内返回 `NotCompleted`。NVMe 单条出错时该页保留错误状态，其他读继续。传输异常或超过 `timeout_ns` 无进展时，已完成请求保留结果，其余请求返回 `TransportError`，故障 Link 不得继续使用。
- 完成端按 CID 和槽位代次校验已发布的连续前缀。每组成功页拷贝完成后才复用对应槽位，更新 SQ 并执行 HDP 刷新。代次会循环，不能识别跨整周期的任意陈旧完成。

## HIP Graph 和动态请求数

1. 在捕获前打开所有 Link，分配固定地址的 `d_batches`、`d_items`、`d_count` 和 `d_results`。捕获 `enqueue_read` 中的两次入流，实例化一次。写操作另捕获一张图。
2. 保持图中的 `n`、操作类型和读写策略不变。在每次回放前按流顺序更新各条 Link 的请求及设备侧 `*d_count`。设为 0 可跳过这一条 Link。提交到完成之间不能改动请求和计数。
3. 例如四条 Link 的计数可以从 `{67, 131, 0, 0}` 变为 `{1023, 1024, 1025, 1041}`。深度 1024 时，2048 个请求自动分为 1023、1023、2 三波。容量必须足以覆盖实际请求。
4. 等流或事件完成后检查逐请求结果。超时从发布每波命令开始，首波计入两次内核之间的计算和等待时间。捕获失败时结束捕获，丢弃无效图。

## 状态与释放

主机函数返回 0 表示调用成功，失败返回负 errno。提交和完成函数只负责入流。保持描述符、计数、源页和注册有效，等流或事件完成后检查各自的 `results[i]` 和设备端 `state.fault`。

| IoCode | 含义 |
|---|---|
| Pending | 在途请求 |
| Success | 成功，等待流依赖完成后可用 |
| NvmeError | 设备报错，检查 nvme_sct、nvme_sc |
| TransportError | 超时、异常 CQE、网卡错误或已故障的 Link |
| NotCompleted | 未提交或未完成，包括超容量或前一波失败后跳过的请求 |

仅消费 `Success` 的读页。超容量时整条 Link 的这批请求被拒绝，只更新容量内的结果。非法请求会拒绝所在波。普通分波读、Normal 和 Fua 写在 NVMe 返回错误时保留其他成功项，跳过后续波，链路仍可用。超时或 CQE 损坏会置位 `state.fault`，当前波中仍在途的请求变成 `TransportError`。BatchFlush 的整批失败语义见[本地写入策略](#本地写入策略)。停止使用故障链路，禁止把未确认的写当作未落盘而直接重试。其他 Link 各自独立。

`query_link_state` 返回主机侧生命周期。停止提交并释放引用该链路的 Graph 后，使用 `close_link` 释放本地 Link。远端可先调用 `unregister_buffer` 和 `close_link`，或用 `close_context` 统一释放。清理失败时保留相关内存，若返回 `kProcessExitRequired` 则按后端约定退出进程。最后单独停止 Target。旧实验驱动的 `Session` 不参与以上流程。
