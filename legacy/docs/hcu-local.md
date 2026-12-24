# HCU 本地 NVMe I/O 库 v1

本文说明默认模拟构建。[5.1 直连后端](hcu-direct.md) 使用独立的驱动接口和映射布局。

本版实现单队列分波、页搬运、命令构造、完成回收以及 HIP 异步调用。每个批次使用独占的队列。控制器由内存中的模拟端点实现，CPU 测试和 gfx938 内核走[同一套队列代码](../include/mflashkv/detail/hcu_queue.hpp)。原来的 P64、受限读写和单次授权原型保持独立。

## 构建

| 命令 | 产物或检查 |
| --- | --- |
| `make hcu-test` | Linux 上用 C++17 运行标量、ASan、UBSan 测试，C++20 运行多线程 CTA 测试。两种 SQE 回读设置都会执行。需要容纳一个 512 线程的进程。 |
| `make hcu-lib` | `build/libhcu_local.a`，面向 gfx938，关闭 SQE 回读。 |
| `make hcu-graph` | 链接该静态库，生成 `build/hcu-local-graph`。 |
| `make hcu-graph-debug` | 生成 `build/libhcu_local-debug.a` 和 `build/hcu-local-graph-debug`，开启 SQE 回读。 |

编译 HIP 版本需要 DTK 的 `hipcc`。构建不会启动内核。在空闲且已预留的 gfx938 卡上设置 `HIP_VISIBLE_DEVICES`，用 `build/hcu-local-graph --simulate` 或 `build/hcu-local-graph-debug --simulate` 运行无盘验证。两者只使用第一张可见卡。历史实盘用的驱动和地址配置不参与这些构建。

## 调用约定

在 HIP 编译单元中包含 [mflashkv/hcu_lab.hpp](../include/mflashkv/hcu_lab.hpp)。保留 [HIP #33](https://github.com/MiniMax-AI/MFlashKV/pull/33) 的 `IoBatch`、`IoRequest`、`RequestView` 和 `IoStatus` 布局。四个入口返回 0 表示成功入流。以下函数假设设备描述符已就绪。

```cpp
int enqueue_read(const mflashkv::IoBatch* batches, uint32_t links, hipStream_t stream) {
    int rc = mflashkv::hcu::read_submit(batches, links, stream);
    if (rc) return rc;
    // Independent work can be enqueued here.
    return mflashkv::hcu::read_wait(batches, links, stream);
}
```

- 为每条链路分配并清零一份 `Storage`，包含 SQ、CQ、1024 个 4 KiB 暂存槽和模拟门铃。示例用 Uncached HBM。独立分配 `block_count × 4096` 字节模拟介质。将 `Link{}` 的 `storage`、`media`、`block_count`、`policy` 填好再复制到设备。测试端点支持 1 到 4096 块，NSID 1，QID 2，每块 8 个 512 B LBA。
- `links` 是设备端描述符数组的长度。每个 CTA 只服务一个独占 Link。每条链路的 `requests.count` 是独立的设备端计数，可在图重放之间更新。每条请求指定相对块号、可读写的 4096 字节应用页、零值 `lkey`。写目标块互异，读目标区域互不重叠。应用页可以不对齐。
- 对同一批先调用 `read_submit` 或 `write_submit`，再在同一流调用对应的 `read_wait` 或 `write_wait`。跨流时调用方建立事件依赖。在等待内核完成前，调用方保留全部缓冲区和写源页，保持配置、描述符、计数不变。每条链路只能有一个未收尾的批次。
- 检查流同步结果、`Link::fault` 和每条 `IoStatus`。只消费本次实际请求范围内的成功读。失败后检查错误再处理，禁止将未完成的写理解为介质未改动。链路故障后停止提交，待所有依赖完成后重建模拟链路与队列。
- 完整的缓冲区初始化、图捕获与校验见 [HIP Graph 测试](../tests/hcu_local_graph.hip)。

## 队列行为

深度 1024，环内始终留一项。32 线程的提交内核只发布首波，512 线程的等待内核处理 CQ、按 CID 找到数据槽并续发剩余波。每个成功的读槽由 32 个逻辑线程协作搬至应用地址，整个 CTA 最多同时搬 16 页。每波各敲一次 SQ 和 CQ 门铃。CQ 只消费 Phase 有效的连续前缀，检查 QID、SQHD 范围、CID 范围、重复 CID 和状态。CID 对 65535 取模，跳过 0xffff。

| 批请求数 | Submit 发出 | Wait 续发 | 数据波数 |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 1023 | 1023 | 0 | 1 |
| 1024 | 1023 | 1 | 2 |
| 1025 | 1023 | 2 | 2 |
| 2047 | 1023 | 1023 + 1 | 3 |

默认 `Normal` 不置 FUA。`Fua` 逐条设置 FUA。`BatchFlush` 在非空逻辑写批的所有数据波成功后仅发一条 Flush，单独消费一个 CID 并检查其 CQE。Flush 失败时将错误返回给这批写。中途失败、无法执行 Flush 时，已经成功但未刷新的写标为 `NotCompleted`，保留具体失败项。普通写失败同样停止发后续波。

`HCU_SQE_CHECK=1` 时，命令写入后、敲 SQ 门铃前逐字节回读 64 B。默认构建移除这段校验。请求范围检查、系统级栅栏、完成验证和空轮询上限保留。模拟器仍须读 SQ 来执行命令。

## 验证范围

- [gfx938 测试](../tests/hcu_local_graph.hip) 用同一张 HIP Graph 顺序执行写提交、写等待、读提交、读等待。每种写策略依次重放 0、271、1023、1024、1025、0 页，每次核对完整介质镜像、读目标、状态、门铃和队列位置。加上 `--simulate --stress` 时连续执行 20 轮，队列和 CID 在轮间延续。测试程序在图外检查 SQ 快照，默认构建的设备端提交路径仍关闭回读。
- 两种构建都在图内注入重复 CID 和首个 CQE 的 Phase 错误，检查首波失败后是否停止续发并保护读目标。另在普通 HIP 流里同时提交三条独立链路，分别测试损坏的 SQE、批末 Flush 失败、正常写成功，验证错误不会扩散到其他链路。
- [CPU 测试](../tests/test_hcu_local.cpp) 覆盖非对齐页、逆序完成、跨波、完整 CID 周期、空链接、重复提交、错误 CQE、读目标保护和三条链路同时写入的故障隔离。
- [并行测试](../tests/test_hcu_cta.cpp) 用 32 和 512 个 CPU 线程执行相同的组内分工与屏障，验证逆序完成和 1023 + 2 的拆分。Debug 首波回读失败时，应清掉未发布的批次、保留链路故障，且不敲门铃。
- [模拟端点](../include/mflashkv/detail/hcu_sim.hpp) 在敲模拟门铃后的同一 CTA 中执行介质拷贝，使用槽位编号生成模拟 PRP。轮询上限按空轮次计算。模拟无法证明真实 DMA 可见性、设备超时、计算与 SSD 并发收益或掉电持久性。实盘需要独立的控制器初始化、映射和恢复路径。

共享描述符和 NVMe 布局取自 [MiniMax-AI/MFlashKV 提交 17bd23b](https://github.com/MiniMax-AI/MFlashKV/tree/17bd23b8befd3586bbf8b7a6d8e31025bae010f8)，保留 [上游 MIT 声明](../LICENSES/MiniMax-AI-MIT.txt)。在命令填充函数末尾补了显式返回以兼容 DTK。
