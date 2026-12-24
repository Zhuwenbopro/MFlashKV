# HCU 数据通路

[公开 API](API_IOLINK.md) 使用一条 Link 对应一对 NVMe 队列。每个设备执行块处理一个 IoBatch，独占该 Link 的 SQ、CQ、CID、完成状态和暂存槽。应用可以在同一次提交中使用多条不同的 Link。

| 模块 | 职责 |
|---|---|
| [batch_kernels.hip](src/hcu/batch_kernels.hip) | 读取设备请求数，提交首波，完成并续发后续波次 |
| [dispatch.hpp](src/hcu/dispatch.hpp) | 按 LinkTransport 选择本地或 RoCE |
| [local_host.cc](src/hcu/local_host.cc) | 查询并独占 QID，映射门铃和 DRAM，或导入 HBM IPC 句柄 |
| [local.hpp](src/hcu/local.hpp) | 构造本地 NVMe 命令，执行 HDP Flush，检查 CQE 和搬运页面 |
| [host.cc](src/hcu/host.cc) | 管理 mlx5 上下文、QP、内存注册和资源生命周期 |
| [batch.hpp](src/hcu/batch.hpp) 和 [rdma.hpp](src/hcu/rdma.hpp) | 生成远端 SQ、数据及门铃操作，读取远端完成状态 |
| [target/](target/) | 管理控制器、队列分配和 endpoint 导出 |
| [hcu_kfd.h](target/hcu_kfd.h) | 为每个本地 QID 获取 SSD 可访问的 HBM DMA 地址，检查 BAR0 范围并在停机后释放映射 |

KFD 模式下，`target_hbm_hip` 为每条队列分配一块非缓存 HBM。SSD 的 I/O SQ、CQ 和 4 KiB 数据槽位于该分配中。发起端通过 HIP IPC 打开相同的 HBM，并映射 SSD 的 MMIO Doorbell。读取时，SSD 按 SQE 中的 PRP1 将数据 DMA 到 HBM 槽，HCU 确认 CQE 后从槽复制到应用 HBM 页。主机保留控制器管理队列和控制信息，I/O 载荷无需主机 DDR 中转。

每波最多提交实际队列深度减一条命令。无效块会阻止该波提交。超时和非法完成会锁存该 Link 的故障，已确认的结果保留。每条 Link 的结果独立，应用不得并发复用同一 QID。

本地使用 [HIP #33](https://github.com/MiniMax-AI/MFlashKV/pull/33) 的 Target 协议。HCU 在写 SQ 门铃前刷新 HDP，SSD 对暂存槽执行 DMA。远端使用 [MFlashKV-das](https://github.com/HYGON-AI/MFlashKV-das/tree/1382d03584a18be77e75e8a47457eec30a5d7d9d/src/nmz) 的设备侧 mlx5 操作。远端的命令和数据从 RNIC 送达 Target，SSD 依旧由目标机的控制器管理。

[CPU 测试](tests/hcu/queues.cpp) 使用内存队列和预置 CQE，每个模拟执行块含 64 个线程，各块依次运行。它覆盖提交和完成逻辑，不能验证真实 DMA 可见性、多个执行块并发、网卡通信或设备吞吐。历史 [单队列实盘记录](legacy/docs/hcu-direct.md) 使用不同的驱动接口。
