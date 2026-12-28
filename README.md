# MFlashKV HCU

HCU 后端以 4 KiB 为单位读写 NVMe SSD。每个 IoLink 对应一对独立的 NVMe 提交和完成队列。应用可以在同一批中提交多个本地或远端 Link。公开接口参照 [MiniMax HIP #33](https://github.com/MiniMax-AI/MFlashKV/pull/33)，远端 mlx5 实现来自 [HYGON-AI/MFlashKV-das](https://github.com/HYGON-AI/MFlashKV-das/tree/1382d03584a18be77e75e8a47457eec30a5d7d9d)。

## HCU

DeepSeek V4 的 [HiSparse 分层 C4 存储池](docs/hisparse-tiered.md)用内存模拟 SSD，按层验证 DDR LRU 和 HBM 缺页回填。[HCU 版](docs/hisparse-device.md)将换入路径移到设备端，目标是支持完整的 Decode Graph 回放。HCU 实机回放和整模验证仍待完成。

从仓库根目录选择构建目标。源码已经放在仓库中，构建时无需联网。

| 命令 | 用途 |
|---|---|
| `make hcu DEPTH=1024` | 构建本地和 RoCE 发起端、静态库及示例 |
| `make hcu-local DEPTH=1024` | 构建只使用本地 SSD 的发起端和示例，免安装 verbs |
| `make -C src/hcu torch-bridge LOCAL_ONLY=1 DEPTH=1024` | 构建 [PyTorch HCU Tensor 读写接口](docs/hcu-torch.md)，使用已配置的本地 HBM 队列 |
| `make -C src/host test` | 构建 CPU Tensor 读写库并模拟 DRAM 队列，供 [SGLang HiCache 三级缓存](docs/hicache.md)使用 |
| `make -C src/hcu LOCAL_ONLY=1 DEPTH=1024 torch-bridge hicache-scatter` | 构建 [DeepSeek V4 HiCache 直读](docs/hicache.md#direct-hbm-prefetch)及 HCU 校验和多层散写库 |
| `make -C src/hcu LOCAL_ONLY=1 DEPTH=1024 hisparse-c4` | 构建 [HiSparse C4 缺页回填扩展](docs/hisparse-c4.md) |
| `make -C target test-local` | 在 CPU 上校验单盘 HBM 和 DRAM 队列配置及访问限制，无需接管 SSD |
| `make target TRANSPORT=local` | 构建本地 Target 模块和 target_ctl |
| `make target TRANSPORT=verbs` | 构建带 RoCE 的 Target |
| `make target-hbm-hcu TRANSPORT=local` | 构建本地 Target 和 HIP HBM 管理程序 |
| `make target-hbm-hcu TRANSPORT=local KFD=1 MF_SITE_DIR="$MF_SITE_DIR"` | 使用 DTK 驱动的 KFD peer 接口注册 HBM，详见 [KFD 配置](target/README.md#hcu-local-kfd) |
| `make -C src/hcu read-hbm-mq LOCAL_ONLY=1 DEPTH=1024` | 仅构建四队列 HBM 只读验证程序 |
| `make -C src/hcu write-hbm-mq LOCAL_ONLY=1 DEPTH=1024` | 仅构建[多盘并发写客户端](docs/hcu-batchflush.md)，实际写入需要外部备份与恢复 |
| `make -C src/hcu multi-hcu LOCAL_ONLY=1 DEPTH=1024` | 仅构建 [8 卡 × 4 盘并发读写及交叉校验客户端](docs/hcu-multi.md)，实际写入需要外部备份与恢复 |
| `make test-hcu` | CPU 模拟多队列、完成状态和错误路径，验证写入范围与离线统计（需要 Python 3） |
| `make -C src/hcu test-device LOCAL_ONLY=1 DEPTH=1024` | 用 HCU 上的模拟队列验证异常隔离和 HIP Graph，无需 SSD 或 Target |
| `make test` | 运行新版和历史实验的完整无盘回归 |

发起端面向 gfx938，默认使用 `HIP_PATH=/opt/dtk`，完整构建还需要 libibverbs 和 libmlx5 的开发文件。默认 DEPTH 为 2048。上表指定 1024 时产物位于 `build/hcu/gfx938/d1024/` 或 `build/hcu-local/gfx938/d1024/`。编译调用方时应使用相同的 `MFLASHKV_IO_DEPTH`。

- [API 和使用约定](API_IOLINK.md) · [数据通路](DESIGN.md) · [Target 配置](target/README.md)
- [公开头文件](include/mflashkv/hcu.hpp) · [实现](src/hcu/) · [读示例](examples/hcu/read.cc) · [写示例](examples/hcu/write.cc)

本地写入可用 [`submit_write_batches`](API_IOLINK.md#本地写入策略) 选择 Normal、Fua 或 BatchFlush。原有 `submit_batches(..., Operation::Write)` 继续为每条写命令设置 FUA。这两种提交方式都用 `finish_batches` 完成。

批量写入还可以使用 [`submit_grouped_writes` 和 `finish_grouped_writes`](API_IOLINK.md#本地分组写入)。每条本地队列用 512 个线程分组搬运，每次最多并行处理 16 页，支持相同的三种写入策略。两种路径都要等流完成后检查逐页结果。

## SSD access while the target module is active

Target 独占控制器。仅在可独占的离线实验盘上使用，确认该控制器所有 namespace 的挂载、swap 和其他 I/O 已停止。写示例直接覆盖指定块，可能破坏文件系统。新接口不会继承旧实验驱动的 1 GiB 窗口和命令预算。构建命令不会接管 SSD。

**验证范围**　在 DTK 26.04、gfx938、Linux 4.19 上完成单盘多队列只读验证。KFD 路径的四条 I/O 队列深度分别为 256、512、1024、1024。71 轮共读 272,074 个 4 KiB 页，覆盖 1 GiB 全零窗口，HCU 在设备侧核对结果、SQE 和队列状态。测试时出现两条驱动标为忽略的 NBIO 信息，事后 PCIe AER 和 HCU RAS 错误计数均为零。

后续 [KFD 读写与异常验证](docs/hcu-p0.md) 覆盖单盘和双盘活跃负载、每盘两条队列、16,778 对离散写入读回、HIP Graph 动态计数、真实超时隔离和 WRR 配置回读。未测远端访问、WRR 长期带宽份额和掉电恢复。

[四盘 BatchFlush 实测](docs/hcu-batchflush.md) 在一张 gfx938 上为每块盘分配一个独立 stream 和两条队列。共写 4 GiB，按四轮共同用时计算为 20.57 GiB/s。文档列出各盘的批次延迟、计时边界及读回校验方法。

[多卡 KFD HBM 实测](docs/hcu-multi.md) 为每块盘上的每张卡分配一对队列和独立写区。8 卡同时访问 4 块盘，并发写 16.218 GiB/s，交叉读 49.876 GiB/s，224 组交叉校验全部通过。

## 历史实验

P64、早期 HBM 读写、Session、HCU v1 单队列驱动和测试已归档至 [legacy/](legacy/README.md)。旧版构建命令在该目录下执行。例如，原来的 `make hcu-lib` 现在可从根目录运行 `make -C legacy hcu-lib`。单独运行历史无盘回归用 `make -C legacy test`。新版接口和构建不依赖旧驱动。
