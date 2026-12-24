# P64 实验环境与安全边界

从仓库根目录进入 `legacy/`，先运行 `make test`。下文的命令均在该目录执行。实盘版供已有隔离实验环境的维护者审查。手动接管控制器会中断 Linux 对整个 SSD 的访问，故障可能需要维护窗口才能恢复。只对已授权、离线、独占的实验控制器使用。禁止在系统盘、挂载盘、RAID 成员或共享控制器上使用。

## 可选编译

实验适配的是 x86-64 Linux 4.19 厂商内核、4 KiB 页、海光 DTK、gfx938 wave64 和 KFD peer 接口。Kbuild 与已安装的 HCU 模块须有匹配的 ABI。实验程序假设主机 DMA 一致、地址直映，NVMe 门铃步长为 4 字节，QID 1，SQ 与 CQ 分别使用 32 和 8 个物理连续页。设备需支持 2048 项队列和 512 B LBA。

在仓库外的私有目录提供以下文件。路径应为不含空格的绝对路径。编译命令仅生成可执行文件和模块，不装载、解绑或运行任何设备。

```sh
make lab MF_SITE_DIR=/absolute/path/to/private-config
```

| 文件 | 内容 |
| --- | --- |
| `mf_site.h` | 本机允许列表，供 HIP 程序和驱动共同编译 |
| `hycu_peer.h` | 匹配厂商模块的 `gpukfd_query_rdma_interface`、`gpu_rdma_interface` 与 `gpu_p2p_info` 声明 |
| `hycu.symvers` | 对应内核模块导出的 Kbuild 符号版本 |

`mf_site.h` 的字段定义见 [ro.h](../include/ro.h)。没有实盘默认值。

| 宏 | 约束 |
| --- | --- |
| `MF_LAB_ENABLED` | 显式设为整数 1 才能编译实盘版 |
| `MF_LAB_PCI`、`MF_HCU_PCI` | 分别为 SSD 和 HCU 的完整小写 PCI BDF 字符串，包含域号 |
| `MF_LAB_SN`、`MF_LAB_FW` | SSD 序列号字符串与 8 字节固件版本字符串 |
| `MF_NS_BLOCKS` | NSID 1 的精确逻辑块数 |
| `MF_WINDOW_LBA` | 已获授权的 8 MiB 窗口起点，正数，按 8 个 LBA 对齐 |
| `MF_BAR_START`、`MF_BAR_END` | HCU BAR0 的 PCI 总线地址范围，左闭右开 |

地址、容量和 LBA 使用无符号 64 位整数常量。实盘二进制和构建中间文件含本机配置，必须留在受控环境。切换配置时重新构建主机程序和模块。驱动在访问控制器前比对两侧的配置，并在 Identify 后检查实际序列号、固件和命名空间。

## 运行契约

- **外部监护程序负责物理设备的整个生命周期。** 在解绑前核对主机、设备 BDF、序列号、WWID、固件、容量、逻辑块大小及所有命名空间的占用情况，检查挂载、持有者、进程、IOMMU、PCIe 错误、SMART 和 HCU 独占状态。保留独占锁。控制器启用后才能通过 Identify 再次读取序列号，因此驱动内部校验不能替代前置检查。
- **参考数据独立提供。** 监护程序在原生驱动仍在线时只读取得目标窗口的 2048 个互异页，按 LBA 顺序放在私有 tmpfs 工作目录里的 `ref.bin`。文件须归 root 所有且组和其他用户无权限。关闭 core dump，禁止上传数据。不得为通过测试向盘中写入图案。
- **实盘只运行 P64。** 监护程序确认离线接管条件、模拟通过及模块身份匹配后，才可使用实验版的 `--read` 入口。程序只打开 `/dev/mf33ro` 控制接口。驱动要求 `CAP_SYS_RAWIO`、单进程独占以及已脱离原生驱动的设备。第一块可见 HCU 必须匹配配置。
- **数据与控制分离。** `RO_SETUP` 固定 SQ/CQ 并取得连续的 8 MiB HBM peer 映射。首个 4 KiB 页保留为保护区，随后为 1024 个目标页。`RO_ARM` 校验 8 条模板后创建 I/O 队列。门铃页通过 `hipHostRegisterIoMemory` 映射，SQDB 和 CQDB 相对偏移分别为 8 和 12 字节。模板校验无法强制约束后续命令，必须信任完整客户端与内核。
- **异常停止。** 外部监护程序持续检查健康和占用情况，异常时在工作目录创建 `ABORT`。主机将停止信号转给 HCU，HCU 在后续 SQ 门铃前检查。已发出的命令无法撤回，CQ 轮询受批次超时约束。CQE 错误会抑制 CQ 确认，数据错误发生在 CQ 确认之后。不要自动重试。
- **先停止 DMA，再释放内存。** 监护程序须检查进程返回码和 `RO_STOP confirmed`。若出现 `QUARANTINE`，应保持进程和映射存活并交由维护人员处理。只有确认控制器已安全停止后才能恢复原生驱动。恢复后按 PCI 地址、序列号和 WWID 重新核验设备与健康状态，不能依赖原来的 Linux 枚举编号。

## 时延记录

`Record` 的时间戳来自 `wall_clock64()`。用运行时输出的 `rate_khz` 换算为微秒，公式为 `ticks * 1000 / rate_khz`。

| 指标 | 含义 |
| --- | --- |
| `first_ticks` | 开始到首次 SQDB |
| `ready_ticks - wait_ticks` | 开始到最后一次 SQDB |
| `wait_ticks` | 最后一次 SQDB 到 CQ 回收 |
| `ready_ticks` | 整批就绪，尚未逐页验数 |
| `checked_ticks` | 包含 HCU 逐页验数的批次时延 |
| `early` | 最后一次提交前探测到的连续完成项数下界 |
| `graph_ns` | 主机侧 Graph 启动到同步返回，含监护轮询与验数开销 |

历史结果来自多方案交错测试。公开实盘入口固定为 P64，不能直接重放完整的 CPU 对照。
