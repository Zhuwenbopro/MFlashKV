# HBM 队列读写与单次授权模拟

[返回项目说明](../README.md)

## 如何在无盘环境验证

从仓库根目录进入 `legacy/`，运行 `make test`。下文的命令均在该目录执行。常规构建与 ASan / UBSan 构建各执行四个 C++ 测试。之后再检查读写配置与离线镜像工具。

| 用例 | 主要检查 |
| --- | --- |
| [test_words.cpp](../tests/test_words.cpp) 和 [test_wave.cpp](../tests/test_wave.cpp) | P64 只读基线、SQE 每一位的回读映射、乱序与回绕 |
| [test_rw.cpp](../tests/test_rw.cpp) | QID 1 / 2、写入计划、门铃、FUA 位、Flush、严格校验、错误停止 |
| [test_session.cpp](../tests/test_session.cpp) | 授权范围、预算、重放、8,192 处单比特变异、命令被改写、完成与数据故障 |
| [site_check.sh](../tests/site_check.sh) | 用虚拟配置编译接口，拒绝旧只读配置和未对齐、越界的写窗口 |
| [test_window.py](../tests/test_window.py) | 合成镜像、最后一次覆盖写、保护区和数据损坏 |

在具备海光 DTK、空闲 gfx938 和相应权限的环境中，可选编译 HIP 模拟器。下列两个目标均不构建内核模块。程序使用第一个可见的 HCU，要求 wave64 和 25 MHz 设备计时器，使用前需在外部限定可见卡。写策略选项互斥。

```sh
make rw-sim session-sim
./build/rw-sim --simulate
./build/rw-sim --simulate --compare --strict-verify
./build/session-sim --simulate --write-policy=BatchFlush --rounds=1
```

两种模拟器使用不同的控制路径。前者用主机模拟控制器，运行 CPU 和 HCU 对照。后者用 HCU 上的另一个线程块模拟 SSD。两者都无法验证真实的 P2P DMA 排序、设备时延或断电持久性。

## 一批请求如何完成

1. [读写驱动](../rw/driver/mf33rw.c) 与原只读模块共用[控制器管理命令](../driver/controller.inc)。先核对配置、设备与命名空间，再检查 KFD 连续映射。QID 1 的 DDR 队列用于核对模板，QID 2 的 SQ / CQ 在 8 MiB HBM 映射的 6 MiB 偏移处。实际读写走 QID 2。
2. [设备端代码](../rw/io.hpp) 准备每条 4 KiB 的命令。主机核对队列镜像。实盘写入还需驱动通过 `RW_CHECK` 从 HBM 重新读取每条待提交命令，独立核对地址、PRP、命令号、策略和批次预算。
3. HCU 在敲门前用 [16 个 lane 回读一条 SQE](../src/verify_lane.hpp)，保留全部 64 字节校验。每 64 条或批末使用系统范围的内存屏障与 release store 更新 SQ tail。测量批次若跨过队尾，先用只读请求推进到下一圈。
4. SSD 根据 PRP 在 HBM 读写数据。HCU [并行检查 CQE](../rw/cq_finish.hpp) 的状态、phase、QID、CID、SQHD 与去重位图。收齐后写 CQ head。CPU 对照组通过 PCIe 观察 HBM 内的 CQ。
5. 每批写后单独下发读命令。读缓冲区预先写入预期值的反码，读完逐字比较。外部原生驱动复核与写入计时分开，不能通过一次正常读回推断掉电安全性。

## 写入策略与计时

| 用户态选项 | 行为 |
| --- | --- |
| `--write-policy=Normal`（默认） | 普通写，收齐本批写完成后结束 I/O |
| `--write-policy=FUA` | 每条写设置 FUA 位，不额外提交 Flush |
| `--write-policy=BatchFlush` | 等待本批写完成后提交一次 NSID 1 Flush，并确认其 CQE |
| `--compare` | 在逐批实验中交错执行 Normal 和 BatchFlush，并轮换 CPU / HCU 先后顺序 |

默认模式省去写前和写后对 HBM 源数据的全量扫描。队列回读、完成检查、独立 SSD 读回仍保留。`--strict-verify` 在逐批 HCU 写路径增加前后两次多 wave 全量校验。每页由 256 个线程覆盖 1,024 个字。BatchFlush 在 Flush 完成后做后置校验。

- I/O 从首次写 SQ 门铃计到最后一个写完成项，BatchFlush 计到 Flush 完成。
- `WRITE_TIME` 记录 HCU 内核开始与结束时间戳，严格模式包括前后校验和图节点间隔。换算为微秒时用两次计数之差除以 25。
- `graph_ns` 是主机观察到的执行时间。`READBACK` 属于单独的读取。禁止把 I/O 时间直接当作完整内核或业务耗时。

## 一次授权的边界

[Grant](../session/session.hpp) 限定队列、命名空间、8 MiB 模拟窗口、策略、轮数和预算。每轮依次覆盖 QD 1、4、16、64、128、256、512、1024，共 2,005 条模拟写入。支持 `--rounds=1` 和 `--rounds=32`。授权只能消费一次，结束后由[独立检查代码](../session/audit.hpp)核对完整镜像、两侧保护区和账目。

仅此模拟器支持 `--sqe-check=off` 故障对照。默认开启回读。命令入队后篡改 LBA，开启回读能在 SQ 门铃前发现，关闭后模拟控制器才拒绝。真实 SSD 不具备这里的模拟地址检查。该模拟器没有实盘入口，逻辑授权不提供硬件隔离。

## 受限构建与风险

历史实盘直连曾出现 NBIO Group0 ID4 / ID5，另有 FUA 长停顿和跨队尾异常。驱动过滤告警不足以证明 DMA 安全。当前仅保留隔离实验源代码，不提供自动解绑、装载、写盘、忽略告警或恢复原值的脚本。故障后禁止假设超时的写入未生效。

`make rw-lab` 仅编译实验程序和内核模块，依赖[原只读私有配置](lab.md)及匹配的厂商 ABI。额外要求在仓库外的 `mf_site.h` 中显式定义 `MF_RW_LAB_ENABLED` 为 1，`MF_RW_LBA` 为经授权的写入起点，使用无符号 64 位常量。NSID 1 的逻辑块为 512 B，写入范围固定 16,384 个逻辑块，起点按 8 个逻辑块对齐，前后各留 8,192 个逻辑块用于独立检查。`MF_WINDOW_LBA` 仅用于原只读模板。真实设备的归属、空闲与保护区需另行核实，编译检查无法判断文件系统占用。

公开版使用独立的 `mf33rw` 模块和 [ioctl ABI](../include/rw.h)。模块参数 `write_policy` 默认为 0，拒绝写核准。1、2、3、4 分别代表 FUA、Normal、BatchFlush、Compare。启动时程序与模块的配置和策略必须一致。主机准备的 `ref.bin` 必须是对应写窗口的精确 8 MiB 原始镜像。门铃页直映只适用于可信代码，任何软件核准都不能取代设备隔离。外部独占、监控、停机和恢复流程不属于本仓库。

## 离线复核

[check_window.py](../tools/check_window.py) 只比较两个独立的 16 MiB 普通文件。每个文件由左侧 4 MiB 保护区、中间 8 MiB 测试区、右侧 4 MiB 保护区组成。它按完整的八轮实盘计划重建期望镜像，并对全部字节做比较。仅供完成全部计划后的快照核对。中止、超时、模拟会话和早期实验使用的调度不同。此工具不能复原未知状态或写回设备。

```sh
python3 tools/check_window.py Compare before.bin after.bin
```

也可使用 `ReadOnly`、`Normal`、`FUA` 或 `BatchFlush`。镜像、日志、固件信息、厂商头文件和私有配置均应留在受控环境。
