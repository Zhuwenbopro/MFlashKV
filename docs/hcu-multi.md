# 8 张 HCU 全互联访问 4 块 NVMe SSD

[HBM 管理程序](../target/README.md#multiple-hcus-on-one-controller)支持将一块 SSD 的各个 QID 分配给不同 HCU。[测试客户端](../tests/hcu/multi_hcu/bench.cc)固定使用 8 张卡、4 块盘，每对卡和盘使用独立的 IoLink、HIP stream 和一个固定 CPU 的主机线程。

**正式写入会覆盖每盘指定的 1 GiB 范围。** 客户端只检查输入、设备映射和请求边界。独占设备、判断空间归属、备份与恢复由实验环境的监督程序负责。禁止对挂载或使用中的控制器运行。读取结果全零不代表空间可用。

## 构建和无盘测试

从仓库根目录执行。构建不会接管磁盘或启动客户端。

```sh
make -C src/hcu multi-hcu LOCAL_ONLY=1 DEPTH=1024
make test-hcu DEPTH=1024
```

默认架构的客户端位于 `build/hcu-local/gfx938/d1024/multi_hcu`。可在 8 张空闲 HCU 上运行 `--probe` 检查可见设备、PCI 地址和分配，不打开 Target。CPU 回归覆盖注册、释放、错误路径和带宽统计。

另有完整的[内存模拟测试](../tests/hcu/multi_hcu/mock/run.py)，需要 Linux、Python 3.8+、C++17、支持 `--wrap` 的链接器和约 14 GiB 可用内存。模拟的 HIP 调用、队列和数据只用于功能检查，不衡量硬件性能。

```sh
python3 -B tests/hcu/multi_hcu/mock/run.py --compile-only
python3 -B tests/hcu/multi_hcu/mock/run.py
```

## 队列与读写区域

- 使用[本地 KFD Target](../target/README.md#hcu-local-kfd)。每盘一个管理进程和一个打开的 Target 文件，按控制器索引分别注册 8 对队列，深度 1,024。控制器内卡号 `g` 对应 QID `g+1`。SQ、CQ 和中转数据位于对应卡的 HBM。所有进程须使用相同的物理卡顺序。核对 32 个映射后再打开客户端。
- 每盘由 8 张卡共享一个 1 GiB 读窗口。卡 `g` 的写区从 `first_block + g * 32768` 开始，长度为 32,768 个 4 KiB 块，即 128 MiB。客户端提交前从 HBM 回读描述符，检查地址、重复页和归属。QID 隔离队列状态，写入边界由应用执行。
- 32 个线程同步起跑，随后各自推进。写入使用 `BatchFlush`，每批 512 页，共 2 MiB。滑窗读每批 4,096 页，共 16 MiB，窗口为 512 页。每轮按链路打乱页序并检查所有 I/O 状态、队列计数和读回字节。
- 首轮全写各自的区域。随后两轮混合读写，每卡每盘每轮 64 MiB，先偶数卡写、奇数卡读，再交换方向。写卡重写自己的前半区，读卡读取同盘 `(g+2) mod 8` 的前半区。最后 7 轮交叉读取，第 `r` 轮卡 `g` 读同盘 `(g+r) mod 8` 的完整写区，共覆盖 224 组有向交叉校验。

## 监督程序约定

1. 逐盘核验 PCI 地址、序列号、NSID 1、512 B 扇区、所有挂载命名空间、设备持有者、打开文件和在途 I/O。确认测试区归属及两侧各 4 MiB 保护区，备份到独立设备并回读比对。选择能持续监测外部负载的空闲窗口。
2. 每阶段使用全新的私有工作目录。监督程序写入 `armed.once`，前 8 行为 HIP ordinal 顺序的 HCU PCI 地址。后 4 行按 Target 索引顺序各写 `slot bdf serial first_block ns_lbas`，字段以空格分隔。slot 为 0～6 的互异实验盘编号，bdf 为完整 PCI 地址，first_block 以 4 KiB 计，ns_lbas 以 512 B 计。编号限制不能替代系统盘排除检查。
3. 每盘的管理程序使用 `--multi INDEX 0:1 1:2 2:3 3:4 4:5 5:6 6:7 7:8`，等到全部就绪。给客户端至少 32 个可用 CPU 核。将标准输出保存为 `latency.csv`，标准错误保存为 `client.log`。
4. `--read-zero` 用于独立的零页只读预检。确认预检、原生读回和映射检查通过后，重新检查空闲状态和备份。正式模式为 `--write-scratch FD0 FD1 FD2 FD3`，每个参数为继承的只读文件描述符编号，按 Target 顺序对应不同的 1 GiB 普通文件。监督程序须为各盘准备可区分的非零内容，保留参考数据用于原生核对。
5. 发生异常可创建 `CANCEL` 请求在批次边界停止。等待所有客户端链路关闭，确认管理程序完成 STOP 后再卸载 Target 和恢复原生驱动。无论测试结果如何，按设备身份、写入内容和保护区核对可恢复范围，回写原始备份，执行 fsync，关闭并重新打开验证。遇到无法确认的所有权、写入或 STOP 状态应保留现场，避免强制释放或覆盖未知数据。

## 离线分析

```sh
python3 -B tests/hcu/multi_hcu/analyze.py "$ZERO_DIR" --zero --require-log
python3 -B tests/hcu/multi_hcu/analyze.py "$WRITE_DIR" --require-log
python3 -B tests/hcu/multi_hcu/timeline.py "$WRITE_DIR"
```

[分析脚本](../tests/hcu/multi_hcu/analyze.py)输出 `summary.csv` 和 `rounds.csv`，正式阶段还输出 `cross_matrix.csv`。[时间轴](../tests/hcu/multi_hcu/timeline.py)校验正式日志后在输入目录生成可离线打开的 `timeline.html`。两者均不操作设备，不能证明原生恢复已完成。

分卡、分盘及分链路带宽按各自每轮最早开始到最晚结束的时长计算。全局总带宽为所有轮有效字节总数除以各轮共同时间之和。`contrib_GiB_s` 始终使用全局分母。时间包含批次提交、完成等待、写 Flush 和流同步，不含准备、主机校验与恢复。批次重叠比例包含等待时间，不能作为计算利用率。

## 短时实测

DTK 26.04、gfx938、PCIe 5.0 ×4 SSD，使用 `e0aca3f` 的本地 HCU 库及本次多卡管理程序。两次实验均在八卡计算利用率连续 30 秒采样为零后开始。单盘数据来自此前独立的 8 卡单盘实验。以下均为 GiB/s。

| 配置 | 并发写 | 交叉读 | 四读四写合计 | 交叉校验 |
|---|---:|---:|---:|---:|
| 8 卡 × 1 盘 | 8.279 | 12.557 | 10.395 | 56 / 56 |
| 8 卡 × 4 盘 | 16.218 | 49.876 | 38.362 | 224 / 224 |

四盘实验共写 6 GiB、读 30 GiB。各盘原生驱动独立核对 262,144 页，恢复后每盘实验区与两侧保护区的 SHA-256 均与备份一致。并发写时一块盘用时 119.61 ms，另外三块盘用时 240～247 ms。现有记录无法确定差异来源，尚未验证稳态带宽或掉电恢复。
