# MFlashKV HCU

HCU 后端以 4 KiB 为单位读写 NVMe SSD。每个 IoLink 对应一对独立的 NVMe 提交和完成队列。应用可以在同一批中提交多个本地或远端 Link。公开接口参照 [MiniMax HIP #33](https://github.com/MiniMax-AI/MFlashKV/pull/33)，远端 mlx5 实现来自 [HYGON-AI/MFlashKV-das](https://github.com/HYGON-AI/MFlashKV-das/tree/1382d03584a18be77e75e8a47457eec30a5d7d9d)。

## HCU

从仓库根目录选择构建目标。源码已经放在仓库中，构建时无需联网。

| 命令 | 用途 |
|---|---|
| `make hcu DEPTH=1024` | 构建本地和 RoCE 发起端、静态库及示例 |
| `make hcu-local DEPTH=1024` | 构建只使用本地 SSD 的发起端和示例，免安装 verbs |
| `make target TRANSPORT=local` | 构建本地 Target 模块和 target_ctl |
| `make target TRANSPORT=verbs` | 构建带 RoCE 的 Target |
| `make target-hbm-hcu TRANSPORT=local` | 构建本地 Target 和 HIP HBM 管理程序 |
| `make target-hbm-hcu TRANSPORT=local KFD=1 MF_SITE_DIR="$MF_SITE_DIR"` | 使用 DTK 驱动的 KFD peer 接口注册 HBM，详见 [KFD 配置](target/README.md#hcu-local-kfd) |
| `make -C src/hcu read-hbm-mq LOCAL_ONLY=1 DEPTH=1024` | 仅构建四队列 HBM 只读验证程序 |
| `make test-hcu` | CPU 模拟多队列、完成状态和错误路径 |
| `make -C src/hcu test-device LOCAL_ONLY=1 DEPTH=1024` | 用 HCU 上的模拟队列验证异常隔离和 HIP Graph，无需 SSD 或 Target |
| `make test` | 运行完整无盘回归 |

发起端面向 gfx938，默认使用 `HIP_PATH=/opt/dtk`，完整构建还需要 libibverbs 和 libmlx5 的开发文件。默认 DEPTH 为 2048。上表指定 1024 时产物位于 `build/hcu/gfx938/d1024/` 或 `build/hcu-local/gfx938/d1024/`。编译调用方时应使用相同的 `MFLASHKV_IO_DEPTH`。

- [API 和使用约定](API_IOLINK.md) · [数据通路](DESIGN.md) · [Target 配置](target/README.md)
- [公开头文件](include/mflashkv/hcu.hpp) · [实现](src/hcu/) · [读示例](examples/hcu/read.cc) · [写示例](examples/hcu/write.cc)

## SSD access while the target module is active

Target 独占控制器。仅在可独占的离线实验盘上使用，确认该控制器所有 namespace 的挂载、swap 和其他 I/O 已停止。写示例直接覆盖指定块，可能破坏文件系统。新接口不会继承旧实验驱动的 1 GiB 窗口和命令预算。构建命令不会接管 SSD。

**验证范围**　在 DTK 26.04、gfx938、Linux 4.19 上完成单盘多队列只读验证。KFD 路径的四条 I/O 队列深度分别为 256、512、1024、1024。71 轮共读 272,074 个 4 KiB 页，覆盖 1 GiB 全零窗口，HCU 在设备侧核对结果、SQE 和队列状态。测试时出现两条驱动标为忽略的 NBIO 信息，事后 PCIe AER 和 HCU RAS 错误计数均为零。

后续 [KFD 读写与异常验证](docs/hcu-p0.md) 覆盖单盘和双盘活跃负载、每盘两条队列、16,778 对离散写入读回、HIP Graph 动态计数、真实超时隔离和 WRR 配置回读。未测远端访问、WRR 长期带宽份额和掉电恢复。

## 历史单队列实验

下列记录对应 `/dev/mfhcu` 和 [hcu_lab.hpp](include/mflashkv/hcu_lab.hpp)。旧实验的 `read_submit` 等入口保留在该头文件中。新接口使用 `/dev/mflashkv_target`。两套 Link 与驱动句柄不可混用。

**[5.1 至 5.12 · HCU 直连后端与 Linux 驱动](docs/hcu-direct.md)** 已在 gfx938 上完成单盘、单队列的离散读写验证。Linux 驱动负责控制器接管、KFD peer 映射和停机。HCU 在 HBM 中管理 QID 2 的提交与完成队列，通过 `read_submit`、`read_wait`、`write_submit` 和 `write_wait` 发起 I/O。默认 `make test` 只运行无盘测试。实盘工具需要独立的私有站点配置和外部监护。

- [5.9 异步滑窗读取与计算重叠](docs/hcu-read-59.md)提供显式窗口参数，保留提交和等待分离的接口。
- [5.10 写策略与故障处理](docs/hcu-write-510.md)支持 Normal、BatchFlush 和 FUA。[5.11 离散混合读写](docs/hcu-mix-511.md)校验覆盖写和延迟读取的页面版本。
- [5.12 连续高负载测试](docs/hcu-load-512.md)在同一 1 GiB 实验区完成 123840 批读写。三组均通过数据校验和原值恢复。测试覆盖分钟级有序回放，尚未验证多流并发写入或断电持久性。

**[HCU 本地 I/O 库 v1 · 无盘开发版](docs/hcu-local.md)** 提供 `read_submit`、`read_wait`、`write_submit` 和 `write_wait`。队列和暂存区各 1024 项，每波最多 1023 条。用 `make hcu-test` 运行 CPU 测试，用 `make hcu-graph hcu-graph-debug` 编译 gfx938 两版无盘测试程序。新版只访问进程内存或 HBM，不依赖下方实盘驱动。

## 历史实验

这个仓库还保留三条早期实验路径。最初的 P64 只读基线使用主机内存中的队列。早期读写原型把 I/O 队列放到 HBM，保留每批写入前的主机和驱动核准。下表的单次授权模拟器独立于上方的直连后端。

| 路径 | 队列和数据 | 入口 | 实验边界 |
| --- | --- | --- | --- |
| P64 只读基线 | QID 1 在 DDR，数据在 HBM | [src/bench.hip](src/bench.hip) | 单队列 READ |
| 受限读写 | QID 2 在 HBM，数据在 HBM | [rw/bench.hip](rw/bench.hip) | CPU / HCU 对照，Normal、FUA、BatchFlush |
| 一次授权模拟 | 队列、模拟介质和门铃都在内存中 | [session/sim.hip](session/sim.hip) | 单次授权、多批执行，无真实控制器接口 |

**先运行 `make test`。** 默认只运行 CPU 模型、编译检查和离线镜像测试，不需要 HCU、SSD、root 或厂商驱动。需要 Linux x86-64、支持 C++20 的 g++、GNU Make、Bash、coreutils 和 Python 3。运行时间受线程调度影响。

真实控制器路径仅供审查。历史直连实验曾出现未定性的 NBIO 中断，实盘测试暂停。整理后的版本更换了读写模块名称与 ioctl，尚未在硬件上重新验证。外部看护、备份、设备接管和恢复脚本均不随仓库发布。

- [HBM 读写、写入策略、校验和计时](docs/hbm-rw.md)
- [P64 只读实验环境与安全边界](docs/lab.md)
- [原始只读提交](https://github.com/Zhuwenbopro/MFlashKV/commit/b21270350d9ee18310b6bb6bdd087090ffd83e17)

## P64 只读基线

这个实验让海光 HCU 在一个 64-lane wave 内生成 4 KiB 读命令，**每验完 64 条 SQE 就更新一次 SQ 门铃**。SSD 可以先读取已提交的段，同时 HCU 准备下一段。整批完成项校验通过后，HCU 只更新一次 CQ 门铃。下文用 P64 表示这条路径。

这是受控环境中的单队列原型，独立于上游 MFlashKV。本节的范围为本地 SSD 到 HBM，只支持 READ、NSID 1、512 B 逻辑块和 4 KiB 页。未接入推理服务或远端 RDMA。

### 只读基线测试

Linux x86-64 上使用支持 C++20 的 g++、GNU Make、Bash 和 coreutils。默认目标只在进程内存里运行，先用 `-O3`，再用 ASan 和 UBSan。

```sh
make test
```

[CPU 测试](tests/test_wave.cpp) 直接包含同一份设备代码，用 64 个线程模拟 wave。它记录每次门铃写入，覆盖 SQ/CQ 和 CID 回绕、乱序完成、缺口、重复 CID、超时、分段中止和数据损坏。[逐位测试](tests/test_words.cpp) 检查 SQE 回读映射。每批成功时应看到下列计数。

| 每批请求数 | SQ 门铃次数 | CQ 门铃次数 |
| ---: | ---: | ---: |
| 128 | 2 | 1 |
| 256 | 4 | 1 |
| 512 | 8 | 1 |
| 1024 | 16 | 1 |

有海光 DTK 和空闲 gfx938 卡时可另行编译并运行 HIP 模拟。模拟器使用主机内存模拟控制器和门铃，默认构建不接受 `--read`。它保留整批提交和每 32 条提交两组对照。两类模拟都不能验证 PCIe 排序、真实 DMA 或 SSD 时延。

```sh
make sim
./build/p64-sim --simulate
```

### 读路径

1. **CPU 建队列。** [实验驱动](driver/mf33ro.c) 负责控制器管理命令，固定主机内存中的 SQ 和 CQ，深度均为 2048。通过 KFD peer 接口取得连续 HBM 映射。数据 PRP1 使用 SSD 可访问的 DMA 地址。
2. **HCU 提交。** [`issue<64>` 和 `submit_series`](src/p64.hpp) 每段生成 64 个 READ SQE。[16 个 lane 协作回读一条 SQE](src/verify_lane.hpp)，逐个比较全部 16 个 DWORD。该段通过校验后，lane 0 使用系统范围的 fence 与 release store 更新 QID 1 的 SQ tail。
3. **SSD 传输。** 控制器从主机内存取命令，按 PRP1 把载荷直接 DMA 到 HBM，向主机内存写 CQE。HCU 在准备后续段时非阻塞探测先前的完成项，保留连续完成前缀计数，不提前回收。
4. **HCU 回收。** [`finish_wave`](src/cq_finish.hpp) 以 64 项为一组重新检查全部 CQE。它验证 phase、状态、QID、CID 唯一性和 SQHD，并等待缺失的前序项。全部通过后才写 CQ head，再比对载荷。数据错误会阻止下一批提交。
5. **主机复核。** [HIP 程序](src/bench.hip) 校验记录、队列镜像、目标页和保护区。控制器停止并确认 DMA 静止后才能释放映射。

**实盘代码仅供隔离实验。** 只读约束依赖受信任的程序，映射的门铃页本身没有只读隔离能力。仓库不提供自动解绑、装载模块或接管设备的脚本。可选构建要求单独提供本机配置和匹配的厂商接口，详见[实验环境与安全边界](docs/lab.md)。

### 只读基线的历史实盘结果

下表为同一组非连续 4 KiB 读取的**整批就绪时间 P50**，单位 µs。每组 3 轮，每轮预热 8 批、计入 64 批。起点为 HCU 发令，HCU 直控计到 CQ 回收，CPU 代理计到完成通知对 HCU 可见。两者均不含逐页验数。

| 每批请求数 | CPU 代理 | HCU 整批一次 | HCU 每 64 条 | P64 相对 CPU 降幅 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 127.68 | 142.56 | 120.08 | 5.95% |
| 256 | 206.48 | 252.40 | 182.96 | 11.39% |
| 512 | 356.88 | 456.24 | 299.20 | 16.16% |
| 1024 | 640.08 | 862.08 | 527.60 | 17.57% |

QD1024 时，首段在 27.20 µs 提交，最后一段在 452.80 µs 提交，最后一次提交前已观察到 840 条连续完成项，均为中位数。QD128 时每 32 条提交的中位数更低，为 116.80 µs。

**QD512 有长尾。** 独立复测每条路径各 4096 批，P64 的 P50 / P99 为 299.04 / 926.56 µs，CPU 为 354.88 / 443.36 µs。P64 有 91 批达到 500 µs，集中在前两轮。延迟主要增加在最后一次提交之后，原因尚未确定。

历史测试使用 gfx938，核心 1350 MHz，HBM 875 MHz，固定 8 MiB 读窗口。QD 表示每批请求总数，CPU 原生 NVMe 代理分时运行，四档实际软件在途峰值中位数为 55、60、62、62。结果受缓存、时序和环境影响。读对照使用的独立 CPU 代理和原始实验数据未打包。

## 来源

门铃同步参考 [MiniMax-AI/MFlashKV #33](https://github.com/MiniMax-AI/MFlashKV/pull/33) 的 [HIP 本地路径](https://github.com/MiniMax-AI/MFlashKV/blob/17bd23b8befd3586bbf8b7a6d8e31025bae010f8/src/hip/local.hpp)。控制器初始化改编自同一版本的 [mflashkv_target.c](https://github.com/MiniMax-AI/MFlashKV/blob/17bd23b8befd3586bbf8b7a6d8e31025bae010f8/target/mflashkv_target.c)，保留[上游 MIT 声明](LICENSES/MiniMax-AI-MIT.txt)。内核模块按源文件中的 [GPL-2.0](LICENSES/GPL-2.0.txt) 标识提供。
