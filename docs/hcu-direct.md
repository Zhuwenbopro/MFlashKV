# HCU 本地 NVMe 直连后端 · 5.1

当前范围是驱动、HIP 库和离线验证。尚未用这版代码接管控制器、运行直连内核或发出实盘命令。默认 [HBM 模拟构建](hcu-local.md) 保持独立，仍可在无盘环境开发。

## 谁负责什么

| 组件 | 职责 |
| --- | --- |
| [Linux 模块 mfhcu](../hcu/driver/mfhcu.c) | 校验私有配置、独占状态和调用者，初始化 Admin Queue，取得 KFD peer 映射，创建一对 QID 2 队列，提供受控的门铃映射和停机接口 |
| [Session](../src/hcu_session.hip) | 在图捕获外分配和清零 8 MiB uncached HBM，校验驱动返回的授权，注册门铃页，创建并回收设备端 Link |
| [直连接口](../include/mflashkv/detail/hcu_direct.hpp) | 区分 HCU 虚拟地址与 SSD DMA 地址，检查整批请求、读写权限和剩余预算 |
| [共享队列代码](../include/mflashkv/detail/hcu_queue.hpp) | 形成命令、发布 SQ、轮询 CQ、搬运数据、处理后续波和批末 Flush |
| [模拟端点](../include/mflashkv/detail/hcu_sim.hpp) | 只参与默认构建。直连库没有模拟介质或模拟 CQE 生产者 |

原来的 `mf33ro`、`mf33rw` 各自保留深度 2048 和原 ioctl。新模块通过 [共享控制器管理代码](../driver/controller.inc) 请求支持到 QID 2，只创建 QID 2 的 I/O CQ 和 SQ。管理队列仍由 CPU 操作，正常 I/O 不需要逐批 ioctl。新旧设备描述符和二进制不能混用。

## HBM 和门铃布局

| 区域 | 相对 8 MiB peer 起点的偏移 | 大小 |
| --- | ---: | ---: |
| 前置保留页 | `0x000000` | 4 KiB |
| 临时数据槽 | `0x001000` | 1024 × 4096 B |
| SQ | `0x600000` | 1024 × 64 B |
| CQ | `0x610000` | 1024 × 16 B |

空隙和尾部均不用于 I/O。驱动只接受 4 KiB 页、连续单段映射、允许的 HCU BAR0、NSID 1 和 512 B LBA。映射不符就拒绝初始化。设备端用 HBM 虚拟地址访问 SQ、CQ 和槽位，控制器用驱动返回的 `dma_base` 寻址。

- 数据命令的 `PRP1 = dma_base + 0x1000 + slot × 4096`，`PRP2 = 0`。
- `SLBA = grant.lba0 + block_id × 8`，`NLB = 7`。应用传入相对块号 0 至 2047，不能直接指定 LBA 或 PRP。
- 门铃页独立于 HBM。QID 2 在 4 B 步长下使用页内偏移 16 B 和 20 B，分别写 SQ tail 和 CQ head。HCU 使用 HIP 注册后的设备指针。
- 逻辑批次可以跨波。队列始终留一项，单波上限 1023。1024 条拆为 1023 + 1，1025 条拆为 1023 + 2。CID 对 65535 取模，CQ 回绕切换 Phase。

## 授权和调用约定

[共享 ABI](../include/hcu_endpoint.h) 的版本为 1。模块参数 `budget` 默认 0，拒绝建立会话。有效预算是 1 至 1,048,576 条命令，由模块和主机匹配确认。模块参数 `policy` 默认为 0，使用只读窗口。新策略编号仅适用于这个 ABI。

| policy | 操作 | 一个 1024 条写批的预算 |
| ---: | --- | ---: |
| 0 | 只读，使用 MF_WINDOW_LBA | 拒绝写 |
| 1 | Normal，普通写 | 1024 |
| 2 | FUA，每条写置 FUA 位 | 1024 |
| 3 | BatchFlush，全部写成功后追加一条 Flush | 1025 |

读写会话的读和写共用同一个 MF_RW_LBA 窗口。每读一页消耗一条。设备端在首次敲门前检查整批，包括后续波的块号、重复写目标、地址范围和预算。预留预算后发生错误不会退回，空批不收费。批末 Flush 失败会使该批写返回错误。已经写入的数据可能保留在介质上。

1. 调用方选择匹配的 gfx938 设备，图捕获前创建 [Session](../include/mflashkv/hcu_session.hpp)。`open(budget, poll_limit, policy)` 先完成 SETUP，再执行 ARM。驱动检查 SQ/CQ 全零后才创建队列。一个会话仅允许映射一次门铃页。
2. 将 `session.link()` 返回的设备指针放入设备端 `IoBatch.link`。实际提交一条链路，参数 `n = 1`。工作量由设备上的 `requests.count` 决定。调用 `read_submit`、`read_wait` 或 `write_submit`、`write_wait`。每个会话只允许一条串行的提交与等待链。跨流或跨图必须显式建立依赖，禁止并发重放同一 Link。
3. 提交使用 32 个线程，等待使用 512 个线程。全部 SQE 和数据写入者在发布前执行系统范围栅栏。默认库关闭 SQE 回读，Debug 库开启 64 B 回读。等待内核从外部 CQ 轮询 Phase，对同一次采样的 64 位完成字段校验 QID、SQHD、CID 和状态。按 CID 搬运读结果、更新 CQ head 并续发。轮询上限按连续空轮次计数，不等于毫秒。
4. 应用保证描述符和页地址合法、读目的页互不重叠，并保留所有源页、目标页、计数和状态数组直到等待内核结束。返回 0 仅表示成功入流。同步后先检查 Link 故障，再消费对应的成功结果。非法描述符可能使状态数组原样保留。不能把旧 Success 当成新结果。
5. 停止新提交并结束所有图引用后，显式调用 `close()`。先同步 HCU、注销并解除门铃映射，再 STOP。控制器确认停机、DMA 静止并释放 peer 映射后，主机才能释放 HBM。若 `retained()` 为真，应保持进程与 HIP 上下文，进入受控恢复流程。不得直接复用链路或释放被引用的内存。

原始门铃页映射允许受信任代码直接发令。授权窗口和预算由设备代码检查，驱动不会逐条拦截命令，无法对恶意或失控的内核提供硬件隔离。只适用于已经离线且独占的实验控制器。驱动不会解绑 Linux 原生驱动，也不检查文件系统和 RAID 归属。

## 构建与离线验证

`make hcu-test` 只使用 CPU 和进程内存。`make test` 还会运行历史原型的回归测试。

- [CPU 直连测试](../tests/test_hcu_direct.cpp) 用独立线程处理门铃、检查完整 SQE、逆序产生 CQE，覆盖 QD1、跨波、三种策略、超时、错误 QID、拒绝越界和地址重叠。
- [CTA 测试](../tests/test_hcu_cta.cpp) 用 32 和 512 个线程检查跨队尾、CID 回绕、逆序搬运和重复写目标。
- [ABI 检查](../tests/hcu_abi_check.sh) 覆盖新旧 ioctl、只读默认值、授权篡改和写入窗口边界。[会话测试](../tests/hcu_session_check.sh) 用模拟 HIP 调用和被替换的 Linux 系统调用检查失败清理与释放顺序。

可选的 `make hcu-direct MF_SITE_DIR=/absolute/path/to/private-config` 只构建 `hcu/driver/mfhcu.ko`、`build/direct/libmfhcu.so` 和 `build/direct/libmfhcu-debug.so`。可分别使用 `hcu-module` 或 `hcu-direct-lib`。调用方编译时使用相同的私有头文件、`-DMF_LAB=1 -DHCU_DIRECT=1` 和匹配的 `HCU_SQE_CHECK`。不要在同一程序中混用两种后端。

私有目录沿用[历史实验配置](lab.md)的 `mf_site.h`、`hycu_peer.h` 和 `hycu.symvers`。只读配置无需提供写窗口。启用新写接口必须额外显式配置 `MFH_DIRECT_WRITES=1`、`MF_RW_LAB_ENABLED=1` 和合法的 `MF_RW_LBA`。写窗口须按 8 个 LBA 对齐，覆盖 16384 个 LBA，前后各留 8192 个 LBA。仓库不存放真实设备标识、私有头文件和介质镜像。

## 独占验证仍待完成

`make hcu-qd1 MF_SITE_DIR=/absolute/path/to/private-config` 只编译模块和 [QD1 只读程序](../tests/hcu_qd1.hip)。只接受禁用写入的配置，开启 SQE 回读，使用只读窗口的第 0 页，命令预算固定为 1。外部监护负责独占、核对原生驱动下的参考页、控制器接管、告警监控与恢复。程序只接受私有 tmpfs 工作目录中的单页 `ref.bin` 和在线监护标记。遇到 `QUARANTINE` 保留进程和资源。不能用超时强杀替代停机确认。

比对项包括 64 B SQE、CQE 的队列位置与状态、预算、门铃次数、暂存槽、应用页和未使用区域。程序先用不同的掩码填充暂存槽和应用页，避免初值与参考数据相同造成误判。只有外部监护确认设备恢复和健康复核成功后，才算完成实盘验证。

5.2 首次实盘验证只做 QD1 读取。需要分别确认控制器身份与归属、基准数据、KFD 连续映射、QID 2 建队、PCIe 门铃、CQE 与载荷可见性、独立读回比对和 STOP 后的恢复。历史 NBIO 告警原因仍未确定。异常时需要保存现场并停止继续发令。离线检查不能证明真实设备 DMA 顺序、超时恢复、性能或掉电持久性。
