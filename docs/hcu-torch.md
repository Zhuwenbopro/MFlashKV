# PyTorch HCU Tensor 读写

`mflashkv.HcuStorage` 将一条本地 NVMe 队列交给当前进程使用。每次调用在指定设备的 PyTorch 当前 HIP 流上完成，逐页检查 NVMe 结果并同步后才返回。数据路径为 Tensor 所在 HBM ⇄ 已注册的 HBM 槽 ⇄ SSD。请求描述符与完成状态经过 CPU，Tensor 载荷无需经主机内存中转。

## 构建与无盘测试

在仓库根目录执行。使用匹配的 DTK 环境、支持 HIP 的 PyTorch 和与 Target 一致的队列深度。共享库使用私有 C ABI，由 Python 通过 ctypes 加载，编译时无需 libtorch 头文件。

```bash
source /opt/dtk/env.sh
make -C src/hcu torch-bridge LOCAL_ONLY=1 ARCH=gfx938 DEPTH=1024 HIP_PATH=/opt/dtk
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -B tests/hcu/test_torch_storage.py -v
```

生成物为 `build/hcu-local/gfx938/d1024/libmflashkv_torch.so`。更新 Python 包时须同步构建共享库，新的读接口需要 `mf_torch_read`。导入和单元测试不会接管磁盘。测试使用模拟设备，覆盖默认只读、模式切换、重复页、越界检查、流传递和错误处理。

## 读取策略

`HcuStorage(..., read_mode="shuffled")` 默认使用滑动窗口并重排请求。也可以给单次 `read_into` 或 `read_pages_into` 传入 `read_mode`，不改变句柄的默认值。写入始终按逻辑顺序分批执行 FUA。

| read_mode | 行为 |
|---|---|
| `batch` | 原始分批读，每批最多为队列深度减一，逐批取回状态并同步 |
| `window` | 按调用方顺序发出初始窗口，完成并搬走数据后持续补发 |
| `shuffled` | 滑窗按伪随机顺序提交，源页与对应的目标地址一起重排，返回的 Tensor 布局不变 |

滑窗模式每段最多准备 32,768 个 4 KiB 请求，硬件在途请求数仍不超过队列深度减一。每个句柄只缓存最近一次重排的索引表，按请求个数复用，地址和偏移在每次调用时重新绑定。读取更长的 Tensor 会分段执行。每条队列在主机和设备各使用约 2.75 MiB 请求与结果区，另有约 128 KiB 主机索引表。数据量较小或已离散的读取应在目标工作负载上比较三种模式。

以下代码中的 `disk` 是已打开的句柄，至少保留了 8 个页，当前设备与它匹配。

```python
dst = torch.empty((3, 4096), device="cuda", dtype=torch.uint8)
disk.read_into(dst, offset=2)                         # 相对页 2、3、4
disk.read_pages_into(dst, [7, 0, 7])                  # 输出按 7、0、7 排列
disk.read_into(dst, offset=2, read_mode="batch")      # 只覆盖本次调用
```

`read_pages_into` 接收相对页号，每个输出页对应一个整数，允许重复。调用前检查整组页号，包括后续分段。执行中发生 I/O 错误时丢弃整个目标，关闭出错的句柄，不会自动切换模式重试。

## 使用已分配的测试区

**写入会覆盖对应的裸盘数据。** 由具备权限的管理进程先确认控制器空闲，独占盘和测试范围，在另一块盘上备份原始数据并校验，然后按 [Target 的 KFD 步骤](../target/README.md#hcu-local-kfd) 准备 HBM 队列。每个进程独占一条已注册到同一物理 HCU 的 QID。容器内 `device` 使用进程可见的编号，`index` 是 Target 的控制器序号。二者都可能与宿主机编号不同。管理进程必须存活到客户端关闭队列。

下面的函数只适用于已分配、已备份且允许覆盖的范围，调用方需要显式提供起始页和长度。所有页号及偏移的单位均为 4096 字节。示例使用 2048 页。

```python
import torch
from mflashkv import HcuStorage


def verify_scratch(*, device, first_block, block_count, index, qid):
    if block_count != 2048:
        raise ValueError("expected exactly 8 MiB of dedicated scratch space")
    with torch.cuda.device(device):
        # Build finite BF16 values in HBM. Every page has a different pattern.
        i = torch.arange(2048 * 1024, dtype=torch.int32, device=f"cuda:{device}")
        bits = (i & 4095) + ((i >> 12) << 16) + 0x3F003F00
        src = bits.view(torch.bfloat16).view(2048, 16, 128)
        dst = torch.full_like(src, -8)
        with HcuStorage(
            library="build/hcu-local/gfx938/d1024/libmflashkv_torch.so",
            device=device, index=index, qid=qid,
            first_block=first_block, block_count=block_count, writable=True,
        ) as disk:
            disk.write(src[:1025])
            disk.write(src[1025:], offset=1025)
            disk.read_into(dst)
            if not torch.equal(src.view(torch.uint8), dst.view(torch.uint8)):
                raise IOError("SSD round trip changed tensor bytes")
            dst[-1].zero_()
            disk.read_into(dst[-1], offset=2047)
            if not torch.equal(src[-1], dst[-1]):
                raise IOError("offset read failed")
```

测试结束或发生异常时，外部管理进程负责停止队列、恢复原生 NVMe 驱动并验证设备身份。独立核对写入内容及保护区后，按备份恢复测试范围、持久化并重新打开设备比较。Python 上下文管理器只关闭客户端 Link，不负责备份、接管或恢复。

## 原始分批模式的 8 MiB 验证记录

在一张 gfx938 HCU 和一块本地 NVMe SSD 上，使用 PyTorch 2.11.0、KFD 注册的 HBM 队列和深度 1024 完成了以下功能验证。读写使用 PyTorch 非默认流。

| 检查 | 结果 |
|---|---|
| 只读检查 | HCU 读回 8 MiB 全零测试区，默认只读句柄拒绝写入 |
| Tensor 写入和读回 | 在 HCU 上生成形状为 `[2048, 16, 128]` 的 BF16 Tensor，分 1025 页和 1023 页写入，再读到独立的 Tensor。8,388,608 字节全部相同 |
| 偏移读取 | 清空目标最后一页后，单独读取偏移 2047 的页，内容一致 |
| 独立核验 | 切回原生 NVMe 驱动，直接读取并与 CPU 独立生成的参考数据比较，2048 页全部一致，前后各 4 MiB 保护区未改变 |
| 数据恢复 | 恢复测试区并执行 fsync，关闭后重新打开设备，包含保护区的 16 MiB 与备份逐字节一致 |

这组早期验证只覆盖分批同步读写的正确性，未测量吞吐量或与推理并行时的延迟。

## 滑窗与重排验证

在单张 gfx938 和一块本地 NVMe SSD 上，深度 1024，CPU 与 HCU 使用本地 NUMA 节点。128 MiB 测试区包含 32,768 个不同的非零页。完整写入后，三种读模式均通过逐字节及前后保护区校验。覆盖 1、1023、1024、1025 页的连续读取与离散读取，以及含重复页的 32,769 页跨段读取。原生 NVMe 驱动另行核验了写入数据，测试区恢复并重新打开校验通过。

以下是同一次复测中包含描述符准备、传输、流同步和状态检查的 `read_into` 带宽。单位为十进制 GB/s。每个尺寸预热一次，计时 7 次，轮换配置顺序，取中位时间换算。校验在计时外完成。

| 连续 Tensor | batch | window | shuffled |
|---|---:|---:|---:|
| 8 MiB | 2.75 | 4.86 | 5.92 |
| 32 MiB | 3.42 | 6.24 | 8.09 |
| 128 MiB | 3.63 | 6.73 | 9.10 |

这些数值只描述该单盘工作集。另一轮非零数据 32 MiB 的 `shuffled` 为 7.62 GB/s，全零测试区为 10.87 GB/s。小批离散读未必获得相同收益。

## 约束

- 默认只读，写入需显式传 `writable=True`。限定范围为 `[first_block, first_block + block_count)`，读写的 `offset` 相对于首块。范围校验在 Python 和 C++ 两层执行。QID 本身不隔离 LBA，调用者应保证不同客户的物理范围互不重叠。
- 使用本卡上具有连续、普通 strided 存储的 Tensor，非空且总字节数为 4096 的整数倍。按原始字节传输，调用者管理 dtype、形状和版本。读取会原位修改目标，目标不能要求梯度。推理 Tensor 应在推理模式下操作。
- `write` 使用每命令 FUA。一次调用可能拆成多批，失败时存在部分写入的可能。失败的读取应丢弃整个目标，关闭异常队列并由管理程序处理恢复。调用者在完整写入成功前不得发布缓存索引。
- 保持设备、Tensor 和分配有效，使用者自行同步跨流依赖。Graph 捕获期间禁止调用。每个句柄串行执行，不能跨 fork 使用。请用 `with` 或显式 `close()` 释放资源。
- 验证范围为 gfx938 的单卡单盘本地 HBM 路径。不能根据单盘校验推断多盘和主机拷贝并发时的正确性。SGLang 缓存索引、异步调度、多卡负载和推理并发仍需单独适配与验证。
