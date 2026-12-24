# 5.6 · 单盘 4 KiB 离散读

在同一块 SSD 的 1 GiB 区间内，每次打散读取 262,144 个 4 KiB 页。默认 32 线程提交、512 线程完成的只读实现从 5.05 提升到 7.21 GiB/s。仅把首波提交改为 512 线程，完整交付达到 **8.54 GiB/s**，对应跳过最后一次拷贝的对照为 8.57 GiB/s。Linux 原生 8 核读到主存为 8.50 GiB/s。小于 1% 的差异按接近看待。

## 试验条件

- 2026-12-20，Hygon C86-4G 7490，HCU6 gfx938、DTK 26.04、PCIe 5.0 ×16，YRN3YU2E1600KX 单盘 PCIe 5.0 ×4。SSD 独占，HCU 根据可用显存准入。HCU 两轮 DPM high 采样核心 1349 MHz、显存 875 MHz，结束恢复 auto。
- 沿用原 1 GiB 窗口和两端各 4 MiB 保护区。只读授权为 `MFH_READ_1G=1`、ABI 3，禁止与写授权混用。单 QID、深度 1024、每波最多 1023 条，单批 257 波。每波执行 system fence 和一次 HDP Flush 后敲 SQ 门铃。SQE 回读关闭。
- [地址生成](../tests/hcu_read_order.h)用两组固定种子 20261221 和 19330818 分别打乱盘页与目标页。两组各为一次不放回全排列，连续请求的页号既不相同也不相邻。CPU 和 HCU 使用相同的源页与目标页配对。多核按序列分片，实际到盘先后会随调度改变。工作集局限于原窗口，全量遍历会覆盖所有页，不能代表全盘均匀采样。
- [HCU 计时](../tests/hcu_read_probe.hip)从提交开始到 wait 后 stream 同步结束。含队列检查、首波与后续波、CQ 处理、状态写回及完整路径的拷贝。不含请求列表准备、H2D、监管许可、D2H 验证、会话装卸。净读保留相同队列控制路径，只省略临时槽到最终应用页的拷贝，检查应用页保持预填值。该数字含软件开销，无法单独给出 NAND 带宽。
- [CPU 对照](../tests/hcu_read_native.c)使用 Linux 原生 nvme 驱动、O_DIRECT、独占只读 FD 和 Linux AIO，绕过页缓存。单线程固定在核 86，4 核用 80–83，8 核用 80–87，主存绑定 NUMA 5。预先准备缓冲区和请求，计时从提交或统一放行到最后一条完成校验结束，排除上下文装卸及逐字节检查。CPU 数据到主存即止，未计入送到 HCU 的成本。

## 同盘结果

第二轮 1 GiB 结果排除一次预热，HCU 每项交错测 5 次，CPU 每项 3 次。用每项耗时的中位数换算带宽。1 GiB/s 对应 262,144 次 4 KiB 读每秒。

| 路径 | 并发方式 | ms | GiB/s | 百万 IOPS |
| --- | --- | ---: | ---: | ---: |
| CPU 单核 | QD64 滚动 | 475.016 | 2.105 | 0.552 |
| CPU 单核 | QD1023 滚动 | 464.003 | 2.155 | 0.565 |
| CPU 单核 | 每波 1023，整波收完再提交 | 458.932 | 2.179 | 0.571 |
| CPU 4 核 | 4 × QD256 滚动 | 122.019 | 8.195 | 2.148 |
| CPU 8 核 | 8 × QD128 滚动 | 117.589 | 8.504 | 2.229 |
| HCU 原搬运 base | 32 线程提交 | 197.888 | 5.053 | 1.325 |
| HCU 默认 opt | 32 线程提交 | 138.691 | 7.210 | 1.890 |
| HCU 净读 raw | 32 线程提交 | 138.127 | 7.240 | 1.898 |
| HCU 实验 wide | 512 线程提交 | 117.143 | 8.537 | 2.238 |
| HCU 实验净读 wraw | 512 线程提交 | 116.742 | 8.566 | 2.246 |

**第一处瓶颈是 HBM 临时槽到目标页的搬运。** 第一轮在相同 32 线程提交下，旧实现为 4.983 GiB/s，跳过拷贝为 7.230。仅把 CQ 探测范围限制为 128 得到 5.040。按每组 32、64、128 线程用 16 字节向量拷贝分别为 6.987、5.979、4.635。采用 [HIP #33 的加载顺序](https://github.com/MiniMax-AI/MFlashKV/blob/17bd23b8befd3586bbf8b7a6d8e31025bae010f8/src/hip/local.hpp#L18-L36)达到 7.221。第二轮保留旧实现作对照，默认入口耗时减少 59.197 ms，吞吐提升 42.7%。

[DefaultRead::move](../include/mflashkv/detail/hcu_queue.hpp)继续使用 16 组、每组 32 个线程，每组负责一页。对齐时每线程先连续发出 16 个独立的 64 位加载，再写入目标页，未对齐保留原路径。gfx938 汇编显示展开后的独立加载，read_wait 的 VGPR 从 41 增加到 66，LDS 为 41,096 B，ScratchSize 为 0。插桩组测到拷贝、状态写回和组同步这段累计从约 159.8 ms 降至 83.2 ms。SSD DMA 与搬运可以重叠，所以不能把这段时间等同于省掉拷贝所能节约的总时间。

**第二处瓶颈是首波发布前的串行等待。** 原提交 CTA 仅有 32 线程，却要遍历整个批次检查地址重叠、初始化结果、验证请求并预扣预算。只把 read_submit 改成一个 512 线程 CTA，保留所有检查，耗时又减少 21.548 ms，吞吐再升 18.4%。插桩组 topt、twide 的后续波发布、轮询、检查、搬运和其他合计均约 115 ms，说明差异集中在初始提交。未单独计时各次扫描和 HDP。总吞吐相对同轮旧实现增加 68.9%。

**当前上限的判断。** 实验版完整交付为同配置净读的 99.66%。8 核 CPU 直接读、HCU 净读和 HCU 完整交付都在 8.5 GiB/s 左右。可确认此负载下继续优化拷贝的空间很小。不能据此进一步分开 SSD 控制器、介质、内部缓存、PCIe 和每波排空等待的贡献。5.5 约 4.4 GiB/s 来自刚写完的倒序读，和本轮离散只读的基线不可直接计算加速比。

## 与 MFlashKV 上游的比较

| 案例 | 请求组织 | 结果 |
| --- | --- | --- |
| 本机 HCU 默认入口 | 128 批 × 64 页，每批提交、等待、同步 | 506.5 kIOPS，1.932 GiB/s，批 P50 124 µs、P99 152 µs |
| 本机 CPU 单核 | 相同前 8192 页，QD64 连续补充 | 539.0 kIOPS，2.056 GiB/s |
| [HIP PR #33](https://github.com/MiniMax-AI/MFlashKV/pull/33) 库 API | HBM，每批 64 页 | 274.6 kIOPS，1.048 GiB/s，批 P50 230.3 µs |
| 同 PR 的 HIP 滑动窗口 | HBM，QD64，持续补充 | 652.7 kIOPS，2.490 GiB/s，单请求 P50 见 CQ 82.8 µs、完成拷贝 85.6 µs |
| 同 PR 的 fio 单任务 | io_uring，QD64，回放同一偏移列表 | 649.8 kIOPS，2.479 GiB/s，单请求 P50 82.4 µs |
| [CUDA PR #21 合并后复测](https://github.com/MiniMax-AI/MFlashKV/pull/21#issuecomment-7762981818) | L40S，HBM，1 链路 255 页 / 4 链路 2 流 1020 页 | 0.787 / 0.972 MIOPS，3.00 / 3.71 GiB/s |

本机 64 页批的吞吐用 8192 页除以 128 批耗时之和 16,174 µs。批量 API 要等最慢的请求，并承担两次内核启动。PR #33 常引用的数据使用 MI355X 和 Micron 7450 PCIe 4.0 ×4 的持续补充测试，报告了两个延迟时间点和一组包含拷贝的吞吐，未给出独立关拷贝带宽。当前没有同口径的 HCU QD64 持续补充实测。硬件、队深和调度方式有差别，不按跨机器绝对值给实现排名。

## 流程差异与后续优先级

1. [CUDA](https://github.com/MiniMax-AI/MFlashKV/blob/839b4521682330b5d88a4cdbbef593831fce250f/src/cuda/batch_kernels.cu#L30-L74) 和 [HIP](https://github.com/MiniMax-AI/MFlashKV/blob/17bd23b8befd3586bbf8b7a6d8e31025bae010f8/src/hip/batch_kernels.hip#L28-L76) 先发布第一波，再给未提交的尾部填 NotCompleted。本机目前先为全批写 NotCompleted，第一波又改成 Pending。可在授权检查完成后只初始化尾部，并覆盖发布失败时的状态语义。
2. [本机权限检查](../include/mflashkv/detail/hcu_direct.hpp)分开执行 results_alias_page 与 reserve，随后 post 分波复核部分字段。可合并全批扫描，确保检查结果指针与数据页无重叠后才写结果。只有请求描述符在等待结束前保持不可变时，才考虑消除部分重复复核。CQ 路径可合并错误标志归约，保留 Phase、CID、QID、范围、重复完成与状态验证。
3. [CUDA Local](https://github.com/MiniMax-AI/MFlashKV/blob/839b4521682330b5d88a4cdbbef593831fce250f/src/cuda/local.cuh#L213-L272) 和 HIP Local 的临时槽方案都要送达最终页。若改为 SSD 直写应用页，需要完成应用页的 peer DMA 注册、地址映射和生命周期约束。净读对照会丢弃应用层交付，不能用于推理。
4. 保留 system fence、CTA 同步和提交前的 HDP Flush。HDP 用于 SQE 对 SSD 可见，与 NVMe 持久化 Flush 分开。CUDA 部分平台额外的排序读针对入站 DMA，不能替代本机的发布顺序。监管、预填、回传逐字节校验和保护区检查已在计时之外。优先补齐小批离散读的持续补充对照，记录每请求见 CQ、到最终 KV 页的时间与尾延迟。

## 构建和校验记录

- 通过私有站点配置选择 1 GiB 只读 profile。默认 `make hcu-direct-lib` 继续用 32 线程提交。仅在这个 profile 下可给 HIPFLAGS 附加 `-DHCU_WIDE_READ_SUBMIT=1` 构建 512 线程实验库。其他 profile 使用此开关会编译失败。四个对外接口不变，写策略和旧 ABI 保持原样。
- `make hcu-read-probe` 仅构建实盘对照探针及模块，需默认提交宽度。跳过拷贝的分支仅供测试。[对照探针](../tests/hcu_read_variants.hpp)中 512 线程入口直接调用与库相同的 issue。实盘数字取自该入口，随后封装的 512 线程动态库只做了 HCU 无盘回归。默认入口对象与第二轮实盘构建逐字节相同。
- `make hcu-read-probe-mock` 无需接管 SSD。默认入口与 512 线程动态库都通过 [HBM 模拟控制器](../tests/hcu_read_probe_mock.hip)的 16 个变体，每个 65,537 页，LBA 与目的地址独立打乱、逆序 CQ、逐字带标记。原实盘区内容为零，只读测量可验证覆盖与保护区，不能排除零页之间的错配，也不代表真实 KV 内容或全盘稳态。
- 第一轮 56 批，读程序和 STOP 通过，原生驱动恢复后监管脚本因遗漏 stable_health 出错。随即独立复核内容、SMART 和 AER/RAS 通过。修复监管脚本后第二轮 164 批通过，共 9,445,376 个读请求、9,380 次 SQ 门铃、9,380 次 HDP，无 SQE 回读、无写、无 NVMe Flush。21 项 AER/RAS 计数不变。1032 MiB 含保护区与原始快照相同。CPU 单核及多核两轮 SMART 读命令增量分别为 2,383,872 和 1,572,864，均与逻辑请求数一致，写命令增量均为零。结束时 nvme 驱动已恢复，测试模块及锁已释放。
- 本地 build 目录保留原始样本 stage56-random-20261220.csv、stage56-native-20261220.csv、审计记录 stage56-random-20261220.log 与汇编摘录 stage56-isa-20261220.log。HCU CSV 中 host_us 为微秒，带 t 前缀的记录中 post、poll、check、copy、other 为 25 MHz 计数，post 只含后续波。服务器独立系统盘保留 stage56-read-r1、stage56-read-r2 和 stage56-read-lib-r1。
