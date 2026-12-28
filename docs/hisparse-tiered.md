# HiSparse 的 DDR 与 SSD 统一存储池

本文介绍 SGLang 0.5.18、HIP 和 DeepSeek V4 独立 C4 池的 CPU 参考实现。只替换 C4 的 Host Pool 和换入操作。HiSparse 继续选择 TopK、管理 HBM 热槽和最新槽、执行 HBM LRU。C4 Indexer、C128、SWA、Attention 均沿用原实现。

设备端换入和 Decode Graph 实验使用独立的 [HCU 版接入说明](hisparse-device.md)。

## 读写约定

1. [适配器](../python/mflashkv/sglang_hisparse.py)沿用 HiSparse 的按页分配接口。返回的 int64 槽号由页代次、逻辑页号和页内偏移组成。释放后再分配同一块存储，旧计划会被拒绝。槽号只能经存储池翻译。
2. [存储池](../python/mflashkv/tiered_c4.py)为活跃请求保留跨层写入行。每 256 个原始 token 对应 64 个 C4 槽。Prefill 分段备份，Decode 沿用 HiSparse 的上一压缩项备份规则。每个槽包含 576 B 值和 8 B scale。未满页停留在 DDR，禁止驱逐。
3. 一页写满后，将该页所有层写入后端，成功后才允许驱逐。写失败保留源数据和写入行，独立池可调用 `retry_writes()` 重试满页。上层应中止失败请求，不可把原批重新追加。模拟盘在释放时丢弃对应的内存块。
4. [编解码](../python/mflashkv/c4_blocks.py)把每层的 37,440 B 原生行打包为 10 个 4 KiB 块。每块最多装 7 槽，scale 从块内偏移 4,032 B 开始。块号为 `(page_id * layers + layer) * 10 + slot_in_page // 7`。此格式与旧版单层 Dsv4Replay 和 HiCache 不兼容。
5. HBM 缺页时，原生规划器以 `skip_io=True` 只产生虚拟源槽、物理目的槽和数量。仅处理有效请求和有效列。先取出全部 DDR 命中项，再合并同层同块的缺页读取，校验 CRC32 后解包。每层独立维护页 LRU，按该页在批中最后一次出现的次序更新。超出容量的较旧页只通过临时行返回，已缓存行用 10 位掩码记录有效块。
6. 适配器按原计划将值和 scale 写回同一 HCU 流上的目标槽，后续 Attention 遵守流顺序。规划器先更新 HBM 标签和 LRU。规划或回填出错后，禁止再次换入，须重启该 worker。此版在 CPU 上同步解析计划，尚未实现异步提交、跨 rank 故障恢复或 SSD 直读 HBM。

## 无盘复现

在仓库根目录使用 Python 3.10+ 和 NumPy。适配器测试需要 PyTorch，覆盖文件的测试需要实验镜像中的原始 srt 目录，缺少相应依赖会跳过部分用例。可用 `--every 1` 逐步回放全部合成 TopK。

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export MFLASHKV_SGLANG_SRT=/usr/local/lib/python3.10/dist-packages/sglang/srt
python -B -m unittest discover -s tests/hisparse -v
python -B tests/hisparse/replay_capacity.py --every 1
```

在上述镜像中用一张空闲 HCU 做实际内核对照。生成器先校验 7 个源文件的 SHA-256，再向全新的目录写出 4 个 Python 文件。测试用独立模块加载生成的 Coordinator，不改镜像，不用权重或物理 SSD。HiCache 回归需要能在当前环境导入镜像自带的 SGLang 和 DeepGEMM。

```bash
export HIP_VISIBLE_DEVICES=0
work=$(mktemp -d)
python -B examples/hcu/hisparse_tiered_overlay.py "$MFLASHKV_SGLANG_SRT" "$work/srt"
python -B tests/hisparse/smoke_swap.py --overlay-dir "$work/srt"
python -B tests/hisparse/smoke_lifecycle.py --overlay-dir "$work/srt"
python -B -m unittest discover -s tests/hicache -v
```

- [容量回放](../tests/hisparse/replay_capacity.py)用确定性数据独立生成参考字节，覆盖 21 层、4 条 16K 输入和 128 步。HBM 热集和 TopK 均为合成。
- [单卡换入](../tests/hisparse/smoke_swap.py)对比原版融合换入与分层换入，检查整个设备缓冲区、槽映射、HBM LRU、短序列和填充行。
- [单卡生命周期](../tests/hisparse/smoke_lifecycle.py)实际构造 Coordinator、C4 设备池、C4 分配器和单进程 Gloo 组。全局逻辑分配器、请求、KV 和 TopK 由测试提供。覆盖提前结束、取消、回退、重入和增量备份。

## 接入独立实验容器

[生成器](../examples/hcu/hisparse_tiered_overlay.py)的输出应保存在独立挂载目录，以便在新的模型实验容器中使用。将仓库的 `python` 目录加入容器的 `PYTHONPATH`。下例构建 Docker 挂载参数，`overlay` 指向宿主机可见的生成结果根目录，保留镜像中其余文件。

```bash
srt=/usr/local/lib/python3.10/dist-packages/sglang/srt
mounts=()
for f in model_executor/model_runner.py managers/hisparse_coordinator.py \
         managers/scheduler.py managers/scheduler_components/batch_result_processor.py
do
  mounts+=(-v "$overlay/$f:$srt/$f:ro")
done
```

模型参数示例仅列相关增量。使用 PP=1、共置 Prefill/Decode 和独立 C4 布局。关闭 HiCache、投机解码、共享索引预取、混合 chunk 和图捕获。不要打开全局 `SGLANG_DEBUG_HISPARSE_SKIP_IO`。以下是后续整模验证的起点，单卡测试无需启动服务。

```bash
export SGLANG_DISABLE_HISPARSE_PREFETCH=1
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=0
hisparse_args=(
  --enable-hisparse --disable-radix-cache
  --disable-decode-cuda-graph --disable-prefill-cuda-graph
  --page-size 256 --kv-cache-dtype fp8_e4m3
  --max-total-tokens 131072 --max-running-requests 32
  --hisparse-config '{"top_k":512,"device_buffer_size":1024,"host_to_device_ratio":2,"swap_in_block_size":256,"mflashkv":{"backend":"memory","ddr_budget_mib_per_dp":128,"ssd_budget_mib_per_dp":1024}}'
)
```

移除 JSON 内整个 `mflashkv` 字段即可对照原生 HiSparse。默认内核使用 960 线程，实验镜像在该配置报告 256 的 launch bounds 警告，单卡对照选用 256。模型本身的 `index_topk` 会覆盖 TopK。需要根据实际分配给每个 worker 的请求数和 `size_full` 核对下列预算。

| 预算 | 核算方式 |
|---|---|
| 逻辑容量 | 沿用 SGLang 的 `size_full` 和分配器。页数为 `ceil(floor(size_full / 4) / 64)`。增加模拟盘预算不会自动放大模型的 token 上限。 |
| DDR | 每层行数为 `floor(ddr_budget_mib_per_dp * 2^20 / (layers * 37440))`，也可单独给出 `ddr_rows_per_layer`。默认每个请求表槽含占位槽保留一行，至少再留一行给 LRU。 |
| 后端 | 每个进程至少预留 `逻辑页数 × layers × 40960` 字节。21 层和 512 页需要 420 MiB。此版的 MemorySSD 按写入分配主机内存，另计模拟盘、元数据、临时缓冲和框架内存。 |
| HBM | 单次 Prefill 须能装下尚未完成备份的 C4 数据和其余活跃请求的热槽。检查 SWA、Indexer 等其他池的限制。 |

外部代码可将已打开的 CPU 存储对象包装为 `HostSSD` 并显式注入独立池。所附 SGLang 配置只开启 MemorySSD，没有打开设备或创建队列的逻辑。真实 NVMe 读写、直通 HBM、整模准确率、并发上限和 TPOT 均需单独验证。

## HCU 整模 A/B

本节适用于上述 0.5.18 实验镜像。两组使用相同的 [A/B 生成器](../examples/hcu/hisparse_ab_overlay.py)，用它替换前面的基础生成步骤。输出和挂载仍然只有四个文件。使用隔离的服务，保持整批请求具有一致的采集模式。

```bash
python -B examples/hcu/hisparse_ab_overlay.py "$MFLASHKV_SGLANG_SRT" "$work/ab" --native-torch-pin
export PYTHONPATH="$PWD/python:$PWD/examples/hcu:${PYTHONPATH:-}"
export MFLASHKV_AB_TRACE_DIR="$work/traces"
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=0
```

- 镜像的 C4 原生备份把 CPU 张量地址传给 HCU。实验节点上，普通注册缓冲的 CPU 地址与设备可见地址不同，实际触发过 `transfer_cache_dsv4_mla_kernel` 访存错误。原生对照必须使用 `--native-torch-pin`，启动时验证每层的 PyTorch 锁页张量地址。原生备份内核、融合换入、HBM LRU 和完整 DDR 容量保持不变。MemorySSD 路径不会进入这个分配分支。
- 在该镜像的分离式稀疏 Prefill 设置下，四条长请求出现过从第一个 token 开始全为零的输出，单步 Prefill 也能复现。指定上面的环境变量使用统一 MLA 路径，消费已经过 HiSparse 映射的 HBM 槽。继续使用独立 C4 布局。这里没有启用 unified_kv_triton。
- [客户端](../examples/hcu/hisparse_ab_client.py)用 `--arm` 作为请求 ID 前缀。两组共用输入文件，首次创建时按最大 batch 生成，后续取同一批样本。每次运行必须使用不同的输出文件和 arm 名称。请求固定路由到指定 DP，禁用采样，忽略 EOS，检查输入和输出计数。

```bash
# 在能访问实验服务和权重 tokenizer.json 的环境执行。四请求波次示例。
for mode in trace bench verify
do
  reps=1
  if [ "$mode" = bench ]; then reps=3; fi
  python -Bu examples/hcu/hisparse_ab_client.py --url "$url" --arm "$mode-$arm" \
    --tokenizer "$model" --inputs "$shared/prompts-16384.json" --batch 4 \
    --input-len 16384 --output-len 128 --repeat "$reps" --dp-rank 0 \
    --out "$work/$mode-$arm.json" --no-metrics
done
```

1. `trace-` 为每个真实请求记录 C4 索引、有效 TopK、HBM 命中、缺页、DDR 命中与合并后的 4 KiB 读取数。原生组从完整 DDR 池取回所有缺页。HBM 命中率分母是有效 TopK，DDR 命中率分母是 HBM 缺页。输出 N 个 token 时只汇总前 N−1 个 Decode 步，排除调度重叠带来的多余一步。
2. `bench-` 跳过打点，原生融合内核无需导出计划。先预热两种模板，再统计请求级 `(末 token 到达时间 − 首 token 到达时间) / (N−1)`，同时记录 TTFT 和输出 ID。
3. `verify-` 额外启用 [字节校验器](../examples/hcu/hisparse_ab_verify.py)。MemorySSD 在备份前从设备独立取样，在回填后核对每个实际缺页目标槽的值和 scale。该波次需要独立参考副本，不参与性能统计。

逐层记录位于每个进程独立的 JSONL 文件，按 rid 匹配客户端原始结果。若需要复现本次短校验，将 verify 波次设为 24 个输出 token。对照时逐一核对 `/get_server_info`、原生地址检查、活跃请求数、回收状态和输出 ID。完整生成不一致时，另行查看同组重复生成的差异和任务答案。

## P0 批量换入计时

为独立实验目录复制 Python 包后，用[计时生成器](../examples/hcu/hisparse_p0_overlay.py)给 A/B 覆盖文件和包副本增加探针。使用 Python 3.10+，保持原始仓库和运行中的服务不变。

```bash
work=$(mktemp -d)
cp -a python "$work/python"
python -B examples/hcu/hisparse_ab_overlay.py "$MFLASHKV_SGLANG_SRT" "$work/overlay" --native-torch-pin
python -B examples/hcu/hisparse_p0_overlay.py "$work/overlay" "$work/python/mflashkv"
export PYTHONPATH="$work/python:$PWD/examples/hcu:${PYTHONPATH:-}"
export MFLASHKV_AB_TRACE_DIR="$work/trace"
```

按上文挂载覆盖文件。在容器内运行时将路径换成挂载点。每次只发一波同类请求，等待前一波彻底结束。用同一份 4 × 16K 输入、输出长度 128，三个服务分别配置 MemorySSD 每 DP 256 MiB、128 MiB 或原生完整主机池。

- `bench-` 走正常实现，单独取 TPOT，`trace-` 和 `verify-` 保持原有含义。
- `coarse-` 在 MemorySSD 路径用主机单调时钟计时，分开规划提交、首次同步、计划解析、目标索引、存储池、上传及写入提交。存储池内另记合并读取路径和后端读取的嵌套耗时。
- `detail-` 在两组记录当前流上的事件。原生事件覆盖融合规划和换入，MemorySSD 的第一个事件区间仅包围规划，另一个覆盖上传和两次散写。事件均在整波结束后读取。MemorySSD 同时记录逐块 CRC、解包、提升、结果复制等耗时。逐项打点有扰动，先与粗粒度计时对照。

每个 rank 的 `.p0` 文件每行保存一波数据。同一批每个 C4 层只记一条，按连续 21 层合计一个 Decode 步。主机时间为 ns，事件时间为 µs。首次 `.item()` 可能等待此前排队的模型计算和规划。设备事件与主机区间可能重叠，事件间也可能含主机发射空隙。不得将二者相加，或把整个同步等待算成新增 TPOT。增量备份在另一个流上，单独报告。
