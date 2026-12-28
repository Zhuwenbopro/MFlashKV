# HiSparse C4 SSD 回填实验

如需验证 DDR 和模拟 SSD 共用逻辑槽的路径，请使用 [HiSparse 分层 C4 存储池](hisparse-tiered.md)。两者的盘上布局不同。

[实现](../python/mflashkv/hisparse_c4.py)对接 SGLang 0.5.18 的 DeepSeek V4 C4 缺页计划。它在一层的设备槽中回填缺页。本模块未接管模型调度或 GPU 图捕获，未提供完整的 HiSparse SSD 后端。

## 数据布局与调用

- 源区从预留的相对块 0 开始，存放同一层的物理 C4 行。每行 64 个槽，先排 64 份 576 B 的值，再排 64 份 8 B 的缩放因子，末尾填充至 37,440 B。该布局与 [HiCache](hicache.md) 的多层扁平页面不同，不能复用同一段 SSD 数据。
- 用 SGLang 的 `load_cache_to_device_buffer_dsv4_mla(..., skip_io=True)` 产生计划。把 `miss_src`、`miss_dst`、`miss_count` 和可选的 `num_real_reqs` 组成字典。目的槽必须对应本次分配的物理行。
- [C++ 映射](../src/hcu/hisparse_c4.hpp)在 CPU 上检查边界、合并 4 KiB 读块，每个缺页只上传四个 32 位字段。[HIP 回填](../src/hcu/hisparse_c4.hip)在每个 wave 内同时处理值和缩放因子。
- 仅使用独占的只读 [HcuStorage](hcu-torch.md) 队列。调用前确认其他流已完成对相关张量的访问。计划会提前改变 LRU 与槽位索引，回填成功后才可以执行注意力。失败时撤销规划或重置请求，禁止消费部分结果。

```python
from mflashkv.hisparse_c4 import Dsv4Replay

# 在初始化阶段复用工作区，block_count 与只读 store 的预留块数一致。
replay = Dsv4Replay(library=library_c4, block_count=block_count,
                    top_k=128, max_requests=1, device=0)
stats = replay.replay(store, plan, device_buffer)
```

## 无盘验证

在有可用 HCU、对应 SGLang 内核和 DTK 的环境中，从仓库根目录执行。

```bash
make -C src/hcu LOCAL_ONLY=1 ARCH=gfx938 DEPTH=1024 hisparse-c4
PYTHONPATH=python python tests/hcu/hisparse_c4.py \
  --lab-dir tests/hcu --library-c4 build/hcu-local/gfx938/d1024/libmflashkv_c4.so \
  --memory --rounds 2 --warmup 1
```

[实验](../tests/hcu/hisparse_c4.py)使用真实的 SGLang 规划和 DDR 回填内核，TopK 输入由脚本生成。参数 `--memory` 使用 HBM 中的模拟盘。实盘测试需先完成[独占与保护流程](../target/README.md)，将 `--memory` 换成 `--library-hbm`、`--first-block` 和 `--block-count` 的实际值，建议传入 `--pattern` 指向与整段 SSD 匹配且各页不同的非零参考文件。若省略参考文件，实验会先读盘建对照，无法独立发现初次读取就存在的错页。测试本身不写盘。

性能对照保持缺页计划、物理块顺序、设备槽和数据相同，轮换 DDR、原 NumPy 方案及新方案的先后次序。每轮检查计划、值、缩放因子、未写的槽和边界。耗时包含规划和同步回填，排除了 TopK 生成、校验、注意力及模型执行。
