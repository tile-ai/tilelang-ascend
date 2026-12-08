[English](benchmark_fp8_mqa_logits.md) | **中文**

# GLM-5.3 K-Pool FP8 MQA Logits 性能基准（昇腾）

## 1. 算子说明

GLM-5.3-Flash 稀疏注意力 indexer 的分页池化历史打分。对每个 query 行，在
有效 pool 区间 `[pool_start, pool_end)` 内按 `pool_page_table` 从调用方持有
的分页 FP8 cache 中 gather 池化 key（E4M3 字节用 `uint8` 承载），用与压缩器
写入时相同的位级方案反量化，计算 32 个 indexer 头的打分（`keys @ query^T`），
乘缓存的 per-pool scale，经 ReLU gate 与按头加权后归约为每个 pool 一个 FP32
logit。范围外或无效页的输出为 `-inf`。

```
blk         = pool_page_table[page_table_rows[r], p // 64]
off         = p % 64
logits[r,p] = sum_h relu( dot(q[r,h,:], decode(k_cache[blk, off, :])) * scale_cache[blk, off] ) * w[r,h]
              当 p ∈ [pool_start[r], pool_end[r]) 且页有效
            = -inf 其他情况
```

- 输入：`query` [R, 32, 128] bf16（E4M3 值域无损承载；调用方把 per-head query
  scale 折入 `weights`）、`k_cache` [num_blocks, 64, 128] uint8（压缩器写出的
  E4M3 字节位模式）、`scale_cache` [num_blocks, 64] fp32、`weights` [R, 32]
  fp32、`pool_page_table` [num_page_rows, max_pages] int32、`page_table_rows`
  / `pool_starts` / `pool_ends` [R] int32
- 输出：`logits` [R, max_num_pools] fp32（kernel 写满 64-pool 对齐的 tile，
  宿主返回 `[:, :max_num_pools]` 视图）
- 参考实现：tile-ai/tilelang 主仓 `examples/kpool` 的
  `glm53_kpool_fp8_mqa_logits_reference`；判定口径见 §7

## 2. 软硬件环境

| 项 | 值 |
|------|-------|
| NPU | Ascend 910B3（Atlas A2） |
| CANN | 9.2.0 |
| 框架 | torch 2.7.1 + torch_npu 2.7.1.post4 |
| 基线 | 该算子在昇腾上没有已发布基线（下表为绝对耗时） |
| 测量口径 | NPUGraph 图捕获回放，kernel-only；每图 10/4/1 次调用（按 shape），20 次回放；三次运行取中位 |

## 3. 架构设计（每次调用一个 kernel）

| 组件 | 选择 | 理由 |
|-----------|--------|--------|
| 主 kernel | 每个 block 负责一行的 `pages_per_block` 个连续 64-pool 页；两个 AIV 各负责每页的 32-pool 半页：clamp 页表读、整半页 gather、整半页 E4M3 解码；Cube 每页一次 64x32x128 GEMM；Vector 做 scale、ReLU、按头权重、32 头归约与掩码；每个半页一次静态写回 | 多页合块摊薄每块的 query 加载、页表 metadata 与核间握手的开销；页级 GEMM 满足 L0 分形约束，L0C 累加器 8KB |
| 页批大小 | `pages_per_block` 默认取"每行刚好铺满 AI Core 数"的页数，上限 8 | 910B3 实测 8 页/块优于 1/2/4/16 页；自动核间同步按页发一对 flag，flag 计数器在 16 页以上会饱和挂死 |
| 有效性掩码 | kernel 内按 `[32 pools, 32 heads]` tile 生成 0 / -inf，归约后相加；全有效页走 fast path 直接跳过 | 去掉独立 mask kernel（原占约 25% 设备时间），且 compare/select 都高于 256B 向量指令下限 |
| CV 交互 | 显式 `workspace_keys` / `workspace_scores` GM 缓冲，各一对 producer/consumer；自动核间同步 | `threads=2` 的 vid-reduction 路径会 mis-split 本 kernel 的子区域拷贝与小 compare/broadcast/index（已用 probe 证实） |
| FP8 路径 | `k_cache` uint8 + kernel 内位级 E4M3 解码 | A2/A3 无 FP8 数据通路；字节与参考 cache 一致 |
| 宿主适配 | 仅 metadata 校验（无 `.item()`/device 读）；padded 输出 + 视图 | 热路径上不产生 D2H 往返 |

## 4. 性能（kernel-only，图捕获回放）

形状：page_size=64、head_dim=128、32 个 indexer 头、pool 区间全有效、页表覆盖
全部页（上游测试使用的形态）。

| R（行数） | max_num_pools | grid（block 数） | 页/块 | kernel-only（us） | ns / pool-row |
|----------|---------------|------------------|-------|-------------------|---------------|
| 2 | 128 | 4 | 1 | 8.8 | 34.4 |
| 8 | 1,024 | 16 | 8 | 25.4 | 3.1 |
| 4 | 32,768 | 256 | 8 | 243.1 | 1.85 |
| 32 | 32,768 | 2,048 | 8 | 1,868.7 | 1.78 |

当前数字包含 fast-path mask、bit-sign 解码与 int16 lane 解码（§8）。相对
上一构建（283.5 / 2,166.6 us），int16 解码分别快 14.2%（R=4）和 13.7%
（R=32）；相对最初优化前基线（330.5 / 2,557.5 us），整个 kernel 累计快
26.4% 和 26.9%。四行均在同一构建上重测，同构建多次测量差异小于 2%
（R=32 两次测量为 1,838.2 与 1,868.7 us）。

## 5. 性能分析

msprof（`op`，R=4 / 32,768 pools，512 个 AIV，单次 launch，AIV 每 block 均值）：

| 管道（AIV） | PR head（int32 解码） | int16 解码 | 变化 |
|-------------|----------------------|------------|------|
| Task Duration | 284.9 us | 252.4 us | −11.4% |
| AIV block 时间 | 20.94 us | 18.38 us | −12.2% |
| vector | 10.66 us (51.0%) | 7.51 us (41.3%) | **−29.5%** |
| MTE2 | 4.29 us (20.5%) | 4.37 us (23.8%) | +1.9% |
| MTE3 | 2.21 us (10.6%) | 2.22 us (12.2%) | +0.5% |
| scalar | 16.36 us (78.1%) | 13.64 us (74.0%) | −16.6% |
| AIC block 时间 | 16.52 us | 13.78 us | −16.6% |
| AIC cube | 0.48 us (2.9%) | 0.48 us (3.5%) | — |

Task Duration 是单次带 msprof 串行化的 launch；§4 的图捕获回放口径约为
243.1 us，低约 4%。

- int16 解码只改变了 vector 管道：每个 AIV block −3.15 us（−29.5%），
  MTE2/MTE3 基本不变，说明 GM 流量没有变化（符合设计）。scalar 也降了
  −16.6%，因为指令数从 19 条减到 17 条、大多数 repeat 数减半。AIC block
  随 AIV 同步缩短，因为它主要在等 vector 侧。
- kernel 仍然是指令发射受限，不是带宽受限：252.4 us 下有效带宽约
  120 MB / 252.4 us ≈ 475 GB/s，约为 1.2 TB/s HBM 峰值的 40%；每 block
  的 UB GM→UB / UB→GM 带宽占用率只有约 0.11% / 0.13%。
- 改动后 scalar（13.64 us，74%）是 AIV 上最大的一条，vector 7.51 us（41%），
  MTE2 + MTE3 合计 6.59 us（36%）。仿真时间线（smoke 4 block 与 16 block ×
  2 页）显示变化只落在 VECTOR 管道（union 1.38 → 1.18 us、2.74 → 2.26 us，
  −14% / −18%）；VECTOR × MTE2 重叠仍然很低（0.12~0.34 us，按 shape 约
  占 MTE2 的 2%~20%），MTE3 始终不与 vector 重叠。16×2 仿真把 key 拷贝的
  MTE3 时长建模成基线的约 1.6 倍，而真机 MTE3 不变，说明仿真对 MTE3 等待
  的归因不可靠；能下的结论只是"MTE 仍没有被藏住"。后两步因此保持原目标：
  后处理按 block 合并（更少、更大的向量指令，降低发射/同步开销）与解码
  双缓冲（把 MTE2/MTE3 藏到计算后面，最终以真机 A/B 裁决）。Cube 基本空闲
  （AIC 时间的 3.5%），因为每页的 64x32x128 GEMM 很小。
- 多页合块是去掉 per-block 开销的关键：同一 kernel 在 1 页/块时 543 us；
  8 页/块基线 330 us，当前构建 243.1 us。再往上受核间 flag 计数器限制
  （16 页会挂死，8 页安全）。

## 6. 端到端（含宿主适配，墙钟）

| R（行数） | max_num_pools | E2E（us） |
|----------|---------------|-----------|
| 2 | 128 | 387 |
| 8 | 1,024 | 401 |
| 4 | 32,768 | 354 |
| 32 | 32,768 | 2,565 |

小 shape 的 E2E 由宿主主导：kernel 本身只有 9.6~32 us，而本环境单次调用约
350~400 us（校验 + JIT 派发 + workspace 分配 + launch）。宿主适配只做
metadata 校验（不读 device 数值），墙钟里没有额外的 D2H 往返。该表是基线
宿主测量，受宿主负载影响且不随 kernel 改动逐次重测；性能门禁以 §4 的
kernel-only 数字为准。

## 7. 精度

`test_example_glm53_kpool_fp8_mqa_logits.py` 全部用例通过（11/11）。比较是
位置敏感的：先严格比较 `-inf` 掩码，再对有限 logits 用 `rtol=2^-10`、
`atol=2^-16` 校验（冒烟用例 max diff 1.953e-3，容差内）。metadata（`uint8`
字节、`int32` 索引）按精确比较。用例覆盖全区间、部分/空/非页对齐区间、无效
页表项、非 64 倍数 `max_num_pools`、多页合块（含非页对齐的合块尾块）、全部有限 E4M3 字节模式的穷举扫描、空输入
no-launch 路径与负向参数校验。测试数据使用非负头权重（gated indexer 的实际
形态）：此时 32 头求和没有相消，fp32 容差成立；混合符号权重大数相消会超出该
容差口径，属已知边界。

## 8. 优化记录

- 全有效页走 fast path，直接跳过 `-inf` 掩码；部分有效/无效页保留通用路径。
  R=4 / 32,768 pools 下 kernel 时间约降低 12%。
- E4M3 符号改为直接设置 FP32 符号位，去掉符号乘法，节省一条向量指令和
   16 KB UB。
- E4M3 解码改为直接在 int16 lane 上拼 BF16 位模式：正规值幅度为
  `(nos << 4) + 0x3C00`，次正规值 `m3 * 2^-9` 走 fp32，两者用算术右移掩码
  （`(nos - 8) >> 15`）合并，不再用 compare/select。共 17 条向量指令
  （15 条在 8 KB int16 tile 上，2 条在 16 KB fp32 tile 上），替代 19 条
  16 KB int32 指令，且与 int32 链逐位一致。实测 283.5 → 243.1 us（R=4）、
  2,166.6 → 1,868.7 us（R=32）。这条链的形状来自以下工具链事实：
  `Compare`/`Select` 只支持 half/float（int32 仅 `EQ`），int16 版本无法
  编译；`Cast` 白名单没有 `int16 <- uint8`、`bfloat16 <- int16`（分别要经
  fp16 / fp32）；自然路径的 int16 `Or` 在真机上结果错误，因此符号位改用
  `Add` 合并。
- 最终幅度是通过 `key_ub` 的 int16 视图写入的。自动同步 pass 按物理地址
  配对 buffer，看不到该别名，因此 `workspace_keys` 拷贝前的 V → MTE3
  交接用显式 flag 完成（`T.set_flag("v", "mte3", 0)` / `T.wait_flag`；
  事件 id 按管道对独立计数，本 kernel 的自动同步没有发出 V → MTE3 flag，
  因此该管道对的 id 0 空闲）。
- `T.Pipelined` 解码双缓冲：此前的 redefinition 失败来自流水循环体内的
  `T.reinterpretcast` 局部声明。把别名提到循环外后，4 页
  `T.Pipelined(num_stages=2)` 探针已能编译并在真机逐位正确；把它集成进
  kernel（以及 `AUTO_SYNC=False` + 手动 buffer 的退路）留作后续工作。
