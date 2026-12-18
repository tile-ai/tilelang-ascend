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
| 主 kernel | 每个 block 负责一行的 `pages_per_block` 个连续 64-pool 页；两个 AIV 各负责 `pages_per_block // 2` 个**整页**、按页对解码：先发 A 页拷贝，B 页拷贝插在 A 页解码链中段；Cube 与后处理按同样的页对粒度（2 次 128x128 key 读、2 次 128x32 GEMM、2 次 fixpipe、2 次分数拷贝） | 页对把逐页语句再减半，并让 B 页的 MTE2 藏在 A 页解码后面；128x32 GEMM 在 L0 预算内（L0A 32KB、L0C 16KB） |
| 页批大小 | `pages_per_block` 默认取"每行刚好铺满 AI Core 数"的页数，上限 8；宿主把它向上取到 4 的倍数，最大接受 16 | 默认 8 来自旧构建的实测最优（优于 1/2/4/16 页）；自动核间同步按"每次迭代 2 页"发一对 flag，flag 计数器在超过 16 页时饱和挂死（16 页用例已覆盖，安全） |
| 有效性掩码 | 归约后在 kernel 内用 Select 把无效 lane 覆盖为 -inf（不是加 -inf 掩码）：无效页在解码时标记，未被 `[pool_start, pool_end)` 完全覆盖的 batch 在 128 lane 的 1D 向量上计算范围掩码；完全覆盖的 batch 跳过范围掩码 | 去掉独立 mask kernel（原占约 25% 设备时间）；fast path 使常见的全区间输入不付掩码开销；Select 直接覆盖被 clamp 的替代页里的 NaN，而不是让 NaN + (-inf) 泄漏 |
| CV 交互 | 显式 `workspace_keys` / `workspace_scores` GM 缓冲，各一对 producer/consumer；自动核间同步 | `threads=2` 的 vid-reduction 路径会 mis-split 本 kernel 的子区域拷贝与小 compare/broadcast/index（已用 probe 证实） |
| FP8 路径 | `k_cache` uint8 + kernel 内位级 E4M3 解码 | A2/A3 无 FP8 数据通路；字节与参考 cache 一致 |
| 宿主适配 | 仅 metadata 校验（无 `.item()`/device 读）；padded 输出 + 视图 | 热路径上不产生 D2H 往返 |

## 4. 性能（kernel-only，图捕获回放）

形状：page_size=64、head_dim=128、32 个 indexer 头、pool 区间全有效、页表覆盖
全部页（上游测试使用的形态）。

| R（行数） | max_num_pools | grid（block 数） | 页/块 | kernel-only（us） | ns / pool-row |
|----------|---------------|------------------|-------|-------------------|---------------|
| 2 | 128 | 2 | 4 | 11.7 | 45.7 |
| 8 | 1,024 | 16 | 4 | 17.6 | 2.15 |
| 4 | 32,768 | 128 | 8 | 139.2 | 1.06 |
| 32 | 32,768 | 1,024 | 8 | 989.3 | 0.94 |

8、4、32 行走配对内核（一个 block 负责相邻两行的同一 pool 页块；R=8 使用宿主默认的 4 页/块）；
R=2 行走单行内核（配对两行会把两行串行到同一个 block，见 §4.2）。四行都包含（适用的）行配对、
跳过不活跃 block、scale 后移、页对预取、17 指令解码与 Select 掩码（§8）。
R=2 只启动 2 个 block（20 个 AI Core 中的 2 个，占用率 10%；宿主把它的 1 页/块取整为 4），
受 launch/prologue 支配，所以它的 ns/pool-row 是 R=32 shape 的约 49 倍。相对上一构建
（`405575d2`，独立页表），同设备交错 A/B：R=4 144.1 → 139.2 us（−3.4%）、
R=32 1,054.6 → 989.3 us（−6.2%），输出逐位一致（`max_diff=0`）；R=2 11.7 us、R=8 17.6 us。
更早各步：17 指令解码 + Select 掩码 −6.8%~−7.4%（相对 `a1f8e48f`），scale 后移
−1.8%~−2.4%（R=4）/ −2.1%~−2.2%（R=32），跳过不活跃 block −0.4% / −0.2%（全区间）。
相对本 PR 的首个版本（664.9 / 4,978.9 us）当前构建快 4.78x / 5.03x，相对 8 页/块的优化前
基线（330.5 / 2,557.5 us）快 57.9% / 61.3%。大 shape 同构建多次测量差异小于 2%；
受 launch 支配的小 shape 跨会话有数个百分点波动。

### 4.1 不活跃 block 场景（走跳过分支）

当行的 `[st, en)` 与 block 的 pool 跨度无交集、`st >= min(en, max_num_pools)` 或页表行
非法时，整个 block 走跳过分支（全部 lane 为 `-inf`；配对内核里要两行都不活跃才跳过）。以下为
加入跳过分支那一步的实测（kernel-only，图捕获回放；当前构建保留该分支）：

| 场景 | 活跃 block | 上一构建 | 当前构建 | 变化 |
|------|-----------|----------|----------|------|
| R=4、32,768 pools、居中 25% 窗口 | 64 / 256 | 146.6 us | **73.5 us** | **−49.9%（2.0×）** |
| R=4、32,768 pools、空行 | 0 / 256 | 148.9 us | **66.1 us** | **−55.6%（2.25×）** |
| R=8、1,024 pools、ppb=8、25% 窗口 | 16 / 16（每行两个 block 都含活跃页） | 19.6 us | 19.8 us | +1.1%（噪声） |

三种场景的输出与 `-inf` 掩码都逐位一致。25% 窗口未达到理想 4×，因为 256 个 block 仍要
走一遍 grid：被跳过的 block 仍付 prologue（元数据读）、一次 `-inf` 填充和每批 512 B
logits 写回（约为完整 block 代价的 44%），且活跃 block 分散在 20 个 AI Core 上。

### 4.2 两行配对与共享页表场景

行数为正偶数且 ≥4 时按相邻两行配对：一个 block 负责两行的同一 pool 页块。两行的
`page_table_rows` 相同则映射到相同物理页，key 与 scale 只解码一次、Cube 的 key 加载复用；
页表行不同的对把 row 1 解码进第二个 workspace slot（grid 减半，也摊薄了 per-block 开销）。
奇数行与 1~2 行的小 batch 用单行内核。同设备交错 A/B，基线 `405575d2`（kernel-only，图捕获回放，
输出逐位一致 `max_diff=0`）：

| 场景 | 页表 | 上一构建 | 当前构建 | 变化 |
|------|------|----------|----------|------|
| R=4、32,768 pools、ppb=8 | 各行独立 | 144.1 us | **139.2 us** | **−3.4%** |
| R=32、32,768 pools、ppb=8 | 各行独立 | 1,054.6 us | **989.3 us** | **−6.2%** |
| R=4、32,768 pools、ppb=8 | 所有行共用一行页表 | 143.8 us | **99.6 us** | **−30.8%（1.44×）** |
| R=32、32,768 pools、ppb=8 | 所有行共用一行页表 | 1,049.1 us | **678.0 us** | **−35.4%（1.55×）** |
| R=8、1,024 pools、ppb=4（默认） | 所有行共用一行页表 | 24.0 us | **17.8 us** | **−26.1%（1.35×）** |

共享页表行时每行的解码与 Cube key 加载减半（大 shape 1.44~1.55×，R=8/1,024 为 1.35×）。
独立页表的收益来自 grid 减半与 per-block 开销摊薄（R=4 −3.4%、R=32 −6.2%）。配对 R=2 会把两行
串行放到一个 block，实测 14.3 us（单行 11.5 us），所以 R≤2 与奇数行保留单行内核（此处 R=2 为
11.7 us）。R=8/1,024、ppb=8 共享时只剩 8 个 block（20 个 AI Core 未占满）无收益（19.7→20.0 us），
宿主默认在该 shape 选 ppb=4（16 个 block）。

## 5. 性能分析

msprof（`op`，R=4 / 32,768 pools，512 个 AIV，单次 launch，AIV 每 block 均值）：

| 管道（AIV） | 首版（int32 解码） | int16 解码 | 后处理合并 | 整页方案 | 页对预取 | 17 指令解码 + Select 掩码 | scale 后移 |
|-------------|--------------------|------------|------------|----------|----------|---------------------------|-----------|
| Task Duration | 284.9 us | 252.4 us | 221.8 us | 176.4 us | 159.7 us | 149.5 us | 145.6 us |
| AIV block 时间 | 20.94 us | 18.38 us | 16.02 us | 12.65 us | 11.42 us | 10.65 us | 10.33 us |
| vector | 10.66 us (51.0%) | 7.51 us (41.3%) | 6.35 us (39.8%) | 6.41 us (50.7%) | 6.35 us (55.6%) | 5.61 us (53.1%) | 5.24 us (51.3%) |
| scalar | 16.36 us (78.1%) | 13.64 us (74.0%) | 10.21 us (63.7%) | 8.63 us (68.2%) | 8.57 us (75.0%) | 7.76 us (72.8%) | 7.82 us (75.5%) |
| MTE2 | 4.29 us (20.5%) | 4.37 us (23.8%) | 4.46 us (27.8%) | 2.73 us (21.6%) | 2.70 us (23.6%) | 2.75 us (25.7%) | 2.74 us (26.6%) |
| MTE3 | 2.21 us (10.6%) | 2.22 us (12.2%) | 2.50 us (15.7%) | 1.03 us (8.1%) | 1.04 us (9.1%) | 1.07 us (10.1%) | 1.06 us (10.4%) |
| 其余（同步等待、仅标量） | 3.78 us (18.1%) | 4.28 us (23.3%) | 2.53 us (15.8%) | — | — | — | — |
| AIV MTE2 + MTE3 指令数 | 51 | 51 | 43 | — | — | — | — |
| AIC block 时间 | 16.52 us | 13.78 us | 13.42 us | 11.02 us | 10.07 us | 9.27 us | 9.25 us |
| AIC cube | 0.48 us (2.9%) | 0.48 us (3.5%) | 0.48 us (3.6%) | 0.38 us (3.5%) | 0.38 us (3.8%) | 0.38 us (4.1%) | 0.38 us (4.2%) |

Task Duration 是单次带 msprof 串行化的 launch（在 scale 后移构建上采集，早于跳过 block 与
行配对；当前构建的图捕获回放见 §4.2）；§4 的图捕获回放口径约为 139.2 us，低约 4%。

- int16 解码只改变了 vector 管道：每个 AIV block −3.15 us（−29.5%），
  MTE2/MTE3 基本不变，说明 GM 流量没有变化（符合设计）。scalar 也降了
  −16.6%，因为指令数从 19 条减到 17 条、大多数 repeat 数减半。
- 后处理合并改变的是发射开销：vector −1.16 us（48 条小指令变成 6 条大
  指令），scalar −3.43 us（不再逐页读页表和 scale，少 8 条 DMA 指令），
  同步等待 −1.75 us；MTE3 增加 0.28 us，因为 8 次 logits 拷贝改为连续
  发出并等待同一个显式 V → MTE3 flag。AIC block 时间随 AIV 变化，因为
  Cube 主要在等 vector 侧。
- 整页方案改变的是拷贝与发射通道，不是 vector：MTE2 −38.8%、MTE3 −58.8%、
  scalar −15.5%，AIC block −17.9%（GEMM 8 → 4 次）；vector 持平
  （6.35 → 6.41 us）——解码从"每页两次、每次 17 条"变成"每页一次、20 条"，
  元素工作量不变，说明之前"每条指令 45~50 ns 固定开销"的模型在这条链上
  不成立。kernel-only 分别 −19.3%（R=4）和 −21.2%（R=32），输出逐位一致。
- 页对预取的收益来自重叠本身：AIV block 12.65 → 11.42 us（−9.7%），
  而各管道忙时基本不变（vector 6.41 → 6.35、MTE2 2.73 → 2.70、MTE3 1.03 → 1.04、
  scalar 8.63 → 8.57）；AIC block 随之 11.02 → 10.07 us。kernel-only 分别
  −9.4%（R=4）和 −10.7%（R=32），输出逐位一致。
- 17 指令解码每页去掉 3 条取尾数指令（次正规候选直接用去符号字节）：vector
  6.35 → 5.61 us（−11.6%），scalar 8.57 → 7.76 us（每页少 3 条指令），AIV block
  11.42 → 10.65 us，AIC 随之 10.07 → 9.27 us。kernel-only 为 −6.8% / −7.4%
  （R=4 / R=32）。
- scale 后移（评审 §3 第 1 行）：对非负 per-pool scale 把 `s` 移到 32 头归约之后
  （`sum_h w_h relu(s x_h) = s * sum_h w_h relu(x_h)`），每批 16 KB 的 scale 广播与
  4096 次乘法变成 1 次 128 lane 乘法；权重广播提出批循环。vector 5.61 → 5.24 us
  （−0.37 us），AIV block 10.65 → 10.33 us；scalar 基本持平（7.76 → 7.82 us），
  因为每 block 的守卫（两步 `reduce_min` + 一次标量读 + 一个运行时分支）加回了一点。
  含负或 NaN scale 的 block 走原 per-head 顺序（同一 kernel 内 `if (0 <= scale_ok)`），
  数值契约不变。kernel-only 两次交错 A/B：−1.8% / −2.4%（R=4）、−2.2% / −2.1%（R=32）。
- kernel 仍然是延迟/发射受限，不是带宽受限：139.2 us 下逻辑 GM 流量（含
  workspace 往返约 119.3 MB 读写）除以耗时约 857 GB/s。这是含 L2 命中的逻辑
  吞吐，不是 HBM 带宽，不能据此推出 HBM 时间下限；各管道忙时可重叠
  （scalar、vector、MTE 并行），不能相加当作单一利用率。
- scale 后移之后，MTE2 + MTE3 合计 3.80 us（占 AIV block 的 37%）；vector
  为 5.24 us（51%），scalar 7.82 us（76%）。每对页里有一页的 MTE2 藏在
  另一页解码后面；MTE3 仍不重叠（此前双缓冲实测回归 +7%，已回退）。
  Cube 基本空闲（AIC 时间的 4.2%），因为每 2 页才一次 128x32 GEMM，很小。
- 多页合块是去掉 per-block 开销的关键：同一 kernel 在 1 页/块时 543 us；
  8 页/块基线 330 us，当前构建 139.2 us（图捕获回放）。再往上受核间 flag
  计数器限制（超过 16 页会饱和挂死；16 页用例已覆盖且安全，默认 8 页）。

### 5.1 与 roofline 的距离

本 kernel 的算法自身下限（唯一输入读取、每页一次 64x32x128 GEMM、int16 解码与后处理都取峰值）
在 R=4 / 32,768 下约为 40 us：读 14.4 us、Cube 3.4 us、向量解码 32.8 us、后处理 5.5 us，属向量受限。
该下限不含 A2 无法避免的约 100 MB workspace 往返（Vector 不能写 L1，解码后的 key 与分数必须经 GM 交换）。
当前 139.2 us 约为该下限的 3.5 倍；逻辑 GM 吞吐约 857 GB/s（含 L2 命中，不是
HBM 带宽），AIV block 由 scalar 发射（76%）与 vector（51%）主导，不是带宽或
矩阵乘受限（管道忙时可重叠，分开报告而不相加）。剩余差距来自架构：
CV 经 GM 交换与逐元素向量工作量是最大的两项。本实现不是 roofline 级高性能。已实测无空间的方向：
解码双缓冲（真机 +7%，已回退）、消除逐页页表标量读（<2%，已关闭）、去掉逐迭代 `if` 屏障
（静态 `PIPE_ALL` 19→11，A/B +0.3~1.1%，scalar 不变，已回退——屏障数不是瓶颈）；整页方案的收益来自
逐页语句与 Cube 链减半、页对预取的收益来自一页 MTE2 与另一页解码的重叠，都不是减少向量元素操作。

## 6. 端到端（含宿主适配，墙钟）

| R（行数） | max_num_pools | E2E（us） |
|----------|---------------|-----------|
| 2 | 128 | 387 |
| 8 | 1,024 | 401 |
| 4 | 32,768 | 354 |
| 32 | 32,768 | 2,565 |

小 shape 的 E2E 由宿主主导：kernel 本身只有 11.7~17.6 us，而本环境单次调用约
350~400 us（校验 + JIT 派发 + workspace 分配 + launch）。宿主适配只做
metadata 校验（不读 device 数值），墙钟里没有额外的 D2H 往返。该表是基线
宿主测量，受宿主负载影响且不随 kernel 改动逐次重测；性能门禁以 §4 的
kernel-only 数字为准。R=32 一行仍含上一构建的 1,645.8 us kernel，当前 kernel
为 989.3 us。

## 7. 精度

`test_example_glm53_kpool_fp8_mqa_logits.py` 全部用例通过（19/19）。比较是
位置敏感的：先严格比较 `-inf` 掩码，再对有限 logits 用 `rtol=2^-10`、
`atol=2^-16` 校验（冒烟用例 max diff 1.953e-3，容差内）。metadata（`uint8`
字节、`int32` 索引）按精确比较。用例覆盖全区间、部分/空/非页对齐区间、无效
页表项、非 64 倍数 `max_num_pools`、多页合块（含被宿主向上取到 4 的倍数的
`pages_per_block`，以及每 block 16 页即多趟 2 页后处理）、跳过 block（边界块 + 写 4 批 `-inf` 的跳过块 + 空区间行 + 非法页表行）、共享页表行的行对（不同区间）、混合共享/独立配对（一对跳过、一个负 scale 回退）、奇数与 1~2 行 batch 的单行内核、每行两个 block 的部分
区间（每个被完全掩码的 128 lane 批都精确，是下面 Select 掩码顺序的回归用例）、scale 路径矩阵（正非 2 次幂 scale、混合符号权重、6 个数量级、同一 launch 内负 scale 走回退路径）、
无效页元数据变体
（负索引、越界正索引、非法页表行）且被 clamp 的替代页含 NaN scale、零物理页
输入（全 -inf、不 launch）、全部有限 E4M3 字节
模式的穷举扫描、空输入
no-launch 路径与负向参数校验。常规用例使用非负头权重（gated indexer 的实际
形态）：此时 32 头求和没有相消，fp32 容差成立；scale 路径用例另含一组固定 seed
的混合符号权重（同一容差内），而强相消的混合符号权重仍超出该容差口径，属
已知边界。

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
- 后处理每次处理 `POST_BATCH_PAGES = 2` 个整页（128 lane），在一个
  `[128, 32]` 分数 tile 上完成：2 次 8 KB 分数拷贝（每页一条语句，与 Cube
  的写 1:1 配对），scale 广播、乘法、ReLU、权重广播、乘法、32 头归约各发
  一次，每个 AIV 每批一次 512 B 的 logits 写回。解码循环顺带暂存每页的
  scale，并给无效页打上 `-inf` 标记，后处理不再逐页读页表。范围掩码只在
  batch 未被 `[pool_start, pool_end)` 完全覆盖时计算，使用 128 lane 的
  1D 向量（两个整页，无需补齐）。scale 和归约结果通过 `reinterpret`
  别名读取，自动同步 pass 看不到，因此对应的交接（scale 广播前的
  MTE2 → V、logits 拷贝前的 V → MTE3）用事件 id 0 显式发出；16 页的 block
  分四趟处理，趟间有显式的 MTE3 → V flag。实测（后处理合并这一步）：
  243.1 → 211.7 us（R=4）、1,868.7 → 1,645.8 us（R=32）；整页方案随后降到
  170.4 / 1,288.2 us。
- 整页方案：每个 AIV 负责 `pages_per_block // 2` 个整页，而不是每页的
  32-pool 半页。int16 解码每 64x128 整页跑一次（该步为 20 条向量指令，下面
  的解码简化后为 17 条），Cube 每
  2 页一次 128x32 GEMM，后处理每次 2 个整页（128 lane）。解码链去掉了全部
  3 个常量掩码 buffer：符号位用移位-减法、尾数用两次移位，subnormal 幅度
  暂存进 `key_ub` 本身，使 64-pool 解码仍能装进 UB。实测：211.1 → 170.4 us
  （R=4，−19.3%）、1,635.1 → 1,288.2 us（R=32，−21.2%），输出逐位一致；
  MTE2 −38.8%、MTE3 −58.8%、scalar −15.5%、AIC −17.9%，vector 持平。
- 页对预取：每个 AIV 按页对解码。先发 A 页的 key/scale 拷贝，
  B 页拷贝插在 A 页解码链的中段（正规幅度拼接与次正规候选之间）——auto sync 因此把 MTE2 → V flag 放在
  A 的拷贝之后（A 的解码只等 A），B 的 MTE2 在 A 解码后半段运行。Cube 与
  后处理用同样的页对粒度，每个 workspace 仍是每次迭代 2 个 producer/consumer
  拷贝。宿主把 `pages_per_block` 向上取到 4 的倍数，保证页对对称。实测：
  173.0 → 156.8 us（R=4，−9.4%）、1,288.2 → 1,150.9 us（R=32，−10.7%），
  输出逐位一致（两次交错 A/B：R=4 172.8→156.9、173.1→156.8；R=32
  1,288.3→1,151.1、1,288.2→1,150.9）；AIV block 12.65 → 11.42 us 而各管道
  忙时基本不变（同一构建在上一 base 上测得 153.5 / 1,145.8 us，会话间测量
  差异 <2%）。
- 去掉逐迭代 `if` 屏障（无分支有效性 fill、无条件 MTE3→V flag 序列、两行
  scale/mask 拷贝）：静态 `PIPE_ALL` 19 → 11，但 A/B 实测 +0.3~1.1% 变慢，
  scalar 管道不变（8.56 → 8.57 us）→ 屏障数不是瓶颈（已回退）。
- 范围掩码改为两次就地 `Select(logits_v, m1, logits_v, -inf)`，不再用加法
  掩码 buffer：旧的加法形式在 compare/select 后把向量单元留在 count 模式，
  紧随的 repeat-2 add 会越界读写相邻 buffer；整页构建的布局恰好无害，页对
  构建的布局不再无害（ppb=16 + 部分区间时出现确定性 NaN）。页无效掩码也改为
  Select 覆盖（`compare(mask_b1 >= 0)` + `Select(logits_v, m1, logits_v, -inf)`），
  被 clamp 的替代页含 NaN scale 时不会泄漏 NaN + (-inf) = NaN；范围掩码在其后
  应用。
  两次范围 `CompareScalar` 必须都放在两次 `Select` 之前：AscendC 的 count 版
  `Select` 结尾会 `ResetMask()` + `SetMaskNorm()`，紧随其后的 `CompareScalar`
  会在 norm mask 模式下运行，把 mask 高位的 lane 按错误 stride 写出（由评审脚本
  `--fraction 0.25` 在 R=8 / P=1024 / ppb=8 暴露：`a1f8e48f` 中每个被完全掩码的
  批次有 32 lane 保持有限值）；回归用例
  `test_glm53_kpool_logits_partial_range_multi_block` 覆盖该形状。
- 解码链简化：次正规候选直接用去符号字节。`n < 8` 时低 3 位就是 `n`，掩码
  `(n - 8) >> 15` 丢弃其他 lane（`n >= 8` 时候选为 `n * 2^-9`，对 `n <= 127`
  在 bf16 中精确），因此取尾数的 3 条指令（`>> 3`、`<< 3`、相减）是冗余的。
  解码链为 17 条 tile 指令/页（13 条 int16、1 条 fp16、3 条 fp32），CPU 位级
  模型对 254 个有限 E4M3 码与 20 指令链逐位一致；少掉的 3 条指令也让 B 页
  拷贝在 A 页链中提前 3 条发出。
- scale 后移到 32 头归约之后（评审 §3 第 1 行）：非负 scale 时后处理在 32 头求和后
  统一乘 `s`（`sum_h w_h relu(s x_h) = s * sum_h w_h relu(x_h)`），每批 16 KB 的
  scale 广播与 4096 次乘法变成 1 次 128 lane 乘法，权重广播提出批循环。解码后
  对 `scales` 做两步 `reduce_min` + 一次标量读（`with T.Scope("V")`）；最小值为负
  或 NaN 时在同一 kernel 内走原 per-head 顺序，契约不变。实测 −1.8%~−2.4%（R=4）、
  −2.1%~−2.2%（R=32）；vector 5.61 → 5.24 us，AIV block 10.65 → 10.33 us。
- 跳过无活跃 pool 的 block（评审 §3 第 2 行）：当行的 `[st, en)` 与 block 的 pool 跨度
  无交集、`st >= min(en, max_num_pools)` 或页表行非法时，整块只做 `-inf` 填充并每批写
  512 B logits，解码循环、scale 的 `reduce_min`、Cube 循环与后处理循环都放进 `else`
  分支；AIC 与两个 AIV 用同一标量条件，跳过时不发/不等跨核 flag，非跳过路径的 flag
  配对不变。全区间输入不变（−0.4% / −0.2%，逐位一致）；R=4 / 32,768 居中 25% 窗口
  （64/256 block 活跃）快 2.0×，空行快 2.25×；R=8 / 1,024 / ppb=8 的 25% 窗口每行两个
  block 都含活跃页，不触发跳过（+1.1%，噪声）。
- 两行配对与共享页表解码（评审 §3 第 3 行）：正偶数行数 ≥4 时一个 block 负责相邻两行的同一
  pool 页块，奇数行与 1~2 行 batch 用单行内核。两行 `page_table_rows` 相同的行对映射到同一批
  物理页，key 与 scale 只解码一次、Cube key 加载复用；row 1 的 key 加载/解码放在 AIC 与 AIV
  两侧对称的 `if shared == 0` 分支里，自动跨核同步按同步点配对，被跳过的拷贝两侧也跳过 flag。
  批内先 row 0 后 row 1，各自权重、scale 分支与范围掩码；共享时 row 1 的 scales/无效页标记为
  row 0 的拷贝。相对 `405575d2`：独立页 −3.4%（R=4）/ −6.2%（R=32，grid 减半）；共享页表
  1.44×（R=4）/ 1.55×（R=32）/ 1.35×（R=8/1,024，解码与 key 加载减半）。配对 R=2 会把两行
  串行到一个 block（14.3 us vs 11.5 us），故 R≤2 与奇数行保留单行内核。
- 边界修复：`num_blocks == 0` 时宿主直接返回全 `-inf`（不 launch，避免 kernel
  把页索引 clamp 到空 cache）；输出视图的 docstring 写明准确的连续性条件
  （`max_num_pools` 等于 padded 宽度）。
- `T.Pipelined` 解码双缓冲：此前的 redefinition 失败来自流水循环体内的
  `T.reinterpretcast` 局部声明。把别名提到循环外后，4 页
  `T.Pipelined(num_stages=2)` 探针已能编译并在真机逐位正确。但集成进 kernel
  后真机实测 +7% 回归：Cube 每页链与 AIV 解码链等长，暂存页使 Cube 起点后移，
  省下的 MTE3 变成等 Cube，因此 kernel 保留单缓冲形态。
