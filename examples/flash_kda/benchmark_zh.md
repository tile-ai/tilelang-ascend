[English](benchmark.md) | **中文**

# FlashKDA（Kimi Delta Attention）前向性能基准（昇腾）

## 1. 算子说明

分块门控 Delta Rule 线性注意力前向，对齐 MoonshotAI/FlashKDA 官方参考
（`tests/torch_ref.py` 数学，本目录测试逐字复刻）。对每个（序列， 头）维护
一张 `[D, D]` 状态 S，按 BT=16 分块推进：逐 token L2 归一化、门控衰减激活、
块内因子打包、严格下三角 `(I+L)^-1` 耦合解算（16 步幂零前代换）、输出查询
与状态更新；状态跨块串行。支持变长序列（cu_seqlens）。

```
S ← S ⊙ exp(g_act[t]);  u_t = sigmoid(β_t)·(v_t − k_t·S)
o_t = scale · q_t · S;  S ← S + u_t ⊗ k_t                 （先写后读）

L   = tril(k_dec · k_invᵀ, −1) ⊙ β_act;  Mqk = tril(q_dec · k_invᵀ)
INV = (I+L)⁻¹;  rhs = β_act ⊙ (v − k_dec · Sᵀ)
U = INV @ rhs;  out = q_dec·Sᵀ + Mqk·U;  ΔS = Uᵀ·k_res
S_next = S ⊙ exp(g_total) + ΔS
```

- 输入：q/k/v/g `[1, T, H, 128]` bf16（q/k 上游已 L2 归一化）、beta
  `[1, T, H]` bf16、A_log `[H]` / dt_bias `[H, D]` fp32、h0 `[N, H, D, D]`
  bf16、cu_seqlens `[N+1]` int32
- 输出：out `[1, T, H, D]` bf16、final_state `[N, H, D, D]` bf16
- 参考实现：MoonshotAI/FlashKDA `tests/torch_ref.py`（官方 12 用例本地
  逐字复刻，判定口径见 §7）；昇腾无已发表基线——以下为绝对数字

## 2. 软硬件环境

| 项 | 值 |
|------|-------|
| NPU | Ascend 910（24 个 AI core，每 block 2 个 AIV 子核） |
| CANN | 9.0.0 |
| TileLang | 0.1.4 |
| 框架 | torch 2.7.1 + torch_npu 2.7.1.post4 |
| 基线 | 官方参考数学的 PyTorch 移植（见 §4） |
| 计时 | 同步启动 wall clock；预热 3 次、重复 10 次（`bench.py`） |

## 3. 架构（Expert 模式，Cube + 双 Vector）

| 组件 | 选择 | 原因 |
|-----------|--------|--------|
| 编程模型 | Expert：显式 UB/L1/L0C、手动 `T.Scope("C"/"V")`、手动旗标握手 | 完全掌控 C/V 乒乓与内存布局 |
| Cube/Vector 分工 | C 域：7 个 GEMM（L、Mqk、v_pred、U、os、out、ΔS）走 `gemm_v0` + FIXPIPE；V 域：归一化、门控、因子打包、三角求解、RHS、输出、状态 | Cube GEMM 不到总时间 1%；延迟全部在 V 侧标量工作与 C↔V 握手 |
| 双 AIV | V0 管 q/k/g 流水 + INV 求解 + Mqk + S 行 0..63；V1 管 v 流水 + RHS + 输出写回 + S 行 64..127 | 参考实现仅用单 AIV；本实现让 block 的两个子核都做有效工作 |
| 状态权威 | fp32 S 保存在 V 侧 UB；Cube GEMM 通过 GM workspace 读 bf16 快照 | 分块串行状态保持 fp32 精度（GEMM 操作数必须 bf16；逐块状态舍入会产生约 4% 漂移） |
| INV 求解 | 向量化行递推：转置 + 行广播 + 乘 + 规约 + 减（每行 5 条 tile 算子） | 标量 16×(mul,add) 内层循环实测占总运行时间 36% |
| 跨块流水 | chunk i+1 输入在 Cube 的 G4–G7 窗口内预取到专用 UB 暂存 | 输入加载+归一化离开串行块链 |
| 精度锚点 | Mqk 掩码含对角（先写后读）；`k_res = k_inv ⊙ exp(g_total)`；U 经 FIXPIPE 直写 bf16（与 CAST_RINT 逐位一致，已验证） | 这三处是分块数学与朴素逐元素实现最容易出错的地方 |

## 4. 性能

Shape：D=128、BT=16、bf16；10 次同步重复的 wall clock 算术平均值（kernel warmup 3、golden warmup 1、golden 重复 3 次）。

| T | H | PyTorch 参考 | FlashKDA kernel | 加速比 |
|---|---|------------------|-----------------|---------|
| 128 | 2 | 41.84 ms | 0.40 ms | 约 105× |
| 512 | 8 | 657.5 ms | 0.66 ms | 约 996× |
| 1,024 | 16 | 2,528 ms | 1.25 ms | 约 2,022× |
| 2,048 | 32 | 10,454 ms | 3.37 ms | 约 3,102× |
| 8,192 | 96 | 128,504 ms | **30.31 ms** | **约 4,243×** |

PyTorch 参考为官方分块数学的 torch 移植（fp32 matmul、bf16 暂存）；
golden 的逐 (序列, 头) Python 循环与 T×H 线性增长，kernel 优势随 shape
增大（固定启动开销被摊薄）。

优化摘要（全部测量见 PR 讨论；同一 bench 方法）：基线 101.39 ms →
30.19 ms（**-70.2%**），8 项关键优化——细粒度跨核信号量拆分、跨 chunk
软件流水、三角求解向量化（占总时间 36%→8%）、逐行循环消除（广播 + 整张量
算子）、状态静态切片存储、双 AIV 功能切分、按 value 维状态拆分。

## 5. 性能分析（msprof，T=8192 H=96）

最终版本的一次 `msprof op` 采集（96 block，任务时长 30.03 ms；逐 block
管道占比，launch 1）：

| 指标 | 值 |
|--------|-------|
| Cube MAC 占比 | 0.56% |
| Cube scalar 占比 | 8.4% |
| Cube MTE2 / FIXPIPE 占比 | 3.8% / 2.2% |
| AIV0 vector / scalar 占比 | 10.4% / 10.1% |
| AIV1 vector / scalar 占比 | 4.5% / 8.0% |

解读：

- kernel **不是** Cube 约束：系统级计数里的"96% cube 利用率"是 block
  驻留率而非 MAC 吞吐（实际 0.56%）。瓶颈是 chunk 串行状态递推加上围绕
  它的 C↔V 握手——与消融下限一致：删除全部 14 处跨核 wait/set 后 kernel
  降至 20.43 ms（剩余 9.8 ms 为不可约串行链）。
- 两个 AIV 子核都承担真实向量工作（10.4% + 4.5%）；双核优化之前 AIV1 的
  vector 占比恰好为 0。
- 标量主导成本（aiv_scalar 21.1 ms → 13.3 ms）与逐行循环的消除轨迹一致：
  INV 求解从每 chunk 757 对 wait-flag 降到 71 对，归一化从 160 条 tile
  算子降到 12 条。

## 6. 复现

```bash
# 正确性（L0 六用例，随 PR 提交）
pytest test_flash_kda.py

# 性能（全部 shape）
python bench.py
# 性能 + PyTorch 参考基线
python bench.py --golden
```

官方 12 用例（g/bias 极端扫描）与 fp64 golden 交叉验证不在此 PR 范围内
（依赖本地 NPU 环境及额外脚本）；结果见 §7。

## 7. 精度

`test_flash_kda.py`：6/6 用例通过（单 chunk、典型、arange h0、尾 chunk
T=50、变长 seqlens=[37,63]、零 h0），对 NPU 验证 golden 的 err_ratio
≤ 4.81e-03（out）与 ≤ 3.36e-03（final_state），阈值 5e-3。官方
MoonshotAI/FlashKDA `test_fwd` 套件（g 扫描 {-8,-4,0,+8,±randn} × bias
扫描，12 用例，B=1 T=8192 H=4 D=128，另含 varlen）对 fp64 顺序 golden
12/12 通过。bf16 GEMM 输入是精度下限；分块分解数学精确（状态跨 chunk 在
V 侧 UB 保持 fp32，仅 GEMM 操作数舍入到 bf16，与参考的逐 matmul 舍入
一致）。
