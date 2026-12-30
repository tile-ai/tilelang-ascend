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

下表在 fp32 `ws_delta`、`Div`/`Sqrt` 和同步事件改动之前测得。用相同条件（`fp32_path/tools/perf_regression.py.py`：
bench.py 默认配置，以及仅计 kernel、预热 10 次 / 重复 50 次）重测 review 时的版本与当前版本，
两者在噪声范围内：仅计 kernel 的中位数 900 对 899 us（T=128）、4820 对 4792 us（T=1024）、
32165 对 32153 us（T=8192，H=96）。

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
# 正确性：L0 六用例 + fp32 状态增量套件（12 个官方风格用例、变长/长序列、
# fp64 顺序 golden、状态抵消）
pytest test_flash_kda.py test_fp32_state.py

# 性能（全部 shape）
python bench.py
# 性能 + PyTorch 参考基线
python bench.py --golden

# 证据：向量指令精度、逐阶段误差归因、FP32 路径分层实验、WAR 冒险 A/B、稳定性、bf16-vs-fp32 计时
python fp32_path/tools/intrinsic_precision.py.py
python fp32_path/tools/stage_attrib.py.py -8 zero
python fp32_path/tools/exp_layers.py.py
python fp32_path/tools/diag_war_hazard.py.py
python fp32_path/tools/stress_nan.py.py 50
python fp32_path/tools/perf_regression.py.py
```

## 7. 精度

以下数字均在单颗 Ascend 910 上实测，阈值 5e-3 未改。

`test_flash_kda.py` 6 个 L0 用例（对分块 golden）：review 时的版本 out err 最高 4.8e-3，
现在依次为 0 / 3.6e-5 / 1.2e-6 / 0 / 2.5e-5 / 4.7e-5（单 chunk / 典型 / arange h0 / 尾 chunk /
变长 / 零 h0），final_state 除尾 chunk 为 2.2e-4 外均为 0。

`test_fp32_state.py`：

| 用例 | 结果 |
|---|---|
| 12 个官方风格用例（g ∈ {-8,-4,0,+8,±randn} × bias ∈ {zero,rand}，B=1 T=8192 H=4 D=128，随机 h0） | 12/12 通过：out err 1.7e-4–3.2e-3，final_state 0–3.6e-3（review 时的版本为 6.6e-3 / 1.96 / NaN 等）。对 FP64 顺序 golden，kernel 与分块参考算法同等精确（g=-8：out 4.45e-3 对 4.46e-3；g=0：3.93e-3 对 3.93e-3）。 |
| 变长 [1024, 2047, 4096]，H=3，随机 h0 | 通过（out 3.0e-4，final_state 2.2e-5） |
| T=4096，H=1（256 chunk），随机 h0 与 h0×4 | 通过（out 3.7e-4，final_state 0） |
| FP64 顺序 golden（逐 token 门控 delta rule），T=1024 H=2 | 通过（out 3.98e-3，final_state 2.83e-3） |
| 状态抵消（gate = 0，h0 + ΔS ≈ 0，\|h0\| = \|ΔS\| = 22.5，\|S_final\| = 6.7e-2） | G7 FP32 增量对相同操作数的 FP64 GEMM：最大绝对误差 6.0e-8（相对 1.9e-8）；FP32 搬运与累加：与 bf16(h0 + GM 增量) 逐位一致；BF16 输出舍入：相对 1.7e-3；kernel 对分块 golden 的 final_state：最大绝对误差 2.4e-7（相对 5.2e-6）。review 时的版本在同一输入上 final_state err 为 1.41。 |
| 稳定性：H=8/H=16、T=8192（g = 0、+8、-8）及变长，各 30–50 次 | 0 次 NaN、0 次 Inf、结果逐位一致；review 时的版本在两个 shape 上 5/5 次 NaN，且所有 shape 都出现运行间结果不一致 |

改动及依据（证据脚本在 `fp32_path/tools/`）：

- 状态增量全程 FP32（L0C fp32 → FIXPIPE → GM fp32 `ws_delta` → MTE2 → UB fp32 →
  `S_ub += delta`）；仅 ΔS 的 BF16 往返一项就带来 1.66e-3 的相对误差。
- `T.tile.rsqrt`（L2 归一化）和 `T.tile.reciprocal`（k_inv）在该平台上只是约 1e-3 精度的近似
  （`fp32_path/tools/intrinsic_precision.py.py`：最大相对误差 3.1e-3 / 2.8e-3，而 `Div`、`Sqrt`、
  `Exp`、`Sigmoid` 为 7e-8 量级），已改用 `Div`/`Sqrt`。此前 bf16 GEMM 操作数约有一半元素与
  参考相差 1 个 ulp（`fp32_path/tools/stage_attrib.py.py`）；现在所有 bf16 操作数与参考逐位一致，
  FP32 GEMM 阶段的差异仅为 FP32 累加精度量级。
- 核内事件：全部 ID 在 0–5 且 set/wait 配对；补上了此前缺失的 `V→MTE2`（FP32 quarter
  buffer 复用）、`MTE3→V`（`buf16`/`mqk16`/`h0A`/`h0B` 复用）、`V→MTE2`（`pf16`、
  `Lm`/`Mqk`/`Xinv` 重填）、`FIX→M`（L0C 复用）和 `FIX→MTE2`（`ws_u` 读回、L1 重填）事件。
  review 时的版本在长序列多 head 上会出 NaN（H=8 时 5/5 次）。

BF16 GEMM 输入是精度下限；分块分解数学精确。
