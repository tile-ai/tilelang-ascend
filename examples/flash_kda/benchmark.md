**English** | [中文](benchmark_zh.md)

# FlashKDA (Kimi Delta Attention) Forward Benchmark (Ascend)

## 1. Operator

Chunked gated delta-rule linear attention forward, aligned with the official
MoonshotAI/FlashKDA reference (`tests/torch_ref.py` math, replicated in this
directory's test). For every (sequence, head) the kernel maintains a `[D, D]`
state S and advances it in BT=16 chunks: per-token L2 normalization, gated
decay activation, chunk factor packing, an in-chunk coupled solve via the
strictly-lower-triangular `(I+L)^-1` (16-step nilpotent forward substitution),
output query and state update; state serializes across chunks. Variable
sequence lengths via `cu_seqlens`.

```
S ← S ⊙ exp(g_act[t]);  u_t = sigmoid(β_t)·(v_t − k_t·S)
o_t = scale · q_t · S;  S ← S + u_t ⊗ k_t                 (write-then-read)

L   = tril(k_dec · k_invᵀ, −1) ⊙ β_act;  Mqk = tril(q_dec · k_invᵀ)
INV = (I+L)⁻¹;  rhs = β_act ⊙ (v − k_dec · Sᵀ)
U = INV @ rhs;  out = q_dec·Sᵀ + Mqk·U;  ΔS = Uᵀ·k_res
S_next = S ⊙ exp(g_total) + ΔS
```

- Input: q/k/v/g `[1, T, H, 128]` bf16 (q/k L2-normalized upstream), beta
  `[1, T, H]` bf16, A_log `[H]` / dt_bias `[H, D]` fp32, h0 `[N, H, D, D]`
  bf16, cu_seqlens `[N+1]` int32
- Output: out `[1, T, H, D]` bf16, final_state `[N, H, D, D]` bf16
- Reference: MoonshotAI/FlashKDA `tests/torch_ref.py` (12 official cases
  replicated locally, see §7); no published Ascend baseline — absolute numbers

## 2. Hardware & Software

| Item | Value |
|------|-------|
| NPU | Ascend 910 (24 AI cores, 2 AIV subcores per block) |
| CANN | 9.0.0 |
| TileLang | 0.1.4 |
| Framework | torch 2.7.1 + torch_npu 2.7.1.post4 |
| Baseline | PyTorch port of the official reference math (see §4) |
| Measurement | wall clock around synchronized launches; warmup 3, 10 repeats (`bench.py`) |

## 3. Architecture (Expert mode, Cube + dual Vector)

| Component | Choice | Reason |
|-----------|--------|--------|
| Programming model | Expert: explicit UB/L1/L0C, manual `T.Scope("C"/"V")`, manual flag handshake | full control of the C/V ping-pong and memory layout |
| Cube / Vector split | C domain: 7 GEMMs (L, Mqk, v_pred, U, os, out, ΔS) via `gemm_v0` + FIXPIPE; V domain: normalization, gating, factor packing, triangular solve, RHS, output, state | cube GEMMs are <1% of the time; all latency lives in the V-side scalar work and the C↔V handshake |
| Dual AIV | V0 owns q/k/g pipeline + INV solve + Mqk + S rows 0..63; V1 owns v pipeline + RHS + output write + S rows 64..127 | reference kernels use one AIV; both subcores of an Ascend block do useful work |
| State authority | fp32 `S` kept in V-side UB; cube GEMMs read bf16 snapshots through GM workspaces | keeps the chunk-serialized state at fp32 precision (GEMM operands must be bf16; per-chunk state rounding would drift ~4%) |
| INV solve | vectorized row recurrence: transpose + row-broadcast + mul + reduce + sub (5 tile ops/row) | the scalar 16×(mul,add) inner loop measured 36% of total runtime |
| Cross-chunk pipelining | chunk i+1 inputs prefetched into a dedicated UB staging during the cube's G4–G7 window | input load + normalize leaves the serialized chunk chain |
| Precision anchors | Mqk mask includes the diagonal (write-then-read); `k_res = k_inv ⊙ exp(g_total)`; U written bf16 via FIXPIPE (bit-exact with CAST_RINT, verified) | these three are where the chunked math diverges from naive element-wise if mistyped |

## 4. Performance

Shapes: D=128, BT=16, bf16; arithmetic mean of 10 synchronized repeats (kernel warmup 3; golden warmup 1, 3 repeats).

| T | H | PyTorch reference | FlashKDA kernel | speedup |
|---|---|------------------|-----------------|---------|
| 128 | 2 | 41.84 ms | 0.40 ms | ~105× |
| 512 | 8 | 657.5 ms | 0.66 ms | ~996× |
| 1,024 | 16 | 2,528 ms | 1.25 ms | ~2,022× |
| 2,048 | 32 | 10,454 ms | 3.37 ms | ~3,102× |
| 8,192 | 96 | 128,504 ms | **30.31 ms** | **~4,243×** |

The PyTorch reference is the official chunked math ported to torch (fp32
matmuls, bf16 staging); the golden's per-(seq, head) Python loop scales
linearly with T×H, while the kernel's advantage grows with shape because
fixed launch overhead amortizes.

Optimization summary (all measurements in the PR discussion; same bench
method): baseline 101.39 ms → 30.19 ms (**-70.2%**) across 8 key passes —
fine-grained cross-core semaphore split, cross-chunk software pipelining,
vectorized triangular solve (36%→8% of runtime), row-loop elimination
(broadcast + full-tensor ops), static-slice state stores, dual-AIV functional
split, and state split by value dimension.

## 5. Performance Analysis (msprof, T=8192 H=96)

One `msprof op` capture of the final version (96 blocks, task duration
30.03 ms; pipe ratios per block, launch 1):

| Metric | Value |
|--------|-------|
| cube MAC ratio | 0.56% |
| cube scalar ratio | 8.4% |
| cube MTE2 / FIXPIPE ratio | 3.8% / 2.2% |
| AIV0 vector / scalar ratio | 10.4% / 10.1% |
| AIV1 vector / scalar ratio | 4.5% / 8.0% |

Readings:

- The kernel is **not** cube-bound: the "96% cube utilization" in system-level
  counters is block residency, not MAC throughput (0.56% actual). The
  bottleneck is the chunk-serialized state recurrence plus the C↔V handshake
  around it — consistent with the ablation floor: removing all 14 cross-core
  wait/set sites drops the kernel to 20.43 ms (the remaining 9.8 ms is the
  irreducible serial chain).
- Both AIV subcores carry real vector work (10.4% + 4.5%); before the
  dual-core passes AIV1's vector ratio was exactly 0.
- The dominant scalar cost (aiv_scalar 21.1 ms → 13.3 ms over the
  optimization series) tracks the elimination of per-row loops: the INV solve
  went from 757 to 71 wait-flag pairs per chunk, normalization from 160 to 12
  tile ops.

## 6. Reproduce

```bash
# correctness (6 L0 cases, included in this PR)
pytest test_flash_kda.py

# performance (all shapes)
python bench.py
# performance + PyTorch reference baseline
python bench.py --golden
```

The official 12-case sweep (extreme g/bias values) and the fp64 golden cross-validation
are outside this PR's scope (they require local NPU environment and additional
scripts); results summarized in §7.

## 7. Accuracy

`test_flash_kda.py`: 6/6 cases pass (single chunk, typical, arange h0, tail
chunk T=50, varlen seqlens=[37,63], zero h0) with err_ratio ≤ 4.81e-03
(out) and ≤ 3.36e-03 (final_state) against the NPU-verified golden, threshold
5e-3. The official MoonshotAI/FlashKDA `test_fwd` suite (g sweep
{-8,-4,0,+8,±randn} × bias sweep, 12 cases, B=1 T=8192 H=4 D=128, plus
varlen) passes 12/12 against a fp64 sequential golden. bf16 GEMM inputs are
the precision floor; the chunked factorization is mathematically exact (the
state stays fp32 in V-side UB across chunks, only GEMM operands round to
bf16, matching the reference's per-matmul rounding).
