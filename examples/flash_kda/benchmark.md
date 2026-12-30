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

The table below was measured before the fp32 `ws_delta` / `Div`/`Sqrt` / sync changes. Re-measured
with the reviewed commit and the current kernel under identical conditions
(`fp32_path/tools/perf_regression.py.py`: bench.py defaults, and kernel-only warmup 10 / 50 repeats),
the two are within noise: median kernel-only time 900 vs 899 us (T=128), 4820 vs 4792 us
(T=1024), 32165 vs 32153 us (T=8192, H=96).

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
# correctness: 6 L0 cases + fp32 state-increment suite (12 official-style cases,
# varlen/long sequences, fp64 sequential golden, state cancellation)
pytest test_flash_kda.py test_fp32_state.py

# performance (all shapes)
python bench.py
# performance + PyTorch reference baseline
python bench.py --golden

# evidence: intrinsic precision, per-stage attribution, layered fp32-path experiments,
# WAR-hazard A/B, stability, bf16-vs-fp32 timing
python fp32_path/tools/intrinsic_precision.py.py
python fp32_path/tools/stage_attrib.py.py -8 zero
python fp32_path/tools/exp_layers.py.py
python fp32_path/tools/diag_war_hazard.py.py
python fp32_path/tools/stress_nan.py.py 50
python fp32_path/tools/perf_regression.py.py
```

## 7. Accuracy

All numbers measured on one Ascend 910 with threshold 5e-3 (unchanged).

`test_flash_kda.py`, 6 L0 cases vs the chunked golden: out err ≤ 4.8e-3 in the reviewed
commit, now 0 / 3.6e-5 / 1.2e-6 / 0 / 2.5e-5 / 4.7e-5 (single chunk / typical / arange h0 /
tail / varlen / zero h0), final_state 0 except tail 2.2e-4.

`test_fp32_state.py`:

| case | result |
|---|---|
| 12 official-style cases (g ∈ {-8,-4,0,+8,±randn} × bias ∈ {zero,rand}, B=1 T=8192 H=4 D=128, random h0) | 12/12 pass: out err 1.7e-4–3.2e-3, final_state 0–3.6e-3 (reviewed commit: 6.6e-3 / 1.96 / NaN ...). Against the fp64 sequential golden the kernel is as accurate as the chunked reference itself (g=-8: out 4.45e-3 vs 4.46e-3; g=0: 3.93e-3 vs 3.93e-3). |
| varlen [1024, 2047, 4096], H=3, random h0 | pass (out 3.0e-4, final_state 2.2e-5) |
| T=4096, H=1 (256 chunks), random h0 and h0×4 | pass (out 3.7e-4, final_state 0) |
| fp64 sequential golden (per-token gated delta rule), T=1024 H=2 | pass (out 3.98e-3, final_state 2.83e-3) |
| state cancellation (gate = 0, h0 + ΔS ≈ 0, \|h0\| = \|ΔS\| = 22.5, \|S_final\| = 6.7e-2) | G7 fp32 increment vs fp64 GEMM of the same operands: max abs 6.0e-8 (rel 1.9e-8); fp32 transfer + add: bit-identical to bf16(h0 + GM increment); bf16 output cast: rel 1.7e-3; kernel vs chunked golden final_state: max abs 2.4e-7 (rel 5.2e-6). Reviewed commit on the same input: final_state err 1.41. |
| stability: H=8/H=16, T=8192 (g = 0, +8, -8) and varlen, 30–50 runs each | 0 NaN, 0 Inf, bit-identical across runs; reviewed commit: NaN in 5/5 runs on two shapes and run-to-run bit mismatches on all |

What changed and why (`fp32_path/tools/` holds the evidence scripts):

- The state increment is fp32 end to end (L0C fp32 → FIXPIPE → GM fp32 `ws_delta` → MTE2 →
  UB fp32 → `S_ub += delta`); the bf16 round-trip of ΔS alone cost 1.66e-3 relative.
- `T.tile.rsqrt` (L2 normalization) and `T.tile.reciprocal` (k_inv) are ~1e-3 approximations on
  this target (`fp32_path/tools/intrinsic_precision.py.py`: max rel err 3.1e-3 / 2.8e-3, vs 7e-8 for
  `Div`, `Sqrt`, `Exp`, `Sigmoid`). They are replaced by `Div`/`Sqrt`. Before, the bf16 GEMM
  operands differed from the reference on ~half of their elements by one ulp
  (`fp32_path/tools/stage_attrib.py.py`); after, every bf16 operand is bit-identical to the reference
  and fp32 GEMM stages agree to fp32 accumulation precision.
- Intra-core events: all IDs are 0–5 with matched set/wait; added the missing `V→MTE2` (fp32
  quarter buffer reuse), `MTE3→V` (`buf16`/`mqk16`/`h0A`/`h0B` reuse), `V→MTE2` (`pf16`,
  `Lm`/`Mqk`/`Xinv` refill), `FIX→M` (L0C reuse) and `FIX→MTE2` (`ws_u` read-back, L1 refill)
  events. The reviewed commit produced NaN on long multi-head sequences (5/5 runs on H=8).

bf16 GEMM inputs are the precision floor; the chunked factorization is mathematically exact.
