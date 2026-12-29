# fp32_path — G7 fp32 state-increment path: evidence and regression tools

`flash_kda.py` keeps the state increment fp32 end to end (L0C fp32 -> FIXPIPE -> GM fp32
`ws_delta` -> MTE2 -> UB fp32 -> `S_ub += delta`). This directory holds the experiments that
located the earlier failures and the regression tools for the review.

| file | purpose |
|---|---|
| `exp_layers.py` | Layered fp32-path experiments with deterministic data (E1 cube-only FIXPIPE fp32 64KB, E2 vector-only GM->UB->GM, E3 cube+1 AIV, E4 cube+2 AIV, E5 8-chunk recurrence) and the 2x2 controlled experiment E6 (UB offset {0,8192} x bf16 pre-copy {yes,no}, GM->UB and UB->GM separated) plus the exact G7 WAR pattern. Generated Ascend C is written to `codegen/`. |
| `intrinsic_precision.py` | Precision of the Ascend vector intrinsics the kernel uses, vs fp64: `Reciprocal`/`Rsqrt` are ~1e-3 approximations on this target, `Div`/`Sqrt`/`Exp`/`Sigmoid` are fp32-accurate. |
| `stage_attrib.py` | Per-stage error attribution on one chunk (kernel vs chunked golden vs fp64, and kernel stage vs the same stage recomputed from the kernel's own inputs) for the reviewed commit and the current kernel. |
| `diag_war_hazard.py` | Real-kernel A/B: committed kernel vs. the same kernel without the `V->MTE2` event before `dh` is refilled (the earlier fp32 attempt); per-quarter error breakdown on a zero-h0 single chunk. |
| `stress_nan.py` | Repeats long multi-head cases (NaN / Inf / run-to-run bit identity); current kernel vs reviewed commit. |
| `cmp_bf16_fp32.py` | reviewed commit (bf16 ws_delta) vs current kernel on the 12 official-style cases and the cancellation case. |
| `cmp_fp64.py` | kernel, chunked golden, and their difference, each against the fp64 sequential golden, on the long-sequence cases. |
| `perf_regression.py` | Kernel-only timing, bf16 vs fp32 ws_delta, same inputs / warmup / repeats. |
| `wrapper_ws.py` | Host wrapper that returns all GM workspaces (diagnostics). |
| `flash_kda_bf16_head.py` | Verbatim copy of `flash_kda.py` at the reviewed commit (bf16 ws_delta, approximate rsqrt/reciprocal, missing events), used as the baseline by the tools above. |

## Conclusions (numbers in benchmark.md section 7 and the PR discussion)

1. `ws_delta` is fp32 end to end. The FIXPIPE fp32 write and the MTE2 fp32 read are correct at
   every layer (`exp_layers.py`: cube-only 64KB write, vector-only, cube+1/2 AIV, 8-chunk
   recurrence, max abs err <= 4e-6). The 2x2 experiment (UB offset x bf16 pre-copy) shows both
   factors are irrelevant once the `V->MTE3` flag pair precedes the dependent copy; the earlier
   minimal repros placed it after the copy.
2. The earlier fp32 attempt failed on a WAR hazard: `dh` was refilled by MTE2 right after the
   add with only `pipe_barrier("v")`, so the first quarter received the second quarter's data
   (`diag_war_hazard.py`). Fixed by the `V->MTE2` event before each refill.
3. Long multi-head sequences produced intermittent NaN: `buf16[0]` was refilled while MTE3 was
   still reading it for the `ws_ops[0]` store (`mte3->v`), and `ws_u` was read back before the
   FIX pipe had drained (`fix->mte2`). All other reused UB/L1/L0C buffers now also carry explicit
   RAW/WAR events (`MTE3->V`, `V->MTE2`, `FIX->M`, `FIX->MTE2`); every event ID is 0-5 with a
   matched set/wait. 30-50 repeated runs: 0 NaN/Inf, bit-identical results.
4. The remaining accuracy gap to the reference came from `T.tile.rsqrt` / `T.tile.reciprocal`
   (~1e-3 approximations): they shifted about half of the bf16 GEMM operands by one ulp
   (`stage_attrib.py`). Replaced by `Div`/`Sqrt`; bf16 operands are now bit-identical to the
   reference and the kernel matches the chunked golden's accuracy against fp64.
