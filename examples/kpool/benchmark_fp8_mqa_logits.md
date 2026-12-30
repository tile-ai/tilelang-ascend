**English** | [中文](benchmark_fp8_mqa_logits_zh.md)

# GLM-5.3 K-Pool FP8 MQA Logits on Ascend

## 1. Operator description

For query row `r` and logical pool `p`, look up the physical page with
`pool_page_table[page_table_rows[r], p // 64]`. The offset is `p % 64`.
For a valid page and a pool in `[pool_starts[r], pool_ends[r])`, the result is

```
logit[r,p] = sum_h weights[r,h] * relu(dot(query[r,h], key[p]) * scale[p])
```

- Queries are BF16 [R, 32, 128]. The caller folds the per-head query scale into FP32 weights [R, 32].
- Each physical page holds 64 keys of 128 finite E4M3FN codes stored as uint8 with 64 FP32 scales. The decoder produces BF16 keys. The two NaN codes 0x7F and 0xFF are outside the supported cache contract.
- Page tables, row IDs and pool bounds are int32. The caller supplies `max_num_pools`. The host checks tensor metadata without reading device values.
- The FP32 output [R, max_num_pools] contains `-inf` outside the interval and for invalid pages. An empty cache returns all `-inf`. The returned slice view may be noncontiguous.

## 2. Hardware and software environment

- Hardware: Ascend 910B3 (A2).
- Software: CANN 9.2.0, torch 2.7.1, torch_npu 2.7.1.post4.
- Timing: kernel times use NPUGraph replay (10, 4 or 1 calls per graph
  depending on shape, 20 replays, median of three rounds) and exclude host
  setup. End-to-end times are wall-clock averages over 20 eager calls,
  including host validation, dispatch, workspace allocation and launch. The
  main table reports one run of the benchmark harness on the final build
  (run-to-run variation is about 1–4%).
- The operator uses the AscendC code path selected by the default `auto`
  target. The PTO backend is not supported for this kernel: it compiles with
  `target="pto"` but returns incorrect, non-deterministic results.

## 3. Architecture design (single launch, Cube and Vector cooperation)

An even batch of at least four rows uses adjacent row pairs. Each block
handles the same span of pools for both rows. Equal page-table row IDs let
the pair share one key decode and reuse the keys in L1 for two queries.
Distinct row IDs take separate paths even when the page entries happen to
match. When only one row of a pair is active, the block decodes and scores
that row alone and writes `-inf` for the other one. The block skips all
compute only when both rows are inactive. Odd batches and batches of one or
two rows use the single-row kernel.

The host rounds pages per block up to a multiple of four. Automatic selection
is capped at eight, and user requests are limited to 1–16. Each AIV decodes
two whole pages per iteration and starts loading the second page during the
first decode. The Cube reads BF16 keys and writes FP32 scores through GM
workspaces. On each AIV, a two-stage minimum over the block's staged scales
(rows first, then the short row-minimum vector) selects the fast path, which
applies nonnegative scales after the head sum; a negative or NaN minimum
selects the original per-head order. The second row's scales are only
reduced when that row is active. Select overwrites invalid lanes even when
the replacement page contains NaN. The kernel's UB allocation stays within
the 184 KB user limit of the target (at most 157.1 KB at 16 pages per block,
paired kernel).

## 4. Performance

### 4.1 Default dispatch and end-to-end time

| Rows | Pools | Pages/block | Blocks | Kernel | Kernel (µs) | End-to-end (µs) |
|---:|---:|---:|---:|---|---:|---:|
| 2 | 128 | 4 | 2 | single-row | 11.6 | 348 |
| 8 | 1,024 | 4 | 16 | paired | 17.8 | 360 |
| 4 | 32,768 | 8 | 128 | paired | 143.0 | 347 |
| 32 | 32,768 | 8 | 1,024 | paired | 1,011.9 | 1,015 |

Small shapes are dominated by host overhead. No released CANN operator or
hand-written AscendC baseline exists for this operator, so all comparisons
are against earlier versions inside this PR.

Reproduce a kernel time with the example entry point under NPUGraph replay:

```python
import time
import torch
import example_glm53_kpool_fp8_mqa_logits as ex

fn = lambda: ex.glm53_kpool_fp8_mqa_logits(
    query, k_cache, scale_cache, weights, table, table_rows, starts, ends,
    max_num_pools=pools,
)
for _ in range(3):
    fn()
torch.npu.synchronize()
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    for _ in range(calls):  # 10 for R=4/32, 4 for R=8, 1 for R=2
        fn()
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(20):
    graph.replay()
torch.npu.synchronize()
kernel_us = (time.perf_counter() - t0) * 1e6 / (20 * calls)
```

### 4.2 Single-row and paired kernel comparison

Single-row and paired kernels of the same commit (R × 32,768 pools, 8 pages
per block, interleaved NPUGraph timing):

| Scenario | R=4 single / paired (µs) | R=32 single / paired (µs) |
|---|---|---|
| Independent, full | 141.6 / 142.3 | 1,098.7 / 1,043.8 |
| Independent, centered 25% window | 74.9 / 56.9 | 540.4 / 369.6 |
| Independent, odd rows empty | 102.2 / 85.7 | 774.3 / 590.1 |
| Independent, even rows empty | 107.4 / 85.1 | 777.9 / 590.0 |
| Independent, all rows empty | 63.0 / 37.2 | 445.0 / 226.4 |
| Shared, full | 141.6 / 101.4 | 1,045.4 / 686.8 |
| Shared, odd rows empty | 102.3 / 85.5 | 744.0 / 566.6 |
| Same entries, distinct row IDs, full | 141.6 / 142.0 | 1,070.0 / 1,017.3 |

When only one row of a pair is active, the paired kernel skips the inactive
row's decode and GEMM, so those cases stay faster than the single-row kernel,
which processes every active row. Sharing reduces key traffic while each row
still requires its own scores and output; the adapter reserves both workspace
slots even for shared pairs, and for R=32 and 32,768 pools the two workspaces
together occupy 384 MiB.

## 5. Accuracy

```bash
python3 -m pytest -q examples/kpool/test_example_glm53_kpool_fp8_mqa_logits.py
```

Compare the negative-infinity mask exactly, then check finite logits with
`rtol=2**-10` and `atol=2**-16` on the tested cases. Coverage includes
partial and empty ranges, invalid metadata, shared and separate rows,
asymmetric windows with one inactive row per pair, negative scales on any
page of a block, the finite key codes, the 16-page block limit, the kernel's
UB allocation and the generated range-mask and scale-guard shapes.

## 6. Known limitations

- The paired kernel requires an even row count of at least four; odd batches
  and batches of one or two rows use the single-row kernel.
- `pages_per_block` is capped at 16 and automatic selection at 8; the host
  rounds it up to a multiple of four.
- The returned slice view may be noncontiguous.
- Moving the scale after the reduction changes FP32 rounding. With mixed-sign
  weights and strong cancellation the difference from the per-head reference
  order can exceed the test tolerances. In a two-head example (dot products
  32256 and 3584, weights 1/16 and -9/16, scale 0.2) the per-head order
  returns 3.05e-5 while the fast path returns exactly 0, which is the exact
  value of the two-term sum; the tolerance allows about 1.53e-5. The test
  `test_glm53_kpool_logits_signed_weight_cancellation` bounds the fast-path
  difference from the per-head order by the FP32 rounding bound
  4·2^-24·Σ|w_h|·relu(s·x_h). With nonnegative scales, mixed-sign weights
  always take the fast path; there is no runtime switch to the per-head order.
- The PTO backend is not supported for this kernel (see section 2).
