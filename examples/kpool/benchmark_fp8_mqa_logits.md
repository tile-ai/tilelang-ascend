**English** | [中文](benchmark_fp8_mqa_logits_zh.md)

# GLM-5.3 K-Pool FP8 MQA Logits Benchmark (Ascend)

## 1. Operator

Paged pooled-history scoring of the GLM-5.3-Flash sparse-attention indexer.
For every query row the kernel walks the row's valid pool range
`[pool_start, pool_end)`, gathers the pooled keys from a caller-owned paged FP8
cache through `pool_page_table` (E4M3 bytes carried in `uint8`), dequantizes
them with the same bit-level scheme the compressor writes, scores the 32
indexer heads (`keys @ query^T`), applies the cached per-pool scale, ReLU-gates
the head scores, weights them and reduces them to one FP32 logit per pool.
Pools outside the range or backed by an invalid page emit `-inf`.

```
blk         = pool_page_table[page_table_rows[r], p // 64]
off         = p % 64
logits[r,p] = sum_h relu( dot(q[r,h,:], decode(k_cache[blk, off, :])) * scale_cache[blk, off] ) * w[r,h]
              for p in [pool_start[r], pool_end[r]) with a valid page
            = -inf otherwise
```

- Input: `query` [R, 32, 128] bf16 (E4M3 values load losslessly; the caller
  folds the per-head query scale into `weights`), `k_cache` [num_blocks, 64,
  128] uint8 (E4M3 byte patterns written by the compressor), `scale_cache`
  [num_blocks, 64] fp32, `weights` [R, 32] fp32, `pool_page_table`
  [num_page_rows, max_pages] int32, `page_table_rows` / `pool_starts` /
  `pool_ends` [R] int32
- Output: `logits` [R, max_num_pools] fp32 (kernel writes whole 64-pool tiles;
  the host returns the `[:, :max_num_pools]` view)
- Reference: upstream `examples/kpool` in tile-ai/tilelang
  (`glm53_kpool_fp8_mqa_logits_reference`); accuracy criteria in §7

## 2. Hardware & Software

| Item | Value |
|------|-------|
| NPU | Ascend 910B3 (Atlas A2) |
| CANN | 9.2.0 |
| Framework | torch 2.7.1 + torch_npu 2.7.1.post4 |
| Baseline | none published for this operator on Ascend (absolute numbers below) |
| Measurement | NPUGraph capture-replay, kernel-only; 10/4/1 calls per graph depending on the shape, 20 replays; medians of three runs |

## 3. Architecture (one kernel per call)

| Component | Choice | Reason |
|-----------|--------|--------|
| Main kernel | one block owns `pages_per_block` consecutive 64-pool pages of one row; each of the two AIVs owns `pages_per_block // 2` whole pages and decodes them in pairs: page A's copies are issued first, page B's copies in the middle of page A's decode chain, and the Cube / post-processing use the same pair granularity (two 128x128 key loads, two 128x32 GEMMs, two fixpipes, two score copies) | pairs halve the per-page statements and let page B's MTE2 run under page A's decode; the 128x32 GEMM fits the L0 budget (32KB L0A, 16KB L0C) |
| Page batching | `pages_per_block` defaults to enough pages to cover the device's AI Cores once per row, capped at 8; the host rounds it up to a multiple of 4 and accepts up to 16 | the 8-pages/block optimum measured on the earlier build still sets the default; the auto cross-core sync emits one flag pair per two-page iteration, and the flag counter saturates above 16 pages (16 pages are tested and safe) |
| Validity mask | applied in-kernel after the head reduce by overwriting the invalid lanes with -inf (a select, not an additive mask): invalid pages are marked while their keys are decoded, and a batch that is not fully covered by the range evaluates the range mask on 128-lane 1D vectors; fully covered batches skip the range mask | removes a separate mask kernel (previously ~25% of device time); the fast path keeps the common full-range case free of mask work; the select overwrites a clamped replacement page holding NaN instead of letting NaN + (-inf) leak |
| CV exchange | explicit `workspace_keys` / `workspace_scores` GM buffers, one producer/consumer pair each; auto cross-core sync | the `threads=2` vid-reduction path mis-splits this kernel's sub-region copies and small compare/broadcast/index ops (confirmed with probes) |
| FP8 path | `k_cache` uint8 + in-kernel bit-level E4M3 decode | A2/A3 has no FP8 data path; bytes match the reference cache exactly |
| Host adapter | metadata-only validation (no `.item()`/device reads); padded output + view | keeps the D2H round-trip out of the hot path |

## 4. Performance (kernel-only, graph replay)

Shape: page_size=64, head_dim=128, 32 indexer heads, full valid pool ranges,
page table backing every page (the pattern used by the upstream tests).

| R (rows) | max_num_pools | grid (blocks) | pages/block | kernel-only (us) | ns / pool-row |
|----------|---------------|---------------|-------------|------------------|---------------|
| 2 | 128 | 2 | 4 | 11.7 | 45.7 |
| 8 | 1,024 | 16 | 4 | 17.6 | 2.15 |
| 4 | 32,768 | 128 | 8 | 139.2 | 1.06 |
| 32 | 32,768 | 1,024 | 8 | 989.3 | 0.94 |

Rows 8, 4 and 32 run the paired kernel (one block owns the same pool-page tile
of two consecutive rows; the R=8 shape uses the host default of 4 pages per
block); the R=2 shape runs the single-row kernel (a paired 2-row batch would be
a single block doing both rows serially, §4.2). All four rows include the row
pairing (where applicable), the inactive-block skip, the scale after the head
reduce, the pair prefetch, the 17-op decode and the select masks (§8). The R=2
shape launches only 2 blocks (2 of 20 AI Cores, 10% occupancy; the host rounds
its 1 page/block up to 4) and is bound by the launch/prologue, which is why its
ns/pool-row is ~49x the R=32 shape's. Against the previous build (`405575d2`),
measured interleaved on the same device with independent page tables: R=4
144.1 -> 139.2 us (-3.4%) and R=32 1,054.6 -> 989.3 us (-6.2%), bit-identical
(`max_diff=0`); R=2 11.7 us and R=8 17.6 us. The earlier steps were -6.8% to
-7.4% (17-op decode + select masks, vs `a1f8e48f`), -1.8% to -2.4% / -2.1% to
-2.2% (scale after reduce, R=4/R=32) and -0.4% / -0.2% (inactive-block skip,
full ranges). Against this PR's first version (664.9 / 4,978.9 us) the current
build is 4.78x / 5.03x faster, and against the 8-pages/block pre-optimization
baseline (330.5 / 2,557.5 us) 57.9% / 61.3% faster. Run-to-run variance of the
large shapes is below 2%; the launch-bound small shapes vary by a few percent
across sessions.

### 4.1 Inactive-block scenarios (skip branch taken)

The kernel skips a whole block (all lanes `-inf`) when the row's `[st, en)`
range does not intersect the block's pool span, when `st >= min(en,
max_num_pools)`, or when the page-table row is invalid (in the paired kernel,
only when both rows of the pair are inactive). Measured when the skip branch was
added (kernel-only, graph replay; the current build keeps the same branch):

| scenario | blocks active | previous build | current build | change |
|----------|---------------|----------------|---------------|--------|
| R=4, 32,768 pools, centred 25% window | 64 / 256 | 146.6 us | **73.5 us** | **-49.9% (2.0x)** |
| R=4, 32,768 pools, empty rows | 0 / 256 | 148.9 us | **66.1 us** | **-55.6% (2.25x)** |
| R=8, 1,024 pools, ppb=8, 25% window | 16 / 16 (both blocks per row intersect) | 19.6 us | 19.8 us | +1.1% (noise) |

Outputs and the `-inf` masks match exactly in all three cases. The 25%-window
case does not reach the ideal 4x because the 256 blocks still run through the
grid: each skipped block still pays its prologue (metadata reads), one
`-inf` fill and the 512 B logits writes per batch (~44% of a full block's
cost), and the active blocks are spread across the 20 AI Cores.

### 4.2 Row pairing and shared page-table scenarios

Even row counts of at least 4 pair two consecutive rows per block. Rows whose
`page_table_rows` entries are equal map to the same physical pages, so their
keys and scales are decoded once and the Cube key loads are shared; pairs with
different page-table rows decode row 1 into a second workspace slot (the grid
halves, which also amortises the per-block overhead). Odd row counts and
batches of 1-2 rows use the single-row kernel. Measured interleaved on the same
device against `405575d2` (kernel-only, graph replay, bit-identical outputs
`max_diff=0`):

| scenario | page tables | previous build | current build | change |
|----------|-------------|----------------|---------------|--------|
| R=4, 32,768 pools, ppb=8 | independent rows | 144.1 us | **139.2 us** | **-3.4%** |
| R=32, 32,768 pools, ppb=8 | independent rows | 1,054.6 us | **989.3 us** | **-6.2%** |
| R=4, 32,768 pools, ppb=8 | all rows share one table row | 143.8 us | **99.6 us** | **-30.8% (1.44x)** |
| R=32, 32,768 pools, ppb=8 | all rows share one table row | 1,049.1 us | **678.0 us** | **-35.4% (1.55x)** |
| R=8, 1,024 pools, ppb=4 (default) | all rows share one table row | 24.0 us | **17.8 us** | **-26.1% (1.35x)** |

Sharing a page-table row halves the decode and Cube key-load work per row
(1.44-1.55x at the large shapes, 1.35x at R=8 / 1,024). With independent page
tables the gain comes from the halved grid and the amortised per-block
overhead (-3.4% at R=4, -6.2% at R=32). A paired R=2 batch would be a single
block doing both rows serially, measured 14.3 us against 11.5 us for the
single-row kernel, so R<=2 and odd row counts keep the single-row kernel (R=2:
11.7 us here). At R=8 / 1,024 with ppb=8 a shared pair leaves only 8 blocks
for 20 AI Cores and gains nothing (19.7 -> 20.0 us); the host default picks
ppb=4 (16 blocks) for that shape.

## 5. Performance Analysis

msprof (`op`, R=4 / 32,768 pools, 512 AIVs, one launch, mean per AIV block):

| Pipe (AIV) | first version (int32 decode) | int16 decode | batched post-processing | whole pages | pair prefetch | 17-op decode + select masks | scale after reduce |
|------------|------------------------------|--------------|-------------------------|-------------|---------------|----------------------------|--------------------|
| Task Duration | 284.9 us | 252.4 us | 221.8 us | 176.4 us | 159.7 us | 149.5 us | 145.6 us |
| AIV block time | 20.94 us | 18.38 us | 16.02 us | 12.65 us | 11.42 us | 10.65 us | 10.33 us |
| vector | 10.66 us (51.0%) | 7.51 us (41.3%) | 6.35 us (39.8%) | 6.41 us (50.7%) | 6.35 us (55.6%) | 5.61 us (53.1%) | 5.24 us (51.3%) |
| scalar | 16.36 us (78.1%) | 13.64 us (74.0%) | 10.21 us (63.7%) | 8.63 us (68.2%) | 8.57 us (75.0%) | 7.76 us (72.8%) | 7.82 us (75.5%) |
| MTE2 | 4.29 us (20.5%) | 4.37 us (23.8%) | 4.46 us (27.8%) | 2.73 us (21.6%) | 2.70 us (23.6%) | 2.75 us (25.7%) | 2.74 us (26.6%) |
| MTE3 | 2.21 us (10.6%) | 2.22 us (12.2%) | 2.50 us (15.7%) | 1.03 us (8.1%) | 1.04 us (9.1%) | 1.07 us (10.1%) | 1.06 us (10.4%) |
| other (sync waits, scalar-only) | 3.78 us (18.1%) | 4.28 us (23.3%) | 2.53 us (15.8%) | — | — | — | — |
| AIV MTE2 + MTE3 instructions | 51 | 51 | 43 | — | — | — | — |
| AIC block time | 16.52 us | 13.78 us | 13.42 us | 11.02 us | 10.07 us | 9.27 us | 9.25 us |
| AIC cube | 0.48 us (2.9%) | 0.48 us (3.5%) | 0.48 us (3.6%) | 0.38 us (3.5%) | 0.38 us (3.8%) | 0.38 us (4.1%) | 0.38 us (4.2%) |

The Task Duration row is one profiled launch (collected on the scale-after-
reduce build, before the inactive-block skip and row pairing; §4.2 shows the
current build's graph-replay numbers); the graph-replay numbers in §4 are ~4%
lower (139.2 us) because the profiled launch includes the msprof
serialization.

- The int16 decode moved exactly the vector lane: −3.15 us per AIV block
  (−29.5%) with MTE2/MTE3 unchanged, i.e. the GM traffic did not move (as
  designed). Scalar dropped −16.6% as well because the chain issues 17
  instructions instead of 19 and most repeat counts halved.
- The batched post-processing moved the issue lanes: vector −1.16 us (the 48
  small ops became 6 large ones), scalar −3.43 us (no per-page page-table and
  scale reads, 8 fewer DMA instructions) and the sync waits −1.75 us; MTE3
  grew +0.28 us because the 8 logits copies are now issued back to back and
  wait on one explicit V -> MTE3 flag. The AIC block time follows the AIV
  because the Cube mostly waits for the vector side.
- The whole-page step moved the copy and issue lanes, not the vector lane:
  MTE2 −38.8%, MTE3 −58.8%, scalar −15.5%, and the AIC block −17.9% (the GEMM
  count halves, 8 → 4). Vector is flat (6.35 → 6.41 us): the decode runs once
  per 64x128 page (20 ops) instead of twice per page (17 ops each), so the
  element work is unchanged — the earlier per-instruction fixed-overhead model
  does not extrapolate to this chain. The kernel-only numbers are −19.3%
  (R=4) and −21.2% (R=32), with bit-identical outputs.
- The pair prefetch moves the MTE2 lane by overlapping: AIV block
  12.65 → 11.42 us (−9.7%) while every pipe's busy time is essentially
  unchanged (vector 6.41 → 6.35, MTE2 2.73 → 2.70, MTE3 1.03 → 1.04, scalar
  8.63 → 8.57), so the gain is the overlap itself, not less work. The AIC
  block follows (11.02 → 10.07 us). The kernel-only numbers are −9.4%
  (R=4) and −10.7% (R=32), again bit-identical.
- The 17-op decode drops the three mantissa-extraction ops per page (the
  subnormal candidate uses the sign-free byte itself); vector falls 6.35 ->
  5.61 us (-11.6%) and scalar 8.57 -> 7.76 us (three fewer instructions per
  page), so the AIV block drops 11.42 -> 10.65 us and the AIC follows (10.07 ->
  9.27 us). The kernel-only numbers are -6.8% / -7.4% (R=4 / R=32).
- Moving the non-negative per-pool scale after the 32-head reduce
  (`sum_h w_h relu(s x_h) = s * sum_h w_h relu(x_h)`) turns the per-batch
  scale broadcast (16 KB) and 4096 multiplies into one 128-lane multiply; the
  weight broadcast is hoisted out of the batch loop. Vector drops 5.61 ->
  5.24 us (-0.37 us) and the AIV block 10.65 -> 10.33 us; scalar is flat
  (7.76 -> 7.82 us) because the guard (two `reduce_min` steps plus one scalar
  read and a runtime branch per block) adds a little back. A block containing
  a negative or NaN scale takes the original per-head path (same kernel, one
  `if (0 <= scale_ok)`), so the numerical contract is unchanged. Kernel-only:
  -1.8% / -2.4% (R=4) and -2.2% / -2.1% (R=32) in two interleaved A/B runs.
- The kernel is still latency/issue bound, not bandwidth bound: at 139.2 us the
  logical GM traffic (~119.3 MB read + write, including the workspace round-trip)
  divided by the time is ~857 GB/s. This is a logical throughput that includes
  L2 hits, not HBM bandwidth, so it does not set an HBM time floor. The pipe
  busy times overlap (scalar, vector and MTE run concurrently) and must not be
  summed into one utilization figure.
- After the scale move, MTE2 + MTE3 are 3.80 us (37% of the AIV block);
  vector is 5.24 us (51%) and scalar 7.82 us (76%). One page's MTE2 per pair
  runs under the other page's decode; MTE3 still does not overlap (a
  double-buffered variant measured a device regression earlier, +7%,
  reverted). The Cube stays nearly idle (4.2% of the AIC time) because one
  128x32 GEMM per two pages is tiny.
- Batching pages is what removed the per-block overhead: at one page per block
  the original kernel takes 543 us; at 8 pages per block the pre-optimization
  build was 330 us and the current build is 139.2 us (graph replay). Larger
  batches are capped by the cross-core flag counter (more than 16 pages
  saturate it; 16 pages are tested and safe and 8 is the default).

### 5.1 Position against the roofline

The algorithmic lower bound of this kernel (unique input reads, one 64x32x128
GEMM per page, the int16 decode and the post-processing at their peak rates)
is about 40 us for R=4 / 32,768: read 14.4 us, cube 3.4 us, vector decode 32.8
us, post-processing 5.5 us, i.e. vector bound. It excludes the ~100 MB
workspace round-trip that A2 cannot avoid (Vector cannot write L1, so the
decoded keys and the scores travel through GM). The current 139.2 us is about
3.5x that bound, with a logical GM throughput of ~857 GB/s (includes L2 hits;
not HBM bandwidth) and an AIV block dominated by the scalar issue pipe (76%)
and the vector pipe (51%) rather than bandwidth or GEMM (the pipe times overlap,
so they are reported separately and not summed). The remaining gap is architectural: the CV exchange through
GM and the per-element vector work are the largest terms. This is not
roofline-level performance. Directions measured to have no headroom: decode
double buffering (+7% on device, reverted), removing the per-page
page-table scalar reads (<2%, closed) and dropping the per-iteration
`if`-barriers (static `PIPE_ALL` 19 → 11, A/B +0.3-1.1%, scalar unchanged,
reverted — the barrier count is not the bottleneck); the whole-page step came
from halving the per-page statements and the Cube chain, the pair prefetch
from overlapping one page's MTE2 with the other page's decode, not from fewer
vector element ops.

## 6. End-to-end (host adapter included, wall clock)

| R (rows) | max_num_pools | E2E (us) |
|----------|---------------|----------|
| 2 | 128 | 387 |
| 8 | 1,024 | 401 |
| 4 | 32,768 | 354 |
| 32 | 32,768 | 2,565 |

For the small shapes E2E is host-bound: the kernel itself is 11.7-17.6 us and
one call costs ~350-400 us on this stack (validation + JIT dispatch + workspace
allocation + launch).  The host adapter performs metadata-only validation (no
device reads), so the wall clock contains no D2H round-trip beyond the launch
path itself.  This table is the baseline host measurement; it is host-bound and
not re-benchmarked per kernel change, so the kernel-only rows above are the
performance gate.  The R=32 row still embeds the previous 1,645.8 us kernel;
the current kernel is 989.3 us.

## 7. Accuracy

All tests in `test_example_glm53_kpool_fp8_mqa_logits.py` pass (19/19). The
comparison is position-sensitive: the exact `-inf` mask is compared first, then
the finite logits are checked with `rtol=2^-10`, `atol=2^-16` (the smoke case
reports max diff 1.953e-3, within tolerance). Metadata (`uint8` bytes, `int32`
indices) is compared exactly. The cases cover full ranges, partial/empty/
page-unaligned ranges, invalid page entries, non-multiple `max_num_pools`,
batched pages (including `pages_per_block` values that the host rounds up to a
multiple of 4 and 16 pages per block, i.e. several 2-page post-processing
batches), skipped blocks (boundary blocks plus skipped blocks that write four
`-inf` batches, an empty-range row and an invalid page-table row), row pairs
sharing a page-table row with different ranges, mixed shared/separate pairs
(one pair skipped, a negative-scale fallback), the single-row kernel for odd
and 1-2 row batches, a partial
range with two blocks per row (every masked 128-lane batch
exact, the regression case for the select-mask ordering below), a scale-path
matrix (positive non-power-of-two scales, mixed-sign weights, six orders of
magnitude, and a negative scale that takes the per-head fallback inside the
same launch), invalid page metadata variants (a negative entry, a too-large
entry and an invalid page-table row) with a NaN scale on the clamped
replacement page, a zero-physical-page input (all -inf, no launch), an
exhaustive sweep of every finite E4M3 byte pattern, the empty-input no-launch
paths and metadata rejection. The regular cases use non-negative head weights
(the gated-indexer regime), where the 32-head sum has no cancellation and the
fp32 tolerance holds; the scale-path case adds one fixed-seed mixed-sign weight
case inside the same tolerance, while strongly cancelling mixed-sign weights
remain outside the documented tolerance regime.

## 8. Optimization notes

- Fully valid tiles take a fast path that skips the `-inf` mask; partial and
  invalid tiles keep the general path. This removed ~12% of the kernel time at
  R=4 / 32,768 pools.
- The E4M3 sign is applied by setting the FP32 sign bit instead of a sign
  multiply, saving one vector op and 16 KB of UB.
- The E4M3 decode now assembles the BF16 bit pattern of each key directly in
  int16 lanes: the normal magnitude is `(nos << 4) + 0x3C00`, the subnormal
  `m3 * 2^-9` goes through fp32, and the two are merged with an
  arithmetic-shift mask (`(nos - 8) >> 15`) instead of a compare/select.  That
  is 17 vector ops (15 on 8 KB int16 tiles, 2 on 16 KB fp32 tiles) instead of
  19 int32 ops on 16 KB tiles, and it is bit-identical to the int32 chain.
  Measured: 283.5 -> 243.1 us (R=4) and 2,166.6 -> 1,868.7 us (R=32).
  Toolchain facts behind the shape of the chain: `Compare`/`Select` only take
  half/float (int32 only for `EQ`), so int16 compare/select does not compile;
  `Cast` has no `int16 <- uint8` or `bfloat16 <- int16` (both go through fp16 /
  fp32); and the natural int16 `Or` produces wrong data on device, so the sign
  bit is merged with `Add`.
- The final magnitude is written through the int16 view of `key_ub`.  The auto
  sync pass pairs buffers by physical address and cannot see that alias, so the
  V -> MTE3 hand-off before the `workspace_keys` copy is issued explicitly
  (`T.set_flag("v", "mte3", 0)` / `T.wait_flag`; event ids are scoped per pipe
  pair, and the auto pass emits no V -> MTE3 flag in this kernel, so id 0 of
  that pair is free).
- The post-processing handles `POST_BATCH_PAGES = 2` whole pages (128 lanes)
  per pass on one `[128, 32]` score tile: two 8 KB score copies (one per page,
  paired 1:1 with the Cube's writes), scale broadcast, multiply, ReLU, weight
  broadcast, multiply and the 32-head reduce are each issued once, and one
  512 B logits copy per AIV per batch is issued. The decode loop stages the
  per-pool scales and the `-inf` marks of invalid pages, so the post-processing
  does not read the page table per page. The range mask runs only for a batch
  that is not fully covered by `[pool_start, pool_end)`, on 128-lane 1D
  vectors (two whole pages, so no padding is needed). The
  scales and the reduced logits are read through `reinterpret` aliases that the
  auto sync pass cannot follow, so their hand-offs (MTE2 -> V before the scale
  broadcast, V -> MTE3 before the logits copies) are issued explicitly with
  event id 0; a 16-page block runs four batches with an explicit MTE3 -> V flag
  between them. Measured for the step-2 batched form: 243.1 -> 211.7 us (R=4)
  and 1,868.7 -> 1,645.8 us (R=32); the whole-page form then took it to 170.4 /
  1,288.2 us.
- Whole-page ownership: each AIV owns `pages_per_block // 2` whole pages
  instead of a 32-pool half of every page. The int16 decode runs once per
  64x128 page (20 vector ops at that step; 17 after the decode simplification
  below), the Cube does one 128x32 GEMM per two pages, and
  the post-processing batches two whole pages (128 lanes). The decode chain
  drops all three constant-mask buffers: the sign is peeled off with
  shift/subtract pairs, the mantissa with shift pairs, and the subnormal
  magnitude is staged in `key_ub` itself, which keeps the 64-pool decode inside
  the UB budget. Measured: 211.1 -> 170.4 us (R=4, -19.3%) and
  1,635.1 -> 1,288.2 us (R=32, -21.2%), bit-identical outputs; MTE2 -38.8%,
  MTE3 -58.8%, scalar -15.5%, AIC -17.9% with vector flat.
- Pair prefetch: each AIV decodes its whole pages in pairs.
  Page A's key/scale copies are issued first and page B's copies are placed in
  the middle of page A's decode chain (between the normal-magnitude assembly
  and the subnormal candidate), so the auto sync puts the
  MTE2 -> V flag right after A's copies (A's decode only waits for A) and B's
  MTE2 runs under the rest of A's decode. The Cube and the post-processing use
  the same pair granularity, so each workspace still has exactly two
  producer/consumer copies per iteration. `pages_per_block` is rounded up to a
  multiple of 4 so the pair loop is symmetric. Measured: 173.0 -> 156.8 us
  (R=4, -9.4%) and 1,288.2 -> 1,150.9 us (R=32, -10.7%), bit-identical
  outputs (two interleaved runs: 172.8 -> 156.9 and 173.1 -> 156.8 us for R=4,
  1,288.3 -> 1,151.1 and 1,288.2 -> 1,150.9 us for R=32); AIV block
  12.65 -> 11.42 us with every pipe's busy time unchanged (the same build
  measured 153.5 / 1,145.8 us on the previous base; run-to-run variance is
  below 2%).
- Dropping the per-iteration `if` barriers (branch-free validity fills, an
  unconditional MTE3 -> V flag sequence and two-row scale/mask copies) cut the
  static `PIPE_ALL` count from 19 to 11, but the A/B measured +0.3-1.1% slower
  with the scalar pipe unchanged (8.56 -> 8.57 us): the barrier count is not
  the bottleneck (reverted).
- The range mask applies its two conditions with two in-place
  `Select(logits_v, m1, logits_v, -inf)` calls instead of an additive mask
  buffer. The earlier additive form left the vector unit in counter mode after
  the compare/select and the following repeat-2 add then over-read the
  neighbouring buffers; the whole-page layout happened to absorb that, but the
  pair layout did not (one deterministic NaN case at `pages_per_block = 16`
  with a partial range). The page-invalid marks are overwritten by a select
  as well (`compare(mask_b1 >= 0)` + `Select(logits_v, m1, logits_v, -inf)`),
  so a clamped replacement page holding a NaN scale cannot leak
  NaN + (-inf) = NaN; the range mask is applied afterwards.
  The two range `CompareScalar`s are issued back to back *before* the two
  `Select`s: AscendC's count-based `Select` ends with `ResetMask()` +
  `SetMaskNorm()`, so a `CompareScalar` placed after it runs in norm mask mode
  and writes the upper lanes of the mask with the wrong stride (found by the
  review script's `--fraction 0.25` case at R=8 / P=1024 / ppb=8: 32 lanes per
  fully masked batch stayed finite in `a1f8e48f`; a regression test
  `test_glm53_kpool_logits_partial_range_multi_block` covers it).
- Decode chain simplification: the subnormal candidate only needs the
  sign-free byte itself. For `n < 8` the low three bits are `n`, and the mask
  `(n - 8) >> 15` discards every other lane (`n >= 8` gives `n * 2^-9`, which is
  exact in bf16 for `n <= 127`), so the three-op mantissa extraction
  (`>> 3`, `<< 3`, subtract) is redundant. The chain is now 17 tile ops per
  page (13 int16, 1 fp16, 3 fp32) and is bit-identical to the 20-op chain for
  all 254 finite E4M3 codes in the CPU bit model; the three removed ops also
  move page B's copies three ops earlier in page A's chain.
- Scale after the head reduce (review §3 row 1): for non-negative scales the
  post-processing applies `s` once after the 32-head sum
  (`sum_h w_h relu(s x_h) = s * sum_h w_h relu(x_h)`), turning a 16 KB scale
  broadcast plus 4096 multiplies per batch into one 128-lane multiply, and
  hoists the head-weight broadcast out of the batch loop. The decode loop
  checks the block's scales with two `reduce_min` steps and one scalar read
  (`with T.Scope("V")`); a negative or NaN minimum takes the original per-head
  order in the same kernel, so the contract is unchanged. Measured -1.8% to
  -2.4% (R=4) and -2.1% to -2.2% (R=32); vector 5.61 -> 5.24 us, AIV block
  10.65 -> 10.33 us.
- Skipping blocks with no active pool lane (review §3 row 2): when the row's
  `[st, en)` range does not intersect the block's pool span, when `st >=
  min(en, max_num_pools)`, or when the page-table row is invalid, the whole
  block takes a branch that only fills `-inf` and writes the 512 B logits per
  batch; the decode loop, the scale `reduce_min`, the Cube loop and the
  post-processing loop live in the `else` branch. Both AIC and AIV evaluate the
  same scalar condition, so the skipped blocks neither set nor wait on the
  cross-core flags, while the non-skipped path keeps the same flag pairs.
  Full-range inputs are unchanged (-0.4% / -0.2%, bit-identical); a centred 25%
  window at R=4 / 32,768 is 2.0x faster (64/256 blocks active) and empty rows
  are 2.25x faster; at R=8 / 1,024 / ppb=8 a 25% window leaves both blocks per
  row intersecting, so nothing is skipped (+1.1%, noise).
- Row pairing and shared page-table decode (review §3 row 3): one block owns
  the same pool-page tile of two consecutive rows for even row counts of at
  least 4; odd row counts and batches of 1-2 rows use the single-row kernel.
  Rows whose `page_table_rows` entries are equal map to the same physical
  pages, so the keys and scales are decoded once and the Cube key loads are
  reused; the row-1 key loads/decode sit in an `if shared == 0` branch on both
  the AIC and the AIV, so the auto cross-core sync pairs the same sync points
  on both sides and skipped copies also skip their flags. Row 1 runs after row
  0 in each batch with its own weights, scale path and range mask; its scales
  and invalid-page marks are copies of row 0's when shared. Measured against
  `405575d2`: independent rows -3.4% (R=4) / -6.2% (R=32) from the halved
  grid; shared page-table rows 1.44x (R=4) / 1.55x (R=32) / 1.35x
  (R=8 / 1,024) since the decode and key loads half. A paired R=2 batch would
  be one block doing both rows serially (14.3 us vs 11.5 us), so R<=2 and odd
  row counts keep the single-row kernel.
- Boundary fixes: `num_blocks == 0` returns an all-`-inf` output without a
  launch (the kernel would otherwise clamp a page index onto an empty cache);
  the output-view docstring states the exact contiguity condition
  (`max_num_pools` equal to the padded width).
- Decode double buffering via `T.Pipelined`: the earlier redefinition failure
  came from the `T.reinterpretcast` locals inside the pipelined body.  With the
  aliases hoisted out of the loop, a 4-page `T.Pipelined(num_stages=2)` probe
  compiles and is bit-exact on device.  Integrating it into the kernel regresses
  +7% on device: the per-page Cube chain and the AIV decode chain are the same
  length, so staging pages only moves the Cube start later and the saved MTE3
  time turns into waiting for the Cube.  The kernel therefore keeps the
  single-buffered form.
