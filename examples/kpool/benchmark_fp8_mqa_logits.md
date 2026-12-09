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
| Main kernel | one block owns `pages_per_block` consecutive 64-pool pages of one row; two AIVs each own a 32-pool half of every page: clamped page-table lookup, bulk 32x128B gather, whole-half E4M3 decode; Cube runs one 64x32x128 GEMM per page; Vector post-processes up to 8 pages at a time (scale, ReLU, per-head weights, 32-head reduce on one `[256, 32]` tile) and writes each half-page | batching pages amortizes the per-block query load, page-table metadata and cross-core handshake; the page-sized GEMM satisfies the L0 fractal constraints with an 8KB L0C accumulator |
| Page batching | `pages_per_block` defaults to enough pages to cover the device's AI Cores once per row, capped at 8 | 8 pages/block measured faster than 1, 2, 4 and 16 pages/block on 910B3; the auto cross-core sync emits one flag pair per page, and the flag counter saturates above 16 pages |
| Validity mask | built in-kernel (0 inside the range with a valid page, -inf otherwise) and added after the head reduce; invalid pages are marked while their keys are decoded, and a batch that is not fully covered by the range evaluates the range mask on 256B-aligned 1D vectors; fully covered batches skip it | removes a separate mask kernel (previously ~25% of device time); the fast path keeps the common full-range case free of mask work |
| CV exchange | explicit `workspace_keys` / `workspace_scores` GM buffers, one producer/consumer pair each; auto cross-core sync | the `threads=2` vid-reduction path mis-splits this kernel's sub-region copies and small compare/broadcast/index ops (confirmed with probes) |
| FP8 path | `k_cache` uint8 + in-kernel bit-level E4M3 decode | A2/A3 has no FP8 data path; bytes match the reference cache exactly |
| Host adapter | metadata-only validation (no `.item()`/device reads); padded output + view | keeps the D2H round-trip out of the hot path |

## 4. Performance (kernel-only, graph replay)

Shape: page_size=64, head_dim=128, 32 indexer heads, full valid pool ranges,
page table backing every page (the pattern used by the upstream tests).

| R (rows) | max_num_pools | grid (blocks) | pages/block | kernel-only (us) | ns / pool-row |
|----------|---------------|---------------|-------------|------------------|---------------|
| 2 | 128 | 4 | 1 | 9.0 | 35.2 |
| 8 | 1,024 | 16 | 8 | 22.6 | 2.76 |
| 4 | 32,768 | 256 | 8 | 211.7 | 1.61 |
| 32 | 32,768 | 2,048 | 8 | 1,645.8 | 1.57 |

All four rows are the current build, which includes the fast-path mask,
bit-sign decode, int16-lane decode and batched post-processing (§8). The R=2
shape launches only 4 blocks (4 of 20 AI Cores, 20% occupancy) and is bound by
the launch/prologue, which is why its ns/pool-row is ~20x the large shapes'.
Against the previous build (243.1 /
1,868.7 us) the batched post-processing is 12.9% (R=4) and 11.9% (R=32)
faster; against the first version of this kernel (283.5 / 2,166.6 us) the
current build is 25.3% / 24.0% faster, and against the original
pre-optimization baseline (330.5 / 2,557.5 us) 35.9% / 35.6%. Run-to-run
variance is below 2% (R=32 measured 1,838.2 ~ 1,868.7 us across runs on the
previous build, 1,644.7 ~ 1,645.8 us on the current one).

## 5. Performance Analysis

msprof (`op`, R=4 / 32,768 pools, 512 AIVs, one launch, mean per AIV block):

| Pipe (AIV) | first version (int32 decode) | int16 decode | batched post-processing | step 2 vs step 1 |
|------------|------------------------------|--------------|-------------------------|------------------|
| Task Duration | 284.9 us | 252.4 us | 221.8 us | −12.1% |
| AIV block time | 20.94 us | 18.38 us | 16.02 us | −12.8% |
| vector | 10.66 us (51.0%) | 7.51 us (41.3%) | 6.35 us (39.8%) | −15.5% |
| scalar | 16.36 us (78.1%) | 13.64 us (74.0%) | 10.21 us (63.7%) | −25.1% |
| MTE2 | 4.29 us (20.5%) | 4.37 us (23.8%) | 4.46 us (27.8%) | +2.1% |
| MTE3 | 2.21 us (10.6%) | 2.22 us (12.2%) | 2.50 us (15.7%) | +12.6% |
| other (sync waits, scalar-only) | 3.78 us (18.1%) | 4.28 us (23.3%) | 2.53 us (15.8%) | −40.9% |
| AIV MTE2 + MTE3 instructions | 51 | 51 | 43 | −8 |
| AIC block time | 16.52 us | 13.78 us | 13.42 us | −2.6% |
| AIC cube | 0.48 us (2.9%) | 0.48 us (3.5%) | 0.48 us (3.6%) | — |

The Task Duration row is one profiled launch; the graph-replay numbers in §4
are ~5% lower (211.7 us) because the profiled launch includes the msprof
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
- The kernel is still instruction-issue bound, not bandwidth bound: at
  221.8 us the effective bandwidth is ~120 MB / 221.8 us ~ 541 GB/s, about 45%
  of the 1.2 TB/s HBM peak, and the per-block UB GM->UB / UB->GM bandwidth
  usage rates are ~0.11% / ~0.13%.
- After the two steps, MTE2 + MTE3 are 6.96 us (43% of the AIV block) and
  vector is 6.35 us (40%); the moves are issued back to back but still not
  overlapped with the vector work. The simulator smoke timeline shows the
  VECTOR x MTE2 overlap rising from 0.12 us (13% of MTE2) to 0.23 us (27%)
  with this change, and MTE3 still never overlaps. Hiding the remaining
  moves behind the decode (double buffering) was implemented later and measured
  a device regression (+7%, reverted), so the moves stay exposed.
  The Cube stays nearly idle (3.6% of the AIC time) because one 64x32x128 GEMM
  per page is tiny.
- Batching pages is what removed the per-block overhead: at one page per block
  the same kernel takes 543 us; at 8 pages per block the pre-optimization
  build was 330 us and the current build is 211.7 us. Larger batches are
  capped by the cross-core flag counter (16 pages hang, 8 are safe).

### 5.1 Position against the roofline

The algorithmic lower bound of this kernel (unique input reads, one 64x32x128
GEMM per page, the int16 decode and the post-processing at their peak rates)
is about 40 us for R=4 / 32,768: read 14.4 us, cube 3.4 us, vector decode 32.8
us, post-processing 5.5 us, i.e. vector bound. It excludes the ~100 MB
workspace round-trip that A2 cannot avoid (Vector cannot write L1, so the
decoded keys and the scores travel through GM). The current 211.7 us is about
5.3x that bound, with an effective HBM bandwidth of ~560 GB/s (47% of peak)
and an AIV that is instruction-issue bound (scalar ~64%, vector ~40%) rather
than bandwidth or GEMM bound. The kernel is therefore optimized to the
structural limit of this data flow, not to the roofline; the remaining gap is
architectural. Two follow-up directions were measured to have no headroom:
decode double buffering (+7% on device, reverted) and removing the per-page
page-table scalar reads (<2%, closed).

## 6. End-to-end (host adapter included, wall clock)

| R (rows) | max_num_pools | E2E (us) |
|----------|---------------|----------|
| 2 | 128 | 387 |
| 8 | 1,024 | 401 |
| 4 | 32,768 | 354 |
| 32 | 32,768 | 2,565 |

For the small shapes E2E is host-bound: the kernel itself is 9.6-32 us and one
call costs ~350-400 us on this stack (validation + JIT dispatch + workspace
allocation + launch).  The host adapter performs metadata-only validation (no
device reads), so the wall clock contains no D2H round-trip beyond the launch
path itself.  This table is the baseline host measurement; it is host-bound and
not re-benchmarked per kernel change, so the kernel-only rows above are the
performance gate.

## 7. Accuracy

All tests in `test_example_glm53_kpool_fp8_mqa_logits.py` pass (12/12). The
comparison is position-sensitive: the exact `-inf` mask is compared first, then
the finite logits are checked with `rtol=2^-10`, `atol=2^-16` (the smoke case
reports max diff 1.953e-3, within tolerance). Metadata (`uint8` bytes, `int32`
indices) is compared exactly. The cases cover full ranges, partial/empty/
page-unaligned ranges, invalid page entries, non-multiple `max_num_pools`,
batched pages (including a non-page-aligned batched tail and 16 pages per
block, i.e. two post-processing batches), an exhaustive
sweep of every finite E4M3 byte pattern, the empty-input no-launch paths and
metadata rejection. Test data uses non-negative head
weights (the gated-indexer regime), where the 32-head sum has no cancellation
and the fp32 tolerance holds; mixed-sign weights can cancel and are out of the
documented tolerance regime.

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
- The post-processing handles up to 8 pages of a block on one `[256, 32]`
  score tile: the 8 score copies are issued back to back (still one statement
  per page, paired 1:1 with the Cube's writes), scale broadcast, multiply,
  ReLU, weight broadcast, multiply and the 32-head reduce are each issued once,
  and the 8 logits writes are issued back to back. The decode loop stages the
  per-pool scales and the `-inf` marks of invalid pages, so the post-processing
  no longer reads the page table per page. The range mask runs only for a
  batch that is not fully covered by `[pool_start, pool_end)`, on 1D vectors
  padded to a multiple of 64 fp32 lanes (256B compare alignment); `Compare` /
  `Select` need that alignment, which is why a 3-, 5-, 6- or 7-page block pads
  its lanes. The scales and the reduced logits are read through `reinterpret`
  aliases that the auto sync pass cannot follow, so their hand-offs (MTE2 -> V
  before the scale broadcast, V -> MTE3 before the logits copies) are issued
  explicitly with event id 0; a 16-page block runs two batches with an
  explicit MTE3 -> V flag between them. Measured: 243.1 -> 211.7 us (R=4) and
  1,868.7 -> 1,645.8 us (R=32). Scalar time per AIV block drops 25% and vector
  15.5%; MTE3 grows 12.6% (back-to-back copies behind one explicit flag).
- Decode double buffering via `T.Pipelined`: the earlier redefinition failure
  came from the `T.reinterpretcast` locals inside the pipelined body.  With the
  aliases hoisted out of the loop, a 4-page `T.Pipelined(num_stages=2)` probe
  compiles and is bit-exact on device.  Integrating it into the kernel regresses
  +7% on device: the per-page Cube chain and the AIV decode chain are the same
  length, so staging pages only moves the Cube start later and the saved MTE3
  time turns into waiting for the Cube.  The kernel therefore keeps the
  single-buffered form.
