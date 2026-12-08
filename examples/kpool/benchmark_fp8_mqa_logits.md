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
| Main kernel | one block owns `pages_per_block` consecutive 64-pool pages of one row; two AIVs each own a 32-pool half of every page: clamped page-table lookup, bulk 32x128B gather, whole-half E4M3 decode; Cube runs one 64x32x128 GEMM per page; Vector does scale, ReLU, per-head weights, 32-head reduce and the mask; one static-extent write per half-page | batching pages amortizes the per-block query load, page-table metadata and cross-core handshake; the page-sized GEMM satisfies the L0 fractal constraints with an 8KB L0C accumulator |
| Page batching | `pages_per_block` defaults to enough pages to cover the device's AI Cores once per row, capped at 8 | 8 pages/block measured faster than 1, 2, 4 and 16 pages/block on 910B3; the auto cross-core sync emits one flag pair per page, and the flag counter saturates above 16 pages |
| Validity mask | built in-kernel on a `[32 pools, 32 heads]` tile (0 inside the range with a valid page, -inf otherwise) and added after the head reduce; fully valid tiles skip it on a fast path | removes a separate mask kernel (previously ~25% of device time) and keeps every compare/select above the 256B vector-op floor |
| CV exchange | explicit `workspace_keys` / `workspace_scores` GM buffers, one producer/consumer pair each; auto cross-core sync | the `threads=2` vid-reduction path mis-splits this kernel's sub-region copies and small compare/broadcast/index ops (confirmed with probes) |
| FP8 path | `k_cache` uint8 + in-kernel bit-level E4M3 decode | A2/A3 has no FP8 data path; bytes match the reference cache exactly |
| Host adapter | metadata-only validation (no `.item()`/device reads); padded output + view | keeps the D2H round-trip out of the hot path |

## 4. Performance (kernel-only, graph replay)

Shape: page_size=64, head_dim=128, 32 indexer heads, full valid pool ranges,
page table backing every page (the pattern used by the upstream tests).

| R (rows) | max_num_pools | grid (blocks) | pages/block | kernel-only (us) | ns / pool-row |
|----------|---------------|---------------|-------------|------------------|---------------|
| 2 | 128 | 4 | 1 | 8.8 | 34.4 |
| 8 | 1,024 | 16 | 8 | 25.4 | 3.1 |
| 4 | 32,768 | 256 | 8 | 243.1 | 1.85 |
| 32 | 32,768 | 2,048 | 8 | 1,868.7 | 1.78 |

The current numbers include the fast-path mask, bit-sign decode and int16-lane
decode (§8). Against the immediately previous build (283.5 / 2,166.6 us) the
int16 decode is 14.2% (R=4) and 13.7% (R=32) faster; against the original
pre-optimization baseline (330.5 / 2,557.5 us) the kernel as a whole is 26.4%
and 26.9% faster. All four rows were re-measured on the same build; run-to-run
variance is below 2% (R=32 measured 1,838.2 ~ 1,868.7 us across runs).

## 5. Performance Analysis

msprof (`op`, R=4 / 32,768 pools, 512 AIVs, one launch, mean per AIV block):

| Pipe (AIV) | PR head (int32 decode) | int16 decode | delta |
|------------|------------------------|--------------|-------|
| Task Duration | 284.9 us | 252.4 us | −11.4% |
| AIV block time | 20.94 us | 18.38 us | −12.2% |
| vector | 10.66 us (51.0%) | 7.51 us (41.3%) | **−29.5%** |
| MTE2 | 4.29 us (20.5%) | 4.37 us (23.8%) | +1.9% |
| MTE3 | 2.21 us (10.6%) | 2.22 us (12.2%) | +0.5% |
| scalar | 16.36 us (78.1%) | 13.64 us (74.0%) | −16.6% |
| AIC block time | 16.52 us | 13.78 us | −16.6% |
| AIC cube | 0.48 us (2.9%) | 0.48 us (3.5%) | — |

The Task Duration row is one profiled launch; the graph-replay numbers in §4
are ~4% lower (243.1 us) because the profiled launch includes the msprof
serialization.

- The int16 decode moved exactly the vector lane: −3.15 us per AIV block
  (−29.5%) with MTE2/MTE3 unchanged, i.e. the GM traffic did not move (as
  designed). Scalar dropped −16.6% as well because the chain issues 17
  instructions instead of 19 and most repeat counts halved. The AIC block
  shrinks in step with the AIV because it mostly waits for the vector side.
- The kernel is still instruction-issue bound, not bandwidth bound: at
  252.4 us the effective bandwidth is ~120 MB / 252.4 us ~ 475 GB/s, about 40%
  of the 1.2 TB/s HBM peak, and the per-block UB GM->UB / UB->GM bandwidth
  usage rates are ~0.11% / 0.13%.
- After the change, scalar (13.64 us, 74%) is the largest AIV lane, vector is
  7.51 us (41%), and MTE2 + MTE3 are 6.59 us (36% together). Simulator
  timelines (smoke 4-block and 16-block x 2-page) show the change only on the
  VECTOR lane (union 1.38 -> 1.18 us and 2.74 -> 2.26 us, -14% / -18%);
  VECTOR x MTE2 overlap stays low (0.12-0.34 us, ~2-20% of the MTE2 time
  depending on shape) and MTE3 never overlaps. The 16x2 sim models the key
  copy on MTE3 ~1.6x longer than before while the real profile has MTE3
  unchanged, so the simulator's MTE3 waits are not reliable; the practical
  conclusion is only that the MTE paths are still not hidden. The next two
  steps therefore keep their targets: block-level post-processing merge
  (fewer, larger vector ops and less issue/sync overhead) and decode double
  buffering (hide MTE2/MTE3 behind compute, judged by a real-machine A/B).
  The Cube stays nearly idle (3.5% of the AIC time) because one 64x32x128 GEMM
  per page is tiny.
- Batching pages is what removed the per-block overhead: at one page per block
  the same kernel takes 543 us; at 8 pages per block the baseline was 330 us
  and the current build is 243.1 us.  Larger batches are capped by the
  cross-core flag counter (16 pages hang, 8 are safe).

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

All tests in `test_example_glm53_kpool_fp8_mqa_logits.py` pass (11/11). The
comparison is position-sensitive: the exact `-inf` mask is compared first, then
the finite logits are checked with `rtol=2^-10`, `atol=2^-16` (the smoke case
reports max diff 1.953e-3, within tolerance). Metadata (`uint8` bytes, `int32`
indices) is compared exactly. The cases cover full ranges, partial/empty/
page-unaligned ranges, invalid page entries, non-multiple `max_num_pools`,
batched pages (including a non-page-aligned batched tail), an exhaustive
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
- Decode double buffering via `T.Pipelined`: the earlier redefinition failure
  came from the `T.reinterpretcast` locals inside the pipelined body.  With the
  aliases hoisted out of the loop, a 4-page `T.Pipelined(num_stages=2)` probe
  compiles and is bit-exact on device; integrating it into the kernel (and the
  manual-buffer fallback with `AUTO_SYNC=False`) remains future work.
