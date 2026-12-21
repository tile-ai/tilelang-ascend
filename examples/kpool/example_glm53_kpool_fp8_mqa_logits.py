"""GLM-5.3 paged FP8 pooled-history logits (fp8_mqa_logits) for Ascend NPU.

For every query row the kernel walks the row's valid pool range
``[pool_start, pool_end)``, gathers the pooled keys from a caller-owned paged
cache through ``pool_page_table``, dequantizes the E4M3 bytes with the same
bit-level scheme the compressor writes, scores the 32 indexer heads
(``keys @ query^T``), applies the cached per-pool scale, ReLU-gates the head
scores, weights them and reduces them to one FP32 logit per pool.  Pools
outside the range or backed by an invalid page emit ``-inf``.  Non-negative
per-pool scales (the compressor contract) are applied after the 32-head
reduce, since ``sum_h w_h relu(s x_h) = s * sum_h w_h relu(x_h)`` for
``s >= 0``; blocks holding any negative (or NaN) scale keep the per-head
order instead.  Even row counts of at least 4 are processed in pairs: one
block owns the same pool-page tile of two consecutive rows.  When both rows of
a pair share the same ``page_table_rows`` entry, their physical pages are
identical, so the keys and scales are decoded once and reused for both rows'
GEMMs; otherwise row 1's pages are decoded into a second workspace slot.  Odd
row counts and batches of 1-2 rows use the single-row kernel variant
(``..._kernel_single``).  A block whose pool span is inactive for its row (no
lane in ``[pool_start, min(pool_end, max_num_pools))``, including empty-range
rows and rows with an invalid page-table row) writes ``-inf`` without decoding,
GEMM or post-processing.

Cache contract (Ascend port): the reference consumes FP8 tensors.  Ascend A2/A3
has no FP8 data path, so this port keeps the very same E4M3 byte patterns in a
``uint8`` ``k_cache`` (written by ``example_glm53_kpool_compress.py``) plus the
FP32 ``scale_cache``, and decodes them in-kernel.  ``query`` is BF16: the E4M3
query values load losslessly into BF16, and the caller folds the per-head query
scale into ``weights`` exactly like the reference.

One kernel, replacing the reference's host-side ``torch.full(-inf)`` prefill:
``..._kernel`` does gather -> E4M3 decode -> ``T.gemm_v0`` -> scale/ReLU/
weights -> head reduce, then overwrites the lanes outside the range or backed
by an invalid page with ``-inf`` before the write (a select, not an additive
``-inf`` mask, so a clamped replacement page holding NaN cannot leak).  The
post-processing handles a batch of pages on one ``[batch * 64, 32]`` score
tile instead of page by page, so its vector ops are issued once per batch
and the score copies run back to back.  A page whose table row, tile or
entry is invalid is marked ``-inf`` while the keys are decoded; a batch that
is not fully inside ``[pool_start, pool_end)`` additionally evaluates the
range mask on 128-lane 1D vectors, and fully covered batches skip it.

Device-side notes:

  - One block owns ``pages_per_block`` consecutive 64-pool cache pages of a
    pair of rows (default: enough pages to cover the device's AI Cores once per
    row pair, capped at 8; the host rounds it up to a multiple of 4 and accepts
    up to 16).  Each of the two AIVs owns ``pages_per_block // 2`` whole pages
    of each row and decodes them in pairs: page A's copies are issued first and
    page B's copies are placed in the middle of page A's decode chain, so B's
    MTE2 runs under the rest of A's decode.  Row 0's pages go to workspace slot
    ``ja`` and, when the rows do not share a page-table row, row 1's pages are
    decoded the same way into slot ``aiv_pages + ja``.  The Cube and the score
    post-processing use the same page-pair granularity: per pair it runs the
    two 128x32 GEMMs (ja, jb) for row 0 and then the two for row 1, reusing the
    loaded keys when the rows share their page-table row.
  - The E4M3 decode assembles the BF16 bit pattern of each key directly in int16
    lanes: the normal magnitude is shift / add, the subnormal (fp32, since
    int16 -> bf16 and bf16 arithmetic are unavailable) case is merged with an
    arithmetic-shift mask instead of a compare/select (AscendC Compare/Select
    only take half/float here), then the sign bits are added: 17 tile operations
    per whole 64x128 page.  The sign bits are peeled off early so the
    byte buffer dies before the fp32 subnormal path.  For subnormal codes
    the sign-free byte already equals the mantissa.  The other lanes of
    this candidate are discarded by the existing mask.
  - The decode loop also stages the per-pool scales of the block and the
    ``-inf`` marks of invalid pages; the post-processing reads the scales
    through a 1D alias of the 2D buffer and the reduced logits through a 2D
    alias, which the auto sync pass cannot follow, so both hand-offs (MTE2 ->
    V before the scale broadcast, V -> MTE3 before the logits copies) are
    issued explicitly with event id 0.  One flat-row reduce_min over the staged
    scales, read back once per block, selects the fast path (scale after the
    head reduce, head-weight broadcast hoisted out of the batch loop); the
    general path keeps the per-head scale broadcast for negative/NaN scales.
  - The Cube/Vector exchange runs through explicit ``workspace_keys`` /
    ``workspace_scores`` GM buffers laid out as ``[grid, 2 * aiv_pages, 128, *]``
    (two pages per Cube iteration, slot ``ja`` for row 0 and ``aiv_pages + ja``
    for row 1; the auto cross-core sync pairs the row 1 key copies on both
    sides under the same ``if shared == 0`` condition, so skipped copies also
    skip their flags on both sides).  This follows
    ``examples/developer_mode/sparse_flash_attn_developer.py``; the
    ``threads=2`` vid-reduction path mis-splits this kernel's sub-region
    copies and small compare/broadcast/index ops (confirmed with probes).
    Workspace buffer names must contain ``workspace`` (the sync pass detects
    them by name).
  - The kernel writes whole static-extent tiles into the
    ``blocks_per_row * pages_per_block * 64`` padded output; the host adapter
    returns the ``[:, :max_num_pools]`` view (1D UB slices are not usable as
    copy operands on this target).

Mode: Developer pass_configs (auto CV combine/sync + auto sync + memory
planning) with ``alloc_L1``/``alloc_L0C``/``alloc_ub`` and explicit
``workspace_idx``, following
``examples/developer_mode/sparse_flash_attn_developer.py``.
"""

import torch

import tilelang
import tilelang.language as T

GLM53_HEAD_DIM = 128
GLM53_INDEX_HEADS = 32
GLM53_PAGE_SIZE = 64
E4M3_MAX = 448.0

# E4M3 lane layout: sign(1) | exp(4) | mantissa(3).  The decode assembles the BF16
# bit pattern of the key directly in int16 lanes (bf16: sign(1) | exp(8) | mant(7)),
# so every shift / mask / bias below is named.
E4M3_EXP_BIAS_GAP = 120  # fp32/bf16 exponent bias (127) - E4M3 exponent bias (7)
E4M3_SUBNORMAL_SCALE = 2.0**-9  # subnormal code step (2^-9)
E4M3_TO_BF16_SHIFT = 4  # sign-free byte << 4: exponent -> bf16 bits 10..7, mantissa -> 6..4
BF16_EXP_BIAS_BITS = E4M3_EXP_BIAS_GAP << 7  # 0x3C00: bias 120 inside the bf16 exponent field
E4M3_SIGN_BIT = 7  # bit index of the sign inside the raw byte
BF16_SIGN_SHIFT = 8  # byte bit 7 -> bf16 bit 15
E4M3_SUBNORMAL_CODE_LIMIT = 8  # sign-free byte < 8 <=> exponent field is zero (subnormal)

# One tile = one cache page (64 pools).
POOL_TILE = GLM53_PAGE_SIZE
# Upper bound on pages batched into one block: the auto cross-core sync emits one
# set/wait pair per page (two pages per loop iteration), and the cross-core flag
# counter saturates above 16 pages.
MAX_PAGES_PER_BLOCK = 16
# Whole pages per post-processing batch (see the kernel): 2 pages = 128 lanes
# keeps the [128, 32] fp32 score/coefficient tiles inside the UB next to the
# whole-page decode buffers.
POST_BATCH_PAGES = 2

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@tilelang.jit(out_idx=[8], workspace_idx=[9, 10], pass_configs=PASS_CONFIGS)
def glm53_kpool_fp8_mqa_logits_kernel(
    num_rows: int,
    max_num_pools: int,
    num_blocks: int,
    num_page_rows: int,
    max_pages: int,
    pages_per_block: int,
    page_size: int = GLM53_PAGE_SIZE,
    num_heads: int = GLM53_INDEX_HEADS,
    head_dim: int = GLM53_HEAD_DIM,
):
    """Build the paged pooled-history logits kernel (whole pages, pair prefetch).

    Inputs:
      query           [num_rows, num_heads, head_dim] bf16
      k_cache         [num_blocks, page_size, head_dim] u8   (E4M3 bytes)
      scale_cache     [num_blocks, page_size] f32
      weights         [num_rows, num_heads] f32
      pool_page_table [num_page_rows, max_pages] i32
      page_table_rows [num_rows] i32
      pool_starts     [num_rows] i32
      pool_ends       [num_rows] i32
    Output:
      logits          [num_rows, blocks_per_row * pages_per_block * POOL_TILE] f32
    Workspaces (allocated by the adapter):
      workspace_keys   [grid, 2 * aiv_pages, 2 * tile_pools, head_dim] bf16
      workspace_scores [grid, 2 * aiv_pages, 2 * tile_pools, num_heads] f32

    One block owns ``pages_per_block`` consecutive 64-pool pages of one row and
    each AIV owns ``aiv_pages = pages_per_block // 2`` whole pages, decoded in
    pairs.  Per pair, page A's key/scale copies are issued first and page B's
    copies are placed between page A's normal-magnitude assembly and its
    subnormal candidate: the auto sync puts the MTE2 -> V flag right after A's
    copies (so A's decode only waits for A) and the one for B before B's decode,
    which lets B's MTE2 run under the rest of A's decode.  The Cube (two 128x128
    key loads, two 128x32 GEMMs, two fixpipes) and the post-processing (two
    score copies) use the same pair granularity, so the auto cross-core sync
    still pairs two producer copies with two consumer copies per workspace per
    iteration.

    Rows are paired (row0 = 2 * (cid // blocks_per_row), row1 = row0 + 1;
    num_rows is even).  When ``tr0 == tr1`` (the same page-table row, hence the
    same physical pages) the decode and the Cube key loads happen once and
    serve both rows; otherwise row 1 decodes and loads its own pages through
    the ``shared == 0`` branches.  Row 1's scales and invalid-page marks are
    copies of row 0's when shared.

    The decoder uses 17 tile operations per 64-pool page; it stages the
    subnormal candidate in ``key_ub`` and uses the original mask and sign logic.

    A block with no active pool lane for either row of its pair (each row's
    [tile0*64, (tile0+pages_per_block)*64) span misses its
    [pool_start, min(pool_end, max_num_pools)) or its page-table row is invalid)
    skips the decode, Cube and post-processing loops and writes ``-inf`` for
    both rows; the AIC and the two AIVs evaluate the same scalar conditions, so
    the generated cross-core flags stay paired.
    """
    if page_size != GLM53_PAGE_SIZE:
        raise ValueError(f"GLM-5.3 k-pool requires page_size={GLM53_PAGE_SIZE}, got {page_size}")
    if num_heads != GLM53_INDEX_HEADS:
        raise ValueError(f"GLM-5.3 indexer requires num_heads={GLM53_INDEX_HEADS}, got {num_heads}")
    if head_dim != GLM53_HEAD_DIM:
        raise ValueError(f"GLM-5.3 indexer requires head_dim={GLM53_HEAD_DIM}, got {head_dim}")
    if num_rows <= 0 or num_rows % 2:
        raise ValueError(f"the paired kernel requires a positive even num_rows, got {num_rows}")
    if pages_per_block < 4 or pages_per_block > MAX_PAGES_PER_BLOCK or pages_per_block % 4:
        raise ValueError(f"pages_per_block must be a multiple of 4 in [4, {MAX_PAGES_PER_BLOCK}], got {pages_per_block}")

    tile_pools = POOL_TILE
    two_pages = 2 * tile_pools
    num_tiles = (max_num_pools + tile_pools - 1) // tile_pools
    blocks_per_row = (num_tiles + pages_per_block - 1) // pages_per_block
    padded_pools = blocks_per_row * pages_per_block * tile_pools
    tile_elems = tile_pools * head_dim
    aiv_pages = pages_per_block // 2
    pairs = aiv_pages // 2
    # One post-processing batch = one decode pair = two whole pages (128 lanes).
    batch = 2
    batches = pairs
    rows = batch * tile_pools
    rows_pad = ((rows + 63) // 64) * 64
    row_pairs = (num_rows + 1) // 2
    grid = row_pairs * blocks_per_row

    @T.prim_func
    def main(
        query: T.Tensor((num_rows, num_heads, head_dim), "bfloat16"),
        k_cache: T.Tensor((num_blocks, page_size, head_dim), "uint8"),
        scale_cache: T.Tensor((num_blocks, page_size), "float32"),
        weights: T.Tensor((num_rows, num_heads), "float32"),
        pool_page_table: T.Tensor((num_page_rows, max_pages), "int32"),
        page_table_rows: T.Tensor((num_rows,), "int32"),
        pool_starts: T.Tensor((num_rows,), "int32"),
        pool_ends: T.Tensor((num_rows,), "int32"),
        logits: T.Tensor((num_rows, padded_pools), "float32"),
        workspace_keys: T.Tensor((grid, 2 * aiv_pages, two_pages, head_dim), "bfloat16"),
        workspace_scores: T.Tensor((grid, 2 * aiv_pages, two_pages, num_heads), "float32"),
    ):
        with T.Kernel(grid, is_npu=True) as (cid, vid):
            row_pair = cid // blocks_per_row
            row0 = 2 * row_pair
            row1 = row0 + 1
            tile0 = (cid % blocks_per_row) * pages_per_block
            page0 = vid * aiv_pages

            # ---- Cube side ----
            q_l1 = T.alloc_L1((num_heads, head_dim), "bfloat16")
            q_l1_b = T.alloc_L1((num_heads, head_dim), "bfloat16")
            key_l1 = T.alloc_L1((two_pages, head_dim), "bfloat16")
            key_l1_b = T.alloc_L1((two_pages, head_dim), "bfloat16")
            scores_l0c = T.alloc_L0C((two_pages, num_heads), "float32")
            scores_l0c_b = T.alloc_L0C((two_pages, num_heads), "float32")
            scores_l0c_1 = T.alloc_L0C((two_pages, num_heads), "float32")
            scores_l0c_b1 = T.alloc_L0C((two_pages, num_heads), "float32")

            # ---- Vector side (this AIV owns aiv_pages whole pages of both rows) ----
            key_u8 = T.alloc_ub((tile_pools, head_dim), "uint8")
            key_u8_b = T.alloc_ub((tile_pools, head_dim), "uint8")
            key_ub = T.alloc_ub((tile_pools, head_dim), "bfloat16")
            w_ub = T.alloc_ub((num_heads,), "float32")
            w_ub_b = T.alloc_ub((num_heads,), "float32")
            scores = T.alloc_ub((rows, num_heads), "float32")
            scales = T.alloc_ub((aiv_pages, tile_pools), "float32")
            scales1 = T.alloc_ub((aiv_pages, tile_pools), "float32")
            mask_all = T.alloc_ub((aiv_pages, tile_pools), "float32")  # 0 / -inf per pool lane (row0)
            mask_all1 = T.alloc_ub((aiv_pages, tile_pools), "float32")  # row1
            scales_b = T.alloc_ub((batch, tile_pools), "float32")
            scales_b1 = T.decl_buffer((rows,), "float32", data=scales_b.data, scope="shared.ub")
            mask_b = T.alloc_ub((batch, tile_pools), "float32")
            mask_b1 = T.decl_buffer((rows,), "float32", data=mask_b.data, scope="shared.ub")
            logits_v = T.alloc_ub((rows,), "float32")
            logits_v2d = T.decl_buffer((1, rows), "float32", data=logits_v.data, scope="shared.ub")
            idx = T.alloc_ub((rows_pad,), "int32")
            idx_f = T.alloc_ub((rows_pad,), "float32")
            m1 = T.alloc_ub((rows_pad,), "uint8")
            m2 = T.alloc_ub((rows_pad,), "uint8")
            scales_min = T.alloc_ub((1, 1), "float32")
            scales_min1 = T.alloc_ub((1, 1), "float32")
            scales_flat = T.decl_buffer((1, aiv_pages * tile_pools), "float32", data=scales.data, scope="shared.ub")
            scales1_flat = T.decl_buffer((1, aiv_pages * tile_pools), "float32", data=scales1.data, scope="shared.ub")

            # E4M3 decode temporaries (one whole 64-pool page).
            dbyte = T.alloc_ub((tile_pools, head_dim), "int16")
            dmag = T.alloc_ub((tile_pools, head_dim), "int16")
            dnos = T.alloc_ub((tile_pools, head_dim), "int16")
            dtmp = T.alloc_ub((tile_pools, head_dim), "int16")
            # The fp16 byte-cast buffer reuses the fp32 subnormal scratch (disjoint
            # live ranges within a page), and the post-processing buffers alias the
            # decode temporaries (disjoint phases): the total UB must stay below
            # AscendC's 184 KB user limit, where the Select temporary buffer lives.
            sub_candidate_f = T.alloc_ub((tile_pools, head_dim), "float32")
            dbyte_f = T.decl_buffer((tile_pools, head_dim), "float16", data=sub_candidate_f.data, scope="shared.ub")
            key_ub_i16 = T.decl_buffer((tile_pools, head_dim), "int16", data=key_ub.data, scope="shared.ub")
            coeff = T.decl_buffer((rows, num_heads), "float32", data=dtmp.data, scope="shared.ub")
            coeff_b = T.decl_buffer((rows, num_heads), "float32", data=dnos.data, scope="shared.ub")

            # Per-row metadata: one scalar GM read each for the whole block.
            tr = T.alloc_var("int32")
            tr = page_table_rows[row0]
            tr1 = T.alloc_var("int32")
            tr1 = page_table_rows[row1]
            st = T.alloc_var("int32")
            st = pool_starts[row0]
            en = T.alloc_var("int32")
            en = pool_ends[row0]
            st1 = T.alloc_var("int32")
            st1 = pool_starts[row1]
            en1 = T.alloc_var("int32")
            en1 = pool_ends[row1]
            shared = T.alloc_var("int32")
            shared = T.if_then_else(tr == tr1, 1, 0)
            hi0 = T.min(en, max_num_pools)
            hi1 = T.min(en1, max_num_pools)
            inact0 = tr < 0 or tr >= num_page_rows or st >= hi0 or tile0 * tile_pools >= hi0 or (tile0 + pages_per_block) * tile_pools <= st
            inact1 = (
                tr1 < 0 or tr1 >= num_page_rows or st1 >= hi1 or tile0 * tile_pools >= hi1 or (tile0 + pages_per_block) * tile_pools <= st1
            )
            if inact0 and inact1:
                # Neither row has an active pool in this block: every lane of both
                # rows is -inf, written without decode, GEMM or post-processing.
                T.tile.fill(logits_v, -T.infinity("float32"))
                T.set_flag("v", "mte3", 0)
                T.wait_flag("v", "mte3", 0)
                for b in T.serial(batches):
                    T.copy(
                        logits_v2d,
                        logits[
                            row0 : row0 + 1,
                            (tile0 + page0 + 2 * b) * tile_pools : (tile0 + page0 + 2 * b + 2) * tile_pools,
                        ],
                    )
                for b in T.serial(batches):
                    T.copy(
                        logits_v2d,
                        logits[
                            row1 : row1 + 1,
                            (tile0 + page0 + 2 * b) * tile_pools : (tile0 + page0 + 2 * b + 2) * tile_pools,
                        ],
                    )
            else:
                # Row roles as plain expressions (no mutable scalars, so no extra
                # pipeline barriers): when only row 1 is active in this block the
                # two rows are swapped so the active row takes the primary decode,
                # GEMM and post-processing path and the inactive sibling is skipped.
                sw = T.if_then_else(inact0, 1, 0)
                r0 = T.if_then_else(sw == 1, row1, row0)
                r1 = T.if_then_else(sw == 1, row0, row1)
                tr_a = T.if_then_else(sw == 1, tr1, tr)
                tr_b = T.if_then_else(sw == 1, tr, tr1)
                tr_a_c = T.max(T.min(tr_a, num_page_rows - 1), 0)
                tr_b_c = T.max(T.min(tr_b, num_page_rows - 1), 0)
                st_a = T.if_then_else(sw == 1, st1, st)
                en_a = T.if_then_else(sw == 1, en1, en)
                st_b = T.if_then_else(sw == 1, st, st1)
                en_b = T.if_then_else(sw == 1, en, en1)
                row1_on = T.if_then_else(inact0, 0, T.if_then_else(inact1, 0, 1))
                # 1. Decode row0's pages (slot 0) and, when the rows use different
                #    page-table rows, row1's pages (slot 1).
                T.tile.fill(mask_all, 0.0)
                T.tile.fill(mask_all1, 0.0)
                for p in T.serial(pairs):
                    ja = 2 * p
                    jb = 2 * p + 1
                    tile_a = tile0 + page0 + ja
                    page_c_a = T.max(T.min(tile_a, max_pages - 1), 0)
                    entry_a = pool_page_table[tr_a_c, page_c_a]
                    blk_a = T.max(T.min(entry_a, num_blocks - 1), 0)
                    tile_b = tile0 + page0 + jb
                    page_c_b = T.max(T.min(tile_b, max_pages - 1), 0)
                    entry_b = pool_page_table[tr_a_c, page_c_b]
                    blk_b = T.max(T.min(entry_b, num_blocks - 1), 0)
                    if tr_a < 0 or tr_a >= num_page_rows or tile_a >= max_pages or entry_a < 0 or entry_a >= num_blocks:
                        T.tile.fill(mask_all[ja : ja + 1, 0:tile_pools], -T.infinity("float32"))
                    if tr_a < 0 or tr_a >= num_page_rows or tile_b >= max_pages or entry_b < 0 or entry_b >= num_blocks:
                        T.tile.fill(mask_all[jb : jb + 1, 0:tile_pools], -T.infinity("float32"))

                    T.copy(k_cache[blk_a, 0:tile_pools, 0:head_dim], key_u8)
                    T.copy(scale_cache[blk_a : blk_a + 1, 0:tile_pools], scales[ja : ja + 1, 0:tile_pools])

                    # Page A: E4M3 bytes -> BF16 bits in int16 lanes, 17 vector ops.
                    # Prefetch B between the normal and subnormal paths of A.
                    T.tile.cast(dbyte_f, key_u8, "CAST_NONE", tile_elems)
                    T.tile.cast(dbyte, dbyte_f, "CAST_RINT", tile_elems)
                    T.tile.bitwise_rshift(dtmp, dbyte, E4M3_SIGN_BIT)
                    T.tile.bitwise_lshift(dtmp, dtmp, E4M3_SIGN_BIT)
                    T.tile.sub(dnos, dbyte, dtmp)
                    T.tile.bitwise_lshift(dtmp, dtmp, BF16_SIGN_SHIFT)
                    T.tile.bitwise_lshift(dmag, dnos, E4M3_TO_BF16_SHIFT)
                    T.tile.add(dmag, dmag, T.int16(BF16_EXP_BIAS_BITS))
                    T.copy(k_cache[blk_b, 0:tile_pools, 0:head_dim], key_u8_b)
                    T.copy(scale_cache[blk_b : blk_b + 1, 0:tile_pools], scales[jb : jb + 1, 0:tile_pools])
                    # For dnos < 8, dnos == (dnos & 7). The mask discards all
                    # other lanes, so extracting the mantissa separately is redundant.
                    T.tile.cast(sub_candidate_f, dnos, "CAST_NONE", tile_elems)
                    T.tile.mul(sub_candidate_f, sub_candidate_f, E4M3_SUBNORMAL_SCALE)
                    T.tile.cast(key_ub, sub_candidate_f, "CAST_RINT", tile_elems)
                    T.tile.add(dnos, dnos, T.int16(-E4M3_SUBNORMAL_CODE_LIMIT))
                    T.tile.bitwise_rshift(dnos, dnos, 15)
                    T.tile.sub(dbyte, key_ub_i16, dmag)
                    T.tile.bitwise_and(dbyte, dbyte, dnos)
                    T.tile.add(dmag, dmag, dbyte)
                    T.tile.add(key_ub_i16, dtmp, dmag)
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    T.copy(
                        key_ub,
                        workspace_keys[cid, ja, vid * tile_pools : vid * tile_pools + tile_pools, 0:head_dim],
                    )

                    # Page B: the copies above are already in flight.
                    T.tile.cast(dbyte_f, key_u8_b, "CAST_NONE", tile_elems)
                    T.tile.cast(dbyte, dbyte_f, "CAST_RINT", tile_elems)
                    T.tile.bitwise_rshift(dtmp, dbyte, E4M3_SIGN_BIT)
                    T.tile.bitwise_lshift(dtmp, dtmp, E4M3_SIGN_BIT)
                    T.tile.sub(dnos, dbyte, dtmp)
                    T.tile.bitwise_lshift(dtmp, dtmp, BF16_SIGN_SHIFT)
                    T.tile.bitwise_lshift(dmag, dnos, E4M3_TO_BF16_SHIFT)
                    T.tile.add(dmag, dmag, T.int16(BF16_EXP_BIAS_BITS))
                    T.tile.cast(sub_candidate_f, dnos, "CAST_NONE", tile_elems)
                    T.tile.mul(sub_candidate_f, sub_candidate_f, E4M3_SUBNORMAL_SCALE)
                    T.tile.cast(key_ub, sub_candidate_f, "CAST_RINT", tile_elems)
                    T.tile.add(dnos, dnos, T.int16(-E4M3_SUBNORMAL_CODE_LIMIT))
                    T.tile.bitwise_rshift(dnos, dnos, 15)
                    T.tile.sub(dbyte, key_ub_i16, dmag)
                    T.tile.bitwise_and(dbyte, dbyte, dnos)
                    T.tile.add(dmag, dmag, dbyte)
                    T.tile.add(key_ub_i16, dtmp, dmag)
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    T.copy(
                        key_ub,
                        workspace_keys[cid, jb, vid * tile_pools : vid * tile_pools + tile_pools, 0:head_dim],
                    )

                    if row1_on == 1:  # noqa: SIM102 - mirrors the Cube-side nesting for flag pairing
                        if shared == 0:
                            entry1_a = pool_page_table[tr_b_c, page_c_a]
                            blk1_a = T.max(T.min(entry1_a, num_blocks - 1), 0)
                            entry1_b = pool_page_table[tr_b_c, page_c_b]
                            blk1_b = T.max(T.min(entry1_b, num_blocks - 1), 0)
                            if tr_b < 0 or tr_b >= num_page_rows or tile_a >= max_pages or entry1_a < 0 or entry1_a >= num_blocks:
                                T.tile.fill(mask_all1[ja : ja + 1, 0:tile_pools], -T.infinity("float32"))
                            if tr_b < 0 or tr_b >= num_page_rows or tile_b >= max_pages or entry1_b < 0 or entry1_b >= num_blocks:
                                T.tile.fill(mask_all1[jb : jb + 1, 0:tile_pools], -T.infinity("float32"))

                            T.copy(k_cache[blk1_a, 0:tile_pools, 0:head_dim], key_u8)
                            T.copy(scale_cache[blk1_a : blk1_a + 1, 0:tile_pools], scales1[ja : ja + 1, 0:tile_pools])

                            # Page A: E4M3 bytes -> BF16 bits in int16 lanes, 17 vector ops.
                            # Prefetch B between the normal and subnormal paths of A.
                            T.tile.cast(dbyte_f, key_u8, "CAST_NONE", tile_elems)
                            T.tile.cast(dbyte, dbyte_f, "CAST_RINT", tile_elems)
                            T.tile.bitwise_rshift(dtmp, dbyte, E4M3_SIGN_BIT)
                            T.tile.bitwise_lshift(dtmp, dtmp, E4M3_SIGN_BIT)
                            T.tile.sub(dnos, dbyte, dtmp)
                            T.tile.bitwise_lshift(dtmp, dtmp, BF16_SIGN_SHIFT)
                            T.tile.bitwise_lshift(dmag, dnos, E4M3_TO_BF16_SHIFT)
                            T.tile.add(dmag, dmag, T.int16(BF16_EXP_BIAS_BITS))
                            T.copy(k_cache[blk1_b, 0:tile_pools, 0:head_dim], key_u8_b)
                            T.copy(scale_cache[blk1_b : blk1_b + 1, 0:tile_pools], scales1[jb : jb + 1, 0:tile_pools])
                            # For dnos < 8, dnos == (dnos & 7). The mask discards all
                            # other lanes, so extracting the mantissa separately is redundant.
                            T.tile.cast(sub_candidate_f, dnos, "CAST_NONE", tile_elems)
                            T.tile.mul(sub_candidate_f, sub_candidate_f, E4M3_SUBNORMAL_SCALE)
                            T.tile.cast(key_ub, sub_candidate_f, "CAST_RINT", tile_elems)
                            T.tile.add(dnos, dnos, T.int16(-E4M3_SUBNORMAL_CODE_LIMIT))
                            T.tile.bitwise_rshift(dnos, dnos, 15)
                            T.tile.sub(dbyte, key_ub_i16, dmag)
                            T.tile.bitwise_and(dbyte, dbyte, dnos)
                            T.tile.add(dmag, dmag, dbyte)
                            T.tile.add(key_ub_i16, dtmp, dmag)
                            T.set_flag("v", "mte3", 0)
                            T.wait_flag("v", "mte3", 0)
                            T.copy(
                                key_ub,
                                workspace_keys[cid, aiv_pages + ja, vid * tile_pools : vid * tile_pools + tile_pools, 0:head_dim],
                            )

                            # Page B: the copies above are already in flight.
                            T.tile.cast(dbyte_f, key_u8_b, "CAST_NONE", tile_elems)
                            T.tile.cast(dbyte, dbyte_f, "CAST_RINT", tile_elems)
                            T.tile.bitwise_rshift(dtmp, dbyte, E4M3_SIGN_BIT)
                            T.tile.bitwise_lshift(dtmp, dtmp, E4M3_SIGN_BIT)
                            T.tile.sub(dnos, dbyte, dtmp)
                            T.tile.bitwise_lshift(dtmp, dtmp, BF16_SIGN_SHIFT)
                            T.tile.bitwise_lshift(dmag, dnos, E4M3_TO_BF16_SHIFT)
                            T.tile.add(dmag, dmag, T.int16(BF16_EXP_BIAS_BITS))
                            T.tile.cast(sub_candidate_f, dnos, "CAST_NONE", tile_elems)
                            T.tile.mul(sub_candidate_f, sub_candidate_f, E4M3_SUBNORMAL_SCALE)
                            T.tile.cast(key_ub, sub_candidate_f, "CAST_RINT", tile_elems)
                            T.tile.add(dnos, dnos, T.int16(-E4M3_SUBNORMAL_CODE_LIMIT))
                            T.tile.bitwise_rshift(dnos, dnos, 15)
                            T.tile.sub(dbyte, key_ub_i16, dmag)
                            T.tile.bitwise_and(dbyte, dbyte, dnos)
                            T.tile.add(dmag, dmag, dbyte)
                            T.tile.add(key_ub_i16, dtmp, dmag)
                            T.set_flag("v", "mte3", 0)
                            T.wait_flag("v", "mte3", 0)
                            T.copy(
                                key_ub,
                                workspace_keys[cid, aiv_pages + jb, vid * tile_pools : vid * tile_pools + tile_pools, 0:head_dim],
                            )

                if shared != 0:
                    # Row 1 shares row 0's physical pages: reuse its staged scales
                    # and invalid-page marks.
                    T.copy(scales, scales1)
                    T.copy(mask_all, mask_all1)

                # Per-row negative-scale detection (a NaN also takes the general path):
                # one flat-row min over the whole staged scales buffer (the two-step
                # [aiv_pages, 1] form went through the padded adv-API ReduceMin, which
                # read past the buffer and only saw the first page).
                T.reduce_min(scales_flat, scales_min, dim=-1)
                T.reduce_min(scales1_flat, scales_min1, dim=-1)
                scale_ok = T.alloc_var("float32")
                with T.Scope("V"):
                    scale_ok = scales_min[0, 0]
                scale_ok1 = T.alloc_var("float32")
                with T.Scope("V"):
                    scale_ok1 = scales_min1[0, 0]

                # 2. Cube: two 128x32 GEMMs per page pair per row; row 1 reuses the
                #    loaded keys when it shares row 0's page table row.
                T.copy(query[r0, 0:num_heads, 0:head_dim], q_l1)
                T.copy(query[r1, 0:num_heads, 0:head_dim], q_l1_b)
                for p in T.serial(pairs):
                    ja = 2 * p
                    jb = 2 * p + 1
                    T.copy(workspace_keys[cid, ja, 0:two_pages, 0:head_dim], key_l1)
                    T.copy(workspace_keys[cid, jb, 0:two_pages, 0:head_dim], key_l1_b)
                    T.gemm_v0(key_l1, q_l1, scores_l0c, transpose_B=True, init=True)
                    T.copy(scores_l0c, workspace_scores[cid, ja, 0:two_pages, 0:num_heads])
                    T.gemm_v0(key_l1_b, q_l1, scores_l0c_b, transpose_B=True, init=True)
                    T.copy(scores_l0c_b, workspace_scores[cid, jb, 0:two_pages, 0:num_heads])
                    if row1_on == 1:
                        if shared == 0:
                            T.copy(workspace_keys[cid, aiv_pages + ja, 0:two_pages, 0:head_dim], key_l1)
                            T.copy(workspace_keys[cid, aiv_pages + jb, 0:two_pages, 0:head_dim], key_l1_b)
                        T.gemm_v0(key_l1, q_l1_b, scores_l0c_1, transpose_B=True, init=True)
                        T.copy(scores_l0c_1, workspace_scores[cid, aiv_pages + ja, 0:two_pages, 0:num_heads])
                        T.gemm_v0(key_l1_b, q_l1_b, scores_l0c_b1, transpose_B=True, init=True)
                        T.copy(scores_l0c_b1, workspace_scores[cid, aiv_pages + jb, 0:two_pages, 0:num_heads])

                # 3. Vector: row 0 for every batch, then row 1 for every batch when
                #    it is active in this block (ReLU gate, head weights, 32-head
                #    reduce, per-pool scale, masks, write).  The row 1 loop sits
                #    behind a single row1_on branch so the hot loops stay branch-free.
                T.copy(weights[r0, 0:num_heads], w_ub)
                T.copy(weights[r1, 0:num_heads], w_ub_b)
                T.tile.broadcast(coeff, w_ub, axis=0)
                T.tile.broadcast(coeff_b, w_ub_b, axis=0)
                for b in T.serial(batches):
                    # ---- row 0 ----
                    T.copy(
                        workspace_scores[cid, 2 * b, vid * tile_pools : vid * tile_pools + tile_pools, 0:num_heads],
                        scores[0:tile_pools, 0:num_heads],
                    )
                    T.copy(
                        workspace_scores[cid, 2 * b + 1, vid * tile_pools : vid * tile_pools + tile_pools, 0:num_heads],
                        scores[tile_pools:rows, 0:num_heads],
                    )
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)
                    T.copy(scales[2 * b : 2 * b + 1, 0:tile_pools], scales_b[0:1, 0:tile_pools])
                    T.copy(scales[2 * b + 1 : 2 * b + 2, 0:tile_pools], scales_b[1:2, 0:tile_pools])
                    T.copy(mask_all[2 * b : 2 * b + 1, 0:tile_pools], mask_b[0:1, 0:tile_pools])
                    T.copy(mask_all[2 * b + 1 : 2 * b + 2, 0:tile_pools], mask_b[1:2, 0:tile_pools])
                    if scale_ok >= 0.0:
                        T.tile.relu(scores, scores)
                        T.tile.mul(scores, scores, coeff)
                        if b > 0:
                            T.wait_flag("mte3", "v", 0)
                        T.reduce_sum(scores, logits_v, dim=-1)
                        T.tile.mul(logits_v, logits_v, scales_b1)
                    else:
                        T.tile.broadcast(coeff, scales_b1, axis=1)
                        T.tile.mul(scores, scores, coeff)
                        T.tile.relu(scores, scores)
                        T.tile.broadcast(coeff, w_ub, axis=0)
                        T.tile.mul(scores, scores, coeff)
                        if b > 0:
                            T.wait_flag("mte3", "v", 0)
                        T.reduce_sum(scores, logits_v, dim=-1)
                    # Overwrite invalid pages with -inf via select, then the row 0
                    # range mask (compare/select order as in the single-row kernel).
                    T.tile.compare(m1, mask_b1, T.float32(0), "GE")
                    T.tile.select(logits_v, m1, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                    base = (tile0 + page0 + 2 * b) * tile_pools
                    if base < st_a or base + rows > en_a or base + rows > max_num_pools:
                        T.tile.createvecindex(idx, 0)
                        T.tile.add(idx, idx, T.int32(base))
                        T.tile.cast(idx_f, idx, "CAST_RINT", rows_pad)
                        T.tile.compare(m1, idx_f, T.float32(st_a), "GE")
                        T.tile.compare(m2, idx_f, T.float32(T.min(en_a, max_num_pools)), "LT")
                        T.tile.select(logits_v, m1, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                        T.tile.select(logits_v, m2, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    T.copy(logits_v2d, logits[r0 : r0 + 1, base : base + rows])
                    T.set_flag("mte3", "v", 0)
                if row1_on == 1:
                    for b in T.serial(batches):
                        # ---- row 1 ----
                        T.copy(
                            workspace_scores[cid, aiv_pages + 2 * b, vid * tile_pools : vid * tile_pools + tile_pools, 0:num_heads],
                            scores[0:tile_pools, 0:num_heads],
                        )
                        T.copy(
                            workspace_scores[cid, aiv_pages + 2 * b + 1, vid * tile_pools : vid * tile_pools + tile_pools, 0:num_heads],
                            scores[tile_pools:rows, 0:num_heads],
                        )
                        T.set_flag("mte2", "v", 0)
                        T.wait_flag("mte2", "v", 0)
                        T.copy(scales1[2 * b : 2 * b + 1, 0:tile_pools], scales_b[0:1, 0:tile_pools])
                        T.copy(scales1[2 * b + 1 : 2 * b + 2, 0:tile_pools], scales_b[1:2, 0:tile_pools])
                        T.copy(mask_all1[2 * b : 2 * b + 1, 0:tile_pools], mask_b[0:1, 0:tile_pools])
                        T.copy(mask_all1[2 * b + 1 : 2 * b + 2, 0:tile_pools], mask_b[1:2, 0:tile_pools])
                        if scale_ok1 >= 0.0:
                            T.tile.relu(scores, scores)
                            T.tile.mul(scores, scores, coeff_b)
                            T.wait_flag("mte3", "v", 0)
                            T.reduce_sum(scores, logits_v, dim=-1)
                            T.tile.mul(logits_v, logits_v, scales_b1)
                        else:
                            T.tile.broadcast(coeff_b, scales_b1, axis=1)
                            T.tile.mul(scores, scores, coeff_b)
                            T.tile.relu(scores, scores)
                            T.tile.broadcast(coeff_b, w_ub_b, axis=0)
                            T.tile.mul(scores, scores, coeff_b)
                            T.wait_flag("mte3", "v", 0)
                            T.reduce_sum(scores, logits_v, dim=-1)
                        T.tile.compare(m1, mask_b1, T.float32(0), "GE")
                        T.tile.select(logits_v, m1, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                        base = (tile0 + page0 + 2 * b) * tile_pools
                        if base < st_b or base + rows > en_b or base + rows > max_num_pools:
                            T.tile.createvecindex(idx, 0)
                            T.tile.add(idx, idx, T.int32(base))
                            T.tile.cast(idx_f, idx, "CAST_RINT", rows_pad)
                            T.tile.compare(m1, idx_f, T.float32(st_b), "GE")
                            T.tile.compare(m2, idx_f, T.float32(T.min(en_b, max_num_pools)), "LT")
                            T.tile.select(logits_v, m1, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                            T.tile.select(logits_v, m2, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                        T.set_flag("v", "mte3", 0)
                        T.wait_flag("v", "mte3", 0)
                        T.copy(logits_v2d, logits[r1 : r1 + 1, base : base + rows])
                        if b + 1 < batches:
                            T.set_flag("mte3", "v", 0)
                else:
                    # Row 1 has no active pool in this block: wait for row 0's
                    # logits_v copy to drain, then write -inf for every batch.
                    T.wait_flag("mte3", "v", 0)
                    T.tile.fill(logits_v, -T.infinity("float32"))
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    for b in T.serial(batches):
                        T.copy(
                            logits_v2d,
                            logits[
                                r1 : r1 + 1,
                                (tile0 + page0 + 2 * b) * tile_pools : (tile0 + page0 + 2 * b + 2) * tile_pools,
                            ],
                        )

    return main


@tilelang.jit(out_idx=[8], workspace_idx=[9, 10], pass_configs=PASS_CONFIGS)
def glm53_kpool_fp8_mqa_logits_kernel_single(
    num_rows: int,
    max_num_pools: int,
    num_blocks: int,
    num_page_rows: int,
    max_pages: int,
    pages_per_block: int,
    page_size: int = GLM53_PAGE_SIZE,
    num_heads: int = GLM53_INDEX_HEADS,
    head_dim: int = GLM53_HEAD_DIM,
):
    """Build the paged pooled-history logits kernel (whole pages, pair prefetch).

    Inputs:
      query           [num_rows, num_heads, head_dim] bf16
      k_cache         [num_blocks, page_size, head_dim] u8   (E4M3 bytes)
      scale_cache     [num_blocks, page_size] f32
      weights         [num_rows, num_heads] f32
      pool_page_table [num_page_rows, max_pages] i32
      page_table_rows [num_rows] i32
      pool_starts     [num_rows] i32
      pool_ends       [num_rows] i32
    Output:
      logits          [num_rows, blocks_per_row * pages_per_block * POOL_TILE] f32
    Workspaces (allocated by the adapter):
      workspace_keys   [grid, aiv_pages, 2 * tile_pools, head_dim] bf16
      workspace_scores [grid, aiv_pages, 2 * tile_pools, num_heads] f32

    Single-row kernel variant (used for odd row counts and batches of 1-2
    rows; the paired kernel handles even row counts of at least 4).

    One block owns ``pages_per_block`` consecutive 64-pool pages of one row and
    each AIV owns ``aiv_pages = pages_per_block // 2`` whole pages, decoded in
    pairs.  Per pair, page A's key/scale copies are issued first and page B's
    copies are placed between page A's normal-magnitude assembly and its
    subnormal candidate: the auto sync puts the MTE2 -> V flag right after A's
    copies (so A's decode only waits for A) and the one for B before B's decode,
    which lets B's MTE2 run under the rest of A's decode.  The Cube (two 128x128
    key loads, two 128x32 GEMMs, two fixpipes) and the post-processing (two
    score copies) use the same pair granularity, so the auto cross-core sync
    still pairs two producer copies with two consumer copies per workspace per
    iteration.

    The decoder uses 17 tile operations per 64-pool page; it stages the
    subnormal candidate in ``key_ub`` and uses the original mask and sign logic.

    A block with no active pool lane (its [tile0*64, (tile0+pages_per_block)*64)
    span misses [pool_start, min(pool_end, max_num_pools)), or with an invalid
    page-table row) skips the decode, Cube and post-processing loops and writes
    ``-inf``; both the AIC and the two AIVs evaluate the same scalar condition,
    so the generated cross-core flags stay paired.
    """
    if page_size != GLM53_PAGE_SIZE:
        raise ValueError(f"GLM-5.3 k-pool requires page_size={GLM53_PAGE_SIZE}, got {page_size}")
    if num_heads != GLM53_INDEX_HEADS:
        raise ValueError(f"GLM-5.3 indexer requires num_heads={GLM53_INDEX_HEADS}, got {num_heads}")
    if head_dim != GLM53_HEAD_DIM:
        raise ValueError(f"GLM-5.3 indexer requires head_dim={GLM53_HEAD_DIM}, got {head_dim}")
    if pages_per_block < 4 or pages_per_block > MAX_PAGES_PER_BLOCK or pages_per_block % 4:
        raise ValueError(f"pages_per_block must be a multiple of 4 in [4, {MAX_PAGES_PER_BLOCK}], got {pages_per_block}")

    tile_pools = POOL_TILE
    two_pages = 2 * tile_pools
    num_tiles = (max_num_pools + tile_pools - 1) // tile_pools
    blocks_per_row = (num_tiles + pages_per_block - 1) // pages_per_block
    padded_pools = blocks_per_row * pages_per_block * tile_pools
    tile_elems = tile_pools * head_dim
    aiv_pages = pages_per_block // 2
    pairs = aiv_pages // 2
    # One post-processing batch = one decode pair = two whole pages (128 lanes).
    batch = 2
    batches = pairs
    rows = batch * tile_pools
    rows_pad = ((rows + 63) // 64) * 64
    grid = num_rows * blocks_per_row

    @T.prim_func
    def main(
        query: T.Tensor((num_rows, num_heads, head_dim), "bfloat16"),
        k_cache: T.Tensor((num_blocks, page_size, head_dim), "uint8"),
        scale_cache: T.Tensor((num_blocks, page_size), "float32"),
        weights: T.Tensor((num_rows, num_heads), "float32"),
        pool_page_table: T.Tensor((num_page_rows, max_pages), "int32"),
        page_table_rows: T.Tensor((num_rows,), "int32"),
        pool_starts: T.Tensor((num_rows,), "int32"),
        pool_ends: T.Tensor((num_rows,), "int32"),
        logits: T.Tensor((num_rows, padded_pools), "float32"),
        workspace_keys: T.Tensor((grid, aiv_pages, two_pages, head_dim), "bfloat16"),
        workspace_scores: T.Tensor((grid, aiv_pages, two_pages, num_heads), "float32"),
    ):
        with T.Kernel(grid, is_npu=True) as (cid, vid):
            row = cid // blocks_per_row
            tile0 = (cid % blocks_per_row) * pages_per_block
            page0 = vid * aiv_pages

            # ---- Cube side ----
            q_l1 = T.alloc_L1((num_heads, head_dim), "bfloat16")
            key_l1 = T.alloc_L1((two_pages, head_dim), "bfloat16")
            key_l1_b = T.alloc_L1((two_pages, head_dim), "bfloat16")
            scores_l0c = T.alloc_L0C((two_pages, num_heads), "float32")
            scores_l0c_b = T.alloc_L0C((two_pages, num_heads), "float32")

            # ---- Vector side (this AIV owns aiv_pages whole pages) ----
            key_u8 = T.alloc_ub((tile_pools, head_dim), "uint8")
            key_u8_b = T.alloc_ub((tile_pools, head_dim), "uint8")
            key_ub = T.alloc_ub((tile_pools, head_dim), "bfloat16")
            w_ub = T.alloc_ub((num_heads,), "float32")
            scores = T.alloc_ub((rows, num_heads), "float32")
            scales = T.alloc_ub((aiv_pages, tile_pools), "float32")
            mask_all = T.alloc_ub((aiv_pages, tile_pools), "float32")  # 0 / -inf per pool lane
            scales_b = T.alloc_ub((batch, tile_pools), "float32")
            scales_b1 = T.decl_buffer((rows,), "float32", data=scales_b.data, scope="shared.ub")
            mask_b = T.alloc_ub((batch, tile_pools), "float32")
            mask_b1 = T.decl_buffer((rows,), "float32", data=mask_b.data, scope="shared.ub")
            logits_v = T.alloc_ub((rows,), "float32")
            logits_v2d = T.decl_buffer((1, rows), "float32", data=logits_v.data, scope="shared.ub")
            idx = T.alloc_ub((rows_pad,), "int32")
            idx_f = T.alloc_ub((rows_pad,), "float32")
            m1 = T.alloc_ub((rows_pad,), "uint8")
            m2 = T.alloc_ub((rows_pad,), "uint8")
            scales_min = T.alloc_ub((1, 1), "float32")
            scales_flat = T.decl_buffer((1, aiv_pages * tile_pools), "float32", data=scales.data, scope="shared.ub")

            # E4M3 decode temporaries (one whole 64-pool page).
            dbyte = T.alloc_ub((tile_pools, head_dim), "int16")
            dmag = T.alloc_ub((tile_pools, head_dim), "int16")
            dnos = T.alloc_ub((tile_pools, head_dim), "int16")
            dtmp = T.alloc_ub((tile_pools, head_dim), "int16")
            # The fp16 byte-cast buffer reuses the fp32 subnormal scratch (disjoint
            # live ranges within a page), and the post-processing buffers alias the
            # decode temporaries (disjoint phases): the total UB must stay below
            # AscendC's 184 KB user limit, where the Select temporary buffer lives.
            sub_candidate_f = T.alloc_ub((tile_pools, head_dim), "float32")
            dbyte_f = T.decl_buffer((tile_pools, head_dim), "float16", data=sub_candidate_f.data, scope="shared.ub")
            key_ub_i16 = T.decl_buffer((tile_pools, head_dim), "int16", data=key_ub.data, scope="shared.ub")
            coeff = T.decl_buffer((rows, num_heads), "float32", data=dtmp.data, scope="shared.ub")

            # Per-row metadata: one scalar GM read each for the whole block.
            tr = T.alloc_var("int32")
            tr = page_table_rows[row]
            tr_c = T.max(T.min(tr, num_page_rows - 1), 0)
            st = T.alloc_var("int32")
            st = pool_starts[row]
            en = T.alloc_var("int32")
            en = pool_ends[row]

            hi = T.min(en, max_num_pools)
            scale_ok = T.alloc_var("float32")
            if tr < 0 or tr >= num_page_rows or st >= hi or tile0 * tile_pools >= hi or (tile0 + pages_per_block) * tile_pools <= st:
                # No active pool in this block: every lane is -inf, so write it
                # without decode, GEMM or post-processing.  The AIC takes the
                # same branch (same condition on the same scalar inputs), so
                # no cross-core flag is set or waited on either side.
                T.tile.fill(logits_v, -T.infinity("float32"))
                T.set_flag("v", "mte3", 0)
                T.wait_flag("v", "mte3", 0)
                for b in T.serial(batches):
                    T.copy(
                        logits_v2d,
                        logits[
                            row : row + 1,
                            (tile0 + page0 + 2 * b) * tile_pools : (tile0 + page0 + 2 * b + 2) * tile_pools,
                        ],
                    )
            else:
                # 1. Decode this AIV's pages in pairs: both key/scale copies of the pair
                # are issued first, then the two pages are decoded and written.  The
                # second page's MTE2 therefore overlaps the first page's decode.
                T.tile.fill(mask_all, 0.0)
                for p in T.serial(pairs):
                    ja = 2 * p
                    jb = 2 * p + 1
                    tile_a = tile0 + page0 + ja
                    page_c_a = T.max(T.min(tile_a, max_pages - 1), 0)
                    entry_a = pool_page_table[tr_c, page_c_a]
                    blk_a = T.max(T.min(entry_a, num_blocks - 1), 0)
                    tile_b = tile0 + page0 + jb
                    page_c_b = T.max(T.min(tile_b, max_pages - 1), 0)
                    entry_b = pool_page_table[tr_c, page_c_b]
                    blk_b = T.max(T.min(entry_b, num_blocks - 1), 0)
                    if tr < 0 or tr >= num_page_rows or tile_a >= max_pages or entry_a < 0 or entry_a >= num_blocks:
                        T.tile.fill(mask_all[ja : ja + 1, 0:tile_pools], -T.infinity("float32"))
                    if tr < 0 or tr >= num_page_rows or tile_b >= max_pages or entry_b < 0 or entry_b >= num_blocks:
                        T.tile.fill(mask_all[jb : jb + 1, 0:tile_pools], -T.infinity("float32"))

                    T.copy(k_cache[blk_a, 0:tile_pools, 0:head_dim], key_u8)
                    T.copy(scale_cache[blk_a : blk_a + 1, 0:tile_pools], scales[ja : ja + 1, 0:tile_pools])

                    # Page A: E4M3 bytes -> BF16 bits in int16 lanes, 17 vector ops.
                    # Prefetch B between the normal and subnormal paths of A.
                    T.tile.cast(dbyte_f, key_u8, "CAST_NONE", tile_elems)
                    T.tile.cast(dbyte, dbyte_f, "CAST_RINT", tile_elems)
                    T.tile.bitwise_rshift(dtmp, dbyte, E4M3_SIGN_BIT)
                    T.tile.bitwise_lshift(dtmp, dtmp, E4M3_SIGN_BIT)
                    T.tile.sub(dnos, dbyte, dtmp)
                    T.tile.bitwise_lshift(dtmp, dtmp, BF16_SIGN_SHIFT)
                    T.tile.bitwise_lshift(dmag, dnos, E4M3_TO_BF16_SHIFT)
                    T.tile.add(dmag, dmag, T.int16(BF16_EXP_BIAS_BITS))
                    T.copy(k_cache[blk_b, 0:tile_pools, 0:head_dim], key_u8_b)
                    T.copy(scale_cache[blk_b : blk_b + 1, 0:tile_pools], scales[jb : jb + 1, 0:tile_pools])
                    # For dnos < 8, dnos == (dnos & 7). The mask discards all
                    # other lanes, so extracting the mantissa separately is redundant.
                    T.tile.cast(sub_candidate_f, dnos, "CAST_NONE", tile_elems)
                    T.tile.mul(sub_candidate_f, sub_candidate_f, E4M3_SUBNORMAL_SCALE)
                    T.tile.cast(key_ub, sub_candidate_f, "CAST_RINT", tile_elems)
                    T.tile.add(dnos, dnos, T.int16(-E4M3_SUBNORMAL_CODE_LIMIT))
                    T.tile.bitwise_rshift(dnos, dnos, 15)
                    T.tile.sub(dbyte, key_ub_i16, dmag)
                    T.tile.bitwise_and(dbyte, dbyte, dnos)
                    T.tile.add(dmag, dmag, dbyte)
                    T.tile.add(key_ub_i16, dtmp, dmag)
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    T.copy(
                        key_ub,
                        workspace_keys[cid, ja, vid * tile_pools : vid * tile_pools + tile_pools, 0:head_dim],
                    )

                    # Page B: the copies above are already in flight.
                    T.tile.cast(dbyte_f, key_u8_b, "CAST_NONE", tile_elems)
                    T.tile.cast(dbyte, dbyte_f, "CAST_RINT", tile_elems)
                    T.tile.bitwise_rshift(dtmp, dbyte, E4M3_SIGN_BIT)
                    T.tile.bitwise_lshift(dtmp, dtmp, E4M3_SIGN_BIT)
                    T.tile.sub(dnos, dbyte, dtmp)
                    T.tile.bitwise_lshift(dtmp, dtmp, BF16_SIGN_SHIFT)
                    T.tile.bitwise_lshift(dmag, dnos, E4M3_TO_BF16_SHIFT)
                    T.tile.add(dmag, dmag, T.int16(BF16_EXP_BIAS_BITS))
                    T.tile.cast(sub_candidate_f, dnos, "CAST_NONE", tile_elems)
                    T.tile.mul(sub_candidate_f, sub_candidate_f, E4M3_SUBNORMAL_SCALE)
                    T.tile.cast(key_ub, sub_candidate_f, "CAST_RINT", tile_elems)
                    T.tile.add(dnos, dnos, T.int16(-E4M3_SUBNORMAL_CODE_LIMIT))
                    T.tile.bitwise_rshift(dnos, dnos, 15)
                    T.tile.sub(dbyte, key_ub_i16, dmag)
                    T.tile.bitwise_and(dbyte, dbyte, dnos)
                    T.tile.add(dmag, dmag, dbyte)
                    T.tile.add(key_ub_i16, dtmp, dmag)
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    T.copy(
                        key_ub,
                        workspace_keys[cid, jb, vid * tile_pools : vid * tile_pools + tile_pools, 0:head_dim],
                    )

                # Non-negative per-pool scales allow the scale multiply after the
                # 32-head reduce: sum_h w_h relu(s x_h) = s * sum_h w_h relu(x_h).
                # Detect any negative scale once per block (a NaN also fails the
                # >= 0 test and takes the general per-head branch); one flat-row min
                # over the whole staged buffer (the two-step [aiv_pages, 1] form went
                # through the padded adv-API ReduceMin, which read past the buffer and
                # only saw the first page).
                T.reduce_min(scales_flat, scales_min, dim=-1)

                # 2. Cube: one 128x32 GEMM per page, two pages per iteration.
                T.copy(query[row, 0:num_heads, 0:head_dim], q_l1)
                for p in T.serial(pairs):
                    ja = 2 * p
                    jb = 2 * p + 1
                    T.copy(workspace_keys[cid, ja, 0:two_pages, 0:head_dim], key_l1)
                    T.copy(workspace_keys[cid, jb, 0:two_pages, 0:head_dim], key_l1_b)
                    T.gemm_v0(key_l1, q_l1, scores_l0c, transpose_B=True, init=True)
                    T.copy(scores_l0c, workspace_scores[cid, ja, 0:two_pages, 0:num_heads])
                    T.gemm_v0(key_l1_b, q_l1, scores_l0c_b, transpose_B=True, init=True)
                    T.copy(scores_l0c_b, workspace_scores[cid, jb, 0:two_pages, 0:num_heads])

                # 3. Vector: ReLU gate, per-head weights, head reduce, scale, mask,
                #    write; one batch of two whole pages (one pair) at a time.
                T.copy(weights[row, 0:num_heads], w_ub)
                T.tile.broadcast(coeff, w_ub, axis=0)  # per-column constant (head weight)
                with T.Scope("V"):
                    scale_ok = scales_min[0, 0]
                for b in T.serial(batches):
                    T.copy(
                        workspace_scores[cid, 2 * b, vid * tile_pools : vid * tile_pools + tile_pools, 0:num_heads],
                        scores[0:tile_pools, 0:num_heads],
                    )
                    T.copy(
                        workspace_scores[cid, 2 * b + 1, vid * tile_pools : vid * tile_pools + tile_pools, 0:num_heads],
                        scores[tile_pools:rows, 0:num_heads],
                    )
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)
                    T.copy(scales[2 * b : 2 * b + 1, 0:tile_pools], scales_b[0:1, 0:tile_pools])
                    T.copy(scales[2 * b + 1 : 2 * b + 2, 0:tile_pools], scales_b[1:2, 0:tile_pools])
                    T.copy(mask_all[2 * b : 2 * b + 1, 0:tile_pools], mask_b[0:1, 0:tile_pools])
                    T.copy(mask_all[2 * b + 1 : 2 * b + 2, 0:tile_pools], mask_b[1:2, 0:tile_pools])
                    if scale_ok >= 0.0:
                        # Fast path: every scale of the block is non-negative, so the
                        # per-pool scale is applied once after the head reduce.
                        T.tile.relu(scores, scores)
                        T.tile.mul(scores, scores, coeff)
                        if batches > 1:  # noqa: SIM102 -- compile-time guard around a runtime condition
                            if b > 0:
                                T.wait_flag("mte3", "v", 0)
                        T.reduce_sum(scores, logits_v, dim=-1)
                        T.tile.mul(logits_v, logits_v, scales_b1)
                    else:
                        # General path: per-head scale before ReLU (negative scales).
                        T.tile.broadcast(coeff, scales_b1, axis=1)  # per-row constant (pool scale)
                        T.tile.mul(scores, scores, coeff)
                        T.tile.relu(scores, scores)
                        T.tile.broadcast(coeff, w_ub, axis=0)  # per-column constant (head weight)
                        T.tile.mul(scores, scores, coeff)
                        if batches > 1:  # noqa: SIM102 -- compile-time guard around a runtime condition
                            if b > 0:
                                T.wait_flag("mte3", "v", 0)
                        T.reduce_sum(scores, logits_v, dim=-1)

                    # Overwrite invalid pages with -inf via select (not an additive
                    # -inf mask): a clamped replacement page holding a NaN scale
                    # would otherwise give NaN + (-inf) = NaN.
                    T.tile.compare(m1, mask_b1, T.float32(0), "GE")
                    T.tile.select(logits_v, m1, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                    base = (tile0 + page0 + 2 * b) * tile_pools
                    if base < st or base + rows > en or base + rows > max_num_pools:
                        # Apply the two range conditions directly to ``logits_v`` with
                        # ``select`` instead of adding an additive mask buffer: the
                        # select writes exactly ``rows`` lanes, so the counter mode
                        # that compare/select leave behind cannot spill into the next
                        # buffer the way a repeat-2 add on a counter-mode mask can.
                        # Both compares must run before either select (hence two mask
                        # buffers, m1 and m2): a count-mode select ends with ResetMask
                        # + SetMaskNorm, so a CompareScalar placed after it runs in
                        # norm mask mode and mis-writes the mask's upper lanes.
                        T.tile.createvecindex(idx, 0)
                        T.tile.add(idx, idx, T.int32(base))
                        T.tile.cast(idx_f, idx, "CAST_RINT", rows_pad)
                        T.tile.compare(m1, idx_f, T.float32(st), "GE")
                        T.tile.compare(m2, idx_f, T.float32(T.min(en, max_num_pools)), "LT")
                        T.tile.select(logits_v, m1, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                        T.tile.select(logits_v, m2, logits_v, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    T.copy(logits_v2d, logits[row : row + 1, base : base + rows])
                    if batches > 1:  # noqa: SIM102 -- compile-time guard around a runtime condition
                        if b + 1 < batches:
                            T.set_flag("mte3", "v", 0)

    return main


def _validate_inputs(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    weights: torch.Tensor,
    pool_page_table: torch.Tensor,
    page_table_rows: torch.Tensor,
    pool_starts: torch.Tensor,
    pool_ends: torch.Tensor,
    max_num_pools: int,
    num_heads: int,
    head_dim: int,
) -> None:
    """Metadata-only validation (shapes/dtypes/device/contiguity)."""
    if num_heads != GLM53_INDEX_HEADS:
        raise ValueError(f"GLM-5.3 indexer requires num_heads={GLM53_INDEX_HEADS}, got {num_heads}")
    if head_dim != GLM53_HEAD_DIM:
        raise ValueError(f"GLM-5.3 indexer requires head_dim={GLM53_HEAD_DIM}, got {head_dim}")
    if max_num_pools < 0:
        raise ValueError(f"max_num_pools must be nonnegative, got {max_num_pools}")
    if query.ndim != 3:
        raise ValueError(f"query must have rank 3, got shape {tuple(query.shape)}")
    if tuple(query.shape[1:]) != (num_heads, head_dim):
        raise ValueError(f"query must have shape [num_rows, {num_heads}, {head_dim}], got {tuple(query.shape)}")
    if k_cache.ndim != 3 or k_cache.shape[2] != head_dim:
        raise ValueError(f"k_cache must have shape [num_blocks, page_size, {head_dim}], got {tuple(k_cache.shape)}")
    if k_cache.shape[1] != GLM53_PAGE_SIZE:
        raise ValueError(f"k_cache must use page_size={GLM53_PAGE_SIZE}, got {k_cache.shape[1]}")
    if tuple(scale_cache.shape) != tuple(k_cache.shape[:2]):
        raise ValueError(
            "scale_cache must match the first two k_cache dimensions; "
            f"got k_cache={tuple(k_cache.shape)}, scale_cache={tuple(scale_cache.shape)}"
        )
    num_rows = query.shape[0]
    if tuple(weights.shape) != (num_rows, num_heads):
        raise ValueError(f"weights must have shape {(num_rows, num_heads)}, got {tuple(weights.shape)}")
    if pool_page_table.ndim != 2 or pool_page_table.shape[0] <= 0 or pool_page_table.shape[1] <= 0:
        raise ValueError(f"pool_page_table must be a nonempty rank-2 tensor, got {tuple(pool_page_table.shape)}")
    for name, tensor in (
        ("page_table_rows", page_table_rows),
        ("pool_starts", pool_starts),
        ("pool_ends", pool_ends),
    ):
        if tuple(tensor.shape) != (num_rows,):
            raise ValueError(f"{name} must have shape {(num_rows,)}, got {tuple(tensor.shape)}")
        if tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be torch.int32, got {tensor.dtype}")

    if query.dtype != torch.bfloat16:
        raise TypeError(f"query must be torch.bfloat16 (E4M3 values load losslessly), got {query.dtype}")
    if k_cache.dtype != torch.uint8:
        raise TypeError(f"k_cache must be torch.uint8 (E4M3 bytes), got {k_cache.dtype}")
    if scale_cache.dtype != torch.float32:
        raise TypeError(f"scale_cache must be torch.float32, got {scale_cache.dtype}")
    if weights.dtype != torch.float32:
        raise TypeError(f"weights must be torch.float32, got {weights.dtype}")
    if pool_page_table.dtype != torch.int32:
        raise TypeError(f"pool_page_table must be torch.int32, got {pool_page_table.dtype}")

    tensors = (query, k_cache, scale_cache, weights, pool_page_table, page_table_rows, pool_starts, pool_ends)
    if any(t.device.type != "npu" for t in tensors):
        raise ValueError("all tensors must be on an Ascend NPU device")
    if any(t.device != query.device for t in tensors):
        raise ValueError("all tensors must be on the same device")
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous")


CUBE_CORE_NUM: int | None = None


def _cube_core_num() -> int:
    """Physical AI Core count of the current device (fallback: 910B3 = 20)."""
    global CUBE_CORE_NUM
    if CUBE_CORE_NUM is None:
        try:
            import torch_npu

            CUBE_CORE_NUM = int(torch_npu.npu.get_device_properties(0).cube_core_num)
        except Exception:
            CUBE_CORE_NUM = 20
    return CUBE_CORE_NUM


def _default_pages_per_block(num_rows: int, num_tiles: int, paired: bool) -> int:
    """Batch enough pages per block that the grid covers every AI Core."""
    row_groups = max(1, (num_rows + 1) // 2) if paired else max(num_rows, 1)
    blocks_per_row = max(1, _cube_core_num() // row_groups)
    pages = max(1, (num_tiles + blocks_per_row - 1) // blocks_per_row)
    # 8 pages/block measured faster than 16 on 910B3 (flag and L2 pressure).
    return min(pages, 8)


def glm53_kpool_fp8_mqa_logits(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    weights: torch.Tensor,
    pool_page_table: torch.Tensor,
    page_table_rows: torch.Tensor,
    pool_starts: torch.Tensor,
    pool_ends: torch.Tensor,
    *,
    max_num_pools: int,
    num_heads: int = GLM53_INDEX_HEADS,
    head_dim: int = GLM53_HEAD_DIM,
    pages_per_block: int | None = None,
) -> torch.Tensor:
    """Compute FP32 pool logits from caller-owned paged FP8 caches.

    Returns a ``[num_rows, max_num_pools]`` FP32 tensor where pools outside
    ``[pool_starts[r], pool_ends[r])`` or backed by an invalid page are ``-inf``.
    ``max_num_pools`` is required (the reference derives it with a device
    reduction; this port keeps the host path free of device reads).  The
    returned tensor is a view of the padded kernel output, whose row width is
    ``ceil(num_tiles / pages_per_block) * pages_per_block * 64``; for
    ``num_rows > 1`` the view is contiguous only when ``max_num_pools`` equals
    that padded width (i.e. ``num_tiles`` is a multiple of ``pages_per_block``).
    Even row counts of at least 4 use the paired kernel (one kernel block owns
    a pair of consecutive rows; rows of a pair that share the same
    ``page_table_rows`` entry decode their keys once); odd row counts and
    batches of 1-2 rows use the single-row kernel.  ``pages_per_block`` batches
    consecutive 64-pool pages into one kernel block (default: enough pages to
    cover the device's AI Cores once per row or row pair).  The kernel decodes
    whole pages in pairs, so the value is rounded up to the next multiple of 4.
    """
    _validate_inputs(
        query,
        k_cache,
        scale_cache,
        weights,
        pool_page_table,
        page_table_rows,
        pool_starts,
        pool_ends,
        max_num_pools,
        num_heads,
        head_dim,
    )
    if query.shape[0] == 0 or max_num_pools == 0:
        return torch.empty((query.shape[0], max_num_pools), dtype=torch.float32, device=query.device)
    if k_cache.shape[0] == 0:
        # No physical page exists, so every page-table entry is invalid and
        # every pool maps to -inf; skip the launch (the kernel would otherwise
        # clamp a page index onto an empty cache).
        return torch.full(
            (query.shape[0], max_num_pools),
            -torch.inf,
            dtype=torch.float32,
            device=query.device,
        )

    num_rows = query.shape[0]
    # Even row counts of at least 4 pair two rows per block (sharing the key
    # decode when the pair uses the same page-table row); odd counts and 1-2
    # row batches keep one row per block (a paired R=2 batch would be a single
    # block doing both rows serially, measured slower).
    paired = num_rows >= 4 and num_rows % 2 == 0
    num_tiles = (max_num_pools + POOL_TILE - 1) // POOL_TILE
    if pages_per_block is None:
        pages_per_block = _default_pages_per_block(num_rows, num_tiles, paired)
    if pages_per_block < 1 or pages_per_block > MAX_PAGES_PER_BLOCK:
        raise ValueError(f"pages_per_block must be in [1, {MAX_PAGES_PER_BLOCK}], got {pages_per_block}")
    # The kernel decodes whole pages in pairs (one pair per AIV iteration), so the
    # value is rounded up to the next multiple of 4; pages beyond num_tiles are masked.
    pages_per_block = max(4, ((pages_per_block + 3) // 4) * 4)

    kernel_fn = glm53_kpool_fp8_mqa_logits_kernel if paired else glm53_kpool_fp8_mqa_logits_kernel_single
    kernel = kernel_fn(
        num_rows,
        max_num_pools,
        k_cache.shape[0],
        pool_page_table.shape[0],
        pool_page_table.shape[1],
        pages_per_block,
    )
    out = kernel(
        query,
        k_cache,
        scale_cache,
        weights,
        pool_page_table,
        page_table_rows,
        pool_starts,
        pool_ends,
    )
    return out[:, :max_num_pools]


def glm53_kpool_fp8_mqa_logits_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    weights: torch.Tensor,
    pool_page_table: torch.Tensor,
    page_table_rows: torch.Tensor,
    pool_starts: torch.Tensor,
    pool_ends: torch.Tensor,
    *,
    max_num_pools: int,
) -> torch.Tensor:
    """PyTorch reference (CPU): E4M3 bytes decode exactly, -inf outside the range."""
    output = torch.full(
        (query.shape[0], max_num_pools),
        -torch.inf,
        dtype=torch.float32,
        device=query.device,
    )
    page_size = k_cache.shape[1]
    num_page_rows, table_width = pool_page_table.shape
    if k_cache.shape[0] == 0:
        return output
    for row in range(query.shape[0]):
        table_row = int(page_table_rows[row])
        start = max(0, int(pool_starts[row]))
        end = min(int(pool_ends[row]), max_num_pools, table_width * page_size)
        if not 0 <= table_row < num_page_rows or start >= end:
            continue
        logical = torch.arange(start, end, dtype=torch.long, device=query.device)
        blocks = pool_page_table[table_row, logical // page_size].long()
        valid = (blocks >= 0) & (blocks < k_cache.shape[0])
        logical = logical[valid]
        if logical.numel() == 0:
            continue
        blocks = blocks[valid]
        offsets = logical % page_size
        # Filter invalid blocks before indexing, including negative Python indices.
        keys = k_cache[blocks, offsets].view(torch.float8_e4m3fn).float()
        scales = scale_cache[blocks, offsets].float()
        per_head = torch.einsum("nd,hd->nh", keys, query[row].float())
        output[row, logical] = (per_head.mul(scales[:, None]).clamp_min(0.0) * weights[row][None, :]).sum(dim=1)
    return output


def test() -> None:
    """Single small smoke case: 2 rows, 2-tile rows, full ranges."""
    torch.manual_seed(20261020)
    num_rows, max_num_pools = 2, 128
    num_blocks = 4
    query = (torch.randn(num_rows, GLM53_INDEX_HEADS, GLM53_HEAD_DIM) * 0.5).to(torch.bfloat16)
    weights = torch.rand(num_rows, GLM53_INDEX_HEADS) + 0.1
    # Cache bytes: E4M3-encoded random values in [0, 448), non-negative scales.
    raw = torch.rand(num_blocks, GLM53_PAGE_SIZE, GLM53_HEAD_DIM) * E4M3_MAX
    k_cache = raw.to(torch.float8_e4m3fn).view(torch.uint8)
    scale_cache = torch.rand(num_blocks, GLM53_PAGE_SIZE) + 0.5
    page_table_rows = torch.tensor([0, 1], dtype=torch.int32)
    pool_page_table = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int32)
    pool_starts = torch.zeros(num_rows, dtype=torch.int32)
    pool_ends = torch.full((num_rows,), max_num_pools, dtype=torch.int32)

    expected = glm53_kpool_fp8_mqa_logits_reference(
        query,
        k_cache,
        scale_cache,
        weights,
        pool_page_table,
        page_table_rows,
        pool_starts,
        pool_ends,
        max_num_pools=max_num_pools,
    )

    actual = glm53_kpool_fp8_mqa_logits(
        query.npu(),
        k_cache.npu(),
        scale_cache.npu(),
        weights.npu(),
        pool_page_table.npu(),
        page_table_rows.npu(),
        pool_starts.npu(),
        pool_ends.npu(),
        max_num_pools=max_num_pools,
    )
    torch.npu.synchronize()

    actual_cpu = actual.cpu()
    assert torch.equal(torch.isinf(actual_cpu) & (actual_cpu < 0), torch.isinf(expected) & (expected < 0))
    torch.testing.assert_close(actual_cpu, expected, rtol=2**-10, atol=2**-16)
    print(f"fp8_mqa_logits: logits{tuple(actual.shape)} match reference (max diff {(actual_cpu - expected).abs().max().item():.3e})")
    print("Kernel Output Match!")


if __name__ == "__main__":
    test()
