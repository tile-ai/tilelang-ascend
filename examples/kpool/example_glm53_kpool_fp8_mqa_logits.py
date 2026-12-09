"""GLM-5.3 paged FP8 pooled-history logits (fp8_mqa_logits) for Ascend NPU.

For every query row the kernel walks the row's valid pool range
``[pool_start, pool_end)``, gathers the pooled keys from a caller-owned paged
cache through ``pool_page_table``, dequantizes the E4M3 bytes with the same
bit-level scheme the compressor writes, scores the 32 indexer heads
(``keys @ query^T``), applies the cached per-pool scale, ReLU-gates the head
scores, weights them and reduces them to one FP32 logit per pool.  Pools
outside the range or backed by an invalid page emit ``-inf``.

Cache contract (Ascend port): the reference consumes FP8 tensors.  Ascend A2/A3
has no FP8 data path, so this port keeps the very same E4M3 byte patterns in a
``uint8`` ``k_cache`` (written by ``example_glm53_kpool_compress.py``) plus the
FP32 ``scale_cache``, and decodes them in-kernel.  ``query`` is BF16: the E4M3
query values load losslessly into BF16, and the caller folds the per-head query
scale into ``weights`` exactly like the reference.

One kernel, replacing the reference's host-side ``torch.full(-inf)`` prefill:
``..._kernel`` does gather -> E4M3 decode -> ``T.gemm_v0`` -> scale/ReLU/
weights -> head reduce, then adds the per-lane validity mask (``0`` inside
the range with a valid page, ``-inf`` otherwise) before the write.  The
post-processing handles a batch of pages on one ``[batch * 32, 32]`` score
tile instead of page by page, so its vector ops are issued once per batch
and the score copies run back to back.  A page whose table row, tile or
entry is invalid is marked ``-inf`` while the keys are decoded; a batch that
is not fully inside ``[pool_start, pool_end)`` additionally evaluates the
range mask on padded 1D vectors (256 B compare alignment), and fully covered
batches skip it.

Device-side notes:

  - One block owns ``pages_per_block`` consecutive 64-pool cache pages of one
    row (default: enough pages to cover the device's AI Cores once per row,
    capped at 8).  Each of the two AIVs owns ``pages_per_block // 2`` whole
    pages: one clamped page-table lookup plus one bulk 8 KB page copy, one
    whole-page E4M3 decode, then its own contiguous pool range of the score
    post-processing, ``POST_BATCH_PAGES`` pages per vector pass, with a single
    logits write per batch.  The Cube consumes two pages per iteration (one
    128-row key load, one 128x32 GEMM, one fixpipe), which halves its per-page
    issue overhead.  Whole-page ownership halves the decode instruction count
    and the per-page loop overhead versus the former 32-pool half-page split.
  - The E4M3 decode assembles the BF16 bit pattern of each key directly in int16
    lanes: the normal magnitude is shift / add, the subnormal (fp32, since
    int16 -> bf16 and bf16 arithmetic are unavailable) case is merged with an
    arithmetic-shift mask instead of a compare/select (AscendC Compare/Select
    only take half/float here), then the sign bits are added: 20 vector ops on
    whole 64x128 pages (16 KB tiles), replacing the 17-op half-page chain that
    had to be issued twice per page.  The sign bits are peeled off early so the
    byte buffer dies before the fp32 subnormal path, and the mantissa uses
    shift pairs, which keeps the 64-pool tile inside the UB budget.  The
    decoded keys are bit-identical to the former int32 chain, so the precision
    contract is unchanged.
  - The decode loop also stages the per-pool scales of the block and the
    ``-inf`` marks of invalid pages; the post-processing reads the scales
    through a 1D alias of the 2D buffer and the reduced logits through a 2D
    alias, which the auto sync pass cannot follow, so both hand-offs (MTE2 ->
    V before the scale broadcast, V -> MTE3 before the logits copies) are
    issued explicitly with event id 0.
  - The Cube/Vector exchange runs through explicit ``workspace_keys`` /
    ``workspace_scores`` GM buffers laid out as ``[grid, aiv_pages, 128, *]``
    (two pages per Cube iteration; one producer/consumer copy per iteration
    each), which the auto cross-core sync can pair 1:1.  This follows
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
# set/wait pair per whole-page iteration (two pages), and the cross-core flag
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
    """Build the paged pooled-history logits kernel (whole pages per AIV).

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

    One block owns ``pages_per_block`` consecutive 64-pool pages of one row and
    each AIV owns ``aiv_pages = pages_per_block // 2`` whole pages: it decodes a
    whole page per iteration (one bulk 8 KB key copy, one 64x128 decode chain,
    one 16 KB key write), so the per-page instruction count is half of the
    half-page split.  The Cube consumes two pages per iteration (one 128x128
    key load, one 128x32 GEMM, one fixpipe) and the two AIVs read their own
    page of the 128-row score tile per iteration, so the auto cross-core sync
    still pairs exactly one producer copy with one consumer copy per workspace
    per iteration.  The post-processing runs on ``POST_BATCH_PAGES`` whole pages
    (128 rows) at a time and each AIV writes its own contiguous pool range with
    a single logits copy per batch.

    Decode chain (int16 lanes, 20 vector ops): the sign bit is peeled off with
    shift/subtract pairs so ``dbyte`` dies before the fp32 subnormal path and the
    64-pool tile fits the UB budget; the mantissa uses shift pairs instead of a
    constant mask for the same reason.  The chain stays bit-identical to the
    int32 decode.
    """
    if page_size != GLM53_PAGE_SIZE:
        raise ValueError(f"GLM-5.3 k-pool requires page_size={GLM53_PAGE_SIZE}, got {page_size}")
    if num_heads != GLM53_INDEX_HEADS:
        raise ValueError(f"GLM-5.3 indexer requires num_heads={GLM53_INDEX_HEADS}, got {num_heads}")
    if head_dim != GLM53_HEAD_DIM:
        raise ValueError(f"GLM-5.3 indexer requires head_dim={GLM53_HEAD_DIM}, got {head_dim}")
    if pages_per_block < 2 or pages_per_block > MAX_PAGES_PER_BLOCK or pages_per_block % 2:
        raise ValueError(f"pages_per_block must be an even number in [2, {MAX_PAGES_PER_BLOCK}], got {pages_per_block}")

    tile_pools = POOL_TILE
    two_pages = 2 * tile_pools
    num_tiles = (max_num_pools + tile_pools - 1) // tile_pools
    blocks_per_row = (num_tiles + pages_per_block - 1) // pages_per_block
    padded_pools = blocks_per_row * pages_per_block * tile_pools
    tile_elems = tile_pools * head_dim
    aiv_pages = pages_per_block // 2
    # Post-processing handles a batch of whole pages on one [rows, heads] tile;
    # 4 pages (256 rows, 32 KB per fp32 tile) fits the UB next to the decode
    # buffers, so a block with more pages runs several batches.
    batch = min(aiv_pages, POST_BATCH_PAGES)
    batches = (aiv_pages + batch - 1) // batch
    rows = batch * tile_pools
    # CompareScalar needs 256-byte aligned operands; whole 64-pool pages are
    # 64 fp32 lanes each, so no padding is needed.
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
            scores_l0c = T.alloc_L0C((two_pages, num_heads), "float32")

            # ---- Vector side (this AIV owns aiv_pages whole pages) ----
            key_u8 = T.alloc_ub((tile_pools, head_dim), "uint8")
            key_ub = T.alloc_ub((tile_pools, head_dim), "bfloat16")
            w_ub = T.alloc_ub((num_heads,), "float32")
            # Post-processing handles a batch of whole pages at once: this AIV's
            # pages form one [rows, heads] tile (rows = batch * 64).
            scores = T.alloc_ub((rows, num_heads), "float32")
            coeff = T.alloc_ub((rows, num_heads), "float32")  # per-pool scale, then per-head weights
            # Per-page scales and validity marks, staged by the decode loop.
            scales = T.alloc_ub((aiv_pages, tile_pools), "float32")
            mask_all = T.alloc_ub((aiv_pages, tile_pools), "float32")  # 0 / -inf per pool lane
            scales_flat = T.alloc_ub((aiv_pages * tile_pools,), "float32")
            T.reinterpretcast(scales_flat, scales, "float")
            mask_flat = T.alloc_ub((aiv_pages * tile_pools,), "float32")
            T.reinterpretcast(mask_flat, mask_all, "float")
            # A multi-batch block copies the batch's slices into these 1D-viewed
            # buffers (unused, 1 KB, when the block is a single batch).
            scales_b = T.alloc_ub((batch, tile_pools), "float32")
            scales_b1 = T.alloc_ub((rows,), "float32")
            T.reinterpretcast(scales_b1, scales_b, "float")
            mask_b = T.alloc_ub((batch, tile_pools), "float32")
            mask_b1 = T.alloc_ub((rows,), "float32")
            T.reinterpretcast(mask_b1, mask_b, "float")
            logits_v = T.alloc_ub((rows,), "float32")
            logits_v2d = T.alloc_ub((1, rows), "float32")  # 2D view of ``logits_v``
            T.reinterpretcast(logits_v2d, logits_v, "float")
            # Range mask scratch (whole pages are 64-lane aligned already).
            idx = T.alloc_ub((rows_pad,), "int32")
            idx_f = T.alloc_ub((rows_pad,), "float32")
            m1 = T.alloc_ub((rows_pad,), "uint8")
            rmask = T.alloc_ub((rows_pad,), "float32")  # float view of ``idx`` (dead by then)
            T.reinterpretcast(rmask, idx, "float")

            # E4M3 decode temporaries (whole 64-pool page).  ``key_ub_i16`` is an
            # int16 view of the bf16 output buffer (a type alias, no data
            # movement); it also stages the subnormal magnitude, which keeps the
            # 64-pool tile inside the UB budget without a constant mask buffer.
            dbyte_f = T.alloc_ub((tile_pools, head_dim), "float16")
            dbyte = T.alloc_ub((tile_pools, head_dim), "int16")  # raw byte value
            dmag = T.alloc_ub((tile_pools, head_dim), "int16")  # magnitude bits (bf16 layout)
            dnos = T.alloc_ub((tile_pools, head_dim), "int16")  # byte without the sign bit
            dman = T.alloc_ub((tile_pools, head_dim), "int16")  # mantissa, then the merge diff
            dtmp = T.alloc_ub((tile_pools, head_dim), "int16")  # sign bits
            dman_f = T.alloc_ub((tile_pools, head_dim), "float32")  # subnormal magnitude
            key_ub_i16 = T.alloc_ub((tile_pools, head_dim), "int16")  # int16 view of key_ub
            T.reinterpretcast(key_ub_i16, key_ub, "int16_t")

            # Per-row metadata: one scalar GM read each for the whole block.
            tr = T.alloc_var("int32")
            tr = page_table_rows[row]
            tr_c = T.max(T.min(tr, num_page_rows - 1), 0)
            st = T.alloc_var("int32")
            st = pool_starts[row]
            en = T.alloc_var("int32")
            en = pool_ends[row]

            # 1. Decode this AIV's whole pages into workspace_keys.  The same loop
            # stages what step 3 needs per page: the pool scales (one row of
            # ``scales``) and, for a page whose row / tile / table entry is
            # invalid, a -inf mark on its lanes of the validity mask (reads stay
            # clamped, as for the keys).
            T.tile.fill(mask_all, 0.0)
            for j in T.serial(aiv_pages):
                tile = tile0 + page0 + j
                page_c = T.max(T.min(tile, max_pages - 1), 0)
                entry = pool_page_table[tr_c, page_c]
                blk = T.max(T.min(entry, num_blocks - 1), 0)
                T.copy(k_cache[blk, 0:tile_pools, 0:head_dim], key_u8)
                T.copy(scale_cache[blk : blk + 1, 0:tile_pools], scales[j : j + 1, 0:tile_pools])
                if tr < 0 or tr >= num_page_rows or tile >= max_pages or entry < 0 or entry >= num_blocks:
                    T.tile.fill(mask_all[j : j + 1, 0:tile_pools], -T.infinity("float32"))

                # E4M3 bytes -> BF16 bits assembled in int16 lanes, 20 vector ops on
                # a whole 64-pool page (16 KB tiles); bit-identical to the int32 chain.
                # Normal (e4 >= 1): mag = (nos << 4) + 0x3C00.  Subnormal (nos < 8):
                # m3 * 2^-9 through fp32, staged in ``key_ub`` itself; the merge mask
                # is the arithmetic shift (nos - 8) >> 15.  The sign bit is peeled
                # off with shift/subtract pairs (no constant AND buffer), which is
                # what keeps the 64-pool decode inside the UB budget.
                T.tile.cast(dbyte_f, key_u8, "CAST_NONE", tile_elems)  # u8 -> f16 (value)
                T.tile.cast(dbyte, dbyte_f, "CAST_RINT", tile_elems)  # f16 -> i16 (value)
                T.tile.bitwise_rshift(dtmp, dbyte, E4M3_SIGN_BIT)  # raw sign bit: 0 / 1
                T.tile.bitwise_lshift(dtmp, dtmp, E4M3_SIGN_BIT)  # 0 / 0x80
                T.tile.sub(dnos, dbyte, dtmp)  # dnos = byte & 0x7F
                T.tile.bitwise_lshift(dtmp, dtmp, BF16_SIGN_SHIFT)  # bf16 sign bits: 0 / 0x8000
                T.tile.bitwise_lshift(dmag, dnos, E4M3_TO_BF16_SHIFT)
                T.tile.add(dmag, dmag, T.int16(BF16_EXP_BIAS_BITS))
                T.tile.bitwise_rshift(dman, dnos, 3)  # dnos // 8
                T.tile.bitwise_lshift(dman, dman, 3)
                T.tile.sub(dman, dnos, dman)  # mantissa m3 = dnos % 8
                T.tile.cast(dman_f, dman, "CAST_NONE", tile_elems)  # i16 -> f32 (value)
                T.tile.mul(dman_f, dman_f, E4M3_SUBNORMAL_SCALE)
                T.tile.cast(key_ub, dman_f, "CAST_RINT", tile_elems)  # f32 -> bf16 (staged)
                T.tile.add(dnos, dnos, T.int16(-E4M3_SUBNORMAL_CODE_LIMIT))
                T.tile.bitwise_rshift(dnos, dnos, 15)  # arithmetic: -1 on subnormals
                T.tile.sub(dman, key_ub_i16, dmag)  # dman is free after the fp32 cast
                T.tile.bitwise_and(dman, dman, dnos)
                T.tile.add(dmag, dmag, dman)
                T.tile.add(key_ub_i16, dtmp, dmag)  # sign bits + magnitude
                # ``key_ub`` is written through the int16 alias, which the auto sync
                # pass cannot tie to the bf16 buffer, so the V -> MTE3 hand-off for
                # the copy below is issued explicitly (id 0 of that pair is free).
                T.set_flag("v", "mte3", 0)
                T.wait_flag("v", "mte3", 0)
                T.copy(
                    key_ub,
                    workspace_keys[cid, j, vid * tile_pools : vid * tile_pools + tile_pools, 0:head_dim],
                )

            # 2. Cube: two pages per iteration, one GEMM per 128 query rows.
            T.copy(query[row, 0:num_heads, 0:head_dim], q_l1)
            for j in T.serial(aiv_pages):
                T.copy(workspace_keys[cid, j, 0:two_pages, 0:head_dim], key_l1)
                T.gemm_v0(key_l1, q_l1, scores_l0c, transpose_B=True, init=True)
                T.copy(scores_l0c, workspace_scores[cid, j, 0:two_pages, 0:num_heads])

            # 3. Vector: scale, ReLU gate, per-head weights, mask, write, one batch
            #    of whole pages at a time (one pass when aiv_pages <= POST_BATCH_PAGES).
            T.copy(weights[row, 0:num_heads], w_ub)
            for b in T.serial(batches):
                p_first = b * batch  # first page of this batch (this AIV's numbering)
                # 3a. This AIV's scores of every page in the batch: one copy per
                #     page, paired 1:1 with the Cube's writes by the auto sync.
                for kk in T.serial(batch):
                    j = p_first + kk
                    T.copy(
                        workspace_scores[cid, j, vid * tile_pools : vid * tile_pools + tile_pools, 0:num_heads],
                        scores[kk * tile_pools : kk * tile_pools + tile_pools, 0:num_heads],
                    )
                # The scales are read through a 1D alias below, which the auto sync
                # pass cannot tie to the 2D buffer written by the decode loop, so the
                # MTE2 -> V hand-off is issued explicitly.
                T.set_flag("mte2", "v", 0)
                T.wait_flag("mte2", "v", 0)
                if batches > 1:
                    for kk in T.serial(batch):
                        j = p_first + kk
                        T.copy(scales[j : j + 1, 0:tile_pools], scales_b[kk : kk + 1, 0:tile_pools])
                        T.copy(mask_all[j : j + 1, 0:tile_pools], mask_b[kk : kk + 1, 0:tile_pools])
                    T.tile.broadcast(coeff, scales_b1, axis=1)  # per-row constant (pool scale)
                else:
                    T.tile.broadcast(coeff, scales_flat, axis=1)  # per-row constant (pool scale)
                T.tile.mul(scores, scores, coeff)
                T.tile.relu(scores, scores)
                T.tile.broadcast(coeff, w_ub, axis=0)  # per-column constant (head weight)
                T.tile.mul(scores, scores, coeff)
                if batches > 1:  # noqa: SIM102 -- compile-time guard around a runtime condition
                    # The previous batch's logits copies read ``logits_v`` through its
                    # 2D alias (invisible to the auto sync pass); drain them before the
                    # reduce overwrites the buffer.
                    if b > 0:
                        T.wait_flag("mte3", "v", 0)
                T.reduce_sum(scores, logits_v, dim=-1)

                # 3b. Range mask: pools outside [st, en) or beyond max_num_pools
                # become -inf.  Fully covered batches skip this and only add the
                # page-invalid marks (all zeros when every page is valid).
                base = (tile0 + page0 + p_first) * tile_pools
                if base < st or base + rows > en or base + rows > max_num_pools:
                    # Whole pages: lane r covers pool base + r.
                    T.tile.createvecindex(idx, 0)
                    T.tile.add(idx, idx, T.int32(base))
                    T.tile.cast(idx_f, idx, "CAST_RINT", rows_pad)
                    T.tile.fill(rmask, 0.0)
                    T.tile.compare(m1, idx_f, T.float32(st), "GE")
                    T.tile.select(rmask, m1, rmask, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.compare(m1, idx_f, T.float32(T.min(en, max_num_pools)), "LT")
                    T.tile.select(rmask, m1, rmask, -T.infinity("float32"), "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.add(logits_v, logits_v, rmask)
                if batches > 1:
                    T.tile.add(logits_v, logits_v, mask_b1)
                else:
                    T.tile.add(logits_v, logits_v, mask_flat)
                # ``logits_v`` is read through its 2D alias by the copy below:
                # explicit V -> MTE3.  Each AIV writes its own contiguous pool range.
                T.set_flag("v", "mte3", 0)
                T.wait_flag("v", "mte3", 0)
                T.copy(logits_v2d, logits[row : row + 1, base : base + rows])
                if batches > 1:  # noqa: SIM102 -- compile-time guard around a runtime condition
                    # Hand-off to the next batch's reduce (see the wait above); not
                    # issued after the last batch so the flag stays balanced.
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


_CUBE_CORE_NUM: int | None = None


def _cube_core_num() -> int:
    """Physical AI Core count of the current device (fallback: 910B3 = 20)."""
    global _CUBE_CORE_NUM
    if _CUBE_CORE_NUM is None:
        try:
            import torch_npu

            _CUBE_CORE_NUM = int(torch_npu.npu.get_device_properties(0).cube_core_num)
        except Exception:
            _CUBE_CORE_NUM = 20
    return _CUBE_CORE_NUM


def _default_pages_per_block(num_rows: int, num_tiles: int) -> int:
    """Batch enough pages per block that the grid covers every AI Core."""
    blocks_per_row = max(1, _cube_core_num() // max(num_rows, 1))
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
    returned tensor is a view of the padded kernel output, so it is contiguous
    exactly when ``max_num_pools`` is a multiple of the 64-pool tile.
    ``pages_per_block`` batches consecutive 64-pool pages into one kernel block
    (default: enough pages to cover the device's AI Cores once per row).  The
    kernel gives each AIV whole pages, so an odd value is rounded up to the next
    even number.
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

    num_rows = query.shape[0]
    num_tiles = (max_num_pools + POOL_TILE - 1) // POOL_TILE
    if pages_per_block is None:
        pages_per_block = _default_pages_per_block(num_rows, num_tiles)
    if pages_per_block < 1 or pages_per_block > MAX_PAGES_PER_BLOCK:
        raise ValueError(f"pages_per_block must be in [1, {MAX_PAGES_PER_BLOCK}], got {pages_per_block}")
    # The kernel gives each AIV whole pages, so an odd value is rounded up to the
    # next even number (at least 2); pages beyond num_tiles are masked.
    pages_per_block = max(2, pages_per_block + (pages_per_block & 1))

    kernel = glm53_kpool_fp8_mqa_logits_kernel(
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
    for row in range(query.shape[0]):
        start = int(pool_starts[row])
        end = int(pool_ends[row])
        if start == end:
            continue
        logical = torch.arange(start, end, dtype=torch.long, device=query.device)
        blocks = pool_page_table[int(page_table_rows[row]), logical // page_size].long()
        offsets = logical % page_size
        # Index the uint8 view first (CPU advanced indexing has no FP8 kernel).
        keys = k_cache[blocks, offsets].view(torch.float8_e4m3fn).float()
        scales = scale_cache[blocks, offsets].float()
        per_head = torch.einsum("nd,hd->nh", keys, query[row].float())
        output[row, start:end] = (per_head.mul(scales[:, None]).clamp_min(0.0) * weights[row][None, :]).sum(dim=1)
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
