"""wy_fast_bwd: KDA chunked WY representation backward on Ascend 910B3.

Computes the five chunkwise gradients (dA, dk2, dv, dbeta, dg2) of the WY
representation, per chunk of size chunk_size and per head:

    dA    = -strict_tril(A_c^T @ S @ A_c^T),  S = strict_tril(dw @ K_bg^T + du @ V_b^T)
    dk2   = (A_c^T @ dw) * beta * 2^gk + dk
    dv    = (A_c^T @ du) * beta
    dbeta = rowsum((A_c^T @ dw) * k * 2^gk) + rowsum((A_c^T @ du) * v)
    dg2   = K_bg * (A_c^T @ dw) + dg

Developer mode, threads=1. Six single-gemm-group kernels (k1/k2/v1/v2/zda)
hand intermediate accumulators (dA_part, dbeta_flat, S_out) over GM.

Supported domain: all inputs/outputs float32; B >= 1, S divisible by
chunk_size in {32, 64}; DK/DV in {32, 64, 96, 128} (block sizes must give
exactly two Pipelined iterations); A last dim == chunk_size. Anything else
is rejected host-side.

Implementation notes:
- Every GEMM is one direct fp32 gemm_v0 call per K-slice (kL0Size=64,
  use_hf32=False); gemm operands have no fp16-style range restriction.
- Gemm operands are staged GM -> UB -> L1 (fp32 transit); a direct GM -> L1
  load into a cube-only workspace cannot be paired by the auto sync pass.
- V->C (UB->L1) exchanges happen only inside Pipelined loops; prologue
  exchanges are mis-versioned by the pipeline pass. zda is straight-line.
- The dbeta [B,S,H] scatter stages through a GM scratch with an explicit
  MTE3->MTE2 flag sync.
- Loop-carried reduce uses clear=True + T.tile.add accumulation.
- out_idx uses absolute indices (auto-injected GM workspace params append
  to the kernel signature and shift negative indices).
- Host wrappers keep no internal torch.npu.synchronize (the benchmark
  harness owns synchronization) and cache the strict-tril mask constant
  once per (device, chunk_size).
"""

import tilelang
import torch
from tilelang import language as T

# 2^g is computed as exp(g * ln2): exp2 has no Ascend backend mapping.
LN2 = 0.6931471805599453

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


def _pick_block_d(dim: int) -> int:
    """Return the block size that gives exactly two Pipelined iterations."""
    blk = dim // 2
    if dim % 2 == 0 and blk in (16, 32, 48, 64):
        return blk
    raise ValueError(
        f"DK/DV={dim} unsupported: the Ascend Pipelined body requires exactly"
        " 2 iterations, so DK/DV must be one of {32, 64, 96, 128}"
        " (16-multiples without a valid exact-2 block are rejected)"
        " (documented limitation)"
    )


def _grid_dims(B, S, H, chunk_size):
    nt = S // chunk_size
    return nt, nt * B * H


# ============================================================================
# bwd kernel 1: dA_part = sum(dw @ K_bg^T)  (single gemm group, GM handover)
# ============================================================================
@tilelang.jit(out_idx=[4], pass_configs=PASS_CONFIGS)
def wy_bwd_k1_kernel(B, S, H, DK, chunk_size=64, block_DK=64):
    """k-part gemm 1: dA_part = dw @ K_bg^T (single gemm group)."""
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)
    bDK = block_DK

    @T.prim_func
    def main(
        K: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "float32"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dw: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dA_part: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            beta_tile = T.alloc_shared([BS * H], "float32")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt = T.alloc_shared([BS], "float32")
            bt2d = T.alloc_shared([BS, bDK], "float32")
            k_ub = T.alloc_shared([BS, bDK], "float32")
            g_ub = T.alloc_shared([BS, bDK], "float32")
            gexp_ub = T.alloc_shared([BS, bDK], "float32")
            kbg_f32 = T.alloc_shared([BS, bDK], "float32")
            dw_f32 = T.alloc_shared([BS, bDK], "float32")
            dw_l1 = T.alloc_shared([BS, bDK], "float32")
            kbg_l1 = T.alloc_shared([BS, bDK], "float32")
            dAp_frag = T.alloc_fragment([BS, BS], "float32")

            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 4, H * 4)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt, beta_tile, off_u32, 0)

            for i_k in T.Pipelined(DK // bDK, num_stages=2):
                T.copy(
                    K[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    k_ub,
                )
                T.copy(
                    G[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    g_ub,
                )
                T.tile.mul(gexp_ub, g_ub, LN2)
                T.tile.exp(gexp_ub, gexp_ub)
                # row-scalar broadcast via Broadcast DMA + full-tile mul
                T.tile.broadcast(bt2d, bt, axis=1)
                T.tile.mul(kbg_f32, k_ub, bt2d)
                T.tile.mul(kbg_f32, kbg_f32, gexp_ub)

                # fp32 operands staged through UB: a direct GM->L1 copy into a
                # cube-only workspace cannot be paired by AutoInsertCrossCoreSync
                # ("cube has 1, vec has 0", ascend_combinecv.cc:380). dw rides
                # GM->UB->L1 (plain fp32 transit, no cast), kbg the UB->L1
                # exchange after the vector-side compute chain.
                T.copy(
                    dw[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    dw_f32,
                )
                T.copy(dw_f32, dw_l1)
                T.copy(kbg_f32, kbg_l1)

                # dA partial: dw @ K_bg^T (fp32 direct, L0C accum across slices)
                T.gemm_v0(
                    dw_l1,
                    kbg_l1,
                    dAp_frag,
                    transpose_B=True,
                    init=(i_k == 0),
                    kL0Size=64,
                    use_hf32=False,
                )

            T.copy(dAp_frag, dA_part[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd kernel 2: X = A_c^T @ dw -> dk2, dg2, dbeta_flat (single gemm group)
# ============================================================================
@tilelang.jit(out_idx=[7, 8, 9], pass_configs=PASS_CONFIGS)
def wy_bwd_k2_kernel(B, S, H, DK, chunk_size=64, block_DK=64):
    """k-part gemm 2: X = A_c^T @ dw -> dk2, dg2, dbeta partial."""
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)
    bDK = block_DK

    @T.prim_func
    def main(
        K: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "float32"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        dw: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dk: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dg: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dk2: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dg2: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dbeta_flat: T.Tensor((GRID, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            beta_tile = T.alloc_shared([BS * H], "float32")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt = T.alloc_shared([BS], "float32")
            bt2d = T.alloc_shared([BS, bDK], "float32")
            k_ub = T.alloc_shared([BS, bDK], "float32")
            g_ub = T.alloc_shared([BS, bDK], "float32")
            gexp_ub = T.alloc_shared([BS, bDK], "float32")
            kbg_f32 = T.alloc_shared([BS, bDK], "float32")
            a_f32 = T.alloc_shared([BS, BS], "float32")
            dw_f32 = T.alloc_shared([BS, bDK], "float32")
            x_ub = T.alloc_shared([BS, bDK], "float32")
            dk_old_ub = T.alloc_shared([BS, bDK], "float32")
            dg_old_ub = T.alloc_shared([BS, bDK], "float32")
            dk2_ub = T.alloc_shared([BS, bDK], "float32")
            dg2_ub = T.alloc_shared([BS, bDK], "float32")
            r_tmpk = T.alloc_shared([BS, bDK], "float32")
            r_part = T.alloc_shared([BS], "float32")
            acc = T.alloc_shared([BS], "float32")
            a_l1 = T.alloc_shared([BS, BS], "float32")
            dw_l1 = T.alloc_shared([BS, bDK], "float32")
            x_frag = T.alloc_fragment([BS, bDK], "float32")

            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 4, H * 4)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt, beta_tile, off_u32, 0)
            T.tile.fill(acc, 0.0)

            for i_k in T.Pipelined(DK // bDK, num_stages=2):
                T.copy(
                    K[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    k_ub,
                )
                T.copy(
                    G[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    g_ub,
                )
                T.tile.mul(gexp_ub, g_ub, LN2)
                T.tile.exp(gexp_ub, gexp_ub)
                # row-scalar broadcast via Broadcast DMA + full-tile mul
                T.tile.broadcast(bt2d, bt, axis=1)
                T.tile.mul(kbg_f32, k_ub, bt2d)
                T.tile.mul(kbg_f32, kbg_f32, gexp_ub)

                # fp32 operands staged through UB (GM->UB->L1, plain fp32 transit;
                # direct GM->L1 cannot be sync-paired by the combine-CV pass).
                # The A re-load per slice is overlapped by the Pipelined
                # software pipeline.
                T.copy(A[bb, s0 : s0 + BS, bh, :], a_f32)
                T.copy(a_f32, a_l1)
                T.copy(
                    dw[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    dw_f32,
                )
                T.copy(dw_f32, dw_l1)

                # X = A_c^T @ dw (fp32 direct)
                T.gemm_v0(
                    a_l1,
                    dw_l1,
                    x_frag,
                    transpose_A=True,
                    init=True,
                    kL0Size=64,
                    use_hf32=False,
                )
                T.copy(x_frag, x_ub)

                # dk2 = X * beta * 2^g + dk
                # (CSE of Xg=X*2^g shared with the dbeta partial extends
                # r_tmpk's lifetime across dk2_ub -> UB overflow at DK=128;
                # k2 is at the memory-planning edge, keep the 2-mul form)
                T.copy(
                    dk[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    dk_old_ub,
                )
                T.tile.mul(dk2_ub, x_ub, gexp_ub)
                T.tile.mul(dk2_ub, dk2_ub, bt2d)
                T.tile.add(dk2_ub, dk2_ub, dk_old_ub)
                T.copy(
                    dk2_ub,
                    dk2[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                )

                # dbeta partial: rowsum(X * k * 2^g)
                T.tile.mul(r_tmpk, x_ub, k_ub)
                T.tile.mul(r_tmpk, r_tmpk, gexp_ub)
                T.reduce_sum(r_tmpk, r_part, dim=1, clear=True)
                T.tile.add(acc, acc, r_part)

                # dg2 = K_bg * X + dg
                T.copy(
                    dg[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    dg_old_ub,
                )
                T.tile.mul(dg2_ub, kbg_f32, x_ub)
                T.tile.add(dg2_ub, dg2_ub, dg_old_ub)
                T.copy(
                    dg2_ub,
                    dg2[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                )

            T.copy(acc, dbeta_flat[cid, 0:BS])

    return main


# ============================================================================
# bwd kernel 3: S = strict_tril(dA_part + sum(du @ V_b^T))  (v-part gemm 1)
# ============================================================================
@tilelang.jit(out_idx=[5], pass_configs=PASS_CONFIGS)
def wy_bwd_v1_kernel(B, S, H, DV, chunk_size=64, block_DV=64):
    """v-part gemm 1: S = strict_tril(dA_part + du @ V_b^T)."""
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)
    bDV = block_DV

    @T.prim_func
    def main(
        V: T.Tensor((B, S, H, DV), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "float32"),  # type: ignore
        du: T.Tensor((B, S, H, DV), "float32"),  # type: ignore
        Msk: T.Tensor((BS, BS), "float32"),  # type: ignore
        dA_part: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        S_out: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            beta_tile = T.alloc_shared([BS * H], "float32")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt = T.alloc_shared([BS], "float32")
            bt2d = T.alloc_shared([BS, bDV], "float32")
            msk_ub = T.alloc_shared([BS, BS], "float32")
            v_ub = T.alloc_shared([BS, bDV], "float32")
            vb_f32 = T.alloc_shared([BS, bDV], "float32")
            du_f32 = T.alloc_shared([BS, bDV], "float32")
            du_l1 = T.alloc_shared([BS, bDV], "float32")
            vb_l1 = T.alloc_shared([BS, bDV], "float32")
            dAv_frag = T.alloc_fragment([BS, BS], "float32")
            dAv_ub = T.alloc_shared([BS, BS], "float32")
            dA_sum_ub = T.alloc_shared([BS, BS], "float32")

            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 4, H * 4)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt, beta_tile, off_u32, 0)
            T.copy(Msk[0:BS, 0:BS], msk_ub)

            for i_v in T.Pipelined(DV // bDV, num_stages=2):
                T.copy(
                    V[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    v_ub,
                )
                # row-scalar broadcast via Broadcast DMA + full-tile mul
                T.tile.broadcast(bt2d, bt, axis=1)
                T.tile.mul(vb_f32, v_ub, bt2d)

                # fp32 operands staged through UB: du rides GM->UB->L1 (plain
                # fp32 transit), vb the UB->L1 exchange after the vector-side
                # beta broadcast (direct GM->L1 cannot be sync-paired).
                T.copy(
                    du[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    du_f32,
                )
                T.copy(du_f32, du_l1)
                T.copy(vb_f32, vb_l1)

                # dA partial: du @ V_b^T (fp32 direct, L0C accum across slices)
                T.gemm_v0(
                    du_l1,
                    vb_l1,
                    dAv_frag,
                    transpose_B=True,
                    init=(i_v == 0),
                    kL0Size=64,
                    use_hf32=False,
                )

            # ---- S = strict_tril(dA_part + du @ V_b^T) (pure-vector epilogue) ----
            T.copy(dA_part[bb, s0 : s0 + BS, bh, :], dA_sum_ub)
            T.copy(dAv_frag, dAv_ub)
            T.tile.add(dA_sum_ub, dA_sum_ub, dAv_ub)
            T.tile.mul(dA_sum_ub, dA_sum_ub, msk_ub)
            T.copy(dA_sum_ub, S_out[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd kernel 4: Y = A_c^T @ du -> dv, dbeta  (v-part gemm 2 + scatter)
# ============================================================================
@tilelang.jit(out_idx=[5, 6], pass_configs=PASS_CONFIGS)
def wy_bwd_v2_kernel(B, S, H, DV, chunk_size=64, block_DV=64):
    """v-part gemm 2: Y = A_c^T @ du -> dv, dbeta.

    dbeta scatter stages through the GM scratch dbeta_flat with an explicit
    MTE3->MTE2 flag sync. The staging read uses the plain 2D param
    (dbeta_flat[cid, 0:BS]) into a 1D [BS] buffer instead of an aliased
    [GRID,BS,1] view + [BS,1] buffer: the latter pairing mis-lowers the
    final column write for H=1 (4B element stride) into 32B-block
    replication (each value copied to 8 consecutive rows; empirically
    verified on 910B3). The 1D chain is correct for H in {1,2,4,8,...}.
    """
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)
    bDV = block_DV

    @T.prim_func
    def main(
        V: T.Tensor((B, S, H, DV), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        du: T.Tensor((B, S, H, DV), "float32"),  # type: ignore
        dbeta_flat: T.Tensor((GRID, BS), "float32"),  # type: ignore
        dv: T.Tensor((B, S, H, DV), "float32"),  # type: ignore
        dbeta: T.Tensor((B, S, H), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            beta_tile = T.alloc_shared([BS * H], "float32")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt = T.alloc_shared([BS], "float32")
            bt2d = T.alloc_shared([BS, bDV], "float32")
            v_ub = T.alloc_shared([BS, bDV], "float32")
            a_f32 = T.alloc_shared([BS, BS], "float32")
            du_f32 = T.alloc_shared([BS, bDV], "float32")
            a_l1 = T.alloc_shared([BS, BS], "float32")
            du_l1 = T.alloc_shared([BS, bDV], "float32")
            y_ub = T.alloc_shared([BS, bDV], "float32")
            dv_ub = T.alloc_shared([BS, bDV], "float32")
            r_tmpv = T.alloc_shared([BS, bDV], "float32")
            r_part = T.alloc_shared([BS], "float32")
            acc = T.alloc_shared([BS], "float32")
            y_frag = T.alloc_fragment([BS, bDV], "float32")
            dbeta2 = T.alloc_shared([BS], "float32")

            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 4, H * 4)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt, beta_tile, off_u32, 0)
            # resume the dbeta accumulator from the k2-kernel
            T.copy(dbeta_flat[cid, 0:BS], acc)

            for i_v in T.Pipelined(DV // bDV, num_stages=2):
                T.copy(
                    V[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    v_ub,
                )
                # fp32 operands staged through UB (GM->UB->L1, plain fp32 transit);
                # the A re-load per slice is overlapped by the Pipelined
                # software pipeline.
                T.copy(A[bb, s0 : s0 + BS, bh, :], a_f32)
                T.copy(a_f32, a_l1)
                T.copy(
                    du[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    du_f32,
                )
                T.copy(du_f32, du_l1)

                # Y = A_c^T @ du (fp32 direct)
                T.gemm_v0(
                    a_l1,
                    du_l1,
                    y_frag,
                    transpose_A=True,
                    init=True,
                    kL0Size=64,
                    use_hf32=False,
                )
                T.copy(y_frag, y_ub)

                # dv = Y * beta (row-scalar broadcast, full-tile mul)
                T.tile.broadcast(bt2d, bt, axis=1)
                T.tile.mul(dv_ub, y_ub, bt2d)
                T.copy(
                    dv_ub,
                    dv[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                )

                # dbeta partial: rowsum(Y * v)
                T.tile.mul(r_tmpv, y_ub, v_ub)
                T.reduce_sum(r_tmpv, r_part, dim=1, clear=True)
                T.tile.add(acc, acc, r_part)

            # ---- dbeta scatter via GM scratch staging + explicit flag sync
            # (the compiler neither tracks aliased view params nor keeps
            # computed-source scatters correct; see kernel docstring for
            # why the staging read uses the plain 2D param / 1D buffer).
            T.copy(acc, dbeta_flat[cid, 0:BS])
            T.set_flag("MTE3", "MTE2", 0)
            T.wait_flag("MTE3", "MTE2", 0)
            T.copy(dbeta_flat[cid, 0:BS], dbeta2)
            T.copy(dbeta2, dbeta[bb, s0 : s0 + BS, bh])

    return main


# ============================================================================
# bwd kernel 5+6 merged: Z = S @ A_c^T ; dA = -strict_tril(A_c^T @ Z)
# Two gemm groups in one straight-line kernel (no Pipelined loop).
# Z stays on-chip between the groups, avoiding a GM round trip.
# ============================================================================
@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS)
def wy_bwd_zda_kernel(B, S, H, chunk_size=64):
    """Merged z+da: Z = S @ A_c^T then dA = -strict_tril(A_c^T @ Z).

    The negation is applied on the Z handover (Z -> -Z, exact fp32 sign
    flip) so the transit buffer keeps a real vector consumer (a pure
    L0C->UB->L1 transit hop is eliminated by the workspace-reduction pass
    and breaks the combine-CV sync pairing). Semantically equivalent:
    dA = -tril & (A^T @ Z) == tril & (A^T @ (-Z)).
    """
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)

    @T.prim_func
    def main(
        S_in: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Msk: T.Tensor((BS, BS), "float32"),  # type: ignore
        dA: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            a_f32 = T.alloc_shared([BS, BS], "float32")
            s_f32 = T.alloc_shared([BS, BS], "float32")
            a_l1 = T.alloc_shared([BS, BS], "float32")
            s_l1 = T.alloc_shared([BS, BS], "float32")
            z_frag = T.alloc_fragment([BS, BS], "float32")
            z_ub = T.alloc_shared([BS, BS], "float32")
            z_l1 = T.alloc_shared([BS, BS], "float32")
            t2_frag = T.alloc_fragment([BS, BS], "float32")
            t2_ub = T.alloc_shared([BS, BS], "float32")
            msk_ub = T.alloc_shared([BS, BS], "float32")

            # fp32 operands staged through UB (GM->UB->L1, plain fp32 transit)
            T.copy(A[bb, s0 : s0 + BS, bh, :], a_f32)
            T.copy(a_f32, a_l1)
            T.copy(S_in[bb, s0 : s0 + BS, bh, :], s_f32)
            T.copy(s_f32, s_l1)

            # gemm group 1: Z = S @ A_c^T (fp32 direct)
            T.gemm_v0(
                s_l1,
                a_l1,
                z_frag,
                transpose_B=True,
                init=True,
                kL0Size=64,
                use_hf32=False,
            )
            T.copy(z_frag, z_ub)

            # Z handover (L0C -> UB -> L1), straight-line. The negation is a
            # real vector op (keeps the transit hop alive for sync pairing)
            # and replaces the epilogue -1.0 mul: -(A^T @ Z) == A^T @ (-Z).
            T.tile.mul(z_ub, z_ub, -1.0)
            T.copy(z_ub, z_l1)

            # gemm group 2: dA = A_c^T @ (-Z) (fp32 direct), then tril mask
            T.gemm_v0(
                a_l1,
                z_l1,
                t2_frag,
                transpose_A=True,
                init=True,
                kL0Size=64,
                use_hf32=False,
            )
            T.copy(t2_frag, t2_ub)
            T.copy(Msk[0:BS, 0:BS], msk_ub)
            T.tile.mul(t2_ub, t2_ub, msk_ub)
            T.copy(t2_ub, dA[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# Host wrapper. Only zero-copy metadata views + output allocation here.
# ============================================================================
def _validate_inputs(k, v, beta, gk, A, dw, du, dk, dg, chunk_size):
    """Validate the full host-side input contract and reject anything outside
    the supported domain with a per-input error message."""
    tensors = {
        "k": k,
        "v": v,
        "beta": beta,
        "gk": gk,
        "A": A,
        "dw": dw,
        "du": du,
        "dk": dk,
        "dg": dg,
    }
    for name, t in tensors.items():
        exp_ndim = 3 if name == "beta" else 4
        if t.ndim != exp_ndim:
            raise ValueError(f"{name}: expected a {exp_ndim}-dim tensor, got {t.ndim}-dim ({tuple(t.shape)})")
        if t.dtype != torch.float32:
            raise ValueError(f"{name}: expected float32, got {t.dtype}")
    dev = k.device
    if dev.type != "npu":
        raise ValueError(f"k: expected an NPU device, got device {dev}; CPU tensors are not supported")
    for name, t in tensors.items():
        if t.device != dev:
            raise ValueError(f"{name}: expected device {dev}, got {t.device}")
        if not t.is_contiguous():
            raise ValueError(f"{name}: must be contiguous, got strides {t.stride()}")
    B, S, H = k.shape[:3]
    if B < 1:
        raise ValueError(f"B must be >= 1, got {B}")
    if S < 1:
        raise ValueError(f"S must be >= 1, got {S}")
    if H < 1:
        raise ValueError(f"H must be >= 1, got {H}")
    for name, t in (("v", v), ("beta", beta), ("A", A), ("du", du)):
        if tuple(t.shape[:3]) != (B, S, H):
            raise ValueError(f"{name}: expected leading dims (B,S,H)=({B},{S},{H}), got {tuple(t.shape)}")
    DK = k.shape[-1]
    DV = v.shape[-1]
    for name, t in (("gk", gk), ("dw", dw), ("dk", dk), ("dg", dg)):
        if tuple(t.shape) != (B, S, H, DK):
            raise ValueError(f"{name}: expected shape (B,S,H,DK)=({B},{S},{H},{DK}), got {tuple(t.shape)}")
    if tuple(du.shape) != (B, S, H, DV):
        raise ValueError(f"du: expected shape (B,S,H,DV)=({B},{S},{H},{DV}), got {tuple(du.shape)}")
    if chunk_size not in (32, 64):
        raise ValueError(f"chunk_size must be one of {{32, 64}}, got {chunk_size}")
    if chunk_size > S or S % chunk_size != 0:
        raise ValueError(f"S ({S}) must be >= chunk_size ({chunk_size}) and divisible by it")
    if A.shape[-1] != chunk_size:
        raise ValueError(f"A last dim ({A.shape[-1]}) must equal chunk_size ({chunk_size})")
    for dim, name in ((DK, "DK"), (DV, "DV")):
        if dim % 2 != 0 or dim // 2 not in (16, 32, 48, 64):
            raise ValueError(
                f"{name}={dim} unsupported: the Ascend Pipelined body requires exactly"
                " 2 iterations, so DK/DV must be one of {32, 64, 96, 128}"
            )


_MSK_CACHE = {}


def _get_msk(device, chunk_size):
    """Return the cached strict-tril constant for (device, chunk_size)."""
    key = (str(device), chunk_size)
    if key not in _MSK_CACHE:
        _MSK_CACHE[key] = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.float32), -1).to(device)
    return _MSK_CACHE[key]


def wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64):
    """Run the five-kernel backward chain and return the five gradients."""
    _validate_inputs(k, v, beta, gk, A, dw, du, dk, dg, chunk_size)
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    device = k.device
    # strict lower-triangular mask constant (cached; one-shot construction)
    msk = _get_msk(device, chunk_size)
    beta_flat = beta.view(B, S * H)

    # six single-gemm-group kernels (multi-gemm-group loops corrupt the L0
    # staging on this toolchain)
    k1 = wy_bwd_k1_kernel(B, S, H, DK, chunk_size, _pick_block_d(DK))
    dA_part = k1(k, beta_flat, gk, dw)
    k2 = wy_bwd_k2_kernel(B, S, H, DK, chunk_size, _pick_block_d(DK))
    dk2, dg2, dbeta_flat = k2(k, beta_flat, gk, A, dw, dk, dg)
    v1 = wy_bwd_v1_kernel(B, S, H, DV, chunk_size, _pick_block_d(DV))
    s_out = v1(v, beta_flat, du, msk, dA_part)
    v2 = wy_bwd_v2_kernel(B, S, H, DV, chunk_size, _pick_block_d(DV))
    dv, dbeta = v2(v, beta_flat, A, du, dbeta_flat)
    zda = wy_bwd_zda_kernel(B, S, H, chunk_size)
    dA = zda(s_out, A, msk)
    # no internal synchronize: the benchmark harness owns synchronization
    # (an internal sync would expose host-side dispatch latency inside the
    # device-side measurement)
    return dA, dk2, dv, dbeta, dg2


__all__ = [
    "wy_fast_bwd",
    "wy_bwd_k1_kernel",
    "wy_bwd_k2_kernel",
    "wy_bwd_v1_kernel",
    "wy_bwd_v2_kernel",
    "wy_bwd_zda_kernel",
    "PASS_CONFIGS",
]
