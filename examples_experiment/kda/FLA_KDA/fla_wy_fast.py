"""fla_wy_fast: KDA chunked WY representation on Ascend.

Forward:
    u  = A_c @ (beta * v)
    w  = A_c @ (beta * k * 2**g)
    kg = k * 2**(g[n, :] - g)

Backward:
    S     = strict_tril(dW @ K_bg.T + dU @ V_b.T)
    Z     = S @ A_c.T
    dA    = -strict_tril(A_c.T @ Z)
    dk2   = (A_c.T @ dW) * beta * 2**g + dk
    dv    = (A_c.T @ dU) * beta
    dbeta = rowsum((A_c.T @ dW) * k * 2**g)
            + rowsum((A_c.T @ dU) * v)
    dg2   = K_bg * (A_c.T @ dW) + dg

Implementation:
    2 Forward kernels and 5 Backward kernels.
    Backward K1 fuses the two GEMM terms of S.
    K2 retains FP16 hi/lo GEMM; K3-K5 use native FP32 GEMM.

Constraints:
    chunk_size = 64, S must be divisible by 64.
    DK and DV must belong to {32, 64, 96, 128}.
    FP32 GEMMs use validated transposed forms only.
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
    """GEMM block size forcing exactly 2 Pipelined iterations.

    Valid when dim // 2 is a 16-multiple in [16, 64], i.e. dim in
    {32, 64, 96, 128}; other 16-multiples are rejected.
    """
    blk = dim // 2
    if dim % 2 == 0 and blk in (16, 32, 48, 64):
        return blk
    raise ValueError(
        f"DK/DV={dim} unsupported: the Ascend Pipelined body requires exactly"
        " 2 iterations, so DK/DV must be one of {{32, 64, 96, 128}}"
        " (16-multiples without a valid exact-2 block are rejected)"
        " (documented limitation)"
    )


def _grid_dims(B, S, H, chunk_size):
    nt = S // chunk_size
    return nt, nt * B * H


# ============================================================================
# fwd kernel 1: u = A_c @ (beta * v)
# ============================================================================
@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS)
def fla_wy_fwd_u_kernel(B, S, H, DV, chunk_size=64, block_DV=64):
    BS = chunk_size
    _, GRID = _grid_dims(B, S, H, BS)
    bDV = block_DV

    @T.prim_func
    def main(
        V: T.Tensor((B, S, H, DV), "bfloat16"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "bfloat16"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "bfloat16"),  # type: ignore
        U: T.Tensor((B, S, H, DV), "bfloat16"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % (S // BS)
            bbh = cid // (S // BS)
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            a_bf = T.alloc_shared([BS, BS], "bfloat16")
            a_ub = T.alloc_shared([BS, BS], "float32")
            A_l1 = T.alloc_shared([BS, BS], "float32")
            beta_tile = T.alloc_shared([BS * H], "bfloat16")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt_bf = T.alloc_shared([BS], "bfloat16")
            bt = T.alloc_shared([BS], "float32")
            bt2d = T.alloc_shared([BS, bDV], "float32")
            v_half = T.alloc_shared([BS, bDV], "bfloat16")
            v_ub = T.alloc_shared([BS, bDV], "float32")
            vb_l1 = T.alloc_shared([BS, bDV], "float32")
            u_frag = T.alloc_fragment([BS, bDV], "float32")
            u_ub = T.alloc_shared([BS, bDV], "float32")
            u_half = T.alloc_shared([BS, bDV], "bfloat16")

            T.copy(A[bb, s0 : s0 + BS, bh, :], a_bf)
            T.copy(a_bf, a_ub)
            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 2, H * 2)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt_bf, beta_tile, off_u32, 0)
            T.copy(bt_bf, bt)

            for i_v in T.Pipelined(DV // bDV, num_stages=2):
                T.copy(a_ub, A_l1)
                T.copy(
                    V[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    v_half,
                )
                T.copy(v_half, v_ub)
                T.tile.broadcast(bt2d, bt, axis=1)
                T.tile.mul(v_ub, v_ub, bt2d)
                T.copy(v_ub, vb_l1)
                T.gemm_v0(A_l1, vb_l1, u_frag, init=True)
                T.copy(u_frag, u_ub)
                T.copy(u_ub, u_half)
                T.copy(
                    u_half,
                    U[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                )

    return main


# ============================================================================
# fwd kernel 2: w = A_c @ (beta * k * 2^g), kg = k * 2^(g_n - g)
# ============================================================================
@tilelang.jit(out_idx=[4, 5], pass_configs=PASS_CONFIGS)
def fla_wy_fwd_wkg_kernel(B, S, H, DK, chunk_size=64, block_DK=64):
    BS = chunk_size
    _, GRID = _grid_dims(B, S, H, BS)
    bDK = block_DK

    @T.prim_func
    def main(
        K: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "bfloat16"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "bfloat16"),  # type: ignore
        W: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        KG: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % (S // BS)
            bbh = cid // (S // BS)
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            a_bf = T.alloc_shared([BS, BS], "bfloat16")
            a_ub = T.alloc_shared([BS, BS], "float32")
            A_l1 = T.alloc_shared([BS, BS], "float32")
            beta_tile = T.alloc_shared([BS * H], "bfloat16")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt_bf = T.alloc_shared([BS], "bfloat16")
            bt = T.alloc_shared([BS], "float32")
            bt2d = T.alloc_shared([BS, bDK], "float32")
            k_half = T.alloc_shared([BS, bDK], "bfloat16")
            k_ub = T.alloc_shared([BS, bDK], "float32")
            g_ub = T.alloc_shared([BS, bDK], "float32")
            gL_ub = T.alloc_shared([BS, bDK], "float32")
            gexp_ub = T.alloc_shared([BS, bDK], "float32")
            kbg_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_l1 = T.alloc_shared([BS, bDK], "float32")
            w_frag = T.alloc_fragment([BS, bDK], "float32")
            w_ub = T.alloc_shared([BS, bDK], "float32")
            w_half = T.alloc_shared([BS, bDK], "bfloat16")
            gn_ub = T.alloc_shared([bDK], "float32")
            gn2d_ub = T.alloc_shared([BS, bDK], "float32")
            kg_ub = T.alloc_shared([BS, bDK], "float32")
            kg_half = T.alloc_shared([BS, bDK], "bfloat16")

            T.copy(A[bb, s0 : s0 + BS, bh, :], a_bf)
            T.copy(a_bf, a_ub)
            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 2, H * 2)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt_bf, beta_tile, off_u32, 0)
            T.copy(bt_bf, bt)

            for i_k in T.Pipelined(DK // bDK, num_stages=2):
                T.copy(a_ub, A_l1)
                T.copy(
                    K[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    k_half,
                )
                T.copy(k_half, k_ub)
                T.copy(
                    G[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    g_ub,
                )
                T.tile.mul(gL_ub, g_ub, LN2)
                T.tile.exp(gexp_ub, gL_ub)
                # row-scalar broadcast via Broadcast DMA + full-tile mul
                T.tile.broadcast(bt2d, bt, axis=1)
                T.tile.mul(kbg_f32, k_ub, bt2d)
                T.tile.mul(kbg_f32, kbg_f32, gexp_ub)
                T.copy(kbg_f32, kbg_l1)
                T.gemm_v0(A_l1, kbg_l1, w_frag, init=True)
                T.copy(w_frag, w_ub)
                T.copy(w_ub, w_half)
                T.copy(
                    w_half,
                    W[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                )
                # kg = k * 2^(g_n - g): column broadcast, full-tile 2D chain.
                T.copy(
                    G[bb, s0 + BS - 1, bh, i_k * bDK : (i_k + 1) * bDK],
                    gn_ub,
                )
                T.tile.mul(gn_ub, gn_ub, LN2)
                T.tile.broadcast(gn2d_ub, gn_ub, axis=0)
                T.tile.sub(gn2d_ub, gn2d_ub, gL_ub)
                T.tile.exp(gn2d_ub, gn2d_ub)
                T.tile.mul(kg_ub, k_ub, gn2d_ub)
                T.copy(kg_ub, kg_half)
                T.copy(
                    kg_half,
                    KG[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                )

    return main


# ============================================================================
# bwd K1: S = strict_tril(dW @ K_bg^T + dU @ V_b^T), both GEMM terms
# fused in one Pipelined body accumulating into the same L0C fragment.
# ============================================================================
@tilelang.jit(out_idx=[7], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_s_fused_kernel(B, S, H, DK, DV, chunk_size=64, block_DK=64, block_DV=64):
    """bwd K1, fused: S = strict_tril(dW @ K_bg^T + dU @ V_b^T).

    Both GEMM terms share one Pipelined body: each iteration runs the
    K-side GEMM then the V-side GEMM, both accumulating into the same
    s_frag (init on the first block, init=False afterwards). The K/V
    sides use independent block sizes bDK / bDV.
    """
    BS = chunk_size
    nchunk = S // BS
    GRID = nchunk * B * H
    bDK = block_DK
    bDV = block_DV
    nDK = DK // bDK
    nDV = DV // bDV
    nIter = nDK if nDK >= nDV else nDV

    @T.prim_func
    def main(
        K: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        V: T.Tensor((B, S, H, DV), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "float32"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dw: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        du: T.Tensor((B, S, H, DV), "float32"),  # type: ignore
        Msk: T.Tensor((BS, BS), "float32"),  # type: ignore
        S_out: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nchunk
            bbh = cid // nchunk
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            beta_tile = T.alloc_shared([BS * H], "float32")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt = T.alloc_shared([BS], "float32")
            bt2d_k = T.alloc_shared([BS, bDK], "float32")
            bt2d_v = T.alloc_shared([BS, bDV], "float32")
            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 4, H * 4)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt, beta_tile, off_u32, 0)

            k_ub = T.alloc_shared([BS, bDK], "float32")
            g_ub = T.alloc_shared([BS, bDK], "float32")
            gexp_ub = T.alloc_shared([BS, bDK], "float32")
            kbg_f32 = T.alloc_shared([BS, bDK], "float32")
            dw_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_l1 = T.alloc_shared([BS, bDK], "float32")
            dw_l1 = T.alloc_shared([BS, bDK], "float32")
            v_ub = T.alloc_shared([BS, bDV], "float32")
            vb_f32 = T.alloc_shared([BS, bDV], "float32")
            du_f32 = T.alloc_shared([BS, bDV], "float32")
            vb_l1 = T.alloc_shared([BS, bDV], "float32")
            du_l1 = T.alloc_shared([BS, bDV], "float32")
            s_frag = T.alloc_fragment([BS, BS], "float32")

            # Straight-line body: a Pipelined loop with branches around
            # gemm calls is rejected by the compiler.
            for i in T.Pipelined(nIter, num_stages=2):
                T.copy(K[bb, s0 : s0 + BS, bh, i * bDK : (i + 1) * bDK], k_ub)
                T.copy(G[bb, s0 : s0 + BS, bh, i * bDK : (i + 1) * bDK], g_ub)
                T.tile.mul(gexp_ub, g_ub, LN2)
                T.tile.exp(gexp_ub, gexp_ub)
                T.tile.broadcast(bt2d_k, bt, axis=1)
                T.tile.mul(kbg_f32, k_ub, bt2d_k)
                T.tile.mul(kbg_f32, kbg_f32, gexp_ub)
                T.copy(V[bb, s0 : s0 + BS, bh, i * bDV : (i + 1) * bDV], v_ub)
                T.tile.broadcast(bt2d_v, bt, axis=1)
                T.tile.mul(vb_f32, v_ub, bt2d_v)
                T.copy(dw[bb, s0 : s0 + BS, bh, i * bDK : (i + 1) * bDK], dw_f32)
                T.copy(du[bb, s0 : s0 + BS, bh, i * bDV : (i + 1) * bDV], du_f32)
                T.copy(dw_f32, dw_l1)
                T.copy(kbg_f32, kbg_l1)
                T.copy(du_f32, du_l1)
                T.copy(vb_f32, vb_l1)
                T.gemm_v0(dw_l1, kbg_l1, s_frag, transpose_B=True, init=(i == 0))
                T.gemm_v0(du_l1, vb_l1, s_frag, transpose_B=True, init=False)

            s_ub = T.alloc_shared([BS, BS], "float32")
            msk_ub = T.alloc_shared([BS, BS], "float32")
            T.copy(s_frag, s_ub)
            T.copy(Msk[0:BS, 0:BS], msk_ub)
            T.tile.mul(s_ub, s_ub, msk_ub)
            T.copy(s_ub, S_out[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd k1 (legacy): dA_part = dw @ K_bg^T, consumed by the legacy v1 kernel.
# ============================================================================
@tilelang.jit(out_idx=[4], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_k1_kernel(B, S, H, DK, chunk_size=64, block_DK=64):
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
            dw_hi_f32 = T.alloc_shared([BS, bDK], "float32")
            dw_lo_f32 = T.alloc_shared([BS, bDK], "float32")
            dw_hi_ub = T.alloc_shared([BS, bDK], "float16")
            dw_lo_ub = T.alloc_shared([BS, bDK], "float16")
            kbg_hi_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_lo_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_hi_ub = T.alloc_shared([BS, bDK], "float16")
            kbg_lo_ub = T.alloc_shared([BS, bDK], "float16")
            dw_hi_l1 = T.alloc_shared([BS, bDK], "float16")
            dw_lo_l1 = T.alloc_shared([BS, bDK], "float16")
            kbg_hi_l1 = T.alloc_shared([BS, bDK], "float16")
            kbg_lo_l1 = T.alloc_shared([BS, bDK], "float16")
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

                T.copy(
                    dw[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    dw_f32,
                )
                T.copy(dw_f32, dw_hi_ub)
                T.copy(dw_hi_ub, dw_hi_f32)
                T.tile.sub(dw_lo_f32, dw_f32, dw_hi_f32)
                T.copy(dw_lo_f32, dw_lo_ub)
                T.copy(dw_hi_ub, dw_hi_l1)
                T.copy(dw_lo_ub, dw_lo_l1)

                T.copy(kbg_f32, kbg_hi_ub)
                T.copy(kbg_hi_ub, kbg_hi_f32)
                T.tile.sub(kbg_lo_f32, kbg_f32, kbg_hi_f32)
                T.copy(kbg_lo_f32, kbg_lo_ub)
                T.copy(kbg_hi_ub, kbg_hi_l1)
                T.copy(kbg_lo_ub, kbg_lo_l1)

                # dA partial: dw @ K_bg^T (L0C accum across slices)
                T.gemm_v0(
                    dw_hi_l1,
                    kbg_hi_l1,
                    dAp_frag,
                    transpose_B=True,
                    init=(i_k == 0),
                )
                T.gemm_v0(dw_hi_l1, kbg_lo_l1, dAp_frag, transpose_B=True, init=False)
                T.gemm_v0(dw_lo_l1, kbg_hi_l1, dAp_frag, transpose_B=True, init=False)

            T.copy(dAp_frag, dA_part[bb, s0 : s0 + BS, bh, :])

    return main


@tilelang.jit(out_idx=[7, 8, 9], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_k2_kernel(B, S, H, DK, chunk_size=64, block_DK=64):
    """K2: X = A_c^T @ dw -> dk2 / dg2 / dbeta partial.

    Uses the fp16 hi/lo GEMM decomposition: the fp32 variant does not
    fit the 192KB UB budget for this kernel. Operands outside the fp16
    range (|x| > 65504) lose accuracy.
    """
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
            a_hi_f32 = T.alloc_shared([BS, BS], "float32")
            a_lo_f32 = T.alloc_shared([BS, BS], "float32")
            a_hi_ub = T.alloc_shared([BS, BS], "float16")
            a_lo_ub = T.alloc_shared([BS, BS], "float16")
            dw_hi_f32 = T.alloc_shared([BS, bDK], "float32")
            dw_lo_f32 = T.alloc_shared([BS, bDK], "float32")
            dw_hi_ub = T.alloc_shared([BS, bDK], "float16")
            dw_lo_ub = T.alloc_shared([BS, bDK], "float16")
            a_hi_l1 = T.alloc_shared([BS, BS], "float16")
            a_lo_l1 = T.alloc_shared([BS, BS], "float16")
            dw_hi_l1 = T.alloc_shared([BS, bDK], "float16")
            dw_lo_l1 = T.alloc_shared([BS, bDK], "float16")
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

                # The A hi/lo split stays inside the loop: hoisting it
                # extends buffer lifetimes and overflows the UB budget at
                # DK=128.
                T.copy(A[bb, s0 : s0 + BS, bh, :], a_f32)
                T.copy(a_f32, a_hi_ub)
                T.copy(a_hi_ub, a_hi_f32)
                T.tile.sub(a_lo_f32, a_f32, a_hi_f32)
                T.copy(a_lo_f32, a_lo_ub)
                T.copy(a_hi_ub, a_hi_l1)
                T.copy(a_lo_ub, a_lo_l1)

                T.copy(
                    dw[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                    dw_f32,
                )
                T.copy(dw_f32, dw_hi_ub)
                T.copy(dw_hi_ub, dw_hi_f32)
                T.tile.sub(dw_lo_f32, dw_f32, dw_hi_f32)
                T.copy(dw_lo_f32, dw_lo_ub)
                T.copy(dw_hi_ub, dw_hi_l1)
                T.copy(dw_lo_ub, dw_lo_l1)

                # X = A_c^T @ dw
                T.gemm_v0(a_hi_l1, dw_hi_l1, x_frag, transpose_A=True, init=True)
                T.gemm_v0(a_hi_l1, dw_lo_l1, x_frag, transpose_A=True, init=False)
                T.gemm_v0(a_lo_l1, dw_hi_l1, x_frag, transpose_A=True, init=False)
                T.copy(x_frag, x_ub)

                # dk2 = X * beta * 2^g + dk; keep the 2-mul form: sharing
                # X*2^g with the dbeta partial would extend buffer
                # lifetimes past the UB budget.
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
# bwd v1 (legacy): S = strict_tril(dA_part + du @ V_b^T) finalization.
# ============================================================================
@tilelang.jit(out_idx=[5], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_v1_kernel(B, S, H, DV, chunk_size=64, block_DV=64):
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
            du_hi_f32 = T.alloc_shared([BS, bDV], "float32")
            du_lo_f32 = T.alloc_shared([BS, bDV], "float32")
            du_hi_ub = T.alloc_shared([BS, bDV], "float16")
            du_lo_ub = T.alloc_shared([BS, bDV], "float16")
            vb_hi_f32 = T.alloc_shared([BS, bDV], "float32")
            vb_lo_f32 = T.alloc_shared([BS, bDV], "float32")
            vb_hi_ub = T.alloc_shared([BS, bDV], "float16")
            vb_lo_ub = T.alloc_shared([BS, bDV], "float16")
            du_hi_l1 = T.alloc_shared([BS, bDV], "float16")
            du_lo_l1 = T.alloc_shared([BS, bDV], "float16")
            vb_hi_l1 = T.alloc_shared([BS, bDV], "float16")
            vb_lo_l1 = T.alloc_shared([BS, bDV], "float16")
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

                T.copy(
                    du[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    du_f32,
                )
                T.copy(du_f32, du_hi_ub)
                T.copy(du_hi_ub, du_hi_f32)
                T.tile.sub(du_lo_f32, du_f32, du_hi_f32)
                T.copy(du_lo_f32, du_lo_ub)
                T.copy(du_hi_ub, du_hi_l1)
                T.copy(du_lo_ub, du_lo_l1)

                T.copy(vb_f32, vb_hi_ub)
                T.copy(vb_hi_ub, vb_hi_f32)
                T.tile.sub(vb_lo_f32, vb_f32, vb_hi_f32)
                T.copy(vb_lo_f32, vb_lo_ub)
                T.copy(vb_hi_ub, vb_hi_l1)
                T.copy(vb_lo_ub, vb_lo_l1)

                # dA partial: du @ V_b^T (L0C accum across slices)
                T.gemm_v0(
                    du_hi_l1,
                    vb_hi_l1,
                    dAv_frag,
                    transpose_B=True,
                    init=(i_v == 0),
                )
                T.gemm_v0(du_hi_l1, vb_lo_l1, dAv_frag, transpose_B=True, init=False)
                T.gemm_v0(du_lo_l1, vb_hi_l1, dAv_frag, transpose_B=True, init=False)

            # ---- S = strict_tril(dA_part + du @ V_b^T) ----
            T.copy(dA_part[bb, s0 : s0 + BS, bh, :], dA_sum_ub)
            T.copy(dAv_frag, dAv_ub)
            T.tile.add(dA_sum_ub, dA_sum_ub, dAv_ub)
            T.tile.mul(dA_sum_ub, dA_sum_ub, msk_ub)
            T.copy(dA_sum_ub, S_out[bb, s0 : s0 + BS, bh, :])

    return main


@tilelang.jit(out_idx=[6, 7], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_v2_kernel(B, S, H, DV, chunk_size=64, block_DV=64):
    """v-part gemm 2 (legacy): Y = A_c^T @ du -> dv, dbeta."""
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
        dbeta_flat_v: T.Tensor((GRID, BS, 1), "float32"),  # type: ignore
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
            y_ub = T.alloc_shared([BS, bDV], "float32")
            dv_ub = T.alloc_shared([BS, bDV], "float32")
            r_tmpv = T.alloc_shared([BS, bDV], "float32")
            r_part = T.alloc_shared([BS], "float32")
            acc = T.alloc_shared([BS], "float32")
            a_hi_f32 = T.alloc_shared([BS, BS], "float32")
            a_lo_f32 = T.alloc_shared([BS, BS], "float32")
            a_hi_ub = T.alloc_shared([BS, BS], "float16")
            a_lo_ub = T.alloc_shared([BS, BS], "float16")
            du_hi_f32 = T.alloc_shared([BS, bDV], "float32")
            du_lo_f32 = T.alloc_shared([BS, bDV], "float32")
            du_hi_ub = T.alloc_shared([BS, bDV], "float16")
            du_lo_ub = T.alloc_shared([BS, bDV], "float16")
            a_hi_l1 = T.alloc_shared([BS, BS], "float16")
            a_lo_l1 = T.alloc_shared([BS, BS], "float16")
            du_hi_l1 = T.alloc_shared([BS, bDV], "float16")
            du_lo_l1 = T.alloc_shared([BS, bDV], "float16")
            y_frag = T.alloc_fragment([BS, bDV], "float32")
            dbeta2 = T.alloc_shared([BS, 1], "float32")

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
                # The A split stays in the loop: the Pipelined software
                # pipeline overlaps the loop-invariant cast chain with the
                # slice GEMMs.
                T.copy(A[bb, s0 : s0 + BS, bh, :], a_f32)
                T.copy(a_f32, a_hi_ub)
                T.copy(a_hi_ub, a_hi_f32)
                T.tile.sub(a_lo_f32, a_f32, a_hi_f32)
                T.copy(a_lo_f32, a_lo_ub)
                T.copy(a_hi_ub, a_hi_l1)
                T.copy(a_lo_ub, a_lo_l1)

                T.copy(
                    du[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    du_f32,
                )
                T.copy(du_f32, du_hi_ub)
                T.copy(du_hi_ub, du_hi_f32)
                T.tile.sub(du_lo_f32, du_f32, du_hi_f32)
                T.copy(du_lo_f32, du_lo_ub)
                T.copy(du_hi_ub, du_hi_l1)
                T.copy(du_lo_ub, du_lo_l1)

                # Y = A_c^T @ du
                T.gemm_v0(a_hi_l1, du_hi_l1, y_frag, transpose_A=True, init=True)
                T.gemm_v0(a_hi_l1, du_lo_l1, y_frag, transpose_A=True, init=False)
                T.gemm_v0(a_lo_l1, du_hi_l1, y_frag, transpose_A=True, init=False)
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

            # ---- dbeta scatter: the MTE3->MTE2 flag pair orders the GM
            # write (acc -> dbeta_flat) before the same-kernel read-back.
            T.copy(acc, dbeta_flat[cid, 0:BS])
            T.set_flag("MTE3", "MTE2", 0)
            T.wait_flag("MTE3", "MTE2", 0)
            T.copy(dbeta_flat_v[cid, 0:BS, 0:1], dbeta2)
            T.copy(dbeta2, dbeta[bb, s0 : s0 + BS, bh])

    return main


# ============================================================================
# bwd K3: Y = A^T @ du -> dv, dbeta (native fp32 GEMM)
# ============================================================================
@tilelang.jit(out_idx=[6, 7], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_v2_fp32_kernel(B, S, H, DV, chunk_size=64, block_DV=64):
    """K3: Y = A_c^T @ du -> dv, dbeta (native fp32)."""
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
        dbeta_flat_v: T.Tensor((GRID, BS, 1), "float32"),  # type: ignore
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
            A_l1 = T.alloc_shared([BS, BS], "float32")
            du_l1 = T.alloc_shared([BS, bDV], "float32")
            y_ub = T.alloc_shared([BS, bDV], "float32")
            dv_ub = T.alloc_shared([BS, bDV], "float32")
            r_tmpv = T.alloc_shared([BS, bDV], "float32")
            r_part = T.alloc_shared([BS], "float32")
            acc = T.alloc_shared([BS], "float32")
            y_frag = T.alloc_fragment([BS, bDV], "float32")
            dbeta2 = T.alloc_shared([BS, 1], "float32")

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
                # A and du go GM -> L1 directly inside the loop
                # (fp32 inputs, no cast chain).
                T.copy(A[bb, s0 : s0 + BS, bh, :], A_l1)
                T.copy(
                    du[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    du_l1,
                )

                # Y = A_c^T @ du
                T.gemm_v0(A_l1, du_l1, y_frag, transpose_A=True, init=True)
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

            # ---- dbeta scatter: the MTE3->MTE2 flag pair orders the GM
            # write (acc -> dbeta_flat) before the same-kernel read-back.
            T.copy(acc, dbeta_flat[cid, 0:BS])
            T.set_flag("MTE3", "MTE2", 0)
            T.wait_flag("MTE3", "MTE2", 0)
            T.copy(dbeta_flat_v[cid, 0:BS, 0:1], dbeta2)
            T.copy(dbeta2, dbeta[bb, s0 : s0 + BS, bh])

    return main


# ============================================================================
# bwd z (legacy): Z = S @ A_c^T
# ============================================================================
@tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_z_kernel(B, S, H, chunk_size=64):
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)

    @T.prim_func
    def main(
        S_in: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Z: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            a_f32 = T.alloc_shared([BS, BS], "float32")
            s_f32 = T.alloc_shared([BS, BS], "float32")
            a_hi_f32 = T.alloc_shared([BS, BS], "float32")
            a_lo_f32 = T.alloc_shared([BS, BS], "float32")
            a_hi_ub = T.alloc_shared([BS, BS], "float16")
            a_lo_ub = T.alloc_shared([BS, BS], "float16")
            s_hi_f32 = T.alloc_shared([BS, BS], "float32")
            s_lo_f32 = T.alloc_shared([BS, BS], "float32")
            s_hi_ub = T.alloc_shared([BS, BS], "float16")
            s_lo_ub = T.alloc_shared([BS, BS], "float16")
            a_hi_l1 = T.alloc_shared([BS, BS], "float16")
            a_lo_l1 = T.alloc_shared([BS, BS], "float16")
            s_hi_l1 = T.alloc_shared([BS, BS], "float16")
            s_lo_l1 = T.alloc_shared([BS, BS], "float16")
            z_frag = T.alloc_fragment([BS, BS], "float32")
            z_ub = T.alloc_shared([BS, BS], "float32")

            T.copy(A[bb, s0 : s0 + BS, bh, :], a_f32)
            T.copy(a_f32, a_hi_ub)
            T.copy(a_hi_ub, a_hi_f32)
            T.tile.sub(a_lo_f32, a_f32, a_hi_f32)
            T.copy(a_lo_f32, a_lo_ub)
            T.copy(a_hi_ub, a_hi_l1)
            T.copy(a_lo_ub, a_lo_l1)

            T.copy(S_in[bb, s0 : s0 + BS, bh, :], s_f32)
            T.copy(s_f32, s_hi_ub)
            T.copy(s_hi_ub, s_hi_f32)
            T.tile.sub(s_lo_f32, s_f32, s_hi_f32)
            T.copy(s_lo_f32, s_lo_ub)
            T.copy(s_hi_ub, s_hi_l1)
            T.copy(s_lo_ub, s_lo_l1)

            # Z = S @ A_c^T
            T.gemm_v0(s_hi_l1, a_hi_l1, z_frag, transpose_B=True, init=True)
            T.gemm_v0(s_hi_l1, a_lo_l1, z_frag, transpose_B=True, init=False)
            T.gemm_v0(s_lo_l1, a_hi_l1, z_frag, transpose_B=True, init=False)
            T.copy(z_frag, z_ub)
            T.copy(z_ub, Z[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd K4: Z = S @ A^T (native fp32 GEMM)
# ============================================================================
@tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_z_fp32_kernel(B, S, H, chunk_size=64):
    """K4: Z = S @ A_c^T (native fp32)."""
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)

    @T.prim_func
    def main(
        S_in: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Z: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            A_l1 = T.alloc_shared([BS, BS], "float32")
            s_l1 = T.alloc_shared([BS, BS], "float32")
            z_frag = T.alloc_fragment([BS, BS], "float32")
            z_ub = T.alloc_shared([BS, BS], "float32")

            # A and S go GM -> L1 directly (fp32 inputs, no cast chain).
            T.copy(A[bb, s0 : s0 + BS, bh, :], A_l1)
            T.copy(S_in[bb, s0 : s0 + BS, bh, :], s_l1)

            # Z = S @ A_c^T
            T.gemm_v0(s_l1, A_l1, z_frag, transpose_B=True, init=True)
            T.copy(z_frag, z_ub)
            T.copy(z_ub, Z[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd da (legacy): dA = -strict_tril(A_c^T @ Z)
# ============================================================================
@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_da_kernel(B, S, H, chunk_size=64):
    """Single gemm + mask: dA = -strict_tril(A_c^T @ Z)."""
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)

    @T.prim_func
    def main(
        A: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Z: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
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
            z_f32 = T.alloc_shared([BS, BS], "float32")
            a_hi_f32 = T.alloc_shared([BS, BS], "float32")
            a_lo_f32 = T.alloc_shared([BS, BS], "float32")
            a_hi_ub = T.alloc_shared([BS, BS], "float16")
            a_lo_ub = T.alloc_shared([BS, BS], "float16")
            z_hi_f32 = T.alloc_shared([BS, BS], "float32")
            z_lo_f32 = T.alloc_shared([BS, BS], "float32")
            z_hi_ub = T.alloc_shared([BS, BS], "float16")
            z_lo_ub = T.alloc_shared([BS, BS], "float16")
            a_hi_l1 = T.alloc_shared([BS, BS], "float16")
            a_lo_l1 = T.alloc_shared([BS, BS], "float16")
            z_hi_l1 = T.alloc_shared([BS, BS], "float16")
            z_lo_l1 = T.alloc_shared([BS, BS], "float16")
            t2_frag = T.alloc_fragment([BS, BS], "float32")
            t2_ub = T.alloc_shared([BS, BS], "float32")
            msk_ub = T.alloc_shared([BS, BS], "float32")

            T.copy(A[bb, s0 : s0 + BS, bh, :], a_f32)
            T.copy(a_f32, a_hi_ub)
            T.copy(a_hi_ub, a_hi_f32)
            T.tile.sub(a_lo_f32, a_f32, a_hi_f32)
            T.copy(a_lo_f32, a_lo_ub)
            T.copy(a_hi_ub, a_hi_l1)
            T.copy(a_lo_ub, a_lo_l1)

            T.copy(Z[bb, s0 : s0 + BS, bh, :], z_f32)
            T.copy(z_f32, z_hi_ub)
            T.copy(z_hi_ub, z_hi_f32)
            T.tile.sub(z_lo_f32, z_f32, z_hi_f32)
            T.copy(z_lo_f32, z_lo_ub)
            T.copy(z_hi_ub, z_hi_l1)
            T.copy(z_lo_ub, z_lo_l1)

            # dA = A_c^T @ Z, then mask + negate
            T.gemm_v0(a_hi_l1, z_hi_l1, t2_frag, transpose_A=True, init=True)
            T.gemm_v0(a_hi_l1, z_lo_l1, t2_frag, transpose_A=True, init=False)
            T.gemm_v0(a_lo_l1, z_hi_l1, t2_frag, transpose_A=True, init=False)
            T.copy(t2_frag, t2_ub)
            T.copy(Msk[0:BS, 0:BS], msk_ub)
            T.tile.mul(t2_ub, t2_ub, msk_ub)
            T.tile.mul(t2_ub, t2_ub, -1.0)
            T.copy(t2_ub, dA[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd K5: dA = -strict_tril(A^T @ Z) (native fp32 GEMM)
# ============================================================================
@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_da_fp32_kernel(B, S, H, chunk_size=64):
    """K5: dA = -strict_tril(A_c^T @ Z) (native fp32)."""
    BS = chunk_size
    nt, GRID = _grid_dims(B, S, H, BS)

    @T.prim_func
    def main(
        A: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Z: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Msk: T.Tensor((BS, BS), "float32"),  # type: ignore
        dA: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % nt
            bbh = cid // nt
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            A_l1 = T.alloc_shared([BS, BS], "float32")
            z_l1 = T.alloc_shared([BS, BS], "float32")
            t2_frag = T.alloc_fragment([BS, BS], "float32")
            t2_ub = T.alloc_shared([BS, BS], "float32")
            msk_ub = T.alloc_shared([BS, BS], "float32")

            # A and Z go GM -> L1 directly (fp32 inputs, no cast chain).
            T.copy(A[bb, s0 : s0 + BS, bh, :], A_l1)
            T.copy(Z[bb, s0 : s0 + BS, bh, :], z_l1)

            # dA = A_c^T @ Z, then mask + negate
            T.gemm_v0(A_l1, z_l1, t2_frag, transpose_A=True, init=True)
            T.copy(t2_frag, t2_ub)
            T.copy(Msk[0:BS, 0:BS], msk_ub)
            T.tile.mul(t2_ub, t2_ub, msk_ub)
            T.tile.mul(t2_ub, t2_ub, -1.0)
            T.copy(t2_ub, dA[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# Host wrappers: zero-copy views + output allocation only.
# ============================================================================
def _check_shape(B, S, H, chunk_size, A):
    assert S % chunk_size == 0, "S must be divisible by chunk_size"
    assert chunk_size == 64, "chunk_size fixed at 64 (block_S semantic)"
    assert A.shape[-1] == chunk_size, "A last dim must equal chunk_size"


_MSK_CACHE = {}


def _get_msk(device, chunk_size):
    """Strict-tril constant, cached per (device, chunk).

    Avoids a per-call CPU tril + H2D copy.
    """
    key = (str(device), chunk_size)
    if key not in _MSK_CACHE:
        _MSK_CACHE[key] = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.float32), -1).to(device)
    return _MSK_CACHE[key]


def fla_wy_fast_fwd(k, v, beta, gk, A, chunk_size=64, use_kg=True):
    """fwd host API: k/v/A/beta bf16, gk fp32 -> (w, u, kg) bf16.

    use_kg=False is not supported.
    """
    assert use_kg, "use_kg=False is not in the migration scope (proto)"
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    _check_shape(B, S, H, chunk_size, A)
    beta_flat = beta.view(B, S * H)

    u_kernel = fla_wy_fwd_u_kernel(B, S, H, DV, chunk_size, _pick_block_d(DV))
    u = u_kernel(v, beta_flat, A)
    wkg_kernel = fla_wy_fwd_wkg_kernel(B, S, H, DK, chunk_size, _pick_block_d(DK))
    w, kg = wkg_kernel(k, beta_flat, gk, A)
    # No internal synchronize: callers own synchronization.
    return w, u, kg


def fla_wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64):
    """bwd host API (all fp32) -> (dA, dk2, dv, dbeta, dg2).

    5-kernel pipeline: K1 fused S, K2 X (fp16 hi/lo), K3 Y / K4 Z /
    K5 dA (native fp32).
    """
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    _check_shape(B, S, H, chunk_size, A)
    device = k.device
    grid = (S // chunk_size) * B * H
    # strict lower-triangular constant (cached)
    msk = _get_msk(device, chunk_size)
    beta_flat = beta.view(B, S * H)

    bDK = _pick_block_d(DK)
    bDV = _pick_block_d(DV)
    k1 = fla_wy_bwd_s_fused_kernel(B, S, H, DK, DV, chunk_size, bDK, bDV)
    s_out = k1(k, v, beta_flat, gk, dw, du, msk)
    k2 = fla_wy_bwd_k2_kernel(B, S, H, DK, chunk_size, bDK)
    dk2, dg2, dbeta_flat = k2(k, beta_flat, gk, A, dw, dk, dg)
    v2 = fla_wy_bwd_v2_fp32_kernel(B, S, H, DV, chunk_size, _pick_block_d(DV))
    dv, dbeta = v2(
        v,
        beta_flat,
        A,
        du,
        dbeta_flat,
        dbeta_flat.view(grid, chunk_size, 1),
    )
    z_kernel = fla_wy_bwd_z_fp32_kernel(B, S, H, chunk_size)
    z = z_kernel(s_out, A)
    da_kernel = fla_wy_bwd_da_fp32_kernel(B, S, H, chunk_size)
    dA = da_kernel(A, z, msk)
    # No internal synchronize (see fwd wrapper).
    return dA, dk2, dv, dbeta, dg2


__all__ = [
    "fla_wy_fast_fwd",
    "fla_wy_fast_bwd",
    "fla_wy_fwd_u_kernel",
    "fla_wy_fwd_wkg_kernel",
    "fla_wy_bwd_k1_kernel",
    "fla_wy_bwd_k2_kernel",
    "fla_wy_bwd_v1_kernel",
    "fla_wy_bwd_s_fused_kernel",
    "fla_wy_bwd_v2_kernel",
    "fla_wy_bwd_v2_fp32_kernel",
    "fla_wy_bwd_z_kernel",
    "fla_wy_bwd_z_fp32_kernel",
    "fla_wy_bwd_da_kernel",
    "fla_wy_bwd_da_fp32_kernel",
    "PASS_CONFIGS",
]


if __name__ == "__main__":
    # Smoke entry (the CI legacy runner executes this file with ):
    # L0-gate shape, output shape/finite checks and one-chunk numerical
    # spot checks against direct torch matmuls; full precision coverage
    # lives in test_fla_wy_fast.py (PyTorch chunk-loop golden).
    import torch_npu  # noqa: F401  (registers .npu() on torch)

    tilelang.cache.clear_cache()
    B, S, H, DK, DV, BS = 1, 128, 2, 64, 64, 64
    gen = torch.Generator().manual_seed(42)

    k = torch.randn(B, S, H, DK, generator=gen).to(torch.bfloat16)
    v = torch.randn(B, S, H, DV, generator=gen).to(torch.bfloat16)
    beta = torch.randn(B, S, H, generator=gen).to(torch.bfloat16)
    gk = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    A = torch.randn(B, S, H, BS, generator=gen).to(torch.bfloat16)

    w, u, kg = fla_wy_fast_fwd(k.npu(), v.npu(), beta.npu(), gk.npu(), A.npu())
    torch.npu.synchronize()
    assert w.shape == (B, S, H, DK) and u.shape == (B, S, H, DV)
    assert kg.shape == (B, S, H, DK)
    for name, out in (("w", w), ("u", u), ("kg", kg)):
        assert torch.isfinite(out.float()).all().item(), f"{name} contains NaN/Inf"
    A0 = A[0, :BS, 0, :].float()
    b0 = beta[0, :BS, 0].float()[:, None]
    u0 = A0 @ (b0 * v[0, :BS, 0, :].float())
    du = (u[0, :BS, 0, :].float().cpu() - u0).abs()
    assert (du <= 2**-10 + 2**-6 * u0.abs()).all().item(), "u smoke precision fail"
    w0 = A0 @ (b0 * k[0, :BS, 0, :].float() * torch.exp2(gk[0, :BS, 0, :]))
    dw = (w[0, :BS, 0, :].float().cpu() - w0).abs()
    assert (dw <= 2**-10 + 2**-6 * w0.abs()).all().item(), "w smoke precision fail"

    kf = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    vf = torch.randn(B, S, H, DV, generator=gen, dtype=torch.float32)
    betaf = torch.randn(B, S, H, generator=gen, dtype=torch.float32)
    gkf = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    Af = torch.randn(B, S, H, BS, generator=gen, dtype=torch.float32)
    dwf = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    duf = torch.randn(B, S, H, DV, generator=gen, dtype=torch.float32)
    dkf = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    dgf = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    dA, dk2, dv, dbeta, dg2 = fla_wy_fast_bwd(
        kf.npu(),
        vf.npu(),
        betaf.npu(),
        gkf.npu(),
        Af.npu(),
        dwf.npu(),
        duf.npu(),
        dkf.npu(),
        dgf.npu(),
    )
    torch.npu.synchronize()
    assert dA.shape == (B, S, H, BS) and dk2.shape == (B, S, H, DK)
    assert dv.shape == (B, S, H, DV) and dbeta.shape == (B, S, H)
    assert dg2.shape == (B, S, H, DK)
    for name, out in (("dA", dA), ("dk2", dk2), ("dv", dv), ("dbeta", dbeta), ("dg2", dg2)):
        assert torch.isfinite(out).all().item(), f"{name} contains NaN/Inf"
    dv0 = (Af[0, :BS, 0, :].T @ duf[0, :BS, 0, :]) * betaf[0, :BS, 0][:, None]
    ddv = (dv[0, :BS, 0, :].cpu() - dv0).abs()
    assert (ddv <= 2**-16 + 2**-10 * dv0.abs()).all().item(), "dv smoke precision fail"

    print(f"[SMOKE_PASS] fla_wy_fast fwd+bwd B={B} S={S} H={H} DK={DK} DV={DV}")
    print("Kernel Output Match!")
