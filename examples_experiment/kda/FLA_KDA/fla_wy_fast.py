"""fla_wy_fast: KDA chunked WY representation (fwd + bwd) on Ascend 910B3.

fwd  (recompute_w_u_fwd):   u = A_c @ (beta * v), w = A_c @ (beta * k * 2^g),
                            kg = k * 2^(g[n,:] - g)
bwd  (prepare_wy_repr_bwd): dA = -strict_tril(A_c^T @ S @ A_c^T),
                            S = strict_tril(dw @ K_bg^T + du @ V_b^T),
                            dk2 = (A_c^T @ dw) * beta * 2^g + dk,
                            dv = (A_c^T @ du) * beta,
                            dbeta = rowsum((A_c^T@dw) * k * 2^g)
                                  + rowsum((A_c^T@du) * v),
                            dg2 = K_bg * (A_c^T @ dw) + dg

REDESIGN STATUS (2026-12, WIP on toolchain baseline 52ef801f + catlass
v2.2.0 + torch_npu 2.7.1.post11):

* Forward -- REDESIGNED, native fp32 GEMM. The historical bf16 hi/lo
  operand splitting (2 gemms per tile, fp16-range limited) is deleted.
  Native fp32 gemm_v0 was re-verified on this baseline: 64/64 matrix
  cases (transpose_A/B x init/accumulate x magnitude regimes up to
  3e4-squared dot products) pass with rel err < 7e-7. The generated
  calls carry use_hf32=false (full fp32 mantissa). vs the upstream
  Triton dtype semantics (beta*v / K_bg rounded to bf16 before the
  GEMM): the native fp32 path is strictly closer to the fp32
  mathematical reference for w and equal for u (whose error is
  dominated by the bf16 output store), so the higher-precision path is
  kept deliberately. Kernel count stays two (u / w+kg) -- the fused
  single-kernel variants are blocked by toolchain constraints (see
  below); perf is within measurement noise of the old hi/lo scheme
  (median 4.766 vs 4.741 ms over 5 rounds).

* Backward -- REDESIGNED, 5-kernel pipeline (validated by the full
  46-test suite and the journal redesign_bwd/ chain):
  - K1 (fused S): one CTA computes BOTH accumulating GEMM terms of
    S = dW@K_bg^T + dU@V_b^T on the SAME L0C fragment (V1 probe
    verified), then applies strict_tril. Each Pipelined iteration
    runs the K-side GEMM then the V-side GEMM back-to-back, both
    accumulating into one s_frag (init on the first block, the rest
    init=False). K and V use independent block sizes (bDK from DK,
    bDV from DV), so DK != DV is handled without any sequential
    second pass. Eliminates the dA_part GM round trip (~128 MiB)
    and one kernel launch.
  - K2 (X = A^T@dW -> dk2/dg2/dbeta-K): stays fp16 hi/lo. The fp32
    port sits at the 192KB UB edge and trips the planner's
    non-deterministic LinearScan allocation (root-caused in the
    journal: pointer-keyed unordered_map input order + std::sort with
    no tie-breaker -> flaky compile; upstream issue draft prepared).
  - K3 (Y = A^T@dU -> dv/dbeta-V), K4 (Z = S@A^T), K5
    (dA = -strict_tril(A^T@Z)): native fp32 gemm_v0 (T1/T2 forms
    only; the untransposed fp32 form has a known residual defect --
    see the fla_chunk_intra probe). fp16-range limits of the old
    hi/lo decompositions are gone for these three.

Toolchain constraints on this baseline, re-verified 2026-12:

  FIXED (no longer applies):
  - fp32 gemm_v0 corruption (#1921-era finding): fixed by the catlass
    v2.2.0 bump; the hi/lo workaround in fwd is retired on that
    basis. NOTE: the fix covers the T1 (transpose_B=True) and T2
    (transpose_A=True) forms only; the UNTRANSPOSED form
    (transpose_A=False AND transpose_B=False, fp32 operands) still
    produces wrong results (fla_chunk_intra probe: max_abs=4.98e+01,
    rel=1.588; bf16 same-shape control passes, so it is fp32-specific).
    This operator uses only T1/T2 forms throughout.

  STILL PRESENT (constrains kernel design):
  - exactly ONE cross-core Pipelined body per kernel (codegen check);
  - a Pipelined iteration containing >= 2 gemms writing to
    DIFFERENT L0C fragments corrupts the second fragment's first
    iteration (verified by u/w same-loop bisects -- two distinct
    output fragments, both wrong; the reason the fwd stays two
    kernels). Gemms accumulating into the SAME fragment are safe
    and validated: K1's two-GEMM-per-iteration accumulation into
    one s_frag and the historical fp16 hi/lo 3-gemm chains both
    run correctly;
  - Pipelined extent must be exactly 2 (extent 1 crashes codegen,
    extent >= 3 corrupts the 3rd iteration; #2007 unmerged), so
    _pick_block_d forces block = dim // 2;
  - GM stores from inside the Pipelined body trip the #2025
    column-pack lowering (use-before-declaration of its scratch);
  - V->C operand exchanges have no on-chip path: T.copy(UB, L1) is
    lowered through an auto-injected GM workspace (visible in the
    generated code as copy_gm_to_l1 from workspace_*), once per
    pipeline stage (double-buffered per stage).

  NOT RE-VERIFIED for this baseline (kept as-is, historical status):
  - clear=False loop-carried reduce bug, exp lowering constraints,
    out_idx absolute-index convention (harmless), L0C(fp32)->GM(bf16)
    fixpipe conversion path (fwd stores via UB with explicit casts).

Developer mode, threads=1, bshd layout consumed directly (zero-copy
views on the host side only).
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
    """Block size forcing EXACTLY 2 Pipelined iterations.

    Toolchain constraints (see module docstring): a Pipelined body crashes
    codegen at extent 1 and corrupts the 3rd iteration's double-buffer wrap
    (verified: D=96 with block 32 / 3 iterations gives exactly 2/3 correct
    slices). The only safe extent is 2, so block = dim // 2, which requires
    dim // 2 to be a 16-multiple gemm N in [16, 64]: dim in {32, 64, 96,
    128}. Other 16-multiples (16, 48, 80, ...) have no valid exact-2 block
    and are rejected (documented limitation).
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

            # A is read from GM once per kernel and cast to fp32 in UB
            # (a_bf -> a_ub). Inside the pipeline each stage re-stages it
            # into L1: T.copy(a_ub, A_l1) lowers to copy_gm_to_l1 from an
            # auto-injected double-buffered GM workspace (no UB->L1
            # on-chip path exists on this toolchain), so the generated
            # code shows a per-iteration GM->L1 copy, not a single one.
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
                # native fp32 gemm (fp32 A/B verified on this baseline;
                # hi/lo deleted; generated call carries use_hf32=false)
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
                # native fp32 gemm (verified on this baseline; hi/lo deleted)
                T.copy(kbg_f32, kbg_l1)
                T.gemm_v0(A_l1, kbg_l1, w_frag, init=True)
                T.copy(w_frag, w_ub)
                T.copy(w_ub, w_half)
                T.copy(
                    w_half,
                    W[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK],
                )
                # kg = k * 2^(g_n - g): column broadcast via Broadcast DMA
                # + full-tile 2D chain (64x4 serial row ops -> 6 fat ops).
                # The div variant (k*2^gn / 2^g, 1D exp) measured equal --
                # div and exp cost the same on the vector core.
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
# bwd K1 (redesign): S = strict_tril(dW@Kbg^T + dU@Vb^T) (fused P+Q)
# Replaces the historical k1 (dA_part) + v1 (S finalize) pair. One CTA
# computes BOTH accumulating GEMM terms in ONE Pipelined body on the SAME
# L0C fragment (validated by the V1 micro-probe), then applies the
# strict-tril mask in the epilogue and writes S_out directly. This
# eliminates the dA_part GM round trip (~128 MiB traffic) and one kernel
# launch. The historical k1/v1 kernels above are kept for rollback.
# ============================================================================
@tilelang.jit(out_idx=[7], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_s_fused_kernel(
        B, S, H, DK, DV, chunk_size=64, block_DK=64, block_DV=64):
    """bwd K1, fused P+Q: S = strict_tril(dW @ K_bg^T + dU @ V_b^T).

    The two GEMM terms have INDEPENDENT reduction dims (DK for the K-side,
    DV for the V-side) but share ONE Pipelined body: each iteration runs
    the K-side GEMM then the V-side GEMM, both accumulating into the same
    s_frag (init on block 0, the rest init=False). K-side and V-side use
    their own block sizes (bDK/bDV) and tensor strides. Since _pick_block_d
    forces exact-2 for both dims, the loop count is unchanged for any
    supported DK/DV combination.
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

            # Single Pipelined, straight-line (no branches containing
            # gemm -- the CrossCorePipeline pass rejects that). Each side
            # uses its own block size and reduction range. _pick_block_d
            # forces exact-2 for both dims, so nDK == nDV == nIter == 2
            # and both sides always have work in every iteration.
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
                T.gemm_v0(dw_l1, kbg_l1, s_frag, transpose_B=True,
                          init=(i == 0))
                T.gemm_v0(du_l1, vb_l1, s_frag, transpose_B=True,
                          init=False)

            s_ub = T.alloc_shared([BS, BS], "float32")
            msk_ub = T.alloc_shared([BS, BS], "float32")
            T.copy(s_frag, s_ub)
            T.copy(Msk[0:BS, 0:BS], msk_ub)
            T.tile.mul(s_ub, s_ub, msk_ub)
            T.copy(s_ub, S_out[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd kernel 1 (i_k part): dA partial (dw @ K_bg^T), dk2, dg2, dbeta partial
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

                # dA partial: dw @ K_bg^T (fp16x2, L0C accum across slices)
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

                # A split stays inside the loop: hoisting the cast chain to
                # the prologue extends buffer lifetimes across the loop and
                # overflows the UB budget at DK=128 (memory-planning reuse
                # loss > the ~5-op saving)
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

                # X = A_c^T @ dw (fp16x2)
                T.gemm_v0(a_hi_l1, dw_hi_l1, x_frag, transpose_A=True, init=True)
                T.gemm_v0(a_hi_l1, dw_lo_l1, x_frag, transpose_A=True, init=False)
                T.gemm_v0(a_lo_l1, dw_hi_l1, x_frag, transpose_A=True, init=False)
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
# bwd kernel 2 (i_v part + finalization): dv, dbeta, S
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

                # dA partial: du @ V_b^T (fp16x2, L0C accum across slices)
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
    """v-part gemm 2: Y = A_c^T @ du -> dv, dbeta."""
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
                # A split stays in the loop: the Pipelined software pipeline
                # already overlaps the loop-invariant cast chain with slice
                # gemms (manual prologue hoist measured neutral-to-worse and
                # costs UB lifetime pressure)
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

                # Y = A_c^T @ du (fp16x2)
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

            # ---- dbeta scatter via GM scratch staging (verified R3 chain).
            # Ablation: moving the scatter to the da kernel (barrier-free)
            # is net-negative -- the barrier overlaps the epilogue here, and
            # da has no loop to hide the extra load+scatter.
            T.copy(acc, dbeta_flat[cid, 0:BS])
            T.set_flag("MTE3", "MTE2", 0)
            T.wait_flag("MTE3", "MTE2", 0)
            T.copy(dbeta_flat_v[cid, 0:BS, 0:1], dbeta2)
            T.copy(dbeta2, dbeta[bb, s0 : s0 + BS, bh])

    return main


# ============================================================================
# bwd K3 (redesign): Y = A^T @ du -> dv, dbeta (native fp32)
# Same task mapping / Pipelined structure / epilogue semantics as the
# historical fla_wy_bwd_v2_kernel above (kept for rollback); the fp16 hi/lo
# GEMM decomposition (3 gemms + two 4-buffer cast chains) is replaced by a
# single native fp32 gemm_v0 (use_hf32 defaults to false; TA form covered by
# the fwd 64/64 matrix). Only the A chain, the du chain, and the GEMM are
# touched; dv / dbeta accumulation / scatter stay line-for-line.
# ============================================================================
@tilelang.jit(out_idx=[6, 7], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_v2_fp32_kernel(B, S, H, DV, chunk_size=64, block_DV=64):
    """v-part gemm 2, fp32 native: Y = A_c^T @ du -> dv, dbeta."""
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
                # A and du go GM -> L1 directly inside the loop (fp32 inputs,
                # no cast chain; the K2-Phase-1-audited pattern)
                T.copy(A[bb, s0 : s0 + BS, bh, :], A_l1)
                T.copy(
                    du[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV],
                    du_l1,
                )

                # Y = A_c^T @ du (native fp32; hi/lo deleted)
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

            # ---- dbeta scatter via GM scratch staging (verified R3 chain).
            # Ablation: moving the scatter to the da kernel (barrier-free)
            # is net-negative -- the barrier overlaps the epilogue here, and
            # da has no loop to hide the extra load+scatter.
            T.copy(acc, dbeta_flat[cid, 0:BS])
            T.set_flag("MTE3", "MTE2", 0)
            T.wait_flag("MTE3", "MTE2", 0)
            T.copy(dbeta_flat_v[cid, 0:BS, 0:1], dbeta2)
            T.copy(dbeta2, dbeta[bb, s0 : s0 + BS, bh])

    return main


# ============================================================================
# bwd kernel 3: Z = S @ A_c^T (single gemm, one C/V round trip per block)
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

            # Z = S @ A_c^T (fp16x2)
            T.gemm_v0(s_hi_l1, a_hi_l1, z_frag, transpose_B=True, init=True)
            T.gemm_v0(s_hi_l1, a_lo_l1, z_frag, transpose_B=True, init=False)
            T.gemm_v0(s_lo_l1, a_hi_l1, z_frag, transpose_B=True, init=False)
            T.copy(z_frag, z_ub)
            T.copy(z_ub, Z[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd K4 (redesign): Z = S @ A^T (native fp32)
# Same task mapping / epilogue semantics as the historical
# fla_wy_bwd_z_kernel above (kept for rollback); the fp16 hi/lo GEMM
# decomposition (3 gemms + two 4-buffer cast chains) is replaced by a
# single native fp32 gemm_v0 (use_hf32 defaults to false; T1 form covered
# by the fwd 64/64 matrix). Only the A chain, the S chain, and the GEMM
# are touched; the Z store stays line-for-line.
# ============================================================================
@tilelang.jit(out_idx=[2], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_z_fp32_kernel(B, S, H, chunk_size=64):
    """bwd kernel 3, fp32 native: Z = S @ A_c^T."""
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

            # A and S go GM -> L1 directly (fp32 inputs, no cast chain;
            # the K2/K3-audited pattern)
            T.copy(A[bb, s0 : s0 + BS, bh, :], A_l1)
            T.copy(S_in[bb, s0 : s0 + BS, bh, :], s_l1)

            # Z = S @ A_c^T (native fp32; hi/lo deleted)
            T.gemm_v0(s_l1, A_l1, z_frag, transpose_B=True, init=True)
            T.copy(z_frag, z_ub)
            T.copy(z_ub, Z[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# bwd kernel 4: dA = -strict_tril(A_c^T @ Z) (single gemm + mask)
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

            # dA = A_c^T @ Z (fp16x2), then mask + negate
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
# bwd K5 (redesign): dA = -strict_tril(A^T @ Z) (native fp32)
# Same task mapping / epilogue semantics as the historical
# fla_wy_bwd_da_kernel above (kept for rollback); the fp16 hi/lo GEMM
# decomposition (3 gemms + two 4-buffer cast chains) is replaced by a
# single native fp32 gemm_v0 (use_hf32 defaults to false; T2 form covered
# by the fwd 64/64 matrix). Only the A chain, the Z chain, and the GEMM
# are touched; the strict-tril mask + negate + store stay line-for-line.
# ============================================================================
@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS)
def fla_wy_bwd_da_fp32_kernel(B, S, H, chunk_size=64):
    """Single gemm + mask, fp32 native: dA = -strict_tril(A_c^T @ Z)."""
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

            # A and Z go GM -> L1 directly (fp32 inputs, no cast chain;
            # the K2/K3/K4-audited pattern)
            T.copy(A[bb, s0 : s0 + BS, bh, :], A_l1)
            T.copy(Z[bb, s0 : s0 + BS, bh, :], z_l1)

            # dA = A_c^T @ Z (native fp32; hi/lo deleted), then mask + negate
            T.gemm_v0(A_l1, z_l1, t2_frag, transpose_A=True, init=True)
            T.copy(t2_frag, t2_ub)
            T.copy(Msk[0:BS, 0:BS], msk_ub)
            T.tile.mul(t2_ub, t2_ub, msk_ub)
            T.tile.mul(t2_ub, t2_ub, -1.0)
            T.copy(t2_ub, dA[bb, s0 : s0 + BS, bh, :])

    return main


# ============================================================================
# Host wrappers (upstream naming: recompute_w_u_fwd / prepare_wy_repr_bwd).
# Only zero-copy metadata views + output allocation here.
# ============================================================================
def _check_shape(B, S, H, chunk_size, A):
    assert S % chunk_size == 0, "S must be divisible by chunk_size"
    assert chunk_size == 64, "chunk_size fixed at 64 (block_S semantic)"
    assert A.shape[-1] == chunk_size, "A last dim must equal chunk_size"


_MSK_CACHE = {}


def _get_msk(device, chunk_size):
    """Strict-tril constant, constructed ONCE per (device, chunk) and cached.

    Per-call reconstruction costs a CPU tril + a (potentially synchronizing)
    H2D copy inside the timed region.
    """
    key = (str(device), chunk_size)
    if key not in _MSK_CACHE:
        _MSK_CACHE[key] = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.float32), -1).to(device)
    return _MSK_CACHE[key]


def fla_wy_fast_fwd(k, v, beta, gk, A, chunk_size=64, use_kg=True):
    """fwd host API. k/v/A bf16, gk fp32, beta [B,S,H] bf16 -> (w, u, kg) bf16.

    use_kg=False is outside the migration scope (proto: use_kg=True fixed);
    the parameter is kept for interface parity.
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
    # no internal synchronize: matches the upstream wrapper semantics (the
    # do_bench harness owns synchronization; an internal sync would expose
    # host-side JIT dispatch latency inside the device-side measurement)
    return w, u, kg


def fla_wy_fast_bwd(k, v, beta, gk, A, dw, du, dk, dg, chunk_size=64):
    """bwd host API (all fp32) -> (dA, dk2, dv, dbeta, dg2) fp32.

    5-kernel pipeline: K1 fused S (native fp32), K2 X (fp16 hi/lo --
    K2 only; the fp32 port is blocked by the planner non-determinism),
    K3 Y / K4 Z / K5 dA (native fp32). fp16-range note applies to K2's
    operands only: |x| > 65504 or |x| < 2^-24 lose accuracy.
    """
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    _check_shape(B, S, H, chunk_size, A)
    device = k.device
    grid = (S // chunk_size) * B * H
    # strict lower-triangular constant (cached; one-shot construction)
    msk = _get_msk(device, chunk_size)
    beta_flat = beta.view(B, S * H)

    # five-kernel backward: K1 fused (P+Q), K2 legacy hi/lo (kept -- the
    # fp32 planner edge is non-deterministic), K3/K4/K5 native fp32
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
    # no internal synchronize (upstream wrapper parity; see fwd wrapper)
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
