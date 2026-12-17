"""wy_fast: KDA chunked WY representation recompute_w_u_fwd (fwd only).

Per (chunk, batch, head) task it recomputes the WY projection pair:
    u[t, h, :]  = A_c @ (beta * v)
    w[t, h, :]  = A_c @ (beta * k * 2^g)
    kg[t, h, :] = k * 2^(g[n, :] - g)          (use_kg=True)
where A_c = A[b, c*BT:(c+1)*BT, h, :] is the chunk matrix (consumed, not
produced), g = gk is the per-token cumulative log2 decay, n = chunk last row,
BT = chunk_size = 64.

Single fused CV kernel, Developer mode, threads=1, bshd contiguous layout,
only zero-copy metadata views on the host side.

Ascend toolchain adaptations (validated on 910B3):
1. exp2 has no Ascend backend -> exp(x * ln2).
2. gemm_v0 with fp32 A/B operands is broken on this toolchain; the right
   operand is split into bf16 hi/lo and accumulated in fp32 L0C (2 gemms,
   ~2^-16 relative error, far inside the bf16 output gate).
3. GM<->UB and L0C->GM cast-on-copy are broken: bf16 staging buffers + explicit
   UB-internal cast copies are used for every dtype transition.
4. beta [B, S, H] column extraction (stride=H inside a row) is not a legal
   strided T.copy: a flat-view span copy + arith_progression + reinterpretcast
   + tile.gather implements it.
5. Loop structure: the cross-core pipeline pass supports exactly ONE Pipelined
   body per kernel, so both the DV-block loop and the DK-block loop run as
   T.serial (generic baseline path). Block sizes are chosen as the
   largest element of {64, 48, 32, 16} dividing the dim, so every iteration is
   a full-width block (no valid-extent tail handling needed).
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

# GEMM N candidates must satisfy the L0A/L0B/L0C fractal floor (N >= 16).
_BLOCK_CHOICES = (64, 48, 32, 16)


def _check_shape(B, S, H, DK, DV, chunk_size):
    """Domain gate: reject inputs outside the supported domain."""
    if chunk_size != 64:
        raise ValueError(f"chunk_size={chunk_size} unsupported: only 64 (fixed chunked data model)")
    if S % chunk_size != 0:
        raise ValueError(
            f"S={S} not divisible by chunk_size={chunk_size}: mathematically undefined "
            "domain (a trailing partial chunk has no well-defined WY representation)"
        )
    for dim, name in ((DK, "DK"), (DV, "DV")):
        if dim % 16 != 0 or dim < 32:
            raise ValueError(f"{name}={dim} must be a multiple of 16 and >= 32 (gemm N fractal floor)")
    if B < 1 or H < 1:
        raise ValueError(f"B={B}, H={H} must be >= 1")


def _check_dtype(k, v, beta, gk, A):
    """Domain gate: inputs must be bf16 (k/v/beta/A) with fp32 gates (gk)."""
    for name, t in (("k", k), ("v", v), ("beta", beta), ("A", A)):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} dtype={t.dtype} unsupported: must be bfloat16")
    if gk.dtype != torch.float32:
        raise ValueError(f"gk dtype={gk.dtype} unsupported: must be float32")


def _pick_block_d(dim: int) -> int:
    """Largest element of {64, 48, 32, 16} dividing dim (dim is a 16-multiple).

    Every resulting block is full-width, so the serial loop body is uniform
    and no valid-extent tail handling is required.
    """
    for blk in _BLOCK_CHOICES:
        if dim % blk == 0:
            return blk
    raise ValueError(f"DK/DV={dim} unsupported: must be a multiple of 16")  # unreachable


@tilelang.jit(out_idx=[5, 6, 7], pass_configs=PASS_CONFIGS)
def wy_fast_fwd(B, S, H, DK, DV, chunk_size=64, block_DK=None, block_DV=None):
    """JIT factory: single fused kernel recomputing (w, u, kg) per (chunk,b,h)."""
    _check_shape(B, S, H, DK, DV, chunk_size)
    BS = chunk_size
    NT = S // BS
    GRID = NT * B * H
    bDK = block_DK if block_DK is not None else _pick_block_d(DK)
    bDV = block_DV if block_DV is not None else _pick_block_d(DV)
    n_blk_k = DK // bDK
    n_blk_v = DV // bDV
    pipe_u = n_blk_v == 2  # C6: exact-2 only (extent-1 Pipelined crashes codegen)

    @T.prim_func
    def main(
        K: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        V: T.Tensor((B, S, H, DV), "bfloat16"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "bfloat16"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        A: T.Tensor((B, S, H, BS), "bfloat16"),  # type: ignore
        W: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        U: T.Tensor((B, S, H, DV), "bfloat16"),  # type: ignore
        KG: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % NT
            bbh = cid // NT
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            # ---- shared prologue: A_c + beta column ----
            A_l1 = T.alloc_shared([BS, BS], "bfloat16")
            beta_tile = T.alloc_shared([BS * H], "bfloat16")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bt_bf = T.alloc_shared([BS], "bfloat16")
            bt = T.alloc_shared([BS], "float32")

            # beta column: flat span copy of the chunk's [BS, H] block, then a
            # byte-offset gather picks the column h (stride H elements).
            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 2, H * 2)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bt_bf, beta_tile, off_u32, 0)
            T.copy(bt_bf, bt)  # bf16 -> fp32 (UB-internal cast)

            T.copy(A[bb, s0 : s0 + BS, bh, :], A_l1)

            # ---- u path: u = A_c @ (beta * v), DV block loop ----
            bt2d_v = T.alloc_shared([BS, bDV], "float32")
            v_half = T.alloc_shared([BS, bDV], "bfloat16")
            v_ub = T.alloc_shared([BS, bDV], "float32")
            vb_hi_ub = T.alloc_shared([BS, bDV], "bfloat16")
            vb_hi_f32 = T.alloc_shared([BS, bDV], "float32")
            vb_lo_f32 = T.alloc_shared([BS, bDV], "float32")
            vb_lo_ub = T.alloc_shared([BS, bDV], "bfloat16")
            vb_hi_l1 = T.alloc_shared([BS, bDV], "bfloat16")
            vb_lo_l1 = T.alloc_shared([BS, bDV], "bfloat16")
            u_frag = T.alloc_fragment([BS, bDV], "float32")
            u_ub = T.alloc_shared([BS, bDV], "float32")
            u_half = T.alloc_shared([BS, bDV], "bfloat16")

            if pipe_u:
                for i_v in T.Pipelined(2, num_stages=2):
                    T.copy(V[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV], v_half)
                    T.copy(v_half, v_ub)  # bf16 -> fp32
                    # row-scalar broadcast (Broadcast DMA + one full-tile mul)
                    T.tile.broadcast(bt2d_v, bt, axis=1)
                    T.tile.mul(v_ub, v_ub, bt2d_v)
                    # bf16 hi/lo split of beta*v (A stays bf16: exact operand)
                    T.copy(v_ub, vb_hi_ub)
                    T.copy(vb_hi_ub, vb_hi_f32)
                    T.tile.sub(vb_lo_f32, v_ub, vb_hi_f32)
                    T.copy(vb_lo_f32, vb_lo_ub)
                    T.copy(vb_hi_ub, vb_hi_l1)
                    T.copy(vb_lo_ub, vb_lo_l1)
                    T.gemm_v0(A_l1, vb_hi_l1, u_frag, init=True)
                    T.gemm_v0(A_l1, vb_lo_l1, u_frag, init=False)
                    # L0C -> GM staged through UB with explicit fp32->bf16 cast
                    T.copy(u_frag, u_ub)
                    T.copy(u_ub, u_half)
                    T.copy(u_half, U[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV])

            else:
                for i_v in T.serial(n_blk_v):
                    T.copy(V[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV], v_half)
                    T.copy(v_half, v_ub)  # bf16 -> fp32
                    # row-scalar broadcast (Broadcast DMA + one full-tile mul)
                    T.tile.broadcast(bt2d_v, bt, axis=1)
                    T.tile.mul(v_ub, v_ub, bt2d_v)
                    # bf16 hi/lo split of beta*v (A stays bf16: exact operand)
                    T.copy(v_ub, vb_hi_ub)
                    T.copy(vb_hi_ub, vb_hi_f32)
                    T.tile.sub(vb_lo_f32, v_ub, vb_hi_f32)
                    T.copy(vb_lo_f32, vb_lo_ub)
                    T.copy(vb_hi_ub, vb_hi_l1)
                    T.copy(vb_lo_ub, vb_lo_l1)
                    T.gemm_v0(A_l1, vb_hi_l1, u_frag, init=True)
                    T.gemm_v0(A_l1, vb_lo_l1, u_frag, init=False)
                    # L0C -> GM staged through UB with explicit fp32->bf16 cast
                    T.copy(u_frag, u_ub)
                    T.copy(u_ub, u_half)
                    T.copy(u_half, U[bb, s0 : s0 + BS, bh, i_v * bDV : (i_v + 1) * bDV])

            # ---- w + kg path, DK block loop ----
            bt2d_k = T.alloc_shared([BS, bDK], "float32")
            k_half = T.alloc_shared([BS, bDK], "bfloat16")
            k_ub = T.alloc_shared([BS, bDK], "float32")
            g_ub = T.alloc_shared([BS, bDK], "float32")
            gL_ub = T.alloc_shared([BS, bDK], "float32")
            gexp_ub = T.alloc_shared([BS, bDK], "float32")
            kbg_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_hi_ub = T.alloc_shared([BS, bDK], "bfloat16")
            kbg_hi_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_lo_f32 = T.alloc_shared([BS, bDK], "float32")
            kbg_lo_ub = T.alloc_shared([BS, bDK], "bfloat16")
            kbg_hi_l1 = T.alloc_shared([BS, bDK], "bfloat16")
            kbg_lo_l1 = T.alloc_shared([BS, bDK], "bfloat16")
            w_frag = T.alloc_fragment([BS, bDK], "float32")
            w_ub = T.alloc_shared([BS, bDK], "float32")
            w_half = T.alloc_shared([BS, bDK], "bfloat16")
            gn_ub = T.alloc_shared([bDK], "float32")
            gn2d_ub = T.alloc_shared([BS, bDK], "float32")
            kg_ub = T.alloc_shared([BS, bDK], "float32")
            kg_half = T.alloc_shared([BS, bDK], "bfloat16")

            for i_k in T.serial(n_blk_k):
                T.copy(K[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK], k_half)
                T.copy(k_half, k_ub)  # bf16 -> fp32
                T.copy(G[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK], g_ub)
                T.tile.mul(gL_ub, g_ub, LN2)
                T.tile.exp(gexp_ub, gL_ub)
                # row-scalar broadcast + full-tile mul: kbg = k * beta * 2^g
                T.tile.broadcast(bt2d_k, bt, axis=1)
                T.tile.mul(kbg_f32, k_ub, bt2d_k)
                T.tile.mul(kbg_f32, kbg_f32, gexp_ub)
                # bf16 hi/lo split of K_bg
                T.copy(kbg_f32, kbg_hi_ub)
                T.copy(kbg_hi_ub, kbg_hi_f32)
                T.tile.sub(kbg_lo_f32, kbg_f32, kbg_hi_f32)
                T.copy(kbg_lo_f32, kbg_lo_ub)
                T.copy(kbg_hi_ub, kbg_hi_l1)
                T.copy(kbg_lo_ub, kbg_lo_l1)
                T.gemm_v0(A_l1, kbg_hi_l1, w_frag, init=True)
                T.gemm_v0(A_l1, kbg_lo_l1, w_frag, init=False)
                T.copy(w_frag, w_ub)
                T.copy(w_ub, w_half)
                T.copy(w_half, W[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK])
                # kg = k * 2^(g_n - g): column broadcast via Broadcast DMA
                # + full-tile 2D chain
                T.copy(G[bb, s0 + BS - 1, bh, i_k * bDK : (i_k + 1) * bDK], gn_ub)
                T.tile.mul(gn_ub, gn_ub, LN2)
                T.tile.broadcast(gn2d_ub, gn_ub, axis=0)
                T.tile.sub(gn2d_ub, gn2d_ub, gL_ub)
                T.tile.exp(gn2d_ub, gn2d_ub)
                T.tile.mul(kg_ub, k_ub, gn2d_ub)
                T.copy(kg_ub, kg_half)
                T.copy(kg_half, KG[bb, s0 : s0 + BS, bh, i_k * bDK : (i_k + 1) * bDK])

    return main


def wy_fast(k, v, beta, gk, A, chunk_size=64, use_kg=True):
    """fwd host API. k/v/beta/A bf16, gk fp32 -> (w, u, kg) bf16.

    Only use_kg=True is implemented (kg output always produced); the
    parameter is kept for interface parity.
    """
    assert use_kg, "use_kg=False is outside the supported domain"
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    _check_shape(B, S, H, DK, DV, chunk_size)
    _check_dtype(k, v, beta, gk, A)
    beta_flat = beta.view(B, S * H)

    kernel = wy_fast_fwd(B, S, H, DK, DV, chunk_size)
    w, u, kg = kernel(k, v, beta_flat, gk, A)
    # no internal synchronize (the benchmark harness owns timing)
    return w, u, kg


__all__ = ["wy_fast", "wy_fast_fwd", "PASS_CONFIGS", "LN2"]
