"""fla_chunk_intra: KDA intra-chunk fwd (fused inter + solve_tril) + bwd on
Ascend 910B3 (Developer mode, threads=1) -- full fp32-direct GEMM chain
(upstream Catlass v2.2.0 fixed the fp32 gemm_v0 operand corruption).

Semantics follow the upstream tilelang KDA intra-chunk kernels
(examples/kda/FLA_KDA/fla_chunk_intra.py, Triton/FLA reference).

fwd (fla_chunk_intra_fwd_inter_solve_fused), per (chunk, bh):
  * anchor-free super-GEMM: the per-s2 anchors cancel inside every product,
    so three full-width fp32 operands serve all 6 off-diagonal blocks
    (Q~ = q*2^g, ktp = k*2^g, K~ = k*2^-g):
        Aqk  = scale * Q~ @ K~^T ;   Akkbp' = ktp @ K~^T
    Akkbp = -(beta row) * Akkbp' (sign + beta folded in the fp32 V drain),
    staged transposed (T.tile.transpose) for the T1 consumer.
  * 4 diagonal forward substitutions Ai_ss = (I + strict_tril(A_s))^{-1}
    (pure-V row recursion).
  * merged block inverse: G = AiDiag @ Akkbp; Y = AiDiag + G2@AiDiag;
    Ai = Y + G@Y  (equivalent to (I+G)(I+G^2) D^{-1}).
  * outputs bf16; Aqk diagonal + block-upper-tri explicitly 0.

bwd (fla_chunk_intra_bwd_intra), mid-anchor super-GEMM (anchor a =
g[2*BC, :]): the per-s anchors cancel inside the post-scaled sums, so one
shared operand per matrix role serves all 4 sub-chunk blocks; the
sequential per-column loops of the upstream (B)/(E) steps become masked
GEMMs (mask depends only on (i, j)):
    dq2_pre = MdA @ KT ;  dk2_pre = MdK @ KT      (T1)
    dkt_pre = MdA^T @ Q~ + MdK^T @ KB~            (T2)
    dq2 = ea*dq2_pre + dq ;  dk2 = dk2b + dk + eam*dkt ;
    dg2 = q*(ea*dq2_pre) + (dk2b - eam*dkt)*k + dg
        (ea = 2^(g-a) row-wise, eam = 2^(a-g); dk2b = ea*dk2_pre*beta)
Host post-processing (db2.sum(0)+db, reverse chunk-local cumsum of dg2)
stays with the caller (upstream kernel/test boundary).

Implementation notes (Ascend toolchain):
  * fp32 gemm_v0 is used only in the two verified forms -- T1
    (transpose_B=True, A[M,K] @ B[N,K]^T) and T2 (transpose_A=True,
    A[K,M]^T @ B[K,N]); fp32 with transpose_B=False is still corrupted
    upstream, so every former A@B-form gemm is re-expressed via
    T.tile.transpose staging (Akkbp^T, G^T, KTT; 16-multiple shapes).
  * Numerical range (fwd anchor-free factorization): the intermediate
    K~ = k * 2^(-g) carries the FULL chunk decay (upstream anchors
    per sub-chunk span only 16 tokens). fp32 overflow of K~ requires a
    cumulative chunk decay beyond ~125 log2 (per-token < -2.0); the
    contractual random test distribution (chunk-local cumsum of
    logsigmoid(randn)) measures a worst-case depth of -72 log2 --
    ~54 doublings of headroom, an EMPIRICAL bound of the test
    distribution, not a guarantee for arbitrary inputs. Written
    outputs are bounded regardless (i > j => 2^(g_i - g_j) <= 1);
    only the discarded upper-block products grow with the decay.
  * The C/V combine allows one straight-line C segment (or one Pipelined
    body) per kernel: fwd is split k_inter -> k_subst -> k_g -> k_g2 ->
    k_y -> k_ai with fp32 GM workspaces; bwd is k_stage (pure-V staging) +
    k_gemm (Pipelined(2, num_stages=1) C/V body over the DK halves).
  * fwd solve-chain kernels use a fixed-core striped task loop (CORE_EFF
    cores, task = cid + t*CORE_EFF, past-GRID iterations idempotently
    recompute cid) with per-core L2 operand rings, non-workspace result
    relays and manual alternating FIX flags (1-late drain) so C(j+1)
    overlaps produce(j)/drain(j).
  * exp2(x) = exp(x*ln2); [B,S,H] beta loads use the flat-view span +
    arith_progression + reinterpretcast + tile.gather chain (sub-32B
    strided DMA is unreliable); loop-carried reduces use clear=True +
    T.tile.add (the clear=False in-loop merge is a toolchain bug).
  * Cross-core ffts flags are limited to ~11 usable slots (CANN GetffstMsg
    masks the id with 0xf): the whole operator stays within budget via the
    kernel-boundary V->C sync (bwd) and manual FIX flags (fwd).
  * The @T.prim_func body is TVM-AST parsed (no Python lists / helper
    calls inside kernels); gemm operands are whole L1 buffers (the zN
    layout is consumer-templated); 0 x NaN = NaN crosses gemm operands,
    so every workspace is written deterministically.
"""

import math
import numbers

import tilelang
import torch
from tilelang import language as T

# 2^g is computed as exp(g * ln2): exp2 has no Ascend backend mapping.
LN2 = 0.6931471805599453

# fixed-core grid ceiling (Ascend 910B3 AI cores) and relay slot ring depth
# (>= 2: cube lag bound 1 + margin) -- inter-sibling recipe.
CORE_NUM = 20
NSLOT = 4

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


def _pick_bk(dim: int) -> int:
    """Block size forcing EXACTLY 2 Pipelined iterations (toolchain: extent 1
    crashes codegen, extent >= 3 corrupts the double-buffer wrap)."""
    blk = dim // 2
    if dim % 2 == 0 and blk in (32, 48, 64):
        return blk
    raise ValueError(
        f"DK={dim} unsupported: the Ascend Pipelined body requires exactly 2"
        " iterations, so DK must be one of {{64, 96, 128}}"
        " (documented limitation)"
    )


# ============================================================================
# fwd kernel 1: off-diagonal Aqk / Akkbp' super-GEMMs (BK = DK).
# The per-s2 anchors cancel inside every product, so 3 full-width fp32
# operands feed the gemms; Aqk writes the 6 block-lower blocks (the rest
# staged 0) and Akkbp carries the -beta row scale in the fp32 V drain.
# FIXED-CORE striped task loop: produce(V) -> C -> drain(V, 1-late) with
# per-core L2 operand rings, non-workspace result relays and a manual
# alternating FIX flag, so C(j+1) overlaps produce(j)/drain(j).  The drain
# assembles Akkbp zero-filled [64,64] fp32, transposes it and writes it
# whole as Akkbp^T (the T1 consumer's B-side [N, K] layout).
# ============================================================================
@tilelang.jit(
    out_idx=[4],
    workspace_idx=[6, 7, 8, 9, 10],
    pass_configs=PASS_CONFIGS,
)
def fla_chunk_intra_fwd_k_inter(B, S, H, DK, chunk_size=64, sub_chunk_size=16, scale=1.0):
    BS = chunk_size
    BC = sub_chunk_size
    NT = S // BS
    GRID = NT * B * H
    BK = DK
    # fixed-core striped decomposition (inter R1-iter2 recipe)
    CORE_EFF = min(CORE_NUM, GRID)
    BASE = GRID // CORE_EFF
    L = BASE + 2  # produce t + drain t-1 for t in [0, BASE], + drain tail
    WS_A = (CORE_EFF, NSLOT, BS - BC, BK)
    WS_B = (CORE_EFF, NSLOT, BS, BK)
    WS_R = (CORE_EFF, NSLOT, BS - BC, BS)

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        K: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        GK: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "bfloat16"),  # type: ignore
        Aqk: T.Tensor((B, S, H, BS), "bfloat16"),  # type: ignore
        AkkbpT: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        workspace_1: T.Tensor(WS_A, "float32"),  # type: ignore  # Q~ (48, BK)
        workspace_2: T.Tensor(WS_A, "float32"),  # type: ignore  # ktp (48, BK)
        workspace_3: T.Tensor(WS_B, "float32"),  # type: ignore  # K~ (64, BK)
        aqk_relay: T.Tensor(WS_R, "float32"),  # type: ignore
        akk_relay: T.Tensor(WS_R, "float32"),  # type: ignore
    ):
        with T.Kernel(CORE_EFF, threads=1, is_npu=True) as (cid):
            # ---- fragments (L0C; per-task, reused every iteration) ----
            frag_aqk = T.alloc_fragment([BS - BC, BS], "float32")
            frag_akk = T.alloc_fragment([BS - BC, BS], "float32")
            # ---- L1 operands (per-task, reused; whole-buffer, zN rule) ----
            qt_l1 = T.alloc_shared([BS - BC, BK], "float32")
            kta_l1 = T.alloc_shared([BS - BC, BK], "float32")
            kt_l1 = T.alloc_shared([BS, BK], "float32")
            # ---- produce-side fp32 domain ----
            k_half = T.alloc_shared([BS, BK], "bfloat16")
            k_f = T.alloc_shared([BS, BK], "float32")
            g_f = T.alloc_shared([BS, BK], "float32")
            q_half = T.alloc_shared([BS - BC, BK], "bfloat16")
            q_f = T.alloc_shared([BS - BC, BK], "float32")
            beta_tile = T.alloc_shared([(BS - BC) * H], "bfloat16")
            off_i32 = T.alloc_shared([BS - BC], "int32")
            off_u32 = T.alloc_shared([BS - BC], "uint32")
            bt_bf = T.alloc_shared([BS - BC], "bfloat16")
            e_f = T.alloc_shared([BS - BC, BK], "float32")
            # ---- dedicated relay sources (name-keyed relay sites, G2) ----
            qt_rel = T.alloc_shared([BS - BC, BK], "float32")
            kta_rel = T.alloc_shared([BS - BC, BK], "float32")
            kt_rel = T.alloc_shared([BS, BK], "float32")
            # ---- bet ring (the only loop-carried V state; 1-late drain) ----
            bet_ring = T.alloc_shared((NSLOT, BS - BC), "float32")
            bet_v = T.alloc_shared([BS - BC], "float32")
            # ---- drain-side (epilogue) buffers ----
            aqk_f32 = T.alloc_shared([BS - BC, BS], "float32")
            aqk_bf = T.alloc_shared([BS - BC, BS], "bfloat16")
            aqk_st = T.alloc_shared([BS, BS], "bfloat16")
            akk_f32 = T.alloc_shared([BS - BC, BS], "float32")
            bcol2d = T.alloc_shared([BS - BC, BS], "float32")
            akk_st = T.alloc_shared([BS, BS], "float32")
            akbpT_ub = T.alloc_shared([BS, BS], "float32")

            # ---- head-set (G18: FIRST statement of the prologue; primes
            # the j=0 drain wait -- drain(0) waits the flag of iteration -1
            # which never ran; the one-time set keeps the pairing balanced) --
            T.set_cross_flag("FIX", 41)

            # ============ single uniform produce + C + drain loop ============
            for j in T.serial(L):
                tid_p = cid + j * CORE_EFF
                pt = T.if_then_else(tid_p < GRID, tid_p, cid)  # redo past GRID
                tid_d = cid + (j - 1) * CORE_EFF
                dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                slot = j % NSLOT
                dslot = (j + NSLOT - 1) % NSLOT

                # ================= produce task pt (slot) =================
                bs = pt % NT
                bbh = pt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                T.copy(K[bb, s0 : s0 + BS, bh, 0:BK], k_half)
                T.copy(k_half, k_f)
                T.copy(GK[bb, s0 : s0 + BS, bh, 0:BK], g_f)
                T.copy(Q[bb, s0 + BC : s0 + BS, bh, 0:BK], q_half)
                T.copy(q_half, q_f)
                # beta gather chain (bf16 variant; rows 16..64)
                T.copy(BetaFlat[bb, (s0 + BC) * H : (s0 + BS) * H], beta_tile)
                T.tile.arith_progression(off_i32, bh * 2, H * 2)
                T.reinterpretcast(off_u32, off_i32, "uint32_t")
                T.tile.gather(bt_bf, beta_tile, off_u32, 0)
                T.copy(bt_bf, bet_ring[slot, 0 : BS - BC])
                # Q~ = q * 2^g in q_f; e_f then reused IN PLACE as ktp = k*2^g
                T.tile.mul(e_f, g_f[BC:BS, 0:BK], LN2)
                T.tile.exp(e_f, e_f)
                T.tile.mul(q_f, q_f, e_f)
                T.tile.mul(e_f, e_f, k_f[BC:BS, 0:BK])
                # e_minus in place on g_f, then K~ = k * 2^-g in k_f
                T.tile.mul(g_f, g_f, -LN2)
                T.tile.exp(g_f, g_f)
                T.tile.mul(k_f, k_f, g_f)
                # fp32 operands -> dedicated relay sources -> L2 ring
                T.copy(q_f, qt_rel)
                T.copy(e_f, kta_rel)
                T.copy(k_f, kt_rel)
                T.copy(qt_rel, workspace_1[cid, slot, 0 : BS - BC, 0:BK])
                T.copy(kta_rel, workspace_2[cid, slot, 0 : BS - BC, 0:BK])
                T.copy(kt_rel, workspace_3[cid, slot, 0:BS, 0:BK])

                # ============ C: consume slot, 2 fp32 gemm_v0 (T1) ============
                T.copy(workspace_1[cid, slot, 0 : BS - BC, 0:BK], qt_l1)
                T.copy(workspace_2[cid, slot, 0 : BS - BC, 0:BK], kta_l1)
                T.copy(workspace_3[cid, slot, 0:BS, 0:BK], kt_l1)
                T.gemm_v0(qt_l1, kt_l1, frag_aqk, transpose_B=True, init=True)
                T.gemm_v0(kta_l1, kt_l1, frag_akk, transpose_B=True, init=True)
                # result relays + MANUAL alternating flag (a single auto
                # FIFO ID would lock-step the two cores)
                T.copy(frag_aqk, aqk_relay[cid, slot, 0 : BS - BC, 0:BS])
                T.copy(frag_akk, akk_relay[cid, slot, 0 : BS - BC, 0:BS])
                T.set_cross_flag("FIX", 40 + j % 2)

                # ================= drain task dt (slot dslot) =================
                bs = dt % NT
                bbh = dt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                # 1-late: this drain reads task j-1's relays, so it waits the
                # flag the Cube side raised at iteration j-1
                # (pairing: wait 40+(j+1)%2 <-> set 40+(j-1)%2)
                T.wait_cross_flag(40 + (j + 1) % 2, "V")
                T.copy(aqk_relay[cid, dslot, 0 : BS - BC, 0:BS], aqk_f32)
                T.copy(akk_relay[cid, dslot, 0 : BS - BC, 0:BS], akk_f32)
                # Aqk: scale, cast, zero-filled staging, single block write
                T.tile.mul(aqk_f32, aqk_f32, scale)
                T.copy(aqk_f32, aqk_bf)
                T.tile.fill(aqk_st, 0.0)
                T.copy(aqk_bf[0:BC, 0:BC], aqk_st[BC : 2 * BC, 0:BC])
                T.copy(aqk_bf[BC : 2 * BC, 0:BC], aqk_st[2 * BC : 3 * BC, 0:BC])
                T.copy(aqk_bf[BC : 2 * BC, BC : 2 * BC], aqk_st[2 * BC : 3 * BC, BC : 2 * BC])
                T.copy(aqk_bf[2 * BC : 3 * BC, 0:BC], aqk_st[3 * BC : 4 * BC, 0:BC])
                T.copy(aqk_bf[2 * BC : 3 * BC, BC : 2 * BC], aqk_st[3 * BC : 4 * BC, BC : 2 * BC])
                T.copy(aqk_bf[2 * BC : 3 * BC, 2 * BC : 3 * BC], aqk_st[3 * BC : 4 * BC, 2 * BC : 3 * BC])
                T.copy(aqk_st, Aqk[bb, s0 : s0 + BS, bh, 0:BS])
                # Akkbp = -(beta row) * frag: fp32 row scale from the bet
                # ring, then the zero-filled [64,64] assembly (rows 0..16 are
                # the fill's zeros -- G13 NaN guard survives the transpose)
                # and the T.tile.transpose staging -> Akkbp^T fp32 ws
                T.copy(bet_ring[dslot, 0 : BS - BC], bet_v)
                T.tile.broadcast(bcol2d, bet_v, axis=1)
                T.tile.mul(akk_f32, akk_f32, bcol2d)
                T.tile.mul(akk_f32, akk_f32, -1.0)
                T.tile.fill(akk_st, 0.0)
                T.copy(akk_f32[0:BC, 0:BC], akk_st[BC : 2 * BC, 0:BC])
                T.copy(akk_f32[BC : 2 * BC, 0 : 2 * BC], akk_st[2 * BC : 3 * BC, 0 : 2 * BC])
                T.copy(akk_f32[2 * BC : 3 * BC, 0 : 3 * BC], akk_st[3 * BC : 4 * BC, 0 : 3 * BC])
                T.tile.transpose(akbpT_ub, akk_st)
                T.copy(akbpT_ub, AkkbpT[bb, s0 : s0 + BS, bh, 0:BS])

    return main


# ============================================================================
# fwd kernel 2a: the 4 diagonal forward substitutions -> AiDiag fp32 ws
# (pure Vector; the consumer GEMM kernel reads the ws directly GM->L1).
# ============================================================================
@tilelang.jit(pass_configs=PASS_CONFIGS)
def fla_chunk_intra_fwd_k_subst(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    BS = chunk_size
    BC = sub_chunk_size
    NT = S // BS
    GRID = NT * B * H

    @T.prim_func
    def main(
        Akk_diag: T.Tensor((B, S, H, BC), "float32"),  # type: ignore
        Mneg: T.Tensor((BC, BC), "float32"),  # type: ignore
        Meye: T.Tensor((BC, BC), "float32"),  # type: ignore
        AiDiag: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % NT
            bbh = cid // NT
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            ad_f = T.alloc_shared([BS, BC], "float32")
            mneg = T.alloc_shared([BC, BC], "float32")
            meye = T.alloc_shared([BC, BC], "float32")
            ad_s = T.alloc_shared([BC, BC], "float32")
            a_row = T.alloc_shared([BC], "float32")
            a_row2d = T.alloc_shared([BC, BC], "float32")
            tmp = T.alloc_shared([BC, BC], "float32")
            red = T.alloc_shared([BC], "float32")
            a_new = T.alloc_shared([BC], "float32")
            aid_st = T.alloc_shared([BS, BS], "float32")
            ai_s0 = T.alloc_shared([BC, BC], "float32")
            ai_s1 = T.alloc_shared([BC, BC], "float32")
            ai_s2 = T.alloc_shared([BC, BC], "float32")
            ai_s3 = T.alloc_shared([BC, BC], "float32")

            # ==== 4 forward substitutions (serialized; the chains have real
            # row-to-row RAW dependencies -- rolled-back ILP experiment) ====
            T.copy(Akk_diag[bb, s0 : s0 + BS, bh, 0:BC], ad_f)
            T.copy(Mneg, mneg)
            T.copy(Meye, meye)
            # s = 0: rows 0..15 of ad_f; N = A * Mneg; row recursion 2..15
            T.copy(ad_f[0:BC, 0:BC], ad_s)
            T.tile.mul(ai_s0, ad_s, mneg)
            for i in T.serial(2, BC):
                T.copy(ai_s0[i, 0:BC], a_row)
                T.tile.broadcast(a_row2d, a_row, axis=1)
                T.tile.mul(tmp, a_row2d, ai_s0)
                T.reduce_sum(tmp, red, dim=0, clear=True)
                T.tile.add(a_new, a_row, red)
                T.copy(a_new, ai_s0[i, 0:BC])
            # s = 1: rows 16..31
            T.copy(ad_f[BC : 2 * BC, 0:BC], ad_s)
            T.tile.mul(ai_s1, ad_s, mneg)
            for i in T.serial(2, BC):
                T.copy(ai_s1[i, 0:BC], a_row)
                T.tile.broadcast(a_row2d, a_row, axis=1)
                T.tile.mul(tmp, a_row2d, ai_s1)
                T.reduce_sum(tmp, red, dim=0, clear=True)
                T.tile.add(a_new, a_row, red)
                T.copy(a_new, ai_s1[i, 0:BC])
            # s = 2: rows 32..47
            T.copy(ad_f[2 * BC : 3 * BC, 0:BC], ad_s)
            T.tile.mul(ai_s2, ad_s, mneg)
            for i in T.serial(2, BC):
                T.copy(ai_s2[i, 0:BC], a_row)
                T.tile.broadcast(a_row2d, a_row, axis=1)
                T.tile.mul(tmp, a_row2d, ai_s2)
                T.reduce_sum(tmp, red, dim=0, clear=True)
                T.tile.add(a_new, a_row, red)
                T.copy(a_new, ai_s2[i, 0:BC])
            # s = 3: rows 48..63
            T.copy(ad_f[3 * BC : 4 * BC, 0:BC], ad_s)
            T.tile.mul(ai_s3, ad_s, mneg)
            for i in T.serial(2, BC):
                T.copy(ai_s3[i, 0:BC], a_row)
                T.tile.broadcast(a_row2d, a_row, axis=1)
                T.tile.mul(tmp, a_row2d, ai_s3)
                T.reduce_sum(tmp, red, dim=0, clear=True)
                T.tile.add(a_new, a_row, red)
                T.copy(a_new, ai_s3[i, 0:BC])

            # ==== AiDiag staging: block-diag(I + loop result), single fp32
            # full [64,64] write (zero off-diagonal blocks deterministic) ====
            T.tile.fill(aid_st, 0.0)
            T.copy(meye, ad_s)
            T.tile.add(ad_s, ad_s, ai_s0)
            T.copy(ad_s, aid_st[0:BC, 0:BC])
            T.copy(meye, ad_s)
            T.tile.add(ad_s, ad_s, ai_s1)
            T.copy(ad_s, aid_st[BC : 2 * BC, BC : 2 * BC])
            T.copy(meye, ad_s)
            T.tile.add(ad_s, ad_s, ai_s2)
            T.copy(ad_s, aid_st[2 * BC : 3 * BC, 2 * BC : 3 * BC])
            T.copy(meye, ad_s)
            T.tile.add(ad_s, ad_s, ai_s3)
            T.copy(ad_s, aid_st[3 * BC : 4 * BC, 3 * BC : 4 * BC])
            T.copy(aid_st, AiDiag[bb, s0 : s0 + BS, bh, 0:BS])

    return main


# ============================================================================
# fwd kernel 2b: G = AiDiag @ Akkbp (T1: A = AiDiag, B = Akkbp^T).
# FIXED-CORE task loop, three segments per iteration: produce(V) pushes
# AiDiag[pt] into the L2 operand ring (auto-FIFO relay doubles as the AIC
# throttle); C(j) reads ring->L1 + AkkbpT direct GM->L1, runs the fp32 gemm
# and ships the frag through a non-workspace result relay + manual FIX
# flag; drain(j-1) reads the relay 1-late and writes G plus its transpose
# GT (the G^T@G^T consumer makes the dual materialise mathematically
# required).
# ============================================================================
@tilelang.jit(
    workspace_idx=[4, 5],
    pass_configs=PASS_CONFIGS,
)
def fla_chunk_intra_fwd_k_g(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    BS = chunk_size
    NT = S // BS
    GRID = NT * B * H
    # fixed-core striped decomposition (k_inter recipe)
    CORE_EFF = min(CORE_NUM, GRID)
    BASE = GRID // CORE_EFF
    L = BASE + 2  # produce t + drain t-1 for t in [0, BASE], + drain tail
    WS_OP = (CORE_EFF, NSLOT, BS, BS)
    WS_R = (CORE_EFF, NSLOT, BS, BS)

    @T.prim_func
    def main(
        AkkbpT: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        AiDiag: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        G: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        GT: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        workspace_1: T.Tensor(WS_OP, "float32"),  # type: ignore  # AiDiag ring
        grelay_1: T.Tensor(WS_R, "float32"),  # type: ignore  # G result relay
    ):
        with T.Kernel(CORE_EFF, threads=1, is_npu=True) as (cid):
            # ---- L1 operands (per-task, reused; whole-buffer, zN rule) ----
            aid_l1 = T.alloc_shared([BS, BS], "float32")
            akbpt_l1 = T.alloc_shared([BS, BS], "float32")
            # ---- fragments (L0C; per-task, reused every iteration) ----
            g_frag = T.alloc_fragment([BS, BS], "float32")
            # ---- produce-side dedicated relay source (G2: name-keyed) ----
            aid_rel = T.alloc_shared([BS, BS], "float32")
            # ---- drain-side buffers ----
            g_ub = T.alloc_shared([BS, BS], "float32")
            gt_ub = T.alloc_shared([BS, BS], "float32")

            # ---- head-set (G18: prologue FIRST statement; primes the j=0
            # drain wait -- the one-time set keeps the flag pairing
            # balanced for the never-run iteration -1) ----
            T.set_cross_flag("FIX", 41)

            for j in T.serial(L):
                tid_p = cid + j * CORE_EFF
                pt = T.if_then_else(tid_p < GRID, tid_p, cid)  # redo past GRID
                tid_d = cid + (j - 1) * CORE_EFF
                dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                slot = j % NSLOT
                dslot = (j + NSLOT - 1) % NSLOT

                # ================= produce task pt (V) =================
                bs = pt % NT
                bbh = pt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                # AiDiag -> UB -> L2 operand ring (dedicated relay source;
                # the ring copy is the auto FIFO relay + AIC throttle)
                T.copy(AiDiag[bb, s0 : s0 + BS, bh, 0:BS], aid_rel)
                T.copy(aid_rel, workspace_1[cid, slot, 0:BS, 0:BS])

                # ============ C: consume slot, 1 fp32 gemm_v0 (T1) ============
                T.copy(workspace_1[cid, slot, 0:BS, 0:BS], aid_l1)
                T.copy(AkkbpT[bb, s0 : s0 + BS, bh, 0:BS], akbpt_l1)
                T.gemm_v0(aid_l1, akbpt_l1, g_frag, transpose_B=True, init=True)
                # result relay: non-workspace name escapes the auto FIFO
                # pairing; manual alternating flag (pairing: wait
                # 40+(j+1)%2 <-> set 40+(j-1)%2)
                T.copy(g_frag, grelay_1[cid, slot, 0:BS, 0:BS])
                T.set_cross_flag("FIX", 40 + j % 2)

                # ================= drain task dt (V, 1-late) =================
                bs = dt % NT
                bbh = dt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                T.wait_cross_flag(40 + (j + 1) % 2, "V")
                T.copy(grelay_1[cid, dslot, 0:BS, 0:BS], g_ub)
                T.copy(g_ub, G[bb, s0 : s0 + BS, bh, 0:BS])
                T.tile.transpose(gt_ub, g_ub)
                T.copy(gt_ub, GT[bb, s0 : s0 + BS, bh, 0:BS])

    return main


# ============================================================================
# fwd kernel 3: G2T = G^T @ G^T = (G @ G)^T (T2: A = G so A^T = G^T, B =
# GT).  Stored transposed so k_y runs the T2 form on it (A = G2T).  Same
# fixed-core produce/C/drain structure as k_g.
# ============================================================================
@tilelang.jit(
    workspace_idx=[3, 4],
    pass_configs=PASS_CONFIGS,
)
def fla_chunk_intra_fwd_k_g2(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    BS = chunk_size
    NT = S // BS
    GRID = NT * B * H
    # fixed-core striped decomposition (k_inter recipe)
    CORE_EFF = min(CORE_NUM, GRID)
    BASE = GRID // CORE_EFF
    L = BASE + 2
    WS_OP = (CORE_EFF, NSLOT, BS, BS)
    WS_R = (CORE_EFF, NSLOT, BS, BS)

    @T.prim_func
    def main(
        G: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        GT: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        G2T: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        workspace_1: T.Tensor(WS_OP, "float32"),  # type: ignore  # G ring
        g2relay_1: T.Tensor(WS_R, "float32"),  # type: ignore  # G2T result relay
    ):
        with T.Kernel(CORE_EFF, threads=1, is_npu=True) as (cid):
            # ---- L1 operands (per-task, reused; whole-buffer, zN rule) ----
            g_l1 = T.alloc_shared([BS, BS], "float32")
            gt_l1 = T.alloc_shared([BS, BS], "float32")
            # ---- fragments (L0C; per-task, reused every iteration) ----
            g2t_frag = T.alloc_fragment([BS, BS], "float32")
            # ---- produce-side dedicated relay source (G2: name-keyed) ----
            g_rel = T.alloc_shared([BS, BS], "float32")
            # ---- drain-side buffers ----
            g2t_ub = T.alloc_shared([BS, BS], "float32")

            # ---- head-set (G18: prologue FIRST statement) ----
            T.set_cross_flag("FIX", 41)

            for j in T.serial(L):
                tid_p = cid + j * CORE_EFF
                pt = T.if_then_else(tid_p < GRID, tid_p, cid)
                tid_d = cid + (j - 1) * CORE_EFF
                dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                slot = j % NSLOT
                dslot = (j + NSLOT - 1) % NSLOT

                # ================= produce task pt (V) =================
                bs = pt % NT
                bbh = pt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                # G -> UB -> L2 operand ring (dedicated relay source)
                T.copy(G[bb, s0 : s0 + BS, bh, 0:BS], g_rel)
                T.copy(g_rel, workspace_1[cid, slot, 0:BS, 0:BS])

                # ============ C: consume slot, 1 fp32 gemm_v0 (T2) ============
                T.copy(workspace_1[cid, slot, 0:BS, 0:BS], g_l1)
                T.copy(GT[bb, s0 : s0 + BS, bh, 0:BS], gt_l1)
                T.gemm_v0(g_l1, gt_l1, g2t_frag, transpose_A=True, init=True)
                # result relay: non-workspace name escapes the auto FIFO
                T.copy(g2t_frag, g2relay_1[cid, slot, 0:BS, 0:BS])
                T.set_cross_flag("FIX", 40 + j % 2)

                # ================= drain task dt (V, 1-late) =================
                bs = dt % NT
                bbh = dt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                T.wait_cross_flag(40 + (j + 1) % 2, "V")
                T.copy(g2relay_1[cid, dslot, 0:BS, 0:BS], g2t_ub)
                T.copy(g2t_ub, G2T[bb, s0 : s0 + BS, bh, 0:BS])

    return main


# ============================================================================
# fwd kernel 4: Y = AiDiag + G2 @ AiDiag (T2: A = G2T so A^T = G2, B =
# AiDiag).  The I+ folds into the V drain as an exact fp32 add of the
# DRAINED task.  Same fixed-core produce/C/drain structure as k_g.
# ============================================================================
@tilelang.jit(
    workspace_idx=[3, 4],
    pass_configs=PASS_CONFIGS,
)
def fla_chunk_intra_fwd_k_y(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    BS = chunk_size
    NT = S // BS
    GRID = NT * B * H
    # fixed-core striped decomposition (k_inter recipe)
    CORE_EFF = min(CORE_NUM, GRID)
    BASE = GRID // CORE_EFF
    L = BASE + 2
    WS_OP = (CORE_EFF, NSLOT, BS, BS)
    WS_R = (CORE_EFF, NSLOT, BS, BS)

    @T.prim_func
    def main(
        G2T: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        AiDiag: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Y: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        workspace_1: T.Tensor(WS_OP, "float32"),  # type: ignore  # G2T ring
        yrelay_1: T.Tensor(WS_R, "float32"),  # type: ignore  # Y result relay
    ):
        with T.Kernel(CORE_EFF, threads=1, is_npu=True) as (cid):
            # ---- L1 operands (per-task, reused; whole-buffer, zN rule) ----
            g2t_l1 = T.alloc_shared([BS, BS], "float32")
            aid_l1 = T.alloc_shared([BS, BS], "float32")
            # ---- fragments (L0C; per-task, reused every iteration) ----
            y_frag = T.alloc_fragment([BS, BS], "float32")
            # ---- produce-side dedicated relay source (G2: name-keyed) ----
            g2t_rel = T.alloc_shared([BS, BS], "float32")
            # ---- drain-side buffers ----
            y_ub = T.alloc_shared([BS, BS], "float32")
            aid_ub = T.alloc_shared([BS, BS], "float32")

            # ---- head-set (G18: prologue FIRST statement) ----
            T.set_cross_flag("FIX", 41)

            for j in T.serial(L):
                tid_p = cid + j * CORE_EFF
                pt = T.if_then_else(tid_p < GRID, tid_p, cid)
                tid_d = cid + (j - 1) * CORE_EFF
                dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                slot = j % NSLOT
                dslot = (j + NSLOT - 1) % NSLOT

                # ================= produce task pt (V) =================
                bs = pt % NT
                bbh = pt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                # G2T -> UB -> L2 operand ring (dedicated relay source)
                T.copy(G2T[bb, s0 : s0 + BS, bh, 0:BS], g2t_rel)
                T.copy(g2t_rel, workspace_1[cid, slot, 0:BS, 0:BS])

                # ============ C: consume slot, 1 fp32 gemm_v0 (T2) ============
                T.copy(workspace_1[cid, slot, 0:BS, 0:BS], g2t_l1)
                T.copy(AiDiag[bb, s0 : s0 + BS, bh, 0:BS], aid_l1)
                T.gemm_v0(g2t_l1, aid_l1, y_frag, transpose_A=True, init=True)
                # result relay: non-workspace name escapes the auto FIFO
                T.copy(y_frag, yrelay_1[cid, slot, 0:BS, 0:BS])
                T.set_cross_flag("FIX", 40 + j % 2)

                # ============ drain task dt (V, 1-late) + I+ epilogue ========
                bs = dt % NT
                bbh = dt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                T.wait_cross_flag(40 + (j + 1) % 2, "V")
                T.copy(yrelay_1[cid, dslot, 0:BS, 0:BS], y_ub)
                T.copy(AiDiag[bb, s0 : s0 + BS, bh, 0:BS], aid_ub)
                T.tile.add(y_ub, y_ub, aid_ub)
                T.copy(y_ub, Y[bb, s0 : s0 + BS, bh, 0:BS])

    return main


# ============================================================================
# fwd kernel 5: Ai = Y + G @ Y -> bf16 Akk output (T2: A = GT so A^T = G,
# B = Y).  I+ folds into the V drain as an exact fp32 add, then a single
# full bf16 write.  Same fixed-core produce/C/drain structure as k_g.
# ============================================================================
@tilelang.jit(
    out_idx=[2],
    workspace_idx=[3, 4],
    pass_configs=PASS_CONFIGS,
)
def fla_chunk_intra_fwd_k_ai(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    BS = chunk_size
    NT = S // BS
    GRID = NT * B * H
    # fixed-core striped decomposition (k_inter recipe)
    CORE_EFF = min(CORE_NUM, GRID)
    BASE = GRID // CORE_EFF
    L = BASE + 2
    WS_OP = (CORE_EFF, NSLOT, BS, BS)
    WS_R = (CORE_EFF, NSLOT, BS, BS)

    @T.prim_func
    def main(
        GT: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Y: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        Akk: T.Tensor((B, S, H, BS), "bfloat16"),  # type: ignore
        workspace_1: T.Tensor(WS_OP, "float32"),  # type: ignore  # GT ring
        airelay_1: T.Tensor(WS_R, "float32"),  # type: ignore  # Ai result relay
    ):
        with T.Kernel(CORE_EFF, threads=1, is_npu=True) as (cid):
            # ---- L1 operands (per-task, reused; whole-buffer, zN rule) ----
            gt_l1 = T.alloc_shared([BS, BS], "float32")
            y_l1 = T.alloc_shared([BS, BS], "float32")
            # ---- fragments (L0C; per-task, reused every iteration) ----
            ai_frag = T.alloc_fragment([BS, BS], "float32")
            # ---- produce-side dedicated relay source (G2: name-keyed) ----
            gt_rel = T.alloc_shared([BS, BS], "float32")
            # ---- drain-side buffers ----
            ai_ub = T.alloc_shared([BS, BS], "float32")
            y_ub = T.alloc_shared([BS, BS], "float32")
            ai_bf = T.alloc_shared([BS, BS], "bfloat16")

            # ---- head-set (G18: prologue FIRST statement) ----
            T.set_cross_flag("FIX", 41)

            for j in T.serial(L):
                tid_p = cid + j * CORE_EFF
                pt = T.if_then_else(tid_p < GRID, tid_p, cid)
                tid_d = cid + (j - 1) * CORE_EFF
                dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                slot = j % NSLOT
                dslot = (j + NSLOT - 1) % NSLOT

                # ================= produce task pt (V) =================
                bs = pt % NT
                bbh = pt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                # GT -> UB -> L2 operand ring (dedicated relay source)
                T.copy(GT[bb, s0 : s0 + BS, bh, 0:BS], gt_rel)
                T.copy(gt_rel, workspace_1[cid, slot, 0:BS, 0:BS])

                # ============ C: consume slot, 1 fp32 gemm_v0 (T2) ============
                T.copy(workspace_1[cid, slot, 0:BS, 0:BS], gt_l1)
                T.copy(Y[bb, s0 : s0 + BS, bh, 0:BS], y_l1)
                T.gemm_v0(gt_l1, y_l1, ai_frag, transpose_A=True, init=True)
                # result relay: non-workspace name escapes the auto FIFO
                T.copy(ai_frag, airelay_1[cid, slot, 0:BS, 0:BS])
                T.set_cross_flag("FIX", 40 + j % 2)

                # ====== drain task dt (V, 1-late) + I+ epilogue + cast ======
                bs = dt % NT
                bbh = dt // NT
                bb = bbh // H
                bh = bbh % H
                s0 = bs * BS
                T.wait_cross_flag(40 + (j + 1) % 2, "V")
                T.copy(airelay_1[cid, dslot, 0:BS, 0:BS], ai_ub)
                T.copy(Y[bb, s0 : s0 + BS, bh, 0:BS], y_ub)
                T.tile.add(ai_ub, ai_ub, y_ub)
                T.copy(ai_ub, ai_bf)
                T.copy(ai_bf, Akk[bb, s0 : s0 + BS, bh, 0:BS])

    return main


# ============================================================================
# bwd kernel 1 of 2 (pure Vector, no Cube segment, no cross-core flags):
# stage every GEMM operand tile to GM scratch; the kernel boundary
# (host-ordered launches) provides the V->C synchronization.  Chunk-mid
# anchor a = g[2*BC, :] bounds every operand exponent by the half-chunk
# decay:  KT = k*2^(a-g_j) (transposed to KTT [BK,64] for the T1 B side),
# Q~ = q*2^(g_j-a), KB~ = beta_j k_j*2^(g_j-a) (T2 B sides); MdA/MdK stay
# full [64,64] Mlo-masked tiles.
# GM layouts (fp32, per (chunk, bh) program):
#   OpscrM [GRID, 2, 64, 64]: 0 = MdA, 1 = MdK
#   OpscrK [GRID, 2, BK, 64]: KTT per half (transposed staging)
#   OpscrQ [GRID, 2, 64, BK] / OpscrKB [GRID, 2, 64, BK]: per half
# ============================================================================
@tilelang.jit(pass_configs=PASS_CONFIGS)
def fla_chunk_intra_bwd_k_stage(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    BS = chunk_size
    BC = sub_chunk_size
    NT = S // BS
    GRID = NT * B * H
    BK = _pick_bk(DK)

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        K: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "float32"),  # type: ignore
        Mlo: T.Tensor((BS, BS), "float32"),  # type: ignore
        dAqk: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        dAkk: T.Tensor((B, S, H, BS), "float32"),  # type: ignore
        OpscrM: T.Tensor((GRID, 2, BS, BS), "float32"),  # type: ignore
        OpscrK: T.Tensor((GRID, 2, BK, BS), "float32"),  # type: ignore
        OpscrQ: T.Tensor((GRID, 2, BS, BK), "float32"),  # type: ignore
        OpscrKB: T.Tensor((GRID, 2, BS, BK), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % NT
            bbh = cid // NT
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            # ---- prologue buffers ----
            mlo_ub = T.alloc_shared([BS, BS], "float32")
            mda_f = T.alloc_shared([BS, BS], "float32")
            mdk_f = T.alloc_shared([BS, BS], "float32")
            beta_tile = T.alloc_shared([BS * H], "float32")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bet = T.alloc_shared([BS], "float32")
            # ---- per-half decay staging ----
            k_ub = T.alloc_shared([BS, BK], "float32")
            g_ub = T.alloc_shared([BS, BK], "float32")
            q_ub = T.alloc_shared([BS, BK], "float32")
            a_v = T.alloc_shared([BK], "float32")
            t16 = T.alloc_shared([BS, BK], "float32")
            bcol2d = T.alloc_shared([BS, BK], "float32")
            odec_f = T.alloc_shared([BS, BK], "float32")
            ktt_ub = T.alloc_shared([BK, BS], "float32")

            # ==== prologue (pure V): MdA/MdK (Mlo-masked) + beta gather ====
            T.copy(Mlo, mlo_ub)
            T.copy(dAqk[bb, s0 : s0 + BS, bh, 0:BS], mda_f)
            T.copy(dAkk[bb, s0 : s0 + BS, bh, 0:BS], mdk_f)
            T.tile.mul(mda_f, mda_f, mlo_ub)
            T.tile.mul(mdk_f, mdk_f, mlo_ub)
            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 4, H * 4)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bet, beta_tile, off_u32, 0)

            # ==== Md tiles -> OpscrM (2 whole [64,64] fp32 writes) ====
            T.copy(mda_f, OpscrM[cid, 0, 0:BS, 0:BS])
            T.copy(mdk_f, OpscrM[cid, 1, 0:BS, 0:BS])

            # ==== per-half decay operands (chunk-mid anchor a = g[2*BC, :]) ====
            for i_kk in T.serial(0, 2):
                ik0 = i_kk * BK
                ik1 = ik0 + BK
                T.copy(K[bb, s0 : s0 + BS, bh, ik0:ik1], k_ub)
                T.copy(G[bb, s0 : s0 + BS, bh, ik0:ik1], g_ub)
                T.copy(Q[bb, s0 : s0 + BS, bh, ik0:ik1], q_ub)
                T.copy(g_ub[2 * BC, 0:BK], a_v)
                # KT = k * 2^(a - g), then KTT = KT^T (transpose staging)
                T.tile.broadcast(t16, a_v, axis=0)
                T.tile.sub(t16, t16, g_ub)
                T.tile.mul(t16, t16, LN2)
                T.tile.exp(t16, t16)
                T.tile.mul(odec_f, k_ub, t16)
                T.tile.transpose(ktt_ub, odec_f)
                T.copy(ktt_ub, OpscrK[cid, i_kk, 0:BK, 0:BS])
                # ea = 2^(g - a): the shared Q~/KB~ exponent factor
                T.tile.broadcast(t16, a_v, axis=0)
                T.tile.sub(t16, g_ub, t16)
                T.tile.mul(t16, t16, LN2)
                T.tile.exp(t16, t16)
                # Q~ = q * ea
                T.tile.mul(odec_f, q_ub, t16)
                T.copy(odec_f, OpscrQ[cid, i_kk, 0:BS, 0:BK])
                # KB~ = beta * k * ea
                T.tile.mul(odec_f, k_ub, t16)
                T.tile.broadcast(bcol2d, bet, axis=1)
                T.tile.mul(odec_f, odec_f, bcol2d)
                T.copy(odec_f, OpscrKB[cid, i_kk, 0:BS, 0:BK])

    return main


# ============================================================================
# bwd kernel 2 of 2: gemms + tail.  Pipelined(2, num_stages=1) over the DK
# halves; body = one C run then one V run.
# C: GM->L1 whole-tile reads, four fp32 gemm_v0 -- dq2_pre = MdA @ KT and
# dk2_pre = MdK @ KT (T1, B = KTT), dkt_pre = MdA^T @ Q~ + MdK^T @ KB~
# (T2); the 3 results go L0C->GM directly (Fragscr) + FIX flag 9+i_kk%2.
# V: waits the flag, reads the frags back and runs the corrected tail with
# the shared post-scales ea = 2^(g-a) / eam = 2^(a-g), output writes and
# db_acc accumulation.  Fragscr slots (per (cid, half)): 0=dq2, 1=dk2,
# 2=dkt; cross-core flag budget stays at 2 IDs (9, 10).
# ============================================================================
@tilelang.jit(out_idx=[16, 17, 18], pass_configs=PASS_CONFIGS)
def fla_chunk_intra_bwd_k_gemm(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    BS = chunk_size
    BC = sub_chunk_size
    NT = S // BS
    GRID = NT * B * H
    BK = _pick_bk(DK)

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        K: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        G: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        BetaFlat: T.Tensor((B, S * H), "float32"),  # type: ignore
        dq: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dk: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dg: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        OpscrM: T.Tensor((GRID, 2, BS, BS), "float32"),  # type: ignore
        OpscrK: T.Tensor((GRID, 2, BK, BS), "float32"),  # type: ignore
        OpscrQ: T.Tensor((GRID, 2, BS, BK), "float32"),  # type: ignore
        OpscrKB: T.Tensor((GRID, 2, BS, BK), "float32"),  # type: ignore
        Fragscr: T.Tensor((GRID, 2, 3, BS, BK), "float32"),  # type: ignore
        db2flat: T.Tensor((GRID, BS), "float32"),  # type: ignore
        db2flat_v: T.Tensor((GRID, BS, 1), "float32"),  # type: ignore
        db2: T.Tensor((B, S, H), "float32"),  # type: ignore
        db2f: T.Tensor((B, S * H), "float32"),  # type: ignore
        dq2: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dk2: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        dg2: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, threads=1, is_npu=True) as (cid):
            bs = cid % NT
            bbh = cid // NT
            bb = bbh // H
            bh = bbh % H
            s0 = bs * BS

            # ---- L1 tiles: whole-buffer fp32 operands ----
            mda = T.alloc_shared([BS, BS], "float32")
            mdk = T.alloc_shared([BS, BS], "float32")
            ktt = T.alloc_shared([BK, BS], "float32")
            qop = T.alloc_shared([BS, BK], "float32")
            kb = T.alloc_shared([BS, BK], "float32")
            # ---- fragments (L0C) ----
            dq2_fg = T.alloc_fragment([BS, BK], "float32")
            dk2_fg = T.alloc_fragment([BS, BK], "float32")
            dkt_fg = T.alloc_fragment([BS, BK], "float32")
            # ---- V-side buffers ----
            g_ub = T.alloc_shared([BS, BK], "float32")
            k_ub = T.alloc_shared([BS, BK], "float32")
            q_ub = T.alloc_shared([BS, BK], "float32")
            beta_tile = T.alloc_shared([BS * H], "float32")
            off_i32 = T.alloc_shared([BS], "int32")
            off_u32 = T.alloc_shared([BS], "uint32")
            bet = T.alloc_shared([BS], "float32")
            a_v = T.alloc_shared([BK], "float32")
            t16 = T.alloc_shared([BS, BK], "float32")
            ea_f = T.alloc_shared([BS, BK], "float32")
            f_dq2 = T.alloc_shared([BC, BK], "float32")
            f_dk2 = T.alloc_shared([BC, BK], "float32")
            f_dkt = T.alloc_shared([BC, BK], "float32")
            dk2b_ub = T.alloc_shared([BC, BK], "float32")
            dq2_ub = T.alloc_shared([BC, BK], "float32")
            dk2_ub = T.alloc_shared([BC, BK], "float32")
            dg2_ub = T.alloc_shared([BC, BK], "float32")
            t16b = T.alloc_shared([BC, BK], "float32")
            r_tmp = T.alloc_shared([BC, BK], "float32")
            r_part = T.alloc_shared([BC], "float32")
            dq_rows = T.alloc_shared([BC, BK], "float32")
            dk_rows = T.alloc_shared([BC, BK], "float32")
            dg_rows = T.alloc_shared([BC, BK], "float32")
            bcol2d = T.alloc_shared([BC, BK], "float32")
            db_acc = T.alloc_shared([BS], "float32")
            db2d = T.alloc_shared([BS, 8], "float32")

            # ---- prologue (pure V): beta gather + db_acc zero ----
            T.copy(BetaFlat[bb, s0 * H : (s0 + BS) * H], beta_tile)
            T.tile.arith_progression(off_i32, bh * 4, H * 4)
            T.reinterpretcast(off_u32, off_i32, "uint32_t")
            T.tile.gather(bet, beta_tile, off_u32, 0)
            T.tile.fill(db_acc, 0.0)

            for i_kk in T.Pipelined(DK // BK, num_stages=1):
                ik0 = i_kk * BK
                ik1 = ik0 + BK

                # ==== C: GM -> L1 whole-tile reads (2 Md + 3 decay) ====
                T.copy(OpscrM[cid, 0, 0:BS, 0:BS], mda)
                T.copy(OpscrM[cid, 1, 0:BS, 0:BS], mdk)
                T.copy(OpscrK[cid, i_kk, 0:BK, 0:BS], ktt)
                T.copy(OpscrQ[cid, i_kk, 0:BS, 0:BK], qop)
                T.copy(OpscrKB[cid, i_kk, 0:BS, 0:BK], kb)

                # ==== C: 4 fp32 gemm_v0 (T1 x2 + T2 x2, rev2 direct) ====
                # dq2_pre = MdA @ KT ;  dk2_pre = MdK @ KT
                T.gemm_v0(mda, ktt, dq2_fg, transpose_B=True, init=True)
                T.gemm_v0(mdk, ktt, dk2_fg, transpose_B=True, init=True)
                # dkt_pre = MdA^T @ Q~ + MdK^T @ KB~
                T.gemm_v0(mda, qop, dkt_fg, transpose_A=True, init=True)
                T.gemm_v0(mdk, kb, dkt_fg, transpose_A=True, init=False)

                # ==== C: L0C -> GM direct frag writes + fix-done flag ====
                T.copy(dq2_fg, Fragscr[cid, i_kk, 0, 0:BS, 0:BK])
                T.copy(dk2_fg, Fragscr[cid, i_kk, 1, 0:BS, 0:BK])
                T.copy(dkt_fg, Fragscr[cid, i_kk, 2, 0:BS, 0:BK])
                T.set_cross_flag("FIX", 9 + i_kk % 2)

                # ==== V: wait + loads + shared post-scales ====
                T.copy(G[bb, s0 : s0 + BS, bh, ik0:ik1], g_ub)
                T.copy(K[bb, s0 : s0 + BS, bh, ik0:ik1], k_ub)
                T.copy(Q[bb, s0 : s0 + BS, bh, ik0:ik1], q_ub)
                T.copy(g_ub[2 * BC, 0:BK], a_v)
                T.wait_cross_flag(9 + i_kk % 2, "V")
                # ea = 2^(g - a)  (dq2/dk2 row post-scale)
                T.tile.broadcast(t16, a_v, axis=0)
                T.tile.sub(ea_f, g_ub, t16)
                T.tile.mul(ea_f, ea_f, LN2)
                T.tile.exp(ea_f, ea_f)
                # eam = 2^(a - g)  (dkt row post-scale; lives in t16)
                T.tile.broadcast(t16, a_v, axis=0)
                T.tile.sub(t16, t16, g_ub)
                T.tile.mul(t16, t16, LN2)
                T.tile.exp(t16, t16)

                # ---- s = 0 (rows 0..15) ----
                T.copy(Fragscr[cid, i_kk, 0, 0:BC, 0:BK], f_dq2)
                T.copy(Fragscr[cid, i_kk, 1, 0:BC, 0:BK], f_dk2)
                T.copy(Fragscr[cid, i_kk, 2, 0:BC, 0:BK], f_dkt)
                T.tile.mul(f_dq2, f_dq2, ea_f[0:BC, 0:BK])
                T.tile.mul(f_dk2, f_dk2, ea_f[0:BC, 0:BK])
                T.tile.mul(f_dkt, f_dkt, t16[0:BC, 0:BK])
                T.copy(dq[bb, s0 : s0 + BC, bh, ik0:ik1], dq_rows)
                T.tile.add(dq2_ub, f_dq2, dq_rows)
                T.copy(dq2_ub, dq2[bb, s0 : s0 + BC, bh, ik0:ik1])
                T.tile.mul(r_tmp, f_dk2, k_ub[0:BC, 0:BK])
                T.reduce_sum(r_tmp, r_part, dim=1, clear=True)
                T.tile.add(db_acc[0:BC], db_acc[0:BC], r_part)
                T.tile.broadcast(bcol2d, bet[0:BC], axis=1)
                T.tile.mul(dk2b_ub, f_dk2, bcol2d)
                T.tile.sub(t16b, dk2b_ub, f_dkt)
                T.tile.mul(t16b, t16b, k_ub[0:BC, 0:BK])
                T.tile.mul(dg2_ub, q_ub[0:BC, 0:BK], f_dq2)
                T.tile.add(dg2_ub, dg2_ub, t16b)
                T.copy(dg[bb, s0 : s0 + BC, bh, ik0:ik1], dg_rows)
                T.tile.add(dg2_ub, dg2_ub, dg_rows)
                T.copy(dg2_ub, dg2[bb, s0 : s0 + BC, bh, ik0:ik1])
                T.copy(dk[bb, s0 : s0 + BC, bh, ik0:ik1], dk_rows)
                T.tile.add(dk2_ub, dk2b_ub, f_dkt)
                T.tile.add(dk2_ub, dk2_ub, dk_rows)
                T.copy(dk2_ub, dk2[bb, s0 : s0 + BC, bh, ik0:ik1])
                # ---- s = 1 (rows 16..31) ----
                T.copy(Fragscr[cid, i_kk, 0, BC : 2 * BC, 0:BK], f_dq2)
                T.copy(Fragscr[cid, i_kk, 1, BC : 2 * BC, 0:BK], f_dk2)
                T.copy(Fragscr[cid, i_kk, 2, BC : 2 * BC, 0:BK], f_dkt)
                T.tile.mul(f_dq2, f_dq2, ea_f[BC : 2 * BC, 0:BK])
                T.tile.mul(f_dk2, f_dk2, ea_f[BC : 2 * BC, 0:BK])
                T.tile.mul(f_dkt, f_dkt, t16[BC : 2 * BC, 0:BK])
                T.copy(dq[bb, s0 + BC : s0 + 2 * BC, bh, ik0:ik1], dq_rows)
                T.tile.add(dq2_ub, f_dq2, dq_rows)
                T.copy(dq2_ub, dq2[bb, s0 + BC : s0 + 2 * BC, bh, ik0:ik1])
                T.tile.mul(r_tmp, f_dk2, k_ub[BC : 2 * BC, 0:BK])
                T.reduce_sum(r_tmp, r_part, dim=1, clear=True)
                T.tile.add(db_acc[BC : 2 * BC], db_acc[BC : 2 * BC], r_part)
                T.tile.broadcast(bcol2d, bet[BC : 2 * BC], axis=1)
                T.tile.mul(dk2b_ub, f_dk2, bcol2d)
                T.tile.sub(t16b, dk2b_ub, f_dkt)
                T.tile.mul(t16b, t16b, k_ub[BC : 2 * BC, 0:BK])
                T.tile.mul(dg2_ub, q_ub[BC : 2 * BC, 0:BK], f_dq2)
                T.tile.add(dg2_ub, dg2_ub, t16b)
                T.copy(dg[bb, s0 + BC : s0 + 2 * BC, bh, ik0:ik1], dg_rows)
                T.tile.add(dg2_ub, dg2_ub, dg_rows)
                T.copy(dg2_ub, dg2[bb, s0 + BC : s0 + 2 * BC, bh, ik0:ik1])
                T.copy(dk[bb, s0 + BC : s0 + 2 * BC, bh, ik0:ik1], dk_rows)
                T.tile.add(dk2_ub, dk2b_ub, f_dkt)
                T.tile.add(dk2_ub, dk2_ub, dk_rows)
                T.copy(dk2_ub, dk2[bb, s0 + BC : s0 + 2 * BC, bh, ik0:ik1])
                # ---- s = 2 (rows 32..47) ----
                T.copy(Fragscr[cid, i_kk, 0, 2 * BC : 3 * BC, 0:BK], f_dq2)
                T.copy(Fragscr[cid, i_kk, 1, 2 * BC : 3 * BC, 0:BK], f_dk2)
                T.copy(Fragscr[cid, i_kk, 2, 2 * BC : 3 * BC, 0:BK], f_dkt)
                T.tile.mul(f_dq2, f_dq2, ea_f[2 * BC : 3 * BC, 0:BK])
                T.tile.mul(f_dk2, f_dk2, ea_f[2 * BC : 3 * BC, 0:BK])
                T.tile.mul(f_dkt, f_dkt, t16[2 * BC : 3 * BC, 0:BK])
                T.copy(dq[bb, s0 + 2 * BC : s0 + 3 * BC, bh, ik0:ik1], dq_rows)
                T.tile.add(dq2_ub, f_dq2, dq_rows)
                T.copy(dq2_ub, dq2[bb, s0 + 2 * BC : s0 + 3 * BC, bh, ik0:ik1])
                T.tile.mul(r_tmp, f_dk2, k_ub[2 * BC : 3 * BC, 0:BK])
                T.reduce_sum(r_tmp, r_part, dim=1, clear=True)
                T.tile.add(db_acc[2 * BC : 3 * BC], db_acc[2 * BC : 3 * BC], r_part)
                T.tile.broadcast(bcol2d, bet[2 * BC : 3 * BC], axis=1)
                T.tile.mul(dk2b_ub, f_dk2, bcol2d)
                T.tile.sub(t16b, dk2b_ub, f_dkt)
                T.tile.mul(t16b, t16b, k_ub[2 * BC : 3 * BC, 0:BK])
                T.tile.mul(dg2_ub, q_ub[2 * BC : 3 * BC, 0:BK], f_dq2)
                T.tile.add(dg2_ub, dg2_ub, t16b)
                T.copy(dg[bb, s0 + 2 * BC : s0 + 3 * BC, bh, ik0:ik1], dg_rows)
                T.tile.add(dg2_ub, dg2_ub, dg_rows)
                T.copy(dg2_ub, dg2[bb, s0 + 2 * BC : s0 + 3 * BC, bh, ik0:ik1])
                T.copy(dk[bb, s0 + 2 * BC : s0 + 3 * BC, bh, ik0:ik1], dk_rows)
                T.tile.add(dk2_ub, dk2b_ub, f_dkt)
                T.tile.add(dk2_ub, dk2_ub, dk_rows)
                T.copy(dk2_ub, dk2[bb, s0 + 2 * BC : s0 + 3 * BC, bh, ik0:ik1])
                # ---- s = 3 (rows 48..63) ----
                T.copy(Fragscr[cid, i_kk, 0, 3 * BC : 4 * BC, 0:BK], f_dq2)
                T.copy(Fragscr[cid, i_kk, 1, 3 * BC : 4 * BC, 0:BK], f_dk2)
                T.copy(Fragscr[cid, i_kk, 2, 3 * BC : 4 * BC, 0:BK], f_dkt)
                T.tile.mul(f_dq2, f_dq2, ea_f[3 * BC : 4 * BC, 0:BK])
                T.tile.mul(f_dk2, f_dk2, ea_f[3 * BC : 4 * BC, 0:BK])
                T.tile.mul(f_dkt, f_dkt, t16[3 * BC : 4 * BC, 0:BK])
                T.copy(dq[bb, s0 + 3 * BC : s0 + 4 * BC, bh, ik0:ik1], dq_rows)
                T.tile.add(dq2_ub, f_dq2, dq_rows)
                T.copy(dq2_ub, dq2[bb, s0 + 3 * BC : s0 + 4 * BC, bh, ik0:ik1])
                T.tile.mul(r_tmp, f_dk2, k_ub[3 * BC : 4 * BC, 0:BK])
                T.reduce_sum(r_tmp, r_part, dim=1, clear=True)
                T.tile.add(db_acc[3 * BC : 4 * BC], db_acc[3 * BC : 4 * BC], r_part)
                T.tile.broadcast(bcol2d, bet[3 * BC : 4 * BC], axis=1)
                T.tile.mul(dk2b_ub, f_dk2, bcol2d)
                T.tile.sub(t16b, dk2b_ub, f_dkt)
                T.tile.mul(t16b, t16b, k_ub[3 * BC : 4 * BC, 0:BK])
                T.tile.mul(dg2_ub, q_ub[3 * BC : 4 * BC, 0:BK], f_dq2)
                T.tile.add(dg2_ub, dg2_ub, t16b)
                T.copy(dg[bb, s0 + 3 * BC : s0 + 4 * BC, bh, ik0:ik1], dg_rows)
                T.tile.add(dg2_ub, dg2_ub, dg_rows)
                T.copy(dg2_ub, dg2[bb, s0 + 3 * BC : s0 + 4 * BC, bh, ik0:ik1])
                T.copy(dk[bb, s0 + 3 * BC : s0 + 4 * BC, bh, ik0:ik1], dk_rows)
                T.tile.add(dk2_ub, dk2b_ub, f_dkt)
                T.tile.add(dk2_ub, dk2_ub, dk_rows)
                T.copy(dk2_ub, dk2[bb, s0 + 3 * BC : s0 + 4 * BC, bh, ik0:ik1])

            # ---- epilogue: db2 scatter via GM scratch + intra-core flag ----
            # [64,1] copies round-trip through 32B slots and only self-
            # compensate while the GM row stride exceeds 4B (H >= 2); the
            # wide db2d keeps the scattered writes contained.  H == 1 uses
            # the flat 1-D view instead (no narrow rows).
            if H == 1:
                T.copy(db_acc, db2f[bb, s0 : s0 + BS])
            else:
                T.copy(db_acc, db2flat[cid, 0:BS])
                T.set_flag("MTE3", "MTE2", 0)
                T.wait_flag("MTE3", "MTE2", 0)
                T.copy(db2flat_v[cid, 0:BS, 0:1], db2d[0:BS, 0:1])
                T.copy(db2d[0:BS, 0:1], db2[bb, s0 : s0 + BS, bh])

    return main


# ============================================================================
# Host wrappers (upstream naming; zero-copy metadata views only)
# ============================================================================
def _check_shape(B, S, H, DK, chunk_size, sub_chunk_size):
    if S % chunk_size != 0:
        raise ValueError(f"S={S} must be divisible by chunk_size={chunk_size}")
    if chunk_size != 64 or sub_chunk_size != 16:
        raise ValueError("chunk_size/sub_chunk_size fixed at 64/16 (block semantic)")
    if DK not in (64, 96, 128):
        raise ValueError(f"DK={DK} unsupported: must be one of {{64, 96, 128}} (bwd exact-2 Pipelined block constraint)")
    if H < 1 or B < 1:
        raise ValueError("B/H must be >= 1")


def _check_input_shapes(expected, ref_device):
    """Cross-tensor shape + device guard. The tilelang jit adapter validates
    dtype / device / contiguity, but its static-shape check is disabled
    upstream (cython_wrapper.pyx), so this wrapper is the only shape guard.
    Metadata-only checks, no data copies."""
    for name, t, shape in expected:
        if tuple(t.shape) != shape:
            raise ValueError(f"input '{name}' shape {tuple(t.shape)} != expected {shape}")
        if t.device != ref_device:
            raise ValueError(f"input '{name}' on device {t.device}, expected {ref_device}")


def _check_scale(scale):
    """scale must be a finite real scalar: rejects bool / NaN / Inf while
    accepting finite Python or NumPy real scalars (numbers.Real covers both)."""
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise ValueError(f"scale must be a real number, got {type(scale).__name__}: {scale!r}")
    s = float(scale)
    if not math.isfinite(s):
        raise ValueError(f"scale must be finite, got {scale!r}")


_MNEG_CACHE = {}


def _get_mneg(device, bc):
    """-strict_tril(ones) constant, constructed once per (device, size)."""
    key = (str(device), bc)
    if key not in _MNEG_CACHE:
        _MNEG_CACHE[key] = (-torch.tril(torch.ones(bc, bc, dtype=torch.float32), -1)).to(device)
    return _MNEG_CACHE[key]


_MLO_CACHE = {}


def _get_mlo(device, bs):
    """tril(ones, 0) constant, constructed once per (device, size)."""
    key = (str(device), bs)
    if key not in _MLO_CACHE:
        _MLO_CACHE[key] = torch.tril(torch.ones(bs, bs, dtype=torch.float32), 0).to(device)
    return _MLO_CACHE[key]


_MEYE_CACHE = {}


def _get_meye(device, n):
    """Identity constant, constructed once per (device, size)."""
    key = (str(device), n)
    if key not in _MEYE_CACHE:
        _MEYE_CACHE[key] = torch.eye(n, dtype=torch.float32).to(device)
    return _MEYE_CACHE[key]


def fla_chunk_intra_fwd_inter_solve_fused(q, k, gk, beta, Akk_diag, chunk_size=64, sub_chunk_size=16, scale=1.0):
    """fwd host API (upstream chunk_kda_fwd_inter_solve_fused).

    q/k [B,S,H,DK] bf16, gk [B,S,H,DK] fp32, beta [B,S,H] bf16,
    Akk_diag [B,S,H,16] fp32 -> (Aqk, Akk) [B,S,H,64] bf16.
    """
    B, S, H, DK = q.shape
    _check_shape(B, S, H, DK, chunk_size, sub_chunk_size)
    if q.dtype is not torch.bfloat16 or k.dtype is not torch.bfloat16:
        raise ValueError("fwd q/k must be bfloat16 (fp32 variant out of scope)")
    if gk.dtype is not torch.float32 or Akk_diag.dtype is not torch.float32:
        raise ValueError("fwd gk/Akk_diag must be float32")
    if beta.dtype is not torch.bfloat16:
        raise ValueError("fwd beta must be bfloat16")
    for name, t in (("q", q), ("k", k), ("gk", gk), ("beta", beta), ("Akk_diag", Akk_diag)):
        if not t.is_contiguous():
            raise ValueError(f"input '{name}' must be contiguous")
    _check_scale(scale)
    _check_input_shapes(
        (
            ("q", q, (B, S, H, DK)),
            ("k", k, (B, S, H, DK)),
            ("gk", gk, (B, S, H, DK)),
            ("beta", beta, (B, S, H)),
            ("Akk_diag", Akk_diag, (B, S, H, sub_chunk_size)),
        ),
        q.device,
    )

    device = q.device
    beta_flat = beta.view(B, S * H)  # zero-copy metadata view
    mneg = _get_mneg(device, sub_chunk_size)
    meye = _get_meye(device, sub_chunk_size)

    # cross-kernel GM workspaces (host torch.empty): 6 fp32 single tensors
    # -- the consumer kernels read them directly GM->L1 in their C sections
    def _ws_f32():
        return torch.empty(B, S, H, chunk_size, dtype=torch.float32, device=device)

    akkbp_t = _ws_f32()
    aid = _ws_f32()
    g_ws = _ws_f32()
    gt_ws = _ws_f32()
    g2t = _ws_f32()
    y_ws = _ws_f32()

    k_inter = fla_chunk_intra_fwd_k_inter(B, S, H, DK, chunk_size, sub_chunk_size, scale)
    Aqk = k_inter(q, k, gk, beta_flat, akkbp_t)
    k_subst = fla_chunk_intra_fwd_k_subst(B, S, H, DK, chunk_size, sub_chunk_size)
    k_subst(Akk_diag, mneg, meye, aid)
    k_g = fla_chunk_intra_fwd_k_g(B, S, H, DK, chunk_size, sub_chunk_size)
    k_g(akkbp_t, aid, g_ws, gt_ws)
    k_g2 = fla_chunk_intra_fwd_k_g2(B, S, H, DK, chunk_size, sub_chunk_size)
    k_g2(g_ws, gt_ws, g2t)
    k_y = fla_chunk_intra_fwd_k_y(B, S, H, DK, chunk_size, sub_chunk_size)
    k_y(g2t, aid, y_ws)
    k_ai = fla_chunk_intra_fwd_k_ai(B, S, H, DK, chunk_size, sub_chunk_size)
    Akk = k_ai(gt_ws, y_ws)
    # no internal synchronize: the do_bench harness owns synchronization
    return Aqk, Akk


def fla_chunk_intra_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size=64, sub_chunk_size=16):
    """bwd host API (upstream chunk_kda_bwd_intra).

    All fp32 -> (dq2, dk2, db2 [1,B,S,H] partial, dg2 pre-reverse-cumsum).
    Host post-processing (db2.sum(0)+db, reverse chunk cumsum of dg2) belongs
    to the caller, matching the upstream kernel/test boundary.

    Two JIT kernels: k_stage (pure-V fp32 operand staging to GM scratch)
    then k_gemm (4 fp32 gemm_v0 + Vector tail, FIX-flag handoff).
    """
    B, S, H, DK = k.shape
    _check_shape(B, S, H, DK, chunk_size, sub_chunk_size)
    for name, t in (
        ("q", q),
        ("k", k),
        ("g", g),
        ("beta", beta),
        ("dAqk", dAqk),
        ("dAkk", dAkk),
        ("dq", dq),
        ("dk", dk),
        ("db", db),
        ("dg", dg),
    ):
        if t.dtype is not torch.float32:
            raise ValueError(f"bwd input '{name}' must be float32")
        if not t.is_contiguous():
            raise ValueError(f"input '{name}' must be contiguous")
    _check_input_shapes(
        (
            ("q", q, (B, S, H, DK)),
            ("k", k, (B, S, H, DK)),
            ("g", g, (B, S, H, DK)),
            ("beta", beta, (B, S, H)),
            ("dAqk", dAqk, (B, S, H, chunk_size)),
            ("dAkk", dAkk, (B, S, H, chunk_size)),
            ("dq", dq, (B, S, H, DK)),
            ("dk", dk, (B, S, H, DK)),
            ("db", db, (B, S, H)),
            ("dg", dg, (B, S, H, DK)),
        ),
        k.device,
    )

    device = k.device
    beta_flat = beta.view(B, S * H)  # zero-copy metadata view
    mlo = _get_mlo(device, chunk_size)
    grid = (S // chunk_size) * B * H
    BK = _pick_bk(DK)
    BS = chunk_size
    # GM staging scratch (fp32 single tensors + fp32 gemm results + db2 scatter)
    opscrm = torch.empty(grid, 2, BS, BS, dtype=torch.float32, device=device)
    opscrk = torch.empty(grid, 2, BK, BS, dtype=torch.float32, device=device)
    opscrq = torch.empty(grid, 2, BS, BK, dtype=torch.float32, device=device)
    opscrkb = torch.empty(grid, 2, BS, BK, dtype=torch.float32, device=device)
    fragscr = torch.empty(grid, 2, 3, BS, BK, dtype=torch.float32, device=device)
    db2flat = torch.empty(grid, chunk_size, dtype=torch.float32, device=device)
    db2flat_v = db2flat.view(grid, chunk_size, 1)  # zero-copy alias view

    db2 = torch.empty(B, S, H, dtype=torch.float32, device=device)
    db2f = db2.view(B, S * H)  # zero-copy flat view (H=1 fast scatter path)
    k_stage = fla_chunk_intra_bwd_k_stage(B, S, H, DK, chunk_size, sub_chunk_size)
    k_stage(q, k, g, beta_flat, mlo, dAqk, dAkk, opscrm, opscrk, opscrq, opscrkb)
    k_gemm = fla_chunk_intra_bwd_k_gemm(B, S, H, DK, chunk_size, sub_chunk_size)
    dq2, dk2, dg2 = k_gemm(q, k, g, beta_flat, dq, dk, dg, opscrm, opscrk, opscrq, opscrkb, fragscr, db2flat, db2flat_v, db2, db2f)
    # NK=1 partial (both DK halves accumulate in-program); zero-copy view to
    # honor the [NK,B,S,H] output contract
    return dq2, dk2, db2.view(1, B, S, H), dg2


__all__ = [
    "fla_chunk_intra_fwd_inter_solve_fused",
    "fla_chunk_intra_bwd_intra",
    "fla_chunk_intra_fwd_k_inter",
    "fla_chunk_intra_fwd_k_subst",
    "fla_chunk_intra_fwd_k_g",
    "fla_chunk_intra_fwd_k_g2",
    "fla_chunk_intra_fwd_k_y",
    "fla_chunk_intra_fwd_k_ai",
    "fla_chunk_intra_bwd_k_stage",
    "fla_chunk_intra_bwd_k_gemm",
    "PASS_CONFIGS",
]


# ============================================================================
# __main__ smoke (CI collection entry); the full precision suite lives in
# test_fla_chunk_intra.py.
# ============================================================================
def _smoke_main():
    tilelang.disable_cache()
    torch.manual_seed(0)
    dev = "npu:0"
    B, S, H, DK = 1, 64, 2, 128
    NT = S // 64

    # block-lower (incl. diagonal) mask on the [64, 64] chunk grid
    blk_lo = torch.ones(4, 4, dtype=torch.bool).tril()
    blk_lo = blk_lo.repeat_interleave(16, 0).repeat_interleave(16, 1)  # [64, 64]
    upper = (~blk_lo).view(1, 1, 64, 1, 64)  # [B, NT, row, H, col] broadcast

    # ---- fwd random: shape + finiteness + block-strict-lower contract ----
    q = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
    k = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.randn(B, S, H, dtype=torch.bfloat16)
    gk = torch.nn.functional.logsigmoid(torch.randn(B, S, H, DK, dtype=torch.float32))
    gk = gk.view(B, NT, 64, H, DK).cumsum(2).reshape(B, S, H, DK)
    ad = torch.ones(B, S, H, 16, dtype=torch.float32)
    aqk, akk = fla_chunk_intra_fwd_inter_solve_fused(q.to(dev), k.to(dev), gk.to(dev), beta.to(dev), ad.to(dev))
    torch.npu.synchronize()
    assert aqk.shape == (B, S, H, 64) and akk.shape == (B, S, H, 64)
    aqk_c = aqk.cpu().view(B, NT, 64, H, 64)
    akk_c = akk.cpu().view(B, NT, 64, H, 64)
    assert torch.isfinite(aqk_c.float()).all() and torch.isfinite(akk_c.float()).all()
    for name, x in (("Aqk", aqk_c), ("Akk", akk_c)):
        leak = (x.float() * upper).abs().max().item()
        assert leak == 0.0, f"{name} block-upper-tri not written 0 (max {leak})"

    # ---- fwd zero identity: k=0, beta=0, Akk_diag=0 -> Aqk=0,
    # Akk = block-diag(I) exactly (bf16 0/1 are exact) ----
    z = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
    bz = torch.zeros(B, S, H, dtype=torch.bfloat16)
    adz = torch.zeros(B, S, H, 16, dtype=torch.float32)
    aqk0, akk0 = fla_chunk_intra_fwd_inter_solve_fused(q.to(dev), z.to(dev), gk.to(dev), bz.to(dev), adz.to(dev))
    torch.npu.synchronize()
    assert aqk0.cpu().float().abs().max().item() == 0.0, "zero fwd: Aqk != 0"
    eye16 = torch.eye(16, dtype=torch.float32)
    expected = torch.block_diag(eye16, eye16, eye16, eye16)  # [64, 64]
    akk0_v = akk0.cpu().view(B, NT, 64, H, 64).float()  # [B, NT, row, H, col]
    diff = (akk0_v - expected.view(1, 1, 64, 1, 64)).abs().max().item()
    assert diff == 0.0, f"zero fwd: Akk != block-diag(I) (max {diff})"

    # ---- bwd zero: all-zero inputs -> all-zero outputs exactly ----
    zf = lambda *sh: torch.zeros(*sh, dtype=torch.float32).to(dev)  # noqa: E731
    outs = fla_chunk_intra_bwd_intra(
        zf(B, S, H, DK),
        zf(B, S, H, DK),
        zf(B, S, H, DK),
        zf(B, S, H),
        zf(B, S, H, 64),
        zf(B, S, H, 64),
        zf(B, S, H, DK),
        zf(B, S, H, DK),
        zf(B, S, H),
        zf(B, S, H, DK),
    )
    torch.npu.synchronize()
    for name, o in zip(("dq2", "dk2", "db2", "dg2"), outs):
        assert o.cpu().float().abs().max().item() == 0.0, f"zero bwd: {name} != 0"

    # ---- bwd random: shape + finiteness ----
    ins = [
        t.to(dev)
        for t in (
            torch.randn(B, S, H, DK),
            torch.randn(B, S, H, DK),
            torch.randn(B, S, H, DK),
            torch.randn(B, S, H),
            torch.randn(B, S, H, 64),
            torch.randn(B, S, H, 64),
            torch.randn(B, S, H, DK),
            torch.randn(B, S, H, DK),
            torch.randn(B, S, H),
            torch.randn(B, S, H, DK),
        )
    ]
    dq2, dk2, db2, dg2 = fla_chunk_intra_bwd_intra(*ins)
    torch.npu.synchronize()
    for name, o, shp in (
        ("dq2", dq2, (B, S, H, DK)),
        ("dk2", dk2, (B, S, H, DK)),
        ("db2", db2, (1, B, S, H)),
        ("dg2", dg2, (B, S, H, DK)),
    ):
        assert o.shape == shp, f"bwd {name} shape {o.shape} != {shp}"
        assert torch.isfinite(o.cpu().float()).all(), f"bwd {name} not finite"

    print("Test Passed!")


if __name__ == "__main__":
    _smoke_main()
