"""fla_chunk_delta: KDA gated delta rule chunk state recurrence (fwd + bwd)
on Ascend 910B3.

Each (b, h, i_v) chain maintains an fp32 state H/dH in R^{DK x DV} and
recurses serially over NT = S/64 chunks (chunk size fixed at 64):

    fwd (t = 0..NT-1):  h[t] = H16; v_new = u - w @ H16      (ungated save)
                        v_new *= exp(g_last - g)            (token gate)
                        H = D * H + k^T @ v_new16
                        D[k] = exp(g_last + gk_last[k])      (folded decay)
    bwd (t = NT-1..0):  dh[t] = dH16; dv_part = k @ dH16
                        dv_part *= exp(g_last - g); dv2 = dv + dv_part
                        q~ = q * exp(g)
                        dH = D * dH + (q~^T @ do) * scale - w^T @ dv2

The per-chunk decay product exp(g_last)*exp(gk_last) is computed as a single
exp(g_last + gk_last) (relative diff ~1 ulp, far inside the output gates).
The bwd qdo scale stays in the main kernel's fp32 f-phase mul: folding it
into the bf16 q~ operand shifts the rounding position, and the bwd
recurrence's feedback loop (dH -> dv2 -> wdv2 -> dH) amplifies the drift
beyond the output gates.

Developer mode, threads=2, fixed-core task loop + explicit named relay
workspaces + a threads=1 Developer PREP kernel that materializes the
per-chunk gate/decay tiles once per launch. bshd inputs are consumed
through zero-copy 3D views [B, S, H*D] (metadata only).

Implementation structure: the prep kernel removes all in-kernel scalar gate
extraction; the main kernels run a single-chain task loop striped over
CORE_EFF cores with a guarded tail, BV=128 when DV % 128 == 0 (halves the
per-core chunk count), the Cube-unblocking ws1 relay write goes first in
the V prologue MTE3 queue (ahead of the HBM snapshot writes nobody waits
on), and the bwd q~ path is precomputed by prep (one [BS, DK] GM read
replaces two relay readbacks; the qdo/wdv2 readbacks share one UB buffer).

Ascend toolchain constraints observed by this implementation:

1. **Gate/decay tiles are precomputed by a threads=1 prep kernel**
   (GT/GD and the bwd QT). Each tile is computed in the DIRECT difference
   form (no exp(a)*exp(b) factorization: the factored form overflows fp32
   for |g| > ~88 where the direct form is exact). The main kernels read a
   contiguous 256B/512B span per (chain, chunk) and gate via row_expand --
   zero scalar statements in the hot loop; gate/decay values are
   bit-comparable to the direct in-kernel form (same fp32 sub/mul/exp).
2. vid-reduction (threads=2) halves dim 0 of every UB buffer and only
   rewrites an allow-listed op set. T.tile.gather, T.tile.broadcast and
   arith_progression are NOT in the allow list, so the transpose lives in
   the threads=1 prep kernel. The vid pass applies the GM region offset at
   region dim (region_rank - ub_rank): the GT/GD reads use 1D [BS]/[DK]
   UB targets so the offset lands on the token/channel Range dim, never on
   a head index. Row gating uses row_expand_{mul,sub} (brcb + mul/sub_mask);
   fp32 tiles need 256B rows, so [*, 128] fp32 domains gate through two
   64-column region halves (BV=128; the src1 gate vector is shared by both
   halves).
3. gemm_v0 operands are half precision only; every fp32<->fp16/bf16
   conversion is a UB-internal two-step copy chain (GM<->UB cast-on-copy
   codegen is broken).
4. All C<->V exchanges go through explicit named workspace_* GM tensors
   (L2-resident); AUTO_CV_SYNC inserts the cross-core flags by buffer-name
   match. NSLOT=16 ring: slot = (k_task*NT + i_t) % NSLOT separates the
   adjacent chunks' relay WAR (single chain in flight per core, so all
   other chains are temporally far).
5. The serial chunk recurrence uses T.serial + GM relay (plain serial
   loops mis-sync on-chip V->C exchanges); the fixed-core task loop
   stripes chains over CORE_EFF = min(20, NCHAIN) cores with a tail guard
   `if tid < NCHAIN` (both core sides skip together, so the relay flag
   pairs stay balanced).

Supported domain (wrapper asserts): S % 64 == 0, chunk_size == 64,
DK in {64, 128}, DV % 64 == 0 (BV = 128 when DV % 128 == 0, else 64),
H <= 248 (prep row_expand/transpose staging cap); fwd inputs fp16, bwd
inputs bf16, g/gk fp32 in the per-chunk cumulative log-decay domain.
"""

import tilelang
import torch
from tilelang import language as T

# 2^g is computed as exp(g * ln2): exp2 has no Ascend backend mapping.
LN2 = 0.6931471805599453

# Ascend 910B3: 20 AI Cube cores (+ 40 AI Vector cores); threads=2 pairs
# each cube core with its 2 vector sub-blocks.
CORE_NUM = 20

# Relay slot ring per core: slot = (k_task*NT + i_t) % NSLOT separates
# adjacent chunks' relay WAR (a single chain is in flight per core, so
# cross-chain slot reuse is temporally far; 16 slots keep the adjacent
# chunk handshakes conflict-free well within the 15-set flag capacity).
NSLOT = 16

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,  # automatic C/V split
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,  # cross-core relay flags
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,  # intra-core pipe sync
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,  # UB/L1 lifetime planning
}


# ============================================================================
# prep kernel (threads=1): per-chunk gate/decay tiles GT/GD (+ bwd q~)
# ============================================================================
# Computes, per (b, chunk) task, the full [H]-wide tile set in the DIRECT
# difference form (no exp factorization -> no overflow narrowing):
#     GT[h, j] = exp(s * (g_last[h] - g[s0+j, h]))     (token gate, fwd+bwd)
#     GD[h, k] = exp(s * (gk_last[h, k] + g_last[h]))   (state decay)
# The [BS, H] g block is loaded contiguously and transposed once (fp32
# hardware transpose needs 32B-aligned dims -> both multiples of 8; BS=64
# always is, H is staged padded to HP = ceil(H/8)*8 with the dead rows
# [H, HP) never written back). row_expand_sub applies the per-row scalar
# (-s*g_last, shared by the GT and GD chains); row_expand needs 8..248
# fp32 256B rows -> HP in [8, 248], i.e. H <= 248 (wrapper-asserted).
# threads=1 keeps every primitive vid-safe.
#
# When need_qt, prep also materializes the bwd
# gated query QT[b, s0+j, h, :] = bf16(fp32(q) * exp(s*g)) per head -- the
# SAME arithmetic chain the main kernel's V prologue used (bf16 -> fp32
# cast, fp32 row gate, fp32 -> bf16 cast; bit-identical values), so the
# main kernel drops the whole 13-statement q~ path and its ws3/ws3b relay
# handshakes and reads QT directly on the Cube side (one [BS, DK] gm_to_l1
# replaces two ws3 readbacks). The qdo scale is NOT folded (see the NOTE
# at the use site; the main f-phase keeps the fp32 scale mul).
@tilelang.jit(out_idx=[3, 4, 5], pass_configs=PASS_CONFIGS)
def fla_chunk_delta_prep_kernel(
    B,
    S,
    H,
    DK,
    chunk_size=64,
    use_exp2=False,
    need_qt=False,
):
    """prep: materialize GT/GD gate/decay tiles (and bwd QT) from (g, gk)."""
    BS = chunk_size
    NT = S // BS
    NPREP = B * NT
    CORE_EFF = min(CORE_NUM, NPREP)
    NTASK = (NPREP + CORE_EFF - 1) // CORE_EFF
    # decay halves: row_expand requires 256B fp32 rows -> [HP, 64] slabs
    NSLABD = DK // 64
    assert NSLABD in (1, 2), "DK in {64, 128} only (supported domain)"
    # head-dim staging pad: transpose (32B-aligned dims) + row_expand
    # (8..248 rows) both need H rounded up to a multiple of 8
    HP = (H + 7) // 8 * 8
    assert 8 <= HP <= 248, "H <= 248 (prep gate/decay staging row cap)"
    # head batching: at most HB heads per pass so the four fp32 staging
    # tiles (g2d + gx2d + gt_t + ge_a) stay within the 196352 B UB budget;
    # for H <= 64 this reduces to a single pass (identical to no batching)
    HB = min(H, 64)
    NHB = (H + HB - 1) // HB
    HPB = (HB + 7) // 8 * 8
    # s = ln2 if use_exp2 else 1.0 (gate/decay exponent scale)
    s = LN2 if use_exp2 else 1.0

    @T.prim_func
    def main(
        G: T.Tensor((B, S, H), "float32"),  # type: ignore
        Gk: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        Q3: T.Tensor((B, S, H * DK) if need_qt else (1,), "bfloat16"),  # type: ignore
        GT: T.Tensor((B, NT, H, BS), "float32"),  # type: ignore
        GD: T.Tensor((B, NT, H, DK), "float32"),  # type: ignore
        QT: T.Tensor((B, S, H * DK) if need_qt else (1,), "bfloat16"),  # type: ignore
    ):
        with T.Kernel(CORE_EFF, threads=1, is_npu=True) as (cid):
            # HPB-padded staging: rows/cols [HB, HPB) hold dead garbage
            # (their exp results are computed but never written back -- no
            # cross-row contamination in any of these per-element ops)
            g2d = T.alloc_shared([BS, HPB], "float32")  # raw g block staging
            gx2d = T.alloc_shared([BS, HPB], "float32")  # q~ scratch (s*g)
            gt_t = T.alloc_shared([HPB, BS], "float32")  # transposed domain
            # raw g_last as an [HPB, 1] row vector; GT consumes it as the
            # subtrahend of the raw difference, GD consumes it negated:
            # both sites must subtract FIRST and scale by s AFTER to avoid
            # catastrophic cancellation of large-magnitude g values
            glast2d = T.alloc_shared([HPB, 1], "float32")
            ge_a = T.alloc_shared([HPB, 64], "float32")  # decay slab A
            # slab B is allocated unconditionally (parser env registers
            # allocs outside Python-level `if`); for NSLABD == 1 its
            # statements are const-false dropped and the planner DCEs it
            ge_b = T.alloc_shared([HPB, 64], "float32")
            tmp_row = T.alloc_shared([HPB, 8], "float32")  # row_expand scratch
            # q~ staging (need_qt): per-head [BS, DK] cast/gate chain
            q16_st = T.alloc_shared([BS, DK], "bfloat16")
            q32_st = T.alloc_shared([BS, DK], "float32")
            q16g_st = T.alloc_shared([BS, DK], "bfloat16")
            gate1d = T.alloc_shared([BS], "float32")
            tmp_q = T.alloc_shared([BS, 8], "float32")  # row_expand scratch

            for k_task in T.serial(NTASK):
                tid = cid + k_task * CORE_EFF
                if tid < NPREP:
                    bb = tid // NT
                    c = tid % NT
                    s0 = c * BS
                    n_t = s0 + BS - 1
                    for h_batch in T.serial(NHB):
                        h0 = h_batch * HB
                        h_end = h0 + HB
                        if h_end > H:
                            h_end = H
                        hcnt = h_end - h0
                        # ---- load the g block + last row (this batch)
                        T.copy(G[bb, s0 : s0 + BS, h0:h_end], g2d[0:BS, 0:hcnt])
                        T.copy(G[bb, n_t, h0:h_end], glast2d[0:hcnt, 0:1])
                        # ---- token gate GT = exp(s*(g_last - g))^T
                        # raw difference first (exact in fp32), then scale by -s:
                        # avoids catastrophic cancellation when |g| is large
                        T.tile.transpose(gt_t, g2d)
                        T.tile.row_expand_sub_experiment(gt_t, gt_t, glast2d, tmp_row)
                        T.tile.mul(gt_t, gt_t, -s)
                        T.tile.exp(gt_t, gt_t)
                        T.copy(gt_t[0:hcnt, 0:BS], GT[bb, c, h0:h_end, 0:BS])
                        # ---- state decay GD = exp(s*(gk_last + g_last))
                        # negate glast2d so row_expand_sub yields the raw sum
                        T.tile.mul(glast2d, glast2d, -1.0)
                        T.copy(Gk[bb, n_t, h0:h_end, 0:64], ge_a[0:hcnt, 0:64])
                        T.tile.row_expand_sub_experiment(ge_a, ge_a, glast2d, tmp_row)
                        T.tile.mul(ge_a, ge_a, s)
                        T.tile.exp(ge_a, ge_a)
                        T.copy(ge_a[0:hcnt, 0:64], GD[bb, c, h0:h_end, 0:64])
                        if NSLABD == 2:
                            T.copy(Gk[bb, n_t, h0:h_end, 64:DK], ge_b[0:hcnt, 0:64])
                            T.tile.row_expand_sub_experiment(ge_b, ge_b, glast2d, tmp_row)
                            T.tile.mul(ge_b, ge_b, s)
                            T.tile.exp(ge_b, ge_b)
                            T.copy(ge_b[0:hcnt, 0:64], GD[bb, c, h0:h_end, 64:DK])
                        # ---- bwd q~ = q * exp(s*g), per head
                        # The per-head [BS, DK] cast/gate chain mirrors the main
                        # kernel's removed V prologue arithmetic EXACTLY
                        # (bit-identical values).
                        # NOTE: the qdo scale is deliberately NOT folded here --
                        # folding it into the bf16 operand shifts the rounding
                        # position and the bwd recurrence's feedback loop
                        # (dH -> dv2 -> wdv2 -> dH) amplifies the drift well
                        # past the fp32 output gates. The scale stays in the
                        # main f-phase fp32 mul.
                        if need_qt:
                            T.tile.mul(gx2d, g2d, s)
                            T.tile.exp(gx2d, gx2d)
                            T.tile.transpose(gt_t, gx2d)
                            for h in T.serial(HB):
                                hg = h0 + h
                                if hg < H:
                                    T.copy(
                                        Q3[bb, s0 : s0 + BS, hg * DK : (hg + 1) * DK],
                                        q16_st[0:BS, 0:DK],
                                    )
                                    T.copy(q16_st[0:BS, 0:DK], q32_st[0:BS, 0:DK])
                                    T.copy(gt_t[h, 0:BS], gate1d[0:BS])
                                    T.tile.row_expand_mul_experiment(
                                        q32_st[0:BS, 0:64],
                                        q32_st[0:BS, 0:64],
                                        gate1d,
                                        tmp_q,
                                    )
                                    if NSLABD == 2:
                                        T.tile.row_expand_mul_experiment(
                                            q32_st[0:BS, 64:DK],
                                            q32_st[0:BS, 64:DK],
                                            gate1d,
                                            tmp_q,
                                        )
                                    T.copy(q32_st[0:BS, 0:DK], q16g_st[0:BS, 0:DK])
                                    T.copy(
                                        q16g_st[0:BS, 0:DK],
                                        QT[bb, s0 : s0 + BS, hg * DK : (hg + 1) * DK],
                                    )

    return main


# ============================================================================
# fwd kernel: chunk_gated_delta_rule_fwd_h (H state recurrence)
# ============================================================================
# out_idx/workspace_idx use ABSOLUTE positions over the declared signature
# (K3, W3, U3, GT, GD, H0, Hout, Vnew, Ht, workspace_1..4). Disabled
# constexpr branches keep their signature slot with a [1] dummy tensor.
# MTE3 ordering: the ws1 relay write precedes the Hout snapshot write in
# the V prologue (the Cube blocks on the ws1 flag; nobody waits on Hout).
@tilelang.jit(out_idx=[6, 7, 8], workspace_idx=[9, 10, 11, 12], pass_configs=PASS_CONFIGS)
def fla_chunk_delta_fwd_kernel(
    B,
    S,
    H,
    DK,
    DV,
    chunk_size=64,
    BV=64,
    use_exp2=False,
    use_initial_state=False,
    output_final_state=False,
    save_new_value=True,
):
    """fwd: h/v_new(/ht) from (k, w, u, GT, GD[/h0]) per (b, h, i_v) chain."""
    BS = chunk_size
    NT = S // BS
    NV = DV // BV
    NCHAIN = B * H * NV
    CORE_EFF = min(CORE_NUM, NCHAIN)
    NTASK = (NCHAIN + CORE_EFF - 1) // CORE_EFF
    # row_expand 256B-row tiles: [*, BV] fp32 domains gate through
    # NSPLIT 64-column halves (BV=64 -> 1, BV=128 -> 2); the 1D gate
    # vector is shared by all halves of a gated tile
    NSPLIT = BV // 64

    @T.prim_func
    def main(
        K3: T.Tensor((B, S, H * DK), "float16"),  # type: ignore
        W3: T.Tensor((B, S, H * DK), "float16"),  # type: ignore
        U3: T.Tensor((B, S, H * DV), "float16"),  # type: ignore
        # gate/decay tiles from the prep kernel: [B, NT, H, BS]/[B, NT, H, DK]
        # fp32. Read as GT[bb, i_t, bh, 0:BS] -> gate_ub [BS] (1D target:
        # the vid region offset then lands on the token Range dim, never on
        # the head index -- the W3/Hout pattern).
        GT: T.Tensor((B, NT, H, BS), "float32"),  # type: ignore
        GD: T.Tensor((B, NT, H, DK), "float32"),  # type: ignore
        H0: T.Tensor((B, H, DK, DV) if use_initial_state else (1,), "float32"),  # type: ignore
        Hout: T.Tensor((B, NT, H, DK, DV), "float16"),  # type: ignore
        # 3D view [B, S, H*DV]: with a 4D [B,S,H,DV] tensor the vid row offset
        # lands on the H index -- the wrapper views it back.
        Vnew: T.Tensor((B, S, H * DV) if save_new_value else (1,), "float16"),  # type: ignore
        Ht: T.Tensor((B, H, DK, DV) if output_final_state else (1,), "float32"),  # type: ignore
        workspace_1: T.Tensor((CORE_EFF, NSLOT, DK, BV), "float16"),  # type: ignore
        workspace_2: T.Tensor((CORE_EFF, NSLOT, BS, BV), "float32"),  # type: ignore
        workspace_3: T.Tensor((CORE_EFF, NSLOT, BS, BV), "float16"),  # type: ignore
        workspace_4: T.Tensor((CORE_EFF, NSLOT, DK, BV), "float32"),  # type: ignore
    ):
        with T.Kernel(CORE_EFF, threads=2, is_npu=True) as (cid):
            # ---- V-side buffers (compiler-mapped UB; vid-halved by the pass)
            h_ub = T.alloc_shared([DK, BV], "float32")  # state H, fp32 resident
            h16_ub = T.alloc_shared([DK, BV], "float16")  # H cast staging
            bv_ub = T.alloc_shared([BS, BV], "float32")  # b_v relay readback
            kh_ub = T.alloc_shared([DK, BV], "float32")  # kH relay readback
            u16_ub = T.alloc_shared([BS, BV], "float16")
            u_ub = T.alloc_shared([BS, BV], "float32")
            vn_ub = T.alloc_shared([BS, BV], "float32")  # ungated v_new
            vn_g_ub = T.alloc_shared([BS, BV], "float32")  # gated v_new
            vn16_ub = T.alloc_shared([BS, BV], "float16")  # ws3 staging (gated)
            vn16v_ub = T.alloc_shared([BS, BV], "float16")  # Vnew staging
            gate_ub = T.alloc_shared([BS], "float32")  # token gate (from GT)
            dsrc_ub = T.alloc_shared([DK], "float32")  # state decay (from GD)
            tmp_gate = T.alloc_shared([BS, 8], "float32")  # row_expand scratch
            tmp_decay = T.alloc_shared([DK, 8], "float32")
            # ---- C-side buffers (L1 gemm operands / L0C accumulators)
            w_l1 = T.alloc_shared([BS, DK], "float16")
            k_l1 = T.alloc_shared([BS, DK], "float16")
            h16_l1 = T.alloc_shared([DK, BV], "float16")
            v16_l1 = T.alloc_shared([BS, BV], "float16")
            bv_frag = T.alloc_fragment([BS, BV], "float32")
            kh_frag = T.alloc_fragment([DK, BV], "float32")

            for k_task in T.serial(NTASK):
                tid = cid + k_task * CORE_EFF
                if tid < NCHAIN:
                    i_v = tid % NV
                    i_nh = tid // NV
                    bb = i_nh // H
                    bh = i_nh % H
                    v0 = i_v * BV
                    if use_initial_state:
                        T.copy(H0[bb, bh, 0:DK, v0 : v0 + BV], h_ub)
                    else:
                        T.tile.fill(h_ub, 0.0)
                    for i_t in T.serial(NT):
                        s0 = i_t * BS
                        # relay ring slot (adjacent chunks never share a slot)
                        sl = (k_task * NT + i_t) % NSLOT
                        # (a) snapshot h[t] (ungated) + H16 relay to Cube
                        # (ws1 relay FIRST in the MTE3 queue -- the Cube's
                        # gemm1 unblocks on its flag; the HBM Hout write is
                        # fire-and-forget)
                        T.copy(h_ub, h16_ub)
                        T.copy(h16_ub, workspace_1[cid, sl, 0:DK, 0:BV])
                        T.copy(h16_ub, Hout[bb, i_t, bh, 0:DK, v0 : v0 + BV])
                        T.copy(
                            U3[bb, s0 : s0 + BS, bh * DV + v0 : bh * DV + v0 + BV],
                            u16_ub,
                        )
                        T.copy(GT[bb, i_t, bh, 0:BS], gate_ub)
                        T.copy(GD[bb, i_t, bh, 0:DK], dsrc_ub)
                        # (b) Cube: b_v = w[t] @ H16
                        T.copy(W3[bb, s0 : s0 + BS, bh * DK : (bh + 1) * DK], w_l1)
                        T.copy(workspace_1[cid, sl, 0:DK, 0:BV], h16_l1)
                        T.gemm_v0(w_l1, h16_l1, bv_frag, init=True)
                        T.copy(bv_frag, workspace_2[cid, sl, 0:BS, 0:BV])
                        # (c) Vector: v_new = u - b_v; save UNGATED v_new
                        T.copy(u16_ub, u_ub)
                        T.copy(workspace_2[cid, sl, 0:BS, 0:BV], bv_ub)
                        T.tile.sub(vn_ub, u_ub, bv_ub)
                        # (d) token gate exp(g_last - g) on v_new; the ws3
                        # relay write precedes the Vnew write (the Cube's
                        # gemm2 unblocks on ws3; nobody waits on Vnew)
                        if NSPLIT == 1:
                            T.tile.row_expand_mul_experiment(vn_g_ub, vn_ub, gate_ub, tmp_gate)
                        else:
                            T.tile.row_expand_mul_experiment(vn_g_ub[0:BS, 0:64], vn_ub[0:BS, 0:64], gate_ub, tmp_gate)
                            T.tile.row_expand_mul_experiment(vn_g_ub[0:BS, 64:BV], vn_ub[0:BS, 64:BV], gate_ub, tmp_gate)
                        T.copy(vn_g_ub, vn16_ub)
                        T.copy(vn16_ub, workspace_3[cid, sl, 0:BS, 0:BV])
                        if save_new_value:
                            T.copy(vn_ub, vn16v_ub)
                            T.copy(
                                vn16v_ub,
                                Vnew[bb, s0 : s0 + BS, bh * DV + v0 : bh * DV + v0 + BV],
                            )
                        # (e) Vector->Cube: v_new16; Cube: kH = k^T @ v_new
                        T.copy(K3[bb, s0 : s0 + BS, bh * DK : (bh + 1) * DK], k_l1)
                        T.copy(workspace_3[cid, sl, 0:BS, 0:BV], v16_l1)
                        T.gemm_v0(k_l1, v16_l1, kh_frag, transpose_A=True, init=True)
                        T.copy(kh_frag, workspace_4[cid, sl, 0:DK, 0:BV])
                        # (f) Vector: decay + state update H = D*H + kH
                        T.copy(workspace_4[cid, sl, 0:DK, 0:BV], kh_ub)
                        if NSPLIT == 1:
                            T.tile.row_expand_mul_experiment(h_ub, h_ub, dsrc_ub, tmp_decay)
                        else:
                            T.tile.row_expand_mul_experiment(h_ub[0:DK, 0:64], h_ub[0:DK, 0:64], dsrc_ub, tmp_decay)
                            T.tile.row_expand_mul_experiment(h_ub[0:DK, 64:BV], h_ub[0:DK, 64:BV], dsrc_ub, tmp_decay)
                        T.tile.add(h_ub, h_ub, kh_ub)
                    if output_final_state:
                        T.copy(h_ub, Ht[bb, bh, 0:DK, v0 : v0 + BV])

    return main


# ============================================================================
# bwd kernel: chunk_gated_delta_rule_bwd_dhu (dH state-gradient recurrence)
# ============================================================================
# 2-chain batch + source-order phase restructure (see the fwd note). The
# chain-independent q~ = q*exp(g) gating is hoisted into the V PROLOGUE (its
# ws3 relay is thereby long-set before the Cube reaches the qdo gemm), and
# the Cube's e-phase is split e1(qdo)/e2(wdv2) per chain pair so the M-pipe
# streams {gemm1_A, gemm1_B, qdo_A, qdo_B} before the ws4-dependent wdv2
# pair -- only the true data dependency (V's c-phase dv2) blocks the Cube.
# qdo/wdv2 relay workspace set (ws3b folded away with the q~
# externalization; ws1 dh16 / ws2 dvp / ws4 dv2 / ws5 qdo / ws6 wdv2).
@tilelang.jit(out_idx=[8, 9, 10], workspace_idx=[11, 12, 13, 14, 15], pass_configs=PASS_CONFIGS)
def fla_chunk_delta_bwd_kernel(
    B,
    S,
    H,
    DK,
    DV,
    chunk_size=64,
    BV=64,
    scale=None,
    use_exp2=False,
    use_final_state_gradient=False,
    use_initial_state=False,
):
    """bwd: dh/dv2(/dh0) from (qt~, k, w, do, dv, GT, GD[/dht, h0])."""
    if scale is None:
        scale = DK**-0.5
    BS = chunk_size
    NT = S // BS
    NV = DV // BV
    NCHAIN = B * H * NV
    CORE_EFF = min(CORE_NUM, NCHAIN)
    # Universal batch decomposition.
    # NFULL = NCHAIN // (2*CORE_EFF) 2-chain batches are provably fully
    # in-bounds (max tid 2*NFULL*CORE_EFF - 1 <= NCHAIN - 1), so their
    # chain indices stay PLAIN arithmetic -- no T.if_then_else Select: the
    # select's if/else chains would be inlined into EVERY buffer index of
    # EVERY statement (~100+ scalar branches per iteration on both core
    # sides). The remainder R = NCHAIN mod 2*CORE_EFF chains run as
    # guarded single-chain tail batches (one per remaining task): cores
    # holding a valid chain process it at half statement cost; the other
    # cores skip the whole block (both core sides skip together, so the
    # relay flag pairs stay balanced) instead of the old Select-redirect
    # duplicate work.
    NB2 = 2 * CORE_EFF
    NFULL = NCHAIN // NB2
    R = NCHAIN - NFULL * NB2  # 0 .. 2*CORE_EFF-1
    # tail task ids are the contiguous range [2*NFULL, 2*NFULL + NTAIL)
    NTAIL = 1 if 0 < R <= CORE_EFF else (2 if R > CORE_EFF else 0)
    # DK domain (the q~ column-half gating lives in the prep kernel;
    # the main kernel reads QT as one [BS, DK] tile)
    NQK = DK // 64
    assert NQK in (1, 2), "DK in {64, 128} only (supported domain)"

    @T.prim_func
    def main(
        # pre-gated q~ = q*exp(s*g) from the prep kernel:
        # replaces the raw Q3 + in-kernel q~ gating path + ws3/ws3b relays
        # (scale stays in the main f-phase fp32 mul)
        QT: T.Tensor((B, S, H * DK), "bfloat16"),  # type: ignore
        K3: T.Tensor((B, S, H * DK), "bfloat16"),  # type: ignore
        W3: T.Tensor((B, S, H * DK), "bfloat16"),  # type: ignore
        Do3: T.Tensor((B, S, H * DV), "bfloat16"),  # type: ignore
        Dv3: T.Tensor((B, S, H * DV), "bfloat16"),  # type: ignore
        # gate/decay tiles from the prep kernel (see the fwd note for the
        # 1D-target vid rule)
        GT: T.Tensor((B, NT, H, BS), "float32"),  # type: ignore
        GD: T.Tensor((B, NT, H, DK), "float32"),  # type: ignore
        Dht: T.Tensor((B, H, DK, DV) if use_final_state_gradient else (1,), "float32"),  # type: ignore
        Dh: T.Tensor((B, NT, H, DK, DV), "bfloat16"),  # type: ignore
        Dh0: T.Tensor((B, H, DK, DV) if use_initial_state else (1,), "float32"),  # type: ignore
        # 3D view [B, S, H*DV] (see the fwd Vnew note; wrapper views it back)
        Dv2: T.Tensor((B, S, H * DV), "bfloat16"),  # type: ignore
        workspace_1: T.Tensor((CORE_EFF, NSLOT, DK, BV), "bfloat16"),  # type: ignore
        workspace_2: T.Tensor((CORE_EFF, NSLOT, BS, BV), "float32"),  # type: ignore
        workspace_4: T.Tensor((CORE_EFF, NSLOT, BS, BV), "bfloat16"),  # type: ignore
        workspace_5: T.Tensor((CORE_EFF, NSLOT, DK, BV), "float32"),  # type: ignore
        workspace_6: T.Tensor((CORE_EFF, NSLOT, DK, BV), "float32"),  # type: ignore
    ):
        with T.Kernel(CORE_EFF, threads=2, is_npu=True) as (cid):
            # ---- V-side buffers (paired where the two in-flight chains
            # need independent staging; sequential compute stays shared)
            dh_ub_a = T.alloc_shared([DK, BV], "float32")  # dH state, chain A
            dh_ub_b = T.alloc_shared([DK, BV], "float32")  # dH state, chain B
            dh16_ub_a = T.alloc_shared([DK, BV], "bfloat16")
            dh16_ub_b = T.alloc_shared([DK, BV], "bfloat16")
            dv16_ub_a = T.alloc_shared([BS, BV], "bfloat16")  # dv prefetch
            dv16_ub_b = T.alloc_shared([BS, BV], "bfloat16")
            dv_ub = T.alloc_shared([BS, BV], "float32")  # shared compute
            dvp_ub = T.alloc_shared([BS, BV], "float32")  # dv_part (shared)
            dv2_ub = T.alloc_shared([BS, BV], "float32")  # shared compute
            dv2_16_ub_a = T.alloc_shared([BS, BV], "bfloat16")  # ws4 staging
            dv2_16_ub_b = T.alloc_shared([BS, BV], "bfloat16")
            gate_ub_a = T.alloc_shared([BS], "float32")  # token gate (from GT)
            gate_ub_b = T.alloc_shared([BS], "float32")
            dsrc_ub_a = T.alloc_shared([DK], "float32")  # decay (from GD)
            dsrc_ub_b = T.alloc_shared([DK], "float32")
            # qdo/wdv2 readbacks share ONE buffer: the f-phase consumes qdo
            # (decay; add) BEFORE wdv2 is read back (the scale rides in the
            # prep-materialized QT)
            qdw_ub = T.alloc_shared([DK, BV], "float32")
            tmp_gate = T.alloc_shared([BS, 8], "float32")
            tmp_decay = T.alloc_shared([DK, 8], "float32")
            # ---- C-side buffers, paired per chain
            k_l1_a = T.alloc_shared([BS, DK], "bfloat16")
            k_l1_b = T.alloc_shared([BS, DK], "bfloat16")
            w_l1_a = T.alloc_shared([BS, DK], "bfloat16")
            w_l1_b = T.alloc_shared([BS, DK], "bfloat16")
            do_l1_a = T.alloc_shared([BS, BV], "bfloat16")
            do_l1_b = T.alloc_shared([BS, BV], "bfloat16")
            dv2_16_l1_a = T.alloc_shared([BS, BV], "bfloat16")
            dv2_16_l1_b = T.alloc_shared([BS, BV], "bfloat16")
            dh16_l1_a = T.alloc_shared([DK, BV], "bfloat16")
            dh16_l1_b = T.alloc_shared([DK, BV], "bfloat16")
            qt16_l1_a = T.alloc_shared([BS, DK], "bfloat16")
            qt16_l1_b = T.alloc_shared([BS, DK], "bfloat16")
            dvp_frag_a = T.alloc_fragment([BS, BV], "float32")
            dvp_frag_b = T.alloc_fragment([BS, BV], "float32")
            # one time-shared [DK, BV] L0C accumulator per chain for
            # qdo/wdv2 (the ws5 fixpipe drains before that chain's wdv2
            # gemm issues): 16+32+16+32 = 96KB L0C, vs 160KB if all four
            # fragments were live (over the 128KB budget)
            qw_frag_a = T.alloc_fragment([DK, BV], "float32")
            qw_frag_b = T.alloc_fragment([DK, BV], "float32")

            if NFULL > 0:
                for kb in T.serial(NFULL):
                    # full batches: plain in-bounds tids (see the NFULL note)
                    tida = cid + (2 * kb) * CORE_EFF
                    tidb = cid + (2 * kb + 1) * CORE_EFF
                    iva = tida % NV
                    inha = tida // NV
                    bba = inha // H
                    bha = inha % H
                    v0a = iva * BV
                    ivb = tidb % NV
                    inhb = tidb // NV
                    bbb = inhb // H
                    bhb = inhb % H
                    v0b = ivb * BV
                    if use_final_state_gradient:
                        T.copy(Dht[bba, bha, 0:DK, v0a : v0a + BV], dh_ub_a)
                        T.copy(Dht[bbb, bhb, 0:DK, v0b : v0b + BV], dh_ub_b)
                    else:
                        T.tile.fill(dh_ub_a, 0.0)
                        T.tile.fill(dh_ub_b, 0.0)
                    for it_f in T.serial(NT):
                        i_t = NT - 1 - it_f
                        s0a = i_t * BS
                        s0b = i_t * BS
                        sla = (2 * it_f) % NSLOT
                        slb = (2 * it_f + 1) % NSLOT
                        # ===== V prologue chain A: snapshot + ws1 relay +
                        # prefetches (q~ arrived pre-gated from prep) =====
                        T.copy(dh_ub_a, dh16_ub_a)
                        T.copy(dh16_ub_a, workspace_1[cid, sla, 0:DK, 0:BV])
                        T.copy(dh16_ub_a, Dh[bba, i_t, bha, 0:DK, v0a : v0a + BV])
                        T.copy(
                            Dv3[bba, s0a : s0a + BS, bha * DV + v0a : bha * DV + v0a + BV],
                            dv16_ub_a,
                        )
                        T.copy(GT[bba, i_t, bha, 0:BS], gate_ub_a)
                        T.copy(GD[bba, i_t, bha, 0:DK], dsrc_ub_a)
                        # ===== V prologue chain B: same =====
                        T.copy(dh_ub_b, dh16_ub_b)
                        T.copy(dh16_ub_b, workspace_1[cid, slb, 0:DK, 0:BV])
                        T.copy(dh16_ub_b, Dh[bbb, i_t, bhb, 0:DK, v0b : v0b + BV])
                        T.copy(
                            Dv3[bbb, s0b : s0b + BS, bhb * DV + v0b : bhb * DV + v0b + BV],
                            dv16_ub_b,
                        )
                        T.copy(GT[bbb, i_t, bhb, 0:BS], gate_ub_b)
                        T.copy(GD[bbb, i_t, bhb, 0:DK], dsrc_ub_b)
                        # ===== C phase b: dv_part gemm for BOTH chains =====
                        T.copy(K3[bba, s0a : s0a + BS, bha * DK : (bha + 1) * DK], k_l1_a)
                        T.copy(workspace_1[cid, sla, 0:DK, 0:BV], dh16_l1_a)
                        T.gemm_v0(k_l1_a, dh16_l1_a, dvp_frag_a, init=True)
                        T.copy(dvp_frag_a, workspace_2[cid, sla, 0:BS, 0:BV])
                        T.copy(K3[bbb, s0b : s0b + BS, bhb * DK : (bhb + 1) * DK], k_l1_b)
                        T.copy(workspace_1[cid, slb, 0:DK, 0:BV], dh16_l1_b)
                        T.gemm_v0(k_l1_b, dh16_l1_b, dvp_frag_b, init=True)
                        T.copy(dvp_frag_b, workspace_2[cid, slb, 0:BS, 0:BV])
                        # ===== V phase c (A then B): gate dv_part; dv2 = dv +
                        # dv_part; Dv2 write; ws4 relay =====
                        T.copy(workspace_2[cid, sla, 0:BS, 0:BV], dvp_ub)
                        T.tile.row_expand_mul_experiment(dvp_ub, dvp_ub, gate_ub_a, tmp_gate)
                        T.copy(dv16_ub_a, dv_ub)
                        T.tile.add(dv2_ub, dv_ub, dvp_ub)
                        T.copy(dv2_ub, dv2_16_ub_a)
                        T.copy(dv2_16_ub_a, workspace_4[cid, sla, 0:BS, 0:BV])
                        T.copy(
                            dv2_16_ub_a,
                            Dv2[bba, s0a : s0a + BS, bha * DV + v0a : bha * DV + v0a + BV],
                        )
                        T.copy(workspace_2[cid, slb, 0:BS, 0:BV], dvp_ub)
                        T.tile.row_expand_mul_experiment(dvp_ub, dvp_ub, gate_ub_b, tmp_gate)
                        T.copy(dv16_ub_b, dv_ub)
                        T.tile.add(dv2_ub, dv_ub, dvp_ub)
                        T.copy(dv2_ub, dv2_16_ub_b)
                        T.copy(dv2_16_ub_b, workspace_4[cid, slb, 0:BS, 0:BV])
                        T.copy(
                            dv2_16_ub_b,
                            Dv2[bbb, s0b : s0b + BS, bhb * DV + v0b : bhb * DV + v0b + BV],
                        )
                        # ===== C phase e1: qdo gemm for BOTH chains (QT read
                        # directly from GM -- no ws3 relay) =====
                        T.copy(
                            Do3[bba, s0a : s0a + BS, bha * DV + v0a : bha * DV + v0a + BV],
                            do_l1_a,
                        )
                        T.copy(QT[bba, s0a : s0a + BS, bha * DK : (bha + 1) * DK], qt16_l1_a)
                        T.gemm_v0(qt16_l1_a, do_l1_a, qw_frag_a, transpose_A=True, init=True)
                        T.copy(qw_frag_a, workspace_5[cid, sla, 0:DK, 0:BV])
                        T.copy(
                            Do3[bbb, s0b : s0b + BS, bhb * DV + v0b : bhb * DV + v0b + BV],
                            do_l1_b,
                        )
                        T.copy(QT[bbb, s0b : s0b + BS, bhb * DK : (bhb + 1) * DK], qt16_l1_b)
                        T.gemm_v0(qt16_l1_b, do_l1_b, qw_frag_b, transpose_A=True, init=True)
                        T.copy(qw_frag_b, workspace_5[cid, slb, 0:DK, 0:BV])
                        # ===== C phase e2: wdv2 gemm for BOTH chains =====
                        T.copy(W3[bba, s0a : s0a + BS, bha * DK : (bha + 1) * DK], w_l1_a)
                        T.copy(workspace_4[cid, sla, 0:BS, 0:BV], dv2_16_l1_a)
                        T.gemm_v0(w_l1_a, dv2_16_l1_a, qw_frag_a, transpose_A=True, init=True)
                        T.copy(qw_frag_a, workspace_6[cid, sla, 0:DK, 0:BV])
                        T.copy(W3[bbb, s0b : s0b + BS, bhb * DK : (bhb + 1) * DK], w_l1_b)
                        T.copy(workspace_4[cid, slb, 0:BS, 0:BV], dv2_16_l1_b)
                        T.gemm_v0(w_l1_b, dv2_16_l1_b, qw_frag_b, transpose_A=True, init=True)
                        T.copy(qw_frag_b, workspace_6[cid, slb, 0:DK, 0:BV])
                        # ===== V phase f (A then B): dH = D*dH + qdo*scale
                        # - wdv2 (scale in the fp32 mul -- see the prep NOTE) =====
                        T.copy(workspace_5[cid, sla, 0:DK, 0:BV], qdw_ub)
                        T.tile.mul(qdw_ub, qdw_ub, scale)
                        T.tile.row_expand_mul_experiment(dh_ub_a, dh_ub_a, dsrc_ub_a, tmp_decay)
                        T.tile.add(dh_ub_a, dh_ub_a, qdw_ub)
                        T.copy(workspace_6[cid, sla, 0:DK, 0:BV], qdw_ub)
                        T.tile.sub(dh_ub_a, dh_ub_a, qdw_ub)
                        T.copy(workspace_5[cid, slb, 0:DK, 0:BV], qdw_ub)
                        T.tile.mul(qdw_ub, qdw_ub, scale)
                        T.tile.row_expand_mul_experiment(dh_ub_b, dh_ub_b, dsrc_ub_b, tmp_decay)
                        T.tile.add(dh_ub_b, dh_ub_b, qdw_ub)
                        T.copy(workspace_6[cid, slb, 0:DK, 0:BV], qdw_ub)
                        T.tile.sub(dh_ub_b, dh_ub_b, qdw_ub)
                    if use_initial_state:
                        T.copy(dh_ub_a, Dh0[bba, bha, 0:DK, v0a : v0a + BV])
                        T.copy(dh_ub_b, Dh0[bbb, bhb, 0:DK, v0b : v0b + BV])
            # ===== remainder tail: guarded single-chain batches =====
            for tt in T.serial(NTAIL):
                tidt = cid + (2 * NFULL + tt) * CORE_EFF
                if tidt < NCHAIN:
                    ivt = tidt % NV
                    inht = tidt // NV
                    bbt = inht // H
                    bht = inht % H
                    v0t = ivt * BV
                    if use_final_state_gradient:
                        T.copy(Dht[bbt, bht, 0:DK, v0t : v0t + BV], dh_ub_a)
                    else:
                        T.tile.fill(dh_ub_a, 0.0)
                    for it_f in T.serial(NT):
                        i_t = NT - 1 - it_f
                        s0t = i_t * BS
                        slt = (2 * it_f) % NSLOT
                        # V prologue (single-chain form; q~ pre-gated by prep)
                        T.copy(dh_ub_a, dh16_ub_a)
                        T.copy(dh16_ub_a, workspace_1[cid, slt, 0:DK, 0:BV])
                        T.copy(dh16_ub_a, Dh[bbt, i_t, bht, 0:DK, v0t : v0t + BV])
                        T.copy(
                            Dv3[bbt, s0t : s0t + BS, bht * DV + v0t : bht * DV + v0t + BV],
                            dv16_ub_a,
                        )
                        T.copy(GT[bbt, i_t, bht, 0:BS], gate_ub_a)
                        T.copy(GD[bbt, i_t, bht, 0:DK], dsrc_ub_a)
                        # C phase b: dv_part gemm
                        T.copy(K3[bbt, s0t : s0t + BS, bht * DK : (bht + 1) * DK], k_l1_a)
                        T.copy(workspace_1[cid, slt, 0:DK, 0:BV], dh16_l1_a)
                        T.gemm_v0(k_l1_a, dh16_l1_a, dvp_frag_a, init=True)
                        T.copy(dvp_frag_a, workspace_2[cid, slt, 0:BS, 0:BV])
                        # V phase c: gate dv_part; dv2 = dv + dv_part
                        T.copy(workspace_2[cid, slt, 0:BS, 0:BV], dvp_ub)
                        T.tile.row_expand_mul_experiment(dvp_ub, dvp_ub, gate_ub_a, tmp_gate)
                        T.copy(dv16_ub_a, dv_ub)
                        T.tile.add(dv2_ub, dv_ub, dvp_ub)
                        T.copy(dv2_ub, dv2_16_ub_a)
                        T.copy(dv2_16_ub_a, workspace_4[cid, slt, 0:BS, 0:BV])
                        T.copy(
                            dv2_16_ub_a,
                            Dv2[bbt, s0t : s0t + BS, bht * DV + v0t : bht * DV + v0t + BV],
                        )
                        # C phase e: qdo then wdv2 (time-shared accumulator)
                        T.copy(
                            Do3[bbt, s0t : s0t + BS, bht * DV + v0t : bht * DV + v0t + BV],
                            do_l1_a,
                        )
                        T.copy(QT[bbt, s0t : s0t + BS, bht * DK : (bht + 1) * DK], qt16_l1_a)
                        T.gemm_v0(qt16_l1_a, do_l1_a, qw_frag_a, transpose_A=True, init=True)
                        T.copy(qw_frag_a, workspace_5[cid, slt, 0:DK, 0:BV])
                        T.copy(W3[bbt, s0t : s0t + BS, bht * DK : (bht + 1) * DK], w_l1_a)
                        T.copy(workspace_4[cid, slt, 0:BS, 0:BV], dv2_16_l1_a)
                        T.gemm_v0(w_l1_a, dv2_16_l1_a, qw_frag_a, transpose_A=True, init=True)
                        T.copy(qw_frag_a, workspace_6[cid, slt, 0:DK, 0:BV])
                        # V phase f: dH = D*dH + qdo*scale - wdv2 (fp32 scale)
                        T.copy(workspace_5[cid, slt, 0:DK, 0:BV], qdw_ub)
                        T.tile.mul(qdw_ub, qdw_ub, scale)
                        T.tile.row_expand_mul_experiment(dh_ub_a, dh_ub_a, dsrc_ub_a, tmp_decay)
                        T.tile.add(dh_ub_a, dh_ub_a, qdw_ub)
                        T.copy(workspace_6[cid, slt, 0:DK, 0:BV], qdw_ub)
                        T.tile.sub(dh_ub_a, dh_ub_a, qdw_ub)
                    if use_initial_state:
                        T.copy(dh_ub_a, Dh0[bbt, bht, 0:DK, v0t : v0t + BV])

    return main


# ============================================================================
# Host wrappers.
# Only zero-copy metadata views + kernel calls here (the JIT adapter owns
# output/workspace allocation). Each wrapper launches the threads=1 prep
# kernel (GT/GD tiles) followed by the recurrence kernel; both launches
# are inside the do_bench timed region (bench accounting stays honest).
# ============================================================================
def _pick_bv(DV):
    """fwd: BV = 128 when the V dim allows it (halves the per-core chunk
    count; the per-chunk statement-issue and round-trip costs are
    BV-invariant). bwd pins BV=64: its in-place [BS, BV] region row_expand
    (dst==src0, 512B physical rows) corrupts under the mul_mask emitter's
    256B-row windowing."""
    return 128 if DV % 128 == 0 else 64


def _pick_bv_bwd(DV):
    return 64


def _check_domain(B, S, H, DK, DV, chunk_size):
    assert chunk_size == 64, "chunk_size fixed at 64 (block_S semantic)"
    assert S % chunk_size == 0, "S must be divisible by chunk_size"
    assert DK in (64, 128), "DK in {64, 128} (supported domain)"
    assert DV % 64 == 0, "DV must be a multiple of 64 (BV=64/128)"
    assert DK <= 256, "K <= 256 domain bound"
    # prep staging cap: transpose (32B-aligned dims) + row_expand (8..248
    # fp32 256B rows) round the head dim up to a multiple of 8
    assert H <= 248, "H <= 248 (prep gate/decay staging row cap)"


def _dummy(device, dtype):
    return torch.empty(1, dtype=dtype, device=device)


def fla_chunk_delta_fwd(
    k,
    w,
    u,
    g,
    gk,
    initial_state=None,
    output_final_state=False,
    chunk_size=64,
    save_new_value=True,
    use_exp2=False,
):
    """fwd host API: per-chunk state snapshots h, gated new values v_new,
    and optional final state ht (fp32)."""
    B, S, H, DK = k.shape
    DV = u.shape[-1]
    _check_domain(B, S, H, DK, DV, chunk_size)
    device = k.device
    prep = fla_chunk_delta_prep_kernel(B, S, H, DK, chunk_size, use_exp2)
    # (GT, GD, QT dummy): fwd never materializes q~
    gt, gd, _qt = prep(g, gk, _dummy(device, torch.bfloat16))
    kernel = fla_chunk_delta_fwd_kernel(
        B,
        S,
        H,
        DK,
        DV,
        chunk_size,
        _pick_bv(DV),
        use_exp2,
        initial_state is not None,
        output_final_state,
        save_new_value,
    )
    h, v_new, ht = kernel(
        k.view(B, S, H * DK),
        w.view(B, S, H * DK),
        u.view(B, S, H * DV),
        gt,
        gd,
        initial_state if initial_state is not None else _dummy(device, torch.float32),
    )
    # no internal synchronize (the bench harness owns it)
    if save_new_value:
        v_new = v_new.view(B, S, H, DV)
    return h, (v_new if save_new_value else None), (ht if output_final_state else None)


def fla_chunk_delta_bwd(
    q,
    k,
    w,
    do,
    dv,
    g,
    gk,
    h0=None,
    dht=None,
    scale=None,
    chunk_size=64,
    use_exp2=False,
):
    """bwd host API: per-chunk state gradients dh, value gradients dv2,
    and optional initial-state gradient dh0 (fp32, only when h0 is given)."""
    B, S, H, DK = q.shape
    DV = do.shape[-1]
    _check_domain(B, S, H, DK, DV, chunk_size)
    device = q.device
    if scale is None:
        scale = DK**-0.5
    # the qdo scale is NOT folded into the pre-gated q~ (see the prep NOTE
    # -- the fold breaks dh0 via recurrence feedback amplification);
    # the main f-phase keeps the fp32 scale mul
    prep = fla_chunk_delta_prep_kernel(B, S, H, DK, chunk_size, use_exp2, True)
    # (GT, GD, QT): q~ is pre-gated (unscaled) by the prep kernel
    gt, gd, qt = prep(g, gk, q.view(B, S, H * DK))
    kernel = fla_chunk_delta_bwd_kernel(
        B,
        S,
        H,
        DK,
        DV,
        chunk_size,
        _pick_bv_bwd(DV),
        scale,
        use_exp2,
        dht is not None,
        h0 is not None,
    )
    dh, dh0, dv2 = kernel(
        qt,
        k.view(B, S, H * DK),
        w.view(B, S, H * DK),
        do.view(B, S, H * DV),
        dv.view(B, S, H * DV),
        gt,
        gd,
        dht if dht is not None else _dummy(device, torch.float32),
    )
    dv2 = dv2.view(B, S, H, DV)
    return dh, (dh0 if h0 is not None else None), dv2


__all__ = [
    "fla_chunk_delta_fwd",
    "fla_chunk_delta_bwd",
    "fla_chunk_delta_fwd_kernel",
    "fla_chunk_delta_bwd_kernel",
    "fla_chunk_delta_prep_kernel",
    "PASS_CONFIGS",
]


if __name__ == "__main__":
    # Smoke entry for manual direct-run regression (fast shape, output
    # shape/dtype/finite checks, "Test Passed!" on success).
    # Numerical accuracy is covered by test_fla_chunk_delta.py
    # (PyTorch golden).
    import torch_npu  # noqa: F401  (registers .npu() on torch)

    tilelang.cache.clear_cache()
    B, S, H, DK, DV, CS = 1, 128, 2, 64, 64, 64
    NT = S // CS

    gen = torch.Generator().manual_seed(42)
    k = torch.randn(B, S, H, DK, generator=gen)
    w = torch.randn(B, S, H, DK, generator=gen)
    u = torch.randn(B, S, H, DV, generator=gen)
    q = torch.randn(B, S, H, DK, generator=gen)
    do = torch.randn(B, S, H, DV, generator=gen)
    dv = torch.randn(B, S, H, DV, generator=gen)
    # mild negative log decays: bounded gates keep the recurrence finite
    g = -torch.rand(B, S, H, generator=gen)
    gk = -torch.rand(B, S, H, DK, generator=gen)
    # fwd domain fp16; bwd domain bf16
    k, w, u = (t.to(torch.float16) for t in (k, w, u))
    q, do, dv = (t.to(torch.bfloat16) for t in (q, do, dv))
    kb, wb = k.to(torch.bfloat16), w.to(torch.bfloat16)

    h, v_new, ht = fla_chunk_delta_fwd(k.npu(), w.npu(), u.npu(), g.npu(), gk.npu())
    torch.npu.synchronize()
    assert h.shape == (B, NT, H, DK, DV) and h.dtype is torch.float16
    assert v_new.shape == (B, S, H, DV) and v_new.dtype is torch.float16
    assert ht is None

    dh, dh0, dv2 = fla_chunk_delta_bwd(q.npu(), kb.npu(), wb.npu(), do.npu(), dv.npu(), g.npu(), gk.npu())
    torch.npu.synchronize()
    assert dh.shape == (B, NT, H, DK, DV) and dh.dtype is torch.bfloat16
    assert dv2.shape == (B, S, H, DV) and dv2.dtype is torch.bfloat16
    assert dh0 is None

    for name, out in (("h", h), ("v_new", v_new), ("dh", dh), ("dv2", dv2)):
        assert torch.isfinite(out.float()).all().item(), f"{name} contains NaN/Inf"
    print(f"[SMOKE_PASS] fla_chunk_delta B={B} S={S} H={H} DK={DK} DV={DV} chunk={CS} fwd fp16 + bwd bf16 (gates fp32)")
    print("Test Passed!")
