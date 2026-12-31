"""fla_chunk_intra_token_parallel: KDA intra-chunk per-token decay inner
products Aqk/Akk on Ascend 910B3 (Cube GEMM offload + fixed-core C/V
software pipeline).

Semantics: for token i in subchunk
[i_ts, i_ts+SCS), j in [i_ts, min(i+1, i_ts+SCS))):

    kgj = k[b, j] * 2^(g[b, i] - g[b, j])
    Aqk[b, i, h, j % CS]   = scale * sum_d q[b, i, h, d] * kgj[h, d]
    Akk[b, i, h, j - i_ts] = (j < i) ? sum_d (beta*k[b, i]) * kgj : 0

Aqk columns not covered by any j stay 0; the Akk diagonal stays 0.

Implementation, in brief:
- Tasks are (batch, subchunk, head-group) on a 1-D fixed-core grid
  (cid, vid), vid splitting the BH head group across the 2 AIVs.
- Numerics: exp2(x) = exp(x * ln2) with the anchor subtraction in the
  raw log2 domain (scaled differences collapse at large |g|); factored
  decay e_ij = E+_i * E-_j (requires |g_i - g_anchor| < ~127 in log2
  units for E± to stay finite, and a host-side joint check keeps the
  products q*E+ / k*E- inside fp32); GEMM operands fp32 (bf16 rounding
  alone fails the Akk gate); outputs stage fp32 then CAST_RINT to bf16.
- The dot products run on the Cube cores as block-diagonal gemm_v0
  calls per GGRP-head group; GGRP must divide BH with GGRP*SCS >= 16
  and M = GGRP*2*SCS fitting the 64KB L0A slot.
- Post-GEMM masking is a compare+select (deep-decay garbage cells can
  be +-inf; a multiply mask would give inf*0 = NaN).
- Fixed-core pipeline: V post-processes task t-2 while producing task
  t, C gemms task t; relays are double-buffered ping-pong slots
  (workspace_a/b auto-synced, o_relay manual alternating flags).
- The C side uses the high-level T.gemm_v0 intrinsic (relay slots ->
  L1 -> gemm -> L0C -> o_relay).

Supported domain: fixed-length sequences, S % CS == 0, CS % SCS == 0,
CS and SCS powers of two with SCS <= 16 and CS <= 128 (192KB UB
coexistence at the largest head group), DK % 16 == 0 with
32 <= DK <= 128, BH * SCS >= 16; BH adapts 8 -> 4 -> 2 under head
divisibility. The host wrapper also enforces a numerical stability
gate: max(|q|,|k|,|beta|) * 2^(max per-subchunk gate span) must stay
below 2^120, otherwise the factored intermediate products (q*E+,
k*E-) can overflow fp32 even though the decay itself is finite.
q/k/beta bfloat16 + gk float32 in, bfloat16 out; varlen out of scope.

Dual-path numerics: the fast path runs the factored-decay GEMM kernel
for normal inputs; the wrapper first checks the intermediate magnitudes
in the log2 domain (per-(b, subchunk, head) gate span from a correct
BSHD grouping, plus the log2 amplitudes of q, k and beta against the
fp32 limit). When any of the constrained quantities -- E+/- themselves
or the products q*E+, k*E+/-, beta*k*E+ -- can leave the fp32 range,
the wrapper switches to the stable causal-block kernel (block-boundary
anchors keep every factor in (0, 1]) instead of rejecting the input.
"""

import math

import torch
import tilelang
from tilelang import language as T

# 2^g is computed as exp(g * ln2): exp2 has no Ascend backend mapping.
LN2 = 0.6931471805599453

# Ascend 910B3: 20 AI Cube cores (+ 40 AI Vector cores). The fixed-core
# grid launches one block per cube core; the (cid, vid) binding splits
# each task's vector work across the 2 AIV sub-blocks of the core pair.
CORE_NUM = 20

# Relay slot ring per core; 2 matches the 2-task-deferred drain.
NSLOT = 2

# Manual cross-core flag IDs for the o_relay C->V handoff start at 3:
# IDs 0-2 stay reserved for the AUTO_CV_SYNC-generated flags.
FLAG_BASE = 3

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    tilelang.PassConfigKey.TL_ASCEND_VECTOR_MASK_REUSE: False,
}


def _pick_head_group(H):
    """BH is a performance tiling parameter, not a dispatch predicate:
    pick the largest supported group that divides H (8 -> 4 -> 2)."""
    for bh in (8, 4, 2):
        if H % bh == 0:
            return bh
    return 0


def _pick_ggrp(BH, SCS, DK):
    """Heads per gemm group: amortize the per-call cube overhead with
    block-diagonal batching. GGRP MUST DIVIDE BH -- the block-diagonal
    tiling covers the BH heads exactly, and a non-divisor leaves tail
    heads reading out-of-range gemm groups in o_relay (with inconsistent
    workspace/L1 row counts). Among the divisors of BH, choose the
    largest that satisfies gemm_v0's L0A/L0B ping-pong slot budget and
    the L0B/L0C N >= 16 fractal rule.

    Slot budget: the slots are
    sized (M x kL0Size) / (nTile x kL0Size) with kL0Size FIXED at 128 --
    even when K < kL0Size the slot still reserves the full 128 columns --
    and the per-slot budget halves (64KB -> 32KB) once K needs more than
    one L0 step. With fp32 operands this bounds M = GGRP*2*SCS to 128
    elements at DK <= 128 (and 64 above)."""
    k_l0 = 128
    steps = (DK + k_l0 - 1) // k_l0
    slot_elems = (65536 // 4) // (2 if steps > 1 else 1)
    for g in (8, 4, 2, 1):
        if BH % g != 0:
            continue
        if g * 2 * SCS * k_l0 > slot_elems:  # A tile: M x kL0Size
            continue
        if g * SCS * k_l0 > slot_elems:  # B tile: N x kL0Size
            continue
        if g * SCS < 16:  # L0B/L0C N-fractal lower bound
            continue
        return g
    raise ValueError(
        f"no divisor of BH={BH} satisfies the gemm constraints (L0A/L0B slot budget at DK={DK} and N=GGRP*SCS >= 16) with SCS={SCS}"
    )


@tilelang.jit(out_idx=[-2, -1], workspace_idx=[4, 5, 6], pass_configs=PASS_CONFIGS)
def fla_chunk_intra_token_parallel_kernel(
    B,
    S,
    H,
    DK,
    CS=64,
    SCS=16,
    BH=8,
    input_dtype="bfloat16",
    gate_dtype="float32",
    output_dtype="bfloat16",
):
    """JIT kernel generator. Returns a kernel taking (Q, K, GK, Beta) and
    producing (Aqk [B,S,H,CS], Akk [B,S,H,SCS]), both output_dtype. The
    runtime allocates the three fp32 GM relays (per-core ping-pong
    operand A/B transit + L0C result transit) alongside the outputs."""
    VEC_NUM = 2  # default dual vector threads: (cid, vid)
    BH_V = BH // VEC_NUM  # heads handled by each vid
    NSC = S // SCS  # subchunks per sequence
    HG = H // BH  # head groups
    NBLK = B * NSC * HG  # logical (batch, subchunk, head-group) tasks
    GGRP = _pick_ggrp(BH, SCS, DK)  # heads per gemm group
    NG = BH // GGRP  # gemm groups per task
    AM = GGRP * 2 * SCS  # gemm A rows (M)
    BN = GGRP * SCS  # gemm B rows (N)
    AKK_W = max(SCS, 16)
    AMV = BH_V * 2 * SCS  # per-vid a_agg rows
    BNV = BH_V * SCS  # per-vid b_agg rows
    op_dtype = gate_dtype  # fp32 GEMM operands (docstring item 4)
    # fixed-core pipeline mapping (docstring item 7)
    CORE_EFF = min(CORE_NUM, NBLK)
    TPT = (NBLK + CORE_EFF - 1) // CORE_EFF  # produce iterations per core
    anc = SCS // 2  # factored-decay mid anchor (loop-invariant)

    Q_shape = (B, S, H, DK)
    K_shape = (B, S, H, DK)
    GK_shape = (B, S, H, DK)
    Beta_shape = (B, S, H)
    Aqk_shape = (B, S, H, CS)
    Akk_shape = (B, S, H, SCS)

    @T.prim_func
    def main(
        Q: T.Tensor(Q_shape, dtype=input_dtype),  # type: ignore
        K: T.Tensor(K_shape, dtype=input_dtype),  # type: ignore
        GK: T.Tensor(GK_shape, dtype=gate_dtype),  # type: ignore
        Beta: T.Tensor(Beta_shape, dtype=input_dtype),  # type: ignore
        workspace_a: T.Tensor([CORE_EFF, NSLOT, BH * 2 * SCS, DK], dtype=op_dtype),  # type: ignore
        workspace_b: T.Tensor([CORE_EFF, NSLOT, BH * SCS, DK], dtype=op_dtype),  # type: ignore
        o_relay: T.Tensor([CORE_EFF, NSLOT, NG, AM, BN], dtype=gate_dtype),  # type: ignore
        Aqk: T.Tensor(Aqk_shape, dtype=output_dtype),  # type: ignore
        Akk: T.Tensor(Akk_shape, dtype=output_dtype),  # type: ignore
    ):
        with T.Kernel(CORE_EFF, is_npu=True) as (cid, vid):
            # ---- V-side UB buffers: per-head staging rows (whole-block
            # slabs would blow the UB budget once liveness is anchored) ----
            q_h_row = T.alloc_ub([SCS, DK], input_dtype)
            k_h_row = T.alloc_ub([SCS, DK], input_dtype)
            q_f_row = T.alloc_ub([SCS, DK], gate_dtype)
            k_f_row = T.alloc_ub([SCS, DK], gate_dtype)
            g2_row = T.alloc_ub([SCS, DK], gate_dtype)
            beta_h = T.alloc_ub([SCS, 16], input_dtype)
            beta_f = T.alloc_ub([SCS, 16], gate_dtype)
            e = T.alloc_ub([SCS, DK], gate_dtype)  # E-/E+/K'' chain
            kgj = T.alloc_ub([SCS, DK], gate_dtype)  # K' = k * E-
            bc_row = T.alloc_ub([SCS, DK], gate_dtype)  # anchor broadcast
            # beta-fold scratch (one-hot select + row reduce + broadcast)
            eq_m = T.alloc_ub([SCS, 16], "uint8")  # (j == h) one-hot mask
            beta_sel = T.alloc_ub([SCS, 16], gate_dtype)
            beta_col = T.alloc_ub([SCS, 1], gate_dtype)
            # per-task j-index grid for the one-hot compare
            j16b = T.alloc_ub([SCS, 16], gate_dtype)
            # per-vid fp32 operand accumulators
            a_agg = T.alloc_ub([AMV, DK], op_dtype)
            b_agg = T.alloc_ub([BNV, DK], op_dtype)
            # masks / index grids, computed once per core
            idx = T.alloc_ub([SCS], gate_dtype)
            idx16 = T.alloc_ub([16], gate_dtype)  # beta staging width is fixed 16
            i_grid = T.alloc_ub([SCS, SCS], gate_dtype)
            j_grid = T.alloc_ub([SCS, SCS], gate_dtype)
            lt_m = T.alloc_ub([SCS, SCS], "uint8")  # lt[i,j] = (j <= i)
            slt_m = T.alloc_ub([SCS, SCS], "uint8")  # slt[i,j] = (j < i)
            # result processing
            r_ub = T.alloc_ub([2 * SCS, SCS], gate_dtype)
            r1_m = T.alloc_ub([SCS, SCS], gate_dtype)
            a_m = T.alloc_ub([SCS, SCS], gate_dtype)
            # drain staging: single-head [SCS, *] buffers reused per h
            # (whole-task buffers would exceed the 192KB coexistence)
            aqk_s = T.alloc_ub([SCS, CS], gate_dtype)
            akk_s = T.alloc_ub([SCS, AKK_W], gate_dtype)
            aqk_h = T.alloc_ub([SCS, CS], output_dtype)
            akk_h = T.alloc_ub([SCS, AKK_W], output_dtype)

            # ---- C-side buffers: per-group L1 operand staging + the
            # single L0C accumulator backing T.gemm_v0 ----
            A_l1 = T.alloc_L1([AM, DK], op_dtype)
            B_l1 = T.alloc_L1([BN, DK], op_dtype)
            C_l0c = T.alloc_L0C([AM, BN], gate_dtype)

            # ==== loop-invariant mask hoist (once per core) ====
            T.tile.arith_progression(idx, 0.0, 1.0, SCS)
            T.tile.broadcast(j_grid, idx, axis=0)  # j_grid[r, c] = c
            T.tile.broadcast(i_grid, idx, axis=1)  # i_grid[r, c] = r
            T.tile.compare(lt_m, i_grid, j_grid, "GE")  # r >= c (j <= i)
            T.tile.compare(slt_m, i_grid, j_grid, "GT")  # r > c (j < i)
            # j16b is loop-invariant; its input must be idx16 (the
            # beta staging width is a fixed 16, not SCS)
            T.tile.arith_progression(idx16, 0.0, 1.0, 16)
            T.tile.broadcast(j16b, idx16, axis=0)

            # ==== peeled fill iteration 0: task cid, relay slot 0 ====
            # task coords (subchunk-major decomposition)
            sc = cid % NSC
            hg = (cid // NSC) % HG
            bb = cid // (NSC * HG)
            c = sc // (CS // SCS)
            i_s = sc % (CS // SCS)
            i_ts = c * CS + i_s * SCS
            h0v = hg * BH + vid * BH_V
            # -- V: produce task cid -> relay slot 0 --
            T.tile.fill(beta_h, 0.0)  # deterministic pad columns
            T.copy(Beta[bb, i_ts, h0v], beta_h[:, 0:BH_V])  # [SCS, BH_V] row-gap copy
            T.copy(beta_h, beta_f)  # UB<->UB cross-dtype cast copy (flat)
            T.tile.fill(a_agg, 0.0)
            T.tile.fill(b_agg, 0.0)
            for h in T.serial(BH_V):
                T.copy(Q[bb, i_ts : i_ts + SCS, h0v + h, :], q_h_row)
                T.copy(K[bb, i_ts : i_ts + SCS, h0v + h, :], k_h_row)
                T.copy(GK[bb, i_ts : i_ts + SCS, h0v + h, :], g2_row)
                T.tile.cast(q_f_row, q_h_row, "CAST_NONE", SCS * DK)
                T.tile.cast(k_f_row, k_h_row, "CAST_NONE", SCS * DK)
                # E- = exp((g_a - g_j) * ln2): subtract in the raw
                # log2 domain BEFORE the ln2 scaling. Scaled values
                # collapse to the same fp32 at large |g| (l1_deep_gate).
                T.tile.broadcast(bc_row, g2_row[anc : anc + 1, :], axis=0)
                T.tile.sub(e, bc_row, g2_row)
                T.tile.mul(e, e, LN2)
                T.tile.exp(e, e)
                T.tile.mul(kgj, k_f_row, e)  # K' = k * E-
                # E+ = exp((g_i - g_a) * ln2)
                T.tile.sub(e, g2_row, bc_row)
                T.tile.mul(e, e, LN2)
                T.tile.exp(e, e)
                T.tile.mul(q_f_row, q_f_row, e)  # Q' = q * E+
                T.tile.mul(e, k_f_row, e)  # K'' = k * E+
                # fold beta into K'' (Akk = (beta*K'') @ K'^T): one-hot
                # select + row reduce + column broadcast, replacing 16
                # scalar muls per head
                T.tile.compare(eq_m, j16b, h, "EQ")
                T.tile.select(beta_sel, eq_m, beta_f, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                T.reduce_sum(beta_sel, beta_col, dim=-1)
                T.tile.broadcast(bc_row, beta_col, axis=1)
                T.tile.mul(e, e, bc_row)
                # stage fp32 operands into the accumulators
                T.copy(q_f_row, a_agg[2 * SCS * h : 2 * SCS * h + SCS, :])
                T.copy(e, a_agg[2 * SCS * h + SCS : 2 * SCS * h + 2 * SCS, :])
                T.copy(kgj, b_agg[SCS * h : SCS * h + SCS, :])
            # per-vid aggregate -> GM relay slot 0 (auto cross-core flags)
            T.copy(a_agg, workspace_a[cid, 0, vid * AMV : vid * AMV + AMV, :])
            T.copy(b_agg, workspace_b[cid, 0, vid * BNV : vid * BNV + BNV, :])
            # -- C: block-diagonal gemm per head group -> o_relay slot 0 --
            for gg in T.serial(NG):
                T.copy(workspace_a[cid, 0, gg * AM : gg * AM + AM, :], A_l1)
                T.copy(workspace_b[cid, 0, gg * BN : gg * BN + BN, :], B_l1)
                T.gemm_v0(A_l1, B_l1, C_l0c, transpose_B=True, init=True)
                T.copy(C_l0c, o_relay[cid, 0, gg, :, :])
            T.set_cross_flag("FIX", FLAG_BASE)
            # -- V: trailing garbage drain (overwritten at t == 2);
            # per-head drain on single-head [SCS, *] buffers --
            w = i_s * SCS
            for h in T.serial(BH_V):
                gh = vid * BH_V + h
                gg = gh // GGRP
                wi = gh % GGRP
                T.copy(o_relay[cid, 2 % NSLOT, gg, 2 * SCS * wi : 2 * SCS * wi + 2 * SCS, SCS * wi : SCS * wi + SCS], r_ub)
                T.tile.fill(aqk_s, 0.0)
                T.tile.fill(akk_s, 0.0)
                T.tile.select(r1_m, lt_m, r_ub[0:SCS, :], 0.0, "VSEL_TENSOR_SCALAR_MODE")
                T.copy(r1_m, aqk_s[:, w : w + SCS])
                T.tile.select(a_m, slt_m, r_ub[SCS : 2 * SCS, :], 0.0, "VSEL_TENSOR_SCALAR_MODE")
                T.copy(a_m, akk_s[:, 0:SCS])
                T.tile.cast(aqk_h, aqk_s, "CAST_RINT", SCS * CS)
                T.tile.cast(akk_h, akk_s, "CAST_RINT", SCS * AKK_W)
                T.copy(aqk_h, Aqk[bb, i_ts : i_ts + SCS, h0v + h, :])
                T.copy(akk_h[:, 0:SCS], Akk[bb, i_ts : i_ts + SCS, h0v + h, :])

            # ==== peeled fill iteration 1: task cid + CORE_EFF, slot 1 ====
            pt1 = T.if_then_else(cid + CORE_EFF < NBLK, cid + CORE_EFF, cid)
            sc1 = pt1 % NSC
            hg1 = (pt1 // NSC) % HG
            bb1 = pt1 // (NSC * HG)
            c1 = sc1 // (CS // SCS)
            i_s1 = sc1 % (CS // SCS)
            i_ts1 = c1 * CS + i_s1 * SCS
            h0v1 = hg1 * BH + vid * BH_V
            # -- V: produce task pt1 -> relay slot 1 --
            T.tile.fill(beta_h, 0.0)
            T.copy(Beta[bb1, i_ts1, h0v1], beta_h[:, 0:BH_V])
            T.copy(beta_h, beta_f)
            T.tile.fill(a_agg, 0.0)
            T.tile.fill(b_agg, 0.0)
            for h in T.serial(BH_V):
                T.copy(Q[bb1, i_ts1 : i_ts1 + SCS, h0v1 + h, :], q_h_row)
                T.copy(K[bb1, i_ts1 : i_ts1 + SCS, h0v1 + h, :], k_h_row)
                T.copy(GK[bb1, i_ts1 : i_ts1 + SCS, h0v1 + h, :], g2_row)
                T.tile.cast(q_f_row, q_h_row, "CAST_NONE", SCS * DK)
                T.tile.cast(k_f_row, k_h_row, "CAST_NONE", SCS * DK)
                T.tile.broadcast(bc_row, g2_row[anc : anc + 1, :], axis=0)
                T.tile.sub(e, bc_row, g2_row)
                T.tile.mul(e, e, LN2)
                T.tile.exp(e, e)
                T.tile.mul(kgj, k_f_row, e)
                T.tile.sub(e, g2_row, bc_row)
                T.tile.mul(e, e, LN2)
                T.tile.exp(e, e)
                T.tile.mul(q_f_row, q_f_row, e)
                T.tile.mul(e, k_f_row, e)
                # fold beta into K'' (see the peeled-0 site)
                T.tile.compare(eq_m, j16b, h, "EQ")
                T.tile.select(beta_sel, eq_m, beta_f, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                T.reduce_sum(beta_sel, beta_col, dim=-1)
                T.tile.broadcast(bc_row, beta_col, axis=1)
                T.tile.mul(e, e, bc_row)
                T.copy(q_f_row, a_agg[2 * SCS * h : 2 * SCS * h + SCS, :])
                T.copy(e, a_agg[2 * SCS * h + SCS : 2 * SCS * h + 2 * SCS, :])
                T.copy(kgj, b_agg[SCS * h : SCS * h + SCS, :])
            T.copy(a_agg, workspace_a[cid, 1 % NSLOT, vid * AMV : vid * AMV + AMV, :])
            T.copy(b_agg, workspace_b[cid, 1 % NSLOT, vid * BNV : vid * BNV + BNV, :])
            # -- C: gemm task pt1 -> o_relay slot 1 --
            for gg in T.serial(NG):
                T.copy(workspace_a[cid, 1 % NSLOT, gg * AM : gg * AM + AM, :], A_l1)
                T.copy(workspace_b[cid, 1 % NSLOT, gg * BN : gg * BN + BN, :], B_l1)
                T.gemm_v0(A_l1, B_l1, C_l0c, transpose_B=True, init=True)
                T.copy(C_l0c, o_relay[cid, 1 % NSLOT, gg, :, :])
            T.set_cross_flag("FIX", FLAG_BASE + 1)
            # -- V: trailing garbage drain (overwritten at t == 3) --
            w1 = i_s1 * SCS
            for h in T.serial(BH_V):
                gh = vid * BH_V + h
                gg = gh // GGRP
                wi = gh % GGRP
                T.copy(o_relay[cid, 3 % NSLOT, gg, 2 * SCS * wi : 2 * SCS * wi + 2 * SCS, SCS * wi : SCS * wi + SCS], r_ub)
                T.tile.fill(aqk_s, 0.0)
                T.tile.fill(akk_s, 0.0)
                T.tile.select(r1_m, lt_m, r_ub[0:SCS, :], 0.0, "VSEL_TENSOR_SCALAR_MODE")
                T.copy(r1_m, aqk_s[:, w1 : w1 + SCS])
                T.tile.select(a_m, slt_m, r_ub[SCS : 2 * SCS, :], 0.0, "VSEL_TENSOR_SCALAR_MODE")
                T.copy(a_m, akk_s[:, 0:SCS])
                T.tile.cast(aqk_h, aqk_s, "CAST_RINT", SCS * CS)
                T.tile.cast(akk_h, akk_s, "CAST_RINT", SCS * AKK_W)
                T.copy(aqk_h, Aqk[bb1, i_ts1 : i_ts1 + SCS, h0v1 + h, :])
                T.copy(akk_h[:, 0:SCS], Akk[bb1, i_ts1 : i_ts1 + SCS, h0v1 + h, :])

            # ==== steady-state loop: V drain(t-2) -> produce(t);
            # C gemm(t); out-of-range targets redirect to task cid ====
            for tt in T.serial(TPT):
                t = tt + 2
                tid = cid + t * CORE_EFF
                pt = T.if_then_else(tid < NBLK, tid, cid)
                dt_raw = tid - 2 * CORE_EFF
                dt = T.if_then_else(dt_raw < NBLK, dt_raw, cid)
                slot = t % NSLOT  # produce/gemm slot == (t-2) % NSLOT drain slot
                dslot = (t + 2) % NSLOT  # == (t - 2) % NSLOT
                # drain task coords
                scd = dt % NSC
                hgd = (dt // NSC) % HG
                bbd = dt // (NSC * HG)
                cd = scd // (CS // SCS)
                i_sd = scd % (CS // SCS)
                i_tsd = cd * CS + i_sd * SCS
                h0vd = hgd * BH + vid * BH_V
                # produce task coords
                scp = pt % NSC
                hgp = (pt // NSC) % HG
                bbp = pt // (NSC * HG)
                cp = scp // (CS // SCS)
                i_sp = scp % (CS // SCS)
                i_tsp = cp * CS + i_sp * SCS
                h0vp = hgp * BH + vid * BH_V

                # -- V: drain task dt; the flag pairs with t-2's FIX --
                T.wait_cross_flag(FLAG_BASE + t % 2, "V")
                # per-head drain as in peeled-0
                wd = i_sd * SCS
                for h in T.serial(BH_V):
                    gh = vid * BH_V + h
                    gg = gh // GGRP
                    wi = gh % GGRP
                    T.copy(o_relay[cid, dslot, gg, 2 * SCS * wi : 2 * SCS * wi + 2 * SCS, SCS * wi : SCS * wi + SCS], r_ub)
                    T.tile.fill(aqk_s, 0.0)
                    T.tile.fill(akk_s, 0.0)
                    T.tile.select(r1_m, lt_m, r_ub[0:SCS, :], 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.copy(r1_m, aqk_s[:, wd : wd + SCS])
                    T.tile.select(a_m, slt_m, r_ub[SCS : 2 * SCS, :], 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.copy(a_m, akk_s[:, 0:SCS])
                    T.tile.cast(aqk_h, aqk_s, "CAST_RINT", SCS * CS)
                    T.tile.cast(akk_h, akk_s, "CAST_RINT", SCS * AKK_W)
                    T.copy(aqk_h, Aqk[bbd, i_tsd : i_tsd + SCS, h0vd + h, :])
                    T.copy(akk_h[:, 0:SCS], Akk[bbd, i_tsd : i_tsd + SCS, h0vd + h, :])

                # -- V: produce task pt (construct + relay, slot t%NSLOT) --
                T.tile.fill(beta_h, 0.0)
                T.copy(Beta[bbp, i_tsp, h0vp], beta_h[:, 0:BH_V])
                T.copy(beta_h, beta_f)
                T.tile.fill(a_agg, 0.0)
                T.tile.fill(b_agg, 0.0)
                for h in T.serial(BH_V):
                    T.copy(Q[bbp, i_tsp : i_tsp + SCS, h0vp + h, :], q_h_row)
                    T.copy(K[bbp, i_tsp : i_tsp + SCS, h0vp + h, :], k_h_row)
                    T.copy(GK[bbp, i_tsp : i_tsp + SCS, h0vp + h, :], g2_row)
                    T.tile.cast(q_f_row, q_h_row, "CAST_NONE", SCS * DK)
                    T.tile.cast(k_f_row, k_h_row, "CAST_NONE", SCS * DK)
                    T.tile.broadcast(bc_row, g2_row[anc : anc + 1, :], axis=0)
                    T.tile.sub(e, bc_row, g2_row)
                    T.tile.mul(e, e, LN2)
                    T.tile.exp(e, e)
                    T.tile.mul(kgj, k_f_row, e)
                    T.tile.sub(e, g2_row, bc_row)
                    T.tile.mul(e, e, LN2)
                    T.tile.exp(e, e)
                    T.tile.mul(q_f_row, q_f_row, e)
                    T.tile.mul(e, k_f_row, e)
                    # fold beta into K'' (see the peeled-0 site)
                    T.tile.compare(eq_m, j16b, h, "EQ")
                    T.tile.select(beta_sel, eq_m, beta_f, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.reduce_sum(beta_sel, beta_col, dim=-1)
                    T.tile.broadcast(bc_row, beta_col, axis=1)
                    T.tile.mul(e, e, bc_row)
                    T.copy(q_f_row, a_agg[2 * SCS * h : 2 * SCS * h + SCS, :])
                    T.copy(e, a_agg[2 * SCS * h + SCS : 2 * SCS * h + 2 * SCS, :])
                    T.copy(kgj, b_agg[SCS * h : SCS * h + SCS, :])
                T.copy(a_agg, workspace_a[cid, slot, vid * AMV : vid * AMV + AMV, :])
                T.copy(b_agg, workspace_b[cid, slot, vid * BNV : vid * BNV + BNV, :])

                # -- C: gemm task pt -> o_relay slot t%NSLOT --
                for gg in T.serial(NG):
                    T.copy(workspace_a[cid, slot, gg * AM : gg * AM + AM, :], A_l1)
                    T.copy(workspace_b[cid, slot, gg * BN : gg * BN + BN, :], B_l1)
                    T.gemm_v0(A_l1, B_l1, C_l0c, transpose_B=True, init=True)
                    T.copy(C_l0c, o_relay[cid, slot, gg, :, :])
                T.set_cross_flag("FIX", FLAG_BASE + t % 2)

    return main


def fla_chunk_intra_token_parallel(q, k, gk, beta, chunk_size=64, sub_chunk_size=16):
    """Host wrapper: domain asserts (pure Python integer/dtype checks) +
    JIT launch. Returns (Aqk [B,S,H,chunk_size], Akk [B,S,H,sub_chunk_size]),
    both bfloat16, allocated by tilelang (out_idx=[-2, -1])."""
    B, S, H, DK = q.shape
    CS, SCS = chunk_size, sub_chunk_size

    if S % CS != 0:
        raise ValueError(f"S={S} must be divisible by chunk_size={CS}")
    if CS % SCS != 0:
        raise ValueError(f"chunk_size={CS} must be divisible by sub_chunk_size={SCS}")
    if SCS < 1 or CS < SCS:
        raise ValueError(f"invalid chunk/sub_chunk sizes: {CS}/{SCS}")
    if CS & (CS - 1) or SCS & (SCS - 1):
        # tile alignment: non-pow2 chunk sizes crash the TVM compiler
        raise ValueError(f"chunk_size={CS} and sub_chunk_size={SCS} must be powers of two")
    # 192KB UB coexistence at the largest head group (BH=8) bounds the
    # operand accumulators a_agg/b_agg, whose row counts scale with
    # BOTH DK and SCS (and the drain staging scales with CS); the
    # pairwise-safe domain is SCS <= 16 and CS <= 128 at DK <= 128.
    if SCS > 16:
        raise ValueError(f"sub_chunk_size={SCS} exceeds the 192KB unified-buffer budget of the BH=8 head group (supported: SCS <= 16)")
    if CS > 128:
        raise ValueError(f"chunk_size={CS} exceeds the 192KB unified-buffer budget of the BH=8 head group (supported: CS <= 128)")
    if DK % 16 != 0 or DK < 32:
        raise ValueError(f"DK={DK} must be a multiple of 16 and >= 32")
    # 192KB UB coexistence at the largest head group (BH=8) bounds DK
    # to 128; larger DK is out of scope for this example.
    if DK > 128:
        raise ValueError(f"DK={DK} exceeds the 192KB unified-buffer budget of the BH=8 head group (supported: DK <= 128)")
    if H % 2 != 0:
        raise ValueError(f"H={H} must be divisible by 2 (minimum head group)")
    BH = _pick_head_group(H)
    if BH == 0:
        raise ValueError(f"H={H} must be divisible by 2 (minimum head group)")
    if BH * SCS < 16:
        # gemm_v0 L0B/L0C N-fractal lower bound
        raise ValueError(f"BH*SCS={BH * SCS} must be >= 16 (gemm N-fractal lower bound; got BH={BH}, SCS={SCS})")
    if q.dtype is not torch.bfloat16 or k.dtype is not torch.bfloat16:
        raise ValueError("q/k must be bfloat16")
    if gk.dtype is not torch.float32:
        raise ValueError("gk must be float32")
    if beta.dtype is not torch.bfloat16:
        raise ValueError("beta must be bfloat16")
    for name, t in (("q", q), ("k", k), ("gk", gk), ("beta", beta)):
        if not t.is_contiguous():
            raise ValueError(f"input '{name}' must be contiguous")

    # Numerical stability dispatch (log2 domain): the factored decay
    # computes Q' = q*E+, K' = k*E- (Aqk path) and K'' = beta*k*E+ (Akk
    # path) in fp32. E+/- = 2^(+-dg) with dg the raw gate difference, so
    # log2|E+/-| <= span (the max per-(b, subchunk, head) gate span);
    # the products stay finite iff
    #     span < 120,
    #     log2|q| + span < 120, log2|k| + span < 120,
    #     log2|beta| + log2|k| + span < 120.
    # All checks run on log2 values (bf16 can carry magnitudes up to
    # ~2^128, not 2^16), so no check formula can overflow itself. When
    # any bound fails the wrapper switches to the stable causal-block
    # kernel instead of rejecting the input.
    if _intermediates_risk_overflow(q, k, gk, beta, CS, SCS):
        return _stable_launch(q, k, gk, beta, CS, SCS)

    kernel = fla_chunk_intra_token_parallel_kernel(B, S, H, DK, CS, SCS, BH)
    return kernel(q, k, gk, beta)


_STAT_BLK = 16384


@tilelang.jit(out_idx=[-1], pass_configs=PASS_CONFIGS)
def _stat_kernel(NQ, NB, BLK):
    """Fused multi-core numerical statistics: one streaming pass over the
    four inputs. gk is loaded once and reduced to per-core min AND max;
    q/k/beta are reduced to per-core abs maxima. The caller merges the
    [CORE_NUM, 5] per-core partials on the host."""
    NBLKQ = (NQ + CORE_NUM * BLK - 1) // (CORE_NUM * BLK)
    NBLKB = (NB + CORE_NUM * BLK - 1) // (CORE_NUM * BLK)

    @T.prim_func
    def main(
        Q: T.Tensor((NQ,), "bfloat16"),  # type: ignore
        K: T.Tensor((NQ,), "bfloat16"),  # type: ignore
        GK: T.Tensor((NQ,), "float32"),  # type: ignore
        Beta: T.Tensor((NB,), "bfloat16"),  # type: ignore
        Stats: T.Tensor((CORE_NUM, 5), "float32"),  # type: ignore
    ):
        with T.Kernel(CORE_NUM, is_npu=True) as (cid, vid):
            g_blk = T.alloc_ub([BLK], "float32")
            q_blk = T.alloc_ub([BLK], "bfloat16")
            q_f = T.alloc_ub([BLK], "float32")
            red = T.alloc_ub([1], "float32")
            gmin_acc = T.alloc_ub([1], "float32")
            gmax_acc = T.alloc_ub([1], "float32")
            qa_acc = T.alloc_ub([1], "float32")
            ka_acc = T.alloc_ub([1], "float32")
            ba_acc = T.alloc_ub([1], "float32")
            T.tile.fill(gmin_acc, 3.0e38)
            T.tile.fill(gmax_acc, -3.0e38)
            T.tile.fill(qa_acc, 0.0)
            T.tile.fill(ka_acc, 0.0)
            T.tile.fill(ba_acc, 0.0)
            # gk: one load, min and max together
            for i in T.serial(NBLKQ):
                off = (cid * NBLKQ + i) * BLK
                if off < NQ:
                    T.copy(GK[off : off + BLK], g_blk)
                    T.reduce_min(g_blk, red, dim=0)
                    T.tile.min(gmin_acc, gmin_acc, red)
                    T.reduce_max(g_blk, red, dim=0)
                    T.tile.max(gmax_acc, gmax_acc, red)
            # q / k abs maxima (bf16 -> fp32 via cross-dtype UB copy)
            for i in T.serial(NBLKQ):
                off = (cid * NBLKQ + i) * BLK
                if off < NQ:
                    T.copy(Q[off : off + BLK], q_blk)
                    T.copy(q_blk, q_f)
                    T.tile.abs(q_f, q_f)
                    T.reduce_max(q_f, red, dim=0)
                    T.tile.max(qa_acc, qa_acc, red)
            for i in T.serial(NBLKQ):
                off = (cid * NBLKQ + i) * BLK
                if off < NQ:
                    T.copy(K[off : off + BLK], q_blk)
                    T.copy(q_blk, q_f)
                    T.tile.abs(q_f, q_f)
                    T.reduce_max(q_f, red, dim=0)
                    T.tile.max(ka_acc, ka_acc, red)
            # beta abs max
            for i in T.serial(NBLKB):
                off = (cid * NBLKB + i) * BLK
                if off < NB:
                    T.copy(Beta[off : off + BLK], q_blk)
                    T.copy(q_blk, q_f)
                    T.tile.abs(q_f, q_f)
                    T.reduce_max(q_f, red, dim=0)
                    T.tile.max(ba_acc, ba_acc, red)
            T.copy(gmin_acc, Stats[cid, 0:1])
            T.copy(gmax_acc, Stats[cid, 1:2])
            T.copy(qa_acc, Stats[cid, 2:3])
            T.copy(ka_acc, Stats[cid, 3:4])
            T.copy(ba_acc, Stats[cid, 4:5])

    return main


@tilelang.jit(out_idx=[-2, -1], pass_configs=PASS_CONFIGS)
def _stable_kernel(B, S, H, DK, CS=64, SCS=16):
    """Generic FP32 vector fallback: per-(batch, subchunk, head) tasks
    compute, for every causal pair (i, j <= i), the raw gate difference
    g_i - g_j and the decay factor 2^(g_i - g_j) directly (no mid-anchor
    factorization, no beta post-multiply):
        kgj = K_j * 2^(g_i - g_j)
        Aqk[b, i, h, j % CS]  = sum_d Q_i * kgj
        Akk[b, i, h, j - i_ts] = sum_d (beta_i * K_i) * kgj   (j < i)
    Every intermediate stays finite whenever the true result is
    representable. Supports every legal SCS."""
    NSC = S // SCS
    NBLK = B * NSC * H
    CORE_EFF = min(CORE_NUM, NBLK)
    TPT = (NBLK + CORE_EFF - 1) // CORE_EFF

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        K: T.Tensor((B, S, H, DK), "bfloat16"),  # type: ignore
        GK: T.Tensor((B, S, H, DK), "float32"),  # type: ignore
        Beta: T.Tensor((B, S, H), "bfloat16"),  # type: ignore
        Aqk: T.Tensor((B, S, H, CS), "bfloat16"),  # type: ignore
        Akk: T.Tensor((B, S, H, SCS), "bfloat16"),  # type: ignore
    ):
        with T.Kernel(CORE_EFF, is_npu=True) as (cid, vid):
            q_h = T.alloc_ub([SCS, DK], "bfloat16")
            k_h = T.alloc_ub([SCS, DK], "bfloat16")
            beta_h = T.alloc_ub([SCS], "bfloat16")
            q_f = T.alloc_ub([SCS, DK], "float32")
            k_f = T.alloc_ub([SCS, DK], "float32")
            g_f = T.alloc_ub([SCS, DK], "float32")
            beta_f = T.alloc_ub([SCS], "float32")
            e_row = T.alloc_ub([1, DK], "float32")
            gi_row = T.alloc_ub([1, DK], "float32")
            gj_row = T.alloc_ub([1, DK], "float32")
            kj_row = T.alloc_ub([1, DK], "float32")
            qi_row = T.alloc_ub([1, DK], "float32")
            ki_row = T.alloc_ub([1, DK], "float32")
            s1 = T.alloc_ub([1], "float32")
            out1 = T.alloc_ub([1], "bfloat16")
            aqk_h = T.alloc_ub([SCS, CS], "bfloat16")
            akk_h = T.alloc_ub([SCS, SCS], "bfloat16")
            for t in T.serial(TPT):
                tid = cid + t * CORE_EFF
                if tid < NBLK:
                    h = tid % H
                    s = (tid // H) % NSC
                    b = tid // (H * NSC)
                    i_ts = s * SCS
                    T.copy(Q[b, i_ts : i_ts + SCS, h, :], q_h)
                    T.copy(K[b, i_ts : i_ts + SCS, h, :], k_h)
                    T.copy(GK[b, i_ts : i_ts + SCS, h, :], g_f)
                    T.copy(Beta[b, i_ts : i_ts + SCS, h], beta_h)
                    T.copy(q_h, q_f)
                    T.copy(k_h, k_f)
                    T.copy(beta_h, beta_f)
                    T.tile.fill(aqk_h, 0.0)
                    T.copy(aqk_h, Aqk[b, i_ts : i_ts + SCS, h, :])
                    T.tile.fill(akk_h, 0.0)
                    T.copy(akk_h, Akk[b, i_ts : i_ts + SCS, h, :])
                    for i in T.serial(SCS):
                        T.copy(g_f[i : i + 1, :], gi_row)
                        T.copy(q_f[i : i + 1, :], qi_row)
                        for j in T.serial(i + 1):
                            # kgj_j = K_j * 2^(g_i - g_j)
                            T.copy(g_f[j : j + 1, :], gj_row)
                            T.tile.sub(e_row, gi_row, gj_row)
                            T.tile.mul(e_row, e_row, LN2)
                            T.tile.exp(e_row, e_row)
                            T.copy(k_f[j : j + 1, :], kj_row)
                            T.tile.mul(e_row, kj_row, e_row)
                            # Aqk[i, j] = sum_d Q_i * kgj_j
                            T.tile.mul(e_row, qi_row, e_row)
                            T.reduce_sum(e_row, s1, dim=1)
                            T.copy(s1, out1)
                            T.copy(out1, Aqk[b, i_ts + i : i_ts + i + 1, h, s * SCS + j : s * SCS + j + 1])
                            # Akk[i, j] = sum_d (beta_i * K_i) * kgj_j, j < i
                            if j < i:
                                T.copy(g_f[j : j + 1, :], gj_row)
                                T.tile.sub(e_row, gi_row, gj_row)
                                T.tile.mul(e_row, e_row, LN2)
                                T.tile.exp(e_row, e_row)
                                T.tile.mul(e_row, kj_row, e_row)
                                T.copy(k_f[i : i + 1, :], ki_row)
                                T.tile.mul(ki_row, ki_row, beta_f[i])
                                T.tile.mul(e_row, ki_row, e_row)
                                T.reduce_sum(e_row, s1, dim=1)
                                T.copy(s1, out1)
                                T.copy(out1, Akk[b, i_ts + i : i_ts + i + 1, h, j : j + 1])

    return main


def _stable_launch(q, k, gk, beta, CS, SCS):
    """Stable fallback: direct pairwise-decay FP32 vector computation.
    Correct for every legal SCS; not performance-tuned (the fallback
    only runs for inputs that would overflow the fast kernel)."""
    B, S, H, DK = q.shape
    kernel = _stable_kernel(B, S, H, DK, CS, SCS)
    return kernel(q, k, gk, beta)


def _intermediates_risk_overflow(q, k, gk, beta, CS, SCS):
    """log2-domain check for the fast-path fp32 intermediates.

    The fused stat kernel streams the four inputs once (gk loads once and
    yields per-core min AND max; q/k/beta yield per-core abs maxima); the
    host merges the per-core partials in one read and does the log2-domain
    comparisons. Only when the global gate span already reaches 120 does
    the check refine to the per-(b, subchunk, head) span (the anchor
    subtraction runs inside each such group). bf16 magnitudes run up to
    ~2^128 (not 2^16), so the amplitudes are always taken into account.
    """
    B, S, H, DK = q.shape
    NQ = B * S * H * DK
    NB = B * S * H
    kernel = _stat_kernel(NQ, NB, _STAT_BLK)
    stats = kernel(q.view(-1), k.view(-1), gk.view(-1), beta.view(-1))
    vals = stats.tolist()
    gmin = min(row[0] for row in vals)
    gmax = max(row[1] for row in vals)
    qa = max(row[2] for row in vals)
    ka = max(row[3] for row in vals)
    ba = max(row[4] for row in vals)
    span = gmax - gmin
    if span >= 120.0:
        # Deep global range: refine to the per-(b, subchunk, head) span.
        gv = gk.view(B, S // SCS, SCS, H, DK)
        span = float((gv.amax(dim=(2, 4)) - gv.amin(dim=(2, 4))).max())
        if span >= 120.0:
            # E+/- = 2^(+-dg) leaves fp32 beyond ~2^127; 120 keeps margin.
            return True
    tiny = torch.finfo(torch.float32).tiny
    lq = math.log2(max(qa, tiny))
    lk = math.log2(max(ka, tiny))
    lb = math.log2(max(ba, tiny))
    # q*E+ / k*E+/- / beta*k*E+ must stay inside 2^120.
    return (lq + span >= 120.0) or (lk + span >= 120.0) or (lb + lk + span >= 120.0)


if __name__ == "__main__":
    # CI smoke entry: minimal shape, output-shape/finite checks;
    # accuracy lives in test_fla_chunk_intra_token_parallel.py.
    import torch_npu  # noqa: F401  (registers .npu() on torch)

    tilelang.cache.clear_cache()
    B, S, H, DK, CS, SCS = 1, 64, 8, 64, 64, 16

    gen = torch.Generator().manual_seed(42)
    q = torch.randn(B, S, H, DK, generator=gen).to(torch.bfloat16)
    k = torch.randn(B, S, H, DK, generator=gen).to(torch.bfloat16)
    beta = torch.randn(B, S, H, generator=gen).to(torch.bfloat16)
    gk = torch.nn.functional.logsigmoid(torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32))
    gk = gk.view(B, S // CS, CS, H, DK).cumsum(dim=2).view(B, S, H, DK)

    aqk, akk = fla_chunk_intra_token_parallel(q.npu(), k.npu(), gk.npu(), beta.npu())
    torch.npu.synchronize()
    assert aqk.shape == (B, S, H, CS) and aqk.dtype is torch.bfloat16
    assert akk.shape == (B, S, H, SCS) and akk.dtype is torch.bfloat16
    for name, out in (("Aqk", aqk), ("Akk", akk)):
        assert torch.isfinite(out.float()).all().item(), f"{name} contains NaN/Inf"
    print(f"[SMOKE_PASS] fla_chunk_intra_token_parallel B={B} S={S} H={H} DK={DK} chunk={CS} sub_chunk={SCS} bf16")
    print("Test Passed!")
