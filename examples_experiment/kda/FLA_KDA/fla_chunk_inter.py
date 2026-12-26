"""fla_chunk_inter: KDA chunked bwd inter-chunk gradients (dq/dk/dw/dg) on
Ascend 910B3 (fp32 only, bshd contiguous layouts). Per chunk and
head it computes dq = scale * (do @ h^T) * 2^g, dk = (v @ dh^T) * 2^(gn - g),
dw = -(dv @ h^T), and dg = q*dq - k*dk + last_row * (dgk + sum_t dk*k) with
dgk = diag(h @ dh^T) * 2^gn (gn = the chunk's last row of g). It is a single
fused CV kernel: the C engine runs the gemms on GM->L1 direct reads into a
fused GM relay, and the V engine drains the previous task one iteration
behind with the gate chains, column reduce, and GM writes.
"""

import tilelang
import torch
from tilelang import language as T

# 2^x is computed as exp(x * ln2): exp2 has no Ascend backend.
LN2 = 0.6931471805599453
# fixed-core grid (all 910B3 cube cores) and relay ring depth (drain lag margin)
CORE_NUM = 20
NSLOT = 4

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    # mandatory: without it MTE2/MTE3 race on the same UB buffer
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


def _check_shape(B, S, H, DK, DV, chunk_size, block_DK=None):
    """Domain gate: reject inputs outside the supported domain (a trailing
    partial chunk has no h/dh state, so S % 64 != 0 is mathematically
    undefined). Returns the adaptive block_DK: 64 when DK % 64 == 0 and
    DV >= 128, else 32 -- a performance choice only, both paths cover the
    whole domain."""
    if chunk_size != 64:
        raise ValueError(f"chunk_size={chunk_size} unsupported: only 64 (fixed chunked data model)")
    if S % chunk_size != 0:
        raise ValueError(
            f"S={S} not divisible by chunk_size={chunk_size}: mathematically undefined domain (a trailing partial chunk has no h/dh state)"
        )
    if DK % 32 != 0:
        raise ValueError(f"DK={DK} must be a multiple of 32 (block_DK exact split)")
    if DV % 16 != 0 or DV < 64:
        raise ValueError(f"DV={DV} must be a multiple of 16 and >= 64 (gemm K fractals + 32B alignment)")
    if B < 1 or H < 1:
        raise ValueError(f"B={B}, H={H} must be >= 1")
    if block_DK is None:
        block_DK = 64 if (DK % 64 == 0 and DV >= 128) else 32
    if block_DK not in (32, 64):
        raise ValueError(f"block_DK={block_DK} must be 32 or 64")
    if DK % block_DK != 0:
        raise ValueError(f"DK={DK} not divisible by block_DK={block_DK}")
    return block_DK


# ============================================================================
# Fused kernel: out_idx = dq/dk/dw/dg, workspace_idx = the ddr relay GM
# workspace (indices are absolute, never negative).
# ============================================================================
@tilelang.jit(out_idx=[9, 10, 11, 12], workspace_idx=[8], pass_configs=PASS_CONFIGS)
def fla_chunk_inter(B, S, H, DK, DV, scale=1.0, chunk_size=64, block_DK=None):
    block_DK = _check_shape(B, S, H, DK, DV, chunk_size, block_DK)
    BS = chunk_size
    NT = S // BS
    NK = DK // block_DK
    GRID = NT * B * H
    # fixed-core striped decomposition: core cid handles tasks cid + t*CORE_EFF
    CORE_EFF = min(CORE_NUM, GRID)
    L = GRID // CORE_EFF + 2  # +2 slack: 1-late drain tail + redirect redo
    # fused 4-segment relay rows: [0,BS)=dq | [BS,2BS)=dk | [2BS,2BS+bDK)=dgm
    # | [2BS+bDK,3BS+bDK)=dw' (dw sign folded on the drain side)
    WS_F = (CORE_EFF, NSLOT * NK, 3 * BS + block_DK, block_DK)
    # PIPE eligibility: static per-bk slot selection needs NK <= 2, and the
    # versioned L1 working set must fit the 512KB L1.
    L1_CAP = 524032
    PIPE = (NK <= 2) and (6 * BS * DV * 4 + 4 * block_DK * DV * 4) <= L1_CAP
    # Single-buffer fallback L1 demand: do/v/dv [BS,DV] + h/dh [bDK,DV] are
    # all live across the bk loop. When it overflows the L1 cap the fallback
    # stages the four gemms as DV-chunked accumulations instead (chunk 0
    # init=True, the rest init=False), so every legal shape fits L1. The
    # chunk parameters are computed unconditionally so the kernel closure
    # always sees them; they are only referenced when CHUNKED is true.
    FALLBACK_L1 = (3 * BS + 2 * block_DK) * DV * 4
    CHUNKED = (not PIPE) and FALLBACK_L1 > L1_CAP
    # Two operand sets (wide + narrower tail) stay live; the worst case
    # (wide + tail) is bounded by 2*wide, which the selection keeps under
    # the cap. Chunk widths are 16-multiples (DV is too), and the chunked
    # path only runs when DV > 2*W, so chunk 0 is always wide.
    CHUNK_COEFF = (3 * BS + 2 * block_DK) * 4
    W = min(128, (L1_CAP // 2) // CHUNK_COEFF // 16 * 16)
    NVC = (DV + W - 1) // W
    TW = DV - (NVC - 1) * W
    HAS_TAIL = TW not in (0, W)
    NWIDE = NVC - (1 if HAS_TAIL else 0)

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, DK), "float32"),
        K: T.Tensor((B, S, H, DK), "float32"),
        V: T.Tensor((B, S, H, DV), "float32"),
        G: T.Tensor((B, S, H, DK), "float32"),
        h: T.Tensor((B, NT, H, DK, DV), "float32"),
        dv: T.Tensor((B, S, H, DV), "float32"),
        DO: T.Tensor((B, S, H, DV), "float32"),
        Dh: T.Tensor((B, NT, H, DK, DV), "float32"),
        ddr_relay: T.Tensor(WS_F, "float32"),
        dq: T.Tensor((B, S, H, DK), "float32"),
        dk: T.Tensor((B, S, H, DK), "float32"),
        dw: T.Tensor((B, S, H, DK), "float32"),
        dg: T.Tensor((B, S, H, DK), "float32"),
    ):
        with T.Kernel(CORE_EFF, threads=1, is_npu=True) as (cid):
            # L0C accumulators (64KB at bDK=64); every gemm overwrites via
            # init=True, so no clear is needed.
            dq_frag = T.alloc_fragment((BS, block_DK), "float32")
            dk_frag = T.alloc_fragment((BS, block_DK), "float32")
            dw_frag = T.alloc_fragment((BS, block_DK), "float32")
            dgm_frag = T.alloc_fragment((block_DK, block_DK), "float32")
            # L1 gemm operands (allocated in the branch that uses them:
            # tvm.script scopes if-branch definitions to the branch).
            # UB drain working set (must stay within the ~196KB usable UB)
            ddr_ub = T.alloc_shared((3 * BS + block_DK, block_DK), "float32")
            dgkn_ub = T.alloc_shared((block_DK,), "float32")
            gn_ub = T.alloc_shared((block_DK,), "float32")
            gnexp_ub = T.alloc_shared((block_DK,), "float32")
            dgk_off_i32 = T.alloc_shared((block_DK,), "int32")
            dgk_off_u32 = T.alloc_shared((block_DK,), "uint32")
            g_ub = T.alloc_shared((BS, block_DK), "float32")
            gexp_ub = T.alloc_shared((BS, block_DK), "float32")
            gnd_ub = T.alloc_shared((BS, block_DK), "float32")
            q_ub = T.alloc_shared((BS, block_DK), "float32")
            k_ub = T.alloc_shared((BS, block_DK), "float32")
            dkk_ub = T.alloc_shared((BS, block_DK), "float32")
            dg_ub = T.alloc_shared((BS, block_DK), "float32")
            gexp_tmp = T.alloc_shared((block_DK, 8), "float32")  # row_expand_sub tmp (bDK=64)

            # gather byte offsets for the dgk diagonal extraction below
            T.tile.arith_progression(dgk_off_i32, 0, (block_DK + 1) * 4, block_DK)
            T.reinterpretcast(dgk_off_u32, dgk_off_i32, "uint32_t")
            # FIX head-set: primes drain(0) and balances slot 10's count
            T.set_cross_flag("FIX", 10)
            # DONE pre-fill: NSLOT-1 credits so produce(0..NSLOT-2) pass
            # through before any drain has returned a credit
            T.set_cross_flag("V", 5)
            T.set_cross_flag("V", 5)
            T.set_cross_flag("V", 5)

            if PIPE:
                # Pair-unrolled produce pipeline: task-parity left versions
                # + bk-parity right slots; the versioned buffers must stay
                # SEPARATE allocations (a [2,...] dynamic index defeats the
                # dependency tracker). Load order is fixed: head = this
                # body's bk=0 right operands, mid = next body's left set +
                # this body's bk=1 right; a cross-body tail load crashes
                # (the sync-insert pass drops the tail WAR), so do not
                # reorder.
                do_l1_0 = T.alloc_shared((BS, DV), "float32")
                do_l1_1 = T.alloc_shared((BS, DV), "float32")
                v_l1_0 = T.alloc_shared((BS, DV), "float32")
                v_l1_1 = T.alloc_shared((BS, DV), "float32")
                dv_l1_0 = T.alloc_shared((BS, DV), "float32")
                dv_l1_1 = T.alloc_shared((BS, DV), "float32")
                h_s0 = T.alloc_shared((block_DK, DV), "float32")
                dh_s0 = T.alloc_shared((block_DK, DV), "float32")
                h_s1 = T.alloc_shared((block_DK, DV), "float32")
                dh_s1 = T.alloc_shared((block_DK, DV), "float32")
                # prologue: iteration-0's left set (task cid, always in-domain)
                bh = cid % H
                bt = cid // H
                bs = bt % NT
                bb = bt // NT
                s0 = bs * BS
                T.copy(DO[bb, s0 : s0 + BS, bh, 0:DV], do_l1_0)
                T.copy(V[bb, s0 : s0 + BS, bh, 0:DV], v_l1_0)
                T.copy(dv[bb, s0 : s0 + BS, bh, 0:DV], dv_l1_0)
                L_PAIRS = L // 2
                HAS_TAIL = (L % 2) == 1
                for jj in T.serial(L_PAIRS):
                    # consume one back-pressure credit before any C-side issue
                    T.wait_cross_flag(5, "MTE1")
                    # head: this body's bk=0 right operands (anchors the body's WAR gate)
                    tid_p = cid + (2 * jj) * CORE_EFF
                    pt = T.if_then_else(tid_p < GRID, tid_p, cid)  # redirect redo
                    slot = (2 * jj) % NSLOT
                    bh = pt % H
                    bt = pt // H
                    bs = bt % NT
                    bb = bt // NT
                    s0 = bs * BS
                    T.copy(h[bb, bs, bh, 0:block_DK, 0:DV], h_s0)
                    T.copy(Dh[bb, bs, bh, 0:block_DK, 0:DV], dh_s0)
                    T.gemm_v0(do_l1_0, h_s0, dq_frag, transpose_B=True, init=True)  # do @ h^T
                    T.gemm_v0(v_l1_0, dh_s0, dk_frag, transpose_B=True, init=True)  # v @ dh^T
                    T.gemm_v0(dv_l1_0, h_s0, dw_frag, transpose_B=True, init=True)  # +(dv @ h^T)
                    T.gemm_v0(h_s0, dh_s0, dgm_frag, transpose_B=True, init=True)  # h @ dh^T
                    T.copy(dq_frag, ddr_relay[cid, slot * NK, 0:BS, 0:block_DK])
                    T.copy(dk_frag, ddr_relay[cid, slot * NK, BS : 2 * BS, 0:block_DK])
                    T.copy(dgm_frag, ddr_relay[cid, slot * NK, 2 * BS : 2 * BS + block_DK, 0:block_DK])
                    T.copy(
                        dw_frag,
                        ddr_relay[cid, slot * NK, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                    )
                    # mid: next body's left set + this body's bk=1 right
                    tid_n = cid + (2 * jj + 1) * CORE_EFF
                    pt_n = T.if_then_else(tid_n < GRID, tid_n, cid)  # redirect
                    bhn = pt_n % H
                    btn = pt_n // H
                    bsn = btn % NT
                    bbn = btn // NT
                    s0n = bsn * BS
                    T.copy(DO[bbn, s0n : s0n + BS, bhn, 0:DV], do_l1_1)
                    T.copy(V[bbn, s0n : s0n + BS, bhn, 0:DV], v_l1_1)
                    T.copy(dv[bbn, s0n : s0n + BS, bhn, 0:DV], dv_l1_1)
                    if NK == 2:
                        T.copy(h[bb, bs, bh, block_DK : 2 * block_DK, 0:DV], h_s1)
                        T.copy(Dh[bb, bs, bh, block_DK : 2 * block_DK, 0:DV], dh_s1)
                    if NK == 2:
                        T.gemm_v0(do_l1_0, h_s1, dq_frag, transpose_B=True, init=True)
                        T.gemm_v0(v_l1_0, dh_s1, dk_frag, transpose_B=True, init=True)
                        T.gemm_v0(dv_l1_0, h_s1, dw_frag, transpose_B=True, init=True)
                        T.gemm_v0(h_s1, dh_s1, dgm_frag, transpose_B=True, init=True)
                        T.copy(dq_frag, ddr_relay[cid, slot * NK + 1, 0:BS, 0:block_DK])
                        T.copy(dk_frag, ddr_relay[cid, slot * NK + 1, BS : 2 * BS, 0:block_DK])
                        T.copy(
                            dgm_frag,
                            ddr_relay[cid, slot * NK + 1, 2 * BS : 2 * BS + block_DK, 0:block_DK],
                        )
                        T.copy(
                            dw_frag,
                            ddr_relay[cid, slot * NK + 1, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                        )
                    # FIX: 1-late handoff, releases drain(j+1)
                    T.set_cross_flag("FIX", 10)
                    # drain task j-1 (the j=0 slot read is garbage, idempotently overwritten)
                    tid_d = cid + (2 * jj - 1) * CORE_EFF
                    dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                    dslotA = (2 * jj + NSLOT - 1) % NSLOT
                    bh = dt % H
                    bt = dt // H
                    bs = bt % NT
                    bb = bt // NT
                    s0 = bs * BS
                    # 1-late: wait for produce(j-1)
                    T.wait_cross_flag(10, "V")
                    for bk in range(NK):
                        dk0 = bk * block_DK
                        # fused 4-segment readback: dq|dk|dgm|dw' in one copy
                        T.copy(
                            ddr_relay[cid, dslotA * NK + bk, 0 : 3 * BS + block_DK, 0:block_DK],
                            ddr_ub,
                        )
                        T.copy(G[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], g_ub)
                        T.copy(G[bb, s0 + BS - 1, bh, dk0 : dk0 + block_DK], gn_ub)  # chunk last row (gn)
                        T.copy(Q[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], q_ub)
                        T.copy(K[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], k_ub)
                        # g/gn stay raw: the dk gate subtracts the raw pair
                        # first and scales the difference by ln2 (a
                        # pre-scaled subtraction loses the difference to
                        # catastrophic cancellation for large |g|)
                        # dq = dq_raw * scale * 2^g, in place in the relay band
                        T.tile.mul(gexp_ub, g_ub, LN2)
                        T.tile.exp(gexp_ub, gexp_ub)
                        T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], gexp_ub)
                        if scale != 1.0:
                            T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], scale)
                        # dgk = diag(dgm) * 2^gn (gather extracts the diagonal)
                        T.tile.gather(dgkn_ub, ddr_ub[2 * BS : 2 * BS + block_DK, 0:block_DK], dgk_off_u32, 0)
                        T.tile.mul(gnexp_ub, gn_ub, LN2)
                        T.tile.exp(gnexp_ub, gnexp_ub)
                        T.tile.mul(dgkn_ub, dgkn_ub, gnexp_ub)
                        # dk = dk_raw * 2^(gn - g): row gate without T.tile.broadcast
                        if block_DK == 64:
                            # 256B rows: transpose + row_expand_sub, then sign fix
                            T.tile.transpose(gexp_ub, g_ub)  # gT (gexp reused)
                            T.tile.row_expand_sub_experiment(gexp_ub, gexp_ub, gn_ub, gexp_tmp)
                            T.tile.mul(gexp_ub, gexp_ub, -1.0)
                            T.tile.mul(gexp_ub, gexp_ub, LN2)
                            T.tile.exp(gexp_ub, gexp_ub)
                            T.tile.transpose(gnd_ub, gexp_ub)
                        else:
                            # bDK=32: literal per-row sub
                            for t in T.unroll(BS):
                                T.tile.sub(gnd_ub[t, 0:block_DK], gn_ub, g_ub[t, 0:block_DK])
                            T.tile.mul(gnd_ub, gnd_ub, LN2)
                            T.tile.exp(gnd_ub, gnd_ub)
                        T.tile.mul(ddr_ub[BS : 2 * BS, 0:block_DK], ddr_ub[BS : 2 * BS, 0:block_DK], gnd_ub)
                        # dw = -dw' (fp32 in-place negate is exact)
                        T.tile.mul(
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            -1.0,
                        )
                        # dkk = dk * k (dg's negative term and the tree input)
                        T.tile.mul(dkk_ub, ddr_ub[BS : 2 * BS, 0:block_DK], k_ub)
                        T.tile.mul(dg_ub, q_ub, ddr_ub[0:BS, 0:block_DK])
                        T.tile.sub(dg_ub, dg_ub, dkk_ub)
                        # column sum via a literal halving tree (no T.reduce_sum)
                        for t0, kk0 in T.Parallel(32, block_DK):
                            dkk_ub[t0, kk0] = dkk_ub[t0, kk0] + dkk_ub[t0 + 32, kk0]
                        for t1, kk1 in T.Parallel(16, block_DK):
                            dkk_ub[t1, kk1] = dkk_ub[t1, kk1] + dkk_ub[t1 + 16, kk1]
                        for t2, kk2 in T.Parallel(8, block_DK):
                            dkk_ub[t2, kk2] = dkk_ub[t2, kk2] + dkk_ub[t2 + 8, kk2]
                        for t3, kk3 in T.Parallel(4, block_DK):
                            dkk_ub[t3, kk3] = dkk_ub[t3, kk3] + dkk_ub[t3 + 4, kk3]
                        for t4, kk4 in T.Parallel(2, block_DK):
                            dkk_ub[t4, kk4] = dkk_ub[t4, kk4] + dkk_ub[t4 + 2, kk4]
                        for kk5 in T.Parallel(block_DK):
                            dkk_ub[0, kk5] = dkk_ub[0, kk5] + dkk_ub[1, kk5]
                        # inject dgk + the row sum into the last row (no broadcast)
                        T.tile.add(dkk_ub[0, 0:block_DK], dkk_ub[0, 0:block_DK], dgkn_ub[0:block_DK])
                        T.tile.add(dg_ub[BS - 1, 0:block_DK], dg_ub[BS - 1, 0:block_DK], dkk_ub[0, 0:block_DK])
                        T.copy(ddr_ub[0:BS, 0:block_DK], dq[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        T.copy(ddr_ub[BS : 2 * BS, 0:block_DK], dk[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        T.copy(
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            dw[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK],
                        )
                        T.copy(dg_ub, dg[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                    # return one back-pressure credit (releases produce(j+NSLOT-1))
                    T.set_cross_flag("V", 5)

                    # consume one back-pressure credit before any C-side issue
                    T.wait_cross_flag(5, "MTE1")
                    tid_p = cid + (2 * jj + 1) * CORE_EFF
                    pt = T.if_then_else(tid_p < GRID, tid_p, cid)  # redirect redo
                    slot = (2 * jj + 1) % NSLOT
                    bh = pt % H
                    bt = pt // H
                    bs = bt % NT
                    bb = bt // NT
                    s0 = bs * BS
                    T.copy(h[bb, bs, bh, 0:block_DK, 0:DV], h_s0)
                    T.copy(Dh[bb, bs, bh, 0:block_DK, 0:DV], dh_s0)
                    T.gemm_v0(do_l1_1, h_s0, dq_frag, transpose_B=True, init=True)  # do @ h^T
                    T.gemm_v0(v_l1_1, dh_s0, dk_frag, transpose_B=True, init=True)  # v @ dh^T
                    T.gemm_v0(dv_l1_1, h_s0, dw_frag, transpose_B=True, init=True)  # +(dv @ h^T)
                    T.gemm_v0(h_s0, dh_s0, dgm_frag, transpose_B=True, init=True)  # h @ dh^T
                    T.copy(dq_frag, ddr_relay[cid, slot * NK, 0:BS, 0:block_DK])
                    T.copy(dk_frag, ddr_relay[cid, slot * NK, BS : 2 * BS, 0:block_DK])
                    T.copy(dgm_frag, ddr_relay[cid, slot * NK, 2 * BS : 2 * BS + block_DK, 0:block_DK])
                    T.copy(
                        dw_frag,
                        ddr_relay[cid, slot * NK, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                    )
                    tid_n = cid + (2 * jj + 1 + 1) * CORE_EFF
                    pt_n = T.if_then_else(tid_n < GRID, tid_n, cid)  # redirect
                    bhn = pt_n % H
                    btn = pt_n // H
                    bsn = btn % NT
                    bbn = btn // NT
                    s0n = bsn * BS
                    T.copy(DO[bbn, s0n : s0n + BS, bhn, 0:DV], do_l1_0)
                    T.copy(V[bbn, s0n : s0n + BS, bhn, 0:DV], v_l1_0)
                    T.copy(dv[bbn, s0n : s0n + BS, bhn, 0:DV], dv_l1_0)
                    if NK == 2:
                        T.copy(h[bb, bs, bh, block_DK : 2 * block_DK, 0:DV], h_s1)
                        T.copy(Dh[bb, bs, bh, block_DK : 2 * block_DK, 0:DV], dh_s1)
                    if NK == 2:
                        T.gemm_v0(do_l1_1, h_s1, dq_frag, transpose_B=True, init=True)
                        T.gemm_v0(v_l1_1, dh_s1, dk_frag, transpose_B=True, init=True)
                        T.gemm_v0(dv_l1_1, h_s1, dw_frag, transpose_B=True, init=True)
                        T.gemm_v0(h_s1, dh_s1, dgm_frag, transpose_B=True, init=True)
                        T.copy(dq_frag, ddr_relay[cid, slot * NK + 1, 0:BS, 0:block_DK])
                        T.copy(dk_frag, ddr_relay[cid, slot * NK + 1, BS : 2 * BS, 0:block_DK])
                        T.copy(
                            dgm_frag,
                            ddr_relay[cid, slot * NK + 1, 2 * BS : 2 * BS + block_DK, 0:block_DK],
                        )
                        T.copy(
                            dw_frag,
                            ddr_relay[cid, slot * NK + 1, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                        )
                    # FIX: 1-late handoff, releases drain(j+2)
                    T.set_cross_flag("FIX", 10)
                    # drain task j-1 (the j=0 slot read is garbage, idempotently overwritten)
                    tid_d = cid + (2 * jj + 1 - 1) * CORE_EFF
                    dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                    dslotB = (2 * jj + 1 + NSLOT - 1) % NSLOT
                    bh = dt % H
                    bt = dt // H
                    bs = bt % NT
                    bb = bt // NT
                    s0 = bs * BS
                    # 1-late: wait for produce(j-1)
                    T.wait_cross_flag(10, "V")
                    for bk in range(NK):
                        dk0 = bk * block_DK
                        T.copy(
                            ddr_relay[cid, dslotB * NK + bk, 0 : 3 * BS + block_DK, 0:block_DK],
                            ddr_ub,
                        )
                        T.copy(G[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], g_ub)
                        T.copy(G[bb, s0 + BS - 1, bh, dk0 : dk0 + block_DK], gn_ub)  # chunk last row (gn)
                        T.copy(Q[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], q_ub)
                        T.copy(K[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], k_ub)
                        T.tile.mul(gexp_ub, g_ub, LN2)
                        T.tile.exp(gexp_ub, gexp_ub)
                        T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], gexp_ub)
                        if scale != 1.0:
                            T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], scale)
                        T.tile.gather(dgkn_ub, ddr_ub[2 * BS : 2 * BS + block_DK, 0:block_DK], dgk_off_u32, 0)
                        T.tile.mul(gnexp_ub, gn_ub, LN2)
                        T.tile.exp(gnexp_ub, gnexp_ub)
                        T.tile.mul(dgkn_ub, dgkn_ub, gnexp_ub)
                        if block_DK == 64:
                            T.tile.transpose(gexp_ub, g_ub)
                            T.tile.row_expand_sub_experiment(gexp_ub, gexp_ub, gn_ub, gexp_tmp)
                            T.tile.mul(gexp_ub, gexp_ub, -1.0)
                            T.tile.mul(gexp_ub, gexp_ub, LN2)
                            T.tile.exp(gexp_ub, gexp_ub)
                            T.tile.transpose(gnd_ub, gexp_ub)
                        else:
                            for t in T.unroll(BS):
                                T.tile.sub(gnd_ub[t, 0:block_DK], gn_ub, g_ub[t, 0:block_DK])
                            T.tile.mul(gnd_ub, gnd_ub, LN2)
                            T.tile.exp(gnd_ub, gnd_ub)
                        T.tile.mul(ddr_ub[BS : 2 * BS, 0:block_DK], ddr_ub[BS : 2 * BS, 0:block_DK], gnd_ub)
                        T.tile.mul(
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            -1.0,
                        )
                        T.tile.mul(dkk_ub, ddr_ub[BS : 2 * BS, 0:block_DK], k_ub)
                        T.tile.mul(dg_ub, q_ub, ddr_ub[0:BS, 0:block_DK])
                        T.tile.sub(dg_ub, dg_ub, dkk_ub)
                        for t0, kk0 in T.Parallel(32, block_DK):
                            dkk_ub[t0, kk0] = dkk_ub[t0, kk0] + dkk_ub[t0 + 32, kk0]
                        for t1, kk1 in T.Parallel(16, block_DK):
                            dkk_ub[t1, kk1] = dkk_ub[t1, kk1] + dkk_ub[t1 + 16, kk1]
                        for t2, kk2 in T.Parallel(8, block_DK):
                            dkk_ub[t2, kk2] = dkk_ub[t2, kk2] + dkk_ub[t2 + 8, kk2]
                        for t3, kk3 in T.Parallel(4, block_DK):
                            dkk_ub[t3, kk3] = dkk_ub[t3, kk3] + dkk_ub[t3 + 4, kk3]
                        for t4, kk4 in T.Parallel(2, block_DK):
                            dkk_ub[t4, kk4] = dkk_ub[t4, kk4] + dkk_ub[t4 + 2, kk4]
                        for kk5 in T.Parallel(block_DK):
                            dkk_ub[0, kk5] = dkk_ub[0, kk5] + dkk_ub[1, kk5]
                        T.tile.add(dkk_ub[0, 0:block_DK], dkk_ub[0, 0:block_DK], dgkn_ub[0:block_DK])
                        T.tile.add(dg_ub[BS - 1, 0:block_DK], dg_ub[BS - 1, 0:block_DK], dkk_ub[0, 0:block_DK])
                        T.copy(ddr_ub[0:BS, 0:block_DK], dq[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        T.copy(ddr_ub[BS : 2 * BS, 0:block_DK], dk[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        T.copy(
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            dw[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK],
                        )
                        T.copy(dg_ub, dg[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                    # return one back-pressure credit (releases produce(j+NSLOT-1))
                    T.set_cross_flag("V", 5)

                if HAS_TAIL:
                    # consume one back-pressure credit before any C-side issue
                    T.wait_cross_flag(5, "MTE1")
                    tid_p = cid + (L - 1) * CORE_EFF
                    pt = T.if_then_else(tid_p < GRID, tid_p, cid)  # redirect redo
                    slot = (L - 1) % NSLOT
                    bh = pt % H
                    bt = pt // H
                    bs = bt % NT
                    bb = bt // NT
                    s0 = bs * BS
                    T.copy(h[bb, bs, bh, 0:block_DK, 0:DV], h_s0)
                    T.copy(Dh[bb, bs, bh, 0:block_DK, 0:DV], dh_s0)
                    T.gemm_v0(do_l1_0, h_s0, dq_frag, transpose_B=True, init=True)  # do @ h^T
                    T.gemm_v0(v_l1_0, dh_s0, dk_frag, transpose_B=True, init=True)  # v @ dh^T
                    T.gemm_v0(dv_l1_0, h_s0, dw_frag, transpose_B=True, init=True)  # +(dv @ h^T)
                    T.gemm_v0(h_s0, dh_s0, dgm_frag, transpose_B=True, init=True)  # h @ dh^T
                    T.copy(dq_frag, ddr_relay[cid, slot * NK, 0:BS, 0:block_DK])
                    T.copy(dk_frag, ddr_relay[cid, slot * NK, BS : 2 * BS, 0:block_DK])
                    T.copy(dgm_frag, ddr_relay[cid, slot * NK, 2 * BS : 2 * BS + block_DK, 0:block_DK])
                    T.copy(
                        dw_frag,
                        ddr_relay[cid, slot * NK, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                    )
                    tid_n = cid + (L - 1 + 1) * CORE_EFF
                    pt_n = T.if_then_else(tid_n < GRID, tid_n, cid)  # redirect
                    bhn = pt_n % H
                    btn = pt_n // H
                    bsn = btn % NT
                    bbn = btn // NT
                    s0n = bsn * BS
                    T.copy(DO[bbn, s0n : s0n + BS, bhn, 0:DV], do_l1_1)
                    T.copy(V[bbn, s0n : s0n + BS, bhn, 0:DV], v_l1_1)
                    T.copy(dv[bbn, s0n : s0n + BS, bhn, 0:DV], dv_l1_1)
                    if NK == 2:
                        T.copy(h[bb, bs, bh, block_DK : 2 * block_DK, 0:DV], h_s1)
                        T.copy(Dh[bb, bs, bh, block_DK : 2 * block_DK, 0:DV], dh_s1)
                    if NK == 2:
                        T.gemm_v0(do_l1_0, h_s1, dq_frag, transpose_B=True, init=True)
                        T.gemm_v0(v_l1_0, dh_s1, dk_frag, transpose_B=True, init=True)
                        T.gemm_v0(dv_l1_0, h_s1, dw_frag, transpose_B=True, init=True)
                        T.gemm_v0(h_s1, dh_s1, dgm_frag, transpose_B=True, init=True)
                        T.copy(dq_frag, ddr_relay[cid, slot * NK + 1, 0:BS, 0:block_DK])
                        T.copy(dk_frag, ddr_relay[cid, slot * NK + 1, BS : 2 * BS, 0:block_DK])
                        T.copy(
                            dgm_frag,
                            ddr_relay[cid, slot * NK + 1, 2 * BS : 2 * BS + block_DK, 0:block_DK],
                        )
                        T.copy(
                            dw_frag,
                            ddr_relay[cid, slot * NK + 1, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                        )
                    # FIX: 1-late handoff, releases the final drain
                    T.set_cross_flag("FIX", 10)
                    # drain task j-1 (the j=0 slot read is garbage, idempotently overwritten)
                    tid_d = cid + (L - 1 - 1) * CORE_EFF
                    dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                    dslotT = (L - 1 + NSLOT - 1) % NSLOT
                    bh = dt % H
                    bt = dt // H
                    bs = bt % NT
                    bb = bt // NT
                    s0 = bs * BS
                    # 1-late: wait for produce(j-1)
                    T.wait_cross_flag(10, "V")
                    for bk in range(NK):
                        dk0 = bk * block_DK
                        T.copy(
                            ddr_relay[cid, dslotT * NK + bk, 0 : 3 * BS + block_DK, 0:block_DK],
                            ddr_ub,
                        )
                        T.copy(G[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], g_ub)
                        T.copy(G[bb, s0 + BS - 1, bh, dk0 : dk0 + block_DK], gn_ub)  # chunk last row (gn)
                        T.copy(Q[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], q_ub)
                        T.copy(K[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], k_ub)
                        T.tile.mul(gexp_ub, g_ub, LN2)
                        T.tile.exp(gexp_ub, gexp_ub)
                        T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], gexp_ub)
                        if scale != 1.0:
                            T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], scale)
                        T.tile.gather(dgkn_ub, ddr_ub[2 * BS : 2 * BS + block_DK, 0:block_DK], dgk_off_u32, 0)
                        T.tile.mul(gnexp_ub, gn_ub, LN2)
                        T.tile.exp(gnexp_ub, gnexp_ub)
                        T.tile.mul(dgkn_ub, dgkn_ub, gnexp_ub)
                        if block_DK == 64:
                            T.tile.transpose(gexp_ub, g_ub)
                            T.tile.row_expand_sub_experiment(gexp_ub, gexp_ub, gn_ub, gexp_tmp)
                            T.tile.mul(gexp_ub, gexp_ub, -1.0)
                            T.tile.mul(gexp_ub, gexp_ub, LN2)
                            T.tile.exp(gexp_ub, gexp_ub)
                            T.tile.transpose(gnd_ub, gexp_ub)
                        else:
                            for t in T.unroll(BS):
                                T.tile.sub(gnd_ub[t, 0:block_DK], gn_ub, g_ub[t, 0:block_DK])
                            T.tile.mul(gnd_ub, gnd_ub, LN2)
                            T.tile.exp(gnd_ub, gnd_ub)
                        T.tile.mul(ddr_ub[BS : 2 * BS, 0:block_DK], ddr_ub[BS : 2 * BS, 0:block_DK], gnd_ub)
                        T.tile.mul(
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            -1.0,
                        )
                        T.tile.mul(dkk_ub, ddr_ub[BS : 2 * BS, 0:block_DK], k_ub)
                        T.tile.mul(dg_ub, q_ub, ddr_ub[0:BS, 0:block_DK])
                        T.tile.sub(dg_ub, dg_ub, dkk_ub)
                        for t0, kk0 in T.Parallel(32, block_DK):
                            dkk_ub[t0, kk0] = dkk_ub[t0, kk0] + dkk_ub[t0 + 32, kk0]
                        for t1, kk1 in T.Parallel(16, block_DK):
                            dkk_ub[t1, kk1] = dkk_ub[t1, kk1] + dkk_ub[t1 + 16, kk1]
                        for t2, kk2 in T.Parallel(8, block_DK):
                            dkk_ub[t2, kk2] = dkk_ub[t2, kk2] + dkk_ub[t2 + 8, kk2]
                        for t3, kk3 in T.Parallel(4, block_DK):
                            dkk_ub[t3, kk3] = dkk_ub[t3, kk3] + dkk_ub[t3 + 4, kk3]
                        for t4, kk4 in T.Parallel(2, block_DK):
                            dkk_ub[t4, kk4] = dkk_ub[t4, kk4] + dkk_ub[t4 + 2, kk4]
                        for kk5 in T.Parallel(block_DK):
                            dkk_ub[0, kk5] = dkk_ub[0, kk5] + dkk_ub[1, kk5]
                        T.tile.add(dkk_ub[0, 0:block_DK], dkk_ub[0, 0:block_DK], dgkn_ub[0:block_DK])
                        T.tile.add(dg_ub[BS - 1, 0:block_DK], dg_ub[BS - 1, 0:block_DK], dkk_ub[0, 0:block_DK])
                        T.copy(ddr_ub[0:BS, 0:block_DK], dq[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        T.copy(ddr_ub[BS : 2 * BS, 0:block_DK], dk[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        T.copy(
                            ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            dw[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK],
                        )
                        T.copy(dg_ub, dg[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                    # return one back-pressure credit (releases produce(j+NSLOT-1))
                    T.set_cross_flag("V", 5)
            else:
                # Fallback single-buffer loop (NK > 2 or the versioned L1
                # working set does not fit): produce(j) [C] then drain(j-1)
                # [V], same protocol and drain chain as the PIPE branch
                # above (the drain math comments live there). When the
                # single-buffer L1 demand itself overflows the cap, the
                # chunked branch below stages the gemms over DV chunks.
                if not CHUNKED:
                    do_l1 = T.alloc_shared((BS, DV), "float32")
                    v_l1 = T.alloc_shared((BS, DV), "float32")
                    dv_l1 = T.alloc_shared((BS, DV), "float32")
                    h_l1 = T.alloc_shared((block_DK, DV), "float32")
                    dh_l1 = T.alloc_shared((block_DK, DV), "float32")
                    for j in T.serial(L):
                        # consume one back-pressure credit before any C-side issue
                        T.wait_cross_flag(5, "MTE1")
                        tid_p = cid + j * CORE_EFF
                        pt = T.if_then_else(tid_p < GRID, tid_p, cid)  # redirect redo
                        slot = j % NSLOT
                        bh = pt % H
                        bt = pt // H
                        bs = bt % NT
                        bb = bt // NT
                        s0 = bs * BS
                        # left operands load once per task (NK-merge: no DK axis)
                        T.copy(DO[bb, s0 : s0 + BS, bh, 0:DV], do_l1)
                        T.copy(V[bb, s0 : s0 + BS, bh, 0:DV], v_l1)
                        T.copy(dv[bb, s0 : s0 + BS, bh, 0:DV], dv_l1)
                        for bk in range(NK):
                            dk0 = bk * block_DK
                            T.copy(h[bb, bs, bh, dk0 : dk0 + block_DK, 0:DV], h_l1)
                            T.copy(Dh[bb, bs, bh, dk0 : dk0 + block_DK, 0:DV], dh_l1)
                            T.gemm_v0(do_l1, h_l1, dq_frag, transpose_B=True, init=True)  # do @ h^T
                            T.gemm_v0(v_l1, dh_l1, dk_frag, transpose_B=True, init=True)  # v @ dh^T
                            T.gemm_v0(dv_l1, h_l1, dw_frag, transpose_B=True, init=True)  # +(dv @ h^T)
                            T.gemm_v0(h_l1, dh_l1, dgm_frag, transpose_B=True, init=True)  # h @ dh^T
                            T.copy(dq_frag, ddr_relay[cid, slot * NK + bk, 0:BS, 0:block_DK])
                            T.copy(dk_frag, ddr_relay[cid, slot * NK + bk, BS : 2 * BS, 0:block_DK])
                            T.copy(
                                dgm_frag,
                                ddr_relay[cid, slot * NK + bk, 2 * BS : 2 * BS + block_DK, 0:block_DK],
                            )
                            T.copy(
                                dw_frag,
                                ddr_relay[cid, slot * NK + bk, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            )
                        # FIX: 1-late handoff, releases drain(j+1)
                        T.set_cross_flag("FIX", 10)

                        # drain task j-1 (the j=0 slot read is garbage, idempotently overwritten)
                        tid_d = cid + (j - 1) * CORE_EFF
                        dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                        dslot = (j + NSLOT - 1) % NSLOT
                        bh = dt % H
                        bt = dt // H
                        bs = bt % NT
                        bb = bt // NT
                        s0 = bs * BS
                        # 1-late: wait for produce(j-1)
                        T.wait_cross_flag(10, "V")
                        for bk in range(NK):
                            dk0 = bk * block_DK
                            T.copy(
                                ddr_relay[cid, dslot * NK + bk, 0 : 3 * BS + block_DK, 0:block_DK],
                                ddr_ub,
                            )
                            T.copy(G[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], g_ub)
                            T.copy(G[bb, s0 + BS - 1, bh, dk0 : dk0 + block_DK], gn_ub)  # chunk last row (gn)
                            T.copy(Q[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], q_ub)
                            T.copy(K[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], k_ub)
                            T.tile.mul(gexp_ub, g_ub, LN2)
                            T.tile.exp(gexp_ub, gexp_ub)
                            T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], gexp_ub)
                            if scale != 1.0:
                                T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], scale)
                            T.tile.gather(dgkn_ub, ddr_ub[2 * BS : 2 * BS + block_DK, 0:block_DK], dgk_off_u32, 0)
                            T.tile.mul(gnexp_ub, gn_ub, LN2)
                            T.tile.exp(gnexp_ub, gnexp_ub)
                            T.tile.mul(dgkn_ub, dgkn_ub, gnexp_ub)
                            if block_DK == 64:
                                T.tile.transpose(gexp_ub, g_ub)
                                T.tile.row_expand_sub_experiment(gexp_ub, gexp_ub, gn_ub, gexp_tmp)
                                T.tile.mul(gexp_ub, gexp_ub, -1.0)
                                T.tile.mul(gexp_ub, gexp_ub, LN2)
                                T.tile.exp(gexp_ub, gexp_ub)
                                T.tile.transpose(gnd_ub, gexp_ub)
                            else:
                                for t in T.unroll(BS):
                                    T.tile.sub(gnd_ub[t, 0:block_DK], gn_ub, g_ub[t, 0:block_DK])
                                T.tile.mul(gnd_ub, gnd_ub, LN2)
                                T.tile.exp(gnd_ub, gnd_ub)
                            T.tile.mul(ddr_ub[BS : 2 * BS, 0:block_DK], ddr_ub[BS : 2 * BS, 0:block_DK], gnd_ub)
                            T.tile.mul(
                                ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                                ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                                -1.0,
                            )
                            T.tile.mul(dkk_ub, ddr_ub[BS : 2 * BS, 0:block_DK], k_ub)
                            T.tile.mul(dg_ub, q_ub, ddr_ub[0:BS, 0:block_DK])
                            T.tile.sub(dg_ub, dg_ub, dkk_ub)
                            for t0, kk0 in T.Parallel(32, block_DK):
                                dkk_ub[t0, kk0] = dkk_ub[t0, kk0] + dkk_ub[t0 + 32, kk0]
                            for t1, kk1 in T.Parallel(16, block_DK):
                                dkk_ub[t1, kk1] = dkk_ub[t1, kk1] + dkk_ub[t1 + 16, kk1]
                            for t2, kk2 in T.Parallel(8, block_DK):
                                dkk_ub[t2, kk2] = dkk_ub[t2, kk2] + dkk_ub[t2 + 8, kk2]
                            for t3, kk3 in T.Parallel(4, block_DK):
                                dkk_ub[t3, kk3] = dkk_ub[t3, kk3] + dkk_ub[t3 + 4, kk3]
                            for t4, kk4 in T.Parallel(2, block_DK):
                                dkk_ub[t4, kk4] = dkk_ub[t4, kk4] + dkk_ub[t4 + 2, kk4]
                            for kk5 in T.Parallel(block_DK):
                                dkk_ub[0, kk5] = dkk_ub[0, kk5] + dkk_ub[1, kk5]
                            T.tile.add(dkk_ub[0, 0:block_DK], dkk_ub[0, 0:block_DK], dgkn_ub[0:block_DK])
                            T.tile.add(dg_ub[BS - 1, 0:block_DK], dg_ub[BS - 1, 0:block_DK], dkk_ub[0, 0:block_DK])
                            T.copy(ddr_ub[0:BS, 0:block_DK], dq[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                            T.copy(ddr_ub[BS : 2 * BS, 0:block_DK], dk[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                            T.copy(
                                ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                                dw[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK],
                            )
                            T.copy(dg_ub, dg[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        # return one back-pressure credit (releases produce(j+NSLOT-1))
                        T.set_cross_flag("V", 5)

                else:
                    # DV-chunked fallback: the single-buffer L1 demand
                    # ((3*BS+2*bDK)*DV*4 bytes) exceeds the cap, so the four
                    # gemms accumulate over DV chunks -- chunk 0 runs
                    # init=True, every later chunk init=False (accumulation
                    # verified by probe: identical to the full-K gemm up to
                    # fp32 rounding). Left chunks are re-staged per bk; only
                    # fat-DV shapes land here, and the PIPE and single-buffer
                    # paths above are untouched.
                    do_w = T.alloc_shared((BS, W), "float32")
                    v_w = T.alloc_shared((BS, W), "float32")
                    dv_w = T.alloc_shared((BS, W), "float32")
                    h_w = T.alloc_shared((block_DK, W), "float32")
                    dh_w = T.alloc_shared((block_DK, W), "float32")
                    # tail set always allocated (idle when DV splits evenly)
                    do_t = T.alloc_shared((BS, TW), "float32")
                    v_t = T.alloc_shared((BS, TW), "float32")
                    dv_t = T.alloc_shared((BS, TW), "float32")
                    h_t = T.alloc_shared((block_DK, TW), "float32")
                    dh_t = T.alloc_shared((block_DK, TW), "float32")
                    for j in T.serial(L):
                        # consume one back-pressure credit before any C-side issue
                        T.wait_cross_flag(5, "MTE1")
                        tid_p = cid + j * CORE_EFF
                        pt = T.if_then_else(tid_p < GRID, tid_p, cid)  # redirect redo
                        slot = j % NSLOT
                        bh = pt % H
                        bt = pt // H
                        bs = bt % NT
                        bb = bt // NT
                        s0 = bs * BS
                        for bk in range(NK):
                            dk0 = bk * block_DK
                            # DV chunk 0 (wide): initializes the accumulators
                            T.copy(DO[bb, s0 : s0 + BS, bh, 0:W], do_w)
                            T.copy(V[bb, s0 : s0 + BS, bh, 0:W], v_w)
                            T.copy(dv[bb, s0 : s0 + BS, bh, 0:W], dv_w)
                            T.copy(h[bb, bs, bh, dk0 : dk0 + block_DK, 0:W], h_w)
                            T.copy(Dh[bb, bs, bh, dk0 : dk0 + block_DK, 0:W], dh_w)
                            T.gemm_v0(do_w, h_w, dq_frag, transpose_B=True, init=True)
                            T.gemm_v0(v_w, dh_w, dk_frag, transpose_B=True, init=True)
                            T.gemm_v0(dv_w, h_w, dw_frag, transpose_B=True, init=True)
                            T.gemm_v0(h_w, dh_w, dgm_frag, transpose_B=True, init=True)
                            # remaining wide chunks: accumulate
                            for vc in range(NWIDE - 1):
                                v0 = (vc + 1) * W
                                T.copy(DO[bb, s0 : s0 + BS, bh, v0 : v0 + W], do_w)
                                T.copy(V[bb, s0 : s0 + BS, bh, v0 : v0 + W], v_w)
                                T.copy(dv[bb, s0 : s0 + BS, bh, v0 : v0 + W], dv_w)
                                T.copy(h[bb, bs, bh, dk0 : dk0 + block_DK, v0 : v0 + W], h_w)
                                T.copy(Dh[bb, bs, bh, dk0 : dk0 + block_DK, v0 : v0 + W], dh_w)
                                T.gemm_v0(do_w, h_w, dq_frag, transpose_B=True, init=False)
                                T.gemm_v0(v_w, dh_w, dk_frag, transpose_B=True, init=False)
                                T.gemm_v0(dv_w, h_w, dw_frag, transpose_B=True, init=False)
                                T.gemm_v0(h_w, dh_w, dgm_frag, transpose_B=True, init=False)
                            # final narrower chunk (16-multiple width): accumulate
                            if TW != W:
                                v0 = (NVC - 1) * W
                                T.copy(DO[bb, s0 : s0 + BS, bh, v0 : v0 + TW], do_t)
                                T.copy(V[bb, s0 : s0 + BS, bh, v0 : v0 + TW], v_t)
                                T.copy(dv[bb, s0 : s0 + BS, bh, v0 : v0 + TW], dv_t)
                                T.copy(h[bb, bs, bh, dk0 : dk0 + block_DK, v0 : v0 + TW], h_t)
                                T.copy(Dh[bb, bs, bh, dk0 : dk0 + block_DK, v0 : v0 + TW], dh_t)
                                T.gemm_v0(do_t, h_t, dq_frag, transpose_B=True, init=False)
                                T.gemm_v0(v_t, dh_t, dk_frag, transpose_B=True, init=False)
                                T.gemm_v0(dv_t, h_t, dw_frag, transpose_B=True, init=False)
                                T.gemm_v0(h_t, dh_t, dgm_frag, transpose_B=True, init=False)
                            T.copy(dq_frag, ddr_relay[cid, slot * NK + bk, 0:BS, 0:block_DK])
                            T.copy(dk_frag, ddr_relay[cid, slot * NK + bk, BS : 2 * BS, 0:block_DK])
                            T.copy(
                                dgm_frag,
                                ddr_relay[cid, slot * NK + bk, 2 * BS : 2 * BS + block_DK, 0:block_DK],
                            )
                            T.copy(
                                dw_frag,
                                ddr_relay[cid, slot * NK + bk, 2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                            )
                        # FIX: 1-late handoff, releases drain(j+1)
                        T.set_cross_flag("FIX", 10)
                        # drain task j-1 (the j=0 slot read is garbage, idempotently overwritten)
                        tid_d = cid + (j - 1) * CORE_EFF
                        dt = T.if_then_else(tid_d < GRID, T.if_then_else(tid_d >= 0, tid_d, cid), cid)
                        dslot = (j + NSLOT - 1) % NSLOT
                        bh = dt % H
                        bt = dt // H
                        bs = bt % NT
                        bb = bt // NT
                        s0 = bs * BS
                        # 1-late: wait for produce(j-1)
                        T.wait_cross_flag(10, "V")
                        for bk in range(NK):
                            dk0 = bk * block_DK
                            T.copy(
                                ddr_relay[cid, dslot * NK + bk, 0 : 3 * BS + block_DK, 0:block_DK],
                                ddr_ub,
                            )
                            T.copy(G[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], g_ub)
                            T.copy(G[bb, s0 + BS - 1, bh, dk0 : dk0 + block_DK], gn_ub)  # chunk last row (gn)
                            T.copy(Q[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], q_ub)
                            T.copy(K[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK], k_ub)
                            T.tile.mul(gexp_ub, g_ub, LN2)
                            T.tile.exp(gexp_ub, gexp_ub)
                            T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], gexp_ub)
                            if scale != 1.0:
                                T.tile.mul(ddr_ub[0:BS, 0:block_DK], ddr_ub[0:BS, 0:block_DK], scale)
                            T.tile.gather(dgkn_ub, ddr_ub[2 * BS : 2 * BS + block_DK, 0:block_DK], dgk_off_u32, 0)
                            T.tile.mul(gnexp_ub, gn_ub, LN2)
                            T.tile.exp(gnexp_ub, gnexp_ub)
                            T.tile.mul(dgkn_ub, dgkn_ub, gnexp_ub)
                            if block_DK == 64:
                                T.tile.transpose(gexp_ub, g_ub)
                                T.tile.row_expand_sub_experiment(gexp_ub, gexp_ub, gn_ub, gexp_tmp)
                                T.tile.mul(gexp_ub, gexp_ub, -1.0)
                                T.tile.mul(gexp_ub, gexp_ub, LN2)
                                T.tile.exp(gexp_ub, gexp_ub)
                                T.tile.transpose(gnd_ub, gexp_ub)
                            else:
                                for t in T.unroll(BS):
                                    T.tile.sub(gnd_ub[t, 0:block_DK], gn_ub, g_ub[t, 0:block_DK])
                                T.tile.mul(gnd_ub, gnd_ub, LN2)
                                T.tile.exp(gnd_ub, gnd_ub)
                            T.tile.mul(ddr_ub[BS : 2 * BS, 0:block_DK], ddr_ub[BS : 2 * BS, 0:block_DK], gnd_ub)
                            T.tile.mul(
                                ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                                ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                                -1.0,
                            )
                            T.tile.mul(dkk_ub, ddr_ub[BS : 2 * BS, 0:block_DK], k_ub)
                            T.tile.mul(dg_ub, q_ub, ddr_ub[0:BS, 0:block_DK])
                            T.tile.sub(dg_ub, dg_ub, dkk_ub)
                            for t0, kk0 in T.Parallel(32, block_DK):
                                dkk_ub[t0, kk0] = dkk_ub[t0, kk0] + dkk_ub[t0 + 32, kk0]
                            for t1, kk1 in T.Parallel(16, block_DK):
                                dkk_ub[t1, kk1] = dkk_ub[t1, kk1] + dkk_ub[t1 + 16, kk1]
                            for t2, kk2 in T.Parallel(8, block_DK):
                                dkk_ub[t2, kk2] = dkk_ub[t2, kk2] + dkk_ub[t2 + 8, kk2]
                            for t3, kk3 in T.Parallel(4, block_DK):
                                dkk_ub[t3, kk3] = dkk_ub[t3, kk3] + dkk_ub[t3 + 4, kk3]
                            for t4, kk4 in T.Parallel(2, block_DK):
                                dkk_ub[t4, kk4] = dkk_ub[t4, kk4] + dkk_ub[t4 + 2, kk4]
                            for kk5 in T.Parallel(block_DK):
                                dkk_ub[0, kk5] = dkk_ub[0, kk5] + dkk_ub[1, kk5]
                            T.tile.add(dkk_ub[0, 0:block_DK], dkk_ub[0, 0:block_DK], dgkn_ub[0:block_DK])
                            T.tile.add(dg_ub[BS - 1, 0:block_DK], dg_ub[BS - 1, 0:block_DK], dkk_ub[0, 0:block_DK])
                            T.copy(ddr_ub[0:BS, 0:block_DK], dq[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                            T.copy(ddr_ub[BS : 2 * BS, 0:block_DK], dk[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                            T.copy(
                                ddr_ub[2 * BS + block_DK : 3 * BS + block_DK, 0:block_DK],
                                dw[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK],
                            )
                            T.copy(dg_ub, dg[bb, s0 : s0 + BS, bh, dk0 : dk0 + block_DK])
                        # return one back-pressure credit (releases produce(j+NSLOT-1))
                        T.set_cross_flag("V", 5)

    return main


def fla_chunk_inter_bwd(q, k, v, g, h, dv, do, dh, scale=1.0, chunk_size=64, block_DK=None):
    """Host API: all fp32, bshd/5D contiguous, zero view/reshape/aclnn on
    the host path. Returns (dq, dk, dw, dg), each [B, S, H, DK] fp32."""
    if q.dim() != 4:
        raise ValueError(f"input 'q' shape {tuple(q.shape)} mismatched, expected (B, S, H, DK)")
    if v.dim() != 4:
        raise ValueError(f"input 'v' shape {tuple(v.shape)} mismatched, expected (B, S, H, DV)")
    B, S, H, DK = q.shape
    DV = v.shape[-1]
    block_DK = _check_shape(B, S, H, DK, DV, chunk_size, block_DK)
    # Full expected-shape gate: every input must match its exact shape before
    # the kernel is compiled or any NPU access happens, so a wrong h/dh
    # trailing DV cannot reach the kernel as an out-of-bounds read.
    expected = {
        "q": (B, S, H, DK),
        "k": (B, S, H, DK),
        "g": (B, S, H, DK),
        "v": (B, S, H, DV),
        "dv": (B, S, H, DV),
        "do": (B, S, H, DV),
        "h": (B, S // chunk_size, H, DK, DV),
        "dh": (B, S // chunk_size, H, DK, DV),
    }
    for name, t in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("g", g),
        ("h", h),
        ("dv", dv),
        ("do", do),
        ("dh", dh),
    ):
        if tuple(t.shape) != expected[name]:
            raise ValueError(f"input '{name}' shape {tuple(t.shape)} mismatched, expected {expected[name]}")
        if t.dtype is not torch.float32:
            raise ValueError(f"input '{name}' must be float32 (fp32-only operator)")
        if not t.is_contiguous():
            raise ValueError(f"input '{name}' must be contiguous")
    kernel = fla_chunk_inter(B, S, H, DK, DV, scale, chunk_size, block_DK)
    return kernel(q, k, v, g, h, dv, do, dh)


__all__ = [
    "fla_chunk_inter",
    "fla_chunk_inter_bwd",
    "_check_shape",
    "PASS_CONFIGS",
]


if __name__ == "__main__":
    # Smoke entry: L0-gate shape, output shape/finite checks; accuracy is
    # covered by test_fla_chunk_inter.py.
    import torch_npu  # noqa: F401  (registers .npu() on torch)

    tilelang.cache.clear_cache()
    B, S, H, DK, DV, CS = 1, 128, 2, 64, 64, 64

    gen = torch.Generator().manual_seed(42)
    NT = S // CS
    inputs = [
        torch.randn(B, S, H, DK, generator=gen),
        torch.randn(B, S, H, DK, generator=gen),
        torch.randn(B, S, H, DV, generator=gen),
        torch.randn(B, S, H, DK, generator=gen),
        torch.randn(B, NT, H, DK, DV, generator=gen),
        torch.randn(B, S, H, DV, generator=gen),
        torch.randn(B, S, H, DV, generator=gen),
        torch.randn(B, NT, H, DK, DV, generator=gen),
    ]
    q, k, v, g, h, dv, do, dh = (t.npu() for t in inputs)

    dq, dk, dw, dg = fla_chunk_inter_bwd(q, k, v, g, h, dv, do, dh)
    torch.npu.synchronize()
    for name, out in (("dq", dq), ("dk", dk), ("dw", dw), ("dg", dg)):
        assert out.shape == (B, S, H, DK) and out.dtype is torch.float32
        assert torch.isfinite(out).all().item(), f"{name} contains NaN/Inf"
    print(f"[SMOKE_PASS] fla_chunk_inter B={B} S={S} H={H} DK={DK} DV={DV} chunk={CS} fp32")
    print("Test Passed!")
