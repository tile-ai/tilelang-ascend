"""FlashKDA (Kimi Delta Attention) forward, TileLang-Ascend Expert kernel.

Design: examples/flash_kda/design.md (Stage 1).
Golden: examples/flash_kda/tests/torch_ref_npu.py (official master math, NPU-verified).

Expert mode: explicit L1/UB/L0C, manual flags, C/V scopes with GM workspace
handshake (pattern: examples_experiment/chunk_gated_delta_rule).

Key math-critical points (mirrors golden):
  - Mqk mask includes diagonal (write-then-read)
  - INV = (I + L)^-1 via in-place forward substitution rows 1..15
  - state update: G7 = U^T @ k_res (transpose_A) absorbs golden's .t(),
    keeping S in [value, key] layout; decay multiplies the key side.
  - the state increment stays fp32 end-to-end (L0C fp32 -> FIXPIPE -> GM fp32
    ws_delta -> MTE2 -> UB fp32 -> S_ub += delta), as in the golden; no bf16
    round-trip of delta.

Known perf TODOs (correctness-first version):
  - both V cores run the full V domain (cross-flag pairing); no vid split yet
  - no input ping-pong; ws_S refreshed per chunk
"""

import torch  # noqa: E402

import tilelang
from tilelang import language as T

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}

# cross-core semaphores (C<->V)
SEM_KDK = 0  # V->C kdec/kinv/qdec bf16 (early release)
SEM_STATE = 1  # V->C kres + S state bf16
SEM_L_RAW = 5  # C->V L_raw fp32 (after G1)
SEM_VP = 2  # C->V Mqk_raw-ready + v_pred (single gate, after G3)
SEM_IR = 3  # V->C INV / rhs / masked Mqk (bf16)
SEM_OUT = 6  # C->V out_state + out_intra (fp32)
SEM_DS = 7  # C->V delta_s (fp32)


@tilelang.jit(pass_configs=pass_configs)
def flash_kda_kernel(N, H, T_total, NT_max, D=128, BT=16, scale=1.0, lower_bound=-5.0, dtype="bfloat16", accum_dtype="float32"):
    EPS = 1e-6

    @T.prim_func
    def main(
        h0: T.Tensor([N, H, D, D], dtype),  # type: ignore  #0
        q: T.Tensor([T_total, H, D], dtype),  # type: ignore  #1
        k: T.Tensor([T_total, H, D], dtype),  # type: ignore  #2
        v: T.Tensor([T_total, H, D], dtype),  # type: ignore  #3
        g: T.Tensor([T_total, H, D], dtype),  # type: ignore  #4
        beta: T.Tensor([T_total, H], dtype),  # type: ignore  #5
        A_log: T.Tensor([H], "float32"),  # type: ignore  #6
        dt_bias: T.Tensor([H, D], "float32"),  # type: ignore  #7
        cu_seqlens: T.Tensor([N + 1], "int32"),  # type: ignore  #8
        out: T.Tensor([T_total, H, D], dtype),  # type: ignore  #9
        final_state: T.Tensor([N, H, D, D], dtype),  # type: ignore  #10
        ws_ops: T.Tensor([N, H, 4, BT, D], dtype),  # type: ignore  #11
        ws_S: T.Tensor([N, H, D, D], dtype),  # type: ignore  #12
        ws_lm: T.Tensor([N, H, 2, BT, BT], accum_dtype),  # type: ignore  #13
        ws_mqk: T.Tensor([N, H, BT, BT], dtype),  # type: ignore  #14
        ws_inv: T.Tensor([N, H, BT, BT], dtype),  # type: ignore  #15
        ws_rhs: T.Tensor([N, H, BT, D], dtype),  # type: ignore  #16
        ws_u: T.Tensor([N, H, BT, D], dtype),  # type: ignore  #18
        ws_vp: T.Tensor([N, H, BT, D], accum_dtype),  # type: ignore  #19
        ws_out: T.Tensor([N, H, BT, D], accum_dtype),  # type: ignore  #20
        ws_delta: T.Tensor([N, H, D, D], accum_dtype),  # type: ignore  #21 (fp32: FIXPIPE no-quant)
    ):
        with T.Kernel(N * H, is_npu=True) as (cid, vid):
            i_n = cid // H
            i_h = cid % H

            # ---------------- UB allocs (fp32 compute, ~170KB/192KB) ----------------
            S_ub = T.alloc_ub([D, D], accum_dtype)  # state, [value, key]
            q_ub = T.alloc_ub([BT, D], accum_dtype)
            k_ub = T.alloc_ub([BT, D], accum_dtype)
            buf16 = T.alloc_ub([2, BT, D], dtype)  # decay/output bf16 staging
            pf16 = T.alloc_ub([4, BT, D], dtype)  # cross-chunk input prefetch
            beta16 = T.alloc_ub([BT], dtype)
            beta_f = T.alloc_ub([BT], accum_dtype)
            mqk16 = T.alloc_ub([2, BT, BT], dtype)  # ping-pong bf16 16x16
            g_act = T.alloc_ub([BT, D], accum_dtype)
            cum = T.alloc_ub([BT, D], accum_dtype)
            kd_f = T.alloc_ub([BT, D], accum_dtype)  # kdec/kinv/qdec/kres, reused
            v_ub = T.alloc_ub([BT, D], accum_dtype)  # v -> rhs -> U staging
            Lm = T.alloc_ub([BT, BT], accum_dtype)  # masked L
            Mqk = T.alloc_ub([BT, BT], accum_dtype)  # masked Mqk
            Xinv = T.alloc_ub([BT, BT], accum_dtype)
            xinvT = T.alloc_ub([BT, BT], accum_dtype)  # INV row products
            tmp2 = T.alloc_ub([BT, BT], accum_dtype)
            bc = T.alloc_ub([BT, BT], accum_dtype)  # broadcast staging
            acc_row = T.alloc_ub([BT], accum_dtype)
            tmp_row = T.alloc_ub([BT], accum_dtype)
            lrow = T.alloc_ub([BT], accum_dtype)  # Lm row extract (1D scalar reads)
            ones_v = T.alloc_ub([BT], accum_dtype)  # all-ones row: rsqrt = 1 / sqrt via Div
            dh = T.alloc_ub([D // 4, D], accum_dtype)  # fp32 delta quarter (GM fp32 -> UB fp32)
            expgt1 = T.alloc_ub([1, D], accum_dtype)
            expa = T.alloc_ub([8], accum_dtype)  # 32B-aligned scalar
            dtb1 = T.alloc_ub([1, D], accum_dtype)
            prog1 = T.alloc_ub([1, BT], accum_dtype)
            cmat = T.alloc_ub([BT, BT], accum_dtype)
            rmat = T.alloc_ub([BT, BT], accum_dtype)
            onesm = T.alloc_ub([BT, BT], accum_dtype)
            m_low = T.alloc_ub([BT, BT], accum_dtype)  # 1 if j < i
            m_leq = T.alloc_ub([BT, BT], accum_dtype)  # 1 if j <= i
            m_eye = T.alloc_ub([BT, BT], accum_dtype)  # identity 0/1
            mbits = T.alloc_ub([BT * BT // 8], "uint8")
            h0A = T.alloc_ub([D // 4, D], dtype)  # bf16 staging: h0 load / ws_S / final_state
            h0B = T.alloc_ub([D // 4, D], dtype)  # bf16 staging (second half)

            # ---------------- L1 / L0C ----------------
            kdec_l1 = T.alloc_L1([BT, D], dtype)
            kinv_l1 = T.alloc_L1([BT, D], dtype)
            qdec_l1 = T.alloc_L1([BT, D], dtype)
            kres_l1 = T.alloc_L1([BT, D], dtype)
            S_l1 = T.alloc_L1([D, D], dtype)
            inv_l1 = T.alloc_L1([BT, BT], dtype)
            rhs_l1 = T.alloc_L1([BT, D], dtype)
            mqk_l1 = T.alloc_L1([BT, BT], dtype)
            U_l1 = T.alloc_L1([BT, D], dtype)
            l0c16 = T.alloc_L0C([BT, BT], accum_dtype)
            l0cbd = T.alloc_L0C([BT, D], accum_dtype)
            l0cdd = T.alloc_L0C([D, D], accum_dtype)
            l0c_os = T.alloc_L0C([BT, D], accum_dtype)  # G5 output (separate from G4)

            with T.Scope("C"):
                bos = cu_seqlens[i_n]
                eos = cu_seqlens[i_n + 1]
                T_len = eos - bos
                NT_i = T.ceildiv(T_len, BT)

                for _i in T.serial(NT_i):
                    T.wait_cross_flag(SEM_KDK)  # kdec/kinv/qdec ready
                    # L1 buffers were read by M (G1-G7) in the previous chunk; the last FIXPIPE
                    # of that chunk came after M (m->fix), so a drained FIX pipe implies M is done.
                    T.set_flag("fix", "mte2", 1)
                    T.wait_flag("fix", "mte2", 1)
                    T.copy(ws_ops[i_n, i_h, 0, :, :], kdec_l1[:, :])
                    T.copy(ws_ops[i_n, i_h, 1, :, :], kinv_l1[:, :])
                    T.copy(ws_ops[i_n, i_h, 2, :, :], qdec_l1[:, :])
                    T.set_flag("mte2", "m", 0)
                    T.wait_flag("mte2", "m", 0)

                    # G1: L_raw = k_dec @ k_inv^T
                    T.gemm_v0(kdec_l1, kinv_l1, l0c16, transpose_B=True, init=True)
                    T.set_flag("m", "fix", 0)
                    T.wait_flag("m", "fix", 0)
                    T.copy(l0c16, ws_lm[i_n, i_h, 0, :, :])
                    T.set_cross_flag("FIX", SEM_L_RAW)
                    T.set_flag("fix", "m", 0)  # G2 overwrites l0c16: wait until FIX read G1's result
                    T.wait_flag("fix", "m", 0)
                    # G2: Mqk_raw = q_dec @ k_inv^T
                    T.gemm_v0(qdec_l1, kinv_l1, l0c16, transpose_B=True, init=True)
                    T.set_flag("m", "fix", 1)
                    T.wait_flag("m", "fix", 1)
                    T.copy(l0c16, ws_lm[i_n, i_h, 1, :, :])

                    # state group: load after G2 (S/kres from V's late stores)
                    T.wait_cross_flag(SEM_STATE)
                    T.copy(ws_S[i_n, i_h, :, :], S_l1[:, :])
                    T.copy(ws_ops[i_n, i_h, 3, :, :], kres_l1[:, :])
                    T.set_flag("mte2", "m", 1)
                    T.wait_flag("mte2", "m", 1)
                    # G3: v_pred = k_dec @ S^T
                    T.gemm_v0(kdec_l1, S_l1, l0cbd, transpose_B=True, init=True)
                    T.set_flag("m", "fix", 2)
                    T.wait_flag("m", "fix", 2)
                    T.copy(l0cbd, ws_vp[i_n, i_h, :, :])
                    T.set_cross_flag("FIX", SEM_VP)
                    T.set_flag("fix", "m", 1)  # G4 overwrites l0cbd: wait until FIX read G3's result
                    T.wait_flag("fix", "m", 1)

                    # G4: U = INV @ rhs → DIRECT bf16 write via FIXPIPE
                    # (eliminates ws_uf, SEM_UF, and V's U cast round-trip)
                    T.wait_cross_flag(SEM_IR)
                    T.copy(ws_inv[i_n, i_h, :, :], inv_l1[:, :])
                    T.copy(ws_rhs[i_n, i_h, :, :], rhs_l1[:, :])
                    T.copy(ws_mqk[i_n, i_h, :, :], mqk_l1[:, :])
                    T.set_flag("mte2", "m", 2)
                    T.wait_flag("mte2", "m", 2)
                    T.gemm_v0(inv_l1, rhs_l1, l0cbd, init=True)
                    T.set_flag("m", "fix", 3)
                    T.wait_flag("m", "fix", 3)
                    # FIXPIPE fp32→bf16 conversion: same as V's CAST_RINT (verified)
                    T.copy(l0cbd, ws_u[i_n, i_h, :, :])

                    # G5: os = q_dec @ S^T — runs while V casts U (overlap!)
                    # Result stays in l0c_os (no GM write)
                    T.gemm_v0(qdec_l1, S_l1, l0c_os, transpose_B=True, init=True)
                    T.set_flag("m", "fix", 4)
                    T.wait_flag("m", "fix", 4)

                    # G6: accumulate oi into l0c_os (init=False = C += A@B)
                    # U already in ws_u (bf16 from FIXPIPE), load directly to L1.
                    # ws_u is this core's own FIXPIPE output: MTE2 may only read it after
                    # the FIX pipe has drained (no implicit FIX->MTE2 ordering).
                    T.set_flag("fix", "mte2", 0)
                    T.wait_flag("fix", "mte2", 0)
                    T.copy(ws_u[i_n, i_h, :, :], U_l1[:, :])
                    T.set_flag("mte2", "m", 3)
                    T.wait_flag("mte2", "m", 3)
                    T.gemm_v0(mqk_l1, U_l1, l0c_os, init=False)
                    T.set_flag("m", "fix", 5)
                    T.wait_flag("m", "fix", 5)
                    T.copy(l0c_os, ws_out[i_n, i_h, :, :])  # single write: os+oi
                    T.set_cross_flag("FIX", SEM_OUT)

                    # G7: delta = U^T @ k_res (separate L0C, not affected by fusion)
                    T.gemm_v0(U_l1, kres_l1, l0cdd, transpose_A=True, init=True)
                    T.set_flag("m", "fix", 0)
                    T.wait_flag("m", "fix", 0)
                    T.copy(l0cdd, ws_delta[i_n, i_h, :, :])
                    T.set_cross_flag("FIX", SEM_DS)
                    T.set_flag("fix", "m", 2)  # next chunk's G1/G3/G5 overwrite l0c16/l0cbd/l0c_os
                    T.wait_flag("fix", "m", 2)

            with T.Scope("V"):
                bos = cu_seqlens[i_n]
                eos = cu_seqlens[i_n + 1]
                T_len = eos - bos
                NT_i = T.ceildiv(T_len, BT)

                if vid == 0:
                    # ---- per-head constants ----
                    T.copy(A_log[i_h : i_h + 1], expa)
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)
                    T.tile.exp(expa, expa)
                    T.copy(dt_bias[i_h : i_h + 1, :], dtb1)
                    T.set_flag("mte2", "v", 1)
                    T.wait_flag("mte2", "v", 1)

                    # masks
                    T.tile.arith_progression(prog1, 0.0, 1.0)
                    T.tile.broadcast(cmat, prog1)
                    T.tile.transpose(rmat, cmat)
                    T.tile.fill(onesm, 1.0)
                    T.tile.fill(ones_v, 1.0)
                    T.tile.compare(mbits, rmat, cmat, "GT")
                    T.tile.select(m_low, mbits, onesm, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.compare(mbits, rmat, cmat, "GE")
                    T.tile.select(m_leq, mbits, onesm, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.compare(mbits, rmat, cmat, "EQ")
                    T.tile.select(m_eye, mbits, onesm, 0.0, "VSEL_TENSOR_SCALAR_MODE")

                    # ---- load h0 upper half -> S_ub[0:D/2] (V0 owns S rows
                    # 0-63; V1 owns rows 64-127 in its own S_ub copy) ----
                    T.copy(h0[i_n, i_h, 0 : D // 4, :], h0A[:, :])
                    T.set_flag("mte2", "v", 3)
                    T.wait_flag("mte2", "v", 3)
                    for r in T.serial(D // 4):
                        T.tile.cast(S_ub[r, :], h0A[r, :], "CAST_NONE", D)
                    T.copy(h0[i_n, i_h, D // 4 : D // 2, :], h0B[:, :])
                    T.set_flag("mte2", "v", 3)
                    T.wait_flag("mte2", "v", 3)
                    for r in T.serial(D // 4):
                        T.tile.cast(S_ub[D // 4 + r, :], h0B[r, :], "CAST_NONE", D)

                if vid == 1:
                    # ---- V1 per-head constants + h0 lower half (own copies;
                    # mte2->v flags 0/1/3 are per-core, no V0 interference) ----
                    T.copy(A_log[i_h : i_h + 1], expa)
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)
                    T.tile.exp(expa, expa)
                    T.copy(dt_bias[i_h : i_h + 1, :], dtb1)
                    T.set_flag("mte2", "v", 1)
                    T.wait_flag("mte2", "v", 1)
                    T.copy(h0[i_n, i_h, D // 2 : D // 2 + D // 4, :], h0A[:, :])
                    T.set_flag("mte2", "v", 3)
                    T.wait_flag("mte2", "v", 3)
                    for r in T.serial(D // 4):
                        T.tile.cast(S_ub[D // 2 + r, :], h0A[r, :], "CAST_NONE", D)
                    T.copy(h0[i_n, i_h, D // 2 + D // 4 : D, :], h0B[:, :])
                    T.set_flag("mte2", "v", 3)
                    T.wait_flag("mte2", "v", 3)
                    for r in T.serial(D // 4):
                        T.tile.cast(S_ub[D // 2 + D // 4 + r, :], h0B[r, :], "CAST_NONE", D)

                # cross-flags MUST run on BOTH vid (group counting); data split:
                # V0 owns q/k/g + decay + INV + Mqk + state; V1 owns v + RHS + out.
                # UB symbols map to PER-CORE copies (per expert_chunk_gated_delta_rule:
                # both vids use the same symbols on their own data), so V1 reusing
                # v_ub/kd_f/buf16/beta16/beta_f/cum/pf16[2] is race-free with V0.
                if vid == 0 and T_len > 0:
                    # ---- V0 prologue: q/k/g chunk-0 ----
                    cl0 = T.if_then_else(T_len < BT, T_len, BT)
                    T.copy(q[bos : bos + cl0, i_h, :], pf16[0, :, :], pad_value=0.0)
                    T.copy(k[bos : bos + cl0, i_h, :], pf16[1, :, :], pad_value=0.0)
                    T.copy(g[bos : bos + cl0, i_h, :], pf16[3, :, :], pad_value=-float("inf"))
                    T.set_flag("mte2", "v", 4)
                    T.wait_flag("mte2", "v", 4)
                    T.tile.cast(q_ub, pf16[0, :, :], "CAST_NONE", BT * D)
                    T.tile.cast(k_ub, pf16[1, :, :], "CAST_NONE", BT * D)
                    T.tile.cast(g_act, pf16[3, :, :], "CAST_NONE", BT * D)
                    for t in T.serial(BT):
                        beta16[t] = beta[bos + t, i_h]  # scalar GM load
                    T.tile.cast(beta_f, beta16, "CAST_NONE", BT)
                    T.tile.sigmoid(beta_f, beta_f)
                    T.pipe_barrier("v")
                    # ---- L2 normalize q, k (vectorized rows) ----
                    T.tile.mul(cum, q_ub, q_ub)
                    T.reduce_sum(cum, tmp_row, dim=-1)
                    T.tile.add(tmp_row, tmp_row, EPS)
                    T.tile.sqrt(tmp_row, tmp_row)
                    T.tile.div(tmp_row, ones_v, tmp_row)
                    T.tile.broadcast(kd_f, tmp_row, axis=1)
                    T.tile.mul(q_ub, q_ub, kd_f)
                    T.tile.mul(cum, k_ub, k_ub)
                    T.reduce_sum(cum, lrow, dim=-1)
                    T.tile.add(lrow, lrow, EPS)
                    T.tile.sqrt(lrow, lrow)
                    T.tile.div(lrow, ones_v, lrow)
                    T.tile.broadcast(kd_f, lrow, axis=1)
                    T.tile.mul(k_ub, k_ub, kd_f)
                    T.pipe_barrier("v")
                if vid == 1 and T_len > 0:
                    # ---- V1 prologue: v chunk-0 + beta ----
                    cl0 = T.if_then_else(T_len < BT, T_len, BT)
                    T.copy(v[bos : bos + cl0, i_h, :], pf16[2, :, :], pad_value=0.0)
                    T.copy(g[bos : bos + cl0, i_h, :], pf16[3, :, :], pad_value=-float("inf"))
                    T.set_flag("mte2", "v", 5)
                    T.wait_flag("mte2", "v", 5)
                    T.tile.cast(v_ub, pf16[2, :, :], "CAST_NONE", BT * D)
                    T.tile.cast(g_act, pf16[3, :, :], "CAST_NONE", BT * D)
                    for t in T.serial(BT):
                        beta16[t] = beta[bos + t, i_h]  # scalar GM load
                    T.tile.cast(beta_f, beta16, "CAST_NONE", BT)
                    T.tile.sigmoid(beta_f, beta_f)
                    T.pipe_barrier("v")
                for i in T.serial(NT_i):
                    g_start = bos + i * BT
                    chunk_len = T.if_then_else(i * BT + BT > T_len, T_len - i * BT, BT)

                    if vid == 1 and i + 1 < NT_i:
                        # ---- V1: issue v/g(i+1) prefetch into its own
                        # pf16[2]/pf16[3] (MTE2 runs during V0's A + C's
                        # G1-G3; g feeds V1's independent expgt1 compute) ----
                        T.set_flag("v", "mte2", 2)  # V finished casting the previous prefetch
                        T.wait_flag("v", "mte2", 2)
                        gn1 = g_start + BT
                        cln1 = T.if_then_else(i * BT + 2 * BT > T_len, T_len - (i + 1) * BT, BT)
                        T.copy(v[gn1 : gn1 + cln1, i_h, :], pf16[2, :, :], pad_value=0.0)
                        T.copy(g[gn1 : gn1 + cln1, i_h, :], pf16[3, :, :], pad_value=-float("inf"))
                        T.set_flag("mte2", "v", 5)

                    if vid == 0:
                        # (inputs for this chunk were prefetched by the previous
                        #  iteration's B''/F sections or the prologue)
                        # buf16 / mqk16 / h0A / h0B were read by MTE3 in the previous chunk
                        T.set_flag("mte3", "v", 2)
                        T.wait_flag("mte3", "v", 2)

                        # ---- gate activation ----
                        T.tile.broadcast(cum, dtb1)  # row-const bias
                        T.tile.add(g_act, g_act, cum)
                        T.tile.mul(g_act, g_act, expa[0])
                        T.tile.sigmoid(g_act, g_act)
                        T.tile.mul(g_act, g_act, lower_bound)
                        T.pipe_barrier("v")

                        # ---- in-chunk cumsum ----
                        T.copy(g_act[0, :], cum[0, :])
                        for t in T.serial(1, BT):
                            T.tile.add(cum[t, :], cum[t - 1, :], g_act[t, :])
                        T.pipe_barrier("v")

                        # ---- decay matrices (cum reused; g_total first) ----
                        T.copy(cum[BT - 1, :], expgt1[0, :])
                        T.tile.exp(expgt1, expgt1)
                        T.tile.exp(cum, cum)  # cum = exp(cum) row factor
                        T.tile.mul(kd_f, k_ub, cum)  # k_dec
                        T.tile.cast(buf16[0, :, :], kd_f, "CAST_RINT", BT * D)
                        T.set_flag("v", "mte3", 0)
                        T.wait_flag("v", "mte3", 0)
                        T.copy(buf16[0, :, :], ws_ops[i_n, i_h, 0, :, :])
                        T.tile.mul(kd_f, q_ub, cum)  # q_dec
                        T.tile.mul(kd_f, kd_f, scale)
                        T.tile.cast(buf16[1, :, :], kd_f, "CAST_RINT", BT * D)
                        T.set_flag("v", "mte3", 1)
                        T.wait_flag("v", "mte3", 1)
                        T.copy(buf16[1, :, :], ws_ops[i_n, i_h, 2, :, :])
                        # buf16[0] is refilled below while MTE3 may still be reading it for
                        # the ws_ops[0] store above: wait for MTE3 before the overwrite.
                        T.set_flag("mte3", "v", 1)
                        T.wait_flag("mte3", "v", 1)
                        # k_inv = k / exp(cum) via Div (cum still holds exp(gate cumsum));
                        # T.tile.reciprocal is only a ~1e-3 approximation on this target
                        # (fp32_path/intrinsic_precision.py).
                        T.tile.div(kd_f, k_ub, cum)
                        T.tile.cast(buf16[0, :, :], kd_f, "CAST_RINT", BT * D)
                        T.set_flag("v", "mte3", 2)
                        T.wait_flag("v", "mte3", 2)
                        T.copy(buf16[0, :, :], ws_ops[i_n, i_h, 1, :, :])
                    T.set_cross_flag("MTE3", SEM_KDK)  # kdk ops early release
                    if vid == 0:
                        T.tile.broadcast(cum, expgt1)  # row-const decay
                        T.tile.mul(kd_f, kd_f, cum)  # k_res
                        T.tile.cast(buf16[1, :, :], kd_f, "CAST_RINT", BT * D)
                        T.set_flag("v", "mte3", 3)
                        T.wait_flag("v", "mte3", 3)
                        T.copy(buf16[1, :, :], ws_ops[i_n, i_h, 3, :, :])
                        # state view -> ws_S (V0: upper half, quarters 0-1;
                        # no h0A/h0B reuse -> no completion token needed)
                        T.tile.cast(h0A, S_ub[0 : D // 4, :], "CAST_RINT", (D // 4) * D)
                        T.tile.cast(h0B, S_ub[D // 4 : D // 2, :], "CAST_RINT", (D // 4) * D)
                        T.set_flag("v", "mte3", 4)
                        T.wait_flag("v", "mte3", 4)
                        T.copy(h0A[:, :], ws_S[i_n, i_h, 0 : D // 4, :])
                        T.copy(h0B[:, :], ws_S[i_n, i_h, D // 4 : D // 2, :])
                    if vid == 1:
                        # state view -> ws_S (V1: lower half, quarters 2-3)
                        T.tile.cast(h0A, S_ub[D // 2 : D // 2 + D // 4, :], "CAST_RINT", (D // 4) * D)
                        T.tile.cast(h0B, S_ub[D // 2 + D // 4 : D, :], "CAST_RINT", (D // 4) * D)
                        T.set_flag("v", "mte3", 4)
                        T.wait_flag("v", "mte3", 4)
                        T.copy(h0A[:, :], ws_S[i_n, i_h, D // 2 : D // 2 + D // 4, :])
                        T.copy(h0B[:, :], ws_S[i_n, i_h, D // 2 + D // 4 : D, :])
                    T.set_cross_flag("MTE3", SEM_STATE)  # kres + S ready (both halves)

                    T.wait_cross_flag(SEM_L_RAW)
                    if vid == 0:
                        T.set_flag("v", "mte2", 4)  # Lm / Mqk / Xinv were last read by V (INV loop)
                        T.wait_flag("v", "mte2", 4)
                        T.copy(ws_lm[i_n, i_h, 0, :, :], Lm)
                        T.set_flag("mte2", "v", 2)
                        T.wait_flag("mte2", "v", 2)
                        T.tile.mul(Lm, Lm, m_low)
                        T.pipe_barrier("v")
                        T.tile.broadcast(bc, beta_f, axis=1)  # col-const beta
                        T.tile.mul(Lm, Lm, bc)
                        T.pipe_barrier("v")

                        # INV = (I + L)^-1 forward substitution — vectorized:
                        #   acc_row[j] = Σ_r Xinv[r,j]·Lm[ii,r]
                        # via transpose + row-const broadcast + last-dim reduce
                        # (5 tile ops/row vs 32 scalar-loop ops + row copies;
                        # the old scalar form measured 36% of total runtime)
                        T.copy(m_eye, Xinv)
                        T.set_flag("mte2", "v", 2)
                        T.wait_flag("mte2", "v", 2)
                        T.pipe_barrier("v")
                        for ii in T.serial(1, BT):
                            T.tile.transpose(xinvT, Xinv)  # xinvT[j,r]=Xinv[r,j]
                            T.tile.broadcast(bc, Lm[ii, :])  # bc[j,r]=Lm[ii,r]
                            T.tile.mul(tmp2, xinvT, bc)
                            T.reduce_sum(tmp2, acc_row, dim=-1)
                            T.tile.sub(Xinv[ii, :], Xinv[ii, :], acc_row)
                        T.tile.cast(mqk16[1, :, :], Xinv, "CAST_RINT", BT * BT)
                        T.set_flag("v", "mte3", 5)
                        T.wait_flag("v", "mte3", 5)
                        T.copy(mqk16[1, :, :], ws_inv[i_n, i_h, :, :])

                    # Mqk (V0) + RHS (V1) in PARALLEL: single VP gate; the shared
                    # SEM_IR set below fires per-vid AFTER each producer's stores
                    # (group counting merges the two producers for Cube's G4)
                    T.wait_cross_flag(SEM_VP)
                    if vid == 0:
                        T.copy(ws_lm[i_n, i_h, 1, :, :], Mqk)
                        T.set_flag("mte2", "v", 2)
                        T.wait_flag("mte2", "v", 2)
                        T.tile.mul(Mqk, Mqk, m_leq)
                        T.tile.cast(mqk16[0, :, :], Mqk, "CAST_RINT", BT * BT)
                        T.set_flag("v", "mte3", 4)
                        T.wait_flag("v", "mte3", 4)
                        T.copy(mqk16[0, :, :], ws_mqk[i_n, i_h, :, :])
                    if vid == 1:
                        # V1: RHS = (v - v_pred) * sigmoid(beta) -> ws_rhs
                        T.copy(ws_vp[i_n, i_h, :, :], kd_f)
                        T.set_flag("mte2", "v", 2)
                        T.wait_flag("mte2", "v", 2)
                        T.tile.sub(v_ub, v_ub, kd_f)
                        T.tile.broadcast(cum, beta_f, axis=1)  # col-const beta
                        T.tile.mul(v_ub, v_ub, cum)
                        T.tile.cast(buf16[0, :, :], v_ub, "CAST_RINT", BT * D)
                        T.set_flag("v", "mte3", 5)
                        T.wait_flag("v", "mte3", 5)
                        T.copy(buf16[0, :, :], ws_rhs[i_n, i_h, :, :])
                    T.set_cross_flag("MTE3", SEM_IR)
                    # (U cast removed: G4 writes bf16 directly via FIXPIPE)

                    if vid == 0 and i + 1 < NT_i:
                        # ---- B'': prefetch issue, chunk i+1 q/k/g into pf16
                        # (MTE2 runs async during C's G4-G7) ----
                        T.set_flag("v", "mte2", 3)  # F of the previous chunk cast pf16 already
                        T.wait_flag("v", "mte2", 3)
                        gn = g_start + BT
                        cln = T.if_then_else(i * BT + 2 * BT > T_len, T_len - (i + 1) * BT, BT)
                        T.copy(q[gn : gn + cln, i_h, :], pf16[0, :, :], pad_value=0.0)
                        T.copy(k[gn : gn + cln, i_h, :], pf16[1, :, :], pad_value=0.0)
                        T.copy(g[gn : gn + cln, i_h, :], pf16[3, :, :], pad_value=-float("inf"))
                        T.set_flag("mte2", "v", 4)
                    # ---- E: S decay, upper half (moved off the post-DS
                    # critical path; V is idle waiting OUT) ----
                    for r in T.serial(D // 2):
                        T.tile.mul(S_ub[r, :], S_ub[r, :], expgt1[0, :])
                    T.pipe_barrier("v")
                    if vid == 1:
                        # ---- V1 E-v FIRST: gate/cumsum -> expgt1(i) from
                        # g_act(i) (MUST run before F-v overwrites g_act with
                        # the i+1 prefetch), decay own S half. Bit-identical
                        # to V0's expgt1: same GM inputs, same op sequence. ----
                        T.tile.broadcast(cum, dtb1)
                        T.tile.add(g_act, g_act, cum)
                        T.tile.mul(g_act, g_act, expa[0])
                        T.tile.sigmoid(g_act, g_act)
                        T.tile.mul(g_act, g_act, lower_bound)
                        T.pipe_barrier("v")
                        T.copy(g_act[0, :], cum[0, :])
                        for t in T.serial(1, BT):
                            T.tile.add(cum[t, :], cum[t - 1, :], g_act[t, :])
                        T.pipe_barrier("v")
                        T.copy(cum[BT - 1, :], expgt1[0, :])
                        T.tile.exp(expgt1, expgt1)
                        T.pipe_barrier("v")
                        for r in T.serial(D // 2):
                            T.tile.mul(S_ub[D // 2 + r, :], S_ub[D // 2 + r, :], expgt1[0, :])
                        T.pipe_barrier("v")
                        if i + 1 < NT_i:
                            # ---- V1 F-v: consume v/g(i+1) prefetch + beta(i+1)
                            # (during the OUT/DS waits; v_ub(i) used by RHS) ----
                            T.wait_flag("mte2", "v", 5)
                            T.tile.cast(v_ub, pf16[2, :, :], "CAST_NONE", BT * D)
                            T.tile.cast(g_act, pf16[3, :, :], "CAST_NONE", BT * D)
                            gn1 = g_start + BT
                            for t in T.serial(BT):
                                beta16[t] = beta[gn1 + t, i_h]  # scalar GM load
                            T.tile.cast(beta_f, beta16, "CAST_NONE", BT)
                            T.tile.sigmoid(beta_f, beta_f)
                            T.pipe_barrier("v")

                    # Output on V1 (overlaps V0's F prefetch-consume window)
                    T.wait_cross_flag(SEM_OUT)
                    if vid == 1:
                        T.set_flag("mte3", "v", 3)  # buf16[0] was read by MTE3 for the ws_rhs store
                        T.wait_flag("mte3", "v", 3)
                        T.copy(ws_out[i_n, i_h, :, :], kd_f)  # fused result
                        T.set_flag("mte2", "v", 2)
                        T.wait_flag("mte2", "v", 2)
                        T.tile.cast(buf16[0, :, :], kd_f, "CAST_RINT", BT * D)
                        T.set_flag("v", "mte3", 5)
                        T.wait_flag("v", "mte3", 5)
                        T.copy(buf16[0, 0:chunk_len, :], out[g_start : g_start + chunk_len, i_h, :])

                    if vid == 0 and i + 1 < NT_i:
                        # ---- F: consume q/k/g prefetch (casts + beta +
                        # normalize run during the DS wait / C's G7 window) ----
                        gn = g_start + BT
                        T.wait_flag("mte2", "v", 4)
                        T.tile.cast(q_ub, pf16[0, :, :], "CAST_NONE", BT * D)
                        T.tile.cast(k_ub, pf16[1, :, :], "CAST_NONE", BT * D)
                        T.tile.cast(g_act, pf16[3, :, :], "CAST_NONE", BT * D)
                        for t in T.serial(BT):
                            beta16[t] = beta[gn + t, i_h]  # scalar GM load
                        T.tile.cast(beta_f, beta16, "CAST_NONE", BT)
                        T.tile.sigmoid(beta_f, beta_f)
                        T.pipe_barrier("v")
                        T.tile.mul(cum, q_ub, q_ub)
                        T.reduce_sum(cum, tmp_row, dim=-1)
                        T.tile.add(tmp_row, tmp_row, EPS)
                        T.tile.sqrt(tmp_row, tmp_row)
                        T.tile.div(tmp_row, ones_v, tmp_row)
                        T.tile.broadcast(kd_f, tmp_row, axis=1)
                        T.tile.mul(q_ub, q_ub, kd_f)
                        T.tile.mul(cum, k_ub, k_ub)
                        T.reduce_sum(cum, lrow, dim=-1)
                        T.tile.add(lrow, lrow, EPS)
                        T.tile.sqrt(lrow, lrow)
                        T.tile.div(lrow, ones_v, lrow)
                        T.tile.broadcast(kd_f, lrow, axis=1)
                        T.tile.mul(k_ub, k_ub, kd_f)
                        T.pipe_barrier("v")

                    # State update SECOND (after C's G7 completes), fp32 end-to-end:
                    # L0C fp32 -> FIXPIPE -> GM fp32 (ws_delta) -> MTE2 -> UB fp32 (dh) -> S_ub += dh.
                    # V0 owns S rows [0, D/2) = delta quarters 0-1, V1 owns [D/2, D) = quarters 2-3.
                    # Each quarter [32,128] (16KB) is read into dh and added; dh is reused for the
                    # next quarter only after a V->MTE2 event (the add must have finished reading dh,
                    # otherwise MTE2 overwrites it and the first quarter gets the second one's data).
                    T.wait_cross_flag(SEM_DS)
                    for qc in T.serial(2):
                        q_lo = vid * (D // 2) + qc * (D // 4)
                        T.copy(ws_delta[i_n, i_h, q_lo : q_lo + D // 4, :], dh)
                        T.set_flag("mte2", "v", 2)
                        T.wait_flag("mte2", "v", 2)
                        T.tile.add(S_ub[q_lo : q_lo + D // 4, :], S_ub[q_lo : q_lo + D // 4, :], dh)
                        T.pipe_barrier("v")
                        T.set_flag("v", "mte2", 1)
                        T.wait_flag("v", "mte2", 1)

                T.set_flag("mte3", "v", 4)  # h0A / h0B were read by MTE3 (ws_S stores)
                T.wait_flag("mte3", "v", 4)
                if vid == 0:
                    # final_state upper half (rows 0-63)
                    for r in T.serial(D // 4):
                        T.tile.cast(h0A[r, :], S_ub[r, :], "CAST_RINT", D)
                    T.set_flag("v", "mte3", 5)
                    T.wait_flag("v", "mte3", 5)
                    T.copy(h0A[:, :], final_state[i_n, i_h, 0 : D // 4, :])
                    for r in T.serial(D // 4):
                        T.tile.cast(h0B[r, :], S_ub[D // 4 + r, :], "CAST_RINT", D)
                    T.set_flag("v", "mte3", 5)
                    T.wait_flag("v", "mte3", 5)
                    T.copy(h0B[:, :], final_state[i_n, i_h, D // 4 : D // 2, :])
                if vid == 1:
                    # final_state lower half (rows 64-127)
                    for r in T.serial(D // 4):
                        T.tile.cast(h0A[r, :], S_ub[D // 2 + r, :], "CAST_RINT", D)
                    T.set_flag("v", "mte3", 5)
                    T.wait_flag("v", "mte3", 5)
                    T.copy(h0A[:, :], final_state[i_n, i_h, D // 2 : D // 2 + D // 4, :])
                    for r in T.serial(D // 4):
                        T.tile.cast(h0B[r, :], S_ub[D // 2 + D // 4 + r, :], "CAST_RINT", D)
                    T.set_flag("v", "mte3", 5)
                    T.wait_flag("v", "mte3", 5)
                    T.copy(h0B[:, :], final_state[i_n, i_h, D // 2 + D // 4 : D, :])

    return main


def flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lower_bound=-5.0, initial_state=None, final_state=None, cu_seqlens=None):
    """Host wrapper. q/k/v/g: [1, T, H, D] bf16; beta: [1, T, H] bf16;
    A_log [H] fp32; dt_bias [H, D] fp32; initial_state [N, H, D, D] bf16.
    Returns (out [1, T, H, D] bf16, final_state [N, H, D, D] bf16).
    """
    assert q.dim() == 4 and q.shape[0] == 1
    T_total, H, D = q.shape[1], q.shape[2], q.shape[3]
    BT = 16

    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, T_total], dtype=torch.int32)
    cu = cu_seqlens.to(torch.int32).cpu()
    N = cu.shape[0] - 1
    NT_max = 0
    for s in range(N):
        t_len = int(cu[s + 1]) - int(cu[s])
        NT_max = max(NT_max, (t_len + BT - 1) // BT)

    dev = q.device
    h0 = initial_state if initial_state is not None else torch.zeros(N, H, D, D, dtype=torch.bfloat16, device=dev)
    out_k = torch.zeros(T_total, H, D, dtype=torch.bfloat16, device=dev)
    fs_k = final_state if final_state is not None else torch.zeros(N, H, D, D, dtype=torch.bfloat16, device=dev)
    ws_ops = torch.empty(N, H, 4, BT, D, dtype=torch.bfloat16, device=dev)
    ws_S = torch.empty(N, H, D, D, dtype=torch.bfloat16, device=dev)
    ws_lm = torch.empty(N, H, 2, BT, BT, dtype=torch.float32, device=dev)
    ws_mqk = torch.empty(N, H, BT, BT, dtype=torch.bfloat16, device=dev)
    ws_inv = torch.empty(N, H, BT, BT, dtype=torch.bfloat16, device=dev)
    ws_rhs = torch.empty(N, H, BT, D, dtype=torch.bfloat16, device=dev)
    ws_u = torch.empty(N, H, BT, D, dtype=torch.bfloat16, device=dev)
    ws_vp = torch.empty(N, H, BT, D, dtype=torch.float32, device=dev)
    ws_out = torch.empty(N, H, BT, D, dtype=torch.float32, device=dev)
    ws_delta = torch.empty(N, H, D, D, dtype=torch.float32, device=dev)
    ker = flash_kda_kernel(N, H, T_total, NT_max, D=D, BT=BT, scale=scale, lower_bound=lower_bound)
    ker(
        h0.to(dev),
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        g.squeeze(0),
        beta.squeeze(0),
        A_log.to(dev),
        dt_bias.to(dev),
        cu.to(dev),
        out_k,
        fs_k,
        ws_ops,
        ws_S,
        ws_lm,
        ws_mqk,
        ws_inv,
        ws_rhs,
        ws_u,
        ws_vp,
        ws_out,
        ws_delta,
    )
    return out_k.unsqueeze(0), fs_k
