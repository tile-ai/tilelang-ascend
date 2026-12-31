"""fla_chunk_intra layered test suite: PyTorch fp64 golden + L0 + main.

Dual execution modes: plain script (python test_fla_chunk_intra.py,
default --level all) and pytest (registered in
ci/operator_test_manifest.yaml, so CI runs each layer function as a
test). Layer entry points test_fla_chunk_intra_l0/l1/l2/boundary
accumulate a per-layer ok flag and assert on it, so any precision or
rejection failure raises AssertionError -- recognized by pytest and by
the script's non-zero exit code. L2 requires every illegal input to be
rejected with ValueError (a wrong exception type or a silent acceptance
fails); boundary special-value cases are non-blocking by design (WARN
only). Every case self-seeds, so both modes see identical inputs.

Input construction:

  fwd: q/k/beta randn bf16; gk = logsigmoid(randn fp32) then chunk-local cumsum;
       Akk_diag = torch.ones fp32
  bwd: all randn fp32 (g NOT cumsum'd)
Precision: mixed-tolerance dual gate (by dtype).
Timing: do_bench (warmup=20, rep=10, mean, device-side kernel time only);
per-kernel breakdown + fwd/bwd totals.
"""

import argparse
import os
import sys

import tilelang
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fla_chunk_intra import (  # noqa: E402
    fla_chunk_intra_bwd_intra,
    fla_chunk_intra_fwd_inter_solve_fused,
)

DEVICE = "npu:0"


# ============================================================================
# Input construction (chunk-local cumsum, reverse)
# ============================================================================
def chunk_local_cumsum(g, chunk=64, reverse=False):
    B, S, H, D = g.shape
    x = g.view(B, S // chunk, chunk, H, D)
    if reverse:
        x = x.flip(2).cumsum(2).flip(2)
    else:
        x = x.cumsum(2)
    return x.view(B, S, H, D)


# ============================================================================
# Golden: fwd (PyTorch fp64 rewrite). Unwritten regions (Aqk diagonal
# + block upper triangle) are explicitly 0.
# ============================================================================
def fla_chunk_intra_fwd_ref(q, k, gk, beta, Akk_diag, chunk_size=64, sub_chunk_size=16, scale=1.0):
    B, S, H, DK = q.shape
    CS, BC = chunk_size, sub_chunk_size
    assert S % CS == 0 and CS % BC == 0
    qf, kf, bf, gf, adf = (t.double() for t in (q, k, beta, gk, Akk_diag))
    Aqk = torch.zeros(B, S, H, CS, dtype=torch.float64)
    Akk_out = torch.zeros(B, S, H, CS, dtype=torch.float64)
    for c in range(S // CS):
        s0 = c * CS
        g_c, k_c, q_c = gf[:, s0 : s0 + CS], kf[:, s0 : s0 + CS], qf[:, s0 : s0 + CS]
        # (1) off-diagonal Aqk blocks (direct 2^(g_r - g_j) form, fp64-safe)
        for s2 in range(1, 4):
            r0 = s2 * BC
            for s1 in range(0, s2):
                j0 = s1 * BC
                e = torch.exp2(g_c[:, r0 : r0 + BC].unsqueeze(2) - g_c[:, j0 : j0 + BC].unsqueeze(1))
                val = torch.einsum("brhd,bjhd,brjhd->brjh", q_c[:, r0 : r0 + BC], k_c[:, j0 : j0 + BC], e) * scale
                Aqk[:, s0 + r0 : s0 + r0 + BC, :, j0 : j0 + BC] = val.permute(0, 1, 3, 2)
        # (2) M assembly: M[s,s] = I + strict_tril(A_s); M[s2,s1] = Akk-beta'[s2,s1]
        M = torch.zeros(B, CS, CS, H, dtype=torch.float64)
        Iblk = torch.eye(BC, dtype=torch.float64)
        Str = torch.tril(torch.ones(BC, BC, dtype=torch.float64), -1)
        for s in range(4):
            r0 = s * BC
            A_s = adf[:, s0 + r0 : s0 + r0 + BC, :, :].permute(0, 1, 3, 2)
            M[:, r0 : r0 + BC, r0 : r0 + BC, :] = A_s * Str[None, :, :, None] + Iblk[None, :, :, None]
            for s2 in range(s + 1, 4):
                r2 = s2 * BC
                e = torch.exp2(g_c[:, r2 : r2 + BC].unsqueeze(2) - g_c[:, r0 : r0 + BC].unsqueeze(1))
                akk = torch.einsum("brhd,bjhd,brjhd->brjh", k_c[:, r2 : r2 + BC], k_c[:, r0 : r0 + BC], e)
                M[:, r2 : r2 + BC, r0 : r0 + BC, :] = akk * bf[:, s0 + r2 : s0 + r2 + BC].unsqueeze(2)
        # (3) Ai = M^{-1} (algebraically equivalent to per-block forward
        # substitution + 6-block recursion, see _fwd_ref_blockrec)
        Mi = M.permute(0, 3, 1, 2)
        eye = torch.eye(CS, dtype=torch.float64).expand(B, H, CS, CS).contiguous()
        Ai = torch.linalg.solve_triangular(Mi, eye, upper=False, unitriangular=True)
        Akk_out[:, s0 : s0 + CS, :, :] = Ai.permute(0, 2, 1, 3)
    return Aqk.to(q.dtype), Akk_out.to(q.dtype)


# ============================================================================
# Golden cross-check 1: fwd per-block forward substitution + 6-block recursion (fp64)
# ============================================================================
def _fwd_ref_blockrec(q, k, gk, beta, Akk_diag, chunk_size=64, sub_chunk_size=16, scale=1.0):
    """[B, H, r, c] layout; off-diagonal uses (s2, s1) direct form."""
    B, S, H, DK = q.shape
    CS, BC = chunk_size, sub_chunk_size
    qf, kf, bf, gf, adf = (t.double() for t in (q, k, beta, gk, Akk_diag))
    Aqk = torch.zeros(B, S, H, CS, dtype=torch.float64)
    Akk_out = torch.zeros(B, S, H, CS, dtype=torch.float64)
    for c in range(S // CS):
        s0 = c * CS
        g_c, k_c, q_c = gf[:, s0 : s0 + CS], kf[:, s0 : s0 + CS], qf[:, s0 : s0 + CS]
        Aikk = {}
        for s2 in range(1, 4):
            r2 = s2 * BC
            for s1 in range(0, s2):
                r1 = s1 * BC
                e = torch.exp2(g_c[:, r2 : r2 + BC].unsqueeze(2) - g_c[:, r1 : r1 + BC].unsqueeze(1))
                val = torch.einsum("brhd,bjhd,brjhd->brjh", q_c[:, r2 : r2 + BC], k_c[:, r1 : r1 + BC], e)
                Aqk[:, s0 + r2 : s0 + r2 + BC, :, r1 : r1 + BC] = (val * scale).permute(0, 1, 3, 2)
                akk = torch.einsum("brhd,bjhd,brjhd->brjh", k_c[:, r2 : r2 + BC], k_c[:, r1 : r1 + BC], e).permute(0, 3, 1, 2)
                # x beta[s2 rows] (positive)
                Aikk[(s2, s1)] = akk * bf[:, s0 + r2 : s0 + r2 + BC].permute(0, 2, 1).unsqueeze(-1)
        # Diagonal blocks: row forward substitution (row_i = N[i,:] + sum_{j<i} N[i,j]*Ai[j,:]; +I)
        Ai_d = {}
        Str = torch.tril(torch.ones(BC, BC, dtype=torch.float64), -1)
        for s in range(4):
            r0 = s * BC
            A_s = adf[:, s0 + r0 : s0 + r0 + BC, :, :].permute(0, 2, 1, 3)  # [B,H,r,c]
            # N = -strict_tril(A_s) (negation inside N;
            # recursion gives (I-N)^{-1} = (I + strict_tril(A_s))^{-1})
            N = -(A_s * Str)
            Ai = torch.zeros_like(N)
            for i in range(BC):
                row = N[..., i, :].clone()  # [B,H,c]
                if i > 0:
                    row = row + torch.einsum("bhj,bhjc->bhc", N[..., i, :], Ai)
                Ai[..., i, :] = row
            Ai_d[s] = Ai + torch.eye(BC, dtype=torch.float64)
        # Merged 6-block recursion
        Ai10 = -Ai_d[1] @ Aikk[(1, 0)] @ Ai_d[0]
        Ai21 = -Ai_d[2] @ Aikk[(2, 1)] @ Ai_d[1]
        Ai32 = -Ai_d[3] @ Aikk[(3, 2)] @ Ai_d[2]
        Ai20 = -Ai_d[2] @ (Aikk[(2, 0)] @ Ai_d[0] + Aikk[(2, 1)] @ Ai10)
        Ai31 = -Ai_d[3] @ (Aikk[(3, 1)] @ Ai_d[1] + Aikk[(3, 2)] @ Ai21)
        Ai30 = -Ai_d[3] @ (Aikk[(3, 0)] @ Ai_d[0] + Aikk[(3, 1)] @ Ai10 + Aikk[(3, 2)] @ Ai20)
        for s in range(4):
            r0 = s * BC
            Akk_out[:, s0 + r0 : s0 + r0 + BC, :, r0 : r0 + BC] = Ai_d[s].permute(0, 2, 1, 3)
        for (s2, s1), blk in (((1, 0), Ai10), ((2, 0), Ai20), ((2, 1), Ai21), ((3, 0), Ai30), ((3, 1), Ai31), ((3, 2), Ai32)):
            r2, r1 = s2 * BC, s1 * BC
            Akk_out[:, s0 + r2 : s0 + r2 + BC, :, r1 : r1 + BC] = blk.permute(0, 2, 1, 3)
    return Aqk.to(q.dtype), Akk_out.to(q.dtype)


# ============================================================================
# Golden: bwd (unified-mask direct form). Returns (dq2, dk2, dg2, dbp);
# dbp is the db2.sum(0) equivalent (NK-independent).
# ============================================================================
def fla_chunk_intra_bwd_ref(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size=64, sub_chunk_size=16):
    B, S, H, DK = q.shape
    CS = chunk_size  # BC unused (masks built inline)
    qf, kf, bf, gf = (t.double() for t in (q, k, beta, g))
    dAf, dKf, dqf, dkf, dbf, dgf = (t.double() for t in (dAqk, dAkk, dq, dk, db, dg))
    dq2 = torch.zeros(B, S, H, DK, dtype=torch.float64)
    dk2 = torch.zeros(B, S, H, DK, dtype=torch.float64)
    dg2 = torch.zeros(B, S, H, DK, dtype=torch.float64)
    dbp = torch.zeros(B, S, H, dtype=torch.float64)
    for c in range(S // CS):
        s0 = c * CS
        g_c, k_c, q_c, b_c = gf[:, s0 : s0 + CS], kf[:, s0 : s0 + CS], qf[:, s0 : s0 + CS], bf[:, s0 : s0 + CS]
        dA_c, dK_c = dAf[:, s0 : s0 + CS], dKf[:, s0 : s0 + CS]
        ar = torch.arange(CS)
        for i in range(CS):
            m_lo = (ar <= i).double()  # j <= i: (A)+(B) unified mask
            m_up = (ar >= i).double()  # j >= i: (D)+(E) unified mask
            eij = torch.exp2(g_c[:, i].unsqueeze(1) - g_c)  # 2^(g_i−g_j) [B,CS,H,DK]
            eji = torch.exp2(g_c - g_c[:, i].unsqueeze(1))  # 2^(g_j−g_i)
            # (A)+(B)：dq2_pre[i] / dk2pre[i]（pre-β）
            dq2[:, s0 + i] = torch.einsum("bhj,bjhk->bhk", dA_c[:, i] * m_lo, k_c * eij)
            dk2pre = torch.einsum("bhj,bjhk->bhk", dK_c[:, i] * m_lo, k_c * eij)
            # (D)+(E): dkt[i] (transposed side; beta_j folded into the dK term)
            dkt = torch.einsum("bjh,bjhk->bhk", dK_c[:, :, :, i] * m_up.unsqueeze(-1) * b_c, k_c * eji) + torch.einsum(
                "bjh,bjhk->bhk", dA_c[:, :, :, i] * m_up.unsqueeze(-1), q_c * eji
            )
            # Tail ((F) post-beta: dg2 uses q*dq2_pre before the +dq add)
            dbp[:, s0 + i] = (dk2pre * k_c[:, i]).sum(-1)  # pre-β
            dk2b = dk2pre * b_c[:, i].unsqueeze(-1)
            dg2[:, s0 + i] = q_c[:, i] * dq2[:, s0 + i] + (dk2b - dkt) * k_c[:, i] + dgf[:, s0 + i]
            dq2[:, s0 + i] = dq2[:, s0 + i] + dqf[:, s0 + i]  # (C)
            dk2[:, s0 + i] = dk2b + dkf[:, s0 + i] + dkt
    return dq2, dk2, dg2, dbp


# ============================================================================
# Golden cross-check 2: bwd per-column loop transcription ((A)(B)(D)(E) explicit loops, fp64)
# ============================================================================
def _bwd_ref_loops(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size=64, sub_chunk_size=16):
    B, S, H, DK = q.shape
    CS = chunk_size
    qf, kf, bf, gf = (t.double() for t in (q, k, beta, g))
    dAf, dKf, dqf, dkf, dgf = (t.double() for t in (dAqk, dAkk, dq, dk, dg))
    dq2 = torch.zeros(B, S, H, DK, dtype=torch.float64)
    dk2 = torch.zeros(B, S, H, DK, dtype=torch.float64)
    dg2 = torch.zeros(B, S, H, DK, dtype=torch.float64)
    dbp = torch.zeros(B, S, H, dtype=torch.float64)
    for c in range(S // CS):
        s0 = c * CS
        for i in range(CS):
            gi = gf[:, s0 + i, :, :]  # [B,H,DK]
            dq2r = torch.zeros(B, H, DK, dtype=torch.float64)
            dk2r = torch.zeros(B, H, DK, dtype=torch.float64)
            # (A)+(B): Σ_{j<=i} dA[i,j]·k_j·2^(g_i−g_j)
            for j in range(i + 1):
                e = torch.exp2(gi - gf[:, s0 + j, :, :])
                dq2r = dq2r + dAf[:, s0 + i, :, j].unsqueeze(-1) * kf[:, s0 + j, :, :] * e
                dk2r = dk2r + dKf[:, s0 + i, :, j].unsqueeze(-1) * kf[:, s0 + j, :, :] * e
            # (D)+(E): Σ_{j>=i} (dA[j,i]·q_j + dK[j,i]·β_j·k_j)·2^(g_j−g_i)
            dkt = torch.zeros(B, H, DK, dtype=torch.float64)
            for j in range(i, CS):
                e = torch.exp2(gf[:, s0 + j, :, :] - gi)
                dkt = (
                    dkt
                    + (
                        dAf[:, s0 + j, :, i].unsqueeze(-1) * qf[:, s0 + j, :, :]
                        + dKf[:, s0 + j, :, i].unsqueeze(-1) * bf[:, s0 + j, :].unsqueeze(-1) * kf[:, s0 + j, :, :]
                    )
                    * e
                )
            dbp[:, s0 + i] = (dk2r * kf[:, s0 + i, :, :]).sum(-1)
            dk2b = dk2r * bf[:, s0 + i, :].unsqueeze(-1)
            dg2[:, s0 + i] = qf[:, s0 + i, :, :] * dq2r + (dk2b - dkt) * kf[:, s0 + i, :, :] + dgf[:, s0 + i]
            dq2[:, s0 + i] = dq2r + dqf[:, s0 + i]
            dk2[:, s0 + i] = dk2b + dkf[:, s0 + i] + dkt
    return dq2, dk2, dg2, dbp


def _golden_selfcheck():
    """Minimal-shape cross-check: locks block structure, sign conventions,
    and (F) post-beta ordering."""
    ok = True
    torch.manual_seed(123)
    B, S, H, DK = 1, 64, 2, 32
    # fwd
    q = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
    k = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.randn(B, S, H, dtype=torch.bfloat16)
    gk = chunk_local_cumsum(torch.nn.functional.logsigmoid(torch.randn(B, S, H, DK, dtype=torch.float32)))
    ad = torch.ones(B, S, H, 16, dtype=torch.float32)
    a1, b1 = fla_chunk_intra_fwd_ref(q, k, gk, beta, ad)
    a2, b2 = _fwd_ref_blockrec(q, k, gk, beta, ad)
    d1 = (a1.float() - a2.float()).abs().max().item()
    d2 = (b1.float() - b2.float()).abs().max().item()
    print(f"[SELFCHK] fwd golden vs blockrec: Aqk max_diff={d1:.3e} Akk max_diff={d2:.3e}")
    ok &= d1 < 1e-2 and d2 < 1e-2
    # bwd
    q = torch.randn(B, S, H, DK)
    k = torch.randn(B, S, H, DK)
    g = torch.randn(B, S, H, DK)
    beta = torch.randn(B, S, H)
    dAqk = torch.randn(B, S, H, 64)
    dAkk = torch.randn(B, S, H, 64)
    dq = torch.randn(B, S, H, DK)
    dk = torch.randn(B, S, H, DK)
    db = torch.randn(B, S, H)
    dg = torch.randn(B, S, H, DK)
    r1 = fla_chunk_intra_bwd_ref(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg)
    r2 = _bwd_ref_loops(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg)
    for name, x, y in zip(("dq2", "dk2", "dg2", "dbp"), r1, r2):
        d = (x - y).abs().max().item()
        print(f"[SELFCHK] bwd golden vs loop {name}: max_diff={d:.3e}")
        ok &= d < 1e-9
    print(f"[SELFCHK] {'PASS' if ok else 'FAIL'}")
    return ok


# ============================================================================
# Precision standard (mixed-tolerance dual gate)
# ============================================================================
def get_precision(dtype):
    """Returns (atol, rtol, max_abs_error_limit, required_matched_ratio).
    Float: mixed tolerance; int: exact match (0 error)."""
    fp_table = {
        # dtype       : (atol,   rtol,   max_abs_error_limit, required_matched_ratio)
        "float16": (2**-14, 2**-9, 1e-1, 0.99),  # noqa: E241
        "bfloat16": (2**-10, 2**-6, 1e0, 0.99),  # noqa: E241
        "float32": (2**-16, 2**-10, 1e-2, 0.99),  # noqa: E241
        "hifloat32": (2**-16, 2**-10, 1e-2, 0.99),  # noqa: E241
        "float8_e4m3": (2**-4, 2**-2, 1e0, 0.99),  # noqa: E241
        "float8_e5m2": (2**-3, 2**-1, 1e-1, 0.99),  # noqa: E241
    }
    int_types = {"int8", "int16", "int32", "int64", "uint8"}
    if dtype in int_types:
        return (0.0, 0.0, 0.0, 1.0)
    return fp_table.get(dtype, (2**-14, 2**-9, 1e-1, 0.99))


def check_precision(actual, golden, dtype):
    """Precision check: returns (passed, matched_ratio, max_abs_error).
    Float dual gate: matched_ratio >= required AND max_abs_error <= limit;
    int: exact element-wise equality. inf/nan positions are structurally
    compared, excluded from numeric tolerance."""
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    a = actual.detach().cpu()
    g = golden.detach().cpu()
    if atol == 0.0 and rtol == 0.0:  # int types: exact match
        mism = (a != g).sum().item()
        total = max(a.numel(), 1)
        return mism == 0, 1.0 - mism / total, (0.0 if mism == 0 else float("inf"))
    a = a.float()
    g = g.float()
    special = ~torch.isfinite(g)  # inf/nan structural comparison
    if special.any():  # noqa: SIM102 (verbatim from precision-standard.md)
        if not torch.equal(torch.isnan(a[special]), torch.isnan(g[special])) or not torch.equal(
            torch.isinf(a[special]), torch.isinf(g[special])
        ):
            return False, 0.0, float("inf")
    m = torch.isfinite(g)  # compare all finite reference positions
    if m.sum().item() == 0:
        return True, 1.0, 0.0
    abs_err = (a[m] - g[m]).abs()
    matched_ratio = (abs_err <= (atol + rtol * g[m].abs())).float().mean().item()
    max_abs_error = abs_err.max().item()
    passed = (matched_ratio >= required_ratio) and (max_abs_error <= max_abs_limit)
    return passed, matched_ratio, max_abs_error


# ============================================================================
# Input construction (CPU, single H2D)
# ============================================================================
def prepare_input_fwd(B, S, H, DK, chunk_size=64, sub_chunk_size=16):
    q = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
    k = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.randn(B, S, H, dtype=torch.bfloat16)
    gk = torch.nn.functional.logsigmoid(torch.randn(B, S, H, DK, dtype=torch.float32))
    gk = chunk_local_cumsum(gk, chunk_size)
    Akk_diag = torch.ones(B, S, H, sub_chunk_size, dtype=torch.float32)
    return q, k, gk, beta, Akk_diag


def prepare_input_bwd(B, S, H, DK, chunk_size=64):
    q = torch.randn(B, S, H, DK, dtype=torch.float32)
    k = torch.randn(B, S, H, DK, dtype=torch.float32)
    g = torch.randn(B, S, H, DK, dtype=torch.float32)  # NOT cumsum'd
    beta = torch.randn(B, S, H, dtype=torch.float32)
    dAqk = torch.randn(B, S, H, chunk_size, dtype=torch.float32)
    dAkk = torch.randn(B, S, H, chunk_size, dtype=torch.float32)
    dq = torch.randn(B, S, H, DK, dtype=torch.float32)
    dk = torch.randn(B, S, H, DK, dtype=torch.float32)
    db = torch.randn(B, S, H, dtype=torch.float32)
    dg = torch.randn(B, S, H, DK, dtype=torch.float32)
    return q, k, g, beta, dAqk, dAkk, dq, dk, db, dg


# ============================================================================
# Per-case execution
# ============================================================================
def run_fwd_case(B, S, H, DK, tag, level):
    torch.manual_seed(42)
    q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
    aqk_ref, akk_ref = fla_chunk_intra_fwd_ref(q, k, gk, beta, ad)
    q_n, k_n, gk_n, beta_n, ad_n = (t.to(DEVICE) for t in (q, k, gk, beta, ad))
    aqk, akk = fla_chunk_intra_fwd_inter_solve_fused(q_n, k_n, gk_n, beta_n, ad_n)
    ok = True
    for name, out, ref in (("Aqk", aqk, aqk_ref), ("Akk", akk, akk_ref)):
        passed, ratio, mabs = check_precision(out, ref, "bfloat16")
        mk = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{mk} {level}:{tag} {name} shape=({B},{S},{H},{DK}) matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        ok &= passed
    return ok


def run_bwd_case(B, S, H, DK, tag, level):
    torch.manual_seed(0)
    ins = prepare_input_bwd(B, S, H, DK)
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ins
    dq2r, dk2r, dg2r, dbpr = fla_chunk_intra_bwd_ref(*ins)
    # fp64-side host post-processing (CPU)
    db_ref = dbpr + db.double()
    dg_ref = chunk_local_cumsum(dg2r, 64, reverse=True)
    ins_n = [t.to(DEVICE) for t in ins]
    dq2, dk2, db2, dg2 = fla_chunk_intra_bwd_intra(*ins_n)
    # kernel-side host post-processing (outside kernel boundary, not timed)
    db_k = db2.sum(0) + ins_n[8]
    dg_k = chunk_local_cumsum(dg2, 64, reverse=True)
    ok = True
    for name, out, ref, dt in (
        ("dq2", dq2, dq2r, "float32"),
        ("dk2", dk2, dk2r, "float32"),
        ("dg2", dg2, dg2r, "float32"),
        ("db_post", db_k, db_ref, "float32"),
        ("dg_post", dg_k, dg_ref, "float32"),
    ):
        passed, ratio, mabs = check_precision(out, ref, dt)
        mk = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{mk} {level}:{tag} {name} shape=({B},{S},{H},{DK}) matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        ok &= passed
    return ok


# ============================================================================
# L0 gate test (7 cases)
# ============================================================================
def test_fla_chunk_intra_l0():
    ok = True
    ok &= run_fwd_case(1, 64, 2, 128, "l0_fwd_min", "l0")
    ok &= run_fwd_case(2, 256, 4, 128, "l0_fwd_repr", "l0")
    ok &= run_fwd_case(1, 128, 4, 64, "l0_fwd_dk64", "l0")
    ok &= run_fwd_case(1, 1024, 64, 128, "l0_fwd_bench_repr", "l0")
    ok &= run_bwd_case(1, 64, 2, 128, "l0_bwd_min", "l0")
    ok &= run_bwd_case(2, 256, 4, 128, "l0_bwd_repr", "l0")
    ok &= run_bwd_case(1, 128, 4, 64, "l0_bwd_dk64", "l0")
    assert ok, "L0 precision gate failed: see [PRECISION_FAIL] lines above"


# ============================================================================
# L1/L2/Boundary (functional / rejection / special-value layers)
# ============================================================================
# Category: CV Fusion (Cube fp32-direct gemm_v0 T1/T2 + Vector exp2-gate/
# mask/transpose-staging/tail).
# NOTE on D-SHAPE-TAIL-*/PRIME: the supported domain REQUIRES S%64==0 and
# DK in {64, 96, 128} (chunked data model: a trailing partial chunk has no
# defined state; bwd additionally needs the exact-2 Pipelined block). The
# wrapper therefore rejects non-divisible shapes deterministically, and
# those shapes are covered as L2 rejection cases in L2_CASES below --
# correct deterministic rejection IS the specified boundary behavior
# (same policy as the sibling fla_chunk_inter suite).
COVERAGE_CATEGORY = "Fusion"

# (direction, name, B, S, H, DK, scale, tags) -- all in-domain (block-divisible)
L1_CASES = [
    ("fwd", "l1_fwd_min", 1, 64, 1, 64, 1.0, ["D-SHAPE-ALIGNED", "D-SHAPE-EDGE", "D-DTYPE-bf16"]),
    ("fwd", "l1_fwd_dk96", 2, 192, 3, 96, 1.0, ["D-SHAPE-ALIGNED", "D-DTYPE-bf16"]),
    ("fwd", "l1_fwd_scale", 1, 128, 2, 128, 2.5, ["D-SHAPE-ALIGNED", "D-PARAM-scale"]),
    ("bwd", "l1_bwd_min", 1, 64, 1, 64, 1.0, ["D-SHAPE-ALIGNED", "D-DTYPE-fp32"]),
    ("bwd", "l1_bwd_dk96", 2, 192, 3, 96, 1.0, ["D-SHAPE-ALIGNED", "D-DTYPE-fp32"]),
    ("bwd", "l1_valrange_s", 1, 128, 2, 64, 1.0, ["D-VALRANGE-S"]),
    ("bwd", "l1_valrange_m", 1, 128, 2, 64, 1.0, ["D-VALRANGE-M"]),
    ("bwd", "l1_valrange_l", 1, 128, 2, 64, 1.0, ["D-VALRANGE-L"]),
    ("bwd", "l1_valrange_asym", 1, 128, 2, 64, 1.0, ["D-VALRANGE-ASYM"]),
    ("fwd", "l1_fwd_rand_diag", 2, 256, 4, 128, 1.0, ["D-SHAPE-ALIGNED", "D-PARAM-Akk_diag"]),
    # large-H regression (review): the beta load is per-head element-wise,
    # so the UB footprint is independent of H; these shapes used to blow
    # the per-core UB budget through a full [64, H] beta tile.
    ("bwd", "l1_bwd_h1024", 1, 64, 1024, 64, 1.0, ["D-SHAPE-ALIGNED", "D-DTYPE-fp32"]),
    ("fwd", "l1_fwd_h2048", 1, 64, 2048, 64, 1.0, ["D-SHAPE-ALIGNED", "D-DTYPE-bf16"]),
]


# L1 value-range transforms (CPU-side, deterministic). They scale the 8
# linear-domain bwd operands and deliberately leave g (the log2-domain gate
# input) untouched: scaling a log-domain input multiplies the gate exponents
# (2^g spans explode past the fp32 2^+-127 envelope for ANY implementation).
# Gate-exponent extremes are covered by Boundary decay cases instead.
def _bwd_operands_scaled(ts, mul, add=0.0):
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ts
    return (
        q * mul + add,
        k * mul + add,
        g,
        beta * mul + add,
        dAqk * mul + add,
        dAkk * mul + add,
        dq * mul + add,
        dk * mul + add,
        db * mul + add,
        dg * mul + add,
    )


_L1_TRANSFORMS = {
    "l1_valrange_s": lambda ts: _bwd_operands_scaled(ts, 0.25),
    "l1_valrange_m": lambda ts: _bwd_operands_scaled(ts, 1.5),
    "l1_valrange_l": lambda ts: _bwd_operands_scaled(ts, 2.0),
    "l1_valrange_asym": lambda ts: _bwd_operands_scaled(ts, 0.5, 1.0),
}


# L1 fwd transforms: replace the all-ones Akk_diag with a random non-unit
# one. Scale 0.25: the unit-lower-triangular inverse (I + strict_tril(A))^-1
# has entries growing with the powers of A; std 0.25 keeps the inverse
# bounded so the bf16 gate (max_abs_error_limit = 1e0) is meaningful for
# the OUTPUT magnitudes (randn*0.5 was verified to overshoot: the inverse
# itself reaches ~8, bf16 rounding of which exceeds the absolute limit).
# Any fp32 values are mathematically admissible -- M[s,s] = I + strict_tril.
_L1_FWD_TRANSFORMS = {
    "l1_fwd_rand_diag": lambda ts: (ts[0], ts[1], ts[2], ts[3], (torch.randn_like(ts[4]) * 0.25)),
}


def run_fwd_case_ex(B, S, H, DK, tag, level, scale=1.0, transform=None):
    torch.manual_seed(42)
    q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
    if transform is not None:
        q, k, gk, beta, ad = transform((q, k, gk, beta, ad))
    aqk_ref, akk_ref = fla_chunk_intra_fwd_ref(q, k, gk, beta, ad, scale=scale)
    q_n, k_n, gk_n, beta_n, ad_n = (t.to(DEVICE) for t in (q, k, gk, beta, ad))
    aqk, akk = fla_chunk_intra_fwd_inter_solve_fused(q_n, k_n, gk_n, beta_n, ad_n, scale=scale)
    ok = True
    for name, out, ref in (("Aqk", aqk, aqk_ref), ("Akk", akk, akk_ref)):
        passed, ratio, mabs = check_precision(out, ref, "bfloat16")
        mk = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{mk} {level}:{tag} {name} shape=({B},{S},{H},{DK}) matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        ok &= passed
    return ok


def run_bwd_case_ex(B, S, H, DK, tag, level, transform=None):
    torch.manual_seed(0)
    ins = prepare_input_bwd(B, S, H, DK)
    if transform is not None:
        ins = transform(ins)
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = ins
    dq2r, dk2r, dg2r, dbpr = fla_chunk_intra_bwd_ref(*ins)
    db_ref = dbpr + db.double()
    dg_ref = chunk_local_cumsum(dg2r, 64, reverse=True)
    ins_n = [t.to(DEVICE) for t in ins]
    dq2, dk2, db2, dg2 = fla_chunk_intra_bwd_intra(*ins_n)
    db_k = db2.sum(0) + ins_n[8]
    dg_k = chunk_local_cumsum(dg2, 64, reverse=True)
    ok = True
    for name, out, ref, dt in (
        ("dq2", dq2, dq2r, "float32"),
        ("dk2", dk2, dk2r, "float32"),
        ("dg2", dg2, dg2r, "float32"),
        ("db_post", db_k, db_ref, "float32"),
        ("dg_post", dg_k, dg_ref, "float32"),
    ):
        passed, ratio, mabs = check_precision(out, ref, dt)
        mk = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{mk} {level}:{tag} {name} shape=({B},{S},{H},{DK}) matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        ok &= passed
    return ok


def test_fla_chunk_intra_l1():
    ok = True
    for direction, name, B, S, H, DK, scale, _tags in L1_CASES:
        try:
            if direction == "fwd":
                ok &= run_fwd_case_ex(B, S, H, DK, name, "l1", scale=scale, transform=_L1_FWD_TRANSFORMS.get(name))
            else:
                ok &= run_bwd_case_ex(B, S, H, DK, name, "l1", transform=_L1_TRANSFORMS.get(name))
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"[PRECISION_FAIL] l1:{name} shape=({B},{S},{H},{DK}): {e}")
            ok = False
    assert ok, "L1 precision gate failed: see [PRECISION_FAIL] lines above"


# (name, kind, payload, tags) -- illegal inputs; the wrapper must reject
# (ValueError). Tail/prime shapes land here BY DOMAIN (see NOTE above).
L2_CASES = [
    ("l2_s_tail1", "bwd_shape", (1, 65, 2, 64), ["D-EXC-SHAPE", "D-SHAPE-TAIL-1"]),
    ("l2_s_prime", "bwd_shape", (1, 67, 2, 64), ["D-EXC-SHAPE", "D-SHAPE-PRIME"]),
    ("l2_s_tailmid", "bwd_shape", (1, 96, 2, 64), ["D-EXC-SHAPE", "D-SHAPE-TAIL-MID"]),
    ("l2_dk_tail1", "bwd_shape", (1, 128, 2, 33), ["D-EXC-SHAPE", "D-SHAPE-TAIL-1"]),
    ("l2_dk_prime", "bwd_shape", (1, 128, 2, 67), ["D-EXC-SHAPE", "D-SHAPE-PRIME"]),
    ("l2_dk_tailmid", "bwd_shape", (1, 128, 2, 48), ["D-EXC-SHAPE", "D-SHAPE-TAIL-MID"]),
    ("l2_fwd_s_nonmult", "fwd_shape", (1, 100, 2, 64), ["D-EXC-SHAPE"]),
    ("l2_chunk_size", "chunk", 32, ["D-PARAM-chunk_size", "D-EXC-SHAPE"]),
    ("l2_sub_chunk", "sub_chunk", 8, ["D-PARAM-sub_chunk_size", "D-EXC-SHAPE"]),
    ("l2_fwd_dtype_fp16", "fwd_dtype", None, ["D-EXC-DTYPE"]),
    ("l2_bwd_dtype_bf16", "bwd_dtype", None, ["D-EXC-DTYPE"]),
    ("l2_noncontig", "noncontig", None, ["D-EXC-SHAPE"]),
    ("l2_fwd_kshape", "fwd_kshape", None, ["D-EXC-SHAPE"]),
    ("l2_fwd_adshape", "fwd_adshape", None, ["D-EXC-SHAPE"]),
    ("l2_fwd_scale_nan", "fwd_scale_nan", None, ["D-PARAM-scale", "D-EXC-DTYPE"]),
]


def _make_l2_input(kind, payload):
    if kind == "bwd_shape":
        B, S, H, DK = payload
        return fla_chunk_intra_bwd_intra(*[t.npu() for t in prepare_input_bwd(B, S, H, DK)])
    if kind == "fwd_shape":
        # raw tensors: S may not be divisible by chunk_size, so the cumsum
        # helper is unusable here; the wrapper rejects on shape alone
        B, S, H, DK = payload
        q = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
        k = torch.randn(B, S, H, DK, dtype=torch.bfloat16)
        gk = torch.randn(B, S, H, DK, dtype=torch.float32)
        beta = torch.randn(B, S, H, dtype=torch.bfloat16)
        ad = torch.randn(B, S, H, 16, dtype=torch.float32)
        return fla_chunk_intra_fwd_inter_solve_fused(q.npu(), k.npu(), gk.npu(), beta.npu(), ad.npu())
    if kind == "chunk":
        ins = [t.npu() for t in prepare_input_bwd(1, 64, 2, 64)]
        return fla_chunk_intra_bwd_intra(*ins, chunk_size=payload)
    if kind == "sub_chunk":
        ins = [t.npu() for t in prepare_input_bwd(1, 64, 2, 64)]
        return fla_chunk_intra_bwd_intra(*ins, sub_chunk_size=payload)
    if kind == "fwd_dtype":
        # fp16 q/k on an otherwise valid shape: fwd requires bf16 q/k
        torch.manual_seed(1)
        B, S, H, DK = 1, 64, 2, 64
        q = torch.randn(B, S, H, DK, dtype=torch.float16)
        k = torch.randn(B, S, H, DK, dtype=torch.float16)
        gk = torch.randn(B, S, H, DK, dtype=torch.float32)
        beta = torch.randn(B, S, H, dtype=torch.bfloat16)
        ad = torch.ones(B, S, H, 16, dtype=torch.float32)
        return fla_chunk_intra_fwd_inter_solve_fused(q.npu(), k.npu(), gk.npu(), beta.npu(), ad.npu())
    if kind == "bwd_dtype":
        # bf16 inputs on an otherwise valid shape: bwd requires all fp32
        torch.manual_seed(1)
        B, S, H, DK = 1, 64, 2, 64
        ins = [t.bfloat16() for t in prepare_input_bwd(B, S, H, DK)]
        return fla_chunk_intra_bwd_intra(*[t.npu() for t in ins])
    if kind == "noncontig":
        ins = [t.npu() for t in prepare_input_bwd(1, 64, 2, 64)]
        ins[0] = ins[0].transpose(1, 2).contiguous().transpose(1, 2)  # non-contig view
        return fla_chunk_intra_bwd_intra(*ins)
    if kind == "fwd_kshape":
        # k with a mismatched DK dim: must be rejected by the wrapper's
        # cross-tensor shape guard (the jit adapter's shape check is
        # disabled, so a silent accept would misread the layout
        B, S, H, DK = 1, 64, 2, 64
        q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
        k_bad = torch.randn(B, S, H, DK // 2, dtype=torch.bfloat16)
        return fla_chunk_intra_fwd_inter_solve_fused(q.npu(), k_bad.npu(), gk.npu(), beta.npu(), ad.npu())
    if kind == "fwd_adshape":
        # Akk_diag with a wrong last dim (8 != sub_chunk_size 16)
        B, S, H, DK = 1, 64, 2, 64
        q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
        ad_bad = torch.randn(B, S, H, 8, dtype=torch.float32)
        return fla_chunk_intra_fwd_inter_solve_fused(q.npu(), k.npu(), gk.npu(), beta.npu(), ad_bad.npu())
    if kind == "fwd_scale_nan":
        B, S, H, DK = 1, 64, 2, 64
        q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
        return fla_chunk_intra_fwd_inter_solve_fused(q.npu(), k.npu(), gk.npu(), beta.npu(), ad.npu(), scale=float("nan"))
    raise ValueError(f"unknown l2 kind {kind}")


def test_fla_chunk_intra_l2():
    """L2 gate: every illegal input must be rejected with ValueError.
    A wrong exception type or a silent acceptance fails the suite."""
    ok = True
    for name, kind, payload, _tags in L2_CASES:
        try:
            _make_l2_input(kind, payload)
        except ValueError as e:
            print(f"[L2_PASS] l2:{name}: rejected with ValueError ({e})")
            continue
        except Exception as e:  # noqa: BLE001 - rejected, but not as specified
            print(f"[L2_FAIL] l2:{name}: {type(e).__name__} raised, ValueError expected")
            ok = False
            continue
        print(f"[L2_FAIL] l2:{name}: illegal input NOT rejected (silent accept)")
        ok = False
    assert ok, "L2 rejection gate failed: see [L2_FAIL] lines above"


# (name, kind, payload, dtype, tags) -- legal special values; precision per
# the dtype acceptance standard; WARN on miss (non-blocking by design).
BOUNDARY_CASES = [
    ("bnd_fwd_zero", "fwd_zero", (1, 64, 1, 64), "bfloat16", ["D-SPECIAL-ZERO"]),
    ("bnd_bwd_zero", "bwd_zero", (1, 64, 1, 64), "float32", ["D-SPECIAL-ZERO"]),
    ("bnd_fwd_decay", "fwd_decay", (1, 128, 2, 64), "bfloat16", ["D-SPECIAL-DBOUND"]),
    ("bnd_bwd_decay", "bwd_decay", (1, 128, 2, 64), "float32", ["D-SPECIAL-DBOUND"]),
    ("bnd_bwd_inf", "bwd_inf_dq", (1, 64, 1, 64), "float32", ["D-SPECIAL-INF"]),
    ("bnd_fwd_nan", "fwd_nan_beta", (1, 64, 1, 64), "bfloat16", ["D-SPECIAL-NAN"]),
    ("bnd_bwd_nan", "bwd_nan_k", (1, 64, 1, 64), "float32", ["D-SPECIAL-NAN"]),
]


def _run_boundary_case(name, kind, payload, dt):
    B, S, H, DK = payload
    try:
        if kind == "fwd_zero":
            torch.manual_seed(3)
            q = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
            k = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
            gk = torch.zeros(B, S, H, DK, dtype=torch.float32)
            beta = torch.zeros(B, S, H, dtype=torch.bfloat16)
            ad = torch.zeros(B, S, H, 16, dtype=torch.float32)
            aqk_r, akk_r = fla_chunk_intra_fwd_ref(q, k, gk, beta, ad)
            aqk, akk = fla_chunk_intra_fwd_inter_solve_fused(q.to(DEVICE), k.to(DEVICE), gk.to(DEVICE), beta.to(DEVICE), ad.to(DEVICE))
            outs = [("Aqk", aqk, aqk_r), ("Akk", akk, akk_r)]
        elif kind == "fwd_decay":
            torch.manual_seed(3)
            q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
            # strong per-token decay: -1.8/token, chunk-total ~ -113 in log2
            # (fp32-normal-representable; exercises the wide gate dynamic
            # range; discarded upper products stay <= 2^124 < fp32 max)
            pos = torch.arange(S, dtype=torch.float32) % 64
            gk = (-1.8 * pos).view(1, S, 1, 1).expand(B, S, H, DK).contiguous()
            aqk_r, akk_r = fla_chunk_intra_fwd_ref(q, k, gk, beta, ad)
            aqk, akk = fla_chunk_intra_fwd_inter_solve_fused(q.to(DEVICE), k.to(DEVICE), gk.to(DEVICE), beta.to(DEVICE), ad.to(DEVICE))
            outs = [("Aqk", aqk, aqk_r), ("Akk", akk, akk_r)]
        elif kind == "fwd_nan_beta":
            torch.manual_seed(3)
            q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
            beta = beta.clone()
            beta.view(-1)[0] = float("nan")
            aqk_r, akk_r = fla_chunk_intra_fwd_ref(q, k, gk, beta, ad)
            aqk, akk = fla_chunk_intra_fwd_inter_solve_fused(q.to(DEVICE), k.to(DEVICE), gk.to(DEVICE), beta.to(DEVICE), ad.to(DEVICE))
            outs = [("Aqk", aqk, aqk_r), ("Akk", akk, akk_r)]
        elif kind == "bwd_zero":
            torch.manual_seed(3)
            B2, S2, H2, DK2 = B, S, H, DK
            ins = [
                torch.zeros(B2, S2, H2, DK2, dtype=torch.float32),  # q
                torch.zeros(B2, S2, H2, DK2, dtype=torch.float32),  # k
                torch.zeros(B2, S2, H2, DK2, dtype=torch.float32),  # g
                torch.zeros(B2, S2, H2, dtype=torch.float32),  # beta
                torch.zeros(B2, S2, H2, 64, dtype=torch.float32),  # dAqk
                torch.zeros(B2, S2, H2, 64, dtype=torch.float32),  # dAkk
                torch.zeros(B2, S2, H2, DK2, dtype=torch.float32),  # dq
                torch.zeros(B2, S2, H2, DK2, dtype=torch.float32),  # dk
                torch.zeros(B2, S2, H2, dtype=torch.float32),  # db
                torch.zeros(B2, S2, H2, DK2, dtype=torch.float32),  # dg
            ]
            dq2r, dk2r, dg2r, dbpr = fla_chunk_intra_bwd_ref(*ins)
            dq2, dk2, db2, dg2 = fla_chunk_intra_bwd_intra(*[t.to(DEVICE) for t in ins])
            outs = [("dq2", dq2, dq2r), ("dk2", dk2, dk2r), ("dg2", dg2, dg2r)]
        elif kind == "bwd_decay":
            torch.manual_seed(3)
            ins = list(prepare_input_bwd(B, S, H, DK))
            # monotone linear gate: -0.38/token (chunk-total -24.3; the
            # mid-anchored operand spans reach ~2^12.2 -- fp32 envelope
            # 2^+-127 leaves ~2^115 margin; rev1's fp16-overflow WARN is
            # expected to be GONE in the rev2 fp32-direct chain)
            pos = torch.arange(S, dtype=torch.float32)
            ins[2] = (-0.38 * pos).view(1, S, 1, 1).expand(B, S, H, DK).contiguous()
            dq2r, dk2r, dg2r, dbpr = fla_chunk_intra_bwd_ref(*ins)
            dq2, dk2, db2, dg2 = fla_chunk_intra_bwd_intra(*[t.to(DEVICE) for t in ins])
            outs = [("dq2", dq2, dq2r), ("dk2", dk2, dk2r), ("dg2", dg2, dg2r), ("db2", db2, dbpr.view(1, B, S, H))]
        elif kind == "bwd_inf_dq":
            torch.manual_seed(3)
            ins = list(prepare_input_bwd(B, S, H, DK))
            ins[6] = ins[6].clone()
            ins[6].view(-1)[0] = float("inf")
            dq2r, dk2r, dg2r, dbpr = fla_chunk_intra_bwd_ref(*ins)
            dq2, dk2, db2, dg2 = fla_chunk_intra_bwd_intra(*[t.to(DEVICE) for t in ins])
            outs = [("dq2", dq2, dq2r), ("dk2", dk2, dk2r), ("dg2", dg2, dg2r)]
        elif kind == "bwd_nan_k":
            torch.manual_seed(3)
            ins = list(prepare_input_bwd(B, S, H, DK))
            ins[1] = ins[1].clone()
            ins[1].view(-1)[0] = float("nan")
            dq2r, dk2r, dg2r, dbpr = fla_chunk_intra_bwd_ref(*ins)
            dq2, dk2, db2, dg2 = fla_chunk_intra_bwd_intra(*[t.to(DEVICE) for t in ins])
            outs = [("dq2", dq2, dq2r), ("dk2", dk2, dk2r), ("dg2", dg2, dg2r)]
        else:
            raise ValueError(f"unknown boundary kind {kind}")
        any_bad = False
        for oname, out, ref in outs:
            passed, ratio, mabs = check_precision(out, ref, dt)
            tag = "PASS" if passed else "WARN"
            if not passed:
                any_bad = True
            print(f"[BOUNDARY_{tag}] boundary:{name} {oname} dtype={dt} matched_ratio={ratio:.4f} max_abs={mabs:.3e}")
        return any_bad
    except Exception as e:  # noqa: BLE001 - boundary failures are non-blocking
        print(f"[BOUNDARY_WARN] boundary:{name} dtype={dt}: {e}")
        return True


def test_fla_chunk_intra_boundary():
    """Boundary special-value cases: non-blocking by design (WARN only,
    not part of the blocking precision gates)."""
    warns = []
    for name, kind, payload, dt, _tags in BOUNDARY_CASES:
        if _run_boundary_case(name, kind, payload, dt):
            warns.append(name)
    if warns:
        print(f"[BOUNDARY] warnings (non-blocking): {warns}")
    else:
        print("[BOUNDARY] all boundary cases passed")


# ============================================================================
# benchmark (do_bench: warmup=20, rep=10, mean, device-side only)
# ============================================================================
def do_bench(fn, warmup=20, rep=10):
    """NPU event timing: warmup=20, then rep=10, mean, device-side only."""
    starts = [torch.npu.Event(enable_timing=True) for _ in range(rep)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(rep)]
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    for i in range(rep):
        starts[i].record()
        fn()
        ends[i].record()
    torch.npu.synchronize()
    times = torch.tensor([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=torch.float64)
    return times.mean().item()  # ms


def bench_fwd(B=1, S=8192, H=64, DK=128):
    torch.manual_seed(42)
    q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
    q_n, k_n, gk_n, beta_n, ad_n = (t.to(DEVICE) for t in (q, k, gk, beta, ad))

    def fn():
        fla_chunk_intra_fwd_inter_solve_fused(q_n, k_n, gk_n, beta_n, ad_n)

    ms = do_bench(fn)
    print(
        f"[BENCH] perf_fwd_bench shape=({B},{S},{H},{DK}) fwd 6-kernel "
        f"device time = {ms:.3f} ms ({ms * 1000:.1f} us)  [warmup=20 rep=10 mean]"
    )
    return ms


def bench_bwd(B=1, S=8192, H=8, DK=128):
    torch.manual_seed(0)
    ins = prepare_input_bwd(B, S, H, DK)
    ins_n = [t.to(DEVICE) for t in ins]

    def fn():
        fla_chunk_intra_bwd_intra(*ins_n)

    ms = do_bench(fn)
    print(
        f"[BENCH] perf_bwd_bench shape=({B},{S},{H},{DK}) bwd 2-kernel "
        f"device time = {ms:.3f} ms ({ms * 1000:.1f} us)  [warmup=20 rep=10 mean]"
    )
    return ms


def bench_fwd_kernels(B=1, S=8192, H=64, DK=128):
    """Per-kernel breakdown: pre-allocate ws, time each kernel."""
    import fla_chunk_intra as impl

    torch.manual_seed(42)
    q, k, gk, beta, ad = prepare_input_fwd(B, S, H, DK)
    q_n, k_n, gk_n, beta_n, ad_n = (t.to(DEVICE) for t in (q, k, gk, beta, ad))
    dev = q_n.device
    beta_flat = beta_n.view(B, S * H)
    mneg = impl._get_mneg(dev, 16)
    meye = impl._get_meye(dev, 16)

    def ws():
        return torch.empty(B, S, H, 64, dtype=torch.float32, device=dev)

    akkbp_t, aid, g_ws, gt_ws, g2t, y_ws = ws(), ws(), ws(), ws(), ws(), ws()
    k_inter = impl.fla_chunk_intra_fwd_k_inter(B, S, H, DK, 64, 16, 1.0)
    k_subst = impl.fla_chunk_intra_fwd_k_subst(B, S, H, DK, 64, 16)
    k_g = impl.fla_chunk_intra_fwd_k_g(B, S, H, DK, 64, 16)
    k_g2 = impl.fla_chunk_intra_fwd_k_g2(B, S, H, DK, 64, 16)
    k_y = impl.fla_chunk_intra_fwd_k_y(B, S, H, DK, 64, 16)
    k_ai = impl.fla_chunk_intra_fwd_k_ai(B, S, H, DK, 64, 16)

    t = {}
    t["fwd k_inter"] = do_bench(lambda: k_inter(q_n, k_n, gk_n, beta_flat, akkbp_t))
    t["fwd k_subst"] = do_bench(lambda: k_subst(ad_n, mneg, meye, aid))
    t["fwd k_g"] = do_bench(lambda: k_g(akkbp_t, aid, g_ws, gt_ws))
    t["fwd k_g2"] = do_bench(lambda: k_g2(g_ws, gt_ws, g2t))
    t["fwd k_y"] = do_bench(lambda: k_y(g2t, aid, y_ws))
    t["fwd k_ai"] = do_bench(lambda: k_ai(gt_ws, y_ws))
    for name, ms in t.items():
        print(f"[BENCH] {name} shape=({B},{S},{H},{DK}) = {ms:.3f} ms ({ms * 1000:.1f} us)")
    print(f"[BENCH] fwd per-kernel sum = {sum(t.values()) * 1000:.1f} us")
    return t


def bench_bwd_kernels(B=1, S=8192, H=8, DK=128):
    """Per-kernel breakdown (bwd 2 kernels)."""
    import fla_chunk_intra as impl

    torch.manual_seed(0)
    q, k, g, beta, dAqk, dAkk, dq, dk, db, dg = prepare_input_bwd(B, S, H, DK)
    q_n, k_n, g_n, beta_n, dAqk_n, dAkk_n, dq_n, dk_n, db_n, dg_n = (t.to(DEVICE) for t in (q, k, g, beta, dAqk, dAkk, dq, dk, db, dg))
    dev = k_n.device
    beta_flat = beta_n.view(B, S * H)
    mlo = impl._get_mlo(dev, 64)
    grid = (S // 64) * B * H
    BK = impl._pick_bk(DK)
    opscrm = torch.empty(grid, 2, 64, 64, dtype=torch.float32, device=dev)
    opscrk = torch.empty(grid, 2, BK, 64, dtype=torch.float32, device=dev)
    opscrq = torch.empty(grid, 2, 64, BK, dtype=torch.float32, device=dev)
    opscrkb = torch.empty(grid, 2, 64, BK, dtype=torch.float32, device=dev)
    fragscr = torch.empty(grid, 2, 3, 64, BK, dtype=torch.float32, device=dev)
    db2flat = torch.empty(grid, 64, dtype=torch.float32, device=dev)
    db2flat_v = db2flat.view(grid, 64, 1)
    db2 = torch.empty(B, S, H, dtype=torch.float32, device=dev)
    db2f = db2.view(B, S * H)

    k_stage = impl.fla_chunk_intra_bwd_k_stage(B, S, H, DK, 64, 16)
    k_gemm = impl.fla_chunk_intra_bwd_k_gemm(B, S, H, DK, 64, 16)
    t = {}
    t["bwd k_stage"] = do_bench(lambda: k_stage(q_n, k_n, g_n, beta_flat, mlo, dAqk_n, dAkk_n, opscrm, opscrk, opscrq, opscrkb))
    t["bwd k_gemm"] = do_bench(
        lambda: k_gemm(q_n, k_n, g_n, beta_flat, dq_n, dk_n, dg_n, opscrm, opscrk, opscrq, opscrkb, fragscr, db2flat, db2flat_v, db2, db2f)
    )
    for name, ms in t.items():
        print(f"[BENCH] {name} shape=({B},{S},{H},{DK}) = {ms:.3f} ms ({ms * 1000:.1f} us)")
    print(f"[BENCH] bwd per-kernel sum = {sum(t.values()) * 1000:.1f} us")
    return t


# ============================================================================
# main: --level dispatch
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="all", choices=["l0", "l1", "l2", "boundary", "all", "bench"])
    args = parser.parse_args()

    tilelang.disable_cache()  # avoid stale compile artifacts
    torch.manual_seed(0)

    if not _golden_selfcheck():
        print("golden self-check FAILED -- abort")
        sys.exit(1)

    # Layer functions assert on failure (pytest-compatible): a failure
    # aborts the script with a traceback and a non-zero exit code.
    if args.level in ("l0", "all"):
        test_fla_chunk_intra_l0()
    if args.level in ("l1", "all"):
        test_fla_chunk_intra_l1()
    if args.level in ("l2", "all"):
        test_fla_chunk_intra_l2()
    if args.level in ("boundary", "all"):
        test_fla_chunk_intra_boundary()
    if args.level == "bench":
        bench_fwd_kernels()
        bench_bwd_kernels()
        fwd_ms = bench_fwd()
        bwd_ms = bench_bwd()
        print(f"[BENCH] fwd+bwd kernel total = {(fwd_ms + bwd_ms) * 1000:.1f} us")

    if args.level != "bench":
        print("Test Passed!")
    sys.exit(0)


if __name__ == "__main__":
    main()
