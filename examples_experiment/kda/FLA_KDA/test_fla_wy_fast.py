"""fla_wy_fast test: representative L0 + L1 cases with PyTorch golden.

fwd: k/v/A/beta bf16 + gk fp32 -> (w, u, kg) bf16
bwd: all fp32 -> (dA, dk2, dv, dbeta, dg2) fp32

Precision: mixed-tolerance dual gate inlined per dtype
(|actual - golden| <= atol + rtol * |golden| element-wise, plus
matched_ratio >= 0.99 and max_abs_error <= limit overall).
"""

import os
import sys

import tilelang
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fla_wy_fast import fla_wy_fast_bwd, fla_wy_fast_fwd  # noqa: E402


# ============================================================================
# Golden reference implementations (PyTorch chunk-loop)
# ============================================================================
def fla_wy_fast_fwd_ref(k, v, beta, gk, A, use_kg=True):
    """fwd golden. k[B,S,H,DK]/v[B,S,H,DV]/beta[B,S,H] bf16, gk fp32,
    A[B,S,H,C] bf16 -> (w, u, kg) bf16. C = 64."""
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    C = A.shape[-1]
    assert S % C == 0, "S must be divisible by chunk size"
    NT = S // C
    k_f, v_f = k.float(), v.float()
    b_f, g_f, A_f = beta.float(), gk.float(), A.float()
    w = torch.empty(B, S, H, DK, dtype=k.dtype)
    u = torch.empty(B, S, H, DV, dtype=v.dtype)
    kg = torch.empty(B, S, H, DK, dtype=k.dtype) if use_kg else None
    for i in range(NT):
        sl = slice(i * C, (i + 1) * C)
        A_c = A_f[:, sl, :, :]  # [B, C, H, C]
        b_c = b_f[:, sl, :]  # [B, C, H]
        k_c, v_c, g_c = k_f[:, sl], v_f[:, sl], g_f[:, sl]
        # u = A_c @ (beta ⊙ v)
        V_b = v_c * b_c.unsqueeze(-1)
        u[:, sl] = torch.einsum("bmhj,bjhd->bmhd", A_c, V_b).to(v.dtype)
        # w = A_c @ (beta ⊙ k ⊙ 2^g)
        pow2 = torch.exp2(g_c)  # [B, C, H, DK]
        K_bg = k_c * b_c.unsqueeze(-1) * pow2
        w[:, sl] = torch.einsum("bmhj,bjhd->bmhd", A_c, K_bg).to(k.dtype)
        if use_kg:
            g_n = g_f[:, (i + 1) * C - 1, :, :]  # chunk last row [B, H, DK]
            kg[:, sl] = (k_c * torch.exp2(g_n.unsqueeze(1) - g_c)).to(k.dtype)
    return w, u, kg


def fla_wy_fast_bwd_ref(k, v, beta, gk, A, dw, du, dk, dg):
    """bwd golden. all fp32 -> (dA, dk2, dv, dbeta, dg2) all fp32."""
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    C = A.shape[-1]
    assert S % C == 0
    NT = S // C
    k_f, v_f = k.float(), v.float()
    b_f, g_f, A_f = beta.float(), gk.float(), A.float()
    dw_f, du_f = dw.float(), du.float()
    dk_f, dg_f = dk.float(), dg.float()
    dA = torch.empty(B, S, H, C)
    dk2 = torch.empty(B, S, H, DK)
    dv = torch.empty(B, S, H, DV)
    dbeta = torch.empty(B, S, H)
    dg2 = torch.empty(B, S, H, DK)
    for i in range(NT):
        sl = slice(i * C, (i + 1) * C)
        A_c = A_f[:, sl]  # [B, C, H, C]
        b_c = b_f[:, sl]  # [B, C, H]
        k_c, v_c, g_c = k_f[:, sl], v_f[:, sl], g_f[:, sl]
        dw_c, du_c = dw_f[:, sl], du_f[:, sl]
        dk_c, dg_c = dk_f[:, sl], dg_f[:, sl]
        pow2 = torch.exp2(g_c)
        K_bg = k_c * b_c.unsqueeze(-1) * pow2
        V_b = v_c * b_c.unsqueeze(-1)
        # S = strict_tril(dw @ K_bg^T + du @ V_b^T); tril over the chunk dims
        S = torch.einsum("bmhd,bjhd->bmhj", dw_c, K_bg) + torch.einsum("bmhd,bjhd->bmhj", du_c, V_b)
        S = torch.tril(S.permute(0, 2, 1, 3), -1).permute(0, 2, 1, 3)
        # X = A_c^T @ dw ; Y = A_c^T @ du
        X = torch.einsum("bjhi,bjhd->bihd", A_c, dw_c)
        Y = torch.einsum("bjhi,bjhd->bihd", A_c, du_c)
        dk2[:, sl] = X * b_c.unsqueeze(-1) * pow2 + dk_c
        dv[:, sl] = Y * b_c.unsqueeze(-1)
        dbeta[:, sl] = (X * k_c * pow2).sum(-1) + (Y * v_c).sum(-1)
        dg2[:, sl] = K_bg * X + dg_c
        # dA = -strict_tril(A_c^T @ S @ A_c^T)
        T1 = torch.einsum("bjhi,bjhm->bihm", A_c, S)  # A_c^T @ S
        T2 = torch.einsum("bihm,bnhm->bihn", T1, A_c)  # @ A_c^T
        dA[:, sl] = -torch.tril(T2.permute(0, 2, 1, 3), -1).permute(0, 2, 1, 3)
    return dA, dk2, dv, dbeta, dg2


def fla_wy_fast_fwd_ref_upstream_dtype(k, v, beta, gk, A, use_kg=True):
    """Upstream Triton dtype-rounding mimic for the fwd.

    Mirrors the reference implementation's intermediate casts:
      u side: (beta * v) rounded back to v's dtype (bf16) before the GEMM;
      w side: K_bg rounded back to k's dtype (bf16) before the GEMM;
      GEMM accumulates in fp32 and the stored outputs are bf16.
    Used alongside the pure-fp32 mathematical reference to separate
    "algorithmic error" from "upstream dtype semantics" (review item).
    """
    B, S, H, DK = k.shape
    DV = v.shape[-1]
    C = A.shape[-1]
    NT = S // C
    k_f, v_f = k.float(), v.float()
    b_f, g_f, A_f = beta.float(), gk.float(), A.float()
    w = torch.empty(B, S, H, DK, dtype=k.dtype)
    u = torch.empty(B, S, H, DV, dtype=v.dtype)
    kg = torch.empty(B, S, H, DK, dtype=k.dtype) if use_kg else None
    for i in range(NT):
        sl = slice(i * C, (i + 1) * C)
        A_c = A_f[:, sl, :, :]  # bf16-quantized operand, as upstream
        b_c = b_f[:, sl, :]
        k_c, v_c, g_c = k_f[:, sl], v_f[:, sl], g_f[:, sl]
        # upstream: b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        V_b = (v_c * b_c.unsqueeze(-1)).to(v.dtype).float()
        u[:, sl] = torch.einsum("bmhj,bjhd->bmhd", A_c, V_b).to(v.dtype)
        # upstream: K_bg converted back to k's dtype before the GEMM
        pow2 = torch.exp2(g_c)
        K_bg = (k_c * b_c.unsqueeze(-1) * pow2).to(k.dtype).float()
        w[:, sl] = torch.einsum("bmhj,bjhd->bmhd", A_c, K_bg).to(k.dtype)
        if use_kg:
            g_n = g_f[:, (i + 1) * C - 1, :, :]
            kg[:, sl] = (k_c * torch.exp2(g_n.unsqueeze(1) - g_c)).to(k.dtype)
    return w, u, kg


# ============================================================================
# Input construction (CPU randn + single H2D)
# ============================================================================
def make_fwd_inputs(B, S, H, DK, DV, chunk, seed):
    gen = torch.Generator().manual_seed(seed)
    k = torch.randn(B, S, H, DK, generator=gen).to(torch.bfloat16)
    v = torch.randn(B, S, H, DV, generator=gen).to(torch.bfloat16)
    beta = torch.randn(B, S, H, generator=gen).to(torch.bfloat16)
    gk = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    A = torch.randn(B, S, H, chunk, generator=gen).to(torch.bfloat16)
    cpu = (k, v, beta, gk, A)
    npu = tuple(t.npu() for t in cpu)
    return npu, cpu


def make_bwd_inputs(B, S, H, DK, DV, chunk, seed):
    gen = torch.Generator().manual_seed(seed)
    k = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    v = torch.randn(B, S, H, DV, generator=gen, dtype=torch.float32)
    beta = torch.randn(B, S, H, generator=gen, dtype=torch.float32)
    gk = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    A = torch.randn(B, S, H, chunk, generator=gen, dtype=torch.float32)
    dw = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    du = torch.randn(B, S, H, DV, generator=gen, dtype=torch.float32)
    dk = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    dg = torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32)
    cpu = (k, v, beta, gk, A, dw, du, dk, dg)
    npu = tuple(t.npu() for t in cpu)
    return npu, cpu


def check_output(name, out, ref, atol, rtol, max_abs_limit, required_ratio):
    """Inlined mixed-tolerance dual gate (element-wise |a-g| <= atol+rtol*|g|,
    overall matched_ratio >= required and max_abs <= limit)."""
    y_cpu = out.detach().cpu().float()
    ref_cpu = ref.detach().cpu().float()
    m = torch.isfinite(ref_cpu)
    abs_err = (y_cpu[m] - ref_cpu[m]).abs()
    ratio = (abs_err <= (atol + rtol * ref_cpu[m].abs())).float().mean().item()
    max_abs = abs_err.max().item()
    assert ratio >= required_ratio and max_abs <= max_abs_limit, f"{name} precision fail: ratio={ratio:.4f} max_abs={max_abs:.3e}"
    print(f"Test pass! {name}: matched_ratio={ratio:.4f} max_abs={max_abs:.3e}")


def test_fla_wy_fast_l0_l1():
    """L0 minimal gates + L1 benchmark shapes, fwd and bwd."""
    # Representative configs: L0 minimal gates + L1 benchmark shapes
    test_configs = [
        ("l0_fwd_min", "fwd", (1, 128, 2, 64, 64), 1001, "L0"),
        ("l0_bwd_min", "bwd", (1, 128, 2, 64, 64), 1003, "L0"),
        ("l1_fwd_bench", "fwd", (1, 8192, 64, 128, 128), 2101, "L1"),
        ("l1_bwd_bench", "bwd", (1, 32768, 8, 128, 128), 2103, "L1"),
        ("l0_bwd_dk64_dv128", "bwd", (1, 128, 2, 64, 128), 2105, "L0"),
        ("l0_bwd_dk128_dv64", "bwd", (1, 128, 2, 128, 64), 2107, "L0"),
    ]

    for name, kind, shape, seed, level in test_configs:
        B, S, H, DK, DV = shape
        print(f"Testing {name} ({kind} {level}) with shape={shape}")
        if kind == "fwd":
            npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, seed)
            w, u, kg = fla_wy_fast_fwd(*npu_in)
            torch.npu.synchronize()
            print("Init successful!")
            gw, gu, gkg = fla_wy_fast_fwd_ref(*cpu_in)
            # bf16 mixed tolerance
            atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
            check_output("w", w, gw, atol, rtol, max_abs_limit, required_ratio)
            check_output("u", u, gu, atol, rtol, max_abs_limit, required_ratio)
            check_output("kg", kg, gkg, atol, rtol, max_abs_limit, required_ratio)
        else:
            npu_in, cpu_in = make_bwd_inputs(B, S, H, DK, DV, 64, seed)
            dA, dk2, dv, dbeta, dg2 = fla_wy_fast_bwd(*npu_in)
            torch.npu.synchronize()
            print("Init successful!")
            gdA, gdk2, gdv, gdbeta, gdg2 = fla_wy_fast_bwd_ref(*cpu_in)
            # fp32 mixed tolerance
            atol, rtol, max_abs_limit, required_ratio = 2**-16, 2**-10, 1e-2, 0.99
            check_output("dA", dA, gdA, atol, rtol, max_abs_limit, required_ratio)
            check_output("dk2", dk2, gdk2, atol, rtol, max_abs_limit, required_ratio)
            check_output("dv", dv, gdv, atol, rtol, max_abs_limit, required_ratio)
            check_output("dbeta", dbeta, gdbeta, atol, rtol, max_abs_limit, required_ratio)
            check_output("dg2", dg2, gdg2, atol, rtol, max_abs_limit, required_ratio)


def test_fla_wy_fast_fwd_coverage():
    """Fwd shape coverage, unsupported-DK rejection, dtype-semantics duel."""
    # ========================================================================
    # fwd coverage (review fix): shape/tiling edges + dtype-semantics duel
    # ========================================================================
    print("--- fwd coverage ---")
    fwd_cov = [
        # DK != DV (independent K/V tiling paths)
        ("dk_ne_dv", (1, 128, 2, 128, 64), 301),
        # chunk counts 1 / 2 / 3 (S = 64 / 128 / 192)
        ("s64_1chunk", (1, 64, 2, 64, 64), 302),
        ("s128_2chunk", (1, 128, 2, 64, 64), 303),
        ("s192_3chunk", (1, 192, 2, 64, 64), 304),
        # supported tiling extremes (block = dim // 2 in {16, 32, 48, 64})
        ("d32_block16", (1, 128, 2, 32, 32), 305),
        ("d96_block48", (1, 128, 2, 96, 96), 306),
    ]
    for name, shape, seed in fwd_cov:
        B, S, H, DK, DV = shape
        print(f"Testing fwd_cov_{name} with shape={shape}")
        npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, seed)
        w, u, kg = fla_wy_fast_fwd(*npu_in)
        torch.npu.synchronize()
        gw, gu, gkg = fla_wy_fast_fwd_ref(*cpu_in)
        atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
        check_output("w", w, gw, atol, rtol, max_abs_limit, required_ratio)
        check_output("u", u, gu, atol, rtol, max_abs_limit, required_ratio)
        check_output("kg", kg, gkg, atol, rtol, max_abs_limit, required_ratio)

    # unsupported dims must raise (not silently mis-tiling)
    try:
        make = make_fwd_inputs(1, 128, 2, 80, 80, 64, 307)
        fla_wy_fast_fwd(*make[0])
        raise AssertionError("DK=80 should have been rejected")
    except ValueError:
        print("Test pass! unsupported DK=80 raises ValueError")

    # dtype-semantics duel: fp32-math reference AND upstream-dtype reference
    print("Testing fwd_dtype_semantics (fp32 math vs upstream bf16 rounding)")
    npu_in, cpu_in = make_fwd_inputs(1, 128, 4, 64, 64, 64, 308)
    w, u, kg = fla_wy_fast_fwd(*npu_in)
    torch.npu.synchronize()
    gw32, gu32, _ = fla_wy_fast_fwd_ref(*cpu_in)
    gwup, guup, _ = fla_wy_fast_fwd_ref_upstream_dtype(*cpu_in)
    for name, out, g32, gup in (("w", w, gw32, gwup), ("u", u, gu32, guup)):
        y = out.cpu().float()
        e_math = (y - g32.float()).abs().max().item()
        e_up = (gup.float() - g32.float()).abs().max().item()
        e_duel = (y - gup.float()).abs().max().item()
        print(f"  {name}: ours-vs-fp32math={e_math:.4g} upstream-vs-fp32math={e_up:.4g} ours-vs-upstream={e_duel:.4g}")
        # the native fp32 path must be no further from fp32 math than the
        # upstream dtype path is (higher-precision semantics retained)
        assert e_math <= e_up + 1e-6, (
            f"{name}: native fp32 path drifted further from fp32 math ({e_math:.4g}) than the upstream dtype path ({e_up:.4g})"
        )
    print("Test pass! fwd dtype semantics: native fp32 >= upstream precision")


def test_fla_wy_fast_kg_extreme_gate():
    """kg precision with large, close gates (difference-before-scale)."""
    B, S, H, DK, DV = 1, 64, 1, 64, 32
    k = torch.ones(B, S, H, DK).to(torch.bfloat16)
    v = torch.zeros(B, S, H, DV).to(torch.bfloat16)
    beta = torch.ones(B, S, H).to(torch.bfloat16)
    gk = torch.full((B, S, H, DK), -1e7, dtype=torch.float32)
    gk[:, -1, :, :] = -1e7 - 1
    A = torch.eye(64, dtype=torch.bfloat16).view(1, 64, 1, 64).repeat(B, 1, H, 1)
    w, u, kg = fla_wy_fast_fwd(k.npu(), v.npu(), beta.npu(), gk.npu(), A.npu())
    torch.npu.synchronize()
    gw, gu, gkg = fla_wy_fast_fwd_ref(k, v, beta, gk, A)
    atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
    check_output("kg", kg, gkg, atol, rtol, max_abs_limit, required_ratio)
    # first chunk's first 63 rows: kg = k * 2^(g_n - g) = 0.5 exactly
    err = (kg[0, :63, 0, :].float() - 0.5).abs().max().item()
    assert err <= atol + rtol * 0.5, f"kg extreme-gate deviation too large: {err:.3e}"
    print("Test pass! kg extreme-gate cancellation regression")


def test_fla_wy_fast_large_heads():
    """Per-head beta loads at large H (fwd bf16 H=2048, bwd fp32 H=1024)."""
    B, S, H, DK, DV = 1, 64, 2048, 64, 32
    npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, 501)
    w, u, kg = fla_wy_fast_fwd(*npu_in)
    torch.npu.synchronize()
    gw, gu, gkg = fla_wy_fast_fwd_ref(*cpu_in)
    atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
    check_output("w", w, gw, atol, rtol, max_abs_limit, required_ratio)
    check_output("u", u, gu, atol, rtol, max_abs_limit, required_ratio)
    check_output("kg", kg, gkg, atol, rtol, max_abs_limit, required_ratio)

    B, S, H, DK, DV = 1, 64, 1024, 32, 32
    npu_in, cpu_in = make_bwd_inputs(B, S, H, DK, DV, 64, 502)
    dA, dk2, dv, dbeta, dg2 = fla_wy_fast_bwd(*npu_in)
    torch.npu.synchronize()
    gdA, gdk2, gdv, gdbeta, gdg2 = fla_wy_fast_bwd_ref(*cpu_in)
    atol, rtol, max_abs_limit, required_ratio = 2**-16, 2**-10, 1e-2, 0.99
    for name, got, ref in (("dA", dA, gdA), ("dk2", dk2, gdk2), ("dv", dv, gdv), ("dbeta", dbeta, gdbeta), ("dg2", dg2, gdg2)):
        check_output(name, got, ref, atol, rtol, max_abs_limit, required_ratio)


if __name__ == "__main__":
    tilelang.cache.clear_cache()
    torch.manual_seed(0)
    test_fla_wy_fast_l0_l1()
    test_fla_wy_fast_fwd_coverage()
    test_fla_wy_fast_kg_extreme_gate()
    test_fla_wy_fast_large_heads()
    print("Kernel Output Match!")
