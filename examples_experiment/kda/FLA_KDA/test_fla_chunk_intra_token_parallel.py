"""fla_chunk_intra_token_parallel pytest tests: representative L0/L1 cases
with a PyTorch golden (collected by the manifest-driven pytest runner).

q/k/beta bf16 + gk fp32 (chunk-local cumsum of logsigmoid gates) ->
(Aqk [B,S,H,CS] bf16, Akk [B,S,H,SCS] bf16).

Precision: mixed-tolerance dual gate inlined per dtype
(|actual - golden| <= atol + rtol * |golden| element-wise, plus
matched_ratio >= 0.99 and max_abs_error <= limit overall).
"""

import os
import sys

import pytest
import torch
import torch_npu  # noqa: F401  (registers .npu() on torch)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fla_chunk_intra_token_parallel import (  # noqa: E402
    _intermediates_risk_overflow,
    fla_chunk_intra_token_parallel,
)


# ============================================================================
# Input construction (all on CPU)
# ============================================================================
def make_inputs(B, S, H, DK, chunk, seed):
    """q/k/beta randn bf16; gk = logsigmoid(randn fp32) followed by a
    chunk-local cumsum (per-chunk reset)."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(B, S, H, DK, generator=gen).to(torch.bfloat16)
    k = torch.randn(B, S, H, DK, generator=gen).to(torch.bfloat16)
    beta = torch.randn(B, S, H, generator=gen).to(torch.bfloat16)
    gk = torch.nn.functional.logsigmoid(torch.randn(B, S, H, DK, generator=gen, dtype=torch.float32))
    gk = gk.view(B, S // chunk, chunk, H, DK).cumsum(dim=2).view(B, S, H, DK)
    cpu = (q, k, gk, beta)
    npu = tuple(t.npu() for t in cpu)
    return npu, cpu


# ============================================================================
# PyTorch golden (fp32 domain, torch.exp2 exact semantics)
# ============================================================================
def fla_chunk_intra_token_parallel_ref(q, k, gk, beta, chunk_size=64, sub_chunk_size=16):
    """Vectorized golden. q/k [B,S,H,DK] bf16, gk [B,S,H,DK] fp32,
    beta [B,S,H] bf16 -> (Aqk [B,S,H,CS] bf16, Akk [B,S,H,SCS] bf16).
    Cleared-row semantics: uncovered Aqk columns 0, Akk diagonal 0."""
    B, S, H, DK = q.shape
    CS, SCS = chunk_size, sub_chunk_size
    assert S % CS == 0 and CS % SCS == 0
    qf, kf, bf, gf = q.float(), k.float(), beta.float(), gk.float()
    Aqk = torch.zeros(B, S, H, CS, dtype=torch.bfloat16)
    Akk = torch.zeros(B, S, H, SCS, dtype=torch.bfloat16)
    for c in range(S // CS):
        for s in range(CS // SCS):
            i_ts = c * CS + s * SCS
            sl = slice(i_ts, i_ts + SCS)
            g_sub, k_sub = gf[:, sl], kf[:, sl]  # [B,SCS,H,DK]
            e = torch.exp2(g_sub.unsqueeze(2) - g_sub.unsqueeze(1))  # [B,SCS(i),SCS(j),H,DK]
            kgj = k_sub.unsqueeze(1) * e  # k_j * 2^(g_i - g_j)
            aqk = torch.einsum("bihd,bijhd->bijh", qf[:, sl], kgj)
            akk = torch.einsum("bihd,bijhd->bijh", bf[:, sl].unsqueeze(-1) * k_sub, kgj)
            # masks broadcast over (i, j) = dims 1, 2 of the [B,SCS(i),SCS(j),H] tiles
            keep = torch.tril(torch.ones(SCS, SCS, dtype=torch.bool))[None, :, :, None]  # j <= i
            keep_strict = torch.tril(torch.ones(SCS, SCS, dtype=torch.bool), -1)[None, :, :, None]  # j < i
            aqk = aqk.masked_fill(~keep, 0.0)
            akk = akk.masked_fill(~keep_strict, 0.0)
            Aqk[:, sl, :, s * SCS : s * SCS + SCS] = aqk.permute(0, 1, 3, 2).to(torch.bfloat16)
            Akk[:, sl, :, :] = akk.permute(0, 1, 3, 2).to(torch.bfloat16)
    return Aqk, Akk


def check_output(name, out, ref, atol, rtol, max_abs_limit, required_ratio):
    """Mixed-tolerance dual gate (element-wise |a-g| <= atol+rtol*|g|,
    overall matched_ratio >= required and max_abs <= limit) plus an
    inf/nan structural comparison: non-finite golden positions must
    match the NaN/Inf pattern of the output exactly."""
    y_cpu = out.detach().cpu().float()
    ref_cpu = ref.detach().cpu().float()
    m = torch.isfinite(ref_cpu)
    if (~m).any():
        assert torch.equal(torch.isnan(y_cpu[~m]), torch.isnan(ref_cpu[~m])), f"{name} NaN pattern mismatch at non-finite golden positions"
        assert torch.equal(torch.isinf(y_cpu[~m]), torch.isinf(ref_cpu[~m])), f"{name} Inf pattern mismatch at non-finite golden positions"
    abs_err = (y_cpu[m] - ref_cpu[m]).abs()
    ratio = (abs_err <= (atol + rtol * ref_cpu[m].abs())).float().mean().item()
    max_abs = abs_err.max().item() if m.any() else 0.0
    assert ratio >= required_ratio and max_abs <= max_abs_limit, f"{name} precision fail: ratio={ratio:.4f} max_abs={max_abs:.3e}"
    print(f"Test pass! {name}: matched_ratio={ratio:.4f} max_abs={max_abs:.3e}")


def make_deep_gate_inputs(DK, seed):
    """All-ones q/k/beta and gk[t] = -1e8 - 8*t: deep absolute gates with
    small raw-domain differences. 2^-8 must be computed from the RAW
    difference (g_1 - g_0 = -8 exactly at 1-ulp gate spacing); scaling by
    ln2 BEFORE the subtraction would round the scaled values together and
    yield 2^0 = 1. Aqk[1, 0] must read 32 * 2^-8 = 0.125."""
    q = torch.ones(1, 64, 8, DK, dtype=torch.bfloat16)
    k = torch.ones(1, 64, 8, DK, dtype=torch.bfloat16)
    beta = torch.ones(1, 64, 8, dtype=torch.bfloat16)
    t = torch.arange(64, dtype=torch.float32)
    gk = (-1e8 - 8 * t).view(1, 64, 1, 1).expand(1, 64, 8, DK).contiguous()
    cpu = (q, k, gk, beta)
    npu = tuple(x.npu() for x in cpu)
    return npu, cpu


def test_l0_bench_repr():
    """Bench structure: H=64 with the full BH=8 head groups."""
    npu_in, cpu_in = make_inputs(1, 1024, 64, 128, 64, 1001)
    aqk, akk = fla_chunk_intra_token_parallel(*npu_in)
    torch.npu.synchronize()
    g_aqk, g_akk = fla_chunk_intra_token_parallel_ref(*cpu_in)
    atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
    check_output("Aqk", aqk, g_aqk, atol, rtol, max_abs_limit, required_ratio)
    check_output("Akk", akk, g_akk, atol, rtol, max_abs_limit, required_ratio)


def test_l1_aligned():
    """Multi-batch regular shape."""
    npu_in, cpu_in = make_inputs(2, 128, 8, 128, 64, 2101)
    aqk, akk = fla_chunk_intra_token_parallel(*npu_in)
    torch.npu.synchronize()
    g_aqk, g_akk = fla_chunk_intra_token_parallel_ref(*cpu_in)
    atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
    check_output("Aqk", aqk, g_aqk, atol, rtol, max_abs_limit, required_ratio)
    check_output("Akk", akk, g_akk, atol, rtol, max_abs_limit, required_ratio)


def test_l1_deep_gate():
    """Deep absolute gates: raw-domain anchor subtraction. The sentinel
    Aqk[1,0] must read 32 * 2^-8 = 0.125 exactly at 1-ulp gate spacing."""
    npu_in, cpu_in = make_deep_gate_inputs(32, 2201)
    aqk, akk = fla_chunk_intra_token_parallel(*npu_in)
    torch.npu.synchronize()
    v = aqk[0, 1, 0, 0].item()
    assert abs(v - 0.125) < 1e-3, f"deep-gate sentinel: Aqk[1,0]={v}, expected 0.125"
    g_aqk, g_akk = fla_chunk_intra_token_parallel_ref(*cpu_in)
    atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
    check_output("Aqk", aqk, g_aqk, atol, rtol, max_abs_limit, required_ratio)
    check_output("Akk", akk, g_akk, atol, rtol, max_abs_limit, required_ratio)


def test_domain_gates():
    """Out-of-budget and non-pow2 configs must be rejected cleanly."""
    q = torch.randn(1, 64, 8, 256).to(torch.bfloat16).npu()
    k = torch.randn(1, 64, 8, 256).to(torch.bfloat16).npu()
    beta = torch.randn(1, 64, 8).to(torch.bfloat16).npu()
    gk = torch.randn(1, 64, 8, 256, dtype=torch.float32).npu()
    with pytest.raises(ValueError):
        fla_chunk_intra_token_parallel(q, k, gk, beta)
    with pytest.raises(ValueError):
        fla_chunk_intra_token_parallel(
            q[:, :, :, :32].contiguous(), k[:, :, :, :32].contiguous(), gk[:, :, :, :32].contiguous(), beta, chunk_size=48, sub_chunk_size=3
        )
    # SCS=32: the a_agg+b_agg fp32 accumulators exceed the 192KB UB
    # budget at the BH=8 head group (review case).
    q2 = torch.randn(1, 64, 8, 128).to(torch.bfloat16).npu()
    k2 = torch.randn(1, 64, 8, 128).to(torch.bfloat16).npu()
    gk2 = torch.randn(1, 64, 8, 128, dtype=torch.float32).npu()
    with pytest.raises(ValueError):
        fla_chunk_intra_token_parallel(q2, k2, gk2, beta, sub_chunk_size=32)
    # CS=256: the drain staging scales with CS and passes the UB budget.
    # S must divide CS so this exercises the CS gate, not the S % CS one.
    q3 = torch.randn(1, 256, 8, 128).to(torch.bfloat16).npu()
    k3 = torch.randn(1, 256, 8, 128).to(torch.bfloat16).npu()
    gk3 = torch.randn(1, 256, 8, 128, dtype=torch.float32).npu()
    beta3 = torch.randn(1, 256, 8).to(torch.bfloat16).npu()
    with pytest.raises(ValueError):
        fla_chunk_intra_token_parallel(q3, k3, gk3, beta3, chunk_size=256)


def test_stability_gate():
    """Causal-block factorization keeps intermediates finite: deep gate
    spans with large input magnitudes now COMPUTE CORRECTLY instead of
    overflowing (review case). q[0] first channel = 32, gates row 0 = 0
    and the rest = -124 -> Aqk[0,0] must read 32 (the old mid-anchor
    implementation produced Inf)."""
    B, S, H, DK = 1, 64, 8, 32
    q = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
    q[0, 0, :, 0] = 32
    k = torch.ones(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.zeros(B, S, H, dtype=torch.bfloat16)
    gk = torch.zeros(B, S, H, DK, dtype=torch.float32)
    gk[:, 1:, :, :] = -124
    aqk, akk = fla_chunk_intra_token_parallel(q.npu(), k.npu(), gk.npu(), beta.npu())
    torch.npu.synchronize()
    v = aqk[0, 0, 0, 0].item()
    assert abs(v - 32.0) < 1e-3, f"deep-span sentinel: Aqk[0,0]={v}, expected 32"
    g_aqk, g_akk = fla_chunk_intra_token_parallel_ref(q, k, gk, beta)
    atol, rtol, max_abs_limit, required_ratio = 2**-10, 2**-6, 1e0, 0.99
    check_output("Aqk", aqk, g_aqk, atol, rtol, max_abs_limit, required_ratio)
    check_output("Akk", akk, g_akk, atol, rtol, max_abs_limit, required_ratio)
    # Akk-path amplitude case: k = beta = 2^16, span = 100 (the old check
    # had to reject this; the boundary-anchor factors keep it finite).
    q2 = torch.zeros(1, 64, 8, 32, dtype=torch.bfloat16).npu()
    k2 = torch.full((1, 64, 8, 32), 2.0**16, dtype=torch.bfloat16).npu()
    beta2 = torch.full((1, 64, 8), 2.0**16, dtype=torch.bfloat16).npu()
    gk2 = torch.zeros(1, 64, 8, 32, dtype=torch.float32).npu()
    gk2[:, 1:, :, :] = -100
    a2, kk2 = fla_chunk_intra_token_parallel(q2, k2, gk2, beta2)
    torch.npu.synchronize()
    assert torch.isfinite(a2.float()).all().item(), "Aqk must stay finite"
    assert torch.isfinite(kk2.float()).all().item(), "Akk must stay finite"


def test_bfloat16_amplitude_bound():
    """bf16 carries magnitudes up to ~2^128, not 2^16: q = 2^100 with a
    span of 30 gives log2|q| + span = 130 > 120, which must switch to
    the stable path instead of overflowing (the old 2^16 assumption
    would misjudge this input as safe). Aqk[0,0] must read 2^100."""
    B, S, H, DK = 1, 64, 8, 32
    q = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
    q[0, 0, :, 0] = 2.0**100
    k = torch.ones(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.zeros(B, S, H, dtype=torch.bfloat16)
    gk = torch.zeros(B, S, H, DK, dtype=torch.float32)
    # per-subchunk span of 30: row t gets g = -30 * (t % SCS)
    for t in range(S):
        gk[0, t, :, :] = -30.0 * (t % 16)
    aqk, akk = fla_chunk_intra_token_parallel(q.npu(), k.npu(), gk.npu(), beta.npu())
    torch.npu.synchronize()
    v = aqk[0, 0, 0, 0].item()
    assert abs(v - 2.0**100) < 1e-2 * 2.0**100, f"bf16-amplitude sentinel: Aqk[0,0]={v}, expected 2^100"
    assert torch.isfinite(aqk.float()).all().item(), "Aqk must stay finite"
    assert torch.isfinite(akk.float()).all().item(), "Akk must stay finite"
    # Akk-path amplitude: beta=2^16, k=2^16, span=60 -> log2|beta|+log2|k|
    # + span = 92 < 120 keeps the fast path, and the intermediates stay
    # inside fp32 (2^16 * 2^16 * 2^60 = 2^92).
    q3 = torch.zeros(1, 64, 8, 32, dtype=torch.bfloat16).npu()
    k3 = torch.full((1, 64, 8, 32), 2.0**16, dtype=torch.bfloat16).npu()
    beta3 = torch.full((1, 64, 8), 2.0**16, dtype=torch.bfloat16).npu()
    gk3 = torch.zeros(1, 64, 8, 32, dtype=torch.float32).npu()
    for t in range(64):
        gk3[0, t, :, :] = -60.0 * (t % 16)
    a3, kk3 = fla_chunk_intra_token_parallel(q3, k3, gk3, beta3)
    torch.npu.synchronize()
    assert torch.isfinite(kk3.float()).all().item(), "Akk must stay finite"


def test_stability_grouping():
    """The span must be measured per (b, subchunk, head) group: mixing
    head/token boundaries (the old flat reshape) would split a deep
    within-group span across rows and under-estimate it."""
    B, S, H, DK = 1, 64, 8, 32
    q = torch.ones(B, S, H, DK, dtype=torch.bfloat16)
    k = torch.ones(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.ones(B, S, H, dtype=torch.bfloat16)
    gk = torch.zeros(B, S, H, DK, dtype=torch.float32)
    # subchunk 0: g alternates 0 / 130 -> within-group span 130 >= 120.
    for t in range(16):
        gk[0, t, :, :] = 130.0 if t % 2 else 0.0
    assert _intermediates_risk_overflow(q.npu(), k.npu(), gk.npu(), beta.npu(), 64, 16), "deep within-group span must be detected"
    # deep values only across subchunks: every within-group span is 0,
    # so the fast path is safe even though the global range is large.
    gk2 = torch.zeros(B, S, H, DK, dtype=torch.float32)
    for s in range(4):
        gk2[0, s * 16 : (s + 1) * 16, :, :] = -130.0 * s
    assert not _intermediates_risk_overflow(q.npu(), k.npu(), gk2.npu(), beta.npu(), 64, 16), (
        "across-subchunk ranges must not trip the within-group check"
    )


def test_stability_scs8():
    """The stable fallback must cover every legal SCS: the SCS=8 variant
    of the deep-span review case (q[0] first channel = 32, gates row 0 =
    0 and the rest = -124) reads Aqk[0,0] = 32 through the direct
    pairwise-decay path."""
    B, S, H, DK = 1, 64, 8, 32
    q = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
    q[0, 0, :, 0] = 32
    k = torch.ones(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.zeros(B, S, H, dtype=torch.bfloat16)
    gk = torch.zeros(B, S, H, DK, dtype=torch.float32)
    gk[:, 1:, :, :] = -124
    aqk, akk = fla_chunk_intra_token_parallel(q.npu(), k.npu(), gk.npu(), beta.npu(), 64, 8)
    torch.npu.synchronize()
    v = aqk[0, 0, 0, 0].item()
    assert abs(v - 32.0) < 1e-3, f"scs8 sentinel: Aqk[0,0]={v}, expected 32"


def test_stability_akk_pairwise():
    """Direct pairwise decay keeps the Akk intermediates finite where the
    factorization would overflow: K = 2^70 on the first channel, beta =
    2^-30, gates 0 for the first two tokens and -124 elsewhere. The
    anchor-free kgj = K_0 * 2^0 = 2^70 and beta*K_1 = 2^40 multiply to
    Akk[1,0] = 2^110, while the mid-anchor E+ = 2^124 would push
    beta*k*E+ to 2^164."""
    B, S, H, DK = 1, 64, 8, 32
    q = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
    k = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
    k[:, :, :, 0] = 2.0**70
    beta = torch.full((B, S, H), 2.0**-30, dtype=torch.bfloat16)
    gk = torch.zeros(B, S, H, DK, dtype=torch.float32)
    gk[:, 2:, :, :] = -124
    aqk, akk = fla_chunk_intra_token_parallel(q.npu(), k.npu(), gk.npu(), beta.npu())
    torch.npu.synchronize()
    v = akk[0, 1, 0, 0].item()
    expected = 2.0**110
    assert abs(v - expected) / expected < 1e-2, f"pairwise sentinel: Akk[1,0]={v}, expected 2^110={expected}"
    assert torch.isfinite(akk.float()).all().item(), "Akk must stay finite"
    assert torch.isfinite(aqk.float()).all().item(), "Aqk must stay finite"


if __name__ == "__main__":
    test_l0_bench_repr()
    test_l1_aligned()
    test_l1_deep_gate()
    test_domain_gates()
    test_stability_gate()
    print("Kernel Output Match!")
