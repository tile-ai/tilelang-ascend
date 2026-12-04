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
from fla_chunk_intra_token_parallel import fla_chunk_intra_token_parallel  # noqa: E402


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
    """Factored-decay intermediates must stay finite: large input
    magnitudes times a deep gate span overflow fp32 even though the
    decay itself is representable (review case). q[0] first channel =
    32, gates row 0 = 0 and the rest = -124 -> Q' = 32 * 2^124 = Inf,
    while the true Aqk diagonal reads 32."""
    B, S, H, DK = 1, 64, 8, 32
    q = torch.zeros(B, S, H, DK, dtype=torch.bfloat16)
    q[0, 0, :, 0] = 32
    k = torch.ones(B, S, H, DK, dtype=torch.bfloat16)
    beta = torch.zeros(B, S, H, dtype=torch.bfloat16)
    gk = torch.zeros(B, S, H, DK, dtype=torch.float32)
    gk[:, 1:, :, :] = -124
    with pytest.raises(ValueError):
        fla_chunk_intra_token_parallel(q.npu(), k.npu(), gk.npu(), beta.npu())
    # Akk path intermediate: K'' = beta*k*E+ with beta = k = 2^16 and a
    # gate span of 100 -> |beta|*|k|*2^span = 2^32*2^100 = 2^132 > fp32
    # max, even though |q|*2^span would pass the naive check.
    q2 = torch.zeros(1, 64, 8, 32, dtype=torch.bfloat16).npu()
    k2 = torch.full((1, 64, 8, 32), 2.0**16, dtype=torch.bfloat16).npu()
    beta2 = torch.full((1, 64, 8), 2.0**16, dtype=torch.bfloat16).npu()
    gk2 = torch.zeros(1, 64, 8, 32, dtype=torch.float32).npu()
    gk2[:, 1:, :, :] = -100
    with pytest.raises(ValueError):
        fla_chunk_intra_token_parallel(q2, k2, gk2, beta2)


if __name__ == "__main__":
    test_l0_bench_repr()
    test_l1_aligned()
    test_l1_deep_gate()
    test_domain_gates()
    test_stability_gate()
    print("Kernel Output Match!")
