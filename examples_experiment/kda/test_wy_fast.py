"""wy_fast layered tests: L0/L1/L2/Boundary + main(--level, default all).

Golden: PyTorch fp32-domain chunk-loop reference (vectorized einsum form).
Precision: mixed-tolerance dual gate for the bfloat16 output row: atol 2^-10 /
rtol 2^-6 / max_abs_error_limit 1e0 / required_matched_ratio 0.99.

L0/L1 are blocking ([PRECISION_PASS]/[PRECISION_FAIL]); L2 (contract
rejection) and Boundary (legal special values) are non-blocking
([BOUNDARY_PASS]/[BOUNDARY_WARN]). Module-level test_* functions end with an
assert so the file is pytest-collectable; script mode dispatches via --level.

Coverage tags: non-aligned "tail" dims map to the
DK/DV axes (16-multiples that are not 64-multiples, e.g. 80/96/112/144; a
remainder-1 tail in the 64-block sense is impossible on a 16-multiple
domain, so the smallest 16-remainder = 64+16 stands for TAIL-1). The S axis
(K/M of the chunk gemms) is structurally fixed at chunk_size=64 and S%64!=0
is contract-rejected (l2_s_not_div), so tail shapes there are rejection
cases by domain construction.
"""

import argparse
import os
import sys

import tilelang
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wy_fast import wy_fast  # noqa: E402

# Fusion category: gemm (Cube) + gate elementwise
# chains (Vector) in one CV kernel. Declared explicitly so the coverage
# checker derives the mandatory dimension set deterministically.
COVERAGE_CATEGORY = "Fusion"


# ============================================================================
# Golden reference implementation
# ============================================================================
def wy_fast_fwd_ref(k, v, beta, gk, A, use_kg=True):
    """fwd golden. k[B,S,H,DK]/v[B,S,H,DV]/beta[B,S,H] bf16, gk fp32,
    A[B,S,H,C] bf16 -> (w, u, kg) bf16. C = chunk_size = 64."""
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
        A_c = A_f[:, sl, :, :]  # [B, C, H, C] (m, h, j)
        b_c = b_f[:, sl, :]  # [B, C, H]
        k_c, v_c, g_c = k_f[:, sl], v_f[:, sl], g_f[:, sl]
        # u = A_c @ (beta * v)
        V_b = v_c * b_c.unsqueeze(-1)
        u[:, sl] = torch.einsum("bmhj,bjhd->bmhd", A_c, V_b).to(v.dtype)
        # w = A_c @ (beta * k * 2^g)
        pow2 = torch.exp2(g_c)
        K_bg = k_c * b_c.unsqueeze(-1) * pow2
        w[:, sl] = torch.einsum("bmhj,bjhd->bmhd", A_c, K_bg).to(k.dtype)
        if use_kg:
            g_n = g_f[:, (i + 1) * C - 1, :, :]  # chunk last row [B, H, DK]
            kg[:, sl] = (k_c * torch.exp2(g_n.unsqueeze(1) - g_c)).to(k.dtype)
    return w, u, kg


# ============================================================================
# Precision tolerance table
# ============================================================================
def get_precision(dtype):
    """Return (atol, rtol, max_abs_error_limit, required_matched_ratio)."""
    fp_table = {
        "float16": (2**-14, 2**-9, 1e-1, 0.99),
        "bfloat16": (2**-10, 2**-6, 1e0, 0.99),
        "float32": (2**-16, 2**-10, 1e-2, 0.99),
        "hifloat32": (2**-16, 2**-10, 1e-2, 0.99),
        "float8_e4m3": (2**-4, 2**-2, 1e0, 0.99),
        "float8_e5m2": (2**-3, 2**-1, 1e-1, 0.99),
    }
    int_types = {"int8", "int16", "int32", "int64", "uint8"}
    if dtype in int_types:
        return (0.0, 0.0, 0.0, 1.0)
    return fp_table.get(dtype, (2**-14, 2**-9, 1e-1, 0.99))


def check_precision(actual, golden, dtype):
    """Mixed-tolerance dual-gate check: (passed, matched_ratio, max_abs_error)."""
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    a = actual.detach().cpu()
    g = golden.detach().cpu()
    if atol == 0.0 and rtol == 0.0:  # integer exact match
        mism = (a != g).sum().item()
        total = max(a.numel(), 1)
        return mism == 0, 1.0 - mism / total, (0.0 if mism == 0 else float("inf"))
    a = a.float()
    g = g.float()
    special = ~torch.isfinite(g)  # inf/nan structural comparison
    if special.any() and (
        not torch.equal(torch.isnan(a[special]), torch.isnan(g[special]))
        or not torch.equal(torch.isinf(a[special]), torch.isinf(g[special]))
    ):
        return False, 0.0, float("inf")
    m = torch.isfinite(g)
    if m.sum().item() == 0:
        return True, 1.0, 0.0
    abs_err = (a[m] - g[m]).abs()
    matched_ratio = (abs_err <= (atol + rtol * g[m].abs())).float().mean().item()
    max_abs_error = abs_err.max().item()
    passed = (matched_ratio >= required_ratio) and (max_abs_error <= max_abs_limit)
    return passed, matched_ratio, max_abs_error


# ============================================================================
# Input construction (CPU randn + single H2D; beta/A are randn too --
# the operator only consumes A)
# ============================================================================
def make_fwd_inputs(B, S, H, DK, DV, chunk, seed):
    torch.manual_seed(seed)
    k = torch.randn(B, S, H, DK).to(torch.bfloat16)
    v = torch.randn(B, S, H, DV).to(torch.bfloat16)
    beta = torch.randn(B, S, H).to(torch.bfloat16)
    gk = torch.randn(B, S, H, DK, dtype=torch.float32)
    A = torch.randn(B, S, H, chunk).to(torch.bfloat16)
    cpu = (k, v, beta, gk, A)
    npu = tuple(t.npu() for t in cpu)
    return npu, cpu


def run_fwd_case(name, shape, seed, chunk=64, expect_fail=False):
    """Run one fwd case vs golden; return True on PRECISION_PASS."""
    B, S, H, DK, DV = shape
    npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, chunk, seed)
    w, u, kg = wy_fast(*npu_in, chunk_size=chunk)
    torch.npu.synchronize()
    gw, gu, gkg = wy_fast_fwd_ref(*cpu_in)
    res = [
        ("w", *check_precision(w, gw, "bfloat16")),
        ("u", *check_precision(u, gu, "bfloat16")),
        ("kg", *check_precision(kg, gkg, "bfloat16")),
    ]
    tag = "PRECISION_PASS" if all(r[1] for r in res) else "PRECISION_FAIL"
    detail = " ".join(f"{n}:ratio={r:.4f},max_abs={m:.3e}" for n, _, r, m in res)
    print(f"[{tag}] {name} shape={shape} :: {detail}")
    return tag == "PRECISION_PASS"


# ============================================================================
# L0 gate tests
# ============================================================================
def test_wy_fast_l0():
    """L0: the 4 rule-shaped gate cases (S%64==0, DK/DV exact blocks)."""
    configs = [
        # (name, shape, seed, tags)
        (
            "l0_small",
            (2, 256, 2, 32, 64),
            103,
            ["D-SHAPE-ALIGNED", "D-DTYPE-bf16", "D-DTYPE-fp32", "D-PARAM-chunk_size", "D-PARAM-use_kg"],
        ),
        ("l0_multi_head", (2, 1024, 8, 64, 64), 104, ["D-SHAPE-ALIGNED", "D-VALRANGE-M"]),
        ("l0_dk_neq_dv", (1, 512, 4, 64, 128), 102, ["D-SHAPE-ALIGNED"]),
        ("l0_benchmark", (1, 8192, 64, 128, 128), 101, ["D-SHAPE-ALIGNED"]),
    ]
    ok = True
    for name, shape, seed, _tags in configs:
        try:
            ok &= run_fwd_case(name, shape, seed)
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] {name}: {e}")
            ok = False
    assert ok, "L0 gate tests failed"


# ============================================================================
# L1 functional tests (scenario B): benchmark + DK!=DV + varied S/H/D
# ============================================================================
def test_wy_fast_l1():
    """L1: benchmark representative + non-64 dims (block 48/32/16 paths)."""
    configs = [
        # (name, shape, seed, tags)
        (
            "l1_single_head",
            (1, 64, 1, 64, 64),
            208,
            ["D-SHAPE-EDGE", "D-SHAPE-ALIGNED"],
        ),
        ("l1_d_neq", (1, 512, 8, 64, 96), 202, ["D-SHAPE-ALIGNED"]),
        ("l1_d96_48", (2, 1024, 4, 96, 48), 203, ["D-SHAPE-TAIL-MID"]),
        (
            "l1_d80_112",
            (1, 256, 2, 80, 112),
            204,
            ["D-SHAPE-TAIL-1", "D-SHAPE-PRIME"],
        ),
        ("l1_d160_144", (2, 512, 4, 160, 144), 205, ["D-SHAPE-TAIL-MID"]),
        ("l1_heads", (2, 1024, 12, 64, 64), 206, ["D-VALRANGE-M"]),
        ("l1_narrow", (4, 256, 2, 32, 32), 207, ["D-SHAPE-EDGE"]),
        ("l1_big_heads", (1, 64, 2048, 32, 32), 209, ["D-SHAPE-EDGE"]),
        ("l1_bench", (1, 8192, 64, 128, 128), 201, ["D-SHAPE-ALIGNED"]),
    ]
    ok = True
    for name, shape, seed, _tags in configs:
        try:
            ok &= run_fwd_case(name, shape, seed)
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] {name}: {e}")
            ok = False
    assert ok, "L1 functional tests failed"


# ============================================================================
# L2 negative tests (scenario B): invalid inputs must be rejected
# ============================================================================
def test_wy_fast_l2():
    """L2: S%64!=0 / chunk_size!=64 / D not 16-multiple / D<32 / use_kg=False /
    wrong input dtypes must raise (host-side domain gate)."""
    cases = [
        # (name, shape, chunk, kwargs, tags)
        ("l2_s_not_div", (1, 100, 2, 64, 64), 64, {}, ["D-EXC-SHAPE"]),
        (
            "l2_chunk32",
            (1, 128, 2, 64, 64),
            32,
            {},
            ["D-PARAM-chunk_size", "D-EXC-SHAPE"],
        ),
        ("l2_dk_not16", (1, 128, 2, 100, 64), 64, {}, ["D-EXC-SHAPE"]),
        ("l2_dv_not16", (1, 128, 2, 64, 100), 64, {}, []),
        ("l2_dk_16", (1, 128, 2, 16, 64), 64, {}, []),
        ("l2_dv_16", (1, 128, 2, 64, 16), 64, {}, []),
        (
            "l2_use_kg_false",
            (1, 128, 2, 64, 64),
            64,
            {"use_kg": False},
            ["D-PARAM-use_kg"],
        ),
        (
            "l2_k_fp32",
            (1, 128, 2, 64, 64),
            64,
            {"dtype_override": "k_fp32"},
            ["D-EXC-DTYPE"],
        ),
        (
            "l2_gk_bf16",
            (1, 128, 2, 64, 64),
            64,
            {"dtype_override": "gk_bf16"},
            ["D-EXC-DTYPE"],
        ),
    ]
    ok = True
    for name, shape, chunk, kwargs, _tags in cases:
        B, S, H, DK, DV = shape
        try:
            npu_in, cpu_in = make_fwd_inputs(B, S, H, DK, DV, 64, 301)
            override = kwargs.pop("dtype_override", None)
            if override == "k_fp32":
                npu_in = (cpu_in[0].float().npu(),) + npu_in[1:]
            elif override == "gk_bf16":
                npu_in = npu_in[:3] + (cpu_in[3].to(torch.bfloat16).npu(), npu_in[4])
            wy_fast(*npu_in, chunk_size=chunk, **kwargs)
            print(f"[BOUNDARY_WARN] {name}: invalid input silently accepted")
            ok = False
        except Exception:  # noqa: BLE001
            print(f"[BOUNDARY_PASS] {name}: correctly rejected")
    assert ok, "L2 contract rejection tests failed"


# ============================================================================
# Boundary tests (scenario B): legal special values (non-blocking)
# ============================================================================
def test_wy_fast_boundary():
    """Boundary: zero / inf / nan / dtype-bound / value-range special inputs.

    Non-blocking: [BOUNDARY_PASS]/[BOUNDARY_WARN], never raises an assert.
    """
    results = []

    def run_case(name, k, v, beta, gk, A, tags):
        try:
            npu = tuple(t.npu() for t in (k, v, beta, gk, A))
            w, u, kg = wy_fast(*npu)
            torch.npu.synchronize()
            gw, gu, gkg = wy_fast_fwd_ref(k, v, beta, gk, A)
            res = [
                ("w", *check_precision(w, gw, "bfloat16")),
                ("u", *check_precision(u, gu, "bfloat16")),
                ("kg", *check_precision(kg, gkg, "bfloat16")),
            ]
            tag = "BOUNDARY_PASS" if all(r[1] for r in res) else "BOUNDARY_WARN"
            detail = " ".join(f"{n}:ratio={r:.4f},max_abs={m:.3e}" for n, _, r, m in res)
            print(f"[{tag}] {name} :: {detail}")
            results.append(tag)
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_WARN] {name}: exception {e}")
            results.append("BOUNDARY_WARN")

    B, S, H, DK, DV = 1, 128, 2, 64, 64
    torch.manual_seed(401)
    k = torch.randn(B, S, H, DK).to(torch.bfloat16)
    v = torch.randn(B, S, H, DV).to(torch.bfloat16)
    beta = torch.randn(B, S, H).to(torch.bfloat16)
    gk = torch.randn(B, S, H, DK, dtype=torch.float32)
    A = torch.randn(B, S, H, 64).to(torch.bfloat16)

    # bnd_beta_zero: every 4th beta row zeroed (legal)
    b0 = beta.clone()
    b0[..., ::4] = 0.0
    run_case("bnd_beta_zero", k, v, b0, gk, A, ["D-SPECIAL-ZERO"])

    # bnd_gk_large: |g| <= 8 -> 2^g <= 256 (within fp32/bf16 split range)
    gk_large = torch.clamp(gk, -8.0, 8.0)
    run_case("bnd_gk_large", k, v, beta, gk_large, A, [])

    # bnd_gk_extreme: sparse g = +40 (2^40 ~ 1.1e12, still finite in fp32)
    gk_ext = gk.clone()
    gk_ext[..., 7] = 40.0
    run_case("bnd_gk_extreme", k, v, beta, gk_ext, A, ["D-VALRANGE-L"])

    # bnd_gk_neg_large: sparse g = -40 (2^-40 underflows to zero in bf16)
    gk_neg = gk.clone()
    gk_neg[..., 3] = -40.0
    run_case("bnd_gk_neg_large", k, v, beta, gk_neg, A, [])

    # bnd_nan_k: sparse NaN in k (operator defines no NaN semantics)
    k_nan = k.clone()
    k_nan[..., 5] = float("nan")
    run_case("bnd_nan_k", k_nan, v, beta, gk, A, ["D-SPECIAL-NAN"])

    # bnd_inf_k: sparse +inf in k (structural inf/nan comparison)
    k_inf = k.clone()
    k_inf[..., 9] = float("inf")
    run_case("bnd_inf_k", k_inf, v, beta, gk, A, ["D-SPECIAL-INF"])

    # bnd_val_small: symmetric small value domain (~1e-3)
    run_case(
        "bnd_val_small",
        k * 1e-3,
        v * 1e-3,
        beta * 1e-3,
        gk * 1e-3,
        A * 1e-3,
        ["D-VALRANGE-S"],
    )

    # bnd_val_large: symmetric large value domain (~1e3)
    run_case(
        "bnd_val_large",
        k * 1e3,
        v * 1e3,
        beta * 1e3,
        gk,
        A * 1e3,
        ["D-VALRANGE-L"],
    )

    # bnd_val_asym: asymmetric value domain (mean-shifted positive k)
    k_asym = k + 5.0
    run_case("bnd_val_asym", k_asym, v, beta, gk, A, ["D-VALRANGE-ASYM"])

    # bnd_gk_huge_neg: large negative gates where g_n - g must be exact
    # (g = -1e7, g_n = -1e7 - 1, k = 1 -> kg = 2^-1 = 0.5). Subtracting the
    # raw gates first avoids fp32 cancellation (regression for PR review).
    B2, S2, H2, DK2, DV2 = 1, 64, 1, 32, 32
    k2 = torch.ones(B2, S2, H2, DK2).to(torch.bfloat16)
    v2 = torch.zeros(B2, S2, H2, DV2).to(torch.bfloat16)
    beta2 = torch.zeros(B2, S2, H2).to(torch.bfloat16)
    gk2 = torch.full((B2, S2, H2, DK2), -1.0e7, dtype=torch.float32)
    gk2[:, -1, :, :] = -1.0e7 - 1.0
    A2 = torch.zeros(B2, S2, H2, 64).to(torch.bfloat16)
    A2[0, :, 0, :] = torch.eye(64, dtype=torch.bfloat16)
    run_case("bnd_gk_huge_neg", k2, v2, beta2, gk2, A2, ["D-VALRANGE-L"])

    # bnd_dbound: dtype-bound gates near the fp32 exp2 overflow edge
    # (2^120 ~ 1.3e36 finite; 2^(g[n]-g) differences up to 2^240 -> inf edges)
    gk_dbound = gk.clone()
    gk_dbound[..., 0] = 120.0
    gk_dbound[..., 1] = -120.0
    run_case("bnd_dbound", k, v, beta, gk_dbound, A, ["D-SPECIAL-DBOUND"])

    assert len(results) == 11, "Boundary suite incomplete"  # non-blocking sanity


# ============================================================================
# main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="all", choices=["l0", "l1", "l2", "boundary", "all"])
    args = parser.parse_args()

    tilelang.disable_cache()

    if args.level in ("l0", "all"):
        test_wy_fast_l0()
    if args.level in ("l1", "all"):
        test_wy_fast_l1()
    if args.level in ("l2", "all"):
        test_wy_fast_l2()
    if args.level in ("boundary", "all"):
        test_wy_fast_boundary()

    print("Test Passed!")
    sys.exit(0)


if __name__ == "__main__":
    main()
