"""Layered tests for fla_chunk_inter: a PyTorch golden model, L0 gate and
L1/L2/Boundary coverage, and a bench sentinel. The golden is a PyTorch
chunk-loop model of the operator semantics, with all-randn fp32 inputs.
Verification spans in-domain shapes, scale and value ranges, illegal-input
rejection, and special values (zero/NaN/Inf/extreme magnitudes), with L0/L1
and the input-shape regression gate blocking.
"""

import argparse
import os
import sys

import tilelang
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fla_chunk_inter import fla_chunk_inter, fla_chunk_inter_bwd  # noqa: E402, F401

DEVICE = "npu:0"


# ============================================================================
# Golden (PyTorch chunk-loop model; fp32 + torch.exp2)
# ============================================================================
def fla_chunk_inter_ref(q, k, v, g, h, dv, do, dh, scale=1.0, chunk_size=64):
    """Golden model: q/k/g [B,S,H,DK], v/dv/do [B,S,H,DV], h/dh
    [B,NT,H,DK,DV] -> (dq, dk, dw, dg), all [B,S,H,DK]."""
    B, S, H, DK = q.shape
    C = chunk_size
    assert S % C == 0 and h.shape[1] == S // C, "S must be divisible by chunk_size"
    NT = S // C
    qf, kf, vf, gf = q.float(), k.float(), v.float(), g.float()
    do_f, dv_f, h_f, dh_f = do.float(), dv.float(), h.float(), dh.float()
    dq = torch.empty(B, S, H, DK, dtype=torch.float32)
    dk = torch.empty_like(dq)
    dw = torch.empty_like(dq)
    dg = torch.empty_like(dq)
    for i in range(NT):
        sl = slice(i * C, (i + 1) * C)
        qc, kc, gc = qf[:, sl], kf[:, sl], gf[:, sl]  # [B,C,H,DK]
        vc, doc, dvc = vf[:, sl], do_f[:, sl], dv_f[:, sl]  # [B,C,H,DV]
        hi, dhi = h_f[:, i], dh_f[:, i]  # [B,H,DK,DV]
        gn = gf[:, (i + 1) * C - 1]  # [B,H,DK], the chunk's last row
        dq_raw = torch.einsum("bthv,bhkv->bthk", doc, hi)  # do @ h^T
        dk_raw = torch.einsum("bthv,bhkv->bthk", vc, dhi)  # v @ dh^T
        dw_blk = -torch.einsum("bthv,bhkv->bthk", dvc, hi)  # -(dv @ h^T)
        dq_blk = dq_raw * scale * torch.exp2(gc)  # [B,C,H,DK]
        dk_blk = dk_raw * torch.exp2(gn.unsqueeze(1) - gc)  # gn over chunk rows
        dgk = (hi * dhi).sum(-1) * torch.exp2(gn)  # [B,H,DK]
        pp = dgk + (dk_blk * kc).sum(1)  # sum_t dk*k on gated dk
        dg_blk = qc * dq_blk - kc * dk_blk  # [B,C,H,DK]
        dg_blk[:, -1] += pp  # last-row injection
        dq[:, sl], dk[:, sl], dw[:, sl], dg[:, sl] = dq_blk, dk_blk, dw_blk, dg_blk
    return dq, dk, dw, dg


def _golden_selfcheck():
    """Cross-validate the golden: einsums vs explicit per-(b,h) matmuls
    (bitwise) and the dgk diagonal vs an fp64 product (reassociation-level
    tolerance) -- guards against silent einsum axis-order mistakes."""
    torch.manual_seed(7)
    B, S, H, DK, DV, C = 2, 128, 3, 64, 96, 64
    q, k, v, g, h, dv, do, dh = prepare_input(B, S, H, DK, DV)
    ok = True
    for i in range(S // C):
        doc, vc, dvc = do[:, i * C : (i + 1) * C], v[:, i * C : (i + 1) * C], dv[:, i * C : (i + 1) * C]
        hi, dhi = h[:, i], dh[:, i]
        dq_raw = torch.einsum("bthv,bhkv->bthk", doc.double(), hi.double())
        dk_raw = torch.einsum("bthv,bhkv->bthk", vc.double(), dhi.double())
        dw_blk = -torch.einsum("bthv,bhkv->bthk", dvc.double(), hi.double())
        dgk = (hi.double() * dhi.double()).sum(-1)
        for b in range(B):
            for hh in range(H):
                dq_m = doc[b, :, hh].double() @ hi[b, hh].double().T
                dk_m = vc[b, :, hh].double() @ dhi[b, hh].double().T
                dw_m = -(dvc[b, :, hh].double() @ hi[b, hh].double().T)
                dgk_m = torch.diagonal(hi[b, hh].double() @ dhi[b, hh].double().T)
                for name, e, m in (
                    ("dq_raw", dq_raw[b, :, hh], dq_m),
                    ("dk_raw", dk_raw[b, :, hh], dk_m),
                    ("dw_blk", dw_blk[b, :, hh], dw_m),
                ):
                    if not torch.equal(e, m):
                        ok = False
                        print(f"[GOLDEN-SELFCHECK] {name} einsum != matmul at chunk{i} b{b} h{hh}")
                if not torch.allclose(dgk[b, hh], dgk_m, rtol=1e-9, atol=1e-9):
                    ok = False
                    print(f"[GOLDEN-SELFCHECK] dgk diag mismatch at chunk{i} b{b} h{hh}")
    print(f"[GOLDEN-SELFCHECK] {'PASS' if ok else 'FAIL'} (einsum-vs-matmul bitwise, dgk fp64 reassociation)")
    return ok


# ============================================================================
# Precision standard (mixed tolerance, dual thresholds)
# ============================================================================
def get_precision(dtype):
    """Return (atol, rtol, max_abs_error_limit, required_matched_ratio);
    floats get mixed tolerance, ints exact match."""
    fp_table = {
        "float16": (2**-14, 2**-9, 1e-1, 0.99),
        "bfloat16": (2**-10, 2**-6, 1e0, 0.99),
        "float32": (2**-16, 2**-10, 1e-2, 0.99),
        "hifloat32": (2**-16, 2**-10, 1e-2, 0.99),
        "float8_e4m3": (2**-4, 2**-2, 1e0, 0.99),
        "float8_e5m2": (2**-3, 2**-1, 1e-1, 0.99),
    }
    if dtype in {"int8", "int16", "int32", "int64", "uint8"}:
        return (0.0, 0.0, 0.0, 1.0)
    return fp_table.get(dtype, (2**-14, 2**-9, 1e-1, 0.99))


def check_precision(actual, golden, dtype):
    """Return (passed, matched_ratio, max_abs_error). Floats pass when
    matched_ratio >= required AND max_abs <= limit; ints match exactly.
    Non-finite golden positions are compared structurally (NaN/Inf
    positions must agree) and excluded from the numeric tolerance."""
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    a = actual.detach().cpu()
    g = golden.detach().cpu()
    if atol == 0.0 and rtol == 0.0:  # int: exact match
        mism = (a != g).sum().item()
        total = max(a.numel(), 1)
        return mism == 0, 1.0 - mism / total, (0.0 if mism == 0 else float("inf"))
    a = a.float()
    g = g.float()
    special = ~torch.isfinite(g)  # structural compare at non-finite positions
    if special.any():  # noqa: SIM102
        if not torch.equal(torch.isnan(a[special]), torch.isnan(g[special])) or not torch.equal(
            torch.isinf(a[special]), torch.isinf(g[special])
        ):
            return False, 0.0, float("inf")
    m = torch.isfinite(g)  # actual inf/nan at finite golden positions = mismatch
    if m.sum().item() == 0:
        return True, 1.0, 0.0
    abs_err = (a[m] - g[m]).abs()
    matched_ratio = (abs_err <= (atol + rtol * g[m].abs())).float().mean().item()
    max_abs_error = abs_err.max().item()
    passed = (matched_ratio >= required_ratio) and (max_abs_error <= max_abs_limit)
    return passed, matched_ratio, max_abs_error


# ============================================================================
# Inputs (all randn fp32, CPU-side then one H2D)
# ============================================================================
def prepare_input(B, S, H, DK, DV, chunk_size=64):
    BS = S // chunk_size
    q = torch.randn(B, S, H, DK, dtype=torch.float32)
    k = torch.randn(B, S, H, DK, dtype=torch.float32)
    v = torch.randn(B, S, H, DV, dtype=torch.float32)
    g = torch.randn(B, S, H, DK, dtype=torch.float32)
    h = torch.randn(B, BS, H, DK, DV, dtype=torch.float32)
    dv = torch.randn(B, S, H, DV, dtype=torch.float32)
    do = torch.randn(B, S, H, DV, dtype=torch.float32)
    dh = torch.randn(B, BS, H, DK, DV, dtype=torch.float32)
    return q, k, v, g, h, dv, do, dh


# ============================================================================
# L0 gate tests
# ============================================================================
L0_CASES = [
    # (name, B, S, H, DK, DV, scale)
    ("l0_min", 1, 128, 2, 64, 64, 1.0),
    ("l0_repr", 2, 256, 4, 128, 128, 1.0),
    # Back-pressure race gate: GRID = 128*1*8 = 1024 -> L = 53 laps the
    # NSLOT=4 relay ring many times (l0_min/l0_repr stay at L=3, below the
    # hazardous k >= NSLOT-1 window). Run >= 2 times: the guarded failure
    # mode is a non-deterministic race.
    ("l0_lag", 1, 8192, 8, 128, 128, 1.0),
]


def run_case(B, S, H, DK, DV, tag, level, scale=1.0, transform=None):
    torch.manual_seed(42)
    ins = list(prepare_input(B, S, H, DK, DV))
    if transform is not None:
        ins = list(transform(ins))
    dq_r, dk_r, dw_r, dg_r = fla_chunk_inter_ref(*ins, scale=scale)
    ins_n = [t.to(DEVICE) for t in ins]
    dq, dk, dw, dg = fla_chunk_inter_bwd(*ins_n, scale=scale)
    ok = True
    for name, out, ref in (
        ("dq", dq, dq_r),
        ("dk", dk, dk_r),
        ("dw", dw, dw_r),
        ("dg", dg, dg_r),
    ):
        passed, ratio, mabs = check_precision(out, ref, "float32")
        mk = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
        print(f"{mk} {level}:{tag} {name} shape=({B},{S},{H},{DK},{DV}) scale={scale} matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        ok &= passed
    return ok


def _run_l0_cases():
    ok = True
    for name, B, S, H, DK, DV, scale in L0_CASES:
        try:
            ok &= run_case(B, S, H, DK, DV, name, "l0", scale=scale)
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"[PRECISION_FAIL] l0:{name} shape=({B},{S},{H},{DK},{DV}): {e}")
            ok = False
    return ok


def test_fla_chunk_inter_l0():
    """L0 gate: block-divisible shapes, precision convergence."""
    assert _run_l0_cases(), "L0 tests failed"


def _run_shape_reject_dv_mismatch():
    """h/dh trailing-DV mismatch regression: h and dh are identical but use
    48 instead of DV=64, so a dh == h check cannot catch it. The wrapper must
    raise ValueError before any kernel compilation or NPU access, so the
    inputs stay on CPU."""
    torch.manual_seed(1)
    B, S, H, DK, DV, C = 1, 128, 2, 64, 64, 64
    NT = S // C
    q = torch.randn(B, S, H, DK)
    k = torch.randn(B, S, H, DK)
    v = torch.randn(B, S, H, DV)
    g = torch.randn(B, S, H, DK)
    h_bad = torch.randn(B, NT, H, DK, 48)
    dv = torch.randn(B, S, H, DV)
    do = torch.randn(B, S, H, DV)
    dh_bad = torch.randn(B, NT, H, DK, 48)
    try:
        fla_chunk_inter_bwd(q, k, v, g, h_bad, dv, do, dh_bad)
    except ValueError:
        return True
    except Exception as e:  # noqa: BLE001 - wrong rejection type
        print(f"[SHAPE_REGRESSION_FAIL] l0:shape_dv_mismatch raised {type(e).__name__}, expected ValueError")
        return False
    print("[SHAPE_REGRESSION_FAIL] l0:shape_dv_mismatch silently accepted h/dh with trailing DV=48")
    return False


def test_fla_chunk_inter_shape_rejects_dv_mismatch():
    """Regression: h/dh with a wrong trailing DV must be rejected (ValueError)."""
    assert _run_shape_reject_dv_mismatch(), "h/dh DV-mismatch regression failed"


# ============================================================================
# L1/L2/Boundary coverage (category: CV Fusion -- fp32 gemm_v0 x4 + exp2
# gate / tree reduce / last-row injection; dtype set {float32})
# ============================================================================
# Shape-tail/prime probes land in L2_CASES as rejection cases: S%64==0 and
# DK%32==0 are domain requirements (a trailing partial chunk has no h/dh
# state), so deterministic rejection is the specified boundary behavior.
COVERAGE_CATEGORY = "Fusion"

# (name, B, S, H, DK, DV, scale, tags) -- all in-domain (block-divisible)
L1_CASES = [
    ("l1_edge_min", 1, 64, 1, 64, 64, 1.0, ["D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-SHAPE-EDGE"]),
    ("l1_dk32_nk1", 1, 128, 2, 32, 64, 1.0, ["D-SHAPE-ALIGNED"]),  # DK=32 -> bDK=32, NK=1 degenerate path
    ("l1_dk96_dv96", 2, 192, 3, 96, 96, 1.0, ["D-DTYPE-fp32", "D-SHAPE-ALIGNED"]),  # DK=96 -> NK=3; DV=96 (non-128)
    ("l1_b4_grid32", 4, 128, 4, 64, 64, 1.0, ["D-SHAPE-ALIGNED"]),  # GRID=32 > 20 cores, B>1 striped multi-pass
    # DV=256 > kL0Size=128 -> kL0split>1 with transpose_B=True
    ("l1_dv256_kl0split", 1, 128, 2, 64, 256, 1.0, ["D-SHAPE-ALIGNED"]),
    ("l1_scale", 1, 128, 2, 64, 64, 2.5, ["D-PARAM-scale", "D-SHAPE-ALIGNED"]),
    ("l1_valrange_s", 1, 128, 2, 64, 64, 1.0, ["D-VALRANGE-S"]),
    ("l1_valrange_m", 1, 128, 2, 64, 64, 1.0, ["D-VALRANGE-M"]),
    ("l1_valrange_l", 1, 128, 2, 64, 64, 1.0, ["D-VALRANGE-L"]),
    ("l1_valrange_asym", 1, 128, 2, 64, 64, 1.0, ["D-VALRANGE-ASYM"]),
    # gate-cancellation regressions (review case): dk must be 2^(gn-g) even
    # when |g| ~ 1e7 and |gn-g| ~ 1 -- exercises both the bDK=32 row-sub
    # chain and the bDK=64 transpose path
    ("l1_gate_cancel_bdk32", 1, 64, 1, 32, 64, 1.0, ["D-VALRANGE-ASYM"]),
    ("l1_gate_cancel_bdk64", 1, 64, 1, 128, 128, 1.0, ["D-VALRANGE-ASYM"]),
    # DV-chunked fallback regressions: single-buffer L1 demand overflows the
    # 512KB cap, so produce switches to DV-chunked accumulation (W=128;
    # even 4x128 split, a 3x128+32 tail, and an NK=2 shape with a 16-wide tail)
    ("l1_dv512_chunked", 1, 64, 1, 64, 512, 1.0, ["D-SHAPE-ALIGNED"]),
    ("l1_dv416_chunktail", 1, 64, 1, 64, 416, 1.0, ["D-SHAPE-ALIGNED"]),
    ("l1_dv528_nk2_tail16", 1, 64, 1, 128, 528, 1.0, ["D-SHAPE-ALIGNED"]),
]


# Value-range transforms scale the 7 linear-domain operands and leave g (the
# log2-domain gate input) untouched: scaling g would multiply the 2^g
# exponents and overflow the gate domain for any implementation.
def _linear_operands_scaled(ts, mul, add=0.0):
    q, k, v, g, h, dv, do, dh = ts
    return (q * mul + add, k * mul + add, v * mul + add, g, h * mul + add, dv * mul + add, do * mul + add, dh * mul + add)


_L1_TRANSFORMS = {
    # x2.0 is the L cap: the last-row pp chain (q*dq - k*dk + dgk +
    # sum(dk*k)) cancels toward small outputs while its fp32 intermediates
    # scale ~s^3, so the fixed 1e-2 max_abs cap bounds this blocking probe
    # here; larger factors are covered by the non-blocking bnd_operand_large
    # Boundary case.
    "l1_valrange_s": lambda ts: _linear_operands_scaled(ts, 0.25),
    "l1_valrange_m": lambda ts: _linear_operands_scaled(ts, 1.5),
    "l1_valrange_l": lambda ts: _linear_operands_scaled(ts, 2.0),
    "l1_valrange_asym": lambda ts: _linear_operands_scaled(ts, 0.5, 1.0),
}


# Gate-cancellation regression inputs: q/k/h/dv/do zero, v one, dh identity,
# g = -1e7 on all chunk rows and -1e7-1 on the chunk-last row, so dk_raw = 1
# and the only nonzero output is dk = 2^(gn - g): 0.5 on non-final rows and
# 1.0 on the last row. Large |g| with a tiny |gn - g| is the regime where
# scaling g and gn by ln2 before subtracting loses the difference to
# catastrophic cancellation (review case: dk computed as 0.6065 vs 0.5).
def _gate_cancel_inputs(ts):
    q, k, v, g, h, dv, do, dh = ts
    DK, DV = q.shape[-1], v.shape[-1]
    d = min(DK, DV)
    z = torch.zeros_like(q)
    dh_id = torch.zeros_like(dh)
    dh_id.view(-1, DK, DV)[..., torch.arange(d), torch.arange(d)] = 1.0
    gg = torch.full_like(g, -1e7)
    gg[:, -1, :, :] = -1e7 - 1.0
    return (z, torch.zeros_like(k), torch.ones_like(v), gg, torch.zeros_like(h), torch.zeros_like(dv), torch.zeros_like(do), dh_id)


_GATE_CANCEL_TRANSFORMS = {
    "l1_gate_cancel_bdk32": _gate_cancel_inputs,
    "l1_gate_cancel_bdk64": _gate_cancel_inputs,
}


def _run_l1_cases():
    ok = True
    for name, B, S, H, DK, DV, scale, _tags in L1_CASES:
        transform = _L1_TRANSFORMS.get(name) or _GATE_CANCEL_TRANSFORMS.get(name)
        try:
            ok &= run_case(B, S, H, DK, DV, name, "l1", scale=scale, transform=transform)
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"[PRECISION_FAIL] l1:{name} shape=({B},{S},{H},{DK},{DV}): {e}")
            ok = False
    return ok


def test_fla_chunk_inter_l1():
    """L1 functional: in-domain shapes, scale, value ranges."""
    assert _run_l1_cases(), "L1 tests failed"


# (name, kind, payload, tags) -- illegal inputs; the wrapper must reject
# (tail/prime shapes land here by domain, see the NOTE above)
L2_CASES = [
    ("l2_s_tail1", "shape", (1, 65, 2, 64, 64), ["D-EXC-SHAPE", "D-SHAPE-TAIL-1"]),
    ("l2_s_prime", "shape", (1, 67, 2, 64, 64), ["D-EXC-SHAPE", "D-SHAPE-PRIME"]),
    ("l2_s_tailmid", "shape", (1, 96, 2, 64, 64), ["D-EXC-SHAPE", "D-SHAPE-TAIL-MID"]),
    ("l2_dk_tail1", "shape", (1, 128, 2, 33, 64), ["D-EXC-SHAPE", "D-SHAPE-TAIL-1"]),
    ("l2_dk_prime", "shape", (1, 128, 2, 67, 64), ["D-EXC-SHAPE", "D-SHAPE-PRIME"]),
    ("l2_dk_tailmid", "shape", (1, 128, 2, 48, 64), ["D-EXC-SHAPE", "D-SHAPE-TAIL-MID"]),
    ("l2_dv_small", "shape", (1, 128, 2, 64, 48), ["D-EXC-SHAPE"]),
    ("l2_dv_nonmult", "shape", (1, 128, 2, 64, 72), ["D-EXC-SHAPE"]),
    ("l2_chunk_size", "chunk", 32, ["D-PARAM-chunk_size", "D-EXC-SHAPE"]),
    ("l2_dtype_fp16", "dtype", torch.float16, ["D-EXC-DTYPE"]),
    ("l2_dtype_bf16", "dtype", torch.bfloat16, ["D-EXC-DTYPE"]),
    ("l2_noncontig", "noncontig", None, ["D-EXC-SHAPE"]),
    ("l2_h_mismatch", "h_mismatch", None, ["D-EXC-SHAPE"]),
]


def _make_l2_input(kind, payload):
    """Feed an illegal input; expect a deterministic ValueError."""
    if kind == "shape":
        B, S, H, DK, DV = payload
        ins = [t.to(DEVICE) for t in prepare_input(B, S, H, DK, DV)]
        return fla_chunk_inter_bwd(*ins)
    if kind == "chunk":
        ins = [t.to(DEVICE) for t in prepare_input(1, 64, 2, 64, 64)]
        return fla_chunk_inter_bwd(*ins, chunk_size=payload)
    if kind == "dtype":
        torch.manual_seed(1)
        B, S, H, DK, DV = 1, 64, 2, 64, 64
        q = torch.randn(B, S, H, DK, dtype=torch.float32).to(payload)  # CPU-side dtype injection
        ins = [t.to(DEVICE) for t in prepare_input(B, S, H, DK, DV)]
        return fla_chunk_inter_bwd(q.to(DEVICE), *ins[1:])
    if kind == "noncontig":
        # same-value non-contiguous view
        torch.manual_seed(1)
        ins = list(prepare_input(1, 64, 2, 64, 64))
        q_nc = ins[0].transpose(1, 2).contiguous().transpose(1, 2)
        ins_n = [t.to(DEVICE) for t in ins[1:]]
        return fla_chunk_inter_bwd(q_nc.to(DEVICE), *ins_n)
    if kind == "h_mismatch":
        torch.manual_seed(1)
        B, S, H, DK, DV = 1, 64, 2, 64, 64
        ins = list(prepare_input(B, S, H, DK, DV))
        h_bad = torch.randn(B, S // 64 + 1, H, DK, DV, dtype=torch.float32)  # chunk-dim mismatch
        ins_n = [t.to(DEVICE) for t in ins[:4]] + [h_bad.to(DEVICE)] + [t.to(DEVICE) for t in ins[5:]]
        return fla_chunk_inter_bwd(*ins_n)
    raise ValueError(f"unknown l2 kind {kind}")


def run_fla_chunk_inter_l2_diagnostics():
    """L2 negative-input diagnostics (non-blocking): ValueError is the
    expected deterministic rejection; other exception types and silent
    accepts are flagged separately."""
    for name, kind, payload, _tags in L2_CASES:
        try:
            _make_l2_input(kind, payload)
        except ValueError:
            print(f"[L2_REJECTED] l2:{name}: rejected (ValueError)")
        except Exception as e:  # noqa: BLE001 - unexpected rejection type
            print(f"[L2_UNEXPECTED_EXCEPTION] l2:{name}: raised {type(e).__name__}, expected ValueError")
        else:
            print(f"[L2_NOT_REJECTED] l2:{name}: illegal input silently accepted")


# (name, kind, payload, tags) -- legal special values, compared per the
# fp32 standard; a miss is a non-blocking WARN.
BOUNDARY_CASES = [
    ("bnd_zero", "zero", (1, 64, 1, 64, 64), ["D-SPECIAL-ZERO"]),
    # g ramp over [-200, +1.6] per chunk: 2^g underflow and 2^(gn-g)
    # overflow (inf) -- structural match on both sides
    ("bnd_g_extreme", "g_extreme", (1, 128, 2, 64, 64), ["D-SPECIAL-INF", "D-SPECIAL-DBOUND"]),
    ("bnd_nan_k", "nan_k", (1, 64, 2, 64, 64), ["D-SPECIAL-NAN"]),
    ("bnd_nan_h", "nan_h", (1, 64, 2, 64, 64), ["D-SPECIAL-NAN"]),
    # linear operands x 20000 (~0.1% of elements beyond |65504|): computed
    # to fp32-ULP accuracy (ratio >= 0.9998), but the fixed 1e-2 max_abs cap
    # cannot hold at 1e9-1e12 output magnitudes -- expected non-blocking WARN
    ("bnd_operand_large", "operand_large", (1, 64, 2, 64, 64), ["D-SPECIAL-DBOUND"]),
]


def _run_boundary_case(name, kind, payload):
    B, S, H, DK, DV = payload
    try:
        torch.manual_seed(3)
        ins = list(prepare_input(B, S, H, DK, DV))
        if kind == "zero":
            ins = [torch.zeros_like(t) for t in ins]
        elif kind == "g_extreme":
            pos = (torch.arange(S) % 64).float()
            ramp = -200.0 + 3.2 * pos
            ins[3] = ramp.view(1, S, 1, 1).expand(B, S, H, DK).contiguous()
        elif kind == "nan_k":
            ins[1] = ins[1].clone()
            ins[1].view(-1)[0] = float("nan")  # sparse single-point nan
        elif kind == "nan_h":
            ins[4] = ins[4].clone()
            ins[4].view(-1)[0] = float("nan")  # sparse single-point nan
        elif kind == "operand_large":
            ins = list(_linear_operands_scaled(ins, 20000.0))  # g (log-domain) stays untouched
        else:
            raise ValueError(f"unknown boundary kind {kind}")
        dq_r, dk_r, dw_r, dg_r = fla_chunk_inter_ref(*ins)
        ins_n = [t.to(DEVICE) for t in ins]
        dq, dk, dw, dg = fla_chunk_inter_bwd(*ins_n)
        any_bad = False
        for oname, out, ref in (
            ("dq", dq, dq_r),
            ("dk", dk, dk_r),
            ("dw", dw, dw_r),
            ("dg", dg, dg_r),
        ):
            passed, ratio, mabs = check_precision(out, ref, "float32")
            tag = "PASS" if passed else "WARN"
            if not passed:
                any_bad = True
            print(f"[BOUNDARY_{tag}] boundary:{name} {oname} dtype=float32 matched_ratio={ratio:.6f} max_abs={mabs:.3e}")
        return any_bad
    except Exception as e:  # noqa: BLE001 - boundary failures are non-blocking
        print(f"[BOUNDARY_WARN] boundary:{name} dtype=float32: {e}")
        return True


def run_fla_chunk_inter_boundary_diagnostics():
    """Boundary diagnostics (non-blocking): legal special values under the
    fp32 standard; WARN is not a gate."""
    warns = []
    for name, kind, payload, _tags in BOUNDARY_CASES:
        if _run_boundary_case(name, kind, payload):
            warns.append(name)
    if warns:
        print(f"[BOUNDARY] warnings (non-blocking): {warns}")
    else:
        print("[BOUNDARY] all boundary cases passed")


# Coverage summary (mirrors the per-case tags).
COVERAGE_MANIFEST = {
    "D-DTYPE-fp32": 2,
    "D-SHAPE-ALIGNED": 6,
    "D-SHAPE-EDGE": 1,
    "D-SHAPE-TAIL-1": 2,
    "D-SHAPE-TAIL-MID": 2,
    "D-SHAPE-PRIME": 2,
    "D-VALRANGE-S": 1,
    "D-VALRANGE-M": 1,
    "D-VALRANGE-L": 1,
    "D-VALRANGE-ASYM": 1,
    "D-PARAM-scale": 1,
    "D-PARAM-chunk_size": 1,
    "D-SPECIAL-INF": 1,
    "D-SPECIAL-NAN": 2,
    "D-SPECIAL-ZERO": 1,
    "D-SPECIAL-DBOUND": 2,
    "D-EXC-DTYPE": 2,
    "D-EXC-SHAPE": 11,
}

COVERAGE_NA = {}  # no waived dimensions in the Fusion category


# ============================================================================
# Bench sentinel (device-side kernel timing)
# ============================================================================
def do_bench(fn, warmup=20, rep=10):
    """NPU event timing: mean over rep runs after warmup; device time only."""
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


def bench_inter(B=1, S=8192, H=64, DK=128, DV=128, scale=1.0):
    torch.manual_seed(42)
    ins = prepare_input(B, S, H, DK, DV)
    ins_n = [t.to(DEVICE) for t in ins]

    def fn():
        fla_chunk_inter_bwd(*ins_n, scale=scale)

    ms = do_bench(fn)
    print(
        f"[BENCH] perf_bench shape=({B},{S},{H},{DK},{DV}) scale={scale} "
        f"device time = {ms:.3f} ms ({ms * 1000:.1f} us)  [warmup=20 rep=10 mean]"
    )
    return ms


# ============================================================================
# main: --level dispatch
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="l0", choices=["l0", "l1", "l2", "boundary", "all", "bench"])
    args = parser.parse_args()

    tilelang.disable_cache()  # disable the compile cache so stale artifacts cannot interfere
    torch.manual_seed(0)

    if not _golden_selfcheck():
        print("golden self-check FAILED -- abort")
        sys.exit(1)

    blocking_ok = True  # L0/L1 and the input-shape regression gate are blocking
    if args.level in ("l0", "all"):
        blocking_ok &= _run_l0_cases()
        blocking_ok &= _run_shape_reject_dv_mismatch()
    if args.level in ("l1", "all"):
        blocking_ok &= _run_l1_cases()
    if args.level in ("l2", "all"):
        run_fla_chunk_inter_l2_diagnostics()
    if args.level in ("boundary", "all"):
        run_fla_chunk_inter_boundary_diagnostics()
    if args.level == "bench":
        bench_inter()

    if args.level != "bench":
        if blocking_ok:
            print("Test Passed!")
            sys.exit(0)
        sys.exit(1)


if __name__ == "__main__":
    main()
