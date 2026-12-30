"""FP32 state-increment (ws_delta) precision suite for FlashKDA.

Complements test_flash_kda.py (6 L0 cases) with:
  * 12 official-style cases (g sweep {-8,-4,0,+8,+randn,-randn} x bias sweep {zero,rand},
    B=1 T=8192 H=4 D=128) + varlen, vs the chunked golden (torch_ref_npu)
  * long sequence / multi-chunk recurrence (T=4096, H=1 -> 256 chunks)
  * non-zero initial state (randn / scaled h0)
  * state cancellation: gate = 0 and h0/v constructed so that h0 + delta ~ 0 while
    |delta| = |h0|; reports the error of each stage (G7 fp32 increment, fp32 transfer + add,
    bf16 output cast, full kernel vs golden) with max-abs / relative errors and the norms
  * dual-AIV split: final_state rows [0,64) (V0) and [64,128) (V1) checked separately
  * fp64 sequential golden (per-token gated delta rule, no chunking, no bf16 rounding)

Run: python test_fp32_state.py            (all)
     python test_fp32_state.py cancel     (subset by name)
     pytest test_fp32_state.py
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flash_kda as fk  # noqa: E402
from torch_ref_npu import torch_ref  # noqa: E402

THRESH = 5e-3  # unchanged from test_flash_kda.py


def rms(x):
    return x.detach().float().cpu().flatten().square().mean().sqrt().item()


def err_ratio(x, y):
    x = x.detach().float().cpu()
    y = y.detach().float().cpu()
    return (x - y).flatten().square().mean().sqrt().item() / (rms(y) + 1e-8)


def max_rel(x, y, eps=1e-3):
    x = x.detach().float().cpu()
    y = y.detach().float().cpu()
    return ((x - y).abs() / (y.abs() + eps)).max().item()


def fp64_sequential(q, k, v, g, beta, scale, A_log, dt_bias, lower_bound, h0):
    """Per-token gated delta rule in float64 on CPU (no chunking, no bf16 intermediates).

    S[v, k]; per token: S *= exp(g_t)[k]; r = sigmoid(beta_t) * (v_t - k_t @ S^T); S += outer(r, k_t);
    out_t = scale * q_t @ S^T (write-then-read, as the chunked golden). Returns (out, S) float64.
    """
    q, k, v, g, beta = (t.double().cpu() for t in (q, k, v, g, beta))
    A_log, dt_bias, h0 = A_log.double().cpu(), dt_bias.double().cpu(), h0.double().cpu()
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    out = torch.zeros(T, H, D, dtype=torch.float64)
    S = h0[0].clone()  # [H, D(v), D(k)]
    for t in range(T):
        for h in range(H):
            gate = lower_bound * torch.sigmoid(torch.exp(A_log[h]) * (g[0, t, h].double() + dt_bias[h]))
            decay = torch.exp(gate)
            S[h] = S[h] * decay[None, :]
            pred = k[0, t, h] @ S[h].T
            r = torch.sigmoid(beta[0, t, h].double()) * (v[0, t, h] - pred)
            S[h] = S[h] + r[:, None] * k[0, t, h][None, :]
            out[t, h] = scale * (q[0, t, h] @ S[h].T)
    return out.unsqueeze(0), S.unsqueeze(0)


def run_kernel(case, device):
    args = [t.to(device) if torch.is_tensor(t) else t for t in (case["q"], case["k"], case["v"], case["g"], case["beta"])]
    out_k, fs_k = fk.flash_kda_fwd(
        args[0],
        args[1],
        args[2],
        args[3],
        args[4],
        case["scale"],
        case["A_log"].to(device),
        case["dt_bias"].to(device),
        case["lb"],
        initial_state=case["h0"].to(device) if case["h0"] is not None else None,
        final_state=None,
        cu_seqlens=case["cu"],
    )
    torch.npu.synchronize()
    return out_k, fs_k


def run_golden(case, device):
    args = [t.to(device) if torch.is_tensor(t) else t for t in (case["q"], case["k"], case["v"], case["g"], case["beta"])]
    out_g = torch.empty_like(args[0])
    fs_g = (
        torch.zeros_like(case["h0"]).to(device)
        if case["h0"] is not None
        else torch.zeros(1, case["q"].shape[2], case["q"].shape[3], case["q"].shape[3], dtype=torch.bfloat16, device=device)
    )
    torch_ref(
        *args,
        case["scale"],
        out_g,
        case["A_log"].to(device),
        case["dt_bias"].to(device),
        case["lb"],
        initial_state=case["h0"].to(device) if case["h0"] is not None else None,
        final_state=fs_g,
        cu_seqlens=case["cu"].to(device) if case["cu"] is not None else None,
    )
    torch.npu.synchronize()
    return out_g, fs_g


def check(name, case, device, golden="chunked", expect=None):
    out_k, fs_k = run_kernel(case, device)
    if golden == "chunked":
        out_g, fs_g = run_golden(case, device)
    else:
        out_g, fs_g = fp64_sequential(
            case["q"],
            case["k"],
            case["v"],
            case["g"],
            case["beta"],
            case["scale"],
            case["A_log"],
            case["dt_bias"],
            case["lb"],
            case["h0"]
            if case["h0"] is not None
            else torch.zeros(1, case["q"].shape[2], case["q"].shape[3], case["q"].shape[3], dtype=torch.bfloat16),
        )
        out_g, fs_g = out_g.float(), fs_g.float()
    r_o = err_ratio(out_k, out_g)
    r_h = err_ratio(fs_k, fs_g)
    # dual-AIV split: V0 owns final_state rows [0,64), V1 owns [64,128)
    r_v0 = err_ratio(fs_k[..., :64, :], fs_g[..., :64, :])
    r_v1 = err_ratio(fs_k[..., 64:, :], fs_g[..., 64:, :])
    ok = r_o < THRESH and r_h < THRESH
    line = f"[{name}] out={r_o:.4e}  final_state={r_h:.4e}  (V0 half={r_v0:.4e}, V1 half={r_v1:.4e})  vs {golden}"
    if expect is not None:
        line += f"  |fs|/|delta-scale|={expect:.3e}"
    line += "   " + ("[PASS]" if ok else "[FAIL]")
    print(line)
    return ok, (r_o, r_h, r_v0, r_v1)


def base_case(T, H, D=128, seed=0, h0=None, seqlens=None, g_mode="randn", bias_mode="rand"):
    torch.manual_seed(seed)
    if seqlens is None:
        T_total, cu = T, None
    else:
        T_total, cu = sum(seqlens), torch.tensor([0] + list(torch.cumsum(torch.tensor(seqlens), 0).tolist()), dtype=torch.int32)
    q = torch.nn.functional.normalize(torch.randn(1, T_total, H, D), p=2, dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, T_total, H, D), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn(1, T_total, H, D, dtype=torch.bfloat16)
    if g_mode == "randn":
        g = torch.randn(1, T_total, H, D, dtype=torch.bfloat16)
    elif g_mode == "+randn":
        g = torch.randn(1, T_total, H, D, dtype=torch.bfloat16).abs()
    elif g_mode == "-randn":
        g = -torch.randn(1, T_total, H, D, dtype=torch.bfloat16).abs()
    else:
        g = torch.full((1, T_total, H, D), float(g_mode), dtype=torch.bfloat16)
    beta = torch.randn(1, T_total, H, dtype=torch.bfloat16)
    if bias_mode == "rand":
        A_log = torch.rand(H, dtype=torch.float32)
        dt_bias = torch.rand(H, D, dtype=torch.float32)
    else:
        A_log = torch.zeros(H, dtype=torch.float32)
        dt_bias = torch.zeros(H, D, dtype=torch.float32)
    n_seq = 1 if seqlens is None else len(seqlens)
    if h0 is None:
        h0_t = None
    elif h0 == "randn":
        h0_t = torch.randn(n_seq, H, D, D).to(torch.bfloat16)
    else:
        h0_t = h0
    return dict(q=q, k=k, v=v, g=g, beta=beta, scale=1.0 / math.sqrt(D), A_log=A_log, dt_bias=dt_bias, lb=-5.0, h0=h0_t, cu=cu)


def cancellation_case(seed=3):
    """Single chunk (T=16) with gate == 0 exactly (g = -inf): exp(g_total) == 1 in kernel and golden.

    With U0 arbitrary, set h0 = -U0^T k_res and v = k_dec h0^T + sigmoid(beta)^-1 * INV^-1 U0
    (same l2 normalization and bf16 casts as the golden), so that the increment
    delta = U^T k_res with U = INV @ (sigmoid(beta) * (v - k_dec h0^T)) equals U0^T k_res = -h0 and
    S_final = h0 + delta ~= 0. The inputs are bf16, so a residual of ~1e-3 |h0| remains (v is
    rounded to bf16): here |S_final| / |h0| ~= 3e-3, i.e. any absolute error is amplified by
    |delta| / |S_final| ~= 340 when expressed relative to the final state.
    """
    case = base_case(16, 1, seed=seed, g_mode="-inf", bias_mode="zero")
    k = case["k"][0, :, 0, :].float()
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)  # golden's l2_normalize
    beta_s = torch.sigmoid(case["beta"][0, :, 0].float())
    k_dec = k.to(torch.bfloat16).float()  # decay == 1 exactly
    k_inv, k_res = k_dec, k_dec
    L = torch.tril(k_dec @ k_inv.T, diagonal=-1) * beta_s[:, None]
    INV = torch.zeros(16, 16)
    INV[torch.arange(16), torch.arange(16)] = 1.0
    for i in range(1, 16):
        INV[i, :i] = -(L[i, :i] @ INV[:i, :i])
    torch.manual_seed(seed + 100)
    U0 = torch.randn(16, 128) * 0.5
    h0 = (-(U0.T @ k_res)).to(torch.bfloat16)  # [D_v, D_k]
    v_pred = k_dec @ h0.float().T  # [16, D_v]
    rhs = torch.linalg.solve_triangular(INV, U0, upper=False)  # INV^-1 U0
    v = (v_pred + rhs / beta_s[:, None]).to(torch.bfloat16)
    case["v"] = v.unsqueeze(0).unsqueeze(2)  # [1, 16, 1, D]
    case["h0"] = h0.unsqueeze(0).unsqueeze(0)  # [1, 1, D, D]
    return case


OFFICIAL_12_KW = [
    (f"g{gm}_bias{bm}", dict(g_mode=gm, bias_mode=bm)) for gm in (-8, -4, 0, 8, "+randn", "-randn") for bm in ("zero", "rand")
]
OFFICIAL_12 = [pytest.param(name, kw, id=name) for name, kw in OFFICIAL_12_KW]


@pytest.mark.parametrize("name,kw", OFFICIAL_12)
def test_official_12(name, kw):
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    case = base_case(8192, 4, seed=[n for n, _ in OFFICIAL_12_KW].index(name) + 1, h0="randn", **kw)
    ok, _ = check(f"official_{name}_T8192_H4", case, device)
    assert ok


def test_varlen_long():
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    case = base_case(0, 3, seed=5, h0="randn", seqlens=[1024, 2047, 4096])
    ok, _ = check("varlen_[1024,2047,4096]_H3_nonzero_h0", case, device)
    assert ok


def test_long_multichunk():
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    ok = True
    case = base_case(4096, 1, seed=7, h0="randn")
    ok &= check("long_T4096_H1_256chunks_randn_h0", case, device)[0]
    case = base_case(4096, 1, seed=7, h0=torch.randn(1, 1, 128, 128).to(torch.bfloat16) * 4.0)
    ok &= check("long_T4096_H1_256chunks_h0x4", case, device)[0]
    assert ok


def test_fp64_sequential():
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    case = base_case(1024, 2, seed=11, h0="randn")
    ok, _ = check("fp64seq_T1024_H2_randn_h0", case, device, golden="fp64")
    assert ok


def run_kernel_ws(case, device, ws_delta_dtype=torch.float32):
    """Run the kernel with workspace capture: returns (out, final_state, ws_delta fp32, U bf16, k_res bf16)."""
    q, k, v, g, beta = (t.to(device) for t in (case["q"], case["k"], case["v"], case["g"], case["beta"]))
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    BT = 16
    h0 = case["h0"].to(device)
    out = torch.zeros(T, H, D, dtype=torch.bfloat16, device=device)
    fs = torch.zeros(1, H, D, D, dtype=torch.bfloat16, device=device)
    ws = {
        n: torch.full(shp, float("nan"), dtype=dt, device=device)
        for n, shp, dt in (
            ("ws_ops", (1, H, 4, BT, D), torch.bfloat16),
            ("ws_S", (1, H, D, D), torch.bfloat16),
            ("ws_lm", (1, H, 2, BT, BT), torch.float32),
            ("ws_mqk", (1, H, BT, BT), torch.bfloat16),
            ("ws_inv", (1, H, BT, BT), torch.bfloat16),
            ("ws_rhs", (1, H, BT, D), torch.bfloat16),
            ("ws_u", (1, H, BT, D), torch.bfloat16),
            ("ws_vp", (1, H, BT, D), torch.float32),
            ("ws_out", (1, H, BT, D), torch.float32),
            ("ws_delta", (1, H, D, D), ws_delta_dtype),
        )
    }
    ker = fk.flash_kda_kernel(1, H, T, (T + BT - 1) // BT, D=D, BT=BT, scale=case["scale"], lower_bound=case["lb"])
    ker(
        h0,
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        g.squeeze(0),
        beta.squeeze(0),
        case["A_log"].to(device),
        case["dt_bias"].to(device),
        torch.tensor([0, T], dtype=torch.int32, device=device),
        out,
        fs,
        ws["ws_ops"],
        ws["ws_S"],
        ws["ws_lm"],
        ws["ws_mqk"],
        ws["ws_inv"],
        ws["ws_rhs"],
        ws["ws_u"],
        ws["ws_vp"],
        ws["ws_out"],
        ws["ws_delta"],
    )
    torch.npu.synchronize()
    return out, fs, ws


def test_cancellation():
    """State cancellation: h0 * exp(g_total) + delta ~= 0 (constructed, gate ~= 0, T = 16).

    Reports, with max abs error, relative error and the matrix norms involved:
      (1) G7 fp32 output with the kernel's own GEMM operands: ws_delta vs fp64(U^T k_res)
      (2) transfer GM fp32 -> UB fp32 -> fp32 add: final_state vs bf16(h0 * exp(g_total) + ws_delta)
          (identical => thetransfer and the add add nothing beyond the output cast)
      (3) fp32 state update rounding: fp32(h0 + delta) vs fp64
      (4) bf16 output cast: bf16(S) vs S
      (5) full kernel vs chunked golden
    Relative errors are also given w.r.t. |delta|, because |S_final| ~= 2^-9 |h0| amplifies any
    absolute error by |delta| / |S_final|.
    """
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    case = cancellation_case()
    out_k, fs_k, ws = run_kernel_ws(case, device)
    h0 = case["h0"].double().cpu()[0, 0]
    U = ws["ws_u"][0, 0].double().cpu()
    k_res = ws["ws_ops"][0, 0, 3].double().cpu()
    wsd = ws["ws_delta"][0, 0].double().cpu()
    fs_k = fs_k.double().cpu()[0, 0]
    # gate ~= 0: exp(g_total) rounds to 1.0 in both the kernel and the golden
    d64 = (k_res.T @ U).T  # fp64 GEMM of the kernel's own operands
    s64 = h0 + d64
    s32 = (h0.float() + wsd.float()).double()  # fp32 add, as the kernel does

    def bf(x):
        return x.float().to(torch.bfloat16).double()

    n_h0, n_d, n_s = h0.norm().item(), d64.norm().item(), s64.norm().item()
    amp = n_d / n_s

    def line(tag, a, b):
        e = a - b
        return f"{tag:58s} max_abs={e.abs().max().item():.3e}  rel={e.norm().item() / b.norm().item():.3e}"

    print(f"[cancellation] |h0|={n_h0:.3e} |delta|={n_d:.3e} |S_final|={n_s:.3e}  |delta|/|S_final|={amp:.1f}")
    print(line("(1) GM increment vs fp64 GEMM of the same operands", wsd, d64))
    print(line("(2) final_state vs bf16(h0*exp(g_total) + GM increment)", fs_k, bf(s32)))
    print(line("(3) fp32 state update vs fp64", s32, s64))
    print(line("(4) bf16 output cast: bf16(S) vs fp32 S", bf(s32), s32))
    print(line("(5) kernel final_state vs chunked golden", fs_k, run_golden(case, device)[1].double().cpu()[0, 0]))
    e1 = (wsd - d64).norm().item() / d64.norm().item()
    e2 = (fs_k - bf(s32)).abs().max().item()
    e5 = (fs_k - run_golden(case, device)[1].double().cpu()[0, 0]).norm().item() / n_s
    assert e1 < 1e-6, "GM increment is not the fp32 GEMM of the operands"
    assert e2 == 0.0, "state update differs from bf16(h0 + GM increment)"
    assert e5 < 5e-3, "kernel vs golden final_state in the cancellation case"


def test_cancellation_bf16_contrast():
    """Informational (no assertion): the reviewed-commit kernel (bf16 ws_delta, approximate
    rsqrt/reciprocal, no mte3->v / fix->mte2 events) on the same cancellation inputs."""
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp32_path", "tools"))
    try:
        import flash_kda_bf16_head as bf16mod
    except ImportError:
        pytest.skip("fp32_path/tools/flash_kda_bf16_head.py (reviewed-commit copy) not available")
    case = cancellation_case()
    out_g, fs_g = run_golden(case, device)
    globals()["fk"], saved = bf16mod, fk
    try:
        out_k, fs_k = run_kernel(case, device)
    finally:
        globals()["fk"] = saved
    print(
        f"[cancellation] reviewed-commit kernel vs golden: out err = {err_ratio(out_k, out_g):.3e}, final_state err = {err_ratio(fs_k, fs_g):.3e}"
    )


ALL = [test_varlen_long, test_long_multichunk, test_fp64_sequential, test_cancellation, test_cancellation_bf16_contrast]


def _run_all(device, which):
    results = []

    def rec(name, fn):
        try:
            fn()
            results.append((name, True))
        except AssertionError:
            results.append((name, False))

    if not which or "official" in which:
        for name, kw in OFFICIAL_12_KW:
            rec(f"official_{name}", lambda n=name, k=kw: test_official_12(n, k))
    for fn in ALL:
        if which and not any(w in fn.__name__ for w in which):
            continue
        rec(fn.__name__, fn)
    return results


if __name__ == "__main__":
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    print(f"device: {device}")
    results = _run_all(device, sys.argv[1:])
    for name, ok in results:
        print(f"[{name}] {'PASS' if ok else 'FAIL'}")
    all_ok = all(ok for _, ok in results)
    print("\nTest Passed!" if all_ok else "\nTEST FAILED")
    sys.exit(0 if all_ok else 1)
