"""Stage-by-stage error attribution on a single chunk (T=16): kernel vs chunked golden vs fp64.

For every intermediate the kernel leaves in GM, report
  (a) kernel vs the chunked golden's intermediate   -- difference of the two full pipelines
  (b) kernel vs the same stage recomputed on the host from the KERNEL's own upstream outputs
      -- the stage's own implementation error (GEMM / intrinsic / cast), independent of upstream
  (c) golden intermediate vs fp64                   -- the reference's own rounding at that stage
Run for the current kernel and for the reviewed commit (flash_kda_bf16_head.py).

usage: python stage_attrib.py [g] [bias_mode]      (default: -8 zero)
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # examples/flash_kda
sys.path.insert(0, HERE)
import flash_kda as cur  # noqa: E402
import flash_kda_bf16_head as old  # noqa: E402
import test_fp32_state as t  # noqa: E402

LN2 = 0.6931471805599453
LOG2E = 1.4426950408889634


def ex2ftz(x):
    """golden's fp32_ex2_ftz: 2^x with flush-to-zero, computed like torch_ref_npu."""
    ret = torch.exp(x.double() * LN2)
    ret = torch.where(ret.abs() < torch.finfo(torch.float32).tiny, torch.zeros_like(ret), ret)
    return ret.to(x.dtype)


def golden_stages(case, dev, dtype):
    """Chunked-golden intermediates (torch_ref_npu math) in the requested dtype."""
    q, k, v, g = (case[x][0, :, 0, :].to(dtype) for x in ("q", "k", "v", "g"))
    beta = case["beta"][0, :, 0].to(dtype)
    h0 = case["h0"][0, 0].to(dtype)
    A_log, dt_bias = case["A_log"][0].to(dtype), case["dt_bias"][0].to(dtype)

    def l2n(x):
        return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)

    q, k = l2n(q), l2n(k)
    gg = g + dt_bias
    gg = -5.0 * LOG2E * torch.sigmoid(ex2ftz(A_log * LOG2E) * gg)
    cum = gg.cumsum(0)
    g_total = cum[-1:]
    k_dec = (k * ex2ftz(cum)).to(torch.bfloat16).to(dtype)  # torch_ref_npu casts these to bf16
    q_dec = (q * ex2ftz(cum) * case["scale"]).to(torch.bfloat16).to(dtype)
    k_inv_fp32 = k * ex2ftz(-cum)
    k_inv = k_inv_fp32.to(torch.bfloat16).to(dtype)
    k_res = (k_inv_fp32 * ex2ftz(g_total)).to(torch.bfloat16).to(dtype)  # golden uses the fp32 k_inv here
    L_raw = k_dec @ k_inv.T
    Mqk_raw = q_dec @ k_inv.T
    beta_s = torch.sigmoid(beta)
    L = torch.tril(L_raw, diagonal=-1) * beta_s[:, None]
    INV = torch.zeros_like(L)
    INV[torch.arange(16), torch.arange(16)] = 1.0
    for i in range(1, 16):
        INV[i, :i] = -(L[i, :i] @ INV[:i, :i])
    v_pred = k_dec @ h0.T
    rhs = (v - v_pred) * beta_s[:, None]
    # golden: INV -> bf16, rhs -> bf16, U = matmul(bf16, bf16) -> bf16 (fp32 accumulate, rounded)
    INV = INV.to(torch.bfloat16).to(dtype)
    rhs = rhs.to(torch.bfloat16).to(dtype)
    U = (INV @ rhs).to(torch.bfloat16).to(dtype)
    delta = (k_res.T @ U).T
    state = h0 * ex2ftz(g_total).squeeze(0)[None, :] + delta
    out = q_dec @ state.T + torch.tril(q_dec @ k_inv.T) @ U
    return dict(
        k_dec=k_dec,
        q_dec=q_dec,
        k_inv=k_inv,
        k_res=k_res,
        L_raw=L_raw,
        Mqk_raw=Mqk_raw,
        INV=INV,
        v_pred=v_pred,
        rhs=rhs,
        U=U,
        delta=delta,
        state=state,
        out=out,
        g_exp=ex2ftz(g_total).squeeze(0),
    )


def bf(x):
    return x.float().to(torch.bfloat16).float()


def rel(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def attrib(tag, mod, case, dev):
    t.fk = mod
    _, fs_k, ws = t.run_kernel_ws(case, dev, ws_delta_dtype=torch.bfloat16 if mod is old else torch.float32)
    g32 = golden_stages(case, dev, torch.float32)
    g64 = golden_stages(case, dev, torch.float64)
    K = {n: ws[n][0, 0].float().cpu() for n in ("ws_ops", "ws_S", "ws_lm", "ws_vp", "ws_inv", "ws_rhs", "ws_u", "ws_delta", "ws_out")}
    K["k_dec"], K["k_inv"], K["q_dec"], K["k_res"] = (K["ws_ops"][i] for i in range(4))
    K["L_raw"], K["Mqk_raw"] = K["ws_lm"][0], K["ws_lm"][1]
    K["v_pred"], K["INV"], K["rhs"], K["U"] = K["ws_vp"], K["ws_inv"], K["ws_rhs"], K["ws_u"]
    K["delta"] = K["ws_delta"]
    h0 = case["h0"][0, 0].float().cpu()
    beta_s = torch.sigmoid(case["beta"][0, :, 0].float().cpu())
    # stage-local recompute from the KERNEL's own inputs (fp64 on host, then rounded like the stage)
    R = {}
    R["L_raw"] = K["k_dec"].double() @ K["k_inv"].double().T
    R["Mqk_raw"] = K["q_dec"].double() @ K["k_inv"].double().T
    R["v_pred"] = K["k_dec"].double() @ h0.double().T
    Lk = torch.tril(K["L_raw"].double(), diagonal=-1) * beta_s.double()[:, None]
    INVk = torch.zeros_like(Lk)
    INVk[torch.arange(16), torch.arange(16)] = 1.0
    for i in range(1, 16):
        INVk[i, :i] = -(Lk[i, :i] @ INVk[:i, :i])
    R["INV"] = bf(INVk.float())
    R["rhs"] = bf((case["v"][0, :, 0, :].float().cpu() - K["v_pred"]) * beta_s[:, None])
    R["U"] = bf(K["INV"].double() @ K["rhs"].double())
    R["delta"] = (K["k_res"].double().T @ K["U"].double()).T
    R["state"] = h0.double() * g64["g_exp"][None, :] + R["delta"]
    print(f"\n=== {tag} ===")
    print(f"{'stage':10s} {'(a) kernel vs golden':>22s} {'(b) kernel vs recompute(kernel inputs)':>38s} {'(c) golden vs fp64':>20s}")
    fs_k = fs_k.float().cpu()[0, 0]
    bf16_stages = {"k_dec", "k_inv", "q_dec", "k_res", "INV", "rhs", "U"}  # golden casts these to bf16
    for st, rc in (
        ("k_dec", None),
        ("k_inv", None),
        ("q_dec", None),
        ("k_res", None),
        ("L_raw", "L_raw"),
        ("Mqk_raw", "Mqk_raw"),
        ("v_pred", "v_pred"),
        ("INV", "INV"),
        ("rhs", "rhs"),
        ("U", "U"),
        ("delta", "delta"),
        ("state", "state"),
    ):
        kv = fs_k if st == "state" else K[st]
        a = rel(kv, bf(g32[st]) if st == "state" else g32[st])
        b = rel(kv, bf(R[rc]) if (rc and (st in bf16_stages or st == "state")) else R[rc]) if rc else float("nan")
        c = rel(bf(g32[st]) if st == "state" else g32[st], g64[st])
        print(f"{st:10s} {a:22.3e} {b:38.3e} {c:20.3e}")


if __name__ == "__main__":
    dev = torch.device("npu")
    g = sys.argv[1] if len(sys.argv) > 1 else "-8"
    bm = sys.argv[2] if len(sys.argv) > 2 else "zero"
    g_mode = float(g) if g.replace("-", "").replace("+", "").isdigit() else g
    case = t.base_case(16, 1, seed=1, h0="randn", g_mode=g_mode, bias_mode=bm)
    attrib("reviewed commit (bf16 ws_delta, approximate rsqrt/reciprocal)", old, case, dev)
    attrib("current kernel", cur, case, dev)
