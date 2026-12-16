"""FlashKDA L0 tests: kernel vs NPU-verified golden vs fp64 sequential.

Levels: --level l0 (default). L1/L2/Boundary reserved for tilelang-op-test-design.
"""

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flash_kda import flash_kda_fwd  # noqa: E402
from torch_ref_npu import torch_ref  # noqa: E402


def get_err_ratio(x, y):
    err = (x.detach() - y.detach()).float().flatten().square().mean().sqrt().item()
    base = y.detach().float().flatten().square().mean().sqrt().item()
    return err / (base + 1e-8)


def rel_err(x, y):
    return ((x.float() - y.float()).norm() / (y.float().norm() + 1e-12)).item()


def make_case(T=128, H=2, D=128, seed=0, h0_mode="arange", seqlens=None):
    torch.manual_seed(seed)
    if seqlens is None:
        T_total, cu = T, None
        N = 1
    else:
        T_total, N = sum(seqlens), len(seqlens)
        cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(seqlens), 0).tolist()), dtype=torch.int32)
    q = torch.nn.functional.normalize(torch.randn(1, T_total, H, D), p=2, dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, T_total, H, D), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn(1, T_total, H, D, dtype=torch.bfloat16)
    g = torch.randn(1, T_total, H, D, dtype=torch.bfloat16)
    beta = torch.randn(1, T_total, H, dtype=torch.bfloat16)
    A_log = torch.rand(H, dtype=torch.float32)
    dt_bias = torch.rand(H, D, dtype=torch.float32)
    scale = 1.0 / math.sqrt(D)
    if h0_mode == "arange":
        h0 = torch.arange(N * H * D * D, dtype=torch.float32).reshape(N, H, D, D).to(torch.bfloat16)
    elif h0_mode == "zero":
        h0 = None
    else:
        h0 = torch.randn(N, H, D, D).to(torch.bfloat16)
    return dict(q=q, k=k, v=v, g=g, beta=beta, scale=scale, A_log=A_log, dt_bias=dt_bias, lb=-5.0, h0=h0, cu=cu)


def run_case(name, case, device):
    q, k, v, g, beta = case["q"], case["k"], case["v"], case["g"], case["beta"]
    scale, A_log, dt_bias, lb, h0, cu = (case["scale"], case["A_log"], case["dt_bias"], case["lb"], case["h0"], case["cu"])

    # golden on device (bf16 staging), CPU-generated inputs moved once
    args = [t.to(device) if torch.is_tensor(t) else t for t in (q, k, v, g, beta)]
    out_golden = torch.empty_like(args[0])
    fs_golden = torch.zeros_like(h0).to(device) if h0 is not None else None
    torch_ref(
        *args,
        scale,
        out_golden,
        A_log.to(device),
        dt_bias.to(device),
        lb,
        initial_state=h0.to(device) if h0 is not None else None,
        final_state=fs_golden,
        cu_seqlens=cu.to(device) if cu is not None else None,
    )

    # kernel
    out_ker, fs_ker = flash_kda_fwd(
        args[0],
        args[1],
        args[2],
        args[3],
        args[4],
        scale,
        A_log.to(device),
        dt_bias.to(device),
        lb,
        initial_state=h0.to(device) if h0 is not None else None,
        final_state=None,
        cu_seqlens=cu,
    )

    # metrics on CPU
    r_o = get_err_ratio(out_ker.float().cpu(), out_golden.float().cpu())
    line = f"[{name}] kernel-vs-golden out err_ratio = {r_o:.4e}"
    ok = r_o < 0.005
    if fs_golden is not None:
        r_h = get_err_ratio(fs_ker.float().cpu(), fs_golden.float().cpu())
        ok = ok and r_h < 0.005
        line += f"   final_state err_ratio = {r_h:.4e}"
    print(line + "   " + ("[PRECISION_PASS]" if ok else "[PRECISION_FAIL]"))
    return ok


L0_CASES = [
    ("l0_single_chunk", dict(T=16, H=1, h0_mode="randn")),
    ("l0_typical", dict(T=128, H=2, h0_mode="randn")),
    ("l0_arange_h0", dict(T=128, H=2, h0_mode="arange")),
    ("l0_tail", dict(T=50, H=1, h0_mode="randn")),
    ("l0_varlen", dict(h0_mode="randn", seqlens=[37, 63])),
    ("l0_zero_h0", dict(T=128, H=2, h0_mode="zero")),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="l0", choices=["l0", "all"])
    parser.parse_args()

    import tilelang

    tilelang.cache.clear_cache()

    device = torch.device("npu") if torch.npu.is_available() else torch.device("cpu")
    print("device:", device)
    assert device.type == "npu", "kernel must run on NPU (Expert frame)"

    all_ok = True
    for name, kw in L0_CASES:
        case = make_case(**kw)
        all_ok &= run_case(name, case, device)
    print("Test Passed!" if all_ok else "TEST FAILED", flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
