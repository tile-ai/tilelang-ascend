"""Precision of the Ascend vector intrinsics used by flash_kda.py, measured against fp64.

Operands are sampled from the ranges the kernel actually feeds them:
  reciprocal / rsqrt / sqrt / div : exp(gate cumsum) in (0, 1] (g = -8 .. +8) and sum(k^2)+eps in [0.99, 1.01]
  exp                             : gate cumsum in [-80, 0]
  sigmoid                         : beta in [-4, 4]
For each op: max / rms relative error of the NPU result vs fp64 (non-finite results counted).

usage: python intrinsic_precision.py
"""

import tilelang
import torch
from tilelang import language as T

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}
N = 4096
M = 2 * N
OPS = ("rec", "rsqrt", "rsqrt_newton", "div", "sqrt", "exp", "sig")


@tilelang.jit(pass_configs=pass_configs)
def intrinsic_kernel():
    @T.prim_func
    def main(
        x: T.Tensor([M], "float32"),
        y_rec: T.Tensor([M], "float32"),
        y_rsqrt: T.Tensor([M], "float32"),
        y_rsqrt_newton: T.Tensor([M], "float32"),
        y_div: T.Tensor([M], "float32"),
        y_sqrt: T.Tensor([M], "float32"),
        y_exp: T.Tensor([M], "float32"),
        y_sig: T.Tensor([M], "float32"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            xb = T.alloc_ub([M], "float32")
            one = T.alloc_ub([M], "float32")
            yb = T.alloc_ub([M], "float32")
            tmpb = T.alloc_ub([M], "float32")
            with T.Scope("V"):
                T.copy(x[:], xb[:])
                T.set_flag("mte2", "v", 0)
                T.wait_flag("mte2", "v", 0)
                T.tile.fill(one[:], 1.0)
                T.pipe_barrier("v")

                T.tile.reciprocal(yb[:], xb[:])
                T.pipe_barrier("v")
                T.set_flag("v", "mte3", 1)
                T.wait_flag("v", "mte3", 1)
                T.copy(yb[:], y_rec[:])
                T.set_flag("mte3", "v", 1)
                T.wait_flag("mte3", "v", 1)

                T.tile.rsqrt(yb[:], xb[:])
                T.pipe_barrier("v")
                T.set_flag("v", "mte3", 1)
                T.wait_flag("v", "mte3", 1)
                T.copy(yb[:], y_rsqrt[:])
                T.set_flag("mte3", "v", 1)
                T.wait_flag("mte3", "v", 1)

                # one Newton step: y *= 1.5 - 0.5 * x * y * y
                T.tile.mul(tmpb[:], yb[:], yb[:])
                T.tile.mul(tmpb[:], tmpb[:], xb[:])
                T.tile.mul(tmpb[:], tmpb[:], -0.5)
                T.tile.add(tmpb[:], tmpb[:], 1.5)
                T.tile.mul(yb[:], yb[:], tmpb[:])
                T.pipe_barrier("v")
                T.set_flag("v", "mte3", 1)
                T.wait_flag("v", "mte3", 1)
                T.copy(yb[:], y_rsqrt_newton[:])
                T.set_flag("mte3", "v", 1)
                T.wait_flag("mte3", "v", 1)

                T.tile.div(yb[:], one[:], xb[:])
                T.pipe_barrier("v")
                T.set_flag("v", "mte3", 1)
                T.wait_flag("v", "mte3", 1)
                T.copy(yb[:], y_div[:])
                T.set_flag("mte3", "v", 1)
                T.wait_flag("mte3", "v", 1)

                T.tile.sqrt(yb[:], xb[:])
                T.pipe_barrier("v")
                T.set_flag("v", "mte3", 1)
                T.wait_flag("v", "mte3", 1)
                T.copy(yb[:], y_sqrt[:])
                T.set_flag("mte3", "v", 1)
                T.wait_flag("mte3", "v", 1)

                T.tile.exp(yb[:], xb[:])
                T.pipe_barrier("v")
                T.set_flag("v", "mte3", 1)
                T.wait_flag("v", "mte3", 1)
                T.copy(yb[:], y_exp[:])
                T.set_flag("mte3", "v", 1)
                T.wait_flag("mte3", "v", 1)

                T.tile.sigmoid(yb[:], xb[:])
                T.pipe_barrier("v")
                T.set_flag("v", "mte3", 1)
                T.wait_flag("v", "mte3", 1)
                T.copy(yb[:], y_sig[:])
                T.set_flag("mte3", "v", 1)
                T.wait_flag("mte3", "v", 1)

    return main


def rel(y, ref):
    y = y.double()
    finite = torch.isfinite(y) & torch.isfinite(ref)
    r = (y - ref).abs() / ref.abs().clamp_min(1e-300)
    return r[finite], int((~finite).sum())


def main():
    dev = torch.device("npu")
    torch.manual_seed(0)
    s_norm = 1.0 + 0.01 * (torch.rand(N, dtype=torch.float64) * 2 - 1)  # sum(k^2)+eps
    decay = torch.exp(-80.0 * torch.rand(N, dtype=torch.float64))  # exp(gate cumsum), (1.8e-35, 1]
    gate_cum = -80.0 * torch.rand(N, dtype=torch.float64)
    beta = 4.0 * (torch.rand(N, dtype=torch.float64) * 2 - 1)
    x = torch.cat([s_norm, decay]).float()
    outs = [torch.zeros(M, dtype=torch.float32, device=dev) for _ in OPS]
    k = intrinsic_kernel()
    k(x.to(dev), *outs)
    torch.npu.synchronize()
    x64 = x.double().cpu()
    res = dict(zip(OPS, [o.cpu() for o in outs]))
    print(
        f"{'op':16s} {'operand set':26s} {'max rel err':>12s} {'rms rel err':>12s} {'non-finite':>10s}   (fp32 ulp 6.0e-8, bf16 ulp 3.9e-3)"
    )
    sets = (("sum(k^2)+eps", slice(0, N), x64[:N]), ("exp(cumsum) in (0,1]", slice(N, M), x64[N:]))
    rows = (
        ("reciprocal", res["rec"], lambda v: 1.0 / v),
        ("1/x via div", res["div"], lambda v: 1.0 / v),
        ("rsqrt", res["rsqrt"], torch.rsqrt),
        ("rsqrt + Newton", res["rsqrt_newton"], torch.rsqrt),
        ("sqrt", res["sqrt"], torch.sqrt),
    )
    for name, y, f in rows:
        for set_name, sl, ref_in in sets:
            r, nf = rel(y[sl], f(ref_in))
            print(f"{name:16s} {set_name:26s} {r.max().item():12.3e} {r.square().mean().sqrt().item():12.3e} {nf:10d}")
    # 1/sqrt via div: computed on host from the NPU sqrt (what a div-based rsqrt would give)
    for set_name, sl, ref_in in sets:
        yv = 1.0 / res["sqrt"][sl].double()
        r, nf = rel(yv, torch.rsqrt(ref_in))
        print(f"{'1/sqrt via div':16s} {set_name:26s} {r.max().item():12.3e} {r.square().mean().sqrt().item():12.3e} {nf:10d}")
    x2 = torch.cat([gate_cum, beta]).float()
    outs2 = [torch.zeros(M, dtype=torch.float32, device=dev) for _ in OPS]
    k(x2.to(dev), *outs2)
    torch.npu.synchronize()
    res2 = dict(zip(OPS, [o.cpu() for o in outs2]))
    x2_64 = x2.double().cpu()
    r, nf = rel(res2["exp"][:N], torch.exp(x2_64[:N]))
    print(f"{'exp':16s} {'gate cumsum in [-80,0]':26s} {r.max().item():12.3e} {r.square().mean().sqrt().item():12.3e} {nf:10d}")
    r, nf = rel(res2["sig"][N:], torch.sigmoid(x2_64[N:]))
    print(f"{'sigmoid':16s} {'beta in [-4,4]':26s} {r.max().item():12.3e} {r.square().mean().sqrt().item():12.3e} {nf:10d}")


if __name__ == "__main__":
    main()
