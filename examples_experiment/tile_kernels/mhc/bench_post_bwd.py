"""Benchmark post_bwd against torch eager (DESIGN.md section 9.5).

The script prints measurements only: kernel time, bytes moved, BW_op, BW_op / BW_peak and the
speedup over the torch eager implementations. It does not judge the numbers.

BW_peak is the measured copy peak of this device, do_bench(lambda: y.copy_(x)) with x and y two
128 MiB float32 tensors. BW_op = bytes / time with the byte counts of DESIGN.md section 9.5:

    bytes(n, mhc, h) = n * (2 * h * (3 * mhc + 1) + 8 * mhc + 8 * mhc * mhc)

which counts every input read (d_o, residual, x, post_layer_mix, comb_res_mix) and every output
write (d_x, d_residual, d_post_layer_mix, d_comb_res_mix); the operator has no re-reads.

torch eager baselines:
    autograd: the TileKernels reference mhc_post_ref (DESIGN.md section 9.1) through
              torch.autograd.backward, which also runs the forward of the reference.
    eager:    the four gradients written out as eager operations:
              d_x        = (post * d_o).sum(mhc).bfloat16()
              d_residual = einsum("stio,stoc->stic", comb, d_o.float()).bfloat16()
              d_post     = einsum("stoc,stc->sto", d_o.float(), x.float()).unsqueeze(-1)
              d_comb     = einsum("stic,stoc->stio", residual.float(), d_o.float())

Stand-alone (the CI legacy runner starts it from this directory and looks for the last line):
    python bench_post_bwd.py [--cases INDEX ...]
"""

import argparse

import torch
from tilelang.profiler import do_bench

from post_bwd_kernel import mhc_post_bwd

MHC = 4
# (S, T, hidden) of the original TileKernels benchmark grid (tests/mhc/test_post.py).
BENCH_CASES = [
    (1, 512, 7168),
    (1, 512, 5120),
    (1, 512, 4096),
    (1, 8192, 7168),
    (1, 8192, 5120),
    (1, 8192, 4096),
]
_DEVICE = "npu"

# DESIGN.md section 9.3 precision table: dtype -> (atol, rtol, max_abs_error_limit, required_ratio).
_PRECISION = {
    "bfloat16": (1e-5, 1.6e-2, 2.5e-1, 1.0),
    "float32": (1e-4, 1e-4, 1e-1, 1.0),
}


def io_bytes(n: int, mhc: int, h: int) -> int:
    """Bytes read and written by one mhc_post_bwd call, DESIGN.md section 9.5."""
    return n * (2 * h * (3 * mhc + 1) + 8 * mhc + 8 * mhc * mhc)


def make_inputs(s: int, t: int, h: int, mhc: int = MHC) -> tuple:
    """CPU test tensors with the distribution of the original test, moved to the NPU."""
    torch.manual_seed(0)
    x = torch.randn((s, t, h), dtype=torch.bfloat16)
    residual = torch.randn((s, t, mhc, h), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((s, t, mhc, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((s, t, mhc, mhc), dtype=torch.float32)
    d_o = torch.randn((s, t, mhc, h), dtype=torch.bfloat16)
    return tuple(v.to(_DEVICE) for v in (x, residual, post_layer_mix, comb_res_mix, d_o))


def mhc_post_ref(x, residual, post_layer_mix, comb_res_mix):
    """TileKernels tile_kernels/torch/mhc.py::mhc_post_ref."""
    term2 = torch.einsum("abmn,abmc->abnc", comb_res_mix, residual.float())
    return (x.float().unsqueeze(-2) * post_layer_mix + term2).bfloat16()


def golden_post_bwd(x, residual, post_layer_mix, comb_res_mix, d_o):
    """Autograd golden on the CPU (DESIGN.md section 9.1)."""
    x_ref = x.clone().requires_grad_()
    res_ref = residual.clone().requires_grad_()
    post_ref = post_layer_mix.clone().requires_grad_()
    comb_ref = comb_res_mix.clone().requires_grad_()
    out_ref = mhc_post_ref(x_ref, res_ref, post_ref, comb_ref)
    torch.autograd.backward([out_ref], [d_o])
    return x_ref.grad, res_ref.grad, post_ref.grad, comb_ref.grad


def _check_precision(actual: torch.Tensor, golden: torch.Tensor) -> tuple:
    """Mixed tolerance of DESIGN.md section 9.3: (passed, matched_ratio, max_abs_error)."""
    a, g = actual.detach().float(), golden.detach().float()
    atol, rtol, max_abs_limit, required_ratio = _PRECISION[str(golden.dtype).replace("torch.", "")]
    abs_err = (a - g).abs()
    matched_ratio = (abs_err <= atol + rtol * g.abs()).sum().item() / abs_err.numel()
    max_abs_error = abs_err.max().item()
    passed = matched_ratio >= required_ratio and max_abs_error <= max_abs_limit
    return passed, matched_ratio, max_abs_error


def correctness_spot_check() -> None:
    """One small end-to-end case against the golden, with the tolerance of DESIGN.md section 9.3."""
    s, t, mhc, h = 1, 64, MHC, 4096
    torch.manual_seed(0)
    x_c = torch.randn((s, t, h), dtype=torch.bfloat16)
    res_c = torch.randn((s, t, mhc, h), dtype=torch.bfloat16)
    post_c = torch.randn((s, t, mhc, 1), dtype=torch.float32)
    comb_c = torch.randn((s, t, mhc, mhc), dtype=torch.float32)
    do_c = torch.randn((s, t, mhc, h), dtype=torch.bfloat16)
    golden = golden_post_bwd(x_c, res_c, post_c, comb_c, do_c)

    x, residual, post_layer_mix, comb_res_mix, d_o = (v.to(_DEVICE) for v in (x_c, res_c, post_c, comb_c, do_c))
    outputs = mhc_post_bwd(x, residual, post_layer_mix, comb_res_mix, d_o)
    torch.npu.synchronize()
    names = ("d_x", "d_residual", "d_post_layer_mix", "d_comb_res_mix")
    for name, actual, ref in zip(names, outputs, golden):
        passed, ratio, max_abs = _check_precision(actual.cpu(), ref)
        print(f"  spot check {name}: matched_ratio={ratio:.6f} max_abs={max_abs:.3e}")
        assert passed, f"spot check {name}: matched_ratio={ratio:.6f} max_abs={max_abs:.3e}"


def measure_bw_peak() -> float:
    """Copy peak in GB/s: a 128 MiB float32 tensor is read once and written once."""
    x = torch.randn(128 * 1024 * 1024 // 4, dtype=torch.float32, device=_DEVICE)
    y = torch.empty_like(x)
    seconds = do_bench(lambda: y.copy_(x)) * 1e-3
    return 2 * x.numel() * 4 / seconds / 1e9


def bench_case(s: int, t: int, h: int, mhc: int = MHC) -> dict:
    x, residual, post_layer_mix, comb_res_mix, d_o = make_inputs(s, t, h, mhc)
    t_tl = do_bench(lambda: mhc_post_bwd(x, residual, post_layer_mix, comb_res_mix, d_o))

    def eager() -> tuple:
        d_x = (post_layer_mix.squeeze(-1).unsqueeze(-1) * d_o.float()).sum(dim=2).to(torch.bfloat16)
        d_res = torch.einsum("stio,stoc->stic", comb_res_mix, d_o.float()).to(torch.bfloat16)
        d_post = torch.einsum("stoc,stc->sto", d_o.float(), x.float()).unsqueeze(-1)
        d_comb = torch.einsum("stic,stoc->stio", residual.float(), d_o.float())
        return d_x, d_res, d_post, d_comb

    def autograd_ref() -> tuple:
        x_ref = x.clone().requires_grad_()
        res_ref = residual.clone().requires_grad_()
        post_ref = post_layer_mix.clone().requires_grad_()
        comb_ref = comb_res_mix.clone().requires_grad_()
        out_ref = mhc_post_ref(x_ref, res_ref, post_ref, comb_ref)
        torch.autograd.backward([out_ref], [d_o])
        return x_ref.grad, res_ref.grad, post_ref.grad, comb_ref.grad

    t_eager = do_bench(eager)
    t_autograd = do_bench(autograd_ref)
    nbytes = io_bytes(s * t, mhc, h)
    return {"t_tl": t_tl, "t_eager": t_eager, "t_autograd": t_autograd, "bytes": nbytes}


def _bw_line(t_ms: float, nbytes: int, bw_peak: float) -> str:
    bw_op = nbytes / (t_ms * 1e-3) / 1e9
    return f"tl={t_ms:.4f} ms | bytes={nbytes / 1e6:.1f} MB | BW_op={bw_op:.1f} GB/s | BW_op/BW_peak={bw_op / bw_peak:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="post_bwd benchmark")
    parser.add_argument(
        "--cases",
        type=int,
        nargs="*",
        default=None,
        metavar="INDEX",
        help="indices into BENCH_CASES (default: all)",
    )
    args = parser.parse_args()
    cases = BENCH_CASES if args.cases is None else [BENCH_CASES[i] for i in args.cases]

    correctness_spot_check()

    bw_peak = measure_bw_peak()
    print(f"BW_peak (128 MiB fp32 copy): {bw_peak:.1f} GB/s")
    print("cases: " + ", ".join(f"[{i}] S={s} T={t} h={h}" for i, (s, t, h) in enumerate(BENCH_CASES)))

    print(f"\nbwd (mhc={MHC}): tilelang vs torch eager")
    for s, t, h in cases:
        r = bench_case(s, t, h)
        print(f"  S={s} T={t:5d} h={h:5d}: {_bw_line(r['t_tl'], r['bytes'], bw_peak)}")
        print(
            f"  {'':19s}torch autograd ref={r['t_autograd']:.4f} ms (speedup "
            f"{r['t_autograd'] / r['t_tl']:.2f}x) | torch eager={r['t_eager']:.4f} ms (speedup "
            f"{r['t_eager'] / r['t_tl']:.2f}x)"
        )

    print("Kernel Output Match!")


if __name__ == "__main__":
    main()
