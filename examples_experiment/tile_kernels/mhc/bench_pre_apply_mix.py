"""Benchmark pre_apply_mix fwd / bwd against torch eager (DESIGN.md section 9.5).

The script prints measurements only: kernel time, bytes moved, BW_op, BW_op / BW_peak and the
speedup over the torch eager implementations. It does not judge the numbers.

BW_peak is the measured copy peak of this device, do_bench(lambda: y.copy_(x)) with x and y two
128 MiB float32 tensors. BW_op = bytes / time with the byte counts of DESIGN.md section 9.5:

    bytes_fwd(n, mhc, h) = n * (2 * h * (mhc + 1) + 4 * mhc)
    bytes_bwd(n, mhc, h) = n * (2 * h * (3 * mhc + 1) + 8 * mhc)

bwd reads the old x_grad and writes it back, so both are counted.

torch eager baselines (each one is checked against the references below before anything is
timed, see check_torch_baselines):
    fwd: torch.einsum("nm,nmh->nh", mix, x.float()).to(torch.bfloat16)
          (x.float() * mix.unsqueeze(-1)).sum(1).to(torch.bfloat16)
    bwd: the torch reference of DESIGN.md section 9.1 (autograd of (x * mix).sum(-2).bfloat16(),
         which also runs the forward of the reference), and the same gradients written out as
         eager operations (the x_grad expression is the one of section 9.1 for a non-zero initial
         x_grad):
          x_grad   = (x_grad0.float() + mix.unsqueeze(-1) * o_grad.float().unsqueeze(1)).bfloat16()
          mix_grad = (o_grad.float().unsqueeze(1) * x.float()).sum(-1)    # [n, mhc, h] -> [n, mhc]

The references the kernel outputs are compared with (and the baselines too): the forward
(x * mix.view(n, mhc, 1)).sum(-2).bfloat16() and golden_bwd below (autograd for mix_grad, the
accumulate expression for x_grad), all with atol=1e-2, rtol=1e-3.

Stand-alone (the CI legacy runner starts it from this directory and looks for the last line):
    python bench_pre_apply_mix.py [--cases INDEX ...]
"""

import argparse

import torch
from tilelang.profiler import do_bench

from pre_apply_mix_kernel import mhc_pre_apply_mix_bwd, mhc_pre_apply_mix_fwd

MHC = 4
BENCH_CASES = [(512, 7168), (512, 4096), (8192, 7168), (8192, 5120), (8192, 4096)]
_DEVICE = "npu"


def io_bytes(n: int, mhc: int, h: int) -> tuple[int, int]:
    """(bytes_fwd, bytes_bwd) read and written by one call, DESIGN.md section 9.5."""
    fwd = n * (2 * h * (mhc + 1) + 4 * mhc)
    bwd = n * (2 * h * (3 * mhc + 1) + 8 * mhc)
    return fwd, bwd


def make_inputs(n: int, mhc: int, h: int) -> tuple:
    """x (n, mhc, h) bf16, mix (n, mhc) fp32, o_grad (n, h) bf16, x_grad0 (n, mhc, h) bf16."""
    torch.manual_seed(0)
    x = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=_DEVICE)
    mix = torch.randn(n, mhc, 1, dtype=torch.float32, device=_DEVICE).softmax(-2).squeeze(-1)
    o_grad = torch.randn(n, h, dtype=torch.bfloat16, device=_DEVICE)
    x_grad0 = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=_DEVICE)
    return x, mix, o_grad, x_grad0


def golden_bwd(x: torch.Tensor, mix: torch.Tensor, o_grad: torch.Tensor, x_grad0: torch.Tensor):
    """(x_grad_ref bf16, mix_grad_ref fp32) as in DESIGN.md section 9.1."""
    n, mhc, _ = x.shape
    mix_bc = mix.view(n, mhc, 1)
    x_ref, mix_ref = x.clone().requires_grad_(), mix_bc.clone().requires_grad_()
    torch.autograd.backward([(x_ref * mix_ref).sum(-2).bfloat16()], [o_grad])
    x_grad_ref = (x_grad0.float() + mix_bc * o_grad.float().unsqueeze(1)).to(torch.bfloat16)
    return x_grad_ref, mix_ref.grad.view(n, mhc)


# ========== torch eager baselines (the functions that are timed) ==========


def torch_fwd_einsum(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """o[n, h] = sum_m mix[n, m] * x[n, m, h]."""
    return torch.einsum("nm,nmh->nh", mix, x.float()).to(torch.bfloat16)


def torch_fwd_mul_sum(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """o[n, h] = sum_m mix[n, m] * x[n, m, h], as broadcast multiply then sum over mhc."""
    return (x.float() * mix.unsqueeze(-1)).sum(1).to(torch.bfloat16)


def torch_bwd_eager(x: torch.Tensor, mix: torch.Tensor, o_grad: torch.Tensor, x_grad0: torch.Tensor):
    """(x_grad bf16, mix_grad fp32 [n, mhc]) written out as eager operations.

    mix_grad[n, m] = sum_h o_grad[n, h] * x[n, m, h]: the product is [n, mhc, h], so the sum
    runs over the last axis (hidden). x_grad accumulates on top of x_grad0.
    """
    x_grad_out = (x_grad0.float() + mix.unsqueeze(-1) * o_grad.float().unsqueeze(1)).to(torch.bfloat16)
    mix_grad_out = (o_grad.float().unsqueeze(1) * x.float()).sum(-1)
    return x_grad_out, mix_grad_out


def torch_bwd_autograd(x: torch.Tensor, mix: torch.Tensor, o_grad: torch.Tensor):
    """(x_grad bf16, mix_grad fp32 [n, mhc, 1]) through autograd of the DESIGN.md section 9.1
    reference; x_grad here is the gradient of a zero-initialised x_grad (no accumulation)."""
    x_ref, mix_ref = x.clone().requires_grad_(), mix.unsqueeze(-1).clone().requires_grad_()
    torch.autograd.backward([(x_ref * mix_ref).sum(-2).bfloat16()], [o_grad])
    return x_ref.grad, mix_ref.grad


def check_torch_baselines(n: int = 64, mhc: int = MHC, h: int = 4096) -> None:
    """Every torch baseline must compute the operator the kernel is compared with.

    Each baseline is evaluated once on a small case and compared with the reference the script
    already uses for the kernel outputs (atol=1e-2, rtol=1e-3). A baseline that computes another
    operator -- for example a mix_grad reduced over the wrong axis -- fails here, before any
    number is timed, instead of producing a wrong speedup.
    """
    x, mix, o_grad, x_grad0 = make_inputs(n, mhc, h)
    o_ref = (x * mix.view(n, mhc, 1)).sum(-2).bfloat16()
    x_grad_ref, mix_grad_ref = golden_bwd(x, mix, o_grad, x_grad0)
    kwargs = {"atol": 1e-2, "rtol": 1e-3}

    checks = [
        ("fwd einsum", torch_fwd_einsum(x, mix), o_ref),
        ("fwd mul-sum", torch_fwd_mul_sum(x, mix), o_ref),
        ("bwd eager x_grad", torch_bwd_eager(x, mix, o_grad, x_grad0)[0], x_grad_ref),
        ("bwd eager mix_grad", torch_bwd_eager(x, mix, o_grad, x_grad0)[1], mix_grad_ref),
        ("bwd autograd mix_grad", torch_bwd_autograd(x, mix, o_grad)[1], mix_grad_ref.view(n, mhc, 1)),
        # The autograd reference has no x_grad0, so its x_grad is the gradient on its own.
        (
            "bwd autograd x_grad",
            torch_bwd_autograd(x, mix, o_grad)[0],
            (mix.view(n, mhc, 1) * o_grad.float().unsqueeze(1)).to(torch.bfloat16),
        ),
    ]
    for name, actual, expected in checks:
        if tuple(actual.shape) != tuple(expected.shape):
            raise AssertionError(
                f"torch baseline '{name}' returns shape {tuple(actual.shape)}, the reference has "
                f"{tuple(expected.shape)} (n={n}, mhc={mhc}, h={h}): the baseline computes another operator"
            )
        try:
            torch.testing.assert_close(actual, expected, **kwargs)
        except AssertionError as error:
            raise AssertionError(
                f"torch baseline '{name}' does not match the reference (atol={kwargs['atol']}, "
                f"rtol={kwargs['rtol']}); the baseline computes another operator: {error}"
            ) from error
    print(f"torch baselines checked against the references on n={n} mhc={mhc} h={h}: {len(checks)} outputs match")


def correctness_spot_check() -> None:
    """One small end-to-end case (fwd and bwd) against the golden, with the tolerance of the
    TileKernels test."""
    n, mhc, h = 64, MHC, 4096
    x, mix, o_grad, x_grad0 = make_inputs(n, mhc, h)
    o_ref = (x * mix.view(n, mhc, 1)).sum(-2).bfloat16()
    x_grad_ref, mix_grad_ref = golden_bwd(x, mix, o_grad, x_grad0)

    o = torch.empty(n, h, dtype=torch.bfloat16, device=_DEVICE)
    mhc_pre_apply_mix_fwd(x, mix, o)
    torch.testing.assert_close(o, o_ref, atol=1e-2, rtol=1e-3)

    x_grad = x_grad0.clone()
    mix_grad = mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad)
    torch.testing.assert_close(x_grad, x_grad_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(mix_grad, mix_grad_ref, atol=1e-2, rtol=1e-3)


def measure_bw_peak() -> float:
    """Copy peak in GB/s: a 128 MiB float32 tensor is read once and written once."""
    x = torch.randn(128 * 1024 * 1024 // 4, dtype=torch.float32, device=_DEVICE)
    y = torch.empty_like(x)
    seconds = do_bench(lambda: y.copy_(x)) * 1e-3
    return 2 * x.numel() * 4 / seconds / 1e9


def bench_fwd(n: int, h: int, mhc: int = MHC) -> dict:
    x, mix, _, _ = make_inputs(n, mhc, h)
    o = torch.empty(n, h, dtype=torch.bfloat16, device=_DEVICE)
    t_tl = do_bench(lambda: mhc_pre_apply_mix_fwd(x, mix, o))
    t_einsum = do_bench(lambda: torch_fwd_einsum(x, mix))
    t_mul_sum = do_bench(lambda: torch_fwd_mul_sum(x, mix))
    bytes_fwd, _ = io_bytes(n, mhc, h)
    return {"t_tl": t_tl, "t_einsum": t_einsum, "t_mul_sum": t_mul_sum, "bytes": bytes_fwd}


def bench_bwd(n: int, h: int, mhc: int = MHC) -> dict:
    x, mix, o_grad, x_grad0 = make_inputs(n, mhc, h)
    # bwd accumulates into x_grad in place; the timed loop does not reset it (that would put a
    # fill into the measurement). The values grow by at most |o_grad| per call and stay finite.
    x_grad = x_grad0.clone()
    t_tl = do_bench(lambda: mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad))
    t_autograd = do_bench(lambda: torch_bwd_autograd(x, mix, o_grad))
    t_eager = do_bench(lambda: torch_bwd_eager(x, mix, o_grad, x_grad0))
    _, bytes_bwd = io_bytes(n, mhc, h)
    return {"t_tl": t_tl, "t_autograd": t_autograd, "t_eager": t_eager, "bytes": bytes_bwd}


def _bw_line(t_ms: float, nbytes: int, bw_peak: float) -> str:
    bw_op = nbytes / (t_ms * 1e-3) / 1e9
    return f"tl={t_ms:.4f} ms | bytes={nbytes / 1e6:.1f} MB | BW_op={bw_op:.1f} GB/s | BW_op/BW_peak={bw_op / bw_peak:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="pre_apply_mix fwd / bwd benchmark")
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
    check_torch_baselines()  # the baselines must compute the operator before their time is used

    bw_peak = measure_bw_peak()
    print(f"BW_peak (128 MiB fp32 copy): {bw_peak:.1f} GB/s")
    print("cases: " + ", ".join(f"[{i}] n={n} h={h}" for i, (n, h) in enumerate(BENCH_CASES)))

    print(f"\nfwd (mhc={MHC}): tilelang vs torch eager")
    for n, h in cases:
        r = bench_fwd(n, h)
        print(f"  n={n:5d} h={h:5d}: {_bw_line(r['t_tl'], r['bytes'], bw_peak)}")
        print(
            f"  {'':15s}torch einsum={r['t_einsum']:.4f} ms (speedup "
            f"{r['t_einsum'] / r['t_tl']:.2f}x) | torch mul-sum={r['t_mul_sum']:.4f} ms (speedup "
            f"{r['t_mul_sum'] / r['t_tl']:.2f}x)"
        )

    print(f"\nbwd (mhc={MHC}): tilelang vs torch eager")
    for n, h in cases:
        r = bench_bwd(n, h)
        print(f"  n={n:5d} h={h:5d}: {_bw_line(r['t_tl'], r['bytes'], bw_peak)}")
        print(
            f"  {'':15s}torch autograd ref={r['t_autograd']:.4f} ms (speedup "
            f"{r['t_autograd'] / r['t_tl']:.2f}x) | torch eager={r['t_eager']:.4f} ms (speedup "
            f"{r['t_eager'] / r['t_tl']:.2f}x)"
        )

    print("Kernel Output Match!")


if __name__ == "__main__":
    main()
