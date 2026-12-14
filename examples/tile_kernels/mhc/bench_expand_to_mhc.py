"""Benchmark expand_to_mhc fwd/bwd vs torch_npu (aclnn) baselines.

Baselines (situation A of the migration task):
  fwd: o.copy_(x.unsqueeze(1).expand(n, mhc, h))   (aclnn Expand / copy path)
  bwd: o_grad.sum(dim=1)                            (aclnn ReduceSum path)

Acceptance: tilelang time <= aclnn time / 0.6.
"""

import argparse

import torch

from tilelang.profiler import do_bench

from expand_to_mhc_kernel import expand_to_mhc_bwd, expand_to_mhc_fwd

BENCH_CASES = [
    (512, 4, 7168),
    (512, 4, 5120),
    (512, 4, 4096),
    (8192, 4, 7168),
    (8192, 4, 5120),
    (8192, 4, 4096),
]


def bench_fwd(n: int, mhc: int, h: int) -> dict:
    device = "npu"
    x = torch.randn(n, h, dtype=torch.bfloat16, device=device)
    o = torch.empty(n, mhc, h, dtype=torch.bfloat16, device=device)

    t_tl = do_bench(lambda: expand_to_mhc_fwd(x, o))
    x_exp = x.unsqueeze(1).expand(n, mhc, h)
    t_aclnn = do_bench(lambda: o.copy_(x_exp))

    io_bytes = (n * h + n * mhc * h) * 2
    bw = io_bytes / (t_tl * 1e-3) / 1e9
    return {"t_tl_ms": t_tl, "t_aclnn_ms": t_aclnn, "speedup": t_aclnn / t_tl, "bw_gbs": bw}


def bench_bwd(n: int, mhc: int, h: int) -> dict:
    device = "npu"
    o_grad = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=device)
    x_grad = torch.empty(n, h, dtype=torch.bfloat16, device=device)

    t_tl = do_bench(lambda: expand_to_mhc_bwd(o_grad, x_grad))
    t_aclnn = do_bench(lambda: o_grad.sum(dim=1))

    io_bytes = (n * mhc * h + n * h) * 2
    bw = io_bytes / (t_tl * 1e-3) / 1e9
    return {"t_tl_ms": t_tl, "t_aclnn_ms": t_aclnn, "speedup": t_aclnn / t_tl, "bw_gbs": bw}


def measure_bw_peak() -> float:
    device = "npu"
    x = torch.randn(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    y = torch.empty_like(x)
    t = do_bench(lambda: y.copy_(x))
    return 2 * x.numel() * 4 / (t * 1e-3) / 1e9


def correctness_spot_check() -> None:
    """Check one small end-to-end case against the torch reference.

    Doubles as the CI legacy-runner success marker: the runner requires the
    output to contain "Kernel Output Match" / "Test Passed!".
    """
    device = "npu"
    n, mhc, h = 64, 4, 4096
    torch.manual_seed(0)
    x = torch.randn(n, h, dtype=torch.bfloat16, device=device)
    o = torch.empty(n, mhc, h, dtype=torch.bfloat16, device=device)
    expand_to_mhc_fwd(x, o)
    torch.testing.assert_close(o, x.unsqueeze(1).expand(n, mhc, h).contiguous())

    o_grad = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=device)
    x_grad = expand_to_mhc_bwd(o_grad)
    x_ref = x.clone().requires_grad_()
    torch.autograd.backward([x_ref.unsqueeze(1).expand(n, mhc, h).contiguous()], [o_grad])
    torch.testing.assert_close(x_grad, x_ref.grad)


def bench_npu_graph(n: int, mhc: int, h: int, iters: int = 20) -> dict:
    """Compare python-loop submission vs NPU Graph replay for a 4-kernel sequence.

    The single-kernel acceptance (do_bench per op) is not affected by this; the
    sequence (expand fwd -> copy -> expand bwd -> sum) only demonstrates that a
    multi-operator chain is host-submit-bound and that NPU Graph removes most of
    the host overhead. Operator semantics and numerics are unchanged (verified
    bit-exact below).
    """
    device = "npu"
    x = torch.randn(n, h, dtype=torch.bfloat16, device=device)
    o = torch.empty(n, mhc, h, dtype=torch.bfloat16, device=device)
    o_grad = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=device)
    x_grad = torch.empty(n, h, dtype=torch.bfloat16, device=device)
    x_grad_sum = torch.empty(n, h, dtype=torch.bfloat16, device=device)
    x_exp = x.unsqueeze(1).expand(n, mhc, h)

    def step():
        expand_to_mhc_fwd(x, o)
        o.copy_(x_exp)
        expand_to_mhc_bwd(o_grad, x_grad)
        torch.sum(o_grad, dim=1, out=x_grad_sum)

    step()
    torch.npu.synchronize()

    t_loop = do_bench(lambda: [step() for _ in range(iters)], warmup=10, rep=50)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    torch.npu.synchronize()
    t_graph = do_bench(lambda: [graph.replay() for _ in range(iters)], warmup=10, rep=50)

    o.zero_()
    x_grad.zero_()
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    ref_x_grad = o_grad.float().sum(dim=1).to(torch.bfloat16)
    correct = torch.equal(o, x_exp.contiguous()) and torch.equal(x_grad, ref_x_grad)

    return {
        "t_loop_ms": t_loop,
        "t_graph_ms": t_graph,
        "ms_per_iter_loop": t_loop * 1e3 / iters,
        "ms_per_iter_graph": t_graph * 1e3 / iters,
        "speedup": t_loop / t_graph,
        "correct": correct,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, nargs="*", default=None, help="indices into BENCH_CASES")
    parser.add_argument(
        "--graph",
        action="store_true",
        help="also compare python-loop vs NPU Graph replay for the 4-kernel sequence",
    )
    args = parser.parse_args()

    cases = BENCH_CASES if args.cases is None else [BENCH_CASES[i] for i in args.cases]

    correctness_spot_check()

    bw_peak = measure_bw_peak()
    print(f"measured copy peak bandwidth: {bw_peak:.1f} GB/s")

    print("\nfwd: tilelang vs aclnn Expand/copy (accept: tl <= aclnn/0.6)")
    for n, mhc, h in cases:
        r = bench_fwd(n, mhc, h)
        ok = r["t_tl_ms"] <= r["t_aclnn_ms"] / 0.6
        print(
            f"  n={n:5d} mhc={mhc} h={h:5d}: tl={r['t_tl_ms']:.4f}ms "
            f"aclnn={r['t_aclnn_ms']:.4f}ms speedup={r['speedup']:.2f}x "
            f"bw={r['bw_gbs']:.0f}GB/s {'OK' if ok else 'FAIL'}"
        )

    print("\nbwd: tilelang vs aclnn ReduceSum (accept: tl <= aclnn/0.6)")
    for n, mhc, h in cases:
        r = bench_bwd(n, mhc, h)
        ok = r["t_tl_ms"] <= r["t_aclnn_ms"] / 0.6
        print(
            f"  n={n:5d} mhc={mhc} h={h:5d}: tl={r['t_tl_ms']:.4f}ms "
            f"aclnn={r['t_aclnn_ms']:.4f}ms speedup={r['speedup']:.2f}x "
            f"bw={r['bw_gbs']:.0f}GB/s {'OK' if ok else 'FAIL'}"
        )

    if args.graph:
        n, mhc, h = cases[0]
        r = bench_npu_graph(n, mhc, h)
        print(f"\ngraph vs loop (4-kernel sequence x20, n={n} mhc={mhc} h={h}):")
        print(
            f"  python loop: {r['t_loop_ms'] * 1e3:.0f}us total, {r['ms_per_iter_loop']:.0f}us/iter | "
            f"graph replay: {r['t_graph_ms'] * 1e3:.0f}us total, {r['ms_per_iter_graph']:.0f}us/iter | "
            f"speedup={r['speedup']:.2f}x | bit-exact={r['correct']}"
        )

    print("Kernel Output Match!")


if __name__ == "__main__":
    main()
