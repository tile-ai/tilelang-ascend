"""Performance regression: bf16 ws_delta (reviewed commit) vs fp32 ws_delta (current kernel).

Two configurations, both applied identically to the two versions:
  A) bench.py default : wall clock around `flash_kda_fwd` (host allocation + launch + sync),
                       warmup 3, repeats 10 -- the configuration used in benchmark.md.
  B) kernel-only      : compiled kernel launched back-to-back with pre-allocated workspaces,
                       warmup 10, repeats 50 -- isolates device time.
Reports mean / median / std / min / max.

usage: python perf_regression.py [--warmup 10] [--repeat 50] [--bench-warmup 3] [--bench-repeat 10]
"""

import argparse
import math
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # examples/flash_kda
sys.path.insert(0, HERE)
import flash_kda_bf16_head as bf16  # noqa: E402
import flash_kda as fp32  # noqa: E402

D, BT = 128, 16
SHAPES = [(128, 2), (512, 8), (1024, 16), (2048, 32), (8192, 96)]


def make_inputs(T, H, dev, seed=42):
    torch.manual_seed(seed)
    q = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    k = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    v = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    g = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    beta = torch.randn(1, T, H).to(torch.bfloat16).to(dev)
    A_log = torch.rand(H, dtype=torch.float32).to(dev)
    dt_bias = torch.rand(H, D, dtype=torch.float32).to(dev)
    h0 = torch.randn(1, H, D, D).to(torch.bfloat16).to(dev)
    return q, k, v, g, beta, A_log, dt_bias, h0


def stats(times):
    us = [t * 1e6 for t in times]
    return f"mean={statistics.mean(us):9.1f} median={statistics.median(us):9.1f} std={statistics.pstdev(us):7.1f} min={min(us):9.1f} max={max(us):9.1f}"


def bench_default(mod, inputs, dev, warmup, repeat):
    """bench.py's configuration: wall clock around the host wrapper."""
    q, k, v, g, beta, A_log, dt_bias, h0 = inputs
    scale = 1.0 / math.sqrt(D)
    for _ in range(warmup):
        mod.flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, -5.0, initial_state=h0)
    torch.npu.synchronize()
    times = []
    for _ in range(repeat):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        mod.flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, -5.0, initial_state=h0)
        torch.npu.synchronize()
        times.append(time.perf_counter() - t0)
    return times


def build_kernel_only(mod, T, H, dev, inputs):
    q, k, v, g, beta, A_log, dt_bias, h0 = inputs
    scale = 1.0 / math.sqrt(D)
    ws_ops = torch.empty(1, H, 4, BT, D, dtype=torch.bfloat16, device=dev)
    ws_S = torch.empty(1, H, D, D, dtype=torch.bfloat16, device=dev)
    ws_lm = torch.empty(1, H, 2, BT, BT, dtype=torch.float32, device=dev)
    ws_mqk = torch.empty(1, H, BT, BT, dtype=torch.bfloat16, device=dev)
    ws_inv = torch.empty(1, H, BT, BT, dtype=torch.bfloat16, device=dev)
    ws_rhs = torch.empty(1, H, BT, D, dtype=torch.bfloat16, device=dev)
    ws_u = torch.empty(1, H, BT, D, dtype=torch.bfloat16, device=dev)
    ws_vp = torch.empty(1, H, BT, D, dtype=torch.float32, device=dev)
    ws_out = torch.empty(1, H, BT, D, dtype=torch.float32, device=dev)
    ws_delta = torch.empty(1, H, D, D, dtype=torch.bfloat16 if mod is bf16 else torch.float32, device=dev)
    out = torch.zeros(T, H, D, dtype=torch.bfloat16, device=dev)
    fs = torch.zeros(1, H, D, D, dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    ker = mod.flash_kda_kernel(1, H, T, (T + BT - 1) // BT, D=D, BT=BT, scale=scale, lower_bound=-5.0)
    args = (
        h0,
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        g.squeeze(0),
        beta.squeeze(0),
        A_log,
        dt_bias,
        cu,
        out,
        fs,
        ws_ops,
        ws_S,
        ws_lm,
        ws_mqk,
        ws_inv,
        ws_rhs,
        ws_u,
        ws_vp,
        ws_out,
        ws_delta,
    )

    def launch():
        ker(*args)

    return launch


def bench_kernel_only(launch, warmup, repeat):
    for _ in range(warmup):
        launch()
    torch.npu.synchronize()
    times = []
    for _ in range(repeat):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        launch()
        torch.npu.synchronize()
        times.append(time.perf_counter() - t0)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=50)
    ap.add_argument("--bench-warmup", type=int, default=3)
    ap.add_argument("--bench-repeat", type=int, default=10)
    args = ap.parse_args()
    dev = torch.device("npu")
    versions = (("bf16 ws_delta (reviewed commit)", bf16), ("fp32 ws_delta (current)", fp32))
    for cfg, fn in (
        (
            f"A) bench.py default: wall clock, warmup {args.bench_warmup}, repeats {args.bench_repeat}",
            lambda mod, inp: bench_default(mod, inp[2], dev, args.bench_warmup, args.bench_repeat),
        ),
        (
            f"B) kernel-only: warmup {args.warmup}, repeats {args.repeat}",
            lambda mod, inp: bench_kernel_only(build_kernel_only(mod, inp[0], inp[1], dev, inp[2]), args.warmup, args.repeat),
        ),
    ):
        print(f"\n{cfg}   [us]")
        for T, H in SHAPES:
            inputs = make_inputs(T, H, dev)
            print(f"  T={T:5d} H={H:3d}")
            for name, mod in versions:
                inp = (T, H, inputs)
                times = fn(mod, inp)
                print(f"    {name:32s} {stats(times)}")
    print("\nper-chunk delta-path cost model (per sequence-head):")
    print("  GM FIXPIPE write L0C->GM : bf16 32KB (fp32->bf16 quant) | fp32 64KB (no quant)")
    print("  GM MTE2 reads per AIV     : bf16 2 x 8KB  = 16KB        | fp32 2 x 16KB = 32KB")
    print("  total GM traffic          : bf16 64KB                   | fp32 128KB")
    print("  vector ops per AIV        : bf16 2 x cast(4096) + 2 x add(4096) | fp32 2 x add(4096)")
    print("  extra events per chunk    : fp32 2 x V->MTE2 (WAR on the reused fp32 quarter buffer);")
    print("                              both versions compared: + mte3->v (V0) and fix->mte2 (C) in the current kernel")
    print("  UB bytes                  : unchanged layout (194976 -> 195040 B with the 64 B all-ones row)")
    print("\nprofiler pipe-utilisation metrics: not collected (torch_npu profiler API mismatch in this environment).")


if __name__ == "__main__":
    main()
