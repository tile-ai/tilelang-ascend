"""Stability of long multi-head cases: repeated runs of the current kernel, counting NaN/Inf runs
and the run-to-run spread of the precision (vs the chunked golden), plus optional HEAD comparison.

These shapes produced intermittent NaN before the mte3->v (buf16[0] WAR) and fix->mte2 (ws_u)
events were added.

usage: python stress_nan.py [reps=50] [--head N]   (HEAD comparison runs, default 5)
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # examples/flash_kda
sys.path.insert(0, HERE)
import flash_kda as fp32  # noqa: E402
import flash_kda_bf16_head as bf16  # noqa: E402
import test_fp32_state as t  # noqa: E402

CASES = [
    ("H8_g0_T8192", dict(T=8192, H=8, g_mode="0", bias_mode="zero")),
    ("H8_g8_T8192", dict(T=8192, H=8, g_mode="8", bias_mode="zero")),
    ("H4_g-8_T8192", dict(T=8192, H=4, g_mode="-8", bias_mode="zero")),
    ("H16_g-8_T8192", dict(T=8192, H=16, g_mode="-8", bias_mode="rand")),
    ("H3_varlen", dict(T=0, H=3, g_mode="randn", bias_mode="rand", seqlens=[1024, 2047, 4096])),
]


def run(tag, mod, reps):
    dev = torch.device("npu")
    t.fk = mod
    for name, kw in CASES:
        case = t.base_case(seed=1, h0="randn", **kw)
        out_g, fs_g = t.run_golden(case, dev)
        nan_runs, inf_runs, mismatch_runs, eo, eh, nonfinite = 0, 0, 0, [], [], []
        ref = None
        for _ in range(reps):
            out_k, fs_k = t.run_kernel(case, dev)
            n_nan = int(torch.isnan(out_k.float()).sum() + torch.isnan(fs_k.float()).sum())
            n_inf = int(torch.isinf(out_k.float()).sum() + torch.isinf(fs_k.float()).sum())
            nan_runs += int(n_nan > 0)
            inf_runs += int(n_inf > 0)
            nonfinite.append(n_nan + n_inf)
            if ref is None:
                ref = (out_k.clone(), fs_k.clone())
            elif not (torch.equal(out_k, ref[0]) and torch.equal(fs_k, ref[1])):
                mismatch_runs += 1
            if n_nan + n_inf == 0:
                eo.append(t.err_ratio(out_k, out_g))
                eh.append(t.err_ratio(fs_k, fs_g))
        if eo:
            prec = f"out err [{min(eo):.3e}, {max(eo):.3e}]  final_state err [{min(eh):.3e}, {max(eh):.3e}]"
        else:
            prec = "no finite run"
        print(
            f"{tag:14s} {name:14s} NaN runs {nan_runs}/{reps}  Inf runs {inf_runs}/{reps}  non-finite elems max {max(nonfinite)}  run-to-run bit-mismatch {mismatch_runs}/{reps - 1}  {prec}"
        )


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 50
    head = int(sys.argv[sys.argv.index("--head") + 1]) if "--head" in sys.argv else 5
    run("current", fp32, reps)
    if head:
        run("reviewed commit", bf16, head)
