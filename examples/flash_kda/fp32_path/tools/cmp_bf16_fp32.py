"""Run the HEAD (bf16 ws_delta, no mte3->v / fix->mte2 syncs) kernel and the fixed kernel on the same cases.

usage: python cmp_bf16_fp32.py [official] [cancel]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # examples/flash_kda
sys.path.insert(0, HERE)
import torch
import test_fp32_state as t
import flash_kda_bf16_head as bf16
import flash_kda as fp32


def run(name, case, device):
    out_g, fs_g = t.run_golden(case, device)
    res = {}
    for tag, mod in (("bf16_delta(HEAD)", bf16), ("fp32_delta(fixed)", fp32)):
        t.fk = mod
        out_k, fs_k = t.run_kernel(case, device)
        res[tag] = (t.err_ratio(out_k, out_g), t.err_ratio(fs_k, fs_g), t.rms(fs_g))
    print(
        f"[{name}] |golden fs|={res['fp32_delta(fixed)'][2]:.3e}  "
        + "  ".join(f"{k}: out={v[0]:.4e} fs={v[1]:.4e}" for k, v in res.items())
    )


if __name__ == "__main__":
    dev = torch.device("npu")
    which = sys.argv[1:] or ["official"]
    if "official" in which:
        for name, kw in t.OFFICIAL_12_KW:
            run(
                f"official_{name}_T8192_H4",
                t.base_case(8192, 4, seed=[n for n, _ in t.OFFICIAL_12_KW].index(name) + 1, h0="randn", **kw),
                dev,
            )
    if "cancel" in which:
        run("cancellation", t.cancellation_case(), dev)
