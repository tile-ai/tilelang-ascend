"""Is the kernel less precise than the chunked reference, or just different? Compare both to fp64.

For each case: err(kernel, fp64), err(chunked golden, fp64), err(kernel, chunked golden).
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # examples/flash_kda
sys.path.insert(0, HERE)
import test_fp32_state as t  # noqa: E402

if __name__ == "__main__":
    dev = torch.device("npu")
    names = sys.argv[1:] or ["g-8_biaszero", "g-8_biasrand", "g-4_biasrand", "g0_biaszero", "g8_biasrand"]
    for name in names:
        kw = dict(t.OFFICIAL_12_KW)[name]
        case = t.base_case(8192, 4, seed=[n for n, _ in t.OFFICIAL_12_KW].index(name) + 1, h0="randn", **kw)
        out_k, fs_k = t.run_kernel(case, dev)
        out_g, fs_g = t.run_golden(case, dev)
        h0 = case["h0"] if case["h0"] is not None else torch.zeros(1, 4, 128, 128, dtype=torch.bfloat16)
        o64, s64 = t.fp64_sequential(
            case["q"], case["k"], case["v"], case["g"], case["beta"], case["scale"], case["A_log"], case["dt_bias"], case["lb"], h0
        )
        print(
            f"[{name:16s}] kernel vs fp64: out={t.err_ratio(out_k, o64):.3e} fs={t.err_ratio(fs_k, s64):.3e} | "
            f"chunked golden vs fp64: out={t.err_ratio(out_g, o64):.3e} fs={t.err_ratio(fs_g, s64):.3e} | "
            f"kernel vs chunked golden: out={t.err_ratio(out_k, out_g):.3e} fs={t.err_ratio(fs_k, fs_g):.3e}"
        )
