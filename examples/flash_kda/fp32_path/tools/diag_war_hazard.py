"""Real-kernel A/B of the G7 state-increment WAR hazard (the earlier "FP32 path anomaly").

Variant A  = examples/flash_kda/flash_kda.py as committed (fp32 ws_delta, V->MTE2 event before
             the fp32 quarter buffer `dh` is refilled).
Variant B  = same source with that event deleted (the earlier fp32 attempt): MTE2 may overwrite
             `dh` while the previous add is still reading it, so the first quarter of each AIV
             receives the second quarter's data.
Zero h0 + single chunk (T=16): golden final_state == golden increment, so the per-quarter
breakdown shows exactly which rows were corrupted.
"""

import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # examples/flash_kda
from torch_ref_npu import torch_ref  # noqa: E402
import flash_kda as fixed  # noqa: E402

WAR_SYNC = """                        T.set_flag("v", "mte2", 1)
                        T.wait_flag("v", "mte2", 1)
"""
src = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "flash_kda.py")).read()
assert WAR_SYNC in src, "V->MTE2 event not found in flash_kda.py"
tmp = tempfile.mkdtemp()
open(os.path.join(tmp, "flash_kda_war.py"), "w").write(src.replace(WAR_SYNC, ""))
sys.path.insert(0, tmp)
import flash_kda_war as war  # noqa: E402


def err_ratio(a, b):
    a = a.detach().float().cpu()
    b = b.detach().float().cpu()
    return (a - b).flatten().square().mean().sqrt().item() / (b.flatten().square().mean().sqrt().item() + 1e-8)


def run(mod, inputs, dev):
    q, k, v, g, beta, A_log, dt_bias, scale = inputs
    out, fs = mod.flash_kda_fwd(
        q.to(dev),
        k.to(dev),
        v.to(dev),
        g.to(dev),
        beta.to(dev),
        scale,
        A_log.to(dev),
        dt_bias.to(dev),
        -5.0,
        initial_state=None,
        final_state=None,
    )
    torch.npu.synchronize()
    return out, fs


if __name__ == "__main__":
    dev = torch.device("npu")
    torch.manual_seed(0)
    T, H, D = 16, 1, 128
    q = torch.nn.functional.normalize(torch.randn(1, T, H, D), p=2, dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, T, H, D), p=2, dim=-1).to(torch.bfloat16)
    v, g = torch.randn(1, T, H, D, dtype=torch.bfloat16), torch.randn(1, T, H, D, dtype=torch.bfloat16)
    beta = torch.randn(1, T, H, dtype=torch.bfloat16)
    A_log, dt_bias = torch.rand(H, dtype=torch.float32), torch.rand(H, D, dtype=torch.float32)
    scale = 1.0 / (D**0.5)
    inputs = (q, k, v, g, beta, A_log, dt_bias, scale)
    out_g = torch.empty_like(q)
    fs_g = torch.zeros(1, H, D, D, dtype=torch.bfloat16)
    torch_ref(*[t.to(dev) for t in inputs[:5]], scale, out_g, A_log.to(dev), dt_bias.to(dev), -5.0, initial_state=None, final_state=fs_g)
    golden = fs_g.float().cpu()[0, 0]
    for tag, mod in (("A: fp32 delta + V->MTE2 event (committed)", fixed), ("B: same without the event (earlier attempt)", war)):
        _, fs = run(mod, inputs, dev)
        fs = fs.float().cpu()[0, 0]
        quarters = "  ".join(f"q{qi}={err_ratio(fs[qi * 32 : (qi + 1) * 32], golden[qi * 32 : (qi + 1) * 32]):.3e}" for qi in range(4))
        print(
            f"{tag}\n    final_state err vs golden = {err_ratio(fs, golden):.3e}   per quarter: {quarters}   fs[0,0]={fs[0, 0].item():.6f}"
        )
