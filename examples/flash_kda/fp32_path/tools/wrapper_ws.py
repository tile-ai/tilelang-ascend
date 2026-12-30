"""Host wrapper that runs flash_kda_kernel and returns (out, final_state, all workspaces)."""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # examples/flash_kda
import flash_kda as fk  # noqa: E402


def run_ws(q, k, v, g, beta, scale, A_log, dt_bias, lb=-5.0, h0=None):
    T_total, H, D = q.shape[1], q.shape[2], q.shape[3]
    cu = torch.tensor([0, T_total], dtype=torch.int32)
    dev = q.device
    N, BT = 1, 16
    h0 = h0.to(dev)
    out_k = torch.zeros(T_total, H, D, dtype=torch.bfloat16, device=dev)
    fs_k = torch.zeros(N, H, D, D, dtype=torch.bfloat16, device=dev)
    ws = dict(
        ws_ops=torch.full((N, H, 4, BT, D), float("nan"), dtype=torch.bfloat16, device=dev),
        ws_S=torch.full((N, H, D, D), float("nan"), dtype=torch.bfloat16, device=dev),
        ws_lm=torch.full((N, H, 2, BT, BT), float("nan"), dtype=torch.float32, device=dev),
        ws_mqk=torch.full((N, H, BT, BT), float("nan"), dtype=torch.bfloat16, device=dev),
        ws_inv=torch.full((N, H, BT, BT), float("nan"), dtype=torch.bfloat16, device=dev),
        ws_rhs=torch.full((N, H, BT, D), float("nan"), dtype=torch.bfloat16, device=dev),
        ws_u=torch.full((N, H, BT, D), float("nan"), dtype=torch.bfloat16, device=dev),
        ws_vp=torch.full((N, H, BT, D), float("nan"), dtype=torch.float32, device=dev),
        ws_out=torch.full((N, H, BT, D), float("nan"), dtype=torch.float32, device=dev),
        ws_delta=torch.full((N, H, D, D), float("nan"), dtype=torch.float32, device=dev),
    )
    ker = fk.flash_kda_kernel(N, H, T_total, 1, D=D, BT=BT, scale=scale, lower_bound=lb)
    ker(
        h0,
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        g.squeeze(0),
        beta.squeeze(0),
        A_log.to(dev),
        dt_bias.to(dev),
        cu.to(dev),
        out_k,
        fs_k,
        ws["ws_ops"],
        ws["ws_S"],
        ws["ws_lm"],
        ws["ws_mqk"],
        ws["ws_inv"],
        ws["ws_rhs"],
        ws["ws_u"],
        ws["ws_vp"],
        ws["ws_out"],
        ws["ws_delta"],
    )
    torch.npu.synchronize()
    return out_k, fs_k, ws
