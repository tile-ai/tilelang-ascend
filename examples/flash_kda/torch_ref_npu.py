"""NPU/CPU-runnable adaptation of MoonshotAI/FlashKDA tests/torch_ref.py.

Ported from the 2026-10-26 master revision (fp32 state carry, fused output
GEMM, fp32 residual path). Substitutions are math-equivalent; CUDA
bit-exactness machinery replaced for NPU portability:

  official (master 2026-10-26)             here                          why
  sigmoid_ext (CUDA ex2/rcp.approx)        torch.sigmoid                 no CUDA on NPU host
  fp32_ex2_ftz (torch.special.exp2 + FTZ)  torch.exp(x * LN2) + FTZ      exp2 NPU support uncertain
  fp32_fma (fp64 FMA emulation)            plain fp32  c + a * b         Ascend fp64 poorly supported
  l2_normalize_kernel_match (warp          rsqrt(sum(x^2) + 1e-6),       emulates CUDA warp reduction
    tree reduction, D=128 only)            fp32 out as official          order, kernel-irrelevant here
  inv_fwd_subst_16 (8x8 block split +      single fp32 forward          block split mirrors CUDA
    bf16 HMMA merge, mm(out_dtype=))       substitution -> (I+L)^-1     warp layout; out_dtype unsupported
  mm(..., out_dtype=fp32)                  .float() matmuls             ditto

Everything else follows the official line-by-line, including fp32 work_state
carry, the fused single-GEMM output, the fp32 residual path and all bf16
quantization points (L209-213, L224, L226, INV output).

Math-critical lines (where examples/flash_kda/kda_ref.py diverges from
official):
  L219  Mqk = tril(Q_dec @ K_inv^T)        diagonal INCLUDED (write-then-read)
  L221  INV = (I + L)^-1                   plus sign, NOT (I - L)^-1
  L241  state update ends with .t()         write-term transpose ([key,value] -> [value,key])

Device: runs on whatever device the input tensors live on (npu / cpu).
"""
import torch

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def fp32_ex2_ftz(x):
    """2^x in fp32 with flush-to-zero (official: torch.special.exp2 + FTZ)."""
    if x.dtype == torch.float16:
        x = x.to(torch.float32)
    ret = torch.exp(x * LN2)
    ret = torch.where(ret.abs() < torch.finfo(torch.float32).tiny,
                      torch.zeros_like(ret), ret)
    return ret


def fp32_fma(c, a, b):
    """Official emulates a fused multiply-add via fp64; NPU fp64 is weak."""
    return c + a * b


def l2_normalize(x):
    """Official emulates the CUDA warp-shuffle reduction order; math-equal rsqrt.
    Returns fp32, matching the official revision."""
    x_f32 = x.float()
    inv_norm = torch.rsqrt(x_f32.pow(2).sum(-1, keepdim=True) + 1e-6)
    return x_f32 * inv_norm


def inv_fwd_subst_16(L):
    """(I + L)^-1 for strictly-lower fp32 L [16, 16]; bf16 out (as official).

    Official splits into two 8x8 diagonal blocks + a bf16 HMMA merge to
    mirror its CUDA warp layout; a single fp32 forward substitution is
    mathematically identical and used here instead.
    """
    n = L.shape[-1]
    X = torch.zeros_like(L)
    idx = torch.arange(n, device=L.device)
    X[idx, idx] = 1.0
    for i in range(1, n):
        X[i, :i] = -(L[i, :i] @ X[:i, :i])
    return X.to(torch.bfloat16)


def torch_ref(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound,
              initial_state=None, final_state=None, cu_seqlens=None):
    """Chunked KDA forward reference, official master (2026-10-26) math.

    Same interface as official: [B, T, H, D] inputs, preallocated `out`,
    cu_seqlens varlen support, fp32 state carry with bf16 MMA views.
    """
    assert q.dim() == 4, f"Expected 4D input [B, T, H, D], got {q.dim()}D"
    B = q.shape[0]
    # keep small tensors on the input device: cross-device add hangs on torch_npu
    device = q.device
    if A_log is not None:
        A_log = A_log.to(device)
    if dt_bias is not None:
        dt_bias = dt_bias.to(device)
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.to(device)
    if cu_seqlens is not None:
        assert B == 1, f"B must be 1 when cu_seqlens is provided, got B={B}"
    # [official L145-150] flatten to [B*T, H, D] for varlen handling
    q = q.reshape(-1, *q.shape[2:])
    k = k.reshape(-1, *k.shape[2:])
    v = v.reshape(-1, *v.shape[2:])
    g = g.reshape(-1, *g.shape[2:])
    beta = beta.reshape(-1, *beta.shape[2:])
    out = out.reshape(-1, *out.shape[2:])
    if B > 1:
        T_seq = q.shape[0] // B
        cu_seqlens = torch.arange(0, B * T_seq + 1, T_seq, dtype=torch.long,
                                  device=q.device)
    _, H, D = q.shape
    CHUNK = 16
    device = q.device
    output_scale = torch.tensor(scale, dtype=torch.float32, device=device)

    q = l2_normalize(q)
    k = l2_normalize(k)

    if A_log is not None:
        assert dt_bias is not None
        assert A_log.dtype == torch.float32
        assert g.dtype == torch.bfloat16
        assert dt_bias.dtype == torch.float32
        # [official L167-170] gate activation; kernel computes in exp2 space,
        # hence the LOG2E factors -- numerically equals lower_bound*sigmoid(e^A_log*(g+b))
        g = g.to(torch.float32) + dt_bias.unsqueeze(0)
        a_log_exp = fp32_ex2_ftz(A_log * LOG2E).unsqueeze(0).unsqueeze(-1)
        scale = lower_bound * LOG2E
        g = scale * torch.sigmoid(a_log_exp * g)

    if cu_seqlens is None:
        T = q.shape[0]
        cu_seqlens = torch.tensor([0, T], dtype=torch.long, device=device)

    N = len(cu_seqlens) - 1

    # [official L179] fp32 state carry: state lives in fp32, cast to bf16 per GEMM
    if initial_state is not None:
        work_state = initial_state.to(torch.float32).clone()
    else:
        work_state = torch.zeros(N, H, D, D, dtype=torch.float32, device=device)

    for seq_idx in range(N):
        bos = cu_seqlens[seq_idx].item()
        eos = cu_seqlens[seq_idx + 1].item()
        seq_len = eos - bos
        n_chunks = (seq_len + CHUNK - 1) // CHUNK

        for chunk_idx in range(n_chunks):
            t0 = bos + chunk_idx * CHUNK
            actual_len = min(CHUNK, eos - t0)

            for h in range(H):
                # zero-padded chunk (padding rows carry k=0 / beta=0, harmless)
                g_chunk = torch.zeros(CHUNK, D, dtype=g.dtype, device=device)
                q_chunk = torch.zeros(CHUNK, D, dtype=q.dtype, device=device)
                k_chunk = torch.zeros(CHUNK, D, dtype=k.dtype, device=device)
                v_chunk = torch.zeros(CHUNK, D, dtype=v.dtype, device=device)
                beta_chunk = torch.zeros(CHUNK, dtype=beta.dtype, device=device)

                g_chunk[:actual_len] = g[t0:t0 + actual_len, h, :]
                q_chunk[:actual_len] = q[t0:t0 + actual_len, h, :]
                k_chunk[:actual_len] = k[t0:t0 + actual_len, h, :]
                v_chunk[:actual_len] = v[t0:t0 + actual_len, h, :]
                beta_chunk[:actual_len] = beta[t0:t0 + actual_len, h]

                # [3.2] decay factors: row (write-side) / column (read-side) split
                g_cumsum = g_chunk.cumsum(dim=0)
                g_total = g_cumsum[-1:]
                decay = fp32_ex2_ftz(g_cumsum)
                k_decayed = (k_chunk * decay).to(torch.bfloat16)
                q_decayed = (q_chunk * decay * output_scale).to(torch.bfloat16)
                k_inv_fp32 = k_chunk * fp32_ex2_ftz(-g_cumsum)
                k_inv = k_inv_fp32.to(torch.bfloat16)
                k_restored = (k_inv_fp32 * fp32_ex2_ftz(g_total)).to(torch.bfloat16)

                # [3.3] coupling matrix raw material (fp32 accumulate)
                L = k_decayed.float() @ k_inv.t().float()
                Mqk = torch.matmul(q_decayed, k_inv.t())

                beta_activated = torch.sigmoid(beta_chunk.to(torch.float32))
                # [math-critical] strictly-lower, row-scaled by beta
                L = torch.tril(L, diagonal=-1) * beta_activated.unsqueeze(-1)
                # [math-critical] diagonal INCLUDED = write-then-read
                Mqk = torch.tril(Mqk)

                # [math-critical] (I + L)^-1, NOT (I - L)^-1
                INV = inv_fwd_subst_16(L)

                state_slice = work_state[seq_idx, h]
                state_bf16 = state_slice.to(torch.bfloat16)
                # [3.3] rhs: prediction against the *chunk-start* state only
                residual = v_chunk.float() - k_decayed.float() @ state_bf16.t().float()
                v_chunk = (residual * beta_activated.unsqueeze(-1)).to(torch.bfloat16)

                U = torch.matmul(INV, v_chunk)
                # [3.4] output: q_dec @ S^T + Mqk @ U, fused into one GEMM
                # (a single fp32 accumulation path, as official)
                _out = (torch.cat([q_decayed, Mqk], dim=1).float()
                        @ torch.cat([state_bf16.t(), U], dim=0).float())

                # [3.4] state patch (key,value layout; transposed back below)
                delta_s = k_restored.t().float() @ U.float()

                g_total_exp = fp32_ex2_ftz(g_total)
                g_total_exp = g_total_exp.squeeze(0).unsqueeze(-1)
                # [math-critical] final .t() puts the patch into [value,key] layout
                work_state[seq_idx, h] = (
                    delta_s + state_slice.t() * g_total_exp
                ).t()

                out[t0:t0 + actual_len, h] = _out[:actual_len]

    if final_state is not None:
        final_state.copy_(work_state)


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_check import kda_sequential, make_inputs

    def pick_device():
        try:
            import torch_npu  # noqa: F401
            if torch.npu.is_available():
                return torch.device("npu")
        except ImportError:
            pass
        return torch.device("cpu")

    def rel_err(x, y):
        x, y = x.float().cpu(), y.float().cpu()
        return ((x - y).norm() / (y.norm() + 1e-12)).item()

    device = pick_device()
    print("device:", device)

    for tag, with_state in [("T=128, non-symmetric h0", True),
                            ("T=128, zero h0", False)]:
        q, k, v, g, beta, scale, A_log, dt_bias, lb, h0 = make_inputs(
            with_state=with_state, device=device)
        out_seq, fs_seq = kda_sequential(
            q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), scale, A_log,
            dt_bias, lb, initial_state=h0.cpu() if h0 is not None else None)
        out = torch.empty_like(v)
        fs = torch.zeros_like(h0) if h0 is not None else None
        torch_ref(q, k, v, g, beta, scale, out, A_log, dt_bias, lb,
                  initial_state=h0, final_state=fs)
        print(f"[{tag}] out rel_err = {rel_err(out, out_seq):.3e}"
              + (f"   final_state rel_err = {rel_err(fs, fs_seq):.3e}"
                 if fs is not None else ""))

    # varlen case
    T, H, D = 100, 2, 128
    torch.manual_seed(3)
    cu = torch.tensor([0, 37, T], dtype=torch.long)
    q = torch.nn.functional.normalize(torch.randn(1, T, H, D), p=2, dim=-1).to(torch.bfloat16).to(device)
    k = torch.nn.functional.normalize(torch.randn(1, T, H, D), p=2, dim=-1).to(torch.bfloat16).to(device)
    v = torch.randn(1, T, H, D, dtype=torch.bfloat16, device=device)
    g = torch.randn(1, T, H, D, dtype=torch.bfloat16, device=device)
    beta = torch.randn(1, T, H, dtype=torch.bfloat16, device=device)
    A_log = torch.rand(H, dtype=torch.float32)
    dt_bias = torch.rand(H, D, dtype=torch.float32)
    scale, lb = 1.0 / (D ** 0.5), -5.0
    h0 = torch.randn(2, H, D, D).to(torch.bfloat16).to(device)
    out_seq, fs_seq = kda_sequential(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(),
                                     scale, A_log, dt_bias, lb,
                                     initial_state=h0.cpu(), cu_seqlens=cu)
    out = torch.empty_like(v)
    fs = torch.zeros_like(h0)
    torch_ref(q, k, v, g, beta, scale, out, A_log, dt_bias, lb,
              initial_state=h0, final_state=fs, cu_seqlens=cu)
    print(f"[varlen cu=[0,37,100]] out rel_err = {rel_err(out, out_seq):.3e}"
          f"   final_state rel_err = {rel_err(fs, fs_seq):.3e}")
