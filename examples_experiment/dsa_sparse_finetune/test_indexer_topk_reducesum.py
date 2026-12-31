"""Accuracy test for the indexer_topk_reducesum example.

Compares both outputs (TopkIndices + ReduceSum) against the PyTorch golden
(ref_index_score) on the canonical shape B=1, S=2048, H=64, D=128, topk=64,
bf16, offsets=[0, 2048], seed 42:
- inputs and the golden run on Ascend NPU (.npu())
- torch.einsum("ahk,bk->ahb") expresses the q-k head contraction
  (single-letter axes, same contraction semantics)
- error helpers: get_abs_err (abs max) / get_err_ratio (relative RMS)
- per-token diagnostics are aggregated into summary statistics (global abs
  err / err ratio, total and min per-token index-intersection ratio)
- the TopkIndices gate uses the set-intersection ratio over the positive
  score domain (>= 0.99): near-tie rank swaps between adjacent topk
  positions are absorbed by the set-intersection metric
"""

import math
import sys

import pytest
import torch
import torch.nn.functional as F

from indexer_topk_reducesum import (
    _fast_gate_ok,
    _generic_gate_ok,
    indexer_topk_reducesum_interface,
)

ERR_RATIO_MAX = 1e-2
ABS_ERR_MAX = 1e-3
IDX_MATCH_RATIO_MIN = 0.99


def get_abs_err(y, x):
    x = x.to(torch.float32)
    y = y.to(torch.float32)
    return (x - y).flatten().abs().max().item()


def get_err_ratio(y, x):
    x = x.to(torch.float32)
    y = y.to(torch.float32)
    err = (x - y).flatten().square().mean().sqrt().item()
    base = (x).flatten().square().mean().sqrt().item()
    return err / base


def check_tolerance(abs_err, err_ratio, idx_match_ratio, scores_finite=True):
    """NaN-safe golden tolerance gate (non-finite metrics or output fail)."""
    if not scores_finite:
        return False
    if not (math.isfinite(abs_err) and math.isfinite(err_ratio)):
        return False
    return err_ratio <= ERR_RATIO_MAX and abs_err <= ABS_ERR_MAX and idx_match_ratio >= IDX_MATCH_RATIO_MIN


def ref_index_score(Q: torch.Tensor, Weights: torch.Tensor, K: torch.Tensor, topk: int, offsets: torch.Tensor):
    # q: [seq_len, heads, dim]; k: [seq_len, dim]; varlen segments per offsets
    all_topk_indices = []
    all_topk_score = []
    for i in range(offsets.shape[0] - 1):
        assert (offsets[i + 1] - offsets[i]).item() >= topk
        q = Q[offsets[i] : offsets[i + 1]]
        weights = Weights[offsets[i] : offsets[i + 1]]
        k = K[offsets[i] : offsets[i + 1]]
        softmax_scale = q.shape[-1] ** -0.5
        s = q.shape[0]
        mask = (torch.arange(s)[:, None] >= torch.arange(s)[None, :]).to(q.device)
        logits = torch.einsum("ahk,bk->ahb", q, k)
        logits = F.relu(logits)
        logits = (logits * weights.unsqueeze(-1)).sum(dim=-2, dtype=torch.float32) * softmax_scale
        logits = torch.where(mask, logits, float("-inf"))
        topk_logits, topk_indices = torch.topk(logits, k=topk, dim=-1)
        topk_score = F.softmax(topk_logits, dim=-1, dtype=torch.float32)
        all_topk_indices.append(topk_indices)
        all_topk_score.append(topk_score)
    topk_indices = torch.cat(all_topk_indices, dim=0)
    topk_score = torch.cat(all_topk_score, dim=0)
    return topk_indices, topk_score


def run_golden_kernel(
    B=1,
    S=2048,
    H=64,
    D=128,
    topk=64,
):
    torch.manual_seed(42)

    q = torch.randn((S, H, D)).npu().bfloat16()
    weights = torch.randn((S, H)).npu().bfloat16()
    k = torch.randn((S, D)).npu().bfloat16()
    offsets = torch.tensor([0, S], dtype=torch.int32).npu()

    ref_topk_indices, ref_topk_score = ref_index_score(q, weights, k, topk, offsets)

    topk_indices, topk_score = indexer_topk_reducesum_interface(q, weights, k, topk, offsets)

    # finite-value gate (rationale: check_tolerance docstring)
    scores_finite = bool(torch.isfinite(topk_score).all().item())

    # ReduceSum (fp32 softmax scores): golden tolerance check
    abs_err = get_abs_err(ref_topk_score, topk_score)
    err_ratio = get_err_ratio(ref_topk_score, topk_score)
    print(f"ReduceSum err: {abs_err:.6f} ratio: {err_ratio:.6f} finite: {scores_finite}")

    # TopkIndices: set-intersection match over the ref_score > 0 domain,
    # aggregated over all tokens (near-tie rank swaps are absorbed)
    total_ref = 0
    total_matched = 0
    min_ratio = 1.0
    for j in range(S):
        mask = ref_topk_score[j] > 0
        set_ref = set(ref_topk_indices[j][mask].tolist())
        set_trt = set(topk_indices[j][mask].tolist())
        matched = len(set_ref & set_trt)
        total_ref += len(set_ref)
        total_matched += matched
        if len(set_ref) > 0:
            min_ratio = min(min_ratio, matched / len(set_ref))
    idx_match_ratio = total_matched / total_ref if total_ref else 1.0
    print(f"TopkIndices intersection: {total_matched}/{total_ref} = {idx_match_ratio:.6f} (min per-token {min_ratio:.6f})")

    if not check_tolerance(abs_err, err_ratio, idx_match_ratio, scores_finite):
        print(
            f"FAIL: exceeds tolerance (err_ratio <= {ERR_RATIO_MAX:g}, abs_err <= {ABS_ERR_MAX:g}, "
            f"idx_match_ratio >= {IDX_MATCH_RATIO_MIN:g}, finite output required)"
        )
        return False
    print(
        f"PASS: within tolerance (err_ratio <= {ERR_RATIO_MAX:g}, abs_err <= {ABS_ERR_MAX:g}, "
        f"idx_match_ratio >= {IDX_MATCH_RATIO_MIN:g}, finite output required)"
    )
    return True


def test_indexer_topk_reducesum_accuracy() -> None:
    """Pytest entry: assert on run_golden_kernel (its bool return serves script mode)."""
    assert run_golden_kernel(), "output exceeds tolerance (see printed err/ratio)"


def test_l1_budget_gate_model() -> None:
    """Host-side L1 budget model checks (no kernel build)."""
    # canonical shape: the 8-token tier stays eligible
    assert _fast_gate_ok(64, 128, 64, 2048, 8)
    assert _generic_gate_ok(64, 128, 64, 1024, 8)
    # heads=64 x dim=512: QG=8 L1 staging = 557184B > 524032B; QG=4 fits
    assert not _fast_gate_ok(64, 512, 64, 2048, 8)
    assert _fast_gate_ok(64, 512, 64, 2048, 4)
    assert not _generic_gate_ok(64, 512, 64, 1024, 8)
    assert _generic_gate_ok(64, 512, 64, 1024, 4)
    # heads=64 x dim=1024: no fast tier fits L1; generic rescues at QG=2
    assert not _fast_gate_ok(64, 1024, 64, 2048, 4)
    assert not _generic_gate_ok(64, 1024, 64, 1024, 4)
    assert _generic_gate_ok(64, 1024, 64, 1024, 2)


def test_indexer_topk_reducesum_l1_dim512_fast() -> None:
    """dim=512 on the L1-demoted fast tier (QG=4)."""
    assert run_golden_kernel(S=2048, H=64, D=512, topk=64), "output exceeds tolerance on the L1-demoted fast path (QG=4)"


def test_indexer_topk_reducesum_l1_dim512_generic() -> None:
    """dim=512 on the L1-demoted generic tier (QG=4, S=4097 > 4096)."""
    assert run_golden_kernel(S=4097, H=64, D=512, topk=64), "output exceeds tolerance on the L1-demoted generic path (QG=4)"


def test_fast_path_rejects_l1_infeasible_dim() -> None:
    """dim=1024 fast rejection: clear ValueError before any kernel build."""
    torch.manual_seed(42)
    S, H, D, topk = 2048, 64, 1024, 64
    q = torch.randn((S, H, D)).npu().bfloat16()
    weights = torch.randn((S, H)).npu().bfloat16()
    k = torch.randn((S, D)).npu().bfloat16()
    offsets = torch.tensor([0, S], dtype=torch.int32).npu()
    with pytest.raises(ValueError, match="L1"):
        indexer_topk_reducesum_interface(q, weights, k, topk, offsets, dispatch="fast")


def test_tolerance_gate_rejects_nan() -> None:
    """NaN metrics + full index match must FAIL the gate."""
    # NaN metrics + full index match must FAIL
    assert not check_tolerance(float("nan"), float("nan"), 1.0)
    # NaN/inf inside the output tensor itself -> must FAIL
    assert not check_tolerance(1e-6, 1e-7, 1.0, scores_finite=False)
    assert not check_tolerance(float("inf"), float("inf"), 1.0)
    # sanity: a genuinely passing configuration still passes
    assert check_tolerance(1e-6, 1e-7, 1.0)
    # genuine threshold violations still fail
    assert not check_tolerance(1e-2, 1e-7, 1.0)  # abs_err over
    assert not check_tolerance(1e-6, 2e-2, 1.0)  # err_ratio over
    assert not check_tolerance(1e-6, 1e-7, 0.9)  # idx_match_ratio under


def test_rejects_non_contiguous_inputs() -> None:
    """Non-contiguous q must be rejected up front with a ValueError."""
    torch.manual_seed(42)
    S, H, D, topk = 256, 64, 128, 64
    q = torch.randn((H, S, D)).npu().bfloat16().transpose(0, 1)  # [S, H, D] view
    assert not q.is_contiguous()
    weights = torch.randn((S, H)).npu().bfloat16()
    k = torch.randn((S, D)).npu().bfloat16()
    offsets = torch.tensor([0, S], dtype=torch.int32).npu()
    with pytest.raises(ValueError, match="contiguous"):
        indexer_topk_reducesum_interface(q, weights, k, topk, offsets)
    # the explicit .contiguous() materialization is accepted
    topk_indices, topk_score = indexer_topk_reducesum_interface(q.contiguous(), weights, k, topk, offsets)
    assert topk_indices.shape == (S, topk) and topk_score.shape == (S, topk)


if __name__ == "__main__":
    success = run_golden_kernel()
    print("Test Passed!" if success else "Test Failed!")
    sys.exit(0 if success else 1)


def test_generic_scale_order_exact_cancellation() -> None:
    """Scale-before-reduce leaves an fp32 residue on exactly-cancelling head
    sums: S=4097 dispatches to the generic path; per-head products are
    [3686400, -6946816, 3260416, 0, ...] (each exactly representable in
    bf16) so the golden head sum is exactly 0, while sum(round(w_h * s))
    leaves 0.03-0.06 and shifts the softmax by ~8e-3."""
    S, H, D, topk = 4097, 8, 128, 16
    q = torch.zeros((S, H, D)).npu().bfloat16()
    q[:, :, 0] = 1.0
    k = torch.zeros((S, D)).npu().bfloat16()
    k[0, 0] = 1.0
    weights = torch.zeros((S, H)).npu().bfloat16()
    w_row = [3686400, -6946816, 3260416] + [0] * (H - 3)
    weights[:] = torch.tensor(w_row).bfloat16()
    offsets = torch.tensor([0, S], dtype=torch.int32).npu()

    ref_idx, ref_score = ref_index_score(q, weights, k, topk, offsets)
    topk_indices, topk_score = indexer_topk_reducesum_interface(q, weights, k, topk, offsets)

    assert torch.isfinite(topk_score).all(), "non-finite scores in the generic path"
    abs_err = get_abs_err(ref_score, topk_score)
    err_ratio = get_err_ratio(ref_score, topk_score)
    total_ref = 0
    total_matched = 0
    for j in range(S):
        mask = ref_score[j] > 0
        set_ref = set(ref_idx[j][mask].tolist())
        set_trt = set(topk_indices[j][mask].tolist())
        total_ref += len(set_ref)
        total_matched += len(set_ref & set_trt)
    idx_match_ratio = total_matched / total_ref if total_ref else 1.0
    print(f"generic scale-order: abs_err={abs_err:.6f} ratio={err_ratio:.6f} idx={idx_match_ratio:.4f}")
    assert check_tolerance(abs_err, err_ratio, idx_match_ratio), f"scale-order residue: abs_err={abs_err:.6f} (threshold {ABS_ERR_MAX:g})"


@pytest.mark.parametrize("backend", ["ascendc", "pto"])
@pytest.mark.parametrize("H", [8, 16, 24, 32, 40, 48, 56, 64])
def test_all_heads_generic_precision(H, backend) -> None:
    """Every legal heads value (H % 8 == 0, 8 <= H <= 64) passes golden on
    the generic path (S=4097 > 4096), on both backends — covers the AscendC
    head zero-padding (H=8->16, 24->32, 40->48, 56->64) and the PTO native
    path for all H."""
    torch.manual_seed(42 + H)
    S, D, topk = 4097, 128, 16
    q = torch.randn((S, H, D)).npu().bfloat16()
    weights = torch.randn((S, H)).npu().bfloat16()
    k = torch.randn((S, D)).npu().bfloat16()
    offsets = torch.tensor([0, S], dtype=torch.int32).npu()
    ref_idx, ref_score = ref_index_score(q, weights, k, topk, offsets)
    topk_indices, topk_score = indexer_topk_reducesum_interface(q, weights, k, topk, offsets, backend=backend)
    assert torch.isfinite(topk_score).all(), f"non-finite at H={H} backend={backend}"
    abs_err = get_abs_err(ref_score, topk_score)
    err_ratio = get_err_ratio(ref_score, topk_score)
    total_ref = 0
    total_matched = 0
    for j in range(S):
        mask = ref_score[j] > 0
        set_ref = set(ref_idx[j][mask].tolist())
        set_trt = set(topk_indices[j][mask].tolist())
        total_ref += len(set_ref)
        total_matched += len(set_ref & set_trt)
    idx_match_ratio = total_matched / total_ref if total_ref else 1.0
    print(f"H={H} backend={backend}: abs_err={abs_err:.6f} ratio={err_ratio:.6f} idx={idx_match_ratio:.4f}")
    assert check_tolerance(abs_err, err_ratio, idx_match_ratio), f"H={H} backend={backend}: abs_err={abs_err:.6f} exceeds {ABS_ERR_MAX:g}"
