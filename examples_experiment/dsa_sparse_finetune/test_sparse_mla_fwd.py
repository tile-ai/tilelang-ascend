# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Correctness and performance test for the sparse_mla_fwd Ascend kernel."""

import torch
import torch_npu  # noqa: F401  (registers the NPU device)

from sparse_mla_fwd import prepare_token_indices, sparse_mla_fwd_interface


def calculate_tensor_similarity(x, y, name="tensor"):
    """Global similarity score sim = 2<x,y>/(||x||^2+||y||^2): 1 for identical tensors."""
    x, y = x.data.double(), y.data.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        print(f"\033[33mWARNING: {name} all zero\033[0m")
        return 1
    sim = 2 * (x * y).sum() / denominator
    return sim


def assert_tensors_similar(x, y, eps=1e-8, name="tensor", raise_assert=True):
    """Assert similarity via the global score: diff = 1 - sim in [0, eps]."""
    sim = calculate_tensor_similarity(x, y, name)
    diff = 1.0 - sim
    if not (0 <= diff <= eps):
        print(f"\033[31mERROR: {name} similarity check failed, diff={diff:.2e} (threshold={eps:.2e})\033[0m")
        if raise_assert:
            assert False  # noqa: B011


def golden_sparse_mla_fwd_interface(Q, KV, Indices, offsets, sm_scale=None, is_casual=True):
    Q = Q.float()
    KV = KV.float()
    all_o = []
    for i in range(offsets.shape[0] - 1):
        q = Q[None, offsets[i] : offsets[i + 1]]
        kv = KV[None, offsets[i] : offsets[i + 1]]
        indices = Indices[None, offsets[i] : offsets[i + 1]].clone()

        indices = indices.transpose(1, 2)
        b, sq, h, dim_q = q.shape
        b, sk, g, _ = kv.shape

        assert kv.shape[-1] == 576, "you should assign dim otherwise"
        dim = 512
        k = kv
        v = kv[..., :dim]

        b, _, _, dim_v = v.shape
        g_index = g
        h_index = h // g
        compressed_casual_mask = torch.arange(0, sq, dtype=torch.int32, device=Q.device).view(-1, 1) >= torch.arange(
            1 - 1, sk * 1, 1, dtype=torch.int32, device=Q.device
        ).view(1, -1)

        indices[indices > sk] = sk
        mask = q.new_zeros(b, g_index, sq, sk + 1, dtype=torch.bool).scatter(3, indices.long(), 1)
        mask = mask[..., :-1]
        mask = mask & compressed_casual_mask.view(1, 1, sq, sk)
        mask[:, :, : 1 - 1, 0] = True
        mask = mask.view(b, g_index, 1, sq, sk)

        q = q.view(b, sq, g, -1, dim_q)
        score = torch.einsum("bmghd,bngd->bghmn", q, k)
        sm_scale = dim_q**-0.5 if sm_scale is None else sm_scale
        score = score.masked_fill(~mask, float("-inf")).mul(sm_scale)
        p = score.softmax(dim=-1)
        p = p.view(b, g_index, h_index, -1, sq, sk)
        p = p.view(b, g, -1, sq, sk)
        o = torch.einsum("bghmn,bngd->bmghd", p.type(v.dtype), v)
        o = o.reshape(b, sq, h, dim_v)
        all_o.append(o.squeeze(0))
    o = torch.cat(all_o, dim=0)
    return o.to(torch.bfloat16)


def test_sparse_mla_fwd(
    B=1,
    S=4096,
    H=128,
    HKV=1,
    DQK=576,
    DV=512,
    topk=1024,  # 2048 would exceed the first varlen segment (2047)
    dtype=torch.bfloat16,
    check_correctness=True,
    block_I=64,
    num_stages=2,
    threads=256,
):
    torch.random.manual_seed(0)
    q = torch.randn((S, H, DQK), dtype=dtype, device="npu").requires_grad_(True)
    kv = torch.randn((S, HKV, DQK), dtype=dtype, device="npu").requires_grad_(True)
    offsets = torch.tensor([0, S // 2 - 1, S], dtype=torch.int32, device="npu")

    indices = torch.full((S, HKV, topk), S, dtype=torch.int32, device="npu")
    for i in range(offsets.shape[0] - 1):
        seq_len = (offsets[i + 1] - offsets[i]).item()
        assert seq_len >= topk
        for t in range(seq_len):
            for h in range(HKV):
                i_i = torch.randperm(max(1, t))[:topk]
                indices[offsets[i] + t, h, : len(i_i)] = i_i

    tl_out, tl_lse = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=block_I, num_stages=num_stages, threads=threads)

    if check_correctness:
        # otherwise may cause out of memory
        golden_out = golden_sparse_mla_fwd_interface(q, kv, indices, offsets)
        assert_tensors_similar(tl_out, golden_out, eps=1e-2, name="out")
        print("assert_tensors_similar passed")

    def fn():
        return sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=block_I, num_stages=num_stages, threads=threads)

    from tilelang.profiler import do_bench

    ms = do_bench(
        fn,
        rep=100,
        warmup=250,
    )
    print(f"Average time: {ms:.3f} ms")
    print("fwd io bandwidth = ", (B * S * DQK * topk * 2) / (ms * 1e-3) / 1e12)
    print("fwd tflops = ", (B * S * (DQK + DV) * topk * 2 * H) / (ms * 1e-3) / 1e12)


def _build_indices(S, HKV, topk, offsets):
    """Per-row in-segment top-k indices (main-test construction; unfilled
    slots stay at the out-of-range S fill and are masked away)."""
    indices = torch.full((S, HKV, topk), S, dtype=torch.int32, device=offsets.device)
    for i in range(offsets.shape[0] - 1):
        seq_len = (offsets[i + 1] - offsets[i]).item()
        assert seq_len >= topk
        for t in range(seq_len):
            for h in range(HKV):
                i_i = torch.randperm(max(1, t))[:topk]
                indices[offsets[i] + t, h, : len(i_i)] = i_i
    return indices


def test_offsets_inplace_update_invalidates_cache():
    """In-place cu_seqlens updates must invalidate the prepare_token_indices
    cache (a stale mapping silently mixes old segments with new boundaries)."""
    torch.random.manual_seed(0)
    S, H, HKV, DQK, topk = 256, 128, 1, 576, 64
    offsets = torch.tensor([0, 128, 256], dtype=torch.int32, device="npu")

    # unit: same object -> cache hit; in-place mutation -> invalidation
    ti_a = prepare_token_indices(offsets)
    ti_b = prepare_token_indices(offsets)
    assert ti_a is ti_b, "steady-state call on the same tensor must hit the cache"
    offsets.copy_(torch.tensor([0, 64, 256], dtype=torch.int32, device="npu"))
    ti_c = prepare_token_indices(offsets)
    assert ti_c is not ti_a, "in-place cu_seqlens update must invalidate the cache"
    ti_c_list = ti_c.cpu().tolist()
    assert ti_c_list[64] == [1, 0] and ti_c_list[128] == [1, 64], "mapping must follow the NEW offsets"
    offsets.copy_(torch.tensor([0, 128, 256], dtype=torch.int32, device="npu"))

    # end-to-end: kernel output after an in-place update must match the
    # golden computed from the NEW offsets
    q = torch.randn((S, H, DQK), dtype=torch.bfloat16, device="npu")
    kv = torch.randn((S, HKV, DQK), dtype=torch.bfloat16, device="npu")
    indices = _build_indices(S, HKV, topk, offsets)
    sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64)  # warm the cache
    offsets.copy_(torch.tensor([0, 64, 256], dtype=torch.int32, device="npu"))
    indices = _build_indices(S, HKV, topk, offsets)
    tl_out, _ = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64)
    golden_out = golden_sparse_mla_fwd_interface(q, kv, indices, offsets)
    assert_tensors_similar(tl_out, golden_out, eps=1e-2, name="out-after-inplace-offsets")
    print("in-place cu_seqlens cache invalidation passed")


def test_head_kv_over_128_rejected():
    """H=256/G=1 (head_kv over the portable-path UB budget) must be rejected
    up front with a clear error."""
    q = torch.zeros((8, 256, 576), dtype=torch.bfloat16, device="npu")
    kv = torch.zeros((8, 1, 576), dtype=torch.bfloat16, device="npu")
    indices = torch.zeros((8, 1, 256), dtype=torch.int32, device="npu")
    offsets = torch.tensor([0, 4, 8], dtype=torch.int32, device="npu")
    raised = False
    try:
        sparse_mla_fwd_interface(q, kv, indices, offsets)
    except AssertionError as e:
        raised = True
        assert "head_kv=256" in str(e), f"unexpected rejection message: {e}"
    assert raised, "H=256/G=1 must be rejected (portable kernel UB budget)"
    print("head_kv > 128 domain rejection passed")


def test_extreme_finite_inputs_no_nan(target="ascendc", topk=256):
    """Legal bf16 extremes (Q=-8192/KV=8192, scores ~-1.6e9 with the default
    scale) must not NaN the softmax epilogue."""
    S, H, HKV, DQK = 544, 128, 1, 576
    torch.random.manual_seed(0)
    q = torch.full((S, H, DQK), -8192.0, dtype=torch.bfloat16, device="npu")
    kv = torch.full((S, HKV, DQK), 8192.0, dtype=torch.bfloat16, device="npu")
    offsets = torch.tensor([0, 288, 544], dtype=torch.int32, device="npu")
    indices = _build_indices(S, HKV, topk, offsets)
    tl_out, tl_lse = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64, target=target)
    assert not torch.isnan(tl_out.float()).any(), "Output must stay finite for legal bf16 extremes"
    assert not torch.isnan(tl_lse).any(), "Lse must stay finite for legal bf16 extremes"
    golden_out = golden_sparse_mla_fwd_interface(q, kv, indices, offsets)
    assert_tensors_similar(tl_out, golden_out, eps=1e-2, name=f"out-extreme-{target}-topk{topk}")
    print(f"extreme finite inputs ({target}, topk={topk}) passed")


def test_extreme_large_opposite_sign(target="ascendc", use_fast=False):
    """Reviewer case: Q=2^52 / KV=-2^52 give scores ~-8.45e29 with the default
    scale. The max must not be clipped by a finite init value: every row
    attends KV row 0 with probability 1."""
    if use_fast:
        S, H, topk = 256, 128, 256
    else:
        S, H, topk = 128, 16, 64
    DQK, DV = 576, 512
    q = torch.zeros((S, H, DQK), dtype=torch.bfloat16, device="npu")
    kv = torch.zeros((S, 1, DQK), dtype=torch.bfloat16, device="npu")
    q[:, :, 0] = torch.tensor(2.0**52, dtype=torch.bfloat16)
    kv[0, 0, 0] = torch.tensor(-(2.0**52), dtype=torch.bfloat16)
    offsets = torch.tensor([0, S], dtype=torch.int32, device="npu")
    indices = torch.zeros((S, 1, topk), dtype=torch.int32, device="npu")
    tl_out, tl_lse = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64, target=target)
    torch.npu.synchronize()
    expected_out = kv[0, 0, :DV].float().expand(S, H, DV)
    assert torch.equal(tl_out.float(), expected_out), "output must equal KV row 0 for every row/head"
    expected_lse = -(2.0**104) * (576.0**-0.5)
    assert torch.allclose(tl_lse.cpu().float(), torch.full_like(tl_lse.cpu().float(), expected_lse), rtol=1e-3), (
        "Lse must equal the true score"
    )
    assert torch.isfinite(tl_lse).all().item()
    print(f"extreme opposite-sign scores ({target}, fast={use_fast}) passed")


def test_large_sm_scale_score(target="ascendc"):
    """Custom sm_scale=1.0 with score=-2^127: the max must still be the true
    score (no finite floor clipping, no fp32 overflow)."""
    S, H, topk = 128, 16, 64
    DQK, DV = 576, 512
    q = torch.zeros((S, H, DQK), dtype=torch.bfloat16, device="npu")
    kv = torch.zeros((S, 1, DQK), dtype=torch.bfloat16, device="npu")
    q[:, :, 0] = torch.tensor(2.0**64, dtype=torch.bfloat16)
    kv[0, 0, 0] = torch.tensor(-(2.0**63), dtype=torch.bfloat16)
    offsets = torch.tensor([0, S], dtype=torch.int32, device="npu")
    indices = torch.zeros((S, 1, topk), dtype=torch.int32, device="npu")
    tl_out, tl_lse = sparse_mla_fwd_interface(q, kv, indices, offsets, sm_scale=1.0, block_I=64, target=target)
    torch.npu.synchronize()
    expected_out = kv[0, 0, :DV].float().expand(S, H, DV)
    assert torch.equal(tl_out.float(), expected_out), "output must equal KV row 0"
    expected_lse = -(2.0**127)
    assert torch.allclose(tl_lse.cpu().float(), torch.full_like(tl_lse.cpu().float(), expected_lse), rtol=1e-3), (
        "Lse must equal the true score"
    )
    assert torch.isfinite(tl_lse).all().item()
    print(f"large sm_scale score=-2^127 ({target}) passed")


def test_all_invalid_rows(target="ascendc", use_fast=False):
    """Rows whose top-k slots are all out-of-range must return Output=0 and
    Lse=-inf (never NaN), on both paths."""
    if use_fast:
        S, H, topk = 256, 128, 256
    else:
        S, H, topk = 128, 16, 64
    DQK = 576
    torch.random.manual_seed(0)
    q = torch.randn((S, H, DQK), dtype=torch.bfloat16, device="npu")
    kv = torch.randn((S, 1, DQK), dtype=torch.bfloat16, device="npu")
    offsets = torch.tensor([0, S], dtype=torch.int32, device="npu")
    indices = torch.full((S, 1, topk), S, dtype=torch.int32, device="npu")
    tl_out, tl_lse = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64, target=target)
    torch.npu.synchronize()
    assert (tl_out.float() == 0).all().item(), "all-invalid rows must emit zero output"
    assert torch.isneginf(tl_lse).all().item(), "all-invalid rows must emit Lse=-inf"
    assert not torch.isnan(tl_lse).any().item(), "Lse must not be NaN"
    print(f"all-invalid rows ({target}, fast={use_fast}) passed")


def test_first_block_invalid_later_valid(target="ascendc", use_fast=False):
    """Rows whose FIRST topk block is entirely invalid but a later block is
    valid: the max must be initialized from the later block's true score."""
    if use_fast:
        S, H, topk = 256, 128, 512
        half = 256
    else:
        S, H, topk = 128, 16, 128
        half = 64
    DQK, DV = 576, 512
    q = torch.zeros((S, H, DQK), dtype=torch.bfloat16, device="npu")
    kv = torch.zeros((S, 1, DQK), dtype=torch.bfloat16, device="npu")
    q[:, :, 0] = torch.tensor(2.0**20, dtype=torch.bfloat16)
    kv[0, 0, 0] = torch.tensor(-(2.0**20), dtype=torch.bfloat16)
    offsets = torch.tensor([0, S], dtype=torch.int32, device="npu")
    indices = torch.full((S, 1, topk), S, dtype=torch.int32, device="npu")
    indices[:, :, half:] = 0
    tl_out, tl_lse = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64, target=target)
    torch.npu.synchronize()
    expected_out = kv[0, 0, :DV].float().expand(S, H, DV)
    assert torch.equal(tl_out.float(), expected_out), "output must equal KV row 0"
    expected_lse = -(2.0**40) * (576.0**-0.5)
    assert torch.allclose(tl_lse.cpu().float(), torch.full_like(tl_lse.cpu().float(), expected_lse), rtol=1e-3), (
        "Lse must equal the true score"
    )
    assert torch.isfinite(tl_lse).all().item()
    print(f"first-block-invalid later-valid ({target}, fast={use_fast}) passed")


def test_inference_mode_offsets(target="ascendc"):
    """offsets created under torch.inference_mode() have no version counter;
    the cache must bypass instead of raising, and eager-mode invalidation
    must keep working across the mode boundary."""
    S, H, topk = 128, 16, 64
    DQK = 576
    torch.random.manual_seed(0)
    q = torch.randn((S, H, DQK), dtype=torch.bfloat16, device="npu")
    kv = torch.randn((S, 1, DQK), dtype=torch.bfloat16, device="npu")
    offsets = torch.tensor([0, 64, S], dtype=torch.int32, device="npu")
    indices = _build_indices(S, 1, topk, offsets)
    golden_out = golden_sparse_mla_fwd_interface(q, kv, indices, offsets)
    with torch.inference_mode():
        out1, _ = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64, target=target)
        out2, _ = sparse_mla_fwd_interface(q, kv, indices, offsets, block_I=64, target=target)
    torch.npu.synchronize()
    assert_tensors_similar(out1, golden_out, eps=1e-2, name=f"out-inference-mode-{target}")
    assert torch.equal(out1, out2), "repeated inference-mode calls must agree"
    with torch.inference_mode():
        offsets_inf = torch.tensor([0, 64, S], dtype=torch.int32, device="npu")
        out3, lse3 = sparse_mla_fwd_interface(q, kv, indices, offsets_inf, block_I=64, target=target)
    torch.npu.synchronize()
    assert torch.isfinite(out3.float()).all().item(), "inference-created offsets must launch the kernel"
    assert torch.isfinite(lse3).all().item()
    print(f"inference_mode offsets ({target}) passed")


if __name__ == "__main__":
    # cache invalidation / domain rejection / extreme-input NaN regressions,
    # covering all dispatch variants (fast / portable ascendc / pto).
    test_offsets_inplace_update_invalidates_cache()
    test_head_kv_over_128_rejected()
    test_extreme_finite_inputs_no_nan(target="ascendc", topk=256)  # fast path
    test_extreme_finite_inputs_no_nan(target="ascendc", topk=192)  # portable (ascendc)
    test_extreme_finite_inputs_no_nan(target="pto", topk=256)  # portable (pto)
    # review regressions: -inf max init (no finite floor), inference-mode cache
    test_extreme_large_opposite_sign(target="ascendc", use_fast=False)
    test_extreme_large_opposite_sign(target="pto", use_fast=False)
    test_extreme_large_opposite_sign(target="ascendc", use_fast=True)
    test_large_sm_scale_score(target="ascendc")
    test_large_sm_scale_score(target="pto")
    test_all_invalid_rows(target="ascendc", use_fast=False)
    test_all_invalid_rows(target="pto", use_fast=False)
    test_all_invalid_rows(target="ascendc", use_fast=True)
    test_first_block_invalid_later_valid(target="ascendc", use_fast=False)
    test_first_block_invalid_later_valid(target="pto", use_fast=False)
    test_first_block_invalid_later_valid(target="ascendc", use_fast=True)
    test_inference_mode_offsets(target="ascendc")
    test_inference_mode_offsets(target="pto")
    test_sparse_mla_fwd(
        B=1,
        S=4096,
        H=128,
        HKV=1,
        DQK=576,
        DV=512,
        topk=1024,
        dtype=torch.bfloat16,
        check_correctness=True,
        block_I=64,
        num_stages=2,
        threads=256,
    )
    print("Kernel Output Match!")
