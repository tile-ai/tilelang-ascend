# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Ascend 310B device tests. On CANN 8.3.RC1 run pytest with ACL_OP_INIT_MODE=2."""

import pytest
import torch

import tilelang
import tilelang.language as T


@pytest.fixture(scope="module", autouse=True)
def require_310b():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "310B" not in torch.npu.get_device_name().upper():
        pytest.skip("requires an Ascend 310B NPU")


def _compile(kernel, out_idx):
    return tilelang.compile(
        kernel,
        target="ascendc",
        platform="M300",
        execution_backend="cython",
        out_idx=out_idx,
        pass_configs={tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True},
    )


@pytest.mark.parametrize("rows", [4095, 4096, 4097])
@pytest.mark.parametrize("direction", ["gm_to_ub", "ub_to_gm"])
def test_dma_rows(rows, direction):
    # Each reference-side transfer stays within 4095 rows. Distinct GM pitches
    # exercise both batch offsets, and output sentinels expose excess writes.
    test_load = direction == "gm_to_ub"

    @T.prim_func
    def copy_rows(src: T.Tensor((rows, 16), "float32"), dst: T.Tensor((rows, 24), "float32")):
        with T.Kernel(1, threads=1, is_npu=True):
            ub = T.alloc_ub((rows, 8), "float32")
            with T.Scope("V"):
                if test_load:
                    T.copy(src[:, :8], ub)
                    T.copy(ub[:2048, :], dst[:2048, :8])
                    T.copy(ub[2048:, :], dst[2048:, :8])
                else:
                    T.copy(src[:2048, :8], ub[:2048, :])
                    T.copy(src[2048:, :8], ub[2048:, :])
                    T.copy(ub, dst[:, :8])

    kernel = _compile(copy_rows, out_idx=[])
    src = torch.arange(rows * 16, dtype=torch.float32, device="cpu").reshape(rows, 16)
    expected = torch.full((rows, 24), -999.0, dtype=torch.float32, device="cpu")
    src_npu, dst_npu = src.npu(), expected.npu()
    expected[:, :8] = src[:, :8]
    kernel(src_npu, dst_npu)
    torch.testing.assert_close(dst_npu.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_masked_copy_reuses_ub(dtype):
    # Store the whole tile before and after each partial copy, including all
    # missing rows and columns. Every iteration reuses the same UB allocation.
    @T.prim_func
    def reuse_ub(
        full: T.Tensor((64, 32), dtype),
        edge: T.Tensor((15, 16), dtype),
        before: T.Tensor((64, 32), dtype),
        after: T.Tensor((64, 32), dtype),
    ):
        with T.Kernel(1, threads=1, is_npu=True):
            ub = T.alloc_ub((16, 32), dtype)
            with T.Scope("V"):
                for step in T.serial(4):
                    T.copy(full[step * 16, 0], ub)
                    T.copy(ub, before[step * 16, 0])
                    T.copy(edge[0, 0], ub, pad_value=1.5)
                    T.copy(ub, after[step * 16, 0])

    kernel = _compile(reuse_ub, out_idx=[2, 3])
    torch_dtype = getattr(torch, dtype)
    full = torch.arange(64 * 32, dtype=torch.float32, device="cpu").reshape(64, 32).to(torch_dtype)
    edge = -torch.arange(1, 15 * 16 + 1, dtype=torch_dtype, device="cpu").reshape(15, 16)
    expected = torch.full((4, 16, 32), 1.5, dtype=torch_dtype, device="cpu")
    expected[:, :15, :16] = edge
    full_npu, edge_npu = full.npu(), edge.npu()
    before, after = kernel(full_npu, edge_npu)
    torch.testing.assert_close(before.cpu(), full, rtol=0, atol=0)
    torch.testing.assert_close(after.cpu(), expected.reshape(64, 32), rtol=0, atol=0)
