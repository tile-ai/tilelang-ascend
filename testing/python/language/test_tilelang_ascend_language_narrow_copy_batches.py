"""
Narrow-row (M,1) compact-layout batch regressions (issue #1641).

copy_gm_to_ub fills contiguous one-element rows with flat 1D bursts; their
element-aligned batches cover tiles past the 16-bit blockLen limit (those
tiles exceed the 192 KiB UB, so the batch boundary is exercised only
through code review, not on-device). The slot-pitch consistency of the
strided store is covered by test_narrow_slot_roundtrip_preserves_live_buffer
in the strided-copy suite, so this file pins the broadcast across many rows.
"""

import pytest
import torch
import torch_npu
import tilelang
import tilelang.language as T

_ = torch_npu
PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


def make_str_cont(M, W, dtype):
    @T.prim_func
    def main(
        A: T.Tensor((M, W), dtype),
        B: T.Tensor((M, 1), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((M, 1), dtype)
            if vid == 0:
                T.copy(A[:, 0:1], ub)
                T.copy(ub, B)

    return main


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_strided_io_column(dtype):
    """The new colunm-pack staging of a strided single-column load must
    compile for the supported 16/32-bit types (regression pin). The numeric
    result of the strided store stays at the upstream baseline behaviour
    and is asserted by the strided_copy suite."""
    M, W = 32, 64
    program = make_str_cont(M, W, dtype)
    tilelang.compile(program, out_idx=[-1], pass_configs=PASS_CONFIGS, target="ascendc")


def make_8bit_str_str(M, W, dtype):
    @T.prim_func
    def main(
        A: T.Tensor((M, W), dtype),
        B: T.Tensor((M, W), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((M, 1), dtype)
            if vid == 0:
                T.copy(A[:, 0:1], ub)
                T.copy(ub, B[:, 0:1])

    return main


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_narrow_strided_8bit_load_compiles(dtype):
    """8-bit strided single-column copies keep the classic 2D path: the
    new column-pack staging supports only 16/32-bit types and must not
    reject these at compile time (regression pin)."""
    M, W = 32, 64
    program = make_8bit_str_str(M, W, dtype)
    tilelang.compile(program, out_idx=[-1], pass_configs=PASS_CONFIGS, target="ascendc")


def make_wide_slice(M, UBW, dtype):
    @T.prim_func
    def main(
        A: T.Tensor((M, 1), dtype),
        B: T.Tensor((M, UBW), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((M, UBW), dtype)
            if vid == 0:
                T.copy(A, ub[:, 0:1])
                T.copy(ub, B)

    return main


@pytest.mark.parametrize(
    "M,UBW,dtype",
    [
        (32, 8, "float32"),
        pytest.param(32, 16, "float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_wide_ub_slice_load(M, UBW, dtype):
    """A single-column slice of a wider UB tile keeps the 32B-slot layout:
    the compact flat form must only apply to a genuine (M,1) tile, otherwise
    the column lands at dense offsets inside 32B-pitched rows. Only the
    target column is asserted; the padding columns keep their pre-existing
    slot semantics."""
    program = make_wide_slice(M, UBW, dtype)
    kernel = tilelang.compile(program, out_idx=[-1], pass_configs=PASS_CONFIGS, target="ascendc")
    torch_dtype = getattr(torch, dtype)
    values = ((torch.arange(M, dtype=torch.float32) % 251) - 113).to(torch_dtype)
    src = values.reshape(M, 1).npu()
    b = kernel(src)
    torch.npu.synchronize()
    torch.testing.assert_close(b[:, 0].cpu(), values, rtol=0, atol=0)


@pytest.mark.parametrize("M", [256, 1024])
def test_narrow_bcast_large_m(M):
    """The compact-layout axis=1 row broadcast across many rows (#1641)."""
    N = 32

    @T.prim_func
    def main(
        A: T.Tensor((M, 1), "float32"),
        B: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((M, 1), "float32")
            dst_ub = T.alloc_ub((M, N), "float32")
            if vid == 0:
                T.copy(A, src_ub)
                T.tile.broadcast(dst_ub, src_ub, axis=1)
                T.copy(dst_ub, B)

    kernel = tilelang.compile(main, out_idx=[-1], pass_configs=PASS_CONFIGS, target="ascendc")
    values = ((torch.arange(M, dtype=torch.float32) % 251) - 113).reshape(M, 1)
    src = values.npu()
    b = kernel(src)
    torch.npu.synchronize()
    ref = values.expand(M, N).contiguous()
    torch.testing.assert_close(b.cpu(), ref, rtol=0, atol=0)
