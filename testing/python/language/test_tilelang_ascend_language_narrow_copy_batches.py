"""
Narrow-row (M,1) compact-layout batch regressions.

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


def make_str_str(M, W, dtype):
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


def make_big_ub_str_str(M, W, dtype):
    @T.prim_func
    def main(
        A: T.Tensor((M, W), dtype),
        B: T.Tensor((M, W), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((4096, 1), dtype)
            if vid == 0:
                T.copy(A[:, 0:1], ub[0:M, 0:1])
                T.copy(ub[0:M, 0:1], B[:, 0:1])

    return main


def make_cont_str(M, W, dtype):
    @T.prim_func
    def main(
        A: T.Tensor((M, 1), dtype),
        B: T.Tensor((M, W), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((M, 1), dtype)
            if vid == 0:
                T.copy(A, ub)
                T.copy(ub, B[:, 0:1])

    return main


def _run_explicit(program, src_t, out_shape, dtype):
    kernel = tilelang.compile(program, target="ascendc", pass_configs=PASS_CONFIGS)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    out = torch.full(out_shape, -7.0, dtype=getattr(torch, dtype), device="npu")
    kernel(src_t.npu(), out)
    torch.npu.synchronize()
    return out.cpu()


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_strided_io_column(dtype):
    """Strided column load -> contiguous store: the (M,1) tile stages
    through the column pack and the contiguous readback returns the column
    bit-exactly. The output is explicitly pre-filled and checked as the
    same tensor."""
    M, W = 32, 64
    torch_dtype = getattr(torch, dtype)
    values = ((torch.arange(M, dtype=torch.float32) % 251) - 113).to(torch_dtype)
    src = torch.full((M, W), -7.0, dtype=torch_dtype)
    src[:, 0] = values
    actual = _run_explicit(make_str_cont(M, W, dtype), src, (M, 1), dtype)
    torch.testing.assert_close(actual[:, 0], values, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_strided_str_sentinel(dtype):
    """Strided column load -> strided column store: the target column is
    written bit-exactly and every sentinel column keeps its pre-filled
    value."""
    M, W = 32, 64
    torch_dtype = getattr(torch, dtype)
    values = ((torch.arange(M, dtype=torch.float32) % 251) - 113).to(torch_dtype)
    src = torch.full((M, W), -7.0, dtype=torch_dtype)
    src[:, 0] = values
    actual = _run_explicit(make_str_str(M, W, dtype), src, (M, W), dtype)
    expected = torch.full((M, W), -7.0, dtype=torch_dtype)
    expected[:, 0] = values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_big_ub_slice_str_str(dtype):
    """A 32-row strided slice of a (4096,1) tile keeps the classic slot
    layout end to end, so the load and the strided store agree."""
    M, W = 32, 64
    torch_dtype = getattr(torch, dtype)
    values = torch.arange(1, M + 1, dtype=torch.float32).to(torch_dtype)
    src = torch.full((M, W), -7.0, dtype=torch_dtype)
    src[:, 0] = values
    actual = _run_explicit(make_big_ub_str_str(M, W, dtype), src, (M, W), dtype)
    expected = torch.full((M, W), -7.0, dtype=torch_dtype)
    expected[:, 0] = values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_contiguous_str_sentinel(dtype):
    """Contiguous (M,1) load -> strided store: the target column is
    written bit-exactly and every sentinel column keeps its pre-filled
    value."""
    M, W = 32, 64
    torch_dtype = getattr(torch, dtype)
    values = ((torch.arange(M, dtype=torch.float32) % 251) - 113).to(torch_dtype)
    src = values.reshape(M, 1)
    actual = _run_explicit(make_cont_str(M, W, dtype), src, (M, W), dtype)
    expected = torch.full((M, W), -7.0, dtype=torch_dtype)
    expected[:, 0] = values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_partial_valid_strided_store_keeps_classic(dtype):
    """A runtime-valid (17 of 32 rows) strided store of a classic
    slot-pitched tile must keep the classic store; the compact pack reads
    element-dense rows and would spread the first row value across a 32B
    slot group."""
    M, W = 17, 64
    torch_dtype = getattr(torch, dtype)

    @T.prim_func
    def main(
        A: T.Tensor((M, W), dtype),
        B: T.Tensor((M, W), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((32, 1), dtype)
            if vid == 0:
                T.copy(A[0, 0], ub, pad_value=0.0)
                T.copy(ub[0:M, 0:1], B[:, 0:1])

    kernel = tilelang.compile(main, target="ascendc", pass_configs=PASS_CONFIGS)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    # Distinguishable data everywhere: the source rows carry 1..17 in
    # column 0 and -19 elsewhere, so a missed write cannot hide behind an
    # equal pre-fill.
    values = torch.arange(1, M + 1, dtype=torch.float32).to(torch_dtype)
    src = torch.full((M, W), -19.0, dtype=torch_dtype)
    src[:, 0] = values
    out = torch.full((M, W), -7.0, dtype=torch_dtype, device="npu")
    kernel(src.npu(), out)
    torch.npu.synchronize()
    expected = torch.full((M, W), -7.0, dtype=torch_dtype)
    expected[:, 0] = values
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_3d_folded_roundtrip(dtype):
    """A (2,16,1) GM -> UB -> GM roundtrip: the folded plane keeps its
    classic slot layout on both sides."""

    @T.prim_func
    def main(
        A: T.Tensor((2, 16, 1), dtype),
        B: T.Tensor((2, 16, 1), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((2, 16, 1), dtype)
            if vid == 0:
                T.copy(A, ub)
                T.copy(ub, B)

    kernel = tilelang.compile(main, target="ascendc", pass_configs=PASS_CONFIGS)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    torch_dtype = getattr(torch, dtype)
    src = torch.arange(32, dtype=torch.float32).to(torch_dtype).reshape(2, 16, 1)
    out = torch.full((2, 16, 1), -7.0, dtype=torch_dtype, device="npu")
    kernel(src.npu(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), src, rtol=0, atol=0)


@pytest.mark.parametrize(
    "ub_rows",
    [
        32,
        pytest.param(4096, marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_branch_mixed_producers(ub_rows, dtype):
    """A runtime branch producing one (M,1) tile from a contiguous and a
    strided source: the unified per-tile layout keeps every producer and
    the shared strided store on the same layout for both UB capacities."""

    @T.prim_func
    def main(
        A: T.Tensor((32, 1), dtype),
        C: T.Tensor((32, 64), dtype),
        B: T.Tensor((64, 64), dtype),
    ):
        with T.Kernel(2, is_npu=True) as (cid, vid):
            ub = T.alloc_ub((ub_rows, 1), dtype)
            if vid == 0:
                if cid == 0:
                    T.copy(A, ub[0:32, 0:1])
                else:
                    T.copy(C[:, 0:1], ub[0:32, 0:1])
                T.copy(ub[0:32, 0:1], B[cid * 32 : (cid + 1) * 32, 0:1])

    kernel = tilelang.compile(main, target="ascendc", pass_configs=PASS_CONFIGS)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    torch_dtype = getattr(torch, dtype)
    a = torch.arange(1, 33, dtype=torch.float32).to(torch_dtype).reshape(32, 1)
    c = torch.full((32, 64), -19.0, dtype=torch_dtype)
    c[:, 0] = torch.arange(101, 133, dtype=torch.float32).to(torch_dtype)
    out = torch.full((64, 64), -7.0, dtype=torch_dtype, device="npu")
    kernel(a.npu(), c.npu(), out)
    torch.npu.synchronize()
    expected = torch.full((64, 64), -7.0, dtype=torch_dtype)
    expected[0:32, 0] = torch.arange(1, 33, dtype=torch.float32).to(torch_dtype)
    expected[32:64, 0] = torch.arange(101, 133, dtype=torch.float32).to(torch_dtype)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_offset_partial_valid_store(dtype):
    """A scalar-source load with a non-zero source offset carries fewer
    valid rows than the tile, so the pre-scan and the load both keep the
    classic slot layout and the strided store reads slots."""

    @T.prim_func
    def main(
        A: T.Tensor((49, 64), dtype),
        B: T.Tensor((17, 64), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((32, 1), dtype)
            if vid == 0:
                T.copy(A[32, 0], ub, pad_value=0.0)
                T.copy(ub[0:17, 0:1], B[:, 0:1])

    kernel = tilelang.compile(main, target="ascendc", pass_configs=PASS_CONFIGS)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    torch_dtype = getattr(torch, dtype)
    src = torch.full((49, 64), -19.0, dtype=torch_dtype)
    src[32:49, 0] = torch.arange(1, 18, dtype=torch.float32).to(torch_dtype)
    out = torch.full((17, 64), -7.0, dtype=torch_dtype, device="npu")
    kernel(src.npu(), out)
    torch.npu.synchronize()
    expected = torch.full((17, 64), -7.0, dtype=torch_dtype)
    expected[:, 0] = torch.arange(1, 18, dtype=torch.float32).to(torch_dtype)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_oversized_strided_load_small_store(dtype):
    """A 4096-row strided load exceeds the staging bound and keeps the
    classic slots; the small-region strided store must agree."""

    @T.prim_func
    def main(
        A: T.Tensor((4096, 64), dtype),
        B: T.Tensor((32, 64), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((4096, 1), dtype)
            if vid == 0:
                T.copy(A[:, 0:1], ub)
                T.copy(ub[0:32, 0:1], B[:, 0:1])

    kernel = tilelang.compile(main, target="ascendc", pass_configs=PASS_CONFIGS)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    torch_dtype = getattr(torch, dtype)
    src = torch.full((4096, 64), -19.0, dtype=torch_dtype)
    src[:, 0] = (torch.arange(4096, dtype=torch.float32) % 251 + 1).to(torch_dtype)
    out = torch.full((32, 64), -7.0, dtype=torch_dtype, device="npu")
    kernel(src.npu(), out)
    torch.npu.synchronize()
    expected = torch.full((32, 64), -7.0, dtype=torch_dtype)
    expected[:, 0] = (torch.arange(32, dtype=torch.float32) % 251 + 1).to(torch_dtype)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
def test_narrow_dynamic_offset_staged_consistency(dtype):
    """A dynamic source offset (cid * 32) cannot prove the full-rows
    staging condition, so the pre-scan and the load must both keep the
    classic slots while the strided store reads slots."""

    @T.prim_func
    def main(
        A: T.Tensor((49, 64), dtype),
        B: T.Tensor((34, 64), dtype),
    ):
        with T.Kernel(2, is_npu=True) as (cid, vid):
            ub = T.alloc_ub((32, 1), dtype)
            if vid == 0:
                T.copy(A[cid * 32, 0], ub, pad_value=0.0)
                T.copy(ub[0:17, 0:1], B[cid * 17 : (cid + 1) * 17, 0:1])

    kernel = tilelang.compile(main, target="ascendc", pass_configs=PASS_CONFIGS)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    torch_dtype = getattr(torch, dtype)
    src = torch.full((49, 64), -19.0, dtype=torch_dtype)
    src[:, 0] = torch.arange(1, 50, dtype=torch.float32).to(torch_dtype)
    out = torch.full((34, 64), -7.0, dtype=torch_dtype, device="npu")
    kernel(src.npu(), out)
    torch.npu.synchronize()
    expected = torch.full((34, 64), -7.0, dtype=torch_dtype)
    expected[:, 0] = torch.arange(1, 35, dtype=torch.float32).to(torch_dtype)
    expected[17:34, 0] = torch.arange(33, 50, dtype=torch.float32).to(torch_dtype)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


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
    """The compact-layout axis=1 row broadcast across many rows."""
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
