"""GLM-5.3 k-pool fp8_mqa_logits tests (Ascend port).

Mirrors the reference test suite of examples/kpool in tile-ai/tilelang:
published geometry, full and partial pool ranges, invalid page entries,
non-multiple ``max_num_pools``, and the strict ``-inf`` mask comparison on
top of the FP32 numeric tolerance.
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

GLM53_HEAD_DIM = 128
GLM53_INDEX_HEADS = 32
GLM53_PAGE_SIZE = 64
E4M3_MAX = 448.0


def _load_example() -> ModuleType:
    source = Path(__file__).with_name("example_glm53_kpool_fp8_mqa_logits.py")
    spec = importlib.util.spec_from_file_location("_glm53_kpool_logits_for_test", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load example module: {source}")

    module = importlib.util.module_from_spec(spec)
    original_argv = sys.argv
    try:
        sys.argv = [str(source)]
        spec.loader.exec_module(module)
    finally:
        sys.argv = original_argv
    return module


def _make_case(
    num_rows: int,
    max_num_pools: int,
    num_blocks: int,
    table_shape: tuple[int, int],
    starts: list[int],
    ends: list[int],
    table_rows: list[int] | None = None,
    invalid_entry: tuple[int, int, int] | None = None,
    seed: int = 20261020,
):
    """Create deterministic CPU inputs. The runner computes expected logits."""
    torch.manual_seed(seed)
    query = (torch.randn(num_rows, GLM53_INDEX_HEADS, GLM53_HEAD_DIM) * 0.5).to(torch.bfloat16)
    # Non-negative head weights: the 32 head terms add without cancellation,
    # so the fp32 tolerance holds.
    weights = torch.rand(num_rows, GLM53_INDEX_HEADS) + 0.1
    raw = torch.rand(num_blocks, GLM53_PAGE_SIZE, GLM53_HEAD_DIM) * E4M3_MAX
    k_cache = raw.to(torch.float8_e4m3fn).view(torch.uint8)
    scale_cache = torch.rand(num_blocks, GLM53_PAGE_SIZE) + 0.5

    num_page_rows, max_pages = table_shape
    pool_page_table = torch.arange(num_page_rows * max_pages, dtype=torch.int32).reshape(num_page_rows, max_pages)
    if num_blocks > 0:
        pool_page_table %= num_blocks
    if invalid_entry is not None:
        r, c, value = invalid_entry
        pool_page_table[r, c] = value
    if table_rows is None:
        table_rows = list(range(num_rows))
    page_table_rows = torch.tensor(table_rows, dtype=torch.int32)
    pool_starts = torch.tensor(starts, dtype=torch.int32)
    pool_ends = torch.tensor(ends, dtype=torch.int32)

    inputs = dict(
        query=query,
        k_cache=k_cache,
        scale_cache=scale_cache,
        weights=weights,
        pool_page_table=pool_page_table,
        page_table_rows=page_table_rows,
        pool_starts=pool_starts,
        pool_ends=pool_ends,
    )
    return inputs


def _run(example: ModuleType, inputs, max_num_pools: int, pages_per_block: int | None = None):
    expected = example.glm53_kpool_fp8_mqa_logits_reference(
        inputs["query"],
        inputs["k_cache"],
        inputs["scale_cache"],
        inputs["weights"],
        inputs["pool_page_table"],
        inputs["page_table_rows"],
        inputs["pool_starts"],
        inputs["pool_ends"],
        max_num_pools=max_num_pools,
    )
    actual = example.glm53_kpool_fp8_mqa_logits(
        inputs["query"].npu(),
        inputs["k_cache"].npu(),
        inputs["scale_cache"].npu(),
        inputs["weights"].npu(),
        inputs["pool_page_table"].npu(),
        inputs["page_table_rows"].npu(),
        inputs["pool_starts"].npu(),
        inputs["pool_ends"].npu(),
        max_num_pools=max_num_pools,
        pages_per_block=pages_per_block,
    )
    torch.npu.synchronize()
    return actual.cpu(), expected


def _assert_logits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    # Strict special-value contract first: the -inf mask must match exactly.
    actual_inf = torch.isinf(actual) & (actual < 0)
    expected_inf = torch.isinf(expected) & (expected < 0)
    assert torch.equal(actual_inf, expected_inf)
    torch.testing.assert_close(actual, expected, rtol=2**-10, atol=2**-16)


def test_glm53_kpool_logits_default_geometry() -> None:
    """Keep the standalone kernel defaults aligned with the public checkpoint."""
    example = _load_example()
    assert example.GLM53_INDEX_HEADS == 32
    assert example.GLM53_HEAD_DIM == 128
    assert example.GLM53_PAGE_SIZE == 64


@pytest.mark.parametrize("num_rows,max_num_pools,num_blocks", [(2, 128, 4), (8, 1024, 16)])
def test_glm53_kpool_logits_full_ranges(num_rows: int, max_num_pools: int, num_blocks: int) -> None:
    """Full valid ranges: every pool finite, one page per 64-pool tile."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        num_rows,
        max_num_pools,
        num_blocks,
        table_shape=(num_rows, max_num_pools // GLM53_PAGE_SIZE),
        starts=[0] * num_rows,
        ends=[max_num_pools] * num_rows,
    )
    actual, expected = _run(example, inputs, max_num_pools)
    _assert_logits(actual, expected)
    assert torch.isfinite(actual).all()


def test_glm53_kpool_logits_partial_ranges() -> None:
    """Partial, empty and page-unaligned ranges must emit exact -inf."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        4,
        512,
        8,
        table_shape=(4, 8),
        starts=[7, 0, 64, 500],
        ends=[500, 64, 64, 512],
    )
    actual, expected = _run(example, inputs, 512)
    _assert_logits(actual, expected)
    assert not torch.isfinite(actual[0, :7]).any()
    assert not torch.isfinite(actual[0, 500:]).any()
    assert torch.isneginf(actual[2]).all()  # empty range row


def test_glm53_kpool_logits_partial_range_multi_block() -> None:
    """Partial range with two blocks per row: every masked 128-lane batch is exact.

    Regression for the range mask: the second CompareScalar used to run right after
    a Select, whose trailing ResetMask + SetMaskNorm left the vector mask stale, so
    the tail lanes of a fully masked batch kept finite logits (found by the review
    script's fraction=0.25 case at R=8 / P=1024 / ppb=8).
    """
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        8,
        1024,
        128,
        table_shape=(8, 16),
        starts=[384] * 8,
        ends=[640] * 8,
    )
    actual, expected = _run(example, inputs, 1024, pages_per_block=8)
    _assert_logits(actual, expected)
    assert not torch.isfinite(actual[:, :384]).any()
    assert not torch.isfinite(actual[:, 640:]).any()
    assert torch.isfinite(actual[:, 384:640]).all()


def test_glm53_kpool_logits_scale_paths() -> None:
    """Non-negative scales take the post-reduce multiply; negative scales fall back.

    Covers positive non-power-of-two scales, mixed-sign head weights, extreme
    scales and a negative scale that must keep the per-head ReLU order (the
    fast path would produce a finite non-zero result there).
    """
    example = _load_example()
    example.tilelang.disable_cache()

    def check(inputs):
        actual, expected = _run(example, inputs, 128)
        _assert_logits(actual, expected)
        return actual

    inputs = _make_case(2, 128, 4, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])
    torch.manual_seed(11)
    inputs["scale_cache"] = torch.rand_like(inputs["scale_cache"]) * 2.9 + 0.1
    assert torch.isfinite(check(inputs)).all()

    inputs = _make_case(2, 128, 4, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])
    torch.manual_seed(21)
    inputs["weights"] = torch.rand_like(inputs["weights"]) - 0.5
    assert torch.isfinite(check(inputs)).all()

    inputs = _make_case(2, 128, 4, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])
    torch.manual_seed(13)
    exponents = torch.empty_like(inputs["scale_cache"]).uniform_(-6.0, 6.0)
    inputs["scale_cache"] = (2.0**exponents) * 1.1
    assert torch.isfinite(check(inputs)).all()

    inputs = _make_case(2, 128, 4, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])
    scale = inputs["scale_cache"].clone()
    scale[2, :32] = -scale[2, :32]  # block 2 -> row 1 page 0 (AIV 0) takes the fallback
    inputs["scale_cache"] = scale
    assert torch.isfinite(check(inputs)).all()

    # A negative scale on a later page of the block (page 1, not page 0) must be
    # detected as well: the block-level min has to cover every staged page.
    inputs = _make_case(2, 128, 4, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])
    scale = inputs["scale_cache"].clone()
    scale[1, :32] = -scale[1, :32]  # block 1 -> row 0 page 1 (AIV 0 second page)
    inputs["scale_cache"] = scale
    assert torch.isfinite(check(inputs)).all()

    # Same for the paired kernel (R=4): a negative scale on row 0/1's page 1.
    inputs = _make_case(4, 128, 4, table_shape=(2, 2), starts=[0] * 4, ends=[128] * 4, table_rows=[0, 0, 1, 1])
    scale = inputs["scale_cache"].clone()
    scale[1, :32] = -scale[1, :32]
    inputs["scale_cache"] = scale
    assert torch.isfinite(check(inputs)).all()


@pytest.mark.parametrize("num_rows", [2, 4])
def test_glm53_kpool_logits_signed_weight_cancellation(num_rows: int) -> None:
    """Strongly cancelling signed weights differ from the per-head reference only by fp32 rounding.

    Head 0/1 dots of 32,256 and 3,584 with weights 1/16 and -9/16 and scale 0.2
    make the exact logit zero: the post-reduce path returns 0 while the per-head
    reference rounds to 3.05e-5, beyond rtol=2**-10 / atol=2**-16.  Both orders
    are checked against the fp32 rounding bound of the head terms instead of the
    regular tolerance.  R=2 runs the single-row kernel, R=4 the paired kernel.
    """
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        num_rows,
        64,
        2,
        table_shape=(2, 1),
        starts=[0] * num_rows,
        ends=[64] * num_rows,
        table_rows=[row % 2 for row in range(num_rows)],
    )
    inputs["query"] = torch.zeros_like(inputs["query"])
    inputs["query"][:, 0, :] = 9.0
    inputs["query"][:, 1, :] = 1.0
    inputs["weights"] = torch.zeros_like(inputs["weights"])
    inputs["weights"][:, 0] = 1.0 / 16.0
    inputs["weights"][:, 1] = -9.0 / 16.0
    inputs["k_cache"] = torch.full(inputs["k_cache"].shape, 28.0).to(torch.float8_e4m3fn).view(torch.uint8)
    inputs["scale_cache"] = torch.full_like(inputs["scale_cache"], 0.2)

    actual, expected = _run(example, inputs, 64)
    assert torch.isfinite(actual).all()
    keys = inputs["k_cache"][0].view(torch.float8_e4m3fn).float()
    per_head = torch.einsum("nd,hd->nh", keys, inputs["query"].float()[0]) * inputs["scale_cache"].float()[0][:, None]
    terms = per_head.clamp_min(0.0) * inputs["weights"].float()[0][None, :]
    bound = 4.0 * 2.0**-24 * terms.abs().sum(dim=1)
    assert ((actual - expected).abs() <= bound).all()
    assert (actual.abs() <= bound).all()


def test_glm53_kpool_logits_skipped_blocks() -> None:
    """Blocks with no active pool lane write -inf without decoding or GEMM.

    Covers a boundary block next to skipped blocks, an empty-range row, an
    invalid page-table row and pages_per_block=16 (four -inf write batches per
    AIV for a skipped block).
    """
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        4,
        2048,
        64,
        table_shape=(4, 32),
        starts=[0, 0, 500, 0],
        ends=[2048, 512, 500, 2048],
        table_rows=[0, 1, 2, 99],
    )
    actual, expected = _run(example, inputs, 2048, pages_per_block=16)
    _assert_logits(actual, expected)
    assert torch.isfinite(actual[0]).all()
    assert torch.isfinite(actual[1, :512]).all()
    assert not torch.isfinite(actual[1, 512:]).any()
    assert not torch.isfinite(actual[2]).any()
    assert not torch.isfinite(actual[3]).any()


def test_glm53_kpool_logits_shared_row_pair() -> None:
    """Rows sharing a page-table row decode keys once and keep per-row masks."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        4,
        256,
        8,
        table_shape=(2, 4),
        starts=[0, 64, 0, 8],
        ends=[256, 192, 128, 256],
        table_rows=[0, 0, 1, 1],
    )
    actual, expected = _run(example, inputs, 256)
    _assert_logits(actual, expected)
    assert torch.isfinite(actual[0]).all()
    assert not torch.isfinite(actual[1, :64]).any()
    assert torch.isfinite(actual[1, 64:192]).all()
    assert not torch.isfinite(actual[1, 192:]).any()
    assert torch.isfinite(actual[2, :128]).all()
    assert not torch.isfinite(actual[2, 128:]).any()
    assert not torch.isfinite(actual[3, :8]).any()
    assert torch.isfinite(actual[3, 8:]).all()


def test_glm53_kpool_logits_mixed_row_pairs() -> None:
    """Mixed shared/separate pairs, a skipped pair and a negative-scale fallback."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        6,
        256,
        8,
        table_shape=(2, 4),
        starts=[0, 32, 0, 0, 100, 100],
        ends=[256, 200, 128, 256, 100, 100],
        table_rows=[0, 0, 0, 1, 0, 1],
    )
    scale = inputs["scale_cache"].clone()
    scale[4, :32] = -scale[4, :32]  # row 3's first page (separate pair) takes the fallback
    inputs["scale_cache"] = scale

    actual, expected = _run(example, inputs, 256)
    _assert_logits(actual, expected)
    assert torch.isfinite(actual[0]).all()
    assert not torch.isfinite(actual[1, :32]).any()
    assert torch.isfinite(actual[1, 32:200]).all()
    assert not torch.isfinite(actual[1, 200:]).any()
    assert torch.isfinite(actual[2, :128]).all()
    assert not torch.isfinite(actual[2, 128:]).any()
    assert torch.isfinite(actual[3]).all()
    assert not torch.isfinite(actual[4]).any()
    assert not torch.isfinite(actual[5]).any()


@pytest.mark.parametrize("ppb", [8, 12])
def test_glm53_kpool_logits_asymmetric_pairs(ppb: int) -> None:
    """Keep the active sibling intact across several batches and block boundaries."""
    example = _load_example()
    example.tilelang.disable_cache()
    inputs = _make_case(
        4,
        1536,
        48,
        table_shape=(2, 24),
        starts=[0, 1, 3, 301],
        ends=[1536, 1521, 1500, 301],
        table_rows=[-1, 0, 1, 1],
        invalid_entry=(1, 17, -1),
    )
    actual, expected = _run(example, inputs, 1536, pages_per_block=ppb)
    _assert_logits(actual, expected)
    assert torch.isneginf(actual[0]).all()
    assert torch.isfinite(actual[1, 1:1521]).all()
    assert torch.isneginf(actual[2, 1088:1152]).all()
    assert torch.isfinite(actual[2, 1152:1500]).all()
    assert torch.isneginf(actual[3]).all()


def test_glm53_kpool_logits_asymmetric_windows() -> None:
    """Pairs with only one active row, shared and separate page tables.

    Pair (0,1): row 0 empty, shared table row -> the active row swaps into the
    primary slot. Pair (2,3): row 1 empty, shared. Pair (4,5): row 0 empty,
    separate table rows and an invalid page in the active row. Pair (6,7):
    row 1 empty, separate table rows.
    """
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        8,
        512,
        16,
        table_shape=(6, 8),
        starts=[0, 5, 0, 0, 0, 9, 0, 0],
        ends=[0, 500, 300, 0, 0, 512, 512, 0],
        table_rows=[0, 0, 1, 1, 2, 3, 4, 5],
        invalid_entry=(3, 7, -1),
    )
    actual, expected = _run(example, inputs, 512, pages_per_block=8)
    _assert_logits(actual, expected)
    assert torch.isneginf(actual[0]).all()
    assert torch.isfinite(actual[1, 5:500]).all()
    assert torch.isneginf(actual[1, :5]).all() and torch.isneginf(actual[1, 500:]).all()
    assert torch.isfinite(actual[2, :300]).all() and torch.isneginf(actual[2, 300:]).all()
    assert torch.isneginf(actual[3]).all()
    assert torch.isneginf(actual[4]).all()
    assert torch.isfinite(actual[5, 9:448]).all()
    assert torch.isneginf(actual[5, :9]).all() and torch.isneginf(actual[5, 448:]).all()
    assert torch.isfinite(actual[6]).all()
    assert torch.isneginf(actual[7]).all()


def test_glm53_kpool_logits_invalid_page_entry() -> None:
    """An invalid page inside the active interval must be overwritten with -inf."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        2,
        256,
        4,
        table_shape=(2, 4),
        starts=[0, 0],
        ends=[256, 256],
        invalid_entry=(1, 1, -1),
    )
    actual, expected = _run(example, inputs, 256)
    _assert_logits(actual, expected)
    assert torch.isneginf(actual[1, 64:128]).all()
    assert torch.isfinite(actual[0]).all()


def test_glm53_kpool_logits_invalid_page_variants() -> None:
    """Invalid page metadata must overwrite -inf, even over a NaN replacement page.

    Covers a too-large entry (clamped to the last page), a negative entry and
    an invalid page-table row (both clamped to row 0 or the last row); block 0
    carries a NaN scale so every clamped read that lands on it would leak NaN
    through an additive -inf mask.
    """
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(4, 256, 4, table_shape=(4, 4), starts=[0] * 4, ends=[256] * 4)
    inputs["pool_page_table"] = torch.tensor(
        [
            [1, 2, 99, 1],  # page 2: too-large entry -> clamped to block 3
            [1, -1, 2, 3],  # page 1: negative entry -> clamped to block 0 (NaN)
            [0, 1, 2, 3],
            [0, 1, 2, 3],
        ],
        dtype=torch.int32,
    )
    inputs["page_table_rows"] = torch.tensor([0, 1, 7, -1], dtype=torch.int32)
    scale = inputs["scale_cache"].clone()
    scale[0] = float("nan")
    inputs["scale_cache"] = scale

    actual, expected = _run(example, inputs, 256)
    _assert_logits(actual, expected)
    assert torch.isfinite(actual[0, :128]).all()
    assert torch.isfinite(actual[1, :64]).all()
    assert torch.isneginf(actual[0, 128:192]).all()
    assert torch.isneginf(actual[1, 64:128]).all()
    assert torch.isneginf(actual[2:]).all()


def test_glm53_kpool_logits_zero_blocks() -> None:
    """No physical pages: every entry is invalid, so every pool is -inf."""
    example = _load_example()
    inputs = _make_case(2, 128, 0, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])

    actual = example.glm53_kpool_fp8_mqa_logits(
        *(t.npu() for t in inputs.values()),
        max_num_pools=128,
    ).cpu()
    assert actual.shape == (2, 128)
    assert torch.isinf(actual).all() and (actual < 0).all()


def test_glm53_kpool_logits_non_multiple_max_pools() -> None:
    """max_num_pools not a multiple of the 64-pool tile uses the padded tail."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(
        3,
        100,
        4,
        table_shape=(3, 2),
        starts=[0, 5, 36],
        ends=[100, 99, 100],
    )
    actual, expected = _run(example, inputs, 100)
    _assert_logits(actual, expected)
    assert actual.shape == (3, 100)


def test_glm53_kpool_logits_batched_pages() -> None:
    """Several 64-pool pages per block (batched-page kernel path)."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(8, 1024, 16, table_shape=(8, 16), starts=[0] * 8, ends=[1024] * 8)
    actual, expected = _run(example, inputs, 1024, pages_per_block=4)
    _assert_logits(actual, expected)


def test_glm53_kpool_logits_batched_pages_partial_tile() -> None:
    """Batched pages with a non-page-aligned max_num_pools tail."""
    example = _load_example()
    example.tilelang.disable_cache()

    inputs = _make_case(3, 100, 4, table_shape=(3, 2), starts=[0, 5, 36], ends=[100, 99, 100])
    actual, expected = _run(example, inputs, 100, pages_per_block=3)
    _assert_logits(actual, expected)


def test_glm53_kpool_logits_sixteen_pages_multiple_post_batches() -> None:
    """pages_per_block = 16: the post-processing runs several 2-page batches per
    block, with a partial range and an invalid table entry inside a later batch."""
    example = _load_example()
    example.tilelang.disable_cache()

    # 16 pages of 64 pools = 1,024 pools per block; page 9 (pools 576..639) is invalid.
    inputs = _make_case(
        2,
        1024,
        32,
        table_shape=(2, 16),
        starts=[0, 100],
        ends=[1024, 900],
        invalid_entry=(1, 9, -1),
    )
    actual, expected = _run(example, inputs, 1024, pages_per_block=16)
    _assert_logits(actual, expected)
    assert torch.isneginf(actual[1, 576:640]).all()


def test_glm53_kpool_logits_all_e4m3_codes() -> None:
    """Every finite E4M3 byte pattern must decode to the reference value."""
    example = _load_example()
    example.tilelang.disable_cache()

    num_rows, max_num_pools, num_blocks = 2, 128, 4
    torch.manual_seed(20261105)
    query = (torch.randn(num_rows, GLM53_INDEX_HEADS, GLM53_HEAD_DIM) * 0.5).to(torch.bfloat16)
    weights = torch.rand(num_rows, GLM53_INDEX_HEADS) + 0.1
    # 0x7F / 0xFF are the NaN codes; tile every finite code over the whole cache.
    finite = torch.tensor([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=torch.uint8)
    total = num_blocks * GLM53_PAGE_SIZE * GLM53_HEAD_DIM
    k_cache = finite.repeat(total // finite.numel() + 1)[:total].reshape(num_blocks, GLM53_PAGE_SIZE, GLM53_HEAD_DIM)
    scale_cache = torch.rand(num_blocks, GLM53_PAGE_SIZE) + 0.5
    pool_page_table = torch.arange(num_rows * (max_num_pools // GLM53_PAGE_SIZE), dtype=torch.int32)
    pool_page_table = pool_page_table.reshape(num_rows, max_num_pools // GLM53_PAGE_SIZE) % num_blocks
    page_table_rows = torch.arange(num_rows, dtype=torch.int32)
    pool_starts = torch.zeros(num_rows, dtype=torch.int32)
    pool_ends = torch.full((num_rows,), max_num_pools, dtype=torch.int32)

    expected = example.glm53_kpool_fp8_mqa_logits_reference(
        query,
        k_cache,
        scale_cache,
        weights,
        pool_page_table,
        page_table_rows,
        pool_starts,
        pool_ends,
        max_num_pools=max_num_pools,
    )
    actual = example.glm53_kpool_fp8_mqa_logits(
        query.npu(),
        k_cache.npu(),
        scale_cache.npu(),
        weights.npu(),
        pool_page_table.npu(),
        page_table_rows.npu(),
        pool_starts.npu(),
        pool_ends.npu(),
        max_num_pools=max_num_pools,
    )
    torch.npu.synchronize()
    actual_cpu = actual.cpu()
    _assert_logits(actual_cpu, expected)
    assert torch.isfinite(actual_cpu).all()


def test_glm53_kpool_logits_empty_inputs() -> None:
    """Empty row batch and zero-width output take the no-launch path."""
    example = _load_example()
    inputs = _make_case(2, 128, 4, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])

    out = example.glm53_kpool_fp8_mqa_logits(
        *(t.npu() for t in inputs.values()),
        max_num_pools=0,
    )
    assert out.shape == (2, 0)

    out = example.glm53_kpool_fp8_mqa_logits(
        inputs["query"][:0].npu(),
        inputs["k_cache"].npu(),
        inputs["scale_cache"].npu(),
        inputs["weights"][:0].npu(),
        inputs["pool_page_table"].npu(),
        inputs["page_table_rows"][:0].npu(),
        inputs["pool_starts"][:0].npu(),
        inputs["pool_ends"][:0].npu(),
        max_num_pools=128,
    )
    assert out.shape == (0, 128)


def test_glm53_kpool_logits_rejects_bad_metadata() -> None:
    """Reject metadata that would break the kernel contract."""
    example = _load_example()

    inputs = _make_case(2, 128, 4, table_shape=(2, 2), starts=[0, 0], ends=[128, 128])
    args = dict(
        query=inputs["query"].npu(),
        k_cache=inputs["k_cache"].npu(),
        scale_cache=inputs["scale_cache"].npu(),
        weights=inputs["weights"].npu(),
        pool_page_table=inputs["pool_page_table"].npu(),
        page_table_rows=inputs["page_table_rows"].npu(),
        pool_starts=inputs["pool_starts"].npu(),
        pool_ends=inputs["pool_ends"].npu(),
        max_num_pools=128,
    )

    with pytest.raises(TypeError, match="query must be torch.bfloat16"):
        example.glm53_kpool_fp8_mqa_logits(**{**args, "query": args["query"].float()})
    with pytest.raises(TypeError, match="k_cache must be torch.uint8"):
        example.glm53_kpool_fp8_mqa_logits(**{**args, "k_cache": args["k_cache"].to(torch.int16)})
    with pytest.raises(TypeError, match="pool_page_table must be torch.int32"):
        example.glm53_kpool_fp8_mqa_logits(**{**args, "pool_page_table": args["pool_page_table"].to(torch.int64)})
    with pytest.raises(ValueError, match="max_num_pools must be nonnegative"):
        example.glm53_kpool_fp8_mqa_logits(**{**args, "max_num_pools": -1})
    with pytest.raises(ValueError, match="requires num_heads=32"):
        example.glm53_kpool_fp8_mqa_logits(**{**args, "num_heads": 16})


def test_glm53_kpool_logits_ub_budget() -> None:
    """Keep both kernels under AscendC's 184 KB user-UB limit at pages_per_block=16.

    The memory planner's own budget is 191.75 KB, but AscendC keeps its
    temporary buffers at TMP_UB_OFFSET = 184 KB (Select's scalar mode writes
    the scalar there), so any user buffer above 184 KB can be overwritten at
    run time (seen with pages_per_block=12, where row 1's scales sat at 184 KB).
    """
    example = _load_example()
    example.tilelang.disable_cache()
    sizes = {"half": 2, "bfloat16_t": 2, "int16_t": 2, "uint8_t": 1, "float": 4, "int": 4}
    for kernel in (
        example.glm53_kpool_fp8_mqa_logits_kernel_single,
        example.glm53_kpool_fp8_mqa_logits_kernel,
    ):
        source = kernel(4, 1536, 48, 2, 24, 16).get_kernel_source()
        ends = [
            int(offset) + int(count) * sizes[dtype]
            for dtype, count, offset in re.findall(r"ascend_ub\.GetWithOffset<(\w+)>\((\d+), (\d+)\)", source)
        ]
        assert ends
        assert max(ends) <= 184 * 1024


def test_glm53_kpool_logits_relative_range_mask_and_scale_guard() -> None:
    """Generated code keeps the range mask relative and the scale guard two-stage.

    The range mask compares the in-batch lane index (0..127) against thresholds
    relative to the batch base, so no global pool index is cast to fp32 (exact
    only up to 2**24).  The scale guard reduces the staged scale rows first and
    then the short row-minimum vector, so every reduce has a valid 2-D shape.
    """
    example = _load_example()
    example.tilelang.disable_cache()
    sources = [
        example.glm53_kpool_fp8_mqa_logits_kernel_single(2, 128, 4, 2, 2, 4).get_kernel_source(),
        example.glm53_kpool_fp8_mqa_logits_kernel(4, 128, 4, 2, 2, 4).get_kernel_source(),
    ]
    for source in sources:
        assert "Adds<int, false>(idx[0], idx[0]," not in source
        assert "CompareScalar(m1[0], idx_f[0], ((float)(" in source
        assert "CompareScalar(m2[0], idx_f[0], ((float)(" in source
        assert "kMin, true, 2, 64, -1, 64," in source
        assert "kMin, true, 1, 2, -1, 2," in source
