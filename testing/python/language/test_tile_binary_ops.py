"""T.tile binary operator tests (T.tile.max / T.tile.min).

Self-contained suite: the two operators share the base test classes and kernel
factories defined below, and each operator only supplies a spec. This replaces
the former ``testing/python/base`` shared module so that changes to this file
are always collected by the incremental CI run (it is a real ``test_*.py``).
"""

import pytest
import torch

import tilelang
import tilelang.language as T


# ---------------------------------------------------------------------------
# Precision tolerance table — graded by dtype (NOT a flat 1e-2 for all)
# ---------------------------------------------------------------------------
TOLERANCE = {
    "float32": {"rtol": 1e-5, "atol": 1e-5},
    "float": {"rtol": 1e-5, "atol": 1e-5},
    "float16": {"rtol": 1e-3, "atol": 1e-3},
    "bfloat16": {"rtol": 7.8e-3, "atol": 7.8e-3},
    "int8": {"rtol": 0, "atol": 0},
    "int16": {"rtol": 0, "atol": 0},
    "int32": {"rtol": 0, "atol": 0},
    "uint8": {"rtol": 0, "atol": 0},
    "uint16": {"rtol": 0, "atol": 0},
    "uint32": {"rtol": 0, "atol": 0},
}


# ---------------------------------------------------------------------------
# TileLang dtype string  →  torch dtype
# ---------------------------------------------------------------------------
DTYPE_MAP = {
    "float": torch.float32,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "uint8": torch.uint8,
    "uint16": torch.uint16,
    "uint32": torch.uint32,
}


# ---------------------------------------------------------------------------
# Default pass_configs for Developer mode tests
# ---------------------------------------------------------------------------
DEFAULT_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


# ---------------------------------------------------------------------------
# Assertion helper — handles uint16/uint32 that torch-npu can't compare
# ---------------------------------------------------------------------------
def assert_close_npu(actual, expected, dtype, **override):
    """Compare NPU output with golden reference using dtype-graded tolerance.

    Usage:
        assert_close_npu(result, expected, "float16")
        assert_close_npu(result, expected, "float32", rtol=1e-4)  # override
    """
    tol = {**TOLERANCE.get(dtype, {"rtol": 1e-2, "atol": 1e-2}), **override}
    # torch-npu doesn't support isclose for uint16/uint32
    if dtype in ("uint16", "uint32"):
        int_dtype = getattr(torch, dtype.replace("uint", "int"))
        actual = actual.to(int_dtype)
        expected = expected.to(int_dtype)
    torch.testing.assert_close(actual, expected, **tol)


# ---------------------------------------------------------------------------
# Test data generator — integers for int types, randn for float types
# ---------------------------------------------------------------------------
def make_test_data(shape, dtype, *, low=-100, high=100, device="npu"):
    """Generate random test data appropriate for the dtype.

    - Integer types: uniform random in [low, high]
    - Float types: standard normal
    """
    torch_dtype = DTYPE_MAP[dtype]
    if dtype in ("int8", "int16", "int32", "uint8", "uint16", "uint32"):
        return torch.randint(low, high, shape, dtype=torch_dtype, device=device)
    return torch.randn(shape, dtype=torch_dtype, device=device)


def skip_if_missing(op, attr):
    if not getattr(op, attr):
        pytest.skip(f"No {attr}")


def make_binary_kernel(tile_op):
    """Factory: tensor op tensor -> tensor."""

    def kernel(M, N, block_M, block_N, dtype="float"):
        m_num = M // block_M
        n_num = N // block_N
        VEC_NUM = 2

        @T.prim_func
        def main(
            A: T.Tensor((M, N), dtype),  # type: ignore
            B: T.Tensor((M, N), dtype),  # type: ignore
            C: T.Tensor((M, N), dtype),  # type: ignore
        ):
            with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
                bx = cid // n_num
                by = cid % n_num
                a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
                b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
                c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
                T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
                T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)
                tile_op(c_ub, a_ub, b_ub)
                T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

        return main

    return kernel


def make_1d_kernel(tile_op):
    """Factory: tensor op tensor -> tensor on 1D buffers."""

    def kernel(N, dtype="float"):
        @T.prim_func
        def main(
            A: T.Tensor((N,), dtype),  # type: ignore
            B: T.Tensor((N,), dtype),  # type: ignore
            C: T.Tensor((N,), dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (cid, _):
                a_ub = T.alloc_ub((N,), dtype)
                b_ub = T.alloc_ub((N,), dtype)
                c_ub = T.alloc_ub((N,), dtype)
                T.copy(A, a_ub)
                T.copy(B, b_ub)
                tile_op(c_ub, a_ub, b_ub)
                T.copy(c_ub, C)

        return main

    return kernel


def make_scalar_kernel(tile_op):
    """Factory: tensor op scalar -> tensor."""

    def kernel(M, N, block_M, block_N, scalar, dtype="float"):
        m_num = M // block_M
        n_num = N // block_N

        @T.prim_func
        def main(
            A: T.Tensor((M, N), dtype),  # type: ignore
            B: T.Tensor((M, N), dtype),  # type: ignore
        ):
            with T.Kernel(m_num * n_num, is_npu=True) as (cid, _):
                bx = cid // n_num
                by = cid % n_num
                a_ub = T.alloc_ub((block_M, block_N), dtype)
                b_ub = T.alloc_ub((block_M, block_N), dtype)
                T.copy(A[bx * block_M, by * block_N], a_ub)
                tile_op(b_ub, a_ub, scalar)
                T.copy(b_ub, B[bx * block_M, by * block_N])

        return main

    return kernel


def make_buffload_kernel(tile_op):
    """Factory: tensor op 1D-buffer-element (BufferLoad) -> tensor."""

    def kernel(M, N, m, dtype="float"):
        @T.prim_func
        def main(
            A: T.Tensor((M, N), dtype),  # type: ignore
            S: T.Tensor((m,), dtype),  # type: ignore
            C: T.Tensor((M, N), dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (cid, _):
                a_ub = T.alloc_ub((M, N), dtype)
                s_ub = T.alloc_ub((m,), dtype)
                c_ub = T.alloc_ub((M, N), dtype)
                T.copy(A, a_ub)
                T.copy(S, s_ub)
                tile_op(c_ub, a_ub, s_ub[3])
                T.copy(c_ub, C)

        return main

    return kernel


def make_multidim_buffload_kernel(tile_op):
    """Factory: multi-dimensional buffer-element scalar (S[1, 3]).

    A multi-dimensional scalar BufferLoad resolves to the requested element:
    S[1, 3] reads the element at the dense offset 1 * 8 + 3 = 11, not the
    first index (S.flatten()[1]) the front-end used to forward silently.
    """

    def kernel(M, N, dtype="float"):
        @T.prim_func
        def main(
            A: T.Tensor((M, N), dtype),  # type: ignore
            S: T.Tensor((2, 8), dtype),  # type: ignore
            C: T.Tensor((M, N), dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (cid, _):
                a_ub = T.alloc_ub((M, N), dtype)
                s_ub = T.alloc_ub((2, 8), dtype)
                c_ub = T.alloc_ub((M, N), dtype)
                T.copy(A, a_ub)
                T.copy(S, s_ub)
                tile_op(c_ub, a_ub, s_ub[1, 3])
                T.copy(c_ub, C)

        return main

    return kernel


def run_multidim_buffload_op(kernel_factory, M, N, dtype, target, golden_fn):
    """Multi-dim element access: result must equal golden(a, S[1, 3]).

    The scalar is the element S[1, 3] (dense offset 11), so a regression back
    to "first index participates" (S.flatten()[1] == 1) is detected both by
    the value check and by the explicit inequality guard below.
    """
    func = kernel_factory(M, N, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
    torch.manual_seed(0)
    a = make_test_data((M, N), dtype, device="cpu")
    # Distinct values: S[1, 3] == 11 while S.flatten()[1] == 1.
    s = torch.arange(16, dtype=DTYPE_MAP[dtype]).reshape(2, 8)
    torch.npu.synchronize()
    b = compiled(a.npu(), s.npu())
    torch.npu.synchronize()
    result = b.cpu()
    ref_requested_index = golden_fn(a, s[1, 3])
    ref_first_index = golden_fn(a, s.view(-1)[1])
    assert_close_npu(result, ref_requested_index, dtype)
    assert not torch.allclose(result, ref_first_index), (
        "multi-dim scalar BufferLoad regressed to the first index (S.flatten()[1]) instead of the requested element S[1, 3]"
    )


def make_row_slice_kernel(tile_op):
    """Factory: 2D whole-row slice regions with a per-row BufferLoad scalar."""

    def kernel(M, N, m, dtype="float"):
        @T.prim_func
        def main(
            A: T.Tensor((M, N), dtype),  # type: ignore
            S: T.Tensor((m,), dtype),  # type: ignore
            C: T.Tensor((M, N), dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (cid, _):
                a_ub = T.alloc_ub((M, N), dtype)
                s_ub = T.alloc_ub((m,), dtype)
                c_ub = T.alloc_ub((M, N), dtype)
                T.copy(A, a_ub)
                T.copy(S, s_ub)
                for h_i in range(M):
                    tile_op(c_ub[h_i, :], a_ub[h_i, :], s_ub[h_i % m])
                T.copy(c_ub, C)

        return main

    return kernel


def make_inplace_kernel(tile_op):
    """Factory: dst = dst op src (in-place on UB buffer)."""

    def kernel(M, N, block_M, block_N, dtype="float"):
        m_num = M // block_M
        n_num = N // block_N
        VEC_NUM = 2

        @T.prim_func
        def main(
            A: T.Tensor((M, N), dtype),  # type: ignore
            B: T.Tensor((M, N), dtype),  # type: ignore
            C: T.Tensor((M, N), dtype),  # type: ignore
        ):
            with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
                bx = cid // n_num
                by = cid % n_num
                a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
                b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
                T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
                T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)
                tile_op(a_ub, a_ub, b_ub)
                T.copy(a_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

        return main

    return kernel


def make_src0_mismatch_kernel(tile_op):
    """dst(64) vs src0(128) -> traced-time Python assert (constraint 1)."""

    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), B: T.Tensor((64,), "float16"), C: T.Tensor((64,), "float16")):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((128,), "float16")
            b_ub = T.alloc_ub((64,), "float16")
            c_ub = T.alloc_ub((64,), "float16")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            tile_op(c_ub, a_ub, b_ub)
            T.copy(c_ub, C)

    return main


def make_region_mismatch_kernel(tile_op):
    """src1 BufferRegion(32) vs dst(64) -> traced-time assert (constraint 2)."""

    @T.prim_func
    def main(A: T.Tensor((64,), "float16"), B: T.Tensor((128,), "float16"), C: T.Tensor((64,), "float16")):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((64,), "float16")
            b_ub = T.alloc_ub((128,), "float16")
            c_ub = T.alloc_ub((64,), "float16")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            tile_op(c_ub, a_ub, b_ub[0:32])
            T.copy(c_ub, C)

    return main


def make_buffer_mismatch_kernel(tile_op):
    """src1 Buffer(128) vs dst(64) -> NOT validated (constraint 3): only the
    first dst.size elements participate."""

    @T.prim_func
    def main(A: T.Tensor((64,), "float16"), B: T.Tensor((128,), "float16"), C: T.Tensor((64,), "float16")):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((64,), "float16")
            b_ub = T.alloc_ub((128,), "float16")
            c_ub = T.alloc_ub((64,), "float16")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            tile_op(c_ub, a_ub, b_ub)
            T.copy(c_ub, C)

    return main


def run_binary_op(kernel_factory, M, N, block_M, block_N, dtype, target, golden_fn):
    func = kernel_factory(M, N, block_M, block_N, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
    a = make_test_data((M, N), dtype)
    b = make_test_data((M, N), dtype)
    torch.npu.synchronize()
    c = compiled(a, b)
    assert_close_npu(c, golden_fn(a, b), dtype)


def run_1d_op(kernel_factory, N, dtype, target, golden_fn):
    func = kernel_factory(N, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
    a = make_test_data((N,), dtype)
    b = make_test_data((N,), dtype)
    torch.npu.synchronize()
    c = compiled(a, b)
    assert_close_npu(c, golden_fn(a, b), dtype)


def run_scalar_op(kernel_factory, M, N, block_M, block_N, scalar, dtype, target, golden_fn):
    func = kernel_factory(M, N, block_M, block_N, scalar, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
    a = make_test_data((M, N), dtype)
    torch.npu.synchronize()
    b = compiled(a)
    expected = golden_fn(a, scalar, dtype)
    assert_close_npu(b, expected, dtype)


def run_buffload_op(kernel_factory, M, N, m, dtype, target, golden_fn):
    func = kernel_factory(M, N, m, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
    torch.manual_seed(0)
    a = make_test_data((M, N), dtype, device="cpu")
    if dtype.startswith("float"):
        values = [1.5, 2.0, 0.5, 3.0, 4.0, -1.0, 0.25, 0.75]
    else:
        values = [1, 2, 3, 4, 5, 6, 7, 8]
    s = torch.tensor(values, dtype=DTYPE_MAP[dtype])[:m]
    torch.npu.synchronize()
    b = compiled(a.npu(), s.npu())
    torch.npu.synchronize()
    assert_close_npu(b.cpu(), golden_fn(a, s[3]), dtype)


def run_row_slice_op(kernel_factory, M, N, m, dtype, target, golden_fn):
    func = kernel_factory(M, N, m, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
    torch.manual_seed(0)
    a = make_test_data((M, N), dtype, device="cpu")
    if dtype.startswith("float"):
        values = [1.5, 2.0, 0.5, 3.0, 4.0, -1.0, 0.25, 0.75]
    else:
        values = [1, 2, 3, 4, 5, 6, 7, 8]
    s = torch.tensor(values, dtype=DTYPE_MAP[dtype])[:m]
    torch.npu.synchronize()
    b = compiled(a.npu(), s.npu())
    torch.npu.synchronize()
    ref = torch.stack([golden_fn(a[h], s[h % m]) for h in range(M)])
    assert_close_npu(b.cpu(), ref, dtype)


class BinaryOpSpec:
    def __init__(
        self,
        name,
        tile_op,
        golden,
        supported_dtypes,
        boundary_dtypes=None,
        kernel_tensor=None,
        kernel_scalar=None,
        kernel_inplace=None,
        kernel_1d=None,
        kernel_buffload=None,
        kernel_row_slice=None,
        kernel_multidim_buffload=None,
        mismatch_kernels=None,
        low_priority_dtypes=None,
    ):
        self.name = name
        self.tile_op = tile_op
        self.golden = golden
        self.supported_dtypes = supported_dtypes
        self.boundary_dtypes = boundary_dtypes or ["float16", "float32"]
        self.low_priority_dtypes = list(low_priority_dtypes or [])
        # Mandatory variants: None -> default factory (all binary ops share
        # the same binary_op front-end).
        self.kernel_tensor = kernel_tensor or make_binary_kernel(self.tile_op)
        self.kernel_scalar = kernel_scalar or make_scalar_kernel(self.tile_op)
        self.kernel_inplace = kernel_inplace or make_inplace_kernel(self.tile_op)
        # Optional variants: None -> disabled (skip_if_missing skips them);
        # specs opt in by passing the factory explicitly.
        self.kernel_1d = kernel_1d or None
        self.kernel_buffload = kernel_buffload or None
        self.kernel_row_slice = kernel_row_slice or None
        self.kernel_multidim_buffload = kernel_multidim_buffload or None
        # Size-validation kernels (constraint 1/2/3 checks); None -> disabled.
        self.mismatch_kernels = mismatch_kernels or None

    def scalar_golden(self, a, scalar, dtype):
        if dtype in ("int16", "int32"):
            scalar = int(scalar)
        return self.golden(a, torch.full_like(a, scalar))


@pytest.mark.usefixtures("disable_tilelang_cache", "random_seed")
class _BinaryOpCompile:
    op = None
    _dtype_source = "supported_dtypes"

    def test_compiles(self, dtype):
        skip_if_missing(self.op, "kernel_tensor")
        func = self.op.kernel_tensor(128, 128, 64, 64, dtype)
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target="ascendc")
        assert callable(compiled)

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_compiles_both_targets(self, target):
        skip_if_missing(self.op, "kernel_tensor")
        func = self.op.kernel_tensor(128, 128, 64, 64, self.op.supported_dtypes[0])
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        assert callable(compiled)

    def test_scalar_variant_compiles(self):
        skip_if_missing(self.op, "kernel_scalar")
        func = self.op.kernel_scalar(128, 128, 64, 64, 1.0, self.op.supported_dtypes[0])
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target="ascendc")
        assert callable(compiled)

    @pytest.mark.parametrize("shape", [(64, 64), (128, 256), (256, 128)])
    def test_various_shapes_compile(self, shape):
        skip_if_missing(self.op, "kernel_tensor")
        M, N = shape
        func = self.op.kernel_tensor(M, N, 64, 64, self.op.supported_dtypes[0])
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target="ascendc")
        assert callable(compiled)


@pytest.mark.usefixtures("disable_tilelang_cache", "random_seed")
class _BinaryOpE2E:
    op = None
    _dtype_source = "supported_dtypes"

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_basic_1024x1024(self, dtype, target):
        skip_if_missing(self.op, "kernel_tensor")
        run_binary_op(
            self.op.kernel_tensor,
            1024,
            1024,
            128,
            128,
            dtype,
            target,
            golden_fn=self.op.golden,
        )

    @pytest.mark.parametrize(
        "M,N,block_M,block_N",
        [
            (256, 256, 64, 64),
            (512, 1024, 64, 128),
            (1024, 512, 128, 64),
            (2048, 2048, 128, 128),
        ],
    )
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_various_shapes(self, M, N, block_M, block_N, dtype, target):
        skip_if_missing(self.op, "kernel_tensor")
        run_binary_op(
            self.op.kernel_tensor,
            M,
            N,
            block_M,
            block_N,
            dtype,
            target,
            golden_fn=self.op.golden,
        )

    @pytest.mark.parametrize("M,N", [(100, 200), (107, 145), (255, 513)])
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_tail_blocks(self, M, N, dtype, target):
        """Non-multiple shapes: only full blocks participate (tail dropped).

        M/N are trimmed down to block multiples before launch, so this
        verifies the aligned prefix stays correct; the ragged tail is
        intentionally not covered by the grid.
        """
        skip_if_missing(self.op, "kernel_tensor")
        block_M = 64 if M >= 64 else 32
        block_N = 64 if N >= 64 else 32
        M_aligned = (M // block_M) * block_M
        N_aligned = (N // block_N) * block_N
        run_binary_op(
            self.op.kernel_tensor,
            M_aligned,
            N_aligned,
            block_M,
            block_N,
            dtype,
            target,
            golden_fn=self.op.golden,
        )

    @pytest.mark.parametrize("N", [256])
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_1d(self, N, dtype, target):
        skip_if_missing(self.op, "kernel_1d")
        run_1d_op(self.op.kernel_1d, N, dtype, target, golden_fn=self.op.golden)

    @pytest.mark.parametrize("scalar_val", [2.0])
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_tensor_op_scalar(self, scalar_val, dtype, target):
        skip_if_missing(self.op, "kernel_scalar")
        scalar = scalar_val if dtype not in ("int16", "int32") else int(scalar_val)
        run_scalar_op(
            self.op.kernel_scalar,
            1024,
            1024,
            128,
            128,
            scalar,
            dtype,
            target,
            golden_fn=self.op.scalar_golden,
        )

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_buffload(self, dtype, target):
        skip_if_missing(self.op, "kernel_buffload")
        run_buffload_op(self.op.kernel_buffload, 64, 128, 8, dtype, target, golden_fn=self.op.golden)

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_row_slice_2d(self, dtype, target):
        skip_if_missing(self.op, "kernel_row_slice")
        run_row_slice_op(self.op.kernel_row_slice, 4, 128, 4, dtype, target, golden_fn=self.op.golden)

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_inplace(self, dtype, target):
        skip_if_missing(self.op, "kernel_inplace")
        func = self.op.kernel_inplace(1024, 1024, 128, 128, dtype)
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        a = make_test_data((1024, 1024), dtype)
        b = make_test_data((1024, 1024), dtype)
        torch.npu.synchronize()
        result = compiled(a, b)
        assert_close_npu(result, self.op.golden(a, b), dtype)


@pytest.mark.usefixtures("disable_tilelang_cache", "random_seed")
class _BinaryOpBoundary:
    op = None
    _dtype_source = "boundary_dtypes"

    @pytest.mark.low_priority
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_large_values(self, dtype, target):
        skip_if_missing(self.op, "kernel_tensor")
        torch_dtype = DTYPE_MAP[dtype]
        if dtype == "float32":
            a = torch.full((256, 256), 1e30, dtype=torch_dtype, device="npu")
            b = torch.full((256, 256), 1e30, dtype=torch_dtype, device="npu")
        else:
            a = torch.full((256, 256), 60000.0, dtype=torch_dtype, device="npu")
            b = torch.full((256, 256), 1.0, dtype=torch_dtype, device="npu")
        func = self.op.kernel_tensor(256, 256, 64, 64, dtype)
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        torch.npu.synchronize()
        c = compiled(a, b)
        assert c.shape == (256, 256)

    @pytest.mark.low_priority
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_zeros(self, dtype, target):
        skip_if_missing(self.op, "kernel_tensor")
        torch_dtype = DTYPE_MAP[dtype]
        a = torch.zeros(256, 256, dtype=torch_dtype, device="npu")
        b = torch.zeros(256, 256, dtype=torch_dtype, device="npu")
        func = self.op.kernel_tensor(256, 256, 64, 64, dtype)
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        torch.npu.synchronize()
        c = compiled(a, b)
        assert_close_npu(c, torch.zeros_like(a), dtype)

    @pytest.mark.low_priority
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_negative_values(self, dtype, target):
        skip_if_missing(self.op, "kernel_tensor")
        torch_dtype = DTYPE_MAP[dtype]
        a = torch.full((256, 256), -5.0, dtype=torch_dtype, device="npu")
        b = torch.full((256, 256), 3.0, dtype=torch_dtype, device="npu")
        func = self.op.kernel_tensor(256, 256, 64, 64, dtype)
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        torch.npu.synchronize()
        c = compiled(a, b)
        assert_close_npu(c, self.op.golden(a, b), dtype)

    @pytest.mark.low_priority
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_inf_input(self, target):
        skip_if_missing(self.op, "kernel_tensor")
        if "float16" not in self.op.boundary_dtypes:
            pytest.skip("float16 not in boundary_dtypes")
        a = torch.full((256, 256), float("inf"), dtype=torch.float16, device="npu")
        b = torch.ones(256, 256, dtype=torch.float16, device="npu")
        func = self.op.kernel_tensor(256, 256, 64, 64, "float16")
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        torch.npu.synchronize()
        c = compiled(a, b)
        assert_close_npu(c, self.op.golden(a, b), "float16")

    @pytest.mark.low_priority
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_nan_input(self, target):
        skip_if_missing(self.op, "kernel_tensor")
        if "float16" not in self.op.boundary_dtypes:
            pytest.skip("float16 not in boundary_dtypes")
        a = torch.full((256, 256), float("nan"), dtype=torch.float16, device="npu")
        b = torch.ones(256, 256, dtype=torch.float16, device="npu")
        func = self.op.kernel_tensor(256, 256, 64, 64, "float16")
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        torch.npu.synchronize()
        c = compiled(a, b)
        assert c.shape == (256, 256)
        assert torch.all(torch.isnan(c))

    @pytest.mark.low_priority
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_minimum_shape(self, dtype, target):
        skip_if_missing(self.op, "kernel_tensor")
        run_binary_op(
            self.op.kernel_tensor,
            64,
            64,
            64,
            64,
            dtype,
            target,
            golden_fn=self.op.golden,
        )

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_multidim_buffload_takes_requested_index(self, dtype, target):
        """Multi-dim element access (S[1,3]) resolves to the requested element —
        result equals golden(a, S[1, 3]), not golden(a, S.flatten()[1])."""
        skip_if_missing(self.op, "kernel_multidim_buffload")
        run_multidim_buffload_op(self.op.kernel_multidim_buffload, 64, 128, dtype, target, golden_fn=self.op.golden)

    @pytest.mark.low_priority
    def test_size_mismatch_src0(self):
        """dst vs src0 size mismatch raises at trace time (constraint 1)."""
        skip_if_missing(self.op, "mismatch_kernels")
        with pytest.raises((RuntimeError, AssertionError)):
            self.op.mismatch_kernels[0]()

    @pytest.mark.low_priority
    def test_size_mismatch_region(self):
        """src1 BufferRegion size mismatch raises at trace time (constraint 2)."""
        skip_if_missing(self.op, "mismatch_kernels")
        with pytest.raises((RuntimeError, AssertionError)):
            self.op.mismatch_kernels[1]()

    @pytest.mark.low_priority
    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_buffer_size_unvalidated(self, target):
        """src1 Buffer size is NOT validated (constraint 3): only the first
        dst.size elements participate."""
        skip_if_missing(self.op, "mismatch_kernels")
        torch.manual_seed(0)
        a = torch.randn(64, dtype=torch.float16)
        b = torch.rand(128, dtype=torch.float16)
        func = self.op.mismatch_kernels[2]()
        compiled = tilelang.compile(func, out_idx=[-1], pass_configs=DEFAULT_PASS_CONFIGS, target=target)
        out = compiled(a.npu(), b.npu())
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu().float(), self.op.golden(a, b[:64]).float(), rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Operator specs and concrete test classes
# ---------------------------------------------------------------------------
max_spec = BinaryOpSpec(
    name="max",
    tile_op=T.tile.max,
    golden=torch.maximum,
    supported_dtypes=["float16", "float32", "int16", "int32"],
    low_priority_dtypes=["float16", "int16", "int32"],
    kernel_1d=make_1d_kernel(T.tile.max),
    kernel_buffload=make_buffload_kernel(T.tile.max),
    kernel_row_slice=make_row_slice_kernel(T.tile.max),
    kernel_multidim_buffload=make_multidim_buffload_kernel(T.tile.max),
    mismatch_kernels=(
        lambda: make_src0_mismatch_kernel(T.tile.max),
        lambda: make_region_mismatch_kernel(T.tile.max),
        lambda: make_buffer_mismatch_kernel(T.tile.max),
    ),
)

min_spec = BinaryOpSpec(
    name="min",
    tile_op=T.tile.min,
    golden=torch.minimum,
    supported_dtypes=["float16", "float32", "int16", "int32"],
    low_priority_dtypes=["float16", "int16", "int32"],
    kernel_1d=make_1d_kernel(T.tile.min),
    kernel_buffload=make_buffload_kernel(T.tile.min),
    kernel_row_slice=make_row_slice_kernel(T.tile.min),
    kernel_multidim_buffload=make_multidim_buffload_kernel(T.tile.min),
    mismatch_kernels=(
        lambda: make_src0_mismatch_kernel(T.tile.min),
        lambda: make_region_mismatch_kernel(T.tile.min),
        lambda: make_buffer_mismatch_kernel(T.tile.min),
    ),
)


class TestTileMaxCompile(_BinaryOpCompile):
    op = max_spec


class TestTileMaxE2E(_BinaryOpE2E):
    op = max_spec


class TestTileMaxBoundary(_BinaryOpBoundary):
    op = max_spec


class TestTileMinCompile(_BinaryOpCompile):
    op = min_spec


class TestTileMinE2E(_BinaryOpE2E):
    op = min_spec


class TestTileMinBoundary(_BinaryOpBoundary):
    op = min_spec
