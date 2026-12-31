import os
import random
import traceback

import pytest

import torch
import torch.nn as nn

import tilelang
import tilelang.language as T
import tilelang.language.reduce_ascend as reduce_ascend_lang

tir = tilelang.tvm.tir

"""
This is an element-wise pytest automation test suite.
All test cases are written and executed at the Developer Level.
"""

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@pytest.fixture(scope="session", autouse=True)
def clear_cache():
    """Clear tilelang cache before tests"""
    tilelang.cache.clear_cache()
    yield


@pytest.fixture
def setup_random_seed():
    """Set random seed for reproducibility"""
    torch.manual_seed(0)
    yield


def assert_close_npu(actual, expected, dtype, rtol=1e-2, atol=1e-2, **kwargs):
    """Helper function to handle uint16/uint32 dtype for torch.testing.assert_close

    torch-npu doesn't support isclose operations for uint16/uint32 dtype,
    so we convert to int16/int32 for comparison when needed.
    """
    if dtype == "uint16":
        torch.testing.assert_close(actual.to(torch.int16), expected.to(torch.int16), rtol=rtol, atol=atol, **kwargs)
    elif dtype == "uint32":
        torch.testing.assert_close(actual.to(torch.int32), expected.to(torch.int32), rtol=rtol, atol=atol, **kwargs)
    elif dtype in ("int8", "uint8"):
        torch.testing.assert_close(actual.to(torch.int16), expected.to(torch.int16), rtol=rtol, atol=atol, **kwargs)
    else:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, **kwargs)


def _get_reduce_fn(op: str):
    reduce_fns = {
        "sum": T.reduce_sum,
        "max": T.reduce_max,
        "min": T.reduce_min,
    }
    return reduce_fns[op]


def vec_abs(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.abs(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_abs(M, N, block_M, block_N, dtype, target):
    func = vec_abs(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()
    b = func(a)

    ref_b = torch.abs(a)
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_abs(dtype, target, shape):
    M, N = shape
    run_test_abs(M, N, 128, 256, dtype, target=target)


def vec_add_auto_copy(M, N, block_M, block_N, dtype="float"):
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

            for i, j in T.Parallel(block_M // VEC_NUM, block_N):
                C[bx * block_M + vid * block_M // VEC_NUM + i, by * block_N + j] = a_ub[i, j] + b_ub[i, j]

    return main


def run_test_add_auto_copy(M, N, block_M, block_N, dtype, target):
    func = vec_add_auto_copy(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(0, 100, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(0, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        b = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)
    ref_c = a + b
    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


add_dtype_target_params = [
    ("float", "ascendc"),
    ("float16", "ascendc"),
    ("float", "pto"),
    ("float16", "pto"),
    pytest.param("int16", "pto", marks=pytest.mark.low_priority),
    pytest.param("int32", "pto", marks=pytest.mark.low_priority),
]


@pytest.mark.parametrize("dtype,target", add_dtype_target_params)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_add_auto_copy(dtype, target, shape):
    M, N = shape
    run_test_add_auto_copy(M, N, 128, 128, dtype, target=target)


def vec_add_developer(M, N, block_M, block_N, dtype="float"):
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

            for i, j in T.Parallel(block_M // VEC_NUM, block_N):
                c_ub[i, j] = a_ub[i, j] + b_ub[i, j]

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_add_developer(M, N, block_M, block_N, dtype, target):
    func = vec_add_developer(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(0, 100, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(0, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        b = torch.randn(M, N, dtype=torch_dtype).npu()
    torch.npu.synchronize()

    c = func(a, b)
    ref_c = a + b
    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype,target", add_dtype_target_params)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_add_developer(dtype, target, shape):
    M, N = shape
    run_test_add_developer(M, N, 128, 128, dtype, target=target)


def adds(M, N, block_M, block_N, scalar, dtype="float"):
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
            T.tile.add(b_ub, a_ub, scalar)
            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


def run_test_adds(M, N, block_M, block_N, scalar, dtype, target):
    func = adds(M, N, block_M, block_N, scalar, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(0, 100, (M, N), dtype=torch_dtype).npu()
        ref_b = a + int(scalar)
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        ref_b = a + scalar

    b = func(a)
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_adds(dtype, target, shape):
    M, N = shape
    scalar = 2.0 if dtype in ["float", "float16"] else 2
    run_test_adds(M, N, 64, 32, scalar, dtype, target=target)


def max_scalar_from_multidim_buffer(M, N, block_M, block_N, dtype="float16", scope="ub"):
    # "ub" resolves the scope at parse time; "shared" is only inferred as UB
    # later by AscendInferBufferScope, so the scalar read must be addressed
    # against the post-inference layout.
    alloc = T.alloc_ub if scope == "ub" else T.alloc_shared

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((2, 8), dtype),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((block_M, block_N), dtype)
            s_ub = alloc((2, 8), dtype)
            c_ub = T.alloc_ub((block_M, block_N), dtype)
            T.copy(A, a_ub)
            T.copy(S, s_ub)
            # Multi-dim BufferLoad must resolve to S[1, 3], not S.flatten()[1].
            T.tile.max(c_ub, a_ub, s_ub[1, 3])
            T.copy(c_ub, C)

    return main


@pytest.mark.parametrize("dtype", ["float16", "float"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("scope", ["ub", "shared"])
def test_binary_scalar_from_multidim_buffer(dtype, target, scope, setup_random_seed):
    # float16: 8 halves per row exercise the 32B-padded UB row stride;
    # float: 8 floats per row keep the dense row-major stride.
    M, N = 128, 128
    func = max_scalar_from_multidim_buffer(M, N, M, N, dtype, scope)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    # Distinct values: s[1, 3] == 11 while s.flatten()[1] == 1.
    s = torch.arange(16, dtype=torch_dtype).reshape(2, 8).npu()

    c = func(a, s)
    torch.npu.synchronize()

    ref_true_index = torch.max(a, s[1, 3])
    ref_first_index = torch.max(a, s.view(-1)[1])
    assert not torch.allclose(c, ref_first_index)
    torch.testing.assert_close(c, ref_true_index, rtol=1e-2, atol=1e-2)


def max_scalar_from_gm_input(M, N, block_M, block_N, dtype="float16"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((2, 8), dtype),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((block_M, block_N), dtype)
            c_ub = T.alloc_ub((block_M, block_N), dtype)
            T.copy(A, a_ub)
            # The scalar is loaded straight from the GM input tensor.
            T.tile.max(c_ub, a_ub, S[1, 3])
            T.copy(c_ub, C)

    return main


@pytest.mark.parametrize("dtype", ["float16", "float"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_binary_scalar_from_gm_input(dtype, target, setup_random_seed):
    # GM keeps the dense layout, so S[1, 3] is at the dense offset 11.
    M, N = 128, 128
    func = max_scalar_from_gm_input(M, N, M, N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    s = torch.arange(16, dtype=torch_dtype).reshape(2, 8).npu()

    c = func(a, s)
    torch.npu.synchronize()

    ref_true_index = torch.max(a, s[1, 3])
    ref_first_index = torch.max(a, s.view(-1)[1])
    assert not torch.allclose(c, ref_first_index)
    torch.testing.assert_close(c, ref_true_index, rtol=1e-2, atol=1e-2)


def bitwise_and(M, N, block_M, block_N, dtype="int16"):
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
            T.tile.bitwise_and(c_ub, a_ub, b_ub)
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_and(M, N, block_M, block_N, dtype, target):
    func = bitwise_and(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.int16 if dtype == "int16" else torch.uint16
    a = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()
    b = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)
    ref_c = a & b
    assert_close_npu(c, ref_c, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["int16", pytest.param("uint16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_and(dtype, target, shape):
    M, N = shape
    run_test_bitwise_and(M, N, 128, 256, dtype, target=target)


# ---- Factcheck: extended dtype coverage for bitwise_and ----

_TORCH_INT_DTYPE = {
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "uint16": torch.uint16,
    "int32": torch.int32,
    "uint32": torch.uint32,
}

# Block size per dtype so 3 UB buffers (VEC_NUM=2) fit within 196 KB.
_BITWISE_BLOCK_M = {
    "int8": 128,
    "uint8": 128,
    "int16": 128,
    "uint16": 128,
    "int32": 64,
    "uint32": 64,
}


def run_test_bitwise_and_ext(dtype, target):
    """Extended bitwise_and test supporting int8/uint8/int32/uint32."""
    M, N = 1024, 1024
    block_M = _BITWISE_BLOCK_M[dtype]
    block_N = 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N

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
            T.tile.bitwise_and(c_ub, a_ub, b_ub)
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE[dtype]
    a = torch.randint(0, 100, (M, N), dtype=td).npu()
    b = torch.randint(0, 100, (M, N), dtype=td).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = a & b
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("target", ["pto"])
def test_bitwise_and_int8_uint8(dtype, target):
    """int8/uint8 are supported on the PTO backend only."""
    run_test_bitwise_and_ext(dtype, target)


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_and_buffer_region(target):
    """BufferRegion slices are supported as operands."""
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N
    dtype = "int16"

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
            T.tile.bitwise_and(
                c_ub[0 : block_M // VEC_NUM, 0:block_N],
                a_ub[0 : block_M // VEC_NUM, 0:block_N],
                b_ub[0 : block_M // VEC_NUM, 0:block_N],
            )
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(0, 100, (M, N), dtype=torch.int16).npu()
    b = torch.randint(0, 100, (M, N), dtype=torch.int16).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = a & b
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


def run_test_bitwise_and_slice_contiguous(target, mode):
    """Contiguous slices with non-zero offsets must process exactly the slice.

    Every element outside the slice keeps its sentinel value untouched,
    pinning the contiguous-slice contract: only physically contiguous
    regions (full-width row ranges or single-row column ranges) are valid.
    """
    shape = (4, 32)
    dtype = "int16"

    if mode == "row-range":

        @T.prim_func
        def main(
            A: T.Tensor(shape, dtype),  # type: ignore
            B: T.Tensor(shape, dtype),  # type: ignore
            C_in: T.Tensor(shape, dtype),  # type: ignore
            C_out: T.Tensor(shape, dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (_, vid):
                a_ub = T.alloc_ub(shape, dtype)
                b_ub = T.alloc_ub(shape, dtype)
                c_ub = T.alloc_ub(shape, dtype)
                if vid == 0:
                    T.copy(A, a_ub)
                    T.copy(B, b_ub)
                    T.copy(C_in, c_ub)
                    T.tile.bitwise_and(c_ub[2:4, 0:32], a_ub[2:4, 0:32], b_ub[2:4, 0:32])
                    T.copy(c_ub, C_out)

    else:

        @T.prim_func
        def main(
            A: T.Tensor(shape, dtype),  # type: ignore
            B: T.Tensor(shape, dtype),  # type: ignore
            C_in: T.Tensor(shape, dtype),  # type: ignore
            C_out: T.Tensor(shape, dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (_, vid):
                a_ub = T.alloc_ub(shape, dtype)
                b_ub = T.alloc_ub(shape, dtype)
                c_ub = T.alloc_ub(shape, dtype)
                if vid == 0:
                    T.copy(A, a_ub)
                    T.copy(B, b_ub)
                    T.copy(C_in, c_ub)
                    T.tile.bitwise_and(c_ub[0:1, 16:32], a_ub[0:1, 16:32], b_ub[0:1, 16:32])
                    T.copy(c_ub, C_out)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(1, 100, shape, dtype=torch.int16).npu()
    b = torch.randint(1, 100, shape, dtype=torch.int16).npu()
    sentinel = torch.arange(1000, 1000 + shape[0] * shape[1], dtype=torch.int16).reshape(shape)
    c_out = func(a, b, sentinel.npu())
    torch.npu.synchronize()
    out = c_out.cpu()
    rows, cols = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    expected = (rows >= 2) if mode == "row-range" else ((rows == 0) & (cols >= 16))
    assert bool((out[~expected] == sentinel[~expected]).all()), "out-of-slice sentinel corrupted"
    assert bool((out[expected] == (a.cpu() & b.cpu())[expected]).all()), "wrong values inside the slice"


@pytest.mark.parametrize(
    "mode",
    [
        "row-range",
        "row+col",
    ],
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_and_slice_contiguous(mode, target):
    run_test_bitwise_and_slice_contiguous(target, mode)


def test_bitwise_and_noncontiguous_region_rejected():
    """Non flat-contiguous BufferRegions are rejected at trace time.

    binary_op lowers a region to a single linear vector operation, so
    column-offset slices would silently lose their per-row layout; the
    frontend validation rejects them with a clear ValueError instead
    (see test_binary_op_region_validation). Lock the protection in for
    bitwise_and specifically.
    """
    dst = tir.decl_buffer((2, 32), "int16", scope="shared.ub")
    src0 = tir.decl_buffer((2, 32), "int16", scope="shared.ub")
    src1 = tir.decl_buffer((2, 32), "int16", scope="shared.ub")
    with pytest.raises(ValueError, match=r"must be contiguous when flattened"):
        T.tile.bitwise_and(dst[:, 16:32], src0[:, 16:32], src1[:, 16:32])


def run_test_bitwise_and_uint8_odd_width(shape, target):
    """uint8 odd-width tiles must not drop the tail byte on the PTO path."""
    dtype = "uint8"

    @T.prim_func
    def main(
        A: T.Tensor(shape, dtype),  # type: ignore
        B: T.Tensor(shape, dtype),  # type: ignore
        C: T.Tensor(shape, dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            a_ub = T.alloc_ub(shape, dtype)
            b_ub = T.alloc_ub(shape, dtype)
            c_ub = T.alloc_ub(shape, dtype)
            if vid == 0:
                T.copy(A, a_ub)
                T.copy(B, b_ub)
                T.tile.bitwise_and(c_ub, a_ub, b_ub)
                T.copy(c_ub, C)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(0, 100, shape, dtype=torch.uint8).npu()
    b = torch.randint(0, 100, shape, dtype=torch.uint8).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = a & b
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape",
    [
        (255,),
        (4, 101),
    ],
    ids=["odd-1d", "odd-2d"],
)
@pytest.mark.parametrize("target", ["pto"])
def test_bitwise_and_uint8_odd_width(shape, target):
    """PTO widens uint8 via uint16 reinterpreting; odd valid widths must not
    lose the tail byte (the u16 view used floor(ColValid / 2))."""
    run_test_bitwise_and_uint8_odd_width(shape, target)


def axpy(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        InitialDst: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.copy(InitialDst[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.axpy(b_ub, a_ub, 2.0)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_axpy(M, N, block_M, block_N, dtype, target):
    func = axpy(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    initial_dst = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a, initial_dst)

    ref_b = a * 2.0 + initial_dst
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_axpy(dtype, target, shape):
    M, N = shape
    run_test_axpy(M, N, 128, 256, dtype, target)


def axpy_slice(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.tile.fill(b_ub, 0)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.axpy(b_ub[i, :], a_ub[i, :], 2.0)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def vec_silu(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N), dtype)
            b_ub = T.alloc_ub((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)

            T.tile.silu(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


def run_test_silu(M, N, block_M, block_N, dtype, target):
    func = vec_silu(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    result = func(a)

    ref_result = torch.nn.functional.silu(a)
    torch.testing.assert_close(result, ref_result, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
@pytest.mark.parametrize("shape", [(256, 256), pytest.param((512, 512), marks=pytest.mark.low_priority)])
def test_silu(dtype, target, shape):
    M, N = shape
    run_test_silu(M, N, 128, 128, dtype, target)


def activation_inplace(op_name, N, dtype="float"):
    op = {
        "relu": T.tile.relu,
    }[op_name]

    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),  # type: ignore
        B: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((N,), dtype)
            T.copy(A, a_ub)
            op(a_ub, a_ub)
            T.copy(a_ub, B)

    return main


def leaky_relu_inplace(N, alpha, dtype="float"):
    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),  # type: ignore
        B: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((N,), dtype)
            T.copy(A, a_ub)
            T.tile.leaky_relu(a_ub, a_ub, alpha)
            T.copy(a_ub, B)

    return main


def vec_silu_inplace(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N), dtype)

            # in-place: dst == src (the whole buffer)
            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.silu(a_ub, a_ub)
            T.copy(a_ub, B[bx * block_M, by * block_N])

    return main


def run_test_activation_inplace(func, golden, N, dtype, target):
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = compiled(a)

    torch.testing.assert_close(b, golden(a), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_relu_inplace(dtype, target):
    run_test_activation_inplace(activation_inplace("relu", 256, dtype), torch.relu, 256, dtype, target)


@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_leaky_relu_inplace(dtype, target):
    run_test_activation_inplace(leaky_relu_inplace(256, 0.1, dtype), lambda a: torch.nn.functional.leaky_relu(a, 0.1), 256, dtype, target)


def activation_out_of_place(op_name, N, dtype="float"):
    op = {
        "sigmoid": T.tile.sigmoid,
        "silu": T.tile.silu,
    }[op_name]

    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),  # type: ignore
        B: T.Tensor((N,), dtype),  # type: ignore
        C: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((N,), dtype)
            b_ub = T.alloc_ub((N,), dtype)
            T.copy(A, a_ub)
            op(b_ub, a_ub)
            T.copy(b_ub, B)
            T.copy(a_ub, C)

    return main


def run_test_src_after_call(func, golden, N, dtype, target):
    """Check dst correctness and src contents after an out-of-place call.

    Both backends leave src unchanged: the PTO lowering now computes through
    an internal scratch buffer instead of rewriting src (fixed together with
    in-place silu/sigmoid).
    """
    compiled = tilelang.compile(func, out_idx=None, pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(N, dtype=torch_dtype).npu()
    b = torch.zeros(N, dtype=torch_dtype).npu()
    c = torch.zeros(N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    compiled(a, b, c)

    torch.testing.assert_close(b, golden(a), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(c, a, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_sigmoid_src_after_call(dtype, target):
    run_test_src_after_call(activation_out_of_place("sigmoid", 256, dtype), torch.sigmoid, 256, dtype, target)


@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_silu_src_after_call(dtype, target):
    run_test_src_after_call(activation_out_of_place("silu", 256, dtype), lambda a: a * torch.sigmoid(a), 256, dtype, target)


def run_test_silu_inplace(M, N, block_M, block_N, dtype, target):
    func = vec_silu_inplace(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    result = func(a)
    ref = torch.nn.functional.silu(a)

    torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(256, 256), pytest.param((512, 512), marks=pytest.mark.low_priority)])
def test_silu_inplace(dtype, target, shape):
    M, N = shape
    run_test_silu_inplace(M, N, 128, 128, dtype, target)


def vec_silu_reinterpretcast_shared(M, N, src_region=False, dtype="float", chained=False):
    """dst and src are two differently-named buffers that share one storage
    slab through T.reinterpretcast (optionally chained). This must take the
    source-preserving path: the final division needs the original input after
    dst has been overwritten. With src_region=True, src is passed as a
    BufferRegion whose .buffer attribute is a fresh Python wrapper of the
    storage's Buffer: this pins the wrapper-identity case in _is_aliased."""
    casttype = "float" if dtype == "float" else "half"

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            x_ub = T.alloc_ub((M, N), dtype)
            y_ub = T.alloc_ub((M, N), dtype)
            z_ub = T.alloc_ub((M, N), dtype)
            T.copy(A, x_ub)
            T.reinterpretcast(y_ub, x_ub, casttype)
            if chained:
                T.reinterpretcast(z_ub, y_ub, casttype)
                T.tile.silu(z_ub, x_ub)
                T.copy(z_ub, B)
            elif src_region:
                T.tile.silu(y_ub, x_ub[0:M, 0:N])
                T.copy(y_ub, B)
            else:
                T.tile.silu(y_ub, x_ub)
                T.copy(y_ub, B)

    return main


def run_test_silu_reinterpretcast_shared(M, N, dtype, target, chained, src_region=False):
    func = vec_silu_reinterpretcast_shared(M, N, src_region, dtype, chained)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    # Fixed pattern covering 2 (the reviewer case) plus representative
    # positives, negatives and zero; the rest stays varying via a seeded tail.
    base = torch.tensor(
        [2.0, -2.0, 1.0, 0.0, 3.0, -1.0, 0.5, -0.5],
        dtype=torch_dtype,
    )
    torch.manual_seed(0)
    tail = torch.randn(M * N - base.numel(), dtype=torch_dtype)
    a = torch.cat([base, tail]).reshape(M, N).npu()

    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()

    ref = a * torch.sigmoid(a)
    torch.testing.assert_close(b, ref, rtol=1e-2, atol=1e-2)

    # Generated-code check: the frontend must have inserted the aliasing copy
    # so the PTO backend never picks the unprotected TSiluNoAlias sequence on
    # two names that alias.
    src = func.get_kernel_source()
    assert "silu_alias_tmp" in src


@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_silu_reinterpretcast_shared_region_src(target):
    """src as a BufferRegion over the shared storage (fresh Python wrapper of
    the aliased Buffer): the wrapper-identity case in _is_aliased."""
    run_test_silu_reinterpretcast_shared(64, 64, "float", target, False, src_region=True)


@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("chained", [False, pytest.param(True, marks=pytest.mark.low_priority)])
def test_silu_reinterpretcast_shared(dtype, target, chained):
    run_test_silu_reinterpretcast_shared(64, 64, dtype, target, chained)


def vec_sigmoid_inplace(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.sigmoid(a_ub, a_ub)  # in-place: dst == src
            T.copy(a_ub, B[bx * block_M, by * block_N])

    return main


def run_test_sigmoid_inplace(M, N, block_M, block_N, dtype, target):
    func = vec_sigmoid_inplace(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    result = func(a)

    torch.testing.assert_close(result, torch.sigmoid(a), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(256, 256), pytest.param((512, 512), marks=pytest.mark.low_priority)])
def test_sigmoid_inplace(dtype, target, shape):
    M, N = shape
    run_test_sigmoid_inplace(M, N, 128, 128, dtype, target)


def vec_mul_add_dst(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
        C: T.Tensor((M, N), dtype),
        D: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)
            T.copy(C[bx * block_M + vid * block_M // VEC_NUM, by * block_N], c_ub)

            T.tile.mul_add_dst(c_ub, a_ub, b_ub)

            T.copy(c_ub, D[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_mul_add_dst(M, N, block_M, block_N, dtype, target):
    func = vec_mul_add_dst(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    b = torch.randn(M, N, dtype=torch_dtype).npu()
    c = torch.randn(M, N, dtype=torch_dtype).npu()
    d = torch.zeros(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    result = func(a, b, c, d)

    ref_result = a * b + c
    torch.testing.assert_close(result, ref_result, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_mul_add_dst(dtype, target, shape):
    M, N = shape
    run_test_mul_add_dst(M, N, 64, 128, dtype, target)


def run_test_axpy_slice(M, N, block_M, block_N, target):
    func = axpy_slice(M, N, block_M, block_N)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = a * 2.0
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_axpy_slice(target, shape):
    M, N = shape
    run_test_axpy_slice(M, N, 128, 256, target)


def bilinear_interpolation(mask, h_repeat, repeat_mode, dst_blk_stride, v_r_offset, v_repeat, src0, src0offset_int, src0offset, src1):
    m_num = 1
    n_num = 1

    VEC_NUM = 1

    @T.prim_func
    def main(
        src0: T.Tensor((src0.shape[0], src0.shape[1]), "float16"),  # type: ignore
        src0_offset: T.Tensor((src0offset.shape[0], src0offset.shape[1]), "uint32"),  # type: ignore
        src1: T.Tensor((src1.shape[0], src1.shape[1]), "float16"),  # type: ignore
        dst: T.Tensor((src0.shape[0], src0.shape[1] // 2), "float16"),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            src0_ub = T.alloc_ub((src0.shape[0] // VEC_NUM, src0.shape[1]), "float16")
            src0_offset_ub = T.alloc_ub((src0offset.shape[0] // VEC_NUM, src0offset.shape[1]), "uint32")
            src1_ub = T.alloc_ub((src1.shape[0] // VEC_NUM, src1.shape[1]), "float16")
            dst_ub = T.alloc_ub((src0.shape[0] // VEC_NUM, src0.shape[1] // 2), "float16")

            T.copy(src0[0, 0], src0_ub)
            T.copy(src0_offset[0, 0], src0_offset_ub)
            T.copy(src1[0, 0], src1_ub)

            T.tile.bilinear_interpolation(
                dst_ub,
                src0_ub,
                src0_offset_ub,
                src1_ub,
                mask,
                h_repeat,
                repeat_mode,
                dst_blk_stride,
                v_r_offset,
                v_repeat,
            )

            T.copy(dst_ub, dst[0, 0])

    return main


def fun_ref(a, b, c, hRepeat, vRepeat, repeatMode, vROffset):
    a = a.flatten()
    b = b.flatten()
    c = c.flatten()
    re = []

    if repeatMode:
        for k in range(vRepeat):
            s = torch.zeros(128, dtype=torch.float16).npu()  # 初始化累加器
            r = torch.zeros(128 * hRepeat, dtype=torch.float16).npu()
            for i in range(hRepeat):
                for j in range(8):
                    idx = b[k * 8 * hRepeat + i * 8 + j].to(torch.int64) // 32
                    r[i * 128 + j * 16 : i * 128 + (j + 1) * 16] = a[idx * 16 : (idx + 1) * 16] * c[k * 8 * hRepeat + i * 8 + j]
                s += r[i * 128 : (i + 1) * 128]
            re.append(s)
    else:
        for k in range(vRepeat):
            s = torch.zeros(128, dtype=torch.float16).npu()
            r = torch.zeros(128 * hRepeat, dtype=torch.float16).npu()
            for i in range(hRepeat):
                for j in range(8):
                    idx = b[k * 8 * hRepeat + i * 8 + j].to(torch.int64) // 32
                    r[i * 128 + j * 16 : i * 128 + (j + 1) * 16] = a[idx * 16 : (idx + 1) * 16] * c[k * hRepeat + i]
                s += r[i * 128 : (i + 1) * 128]
            re.append(s)
    return torch.cat(re, dim=0).flatten()


def run_test_bilinear_interpolation(target):
    src0 = torch.arange(1, 513, dtype=torch.float16).reshape(1, -1).npu()
    src0offset_int = torch.arange(0, 1024, 32, dtype=torch.int64).reshape(1, -1).npu()
    src0offset = src0offset_int.to(dtype=torch.uint32)
    src1 = torch.arange(2, 18, dtype=torch.float16).reshape(1, -1).npu()
    hRepeat = 2
    mask1 = 128
    repeatMode = False
    dstBlkStride = 1
    vROffset = 128
    vRepeat = 2
    mask0 = 0
    func = bilinear_interpolation(mask1, hRepeat, repeatMode, dstBlkStride, vROffset, vRepeat, src0, src0offset_int, src0offset, src1)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    c = func(src0, src0offset, src1)

    if vROffset > 128:
        outsize = vRepeat * vROffset
    else:
        outsize = vRepeat * 128

    out = fun_ref(src0, src0offset, src1, hRepeat, vRepeat, repeatMode, vROffset)

    out_real = torch.zeros(outsize, dtype=torch.float16).npu()
    if mask0 == 0:
        for i in range(vRepeat):
            n = mask1 // 16
            l = mask1 % 16
            for j in range(n):
                out_real[i * vROffset + j * 16 : i * vROffset + (j + 1) * 16] = out[i * 128 + j * 16 : i * 128 + (j + 1) * 16]
            out_real[i * vROffset + n * 16 : i * vROffset + n * 16 + l] = out[i * 128 + n * 16 : i * 128 + n * 16 + l]

    ref_c = out_real[: vRepeat * 128].unsqueeze(0)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("target", ["ascendc"])
def test_bilinear_interpolation(target):
    run_test_bilinear_interpolation(target)


def bitwise_lshift(M, N, block_M, block_N, scalarvalue, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_lshift(b_ub, a_ub, scalarvalue)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_lshift(M, N, block_M, block_N, scalarvalue, dtype, target):
    func = bitwise_lshift(M, N, block_M, block_N, scalarvalue, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
    }
    torch_dtype = torch_dtype_map[dtype]
    a = torch.randint(low=1, high=101, size=(M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    # Compute reference on CPU to avoid NPU dtype limitations
    a_cpu = a.cpu()
    ref_b = (pow(2, scalarvalue) * a_cpu).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "int16",
        "int32",
        pytest.param("uint16", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_lshift(dtype, target, shape):
    M, N = shape
    max_shift = 16 if dtype in ["int16", "uint16"] else 32
    scalarvalue = random.randint(1, max_shift)
    run_test_bitwise_lshift(M, N, 128, 256, scalarvalue=scalarvalue, dtype=dtype, target=target)


def bitwise_lshift_slice(M, N, block_M, block_N, scalarvalue, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.bitwise_lshift(b_ub[i, :], a_ub[i, :], scalarvalue)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_lshift_slice(M, N, block_M, block_N, scalarvalue, dtype, target):
    func = bitwise_lshift_slice(M, N, block_M, block_N, scalarvalue, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
    }
    torch_dtype = torch_dtype_map[dtype]
    a = torch.randint(low=1, high=101, size=(M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    # Compute reference on CPU to avoid NPU dtype limitations
    a_cpu = a.cpu()
    ref_b = (pow(2, scalarvalue) * a_cpu).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["int16", "int32", pytest.param("uint16", marks=pytest.mark.low_priority), pytest.param("uint32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_lshift_slice(dtype, target, shape):
    M, N = shape
    max_shift = 16 if dtype in ["int16", "uint16"] else 32
    scalarvalue = random.randint(1, max_shift)
    run_test_bitwise_lshift_slice(M, N, 128, 256, scalarvalue=scalarvalue, dtype=dtype, target=target)


def _lshift_tensor_reference(a_cpu, s_cpu, width, signed):
    """Fixed-width logical left-shift reference (unsigned bit-pattern math).

    Avoids signed C/C++ left-shift UB: shift the zero-extended bit pattern by a
    non-negative shift amount and mask back to the element width.
    """
    mask = (1 << width) - 1
    a_codes = a_cpu.to(torch.int64) & mask
    s_codes = s_cpu.to(torch.int64)
    ref_codes = (a_codes << s_codes) & mask
    if signed:
        sign_bit = 1 << (width - 1)
        torch_dtype = torch.int16 if width == 16 else torch.int32
        return torch.where(ref_codes >= sign_bit, ref_codes - (1 << width), ref_codes).to(torch_dtype)
    torch_dtype = torch.uint16 if width == 16 else torch.uint32
    return ref_codes.to(torch_dtype)


def bitwise_lshift_tensor(M, N, block_M, block_N, dtype="int16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            s_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(S[bx * block_M + vid * block_M // VEC_NUM, by * block_N], s_ub)
            T.tile.bitwise_lshift(b_ub, a_ub, s_ub)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_lshift_tensor(M, N, block_M, block_N, dtype, target):
    func = bitwise_lshift_tensor(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    width = 16 if dtype in ["int16", "uint16"] else 32
    signed = dtype.startswith("int")
    torch_dtype = {"int16": torch.int16, "int32": torch.int32, "uint16": torch.uint16, "uint32": torch.uint32}[dtype]
    mask = (1 << width) - 1

    total = M * N
    idx = torch.arange(total, dtype=torch.int64)
    # Deterministic pseudo-random bit patterns for broad per-element coverage.
    # s_codes = idx % width gives per-element shift amounts spanning
    # [0, width-1], so shift 0 and shift width-1 both occur and different
    # elements get different shifts (distinguishing TSHL from a scalar TSHLS).
    a_codes = (idx * 0x9E3779B1) & mask
    s_codes = idx % width

    # Explicitly plant a handful of key bit patterns at the head, each with a
    # specific legal shift amount: 0, 1, the highest bit only (also with a
    # NON-ZERO shift), all-ones, and alternating patterns.
    sign_bit = 1 << (width - 1)
    alt_a = 0xAAAA if width == 16 else 0xAAAAAAAA
    alt_5 = 0x5555 if width == 16 else 0x55555555
    explicit = [
        (0, 0),
        (1, 1),
        (sign_bit, 1),
        (sign_bit, width - 1),
        (mask, 0),
        (mask, 1),
        (alt_a, 1),
        (alt_5, width - 1),
    ]
    for i, (code, shift) in enumerate(explicit):
        a_codes[i] = code
        s_codes[i] = shift

    if signed:
        a_vals = torch.where(a_codes >= sign_bit, a_codes - (1 << width), a_codes).to(torch_dtype)
        s_vals = s_codes.to(torch_dtype)
    else:
        a_vals = a_codes.to(torch_dtype)
        s_vals = s_codes.to(torch_dtype)

    a = a_vals.reshape(M, N).npu()
    s = s_vals.reshape(M, N).npu()
    torch.npu.synchronize()

    b = func(a, s)
    torch.npu.synchronize()

    ref = _lshift_tensor_reference(a_vals, s_vals, width, signed).reshape(M, N).npu()
    assert_close_npu(b, ref, dtype, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "int16",
        "int32",
        pytest.param("uint16", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_lshift_tensor(dtype, target, shape):
    """Tensor (per-element) shift amount (PTO TSHL / AscendC per-element loop)."""
    M, N = shape
    # block_N=128 (not 256): the int32/uint32 tensor form needs three UB tiles
    # (dst/src0/shift); 64x256x4B x3 would exceed the A2/A3 UB budget.
    run_test_bitwise_lshift_tensor(M, N, 128, 128, dtype=dtype, target=target)


def bitwise_lshift_tensor_slice(M, N, block_M, block_N, dtype="int16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2
    width = 16 if dtype in ["int16", "uint16"] else 32
    sentinel = 0x5A5A if width == 16 else 0x5A5A5A5A

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            s_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(S[bx * block_M + vid * block_M // VEC_NUM, by * block_N], s_ub)
            T.tile.fill(b_ub, sentinel)
            for i in range(block_M // VEC_NUM):
                T.tile.bitwise_lshift(b_ub[i, 1 : block_N - 1], a_ub[i, 1 : block_N - 1], s_ub[i, 1 : block_N - 1])
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_lshift_tensor_slice(M, N, block_M, block_N, dtype, target):
    func = bitwise_lshift_tensor_slice(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    width = 16 if dtype in ["int16", "uint16"] else 32
    signed = dtype.startswith("int")
    torch_dtype = {"int16": torch.int16, "int32": torch.int32, "uint16": torch.uint16, "uint32": torch.uint32}[dtype]
    mask = (1 << width) - 1
    sentinel = 0x5A5A if width == 16 else 0x5A5A5A5A

    total = M * N
    idx = torch.arange(total, dtype=torch.int64)
    a_codes = (idx * 0x9E3779B1) & mask
    s_codes = idx % width

    sign_bit = 1 << (width - 1)
    if signed:
        a_vals = torch.where(a_codes >= sign_bit, a_codes - (1 << width), a_codes).to(torch_dtype)
        s_vals = s_codes.to(torch_dtype)
    else:
        a_vals = a_codes.to(torch_dtype)
        s_vals = s_codes.to(torch_dtype)

    a = a_vals.reshape(M, N).npu()
    s = s_vals.reshape(M, N).npu()
    torch.npu.synchronize()

    b = func(a, s)
    torch.npu.synchronize()

    ref_codes = (a_codes << s_codes) & mask
    if signed:
        ref = torch.where(ref_codes >= sign_bit, ref_codes - (1 << width), ref_codes).to(torch_dtype)
    else:
        ref = ref_codes.to(torch_dtype)
    ref = ref.reshape(M, N)

    # Only the interior columns of each block are shifted; the sentinel columns
    # (block-local 0 and block_N-1) must remain untouched.
    b_cpu = b.cpu()
    local_col = torch.arange(N, dtype=torch.int64) % block_N
    is_sentinel = (local_col == 0) | (local_col == block_N - 1)
    ref_full = ref.clone()
    ref_full[:, is_sentinel] = sentinel
    assert_close_npu(b_cpu, ref_full, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int16", "int32"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_lshift_tensor_slice(dtype, target, shape):
    M, N = shape
    run_test_bitwise_lshift_tensor_slice(M, N, 128, 128, dtype=dtype, target=target)


def test_bitwise_lshift_tensor_bad_shape():
    """Tensor shift amounts must match the source shape exactly (not just size)."""
    dst = tir.decl_buffer((64, 256), "int16", scope="shared.ub")
    src = tir.decl_buffer((64, 256), "int16", scope="shared.ub")
    # Same total element count (16384) but a different shape.
    shift = tir.decl_buffer((128, 128), "int16", scope="shared.ub")
    with pytest.raises(ValueError):
        T.tile.bitwise_lshift(dst, src, shift)


def test_bitwise_lshift_tensor_bad_dtype():
    """Tensor shift amounts must share the source dtype (no implicit cast)."""
    dst = tir.decl_buffer((64, 256), "int16", scope="shared.ub")
    src = tir.decl_buffer((64, 256), "int16", scope="shared.ub")
    shift = tir.decl_buffer((64, 256), "int32", scope="shared.ub")
    with pytest.raises(ValueError):
        T.tile.bitwise_lshift(dst, src, shift)


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_bitwise_lshift_tensor_int8_rejected(dtype):
    """int8/uint8 are not supported (kept consistent with the scalar form)."""
    dst = tir.decl_buffer((64, 256), dtype, scope="shared.ub")
    src = tir.decl_buffer((64, 256), dtype, scope="shared.ub")
    shift = tir.decl_buffer((64, 256), dtype, scope="shared.ub")
    with pytest.raises(ValueError):
        T.tile.bitwise_lshift(dst, src, shift)


# ---------------------------------------------------------------------------
# Factcheck tests for T.tile.bitwise_lshift
# ---------------------------------------------------------------------------

_TORCH_INT_DTYPE_LSHIFT = {
    "int16": torch.int16,
    "uint16": torch.uint16,
    "int32": torch.int32,
    "uint32": torch.uint32,
}


def _lshift_ref(a_cpu, scalarvalue, dtype):
    """Compute reference left shift on CPU, handling dtype overflow correctly."""
    if dtype == "uint16":
        return torch.bitwise_left_shift(a_cpu.to(torch.int32), scalarvalue).to(torch.uint16)
    elif dtype == "uint32":
        return torch.bitwise_left_shift(a_cpu.to(torch.int32), scalarvalue).to(torch.uint32)
    return torch.bitwise_left_shift(a_cpu, scalarvalue)


_LSHIFT_SIGN_SAMPLES = {
    # Deterministic high-bit samples where the logical-shift and
    # sign-preserving-shift models diverge (e.g. int16 0x4000 << 1:
    # logical -> 0x8000 = -32768, sign-preserving -> 0).
    "int16": [16384, 24576, 32767, 8192, -16384, -32768, 1, -1, -100, -32768],
    "int32": [1073741824, 1610612736, 2147483647, 536870912, -1073741824, -2147483648, 1, -1, -100, -2147483648],
}


def run_test_bitwise_lshift_signed_semantics(dtype, target, scalarvalue):
    """Verify that left shift on signed types is logical (not sign-preserving).

    Deterministic high-bit samples are required: small random values (e.g.
    in [-100, 100) shifted by 1) produce identical results under both the
    logical-shift and the sign-preserving-shift models, so they cannot
    distinguish them. For int16 0x4000 << 1 the models diverge: logical
    yields 0x8000 (-32768) while sign-preserving yields 0 (the CANN 8.3
    documentation describes the latter for signed types).
    """
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_lshift(b_ub, a_ub, scalarvalue)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_LSHIFT[dtype]
    samples = torch.tensor(_LSHIFT_SIGN_SAMPLES[dtype], dtype=td)
    a = samples.repeat((M * N) // samples.numel() + 1)[: M * N].reshape(M, N).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _lshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [1])
@pytest.mark.parametrize("dtype", ["int16", pytest.param("int32", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_bitwise_lshift_signed_semantics(dtype, target, scalarvalue):
    run_test_bitwise_lshift_signed_semantics(dtype, target, scalarvalue)


def run_test_bitwise_lshift_1d(dtype, target, scalarvalue):
    """Test 1D buffer shape support."""
    N = 1024
    block_N = 1024

    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),  # type: ignore
        B: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((block_N,), dtype)
            b_ub = T.alloc_ub((block_N,), dtype)
            T.copy(A[0:], a_ub)
            T.tile.bitwise_lshift(b_ub, a_ub, scalarvalue)
            T.copy(b_ub, B[0:])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_LSHIFT[dtype]
    a = torch.randint(1, 100, size=(N,), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _lshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [1])
@pytest.mark.parametrize("dtype", [pytest.param("int16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_lshift_1d(dtype, target, scalarvalue):
    run_test_bitwise_lshift_1d(dtype, target, scalarvalue)


def run_test_bitwise_lshift_boundary(dtype, target, scalarvalue):
    """Test boundary shift values: 0, max-bit-width, and over-width."""
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_lshift(b_ub, a_ub, scalarvalue)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_LSHIFT[dtype]
    a = torch.randint(1, 100, size=(M, N), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _lshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [16])
@pytest.mark.parametrize(
    "dtype", [pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("uint16", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_lshift_boundary_int16(dtype, target, scalarvalue):
    run_test_bitwise_lshift_boundary(dtype, target, scalarvalue)


@pytest.mark.parametrize("scalarvalue", [32])
@pytest.mark.parametrize(
    "dtype", [pytest.param("int32", marks=pytest.mark.low_priority), pytest.param("uint32", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_lshift_boundary_int32(dtype, target, scalarvalue):
    run_test_bitwise_lshift_boundary(dtype, target, scalarvalue)


def run_test_bitwise_lshift_non_aligned(dtype, target, scalarvalue):
    """Test non-32-byte-aligned shapes for precision issues."""
    M, N = 1024, 100
    block_M, block_N = 128, 100
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_lshift(b_ub, a_ub, scalarvalue)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_LSHIFT[dtype]
    a = torch.randint(1, 100, size=(M, N), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _lshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [1])
@pytest.mark.parametrize("dtype", ["int16"])
@pytest.mark.parametrize("target", [pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_lshift_non_aligned(dtype, target, scalarvalue):
    run_test_bitwise_lshift_non_aligned(dtype, target, scalarvalue)


@pytest.mark.low_priority
def test_bitwise_lshift_non_aligned_ascendc_skip():
    """AscendC produces precision errors on non-32-byte-aligned shapes (CANN bug)."""
    pytest.skip("AscendC non-aligned precision bug, PTO unaffected")


def bitwise_not(M, N, block_M, block_N, dtype="int16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_not(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_not(M, N, block_M, block_N, dtype, target):
    func = bitwise_not(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.int16 if dtype == "int16" else torch.uint16
    a = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    a_cpu = a.cpu()
    if dtype == "uint16":
        ref_b = (~a_cpu.to(torch.int32)).to(torch.uint16).npu()
    else:
        ref_b = (~a_cpu).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["int16", pytest.param("uint16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_not(dtype, target, shape):
    M, N = shape
    run_test_bitwise_not(M, N, 128, 256, dtype, target=target)


_TORCH_INT_DTYPE_NOT = {
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "uint16": torch.uint16,
}


def _torch_bitwise_not(a, dtype):
    if dtype in ("uint8", "uint16"):
        return (~a.to(torch.int32)).to(_TORCH_INT_DTYPE_NOT[dtype])
    return ~a


def run_test_bitwise_not_ext(dtype, target):
    """Extended bitwise_not test supporting int8/uint8."""
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_not(b_ub, a_ub)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_NOT[dtype]
    a = torch.randint(0, 100, (M, N), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _torch_bitwise_not(a.cpu(), dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        "int8",
        pytest.param("uint8", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["pto"])
def test_bitwise_not_int8_uint8(dtype, target):
    """int8/uint8 are supported on A2/A3 via PTO backend (B82B16Trait widening).

    AscendC does NOT support int8/uint8 for bitwise_not: NotImpl calls vnot
    directly with the original type, and vnot only accepts int16/uint16.
    PTO's TNOT_IMPL uses B82B16Trait to widen int8→int16 before calling vnot.
    """
    run_test_bitwise_not_ext(dtype, target)


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_not_buffer_region(target):
    """BufferRegion slices are supported as operands."""
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N
    dtype = "int16"

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_not(
                b_ub[0 : block_M // VEC_NUM, 0:block_N],
                a_ub[0 : block_M // VEC_NUM, 0:block_N],
            )
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(0, 100, (M, N), dtype=torch.int16).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = (~a.cpu()).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


def run_test_bitwise_not_slice_contiguous(target, mode):
    """Contiguous slices with non-zero offsets must process exactly the slice.

    Every element outside the slice keeps its sentinel value untouched.
    This pins the contiguous-slice contract: the frontend flattens a region
    to (start, count), so only physically contiguous slices (full-width
    row ranges or single-row column ranges) are valid operands.
    """
    shape = (4, 32)
    dtype = "int16"

    if mode == "row-range":

        @T.prim_func
        def main(
            A: T.Tensor(shape, dtype),  # type: ignore
            B: T.Tensor(shape, dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (_, vid):
                a_ub = T.alloc_ub(shape, dtype)
                if vid == 0:
                    T.copy(A, a_ub)
                    T.tile.bitwise_not(a_ub[2:4, 0:32], a_ub[2:4, 0:32])
                    T.copy(a_ub, B)

    else:

        @T.prim_func
        def main(
            A: T.Tensor(shape, dtype),  # type: ignore
            B: T.Tensor(shape, dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (_, vid):
                a_ub = T.alloc_ub(shape, dtype)
                if vid == 0:
                    T.copy(A, a_ub)
                    T.tile.bitwise_not(a_ub[0:1, 16:32], a_ub[0:1, 16:32])
                    T.copy(a_ub, B)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.arange(-64, 64, dtype=torch.int16).reshape(shape).npu()
    b = func(a)
    torch.npu.synchronize()
    out = b.cpu()
    a_cpu = a.cpu()
    changed = out != a_cpu
    rows, cols = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    if mode == "row-range":
        expected = rows >= 2
    else:
        expected = (rows == 0) & (cols >= 16)
    assert bool((changed == expected).all()), (
        f"slice mode {mode}: processed {int(changed.sum())} elements, expected {int(expected.sum())}"
        " - out-of-region corruption or missed region"
    )
    assert bool((out[expected] == ~a_cpu[expected]).all()), "inverted values wrong inside the slice"


@pytest.mark.parametrize(
    "mode",
    [
        "row-range",
        "row+col",
    ],
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_not_slice_contiguous(mode, target):
    run_test_bitwise_not_slice_contiguous(target, mode)


def bitwise_rshift(M, N, block_M, block_N, scalarvalue, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.bitwise_rshift(b_ub, a_ub, scalarvalue)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_rshift(M, N, block_M, block_N, scalarvalue, dtype, target):
    func = bitwise_rshift(M, N, block_M, block_N, scalarvalue, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
    }
    torch_dtype = torch_dtype_map[dtype]
    a = torch.randint(low=1, high=101, size=(M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = _rshift_ref(a.cpu(), scalarvalue, dtype).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "int16",
        "int32",
        pytest.param("uint16", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_rshift(dtype, target, shape):
    M, N = shape
    max_shift = 16 if dtype in ["int16", "uint16"] else 32
    scalarvalue = random.randint(1, max_shift)
    run_test_bitwise_rshift(M, N, 128, 256, scalarvalue=scalarvalue, dtype=dtype, target=target)


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_bitwise_rshift_unsupported_dtype_raises(dtype):
    """int64/uint64 data operands must be rejected with a clear diagnostic."""
    src = tir.decl_buffer((64, 128), dtype)
    dst = tir.decl_buffer((64, 128), dtype)
    with pytest.raises(ValueError, match="bitwise_rshift supports only int16, uint16, int32, uint32"):
        T.tile.bitwise_rshift(dst, src, 2)


def bitwise_rshift_slice(M, N, block_M, block_N, scalarvalue, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.bitwise_rshift(b_ub[i, :], a_ub[i, :], scalarvalue)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_rshift_slice(M, N, block_M, block_N, scalarvalue, dtype, target):
    func = bitwise_rshift_slice(M, N, block_M, block_N, scalarvalue, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
    }
    torch_dtype = torch_dtype_map[dtype]
    a = torch.randint(low=1, high=101, size=(M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    a_cpu = a.cpu()
    if dtype == "uint16":
        ref_b = (a_cpu.to(torch.int32) >> scalarvalue).to(torch.uint16).npu()
    elif dtype == "uint32":
        ref_b = (a_cpu.to(torch.int64) >> scalarvalue).to(torch.uint32).npu()
    else:
        ref_b = (a_cpu >> scalarvalue).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("int16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
        pytest.param("uint16", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_rshift_slice(dtype, target, shape):
    M, N = shape
    max_shift = 16 if dtype in ["int16", "uint16"] else 32
    scalarvalue = random.randint(1, max_shift)
    run_test_bitwise_rshift_slice(M, N, 128, 256, scalarvalue=scalarvalue, dtype=dtype, target=target)


# ---------------------------------------------------------------------------
# Factcheck tests for T.tile.bitwise_rshift
# ---------------------------------------------------------------------------

_TORCH_INT_DTYPE_RSHIFT = {
    "int16": torch.int16,
    "uint16": torch.uint16,
    "int32": torch.int32,
    "uint32": torch.uint32,
}


def _rshift_ref(a_cpu, scalarvalue, dtype):
    """Compute reference right shift on CPU, handling dtype overflow correctly."""
    if dtype == "uint16":
        return torch.bitwise_right_shift(a_cpu.to(torch.int32), scalarvalue).to(torch.uint16)
    elif dtype == "uint32":
        return torch.bitwise_right_shift(a_cpu.to(torch.int64), scalarvalue).to(torch.uint32)
    return torch.bitwise_right_shift(a_cpu, scalarvalue)


def run_test_bitwise_rshift_signed_semantics(dtype, target, scalarvalue):
    """Verify arithmetic right shift for signed types (sign bit preserved).

    Tests with negative values to confirm sign extension behavior.
    """
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    func = tilelang.compile(
        bitwise_rshift(M, N, block_M, block_N, scalarvalue, dtype),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )
    td = _TORCH_INT_DTYPE_RSHIFT[dtype]
    a = torch.randint(low=-100, high=100, size=(M, N), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _rshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [1])
@pytest.mark.parametrize(
    "dtype", [pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_rshift_signed_semantics(dtype, target, scalarvalue):
    run_test_bitwise_rshift_signed_semantics(dtype, target, scalarvalue)


def run_test_bitwise_rshift_unsigned_high_bits(dtype, target, scalarvalue):
    """Verify logical right shift for unsigned types with high bits set.

    Tests with values >= 2^(bit_width-1) to confirm zero-fill behavior.
    If the hardware incorrectly did arithmetic shift, high-bit values
    would be sign-extended (filled with 1s) instead of zero-extended.
    """
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    func = tilelang.compile(
        bitwise_rshift(M, N, block_M, block_N, scalarvalue, dtype),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )
    if dtype == "uint16":
        a = torch.randint(0, 65536, (M, N), dtype=torch.int32).to(torch.uint16).npu()
    elif dtype == "uint32":
        a = torch.randint(0, 2**32, (M, N), dtype=torch.int64).to(torch.uint32).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _rshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [1])
@pytest.mark.parametrize(
    "dtype", [pytest.param("uint16", marks=pytest.mark.low_priority), pytest.param("uint32", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_rshift_unsigned_high_bits(dtype, target, scalarvalue):
    run_test_bitwise_rshift_unsigned_high_bits(dtype, target, scalarvalue)


def run_test_bitwise_rshift_1d(dtype, target, scalarvalue):
    """Test 1D buffer shape support."""
    N = 1024
    block_N = 1024

    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),  # type: ignore
        B: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((block_N,), dtype)
            b_ub = T.alloc_ub((block_N,), dtype)
            T.copy(A[0:], a_ub)
            T.tile.bitwise_rshift(b_ub, a_ub, scalarvalue)
            T.copy(b_ub, B[0:])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_RSHIFT[dtype]
    a = torch.randint(1, 100, size=(N,), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _rshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [1])
@pytest.mark.parametrize("dtype", [pytest.param("int16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_rshift_1d(dtype, target, scalarvalue):
    run_test_bitwise_rshift_1d(dtype, target, scalarvalue)


def run_test_bitwise_rshift_boundary(dtype, target, scalarvalue):
    """Test boundary shift values: 0, max-bit-width, and over-width."""
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    func = tilelang.compile(
        bitwise_rshift(M, N, block_M, block_N, scalarvalue, dtype),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )
    td = _TORCH_INT_DTYPE_RSHIFT[dtype]
    if "int" in dtype and "uint" not in dtype:
        a = torch.randint(low=-100, high=100, size=(M, N), dtype=td).npu()
    else:
        a = torch.randint(1, 100, size=(M, N), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _rshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [16])
@pytest.mark.parametrize(
    "dtype", [pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("uint16", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_rshift_boundary_int16(dtype, target, scalarvalue):
    run_test_bitwise_rshift_boundary(dtype, target, scalarvalue)


@pytest.mark.parametrize("scalarvalue", [32])
@pytest.mark.parametrize(
    "dtype", [pytest.param("int32", marks=pytest.mark.low_priority), pytest.param("uint32", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_rshift_boundary_int32(dtype, target, scalarvalue):
    run_test_bitwise_rshift_boundary(dtype, target, scalarvalue)


def run_test_bitwise_rshift_non_aligned(dtype, target, scalarvalue):
    M, N = 1024, 100
    block_M, block_N = 128, 100
    func = tilelang.compile(
        bitwise_rshift(M, N, block_M, block_N, scalarvalue, dtype),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )
    td = _TORCH_INT_DTYPE_RSHIFT[dtype]
    a = torch.randint(1, 100, size=(M, N), dtype=td).npu()
    torch.npu.synchronize()
    b = func(a)
    ref_b = _rshift_ref(a.cpu(), scalarvalue, dtype).npu()
    assert_close_npu(b, ref_b, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("scalarvalue", [1])
@pytest.mark.parametrize("dtype", ["int16"])
@pytest.mark.parametrize("target", [pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_rshift_non_aligned(dtype, target, scalarvalue):
    run_test_bitwise_rshift_non_aligned(dtype, target, scalarvalue)


def bitwise_xor(M, N, block_M, block_N, dtype="int16"):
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

            T.tile.bitwise_xor(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_xor(M, N, block_M, block_N, dtype, target):
    func = bitwise_xor(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.int16 if dtype == "int16" else torch.uint16
    a = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()
    b = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    a_cpu = a.cpu()
    b_cpu = b.cpu()
    if dtype == "uint16":
        ref_c = torch.bitwise_xor(a_cpu.to(torch.int32), b_cpu.to(torch.int32)).to(torch.uint16).npu()
    else:
        ref_c = torch.bitwise_xor(a_cpu, b_cpu).npu()
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int16", "uint16"])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_xor(dtype, target, shape):
    M, N = shape
    run_test_bitwise_xor(M, N, 128, 256, dtype, target)


def bitwise_xor_slice(M, N, block_M, block_N, dtype="int16"):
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
            for i in range(block_M // VEC_NUM):
                T.tile.bitwise_xor(c_ub[i, :], a_ub[i, :], b_ub[i, :])

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_xor_slice(M, N, block_M, block_N, dtype, target):
    func = bitwise_xor_slice(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.int16 if dtype == "int16" else torch.uint16
    a = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()
    b = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    a_cpu = a.cpu()
    b_cpu = b.cpu()
    if dtype == "uint16":
        ref_c = torch.bitwise_xor(a_cpu.to(torch.int32), b_cpu.to(torch.int32)).to(torch.uint16).npu()
    else:
        ref_c = torch.bitwise_xor(a_cpu, b_cpu).npu()
    assert_close_npu(c, ref_c, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype", [pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("uint16", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_xor_slice(dtype, target, shape):
    M, N = shape
    run_test_bitwise_xor_slice(M, N, 128, 256, dtype, target)


# ---- Factcheck: extended bitwise_xor tests ----

_TORCH_INT_DTYPE_XOR = {
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "uint16": torch.uint16,
    "int32": torch.int32,
    "uint32": torch.uint32,
}


def _run_bitwise_xor_ext(dtype, target, block_M=128, block_N=256, use_tmp=False):
    M, N = 1024, 1024
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N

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
            if use_tmp:
                tmp_ub = T.alloc_ub((block_M // VEC_NUM * block_N * 2,), "uint8")
                T.tile.bitwise_xor(c_ub, a_ub, b_ub, tmp=tmp_ub)
            else:
                T.tile.bitwise_xor(c_ub, a_ub, b_ub)
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_XOR[dtype]
    a = torch.randint(0, 100, (M, N), dtype=td).npu()
    b = torch.randint(0, 100, (M, N), dtype=td).npu()
    torch.npu.synchronize()
    c = func(a, b)
    a_cpu = a.cpu()
    b_cpu = b.cpu()
    ref_c = torch.bitwise_xor(a_cpu.to(torch.int32), b_cpu.to(torch.int32)).to(td).npu()
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int8"])
@pytest.mark.parametrize("target", [pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_xor_int8_pto(dtype, target):
    _run_bitwise_xor_ext(dtype, target)


@pytest.mark.parametrize(
    "dtype", [pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("uint16", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_xor_explicit_tmp(dtype, target):
    _run_bitwise_xor_ext(dtype, target, use_tmp=True)


@pytest.mark.low_priority
def test_bitwise_xor_1d():
    N = 256

    @T.prim_func
    def main(
        A: T.Tensor((N,), "int16"),  # type: ignore
        B: T.Tensor((N,), "int16"),  # type: ignore
        C: T.Tensor((N,), "int16"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((N,), "int16")
            b_ub = T.alloc_ub((N,), "int16")
            c_ub = T.alloc_ub((N,), "int16")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.tile.bitwise_xor(c_ub, a_ub, b_ub)
            T.copy(c_ub, C)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target="ascendc")
    a = torch.randint(0, 100, (N,), dtype=torch.int16).npu()
    b = torch.randint(0, 100, (N,), dtype=torch.int16).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = torch.bitwise_xor(a.cpu(), b.cpu()).npu()
    assert_close_npu(c, ref_c, "int16", rtol=0, atol=0)


@pytest.mark.low_priority
def test_bitwise_xor_buffer_region_2d():
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N
    dtype = "int16"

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
            T.tile.bitwise_xor(
                c_ub[0 : block_M // VEC_NUM, 0:block_N],
                a_ub[0 : block_M // VEC_NUM, 0:block_N],
                b_ub[0 : block_M // VEC_NUM, 0:block_N],
            )
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target="ascendc")
    a = torch.randint(0, 100, (M, N), dtype=torch.int16).npu()
    b = torch.randint(0, 100, (M, N), dtype=torch.int16).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = torch.bitwise_xor(a.cpu(), b.cpu()).npu()
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


@pytest.mark.parametrize(
    "target", [pytest.param("ascendc", marks=pytest.mark.low_priority), pytest.param("pto", marks=pytest.mark.low_priority)]
)
def test_bitwise_xor_non_aligned_size(target):
    N = 200

    @T.prim_func
    def main(
        A: T.Tensor((N,), "int16"),  # type: ignore
        B: T.Tensor((N,), "int16"),  # type: ignore
        C: T.Tensor((N,), "int16"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((N,), "int16")
            b_ub = T.alloc_ub((N,), "int16")
            c_ub = T.alloc_ub((N,), "int16")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.tile.bitwise_xor(c_ub, a_ub, b_ub)
            T.copy(c_ub, C)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(0, 100, (N,), dtype=torch.int16).npu()
    b = torch.randint(0, 100, (N,), dtype=torch.int16).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = torch.bitwise_xor(a.cpu(), b.cpu()).npu()
    assert_close_npu(c, ref_c, "int16", rtol=0, atol=0)


_XOR_BYTE_BASE = [0x00, 0xFF, 0xAA, 0x55, 0xF0, 0x0F, 0x80, 0x01]


def _xor_byte_codes(total):
    return (_XOR_BYTE_BASE * (total // len(_XOR_BYTE_BASE) + 1))[:total]


def _byte_tensor(codes, dtype):
    if dtype == "int8":
        codes = [x - 0x100 if x >= 0x80 else x for x in codes]
        return torch.tensor(codes, dtype=torch.int8)
    return torch.tensor(codes, dtype=torch.uint8)


def bitwise_xor_explicit_tmp(M, N, block_M, block_N, dtype="uint8"):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2
    tmp_size = (block_M // VEC_NUM) * block_N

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
            tmp_ub = T.alloc_ub((tmp_size,), "uint8")
            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)
            T.tile.bitwise_xor(c_ub, a_ub, b_ub, tmp=tmp_ub)
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_xor_byte(M, N, block_M, block_N, dtype, target, explicit_tmp=False):
    builder = bitwise_xor_explicit_tmp if explicit_tmp else bitwise_xor
    func = builder(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    total = M * N
    a = _byte_tensor(_xor_byte_codes(total), dtype).reshape(M, N).npu()
    b = _byte_tensor(list(reversed(_xor_byte_codes(total))), dtype).reshape(M, N).npu()
    torch.npu.synchronize()
    c = func(a, b)
    torch.npu.synchronize()
    ref = torch.bitwise_xor(a.cpu(), b.cpu()).npu()
    assert_close_npu(c, ref, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["uint8"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_xor_uint8(dtype, shape):
    M, N = shape
    run_test_bitwise_xor_byte(M, N, 128, 256, dtype=dtype, target="pto")


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["uint8"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_xor_uint8_explicit_tmp(dtype, shape):
    M, N = shape
    run_test_bitwise_xor_byte(M, N, 128, 256, dtype=dtype, target="pto", explicit_tmp=True)


def bitwise_xor_1d(N, dtype="uint8"):
    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),  # type: ignore
        B: T.Tensor((N,), dtype),  # type: ignore
        C: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((N,), dtype)
            b_ub = T.alloc_ub((N,), dtype)
            c_ub = T.alloc_ub((N,), dtype)
            T.copy(A[0], a_ub)
            T.copy(B[0], b_ub)
            T.tile.bitwise_xor(c_ub, a_ub, b_ub)
            T.copy(c_ub, C[0])

    return main


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["uint8"])
def test_bitwise_xor_uint8_1d(dtype):
    N = 1024
    func = bitwise_xor_1d(N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target="pto")
    a = _byte_tensor(_xor_byte_codes(N), dtype).npu()
    b = _byte_tensor(list(reversed(_xor_byte_codes(N))), dtype).npu()
    torch.npu.synchronize()
    c = func(a, b)
    torch.npu.synchronize()
    ref = torch.bitwise_xor(a.cpu(), b.cpu()).npu()
    assert_close_npu(c, ref, dtype, rtol=0, atol=0)


def bitwise_xor_slice_sentinel(M, N, block_M, block_N, dtype="uint8"):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2
    rows = block_M // VEC_NUM

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((rows, block_N), dtype)
            b_ub = T.alloc_ub((rows, block_N), dtype)
            c_ub = T.alloc_ub((rows, block_N), dtype)
            T.copy(A[bx * block_M + vid * rows, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * rows, by * block_N], b_ub)
            T.tile.fill(c_ub, 0x5A)
            # XOR an aligned, non-zero-offset, contiguous row band [1, rows).
            T.tile.bitwise_xor(c_ub[1:rows, :], a_ub[1:rows, :], b_ub[1:rows, :])
            T.copy(c_ub, C[bx * block_M + vid * rows, by * block_N])

    return main


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["uint8"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_xor_uint8_slice_sentinel(dtype, shape):
    M, N = shape
    rows = 64
    func = bitwise_xor_slice_sentinel(M, N, 128, 256, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target="pto")
    total = M * N
    a = _byte_tensor(_xor_byte_codes(total), dtype).reshape(M, N).npu()
    b = _byte_tensor(list(reversed(_xor_byte_codes(total))), dtype).reshape(M, N).npu()
    torch.npu.synchronize()
    c = func(a, b)
    torch.npu.synchronize()
    ref = torch.bitwise_xor(a.cpu(), b.cpu())
    ref[::rows, :] = 0x5A  # every block-local row 0 stays the sentinel
    assert_close_npu(c.cpu(), ref, dtype, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int64", "uint64", "float16", "float32", "float64"])
def test_bitwise_xor_unsupported_dtype_raises(dtype):
    """Non-integer and 64-bit operands are rejected by the front-end."""
    src0 = tir.decl_buffer((64, 128), dtype)
    src1 = tir.decl_buffer((64, 128), dtype)
    dst = tir.decl_buffer((64, 128), dtype)
    with pytest.raises(ValueError, match="bitwise_xor: unsupported operand dtype"):
        T.tile.bitwise_xor(dst, src0, src1)


@pytest.mark.parametrize("dtype", ["int32", "uint32"])
def test_bitwise_xor_int32_uint32_allowed(dtype):
    """int32/uint32 pass the front-end; the lowering enforces target limits."""
    src0 = tir.decl_buffer((64, 128), dtype)
    src1 = tir.decl_buffer((64, 128), dtype)
    dst = tir.decl_buffer((64, 128), dtype)
    T.tile.bitwise_xor(dst, src0, src1)


def test_bitwise_xor_operand_dtype_raises():
    """Each of dst/src0/src1 is validated independently."""
    src16 = tir.decl_buffer((64, 128), "int16")
    src64 = tir.decl_buffer((64, 128), "int64")
    with pytest.raises(ValueError, match="bitwise_xor: unsupported operand dtype"):
        T.tile.bitwise_xor(src64, src16, src16)
    with pytest.raises(ValueError, match="bitwise_xor: unsupported operand dtype"):
        T.tile.bitwise_xor(src16, src64, src16)
    with pytest.raises(ValueError, match="bitwise_xor: unsupported operand dtype"):
        T.tile.bitwise_xor(src16, src16, src64)


def test_bitwise_xor_unsupported_dtype_buffer_region_raises():
    """BufferRegion operands route through the same dtype validation."""
    buf = tir.decl_buffer((64, 128), "int64")
    with pytest.raises(ValueError, match="bitwise_xor: unsupported operand dtype"):
        T.tile.bitwise_xor(buf[0:64, 0:128], buf[0:64, 0:128], buf[0:64, 0:128])


def _direct_xor_intrin(dst_dtype, src0_dtype, src1_dtype):
    dst = tir.decl_buffer((64,), dst_dtype, scope="shared.ub")
    src0 = tir.decl_buffer((64,), src0_dtype, scope="shared.ub")
    src1 = tir.decl_buffer((64,), src1_dtype, scope="shared.ub")
    xor = tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_bitwise_xor"),
        dst.access_ptr("w"),
        src0.access_ptr("r"),
        src1.access_ptr("r"),
    )
    block = tir.Block([], [], [], "root", tir.Evaluate(xor), alloc_buffers=[dst, src0, src1])
    return tilelang.tvm.IRModule({"main": tir.PrimFunc([], tir.BlockRealize([], True, block))})


@pytest.mark.parametrize("dtype", ["int32", "uint32"])
def test_bitwise_xor_direct_intrinsic_lowering_rejects(dtype):
    """The lowering check catches int32/uint32 even when bypassing the front-end."""
    with pytest.raises(ValueError, match="only supported on PTO A5"):
        tilelang.lower(_direct_xor_intrin(dtype, dtype, dtype), target="pto", platform="A3")


@pytest.mark.parametrize("bad_operand", ["src0", "src1"])
def test_bitwise_xor_direct_intrinsic_lowering_rejects_src(bad_operand):
    """The lowering check validates src0/src1, not just dst."""
    dtypes = ["int16", "int16", "int16"]
    dtypes[1 if bad_operand == "src0" else 2] = "int32"
    with pytest.raises(ValueError, match="only supported on PTO A5"):
        tilelang.lower(_direct_xor_intrin(*dtypes), target="pto", platform="A3")


@pytest.mark.parametrize(
    ("target", "platform"),
    [("pto", "A2"), ("pto", "A3"), ("ascendc", "A3")],
)
def test_bitwise_xor_int32_rejected_before_codegen(target, platform):
    """int32 is unsupported on AscendC and PTO A2/A3 (rejected before codegen)."""
    func = bitwise_xor(1024, 1024, 128, 256, dtype="int32")
    with pytest.raises(ValueError, match="only supported on PTO A5"):
        tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target, platform=platform)


def test_bitwise_xor_int32_pto_a5_memory_planning_rejected():
    """int32 on PTO A5 crashes OptimizeForTarget when memory planning is on."""
    func = bitwise_xor(1024, 1024, 128, 256, dtype="int32")
    with pytest.raises(ValueError, match="only supported on PTO A5"):
        tilelang.compile(
            func,
            out_idx=[-1],
            pass_configs={tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True},
            target="pto",
            platform="A5",
        )


def test_bitwise_xor_int32_pto_a5_accepted():
    """int32 is accepted on PTO A5 at the lowering/codegen stage only.

    Uses ``tilelang.lower`` (not ``tilelang.compile``) and an explicit local
    PassContext with memory planning disabled, so the A5 kernel is validated
    down to codegen without building the JIT adapter or dlopen-ing the
    cross-compiled A5 shared library on the host NPU.
    """
    func = bitwise_xor(1024, 1024, 128, 256, dtype="int32")
    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False}):
        artifact = tilelang.lower(func, target="pto", platform="A5")
        assert artifact.kernel_source
        assert "TXOR" in artifact.kernel_source or "TXor" in artifact.kernel_source


def block_reduce_max(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N // dataBlockNum), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N // dataBlockNum), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.block_reduce_max(b_ub, a_ub, repeat, mask, dstRepStride, srcBlkStride, srcRepStride)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N // dataBlockNum])

    return main


def run_test_block_reduce_max(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype, target):
    func = block_reduce_max(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    num_groups = M * N // dataBlockNum
    ref_b = torch.zeros((1, num_groups)).to(torch_dtype)
    a_flag = a.reshape(-1)
    for i in range(num_groups):
        start = i * dataBlockNum
        end = start + dataBlockNum
        group = a_flag[start:end]
        max_val = torch.max(group).item()
        ref_b[0, i] = max_val
    ref_b = ref_b.reshape(M, N // dataBlockNum)
    ref_b = ref_b.npu().to(dtype=torch_dtype)
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_block_reduce_max(dtype, target):
    M = 2
    N = 512
    block_M = 2
    block_N = 128
    dataBlockNum = 16
    mask = 128
    repeat = 1
    dstRepStride = 1
    srcBlkStride = 1
    srcRepStride = 8
    run_test_block_reduce_max(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype, target)


def block_reduce_min(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N // dataBlockNum), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N // dataBlockNum), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.block_reduce_min(b_ub, a_ub, repeat, mask, dstRepStride, srcBlkStride, srcRepStride)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N // dataBlockNum])

    return main


def run_test_block_reduce_min(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype, target):
    func = block_reduce_min(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    num_groups = M * N // dataBlockNum
    ref_b = torch.zeros((1, num_groups)).to(torch_dtype)
    a_flag = a.reshape(-1)
    for i in range(num_groups):
        start = i * dataBlockNum
        end = start + dataBlockNum
        group = a_flag[start:end]
        min_val = torch.min(group).item()
        ref_b[0, i] = min_val
    ref_b = ref_b.reshape(M, N // dataBlockNum)
    ref_b = ref_b.npu().to(dtype=torch_dtype)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_block_reduce_min(dtype, target):
    M = 2
    N = 512
    block_M = 2
    block_N = 128
    dataBlockNum = 16
    mask = 128
    repeat = 1
    dstRepStride = 1
    srcBlkStride = 1
    srcRepStride = 8
    run_test_block_reduce_min(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype, target)


def block_reduce_sum(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N // dataBlockNum), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N // dataBlockNum), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.block_reduce_sum(b_ub, a_ub, repeat, mask, dstRepStride, srcBlkStride, srcRepStride)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N // dataBlockNum])

    return main


def run_test_block_reduce_sum(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype, target):
    func = block_reduce_sum(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    num_groups = M * N // dataBlockNum
    ref_b = torch.zeros((1, num_groups)).to(torch_dtype)
    a_flag = a.reshape(-1)
    for i in range(num_groups):
        start = i * dataBlockNum
        end = start + dataBlockNum
        group = a_flag[start:end]
        sum_val = torch.sum(group).item()
        ref_b[0, i] = sum_val
    ref_b = ref_b.reshape(M, N // dataBlockNum)
    ref_b = ref_b.npu().to(dtype=torch_dtype)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_block_reduce_sum(dtype, target):
    M = 2
    N = 512
    block_M = 2
    block_N = 128
    dataBlockNum = 16
    mask = 128
    repeat = 1
    dstRepStride = 1
    srcBlkStride = 1
    srcRepStride = 8
    run_test_block_reduce_sum(M, N, block_M, block_N, repeat, mask, dstRepStride, srcBlkStride, srcRepStride, dataBlockNum, dtype, target)


def cast(M, N, block_M, block_N, mode, count):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 1

    @T.prim_func
    def main(
        A: T.Tensor((M, N), "float"),  # type: ignore
        B: T.Tensor((M, N), "float"),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "float")
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "float")

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.cast(b_ub, a_ub, mode, count)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_cast(M, N, block_M, block_N, mode, count, target):
    func = cast(M, N, block_M, block_N, mode, count)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    # without setdeqscale
    a = torch.full((M, N), 0.5, dtype=torch.float).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.full((M, N), 0.0, dtype=torch.float).npu()

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(64, 64)])
def test_cast(dtype, target, shape):
    M, N = shape
    run_test_cast(M, N, 16, 16, "CAST_RINT", 4096, target)


def cast_slice(M, N, block_M, block_N, mode, count):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 1

    @T.prim_func
    def main(
        A: T.Tensor((M, N), "float"),  # type: ignore
        B: T.Tensor((M, N), "float"),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "float")
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "float")

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.cast(b_ub[i, :], a_ub[i, :], mode, count)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_cast_slice(M, N, block_M, block_N, mode, count, target):
    func = cast_slice(M, N, block_M, block_N, mode, count)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    # without setdeqscale
    a = torch.full((M, N), 0.5, dtype=torch.float).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.full((M, N), 0.0, dtype=torch.float).npu()

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(64, 64)])
def test_cast_slice(dtype, target, shape):
    M, N = shape
    run_test_cast_slice(M, N, 16, 16, "CAST_RINT", 4096, target)


def cast_scale(M, N, block_M, block_N, mode, count, scale):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 1

    @T.prim_func
    def main(
        A: T.Tensor((M, N), "int32"),  # type: ignore
        B: T.Tensor((M, N), "float16"),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "int32")
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "float16")

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.set_deq_scale(scale)

            T.tile.cast(b_ub, a_ub, mode, count)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_cast_scale(M, N, block_M, block_N, mode, count, scale, target):
    func = cast_scale(M, N, block_M, block_N, mode, count, scale)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    # should setdeqscale
    a = torch.full((M, N), 1, dtype=torch.int32).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.full((M, N), 1.0, dtype=torch.float16).npu()

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [pytest.param("int32", marks=pytest.mark.low_priority), "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(64, 64)])
def test_cast_scale(dtype, target, shape):
    M, N = shape
    run_test_cast_scale(M, N, 16, 16, "CAST_RINT", 4096, 1.0, target)


_TILE_CLAMP_INPUT_PATTERN = [-20, -3, -2, -1, 0, 1, 2, 3, 4, 20]
_TILE_CLAMP_TORCH_DTYPES = {
    "float": torch.float32,
    "float16": torch.float16,
    "int16": torch.int16,
    "int32": torch.int32,
}


def _tile_clamp_numel(shape):
    result = 1
    for extent in shape:
        result *= extent
    return result


def _tile_clamp_input(shape, dtype):
    numel = _tile_clamp_numel(shape)
    repeat = (numel + len(_TILE_CLAMP_INPUT_PATTERN) - 1) // len(_TILE_CLAMP_INPUT_PATTERN)
    return torch.tensor(_TILE_CLAMP_INPUT_PATTERN, dtype=_TILE_CLAMP_TORCH_DTYPES[dtype]).repeat(repeat)[:numel].reshape(shape)


def tile_clamp_kernel(shape, dtype, count, inplace=False):
    @T.prim_func
    def main(
        A: T.Tensor(shape, dtype),  # type: ignore
        B: T.Tensor(shape, dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub(shape, dtype)
            dst_ub = src_ub if inplace else T.alloc_ub(shape, dtype)
            if vid == 0:
                T.copy(A, src_ub)
                if not inplace:
                    T.tile.fill(dst_ub, -99)
                T.tile.clamp(dst_ub, src_ub, -2, 3, count)
                T.copy(dst_ub, B)

    return main


def run_test_tile_clamp(shape, dtype, target, count=None, inplace=False):
    numel = _tile_clamp_numel(shape)
    if count is None:
        count = numel
    kernel = tilelang.compile(
        tile_clamp_kernel(shape, dtype, count, inplace),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )

    input_host = _tile_clamp_input(shape, dtype)
    expected_host = torch.full_like(input_host, -99)
    expected_host.reshape(-1)[:count] = torch.clamp(input_host.reshape(-1)[:count], -2, 3)
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected_host.npu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        ("float", "ascendc"),
        pytest.param("float16", "ascendc", marks=pytest.mark.low_priority),
        pytest.param("int16", "ascendc", marks=pytest.mark.low_priority),
        pytest.param("int32", "ascendc", marks=pytest.mark.low_priority),
        pytest.param("float", "pto", marks=pytest.mark.low_priority),
        pytest.param("int16", "pto", marks=pytest.mark.low_priority),
    ],
)
def test_tile_clamp_full_tile(dtype, target):
    run_test_tile_clamp((4, 16), dtype, target)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
        pytest.param("int16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "count",
    [17, pytest.param(32, marks=pytest.mark.low_priority)],
)
def test_tile_clamp_ascendc_partial_count(dtype, count):
    run_test_tile_clamp((64,), dtype, "ascendc", count=count)


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        ("float", "ascendc"),
        pytest.param("float16", "ascendc", marks=pytest.mark.low_priority),
        pytest.param("float16", "pto", marks=pytest.mark.low_priority),
        pytest.param("int32", "pto", marks=pytest.mark.low_priority),
    ],
)
def test_tile_clamp_inplace(dtype, target):
    run_test_tile_clamp((64,), dtype, target, inplace=True)


def tile_clamp_region_kernel(dtype):
    @T.prim_func
    def main(
        A: T.Tensor((2, 64), dtype),  # type: ignore
        B: T.Tensor((2, 64), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((2, 64), dtype)
            dst_ub = T.alloc_ub((2, 64), dtype)
            if vid == 0:
                T.copy(A, src_ub)
                T.tile.fill(dst_ub, -99)
                T.tile.clamp(dst_ub[1, :], src_ub[0, :], -2, 3, 64)
                T.copy(dst_ub, B)

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_tile_clamp_buffer_region(target):
    kernel = tilelang.compile(
        tile_clamp_region_kernel("float16"),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )
    input_host = _tile_clamp_input((2, 64), "float16")
    expected_host = torch.full_like(input_host, -99)
    expected_host[1, :] = torch.clamp(input_host[0, :], -2, 3)
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected_host.npu(), rtol=0, atol=0)


def test_tile_clamp_count_omitted():
    target = "ascendc"

    @T.prim_func
    def main(
        A: T.Tensor((4, 16), "float16"),  # type: ignore
        B: T.Tensor((4, 16), "float16"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((4, 16), "float16")
            dst_ub = T.alloc_ub((4, 16), "float16")
            if vid == 0:
                T.copy(A, src_ub)
                T.tile.clamp(dst_ub, src_ub, -2, 3)
                T.copy(dst_ub, B)

    kernel = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    input_host = _tile_clamp_input((4, 16), "float16")
    expected_host = torch.clamp(input_host, -2, 3)
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected_host.npu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        ("float", "ascendc"),
        pytest.param("float16", "ascendc", marks=pytest.mark.low_priority),
        pytest.param("float", "pto", marks=pytest.mark.low_priority),
        pytest.param("float16", "pto", marks=pytest.mark.low_priority),
    ],
)
def test_tile_clamp_tensor_bounds(dtype, target):
    @T.prim_func
    def main(
        A: T.Tensor((4, 16), dtype),  # type: ignore
        B: T.Tensor((4, 16), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((4, 16), dtype)
            dst_ub = T.alloc_ub((4, 16), dtype)
            min_ub = T.alloc_ub((4, 16), dtype)
            max_ub = T.alloc_ub((4, 16), dtype)
            if vid == 0:
                T.copy(A, src_ub)
                T.tile.fill(min_ub, -2)
                T.tile.fill(max_ub, 3)
                T.tile.fill(dst_ub, -99)
                T.tile.clamp(dst_ub, src_ub, min_ub, max_ub, 64)
                T.copy(dst_ub, B)

    kernel = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    input_host = _tile_clamp_input((4, 16), dtype)
    expected_host = torch.clamp(input_host, -2, 3)
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected_host.npu(), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_tile_clamp_mixed_scalar_tensor(target):
    @T.prim_func
    def main(
        A: T.Tensor((64,), "float16"),  # type: ignore
        B: T.Tensor((64,), "float16"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((64,), "float16")
            dst_ub = T.alloc_ub((64,), "float16")
            max_ub = T.alloc_ub((64,), "float16")
            if vid == 0:
                T.copy(A, src_ub)
                T.tile.fill(max_ub, 3)
                T.tile.clamp(dst_ub, src_ub, -2, max_ub, 64)
                T.copy(dst_ub, B)

    kernel = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    input_host = _tile_clamp_input((64,), "float16")
    expected_host = torch.clamp(input_host, -2, 3)
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected_host.npu(), rtol=0, atol=0)


def compare(M, N, block_M, block_N, mode, dtype="float", out_dtype="uint8"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
        C: T.Tensor((M, N // 8), out_dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N // 8), out_dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)

            T.tile.compare(c_ub, a_ub, b_ub, mode)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N // 8])

    return main


def compare_and_set_bits(A, B, C, out_dtype="uint8"):
    """
    compare A to B, and set C's element according to comparison result
    Args:
        A: torch.Tensor, shape (128, 128), float32, float16 or int32
        B: torch.Tensor, shape (128, 128), float32, float16 or int32
        C: torch.Tensor, shape (128, 16), int8 or uint8
        out_dtype: str, output dtype ("int8" or "uint8")

    Returns:
        C: torch.Tensor, shape (128, 16), int8 or uint8
    """
    assert A.dtype in [torch.float32, torch.float16, torch.int32], "A must be float32, float16 or int32"
    assert B.dtype in [torch.float32, torch.float16, torch.int32], "B must be float32, float16 or int32"
    assert out_dtype in ["int8", "uint8"], "out_dtype must be int8 or uint8"

    mask = A < B

    torch_out_dtype = torch.int8 if out_dtype == "int8" else torch.uint8
    C_result = torch.zeros(C.size(0), C.size(1), dtype=torch_out_dtype, device=A.device)

    for i in range(C.size(0)):
        for j in range(C.size(1)):
            start_bit = j * 8
            end_bit = start_bit + 8

            bits = mask[i, start_bit:end_bit]

            byte_value = 0
            for k in range(8):
                if bits[k]:
                    byte_value |= 1 << k

            C_result[i, j] = byte_value

    return C_result


def run_test_compare(M, N, block_M, block_N, mode, dtype, out_dtype, target):
    torch.npu.config.allow_internal_format = True

    func = compare(M, N, block_M, block_N, mode, dtype, out_dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype == "int32":
        a = torch.zeros(M, N, dtype=torch_dtype).npu()
        b = torch.ones(M, N, dtype=torch_dtype).npu()
    else:
        a = torch.zeros(M, N, dtype=torch_dtype).npu()
        b = torch.ones(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    torch_out_dtype = torch.int8 if out_dtype == "int8" else torch.uint8
    ref_c = torch.zeros(M, N // 8, dtype=torch_out_dtype).npu()
    ref_c = compare_and_set_bits(a, b, ref_c, out_dtype)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


compare_dtype_target_params = [
    ("float", "ascendc"),
    ("float16", "ascendc"),
    ("float", "pto"),
    ("float16", "pto"),
    # ("int32", "pto"),
]


@pytest.mark.parametrize("out_dtype", ["int8", pytest.param("uint8", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("dtype,target", compare_dtype_target_params)
@pytest.mark.parametrize("shape", [(256, 256)])
def test_compare(out_dtype, dtype, target, shape):
    M, N = shape
    run_test_compare(M, N, 128, 256, "LT", dtype, out_dtype, target)


def compare_scalar_from_multidim_buffer(M, N, block_M, block_N, mode, dtype="float16", out_dtype="uint8", scope="ub"):
    # "ub" resolves the scope at parse time; "shared" is only inferred as UB
    # later by AscendInferBufferScope, so the scalar read must be addressed
    # against the post-inference layout.
    alloc = T.alloc_ub if scope == "ub" else T.alloc_shared

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((2, 8), dtype),  # type: ignore
        C: T.Tensor((M, N // 8), out_dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((block_M, block_N), dtype)
            s_ub = alloc((2, 8), dtype)
            c_ub = T.alloc_ub((block_M, block_N // 8), out_dtype)
            T.copy(A, a_ub)
            T.copy(S, s_ub)
            # Multi-dim BufferLoad must resolve to S[1, 3], not S.flatten()[1].
            T.tile.compare(c_ub, a_ub, s_ub[1, 3], mode)
            T.copy(c_ub, C)

    return main


@pytest.mark.parametrize("dtype", ["float16", "float"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("scope", ["ub", "shared"])
def test_compare_scalar_from_multidim_buffer(dtype, target, scope, setup_random_seed):
    # float16: 8 halves per row exercise the 32B-padded UB row stride;
    # float: 8 floats per row keep the dense row-major stride.
    M, N = 128, 256
    func = compare_scalar_from_multidim_buffer(M, N, M, N, "LT", dtype, scope=scope)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    # Distinct values: s[1, 3] == 11 while s.flatten()[1] == 1.
    s = torch.arange(16, dtype=torch_dtype).reshape(2, 8).npu()

    c = func(a, s)
    torch.npu.synchronize()

    ref_c = torch.zeros(M, N // 8, dtype=torch.uint8).npu()
    ref_true_index = compare_and_set_bits(a, s[1, 3], ref_c, "uint8")
    ref_first_index = compare_and_set_bits(a, s.view(-1)[1], ref_c, "uint8")
    assert not torch.equal(c, ref_first_index)
    torch.testing.assert_close(c, ref_true_index)


def compare_scalar_from_gm_input(M, N, block_M, block_N, mode, dtype="float16", out_dtype="uint8"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((2, 8), dtype),  # type: ignore
        C: T.Tensor((M, N // 8), out_dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((block_M, block_N), dtype)
            c_ub = T.alloc_ub((block_M, block_N // 8), out_dtype)
            T.copy(A, a_ub)
            # The scalar is loaded straight from the GM input tensor.
            T.tile.compare(c_ub, a_ub, S[1, 3], mode)
            T.copy(c_ub, C)

    return main


@pytest.mark.parametrize("dtype", ["float16", "float"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_compare_scalar_from_gm_input(dtype, target, setup_random_seed):
    # GM keeps the dense layout, so S[1, 3] is at the dense offset 11.
    M, N = 128, 256
    func = compare_scalar_from_gm_input(M, N, M, N, "LT", dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    s = torch.arange(16, dtype=torch_dtype).reshape(2, 8).npu()

    c = func(a, s)
    torch.npu.synchronize()

    ref_c = torch.zeros(M, N // 8, dtype=torch.uint8).npu()
    ref_true_index = compare_and_set_bits(a, s[1, 3], ref_c, "uint8")
    ref_first_index = compare_and_set_bits(a, s.view(-1)[1], ref_c, "uint8")
    assert not torch.equal(c, ref_first_index)
    torch.testing.assert_close(c, ref_true_index)


def compare_slice(M, N, block_M, block_N, mode, dtype="float", out_dtype="uint8"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
        C: T.Tensor((M, N // 8), out_dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N // 8), out_dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.compare(c_ub[i, :], a_ub[i, :], b_ub[i, :], mode)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N // 8])

    return main


def run_test_compare_slice(M, N, block_M, block_N, mode, dtype, out_dtype, target):
    torch.npu.config.allow_internal_format = True

    func = compare_slice(M, N, block_M, block_N, mode, dtype, out_dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.zeros(M, N, dtype=torch_dtype).npu()
    b = torch.ones(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    torch_out_dtype = torch.int8 if out_dtype == "int8" else torch.uint8
    ref_c = torch.zeros(M, N // 8, dtype=torch_out_dtype).npu()
    ref_c = compare_and_set_bits(a, b, ref_c, out_dtype)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("out_dtype", ["int8", pytest.param("uint8", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(256, 256)])
def test_compare_slice(out_dtype, dtype, target, shape):
    M, N = shape
    run_test_compare_slice(M, N, 128, 256, "LT", dtype, out_dtype, target)


def compare_scalar(M, N, block_M, block_N, mode, b_scalar, dtype="float", out_dtype="uint8"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N // 8), out_dtype)):  # type: ignore
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N // 8), out_dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.compare(c_ub, a_ub, b_scalar, mode)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N // 8])

    return main


def compare_with_scalar_and_set_bits(A, b, C, out_dtype="uint8"):
    """
    compare A's element to b, and set C's element according to comparison result
    Args:
        A: torch.Tensor, shape (128, 128), float32 or float16
        b: scalar value
        C: torch.Tensor, shape (128, 16), int8 or uint8
        out_dtype: str, output dtype ("int8" or "uint8")

    Returns:
        C: torch.Tensor, shape (128, 16), int8 or uint8
    """
    assert A.dtype in [torch.float32, torch.float16], "A must be float32 or float16"
    assert out_dtype in ["int8", "uint8"], "out_dtype must be int8 or uint8"

    mask = b > A

    torch_out_dtype = torch.int8 if out_dtype == "int8" else torch.uint8
    C_result = torch.zeros(C.size(0), C.size(1), dtype=torch_out_dtype, device=A.device)

    for i in range(C.size(0)):
        for j in range(C.size(1)):
            start_bit = j * 8
            end_bit = start_bit + 8

            bits = mask[i, start_bit:end_bit]

            byte_value = 0
            for k in range(8):
                if bits[k]:
                    byte_value |= 1 << k

            C_result[i, j] = byte_value

    return C_result


def run_test_compare_scalar(M, N, block_M, block_N, mode, b_scalar, dtype, out_dtype, target):
    torch.npu.config.allow_internal_format = True

    func = compare_scalar(M, N, block_M, block_N, mode, b_scalar, dtype, out_dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.zeros(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a)

    torch_out_dtype = torch.int8 if out_dtype == "int8" else torch.uint8
    ref_c = torch.zeros(M, N // 8, dtype=torch_out_dtype).npu()
    ref_c = compare_with_scalar_and_set_bits(a, b_scalar, ref_c, out_dtype)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("out_dtype", ["int8", pytest.param("uint8", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(256, 256)])
def test_compare_scalar(out_dtype, dtype, target, shape):
    M, N = shape
    block_M = 128
    block_N = 256
    mode = "LT"
    b_scalar = 1.0
    run_test_compare_scalar(M, N, block_M, block_N, mode, b_scalar, dtype, out_dtype, target)


def compare_scalar_slice(M, N, block_M, block_N, mode, b_scalar, dtype="float", out_dtype="uint8"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        C: T.Tensor((M, N // 8), out_dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N // 8), out_dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.compare(c_ub[i, :], a_ub[i, :], b_scalar, mode)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N // 8])

    return main


def run_test_compare_scalar_slice(M, N, block_M, block_N, mode, b_scalar, dtype, out_dtype, target):
    torch.npu.config.allow_internal_format = True

    func = compare_scalar_slice(M, N, block_M, block_N, mode, b_scalar, dtype, out_dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.zeros(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a)

    torch_out_dtype = torch.int8 if out_dtype == "int8" else torch.uint8
    ref_c = torch.zeros(M, N // 8, dtype=torch_out_dtype).npu()
    ref_c = compare_with_scalar_and_set_bits(a, b_scalar, ref_c, out_dtype)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("out_dtype", ["int8", pytest.param("uint8", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(256, 256)])
def test_compare_scalar_slice(out_dtype, dtype, target, shape):
    M, N = shape
    block_M = 128
    block_N = 256
    mode = "LT"
    b_scalar = 1.0
    run_test_compare_scalar_slice(M, N, block_M, block_N, mode, b_scalar, dtype, out_dtype, target)


def cos(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2
    sub_block_M = block_M // VEC_NUM

    @T.prim_func
    def main(
        A: T.Tensor([M, N], dtype),  # type: ignore
        B: T.Tensor([M, N], dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a = T.alloc_ub([sub_block_M, block_N], dtype)
            b = T.alloc_ub([sub_block_M, block_N], dtype)

            T.copy(
                A[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N], a
            )  # Load input
            T.tile.cos(b, a)  # Compute cos
            T.copy(
                b, B[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N]
            )  # Store output

    return main


def run_test_cos(dtype, target):
    test_configs = [
        (1024, 1024, 128, 128),
    ]

    for M, N, block_M, block_N in test_configs:
        func = cos(M, N, block_M, block_N, dtype)
        func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
        a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
        b = func(a)
        ref_b = torch.cos(a)
        torch.testing.assert_close(b, ref_b, rtol=1e-4, atol=1e-4)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_cos(dtype, target):
    run_test_cos(dtype, target)


def cos_slice(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2
    sub_block_M = block_M // VEC_NUM

    @T.prim_func
    def main(
        A: T.Tensor([M, N], dtype),  # type: ignore
        B: T.Tensor([M, N], dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a = T.alloc_ub([sub_block_M, block_N], dtype)
            b = T.alloc_ub([sub_block_M, block_N], dtype)

            T.copy(
                A[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N], a
            )  # Load input
            for i in range(sub_block_M):
                T.tile.cos(b[i, :], a[i, :])  # Compute cos
            T.copy(
                b, B[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N]
            )  # Store output

    return main


def run_test_cos_slice(dtype, target):
    test_configs = [
        (1024, 1024, 128, 128),
    ]

    for M, N, block_M, block_N in test_configs:
        func = cos_slice(M, N, block_M, block_N, dtype)
        func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
        a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
        b = func(a)
        ref_b = torch.cos(a)
        torch.testing.assert_close(b, ref_b, rtol=1e-4, atol=1e-4)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_cos_slice(dtype, target):
    run_test_cos_slice(dtype, target)


def createvecindex(M, N, block_M, block_N, firstValue, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 1

    @T.prim_func
    def main(
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.tile.createvecindex(c_ub, firstValue)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_createvecindex(M, N, block_M, block_N, firstValue, dtype, target):
    func = createvecindex(M, N, block_M, block_N, firstValue, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    c = func()

    dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "float16": torch.float16,
        "float": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype, torch.int32)

    if dtype in ["uint16", "uint32"]:
        ref_c = torch.arange(start=firstValue, end=firstValue + block_N, dtype=torch.int32).to(torch_dtype).reshape(M, N)
    else:
        ref_c = torch.arange(start=firstValue, end=firstValue + block_N, dtype=torch_dtype).reshape(M, N)
    ref_c = ref_c.npu()

    if dtype in ["uint16", "uint32"]:
        torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority), "float16", "float"],
)
@pytest.mark.parametrize("target", ["ascendc"])
def test_createvecindex_ascendc(dtype, target):
    M = 1
    N = 1024
    block_M = 1
    block_N = 1024
    firstValue = 0
    run_test_createvecindex(M, N, block_M, block_N, firstValue, dtype, target)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("int32", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
        "int16",
        pytest.param("uint16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["pto"])
def test_createvecindex_pto(dtype, target):
    M = 1
    N = 1024
    block_M = 1
    block_N = 1024
    firstValue = 0
    run_test_createvecindex(M, N, block_M, block_N, firstValue, dtype, target)


def vec_div(M, N, block_M, block_N, dtype="float"):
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

            T.tile.div(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_vec_div(M, N, block_M, block_N, dtype, target):
    func = vec_div(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
    b = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
    b = torch.where(b >= 0, torch.clamp(b, min=0.5), torch.clamp(b, max=-0.5))

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = a / b

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_div(dtype, target, shape):
    M, N = shape
    run_test_vec_div(M, N, 64, 128, dtype, target=target)


def test_divs_fp16_preserves_reciprocal_precision():
    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=1, is_npu=True):
            a_ub = T.alloc_ub((128,), "float16")
            b_ub = T.alloc_ub((128,), "float16")
            T.copy(A, a_ub)
            T.tile.div(b_ub, a_ub, 65536.0)
            T.copy(b_ub, B)

    kernel = tilelang.compile(main, out_idx=[1], target="ascendc", pass_configs=pass_configs)
    a = torch.full((128,), 65504.0, dtype=torch.float16).npu()
    expected = (a.cpu().float() / 65536.0).half()
    torch.testing.assert_close(kernel(a).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "operation,scalar_value,input_value,expected_value",
    [("div", 65536.0, 65504.0, 0.99951171875), ("sub", 3.5, 2.0, -1.5)],
)
def test_transformed_scalar_buffer_preserves_storage_dtype(operation, scalar_value, input_value, expected_value):
    scalar_op = getattr(T.tile, operation)

    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), S: T.Tensor((16,), "float32"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=1, is_npu=True):
            a_ub = T.alloc_ub((128,), "float16")
            s_ub = T.alloc_ub((16,), "float32")
            b_ub = T.alloc_ub((128,), "float16")
            T.copy(A, a_ub)
            T.copy(S, s_ub)
            scalar_op(b_ub, a_ub, s_ub[3])
            T.copy(b_ub, B)

    kernel = tilelang.compile(main, out_idx=[2], target="ascendc", pass_configs=pass_configs)
    a = torch.full((128,), input_value, dtype=torch.float16).npu()
    scalar = torch.zeros((16,), dtype=torch.float32)
    scalar[3] = scalar_value
    expected = torch.full((128,), expected_value, dtype=torch.float16)
    torch.testing.assert_close(kernel(a, scalar.npu()).cpu(), expected, rtol=0, atol=0)


def exp(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.exp(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_exp(M, N, block_M, block_N, dtype, target):
    func = exp(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.exp(a)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_exp(dtype, target, shape):
    M, N = shape
    run_test_exp(M, N, 128, 256, dtype, target=target)


def fill(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):  # type: ignore
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, _):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M, block_N), dtype)

            T.tile.fill(a_ub, 10.0)
            T.copy(a_ub, A[bx * block_M, by * block_N])

    return main


def run_test_fill(M, N, block_M, block_N, dtype, target):
    func = fill(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int32": torch.int32,
        "uint32": torch.uint32,
        "int16": torch.int16,
        "uint16": torch.uint16,
        "int8": torch.int8,
        "uint8": torch.uint8,
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    fill_value = 10 if dtype in ("int8", "uint8", "int16", "uint16", "int32", "uint32") else 10.0
    ref_b = torch.full((M, N), fill_value, dtype=torch_dtype).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
        pytest.param("bfloat16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
        pytest.param("int16", marks=pytest.mark.low_priority),
        pytest.param("uint16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_fill(dtype, target, shape):
    M, N = shape
    run_test_fill(M, N, 64, 32, dtype, target=target)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("target", ["pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_fill_pto_int8(dtype, target, shape):
    M, N = shape
    run_test_fill(M, N, 64, 32, dtype, target=target)


def fill_1d(N, block_N, dtype="float"):
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((N,), dtype)):  # type: ignore
        with T.Kernel(n_num, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((block_N,), dtype)

            T.tile.fill(a_ub, 10.0)
            T.copy(a_ub, A[cid * block_N])

    return main


def run_test_fill_1d(N, block_N, dtype, target):
    func = fill_1d(N, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int32": torch.int32,
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    ref_b = torch.full((N,), 10.0, dtype=torch_dtype).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
def test_fill_1d(dtype, target):
    run_test_fill_1d(1024, 128, dtype, target=target)


def fill_buffer_region(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):  # type: ignore
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, _):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M, block_N), dtype)

            T.tile.fill(a_ub, 10.0)
            T.tile.fill(a_ub[0 : block_M // 2, 0:block_N], 5.0)
            T.copy(a_ub, A[bx * block_M, by * block_N])

    return main


def run_test_fill_buffer_region(M, N, block_M, block_N, dtype, target):
    func = fill_buffer_region(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    ref_b = torch.full((M, N), 10.0, dtype=torch_dtype).npu()
    for i in range(0, M, block_M):
        ref_b[i : i + block_M // 2, :] = 5.0

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_fill_buffer_region(dtype, target, shape):
    M, N = shape
    run_test_fill_buffer_region(M, N, 64, 32, dtype, target=target)


def fill_values(M, N, block_M, block_N, dtype, value):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):  # type: ignore
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, _):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M, block_N), dtype)

            T.tile.fill(a_ub, value)
            T.copy(a_ub, A[bx * block_M, by * block_N])

    return main


def run_test_fill_values(M, N, block_M, block_N, dtype, value, target):
    func = fill_values(M, N, block_M, block_N, dtype, value)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype_map = {
        "float16": torch.float16,
        "float": torch.float32,
        "int32": torch.int32,
        "int16": torch.int16,
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    ref_b = torch.full((M, N), value, dtype=torch_dtype).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype_value",
    [
        pytest.param(("float16", -1.5), marks=pytest.mark.low_priority),
        ("float", 3.14159),
        pytest.param(("int32", -100), marks=pytest.mark.low_priority),
        pytest.param(("int32", 2147483647), marks=pytest.mark.low_priority),
        pytest.param(("int16", -32000), marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
def test_fill_special_values(dtype_value, target):
    dtype, value = dtype_value
    run_test_fill_values(1024, 1024, 64, 32, dtype, value, target=target)


def fill_alloc_shared_inferred_ub(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):  # type: ignore
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, _):
            bx = cid // n_num
            by = cid % n_num
            # This Developer-mode buffer is inferred as UB by memory planning.
            a_shared = T.alloc_shared((block_M, block_N), dtype)

            T.tile.fill(a_shared, 10.0)
            T.copy(a_shared, A[bx * block_M, by * block_N])

    return main


def run_test_fill_alloc_shared_inferred_ub(M, N, block_M, block_N, dtype, target):
    func = fill_alloc_shared_inferred_ub(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    ref_b = torch.full((M, N), 10.0, dtype=torch_dtype).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
def test_fill_alloc_shared_inferred_ub(dtype, target):
    run_test_fill_alloc_shared_inferred_ub(1024, 1024, 64, 32, dtype, target=target)


def clear(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):  # type: ignore
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, _):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M, block_N), dtype)

            T.tile.fill(a_ub, 10.0)
            T.tile.clear(a_ub)
            T.copy(a_ub, A[bx * block_M, by * block_N])

    return main


def run_test_clear(M, N, block_M, block_N, dtype, target):
    func = clear(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int32": torch.int32,
        "uint32": torch.uint32,
        "int16": torch.int16,
        "uint16": torch.uint16,
        "int8": torch.int8,
        "uint8": torch.uint8,
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    ref_b = torch.zeros((M, N), dtype=torch_dtype).npu()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
        pytest.param("bfloat16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
        pytest.param("int16", marks=pytest.mark.low_priority),
        pytest.param("uint16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_clear(dtype, target, shape):
    M, N = shape
    run_test_clear(M, N, 64, 32, dtype, target=target)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("target", ["pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_clear_pto_int8(dtype, target, shape):
    M, N = shape
    run_test_clear(M, N, 64, 32, dtype, target=target)


def clear_1d(N, block_N, dtype="float"):
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((N,), dtype)):  # type: ignore
        with T.Kernel(n_num, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((block_N,), dtype)

            T.tile.fill(a_ub, 10.0)
            T.tile.clear(a_ub)
            T.copy(a_ub, A[cid * block_N])

    return main


def run_test_clear_1d(N, block_N, dtype, target):
    func = clear_1d(N, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int32": torch.int32,
        "int8": torch.int8,
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    ref_b = torch.zeros((N,), dtype=torch_dtype).npu()

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
def test_clear_1d(dtype, target):
    run_test_clear_1d(1024, 128, dtype, target=target)


def clear_buffer_region(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):  # type: ignore
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, _):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M, block_N), dtype)

            T.tile.fill(a_ub, 10.0)
            T.tile.clear(a_ub[0:block_M, 0:block_N])
            T.copy(a_ub, A[bx * block_M, by * block_N])

    return main


def run_test_clear_buffer_region(M, N, block_M, block_N, dtype, target):
    func = clear_buffer_region(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch.npu.synchronize()

    b = func()

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    ref_b = torch.zeros((M, N), dtype=torch_dtype).npu()

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        "float",
        pytest.param("float16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "ascendc",
        pytest.param("pto", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_clear_buffer_region(dtype, target, shape):
    M, N = shape
    run_test_clear_buffer_region(M, N, 64, 32, dtype, target=target)


def gather(M, N, block_M, block_N, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), "uint32"),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "uint32")
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)

            T.tile.gather(c_ub, a_ub, b_ub, 0)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def generate_golden_gather(a, b):
    result = torch.zeros(a.size(0), a.size(1), dtype=a.dtype)
    element_size = a.element_size()
    for i in range(a.size(0)):
        tmp_result = torch.zeros(1, a.size(1), dtype=a.dtype)
        for j in range(a.size(1)):
            index = b[i, j].to(torch.int32) // element_size
            index = index.long()
            tmp_result[0, j] = a[i, index]
        result[i:] = tmp_result
    return result


def run_test_gather(M, N, block_M, block_N, dtype, target):
    func = gather(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "float": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    element_sizes = {
        "int16": 2,
        "int32": 4,
        "uint16": 2,
        "uint32": 4,
        "float": 4,
        "float16": 2,
        "bfloat16": 2,
    }
    torch_dtype = dtype_map.get(dtype, torch.int32)
    element_size = element_sizes.get(dtype, 4)

    if dtype in ["uint16", "uint32"]:
        a = torch.arange(N, dtype=torch.int32).to(torch_dtype).unsqueeze(0).expand(M, -1).npu()
    else:
        a = torch.arange(N, dtype=torch_dtype).unsqueeze(0).expand(M, -1).npu()
    all_multiples = torch.arange(0, element_size * N, element_size)
    random_indices = torch.randperm(len(all_multiples))[:N]
    random_multiples = all_multiples[random_indices].to(torch.uint32)
    tmp_tensor = random_multiples.reshape(1, N)
    tensor_cpu = tmp_tensor.repeat(M, 1)
    b = tensor_cpu.npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = generate_golden_gather(a, b).npu()

    if dtype in ["uint16", "uint32"]:
        torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("int16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
        pytest.param("uint16", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
        "float",
        "float16",
        pytest.param("bfloat16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(128, 1024)])
def test_gather(dtype, target, shape):
    M, N = shape
    block_M = 16
    block_N = N
    run_test_gather(M, N, block_M, block_N, dtype, target)


def gather_larger_src(M, N_src, N, block_M, block_N_src, block_N, dtype="float32"):
    m_num = M // block_M
    n_num = 1

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N_src), dtype),
        B: T.Tensor((M, N), "uint32"),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N_src), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "uint32")
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, 0], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, 0], b_ub)

            T.tile.gather(c_ub, a_ub, b_ub, 0)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, 0])

    return main


def generate_golden_gather_larger_src(a, b, N):
    result = torch.zeros(a.size(0), N, dtype=a.dtype)
    element_size = a.element_size()
    a_flat = a.flatten()
    for i in range(a.size(0)):
        for j in range(N):
            byte_offset = b[i, j].to(torch.int32).item()
            elem_idx = byte_offset // element_size
            result[i, j] = a_flat[elem_idx]
    return result


def run_test_gather_larger_src(M, N_src, N, block_M, block_N_src, block_N, dtype, target):
    func = gather_larger_src(M, N_src, N, block_M, block_N_src, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    element_sizes = {
        "float": 4,
        "float16": 2,
        "bfloat16": 2,
    }
    torch_dtype = dtype_map[dtype]
    element_size = element_sizes[dtype]

    a = torch.arange(N_src, dtype=torch_dtype).unsqueeze(0).expand(M, -1).contiguous().npu()

    all_multiples = torch.arange(0, element_size * N_src, element_size)
    random_indices = torch.randperm(len(all_multiples))[:N]
    random_multiples = all_multiples[random_indices].to(torch.uint32)
    b = random_multiples.reshape(1, N).repeat(M, 1).npu()

    torch.npu.synchronize()

    c = func(a, b)
    ref_c = generate_golden_gather_larger_src(a, b, N).npu()

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_gather_larger_src(dtype, target):
    M, N_src, N = 128, 2048, 1024
    block_M = 16
    block_N_src = N_src
    block_N = N
    run_test_gather_larger_src(M, N_src, N, block_M, block_N_src, block_N, dtype, target)


def gather(M, N, block_M, block_N, dtype="int32"):  # noqa: F811
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), "uint32"),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "uint32")
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)

            T.tile.gather(c_ub, a_ub, b_ub, 0)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def gather_slice(M, N, block_M, block_N, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), "uint32"),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), "uint32")
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.gather(c_ub[i, :], a_ub[i, :], b_ub[i, :], 0)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_gather_slice(M, N, block_M, block_N, dtype, target):
    func = gather_slice(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "float": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    element_sizes = {
        "int16": 2,
        "int32": 4,
        "uint16": 2,
        "uint32": 4,
        "float": 4,
        "float16": 2,
        "bfloat16": 2,
    }
    torch_dtype = dtype_map.get(dtype, torch.int32)
    element_size = element_sizes.get(dtype, 4)

    if dtype in ["uint16", "uint32"]:
        a = torch.arange(N, dtype=torch.int32).to(torch_dtype).unsqueeze(0).expand(M, -1).npu()
    else:
        a = torch.arange(N, dtype=torch_dtype).unsqueeze(0).expand(M, -1).npu()
    all_multiples = torch.arange(0, element_size * N, element_size)
    random_indices = torch.randperm(len(all_multiples))[:N]
    random_multiples = all_multiples[random_indices].to(torch.uint32)
    tmp_tensor = random_multiples.reshape(1, N)
    tensor_cpu = tmp_tensor.repeat(M, 1)
    b = tensor_cpu.npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = generate_golden_gather(a, b).npu()

    if dtype in ["uint16", "uint32"]:
        torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("int16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
        pytest.param("uint16", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
        "float",
        "float16",
        pytest.param("bfloat16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["ascendc"])
@pytest.mark.parametrize("shape", [(128, 1024)])
def test_gather_slice(dtype, target, shape):
    M, N = shape
    block_M = 16
    block_N = N
    run_test_gather_slice(M, N, block_M, block_N, dtype, target)


def gatherb(M, N, block_M, block_N, b_len, repeat_time, dtype="uint16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, b_len), "uint32"),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, b_len), "uint32")
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * b_len], b_ub)

            T.tile.gatherb(c_ub, a_ub, b_ub, repeat_time, 1, 8)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def generate_golden_gatherb(a, b, N, max_index, element_size):
    result = torch.zeros(1, N, dtype=a.dtype)
    num_elements_per_gather = 32 // element_size
    for i in range(max_index):
        start = b[0, i].to(torch.int32) // element_size
        for j in range(num_elements_per_gather):
            result[0, i * num_elements_per_gather + j] = start + j
    return result


def run_test_gatherb(M, N, block_M, block_N, b_len, repeat_time, dtype, target):
    func = gatherb(M, N, block_M, block_N, b_len, repeat_time, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "uint16": torch.uint16,
        "uint32": torch.uint32,
    }
    element_sizes = {
        "uint16": 2,
        "uint32": 4,
    }
    torch_dtype = dtype_map.get(dtype, torch.uint16)
    element_size = element_sizes.get(dtype, 2)

    a = torch.arange(N, dtype=torch.int32).to(torch_dtype).unsqueeze(0).expand(M, -1).npu()
    tmp_tensor = torch.zeros(1, b_len, dtype=torch.uint32)
    for i in range(b_len):
        tmp_tensor[0, b_len - 1 - i] = i * 32
    b = tmp_tensor.expand(M, -1).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = generate_golden_gatherb(a, b, N, b_len, element_size).expand(M, -1).npu()

    torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["uint16", pytest.param("uint32", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(64, 1024)])
def test_gatherb(dtype, target, shape):
    M, N = shape
    block_M = 2
    block_N = N
    element_sizes = {
        "uint16": 2,
        "uint32": 4,
    }
    element_size = element_sizes.get(dtype, 2)
    b_len = (N * element_size - 1) // 32 + 1
    repeat_time = N * element_size // (32 * 8)
    run_test_gatherb(M, N, block_M, block_N, b_len, repeat_time, dtype, target)


def leaky_relu(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.leaky_relu(b_ub, a_ub, 2.0)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_leaky_relu(M, N, block_M, block_N, dtype, target):
    func = leaky_relu(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    leaky_relu_golden = nn.LeakyReLU(negative_slope=2.0)
    ref_b = leaky_relu_golden(a)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_leaky_relu(dtype, target, shape):
    M, N = shape
    block_M = 128
    block_N = 256
    run_test_leaky_relu(M, N, block_M, block_N, dtype, target)


def leaky_relu_slice(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            for i in range(block_M // VEC_NUM):
                T.tile.leaky_relu(b_ub[i, :], a_ub[i, :], 2.0)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_leaky_relu_slice(M, N, block_M, block_N, dtype, target):
    func = leaky_relu_slice(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    leaky_relu_golden = nn.LeakyReLU(negative_slope=2.0)
    ref_b = leaky_relu_golden(a)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_leaky_relu_slice(dtype, target, shape):
    M, N = shape
    block_M = 128
    block_N = 256
    run_test_leaky_relu_slice(M, N, block_M, block_N, dtype, target)


def ln(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.ln(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_ln(M, N, block_M, block_N, dtype, target):
    func = ln(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = abs(torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu())

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.log(a)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_ln(dtype, target, shape):
    M, N = shape
    block_M = 128
    block_N = 256
    run_test_ln(M, N, block_M, block_N, dtype, target)


def gathermask_fixed_mode(M, N, block_M, block_N, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_shared((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_shared((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.gather_mask(b_ub, a_ub, "P0101")

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_gathermask(M, N, block_M, block_N, dtype, target):
    func = gathermask_fixed_mode(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "float": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype, torch.int32)

    if dtype in ["uint16", "uint32"]:
        a = torch.arange(1, M * N + 1, dtype=torch.int32).to(torch_dtype).reshape(M, N).npu()
    else:
        a = torch.arange(1, M * N + 1, dtype=torch_dtype).reshape(M, N).npu()

    torch.npu.synchronize()

    b = func(a)
    b = b[:, 0 : N // 2]

    ref_b = a[:, ::2].reshape(M, N // 2)

    if dtype in ["uint16", "uint32"]:
        torch.testing.assert_close(b.cpu(), ref_b.cpu(), rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("int16", marks=pytest.mark.low_priority),
        pytest.param("int32", marks=pytest.mark.low_priority),
        pytest.param("uint16", marks=pytest.mark.low_priority),
        pytest.param("uint32", marks=pytest.mark.low_priority),
        "float",
        "float16",
        pytest.param("bfloat16", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(4, 256)])
def test_gathermask(dtype, target, shape):
    M, N = shape
    run_test_gathermask(M, N, 2, 256, dtype, target=target)


def gathermask_custom_mode(M, N, block_M, block_N, dtype="int32"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        idx: T.Tensor((1, 8), "uint32"),  # type: ignore
        B: T.Tensor((M, 8), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_shared((block_M // VEC_NUM, block_N), dtype)
            idx_ub = T.alloc_shared((1, 8), "uint32")
            b_ub = T.alloc_shared((block_M // VEC_NUM, 8), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(idx, idx_ub)

            T.tile.gather_mask(b_ub, a_ub, idx_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * 8])

    return main


def run_test_gathermask_custom_mode(M, N, block_M, block_N, target):
    func = gathermask_custom_mode(M, N, block_M, block_N)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.arange(1, M * N + 1, dtype=torch.int32).reshape(M, N).npu()
    idx = torch.tensor([[1, 2, 2, 5, 4, 6, 7, 8]], dtype=torch.uint32).npu()
    torch.npu.synchronize()

    b = func(a, idx)

    idx_cpu = idx.cpu().expand(M, -1).long()
    a_cpu = a.cpu()
    ref_b = a_cpu[torch.arange(M).unsqueeze(1), idx_cpu].npu()

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(4, 256)])
def test_gathermask_custom_mode(target, shape):
    M, N = shape
    run_test_gathermask_custom_mode(M, N, 2, 256, target=target)


def vec_max(M, N, block_M, block_N, dtype="float"):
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

            T.tile.max(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_vec_max(M, N, block_M, block_N, dtype, target):
    func = vec_max(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        b = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = torch.max(a, b)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_max(dtype, target, shape):
    M, N = shape
    run_test_vec_max(M, N, 64, 128, dtype, target=target)


def vec_max_row_region(dtype):
    @T.prim_func
    def main(
        A: T.Tensor((4, 64), dtype),  # type: ignore
        B: T.Tensor((4, 64), dtype),  # type: ignore
        C: T.Tensor((4, 64), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((4, 64), dtype)
            b_ub = T.alloc_ub((4, 64), dtype)
            c_ub = T.alloc_ub((4, 64), dtype)
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.tile.max(c_ub[1:3, :], a_ub[1:3, :], b_ub[1:3, :])
            T.copy(c_ub, C)

    return main


def run_test_vec_max_row_region(dtype, target):
    func = vec_max_row_region(dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.randn(4, 64, dtype=torch_dtype).npu()
    b = torch.randn(4, 64, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = torch.max(a, b)
    torch.testing.assert_close(c[1:3, :], ref_c[1:3, :], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_vec_max_row_region(dtype, target):
    run_test_vec_max_row_region(dtype, target)


def test_binary_op_region_validation():
    dst = tir.decl_buffer((4, 64), "float32", scope="shared.ub")
    src0 = tir.decl_buffer((4, 64), "float32", scope="shared.ub")
    src1 = tir.decl_buffer((4, 64), "float32", scope="shared.ub")

    # Flat-contiguous regions keep the linear vector semantics and are accepted.
    whole = T.tile.max(dst[:, :], src0[:, :], src1[:, :])
    assert int(whole.args[3]) == 4 * 64
    rows = T.tile.max(dst[1:3, :], src0[1:3, :], src1[1:3, :])
    assert int(rows.args[3]) == 2 * 64
    single_row = T.tile.max(dst[2, :], src0[2, :], src1[2, :])
    assert int(single_row.args[3]) == 64
    row_window = T.tile.max(dst[2, 8:40], src0[2, 8:40], src1[2, 8:40])
    assert int(row_window.args[3]) == 32

    vec_dst = tir.decl_buffer((256,), "float32", scope="shared.ub")
    vec_src0 = tir.decl_buffer((256,), "float32", scope="shared.ub")
    vec_src1 = tir.decl_buffer((256,), "float32", scope="shared.ub")
    span = T.tile.max(vec_dst[8:40], vec_src0[8:40], vec_src1[8:40])
    assert int(span.args[3]) == 32

    # Column-offset slices are rejected at trace time instead of silently
    # producing wrong results (aligned offset) or aicore exception 507015
    # (unaligned offset). See issue #1680.
    column_window = r"must be contiguous when flattened"
    with pytest.raises(ValueError, match=column_window):
        T.tile.max(dst[:, 8:40], src0[:, 8:40], src1[:, 8:40])
    with pytest.raises(ValueError, match=column_window):
        T.tile.max(dst[:, 8:40], src0[:, 8:40], 1.0)
    with pytest.raises(ValueError, match=column_window):
        T.tile.max(dst, src0, src1[:, 8:40])
    with pytest.raises(ValueError, match=column_window):
        T.tile.add(dst[:, 8:40], src0[:, 8:40], src1[:, 8:40])


def test_binary_op_dynamic_src1_shape_skips_static_assert():
    """Dynamic (symbolic) src1 shapes must not trip the static size assert.

    The full-buffer src1 capacity check compares Python values; when the
    shape contains a symbolic variable (tir.Var), the comparison would
    produce a TIR expression that Python's assert cannot evaluate,
    raising ValueError instead. Dynamic shapes must skip the check and
    pass through (regression test for the assert guard).
    """
    dst = tir.decl_buffer((64,), "float16", scope="shared.ub")
    src0 = tir.decl_buffer((64,), "float16", scope="shared.ub")
    n = tir.Var("n", "int32")
    src1_dynamic = tir.decl_buffer((n,), "float16", scope="shared.ub")
    # Must not raise ValueError from the assert on a symbolic comparison
    T.tile.add(dst, src0, src1_dynamic)


def vec_maxs(M, N, block_M, block_N, scalar, dtype="float"):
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
            T.tile.max(b_ub, a_ub, scalar)
            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


def run_test_vec_maxs(M, N, block_M, block_N, scalar, dtype, target):
    func = vec_maxs(M, N, block_M, block_N, scalar, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        a = a * 50

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.clamp_min(a, scalar)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_maxs(dtype, target, shape):
    M, N = shape
    scalar = 2.0 if dtype in ["float", "float16"] else 2
    run_test_vec_maxs(M, N, 64, 32, scalar=scalar, dtype=dtype, target=target)


def vec_min(M, N, block_M, block_N, dtype="float"):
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

            T.tile.min(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_vec_min(M, N, block_M, block_N, dtype, target):
    func = vec_min(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        b = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = torch.min(a, b)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_min(dtype, target, shape):
    M, N = shape
    run_test_vec_min(M, N, 64, 128, dtype, target=target)


def vec_mins(M, N, block_M, block_N, scalar, dtype="float"):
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
            T.tile.min(b_ub, a_ub, scalar)
            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


def run_test_vec_mins(M, N, block_M, block_N, scalar, dtype, target):
    func = vec_mins(M, N, block_M, block_N, scalar, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        a = a * 50

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.clamp_max(a, scalar)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_mins(dtype, target, shape):
    M, N = shape
    scalar = 2.0 if dtype in ["float", "float16"] else 2
    run_test_vec_mins(M, N, 64, 32, scalar=scalar, dtype=dtype, target=target)


def vec_mul(M, N, block_M, block_N, dtype="float"):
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

            T.tile.mul(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_vec_mul(M, N, block_M, block_N, dtype, target):
    func = vec_mul(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        b = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = a * b

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_mul(dtype, target, shape):
    M, N = shape
    run_test_vec_mul(M, N, 64, 128, dtype, target=target)


def vec_muls(M, N, block_M, block_N, scalar, dtype="float"):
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
            T.tile.mul(b_ub, a_ub, scalar)
            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


def run_test_vec_muls(M, N, block_M, block_N, scalar, dtype, target):
    func = vec_muls(M, N, block_M, block_N, scalar, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = a * scalar

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_muls(dtype, target, shape):
    M, N = shape
    scalar = 2.0 if dtype in ["float", "float16"] else 2
    run_test_vec_muls(M, N, 64, 32, scalar=scalar, dtype=dtype, target=target)


def bitwise_or(M, N, block_M, block_N, dtype="int16"):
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

            T.tile.bitwise_or(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_bitwise_or(M, N, block_M, block_N, dtype, target):
    func = bitwise_or(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.int16 if dtype == "int16" else torch.uint16
    a = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()
    b = torch.randint(0, 10, (M, N), dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = a | b

    assert_close_npu(c, ref_c, dtype, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["int16", pytest.param("uint16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_bitwise_or(dtype, target, shape):
    M, N = shape
    run_test_bitwise_or(M, N, 128, 256, dtype, target=target)


# ---- Factcheck: extended bitwise_or tests ----

_TORCH_INT_DTYPE_OR = {
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "uint16": torch.uint16,
    "int32": torch.int32,
    "uint32": torch.uint32,
}

_BITWISE_OR_BLOCK_M = {
    "int8": 128,
    "uint8": 128,
    "int16": 128,
    "uint16": 128,
    "int32": 64,
    "uint32": 64,
}


def run_test_bitwise_or_ext(dtype, target):
    """Extended bitwise_or test supporting int8/uint8/int32/uint32."""
    M, N = 1024, 1024
    block_M = _BITWISE_OR_BLOCK_M[dtype]
    block_N = 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N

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
            T.tile.bitwise_or(c_ub, a_ub, b_ub)
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    td = _TORCH_INT_DTYPE_OR[dtype]
    a = torch.randint(0, 100, (M, N), dtype=td).npu()
    b = torch.randint(0, 100, (M, N), dtype=td).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = a | b
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,target",
    [
        ("int8", "pto"),
        pytest.param("uint8", "ascendc", marks=pytest.mark.low_priority),
        pytest.param("uint8", "pto", marks=pytest.mark.low_priority),
    ],
)
def test_bitwise_or_int8_uint8(dtype, target):
    """int8 is PTO-only: the AscendC vector instruction selector rejects signed
    int8 for bitwise_or. uint8 is supported on both backends."""
    run_test_bitwise_or_ext(dtype, target)


def run_test_bitwise_or_uint8_odd_width(shape, target):
    """uint8 odd-width tiles must not drop the tail byte on the PTO path."""
    dtype = "uint8"

    @T.prim_func
    def main(
        A: T.Tensor(shape, dtype),  # type: ignore
        B: T.Tensor(shape, dtype),  # type: ignore
        C: T.Tensor(shape, dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            a_ub = T.alloc_ub(shape, dtype)
            b_ub = T.alloc_ub(shape, dtype)
            c_ub = T.alloc_ub(shape, dtype)
            if vid == 0:
                T.copy(A, a_ub)
                T.copy(B, b_ub)
                T.tile.bitwise_or(c_ub, a_ub, b_ub)
                T.copy(c_ub, C)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(0, 100, shape, dtype=torch.uint8).npu()
    b = torch.randint(0, 100, shape, dtype=torch.uint8).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = a | b
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape",
    [
        (255,),
        (4, 101),
    ],
    ids=["odd-1d", "odd-2d"],
)
@pytest.mark.parametrize("target", ["pto"])
def test_bitwise_or_uint8_odd_width(shape, target):
    """PTO widens uint8 via uint16 reinterpreting; odd valid widths must not
    lose the tail byte (the u16 view used floor(ColValid / 2))."""
    run_test_bitwise_or_uint8_odd_width(shape, target)


def run_test_bitwise_or_scalar(target):
    """Scalar src1 path generates tl.ascend_bitwise_ors which is not registered."""
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N
    dtype = "int16"

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.bitwise_or(c_ub, a_ub, 0xFF)
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_or_scalar_not_registered_raises(target):
    """Scalar src1 path uses tl.ascend_bitwise_ors which is not registered in C++.

    The failure diagnostic must actually point at the unregistered op - a bare
    wide catch would also pass on unrelated failures (e.g. NameError).
    """
    with pytest.raises((Exception, SystemExit)) as excinfo:  # noqa: B017
        run_test_bitwise_or_scalar(target)
    diagnostic = "".join(traceback.format_exception(type(excinfo.value), excinfo.value, excinfo.tb))
    assert "ascend_bitwise_ors" in diagnostic, f"expected the tl.ascend_bitwise_ors unregistered-op diagnostic, got: {diagnostic[:300]}"


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_or_buffer_region(target):
    """BufferRegion slices are supported as operands."""
    M, N = 1024, 1024
    block_M, block_N = 128, 256
    VEC_NUM = 2
    m_num = M // block_M
    n_num = N // block_N
    dtype = "int16"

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
            T.tile.bitwise_or(
                c_ub[0 : block_M // VEC_NUM, 0:block_N],
                a_ub[0 : block_M // VEC_NUM, 0:block_N],
                b_ub[0 : block_M // VEC_NUM, 0:block_N],
            )
            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(0, 100, (M, N), dtype=torch.int16).npu()
    b = torch.randint(0, 100, (M, N), dtype=torch.int16).npu()
    torch.npu.synchronize()
    c = func(a, b)
    ref_c = a | b
    assert_close_npu(c, ref_c, dtype, rtol=0, atol=0)


def run_test_bitwise_or_slice_contiguous(target, mode):
    """Contiguous slices with non-zero offsets must process exactly the slice.

    Every element outside the slice keeps its sentinel value untouched,
    pinning the contiguous-slice contract: only physically contiguous
    regions (full-width row ranges or single-row column ranges) are valid.
    """
    shape = (4, 32)
    dtype = "int16"

    if mode == "row-range":

        @T.prim_func
        def main(
            A: T.Tensor(shape, dtype),  # type: ignore
            B: T.Tensor(shape, dtype),  # type: ignore
            C_in: T.Tensor(shape, dtype),  # type: ignore
            C_out: T.Tensor(shape, dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (_, vid):
                a_ub = T.alloc_ub(shape, dtype)
                b_ub = T.alloc_ub(shape, dtype)
                c_ub = T.alloc_ub(shape, dtype)
                if vid == 0:
                    T.copy(A, a_ub)
                    T.copy(B, b_ub)
                    T.copy(C_in, c_ub)
                    T.tile.bitwise_or(c_ub[2:4, 0:32], a_ub[2:4, 0:32], b_ub[2:4, 0:32])
                    T.copy(c_ub, C_out)

    else:

        @T.prim_func
        def main(
            A: T.Tensor(shape, dtype),  # type: ignore
            B: T.Tensor(shape, dtype),  # type: ignore
            C_in: T.Tensor(shape, dtype),  # type: ignore
            C_out: T.Tensor(shape, dtype),  # type: ignore
        ):
            with T.Kernel(1, is_npu=True) as (_, vid):
                a_ub = T.alloc_ub(shape, dtype)
                b_ub = T.alloc_ub(shape, dtype)
                c_ub = T.alloc_ub(shape, dtype)
                if vid == 0:
                    T.copy(A, a_ub)
                    T.copy(B, b_ub)
                    T.copy(C_in, c_ub)
                    T.tile.bitwise_or(c_ub[0:1, 16:32], a_ub[0:1, 16:32], b_ub[0:1, 16:32])
                    T.copy(c_ub, C_out)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(1, 100, shape, dtype=torch.int16).npu()
    b = torch.randint(1, 100, shape, dtype=torch.int16).npu()
    sentinel = torch.arange(1000, 1000 + shape[0] * shape[1], dtype=torch.int16).reshape(shape)
    c_out = func(a, b, sentinel.npu())
    torch.npu.synchronize()
    out = c_out.cpu()
    rows, cols = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    expected = (rows >= 2) if mode == "row-range" else ((rows == 0) & (cols >= 16))
    assert bool((out[~expected] == sentinel[~expected]).all()), "out-of-slice sentinel corrupted"
    assert bool((out[expected] == (a.cpu() | b.cpu())[expected]).all()), "wrong values inside the slice"


@pytest.mark.parametrize(
    "mode",
    [
        "row-range",
        "row+col",
    ],
)
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_bitwise_or_slice_contiguous(mode, target):
    run_test_bitwise_or_slice_contiguous(target, mode)


def test_bitwise_or_noncontiguous_region_rejected():
    """Non flat-contiguous BufferRegions are rejected at trace time.

    binary_op lowers a region to a single linear vector operation, so
    column-offset slices would silently lose their per-row layout; the
    frontend validation rejects them with a clear ValueError instead
    (see test_binary_op_region_validation). Lock the protection in for
    bitwise_or specifically.
    """
    dst = tir.decl_buffer((2, 32), "int16", scope="shared.ub")
    src0 = tir.decl_buffer((2, 32), "int16", scope="shared.ub")
    src1 = tir.decl_buffer((2, 32), "int16", scope="shared.ub")
    with pytest.raises(ValueError, match=r"must be contiguous when flattened"):
        T.tile.bitwise_or(dst[:, 16:32], src0[:, 16:32], src1[:, 16:32])


def run_test_bitwise_or_uint8_slice_tail_sentinel(target):
    """Odd-width slices must process the tail byte without touching the byte
    after the slice: processing the straddling uint16 pair would clobber
    out-of-slice data (e.g. buf[0:255] on a 256-byte buffer turns c[255]
    into a|b)."""
    shape_full = (256,)

    @T.prim_func
    def main(
        A: T.Tensor(shape_full, "uint8"),  # type: ignore
        B: T.Tensor(shape_full, "uint8"),  # type: ignore
        C_in: T.Tensor(shape_full, "uint8"),  # type: ignore
        C_out: T.Tensor(shape_full, "uint8"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            a_ub = T.alloc_ub(shape_full, "uint8")
            b_ub = T.alloc_ub(shape_full, "uint8")
            c_ub = T.alloc_ub(shape_full, "uint8")
            if vid == 0:
                T.copy(A, a_ub)
                T.copy(B, b_ub)
                T.copy(C_in, c_ub)
                T.tile.bitwise_or(c_ub[0:255], a_ub[0:255], b_ub[0:255])
                T.copy(c_ub, C_out)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.randint(1, 100, shape_full, dtype=torch.uint8)
    b = torch.randint(1, 100, shape_full, dtype=torch.uint8)
    c_in = torch.full(shape_full, 0x0F, dtype=torch.uint8)
    c_in[255] = 0xA5
    c_out = func(a.npu(), b.npu(), c_in.npu())
    torch.npu.synchronize()
    out = c_out.cpu()
    assert bool((out[:255] == (a[:255] | b[:255])).all()), "in-slice values wrong"
    assert out[255] == 0xA5, f"out-of-slice sentinel corrupted: {int(out[255]):#04x}"


@pytest.mark.parametrize("target", ["pto"])
def test_bitwise_or_uint8_slice_tail_sentinel(target):
    run_test_bitwise_or_uint8_slice_tail_sentinel(target)


def vec_pow(M, N, block_M, block_N, dtype="float"):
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

            T.tile.pow(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_pow(M, N, block_M, block_N, dtype, target):
    func = vec_pow(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype == "int32":
        a = torch.randint(1, 10, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(0, 5, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.rand(M, N, dtype=torch_dtype).npu() + 0.5
        b = torch.rand(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = torch.pow(a, b)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


pow_dtype_target_params = [
    ("float", "ascendc"),
    ("float16", "ascendc"),
    ("float", "pto"),
    ("float16", "pto"),
    pytest.param("int32", "ascendc", marks=pytest.mark.low_priority),
]


@pytest.mark.parametrize("dtype,target", pow_dtype_target_params)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_pow(dtype, target, shape):
    M, N = shape
    run_test_pow(M, N, 128, 128, dtype, target=target)


def vec_pow_slice(M, N, block_M, block_N, dtype="float"):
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
            for i in range(block_M // VEC_NUM):
                T.tile.pow(c_ub[i, :], a_ub[i, :], b_ub[i, :])

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_pow_slice(M, N, block_M, block_N, dtype, target):
    func = vec_pow_slice(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype == "int32":
        a = torch.randint(1, 10, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(0, 5, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.rand(M, N, dtype=torch_dtype).npu() + 0.5
        b = torch.rand(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = torch.pow(a, b)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype,target", pow_dtype_target_params)
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_pow_slice(dtype, target, shape):
    M, N = shape
    run_test_pow_slice(M, N, 128, 128, dtype, target=target)


def reciprocal(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.reciprocal(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_reciprocal(M, N, block_M, block_N, dtype, target):
    func = reciprocal(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.rand(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu() * 0.9 + 0.1

    torch.npu.synchronize()

    b = func(a)

    ref_b = 1 / a

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_reciprocal(dtype, target, shape):
    M, N = shape
    run_test_reciprocal(M, N, 128, 128, dtype, target=target)


def relu(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.relu(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_relu(M, N, block_M, block_N, dtype, target):
    func = relu(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "float32": torch.float32,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype == "int32":
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.relu(a)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float16", "float32", pytest.param("int32", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_relu(dtype, target, shape):
    M, N = shape
    run_test_relu(M, N, 128, 256, dtype, target=target)


def rsqrt(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.rsqrt(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_rsqrt(M, N, block_M, block_N, dtype, target):
    func = rsqrt(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.rsqrt(a)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2, equal_nan=True)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_rsqrt(dtype, target, shape):
    M, N = shape
    run_test_rsqrt(M, N, 128, 256, dtype, target=target)


_UNARY_INPLACE_OPS = {
    "exp": T.tile.exp,
    "ln": T.tile.ln,
    "abs": T.tile.abs,
    "sqrt": T.tile.sqrt,
    "rsqrt": T.tile.rsqrt,
    "reciprocal": T.tile.reciprocal,
}

_UNARY_INPLACE_GOLDENS = {
    "exp": torch.exp,
    "ln": torch.log,
    "abs": torch.abs,
    "sqrt": torch.sqrt,
    "rsqrt": torch.rsqrt,
    "reciprocal": torch.reciprocal,
}


def unary_inplace(op_name, N, dtype="float"):
    op = _UNARY_INPLACE_OPS[op_name]

    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),  # type: ignore
        B: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((N,), dtype)
            T.copy(A, a_ub)
            op(a_ub, a_ub)
            T.copy(a_ub, B)

    return main


def run_test_unary_inplace(op_name, N, dtype, target):
    func = unary_inplace(op_name, N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    if op_name == "abs":
        a = torch.randn(N, dtype=torch_dtype).npu()
    else:
        a = (torch.rand(N, dtype=torch_dtype) * 3.0 + 0.5).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = _UNARY_INPLACE_GOLDENS[op_name](a)
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "op_name",
    [
        "exp",
        pytest.param("ln", marks=pytest.mark.low_priority),
        pytest.param("abs", marks=pytest.mark.low_priority),
        pytest.param("sqrt", marks=pytest.mark.low_priority),
        pytest.param("rsqrt", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_unary_inplace(op_name, dtype, target):
    run_test_unary_inplace(op_name, 256, dtype, target)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float", "float16"])
def test_reciprocal_inplace(dtype):
    run_test_unary_inplace("reciprocal", 256, dtype, "ascendc")


def pow_inplace(M, N, block_M, block_N, dtype="float"):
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
            T.tile.pow(a_ub, a_ub, b_ub)
            T.copy(a_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_pow_inplace(M, N, block_M, block_N, dtype, target):
    func = pow_inplace(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    a = torch.rand(M, N, dtype=torch_dtype).npu() + 0.5
    b = torch.rand(M, N, dtype=torch_dtype).npu() * 8.0 - 4.0

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = torch.pow(a, b)
    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", pytest.param("float16", marks=pytest.mark.low_priority)])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_pow_inplace(dtype, target):
    run_test_pow_inplace(256, 256, 64, 64, dtype, target)


@pytest.mark.parametrize("dtype,target", [("int16", "ascendc")])
def test_pow_unsupported_dtype_raises(dtype, target):
    @T.prim_func
    def main(
        A: T.Tensor((64, 64), dtype),  # type: ignore
        B: T.Tensor((64, 64), dtype),  # type: ignore
        C: T.Tensor((64, 64), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((64, 64), dtype)
            b_ub = T.alloc_ub((64, 64), dtype)
            c_ub = T.alloc_ub((64, 64), dtype)
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.tile.pow(c_ub, a_ub, b_ub)
            T.copy(c_ub, C)

    with pytest.raises(RuntimeError, match="Compilation Failed|Pow only supports"):  # noqa: B017
        tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)


def vec_select(M, N, block_M, block_N, mode, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
        MASK: T.Tensor((M, N // 8), "uint8"),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            selmask_ub = T.alloc_ub((block_M // VEC_NUM, block_N // 8), "uint8")
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(B[bx * block_M + vid * block_M // VEC_NUM, by * block_N], b_ub)
            T.copy(MASK[bx * block_M + vid * block_M // VEC_NUM, by * block_N // 8], selmask_ub)

            T.tile.select(c_ub, selmask_ub, a_ub, b_ub, mode)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def select_by_mask_bits_select(A, B, M):
    """
    select element from A or B by bits in M, then set it to C

    Args:
        A: torch.Tensor, shape (128, 128), float32 or float16
        B: torch.Tensor, shape (128, 128), float32 or float16
        M: torch.Tensor, shape (128, 16), uint8,

    Returns:
        C: torch.Tensor, shape (128, 128), same dtype as A
    """
    assert A.dtype == B.dtype, "A and B must have the same dtype"
    assert M.dtype == torch.uint8, "M must be uint8"

    C = torch.zeros_like(A).npu()
    M_cpu = M.cpu()

    for i in range(M_cpu.size(0)):
        for j in range(M_cpu.size(1)):
            byte_val = M_cpu[i, j]

            start_col = j * 8

            for bit_pos in range(8):
                col = start_col + bit_pos
                if (byte_val >> bit_pos) & 1:
                    C[i, col] = A[i, col]
                else:
                    C[i, col] = B[i, col]

    return C


def run_test_vec_select(M, N, block_M, block_N, mode, dtype, target):
    torch.npu.config.allow_internal_format = True

    func = vec_select(M, N, block_M, block_N, mode, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = torch.zeros(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
    b = torch.ones(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
    m = torch.full((M, N // 8), 0xF, dtype=torch.uint8).npu()

    torch.npu.synchronize()

    c = func(a, b, m)

    ref_c = select_by_mask_bits_select(a, b, m)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
@pytest.mark.parametrize("shape", [(256, 256)])
def test_vec_select(dtype, target, shape):
    M, N = shape
    block_M = 64
    block_N = 128
    mode = "VSEL_CMPMASK_SPR"
    run_test_vec_select(M, N, block_M, block_N, mode, dtype, target)


def vec_select_scalar(M, N, block_M, block_N, mode, b_scalar, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        MASK: T.Tensor((M, N // 8), "uint8"),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            selmask_ub = T.alloc_ub((block_M // VEC_NUM, block_N // 8), "uint8")
            c_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.copy(MASK[bx * block_M + vid * block_M // VEC_NUM, by * block_N // 8], selmask_ub)

            T.tile.select(c_ub, selmask_ub, a_ub, b_scalar, mode)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def select_by_mask_bits_select_scalar(A, b, M):
    """
    select value by mask bits of M from A or B to assign to C

    Args:
        A: torch.Tensor, shape (128, 128), float32 or float16
        B: scalar value
        M: torch.Tensor, shape (128, 16), uint8, 每个元素存储8个bit位

    Returns:
        C: torch.Tensor, shape (128, 128), same dtype as A
    """
    assert M.dtype == torch.uint8, "M must be uint8"

    C = torch.zeros_like(A).npu()
    M_cpu = M.cpu()

    for i in range(M_cpu.size(0)):
        for j in range(M_cpu.size(1)):
            byte_val = M_cpu[i, j]

            start_col = j * 8

            for bit_pos in range(8):
                col = start_col + bit_pos
                if (byte_val >> bit_pos) & 1:
                    C[i, col] = A[i, col]
                else:
                    C[i, col] = b

    return C


def run_test_vec_select_scalar(M, N, block_M, block_N, mode, b_scalar, dtype, target):
    torch.npu.config.allow_internal_format = True

    func = vec_select_scalar(M, N, block_M, block_N, mode, b_scalar, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.zeros(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
    m = torch.full((M, N // 8), 0xF, dtype=torch.uint8).npu()

    torch.npu.synchronize()

    c = func(a, m)

    ref_c = select_by_mask_bits_select_scalar(a, b_scalar, m)

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
@pytest.mark.parametrize("shape", [(256, 256)])
def test_vec_select_scalar(dtype, target, shape):
    M, N = shape
    block_M = 64
    block_N = 128
    mode = "VSEL_TENSOR_SCALAR_MODE"
    b_scalar = 1.0
    run_test_vec_select_scalar(M, N, block_M, block_N, mode, b_scalar, dtype, target)


def sin(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2
    sub_block_M = block_M // VEC_NUM

    @T.prim_func
    def main(
        A: T.Tensor([M, N], dtype),  # type: ignore
        B: T.Tensor([M, N], dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a = T.alloc_ub([sub_block_M, block_N], dtype)
            b = T.alloc_ub([sub_block_M, block_N], dtype)
            T.copy(
                A[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N], a
            )  # Load input
            T.tile.sin(b, a)  # Compute sin
            T.copy(
                b, B[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N]
            )  # Store output

    return main


def run_test_sin(dtype, target):
    test_configs = [
        (1024, 1024, 128, 128),
    ]

    for M, N, block_M, block_N in test_configs:
        func = sin(M, N, block_M, block_N, dtype)
        func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
        a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
        b = func(a)
        ref_b = torch.sin(a)
        torch.testing.assert_close(b, ref_b, rtol=1e-4, atol=1e-4)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_sin(dtype, target):
    run_test_sin(dtype, target)


def sin_slice(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2
    sub_block_M = block_M // VEC_NUM

    @T.prim_func
    def main(
        A: T.Tensor([M, N], dtype),  # type: ignore
        B: T.Tensor([M, N], dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num
            a = T.alloc_ub([sub_block_M, block_N], dtype)
            b = T.alloc_ub([sub_block_M, block_N], dtype)
            T.copy(
                A[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N], a
            )  # Load input
            for i in range(sub_block_M):
                T.tile.sin(b[i, :], a[i, :])  # Compute sin
            T.copy(
                b, B[bx * block_M + vid * sub_block_M : bx * block_M + (vid + 1) * sub_block_M, by * block_N : (by + 1) * block_N]
            )  # Store output

    return main


def run_test_sin_slice(dtype, target):
    test_configs = [
        (1024, 1024, 128, 128),
    ]

    for M, N, block_M, block_N in test_configs:
        func = sin_slice(M, N, block_M, block_N, dtype)
        func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
        a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
        b = func(a)
        ref_b = torch.sin(a)
        torch.testing.assert_close(b, ref_b, rtol=1e-4, atol=1e-4)


@pytest.mark.low_priority
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc"])
def test_sin_slice(dtype, target):
    run_test_sin_slice(dtype, target)


def sort(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 1

    ub_N = ((block_N + 31) // 32) * 32

    @T.prim_func
    def main(
        a: T.Tensor((M, N), dtype),
        b: T.Tensor((M, 2 * N), dtype),
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            src_ub = T.alloc_ub((block_M // VEC_NUM, ub_N), dtype)
            dst_ub = T.alloc_ub((block_M // VEC_NUM, ub_N * 2), dtype)

            T.copy(a[bx * block_M + vid * block_M // VEC_NUM, by * ub_N], src_ub)

            T.tile.sort(dst_ub, src_ub, block_N)

            T.copy(dst_ub, b[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_sort(M, N, block_M, block_N, dtype, target):
    func = sort(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float if dtype in ("float", "float32") else torch.float16
    a = torch.arange(0, M * N, dtype=torch_dtype).reshape(M, N).npu()
    b = func(a)

    b_cpu = b.cpu().float().reshape(-1)
    a_cpu = a.cpu().float().reshape(-1)

    out_values = b_cpu[0::2][:N]
    out_indices = b_cpu[1::2][:N]

    ref_vals, ref_index = torch.sort(a_cpu, descending=True)

    torch.testing.assert_close(out_values, ref_vals, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out_indices, ref_index.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1, 131)])
def test_sort(dtype, target, shape):
    M, N = shape
    block_M = 1
    block_N = 131
    run_test_sort(M, N, block_M, block_N, dtype, target)


def sort32(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    out_size_multiplier = 4 if dtype == "float16" else 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), "uint32"),  # type: ignore
        C: T.Tensor((M, out_size_multiplier * N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N // VEC_NUM), dtype)
            b_ub = T.alloc_ub((block_M, block_N // VEC_NUM), "uint32")
            c_ub = T.alloc_ub((block_M, out_size_multiplier * block_N // VEC_NUM), dtype)

            T.copy(A[bx * block_M, by * block_N + vid * block_N // VEC_NUM], a_ub)
            T.copy(B[bx * block_M, by * block_N + vid * block_N // VEC_NUM], b_ub)

            T.tile.sort32(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M, out_size_multiplier * (by * block_N + vid * block_N // VEC_NUM)])

    return main


def run_test_sort32(M, N, block_M, block_N, dtype, target):
    func = sort32(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    out_size_multiplier = 4 if dtype == "float16" else 2

    if dtype == "float16":
        a = torch.randint(low=1, high=101, size=(M, N), dtype=torch.int32).to(torch.float16).npu()
    else:
        a = torch.randint(low=1, high=101, size=(M, N), dtype=torch_dtype).npu()
    b = torch.zeros((M, N), dtype=torch.uint32).npu()

    torch.npu.synchronize()

    c = func(a, b)
    group_size = 32
    total_elements = M * N
    b_ref = torch.zeros((M, N), dtype=torch.int32, device="npu")
    src0_flat = a.flatten()
    src1_flat = b_ref.flatten()

    total_groups = (total_elements + group_size - 1) // group_size
    for i in range(total_groups):
        start = i * group_size
        end = min((i + 1) * group_size, total_elements)

        group_src0 = src0_flat[start:end]
        group_src1 = src1_flat[start:end]
        sorted_indices = torch.argsort(group_src0, descending=True)

        src0_flat[start:end] = group_src0[sorted_indices]
        src1_flat[start:end] = group_src1[sorted_indices]

    sorted_src0 = src0_flat.reshape(M, N)
    sorted_src1 = src1_flat.reshape(M, N)

    ref_c = torch.empty((M, out_size_multiplier * N), dtype=torch_dtype)
    if dtype == "float16":
        sorted_values = sorted_src0.to(torch_dtype)
        sorted_indices_bytes = sorted_src1.view(torch.int16).reshape(M, N * 2)
        ref_c[:, 0::4] = sorted_values
        ref_c[:, 1::4] = torch.zeros_like(sorted_values)
        ref_c[:, 2::4] = sorted_indices_bytes[:, 0::2]
        ref_c[:, 3::4] = sorted_indices_bytes[:, 1::2]
    else:
        ref_c[:, ::2] = sorted_src0.to(torch_dtype)
        ref_c[:, 1::2] = sorted_src1.to(torch_dtype).view(torch_dtype)

    torch.testing.assert_close(c, ref_c.npu(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_sort32(dtype, target, shape):
    M, N = shape
    block_M = 64
    block_N = 128
    run_test_sort32(M, N, block_M, block_N, dtype, target)


def topk(M, N, K, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 1

    ub_N = ((block_N + 31) // 32) * 32

    @T.prim_func
    def main(
        a: T.Tensor((M, N), dtype),
        b: T.Tensor((M, 2 * K), dtype),
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            src_ub = T.alloc_ub((block_M // VEC_NUM, ub_N), dtype)
            dst_ub = T.alloc_ub((block_M // VEC_NUM, K * 2), dtype)

            T.copy(a[bx * block_M + vid * block_M // VEC_NUM, by * ub_N], src_ub)

            T.tile.topk(dst_ub, src_ub, K, block_N)

            T.copy(dst_ub, b[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_topk(M, N, K, block_M, block_N, dtype, target):
    func = topk(M, N, K, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float if dtype in ("float", "float32") else torch.float16
    a = torch.arange(0, M * N, dtype=torch_dtype).reshape(M, N).npu()
    b = func(a)

    b_cpu = b.cpu().float().reshape(-1)
    a_cpu = a.cpu().float().reshape(-1)

    out_values = b_cpu[0::2][:K]
    out_indices = b_cpu[1::2][:K]

    topk_vals, topk_index = torch.sort(a_cpu, descending=True)
    ref_values = topk_vals[:K]
    ref_indices = topk_index[:K].float()

    torch.testing.assert_close(out_values, ref_values, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out_indices, ref_indices.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1, 51)])
def test_topk(dtype, target, shape):
    M, N = shape
    block_M = 1
    block_N = 51
    K = 10
    run_test_topk(M, N, K, block_M, block_N, dtype, target)


def sqrt(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.sqrt(b_ub, a_ub)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_sqrt(M, N, block_M, block_N, dtype, target):
    func = sqrt(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.rand(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = torch.sqrt(a)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_sqrt(dtype, target, shape):
    M, N = shape
    run_test_sqrt(M, N, 128, 256, dtype, target=target)


def vec_sub(M, N, block_M, block_N, dtype="float"):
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

            T.tile.sub(c_ub, a_ub, b_ub)

            T.copy(c_ub, C[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_vec_sub(M, N, block_M, block_N, dtype, target):
    func = vec_sub(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
        b = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()
        b = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    c = func(a, b)

    ref_c = a - b

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_sub(dtype, target, shape):
    M, N = shape
    run_test_vec_sub(M, N, 64, 128, dtype, target=target)


def vec_subs(M, N, block_M, block_N, scalar, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor[(M, N), dtype],
        B: T.Tensor[(M, N), dtype],
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_shared((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_shared((block_M // VEC_NUM, block_N), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.tile.sub(b_ub, a_ub, scalar)

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

    return main


def run_test_vec_subs(M, N, block_M, block_N, scalar, dtype, target):
    func = vec_subs(M, N, block_M, block_N, scalar, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int16", "int32"]:
        a = torch.randint(-100, 100, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = a - scalar

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "dtype",
    ["float", "float16", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(1024, 1024)])
def test_vec_subs(dtype, target, shape):
    M, N = shape
    scalar = 3.0 if dtype in ["float", "float16"] else 3
    run_test_vec_subs(M, N, 128, 256, scalar, dtype, target=target)


def test_subs_int16_negates_before_scalar_conversion():
    @T.prim_func
    def main(A: T.Tensor((128,), "int16"), B: T.Tensor((128,), "int16")):
        with T.Kernel(1, threads=1, is_npu=True):
            a_ub = T.alloc_ub((128,), "int16")
            b_ub = T.alloc_ub((128,), "int16")
            T.copy(A, a_ub)
            T.tile.sub(b_ub, a_ub, 32768.0)
            T.copy(b_ub, B)

    kernel = tilelang.compile(main, out_idx=[1], target="ascendc", pass_configs=pass_configs)
    a = torch.zeros((128,), dtype=torch.int16).npu()
    expected = torch.full((128,), -32768, dtype=torch.int16)
    torch.testing.assert_close(kernel(a).cpu(), expected, rtol=0, atol=0)


def transpose(M, N, block_M, block_N, dtype="int16"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((N, M), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((M, N), dtype)
            b_ub = T.alloc_ub((N, M), dtype)

            T.copy(A, a_ub)

            T.tile.transpose(b_ub, a_ub)

            T.copy(b_ub, B)

    return main


def run_test_transpose(M, N, block_M, block_N, dtype, target):
    func = transpose(M, N, block_M, block_N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    dtype_map = {
        "float": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int8": torch.int8,
        "int16": torch.int16,
        "int32": torch.int32,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float32)

    if dtype in ["int8", "int16", "int32", "uint16", "uint32"]:
        lo = -100 if dtype in ["int8", "int16", "int32"] else 0
        hi = 100 if dtype in ["int8", "int16", "int32"] else 200
        a = torch.randint(lo, hi, (M, N), dtype=torch_dtype).npu()
    else:
        a = torch.randn(M, N, dtype=torch_dtype).npu()

    torch.npu.synchronize()

    b = func(a)

    ref_b = a.T.contiguous()

    assert_close_npu(b, ref_b, dtype, rtol=1e-2, atol=1e-2)


transpose_dtype_target_params = [
    pytest.param("int16", "ascendc", marks=pytest.mark.low_priority),
    pytest.param("int16", "pto", marks=pytest.mark.low_priority),
    pytest.param("uint16", "ascendc", marks=pytest.mark.low_priority),
    pytest.param("uint16", "pto", marks=pytest.mark.low_priority),
    ("float16", "ascendc"),
    ("float16", "pto"),
    pytest.param("int32", "ascendc", marks=pytest.mark.low_priority),
    pytest.param("int32", "pto", marks=pytest.mark.low_priority),
    pytest.param("uint32", "ascendc", marks=pytest.mark.low_priority),
    pytest.param("uint32", "pto", marks=pytest.mark.low_priority),
    ("float", "ascendc"),
    ("float", "pto"),
]


@pytest.mark.parametrize("dtype,target", transpose_dtype_target_params)
@pytest.mark.parametrize("shape", [(16, 16)])
def test_transpose(dtype, target, shape):
    M, N = shape
    run_test_transpose(M, N, 16, 16, dtype, target)


@pytest.mark.parametrize(
    "dtype",
    ["float16", "float", pytest.param("int16", marks=pytest.mark.low_priority), pytest.param("int32", marks=pytest.mark.low_priority)],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize(
    "shape",
    [
        (32, 32),
        (64, 64),
        (32, 16),
        pytest.param((16, 32), marks=pytest.mark.low_priority),
        pytest.param((64, 32), marks=pytest.mark.low_priority),
        pytest.param((32, 64), marks=pytest.mark.low_priority),
    ],
)
def test_transpose_tiled(dtype, target, shape):
    M, N = shape
    run_test_transpose(M, N, M, N, dtype, target)


@pytest.mark.parametrize("dtype", ["float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize(
    "shape",
    [(48, 48), (128, 128), pytest.param((16, 48), marks=pytest.mark.low_priority), pytest.param((48, 16), marks=pytest.mark.low_priority)],
)
def test_transpose_block_b16(dtype, target, shape):
    M, N = shape
    run_test_transpose(M, N, M, N, dtype, target)


@pytest.mark.parametrize(
    "dtype", ["float", pytest.param("uint32", marks=pytest.mark.low_priority), pytest.param("uint16", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [(16, 16), (32, 32)])
def test_transpose_block_b32(dtype, target, shape):
    M, N = shape
    run_test_transpose(M, N, M, N, dtype, target)


@pytest.mark.parametrize("dtype,target", [("int8", "ascendc"), ("bfloat16", "ascendc")])
@pytest.mark.parametrize("shape", [(32, 32)])
def test_transpose_fallback_dtype(dtype, target, shape):
    M, N = shape
    run_test_transpose(M, N, M, N, dtype, target)


@pytest.mark.parametrize("dtype", ["bfloat16"])
@pytest.mark.parametrize("target", ["ascendc"])
@pytest.mark.parametrize("shape", [(16, 16)])
def test_transpose_fallback_dtype_16x16(dtype, target, shape):
    M, N = shape
    run_test_transpose(M, N, M, N, dtype, target)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((20, 36), "float16"),
        ((17, 33), "float16"),
        ((24, 40), "float16"),
        ((16, 33), "float16"),
        ((33, 16), "float16"),
        ((16, 16), "int8"),
    ],
    ids=["20x36-f16", "17x33-f16", "24x40-f16", "16x33-f16", "33x16-f16", "16x16-i8"],
)
def test_transpose_non_aligned_shape_raises(shape, dtype):
    M, N = shape
    src = tir.decl_buffer((M, N), dtype)
    dst = tir.decl_buffer((N, M), dtype)
    with pytest.raises(ValueError, match="32-byte alignment"):
        T.tile.transpose(dst, src)


def wholereducemax(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, 2 * N // mask), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, 2 * block_N // mask), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.wholereducemax(b_ub, a_ub, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * 2 * block_N // mask])

    return main


def run_test_wholereducemax(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, target):
    func = wholereducemax(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    num_groups = M * N // mask
    ref_b = torch.zeros((1, 2 * num_groups)).to(torch.float16)
    a_flag = a.reshape(-1)
    for i in range(num_groups):
        start = i * mask
        end = start + mask
        group = a_flag[start:end]
        max_val = torch.max(group).item()
        max_idx_in_group = torch.argmax(group).item()
        result = torch.tensor([max_idx_in_group], dtype=torch.uint16).view(torch.float16).float().item()
        ref_b[0, 2 * i] = max_val
        ref_b[0, 2 * i + 1] = result
    ref_b = ref_b.reshape(M, 2 * N // mask)
    ref_b = ref_b.npu().to(dtype=torch.float16)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("target", ["ascendc"])
def test_wholereducemax(target):
    M = 2
    N = 512
    block_M = 2
    block_N = 128
    mask = 64
    repeatTimes = 2
    dstRepStride = 1
    srcBlkStride = 1
    srcRepStride = 4
    run_test_wholereducemax(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, target)


def wholereducemin(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, 2 * N // mask), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, 2 * block_N // mask), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.wholereducemin(b_ub, a_ub, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * 2 * block_N // mask])

    return main


def run_test_wholereducemin(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, target):
    func = wholereducemin(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    num_groups = M * N // mask
    ref_b = torch.zeros((1, 2 * num_groups)).to(torch.float16)
    a_flag = a.reshape(-1)
    for i in range(num_groups):
        start = i * mask
        end = start + mask
        group = a_flag[start:end]
        min_val = torch.min(group).item()
        min_idx_in_group = torch.argmin(group).item()
        result = torch.tensor([min_idx_in_group], dtype=torch.uint16).view(torch.float16).float().item()
        ref_b[0, 2 * i] = min_val
        ref_b[0, 2 * i + 1] = result
    ref_b = ref_b.reshape(M, 2 * N // mask)
    ref_b = ref_b.npu().to(dtype=torch.float16)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("target", ["ascendc"])
def test_wholereducemin(target):
    M = 2
    N = 512
    block_M = 2
    block_N = 128
    mask = 64
    repeatTimes = 2
    dstRepStride = 1
    srcBlkStride = 1
    srcRepStride = 4
    run_test_wholereducemin(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, target)


def wholereducesum(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M, N // mask), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM, block_N // mask), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
            T.tile.wholereducesum(b_ub, a_ub, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride)
            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N // mask])

    return main


def run_test_wholereducesum(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, target):
    func = wholereducesum(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    num_groups = M * N // mask
    ref_b = torch.zeros((1, num_groups))
    a_flag = a.reshape(-1)
    for i in range(num_groups):
        start = i * mask
        end = start + mask
        group = a_flag[start:end]
        sum_val = torch.sum(group).item()
        ref_b[0, i] = sum_val
    ref_b = ref_b.reshape(M, N // mask)
    ref_b = ref_b.npu().to(dtype=torch.float16)

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("target", ["ascendc"])
def test_wholereducesum(target):
    M = 2
    N = 512
    block_M = 2
    block_N = 128
    mask = 64
    repeatTimes = 2
    dstRepStride = 1
    srcBlkStride = 1
    srcRepStride = 4
    run_test_wholereducesum(M, N, block_M, block_N, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, target)


def generate_arithmetic_progression(N, block_size, dtype="int32"):
    num_blocks = N // block_size

    VEC_NUM = 2

    @T.prim_func
    def main(
        output: T.Tensor((N,), dtype),  # type: ignore
    ):
        with T.Kernel(num_blocks, is_npu=True) as (cid, vid):
            start_idx = cid * block_size + vid * block_size // VEC_NUM

            seq_ub = T.alloc_shared((block_size // VEC_NUM,), dtype)

            T.tile.arith_progression(seq_ub, start_idx, 1, block_size // VEC_NUM)

            T.copy(seq_ub, output[start_idx])

    return main


def run_test_generate_arithmetic_progression(N, block_size, target):
    func = generate_arithmetic_progression(N, block_size)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    output = torch.zeros(N, dtype=torch.int32).npu()

    torch.npu.synchronize()

    result = func(output)

    ref_result = torch.arange(0, N, dtype=torch.int32).npu()

    torch.testing.assert_close(result, ref_result, rtol=0, atol=0)


@pytest.mark.low_priority
@pytest.mark.parametrize("target", ["ascendc", "pto"])
@pytest.mark.parametrize("shape", [1024])
def test_generate_arithmetic_progression(target, shape):
    N = shape
    block_size = 64
    run_test_generate_arithmetic_progression(N, block_size, target)


def reduce_sum(M, N, block_M, block_N, dim, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), dtype)
            b_ub = T.alloc_ub((block_M // VEC_NUM), dtype)

            T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)

            T.reduce_sum(a_ub, b_ub, dim, [block_M // VEC_NUM, block_N])
            T.barrier_all()

            T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM])

    return main


def run_test_reduce_sum(M, N, block_M, block_N, dim, dtype, target):
    func = reduce_sum(M, N, block_M, block_N, dim, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()
    b = torch.zeros(M, dtype=torch.float32).npu()
    torch.npu.synchronize()

    b = func(a)

    if dim == -1:
        ref_b = torch.sum(a, dim=1)
    else:
        ref_b = torch.sum(a, dim=0)
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dim", [-1])
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_sum(dim, dtype, target):
    M, N = 1024, 64
    run_test_reduce_sum(M, N, 64, 64, dim, dtype, target)


def reduce_max(M, N, block_M, block_N, dim, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N), dtype)
            b_ub = T.alloc_ub((block_M), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)

            T.reduce_max(a_ub, b_ub, dim, [block_M, block_N])

            T.copy(b_ub, B[bx * block_M])

    return main


def run_test_reduce_max(M, N, block_M, block_N, dim, dtype, target):
    func = reduce_max(M, N, block_M, block_N, dim, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    if dim == -1:
        ref_b = torch.max(a, dim=1)[0]
    else:
        ref_b = torch.max(a, dim=0)[0]
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("dim", [-1])
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_max(dim, dtype, target):
    M, N = 1024, 64
    run_test_reduce_max(M, N, 64, 64, dim, dtype, target)


def reduce_min(M, N, block_M, block_N, dim, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((M), dtype),  # type: ignore
    ):
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N), dtype)
            b_ub = T.alloc_ub((block_M), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)

            T.reduce_min(a_ub, b_ub, dim, [block_M, block_N])

            T.copy(b_ub, B[bx * block_M])

    return main


def run_test_reduce_min(M, N, block_M, block_N, dim, dtype, target):
    func = reduce_min(M, N, block_M, block_N, dim, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32 if dtype == "float" else torch.float16).npu()

    torch.npu.synchronize()

    b = func(a)

    if dim == -1:
        ref_b = torch.min(a, dim=1)[0]
    else:
        ref_b = torch.min(a, dim=0)[0]
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.low_priority
@pytest.mark.parametrize("dim", [-1])
@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_min(dim, dtype, target):
    M, N = 1024, 64
    run_test_reduce_min(M, N, 64, 64, dim, dtype, target)


def reduce_runtime_semantics_kernel(M, N, op, dim, clear=True, init_value=0.0, dtype="float"):
    reduce_fn = _get_reduce_fn(op)
    output_size = M if dim == -1 else N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((output_size,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            a_ub = T.alloc_ub((M, N), dtype)
            b_ub = T.alloc_ub((output_size,), dtype)

            if vid == 0:
                T.copy(A, a_ub)
                if not clear:
                    T.tile.fill(b_ub, init_value)
                reduce_fn(a_ub, b_ub, dim=dim, clear=clear)
                T.copy(b_ub, B)

    return main


def reduce_runtime_semantics_explicit_tmp_kernel(
    M,
    N,
    op,
    dim,
    clear=True,
    init_value=0.0,
    dtype="float",
    tmp_dtype="uint8",
):
    reduce_fn = _get_reduce_fn(op)
    output_size = M if dim == -1 else N
    arena_elements = 32768 // tilelang.tvm.DataType(tmp_dtype).itemsize()
    region_start = 32 // tilelang.tvm.DataType(tmp_dtype).itemsize()

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        B: T.Tensor((output_size,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            a_ub = T.alloc_ub((M, N), dtype)
            b_ub = T.alloc_ub((output_size,), dtype)
            arena_ub = T.alloc_ub((arena_elements,), tmp_dtype)

            if vid == 0:
                T.copy(A, a_ub)
                if not clear:
                    T.tile.fill(b_ub, init_value)
                reduce_fn(
                    a_ub,
                    b_ub,
                    dim=dim,
                    clear=clear,
                    tmp=arena_ub[region_start:arena_elements],
                )
                T.copy(b_ub, B)

    return main


def reduce_runtime_reference(a, op, dim, clear=True, init_value=0.0):
    reduce_dim = 1 if dim == -1 else 0
    if op == "sum":
        reduced = torch.sum(a, dim=reduce_dim)
    elif op == "max":
        reduced = torch.max(a, dim=reduce_dim).values
    else:
        reduced = torch.min(a, dim=reduce_dim).values

    if clear:
        return reduced

    init = torch.full_like(reduced, init_value)
    if op == "sum":
        return reduced + init
    if op == "max":
        return torch.maximum(reduced, init)
    return torch.minimum(reduced, init)


def run_test_reduce_runtime_semantics(
    op,
    dim,
    target,
    clear=True,
    init_value=0.0,
    explicit_tmp=False,
    tmp_dtype="uint8",
):
    M, N = 64, 64
    kernel_builder = reduce_runtime_semantics_explicit_tmp_kernel if explicit_tmp else reduce_runtime_semantics_kernel
    builder_kwargs = {
        "clear": clear,
        "init_value": init_value,
        "dtype": "float",
    }
    if explicit_tmp:
        builder_kwargs["tmp_dtype"] = tmp_dtype
    func = kernel_builder(M, N, op, dim, **builder_kwargs)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.randn(M, N, dtype=torch.float32).npu()
    torch.npu.synchronize()
    b = func(a)

    ref_b = reduce_runtime_reference(a, op, dim, clear=clear, init_value=init_value)
    torch.npu.synchronize()
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "op", ["sum", pytest.param("max", marks=pytest.mark.low_priority), pytest.param("min", marks=pytest.mark.low_priority)]
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_dim0_runtime_smoke(op, target):
    run_test_reduce_runtime_semantics(op, dim=0, target=target, clear=True)


# float16 reduce_sum regression tests. AscendC lowers float16 sum through a
# float32 widening (Cast -> ReduceSum<float> -> Cast) because the historic
# WholeReduceSum<half> workaround is wrong for column reductions (issue #1683:
# its srcRepStride unit is a 32-byte block and cannot express the 2-byte step)
# and accumulates in f16 precision (issue #754).
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_sum_float16_runtime(dim, target):
    M, N = 64, 64
    func = tilelang.compile(
        reduce_runtime_semantics_kernel(M, N, "sum", dim, dtype="float16"),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )

    # Fixed seed: PTO reduces natively in half precision, and an unseeded
    # run can draw a near-zero row sum where the relative tolerance is
    # dominated by the f16 accumulation error.
    torch.manual_seed(0)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    b = func(a)
    torch.npu.synchronize()

    ref_b = torch.sum(a, dim=1 if dim == -1 else 0)
    # Both backends reduce through a float32 accumulator, so the result is
    # bit-accurate up to the final round to half.
    torch.testing.assert_close(b, ref_b, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dim", [0, -1])
def test_reduce_sum_float16_unaligned_cols_pto(dim):
    # The widened float32 views over the injected workspace must keep their
    # physical (32-byte aligned) column count separate from the valid one;
    # N=5 would otherwise emit a 20-byte row and fail the PTO tile
    # static_assert. AscendC is not covered here: its native float32 reduce
    # has the same unaligned-column limitation, so the widened half path
    # merely matches the platform behavior.
    M, N = 64, 5
    func = tilelang.compile(
        reduce_runtime_semantics_kernel(M, N, "sum", dim, dtype="float16"),
        out_idx=[-1],
        pass_configs=pass_configs,
        target="pto",
    )

    torch.manual_seed(0)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    b = func(a)
    torch.npu.synchronize()

    ref_b = torch.sum(a, dim=1 if dim == -1 else 0)
    torch.testing.assert_close(b, ref_b, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_sum_float16_slice_dst(target):
    # The final narrow cast must write the offset-carrying destination view,
    # not the backing-buffer start (PR #1724 review).
    @T.prim_func
    def main(A: T.Tensor((64, 64), "float16"), B: T.Tensor((128,), "float16")):  # type: ignore
        with T.Kernel(1, is_npu=True) as (_, vid):
            a_ub = T.alloc_ub((64, 64), "float16")
            b_ub = T.alloc_ub((128,), "float16")
            if vid == 0:
                T.copy(A, a_ub)
                T.reduce_sum(a_ub, b_ub[32:96], dim=-1)
                T.copy(b_ub, B)

    func = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.manual_seed(0)
    a = torch.randn(64, 64, dtype=torch.float16).npu()
    b = func(a)
    torch.npu.synchronize()

    ref_b = torch.sum(a, dim=1)
    torch.testing.assert_close(b[32:96], ref_b, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_sum_float16_two_reduces_shared_workspace(target):
    # Memory planning merges the workspaces of the two reduces, so every
    # widening view must stay uniquely named (PR #1724 review).
    @T.prim_func
    def main(
        A: T.Tensor((64, 64), "float16"),  # type: ignore
        B: T.Tensor((64,), "float16"),  # type: ignore
        C: T.Tensor((64,), "float16"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            a_ub = T.alloc_ub((64, 64), "float16")
            b_ub = T.alloc_ub((64,), "float16")
            c_ub = T.alloc_ub((64,), "float16")
            if vid == 0:
                T.copy(A, a_ub)
                T.reduce_sum(a_ub, b_ub, dim=-1)
                T.reduce_sum(a_ub, c_ub, dim=-1)
                T.copy(b_ub, B)
                T.copy(c_ub, C)

    func = tilelang.compile(main, out_idx=[1, 2], pass_configs=pass_configs, target=target)
    torch.manual_seed(0)
    a = torch.randn(64, 64, dtype=torch.float16).npu()
    b, c = func(a)
    torch.npu.synchronize()

    ref_b = torch.sum(a, dim=1)
    torch.testing.assert_close(b, ref_b, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(c, ref_b, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_sum_float16_clear_false(dim, target):
    # clear=False merges into the destination's current contents; the
    # widening must seed the float32 partial with the old value (AscendC)
    # and the merge must fence the pipe before reading the tmp output view
    # (PTO, PR #1724 review).
    M, N = 64, 64
    func = tilelang.compile(
        reduce_runtime_semantics_kernel(M, N, "sum", dim, dtype="float16", clear=False, init_value=1.25),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )

    torch.manual_seed(0)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    b = func(a)
    torch.npu.synchronize()

    ref_b = torch.sum(a.float(), dim=1 if dim == -1 else 0) + 1.25
    # The merge adds in half precision, so allow the final round to half.
    torch.testing.assert_close(b.float(), ref_b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("op", "init_value"),
    [
        pytest.param("sum", 1.25, id="sum"),
        pytest.param("max", -0.5, id="max", marks=pytest.mark.low_priority),
        pytest.param("min", 0.5, id="min", marks=pytest.mark.low_priority),
    ],
)
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_reduce_clear_false_runtime_merge(op, init_value, target):
    run_test_reduce_runtime_semantics(op, dim=-1, target=target, clear=False, init_value=init_value)


def test_reduce_explicit_typed_tmp_pto_clear_false_runtime():
    run_test_reduce_runtime_semantics(
        "sum",
        dim=-1,
        target="pto",
        clear=False,
        init_value=1.25,
        explicit_tmp=True,
        tmp_dtype="float32",
    )


def test_reduce_api_compat_positional_and_keyword(monkeypatch):
    for op in ["sum", "max", "min"]:
        captured = []

        def fake_reduce_with_clear(
            buffer,
            out,
            reduce_type,
            dim,
            clear,
            real_shape,
            tmp=None,
            captured=captured,
        ):
            captured.append((reduce_type, dim, clear, real_shape, tmp))
            return "ok"

        monkeypatch.setattr(reduce_ascend_lang, "_reduce_with_clear", fake_reduce_with_clear)

        reduce_fn = _get_reduce_fn(op)
        input_buffer = tir.decl_buffer((4, 8), "float32")
        output_buffer = tir.decl_buffer((4,), "float32")

        assert reduce_fn(input_buffer, output_buffer, dim=-1) == "ok"
        assert reduce_fn(input_buffer, output_buffer, dim=-1, clear=False) == "ok"
        assert reduce_fn(input_buffer, output_buffer, -1, False) == "ok"
        assert reduce_fn(input_buffer, output_buffer, dim=0, real_shape=[4, 8]) == "ok"
        assert reduce_fn(input_buffer, output_buffer, 0, [4, 8]) == "ok"
        assert reduce_fn(input_buffer, output_buffer, 0, [4, 8], False) == "ok"
        assert reduce_fn(input_buffer, output_buffer, 0, False, [4, 8]) == "ok"
        tmp_buffer = tir.decl_buffer((256,), "uint8", scope="shared.ub")
        assert reduce_fn(input_buffer, output_buffer, dim=-1, tmp=tmp_buffer) == "ok"

        expected_reduce_type = f"reduce_{op}"
        assert captured == [
            (expected_reduce_type, -1, True, None, None),
            (expected_reduce_type, -1, False, None, None),
            (expected_reduce_type, -1, False, None, None),
            (expected_reduce_type, 0, True, [4, 8], None),
            (expected_reduce_type, 0, True, [4, 8], None),
            (expected_reduce_type, 0, False, [4, 8], None),
            (expected_reduce_type, 0, False, [4, 8], None),
            (expected_reduce_type, -1, True, None, tmp_buffer),
        ]


@pytest.mark.parametrize("op", ["sum", "max", "min"])
@pytest.mark.parametrize(("dim", "expected_dim"), [(1, -1), (-2, 0)])
def test_reduce_axis_legalization(monkeypatch, op, dim, expected_dim):
    captured = []

    def fake_reduce_with_clear(buffer, out, reduce_type, dim, clear, real_shape, tmp=None):
        captured.append((reduce_type, dim, clear, real_shape, tmp))
        return "ok"

    monkeypatch.setattr(reduce_ascend_lang, "_reduce_with_clear", fake_reduce_with_clear)

    reduce_fn = _get_reduce_fn(op)
    input_buffer = tir.decl_buffer((4, 8), "float32")
    output_buffer = tir.decl_buffer((4,), "float32")

    assert reduce_fn(input_buffer, output_buffer, dim=dim) == "ok"
    assert captured == [(f"reduce_{op}", expected_dim, True, None, None)]


def broadcast_explicit_tmp_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((1, 64), "float32"),  # type: ignore
        B: T.Tensor((8, 64), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((1, 64), "float32")
            dst_ub = T.alloc_ub((8, 64), "float32")
            arena_ub = T.alloc_ub((256,), "float16")
            if vid == 0:
                T.copy(A, src_ub)
                T.tile.broadcast(dst_ub, src_ub, axis=0, tmp=arena_ub[16:256])
                T.copy(dst_ub, B)

    return main


def test_broadcast_explicit_tmp_runtime():
    kernel = tilelang.compile(
        broadcast_explicit_tmp_kernel(),
        out_idx=[-1],
        pass_configs=pass_configs,
        target="ascendc",
    )
    a = torch.randn(1, 64, dtype=torch.float32).npu()
    b = kernel(a)

    torch.npu.synchronize()
    torch.testing.assert_close(b, a.expand(8, 64), rtol=1e-2, atol=1e-2)


def sigmoid_round_implicit_workspace_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((64,), "float32"),  # type: ignore
        B: T.Tensor((64,), "float32"),  # type: ignore
        C: T.Tensor((64,), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((64,), "float32")
            round_src_ub = T.alloc_ub((64,), "float32")
            sigmoid_ub = T.alloc_ub((64,), "float32")
            round_ub = T.alloc_ub((64,), "float32")
            if vid == 0:
                T.copy(A, src_ub)
                T.copy(A, round_src_ub)
                T.tile.sigmoid(sigmoid_ub, src_ub)
                T.tile.round(round_ub, round_src_ub, 64)
                T.copy(sigmoid_ub, B)
                T.copy(round_ub, C)

    return main


def test_sigmoid_and_float_round_implicit_workspace_runtime():
    kernel = tilelang.compile(
        sigmoid_round_implicit_workspace_kernel(),
        out_idx=[-2, -1],
        pass_configs=pass_configs,
        target="ascendc",
    )
    a = (torch.randn(64, dtype=torch.float32) * 3).npu()
    sigmoid_out, round_out = kernel(a)

    torch.npu.synchronize()
    torch.testing.assert_close(sigmoid_out, torch.sigmoid(a), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(round_out, torch.round(a), rtol=0, atol=0)


_ROUND_INPUT_PATTERN = [
    -4.5,
    -3.5,
    -2.5,
    -1.5,
    -0.5,
    0.5,
    1.5,
    2.5,
    3.5,
    4.5,
    -3.4,
    -2.6,
    -1.1,
    0.0,
    1.1,
    2.6,
]


def tile_round_kernel(shape, dtype, count, explicit_tmp=False):
    infer_count = count is None

    @T.prim_func
    def main(
        A: T.Tensor(shape, dtype),  # type: ignore
        B: T.Tensor(shape, dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub(shape, dtype)
            dst_ub = T.alloc_ub(shape, dtype)
            if explicit_tmp:
                arena_ub = T.alloc_ub((256,), "uint8")
                if vid == 0:
                    T.copy(A, src_ub)
                    T.tile.fill(dst_ub, -99.0)
                    if infer_count:
                        T.tile.round(dst_ub, src_ub, tmp=arena_ub)
                    else:
                        T.tile.round(dst_ub, src_ub, count, tmp=arena_ub)
                    T.copy(dst_ub, B)
            else:
                if vid == 0:
                    T.copy(A, src_ub)
                    T.tile.fill(dst_ub, -99.0)
                    if infer_count:
                        T.tile.round(dst_ub, src_ub)
                    else:
                        T.tile.round(dst_ub, src_ub, count)
                    T.copy(dst_ub, B)

    return main


def run_test_tile_round(shape, dtype, target, count=None, explicit_tmp=False):
    numel = 1
    for extent in shape:
        numel *= extent
    expected_count = numel if count is None else count

    kernel = tilelang.compile(
        tile_round_kernel(shape, dtype, count, explicit_tmp),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )

    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    repeat = (numel + len(_ROUND_INPUT_PATTERN) - 1) // len(_ROUND_INPUT_PATTERN)
    input_host = torch.tensor(_ROUND_INPUT_PATTERN, dtype=torch_dtype).repeat(repeat)[:numel]
    input_host = input_host.reshape(shape)
    expected_host = torch.full_like(input_host, -99.0)
    expected_host.reshape(-1)[:expected_count] = torch.round(input_host.reshape(-1)[:expected_count])

    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected_host.npu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        ("float", "ascendc"),
        ("float16", "ascendc"),
        ("float", "pto"),
    ],
)
@pytest.mark.parametrize("shape", [(64,), (4, 16)])
def test_tile_round_ties_to_even(dtype, target, shape):
    run_test_tile_round(shape, dtype, target)


@pytest.mark.parametrize("dtype", ["float", "float16"])
@pytest.mark.parametrize("count", [17, 32])
def test_tile_round_ascendc_respects_partial_count(dtype, count):
    run_test_tile_round((64,), dtype, "ascendc", count=count)


def test_tile_round_float16_explicit_tmp_runtime():
    run_test_tile_round((64,), "float16", "ascendc", explicit_tmp=True)


def tile_round_inplace_kernel(dtype):
    @T.prim_func
    def main(
        A: T.Tensor((64,), dtype),  # type: ignore
        B: T.Tensor((64,), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            data_ub = T.alloc_ub((64,), dtype)
            if vid == 0:
                T.copy(A, data_ub)
                T.tile.round(data_ub, data_ub, 64)
                T.copy(data_ub, B)

    return main


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        ("float", "ascendc"),
        ("float16", "ascendc"),
        ("float", "pto"),
    ],
)
def test_tile_round_inplace(dtype, target):
    kernel = tilelang.compile(
        tile_round_inplace_kernel(dtype),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )
    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    input_host = torch.tensor(_ROUND_INPUT_PATTERN, dtype=torch_dtype).repeat(4)
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, torch.round(input_host).npu(), rtol=0, atol=0)


def _distinct_rows(rows, cols):
    base = torch.full((rows, cols), -19.0)
    for r in range(rows):
        base[r, :] = r * 100.0 + torch.arange(cols, dtype=torch.float32)
    return base


def test_tile_round_pto_fill_slice_copy_consistency():
    # PTO pads the (4, 12) UB rows to 64B. A sliced fill must address the
    # physical row 2 (128B) and the sliced copy-out must read the same
    # address instead of the logical 96B.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((1, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((4, 12), "float32")
            if vid == 0:
                T.copy(A, ub)
                T.tile.fill(ub[2, :], 7.0)
                T.copy(ub[2, :], B[0, :])

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    out = torch.full((1, 12), -5.0).npu()
    kernel(_distinct_rows(4, 12).npu(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((1, 12), 7.0), rtol=0, atol=0)


def test_tile_round_pto_fill_slice_full_copyout_consistency():
    # The sliced fill plus a whole-tile copy-out: the target row must hold
    # the fill value and every other row must keep its input.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((4, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((4, 12), "float32")
            if vid == 0:
                T.copy(A, ub)
                T.tile.fill(ub[2, :], 7.0)
                T.copy(ub, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    a = _distinct_rows(4, 12)
    out = torch.full((4, 12), -5.0).npu()
    kernel(a.npu(), out)
    torch.npu.synchronize()
    expected = a.clone()
    expected[2, :] = 7.0
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


_ROUND_HALF_ROW = torch.tensor(
    [-4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, -3.4, 2.6],
    dtype=torch.float32,
)


def _round_slice_combo_kernel_2a():
    # Slice GM->UB load into src row 2, round into dst row 2, whole copy-out.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((4, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((4, 12), "float32")
            dst_ub = T.alloc_ub((4, 12), "float32")
            if vid == 0:
                T.copy(A, src_ub)
                T.copy(A, dst_ub)
                T.copy(A[0, :], src_ub[2, :])
                T.tile.round(dst_ub[2, :], src_ub[2, :], 12)
                T.copy(dst_ub, B)

    return main


def _round_slice_combo_kernel_2b():
    # Whole GM->UB load, round src row 2 into dst row 2, slice copy-out.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((1, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((4, 12), "float32")
            dst_ub = T.alloc_ub((4, 12), "float32")
            if vid == 0:
                T.copy(A, src_ub)
                T.copy(A, dst_ub)
                T.tile.round(dst_ub[2, :], src_ub[2, :], 12)
                T.copy(dst_ub[2, :], B[0, :])

    return main


def _round_slice_combo_kernel_2c():
    # Slice GM->UB load, round, slice copy-out.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((1, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((4, 12), "float32")
            dst_ub = T.alloc_ub((4, 12), "float32")
            if vid == 0:
                T.copy(A, src_ub)
                T.copy(A, dst_ub)
                T.copy(A[0, :], src_ub[2, :])
                T.tile.round(dst_ub[2, :], src_ub[2, :], 12)
                T.copy(dst_ub[2, :], B[0, :])

    return main


@pytest.mark.parametrize(
    ("kernel_factory", "out_shape", "src_row"),
    [
        (_round_slice_combo_kernel_2a, (4, 12), 0),
        (_round_slice_combo_kernel_2b, (1, 12), 2),
        (_round_slice_combo_kernel_2c, (1, 12), 0),
    ],
)
def test_tile_round_pto_slice_copy_round_consistency(kernel_factory, out_shape, src_row):
    # Slice DMA and round must agree on the physical row addresses: the
    # load-side slice (2A), the store-side slice (2B) and both (2C) share
    # the same padded pitch translation. Every row carries distinguishable
    # half/non-half data so a dropped round or a misread source row fails.
    kernel = tilelang.compile(kernel_factory(), target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    a = _distinct_rows(4, 12)
    a[0, :] = _ROUND_HALF_ROW
    a[2, :] = -_ROUND_HALF_ROW
    out = torch.full(out_shape, -5.0).npu()
    kernel(a.npu(), out)
    torch.npu.synchronize()
    expected = torch.full(out_shape, -5.0)
    if out_shape == (4, 12):
        expected = a.clone()
        expected[2, :] = torch.round(a[src_row, :])
    else:
        expected[0, :] = torch.round(a[src_row, :])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_tile_round_pto_ub_to_ub_strided_copy_consistency():
    # A strided UB->UB copy of a padded (4, 12) tile must start at and step
    # by the physical pitch: fill row 2 (physical 128B), then copy the first
    # 8 elements into a contiguous (1, 8) tile.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((1, 8), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            U = T.alloc_ub((4, 12), "float32")
            V = T.alloc_ub((1, 8), "float32")
            if vid == 0:
                T.copy(A, U)
                T.tile.fill(U[2, :], 7.0)
                T.copy(U[2:3, 0:8], V)
                T.copy(V, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    out = torch.full((1, 8), -5.0).npu()
    kernel(_distinct_rows(4, 12).npu(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((1, 8), 7.0), rtol=0, atol=0)


def test_tile_round_pto_ub_to_ub_strided_copy_reverse():
    # The reverse direction: V -> U[2:3, 0:8] must land on the physical row
    # so the sliced copy-out reads the written values back.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((1, 8), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            U = T.alloc_ub((4, 12), "float32")
            V = T.alloc_ub((1, 8), "float32")
            if vid == 0:
                T.copy(A, U)
                T.tile.fill(V, 7.0)
                T.copy(V, U[2:3, 0:8])
                T.copy(U[2:3, 0:8], B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    out = torch.full((1, 8), -5.0).npu()
    kernel(_distinct_rows(4, 12).npu(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((1, 8), 7.0), rtol=0, atol=0)


def test_pto_round_count_rewrite_preserves_module_metadata():
    # The round-count materialization rewrites only the affected PrimFunc
    # through a module clone: custom module attrs, untouched functions and
    # the spans of the rebuilt calls must survive.
    import importlib

    lower_mod = importlib.import_module("tilelang.engine.lower")

    @T.prim_func
    def main(
        A: T.Tensor((4, 16), "float"),  # type: ignore
        B: T.Tensor((4, 16), "float"),  # type: ignore
    ):
        with T.Kernel(1, threads=2, is_npu=True) as _cid:
            src = T.alloc_ub((4, 16), "float")
            dst = T.alloc_ub((4, 16), "float")
            T.copy(A, src)
            for i in T.serial(1):
                T.tile.round(dst, src, 64 - i)
            T.copy(dst, B)

    @T.prim_func
    def untouched(
        A: T.Tensor((4,), "float32"),  # type: ignore
        B: T.Tensor((4,), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            ub = T.alloc_ub((4,), "float32")
            if vid == 0:
                T.copy(A, ub)
                T.copy(ub, B)

    mod = tilelang.tvm.IRModule({"main": main, "untouched": untouched})
    mod = mod.with_attr("tilelang.test.marker", tilelang.tvm.tir.StringImm("keep-me"))
    original_round_calls = []

    def visit(node):
        if isinstance(node, tir.Call) and node.op == tir.op.Op.get("tl.ascend_round"):
            original_round_calls.append(node)

    tir.stmt_functor.post_order_visit(mod["main"].body, visit)

    rewritten = lower_mod._validate_pto_round_count(mod, "pto")

    # 1. The custom module attr survives the clone.
    assert rewritten.attrs["tilelang.test.marker"].value == "keep-me"
    # 2. The untouched function keeps its identity.
    assert rewritten["untouched"].same_as(mod["untouched"])
    # 3. The round count is materialized to the literal extent.
    rewritten_round_calls = []
    tir.stmt_functor.post_order_visit(rewritten["main"].body, visit_for(rewritten_round_calls))
    assert len(rewritten_round_calls) == 1
    new_count = rewritten_round_calls[0].args[2]
    assert isinstance(new_count, tir.IntImm) and new_count.value == 64
    # 4. The rebuilt call keeps its original span.
    assert rewritten_round_calls[0].span == original_round_calls[0].span


def visit_for(acc):
    def visit(node):
        if isinstance(node, tir.Call) and node.op == tir.op.Op.get("tl.ascend_round"):
            acc.append(node)

    return visit


def test_tile_round_pto_threads2_loop_partial_count_is_rejected():
    # An extent-1 loop expression (32 - i) folds to a partial count and must
    # be rejected before the vid split instead of slipping past the
    # post-split comparison.
    @T.prim_func
    def main(
        A: T.Tensor((4, 16), "float"),  # type: ignore
        B: T.Tensor((4, 16), "float"),  # type: ignore
    ):
        with T.Kernel(1, threads=2, is_npu=True) as _cid:
            src = T.alloc_ub((4, 16), "float")
            dst = T.alloc_ub((4, 16), "float")
            T.copy(A, src)
            for i in T.serial(1):
                T.tile.round(dst, src, 32 - i)
            T.copy(dst, B)

    with pytest.raises(
        (tilelang.tvm.error.InternalError, ValueError),
        match="count == destination tile extent",
    ):
        tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target="pto")


def test_tile_round_pto_threads2_loop_full_count_runtime():
    # An extent-1 loop expression (64 - i) is provably the full extent; the
    # validator materializes the literal so the vid split and the codegen
    # see a static count, and both AIVs round their half correctly.
    @T.prim_func
    def main(
        A: T.Tensor((4, 16), "float"),  # type: ignore
        B: T.Tensor((4, 16), "float"),  # type: ignore
    ):
        with T.Kernel(1, threads=2, is_npu=True) as _cid:
            src = T.alloc_ub((4, 16), "float")
            dst = T.alloc_ub((4, 16), "float")
            T.copy(A, src)
            for i in T.serial(1):
                T.tile.round(dst, src, 64 - i)
            T.copy(dst, B)

    kernel = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target="pto")
    base = torch.tensor(_ROUND_INPUT_PATTERN, dtype=torch.float32)
    input_host = torch.stack([base, 2.0 * base, 4.0 * base, 8.0 * base])
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, torch.round(input_host).npu(), rtol=0, atol=0)


def test_tile_round_pto_ub_to_ub_strided_multirow_forward():
    # Two-row strided copy from a padded (4, 12) tile: the physical row
    # pitch (16) must advance every row, otherwise the sub-32B-aligned
    # starts trap the device or read the wrong rows.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((2, 8), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            U = T.alloc_ub((4, 12), "float32")
            V = T.alloc_ub((2, 8), "float32")
            if vid == 0:
                T.copy(A, U)
                T.tile.fill(U[2, :], 5.0)
                T.tile.fill(U[3, :], 7.0)
                T.copy(U[2:4, 0:8], V)
                T.copy(V, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    out = torch.full((2, 8), -5.0).npu()
    kernel(_distinct_rows(4, 12).npu(), out)
    torch.npu.synchronize()
    expected = torch.full((2, 8), 0.0)
    expected[0, :] = 5.0
    expected[1, :] = 7.0
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_tile_round_pto_ub_to_ub_strided_multirow_reverse():
    # The reverse direction: a (2, 8) tile copied into U[2:4, 0:8] must land
    # on the physical rows 2 and 3 and keep the sentinel rows intact.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((4, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            U = T.alloc_ub((4, 12), "float32")
            V = T.alloc_ub((2, 8), "float32")
            if vid == 0:
                T.copy(A, U)
                T.tile.fill(V[0, :], 5.0)
                T.tile.fill(V[1, :], 7.0)
                T.copy(V, U[2:4, 0:8])
                T.copy(U, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    a = _distinct_rows(4, 12)
    out = torch.full((4, 12), -5.0).npu()
    kernel(a.npu(), out)
    torch.npu.synchronize()
    expected = a.clone()
    expected[2, 0:8] = 5.0
    expected[3, 0:8] = 7.0
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def _explicit_stride_rows(rows, cols):
    base = torch.full((rows, cols), -19.0)
    for r in range(rows):
        row = torch.tensor(
            [(-1) ** (c % 3) * (0.5 * (c % 5) + 0.25) for c in range(cols)],
            dtype=torch.float32,
        )
        base[r, :] = row * (r + 1) + r
    return base


def test_tile_round_pto_explicit_stride_slice_runtime():
    # An explicit-stride buffer carries the physical pitch in its offsets;
    # the slice offset must not be re-translated through the logical width.
    @T.prim_func
    def main(
        A: T.Tensor((2, 5), "float32"),  # type: ignore
        B: T.Tensor((2, 5), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src = T.alloc_buffer((2, 5), dtype="float32", strides=(8, 1), scope="shared.ub")
            dst = T.alloc_buffer((2, 5), dtype="float32", strides=(8, 1), scope="shared.ub")
            if vid == 0:
                T.copy(A, src)
                T.copy(A, dst)
                T.tile.round(dst[1:2, :], src[1:2, :], 5)
                T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    a = _explicit_stride_rows(2, 5)
    out = torch.full((2, 5), -99.0).npu()
    kernel(a.npu(), out)
    torch.npu.synchronize()
    expected = a.clone()
    expected[1, :] = torch.round(a[1, :])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("src_stride", [False, True])
@pytest.mark.parametrize("dst_stride", [False, True])
def test_tile_round_pto_explicit_stride_mixed_layouts(src_stride, dst_stride):
    # Each operand independently uses its own pitch: the explicit-stride
    # offset stays physical while the compact offset is translated.
    @T.prim_func
    def main(
        A: T.Tensor((2, 5), "float32"),  # type: ignore
        B: T.Tensor((2, 5), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src = T.alloc_buffer(
                (2, 5),
                dtype="float32",
                strides=(8, 1) if src_stride else None,
                scope="shared.ub",
            )
            dst = T.alloc_buffer(
                (2, 5),
                dtype="float32",
                strides=(8, 1) if dst_stride else None,
                scope="shared.ub",
            )
            if vid == 0:
                T.copy(A, src)
                T.copy(A, dst)
                T.tile.round(dst[1:2, :], src[1:2, :], 5)
                T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    a = _explicit_stride_rows(2, 5)
    out = torch.full((2, 5), -99.0).npu()
    kernel(a.npu(), out)
    torch.npu.synchronize()
    expected = a.clone()
    expected[1, :] = torch.round(a[1, :])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_tile_round_pto_explicit_stride_wider_than_physical():
    # An explicit stride wider than the padded col on an otherwise aligned
    # shape (4, 8) float32 with strides (16, 1): col == valid_col, but the
    # offsets still use the 16-element coordinate pitch and must map onto
    # the 8-element physical rows.
    @T.prim_func
    def main(
        A: T.Tensor((4, 8), "float32"),  # type: ignore
        B: T.Tensor((4, 8), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src = T.alloc_buffer((4, 8), dtype="float32", strides=(16, 1), scope="shared.ub")
            dst = T.alloc_buffer((4, 8), dtype="float32", strides=(16, 1), scope="shared.ub")
            if vid == 0:
                T.copy(A, src)
                T.copy(A, dst)
                T.tile.round(dst[1:2, :], src[1:2, :], 8)
                T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    a = _explicit_stride_rows(4, 8)
    out = torch.full((4, 8), -99.0).npu()
    kernel(a.npu(), out)
    torch.npu.synchronize()
    expected = a.clone()
    expected[1, :] = torch.round(a[1, :])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("explicit", [True, False])
def test_tile_round_pto_same_offset_different_pitch(explicit):
    # Offset 40 means row 5 of a (9, 5) explicit-stride buffer (physical
    # pitch 8, stays 40) or row 8 of a compact buffer (logical pitch 5,
    # translated to 64); the two must not be conflated.
    row = 5 if explicit else 8

    @T.prim_func
    def main(
        A: T.Tensor((9, 5), "float32"),  # type: ignore
        B: T.Tensor((9, 5), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src = T.alloc_buffer(
                (9, 5),
                dtype="float32",
                strides=(8, 1) if explicit else None,
                scope="shared.ub",
            )
            dst = T.alloc_buffer(
                (9, 5),
                dtype="float32",
                strides=(8, 1) if explicit else None,
                scope="shared.ub",
            )
            if vid == 0:
                T.copy(A, src)
                T.copy(A, dst)
                T.tile.round(dst[row : row + 1, :], src[row : row + 1, :], 5)
                T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    a = _explicit_stride_rows(9, 5)
    out = torch.full((9, 5), -99.0).npu()
    kernel(a.npu(), out)
    torch.npu.synchronize()
    expected = a.clone()
    expected[row, :] = torch.round(a[row, :])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_tile_round_pto_threads2_let_partial_count_is_rejected():
    # A LetStmt-bound count (n: int32 = 32) must not dodge the pre-vid check
    # by staying a Var and folding only after the vid split.
    @T.prim_func
    def main(
        A: T.Tensor((4, 16), "float"),  # type: ignore
        B: T.Tensor((4, 16), "float"),  # type: ignore
    ):
        with T.Kernel(1, threads=2, is_npu=True) as _cid:
            src = T.alloc_ub((4, 16), "float")
            dst = T.alloc_ub((4, 16), "float")
            T.copy(A, src)
            n: T.int32 = 32
            T.tile.round(dst, src, n)
            T.copy(dst, B)

    with pytest.raises(
        (tilelang.tvm.error.InternalError, ValueError),
        match="count == destination tile extent",
    ):
        tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target="pto")


def test_tile_round_pto_threads2_let_full_count_runtime():
    # A LetStmt-bound full count remains legal and splits into the per-AIV
    # local count.
    @T.prim_func
    def main(
        A: T.Tensor((4, 16), "float"),  # type: ignore
        B: T.Tensor((4, 16), "float"),  # type: ignore
    ):
        with T.Kernel(1, threads=2, is_npu=True) as _cid:
            src = T.alloc_ub((4, 16), "float")
            dst = T.alloc_ub((4, 16), "float")
            T.copy(A, src)
            n: T.int32 = 64
            T.tile.round(dst, src, n)
            T.copy(dst, B)

    kernel = tilelang.compile(main, out_idx=[-1], pass_configs=pass_configs, target="pto")
    base = torch.tensor(_ROUND_INPUT_PATTERN, dtype=torch.float32)
    input_host = torch.stack([base, 2.0 * base, 4.0 * base, 8.0 * base])
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, torch.round(input_host).npu(), rtol=0, atol=0)


def test_tile_round_pto_count_beyond_extent_is_rejected_at_frontend(capfd):
    # The frontend validates count <= accessible extent before any vid
    # splitting; a too-large count must fail there, not slip through the
    # divided count check. The frontend raises during the prim-func trace,
    # which the parser surfaces as a tvm DiagnosticError while the message
    # is rendered to stderr.
    with pytest.raises(RuntimeError):
        tilelang.compile(
            tile_round_kernel((64,), "float", 65),
            out_idx=[-1],
            pass_configs=pass_configs,
            target="pto",
        )
    assert "must not exceed" in capfd.readouterr().err


def test_tile_round_pto_buffer_region_full_count_runtime():
    # A buffer-region round with an explicit full-region count is legal: the
    # pre-vid check compares the count against the selected region extent.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((4, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((4, 12), "float32")
            dst_ub = T.alloc_ub((4, 12), "float32")
            if vid == 0:
                T.copy(A, src_ub)
                T.copy(B, dst_ub)
                T.tile.round(dst_ub[2, :], src_ub[1, :], 12)
                T.copy(dst_ub, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    input_host = torch.full((4, 12), -19.0)
    half_row = torch.tensor(
        [-4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 0.0, -3.4],
        dtype=torch.float32,
    )
    input_host[1, :] = half_row
    input_host[2, :] = -20.0
    output = torch.full((4, 12), -99.0, device="npu")
    kernel(input_host.npu(), output)
    torch.npu.synchronize()
    expected = torch.full((4, 12), -99.0)
    expected[2, :] = torch.round(half_row)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def test_tile_round_pto_float16_is_rejected_at_compile_time():
    # A same-dtype float16 TCVT has no verified lowering on the PTO backend;
    # it used to compile and silently produce garbage.
    with pytest.raises(tilelang.tvm.error.InternalError, match="PTO round only supports float32"):
        tilelang.compile(
            tile_round_kernel((64,), "float16", None),
            out_idx=[-1],
            pass_configs=pass_configs,
            target="pto",
        )


@pytest.mark.parametrize("count", [17, 32])
def test_tile_round_partial_count_pto_is_rejected_at_compile_time(count):
    # PTO lowers round through a single full-tile TCVT with no scalar count
    # operand; a partial count used to be silently dropped.
    # The pre-vid logical check raises a ValueError from the Python lower
    # path; the C++ codegen ICHECK keeps the InternalError backstop.
    with pytest.raises((tilelang.tvm.error.InternalError, ValueError), match="count == destination tile extent"):
        tilelang.compile(
            tile_round_kernel((64,), "float", count),
            out_idx=[-1],
            pass_configs=pass_configs,
            target="pto",
        )


def tile_round_threads2_kernel(count):
    infer_count = count is None

    @T.prim_func
    def main(
        A: T.Tensor((4, 16), "float"),  # type: ignore
        B: T.Tensor((4, 16), "float"),  # type: ignore
    ):
        with T.Kernel(1, threads=2, is_npu=True) as _cid:
            src_ub = T.alloc_ub((4, 16), "float")
            dst_ub = T.alloc_ub((4, 16), "float")
            T.copy(A, src_ub)
            if infer_count:
                T.tile.round(dst_ub, src_ub)
            else:
                T.tile.round(dst_ub, src_ub, count)
            T.copy(dst_ub, B)

    return main


@pytest.mark.parametrize("count", [None, 64])
def test_tile_round_pto_threads2_full_count_runtime(count):
    # A full-tile round under threads=2 splits the count into the per-AIV
    # local count; comparing the logical count against the split extent used
    # to reject the valid kernel at compile time. Rows carry distinguishable
    # inputs so a mis-split that reads the same data twice cannot pass.
    kernel = tilelang.compile(
        tile_round_threads2_kernel(count),
        out_idx=[-1],
        pass_configs=pass_configs,
        target="pto",
    )
    base = torch.tensor(_ROUND_INPUT_PATTERN, dtype=torch.float32)
    input_host = torch.stack([base, 2.0 * base, 4.0 * base, 8.0 * base])
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, torch.round(input_host).npu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "count_expr",
    [
        # Unevaluated constant-foldable expressions must not dodge the
        # pre-vid logical count check by failing the IntImm isinstance test
        # and folding only after the vid split.
        tir.Add(tir.IntImm("int32", 16), tir.IntImm("int32", 16)),
        tir.Mul(tir.IntImm("int32", 2), tir.IntImm("int32", 16)),
    ],
)
def test_tile_round_pto_threads2_foldable_partial_count_is_rejected(count_expr):
    with pytest.raises((tilelang.tvm.error.InternalError, ValueError), match="count == destination tile extent"):
        tilelang.compile(
            tile_round_threads2_kernel(count_expr),
            out_idx=[-1],
            pass_configs=pass_configs,
            target="pto",
        )


def test_tile_round_pto_threads2_foldable_full_count_runtime():
    # An unevaluated expression that folds to the full logical extent must
    # remain legal and split to the per-AIV local count.
    kernel = tilelang.compile(
        tile_round_threads2_kernel(tir.Add(tir.IntImm("int32", 32), tir.IntImm("int32", 32))),
        out_idx=[-1],
        pass_configs=pass_configs,
        target="pto",
    )
    base = torch.tensor(_ROUND_INPUT_PATTERN, dtype=torch.float32)
    input_host = torch.stack([base, 2.0 * base, 4.0 * base, 8.0 * base])
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, torch.round(input_host).npu(), rtol=0, atol=0)


@pytest.mark.parametrize("count", [17, 32])
def test_tile_round_pto_threads2_partial_count_is_rejected_at_compile_time(count):
    # A partial count must stay rejected under threads=2: the divided count
    # no longer equals the per-AIV destination extent. A count that happens
    # to equal the split extent (32 of 64) used to pass the check silently.
    with pytest.raises((tilelang.tvm.error.InternalError, ValueError), match="count == destination tile extent"):
        tilelang.compile(
            tile_round_threads2_kernel(count),
            out_idx=[-1],
            pass_configs=pass_configs,
            target="pto",
        )


def test_tile_round_pto_slice_non_aligned_row_width():
    # PTO pads UB rows to 32 bytes: the (4, 12) float32 tile has a physical
    # row pitch of 16. Buffer-region offsets arrive in logical coordinates
    # (row * 12 + col) and must be remapped to the physical pitch before
    # TASSIGN addresses are emitted, or the slice lands mid-row.
    @T.prim_func
    def main(
        A: T.Tensor((4, 12), "float32"),  # type: ignore
        B: T.Tensor((4, 12), "float32"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((4, 12), "float32")
            dst_ub = T.alloc_ub((4, 12), "float32")
            if vid == 0:
                T.copy(A, src_ub)
                T.copy(B, dst_ub)
                T.tile.round(dst_ub[2, :], src_ub[1, :])
                T.copy(dst_ub, B)

    kernel = tilelang.compile(main, target="pto", pass_configs=pass_configs)
    assert kernel.adapter.result_idx == [], kernel.adapter.result_idx
    input_host = torch.full((4, 12), -19.0)
    half_row = torch.tensor(
        [-4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 0.0, -3.4],
        dtype=torch.float32,
    )
    input_host[1, :] = half_row
    input_host[2, :] = -20.0
    output = torch.full((4, 12), -99.0, device="npu")
    kernel(input_host.npu(), output)
    torch.npu.synchronize()
    expected = torch.full((4, 12), -99.0)
    expected[2, :] = torch.round(half_row)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def tile_round_slice_kernel(dtype):
    @T.prim_func
    def main(
        A: T.Tensor((2, 64), dtype),  # type: ignore
        B: T.Tensor((2, 64), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src_ub = T.alloc_ub((2, 64), dtype)
            dst_ub = T.alloc_ub((2, 64), dtype)
            if vid == 0:
                T.copy(A, src_ub)
                T.tile.fill(dst_ub, -99.0)
                T.tile.round(dst_ub[1, :], src_ub[0, :])
                T.copy(dst_ub, B)

    return main


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        ("float", "ascendc"),
        ("float16", "ascendc"),
        ("float", "pto"),
    ],
)
def test_tile_round_buffer_region(dtype, target):
    kernel = tilelang.compile(
        tile_round_slice_kernel(dtype),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )
    torch_dtype = torch.float32 if dtype == "float" else torch.float16
    input_host = torch.tensor(_ROUND_INPUT_PATTERN, dtype=torch_dtype).repeat(8).reshape(2, 64)
    expected_host = torch.full_like(input_host, -99.0)
    expected_host[1, :] = torch.round(input_host[0, :])
    output = kernel(input_host.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected_host.npu(), rtol=0, atol=0)


@pytest.mark.parametrize("op", ["sum", "max", "min"])
@pytest.mark.parametrize("axis", [2, -3], ids=lambda axis: f"axis{axis}")
def test_reduce_invalid_axis_raises_value_error(op, axis):
    reduce_fn = _get_reduce_fn(op)
    input_buffer = tir.decl_buffer((4, 8), "float32")
    output_buffer = tir.decl_buffer((8,), "float32")
    with pytest.raises(ValueError):
        reduce_fn(input_buffer, output_buffer, dim=axis)


@pytest.mark.parametrize(
    ("input_shape", "real_shape", "dim", "out_shape"),
    [
        pytest.param((4, 8), (4, 4), -1, (8,), id="row-slice-flat-physical-layout"),
        pytest.param((4, 8), (4, 4), -1, (1, 8), id="row-slice-keepdim-physical-layout"),
        pytest.param((5, 8), (3, 4), 0, (1, 8), id="col-slice-keepdim-physical-layout"),
    ],
)
def test_reduce_slice_buffer_physical_output_shape_is_accepted(input_shape, real_shape, dim, out_shape):
    input_buffer = tir.decl_buffer(input_shape, "float32")
    output_buffer = tir.decl_buffer(out_shape, "float32")
    result = T.reduce_sum(input_buffer, output_buffer, dim=dim, real_shape=list(real_shape))
    assert isinstance(result, tir.Call)
    assert result.op.same_as(tir.op.Op.get("tl.ascend_reduce"))


def brcb_experiment_kernel(M, dtype="float"):
    elems_per_block = 8 if dtype == "float" else 16
    repeat_times = M // 8

    @T.prim_func
    def main(
        A: T.Tensor((M,), dtype),  # type: ignore
        C: T.Tensor((M, elems_per_block), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((M,), dtype)
            c_ub = T.alloc_ub((M, elems_per_block), dtype)

            T.copy(A, a_ub)
            T.tile.brcb_experiment(c_ub, a_ub, repeat_times, 1, 8)
            T.copy(c_ub, C)

    return main


def generate_golden_brcb(src, repeat_times, dtype):
    elems_per_block = 32 // src.element_size()
    total_dst = repeat_times * 8 * elems_per_block
    result = torch.zeros(total_dst, dtype=src.dtype)
    for rep in range(repeat_times):
        for blk in range(8):
            src_idx = rep * 8 + blk
            dst_base = (rep * 8 + blk) * elems_per_block
            for j in range(elems_per_block):
                result[dst_base + j] = src[src_idx]
    return result


@pytest.mark.parametrize("dtype", ["float16", "float"])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_brcb_experiment(dtype, target):
    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    elems_per_block = 32 // torch.tensor([], dtype=torch_dtype).element_size()
    M = 64
    repeat_times = M // 8

    func = brcb_experiment_kernel(M, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    a = torch.arange(1, M + 1, dtype=torch_dtype).npu()
    torch.npu.synchronize()

    c = func(a)
    torch.npu.synchronize()
    ref_c = generate_golden_brcb(a.cpu(), repeat_times, torch_dtype).reshape(M, elems_per_block).npu()

    torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)


def _row_expand_binop_experiment_kernel(M, N, op_name, dtype="float16"):
    block_M = 16
    VEC_NUM = 2
    elems_per_block = 16 if dtype == "float16" else 8

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((M,), dtype),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(M // block_M, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((block_M // VEC_NUM, N), dtype)
            s_ub = T.alloc_ub((block_M // VEC_NUM,), dtype)
            tmp_ub = T.alloc_ub((block_M // VEC_NUM, elems_per_block), dtype)
            c_ub = T.alloc_ub((block_M // VEC_NUM, N), dtype)

            T.copy(A[cid * block_M + vid * block_M // VEC_NUM, 0], a_ub)
            T.copy(S[cid * block_M + vid * block_M // VEC_NUM], s_ub)
            getattr(T.tile, op_name)(c_ub, a_ub, s_ub, tmp_ub)
            T.copy(c_ub, C[cid * block_M + vid * block_M // VEC_NUM, 0])

    return main


def row_expand_mul_experiment_kernel(M, N, dtype="float16"):
    return _row_expand_binop_experiment_kernel(M, N, "row_expand_mul_experiment", dtype)


def row_expand_sub_experiment_kernel(M, N, dtype="float16"):
    return _row_expand_binop_experiment_kernel(M, N, "row_expand_sub_experiment", dtype)


def row_expand_div_experiment_kernel(M, N, dtype="float16"):
    return _row_expand_binop_experiment_kernel(M, N, "row_expand_div_experiment", dtype)


def row_expand_mul_multistage_region_kernel():
    stages = 2
    rows_per_stage = 8
    cols = 64
    lanes = 8

    @T.prim_func
    def main(
        A: T.Tensor((stages, rows_per_stage, cols), "float"),  # type: ignore
        Packed: T.Tensor((stages, rows_per_stage, lanes), "float"),  # type: ignore
        C: T.Tensor((stages, rows_per_stage, cols), "float"),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True):
            a_ring = T.alloc_ub((stages + 1, rows_per_stage, cols), "float")
            packed_ring = T.alloc_ub((stages + 1, rows_per_stage, lanes), "float")
            c_ring = T.alloc_ub((stages + 1, rows_per_stage, cols), "float")

            for stage in T.serial(stages):
                T.copy(A[stage, :, :], a_ring[stage + 1, :, :])
                T.copy(Packed[stage, :, :], packed_ring[stage + 1, :, :])
            T.tile.row_expand_mul_experiment(
                c_ring[1:3, :, :],
                a_ring[1:3, :, :],
                packed_ring[1:3, :, :],
            )
            for stage in T.serial(stages):
                T.copy(c_ring[stage + 1, :, :], C[stage, :, :])

    return main


def test_row_expand_experiment_folds_and_validates_regions():
    op = T.tile.row_expand_mul_experiment
    stage = tir.Var("stage", "int32")
    dst_ring = tir.decl_buffer((3, 8, 64), "float32", scope="shared.ub")
    src_ring = tir.decl_buffer((3, 8, 64), "float32", scope="shared.ub")
    packed_ring = tir.decl_buffer((3, 8, 8), "float32", scope="shared.ub")

    singleton = op(dst_ring[stage, :, :], src_ring[stage, :, :], packed_ring[stage, :, :])
    multistage = op(dst_ring[1:3, :, :], src_ring[1:3, :, :], packed_ring[1:3, :, :])
    whole_buffer = op(dst_ring, src_ring, packed_ring)

    assert int(singleton.args[1].args[3]) == 8 * 64
    assert int(singleton.args[3].args[3]) == 8 * 8
    assert int(multistage.args[1].args[3]) == 2 * 8 * 64
    assert int(multistage.args[3].args[3]) == 2 * 8 * 8
    assert int(whole_buffer.args[1].args[3]) == 3 * 8 * 64
    assert int(whole_buffer.args[3].args[3]) == 3 * 8 * 8

    chunk = tir.Var("chunk", "int32")
    wide_dst = tir.decl_buffer((8, 128), "float32", scope="shared.ub")
    wide_src = tir.decl_buffer((8, 128), "float32", scope="shared.ub")
    symbolic_window = op(
        wide_dst[:, chunk * 64 : (chunk + 1) * 64],
        wide_src[:, chunk * 64 : (chunk + 1) * 64],
        tir.decl_buffer((8, 8), "float32", scope="shared.ub"),
    )
    assert int(symbolic_window.args[1].args[3]) == 8 * 64

    dst = tir.decl_buffer((64, 64), "float32", scope="shared.ub")
    src = tir.decl_buffer((64, 64), "float32", scope="shared.ub")
    extra_rows = tir.decl_buffer((2, 64, 8), "float32", scope="shared.ub")
    mismatch = r"src1 scalar count must match dst rows: src1=128, dst\[0\]=64"
    with pytest.raises(ValueError, match=mismatch):
        op(dst, src, extra_rows)

    packed_ring = tir.decl_buffer((2, 128, 8), "float32", scope="shared.ub")
    with pytest.raises(ValueError, match="must be contiguous when flattened"):
        op(dst, src, packed_ring[0:2, 0:64, :])

    scalar = tir.decl_buffer((64,), "float32", scope="shared.ub")
    with pytest.raises(ValueError, match="packed src1 shape"):
        op(dst, src, scalar)
    with pytest.raises(ValueError, match="packed src1 shape"):
        op(dst, src, scalar[:])

    dst_fp16 = tir.decl_buffer((16, 128), "float16", scope="shared.ub")
    src_fp16 = tir.decl_buffer((16, 128), "float16", scope="shared.ub")
    scalar_ring = tir.decl_buffer((3, 8, 1), "float16", scope="shared.ub")
    tmp_fp16 = tir.decl_buffer((16, 16), "float16", scope="shared.ub")
    with pytest.raises(ValueError, match="32-byte-aligned access offset"):
        op(dst_fp16, src_fp16, scalar_ring[1:3, :, :], tmp_fp16)


@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_row_expand_mul_experiment_multistage_region(target):
    func = tilelang.compile(
        row_expand_mul_multistage_region_kernel(),
        out_idx=[-1],
        pass_configs=pass_configs,
        target=target,
    )

    a = torch.arange(1, 2 * 8 * 64 + 1, dtype=torch.float32).reshape(2, 8, 64) / 64
    scalars = torch.arange(1, 2 * 8 + 1, dtype=torch.float32).reshape(2, 8) / 4
    packed_scalars = scalars.unsqueeze(-1).expand(2, 8, 8).contiguous()

    c = func(a.npu(), packed_scalars.npu())
    torch.npu.synchronize()
    ref_c = a * scalars.unsqueeze(-1)

    torch.testing.assert_close(c.cpu(), ref_c, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype,shape", [("float16", (16, 128)), ("float", (16, 64))])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_row_expand_mul_experiment(dtype, target, shape):
    M, N = shape
    func = row_expand_mul_experiment_kernel(M, N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    s = torch.randn(M, dtype=torch_dtype).npu()
    torch.npu.synchronize()

    c = func(a, s)
    torch.npu.synchronize()
    ref_c = a * s.unsqueeze(1).expand(M, N)

    torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype,shape", [("float16", (16, 128)), ("float", (16, 64))])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_row_expand_sub_experiment(dtype, target, shape):
    M, N = shape
    func = row_expand_sub_experiment_kernel(M, N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    s = torch.randn(M, dtype=torch_dtype).npu()
    torch.npu.synchronize()

    c = func(a, s)
    torch.npu.synchronize()
    ref_c = a - s.unsqueeze(1).expand(M, N)

    torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype,shape", [("float16", (16, 128)), ("float", (16, 64))])
@pytest.mark.parametrize("target", ["ascendc", "pto"])
def test_row_expand_div_experiment(dtype, target, shape):
    M, N = shape
    func = row_expand_div_experiment_kernel(M, N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    s = torch.randn(M, dtype=torch_dtype).npu()
    s = torch.clamp(s, min=0.1)
    torch.npu.synchronize()

    c = func(a, s)
    torch.npu.synchronize()
    ref_c = a / s.unsqueeze(1).expand(M, N)

    torch.testing.assert_close(c.cpu(), ref_c.cpu(), rtol=1e-2, atol=1e-2)


def exp_experiment_kernel(M, N, col, dtype="float"):
    # exp_experiment exps a 64-col (fp32) / 128-col (fp16) chunk of every row per
    # call, striding the buffer's physical column count between rows; callers loop
    # chunks over the valid window. `col` picks how many chunks fire (1 / 2 / 4).
    chunk = 64 if dtype == "float" else 128

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((M, N), dtype)
            T.copy(A, a_ub)
            # Strided masked exp over [0:col] in place; the [col:N] tail is untouched.
            for k in range(col // chunk):
                sc = k * chunk
                T.tile.exp_experiment(a_ub[:, sc : sc + chunk], a_ub[:, sc : sc + chunk])
            T.copy(a_ub, C)

    return main


@pytest.mark.parametrize(
    "dtype,col",
    [("float", 64), ("float", 128), ("float", 256), ("float16", 128), ("float16", 256)],
)
def test_exp_experiment(dtype, col):
    # exp_experiment is ascendc-only (no PTO counterpart). It exps only the first
    # `col` columns of a 512-wide N-strided buffer, in place, leaving [col:N] as-is
    # -- what an online-softmax narrow window needs without compacting to a tile.
    M, N = 16, 512
    func = exp_experiment_kernel(M, N, col, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target="ascendc")

    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    torch.npu.synchronize()

    c = func(a)
    torch.npu.synchronize()

    ref = a.clone()
    ref[:, :col] = torch.exp(a[:, :col])  # only the window is exp'd; tail unchanged

    torch.testing.assert_close(c.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)


# ===========================================================================
# T.tile.max / T.tile.min edge & constraint tests
#
# Ported from the former testing/python/base binary-op framework, rewritten in
# the same self-contained style as the rest of this file: plain kernel
# factories plus parametrized test functions (no shared spec/base classes).
#
# Pruning notes:
# - tensor-op-tensor / tensor-op-scalar basics are already covered by
#   test_vec_max / test_vec_min / test_vec_maxs / test_vec_mins (same dtype,
#   target and 1024x1024 matrix), so they are not duplicated here;
# - compile-only cases are covered implicitly by every case below;
# - the cases kept below are the ones with no existing coverage (multi-shape,
#   tail blocks, 1D, 1D BufferLoad scalar, per-row BufferLoad, in-place,
#   boundary values and the size-validation constraints).
# ===========================================================================

_TILE_BINOP_TOL = {
    "float": (1e-5, 1e-5),
    "float32": (1e-5, 1e-5),
    "float16": (1e-3, 1e-3),
}


def _tile_binop_dtype(dtype):
    return {
        "float": torch.float32,
        "float32": torch.float32,
        "float16": torch.float16,
        "int16": torch.int16,
        "int32": torch.int32,
    }[dtype]


def _tile_binop_data(shape, dtype, device="npu"):
    torch_dtype = _tile_binop_dtype(dtype)
    if dtype in ("int16", "int32"):
        return torch.randint(-100, 100, shape, dtype=torch_dtype, device=device)
    return torch.randn(shape, dtype=torch_dtype, device=device)


def _assert_tile_binop(actual, expected, dtype, rtol=None, atol=None):
    if rtol is None or atol is None:
        rtol, atol = _TILE_BINOP_TOL.get(dtype, (0, 0))
    assert_close_npu(actual, expected, dtype, rtol=rtol, atol=atol)


def _tile_binop_tensor_kernel(tile_op):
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


def _tile_binop_1d_kernel(tile_op):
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


def _tile_binop_buffload_kernel(tile_op):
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


def _tile_binop_row_slice_kernel(tile_op):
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


def _tile_binop_inplace_kernel(tile_op):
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


def _tile_binop_src0_mismatch_kernel(tile_op):
    """dst(64) vs src0(128) -> traced-time assert (constraint 1)."""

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


def _tile_binop_region_mismatch_kernel(tile_op):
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


def _tile_binop_buffer_mismatch_kernel(tile_op):
    """src1 Buffer(128) vs dst(64) -> NOT validated (constraint 3)."""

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


def _run_tile_binop(kernel_factory, M, N, block_M, block_N, dtype, target, golden):
    func = kernel_factory(M, N, block_M, block_N, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = _tile_binop_data((M, N), dtype)
    b = _tile_binop_data((M, N), dtype)
    torch.npu.synchronize()
    c = compiled(a, b)
    torch.npu.synchronize()
    _assert_tile_binop(c, golden(a, b), dtype)


def _run_tile_binop_1d(kernel_factory, N, dtype, target, golden):
    func = kernel_factory(N, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = _tile_binop_data((N,), dtype)
    b = _tile_binop_data((N,), dtype)
    torch.npu.synchronize()
    c = compiled(a, b)
    torch.npu.synchronize()
    _assert_tile_binop(c, golden(a, b), dtype)


def _tile_binop_scalar_values(dtype, m):
    if dtype in ("float", "float32", "float16"):
        values = [1.5, 2.0, 0.5, 3.0, 4.0, -1.0, 0.25, 0.75]
    else:
        values = [1, 2, 3, 4, 5, 6, 7, 8]
    return torch.tensor(values, dtype=_tile_binop_dtype(dtype))[:m]


def _run_tile_binop_buffload(kernel_factory, M, N, m, dtype, target, golden):
    func = kernel_factory(M, N, m, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = _tile_binop_data((M, N), dtype, device="cpu")
    s = _tile_binop_scalar_values(dtype, m)
    torch.npu.synchronize()
    b = compiled(a.npu(), s.npu())
    torch.npu.synchronize()
    _assert_tile_binop(b.cpu(), golden(a, s[3]), dtype)


def _run_tile_binop_row_slice(kernel_factory, M, N, m, dtype, target, golden):
    func = kernel_factory(M, N, m, dtype=dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = _tile_binop_data((M, N), dtype, device="cpu")
    s = _tile_binop_scalar_values(dtype, m)
    torch.npu.synchronize()
    b = compiled(a.npu(), s.npu())
    torch.npu.synchronize()
    ref = torch.stack([golden(a[h], s[h % m]) for h in range(M)])
    _assert_tile_binop(b.cpu(), ref, dtype)


def _tile_binop_boundary_dtypes():
    return ["float", pytest.param("float16", marks=pytest.mark.low_priority)]


_TARGETS = ["ascendc", "pto"]


# ---- multi-shape / tiling -------------------------------------------------
@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize(
    "M,N,block_M,block_N",
    [(256, 256, 64, 64), (512, 1024, 64, 128), (1024, 512, 128, 64), (2048, 2048, 128, 128)],
)
def test_tile_max_various_shapes(M, N, block_M, block_N, dtype, target, setup_random_seed):
    _run_tile_binop(_tile_binop_tensor_kernel(T.tile.max), M, N, block_M, block_N, dtype, target, torch.maximum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize(
    "M,N,block_M,block_N",
    [(256, 256, 64, 64), (512, 1024, 64, 128), (1024, 512, 128, 64), (2048, 2048, 128, 128)],
)
def test_tile_min_various_shapes(M, N, block_M, block_N, dtype, target, setup_random_seed):
    _run_tile_binop(_tile_binop_tensor_kernel(T.tile.min), M, N, block_M, block_N, dtype, target, torch.minimum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("M,N", [(100, 200), (107, 145), (255, 513)])
def test_tile_max_tail_blocks(M, N, dtype, target, setup_random_seed):
    """Non-multiple shapes: only full blocks participate (tail dropped)."""
    block_M = 64 if M >= 64 else 32
    block_N = 64 if N >= 64 else 32
    M_aligned = (M // block_M) * block_M
    N_aligned = (N // block_N) * block_N
    _run_tile_binop(_tile_binop_tensor_kernel(T.tile.max), M_aligned, N_aligned, block_M, block_N, dtype, target, torch.maximum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("M,N", [(100, 200), (107, 145), (255, 513)])
def test_tile_min_tail_blocks(M, N, dtype, target, setup_random_seed):
    """Non-multiple shapes: only full blocks participate (tail dropped)."""
    block_M = 64 if M >= 64 else 32
    block_N = 64 if N >= 64 else 32
    M_aligned = (M // block_M) * block_M
    N_aligned = (N // block_N) * block_N
    _run_tile_binop(_tile_binop_tensor_kernel(T.tile.min), M_aligned, N_aligned, block_M, block_N, dtype, target, torch.minimum)


# ---- 1D / scalar-from-buffer / row slice / inplace ------------------------
@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("N", [256])
def test_tile_max_1d(N, dtype, target, setup_random_seed):
    _run_tile_binop_1d(_tile_binop_1d_kernel(T.tile.max), N, dtype, target, torch.maximum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("N", [256])
def test_tile_min_1d(N, dtype, target, setup_random_seed):
    _run_tile_binop_1d(_tile_binop_1d_kernel(T.tile.min), N, dtype, target, torch.minimum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_buffload(dtype, target, setup_random_seed):
    _run_tile_binop_buffload(_tile_binop_buffload_kernel(T.tile.max), 64, 128, 8, dtype, target, torch.maximum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_buffload(dtype, target, setup_random_seed):
    _run_tile_binop_buffload(_tile_binop_buffload_kernel(T.tile.min), 64, 128, 8, dtype, target, torch.minimum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_row_slice(dtype, target, setup_random_seed):
    _run_tile_binop_row_slice(_tile_binop_row_slice_kernel(T.tile.max), 4, 128, 4, dtype, target, torch.maximum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_row_slice(dtype, target, setup_random_seed):
    _run_tile_binop_row_slice(_tile_binop_row_slice_kernel(T.tile.min), 4, 128, 4, dtype, target, torch.minimum)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_inplace(dtype, target, setup_random_seed):
    func = _tile_binop_inplace_kernel(T.tile.max)(1024, 1024, 128, 128, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = _tile_binop_data((1024, 1024), dtype)
    b = _tile_binop_data((1024, 1024), dtype)
    torch.npu.synchronize()
    result = compiled(a, b)
    torch.npu.synchronize()
    _assert_tile_binop(result, torch.maximum(a, b), dtype)


@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_inplace(dtype, target, setup_random_seed):
    func = _tile_binop_inplace_kernel(T.tile.min)(1024, 1024, 128, 128, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    a = _tile_binop_data((1024, 1024), dtype)
    b = _tile_binop_data((1024, 1024), dtype)
    torch.npu.synchronize()
    result = compiled(a, b)
    torch.npu.synchronize()
    _assert_tile_binop(result, torch.minimum(a, b), dtype)


# ---- boundary values ------------------------------------------------------
@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_large_values(dtype, target, setup_random_seed):
    torch_dtype = _tile_binop_dtype(dtype)
    if dtype in ("float", "float32"):
        a = torch.full((256, 256), 1e30, dtype=torch_dtype, device="npu")
        b = torch.full((256, 256), 1e30, dtype=torch_dtype, device="npu")
    else:
        a = torch.full((256, 256), 60000.0, dtype=torch_dtype, device="npu")
        b = torch.full((256, 256), 1.0, dtype=torch_dtype, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.max)(256, 256, 64, 64, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    assert c.shape == (256, 256)


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_large_values(dtype, target, setup_random_seed):
    torch_dtype = _tile_binop_dtype(dtype)
    if dtype in ("float", "float32"):
        a = torch.full((256, 256), 1e30, dtype=torch_dtype, device="npu")
        b = torch.full((256, 256), 1e30, dtype=torch_dtype, device="npu")
    else:
        a = torch.full((256, 256), 60000.0, dtype=torch_dtype, device="npu")
        b = torch.full((256, 256), 1.0, dtype=torch_dtype, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.min)(256, 256, 64, 64, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    assert c.shape == (256, 256)


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_zeros(dtype, target, setup_random_seed):
    torch_dtype = _tile_binop_dtype(dtype)
    a = torch.zeros(256, 256, dtype=torch_dtype, device="npu")
    b = torch.zeros(256, 256, dtype=torch_dtype, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.max)(256, 256, 64, 64, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    _assert_tile_binop(c, torch.zeros_like(a), dtype)


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_zeros(dtype, target, setup_random_seed):
    torch_dtype = _tile_binop_dtype(dtype)
    a = torch.zeros(256, 256, dtype=torch_dtype, device="npu")
    b = torch.zeros(256, 256, dtype=torch_dtype, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.min)(256, 256, 64, 64, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    _assert_tile_binop(c, torch.zeros_like(a), dtype)


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_negative_values(dtype, target, setup_random_seed):
    torch_dtype = _tile_binop_dtype(dtype)
    a = torch.full((256, 256), -5.0, dtype=torch_dtype, device="npu")
    b = torch.full((256, 256), 3.0, dtype=torch_dtype, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.max)(256, 256, 64, 64, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    _assert_tile_binop(c, torch.maximum(a, b), dtype)


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_negative_values(dtype, target, setup_random_seed):
    torch_dtype = _tile_binop_dtype(dtype)
    a = torch.full((256, 256), -5.0, dtype=torch_dtype, device="npu")
    b = torch.full((256, 256), 3.0, dtype=torch_dtype, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.min)(256, 256, 64, 64, dtype)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    _assert_tile_binop(c, torch.minimum(a, b), dtype)


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_inf_input(target, setup_random_seed):
    a = torch.full((256, 256), float("inf"), dtype=torch.float16, device="npu")
    b = torch.ones(256, 256, dtype=torch.float16, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.max)(256, 256, 64, 64, "float16")
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    _assert_tile_binop(c, torch.maximum(a, b), "float16")


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_inf_input(target, setup_random_seed):
    a = torch.full((256, 256), float("inf"), dtype=torch.float16, device="npu")
    b = torch.ones(256, 256, dtype=torch.float16, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.min)(256, 256, 64, 64, "float16")
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    _assert_tile_binop(c, torch.minimum(a, b), "float16")


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_nan_input(target, setup_random_seed):
    a = torch.full((256, 256), float("nan"), dtype=torch.float16, device="npu")
    b = torch.ones(256, 256, dtype=torch.float16, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.max)(256, 256, 64, 64, "float16")
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    assert c.shape == (256, 256)
    assert torch.all(torch.isnan(c))


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_nan_input(target, setup_random_seed):
    a = torch.full((256, 256), float("nan"), dtype=torch.float16, device="npu")
    b = torch.ones(256, 256, dtype=torch.float16, device="npu")
    func = _tile_binop_tensor_kernel(T.tile.min)(256, 256, 64, 64, "float16")
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    torch.npu.synchronize()
    c = compiled(a, b)
    assert c.shape == (256, 256)
    assert torch.all(torch.isnan(c))


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_minimum_shape(dtype, target, setup_random_seed):
    _run_tile_binop(_tile_binop_tensor_kernel(T.tile.max), 64, 64, 64, 64, dtype, target, torch.maximum)


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_minimum_shape(dtype, target, setup_random_seed):
    _run_tile_binop(_tile_binop_tensor_kernel(T.tile.min), 64, 64, 64, 64, dtype, target, torch.minimum)


# ---- multi-dim scalar (min; the max case already lives above) -------------
def min_scalar_from_multidim_buffer(M, N, block_M, block_N, dtype="float16"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),  # type: ignore
        S: T.Tensor((2, 8), dtype),  # type: ignore
        C: T.Tensor((M, N), dtype),  # type: ignore
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            a_ub = T.alloc_ub((block_M, block_N), dtype)
            s_ub = T.alloc_ub((2, 8), dtype)
            c_ub = T.alloc_ub((block_M, block_N), dtype)
            T.copy(A, a_ub)
            T.copy(S, s_ub)
            # Multi-dim BufferLoad must resolve to S[1, 3], not S.flatten()[1].
            T.tile.min(c_ub, a_ub, s_ub[1, 3])
            T.copy(c_ub, C)

    return main


@pytest.mark.parametrize("dtype", _tile_binop_boundary_dtypes())
@pytest.mark.parametrize("target", _TARGETS)
def test_min_scalar_from_multidim_buffer(dtype, target, setup_random_seed):
    M, N = 64, 128
    func = min_scalar_from_multidim_buffer(M, N, M, N, dtype)
    func = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)

    torch_dtype = _tile_binop_dtype(dtype)
    a = torch.randn(M, N, dtype=torch_dtype).npu()
    s = torch.arange(16, dtype=torch_dtype).reshape(2, 8).npu()

    c = func(a, s)
    torch.npu.synchronize()

    _assert_tile_binop(c, torch.minimum(a, s[1, 3]), dtype)
    assert not torch.allclose(c, torch.minimum(a, s.view(-1)[1])), (
        "multi-dim scalar BufferLoad regressed to the first index (S.flatten()[1]) instead of the requested element S[1, 3]"
    )


# ---- size-validation constraints (1/2/3) ----------------------------------
@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_size_mismatch_src0(target):
    """dst vs src0 size mismatch raises at trace time (constraint 1)."""
    with pytest.raises((RuntimeError, AssertionError)):
        tilelang.compile(_tile_binop_src0_mismatch_kernel(T.tile.max), out_idx=[-1], pass_configs=pass_configs, target=target)


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_size_mismatch_src0(target):
    """dst vs src0 size mismatch raises at trace time (constraint 1)."""
    with pytest.raises((RuntimeError, AssertionError)):
        tilelang.compile(_tile_binop_src0_mismatch_kernel(T.tile.min), out_idx=[-1], pass_configs=pass_configs, target=target)


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_size_mismatch_region(target):
    """src1 BufferRegion size mismatch raises at trace time (constraint 2)."""
    with pytest.raises((RuntimeError, AssertionError)):
        tilelang.compile(_tile_binop_region_mismatch_kernel(T.tile.max), out_idx=[-1], pass_configs=pass_configs, target=target)


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_size_mismatch_region(target):
    """src1 BufferRegion size mismatch raises at trace time (constraint 2)."""
    with pytest.raises((RuntimeError, AssertionError)):
        tilelang.compile(_tile_binop_region_mismatch_kernel(T.tile.min), out_idx=[-1], pass_configs=pass_configs, target=target)


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_max_buffer_size_unvalidated(target, setup_random_seed):
    """src1 Buffer size is NOT validated (constraint 3): only the first
    dst.size elements participate."""
    a = torch.randn(64, dtype=torch.float16)
    b = torch.rand(128, dtype=torch.float16)
    func = _tile_binop_buffer_mismatch_kernel(T.tile.max)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    out = compiled(a.npu(), b.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().float(), torch.maximum(a, b[:64]).float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("target", _TARGETS)
def test_tile_min_buffer_size_unvalidated(target, setup_random_seed):
    """src1 Buffer size is NOT validated (constraint 3): only the first
    dst.size elements participate."""
    a = torch.randn(64, dtype=torch.float16)
    b = torch.rand(128, dtype=torch.float16)
    func = _tile_binop_buffer_mismatch_kernel(T.tile.min)
    compiled = tilelang.compile(func, out_idx=[-1], pass_configs=pass_configs, target=target)
    out = compiled(a.npu(), b.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().float(), torch.minimum(a, b[:64]).float(), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    elementwise_test_path = os.path.join(current_dir, "test_tilelang_ascend_language_elementwise.py")
    pytest.main(["--forked", elementwise_test_path])
