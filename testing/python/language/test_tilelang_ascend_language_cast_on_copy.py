import pytest
import tilelang
import tilelang.language as T
import torch
import random

@pytest.fixture(scope="session")
def clear_cache():
    """Clear tilelang cache before tests"""
    tilelang.cache.clear_cache()
    yield

@pytest.fixture
def setup_random_seed():
    """Set random seed for reproducibility"""
    torch.manual_seed(0)
    yield

class KernelTestHelper:
    """Helper class for common kernel testing operations"""

    @staticmethod
    def run_unary_kernel_test(kernel_func, input_generator, reference_func, M = 1024, N = 1024, block_M = 128, block_N = 256):
        """Common test pattern for unary kernel execution and verification"""
        func = kernel_func(M, N, block_M, block_N)
        input_tensor = input_generator(M, N)
        torch.npu.synchronize()
        output = func(input_tensor)
        ref_output = reference_func(input_tensor)
        torch.testing.assert_close(output, ref_output, rtol = 1e-2, atol = 1e-2)

class TestTileLangKernels:
    """Test suite for TileLang kernels"""

    @staticmethod
    @tilelang.jit(out_idx=[-1])
    def cast_on_copy_kernel(M, N, block_M, block_N, a_dtype, b_dtype):
        m_num = M // block_M
        n_num = N // block_N
        VEC_NUM = 2

        @T.prim_func
        def main(
                A: T.Tensor((M, N), a_dtype),
                B: T.Tensor((M, N), b_dtype),
        ):
            with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
                bx = cid // n_num
                by = cid % n_num

                a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), a_dtype)
                b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), b_dtype)

                with T.Scope("V"):
                    T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
                    T.barrier_all()

                    T.copy(a_ub, b_ub)
                    T.barrier_all()

                    T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

        return main

    @staticmethod
    @tilelang.jit(out_idx=[-1])
    def cast_scale_on_copy_kernel(M, N, block_M, block_N, a_dtype="int32", b_dtype="float16"):
        m_num = M // block_M
        n_num = N // block_N
        VEC_NUM = 2

        @T.prim_func
        def main(
                A: T.Tensor((M, N), a_dtype),
                B: T.Tensor((M, N), b_dtype),
        ):
            with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
                bx = cid // n_num
                by = cid % n_num

                a_ub = T.alloc_ub((block_M // VEC_NUM, block_N), a_dtype)
                b_ub = T.alloc_ub((block_M // VEC_NUM, block_N), b_dtype)

                with T.Scope("V"):
                    T.copy(A[bx * block_M + vid * block_M // VEC_NUM, by * block_N], a_ub)
                    T.barrier_all()

                    T.set_deq_scale(1.0)
                    T.barrier_all()

                    T.copy(a_ub, b_ub)
                    T.barrier_all()

                    T.copy(b_ub, B[bx * block_M + vid * block_M // VEC_NUM, by * block_N])

        return main

    def test_float_to_half(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "float32", "float16"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.float32)
            return a
        def ref_func(a):
            b = a.to(torch.float16)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_float_to_int32(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "float32", "int32"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.float32)
            return a
        def ref_func(a):
            b = torch.round(a).to(torch.int32)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_float_to_int16(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "float32", "int16"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.float32)
            return a
        def ref_func(a):
            b = torch.round(a).to(torch.int16)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_half_to_float(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "float16", "float32"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.float16)
            return a
        def ref_func(a):
            b = a.to(torch.float)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_half_to_int32(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "float16", "int32"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.float16)
            return a
        def ref_func(a):
            b = torch.round(a).to(torch.int32)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_half_to_int16(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "float16", "int16"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.float16)
            return a
        def ref_func(a):
            b = torch.round(a).to(torch.int16)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_half_to_int8(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "float16", "int8"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.float16)
            return a
        def ref_func(a):
            b = torch.round(a).to(torch.int8)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_int32_to_float(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "int32", "float32"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.int32)
            return a
        def ref_func(a):
            b = a.to(torch.float32)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_int32_to_half(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_scale_on_copy_kernel(
            M, N, block_M, block_N
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.int32)
            return a
        def ref_func(a):
            b = a.to(torch.float16)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_int16_to_float(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "int16", "float32"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.int16)
            return a
        def ref_func(a):
            b = a.to(torch.float32)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_int16_to_half(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "int16", "float16"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.int16)
            return a
        def ref_func(a):
            b = a.to(torch.float16)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    def test_int8_to_half(self, clear_cache, setup_random_seed):
        kernel_func = lambda M, N, block_M, block_N: self.cast_on_copy_kernel(
            M, N, block_M, block_N, "int8", "float16"
        )
        def input_gen(M, N):
            a = (torch.randn(M, N) * 10.0).npu().to(torch.int8)
            return a
        def ref_func(a):
            b = a.to(torch.float16)
            return b
        KernelTestHelper.run_unary_kernel_test(
            kernel_func = kernel_func,
            input_generator = input_gen,
            reference_func = ref_func,
        )

    # int8 and float32 cannot be directly casted to each other

    @staticmethod
    def _gm_to_ub_cast_kernel(M, N, src_dtype, dst_dtype, target="ascendc", pass_configs=None):
        @tilelang.jit(out_idx=[1], target=target, pass_configs=pass_configs)
        def _build():
            @T.prim_func
            def main(
                X: T.Tensor((M, N), src_dtype),
                Y: T.Tensor((M, N), dst_dtype),
            ):
                with T.Kernel(1, threads=1, is_npu=True):
                    x_ub = T.alloc_shared([M, N], dst_dtype)
                    T.copy(X, x_ub)
                    T.copy(x_ub, Y)

            return main

        return _build()

    @staticmethod
    def _ub_to_gm_cast_kernel(M, N, src_dtype, dst_dtype, target="ascendc", pass_configs=None):
        @tilelang.jit(out_idx=[1], target=target, pass_configs=pass_configs)
        def _build():
            @T.prim_func
            def main(
                X: T.Tensor((M, N), src_dtype),
                Y: T.Tensor((M, N), dst_dtype),
            ):
                with T.Kernel(1, threads=1, is_npu=True):
                    x_ub = T.alloc_shared([M, N], src_dtype)
                    T.copy(X, x_ub)
                    T.copy(x_ub, Y)

            return main

        return _build()

    @staticmethod
    def _make_cast_input(shape, torch_src):
        if torch_src in (torch.int8, torch.uint8, torch.int16, torch.int32):
            low = 0 if torch_src == torch.uint8 else -10
            return torch.randint(low, 11, shape, dtype=torch_src, device="npu")
        return (torch.randn(shape) * 5.0).to(torch_src).npu()

    @staticmethod
    def _cast_reference(x, torch_dst):
        if x.is_floating_point() and not torch.empty((), dtype=torch_dst).is_floating_point():
            return torch.round(x).to(torch_dst)
        return x.to(torch_dst)

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    @pytest.mark.parametrize(
        "src_dtype, dst_dtype, torch_src, torch_dst",
        [
            ("bfloat16", "float32", torch.bfloat16, torch.float32),
            ("float16", "float32", torch.float16, torch.float32),
            ("float32", "bfloat16", torch.float32, torch.bfloat16),
            ("float32", "float16", torch.float32, torch.float16),
            ("int32", "float32", torch.int32, torch.float32),
            ("float32", "int32", torch.float32, torch.int32),
            ("int16", "float32", torch.int16, torch.float32),
            ("int8", "float16", torch.int8, torch.float16),
            ("uint8", "float16", torch.uint8, torch.float16),
            ("float16", "int8", torch.float16, torch.int8),
        ],
    )
    def test_gm_to_ub_cast_on_copy(
        self, clear_cache, setup_random_seed, target, src_dtype, dst_dtype, torch_src, torch_dst
    ):
        func = self._gm_to_ub_cast_kernel(64, 64, src_dtype, dst_dtype, target=target)
        x = self._make_cast_input((64, 64), torch_src)
        y = func(x)
        torch.npu.synchronize()
        ref = self._cast_reference(x, torch_dst)
        lossless = (src_dtype in ("bfloat16", "float16", "int16") and dst_dtype == "float32") or (
            src_dtype in ("int8", "uint8") and dst_dtype == "float16"
        )
        tol = (0, 0) if lossless else (1e-2, 1e-2)
        torch.testing.assert_close(y, ref, rtol=tol[0], atol=tol[1])

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    @pytest.mark.parametrize(
        "src_dtype, dst_dtype, torch_src, torch_dst",
        [
            ("float32", "bfloat16", torch.float32, torch.bfloat16),
            ("float32", "float16", torch.float32, torch.float16),
            ("bfloat16", "float32", torch.bfloat16, torch.float32),
            ("float16", "float32", torch.float16, torch.float32),
            ("float32", "int32", torch.float32, torch.int32),
            ("int32", "float32", torch.int32, torch.float32),
        ],
    )
    def test_ub_to_gm_cast_on_copy(
        self, clear_cache, setup_random_seed, target, src_dtype, dst_dtype, torch_src, torch_dst
    ):
        func = self._ub_to_gm_cast_kernel(64, 64, src_dtype, dst_dtype, target=target)
        x = self._make_cast_input((64, 64), torch_src)
        y = func(x)
        torch.npu.synchronize()
        ref = self._cast_reference(x, torch_dst)
        lossless = src_dtype in ("bfloat16", "float16") and dst_dtype == "float32"
        tol = (0, 0) if lossless else (1e-2, 1e-2)
        torch.testing.assert_close(y, ref, rtol=tol[0], atol=tol[1])

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    def test_gm_ub_cast_on_copy_unaligned_stage_and_1d(self, clear_cache, setup_random_seed, target):
        # (4, 8) bf16 <-> fp32: fp32 UB is 32B-aligned (32B), bf16 staging is 16B (padded to 32B).
        gm2ub = self._gm_to_ub_cast_kernel(4, 8, "bfloat16", "float32", target=target)
        x_bf16 = self._make_cast_input((4, 8), torch.bfloat16)
        y_fp32 = gm2ub(x_bf16)
        torch.npu.synchronize()
        torch.testing.assert_close(y_fp32, x_bf16.to(torch.float32), rtol=0, atol=0)

        ub2gm = self._ub_to_gm_cast_kernel(4, 8, "float32", "bfloat16", target=target)
        x_fp32 = self._make_cast_input((4, 8), torch.float32)
        y_bf16 = ub2gm(x_fp32)
        torch.npu.synchronize()
        torch.testing.assert_close(y_bf16, x_fp32.to(torch.bfloat16), rtol=1e-2, atol=1e-2)

        # 1D unaligned width works on both AscendC and PTO.
        @tilelang.jit(out_idx=[1], target=target)
        def vec1d():
            @T.prim_func
            def main(X: T.Tensor((10,), "bfloat16"), Y: T.Tensor((10,), "float32")):
                with T.Kernel(1, threads=1, is_npu=True):
                    x_ub = T.alloc_shared([10], "float32")
                    T.copy(X, x_ub)
                    T.copy(x_ub, Y)

            return main

        x1d = self._make_cast_input((10,), torch.bfloat16)
        y1d = vec1d()(x1d)
        torch.npu.synchronize()
        torch.testing.assert_close(y1d, x1d.to(torch.float32), rtol=0, atol=0)

    def test_gm_ub_cast_on_copy_pto_unaligned_2d_ub(self, clear_cache, setup_random_seed):
        # On PTO, Flatten2DPass aligns 2D shared.ub rows to 32B, so (4, 10) works end-to-end.
        gm2ub = self._gm_to_ub_cast_kernel(4, 10, "bfloat16", "float32", target="pto")
        x = self._make_cast_input((4, 10), torch.bfloat16)
        y = gm2ub(x)
        torch.npu.synchronize()
        torch.testing.assert_close(y, x.to(torch.float32), rtol=0, atol=0)

        ub2gm = self._ub_to_gm_cast_kernel(4, 10, "float32", "bfloat16", target="pto")
        xf = self._make_cast_input((4, 10), torch.float32)
        yb = ub2gm(xf)
        torch.npu.synchronize()
        torch.testing.assert_close(yb, xf.to(torch.bfloat16), rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("target", ["ascendc", "pto"])
    @pytest.mark.parametrize("M, N", [(70, 70), (100, 70)])
    def test_gm_ub_cast_on_copy_tail_and_passes(
        self, clear_cache, setup_random_seed, target, M, N
    ):
        # Tail GM shapes (70x70 with empty vid=1 tail; 100x70 with both AIV cores active)
        # under auto_sync + memory_planning + 2 vector cores.
        pass_configs = {
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        }
        BM, BN = 64, 64

        @tilelang.jit(out_idx=[1], target=target, pass_configs=pass_configs)
        def tiled_cast():
            m_num = T.ceildiv(M, BM)
            n_num = T.ceildiv(N, BN)

            @T.prim_func
            def main(X: T.Tensor((M, N), "bfloat16"), Y: T.Tensor((M, N), "float32")):
                with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
                    bx = cid // n_num
                    by = cid % n_num
                    x_ub = T.alloc_ub((BM // 2, BN), "float32")
                    with T.Scope("V"):
                        T.copy(X[bx * BM + vid * (BM // 2), by * BN], x_ub)
                        T.copy(x_ub, Y[bx * BM + vid * (BM // 2), by * BN])

            return main

        x = self._make_cast_input((M, N), torch.bfloat16)
        y = tiled_cast()(x)
        torch.npu.synchronize()
        torch.testing.assert_close(y, x.to(torch.float32), rtol=0, atol=0)

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-n", "8"])
