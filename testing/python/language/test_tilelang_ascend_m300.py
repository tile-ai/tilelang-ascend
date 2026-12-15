# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU unit and codegen tests for the dav-m300 (Ascend 310B) backend."""

import importlib

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.jit.adapter.libgen import LibraryGenerator

libgen_mod = importlib.import_module("tilelang.jit.adapter.libgen")


def _make_vec_add(cols: int, dtype: str = "float32", grid: int = 1):
    """Build a T.Scope('V') elementwise add kernel exercising cid and vid loops."""
    rows = grid * 2

    @T.prim_func
    def main(
        a: T.Tensor((rows, cols), dtype),
        b: T.Tensor((rows, cols), dtype),
        c: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(grid, is_npu=True) as (cid, vid):
            a_ub = T.alloc_ub((cols,), dtype)
            b_ub = T.alloc_ub((cols,), dtype)
            c_ub = T.alloc_ub((cols,), dtype)
            with T.Scope("V"):
                row = cid * 2 + vid
                T.copy(a[row, :], a_ub)
                T.copy(b[row, :], b_ub)
                T.tile.add(c_ub, a_ub, b_ub)
                T.copy(c_ub, c[row, :])

    return main


def _make_vec_1d_add(length: int, dtype: str = "float32"):
    """Build a 1D T.Scope('V') add kernel for normal/counter mask paths."""

    @T.prim_func
    def main(
        a: T.Tensor((length,), dtype),
        b: T.Tensor((length,), dtype),
        c: T.Tensor((length,), dtype),
    ):
        with T.Kernel(1, threads=1, is_npu=True):
            a_ub = T.alloc_ub((length,), dtype)
            b_ub = T.alloc_ub((length,), dtype)
            c_ub = T.alloc_ub((length,), dtype)
            with T.Scope("V"):
                T.copy(a, a_ub)
                T.copy(b, b_ub)
                T.tile.add(c_ub, a_ub, b_ub)
                T.copy(c_ub, c)

    return main


def test_m300_libgen_dispatch_and_fail_closed(monkeypatch, tmp_path):
    """M300 and A3 emit platform-specific bisheng commands and fail closed on unsupported modes."""
    calls: list[tuple[list[str], dict]] = []

    class _RetNoStreams:
        returncode = 0

    def _run_compat(cmd, *args, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        return _RetNoStreams()

    monkeypatch.delenv("TL_RUN_MODE", raising=False)
    monkeypatch.setattr(libgen_mod.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(libgen_mod, "_get_ascend_home_path", lambda: "/ascend")
    monkeypatch.setattr(libgen_mod, "_get_tl_root", lambda third_party_name="3rdparty": "/tl")
    monkeypatch.setattr(libgen_mod.subprocess, "run", _run_compat)

    # A3 keeps exact upstream dav-2201 flags and non-capturing subprocess.run.
    gen_a3 = LibraryGenerator("ascendc", "A3", ["-O2"])
    gen_a3.update_lib_code("// a3")
    gen_a3.compile_lib()
    cmd_a3, kw_a3 = calls[-1]
    assert "--npu-arch=dav-2201" in cmd_a3
    assert "-xasc" in cmd_a3
    assert "-DBACKEND_HYBM" in cmd_a3
    assert any("catlass/include" in item for item in cmd_a3)
    assert "capture_output" not in kw_a3

    # M300 uses dav-m300, -xcce, host-arch tikcpp/tikcfw includes, and standard subprocess.run.
    monkeypatch.setattr(libgen_mod.sys_platform, "machine", lambda: "aarch64")
    gen_m300 = LibraryGenerator("ascendc", "M300", ["-O2"])
    gen_m300.update_lib_code("// m300")
    gen_m300.compile_lib()
    cmd_m300, kw_m300 = calls[-1]
    assert "--cce-aicore-arch=dav-m300" in cmd_m300
    assert "-xcce" in cmd_m300
    assert "-I/ascend/aarch64-linux/tikcpp/tikcfw" in cmd_m300
    assert "--npu-arch=dav-2201" not in cmd_m300
    assert "-DBACKEND_HYBM" not in cmd_m300
    assert not any("catlass" in item for item in cmd_m300)
    assert "capture_output" not in kw_m300

    # Unsupported PTO target and simulator mode fail closed for M300.
    gen_pto = LibraryGenerator("pto", "M300", ["-O2"])
    gen_pto.update_lib_code("// m300 pto")
    with pytest.raises(ValueError, match="Target 'pto' is not supported for platform 'M300'"):
        gen_pto.compile_lib()

    monkeypatch.setenv("TL_RUN_MODE", "sim")
    with pytest.raises(ValueError, match="Simulator mode.*M300"):
        gen_m300.compile_lib()


def test_m300_rejects_pto_target_in_lower():
    """Lowering with target='pto' fails closed on M300 instead of falling back to dav-c220."""
    with pytest.raises(ValueError, match="Target 'pto' is not supported for platform 'M300'"):
        tilelang.lower(_make_vec_1d_add(64, "float32"), target="pto", platform="M300")


def test_m300_vector_normal_mode_uses_m300_common_and_calcount():
    """NORMAL full-mask Vector ops lower to m300_common.h + calCount overload."""
    src = tilelang.lower(_make_vec_add(64, "float32", grid=2), target="ascendc", platform="M300").kernel_source
    assert '#include "tl_templates/ascend/m300_common.h"' in src
    assert '#include "tl_templates/ascend/common.h"' not in src
    assert "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);" in src
    assert "for (int cid = 0; cid < 2; ++cid)" in src
    assert "for (int vid = 0; vid < 2; ++vid)" in src
    assert "AscendC::Add<float>(" in src
    assert ", 64);" in src
    for forbidden in (
        "AscendC::MASK_PLACEHOLDER",
        "SetMaskNorm",
        "SetMaskCount",
        "SetVectorMask",
        "ASCEND_IS_AIC",
        "ASCEND_IS_AIV",
        "AscendC::GetBlockIdx",
        "AscendC::GetSubBlockIdx",
    ):
        assert forbidden not in src


def test_m300_vector_counter_mode_calcount():
    """Counter-mode repeat > 255 lowers cleanly to exact calCount on M300."""
    # 16384 * float32 = 256 * 256 B > 255 repeats, forcing counter mode.
    src = tilelang.lower(_make_vec_1d_add(16384, "float32"), target="ascendc", platform="M300").kernel_source
    assert "AscendC::Add<float>(" in src
    assert ", 16384);" in src
    assert "SetMaskCount" not in src
    assert "MASK_PLACEHOLDER" not in src


def test_m300_vector_rejects_unaligned_partial_and_custom_stride():
    """Unaligned counter sizes, partial NORMAL masks (incl. FP16x64), and custom strides fail closed."""
    with pytest.raises(Exception, match="not a multiple of 256 bytes"):
        tilelang.lower(_make_vec_1d_add(96, "float32"), target="ascendc", platform="M300")
    with pytest.raises(Exception, match="partial NORMAL vector mask"):
        tilelang.lower(_make_vec_1d_add(32, "float32"), target="ascendc", platform="M300")
    with pytest.raises(Exception, match="partial NORMAL vector mask"):
        tilelang.lower(_make_vec_1d_add(64, "float16"), target="ascendc", platform="M300")

    @T.prim_func
    def custom_stride_axpy(x: T.Tensor((128,), "float16"), y: T.Tensor((128,), "float32"), out: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=1, is_npu=True):
            x_ub = T.alloc_ub((128,), "float16")
            y_ub = T.alloc_ub((128,), "float32")
            with T.Scope("V"):
                T.copy(x, x_ub)
                T.copy(y, y_ub)
                T.tile.axpy(y_ub, x_ub, 2.0)
                T.copy(y_ub, out)

    with pytest.raises(Exception, match="custom repeat params are not supported"):
        tilelang.lower(custom_stride_axpy, target="ascendc", platform="M300")


def test_m300_does_not_alter_a3_vector_codegen():
    """A3 keeps upstream common.h, SetMaskNorm/MASK_PLACEHOLDER, and GetBlockIdx."""
    src = tilelang.lower(_make_vec_add(64, "float32", grid=2), target="ascendc", platform="A3").kernel_source
    assert '#include "tl_templates/ascend/common.h"' in src
    assert "m300_common.h" not in src
    assert "AscendC::Add<float, false>(" in src
    assert "AscendC::GetBlockIdx()" in src


def test_m300_lowers_tall_dma():
    @T.prim_func
    def tall_copy(A: T.Tensor((4097, 8), "float32"), B: T.Tensor((4097, 8), "float32")):
        with T.Kernel(1, threads=1, is_npu=True):
            ub = T.alloc_ub((4097, 8), "float32")
            with T.Scope("V"):
                T.copy(A[0:4097, 0:8], ub)
                T.copy(ub, B[0:4097, 0:8])

    tall_src = tilelang.lower(tall_copy, target="ascendc", platform="M300").kernel_source
    assert "copy_gm_to_ub<float, 8, 4097>" in tall_src
    assert "copy_ub_to_gm<float, 8, 4097>" in tall_src


def _make_bf16_copy(rows):
    @T.prim_func
    def bf16_copy(A: T.Tensor((rows, 16), "bfloat16"), B: T.Tensor((16, 16), "bfloat16")):
        with T.Kernel(1, threads=1, is_npu=True):
            ub = T.alloc_ub((16, 16), "bfloat16")
            with T.Scope("V"):
                T.copy(A[0, 0], ub)
                T.copy(ub, B[0:16, 0:16])

    return bf16_copy


@pytest.mark.parametrize("rows", [15, 16])
@pytest.mark.parametrize("target", ["ascendc", "auto"])
def test_m300_rejects_bf16_copy(rows, target):
    with pytest.raises(ValueError, match="M300 AscendC backend does not support bfloat16"):
        tilelang.lower(_make_bf16_copy(rows), target=target, platform="M300")


def test_m300_rejects_local_bf16_cast():
    scalar = tvm.tir.Var("x", "float32")
    body = tvm.tir.Evaluate(tvm.tir.Cast("bfloat16", scalar))
    func = tvm.tir.PrimFunc([scalar], body).with_attr("global_symbol", "main")
    with pytest.raises(ValueError, match="M300 AscendC backend does not support bfloat16"):
        tilelang.lower(func, target="ascendc", platform="M300")


def test_a3_keeps_bf16_copy():
    src = tilelang.lower(_make_bf16_copy(16), target="ascendc", platform="A3").kernel_source
    assert "copy_gm_to_ub<bfloat16_t, 16, 16>" in src


@pytest.mark.parametrize("platform", ["A3", "M300"])
def test_cache_keys_invalidate_old_m300_binaries(monkeypatch, platform):
    from tilelang.autotuner import param
    from tilelang.cache import kernel_cache

    func = _make_vec_1d_add(64)

    def keys():
        jit = kernel_cache.KernelCache()._generate_key(func, [2], [], [], args=(), platform=platform)
        return jit, hash(param.CompileArgs(platform=platform))

    current = keys()
    # Previously the concrete platform itself was used as both cache keys' platform field.
    monkeypatch.setattr(kernel_cache, "platform_cache_key", str)
    monkeypatch.setattr(param, "platform_cache_key", str)
    previous = keys()
    assert (current[0] != previous[0]) == (platform == "M300")
    assert (current[1] != previous[1]) == (platform == "M300")


@pytest.mark.parametrize(("dtype", "c_type"), [("int8", "int8_t"), ("uint8", "uint8_t")])
@pytest.mark.parametrize("capacity", [64, 128])
def test_m300_allows_full_gm_to_ub_without_native_duplicate(dtype, c_type, capacity):
    @T.prim_func
    def copy_tile(A: T.Tensor((capacity,), dtype), B: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=1, is_npu=True):
            ub = T.alloc_ub((capacity,), dtype)
            with T.Scope("V"):
                T.copy(A[:64], ub[:64])
                T.copy(ub[:64], B)

    src = tilelang.lower(copy_tile, target="ascendc", platform="M300").kernel_source
    assert f"copy_gm_to_ub<{c_type}, 64>" in src


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_m300_rejects_partial_gm_to_ub_without_native_duplicate(dtype):
    @T.prim_func
    def copy_tail(A: T.Tensor((96,), dtype), B: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=1, is_npu=True):
            ub = T.alloc_ub((64,), dtype)
            with T.Scope("V"):
                T.copy(A[64], ub, pad_value=7)
                T.copy(ub, B)

    with pytest.raises(Exception, match="M300 GM-to-UB copy with dtype.*requires a provably full tile"):
        tilelang.lower(copy_tail, target="ascendc", platform="M300")


def test_m300_rejects_unproven_dynamic_gm_to_ub_without_native_duplicate():
    @T.prim_func
    def copy_dynamic(A: T.Tensor((64,), "int8"), B: T.Tensor((64,), "int8"), n: T.int32):
        with T.Kernel(1, threads=1, is_npu=True):
            ub = T.alloc_ub((64,), "int8")
            with T.Scope("V"):
                T.copy(A[:n], ub[:n], pad_value=7)
                T.copy(ub, B)

    with pytest.raises(Exception, match="M300 GM-to-UB copy with dtype.*requires a provably full tile"):
        tilelang.lower(copy_dynamic, target="ascendc", platform="M300")
