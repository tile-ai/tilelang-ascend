"""pre_apply_mix accuracy tests (fwd + bwd).

Layers (DESIGN.md section 9):
  L0        the TileKernels test grid (20 shapes; fwd then bwd on each), the x_grad accumulate
            semantics, the return-value contract and the performance sentinels
  L1        functional: hidden that is not a multiple of 64 (clipped tail tile), mhc != 4,
             very small n / hidden; plus the bwd UB budget: the shapes that used to overrun the UB
             (the host now tiles them smaller), the reviewer's mhc=75 / hidden=384 shape (the
             20,480 B scratch bound let it through and it overran the UB by 1,376 B), the largest
             supported mhc, and two compile-only checks of the scratch bound of the host-side
             check: the bound is not smaller than the scratch the compiler really allocates for
             a list of (mhc, h_blk) pairs read out of the generated code, and a complete
             enumeration of every (mhc, h_blk) the host can pick, evaluated with the compiler's
              own planner; plus the sync flags of the two kernels: a compile-only check that no
              hand-written SetFlag / WaitFlag uses event ids 0 or 1 (the ids of the compiler's
              padding helper copy_gm_to_ub), and a stress run of fwd and bwd on tail-tile shapes
              with alternating token counts, every result against the golden
  L2        negative: wrong dtype, mismatched shapes and non-contiguous tensors must be rejected;
             bwd shapes that do not fit into the UB of one vector core must be rejected on the host,
             before anything is compiled or launched
  Boundary  legal special values: all-zero o_grad, all-zero mix, NaN / Inf propagation

The file is both a Pytest module and a stand-alone layered runner. CI runs it through
ci/operator_test_manifest.yaml; every test_* function raises AssertionError when the accuracy
is not met. Stand-alone:
    python examples_experiment/tile_kernels/mhc/test_pre_apply_mix.py --level l0|l1|l2|boundary|all
L0 / L1 print [PRECISION_PASS] / [PRECISION_FAIL] and decide the exit code; L2 and Boundary print
[BOUNDARY_PASS] / [BOUNDARY_WARN] and are only recorded. The scratch enumeration needs a C++
compiler on the host; without one it is skipped by pytest and prints [SKIP] in --level mode.

Accuracy (DESIGN.md section 9.3): every output has to pass
torch.testing.assert_close(atol=1e-2, rtol=1e-3) -- the tolerance of the original TileKernels
test tests/mhc/test_pre_apply_mix.py -- and the mixed-tolerance check
|actual - golden| <= atol + rtol * |golden| element-wise with matched_ratio >= 1.0 and
max_abs_error <= the per-dtype cap.

Test data follows the original test: torch.manual_seed(0), x = randn(..., bfloat16).sigmoid(),
mix = randn(..., float32).softmax over mhc, o_grad = randn(..., bfloat16), all on the device;
the golden is the torch reference of TileKernels tile_kernels/torch/mhc.py (mhc_pre_apply_mix_ref)
evaluated through autograd.
"""

import argparse
import ast
import functools
import importlib.util
import itertools
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType

import pytest
import torch

# Coverage annotation read by .agents/skills/tilelang-op-test-design/scripts/coverage_check.py
# (see its references/coverage-matrix.md). Every L1 / L2 / Boundary case lists the D-* dimensions
# it covers in its tags.
COVERAGE_CATEGORY = "Reduction"

_DEVICE = "npu"
_MHC = 4
_GRID_N0 = (1, 2)
_GRID_N1 = (1024, 4096)
_GRID_H = (1280, 2560, 4096, 5120, 7168)

# The grid cases a pull request runs; the other 16 are low_priority and wait for the scheduled
# run. They cover the single-tile and multi-tile paths of both entry points -- fwd uses one tile
# up to h=5120 and two at h=7168, bwd one tile up to h=2560, two at h=4096 / 5120 and four at
# h=7168 -- and both token counts of the grid.
_SMOKE_CASES = frozenset({(1, 1024, 1280), (1, 1024, 7168), (1, 4096, 4096), (2, 1024, 5120)})

# DESIGN.md section 9.3: dtype -> (atol, rtol, max_abs_error_limit, required_matched_ratio).
_PRECISION = {
    "bfloat16": (1e-2, 1e-3, 2e-2, 1.0),
    "float32": (1e-2, 1e-3, 5e-1, 1.0),
}
# The max_abs_error_limit above is "atol + rtol * |golden|" evaluated at the largest magnitude
# the DESIGN assumed for that output (bf16: 10, fp32 mix_grad: 490). When a case produces larger
# values the same formula is evaluated at the observed maximum instead (DESIGN.md section 9.3);
# atol, rtol and required_matched_ratio never change.
_ASSUMED_MAX_ABS = {"bfloat16": 10.0, "float32": 490.0}
_ASSERT_CLOSE_KWARGS = {"atol": 1e-2, "rtol": 1e-3}  # the tolerance of the original test

# DESIGN.md section 9.2 / 9.4: wall-clock budget of one sentinel call, in seconds.
_SENTINEL_TIMEOUT_S = 180.0
_SENTINEL_CASES = (("fwd", 8192, 7168), ("bwd", 8192, 7168), ("bwd", 8192, 5120))
_ACCUMULATE_CASES = ((1024, 4096), (4096, 7168))


def _load_kernel_module() -> ModuleType:
    source = Path(__file__).with_name("pre_apply_mix_kernel.py")
    spec = importlib.util.spec_from_file_location("_pre_apply_mix_kernel_for_test", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the kernel module: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mix_kernel() -> ModuleType:
    return _load_kernel_module()


@pytest.fixture(scope="module")
def isolated_kernel_cache(tmp_path_factory) -> None:
    """Give the module its own kernel cache directory (no cross-operator clobber)."""
    import tilelang.cache

    cache_dir = tmp_path_factory.mktemp("tilelang_cache")
    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(cache_dir))
    yield
    tilelang.cache.set_cache_dir(str(previous))


# ========== Golden reference and data (same as the TileKernels test) ==========


def generate_pre_apply_mix_test_data(n: int, mhc: int, h: int, device: str = _DEVICE) -> tuple:
    """x (n, mhc, h) bf16, mix (n, mhc) fp32, o_grad (n, h) bf16, all on `device`.

    The original test draws the same random numbers as (n0, n1, mhc, h) / (n0, n1, mhc, 1) /
    (n0, n1, h) tensors with n = n0 * n1 and views them as (n, ...). They are drawn here directly
    in the (n, ...) layout, which yields the same tensors.
    """
    torch.manual_seed(0)
    x = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=device).sigmoid()
    mix = torch.randn(n, mhc, 1, dtype=torch.float32, device=device).softmax(-2).squeeze(-1)
    o_grad = torch.randn(n, h, dtype=torch.bfloat16, device=device)
    return x, mix, o_grad


def golden_pre_apply_mix(x: torch.Tensor, mix: torch.Tensor, o_grad: torch.Tensor, x_grad0=None):
    """Return (o_ref bf16, x_grad_ref bf16, mix_grad_ref fp32).

    Forward: the TileKernels torch reference mhc_pre_apply_mix_ref, (x * mix).sum(-2).bfloat16(),
    with mix broadcast over hidden. Backward: autograd of that reference, as in the original
    test -- x_ref.grad is bf16(fp32(o_grad) * mix) and mix_ref.grad is sum_h fp32(o_grad) * fp32(x).
    With a non-None x_grad0 the x gradient follows the accumulate-on-top semantics instead.
    """
    n, mhc, _ = x.shape
    mix_bc = mix.view(n, mhc, 1)
    o_ref = (x * mix_bc).sum(-2).bfloat16()

    x_ref = x.clone().requires_grad_()
    mix_ref = mix_bc.clone().requires_grad_()
    torch.autograd.backward([(x_ref * mix_ref).sum(-2).bfloat16()], [o_grad])
    assert x_ref.grad is not None
    assert mix_ref.grad is not None
    x_grad_ref = x_ref.grad
    mix_grad_ref = mix_ref.grad.view(n, mhc)

    if x_grad0 is not None:
        x_grad_ref = (x_grad0.float() + mix_bc * o_grad.float().unsqueeze(1)).to(torch.bfloat16)
    return o_ref, x_grad_ref, mix_grad_ref


# ========== Accuracy checks ==========


def _precision_of(dtype: torch.dtype) -> tuple:
    return _PRECISION[str(dtype).replace("torch.", "")]


def _max_abs_error_limit(golden: torch.Tensor) -> float:
    atol, rtol, table_limit, _ = _precision_of(golden.dtype)
    largest = golden.detach().abs().max().item()
    if largest <= _ASSUMED_MAX_ABS[str(golden.dtype).replace("torch.", "")]:
        return table_limit
    return math.ceil((atol + rtol * largest) * 10) / 10


def check_precision(actual: torch.Tensor, golden: torch.Tensor) -> tuple:
    """Mixed tolerance; return (passed, matched_ratio, max_abs_error) for one output."""
    a, g = actual.detach().float(), golden.detach().float()
    atol, rtol, _, required_ratio = _precision_of(golden.dtype)
    abs_err = (a - g).abs()
    # matched_ratio is "passed elements / total elements" (DESIGN.md section 9.3), so it is an
    # exact integer count divided by the element count. A float32 mean is not exact on the NPU for
    # every length (441 ones average to 0.99999994), which turned a 100 % match into a failure at
    # required_matched_ratio = 1.0 -- and can round the other way for a real mismatch.
    matched = (abs_err <= atol + rtol * g.abs()).sum().item()
    matched_ratio = matched / abs_err.numel()
    max_abs_error = abs_err.max().item()
    passed = matched_ratio >= required_ratio and max_abs_error <= _max_abs_error_limit(golden)
    return passed, matched_ratio, max_abs_error


def _check_finite(actual: torch.Tensor, golden: torch.Tensor, name: str) -> tuple:
    """assert_close plus the mixed tolerance; returns (matched_ratio, max_abs_error)."""
    torch.testing.assert_close(actual, golden, **_ASSERT_CLOSE_KWARGS)
    passed, matched_ratio, max_abs_error = check_precision(actual, golden)
    assert passed, (
        f"{name}: mixed tolerance not met (matched_ratio={matched_ratio:.6f}, "
        f"max_abs_error={max_abs_error:.3e}, limit={_max_abs_error_limit(golden)})"
    )
    return matched_ratio, max_abs_error


def check_outputs(outputs: dict, references: dict) -> list:
    """assert_close plus the mixed tolerance on every output.

    Returns [(name, matched_ratio, max_abs_error)] and raises AssertionError when any output
    fails either check.
    """
    stats = []
    for name, actual in outputs.items():
        stats.append((name, *_check_finite(actual, references[name], name)))
    return stats


def check_special_outputs(outputs: dict, references: dict) -> list:
    """Position-sensitive check for inputs holding NaN / Inf.

    The NaN, +Inf and -Inf masks of every output must equal the golden's exactly; only then are
    the positions with a finite golden value compared with assert_close and the mixed tolerance.
    """
    stats = []
    for name, actual in outputs.items():
        golden = references[name]
        a, g = actual.detach(), golden.detach()
        a_f32, g_f32 = a.float(), g.float()
        for label, mask in (
            ("NaN", torch.isnan),
            ("+Inf", torch.isposinf),
            ("-Inf", torch.isneginf),
        ):
            if not torch.equal(mask(a_f32), mask(g_f32)):
                bad = (mask(a_f32) != mask(g_f32)).nonzero()[:5].tolist()
                raise AssertionError(f"{name}: {label} positions differ from the golden at {bad}")
        finite = torch.isfinite(g_f32)
        assert finite.any(), f"{name}: the golden has no finite value to compare"
        # The finite positions keep the dtype of the output, so the per-dtype limits of
        # DESIGN.md section 9.3 apply (a float32 copy would pick the float32 row instead).
        stats.append((name, *_check_finite(a[finite], g[finite], name)))
    return stats


def _format_stats(stats: list) -> str:
    return " ".join(f"{name} matched_ratio={ratio:.4f} max_abs={err:.3e}" for name, ratio, err in stats)


def _check_return_contract(o: torch.Tensor, x_grad: torch.Tensor, mix_grad: torch.Tensor, *, n: int, mhc: int, h: int) -> None:
    assert isinstance(mix_grad, torch.Tensor), "bwd must return mix_grad as a tensor"
    assert mix_grad is not x_grad, "bwd must return a new mix_grad tensor, not x_grad"
    assert mix_grad.data_ptr() != x_grad.data_ptr(), "mix_grad must not share its storage with x_grad"
    assert mix_grad.dtype == torch.float32, f"mix_grad must be float32, got {mix_grad.dtype}"
    assert tuple(mix_grad.shape) == (n, mhc), f"mix_grad must have shape {(n, mhc)}, got {tuple(mix_grad.shape)}"
    assert tuple(x_grad.shape) == (n, mhc, h), f"x_grad must have shape {(n, mhc, h)}, got {tuple(x_grad.shape)}"
    assert x_grad.dtype == torch.bfloat16, f"x_grad must stay bfloat16, got {x_grad.dtype}"
    assert tuple(o.shape) == (n, h), f"o must have shape {(n, h)}, got {tuple(o.shape)}"
    assert o.dtype == torch.bfloat16, f"o must stay bfloat16, got {o.dtype}"


def _timed_call(fn) -> tuple:
    torch.npu.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.npu.synchronize()
    return result, time.perf_counter() - start


# ========== L0 cases (DESIGN.md section 9.2); each raises AssertionError on a mismatch ==========


def run_case(mix_kernel: ModuleType, x: torch.Tensor, mix: torch.Tensor, o_grad: torch.Tensor, x_grad0=None) -> list:
    """fwd -> compare o; bwd on top of x_grad (zeros, or a clone of x_grad0) -> compare x_grad and
    mix_grad. Raises AssertionError on any mismatch."""
    n, mhc, h = x.shape
    o_ref, x_grad_ref, mix_grad_ref = golden_pre_apply_mix(x, mix, o_grad, x_grad0)

    o = torch.empty(n, h, dtype=torch.bfloat16, device=_DEVICE)
    fwd_ret = mix_kernel.mhc_pre_apply_mix_fwd(x, mix, o)
    assert fwd_ret is None, "fwd writes into o and returns None"

    x_grad = torch.zeros_like(x) if x_grad0 is None else x_grad0.clone()
    mix_grad = mix_kernel.mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad)
    torch.npu.synchronize()
    _check_return_contract(o, x_grad, mix_grad, n=n, mhc=mhc, h=h)
    return check_outputs(
        {"o": o, "x_grad": x_grad, "mix_grad": mix_grad},
        {"o": o_ref, "x_grad": x_grad_ref, "mix_grad": mix_grad_ref},
    )


def run_grid_case(mix_kernel: ModuleType, n: int, h: int, mhc: int = _MHC) -> list:
    """One case of the original test grid with the original data distribution."""
    x, mix, o_grad = generate_pre_apply_mix_test_data(n, mhc, h)
    return run_case(mix_kernel, x, mix, o_grad)


def run_accumulate_case(mix_kernel: ModuleType, n: int, h: int, mhc: int = _MHC) -> list:
    """bwd adds to the values already in x_grad instead of overwriting them."""
    x, mix, o_grad = generate_pre_apply_mix_test_data(n, mhc, h)
    x_grad0 = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=_DEVICE)
    _, x_grad_ref, mix_grad_ref = golden_pre_apply_mix(x, mix, o_grad, x_grad0)

    x_grad = x_grad0.clone()
    x_grad_ptr = x_grad.data_ptr()
    mix_grad = mix_kernel.mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad)
    torch.npu.synchronize()

    assert x_grad.data_ptr() == x_grad_ptr, "x_grad must be updated in place"
    stats = check_outputs({"x_grad": x_grad, "mix_grad": mix_grad}, {"x_grad": x_grad_ref, "mix_grad": mix_grad_ref})
    # A kernel that overwrote x_grad would produce exactly this tensor.
    overwrite = (mix.view(n, mhc, 1) * o_grad.float().unsqueeze(1)).to(torch.bfloat16)
    assert not torch.equal(x_grad, overwrite), "x_grad was overwritten instead of accumulated"
    return stats


def run_return_contract_case(mix_kernel: ModuleType, n: int = 1024, h: int = 4096, mhc: int = _MHC) -> None:
    """fwd returns None and fills the o passed in; bwd updates x_grad in place and returns a new
    float32 mix_grad of shape (n, mhc)."""
    x, mix, o_grad = generate_pre_apply_mix_test_data(n, mhc, h)
    o_ref, x_grad_ref, mix_grad_ref = golden_pre_apply_mix(x, mix, o_grad)

    o = torch.full((n, h), float("nan"), dtype=torch.bfloat16, device=_DEVICE)
    o_ptr = o.data_ptr()
    assert mix_kernel.mhc_pre_apply_mix_fwd(x, mix, o) is None, "fwd must return None"
    torch.npu.synchronize()
    assert o.data_ptr() == o_ptr, "fwd must write into the o passed in"
    check_outputs({"o": o}, {"o": o_ref})

    x_grad = torch.zeros_like(x)
    x_grad_ptr = x_grad.data_ptr()
    mix_grad = mix_kernel.mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad)
    torch.npu.synchronize()
    assert x_grad.data_ptr() == x_grad_ptr, "x_grad must be updated in place"
    _check_return_contract(o, x_grad, mix_grad, n=n, mhc=mhc, h=h)
    check_outputs({"x_grad": x_grad, "mix_grad": mix_grad}, {"x_grad": x_grad_ref, "mix_grad": mix_grad_ref})


def run_sentinel_case(mix_kernel: ModuleType, direction: str, n: int, h: int, mhc: int = _MHC) -> float:
    """Largest shapes of the original test: the result must be right and the call must finish
    inside the budget. Returns the wall-clock seconds of the (first) call, which includes the
    JIT compilation."""
    x, mix, o_grad = generate_pre_apply_mix_test_data(n, mhc, h)
    if direction == "fwd":
        o_ref, _, _ = golden_pre_apply_mix(x, mix, o_grad)
        o = torch.empty(n, h, dtype=torch.bfloat16, device=_DEVICE)
        _, elapsed = _timed_call(lambda: mix_kernel.mhc_pre_apply_mix_fwd(x, mix, o))
        outputs, references = {"o": o}, {"o": o_ref}
    else:
        _, x_grad_ref, mix_grad_ref = golden_pre_apply_mix(x, mix, o_grad)
        x_grad = torch.zeros_like(x)
        mix_grad, elapsed = _timed_call(lambda: mix_kernel.mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad))
        outputs = {"x_grad": x_grad, "mix_grad": mix_grad}
        references = {"x_grad": x_grad_ref, "mix_grad": mix_grad_ref}
    stats = check_outputs(outputs, references)
    assert elapsed < _SENTINEL_TIMEOUT_S, f"{direction} n={n} h={h} took {elapsed:.1f} s (budget {_SENTINEL_TIMEOUT_S:.0f} s)"
    print(f"  sentinel {direction} n={n} h={h}: {elapsed * 1e3:.3f} ms | {_format_stats(stats)}")
    return elapsed


# ========== Pytest entry points ==========


def _grid_cases() -> list:
    return [(n0, n1, h) for n0 in _GRID_N0 for n1 in _GRID_N1 for h in _GRID_H]


def _grid_params() -> list:
    params = []
    for n0, n1, h in _grid_cases():
        marks = () if (n0, n1, h) in _SMOKE_CASES else pytest.mark.low_priority
        params.append(pytest.param(n0, n1, h, id=f"n0={n0}-n1={n1}-h={h}", marks=marks))
    return params


@pytest.mark.parametrize(("n0", "n1", "h"), _grid_params())
def test_pre_apply_mix_grid(n0: int, n1: int, h: int, mix_kernel, isolated_kernel_cache) -> None:
    stats = run_grid_case(mix_kernel, n0 * n1, h)
    print(f"  {_format_stats(stats)}")


@pytest.mark.parametrize(("n", "h"), _ACCUMULATE_CASES)
def test_pre_apply_mix_x_grad_accumulate(n: int, h: int, mix_kernel, isolated_kernel_cache) -> None:
    stats = run_accumulate_case(mix_kernel, n, h)
    print(f"  {_format_stats(stats)}")


def test_pre_apply_mix_return_contract(mix_kernel, isolated_kernel_cache) -> None:
    run_return_contract_case(mix_kernel)


@pytest.mark.parametrize(("direction", "n", "h"), _SENTINEL_CASES)
def test_pre_apply_mix_perf_sentinel(direction: str, n: int, h: int, mix_kernel, isolated_kernel_cache) -> None:
    run_sentinel_case(mix_kernel, direction, n, h)


# ========== L1: functional tests (DESIGN.md section 9.2 leaves these to Stage 2) ==========
# Every case runs fwd and bwd. The shapes follow the deterministic generation of the
# tilelang-op-test-design coverage matrix (aligned, tail with remainder 1, tail with a mid-size
# remainder, prime, degenerate) plus mhc != 4 and the four value ranges. The tiling unit of this
# operator is a 64-element row, so h = 64k + 1 / 64k + 32 / a prime exercise the clipped tail
# tile of both entry points; hidden < 64 is the single-tile-with-padding path.

# Tags carried by every case: bf16 x / o_grad / x_grad / o, fp32 mix / mix_grad, fwd and bwd.
_COMMON_TAGS = ["D-DTYPE-bf16", "D-DTYPE-fp32", "D-PARAM-direction"]

# (name, n, mhc, hidden, data, tags). data = "std" (the original distribution) or a value range of
# generate_valrange_test_data.
_L1_CASES = [
    ("aligned", 1024, 4, 1024, "std", ["D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("tail_1", 1024, 4, 1025, "std", ["D-SHAPE-TAIL-1", "D-PARAM-hidden"]),
    ("tail_1_small", 64, 4, 65, "std", ["D-SHAPE-TAIL-1", "D-PARAM-hidden"]),
    ("tail_1_wide", 64, 4, 4097, "std", ["D-SHAPE-TAIL-1", "D-PARAM-hidden"]),
    ("tail_mid", 1024, 4, 1056, "std", ["D-SHAPE-TAIL-MID", "D-PARAM-hidden"]),
    ("prime", 1024, 4, 1019, "std", ["D-SHAPE-PRIME", "D-PARAM-hidden"]),
    ("edge_n1", 1, 4, 64, "std", ["D-SHAPE-EDGE"]),
    ("edge_h1", 1, 4, 1, "std", ["D-SHAPE-EDGE", "D-PARAM-hidden"]),
    ("edge_h63", 7, 4, 63, "std", ["D-SHAPE-EDGE", "D-PARAM-hidden"]),
    ("mhc1", 1024, 1, 1024, "std", ["D-PARAM-mhc"]),
    ("mhc2", 1024, 2, 1024, "std", ["D-PARAM-mhc"]),
    ("mhc3_prime", 1024, 3, 1019, "std", ["D-PARAM-mhc", "D-SHAPE-PRIME"]),
    ("mhc8_h7168", 1024, 8, 7168, "std", ["D-PARAM-mhc", "D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    # bwd UB budget (see the two UB sections below). The host reserves a fixed bound for the
    # scratch of the reduce_sum; these shapes sit where that matters: two of them used to pass the
    # host check and then overrun the UB (mhc=8 at h=1728, mhc=80 at h=192; the host now tiles them
    # at 576 and 64), one is the largest mhc bwd supports, and one has a large real scratch that
    # the host used to under-estimate (the kernel still fitted).
    ("ub_fit_mhc8_h1728", 64, 8, 1728, "std", ["D-PARAM-mhc", "D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("ub_fit_mhc80_h192", 64, 80, 192, "std", ["D-PARAM-mhc", "D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("ub_boundary_mhc215_h128", 64, 215, 128, "std", ["D-PARAM-mhc", "D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("ub_fits_mhc48_h256", 64, 48, 256, "std", ["D-PARAM-mhc", "D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    # With the previous 20,480 B scratch bound the host picked h_blk=192 for this shape, estimated
    # 196,224 B and let it through; the compiled kernel needed 21,984 B of scratch and overran the
    # UB by 1,376 B. With the 28,672 B bound it is tiled at h_blk=128 and has to run correctly.
    ("ub_fit_mhc75_h384", 64, 75, 384, "std", ["D-PARAM-mhc", "D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("valrange_s", 1024, 4, 1024, "small", ["D-VALRANGE-S"]),
    ("valrange_m", 1024, 4, 1024, "medium", ["D-VALRANGE-M"]),
    ("valrange_l", 1024, 4, 64, "large", ["D-VALRANGE-L"]),
    ("valrange_asym", 1024, 4, 1024, "asym", ["D-VALRANGE-ASYM"]),
]
_L1_SMOKE = frozenset({"tail_1_small", "edge_h1", "mhc2", "valrange_l", "ub_fit_mhc8_h1728", "ub_fit_mhc80_h192", "ub_fit_mhc75_h384"})


def _uniform(low: float, high: float, *shape: int) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, dtype=torch.float32, device=_DEVICE)


def generate_valrange_test_data(kind: str, n: int, mhc: int, h: int) -> tuple:
    """x (n, mhc, h) bf16, mix (n, mhc) fp32, o_grad (n, h) bf16 for one value range.

    small:  x, mix, o_grad ~ U(-1, 1)
    medium: x, mix, o_grad ~ U(-10, 10)
    large:  x, o_grad ~ N(0, 30) (|values| up to ~150, where one bf16 ulp is 0.5 .. 1), softmax mix
    asym:   x, o_grad ~ U(-5, 10), softmax mix
    mix is not a softmax in the symmetric ranges: the operator puts no constraint on it. The
    magnitudes stay moderate because mix_grad is a float32 sum and the original tolerance
    (atol = 1e-2) has to absorb its reduction-order difference at cancelling elements.
    """
    torch.manual_seed(0)
    if kind == "small":
        return (
            _uniform(-1.0, 1.0, n, mhc, h).to(torch.bfloat16),
            _uniform(-1.0, 1.0, n, mhc),
            _uniform(-1.0, 1.0, n, h).to(torch.bfloat16),
        )
    if kind == "medium":
        return (
            _uniform(-10.0, 10.0, n, mhc, h).to(torch.bfloat16),
            _uniform(-10.0, 10.0, n, mhc),
            _uniform(-10.0, 10.0, n, h).to(torch.bfloat16),
        )
    mix = torch.randn(n, mhc, 1, dtype=torch.float32, device=_DEVICE).softmax(-2).squeeze(-1)
    if kind == "large":
        x = torch.randn(n, mhc, h, dtype=torch.float32, device=_DEVICE) * 30.0
        o_grad = torch.randn(n, h, dtype=torch.float32, device=_DEVICE) * 30.0
    elif kind == "asym":
        x = _uniform(-5.0, 10.0, n, mhc, h)
        o_grad = _uniform(-5.0, 10.0, n, h)
    else:
        raise ValueError(f"unknown value range {kind}")
    return x.to(torch.bfloat16), mix, o_grad.to(torch.bfloat16)


def run_l1_case(mix_kernel: ModuleType, case: tuple) -> list:
    _, n, mhc, h, kind, _ = case
    if kind == "std":
        x, mix, o_grad = generate_pre_apply_mix_test_data(n, mhc, h)
    else:
        x, mix, o_grad = generate_valrange_test_data(kind, n, mhc, h)
    return run_case(mix_kernel, x, mix, o_grad)


def _l1_params() -> list:
    params = []
    for case in _L1_CASES:
        marks = () if case[0] in _L1_SMOKE else pytest.mark.low_priority
        params.append(pytest.param(case, id=case[0], marks=marks))
    return params


@pytest.mark.parametrize("case", _l1_params())
def test_pre_apply_mix_l1(case: tuple, mix_kernel, isolated_kernel_cache) -> None:
    stats = run_l1_case(mix_kernel, case)
    print(f"  {case[0]}: {_format_stats(stats)}")


# ========== L2: negative tests: the host must reject illegal inputs before compiling ==========


def _build_l2_cases(mix_kernel: ModuleType, n: int = 8, mhc: int = 4, h: int = 64) -> list:
    """Return [(name, tags, fn)]; each fn calls an entry point with one illegal input."""

    def bf16(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.bfloat16, device=_DEVICE)

    def bf16_strided(*shape: int) -> torch.Tensor:
        # Right shape and dtype, but a stride of 2 along the last axis (not contiguous).
        return torch.randn(*shape[:-1], 2 * shape[-1], dtype=torch.bfloat16, device=_DEVICE)[..., ::2]

    x, mix, o_grad = generate_pre_apply_mix_test_data(n, mhc, h)
    o = bf16(n, h)
    x_grad = torch.zeros_like(x)
    fwd, bwd = mix_kernel.mhc_pre_apply_mix_fwd, mix_kernel.mhc_pre_apply_mix_bwd
    dtype = ["D-EXC-DTYPE"]
    shape = ["D-EXC-SHAPE"]
    mix_nc = torch.randn(mhc, n, dtype=torch.float32, device=_DEVICE).t()
    return [
        ("x_float32", dtype, lambda: fwd(x.float(), mix, o)),
        ("x_float16", dtype, lambda: fwd(x.half(), mix, o)),
        ("mix_bfloat16", dtype, lambda: fwd(x, mix.to(torch.bfloat16), o)),
        ("o_float16", dtype, lambda: fwd(x, mix, o.half())),
        ("o_grad_float32", dtype, lambda: bwd(o_grad.float(), x, mix, x_grad)),
        ("x_grad_float32", dtype, lambda: bwd(o_grad, x, mix, x_grad.float())),
        ("x_2d", shape, lambda: fwd(x[:, 0, :], mix, o)),
        ("mix_wrong_mhc", shape, lambda: fwd(x, mix[:, : mhc - 1], o)),
        ("mix_3d", shape, lambda: fwd(x, mix.view(n, mhc, 1), o)),
        ("o_wrong_hidden", shape, lambda: fwd(x, mix, bf16(n, h + 1))),
        ("o_wrong_tokens", shape, lambda: fwd(x, mix, bf16(n + 1, h))),
        ("o_1d", shape, lambda: fwd(x, mix, o[0])),
        ("o_grad_wrong_hidden", shape, lambda: bwd(o_grad[:, :-1], x, mix, x_grad)),
        ("x_grad_wrong_shape", shape, lambda: bwd(o_grad, x, mix, bf16(n, mhc, h + 1))),
        ("x_grad_2d", shape, lambda: bwd(o_grad, x, mix, x_grad.view(n, mhc * h))),
        ("x_zero_mhc", shape, lambda: fwd(x[:, :0, :], mix[:, :0], o)),
        ("x_zero_hidden", shape, lambda: fwd(x[:, :, :0], mix, o[:, :0])),
        ("x_zero_tokens", shape, lambda: fwd(x[:0], mix[:0], o[:0])),
        # Right shape and dtype, but not contiguous: the host must refuse instead of copying.
        ("x_noncontiguous", shape, lambda: fwd(bf16_strided(n, mhc, h), mix, o)),
        ("mix_noncontiguous", shape, lambda: fwd(x, mix_nc, o)),
        ("o_noncontiguous", shape, lambda: fwd(x, mix, bf16_strided(n, h))),
        ("o_grad_noncontiguous", shape, lambda: bwd(bf16_strided(n, h), x, mix, x_grad)),
        ("x_grad_noncontiguous", shape, lambda: bwd(o_grad, x, mix, bf16_strided(n, mhc, h))),
    ]


_L2_CASE_NAMES = (
    "x_float32",
    "x_float16",
    "mix_bfloat16",
    "o_float16",
    "o_grad_float32",
    "x_grad_float32",
    "x_2d",
    "mix_wrong_mhc",
    "mix_3d",
    "o_wrong_hidden",
    "o_wrong_tokens",
    "o_1d",
    "o_grad_wrong_hidden",
    "x_grad_wrong_shape",
    "x_grad_2d",
    "x_zero_mhc",
    "x_zero_hidden",
    "x_zero_tokens",
    "x_noncontiguous",
    "mix_noncontiguous",
    "o_noncontiguous",
    "o_grad_noncontiguous",
    "x_grad_noncontiguous",
)


@pytest.mark.parametrize("name", _L2_CASE_NAMES)
def test_pre_apply_mix_l2(name: str, mix_kernel, isolated_kernel_cache) -> None:
    cases = _build_l2_cases(mix_kernel)
    assert [case[0] for case in cases] == list(_L2_CASE_NAMES), "keep _L2_CASE_NAMES in sync"
    with pytest.raises(AssertionError):
        next(case[2] for case in cases if case[0] == name)()


# ========== L2: bwd shapes that do not fit into the UB of one vector core ==========
# The host derives h_blk from the UB budget and refuses a shape before anything is compiled when
# even the smallest tile (h_blk = 64) does not fit. With the fixed scratch bound of the kernel
# module that is mhc >= 216 for bwd, whatever hidden is.


def _ub_reject_cases() -> list:
    """[(name, mhc, hidden, tags)]: bwd shapes the host has to refuse before compiling."""
    return [
        # The reviewer's crash shape of the first review round: the host used to under-estimate the
        # reduce scratch, let the call through with 195,200 B and the kernel then touched UB beyond
        # the 196,352 B of one vector core.
        ("ub_reject_mhc240_h128", 240, 128, ["D-EXC-SHAPE"]),
        # The first mhc past the limit; mhc=215 is still accepted (L1 ub_boundary_mhc215_h128).
        ("ub_reject_mhc216_h128", 216, 128, ["D-EXC-SHAPE"]),
    ]


_UB_REJECT_N = 8  # the shape is refused before any launch, so the token count does not matter


def check_ub_rejection(mix_kernel: ModuleType, mhc: int, hidden: int) -> str:
    """bwd must refuse (mhc, hidden) on the host; returns the rejection message.

    Raises AssertionError when the call goes through, when a kernel was compiled for the shape,
    when the device reports an error, or when the message does not name the UB bytes.
    """
    x, mix, o_grad = generate_pre_apply_mix_test_data(_UB_REJECT_N, mhc, hidden)
    x_grad = torch.zeros_like(x)
    h_blk = mix_kernel._select_h_blk(hidden, mix_kernel._h_blk_limits(mhc)[1])
    needed = mix_kernel._ub_bytes(mhc, h_blk, is_bwd=True)
    assert needed > mix_kernel._UB_CAPACITY_BYTES, f"mhc={mhc} hidden={hidden} is inside the bwd UB budget ({needed} B)"
    cached = set(mix_kernel._bwd_kernel_cache)
    try:
        mix_kernel.mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad)
    except AssertionError as error:
        message = str(error)
    else:
        raise AssertionError(f"bwd accepted mhc={mhc} hidden={hidden}, whose kernel needs {needed} B of UB")
    # A kernel that had been launched against a wrong UB budget would report the overrun here.
    torch.npu.synchronize()
    assert f"{needed} bytes of UB" in message, f"the rejection must name the UB bytes, got: {message}"
    assert set(mix_kernel._bwd_kernel_cache) == cached, "bwd compiled a kernel for a shape it must refuse"
    return message


@pytest.mark.parametrize(
    ("mhc", "hidden"),
    [(case[1], case[2]) for case in _ub_reject_cases()],
    ids=[case[0] for case in _ub_reject_cases()],
)
def test_pre_apply_mix_l2_ub_reject(mhc: int, hidden: int, mix_kernel, isolated_kernel_cache) -> None:
    print(f"  mhc={mhc} hidden={hidden}: {check_ub_rejection(mix_kernel, mhc, hidden)}")


# ========== bwd reduce scratch: the host-side bound against the compiler ==========
# The host-side UB check of bwd reserves mix_kernel._BWD_REDUCE_SCRATCH bytes for the scratch the
# compiler allocates for T.reduce_sum. The real size varies with (mhc, h_blk). Two compile-only
# checks tie the bound to the compiler:
#   test_pre_apply_mix_bwd_scratch_bound      the scratch read out of the generated code for a list
#                                             of (mhc, h_blk) pairs must not exceed the bound, and
#                                             must equal what the compiler's planner computes;
#   test_pre_apply_mix_bwd_scratch_enumeration the planner is evaluated over every (mhc, h_blk)
#                                             the host can pick with the bound (complete, not a
#                                             sample): none may exceed the UB and the bound must
#                                             cover the largest real scratch.

# (mhc, h_blk). A pair wider than the bwd limit of its mhc is compiled at that limit instead. The
# mhc values have to be ones the host accepts (with the 28,672 B bound, mhc >= 216 is refused before
# anything is compiled), so the former (225, 64) and (224, 64) became (215, 64) and (214, 64).
# mhc values that are not multiples of 8 and the configurations with the largest real scratch are
# in on purpose: the previous 20,480 B bound came from measurements at mhc divisible by 8 and
# missed (mhc=75, h_blk=192), whose kernel overran the UB by 1,376 B.
_SCRATCH_CHECK_PAIRS = (
    (215, 64),
    (214, 64),
    (192, 64),
    (160, 64),
    (128, 64),
    (112, 128),
    (96, 128),
    (80, 192),
    (75, 128),
    (74, 128),
    (73, 192),
    (72, 192),
    (71, 192),  # largest real scratch of all reachable configurations: 20,800 B
    (70, 192),
    (69, 192),
    (64, 192),
    (56, 256),
    (56, 192),
    (48, 256),
    (40, 256),
    (32, 448),
    (32, 384),
    (16, 896),
    (16, 832),
    (8, 1728),
    (4, 3072),
    (2, 5184),
    (1, 7808),
)
# "tmp_ub = ascend_ub.GetWithOffset<uint8_t>(SIZE, OFFSET)": OFFSET is where the declared buffers
# end, SIZE is the scratch the compiler allocates after them.
_TMP_UB = re.compile(r"tmp_ub = ascend_ub\.GetWithOffset<uint8_t>\((\d+), (\d+)\)")

# Host program that evaluates the compiler's own Reduce2D v2 planner over the bwd configurations.
# src/tl_templates/ascend/reduce_2d_v2.h is constexpr-only and does not need the Ascend libraries,
# so any host C++ compiler can run it. argv: UB bytes, scratch bound of the host-side check, h_blk
# alignment. One line "mhc h_blk declared_bytes scratch_bytes" per configuration the host can pick.
_SCRATCH_ORACLE_CPP = r"""
#include "reduce_2d_v2.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
  if (argc != 4) {
    return 2;
  }
  // Signed arithmetic throughout: for a large mhc the room left for the tile goes negative, and
  // an unsigned evaluation would wrap around instead of rejecting the mhc.
  const int64_t ub = strtoll(argv[1], nullptr, 10);
  const int64_t bound = strtoll(argv[2], nullptr, 10);
  const int64_t align = strtoll(argv[3], nullptr, 10);
  for (int64_t mhc = 1;; ++mhc) {
    const int64_t pad_mhc = (mhc + 7) / 8 * 8;
    const int64_t room = ub - 8 * pad_mhc - bound;
    const int64_t h_max = room <= 0 ? 0 : room / (12 * (mhc + 1)) / align * align;
    if (h_max < align) {  // the host refuses this mhc, and every larger one, before compiling
      break;
    }
    for (int64_t h = align; h <= h_max; h += align) {
      const int64_t declared = 12 * (mhc + 1) * h + 8 * pad_mhc;
      // T.reduce_sum(prod, mg_ub[0:mhc], dim=-1): mhc rows, h columns, physical row pitch h,
      // clear = true.
      const int64_t scratch = reduce2d_v2::Reduce2DScratchElements(
                                  static_cast<uint32_t>(mhc), static_cast<uint32_t>(h),
                                  static_cast<uint32_t>(h), true) * 4;
      printf("%lld %lld %lld %lld\n", static_cast<long long>(mhc), static_cast<long long>(h),
             static_cast<long long>(declared), static_cast<long long>(scratch));
    }
  }
  return 0;
}
"""
_scratch_oracle_cache: dict = {}


class _ScratchOracleUnavailable(Exception):
    """The planner cannot be evaluated on this host (no C++ compiler or no header)."""


def _scratch_oracle() -> tuple:
    """(binary, reason): the compiled planner program for this host, built once per process into
    a temporary directory outside the repository. `binary` is None with the reason when no C++
    compiler or no compiler header was found. Raises RuntimeError when the compiler is there but
    cannot build the program."""
    if "result" not in _scratch_oracle_cache:
        _scratch_oracle_cache["result"] = _build_scratch_oracle()
    return _scratch_oracle_cache["result"]


def _build_scratch_oracle() -> tuple:
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        return None, "no C++ compiler (c++, g++ or clang++) found on the host"
    header_dir = Path(__file__).resolve().parents[3] / "src" / "tl_templates" / "ascend"
    if not (header_dir / "reduce_2d_v2.h").is_file():
        return None, f"reduce_2d_v2.h not found under {header_dir}"
    workdir = tempfile.TemporaryDirectory(prefix="pre_apply_mix_scratch_")  # TMPDIR or the system temp dir
    _scratch_oracle_cache["workdir"] = workdir  # keeps the directory alive until the process ends
    source, binary = Path(workdir.name) / "scratch_oracle.cpp", Path(workdir.name) / "scratch_oracle"
    source.write_text(_SCRATCH_ORACLE_CPP)
    command = [compiler, "-std=c++17", "-O2", "-I", str(header_dir), "-o", str(binary), str(source)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"building the reduce scratch planner timed out: {' '.join(command)}") from error
    except (subprocess.CalledProcessError, OSError) as error:
        output = getattr(error, "stderr", "") or str(error)
        raise RuntimeError(f"building the reduce scratch planner failed: {' '.join(command)}\n{output}") from error
    return binary, ""


def _run_scratch_oracle(oracle, mix_kernel: ModuleType) -> list:
    """[(mhc, h_blk, declared_bytes, scratch_bytes)] for every bwd (mhc, h_blk) the host can pick
    with the current scratch bound of the kernel module."""
    command = [str(oracle), str(mix_kernel._UB_CAPACITY_BYTES), str(mix_kernel._BWD_REDUCE_SCRATCH), str(mix_kernel._H_BLK_ALIGN)]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    return [tuple(int(value) for value in line.split()) for line in result.stdout.splitlines()]


def measure_bwd_reduce_scratch(mix_kernel: ModuleType) -> list:
    """Compile bwd (no launch) for the pairs of _SCRATCH_CHECK_PAIRS; returns
    [(mhc, h_blk, scratch, declared_end, planned_scratch, host_estimate)] with planned_scratch =
    what the compiler's planner computes for the pair (None when it cannot run on this host)."""
    rows = []
    num_vec_cores = mix_kernel._num_vec_cores(torch.device(_DEVICE))
    for mhc, h_blk in _SCRATCH_CHECK_PAIRS:
        h_max = mix_kernel._h_blk_limits(mhc)[1]
        assert h_max >= mix_kernel._H_BLK_ALIGN, (
            f"mhc={mhc}: the host refuses this mhc for bwd under the current scratch bound (largest "
            f"h_blk {h_max}), so there is no kernel to compile; keep _SCRATCH_CHECK_PAIRS to accepted mhc values"
        )
        h_blk = min(h_blk, h_max)
        if any(row[:2] == (mhc, h_blk) for row in rows):
            continue  # the pair was clamped onto one that is already compiled
        source = mix_kernel._pre_apply_mix_bwd_kernel(mhc, h_blk, h_blk, num_vec_cores).get_kernel_source()
        match = _TMP_UB.search(source)
        assert match is not None, f"the generated bwd kernel for mhc={mhc} h_blk={h_blk} has no tmp_ub"
        scratch, declared_end = int(match.group(1)), int(match.group(2))
        rows.append((mhc, h_blk, scratch, declared_end, None, mix_kernel._ub_bytes(mhc, h_blk, True)))
    oracle, _reason = _scratch_oracle()
    if oracle is not None:
        planned = {(mhc, h_blk): scratch for mhc, h_blk, _declared, scratch in _run_scratch_oracle(oracle, mix_kernel)}
        rows = [(*row[:4], planned[row[:2]], row[5]) for row in rows]
    return rows


def check_bwd_reduce_scratch(mix_kernel: ModuleType) -> list:
    """The scratch the compiler allocates must not exceed the bound of the host-side check, the
    host estimate must be an upper bound of the UB the compiled kernel really needs, and the
    compiler's planner (when it can be run on this host) must give the same scratch."""
    rows = measure_bwd_reduce_scratch(mix_kernel)
    bound = mix_kernel._BWD_REDUCE_SCRATCH
    for mhc, h_blk, scratch, declared_end, planned, host_estimate in rows:
        assert declared_end + bound == host_estimate, (
            f"mhc={mhc} h_blk={h_blk}: the declared buffers end at {declared_end} B, the host formula says {host_estimate - bound} B"
        )
        assert scratch <= bound, (
            f"mhc={mhc} h_blk={h_blk}: the compiler allocates {scratch} B of reduce scratch, more than the "
            f"{bound} B the host-side check reserves"
        )
        assert declared_end + scratch <= host_estimate, (
            f"mhc={mhc} h_blk={h_blk}: the kernel needs {declared_end + scratch} B, the host estimates {host_estimate} B"
        )
        if planned is not None:
            assert planned == scratch, (
                f"mhc={mhc} h_blk={h_blk}: the generated code allocates {scratch} B of reduce scratch, the "
                f"compiler's planner computes {planned} B"
            )
    return rows


# Compiling the pairs above takes minutes (the mhc=215 kernel alone about 17 s), so this waits for
# the scheduled full run like the other non-core cases.
@pytest.mark.low_priority
def test_pre_apply_mix_bwd_scratch_bound(mix_kernel, isolated_kernel_cache) -> None:
    rows = check_bwd_reduce_scratch(mix_kernel)
    for mhc, h_blk, scratch, declared_end, planned, host_estimate in rows:
        planned_text = f", planner {planned} B" if planned is not None else " (planner not available on this host)"
        print(
            f"  mhc={mhc} h_blk={h_blk}: reduce scratch {scratch} B{planned_text}, declared buffers {declared_end} B, host estimate {host_estimate} B"
        )


_ORACLE_HIDDENS = (1, 63, 64, 65, 128, 384, 1000, 1728, 4097, 7168, 20000)


def _largest_accepted_mhc(mix_kernel: ModuleType) -> int:
    """Largest mhc for which the kernel module still allows a bwd h_blk (its limit shrinks with
    mhc, so the first refusal ends the range)."""
    mhc = 0
    while mix_kernel._h_blk_limits(mhc + 1)[1] >= mix_kernel._H_BLK_ALIGN:
        mhc += 1
        assert mhc < 100000, "the bwd h_blk limit of the kernel module never drops below 64"
    return mhc


def check_bwd_scratch_enumeration(mix_kernel: ModuleType) -> dict:
    """The compiler's planner over every bwd (mhc, h_blk) the host can pick with the kernel
    module's scratch bound (no kernel is compiled or launched). Raises AssertionError when the
    enumerated range is not what the kernel module allows, when any configuration needs more UB
    than one vector core has, or when the bound does not cover the largest real scratch;
    _ScratchOracleUnavailable when the planner cannot be run on this host."""
    oracle, reason = _scratch_oracle()
    if oracle is None:
        raise _ScratchOracleUnavailable(reason)
    bound, capacity, align = mix_kernel._BWD_REDUCE_SCRATCH, mix_kernel._UB_CAPACITY_BYTES, mix_kernel._H_BLK_ALIGN
    rows = _run_scratch_oracle(oracle, mix_kernel)
    assert rows, "the planner enumerated no (mhc, h_blk) configuration"

    # 1. The enumerated range must be exactly the kernel module's rule: for every accepted mhc the
    #    configurations are all 64-aligned h_blk from 64 to _h_blk_limits(mhc)[1], the mhc after
    #    the last one is refused by the module, and whatever hidden is asked for, the h_blk the
    #    host selects is one of the enumerated ones.
    mhcs = sorted({row[0] for row in rows})
    blocks_by_mhc = {}
    for mhc, h_blk, _declared, _scratch in rows:
        blocks_by_mhc.setdefault(mhc, []).append(h_blk)
    for mhc in mhcs:
        h_max = mix_kernel._h_blk_limits(mhc)[1]
        assert h_max >= align, f"mhc={mhc} is enumerated, but the kernel module allows no bwd h_blk for it"
        assert blocks_by_mhc[mhc] == list(range(align, h_max + 1, align)), (
            f"mhc={mhc}: the enumeration lists h_blk {blocks_by_mhc[mhc]}, the kernel module allows {list(range(align, h_max + 1, align))}"
        )
        for hidden in _ORACLE_HIDDENS:
            selected = mix_kernel._select_h_blk(hidden, h_max)
            assert selected in blocks_by_mhc[mhc], (
                f"mhc={mhc} hidden={hidden}: the host selects h_blk={selected}, which the enumeration does not cover"
            )
    max_mhc = _largest_accepted_mhc(mix_kernel)
    assert max_mhc == mhcs[-1], f"the largest mhc the kernel module accepts for bwd is {max_mhc}, the enumeration stopped at mhc={mhcs[-1]}"
    mix_kernel._check_ub_fits(max_mhc, align, is_bwd=True)
    try:
        mix_kernel._check_ub_fits(max_mhc + 1, align, is_bwd=True)
    except AssertionError:
        pass
    else:
        raise AssertionError(f"mhc={max_mhc + 1} passes the host-side UB check of the kernel module at h_blk={align}")

    # 2. The declared bytes of the program are the kernel module's formula, and the host estimate
    #    (declared + bound) fits the UB for every enumerated configuration.
    for mhc, h_blk, declared, _scratch in rows:
        assert declared + bound == mix_kernel._ub_bytes(mhc, h_blk, True), (
            f"mhc={mhc} h_blk={h_blk}: the program counts {declared} B of declared buffers, the kernel "
            f"module {mix_kernel._ub_bytes(mhc, h_blk, True) - bound} B"
        )
        assert declared + bound <= capacity, f"mhc={mhc} h_blk={h_blk}: the host estimate {declared + bound} B exceeds the UB"

    # 3. What the compiled kernel really needs: no configuration may exceed the UB, and the bound
    #    must cover the largest scratch.
    over = [row for row in rows if row[2] + row[3] > capacity]
    assert not over, (
        f"{len(over)} of {len(rows)} bwd configurations need more UB than one vector core has, for example "
        + "; ".join(f"mhc={m} h_blk={h}: {d} B + {s} B = {d + s} B" for m, h, d, s in over[:5])
        + f" > {capacity} B"
    )
    largest = max(rows, key=lambda row: row[3])
    assert largest[3] <= bound, (
        f"the compiler's planner needs {largest[3]} B of reduce scratch at mhc={largest[0]} h_blk={largest[1]}, "
        f"more than the {bound} B the host-side check reserves"
    )
    return {
        "configurations": len(rows),
        "max_mhc": mhcs[-1],
        "overflow": len(over),
        "largest_scratch": largest,
        "worst_total": max(rows, key=lambda row: row[2] + row[3]),
        "capacity": capacity,
        "bound": bound,
    }


def _format_enumeration(stats: dict) -> str:
    mhc, h_blk, _declared, scratch = stats["largest_scratch"]
    wm, wh, wd, ws = stats["worst_total"]
    return (
        f"{stats['configurations']} (mhc, h_blk) configurations for mhc 1..{stats['max_mhc']}, "
        f"{stats['overflow']} exceed the {stats['capacity']} B of one vector core; largest reduce "
        f"scratch {scratch} B at mhc={mhc} h_blk={h_blk} (bound {stats['bound']} B); largest total "
        f"{wd + ws} B at mhc={wm} h_blk={wh}"
    )


@pytest.mark.low_priority
def test_pre_apply_mix_bwd_scratch_enumeration(mix_kernel) -> None:
    try:
        stats = check_bwd_scratch_enumeration(mix_kernel)
    except _ScratchOracleUnavailable as error:
        pytest.skip(f"the compiler's reduce planner cannot be evaluated on this host: {error}")
    print(f"  {_format_enumeration(stats)}")


# ========== Sync event ids of the hand-written flags (PR review) ==========
# fwd and bwd are Expert mode: every cross-engine dependency is a hand-written T.set_flag /
# T.wait_flag. The compiler's padding helper copy_gm_to_ub (src/tl_templates/ascend/common.h)
# signals on HardEvent MTE2_V, MTE3_V and V_MTE2 with the FIXED event id 0 whenever a
# T.copy(..., pad_value=...) loads a region narrower than its UB tile: the last tile of a shape
# whose hidden is not a multiple of h_blk, or the single tile when hidden < h_blk. Before its DMA
# the helper fills the whole tile with Duplicate, and that fill waits for the previous MTE2 and
# MTE3 users of the tile through those three event-0 pairs. A hand-written flag on the same
# (direction, id) can be taken by the helper's wait instead of the hand-written wait, which then
# hangs -- whether that happens depends on the timing of the engines, so it does not show in
# every run. The hand-written flags therefore use event ids 2..7 only.
#   test_pre_apply_mix_sync_event_ids   compile-only: fwd and bwd for shapes with a tail tile and
#                                       without one; every SetFlag / WaitFlag in the kernel body
#                                       has to use an id in 2..7
#   test_pre_apply_mix_sync_stress      fwd and bwd repeatedly on tail-tile shapes with
#                                       alternating token counts, every result against the golden
# The helper's own flags are in the header, not in the generated code, so every flag in the
# kernel body is a hand-written one.

# hidden values compiled by the event-id check: a tail tile of width 1 (h_blk = 64, two tiles), a
# single tile narrower than h_blk (the padding helper runs on every load) and no tail (h_blk =
# 128, one tile); mhc = 4 like most cases. The ids do not depend on the shape, but the code
# generator writes them as different expressions of the loop variables per shape.
_EVENT_ID_HIDDENS = (65, 1, 128)
_EVENT_ID_RANGE = (2, 7)  # the ids the hand-written flags may use; 0 and 1 are the helper's
_FLAG_CALL = re.compile(r"AscendC::(SetFlag|WaitFlag)<AscendC::HardEvent::([A-Z0-9_]+)>\(")
_LOOP_HEAD = re.compile(r"for \(int32_t (\w+) = 0; \w+ < ([^;]+); \+\+\w+\)")
# A loop whose bound is not a constant (it depends on the token count) is scanned over this many
# values of its variable: the ids of the two-slot buffers repeat with period 4.
_LOOP_SCAN = 64


def _kernel_body(source: str, name: str) -> str:
    """The brace-balanced body of the one __global__ function of a generated kernel."""
    starts = [match.start() for match in re.finditer(r'extern "C" __global__ __aicore__ void \w+\(', source)]
    assert len(starts) == 1, f"{name}: expected one __global__ kernel function in the generated code, found {len(starts)}"
    opening = source.index("{", starts[0])
    depth = 0
    for pos in range(opening, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[opening : pos + 1]
    raise AssertionError(f"{name}: the kernel function body is not closed")


def _call_argument(text: str, start: int) -> str:
    """The argument of a call whose "(" ends right before `start`, up to its matching ")"."""
    depth = 0
    for pos in range(start, len(text)):
        if text[pos] == "(":
            depth += 1
        elif text[pos] == ")":
            if depth == 0:
                return text[start:pos]
            depth -= 1
    raise AssertionError(f"the call argument starting at offset {start} is not closed")


def _c_div(left: int, right: int) -> int:
    """C integer division: truncation toward zero."""
    quotient = abs(left) // abs(right)
    return quotient if (left >= 0) == (right >= 0) else -quotient


def _c_int(node: ast.AST, env: dict) -> int:
    """Evaluate an event id expression of the generated code: integer literals, the loop
    variables of `env`, + - * / % and parentheses, with C semantics for / and %."""
    if isinstance(node, ast.Expression):
        return _c_int(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        assert node.id in env, f"an event id expression uses the variable {node.id}, which is not a loop variable"
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _c_int(node.operand, env)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
        left, right = _c_int(node.left, env), _c_int(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Mod):  # C: the remainder has the sign of the dividend
            return left - right * _c_div(left, right)
        return _c_div(left, right)
    raise AssertionError(f"unsupported event id expression in the generated code: {ast.dump(node)}")


def _loop_ranges(body: str) -> dict:
    """{loop variable: the values it is scanned over}: 0..bound - 1 when the bound of the loop is
    an integer constant, 0.._LOOP_SCAN - 1 otherwise."""
    ranges = {}
    for match in _LOOP_HEAD.finditer(body):
        bound = match.group(2).strip()
        ranges[match.group(1)] = range(int(bound)) if bound.isdigit() else range(_LOOP_SCAN)
    return ranges


def _event_id_values(expr: str, loop_ranges: dict) -> set:
    """Every value an event id expression takes over the scanned loop variable values."""
    tree = ast.parse(expr.strip(), mode="eval")
    names = list(loop_ranges)
    return {_c_int(tree, dict(zip(names, values))) for values in itertools.product(*(loop_ranges[name] for name in names))}


def check_sync_event_ids(mix_kernel: ModuleType) -> list:
    """Compile fwd and bwd (no launch) for the hiddens of _EVENT_ID_HIDDENS, with the h_blk the
    host selects, and collect every SetFlag / WaitFlag of the kernel body as (kind, direction, id).

    Raises AssertionError when a flag uses an id outside _EVENT_ID_RANGE, or when a kernel body
    holds no flag of either kind (the check would then be vacuous). Returns
    [(direction, hidden, h_blk, sorted flags)].
    """
    num_vec_cores = mix_kernel._num_vec_cores(torch.device(_DEVICE))
    rows = []
    for hidden in _EVENT_ID_HIDDENS:
        fwd_limit, bwd_limit = mix_kernel._h_blk_limits(_MHC)
        for direction, get_kernel, h_blk in (
            ("fwd", mix_kernel._get_fwd_kernel, mix_kernel._select_h_blk(hidden, fwd_limit)),
            ("bwd", mix_kernel._get_bwd_kernel, mix_kernel._select_h_blk(hidden, bwd_limit)),
        ):
            source = get_kernel(_MHC, hidden, num_vec_cores).get_kernel_source()
            body = _kernel_body(source, f"{direction} hidden={hidden}")
            loop_ranges = _loop_ranges(body)
            flags = set()
            for match in _FLAG_CALL.finditer(body):
                for value in _event_id_values(_call_argument(body, match.end()), loop_ranges):
                    flags.add((match.group(1), match.group(2), value))
            kinds = {kind for kind, _direction, _id in flags}
            assert kinds == {"SetFlag", "WaitFlag"}, (
                f"{direction} hidden={hidden}: the kernel body holds {sorted(kinds)} flags, expected both kinds"
            )
            bad = sorted(flag for flag in flags if not _EVENT_ID_RANGE[0] <= flag[2] <= _EVENT_ID_RANGE[1])
            assert not bad, (
                f"{direction} hidden={hidden} h_blk={h_blk}: hand-written flags on event ids outside {_EVENT_ID_RANGE}: {bad}. "
                "Event ids 0 and 1 are what the compiler's padding helper copy_gm_to_ub signals on (MTE2_V, MTE3_V, V_MTE2)"
            )
            rows.append((direction, hidden, h_blk, sorted(flags)))
    return rows


# Compiling the six kernels takes about 30 s with a cold kernel cache; inside a full run the
# kernels of hidden 65 and 1 are already in the session's cache (L1 tail_1_small and edge_h1),
# which leaves about 10 s. That is the range of the per-PR cases, so it is one of them.
def test_pre_apply_mix_sync_event_ids(mix_kernel, isolated_kernel_cache) -> None:
    for direction, hidden, h_blk, flags in check_sync_event_ids(mix_kernel):
        ids = sorted({event_id for _kind, _direction, event_id in flags})
        print(f"  {direction} hidden={hidden} h_blk={h_blk}: {len(flags)} (kind, direction, id) flags, event ids {ids}")


# ========== Sync stress: repeated fwd / bwd on shapes with a clipped tail tile ==========
# The event-id conflict described above is a timing problem: whether the helper's wait takes the
# token of a hand-written flag depends on how far the MTE2 and V engines have run relative to
# each other, so one call can pass and the next hang. These cases call fwd and bwd
# _SYNC_STRESS_ROUNDS times in a row on shapes whose tail tile goes through the helper, with the
# token count cycling through _SYNC_STRESS_TOKENS so that the number of units per core and the
# place of the tail tile in the pipeline change from call to call; every result is compared with
# the golden and every round is timed against the sentinel budget. A hung kernel blocks
# torch.npu.synchronize() for good, so the budget alone could not end the wait: the loop runs in
# a child process that is ended after _SYNC_STRESS_TIMEOUT_S.

# (name, mhc, hidden, tags)
_SYNC_STRESS_CASES = [
    ("sync_stress_mhc4_h65", 4, 65, ["D-SHAPE-TAIL-1", "D-PARAM-hidden"]),
    ("sync_stress_mhc4_h63", 4, 63, ["D-SHAPE-EDGE"]),
    ("sync_stress_mhc4_h1", 4, 1, ["D-SHAPE-EDGE", "D-PARAM-hidden"]),
]
_SYNC_STRESS_ROUNDS = 100
# Token counts that straddle the vector-core count of the device (c) and its multiples -- with
# c - 1 / c / c + 1 tokens one core has none, every core one, one core two -- up to a call with
# many units per core.
_SYNC_STRESS_BIG_N = 1000
_SYNC_STRESS_TIMEOUT_S = 300.0  # hard limit of one child process: two kernel compilations and the loop


def _sync_stress_tokens(num_vec_cores: int) -> tuple:
    c = num_vec_cores
    return (1, 2, 3, c - 1, c, c + 1, 2 * c - 1, 2 * c, 2 * c + 1, _SYNC_STRESS_BIG_N)


def run_sync_stress(mix_kernel: ModuleType, mhc: int, hidden: int) -> int:
    """The stress loop itself; it runs in the child process started by check_sync_stress. fwd and
    bwd on (mhc, hidden) for _SYNC_STRESS_ROUNDS rounds, each round with the next token count of
    the cycle, every round compared with the golden (run_case) and timed against the sentinel
    budget. Returns the number of kernel calls; raises AssertionError on a mismatch or a round
    over the budget."""
    tokens = _sync_stress_tokens(mix_kernel._num_vec_cores(torch.device(_DEVICE)))
    for round_index in range(_SYNC_STRESS_ROUNDS):
        n = tokens[round_index % len(tokens)]
        case = generate_pre_apply_mix_test_data(n, mhc, hidden)
        stats, elapsed = _timed_call(functools.partial(run_case, mix_kernel, *case))
        assert elapsed < _SENTINEL_TIMEOUT_S, (
            f"round {round_index} (n={n}, mhc={mhc}, hidden={hidden}) took {elapsed:.1f} s (budget {_SENTINEL_TIMEOUT_S:.0f} s)"
        )
        print(f"  round {round_index:3d} n={n}: {elapsed * 1e3:.1f} ms | {_format_stats(stats)}", flush=True)
    return 2 * _SYNC_STRESS_ROUNDS


def check_sync_stress(mhc: int, hidden: int) -> str:
    """Run the stress loop for (mhc, hidden) in a child process and return its last output line.

    The child is this file started with --stress-worker, so it loads the same kernel module; it
    inherits the kernel cache directory of this process through TILELANG_CACHE_DIR. A round that
    hangs ends with an AssertionError naming the last output of the child, a mismatch with the
    child's traceback.
    """
    import tilelang.cache

    command = [sys.executable, str(Path(__file__).resolve()), "--stress-worker", str(mhc), str(hidden)]
    env = {**os.environ, "TILELANG_CACHE_DIR": str(tilelang.cache.get_cache_dir())}
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=_SYNC_STRESS_TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired as error:
        output = error.stdout if isinstance(error.stdout, str) else (error.stdout or b"").decode(errors="replace")
        raise AssertionError(
            f"the sync stress loop for mhc={mhc} hidden={hidden} did not finish within {_SYNC_STRESS_TIMEOUT_S:.0f} s: "
            f"a kernel call hung. Last output of the child:\n{output[-2000:]}"
        ) from error
    except subprocess.CalledProcessError as error:
        raise AssertionError(
            f"the sync stress loop for mhc={mhc} hidden={hidden} failed; the child's stderr:\n{(error.stderr or '')[-3000:]}"
        ) from error
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"the sync stress child for mhc={mhc} hidden={hidden} printed nothing"
    return lines[-1]


@pytest.mark.low_priority
@pytest.mark.parametrize(
    ("name", "mhc", "hidden"),
    [(case[0], case[1], case[2]) for case in _SYNC_STRESS_CASES],
    ids=[case[0] for case in _SYNC_STRESS_CASES],
)
def test_pre_apply_mix_sync_stress(name: str, mhc: int, hidden: int, isolated_kernel_cache) -> None:
    print(f"  {name}: {check_sync_stress(mhc, hidden)}")


# ========== Boundary: legal special values (NaN / Inf positions, then tolerance) ==========


def _special_inputs(kind: str, n: int = 64, mhc: int = 4, h: int = 1024) -> tuple:
    """Inputs for one special-value case; the sparse special values sit at fixed positions and
    every other element stays finite, so each case has both special and finite values."""
    x, mix, o_grad = generate_pre_apply_mix_test_data(n, mhc, h)
    x_grad0 = torch.randn(n, mhc, h, dtype=torch.bfloat16, device=_DEVICE)
    if kind == "zero_o_grad":
        o_grad = torch.zeros_like(o_grad)
    elif kind == "zero_mix":
        mix = torch.zeros_like(mix)
    elif kind == "signed_zero":
        x = torch.zeros_like(x)
        x[..., 1::2] = -0.0
        o_grad = torch.zeros_like(o_grad)
        o_grad[:, 1::2] = -0.0
    elif kind in ("inf", "nan", "dbound"):
        big16 = torch.finfo(torch.bfloat16).max
        big32 = torch.finfo(torch.float32).max
        tiny16 = torch.finfo(torch.bfloat16).tiny
        tiny32 = torch.finfo(torch.float32).tiny
        if kind == "inf":
            x[0, 0, 0], x[0, 1, 1] = big16, -big16  # +-bf16 max: overflow only through products
            o_grad[0, 0], o_grad[1, 1] = big16, -big16
            mix[0, 0], mix[1, 1] = big32, -big32
        elif kind == "nan":
            x[0, 0, 0], o_grad[0, 0], mix[0, 0] = float("nan"), float("nan"), float("nan")
            x[1, 1, 1], o_grad[2, 2] = float("nan"), float("nan")
        else:
            x[0, 0, 0], x[0, 1, 1] = tiny16, -tiny16
            x[2, 2, 2], x[3, 3, 3] = big16, -big16
            o_grad[0, 0], o_grad[1, 1] = tiny16, big16
            mix[0, 0], mix[1, 1] = tiny32, big32
    return x, mix, o_grad, x_grad0


_BOUNDARY_CASES = [
    ("zero_o_grad", ["D-SPECIAL-ZERO"]),
    ("zero_mix", ["D-SPECIAL-ZERO"]),
    ("signed_zero", ["D-SPECIAL-ZERO"]),
    ("inf", ["D-SPECIAL-INF"]),
    ("nan", ["D-SPECIAL-NAN"]),
    ("dbound", ["D-SPECIAL-DBOUND"]),
]
_BOUNDARY_SMOKE = frozenset({"zero_o_grad", "nan"})


def run_boundary_case(mix_kernel: ModuleType, name: str) -> list:
    """bwd with a non-zero x_grad initial value plus fwd on special inputs."""
    x, mix, o_grad, x_grad0 = _special_inputs(name)
    o_ref, x_grad_ref, mix_grad_ref = golden_pre_apply_mix(x, mix, o_grad, x_grad0)

    o = torch.empty(x.shape[0], x.shape[2], dtype=torch.bfloat16, device=_DEVICE)
    mix_kernel.mhc_pre_apply_mix_fwd(x, mix, o)
    x_grad = x_grad0.clone()
    mix_grad = mix_kernel.mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad)
    torch.npu.synchronize()
    if name == "zero_o_grad":  # nothing flows into x_grad, and mix_grad is an exact zero
        assert torch.equal(x_grad, x_grad0), "x_grad must stay untouched when o_grad is all zero"
        assert (mix_grad == 0).all(), "mix_grad must be exactly zero when o_grad is all zero"
    elif name == "zero_mix":  # nothing flows into o or x_grad
        assert (o == 0).all(), "o must be exactly zero when mix is all zero"
        assert torch.equal(x_grad, x_grad0), "x_grad must stay untouched when mix is all zero"
    return check_special_outputs(
        {"o": o, "x_grad": x_grad, "mix_grad": mix_grad},
        {"o": o_ref, "x_grad": x_grad_ref, "mix_grad": mix_grad_ref},
    )


def _boundary_params() -> list:
    params = []
    for name, _tags in _BOUNDARY_CASES:
        marks = () if name in _BOUNDARY_SMOKE else pytest.mark.low_priority
        params.append(pytest.param(name, id=name, marks=marks))
    return params


@pytest.mark.parametrize("name", _boundary_params())
def test_pre_apply_mix_boundary(name: str, mix_kernel, isolated_kernel_cache) -> None:
    stats = run_boundary_case(mix_kernel, name)
    print(f"  {name}: {_format_stats(stats)}")


# Coverage summary of the cases above (the checker takes the larger of this and the tag counts).
# No dimension is exempt: the operator is a floating-point Reduction with tiling. The sync stress
# cases count like L1 cases (fwd and bwd on bf16 / fp32 data); the compile-only checks
# (bwd_scratch_bound, bwd_scratch_enumeration, sync_event_ids) launch nothing and are not counted.
COVERAGE_MANIFEST = {
    "D-DTYPE-bf16": 45,
    "D-DTYPE-fp32": 45,
    "D-PARAM-direction": 45,
    "D-PARAM-mhc": 9,
    "D-PARAM-hidden": 18,
    "D-SHAPE-ALIGNED": 7,
    "D-SHAPE-TAIL-1": 4,
    "D-SHAPE-TAIL-MID": 1,
    "D-SHAPE-PRIME": 2,
    "D-SHAPE-EDGE": 5,
    "D-VALRANGE-S": 1,
    "D-VALRANGE-M": 1,
    "D-VALRANGE-L": 1,
    "D-VALRANGE-ASYM": 1,
    "D-SPECIAL-INF": 1,
    "D-SPECIAL-NAN": 1,
    "D-SPECIAL-ZERO": 3,
    "D-SPECIAL-DBOUND": 1,
    "D-EXC-DTYPE": 6,
    "D-EXC-SHAPE": 19,
}
COVERAGE_NA = {}


# ========== Layered runners for the stand-alone --level mode ==========


def _report(level: str, tag: str, fn, *args, detail=None) -> bool:
    """Run one case; print the layer marker and keep going after a failure. `detail` turns the
    result into the text after the marker (default: the accuracy stats of a list result)."""
    try:
        result = fn(*args)
    except Exception as error:  # noqa: BLE001 - report the case and continue with the next one
        print(f"[PRECISION_FAIL] {level} {tag}: {error}")
        return False
    if detail is not None:
        text = detail(result)
    else:
        text = f": {_format_stats(result)}" if isinstance(result, list) else ""
    print(f"[PRECISION_PASS] {level} {tag}{text}")
    return True


def run_l0(mix_kernel: ModuleType) -> bool:
    ok = True
    for n0, n1, h in _grid_cases():
        ok &= _report("l0", f"grid n0={n0} n1={n1} h={h}", run_grid_case, mix_kernel, n0 * n1, h)
    for n, h in _ACCUMULATE_CASES:
        ok &= _report("l0", f"x_grad_accumulate n={n} h={h}", run_accumulate_case, mix_kernel, n, h)
    ok &= _report("l0", "return_contract n=1024 h=4096", run_return_contract_case, mix_kernel)
    for direction, n, h in _SENTINEL_CASES:
        ok &= _report(
            "l0",
            f"perf_sentinel {direction} n={n} h={h}",
            run_sentinel_case,
            mix_kernel,
            direction,
            n,
            h,
        )
    return ok


def run_l1(mix_kernel: ModuleType) -> bool:
    ok = True
    for case in _L1_CASES:
        name, n, mhc, h = case[:4]
        ok &= _report("l1", f"{name} n={n} mhc={mhc} h={h}", run_l1_case, mix_kernel, case)
    ok &= _report_scratch_bound(mix_kernel)
    ok &= _report_scratch_enumeration(mix_kernel)
    ok &= _report_sync_event_ids(mix_kernel)
    for name, mhc, hidden, _tags in _SYNC_STRESS_CASES:
        ok &= _report("l1", f"{name} mhc={mhc} h={hidden}", check_sync_stress, mhc, hidden, detail=lambda summary: f": {summary}")
    return ok


def _report_sync_event_ids(mix_kernel: ModuleType) -> bool:
    """The event ids of the hand-written flags; blocking like the other L1 cases."""
    try:
        rows = check_sync_event_ids(mix_kernel)
    except Exception as error:  # noqa: BLE001 - report the case and continue
        print(f"[PRECISION_FAIL] l1 sync_event_ids: {error}")
        return False
    summary = "; ".join(
        f"{direction} hidden={hidden} h_blk={h_blk} ids {sorted({event_id for _kind, _direction, event_id in flags})}"
        for direction, hidden, h_blk, flags in rows
    )
    print(f"[PRECISION_PASS] l1 sync_event_ids: {summary}")
    return True


def _report_scratch_bound(mix_kernel: ModuleType) -> bool:
    """The scratch cross-check of the bwd UB budget; blocking like the other L1 cases."""
    try:
        rows = check_bwd_reduce_scratch(mix_kernel)
    except Exception as error:  # noqa: BLE001 - report the case and continue
        print(f"[PRECISION_FAIL] l1 bwd_scratch_bound: {error}")
        return False
    mhc, h_blk, scratch = max(rows, key=lambda row: row[2])[:3]
    print(
        f"[PRECISION_PASS] l1 bwd_scratch_bound: {len(rows)} (mhc, h_blk) pairs compiled, largest reduce "
        f"scratch {scratch} B at mhc={mhc} h_blk={h_blk} (bound {mix_kernel._BWD_REDUCE_SCRATCH} B)"
    )
    return True


def _report_scratch_enumeration(mix_kernel: ModuleType) -> bool:
    """The complete planner evaluation of the bwd UB budget; blocking like the other L1 cases.
    Without a C++ compiler on the host it is skipped ([SKIP], not part of the exit code)."""
    try:
        stats = check_bwd_scratch_enumeration(mix_kernel)
    except _ScratchOracleUnavailable as error:
        print(f"[SKIP] l1 bwd_scratch_enumeration: {error}")
        return True
    except Exception as error:  # noqa: BLE001 - report the case and continue
        print(f"[PRECISION_FAIL] l1 bwd_scratch_enumeration: {error}")
        return False
    print(f"[PRECISION_PASS] l1 bwd_scratch_enumeration: {_format_enumeration(stats)}")
    return True


def run_l2(mix_kernel: ModuleType) -> None:
    """Negative tests: an illegal input that is rejected (any exception) is a PASS; an illegal
    input that is silently accepted is a WARN. Not part of the exit code."""
    for name, _tags, fn in _build_l2_cases(mix_kernel):
        try:
            fn()
        except Exception as error:  # noqa: BLE001 - the point of the case is the rejection
            reason = str(error).splitlines()[0] if str(error) else type(error).__name__
            print(f"[BOUNDARY_PASS] l2 {name}: rejected ({type(error).__name__}: {reason[:90]})")
            continue
        print(f"[BOUNDARY_WARN] l2 {name}: illegal input was silently accepted")
    # The UB rejections are stricter than "any exception": see check_ub_rejection.
    for name, mhc, hidden, _tags in _ub_reject_cases():
        try:
            message = check_ub_rejection(mix_kernel, mhc, hidden)
        except Exception as error:  # noqa: BLE001 - record the case and continue
            print(f"[BOUNDARY_WARN] l2 {name}: {error}")
            continue
        print(f"[BOUNDARY_PASS] l2 {name}: refused before compile ({message[:100]})")


def run_boundary(mix_kernel: ModuleType) -> None:
    """Special-value tests: compared against the golden; a mismatch is a WARN, not an exit code."""
    for name, _tags in _BOUNDARY_CASES:
        try:
            stats = run_boundary_case(mix_kernel, name)
        except Exception as error:  # noqa: BLE001 - record the case and continue
            print(f"[BOUNDARY_WARN] boundary {name}: {error}")
            continue
        print(f"[BOUNDARY_PASS] boundary {name}: {_format_stats(stats)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="pre_apply_mix layered accuracy tests")
    parser.add_argument("--level", default="l0", choices=["l0", "l1", "l2", "boundary", "all"])
    # Internal: the child process of check_sync_stress runs the stress loop for one shape.
    parser.add_argument("--stress-worker", nargs=2, type=int, metavar=("MHC", "HIDDEN"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.stress_worker is not None:
        mhc, hidden = args.stress_worker
        calls = run_sync_stress(_load_kernel_module(), mhc, hidden)
        print(
            f"sync stress mhc={mhc} hidden={hidden}: {calls} kernel calls in {_SYNC_STRESS_ROUNDS} rounds, every result matches the golden"
        )
        sys.exit(0)

    import tilelang

    tilelang.disable_cache()  # compile afresh: stale artifacts must not hide a regression

    mix_kernel = _load_kernel_module()
    blocking_ok = True  # only L0 / L1 decide the exit code
    if args.level in ("l0", "all"):
        blocking_ok &= run_l0(mix_kernel)
    if args.level in ("l1", "all"):
        blocking_ok &= run_l1(mix_kernel)
    if args.level in ("l2", "all"):
        run_l2(mix_kernel)
    if args.level in ("boundary", "all"):
        run_boundary(mix_kernel)

    if blocking_ok:
        print("Test Passed!")
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
