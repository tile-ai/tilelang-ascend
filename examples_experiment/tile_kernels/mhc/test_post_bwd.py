"""post_bwd accuracy tests.

Layers (DESIGN.md section 9, revision 1):
  L0        the L0 gate plan of DESIGN.md section 9.2: the golden self-check, smoke shapes, the
            TileKernels test grid (n0 in {1, 2} x n1 = 4096 x h in {1280, 2560, 5120, 7168}),
            the return-value contract (checked on every case) and the performance sentinels
  L1        functional: every tiling path of the kernel (one tile, several tiles, tails of 1 /
            half a tile / a prime remainder, hidden < 64), a single token, mhc != 4, a 2D leading
            dimension, n larger than the grid and the four value ranges
  L2        negative: wrong dtype, mismatched / empty shapes, non-contiguous tensors and a tensor
            on another device must be rejected by the host entry point
  Boundary  legal special values: all-zero d_o, all-zero weights, signed zeros, Inf, NaN and the
            bf16 / fp32 dtype bounds

The file is both a Pytest module and a stand-alone layered runner. CI runs it through
ci/operator_test_manifest.yaml; every test_* function raises AssertionError when the accuracy
is not met. Stand-alone:
    python examples/tile_kernels/mhc/test_post_bwd.py --level l0|l1|l2|boundary|all
L0 / L1 print [PRECISION_PASS] / [PRECISION_FAIL] and decide the exit code; L2 and Boundary
print [BOUNDARY_PASS] / [BOUNDARY_WARN] and are only recorded.

Golden (DESIGN.md section 9.1, revision 1): all inputs are drawn on the CPU with
torch.manual_seed(0) (x / residual / d_o = randn bfloat16, post_layer_mix / comb_res_mix =
randn float32), the reference is the float64 torch.autograd.backward of the mhc_post_ref
forward (golden_post_bwd), cast to the output dtype before the comparison; a direct-formula
float64 golden (golden_post_bwd_direct64) is used for the golden self-check. The run path is
H2D -> kernel -> D2H only, no NPU aclnn operator.

Accuracy (DESIGN.md section 9.3): every output has to pass the original TileKernels test
tolerance (bfloat16 default assert_close: atol=1e-5, rtol=1.6e-2; float32: atol=1e-4,
rtol=1e-4) and the mixed-tolerance check |actual - golden| <= atol + rtol * |golden|
element-wise with matched_ratio >= 1.0 and max_abs_error <= the per-dtype cap.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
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

# DESIGN.md section 9.2: the smoke shapes and the original TileKernels test grid.
_SMOKE_CASES = ((1, 8, 1280), (1, 5, 2560), (1, 1, 5120), (1, 3, 7168))
_GRID_N0 = (1, 2)
_GRID_N1 = 4096
_GRID_H = (1280, 2560, 5120, 7168)

# DESIGN.md section 9.2: golden self-check shapes (the first two never call the kernel, the
# third one runs the kernel against the section 9.1 golden with the original assert_close).
_SELFCHECK_SHAPES = ((1, 8, 320), (1, 4, 1024))
_SELFCHECK_KERNEL_SHAPE = (1, 4096, 7168)

# DESIGN.md section 9.2 / 9.4: wall-clock budget of one case, in seconds.
_SELFCHECK_TIMEOUT_S = 60.0
_SMOKE_TIMEOUT_S = 60.0
_GRID_TIMEOUT_S = 180.0
_SENTINEL_TIMEOUT_S = 180.0
_SENTINEL_CASES = ((2, 4096, 7168), (2, 4096, 2560))

# DESIGN.md section 9.3: dtype -> (atol, rtol, max_abs_error_limit, required_matched_ratio).
_PRECISION = {
    "bfloat16": (1e-5, 1.6e-2, 2.5e-1, 1.0),
    "float32": (1e-4, 1e-4, 1e-1, 1.0),
}
# The max_abs_error_limit above is "atol + rtol * |golden|" evaluated at the largest magnitude
# the DESIGN assumed for that output (bf16: 32, fp32: 400). When a case produces larger values
# the same formula is evaluated at the observed maximum instead (DESIGN.md section 9.3);
# atol, rtol and required_matched_ratio never change.
_ASSUMED_MAX_ABS = {"bfloat16": 32.0, "float32": 400.0}
# The tolerance of the original TileKernels test tests/mhc/test_post.py.
_ASSERT_CLOSE_KWARGS = {
    "bfloat16": {"atol": 1e-5, "rtol": 1.6e-2},
    "float32": {"atol": 1e-4, "rtol": 1e-4},
}

# Output order and dtypes (DESIGN.md section 9.1).
_OUT_NAMES = ("d_x", "d_residual", "d_post_layer_mix", "d_comb_res_mix")
_OUT_DTYPES = (torch.bfloat16, torch.bfloat16, torch.float32, torch.float32)


def _load_kernel_module() -> ModuleType:
    source = Path(__file__).with_name("post_bwd_kernel.py")
    spec = importlib.util.spec_from_file_location("_post_bwd_kernel_for_test", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the kernel module: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def post_bwd_kernel() -> ModuleType:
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


# ========== Golden reference and data (DESIGN.md section 9.1, revision 1) ==========


def generate_post_bwd_test_data(n0: int, n1: int, h: int, mhc: int = _MHC) -> tuple:
    """CPU test tensors with the distribution of the original test (seed 0):
    x (n0, n1, h) bf16, residual / d_o (n0, n1, mhc, h) bf16,
    post_layer_mix (n0, n1, mhc, 1) fp32, comb_res_mix (n0, n1, mhc, mhc) fp32."""
    torch.manual_seed(0)
    x = torch.randn((n0, n1, h), dtype=torch.bfloat16)
    residual = torch.randn((n0, n1, mhc, h), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((n0, n1, mhc, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((n0, n1, mhc, mhc), dtype=torch.float32)
    d_o = torch.randn((n0, n1, mhc, h), dtype=torch.bfloat16)
    return x, residual, post_layer_mix, comb_res_mix, d_o


def mhc_post_ref(x, residual, post_layer_mix, comb_res_mix):
    """TileKernels tile_kernels/torch/mhc.py::mhc_post_ref (the fp32 forward the original
    test differentiates; kept for traceability, the revision 1 golden inlines it in fp64)."""
    term2 = torch.einsum("abmn,abmc->abnc", comb_res_mix, residual.float())
    return (x.float().unsqueeze(-2) * post_layer_mix + term2).bfloat16()


def _golden_post_bwd_f64(x, residual, post_layer_mix, comb_res_mix, d_o) -> tuple:
    """Float64 autograd of the forward; returns the raw fp64 gradients (before casting)."""
    x_ref = x.double().clone().requires_grad_()
    res_ref = residual.double().clone().requires_grad_()
    post_ref = post_layer_mix.double().clone().requires_grad_()
    comb_ref = comb_res_mix.double().clone().requires_grad_()
    out_ref = torch.einsum("abmn,abmc->abnc", comb_ref, res_ref) + x_ref.unsqueeze(-2) * post_ref
    torch.autograd.backward([out_ref], [d_o.double()])
    assert x_ref.grad is not None
    assert res_ref.grad is not None
    assert post_ref.grad is not None
    assert comb_ref.grad is not None
    return x_ref.grad, res_ref.grad, post_ref.grad, comb_ref.grad


def _golden_post_bwd_direct64_f64(x, residual, post_layer_mix, comb_res_mix, d_o) -> tuple:
    """Direct formula of DESIGN.md section 1.3 in float64; returns the raw fp64 gradients."""
    post, comb, do, res, xd = (t.double() for t in (post_layer_mix, comb_res_mix, d_o, residual, x))
    d_x = (post * do).sum(dim=2)  # sum_mo post[mo] * d_o[mo, h]
    d_residual = torch.einsum("abio,aboh->abih", comb, do)  # sum_mo comb[mi, mo] * d_o[mo, h]
    d_post = torch.einsum("aboh,abh->abo", do, xd).unsqueeze(-1)  # sum_h d_o[mo, h] * x[h]
    d_comb = torch.einsum("abih,aboh->abio", res, do)  # sum_h residual[mi, h] * d_o[mo, h]
    return d_x, d_residual, d_post, d_comb


def _cast_outputs(grads: tuple) -> tuple:
    return tuple(g.to(dtype) for g, dtype in zip(grads, _OUT_DTYPES))


def golden_post_bwd(x, residual, post_layer_mix, comb_res_mix, d_o) -> tuple:
    """Return (d_x, d_residual, d_post_layer_mix, d_comb_res_mix) on the CPU, dtype = kernel
    output dtype (DESIGN.md section 9.1, revision 1)."""
    return _cast_outputs(_golden_post_bwd_f64(x, residual, post_layer_mix, comb_res_mix, d_o))


def golden_post_bwd_direct64(x, residual, post_layer_mix, comb_res_mix, d_o) -> tuple:
    """Direct-formula float64 golden, used by the golden self-check (DESIGN.md section 9.1)."""
    return _cast_outputs(_golden_post_bwd_direct64_f64(x, residual, post_layer_mix, comb_res_mix, d_o))


# Per-shape cache: the fp64 golden is expensive on the largest shapes and the grid / sentinel
# cases share shapes (and the seed-0 data is deterministic), so compute each shape once.
_case_cache: dict[tuple[int, int, int, int, str], tuple] = {}


def _get_case_data(n0: int, n1: int, h: int, mhc: int = _MHC, kind: str = "std") -> tuple:
    """Return (inputs_cpu, golden) for one shape and data kind, cached across cases."""
    key = (n0, n1, h, mhc, kind)
    if key not in _case_cache:
        if kind == "std":
            inputs = generate_post_bwd_test_data(n0, n1, h, mhc)
        else:
            inputs = generate_valrange_test_data(kind, n0, n1, h, mhc)
        _case_cache[key] = (inputs, golden_post_bwd(*inputs))
    return _case_cache[key]


# ========== Accuracy checks ==========


def _precision_of(dtype: torch.dtype) -> tuple:
    return _PRECISION[str(dtype).replace("torch.", "")]


def _max_abs_error_limit(golden: torch.Tensor) -> float:
    atol, rtol, table_limit, _ = _precision_of(golden.dtype)
    largest = golden.detach().abs().max().item()
    if largest <= _ASSUMED_MAX_ABS[str(golden.dtype).replace("torch.", "")]:
        return table_limit
    return math.ceil((atol + rtol * largest) * 10) / 10


def _precision_stats(actual: torch.Tensor, golden: torch.Tensor) -> tuple:
    """(passed, matched_ratio, max_abs_error, max_err_ratio) for one output.

    max_err_ratio is max over the elements of |actual - golden| / (atol + rtol * |golden|), the
    margin metric of DESIGN.md section 9.3 (it must stay below 0.5 on the acceptance shapes).
    """
    a, g = actual.detach().float(), golden.detach().float()
    atol, rtol, _, required_ratio = _precision_of(golden.dtype)
    abs_err = (a - g).abs()
    bound = atol + rtol * g.abs()
    # matched_ratio is "passed elements / total elements" (DESIGN.md section 9.3), so it is an
    # exact integer count divided by the element count.
    matched = (abs_err <= bound).sum().item()
    matched_ratio = matched / abs_err.numel()
    max_abs_error = abs_err.max().item()
    max_err_ratio = (abs_err / bound).max().item()
    passed = matched_ratio >= required_ratio and max_abs_error <= _max_abs_error_limit(golden)
    return passed, matched_ratio, max_abs_error, max_err_ratio


def check_precision(actual: torch.Tensor, golden: torch.Tensor) -> tuple:
    """Mixed tolerance; return (passed, matched_ratio, max_abs_error) for one output."""
    passed, matched_ratio, max_abs_error, _ = _precision_stats(actual, golden)
    return passed, matched_ratio, max_abs_error


def _check_finite(actual: torch.Tensor, golden: torch.Tensor, name: str) -> tuple:
    """assert_close plus the mixed tolerance; returns (matched_ratio, max_abs_error, max_err_ratio)."""
    torch.testing.assert_close(actual, golden, **_ASSERT_CLOSE_KWARGS[str(golden.dtype).replace("torch.", "")])
    passed, matched_ratio, max_abs_error, max_err_ratio = _precision_stats(actual, golden)
    assert passed, (
        f"{name}: mixed tolerance not met (matched_ratio={matched_ratio:.6f}, "
        f"max_abs_error={max_abs_error:.3e}, limit={_max_abs_error_limit(golden)})"
    )
    return matched_ratio, max_abs_error, max_err_ratio


def check_outputs(outputs: dict, references: dict) -> list:
    """assert_close plus the mixed tolerance on every output.

    Returns [(name, matched_ratio, max_abs_error, max_err_ratio)] and raises AssertionError
    when any output fails either check.
    """
    stats = []
    for name, actual in outputs.items():
        stats.append((name, *_check_finite(actual, references[name], name)))
    return stats


def _format_stats(stats: list) -> str:
    return " ".join(
        f"{name} matched_ratio={ratio:.4f} max_abs={err:.3e} err/bound={ratio_bound:.3f}" for name, ratio, err, ratio_bound in stats
    )


def _check_return_contract(
    outputs: tuple,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> None:
    assert isinstance(outputs, tuple) and len(outputs) == 4, "bwd must return a 4-tuple"
    d_x, d_residual, d_post_layer_mix, d_comb_res_mix = outputs
    for out, ref, dtype, name in (
        (d_x, x, torch.bfloat16, "d_x"),
        (d_residual, residual, torch.bfloat16, "d_residual"),
        (d_post_layer_mix, post_layer_mix, torch.float32, "d_post_layer_mix"),
        (d_comb_res_mix, comb_res_mix, torch.float32, "d_comb_res_mix"),
    ):
        assert isinstance(out, torch.Tensor), f"{name} must be a tensor"
        assert out.dtype == dtype, f"{name} must be {dtype}, got {out.dtype}"
        assert tuple(out.shape) == tuple(ref.shape), f"{name} must have shape {tuple(ref.shape)}, got {tuple(out.shape)}"
        assert out.data_ptr() != ref.data_ptr(), f"{name} must be a new tensor, not an alias of its input"
    assert d_x.data_ptr() != d_residual.data_ptr(), "the outputs must not share storage"


def _timed_call(fn) -> tuple:
    torch.npu.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.npu.synchronize()
    return result, time.perf_counter() - start


# ========== L0 cases (DESIGN.md section 9.2); each raises AssertionError on a mismatch ==========


def _assert_fp64_close(actual: torch.Tensor, golden: torch.Tensor, label: str, rtol: float = 1e-12) -> float:
    """Element-wise relative error check on raw float64 gradients; returns the max relative error."""
    diff = (actual - golden).abs()
    tol = rtol * golden.abs()
    ok = (diff <= tol) | (diff == 0)
    assert ok.all(), (
        f"{label}: fp64 self-check mismatch (max_abs={diff.max().item():.3e}, "
        f"max_rel={(diff / golden.abs().clamp_min(1e-300)).max().item():.3e})"
    )
    return (diff / golden.abs().clamp_min(1e-300)).max().item()


def run_golden_selfcheck(kernel: ModuleType) -> list:
    """DESIGN.md section 9.2 `l0_golden_selfcheck`.

    1. On the two small shapes (no kernel call) the fp64 autograd golden and the fp64 direct
       formula golden must agree element-wise with relative error <= 1e-12 before casting.
    2. The comb index order check: transposing the last two dims of comb must change
       d_residual and leave d_x / d_post / d_comb untouched.
    3. On (1, 4096, 7168) the kernel output must match the section 9.1 fp64 golden under the
       original assert_close and the mixed tolerance.
    """
    start = time.perf_counter()

    for n0, n1, h in _SELFCHECK_SHAPES:
        inputs = generate_post_bwd_test_data(n0, n1, h, _MHC)
        auto = _golden_post_bwd_f64(*inputs)
        direct = _golden_post_bwd_direct64_f64(*inputs)
        for name, av, dv in zip(_OUT_NAMES, auto, direct):
            max_rel = _assert_fp64_close(av, dv, f"golden self-check n={n0 * n1} h={h} {name}")
            print(f"  self-check n={n0 * n1} h={h} {name}: fp64 max_rel={max_rel:.3e}")

    # comb is indexed [mi, mo]: swapping its last two dims must only change d_residual.
    n0, n1, h = _SELFCHECK_SHAPES[0]
    x, residual, post, comb, d_o = generate_post_bwd_test_data(n0, n1, h, _MHC)
    base = _golden_post_bwd_direct64_f64(x, residual, post, comb, d_o)
    swapped = _golden_post_bwd_direct64_f64(x, residual, post, comb.transpose(-1, -2).contiguous(), d_o)
    for name, b, s in zip(_OUT_NAMES, base, swapped):
        if name == "d_residual":
            assert not torch.equal(b, s), "comb index order check: d_residual must change when comb is transposed"
            assert (b - s).abs().max().item() > 1e-3, "comb index order check: d_residual change is too small"
        else:
            assert torch.equal(b, s), f"comb index order check: {name} must not depend on comb"
    print("  self-check comb index order [mi, mo]: d_residual changes, d_x / d_post / d_comb unchanged")

    stats = run_case(kernel, *_SELFCHECK_KERNEL_SHAPE)
    elapsed = time.perf_counter() - start
    assert elapsed < _SELFCHECK_TIMEOUT_S, f"golden self-check took {elapsed:.1f} s (budget {_SELFCHECK_TIMEOUT_S:.0f} s)"
    kn0, kn1, kh = _SELFCHECK_KERNEL_SHAPE
    print(f"  self-check kernel n={kn0 * kn1} h={kh}: {_format_stats(stats)}")
    return stats


def run_case(
    kernel: ModuleType,
    n0: int,
    n1: int,
    h: int,
    mhc: int = _MHC,
    budget_s: float | None = None,
    kind: str = "std",
    lead_2d: bool = False,
) -> list:
    """Golden on the CPU (fp64), inputs moved to the NPU, kernel run, outputs moved back and
    compared on every one of the four gradients.

    kind selects the data distribution ("std" or a value range). With lead_2d the kernel gets
    x as (n, hidden) and the other inputs as (n, ...) -- the entry point flattens any leading
    dimensions -- while the golden is computed on the equivalent (1, n, ...) data.
    """
    start = time.perf_counter()
    inputs_cpu, golden = _get_case_data(n0, n1, h, mhc, kind)
    args = tuple(t.to(_DEVICE) for t in inputs_cpu)
    if lead_2d:
        assert n0 == 1, "the 2D leading-dimension case needs a single leading dimension"
        args = tuple(t[0] for t in args)
    x, residual, post_layer_mix, comb_res_mix, d_o = args

    outputs = kernel.mhc_post_bwd(x, residual, post_layer_mix, comb_res_mix, d_o)
    torch.npu.synchronize()
    _check_return_contract(outputs, x, residual, post_layer_mix, comb_res_mix)

    if lead_2d:
        golden = tuple(g[0] for g in golden)
    stats = check_outputs(
        {name: out.cpu() for name, out in zip(_OUT_NAMES, outputs)},
        dict(zip(_OUT_NAMES, golden)),
    )
    if budget_s is not None:
        elapsed = time.perf_counter() - start
        assert elapsed < budget_s, f"n={n0 * n1} h={h} took {elapsed:.1f} s (budget {budget_s:.0f} s)"
    return stats


def run_sentinel_case(kernel: ModuleType, n0: int, n1: int, h: int, mhc: int = _MHC) -> float:
    """Largest shapes of the original test: the result must be right and the call must finish
    inside the budget. Returns the wall-clock seconds of the (first) call, which includes the
    JIT compilation."""
    inputs_cpu, golden = _get_case_data(n0, n1, h, mhc)
    x, residual, post_layer_mix, comb_res_mix, d_o = (t.to(_DEVICE) for t in inputs_cpu)

    outputs, elapsed = _timed_call(lambda: kernel.mhc_post_bwd(x, residual, post_layer_mix, comb_res_mix, d_o))
    _check_return_contract(outputs, x, residual, post_layer_mix, comb_res_mix)
    d_x, d_residual, d_post_layer_mix, d_comb_res_mix = outputs
    stats = check_outputs(
        {
            "d_x": d_x.cpu(),
            "d_residual": d_residual.cpu(),
            "d_post_layer_mix": d_post_layer_mix.cpu(),
            "d_comb_res_mix": d_comb_res_mix.cpu(),
        },
        dict(zip(_OUT_NAMES, golden)),
    )
    assert elapsed < _SENTINEL_TIMEOUT_S, f"n={n0 * n1} h={h} took {elapsed:.1f} s (budget {_SENTINEL_TIMEOUT_S:.0f} s)"
    print(f"  sentinel n={n0 * n1} h={h}: {elapsed * 1e3:.3f} ms | {_format_stats(stats)}")
    return elapsed


# ========== Pytest entry points ==========


def test_post_bwd_golden_selfcheck(post_bwd_kernel, isolated_kernel_cache) -> None:
    run_golden_selfcheck(post_bwd_kernel)


@pytest.mark.parametrize(("n0", "n1", "h"), _SMOKE_CASES, ids=[f"n0={c[0]}-n1={c[1]}-h={c[2]}" for c in _SMOKE_CASES])
def test_post_bwd_smoke(n0: int, n1: int, h: int, post_bwd_kernel, isolated_kernel_cache) -> None:
    stats = run_case(post_bwd_kernel, n0, n1, h, budget_s=_SMOKE_TIMEOUT_S)
    print(f"  smoke n={n0 * n1} h={h}: {_format_stats(stats)}")


def _grid_cases() -> list:
    return [(n0, _GRID_N1, h) for n0 in _GRID_N0 for h in _GRID_H]


def _grid_params() -> list:
    params = []
    for n0, n1, h in _grid_cases():
        marks = () if (n0, n1, h) == (1, _GRID_N1, 7168) else pytest.mark.low_priority
        params.append(pytest.param(n0, n1, h, id=f"n0={n0}-n1={n1}-h={h}", marks=marks))
    return params


@pytest.mark.parametrize(("n0", "n1", "h"), _grid_params())
def test_post_bwd_grid(n0: int, n1: int, h: int, post_bwd_kernel, isolated_kernel_cache) -> None:
    stats = run_case(post_bwd_kernel, n0, n1, h, budget_s=_GRID_TIMEOUT_S)
    print(f"  grid n={n0 * n1} h={h}: {_format_stats(stats)}")


@pytest.mark.parametrize(
    ("n0", "n1", "h"),
    _SENTINEL_CASES,
    ids=[f"n0={c[0]}-n1={c[1]}-h={c[2]}" for c in _SENTINEL_CASES],
)
def test_post_bwd_perf_sentinel(n0: int, n1: int, h: int, post_bwd_kernel, isolated_kernel_cache) -> None:
    run_sentinel_case(post_bwd_kernel, n0, n1, h)


# ========== L1: functional tests (DESIGN.md section 9.2 leaves these to Stage 2) ==========
# The tiling unit is a 64-element row of hidden and h_blk comes from the host rule (a whole
# token fits in one tile up to h = 1088 for mhc = 4; above that the largest dividing tile, or
# else 1088 with a clipped last tile). The cases exercise one tile, several tiles, tails of 1
# element / half a tile / a prime remainder, hidden < 64 (the single tile is then narrower than
# the UB row pitch), a single token, mhc != 4, a 2D leading dimension, more tokens than the
# grid has, and the four value ranges.

# Tags carried by every L1 case: bf16 x / residual / d_o / d_x / d_residual, fp32 weights and
# fp32 d_post_layer_mix / d_comb_res_mix.
_COMMON_TAGS = ["D-DTYPE-bf16", "D-DTYPE-fp32"]

# (name, n0, n1, mhc, hidden, data, lead_2d, tags); data = "std" (the original distribution)
# or a value range of generate_valrange_test_data.
_L1_CASES = [
    ("aligned", 64, 16, 4, 1024, "std", False, ["D-SHAPE-ALIGNED", "D-SHAPE-RANK-3", "D-SHAPE-RANK-4", "D-PARAM-hidden"]),
    ("aligned_multitile", 8, 8, 4, 4096, "std", False, ["D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("aligned_max_single", 8, 8, 4, 1088, "std", False, ["D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("tail_1_small", 64, 4, 4, 65, "std", False, ["D-SHAPE-TAIL-1", "D-PARAM-hidden"]),
    ("tail_1_maxblk", 8, 8, 4, 1089, "std", False, ["D-SHAPE-TAIL-1", "D-PARAM-hidden"]),
    ("tail_1_wide", 8, 8, 4, 4353, "std", False, ["D-SHAPE-TAIL-1", "D-PARAM-hidden"]),
    ("tail_mid_small", 64, 4, 4, 96, "std", False, ["D-SHAPE-TAIL-MID", "D-PARAM-hidden"]),
    ("tail_mid_wide", 8, 8, 4, 1568, "std", False, ["D-SHAPE-TAIL-MID", "D-PARAM-hidden"]),
    ("prime", 1, 13, 4, 1019, "std", False, ["D-SHAPE-PRIME", "D-PARAM-hidden"]),
    ("edge_n1", 1, 1, 4, 64, "std", False, ["D-SHAPE-EDGE"]),
    ("edge_h1", 1, 7, 4, 1, "std", False, ["D-SHAPE-EDGE", "D-PARAM-hidden"]),
    ("edge_h63", 1, 7, 4, 63, "std", False, ["D-SHAPE-EDGE", "D-PARAM-hidden"]),
    ("large_n", 1, 16384, 4, 320, "std", False, ["D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("mhc1", 64, 4, 1, 1024, "std", False, ["D-PARAM-mhc", "D-SHAPE-ALIGNED"]),
    ("mhc2", 64, 4, 2, 1024, "std", False, ["D-PARAM-mhc", "D-SHAPE-ALIGNED"]),
    ("mhc3_tail", 64, 4, 3, 1019, "std", False, ["D-PARAM-mhc", "D-SHAPE-PRIME"]),
    ("mhc8_h7168", 4, 4, 8, 7168, "std", False, ["D-PARAM-mhc", "D-SHAPE-ALIGNED", "D-PARAM-hidden"]),
    ("lead_2d", 1, 64, 4, 320, "std", True, ["D-SHAPE-RANK-2", "D-SHAPE-ALIGNED"]),
    ("valrange_s", 64, 4, 4, 1024, "small", False, ["D-VALRANGE-S"]),
    ("valrange_m", 64, 4, 4, 1024, "medium", False, ["D-VALRANGE-M"]),
    ("valrange_l", 64, 4, 4, 1024, "large", False, ["D-VALRANGE-L"]),
    ("valrange_asym", 64, 4, 4, 1024, "asym", False, ["D-VALRANGE-ASYM"]),
]
_L1_SMOKE = frozenset({"tail_1_small", "edge_h1", "mhc2", "valrange_l"})


def _uniform(low: float, high: float, *shape: int) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, dtype=torch.float32)


def generate_valrange_test_data(kind: str, n0: int, n1: int, h: int, mhc: int = _MHC) -> tuple:
    """Value-range variants of the test data (CPU, seed 0); same layout as
    generate_post_bwd_test_data.

    small:  x, residual, d_o, post_layer_mix, comb_res_mix ~ U(-1, 1)
    medium: post_layer_mix, comb_res_mix ~ U(-10, 10); x, residual, d_o ~ randn
    large:  one weight per output row ~ U(-1e36, 1e36), the other weights and x / residual /
            d_o at unit scale
    asym:   x, residual, d_o ~ U(-0.5, 1); post_layer_mix, comb_res_mix ~ U(-5, 10)

    d_post_layer_mix and d_comb_res_mix are fp32 sums over hidden whose rounding error grows
    with the magnitude of x / residual / d_o; the original test tolerance (atol = 1e-4) only
    holds for data terms of order one (DESIGN.md section 9.3 measures a margin of 2x for the
    randn data), so the medium and large ranges scale the weights, which only feed the bf16
    outputs. In the large range a single weight of each row (post_layer_mix[..., 0, 0] and
    comb_res_mix[..., 0], i.e. mo = 0) carries the 1e36 magnitude so that every bf16 output
    element is dominated by one large term: when several 1e36-scale terms cancel almost
    completely (about five elements in a million for random weights) the fp32 accumulation
    error relative to the cancelled result exceeds the original rtol no matter how the terms
    are ordered, which is a property of fp32 arithmetic rather than of this kernel.
    """
    torch.manual_seed(0)
    x_shape, data_shape = (n0, n1, h), (n0, n1, mhc, h)
    mix_shape, comb_shape = (n0, n1, mhc, 1), (n0, n1, mhc, mhc)
    bf16 = torch.bfloat16
    if kind == "small":
        x = _uniform(-1.0, 1.0, *x_shape).to(bf16)
        residual, d_o = (_uniform(-1.0, 1.0, *data_shape).to(bf16) for _ in range(2))
        post_layer_mix, comb_res_mix = _uniform(-1.0, 1.0, *mix_shape), _uniform(-1.0, 1.0, *comb_shape)
    elif kind == "medium":
        x = torch.randn(x_shape, dtype=bf16)
        residual, d_o = (torch.randn(data_shape, dtype=bf16) for _ in range(2))
        post_layer_mix, comb_res_mix = _uniform(-10.0, 10.0, *mix_shape), _uniform(-10.0, 10.0, *comb_shape)
    elif kind == "large":
        x = torch.randn(x_shape, dtype=bf16)
        residual, d_o = (torch.randn(data_shape, dtype=bf16) for _ in range(2))
        post_layer_mix, comb_res_mix = _uniform(-1.0, 1.0, *mix_shape), _uniform(-1.0, 1.0, *comb_shape)
        post_layer_mix[..., 0, 0] = _uniform(-1e36, 1e36, n0, n1)
        comb_res_mix[..., 0] = _uniform(-1e36, 1e36, n0, n1, mhc)
    elif kind == "asym":
        x = _uniform(-0.5, 1.0, *x_shape).to(bf16)
        residual, d_o = (_uniform(-0.5, 1.0, *data_shape).to(bf16) for _ in range(2))
        post_layer_mix, comb_res_mix = _uniform(-5.0, 10.0, *mix_shape), _uniform(-5.0, 10.0, *comb_shape)
    else:
        raise ValueError(f"unknown value range {kind}")
    return x, residual, post_layer_mix, comb_res_mix, d_o


def run_l1_case(kernel: ModuleType, case: tuple) -> list:
    _, n0, n1, mhc, h, kind, lead_2d, _tags = case
    return run_case(kernel, n0, n1, h, mhc, kind=kind, lead_2d=lead_2d)


def _l1_params() -> list:
    return [pytest.param(case, id=case[0], marks=() if case[0] in _L1_SMOKE else pytest.mark.low_priority) for case in _L1_CASES]


@pytest.mark.parametrize("case", _l1_params())
def test_post_bwd_l1(case: tuple, post_bwd_kernel, isolated_kernel_cache) -> None:
    stats = run_l1_case(post_bwd_kernel, case)
    print(f"  {case[0]}: {_format_stats(stats)}")


# ========== L2: negative tests: the host must reject illegal inputs before anything is compiled ==========


def _build_l2_cases(kernel: ModuleType, n0: int = 2, n1: int = 4, mhc: int = _MHC, h: int = 64) -> list:
    """Return [(name, tags, fn)]; each fn calls the entry point with one illegal input.

    The tensors come from torch.empty and strided views of it, so building the cases runs no
    operator on the device; the host entry point has to reject every one of them.
    """

    def alloc(shape, dtype=torch.bfloat16, device=_DEVICE):
        return torch.empty(tuple(shape), dtype=dtype, device=device)

    def strided(shape, dtype=torch.bfloat16):
        """Right shape and dtype, but a stride of 2 along the last axis (not contiguous)."""
        wide = alloc((*shape[:-1], 2 * shape[-1]), dtype)
        return wide[..., ::2]

    def call(x, residual, post_layer_mix, comb_res_mix, d_o):
        kernel.mhc_post_bwd(x, residual, post_layer_mix, comb_res_mix, d_o)

    x = alloc((n0, n1, h))
    residual = alloc((n0, n1, mhc, h))
    post = alloc((n0, n1, mhc, 1), torch.float32)
    comb = alloc((n0, n1, mhc, mhc), torch.float32)
    d_o = alloc((n0, n1, mhc, h))
    # (..., mhc, 1) whose mhc axis has stride 2: right shape, not contiguous.
    post_strided = alloc((n0, n1, mhc, 2), torch.float32)[..., :1]
    dtype = ["D-EXC-DTYPE"]
    shape = ["D-EXC-SHAPE"]
    return [
        # Wrong dtype on one input.
        ("x_float32", dtype, lambda: call(alloc(x.shape, torch.float32), residual, post, comb, d_o)),
        ("x_float16", dtype, lambda: call(alloc(x.shape, torch.float16), residual, post, comb, d_o)),
        ("residual_float32", dtype, lambda: call(x, alloc(residual.shape, torch.float32), post, comb, d_o)),
        ("d_o_float16", dtype, lambda: call(x, residual, post, comb, alloc(d_o.shape, torch.float16))),
        ("post_bfloat16", dtype, lambda: call(x, residual, alloc(post.shape, torch.bfloat16), comb, d_o)),
        ("post_float16", dtype, lambda: call(x, residual, alloc(post.shape, torch.float16), comb, d_o)),
        ("comb_float64", dtype, lambda: call(x, residual, post, alloc(comb.shape, torch.float64), d_o)),
        # Wrong rank / shape (contiguous tensors, so the shape assertion is what rejects them).
        ("x_1d", shape, lambda: call(x[0, 0], residual, post, comb, d_o)),
        ("x_wrong_hidden", shape, lambda: call(alloc((n0, n1, h - 1)), residual, post, comb, d_o)),
        ("residual_3d", shape, lambda: call(x, residual[0], post, comb, d_o)),
        ("residual_wrong_hidden", shape, lambda: call(x, alloc((n0, n1, mhc, h - 1)), post, comb, d_o)),
        ("residual_wrong_mhc", shape, lambda: call(x, alloc((n0, n1, mhc - 1, h)), post, comb, d_o)),
        ("d_o_wrong_shape", shape, lambda: call(x, residual, post, comb, alloc((n0, n1, mhc, h - 1)))),
        ("d_o_wrong_tokens", shape, lambda: call(x, residual, post, comb, d_o[: n0 - 1])),
        ("post_no_trailing_one", shape, lambda: call(x, residual, post[..., 0], comb, d_o)),
        ("post_wrong_mhc", shape, lambda: call(x, residual, alloc((n0, n1, mhc - 1, 1), torch.float32), comb, d_o)),
        ("post_wrong_trailing", shape, lambda: call(x, residual, alloc((n0, n1, mhc, 2), torch.float32), comb, d_o)),
        ("comb_wrong_shape", shape, lambda: call(x, residual, post, alloc((n0, n1, mhc, mhc + 1), torch.float32), d_o)),
        ("comb_wrong_mhc", shape, lambda: call(x, residual, post, alloc((n0, n1, mhc - 1, mhc - 1), torch.float32), d_o)),
        # Empty dimensions: no token, no hidden, no mhc.
        ("x_zero_tokens", shape, lambda: call(x[:0], residual[:0], post[:0], comb[:0], d_o[:0])),
        ("x_zero_hidden", shape, lambda: call(x[..., :0], residual[..., :0], post, comb, d_o[..., :0])),
        ("residual_zero_mhc", shape, lambda: call(x, residual[:, :, :0], post[:, :, :0], comb[:, :, :0, :0], d_o[:, :, :0])),
        # Right shape and dtype, but not contiguous: the host must refuse instead of copying.
        ("x_noncontiguous", shape, lambda: call(strided(x.shape), residual, post, comb, d_o)),
        ("residual_noncontiguous", shape, lambda: call(x, strided(residual.shape), post, comb, d_o)),
        ("d_o_noncontiguous", shape, lambda: call(x, residual, post, comb, strided(d_o.shape))),
        ("post_noncontiguous", shape, lambda: call(x, residual, post_strided, comb, d_o)),
        ("comb_noncontiguous", shape, lambda: call(x, residual, post, strided(comb.shape, torch.float32), d_o)),
        # Right shape and dtype, but on the CPU while the others are on the NPU.
        ("post_on_cpu", shape, lambda: call(x, residual, alloc(post.shape, torch.float32, "cpu"), comb, d_o)),
    ]


_L2_CASE_NAMES = (
    "x_float32",
    "x_float16",
    "residual_float32",
    "d_o_float16",
    "post_bfloat16",
    "post_float16",
    "comb_float64",
    "x_1d",
    "x_wrong_hidden",
    "residual_3d",
    "residual_wrong_hidden",
    "residual_wrong_mhc",
    "d_o_wrong_shape",
    "d_o_wrong_tokens",
    "post_no_trailing_one",
    "post_wrong_mhc",
    "post_wrong_trailing",
    "comb_wrong_shape",
    "comb_wrong_mhc",
    "x_zero_tokens",
    "x_zero_hidden",
    "residual_zero_mhc",
    "x_noncontiguous",
    "residual_noncontiguous",
    "d_o_noncontiguous",
    "post_noncontiguous",
    "comb_noncontiguous",
    "post_on_cpu",
)


@pytest.mark.parametrize("name", _L2_CASE_NAMES)
def test_post_bwd_l2(name: str, post_bwd_kernel, isolated_kernel_cache) -> None:
    cases = _build_l2_cases(post_bwd_kernel)
    assert [case[0] for case in cases] == list(_L2_CASE_NAMES), "keep _L2_CASE_NAMES in sync"
    with pytest.raises(AssertionError):
        next(fn for case_name, _tags, fn in cases if case_name == name)()


# ========== Boundary: legal special values (NaN / Inf positions, then tolerance) ==========


def _special_inputs(kind: str, n0: int = 4, n1: int = 8, mhc: int = _MHC, h: int = 1024) -> tuple:
    """Inputs for one special-value case on the CPU; the special values sit at fixed positions
    (one token per input) and every other element stays finite, so each output has both special
    and finite values to compare."""
    x, residual, post, comb, d_o = generate_post_bwd_test_data(n0, n1, h, mhc)
    big16 = torch.finfo(torch.bfloat16).max
    tiny16 = torch.finfo(torch.bfloat16).tiny
    tiny32 = torch.finfo(torch.float32).tiny
    inf, nan = float("inf"), float("nan")
    if kind == "zero_d_o":
        d_o = torch.zeros_like(d_o)
    elif kind == "zero_weights":
        post, comb = torch.zeros_like(post), torch.zeros_like(comb)
    elif kind == "signed_zero":
        x = torch.zeros_like(x)
        x[..., 1::2] = -0.0  # d_post_layer_mix is then a sum of signed zero products
    elif kind == "inf":
        x[0, 0, 0], x[0, 1, 1] = inf, -inf
        residual[1, 0, 0, 0], residual[1, 1, 1, 1] = inf, -inf
        d_o[2, 0, 0, 0], d_o[2, 1, 1, 1] = inf, -inf
        post[3, 0, 0, 0], post[3, 1, 0, 0] = inf, -inf
        comb[3, 0, 0, 0], comb[3, 1, 1, 0] = inf, -inf
    elif kind == "nan":
        x[0, 0, 0], d_o[0, 0, 0, 0] = nan, nan
        post[1, 0, 0, 0], comb[1, 0, 0, 0] = nan, nan
        residual[2, 0, 0, 0], d_o[2, 1, 1, 1] = nan, nan
    elif kind == "dbound":
        # The bf16 bounds in x, residual and d_o (one token each) and the fp32 min-normal in
        # the weights. Every affected output element is dominated by its one special term.
        x[0, 0, 0], x[0, 1, 1] = big16, -big16
        x[0, 2, 2], x[0, 3, 3] = tiny16, -tiny16
        residual[1, 0, 0, 0], residual[1, 1, 1, 1] = big16, -big16
        residual[1, 2, 2, 2], residual[1, 3, 3, 3] = tiny16, -tiny16
        d_o[2, 0, 0, 0], d_o[2, 1, 1, 1] = big16, -big16
        d_o[2, 2, 2, 2], d_o[2, 3, 3, 3] = tiny16, -tiny16
        post[3, 0, 0, 0], post[3, 1, 0, 0] = tiny32, -tiny32
        comb[3, 0, 0, 0], comb[3, 1, 1, 0] = tiny32, -tiny32
    else:
        raise ValueError(f"unknown special-value case {kind}")
    return x, residual, post, comb, d_o


_BOUNDARY_CASES = [
    ("zero_d_o", ["D-SPECIAL-ZERO"]),
    ("zero_weights", ["D-SPECIAL-ZERO"]),
    ("signed_zero", ["D-SPECIAL-ZERO"]),
    ("inf", ["D-SPECIAL-INF"]),
    ("nan", ["D-SPECIAL-NAN"]),
    ("dbound", ["D-SPECIAL-DBOUND"]),
]
_BOUNDARY_SMOKE = frozenset({"zero_d_o", "nan"})


def check_special_outputs(outputs: dict, references: dict) -> list:
    """Position-sensitive check for inputs holding NaN / Inf.

    The NaN, +Inf and -Inf masks of every output must equal the golden's exactly; only then are
    the positions with a finite golden value compared with assert_close and the mixed tolerance.
    """
    stats = []
    for name, actual in outputs.items():
        golden = references[name]
        a, g = actual.detach().float(), golden.detach().float()
        for label, mask in (("NaN", torch.isnan), ("+Inf", torch.isposinf), ("-Inf", torch.isneginf)):
            if not torch.equal(mask(a), mask(g)):
                bad = (mask(a) != mask(g)).nonzero()[:5].tolist()
                raise AssertionError(f"{name}: {label} positions differ from the golden at {bad}")
        finite = torch.isfinite(g)
        assert finite.any(), f"{name}: the golden has no finite value to compare"
        # The finite positions keep the dtype of the output, so the per-dtype limits of
        # DESIGN.md section 9.3 apply (a float32 copy would pick the float32 row instead).
        stats.append((name, *_check_finite(actual[finite], golden[finite], name)))
    return stats


def run_boundary_case(kernel: ModuleType, name: str) -> list:
    """The kernel on special (but legal) inputs against the fp64 golden."""
    inputs = _special_inputs(name)
    golden = golden_post_bwd(*inputs)
    outputs = kernel.mhc_post_bwd(*(t.to(_DEVICE) for t in inputs))
    torch.npu.synchronize()
    outputs_cpu = {out_name: out.cpu() for out_name, out in zip(_OUT_NAMES, outputs)}
    if name == "zero_d_o":  # nothing flows into any gradient
        for out_name, out in outputs_cpu.items():
            assert (out == 0).all(), f"{out_name} must be exactly zero when d_o is all zero"
    elif name == "zero_weights":  # nothing flows into d_x / d_residual; the reductions are not
        assert (outputs_cpu["d_x"] == 0).all(), "d_x must be exactly zero when post_layer_mix is all zero"
        assert (outputs_cpu["d_residual"] == 0).all(), "d_residual must be exactly zero when comb_res_mix is all zero"
        assert not (outputs_cpu["d_comb_res_mix"] == 0).all(), "d_comb_res_mix must not depend on the weights"
    elif name == "signed_zero":
        assert (outputs_cpu["d_post_layer_mix"] == 0).all(), "d_post_layer_mix must be zero when x is all zero"
    return check_special_outputs(outputs_cpu, dict(zip(_OUT_NAMES, golden)))


def _boundary_params() -> list:
    return [
        pytest.param(name, id=name, marks=() if name in _BOUNDARY_SMOKE else pytest.mark.low_priority) for name, _tags in _BOUNDARY_CASES
    ]


@pytest.mark.parametrize("name", _boundary_params())
def test_post_bwd_boundary(name: str, post_bwd_kernel, isolated_kernel_cache) -> None:
    stats = run_boundary_case(post_bwd_kernel, name)
    print(f"  {name}: {_format_stats(stats)}")


# Coverage summary of the cases above (the checker takes the larger of this and the tag counts).
# No dimension is exempt: the operator is a floating-point Reduction with tiling.
COVERAGE_MANIFEST = {
    "D-DTYPE-bf16": 22,
    "D-DTYPE-fp32": 22,
    "D-PARAM-mhc": 4,
    "D-PARAM-hidden": 14,
    "D-SHAPE-ALIGNED": 7,
    "D-SHAPE-TAIL-1": 3,
    "D-SHAPE-TAIL-MID": 2,
    "D-SHAPE-PRIME": 2,
    "D-SHAPE-EDGE": 3,
    "D-SHAPE-RANK-2": 1,
    "D-SHAPE-RANK-3": 1,
    "D-SHAPE-RANK-4": 1,
    "D-VALRANGE-S": 1,
    "D-VALRANGE-M": 1,
    "D-VALRANGE-L": 1,
    "D-VALRANGE-ASYM": 1,
    "D-SPECIAL-INF": 1,
    "D-SPECIAL-NAN": 1,
    "D-SPECIAL-ZERO": 3,
    "D-SPECIAL-DBOUND": 1,
    "D-EXC-DTYPE": 7,
    "D-EXC-SHAPE": 21,
}
COVERAGE_NA = {}


# ========== Layered runners for the stand-alone --level mode ==========


def _report(level: str, tag: str, fn, *args) -> bool:
    """Run one case; print the layer marker and keep going after a failure."""
    try:
        result = fn(*args)
    except Exception as error:  # noqa: BLE001 - report the case and continue with the next one
        print(f"[PRECISION_FAIL] {level} {tag}: {error}")
        return False
    detail = f": {_format_stats(result)}" if isinstance(result, list) else ""
    print(f"[PRECISION_PASS] {level} {tag}{detail}")
    return True


def run_l0(kernel: ModuleType) -> bool:
    ok = _report("l0", "golden_selfcheck", run_golden_selfcheck, kernel)
    for n0, n1, h in _SMOKE_CASES:
        ok &= _report("l0", f"smoke n0={n0} n1={n1} h={h}", run_case, kernel, n0, n1, h, _MHC, _SMOKE_TIMEOUT_S)
    for n0, n1, h in _grid_cases():
        ok &= _report("l0", f"grid n0={n0} n1={n1} h={h}", run_case, kernel, n0, n1, h, _MHC, _GRID_TIMEOUT_S)
    for n0, n1, h in _SENTINEL_CASES:
        ok &= _report("l0", f"perf_sentinel n0={n0} n1={n1} h={h}", run_sentinel_case, kernel, n0, n1, h)
    return ok


def run_l1(kernel: ModuleType) -> bool:
    ok = True
    for case in _L1_CASES:
        name, n0, n1, mhc, h = case[:5]
        ok &= _report("l1", f"{name} n0={n0} n1={n1} mhc={mhc} h={h}", run_l1_case, kernel, case)
    return ok


def run_l2(kernel: ModuleType) -> None:
    """Negative tests: an illegal input that the host entry point rejects with its own assertion
    is a PASS; anything else (silently accepted, or an error from somewhere else) is a WARN. Not
    part of the exit code."""
    for name, _tags, fn in _build_l2_cases(kernel):
        try:
            fn()
        except AssertionError as error:
            reason = str(error).splitlines()[0] if str(error) else "assertion"
            print(f"[BOUNDARY_PASS] l2 {name}: rejected by the host assertion ({reason[:90]})")
            continue
        except Exception as error:  # noqa: BLE001 - record what rejected the input, if anything
            print(f"[BOUNDARY_WARN] l2 {name}: not rejected by the host assertion ({type(error).__name__}: {error})")
            continue
        print(f"[BOUNDARY_WARN] l2 {name}: illegal input was silently accepted")


def run_boundary(kernel: ModuleType) -> None:
    """Special-value tests: compared against the golden; a mismatch is a WARN, not an exit code."""
    for name, _tags in _BOUNDARY_CASES:
        try:
            stats = run_boundary_case(kernel, name)
        except Exception as error:  # noqa: BLE001 - record the case and continue
            print(f"[BOUNDARY_WARN] boundary {name}: {error}")
            continue
        print(f"[BOUNDARY_PASS] boundary {name}: {_format_stats(stats)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="post_bwd layered accuracy tests")
    parser.add_argument("--level", default="l0", choices=["l0", "l1", "l2", "boundary", "all"])
    args = parser.parse_args()

    import tilelang

    tilelang.disable_cache()  # compile afresh: stale artifacts must not hide a regression

    kernel = _load_kernel_module()
    blocking_ok = True  # only L0 / L1 decide the exit code
    if args.level in ("l0", "all"):
        blocking_ok &= run_l0(kernel)
    if args.level in ("l1", "all"):
        blocking_ok &= run_l1(kernel)
    if args.level in ("l2", "all"):
        run_l2(kernel)
    if args.level in ("boundary", "all"):
        run_boundary(kernel)

    if blocking_ok:
        print("Test Passed!")
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
