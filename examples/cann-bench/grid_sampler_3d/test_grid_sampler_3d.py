"""grid_sampler_3d L0/L1/L2/Boundary test suite (eval-checker aligned).

L0 = cases.yaml 全部 20 case（DESIGN §9.2）。判定口径与在线 eval 一致：
  - golden: F.grid_sample @ CPU fp64（eval golden_precision=fp64_cpu 策略）
  - native: F.grid_sample @ CPU case dtype（checker 兜底比值用同精度参考）
  - checker: 本文件内嵌的 compare_tensors（cann-bench 在线 eval checker 的
    自包含副本，逻辑与阈值复制自 cann-bench utils/compare.py 和
    utils/thresholds.py；仓库 CI 不检出 cann-bench，故不 import 真实 checker。
    MERE/MARE + 小值域/相消/正常值域兜底）
  - 数据生成: 复刻 cann-bench data/data_generator.py 的 value_range 语义
    （uniform fp64 中间量 -> dtype；[-inf,inf] 首尾 5% 特殊值；nan 50% mask；
    全 0 fill）

用法:
  python test_grid_sampler_3d.py --level l0 [--dirty] [--cases 1,2,3]
  python test_grid_sampler_3d.py --level all

pytest 直接收集 test_l0 / test_l1 / test_l2 / test_boundary / test_ub_budget_gate
（不带参数调用，raise_on_failure=True）：本层任一 case 失败即 raise AssertionError，列出失败
case，通过时返回 None；pytest 不会读取函数的返回值。main() 以
raise_on_failure=False 调用同一组函数并读取其返回的状态，行为不变：跑完所有
请求的层级，按状态打印 Test Passed! / Test FAILED，并用退出码表达结果。
"""

import argparse
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Optional

import torch

import tilelang

# Stage 2 (DESIGN §9.6): exercise the adapted kernel in THIS directory, not
# the cann-bench-side copy the suite originally imported.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from grid_sampler_3d import grid_sampler_3d  # noqa: E402


# ---------------------------------------------------------------------------
# Precision checker: self-contained copy of the cann-bench eval checker
# ---------------------------------------------------------------------------
# The repository CI does not check out cann-bench, so the real checker is not
# importable there. compare_tensors below ports the single-output float path of
# cann-bench utils/compare.py (_compare_single_tensor + compare_tensors);
# integer and bit-exact (threshold == 0) outputs are not ported because this
# operator never produces them. Thresholds are hardcoded from cann-bench
# utils/thresholds.py (float16 / float32 entries; an unknown dtype falls back
# to the float32 entry, as in cann-bench).
#
# Pass rule (unchanged): MERE < threshold and MARE < 10 * threshold, else the
# small-value, cancellation and normal value regions are each judged against
# the same-dtype native reference and all three must pass.
# The reduction order is part of the contract: mere is a float64 sum, so
# _MaskedStats keeps the cann-bench chunk size and per-chunk sum()/max().
_PRECISION_THR = {"float16": 2**-10, "float32": 2**-13}
_SMALL_VALUE_THR = {"float16": 2**-11, "float32": 2**-14}
_SMALL_VALUE_ERR = {"float16": 2**-16, "float32": 2**-30}
_CANCEL_BOUNDARY = {"float16": 2**-5, "float32": 2**-8}
_CANCEL_ZERO = {"float16": 2**-5, "float32": 2**-8}
# Normal-region three-way MARE/MERE ratio limits; only fp64 reduction/division
# rounding is absorbed at the closed ratio limits.
_NORMAL_MARE_RATIO_LIMIT = 5.0
_NORMAL_MERE_RATIO_LIMIT = 1.5
_NORMAL_RATIO_REL_TOL = 1e-12
_FAILURE_TYPE_REFERENCE_INVALID = "reference_invalid"


def _threshold(table, dtype_str):
    return table.get(dtype_str.lower(), table["float32"])


@dataclass
class CompareResult:
    """Comparison result (same fields as the cann-bench checker's result)."""

    passed: bool
    dtype: str
    threshold: float
    mere: float = 0.0
    mare: float = 0.0
    max_diff: float = 0.0
    mean_diff: float = 0.0
    mismatch_count: int = 0
    total_count: int = 0
    mismatch_ratio: float = 0.0
    small_value_error_count: int = 0
    small_value_cpu_error_count: int = 0
    small_value_total_count: int = 0
    cancel_error_count: int = 0
    cancel_cpu_error_count: int = 0
    cancel_total_count: int = 0
    small_value_passed: bool = True
    cancel_passed: bool = True
    normal_total_count: int = 0
    normal_passed: bool = True
    normal_mare: float = 0.0
    normal_mare_ratio: Optional[float] = None
    normal_mere_ratio: Optional[float] = None
    error_msg: Optional[str] = None
    failure_type: Optional[str] = None


# Chunk length (elements) of the masked reductions: the mere sum order is
# "pairwise inside a chunk, sequential across chunks".
_MASKED_CHUNK = 1 << 22


class _MaskedStats:
    """count / mean / max of ``values[mask]`` without materialising the gather."""

    __slots__ = ("count", "_sum", "_max")

    def __init__(self, values, mask, chunk=_MASKED_CHUNK):
        flat_values = values.reshape(-1)
        flat_mask = mask.reshape(-1)
        self.count = 0
        self._sum = 0.0
        self._max: Optional[float] = None
        for start in range(0, flat_values.numel(), chunk):
            selected = flat_values[start : start + chunk][flat_mask[start : start + chunk]]
            if selected.numel() == 0:
                continue
            self.count += selected.numel()
            self._sum += float(selected.sum())
            block_max = float(selected.max())
            self._max = block_max if self._max is None else max(self._max, block_max)

    def __len__(self):
        return self.count

    def mean(self):
        return self._sum / self.count if self.count else 0.0

    def max(self):
        return self._max if self._max is not None else 0.0


def _normal_error_ratio(candidate, native, floor):
    """Return a finite ratio, or None when the ratio is unavailable."""
    if not math.isfinite(candidate) or not math.isfinite(native):
        return None
    if candidate == 0 and native == 0:
        return 1.0
    denominator = max(native, floor)
    if denominator <= 0:
        return None
    ratio = candidate / denominator
    return ratio if math.isfinite(ratio) else None


def _normal_ratio_passed(ratio, limit):
    return (
        ratio is not None
        and math.isfinite(ratio)
        and (ratio <= limit or math.isclose(ratio, limit, rel_tol=_NORMAL_RATIO_REL_TOL, abs_tol=0.0))
    )


def _normal_failure_message(mare_ratio, mere_ratio):
    mare = f"{mare_ratio:.6g}" if mare_ratio is not None else "不可用（非有限比值）"
    mere = f"{mere_ratio:.6g}" if mere_ratio is not None else "不可用（非有限比值）"
    return (
        f"正常值域三方比对失败: MARE_ratio={mare} (limit={_NORMAL_MARE_RATIO_LIMIT}), MERE_ratio={mere} (limit={_NORMAL_MERE_RATIO_LIMIT})"
    )


def _compare_single_tensor(output, golden, threshold, dtype, native_output=None):
    """Port of cann-bench _compare_single_tensor (single float output).

    output: kernel output (may live on the NPU); golden: fp64 reference;
    native_output: same-dtype reference used by the fallback judgements.
    """
    if output.shape != golden.shape:
        return CompareResult(
            passed=False,
            dtype=dtype,
            threshold=threshold,
            error_msg=f"形状不匹配: output={output.shape}, golden={golden.shape}",
        )
    # The layout check must precede the host copy below: a device->host copy
    # can silently normalise the strides of a non-contiguous tensor.
    if not output.is_contiguous():
        return CompareResult(
            passed=False,
            dtype=dtype,
            threshold=threshold,
            error_msg=(
                f"输出内存布局非连续 (non-contiguous): shape={tuple(output.shape)}, "
                f"stride={tuple(output.stride())}, 算子须返回 contiguous 张量, "
                f"不能用 view / transpose / expand 等元数据操作包装输入返回"
            ),
        )

    if golden.is_cuda or golden.device.type == "npu":
        golden = golden.cpu()

    # The golden is truncated to the output dtype: the operator cannot be
    # more precise than that.
    target_dtype = output.dtype
    golden_truncated = golden.to(target_dtype).double()
    output_fp64 = output.to(device="cpu", dtype=torch.float64)

    # NaN positions must match exactly.
    if torch.any(torch.isnan(output_fp64)) or torch.any(torch.isnan(golden_truncated)):
        nan_out = torch.isnan(output_fp64)
        nan_gold = torch.isnan(golden_truncated)
        if not torch.all(nan_out == nan_gold):
            return CompareResult(passed=False, dtype=dtype, threshold=threshold, error_msg="NaN位置不匹配")

    # Inf: a one-sided inf is saturated to the dtype's max finite value and
    # then compared numerically; same-sign double-inf positions are excluded
    # from the statistics; opposite-sign double inf fails.
    inf_match_mask = torch.zeros_like(output_fp64, dtype=torch.bool)
    if torch.any(torch.isinf(output_fp64)) or torch.any(torch.isinf(golden_truncated)):
        inf_out = torch.isinf(output_fp64)
        inf_gold = torch.isinf(golden_truncated)
        if torch.any(inf_out != inf_gold):
            max_finite = float(torch.finfo(target_dtype).max)
            if torch.any(inf_out & ~inf_gold):
                mask = inf_out & ~inf_gold
                output_fp64[mask] = torch.sign(output_fp64[mask]) * max_finite
            if torch.any(inf_gold & ~inf_out):
                mask = inf_gold & ~inf_out
                golden_truncated[mask] = torch.sign(golden_truncated[mask]) * max_finite
        both_inf = inf_out & inf_gold
        if torch.any(both_inf):
            if not torch.all(torch.sign(output_fp64[both_inf]) == torch.sign(golden_truncated[both_inf])):
                return CompareResult(passed=False, dtype=dtype, threshold=threshold, error_msg="Inf符号不匹配")
            inf_match_mask[both_inf] = True

    # Relative error |output - golden| / (|golden| + 1e-7) over the positions
    # that are neither NaN, nor Inf, nor a matched double Inf.
    diff = (output_fp64 - golden_truncated).abs_()
    golden_abs = torch.abs(golden_truncated)
    relative_error = diff / (golden_abs + 1e-7)
    valid_mask = ~(torch.isnan(relative_error) | torch.isinf(relative_error) | inf_match_mask)
    valid_relative_error = _MaskedStats(relative_error, valid_mask)

    if len(valid_relative_error) == 0:
        # Nothing left to compare (all positions NaN / matched Inf).
        return CompareResult(passed=True, dtype=dtype, threshold=threshold, total_count=output_fp64.numel())

    mere = float(valid_relative_error.mean())
    mare = float(valid_relative_error.max())
    valid_diff = _MaskedStats(diff, valid_mask)
    max_diff = valid_diff.max()
    mean_diff = valid_diff.mean()
    total_count = output_fp64.numel()

    # Stage 1: the overall relative error decides on its own.
    mare_threshold = 10 * threshold
    if mere < threshold and mare < mare_threshold:
        return CompareResult(
            passed=True,
            dtype=dtype,
            threshold=threshold,
            mere=mere,
            mare=mare,
            max_diff=max_diff,
            mean_diff=mean_diff,
            total_count=total_count,
        )

    # Stage 2: overall error too large -> attribute it to a value region and
    # fall back to the same-precision native reference.
    mismatch_mask = relative_error > mare_threshold
    mismatch_mask[~valid_mask] = False
    mismatch_count = int(mismatch_mask.sum())

    # Small-value region: |golden| < small_value_threshold.
    small_value_threshold = _threshold(_SMALL_VALUE_THR, dtype)
    small_value_error = _threshold(_SMALL_VALUE_ERR, dtype)
    small_value_mask = golden_abs < small_value_threshold
    small_value_mask[~valid_mask] = False
    small_value_total_count = int(small_value_mask.sum())
    small_value_error_count = int((small_value_mask & (diff > small_value_error)).sum())

    # NPU and native errors are both measured against golden_truncated.
    if native_output is not None:
        cpu_diff = (native_output.to(device="cpu", dtype=torch.float64) - golden_truncated).abs_()
    else:
        # Without a native reference the truncated golden is the same-precision ideal.
        cpu_diff = (golden.to(target_dtype).double() - golden_truncated).abs_()
    small_value_cpu_error_count = int((small_value_mask & (cpu_diff > small_value_error)).sum())
    if small_value_total_count > 0:
        small_value_passed = small_value_error_count / max(small_value_cpu_error_count, 1) <= 2
    else:
        small_value_passed = True

    # Cancellation region: output ~ 0 while golden is a small non-zero value.
    output_near_zero = torch.abs(output_fp64) < _threshold(_CANCEL_ZERO, dtype)
    golden_in_cancel_range = (golden_abs < _threshold(_CANCEL_BOUNDARY, dtype)) & (golden_abs >= small_value_threshold)
    cancel_mask = output_near_zero & golden_in_cancel_range & valid_mask
    cancel_total_count = int(cancel_mask.sum())
    cancel_error_count = int((cancel_mask & (relative_error > mare_threshold)).sum())

    cpu_relative_error = cpu_diff.div_(golden_abs + 1e-7)
    cancel_cpu_error_count = int((cancel_mask & (cpu_relative_error > mare_threshold)).sum())
    if cancel_total_count > 0:
        cancel_passed = cancel_error_count / max(cancel_cpu_error_count, 1) <= 2
    else:
        cancel_passed = True

    # Normal region: everything else. Candidate error first, then the ratio
    # against the native error when the candidate alone is not good enough.
    normal_region_mask = ~small_value_mask & ~cancel_mask & valid_mask
    normal_relative_error = _MaskedStats(relative_error, normal_region_mask)
    normal_total_count = len(normal_relative_error)
    normal_mare = normal_relative_error.max()
    normal_mere = normal_relative_error.mean()
    normal_mare_ratio = normal_mere_ratio = None
    normal_error_msg = None
    failure_type = None
    if native_output is not None and normal_total_count:
        if normal_mere < threshold and normal_mare < mare_threshold:
            normal_passed = True
        else:
            normal_native_error = _MaskedStats(cpu_relative_error, normal_region_mask)
            native_mare = normal_native_error.max()
            native_mere = normal_native_error.mean()
            if not math.isfinite(native_mare) or not math.isfinite(native_mere):
                # A non-finite reference cannot serve as a baseline.
                normal_passed = False
                failure_type = _FAILURE_TYPE_REFERENCE_INVALID
                normal_error_msg = (
                    f"正常值域同精度参考失效: native MARE/MERE 含 NaN/Inf (MARE={native_mare}, MERE={native_mere})，无法进行三方比对"
                )
            else:
                ratio_floor = small_value_threshold
                default_threshold = _threshold(_PRECISION_THR, dtype)
                if 0 < threshold < default_threshold:
                    ratio_floor *= threshold / default_threshold
                normal_mare_ratio = _normal_error_ratio(normal_mare, native_mare, ratio_floor)
                normal_mere_ratio = _normal_error_ratio(normal_mere, native_mere, ratio_floor)
                normal_passed = _normal_ratio_passed(normal_mare_ratio, _NORMAL_MARE_RATIO_LIMIT) and _normal_ratio_passed(
                    normal_mere_ratio, _NORMAL_MERE_RATIO_LIMIT
                )
                if not normal_passed:
                    normal_error_msg = _normal_failure_message(normal_mare_ratio, normal_mere_ratio)
    else:
        normal_passed = normal_mare <= mare_threshold

    passed = normal_passed and small_value_passed and cancel_passed

    # Displayed MERE/MARE: the normal-region values when the normal region is
    # what decides, the overall values when a fallback region is what failed.
    if not normal_passed:
        if len(normal_relative_error) > 0:
            display_mere = normal_relative_error.mean()
            display_mare = normal_relative_error.max()
        else:
            display_mere = mere
            display_mare = mare
    elif passed:
        if len(normal_relative_error) > 0:
            display_mere = normal_relative_error.mean()
            display_mare = normal_relative_error.max()
        else:
            display_mere = 0.0
            display_mare = 0.0
    else:
        display_mere = mere
        display_mare = mare

    return CompareResult(
        passed=passed,
        dtype=dtype,
        threshold=threshold,
        mere=display_mere,
        mare=display_mare,
        max_diff=max_diff,
        mean_diff=mean_diff,
        mismatch_count=mismatch_count,
        total_count=total_count,
        mismatch_ratio=mismatch_count / total_count if total_count > 0 else 0.0,
        small_value_error_count=small_value_error_count,
        small_value_cpu_error_count=small_value_cpu_error_count,
        small_value_total_count=small_value_total_count,
        cancel_error_count=cancel_error_count,
        cancel_cpu_error_count=cancel_cpu_error_count,
        cancel_total_count=cancel_total_count,
        small_value_passed=small_value_passed,
        cancel_passed=cancel_passed,
        normal_total_count=normal_total_count,
        normal_passed=normal_passed,
        normal_mare=normal_mare,
        normal_mare_ratio=normal_mare_ratio,
        normal_mere_ratio=normal_mere_ratio,
        error_msg=normal_error_msg,
        failure_type=failure_type,
    )


def compare_tensors(output, golden, dtype="float32", threshold=None, native_output=None):
    """Compare one float output with its fp64 golden (same rule as cann-bench).

    threshold defaults to the cann-bench table value of ``dtype``; the output
    tensor's own dtype selects the per-output threshold and value-region
    limits, as in cann-bench.
    """
    if threshold is None:
        threshold = _threshold(_PRECISION_THR, dtype)
    try:
        out_dtype_str = str(output.dtype).replace("torch.", "")
        out_threshold = _threshold(_PRECISION_THR, out_dtype_str)
        result = _compare_single_tensor(output, golden, out_threshold, out_dtype_str, native_output)

        # cann-bench aggregates per-output metrics weighted by total_count;
        # with a single output that reduces to these expressions, kept as-is
        # so the float64 rounding is identical.
        total_count = result.total_count
        mere = (result.mere * total_count) / total_count if total_count > 0 else 0.0
        mean_diff = (result.mean_diff * total_count) / total_count if total_count > 0 else 0.0
        result_dtype, result_threshold = dtype, threshold
        if not result.passed:
            # cann-bench reports the dtype/threshold of the first failed output.
            result_dtype, result_threshold = out_dtype_str, out_threshold
        return CompareResult(
            passed=result.passed,
            dtype=result_dtype,
            threshold=result_threshold,
            mere=mere,
            mare=max(0.0, result.mare),
            max_diff=max(0.0, result.max_diff),
            mean_diff=mean_diff,
            mismatch_count=result.mismatch_count,
            total_count=total_count,
            mismatch_ratio=result.mismatch_count / total_count if total_count > 0 else 0.0,
            small_value_error_count=result.small_value_error_count,
            small_value_cpu_error_count=result.small_value_cpu_error_count,
            small_value_total_count=result.small_value_total_count,
            cancel_error_count=result.cancel_error_count,
            cancel_cpu_error_count=result.cancel_cpu_error_count,
            cancel_total_count=result.cancel_total_count,
            small_value_passed=result.small_value_passed,
            cancel_passed=result.cancel_passed,
            normal_total_count=result.normal_total_count,
            normal_passed=result.normal_passed,
            normal_mare=max(0.0, result.normal_mare),
            normal_mare_ratio=result.normal_mare_ratio,
            normal_mere_ratio=result.normal_mere_ratio,
            # cann-bench only forwards a per-output message for an invalid
            # same-precision reference.
            error_msg=result.error_msg if result.failure_type == _FAILURE_TYPE_REFERENCE_INVALID else None,
            failure_type=result.failure_type,
        )
    except Exception as e:  # noqa: BLE001
        # Same contract as cann-bench: a checker error is a failed comparison.
        return CompareResult(
            passed=False,
            dtype=dtype,
            threshold=threshold,
            error_msg=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
        )


# ---------------------------------------------------------------------------
# Data generation (cann-bench data/data_generator.py semantics, seeded)
# ---------------------------------------------------------------------------


def _gen_float(shape, dtype, min_val, max_val, gen):
    """uniform path: fp64 intermediate -> clamp to dtype range -> .to(dtype)."""
    finfo = torch.finfo(dtype)
    dmin, dmax = finfo.min, finfo.max
    min_val = max(min_val, dmin)
    max_val = min(max_val, dmax)
    range_val = max_val - min_val
    rand_f64 = torch.rand(shape, dtype=torch.float64, generator=gen)
    tensor_f64 = rand_f64 * range_val + min_val
    tensor_f64 = torch.clamp(tensor_f64, dmin, dmax)
    return tensor_f64.to(dtype)


def _gen_special(shape, dtype, min_f, max_f, gen):
    """special-value path (matches _gen_special): [-inf,inf] -> first/last
    5% of the flattened tensor are -inf/+inf; nan,nan -> ~50% NaN mask."""
    if math.isnan(min_f) and math.isnan(max_f):
        rand_base = torch.rand(shape, dtype=torch.float32, generator=gen)
        tensor = (rand_base * 2 - 1).to(dtype)
        nan_rand = torch.rand(shape, dtype=torch.float32, generator=gen)
        nan_mask = nan_rand < 0.5
        tensor[nan_mask] = float("nan")
        return tensor
    rand_base = torch.rand(shape, dtype=torch.float32, generator=gen)
    tensor = (rand_base * 2 - 1).to(dtype)
    flat = tensor.flatten()
    n = max(1, len(flat) // 20)
    if min_f == float("-inf") or max_f == float("inf"):
        flat[:n] = float("-inf")
        flat[-n:] = float("inf")
    return tensor


def gen_input(shape, dtype_str, value_range, gen):
    """Generate one input tensor with the eval generator's semantics."""
    dtype = torch.float16 if dtype_str == "float16" else torch.float32
    min_val, max_val = value_range

    def to_float(v):
        if v == "inf":
            return float("inf")
        if v == "-inf":
            return float("-inf")
        if v == "nan":
            return float("nan")
        return float(v)

    min_f = to_float(min_val) if isinstance(min_val, str) else float(min_val)
    max_f = to_float(max_val) if isinstance(max_val, str) else float(max_val)

    is_special = math.isnan(min_f) or math.isnan(max_f) or math.isinf(min_f) or math.isinf(max_f)
    if is_special:
        return _gen_special(shape, dtype, min_f, max_f, gen)
    if min_f == max_f:
        return torch.full(shape, min_f, dtype=dtype)
    return _gen_float(shape, dtype, min_f, max_f, gen)


# ---------------------------------------------------------------------------
# L0 case table (cases.yaml / DESIGN §9.2)
# ---------------------------------------------------------------------------
L0_CASES = [
    # (case_id, x_shape, grid_shape, dtype, interp, pad, ac, x_range, note)
    (1, [2, 32, 32, 32, 32], [2, 32, 32, 32, 3], "float16", "bilinear", "zeros", False, [-1, 1], "BP fp16 C32"),
    (2, [4, 64, 16, 16, 16], [4, 16, 16, 16, 3], "float32", "bilinear", "zeros", False, [-2, 2], "BP fp32 C64"),
    (3, [2, 128, 8, 8, 8], [2, 8, 8, 8, 3], "float16", "nearest", "zeros", True, [-3, 3], "nearest ac=T"),
    (4, [4, 64, 32, 32, 32], [4, 32, 32, 32, 3], "float32", "bilinear", "border", True, [-10, 10], "border ac=T"),
    (5, [2, 128, 64, 64, 64], [2, 64, 64, 64, 3], "float16", "nearest", "reflection", False, [-100, 100], "nearest reflection"),
    (6, [4, 256, 32, 32, 32], [4, 32, 32, 32, 3], "float32", "bilinear", "border", False, [-1000, 1000], "PS path C256 fp32"),
    (7, [3, 31, 31, 31, 31], [3, 31, 31, 31, 3], "float16", "bilinear", "zeros", False, [-0.1, 0.1], "prime shape"),
    (8, [2, 63, 15, 15, 15], [2, 15, 15, 15, 3], "float32", "nearest", "zeros", True, [-1, 2], "prime C nearest"),
    (9, [3, 47, 23, 23, 23], [3, 23, 23, 23, 3], "float16", "bilinear", "reflection", False, [-5, 10], "reflection prime"),
    (10, [5, 97, 43, 43, 43], [5, 43, 43, 43, 3], "float32", "bilinear", "zeros", True, [-50, 100], "tail-block regression"),
    (11, [2, 33, 33, 33, 33], [2, 33, 33, 33, 3], "float16", "bilinear", "border", True, [-65504, 65504], "fp16 dbound"),
    (12, [3, 7, 13, 17, 4001], [3, 7, 13, 17, 3], "float32", "nearest", "zeros", False, [-88, 88], "W=4001 wide row"),
    (13, [2, 31, 31, 31, 31], [2, 31, 31, 31, 3], "float16", "bilinear", "zeros", False, ["-inf", "inf"], "x inf values"),
    (14, [2, 11, 13, 17, 19], [2, 11, 13, 17, 3], "float32", "bilinear", "zeros", False, ["nan", "nan"], "x nan values"),
    (15, [4, 63, 31, 31, 31], [4, 31, 31, 31, 3], "float16", "nearest", "zeros", False, [0, 0], "all-zero input"),
    (16, [2, 16, 63, 63, 63], [2, 16, 63, 127, 3], "float32", "bilinear", "zeros", False, [-0.5, 0.5], "mixed Do!=D Wo!=W"),
    (17, [3, 63, 63, 127, 127], [3, 127, 63, 127, 3], "float16", "bilinear", "reflection", True, [-1, 3], "max fp16 sentinel"),
    (18, [2, 32, 15, 15, 15], [2, 15, 15, 15, 3], "float32", "nearest", "border", True, [-1000, 1000], "nearest border"),
    (19, [4, 31, 31, 31, 31], [4, 31, 31, 31, 3], "float16", "bilinear", "zeros", True, [-0.2, 0.2], "ac=T prime"),
    (20, [2, 63, 63, 127, 127], [2, 63, 63, 127, 3], "float32", "bilinear", "border", True, [-3, 6], "max fp32 sentinel"),
]

BASELINE_US = {
    1: 42.2,
    2: 41.2,
    3: 10.0,
    4: 329.6,
    5: 715.4,
    6: 1294.3,
    7: 55.9,
    8: 10.0,
    9: 34.2,
    10: 1502.7,
    11: 47.7,
    12: 153.9,
    13: 37.2,
    14: 10.0,
    15: 81.9,
    16: 174.6,
    17: 3790.2,
    18: 10.0,
    19: 74.5,
    20: 2730.3,
}

# ---------------------------------------------------------------------------
# dirty-allocator mode
# ---------------------------------------------------------------------------
_DIRTY_ALLOC = False
_POISON_ELEMS = 2**29


def _poison_npu_pool():
    if not _DIRTY_ALLOC:
        return
    t = torch.full((_POISON_ELEMS,), float("nan"), device="npu")
    del t


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------
def run_case(case, seed=0, verbose=True):
    (cid, xs, gs, dt, interp, pad, ac, xr, note) = case
    gen = torch.Generator()
    gen.manual_seed(seed * 100003 + cid)
    x = gen_input(xs, dt, xr, gen)
    grid = gen_input(gs, dt, [-1, 1], gen)

    # golden: CPU fp64 (eval fp64_cpu strategy)
    golden = torch.nn.functional.grid_sample(
        x.double(),
        grid.double(),
        mode=interp,
        padding_mode=pad,
        align_corners=ac,
    )
    # native: CPU same-dtype (checker fallback reference)
    native = torch.nn.functional.grid_sample(
        x,
        grid,
        mode=interp,
        padding_mode=pad,
        align_corners=ac,
    )

    x_npu = x.to("npu")
    grid_npu = grid.to("npu")
    _poison_npu_pool()

    t0 = time.perf_counter()
    y = grid_sampler_3d(
        x_npu,
        grid_npu,
        interpolation_mode=interp,
        padding_mode=pad,
        align_corners=ac,
    )
    torch.npu.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3

    expected_shape = (xs[0], xs[1]) + tuple(gs[1:4])  # (N, C, Do, Ho, Wo)
    ok_shape = tuple(y.shape) == expected_shape
    if not ok_shape:
        print(f"  case {cid:02d}: [PRECISION_FAIL] shape mismatch {tuple(y.shape)} != {expected_shape}")
        return False, {}, wall_ms
    if y.dtype != x.dtype:
        print(f"  case {cid:02d}: [PRECISION_FAIL] dtype mismatch {y.dtype} != {x.dtype}")
        return False, {}, wall_ms
    if not y.is_contiguous():
        print(f"  case {cid:02d}: [PRECISION_FAIL] output not contiguous")
        return False, {}, wall_ms

    dtype_str = "float16" if dt == "float16" else "float32"
    res = compare_tensors(
        output=y,
        golden=golden,
        dtype=dtype_str,
        native_output=native,
    )
    passed = res.passed
    metrics = {
        "mere": res.mere,
        "mare": res.mare,
        "max_diff": res.max_diff,
        "mismatch": res.mismatch_count,
        "total": res.total_count,
        "small_err": res.small_value_error_count,
        "cancel_err": res.cancel_error_count,
        # cann-bench's CompareResult has no per-element normal-domain error
        # count (only normal_passed / normal_*_ratio); tolerate both versions.
        "normal_err": getattr(res, "normal_error_count", None),
    }
    if verbose:
        thr = res.threshold
        status = "PASS" if passed else "FAIL"
        extra = ""
        if not passed:
            extra = (
                f" | sv={res.small_value_error_count}"
                f" ca={res.cancel_error_count}"
                f" normal_passed={getattr(res, 'normal_passed', None)}"
                f" msg={res.error_msg or ''}"
            )
        print(
            f"  case {cid:02d} [{note}]: [PRECISION_{status}] "
            f"mere={res.mere:.3e} mare={res.mare:.3e} "
            f"thr={thr:.2e} max_diff={res.max_diff:.3e}{extra}"
        )
    return passed, metrics, wall_ms


def test_l0(cases=None, raise_on_failure=True):
    print("=== L0 (cases.yaml 20 cases, eval-checker aligned) ===")
    all_pass = True
    results = {}
    for case in L0_CASES:
        if cases and case[0] not in cases:
            continue
        try:
            passed, metrics, wall_ms = run_case(case)
            results[case[0]] = (passed, metrics, wall_ms)
            all_pass = all_pass and passed
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"  case {case[0]:02d}: [PRECISION_FAIL] exception {type(e).__name__}: {str(e)[:300]}")
            results[case[0]] = (False, {}, -1)
            all_pass = False
    n_pass = sum(1 for v in results.values() if v[0])
    print(f"L0 summary: {n_pass}/{len(results)} pass")
    if raise_on_failure:
        # A case that raised is recorded above as a failed case.
        failed = [cid for cid, v in results.items() if not v[0]]
        assert results, "L0: no case was executed"
        assert not failed, f"L0 gate failed for cases: {failed}"
        # pytest mode: raise above, or return None (a status would be ignored).
        return None
    return all_pass, results


# ---------------------------------------------------------------------------
# L1 case table (scenario B extension; deterministic shapes with forced
# tails/primes on DOUT%ITN, C%16, W%Wc and the h-batch tail; tags map to
# the coverage-matrix dimensions)
# (x_shape, grid_shape, dtype, interp, pad, ac, x_range, tags)
L1_CASES = [
    (
        [1, 64, 16, 16, 16],
        [1, 32, 32, 32, 3],
        "float16",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED", "D-VALRANGE-S", "D-SHAPE-RANK-5"],
    ),
    (
        [2, 32, 8, 8, 8],
        [2, 1, 1, 65, 3],
        "float16",
        "bilinear",
        "zeros",
        False,
        [-2, 2],
        ["D-DTYPE-fp16", "D-SHAPE-TAIL-1", "D-VALRANGE-S"],
    ),  # DOUT=65 %32=1
    (
        [2, 33, 8, 8, 8],
        [2, 2, 2, 12, 3],
        "float32",
        "bilinear",
        "zeros",
        False,
        [-10, 10],
        ["D-DTYPE-fp32", "D-SHAPE-TAIL-MID", "D-VALRANGE-M"],
    ),  # C=33, DOUT=48
    (
        [1, 7, 3, 5, 11],
        [1, 3, 5, 11, 3],
        "float16",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp16", "D-SHAPE-PRIME"],
    ),  # all-prime C/D/H/W + DOUT=165
    (
        [1, 16, 1, 1, 8],
        [1, 1, 1, 8, 3],
        "float32",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp32", "D-SHAPE-EDGE"],
    ),  # degenerate D=H=1
    (
        [1, 16, 4, 4, 4],
        [1, 1, 1, 1, 3],
        "float16",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp16", "D-SHAPE-EDGE"],
    ),  # single output position
    (
        [1, 32, 8, 8, 8],
        [1, 8, 8, 8, 3],
        "float32",
        "bilinear",
        "zeros",
        False,
        [-1000, 1000],
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-VALRANGE-L"],
    ),
    (
        [1, 32, 8, 8, 8],
        [1, 8, 8, 8, 3],
        "float16",
        "bilinear",
        "zeros",
        False,
        [-5, 10],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED", "D-VALRANGE-ASYM"],
    ),
    (
        [1, 32, 8, 8, 8],
        [1, 8, 8, 8, 3],
        "float16",
        "nearest",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED", "D-PARAM-interpolation_mode"],
    ),
    (
        [1, 32, 8, 8, 8],
        [1, 8, 8, 8, 3],
        "float32",
        "bilinear",
        "border",
        False,
        [-1, 1],
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-PARAM-padding_mode"],
    ),
    (
        [1, 32, 8, 8, 8],
        [1, 8, 8, 8, 3],
        "float16",
        "bilinear",
        "reflection",
        False,
        [-1, 1],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED", "D-PARAM-padding_mode"],
    ),
    (
        [1, 32, 8, 8, 8],
        [1, 8, 8, 8, 3],
        "float32",
        "bilinear",
        "zeros",
        True,
        [-1, 1],
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-PARAM-align_corners"],
    ),
    (
        [2, 24, 6, 10, 12],
        [2, 5, 3, 17, 3],
        "float16",
        "nearest",
        "reflection",
        True,
        [-3, 6],
        ["D-DTYPE-fp16", "D-SHAPE-PRIME", "D-PARAM-interpolation_mode", "D-PARAM-padding_mode", "D-PARAM-align_corners", "D-VALRANGE-ASYM"],
    ),
    (
        [1, 130, 10, 10, 10],
        [1, 10, 10, 10, 3],
        "float32",
        "bilinear",
        "border",
        False,
        [-1, 1],
        ["D-DTYPE-fp32", "D-SHAPE-TAIL-MID"],
    ),  # C=130 -> C_pad=144 tail
    # ---- stage-1 / PS UB-budget regressions (910B3: the over-budget shapes
    # died with an aicore exception before _pick_tiles gated them) ----
    (
        [1, 32, 8, 8, 740],
        [1, 8, 8, 8, 3],
        "float16",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED"],
    ),  # W between the two chunk budgets: task-B pool shrinks 512 -> 256
    (
        [1, 240, 4, 4, 64],
        [1, 4, 4, 64, 3],
        "float32",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED"],
    ),  # w-chunk narrowed 64 -> 48 so the two transpose buffers fit
    (
        [1, 272, 2, 2, 8],
        [1, 2, 2, 8, 3],
        "float32",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED"],
    ),  # scalar-weight path at its budget edge (largest fp32 C accepted)
    (
        [1, 464, 2, 2, 8],
        [1, 2, 2, 8, 3],
        "float16",
        "bilinear",
        "zeros",
        False,
        [-1, 1],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED"],
    ),  # scalar-weight path at its budget edge (largest fp16 C accepted)
]

# coverage manifest (pure literal: the checker only parses literals).
# L1 counts come from the L1_CASES tags; Boundary/L2 counts from their
# case tables below.
COVERAGE_CATEGORY = "Fusion"
COVERAGE_MANIFEST = {
    "D-DTYPE-fp16": 10,
    "D-DTYPE-fp32": 8,
    "D-SHAPE-ALIGNED": 11,
    "D-SHAPE-TAIL-1": 1,
    "D-SHAPE-TAIL-MID": 2,
    "D-SHAPE-PRIME": 2,
    "D-SHAPE-EDGE": 2,
    "D-SHAPE-RANK-5": 18,
    "D-VALRANGE-S": 2,
    "D-VALRANGE-M": 1,
    "D-VALRANGE-L": 1,
    "D-VALRANGE-ASYM": 2,
    "D-PARAM-interpolation_mode": 2,
    "D-PARAM-padding_mode": 3,
    "D-PARAM-align_corners": 2,
    "D-SPECIAL-INF": 1,
    "D-SPECIAL-NAN": 1,
    "D-SPECIAL-ZERO": 1,
    "D-SPECIAL-DBOUND": 1,
    "D-EXC-DTYPE": 3,
    "D-EXC-SHAPE": 4,
}

COVERAGE_NA = {
    # x and grid are fixed 5D by the operator schema; no other rank exists
    # in the supported domain, so only D-SHAPE-RANK-5 applies.
    "D-SHAPE-RANK-2": "operator schema is 5D-only (proto shape_support)",
    "D-SHAPE-RANK-3": "operator schema is 5D-only (proto shape_support)",
    "D-SHAPE-RANK-4": "operator schema is 5D-only (proto shape_support)",
    # bf16/int dtypes are not in proto.yaml
    "D-DTYPE-bf16": "proto.yaml declares fp16/fp32 only",
}


def _l1_tuple_to_case(cid, case):
    (xs, gs, dt, interp, pad, ac, xr, tags) = case
    return (cid, xs, gs, dt, interp, pad, ac, xr, ",".join(t.replace("D-", "") for t in tags))


def test_l1(raise_on_failure=True):
    print("=== L1 (functional: forced tails/primes + param matrix) ===")
    all_pass = True
    failed = []
    for i, case in enumerate(L1_CASES):
        c = _l1_tuple_to_case(100 + i, case)
        ok = False
        try:
            passed, metrics, wall_ms = run_case(c, seed=1, verbose=False)
            tag = "PASS" if passed else "FAIL"
            print(
                f"  l1_{101 + i:02d} [{c[8][:60]}]: [PRECISION_{tag}] "
                f"mere={metrics.get('mere', float('nan')):.3e} "
                f"mare={metrics.get('mare', float('nan')):.3e}"
            )
            ok = passed
        except Exception as e:  # noqa: BLE001
            print(f"  l1_{101 + i:02d}: [PRECISION_FAIL] exception {type(e).__name__}: {str(e)[:200]}")
        if not ok:
            failed.append(f"l1_{101 + i:02d}")
        all_pass = all_pass and ok
    print(f"L1 summary: {'all pass' if all_pass else 'FAILED'} ({len(L1_CASES)} cases)")
    if raise_on_failure:
        assert not failed, f"L1 functional failed for: {failed}"
        return None
    return all_pass, {}


def test_ub_budget_gate(raise_on_failure=True):
    """Host-side UB budget gate: a channel count whose sampling buffers exceed
    the planning budget must be rejected by _pick_tiles before any kernel
    launch (on 910B3 these shapes died with an aicore exception instead)."""
    print("=== UB budget gate (over-budget C rejected before kernel launch) ===")
    grid32 = torch.rand(1, 2, 2, 8, 3, dtype=torch.float32) * 2 - 1
    all_pass = True
    for name, xs, dtype_str in (
        ("c320_fp32", [1, 320, 2, 2, 8], "float32"),
        ("c512_fp16", [1, 512, 2, 2, 8], "float16"),
    ):
        td = torch.float32 if dtype_str == "float32" else torch.float16
        x = (torch.rand(*xs, dtype=torch.float32) * 2 - 1).to(td)
        grid = grid32.to(td)
        try:
            grid_sampler_3d(x.to("npu"), grid.to("npu"))
            print(f"  [FAIL] {name}: C={xs[1]} ({dtype_str}) was not rejected")
            all_pass = False
        except ValueError as e:
            print(f"  [PASS] {name}: rejected ({type(e).__name__}: {str(e)[:90]}...)")
        except Exception as e:  # noqa: BLE001
            print(f"  [FAIL] {name}: unexpected {type(e).__name__}: {str(e)[:120]}")
            all_pass = False
    if raise_on_failure:
        assert all_pass, "UB budget gate did not reject over-budget channel counts"
        return None
    return all_pass, {}


def _run_exception(name, fn):
    """L2: illegal input must be rejected (raise = PASS, silent = WARN)."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        print(f"  [BOUNDARY_PASS] l2 {name}: rejected ({type(e).__name__})")
        return True
    print(f"  [BOUNDARY_WARN] l2 {name}: illegal input NOT rejected")
    return False


def test_l2(raise_on_failure=True):
    print("=== L2 (negative: illegal inputs must be rejected) ===")
    x16 = torch.randn(1, 8, 4, 4, 4, dtype=torch.float16)
    g16 = torch.rand(1, 4, 4, 4, 3, dtype=torch.float16) * 2 - 1
    x32 = torch.randn(1, 8, 4, 4, 4, dtype=torch.float32)
    g32 = torch.rand(1, 4, 4, 4, 3, dtype=torch.float32) * 2 - 1

    not_rejected = []
    for name, fn in (
        ("x_int32_dtype", lambda: grid_sampler_3d(x16.int().to("npu"), g16.to("npu"))),
        ("x_float64_dtype", lambda: grid_sampler_3d(x16.double().to("npu"), g16.double().to("npu"))),
        ("dtype_mismatch", lambda: grid_sampler_3d(x16.to("npu"), g32.to("npu"))),
        ("x_4d_shape", lambda: grid_sampler_3d(x16.view(8, 4, 4, 16).to("npu"), g16.to("npu"))),
        ("grid_last_dim_2", lambda: grid_sampler_3d(x16.to("npu"), g16[..., :2].contiguous().to("npu"))),
        ("batch_mismatch", lambda: grid_sampler_3d(x16.to("npu"), torch.cat([g16, g16], 0).to("npu"))),
        ("bad_interp_mode", lambda: grid_sampler_3d(x16.to("npu"), g16.to("npu"), interpolation_mode="bicubic")),
        ("bad_padding_mode", lambda: grid_sampler_3d(x32.to("npu"), g32.to("npu"), padding_mode="replicate")),
    ):
        if not _run_exception(name, fn):
            not_rejected.append(name)
    if raise_on_failure:
        assert not not_rejected, f"L2 illegal input not rejected: {not_rejected}"
        return None
    # Script mode keeps L2 warnings non-blocking (unchanged).
    return True, {}


# The only boundary case allowed to WARN: "grid_inf_nan_fp32" puts inf/nan into
# `grid`. That is legal input outside the eval distribution, and the kernel's
# numerics for it legitimately differ from PyTorch (different NaN positions), so
# its WARN is recorded and does not block. Every other boundary case must pass.
_BOUNDARY_WARN_ALLOWED = ("grid_inf_nan_fp32",)


def _run_boundary(name, dtype_str, fn):
    """Boundary: legal special values, precision-checked (WARN on fail).

    Returns the printed tag ("PASS" / "WARN"), or "ERROR" when the case raised.
    """
    try:
        out, golden, native = fn()
        res = compare_tensors(output=out, golden=golden, dtype=dtype_str, native_output=native)
        tag = "PASS" if res.passed else "WARN"
        print(f"  [BOUNDARY_{tag}] boundary {name} dtype={dtype_str} mere={res.mere:.3e} mare={res.mare:.3e} max_diff={res.max_diff:.3e}")
    except Exception as e:  # noqa: BLE001
        print(f"  [BOUNDARY_WARN] boundary {name} dtype={dtype_str}: {type(e).__name__}: {str(e)[:150]}")
        return "ERROR"
    return tag


def _boundary_case(x, grid, interp="bilinear", pad="zeros", ac=False):
    golden = torch.nn.functional.grid_sample(x.double(), grid.double(), mode=interp, padding_mode=pad, align_corners=ac)
    native = torch.nn.functional.grid_sample(x, grid, mode=interp, padding_mode=pad, align_corners=ac)
    y = grid_sampler_3d(x.to("npu"), grid.to("npu"), interpolation_mode=interp, padding_mode=pad, align_corners=ac)
    torch.npu.synchronize()
    return y, golden, native


def test_boundary(raise_on_failure=True):
    print("=== Boundary (legal special values, non-blocking) ===")
    torch.manual_seed(7)
    problems = []

    def check(name, dtype_str, fn):
        status = _run_boundary(name, dtype_str, fn)
        # The documented exemption is about numerics only: a case that raised
        # is never accepted, whoever it is.
        if status == "ERROR":
            problems.append(f"{name} (raised)")
        elif status == "WARN" and name not in _BOUNDARY_WARN_ALLOWED:
            problems.append(f"{name} (precision)")

    def mk_inf_f16():
        x = (torch.rand(1, 8, 4, 4, 4) * 2 - 1).to(torch.float16)
        x.flatten()[0::17] = float("inf")
        x.flatten()[8::23] = float("-inf")
        g = (torch.rand(1, 4, 4, 4, 3) * 2 - 1).to(torch.float16)
        return x, g

    check("x_inf_fp16", "float16", lambda: _boundary_case(*mk_inf_f16()))

    def mk_nan_f32():
        x = (torch.rand(1, 8, 4, 4, 4) * 2 - 1).float()
        m = torch.rand(x.shape) < 0.3
        x[m] = float("nan")
        g = (torch.rand(1, 4, 4, 4, 3) * 2 - 1).float()
        return x, g

    check("x_nan_fp32", "float32", lambda: _boundary_case(*mk_nan_f32()))

    def mk_zero():
        x = torch.zeros(2, 16, 4, 4, 4, dtype=torch.float16)
        g = torch.zeros(2, 4, 4, 4, 3, dtype=torch.float16)
        return x, g

    check("all_zero", "float16", lambda: _boundary_case(*mk_zero()))

    def mk_dbound():
        x = (torch.rand(1, 8, 4, 4, 4) * 2 - 1).to(torch.float16) * 65504
        g = (torch.rand(1, 4, 4, 4, 3) * 2 - 1).to(torch.float16)
        return x, g

    check("fp16_dbound", "float16", lambda: _boundary_case(*mk_dbound()))

    def mk_grid_special():
        # inf/nan IN THE GRID (legal input, outside the eval distribution):
        # the kernel must stay memory-safe; numerics may legitimately differ
        # from torch (documented WARN-allowed)
        x = (torch.rand(1, 8, 4, 4, 4) * 2 - 1).float()
        g = (torch.rand(1, 4, 4, 4, 3) * 2 - 1).float()
        g.flatten()[3::29] = float("inf")
        g.flatten()[11::37] = float("nan")
        return x, g

    check("grid_inf_nan_fp32", "float32", lambda: _boundary_case(*mk_grid_special()))
    if raise_on_failure:
        assert not problems, f"boundary failed: {problems}"
        return None
    # Script mode keeps Boundary warnings non-blocking (unchanged).
    return True, {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="l0", choices=["l0", "all", "l1", "l2", "boundary"])
    parser.add_argument("--dirty", action="store_true", help="poison the NPU allocator pool before each case")
    parser.add_argument("--cases", default="", help="comma-separated L0 case ids")
    parser.add_argument("--perf", action="store_true", help="also print wall-time per case")
    args = parser.parse_args()

    tilelang.disable_cache()
    global _DIRTY_ALLOC
    _DIRTY_ALLOC = args.dirty
    if _DIRTY_ALLOC:
        print("[dirty-allocator mode enabled]")

    cases = None
    if args.cases:
        cases = set(int(c) for c in args.cases.split(",") if c.strip())

    ok = True
    # Script mode: the levels report by return value, they do not raise.
    if args.level in ("l0", "all"):
        l0_ok, l0_res = test_l0(cases, raise_on_failure=False)
        ok = ok and l0_ok
        if args.perf:
            print("wall-times (ms):", {k: round(v[2], 2) for k, v in l0_res.items()})
    # Evaluate every requested level first (`and ok` last): `ok and test_x()`
    # short-circuits and silently skips L1/L2/Boundary whenever L0 fails.
    if args.level in ("all", "l1"):
        ok = test_l1(raise_on_failure=False)[0] and ok
        ok = test_ub_budget_gate(raise_on_failure=False)[0] and ok
    if args.level in ("all", "l2"):
        ok = test_l2(raise_on_failure=False)[0] and ok
    if args.level in ("all", "boundary"):
        ok = test_boundary(raise_on_failure=False)[0] and ok

    if ok:
        print("Test Passed!")
        sys.exit(0)
    else:
        print("Test FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
