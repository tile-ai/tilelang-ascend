# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Conv2D layered test suite (DESIGN.md rev1 9.2/9.3): L0 gate + scenario-B
expansion -- L1 functional (irregular/tail/prime shapes, non-flat cid,
asymmetric pads, sh!=sw, dilation, bias=None, value ranges), L2 negative
(host schema rejections), Boundary special values (+-65504/Inf/NaN/zero/
cancellation/huge-finite F-9 probe), and the official CANN-Bench layer (the
20 cases of tasks/level3/conv_2d/cases.yaml, blocking).

Golden: fp64 torch conv2d on CPU (DESIGN.md 9.1, upcast on CPU); native
reference: the same conv on ORIGINAL-dtype CPU inputs (bench checker's b,
rev1 9.1).

Precision gates (DESIGN.md 9.3 rev1):
  main gate (blocking, all dtypes, unchanged from rev0): mixed tolerance
  |a-g| <= atol + rtol*|g| with matched_ratio >= 0.99 AND max_abs <= limit
  on both-finite positions.
  side gate G1/G2 (blocking for fp32; reference-only for fp16/bf16):
  bench-aligned avg-MERE metrics on the cast-golden baseline -- G1
  mere_overall < 2^-13, G2 mere_normal < 2^-13 AND mare_normal < 10*2^-13.
  Inline replica of cann-bench compare.py (constants hardcoded from
  src/kernel_eval/utils/{compare,thresholds}.py @ master 1d22ee7; semantics
  cross-validated 22/22 zero-drift, DESIGN.md 0.3 -- the remote NPU env does
  not guarantee the cann-bench repo importable).
  G3 special-value contract (blocking, all dtypes): NaN mask strict; Inf
  same-sign double-Inf excluded from the stats, single-side Inf saturated to
  +-finfo(dtype).max and compared by rel, opposite-sign double-Inf fails
  (rev1 9.1).  A failure caused ONLY by golden-non-finite propagation
  differences (every finite position passes main + side gates) classifies as
  a non-blocking hilo_inf_propagation WARN (10-F10) at the Boundary layer.
  Region diagnostics (small/cancel/normal violation counts, npu/native
  ratios) and the rev0 mere_v0_compat metric are reported non-blocking for
  drift monitoring / history comparison.

bf16 runs BOTH the native-gemm and the double-cast fallback pipeline (both
must pass).  L0 seeds are frozen via zlib.crc32(name) (rev1 9.2,
PYTHONHASHSEED-proof; frozen table in DESIGN.md 9.2).

Official layer (blocking, `--level official`, part of `--level all`): the 20
CANN-Bench level3/conv_2d cases are frozen in OFFICIAL_CASES (tasks-v2.1.0
cases.yaml) and fed the official generator semantics (uniform value_range
endpoints, official per-case seed, fp64 draw -> dtype cast).  Its gate is the
official compare.py stage-1: overall MERE < THR AND overall MARE < 10*THR,
plus the 9.1 special-value contract.  The 9.3 main-gate ABSOLUTE cap
(max_abs <= 1e-1/1e0/1e-2) is scale dependent and cannot gate this layer --
official outputs reach |y| ~ 1e3 (c11/c14) .. 1e34 (c13), where a single
output ULP already exceeds the cap for a perfect kernel -- so `main93` is
printed per case as a diagnostic only.  L0/L1 keep the unchanged 9.3 stack.
"""

import argparse
import hashlib
import sys
import zlib

import torch
import torch.nn.functional as F

import tilelang

import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv2d  # noqa: E402
from conv2d import conv_2d  # noqa: E402


def golden_conv2d(x, weight, bias, strides, pads, dilations):
    """fp64 golden: upcast on CPU (cast on device would silently drop to
    fp32 under torch_npu, debug_log attempt-3 hygiene #4), groups=1."""
    x64 = x.cpu().double()
    w64 = weight.cpu().double()
    b64 = bias.cpu().double() if bias is not None else None
    pt, pb, pl, pr = pads
    xp = F.pad(x64, (pl, pr, pt, pb))
    return F.conv2d(
        xp,
        w64,
        b64,
        stride=list(strides),
        padding=0,
        dilation=list(dilations),
        groups=1,
    )


def native_conv2d(x, weight, bias, strides, pads, dilations):
    """Same-precision reference (bench checker's b): the golden function run
    on ORIGINAL-dtype CPU inputs (evaluator _bench_reference_func fallback;
    conv_2d has no <op>_bench hook).  rev1 9.1 -- feeds the 9.3 region
    diagnostics (npu/native violation-count ratios)."""
    xc = x.detach().cpu()
    wc = weight.detach().cpu()
    bc = bias.detach().cpu() if bias is not None else None
    pt, pb, pl, pr = pads
    xp = F.pad(xc, (pl, pr, pt, pb))
    return F.conv2d(
        xp,
        wc,
        bc,
        stride=list(strides),
        padding=0,
        dilation=list(dilations),
        groups=1,
    )


def _safe_native(x, weight, bias, strides, pads, dilations):
    """Best-effort native reference: diagnostics only, never gates."""
    try:
        return native_conv2d(x, weight, bias, strides, pads, dilations)
    except Exception:  # noqa: BLE001
        return None


def get_precision(dtype):
    """(atol, rtol, max_abs_error_limit, required_matched_ratio) per dtype."""
    return {
        "float16": (2**-14, 2**-9, 1e-1, 0.99),
        "bfloat16": (2**-10, 2**-6, 1e0, 0.99),
        "float32": (2**-16, 2**-10, 1e-2, 0.99),
    }[dtype]


# ---- bench checker constants, hardcoded from cann-bench
# src/kernel_eval/utils/{compare,thresholds}.py @ master 1d22ee7 (rev1 9.3;
# semantics cross-validated 22/22 zero-drift against the real checker,
# DESIGN.md 0.3 -- the remote NPU env does not guarantee cann-bench
# importable; grid_sampler_3d inline-replica precedent). ----
BENCH_THR = {"float16": 2**-10, "bfloat16": 2**-7, "float32": 2**-13}
BENCH_SMALL_THR = {"float16": 2**-11, "bfloat16": 2**-8, "float32": 2**-14}
BENCH_SMALL_ERR = {"float16": 2**-16, "bfloat16": 2**-16, "float32": 2**-30}
BENCH_CANCEL_BOUND = {"float16": 2**-5, "bfloat16": 2**-3, "float32": 2**-8}
BENCH_CANCEL_ZERO = {"float16": 2**-5, "bfloat16": 2**-3, "float32": 2**-8}
BENCH_REL_EPS = 1e-7
_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def _margin(gate_value, thr):
    """Gate margin thr/value; inf when the metric is exactly zero."""
    if gate_value == 0.0:
        return float("inf")
    return thr / gate_value


def _e(x):
    """Format a float metric (nan/inf stay readable for F-9 data)."""
    return f"{x:.3e}"


def _mx(m):
    """Format a gate margin."""
    if m == float("inf"):
        return "inf"
    return f"{m:.2f}x" if m < 100 else f"{m:.0f}x"


def _p(v):
    """Format an optional (native-side) count."""
    return "na" if v is None else str(v)


def _print_case(name, shape, dtype, r, tag_suffix="", tags=None):
    """Blocking-layer (L0/L1) result line + fp32 region diagnostics."""
    tag = "PASS" if r["passed"] else "FAIL"
    if dtype == "float32":
        gate = f"G1={'PASS' if r['g1'] else 'FAIL'}({_mx(r['g1_margin'])}) G2={'PASS' if r['g2'] else 'FAIL'}({_mx(r['g2_margin'])})"
    else:
        gate = f"side_ref={'PASS' if (r['g1'] and r['g2']) else 'REF-FAIL'}"
    tstr = f" tags={tags}" if tags else ""
    print(
        f"[PRECISION_{tag}] {name}{tag_suffix} shape={list(shape)} dtype={dtype} "
        f"matched_ratio={r['ratio']:.4f} max_abs={_e(r['max_abs'])} "
        f"mere_overall={_e(r['mere_overall'])} mare_normal={_e(r['mare_normal'])} "
        f"mere_v0={_e(r['mere_v0_compat'])} {gate} "
        f"special={'PASS' if r['special_passed'] else 'FAIL'}{tstr}"
    )
    if dtype == "float32":
        _print_region(name, r)


def _print_region(name, r):
    """Non-blocking region diagnostics (9.3): small/cancel/normal violation
    counts as npu/native pairs (native = original-dtype CPU conv, the bench
    checker's b reference)."""
    print(
        f"[REGION] {name} valid={r['n_valid']}/{r['numel']} "
        f"normal={r['n_normal']} small={r['n_small']} cancel={r['n_cancel']} "
        f"violations sv={r['sv'][0]}/{_p(r['sv'][1])} "
        f"ca={r['ca'][0]}/{_p(r['ca'][1])} "
        f"nm={r['nm'][0]}/{_p(r['nm'][1])} (npu/native)"
    )


def _print_f9_data(name, r):
    """F-9 adjudication data (bench Season2 case13 +-1e17 class): output
    mode, NaN/Inf counts, matched count and metric values -- recorded
    verbatim for the Orchestrator escalation (DESIGN.md 10-F9)."""
    frac_nan = r["nan_a"] / r["numel"] if r["numel"] else 0.0
    mode = "NaN-propagation" if frac_nan > 0.5 else "finite(saturated-or-wrong-value)"
    print(
        f"[F-9 DATA] {name}: mode={mode} nan_out={r['nan_a']}/{r['numel']} "
        f"inf_out={r['inf_a']} golden_finite={r['numel'] - r['nan_g'] - r['inf_g']} "
        f"matched={r['matched']}/{r['numel']} mere_overall={_e(r['mere_overall'])} "
        f"mare_normal={_e(r['mare_normal'])} mere_v0={_e(r['mere_v0_compat'])}"
    )


def check_precision(actual, golden64, dtype, native=None):
    """DESIGN.md 9.3 rev1 gate stack.

    Main gate (blocking): mixed tolerance on both-finite positions.
    G3 (blocking, all dtypes): NaN mask strict + Inf saturation contract.
    G1/G2 (blocking for fp32, reference otherwise): bench-aligned avg-MERE
    metrics on the cast-golden baseline (inline checker replica).
    Region diagnostics + mere_v0_compat: reported non-blocking.
    """
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    tdt = _TORCH_DTYPE[dtype]
    a = actual.detach().to(device="cpu", dtype=torch.float64)
    g = golden64.detach().to(device="cpu", dtype=torch.float64)
    g32 = g.to(tdt).to(torch.float64)  # cast-golden (checker baseline)
    fin_a, fin_g = torch.isfinite(a), torch.isfinite(g)

    # ---- main gate: mixed tolerance on both-finite positions ----
    main_mask = fin_a & fin_g
    n_main = int(main_mask.sum())
    if n_main:
        am, gm = a[main_mask], g[main_mask]
        abs_err = (am - gm).abs()
        within = abs_err <= (atol + rtol * gm.abs())
        ratio = within.float().mean().item()
        max_abs = abs_err.max().item()
        matched = int(within.sum())
        main_ok = ratio >= required_ratio and max_abs <= max_abs_limit
    else:
        ratio, max_abs, matched = 0.0, float("nan"), 0
        # no both-finite positions: a kernel that is non-finite where the
        # golden is finite is a real numeric failure (G3 flags it too); if
        # the golden itself has no finite positions the verdict rides on G3
        main_ok = not bool((~fin_a & fin_g).any())

    # ---- G3 + side-gate metrics: inline checker replica (rev1 9.3) ----
    o64, gt = a.clone(), g32.clone()
    nan_o, nan_gt = torch.isnan(o64), torch.isnan(gt)
    nan_mask_ok = torch.equal(nan_o, nan_gt)
    inf_match = torch.zeros_like(o64, dtype=torch.bool)
    io, ig = torch.isinf(o64), torch.isinf(gt)
    both_inf = io & ig
    inf_sign_ok = True
    if bool((io | ig).any()):
        mism = io != ig
        if bool(mism.any()):
            # single-side Inf -> saturate to +-finfo(dtype).max, keep comparing
            maxf = float(torch.finfo(tdt).max)
            m1 = io & ~ig
            o64[m1] = torch.sign(o64[m1]) * maxf
            m2 = ig & ~io
            gt[m2] = torch.sign(gt[m2]) * maxf
        if bool(both_inf.any()):
            inf_sign_ok = bool((torch.sign(o64[both_inf]) == torch.sign(gt[both_inf])).all())
            # same-sign double-Inf positions are excluded from all statistics
            inf_match[both_inf] = inf_sign_ok
    special_passed = nan_mask_ok and inf_sign_ok

    diff = (o64 - gt).abs()
    gabs = gt.abs()
    rel = diff / (gabs + BENCH_REL_EPS)
    valid = ~(torch.isnan(rel) | torch.isinf(rel) | inf_match)
    n_valid = int(valid.sum())
    thr = BENCH_THR[dtype]
    mthr = 10 * thr
    if n_valid:
        mere_overall = float(rel[valid].mean())
        mare_overall = float(rel[valid].max())
    else:
        mere_overall, mare_overall = 0.0, 0.0
    small = (gabs < BENCH_SMALL_THR[dtype]) & valid
    cancel = (o64.abs() < BENCH_CANCEL_ZERO[dtype]) & (gabs < BENCH_CANCEL_BOUND[dtype]) & (gabs >= BENCH_SMALL_THR[dtype]) & valid
    normal = (~small) & (~cancel) & valid
    n_norm = int(normal.sum())
    if n_norm:
        mere_normal = float(rel[normal].mean())
        mare_normal = float(rel[normal].max())
    else:
        mere_normal, mare_normal = 0.0, 0.0
    g1 = mere_overall < thr
    g2 = (mere_normal < thr) and (mare_normal < mthr)

    # region diagnostics (non-blocking, checker-aligned counts): npu/native
    sv_n = int((small & (diff > BENCH_SMALL_ERR[dtype])).sum())
    ca_n = int((cancel & (rel > mthr)).sum())
    nm_n = int((normal & (rel > mthr)).sum())
    sv_c = ca_c = nm_c = None
    mere_normal_native = mare_normal_native = None
    if native is not None:
        n64 = native.detach().to(device="cpu", dtype=torch.float64)
        ndiff = (n64 - gt).abs()
        nrel = ndiff / (gabs + BENCH_REL_EPS)
        sv_c = int((small & (ndiff > BENCH_SMALL_ERR[dtype])).sum())
        ca_c = int((cancel & (nrel > mthr)).sum())
        nm_c = int((normal & (nrel > mthr)).sum())
        if int(normal.sum()):
            mere_normal_native = float(nrel[normal].mean())
            mare_normal_native = float(nrel[normal].max())
        else:
            mere_normal_native, mare_normal_native = 0.0, 0.0

    # rev0-compat diagnostic (non-blocking): per-element MAX rel vs the fp64
    # golden, eps floor 1e-30, old cancellation exemption -- history compare
    # with debug_log attempts 1-4 only, never gates.
    if int(fin_g.sum()):
        gf = g[fin_g]
        abs_err0 = (a[fin_g] - gf).abs()
        max_g = gf.abs().max().item()
        denom = torch.maximum(gf.abs(), torch.full_like(gf, 1e-30))
        rel0 = abs_err0 / denom
        small0 = gf.abs() < (1e-3 * max_g)
        cancel0 = small0 & (abs_err0 <= 1e-2 * max_g)
        rel0 = torch.where(cancel0, torch.zeros_like(rel0), rel0)
        mere_v0_compat = rel0.max().item() if rel0.numel() else 0.0
    else:
        mere_v0_compat = 0.0

    # ---- rev1 9.1-3 deviation classification: a failure caused ONLY by
    # propagation differences at golden-non-finite positions (kernel NaN /
    # opposite-sign Inf / saturated value on Inf-contaminated positions)
    # while every finite position passes main + side gates -> non-blocking
    # hilo_inf_propagation WARN (10-F10). ----
    nan_viol = nan_o != nan_gt
    inf_viol = both_inf if not inf_sign_ok else torch.zeros_like(nan_viol)
    special_viol = nan_viol | inf_viol
    viol_at_finite_g = special_viol & fin_g
    propag_only = bool(special_viol.any()) and not bool(viol_at_finite_g.any())
    if dtype == "float32":
        finite_gates_ok = main_ok and g1 and g2
    else:  # fp16/bf16 side metrics are reference-only (9.3)
        finite_gates_ok = main_ok
    hilo_inf_propagation = (not special_passed) and propag_only and finite_gates_ok

    if dtype == "float32":
        passed = main_ok and special_passed and g1 and g2
    else:
        passed = main_ok and special_passed
    return {
        "passed": passed,
        "ratio": ratio,
        "max_abs": max_abs,
        "matched": matched,
        "n_main": n_main,
        "special_passed": special_passed,
        "mere_overall": mere_overall,
        "mare_overall": mare_overall,
        "mere_normal": mere_normal,
        "mare_normal": mare_normal,
        "mere_normal_native": mere_normal_native,
        "mare_normal_native": mare_normal_native,
        "mere_v0_compat": mere_v0_compat,
        "g1": g1,
        "g2": g2,
        "g1_margin": _margin(mere_overall, thr),
        "g2_margin": _margin(mare_normal, mthr),
        "n_valid": n_valid,
        "n_normal": n_norm,
        "n_small": int(small.sum()),
        "n_cancel": int(cancel.sum()),
        "sv": (sv_n, sv_c),
        "ca": (ca_n, ca_c),
        "nm": (nm_n, nm_c),
        "nan_a": int(nan_o.sum()),
        "nan_g": int(nan_gt.sum()),
        "inf_a": int(io.sum()),
        "inf_g": int(ig.sum()),
        "hilo_inf_propagation": hilo_inf_propagation,
        "numel": int(a.numel()),
    }


def _make_inputs(shape, dtype, seed, scale=0.5):
    """Deterministic finite CPU inputs, single H2D per tensor."""
    n, cin, h, w = shape[0], shape[1], shape[2], shape[3]
    cout, kh, kw = shape[4], shape[5], shape[6]
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand((n, cin, h, w), generator=g) - 0.5) * 2 * scale
    wt = (torch.rand((cout, cin, kh, kw), generator=g) - 0.5) * 2 * scale
    b = (torch.rand((cout,), generator=g) - 0.5) * 2 * scale
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), b.to(td).npu()


def _run_case(name, shape, params, dtype, tag_suffix=""):
    """One L0 case: build inputs, run kernel, compare against fp64 golden."""
    strides, pads, dilations = params
    # input magnitude aligned with the CANN-Bench generator (U(-1, 1)); the
    # fp32 side gates are |golden|-relative, so an artificially tiny input
    # scale would over-penalize them
    scale = 1.0
    # rev1 9.2: crc32-frozen seed (PYTHONHASHSEED-proof; frozen table in
    # DESIGN.md 9.2 -- the hash() randomization hid the old side-gate
    # marginality for three attempts, debug_log attempt-4 root cause #2)
    x, wt, b = _make_inputs(shape, dtype, seed=zlib.crc32(name.encode()) % (2**31), scale=scale)
    y = conv_2d(x, wt, b, strides, pads, dilations)
    torch.npu.synchronize()
    ref = golden_conv2d(x, wt, b, strides, pads, dilations)
    nat = _safe_native(x, wt, b, strides, pads, dilations)
    r = check_precision(y, ref, dtype, native=nat)
    _print_case(name, shape, dtype, r, tag_suffix)
    return r["passed"]


def _run_conv2d_l0():
    """L0 gate: DESIGN.md 9.2 rev2 nine cases (all blocking)."""
    s11 = ([1, 1], [1, 1, 1, 1], [1, 1])
    ok = True
    cases = [
        # name, (N, Cin, H, W, Cout, Kh, Kw), (strides, pads, dilations), dtype
        ("l0_fp16_direct", (1, 32, 32, 32, 128, 3, 3), s11, "float16"),
        ("l0_fp16_1x1", (1, 256, 16, 16, 128, 1, 1), ([1, 1], [0, 0, 0, 0], [1, 1]), "float16"),
        ("l0_fp16_stride2", (1, 32, 32, 32, 64, 3, 3), ([2, 2], [1, 1, 1, 1], [1, 1]), "float16"),
        ("l0_fp16_dilation", (1, 16, 32, 32, 64, 3, 3), ([1, 1], [2, 2, 2, 2], [2, 2]), "float16"),
        ("l0_fp16_cout_tail", (1, 32, 32, 32, 80, 3, 3), s11, "float16"),
        ("l0_fp32_hilo", (1, 32, 32, 32, 128, 3, 3), s11, "float32"),
        ("l0_fp16_bias_none", (1, 32, 32, 32, 64, 3, 3), s11, "float16"),
        # rev2 (DESIGN.md 9.2): path F -- 16 does not divide Wout=31, so the
        # GEMM writes the dense column width and _post_compact_kernel compresses
        ("l0_fp16_fallback", (1, 32, 31, 31, 64, 3, 3), s11, "float16"),
    ]
    for name, shape, params, dtype in cases:
        try:
            if name == "l0_fp16_bias_none":
                # keeps the historical _make_inputs default scale (0.5);
                # rev1 changes ONLY the seed function here (crc32, 9.2)
                strides, pads, dilations = params
                x, wt, _ = _make_inputs(shape, dtype, seed=zlib.crc32(name.encode()) % (2**31))
                y = conv_2d(x, wt, None, strides, pads, dilations)
                torch.npu.synchronize()
                ref = golden_conv2d(x, wt, None, strides, pads, dilations)
                nat = _safe_native(x, wt, None, strides, pads, dilations)
                r = check_precision(y, ref, dtype, native=nat)
                _print_case(name, shape, dtype, r)
                ok &= r["passed"]
            else:
                ok &= _run_case(name, shape, params, dtype)
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] {name} raised: {type(e).__name__}: {e}")
            ok = False
    # bf16: BOTH pipelines must pass exactly (native F-1 + fallback).
    for native in (True, False):
        conv2d.set_bf16_native(native)
        suffix = "_native" if native else "_fallback"
        try:
            ok &= _run_case("l0_bf16_direct", (1, 32, 32, 32, 128, 3, 3), s11, "bfloat16", suffix)
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] l0_bf16_direct{suffix} raised: {type(e).__name__}: {e}")
            ok = False
        finally:
            conv2d.set_bf16_native(True)
    return ok


# ========== L1/L2/Boundary: scenario-B expansion (tilelang-op-test-design) ==========

# checker 声明：im2col 折叠 GEMM（DESIGN.md 9.2 场景 A 结论：纯 Cube 主力 +
# 独立 Vector 预处理，Fusion 级派发路径覆盖为主轴）。
COVERAGE_CATEGORY = "GEMM"


def _stable_seed(name):
    """Deterministic per-case seed (31-based rolling hash, pure function --
    already PYTHONHASHSEED-independent; L0 switched to zlib.crc32 in rev1)."""
    s = 0
    for c in name:
        s = (s * 31 + ord(c)) % (2**31)
    return s


def _make_inputs_scaled(shape, dtype, seed, scale):
    """_make_inputs with an explicit value scale (L1 D-VALRANGE axes)."""
    n, cin, h, w = shape[0], shape[1], shape[2], shape[3]
    cout, kh, kw = shape[4], shape[5], shape[6]
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand((n, cin, h, w), generator=g) - 0.5) * 2 * scale
    wt = (torch.rand((cout, cin, kh, kw), generator=g) - 0.5) * 2 * scale
    b = (torch.rand((cout,), generator=g) - 0.5) * 2 * scale
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), b.to(td).npu()


def _make_dynrange_inputs(shape, dtype, seed):
    """bf16 dynamic-range inputs (DESIGN.md 10.3): x spans +-1e-3..1e3
    (log-uniform), w spans +-1e-6..1e-3.  Bounds |x*w| <= 1 so outputs stay
    <= ~289, keeping the bf16 absolute max-abs gate (9.3: 1e0) meaningful;
    near-zero golden positions exercise the 9.3 cancellation exemption."""
    n, cin, h, w = shape[0], shape[1], shape[2], shape[3]
    cout, kh, kw = shape[4], shape[5], shape[6]
    g = torch.Generator().manual_seed(seed)

    def _loguni(*sz, lo, hi):
        mag = 10 ** (lo + (hi - lo) * torch.rand(sz, generator=g))
        sgn = torch.randint(0, 2, sz, generator=g) * 2 - 1
        return mag * sgn.to(mag.dtype)

    x = _loguni(n, cin, h, w, lo=-3.0, hi=3.0)
    wt = _loguni(cout, cin, kh, kw, lo=-6.0, hi=-3.0)
    b = torch.zeros((cout,))
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), b.to(td).npu()


# (name, (N,Cin,H,W,Cout,Kh,Kw), (strides,pads,dilations), dtype, gen, tags)
# gen: ("scale", s) uniform U(-s,s); ("dynrange",) log-uniform builder.
L1_CASES = [
    # --- P2 dense / widening / tail shapes (F-8: w_out_k%64==48 widening) ---
    (
        "l1_fp16_wout33_tail1",
        (1, 32, 33, 33, 64, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-SHAPE-TAIL-1", "D-VALRANGE-S"],
    ),
    (
        "l1_fp16_cin33_ktail",
        (1, 33, 32, 32, 64, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-SHAPE-TAIL-1"],
    ),  # K-axis tail: Cin=33
    (
        "l1_fp16_cout96_midtail",
        (1, 32, 32, 40, 96, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-SHAPE-TAIL-MID"],
    ),  # Wout=40 & Cout=96
    (
        "l1_fp16_asym_pad",
        (1, 32, 32, 32, 64, 3, 3),
        ([1, 1], [1, 2, 0, 3], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-PARAM-pads"],
    ),
    (
        "l1_fp16_prime",
        (1, 17, 17, 19, 53, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-SHAPE-PRIME"],
    ),
    (
        "l1_fp16_sh_ne_sw",
        (1, 32, 16, 34, 64, 3, 3),
        ([1, 2], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-PARAM-strides"],
    ),
    # --- non-flat cid decomposition (attempt-1 legacy risk: N>1, m_blocks>1) ---
    (
        "l1_fp16_nonflat_p1",
        (2, 32, 16, 16, 256, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED"],
    ),  # P1 fixpipe, 4 cid blocks
    (
        "l1_fp16_nonflat_p2",
        (3, 16, 8, 30, 192, 3, 3),
        ([2, 2], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16", "D-PARAM-strides"],
    ),  # P2 gather, 6 cid blocks
    # --- degenerate / rectangular kernel ---
    ("l1_fp16_tiny", (1, 1, 1, 1, 1, 1, 1), ([1, 1], [0, 0, 0, 0], [1, 1]), "float16", ("scale", 1.0), ["D-DTYPE-fp16", "D-SHAPE-EDGE"]),
    (
        "l1_fp16_rect_kernel",
        (1, 32, 16, 34, 64, 1, 3),
        ([1, 1], [0, 0, 1, 1], [1, 1]),
        "float16",
        ("scale", 1.0),
        ["D-DTYPE-fp16"],
    ),  # Kh=1, Kw=3 (taps=3)
    # --- fp32 paths (hi/lo on P2 dense; bias=None on P1) ---
    (
        "l1_fp32_dilation_asym",
        (1, 16, 32, 32, 64, 3, 3),
        ([1, 1], [0, 1, 0, 1], [2, 2]),
        "float32",
        ("scale", 1.0),
        ["D-DTYPE-fp32", "D-PARAM-dilations", "D-PARAM-pads"],
    ),
    (
        "l1_fp32_bias_none",
        (1, 32, 32, 32, 128, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float32",
        ("scale", 1.0),
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED"],
    ),
    # --- value-range axes ---
    (
        "l1_fp16_scale3",
        (1, 8, 32, 32, 64, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        ("scale", 3.0),
        ["D-DTYPE-fp16", "D-VALRANGE-M"],
    ),
    (
        "l1_bf16_dynrange",
        (1, 32, 32, 32, 128, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "bfloat16",
        ("dynrange",),
        ["D-DTYPE-bf16", "D-VALRANGE-L"],
    ),
    # --- Wout>256 (P2 via w_out>256 predicate branch) ---
    ("l1_fp16_wide280", (1, 16, 280, 280, 64, 3, 3), ([1, 1], [1, 1, 1, 1], [1, 1]), "float16", ("scale", 1.0), ["D-DTYPE-fp16"]),
]


def _build_l1_inputs(gen, shape, dtype, seed):
    if gen[0] == "dynrange":
        return _make_dynrange_inputs(shape, dtype, seed)
    return _make_inputs_scaled(shape, dtype, seed, gen[1])


def _run_case_l1(name, shape, params, dtype, gen, tags):
    """One L1 case: build inputs, run kernel, compare against fp64 golden."""
    strides, pads, dilations = params
    x, wt, b = _build_l1_inputs(gen, shape, dtype, _stable_seed(name))
    y = conv_2d(x, wt, b, strides, pads, dilations)
    torch.npu.synchronize()
    ref = golden_conv2d(x, wt, b, strides, pads, dilations)
    nat = _safe_native(x, wt, b, strides, pads, dilations)
    r = check_precision(y, ref, dtype, native=nat)
    _print_case(name, shape, dtype, r, tags=tags)
    return r["passed"]


def _run_conv2d_l1():
    """L1 functional tests (irregular/tail/prime shapes, non-flat cid,
    asymmetric pads, sh!=sw, dilation, bias=None, value ranges) -- blocking."""
    ok = True
    for name, shape, params, dtype, gen, tags in L1_CASES:
        try:
            ok &= _run_case_l1(name, shape, params, dtype, gen, tags)
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] {name} raised: {type(e).__name__}: {e}")
            ok = False
    return ok


# ========== L2: negative tests (host schema rejections; non-blocking) ==========


def _run_conv2d_l2():
    """L2 negative tests: invalid inputs must be REJECTED by the wrapper
    schema.  Correct raise = [BOUNDARY_PASS]; silent accept = [BOUNDARY_WARN].
    Inputs are CPU tensors: the rejections under test (dim/contiguity/dtype/
    cin/degenerate/groups) are host metadata checks raised before any device
    op, so CPU tensors exercise the identical host path and keep L2 runnable
    even when the device is faulted."""
    g = torch.Generator().manual_seed(7)
    td = torch.float16
    x = ((torch.rand((1, 16, 8, 8), generator=g) - 0.5) * 2).to(td)
    wt = ((torch.rand((32, 16, 3, 3), generator=g) - 0.5) * 2).to(td)
    b = ((torch.rand((32,), generator=g) - 0.5) * 2).to(td)
    x_nc = x.transpose(1, 2)  # non-contiguous NCHW permutation
    wt_cin8 = ((torch.rand((32, 8, 3, 3), generator=g) - 0.5) * 2).to(td)
    x3d = ((torch.rand((16, 8, 8), generator=g) - 0.5) * 2).to(td)
    wt5d = ((torch.rand((32, 16, 3, 3, 2), generator=g) - 0.5) * 2).to(td)
    x_f64 = ((torch.rand((1, 16, 8, 8), generator=g) - 0.5) * 2).double()
    b_f32 = ((torch.rand((32,), generator=g) - 0.5) * 2).float()
    x_tiny = ((torch.rand((1, 16, 4, 4), generator=g) - 0.5) * 2).to(td)
    wt_9x9 = ((torch.rand((32, 16, 9, 9), generator=g) - 0.5) * 2).to(td)

    s11, p00 = [1, 1], [0, 0, 0, 0]
    cases = [
        (
            "l2_groups_ne1",
            lambda: conv_2d(x, wt, b, s11, p00, [1, 1], groups=2),
            ["D-PARAM-groups"],
        ),  # schema rejects groups!=1 (API has no groups)
        ("l2_non4d_input", lambda: conv_2d(x3d, wt, b, s11, p00), ["D-EXC-SHAPE"]),
        ("l2_non4d_filter", lambda: conv_2d(x, wt5d, b, s11, p00), ["D-EXC-SHAPE"]),
        ("l2_noncontig_input", lambda: conv_2d(x_nc, wt, b, s11, p00), ["D-EXC-SHAPE"]),
        ("l2_bad_dtype_f64", lambda: conv_2d(x_f64, wt, b, s11, p00), ["D-EXC-DTYPE"]),
        ("l2_bias_dtype_mismatch", lambda: conv_2d(x, wt, b_f32, s11, p00), ["D-EXC-DTYPE"]),
        ("l2_cin_mismatch", lambda: conv_2d(x, wt_cin8, b, s11, p00), ["D-EXC-SHAPE"]),
        ("l2_degenerate_geom", lambda: conv_2d(x_tiny, wt_9x9, b, s11, p00), ["D-EXC-SHAPE"]),
    ]
    for name, fn, tags in cases:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_PASS] l2 {name}: rejected ({type(e).__name__}: {e}) tags={tags}")
        else:
            print(f"[BOUNDARY_WARN] l2 {name}: invalid input silently accepted tags={tags}")


# ========== Boundary: special-value tests (legal inputs; non-blocking) ==========


def _make_pm65504_inputs(shape, dtype, seed):
    """fp16 max-finite +-65504 with w=+-2^-13: |x*w| = 8 exactly, K_eff=17
    -> |y| <= 128 deterministically (inside the fp16 absolute gate 1e-1)."""
    n, cin, h, w = shape[0], shape[1], shape[2], shape[3]
    cout, kh, kw = shape[4], shape[5], shape[6]
    g = torch.Generator().manual_seed(seed)
    x = (torch.randint(0, 2, (n, cin, h, w), generator=g) * 2 - 1).float() * 65504.0
    wt = (torch.randint(0, 2, (cout, cin, kh, kw), generator=g) * 2 - 1).float() * (2**-13)
    b = torch.zeros((cout,))
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), b.to(td).npu()


def _make_sparse_special_inputs(shape, dtype, seed, special):
    """U(-1,1) inputs with sparse special pixels: '+inf'/'-inf' at (0,0)/(5,5)
    (all-positive w keeps +-Inf from cancelling into NaN) or 'nan' at (0,0)."""
    n, cin, h, w = shape[0], shape[1], shape[2], shape[3]
    cout, kh, kw = shape[4], shape[5], shape[6]
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand((n, cin, h, w), generator=g) - 0.5) * 2
    if special == "inf":
        x[:, :, 0, 0] = float("inf")
        x[:, :, 5, 5] = float("-inf")
        wt = 0.25 + 0.25 * torch.rand((cout, cin, kh, kw), generator=g)
    elif special == "inf32":
        x[:, :, 0, 0] = float("inf")
        x[:, :, 7, 7] = float("-inf")
        wt = 0.25 + 0.25 * torch.rand((cout, cin, kh, kw), generator=g)
    else:  # nan
        x[:, 0, 0, 0] = float("nan")
        wt = (torch.rand((cout, cin, kh, kw), generator=g) - 0.5) * 2
    b = torch.rand((cout,), generator=g) - 0.5
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), b.to(td).npu()


def _make_zero_inputs(shape, dtype, seed):
    """All-zero x and w, nonzero bias: y must equal bias exactly (10.3)."""
    cout = shape[4]
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros((shape[0], shape[1], shape[2], shape[3]))
    wt = torch.zeros((cout, shape[1], shape[5], shape[6]))
    b = torch.linspace(-1.0, 1.0, cout)
    del g
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), b.to(td).npu()


def _make_cancel_inputs(shape, dtype, seed):
    """Paired-channel cancellation (9.3 exemption): x channels duplicated in
    pairs with negated weight pairs (exact 0 contribution), plus one signal
    channel -> golden = signal-only; near-zero positions hit the exemption."""
    n, cin, h, w = shape[0], shape[1], shape[2], shape[3]
    cout, kh, kw = shape[4], shape[5], shape[6]  # cin = 33: 16 pairs + signal
    g = torch.Generator().manual_seed(seed)
    base = (torch.rand((16, h, w), generator=g) - 0.5) * 2
    x = torch.zeros((n, cin, h, w))
    x[:, 0:32:2] = base
    x[:, 1:32:2] = base
    x[:, 32] = (torch.rand((h, w), generator=g) - 0.5) * 2
    r = (torch.rand((cout, 16), generator=g) - 0.5) * 2
    wt = torch.zeros((cout, cin, kh, kw))
    wt[:, 0:32:2] = r.view(cout, 16, 1, 1)
    wt[:, 1:32:2] = -r.view(cout, 16, 1, 1)
    wt[:, 32] = (torch.rand((cout, kh, kw), generator=g) - 0.5) * 2
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), None


def _make_huge_inputs(shape, dtype, seed):
    """Huge finite values, bench Season2 case13 semantics (DESIGN.md 10-F9 /
    9.5 P1-6): x/w ~ U(+-1e17), b ~ U(+-1e34) on the case13 geometry
    (1, 63, 31, 31 / 63, 3x3 -> 60543 outputs).  |x| > 65520 overflows the
    fp16 hi-plane cast (IEEE rounding) -> XH=+-Inf / XL=0 and WT_hi=+-Inf /
    WT_lo=-(+-Inf), so the three hi/lo GEMMs hit Inf*0=NaN.  Analysis
    expects all-NaN output (CPU sim 60543/60543); if the hardware cast
    saturates instead, outputs stay finite but numerically wrong (~6.5e4 vs
    ~1e19).  Either mode FAILs the bench checker: this probe only MEASURES
    the real NPU behaviour for the F-9 adjudication (fix is rev2 scope)."""
    n, cin, h, w = shape[0], shape[1], shape[2], shape[3]
    cout, kh, kw = shape[4], shape[5], shape[6]
    g = torch.Generator().manual_seed(seed)
    x = -1e17 + 2e17 * torch.rand((n, cin, h, w), generator=g)
    wt = -1e17 + 2e17 * torch.rand((cout, cin, kh, kw), generator=g)
    b = -1e34 + 2e34 * torch.rand((cout,), generator=g)
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    return x.to(td).npu(), wt.to(td).npu(), b.to(td).npu()


# (name, shape, params, dtype, builder, tags)
BOUNDARY_CASES = [
    # 1x1 + aligned geometry keeps the row stores on the L0-proven P4 path
    # (w_out=8 would hit the known 16B-narrow-row 0x26 fault family, see
    # debug_log item 2/C7); the +-65504 value coverage is unchanged.
    (
        "b_fp16_pm65504",
        (1, 16, 16, 16, 32, 1, 1),
        ([1, 1], [0, 0, 0, 0], [1, 1]),
        "float16",
        _make_pm65504_inputs,
        ["D-SPECIAL-DBOUND", "D-VALRANGE-L"],
    ),
    (
        "b_fp16_inf",
        (1, 32, 32, 32, 64, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        lambda s, d, sd: _make_sparse_special_inputs(s, d, sd, "inf"),
        ["D-SPECIAL-INF"],
    ),
    (
        "b_fp16_nan",
        (1, 32, 32, 32, 64, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float16",
        lambda s, d, sd: _make_sparse_special_inputs(s, d, sd, "nan"),
        ["D-SPECIAL-NAN"],
    ),
    ("b_fp32_zero", (1, 32, 32, 32, 128, 3, 3), ([1, 1], [1, 1, 1, 1], [1, 1]), "float32", _make_zero_inputs, ["D-SPECIAL-ZERO"]),
    ("b_fp32_cancel", (1, 33, 32, 32, 64, 3, 3), ([1, 1], [1, 1, 1, 1], [1, 1]), "float32", _make_cancel_inputs, ["D-VALRANGE-S"]),
    (
        "b_fp32_inf",
        (1, 32, 32, 32, 128, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float32",
        lambda s, d, sd: _make_sparse_special_inputs(s, d, sd, "inf32"),
        ["D-SPECIAL-INF"],
    ),
    (
        # rev1 9.5 P1-6: huge-finite F-9 probe, runs LAST (isolation); the
        # expected FAIL mode is recorded as a WARN + [F-9 DATA] line, never
        # fixed here (rev2 + Orchestrator adjudication scope)
        "b_fp32_huge",
        (1, 63, 31, 31, 63, 3, 3),
        ([1, 1], [1, 1, 1, 1], [1, 1]),
        "float32",
        _make_huge_inputs,
        ["D-VALRANGE-L"],
    ),
]


def _run_boundary_case(name, shape, params, dtype, builder, tags):
    """One Boundary case: same 9.3 rev1 gate stack, non-blocking (WARN);
    hilo_inf_propagation deviations classify per the rev1 9.1-3 rule."""
    strides, pads, dilations = params
    x, wt, b = builder(shape, dtype, _stable_seed(name))
    y = conv_2d(x, wt, b, strides, pads, dilations)
    torch.npu.synchronize()
    ref = golden_conv2d(x, wt, b, strides, pads, dilations)
    nat = _safe_native(x, wt, b, strides, pads, dilations)
    r = check_precision(y, ref, dtype, native=nat)
    tag = "PASS" if r["passed"] else "WARN"
    extra = " hilo_inf_propagation(F-10)" if r["hilo_inf_propagation"] else ""
    print(
        f"[BOUNDARY_{tag}] {name} shape={list(shape)} dtype={dtype} "
        f"matched_ratio={r['ratio']:.4f} max_abs={_e(r['max_abs'])} "
        f"mere_overall={_e(r['mere_overall'])} mare_normal={_e(r['mare_normal'])} "
        f"mere_v0={_e(r['mere_v0_compat'])} "
        f"special={'PASS' if r['special_passed'] else 'FAIL'}{extra} tags={tags}"
    )
    if dtype == "float32":
        _print_region(name, r)
    if name == "b_fp32_huge":
        _print_f9_data(name, r)


def _run_conv2d_boundary():
    """Boundary special-value tests (+-65504 / Inf / NaN / all-zero /
    cancellation / huge-finite F-9 probe) -- non-blocking (WARN)."""
    for name, shape, params, dtype, builder, tags in BOUNDARY_CASES:
        try:
            _run_boundary_case(name, shape, params, dtype, builder, tags)
        except Exception as e:  # noqa: BLE001
            print(f"[BOUNDARY_WARN] {name} raised: {type(e).__name__}: {e} tags={tags}")


# ========== Official layer: CANN-Bench level3/conv_2d 20 cases (blocking) ==========

# Frozen copy of tasks/level3/conv_2d/cases.yaml @ tasks-v2.1.0 -- c03 is
# [1,128,128,128]/[256,128,5,5] and c18 N=1 (the post-2026-11-20 shapes); the
# table was verified item by item against the live YAML at authoring time.
# The suite must NOT read /mnt/workspace/cann-bench at run time (the remote
# NPU env does not guarantee that tree).
#
# Inputs replicate the official generator: one torch.Generator per case seeded
# with tensor_cache.case_seed(case, eval_seed=0), tensors drawn in x/w/b order,
# each uniform in [lo, hi] (value_range endpoints, numeric strings coerced)
# clipped to finfo(dtype) and cast -- i.e. a line-faithful replica of
# kernel_eval/data/data_generator.py::_gen_float (uniform path).
#
# (case_id, [x, w, b] shapes, dtype, strides, pads, dilations, value_ranges, tags)
OFFICIAL_CASES = [
    (
        1,
        [[2, 64, 32, 32], [64, 64, 3, 3], [64]],
        "float16",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-1, 1], [-1, 1], [-0.1, 0.1]],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED", "D-VALRANGE-S", "D-PARAM-pads"],
    ),
    (
        2,
        [[4, 128, 64, 64], [128, 128, 3, 3], [128]],
        "float32",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-0.1, 0.1], [-0.1, 0.1], [-0.01, 0.01]],
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-VALRANGE-S", "D-PARAM-pads"],
    ),
    (
        3,
        [[1, 128, 128, 128], [256, 128, 5, 5], [256]],
        "bfloat16",
        [1, 1],
        [2, 2, 2, 2],
        [1, 1],
        [[-3, 3], [-3, 3], [-0.3, 0.3]],
        ["D-DTYPE-bf16", "D-SHAPE-ALIGNED", "D-VALRANGE-M", "D-PARAM-pads"],
    ),
    (
        4,
        [[8, 512, 64, 64], [512, 512, 3, 3], [512]],
        "float16",
        [2, 2],
        [1, 1, 1, 1],
        [1, 1],
        [[-1, 1], [-1, 1], [-0.1, 0.1]],
        ["D-DTYPE-fp16", "D-SHAPE-ALIGNED", "D-VALRANGE-S", "D-PARAM-strides"],
    ),
    (
        5,
        [[4, 1024, 32, 32], [1024, 1024, 3, 3], [1024]],
        "float32",
        [1, 1],
        [2, 2, 2, 2],
        [2, 2],
        [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]],
        ["D-DTYPE-fp32", "D-SHAPE-ALIGNED", "D-VALRANGE-S", "D-PARAM-dilations", "D-PARAM-pads"],
    ),
    (
        6,
        [[2, 2048, 16, 16], [2048, 2048, 1, 1], [2048]],
        "bfloat16",
        [1, 1],
        [0, 0, 0, 0],
        [1, 1],
        [[-10, 10], [-10, 10], [-1, 1]],
        ["D-DTYPE-bf16", "D-SHAPE-ALIGNED", "D-VALRANGE-M"],
    ),
    (
        7,
        [[3, 63, 31, 31], [63, 63, 3, 3], [63]],
        "float16",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-0.1, 0.1], [-0.1, 0.1], [-0.01, 0.01]],
        ["D-DTYPE-fp16", "D-SHAPE-PRIME", "D-VALRANGE-S", "D-PARAM-pads"],
    ),
    (
        8,
        [[2, 127, 61, 61], [127, 127, 3, 3], [127]],
        "float32",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-1, 2], [-1, 2], [-0.1, 0.2]],
        ["D-DTYPE-fp32", "D-SHAPE-PRIME", "D-VALRANGE-ASYM", "D-PARAM-pads"],
    ),
    (
        9,
        [[3, 47, 23, 23], [47, 47, 5, 5], [47]],
        "bfloat16",
        [2, 2],
        [2, 2, 2, 2],
        [1, 1],
        [[-5, 10], [-5, 10], [-0.5, 0.5]],
        ["D-DTYPE-bf16", "D-SHAPE-PRIME", "D-VALRANGE-ASYM", "D-PARAM-strides", "D-PARAM-pads"],
    ),
    (
        10,
        [[5, 97, 43, 43], [97, 97, 3, 3], [97]],
        "float16",
        [1, 1],
        [1, 1, 1, 1],
        [2, 2],
        [[-50, 100], [-50, 100], [-5, 5]],
        ["D-DTYPE-fp16", "D-SHAPE-PRIME", "D-VALRANGE-L", "D-PARAM-dilations"],
    ),
    (
        11,
        [[2, 65, 33, 33], [65, 65, 3, 3], [65]],
        "float16",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-10, 10], [-10, 10], [-1, 1]],
        # Cin=65 -> K-axis remainder 1 (GEMM non-aligned K requirement)
        ["D-DTYPE-fp16", "D-SHAPE-TAIL-1", "D-VALRANGE-M", "D-PARAM-pads"],
    ),
    (
        12,
        [[3, 7, 13, 13], [7, 7, 3, 3], [7]],
        "float32",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]],
        ["D-DTYPE-fp32", "D-SHAPE-PRIME", "D-VALRANGE-S", "D-PARAM-pads"],
    ),
    (
        13,
        [[2, 63, 31, 31], [63, 63, 3, 3], [63]],
        "float32",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        # string endpoints: YAML 1.1 keeps '-1.0e17' a string (the official
        # _coerce_endpoint turns it back into a float -- exercised here)
        [["-1.0e17", "1.0e17"], ["-1.0e17", "1.0e17"], ["-1.0e34", "1.0e34"]],
        ["D-DTYPE-fp32", "D-SHAPE-PRIME", "D-VALRANGE-L", "D-PARAM-pads"],
    ),
    (
        14,
        [[2, 11, 13, 17], [11, 11, 3, 3], [11]],
        "float16",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-18, 18], [-18, 18], [-100, 100]],
        ["D-DTYPE-fp16", "D-SHAPE-PRIME", "D-VALRANGE-M", "D-PARAM-pads"],
    ),
    (
        15,
        [[4, 63, 31, 31], [63, 63, 3, 3], [63]],
        "bfloat16",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        # per-input ranges: x/w and bias differ (c15 initialization scale)
        [[-1, 1], [-0.1, 0.1], [-1, 1]],
        ["D-DTYPE-bf16", "D-SHAPE-PRIME", "D-VALRANGE-S", "D-PARAM-pads"],
    ),
    (
        16,
        [[2, 64, 31, 31], [64, 64, 3, 3], [64]],
        "float16",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]],
        ["D-DTYPE-fp16", "D-SHAPE-PRIME", "D-VALRANGE-S", "D-PARAM-pads"],
    ),
    (
        17,
        [[3, 127, 63, 63], [127, 127, 5, 5], [127]],
        "float32",
        [2, 2],
        [2, 2, 2, 2],
        [1, 1],
        [[-1, 3], [-1, 3], [-0.1, 0.3]],
        ["D-DTYPE-fp32", "D-SHAPE-PRIME", "D-VALRANGE-ASYM", "D-PARAM-strides", "D-PARAM-pads"],
    ),
    (
        18,
        [[1, 255, 127, 127], [255, 255, 3, 3], [255]],
        "bfloat16",
        [1, 1],
        [1, 1, 1, 1],
        [3, 3],
        [[-10, 10], [-10, 10], [-1, 1]],
        ["D-DTYPE-bf16", "D-SHAPE-PRIME", "D-VALRANGE-M", "D-PARAM-dilations"],
    ),
    (
        19,
        [[4, 31, 31, 31], [31, 31, 3, 3], [31]],
        "float16",
        [1, 1],
        [1, 1, 1, 1],
        [1, 1],
        [[-0.2, 0.2], [-0.2, 0.2], [-0.02, 0.02]],
        ["D-DTYPE-fp16", "D-SHAPE-PRIME", "D-VALRANGE-S", "D-PARAM-pads"],
    ),
    (
        20,
        [[2, 127, 127, 127], [127, 127, 3, 3], [127]],
        "float32",
        [1, 1],
        [1, 1, 1, 1],
        [2, 2],
        [[-3, 6], [-3, 6], [-0.3, 0.6]],
        ["D-DTYPE-fp32", "D-SHAPE-PRIME", "D-VALRANGE-ASYM", "D-PARAM-dilations"],
    ),
]


def _endpoint(v):
    """Official _coerce_endpoint: numeric strings (e.g. '-1.0e17') -> float.

    YAML 1.1 parses exponent-only endpoints as strings; the official
    data_generator coerces them back (nan/inf markers stay strings).
    """
    if not isinstance(v, str):
        return v
    if v.strip().lower() in ("nan", "inf", "-inf", "+inf"):
        return v
    try:
        return float(v)
    except ValueError:
        return v


def _official_case_seed(case_id):
    """Official deterministic seed: tensor_cache.case_seed(case, eval_seed=0).

    sha256("level3/conv_2d_<id>")[:8] (big endian) % 2**31 -- a pure function,
    PYTHONHASHSEED-proof.  "level3/conv_2d" is the official full-bench
    rel_path (single-operator-dir mode would use a different rel_path).
    """
    digest = hashlib.sha256(f"level3/conv_2d_{case_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def _gen_official_tensor(shape, dtype, value_range, gen):
    """One tensor, replicating data_generator.py::_gen_float (uniform path)."""
    td = _TORCH_DTYPE[dtype]
    finfo = torch.finfo(td)
    lo = max(_endpoint(value_range[0]), finfo.min)
    hi = min(_endpoint(value_range[1]), finfo.max)
    if not lo <= hi:
        raise ValueError(f"empty value_range after dtype clip: {value_range} -> [{lo}, {hi}]")
    u = torch.rand(tuple(shape), dtype=torch.float64, generator=gen)
    t = u * (hi - lo) + lo
    return torch.clamp(t, finfo.min, finfo.max).to(td)


def _make_official_inputs(case, seed):
    """x/w/b for one official case (single H2D per tensor, x/w/b draw order)."""
    _, shapes, dtype, _, _, _, ranges, _ = case
    gen = torch.Generator().manual_seed(seed)
    x = _gen_official_tensor(shapes[0], dtype, ranges[0], gen)
    wt = _gen_official_tensor(shapes[1], dtype, ranges[1], gen)
    b = _gen_official_tensor(shapes[2], dtype, ranges[2], gen)
    return x.npu(), wt.npu(), b.npu()


def official_verdict(r, dtype, native=False):
    """Full official compare.py verdict (stage-1 + the stage-2 fallbacks).

    stage-1 (preferred): overall MERE < THR AND overall MARE < 10*THR.
    stage-2 (only when stage-1 misses; compare.py 361-871): the normal region
    within THR / 10*THR -- or, when a same-precision reference exists,
    MARE_ratio <= 5 and MERE_ratio <= 1.5 -- plus the small-value and
    cancellation region gates ErrorCount_npu / max(ErrorCount_ref, 1) <= 2;
    all three regions must pass.
    The 9.1 special-value contract (G3) applies on top of both stages.

    `native=True` states that `r` was built with the same-precision reference
    (the bench's `b`); without it the normal region falls back to the strict
    two-way test (compare.py's `native_output is None` branch) and the
    small/cancel denominators use 1.
    """
    thr, mthr = BENCH_THR[dtype], 10 * BENCH_THR[dtype]
    if not r["special_passed"]:
        return False
    if r["mere_overall"] < thr and r["mare_overall"] < mthr:  # stage 1
        return True
    if r["n_normal"] and r["mere_normal"] < thr and r["mare_normal"] < mthr:
        normal_ok = True
    elif r["n_normal"] and native:
        nm_mare, nm_mere = r["mare_normal_native"], r["mere_normal_native"]
        floor = BENCH_SMALL_THR[dtype]

        def _nr(cand, ref):
            if cand == 0.0 and ref == 0.0:
                return 1.0
            den = max(ref, floor)
            return cand / den if den > 0 else None

        mare_ratio = _nr(r["mare_normal"], nm_mare)
        mere_ratio = _nr(r["mere_normal"], nm_mere)
        normal_ok = mare_ratio is not None and mere_ratio is not None and mare_ratio <= 5.0 and mere_ratio <= 1.5
    elif r["n_normal"]:
        normal_ok = r["mare_normal"] < mthr
    else:
        normal_ok = True

    def _region_ok(pair):
        npu_cnt, ref_cnt = pair
        return npu_cnt <= 2 * max(ref_cnt if ref_cnt is not None else 0, 1)

    return bool(normal_ok and _region_ok(r["sv"]) and _region_ok(r["ca"]))


def _official_table_selfcheck():
    """Structural invariants of the frozen 20-case table (20/20 must hold)."""
    ok = True
    seen = set()
    for case in OFFICIAL_CASES:
        cid, shapes, dtype, strides, pads, dilations, ranges, tags = case
        try:
            assert cid not in seen, f"duplicate case_id {cid}"
            seen.add(cid)
            assert dtype in _TORCH_DTYPE, f"c{cid}: bad dtype {dtype}"
            assert len(shapes) == 3 and len(ranges) == 3, f"c{cid}: x/w/b arity"
            (_, cin, _, _), (cout, cin_w, kh, kw), (nb,) = shapes
            assert cin_w == cin, f"c{cid}: x Cin {cin} != w Cin {cin_w}"
            assert nb == cout, f"c{cid}: bias len {nb} != Cout {cout}"
            assert len(strides) == 2 and len(pads) == 4 and len(dilations) == 2, f"c{cid}: attr arity"
            ho = (shapes[0][2] + pads[0] + pads[1] - dilations[0] * (kh - 1) - 1) // strides[0] + 1
            wo = (shapes[0][3] + pads[2] + pads[3] - dilations[1] * (kw - 1) - 1) // strides[1] + 1
            assert ho >= 1 and wo >= 1, f"c{cid}: degenerate output {ho}x{wo}"
            for rng in ranges:
                lo, hi = _endpoint(rng[0]), _endpoint(rng[1])
                assert not isinstance(lo, str) and not isinstance(hi, str), f"c{cid}: endpoint {rng}"
                lo, hi = float(lo), float(hi)
                assert lo <= hi, f"c{cid}: empty range {rng}"
            assert tags and all(t.startswith("D-") for t in tags), f"c{cid}: tags"
        except AssertionError as e:
            print(f"[OFFICIAL-TABLE-MISMATCH] {e}")
            ok = False
    if len(seen) != 20:
        print(f"[OFFICIAL-TABLE-MISMATCH] expected 20 cases, got {len(seen)}")
        ok = False
    if ok:
        print("[OFFICIAL-TABLE] 20/20 cases parameter-consistent (shapes/dtype/attrs/value_range)")
    return ok


def _run_official_case(case):
    """One official case: official inputs -> kernel -> fp64 golden -> bench gate."""
    cid, shapes, dtype, strides, pads, dilations, _, tags = case
    name = f"official_c{cid:02d}"
    x, wt, b = _make_official_inputs(case, _official_case_seed(cid))
    y = conv_2d(x, wt, b, strides, pads, dilations)
    torch.npu.synchronize()
    ref = golden_conv2d(x, wt, b, strides, pads, dilations)
    if tuple(y.shape) != tuple(ref.shape):
        print(f"[PRECISION_FAIL] {name} shape {tuple(y.shape)} != golden {tuple(ref.shape)}")
        return False
    # same-precision reference = the bench's `b` (original-dtype CPU conv);
    # needed by the compare.py stage-2 region gates and the region diagnostics
    nat = _safe_native(x, wt, b, strides, pads, dilations)
    r = check_precision(y, ref, dtype, native=nat)
    ok = official_verdict(r, dtype, native=nat is not None)
    thr, mthr = BENCH_THR[dtype], 10 * BENCH_THR[dtype]
    print(
        f"[PRECISION_{'PASS' if ok else 'FAIL'}] {name} case_id={cid} "
        f"shapes={[list(s) for s in shapes]} dtype={dtype} strides={list(strides)} "
        f"pads={list(pads)} dilations={list(dilations)} out={list(y.shape)} "
        f"matched_ratio={r['ratio']:.4f} max_abs={_e(r['max_abs'])} "
        f"mere_overall={_e(r['mere_overall'])}/{_e(thr)}({_mx(_margin(r['mere_overall'], thr))}) "
        f"mare_overall={_e(r['mare_overall'])}/{_e(mthr)}({_mx(_margin(r['mare_overall'], mthr))}) "
        f"main93={'PASS' if r['passed'] else 'DIAG-FAIL'} "
        f"special={'PASS' if r['special_passed'] else 'FAIL'} "
        f"native={'on' if nat is not None else 'na'} tags={tags}"
    )
    if dtype == "float32":
        _print_region(name, r)
    return ok


def _run_conv2d_official():
    """Official CANN-Bench level3/conv_2d 20 cases -- blocking (all 20 pass).

    Gate = bench compare.py stage-1 (overall MERE/MARE) + 9.1 special-value
    contract.  `main93` (the 9.3 main gate incl. its absolute max-abs cap) is
    printed for traceability but not gated: the cap is not scale invariant
    (official outputs reach |y| ~ 1e34) -- see the module docstring.
    """
    if not _official_table_selfcheck():
        return False
    ok = True
    n_pass = 0
    for case in OFFICIAL_CASES:
        name = f"official_c{case[0]:02d}"
        try:
            passed = _run_official_case(case)
        except Exception as e:  # noqa: BLE001
            print(f"[PRECISION_FAIL] {name} raised: {type(e).__name__}: {e}")
            passed = False
        ok &= passed
        n_pass += int(passed)
    print(f"[OFFICIAL-SUMMARY] {n_pass}/20 cases PASS")
    return ok


# ========== Coverage manifest (coverage_check.py --proto proto.yaml) ==========
# Counts = tag hits in L1_CASES/L2/Boundary/OFFICIAL_CASES above (GEMM category:
# D-SHAPE-TAIL-*/D-SHAPE-PRIME must include non-aligned K axis ->
# l1_fp16_cin33_ktail and official_c11 (Cin=65) cover it).
# rev1 9.5 P1-6: D-VALRANGE-L 2 -> 3 (b_fp32_huge F-9 probe added).
# official layer: 20 frozen cases add dtype/shape/value-range/attr hits.
COVERAGE_MANIFEST = {
    "D-DTYPE-fp16": 20,
    "D-DTYPE-fp32": 9,
    "D-DTYPE-bf16": 6,
    "D-SHAPE-ALIGNED": 8,
    "D-SHAPE-TAIL-1": 3,
    "D-SHAPE-TAIL-MID": 1,
    "D-SHAPE-PRIME": 14,
    "D-SHAPE-EDGE": 1,
    "D-VALRANGE-S": 11,
    "D-VALRANGE-M": 6,
    "D-VALRANGE-L": 5,
    "D-VALRANGE-ASYM": 4,
    "D-PARAM-strides": 5,
    "D-PARAM-pads": 17,
    "D-PARAM-dilations": 5,
    "D-PARAM-groups": 1,
    "D-SPECIAL-INF": 2,
    "D-SPECIAL-NAN": 1,
    "D-SPECIAL-ZERO": 1,
    "D-SPECIAL-DBOUND": 1,
    "D-EXC-DTYPE": 2,
    "D-EXC-SHAPE": 5,
}

COVERAGE_NA = {}  # no exemptions: every mandatory GEMM dimension is covered


# ========== pytest entry points (hard-fail via assert) ==========
# The `--level` runner below keeps the legacy bool/exit-code contract; pytest
# collects these wrappers so a failed L0/L1/official layer is a hard failure
# in the Pytest channel (the skill/PR 1558 convention).


def test_conv2d_l0_gate():
    assert _run_conv2d_l0()


def test_conv2d_l1_gate():
    assert _run_conv2d_l1()


def test_conv2d_official_gate():
    assert _run_conv2d_official()


def test_conv2d_l2_negative():
    _run_conv2d_l2()


def test_conv2d_boundary_special():
    _run_conv2d_boundary()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--level",
        default="l0",
        choices=["l0", "l1", "official", "l2", "boundary", "all"],
    )
    args = parser.parse_args()

    tilelang.disable_cache()  # avoid stale compiled artifacts
    torch.manual_seed(0)

    blocking_ok = True  # only L0/L1/official block the exit code
    if args.level in ("l0", "all"):
        blocking_ok &= _run_conv2d_l0()
    if args.level in ("l1", "all"):
        blocking_ok &= _run_conv2d_l1()
    if args.level in ("official", "all"):
        blocking_ok &= _run_conv2d_official()  # CANN-Bench 20 cases, all must pass
    if args.level in ("l2", "all"):
        _run_conv2d_l2()  # negative: correct rejection = PASS, silent accept = WARN
    if args.level in ("boundary", "all"):
        _run_conv2d_boundary()  # special values: precision miss = WARN, non-blocking

    if blocking_ok:
        print("Test Passed!")
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
