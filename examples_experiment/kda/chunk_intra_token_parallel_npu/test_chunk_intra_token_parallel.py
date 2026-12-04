"""chunk_intra_token_parallel 分层测试：L0/L1/L2/Boundary + main(--level)。

Exit-code contract (gdn family style): L0/L1 精度失败 -> exit 1；L2 边界与
Boundary 特殊值不阻塞（仅 [BOUNDARY_PASS/WARN] 记录）。Suite 函数故意不带
test_ 前缀（pytest 忽略布尔返回值，退出码契约由 main() 持有）。

Kernel/golden/precision utilities are imported from example_chunk_intra_token_parallel.

Coverage notes (domain-restricted operator, see the kernel module docstring):
- The FLA pipeline contract fixes chunk_size=64 / sub_chunk_size=16 and only
  accepts S % 64 == 0, DK % 16 == 0 (<= 128), H % 16 == 0 (<= 176); padding
  happens upstream. Tail / prime / non-aligned shapes are therefore OUTSIDE
  the supported domain and are covered as L2 domain rejections -- their
  D-SHAPE-TAIL-*/PRIME tags mark exactly that boundary coverage (the S and
  DK axes each see remainder-1 / mid-remainder / prime rejections).
- Non-default chunk_size / sub_chunk_size values are likewise rejected (L2),
  which is the only meaningful coverage of D-PARAM-chunk_size/sub_chunk_size.
- GK with NaN/Inf is out-of-contract (gates are logsigmoid cumsums): the
  kernel's g0 factorization propagates a NaN/Inf chunk-start gate to the
  whole chunk-head block while the per-pair golden stays finite away from
  that token -- recorded as [BOUNDARY_WARN] (documented semantics
  difference, non-blocking). NaN/Inf in Q propagate identically in both.
- Design.md 10.1 risk 4 (H=256 in-domain but untested) MATERIALIZED: the
  beta-extraction chain exhausts the UB pool at compile time (H=192 fails
  at DK=128, H=208 fails at DK=64). The host bound was tightened to the
  probe-proven worst-case MAX_H=176 (H=176 @ DK=128 compiles and passes
  precision); H over that bound is rejected fail-fast (l2 h_over_staging*).
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from example_chunk_intra_token_parallel import (  # noqa: E402
    check_precision,
    generate_chunk_intra_token_parallel_inputs,
    golden_chunk_intra_token_parallel,
    run_chunk_intra_token_parallel,
)

COVERAGE_CATEGORY = "Fusion"

# L0 gate plan: (name, B, S, H, DK, scale, seed, decay).
# Order: sentinel -> regular B/H/DK variant -> deep-decay value domain ->
# representative user shape (doubles as the perf sentinel for Stage 3).
L0_CASES = [
    ("l0_sentinel", 1, 128, 16, 128, 1.0, 0, None),
    ("l0_regular_bh", 2, 256, 32, 64, 1.0, 1, None),
    ("l0_deep_decay", 1, 128, 16, 128, 1.0, 2, 105),
    ("l0_representative", 1, 8192, 64, 128, 1.0, 3, None),
]


def _scale_qk8(Q, K, GK, Beta):
    """Mid value range: 8x q/k magnitudes (Gqk/Gkk up to ~64)."""
    return (Q.float() * 8.0).to(torch.bfloat16), (K.float() * 8.0).to(torch.bfloat16), GK, Beta


def _shift_q(Q, K, GK, Beta):
    """Asymmetric q value range: components shifted to roughly [-0.7, 1.3]."""
    return (Q.float() + 0.3).to(torch.bfloat16), K, GK, Beta


# L1 functional cases: (name, B, S, H, DK, scale, seed, decay, mutate, tags).
# In-domain shapes only (S%64==0, DK%16==0<=128, H%16==0<=176); value-range
# variants mutate the CPU-side tensors before the single H2D copy.
L1_CASES = [
    (
        "l1_single_chunk",
        1,
        64,
        16,
        128,
        1.0,
        4,
        None,
        None,
        ["D-SHAPE-EDGE", "D-SHAPE-ALIGNED", "D-DTYPE-bf16", "D-DTYPE-fp32", "D-VALRANGE-S"],
    ),
    ("l1_multi_chunk_b4", 4, 256, 16, 128, 1.0, 5, None, None, ["D-SHAPE-ALIGNED"]),
    ("l1_dk16", 1, 256, 16, 16, 1.0, 6, None, None, ["D-SHAPE-ALIGNED"]),
    ("l1_dk48", 1, 256, 16, 48, 1.0, 8, None, None, ["D-SHAPE-ALIGNED"]),
    ("l1_h128", 1, 256, 128, 64, 1.0, 9, None, None, ["D-SHAPE-ALIGNED"]),
    ("l1_scale_nonunity", 1, 128, 16, 128, 1.3, 10, None, None, ["D-PARAM-scale"]),
    ("l1_valrange_m", 1, 128, 16, 128, 1.0, 11, 50, _scale_qk8, ["D-VALRANGE-M"]),
    ("l1_valrange_asym", 1, 128, 16, 128, 1.0, 12, None, _shift_q, ["D-VALRANGE-ASYM"]),
    ("l1_valrange_l", 1, 128, 16, 128, 1.0, 13, 105, None, ["D-VALRANGE-L"]),
]


def _base_inputs(B=1, S=128, H=16, DK=128, seed=100):
    return generate_chunk_intra_token_parallel_inputs(B, S, H, DK, seed=seed)


# L2 domain-rejection builders: each feeds an out-of-domain input that must
# be rejected fail-fast by the host validation (see the kernel module docstring) with the
# root-cause message; L2_CASES (name, expected substring, tags, builder) is
# stitched together after the closures.


def _l2_q_fp16():
    Q, K, GK, Beta = _base_inputs()
    run_chunk_intra_token_parallel(Q.half().npu(), K.npu(), GK.npu(), Beta.npu(), 1.0)


def _l2_gk_bf16():
    Q, K, GK, Beta = _base_inputs()
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.bfloat16().npu(), Beta.npu(), 1.0)


def _l2_beta_fp32():
    Q, K, GK, Beta = _base_inputs()
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.float().npu(), 1.0)


def _l2_s_tail1():
    Q, K, GK, Beta = _base_inputs()
    S = 65  # 64 + 1: remainder-1 tail on the chunk axis
    run_chunk_intra_token_parallel(Q.npu()[:, :S], K.npu()[:, :S], GK.npu()[:, :S], Beta.npu()[:, :S], 1.0)


def _l2_dk_tail1():
    Q, K, GK, Beta = _base_inputs()
    DK = 17  # 16 + 1: remainder-1 tail on the GEMM K axis
    run_chunk_intra_token_parallel(Q.npu()[:, :, :, :DK], K.npu()[:, :, :, :DK], GK.npu()[:, :, :, :DK], Beta.npu(), 1.0)


def _l2_s_tail_mid():
    Q, K, GK, Beta = _base_inputs()
    S = 96  # 64 + 32: mid-remainder tail on the chunk axis
    run_chunk_intra_token_parallel(Q.npu()[:, :S], K.npu()[:, :S], GK.npu()[:, :S], Beta.npu()[:, :S], 1.0)


def _l2_dk_tail_mid():
    Q, K, GK, Beta = _base_inputs()
    DK = 40  # 2*16 + 8: mid-remainder tail on the GEMM K axis
    run_chunk_intra_token_parallel(Q.npu()[:, :, :, :DK], K.npu()[:, :, :, :DK], GK.npu()[:, :, :, :DK], Beta.npu(), 1.0)


def _l2_s_prime():
    Q, K, GK, Beta = _base_inputs()
    S = 67  # prime, fully non-aligned chunk axis
    run_chunk_intra_token_parallel(Q.npu()[:, :S], K.npu()[:, :S], GK.npu()[:, :S], Beta.npu()[:, :S], 1.0)


def _l2_dk_prime():
    Q, K, GK, Beta = _base_inputs()
    DK = 37  # prime, fully non-aligned GEMM K axis
    run_chunk_intra_token_parallel(Q.npu()[:, :, :, :DK], K.npu()[:, :, :, :DK], GK.npu()[:, :, :, :DK], Beta.npu(), 1.0)


def _l2_dk_over_128():
    Q, K, GK, Beta = _base_inputs(DK=256)
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), 1.0)


def _l2_h_not_mult16():
    Q, K, GK, Beta = _base_inputs(H=8)
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), 1.0)


def _l2_h_over_staging():
    Q, K, GK, Beta = _base_inputs(H=272)
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), 1.0)


def _l2_h_over_staging_192():
    # Pins the tightened MAX_H=176 boundary: H=192 fails AscendMemoryPlanning
    # at the worst case DK=128 (probe-verified); rejected fail-fast instead.
    Q, K, GK, Beta = _base_inputs(H=192, DK=128)
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), 1.0)


def _l2_chunk32():
    Q, K, GK, Beta = _base_inputs()
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), 1.0, chunk_size=32)


def _l2_sub8():
    Q, K, GK, Beta = _base_inputs()
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), 1.0, chunk_size=64, sub_chunk_size=8)


def _l2_beta_shape():
    Q, K, GK, Beta = _base_inputs()
    run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu()[:, :, :-1], 1.0)


def _l2_non_contiguous():
    Q, K, GK, Beta = _base_inputs(H=16, DK=16)
    Qt = Q.npu().transpose(2, 3)  # same shape, non-contiguous view
    run_chunk_intra_token_parallel(Qt, K.npu(), GK.npu(), Beta.npu(), 1.0)


def _l2_cpu_device():
    Q, K, GK, Beta = _base_inputs()
    run_chunk_intra_token_parallel(Q, K, GK, Beta, 1.0)  # stay on CPU


L2_CASES = [
    # (name, expected rejection message substring, tags, builder)
    ("q_fp16", "bfloat16", ["D-EXC-DTYPE"], _l2_q_fp16),
    ("gk_bf16", "float32", ["D-EXC-DTYPE"], _l2_gk_bf16),
    ("beta_fp32", "bfloat16", ["D-EXC-DTYPE"], _l2_beta_fp32),
    ("s_tail1", "multiple of chunk_size", ["D-EXC-SHAPE", "D-SHAPE-TAIL-1"], _l2_s_tail1),
    ("dk_tail1", "fractal 16 alignment", ["D-EXC-SHAPE", "D-SHAPE-TAIL-1"], _l2_dk_tail1),
    ("s_tail_mid", "multiple of chunk_size", ["D-EXC-SHAPE", "D-SHAPE-TAIL-MID"], _l2_s_tail_mid),
    ("dk_tail_mid", "fractal 16 alignment", ["D-EXC-SHAPE", "D-SHAPE-TAIL-MID"], _l2_dk_tail_mid),
    ("s_prime", "multiple of chunk_size", ["D-EXC-SHAPE", "D-SHAPE-PRIME"], _l2_s_prime),
    ("dk_prime", "fractal 16 alignment", ["D-EXC-SHAPE", "D-SHAPE-PRIME"], _l2_dk_prime),
    ("dk_over_128", "DK <= 128", ["D-EXC-SHAPE"], _l2_dk_over_128),
    ("h_not_mult16", "multiple of 16", ["D-EXC-SHAPE"], _l2_h_not_mult16),
    ("h_over_staging", "Beta staging bound", ["D-EXC-SHAPE"], _l2_h_over_staging),
    ("h_over_staging_192", "Beta staging bound", ["D-EXC-SHAPE"], _l2_h_over_staging_192),
    ("chunk_size_32", "chunk_size=64", ["D-EXC-SHAPE", "D-PARAM-chunk_size"], _l2_chunk32),
    ("sub_chunk_size_8", "chunk_size=64", ["D-EXC-SHAPE", "D-PARAM-sub_chunk_size"], _l2_sub8),
    ("beta_shape", "Beta shape", ["D-EXC-SHAPE"], _l2_beta_shape),
    ("non_contiguous", "contiguous", ["D-EXC-SHAPE"], _l2_non_contiguous),
    ("cpu_device", "npu device", ["D-EXC-SHAPE"], _l2_cpu_device),
]


def _mut_beta_zero(Q, K, GK, Beta):
    return Q, K, GK, torch.zeros_like(Beta)


def _mut_beta_one(Q, K, GK, Beta):
    return Q, K, GK, torch.ones_like(Beta)


def _mut_qk_zero(Q, K, GK, Beta):
    return torch.zeros_like(Q), torch.zeros_like(K), GK, Beta


def _mut_inf_q(Q, K, GK, Beta):
    Q[0, 0, 0, 0] = float("inf")
    Q[0, 64, 8, 5] = float("-inf")
    return Q, K, GK, Beta


def _mut_nan_q(Q, K, GK, Beta):
    Q[0, 0, 0, 0] = float("nan")
    Q[0, 37, 3, 9] = float("nan")
    return Q, K, GK, Beta


def _mut_nan_gate(Q, K, GK, Beta):
    GK[0, 0, 0, :] = float("nan")  # chunk-start gate of (chunk 0, head 0)
    return Q, K, GK, Beta


def _mut_inf_gate(Q, K, GK, Beta):
    GK[0, 0, 0, :] = float("-inf")  # infinite decay, beyond the value band
    return Q, K, GK, Beta


# Boundary legal-special-value cases (precision-compared, non-blocking):
# (name, tags, B, S, H, DK, scale, seed, decay, mutate)
BOUNDARY_CASES = [
    ("beta_zero", ["D-SPECIAL-ZERO"], 1, 128, 16, 128, 1.0, 200, None, _mut_beta_zero),
    ("beta_one", [], 1, 128, 16, 128, 1.0, 201, None, _mut_beta_one),
    ("qk_zero", ["D-SPECIAL-ZERO"], 1, 128, 16, 128, 1.0, 202, None, _mut_qk_zero),
    ("gate_no_decay", [], 1, 128, 16, 128, 1.0, 203, 0, None),
    ("gate_band_edge", ["D-SPECIAL-DBOUND"], 1, 128, 16, 128, 1.0, 204, 105, None),
    ("inf_q", ["D-SPECIAL-INF"], 1, 128, 16, 128, 1.0, 205, None, _mut_inf_q),
    ("nan_q", ["D-SPECIAL-NAN"], 1, 128, 16, 128, 1.0, 206, None, _mut_nan_q),
    ("nan_gate", ["D-SPECIAL-NAN"], 1, 128, 16, 128, 1.0, 207, None, _mut_nan_gate),
    ("inf_gate", ["D-SPECIAL-INF"], 1, 128, 16, 128, 1.0, 208, None, _mut_inf_gate),
]

# Coverage summary (int counts; tags above are the machine-checked source).
COVERAGE_MANIFEST = {
    "D-DTYPE-bf16": 1,
    "D-DTYPE-fp32": 1,
    "D-SHAPE-ALIGNED": 5,
    "D-SHAPE-EDGE": 1,
    "D-SHAPE-TAIL-1": 2,
    "D-SHAPE-TAIL-MID": 2,
    "D-SHAPE-PRIME": 2,
    "D-VALRANGE-S": 1,
    "D-VALRANGE-M": 1,
    "D-VALRANGE-L": 1,
    "D-VALRANGE-ASYM": 1,
    "D-PARAM-scale": 1,
    "D-PARAM-chunk_size": 1,
    "D-PARAM-sub_chunk_size": 1,
    "D-SPECIAL-ZERO": 2,
    "D-SPECIAL-INF": 2,
    "D-SPECIAL-NAN": 2,
    "D-SPECIAL-DBOUND": 1,
    "D-EXC-DTYPE": 3,
    "D-EXC-SHAPE": 15,
}
COVERAGE_NA = {
    "D-SHAPE-RANK": "fixed rank contract: (B,S,H,DK) inputs / (B,S,H) Beta, no rank flexibility",
}


def _run_precision(level, name, B, S, H, DK, scale, seed, decay=None, mutate=None):
    try:
        Q, K, GK, Beta = generate_chunk_intra_token_parallel_inputs(B, S, H, DK, seed=seed, deep_decay_target=decay)
        if mutate is not None:
            Q, K, GK, Beta = mutate(Q, K, GK, Beta)
        Aqk, Akk = run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), scale)
        Aqk_ref, Akk_ref = golden_chunk_intra_token_parallel(Q, K, GK, Beta, scale)
        ok = True
        for oname, out, ref in (("Aqk", Aqk.cpu(), Aqk_ref), ("Akk", Akk.cpu(), Akk_ref)):
            passed, ratio, max_abs = check_precision(out, ref, "bfloat16")
            print(
                f"{oname}: [PRECISION_{'PASS' if passed else 'FAIL'}] {level} {name} "
                f"shape={tuple(out.shape)} matched_ratio={ratio:.4f} max_abs_error={max_abs:.3e}"
            )
            ok = ok and passed
        return ok
    except Exception as e:  # noqa: BLE001
        print(f"[PRECISION_FAIL] {level} {name}: {type(e).__name__}: {e}")
        return False


def _run_exception(name, fn, expect_msg):
    """Expected rejection: AssertionError whose message contains the root-cause
    substring. Silent acceptance or unrelated exceptions both count as WARN."""
    try:
        fn()
    except AssertionError as e:
        ok = expect_msg in str(e)
        print(f"[BOUNDARY_{'PASS' if ok else 'WARN'}] l2 {name}: rejected with: {e}")
        return ok
    except Exception as e:  # noqa: BLE001
        print(f"[BOUNDARY_WARN] l2 {name}: unexpected {type(e).__name__}: {e}")
        return False
    print(f"[BOUNDARY_WARN] l2 {name}: silently accepted")
    return False


def _run_boundary(name, B, S, H, DK, scale, seed, decay, mutate):
    try:
        Q, K, GK, Beta = generate_chunk_intra_token_parallel_inputs(B, S, H, DK, seed=seed, deep_decay_target=decay)
        if mutate is not None:
            Q, K, GK, Beta = mutate(Q, K, GK, Beta)
        Aqk, Akk = run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), scale)
        Aqk_ref, Akk_ref = golden_chunk_intra_token_parallel(Q, K, GK, Beta, scale)
        ok = True
        detail = ""
        for oname, out, ref in (("Aqk", Aqk.cpu(), Aqk_ref), ("Akk", Akk.cpu(), Akk_ref)):
            passed, ratio, max_abs = check_precision(out, ref, "bfloat16")
            ok = ok and passed
            detail += f" {oname}:ratio={ratio:.4f},max_abs={max_abs:.3e}"
        print(f"[BOUNDARY_{'PASS' if ok else 'WARN'}] boundary {name}{detail}")
        return ok
    except Exception as e:  # noqa: BLE001
        print(f"[BOUNDARY_WARN] boundary {name}: {type(e).__name__}: {e}")
        return False


def run_l0_tests():
    print(f"== L0 ({len(L0_CASES)} cases) ==")
    ok = True
    for name, B, S, H, DK, scale, seed, decay in L0_CASES:
        ok = _run_precision("l0", name, B, S, H, DK, scale, seed, decay) and ok
    return ok


def run_l1_tests():
    print(f"== L1 ({len(L1_CASES)} cases) ==")
    ok = True
    for name, B, S, H, DK, scale, seed, decay, mutate, _tags in L1_CASES:
        ok = _run_precision("l1", name, B, S, H, DK, scale, seed, decay, mutate) and ok
    return ok


def run_l2_tests():
    print(f"== L2 ({len(L2_CASES)} domain rejections) ==")
    for name, expect_msg, _tags, fn in L2_CASES:
        _run_exception(name, fn, expect_msg)


def run_boundary_tests():
    print(f"== Boundary ({len(BOUNDARY_CASES)} legal special values, non-blocking) ==")
    for name, _tags, B, S, H, DK, scale, seed, decay, mutate in BOUNDARY_CASES:
        _run_boundary(name, B, S, H, DK, scale, seed, decay, mutate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="l0", choices=["l0", "l1", "l2", "boundary", "all"])
    args = parser.parse_args()

    import tilelang

    tilelang.disable_cache()
    torch.manual_seed(0)

    blocking_ok = True
    if args.level in ("l0", "all"):
        blocking_ok = run_l0_tests() and blocking_ok
    if args.level in ("l1", "all"):
        blocking_ok = run_l1_tests() and blocking_ok
    if args.level in ("l2", "all"):
        run_l2_tests()
    if args.level in ("boundary", "all"):
        run_boundary_tests()

    if blocking_ok:
        print("Test Passed!")
        sys.exit(0)
    print("[PRECISION_FAIL] Some tests failed")
    sys.exit(1)


if __name__ == "__main__":
    main()
