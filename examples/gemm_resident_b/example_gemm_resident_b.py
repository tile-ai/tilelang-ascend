"""L1-resident B-panel INT8 -> INT32 GEMM example for Ascend (AscendC & PTO).

Demonstrates pinning one N-column's full ``(K, block_N)`` B panel in Cube L1
once per AI Core and streaming ``A`` across all M tiles with multi-stage
pipelining, with an automatic L1-budget fallback to the standard pipelined
baseline when ``K * block_N`` exceeds the per-core L1 residency budget.

See issue ``tile-ai/tilelang-ascend#2075``.
"""

import argparse
import contextlib
import statistics
from typing import Callable

import tilelang
import tilelang.language as T
import torch

with contextlib.suppress(ImportError):
    import torch_npu  # noqa: F401

# Ascend 910B (Atlas A2) provides 512 KB L1 per AI Core.
# Reserve 128 KB headroom for default 128x128 3-stage pipelined A_L1 tiles.
ASCEND_A2_L1_BYTES = 512 * 1024
DEFAULT_B_RESIDENT_BUDGET_BYTES = 384 * 1024
DEFAULT_BLOCK_M = 128
DEFAULT_BLOCK_N = 128
DEFAULT_BLOCK_K = 128
DEFAULT_NUM_STAGES = 3


def _require_int(name: str, val: int, *, min_value: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def compute_b_panel_bytes(k: int, block_n: int, elem_bytes: int = 1) -> int:
    """Return byte size of one N-column resident B panel ``(k, block_n)``."""
    _require_int("K", k, min_value=1)
    _require_int("block_N", block_n, min_value=1)
    _require_int("elem_bytes", elem_bytes, min_value=1)
    return k * block_n * elem_bytes


def _default_pass_configs() -> dict:
    return {
        tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
        tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    }


def _validate_tiling(
    m: int,
    n: int,
    k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
) -> tuple[int, int, int]:
    for name, val in (
        ("M", m),
        ("N", n),
        ("K", k),
        ("block_M", block_m),
        ("block_N", block_n),
        ("block_K", block_k),
        ("num_stages", num_stages),
    ):
        _require_int(name, val, min_value=1)
    if m % block_m != 0 or n % block_n != 0 or k % block_k != 0:
        dims = (m, n, k)
        tile = (block_m, block_n, block_k)
        raise ValueError(f"(M, N, K)={dims} must be divisible by tile {tile}")
    return m // block_m, n // block_n, k // block_k


def make_baseline_gemm(
    m: int,
    n: int,
    k: int,
    block_m: int = DEFAULT_BLOCK_M,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    num_stages: int = DEFAULT_NUM_STAGES,
    target: str = "ascendc",
) -> Callable:
    """Build baseline pipelined INT8 -> INT32 GEMM that reloads B per M tile."""
    m_num, n_num, k_num = _validate_tiling(m, n, k, block_m, block_n, block_k, num_stages)

    @tilelang.jit(out_idx=[-1], target=target, pass_configs=_default_pass_configs())
    def kernel():
        @T.prim_func
        def main(
            A: T.Tensor((m, k), "int8"),
            B: T.Tensor((k, n), "int8"),
            C: T.Tensor((m, n), "int32"),
        ):
            with T.Kernel(n_num, is_npu=True) as (cid, _):
                bn = cid
                a_l1 = T.alloc_L1((block_m, block_k), "int8")
                b_l1 = T.alloc_L1((block_k, block_n), "int8")
                c_l0 = T.alloc_L0C((block_m, block_n), "int32")

                with T.Scope("C"):
                    for mb in T.serial(m_num):
                        for bk in T.Pipelined(k_num, num_stages=num_stages):
                            T.copy(A[mb * block_m, bk * block_k], a_l1)
                            T.copy(B[bk * block_k, bn * block_n], b_l1)
                            if bk == 0:
                                T.gemm_v0(a_l1, b_l1, c_l0, init=True)
                            else:
                                T.gemm_v0(a_l1, b_l1, c_l0)
                        T.copy(c_l0, C[mb * block_m, bn * block_n])

        return main

    return kernel()


def make_resident_b_gemm(
    m: int,
    n: int,
    k: int,
    block_m: int = DEFAULT_BLOCK_M,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    num_stages: int = DEFAULT_NUM_STAGES,
    target: str = "ascendc",
    l1_budget_bytes: int = DEFAULT_B_RESIDENT_BUDGET_BYTES,
) -> tuple[Callable, bool]:
    """Build L1-resident B-panel GEMM when ``K * block_N`` fits in budget, else fall back.

    ``DEFAULT_B_RESIDENT_BUDGET_BYTES`` (384 KB) reserves 128 KB headroom out of the
    512 KB Atlas A2 L1 for the default 128x128 3-stage pipelined ``A_L1`` buffers.
    """
    m_num, n_num, k_num = _validate_tiling(m, n, k, block_m, block_n, block_k, num_stages)
    _require_int("l1_budget_bytes", l1_budget_bytes, min_value=0)
    b_bytes = compute_b_panel_bytes(k, block_n, elem_bytes=1)
    if b_bytes > l1_budget_bytes:
        baseline = make_baseline_gemm(
            m,
            n,
            k,
            block_m,
            block_n,
            block_k,
            num_stages,
            target,
        )
        return baseline, False

    @tilelang.jit(out_idx=[-1], target=target, pass_configs=_default_pass_configs())
    def kernel():
        @T.prim_func
        def main(
            A: T.Tensor((m, k), "int8"),
            B: T.Tensor((k, n), "int8"),
            C: T.Tensor((m, n), "int32"),
        ):
            with T.Kernel(n_num, is_npu=True) as (cid, _):
                bn = cid
                # Pin the entire N-column B panel in L1 once per AI Core.
                b_l1 = T.alloc_L1((k_num, block_k, block_n), "int8")
                a_l1 = T.alloc_L1((block_m, block_k), "int8")
                c_l0 = T.alloc_L0C((block_m, block_n), "int32")

                with T.Scope("C"):
                    for bk in T.serial(k_num):
                        T.copy(B[bk * block_k, bn * block_n], b_l1[bk, :, :])

                    # Stream A across all M tiles while reusing resident b_l1.
                    for mb in T.serial(m_num):
                        for bk in T.Pipelined(k_num, num_stages=num_stages):
                            T.copy(A[mb * block_m, bk * block_k], a_l1)
                            if bk == 0:
                                T.gemm_v0(a_l1, b_l1[bk, :, :], c_l0, init=True)
                            else:
                                T.gemm_v0(a_l1, b_l1[bk, :, :], c_l0)
                        T.copy(c_l0, C[mb * block_m, bn * block_n])

        return main

    return kernel(), True


def benchmark_abba_us(
    fn_a: Callable,
    fn_b: Callable,
    a: torch.Tensor,
    b: torch.Tensor,
    flush_buf: torch.Tensor,
    warmup: int = 10,
    rounds: int = 30,
) -> tuple[float, float]:
    """Measure cold-L2 median device-event latency (us) in ABBA order."""
    _require_int("warmup", warmup, min_value=0)
    _require_int("rounds", rounds, min_value=1)
    for _ in range(warmup):
        fn_a(a, b)
        fn_b(a, b)
    torch.npu.synchronize()

    def _time_once(fn: Callable) -> float:
        flush_buf.zero_()
        ev_start = torch.npu.Event(enable_timing=True)
        ev_end = torch.npu.Event(enable_timing=True)
        ev_start.record()
        fn(a, b)
        ev_end.record()
        torch.npu.synchronize()
        return ev_start.elapsed_time(ev_end) * 1e3

    samples_a: list[float] = []
    samples_b: list[float] = []
    for _ in range(rounds):
        samples_a.append(_time_once(fn_a))
        samples_b.append(_time_once(fn_b))
        samples_b.append(_time_once(fn_b))
        samples_a.append(_time_once(fn_a))
    return statistics.median(samples_a), statistics.median(samples_b)


def run_case(
    m: int,
    n: int,
    k: int,
    target: str,
    block_n: int = DEFAULT_BLOCK_N,
    bench: bool = False,
    rounds: int = 30,
) -> None:
    """Verify exact INT32 accuracy and optionally benchmark baseline vs resident-B."""
    if bench:
        _require_int("rounds", rounds, min_value=1)
    base = make_baseline_gemm(m, n, k, block_n=block_n, target=target)
    res, used_resident = make_resident_b_gemm(m, n, k, block_n=block_n, target=target)

    b_bytes = compute_b_panel_bytes(k, block_n, elem_bytes=1)
    expected_resident = b_bytes <= DEFAULT_B_RESIDENT_BUDGET_BYTES
    msg = f"Expected resident={expected_resident} for K={k}, got {used_resident}"
    assert used_resident == expected_resident, msg

    torch.manual_seed(0)
    a = torch.randint(-4, 5, (m, k), dtype=torch.int8, device="npu")
    b = torch.randint(-4, 5, (k, n), dtype=torch.int8, device="npu")
    # Compute exact int32 golden reference on CPU (int32 matmul is not supported on NPU).
    ref = a.cpu().to(torch.int32) @ b.cpu().to(torch.int32)

    out_base = base(a, b)
    out_res = res(a, b)
    torch.npu.synchronize()
    assert torch.equal(out_base.cpu(), ref), "Baseline output mismatch vs int32 golden"
    assert torch.equal(out_res.cpu(), ref), "Resident-B output mismatch vs int32 golden"

    b_kb = b_bytes // 1024
    tag = f"[{target}] M={m:4d} N={n:4d} K={k:4d} | B_L1={b_kb:3d}KB resident={used_resident}"
    if not bench:
        print(f"{tag} | Kernel Output Match!")
        return

    flush_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device="npu")
    base_us, res_us = benchmark_abba_us(base, res, a, b, flush_buf, rounds=rounds)
    speedup = base_us / res_us
    timing = f"base={base_us:8.2f}us | res={res_us:8.2f}us | speedup={speedup:.3f}x"
    print(f"{tag} | {timing} | Kernel Output Match!")


def main() -> None:
    desc = "L1-resident B-panel INT8 -> INT32 GEMM example (AscendC & PTO)"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument(
        "--target",
        default="both",
        choices=["ascendc", "pto", "both"],
        help="Backend target to verify/benchmark",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Run cold-L2 ABBA latency benchmark in addition to accuracy verification",
    )
    parser.add_argument("--rounds", type=int, default=30, help="ABBA benchmark rounds")
    args = parser.parse_args()
    _require_int("rounds", args.rounds, min_value=1)

    targets = ["ascendc", "pto"] if args.target == "both" else [args.target]
    cases = (
        [
            (1024, 2048, 2048),
            (2048, 2048, 2048),
            (4096, 2048, 2048),
            (1024, 2048, 4096),
        ]
        if args.bench
        else [
            (1024, 2048, 2048),
            (1024, 2048, 4096),
        ]
    )
    for target in targets:
        for m, n, k in cases:
            run_case(m, n, k, target=target, bench=args.bench, rounds=args.rounds)


if __name__ == "__main__":
    main()
