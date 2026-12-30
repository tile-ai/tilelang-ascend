"""Layered FP32-path experiments for FlashKDA G7 (deterministic data, max-abs-err + anomaly count).

Every copy here is TileLang's copy_gm_to_ub / copy_ub_to_gm / copy_l0c_to_gm, i.e. native Ascend C
DataCopyPad / Fixpipe under the hood. Each experiment dumps its generated Ascend C source to
fp32_path/tools/codegen/<name>.cu so the sync instructions can be inspected.

  E1  cube-only   : bf16 GEMM (transpose_A) -> L0C fp32 [128,128] -> FIXPIPE -> GM fp32 (and bf16)
  E2  vector-only : GM fp32 [128,128] -> UB fp32 (4 x [32,128]) -> GM fp32, correct sync
  E3  cube+1 AIV  : C FIXPIPE fp32 -> cross-flag(FIX) -> V MTE2 fp32 -> S += delta -> GM
  E4  cube+2 AIV  : as E3 with 2 AIVs, each reading its own two quarters (FlashKDA layout)
  E5  multi-chunk : E4 looped 8x with the full V->C / C->V handshake per chunk
  E6  2x2 control : UB offset {0, 8192} x bf16 pre-copy {yes, no}; GM->UB and UB->GM separated;
                    SYNC_OK=True (flag pair BEFORE the dependent copy) vs SYNC_OK=False (flag pair
                    AFTER the copy = the ordering used by the earlier minimal repros)

usage: python exp_layers.py [E1 E2 ...]   (default: all)
"""

import os
import sys

import tilelang
import torch
from tilelang import language as T

HERE = os.path.dirname(os.path.abspath(__file__))
CGEN = os.path.join(HERE, "codegen")
os.makedirs(CGEN, exist_ok=True)

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}
D, BT = 128, 16
SEM_DS = 7


def report(name, got, ref, tol, expect_fail=False):
    """anomaly = NaN/Inf or |got-ref| > tol (absolute; fp32 paths differ from torch only by
    accumulation order ~1e-6, bf16 paths use a bf16-scale absolute tolerance on O(1) data).
    expect_fail=True marks a deliberately broken variant whose failure is deterministic (the WAR
    hazard): the experiment only passes if it does fail. expect_fail=None marks a timing-dependent
    race (old flag ordering): its outcome is reported but does not decide the experiment."""
    got = got.float().cpu()
    ref = ref.float().cpu()
    diff = (got - ref).abs()
    bad = torch.isnan(got) | torch.isinf(got) | (diff > tol)
    maxabs = diff.max().item() if diff.numel() else 0.0
    rel = (diff.norm() / ref.norm()).item()
    clean = bad.sum().item() == 0
    if expect_fail is None:
        status = "race observed this run" if not clean else "no race this run (timing-dependent)"
        ok = True
    elif expect_fail:
        status = "expected FAIL (hazard reproduced)" if not clean else "UNEXPECTED PASS"
        ok = not clean
    else:
        status = "OK" if clean else "FAIL"
        ok = clean
    print(f"  {name:44s} max_abs_err={maxabs:.3e}  rel_err={rel:.3e}  anomalies={bad.sum().item()}/{bad.numel()}  [{status}]")
    return ok


def dump(ker, name):
    try:
        src = ker.get_kernel_source()
        with open(os.path.join(CGEN, name + ".cu"), "w") as f:
            f.write(src)
    except Exception as e:  # pragma: no cover
        print(f"  (codegen dump failed for {name}: {e})")


def det_inputs(dev, seed=7):
    torch.manual_seed(seed)
    A = torch.randn(BT, D, dtype=torch.bfloat16, device=dev)
    B = torch.randn(BT, D, dtype=torch.bfloat16, device=dev)
    return A, B, A.float().T @ B.float()  # fp32 golden delta


# ---------------------------------------------------------------- E1: cube only
@tilelang.jit(pass_configs=pass_configs)
def e1_kernel():
    @T.prim_func
    def main(
        A: T.Tensor([BT, D], "bfloat16"),
        B: T.Tensor([BT, D], "bfloat16"),
        out_f32: T.Tensor([D, D], "float32"),
        out_bf16: T.Tensor([D, D], "bfloat16"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            A_l1 = T.alloc_L1([BT, D], "bfloat16")
            B_l1 = T.alloc_L1([BT, D], "bfloat16")
            l0c = T.alloc_L0C([D, D], "float32")
            with T.Scope("C"):
                T.copy(A[:, :], A_l1[:, :])
                T.copy(B[:, :], B_l1[:, :])
                T.set_flag("mte2", "m", 0)
                T.wait_flag("mte2", "m", 0)
                T.gemm_v0(A_l1, B_l1, l0c, transpose_A=True, init=True)
                T.set_flag("m", "fix", 0)
                T.wait_flag("m", "fix", 0)
                T.copy(l0c, out_f32[:, :])
                T.set_flag("m", "fix", 1)
                T.wait_flag("m", "fix", 1)
                T.copy(l0c, out_bf16[:, :])

    return main


def e1(dev):
    print("E1 cube-only: bf16 GEMM -> L0C fp32 -> FIXPIPE -> GM")
    A, B, gold = det_inputs(dev)
    o32 = torch.zeros(D, D, dtype=torch.float32, device=dev)
    o16 = torch.zeros(D, D, dtype=torch.bfloat16, device=dev)
    k = e1_kernel()
    k(A, B, o32, o16)
    torch.npu.synchronize()
    dump(k, "e1_cube_only_fixpipe")
    ok = report("FIXPIPE fp32->fp32 [128,128] (64KB)", o32, gold, 1e-4)
    ok &= report("FIXPIPE fp32->bf16 [128,128] (32KB)", o16, gold, 1e-1)
    return ok


# ---------------------------------------------------------------- E2: vector only
@tilelang.jit(pass_configs=pass_configs)
def e2_kernel():
    @T.prim_func
    def main(src: T.Tensor([D, D], "float32"), dst: T.Tensor([D, D], "float32")):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            buf = T.alloc_ub([D // 4, D], "float32")
            acc = T.alloc_ub([D // 4, D], "float32")
            with T.Scope("V"):
                T.tile.fill(acc, 0.5)
                T.pipe_barrier("v")
                for q in T.serial(4):
                    T.copy(src[q * (D // 4) : (q + 1) * (D // 4), :], buf[:, :])
                    T.set_flag("mte2", "v", 2)
                    T.wait_flag("mte2", "v", 2)
                    T.tile.add(buf[:, :], buf[:, :], acc[:, :])
                    T.pipe_barrier("v")
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    T.copy(buf[:, :], dst[q * (D // 4) : (q + 1) * (D // 4), :])
                    T.set_flag("mte3", "v", 0)
                    T.wait_flag("mte3", "v", 0)
                    T.set_flag("v", "mte2", 0)  # WAR: buf may be refilled after MTE3 read it
                    T.wait_flag("v", "mte2", 0)

    return main


def e2(dev):
    print("E2 vector-only: GM fp32 -> UB fp32 (4 x [32,128] 16KB) -> (+0.5) -> GM fp32, correct sync")
    torch.manual_seed(11)
    src = torch.randn(D, D, dtype=torch.float32, device=dev)
    dst = torch.zeros(D, D, dtype=torch.float32, device=dev)
    k = e2_kernel()
    k(src, dst)
    torch.npu.synchronize()
    dump(k, "e2_vector_only_gm_ub_gm")
    return report("GM->UB->(+0.5)->GM fp32", dst, src + 0.5, 1e-6)


# ---------------------------------------------------------------- E3/E4/E5: cube + AIV(s)
def make_cv_kernel(n_aiv, n_chunk):
    """n_aiv == 1: only AIV0 exchanges data (AIV1 idle); n_aiv == 2: both AIVs (FlashKDA split)."""

    @tilelang.jit(pass_configs=pass_configs)
    def cv():
        @T.prim_func
        def main(
            A: T.Tensor([n_chunk, BT, D], "bfloat16"),
            B: T.Tensor([n_chunk, BT, D], "bfloat16"),
            ws_delta: T.Tensor([D, D], "float32"),
            state: T.Tensor([D, D], "float32"),
        ):
            with T.Kernel(1, is_npu=True) as (cid, vid):
                A_l1 = T.alloc_L1([BT, D], "bfloat16")
                B_l1 = T.alloc_L1([BT, D], "bfloat16")
                l0c = T.alloc_L0C([D, D], "float32")
                dh = T.alloc_ub([D // 4, D], "float32")
                S_ub = T.alloc_ub([D, D], "float32")
                with T.Scope("C"):
                    for c in T.serial(n_chunk):
                        if c > 0:
                            T.wait_cross_flag(0)  # AIV(s) consumed ws_delta of chunk c-1
                        T.copy(A[c, :, :], A_l1[:, :])
                        T.copy(B[c, :, :], B_l1[:, :])
                        T.set_flag("mte2", "m", 0)
                        T.wait_flag("mte2", "m", 0)
                        T.gemm_v0(A_l1, B_l1, l0c, transpose_A=True, init=True)
                        T.set_flag("m", "fix", 0)
                        T.wait_flag("m", "fix", 0)
                        T.copy(l0c, ws_delta[:, :])  # FIXPIPE fp32 64KB
                        T.set_cross_flag("FIX", SEM_DS)
                with T.Scope("V"):
                    if (vid == 0) if n_aiv == 1 else True:
                        T.tile.fill(S_ub[:, :], 0.0)
                        T.pipe_barrier("v")
                        for _c in T.serial(n_chunk):
                            T.wait_cross_flag(SEM_DS)
                            # n_aiv == 2: AIV v reads delta quarters {2v, 2v+1} into its S rows
                            # [v*D/2, (v+1)*D/2). n_aiv == 1: AIV0 reads all four quarters.
                            for qc in T.serial(4 // n_aiv):
                                q_lo = (vid * (D // 2) if n_aiv == 2 else 0) + qc * (D // 4)
                                T.copy(ws_delta[q_lo : q_lo + D // 4, :], dh[:, :])
                                T.set_flag("mte2", "v", 1)
                                T.wait_flag("mte2", "v", 1)
                                T.tile.add(S_ub[q_lo : q_lo + D // 4, :], S_ub[q_lo : q_lo + D // 4, :], dh[:, :])
                                T.pipe_barrier("v")
                                T.set_flag("v", "mte2", 7)  # WAR: dh may be refilled only after the add
                                T.wait_flag("v", "mte2", 7)
                            T.set_cross_flag("V", 0)  # chunk consumed (AIV -> AIC)
                        T.set_flag("v", "mte3", 3)
                        T.wait_flag("v", "mte3", 3)
                        if n_aiv == 2:
                            T.copy(S_ub[vid * (D // 2) : (vid + 1) * (D // 2), :], state[vid * (D // 2) : (vid + 1) * (D // 2), :])
                        else:
                            T.copy(S_ub[:, :], state[:, :])

        return main

    return cv()


def run_cv(dev, n_aiv, n_chunk, name):
    torch.manual_seed(23)
    A = torch.randn(n_chunk, BT, D, dtype=torch.bfloat16, device=dev)
    B = torch.randn(n_chunk, BT, D, dtype=torch.bfloat16, device=dev)
    gold = sum(A[c].float().T @ B[c].float() for c in range(n_chunk))
    ws_delta = torch.full((D, D), float("nan"), dtype=torch.float32, device=dev)
    state = torch.full((D, D), float("nan"), dtype=torch.float32, device=dev)
    k = make_cv_kernel(n_aiv, n_chunk)
    k(A, B, ws_delta, state)
    torch.npu.synchronize()
    dump(k, name)
    ok = report("state (sum of chunks) fp32", state, gold, 1e-4)
    if n_chunk == 1:
        ok &= report("ws_delta GM", ws_delta, gold, 1e-4)
    return ok


def e3(dev):
    print("E3 cube + single AIV: FIXPIPE fp32 64KB -> cross-flag(FIX) -> MTE2 fp32 16KB x2 -> S += delta (AIV1 idle)")
    return run_cv(dev, 1, 1, "e3_cube_1aiv_fp32")


def e4(dev):
    print("E4 cube + 2 AIV: each AIV reads its two quarters (16KB reads), dual-AIV split")
    return run_cv(dev, 2, 1, "e4_cube_2aiv_fp32")


def e5(dev):
    print("E5 multi-chunk: 8 chunks, full V->C / C->V handshake, fp32 state recurrence")
    return run_cv(dev, 2, 8, "e5_multichunk_2aiv_fp32")


# ---------------------------------------------------------------- E6: 2x2 controlled
def make_2x2(ub_offset_bytes, bf16_precopy, sync_ok, mode):
    """Control the fp32 buffer's UB byte offset via first-use order (TileLang assigns UB offsets
    in order of first use when memory planning is off).

    off=8192: the bf16 staging buffer [32,128] (8192 B) is touched first -> fp32 buffer at 8192.
    off=0   : the fp32 buffer is touched first -> UB 0 (bf16 staging buffer follows).
    bf16_precopy: a bf16 GM->UB->GM copy runs before the fp32 copy. Otherwise the staging
    buffer is only claimed with a 1-row vector fill (no DMA copy) so the layout is unchanged.
    sync_ok: the V->MTE3 flag pair is placed BEFORE (correct) or AFTER (the ordering used by the
    earlier minimal repros) the dependent UB->GM copy.
    """
    off = ub_offset_bytes

    @tilelang.jit(pass_configs=pass_configs)
    def k():
        @T.prim_func
        def main(
            src_bf16: T.Tensor([32, D], "bfloat16"),
            src_f32: T.Tensor([32, D], "float32"),
            dst_f32: T.Tensor([32, D], "float32"),
            dst_pre: T.Tensor([32, D], "bfloat16"),
        ):
            with T.Kernel(1, is_npu=True) as (cid, vid):
                buf = T.alloc_ub([32, D], "float32")
                acc = T.alloc_ub([32, D], "float32")
                pre = T.alloc_ub([32, D], "bfloat16")
                with T.Scope("V"):
                    if off == 0:
                        T.tile.fill(buf[0:1, :], 0.0)  # claim UB offset 0 for the fp32 buffer
                        T.pipe_barrier("v")
                    if bf16_precopy:
                        T.copy(src_bf16[:, :], pre[:, :])
                        T.set_flag("mte2", "v", 3)
                        T.wait_flag("mte2", "v", 3)
                        T.set_flag("v", "mte3", 3)
                        T.wait_flag("v", "mte3", 3)
                        T.copy(pre[:, :], dst_pre[:, :])
                        T.set_flag("mte3", "v", 3)
                        T.wait_flag("mte3", "v", 3)
                    elif off != 0:
                        T.tile.fill(pre[0:1, :], 0.0)  # claim UB offset 0 for the bf16 buffer
                        T.pipe_barrier("v")
                    if mode == "gm2ub":
                        # GM->UB fp32, V op reads UB, then UB->GM with the sync ordering under test
                        T.copy(src_f32[:, :], buf[:, :])
                        T.set_flag("mte2", "v", 2)
                        T.wait_flag("mte2", "v", 2)
                        T.tile.add(buf[:, :], buf[:, :], 0.25)
                        T.pipe_barrier("v")
                        if sync_ok:
                            T.set_flag("v", "mte3", 1)
                            T.wait_flag("v", "mte3", 1)
                        T.copy(buf[:, :], dst_f32[:, :])
                        if not sync_ok:
                            T.set_flag("v", "mte3", 1)
                            T.wait_flag("v", "mte3", 1)
                    elif mode == "war":
                        # FlashKDA G7 pattern: MTE2 fills buf, V adds buf into acc, buf is refilled by
                        # MTE2 for the next chunk. sync_ok inserts the V->MTE2 (WAR) event between the
                        # add and the refill; otherwise only pipe_barrier("v") (the broken attempt).
                        T.tile.fill(acc[:, :], 0.0)
                        T.pipe_barrier("v")
                        for c in T.serial(2):
                            T.copy(src_f32[c * 16 : (c + 1) * 16, :], buf[0:16, :])  # same UB rows every time
                            T.set_flag("mte2", "v", 2)
                            T.wait_flag("mte2", "v", 2)
                            T.tile.add(acc[c * 16 : (c + 1) * 16, :], acc[c * 16 : (c + 1) * 16, :], buf[0:16, :])
                            T.pipe_barrier("v")
                            if sync_ok:
                                T.set_flag("v", "mte2", 7)
                                T.wait_flag("v", "mte2", 7)
                        T.set_flag("v", "mte3", 1)
                        T.wait_flag("v", "mte3", 1)
                        T.copy(acc[:, :], dst_f32[:, :])
                    else:
                        # UB->GM only: UB filled by V, then UB->GM with the sync ordering under test
                        T.tile.fill(buf[:, :], 1.5)
                        T.pipe_barrier("v")
                        if sync_ok:
                            T.set_flag("v", "mte3", 1)
                            T.wait_flag("v", "mte3", 1)
                        T.copy(buf[:, :], dst_f32[:, :])
                        if not sync_ok:
                            T.set_flag("v", "mte3", 1)
                            T.wait_flag("v", "mte3", 1)

        return main

    return k()


def e6(dev):
    print("E6 2x2 control: UB offset {0,8192} x bf16 pre-copy {yes,no}; flag pair BEFORE (ok) / AFTER (bad) the copy")
    torch.manual_seed(31)
    src_f32 = torch.randn(32, D, dtype=torch.float32, device=dev)
    src_bf16 = src_f32.to(torch.bfloat16)
    all_ok = True
    for mode in ("gm2ub", "ub2gm", "war"):
        for sync_ok in (True, False):
            print(f"  -- mode={mode}  sync={'correct' if sync_ok else 'missing/after (old repro)'}")
            for off in (0, 8192):
                for pre in (False, True):
                    dst = torch.full((32, D), float("nan"), dtype=torch.float32, device=dev)
                    dst_pre = torch.zeros(32, D, dtype=torch.bfloat16, device=dev)
                    k = make_2x2(off, pre, sync_ok, mode)
                    k(src_bf16, src_f32, dst, dst_pre)
                    torch.npu.synchronize()
                    if mode == "gm2ub":
                        ref = src_f32 + 0.25
                    elif mode == "war":
                        ref = src_f32.clone()  # acc[0:16] = chunk0, acc[16:32] = chunk1 (identity)
                    else:
                        ref = torch.full_like(src_f32, 1.5)
                    tag = f"{mode} off={off:5d} bf16_pre={'Y' if pre else 'N'} sync={'ok' if sync_ok else 'bad (old repro)'}"
                    # the WAR pattern without the V->MTE2 event must fail (deterministic); the old
                    # flag ordering is a timing-dependent race and is only reported
                    expect_fail = (not sync_ok) if mode == "war" else (None if not sync_ok else False)
                    ok = report(tag, dst, ref, 1e-5, expect_fail=expect_fail)
                    if pre:
                        ok &= report(tag + " (bf16 pre-copy result)", dst_pre, src_bf16, 1e-6)
                    all_ok &= ok
                    dump(k, f"e6_{mode}_off{off}_pre{int(pre)}_sync{int(sync_ok)}")
    return all_ok


if __name__ == "__main__":
    dev = torch.device("npu")
    which = sys.argv[1:] or ["E1", "E2", "E3", "E4", "E5", "E6"]
    results = {}
    for name in which:
        results[name] = globals()[name.lower()](dev)
    print("\nSUMMARY: " + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in results.items()))
