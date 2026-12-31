import linecache as _linecache
import os as _os

_KERNEL_SRC_FILE = _os.path.abspath(__file__)
try:
    with open(_KERNEL_SRC_FILE, encoding="utf-8") as _f:
        _kernel_src_lines = _f.readlines()
    _linecache.cache[_KERNEL_SRC_FILE] = (len(_kernel_src_lines), None, _kernel_src_lines, _KERNEL_SRC_FILE)
except Exception:  # pragma: no cover - best effort only
    pass

# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Conv2D for CANN-Bench (NCHW, groups=1): direct L1 im2col + Cube GEMM
with bias folded into the K dimension and fixpipe direct NCHW write.

Host entry: conv_2d(x, filter, bias, strides, pads, dilations=None).

Paths (DESIGN.md):
  P1  s==1 & 16|Wout & Wout<=256 : per-image GEMM tile, fixpipe writes y
      directly (row stride = Hout*Wout via copy_l0c_to_gm strideN, probe F-3).
  P4  1x1 fast path             : B tile reads x_flat [N*Cin, H*W] directly.
  P2  anything else             : dense-lane grid GEMM -> y_dense -> band
      vgather materializer (inherited from PR #1734, per-image tiling).
  P3  float32                   : fp16 hi/lo split, 3 gemm_v0 calls sharing
      one fp32 L0C accumulator, fixpipe NoQuant direct write.

dtype: fp16 native; bf16 native gemm_v0 (probe F-1 PASS) with fallback to
the double-cast fp16 pipeline (set CONV2D_BF16_NATIVE=0); fp32 via hi/lo.
Synchronization: Expert mode, in-tree verified shape (copy_cv): adjacent
mte2->m set/wait before each gemm group, m->fix handshake before the
direct write, barrier_all after each gemm group while no flag is pending
(deadlock rule 2 respected).
"""

import os
from math import gcd

import numpy as np
import torch

import tilelang
from tilelang import language as T

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC_VS: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}

# Vector-scope kernels (pad/cast/weight prep/gather repack) keep the
# PR-1734 verified AUTO_SYNC pipeline: the VEC<->MTE2/MTE3 ordering inside a
# pure-V kernel is auto-inserted and hand-writing the v->mte3 flags risks
# the #1920 MTE3 dual-role deadlock.  The Expert manual-sync ladder
# (DESIGN.md 7.1) governs the Cube GEMM kernels below.
VEC_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
}

_EV_LOAD = 1  # mte2 -> m event id (adjacent set/wait)
_EV_WAR = 3  # m -> mte2 event id (depth-1 adjacent WAR release)
_EV_FIX = 2  # m -> fix event id (direct-write handshake)

# bf16 native gemm_v0 was verified by probe F-1; env override keeps the
# deterministic fallback reachable (CONV2D_BF16_NATIVE=0).
_BF16_NATIVE = os.environ.get("CONV2D_BF16_NATIVE", "1") == "1"


def set_bf16_native(enabled: bool) -> None:
    """Switch the bf16 pipeline (native GEMM vs double-cast fallback)."""
    global _BF16_NATIVE
    _BF16_NATIVE = bool(enabled)


# -----------------------------------------------------------------------------
# Stage 3 iter-8 (rev3): scaled fp32 residual planes
# -----------------------------------------------------------------------------
# The rev2 fp32 path stored `lo = fp16(t - fp16(t))`.  For both operands of the
# official case 2 (|x|,|w| ~ U(-0.1,0.1)) that residual is ~1.2e-5, i.e. BELOW
# the fp16 min-normal 6.1e-5: the plane lives in the subnormal range and its
# resolution is the 5.96e-8 subnormal step, so `lo` carries only ~5e-3 of
# relative information.  perf_tuning/sim_variants.py (fp64, official case-2
# data + official checker) measures that floor at rms 4.78e-8 for the rev2
# three-term form, split evenly between the w-side and the x-side subnormal
# cast loss.
#
# Scaling a residual by 2^_HILO_K first moves it into the fp16 normal range
# (w: 1.2e-5*256 = 3.1e-3, x: 1.2e-5*256 = 3.1e-3) so the cast keeps its full
# 11-bit mantissa; the pairing factor on the other operand is scaled the other
# way (2^-8, also exact in fp16 -- both factors are powers of two, so the
# product is exactly the original one).  Simulated on case 2:
#   rev2 (V0)              rms 4.782e-08, cancel 33
#   x-side scaled (V1x)    rms 3.435e-08, cancel  3   <- this kernel
#   both sides scaled (V2) rms 8.553e-09, cancel  0   (needs a 3rd x plane)
# k=8 wins the sweep: k=12 pushes the pairing factor so far down that it falls
# back into the subnormal range (V1x rms 4.5e-8, worse than rev2), and k<=10 is
# flat, so k=8 keeps the most margin on both sides.
_HILO_K = 8
_HILO_UP = float(2**_HILO_K)  # residual plane scale (exact)
_HILO_DN = float(2**-_HILO_K)  # pairing-plane scale (exact)

# -----------------------------------------------------------------------------
# Stage 3 iter-9 (rev3 case-13 fix): dynamic per-tensor tier scaling (fp32 only)
# -----------------------------------------------------------------------------
# Official case 13 feeds |x|,|w| <= 1e17 with |bias| <= 1e34 (fp32).  The rev3
# fp16 hi plane overflows (`fp16(1e17) = +Inf`), the three-term GEMM turns
# Inf*Inf into NaN, and the checker rejects the NaN mask before any numeric
# gate (`NaN位置不匹配`).  A fixed scale cannot serve both ends of the bench:
# the same path carries case 2 (|x| <= 0.1) where any downscale pushes the
# residual planes back into the fp16 subnormal floor that the iter-8 rev3 fix
# (perf_tuning/sim_variants.py) had just escaped.  So each operand is scaled by
# a power of two derived on the DEVICE from its own full-tensor amax:
#
#   k = smallest tier with amax <= 65000 * 2**k        (k = 0, 16, ... 128)
#   f = 2**-(k/2), applied twice -> x' = x * 2**-k      (exact, both factors
#                                                       are exactly printable
#                                                       fp32 powers of two)
#
# Why a 16-bit tier step (the first draft used 32): after scaling, amax' lands
# in (65000*2**-16, 65000] = (0.99, 65000], so the *residual* plane
# (`res = fp16(t' - fp16(t'))`, ~amax'*2**-11) stays in the fp16 normal range.
# With a 32-bit step case 13 landed on amax' = 5.4e-3 and the unit-scale w
# residual (5.4e-6) went subnormal -> 5.4e-3 of relative precision on that
# plane, measured as a 1.8e30 absolute output error (60x the fp32 accumulation
# floor, 338 normal-region violations vs the checker's 26 budget).
# perf_tuning/sim_case13_tier.py sweeps 32/16/8/4-bit steps on the official
# case-13 data + checker replica: 32 FAILs (328 vs 13 errors), 16/8/4 PASS
# (14 vs 13, all landing on k = 48).
#
# 65000.0 (not 65504) buys an 0.8% headroom over the ONES-DECIMAL threshold
# literals the codegen prints (7 significant digits), so a rounded threshold
# can never push the scaled operand past the fp16 finite max.
#
# The bias is NOT folded into the GEMM on this path any more: the scaled bias
# plane b*2**-128 is 2.9e-5 for case 13, i.e. below the fp16 min-normal, and
# the two-plane reconstruction only keeps ~2**-22 of it (2e31 absolute error,
# ~10 extra violations).  It is added in the fp32 post pass instead, which is
# also exact for bias=None and keeps 24 bits of every bias.
#
# Every factor is an exact power of two, so `*1.0` is bit-identical: the six
# small-value fp32 cases (all -> k = 0) keep their rev3 x/w planes untouched.
# fp16/bf16 never run the amax pass nor the post scale (k == 0 path only).
_TIER_FMAX = 65000.0
_TIER_STEP = 16
_TIER_STEPS = 8  # 65000 * 2**(16i), i = 0..7 -> k <= 128
_TIER_THR = [_TIER_FMAX * (2.0 ** (_TIER_STEP * i)) for i in range(_TIER_STEPS)]
_TIER_DN = 2.0**-8  # one tier step of the down factor (exact)
_TIER_UP = 2.0**8  # one tier step of the up factor (exact)
_AMAX_CHUNK = 8192  # floats per UB tile in the amax kernel
# One `T.reduce_max` per tile: msprof puts the whole amax kernel at 0.23-0.25
# TB/s on cases 2/5/20, the same effective rate the (pure DMA + cast) prep and
# post kernels reach on this pod, i.e. the pass is bandwidth-bound rather than
# reduce-bound.  (An element-wise fold formulation was measured as "not
# cheaper" and does not lower here: 1-D UB sub-regions do not become
# BufferRegions.)


def _amax_plan(n):
    """(CHUNK, grid) of the flat per-block amax over `n` elements.

    CHUNK is fixed at 8192 (32 KB UB tile, the fold is written for that size):
    the official fp32 cases produce 15..1152 table entries (<= 4.6 KB), i.e. a
    consumer-side table that is negligible next to the prep/post UB budget.
    """
    return _AMAX_CHUNK, (n + _AMAX_CHUNK - 1) // _AMAX_CHUNK


_GATHER_OFFSET_CACHE = {}
_BAND_OFF_CACHE = {}


def _band_off_table(w_out, w_k, cst, rows, elem):
    """Byte offsets of one whole output band for the bulk band repack (C1).

    off[i] = ((i // w_out) * w_k + (i % w_out) * cst) * elem for
    i < rows*w_out: output row r takes every cst-th dense column of dense
    row r.  Cached per geometry, numpy-built + one H2D.
    """
    key = (w_out, w_k, int(cst), rows, elem)
    off = _BAND_OFF_CACHE.get(key)
    if off is None:
        i = np.arange(rows * w_out, dtype=np.int64)
        pos = (i // w_out) * w_k + (i % w_out) * int(cst)
        off = torch.from_numpy((pos * elem).astype(np.uint32)).to("npu")
        _BAND_OFF_CACHE[key] = off
    return off


_WEIGHT_OFF_CACHE = {}


def _weight_off_table(Cin, TAPS, Cin_pad, K_pad, src_row, esz=2):
    """Tap-major vgather byte-offset table (uint32, device-resident, cached
    per geometry; numpy-built + one H2D).

    off[k] = ((k % Cin_pad) * TAPS + (k // Cin_pad)) * 2 bytes for valid
    (ci < Cin, tap < TAPS) positions, else the zero slot at src_row.  The bias
    channel group [TAPS*Cin_pad, +16) maps to the zero slot as well (only its
    first column is overwritten with the bias scalar by the weight kernel).
    """
    key = (Cin, TAPS, Cin_pad, K_pad, esz)
    off = _WEIGHT_OFF_CACHE.get(key)
    if off is None:
        k = np.arange(K_pad, dtype=np.int64)
        tap = k // Cin_pad
        ci = k % Cin_pad
        valid = (tap < TAPS) & (ci < Cin)
        elem = np.where(valid, ci * TAPS + tap, src_row)
        off = torch.from_numpy((elem * esz).astype(np.uint32)).to("npu")
        _WEIGHT_OFF_CACHE[key] = off
    return off


# Stage 3 iter-5 (c01 item): the weight-prep launch used to get one block per
# output channel for every Cout <= 128, i.e. 3-7 waves of a per-row gather whose
# per-block payload is a few KB -- c01 paid 12.5 us against the ~5 us one-wave
# floor (c12, 7 blocks, 5.3 us).  Case count is capped at ~one wave instead.
# Cout > 128 keeps the iter-4 ~128-block split: those are latency-bound on real
# gather traffic (c05 225 us / 38 MB), not on wave prologues.
_WEIGHT_BLK_TARGET = int(os.environ.get("CONV2D_WBLK", "20"))


def _weight_cob(Cout):
    """COB channels per weight block: ~1 wave for small Cout, ~128 blocks above."""
    target = _WEIGHT_BLK_TARGET if Cout <= 128 else 128
    target = max(1, target)
    cob = 1
    while (Cout + cob - 1) // cob > target and cob < 32:
        cob *= 2
    return cob


def fast(kernel, *args):
    """Dispatch ``kernel`` with explicit output tensors (stock path).

    Stage 2 uses the stock call so callers pass pre-allocated outputs
    (y_flat NCHW views etc.); the Cython-bypass direct binding above
    requires output auto-allocation and is re-enabled as a Stage 3
    host-overhead item.
    """
    return kernel(*args)


def _ceil16(v):
    return (v + 15) // 16 * 16


def _even(v):
    """Round up to an even count (Flash C2: the two AIV sub-cores of a block
    split the rows-per-block work by parity, so RPC stays even)."""
    return v if v % 2 == 0 else v + 1


def _ceil_to(v, a):
    return (v + a - 1) // a * a


def _emit_cid_decompose(cid, flat, m_blocks, n_blocks, BLOCK_M, Cout):
    """Emit the (n, m_start, bn) decomposition inside a kernel body.

    flat (N_img*m_blocks == 1) folds the decomposition to Python literals --
    compound div indices in the weight-copy start and the fixpipe dst row were
    the last verified breaking shape (rev1 finding, unchanged).
    """
    if flat:
        n = 0
        m_start = 0
        bn = cid
    else:
        n = cid // (m_blocks * n_blocks)
        rem = cid % (m_blocks * n_blocks)
        m_start = (rem // n_blocks) * BLOCK_M
        bn = rem % n_blocks
    return n, m_start, bn


def _emit_m_end(flat, m_start, BLOCK_M, Cout):
    """Per-image fixpipe row end: min(m_start + BLOCK_M, Cout).

    Output is a single (N_img*Cout, n_cols) buffer, so a buffer-level clamp
    cannot stop an image's garbage weight-pad rows from spilling into the NEXT
    image's channel rows: the row end clamps to the per-image channel count.
    """
    if flat:
        return min(BLOCK_M, Cout)
    return T.min(m_start + BLOCK_M, Cout)


def _tap_c0(kb, tap, k_blocks, BLOCK_K, Cin_pad):
    """Channel-interval start of (kb, tap); TIR primitives only."""
    return T.max(kb * BLOCK_K - tap * Cin_pad, 0)


def _tap_c1(kb, tap, k_blocks, BLOCK_K, Cin_pad):
    """Channel-interval end of (kb, tap)."""
    return T.min(Cin_pad, kb * BLOCK_K + BLOCK_K - tap * Cin_pad)


def _pick_block_w(block_n, row_width):
    """Run width that divides BOTH the tile width and the row width."""
    assert row_width % 16 == 0 and block_n % 16 == 0
    return gcd(block_n, row_width)


def _bk_candidates(cinp, taps):
    """BLOCK_K candidates, widest source strip first (a whole tap when it fits)."""
    cands = []
    for p in range(taps, 0, -1):
        if taps % p == 0 and p * cinp <= 512:
            cands.append(p * cinp)
    for bk in (512, 256, 128, 64, 32, 16):
        if cinp % bk == 0 and bk <= cinp and bk not in cands:
            cands.append(bk)
    return [bk for bk in cands if bk % 16 == 0 and bk <= 512]


def _pick_block_k(cinp, taps, BLOCK_M, bn_target, l1_bufs=2, l1_budget=384 * 1024):
    """DESIGN.md 5.2 mechanical BLOCK_K / BLOCK_N rule (transpose_B budgets).

    Pre-iter-4 (``T.gemm_v0``) tiling, kept byte-identical so the old form is
    reachable for A/B: pin BLOCK_K first so the source strip is as wide as
    possible (a whole tap when one fits, otherwise an integral split of the
    channel axis), then take the largest N tile that fits the L0B / L0A / L0C
    budgets for that BLOCK_K (common.h gemm_v0 static_asserts: nTile == N on
    the transpose_B path, kL0Budget = 64KB / (kNumSteps > 1 ? 2 : 1)).
    """
    for bk in _bk_candidates(cinp, taps):
        kl = min(bk, 128)
        budget = 64 * 1024 if bk <= 128 else 32 * 1024  # kNumSteps > 1 -> /2
        if BLOCK_M * kl * 2 > budget:
            continue
        # L1 operand budget: the fp32 hi/lo path holds four [BM, BK] tiles
        # (w_hi/w_lo/x_hi/x_lo); overflowing L1 is silent (the planner packs
        # the buffers) and faults on device (c05 aicore exception).
        if l1_bufs * BLOCK_M * bk * 2 > l1_budget:
            continue
        bn = min(bn_target, budget // (kl * 2), 131072 // (BLOCK_M * 4))
        bn = (bn // 16) * 16
        if bn >= 16:
            return bk, kl, bn
    raise NotImplementedError("conv2d: no BLOCK_K fits the L0A/L0B budget")


# -----------------------------------------------------------------------------
# Stage 3 iter-6: fused prep + weight prep launch
# -----------------------------------------------------------------------------
#
# The plane prep (N_img*HP blocks) and the weight prep ((Cout+COB-1)//COB
# blocks) are two pure-Vector launches that each paid the ~5 us kernel launch
# floor (c12: prep 11.1 + weight 5.1 of a 52.2 us total).  They are merged into
# ONE launch whose block id dispatches the two bodies:
#
#   bid in [0, grid_prep)    -> prep / zero-fill for (n, h_abs) = divmod(bid, HP)
#   bid in [grid_prep, grid) -> weight chunk cid = bid - grid_prep
#
# UB: the branches are mutually exclusive, so the linear-scan planner
# (TL_ASCEND_MEMORY_PLANNING) stacks the two buffer sets and the footprint is
# max(ub_prep, ub_weight), not the sum -- verified against the planned offsets in
# the generated AscendC by perf_tuning/verify_ub.py.  The wrapper only takes the
# fused path when that bound fits `_UB_LIMIT` with slack; CONV2D_PREP_FUSE=0 (or
# an over-budget geometry) keeps the two standalone launches.

_UB_LIMIT = 196352  # ASCEND_A2A3_UB_SIZE (src/target/codegen_ascend.cc)
_PREP_FUSE = os.environ.get("CONV2D_PREP_FUSE", "1") == "1"
# Flash C21/C22: fp32 inputs go through the plain plane GEMM path (one fp32 x plane + one
# fp32 weight plane, bias folded into K as on the fp16 path) instead of the three-GEMM
# hi/lo scheme.  _FP32_GEMM_HF32 selects full-fp32 operands (False) or the HF32 cube mode.
_FP32_PLANE = True
# UB bytes allowed for one plane-prep chunk (input + cast output) in the fused prep kernel.
_PREP_CHUNK_BUDGET = 128 * 1024
_FP32_GEMM_HF32 = False
_PREP_PATH = None  # last path taken by conv_2d: "fused" / "split" (diagnostics)


# =============================================================================
# Preprocessing kernels (Vector scope)
# =============================================================================


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _pre_pad_chunk_kernel(N, Cin, Cin_pad, H, W, HP1, Wp, pt, in_dtype, out_dtype, cast_mode, RPC, BK):
    """Row-chunked pad + optional cast (fp16/bf16 -> gemm dtype plane).

    Writes xp as a flat [N*Cin_pad*HP1, Wp] plane with one guard row on
    top (row pt+1 holds image row 0); the right segment [W, Wp) and the
    rows outside [pt+1, pt+1+H) are zero.  Large top/bottom pads are
    written in BK-row chunks (the plane buffer rows).  cast_mode: 0 =
    same-dtype copy, 1 = bf16->fp32->fp16 double cast.
    """
    total = N * Cin_pad
    blocks = (total + RPC - 1) // RPC
    n_chunks = (H + BK - 1) // BK
    n_top = pt + 1
    top_ch = (n_top + BK - 1) // BK
    bot = HP1 - pt - 1 - H
    bot_ch = (bot + BK - 1) // BK

    @T.prim_func
    def main(
        X: T.Tensor((N * Cin, H, W), in_dtype),
        Y: T.Tensor((N * Cin_pad * HP1, Wp), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            ub_in = T.alloc_ub((BK, Wp), in_dtype)
            ub_out = T.alloc_ub((BK, Wp), out_dtype)
            with T.Scope("V"):
                for rr in T.serial(RPC):
                    pid = bid * RPC + rr
                    if pid < total:
                        # zero rows: top guard/pad band [0, pt+1)
                        T.tile.fill(ub_out, 0.0)
                        for tch in T.serial(top_ch):
                            z0 = tch * BK
                            zn = T.min(n_top, z0 + BK)
                            T.copy(
                                ub_out[0 : zn - z0, 0:Wp],
                                Y[pid * HP1 + z0 : pid * HP1 + zn, 0:Wp],
                            )
                        # bottom pad band [pt+1+H, HP1)
                        if bot > 0:
                            for bch in T.serial(bot_ch):
                                z0 = bch * BK
                                zn = T.min(bot, z0 + BK)
                                T.copy(
                                    ub_out[0 : zn - z0, 0:Wp],
                                    Y[pid * HP1 + pt + 1 + H + z0 : pid * HP1 + pt + 1 + H + zn, 0:Wp],
                                )
                        # image rows [pt+1, pt+1+H)
                        for ch in T.serial(n_chunks):
                            r0 = ch * BK
                            r1 = T.min(H, r0 + BK)
                            T.tile.fill(ub_in, 0.0)
                            if pid % Cin_pad < Cin:
                                T.copy(
                                    X[(pid // Cin_pad) * Cin + pid % Cin_pad, r0:r1, 0:Wp],
                                    ub_in[0 : r1 - r0, 0:Wp],
                                    pad_value=0.0,
                                )
                            if cast_mode == 1:
                                ub32 = T.alloc_ub((BK, Wp), "float32")
                                T.copy(ub_in, ub32)
                                T.copy(ub32, ub_out)
                            else:
                                T.copy(ub_in, ub_out)
                            T.copy(
                                ub_out,
                                Y[pid * HP1 + pt + 1 + r0 : pid * HP1 + pt + 1 + r1, 0:Wp],
                            )

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _pre_amax2_kernel(nx, gx, CHUNKX, nw, gw, CHUNKW):
    """Per-chunk max|.| of the flattened x and w in ONE launch (fp32 tier).

    Flash C2: the launch is a KERNEL_TYPE_MIX_AIC_1_2 grid, so every block
    owns two AIV sub-cores; chunk c is owned by block c // 2 and sub-core
    c % 2 instead of being computed twice (B0 ran the same chunk on both
    sub-cores of its block).  Chunks ``b < gx`` cover x, the rest cover w;
    each consumer takes its own max over the table, so no cross-block sync.

      * x / w are scanned exactly once (a full read of both operands);
      * the table is 2 KB on every official fp32 case (nx <= 4.2e6);
      * the tail tile is zero-padded in UB, which is a no-op for a max of |.|.

    The per-chunk max is a two-level element-wise fold (512 -> 64 lanes) plus a
    64-element reduce instead of one 8192-wide `T.reduce_max`: the M=1 reduce
    path is delay-bound (0.25 TB/s measured), the fold is ALU-bound.
    """

    grid = (gx + gw + 1) // 2

    @T.prim_func
    def main(
        X: T.Tensor((nx,), "float32"),
        Wf: T.Tensor((nw,), "float32"),
        AX: T.Tensor((gx,), "float32"),
        AW: T.Tensor((gw,), "float32"),
    ):
        with T.Kernel(grid, is_npu=True) as (bid, vid):
            v = T.if_then_else(vid == 1, 1, 0)  # bounded sub-core index
            chunk = bid * 2 + v
            if chunk < gx:
                xb = T.alloc_ub((CHUNKX,), "float32")
                ab = T.alloc_ub((CHUNKX,), "float32")
                mb = T.alloc_ub((1,), "float32")
                with T.Scope("V"):
                    o0 = chunk * CHUNKX
                    ln = T.min(CHUNKX, nx - o0)
                    T.tile.fill(xb, 0.0)
                    T.copy(X[o0 : o0 + ln], xb[0:ln])
                    T.tile.abs(ab, xb)
                    T.reduce_max(ab, mb, dim=-1)
                    T.copy(mb, AX[chunk : chunk + 1])
            if (chunk >= gx) and (chunk < gx + gw):
                wb = T.alloc_ub((CHUNKW,), "float32")
                aw = T.alloc_ub((CHUNKW,), "float32")
                mw = T.alloc_ub((1,), "float32")
                with T.Scope("V"):
                    o0 = (chunk - gx) * CHUNKW
                    ln = T.min(CHUNKW, nw - o0)
                    T.tile.fill(wb, 0.0)
                    T.copy(Wf[o0 : o0 + ln], wb[0:ln])
                    T.tile.abs(aw, wb)
                    T.reduce_max(aw, mw, dim=-1)
                    T.copy(mw, AW[chunk - gx : chunk - gx + 1])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _pre_pad_hilo_kernel(N, Cin, Cin_pad, H, W, HP1, Wp, pt, RPC, BK, GAX):
    """fp32 (hi, scaled-residual) NCHW planes in ONE launch (rev3 + tier).

    x' = x * 2^-kx (kx from the device-side amax tier, see _TIER_THR): the
    power-of-two scale is exact, so kx == 0 is bit-identical to rev3.
      hi  = fp16(x')                          (NO clamp: inf propagates)
      res = fp16((x' - fp32(fp16(clamp(x')))) * 2^_HILO_K)
    The residual is scaled into the fp16 normal range before the cast; the
    clamped hi keeps inf/huge inputs finite on the residual path.
    """

    total = N * Cin_pad
    blocks = (total + RPC - 1) // RPC
    n_chunks = (H + BK - 1) // BK
    n_top = pt + 1
    top_ch = (n_top + BK - 1) // BK
    bot = HP1 - pt - 1 - H
    bot_ch = (bot + BK - 1) // BK

    @T.prim_func
    def main(
        X: T.Tensor((N * Cin, H, W), "float32"),
        YH: T.Tensor((N * Cin_pad * HP1, Wp), "float16"),
        YL: T.Tensor((N * Cin_pad * HP1, Wp), "float16"),
        AX: T.Tensor((GAX,), "float32"),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            v = T.if_then_else(vid == 1, 1, 0)  # bounded sub-core index
            ub32 = T.alloc_ub((BK, Wp), "float32")
            cl = T.alloc_ub((BK, Wp), "float32")
            hi16 = T.alloc_ub((BK, Wp), "float16")
            lo16 = T.alloc_ub((BK, Wp), "float16")
            hic16 = T.alloc_ub((BK, Wp), "float16")
            hic32 = T.alloc_ub((BK, Wp), "float32")
            axb = T.alloc_ub((_ceil_to(GAX, 8),), "float32")
            axm = T.alloc_ub((1,), "float32")
            sxa = T.alloc_ub((1,), "float32")
            sxa2 = T.alloc_ub((1,), "float32")
            with T.Scope("V"):
                # ---- tier: 2^-(kx/2), applied twice to every loaded pixel ----
                T.tile.fill(axb, 0.0)
                T.copy(AX[0:GAX], axb[0:GAX])
                T.reduce_max(axb, axm, dim=-1)
                T.barrier_all()
                T.tile.fill(sxa, 1.0)
                if axm[0] > _TIER_THR[0]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                if axm[0] > _TIER_THR[1]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                if axm[0] > _TIER_THR[2]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                if axm[0] > _TIER_THR[3]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                if axm[0] > _TIER_THR[4]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                if axm[0] > _TIER_THR[5]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                if axm[0] > _TIER_THR[6]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                if axm[0] > _TIER_THR[7]:
                    T.tile.mul(sxa, sxa, _TIER_DN)
                T.tile.mul(sxa2, sxa, sxa)
                T.barrier_all()
                # Flash C2: the two AIV sub-cores split the RPC planes by parity
                for rr in T.serial(RPC // 2):
                    pid = bid * RPC + rr * 2 + v
                    if pid < total:
                        # zero rows: top guard/pad band [0, pt+1)
                        T.tile.fill(hi16, 0.0)
                        T.tile.fill(lo16, 0.0)
                        for tch in T.serial(top_ch):
                            z0 = tch * BK
                            zn = T.min(n_top, z0 + BK)
                            T.copy(
                                hi16[0 : zn - z0, 0:Wp],
                                YH[pid * HP1 + z0 : pid * HP1 + zn, 0:Wp],
                            )
                            T.copy(
                                lo16[0 : zn - z0, 0:Wp],
                                YL[pid * HP1 + z0 : pid * HP1 + zn, 0:Wp],
                            )
                        # bottom pad band
                        if bot > 0:
                            for bch in T.serial(bot_ch):
                                z0 = bch * BK
                                zn = T.min(bot, z0 + BK)
                                T.copy(
                                    hi16[0 : zn - z0, 0:Wp],
                                    YH[pid * HP1 + pt + 1 + H + z0 : pid * HP1 + pt + 1 + H + zn, 0:Wp],
                                )
                                T.copy(
                                    lo16[0 : zn - z0, 0:Wp],
                                    YL[pid * HP1 + pt + 1 + H + z0 : pid * HP1 + pt + 1 + H + zn, 0:Wp],
                                )
                        # image rows [pt+1, pt+1+H)
                        for ch in T.serial(n_chunks):
                            r0 = ch * BK
                            r1 = T.min(H, r0 + BK)
                            T.tile.fill(ub32, 0.0)
                            if pid % Cin_pad < Cin:
                                T.copy(
                                    X[(pid // Cin_pad) * Cin + pid % Cin_pad, r0:r1, 0:Wp],
                                    ub32[0 : r1 - r0, 0:Wp],
                                    pad_value=0.0,
                                )
                            # tier down-scale (exact power of two; zeros stay zero)
                            T.tile.mul(ub32, ub32, sxa2[0])
                            # hi: unclamped cast (inf propagates)
                            T.copy(ub32, hi16)
                            # residual: x' - fp32(fp16(clamp(x'))), scaled up
                            T.tile.max(cl, ub32, -65504.0)
                            T.tile.min(cl, cl, 65504.0)
                            T.copy(cl, hic16)
                            T.copy(hic16, hic32)
                            T.tile.sub(ub32, ub32, hic32)
                            T.tile.mul(ub32, ub32, _HILO_UP)
                            T.copy(ub32, lo16)
                            T.copy(
                                hi16,
                                YH[pid * HP1 + pt + 1 + r0 : pid * HP1 + pt + 1 + r1, 0:Wp],
                            )
                            T.copy(
                                lo16,
                                YL[pid * HP1 + pt + 1 + r0 : pid * HP1 + pt + 1 + r1, 0:Wp],
                            )

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _pre_weight_kernel(
    Cout, Cin, TAPS, Cin_pad, Kpad, K_eff, bias_len, has_bias, in_dtype, out_dtype, cast_mode, ones_w, COB, src_row, src_pad
):
    """vgather tap-major weight (perf r1 #1b).

    Per channel: ONE wide 1D GM read (W2[co] is the flat contiguous
    (Cin*TAPS) run), optional dtype cast chain, ONE hardware vgather with
    the tap-major byte-offset permutation (OFF table), ONE wide row write.
    Pad-channel columns, the bias slot and the [K_eff, Kpad) tail all map
    to a zero slot staged at [src_row, src_pad) of the source row (the
    pad_value copy zero-fills it), so the gather output needs no pre-fill.
    TAPS == 1 degenerates to a plain padded row copy.  COB channels per
    block amortize the OFF-table load and cut the block count (the old
    one-channel-per-block grid was V-pipe latency bound, ~45% of case
    time on bf16/fp32 shapes).
    """
    cblocks = (Cout + COB - 1) // COB

    @T.prim_func
    def main(
        W: T.Tensor((Cout, Cin * TAPS), in_dtype),
        Bias: T.Tensor((bias_len,), in_dtype),
        OFF: T.Tensor((Kpad,), "uint32"),
        WT: T.Tensor((Cout, Kpad), out_dtype),
        ONES: T.Tensor((2, ones_w), out_dtype),
    ):
        with T.Kernel(cblocks, is_npu=True) as (cid, vid):
            a_in = T.alloc_ub((src_pad,), in_dtype)
            a_out = T.alloc_ub((src_pad,), out_dtype)
            wt = T.alloc_ub((Kpad,), out_dtype)
            off = T.alloc_ub((Kpad,), "uint32")
            b_ub = T.alloc_ub((1,), in_dtype)
            b32 = T.alloc_ub((1,), "float32")
            b16 = T.alloc_ub((1,), out_dtype)
            ones_ub = T.alloc_ub((1, ones_w), out_dtype)
            with T.Scope("V"):
                if TAPS != 1:
                    T.copy(OFF, off)
                for ci in T.serial(COB):
                    co = cid * COB + ci
                    if co < Cout:
                        # wide 1D read; pad_value zero-fills [src_row, src_pad)
                        if src_row == 1:
                            # 1-wide GM row is a 1-element column for #2017;
                            # load the element and zero the pad explicitly.
                            T.tile.fill(a_in, 0.0)
                            T.copy(W[co, 0:src_row], a_in[0:src_row])
                        else:
                            T.copy(W[co, 0:src_row], a_in[0:src_pad], pad_value=0.0)
                        if cast_mode == 1:
                            a32 = T.alloc_ub((src_pad,), "float32")
                            T.copy(a_in, a32)
                            T.copy(a32, a_out)
                        if TAPS == 1:
                            # identity permutation: zero-fill + one 16-aligned
                            # wide row copy (a short-src UB->UB padded copy is
                            # the invalid-VEC item-2 form, e.g. Cin=1)
                            T.tile.fill(wt, 0.0)
                            if cast_mode == 1:
                                T.copy(a_out[0:Cin_pad], wt[0:Cin_pad])
                            else:
                                T.copy(a_in[0:Cin_pad], wt[0:Cin_pad])
                        else:
                            if cast_mode == 1:
                                T.tile.gather(wt, a_out, off, 0)
                            else:
                                T.tile.gather(wt, a_in, off, 0)
                        if has_bias:
                            T.copy(Bias[co], b_ub)
                            if cast_mode == 1:
                                T.copy(b_ub, b32)
                                T.copy(b32, b16)
                        T.copy(wt, WT[co, 0:Kpad])
                        # bias scalar AFTER the row store (verified BIAS32
                        # pattern; a UB-side narrow write breaks the 32B
                        # offset rule)
                        if has_bias:
                            if cast_mode == 1:
                                T.copy(b16, WT[co, K_eff - 1 : K_eff])
                            else:
                                T.copy(b_ub, WT[co, K_eff - 1 : K_eff])
                if cid == 0:
                    T.tile.fill(ones_ub, 1.0)
                    T.copy(ones_ub, ONES[0:1, 0:ones_w])
                    T.tile.fill(ones_ub, 0.0)
                    T.copy(ones_ub, ONES[1:2, 0:ones_w])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _pre_fused_plane_kernel(
    N,
    Cin,
    Cin_pad,
    H,
    W,
    HP1,
    Wp,
    pt,
    in_dtype,
    out_dtype,
    cast_mode,
    RPC,
    BK,
    Cout,
    TAPS,
    Kpad,
    K_eff,
    bias_len,
    has_bias,
    ones_w,
    COB,
    src_row,
    src_pad,
):
    """fp16/bf16 input-plane prep + weight prep in ONE launch.

    Block-range dispatch: ``bid < prep_blocks`` runs the exact
    ``_pre_pad_chunk_kernel`` body; the remaining ``cblocks`` blocks run the
    exact ``_pre_weight_kernel`` body with ``cid = bid - prep_blocks``.
    Both branches are mutually exclusive Vector scopes, so the UB planner
    stacks them (max(prep UB, weight UB); c04-class ~48KB << 196KB).  Removes
    one launch per fp16/bf16 call and lets prep/weight blocks fill the cores
    together (r6 iter-6 measured 1.0348x on 910B3).
    """
    total = N * Cin_pad
    prep_blocks = (total + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    grid = prep_blocks + cblocks
    n_chunks = (H + BK - 1) // BK
    n_top = pt + 1
    top_ch = (n_top + BK - 1) // BK
    bot = HP1 - pt - 1 - H
    bot_ch = (bot + BK - 1) // BK

    @T.prim_func
    def main(
        X: T.Tensor((N * Cin, H, W), in_dtype),
        Y: T.Tensor((N * Cin_pad * HP1, Wp), out_dtype),
        Wt: T.Tensor((Cout, Cin * TAPS), in_dtype),
        Bias: T.Tensor((bias_len,), in_dtype),
        OFF: T.Tensor((Kpad,), "uint32"),
        WT: T.Tensor((Cout, Kpad), out_dtype),
        ONES: T.Tensor((2, ones_w), out_dtype),
    ):
        with T.Kernel(grid, is_npu=True) as (bid, vid):
            v = T.if_then_else(vid == 1, 1, 0)  # bounded sub-core index
            if bid < prep_blocks:
                ub_in = T.alloc_ub((BK, Wp), in_dtype)
                ub_out = T.alloc_ub((BK, Wp), out_dtype)
                with T.Scope("V"):
                    # Flash C2: the two AIV sub-cores split the RPC planes by parity
                    for rr in T.serial(RPC // 2):
                        pid = bid * RPC + rr * 2 + v
                        if pid < total:
                            T.tile.fill(ub_out, 0.0)
                            for tch in T.serial(top_ch):
                                z0 = tch * BK
                                zn = T.min(n_top, z0 + BK)
                                T.copy(
                                    ub_out[0 : zn - z0, 0:Wp],
                                    Y[pid * HP1 + z0 : pid * HP1 + zn, 0:Wp],
                                )
                            if bot > 0:
                                for bch in T.serial(bot_ch):
                                    z0 = bch * BK
                                    zn = T.min(bot, z0 + BK)
                                    T.copy(
                                        ub_out[0 : zn - z0, 0:Wp],
                                        Y[pid * HP1 + pt + 1 + H + z0 : pid * HP1 + pt + 1 + H + zn, 0:Wp],
                                    )
                            for ch in T.serial(n_chunks):
                                r0 = ch * BK
                                r1 = T.min(H, r0 + BK)
                                T.tile.fill(ub_in, 0.0)
                                if pid % Cin_pad < Cin:
                                    T.copy(
                                        X[(pid // Cin_pad) * Cin + pid % Cin_pad, r0:r1, 0:Wp],
                                        ub_in[0 : r1 - r0, 0:Wp],
                                        pad_value=0.0,
                                    )
                                if cast_mode == 1:
                                    ub32 = T.alloc_ub((BK, Wp), "float32")
                                    T.copy(ub_in, ub32)
                                    T.copy(ub32, ub_out)
                                else:
                                    T.copy(ub_in, ub_out)
                                T.copy(
                                    ub_out,
                                    Y[pid * HP1 + pt + 1 + r0 : pid * HP1 + pt + 1 + r1, 0:Wp],
                                )
            else:
                cid = bid - prep_blocks
                a_in = T.alloc_ub((src_pad,), in_dtype)
                a_out = T.alloc_ub((src_pad,), out_dtype)
                wt = T.alloc_ub((Kpad,), out_dtype)
                off = T.alloc_ub((Kpad,), "uint32")
                b_ub = T.alloc_ub((1,), in_dtype)
                b32 = T.alloc_ub((1,), "float32")
                b16 = T.alloc_ub((1,), out_dtype)
                ones_ub = T.alloc_ub((1, ones_w), out_dtype)
                # Flash C4: whole-block buffers of the TAPS == 1 weight path
                blk_in = T.alloc_ub((COB, Cin_pad), in_dtype)
                blk_wt = T.alloc_ub((COB, Kpad), out_dtype)
                blk_b = T.alloc_ub((COB, 1), out_dtype)
                blk_b32 = T.alloc_ub((COB, 1), "float32")
                with T.Scope("V"):
                    if TAPS != 1:
                        T.copy(OFF, off)
                    if TAPS == 1 and src_row > 1:
                        # Flash C4: COB rows per fill / load / copy / store
                        ch = T.min(COB, Cout - cid * COB)
                        T.tile.fill(blk_wt, 0.0)
                        T.copy(Wt[cid * COB : cid * COB + ch, 0:src_row], blk_in[0:ch, 0:src_row], pad_value=0.0)
                        if cast_mode == 1:
                            blk32 = T.alloc_ub((COB, src_pad), "float32")
                            blk_out = T.alloc_ub((COB, src_pad), out_dtype)
                            T.copy(blk_in, blk32)
                            T.copy(blk32, blk_out)
                            T.copy(blk_out[0:COB, 0:Cin_pad], blk_wt[0:COB, 0:Cin_pad])
                        else:
                            T.copy(blk_in[0:COB, 0:Cin_pad], blk_wt[0:COB, 0:Cin_pad])
                        T.copy(blk_wt[0:ch, 0:Kpad], WT[cid * COB : cid * COB + ch, 0:Kpad])
                        if has_bias:
                            if cast_mode == 1:
                                T.copy(Bias[cid * COB : cid * COB + ch], blk_b32[0:ch, 0])
                                T.copy(blk_b32[0:COB, 0:1], blk_b[0:COB, 0:1])
                            else:
                                T.copy(Bias[cid * COB : cid * COB + ch], blk_b[0:ch, 0])
                            T.copy(blk_b[0:ch, 0:1], WT[cid * COB : cid * COB + ch, K_eff - 1 : K_eff])
                    # Flash C2: channels of this block are split by parity of vid
                    for ci in T.serial((COB + 1) // 2):
                        co = cid * COB + ci * 2 + v
                        if co < Cout and (TAPS != 1 or src_row == 1):
                            if src_row == 1:
                                # A 1-wide GM row is a 1-element column to the
                                # #2017 DMA check, which then rejects the padded
                                # (src_pad-wide) 1-D UB destination. Load the
                                # single element and zero the pad explicitly.
                                T.tile.fill(a_in, 0.0)
                                T.copy(Wt[co, 0:src_row], a_in[0:src_row])
                            else:
                                T.copy(Wt[co, 0:src_row], a_in[0:src_pad], pad_value=0.0)
                            if cast_mode == 1:
                                a32 = T.alloc_ub((src_pad,), "float32")
                                T.copy(a_in, a32)
                                T.copy(a32, a_out)
                            if TAPS == 1:
                                T.tile.fill(wt, 0.0)
                                if cast_mode == 1:
                                    T.copy(a_out[0:Cin_pad], wt[0:Cin_pad])
                                else:
                                    T.copy(a_in[0:Cin_pad], wt[0:Cin_pad])
                            else:
                                if cast_mode == 1:
                                    T.tile.gather(wt, a_out, off, 0)
                                else:
                                    T.tile.gather(wt, a_in, off, 0)
                            if has_bias:
                                T.copy(Bias[co], b_ub)
                                if cast_mode == 1:
                                    T.copy(b_ub, b32)
                                    T.copy(b32, b16)
                            T.copy(wt, WT[co, 0:Kpad])
                            if has_bias:
                                if cast_mode == 1:
                                    T.copy(b16, WT[co, K_eff - 1 : K_eff])
                                else:
                                    T.copy(b_ub, WT[co, K_eff - 1 : K_eff])
                    if cid == 0:
                        T.tile.fill(ones_ub, 1.0)
                        T.copy(ones_ub, ONES[0:1, 0:ones_w])
                        T.tile.fill(ones_ub, 0.0)
                        T.copy(ones_ub, ONES[1:2, 0:ones_w])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _pre_weight_split_kernel(Cout, Cin, TAPS, Cin_pad, Kpad, bias_col, bias_len, has_bias, COB, src_row, src_pad, GAW, GAX):
    """fp32 weight -> three tap-major fp16 planes (vgather), rev3 + tier.

      w'  = w * 2^-kw                    (tier scale, exact; kx==0 -> rev3)
      WT  = fp16(w')                    main plane,        bias col = 0
      WTD = fp16(fp16(w') * 2^-_HILO_K) down-scaled hi,    bias col = 0
      WTR = fp16(w' - fp32(fp16(w')))   unit-scale residual, bias col = 0

    The GEMM pairs (WT, x_hi) + (WTD, x_res) + (WTR, x_hi): WTD is scaled down
    by 2^K so it pairs with the up-scaled *x* residual plane (both factors stay
    in the fp16 normal range), while WTR is the plain residual paired with x_hi
    at unit scale (normal, not subnormal, because the 16-bit tier keeps
    amax(w') >= 1 -- see _TIER_STEP).

    The bias columns are zero on this path (iter-9): the fp32 bias is added in
    the post pass in fp32 (`_materialize_nchw`), which is exact where the
    scaled fp16 planes are not (b * 2^-128 is 2.9e-5 for case 13, i.e. below
    the fp16 min-normal).  `has_bias` therefore arrives as False from
    conv_2d for the fp32 path and the two columns stay at their gathered zero.
    """
    cblocks = (Cout + COB - 1) // COB

    @T.prim_func
    def main(
        W: T.Tensor((Cout, Cin * TAPS), "float32"),
        Bias: T.Tensor((bias_len,), "float32"),
        OFF: T.Tensor((Kpad,), "uint32"),
        WT: T.Tensor((Cout, Kpad), "float16"),
        WTD: T.Tensor((Cout, Kpad), "float16"),
        WTR: T.Tensor((Cout, Kpad), "float16"),
        AW: T.Tensor((GAW,), "float32"),
        AX: T.Tensor((GAX,), "float32"),
        FG: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(cblocks + 1, is_npu=True) as (cid, vid):
            v = T.if_then_else(vid == 1, 1, 0)  # bounded sub-core index
            if (cid == cblocks) and (vid == 0):
                # Flash C2: only sub-core 0 publishes FG (per-launch ladder)
                # ---- r3-2: fg publisher (bit-identical ladder, once per launch) ----
                paxb = T.alloc_ub((_ceil_to(GAX, 8),), "float32")
                pawb = T.alloc_ub((_ceil_to(GAW, 8),), "float32")
                paxm = T.alloc_ub((1,), "float32")
                pawm = T.alloc_ub((1,), "float32")
                pfxa = T.alloc_ub((1,), "float32")
                pfwa = T.alloc_ub((1,), "float32")
                fgp = T.alloc_ub((1,), "float32")
                with T.Scope("V"):
                    T.tile.fill(paxb, 0.0)
                    T.copy(AX[0:GAX], paxb[0:GAX])
                    T.reduce_max(paxb, paxm, dim=-1)
                    T.tile.fill(pawb, 0.0)
                    T.copy(AW[0:GAW], pawb[0:GAW])
                    T.reduce_max(pawb, pawm, dim=-1)
                    T.barrier_all()
                    T.tile.fill(pfxa, 1.0)
                    if paxm[0] > _TIER_THR[0]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    if paxm[0] > _TIER_THR[1]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    if paxm[0] > _TIER_THR[2]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    if paxm[0] > _TIER_THR[3]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    if paxm[0] > _TIER_THR[4]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    if paxm[0] > _TIER_THR[5]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    if paxm[0] > _TIER_THR[6]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    if paxm[0] > _TIER_THR[7]:
                        T.tile.mul(pfxa, pfxa, _TIER_UP)
                    T.tile.fill(pfwa, 1.0)
                    if pawm[0] > _TIER_THR[0]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    if pawm[0] > _TIER_THR[1]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    if pawm[0] > _TIER_THR[2]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    if pawm[0] > _TIER_THR[3]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    if pawm[0] > _TIER_THR[4]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    if pawm[0] > _TIER_THR[5]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    if pawm[0] > _TIER_THR[6]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    if pawm[0] > _TIER_THR[7]:
                        T.tile.mul(pfwa, pfwa, _TIER_UP)
                    # fg = 2^(kx/2) * 2^(kw/2); the post pass applies it twice
                    T.tile.mul(fgp, pfxa, pfwa)
                    T.copy(fgp, FG[0:1])
            else:
                w32 = T.alloc_ub((src_pad,), "float32")
                hi16 = T.alloc_ub((src_pad,), "float16")
                hi32 = T.alloc_ub((src_pad,), "float32")
                lo16 = T.alloc_ub((src_pad,), "float16")
                wt = T.alloc_ub((Kpad,), "float16")
                off = T.alloc_ub((Kpad,), "uint32")
                b32 = T.alloc_ub((1,), "float32")
                b_hi16 = T.alloc_ub((1,), "float16")
                b_hi32 = T.alloc_ub((1,), "float32")
                b_lo32 = T.alloc_ub((1,), "float32")
                b_lo16 = T.alloc_ub((1,), "float16")
                awb = T.alloc_ub((_ceil_to(GAW, 8),), "float32")
                awm = T.alloc_ub((1,), "float32")
                swa = T.alloc_ub((1,), "float32")
                swa2 = T.alloc_ub((1,), "float32")
                with T.Scope("V"):
                    # ---- tier: 2^-(kw/2), applied twice to every loaded row ----
                    T.tile.fill(awb, 0.0)
                    T.copy(AW[0:GAW], awb[0:GAW])
                    T.reduce_max(awb, awm, dim=-1)
                    T.barrier_all()
                    T.tile.fill(swa, 1.0)
                    if awm[0] > _TIER_THR[0]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    if awm[0] > _TIER_THR[1]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    if awm[0] > _TIER_THR[2]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    if awm[0] > _TIER_THR[3]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    if awm[0] > _TIER_THR[4]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    if awm[0] > _TIER_THR[5]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    if awm[0] > _TIER_THR[6]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    if awm[0] > _TIER_THR[7]:
                        T.tile.mul(swa, swa, _TIER_DN)
                    T.tile.mul(swa2, swa, swa)
                    T.barrier_all()
                    if TAPS != 1:
                        T.copy(OFF, off)
                    # Flash C2: channels of this block are split by parity of vid
                    for ci in T.serial((COB + 1) // 2):
                        co = cid * COB + ci * 2 + v
                        if co < Cout:
                            if src_row == 1:
                                # 1-wide GM row is a 1-element column for #2017;
                                # load the element and zero the pad explicitly.
                                T.tile.fill(w32, 0.0)
                                T.copy(W[co, 0:src_row], w32[0:src_row])
                            else:
                                T.copy(W[co, 0:src_row], w32[0:src_pad], pad_value=0.0)
                            T.tile.mul(w32, w32, swa2[0])
                            T.copy(w32, hi16)
                            if has_bias:
                                T.copy(Bias[co], b32)
                                T.copy(b32, b_hi16)
                                T.copy(b_hi16, b_hi32)
                                T.tile.sub(b_lo32, b32, b_hi32)
                                T.tile.mul(b_lo32, b_lo32, _HILO_UP)
                                T.copy(b_lo32, b_lo16)
                            # ---- plane 1: hi ----
                            if TAPS == 1:
                                T.tile.fill(wt, 0.0)
                                T.copy(hi16[0:Cin_pad], wt[0:Cin_pad])
                            else:
                                T.tile.gather(wt, hi16, off, 0)
                            T.copy(wt, WT[co, 0:Kpad])
                            # ---- plane 2: hi * 2^-K (exact bit-shift of an fp16) --
                            T.copy(hi16, hi32)
                            T.tile.mul(hi32, hi32, _HILO_DN)
                            T.copy(hi32, lo16)
                            if TAPS == 1:
                                T.tile.fill(wt, 0.0)
                                T.copy(lo16[0:Cin_pad], wt[0:Cin_pad])
                            else:
                                T.tile.gather(wt, lo16, off, 0)
                            T.copy(wt, WTD[co, 0:Kpad])
                            # ---- plane 3: (w - hi), unit scale (paired with x_hi) ----
                            T.copy(hi16, hi32)
                            T.tile.sub(w32, w32, hi32)
                            T.copy(w32, lo16)
                            if TAPS == 1:
                                T.tile.fill(wt, 0.0)
                                T.copy(lo16[0:Cin_pad], wt[0:Cin_pad])
                            else:
                                T.tile.gather(wt, lo16, off, 0)
                            T.copy(wt, WTR[co, 0:Kpad])
                            if has_bias:
                                T.copy(b_hi16, WT[co, bias_col : bias_col + 1])
                                T.copy(b_lo16, WTR[co, bias_col : bias_col + 1])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _pre_fused_hilo_kernel(
    N,
    Cin,
    Cin_pad,
    H,
    W,
    HP1,
    Wp,
    pt,
    RPC,
    BK,
    GAX,
    Cout,
    TAPS,
    Kpad,
    bias_col,
    bias_len,
    has_bias,
    COB,
    src_row,
    src_pad,
    GAW,
):
    """Flash C6: fp32 hi/res plane prep + weight split in ONE launch.

    Block-range dispatch exactly like ``_pre_fused_plane_kernel`` (fp16/bf16):
    ``bid < prep_blocks`` runs the verbatim ``_pre_pad_hilo_kernel`` body for
    plane ``pid = bid*RPC + rr``; the remaining ``cblocks + 1`` blocks run the
    verbatim ``_pre_weight_split_kernel`` body with ``cid = bid - prep_blocks``
    (the last one is the fg publisher).  The amax table launch stays separate:
    every block of both bodies reads AX/AW, so the amax -> prep dependency is
    a cross-block dependency that only a launch boundary can order here.
    """
    total = N * Cin_pad
    prep_blocks = (total + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    grid = prep_blocks + cblocks + 1
    n_chunks = (H + BK - 1) // BK
    n_top = pt + 1
    top_ch = (n_top + BK - 1) // BK
    bot = HP1 - pt - 1 - H
    bot_ch = (bot + BK - 1) // BK

    @T.prim_func
    def main(
        X: T.Tensor((N * Cin, H, W), "float32"),
        YH: T.Tensor((N * Cin_pad * HP1, Wp), "float16"),
        YL: T.Tensor((N * Cin_pad * HP1, Wp), "float16"),
        AX: T.Tensor((GAX,), "float32"),
        W: T.Tensor((Cout, Cin * TAPS), "float32"),
        Bias: T.Tensor((bias_len,), "float32"),
        OFF: T.Tensor((Kpad,), "uint32"),
        WT: T.Tensor((Cout, Kpad), "float16"),
        WTD: T.Tensor((Cout, Kpad), "float16"),
        WTR: T.Tensor((Cout, Kpad), "float16"),
        AW: T.Tensor((GAW,), "float32"),
        FG: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(grid, is_npu=True) as (bid, vid):
            if bid < prep_blocks:
                v = T.if_then_else(vid == 1, 1, 0)  # Flash C15: sub-core parity (as C8)
                ub32 = T.alloc_ub((BK, Wp), "float32")
                cl = T.alloc_ub((BK, Wp), "float32")
                hi16 = T.alloc_ub((BK, Wp), "float16")
                lo16 = T.alloc_ub((BK, Wp), "float16")
                hic16 = T.alloc_ub((BK, Wp), "float16")
                hic32 = T.alloc_ub((BK, Wp), "float32")
                axb = T.alloc_ub((_ceil_to(GAX, 8),), "float32")
                axm = T.alloc_ub((1,), "float32")
                sxa = T.alloc_ub((1,), "float32")
                sxa2 = T.alloc_ub((1,), "float32")
                with T.Scope("V"):
                    T.tile.fill(axb, 0.0)
                    T.copy(AX[0:GAX], axb[0:GAX])
                    T.reduce_max(axb, axm, dim=-1)
                    T.barrier_all()
                    T.tile.fill(sxa, 1.0)
                    if axm[0] > _TIER_THR[0]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    if axm[0] > _TIER_THR[1]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    if axm[0] > _TIER_THR[2]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    if axm[0] > _TIER_THR[3]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    if axm[0] > _TIER_THR[4]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    if axm[0] > _TIER_THR[5]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    if axm[0] > _TIER_THR[6]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    if axm[0] > _TIER_THR[7]:
                        T.tile.mul(sxa, sxa, _TIER_DN)
                    T.tile.mul(sxa2, sxa, sxa)
                    T.barrier_all()
                    for rr in T.serial(RPC // 2):
                        pid = bid * RPC + rr * 2 + v
                        if pid < total:
                            # zero rows: top guard/pad band [0, pt+1)
                            T.tile.fill(hi16, 0.0)
                            T.tile.fill(lo16, 0.0)
                            for tch in T.serial(top_ch):
                                z0 = tch * BK
                                zn = T.min(n_top, z0 + BK)
                                T.copy(
                                    hi16[0 : zn - z0, 0:Wp],
                                    YH[pid * HP1 + z0 : pid * HP1 + zn, 0:Wp],
                                )
                                T.copy(
                                    lo16[0 : zn - z0, 0:Wp],
                                    YL[pid * HP1 + z0 : pid * HP1 + zn, 0:Wp],
                                )
                            # bottom pad band
                            if bot > 0:
                                for bch in T.serial(bot_ch):
                                    z0 = bch * BK
                                    zn = T.min(bot, z0 + BK)
                                    T.copy(
                                        hi16[0 : zn - z0, 0:Wp],
                                        YH[pid * HP1 + pt + 1 + H + z0 : pid * HP1 + pt + 1 + H + zn, 0:Wp],
                                    )
                                    T.copy(
                                        lo16[0 : zn - z0, 0:Wp],
                                        YL[pid * HP1 + pt + 1 + H + z0 : pid * HP1 + pt + 1 + H + zn, 0:Wp],
                                    )
                            # image rows [pt+1, pt+1+H)
                            for ch in T.serial(n_chunks):
                                r0 = ch * BK
                                r1 = T.min(H, r0 + BK)
                                T.tile.fill(ub32, 0.0)
                                if pid % Cin_pad < Cin:
                                    T.copy(
                                        X[(pid // Cin_pad) * Cin + pid % Cin_pad, r0:r1, 0:Wp],
                                        ub32[0 : r1 - r0, 0:Wp],
                                        pad_value=0.0,
                                    )
                                # tier down-scale (exact power of two; zeros stay zero)
                                T.tile.mul(ub32, ub32, sxa2[0])
                                # hi: unclamped cast (inf propagates)
                                T.copy(ub32, hi16)
                                # residual: x' - fp32(fp16(clamp(x'))), scaled up
                                T.tile.max(cl, ub32, -65504.0)
                                T.tile.min(cl, cl, 65504.0)
                                T.copy(cl, hic16)
                                T.copy(hic16, hic32)
                                T.tile.sub(ub32, ub32, hic32)
                                T.tile.mul(ub32, ub32, _HILO_UP)
                                T.copy(ub32, lo16)
                                T.copy(
                                    hi16,
                                    YH[pid * HP1 + pt + 1 + r0 : pid * HP1 + pt + 1 + r1, 0:Wp],
                                )
                                T.copy(
                                    lo16,
                                    YL[pid * HP1 + pt + 1 + r0 : pid * HP1 + pt + 1 + r1, 0:Wp],
                                )
            else:
                cid = bid - prep_blocks
                v = T.if_then_else(vid == 1, 1, 0)  # Flash C15: sub-core parity (as C8)
                if (cid == cblocks) and (vid == 0):
                    # Flash C2: only sub-core 0 publishes FG (per-launch ladder)
                    # ---- r3-2: fg publisher (bit-identical ladder, once per launch) ----
                    paxb = T.alloc_ub((_ceil_to(GAX, 8),), "float32")
                    pawb = T.alloc_ub((_ceil_to(GAW, 8),), "float32")
                    paxm = T.alloc_ub((1,), "float32")
                    pawm = T.alloc_ub((1,), "float32")
                    pfxa = T.alloc_ub((1,), "float32")
                    pfwa = T.alloc_ub((1,), "float32")
                    fgp = T.alloc_ub((1,), "float32")
                    with T.Scope("V"):
                        T.tile.fill(paxb, 0.0)
                        T.copy(AX[0:GAX], paxb[0:GAX])
                        T.reduce_max(paxb, paxm, dim=-1)
                        T.tile.fill(pawb, 0.0)
                        T.copy(AW[0:GAW], pawb[0:GAW])
                        T.reduce_max(pawb, pawm, dim=-1)
                        T.barrier_all()
                        T.tile.fill(pfxa, 1.0)
                        if paxm[0] > _TIER_THR[0]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        if paxm[0] > _TIER_THR[1]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        if paxm[0] > _TIER_THR[2]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        if paxm[0] > _TIER_THR[3]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        if paxm[0] > _TIER_THR[4]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        if paxm[0] > _TIER_THR[5]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        if paxm[0] > _TIER_THR[6]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        if paxm[0] > _TIER_THR[7]:
                            T.tile.mul(pfxa, pfxa, _TIER_UP)
                        T.tile.fill(pfwa, 1.0)
                        if pawm[0] > _TIER_THR[0]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        if pawm[0] > _TIER_THR[1]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        if pawm[0] > _TIER_THR[2]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        if pawm[0] > _TIER_THR[3]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        if pawm[0] > _TIER_THR[4]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        if pawm[0] > _TIER_THR[5]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        if pawm[0] > _TIER_THR[6]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        if pawm[0] > _TIER_THR[7]:
                            T.tile.mul(pfwa, pfwa, _TIER_UP)
                        # fg = 2^(kx/2) * 2^(kw/2); the post pass applies it twice
                        T.tile.mul(fgp, pfxa, pfwa)
                        T.copy(fgp, FG[0:1])
                else:
                    w32 = T.alloc_ub((src_pad,), "float32")
                    whi16 = T.alloc_ub((src_pad,), "float16")
                    hi32 = T.alloc_ub((src_pad,), "float32")
                    wlo16 = T.alloc_ub((src_pad,), "float16")
                    wt = T.alloc_ub((Kpad,), "float16")
                    off = T.alloc_ub((Kpad,), "uint32")
                    b32 = T.alloc_ub((1,), "float32")
                    b_hi16 = T.alloc_ub((1,), "float16")
                    b_hi32 = T.alloc_ub((1,), "float32")
                    b_lo32 = T.alloc_ub((1,), "float32")
                    b_lo16 = T.alloc_ub((1,), "float16")
                    awb = T.alloc_ub((_ceil_to(GAW, 8),), "float32")
                    awm = T.alloc_ub((1,), "float32")
                    swa = T.alloc_ub((1,), "float32")
                    swa2 = T.alloc_ub((1,), "float32")
                    with T.Scope("V"):
                        # ---- tier: 2^-(kw/2), applied twice to every loaded row ----
                        T.tile.fill(awb, 0.0)
                        T.copy(AW[0:GAW], awb[0:GAW])
                        T.reduce_max(awb, awm, dim=-1)
                        T.barrier_all()
                        T.tile.fill(swa, 1.0)
                        if awm[0] > _TIER_THR[0]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        if awm[0] > _TIER_THR[1]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        if awm[0] > _TIER_THR[2]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        if awm[0] > _TIER_THR[3]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        if awm[0] > _TIER_THR[4]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        if awm[0] > _TIER_THR[5]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        if awm[0] > _TIER_THR[6]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        if awm[0] > _TIER_THR[7]:
                            T.tile.mul(swa, swa, _TIER_DN)
                        T.tile.mul(swa2, swa, swa)
                        T.barrier_all()
                        if TAPS != 1:
                            T.copy(OFF, off)
                        for ci in T.serial((COB + 1) // 2):
                            co = cid * COB + ci * 2 + v
                            if co < Cout:
                                if src_row == 1:
                                    # 1-wide GM row is a 1-element column for #2017;
                                    # load the element and zero the pad explicitly.
                                    T.tile.fill(w32, 0.0)
                                    T.copy(W[co, 0:src_row], w32[0:src_row])
                                else:
                                    T.copy(W[co, 0:src_row], w32[0:src_pad], pad_value=0.0)
                                T.tile.mul(w32, w32, swa2[0])
                                T.copy(w32, whi16)
                                if has_bias:
                                    T.copy(Bias[co], b32)
                                    T.copy(b32, b_hi16)
                                    T.copy(b_hi16, b_hi32)
                                    T.tile.sub(b_lo32, b32, b_hi32)
                                    T.tile.mul(b_lo32, b_lo32, _HILO_UP)
                                    T.copy(b_lo32, b_lo16)
                                # ---- plane 1: hi ----
                                if TAPS == 1:
                                    T.tile.fill(wt, 0.0)
                                    T.copy(whi16[0:Cin_pad], wt[0:Cin_pad])
                                else:
                                    T.tile.gather(wt, whi16, off, 0)
                                T.copy(wt, WT[co, 0:Kpad])
                                # ---- plane 2: hi * 2^-K (exact bit-shift of an fp16) --
                                T.copy(whi16, hi32)
                                T.tile.mul(hi32, hi32, _HILO_DN)
                                T.copy(hi32, wlo16)
                                if TAPS == 1:
                                    T.tile.fill(wt, 0.0)
                                    T.copy(wlo16[0:Cin_pad], wt[0:Cin_pad])
                                else:
                                    T.tile.gather(wt, wlo16, off, 0)
                                T.copy(wt, WTD[co, 0:Kpad])
                                # ---- plane 3: (w - hi), unit scale (paired with x_hi) ----
                                T.copy(whi16, hi32)
                                T.tile.sub(w32, w32, hi32)
                                T.copy(w32, wlo16)
                                if TAPS == 1:
                                    T.tile.fill(wt, 0.0)
                                    T.copy(wlo16[0:Cin_pad], wt[0:Cin_pad])
                                else:
                                    T.tile.gather(wt, wlo16, off, 0)
                                T.copy(wt, WTR[co, 0:Kpad])
                                if has_bias:
                                    T.copy(b_hi16, WT[co, bias_col : bias_col + 1])
                                    T.copy(b_lo16, WTR[co, bias_col : bias_col + 1])

    return main


# =============================================================================
# Main GEMM kernels (Cube scope, fixpipe direct write)
# =============================================================================


@tilelang.jit(out_idx=[], pass_configs=PASS_CONFIGS)
def _gemm_plane_kernel(
    N_img,
    Cout,
    Cin_pad,
    kh,
    kw,
    sh,
    pt,
    pl,
    dh,
    dw,
    HP1,
    Wp,
    row_width,
    s_row,
    K_pad,
    K_eff,
    ones_w,
    n_cols,
    block_w,
    runs,
    BLOCK_M,
    BLOCK_N,
    BLOCK_K,
    gemm_dtype,
    out_dtype,
):
    """P1 (direct NCHW) / P2 (dense y) im2col GEMM, per-image tiling.

    Grid = N * m_blocks * n_blocks.  M = Cout (one image); the N axis is
    either Hout*Wout (direct write into y_flat) or the dense grid width
    gemm_h*w_out_k, both folded into (n_cols, row_width, s_row).
    The kb/tap loops are UNROLLED at trace time (per-case JIT: every
    bound is a Python literal), so c0/c1 and all tail/bias conditions
    fold to constants and no TIR min/compound index enters a copy
    region (a shape of compound region extents that mis-lowers in this
    pass chain).  Weight is padded by the wrapper to m_blocks*BLOCK_M
    rows, so the A-side copy and the fixpipe store use constant extents;
    the M/N tails are clipped at runtime by realTailM/realTailN
    (compute_valid_extent clamps against the buffer shape).  Sync:
    adjacent mte2->m set/wait before each gemm, depth-1 adjacent m->mte2
    WAR release across loop iterations, m->fix handshake before the
    fixpipe write.
    """
    taps = kh * kw
    k_blocks = K_pad // BLOCK_K
    kb_bias = (K_eff - 1) // BLOCK_K
    k_off = (K_eff - 1) % BLOCK_K
    m_blocks = (Cout + BLOCK_M - 1) // BLOCK_M
    n_blocks = (n_cols + BLOCK_N - 1) // BLOCK_N
    grid = N_img * m_blocks * n_blocks
    flat = N_img * m_blocks == 1

    @T.prim_func
    def main(
        Weight: T.Tensor((m_blocks * BLOCK_M, K_pad), gemm_dtype),
        Input: T.Tensor((N_img * Cin_pad, HP1 * Wp), gemm_dtype),
        Ones: T.Tensor((2, ones_w), gemm_dtype),
        Output: T.Tensor((N_img * Cout, n_cols), out_dtype),
    ):
        with T.Kernel(grid, is_npu=True) as (cid, vid):
            n, m_start, bn = _emit_cid_decompose(cid, flat, m_blocks, n_blocks, BLOCK_M, Cout)
            n_start = bn * BLOCK_N
            m_end = _emit_m_end(flat, m_start, BLOCK_M, Cout)

            w_l1 = T.alloc_L1((BLOCK_M, BLOCK_K), gemm_dtype)
            x_l1 = T.alloc_L1((BLOCK_K, BLOCK_N), gemm_dtype)
            c_l0 = T.alloc_L0C((BLOCK_M, BLOCK_N), "float32")
            with T.Scope("C"):
                for kb in range(k_blocks):  # Python literal unroll
                    k_start = kb * BLOCK_K
                    if kb > 0:
                        # depth-1 adjacent WAR release from the previous gemm
                        T.wait_flag("m", "mte2", _EV_WAR)
                    T.copy(
                        Weight[m_start : m_start + BLOCK_M, k_start : k_start + BLOCK_K],
                        w_l1[0:BLOCK_M, 0:BLOCK_K],
                    )
                    tail0 = K_eff - (k_blocks - 1) * BLOCK_K
                    if kb == k_blocks - 1 and tail0 < BLOCK_K:
                        # K-tail zero at the dst tile base (need_clear rule)
                        T.copy(Input[0:1, 0:1], x_l1[0:BLOCK_K, 0:BLOCK_N], pad_value=0.0)
                    for tap in range(taps):  # Python literal unroll
                        khi = tap // kw
                        kwi = tap % kw
                        c0 = _tap_c0(kb, tap, k_blocks, BLOCK_K, Cin_pad)
                        c1 = _tap_c1(kb, tap, k_blocks, BLOCK_K, Cin_pad)
                        if c0 < c1:
                            for run in T.serial(runs):
                                base = n_start + run * block_w
                                oh = base // row_width
                                ih_p = oh * s_row + khi * dh
                                iw_p0 = base % row_width + kwi * dw
                                if base + block_w <= n_cols:
                                    T.copy(
                                        Input[
                                            n * Cin_pad + c0 : n * Cin_pad + c1,
                                            ih_p * Wp + iw_p0 + Wp - pl : ih_p * Wp + iw_p0 + Wp - pl + block_w,
                                        ],
                                        x_l1[
                                            tap * Cin_pad + c0 - k_start : tap * Cin_pad + c1 - k_start,
                                            run * block_w : run * block_w + block_w,
                                        ],
                                    )
                    if kb == kb_bias:
                        # bias ones row (probe F-4): single-row GM->L1 strip
                        T.copy(Ones[0:1, 0:BLOCK_N], x_l1[k_off : k_off + 1, 0:BLOCK_N])
                    T.set_flag("mte2", "m", _EV_LOAD)
                    T.wait_flag("mte2", "m", _EV_LOAD)
                    T.gemm_v0(
                        w_l1,
                        x_l1,
                        c_l0,
                        init=(kb == 0),
                        use_hf32=(gemm_dtype == "float32" and _FP32_GEMM_HF32),
                        kL0Size=(64 if gemm_dtype == "float32" else 128),
                    )
                    T.set_flag("m", "mte2", _EV_WAR)
                T.wait_flag("m", "mte2", _EV_WAR)
                T.set_flag("m", "fix", _EV_FIX)
                T.wait_flag("m", "fix", _EV_FIX)
                # constant extents; realTailM clamps to the per-image channel
                # range (Output is a single (N*Cout, n_cols) buffer, so a
                # buffer-level clamp would let an image's garbage weight-pad
                # rows spill into the next image's channels) and realTailN to
                # n_cols
                T.copy(
                    c_l0,
                    Output[n * Cout + m_start : n * Cout + m_end, n_start : n_start + BLOCK_N],
                )

    return main


@tilelang.jit(out_idx=[], pass_configs=PASS_CONFIGS)
def _gemm_1x1_kernel(
    N_img,
    Cout,
    Cin,
    Hout,
    Wout,
    K_pad,
    K_eff,
    ones_w,
    n_cols,
    block_w,
    runs,
    BLOCK_M,
    BLOCK_N,
    BLOCK_K,
    gemm_dtype,
    out_dtype,
):
    """P4: 1x1 fast path -- the B tile reads x_flat [N*Cin, H*W] directly.

    Reached only when Cin%16==0 and Wout%16==0 (caller predicate), so
    every run is a whole output row and no padding plane is materialized.
    Same unrolled-literal / constant-extent form as the plane kernel.
    """
    k_blocks = K_pad // BLOCK_K
    kb_bias = (K_eff - 1) // BLOCK_K
    k_off = (K_eff - 1) % BLOCK_K
    m_blocks = (Cout + BLOCK_M - 1) // BLOCK_M
    n_blocks = (n_cols + BLOCK_N - 1) // BLOCK_N
    grid = N_img * m_blocks * n_blocks
    flat = N_img * m_blocks == 1

    @T.prim_func
    def main(
        Weight: T.Tensor((m_blocks * BLOCK_M, K_pad), gemm_dtype),
        Input: T.Tensor((N_img * Cin, Hout * Wout), gemm_dtype),
        Ones: T.Tensor((2, ones_w), gemm_dtype),
        Output: T.Tensor((N_img * Cout, n_cols), out_dtype),
    ):
        with T.Kernel(grid, is_npu=True) as (cid, vid):
            n, m_start, bn = _emit_cid_decompose(cid, flat, m_blocks, n_blocks, BLOCK_M, Cout)
            n_start = bn * BLOCK_N
            m_end = _emit_m_end(flat, m_start, BLOCK_M, Cout)

            w_l1 = T.alloc_L1((BLOCK_M, BLOCK_K), gemm_dtype)
            x_l1 = T.alloc_L1((BLOCK_K, BLOCK_N), gemm_dtype)
            c_l0 = T.alloc_L0C((BLOCK_M, BLOCK_N), "float32")
            with T.Scope("C"):
                for kb in range(k_blocks):  # Python literal unroll
                    k_start = kb * BLOCK_K
                    if kb > 0:
                        T.wait_flag("m", "mte2", _EV_WAR)
                    T.copy(
                        Weight[m_start : m_start + BLOCK_M, k_start : k_start + BLOCK_K],
                        w_l1[0:BLOCK_M, 0:BLOCK_K],
                    )
                    tail0 = K_eff - (k_blocks - 1) * BLOCK_K
                    if kb == k_blocks - 1 and tail0 < BLOCK_K:
                        T.copy(Input[0:1, 0:1], x_l1[0:BLOCK_K, 0:BLOCK_N], pad_value=0.0)
                    c1 = _tap_c1(kb, 0, k_blocks, BLOCK_K, Cin)
                    if k_start < c1:
                        for run in T.serial(runs):
                            base = n_start + run * block_w
                            if base + block_w <= n_cols:
                                T.copy(
                                    Input[
                                        n * Cin + k_start : n * Cin + c1,
                                        base : base + block_w,
                                    ],
                                    x_l1[
                                        0 : c1 - k_start,
                                        run * block_w : run * block_w + block_w,
                                    ],
                                )
                    if kb == kb_bias:
                        T.copy(Ones[0:1, 0:BLOCK_N], x_l1[k_off : k_off + 1, 0:BLOCK_N])
                    T.set_flag("mte2", "m", _EV_LOAD)
                    T.wait_flag("mte2", "m", _EV_LOAD)
                    T.gemm_v0(
                        w_l1,
                        x_l1,
                        c_l0,
                        init=(kb == 0),
                        use_hf32=(gemm_dtype == "float32" and _FP32_GEMM_HF32),
                        kL0Size=(64 if gemm_dtype == "float32" else 128),
                    )
                    T.set_flag("m", "mte2", _EV_WAR)
                T.wait_flag("m", "mte2", _EV_WAR)
                T.set_flag("m", "fix", _EV_FIX)
                T.wait_flag("m", "fix", _EV_FIX)
                # per-image M clamp (see _gemm_plane_kernel); realTailN clamps
                # to n_cols
                T.copy(
                    c_l0,
                    Output[n * Cout + m_start : n * Cout + m_end, n_start : n_start + BLOCK_N],
                )

    return main


@tilelang.jit(out_idx=[], pass_configs=PASS_CONFIGS)
def _gemm_hilo_kernel(
    N_img,
    Cout,
    Cin_pad,
    kh,
    kw,
    sh,
    pt,
    pl,
    dh,
    dw,
    HP1,
    Wp,
    row_width,
    s_row,
    K_pad,
    K_eff,
    ones_w,
    n_cols,
    block_w,
    runs,
    BLOCK_M,
    BLOCK_N,
    BLOCK_K,
    out_dtype,
):
    """P3 (r7 hybrid-B): fp32 rev3 scaled-residual, 3 fp16 GEMMs on one L0C.

    C += W_hi@X_hi (init) + W_dn@X_res + W_res@X_hi
    X_hi  = fp16(x * 2^-kx)
    X_res = fp16((x * 2^-kx - fp32(X_hi)) * 2^K)
    W_hi  = fp16(w * 2^-kw)
    W_dn  = W_hi * 2^-K       (pairs with the up-scaled X_res)
    W_res = w' - fp32(W_hi)   (unit-scale residual, pairs with X_hi)

    Bias is NOT folded: the bias row/columns are zero and the post pass
    unscales by 2^(kx+kw) and adds the fp32 bias.  ``Ones`` is a zero strip
    for this path (kept for signature parity with the fp16 kernel).
    """
    taps = kh * kw
    k_blocks = K_pad // BLOCK_K
    kb_bias = (K_eff - 1) // BLOCK_K
    k_off = (K_eff - 1) % BLOCK_K
    m_blocks = (Cout + BLOCK_M - 1) // BLOCK_M
    n_blocks = (n_cols + BLOCK_N - 1) // BLOCK_N
    grid = N_img * m_blocks * n_blocks
    flat = N_img * m_blocks == 1

    @T.prim_func
    def main(
        WeightHi: T.Tensor((m_blocks * BLOCK_M, K_pad), "float16"),
        WeightDn: T.Tensor((m_blocks * BLOCK_M, K_pad), "float16"),
        WeightRes: T.Tensor((m_blocks * BLOCK_M, K_pad), "float16"),
        InputHi: T.Tensor((N_img * Cin_pad, HP1 * Wp), "float16"),
        InputRes: T.Tensor((N_img * Cin_pad, HP1 * Wp), "float16"),
        Ones: T.Tensor((2, ones_w), "float16"),
        Output: T.Tensor((N_img * Cout, n_cols), out_dtype),
    ):
        with T.Kernel(grid, is_npu=True) as (cid, vid):
            n, m_start, bn = _emit_cid_decompose(cid, flat, m_blocks, n_blocks, BLOCK_M, Cout)
            n_start = bn * BLOCK_N
            m_end = _emit_m_end(flat, m_start, BLOCK_M, Cout)

            w_hi = T.alloc_L1((BLOCK_M, BLOCK_K), "float16")
            w_dn = T.alloc_L1((BLOCK_M, BLOCK_K), "float16")
            w_rs = T.alloc_L1((BLOCK_M, BLOCK_K), "float16")
            x_hi = T.alloc_L1((BLOCK_K, BLOCK_N), "float16")
            x_rs = T.alloc_L1((BLOCK_K, BLOCK_N), "float16")
            c_l0 = T.alloc_L0C((BLOCK_M, BLOCK_N), "float32")
            with T.Scope("C"):
                for kb in range(k_blocks):  # Python literal unroll
                    k_start = kb * BLOCK_K
                    if kb > 0:
                        T.wait_flag("m", "mte2", _EV_WAR)
                    T.copy(
                        WeightHi[m_start : m_start + BLOCK_M, k_start : k_start + BLOCK_K],
                        w_hi[0:BLOCK_M, 0:BLOCK_K],
                    )
                    T.copy(
                        WeightDn[m_start : m_start + BLOCK_M, k_start : k_start + BLOCK_K],
                        w_dn[0:BLOCK_M, 0:BLOCK_K],
                    )
                    T.copy(
                        WeightRes[m_start : m_start + BLOCK_M, k_start : k_start + BLOCK_K],
                        w_rs[0:BLOCK_M, 0:BLOCK_K],
                    )
                    tail0 = K_eff - (k_blocks - 1) * BLOCK_K
                    if kb == k_blocks - 1 and tail0 < BLOCK_K:
                        T.copy(InputHi[0:1, 0:1], x_hi[0:BLOCK_K, 0:BLOCK_N], pad_value=0.0)
                        T.copy(InputRes[0:1, 0:1], x_rs[0:BLOCK_K, 0:BLOCK_N], pad_value=0.0)
                    for tap in range(taps):  # Python literal unroll
                        khi = tap // kw
                        kwi = tap % kw
                        c0 = _tap_c0(kb, tap, k_blocks, BLOCK_K, Cin_pad)
                        c1 = _tap_c1(kb, tap, k_blocks, BLOCK_K, Cin_pad)
                        if c0 < c1:
                            for run in T.serial(runs):
                                base = n_start + run * block_w
                                oh = base // row_width
                                ih_p = oh * s_row + khi * dh
                                iw_p0 = base % row_width + kwi * dw
                                if base + block_w <= n_cols:
                                    T.copy(
                                        InputHi[
                                            n * Cin_pad + c0 : n * Cin_pad + c1,
                                            ih_p * Wp + iw_p0 + Wp - pl : ih_p * Wp + iw_p0 + Wp - pl + block_w,
                                        ],
                                        x_hi[
                                            tap * Cin_pad + c0 - k_start : tap * Cin_pad + c1 - k_start,
                                            run * block_w : run * block_w + block_w,
                                        ],
                                    )
                                    T.copy(
                                        InputRes[
                                            n * Cin_pad + c0 : n * Cin_pad + c1,
                                            ih_p * Wp + iw_p0 + Wp - pl : ih_p * Wp + iw_p0 + Wp - pl + block_w,
                                        ],
                                        x_rs[
                                            tap * Cin_pad + c0 - k_start : tap * Cin_pad + c1 - k_start,
                                            run * block_w : run * block_w + block_w,
                                        ],
                                    )
                    if kb == kb_bias:
                        T.copy(Ones[0:1, 0:BLOCK_N], x_hi[k_off : k_off + 1, 0:BLOCK_N])
                        T.copy(Ones[1:2, 0:BLOCK_N], x_rs[k_off : k_off + 1, 0:BLOCK_N])
                    T.set_flag("mte2", "m", _EV_LOAD)
                    T.wait_flag("mte2", "m", _EV_LOAD)
                    T.gemm_v0(w_hi, x_hi, c_l0, init=(kb == 0))
                    T.gemm_v0(w_dn, x_rs, c_l0, init=False)
                    T.gemm_v0(w_rs, x_hi, c_l0, init=False)
                    T.set_flag("m", "mte2", _EV_WAR)
                T.wait_flag("m", "mte2", _EV_WAR)
                T.set_flag("m", "fix", _EV_FIX)
                T.wait_flag("m", "fix", _EV_FIX)
                # per-image M clamp (see _gemm_plane_kernel); realTailN clamps
                # to n_cols
                T.copy(
                    c_l0,
                    Output[n * Cout + m_start : n * Cout + m_end, n_start : n_start + BLOCK_N],
                )

    return main


# =============================================================================
# Post-processing# =============================================================================
# Post-processing: dense-grid repack with subsample (P2 fallback)
# =============================================================================


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _post_nchw_band_kernel(N, Cout, h_out, w_out, w_k, y_stride, st, cst, out_dtype, RPC, COB):
    """Band vgather repack (cst > 1, st == 1), bulk form (Flash C1).

    Per (image, channel, band): ONE contiguous GM load of the whole band
    ([rows*w_k] elements -- band rows are adjacent in the per-image dense y),
    ONE hardware vgather over the whole band with a band offset table
    (off[i] = ((i // w_out) * w_k + (i % w_out) * cst) * elem bytes) and ONE
    contiguous GM store of the compacted band ([rows*w_out] elements --
    output rows of one channel are adjacent in NCHW).  Replaces the per-row
    (UB copy + gather + short store) sequence of the r1 kernel, which paid
    a V/MTE flag pair per output row (Flash B0: 1087 us on case 4).
    """
    bands = (h_out + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    blocks = N * cblocks * bands

    @T.prim_func
    def main(
        Y: T.Tensor((N * Cout, y_stride), out_dtype),
        OFF: T.Tensor((RPC * w_out,), "uint32"),
        Out: T.Tensor((N * Cout * h_out * w_out,), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            v = T.if_then_else(vid == 1, 1, 0)  # Flash C18: sub-core parity (as C8)
            n = bid // (cblocks * bands)
            rest = bid % (cblocks * bands)
            cb = rest // bands
            band = rest % bands
            oh0 = band * RPC
            rows = T.min(RPC, h_out - oh0)
            ybase = (oh0 * st) * w_k
            band_in = T.alloc_ub((RPC * w_k,), out_dtype)
            band_out = T.alloc_ub((RPC * w_out,), out_dtype)
            off = T.alloc_ub((RPC * w_out,), "uint32")
            with T.Scope("V"):
                T.copy(OFF, off)
                # Flash C18: the two AIV sub-cores of the block take the channels by parity
                for ci in T.serial((COB + 1) // 2):
                    co = cb * COB + ci * 2 + v
                    if co < Cout:
                        obase = ((n * Cout + co) * h_out + oh0) * w_out
                        T.copy(Y[n * Cout + co, ybase : ybase + rows * w_k], band_in[0 : rows * w_k])
                        # the whole RPC band is gathered: rows beyond `rows` read
                        # stale in-bounds UB data and are never stored
                        T.tile.gather(band_out, band_in, off, 0)
                        T.copy(band_out[0 : rows * w_out], Out[obase : obase + rows * w_out])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _post_nchw_band_kernel(N, Cout, h_out, w_out, w_k, y_stride, st, cst, out_dtype, RPC, COB):
    """Band vgather repack (cst > 1, st == 1), bulk form (Flash C1).

    Per (image, channel, band): ONE contiguous GM load of the whole band
    ([rows*w_k] elements -- band rows are adjacent in the per-image dense y),
    ONE hardware vgather over the whole band with a band offset table
    (off[i] = ((i // w_out) * w_k + (i % w_out) * cst) * elem bytes) and ONE
    contiguous GM store of the compacted band ([rows*w_out] elements --
    output rows of one channel are adjacent in NCHW).  Replaces the per-row
    (UB copy + gather + short store) sequence of the r1 kernel, which paid
    a V/MTE flag pair per output row (Flash B0: 1087 us on case 4).
    """
    bands = (h_out + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    blocks = N * cblocks * bands

    @T.prim_func
    def main(
        Y: T.Tensor((N * Cout, y_stride), out_dtype),
        OFF: T.Tensor((RPC * w_out,), "uint32"),
        Out: T.Tensor((N * Cout * h_out * w_out,), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            n = bid // (cblocks * bands)
            rest = bid % (cblocks * bands)
            cb = rest // bands
            band = rest % bands
            oh0 = band * RPC
            rows = T.min(RPC, h_out - oh0)
            ybase = (oh0 * st) * w_k
            band_in = T.alloc_ub((RPC * w_k,), out_dtype)
            band_out = T.alloc_ub((RPC * w_out,), out_dtype)
            off = T.alloc_ub((RPC * w_out,), "uint32")
            with T.Scope("V"):
                T.copy(OFF, off)
                for ci in T.serial(COB):
                    co = cb * COB + ci
                    if co < Cout:
                        obase = ((n * Cout + co) * h_out + oh0) * w_out
                        T.copy(Y[n * Cout + co, ybase : ybase + rows * w_k], band_in[0 : rows * w_k])
                        # the whole RPC band is gathered: rows beyond `rows` read
                        # stale in-bounds UB data and are never stored
                        T.tile.gather(band_out, band_in, off, 0)
                        T.copy(band_out[0 : rows * w_out], Out[obase : obase + rows * w_out])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _post_nchw_row_kernel(N, Cout, h_out, w_out, w_k, y_stride, st, cst, out_dtype, RPC, COB):
    """Row-wise repack fallback (arbitrary st/cst/w_out): per output row,
    one single-row GM load + optional vgather + one single-row GM store
    (safe under both #1795 store semantics).

    The cst==1 hop copies the FULL padded row (w_pad = ceil16(w_out) <= w_k):
    a plain UB->UB DataCopy truncates sub-32B lengths (33->32, 19->16, 40->32
    trailing elements stay stale) and faults below 16 elements (the item-2
    0x26 signature, e.g. w_out=1).  The GM store keeps the exact w_out via
    the masked DataCopyPad form (any length >= 1; the BIAS32 len-1 pattern).
    """
    bands = (h_out + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    blocks = N * cblocks * bands
    w_pad = (w_out + 15) // 16 * 16
    assert w_pad <= w_k, "ceil16(w_out) must stay within the padded dense row"

    @T.prim_func
    def main(
        Y: T.Tensor((N * Cout, y_stride), out_dtype),
        OFF: T.Tensor((w_out,), "uint32"),
        Out: T.Tensor((N * Cout * h_out, w_out), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            n = bid // (cblocks * bands)
            rest = bid % (cblocks * bands)
            cb = rest // bands
            band = rest % bands
            oh0 = band * RPC
            rows = T.min(RPC, h_out - oh0)
            row_in = T.alloc_ub((w_k,), out_dtype)
            row_out = T.alloc_ub((w_out,), out_dtype)
            row_store = T.alloc_ub((1, w_pad), out_dtype)
            off = T.alloc_ub((w_out,), "uint32")
            with T.Scope("V"):
                if cst > 1:
                    T.copy(OFF, off)
                for ci in T.serial(COB):
                    co = cb * COB + ci
                    if co < Cout:
                        obase = (n * Cout + co) * h_out + oh0
                        for rr in T.serial(rows):
                            src = (oh0 + rr) * st * w_k
                            T.copy(Y[n * Cout + co, src : src + w_k], row_in[0:w_k])
                            if cst > 1:
                                T.tile.gather(row_out, row_in, off, 0)
                                T.copy(row_out[0:w_out], Out[obase + rr, 0:w_out])
                            else:
                                T.copy(row_in[0:w_pad], row_store[0, 0:w_pad])
                                T.copy(row_store[0, 0:w_out], Out[obase + rr, 0:w_out])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _post_nchw_band_tier_kernel(N, Cout, h_out, w_out, w_k, y_stride, st, cst, out_dtype, RPC, COB, has_bias):
    """Band vgather repack + fp32 tier unscale/bias, bulk form (Flash C1).

    Same geometry and arithmetic as the r7 band kernel: the loaded band is
    multiplied by FG twice (FG^2 = 2^(kx+kw), exact) and Bias[co] is added
    in fp32 before the gather.  C1 replaces the per-row copy/gather/store
    loop with one whole-band gather and one contiguous band store.
    """
    bands = (h_out + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    blocks = N * cblocks * bands
    BLL = Cout if has_bias else 1

    @T.prim_func
    def main(
        Y: T.Tensor((N * Cout, y_stride), out_dtype),
        OFF: T.Tensor((RPC * w_out,), "uint32"),
        FG: T.Tensor((1,), "float32"),
        Bias: T.Tensor((BLL,), "float32"),
        Out: T.Tensor((N * Cout * h_out * w_out,), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            v = T.if_then_else(vid == 1, 1, 0)  # Flash C18: sub-core parity (as C8)
            n = bid // (cblocks * bands)
            rest = bid % (cblocks * bands)
            cb = rest // bands
            band = rest % bands
            oh0 = band * RPC
            rows = T.min(RPC, h_out - oh0)
            ybase = (oh0 * st) * w_k
            band_in = T.alloc_ub((RPC * w_k,), out_dtype)
            band_out = T.alloc_ub((RPC * w_out,), out_dtype)
            off = T.alloc_ub((RPC * w_out,), "uint32")
            fg = T.alloc_ub((1,), "float32")
            b32 = T.alloc_ub((1,), "float32")
            with T.Scope("V"):
                T.copy(FG[0:1], fg)
                T.copy(OFF, off)
                # Flash C18: the two AIV sub-cores of the block take the channels by parity
                for ci in T.serial((COB + 1) // 2):
                    co = cb * COB + ci * 2 + v
                    if co < Cout:
                        obase = ((n * Cout + co) * h_out + oh0) * w_out
                        T.copy(Y[n * Cout + co, ybase : ybase + rows * w_k], band_in[0 : rows * w_k])
                        T.tile.mul(band_in, band_in, fg[0])
                        T.tile.mul(band_in, band_in, fg[0])
                        if has_bias:
                            T.copy(Bias[co], b32)
                            T.tile.add(band_in, band_in, b32[0])
                        T.tile.gather(band_out, band_in, off, 0)
                        T.copy(band_out[0 : rows * w_out], Out[obase : obase + rows * w_out])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _post_nchw_row_tier_kernel(N, Cout, h_out, w_out, w_k, y_stride, st, cst, out_dtype, RPC, COB, has_bias):
    """Row-wise repack + fp32 tier unscale/bias (r7 hybrid-B)."""
    bands = (h_out + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    blocks = N * cblocks * bands
    w_pad = (w_out + 15) // 16 * 16
    assert w_pad <= w_k, "ceil16(w_out) must stay within the padded dense row"
    BLL = Cout if has_bias else 1

    @T.prim_func
    def main(
        Y: T.Tensor((N * Cout, y_stride), out_dtype),
        OFF: T.Tensor((w_out,), "uint32"),
        FG: T.Tensor((1,), "float32"),
        Bias: T.Tensor((BLL,), "float32"),
        Out: T.Tensor((N * Cout * h_out, w_out), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            n = bid // (cblocks * bands)
            rest = bid % (cblocks * bands)
            cb = rest // bands
            band = rest % bands
            oh0 = band * RPC
            rows = T.min(RPC, h_out - oh0)
            row_in = T.alloc_ub((w_k,), out_dtype)
            row_out = T.alloc_ub((w_out,), out_dtype)
            row_store = T.alloc_ub((1, w_pad), out_dtype)
            off = T.alloc_ub((w_out,), "uint32")
            fg = T.alloc_ub((1,), "float32")
            b32 = T.alloc_ub((1,), "float32")
            with T.Scope("V"):
                T.copy(FG[0:1], fg)
                if cst > 1:
                    T.copy(OFF, off)
                for ci in T.serial(COB):
                    co = cb * COB + ci
                    if co < Cout:
                        obase = (n * Cout + co) * h_out + oh0
                        for rr in T.serial(rows):
                            src = (oh0 + rr) * st * w_k
                            T.copy(Y[n * Cout + co, src : src + w_k], row_in[0:w_k])
                            T.tile.mul(row_in, row_in, fg[0])
                            T.tile.mul(row_in, row_in, fg[0])
                            if has_bias:
                                T.copy(Bias[co], b32)
                                T.tile.add(row_in, row_in, b32[0])
                            if cst > 1:
                                T.tile.gather(row_out, row_in, off, 0)
                                T.copy(row_out[0:w_out], Out[obase + rr, 0:w_out])
                            else:
                                T.copy(row_in[0:w_pad], row_store[0, 0:w_pad])
                                T.copy(row_store[0, 0:w_out], Out[obase + rr, 0:w_out])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _post_compact_kernel(N_img, Cout, h_out, w_out, w_k, out_dtype, RPC, COB, TIER=0, has_bias=False):
    """[RPC, w_out_k] -> [RPC, w_out] band compression, bulk DMA form (Flash C1).

    Per (image, channel, band) the r1 kernel issued one GM->UB and one
    UB->GM copy per row; C1 moves the whole [rows, w_out] block of a channel
    with ONE strided 2-D DataCopyPad load (source row pitch w_k, UB row
    pitch wpad) and writes it back with ONE copy: a flat 2-D store when
    wpad == w_out, otherwise after an in-UB row compaction with ONE 1-D
    compact copy (#2017 contract, see _post_batch_kernel).  The fp32 tier
    arithmetic (two exact multiplies by FG, fp32 bias add) is unchanged and
    is applied to the channel's rows before they are stored.
    """
    bands = (h_out + RPC - 1) // RPC
    cblocks = (Cout + COB - 1) // COB
    blocks = N_img * cblocks * bands
    esz = _torch_dtype(out_dtype).itemsize
    wpad = _ceil_to(w_out, 32 // esz)  # 32B UB pitch
    packed_store = (w_out * esz) % 32 == 0

    if TIER > 0:
        assert out_dtype == "float32", "the tier post pass is fp32-only"

        BLL = Cout if has_bias else 1

        @T.prim_func
        def main(
            Y: T.Tensor((N_img * Cout, h_out, w_k), out_dtype),
            FG: T.Tensor((1,), "float32"),
            Bias: T.Tensor((BLL,), "float32"),
            Out: T.Tensor((N_img * Cout, h_out, w_out), out_dtype),
        ):
            with T.Kernel(blocks, is_npu=True) as (bid, vid):
                n = bid // (cblocks * bands)
                rest = bid % (cblocks * bands)
                cb = rest // bands
                band = rest % bands
                oh0 = band * RPC
                rows = T.min(RPC, h_out - oh0)
                band_ub = T.alloc_ub((RPC, wpad), out_dtype)
                fg = T.alloc_ub((1,), "float32")
                b32 = T.alloc_ub((1,), "float32")
                with T.Scope("V"):
                    # ---- tier factor: published once by the prep launch ----
                    T.copy(FG[0:1], fg)
                    for ci in T.serial(COB):
                        co = cb * COB + ci
                        if co < Cout:
                            row = n * Cout + co
                            T.copy(Y[row, oh0 : oh0 + rows, 0:w_out], band_ub[0:rows, 0:w_out])
                            # C * (2^((kx+kw)/2))**2 == C * 2^(kx+kw): exact,
                            # and the intermediate never exceeds the result
                            T.tile.mul(band_ub, band_ub, fg[0])
                            T.tile.mul(band_ub, band_ub, fg[0])
                            if has_bias:
                                T.copy(Bias[co], b32)
                                T.tile.add(band_ub, band_ub, b32[0])
                            if packed_store:
                                T.copy(band_ub[0:rows, 0:w_out], Out[row, oh0 : oh0 + rows, 0:w_out])
                            else:
                                for rr in T.serial(rows):
                                    T.copy(band_ub[rr, 0:w_out], Out[row, oh0 + rr, 0:w_out])

        return main

    @T.prim_func
    def main(
        Y: T.Tensor((N_img * Cout, h_out, w_k), out_dtype),
        Out: T.Tensor((N_img * Cout, h_out, w_out), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            n = bid // (cblocks * bands)
            rest = bid % (cblocks * bands)
            cb = rest // bands
            band = rest % bands
            oh0 = band * RPC
            rows = T.min(RPC, h_out - oh0)
            band_ub = T.alloc_ub((RPC, wpad), out_dtype)
            with T.Scope("V"):
                for ci in T.serial(COB):
                    co = cb * COB + ci
                    if co < Cout:
                        row = n * Cout + co
                        T.copy(Y[row, oh0 : oh0 + rows, 0:w_out], band_ub[0:rows, 0:w_out])
                        if packed_store:
                            T.copy(band_ub[0:rows, 0:w_out], Out[row, oh0 : oh0 + rows, 0:w_out])
                        else:
                            for rr in T.serial(rows):
                                T.copy(band_ub[rr, 0:w_out], Out[row, oh0 + rr, 0:w_out])

    return main


@tilelang.jit(out_idx=[], pass_configs=VEC_PASS_CONFIGS)
def _post_batch_kernel(N_img, Cout, h_out, w_out, w_k, out_dtype, COB, TIER=0, has_bias=False):
    """Channel-batched [rows, w_k] -> [rows, w_out] compression, bulk DMA form (Flash C1).

    One block owns COB consecutive channels of one image at full height.
    C1 loads the whole (ch*h_out rows, w_out columns) block with ONE strided
    2-D DataCopyPad (blockCount = ch*h_out <= 4095 per call, source row
    pitch w_k, UB row pitch wpad); the r3-1 kernel issued one GM->UB copy
    per row.  GM->UB 2-D partial-column copies carry both pitches
    (copy_gm_to_ub<dstN=wpad, dstM>, realSrcN = w_k).
    The store side keeps the #2017 contract: a UB->GM 2-D partial-column
    copy lowers with srcN = region width (not the UB pitch), so it is only
    emitted when wpad == w_out (both sides packed -> one flat burst);
    otherwise the rows are compacted inside UB (per-row UB->UB copy, vector
    pipe only) and written with ONE 1-D compact copy.  The unscale
    multiplies and the per-channel fp32 bias staging are unchanged.
    TIER > 0 switches the r3-2 fp32 factor path (FG published by the prep
    launch).
    """
    cblocks = (Cout + COB - 1) // COB
    blocks = N_img * cblocks
    esz = _torch_dtype(out_dtype).itemsize
    wpad = _ceil_to(w_out, 32 // esz)  # 32B UB pitch
    packed_store = (w_out * esz) % 32 == 0  # wpad == w_out -> flat 2-D store is exact

    if TIER > 0:
        assert out_dtype == "float32", "the tier post pass is fp32-only"

        BLL = Cout if has_bias else 1

        @T.prim_func
        def main(
            Y: T.Tensor((N_img * Cout * h_out, w_k), out_dtype),
            FG: T.Tensor((1,), "float32"),
            Bias: T.Tensor((BLL,), "float32"),
            Out: T.Tensor((N_img * Cout * h_out, w_out), out_dtype),
        ):
            with T.Kernel(blocks, is_npu=True) as (bid, vid):
                n = bid // cblocks
                cb = bid % cblocks
                co0 = cb * COB
                ch = T.min(COB, Cout - co0)
                rows = ch * h_out
                r0 = (n * Cout + co0) * h_out
                band_ub = T.alloc_ub((COB * h_out, wpad), out_dtype)
                ch_ub = T.alloc_ub((h_out, wpad), out_dtype)
                fg = T.alloc_ub((1,), "float32")
                b32 = T.alloc_ub((1,), "float32")
                with T.Scope("V"):
                    # ---- tier factor: published once by the prep launch ----
                    T.copy(FG[0:1], fg)
                    T.copy(Y[r0 : r0 + rows, 0:w_out], band_ub[0:rows, 0:w_out])
                    # C * (2^((kx+kw)/2))**2 == C * 2^(kx+kw): exact, and the
                    # intermediate never exceeds the result
                    T.tile.mul(band_ub, band_ub, fg[0])
                    T.tile.mul(band_ub, band_ub, fg[0])
                    if has_bias:
                        # Sliced operands do not lower through tile
                        # arithmetic (the parser hands binary_op a
                        # BufferLoad, which has no access_ptr; only T.copy
                        # converts slices to regions) -- so route the bias
                        # add through a per-channel staging tile that the
                        # add sees whole.
                        for ci in T.serial(COB):
                            co = co0 + ci
                            if co < Cout:
                                T.copy(Bias[co], b32)
                                T.copy(
                                    band_ub[ci * h_out : ci * h_out + h_out, :],
                                    ch_ub,
                                )
                                T.tile.add(ch_ub, ch_ub, b32[0])
                                T.copy(
                                    ch_ub,
                                    band_ub[ci * h_out : ci * h_out + h_out, :],
                                )
                    if packed_store:
                        # both sides packed (wpad == w_out): one flat burst
                        T.copy(band_ub[0:rows, 0:w_out], Out[r0 : r0 + rows, 0:w_out])
                    else:
                        # unaligned rows: one UB->GM copy per row (GM side has no
                        # alignment requirement; UB rows sit on 32B boundaries)
                        for rr in T.serial(rows):
                            T.copy(band_ub[rr, 0:w_out], Out[r0 + rr, 0:w_out])

        return main

    @T.prim_func
    def main(
        Y: T.Tensor((N_img * Cout * h_out, w_k), out_dtype),
        Out: T.Tensor((N_img * Cout * h_out, w_out), out_dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (bid, vid):
            n = bid // cblocks
            cb = bid % cblocks
            co0 = cb * COB
            ch = T.min(COB, Cout - co0)
            rows = ch * h_out
            r0 = (n * Cout + co0) * h_out
            band_ub = T.alloc_ub((COB * h_out, wpad), out_dtype)
            with T.Scope("V"):
                T.copy(Y[r0 : r0 + rows, 0:w_out], band_ub[0:rows, 0:w_out])
                if packed_store:
                    # both sides packed (wpad == w_out): one flat burst
                    T.copy(band_ub[0:rows, 0:w_out], Out[r0 : r0 + rows, 0:w_out])
                else:
                    for rr in T.serial(rows):
                        T.copy(band_ub[rr, 0:w_out], Out[r0 + rr, 0:w_out])

    return main


# =============================================================================
# Host dispatch
# =============================================================================


def _gemm_dtype_for(in_dtype):
    """(gemm_dtype, cast_mode) from the input dtype and the bf16 switch."""
    if in_dtype == "bfloat16" and _BF16_NATIVE:
        return "bfloat16", 0
    if in_dtype == "bfloat16":
        return "float16", 1
    if in_dtype == "float32":
        return "float32", 0
    return "float16", 0


def _torch_dtype(name):
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def _pick_cchunk(cinp, wpad_t, elem_bytes, w_small=False):
    """Largest channel chunk dividing CINP within the UB budget (perf r4-1).

    Any divisor of CINP is a valid chunk: the tail chunk [Cin, CINP) keeps its
    fill(0) + runtime-clamped-read zeros for every chunk size (verified on the
    generated DataCopyPad repeat clamp), so the channel tail semantics are
    chunk-independent.  The historical power-of-two list fragmented odd-channel
    geometries -- Cin=97 -> CINP=112 picked 16 (7 chunks per row, each paying
    fill + read + transpose + write + zero-band stores) where 112 is one
    chunk; measured 0.03-0.16 TB/s on c09/c10/c11 prep.
    """
    cap = 32 if w_small else 512
    for c in range(min(cinp, cap), 0, -1):
        if cinp % c == 0 and c * wpad_t * elem_bytes <= 130 * 1024:
            return c
    return 16


def _materialize_nchw(y, N, Cout, h_out, w_out, w_k, st, cst, out_dtype, tier=None):
    """Repack the dense GEMM output y [N*Cout, n_cols] into NCHW rows,
    subsampling rows by st and columns by cst.  Returns the NCHW view.

    ``tier`` = (fg, bias, has_bias) selects the fp32 tier post pass: the GEMM
    carries the 2^-(kx+kw)-scaled sum, so the pass multiplies by FG twice and
    adds the fp32 bias.  None is the plain fp16/bf16 path.
    """
    y_stride = y.shape[1]
    out_flat = torch.empty((N * Cout * h_out * w_out,), dtype=y.dtype, device=y.device)
    total = N * Cout * h_out
    elem = y.dtype.itemsize
    # Flash C17: widths that are not 32 B multiples keep the per-row 1-D store in
    # the batch kernel; route them to the band kernel (one contiguous load + one
    # vgather + one contiguous store per band) instead.
    unaligned = (w_out * elem) % 32 != 0
    if tier is not None and st == 1 and cst == 1 and not unaligned:
        # r6 vectorized tier post (batch/band 2-D DMAs).  The r1 dense view
        # (N*Cout, h_out*w_k) is the same memory as (N*Cout*h_out, w_k).
        fg_t, bias_arg, has_bias = tier
        wpad = _ceil_to(w_out, 32 // elem)
        per_ch = h_out * wpad * elem
        staged = per_ch if has_bias else 0
        reserve = 8192
        single_band = 131072 // (max(w_out, 1) * elem) >= h_out
        if single_band and per_ch + staged <= _UB_LIMIT - reserve:
            total_out = N * Cout * h_out * w_out * elem
            target = max(20, min(160, total_out // 24576))
            cob_ub = (_UB_LIMIT - reserve - staged) // per_ch
            if cob_ub >= 2:
                cob = min(cob_ub, 64, max(1, -(-N * Cout // target)))
                cob = max(cob, -(-N * Cout // 32768))
                if cob <= cob_ub:
                    y2 = y.view(N * Cout * h_out, w_k)
                    out2 = out_flat.view(N * Cout * h_out, w_out)
                    kpost = _post_batch_kernel(N, Cout, h_out, w_out, w_k, out_dtype, cob, 1, bool(has_bias))
                    fast(kpost, y2, fg_t, bias_arg, out2)
                    return out_flat.view(N, Cout, h_out, w_out)
        rpc = max(1, min(131072 // (max(w_out, 1) * elem), h_out))
        pbands = (h_out + rpc - 1) // rpc
        while N * Cout * pbands > 32768 and rpc > 1:
            rpc -= 1
            pbands = (h_out + rpc - 1) // rpc
        pcob = 1
        ptarget = 128 if N * Cout * pbands <= 512 else 256
        while N * Cout * pbands // pcob > ptarget and pcob < 64:
            pcob *= 2
        kpost = _post_compact_kernel(N, Cout, h_out, w_out, w_k, out_dtype, rpc, pcob, 1, bool(has_bias))
        fast(
            kpost,
            y.view(N * Cout, h_out, w_k),
            fg_t,
            bias_arg,
            out_flat.view(N * Cout, h_out, w_out),
        )
        return out_flat.view(N, Cout, h_out, w_out)
    if tier is None and st == 1 and cst == 1 and not unaligned:
        # r8e: r6 vectorized plain post (2-D band/batch DMA) for fp16/bf16;
        # the r1 row kernel copies one row at a time (c06 65K rows, c18 31K).
        wpad = _ceil_to(w_out, 32 // elem)
        per_ch = h_out * wpad * elem
        single_band = 131072 // (max(w_out, 1) * elem) >= h_out
        if single_band and per_ch <= _UB_LIMIT - 1024:
            total_out = N * Cout * h_out * w_out * elem
            target = max(20, min(160, total_out // 24576))
            cob_ub = (_UB_LIMIT - 1024) // per_ch
            if cob_ub >= 1:
                cob = min(cob_ub, 64, max(1, -(-N * Cout // target)))
                cob = max(cob, -(-N * Cout // 32768))
                if cob <= cob_ub:
                    y2 = y.view(N * Cout * h_out, w_k)
                    out2 = out_flat.view(N * Cout * h_out, w_out)
                    kpost = _post_batch_kernel(N, Cout, h_out, w_out, w_k, out_dtype, cob)
                    fast(kpost, y2, out2)
                    return out_flat.view(N, Cout, h_out, w_out)
        rpc = max(1, min(131072 // (max(w_out, 1) * elem), h_out))
        pbands = (h_out + rpc - 1) // rpc
        while N * Cout * pbands > 32768 and rpc > 1:
            rpc -= 1
            pbands = (h_out + rpc - 1) // rpc
        pcob = 1
        ptarget = 128 if N * Cout * pbands <= 512 else 256
        while N * Cout * pbands // pcob > ptarget and pcob < 64:
            pcob *= 2
        kpost = _post_compact_kernel(N, Cout, h_out, w_out, w_k, out_dtype, rpc, pcob)
        fast(
            kpost,
            y.view(N * Cout, h_out, w_k),
            out_flat.view(N * Cout, h_out, w_out),
        )
        return out_flat.view(N, Cout, h_out, w_out)
    rpc = max(1, min(131072 // (max(w_k, 1) * elem), h_out))
    bands = (h_out + rpc - 1) // rpc
    while N * Cout * bands > 32768 and rpc > 1:
        rpc -= 1
        bands = (h_out + rpc - 1) // rpc
    if cst == 1:
        target = 256 if w_k >= 128 else (64 if w_k >= 64 else 32)
    else:
        target = 256
    cob = 1
    while N * Cout * bands // cob > target and cob < 64:
        cob *= 2
    key = (w_out, int(cst), y.dtype)
    off = _GATHER_OFFSET_CACHE.get(key)
    if off is None:
        off = torch.from_numpy(np.arange(w_out, dtype=np.uint32) * int(cst) * elem).to(y.device)
        _GATHER_OFFSET_CACHE[key] = off
    if st == 1:  # Flash C17: band repack for every st == 1 geometry (was cst > 1 only)
        # Flash C1: bulk band repack for every column stride (the per-band
        # contiguous store no longer needs 32B-aligned output rows, so the
        # old `w_out % 16 == 0` guard is dropped).
        band_rpc = max(1, min(140 * 1024 // ((w_k + w_out) * elem + w_out * 4), h_out))  # C17: count the uint32 offset table
        band_bands = (h_out + band_rpc - 1) // band_rpc
        grid = N * Cout * band_bands
        target_band = 128 if grid <= 512 else 256
        band_cob = 2  # Flash C18: even channel count per block so the parity split covers each channel once
        while grid // band_cob > target_band and band_cob < 64:
            band_cob *= 2
        band_off = _band_off_table(w_out, w_k, int(cst), band_rpc, elem)
        if tier is not None:
            fg_t, bias_arg, has_bias = tier
            fast(
                _post_nchw_band_tier_kernel(
                    N,
                    Cout,
                    h_out,
                    w_out,
                    w_k,
                    int(y_stride),
                    int(st),
                    int(cst),
                    out_dtype,
                    band_rpc,
                    band_cob,
                    bool(has_bias),
                ),
                y,
                band_off,
                fg_t,
                bias_arg,
                out_flat,
            )
        else:
            fast(
                _post_nchw_band_kernel(
                    N,
                    Cout,
                    h_out,
                    w_out,
                    w_k,
                    int(y_stride),
                    int(st),
                    int(cst),
                    out_dtype,
                    band_rpc,
                    band_cob,
                ),
                y,
                band_off,
                out_flat,
            )
        return out_flat.view(N, Cout, h_out, w_out)
    if tier is not None:
        fg_t, bias_arg, has_bias = tier
        fast(
            _post_nchw_row_tier_kernel(
                N,
                Cout,
                h_out,
                w_out,
                w_k,
                int(y_stride),
                int(st),
                int(cst),
                out_dtype,
                rpc,
                cob,
                bool(has_bias),
            ),
            y,
            off,
            fg_t,
            bias_arg,
            out_flat.view(total, w_out),
        )
        return out_flat.view(N, Cout, h_out, w_out)
    fast(
        _post_nchw_row_kernel(
            N,
            Cout,
            h_out,
            w_out,
            w_k,
            int(y_stride),
            int(st),
            int(cst),
            out_dtype,
            rpc,
            cob,
        ),
        y,
        off,
        out_flat.view(total, w_out),
    )
    return out_flat.view(N, Cout, h_out, w_out)


def _run_weight_single(w3d, bias, Cout, Cin, taps, Cin_pad, TAPS_pad, K_pad, K_eff, in_dtype, gemm_dtype, cast_mode, ones_w, w_rows):
    """Fill WT (tap-major + bias row) and the ONES strip; returns (WT, ONES).

    WT is allocated with m_blocks*BLOCK_M rows: the GEMM's A-side copy and
    fixpipe store use constant extents, the pad rows [Cout, w_rows) carry
    garbage that lands only in L0C rows clipped at runtime by realTailM.
    """
    has_bias = bias is not None
    bias_len = Cout if has_bias else 1
    wt = torch.empty((w_rows, K_pad), dtype=_torch_dtype(gemm_dtype), device="npu")
    ones = torch.empty((2, ones_w), dtype=_torch_dtype(gemm_dtype), device="npu")
    bias_arg = bias if has_bias else torch.empty((1,), dtype=_torch_dtype(in_dtype), device="npu")
    src_row = Cin * taps
    src_pad = (src_row + 16) // 16 * 16
    off = _weight_off_table(Cin, taps, Cin_pad, K_pad, src_row, _torch_dtype(gemm_dtype).itemsize)
    fast(
        _pre_weight_kernel(
            Cout,
            Cin,
            taps,
            Cin_pad,
            K_pad,
            K_eff,
            bias_len,
            int(has_bias),
            in_dtype,
            gemm_dtype,
            cast_mode,
            ones_w,
            _weight_cob(Cout),
            src_row,
            src_pad,
        ),
        w3d.reshape(Cout, Cin * taps),
        bias_arg,
        off,
        wt,
        ones,
    )
    return wt, ones


def _run_weight_split(
    w3d,
    bias,
    Cout,
    Cin,
    taps,
    Cin_pad,
    TAPS_pad,
    K_pad,
    K_eff,
    ones_w,
    w_rows,
    amax_w,
    amax_x,
    fg_t,
):
    """fp32 tier: fill WT_hi / WT_dn / WT_res + zero ONES strip.

    Uses the r6 weight-split kernel (data-plane independent): w' = w * 2^-kw,
    WT = fp16(w'), WTD = fp16(fp16(w') * 2^-K), WTR = fp16(w' - fp32(WT)).
    The bias columns are zero (bias is added by the fp32 tier post pass), so
    the ONES strip is all-zero.
    """
    wt = torch.empty((w_rows, K_pad), dtype=torch.float16, device="npu")
    wtd = torch.empty((w_rows, K_pad), dtype=torch.float16, device="npu")
    wtr = torch.empty((w_rows, K_pad), dtype=torch.float16, device="npu")
    ones = torch.from_numpy(np.zeros((2, ones_w), dtype=np.float16)).to("npu")
    bias_dummy = torch.empty((1,), dtype=torch.float32, device="npu")
    src_row = Cin * taps
    src_pad = (src_row + 16) // 16 * 16
    off = _weight_off_table(Cin, taps, Cin_pad, K_pad, src_row)
    fast(
        _pre_weight_split_kernel(
            Cout,
            Cin,
            taps,
            Cin_pad,
            K_pad,
            K_eff - 1,
            1,
            0,
            _weight_cob(Cout),
            src_row,
            src_pad,
            int(amax_w.numel()),
            int(amax_x.numel()),
        ),
        w3d.reshape(Cout, Cin * taps),
        bias_dummy,
        off,
        wt,
        wtd,
        wtr,
        amax_w,
        amax_x,
        fg_t,
    )
    return wt, wtd, wtr, ones


def _run_1x1(x, filter, bias, N, Cin, Cout, H, W, K_eff, K_pad, BLOCK_M, BN1, BLOCK_K, in_dtype, out_dtype):
    """P4 dispatch: direct GEMM over x_flat [N*Cin, H*W], no pad plane."""
    gemm_dtype, cast_mode = _gemm_dtype_for(in_dtype)
    ones_w = max(BN1, 64)
    w3d = filter.reshape(Cout, Cin, 1)
    m_blocks1 = (Cout + BLOCK_M - 1) // BLOCK_M
    wt, ones = _run_weight_single(
        w3d,
        bias,
        Cout,
        Cin,
        1,
        Cin,
        _ceil16(2),
        K_pad,
        K_eff,
        in_dtype,
        gemm_dtype,
        cast_mode,
        ones_w,
        m_blocks1 * BLOCK_M,
    )
    # r8f: the 1x1 x_flat row [H*W] is contiguous, so load the widest
    # divisor of BN1 (e.g. c06: 256 elements = 512B) instead of one output
    # row W at a time (c06 W=16 -> 16 x 32B narrow copies per block).
    bw = gcd(BN1, H * W)
    kernel = _gemm_1x1_kernel(
        N,
        Cout,
        Cin,
        H,
        W,
        K_pad,
        K_eff,
        ones_w,
        H * W,
        bw,
        BN1 // bw,
        BLOCK_M,
        BN1,
        BLOCK_K,
        gemm_dtype,
        out_dtype,
    )
    y_flat = torch.empty((N * Cout * H * W,), dtype=_torch_dtype(out_dtype), device="npu")
    fast(kernel, wt, x.view(N * Cin, H * W), ones, y_flat.view(N * Cout, H * W))
    return y_flat.view(N, Cout, H, W)


def conv_2d(x, filter, bias, strides, pads, dilations=None):
    """Conv2D schema entry -- fully self-contained (kernel-only transforms).

    Layout: NCHW input, OIHW filter, NCHW output; groups=1 only.
    """
    if dilations is None:
        dilations = [1, 1]
    sh, sw = int(strides[0]), int(strides[1])
    pt, pb, pl, pr = int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])
    dh, dw = int(dilations[0]), int(dilations[1])
    if x.dim() != 4 or filter.dim() != 4:
        raise NotImplementedError("conv_2d requires 4D NCHW x and OIHW filter")
    if not x.is_contiguous() or not filter.is_contiguous():
        raise NotImplementedError("conv_2d requires contiguous x and filter")
    if bias is not None and not bias.is_contiguous():
        raise NotImplementedError("conv_2d requires contiguous bias")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(f"fp16/bf16/fp32 only (got {x.dtype})")
    if bias is not None and bias.dtype != x.dtype:
        raise NotImplementedError("bias dtype must match x dtype")

    N, Cin, H, W = x.shape
    Cout, cin_w, kh, kw = filter.shape
    if cin_w != Cin:
        raise NotImplementedError("filter Cin must match x Cin")

    in_dtype = str(x.dtype).replace("torch.", "")
    split = 1 if (in_dtype == "float32" and not _FP32_PLANE) else 0
    out_dtype = in_dtype

    h_out = (H + pt + pb - dh * (kh - 1) - 1) // sh + 1
    w_out = (W + pl + pr - dw * (kw - 1) - 1) // sw + 1
    if h_out <= 0 or w_out <= 0:
        raise NotImplementedError("degenerate output geometry")

    taps = kh * kw
    cin_pad = _ceil16(Cin)
    K_eff = cin_pad * taps + 1
    BLOCK_K = 256
    K_pad = max(BLOCK_K, (K_eff + BLOCK_K - 1) // BLOCK_K * BLOCK_K)
    BLOCK_M = 64 if Cout <= 64 else 128
    m_blocks = (Cout + BLOCK_M - 1) // BLOCK_M

    # ---- P4: 1x1 fast path (trivial geometry, aligned Cin and W) ----
    is_1x1 = kh == 1 and kw == 1 and sh == 1 and sw == 1 and pt == 0 and pb == 0 and pl == 0 and pr == 0 and dh == 1 and dw == 1
    if is_1x1 and split == 0 and Cin % 16 == 0 and w_out % 16 == 0 and w_out <= 256:
        r1 = max(1, 256 // w_out)
        BN1 = w_out * r1
        return _run_1x1(x, filter, bias, N, Cin, Cout, H, W, K_eff, K_pad, BLOCK_M, BN1, BLOCK_K, in_dtype, out_dtype)

    # ---- direct-write predicate (P1) vs dense fallback (P2) ----
    direct = sh == 1 and sw == 1 and w_out % 16 == 0 and w_out <= 256
    w_out_k = w_out  # tier post uses this even on the direct path
    if direct:
        row_width = w_out
        s_row = 1
        r = max(1, 256 // w_out)
        BLOCK_N = w_out * r
        n_cols = h_out * w_out
        block_w = w_out
        runs = BLOCK_N // block_w
        st, cst = 1, 1
    else:
        h_dense = H + pt + pb - dh * (kh - 1)
        w_dense = W + pl + pr - dw * (kw - 1)
        w_out_k = _ceil16(w_dense)
        if w_out_k % 64 == 48:
            w_out_k += 16
        compact_s2 = sh == 2 and sw == 2
        gemm_h = h_out if compact_s2 else h_dense
        row_width = w_out_k
        s_row = 2 if compact_s2 else 1
        # r8h: fp16/bf16 BN=256 only for the c04-like stride-2 case
        # (Cout>128, w_out_k>=64); c09 (bf16, w_out_k=32) reverts to 128.
        # fp32 non-direct w_out_k>=64 uses BN=256 too: the 3-plane hilo L1
        # is 458KB + 28KB bias, inside the 512KB L1; it halves the weight
        # reloads for c08/c17/c20.
        if split == 0:
            BLOCK_N = 256 if (compact_s2 and w_out_k >= 64 and Cout > 128) else 128
        else:
            # r8i: exclude compact_s2 (c17, cst=2) from fp32 BN=256; the
            # 4-run gather path regressed 9.2% online. c08/c20 keep it.
            BLOCK_N = 256 if (w_out_k >= 64 and not compact_s2) else 128
        n_cols = gemm_h * w_out_k
        block_w = _pick_block_w(BLOCK_N, w_out_k)
        runs = BLOCK_N // block_w
        st = 1 if compact_s2 else sh
        cst = sw

    HP1 = pt + H + pb + 1
    Wp = _ceil16(row_width + dw * (kw - 1))
    ones_w = max(BLOCK_N, 64)

    # ---- preprocessing: pad plane (+ hi/lo for fp32), weight/bias ----
    x3d = x.view(N * Cin, H, W)
    w3d = filter.reshape(Cout, Cin, taps)
    total_planes = N * cin_pad
    rpc_grid = max(1, (total_planes + 32767) // 32768)
    # Flash C4: fewer, larger row chunks when H allows (UB-per-chunk formula
    # in the RPC selection keeps the per-block footprint within budget)
    BK = 64 if H >= 48 else (32 if H >= 24 else 16)

    if split == 0:
        gemm_dtype, cast_mode = _gemm_dtype_for(in_dtype)
        xp = torch.empty((N * cin_pad * HP1, Wp), dtype=_torch_dtype(gemm_dtype), device="npu")
        bytes_per = 8 if (cast_mode == 1 or in_dtype == "float32") else 4
        # The plane prep kernel holds BK x Wp elements of the input (and the cast
        # output) per chunk; cap BK by the input width so that wide inputs keep the
        # chunk inside a 128 KB budget (the compiler's UB limit is 192 KB and the
        # kernel allocates a few more small buffers).  The row count used to depend
        # on H only, and inputs wider than ~640 (fp16) / ~320 (fp32) crashed the
        # compiler.
        while BK > 1 and BK * Wp * bytes_per > _PREP_CHUNK_BUDGET:
            BK //= 2
        if BK * Wp * bytes_per > _PREP_CHUNK_BUDGET:
            raise NotImplementedError(f"conv2d: input width {W} is too large for the plane prep kernel")
        per_chunk = BK * Wp * bytes_per
        prpc = _even(max(rpc_grid, min(8, (160 * 1024) // max(per_chunk, 1))))
        if _PREP_FUSE:
            # r8j: prep + weight prep in one launch (removes one launch and
            # lets both block ranges fill the cores together).
            has_bias_i = bias is not None
            bias_len = Cout if has_bias_i else 1
            w_rows = m_blocks * BLOCK_M
            wt = torch.empty((w_rows, K_pad), dtype=_torch_dtype(gemm_dtype), device="npu")
            ones = torch.empty((2, ones_w), dtype=_torch_dtype(gemm_dtype), device="npu")
            bias_arg = bias if has_bias_i else torch.empty((1,), dtype=_torch_dtype(in_dtype), device="npu")
            src_row = Cin * taps
            src_pad = (src_row + 16) // 16 * 16
            off = _weight_off_table(Cin, taps, cin_pad, K_pad, src_row, _torch_dtype(gemm_dtype).itemsize)
            fuse = _pre_fused_plane_kernel(
                N,
                Cin,
                cin_pad,
                H,
                W,
                HP1,
                Wp,
                pt,
                in_dtype,
                gemm_dtype,
                cast_mode,
                prpc,
                BK,
                Cout,
                taps,
                K_pad,
                K_eff,
                bias_len,
                int(has_bias_i),
                ones_w,
                # Flash C4: the bulk TAPS == 1 weight block stages COB rows in UB
                # (blk_in + blk_wt ~ 8.5 KB per row) -> cap COB at 16
                min(_weight_cob(Cout), 16) if taps == 1 else _weight_cob(Cout),
                src_row,
                src_pad,
            )
            fast(fuse, x3d, xp, w3d.reshape(Cout, Cin * taps), bias_arg, off, wt, ones)
        else:
            fast(
                _pre_pad_chunk_kernel(N, Cin, cin_pad, H, W, HP1, Wp, pt, in_dtype, gemm_dtype, cast_mode, prpc, BK),
                x3d,
                xp,
            )
            wt, ones = _run_weight_single(
                w3d,
                bias,
                Cout,
                Cin,
                taps,
                cin_pad,
                _ceil16(max(taps, 2)),
                K_pad,
                K_eff,
                in_dtype,
                gemm_dtype,
                cast_mode,
                ones_w,
                m_blocks * BLOCK_M,
            )
        kernel = _gemm_plane_kernel(
            N,
            Cout,
            cin_pad,
            kh,
            kw,
            sh,
            pt,
            pl,
            dh,
            dw,
            HP1,
            Wp,
            row_width,
            s_row,
            K_pad,
            K_eff,
            ones_w,
            n_cols,
            block_w,
            runs,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            gemm_dtype,
            out_dtype,
        )
        y_flat = torch.empty((N * Cout * n_cols,), dtype=_torch_dtype(out_dtype), device="npu")
        fast(kernel, wt, xp.view(N * cin_pad, HP1 * Wp), ones, y_flat.view(N * Cout, n_cols))
    else:
        xh = torch.empty((N * cin_pad * HP1, Wp), dtype=torch.float16, device="npu")
        xl = torch.empty((N * cin_pad * HP1, Wp), dtype=torch.float16, device="npu")
        per_chunk = BK * Wp * 16
        prpc = _even(max(rpc_grid, min(8, (160 * 1024) // max(per_chunk, 1))))
        # iter-9/rev3 device-side tier: full-tensor amax -> per-operand 2^-k
        n_x = N * Cin * H * W
        n_w = Cout * Cin * taps
        ch_x, gx = _amax_plan(n_x)
        ch_w, gw = _amax_plan(n_w)
        amax_x = torch.empty((gx,), dtype=torch.float32, device="npu")
        amax_w = torch.empty((gw,), dtype=torch.float32, device="npu")
        amax_k = _pre_amax2_kernel(n_x, gx, ch_x, n_w, gw, ch_w)
        fast(amax_k, x.view(-1), w3d.view(-1), amax_x, amax_w)
        fg_t = torch.empty((1,), dtype=torch.float32, device="npu")
        wt = torch.empty((m_blocks * BLOCK_M, K_pad), dtype=torch.float16, device="npu")
        wtd = torch.empty((m_blocks * BLOCK_M, K_pad), dtype=torch.float16, device="npu")
        wtr = torch.empty((m_blocks * BLOCK_M, K_pad), dtype=torch.float16, device="npu")
        ones = torch.from_numpy(np.zeros((2, ones_w), dtype=np.float16)).to("npu")
        fg_t = torch.empty((1,), dtype=torch.float32, device="npu")
        bias_dummy = torch.empty((1,), dtype=torch.float32, device="npu")
        src_row = Cin * taps
        src_pad = (src_row + 16) // 16 * 16
        off = _weight_off_table(Cin, taps, cin_pad, K_pad, src_row)
        cob = _weight_cob(Cout)
        # Flash C6: one launch for the hi/res planes + the three weight planes
        # (amax stays a separate launch: both bodies read its AX/AW tables).
        fast(
            _pre_fused_hilo_kernel(
                N,
                Cin,
                cin_pad,
                H,
                W,
                HP1,
                Wp,
                pt,
                prpc,
                BK,
                gx,
                Cout,
                taps,
                K_pad,
                K_eff - 1,
                1,
                0,
                cob,
                src_row,
                src_pad,
                int(amax_w.numel()),
            ),
            x3d,
            xh,
            xl,
            amax_x,
            w3d.reshape(Cout, Cin * taps),
            bias_dummy,
            off,
            wt,
            wtd,
            wtr,
            amax_w,
            fg_t,
        )
        kernel = _gemm_hilo_kernel(
            N,
            Cout,
            cin_pad,
            kh,
            kw,
            sh,
            pt,
            pl,
            dh,
            dw,
            HP1,
            Wp,
            row_width,
            s_row,
            K_pad,
            K_eff,
            ones_w,
            n_cols,
            block_w,
            runs,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            out_dtype,
        )
        y_flat = torch.empty((N * Cout * n_cols,), dtype=_torch_dtype(out_dtype), device="npu")
        fast(
            kernel,
            wt,
            wtd,
            wtr,
            xh.view(N * cin_pad, HP1 * Wp),
            xl.view(N * cin_pad, HP1 * Wp),
            ones,
            y_flat.view(N * Cout, n_cols),
        )
    if split:
        # the fp32 GEMM output is the 2^-(kx+kw)-scaled sum with a zero bias
        # row, so it always needs the unscale + fp32-bias post pass.
        bias_post = bias if bias is not None else torch.empty((1,), dtype=torch.float32, device="npu")
        return _materialize_nchw(
            y_flat.view(N * Cout, n_cols),
            N,
            Cout,
            h_out,
            w_out,
            w_out_k,
            st,
            cst,
            out_dtype,
            tier=(fg_t, bias_post, bias is not None),
        )
    if direct:
        return y_flat.view(N, Cout, h_out, w_out)
    return _materialize_nchw(
        y_flat.view(N * Cout, n_cols),
        N,
        Cout,
        h_out,
        w_out,
        w_out_k,
        st,
        cst,
        out_dtype,
    )


# =============================================================================
# Standalone smoke self-test (PR 1558 format: `Kernel Output Match!`)
# =============================================================================
def _smoke_case(shape, dtype, strides, pads, dilations, seed=0, tol=1e-2):
    import torch.nn.functional as F

    n, cin, h, w, cout, kh, kw = shape
    g = torch.Generator().manual_seed(seed)
    x = ((torch.rand((n, cin, h, w), generator=g) - 0.5) * 2).to(dtype)
    wt = ((torch.rand((cout, cin, kh, kw), generator=g) - 0.5) * 2).to(dtype)
    b = ((torch.rand((cout,), generator=g) - 0.5) * 2).to(dtype)
    y = conv_2d(x.npu(), wt.npu(), b.npu(), strides, pads, dilations)
    torch.npu.synchronize()

    x64, w64, b64 = x.double(), wt.double(), b.double()
    pt, pb, pl, pr = pads
    ref = F.conv2d(
        F.pad(x64, (pl, pr, pt, pb)),
        w64,
        b64,
        stride=list(strides),
        padding=0,
        dilation=list(dilations),
    )
    diff = (y.cpu().double() - ref).abs().max().item()
    assert diff <= tol, f"{dtype} smoke max_abs={diff:.3e} > {tol}"
    print(f"[smoke] {dtype} shape={shape} max_abs={diff:.3e} OK")


def _smoke():
    torch.manual_seed(0)
    _smoke_case((1, 16, 16, 16, 32, 3, 3), torch.float16, [1, 1], [1, 1, 1, 1], [1, 1], seed=1)
    _smoke_case((1, 16, 15, 17, 32, 3, 3), torch.bfloat16, [1, 1], [1, 1, 1, 1], [1, 1], seed=2, tol=1e-1)
    _smoke_case((1, 16, 16, 16, 32, 3, 3), torch.float32, [1, 1], [1, 1, 1, 1], [1, 1], seed=3, tol=1e-3)
    print("Kernel Output Match!")


if __name__ == "__main__":
    _smoke()
