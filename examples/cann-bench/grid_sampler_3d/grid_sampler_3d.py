"""grid_sampler_3d operator for Ascend NPU using TileLang (Expert mode, design v3.1 A').

GridSampler3D: y = grid_sample(x, grid) with trilinear/nearest interpolation.

Public API:
    grid_sampler_3d(x, grid, interpolation_mode="bilinear",
                    padding_mode="zeros", align_corners=False) -> y

Architecture (design v3.1 A', PoC-anchored): two kernels, table-driven.

  - Kernel 1 (canvas + otab, static task table, pure Vector):
      Task A  x (N,C,D,H,W) -> zero-padded channel-last canvas
              [N*HP*DP, WP, C_pad] (P=3 bilinear / 2 nearest; slot 0 and the
              h/d/w edge bands zero so every out-of-bounds neighbour read
              lands on a physical 0).
      Task B  per BLK_C-position block: vector coordinate pipeline
              (gather-deinterleave -> fp32 -> denorm -> padding adjust ->
              floor/round -> canvas clamp) composing the batch-relative flat
              base offset base = sr_local*(WP*C_pad) + (wc+1)*C_pad into GM
              otab [N*DOUT] int32 (Kernel 2 adds n*HP*DP*ROWSTRIDE on SP).

  - Kernel 2 (fused sampling; BP block path / PS scalar-weight path):
      BP      per ITN-position block: MTE2 (grid + ot blocks, pad_value=0)
              -> SP 1 GetValue + 4x1D dynamic-base copies canvas->xv[ITN,8C]
              -> V weight pipeline from the grid block (gather-deinterleave
              -> denorm -> adjust -> frac -> 8 fp32 weight rows) + transpose
              xv->[8C,ITN] + 8x(axis-0 broadcast + mul_add_dst) fp32 acc
              -> CAST_RINT -> 2D row-gap write-back.
              nearest variant: 1 GetValue + 1 copy per position, no weights.
      PS      (C_pad x esize over UB budget, e.g. fp32 C_pad=256): SP copies
              identical; V accumulates per-position scalar weights (rev3.1's
              online-verified axpy form) on [ITN, C_pad] then one transpose.

Numerical semantics (PyTorch CPU F.grid_sample aligned; the rev3.1 online
20/20-verified formulas, re-verified locally against torch 2.10 CPU fp64 at
atol=1e-12 across all 12 mode combos incl. deep-folded reflection and
half-integer coordinates):
  - denorm (order matters): ac=T c=((t+1)*0.5)*(S-1); ac=F c=((t+1)*S-1)*0.5
  - border c=clip(c,0,S-1); zeros no adjust
  - reflection (edge reflection): B0=-0.5(ac=F)/0(ac=T), h=S(ac=F)/S-1(ac=T);
    d=|c-B0|; fl=floor(d/h); extra=d-fl*h; refl=fl odd? h-extra : extra;
    c=clip(refl+B0,0,S-1)
  - bilinear: i0=floor(c); frac pure fraction (NO mask; canvas zero slots
    implement the value-OOB zeros; in-bounds 0*inf -> NaN propagates);
    pair index clamp(i0,-1,S) with far-negative (i0<-1) override to S.
  - nearest: idx=round-half-even(c) EVERYWHERE (incl. folded positions --
    empirically PyTorch-exact; the "folded->half-away" note in design §13
    was wrong), clamp to [-1,S].
  - fp32 accumulation, double-rounded mul-then-add per term (mul_add_dst is
    double-rounded on this engine -- verified bit-identical to separate
    mul+add), weight product (wd*wh)*ww, CAST_RINT to input dtype.

Synchronization (design §7.2 + perf-r2 #1 + perf-r3 #B): manual Expert
barriers only.  K2 bilinear BP (when the ping-pong UB budget fits, trace-time
gated) runs a lag-1 software pipeline: slot t = [V(t-1) issue | L(t) |
fence mte2 | S(t) -> xv[t%2] | barrier_all | M(t-1) issue from y_t/acc
[(t-1)%2]], 1 barrier_all + 1 mte2 fence per block; over-budget shapes keep
the perf-r2 serial schedule (leading mte2 fence, post-SP barrier_all,
trailing V->MTE3 barrier_all per block).  No flag tokens (rev2 bug 11 ban on
set_flag after SP emission); cross-kernel order via launch order.
GRID_N=48 (910B3).

grid channels: grid[..., 0] = w, grid[..., 1] = h, grid[..., 2] = d.
"""

import linecache as _linecache
import os as _os

import tilelang
import tilelang.language as T
import torch

# ========== Expert mode pass_configs (design §2.3) ==========
pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
}

# ========== linecache fix for fork subprocess JIT compilation ==========
_kernel_src_file = _os.path.abspath(__file__)
try:
    with open(_kernel_src_file, encoding="utf-8") as _f:
        _kernel_src_lines = _f.readlines()
    _linecache.cache[_kernel_src_file] = (
        len(_kernel_src_lines),
        None,
        _kernel_src_lines,
        _kernel_src_file,
    )
except Exception:
    pass

# ========== Kernel cache ==========
_kernel_cache = {}

GRID_N = 48  # 910B3 AI Vector cores

_UB_LIMIT = 192 * 1024  # literal UB per block (dump-verified 196352B)
_UB_BUDGET = 176 * 1024  # planning budget with margin


# ===========================================================================
# Shared Python-side per-axis constants (JIT compile time)
# ===========================================================================
def _axis_consts(S, ac):
    """(B0, h, Sf, Sm1f) reflection/coordinate constants for one axis."""
    Sf = float(S)
    Sm1f = float(S - 1)
    if ac:
        return 0.0, float(S - 1), Sf, Sm1f
    return -0.5, float(S), Sf, Sm1f


# ===========================================================================
# Kernel 1: canvas transpose + zero-pad fills + offset table (otab)
# ===========================================================================
@tilelang.jit(out_idx=[2, 3, 4], pass_configs=pass_configs)
def _gs3d_stage1(
    N,
    C,
    D,
    H,
    W,
    Do,
    Ho,
    Wo,
    C_pad,
    P,
    HP,
    DP,
    WP,
    Wc,
    Wc_a,
    n_wc,
    tail_w,
    kh,
    nh,
    h_tail,
    Z_ROWS,
    BLK_C,
    nblk,
    ot_tail,
    wt_rows,
    wt_cols,
    interp,
    pad_mode,
    ac,
    dtype="float16",
):
    """x2d (N*C, DHW) + g2d (N*DOUT*3,) -> canvas (N*HP*DP, WP, C_pad) + otab (N*DOUT,).

    Three static strided task loops (transpose / zero-fill / otab blocks),
    decoded from non-negative indices in separate loops to avoid the codegen
    floordiv-simplifier hazard (design R4 / rev3.1 bug 9).
    """
    CP = C_pad
    DHW = D * H * W
    DOUT = Do * Ho * Wo
    ROWSTRIDE = WP * CP

    trans_total = N * D * nh * n_wc
    n_chunks = (WP + Z_ROWS - 1) // Z_ROWS
    z_tail = WP - (n_chunks - 1) * Z_ROWS  # last chunk's slot count
    hpad_rows = P * DP
    dpad_rows = P * H
    pad_rows_per_n = hpad_rows + dpad_rows
    pad_total = N * pad_rows_per_n * n_chunks
    ot_total = N * nblk
    total = trans_total + pad_total + ot_total
    GRID = min(GRID_N, max(total, 1))
    tr_per_core = (trans_total + GRID - 1) // GRID
    pad_per_core = (pad_total + GRID - 1) // GRID
    ot_per_core = (ot_total + GRID - 1) // GRID

    is_bilinear = interp == "bilinear"
    is_border = pad_mode == "border"
    is_refl = pad_mode == "reflection"
    has_tail = h_tail != kh  # python-folded partial-batch flag
    kW_a = kh * Wc_a  # full-batch transpose width (static, closure-level)

    Wf, Hf, Df = float(W), float(H), float(D)
    Wm1f, Hm1f, Dm1f = float(W - 1), float(H - 1), float(D - 1)
    rw = _axis_consts(W, ac)
    rh = _axis_consts(H, ac)
    rd = _axis_consts(D, ac)
    is_f16 = dtype == "float16"

    @T.prim_func
    def main(
        x2d: T.Tensor((N * C, DHW), dtype),  # type: ignore
        g2d: T.Tensor((N * DOUT * 3,), dtype),  # type: ignore
        canvas: T.Tensor((N * HP * DP * WP, CP), dtype),  # type: ignore
        otab: T.Tensor((N * DOUT,), "int32"),  # type: ignore
        wtab: T.Tensor((wt_rows, wt_cols), "float32"),  # type: ignore
    ):
        with T.Kernel(GRID, is_npu=True) as (cid, vid):
            # ---- task A buffers (rev3.1-proven transpose machinery) ----
            src_ub = T.alloc_ub([CP, kW_a], dtype)
            dst_ub = T.alloc_ub([kW_a, CP], dtype)
            zero_ub = T.alloc_ub([Z_ROWS, CP], dtype)
            # ---- task B buffers (vector coordinate pipeline) ----
            g_ub = T.alloc_ub([BLK_C * 3], dtype)
            g_f32 = T.alloc_ub([BLK_C * 3 if is_f16 else 1], "float32")
            offw_u = T.alloc_ub([BLK_C], "uint32")
            offh_u = T.alloc_ub([BLK_C], "uint32")
            offd_u = T.alloc_ub([BLK_C], "uint32")
            tw = T.alloc_ub([BLK_C], "float32")
            th = T.alloc_ub([BLK_C], "float32")
            td = T.alloc_ub([BLK_C], "float32")
            cv = T.alloc_ub([BLK_C], "float32")
            dv = T.alloc_ub([BLK_C], "float32")
            ev = T.alloc_ub([BLK_C], "float32")
            t3v = T.alloc_ub([BLK_C], "float32")
            ofv = T.alloc_ub([BLK_C], "float32")
            i0v = T.alloc_ub([BLK_C], "int32")
            iw = T.alloc_ub([BLK_C], "int32")
            i0w = T.alloc_ub([BLK_C], "int32")
            i0h = T.alloc_ub([BLK_C], "int32")
            i0d = T.alloc_ub([BLK_C], "int32")
            wcol = T.alloc_ub([BLK_C], "int32")
            rc = T.alloc_ub([BLK_C], "int32")
            base = T.alloc_ub([BLK_C], "int32")
            hw_vec = T.alloc_ub([BLK_C], "float32")
            hh_vec = T.alloc_ub([BLK_C], "float32")
            hd_vec = T.alloc_ub([BLK_C], "float32")
            fw = T.alloc_ub([BLK_C if is_bilinear else 1], "float32")
            fh = T.alloc_ub([BLK_C if is_bilinear else 1], "float32")
            fd = T.alloc_ub([BLK_C if is_bilinear else 1], "float32")
            w0w = T.alloc_ub([BLK_C if is_bilinear else 1], "float32")
            w0h = T.alloc_ub([BLK_C if is_bilinear else 1], "float32")
            w0d = T.alloc_ub([BLK_C if is_bilinear else 1], "float32")
            one = T.alloc_ub([BLK_C if is_bilinear else 1], "float32")
            w_k = T.alloc_ub([8, BLK_C] if is_bilinear else [1, 1], "float32")
            with T.Scope("V"):
                # prologue: constant byte-offset tables (the gather source is
                # fp32 after the block cast, so stride is 3*4 bytes) and the
                # reflection period vectors (SP scalar stores + V fills, fenced
                # by the first in-loop barrier).
                for j in T.serial(BLK_C):
                    offw_u[j] = j * 12
                    offh_u[j] = j * 12 + 4
                    offd_u[j] = j * 12 + 8
                T.tile.fill(hw_vec, rw[1])
                T.tile.fill(hh_vec, rh[1])
                T.tile.fill(hd_vec, rd[1])
                if is_bilinear:
                    T.tile.fill(one, 1.0)
                # PERF-r2-#3: zero_ub content is loop-invariant (all zeros) --
                # fill the FULL [Z_ROWS, CP] once here instead of per-task in
                # loops 1/2; the barrier makes the V fill visible to every
                # later MTE3 reader (incl. cores whose loop-1 share is empty).
                T.tile.fill(zero_ub[0:Z_ROWS, 0:CP], 0.0)
                T.barrier_all()

                # =============== loop 1: transpose tasks ===============
                # task = (n, d, hblk, wblk): ONE [CP, kW_a] contiguous-column
                # read + ONE transpose + a static-bounded write loop (kh rows,
                # or h_tail for the last partial batch; over-read columns land
                # in transposed rows that are never written out -- rev3.1's
                # full-Wc-read precedent).
                for t in T.serial(tr_per_core):
                    b = cid * tr_per_core + t
                    if b < trans_total:
                        wblk = b % n_wc
                        r = b // n_wc
                        n = r // (D * nh)
                        rem = r % (D * nh)
                        d = rem // nh
                        hblk = rem % nh
                        h0 = hblk * kh
                        nC = n * C
                        dhw0 = (d * H + h0) * W + wblk * Wc
                        # PERF-r2-#3: issue the MTE2 load FIRST (overlaps the
                        # previous task's MTE3 writes -- src_ub's previous V
                        # reader drained by that task's V->MTE3 barrier), then
                        # ONE merged barrier (prev writes done -> dst_ub free
                        # for the transpose + this load done -> src_ub ready).
                        T.copy(
                            x2d[nC : nC + CP, dhw0 : dhw0 + kW_a],
                            src_ub,
                            pad_value=0.0,
                        )
                        T.barrier_all()
                        T.tile.transpose(dst_ub, src_ub)
                        T.barrier_all()
                        w0 = wblk * Wc + 1
                        if has_tail:
                            if hblk == nh - 1:
                                for i in T.serial(h_tail):
                                    sri = (n * HP + h0 + i + 1) * DP + d + 1
                                    if wblk == n_wc - 1:
                                        T.copy(
                                            dst_ub[i * W : i * W + tail_w, 0:CP],
                                            canvas[
                                                sri * WP + w0 : sri * WP + w0 + tail_w,
                                                0:CP,
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            dst_ub[i * W : i * W + Wc, 0:CP],
                                            canvas[
                                                sri * WP + w0 : sri * WP + w0 + Wc,
                                                0:CP,
                                            ],
                                        )
                                if wblk == n_wc - 1:
                                    # zero-fill slot 0 (w=-1) and the w-edge
                                    # slots (zero_ub pre-filled in the prologue)
                                    for i in T.serial(h_tail):
                                        sri = (n * HP + h0 + i + 1) * DP + d + 1
                                        T.copy(
                                            zero_ub[0:1, 0:CP],
                                            canvas[sri * WP : sri * WP + 1, 0:CP],
                                        )
                                        T.copy(
                                            zero_ub[1:P, 0:CP],
                                            canvas[
                                                sri * WP + W + 1 : sri * WP + W + P,
                                                0:CP,
                                            ],
                                        )
                            else:
                                for i in T.serial(kh):
                                    sri = (n * HP + h0 + i + 1) * DP + d + 1
                                    if wblk == n_wc - 1:
                                        T.copy(
                                            dst_ub[i * W : i * W + tail_w, 0:CP],
                                            canvas[
                                                sri * WP + w0 : sri * WP + w0 + tail_w,
                                                0:CP,
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            dst_ub[i * W : i * W + Wc, 0:CP],
                                            canvas[
                                                sri * WP + w0 : sri * WP + w0 + Wc,
                                                0:CP,
                                            ],
                                        )
                                if wblk == n_wc - 1:
                                    # zero-fill slot 0 (w=-1) and the w-edge
                                    # slots (zero_ub pre-filled in the prologue)
                                    for i in T.serial(kh):
                                        sri = (n * HP + h0 + i + 1) * DP + d + 1
                                        T.copy(
                                            zero_ub[0:1, 0:CP],
                                            canvas[sri * WP : sri * WP + 1, 0:CP],
                                        )
                                        T.copy(
                                            zero_ub[1:P, 0:CP],
                                            canvas[
                                                sri * WP + W + 1 : sri * WP + W + P,
                                                0:CP,
                                            ],
                                        )
                        else:
                            for i in T.serial(kh):
                                sri = (n * HP + h0 + i + 1) * DP + d + 1
                                if wblk == n_wc - 1:
                                    T.copy(
                                        dst_ub[i * W : i * W + tail_w, 0:CP],
                                        canvas[
                                            sri * WP + w0 : sri * WP + w0 + tail_w,
                                            0:CP,
                                        ],
                                    )
                                else:
                                    T.copy(
                                        dst_ub[i * W : i * W + Wc, 0:CP],
                                        canvas[
                                            sri * WP + w0 : sri * WP + w0 + Wc,
                                            0:CP,
                                        ],
                                    )
                            if wblk == n_wc - 1:
                                # zero-fill slot 0 (w=-1) and the w-edge
                                # slots (zero_ub pre-filled in the prologue)
                                for i in T.serial(kh):
                                    sri = (n * HP + h0 + i + 1) * DP + d + 1
                                    T.copy(
                                        zero_ub[0:1, 0:CP],
                                        canvas[sri * WP : sri * WP + 1, 0:CP],
                                    )
                                    T.copy(
                                        zero_ub[1:P, 0:CP],
                                        canvas[
                                            sri * WP + W + 1 : sri * WP + W + P,
                                            0:CP,
                                        ],
                                    )
                            # (no trailing barrier: the next task's merged
                            # leading barrier fences these writes)
                # =============== loop 2: zero-fill tasks ===============
                for t in T.serial(pad_per_core):
                    pb = cid * pad_per_core + t
                    if pb < pad_total:
                        row_chunk = pb // n_chunks
                        chunk = pb % n_chunks
                        n = row_chunk // pad_rows_per_n
                        q = row_chunk % pad_rows_per_n
                        tq = q - hpad_rows
                        h = tq // P
                        which = tq % P
                        p_idx = q // DP
                        srow = T.if_then_else(
                            q < hpad_rows,
                            T.if_then_else(
                                p_idx == 0,
                                n * HP * DP + (q % DP),
                                (n * HP + H + p_idx) * DP + (q % DP),
                            ),
                            T.if_then_else(
                                which == 0,
                                (n * HP + h + 1) * DP,
                                (n * HP + h + 1) * DP + D + which,
                            ),
                        )
                        c0 = chunk * Z_ROWS
                        # the [N*HP*DP*WP, CP] view has no per-super-row bound:
                        # clamp the last chunk to WP slots or it would spill
                        # zeroes into the next super-row (3D-view clipping no
                        # longer applies)
                        # PERF-r2-#3: zero_ub is read-only after the prologue
                        # fill and every task writes a disjoint canvas region,
                        # so the per-task fill + 3 barriers collapse to a single
                        # MTE3 copy.
                        if chunk == n_chunks - 1:
                            T.copy(
                                zero_ub[0:z_tail, 0:CP],
                                canvas[
                                    srow * WP + c0 : srow * WP + c0 + z_tail,
                                    0:CP,
                                ],
                            )
                        else:
                            T.copy(
                                zero_ub[0:Z_ROWS, 0:CP],
                                canvas[
                                    srow * WP + c0 : srow * WP + c0 + Z_ROWS,
                                    0:CP,
                                ],
                            )

                # =============== loop 3: otab blocks ===============
                for t in T.serial(ot_per_core):
                    b = cid * ot_per_core + t
                    if b < ot_total:
                        n = b // nblk
                        blk = b % nblk
                        p0 = n * DOUT + blk * BLK_C
                        # PERF-r2-#3: issue the g_ub load first (its previous V
                        # readers were drained by the previous block's V->MTE3
                        # barrier), then one merged barrier (g_ub ready + the
                        # previous block's MTE3 reads of base/w_k done).
                        T.copy(
                            g2d[p0 * 3 : p0 * 3 + BLK_C * 3],
                            g_ub,
                            pad_value=0.0,
                        )
                        T.barrier_all()
                        if is_f16:
                            T.tile.cast(g_f32, g_ub, "CAST_NONE", BLK_C * 3)
                            T.tile.gather(tw, g_f32, offw_u, 0)
                            T.tile.gather(th, g_f32, offh_u, 0)
                            T.tile.gather(td, g_f32, offd_u, 0)
                        else:
                            T.tile.gather(tw, g_ub, offw_u, 0)
                            T.tile.gather(th, g_ub, offh_u, 0)
                            T.tile.gather(td, g_ub, offd_u, 0)

                        # ---- per-axis pipelines (inlined: the script parser
                        # silently skips void python helper calls that emit
                        # TIR statements) ----
                        # axis 0: w
                        if ac:
                            T.tile.add(cv, tw, 1.0)
                            T.tile.mul(cv, cv, 0.5)
                            T.tile.mul(cv, cv, Wm1f)
                        else:
                            T.tile.add(cv, tw, 1.0)
                            T.tile.mul(cv, cv, Wf)
                            T.tile.add(cv, cv, -1.0)
                            T.tile.mul(cv, cv, 0.5)
                        if is_border:
                            T.tile.clamp(cv, cv, 0.0, Wm1f, BLK_C)
                        if is_refl:
                            T.tile.add(dv, cv, -rw[0])
                            T.tile.abs(dv, dv)
                            T.tile.div(cv, dv, hw_vec)
                            T.tile.cast(i0v, cv, "CAST_FLOOR", BLK_C)
                            T.tile.cast(cv, i0v, "CAST_NONE", BLK_C)
                            T.tile.mul(ev, cv, rw[1])
                            T.tile.sub(ev, dv, ev)
                            T.tile.bitwise_rshift(iw, i0v, 1)
                            T.tile.bitwise_lshift(iw, iw, 1)
                            T.tile.sub(iw, i0v, iw)
                            T.tile.cast(ofv, iw, "CAST_NONE", BLK_C)
                            T.tile.mul(t3v, ev, -2.0)
                            T.tile.add(t3v, t3v, rw[1])
                            T.tile.mul(t3v, t3v, ofv)
                            T.tile.add(cv, t3v, ev)
                            T.tile.add(cv, cv, rw[0])
                            T.tile.clamp(cv, cv, 0.0, Wm1f, BLK_C)
                        T.tile.cast(i0v, cv, "CAST_FLOOR", BLK_C)
                        if is_bilinear:
                            T.tile.cast(ev, i0v, "CAST_NONE", BLK_C)
                            T.tile.sub(fw, cv, ev)
                            T.tile.sub(w0w, one, fw)
                            T.tile.clamp(i0w, i0v, -1, W, BLK_C)
                            T.tile.add(iw, i0v, 1)
                            T.tile.bitwise_rshift(iw, iw, 31)
                            T.tile.mul(iw, iw, -(W + 1))
                            T.tile.add(i0w, i0w, iw)
                        else:
                            T.tile.round(cv, cv, BLK_C)
                            T.tile.cast(i0v, cv, "CAST_TRUNC", BLK_C)
                            T.tile.clamp(i0w, i0v, -1, W, BLK_C)
                        # axis 1: h
                        if ac:
                            T.tile.add(cv, th, 1.0)
                            T.tile.mul(cv, cv, 0.5)
                            T.tile.mul(cv, cv, Hm1f)
                        else:
                            T.tile.add(cv, th, 1.0)
                            T.tile.mul(cv, cv, Hf)
                            T.tile.add(cv, cv, -1.0)
                            T.tile.mul(cv, cv, 0.5)
                        if is_border:
                            T.tile.clamp(cv, cv, 0.0, Hm1f, BLK_C)
                        if is_refl:
                            T.tile.add(dv, cv, -rh[0])
                            T.tile.abs(dv, dv)
                            T.tile.div(cv, dv, hh_vec)
                            T.tile.cast(i0v, cv, "CAST_FLOOR", BLK_C)
                            T.tile.cast(cv, i0v, "CAST_NONE", BLK_C)
                            T.tile.mul(ev, cv, rh[1])
                            T.tile.sub(ev, dv, ev)
                            T.tile.bitwise_rshift(iw, i0v, 1)
                            T.tile.bitwise_lshift(iw, iw, 1)
                            T.tile.sub(iw, i0v, iw)
                            T.tile.cast(ofv, iw, "CAST_NONE", BLK_C)
                            T.tile.mul(t3v, ev, -2.0)
                            T.tile.add(t3v, t3v, rh[1])
                            T.tile.mul(t3v, t3v, ofv)
                            T.tile.add(cv, t3v, ev)
                            T.tile.add(cv, cv, rh[0])
                            T.tile.clamp(cv, cv, 0.0, Hm1f, BLK_C)
                        T.tile.cast(i0v, cv, "CAST_FLOOR", BLK_C)
                        if is_bilinear:
                            T.tile.cast(ev, i0v, "CAST_NONE", BLK_C)
                            T.tile.sub(fh, cv, ev)
                            T.tile.sub(w0h, one, fh)
                            T.tile.clamp(i0h, i0v, -1, H, BLK_C)
                            T.tile.add(iw, i0v, 1)
                            T.tile.bitwise_rshift(iw, iw, 31)
                            T.tile.mul(iw, iw, -(H + 1))
                            T.tile.add(i0h, i0h, iw)
                        else:
                            T.tile.round(cv, cv, BLK_C)
                            T.tile.cast(i0v, cv, "CAST_TRUNC", BLK_C)
                            T.tile.clamp(i0h, i0v, -1, H, BLK_C)
                        # axis 2: d
                        if ac:
                            T.tile.add(cv, td, 1.0)
                            T.tile.mul(cv, cv, 0.5)
                            T.tile.mul(cv, cv, Dm1f)
                        else:
                            T.tile.add(cv, td, 1.0)
                            T.tile.mul(cv, cv, Df)
                            T.tile.add(cv, cv, -1.0)
                            T.tile.mul(cv, cv, 0.5)
                        if is_border:
                            T.tile.clamp(cv, cv, 0.0, Dm1f, BLK_C)
                        if is_refl:
                            T.tile.add(dv, cv, -rd[0])
                            T.tile.abs(dv, dv)
                            T.tile.div(cv, dv, hd_vec)
                            T.tile.cast(i0v, cv, "CAST_FLOOR", BLK_C)
                            T.tile.cast(cv, i0v, "CAST_NONE", BLK_C)
                            T.tile.mul(ev, cv, rd[1])
                            T.tile.sub(ev, dv, ev)
                            T.tile.bitwise_rshift(iw, i0v, 1)
                            T.tile.bitwise_lshift(iw, iw, 1)
                            T.tile.sub(iw, i0v, iw)
                            T.tile.cast(ofv, iw, "CAST_NONE", BLK_C)
                            T.tile.mul(t3v, ev, -2.0)
                            T.tile.add(t3v, t3v, rd[1])
                            T.tile.mul(t3v, t3v, ofv)
                            T.tile.add(cv, t3v, ev)
                            T.tile.add(cv, cv, rd[0])
                            T.tile.clamp(cv, cv, 0.0, Dm1f, BLK_C)
                        T.tile.cast(i0v, cv, "CAST_FLOOR", BLK_C)
                        if is_bilinear:
                            T.tile.cast(ev, i0v, "CAST_NONE", BLK_C)
                            T.tile.sub(fd, cv, ev)
                            T.tile.sub(w0d, one, fd)
                            T.tile.clamp(i0d, i0v, -1, D, BLK_C)
                            T.tile.add(iw, i0v, 1)
                            T.tile.bitwise_rshift(iw, iw, 31)
                            T.tile.mul(iw, iw, -(D + 1))
                            T.tile.add(i0d, i0d, iw)
                        else:
                            T.tile.round(cv, cv, BLK_C)
                            T.tile.cast(i0v, cv, "CAST_TRUNC", BLK_C)
                            T.tile.clamp(i0d, i0v, -1, D, BLK_C)

                        # base = ((HP + hc+1)*DP + dc+1)*ROWSTRIDE + (wc+1)*CP
                        # (batch-RELATIVE: the per-batch offset n*HP*DP*ROWSTRIDE
                        # is added by Kernel 2's SP as a TIR scalar -- any
                        # cid-derived tile-op scalar would be int64-typed in the
                        # generated C++ and break AscendC Adds/Muls template
                        # deduction, while copy-index arithmetic handles int64)
                        T.tile.add(wcol, i0w, 1)
                        T.tile.mul(wcol, wcol, CP)
                        T.tile.add(rc, i0h, 1)
                        T.tile.mul(rc, rc, DP)
                        T.tile.add(rc, rc, i0d)
                        T.tile.add(rc, rc, 1)
                        T.tile.mul(base, rc, ROWSTRIDE)
                        T.tile.add(base, base, wcol)
                        if is_bilinear:
                            # 8 weights (wd*wh)*ww, rows follow the xv segment
                            # order s0=(h0,d0) s1=(h0,d1) s2=(h1,d0) s3=(h1,d1)
                            # with the w0/w1 slot innermost; the shared (wd*wh)
                            # product is finalized only AFTER both w0/w1 rows
                            # are derived from it
                            T.tile.mul(w_k[0, :], w0d, w0h)
                            T.tile.mul(w_k[1, :], w_k[0, :], fw)
                            T.tile.mul(w_k[0, :], w_k[0, :], w0w)
                            T.tile.mul(w_k[2, :], fd, w0h)
                            T.tile.mul(w_k[3, :], w_k[2, :], fw)
                            T.tile.mul(w_k[2, :], w_k[2, :], w0w)
                            T.tile.mul(w_k[4, :], w0d, fh)
                            T.tile.mul(w_k[5, :], w_k[4, :], fw)
                            T.tile.mul(w_k[4, :], w_k[4, :], w0w)
                            T.tile.mul(w_k[6, :], fd, fh)
                            T.tile.mul(w_k[7, :], w_k[6, :], fw)
                            T.tile.mul(w_k[6, :], w_k[6, :], w0w)
                        # PERF-r2-#3: V -> MTE3 (base/w_k ready for the otab/
                        # wtab writes; must stay barrier_all per the B2a
                        # dirty-gate result).
                        T.barrier_all()
                        if blk == nblk - 1:
                            T.copy(base[0:ot_tail], otab[p0 : p0 + ot_tail])
                            if is_bilinear:
                                T.copy(w_k[0, 0:ot_tail], wtab[0, p0 : p0 + ot_tail])
                                T.copy(w_k[1, 0:ot_tail], wtab[1, p0 : p0 + ot_tail])
                                T.copy(w_k[2, 0:ot_tail], wtab[2, p0 : p0 + ot_tail])
                                T.copy(w_k[3, 0:ot_tail], wtab[3, p0 : p0 + ot_tail])
                                T.copy(w_k[4, 0:ot_tail], wtab[4, p0 : p0 + ot_tail])
                                T.copy(w_k[5, 0:ot_tail], wtab[5, p0 : p0 + ot_tail])
                                T.copy(w_k[6, 0:ot_tail], wtab[6, p0 : p0 + ot_tail])
                                T.copy(w_k[7, 0:ot_tail], wtab[7, p0 : p0 + ot_tail])
                        else:
                            T.copy(base[0:BLK_C], otab[p0 : p0 + BLK_C])
                            if is_bilinear:
                                T.copy(w_k[0, 0:BLK_C], wtab[0, p0 : p0 + BLK_C])
                                T.copy(w_k[1, 0:BLK_C], wtab[1, p0 : p0 + BLK_C])
                                T.copy(w_k[2, 0:BLK_C], wtab[2, p0 : p0 + BLK_C])
                                T.copy(w_k[3, 0:BLK_C], wtab[3, p0 : p0 + BLK_C])
                                T.copy(w_k[4, 0:BLK_C], wtab[4, p0 : p0 + BLK_C])
                                T.copy(w_k[5, 0:BLK_C], wtab[5, p0 : p0 + BLK_C])
                                T.copy(w_k[6, 0:BLK_C], wtab[6, p0 : p0 + BLK_C])
                                T.copy(w_k[7, 0:BLK_C], wtab[7, p0 : p0 + BLK_C])
                        # (no trailing barrier: the next block's merged leading
                        # barrier fences these writes)

    return main


# ===========================================================================
# Kernel 2 (BP): fused block sampling -- bilinear block FMA / nearest copy
# ===========================================================================
@tilelang.jit(out_idx=[4], pass_configs=pass_configs)
def _gs3d_sample_bp(
    N,
    C,
    D,
    H,
    W,
    Do,
    Ho,
    Wo,
    C_pad,
    P,
    HP,
    DP,
    WP,
    ITN,
    wt_rows,
    wt_cols,
    interp,
    pad_mode,
    ac,
    dtype="float16",
):
    """g2d + canvas1d + otab -> y_out (N*C, DOUT).

    BP path: per ITN-position block, SP 1 GetValue + 4x1D dynamic-src copies
    (bilinear) or 1 copy (nearest), V block weight pipeline + transpose +
    8x mul_add_dst (bilinear) or pure transpose (nearest), 2D row-gap write.

    PERF-r3-#B (bilinear, budget-gated at trace time): lag-1 software
    pipeline.  slot t = [V(t-1) issue | L(t) | fence_mte2 | S(t) ->
    xv[t%2] | barrier_all | M(t-1) issue from y_t/acc[(t-1)%2]]; prologue =
    L(0)+fence+S(0)+barrier; epilogue = V(last)+barrier+M(last).
    Invariants (optimization_log [IMPL-#B]): (1) S(t) || V(t-1) via xv
    ping-pong; (2) M(t-1) || V(t) via y_t (fp16) / acc (fp32) ping-pong --
    M issues at slot end, V at next slot head, no barrier between; (3) the
    SP->V edge stays barrier_all (PIPE_ALL; #1b dirty-gate evidence); (4)
    w_k ping-pong: L(t) writes w_k[t%2] while V(t-1) reads w_k[(t-1)%2];
    (5) ot_ub single: S(t-1) is drained by the slot barrier before L(t)
    overwrites; (6) xv_t/w_bc/tmp and the fp16 acc are V-pipe-internal and
    single (V-pipe FIFO).  Barriers per block drop 2x barrier_all -> 1x
    (+ the unchanged mte2 fence).  The slot loop is 2x-unrolled so every
    ping-pong reference is a static buffer (the remainder slot and the
    epilogue parities are trace-time python constants).

    B' (pos-major FMA / column-slice mul_add_dst) was probed and is NOT
    implementable: the mul_add_dst codegen flattens column slices to
    gap-crossing flat ranges (NPU probe max_diff=2.1e1, 1984/2048 wrong)
    and the only correct k-major layout would double the SP copy count
    (~50ns/core/issue measured -> aggregate SP wall above today's serial
    total; see optimization_log [ORDER-CHECK] #B resume).  The V compute
    structure therefore stays channel-major (big transpose + row-slice
    FMA + axis-0 broadcast); the dbuf budget gate below accounts for the
    retained xv_t.
    """
    CP = C_pad
    DOUT = Do * Ho * Wo
    ROWSTRIDE = WP * CP
    blk_per_batch = (DOUT + ITN - 1) // ITN
    total = N * blk_per_batch
    GRID = min(GRID_N, max(total, 1))
    per_core = (total + GRID - 1) // GRID

    is_bilinear = interp == "bilinear"
    is_f16 = dtype == "float16"
    # precomputed python bools (no and/or/not inside the traced body)
    use_tmp = is_bilinear and is_f16
    is_nearest = not is_bilinear

    # ---- PERF-r3-#B trace-time budget gate (guide 2.2.1: double-buffer
    # only the MTE2-write / MTE3-read sides; V-pipe internals single). ----
    # fp16: ot + 2*xv + xv_t + acc + 2*w_k + w_bc + tmp + 2*y_t
    # fp32: ot + 2*xv + xv_t + 2*acc + 2*w_k + w_bc   (writeback reads acc)
    dbuf = False
    if is_bilinear:
        esz = 2 if is_f16 else 4
        usage = 4 * ITN  # ot_ub
        usage += 3 * ITN * 8 * CP * esz  # xv0 + xv1 + xv_t
        usage += 2 * 8 * ITN * 4  # w_k0 + w_k1
        if is_f16:
            usage += 3 * CP * ITN * 4  # acc + w_bc + tmp
            usage += 2 * CP * ITN * esz  # y_t0 + y_t1
        else:
            usage += 3 * CP * ITN * 4  # acc + acc1 + w_bc
        dbuf = usage <= _UB_BUDGET

    # pipeline shape constants (python; per_core >= 1 always)
    n_pairs = (per_core - 1) // 2
    has_rem = (per_core - 1) % 2 == 1  # one trailing odd slot
    ep_is_b = (per_core - 1) % 2 == 1  # epilogue V/M parity 1

    # alloc-shape selectors (precomputed for the traced body)
    alloc_xv1 = is_bilinear and dbuf
    alloc_wk1 = is_bilinear and dbuf
    # fp32-dbuf ping-pongs the accumulators themselves (writeback reads
    # acc directly, no y_t staging); its budget already counts acc+acc1.
    alloc_acc = is_bilinear
    alloc_acc1 = is_bilinear and dbuf and not is_f16
    alloc_yt0 = (is_bilinear and is_f16) or is_nearest
    alloc_yt1 = is_bilinear and is_f16 and dbuf

    @T.prim_func
    def main(
        g2d: T.Tensor((N * DOUT * 3,), dtype),  # type: ignore
        canvas1d: T.Tensor((N * HP * DP * WP * CP,), dtype),  # type: ignore
        otab: T.Tensor((N * DOUT,), "int32"),  # type: ignore
        wtab: T.Tensor((wt_rows, wt_cols), "float32"),  # type: ignore
        y_out: T.Tensor((N * C, DOUT), dtype),  # type: ignore
    ):
        with T.Kernel(GRID, is_npu=True) as (cid, vid):
            # all allocs top-level with conditional shapes (the script
            # parser forbids referencing buffers assigned inside a
            # conditional block from a later block -- rev3.1 token pattern)
            ot_ub = T.alloc_ub([ITN], "int32")
            xv0 = T.alloc_ub([ITN, 8 * CP] if is_bilinear else [1, 1], dtype)
            xv1 = T.alloc_ub([ITN, 8 * CP] if alloc_xv1 else [1, 1], dtype)
            xv_t = T.alloc_ub([8 * CP, ITN] if is_bilinear else [1, 1], dtype)
            w_k0 = T.alloc_ub([8, ITN] if is_bilinear else [1, 1], "float32")
            w_k1 = T.alloc_ub([8, ITN] if alloc_wk1 else [1, 1], "float32")
            w_bc = T.alloc_ub([CP, ITN] if is_bilinear else [1, 1], "float32")
            tmp = T.alloc_ub([CP, ITN] if use_tmp else [1], "float32")
            acc = T.alloc_ub([CP, ITN] if alloc_acc else [1, 1], "float32")
            acc1 = T.alloc_ub([CP, ITN] if alloc_acc1 else [1, 1], "float32")
            y_t0 = T.alloc_ub([CP, ITN] if alloc_yt0 else [1, 1], dtype)
            y_t1 = T.alloc_ub([CP, ITN] if alloc_yt1 else [1, 1], dtype)
            xv_n = T.alloc_ub([ITN, CP] if is_nearest else [1, 1], dtype)
            dupf_ub = T.alloc_ub([1], "int32")  # nearest dup-detect flag (#2)

            with T.Scope("V"):
                if is_bilinear:
                    if dbuf:
                        # ============= PERF-r3-#B: lag-1 pipeline =============
                        # ---- prologue: L(0) + fence + S(0) + barrier ----
                        bp0 = cid * per_core
                        if bp0 < total:
                            n0 = bp0 // blk_per_batch
                            blk0 = bp0 % blk_per_batch
                            p00 = n0 * DOUT + blk0 * ITN
                            nb0 = n0 * HP * DP * ROWSTRIDE
                            T.copy(otab[p00 : p00 + ITN], ot_ub, pad_value=0)
                            T.copy(
                                wtab[0, p00 : p00 + ITN],
                                w_k0[0, 0:ITN],
                                pad_value=0.0,
                            )
                            T.copy(
                                wtab[1, p00 : p00 + ITN],
                                w_k0[1, 0:ITN],
                                pad_value=0.0,
                            )
                            T.copy(
                                wtab[2, p00 : p00 + ITN],
                                w_k0[2, 0:ITN],
                                pad_value=0.0,
                            )
                            T.copy(
                                wtab[3, p00 : p00 + ITN],
                                w_k0[3, 0:ITN],
                                pad_value=0.0,
                            )
                            T.copy(
                                wtab[4, p00 : p00 + ITN],
                                w_k0[4, 0:ITN],
                                pad_value=0.0,
                            )
                            T.copy(
                                wtab[5, p00 : p00 + ITN],
                                w_k0[5, 0:ITN],
                                pad_value=0.0,
                            )
                            T.copy(
                                wtab[6, p00 : p00 + ITN],
                                w_k0[6, 0:ITN],
                                pad_value=0.0,
                            )
                            T.copy(
                                wtab[7, p00 : p00 + ITN],
                                w_k0[7, 0:ITN],
                                pad_value=0.0,
                            )
                            T.pipe_barrier("mte2")
                            for j in T.serial(ITN):
                                o = ot_ub[j] + nb0
                                T.copy(
                                    canvas1d[o : o + 2 * CP],
                                    xv0[j, 0 : 2 * CP],
                                )
                                T.copy(
                                    canvas1d[o + ROWSTRIDE : o + ROWSTRIDE + 2 * CP],
                                    xv0[j, 2 * CP : 4 * CP],
                                )
                                T.copy(
                                    canvas1d[o + DP * ROWSTRIDE : o + DP * ROWSTRIDE + 2 * CP],
                                    xv0[j, 4 * CP : 6 * CP],
                                )
                                T.copy(
                                    canvas1d[o + (DP + 1) * ROWSTRIDE : o + (DP + 1) * ROWSTRIDE + 2 * CP],
                                    xv0[j, 6 * CP : 8 * CP],
                                )
                            T.barrier_all()
                        # ---- main loop: 2x-unrolled slot pairs ----
                        # slot s odd  (A): V(s-1) from xv0/w_k0 -> y_t0/acc;
                        #                 L/S(s) -> w_k1/xv1; M(s-1) <- y_t0/acc
                        # slot s even (B): V(s-1) from xv1/w_k1 -> y_t1/acc1;
                        #                 L/S(s) -> w_k0/xv0; M(s-1) <- y_t1/acc1
                        if n_pairs > 0:
                            for i in T.serial(n_pairs):
                                # ---------- slot A: s = 2i+1 ----------
                                # (block params are hoisted out of the runtime
                                # if-blocks: the script parser scopes variables
                                # assigned inside a TIR conditional to that
                                # block -- sibling blocks cannot see them)
                                bpA = cid * per_core + 2 * i
                                btA = bpA + 1
                                nA = btA // blk_per_batch
                                blkA = btA % blk_per_batch
                                p0A = nA * DOUT + blkA * ITN
                                nbA = nA * HP * DP * ROWSTRIDE
                                nMA = bpA // blk_per_batch
                                blkMA = bpA % blk_per_batch
                                q0MA = blkMA * ITN
                                if bpA < total:
                                    # V(2i): transpose + block FMA (issue only)
                                    T.tile.transpose(xv_t, xv0)
                                    if is_f16:
                                        T.tile.fill(acc, 0.0)
                                        for k in T.serial(8):
                                            T.tile.broadcast(w_bc, w_k0[k, :], 0)
                                            T.tile.cast(
                                                tmp,
                                                xv_t[k * CP : (k + 1) * CP, :],
                                                "CAST_NONE",
                                                CP * ITN,
                                            )
                                            T.tile.mul_add_dst(acc, tmp, w_bc)
                                        T.tile.cast(y_t0, acc, "CAST_RINT", CP * ITN)
                                    else:
                                        T.tile.fill(acc, 0.0)
                                        for k in T.serial(8):
                                            T.tile.broadcast(w_bc, w_k0[k, :], 0)
                                            T.tile.mul_add_dst(
                                                acc,
                                                xv_t[k * CP : (k + 1) * CP, :],
                                                w_bc,
                                            )
                                if btA < total:
                                    T.copy(
                                        otab[p0A : p0A + ITN],
                                        ot_ub,
                                        pad_value=0,
                                    )
                                    T.copy(
                                        wtab[0, p0A : p0A + ITN],
                                        w_k1[0, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[1, p0A : p0A + ITN],
                                        w_k1[1, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[2, p0A : p0A + ITN],
                                        w_k1[2, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[3, p0A : p0A + ITN],
                                        w_k1[3, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[4, p0A : p0A + ITN],
                                        w_k1[4, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[5, p0A : p0A + ITN],
                                        w_k1[5, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[6, p0A : p0A + ITN],
                                        w_k1[6, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[7, p0A : p0A + ITN],
                                        w_k1[7, 0:ITN],
                                        pad_value=0.0,
                                    )
                                T.pipe_barrier("mte2")
                                if btA < total:
                                    for j in T.serial(ITN):
                                        o = ot_ub[j] + nbA
                                        T.copy(
                                            canvas1d[o : o + 2 * CP],
                                            xv1[j, 0 : 2 * CP],
                                        )
                                        T.copy(
                                            canvas1d[o + ROWSTRIDE : o + ROWSTRIDE + 2 * CP],
                                            xv1[j, 2 * CP : 4 * CP],
                                        )
                                        T.copy(
                                            canvas1d[o + DP * ROWSTRIDE : o + DP * ROWSTRIDE + 2 * CP],
                                            xv1[j, 4 * CP : 6 * CP],
                                        )
                                        T.copy(
                                            canvas1d[o + (DP + 1) * ROWSTRIDE : o + (DP + 1) * ROWSTRIDE + 2 * CP],
                                            xv1[j, 6 * CP : 8 * CP],
                                        )
                                T.barrier_all()
                                if bpA < total:
                                    if is_f16:
                                        T.copy(
                                            y_t0[0:C, 0:ITN],
                                            y_out[
                                                nMA * C : nMA * C + C,
                                                q0MA : q0MA + ITN,
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            acc[0:C, 0:ITN],
                                            y_out[
                                                nMA * C : nMA * C + C,
                                                q0MA : q0MA + ITN,
                                            ],
                                        )
                                # ---------- slot B: s = 2i+2 ----------
                                bpB = bpA + 1
                                btB = bpB + 1
                                nB = btB // blk_per_batch
                                blkB = btB % blk_per_batch
                                p0B = nB * DOUT + blkB * ITN
                                nbB = nB * HP * DP * ROWSTRIDE
                                nMB = bpB // blk_per_batch
                                blkMB = bpB % blk_per_batch
                                q0MB = blkMB * ITN
                                if bpB < total:
                                    T.tile.transpose(xv_t, xv1)
                                    if is_f16:
                                        T.tile.fill(acc, 0.0)
                                        for k in T.serial(8):
                                            T.tile.broadcast(w_bc, w_k1[k, :], 0)
                                            T.tile.cast(
                                                tmp,
                                                xv_t[k * CP : (k + 1) * CP, :],
                                                "CAST_NONE",
                                                CP * ITN,
                                            )
                                            T.tile.mul_add_dst(acc, tmp, w_bc)
                                        T.tile.cast(y_t1, acc, "CAST_RINT", CP * ITN)
                                    else:
                                        T.tile.fill(acc1, 0.0)
                                        for k in T.serial(8):
                                            T.tile.broadcast(w_bc, w_k1[k, :], 0)
                                            T.tile.mul_add_dst(
                                                acc1,
                                                xv_t[k * CP : (k + 1) * CP, :],
                                                w_bc,
                                            )
                                if btB < total:
                                    T.copy(
                                        otab[p0B : p0B + ITN],
                                        ot_ub,
                                        pad_value=0,
                                    )
                                    T.copy(
                                        wtab[0, p0B : p0B + ITN],
                                        w_k0[0, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[1, p0B : p0B + ITN],
                                        w_k0[1, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[2, p0B : p0B + ITN],
                                        w_k0[2, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[3, p0B : p0B + ITN],
                                        w_k0[3, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[4, p0B : p0B + ITN],
                                        w_k0[4, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[5, p0B : p0B + ITN],
                                        w_k0[5, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[6, p0B : p0B + ITN],
                                        w_k0[6, 0:ITN],
                                        pad_value=0.0,
                                    )
                                    T.copy(
                                        wtab[7, p0B : p0B + ITN],
                                        w_k0[7, 0:ITN],
                                        pad_value=0.0,
                                    )
                                T.pipe_barrier("mte2")
                                if btB < total:
                                    for j in T.serial(ITN):
                                        o = ot_ub[j] + nbB
                                        T.copy(
                                            canvas1d[o : o + 2 * CP],
                                            xv0[j, 0 : 2 * CP],
                                        )
                                        T.copy(
                                            canvas1d[o + ROWSTRIDE : o + ROWSTRIDE + 2 * CP],
                                            xv0[j, 2 * CP : 4 * CP],
                                        )
                                        T.copy(
                                            canvas1d[o + DP * ROWSTRIDE : o + DP * ROWSTRIDE + 2 * CP],
                                            xv0[j, 4 * CP : 6 * CP],
                                        )
                                        T.copy(
                                            canvas1d[o + (DP + 1) * ROWSTRIDE : o + (DP + 1) * ROWSTRIDE + 2 * CP],
                                            xv0[j, 6 * CP : 8 * CP],
                                        )
                                T.barrier_all()
                                if bpB < total:
                                    if is_f16:
                                        T.copy(
                                            y_t1[0:C, 0:ITN],
                                            y_out[
                                                nMB * C : nMB * C + C,
                                                q0MB : q0MB + ITN,
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            acc1[0:C, 0:ITN],
                                            y_out[
                                                nMB * C : nMB * C + C,
                                                q0MB : q0MB + ITN,
                                            ],
                                        )
                        # ---- remainder slot (per_core even): s = per_core-1,
                        # odd -> A-shape: V(per_core-2) par 0, L/S par 1 ----
                        if has_rem:
                            bpR = cid * per_core + (per_core - 2)
                            btR = bpR + 1
                            nR = btR // blk_per_batch
                            blkR = btR % blk_per_batch
                            p0R = nR * DOUT + blkR * ITN
                            nbR = nR * HP * DP * ROWSTRIDE
                            nMR = bpR // blk_per_batch
                            blkMR = bpR % blk_per_batch
                            q0MR = blkMR * ITN
                            if bpR < total:
                                T.tile.transpose(xv_t, xv0)
                                if is_f16:
                                    T.tile.fill(acc, 0.0)
                                    for k in T.serial(8):
                                        T.tile.broadcast(w_bc, w_k0[k, :], 0)
                                        T.tile.cast(
                                            tmp,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            "CAST_NONE",
                                            CP * ITN,
                                        )
                                        T.tile.mul_add_dst(acc, tmp, w_bc)
                                    T.tile.cast(y_t0, acc, "CAST_RINT", CP * ITN)
                                else:
                                    T.tile.fill(acc, 0.0)
                                    for k in T.serial(8):
                                        T.tile.broadcast(w_bc, w_k0[k, :], 0)
                                        T.tile.mul_add_dst(
                                            acc,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            w_bc,
                                        )
                            if btR < total:
                                T.copy(
                                    otab[p0R : p0R + ITN],
                                    ot_ub,
                                    pad_value=0,
                                )
                                T.copy(
                                    wtab[0, p0R : p0R + ITN],
                                    w_k1[0, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[1, p0R : p0R + ITN],
                                    w_k1[1, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[2, p0R : p0R + ITN],
                                    w_k1[2, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[3, p0R : p0R + ITN],
                                    w_k1[3, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[4, p0R : p0R + ITN],
                                    w_k1[4, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[5, p0R : p0R + ITN],
                                    w_k1[5, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[6, p0R : p0R + ITN],
                                    w_k1[6, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[7, p0R : p0R + ITN],
                                    w_k1[7, 0:ITN],
                                    pad_value=0.0,
                                )
                            T.pipe_barrier("mte2")
                            if btR < total:
                                for j in T.serial(ITN):
                                    o = ot_ub[j] + nbR
                                    T.copy(
                                        canvas1d[o : o + 2 * CP],
                                        xv1[j, 0 : 2 * CP],
                                    )
                                    T.copy(
                                        canvas1d[o + ROWSTRIDE : o + ROWSTRIDE + 2 * CP],
                                        xv1[j, 2 * CP : 4 * CP],
                                    )
                                    T.copy(
                                        canvas1d[o + DP * ROWSTRIDE : o + DP * ROWSTRIDE + 2 * CP],
                                        xv1[j, 4 * CP : 6 * CP],
                                    )
                                    T.copy(
                                        canvas1d[o + (DP + 1) * ROWSTRIDE : o + (DP + 1) * ROWSTRIDE + 2 * CP],
                                        xv1[j, 6 * CP : 8 * CP],
                                    )
                            T.barrier_all()
                            if bpR < total:
                                if is_f16:
                                    T.copy(
                                        y_t0[0:C, 0:ITN],
                                        y_out[
                                            nMR * C : nMR * C + C,
                                            q0MR : q0MR + ITN,
                                        ],
                                    )
                                else:
                                    T.copy(
                                        acc[0:C, 0:ITN],
                                        y_out[
                                            nMR * C : nMR * C + C,
                                            q0MR : q0MR + ITN,
                                        ],
                                    )
                        # ---- epilogue: V(last) + barrier + M(last) ----
                        bl = cid * per_core + (per_core - 1)
                        nME = bl // blk_per_batch
                        blkME = bl % blk_per_batch
                        q0ME = blkME * ITN
                        if bl < total:
                            if ep_is_b:
                                T.tile.transpose(xv_t, xv1)
                                if is_f16:
                                    T.tile.fill(acc, 0.0)
                                    for k in T.serial(8):
                                        T.tile.broadcast(w_bc, w_k1[k, :], 0)
                                        T.tile.cast(
                                            tmp,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            "CAST_NONE",
                                            CP * ITN,
                                        )
                                        T.tile.mul_add_dst(acc, tmp, w_bc)
                                    T.tile.cast(y_t1, acc, "CAST_RINT", CP * ITN)
                                else:
                                    T.tile.fill(acc1, 0.0)
                                    for k in T.serial(8):
                                        T.tile.broadcast(w_bc, w_k1[k, :], 0)
                                        T.tile.mul_add_dst(
                                            acc1,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            w_bc,
                                        )
                            else:
                                T.tile.transpose(xv_t, xv0)
                                if is_f16:
                                    T.tile.fill(acc, 0.0)
                                    for k in T.serial(8):
                                        T.tile.broadcast(w_bc, w_k0[k, :], 0)
                                        T.tile.cast(
                                            tmp,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            "CAST_NONE",
                                            CP * ITN,
                                        )
                                        T.tile.mul_add_dst(acc, tmp, w_bc)
                                    T.tile.cast(y_t0, acc, "CAST_RINT", CP * ITN)
                                else:
                                    T.tile.fill(acc, 0.0)
                                    for k in T.serial(8):
                                        T.tile.broadcast(w_bc, w_k0[k, :], 0)
                                        T.tile.mul_add_dst(
                                            acc,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            w_bc,
                                        )
                            T.barrier_all()
                            if ep_is_b:
                                if is_f16:
                                    T.copy(
                                        y_t1[0:C, 0:ITN],
                                        y_out[
                                            nME * C : nME * C + C,
                                            q0ME : q0ME + ITN,
                                        ],
                                    )
                                else:
                                    T.copy(
                                        acc1[0:C, 0:ITN],
                                        y_out[
                                            nME * C : nME * C + C,
                                            q0ME : q0ME + ITN,
                                        ],
                                    )
                            else:
                                if is_f16:
                                    T.copy(
                                        y_t0[0:C, 0:ITN],
                                        y_out[
                                            nME * C : nME * C + C,
                                            q0ME : q0ME + ITN,
                                        ],
                                    )
                                else:
                                    T.copy(
                                        acc[0:C, 0:ITN],
                                        y_out[
                                            nME * C : nME * C + C,
                                            q0ME : q0ME + ITN,
                                        ],
                                    )
                    else:
                        # ---- serial schedule (dbuf over budget; unchanged
                        # compute structure, single-buffered xv/w_k/y_t) ----
                        for t in T.serial(per_core):
                            b = cid * per_core + t
                            if b < total:
                                n = b // blk_per_batch
                                blk = b % blk_per_batch
                                p0 = n * DOUT + blk * ITN
                                q0 = blk * ITN
                                nbase = n * HP * DP * ROWSTRIDE
                                T.copy(otab[p0 : p0 + ITN], ot_ub, pad_value=0)
                                T.copy(
                                    wtab[0, p0 : p0 + ITN],
                                    w_k0[0, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[1, p0 : p0 + ITN],
                                    w_k0[1, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[2, p0 : p0 + ITN],
                                    w_k0[2, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[3, p0 : p0 + ITN],
                                    w_k0[3, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[4, p0 : p0 + ITN],
                                    w_k0[4, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[5, p0 : p0 + ITN],
                                    w_k0[5, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[6, p0 : p0 + ITN],
                                    w_k0[6, 0:ITN],
                                    pad_value=0.0,
                                )
                                T.copy(
                                    wtab[7, p0 : p0 + ITN],
                                    w_k0[7, 0:ITN],
                                    pad_value=0.0,
                                )
                                # PERF-r2-#1c: leading targeted fence (loads->SP,
                                # MTE2-only drain): the previous iteration's MTE3
                                # y writeback keeps executing through this fence
                                # and overlaps the SP copy-issue loop (it is
                                # drained by the post-SP barrier_all below, which
                                # also fences the acc/y_t buffer return). BISECT
                                # result: the trailing V->MTE3 edge must stay
                                # barrier_all (pipe_barrier("v") FAILED the dirty
                                # gate -- see optimization_log
                                # [RESULT-#1]/bisect B2a).
                                T.pipe_barrier("mte2")
                                for j in T.serial(ITN):
                                    o = ot_ub[j] + nbase
                                    T.copy(
                                        canvas1d[o : o + 2 * CP],
                                        xv0[j, 0 : 2 * CP],
                                    )
                                    T.copy(
                                        canvas1d[o + ROWSTRIDE : o + ROWSTRIDE + 2 * CP],
                                        xv0[j, 2 * CP : 4 * CP],
                                    )
                                    T.copy(
                                        canvas1d[o + DP * ROWSTRIDE : o + DP * ROWSTRIDE + 2 * CP],
                                        xv0[j, 4 * CP : 6 * CP],
                                    )
                                    T.copy(
                                        canvas1d[o + (DP + 1) * ROWSTRIDE : o + (DP + 1) * ROWSTRIDE + 2 * CP],
                                        xv0[j, 6 * CP : 8 * CP],
                                    )
                                # PERF-r2-#1b: SP-issued dynamic copies -> V MUST
                                # use barrier_all (PIPE_ALL drain): the
                                # pure-targeted pipe_barrier("mte2") variant
                                # FAILED the dirty-memory gate (see optimization_
                                # log [RESULT-#1]) -- the SP-emitted copies are
                                # not reliably visible to a PIPE_MTE2 marker
                                # (same class as rev2 bug 11).  This full drain
                                # also serves as the buffer-return fence for the
                                # previous iteration's y writeback (MTE3), which
                                # has been overlapping this SP loop since the
                                # leading fence stopped draining MTE3.
                                T.barrier_all()
                                # ---- V: transpose + block FMA ----
                                T.tile.transpose(xv_t, xv0)
                                T.tile.fill(acc, 0.0)
                                for k in T.serial(8):
                                    T.tile.broadcast(w_bc, w_k0[k, :], 0)
                                    if is_f16:
                                        T.tile.cast(
                                            tmp,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            "CAST_NONE",
                                            CP * ITN,
                                        )
                                        T.tile.mul_add_dst(acc, tmp, w_bc)
                                    else:
                                        T.tile.mul_add_dst(
                                            acc,
                                            xv_t[k * CP : (k + 1) * CP, :],
                                            w_bc,
                                        )
                                if is_f16:
                                    T.tile.cast(y_t0, acc, "CAST_RINT", CP * ITN)
                                # BISECT-B2b/#1c: trailing fence stays barrier_all
                                # (pipe_barrier("v") cannot order the MTE3 y
                                # writeback after V on dav-2201 -- dirty-gate
                                # FAIL).
                                T.barrier_all()  # y_t0/acc ready -> MTE3
                                if is_f16:
                                    T.copy(
                                        y_t0[0:C, 0:ITN],
                                        y_out[n * C : n * C + C, q0 : q0 + ITN],
                                    )
                                else:
                                    T.copy(
                                        acc[0:C, 0:ITN],
                                        y_out[n * C : n * C + C, q0 : q0 + ITN],
                                    )
                        # (no trailing barrier: kernel end fences the last
                        # writeback)
                else:
                    # ---- nearest: 1 copy/position, transpose, write ----
                    for t in T.serial(per_core):
                        b = cid * per_core + t
                        if b < total:
                            n = b // blk_per_batch
                            blk = b % blk_per_batch
                            p0 = n * DOUT + blk * ITN  # global position
                            q0 = blk * ITN  # batch-local position
                            nbase = n * HP * DP * ROWSTRIDE
                            T.copy(otab[p0 : p0 + ITN], ot_ub, pad_value=0)
                            T.pipe_barrier("mte2")  # ot load done -> SP
                            # PERF-r2-#2 (v2): two-phase run-length dedup. Phase
                            # 1 issues GM copies ONLY for run heads (consecutive
                            # equal canvas bases are skipped); the post-SP
                            # barrier_all fences every GM copy; phase 2 then
                            # fills duplicate rows via UB->UB copies reading
                            # COMPLETE rows (v1 filled them inside the SP loop
                            # and raced the head's in-flight GM copy -- dirty
                            # gate FAIL, see optimization_log [RESULT-#2]).
                            # Rationale: degenerate grids (all-zero grid case)
                            # make every position sample ONE canvas slot and 48
                            # cores issuing same-address GM dynamic copies
                            # serialize catastrophically (~1.7us core-time/copy
                            # vs ~30-50ns normal, msprof-measured). UB->UB row
                            # copies are bit-exact and off the contended GM path.
                            o0 = ot_ub[0] + nbase
                            T.copy(canvas1d[o0 : o0 + CP], xv_n[0, 0:CP])
                            dupf_ub[0] = 0
                            for j in T.serial(1, ITN):
                                o = ot_ub[j] + nbase
                                op = ot_ub[j - 1] + nbase
                                if o != op:
                                    T.copy(
                                        canvas1d[o : o + CP],
                                        xv_n[j, 0:CP],
                                    )
                                else:
                                    dupf_ub[0] = 1
                            # PERF-r2-#1b: SP-emitted copies -> V need PIPE_ALL
                            # (see bilinear path note); doubles as the y_t0
                            # buffer-return fence.
                            T.barrier_all()
                            # phase 2 (only when this block has duplicates, so
                            # clean random-grid blocks skip the whole loop):
                            # duplicate-row fill (chains read xv_n[j-1] written
                            # earlier in THIS loop -- UB->UB copies are
                            # FIFO-ordered among themselves; whole-block chains
                            # verified exact on the W=4001 clamped-grid case).
                            if dupf_ub[0] == 1:
                                for j in T.serial(1, ITN):
                                    o = ot_ub[j] + nbase
                                    op = ot_ub[j - 1] + nbase
                                    if o == op:
                                        T.copy(
                                            xv_n[j - 1, 0:CP],
                                            xv_n[j, 0:CP],
                                        )
                            T.barrier_all()
                            T.tile.transpose(y_t0, xv_n)
                            T.barrier_all()  # y_t0 ready -> MTE3 (#1c: bar_v fails dirty gate)
                            T.copy(
                                y_t0[0:C, 0:ITN],
                                y_out[n * C : n * C + C, q0 : q0 + ITN],
                            )

    return main


# ===========================================================================
# Kernel 2 (PS): fused sampling with per-position scalar weights (big C_pad)
# ===========================================================================
@tilelang.jit(out_idx=[4], pass_configs=pass_configs)
def _gs3d_sample_ps(
    N,
    C,
    D,
    H,
    W,
    Do,
    Ho,
    Wo,
    C_pad,
    P,
    HP,
    DP,
    WP,
    ITN,
    wt_rows,
    wt_cols,
    interp,
    pad_mode,
    ac,
    dtype="float16",
):
    """PS path (bilinear, C_pad*esize over the BP budget): SP copies driven
    by otab; V accumulates per-position scalar weights computed inline from
    the grid block (rev3.1's online-verified scalar chain -- measured faster
    than wtab UB scalar reads on this path) with T.tile.axpy on [1, C_pad]
    rows, then one [ITN, C_pad] -> [C_pad, ITN] transpose for the
    write-back.  wtab is accepted for plumbing symmetry but unused.
    """
    CP = C_pad
    DOUT = Do * Ho * Wo
    ROWSTRIDE = WP * CP
    blk_per_batch = (DOUT + ITN - 1) // ITN
    total = N * blk_per_batch
    GRID = min(GRID_N, max(total, 1))
    per_core = (total + GRID - 1) // GRID
    ACC = "float32"
    is_f16 = dtype == "float16"

    Wf, Hf, Df = float(W), float(H), float(D)
    Wm1f, Hm1f, Dm1f = float(W - 1), float(H - 1), float(D - 1)
    if ac:
        rw = (0.0, Wm1f)
        rh = (0.0, Hm1f)
        rd = (0.0, Dm1f)
    else:
        rw = (-0.5, Wf)
        rh = (-0.5, Hf)
        rd = (-0.5, Df)

    # ---- scalar TIR helpers (rev3.1's online-verified chain, verbatim) ----
    def _floor(x):
        tr = T.cast(x, "int32")
        return tr - T.if_then_else(x < T.cast(tr, ACC), 1, 0)

    def _denorm(t, Sf, Sm1f):
        if ac:
            return (t + 1.0) * 0.5 * Sm1f
        return ((t + 1.0) * Sf - 1.0) * 0.5

    def _adjust(c, B0, hper, Sm1f):
        if pad_mode == "border":
            return T.max(0.0, T.min(c, Sm1f))
        if pad_mode == "reflection":
            d = T.max(c - B0, B0 - c)
            fl = _floor(d / hper)
            extra = d - T.cast(fl, ACC) * hper
            odd = fl - T.floordiv(fl, 2) * 2
            t3 = extra * -2.0
            t3 = t3 + hper
            t3 = t3 * T.cast(odd, ACC)
            refl = t3 + extra
            return T.max(0.0, T.min(refl + B0, Sm1f))
        return c

    def _axis_bil(t, S, Sf, Sm1f, B0, hper):
        # -> (frac, 1-frac) pure-fraction weights
        c = _adjust(_denorm(t, Sf, Sm1f), B0, hper, Sm1f)
        i0 = _floor(c)
        frac = c - T.cast(i0, ACC)
        return frac, 1.0 - frac

    @T.prim_func
    def main(
        g2d: T.Tensor((N * DOUT * 3,), dtype),  # type: ignore
        canvas1d: T.Tensor((N * HP * DP * WP * CP,), dtype),  # type: ignore
        otab: T.Tensor((N * DOUT,), "int32"),  # type: ignore
        wtab: T.Tensor((wt_rows, wt_cols), "float32"),  # type: ignore
        y_out: T.Tensor((N * C, DOUT), dtype),  # type: ignore
    ):
        with T.Kernel(GRID, is_npu=True) as (cid, vid):
            ot_ub = T.alloc_ub([ITN], "int32")
            g_ub = T.alloc_ub([ITN * 3], dtype)
            xv = T.alloc_ub([ITN, 8 * CP], dtype)
            acc = T.alloc_ub([ITN, CP], ACC)
            y_ub = T.alloc_ub([ITN, CP] if is_f16 else [1], dtype)
            y_t = T.alloc_ub([CP, ITN], dtype)
            tmp = T.alloc_ub([CP] if is_f16 else [1], ACC)

            with T.Scope("V"):
                for t in T.serial(per_core):
                    b = cid * per_core + t
                    if b < total:
                        n = b // blk_per_batch
                        blk = b % blk_per_batch
                        p0 = n * DOUT + blk * ITN
                        q0 = blk * ITN
                        nbase = n * HP * DP * ROWSTRIDE

                        T.copy(otab[p0 : p0 + ITN], ot_ub, pad_value=0)
                        T.copy(
                            g2d[p0 * 3 : p0 * 3 + ITN * 3],
                            g_ub,
                            pad_value=0.0,
                        )
                        # PERF-r2-#1: targeted fences (see bilinear path notes).
                        # loads (ot_ub + g_ub) done -> SP scalar weight chain
                        T.pipe_barrier("mte2")
                        for j in T.serial(ITN):
                            o = ot_ub[j] + nbase
                            T.copy(
                                canvas1d[o : o + 2 * CP],
                                xv[j, 0 : 2 * CP],
                            )
                            T.copy(
                                canvas1d[o + ROWSTRIDE : o + ROWSTRIDE + 2 * CP],
                                xv[j, 2 * CP : 4 * CP],
                            )
                            T.copy(
                                canvas1d[o + DP * ROWSTRIDE : o + DP * ROWSTRIDE + 2 * CP],
                                xv[j, 4 * CP : 6 * CP],
                            )
                            T.copy(
                                canvas1d[o + (DP + 1) * ROWSTRIDE : o + (DP + 1) * ROWSTRIDE + 2 * CP],
                                xv[j, 6 * CP : 8 * CP],
                            )
                        # PERF-r2-#1b: SP-emitted copies -> V need PIPE_ALL
                        # (see BP path note); doubles as the acc/y_ub/y_t
                        # buffer-return fence.
                        T.barrier_all()
                        # ---- V: per-position scalar-weight FMA (rev3.1 form);
                        # axpy term order follows the xv segment order
                        # s0=(h0,d0) s1=(h0,d1) s2=(h1,d0) s3=(h1,d1) with the
                        # w0/w1 slot innermost
                        T.tile.fill(acc, 0.0)
                        for j in T.serial(ITN):
                            tw = T.cast(g_ub[j * 3 + 0], ACC)
                            th = T.cast(g_ub[j * 3 + 1], ACC)
                            td = T.cast(g_ub[j * 3 + 2], ACC)
                            fw, w0w = _axis_bil(tw, W, Wf, Wm1f, rw[0], rw[1])
                            fh, w0h = _axis_bil(th, H, Hf, Hm1f, rh[0], rh[1])
                            fd, w0d = _axis_bil(td, D, Df, Dm1f, rd[0], rd[1])
                            if is_f16:
                                T.tile.cast(tmp, xv[j, 0:CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (w0d * w0h) * w0w)
                                T.tile.cast(tmp, xv[j, CP : 2 * CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (w0d * w0h) * fw)
                                T.tile.cast(tmp, xv[j, 2 * CP : 3 * CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (fd * w0h) * w0w)
                                T.tile.cast(tmp, xv[j, 3 * CP : 4 * CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (fd * w0h) * fw)
                                T.tile.cast(tmp, xv[j, 4 * CP : 5 * CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (w0d * fh) * w0w)
                                T.tile.cast(tmp, xv[j, 5 * CP : 6 * CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (w0d * fh) * fw)
                                T.tile.cast(tmp, xv[j, 6 * CP : 7 * CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (fd * fh) * w0w)
                                T.tile.cast(tmp, xv[j, 7 * CP : 8 * CP], "CAST_NONE", CP)
                                T.tile.axpy(acc[j : j + 1, :], tmp, (fd * fh) * fw)
                            else:
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, 0:CP],
                                    (w0d * w0h) * w0w,
                                )
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, CP : 2 * CP],
                                    (w0d * w0h) * fw,
                                )
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, 2 * CP : 3 * CP],
                                    (fd * w0h) * w0w,
                                )
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, 3 * CP : 4 * CP],
                                    (fd * w0h) * fw,
                                )
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, 4 * CP : 5 * CP],
                                    (w0d * fh) * w0w,
                                )
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, 5 * CP : 6 * CP],
                                    (w0d * fh) * fw,
                                )
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, 6 * CP : 7 * CP],
                                    (fd * fh) * w0w,
                                )
                                T.tile.axpy(
                                    acc[j : j + 1, :],
                                    xv[j, 7 * CP : 8 * CP],
                                    (fd * fh) * fw,
                                )
                        if is_f16:
                            T.tile.cast(y_ub, acc, "CAST_RINT", ITN * CP)
                            T.tile.transpose(y_t, y_ub)
                        else:
                            T.tile.transpose(y_t, acc)
                        T.barrier_all()  # y_t ready -> MTE3 (#1c: bar_v fails dirty gate)
                        T.copy(
                            y_t[0:C, 0:ITN],
                            y_out[n * C : n * C + C, q0 : q0 + ITN],
                        )

    return main


# ===========================================================================
# Tile parameter selection (pure Python integer arithmetic, JIT constants)
# ===========================================================================
def _stage1_ub_bytes(CP, esize, kW_a, z_rows, BLK_C, is_bilinear, is_f16):
    """Literal element bytes of the stage-1 kernel's explicit alloc_ub list.

    Mirrors the alloc block at the top of _gs3d_stage1 one line per buffer;
    the two must be kept in sync.  Element bytes only -- the compiler's
    per-buffer alignment padding is paid out of the _UB_BUDGET margin.
    """
    b = 2 * CP * kW_a * esize  # src_ub + dst_ub
    b += z_rows * CP * esize  # zero_ub
    b += BLK_C * 3 * esize  # g_ub
    b += BLK_C * 12 if is_f16 else 4  # g_f32 ([1] placeholder for fp32)
    b += (12 + 32 + 32 + 12) * BLK_C  # off*_u x3, f32 x8, i32 x8, period vecs x3
    b += 28 * BLK_C if is_bilinear else 28  # fw..one x7 ([1] placeholders otherwise)
    b += 8 * BLK_C * 4 if is_bilinear else 4  # w_k
    return b


def _ps_ub_bytes(CP, esize, ITN, is_f16):
    """Literal element bytes of the scalar-weight sampling kernel's alloc_ub
    list (mirrors _gs3d_sample_ps; keep in sync)."""
    b = 4 * ITN  # ot_ub
    b += ITN * 3 * esize  # g_ub
    b += ITN * 8 * CP * esize  # xv
    b += ITN * CP * 4  # acc
    b += ITN * CP * esize if is_f16 else esize  # y_ub ([1] placeholder otherwise)
    b += CP * ITN * esize  # y_t
    b += CP * 4 if is_f16 else 4  # tmp ([1] placeholder otherwise)
    return b


def _pick_tiles(N, C, D, H, W, Do, Ho, Wo, dtype_str, interp):
    esize = 2 if dtype_str == "float16" else 4
    is_f16 = dtype_str == "float16"
    CP = max(((C + 15) // 16) * 16, 16)
    P = 3 if interp == "bilinear" else 2
    HP, DP, WP = H + P, D + P, W + P
    DOUT = Do * Ho * Wo

    # ---- Kernel 1 transpose tile (<=64KB for src+dst, 16-aligned) ----
    # Wc is the per-h-row w-chunk width (valid width; over-read garbage
    # lands in transposed rows that are never written out -- rev3.1's
    # full-Wc-read precedent); Wc_a is the 16-aligned buffer width the
    # transpose template requires.
    # PERF-r2-#5: widen the chunk budget to 64KB when W needs multiple
    # chunks -- wide-W cases are GM round-trip latency bound per task
    # (c12: 5.2us/task measured), and doubling Wc halves the task count.
    # The byte budget is rounded DOWN to whole 16-column blocks so Wc_a can
    # never exceed it: rounding an unaligned budget up (33 -> 48 columns at
    # CP*esize = 1984B) inflated one transpose buffer from 64KB to 95KB and
    # pushed stage 1 past the UB limit for large C (fp32 x=[1,320,8,8,64]
    # died with an aicore exception on 910B3 before this gate existed).
    wc_budget = (32 * 1024) // (CP * esize)
    if wc_budget < W:
        wc_budget = (64 * 1024) // (CP * esize)
    wc_budget = max((wc_budget // 16) * 16, 16)
    Wc = min(W, max(wc_budget, 16))
    Wc_a = max(((Wc + 15) // 16) * 16, 16)
    n_wc = (W + Wc - 1) // Wc
    tail_w = W - (n_wc - 1) * Wc
    # h-batching: kh h-rows per transpose task (one [CP, kh*Wc_a] read +
    # one transpose + kh slot-row writes), amortizing per-task barriers;
    # the last partial batch falls back to single-row processing
    if n_wc == 1:
        kh = max(1, wc_budget // Wc_a)
    else:
        kh = 1
    nh = (H + kh - 1) // kh
    h_tail = H - (nh - 1) * kh  # h-rows in the last batch
    # PERF-r2-#5: the widened chunk doubles src+dst for multi-chunk W;
    # shrink the task-B vector pool (BLK_C) when the transpose buffers
    # grow past 48KB so the literal UB (192KB) still fits.
    kwa_bytes = kh * Wc_a * CP * esize
    BLK_C = 256 if kwa_bytes >= 48 * 1024 else 512
    z_rows = (16 * 1024) // (CP * esize)
    z_rows = max(min(z_rows, 256), P)
    # Kernel-1 UB gate: the transpose buffers, the zero slab and the task-B
    # vector pool are explicit alloc_ub buffers that the compiler lays out
    # back to back, so their literal sum must fit the planning budget.  The
    # 48KB heuristic above is not enough on its own (BLK_C=512 next to a
    # 48KB chunk, or the pre-gate roundup overshoot).  Shrink order: the
    # task-B pool 512 -> 256 (cheapest), then the h-batch factor, then the
    # w-chunk in 16-column steps -- kh is 1 whenever the chunk sits at the
    # widened budget, so narrowing it always shrinks the buffers.  A
    # narrower chunk only costs GM round trips, never correctness.
    while _stage1_ub_bytes(CP, esize, kh * Wc_a, z_rows, BLK_C, interp == "bilinear", is_f16) > _UB_BUDGET:
        if BLK_C > 256:
            BLK_C = 256
        elif kh > 1:
            kh -= 1
            nh = (H + kh - 1) // kh
            h_tail = H - (nh - 1) * kh
        elif Wc_a > 16:
            Wc_a -= 16
            Wc = Wc_a
            n_wc = (W + Wc - 1) // Wc
            tail_w = W - (n_wc - 1) * Wc
        else:
            raise ValueError(
                f"grid_sampler_3d: C={C} ({dtype_str}) needs more UB than the canvas builder can allocate ({_UB_BUDGET} B planning budget)"
            )

    # ---- Kernel 1 task B block (BLK_C set above, #5) ----
    nblk = (DOUT + BLK_C - 1) // BLK_C
    ot_tail = DOUT - (nblk - 1) * BLK_C

    # ---- Kernel 2 path + ITN ----
    if interp == "nearest":
        # nearest: xv_n [ITN,CP] + y_t [CP,ITN] + ot -- always tiny.
        # PERF-r2-#4a: prefer ITN=128 so the y writeback uses 256B rows
        # (measured 0.269TB/s row-gap form) instead of 64B rows; require
        # >= 2*GRID_N blocks so the ceil(blocks/48) imbalance stays <=1.5x
        # (54 blocks on 48 cores measured a 2:1 tail regression), else
        # keep 32.
        nblk128 = (DOUT + 127) // 128
        ITN = 128 if N * nblk128 >= 2 * GRID_N else 32
        use_bp = True
        return CP, P, HP, DP, WP, Wc, Wc_a, n_wc, tail_w, kh, nh, h_tail, z_rows, BLK_C, nblk, ot_tail, ITN, use_bp, 1, 1
    else:
        # BP literal budget: xv + xv_t + acc + w_bc (+tmp,y_t for fp16)
        def bp_bytes(itn):
            b = itn * CP * (16 * esize)  # xv + xv_t
            b += itn * CP * 4 * 2  # acc + w_bc
            if dtype_str == "float16":
                b += itn * CP * 4  # tmp
                b += itn * CP * esize  # y_t
            b += 8 * itn * 4  # w_k
            b += 16 * itn * 4  # weight-pipeline vectors
            b += itn * 3 * (esize + 4) + itn * 4 * 5  # g/ot/offsets
            return b

        ITN = 32
        if bp_bytes(32) <= _UB_BUDGET:
            ITN = 32
        elif bp_bytes(16) <= _UB_BUDGET:
            ITN = 16
        else:
            # (perf-r2 #4b REVERTED: BP@ITN=8 for C_pad=256 fp32 measured
            # 218ms vs PS 3.0ms -- the [8, 8*CP]=[8,2048] transpose hits a
            # pathological shape; PS exists precisely for this regime.)
            # PS is picked exactly when BP does not fit, and its own xv
            # [ITN, 8*CP] still grows with C_pad, so it needs the same
            # budget check: fp16 x=[1,512,4,4,64] (198.6KB literal) died
            # with an aicore exception on 910B3 before this gate existed.
            ITN = 16
            ps_bytes = _ps_ub_bytes(CP, esize, ITN, is_f16)
            if ps_bytes > _UB_BUDGET:
                raise ValueError(
                    f"grid_sampler_3d: C={C} ({dtype_str}) needs {ps_bytes} B of UB "
                    f"for the scalar-weight sampling path, over the {_UB_BUDGET} B "
                    "planning budget; the channel count is too large for this "
                    "implementation"
                )
            use_bp = False
            return CP, P, HP, DP, WP, Wc, Wc_a, n_wc, tail_w, kh, nh, h_tail, z_rows, BLK_C, nblk, ot_tail, ITN, False, 8, N * DOUT
        use_bp = True
    return CP, P, HP, DP, WP, Wc, Wc_a, n_wc, tail_w, kh, nh, h_tail, z_rows, BLK_C, nblk, ot_tail, ITN, use_bp, 8, N * DOUT


# ===========================================================================
# Host wrapper (metadata-only + kernel launches, CANN-Bench compliant)
# ===========================================================================
def grid_sampler_3d(
    x,
    grid,
    interpolation_mode="bilinear",
    padding_mode="zeros",
    align_corners=False,
):
    """grid_sampler_3d: 3D grid sampling with trilinear/nearest interpolation.

    Two TileLang kernels (canvas+otab / fused sampling).  Host performs
    metadata-only views and kernel launches.  No aclnn, no D2H, no host-side
    padding.
    """
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError(f"grid_sampler_3d: unsupported x dtype {x.dtype}")
    if x.ndim != 5:
        raise ValueError(f"grid_sampler_3d: x must be 5D, got {x.ndim}D")
    if grid.ndim != 5 or grid.shape[-1] != 3:
        raise ValueError(f"grid_sampler_3d: grid must be 5D with last dim 3, got {tuple(grid.shape)}")
    if grid.dtype != x.dtype:
        raise TypeError("grid_sampler_3d: x and grid dtype must match")
    if grid.shape[0] != x.shape[0]:
        raise ValueError("grid_sampler_3d: batch dims of x and grid must match")
    if interpolation_mode not in ("bilinear", "nearest"):
        raise ValueError(f"grid_sampler_3d: unsupported interpolation_mode '{interpolation_mode}'")
    if padding_mode not in ("zeros", "border", "reflection"):
        raise ValueError(f"grid_sampler_3d: unsupported padding_mode '{padding_mode}'")
    if not x.is_contiguous():
        raise ValueError("grid_sampler_3d: x must be contiguous")
    if not grid.is_contiguous():
        raise ValueError("grid_sampler_3d: grid must be contiguous")

    N, C, D, H, W = x.shape
    Do, Ho, Wo = grid.shape[1], grid.shape[2], grid.shape[3]
    dtype_str = "float16" if x.dtype == torch.float16 else "float32"

    (CP, P, HP, DP, WP, Wc, Wc_a, n_wc, tail_w, kh, nh, h_tail, z_rows, BLK_C, nblk, ot_tail, ITN, use_bp, wt_rows, wt_cols) = _pick_tiles(
        N, C, D, H, W, Do, Ho, Wo, dtype_str, interpolation_mode
    )

    # ---- Kernel 1 (canvas + otab) ----
    key_a = ("a", dtype_str, N, C, D, H, W, CP, P, interpolation_mode, padding_mode, bool(align_corners))
    if key_a not in _kernel_cache:
        _kernel_cache[key_a] = _gs3d_stage1(
            N,
            C,
            D,
            H,
            W,
            Do,
            Ho,
            Wo,
            CP,
            P,
            HP,
            DP,
            WP,
            Wc,
            Wc_a,
            n_wc,
            tail_w,
            kh,
            nh,
            h_tail,
            z_rows,
            BLK_C,
            nblk,
            ot_tail,
            wt_rows,
            wt_cols,
            interpolation_mode,
            padding_mode,
            bool(align_corners),
            dtype=dtype_str,
        )
    kernel_a = _kernel_cache[key_a]

    # ---- Kernel 2 (sampling) ----
    key_b = ("b", interpolation_mode, padding_mode, bool(align_corners), dtype_str, N, C, D, H, W, Do, Ho, Wo, CP, P, ITN, use_bp)
    if key_b not in _kernel_cache:
        if use_bp:
            _kernel_cache[key_b] = _gs3d_sample_bp(
                N,
                C,
                D,
                H,
                W,
                Do,
                Ho,
                Wo,
                CP,
                P,
                HP,
                DP,
                WP,
                ITN,
                wt_rows,
                wt_cols,
                interpolation_mode,
                padding_mode,
                bool(align_corners),
                dtype=dtype_str,
            )
        else:
            _kernel_cache[key_b] = _gs3d_sample_ps(
                N,
                C,
                D,
                H,
                W,
                Do,
                Ho,
                Wo,
                CP,
                P,
                HP,
                DP,
                WP,
                ITN,
                wt_rows,
                wt_cols,
                interpolation_mode,
                padding_mode,
                bool(align_corners),
                dtype=dtype_str,
            )
    kernel_b = _kernel_cache[key_b]

    # ---- metadata-only views (contiguous inputs, zero-copy) ----
    x2d = x.view(N * C, D * H * W)
    g2d = grid.view(N * Do * Ho * Wo * 3)

    # ---- Kernel 1: canvas + otab + wtab (kernel auto-allocates) ----
    canvas, otab, wtab = kernel_a(x2d, g2d)
    canvas1d = canvas.view(N * HP * DP * WP * CP)  # pure view

    # ---- Kernel 2: fused sampling (auto-allocates y_out (N*C, DOUT)) ----
    y_out = kernel_b(g2d, canvas1d, otab, wtab)

    # ---- pure view reshape (contiguous, zero-copy) ----
    return y_out.view(N, C, Do, Ho, Wo)
