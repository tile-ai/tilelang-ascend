"""pre_apply_mix (mHC) kernels for Ascend NPU (TileLang-Ascend).

Forward:   o[n, h]         = bf16( sum_m fp32(mix[n, m]) * fp32(x[n, m, h]) )
Backward:  x_grad[n, m, h] += bf16( fp32(mix[n, m]) * fp32(o_grad[n, h]) )
                               (in place, on top of the values already in x_grad)
           mix_grad[n, m]  = sum_h fp32(o_grad[n, h]) * fp32(x[n, m, h])    (new fp32 tensor)

Port of TileKernels tile_kernels/mhc/pre_apply_mix_{kernel,asc}.py to the tilelang-ascend
high-level API (T.copy + T.tile.* + T.reduce_sum).

Strategy:
  - vector cores only; every GM <-> UB transfer is a T.copy and all arithmetic is fp32
    (bf16 rows are cast to fp32 on load, each result is cast back to bf16 once with
    round-to-nearest-even);
  - fwd is written in Expert mode (Flash run flash_20261216_1654, candidates C1 -> C3): a
    resident grid of num_vec_cores // 2 blocks, the core with bid0 = cid * 2 + vid handles the
    tokens bid0, bid0 + num_vec_cores, ... (the mapping of the bwd kernel). The work of one
    core is the sequence of (token, h tile) units; x, o and mix live in explicit two-slot
    double buffers (T.alloc_ub inside T.Scope("V")) and every cross-engine dependency is a
    hand-written T.set_flag / T.wait_flag: while V computes one unit, MTE2 already loads the
    next one and MTE3 stores the previous result;
  - bwd is written in Expert mode: T.alloc_ub buffers inside T.Scope("V"), a T.serial loop
    over the tokens of this core with a manual two-slot double buffer and manual
    T.set_flag / T.wait_flag. The grid is num_vec_cores // 2 resident blocks; the core with
    bid0 = cid * 2 + vid handles the tokens bid0, bid0 + num_vec_cores, ... so that the
    mix_grad reduction over hidden never has to be merged across cores;
  - every hand-written flag of the two kernels uses event ids 2..7 on its (src, dst) pair. Ids
    0 and 1 are left to the compiler's padding helper copy_gm_to_ub, which signals on event 0
    of MTE2_V, MTE3_V and V_MTE2 whenever a T.copy(..., pad_value=...) loads a tail tile
    narrower than h_blk: a hand-written flag on the same (direction, id) could be taken by the
    helper's wait, and the hand-written wait that expected it would hang;
  - mix_grad is accumulated in a per-token fp32 buffer across the h blocks and written once
    per token; the mix_grad tensor is allocated by the framework (out_idx=[4]);
  - a tail tile narrower than h_blk is clipped inside the kernel (pad_value on load, explicit
    valid ranges on store), so hidden may be any positive integer; when a token fits in one tile
    narrower than h_blk (hidden < 64), x_grad is written back one row per copy;
  - h_blk is derived on the host from the UB budget of one vector core; shapes whose kernel
    would need more UB than that are rejected before anything is compiled. The bwd budget
    reserves a fixed upper bound of 28,672 bytes for the scratch the compiler allocates for the
    reduce_sum (its real size varies with mhc and h_blk and is at most 20,800 bytes over every
    configuration the host can pick), so bwd accepts mhc up to 215 at any hidden and rejects
    mhc >= 216 before anything is compiled; the tiles get narrower as mhc grows.

The host entry points keep the TileKernels signatures. They only assert shape, dtype and
contiguity, choose h_blk, check the UB budget, query the number of vector cores of the
device and launch a cached kernel; they never pad, copy or convert the tensors.
"""

import tilelang
import torch
from tilelang import language as T

VEC_NUM = 2  # vector cores per block; the token index is decoded from (cid, vid)

_FWD_PASS_CONFIGS = {
    # fwd: Expert mode -- like bwd, every cross-engine dependency is a hand-written flag and
    # the UB layout is exactly the declared buffers.
    # TL_ASCEND_AUTO_CV_COMBINE keeps its default (True): there is no Cube work here.
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}

_BWD_PASS_CONFIGS = {
    # bwd: Expert mode -- every cross-engine dependency is a hand-written flag and the UB
    # layout is exactly the declared buffers (no implicit aliasing by the planner).
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}

_UB_CAPACITY_BYTES = 196352  # what the generated code hands to pipe.InitBuffer (one vector core)
_H_BLK_ALIGN = 64  # bf16 rows are 128 B and fp32 rows 256 B wide at this alignment
_FWD_UB_MARGIN = 4096  # fwd has no scratch; keep a margin on top of the buffer total
# bwd only: a safe upper bound on the scratch the compiler allocates for T.reduce_sum(prod, ...).
# It is NOT the size the compiler allocates: that size depends on (mhc, h_blk). The bound comes
# from a complete evaluation of the compiler's own planner (reduce_2d_v2::Reduce2DScratchElements
# in src/tl_templates/ascend/reduce_2d_v2.h) over all 989 (mhc, h_blk) configurations the host
# can pick with this bound; the largest real scratch among them is 20,800 B (mhc=71, h_blk=192)
# and none exceeds the UB. The compiled kernel requests only the space it needs; this constant is
# used by the host-side UB check alone, so it only decides which h_blk is picked and which shapes
# are rejected before anything is compiled.
_BWD_REDUCE_SCRATCH = 28672
_FWD_H_BLK_LIMIT = 6144  # same upper bound as the TileKernels forward


@tilelang.jit(pass_configs=_FWD_PASS_CONFIGS)
def _pre_apply_mix_fwd_kernel(mhc: int, hidden: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    n = T.symbolic("n")
    num_tiles = T.ceildiv(hidden, h_blk)
    pad_mhc = (mhc + 7) // 8 * 8

    @T.prim_func
    def pre_apply_mix_fwd_kernel(
        x: T.Tensor((n, mhc, hidden), "bfloat16"),
        mix: T.Tensor((n, mhc), "float32"),
        o: T.Tensor((n, hidden), "bfloat16"),
    ) -> None:
        with T.Kernel(num_vec_cores // VEC_NUM, is_npu=True) as (cid, vid):
            bid0 = cid * VEC_NUM + vid
            # This core handles the tokens bid0, bid0 + num_vec_cores, ... (zero when bid0 >= n).
            tokens = T.ceildiv(T.max(n - bid0, 0), num_vec_cores)
            # One unit = one h tile of one token; unit k is (token k // num_tiles, tile k % num_tiles).
            units = tokens * num_tiles

            with T.Scope("V"):
                # Two-slot double buffers. Slot of unit k is k % 2.
                x_ub = T.alloc_ub((2, mhc, h_blk), "bfloat16")  # written by MTE2, read by V
                o_ub = T.alloc_ub((2, h_blk), "bfloat16")  # written by V, read by MTE3
                mix_ub = T.alloc_ub((2, pad_mhc), "float32")  # written by MTE2, read by V; slot = token % 2
                # Single-version buffers: they only live inside the compute of one unit.
                row_f32 = T.alloc_ub((h_blk,), "float32")
                acc = T.alloc_ub((h_blk,), "float32")

                # Initial ownership tokens; each one has exactly one wait_flag below.
                # Event ids 0 and 1 are never used by the hand-written flags: the compiler's
                # padding helper copy_gm_to_ub signals on event 0 of MTE2_V, MTE3_V and V_MTE2
                # whenever a T.copy(..., pad_value=...) loads a tail tile narrower than h_blk, and
                # a hand-written flag on the same (direction, id) could be taken by its wait.
                # x_ub and o_ub slots use 2 + slot, mix_ub slots 4 + slot.
                T.set_flag("v", "mte2", 2)  # x_ub[0] is free for MTE2
                T.set_flag("v", "mte2", 3)  # x_ub[1] is free for MTE2
                T.set_flag("mte3", "v", 2)  # o_ub[0] is free for V
                T.set_flag("mte3", "v", 3)  # o_ub[1] is free for V
                T.set_flag("v", "mte2", 4)  # mix_ub[0] is free for MTE2
                T.set_flag("v", "mte2", 5)  # mix_ub[1] is free for MTE2

                if tokens > 0:
                    # Prologue: the first tile and the mix of token 0.
                    T.wait_flag("v", "mte2", 2)
                    T.copy(x[bid0, 0:mhc, 0 : T.min(h_blk, hidden)], x_ub[0, :, :], pad_value=0.0)
                    T.set_flag("mte2", "v", 2)
                    T.wait_flag("v", "mte2", 4)
                    T.copy(mix[bid0, 0:mhc], mix_ub[0, 0:mhc])
                    T.set_flag("mte2", "v", 4)

                for k in T.serial(units):
                    t = k // num_tiles
                    i_h = k % num_tiles
                    cur = k % 2
                    nxt = (k + 1) % 2
                    mcur = t % 2
                    bid = bid0 + t * num_vec_cores
                    hs = i_h * h_blk
                    valid = T.min(h_blk, hidden - hs)

                    if i_h == 0 and t < tokens - 1:
                        # Prefetch the mix of the next token into the other mix slot
                        # (V released it at the end of token t - 1).
                        T.wait_flag("v", "mte2", 4 + ((t + 1) % 2))
                        T.copy(mix[bid + num_vec_cores, 0:mhc], mix_ub[(t + 1) % 2, 0:mhc])
                        T.set_flag("mte2", "v", 4 + ((t + 1) % 2))

                    if k < units - 1:
                        # Prefetch the next unit into the other slot while V works on this one
                        # (V released that slot while computing unit k - 1).
                        nt = (k + 1) // num_tiles
                        ni = (k + 1) % num_tiles
                        nhs = ni * h_blk
                        nvalid = T.min(h_blk, hidden - nhs)
                        T.wait_flag("v", "mte2", 2 + nxt)
                        T.copy(x[bid0 + nt * num_vec_cores, 0:mhc, nhs : nhs + nvalid], x_ub[nxt, :, :], pad_value=0.0)
                        T.set_flag("mte2", "v", 2 + nxt)

                    if i_h == 0:
                        T.wait_flag("mte2", "v", 4 + mcur)  # the mix of token t has arrived
                    T.wait_flag("mte2", "v", 2 + cur)  # x of this unit has arrived
                    T.wait_flag("mte3", "v", 2 + cur)  # o_ub[cur] has been stored (unit k - 2)

                    # acc = sum_m fp32(x[m]) * mix[m]. The first product is written as
                    # 0 + x[0] * mix[0] (fill + axpy): it is the same fp32 value as x[0] * mix[0],
                    # and unlike tile.mul its scalar read inserts no PIPE_ALL barrier, which would
                    # stall the prefetch issued above.
                    T.tile.fill(acc, 0.0)
                    for m in T.unroll(mhc):
                        T.tile.cast(row_f32, x_ub[cur, m, :], "CAST_NONE", h_blk)
                        T.tile.axpy(acc, row_f32, mix_ub[mcur, m])
                    T.set_flag("v", "mte2", 2 + cur)  # V no longer reads x_ub[cur]

                    T.tile.cast(o_ub[cur, :], acc, "CAST_RINT", h_blk)
                    T.set_flag("v", "mte3", 2 + cur)
                    T.wait_flag("v", "mte3", 2 + cur)
                    # The last tile may be narrower than h_blk: store only the valid columns.
                    T.copy(o_ub[cur, 0:valid], o[bid, hs : hs + valid])
                    T.set_flag("mte3", "v", 2 + cur)

                    if i_h == num_tiles - 1:
                        T.set_flag("v", "mte2", 4 + mcur)  # end of token t: V no longer reads its mix

                # Drain the six initial ownership tokens.
                T.wait_flag("mte3", "v", 2)
                T.wait_flag("mte3", "v", 3)
                T.wait_flag("v", "mte2", 2)
                T.wait_flag("v", "mte2", 3)
                T.wait_flag("v", "mte2", 4)
                T.wait_flag("v", "mte2", 5)

    return pre_apply_mix_fwd_kernel


@tilelang.jit(out_idx=[4], pass_configs=_BWD_PASS_CONFIGS)
def _pre_apply_mix_bwd_kernel(mhc: int, hidden: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    n = T.symbolic("n")
    num_tiles = T.ceildiv(hidden, h_blk)
    pad_mhc = (mhc + 7) // 8 * 8

    @T.prim_func
    def pre_apply_mix_bwd_kernel(
        o_grad: T.Tensor((n, hidden), "bfloat16"),
        x: T.Tensor((n, mhc, hidden), "bfloat16"),
        mix: T.Tensor((n, mhc), "float32"),
        x_grad: T.Tensor((n, mhc, hidden), "bfloat16"),
        mix_grad: T.Tensor((n, mhc), "float32"),
    ) -> None:
        with T.Kernel(num_vec_cores // VEC_NUM, is_npu=True) as (cid, vid):
            bid0 = cid * VEC_NUM + vid
            # This core handles the tokens bid0, bid0 + num_vec_cores, ...
            tokens = T.ceildiv(T.max(n - bid0, 0), num_vec_cores)

            with T.Scope("V"):
                # Two-slot double buffers (written by MTE2, read / rewritten by V, read by MTE3).
                og_ub = T.alloc_ub((2, h_blk), "bfloat16")
                x_ub = T.alloc_ub((2, mhc, h_blk), "bfloat16")
                xg_ub = T.alloc_ub((2, mhc, h_blk), "bfloat16")
                # Single-version buffers.
                og_f32 = T.alloc_ub((h_blk,), "float32")
                row_f32 = T.alloc_ub((h_blk,), "float32")
                prod = T.alloc_ub((mhc, h_blk), "float32")  # mix_grad accumulator, lives for one token
                mix_ub = T.alloc_ub((pad_mhc,), "float32")
                mg_ub = T.alloc_ub((pad_mhc,), "float32")

                # Initial tokens: both input slots are free for MTE2, mix_ub is free for
                # MTE2 and mg_ub is free for V. Each set_flag below has exactly one wait_flag.
                # Event ids 0 and 1 are never used by the hand-written flags: the compiler's
                # padding helper copy_gm_to_ub signals on event 0 of MTE2_V, MTE3_V and V_MTE2
                # whenever a T.copy(..., pad_value=...) loads a tail tile narrower than h_blk, and
                # a hand-written flag on the same (direction, id) could be taken by its wait.
                # The input slots (og_ub, x_ub, xg_ub) use 2 + slot, mix_ub 4 and mg_ub 5.
                T.set_flag("mte3", "mte2", 2)
                T.set_flag("mte3", "mte2", 3)
                T.set_flag("v", "mte2", 4)
                T.set_flag("mte3", "v", 5)

                for t in T.serial(tokens):
                    bid = bid0 + t * num_vec_cores

                    # mix of this token (the previous token's V is done reading mix_ub).
                    T.wait_flag("v", "mte2", 4)
                    T.copy(mix[bid, 0:mhc], mix_ub[0:mhc])
                    T.set_flag("mte2", "v", 4)

                    T.tile.fill(prod, 0.0)

                    # First tile of the token goes to slot 0.
                    valid0 = T.min(h_blk, hidden)
                    T.wait_flag("mte3", "mte2", 2)
                    T.copy(o_grad[bid, 0:valid0], og_ub[0, :], pad_value=0.0)
                    T.copy(x[bid, 0:mhc, 0:valid0], x_ub[0, :, :], pad_value=0.0)
                    T.copy(x_grad[bid, 0:mhc, 0:valid0], xg_ub[0, :, :], pad_value=0.0)
                    T.set_flag("mte2", "v", 2)

                    for i_h in T.serial(num_tiles):
                        cur = i_h % 2
                        nxt = (i_h + 1) % 2
                        hs = i_h * h_blk
                        valid = T.min(h_blk, hidden - hs)

                        if i_h < num_tiles - 1:
                            # Prefetch the next tile into the other slot while V works on this one.
                            nhs = hs + h_blk
                            nvalid = T.min(h_blk, hidden - nhs)
                            T.wait_flag("mte3", "mte2", 2 + nxt)
                            T.copy(o_grad[bid, nhs : nhs + nvalid], og_ub[nxt, :], pad_value=0.0)
                            T.copy(x[bid, 0:mhc, nhs : nhs + nvalid], x_ub[nxt, :, :], pad_value=0.0)
                            T.copy(
                                x_grad[bid, 0:mhc, nhs : nhs + nvalid],
                                xg_ub[nxt, :, :],
                                pad_value=0.0,
                            )
                            T.set_flag("mte2", "v", 2 + nxt)

                        if i_h == 0:
                            T.wait_flag("mte2", "v", 4)  # mix has arrived (once per token)
                        T.wait_flag("mte2", "v", 2 + cur)

                        T.tile.cast(og_f32, og_ub[cur, :], "CAST_NONE", h_blk)
                        for m in T.unroll(mhc):
                            # prod[m, :] += fp32(x[m, :]) * fp32(o_grad)   (mix_grad, across tiles)
                            T.tile.cast(row_f32, x_ub[cur, m, :], "CAST_NONE", h_blk)
                            T.tile.mul_add_dst(prod[m, :], row_f32, og_f32)
                            # x_grad[m, :] = bf16(fp32(x_grad_old[m, :]) + mix[m] * fp32(o_grad))
                            T.tile.cast(row_f32, xg_ub[cur, m, :], "CAST_NONE", h_blk)
                            T.tile.axpy(row_f32, og_f32, mix_ub[m])
                            T.tile.cast(xg_ub[cur, m, :], row_f32, "CAST_RINT", h_blk)

                        # Write the tile back to GM; only then may MTE2 overwrite the slot.
                        T.set_flag("v", "mte3", 2 + cur)
                        T.wait_flag("v", "mte3", 2 + cur)
                        if hidden < h_blk:
                            # Single tile narrower than the UB row pitch. Lowered as one 2D
                            # copy, the (mhc, hidden) region with its compile-time extent is
                            # emitted as a single flat burst over rows that are h_blk elements
                            # apart in UB, which writes the zero padding of row 0 as rows 1..
                            # mhc-1. One copy per row keeps every burst inside one UB row.
                            for m in T.unroll(mhc):
                                T.copy(xg_ub[cur, m, 0:hidden], x_grad[bid, m, 0:hidden])
                        else:
                            T.copy(xg_ub[cur, :, 0:valid], x_grad[bid, 0:mhc, hs : hs + valid])
                        T.set_flag("mte3", "mte2", 2 + cur)

                    # End of the token: V no longer reads mix_ub; reduce prod once mg_ub is free.
                    T.set_flag("v", "mte2", 4)
                    T.wait_flag("mte3", "v", 5)
                    T.reduce_sum(prod, mg_ub[0:mhc], dim=-1)
                    T.set_flag("v", "mte3", 5)
                    T.wait_flag("v", "mte3", 5)
                    T.copy(mg_ub[0:mhc], mix_grad[bid, 0:mhc])
                    T.set_flag("mte3", "v", 5)

                # Drain the four initial tokens.
                T.wait_flag("mte3", "mte2", 2)
                T.wait_flag("mte3", "mte2", 3)
                T.wait_flag("v", "mte2", 4)
                T.wait_flag("mte3", "v", 5)

    return pre_apply_mix_bwd_kernel


def _h_blk_limits(mhc: int) -> tuple[int, int]:
    """Largest 64-aligned h_blk (fwd, bwd) whose buffers fit into one vector core's UB."""
    pad_mhc = (mhc + 7) // 8 * 8
    fwd = min(_FWD_H_BLK_LIMIT, (_UB_CAPACITY_BYTES - _FWD_UB_MARGIN - 8 * pad_mhc) // (4 * mhc + 12))
    bwd = (_UB_CAPACITY_BYTES - 8 * pad_mhc - _BWD_REDUCE_SCRATCH) // (12 * (mhc + 1))
    return (fwd // _H_BLK_ALIGN) * _H_BLK_ALIGN, (bwd // _H_BLK_ALIGN) * _H_BLK_ALIGN


def _select_h_blk(h: int, h_max: int) -> int:
    """Prefer the largest 64-aligned tile that divides h (no tail); otherwise the largest
    allowed tile, and the last tile is clipped."""
    if h % _H_BLK_ALIGN == 0 and h <= h_max:
        return h
    for b in range(min((h // _H_BLK_ALIGN) * _H_BLK_ALIGN, h_max), _H_BLK_ALIGN - 1, -_H_BLK_ALIGN):
        if h % b == 0 and b >= h_max // 4:  # skip divisors that are "dividing but tiny"
            return b
    return max(_H_BLK_ALIGN, min((h // _H_BLK_ALIGN) * _H_BLK_ALIGN, h_max))


def _ub_bytes(mhc: int, h_blk: int, is_bwd: bool) -> int:
    """UB bytes the compiled kernel needs for this (mhc, h_blk)."""
    pad_mhc = (mhc + 7) // 8 * 8
    if is_bwd:
        return 12 * (mhc + 1) * h_blk + 8 * pad_mhc + _BWD_REDUCE_SCRATCH
    # fwd: x_ub 2 x mhc rows + o_ub 2 rows (bf16), row_f32 + acc (fp32), mix_ub 2 x pad_mhc.
    return (4 * mhc + 12) * h_blk + 8 * pad_mhc + _FWD_UB_MARGIN


def _check_ub_fits(mhc: int, h_blk: int, is_bwd: bool) -> None:
    needed = _ub_bytes(mhc, h_blk, is_bwd)
    name = "bwd" if is_bwd else "fwd"
    assert needed <= _UB_CAPACITY_BYTES, (
        f"pre_apply_mix_{name} does not support mhc={mhc} with h_blk={h_blk}: the kernel needs "
        f"{needed} bytes of UB, but one vector core has {_UB_CAPACITY_BYTES}"
    )


_fwd_kernel_cache: dict[tuple[int, int, int], tilelang.JITKernel] = {}
_bwd_kernel_cache: dict[tuple[int, int, int], tilelang.JITKernel] = {}


def _get_fwd_kernel(mhc: int, hidden: int, num_vec_cores: int) -> tilelang.JITKernel:
    key = (mhc, hidden, num_vec_cores)
    if key not in _fwd_kernel_cache:
        _fwd_kernel_cache[key] = _pre_apply_mix_fwd_kernel(mhc, hidden, _select_h_blk(hidden, _h_blk_limits(mhc)[0]), num_vec_cores)
    return _fwd_kernel_cache[key]


def _get_bwd_kernel(mhc: int, hidden: int, num_vec_cores: int) -> tilelang.JITKernel:
    key = (mhc, hidden, num_vec_cores)
    if key not in _bwd_kernel_cache:
        h_blk = _select_h_blk(hidden, _h_blk_limits(mhc)[1])
        _bwd_kernel_cache[key] = _pre_apply_mix_bwd_kernel(mhc, hidden, h_blk, num_vec_cores)
    return _bwd_kernel_cache[key]


def _num_vec_cores(device: torch.device) -> int:
    num_vec_cores = torch.npu.get_device_properties(device).vector_core_num
    assert num_vec_cores > 0 and num_vec_cores % VEC_NUM == 0, f"pre_apply_mix needs an even number of vector cores, got {num_vec_cores}"
    return num_vec_cores


def _check_tokens(x: torch.Tensor, mix: torch.Tensor) -> tuple[int, int, int]:
    """Shared checks of x (n, mhc, hidden) bf16 and mix (n, mhc) fp32."""
    assert x.dim() == 3, f"x must be 3D (n, mhc, hidden), got {tuple(x.shape)}"
    n, mhc, hidden = x.shape
    assert mhc >= 1, f"mhc must be at least 1, got {mhc}"
    assert hidden >= 1, f"hidden must be at least 1, got {hidden}"
    assert n >= 1, f"n must be at least 1, got {n}"
    assert x.dtype == torch.bfloat16, f"x must be bfloat16, got {x.dtype}"
    assert x.is_contiguous(), "x must be contiguous"

    assert mix.dim() == 2, f"mix must be 2D (n, mhc), got {tuple(mix.shape)}"
    assert tuple(mix.shape) == (n, mhc), f"mix must have shape {(n, mhc)}, got {tuple(mix.shape)}"
    assert mix.dtype == torch.float32, f"mix must be float32, got {mix.dtype}"
    assert mix.is_contiguous(), "mix must be contiguous"
    assert mix.device == x.device, f"mix must be on {x.device}, got {mix.device}"
    return n, mhc, hidden


def mhc_pre_apply_mix_fwd(x: torch.Tensor, mix: torch.Tensor, o: torch.Tensor) -> None:
    """o[n, h] = bf16(sum_m mix[n, m] * x[n, m, h]); the result is written into `o`.

    x: (n, mhc, hidden) bfloat16, mix: (n, mhc) float32, o: (n, hidden) bfloat16; all contiguous.
    """
    n, mhc, hidden = _check_tokens(x, mix)
    assert o.dim() == 2, f"o must be 2D (n, hidden), got {tuple(o.shape)}"
    assert tuple(o.shape) == (n, hidden), f"o must have shape {(n, hidden)}, got {tuple(o.shape)}"
    assert o.dtype == torch.bfloat16, f"o must be bfloat16, got {o.dtype}"
    assert o.is_contiguous(), "o must be contiguous"
    assert o.device == x.device, f"o must be on {x.device}, got {o.device}"

    h_blk = _select_h_blk(hidden, _h_blk_limits(mhc)[0])
    _check_ub_fits(mhc, h_blk, is_bwd=False)
    num_vec_cores = _num_vec_cores(x.device)
    _get_fwd_kernel(mhc, hidden, num_vec_cores)(x, mix, o)


def mhc_pre_apply_mix_bwd(o_grad: torch.Tensor, x: torch.Tensor, mix: torch.Tensor, x_grad: torch.Tensor) -> torch.Tensor:
    """Accumulate the x gradient into `x_grad` in place and return the new mix gradient.

    x_grad[n, m, h] += bf16(mix[n, m] * o_grad[n, h]);
    mix_grad[n, m] = sum_h o_grad[n, h] * x[n, m, h].

    o_grad: (n, hidden) bfloat16, x / x_grad: (n, mhc, hidden) bfloat16, mix: (n, mhc) float32;
    all contiguous. Returns mix_grad as a new (n, mhc) float32 tensor.
    """
    n, mhc, hidden = _check_tokens(x, mix)
    assert o_grad.dim() == 2, f"o_grad must be 2D (n, hidden), got {tuple(o_grad.shape)}"
    assert tuple(o_grad.shape) == (n, hidden), f"o_grad must have shape {(n, hidden)}, got {tuple(o_grad.shape)}"
    assert o_grad.dtype == torch.bfloat16, f"o_grad must be bfloat16, got {o_grad.dtype}"
    assert o_grad.is_contiguous(), "o_grad must be contiguous"
    assert o_grad.device == x.device, f"o_grad must be on {x.device}, got {o_grad.device}"

    assert x_grad.shape == x.shape, f"x_grad must have shape {tuple(x.shape)}, got {tuple(x_grad.shape)}"
    assert x_grad.dtype == torch.bfloat16, f"x_grad must be bfloat16, got {x_grad.dtype}"
    assert x_grad.is_contiguous(), "x_grad must be contiguous"
    assert x_grad.device == x.device, f"x_grad must be on {x.device}, got {x_grad.device}"

    h_blk = _select_h_blk(hidden, _h_blk_limits(mhc)[1])
    _check_ub_fits(mhc, h_blk, is_bwd=True)
    num_vec_cores = _num_vec_cores(x.device)
    return _get_bwd_kernel(mhc, hidden, num_vec_cores)(o_grad, x, mix, x_grad)
