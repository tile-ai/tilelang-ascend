"""expand_to_mhc kernel for Ascend NPU (TileLang-Ascend).

Forward:  o[n, m, h] = x[n, h]                     (broadcast mhc copies)
Backward: x_grad[n, h] = sum_m o_grad[n, m, h]     (fp32 accumulate -> bf16)

Port of TileKernels tile_kernels/mhc/expand_{kernel,asc,cuda}.py to the
tilelang-ascend high-level API (T.alloc_ub + T.copy + T.tile.*).

Strategy:
  - persistent kernel: grid = num_vec_cores // VEC_NUM (20 blocks on 910B),
    each block owns VEC_NUM tokens via (cid, vid), and each vector core loops
    over tokens with a stride of num_vec_cores;
  - whole-token path (h is 16-aligned and the two-slot buffers fit in UB):
    Expert-style manual two-slot cross-token pipeline (T.Scope("V") with
    explicit T.set_flag/T.wait_flag); fwd reads x once, replicates mhc times
    in UB (T.tile.broadcast) and writes the (mhc, h) block with a single
    contiguous T.copy; bwd reads the (mhc, h) block once, casts and accumulates
    the mhc rows in fp32 one row at a time, casts back to bf16 and writes
    x_grad once;
  - other shapes fall back to the Developer-style kernel tiled by h_blk
    (T.Pipelined over h tiles, T.reduce_sum for bwd) with a compile-time-sized
    tail tile;
  - h that is not a multiple of 16 is zero-padded on the host to a multiple
    of 16 (UB transfers work on 32-byte granules) and the result is sliced
    back;
  - shapes whose kernel would allocate more UB than one vector core has are
    rejected on the host before anything is compiled.
"""

from __future__ import annotations

import tilelang
import torch
from tilelang import language as T

VEC_NUM = 2
H_BLK_CANDIDATES = (4096, 3584, 3072, 2560, 2048, 1024, 512)
_DTYPE = "bfloat16"
_ACCUM_DTYPE = "float32"
_UB_CAPACITY_BYTES = 196352

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
    tilelang.PassConfigKey.TL_ASCEND_TAIL_MASK: True,
}

_PASS_CONFIGS_EXPERT = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
    tilelang.PassConfigKey.TL_ASCEND_TAIL_MASK: True,
}


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _expand_fwd_kernel(mhc: int, h: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    n = T.symbolic("n")
    num_full = h // h_blk
    tail = h - num_full * h_blk

    @T.prim_func
    def expand_fwd_kernel(
        x: T.Tensor((n, h), _DTYPE),
        o: T.Tensor((n, mhc, h), _DTYPE),
    ) -> None:
        with T.Kernel(num_vec_cores // VEC_NUM, is_npu=True) as (cid, vid):
            bid0 = cid * VEC_NUM + vid
            tokens = T.ceildiv(T.max(n - bid0, 0), num_vec_cores)
            x_ub = T.alloc_ub((h_blk,), _DTYPE)
            o_ub = T.alloc_ub((mhc, h_blk), _DTYPE)

            for t in T.serial(tokens):
                bid = bid0 + t * num_vec_cores
                if num_full > 0:
                    if num_full == 1:
                        T.copy(x[bid, 0:h_blk], x_ub)
                        T.tile.broadcast(o_ub, x_ub, axis=0)
                        T.copy(o_ub, o[bid, 0:mhc, 0:h_blk])
                    else:
                        for i_h in T.Pipelined(num_full, num_stages=2):
                            h_start = i_h * h_blk
                            T.copy(x[bid, h_start : h_start + h_blk], x_ub)
                            T.tile.broadcast(o_ub, x_ub, axis=0)
                            T.copy(o_ub, o[bid, 0:mhc, h_start : h_start + h_blk])

                if tail > 0:
                    x_tail_ub = T.alloc_ub((tail,), _DTYPE)
                    o_tail_ub = T.alloc_ub((mhc, tail), _DTYPE)
                    T.copy(x[bid, num_full * h_blk : h], x_tail_ub)
                    T.tile.broadcast(o_tail_ub, x_tail_ub, axis=0)
                    T.copy(o_tail_ub, o[bid, 0:mhc, num_full * h_blk : h])

    return expand_fwd_kernel


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _expand_bwd_kernel(mhc: int, h: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    n = T.symbolic("n")
    num_full = h // h_blk
    tail = h - num_full * h_blk

    @T.prim_func
    def expand_bwd_kernel(
        o_grad: T.Tensor((n, mhc, h), _DTYPE),
        x_grad: T.Tensor((n, h), _DTYPE),
    ) -> None:
        with T.Kernel(num_vec_cores // VEC_NUM, is_npu=True) as (cid, vid):
            bid0 = cid * VEC_NUM + vid
            tokens = T.ceildiv(T.max(n - bid0, 0), num_vec_cores)
            og_ub = T.alloc_ub((mhc, h_blk), _DTYPE)
            row_f32 = T.alloc_ub((h_blk,), _ACCUM_DTYPE)
            acc_f32 = T.alloc_ub((h_blk,), _ACCUM_DTYPE)
            xg_ub = T.alloc_ub((h_blk,), _DTYPE)

            for t in T.serial(tokens):
                bid = bid0 + t * num_vec_cores
                if num_full > 0:
                    for i_h in T.serial(num_full):
                        h_start = i_h * h_blk
                        T.copy(o_grad[bid, 0:mhc, h_start : h_start + h_blk], og_ub)
                        T.tile.cast(acc_f32, og_ub[0, :], "CAST_NONE", h_blk)
                        for m in T.unroll(1, mhc):
                            T.tile.cast(row_f32, og_ub[m, :], "CAST_NONE", h_blk)
                            T.tile.add(acc_f32, acc_f32, row_f32)
                        T.tile.cast(xg_ub, acc_f32, "CAST_RINT", h_blk)
                        T.copy(xg_ub, x_grad[bid, h_start : h_start + h_blk])

                if tail > 0:
                    og_tail_ub = T.alloc_ub((mhc, tail), _DTYPE)
                    row_tail_f32 = T.alloc_ub((tail,), _ACCUM_DTYPE)
                    acc_tail_f32 = T.alloc_ub((tail,), _ACCUM_DTYPE)
                    xg_tail_ub = T.alloc_ub((tail,), _DTYPE)
                    T.copy(o_grad[bid, 0:mhc, num_full * h_blk : h], og_tail_ub)
                    T.tile.cast(acc_tail_f32, og_tail_ub[0, :], "CAST_NONE", tail)
                    for m in T.unroll(1, mhc):
                        T.tile.cast(row_tail_f32, og_tail_ub[m, :], "CAST_NONE", tail)
                        T.tile.add(acc_tail_f32, acc_tail_f32, row_tail_f32)
                    T.tile.cast(xg_tail_ub, acc_tail_f32, "CAST_RINT", tail)
                    T.copy(xg_tail_ub, x_grad[bid, num_full * h_blk : h])

    return expand_bwd_kernel


@tilelang.jit(pass_configs=_PASS_CONFIGS_EXPERT)
def _expand_fwd_kernel_manual(mhc: int, h: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    n = T.symbolic("n")

    @T.prim_func
    def expand_fwd_kernel(
        x: T.Tensor((n, h), _DTYPE),
        o: T.Tensor((n, mhc, h), _DTYPE),
    ) -> None:
        with T.Kernel(num_vec_cores // VEC_NUM, is_npu=True) as (cid, vid):
            bid0 = cid * VEC_NUM + vid
            tokens = T.ceildiv(T.max(n - bid0, 0), num_vec_cores)
            with T.Scope("V"):
                x_ub = T.alloc_ub((2, h), _DTYPE)
                o_ub = T.alloc_ub((2, mhc, h), _DTYPE)
                T.set_flag("v", "mte2", 0)
                T.set_flag("v", "mte2", 1)
                T.set_flag("mte3", "v", 0)
                T.set_flag("mte3", "v", 1)
                if tokens > 0:
                    T.wait_flag("v", "mte2", 0)
                    T.copy(x[bid0, 0:h], x_ub[0, :])
                    T.set_flag("mte2", "v", 0)
                for t in T.serial(tokens):
                    bid = bid0 + t * num_vec_cores
                    cur = t % 2
                    nxt = (t + 1) % 2
                    if t < tokens - 1:
                        T.wait_flag("v", "mte2", nxt)
                        T.copy(x[bid + num_vec_cores, 0:h], x_ub[nxt, :])
                        T.set_flag("mte2", "v", nxt)
                    T.wait_flag("mte2", "v", cur)
                    T.wait_flag("mte3", "v", cur)
                    T.tile.broadcast(o_ub[cur, :, :], x_ub[cur, :], axis=0)
                    T.set_flag("v", "mte2", cur)
                    T.set_flag("v", "mte3", cur)
                    T.wait_flag("v", "mte3", cur)
                    T.copy(o_ub[cur, :, :], o[bid, 0:mhc, 0:h])
                    T.set_flag("mte3", "v", cur)
                T.wait_flag("mte3", "v", 0)
                T.wait_flag("mte3", "v", 1)
                T.wait_flag("v", "mte2", 0)
                T.wait_flag("v", "mte2", 1)

    return expand_fwd_kernel


@tilelang.jit(pass_configs=_PASS_CONFIGS_EXPERT)
def _expand_bwd_kernel_manual(mhc: int, h: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    n = T.symbolic("n")

    @T.prim_func
    def expand_bwd_kernel(
        o_grad: T.Tensor((n, mhc, h), _DTYPE),
        x_grad: T.Tensor((n, h), _DTYPE),
    ) -> None:
        with T.Kernel(num_vec_cores // VEC_NUM, is_npu=True) as (cid, vid):
            bid0 = cid * VEC_NUM + vid
            tokens = T.ceildiv(T.max(n - bid0, 0), num_vec_cores)
            with T.Scope("V"):
                og_ub = T.alloc_ub((2, mhc, h), _DTYPE)
                row_f32 = T.alloc_ub((h,), _ACCUM_DTYPE)
                acc_f32 = T.alloc_ub((h,), _ACCUM_DTYPE)
                xg_ub = T.alloc_ub((h,), _DTYPE)
                T.set_flag("v", "mte2", 0)
                T.set_flag("v", "mte2", 1)
                T.set_flag("mte3", "v", 2)
                if tokens > 0:
                    T.wait_flag("v", "mte2", 0)
                    T.copy(o_grad[bid0, 0:mhc, 0:h], og_ub[0, :, :])
                    T.set_flag("mte2", "v", 0)
                for t in T.serial(tokens):
                    bid = bid0 + t * num_vec_cores
                    cur = t % 2
                    nxt = (t + 1) % 2
                    if t < tokens - 1:
                        T.wait_flag("v", "mte2", nxt)
                        T.copy(o_grad[bid + num_vec_cores, 0:mhc, 0:h], og_ub[nxt, :, :])
                        T.set_flag("mte2", "v", nxt)
                    T.wait_flag("mte2", "v", cur)
                    T.tile.cast(acc_f32, og_ub[cur, 0, :], "CAST_NONE", h)
                    for m in T.unroll(1, mhc):
                        T.tile.cast(row_f32, og_ub[cur, m, :], "CAST_NONE", h)
                        T.tile.add(acc_f32, acc_f32, row_f32)
                    T.set_flag("v", "mte2", cur)
                    T.wait_flag("mte3", "v", 2)
                    T.tile.cast(xg_ub, acc_f32, "CAST_RINT", h)
                    T.set_flag("v", "mte3", 2)
                    T.wait_flag("v", "mte3", 2)
                    T.copy(xg_ub, x_grad[bid, 0:h])
                    T.set_flag("mte3", "v", 2)
                T.wait_flag("mte3", "v", 2)
                T.wait_flag("v", "mte2", 0)
                T.wait_flag("v", "mte2", 1)

    return expand_bwd_kernel


def _select_h_blk(h: int) -> int:
    """Largest candidate dividing h, else the candidate with the smallest padded length."""
    for blk in H_BLK_CANDIDATES:
        if h % blk == 0:
            return blk
    if h < H_BLK_CANDIDATES[-1]:
        return h
    return min(H_BLK_CANDIDATES, key=lambda blk: -(-h // blk) * blk)


def _fwd_h_blk_ub_bytes(mhc: int, h_pad: int, h_blk: int) -> int:
    """UB bytes of the fwd kernel: whole-token path uses two-slot x_ub and o_ub."""
    if h_blk == h_pad:
        return (4 + 4 * mhc) * h_blk + 32
    tail = h_pad % h_blk
    return (4 + 2 * mhc) * h_blk + (2 + 2 * mhc) * tail + 32


def _select_fwd_h_blk(mhc: int, h: int) -> int:
    """Prefer one whole-token tile when it fits in UB (contiguous mhc-row write, no tail)."""
    if _fwd_h_blk_ub_bytes(mhc, h, h) <= _UB_CAPACITY_BYTES and h % 16 == 0:
        return h
    blk = _select_h_blk(h)
    while blk > 16 and _fwd_h_blk_ub_bytes(mhc, h, blk) > _UB_CAPACITY_BYTES:
        blk //= 2
    return blk


def _bwd_h_blk_ub_bytes(mhc: int, h_pad: int, h_blk: int) -> int:
    """UB bytes of the bwd kernel: whole-token path uses two-slot og_ub + single xg_ub."""
    if h_blk == h_pad:
        return (4 * mhc + 10) * h_blk
    tail = h_pad % h_blk if h_pad >= h_blk else h_pad
    if h_pad < h_blk:
        return (2 * mhc + 10) * tail
    return (2 * mhc + 10) * (h_blk + tail)


def _select_bwd_h_blk(mhc: int, h: int) -> int:
    """Prefer one whole-token tile when it fits in UB (contiguous mhc-row read/write, no tail)."""
    if h % 16 == 0 and _bwd_h_blk_ub_bytes(mhc, h, h) <= _UB_CAPACITY_BYTES:
        return h
    blk = _select_h_blk(h)
    while blk > 16 and _bwd_h_blk_ub_bytes(mhc, h, blk) > _UB_CAPACITY_BYTES:
        blk //= 2
    return blk


def _align_up_16(h: int) -> int:
    """Ascend UB transfers work on 32B (16 bf16) granules; tails must be 16-aligned."""
    return -(-h // 16) * 16


def _ub_bytes(mhc: int, h_pad: int, is_bwd: bool) -> int:
    """UB bytes the compiled kernel allocates for one (mhc, h_pad) pair."""
    if not is_bwd:
        return _fwd_h_blk_ub_bytes(mhc, h_pad, _select_fwd_h_blk(mhc, h_pad))
    h_blk = _select_h_blk(h_pad)
    tail = h_pad % h_blk
    tile = (10 * mhc + 6) * h_blk
    rem = (6 * mhc + 6) * tail
    scratch = 0 if h_pad >= h_blk else 2 * mhc * tail
    if h_pad < h_blk:
        tile = 0
    return tile + rem + scratch


def _check_ub_fits(mhc: int, h_pad: int, is_bwd: bool) -> None:
    needed = _ub_bytes(mhc, h_pad, is_bwd)
    name = "bwd" if is_bwd else "fwd"
    assert needed <= _UB_CAPACITY_BYTES, (
        f"expand_to_mhc_{name} does not support h={h_pad} (h padded to a multiple of 16) with mhc={mhc}: "
        f"the kernel needs {needed} bytes of UB, but a vector core has {_UB_CAPACITY_BYTES}"
    )


_fwd_kernel_cache = {}
_bwd_kernel_cache = {}
_num_vec_cores_cache = {}


def _num_vec_cores(device: torch.device) -> int:
    """Vector cores of the device; cached per device index so a call does not query the driver."""
    index = device.index if device.index is not None else torch.npu.current_device()
    if index not in _num_vec_cores_cache:
        num_vec_cores = torch.npu.get_device_properties(index).vector_core_num
        assert num_vec_cores > 0 and num_vec_cores % VEC_NUM == 0, (
            f"expand_to_mhc needs an even number of vector cores, got {num_vec_cores}"
        )
        _num_vec_cores_cache[index] = num_vec_cores
    return _num_vec_cores_cache[index]


def _get_fwd_kernel(mhc: int, h: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    key = (mhc, h, h_blk, num_vec_cores)
    if key not in _fwd_kernel_cache:
        if h_blk == h:
            _fwd_kernel_cache[key] = _expand_fwd_kernel_manual(mhc, h, h_blk, num_vec_cores)
        else:
            _fwd_kernel_cache[key] = _expand_fwd_kernel(mhc, h, h_blk, num_vec_cores)
    return _fwd_kernel_cache[key]


def _get_bwd_kernel(mhc: int, h: int, h_blk: int, num_vec_cores: int) -> tilelang.JITKernel:
    key = (mhc, h, h_blk, num_vec_cores)
    if key not in _bwd_kernel_cache:
        if h_blk == h:
            _bwd_kernel_cache[key] = _expand_bwd_kernel_manual(mhc, h, h_blk, num_vec_cores)
        else:
            _bwd_kernel_cache[key] = _expand_bwd_kernel(mhc, h, h_blk, num_vec_cores)
    return _bwd_kernel_cache[key]


def expand_to_mhc_fwd(x: torch.Tensor, o: torch.Tensor | None = None) -> torch.Tensor:
    """x: (n, h) bf16 -> o: (n, mhc, h) bf16, each row replicated mhc times."""
    assert x.dim() == 2, f"x must be 2D (n, h), got {tuple(x.shape)}"
    assert x.dtype == torch.bfloat16, f"x must be bfloat16, got {x.dtype}"
    n, h = x.shape
    if o is None:
        mhc = 4
        o = torch.empty((n, mhc, h), dtype=x.dtype, device=x.device)
    mhc = o.shape[1]
    assert tuple(o.shape) == (n, mhc, h), f"o must be ({n}, {mhc}, {h}), got {tuple(o.shape)}"

    h_pad = _align_up_16(h)
    _check_ub_fits(mhc, h_pad, is_bwd=False)
    x = x.contiguous()
    num_vec_cores = _num_vec_cores(x.device)
    if h_pad == h:
        kernel = _get_fwd_kernel(mhc, h, _select_fwd_h_blk(mhc, h), num_vec_cores)
        kernel(x, o)
    else:
        x_pad = torch.zeros(n, h_pad, dtype=x.dtype, device=x.device)
        x_pad[:, :h] = x
        o_pad = torch.empty(n, mhc, h_pad, dtype=x.dtype, device=x.device)
        kernel = _get_fwd_kernel(mhc, h_pad, _select_fwd_h_blk(mhc, h_pad), num_vec_cores)
        kernel(x_pad, o_pad)
        o.copy_(o_pad[:, :, :h])
    return o


def expand_to_mhc_bwd(o_grad: torch.Tensor, x_grad: torch.Tensor | None = None) -> torch.Tensor:
    """o_grad: (n, mhc, h) bf16 -> x_grad: (n, h) bf16 (fp32 sum over mhc)."""
    assert o_grad.dim() == 3, f"o_grad must be 3D (n, mhc, h), got {tuple(o_grad.shape)}"
    assert o_grad.dtype == torch.bfloat16, f"o_grad must be bfloat16, got {o_grad.dtype}"
    n, mhc, h = o_grad.shape
    if x_grad is None:
        x_grad = torch.empty((n, h), dtype=o_grad.dtype, device=o_grad.device)
    assert tuple(x_grad.shape) == (n, h), f"x_grad must be ({n}, {h}), got {tuple(x_grad.shape)}"

    h_pad = _align_up_16(h)
    _check_ub_fits(mhc, h_pad, is_bwd=True)
    o_grad = o_grad.contiguous()
    num_vec_cores = _num_vec_cores(o_grad.device)
    if h_pad == h:
        kernel = _get_bwd_kernel(mhc, h, _select_bwd_h_blk(mhc, h), num_vec_cores)
        kernel(o_grad, x_grad)
    else:
        o_grad_pad = torch.zeros(n, mhc, h_pad, dtype=o_grad.dtype, device=o_grad.device)
        o_grad_pad[:, :, :h] = o_grad
        x_grad_pad = torch.empty(n, h_pad, dtype=o_grad.dtype, device=o_grad.device)
        kernel = _get_bwd_kernel(mhc, h_pad, _select_bwd_h_blk(mhc, h_pad), num_vec_cores)
        kernel(o_grad_pad, x_grad_pad)
        x_grad.copy_(x_grad_pad[:, :h])
    return x_grad


def expand_to_mhc_fwd_ref(x: torch.Tensor, mhc_mult: int) -> torch.Tensor:
    return x.unsqueeze(-2).expand(*x.shape[:-1], mhc_mult, x.shape[-1]).contiguous()


def expand_to_mhc_bwd_ref(o_grad: torch.Tensor) -> torch.Tensor:
    return o_grad.float().sum(dim=-2).to(o_grad.dtype)
