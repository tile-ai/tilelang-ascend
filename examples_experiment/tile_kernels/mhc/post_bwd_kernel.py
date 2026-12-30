"""post_bwd (mHC post-layer backward) kernel for Ascend NPU (TileLang-Ascend).

With n = S * T the token count and mhc the head-combination count, all multiply-adds
run in fp32:

    d_x[n, h]                  = bf16( sum_mo fp32(post_layer_mix[n, mo]) * fp32(d_o[n, mo, h]) )
    d_residual[n, mi, h]       = bf16( sum_mo fp32(comb_res_mix[n, mi, mo]) * fp32(d_o[n, mo, h]) )
    d_post_layer_mix[n, mo]    = sum_h fp32(d_o[n, mo, h]) * fp32(x[n, h])              (float32)
    d_comb_res_mix[n, mi, mo]  = sum_h fp32(residual[n, mi, h]) * fp32(d_o[n, mo, h])   (float32)

`comb_res_mix` is indexed [mi, mo]: row mi of d_residual uses row mi of comb, and
d_comb[mi, mo] is the inner product of residual[mi] with d_o[mo].

Port of TileKernels tile_kernels/mhc/post_kernel.py::mhc_post_bwd (host entry) and
tile_kernels/mhc/post_asc.py (algorithm) to the tilelang-ascend API.

Strategy (Expert mode: explicit UB layout, manual MTE2/V/MTE3 flags, persistent vector cores):
  - vector cores only; every GM <-> UB transfer is a T.copy and all arithmetic is fp32
    (bf16 inputs are cast to fp32 on load, d_x / d_residual are cast back to bf16 once
    with round-to-nearest-even);
  - persistent grid: vector_core_num // 2 blocks (two vector units per block), the vector
    core `vidx = cid * 2 + vid` owns tokens vidx, vidx + nvc, vidx + 2 * nvc, ...;
  - one software pipeline over (token, hidden tile) steps: while step k is computed on
    input slot k % 2, MTE2 prefetches step k + 1 (the next hidden tile, or the first tile
    and the weights of the next token) into the other slot, so the loads of token t + 1
    overlap the epilogue of token t;
  - explicit UB layout (T.annotate_address): the operands that one vector instruction
    reads together start in different 512-byte UB bank-group phases (accumulators phase 0,
    d_o_f32 and the bf16 outputs phase 256, x_f32 / res_f32 / d_o_ub phase 128), which
    removes the bank-group conflicts of the planner layout;
  - instruction-level parallelism: the independent vector instructions of a round are
    issued back-to-back and only rounds are separated by T.pipe_barrier("V"); the
    mhc + 1 weighted sums (d_x and the mhc d_residual rows) use separate accumulators and
    their first term is a Muls (no zero fill); their weight operands are scalar
    variables (T.let) loaded at the top of their scope, ahead of the independent
    accumulator updates, so the load latency is hidden and the step loop contains no
    PipeBarrier<PIPE_ALL> (a UB scalar operand would add one in front of the instruction);
  - the fp32 Reduce2D scratch of the per-token reduction aliases the row accumulators, which
    are dead from the output casts until the next token starts;
  - d_post / d_comb are accumulated in fp32 across the tiles exactly as before and reduced
    once per token with T.reduce_sum (same lowering as the previous version);
  - the arithmetic (operand order, rounding points, reduction) is unchanged, so the four
    outputs are bit-identical to the previous Developer-scheduled version;
  - a tail tile narrower than h_blk is clipped inside the kernel (pad_value on load,
    explicit valid ranges on store), so hidden may be any positive integer.

The host entry point keeps the TileKernels signature. It only asserts shape, dtype and
contiguity, flattens the leading dimensions into n with zero-copy views, chooses h_blk,
checks the UB budget of the explicit layout and launches a cached kernel; it never pads,
copies or converts the tensors.
"""

import tilelang
import torch
from tilelang import language as T

VEC_NUM = 2  # vector cores per block; the core index is vidx = cid * VEC_NUM + vid

# Event id of the first input slot's flags (V -> MTE2 "free" and MTE2 -> V "ready"; slot s uses
# _SLOT_EVT_BASE + s). Event 0 is left to the compiler: the padding branch of copy_gm_to_ub, taken
# for every tail tile narrower than h_blk, synchronizes MTE2_V / MTE3_V / V_MTE2 on event 0, and a
# flag of this kernel on the same (direction, id) pair could be merged with the helper's flag.
_SLOT_EVT_BASE = 6

_EXPERT_PASS_CONFIGS = {
    # Expert mode: flags and the UB layout are written explicitly (no auto sync, no planner).
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}

_UB_CAPACITY_BYTES = 196352  # what the generated code hands to pipe.InitBuffer (one vector core)
_H_BLK_ALIGN = 64  # bf16 rows are 128 B and fp32 rows 256 B wide at this alignment
_H_BLK_HARD_CAP = 4096  # same upper bound as the TileKernels h_blk
_BANK_ROW_BYTES = 512  # UB bank-group period: operands read together must differ in phase

# fp32 Reduce2D scratch (bytes) of T.reduce_sum for a (rows, h_blk) fp32 accumulator, keyed by
# the row count; each entry lists (smallest h_blk, bytes). Values are the
# reduce2d_v2::Reduce2DScratchElements requirement of this TileLang version.
_REDUCE_SCRATCH_BYTES = {
    1: [
        (64, 32),
        (128, 256),
        (192, 160),
        (256, 192),
        (320, 224),
        (384, 256),
        (448, 288),
        (512, 320),
        (576, 448),
        (640, 480),
        (704, 512),
        (768, 544),
        (832, 576),
        (896, 608),
        (960, 640),
        (1024, 672),
        (1088, 736),
        (1152, 768),
        (1216, 800),
        (1280, 832),
        (1344, 864),
        (1408, 896),
        (1472, 928),
        (1536, 960),
        (1600, 1024),
        (1664, 1056),
        (1728, 1088),
        (1792, 1120),
        (1856, 1152),
        (1920, 1184),
        (1984, 1216),
        (2048, 1248),
        (2112, 1312),
        (2176, 1344),
        (2240, 1376),
        (2304, 1408),
        (2368, 1440),
        (2432, 1472),
        (2496, 1504),
        (2560, 1536),
        (2624, 1600),
        (2688, 1632),
        (2752, 1664),
        (2816, 1696),
        (2880, 1728),
        (2944, 1760),
        (3008, 1792),
        (3072, 1824),
        (3136, 1888),
        (3200, 1920),
        (3264, 1952),
        (3328, 1984),
        (3392, 2016),
        (3456, 2048),
        (3520, 2080),
        (3584, 2112),
        (3648, 2176),
        (3712, 2208),
        (3776, 2240),
        (3840, 2272),
        (3904, 2304),
        (3968, 2336),
        (4032, 2368),
        (4096, 2400),
    ],
    2: [
        (64, 704),
        (128, 928),
        (512, 1248),
        (576, 1888),
        (1088, 2400),
        (1600, 2912),
        (2112, 3424),
        (2624, 3936),
        (3136, 4448),
        (3648, 4960),
        (4096, 5216),
    ],
    3: [
        (64, 768),
        (128, 1216),
        (512, 1568),
        (576, 2656),
        (1088, 3424),
        (1600, 4192),
        (2112, 4960),
        (2624, 5728),
        (3136, 6496),
        (3648, 7264),
        (4096, 7520),
    ],
    4: [
        (64, 832),
        (128, 1504),
        (512, 1888),
        (576, 3424),
        (1088, 4448),
        (1600, 5472),
        (2112, 6496),
        (2624, 7520),
        (3136, 8544),
        (3648, 9568),
        (4096, 9824),
    ],
    5: [
        (64, 896),
        (128, 1792),
        (512, 2208),
        (576, 4192),
        (1088, 5472),
        (1600, 6752),
        (2112, 8032),
        (2624, 9312),
        (3136, 10592),
        (3648, 11872),
        (4096, 12128),
    ],
    6: [
        (64, 960),
        (128, 2080),
        (512, 2528),
        (576, 2912),
        (640, 4960),
        (1088, 6496),
        (1600, 8032),
        (2112, 9568),
        (2624, 11104),
        (3136, 12640),
        (3648, 14176),
        (4096, 14432),
    ],
    7: [
        (64, 1024),
        (128, 1088),
        (192, 2368),
        (512, 2848),
        (576, 3296),
        (640, 4704),
        (1088, 7520),
        (1600, 9312),
        (2112, 11104),
        (2624, 12896),
        (3136, 14688),
        (3648, 16480),
        (4096, 16736),
    ],
    8: [
        (64, 576),
        (128, 640),
        (192, 2400),
        (512, 2656),
        (576, 3168),
        (640, 3232),
        (704, 4768),
        (1088, 5312),
        (1216, 8288),
        (1600, 8800),
        (1664, 10336),
        (2112, 10848),
        (2176, 12384),
        (2624, 12896),
        (2688, 14432),
        (3136, 14944),
        (3200, 16480),
        (3648, 16992),
        (3712, 18528),
    ],
    9: [
        (64, 1152),
        (128, 1280),
        (192, 2944),
        (512, 3488),
        (576, 4096),
        (640, 5920),
        (1088, 9568),
        (1600, 11872),
    ],
    16: [
        (64, 1120),
        (128, 1216),
        (192, 4736),
        (512, 5248),
        (576, 6272),
        (640, 6368),
        (704, 9440),
        (1088, 10528),
        (1216, 16512),
        (1600, 17536),
        (1664, 17632),
        (1728, 20608),
    ],
    25: [
        (64, 2176),
        (128, 2432),
        (192, 7552),
        (512, 8608),
        (576, 10304),
        (704, 15264),
        (1088, 16992),
        (1216, 25952),
        (1600, 27648),
        (1664, 24448),
    ],
    36: [
        (64, 2880),
        (128, 3200),
        (192, 10720),
        (320, 10048),
        (384, 10720),
        (512, 12128),
        (576, 14560),
        (704, 21664),
        (1088, 24128),
    ],
    49: [
        (64, 3712),
        (128, 4160),
        (192, 14464),
        (320, 12544),
        (384, 14464),
        (512, 16288),
        (576, 19616),
        (704, 29280),
    ],
    64: [
        (64, 4384),
        (128, 4672),
        (192, 8992),
        (256, 9248),
        (320, 13888),
        (448, 18752),
        (512, 20800),
        (576, 24896),
        (640, 25184),
    ],
}


_scratch_cache: dict = {}


def _reduce_scratch_bytes(rows: int, h_blk: int) -> int:
    """fp32 Reduce2D scratch of T.reduce_sum over (rows, h_blk)."""
    key = (rows, h_blk)
    if key not in _scratch_cache:
        _scratch_cache[key] = _reduce_scratch_bytes_uncached(rows, h_blk)
    return _scratch_cache[key]


def _reduce_scratch_bytes_uncached(rows: int, h_blk: int) -> int:
    table = _REDUCE_SCRATCH_BYTES.get(rows)
    if table is None:
        # Row counts outside the table (mhc >= 9): conservative bound, not an exact value.
        return 320 * rows + 8 * h_blk
    need = 0
    for min_h_blk, nbytes in table:
        if h_blk >= min_h_blk:
            need = nbytes
    if need == 0 or h_blk > table[-1][0]:
        raise AssertionError(f"T.reduce_sum has no verified fp32 plan for {rows} rows x {h_blk} columns")
    return need


_layout_cache: dict = {}


def _ub_layout(mhc: int, h_blk: int) -> tuple[dict, int]:
    """Explicit UB layout: {buffer: byte address} and the total bytes used (memoized).

    Buffers are grouped by bank-group phase (address % 512): a vector instruction must not
    read two operands from the same phase. Per instruction the phases are
        accumulators (0) | d_o_f32 (256) | x_f32 or res_f32 (128)      MulAddDst
        row accumulators (0) | d_o_f32 (256)                            Muls / Axpy
        row accumulators (0) | bf16 outputs (256)                      CAST_RINT
        bf16 inputs d_o_ub (128) | fp32 inputs (x_f32/res_f32 128?)    see below
    x_f32/res_f32 (128) are cast from x_ub/res_ub (0) and d_o_f32 (256) from d_o_ub (128),
    so every cast also reads and writes in different phases.
    """
    if (mhc, h_blk) in _layout_cache:
        return _layout_cache[(mhc, h_blk)]
    pad_mhc = (mhc + 7) // 8 * 8
    hb = h_blk
    plan = [
        ("post_acc", mhc * hb * 4, 0),
        ("comb_acc", mhc * mhc * hb * 4, 0),
        ("row", (mhc + 1) * hb * 4, 0),
        ("res_ub", 2 * mhc * hb * 2, 0),
        ("x_ub", 2 * hb * 2, 0),
        ("d_o_f32", mhc * hb * 4, 256),
        ("d_x_ub", hb * 2, 256),
        ("d_res_ub", mhc * hb * 2, 256),
        ("x_f32", hb * 4, 128),
        ("res_f32", mhc * hb * 4, 128),
        ("d_o_ub", 2 * mhc * hb * 2, 128),
        ("post_ub", 2 * pad_mhc * 4, 0),
        ("comb_ub", 2 * mhc * pad_mhc * 4, 0),
        ("red_comb", mhc * mhc * 4, 0),
        ("red_post", mhc * 4, 0),
    ]
    address = 0
    layout = {}
    for name, size, phase in plan:
        address = (address + 31) // 32 * 32  # every operand / copy address is 32-byte aligned
        address += (phase - address) % _BANK_ROW_BYTES
        layout[name] = address
        address += size
    scratch_bytes = max(_reduce_scratch_bytes(mhc, hb), _reduce_scratch_bytes(mhc * mhc, hb))
    if scratch_bytes <= (mhc + 1) * hb * 4:
        # row is dead from the output casts until the next token's first round: the fp32 Reduce2D
        # scratch of the per-token reduction may share its storage.
        layout["scratch"] = layout["row"]
    else:
        address = (address + 31) // 32 * 32
        layout["scratch"] = address
        address += scratch_bytes
    _layout_cache[(mhc, h_blk)] = (layout, address)
    return layout, address


def _ub_bytes(mhc: int, h_blk: int) -> int:
    """UB bytes the compiled kernel needs for this (mhc, h_blk)."""
    return _ub_layout(mhc, h_blk)[1]


_h_blk_max_cache: dict = {}


def _h_blk_max(mhc: int) -> int:
    if mhc not in _h_blk_max_cache:
        _h_blk_max_cache[mhc] = _h_blk_max_uncached(mhc)
    return _h_blk_max_cache[mhc]


def _h_blk_max_uncached(mhc: int) -> int:
    hb = (_H_BLK_HARD_CAP // _H_BLK_ALIGN) * _H_BLK_ALIGN
    while hb >= _H_BLK_ALIGN:
        try:
            if _ub_bytes(mhc, hb) <= _UB_CAPACITY_BYTES:
                return hb
        except AssertionError:
            pass  # no legal fp32 reduce plan for this width
        hb -= _H_BLK_ALIGN
    raise AssertionError(f"mhc_post_bwd cannot fit mhc={mhc} into one vector core's UB")


def _select_h_blk(h: int, mhc: int) -> int:
    """Prefer the largest 64-aligned tile that divides h (no tail); otherwise the largest
    allowed tile, and the last tile is clipped."""
    h_max = _h_blk_max(mhc)
    if h % _H_BLK_ALIGN == 0 and h <= h_max:
        return h
    b = (min(h, h_max) // _H_BLK_ALIGN) * _H_BLK_ALIGN
    while b >= max(_H_BLK_ALIGN, h_max // 4):  # skip divisors that are "dividing but tiny"
        if h % b == 0:
            return b
        b -= _H_BLK_ALIGN
    return max(_H_BLK_ALIGN, (min(h, h_max) // _H_BLK_ALIGN) * _H_BLK_ALIGN)


def _check_ub_fits(mhc: int, h_blk: int) -> None:
    needed = _ub_bytes(mhc, h_blk)
    assert needed <= _UB_CAPACITY_BYTES, (
        f"mhc_post_bwd does not support mhc={mhc} with h_blk={h_blk}: the kernel needs "
        f"{needed} bytes of UB, but one vector core has {_UB_CAPACITY_BYTES}"
    )


@tilelang.jit(out_idx=[5, 6, 7, 8], pass_configs=_EXPERT_PASS_CONFIGS)
def _post_bwd_kernel(mhc: int, hidden: int, h_blk: int, nvc: int) -> tilelang.JITKernel:
    n = T.symbolic("n")
    pad_mhc = (mhc + 7) // 8 * 8  # comb rows are 32 B aligned
    num_tiles = (hidden + h_blk - 1) // h_blk
    layout, _ = _ub_layout(mhc, h_blk)

    @T.prim_func
    def post_bwd_kernel(
        d_o: T.Tensor((n, mhc, hidden), "bfloat16"),
        residual: T.Tensor((n, mhc, hidden), "bfloat16"),
        x: T.Tensor((n, hidden), "bfloat16"),
        post: T.Tensor((n, mhc), "float32"),
        comb: T.Tensor((n, mhc, mhc), "float32"),
        d_x: T.Tensor((n, hidden), "bfloat16"),
        d_residual: T.Tensor((n, mhc, hidden), "bfloat16"),
        d_post: T.Tensor((n, mhc), "float32"),
        d_comb: T.Tensor((n, mhc * mhc), "float32"),
    ) -> None:
        with T.Kernel(nvc // VEC_NUM, is_npu=True) as (cid, vid):
            vidx = cid * VEC_NUM + vid
            tokens = T.ceildiv(T.max(n - vidx, 0), nvc)  # tokens vidx, vidx + nvc, ... (may be 0)
            steps = tokens * num_tiles
            with T.Scope("V"):
                post_acc = T.alloc_ub((mhc, h_blk), "float32")
                comb_acc = T.alloc_ub((mhc * mhc, h_blk), "float32")
                row = T.alloc_ub((mhc + 1, h_blk), "float32")  # [0] = d_x row, [1 + mi] = d_residual row mi
                res_ub = T.alloc_ub((2, mhc, h_blk), "bfloat16")  # 2 slots: MTE2 writes / V reads
                x_ub = T.alloc_ub((2, h_blk), "bfloat16")
                d_o_f32 = T.alloc_ub((mhc, h_blk), "float32")
                d_x_ub = T.alloc_ub((h_blk,), "bfloat16")  # V writes / MTE3 reads
                d_res_ub = T.alloc_ub((mhc, h_blk), "bfloat16")
                x_f32 = T.alloc_ub((h_blk,), "float32")
                res_f32 = T.alloc_ub((mhc, h_blk), "float32")
                d_o_ub = T.alloc_ub((2, mhc, h_blk), "bfloat16")
                post_ub = T.alloc_ub((2, pad_mhc), "float32")  # weights of tokens t (slot t % 2) and t + 1
                comb_ub = T.alloc_ub((2, mhc, pad_mhc), "float32")
                red_comb = T.alloc_ub((mhc * mhc,), "float32")
                red_post = T.alloc_ub((mhc,), "float32")
                scratch = T.alloc_ub((max(_reduce_scratch_bytes(mhc, h_blk), _reduce_scratch_bytes(mhc * mhc, h_blk)),), "uint8")
                T.annotate_address(
                    {
                        post_acc: layout["post_acc"],
                        comb_acc: layout["comb_acc"],
                        row: layout["row"],
                        res_ub: layout["res_ub"],
                        x_ub: layout["x_ub"],
                        d_o_f32: layout["d_o_f32"],
                        d_x_ub: layout["d_x_ub"],
                        d_res_ub: layout["d_res_ub"],
                        x_f32: layout["x_f32"],
                        res_f32: layout["res_f32"],
                        d_o_ub: layout["d_o_ub"],
                        post_ub: layout["post_ub"],
                        comb_ub: layout["comb_ub"],
                        red_comb: layout["red_comb"],
                        red_post: layout["red_post"],
                        scratch: layout["scratch"],
                    }
                )

                # Flags. 6/7 (_SLOT_EVT_BASE + slot): input slots (V -> MTE2 free, MTE2 -> V ready);
                # 2/3: weight slots (V -> MTE2 free, MTE2 -> S ready); 4: d_x / d_residual buffers
                # (MTE3 -> V free, V -> MTE3 ready); 5: d_post / d_comb buffers (MTE3 -> V free,
                # V -> MTE3 ready). Event 0 is reserved for the compiler (see _SLOT_EVT_BASE).
                T.set_flag("V", "MTE2", _SLOT_EVT_BASE + 0)
                T.set_flag("V", "MTE2", _SLOT_EVT_BASE + 1)
                T.set_flag("V", "MTE2", 2)
                T.set_flag("V", "MTE2", 3)
                T.set_flag("MTE3", "V", 4)
                T.set_flag("MTE3", "V", 5)
                # The weights are bound to fresh scalar variables with T.let (a TIR variable may be
                # bound only once). Passing the UB element itself as the scalar operand would make the
                # codegen emit PipeBarrier<PIPE_ALL> + GetValue in front of every weighted-sum
                # instruction (20 per tile), and every such barrier drains the vector pipe.
                if steps > 0:
                    # Prologue: weights of token 0 and its first hidden tile.
                    T.wait_flag("V", "MTE2", 2)
                    T.copy(post[vidx, 0:mhc], post_ub[0, 0:mhc])
                    T.copy(comb[vidx, 0:mhc, 0:mhc], comb_ub[0, 0:mhc, 0:mhc])
                    T.set_flag("MTE2", "S", 2)
                    T.wait_flag("V", "MTE2", _SLOT_EVT_BASE + 0)
                    T.copy(d_o[vidx, 0:mhc, 0 : T.min(h_blk, hidden)], d_o_ub[0, :, :], pad_value=0.0)
                    T.copy(residual[vidx, 0:mhc, 0 : T.min(h_blk, hidden)], res_ub[0, :, :], pad_value=0.0)
                    T.copy(x[vidx, 0 : T.min(h_blk, hidden)], x_ub[0, :], pad_value=0.0)
                    T.set_flag("MTE2", "V", _SLOT_EVT_BASE + 0)

                for k in T.serial(steps):
                    t = k // num_tiles
                    i_h = k - t * num_tiles
                    bid = vidx + t * nvc
                    cur = k % 2
                    nxt = 1 - cur
                    hs = i_h * h_blk
                    valid = T.min(h_blk, hidden - hs)
                    ws = t % 2  # weight slot of this token

                    # Prefetch step k + 1 (next tile, or the first tile + weights of the next token).
                    if k + 1 < steps:
                        t2 = (k + 1) // num_tiles
                        i2 = k + 1 - t2 * num_tiles
                        bid2 = vidx + t2 * nvc
                        hs2 = i2 * h_blk
                        valid2 = T.min(h_blk, hidden - hs2)
                        if i2 == 0:
                            T.wait_flag("V", "MTE2", 2 + t2 % 2)
                            T.copy(post[bid2, 0:mhc], post_ub[t2 % 2, 0:mhc])
                            T.copy(comb[bid2, 0:mhc, 0:mhc], comb_ub[t2 % 2, 0:mhc, 0:mhc])
                            T.set_flag("MTE2", "S", 2 + t2 % 2)
                        T.wait_flag("V", "MTE2", _SLOT_EVT_BASE + nxt)
                        T.copy(d_o[bid2, 0:mhc, hs2 : hs2 + valid2], d_o_ub[nxt, :, :], pad_value=0.0)
                        T.copy(residual[bid2, 0:mhc, hs2 : hs2 + valid2], res_ub[nxt, :, :], pad_value=0.0)
                        T.copy(x[bid2, hs2 : hs2 + valid2], x_ub[nxt, :], pad_value=0.0)
                        T.set_flag("MTE2", "V", _SLOT_EVT_BASE + nxt)

                    T.wait_flag("MTE2", "V", _SLOT_EVT_BASE + cur)
                    if i_h == 0:
                        T.wait_flag("MTE2", "S", 2 + ws)  # the weights are read by the scalar (GetValue)
                        T.pipe_barrier("V")  # the previous token's reduction is complete
                        T.tile.fill(post_acc, 0.0)
                        T.tile.fill(comb_acc, 0.0)
                    # Round 1: inputs -> fp32 (independent); afterwards the input slot is free.
                    T.tile.cast(d_o_f32, d_o_ub[cur, :, :], "CAST_NONE", mhc * h_blk)
                    T.tile.cast(x_f32, x_ub[cur, :], "CAST_NONE", h_blk)
                    T.tile.cast(res_f32, res_ub[cur, :, :], "CAST_NONE", mhc * h_blk)
                    T.set_flag("V", "MTE2", _SLOT_EVT_BASE + cur)
                    T.pipe_barrier("V")
                    # Rounds 2..mhc+1. The weight loads of a scope are issued at its top, before the
                    # accumulator updates that do not depend on them, so the loads are in flight while the
                    # scalar issues those updates: a scalar UB load returns after ~100 cycles, and a
                    # dependent instruction issued right after its load stalls the scalar with an empty
                    # vector queue. The mhc d_residual rows are handled in groups of up to four.
                    for mo in range(mhc):
                        w_p = T.var("float32")
                        with T.let(w_p, post_ub[ws, mo]):
                            for g4 in range((mhc + 3) // 4):
                                g = g4 * 4
                                w_c0 = T.var("float32")
                                with T.let(w_c0, comb_ub[ws, T.min(g + 0, mhc - 1), mo]):
                                    w_c1 = T.var("float32")
                                    with T.let(w_c1, comb_ub[ws, T.min(g + 1, mhc - 1), mo]):
                                        w_c2 = T.var("float32")
                                        with T.let(w_c2, comb_ub[ws, T.min(g + 2, mhc - 1), mo]):
                                            w_c3 = T.var("float32")
                                            with T.let(w_c3, comb_ub[ws, T.min(g + 3, mhc - 1), mo]):
                                                if g + 0 < mhc:
                                                    T.tile.mul_add_dst(comb_acc[(g + 0) * mhc + mo, :], d_o_f32[mo, :], res_f32[g + 0, :])
                                                if g + 1 < mhc:
                                                    T.tile.mul_add_dst(comb_acc[(g + 1) * mhc + mo, :], d_o_f32[mo, :], res_f32[g + 1, :])
                                                if g + 2 < mhc:
                                                    T.tile.mul_add_dst(comb_acc[(g + 2) * mhc + mo, :], d_o_f32[mo, :], res_f32[g + 2, :])
                                                if g + 3 < mhc:
                                                    T.tile.mul_add_dst(comb_acc[(g + 3) * mhc + mo, :], d_o_f32[mo, :], res_f32[g + 3, :])
                                                if g + 0 < mhc:
                                                    if mo == 0:
                                                        T.tile.mul(row[1 + g + 0, :], d_o_f32[0, :], w_c0)
                                                    else:
                                                        T.tile.axpy(row[1 + g + 0, :], d_o_f32[mo, :], w_c0)
                                                if g + 1 < mhc:
                                                    if mo == 0:
                                                        T.tile.mul(row[1 + g + 1, :], d_o_f32[0, :], w_c1)
                                                    else:
                                                        T.tile.axpy(row[1 + g + 1, :], d_o_f32[mo, :], w_c1)
                                                if g + 2 < mhc:
                                                    if mo == 0:
                                                        T.tile.mul(row[1 + g + 2, :], d_o_f32[0, :], w_c2)
                                                    else:
                                                        T.tile.axpy(row[1 + g + 2, :], d_o_f32[mo, :], w_c2)
                                                if g + 3 < mhc:
                                                    if mo == 0:
                                                        T.tile.mul(row[1 + g + 3, :], d_o_f32[0, :], w_c3)
                                                    else:
                                                        T.tile.axpy(row[1 + g + 3, :], d_o_f32[mo, :], w_c3)
                            if mo == 0:
                                for m in range(mhc):
                                    T.tile.mul_add_dst(post_acc[m, :], d_o_f32[m, :], x_f32)
                                T.tile.mul(row[0, :], d_o_f32[0, :], w_p)
                            else:
                                T.tile.axpy(row[0, :], d_o_f32[mo, :], w_p)
                        T.pipe_barrier("V")
                    # Output round: bf16 rows (the buffers are single, so wait for the previous store).
                    T.wait_flag("MTE3", "V", 4)
                    T.tile.cast(d_x_ub, row[0, :], "CAST_RINT", h_blk)
                    for mi in range(mhc):
                        T.tile.cast(d_res_ub[mi, :], row[1 + mi, :], "CAST_RINT", h_blk)
                    T.set_flag("V", "MTE3", 4)
                    if i_h == num_tiles - 1:
                        T.set_flag("V", "MTE2", 2 + ws)  # weights of this token are no longer needed
                        T.wait_flag("MTE3", "V", 5)
                        T.reduce_sum(post_acc, red_post, dim=-1, tmp=scratch)
                        T.reduce_sum(comb_acc, red_comb, dim=-1, tmp=scratch)
                        T.set_flag("V", "MTE3", 5)
                    # Stores (MTE3 pipe, in order; each waits for its V flag).
                    T.wait_flag("V", "MTE3", 4)
                    T.copy(d_x_ub[0:valid], d_x[bid, hs : hs + valid])
                    if hidden < h_blk:
                        # Single tile narrower than the UB row pitch: a 2D copy of the
                        # compile-time (mhc, hidden) region is lowered as one flat burst over
                        # rows h_blk elements apart in UB, spilling the zero padding of row 0
                        # into rows 1..mhc-1. One copy per row keeps every burst inside one UB row.
                        for m in T.unroll(mhc):
                            T.copy(d_res_ub[m, 0:hidden], d_residual[bid, m, 0:hidden])
                    else:
                        T.copy(d_res_ub[:, 0:valid], d_residual[bid, 0:mhc, hs : hs + valid])
                    T.set_flag("MTE3", "V", 4)
                    if i_h == num_tiles - 1:
                        T.wait_flag("V", "MTE3", 5)
                        T.copy(red_post[0:mhc], d_post[bid, 0:mhc])
                        T.copy(red_comb[0 : mhc * mhc], d_comb[bid, 0 : mhc * mhc])
                        T.set_flag("MTE3", "V", 5)

                # Drain: consume the flags that were set for slots nobody refilled.
                T.wait_flag("V", "MTE2", _SLOT_EVT_BASE + 0)
                T.wait_flag("V", "MTE2", _SLOT_EVT_BASE + 1)
                T.wait_flag("V", "MTE2", 2)
                T.wait_flag("V", "MTE2", 3)
                T.wait_flag("MTE3", "V", 4)
                T.wait_flag("MTE3", "V", 5)

    return post_bwd_kernel


_kernel_cache: dict[tuple[int, int, int, int], tilelang.JITKernel] = {}
_vector_core_nums: dict = {}


def _get_kernel(mhc: int, hidden: int, h_blk: int, nvc: int) -> tilelang.JITKernel:
    key = (mhc, hidden, h_blk, nvc)
    if key not in _kernel_cache:
        _kernel_cache[key] = _post_bwd_kernel(mhc, hidden, h_blk, nvc)
    return _kernel_cache[key]


def _vector_core_num(device: torch.device) -> int:
    """Number of vector cores of the device (two per launched block)."""
    idx = device.index if device.index is not None else torch.npu.current_device()
    if idx not in _vector_core_nums:
        props = torch.npu.get_device_properties(idx)
        nvc = int(props.vector_core_num)
        assert nvc >= 2, f"the device must expose at least two vector cores, got {nvc}"
        _vector_core_nums[idx] = nvc - nvc % VEC_NUM
    return _vector_core_nums[idx]


def _check_tensor(t: torch.Tensor, name: str, dtype: torch.dtype, device: torch.device) -> None:
    assert t.dtype == dtype, f"{name} must be {dtype}, got {t.dtype}"
    assert t.is_contiguous(), f"{name} must be contiguous"
    assert t.device == device, f"{name} must be on {device}, got {t.device}"


def mhc_post_bwd(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    d_o: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of the mHC post layer.

    x:              (..., hidden)        bfloat16
    residual:       (..., mhc, hidden)   bfloat16
    post_layer_mix: (..., mhc, 1)        float32
    comb_res_mix:   (..., mhc, mhc)      float32, indexed [mi, mo]
    d_o:            (..., mhc, hidden)   bfloat16 (upstream gradient)

    All inputs must be contiguous and live on the same device. Returns
    (d_x, d_residual, d_post_layer_mix, d_comb_res_mix) as new tensors whose shapes and
    dtypes match x, residual, post_layer_mix and comb_res_mix respectively.
    """
    assert x.dim() >= 2, f"x must have at least 2 dimensions (..., hidden), got {tuple(x.shape)}"
    assert residual.dim() == x.dim() + 1, (
        f"residual must have one more dimension than x: x={tuple(x.shape)}, residual={tuple(residual.shape)}"
    )
    lead = tuple(x.shape[:-1])
    hidden = x.shape[-1]
    mhc = residual.shape[-2]
    n = 1
    for d in lead:
        n *= d
    assert n >= 1, f"the token count must be at least 1, got {n}"
    assert mhc >= 1, f"mhc must be at least 1, got {mhc}"
    assert hidden >= 1, f"hidden must be at least 1, got {hidden}"

    device = x.device
    _check_tensor(x, "x", torch.bfloat16, device)
    _check_tensor(residual, "residual", torch.bfloat16, device)
    _check_tensor(post_layer_mix, "post_layer_mix", torch.float32, device)
    _check_tensor(comb_res_mix, "comb_res_mix", torch.float32, device)
    _check_tensor(d_o, "d_o", torch.bfloat16, device)

    assert tuple(residual.shape) == (*lead, mhc, hidden), f"residual must have shape {(*lead, mhc, hidden)}, got {tuple(residual.shape)}"
    assert tuple(d_o.shape) == tuple(residual.shape), f"d_o must have shape {tuple(residual.shape)}, got {tuple(d_o.shape)}"
    assert tuple(post_layer_mix.shape) == (*lead, mhc, 1), (
        f"post_layer_mix must have shape {(*lead, mhc, 1)}, got {tuple(post_layer_mix.shape)}"
    )
    assert tuple(comb_res_mix.shape) == (*lead, mhc, mhc), (
        f"comb_res_mix must have shape {(*lead, mhc, mhc)}, got {tuple(comb_res_mix.shape)}"
    )

    h_blk = _select_h_blk(hidden, mhc)
    _check_ub_fits(mhc, h_blk)
    kernel = _get_kernel(mhc, hidden, h_blk, _vector_core_num(device))
    d_x, d_residual, d_post, d_comb = kernel(
        d_o.view(n, mhc, hidden),
        residual.view(n, mhc, hidden),
        x.view(n, hidden),
        post_layer_mix.view(n, mhc),
        comb_res_mix.view(n, mhc, mhc),
    )
    return (
        d_x.view(*lead, hidden),
        d_residual.view(*lead, mhc, hidden),
        d_post.view(*lead, mhc, 1),
        d_comb.view(*lead, mhc, mhc),
    )
