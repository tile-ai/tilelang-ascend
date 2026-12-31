"""Indexer topk ReduceSum — DSA lightning indexer forward (varlen causal)
for Ascend 910B3.

Per varlen segment, per query token s1 (sm_scale = dim ** -0.5):

    score[s1, s2] = (sum_h relu(einsum(q[s1,h,:], k[s2,:])) * w[s1,h]) * sm_scale
    score[s1, s2] = -inf if s2 > s1                      # causal
    topk_vals, topk_idx = topk(score[s1, :], topk)       # descending
Outputs: TopkIndices [S, topk] int32 (-1 tail), ReduceSum (= softmax(topk_vals)) fp32.

Implementation — dual path, exact host dispatch on max_seg_len:
  fast (max_seg_len <= 4096): persistent T.Kernel over QG-token groups;
    Cube: Q/K loads + transposed GEMM -> L0C fp32 -> GM bf16 transit (relu
    on the write); AIV: relay -> head reduce -> causal mask -> topk ->
    softmax -> index fixup.
  generic (any length): same GEMM flow; score built CH columns at a time,
    per-segment topk merged by descending merge_sort into the full topk.
Developer mode, MIX_AIC_1_2 (1 Cube + 2 Vector) per block: Cube owns the
GEMM and transit write, each AIV a token half of every group. Cross-core
handshakes ride the auto CV-sync pass — the "workspace" name prefix of the
transit/ack buffers is load-bearing for its pairing.

Platform constraints in brief: GM->UB copies are single-dtype (relu stays
on the L0C->GM write); per-head products round to bf16 before the fp32
head reduce (golden round point); topk runs on 1D scratch; gather
buffers sized to the 256B GatherMask quantum; flat IndexQ/Weights +
zero-copy launcher views (non-contiguous inputs rejected); host-computed
gemm_v0 kL0Size (L0A budget); pto branches handle their codegen constraints.

Supported domain: q/w/k bf16; heads % 8 == 0 and <= 64; dim % 16 == 0;
topk a power of two in [16, 1024] and <= every segment length. UB/L1
overflow raises ValueError after the host demotes the group tier (QG 8->4,
generic also 2).
"""

import ctypes

import numpy as np
import torch

import tilelang
from tilelang import language as T

try:  # fast raw-stream query (0.9 us vs 33 us for torch.npu.current_stream)
    import torch_npu  # noqa: F401

    _npu_raw_stream = torch_npu._C._npu_getCurrentRawStream
except Exception:  # pragma: no cover - non-NPU import context
    _npu_raw_stream = None

__all__ = [
    "tl_indexer_topk_reducesum_fast",
    "tl_indexer_topk_reducesum_generic",
    "indexer_topk_reducesum_interface",
    "prepare_token_indices",
    "prepare_group_table",
]

_pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}

_UB_CAPACITY = 196352  # A2/A3 UB pool (codegen ASCEND_A2A3_UB_SIZE)
_L1_CAPACITY = 524032  # A2/A3 per-AI-Core L1 pool (codegen ASCEND_A2A3_L1_SIZE)
_L0C_CAPACITY = 128 * 1024
_BN = 32  # K-block width (GEMM N)
_ACK_PER_AIV = 16  # fp32 heartbeat elements per AIV slot (64B, 32B-aligned)
_ACK_TOTAL = 2 * _ACK_PER_AIV


class _CachedLauncher:
    """Low-overhead callable around a compiled tilelang kernel.

    Marshals the ctypes argument vector directly (the stock cython path
    costs ~1 ms per call). ``view_spec`` maps argument positions to
    zero-copy reshape modes for the flat-declared params. The cache slot
    holds strong references to the last call's argument objects (keyed on
    their ``id()`` tuple), so a key hit guarantees the cached pointers are
    still valid; any miss re-marshals. Inputs must be contiguous: an
    implicit reshape copy cannot be retained safely, so non-contiguous
    tensors are rejected before any view.
    """

    __slots__ = (
        "_kernel",
        "_adapter",
        "_lib",
        "_params_len",
        "_key",
        "_args",
        "_args_refs",
        "_dev",
        "_view_spec",
    )

    def __init__(self, kernel, view_spec=None):
        self._kernel = kernel
        adapter = kernel.adapter
        self._adapter = adapter
        self._lib = adapter.lib
        # fast path only for plain all-tensor signatures
        ok = not getattr(adapter, "result_idx", []) and not getattr(adapter, "workspace_idx", [])
        ok = ok and not getattr(adapter, "auto_gm_idx", None)
        self._params_len = len(adapter.params) if ok else -1
        self._key = None
        self._args = None
        self._dev = None
        self._view_spec = view_spec or {}

    def __getattr__(self, name):  # delegate get_kernel_source()/etc.
        return getattr(self._kernel, name)

    @staticmethod
    def _apply_view(t, mode):
        if mode == "flat2d":
            return t.reshape(-1, t.shape[-1])
        if mode == "flat1d":
            return t.reshape(-1)
        return t

    def _marshal(self, args):
        ad = self._adapter
        for t in args:
            if isinstance(t, torch.Tensor) and not t.is_contiguous():
                raise ValueError("kernel tensors must be contiguous")
        tensors = [self._apply_view(t, self._view_spec.get(i, "")) if isinstance(t, torch.Tensor) else t for i, t in enumerate(args)]
        c_args = []
        for t in tensors:
            if not isinstance(t, torch.Tensor):
                return None
            c_args.append(ctypes.c_void_p(t.data_ptr()))
        for _, (bidx, sidx) in ad.dynamic_symbolic_map.items():
            c_args.append(ctypes.c_int64(int(tensors[bidx].shape[sidx])))
        c_args.append(None)  # stream slot (filled per call)
        return c_args

    def __call__(self, *args, stream=-1):
        plen = self._params_len
        if plen == len(args) and (stream == -1 or isinstance(stream, int)):
            key = tuple(map(id, args))
            if key == self._key:
                dev = self._dev
                if stream == -1:
                    stream = _npu_raw_stream(dev) if _npu_raw_stream is not None else torch.npu.current_stream().npu_stream
                c_args = self._args
                c_args[-1] = ctypes.c_void_p(stream)
                self._lib.call(*c_args)
                return
            c_args = self._marshal(args)
            if c_args is not None:
                dev = args[0].get_device()
                if stream == -1:
                    stream = _npu_raw_stream(dev) if _npu_raw_stream is not None else torch.npu.current_stream().npu_stream
                c_args[-1] = ctypes.c_void_p(stream)
                # commit slot (strong refs via _args_refs keep ids and views alive)
                self._key = key
                self._args = c_args
                self._args_refs = args
                self._dev = dev
                self._lib.call(*c_args)
                return
        for t in args:
            if isinstance(t, torch.Tensor) and not t.is_contiguous():
                raise ValueError("kernel tensors must be contiguous")
        args2 = tuple(self._apply_view(t, self._view_spec.get(i, "")) if isinstance(t, torch.Tensor) else t for i, t in enumerate(args))
        self._kernel(*args2)


# ============================================================================
# Fast kernel (persistent grid, score_row [QG, CAP] + single hardware topk)
# ============================================================================

# Per-target jit wrapper cache; the kernel body below is shared between backends.
_JIT_WRAPPERS: dict = {}


def _jit_wrapper(target):
    w = _JIT_WRAPPERS.get(target)
    if w is None:
        if target not in ("ascendc", "pto"):
            raise ValueError(f"target must be 'ascendc' or 'pto', got {target!r}")
        w = tilelang.jit(pass_configs=_pass_configs, target=target)
        _JIT_WRAPPERS[target] = w
    return w


def tl_indexer_topk_reducesum_fast(
    heads,
    dim,
    topk,
    CAP,
    QG=8,
    BN=32,
    grid_size=20,
    sm_scale=None,
    KL0=128,
    target="ascendc",
):
    """Build the fast-path kernel (persistent grid, CAP-wide score rows, single hardware topk)."""
    return _jit_wrapper(target)(_tl_indexer_topk_reducesum_fast_main)(
        heads=heads,
        dim=dim,
        topk=topk,
        CAP=CAP,
        QG=QG,
        BN=BN,
        grid_size=grid_size,
        sm_scale=sm_scale,
        KL0=KL0,
        target=target,
    )


def _tl_indexer_topk_reducesum_fast_main(
    heads,
    dim,
    topk,
    CAP,
    QG=8,
    BN=32,
    grid_size=20,
    sm_scale=None,
    KL0=128,
    target="ascendc",
):
    """(private) fast-path prim_func builder — see the public wrapper above."""
    assert heads % 8 == 0 and heads <= 64, "heads must be % 8 == 0 and <= 64"
    assert dim % 16 == 0, "dim must be a multiple of 16"
    assert topk == tilelang.math.next_power_of_2(topk) and topk >= 16, f"topk must be a power of two >= 16, got {topk}"
    assert CAP in (512, 1024, 2048, 4096), f"CAP must be pow2 in [512,4096], got {CAP}"
    assert CAP % BN == 0, "CAP must be a multiple of BN"
    assert topk <= CAP, "topk must be <= CAP"
    assert QG % 4 == 0, "QG must be a multiple of 4 (AIV-vid split + half-token chain fusion)"
    assert QG * heads % 16 == 0, "GEMM M must be 16-aligned"
    assert KL0 % 16 == 0 and KL0 <= 4095, "KL0 must be % 16 == 0 and <= 4095"
    if sm_scale is None:
        sm_scale = dim**-0.5
    # A positive scale preserves the descending topk order, so it moves
    # after the fp32 reduce (the golden's exact order); non-positive
    # scales keep the per-block product multiply.
    scale_after_reduce = isinstance(sm_scale, (int, float)) and sm_scale > 0

    NBLK = CAP // BN
    TOPK_A = max(topk, 64)  # softmax/idx chain width (compare needs >= 64 fp32)
    P2 = max(2 * topk, 64)  # gather src width: 256B (64-fp32) quantum, -inf padded
    QG2 = QG // 2  # tokens per AIV-vid (contiguous half of the group)
    HALFC = QG2 * heads // 2  # half-token chain width (pto branch)
    HTOK = QG2 // 2  # tokens per pto half-chain

    seq_len = T.symbolic("seq_len")
    batch_plus_one = T.symbolic("batch_plus_one")
    num_groups = T.symbolic("num_groups")
    q_rows = T.symbolic("q_rows")  # = seq_len * heads (flat IndexQ view)
    w_rows = T.symbolic("w_rows")  # = seq_len * heads (flat Weights view)

    dtype = "bfloat16"
    accum_dtype = "float32"
    indices_dtype = "int32"

    @T.prim_func
    def main(
        IndexQ: T.Tensor([q_rows, dim], dtype),  # type: ignore  # flat [S*H, D]
        Weights: T.Tensor([w_rows], dtype),  # type: ignore  # flat [S*H]
        IndexK: T.Tensor([seq_len, dim], dtype),  # type: ignore
        TopkIndices: T.Tensor([seq_len, topk], indices_dtype),  # type: ignore
        ReduceSum: T.Tensor([seq_len, topk], accum_dtype),  # type: ignore
        Offsets: T.Tensor([batch_plus_one], indices_dtype),  # type: ignore
        TokenIndices: T.Tensor([seq_len, 2], indices_dtype),  # type: ignore  # not consumed by the kernels
        GroupTable: T.Tensor([num_groups, 3], indices_dtype),  # type: ignore
        workspace_logits: T.Tensor([grid_size, 2, BN, QG * heads], dtype),  # type: ignore  # C->V transit, 2-slot ping-pong
        workspace_ack: T.Tensor([grid_size, _ACK_TOTAL], accum_dtype),  # type: ignore  # V->C back-pressure
    ):
        with T.Kernel(grid_size, is_npu=True) as (cid, vid):  # MIX_AIC_1_2
            Q_l1 = T.alloc_shared([QG * heads, dim], dtype)
            K_l1 = T.alloc_shared([BN, dim], dtype)
            # explicit 2D L1: inferred-UB breaks the CV pairing; 1D breaks the zN layout
            ack_l1 = T.alloc_shared([1, _ACK_TOTAL], accum_dtype, scope="shared.l1")
            logits_l0c = T.alloc_fragment([BN, QG * heads], accum_dtype)
            relay_ub = T.alloc_shared([BN, QG2 * heads], dtype)
            score_row = T.alloc_shared([QG2, CAP], accum_dtype)
            w_src = T.alloc_shared([QG2 * heads], dtype)
            w_ub = T.alloc_shared([QG2 * heads], accum_dtype)
            ack_ub = T.alloc_shared([_ACK_PER_AIV], accum_dtype)
            logits_f = T.alloc_shared([BN, QG2 * heads], accum_dtype)
            bc_f = T.alloc_shared([BN, QG2 * heads], accum_dtype)
            prod_f = T.alloc_shared([BN, QG2 * heads], dtype)  # golden product round
            score_2d = T.alloc_shared([QG2, BN], accum_dtype)
            t_abs_big = T.alloc_shared([64], accum_dtype)  # arith 256B-quantum safe
            colg2 = T.alloc_shared([QG2, BN], accum_dtype)
            tpart = T.alloc_shared([QG2, BN], accum_dtype)
            # compare dst: packed uint8 predicate (API contract, N/8 bytes)
            mask2 = T.alloc_shared([QG2, BN // 8], "uint8")
            col_1d = T.alloc_shared([BN], accum_dtype)
            relay_ub_h = T.alloc_shared([BN, HALFC], dtype)
            logits_f_h = T.alloc_shared([BN, HALFC], accum_dtype)
            bc_f_h = T.alloc_shared([BN, HALFC], accum_dtype)
            prod_f_h = T.alloc_shared([BN, HALFC], dtype)  # golden product round
            seg_t = T.alloc_shared([HALFC, BN], accum_dtype)
            col_cap = T.alloc_shared([CAP], accum_dtype)
            valid_cap = T.alloc_shared([CAP // 8], "uint8")
            topk_src = T.alloc_shared([CAP], accum_dtype)  # topk needs a 1D Buffer
            topk_dst = T.alloc_shared([P2], accum_dtype)
            val_ub = T.alloc_shared([TOPK_A], accum_dtype)
            idx_f_ub = T.alloc_shared([TOPK_A], accum_dtype)
            e_ub = T.alloc_shared([TOPK_A], accum_dtype)
            softmax_ub = T.alloc_shared([TOPK_A], accum_dtype)
            valid = T.alloc_shared([TOPK_A // 8], "uint8")  # packed compare dst
            idx_ub = T.alloc_shared([TOPK_A], indices_dtype)
            max_ub = T.alloc_shared([1], accum_dtype)
            sum_ub = T.alloc_shared([1], accum_dtype)

            ntask = T.max(0, T.ceildiv(num_groups - cid, grid_size))
            for k in T.serial(ntask):
                bx = k * grid_size + cid
                bos = GroupTable[bx, 0]
                t0 = GroupTable[bx, 1]
                ln = GroupTable[bx, 2]
                t_max = T.min(t0 + QG, ln) - 1  # group's max causally-valid column
                vh = vid * QG2  # this AIV's contiguous token offset

                # pto target: bulk loads only (codegen adds a runtime tail clamp + zero pad)
                if target == "pto":
                    T.copy(IndexQ[(bos + t0) * heads : (bos + t0 + QG) * heads, 0:dim], Q_l1)
                else:
                    if t0 + QG <= ln:
                        T.copy(IndexQ[(bos + t0) * heads : (bos + t0 + QG) * heads, 0:dim], Q_l1)
                    else:
                        for u in T.serial(QG):
                            if t0 + u < ln:
                                T.copy(
                                    IndexQ[(bos + t0 + u) * heads : (bos + t0 + u + 1) * heads, 0:dim],
                                    Q_l1[u * heads : (u + 1) * heads, 0:dim],
                                )
                if target == "pto":
                    T.copy(
                        Weights[(bos + t0 + vh) * heads : (bos + t0 + vh + QG2) * heads],
                        w_src,
                    )
                else:
                    if t0 + vh + QG2 <= ln:
                        T.copy(
                            Weights[(bos + t0 + vh) * heads : (bos + t0 + vh + QG2) * heads],
                            w_src,
                        )
                    else:
                        for u in T.serial(QG2):
                            if t0 + vh + u < ln:
                                T.copy(
                                    Weights[(bos + t0 + vh + u) * heads : (bos + t0 + vh + u + 1) * heads],
                                    w_src[u * heads : (u + 1) * heads],
                                )
                T.copy(w_src, w_ub)  # bf16 -> fp32; no sm_scale here
                T.tile.arith_progression(t_abs_big, t0 + vh, 1, QG2)
                T.tile.fill(ack_ub, 0.0)  # heartbeat payload
                T.tile.fill(score_row, -T.infinity(accum_dtype))  # topk pad + stale-data guard

                # K-block pipeline: NBLK+1 iterations; the +1 drains the last ack
                for j in T.serial(NBLK + 1):
                    k_st = j * BN
                    if j < NBLK:  # noqa: SIM102 (pipeline block structure)
                        if k_st <= t_max:
                            if target == "pto":
                                # bulk K load: runtime tail clamp + causal mask below
                                T.copy(IndexK[bos + k_st : bos + k_st + BN, 0:dim], K_l1)
                            else:
                                if k_st + BN <= ln:
                                    T.copy(IndexK[bos + k_st : bos + k_st + BN, 0:dim], K_l1)
                                else:
                                    # K tail block: per-row guarded load
                                    for i in T.serial(BN):
                                        if k_st + i < ln:
                                            T.copy(IndexK[bos + k_st + i, 0:dim], K_l1[i, 0:dim])
                            # GEMM K x Q^T + transit leg 1: L0C fp32 -> GM bf16 + relu, slot j % 2
                            T.gemm_v0(K_l1, Q_l1, logits_l0c, transpose_B=True, init=True, kL0Size=KL0)
                            T.copy(
                                logits_l0c,
                                workspace_logits[cid, j % 2, 0:BN, 0 : QG * heads],
                                enable_relu=True,
                            )
                    if j >= 1:  # noqa: SIM102 (pipeline block structure)
                        if k_st - BN <= t_max:  # a transit was produced at j-1
                            # V->C back-pressure: wait the ack of j-1 before its slot is reused
                            T.copy(workspace_ack[cid, 0:_ACK_TOTAL], ack_l1[0, 0:_ACK_TOTAL])
                    if j < NBLK:  # noqa: SIM102 (pipeline block structure)
                        if k_st <= t_max:
                            if target == "pto":
                                # pto: half-token wide rows (template needs >= 256B rows, no column slices)
                                for hh in T.serial(2):
                                    T.copy(
                                        workspace_logits[
                                            cid,
                                            j % 2,
                                            0:BN,
                                            vh * heads + hh * HALFC : vh * heads + (hh + 1) * HALFC,
                                        ],
                                        relay_ub_h,
                                    )
                                    T.tile.broadcast(bc_f_h, w_ub[hh * HALFC : (hh + 1) * HALFC], axis=0)  # [HALFC] -> [BN, HALFC]
                                    T.copy(relay_ub_h, logits_f_h)  # bf16 -> fp32 (dense flat)
                                    T.tile.mul(logits_f_h, logits_f_h, bc_f_h)  # fp32 product p * w
                                    T.copy(logits_f_h, prod_f_h)  # fp32 -> bf16 (golden product round)
                                    T.copy(prod_f_h, logits_f_h)  # bf16 -> fp32
                                    if not scale_after_reduce:
                                        T.tile.mul(logits_f_h, logits_f_h, sm_scale)  # non-positive scale fallback
                                    # transpose + in-place add tree (pto has no dim=-1 row reduce)
                                    T.tile.transpose(seg_t, logits_f_h)
                                    for u in T.serial(HTOK):
                                        r = u * heads
                                        # static per-pow2 branch; non-pow2 falls back to reduce_sum
                                        if heads == 64:
                                            T.tile.add(seg_t[r : r + 32, 0:BN], seg_t[r : r + 32, 0:BN], seg_t[r + 32 : r + 64, 0:BN])
                                            T.tile.add(seg_t[r : r + 16, 0:BN], seg_t[r : r + 16, 0:BN], seg_t[r + 16 : r + 32, 0:BN])
                                            T.tile.add(seg_t[r : r + 8, 0:BN], seg_t[r : r + 8, 0:BN], seg_t[r + 8 : r + 16, 0:BN])
                                            T.tile.add(seg_t[r : r + 4, 0:BN], seg_t[r : r + 4, 0:BN], seg_t[r + 4 : r + 8, 0:BN])
                                            T.tile.add(seg_t[r : r + 2, 0:BN], seg_t[r : r + 2, 0:BN], seg_t[r + 2 : r + 4, 0:BN])
                                            T.tile.add(seg_t[r : r + 1, 0:BN], seg_t[r : r + 1, 0:BN], seg_t[r + 1 : r + 2, 0:BN])
                                        elif heads == 32:
                                            T.tile.add(seg_t[r : r + 16, 0:BN], seg_t[r : r + 16, 0:BN], seg_t[r + 16 : r + 32, 0:BN])
                                            T.tile.add(seg_t[r : r + 8, 0:BN], seg_t[r : r + 8, 0:BN], seg_t[r + 8 : r + 16, 0:BN])
                                            T.tile.add(seg_t[r : r + 4, 0:BN], seg_t[r : r + 4, 0:BN], seg_t[r + 4 : r + 8, 0:BN])
                                            T.tile.add(seg_t[r : r + 2, 0:BN], seg_t[r : r + 2, 0:BN], seg_t[r + 2 : r + 4, 0:BN])
                                            T.tile.add(seg_t[r : r + 1, 0:BN], seg_t[r : r + 1, 0:BN], seg_t[r + 1 : r + 2, 0:BN])
                                        elif heads == 16:
                                            T.tile.add(seg_t[r : r + 8, 0:BN], seg_t[r : r + 8, 0:BN], seg_t[r + 8 : r + 16, 0:BN])
                                            T.tile.add(seg_t[r : r + 4, 0:BN], seg_t[r : r + 4, 0:BN], seg_t[r + 4 : r + 8, 0:BN])
                                            T.tile.add(seg_t[r : r + 2, 0:BN], seg_t[r : r + 2, 0:BN], seg_t[r + 2 : r + 4, 0:BN])
                                            T.tile.add(seg_t[r : r + 1, 0:BN], seg_t[r : r + 1, 0:BN], seg_t[r + 1 : r + 2, 0:BN])
                                        elif heads == 8:
                                            T.tile.add(seg_t[r : r + 4, 0:BN], seg_t[r : r + 4, 0:BN], seg_t[r + 4 : r + 8, 0:BN])
                                            T.tile.add(seg_t[r : r + 2, 0:BN], seg_t[r : r + 2, 0:BN], seg_t[r + 2 : r + 4, 0:BN])
                                            T.tile.add(seg_t[r : r + 1, 0:BN], seg_t[r : r + 1, 0:BN], seg_t[r + 1 : r + 2, 0:BN])
                                        else:
                                            T.reduce_sum(
                                                seg_t[u * heads : (u + 1) * heads, 0:BN],
                                                score_2d[hh * HTOK + u, 0:BN],
                                                dim=0,
                                                clear=True,
                                            )
                                        if heads in (8, 16, 32, 64):
                                            T.copy(seg_t[r : r + 1, 0:BN], score_2d[hh * HTOK + u, 0:BN])
                                # no block mask here: the tail [CAP] row mask covers causality
                            else:
                                # transit leg 2 (Vector): this AIV's half, GM bf16 -> UB bf16
                                T.copy(
                                    workspace_logits[cid, j % 2, 0:BN, vh * heads : (vh + QG2) * heads],
                                    relay_ub,
                                )
                                T.tile.broadcast(bc_f, w_ub, axis=0)  # [QG2H] -> [BN, QG2H]
                                T.copy(relay_ub, logits_f)  # bf16 -> fp32 (dense flat)
                                T.tile.mul(logits_f, logits_f, bc_f)  # fp32 product p * w
                                T.copy(logits_f, prod_f)  # fp32 -> bf16 (golden product round)
                                T.copy(prod_f, logits_f)  # bf16 -> fp32
                                if not scale_after_reduce:
                                    T.tile.mul(logits_f, logits_f, sm_scale)  # non-positive scale fallback
                                for u in T.serial(QG2):
                                    # unconditional: the post-reduce mask overwrites invalid cells with -inf
                                    T.reduce_sum(
                                        logits_f[0:BN, u * heads : (u + 1) * heads],
                                        score_2d[u, 0:BN],
                                        dim=-1,
                                        clear=True,
                                    )  # [BN, H] -> [BN] (contiguous head reduce)
                                # causal mask on straddle blocks only (others fully valid)
                                if k_st + BN > t0 + vh:
                                    T.tile.arith_progression(col_1d, k_st, 1, BN)
                                    T.tile.broadcast(colg2, col_1d, axis=0)  # [BN] -> [QG2, BN]
                                    T.tile.broadcast(tpart, t_abs_big[0:QG2], axis=1)  # [QG2] rows
                                    T.tile.compare(mask2, colg2, tpart, "LE")  # col <= t_abs(row)
                                    T.tile.select(
                                        score_2d,
                                        mask2,
                                        score_2d,
                                        -T.infinity(accum_dtype),
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                            # fused QG2-token store (rows stride CAP)
                            T.copy(score_2d, score_row[0:QG2, k_st : k_st + BN])
                            # ack: transit consumed (after the chain, V->MTE3 ordered)
                            T.copy(ack_ub, workspace_ack[cid, vid * _ACK_PER_AIV : (vid + 1) * _ACK_PER_AIV])

                T.tile.fill(val_ub, -T.infinity(accum_dtype))  # pads for topk < TOPK_A
                T.tile.fill(idx_f_ub, -1.0)
                for u in T.serial(QG2):
                    t_abs = t0 + vh + u
                    if t_abs < ln:
                        i_u = t_abs  # causal bound = in-segment position
                        # if_then_else, not T.max: CCE max() overload ambiguity
                        n_eff = T.if_then_else(i_u + 1 > topk, i_u + 1, topk)
                        T.copy(score_row[u, 0:CAP], topk_src)
                        if scale_after_reduce:
                            # golden order: fp32 sum of bf16 products, then * sm_scale
                            T.tile.mul(topk_src, topk_src, sm_scale)
                            if target == "pto":
                                # pto branch: tail causal mask (golden-exact -inf)
                                T.tile.arith_progression(col_cap, 0, 1, CAP)
                                T.tile.compare(valid_cap, col_cap, T.float32(i_u), "LE")
                                T.tile.select(
                                    topk_src,
                                    valid_cap,
                                    topk_src,
                                    -T.infinity(accum_dtype),
                                    "VSEL_TENSOR_SCALAR_MODE",
                                )
                        # -inf pad keeps the 256B-quantised gather in bounds
                        T.tile.fill(topk_dst, -T.infinity(accum_dtype))
                        T.tile.topk(topk_dst, topk_src, topk, n_eff)
                        T.tile.gather_mask(val_ub, topk_dst, "P0101")  # even = vals
                        T.tile.gather_mask(idx_f_ub, topk_dst, "P1010")  # odd = idx
                        # softmax over [TOPK_A] (pads are -inf -> exp 0)
                        T.reduce_max(val_ub, max_ub, dim=-1)
                        T.tile.sub(e_ub, val_ub, max_ub[0])
                        T.tile.exp(e_ub, e_ub)
                        T.reduce_sum(e_ub, sum_ub, dim=-1)
                        T.tile.div(softmax_ub, e_ub, sum_ub[0])
                        # idx fixup: -inf tail positions (idx > i_u) -> -1
                        T.tile.compare(valid, idx_f_ub, T.float32(i_u), "LE")
                        T.tile.select(idx_f_ub, valid, idx_f_ub, -1.0, "VSEL_TENSOR_SCALAR_MODE")
                        T.tile.cast(idx_ub, idx_f_ub, "CAST_ROUND", TOPK_A)
                        T.copy(idx_ub[0:topk], TopkIndices[bos + t_abs, 0:topk])
                        T.copy(softmax_ub[0:topk], ReduceSum[bos + t_abs, 0:topk])

    return main


# ============================================================================
# Generic kernel (CH-streamed score segments + merge_sort pool topk)
# ============================================================================


def tl_indexer_topk_reducesum_generic(
    heads,
    dim,
    topk,
    CH=1024,
    NSEG=5,
    QG=8,
    BN=32,
    grid_size=20,
    sm_scale=None,
    KL0=128,
    target="ascendc",
):
    """Build the generic-path kernel (CH-segmented score + merge_sort pool, any segment length)."""
    return _jit_wrapper(target)(_tl_indexer_topk_reducesum_generic_main)(
        heads=heads,
        dim=dim,
        topk=topk,
        CH=CH,
        NSEG=NSEG,
        QG=QG,
        BN=BN,
        grid_size=grid_size,
        sm_scale=sm_scale,
        KL0=KL0,
        target=target,
    )


def _tl_indexer_topk_reducesum_generic_main(
    heads,
    dim,
    topk,
    CH=1024,
    NSEG=5,
    QG=8,
    BN=32,
    grid_size=20,
    sm_scale=None,
    KL0=128,
    target="ascendc",
):
    """(private) generic-path prim_func builder — see the public wrapper above."""
    assert heads % 8 == 0 and heads <= 64, "heads must be % 8 == 0 and <= 64"
    assert dim % 16 == 0, "dim must be a multiple of 16"
    assert topk == tilelang.math.next_power_of_2(topk) and topk >= 16, f"topk must be a power of two >= 16, got {topk}"
    assert CH % BN == 0 and topk <= CH, "CH must be a multiple of BN and >= topk"
    assert NSEG >= 1, "NSEG must be >= 1"
    assert QG % 2 == 0, "QG must be even (AIV-vid token-half split)"
    assert QG * heads * BN * 4 <= _L0C_CAPACITY, "L0C budget exceeded"
    assert KL0 % 16 == 0 and KL0 <= 4095, "KL0 must be % 16 == 0 and <= 4095"
    if sm_scale is None:
        sm_scale = dim**-0.5
    # Positive scale: applied after the per-element head reduce (the golden's
    # "fp32 sum, then scale" order); non-positive keeps the per-head multiply.
    scale_after_reduce = isinstance(sm_scale, (int, float)) and sm_scale > 0

    NBLK_SEG = CH // BN
    TOPK_A = max(topk, 64)
    P2 = max(2 * topk, 64)  # gather src width: 256B (64-fp32) quantum
    PS = max(topk, 32)  # gather dst width = selected count = P2 // 2
    QG2 = QG // 2  # tokens per AIV-vid (contiguous half of the group)

    seq_len = T.symbolic("seq_len")
    batch_plus_one = T.symbolic("batch_plus_one")
    num_groups = T.symbolic("num_groups")
    q_rows = T.symbolic("q_rows")
    w_rows = T.symbolic("w_rows")

    dtype = "bfloat16"
    accum_dtype = "float32"
    indices_dtype = "int32"

    @T.prim_func
    def main(
        IndexQ: T.Tensor([q_rows, dim], dtype),  # type: ignore
        Weights: T.Tensor([w_rows], dtype),  # type: ignore
        IndexK: T.Tensor([seq_len, dim], dtype),  # type: ignore
        TopkIndices: T.Tensor([seq_len, topk], indices_dtype),  # type: ignore
        ReduceSum: T.Tensor([seq_len, topk], accum_dtype),  # type: ignore
        Offsets: T.Tensor([batch_plus_one], indices_dtype),  # type: ignore
        TokenIndices: T.Tensor([seq_len, 2], indices_dtype),  # type: ignore  # not consumed by the kernels
        GroupTable: T.Tensor([num_groups, 3], indices_dtype),  # type: ignore
        workspace_logits: T.Tensor([grid_size, QG * heads, BN], dtype),  # type: ignore  # C->V transit, single slot
        workspace_ack: T.Tensor([grid_size, _ACK_TOTAL], accum_dtype),  # type: ignore  # V->C back-pressure
    ):
        with T.Kernel(grid_size, is_npu=True) as (cid, vid):  # MIX_AIC_1_2
            # ---- L1 / L0C / K-loop UB chain: identical to the fast path ----
            Q_l1 = T.alloc_shared([QG * heads, dim], dtype)
            K_l1 = T.alloc_shared([BN, dim], dtype)
            # explicit 2D L1: inferred-UB breaks the CV pairing; 1D breaks the zN layout
            ack_l1 = T.alloc_shared([1, _ACK_TOTAL], accum_dtype, scope="shared.l1")
            logits_l0c = T.alloc_fragment([QG * heads, BN], accum_dtype)
            relay_ub = T.alloc_shared([QG2 * heads, BN], dtype)
            w_src = T.alloc_shared([QG2 * heads], dtype)
            w_ub = T.alloc_shared([QG2 * heads], accum_dtype)
            ack_ub = T.alloc_shared([_ACK_PER_AIV], accum_dtype)
            logits_f32 = T.alloc_shared([heads, BN], accum_dtype)
            prod_bf16 = T.alloc_shared([heads, BN], dtype)  # golden product round
            bc_2d = T.alloc_shared([heads, BN], accum_dtype)
            causal = T.alloc_shared([heads, BN // 8], "uint8")  # packed compare dst
            w_1d = T.alloc_shared([heads], accum_dtype)
            col_1d = T.alloc_shared([BN], accum_dtype)
            score_u = T.alloc_shared([BN], accum_dtype)
            score_seg = T.alloc_shared([QG2, CH], accum_dtype)  # local columns [0, CH)
            seg_src = T.alloc_shared([CH], accum_dtype)
            seg_dst = T.alloc_shared([P2], accum_dtype)  # + -inf pad
            seg_val = T.alloc_shared([PS], accum_dtype)  # gather dst width
            seg_idx = T.alloc_shared([PS], accum_dtype)
            seg_pairs = T.alloc_shared([2 * topk], accum_dtype)
            pool = T.alloc_shared([QG2, 2 * topk], accum_dtype)  # (val, idx) pairs, global idx
            pool_row = T.alloc_shared([P2], accum_dtype)  # gather src, 256B-quantised
            merged = T.alloc_shared([4 * topk], accum_dtype)
            # ---- tail chain (identical to the fast path) ----
            val_ub = T.alloc_shared([TOPK_A], accum_dtype)
            idx_f_ub = T.alloc_shared([TOPK_A], accum_dtype)
            e_ub = T.alloc_shared([TOPK_A], accum_dtype)
            softmax_ub = T.alloc_shared([TOPK_A], accum_dtype)
            valid = T.alloc_shared([TOPK_A // 8], "uint8")  # packed compare dst
            idx_ub = T.alloc_shared([TOPK_A], indices_dtype)
            max_ub = T.alloc_shared([1], accum_dtype)
            sum_ub = T.alloc_shared([1], accum_dtype)

            ntask = T.max(0, T.ceildiv(num_groups - cid, grid_size))
            for k in T.serial(ntask):
                bx = k * grid_size + cid
                bos = GroupTable[bx, 0]
                t0 = GroupTable[bx, 1]
                ln = GroupTable[bx, 2]
                t_max = T.min(t0 + QG, ln) - 1
                vh = vid * QG2  # this AIV's contiguous token offset

                # pto target: bulk loads only (codegen adds a runtime tail clamp + zero pad)
                if target == "pto":
                    T.copy(IndexQ[(bos + t0) * heads : (bos + t0 + QG) * heads, 0:dim], Q_l1)
                else:
                    if t0 + QG <= ln:
                        T.copy(IndexQ[(bos + t0) * heads : (bos + t0 + QG) * heads, 0:dim], Q_l1)
                    else:
                        for u in T.serial(QG):
                            if t0 + u < ln:
                                T.copy(
                                    IndexQ[(bos + t0 + u) * heads : (bos + t0 + u + 1) * heads, 0:dim],
                                    Q_l1[u * heads : (u + 1) * heads, 0:dim],
                                )
                if target == "pto":
                    T.copy(
                        Weights[(bos + t0 + vh) * heads : (bos + t0 + vh + QG2) * heads],
                        w_src,
                    )
                else:
                    if t0 + vh + QG2 <= ln:
                        T.copy(
                            Weights[(bos + t0 + vh) * heads : (bos + t0 + vh + QG2) * heads],
                            w_src,
                        )
                    else:
                        for u in T.serial(QG2):
                            if t0 + vh + u < ln:
                                T.copy(
                                    Weights[(bos + t0 + vh + u) * heads : (bos + t0 + vh + u + 1) * heads],
                                    w_src[u * heads : (u + 1) * heads],
                                )
                T.copy(w_src, w_ub)  # bf16 -> fp32; no sm_scale here
                T.tile.fill(ack_ub, 0.0)  # heartbeat payload

                # CH-segment loop; serialized back-pressure (one slot, trailing acks inert)
                for sg in T.serial(NSEG):
                    seg_lo = sg * CH
                    if seg_lo <= t_max:
                        T.tile.fill(score_seg, -T.infinity(accum_dtype))
                        for j in T.serial(NBLK_SEG):
                            k_st = seg_lo + j * BN  # global column (causal frame)
                            if k_st <= t_max:
                                if k + sg + j > 0:
                                    T.copy(workspace_ack[cid, 0:_ACK_TOTAL], ack_l1[0, 0:_ACK_TOTAL])
                                if target == "pto":
                                    # bulk K load: runtime tail clamp + causal mask
                                    T.copy(IndexK[bos + k_st : bos + k_st + BN, 0:dim], K_l1)
                                else:
                                    if k_st + BN <= ln:
                                        T.copy(IndexK[bos + k_st : bos + k_st + BN, 0:dim], K_l1)
                                    else:
                                        for i in T.serial(BN):
                                            if k_st + i < ln:
                                                T.copy(IndexK[bos + k_st + i, 0:dim], K_l1[i, 0:dim])
                                T.gemm_v0(
                                    Q_l1,
                                    K_l1,
                                    logits_l0c,
                                    transpose_B=True,
                                    init=True,
                                    kL0Size=KL0,
                                )
                                T.copy(
                                    logits_l0c,
                                    workspace_logits[cid, 0 : QG * heads, 0:BN],
                                    enable_relu=True,
                                )
                                # this AIV's contiguous half (disjoint halves)
                                T.copy(
                                    workspace_logits[cid, vh * heads : (vh + QG2) * heads, 0:BN],
                                    relay_ub,
                                )
                                for u in T.serial(QG2):
                                    t_abs = t0 + vh + u
                                    T.copy(w_ub[u * heads : (u + 1) * heads], w_1d)
                                    T.tile.broadcast(bc_2d, w_1d, axis=1)
                                    T.copy(relay_ub[u * heads : (u + 1) * heads, 0:BN], logits_f32)
                                    T.tile.mul(logits_f32, logits_f32, bc_2d)  # fp32 product p * w
                                    T.copy(logits_f32, prod_bf16)  # golden product round
                                    T.copy(prod_bf16, logits_f32)
                                    if not scale_after_reduce:
                                        T.tile.mul(logits_f32, logits_f32, sm_scale)  # non-positive scale fallback
                                    T.tile.arith_progression(col_1d, k_st, 1, BN)
                                    T.tile.broadcast(bc_2d, col_1d, axis=0)
                                    T.tile.compare(causal, bc_2d, T.float32(t_abs), "LE")
                                    T.tile.select(
                                        logits_f32,
                                        causal,
                                        logits_f32,
                                        -T.infinity(accum_dtype),
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                                    T.reduce_sum(logits_f32, score_u, dim=0, clear=True)
                                    if scale_after_reduce:
                                        # golden order: fp32 head sum, then * sm_scale
                                        # (a positive scale keeps the -inf cells -inf)
                                        T.tile.mul(score_u, score_u, sm_scale)
                                    # local column inside the CH segment
                                    T.copy(score_u, score_seg[u, j * BN : j * BN + BN])
                                # ack: transit consumed (after the chain)
                                T.copy(
                                    ack_ub,
                                    workspace_ack[cid, vid * _ACK_PER_AIV : (vid + 1) * _ACK_PER_AIV],
                                )
                        for u in T.serial(QG2):
                            t_abs = t0 + vh + u
                            if t_abs < ln:
                                i_u = t_abs
                                T.copy(score_seg[u, 0:CH], seg_src)
                                # if_then_else, not T.max/T.min: CCE overload ambiguity
                                in_range = i_u + 1 - seg_lo
                                seg_valid = T.if_then_else(
                                    in_range < CH,
                                    T.if_then_else(in_range > topk, in_range, topk),
                                    T.if_then_else(topk < CH, CH, topk),
                                )
                                T.tile.fill(seg_dst, -T.infinity(accum_dtype))  # pad
                                T.tile.topk(seg_dst, seg_src, topk, seg_valid)
                                T.tile.gather_mask(seg_val, seg_dst, "P0101")
                                T.tile.gather_mask(seg_idx, seg_dst, "P1010")
                                # local -> global column frame
                                T.tile.add(seg_idx, seg_idx, T.float32(seg_lo))
                                # scalar interleave back into (val, idx) pairs
                                for i in T.serial(topk):
                                    seg_pairs[2 * i] = seg_val[i]
                                    seg_pairs[2 * i + 1] = seg_idx[i]
                                if sg == 0:
                                    T.copy(seg_pairs, pool[u, 0 : 2 * topk])
                                else:
                                    T.tile.merge_sort(merged, pool[u, 0 : 2 * topk], seg_pairs)  # stable descending 2-way merge
                                    T.copy(merged[0 : 2 * topk], pool[u, 0 : 2 * topk])

                T.tile.fill(val_ub, -T.infinity(accum_dtype))
                T.tile.fill(idx_f_ub, -1.0)
                for u in T.serial(QG2):
                    t_abs = t0 + vh + u
                    if t_abs < ln:
                        i_u = t_abs
                        T.tile.fill(pool_row, -T.infinity(accum_dtype))  # pad
                        T.copy(pool[u, 0 : 2 * topk], pool_row[0 : 2 * topk])
                        T.tile.gather_mask(val_ub, pool_row, "P0101")
                        T.tile.gather_mask(idx_f_ub, pool_row, "P1010")
                        T.reduce_max(val_ub, max_ub, dim=-1)
                        T.tile.sub(e_ub, val_ub, max_ub[0])
                        T.tile.exp(e_ub, e_ub)
                        T.reduce_sum(e_ub, sum_ub, dim=-1)
                        T.tile.div(softmax_ub, e_ub, sum_ub[0])
                        T.tile.compare(valid, idx_f_ub, T.float32(i_u), "LE")
                        T.tile.select(idx_f_ub, valid, idx_f_ub, -1.0, "VSEL_TENSOR_SCALAR_MODE")
                        T.tile.cast(idx_ub, idx_f_ub, "CAST_ROUND", TOPK_A)
                        T.copy(idx_ub[0:topk], TopkIndices[bos + t_abs, 0:topk])
                        T.copy(softmax_ub[0:topk], ReduceSum[bos + t_abs, 0:topk])

    return main


# ============================================================================
# Host side: data preparation + detection + gates + dispatch entry
# ============================================================================


def _next_pow2(n):
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _pick_kl0_size(m_rows, dim):
    """Largest gemm_v0 kL0Size whose big-side tile fits the L0A/L0B slot; 0 when none fits."""
    for kl0 in (128, 64, 32, 16):
        if kl0 > dim:
            continue
        steps = -(-dim // kl0)
        budget = 65536 if steps == 1 else 32768
        if m_rows * kl0 * 2 <= budget:
            return kl0
    return 0


def _off_list(offsets):
    """Fetch the offsets content once per interface call (one synchronizing
    D2H; every consumer reuses the list)."""
    return [int(x) for x in offsets.detach().cpu().tolist()]


def prepare_token_indices(offsets, off_list=None):
    """Build TokenIndices [sum(S), 2] int32 (batch_id, position) from cu_seqlens."""
    if off_list is None:
        off_list = _off_list(offsets)
    off = np.asarray(off_list, dtype=np.int64)
    lens = off[1:] - off[:-1]
    total = int(lens.sum()) if lens.size else 0
    if total == 0:
        return torch.zeros((0, 2), dtype=torch.int32).to(offsets.device)
    batch = np.repeat(np.arange(lens.size, dtype=np.int32), lens)
    starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
    pos = np.arange(total, dtype=np.int64) - starts[batch.astype(np.int64)]
    ti = np.stack((batch, pos.astype(np.int32)), axis=1)
    return torch.from_numpy(ti).to(offsets.device)


def prepare_group_table(offsets, qg, off_list=None):
    """Build GroupTable [num_groups, 3] int32 (bos, t0_local, seq_len) — qg-token groups per segment."""
    if off_list is None:
        off_list = _off_list(offsets)
    off = np.asarray(off_list, dtype=np.int64)
    lens = off[1:] - off[:-1] if off.size > 1 else np.zeros(0, dtype=np.int64)
    counts = (lens + qg - 1) // qg
    n_groups = int(counts.sum()) if counts.size else 0
    if n_groups == 0:
        return torch.zeros((0, 3), dtype=torch.int32).to(offsets.device)
    seg = np.repeat(np.arange(lens.size, dtype=np.int64), counts)
    base = np.concatenate(([0], np.cumsum(counts)[:-1]))  # first group id per segment
    g = np.arange(n_groups, dtype=np.int64) - base[seg]
    gt = np.stack((off[seg], g * qg, lens[seg]), axis=1).astype(np.int32)
    return torch.from_numpy(gt).to(offsets.device)


def _get_cube_core_num(default=20):
    """Query the device cube-core count (persistent grid constant; 910B3 = 20)."""
    try:
        if torch.npu.is_available():
            n = torch.npu.get_device_properties(0).cube_core_num
            if isinstance(n, int) and n > 0:
                return n
    except Exception:  # pragma: no cover - fall back on probe failure
        pass
    return default


def _max_seg_len(offsets, off_list=None):
    if off_list is None:
        off_list = _off_list(offsets)
    return max((off_list[b + 1] - off_list[b] for b in range(len(off_list) - 1)), default=0)


def _detect_dispatch(offsets, off_list=None):
    """Exact (non-heuristic) host detection: 'fast' | 'generic'."""
    return "fast" if _max_seg_len(offsets, off_list) <= 4096 else "generic"


def _fast_gate_ok(heads, dim, topk, CAP, QG, BN=32):
    """Host feasibility check: fast-path domain + per-AIV UB / Cube L1 / L0A budget models."""
    if not (heads % 8 == 0 and heads <= 64):
        return False
    if topk != _next_pow2(topk) or topk < 16 or topk > 1024:
        return False
    if CAP not in (512, 1024, 2048, 4096) or topk > CAP:
        return False
    qg_h = QG * heads
    if qg_h * BN * 4 > _L0C_CAPACITY:
        return False
    if QG % 4 != 0:
        return False  # AIV-vid token-half split + half-token chain fusion
    if (QG * heads + BN) * dim * 2 + _ACK_TOTAL * 4 > _L1_CAPACITY:
        return False
    qg2_h = (QG // 2) * heads
    topk_a = max(topk, 64)
    k_phase = (
        qg2_h * BN * 2  # relay_ub bf16 (per AIV)
        + qg2_h * BN * 4 * 2  # logits_f + bc_f (fused full-tile chain)
        + qg2_h * BN * 2  # prod_f bf16 (golden product round)
        + 64 * 4  # t_abs_big (arith 256B-quantum safe)
        + (QG // 2) * BN * 4 * 3  # colg2 + tpart + mask2 (fused post-reduce mask)
        + qg2_h * 2
        + qg2_h * 4  # w_src bf16 + w_ub fp32 (per AIV)
        + BN * 4  # col_1d
        + (QG // 2) * BN * 4  # score_2d (per-block token scores)
        + 64  # ack_ub
    )
    p2 = max(2 * topk, 64)
    topk_phase = (
        CAP * 4  # topk_src
        + p2 * 4  # topk_dst (256B gather quantum)
        + 4 * topk_a * 4
        + topk_a * 4
        + topk_a  # val/idx_f/e/softmax + idx_ub + valid
        + 8
    )
    # The planner packs buffers disjointly; the auto tmp is one shared
    # buffer sized by its largest user.
    tmp_shared = max(16 * CAP, (heads // 2) * BN * 4)
    total = (QG // 2) * CAP * 4 + k_phase + topk_phase + tmp_shared + 2 * 1024
    return total < _UB_CAPACITY


def _generic_gate_ok(heads, dim, topk, CH=1024, QG=8, BN=32):
    """Host mirror of the generic-path domain + exact per-AIV UB / Cube L1
    budget model (the L1 staging bound is identical to the fast gate)."""
    if not (heads % 8 == 0 and heads <= 64):
        return False
    if topk != _next_pow2(topk) or topk < 16 or topk > 1024:
        return False
    CH = max(CH, _next_pow2(topk))
    if CH % BN != 0 or topk > CH:
        return False
    qg_h = QG * heads
    if qg_h * BN * 4 > _L0C_CAPACITY:
        return False
    if (QG * heads + BN) * dim * 2 + _ACK_TOTAL * 4 > _L1_CAPACITY:
        return False
    qg2_h = (QG // 2) * heads
    topk_a = max(topk, 64)
    k_phase = (
        qg2_h * BN * 2
        + heads * BN * 4 * 2
        + heads * BN * 2  # prod_bf16 (golden product round)
        + heads * BN * 4
        + qg2_h * 2
        + qg2_h * 4
        + heads * 4
        + BN * 4 * 2
    )
    p2 = max(2 * topk, 64)
    ps = max(topk, 32)
    seg_phase = (
        CH * 4  # seg_src
        + p2 * 4  # seg_dst (256B gather quantum)
        + 2 * ps * 4  # seg_val + seg_idx (gather dst width)
        + 2 * topk * 4  # seg_pairs
        + p2 * 4  # pool_row (256B gather quantum)
        + 4 * topk * 4  # merged
        + 16 * CH  # auto topk tmp (ascendc)
    )
    tail_phase = 4 * topk_a * 4 + topk_a * 4 + topk_a + 8
    total = (
        (QG // 2) * CH * 4  # score_seg (persists across the sg loop, per AIV)
        + (QG // 2) * 2 * topk * 4  # pool (persists, per AIV)
        + max(k_phase, seg_phase, tail_phase)
        + 8 * 1024
    )
    return total < _UB_CAPACITY


_BUILD_CACHE: dict = {}

# content-keyed memo: the tables are pure functions of (offsets contents, qg),
# so the key is the content — no tensor-identity staleness caveat.
_TABLE_CACHE: dict = {}
_TABLE_CACHE_LIMIT = 64


def _cached_token_indices(offsets, off_list):
    key = ("ti", tuple(off_list), str(offsets.device))
    hit = _TABLE_CACHE.get(key)
    if hit is None:
        hit = prepare_token_indices(offsets, off_list)
        if len(_TABLE_CACHE) >= _TABLE_CACHE_LIMIT:
            _TABLE_CACHE.clear()
        _TABLE_CACHE[key] = hit
    return hit


def _cached_group_table(offsets, off_list, qg):
    key = ("gt", tuple(off_list), qg, str(offsets.device))
    hit = _TABLE_CACHE.get(key)
    if hit is None:
        hit = prepare_group_table(offsets, qg, off_list)
        if len(_TABLE_CACHE) >= _TABLE_CACHE_LIMIT:
            _TABLE_CACHE.clear()
        _TABLE_CACHE[key] = hit
    return hit


def _run_fast(q, weights, k, topk, offsets, token_indices, off_list, backend="ascendc"):
    """Launch the fast kernel (max_seg_len <= 4096 contract already validated)."""
    seq_len, heads, dim = q.shape
    device = q.device
    grid_size = _get_cube_core_num()
    max_seg = _max_seg_len(offsets, off_list)
    CAP = max(512, _next_pow2(max_seg))
    # QG tier: 8 when the UB/L1 models fit, else 4
    QG = 8 if CAP <= 2048 else 4
    if QG == 8 and not _fast_gate_ok(heads, dim, topk, CAP, QG):
        QG = 4
    if not _fast_gate_ok(heads, dim, topk, CAP, QG):
        raise ValueError(
            f"fast path infeasible (heads={heads}, dim={dim}, topk={topk}, CAP={CAP}, QG={QG}): "
            "no QG tier in (8, 4) fits the UB/L1 budgets — reduce topk, reduce heads*dim, "
            "use a shorter max segment, or dispatch='generic'"
        )
    if backend == "pto" and CAP > 2048:
        # pto fast at CAP=4096 exceeds the UB budget; route to generic (output-equivalent)
        return _run_generic(q, weights, k, topk, offsets, token_indices, off_list, backend)

    group_table = _cached_group_table(offsets, off_list, QG)
    kl0 = _pick_kl0_size(QG * heads, dim)
    if kl0 == 0:
        raise ValueError(f"fast path infeasible: no kL0Size fits L0A for M={QG * heads}, dim={dim}")
    topk_indices = torch.zeros((seq_len, topk), dtype=torch.int32, device=device)
    topk_score = torch.zeros((seq_len, topk), dtype=torch.float32, device=device)
    workspace_logits = torch.empty((grid_size, 2, _BN, QG * heads), dtype=torch.bfloat16, device=device)
    workspace_ack = torch.empty((grid_size, 2 * 16), dtype=torch.float32, device=device)

    key = ("fast", backend, heads, dim, topk, CAP, QG, grid_size, kl0)
    func = _BUILD_CACHE.get(key)
    if func is None:
        kernel = tl_indexer_topk_reducesum_fast(
            heads=heads,
            dim=dim,
            topk=topk,
            CAP=CAP,
            QG=QG,
            BN=_BN,
            grid_size=grid_size,
            KL0=kl0,
            target=backend,
        )
        # cached low-overhead launch path: raw [S, H, D] q / [S, H] weights
        # are viewed flat inside
        func = _CachedLauncher(kernel, view_spec={0: "flat2d", 1: "flat1d"})
        _BUILD_CACHE[key] = func

    func(
        q,
        weights,
        k,
        topk_indices,
        topk_score,
        offsets,
        token_indices,
        group_table,
        workspace_logits,
        workspace_ack,
    )
    return topk_indices, topk_score


def _run_generic(q, weights, k, topk, offsets, token_indices, off_list, backend="ascendc"):
    """Launch the generic kernel (any segment length)."""
    seq_len, heads_in, dim = q.shape
    device = q.device
    grid_size = _get_cube_core_num()
    # Pad the head dimension to a multiple of 16 for the AscendC vector
    # chain: [H, BN] tiles whose row count is not a multiple of 16 fall
    # under the vector engine's minimum physical footprint (UB copy
    # overflow at H=8/24/40/56); zero-padded heads contribute exact zeros
    # to every product and the head sum. PTO keeps the original H.
    if backend == "ascendc":
        heads = ((heads_in + 15) // 16) * 16
    else:
        heads = heads_in
    if heads > heads_in:
        q_launch = torch.zeros((seq_len, heads, dim), dtype=q.dtype, device=device)
        q_launch[:, :heads_in, :] = q
        weights_launch = torch.zeros((seq_len, heads), dtype=weights.dtype, device=device)
        weights_launch[:, :heads_in] = weights
    else:
        q_launch = q
        weights_launch = weights
    max_seg = _max_seg_len(offsets, off_list)
    CH = max(1024, _next_pow2(topk))
    NSEG = (max_seg + CH - 1) // CH
    # QG tier: 8 -> 4 -> 2 (QG=2 is the rescue tier for large dims)
    QG = 8
    if not _generic_gate_ok(heads, dim, topk, CH, QG):
        QG = 4
        if not _generic_gate_ok(heads, dim, topk, CH, QG):
            QG = 2
    if not _generic_gate_ok(heads, dim, topk, CH, QG):
        raise ValueError(
            f"generic path infeasible (heads={heads}, dim={dim}, topk={topk}, CH={CH}, QG={QG}): "
            "topk must be a power of two in [16, 1024] and no QG tier in (8, 4, 2) fits "
            "the UB/L1 budgets — reduce topk or heads*dim"
        )

    group_table = _cached_group_table(offsets, off_list, QG)
    kl0 = _pick_kl0_size(QG * heads, dim)
    if kl0 == 0:
        raise ValueError(f"generic path infeasible: no kL0Size fits L0A for M={QG * heads}, dim={dim}")
    topk_indices = torch.zeros((seq_len, topk), dtype=torch.int32, device=device)
    topk_score = torch.zeros((seq_len, topk), dtype=torch.float32, device=device)
    workspace_logits = torch.empty((grid_size, QG * heads, _BN), dtype=torch.bfloat16, device=device)
    workspace_ack = torch.empty((grid_size, 2 * 16), dtype=torch.float32, device=device)

    key = ("generic", backend, heads, dim, topk, CH, NSEG, QG, grid_size, kl0)
    func = _BUILD_CACHE.get(key)
    if func is None:
        kernel = tl_indexer_topk_reducesum_generic(
            heads=heads,
            dim=dim,
            topk=topk,
            CH=CH,
            NSEG=NSEG,
            QG=QG,
            BN=_BN,
            grid_size=grid_size,
            KL0=kl0,
            target=backend,
        )
        func = _CachedLauncher(kernel, view_spec={0: "flat2d", 1: "flat1d"})
        _BUILD_CACHE[key] = func

    func(
        q_launch,
        weights_launch,
        k,
        topk_indices,
        topk_score,
        offsets,
        token_indices,
        group_table,
        workspace_logits,
        workspace_ack,
    )
    return topk_indices, topk_score


def indexer_topk_reducesum_interface(
    q,
    weights,
    k,
    topk,
    offsets,
    dtype="bfloat16",
    dispatch="auto",
    backend="ascendc",
):
    """Host entry: varlen lightning-indexer forward topk + reducesum.

    Returns (TopkIndices int32, ReduceSum fp32); inputs must be contiguous.
    """
    if q.dim() != 3 or weights.dim() != 2 or k.dim() != 2:
        raise ValueError(f"rank mismatch: q {tuple(q.shape)}, w {tuple(weights.shape)}, k {tuple(k.shape)}")
    seq_len, heads, dim = q.shape
    if weights.shape != (seq_len, heads) or k.shape != (seq_len, dim):
        raise ValueError(f"shape mismatch: q {tuple(q.shape)}, w {tuple(weights.shape)}, k {tuple(k.shape)}")
    if not (q.is_contiguous() and weights.is_contiguous() and k.is_contiguous() and offsets.is_contiguous()):
        raise ValueError(
            "q/weights/k/offsets must be contiguous (call .contiguous() on non-contiguous "
            f"views), got q={q.is_contiguous()}, weights={weights.is_contiguous()}, "
            f"k={k.is_contiguous()}, offsets={offsets.is_contiguous()}"
        )
    if dtype not in ("bfloat16", "bf16", "float32"):
        # accept the bfloat16 family only — the precision path is fixed bf16
        raise ValueError(f"only bfloat16 inputs are supported, got {dtype!r}")
    if q.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise ValueError(f"q/weights/k must be bfloat16, got {q.dtype}/{weights.dtype}/{k.dtype}")
    if offsets.dtype != torch.int32:
        raise ValueError(f"offsets must be int32, got {offsets.dtype}")
    if heads % 8 != 0 or heads > 64:
        raise ValueError(f"heads must be % 8 == 0 and <= 64, got {heads}")
    if dim % 16 != 0:
        raise ValueError(f"dim must be a multiple of 16, got {dim}")
    if topk != _next_pow2(topk) or topk < 16 or topk > 1024:
        raise ValueError(f"topk must be a power of two in [16, 1024], got {topk}")
    if dispatch not in ("auto", "fast", "generic"):
        raise ValueError(f"dispatch must be auto/fast/generic, got {dispatch!r}")
    if backend not in ("ascendc", "pto"):
        raise ValueError(f"backend must be ascendc/pto, got {backend!r}")

    # single synchronizing D2H per call; every consumer reuses the list
    off_list = _off_list(offsets)
    for b in range(len(off_list) - 1):
        seg_len = off_list[b + 1] - off_list[b]
        if seg_len < topk:
            raise ValueError(f"varlen segment {b} has length {seg_len} < topk {topk}")

    token_indices = _cached_token_indices(offsets, off_list)  # not consumed by the kernels

    if dispatch == "auto":
        dispatch = _detect_dispatch(offsets, off_list)
    if dispatch == "fast":
        if _max_seg_len(offsets, off_list) > 4096:
            raise ValueError("dispatch='fast' requires max segment length <= 4096; use dispatch='generic'")
        return _run_fast(q, weights, k, topk, offsets, token_indices, off_list, backend)
    return _run_generic(q, weights, k, topk, offsets, token_indices, off_list, backend)
