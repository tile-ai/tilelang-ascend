"""Tests for the AscendVidReduction Pass.

Tests ``src/transform/ascend_vid_reduction.cc`` which handles the C:V=1:2
(``threads=2``) scenario in Developer mode.

Each test compiles a kernel with ``threads=2`` (or ``threads=1`` as
baseline), runs on NPU, and compares against a torch reference.  If the
Pass transforms the IR incorrectly, the kernel produces wrong results
or crashes.

Scenarios covered (mirroring patterns from
``examples/developer_mode/sparse_flash_attn_developer_only_vid_reduce.py``,
``gelu_mul_developer.py``, ``flash_attn_bshd_developer.py``):

1. **UB allocation + UB copy** — UB first dim halved, GM vid offset.
2. **T.Parallel loop (1D)** — tile op size and loop extent halved.
3. **Skip-set + workspace loop offset** — ``T.copy(KV[b_i, idx_ub[bi_i],
   g_i, :D], kv_ub)`` where GM index contains UB BufferLoad, triggering
   ``buffers_skip_vid_reduction`` so ``kv_ub`` shape is preserved, and
   ``T.copy(kv_ub, ws[cid, bi_i, :])`` where kv_ub is in skip set,
   loop-var vid offset (``!ub_was_vid_reduced`` path).
4. **T.tile ops** — ``T.tile.mul/add/exp`` size halved (``IsTileOp``).
5. **T.tile + T.Parallel** — ``for h_i, j in T.Parallel(v_block, D):
   acc_o[h_i, j] = acc_o[h_i, j] * m_i_prev[h_i]``
   (``LoopVarUsedInVidReducedUbFirstDim``).
6. **T.tile + for range** — ``for h_i in range(block_M):
    T.tile.div(acc_o[h_i, :], ...)`` (``LoopVarUsedInVidReducedUbFirstDim``).
6b. **T.tile + for range, whole-block [1, N] row temp** — row split must
    not halve the tile-op size.
6c. **T.tile + zero-offset first-row slice** — only whole-buffer accesses
    are split; a first-row slice of a halved buffer keeps its size.
7. **BufferRegion** — ``T.copy(ws[cid, 0:v_block, :], acc_s_ub_)`` GM slice
   → UB (``ModifyBufferRegions``).
8. **Baseline threads=1** — Pass is a no-op.
9. **Broadcast axis=0** — ``T.tile.broadcast(c_ub, bias_ub, axis=0)``: the
   per-column source stays whole on every VID, the destination rows are
   split and the broadcast shapes follow them.
10. **Broadcast of a shared source** — the source is produced by a tile op:
   every operand of that op stays whole as well.
11. **Reduce along rows is rejected** — ``T.reduce_sum(a_ub, colsum_ub,
    dim=0)`` cannot be split across the VIDs, so ``threads=2`` is a
    compile error instead of a partial result.
12. **Broadcast of a Cube tile row** — ``T.tile.broadcast(out_ub,
    c_ub[0:1, :], axis=0)`` after ``T.copy(C_L0, c_ub)``: the whole UB
    reads the complete tile back from the Cube workspace on every VID.
13. **Broadcast of batch views** — a 3-D source and destination broadcast
    per batch: only the leading axis of a buffer is split, so the view
    keeps its shape.
14. **sigmoid / clamp / round tile ops** — unary high-level API count
   halved; the AscendC ``calCount`` must match the halved per-sub-core
   buffer.  An oversized count overruns into adjacent scratch space and
   stays numerically invisible, so the regression is asserted on the
   generated source.
15. **skip-set buffer + round tile op** — the count follows the data
    buffers: with skip-set (indirect GM addressing) buffers kept whole,
    the count must stay whole too (the always-halved workspace slot must
    not drive count halving).
16. **Whole UB copied to L1** — a UB kept whole by a broadcast is sent to L1
    through the Cube workspace: every VID writes the whole tile to the same
    workspace offset, so the write stays inside the workspace.
17. **Broadcast of 2-D block views** — a loop over 64-row views of 128-row
    buffers: the views keep their row count and a row picked by the loop
    follows the split of its buffer.
18. **Broadcast shapes of block views** — asserted on the generated source
    for an axis=1 block view, whose numeric result is not checked here.
19. **Whole buffers in other data movements** — a buffer kept whole by a
    broadcast is written to GM, copied to and from another UB buffer, looped
    over, and reduced; see the four tests at the end of this file.
"""

import re

import pytest
import tilelang
import tilelang.language as T
import torch
import tvm


def region_view(buffer, *ranges):
    """Build an explicit ``BufferRegion`` view of ``buffer``.

    An inline slice such as ``buf[0:1, :]`` is parsed as a BufferLoad, which
    ``T.tile.broadcast`` does not accept as an operand. Each range is given as
    ``lo`` and ``hi`` rows; ``Range`` itself takes the end, not the length.
    """
    return tvm.tir.BufferRegion(buffer, [tvm.ir.Range.from_min_extent(lo, hi - lo) for lo, hi in ranges])


def block_view(buffer, lo, length, *tail):
    """A view of ``length`` rows of ``buffer`` starting at row ``lo``.

    The row count is a Python integer so that ``T.tile.broadcast`` can compare
    the shapes of two views whose start depends on a loop variable.
    """
    ranges = [tvm.ir.Range.from_min_extent(lo, length)]
    ranges += [tvm.ir.Range.from_min_extent(0, n) for n in tail]
    return tvm.tir.BufferRegion(buffer, ranges)


pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@pytest.fixture(scope="session", autouse=True)
def clear_cache():
    tilelang.cache.clear_cache()
    yield


@pytest.fixture
def setup_random_seed():
    torch.manual_seed(0)
    yield


# ============================================================
# 1) GM -> UB -> GM identity (UB allocation + UB copy)
#
# Mirrors: T.copy(Q[..., :D], q_l1) / T.copy(acc_o_half, Output[...])
# Pass: a_ub first dim halved, GM indices get vid offset.
# ============================================================


def gm_ub_gm_identity(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(a_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_gm_ub_gm_identity(setup_random_seed, target):
    M, N, block_M, block_N = 1024, 128, 128, 128
    func = tilelang.compile(gm_ub_gm_identity(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a, rtol=1e-2, atol=1e-2)


# ============================================================
# 2) 1D T.Parallel elementwise (for i in T.Parallel(v_block):)
#
# Mirrors: for i in T.Parallel(v_block):
#              m_i[i] = T.max(m_i[i], m_i_prev[i])
# Pass: a_ub/c_ub first (only) dim halved, tile op size halved.
# ============================================================


def parallel_elementwise_1d(M, block_M, dtype="float16"):
    m_num = M // block_M

    @T.prim_func
    def main(A: T.Tensor((M,), dtype), C: T.Tensor((M,), dtype)):
        with T.Kernel(m_num, threads=2, is_npu=True) as (cid):
            bx = cid % m_num
            a_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M,), dtype)
            T.copy(A[bx * block_M], a_ub)
            for i in T.Parallel(block_M):
                c_ub[i] = a_ub[i] * 2.0 + 1.0
            T.copy(c_ub, C[bx * block_M])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_parallel_elementwise_1d(setup_random_seed, target):
    M, block_M = 1024, 128
    func = tilelang.compile(parallel_elementwise_1d(M, block_M), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, dtype=torch.float16).npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    ref = a * 2.0 + 1.0
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 3) Skip-set + workspace loop offset (dual buffer: kv_ub + kv_tail_ub)
#
# Mirrors the reference pattern:
#   T.copy(KV[b_i, indices_ub_[bi_i], g_i, :D], kv_ub)       # GM->UB, skip!
#   T.copy(KV[b_i, indices_ub_[bi_i], g_i, D:], kv_tail_ub)  # GM->UB, skip!
#   T.copy(kv_ub, workspace_1[cid, bi_i, :])                  # UB->GM ws (output)
#   T.copy(kv_tail_ub, workspace_2[cid, bi_i, :])             # UB->GM ws (output)
#
# Pass (IndicesContainUbBufferLoad + !ub_was_vid_reduced in
# ascend_vid_reduction.cc):
#   * GM index `idx_ub[bi_i]` contains UB BufferLoad
#     -> kv_ub AND kv_tail_ub added to buffers_skip_vid_reduction,
#        shape NOT halved (skip-set)
#   * idx_ub (normal UB) IS halved: BI -> BI // 2
#   * for bi_i loop halved (bi_i indexes vid-reduced idx_ub)
#   * vid offset injected into ws[cid, bi_i + vid*(BI//2), :] via the
#     !ub_was_vid_reduced loop-var path: since kv_ub is in skip set (not
#     vid-reduced), the GM index gets vid offset through current_loops_
#     + GmDimNeedsVidOffset instead of the standard vid*ub_shape[0] path
#
# Uses 4D GM index (KV[b_i, idx_ub[bi_i], g_i, :D]) matching the
# reference example so the codegen generates a constant mask=1.
# ws1/ws2 are declared as outputs (out_idx) to avoid GM->GM copy.
# ============================================================


def gm_gather_skip_set_dual(B, SKV, G, D_full, D_main, D_tail, BI, dtype="float16"):
    block_num = B * 4

    @T.prim_func
    def main(
        KV: T.Tensor((B, SKV, G, D_full), dtype),
        IDX: T.Tensor((B, 4, G, BI), "int32"),
        ws1: T.Tensor((block_num, BI, D_main), dtype),
        ws2: T.Tensor((block_num, BI, D_tail), dtype),
    ):
        with T.Kernel(block_num, threads=2, is_npu=True) as (cid):
            b_i = cid // 4
            s_i = cid % 4
            g_i = 0

            idx_ub = T.alloc_shared((BI,), "int32")
            kv_ub = T.alloc_shared((D_main,), dtype)
            kv_tail_ub = T.alloc_shared((D_tail,), dtype)

            T.copy(IDX[b_i, s_i, g_i, 0:BI], idx_ub)

            for bi_i in range(BI):
                T.copy(KV[b_i, idx_ub[bi_i], g_i, :D_main], kv_ub)
                T.copy(KV[b_i, idx_ub[bi_i], g_i, D_main:], kv_tail_ub)
                T.copy(kv_ub, ws1[cid, bi_i, :])
                T.copy(kv_tail_ub, ws2[cid, bi_i, :])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_skip_set_dual_buffer(setup_random_seed, target):
    """kv_ub/kv_tail_ub in skip set; gather via 4D GM index; ws loop offset."""
    B, SKV, G, D_full, D_main, D_tail, BI = 1, 256, 1, 128, 64, 64, 64
    block_num = B * 4

    func = tilelang.compile(
        gm_gather_skip_set_dual(B, SKV, G, D_full, D_main, D_tail, BI), out_idx=[2, 3], pass_configs=pass_configs, target=target
    )
    kv = torch.randn(B, SKV, G, D_full, dtype=torch.float16).npu()
    idx = torch.arange(BI, dtype=torch.int32).npu().repeat(B * 4 * G).reshape(B, 4, G, BI)
    torch.npu.synchronize()

    ws1, ws2 = func(kv, idx)
    torch.npu.synchronize()

    ref_ws1 = torch.empty_like(ws1)
    ref_ws2 = torch.empty_like(ws2)
    for cid in range(block_num):
        b_i = cid // 4
        s_i = cid % 4
        for bi_i in range(BI):
            kv_idx = idx[b_i, s_i, 0, bi_i].item()
            ref_ws1[cid, bi_i, :] = kv[b_i, kv_idx, 0, :D_main]
            ref_ws2[cid, bi_i, :] = kv[b_i, kv_idx, 0, D_main:]

    torch.testing.assert_close(ws1, ref_ws1, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ws2, ref_ws2, rtol=1e-2, atol=1e-2)


# ============================================================
# 4) T.tile ops (IsTileOp: binary/unary/scalar/compare/sin-cos)
#
# Mirrors: T.tile.mul(temp_ub, a1_ub, temp_ub) / T.tile.exp(temp_ub, temp_ub)
#          (from gelu_mul_developer.py)
# Pass: tile op last size arg halved (ModifyTileOpSize in ascend_vid_reduction.cc).
# Covers all tile op categories in IsTileOp() as a single chained pipeline
# where each step's output feeds the next, so any incorrect size halving
# propagates to the final result sin(a + sqrt(e)) + cos(a):
#   binary_op: add/sub/max/min/mul/div — chain reduces to temp=1
#   unary_op:  exp/sqrt/relu — temp = sqrt(e)
#   scalar_op: leaky_relu/axpy — temp = a + sqrt(e)
#   sin/cos:   sin(temp) + cos(a) — final output
#   compare:   compare(GT) — Pass processes size, result not in output chain
# ============================================================


def tile_ops_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            b_ub = T.alloc_shared((block_M, block_N), dtype)
            temp_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)

            # binary_op: add/sub/max/min/mul/div — chain: temp = 1
            T.tile.add(temp_ub, a_ub, a_ub)  # temp = 2a
            T.tile.sub(temp_ub, temp_ub, a_ub)  # temp = a
            T.tile.max(temp_ub, temp_ub, a_ub)  # temp = a
            T.tile.min(temp_ub, temp_ub, a_ub)  # temp = a
            T.tile.mul(temp_ub, temp_ub, a_ub)  # temp = a^2
            T.tile.add(temp_ub, temp_ub, 1.0)  # temp = a^2 + 1
            T.tile.div(temp_ub, temp_ub, temp_ub)  # temp = 1

            # unary_op: exp/sqrt/relu — temp = sqrt(e)
            T.tile.exp(temp_ub, temp_ub)  # temp = e
            T.tile.sqrt(temp_ub, temp_ub)  # temp = sqrt(e)
            T.tile.relu(temp_ub, temp_ub)  # temp = sqrt(e)

            # scalar_op: leaky_relu/axpy — temp = a + sqrt(e)
            T.tile.leaky_relu(temp_ub, temp_ub, 0.1)  # temp = sqrt(e)
            T.tile.axpy(temp_ub, a_ub, 1.0)  # temp = a + sqrt(e)

            # sin/cos: b = sin(temp) + cos(a) = sin(a + sqrt(e)) + cos(a)
            T.tile.sin(b_ub, temp_ub)  # b = sin(a + sqrt(e))
            T.tile.cos(temp_ub, a_ub)  # temp = cos(a)
            T.tile.add(b_ub, b_ub, temp_ub)  # b = sin(a + sqrt(e)) + cos(a)

            # compare (Pass processes its size; result not in output chain)
            T.tile.compare(temp_ub, a_ub, 0.0, "GT")

            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc"])
def test_vid_reduction_tile_ops(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_ops_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    af = a.float()
    sqrt_e = torch.sqrt(torch.exp(torch.tensor(1.0)))
    ref = (torch.sin(af + sqrt_e) + torch.cos(af)).half()
    torch.testing.assert_close(b, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 4b) cast / mul_add_dst / silu tile ops
#
# Mirrors: T.tile.cast(w0, w_half0, "CAST_NONE", dim_per_core) /
#          T.tile.mul_add_dst(state0, x_ub, w3) / T.tile.silu(y_ub, tmp)
#          (from causal_conv1d_decode.py)
# Pass: tile op last size arg halved (ModifyTileOpSize +
# IsTileOp in ascend_vid_reduction.cc).
# Chain: a16 -> cast fp32 -> mul_add_dst (acc += a*a) -> silu ->
# cast back to fp16, so any incorrect size halving propagates to
# the final result silu(a + a^2).
# ============================================================


def tile_cast_ops_kernel(M, N, block_M, block_N):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), "float16"), B: T.Tensor((M, N), "float16")):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), "float16")
            w_ub = T.alloc_shared((block_M, block_N), "float16")
            a_f32 = T.alloc_shared((block_M, block_N), "float32")
            w_f32 = T.alloc_shared((block_M, block_N), "float32")
            out_f32 = T.alloc_shared((block_M, block_N), "float32")
            b_ub = T.alloc_shared((block_M, block_N), "float16")

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(A[bx * block_M, by * block_N], w_ub)

            # cast: last arg is the element count
            T.tile.cast(a_f32, a_ub, "CAST_NONE", block_M * block_N)
            T.tile.cast(w_f32, w_ub, "CAST_NONE", block_M * block_N)

            # mul_add_dst: a_f32 = w_f32 * w_f32 + a_f32
            T.tile.mul_add_dst(a_f32, w_f32, w_f32)

            # silu: out = a / (1 + exp(-a))
            T.tile.silu(out_f32, a_f32)

            # cast back to fp16
            T.tile.cast(b_ub, out_f32, "CAST_RINT", block_M * block_N)

            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc"])
def test_vid_reduction_tile_cast_ops(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_cast_ops_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    af = a.float()
    acc = af + af * af
    ref = (acc / (1.0 + torch.exp(-acc))).half()
    torch.testing.assert_close(b, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 5) T.tile + T.Parallel (LoopVarUsedInVidReducedUbFirstDim)
#
# Mirrors: for h_i, j in T.Parallel(v_block, D):
#              acc_o[h_i, j] = acc_o[h_i, j] * m_i_prev[h_i]
# Pass: UB first dim halved, T.Parallel extent halved.
# ============================================================


def tile_parallel_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            scale_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.fill(scale_ub, 2.0)
            for h_i, j in T.Parallel(block_M, block_N):
                c_ub[h_i, j] = a_ub[h_i, j] * scale_ub[h_i]
            T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_parallel(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 128, 128
    func = tilelang.compile(tile_parallel_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(a)
    torch.npu.synchronize()
    ref = a * 2.0
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 6) T.tile + for range (LoopVarUsedInVidReducedUbFirstDim)
#
# Mirrors: for h_i in range(block_M):
#              T.tile.div(acc_o[h_i, :], acc_o[h_i, :], sumexp[h_i])
# Pass: UB first dim halved, for range extent halved.
# ============================================================


def tile_range_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            scale_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.fill(scale_ub, 3.0)
            T.copy(a_ub, c_ub)
            for h_i in range(block_M):
                T.tile.mul(c_ub[h_i, :], c_ub[h_i, :], scale_ub[h_i])
            T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_range(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 128, 128
    func = tilelang.compile(tile_range_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(a)
    torch.npu.synchronize()
    ref = a * 3.0
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 6b) T.tile + for range with whole-block [1, N] row temp
#     (row split must not halve the tile-op size)
#
# Mirrors:
#   for i in range(block_M):
#       T.tile.cast(row, src[i : i + 1, :], "CAST_NONE", N)
#       T.copy(row, dst[i : i + 1, :])
# Pass: the loop extent is halved (row split via the GM<->UB vid offset
# plus the [block_M, N] UB first-dim halving), but the [1, N] row
# temp's first extent 1 is clamped to 1 (shape unchanged), so the
# tile-op size must NOT be halved again. Before the fix the Cast count
# was halved while the UB->UB row copy kept the full extent, leaving
# the second half of every row uninitialized.
# ============================================================


def tile_range_row_temp_cast(M, N, block_M, block_N):
    m_num = M // block_M

    @T.prim_func
    def main(A: T.Tensor((M, N), "float16"), B: T.Tensor((M, N), "float32")):
        with T.Kernel(m_num, threads=2, is_npu=True) as (cid):
            bx = cid % m_num
            src = T.alloc_shared((block_M, block_N), "float16")
            row = T.alloc_shared((1, block_N), "float32")
            dst = T.alloc_shared((block_M, block_N), "float32")
            T.copy(A[bx * block_M, 0], src)
            for i in range(block_M):
                T.tile.cast(row, src[i : i + 1, :], "CAST_NONE", block_N)
                T.copy(row, dst[i : i + 1, :])
            T.copy(dst, B[bx * block_M, 0])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_range_row_temp_cast(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_range_row_temp_cast(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(b, a.float(), rtol=1e-2, atol=1e-2)


def tile_range_row_temp_relu(M, N, block_M, block_N):
    m_num = M // block_M

    @T.prim_func
    def main(A: T.Tensor((M, N), "float16"), B: T.Tensor((M, N), "float16")):
        with T.Kernel(m_num, threads=2, is_npu=True) as (cid):
            bx = cid % m_num
            src = T.alloc_shared((block_M, block_N), "float16")
            row = T.alloc_shared((1, block_N), "float16")
            dst = T.alloc_shared((block_M, block_N), "float16")
            T.copy(A[bx * block_M, 0], src)
            for i in range(block_M):
                T.tile.relu(row, src[i : i + 1, :])
                T.copy(row, dst[i : i + 1, :])
            T.copy(dst, B[bx * block_M, 0])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_range_row_temp_relu(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_range_row_temp_relu(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(b, torch.relu(a), rtol=1e-2, atol=1e-2)


# ============================================================
# 6c) T.tile + zero-offset first-row slice of a halved buffer
#     (halve only whole-buffer accesses, not offset == 0 alone)
#
# Mirrors:
#   T.tile.cast(row[:, 64:128], src[0:1, :], "CAST_NONE", 64)
# src [64, 64] is vid-halved to [32, 64], but this cast only touches its
# first row (64 elements, offset 0), not the whole buffer.  The tile-op
# count / access_ptr extent must stay 64; halving it would leave the last
# 32 target elements (row[:, 96:128]) untouched.
# ============================================================


def tile_first_row_slice_cast(M, N):
    @T.prim_func
    def main(A: T.Tensor((M, N), "float16"), B: T.Tensor((2, 128), "float32")):
        with T.Kernel(1, threads=2, is_npu=True) as _cid:
            src = T.alloc_shared((M, N), "float16")
            row = T.alloc_shared((1, 128), "float32")
            T.copy(A, src)
            T.tile.fill(row, -1.0)
            T.tile.cast(row[:, 64:128], src[0:1, :], "CAST_NONE", 64)
            T.copy(row, B[0, 0])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_first_row_slice_cast(setup_random_seed, target):
    M, N = 64, 64
    func = tilelang.compile(tile_first_row_slice_cast(M, N), out_idx=[1], pass_configs=pass_configs, target=target)
    src = func.get_kernel_source()
    if target == "ascendc":
        # Fill uses the full row (mask 128); the cast must also keep the full
        # 64-element first-row slice instead of the erroneous 32.
        masks = re.findall(r"SetVectorMask<uint8_t>\(\(uint64_t\)0, (\d+)\);", src)
        assert masks[-1] == "64", masks
    else:
        # PTO derives the tile shape from the access_ptr extent: the first-row
        # slice must stay 1x64 instead of the erroneous 1x32.
        assert "TileUbDataND<half, 1, 64, 1, 64>" in src, src
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    expected = torch.full((2, 128), -1.0, dtype=torch.float32).npu()
    expected[0, 64:] = a[0].float()
    expected[1, 64:] = a[32].float()
    torch.testing.assert_close(b, expected, rtol=1e-2, atol=1e-2)


# ============================================================
# 7) BufferRegion (ModifyBufferRegions: GM slice -> UB)
#
# Mirrors: T.copy(workspace_3[cid, 0:v_block, :], acc_s_ub_)
# Pass: GM BufferRegion Range.min += vid * ub_new_shape[0],
#       region extent halved.
# ============================================================


def buffer_region_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        C: T.Tensor((M, N), dtype),
        ws: T.Tensor((m_num * n_num, block_M, block_N), dtype),
    ):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            out_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(a_ub, ws[cid, 0:block_M, :])
            T.copy(ws[cid, 0:block_M, :], out_ub)
            T.copy(out_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_buffer_region(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 128, 128
    func = tilelang.compile(
        buffer_region_kernel(M, N, block_M, block_N), out_idx=[1], workspace_idx=[2], pass_configs=pass_configs, target=target
    )
    a = torch.randn(M, N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(c, a, rtol=1e-2, atol=1e-2)


# ============================================================
# 8) Baseline: threads=1 (no vid reduction)
#
# With threads=1 the Pass is a no-op.  The kernel should produce
# correct results without any UB halving or vid offset injection.
# ============================================================


def gm_ub_gm_identity_t1(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=1, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.copy(a_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_no_vid_reduction_threads1_identity(setup_random_seed, target):
    M, N, block_M, block_N = 1024, 128, 128, 128
    func = tilelang.compile(gm_ub_gm_identity_t1(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N).half().npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a, rtol=1e-2, atol=1e-2)


def parallel_elementwise_1d_t1(M, block_M, dtype="float16"):
    m_num = M // block_M

    @T.prim_func
    def main(A: T.Tensor((M,), dtype), C: T.Tensor((M,), dtype)):
        with T.Kernel(m_num, threads=1, is_npu=True) as (cid):
            bx = cid % m_num
            a_ub = T.alloc_shared((block_M,), dtype)
            c_ub = T.alloc_shared((block_M,), dtype)
            T.copy(A[bx * block_M], a_ub)
            for i in T.Parallel(block_M):
                c_ub[i] = a_ub[i] * 2.0 + 1.0
            T.copy(c_ub, C[bx * block_M])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_no_vid_reduction_threads1_elementwise(setup_random_seed, target):
    M, block_M = 1024, 128
    func = tilelang.compile(parallel_elementwise_1d_t1(M, block_M), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M).half().npu()
    torch.npu.synchronize()
    out = func(a)
    torch.npu.synchronize()
    ref = a * 2.0 + 1.0
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 9) Broadcast along the rows from a per-column source
#
# Mirrors: T.tile.broadcast(c_ub, bias_ub, axis=0) with bias_ub [block_N]
# Pass: every row needs the whole source, so bias_ub is kept whole while
# c_ub rows are halved; the shape arguments of the broadcast follow the
# halved destination (AnalyzeWholeBufferCall + ModifyAscendBroadcast).
# ============================================================


def broadcast_axis0_kernel(threads, M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(Bias: T.Tensor((N,), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=threads, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            bias_ub = T.alloc_shared((block_N,), dtype)
            c_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(Bias[by * block_N], bias_ub)
            T.tile.broadcast(c_ub, bias_ub, axis=0)
            T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_broadcast_axis0(setup_random_seed, target, threads):
    """A per-column source is read in full by each VID; results match threads=1."""
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(broadcast_axis0_kernel(threads, M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    bias = torch.randn(N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(bias)
    torch.npu.synchronize()
    torch.testing.assert_close(c, bias.expand(M, N), rtol=1e-2, atol=1e-2)


# ============================================================
# 10) Broadcast of a source produced by a tile op
#
# Mirrors: T.tile.mul(scale_ub, b1_ub, b2_ub)
#          T.tile.broadcast(c_ub, scale_ub, axis=0)
# Pass: scale_ub stays whole because the broadcast needs all of it, so the
# operands of the tile op that produces it stay whole as well.
# ============================================================


def broadcast_shared_source_kernel(threads, M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(B1: T.Tensor((N,), dtype), B2: T.Tensor((N,), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=threads, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            b1_ub = T.alloc_shared((block_N,), dtype)
            b2_ub = T.alloc_shared((block_N,), dtype)
            scale_ub = T.alloc_shared((block_N,), dtype)
            c_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(B1[by * block_N], b1_ub)
            T.copy(B2[by * block_N], b2_ub)
            T.tile.mul(scale_ub, b1_ub, b2_ub)
            T.tile.broadcast(c_ub, scale_ub, axis=0)
            T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_broadcast_shared_source(setup_random_seed, target, threads):
    """A shared broadcast source and its producers are not split across the VIDs."""
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(
        broadcast_shared_source_kernel(threads, M, N, block_M, block_N), out_idx=[2], pass_configs=pass_configs, target=target
    )
    b1 = torch.randn(N, dtype=torch.float16).npu()
    b2 = torch.randn(N, dtype=torch.float16).npu()
    torch.npu.synchronize()
    c = func(b1, b2)
    torch.npu.synchronize()
    torch.testing.assert_close(c, (b1 * b2).expand(M, N), rtol=1e-2, atol=1e-2)


# ============================================================
# 11) Reduce along the rows (rejected for threads=2)
#
# Mirrors: T.reduce_sum(a_ub, colsum_ub, dim=0)
# Pass: each VID only holds half of the rows, so the reduce could only
# produce a partial result. The compile fails with a diagnostic instead of
# generating wrong numbers (ModifyAscendReduce).
# ============================================================


def reduce_rows_kernel(threads, M, N, dtype="float32"):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), C: T.Tensor((N,), dtype)):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_ub = T.alloc_shared((M, N), dtype)
            colsum_ub = T.alloc_shared((N,), dtype)
            T.copy(A, a_ub)
            T.reduce_sum(a_ub, colsum_ub, dim=0, clear=True)
            T.copy(colsum_ub, C)

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_rejects_reduce_along_rows(setup_random_seed, target):
    """Reducing the rows that are split across the VIDs is a compile error."""
    M, N = 64, 32
    with pytest.raises(Exception, match="cannot produce a complete result"):
        tilelang.compile(reduce_rows_kernel(2, M, N), out_idx=[1], pass_configs=pass_configs, target=target)


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_reduce_along_rows_threads1(setup_random_seed, target):
    """Without the row split the same reduce compiles and is correct."""
    M, N = 64, 32
    func = tilelang.compile(reduce_rows_kernel(1, M, N), out_idx=[1], pass_configs=pass_configs, target=target)
    a = torch.randn(M, N).npu()
    torch.npu.synchronize()
    c = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(c, a.sum(0), rtol=1e-2, atol=1e-2)


# ============================================================
# 12) Broadcast of a row that Cube wrote through the workspace
#
# Mirrors: T.copy(C_L0, c_ub)
#          T.tile.broadcast(out_ub, c_ub[0:1, :], axis=0)
# Pass: c_ub stays whole because every VID needs its first row, so the
# workspace pass must read the complete tile back on every VID instead of
# half of it at a per-VID offset.
# ============================================================


def cube_row_broadcast_kernel(threads, M, N, K):
    @T.prim_func
    def main(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"), C: T.Tensor((M, N), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            a_l1 = T.alloc_shared((M, K), "float16")
            b_l1 = T.alloc_shared((K, N), "float16")
            c_l0 = T.alloc_fragment((M, N), "float32")
            c_ub = T.alloc_shared((M, N), "float32")
            out_ub = T.alloc_shared((M, N), "float32")

            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.gemm_v0(a_l1, b_l1, c_l0, init=True)
            T.copy(c_l0, c_ub)
            T.tile.broadcast(out_ub, region_view(c_ub, (0, 1), (0, N)), axis=0)
            T.copy(out_ub, C)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_broadcast_cube_row(setup_random_seed, target, threads):
    """Every VID reads the first row of the Cube tile, not its own half of the tile."""
    M = N = K = 64
    # Row i of A @ B equals i + 1, so the broadcast of row 0 is all ones.
    a = torch.zeros(M, K, dtype=torch.float16)
    a[:, 0] = torch.arange(1, M + 1, dtype=torch.float16)
    b = torch.zeros(K, N, dtype=torch.float16)
    b[0, :] = 1
    func = tilelang.compile(cube_row_broadcast_kernel(threads, M, N, K), out_idx=[2], pass_configs=pass_configs, target=target)
    c = func(a.npu(), b.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(c.cpu(), torch.ones(M, N), rtol=1e-2, atol=1e-2)


# ============================================================
# 13) Broadcast of batch views
#
# Mirrors: for b in T.serial(2):
#              T.tile.broadcast(dst_ub[b, :, :], src_ub[b, :, :], axis=1)
# Pass: the buffers are split along the batch axis, so the 64 rows of each
# view are not split again.
# ============================================================


def batch_view_broadcast_kernel(threads, batches, rows, cols):
    @T.prim_func
    def main(C: T.Tensor((batches, rows, cols), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src_ub = T.alloc_shared((batches, rows, 1), "float32")
            dst_ub = T.alloc_shared((batches, rows, cols), "float32")
            for b, i in T.Parallel(batches, rows):
                src_ub[b, i, 0] = i + 1.0
            for b in T.serial(batches):
                T.tile.broadcast(
                    region_view(dst_ub, (b, b + 1), (0, rows), (0, cols)),
                    region_view(src_ub, (b, b + 1), (0, rows), (0, 1)),
                    axis=1,
                )
            T.copy(dst_ub, C)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_broadcast_batch_view(setup_random_seed, target, threads):
    """A view that starts after the split axis keeps all of its rows."""
    batches, rows, cols = 2, 64, 128
    func = tilelang.compile(
        batch_view_broadcast_kernel(threads, batches, rows, cols), out_idx=[0], pass_configs=pass_configs, target=target
    )
    c = func()
    torch.npu.synchronize()
    ref = torch.arange(1, rows + 1, dtype=torch.float32).view(1, rows, 1).expand(batches, rows, cols)
    torch.testing.assert_close(c.cpu(), ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 9) sigmoid / clamp / round tile ops
#
# Mirrors: T.tile.sigmoid(b_ub, a_ub) / T.tile.clamp_max(b_ub, a_ub,
#          2.0, block_M * block_N) / T.tile.clamp / clamp_min /
#          T.tile.round(c_ub, b_ub, block_M * block_N)
# Pass: unary high-level API count (last arg) halved together with the
# per-sub-core buffer (ModifyTileOpSize + IsTileOp in
# ascend_vid_reduction.cc).
# The AscendC calCount must satisfy ``calCount <= srcTensor.GetSize()``;
# an oversized count overruns into adjacent scratch space and stays
# numerically invisible, so the contract is asserted on the generated
# kernel source, plus a numeric run to guard against over-halving.
# ============================================================


def tile_sigmoid_kernel(M, N, block_M, block_N, dtype="float32"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            b_ub = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.sigmoid(b_ub, a_ub)
            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_tile_sigmoid(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_sigmoid_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    if target == "ascendc":
        src = func.get_kernel_source()
        half = block_M * block_N // 2
        # Per-sub-core buffer is half of the block.
        assert f"GetWithOffset<float>({half}," in src
        # Sigmoid calCount (last arg) must match the halved buffer.
        m = re.search(r"AscendC::Sigmoid\([^;]*\);", src)
        assert m is not None, "Sigmoid call not found in generated source"
        assert m.group(0).endswith(f", {half});"), m.group(0)
    a = torch.randn(M, N, dtype=torch.float32).npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    torch.testing.assert_close(b, torch.sigmoid(a), rtol=1e-4, atol=1e-4)


def tile_clamp_round_kernel(M, N, block_M, block_N, dtype="float16"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=2, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num
            a_ub = T.alloc_shared((block_M, block_N), dtype)
            b_ub = T.alloc_shared((block_M, block_N), dtype)
            c_ub = T.alloc_shared((block_M, block_N), dtype)
            d_ub = T.alloc_shared((block_M, block_N), dtype)
            e_ub = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[bx * block_M, by * block_N], a_ub)
            # clamp_max / clamp / clamp_min / round: count is the full-block
            # element count; the pass must halve it together with the
            # per-sub-core buffers.
            T.tile.clamp_max(b_ub, a_ub, 2.0, block_M * block_N)
            T.tile.clamp(c_ub, b_ub, -1.5, 1.5, block_M * block_N)
            T.tile.clamp_min(d_ub, c_ub, -1.0, block_M * block_N)
            T.tile.round(e_ub, d_ub, block_M * block_N)
            T.copy(e_ub, B[bx * block_M, by * block_N])

    return main


# PTO is not parametrized here: the PTO round lowering is broken
# independently of VidReduction (fails numerically even with threads=1),
# which is outside the scope of this pass's tests.
@pytest.mark.parametrize("target", ["ascendc"])
def test_vid_reduction_tile_clamp_round(setup_random_seed, target):
    M, N, block_M, block_N = 256, 128, 64, 128
    func = tilelang.compile(tile_clamp_round_kernel(M, N, block_M, block_N), out_idx=[1], pass_configs=pass_configs, target=target)
    if target == "ascendc":
        src = func.get_kernel_source()
        half = block_M * block_N // 2
        assert f"GetWithOffset<half>({half}," in src
        # clamp_max / clamp / clamp_min (f16, no tmp): the shared mask count
        # must match the halved buffer.
        m = re.search(r"AscendC::SetVectorMask<uint8_t>\(\(uint64_t\)0, (\d+)\);", src)
        assert m is not None, "SetVectorMask not found in generated source"
        assert m.group(1) == str(half), m.group(0)
        # round (f16, tmp-injected): calCount (last arg) must match the
        # halved buffer.
        m = re.search(r"AscendC::Round\([^;]*\);", src)
        assert m is not None, "Round call not found in generated source"
        assert m.group(0).endswith(f", {half});"), m.group(0)
    a = (torch.randn(M, N, dtype=torch.float32) * 3).half().npu()
    torch.npu.synchronize()
    b = func(a)
    torch.npu.synchronize()
    ref = torch.round(torch.clamp_min(torch.clamp(torch.clamp_max(a, 2.0), -1.5, 1.5), -1.0))
    torch.testing.assert_close(b, ref, rtol=0, atol=0)


# ============================================================
# 10) skip-set buffer + round tile op
#
# Mirrors: T.copy(KV[b_i, idx_ub[bi_i], g_i, :D], kv_ub)  (GM index
#          contains a UB BufferLoad -> kv_ub in buffers_skip_vid_reduction,
#          shape kept whole) followed by T.tile.round(kv_ub, kv_ub, D).
# Pass: the count must follow the data buffers. The workspace slot is
# always vid-reduced scratch storage and must not drive count halving
# (WorkspaceSlotIndex skip in HasModifiedBuffer); with skip-set data
# buffers the count stays whole, otherwise only half of each row is
# rounded.  Asserted on the generated source, plus a numeric run.
# ============================================================


def skip_set_round_kernel(B, SKV, G, D, BI, dtype="float16"):
    block_num = B * 4

    @T.prim_func
    def main(
        KV: T.Tensor((B, SKV, G, D), dtype),
        IDX: T.Tensor((B, 4, G, BI), "int32"),
        ws: T.Tensor((block_num, BI, D), dtype),
    ):
        with T.Kernel(block_num, threads=2, is_npu=True) as (cid):
            b_i = cid // 4
            s_i = cid % 4
            g_i = 0
            idx_ub = T.alloc_shared((BI,), "int32")
            kv_ub = T.alloc_shared((D,), dtype)
            T.copy(IDX[b_i, s_i, g_i, 0:BI], idx_ub)
            for bi_i in range(BI):
                T.copy(KV[b_i, idx_ub[bi_i], g_i, :D], kv_ub)
                T.tile.round(kv_ub, kv_ub, D)
                T.copy(kv_ub, ws[cid, bi_i, :])

    return main


@pytest.mark.parametrize("target", ["ascendc"])
def test_vid_reduction_skip_set_round(setup_random_seed, target):
    B, SKV, G, D, BI = 2, 8, 1, 128, 4
    func = tilelang.compile(skip_set_round_kernel(B, SKV, G, D, BI), out_idx=[2], pass_configs=pass_configs, target=target)
    src = func.get_kernel_source()
    # kv_ub stays whole (skip set) ...
    assert "GetWithOffset<half>(128," in src
    # ... and so must the round calCount (last arg).
    m = re.search(r"AscendC::Round\([^;]*\);", src)
    assert m is not None, "Round call not found in generated source"
    assert m.group(0).endswith(", 128);"), m.group(0)
    KV = (torch.randn(B, SKV, G, D, dtype=torch.float32) * 3).half().npu()
    IDX = torch.randint(0, SKV, (B, 4, G, BI), dtype=torch.int32).npu()
    torch.npu.synchronize()
    out = func(KV, IDX)
    torch.npu.synchronize()
    kvf = KV.float().cpu()
    idxf = IDX.cpu()
    block_num = B * 4
    ref = torch.empty(block_num, BI, D)
    for c in range(block_num):
        for j in range(BI):
            ref[c, j] = torch.round(kvf[c // 4, idxf[c // 4, c % 4, 0, j], 0, :])
    torch.testing.assert_close(out.float().cpu(), ref, rtol=0, atol=0)


# ============================================================
# 16) Whole UB copied to L1 through the Cube workspace
#
# Mirrors: T.tile.broadcast(out_ub, c_ub[0:1, :], axis=0)
#          T.copy(c_ub, a_l1)
# Pass: c_ub stays whole, so both VIDs hold the complete tile. Writing it to
# the workspace must use the same offset on both VIDs; a per-VID offset would
# write past the workspace and into the one of the next copy.
# ============================================================


def whole_ub_to_l1_kernel(threads, rows, cols):
    @T.prim_func
    def main(
        A: T.Tensor((rows, cols), "float16"),
        D: T.Tensor((rows, cols), "float16"),
        O: T.Tensor((rows, cols), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            c_ub = T.alloc_shared((rows, cols), "float16")
            out_ub = T.alloc_shared((rows, cols), "float16")
            d_ub = T.alloc_shared((rows, cols), "float16")
            T.copy(A, c_ub)
            T.copy(D, d_ub)
            T.tile.broadcast(out_ub, region_view(c_ub, (0, 1), (0, cols)), axis=0)

            a_l1 = T.alloc_shared((rows, cols), "float16")
            b_l1 = T.alloc_shared((rows, cols), "float16")
            T.copy(c_ub, a_l1)
            T.copy(d_ub, b_l1)
            c_l0 = T.alloc_fragment((rows, cols), "float32")
            T.gemm_v0(a_l1, b_l1, c_l0, init=True, transpose_B=True)
            T.copy(c_l0, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_whole_ub_to_l1(setup_random_seed, target, threads):
    """The whole tile is written to the workspace without a per-VID offset."""
    rows = cols = 64
    a = torch.randn(rows, cols, dtype=torch.float16)
    d = torch.randn(rows, cols, dtype=torch.float16)
    ref = a.float() @ d.float().t()
    func = tilelang.compile(whole_ub_to_l1_kernel(threads, rows, cols), out_idx=[2], pass_configs=pass_configs, target=target)
    out = func(a.npu(), d.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2)


# ============================================================
# 17) Broadcast of 2-D block views
#
# Mirrors: for i in T.serial(2):
#              T.tile.broadcast(dst_ub[i * 64 : (i + 1) * 64, :],
#                               src_ub[i * 64 : i * 64 + 1, :], axis=0)
# Pass: the loop is split so that each VID handles one 64-row view. The view
# covers the rows of one VID and keeps its 64 rows, and the source row picked
# by the loop follows the split of its buffer instead of staying whole.
# ============================================================


def block_view_broadcast_kernel(threads, rows, cols, step):
    @T.prim_func
    def main(S: T.Tensor((rows, cols), "float32"), O: T.Tensor((rows, cols), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src_ub = T.alloc_shared((rows, cols), "float32")
            dst_ub = T.alloc_shared((rows, cols), "float32")
            T.copy(S, src_ub)
            for i in T.serial(rows // step):
                T.tile.broadcast(block_view(dst_ub, i * step, step, cols), block_view(src_ub, i * step, 1, cols), axis=0)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_broadcast_block_views(setup_random_seed, target, threads):
    """Every 64-row block is filled with the row the loop picks for it."""
    rows, cols, step = 128, 128, 64
    s = torch.randn(rows, cols)
    ref = s[::step].repeat_interleave(step, dim=0)
    func = tilelang.compile(block_view_broadcast_kernel(threads, rows, cols, step), out_idx=[1], pass_configs=pass_configs, target=target)
    out = func(s.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)


# ============================================================
# 18) Broadcast shapes of 2-D block views (source check)
#
# Mirrors: T.tile.broadcast(dst_ub[i * 64 : (i + 1) * 64, :], src_ub[i * 64 : (i + 1) * 64, 0:1], axis=1)
# Pass: each VID handles one 64-row view and must broadcast all of its rows.
# The row count is read from the generated source, because a [M, 1] source
# tile does not give a correct axis=1 broadcast even with threads=1.
# ============================================================


def block_view_axis1_kernel(threads, rows, cols, step):
    @T.prim_func
    def main(S: T.Tensor((rows, 1), "float32"), O: T.Tensor((rows, cols), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            src_ub = T.alloc_shared((rows, 1), "float32")
            dst_ub = T.alloc_shared((rows, cols), "float32")
            T.copy(S, src_ub)
            for i in T.serial(rows // step):
                T.tile.broadcast(block_view(dst_ub, i * step, step, cols), block_view(src_ub, i * step, step, 1), axis=1)
            T.copy(dst_ub, O)

    return main


@pytest.mark.parametrize("target", ["ascendc"])
def test_vid_reduction_broadcast_block_view_shapes(setup_random_seed, target):
    """The broadcast of one block view keeps the 64 rows of the view."""
    rows, cols, step = 128, 128, 64
    func = tilelang.compile(block_view_axis1_kernel(2, rows, cols, step), out_idx=[1], pass_configs=pass_configs, target=target)
    calls = re.findall(r"tl::ascend::Broadcast<[^;]*;", func.get_kernel_source())
    assert calls, "Broadcast call not found in generated source"
    for call in calls:
        assert f"{{64, {cols}}}" in call and "{64, 1}" in call, call


# ============================================================
# 19) Whole buffers in other data movements
#
# A buffer kept whole by a broadcast is also written to GM, copied to and from
# another UB buffer (which then stays whole too), looped over, and reduced.
# Every one of these paths must give the same result with threads=1 and 2.
# ============================================================

BS, COLS = 64, 128


def whole_to_gm_kernel(threads):
    @T.prim_func
    def main(G: T.Tensor((COLS,), "float32"), O1: T.Tensor((COLS,), "float32"), O2: T.Tensor((COLS,), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            g = T.alloc_shared((COLS,), "float32")
            h = T.alloc_shared((COLS,), "float32")
            c = T.alloc_shared((COLS,), "float32")
            dst = T.alloc_shared((BS, COLS), "float32")
            T.copy(G, g)
            T.copy(G, h)
            T.tile.add(c, g, h)
            T.tile.broadcast(dst, g, axis=0)
            T.copy(g, O1)
            T.copy(c, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_whole_buffer_to_gm(setup_random_seed, target, threads):
    g = torch.randn(COLS)
    func = tilelang.compile(whole_to_gm_kernel(threads), out_idx=[1, 2], pass_configs=pass_configs, target=target)
    out1, out2 = func(g.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out1.cpu(), g, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out2.cpu(), 2 * g, rtol=1e-4, atol=1e-4)


def ub_copy_kernel(threads):
    """``y`` becomes whole because it is copied to and from a whole row."""

    @T.prim_func
    def main(
        A: T.Tensor((BS, COLS), "float32"),
        G: T.Tensor((COLS,), "float32"),
        O: T.Tensor((BS, COLS), "float32"),
        O2: T.Tensor((1, COLS), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            y = T.alloc_shared((BS, COLS), "float32")
            row = T.alloc_shared((1, COLS), "float32")
            row2 = T.alloc_shared((1, COLS), "float32")
            dst = T.alloc_shared((BS, COLS), "float32")
            T.copy(G, row[0, :])
            T.copy(A, y)
            T.copy(row, y[0:1, :])
            T.copy(y[0:1, :], row2)
            T.tile.broadcast(dst, row2, axis=0)
            T.copy(y, O)
            T.copy(row2, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_whole_buffer_ub_copy(setup_random_seed, target, threads):
    a = torch.randn(BS, COLS)
    g = torch.randn(COLS)
    ref = a.clone()
    ref[0] = g
    func = tilelang.compile(ub_copy_kernel(threads), out_idx=[2, 3], pass_configs=pass_configs, target=target)
    out, out2 = func(a.npu(), g.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out2.cpu(), g.reshape(1, COLS), rtol=1e-4, atol=1e-4)


def loop_over_whole_kernel(threads):
    @T.prim_func
    def main(G: T.Tensor((COLS,), "float32"), O: T.Tensor((COLS,), "float32"), O2: T.Tensor((BS, COLS), "float32")):
        with T.Kernel(1, threads=threads, is_npu=True):
            b = T.alloc_shared((COLS,), "float32")
            c = T.alloc_shared((COLS,), "float32")
            dst = T.alloc_shared((BS, COLS), "float32")
            T.copy(G, b)
            for j in T.serial(COLS):
                c[j] = b[j] * 2.0
            T.tile.broadcast(dst, b, axis=0)
            T.copy(c, O)
            T.copy(dst, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_loop_over_whole_buffer(setup_random_seed, target, threads):
    """The loop over a whole buffer is not split, so the whole result is produced."""
    g = torch.randn(COLS)
    func = tilelang.compile(loop_over_whole_kernel(threads), out_idx=[1, 2], pass_configs=pass_configs, target=target)
    out, out2 = func(g.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), 2 * g, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out2.cpu(), g.expand(BS, COLS), rtol=1e-4, atol=1e-4)


def reduce_whole_input_kernel(threads):
    @T.prim_func
    def main(
        A: T.Tensor((BS, COLS), "float32"),
        G: T.Tensor((COLS,), "float32"),
        O: T.Tensor((BS,), "float32"),
        O2: T.Tensor((BS, COLS), "float32"),
    ):
        with T.Kernel(1, threads=threads, is_npu=True):
            y = T.alloc_shared((BS, COLS), "float32")
            row = T.alloc_shared((1, COLS), "float32")
            out = T.alloc_shared((BS,), "float32")
            dst = T.alloc_shared((BS, COLS), "float32")
            T.copy(A, y)
            T.copy(G, row[0, :])
            T.tile.broadcast(dst, row, axis=0)
            T.copy(row, y[0:1, :])
            T.reduce_sum(y, out, dim=1)
            T.copy(out, O)
            T.copy(y, O2)

    return main


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("target", ["ascendc", pytest.param("pto", marks=pytest.mark.low_priority)])
def test_vid_reduction_reduce_whole_input(setup_random_seed, target, threads):
    """The reduce of a whole buffer keeps its output whole as well."""
    a = torch.randn(BS, COLS)
    g = torch.randn(COLS)
    ref = a.clone()
    ref[0] = g
    func = tilelang.compile(reduce_whole_input_kernel(threads), out_idx=[2, 3], pass_configs=pass_configs, target=target)
    out, out2 = func(a.npu(), g.npu())
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), ref.sum(1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out2.cpu(), ref, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
