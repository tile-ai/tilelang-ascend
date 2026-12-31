# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms of the CANN Open Software License Agreement Version 2.0 (the
# "License"). You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
# KIND, EITHER EXPRESS OR IMPLIED.
# ----------------------------------------------------------------------------
"""GroupNorm TileLang kernel — Expert mode, double-buffer pipeline.

Expert mode GroupNorm with a Pass 2 double buffer pipeline for arbitrary
shape, dtype, num_groups, and epsilon.

Algorithm:
    y = (x - mean) / sqrt(var + eps) * gamma + beta  (per-group)

Reference: torch.nn.functional.group_norm (golden_group_norm in the self-test below)

Key optimizations:
- Expert mode (AUTO_SYNC=False); manual tokens only, no barrier_all in the hot loops
- Pass 1 statistics: two-slot mte2->v / v->mte2 token pipeline (single-buffer fallback
  with barrier_all only when the second slot would shrink the tile)
- Pass 2: double buffer pipeline
- MTE2→V→MTE3 three-way flag pipeline for overlap
- Adaptive spatial tiling via UB budget formula
- Affine y = ((x - mean) / std) * gamma + beta applied in that order: the mean is not folded
  into the offset and gamma / std is not precomputed
- 2D Developer mode path for S=1 inputs

Interface: group_norm(x, gamma, beta, num_groups, epsilon) -> y

Self-test: running this file executes the 20 cann-bench group_norm cases
(L0 / L1 / L2 / Boundary, see the bottom of this file).
"""

import argparse
import gc
import zlib

import torch

import tilelang
from tilelang import language as T

CAST_LOW2HIGH = "CAST_NONE"
CAST_HIGH2LOW = "CAST_RINT"

CORE_NUM = 20
VEC_NUM = 2  # vector cores per block

pass_configs_expert = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
}

pass_configs_2d = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
}

_kernel_cache = {}
_kernel_cache_2d = {}


@tilelang.jit(out_idx=[3], pass_configs=pass_configs_expert)
def group_norm_kernel_expert(
    N,
    G,
    cpg,
    S,
    S_padded,
    block_S,
    s_num,
    s_num_v0,
    s_num_v1,
    split_factor,
    single_pass=0,
    pass1_db=False,
    eps=1e-5,
    dtype="float32",
    S_orig=0,
):
    block_num = N * G * split_factor
    cpg_padded = max(((cpg + 15) // 16) * 16, 16)
    tile_elem = cpg * block_S
    if S_orig == 0:
        S_orig = S

    use_fp32 = dtype in ["float16", "bfloat16"]
    cal_dtype = "float32" if use_fp32 else dtype

    # Exact-shape output contract (cann-bench): y is declared with the REAL
    # S, so only the valid columns of the last s-block are written and the
    # host never needs a strided slice/copy (which is both non-contiguous
    # and an aclnn call the wrapper must not make).
    tail_len = S - (s_num - 1) * block_S
    has_tail = tail_len < block_S  # last s-block is partial
    # MTE narrows the src row pitch of a T.copy region to
    # ceil(width*elem, 32B).  A [cpg, tail] copy from the block_S-pitched DB
    # buffer is therefore only correct when the quantized pitch equals the
    # buffer pitch, i.e. (block_S - tail)*elem < 32; otherwise the tail is
    # written row-by-row with 1D copies (the validated 1D->1D pattern).

    db_slots = 2 if pass1_db else 1

    @T.prim_func
    def main(
        x: T.Tensor((N, G, cpg, S), dtype),  # type: ignore
        gamma: T.Tensor((G, cpg), dtype),  # type: ignore
        beta: T.Tensor((G, cpg), dtype),  # type: ignore
        y: T.Tensor((N, G, cpg, S), dtype),  # type: ignore  (exact S, no padding)
    ):
        with T.Kernel(block_num, is_npu=True) as (cid, vid):
            ng = cid // split_factor
            half = cid % split_factor
            n = ng // G
            g = ng % G

            if vid == 0:
                data_cal = T.alloc_shared([cpg, block_S], cal_dtype)
                sum_acc = T.alloc_shared([cpg, block_S], cal_dtype)
                sum_sq_acc = T.alloc_shared([cpg, block_S], cal_dtype)
                sum_row = T.alloc_shared([cpg], cal_dtype)
                sum_sq_row = T.alloc_shared([cpg], cal_dtype)
                total = T.alloc_shared([1], cal_dtype)
                total_sq = T.alloc_shared([1], cal_dtype)
                mean_sq_val = T.alloc_shared([1], cal_dtype)
                var_val = T.alloc_shared([1], cal_dtype)
                std_val = T.alloc_shared([1], cal_dtype)
                gamma_raw = T.alloc_shared([cpg_padded, 1], dtype)
                beta_raw = T.alloc_shared([cpg_padded, 1], dtype)
                gamma_cal = T.alloc_shared([cpg_padded, 1], cal_dtype)
                beta_cal = T.alloc_shared([cpg_padded, 1], cal_dtype)
                inv_val = T.alloc_shared([1], cal_dtype)
                one_val = T.alloc_shared([1], cal_dtype)
                gamma_bc_full = T.alloc_shared([cpg_padded, block_S], cal_dtype)
                beta_bc_full = T.alloc_shared([cpg_padded, block_S], cal_dtype)
                gamma_bc = T.alloc_shared([cpg, block_S], cal_dtype)
                beta_bc = T.alloc_shared([cpg, block_S], cal_dtype)
                mean_bc = T.alloc_shared([cpg, block_S], cal_dtype)
                inv_bc = T.alloc_shared([cpg, block_S], cal_dtype)
                data_buf_db = T.alloc_shared([db_slots, cpg, block_S], dtype)
                out_buf_db = T.alloc_shared([2, cpg, block_S], dtype)

                T.tile.fill(sum_acc, 0.0)
                T.tile.fill(sum_sq_acc, 0.0)

                if pass1_db:
                    # Slot tokens live on event ids 4/5: the compiler's copy_gm_to_ub padding
                    # helper uses id 0 on mte2->v and v->mte2 for partial blocks.
                    # Pass 1: two-slot rotation with mte2->v (data ready) and v->mte2 (slot
                    # free) tokens, so the copy of block si+1 overlaps the vector work on
                    # block si and MTE2 is never stalled behind an all-pipe barrier.
                    T.set_flag("v", "mte2", 4)
                    T.set_flag("v", "mte2", 5)
                    T.wait_flag("v", "mte2", 4)
                    T.copy(x[n, g, 0:cpg, 0:block_S], data_buf_db[0, :, :], pad_value=0.0)
                    T.set_flag("mte2", "v", 4)
                    for si in T.serial(s_num):
                        cur = si % 2
                        nxt = (si + 1) % 2
                        if si < s_num - 1:
                            s_off_nxt = (si + 1) * block_S
                            T.wait_flag("v", "mte2", nxt + 4)
                            T.copy(x[n, g, 0:cpg, s_off_nxt : s_off_nxt + block_S], data_buf_db[nxt, :, :], pad_value=0.0)
                            T.set_flag("mte2", "v", nxt + 4)
                        T.wait_flag("mte2", "v", cur + 4)
                        if use_fp32:
                            T.tile.cast(data_cal, data_buf_db[cur, :, :], CAST_LOW2HIGH, tile_elem)
                        else:
                            T.copy(data_buf_db[cur, :, :], data_cal)
                        T.tile.add(sum_acc, sum_acc, data_cal)
                        T.tile.mul(data_cal, data_cal, data_cal)
                        T.tile.add(sum_sq_acc, sum_sq_acc, data_cal)
                        T.set_flag("v", "mte2", cur + 4)
                    T.wait_flag("v", "mte2", 4)
                    T.wait_flag("v", "mte2", 5)
                else:
                    for si in T.serial(s_num):
                        s_off = si * block_S
                        # data_buf_db[0] is used from Pass 1 on in every serial-branch kernel, so the
                        # planner cannot place it on out_buf_db's storage (see the serial Pass 2).
                        T.copy(x[n, g, 0:cpg, s_off : s_off + block_S], data_buf_db[0, :, :], pad_value=0.0)
                        T.barrier_all()
                        if use_fp32:
                            T.tile.cast(data_cal, data_buf_db[0, :, :], CAST_LOW2HIGH, tile_elem)
                        else:
                            T.copy(data_buf_db[0, :, :], data_cal)
                        T.tile.add(sum_acc, sum_acc, data_cal)
                        T.tile.mul(data_cal, data_cal, data_cal)
                        T.tile.add(sum_sq_acc, sum_sq_acc, data_cal)

                T.reduce_sum(sum_acc, sum_row, dim=-1)
                T.reduce_sum(sum_sq_acc, sum_sq_row, dim=-1)
                T.reduce_sum(sum_row, total, dim=-1)
                T.reduce_sum(sum_sq_row, total_sq, dim=-1)

                cnt = T.cast(cpg * S_orig, cal_dtype)
                T.tile.div(total, total, cnt)
                T.tile.div(total_sq, total_sq, cnt)
                T.tile.mul(mean_sq_val, total, total)
                T.tile.sub(var_val, total_sq, mean_sq_val)
                eps_v = T.cast(eps, cal_dtype)
                T.tile.add(var_val, var_val, eps_v)
                T.tile.sqrt(std_val, var_val)
                T.tile.fill(one_val, 1.0)
                T.tile.div(inv_val, one_val, std_val)
                # mean and 1 / std are read back from UB as scalars below: wait for the
                # vector ops that produced them (and let MTE2's next writes wait too).
                T.barrier_all()

                T.copy(gamma[g, 0:cpg], gamma_raw, pad_value=0.0)
                T.copy(beta[g, 0:cpg], beta_raw, pad_value=0.0)
                # gamma/beta are the only MTE2->V edge here: let V wait on a flag
                # instead of draining every pipe.
                T.set_flag("mte2", "v", 2)
                T.wait_flag("mte2", "v", 2)
                if use_fp32:
                    T.tile.cast(gamma_cal, gamma_raw, CAST_LOW2HIGH, cpg_padded)
                    T.tile.cast(beta_cal, beta_raw, CAST_LOW2HIGH, cpg_padded)
                else:
                    T.copy(gamma_raw, gamma_cal)
                    T.copy(beta_raw, beta_cal)

                # y = ((x - mean) / std) * gamma + beta, applied per tile, in that order:
                # - folding the mean into the offset (beta - mean * gamma / std) loses beta when
                #   |mean * gamma / std| is much larger than |beta|, e.g. for a non-zero constant
                #   group, so the mean stays a separate operand;
                # - precomputing gamma / std can overflow the fp32 range (gamma 1e38, std 3e-3),
                #   while 1 / std is bounded by 1 / sqrt(eps) and the normalized (x - mean) / std
                #   is small, so the division and the gamma scale are applied separately.
                # mean and 1 / std are kept in UB as [cpg_padded, 1] columns: reading them into
                # scalars would force a UB->scalar pipe barrier per use.
                # 1 / std was computed by division right after the statistics: T.tile.reciprocal
                # is a low-precision approximation (about 1e-4 relative error).
                # mean and 1 / std are the same value across the tile: fill the operand
                # tiles directly (gamma and beta vary per channel and still go through
                # the padded broadcast staging).
                T.tile.fill(mean_bc, total)
                T.tile.fill(inv_bc, inv_val)

                T.tile.broadcast(gamma_bc_full, gamma_cal)
                T.copy(gamma_bc_full[0:cpg, 0:block_S], gamma_bc)
                T.tile.broadcast(beta_bc_full, beta_cal)
                T.copy(beta_bc_full[0:cpg, 0:block_S], beta_bc)

                if split_factor <= 2:
                    if half == 0:
                        T.set_flag("mte3", "mte2", 0)
                        T.set_flag("mte3", "mte2", 1)
                        T.wait_flag("mte3", "mte2", 0)
                        T.copy(x[n, g, 0:cpg, 0:block_S], data_buf_db[0, :, :], pad_value=0.0)
                        T.set_flag("mte2", "v", 4)

                        for si in T.serial(1, s_num_v0):
                            cur = (si - 1) % 2
                            nxt = si % 2
                            s_off_nxt = si * block_S
                            T.wait_flag("mte3", "mte2", nxt)
                            T.copy(x[n, g, 0:cpg, s_off_nxt : s_off_nxt + block_S], data_buf_db[nxt, :, :], pad_value=0.0)
                            T.set_flag("mte2", "v", nxt + 4)
                            T.wait_flag("mte2", "v", cur + 4)
                            if use_fp32:
                                T.tile.cast(data_cal, data_buf_db[cur, :, :], CAST_LOW2HIGH, tile_elem)
                            else:
                                T.copy(data_buf_db[cur, :, :], data_cal)
                            T.tile.sub(data_cal, data_cal, mean_bc)
                            T.tile.mul(data_cal, data_cal, inv_bc)
                            T.tile.mul(data_cal, data_cal, gamma_bc)
                            T.tile.add(data_cal, data_cal, beta_bc)
                            if use_fp32:
                                T.tile.cast(out_buf_db[cur, :, :], data_cal, CAST_HIGH2LOW, tile_elem)
                            else:
                                T.copy(data_cal, out_buf_db[cur, :, :])
                            T.set_flag("v", "mte3", cur)
                            s_off_cur = (si - 1) * block_S
                            T.wait_flag("v", "mte3", cur)
                            T.copy(out_buf_db[cur, :, :], y[n, g, 0:cpg, s_off_cur : s_off_cur + block_S])
                            T.set_flag("mte3", "mte2", cur)

                        last_cur = (s_num_v0 - 1) % 2
                        s_off_last = (s_num_v0 - 1) * block_S
                        T.wait_flag("mte2", "v", last_cur + 4)
                        if use_fp32:
                            T.tile.cast(data_cal, data_buf_db[last_cur, :, :], CAST_LOW2HIGH, tile_elem)
                        else:
                            T.copy(data_buf_db[last_cur, :, :], data_cal)
                        T.tile.sub(data_cal, data_cal, mean_bc)
                        T.tile.mul(data_cal, data_cal, inv_bc)
                        T.tile.mul(data_cal, data_cal, gamma_bc)
                        T.tile.add(data_cal, data_cal, beta_bc)
                        if use_fp32:
                            T.tile.cast(out_buf_db[last_cur, :, :], data_cal, CAST_HIGH2LOW, tile_elem)
                        else:
                            T.copy(data_cal, out_buf_db[last_cur, :, :])
                        T.set_flag("v", "mte3", last_cur)
                        T.wait_flag("v", "mte3", last_cur)
                        if split_factor == 1 and has_tail:
                            # this half owns the global last s-block: partial write
                            # (always per-row 1D — CANN 9.1 safe; the MTE 2D
                            # partial-width copy's row-pitch quantization is only
                            # verified on CANN 9.2)
                            for r in T.serial(cpg):
                                T.copy(out_buf_db[last_cur, r, 0:tail_len], y[n, g, r, s_off_last : s_off_last + tail_len])
                        else:
                            T.copy(out_buf_db[last_cur, :, :], y[n, g, 0:cpg, s_off_last : s_off_last + block_S])
                        T.set_flag("mte3", "mte2", last_cur)
                        T.wait_flag("mte3", "mte2", 0)
                        T.wait_flag("mte3", "mte2", 1)
                    else:
                        T.set_flag("mte3", "mte2", 0)
                        T.set_flag("mte3", "mte2", 1)
                        s_off_0 = s_num_v0 * block_S
                        T.wait_flag("mte3", "mte2", 0)
                        T.copy(x[n, g, 0:cpg, s_off_0 : s_off_0 + block_S], data_buf_db[0, :, :], pad_value=0.0)
                        T.set_flag("mte2", "v", 4)

                        for si in T.serial(1, s_num_v1):
                            cur = (si - 1) % 2
                            nxt = si % 2
                            s_off_nxt = (si + s_num_v0) * block_S
                            T.wait_flag("mte3", "mte2", nxt)
                            T.copy(x[n, g, 0:cpg, s_off_nxt : s_off_nxt + block_S], data_buf_db[nxt, :, :], pad_value=0.0)
                            T.set_flag("mte2", "v", nxt + 4)
                            T.wait_flag("mte2", "v", cur + 4)
                            if use_fp32:
                                T.tile.cast(data_cal, data_buf_db[cur, :, :], CAST_LOW2HIGH, tile_elem)
                            else:
                                T.copy(data_buf_db[cur, :, :], data_cal)
                            T.tile.sub(data_cal, data_cal, mean_bc)
                            T.tile.mul(data_cal, data_cal, inv_bc)
                            T.tile.mul(data_cal, data_cal, gamma_bc)
                            T.tile.add(data_cal, data_cal, beta_bc)
                            if use_fp32:
                                T.tile.cast(out_buf_db[cur, :, :], data_cal, CAST_HIGH2LOW, tile_elem)
                            else:
                                T.copy(data_cal, out_buf_db[cur, :, :])
                            T.set_flag("v", "mte3", cur)
                            s_off_cur = (si - 1 + s_num_v0) * block_S
                            T.wait_flag("v", "mte3", cur)
                            T.copy(out_buf_db[cur, :, :], y[n, g, 0:cpg, s_off_cur : s_off_cur + block_S])
                            T.set_flag("mte3", "mte2", cur)

                        last_cur = (s_num_v1 - 1) % 2
                        s_off_last = (s_num_v1 - 1 + s_num_v0) * block_S
                        T.wait_flag("mte2", "v", last_cur + 4)
                        if use_fp32:
                            T.tile.cast(data_cal, data_buf_db[last_cur, :, :], CAST_LOW2HIGH, tile_elem)
                        else:
                            T.copy(data_buf_db[last_cur, :, :], data_cal)
                        T.tile.sub(data_cal, data_cal, mean_bc)
                        T.tile.mul(data_cal, data_cal, inv_bc)
                        T.tile.mul(data_cal, data_cal, gamma_bc)
                        T.tile.add(data_cal, data_cal, beta_bc)
                        if use_fp32:
                            T.tile.cast(out_buf_db[last_cur, :, :], data_cal, CAST_HIGH2LOW, tile_elem)
                        else:
                            T.copy(data_cal, out_buf_db[last_cur, :, :])
                        T.set_flag("v", "mte3", last_cur)
                        T.wait_flag("v", "mte3", last_cur)
                        if s_num_v1 > 0 and has_tail:
                            # this half owns the global last s-block: partial write
                            # (always per-row 1D — CANN 9.1 safe)
                            for r in T.serial(cpg):
                                T.copy(out_buf_db[last_cur, r, 0:tail_len], y[n, g, r, s_off_last : s_off_last + tail_len])
                        else:
                            T.copy(out_buf_db[last_cur, :, :], y[n, g, 0:cpg, s_off_last : s_off_last + block_S])
                        T.set_flag("mte3", "mte2", last_cur)
                        T.wait_flag("mte3", "mte2", 0)
                        T.wait_flag("mte3", "mte2", 1)
                else:
                    # Pass 2 reads from data_buf_db[0], like both forms of Pass 1: a Pass-2-only
                    # input buffer can be placed inside out_buf_db's storage, and the next
                    # copy-in then races with the previous write-back (the barrier below comes
                    # after the copy-in).
                    for si in T.serial(s_num_v0):
                        actual_si = half * s_num_v0 + si
                        if actual_si < s_num:
                            s_off = actual_si * block_S
                            T.copy(x[n, g, 0:cpg, s_off : s_off + block_S], data_buf_db[0, :, :], pad_value=0.0)
                            T.barrier_all()
                            if use_fp32:
                                T.tile.cast(data_cal, data_buf_db[0, :, :], CAST_LOW2HIGH, tile_elem)
                            else:
                                T.copy(data_buf_db[0, :, :], data_cal)
                            T.tile.sub(data_cal, data_cal, mean_bc)
                            T.tile.mul(data_cal, data_cal, inv_bc)
                            T.tile.mul(data_cal, data_cal, gamma_bc)
                            T.tile.add(data_cal, data_cal, beta_bc)
                            if use_fp32:
                                T.tile.cast(out_buf_db[0, :, :], data_cal, CAST_HIGH2LOW, tile_elem)
                            else:
                                T.copy(data_cal, out_buf_db[0, :, :])
                            T.barrier_all()
                            if has_tail and actual_si == s_num - 1:
                                # global last s-block: partial write
                                # (always per-row 1D — CANN 9.1 safe)
                                for r in T.serial(cpg):
                                    T.copy(out_buf_db[0, r, 0:tail_len], y[n, g, r, s_off : s_off + tail_len])
                            else:
                                T.copy(out_buf_db[0, :, :], y[n, g, 0:cpg, s_off : s_off + block_S])

    return main


@tilelang.jit(out_idx=[3], pass_configs=pass_configs_2d)
def group_norm_kernel_2d(
    N,
    G,
    cpg,
    cpg_padded,
    eps=1e-5,
    dtype="float32",
):
    block_num = N * G
    use_fp32 = dtype in ["float16", "bfloat16"]
    cal_dtype = "float32" if use_fp32 else dtype

    @T.prim_func
    def main(
        x: T.Tensor((N, G, cpg), dtype),  # type: ignore
        gamma: T.Tensor((G, cpg), dtype),  # type: ignore
        beta: T.Tensor((G, cpg), dtype),  # type: ignore
        y: T.Tensor((N * G, cpg), dtype),  # type: ignore  (2D row-major view of (N, G, cpg))
    ):
        with T.Kernel(block_num, is_npu=True) as (cid, vid):
            n = cid // G
            g = cid % G
            if vid == 0:
                data_1d = T.alloc_shared([cpg_padded], dtype)
                data_cal = T.alloc_shared([cpg_padded], cal_dtype)
                sq_buf = T.alloc_shared([cpg_padded], cal_dtype)
                total = T.alloc_shared([1], cal_dtype)
                total_sq = T.alloc_shared([1], cal_dtype)
                mean_sq_val = T.alloc_shared([1], cal_dtype)
                var_val = T.alloc_shared([1], cal_dtype)
                std_val = T.alloc_shared([1], cal_dtype)
                gamma_1d = T.alloc_shared([cpg_padded], dtype)
                beta_1d = T.alloc_shared([cpg_padded], dtype)
                gamma_cal = T.alloc_shared([cpg_padded], cal_dtype)
                beta_cal = T.alloc_shared([cpg_padded], cal_dtype)

                T.copy(x[n, g, 0:cpg], data_1d, pad_value=0.0)
                if use_fp32:
                    T.tile.cast(data_cal, data_1d, CAST_LOW2HIGH, cpg_padded)
                else:
                    T.copy(data_1d, data_cal)
                T.reduce_sum(data_cal, total, dim=-1)
                T.tile.mul(sq_buf, data_cal, data_cal)
                T.reduce_sum(sq_buf, total_sq, dim=-1)
                cnt = T.cast(cpg, cal_dtype)
                T.tile.div(total, total, cnt)
                T.tile.div(total_sq, total_sq, cnt)
                T.tile.mul(mean_sq_val, total, total)
                T.tile.sub(var_val, total_sq, mean_sq_val)
                eps_v = T.cast(eps, cal_dtype)
                T.tile.add(var_val, var_val, eps_v)
                T.tile.sqrt(std_val, var_val)
                T.copy(gamma[g, 0:cpg], gamma_1d, pad_value=0.0)
                T.copy(beta[g, 0:cpg], beta_1d, pad_value=0.0)
                if use_fp32:
                    T.tile.cast(gamma_cal, gamma_1d, CAST_LOW2HIGH, cpg_padded)
                    T.tile.cast(beta_cal, beta_1d, CAST_LOW2HIGH, cpg_padded)
                else:
                    T.copy(gamma_1d, gamma_cal)
                    T.copy(beta_1d, beta_cal)
                # (x - mean) / std * gamma + beta, in that order: gamma / std is not
                # precomputed because it can exceed the fp32 range, see the expert kernel
                T.tile.sub(data_cal, data_cal, total[0])
                T.tile.div(data_cal, data_cal, std_val[0])
                T.tile.mul(data_cal, data_cal, gamma_cal)
                T.tile.add(data_cal, data_cal, beta_cal)
                if use_fp32:
                    T.tile.cast(data_1d, data_cal, CAST_HIGH2LOW, cpg_padded)
                else:
                    T.copy(data_cal, data_1d)
                T.copy(data_1d[0:cpg], y[cid, 0:cpg])

    return main


# ========== Tiling & Host Wrapper ==========
def _find_block_S(S, cpg, dtype_str, split3=False):
    # UB budget per unit of block_S.
    # split<=2 (double-buffer path): the original all-buffers-live bound,
    # battle-tested on the whole cann-bench case set — the planner does NOT
    # reliably free Pass-1's accumulators on this path (cb14 crash):
    #   per = cpg * (6*cal + 6*dtype)
    # split>2 (serial path): data_buf_db is dead-code-eliminated and the
    # planner frees Pass-1's accumulators before the serial loop. Pass 2 holds
    # data_buf_db[0] (one slot in the single-buffer Pass-1 form), out_buf_db (two slots), data_cal and the four
    # per-tile operands gamma_bc/beta_bc/mean_bc/inv_bc at the same time, i.e.
    # three dtype tiles and five float32 tiles, plus the two padded broadcast
    # staging tiles:
    #   per = cpg * (3*dtype + 5*cal) + 2*cpg_padded*cal
    UB_BUDGET = 192 * 1024
    UB_SERIAL = 196352  # ASCEND_A2A3_UB_SIZE: the serial-branch bound is tight
    UB_STAGING = 160 * 1024  # the two [cpg_padded, block_S] staging buffers
    cal_bytes = 4
    dtype_bytes = 2 if dtype_str in ("float16", "bfloat16") else 4
    cpg_padded = max(((cpg + 15) // 16) * 16, 16)
    c = max(cpg, 1)
    if split3:
        per_unit = c * (3 * dtype_bytes + 5 * cal_bytes) + 2 * cpg_padded * cal_bytes
        staging_unit = 2 * cpg_padded * cal_bytes
        max_block_S = min(UB_SERIAL // per_unit, UB_STAGING // staging_unit)
        max_block_S = (max_block_S // 16) * 16
    else:
        per_unit = c * (6 * cal_bytes + 6 * dtype_bytes)
        max_block_S = (UB_BUDGET // per_unit // 16) * 16
    max_block_S = min(max(max_block_S, 16), 1024)
    for bs in range(max_block_S, 0, -16):
        if S % bs == 0:
            return bs
    # no exact divisor — prefer a block_S whose tail keeps the MTE row
    # pitch quantization safe ((block_S - tail)*elem < 32), so the 2D
    # partial write stays a single burst instead of falling back to
    # cpg serial 1D copies (the hidden-set regression hot spot)
    elem_bytes = 2 if dtype_str in ("float16", "bfloat16") else 4
    for bs in range(max_block_S, 0, -16):
        tail = S % bs
        if tail != 0 and (bs - tail) * elem_bytes < 32:
            return bs
    return max_block_S


def _get_kernel(N, G, cpg, S, S_padded, block_S, s_num, s_num_v0, s_num_v1, split_factor, single_pass, pass1_db, eps, dtype_str, S_orig):
    key = (N, G, cpg, S, S_padded, block_S, s_num, s_num_v0, s_num_v1, split_factor, single_pass, pass1_db, eps, dtype_str, S_orig)
    if key not in _kernel_cache:
        _kernel_cache[key] = group_norm_kernel_expert(
            N,
            G,
            cpg,
            S,
            S_padded,
            block_S,
            s_num,
            s_num_v0,
            s_num_v1,
            split_factor,
            single_pass,
            pass1_db,
            eps,
            dtype_str,
            S_orig,
        )
    return _kernel_cache[key]


def _get_kernel_2d(N, G, cpg, cpg_padded, eps, dtype_str):
    key = (N, G, cpg, cpg_padded, eps, dtype_str)
    if key not in _kernel_cache_2d:
        _kernel_cache_2d[key] = group_norm_kernel_2d(
            N,
            G,
            cpg,
            cpg_padded,
            eps,
            dtype_str,
        )
    return _kernel_cache_2d[key]


def group_norm(x, gamma, beta, num_groups, epsilon=1e-5):
    """GroupNorm host function."""
    if not isinstance(x, torch.Tensor) or not isinstance(gamma, torch.Tensor) or not isinstance(beta, torch.Tensor):
        raise TypeError("group_norm: x/gamma/beta must be torch tensors")
    if x.dim() < 2:
        raise ValueError(f"group_norm: x must be at least 2D [N,C,...], got shape {tuple(x.shape)}")
    if not isinstance(num_groups, int) or isinstance(num_groups, bool) or num_groups <= 0:
        raise ValueError(f"group_norm: num_groups must be a positive int, got {num_groups!r}")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or epsilon <= 0:
        raise ValueError(f"group_norm: epsilon must be a positive number, got {epsilon!r}")

    N = x.shape[0]
    C = x.shape[1]
    if C % num_groups != 0:
        raise ValueError(f"group_norm: C={C} must be divisible by num_groups={num_groups}")
    if gamma.dim() != 1 or gamma.shape[0] != C:
        raise ValueError(f"group_norm: gamma must be 1D [C] with C={C}, got shape {tuple(gamma.shape)}")
    if beta.dim() != 1 or beta.shape[0] != C:
        raise ValueError(f"group_norm: beta must be 1D [C] with C={C}, got shape {tuple(beta.shape)}")
    if x.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise TypeError(f"group_norm: unsupported dtype {x.dtype} (supported: float16/float32/bfloat16)")
    if gamma.dtype != x.dtype or beta.dtype != x.dtype:
        raise TypeError(f"group_norm: x/gamma/beta dtypes must be identical, got x={x.dtype}, gamma={gamma.dtype}, beta={beta.dtype}")
    if not x.is_contiguous() or not gamma.is_contiguous() or not beta.is_contiguous():
        raise ValueError("group_norm: x/gamma/beta must be contiguous tensors")

    original_shape = x.shape
    S = 1
    for i in range(2, x.ndim):
        S *= x.shape[i]

    dtype_str = str(x.dtype).replace("torch.", "")
    cpg = C // num_groups

    if x.ndim == 2:
        # All 2D inputs go through the per-row kernel. The former row-tiled
        # fast path (CANN 9.2: cb13 134->11us) is not included because its
        # [ROWS, cpg_pad] broadcast chain lowers incorrectly on CANN 9.1
        # (the CI runner; 93% mismatch on the (1023,257) smoke case).
        cpg_padded = max(((cpg + 7) // 8) * 8, 8)
        x_3d = x.reshape(N, num_groups, cpg)
        gamma_2d = gamma.reshape(num_groups, cpg)
        beta_2d = beta.reshape(num_groups, cpg)
        func = _get_kernel_2d(N, num_groups, cpg, cpg_padded, epsilon, dtype_str)
        y_3d = func(x_3d, gamma_2d, beta_2d)
        return y_3d.reshape(original_shape)

    block_S = _find_block_S(S, cpg, dtype_str)
    s_num = (S + block_S - 1) // block_S
    S_padded = s_num * block_S

    block_num_base = N * num_groups
    if s_num > 1:
        max_split = CORE_NUM // block_num_base
        # Every core of a group runs the whole Pass-1 statistics pass over the
        # group, so never launch more cores per group than there are s-blocks
        # to hand out: a surplus core only redoes mean/var and writes nothing.
        split_factor = max(1, min(max_split, 20, s_num))
    else:
        split_factor = 1
    if split_factor > 2:
        block_S_db = block_S
        s_num_db = s_num
        # the split>2 serial path never touches data_buf_db (dead-code
        # eliminated) — recompute block_S with the lighter footprint
        bs3 = _find_block_S(S, cpg, dtype_str, split3=True)
        if bs3 > block_S:
            block_S = bs3
            s_num = (S + block_S - 1) // block_S
            S_padded = s_num * block_S
            max_split = CORE_NUM // block_num_base
            split_factor = max(1, min(max_split, 20, s_num))
            if split_factor <= 2:
                # The lighter block_S leaves too few s-blocks for the split>2
                # path: fall back to the double-buffered path, whose block_S
                # must keep the all-buffers-live footprint.
                block_S = block_S_db
                s_num = s_num_db
                S_padded = s_num * block_S
    s_num_v0 = (s_num + split_factor - 1) // split_factor
    s_num_v1 = s_num // split_factor

    single_pass = 1 if s_num == 1 else 0
    # The two-slot Pass 1 keeps data_buf_db live during Pass 1. On the split>2 path
    # block_S was sized assuming data_buf_db is dead there, so the two-slot form is
    # only used when the all-buffers-live bound does not shrink the tile.
    pass1_db = True
    if split_factor > 2 and _find_block_S(S, cpg, dtype_str) < block_S:
        pass1_db = False

    x_4d = x.reshape(N, num_groups, cpg, S)
    gamma_2d = gamma.reshape(num_groups, cpg)
    beta_2d = beta.reshape(num_groups, cpg)

    func = _get_kernel(
        N,
        num_groups,
        cpg,
        S,
        S_padded,
        block_S,
        s_num,
        s_num_v0,
        s_num_v1,
        split_factor,
        single_pass,
        pass1_db,
        epsilon,
        dtype_str,
        S_orig=S,
    )
    y_4d = func(x_4d, gamma_2d, beta_2d)

    return y_4d.reshape(original_shape)


# ----------------------------------------------------------------------------
# Self-test: the 20 cann-bench group_norm cases (deterministic crc32-keyed
# inputs), redistributed by case nature (dispatchable via --level; any failure
# raises AssertionError, so this file exits non-zero):
#
#   L0        gate: the three baseline dtype/shape cases
#   L1        functional: irregular shapes, 2D/3D/4D/5D, num_groups / eps sweeps
#   L2        negative: invalid inputs must be rejected by the wrapper
#   Boundary  special values: inf / NaN / all-zero inputs and the fp16
#             dynamic-range bound (±65504)
#
# Judgement: L0/L1 use mixed tolerance (assert_close); Boundary additionally
# requires exact NaN/Inf pattern equality vs the golden, then mixed tolerance
# over the finite domain (mirroring the online cann-bench matched-ratio
# metric) — MERE/MARE are printed as diagnostics only.
#
# ci/operator_test_manifest.yaml registers this file with
# test_example_group_norm.py, which runs this block under Pytest (#2057).
# ----------------------------------------------------------------------------
_DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# ========== Golden Reference ==========
def golden_group_norm(x, gamma, beta, num_groups, eps=1e-5):
    """PyTorch reference: torch.nn.functional.group_norm."""
    if x.ndim == 2:
        return torch.nn.functional.group_norm(x.unsqueeze(-1), num_groups, gamma, beta, eps).squeeze(-1)
    return torch.nn.functional.group_norm(x, num_groups, gamma, beta, eps)


# ========== Precision Standards ==========
def get_precision(dtype):
    precision_map = {
        "float16": (1e-3, 1e-3),
        "float32": (1e-4, 1e-4),
        "bfloat16": (1e-2, 5e-3),
    }
    return precision_map[dtype]


# ========== cann-bench Precision Checker ==========
def _mere_mare(actual, golden):
    diff = (actual.float() - golden.float()).abs()
    denom = golden.float().abs() + 1e-7
    rel_err = diff / denom
    both_nan = torch.isnan(actual.float()) & torch.isnan(golden.float())
    both_inf = torch.isinf(actual.float()) & torch.isinf(golden.float())
    rel_err = torch.where(both_nan | both_inf, torch.zeros_like(rel_err), rel_err)
    mere = rel_err.mean().item()
    mare = rel_err.max().item()
    return mere, mare


def check_precision(actual, golden, dtype_str, label=""):
    """Special-value judgement, mirroring the online cann-bench metric:

    1. NaN/Inf patterns must match the golden exactly (bit-level semantics)
    2. finite domain: mixed tolerance (atol + rtol*|golden|), same as L0/L1

    MERE/MARE are reported as diagnostics only — strict MARE is meaningless
    near zero (fp16-subnormal outputs give |diff|/|golden| ~ O(1) with
    |diff| < 1 ulp), which is why it is not a gate here.
    """
    a, g = actual.float(), golden.float()
    nan_ok = torch.equal(torch.isnan(a), torch.isnan(g))
    inf_ok = torch.equal(torch.isinf(a), torch.isinf(g))
    if not (nan_ok and inf_ok):
        print(f"[PRECISION_FAIL] {label} dtype={dtype_str} NaN/Inf pattern mismatch (nan_ok={nan_ok} inf_ok={inf_ok})")
        return False
    m = torch.isfinite(g)
    mere = mare = 0.0
    if bool(m.any()):
        atol, rtol = get_precision(dtype_str)
        try:
            torch.testing.assert_close(a[m], g[m], atol=atol, rtol=rtol)
        except AssertionError as e:
            print(f"[PRECISION_FAIL] {label} dtype={dtype_str} mixed tolerance: {str(e).splitlines()[0][:100]}")
            return False
        mere, mare = _mere_mare(a[m], g[m])
    print(f"[PRECISION_PASS] {label} dtype={dtype_str} MERE={mere:.6e} MARE={mare:.6e} (diagnostic)")
    return True


# ========== Input Generation ==========
def _gen_input(shape, dtype, value_range, seed_offset=0):
    torch.manual_seed(42 + seed_offset)
    torch_dtype = _DTYPE_MAP[dtype] if isinstance(dtype, str) else dtype
    dtype_str = dtype if isinstance(dtype, str) else str(dtype).replace("torch.", "")

    if value_range == "inf":
        x = torch.randn(shape, dtype=torch.float32).uniform_(-1, 1)
        x.view(-1)[0] = float("inf")
        if x.numel() > 1:
            x.view(-1)[1] = float("-inf")
    elif value_range == "nan":
        x = torch.randn(shape, dtype=torch.float32).uniform_(-1, 1)
        x.view(-1)[0] = float("nan")
    elif value_range == "zero":
        x = torch.zeros(shape, dtype=torch.float32)
    elif isinstance(value_range, tuple) and value_range[0] == "const":
        x = torch.full(shape, value_range[1], dtype=torch.float32)
    else:
        lo, hi = value_range
        x = torch.empty(shape, dtype=torch.float32).uniform_(lo, hi)

    return x.to(torch_dtype).npu(), dtype_str


def _cleanup_npu():
    gc.collect()
    torch.npu.empty_cache()


# ========== Test Runner ==========
def _run_case(name, shape, dtype, num_groups, eps, value_range, level="l0"):
    _cleanup_npu()
    dtype_str = dtype if isinstance(dtype, str) else str(dtype).replace("torch.", "")
    C = shape[1]

    # crc32-keyed seed: deterministic across processes (hash() is salted)
    x, dtype_str = _gen_input(shape, dtype_str, value_range, seed_offset=zlib.crc32(name.encode()) % 1000)
    gamma = torch.randn(C, dtype=_DTYPE_MAP[dtype_str]).npu()
    beta = torch.randn(C, dtype=_DTYPE_MAP[dtype_str]).npu()

    y = group_norm(x, gamma, beta, num_groups, eps)
    # cann-bench contract: the operator must return a contiguous tensor
    # (view/transpose/expand-style metadata wrapping of padded output is rejected)
    assert y.is_contiguous(), f"{level} {name}: output is non-contiguous (strides {y.stride()}, shape {tuple(y.shape)})"
    if isinstance(value_range, tuple) and value_range[0] == "const":
        ref = _golden64(x.cpu(), gamma.cpu(), beta.cpu(), num_groups, eps).to(_DTYPE_MAP[dtype_str])
    else:
        ref = golden_group_norm(x.cpu().float(), gamma.cpu().float(), beta.cpu().float(), num_groups, eps).to(_DTYPE_MAP[dtype_str])

    if level in ("l0", "l1"):
        atol, rtol = get_precision(dtype_str)
        max_diff = (y.cpu().float() - ref.float()).abs().max().item()
        try:
            torch.testing.assert_close(y.cpu(), ref, atol=atol, rtol=rtol)
            print(f"[PRECISION_PASS] {level} {name} shape={shape} dtype={dtype_str} max_diff={max_diff:.6e}")
            return True
        except Exception as e:
            print(f"[PRECISION_FAIL] {level} {name} shape={shape} dtype={dtype_str} max_diff={max_diff:.6e}: {e}")
            return False
    else:
        return check_precision(y.cpu(), ref, dtype_str, label=f"{level} {name} shape={shape}")


# ========== cann-bench case tables (20 cases, redistributed by nature) ==========
# (cann-bench case id, shape, dtype, num_groups, eps, value_range)
L0_CASES = [
    (1, [8, 32, 64, 64], "float16", 8, 1e-5, (-1, 1)),  # 4D baseline fp16
    (2, [4, 64, 128, 128], "float32", 16, 1e-5, (-2, 2)),  # 4D baseline fp32
    (3, [2, 128, 256, 256], "bfloat16", 32, 1e-5, (-3, 3)),  # 4D baseline bf16
]

L1_CASES = [
    (4, [16, 257, 32, 31], "float16", 1, 1e-5, (-10, 10)),  # irregular C/S
    (5, [8, 512, 17, 15], "float32", 2, 1e-5, (-100, 100)),
    (6, [64, 64, 128], "bfloat16", 4, 1e-5, (-5, 5)),  # 3D
    (7, [2, 256, 128, 128], "float16", 16, 1e-5, (-0.1, 0.1)),
    (8, [16, 127, 31, 33], "float32", 1, 1e-6, (-1, 1)),
    (9, [3, 64, 64, 64], "bfloat16", 8, 1e-3, (-0.5, 0.5)),
    (10, [7, 32, 63, 65], "float16", 4, 1e-4, (-1, 2)),
    (11, [3, 64, 127, 129], "float32", 8, 1e-4, (-50, 100)),
    (12, [5, 48, 33, 65], "bfloat16", 6, 1e-4, (-3, 6)),
    (13, [1023, 257], "float16", 1, 1e-6, (-1, 1)),  # 2D developer path
    (14, [2, 60, 5, 7, 480], "float32", 4, 1e-5, (-10, 10)),  # 5D
    (18, [2, 256, 127, 129], "bfloat16", 16, 1e-5, (-0.2, 0.2)),
    (20, [1, 513, 63, 63], "float32", 3, 1e-6, (-20, 40)),
    (23, [1, 16, 12288], "float32", 1, 1e-5, (-1, 1)),  # serial branch at the fp32 UB budget
    (24, [1, 16, 28800], "float32", 1, 1e-5, (-1, 1)),  # serial branch, single-buffer Pass 1
]

BOUNDARY_CASES = [
    (15, [4, 31, 251, 251], "bfloat16", 1, 1e-8, "inf"),  # ±inf injection
    (16, [2, 64, 67, 71], "float16", 8, 1e-7, "nan"),  # NaN injection
    (17, [8, 127, 33, 31], "float32", 1, 1e-4, "zero"),  # all-zero input
    (19, [4, 128, 255, 257], "float16", 32, 1e-3, (-65504, 65504)),  # fp16 range bound
    (21, [4, 16, 8, 8], "float32", 1, 1e-5, ("const", 128.0)),  # non-zero constant group
    (22, [2, 16, 1, 1], "float16", 1, 1e-5, ("const", 128.0)),  # non-zero constant group, S=1
]

# Coverage manifest (dimension -> number of L1/L2/Boundary cases covering it).
# Counts are derived from the case tables above; one case may cover several
# dimensions, so the counts are not expected to sum to the number of cases.
COVERAGE_CATEGORY = "Vector"
COVERAGE_MANIFEST = {
    "D-DTYPE-fp16": 6,
    "D-DTYPE-fp32": 6,
    "D-DTYPE-bf16": 5,
    "D-SHAPE-2D": 1,
    "D-SHAPE-3D": 1,
    "D-SHAPE-4D": 14,
    "D-SHAPE-5D": 1,
    "D-SHAPE-IRREGULAR": 14,
    "D-SHAPE-PRIME": 14,
    "D-SHAPE-EDGE": 3,
    "D-PARAM-num_groups": 20,
    "D-PARAM-eps": 20,
    "D-SPECIAL-INF": 1,
    "D-SPECIAL-NAN": 1,
    "D-SPECIAL-ZERO": 1,
    "D-SPECIAL-CONST": 10,
    "D-SPECIAL-DBOUND": 1,
    "D-EXC-DTYPE": 1,
    "D-EXC-SHAPE": 1,
    "D-EXC-INPUT": 1,
}
COVERAGE_NA = {}


# ========== L0 (gate) ==========
def run_l0():
    failures = [cid for cid, shape, dtype, g, eps, vr in L0_CASES if not _run_case(f"cb{cid}", shape, dtype, g, eps, vr, level="l0")]
    assert not failures, f"L0 gate failed for cann-bench cases: {failures}"


# ========== L1 (functional) ==========
def run_l1():
    failures = [cid for cid, shape, dtype, g, eps, vr in L1_CASES if not _run_case(f"cb{cid}", shape, dtype, g, eps, vr, level="l1")]
    assert not failures, f"L1 functional failed for cann-bench cases: {failures}"


# ========== L2 (negative: invalid inputs must be rejected) ==========
def run_l2():

    def _expect_reject(desc, fn):
        try:
            fn()
        except Exception:  # noqa: BLE001
            print(f"[L2_PASS] {desc}: correctly rejected")
            return True
        print(f"[L2_FAIL] {desc}: invalid input silently accepted")
        return False

    cases = [
        (
            "unsupported_dtype_int32",
            lambda: group_norm(
                torch.ones(2, 8, 4, 4, dtype=torch.int32).npu(),
                torch.ones(8, dtype=torch.int32).npu(),
                torch.ones(8, dtype=torch.int32).npu(),
                2,
                1e-5,
            ),
        ),
        (
            "c_not_divisible_by_num_groups",
            lambda: group_norm(
                torch.randn(2, 7, 4, 4, dtype=torch.float16).npu(),
                torch.randn(7, dtype=torch.float16).npu(),
                torch.randn(7, dtype=torch.float16).npu(),
                3,
                1e-5,
            ),
        ),
        ("none_input", lambda: group_norm(None, None, None, 1, 1e-5)),
    ]
    failures = [desc for desc, fn in cases if not _expect_reject(desc, fn)]
    assert not failures, f"L2 negative tests failed for: {failures}"


def _golden64(x, gamma, beta, num_groups, eps):
    """float64 reference for x of shape [N, C, ...] with per-channel gamma/beta."""
    xf, gf, bf = x.double(), gamma.double(), beta.double()
    n, c = xf.shape[0], xf.shape[1]
    s = xf.numel() // (n * c)
    grp = xf.reshape(n, num_groups, c // num_groups, s) if s > 1 else xf.reshape(n, num_groups, c // num_groups, 1)
    mean = grp.mean(dim=(2, 3), keepdim=True)
    var = grp.var(dim=(2, 3), unbiased=False, keepdim=True)
    y = (grp - mean) / torch.sqrt(var + eps) * gf.reshape(1, num_groups, c // num_groups, 1)
    return (y + bf.reshape(1, num_groups, c // num_groups, 1)).reshape(xf.shape)


def _run_const_group(name, shape, dtype, gamma_v, perturb, rtol):
    """Non-zero constant group judged against a float64 reference.

    gamma = 1e38 with std = sqrt(eps) makes a precomputed gamma / std overflow to inf, although
    the correct result (y == beta, or about +-4.8e35 with two perturbed channels) is finite.
    """
    _cleanup_npu()
    x = torch.full(shape, 128.0, dtype=torch.float32)
    if perturb:
        delta = 2.0**-16
        x[:, 0] = 128.0 + delta
        x[:, 1] = 128.0 - delta
    x = x.to(_DTYPE_MAP[dtype]).npu()
    gamma = torch.full((shape[1],), gamma_v, dtype=torch.float32).to(_DTYPE_MAP[dtype]).npu()
    beta = torch.full((shape[1],), 0.001, dtype=torch.float32).to(_DTYPE_MAP[dtype]).npu()
    y = group_norm(x, gamma, beta, 1, 1e-5)
    ref = _golden64(x.cpu(), gamma.cpu(), beta.cpu(), 1, 1e-5)
    y64 = y.cpu().double()
    try:
        torch.testing.assert_close(y64, ref, rtol=rtol, atol=0)
        rel = ((y64 - ref).abs() / ref.abs().clamp_min(1e-300)).max().item() if torch.isfinite(ref).all() else float("nan")
        print(f"[PRECISION_PASS] boundary {name} shape={shape} dtype={dtype} gamma={gamma_v:g} constant-group max_rel={rel:.3e}")
        return True
    except Exception as e:  # noqa: BLE001
        print(
            f"[PRECISION_FAIL] boundary {name} shape={shape} dtype={dtype} gamma={gamma_v:g} constant-group: {str(e).splitlines()[0][:100]}"
        )
        return False


# ========== Boundary (special values) ==========
def run_boundary():
    failures = [
        cid for cid, shape, dtype, g, eps, vr in BOUNDARY_CASES if not _run_case(f"cb{cid}", shape, dtype, g, eps, vr, level="boundary")
    ]
    assert not failures, f"boundary tests failed for cann-bench cases: {failures}"
    # The folded affine x*(gamma/std) + (beta - mean*gamma/std) returns 0 instead of beta for
    # these inputs (|mean*gamma/std| ~ 4e4 rounds beta away in float32).
    const_cases = [
        ("const2d", [2, 16], "float32", 1.0, False, 1e-6),
        ("const4d_s1", [2, 16, 1, 1], "float32", 1.0, False, 1e-6),
        ("const4d", [2, 16, 8, 8], "float32", 1.0, False, 1e-6),
        ("const4d_fp16", [2, 16, 8, 8], "float16", 1.0, False, 1e-3),
        ("overflow2d", [2, 16], "float32", 1e38, False, 1e-6),
        ("overflow4d", [2, 16, 8, 8], "float32", 1e38, False, 1e-6),
        ("overflow_perturbed2d", [2, 16], "float32", 1e38, True, 1e-5),
        ("overflow_perturbed4d", [2, 16, 8, 8], "float32", 1e38, True, 1e-5),
    ]
    failed = [
        name
        for name, shape, dtype, gamma_v, perturb, rtol in const_cases
        if not _run_const_group(name, shape, dtype, gamma_v, perturb, rtol)
    ]
    assert not failed, f"constant-group tests failed: {failed}"


def main():
    parser = argparse.ArgumentParser(description="GroupNorm self-test (cann-bench 20 cases)")
    parser.add_argument(
        "--level",
        default="all",
        choices=["l0", "l1", "l2", "boundary", "all"],
        help="Test level to run (default: all)",
    )
    args = parser.parse_args()

    torch.manual_seed(0)

    if args.level in ("l0", "all"):
        run_l0()
    if args.level in ("l1", "all"):
        run_l1()
    if args.level in ("l2", "all"):
        run_l2()
    if args.level in ("boundary", "all"):
        run_boundary()

    print("Test Passed!")


if __name__ == "__main__":
    main()
