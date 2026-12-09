"""Gated MLA prefill forward for Ascend: Q absorption, latent attention, value recovery and a per-channel sigmoid gate.

This is the attention block of the Kimi K3 Gated MLA layer, from the seven
already-projected inputs up to but not including W_O. The layer is NoPE, so the
64-wide auxiliary cache carries plain key channels rather than rotary ones, and
the output gate is enabled in the released configuration.

Semantics, for batch b, query row t, head h, with D=128, R=512, E=64, scale = (D + E) ** -0.5:

    ql[b,t,h,:]    = q_content[b,t,h,:] @ w_k[h]                     # [128] @ [128,512] -> [512]
    s[b,t,h,k]     = scale * ( ql[b,t,h,:] . c[b,k,:] + qa[b,t,h,:] . e[b,k,:] )
    p[b,t,h,k]     = softmax_k( s[b,t,h,k] )  over visible k only
    z[b,t,h,:]     = sum_k p[b,t,h,k] * c[b,k,:]                     # [512], FP32
    y[b,t,h,:]     = ( z[b,t,h,:] @ w_v[h].T ) * sigmoid( gate_logits[b,t,h,:] )   # [128]

A key k is visible to query row t when k < min(query_start + t + 1, kv_len);
rows past the valid query length write exact zeros. Scores, the online softmax
state and z are FP32; ql, the caches, the weights, the gate and y share the
input dtype.

The attention core keeps two entry points that agree bit for bit. Head-aligned
shapes whose cache fits one KV block, at batch one, compile `main_pipelined`,
which skews the Cube loop by one wave so the QK of a wave is issued before the
PV of the previous one and the Vector softmax between them overlaps a Cube GEMM.
Every other shape compiles `main`. The batch bound is a correctness one: C and E
are L1-resident under a batch tag, and across a batch change the earlier QK
would reload them into the buffers the pending PV still reads.

Run `python example_gated_mla_prefill.py` to check the chain against a PyTorch
reference on a real NPU.
"""

from functools import lru_cache
import math
from numbers import Real
import struct

import torch
import tilelang
from tilelang import language as T

EXPERT_PASSES = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
}
DTYPES = {torch.float16: "float16", torch.bfloat16: "bfloat16"}


# --- host scalar/span checks, inlined verbatim from the package --------------
INT32_MAX = 2**31 - 1


def public_prefill_block_n(batch, query_capacity, heads, cache_capacity, scale):
    """Measured seven-input profile only; no device metadata values are inputs."""
    if (batch, query_capacity, heads, cache_capacity) == (1, 128, 96, 128) and scale == 1 / math.sqrt(192):
        return 128
    return 64


def validated_host_scale(scale, default):
    if scale is None:
        return default
    if isinstance(scale, bool) or not isinstance(scale, Real):
        raise TypeError("scale must be a finite positive host number, not bool or Tensor")
    try:
        value = float(scale)
    except (OverflowError, ValueError) as error:
        raise ValueError("scale must be finite and positive") from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError("scale must be finite and positive")
    try:
        as_float32 = struct.unpack("=f", struct.pack("=f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError("scale must convert to a finite nonzero float32") from error
    if not math.isfinite(as_float32) or as_float32 <= 0:
        raise ValueError("scale must convert to a finite nonzero float32")
    # Keep the original host float: route equality and factory keys are unchanged.
    return value


def checked_elements(name, *shape):
    if any(type(dimension) is not int or dimension < 0 for dimension in shape):
        raise ValueError(f"{name} dimensions must be nonnegative host integers")
    elements = math.prod(shape)
    if elements > INT32_MAX:
        raise ValueError(f"{name} dense element span {elements} exceeds signed int32 indexing")
    return elements


def _positive(**dimensions):
    if any(type(value) is not int or value < 1 for value in dimensions.values()):
        raise ValueError("positive host dimensions required: " + ",".join(dimensions))


def validate_projection_spans(batch, query_capacity, heads, *, packed=False):
    _positive(batch=batch, query_capacity=query_capacity, heads=heads)
    if type(packed) is not bool:
        raise TypeError("packed must be bool")
    checked_elements("projection QL/Z", batch, query_capacity, heads, 512)
    checked_elements("packed weight" if packed else "projection weight", heads, 256 if packed else 128, 512)
    # Q/QA/G/Y widths are <=512 and each output is an independent allocation.


def validate_tail_spans(batch, extent, tile):
    _positive(batch=batch, extent=extent, tile=tile)
    checked_elements("tail source", batch, extent, 512)
    checked_elements("tail padded output", batch, tile, 512)


def validate_split_spans(batch, heads, *, block_m=32, split_count=6):
    _positive(batch=batch, heads=heads, block_m=block_m, split_count=split_count)
    tasks = batch * ((heads + block_m - 1) // block_m) * split_count
    checked_elements("decode partial Z", tasks, block_m, 512)
    checked_elements("decode merged Z", batch, heads, 512)
    checked_elements("metadata", batch, 8)
    # Partial maximum/normalizer have the same first axes and a smaller width.
    return tasks


def validate_attention_spans(
    batch, query_capacity, heads, cache_capacity, *, decode=False, block_m=32, block_n=64, split_count=6, max_blocks=20
):
    _positive(batch=batch, query_capacity=query_capacity, heads=heads, cache_capacity=cache_capacity)
    if block_m not in (16, 32) or block_n not in (64, 128):
        raise ValueError("unsupported attention tile")
    if type(max_blocks) is not int or not 1 <= max_blocks <= 24:
        raise ValueError("max_blocks must be in [1,24]")
    if type(split_count) is not int or split_count not in (1, 2, 3, 4, 6, 8):
        raise ValueError("unsupported split_count")
    checked_elements("attention QL/Z", batch, query_capacity, heads, 512)
    checked_elements("latent cache C", batch, cache_capacity, 512)
    checked_elements("metadata", batch, 8)
    # QA/E are independent buffers with width64, bounded by their width512 peers.
    rows = heads if decode else query_capacity * heads
    tasks = (
        validate_split_spans(batch, heads, block_m=block_m, split_count=split_count)
        if decode
        else batch * ((rows + block_m - 1) // block_m)
    )
    if tasks >= INT32_MAX - 23:
        raise ValueError("attention task/wave IDs exceed signed int32")
    if rows % block_m:
        validate_tail_spans(batch, rows, block_m)
    if cache_capacity % block_n:
        validate_tail_spans(batch, cache_capacity, block_n)
    blocks = min(max_blocks, tasks)
    checked_elements("score workspace", blocks, block_m, block_n)
    checked_elements("probability workspace", blocks, block_m, 2 * block_n)
    checked_elements("latent workspace", blocks, block_m, 512)


def projection_plan(B, Tq, H, tiles_per_row):
    if any(type(value) is not int or value <= 0 for value in (B, Tq, H)):
        raise ValueError("B, Tq and H must be positive Python integers")
    validate_projection_spans(B, Tq, H)
    tasks = B * Tq * H * tiles_per_row
    if tasks > 2**31 - 1:
        raise ValueError("projection task count exceeds signed int32 indexing")
    blocks = min(20, (tasks + 1) // 2)
    workers = 2 * blocks
    return dict(tasks=tasks, blocks=blocks, aiv_workers=workers, rounds=(tasks + workers - 1) // workers)


def _target(target):
    if target not in ("pto", "ascendc"):
        raise ValueError("target must be 'pto' or 'ascendc'")


def _tensor(name, value, shape=None, dtype=None, device=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if shape is not None and tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous; strided deployment inputs are not supported")
    if dtype is not None and value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on {device}")
    if value.device.type not in ("npu", "privateuseone"):
        raise ValueError(f"{name} must be on an NPU")


@lru_cache(maxsize=128)
def q_absorb_kernel(B, Tq, H, dtype="float16", *, target="pto"):
    _target(target)
    if dtype not in DTYPES.values():
        raise TypeError("projection dtype must be float16 or bfloat16")
    plan = projection_plan(B, Tq, H, 8)
    tasks, blocks, workers, rounds = (plan[name] for name in ("tasks", "blocks", "aiv_workers", "rounds"))

    @T.prim_func
    def main(
        Q: T.Tensor((B, Tq, H, 128), dtype),
        W: T.Tensor((H, 128, 512), dtype),
        QL: T.Tensor((B, Tq, H, 512), dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (cid, vid):
            qh = T.alloc_ub((128,), dtype)
            qf = T.alloc_ub((128,), "float32")
            wh = T.alloc_ub((128, 64), dtype)
            wf = T.alloc_ub((128, 64), "float32")
            out = T.alloc_ub((64,), "float32")
            outh = T.alloc_ub((64,), dtype)
            T.annotate_address({qh: 0, qf: 256, wh: 768, wf: 17152, out: 49920, outh: 50176})
            with T.Scope("V"):
                for turn in T.serial(rounds):
                    task = cid * 2 + vid + turn * workers
                    if task < tasks:
                        row = task // 8
                        r0 = (task % 8) * 64
                        h = row % H
                        t = (row // H) % Tq
                        b = row // (H * Tq)
                        T.copy(Q[b, t, h, 0], qh)
                        T.copy(W[h, 0, r0], wh)
                        T.barrier_all()
                        T.copy(qh, qf)
                        T.copy(wh, wf)
                        T.barrier_all()
                        for i, j in T.Parallel(128, 64):
                            wf[i, j] = wf[i, j] * qf[i]
                        T.barrier_all()
                        T.reduce_sum(wf, out, dim=0)
                        T.barrier_all()
                        T.copy(out, outh)
                        T.barrier_all()
                        T.copy(outh, QL[b, t, h, r0])
                        T.barrier_all()

    return tilelang.compile(main, out_idx=[-1], target=target, pass_configs=EXPERT_PASSES)


@lru_cache(maxsize=128)
def value_gate_kernel(B, Tq, H, dtype="float16", *, target="pto"):
    _target(target)
    if dtype not in DTYPES.values():
        raise TypeError("projection dtype must be float16 or bfloat16")
    plan = projection_plan(B, Tq, H, 4)
    tasks, blocks, workers, rounds = (plan[name] for name in ("tasks", "blocks", "aiv_workers", "rounds"))

    @T.prim_func
    def main(
        Z: T.Tensor((B, Tq, H, 512), "float32"),
        W: T.Tensor((H, 128, 512), dtype),
        G: T.Tensor((B, Tq, H, 128), dtype),
        Metadata: T.Tensor((B, 8), "int32"),
        Y: T.Tensor((B, Tq, H, 128), dtype),
    ):
        with T.Kernel(blocks, is_npu=True) as (cid, vid):
            z = T.alloc_ub((512,), "float32")
            wh = T.alloc_ub((32, 512), dtype)
            wf = T.alloc_ub((32, 512), "float32")
            out = T.alloc_ub((32,), "float32")
            gh = T.alloc_ub((32,), dtype)
            gf = T.alloc_ub((32,), "float32")
            sigmoid = T.alloc_ub((32,), "float32")
            yh = T.alloc_ub((32,), dtype)
            T.annotate_address({z: 0, wh: 2048, wf: 34816, out: 100352, gh: 100480, gf: 100544, sigmoid: 100672, yh: 100800})
            with T.Scope("V"):
                for turn in T.serial(rounds):
                    task = cid * 2 + vid + turn * workers
                    if task < tasks:
                        row = task // 4
                        v0 = (task % 4) * 32
                        h = row % H
                        t = (row // H) % Tq
                        b = row // (H * Tq)
                        if t < Metadata[b, 0]:
                            T.copy(Z[b, t, h, 0], z)
                            T.copy(W[h, v0, 0], wh)
                            T.copy(G[b, t, h, v0], gh)
                            T.barrier_all()
                            T.copy(wh, wf)
                            T.copy(gh, gf)
                            T.barrier_all()
                            for i, j in T.Parallel(32, 512):
                                wf[i, j] = wf[i, j] * z[j]
                            T.barrier_all()
                            T.reduce_sum(wf, out, dim=1)
                            T.barrier_all()
                            T.tile.abs(sigmoid, gf)
                            T.barrier_all()
                            T.tile.mul(sigmoid, sigmoid, -1.0)
                            T.barrier_all()
                            T.tile.exp(sigmoid, sigmoid)
                            T.barrier_all()
                            for i in T.Parallel(32):
                                sigmoid[i] = T.if_then_else(gf[i] >= 0, 1.0 / (1.0 + sigmoid[i]), sigmoid[i] / (1.0 + sigmoid[i]))
                            T.barrier_all()
                            T.tile.mul(out, out, sigmoid)
                            T.barrier_all()
                            T.copy(out, yh)
                            T.barrier_all()
                            T.copy(yh, Y[b, t, h, v0])
                            T.barrier_all()
                        else:
                            # A row past the valid query length is not an
                            # attention output at all: both references leave it
                            # zero and read neither the latent nor the gate
                            # there. Writing that zero directly, rather than
                            # scaling an already zero latent by the gate, is
                            # what keeps the inactive tail exact when the gate
                            # of a padding row is not a finite number.
                            T.tile.fill(out, 0.0)
                            T.barrier_all()
                            T.copy(out, yh)
                            T.barrier_all()
                            T.copy(yh, Y[b, t, h, v0])
                            T.barrier_all()

    return tilelang.compile(main, out_idx=[-1], target=target, pass_configs=EXPERT_PASSES)


def q_absorb(q_content, w_k, *, target="pto"):
    """Return Q@W_K in input dtype; FP32 accumulation, explicit output rounding."""
    _target(target)
    _tensor("q_content", q_content)
    if q_content.ndim != 4 or q_content.shape[-1] != 128:
        raise ValueError("q_content must have shape [B,Tq,H,128]")
    if q_content.dtype not in DTYPES:
        raise TypeError("q_content must be float16 or bfloat16")
    B, Tq, H, _ = map(int, q_content.shape)
    projection_plan(B, Tq, H, 8)
    _tensor("w_k", w_k, (H, 128, 512), q_content.dtype, q_content.device)
    return q_absorb_kernel(B, Tq, H, DTYPES[q_content.dtype], target=target)(q_content, w_k)


def value_gate(latent_out, w_v, gate_logits, metadata, *, target="pto"):
    """Return (Z@W_V.T)*sigmoid(G); Z is FP32, W/G/output share FP16 or BF16.

    metadata supplies the valid query length per batch. Rows at or beyond it
    are written as zeros without reading the gate, which is the only way the
    inactive tail can stay exact: their latent is already zero, and a zero
    times a gate that is not a finite number is a NaN rather than a zero.
    """
    _target(target)
    _tensor("latent_out", latent_out, dtype=torch.float32)
    if latent_out.ndim != 4 or latent_out.shape[-1] != 512:
        raise ValueError("latent_out must have shape [B,Tq,H,512]")
    B, Tq, H, _ = map(int, latent_out.shape)
    projection_plan(B, Tq, H, 4)
    if not isinstance(w_v, torch.Tensor) or w_v.dtype not in DTYPES:
        raise TypeError("w_v must be float16 or bfloat16")
    _tensor("w_v", w_v, (H, 128, 512), w_v.dtype, latent_out.device)
    _tensor("gate_logits", gate_logits, (B, Tq, H, 128), w_v.dtype, latent_out.device)
    _tensor("metadata", metadata, (B, 8), torch.int32, latent_out.device)
    return value_gate_kernel(B, Tq, H, DTYPES[w_v.dtype], target=target)(latent_out, w_v, gate_logits, metadata)


DEFAULT_SCALE = 1.0 / math.sqrt(192)


def _validated_scale(scale):
    """Validate a host scalar without inspecting any tensor values."""
    return validated_host_scale(scale, DEFAULT_SCALE)


def probability_precision_mode(dtype):
    """Static dtype policy; there is no runtime opt-out of the BF16 repair."""
    if dtype == "float16":
        return "fp16_p_single"
    if dtype == "bfloat16":
        return "bf16_p_hi_residual"
    raise ValueError("dtype must be 'float16' or 'bfloat16'")


def buffer_plan(
    block_m=32, block_n=64, *, batch=1, heads=96, query_capacity=1, max_blocks=24, dtype="float16", has_ql_residual=False, pipeline_stages=1
):
    """Pure host metadata: disjoint, 32-byte-aligned addresses per memory scope."""
    if block_m not in (16, 32) or block_n not in (64, 128):
        raise ValueError("Cube decode supports block_m in (16,32), block_n in (64,128)")
    if type(has_ql_residual) is not bool:
        raise TypeError("has_ql_residual must be bool")
    mode = probability_precision_mode(dtype)
    hm = block_m // 2
    probability_columns = block_n * (2 if dtype == "bfloat16" else 1)
    sizes = {
        "L1": {
            "q_l1": block_m * 512 * 2,
            "qa_l1": block_m * 64 * 2,
            "c_l1": block_n * 512 * 2,
            "e_l1": block_n * 64 * 2,
            "p_l1": block_m * block_n * 2,
        },
        "L0C": {
            "score_l0c": block_m * block_n * 4,
            "partial_l0c": block_m * 512 * 4,
        },
        "UB": {
            "z": hm * 512 * 4,
            "scores": hm * block_n * 4,
            "normalizer": hm * 4,
            "maximum": hm * 4,
            "previous": hm * 4,
            "block_sum": hm * 4,
            "p_half": hm * block_n * 2,
            "partial": hm * 512 * 4,
        },
    }
    if has_ql_residual:
        sizes["L1"]["q_lo_l1"] = block_m * 512 * 2
    if dtype == "bfloat16":
        sizes["UB"]["prob_round_ub"] = hm * block_n * 4
    if pipeline_stages == 2:
        sizes["UB"]["normalizer_slot0"] = hm * 4
        sizes["UB"]["normalizer_slot1"] = hm * 4
    sizes["UB"].update(
        column_indices=block_n * 4,
        prefix_mask=32,
        select_scratch=block_n * 4,
        mask_columns=hm * block_n * 4,
        block_mask=hm * 32,
        block_select_scratch=hm * block_n * 4,
    )
    result = {}
    for scope, buffers in sizes.items():
        end = 0
        rows = {}
        for name, count in buffers.items():
            start = (end + 31) // 32 * 32
            rows[name] = {"offset": start, "bytes": count, "end": start + count}
            end = start + count
        result[scope] = {"buffers": rows, "total_bytes": end}
    total_tasks = batch * ((query_capacity * heads + block_m - 1) // block_m)
    blocks = min(max_blocks, total_tasks)
    result["logical_tasks"] = total_tasks
    result["physical_blocks"] = blocks
    result["waves"] = (total_tasks + blocks - 1) // blocks
    pipeline_slots = 2 if pipeline_stages == 2 else 1
    result["pipeline_slots"] = pipeline_slots
    result["workspace_bytes"] = pipeline_slots * blocks * (block_m * block_n * 4 + block_m * probability_columns * 2 + block_m * 512 * 4)
    result["has_ql_residual"] = has_ql_residual
    result["query_precision_mode"] = "hi_plus_residual" if has_ql_residual else "single"
    result["precision_mode"] = mode
    result["probability_columns"] = probability_columns
    return result


@lru_cache(maxsize=128, typed=True)
def build_cube_attention(
    *,
    batch=1,
    heads=96,
    query_capacity=1,
    cache_capacity=128,
    block_m=32,
    block_n=64,
    target="pto",
    dtype="float16",
    max_blocks=24,
    scale=None,
    has_ql_residual=False,
):
    """Compile prefill/continuation shapes; runtime metadata VALUES are not factory arguments.

    Tail aliases have original tensor shapes on aligned axes. The production
    entry below launches only necessary NPU tail preparation, then this kernel.
    """
    if target not in ("pto", "ascendc"):
        raise ValueError("target must be 'pto' or 'ascendc'")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("dtype must be 'float16' or 'bfloat16'")
    scale = _validated_scale(scale)
    if any(type(value) is not int or value < 1 for value in (batch, heads, query_capacity, cache_capacity)):
        raise ValueError("batch, heads, query_capacity and cache_capacity must be positive integers")
    if type(max_blocks) is not int or not 1 <= max_blocks <= 24:
        raise ValueError("max_blocks must be an integer in[1,24]")
    validate_attention_spans(batch, query_capacity, heads, cache_capacity, block_m=block_m, block_n=block_n, max_blocks=max_blocks)
    rows = query_capacity * heads
    if rows >= 2**31 or cache_capacity >= 2**31:
        raise ValueError("row and cache extents must fit signed int32")
    plan = buffer_plan(
        block_m,
        block_n,
        batch=batch,
        heads=heads,
        query_capacity=query_capacity,
        max_blocks=max_blocks,
        dtype=dtype,
        has_ql_residual=has_ql_residual,
        pipeline_stages=2 if ((cache_capacity + block_n - 1) // block_n == 1 and heads % block_m == 0 and batch == 1) else 1,
    )
    l1 = {name: row["offset"] for name, row in plan["L1"]["buffers"].items()}
    q_lo_offset = l1.get("q_lo_l1", 0)
    l0c = {name: row["offset"] for name, row in plan["L0C"]["buffers"].items()}
    ub = {name: row["offset"] for name, row in plan["UB"]["buffers"].items()}
    use_p_residual = dtype == "bfloat16"
    probability_columns = plan["probability_columns"]
    prob_round_offset = ub.get("prob_round_ub", plan["UB"]["total_bytes"])
    row_tiles = (rows + block_m - 1) // block_m
    total_tasks = batch * row_tiles
    if total_tasks >= 2**31 - 24:
        raise ValueError("task IDs must fit signed int32")
    blocks = min(max_blocks, total_tasks)
    waves = (total_tasks + blocks - 1) // blocks
    head_remainder = rows % block_m
    head_tail_extent = block_m if head_remainder else rows
    half_m = block_m // 2
    iterations = (cache_capacity + block_n - 1) // block_n
    single_block_uniform = iterations == 1 and heads % block_m == 0
    # The pipelined entry additionally needs batch == 1. Its Cube loop issues the
    # QK of wave w before the PV of wave w-1, and that QK may reload C/E for a new
    # batch into the same L1 buffers the pending PV still reads. With one batch the
    # cache tag never changes so the conflict cannot arise; more than one would need
    # a second C/E slot and an L1 budget confirmed on hardware.
    # test_the_pipelined_entry_is_compiled_only_inside_its_documented_domain
    # in this example's test file pins this boundary.
    pipeline_domain = single_block_uniform and batch == 1
    pv_l0_k = 64 if target == "pto" else 32

    def allocate_query_residual(q_hi_buffer):
        # Returning the existing Buffer allocates nothing for the static None path.
        if has_ql_residual:
            return T.alloc_L1((block_m, 512), dtype)
        return q_hi_buffer

    @T.prim_func
    def main(
        QL: T.Tensor((batch, rows, 512), dtype),
        QA: T.Tensor((batch, rows, 64), dtype),
        C: T.Tensor((batch, cache_capacity, 512), dtype),
        E: T.Tensor((batch, cache_capacity, 64), dtype),
        Metadata: T.Tensor((batch, 8), "int32"),
        QTail: T.Tensor((batch, head_tail_extent, 512), dtype),
        QATail: T.Tensor((batch, head_tail_extent, 64), dtype),
        CPad: T.Tensor((batch, block_n, 512), dtype),
        EPad: T.Tensor((batch, block_n, 64), dtype),
        QLo: T.Tensor((batch, rows, 512), dtype),
        QLoTail: T.Tensor((batch, head_tail_extent, 512), dtype),
        Z: T.Tensor((batch, rows, 512), "float32"),
        score_workspace: T.Tensor((blocks, block_m, block_n), "float32"),
        probability_workspace: T.Tensor((blocks, block_m, probability_columns), dtype),
        partial_workspace: T.Tensor((blocks, block_m, 512), "float32"),
    ):
        with T.Kernel(blocks, is_npu=True) as (cid, vid):
            row0 = vid * half_m
            c_live_rows = T.alloc_var("int32", init=0)
            c_last_row = T.alloc_var("int32", init=0)
            c_max_visible = T.alloc_var("int32", init=0)
            c_kvlen = T.alloc_var("int32", init=0)
            c_cached_bid = T.alloc_var("int32")
            c_prefetched_task = T.alloc_var("int32")
            c_next_task = T.alloc_var("int32")
            c_next_bid = T.alloc_var("int32")
            c_next_row = T.alloc_var("int32")
            c_next_live_rows = T.alloc_var("int32")
            v_live_rows = T.alloc_var("int32", init=0)
            v_last_row = T.alloc_var("int32", init=0)
            v_max_visible = T.alloc_var("int32", init=0)
            v_start = T.alloc_var("int32", init=0)
            v_kvlen = T.alloc_var("int32", init=0)
            valid_rows = T.alloc_var("int32", init=0)
            mask_limit = T.alloc_var("int32", init=0)
            mask_remaining = T.alloc_var("int32", init=0)
            q_l1 = T.alloc_L1((block_m, 512), dtype)
            q_lo_l1 = allocate_query_residual(q_l1)
            qa_l1 = T.alloc_L1((block_m, 64), dtype)
            c_l1 = T.alloc_L1((block_n, 512), dtype)
            e_l1 = T.alloc_L1((block_n, 64), dtype)
            p_l1 = T.alloc_L1((block_m, block_n), dtype)
            score_l0c = T.alloc_L0C((block_m, block_n), "float32")
            partial_l0c = T.alloc_L0C((block_m, 512), "float32")
            z = T.alloc_ub((half_m, 512), "float32")
            scores = T.alloc_ub((half_m, block_n), "float32")
            normalizer = T.alloc_ub((half_m,), "float32")
            maximum = T.alloc_ub((half_m,), "float32")
            previous = T.alloc_ub((half_m,), "float32")
            block_sum = T.alloc_ub((half_m,), "float32")
            p_half = T.alloc_ub((half_m, block_n), dtype)
            partial = T.alloc_ub((half_m, 512), "float32")
            column_indices = T.alloc_ub((block_n,), "float32")
            prefix_mask = T.alloc_ub((32,), "uint8")
            select_scratch = T.alloc_ub((block_n * 4,), "uint8")
            mask_columns = T.alloc_ub((half_m, block_n), "float32")
            block_mask = T.alloc_ub((half_m, block_n // 8), "uint8")
            block_select_scratch = T.alloc_ub((half_m * block_n * 4,), "uint8")
            T.annotate_address(
                {
                    q_l1: l1["q_l1"],
                    qa_l1: l1["qa_l1"],
                    c_l1: l1["c_l1"],
                    e_l1: l1["e_l1"],
                    p_l1: l1["p_l1"],
                    score_l0c: l0c["score_l0c"],
                    partial_l0c: l0c["partial_l0c"],
                    z: ub["z"],
                    scores: ub["scores"],
                    normalizer: ub["normalizer"],
                    maximum: ub["maximum"],
                    previous: ub["previous"],
                    block_sum: ub["block_sum"],
                    p_half: ub["p_half"],
                    partial: ub["partial"],
                    column_indices: ub["column_indices"],
                    prefix_mask: ub["prefix_mask"],
                    select_scratch: ub["select_scratch"],
                    mask_columns: ub["mask_columns"],
                    block_mask: ub["block_mask"],
                    block_select_scratch: ub["block_select_scratch"],
                }
            )

            if has_ql_residual:
                T.annotate_address({q_lo_l1: q_lo_offset})

            # Same-group, single-buffer four-flag protocol from manual FA.
            with T.Scope("C"):
                # Reset within the Cube scope on every kernel launch/replay.
                c_cached_bid = -1
                c_prefetched_task = -1
                for c_wave in T.serial(waves):
                    c_task = c_wave * blocks + cid
                    if c_task < total_tasks:
                        c_bid = c_task // row_tiles
                        c_row_start = (c_task % row_tiles) * block_m
                        c_live_rows = Metadata[c_bid, 0] * heads
                        if c_row_start < c_live_rows:
                            c_last_row = c_row_start + block_m - 1
                            if c_last_row >= c_live_rows:
                                c_last_row = c_live_rows - 1
                            c_kvlen = Metadata[c_bid, 1]
                            if c_kvlen > cache_capacity:
                                c_kvlen = cache_capacity
                            c_max_visible = Metadata[c_bid, 2] + c_last_row // heads + 1
                            if c_max_visible > c_kvlen:
                                c_max_visible = c_kvlen
                            if iterations == 1:
                                if c_prefetched_task != c_task:
                                    if head_remainder != 0 and c_row_start + block_m > rows:
                                        T.copy(QTail[c_bid, :, :], q_l1)
                                        T.copy(QATail[c_bid, :, :], qa_l1)
                                        if has_ql_residual:
                                            T.copy(QLoTail[c_bid, :, :], q_lo_l1)
                                    else:
                                        T.copy(QL[c_bid, c_row_start : c_row_start + block_m, :], q_l1)
                                        T.copy(QA[c_bid, c_row_start : c_row_start + block_m, :], qa_l1)
                                        if has_ql_residual:
                                            T.copy(QLo[c_bid, c_row_start : c_row_start + block_m, :], q_lo_l1)
                                c_prefetched_task = -1
                            else:
                                if head_remainder != 0 and c_row_start + block_m > rows:
                                    T.copy(QTail[c_bid, :, :], q_l1)
                                    T.copy(QATail[c_bid, :, :], qa_l1)
                                    if has_ql_residual:
                                        T.copy(QLoTail[c_bid, :, :], q_lo_l1)
                                else:
                                    T.copy(QL[c_bid, c_row_start : c_row_start + block_m, :], q_l1)
                                    T.copy(QA[c_bid, c_row_start : c_row_start + block_m, :], qa_l1)
                                    if has_ql_residual:
                                        T.copy(QLo[c_bid, c_row_start : c_row_start + block_m, :], q_lo_l1)
                            T.barrier_all()
                            for k in T.serial(iterations):
                                if k * block_n < c_max_visible:
                                    if iterations == 1:
                                        if c_cached_bid != c_bid:
                                            # The block that ends past the valid
                                            # cache length reads the padded tile
                                            # instead, so no row beyond that
                                            # length reaches PV. Later blocks
                                            # never run: the guard above needs
                                            # k * block_n < c_max_visible, and
                                            # c_max_visible is at most c_kvlen.
                                            # That also covers the last block of
                                            # a capacity that is not a whole
                                            # number of blocks, whose plain read
                                            # would run past the tensor.
                                            if c_kvlen < (k + 1) * block_n:
                                                T.copy(CPad[c_bid, :, :], c_l1)
                                                T.copy(EPad[c_bid, :, :], e_l1)
                                            else:
                                                T.copy(C[c_bid, k * block_n : (k + 1) * block_n, :], c_l1)
                                                T.copy(E[c_bid, k * block_n : (k + 1) * block_n, :], e_l1)
                                        T.barrier_all()
                                        c_cached_bid = c_bid
                                    else:
                                        if c_kvlen < (k + 1) * block_n:
                                            T.copy(CPad[c_bid, :, :], c_l1)
                                            T.copy(EPad[c_bid, :, :], e_l1)
                                        else:
                                            T.copy(C[c_bid, k * block_n : (k + 1) * block_n, :], c_l1)
                                            T.copy(E[c_bid, k * block_n : (k + 1) * block_n, :], e_l1)
                                        T.barrier_all()
                                    T.gemm_v0(q_l1, c_l1, score_l0c, transpose_B=True, init=True, kL0Size=128)
                                    T.barrier_all()
                                    if has_ql_residual:
                                        T.gemm_v0(q_lo_l1, c_l1, score_l0c, transpose_B=True, init=False, kL0Size=128)
                                        T.barrier_all()
                                    T.gemm_v0(qa_l1, e_l1, score_l0c, transpose_B=True, init=False, kL0Size=64)
                                    T.barrier_all()
                                    T.copy(score_l0c, score_workspace[cid, :, :])
                                    T.barrier_all()
                                    T.set_cross_flag("FIX", 0)

                                    if iterations == 1:
                                        # Current Q/QA/Lo are dead; PV only consumes P and C.
                                        c_next_task = c_task + blocks
                                        if c_next_task < total_tasks:
                                            c_next_bid = c_next_task // row_tiles
                                            c_next_row = (c_next_task % row_tiles) * block_m
                                            if c_next_bid == c_bid:
                                                c_next_live_rows = c_live_rows
                                            else:
                                                c_next_live_rows = Metadata[c_next_bid, 0] * heads
                                            if c_next_row < c_next_live_rows:
                                                if head_remainder != 0 and c_next_row + block_m > rows:
                                                    T.copy(QTail[c_next_bid, :, :], q_l1)
                                                    T.copy(QATail[c_next_bid, :, :], qa_l1)
                                                    if has_ql_residual:
                                                        T.copy(QLoTail[c_next_bid, :, :], q_lo_l1)
                                                else:
                                                    T.copy(QL[c_next_bid, c_next_row : c_next_row + block_m, :], q_l1)
                                                    T.copy(QA[c_next_bid, c_next_row : c_next_row + block_m, :], qa_l1)
                                                    if has_ql_residual:
                                                        T.copy(QLo[c_next_bid, c_next_row : c_next_row + block_m, :], q_lo_l1)
                                                c_prefetched_task = c_next_task

                                    T.wait_cross_flag(1)
                                    T.barrier_all()
                                    if use_p_residual:
                                        T.copy(probability_workspace[cid, :, 0:block_n], p_l1)
                                    else:
                                        T.copy(probability_workspace[cid, :, :], p_l1)
                                    T.barrier_all()
                                    # C stays resident from QK through PV; no second GM load.
                                    T.gemm_v0(p_l1, c_l1, partial_l0c, init=True, kL0Size=pv_l0_k)
                                    T.barrier_all()
                                    if use_p_residual:
                                        T.copy(probability_workspace[cid, :, block_n : 2 * block_n], p_l1)
                                        T.barrier_all()
                                        T.gemm_v0(p_l1, c_l1, partial_l0c, init=False, kL0Size=pv_l0_k)
                                        T.barrier_all()
                                    T.copy(partial_l0c, partial_workspace[cid, :, :])
                                    T.barrier_all()
                                    T.set_cross_flag("FIX", 2)
                                    T.wait_cross_flag(3)
                                    T.barrier_all()

            with T.Scope("V"):
                T.tile.createvecindex(column_indices, 0.0)
                T.barrier_all()
                if heads % block_m == 0:
                    T.tile.broadcast(mask_columns, column_indices, axis=0)
                    T.barrier_all()
                for v_wave in T.serial(waves):
                    v_task = v_wave * blocks + cid
                    if v_task < total_tasks:
                        v_bid = v_task // row_tiles
                        v_row_start = (v_task % row_tiles) * block_m
                        v_live_rows = Metadata[v_bid, 0] * heads
                        v_start = Metadata[v_bid, 2]
                        v_kvlen = Metadata[v_bid, 1]
                        valid_rows = 0
                        if rows > v_row_start + row0:
                            valid_rows = rows - v_row_start - row0
                            if valid_rows > half_m:
                                valid_rows = half_m
                        T.tile.fill(z, 0.0)
                        if not single_block_uniform:
                            for i in T.Parallel(half_m):
                                normalizer[i] = T.if_then_else(v_row_start + row0 + i < v_live_rows, 0.0, 1.0)
                                maximum[i] = T.if_then_else(v_row_start + row0 + i < v_live_rows, -T.infinity("float32"), 0.0)
                        T.barrier_all()
                        if v_row_start < v_live_rows:
                            v_last_row = v_row_start + block_m - 1
                            if v_last_row >= v_live_rows:
                                v_last_row = v_live_rows - 1
                            v_max_visible = v_start + v_last_row // heads + 1
                            if v_max_visible > v_kvlen:
                                v_max_visible = v_kvlen
                            for _k in T.serial(iterations):
                                if _k * block_n < v_max_visible:
                                    if not single_block_uniform:
                                        T.copy(maximum, previous)
                                        T.barrier_all()
                                    T.wait_cross_flag(0)
                                    T.copy(score_workspace[cid, row0 : row0 + half_m, :], scores)
                                    T.barrier_all()
                                    T.tile.mul(scores, scores, scale)
                                    T.barrier_all()
                                    if heads % block_m == 0:
                                        # A head-aligned tile belongs to exactly one query.
                                        mask_limit = v_start + v_row_start // heads + 1
                                        if mask_limit > v_kvlen:
                                            mask_limit = v_kvlen
                                        mask_remaining = mask_limit - _k * block_n
                                        if mask_remaining <= 0:
                                            T.tile.fill(scores, -T.infinity("float32"))
                                            T.barrier_all()
                                        elif mask_remaining < block_n:
                                            T.tile.compare(block_mask, mask_columns, T.cast(mask_remaining, "float32"), "LT")
                                            T.barrier_all()
                                            T.tile.select(
                                                scores,
                                                block_mask,
                                                scores,
                                                -T.infinity("float32"),
                                                "VSEL_TENSOR_SCALAR_MODE",
                                                tmp=block_select_scratch,
                                            )
                                            T.barrier_all()
                                    else:
                                        for mask_row in T.serial(half_m):
                                            if v_row_start + row0 + mask_row < v_live_rows:
                                                mask_limit = v_start + (v_row_start + row0 + mask_row) // heads + 1
                                                if mask_limit > v_kvlen:
                                                    mask_limit = v_kvlen
                                                mask_remaining = mask_limit - _k * block_n
                                                if mask_remaining <= 0:
                                                    T.tile.fill(scores[mask_row, :], -T.infinity("float32"))
                                                    T.barrier_all()
                                                elif mask_remaining < block_n:
                                                    T.tile.compare(prefix_mask, column_indices, T.cast(mask_remaining, "float32"), "LT")
                                                    T.barrier_all()
                                                    T.tile.select(
                                                        scores[mask_row, :],
                                                        prefix_mask,
                                                        scores[mask_row, :],
                                                        -T.infinity("float32"),
                                                        "VSEL_TENSOR_SCALAR_MODE",
                                                        tmp=select_scratch,
                                                    )
                                                    T.barrier_all()
                                            else:
                                                T.tile.fill(scores[mask_row, :], 0.0)
                                                T.barrier_all()
                                    T.barrier_all()
                                    T.reduce_max(scores, maximum, dim=-1)
                                    T.barrier_all()
                                    if not single_block_uniform:
                                        T.tile.max(maximum, maximum, previous)
                                        T.barrier_all()
                                        T.tile.sub(previous, previous, maximum)
                                        T.barrier_all()
                                        T.tile.exp(previous, previous)
                                        T.barrier_all()
                                    for row in T.serial(half_m):
                                        T.tile.sub(scores[row, :], scores[row, :], maximum[row])
                                        T.barrier_all()
                                    T.tile.exp(scores, scores)
                                    T.barrier_all()
                                    # Invalid query rows must contribute no mass to l or Cube PV.
                                    if v_row_start + row0 + half_m > v_live_rows:
                                        for mask_row in T.serial(half_m):
                                            if v_row_start + row0 + mask_row >= v_live_rows:
                                                T.tile.fill(scores[mask_row, :], 0.0)
                                                T.barrier_all()
                                    T.barrier_all()
                                    if single_block_uniform:
                                        # First and only block: l0=0 and z0=0, so no online rescale is needed.
                                        T.reduce_sum(scores, normalizer, dim=-1)
                                        T.barrier_all()
                                    else:
                                        T.reduce_sum(scores, block_sum, dim=-1)
                                        T.barrier_all()
                                        T.tile.mul(normalizer, normalizer, previous)
                                        T.barrier_all()
                                        T.tile.add(normalizer, normalizer, block_sum)
                                        T.barrier_all()
                                        for row in T.serial(half_m):
                                            T.tile.mul(z[row, :], z[row, :], previous[row])
                                            T.barrier_all()

                                    # Explicitly quantized P uses dtype; l retains FP32 p sum.
                                    T.copy(scores, p_half)
                                    T.barrier_all()
                                    if use_p_residual:
                                        T.copy(p_half, probability_workspace[cid, row0 : row0 + half_m, 0:block_n])
                                    else:
                                        T.copy(p_half, probability_workspace[cid, row0 : row0 + half_m, :])
                                    T.barrier_all()
                                    if use_p_residual:
                                        # Independent FP32 storage; never alias scores, z, or partial.
                                        prob_round_ub = T.alloc_ub((half_m, block_n), "float32")
                                        T.annotate_address({prob_round_ub: prob_round_offset})
                                        T.copy(p_half, prob_round_ub)
                                        T.barrier_all()
                                        # FP32 block_sum/l already used the ORIGINAL P above.
                                        T.tile.sub(scores, scores, prob_round_ub)
                                        T.barrier_all()
                                        T.copy(scores, p_half)
                                        T.barrier_all()
                                        T.copy(p_half, probability_workspace[cid, row0 : row0 + half_m, block_n : 2 * block_n])
                                        T.barrier_all()
                                    T.set_cross_flag("MTE3", 1)
                                    T.wait_cross_flag(2)
                                    T.barrier_all()
                                    T.copy(partial_workspace[cid, row0 : row0 + half_m, :], partial)
                                    T.barrier_all()
                                    T.tile.add(z, z, partial)
                                    T.barrier_all()
                                    T.set_cross_flag("V", 3)
                                    T.barrier_all()

                            for row in T.serial(half_m):
                                T.tile.div(z[row, :], z[row, :], normalizer[row])
                                T.barrier_all()
                        if valid_rows > 0:
                            T.copy(z[0:valid_rows, :], Z[v_bid, v_row_start + row0 : v_row_start + row0 + valid_rows, :])
                            T.barrier_all()

    if pipeline_domain:
        # ------------------------------------------------------------------
        # A9: cross-wave Cube/Vector software pipeline.
        #
        # Cross-core semaphores. IDs 0-3 keep their baseline meaning; 4 and 5 are the
        # two added "consumed" directions that let a producer run one wave ahead.
        # Naming follows examples/mha_sink_fwd_bhsd/mha_sink_fwd_bhsd.py.
        SEM_SCORE_C2V = 0  # score_workspace slot ready:    Cube   -> Vector
        SEM_PROB_V2C = 1  # probability_workspace ready:   Vector -> Cube
        SEM_PART_C2V = 2  # partial_workspace ready:       Cube   -> Vector
        SEM_PART_V2C = 3  # partial_workspace consumed:    Vector -> Cube
        SEM_SCORE_V2C = 4  # score_workspace consumed:      Vector -> Cube
        SEM_PROB_C2V = 5  # probability_workspace consumed: Cube  -> Vector

        @T.prim_func
        def main_pipelined(
            QL: T.Tensor((batch, rows, 512), dtype),
            QA: T.Tensor((batch, rows, 64), dtype),
            C: T.Tensor((batch, cache_capacity, 512), dtype),
            E: T.Tensor((batch, cache_capacity, 64), dtype),
            Metadata: T.Tensor((batch, 8), "int32"),
            QTail: T.Tensor((batch, head_tail_extent, 512), dtype),
            QATail: T.Tensor((batch, head_tail_extent, 64), dtype),
            CPad: T.Tensor((batch, block_n, 512), dtype),
            EPad: T.Tensor((batch, block_n, 64), dtype),
            QLo: T.Tensor((batch, rows, 512), dtype),
            QLoTail: T.Tensor((batch, head_tail_extent, 512), dtype),
            Z: T.Tensor((batch, rows, 512), "float32"),
            score_workspace: T.Tensor((blocks, 2, block_m, block_n), "float32"),
            probability_workspace: T.Tensor((blocks, 2, block_m, probability_columns), dtype),
            partial_workspace: T.Tensor((blocks, 2, block_m, 512), "float32"),
        ):
            with T.Kernel(blocks, is_npu=True) as (cid, vid):
                row0 = vid * half_m
                c_live_rows = T.alloc_var("int32", init=0)
                c_last_row = T.alloc_var("int32", init=0)
                c_max_visible = T.alloc_var("int32", init=0)
                c_kvlen = T.alloc_var("int32", init=0)
                c_cached_bid = T.alloc_var("int32")
                # A10: one-step carry. The PV stage reads no metadata of its own.
                c_prev_active = T.alloc_var("int32")
                c_qk_active = T.alloc_var("int32", init=0)
                c_slot = T.alloc_var("int32", init=0)
                c_task = T.alloc_var("int32", init=0)
                c_bid = T.alloc_var("int32", init=0)
                c_row_start = T.alloc_var("int32", init=0)
                p_slot = T.alloc_var("int32", init=0)
                v_live_rows = T.alloc_var("int32", init=0)
                v_last_row = T.alloc_var("int32", init=0)
                v_max_visible = T.alloc_var("int32", init=0)
                v_start = T.alloc_var("int32", init=0)
                v_kvlen = T.alloc_var("int32", init=0)
                mask_limit = T.alloc_var("int32", init=0)
                mask_remaining = T.alloc_var("int32", init=0)
                s_slot = T.alloc_var("int32", init=0)
                a_task = T.alloc_var("int32", init=0)
                a_slot = T.alloc_var("int32", init=0)
                a_bid = T.alloc_var("int32", init=0)
                a_row_start = T.alloc_var("int32", init=0)
                a_live_rows = T.alloc_var("int32", init=0)
                a_valid_rows = T.alloc_var("int32", init=0)
                q_l1 = T.alloc_L1((block_m, 512), dtype)
                q_lo_l1 = allocate_query_residual(q_l1)
                qa_l1 = T.alloc_L1((block_m, 64), dtype)
                c_l1 = T.alloc_L1((block_n, 512), dtype)
                e_l1 = T.alloc_L1((block_n, 64), dtype)
                p_l1 = T.alloc_L1((block_m, block_n), dtype)
                score_l0c = T.alloc_L0C((block_m, block_n), "float32")
                partial_l0c = T.alloc_L0C((block_m, 512), "float32")
                z = T.alloc_ub((half_m, 512), "float32")
                scores = T.alloc_ub((half_m, block_n), "float32")
                normalizer = T.alloc_ub((half_m,), "float32")
                maximum = T.alloc_ub((half_m,), "float32")
                previous = T.alloc_ub((half_m,), "float32")
                block_sum = T.alloc_ub((half_m,), "float32")
                p_half = T.alloc_ub((half_m, block_n), dtype)
                partial = T.alloc_ub((half_m, 512), "float32")
                column_indices = T.alloc_ub((block_n,), "float32")
                prefix_mask = T.alloc_ub((32,), "uint8")
                select_scratch = T.alloc_ub((block_n * 4,), "uint8")
                mask_columns = T.alloc_ub((half_m, block_n), "float32")
                block_mask = T.alloc_ub((half_m, block_n // 8), "uint8")
                block_select_scratch = T.alloc_ub((half_m * block_n * 4,), "uint8")
                # Deferred per-task normalizer: the accumulate stage of wave w-1 runs
                # after the softmax of wave w has already overwritten `normalizer`, so
                # the two waves in flight need separate storage. These are two plain 1-D
                # buffers used exactly like the baseline's `normalizer`; a single 2-D
                # buffer indexed as normalizer_slot[slot, row] does NOT lower correctly
                # as a tile.div scalar operand (measured: baseline-exact with a 1-D
                # operand, 1.9e-1 normalized error with the 2-D one).
                normalizer_slot0 = T.alloc_ub((half_m,), "float32")
                normalizer_slot1 = T.alloc_ub((half_m,), "float32")
                T.annotate_address(
                    {
                        q_l1: l1["q_l1"],
                        qa_l1: l1["qa_l1"],
                        c_l1: l1["c_l1"],
                        e_l1: l1["e_l1"],
                        p_l1: l1["p_l1"],
                        score_l0c: l0c["score_l0c"],
                        partial_l0c: l0c["partial_l0c"],
                        z: ub["z"],
                        scores: ub["scores"],
                        normalizer: ub["normalizer"],
                        maximum: ub["maximum"],
                        previous: ub["previous"],
                        block_sum: ub["block_sum"],
                        p_half: ub["p_half"],
                        partial: ub["partial"],
                        column_indices: ub["column_indices"],
                        prefix_mask: ub["prefix_mask"],
                        select_scratch: ub["select_scratch"],
                        mask_columns: ub["mask_columns"],
                        block_mask: ub["block_mask"],
                        block_select_scratch: ub["block_select_scratch"],
                        normalizer_slot0: ub["normalizer_slot0"],
                        normalizer_slot1: ub["normalizer_slot1"],
                    }
                )

                if has_ql_residual:
                    T.annotate_address({q_lo_l1: q_lo_offset})

                with T.Scope("C"):
                    # Reset within the Cube scope on every kernel launch/replay.
                    c_cached_bid = -1
                    c_prev_active = 0
                    # Primer: Cube is the consumer of probability_workspace, so it
                    # pre-releases one slot before the producer's first write.
                    T.set_cross_flag("MTE3", SEM_PROB_C2V)
                    for c_step in T.serial(waves + 1):
                        c_qk_active = 0
                        # ---- stage 1: QK for wave c_step ----
                        if c_step < waves:
                            c_slot = c_step % 2
                            c_task = c_step * blocks + cid
                            if c_task < total_tasks:
                                c_bid = c_task // row_tiles
                                c_row_start = (c_task % row_tiles) * block_m
                                c_live_rows = Metadata[c_bid, 0] * heads
                                if c_row_start < c_live_rows:
                                    c_last_row = c_row_start + block_m - 1
                                    if c_last_row >= c_live_rows:
                                        c_last_row = c_live_rows - 1
                                    c_kvlen = Metadata[c_bid, 1]
                                    if c_kvlen > cache_capacity:
                                        c_kvlen = cache_capacity
                                    c_max_visible = Metadata[c_bid, 2] + c_last_row // heads + 1
                                    if c_max_visible > c_kvlen:
                                        c_max_visible = c_kvlen
                                    if head_remainder != 0 and c_row_start + block_m > rows:
                                        T.copy(QTail[c_bid, :, :], q_l1)
                                        T.copy(QATail[c_bid, :, :], qa_l1)
                                        if has_ql_residual:
                                            T.copy(QLoTail[c_bid, :, :], q_lo_l1)
                                    else:
                                        T.copy(QL[c_bid, c_row_start : c_row_start + block_m, :], q_l1)
                                        T.copy(QA[c_bid, c_row_start : c_row_start + block_m, :], qa_l1)
                                        if has_ql_residual:
                                            T.copy(QLo[c_bid, c_row_start : c_row_start + block_m, :], q_lo_l1)
                                    T.barrier_all()
                                    if c_max_visible > 0:
                                        if c_cached_bid != c_bid:
                                            # One block here, so the padded
                                            # tile applies whenever the valid
                                            # cache length is short of it. One
                                            # compare, and only when the cache
                                            # tag changes, which is why this
                                            # costs the pipeline nothing.
                                            if c_kvlen < block_n:
                                                T.copy(CPad[c_bid, :, :], c_l1)
                                                T.copy(EPad[c_bid, :, :], e_l1)
                                            else:
                                                T.copy(C[c_bid, 0:block_n, :], c_l1)
                                                T.copy(E[c_bid, 0:block_n, :], e_l1)
                                        T.barrier_all()
                                        c_cached_bid = c_bid
                                        T.gemm_v0(q_l1, c_l1, score_l0c, transpose_B=True, init=True, kL0Size=128)
                                        T.barrier_all()
                                        if has_ql_residual:
                                            T.gemm_v0(q_lo_l1, c_l1, score_l0c, transpose_B=True, init=False, kL0Size=128)
                                            T.barrier_all()
                                        T.gemm_v0(qa_l1, e_l1, score_l0c, transpose_B=True, init=False, kL0Size=64)
                                        T.barrier_all()
                                        # Wait for the consumer to release this slot before overwriting it.
                                        T.wait_cross_flag(SEM_SCORE_V2C)
                                        T.copy(score_l0c, score_workspace[cid, c_slot, :, :])
                                        T.barrier_all()
                                        T.set_cross_flag("FIX", SEM_SCORE_C2V)
                                        c_qk_active = 1

                        # ---- stage 2: PV for wave c_step - 1 ----
                        # Addressing here uses p_slot only, so the metadata served purely
                        # as an on/off test. Carrying one flag from the QK stage removes a
                        # whole recompute per wave: three Metadata loads, an integer divide
                        # and a modulo, all on the scalar unit. Measured on the baseline
                        # kernel, that unit is already ~75% setup rather than arithmetic.
                        # c_prev_active is 0 before the loop, so it already implies c_step > 0.
                        if c_prev_active != 0:
                            p_slot = (c_step - 1) % 2
                            T.wait_cross_flag(SEM_PROB_V2C)
                            T.barrier_all()
                            if use_p_residual:
                                T.copy(probability_workspace[cid, p_slot, :, 0:block_n], p_l1)
                            else:
                                T.copy(probability_workspace[cid, p_slot, :, :], p_l1)
                            T.barrier_all()
                            # C stays resident from QK through PV; no second GM load.
                            T.gemm_v0(p_l1, c_l1, partial_l0c, init=True, kL0Size=pv_l0_k)
                            T.barrier_all()
                            if use_p_residual:
                                T.copy(probability_workspace[cid, p_slot, :, block_n : 2 * block_n], p_l1)
                                T.barrier_all()
                                T.gemm_v0(p_l1, c_l1, partial_l0c, init=False, kL0Size=pv_l0_k)
                                T.barrier_all()
                            T.set_cross_flag("MTE3", SEM_PROB_C2V)
                            T.wait_cross_flag(SEM_PART_V2C)
                            T.copy(partial_l0c, partial_workspace[cid, p_slot, :, :])
                            T.barrier_all()
                            T.set_cross_flag("FIX", SEM_PART_C2V)
                        c_prev_active = c_qk_active

                    # Drain the last consumer release of each primed semaphore. Every
                    # primer adds one credit that no in-loop wait claims, so without
                    # this the flag would still be set when the launch ends.
                    T.wait_cross_flag(SEM_SCORE_V2C)
                    T.wait_cross_flag(SEM_PART_V2C)

                with T.Scope("V"):
                    T.tile.createvecindex(column_indices, 0.0)
                    T.barrier_all()
                    T.tile.broadcast(mask_columns, column_indices, axis=0)
                    T.barrier_all()
                    # Primers: Vector consumes score_workspace and partial_workspace.
                    T.set_cross_flag("V", SEM_SCORE_V2C)
                    T.set_cross_flag("V", SEM_PART_V2C)
                    for v_step in T.serial(waves + 1):
                        # ---- stage 1: softmax for wave v_step ----
                        if v_step < waves:
                            s_slot = v_step % 2
                            v_task = v_step * blocks + cid
                            if v_task < total_tasks:
                                v_bid = v_task // row_tiles
                                v_row_start = (v_task % row_tiles) * block_m
                                v_live_rows = Metadata[v_bid, 0] * heads
                                v_start = Metadata[v_bid, 2]
                                v_kvlen = Metadata[v_bid, 1]
                                if v_row_start < v_live_rows:
                                    v_last_row = v_row_start + block_m - 1
                                    if v_last_row >= v_live_rows:
                                        v_last_row = v_live_rows - 1
                                    v_max_visible = v_start + v_last_row // heads + 1
                                    if v_max_visible > v_kvlen:
                                        v_max_visible = v_kvlen
                                    if v_max_visible > 0:
                                        T.wait_cross_flag(SEM_SCORE_C2V)
                                        T.copy(score_workspace[cid, s_slot, row0 : row0 + half_m, :], scores)
                                        T.barrier_all()
                                        # Slot is free as soon as it has been copied into UB.
                                        T.set_cross_flag("V", SEM_SCORE_V2C)
                                        T.tile.mul(scores, scores, scale)
                                        T.barrier_all()
                                        # A head-aligned tile belongs to exactly one query.
                                        mask_limit = v_start + v_row_start // heads + 1
                                        if mask_limit > v_kvlen:
                                            mask_limit = v_kvlen
                                        mask_remaining = mask_limit
                                        if mask_remaining <= 0:
                                            T.tile.fill(scores, -T.infinity("float32"))
                                            T.barrier_all()
                                        elif mask_remaining < block_n:
                                            T.tile.compare(block_mask, mask_columns, T.cast(mask_remaining, "float32"), "LT")
                                            T.barrier_all()
                                            T.tile.select(
                                                scores,
                                                block_mask,
                                                scores,
                                                -T.infinity("float32"),
                                                "VSEL_TENSOR_SCALAR_MODE",
                                                tmp=block_select_scratch,
                                            )
                                            T.barrier_all()
                                        T.barrier_all()
                                        T.reduce_max(scores, maximum, dim=-1)
                                        T.barrier_all()
                                        for row in T.serial(half_m):
                                            T.tile.sub(scores[row, :], scores[row, :], maximum[row])
                                            T.barrier_all()
                                        T.tile.exp(scores, scores)
                                        T.barrier_all()
                                        # Invalid query rows must contribute no mass to l or Cube PV.
                                        if v_row_start + row0 + half_m > v_live_rows:
                                            for mask_row in T.serial(half_m):
                                                if v_row_start + row0 + mask_row >= v_live_rows:
                                                    T.tile.fill(scores[mask_row, :], 0.0)
                                                    T.barrier_all()
                                        T.barrier_all()
                                        # First and only block: l0=0 and z0=0, so no online rescale is needed.
                                        if s_slot == 0:
                                            T.reduce_sum(scores, normalizer_slot0, dim=-1)
                                        else:
                                            T.reduce_sum(scores, normalizer_slot1, dim=-1)
                                        T.barrier_all()
                                        # Explicitly quantized P uses dtype; l retains FP32 p sum.
                                        T.copy(scores, p_half)
                                        T.barrier_all()
                                        T.wait_cross_flag(SEM_PROB_C2V)
                                        if use_p_residual:
                                            T.copy(p_half, probability_workspace[cid, s_slot, row0 : row0 + half_m, 0:block_n])
                                        else:
                                            T.copy(p_half, probability_workspace[cid, s_slot, row0 : row0 + half_m, :])
                                        T.barrier_all()
                                        if use_p_residual:
                                            # Independent FP32 storage; never alias scores, z, or partial.
                                            prob_round_ub = T.alloc_ub((half_m, block_n), "float32")
                                            T.annotate_address({prob_round_ub: prob_round_offset})
                                            T.copy(p_half, prob_round_ub)
                                            T.barrier_all()
                                            # FP32 block_sum/l already used the ORIGINAL P above.
                                            T.tile.sub(scores, scores, prob_round_ub)
                                            T.barrier_all()
                                            T.copy(scores, p_half)
                                            T.barrier_all()
                                            T.copy(p_half, probability_workspace[cid, s_slot, row0 : row0 + half_m, block_n : 2 * block_n])
                                            T.barrier_all()
                                        T.set_cross_flag("MTE3", SEM_PROB_V2C)

                        # ---- stage 2: accumulate and store for wave v_step - 1 ----
                        if v_step > 0:
                            a_slot = (v_step - 1) % 2
                            a_task = (v_step - 1) * blocks + cid
                            if a_task < total_tasks:
                                a_bid = a_task // row_tiles
                                a_row_start = (a_task % row_tiles) * block_m
                                a_live_rows = Metadata[a_bid, 0] * heads
                                v_start = Metadata[a_bid, 2]
                                v_kvlen = Metadata[a_bid, 1]
                                a_valid_rows = 0
                                if rows > a_row_start + row0:
                                    a_valid_rows = rows - a_row_start - row0
                                    if a_valid_rows > half_m:
                                        a_valid_rows = half_m
                                if a_row_start < a_live_rows:
                                    v_last_row = a_row_start + block_m - 1
                                    if v_last_row >= a_live_rows:
                                        v_last_row = a_live_rows - 1
                                    v_max_visible = v_start + v_last_row // heads + 1
                                    if v_max_visible > v_kvlen:
                                        v_max_visible = v_kvlen
                                    if v_max_visible > 0:
                                        T.wait_cross_flag(SEM_PART_C2V)
                                        T.copy(partial_workspace[cid, a_slot, row0 : row0 + half_m, :], partial)
                                        T.barrier_all()
                                        T.set_cross_flag("V", SEM_PART_V2C)
                                        # z0 = 0, so the online add degenerates to a copy.
                                        if a_slot == 0:
                                            for row in T.serial(half_m):
                                                T.tile.div(partial[row, :], partial[row, :], normalizer_slot0[row])
                                                T.barrier_all()
                                        else:
                                            for row in T.serial(half_m):
                                                T.tile.div(partial[row, :], partial[row, :], normalizer_slot1[row])
                                                T.barrier_all()
                                        if a_valid_rows > 0:
                                            T.copy(
                                                partial[0:a_valid_rows, :],
                                                Z[a_bid, a_row_start + row0 : a_row_start + row0 + a_valid_rows, :],
                                            )
                                            T.barrier_all()
                                    else:
                                        T.tile.fill(z, 0.0)
                                        T.barrier_all()
                                        if a_valid_rows > 0:
                                            T.copy(
                                                z[0:a_valid_rows, :], Z[a_bid, a_row_start + row0 : a_row_start + row0 + a_valid_rows, :]
                                            )
                                            T.barrier_all()
                                else:
                                    T.tile.fill(z, 0.0)
                                    T.barrier_all()
                                    if a_valid_rows > 0:
                                        T.copy(z[0:a_valid_rows, :], Z[a_bid, a_row_start + row0 : a_row_start + row0 + a_valid_rows, :])
                                        T.barrier_all()

                    # Drain the Cube-side primer, matching the Cube scope's drain.
                    T.wait_cross_flag(SEM_PROB_C2V)

    return tilelang.compile(
        main_pipelined if pipeline_domain else main,
        out_idx=[11],
        workspace_idx=[12, 13, 14],
        target=target,
        pass_configs=EXPERT_PASSES,
    )


@lru_cache(maxsize=128)
def build_tail_pair(*, batch, extent, tile, dtype="float16", target="pto"):
    """Prepare only the last physical row tile of a 512/64-width tensor pair.

    Used for the QL/QA head tail. Every output row is written, including
    explicit zero rows beyond the original physical tensor extent. The cache
    pair has its own preparation, `build_cache_pad`, because the row it has to
    pad from is a runtime value rather than a property of the shape.
    """
    if target not in ("pto", "ascendc") or dtype not in ("float16", "bfloat16"):
        raise ValueError("unsupported target or dtype")
    if any(type(value) is not int or value < 1 for value in (batch, extent, tile)):
        raise ValueError("batch, extent and tile must be positive integers")
    if tile not in (16, 32, 64, 128) or extent % tile == 0:
        raise ValueError("tail preparation requires a supported tile and a nonzero remainder")
    validate_tail_spans(batch, extent, tile)
    half = tile // 2
    remainder = extent % tile
    last_start = extent - remainder

    @T.prim_func
    def main(
        A: T.Tensor((batch, extent, 512), dtype),
        Aux: T.Tensor((batch, extent, 64), dtype),
        APadded: T.Tensor((batch, tile, 512), dtype),
        AuxPadded: T.Tensor((batch, tile, 64), dtype),
    ):
        with T.Kernel(batch, is_npu=True) as (bid, vid):
            row0 = vid * half
            valid = T.alloc_var("int32", init=0)
            if remainder > row0:
                valid = remainder - row0
                if valid > half:
                    valid = half
            a = T.alloc_ub((half, 512), dtype)
            aux = T.alloc_ub((half, 64), dtype)
            T.annotate_address({a: 0, aux: half * 512 * 2})
            with T.Scope("V"):
                T.tile.fill(a, 0.0)
                T.tile.fill(aux, 0.0)
                T.barrier_all()
                if valid > 0:
                    T.copy(A[bid, last_start + row0 : last_start + row0 + valid, :], a[0:valid, :])
                    T.copy(Aux[bid, last_start + row0 : last_start + row0 + valid, :], aux[0:valid, :])
                    T.barrier_all()
                T.copy(a, APadded[bid, row0 : row0 + half, :])
                T.copy(aux, AuxPadded[bid, row0 : row0 + half, :])
                T.barrier_all()

    return tilelang.compile(main, out_idx=[2, 3], target=target, pass_configs=EXPERT_PASSES)


@lru_cache(maxsize=128)
def build_cache_pad(*, batch, capacity, tile, dtype="float16", target="pto"):
    """Prepare the one cache tile that straddles the valid cache length.

    Rows below that length carry the cache unchanged; rows at or beyond it are
    written as explicit zeros. The attention kernel substitutes this tile for
    the block that ends past the length, so no cache row the caller never
    filled reaches the PV accumulation.

    Zeroing is what makes the result independent of those rows, rather than
    merely scaled by nothing. Their probability is already exactly zero, the
    row mask having sent the column to minus infinity before the softmax, but a
    zero times a value that is not finite is a NaN, and the Cube accumulates
    that NaN into the output of a query that is entirely valid. A cache buffer
    is the one input where this is not a hypothetical: the rows past the valid
    length are whatever the allocator last left there.

    One tile per batch is enough. Blocks that begin at or after the length do
    not run at all, because the Cube loop advances only while the block start
    is below the visible extent and that extent never exceeds the length. The
    substituted tile also covers the last block of a cache whose capacity is
    not a whole number of blocks: the length never exceeds the capacity, so the
    rows zeroed here always include the rows past the physical extent, which a
    plain block read would have walked into.
    """
    if target not in ("pto", "ascendc") or dtype not in ("float16", "bfloat16"):
        raise ValueError("unsupported target or dtype")
    if any(type(value) is not int or value < 1 for value in (batch, capacity, tile)):
        raise ValueError("batch, capacity and tile must be positive integers")
    if tile not in (16, 32, 64, 128):
        raise ValueError("cache padding requires a supported tile")
    validate_tail_spans(batch, capacity, tile)
    half = tile // 2

    @T.prim_func
    def main(
        C: T.Tensor((batch, capacity, 512), dtype),
        E: T.Tensor((batch, capacity, 64), dtype),
        Metadata: T.Tensor((batch, 8), "int32"),
        CPad: T.Tensor((batch, tile, 512), dtype),
        EPad: T.Tensor((batch, tile, 64), dtype),
    ):
        with T.Kernel(batch, is_npu=True) as (bid, vid):
            row0 = vid * half
            kvlen = T.alloc_var("int32", init=0)
            remainder = T.alloc_var("int32", init=0)
            last_start = T.alloc_var("int32", init=0)
            valid = T.alloc_var("int32", init=0)
            pad_c = T.alloc_ub((half, 512), dtype)
            pad_e = T.alloc_ub((half, 64), dtype)
            T.annotate_address({pad_c: 0, pad_e: half * 512 * 2})
            with T.Scope("V"):
                # The straddling block starts at the last whole multiple of the
                # tile below the valid length, so the length's own remainder is
                # how many of its rows the caller filled. The length is
                # clamped to the capacity first: the entry validates the shape
                # and dtype of the metadata but not its values, and the read
                # below has to stay inside the cache whatever it is handed.
                kvlen = Metadata[bid, 1]
                if kvlen > capacity:
                    kvlen = capacity
                remainder = kvlen % tile
                last_start = kvlen - remainder
                if remainder > row0:
                    valid = remainder - row0
                    if valid > half:
                        valid = half
                T.tile.fill(pad_c, 0.0)
                T.tile.fill(pad_e, 0.0)
                T.barrier_all()
                if valid > 0:
                    T.copy(C[bid, last_start + row0 : last_start + row0 + valid, :], pad_c[0:valid, :])
                    T.copy(E[bid, last_start + row0 : last_start + row0 + valid, :], pad_e[0:valid, :])
                    T.barrier_all()
                T.copy(pad_c, CPad[bid, row0 : row0 + half, :])
                T.copy(pad_e, EPad[bid, row0 : row0 + half, :])
                T.barrier_all()

    return tilelang.compile(main, out_idx=[3, 4], target=target, pass_configs=EXPERT_PASSES)


@lru_cache(maxsize=128)
def build_tail_triple(*, batch, extent, tile, dtype="float16", target="pto"):
    """Prepare one final Hi/Lo/Aux row tile without duplicate Aux transfers.

    Used for residual query/head tails only. Every output row is written,
    including explicit zero rows beyond the original physical tensor extent.
    """
    if target not in ("pto", "ascendc") or dtype not in ("float16", "bfloat16"):
        raise ValueError("unsupported target or dtype")
    if any(type(value) is not int or value < 1 for value in (batch, extent, tile)):
        raise ValueError("batch, extent and tile must be positive integers")
    if tile not in (16, 32, 64, 128) or extent % tile == 0:
        raise ValueError("tail preparation requires a supported tile and a nonzero remainder")
    validate_tail_spans(batch, extent, tile)
    half = tile // 2
    remainder = extent % tile
    last_start = extent - remainder

    @T.prim_func
    def main(
        A: T.Tensor((batch, extent, 512), dtype),
        Lo: T.Tensor((batch, extent, 512), dtype),
        Aux: T.Tensor((batch, extent, 64), dtype),
        APadded: T.Tensor((batch, tile, 512), dtype),
        LoPadded: T.Tensor((batch, tile, 512), dtype),
        AuxPadded: T.Tensor((batch, tile, 64), dtype),
    ):
        with T.Kernel(batch, is_npu=True) as (bid, vid):
            row0 = vid * half
            valid = T.alloc_var("int32", init=0)
            if remainder > row0:
                valid = remainder - row0
                if valid > half:
                    valid = half
            a = T.alloc_ub((half, 512), dtype)
            lo = T.alloc_ub((half, 512), dtype)
            aux = T.alloc_ub((half, 64), dtype)
            T.annotate_address({a: 0, lo: half * 512 * 2, aux: half * 1024 * 2})
            with T.Scope("V"):
                T.tile.fill(a, 0.0)
                T.tile.fill(lo, 0.0)
                T.tile.fill(aux, 0.0)
                T.barrier_all()
                if valid > 0:
                    T.copy(A[bid, last_start + row0 : last_start + row0 + valid, :], a[0:valid, :])
                    T.copy(Lo[bid, last_start + row0 : last_start + row0 + valid, :], lo[0:valid, :])
                    T.copy(Aux[bid, last_start + row0 : last_start + row0 + valid, :], aux[0:valid, :])
                    T.barrier_all()
                T.copy(a, APadded[bid, row0 : row0 + half, :])
                T.copy(lo, LoPadded[bid, row0 : row0 + half, :])
                T.copy(aux, AuxPadded[bid, row0 : row0 + half, :])
                T.barrier_all()

    return tilelang.compile(main, out_idx=[3, 4, 5], target=target, pass_configs=EXPERT_PASSES)


def cube_prefill(
    ql,
    qa,
    cache,
    auxiliary_cache,
    metadata,
    *,
    block_m=32,
    block_n=64,
    target="pto",
    max_blocks=24,
    scale=None,
    ql_residual=None,
    return_kernels=False,
):
    """One persistent Cube attention launch for all query/head rows.

    The only host tensor transformations are contiguous, storage-preserving views.
    CPU owner validates metadata values; this entry checks shape/dtype/device only.
    """
    import torch

    scale = _validated_scale(scale)
    if target not in ("pto", "ascendc"):
        raise ValueError("target must be 'pto' or 'ascendc'")
    inputs = (ql, qa, cache, auxiliary_cache)
    if any(not isinstance(value, torch.Tensor) for value in inputs):
        raise TypeError("QL/QA/C/E must be tensors")
    if ql.ndim != 4 or qa.ndim != 4 or cache.ndim != 3 or auxiliary_cache.ndim != 3:
        raise ValueError("QL/QA must be token-major rank4; C/E must be rank3")
    batch, query_capacity, heads, width = ql.shape
    capacity = cache.shape[1]
    if min(batch, query_capacity, heads, capacity) < 1 or width != 512:
        raise ValueError("C4 requires positive B/Tq/H/Tk and latent width512")
    shapes = (
        (batch, query_capacity, heads, 512),
        (batch, query_capacity, heads, 64),
        (batch, capacity, 512),
        (batch, capacity, 64),
    )
    if ql.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("C4 inputs must be float16 or bfloat16")
    if ql.device.type not in ("npu", "privateuseone"):
        raise ValueError("C4 requires an NPU")
    for name, value, shape in zip(("QL", "QA", "C", "E"), inputs, shapes, strict=True):
        if tuple(value.shape) != shape or value.dtype != ql.dtype or value.device != ql.device or not value.is_contiguous():
            raise ValueError(f"{name} shape/dtype/device/contiguity violates the C4 contract")
    if not isinstance(metadata, torch.Tensor) or tuple(metadata.shape) != (batch, 8):
        raise ValueError("metadata v1 must have shape[B,8]")
    if metadata.dtype != torch.int32 or metadata.device != ql.device or not metadata.is_contiguous():
        raise ValueError("metadata v1 must be contiguous int32 on the input device")
    rows = query_capacity * heads
    if ql_residual is not None:
        if not isinstance(ql_residual, torch.Tensor):
            raise TypeError("ql_residual must be a Tensor or None")
        if (
            tuple(ql_residual.shape) != tuple(ql.shape)
            or ql_residual.dtype != ql.dtype
            or ql_residual.device != ql.device
            or not ql_residual.is_contiguous()
        ):
            raise ValueError("ql_residual must match QL shape/dtype/device and be contiguous")
    has_ql_residual = ql_residual is not None
    dtype = "float16" if ql.dtype == torch.float16 else "bfloat16"
    kernel = build_cube_attention(
        batch=batch,
        heads=heads,
        query_capacity=query_capacity,
        cache_capacity=capacity,
        block_m=block_m,
        block_n=block_n,
        dtype=dtype,
        target=target,
        max_blocks=max_blocks,
        scale=scale,
        has_ql_residual=has_ql_residual,
    )
    kernels = {"attention": kernel}
    q_flat = ql.view(batch, rows, 512)
    qa_flat = qa.view(batch, rows, 64)
    q_low_flat = q_flat if ql_residual is None else ql_residual.view(batch, rows, 512)
    q_tail, q_low_tail, qa_tail = q_flat, q_low_flat, qa_flat
    if rows % block_m:
        if has_ql_residual:
            prepare = build_tail_triple(batch=batch, extent=rows, tile=block_m, dtype=dtype, target=target)
            q_tail, q_low_tail, qa_tail = prepare(q_flat, q_low_flat, qa_flat)
            kernels["query_tail_triple"] = prepare
        else:
            prepare = build_tail_pair(batch=batch, extent=rows, tile=block_m, dtype=dtype, target=target)
            q_tail, qa_tail = prepare(q_flat, qa_flat)
            q_low_tail = q_tail
            kernels["query_tail"] = prepare
    # Unlike the head tail, this one cannot be decided from the shapes: the row
    # it pads from is the valid cache length, which only the metadata knows. It
    # runs on every call and reads one block per batch.
    prepare_cache = build_cache_pad(batch=batch, capacity=capacity, tile=block_n, dtype=dtype, target=target)
    c_pad, e_pad = prepare_cache(cache, auxiliary_cache, metadata)
    kernels["cache_pad"] = prepare_cache
    flat_result = kernel(q_flat, qa_flat, cache, auxiliary_cache, metadata, q_tail, qa_tail, c_pad, e_pad, q_low_flat, q_low_tail)
    result = flat_result.view(batch, query_capacity, heads, 512)
    return (result, kernels) if return_kernels else result


# --- the chained forward ------------------------------------------------------


def gated_mla_prefill(q_content, q_aux, latent_kv, key_aux, w_k, w_v, gate_logits, metadata, *, target="pto", scale=None):
    """Seven-input Gated MLA prefill forward, returning the result before W_O.

    Shapes: q_content [B,Tq,H,128], q_aux [B,Tq,H,64], latent_kv [B,Tk,512],
    key_aux [B,Tk,64], w_k [H,128,512], w_v [H,128,512], gate_logits [B,Tq,H,128],
    metadata int32 [B,8] whose first three columns are the valid query length,
    the valid cache length and query_start. Returns [B,Tq,H,128].

    block_n follows `public_prefill_block_n`, the same host selector the measured
    profile uses; it is not a tuning knob exposed to the caller.
    """
    batch, query_capacity, heads = int(q_content.shape[0]), int(q_content.shape[1]), int(q_content.shape[2])
    cache_capacity = int(latent_kv.shape[1])
    block_n = public_prefill_block_n(batch, query_capacity, heads, cache_capacity, validated_host_scale(scale, DEFAULT_SCALE))
    ql = q_absorb(q_content, w_k, target=target)
    latent = cube_prefill(
        ql,
        q_aux,
        latent_kv,
        key_aux,
        metadata,
        block_m=32,
        block_n=block_n,
        target=target,
        max_blocks=20,
        scale=scale,
    )
    return value_gate(latent.view(batch, query_capacity, heads, 512), w_v, gate_logits, metadata, target=target)


def reference_gated_mla_prefill(q_content, q_aux, latent_kv, key_aux, w_k, w_v, gate_logits, metadata, *, scale=None):
    """PyTorch reference in FP32, used by __main__ and by the test module."""
    scale = validated_host_scale(scale, DEFAULT_SCALE)
    batch, query_capacity, heads, _ = q_content.shape
    out = torch.zeros(batch, query_capacity, heads, 128, dtype=q_content.dtype)
    for b in range(batch):
        valid_q, kv_len, query_start = (int(metadata[b, i]) for i in range(3))
        if valid_q == 0:
            continue
        ql = torch.einsum("qhd,hdr->qhr", q_content[b, :valid_q].float(), w_k.float())
        s = scale * (
            torch.einsum("qhr,kr->qhk", ql, latent_kv[b, :kv_len].float())
            + torch.einsum("qhe,ke->qhk", q_aux[b, :valid_q].float(), key_aux[b, :kv_len].float())
        )
        visible = torch.arange(kv_len).view(1, 1, -1) < (torch.arange(valid_q).view(-1, 1, 1) + query_start + 1)
        s = s.masked_fill(~visible, float("-inf"))
        p = torch.softmax(s, dim=-1)
        z = torch.einsum("qhk,kr->qhr", p, latent_kv[b, :kv_len].float())
        y = torch.einsum("qhr,hdr->qhd", z, w_v.float()) * torch.sigmoid(gate_logits[b, :valid_q].float())
        out[b, :valid_q] = y.to(q_content.dtype)
    return out


def reference_gated_mla_prefill_expanded(q_content, q_aux, latent_kv, key_aux, w_k, w_v, gate_logits, metadata, *, scale=None):
    """A second reference that shares no contraction order with the first.

    `reference_gated_mla_prefill` is the absorbed form the kernel implements: it
    folds W_K into the query and contracts against the latent cache directly.
    This one is the expanded form instead. It materialises a per-head key and
    value of width 128 from the latent cache and then runs ordinary attention:

        k[k,h,:] = w_k[h] @ c[k,:]        v[k,h,:] = w_v[h] @ c[k,:]
        s[q,h,k] = scale * ( q_content[q,h,:] . k[k,h,:] + q_aux[q,h,:] . e[k,:] )
        y[q,h,:] = sum_k softmax_k(s)[q,h,k] * v[k,h,:]

    The two are algebraically the same because the inner sum over the latent
    rank can be taken in either order, but they share no code path, so agreement
    between them is evidence that the absorbed decomposition itself is right and
    not only that the kernel matches one particular way of writing it. Their
    difference is the floor below which no implementation can be held.
    """
    scale = validated_host_scale(scale, DEFAULT_SCALE)
    batch, query_capacity, heads, _ = q_content.shape
    out = torch.zeros(batch, query_capacity, heads, 128, dtype=q_content.dtype)
    for b in range(batch):
        valid_q, kv_len, query_start = (int(metadata[b, i]) for i in range(3))
        if valid_q == 0:
            continue
        c = latent_kv[b, :kv_len].float()
        # Expand the shared latent rows into per-head keys and values.
        k = torch.einsum("hdr,kr->khd", w_k.float(), c)
        v = torch.einsum("hdr,kr->khd", w_v.float(), c)
        s = scale * (
            torch.einsum("qhd,khd->qhk", q_content[b, :valid_q].float(), k)
            + torch.einsum("qhe,ke->qhk", q_aux[b, :valid_q].float(), key_aux[b, :kv_len].float())
        )
        visible = torch.arange(kv_len).view(1, 1, -1) < (torch.arange(valid_q).view(-1, 1, 1) + query_start + 1)
        p = torch.softmax(s.masked_fill(~visible, float("-inf")), dim=-1)
        y = torch.einsum("qhk,khd->qhd", p, v) * torch.sigmoid(gate_logits[b, :valid_q].float())
        out[b, :valid_q] = y.to(q_content.dtype)
    return out


if __name__ == "__main__":
    torch.set_printoptions(sci_mode=True)

    # Each configuration exercises a different property rather than a larger
    # version of the same one: the measured Kimi K3 profile that the pipelined
    # entry covers, the row-wise mask path, a shorter valid cache, a shifted
    # window, and two batches, which fall back to the original entry.
    #     B, Tq, Tk, H, valid_q, kv_len, query_start, dtype, note
    test_configs = [
        (1, 128, 128, 96, 128, 128, 0, torch.float16, "measured profile, pipelined entry"),
        (1, 128, 128, 96, 128, 128, 0, torch.bfloat16, "same profile in bfloat16"),
        (1, 64, 128, 96, 64, 128, 0, torch.float16, "row-wise mask path"),
        (1, 128, 128, 96, 40, 97, 7, torch.float16, "short query, clamped cache, shifted window"),
        (2, 64, 128, 96, 64, 128, 0, torch.float16, "two batches, fallback entry"),
    ]

    for B, TQ, TK, H, valid_q, kv_len, query_start, dtype, note in test_configs:
        torch.manual_seed(0)
        cpu = {
            "q_content": (torch.randn(B, TQ, H, 128) * 0.1).to(dtype),
            "q_aux": (torch.randn(B, TQ, H, 64) * 0.1).to(dtype),
            "latent_kv": (torch.randn(B, TK, 512) * 0.1).to(dtype),
            "key_aux": (torch.randn(B, TK, 64) * 0.1).to(dtype),
            "w_k": (torch.randn(H, 128, 512) * 0.05).to(dtype),
            "w_v": (torch.randn(H, 128, 512) * 0.05).to(dtype),
            "gate_logits": (torch.randn(B, TQ, H, 128) * 0.5).to(dtype),
            "metadata": torch.tensor([[valid_q, kv_len, query_start, 0, 0, 0, 0, 0]] * B, dtype=torch.int32),
        }
        expected = reference_gated_mla_prefill(**cpu)
        device = {name: value.npu() for name, value in cpu.items()}
        for target in ("pto", "ascendc"):
            print(f"Testing B={B}, Tq={TQ}, Tk={TK}, H={H}, valid_q={valid_q}, kv_len={kv_len}, start={query_start}")
            block_n = public_prefill_block_n(B, TQ, H, TK, DEFAULT_SCALE)
            print(f"  dtype={dtype}, target={target}, block_n={block_n}  # {note}")
            actual = gated_mla_prefill(**device, target=target).cpu()
            # Rows past the valid query length are exact, so compare them first.
            assert torch.equal(actual[:, valid_q:], torch.zeros_like(actual[:, valid_q:])), "inactive tail is not exact"
            torch.testing.assert_close(actual.float(), expected.float(), rtol=2**-9, atol=2**-10)
            print("  Passed!")

    # examples/bench_test.sh accepts a script only when it exits zero AND
    # prints one of two markers, so the last line is the one it looks for.
    print("Gated MLA prefill output matches the reference!")
    print("Kernel Output Match!")
