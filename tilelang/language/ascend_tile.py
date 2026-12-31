from __future__ import annotations
import tilelang.language as T
from tvm.ir import PointerType, PrimType, Range
from tvm.tir import PrimExpr, Buffer, BufferRegion, BufferLoad, Call, IntImm, Ramp
from tvm import DataType, arith, tir
from tilelang.language.ascend import _dtype, _get_tmp_arena_access_ptr, _reinterpret_cast_sources
import functools
import itertools
import warnings
from typing import Any

import math


def _call_intrin_with_optional_tmp(
    intrin_name: str,
    args: list[Any],
    tmp_position: int,
    tmp: Buffer | BufferRegion | None,
) -> PrimExpr:
    """Build an Ascend intrinsic call with an optional public tmp arena."""
    if tmp is not None:
        args.insert(tmp_position, _get_tmp_arena_access_ptr(intrin_name, tmp))
    return tir.call_intrin("handle", tir.op.Op.get(f"tl.ascend_{intrin_name}"), *args)


def deprecated(message=None):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warnings.warn(
                message or f"{func.__name__} is deprecated and will be removed in future versions.", DeprecationWarning, stacklevel=2
            )
            return func(*args, **kwargs)

        return wrapper

    return decorator


def _get_buffer_info(
    br: Buffer | BufferRegion,
    mask: str,
) -> tuple[Call, PrimExpr]:
    """
    Unified handling of Buffer and BufferRegion to retrieve the underlying access pointer and total data size.

    Args:
        br: The input Buffer or BufferRegion (slice).
        mask: Access mode (e.g., "r" for read, "w" for write).

    Returns:
        ptr: The underlying access pointer with the correct offset applied (tir.Call).
        size: The total number of elements in the data block (tir.PrimExpr).
    """
    if isinstance(br, BufferRegion):
        real_buffer = br.buffer

        indices = [x.min for x in br.region]
        offset = real_buffer.offset_of(indices)[0]
        ptr = real_buffer.access_ptr(mask, offset=offset)

        size = 1
        for r in br.region:
            size *= r.extent

        return ptr, size
    elif isinstance(br, Buffer):
        ptr = br.access_ptr(mask)
        size = math.prod(br.shape)
        return ptr, size
    else:
        raise TypeError(f"Unsupported type: {type(br)}")


def _handle_buffer_region(br: BufferRegion, mask):
    bf = br.buffer
    indices = [x.min for x in br.region]
    offset = bf.offset_of(indices)[0]
    extent = [x.extent for x in br.region]
    size_extent = math.prod(extent)
    return bf.access_ptr(mask, offset=offset, extent=size_extent), extent


def _scalar_load_offset(load: BufferLoad) -> PrimExpr:
    """Resolve a scalar BufferLoad into its logical element offset.

    A multi-dimensional element access such as ``s_ub[1, 3]`` must address the
    requested element; forwarding only the first index would silently read
    ``s_ub.flatten()[1]``.

    Only the dense row-major offset is resolved here. The *physical* layout is
    not known at frontend time: a ``T.alloc_shared`` buffer is only inferred as
    UB/L1 by AscendInferBufferScope afterwards, and ``shared.ub`` rows are then
    padded to a 32-byte boundary by Flatten2DBuffer. The backends' codegen
    upgrades this dense offset against the final storage scope and the padded
    shape recorded in ``kLogicBufferShapes`` -- the same address rule the write
    side (DMA copy) applies -- so both ends agree after layout determination.
    """
    return load.buffer.offset_of(load.indices)[0]


def _is_const_one(val) -> bool:
    """Check if a value is constant 1 (int or IntImm)."""
    if isinstance(val, (int, float)):
        return val == 1
    if isinstance(val, IntImm):
        return val.value == 1
    return False


def _const_int(val) -> int | None:
    """Return a Python int for a static integer expression."""
    if isinstance(val, int):
        return val
    if isinstance(val, IntImm):
        return int(val)
    return None


def _resolve_let_expr(val):
    """Substitute scalar let bindings that are visible while building TIR."""
    if not isinstance(val, PrimExpr):
        return val

    bindings = {}

    def collect(node):
        if isinstance(node, tir.Var) and T.has_let_value(node):
            bound = T.get_let_value(node)
            if isinstance(bound, PrimExpr):
                bindings[node] = bound

    while True:
        bindings.clear()
        tir.stmt_functor.post_order_visit(val, collect)
        if not bindings:
            return val
        val = tir.stmt_functor.substitute(val, bindings)


def _is_provably_divisible(val, divisor: int) -> bool:
    """Check whether a static or symbolic integer is divisible by a constant."""
    val = _resolve_let_expr(val)
    static_val = _const_int(val)
    if static_val is not None:
        return static_val % divisor == 0
    return arith.Analyzer().can_prove(val % divisor == 0)


def _const_equal(a, b) -> bool:
    """Compare two values that may be int, IntImm, or symbolic PrimExpr."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, IntImm) and isinstance(b, IntImm):
        return a.value == b.value
    if isinstance(a, (int, float)) and isinstance(b, IntImm):
        return a == b.value
    if isinstance(a, IntImm) and isinstance(b, (int, float)):
        return a.value == b
    import tvm

    return tvm.ir.structural_equal(a, b)


def _shapes_equal(shape1, shape2) -> bool:
    """Compare two shape lists that may contain symbolic PrimExpr."""
    if len(shape1) != len(shape2):
        return False
    return all(_const_equal(x, y) for x, y in zip(shape1, shape2))


def _fold_nd_shape_to_2d(shape):
    """Fold all leading dimensions of a shape into a single row dimension."""
    shape = list(shape)
    if len(shape) <= 1:
        return shape
    return [math.prod(shape[:-1]), shape[-1]]


def _validate_buffer_region_contiguity(
    br: BufferRegion,
    *,
    require_flat_contiguous: bool,
) -> None:
    """Reject rectangular regions that cross gaps in a dense row-major buffer.

    A 2D row operation may use a narrower final-axis window because codegen
    retains the physical row stride. A flat stream must include the final axis
    in the same check.
    """
    regions = br.region if require_flat_contiguous else br.region[:-1]
    spans_multiple_entries = False
    for axis, region in enumerate(regions):
        if spans_multiple_entries:
            starts_at_zero = _const_equal(region.min, 0)
            has_full_extent = _const_equal(region.extent, br.buffer.shape[axis])
            if not (starts_at_zero and has_full_extent):
                if require_flat_contiguous:
                    requirement = "BufferRegion must be contiguous when flattened"
                else:
                    requirement = "BufferRegion outer dimensions must be contiguous"
                raise ValueError(f"{requirement}; axis {axis} is not selected in full.")
        elif not _is_const_one(region.extent):
            spans_multiple_entries = True


def _handle_buffer_region_2d(
    br: BufferRegion,
    mask,
    *,
    require_flat_contiguous: bool = False,
):
    """Like _handle_buffer_region but flattens ND extents to 2D [rows, cols].

    For a 3D buffer s_ub[T, 32, 512] sliced as s_ub[tile, :, :]:
        extent_nd = [1, 32, 512]  →  extent_2d = [32, 512]

    Leading dimensions are folded into rows; the innermost dimension is kept as cols.
    """
    _validate_buffer_region_contiguity(
        br,
        require_flat_contiguous=require_flat_contiguous,
    )
    bf = br.buffer
    indices = [x.min for x in br.region]
    offset = bf.offset_of(indices)[0]
    extent_nd = [x.extent for x in br.region]
    size_extent = math.prod(extent_nd)
    extent_2d = _fold_nd_shape_to_2d(extent_nd)
    return bf.access_ptr(mask, offset=offset, extent=size_extent), extent_2d


_ATOMIC_ADD_V1_ERR = "T.tile.atomic_add V1 only supports local tensor -> GM atomic add."


def _tile_region(buffer: BufferLoad, access_type: str, *args: PrimExpr):
    access_mask = {"r": 1, "w": 2, "rw": 3}[access_type]
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.region"),
        buffer,
        access_mask,
        *args,
    )


def _resolve_let_value(data):
    if isinstance(data, tir.Var) and T.has_let_value(data):
        return T.get_let_value(data)
    return data


def _atomic_add_buffer(data, arg_name: str) -> Buffer:
    data = _resolve_let_value(data)
    if isinstance(data, Buffer):
        return data
    if isinstance(data, BufferRegion):
        return data.buffer
    if isinstance(data, BufferLoad):
        return data.buffer
    raise TypeError(f"{_ATOMIC_ADD_V1_ERR} {arg_name} must be a Buffer, BufferRegion, or BufferLoad, got {type(data).__name__}.")


def _atomic_add_scope(data, arg_name: str) -> str:
    buffer = _atomic_add_buffer(data, arg_name)
    scope_attr = getattr(buffer, "scope", None)
    scope = scope_attr() if callable(scope_attr) else scope_attr
    if not isinstance(scope, str):
        raise TypeError(f"{_ATOMIC_ADD_V1_ERR} Cannot determine {arg_name} buffer scope.")
    return scope


def _atomic_add_extent(data):
    data = _resolve_let_value(data)
    if isinstance(data, Buffer):
        return list(data.shape)
    if isinstance(data, BufferRegion):
        return [x.extent for x in data.region]
    return None


def _merge_atomic_add_extents(src_extent, dst_extent):
    import builtins

    if not src_extent and not dst_extent:
        raise ValueError(f"{_ATOMIC_ADD_V1_ERR} Cannot deduce atomic_add extents.")

    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)
    if len(src_extent) != len(dst_extent):
        max_len = builtins.max(len(src_extent), len(dst_extent))
        src_extent = src_extent + [1] * (max_len - len(src_extent))
        dst_extent = dst_extent + [1] * (max_len - len(dst_extent))

    extent = []
    for src_val, dst_val in zip(src_extent, dst_extent):
        if isinstance(src_val, (int, float)) and isinstance(dst_val, (int, float)):
            extent.append(builtins.max(src_val, dst_val))
        else:
            if not isinstance(src_val, PrimExpr):
                src_val = tir.IntImm("int32", int(src_val))
            if not isinstance(dst_val, PrimExpr):
                dst_val = tir.IntImm("int32", int(dst_val))
            extent.append(tir.max(src_val, dst_val))
    return extent


def _atomic_add_to_tile_region(data, access_type: str, extents: list[PrimExpr]):
    data = _resolve_let_value(data)
    if isinstance(data, Buffer):
        mins = [0 for _ in data.shape]
        return _tile_region(T.BufferLoad(data, mins), access_type, *data.shape)
    if isinstance(data, BufferRegion):
        mins = [x.min for x in data.region]
        region_extents = [x.extent for x in data.region]
        return _tile_region(
            T.BufferLoad(data.buffer, mins),
            access_type,
            *region_extents,
        )
    if isinstance(data, BufferLoad):
        indices = data.indices
        if len(indices) > len(extents):
            extents = [1] * (len(indices) - len(extents)) + list(extents)
        if len(indices) != len(extents):
            raise ValueError(f"{_ATOMIC_ADD_V1_ERR} BufferLoad rank does not match inferred extents.")
        return _tile_region(data, access_type, *extents)
    raise TypeError(f"{_ATOMIC_ADD_V1_ERR} Expected a tensor region, got {type(data).__name__}.")


def atomic_add(
    dst: Buffer | BufferRegion | BufferLoad,
    src: Buffer | BufferRegion | BufferLoad,
):
    """Atomically add a local tensor tile into a GM destination tile.

    V1 intentionally models Ascend DMA atomic add only: the destination must be
    GM, and the source must be a local tensor region that can be copied out.

    Args:
        dst: GM destination tensor (Buffer/BufferRegion/BufferLoad). Scope must be
            ``global``. Supports float16, float32, int16, int32, bfloat16.
        src: Local source tensor (Buffer/BufferRegion/BufferLoad). Scope must be
            local (UB/L0C). dtype must match dst on all paths.

    Returns:
        tvm.tir.Call: A TIR intrinsic call to ``tl.ascend_atomic_add``.
    """
    dst_scope = _atomic_add_scope(dst, "dst")
    src_scope = _atomic_add_scope(src, "src")
    if dst_scope != "global":
        raise ValueError(f"{_ATOMIC_ADD_V1_ERR} dst scope must be global, got {dst_scope}.")
    if src_scope == "global":
        raise ValueError(f"{_ATOMIC_ADD_V1_ERR} src scope must be local, got global.")

    dst_extent = _atomic_add_extent(dst)
    src_extent = _atomic_add_extent(src)
    extent = _merge_atomic_add_extents(src_extent, dst_extent)
    dst_region = _atomic_add_to_tile_region(dst, "w", extent)
    src_region = _atomic_add_to_tile_region(src, "r", extent)

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_atomic_add"),
        dst_region,
        src_region,
    )


def fill(buffer: Buffer | BufferRegion, value: PrimExpr):
    """Fill a buffer or buffer region with a specified value.

    Args:
        buffer: Either a TVM buffer or buffer region to be filled.
        value: The value to fill the buffer with.  Can be a Python scalar
               or PrimExpr.  When the value dtype differs from the buffer
               dtype, the frontend automatically casts it without range
               checks.  Out-of-range values may be silently truncated or
               wrapped.

    Returns:
        A TVM intrinsic call that performs the fill operation.

    Note:
        On AscendC, dtype support: float16, float32, bfloat16,
        int16, uint16, int32, uint32.  int8/uint8 are not supported.
        On PTO, int8 and uint8 are additionally supported.
        The buffer should reside in UB (Unified Buffer) memory.  A buffer
        allocated by ``T.alloc_shared`` is supported only when memory planning
        infers it as UB.  Buffer regions must be physically contiguous; 2D
        column-offset slices are unsupported and may silently write incorrect
        locations.
    """
    if isinstance(buffer, BufferRegion):
        buffer_ptr, buffer_extent = _handle_buffer_region(buffer, "w")
        size = math.prod(buffer_extent)
    else:
        buffer_ptr = buffer.access_ptr("w")
        size = math.prod(buffer.shape)

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_fill"),
        f"Fill<{_dtype(buffer)}>",
        buffer_ptr,
        value,
        size,
    )


def clear(buffer: Buffer | BufferRegion):
    """Clear a buffer or buffer region by filling with zeros.

    Args:
        buffer: The buffer or buffer region to be cleared.

    Returns:
        A TVM intrinsic call that fills the buffer with zeros.
    """
    if isinstance(buffer, tir.Var) and T.has_let_value(buffer):
        buffer_region = T.get_let_value(buffer)
        if isinstance(buffer_region, BufferRegion):
            return fill(buffer_region, 0)
        else:
            raise ValueError(f"Invalid buffer region: {buffer_region}")
    return fill(buffer, 0)


def arith_progression(buffer: Buffer, first_value: PrimExpr, diff_value: PrimExpr, count: PrimExpr | None = None):
    """Generates an arithmetic progression sequence in a buffer.

    Writes ``count`` elements to ``buffer`` such that
    ``buffer[i] = first_value + i * diff_value`` (i = 0, 1, ..., count-1).
    When ``count`` is omitted, it is inferred as ``math.prod(buffer.shape)``.

    Args:
        buffer: The destination buffer where the sequence will be stored.
            Supports float16, float32, int16, int32. float16 is ascendc-only;
            uint16, uint32 are pto-only.
        first_value: The starting value of the arithmetic progression.
            Must have the same dtype as ``buffer``.
        diff_value: The difference (step) between consecutive values.
            Must be >= 0 and have the same dtype as ``buffer``.
        count: The number of elements to generate. Must be > 0 and
            not exceed ``buffer`` capacity. If None, inferred as
            ``math.prod(buffer.shape)``.

    Returns:
        A TVM intrinsic call that performs the arithmetic progression operation.
    """
    if count is None:
        count = math.prod(buffer.shape)

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_arith_progression"),
        f"ArithProgression<{_dtype(buffer)}>",
        buffer.access_ptr("w"),
        first_value,
        diff_value,
        count,
    )


def sort(
    dst: Buffer,
    src: Buffer,
    actual_num: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Sort data in descending order, outputting interleaved (value, index) pairs.

    Internally sorts each 32-element block via sort32, then merges sorted
    blocks via merge_sort. A temporary task buffer is auto-injected by the
    compiler unless an explicit ``tmp`` is provided.

    Output format: ``dst = [val0, idx0, val1, idx1, ...]`` where ``idx`` is the
    0-based position in the aligned buffer (including -inf padding positions).

    Args:
        dst: Destination buffer. Must have at least ``2 * aligned_count``
            elements, where ``aligned_count = ((actual_num + 31) // 32) * 32``.
        src: Source buffer. Must have at least ``aligned_count`` elements.
        actual_num: Number of valid elements in ``src``. Must be >= 1
            (0 triggers a hardware aicore exception).
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Returns:
        A TVM intrinsic call that performs the sort operation.

    Note:
        - float32: ``src`` is modified in-place, padding
          ``[actual_num, aligned_count)`` with -inf. Copy ``src`` beforehand
          if the original data is needed later.
        - float16: ``src`` is not modified (internally cast to float32);
          result is cast back via CAST_RINT. Index may lose half-precision
          exactness beyond ~2048 elements.
    """
    repeatTimes = (actual_num + 31) // 32  # ceiling to 32-aligned
    if isinstance(actual_num, tir.IntImm) and actual_num.value <= 0:
        raise ValueError(f"sort requires actual_num >= 1, got {actual_num.value}. actual_num=0 triggers a hardware aicore exception.")
    return _call_intrin_with_optional_tmp(
        "sort",
        [
            f"Sort<{_dtype(dst)}>",
            dst.access_ptr("w"),
            src.access_ptr("r"),
            repeatTimes,
            actual_num,
        ],
        3,
        tmp,
    )


def merge_sort(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
    src2: Buffer | BufferRegion | None = None,
    src3: Buffer | BufferRegion | None = None,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs a 2/3/4-way merge sort on sorted input blocks.

    Merges multiple descending-sorted blocks via the AscendC MrgSort hardware
    API and writes the combined descending-sorted stream to dst. Each block is
    a sequence of interleaved (value, index) pairs occupying two buffer
    positions per element: ``[val0, idx0, val1, idx1, ...]``.

    Args:
        dst: Destination buffer or region for the merged (value, index)
            pairs. Must have at least the sum of all source buffer sizes.
        src0: First source buffer or region, sorted in descending order.
        src1: Second source buffer or region, sorted in descending order.
        src2: Third source buffer or region for 3-way or 4-way merge,
            sorted in descending order (optional).
        src3: Fourth source buffer or region for 4-way merge, sorted in
            descending order (optional).
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning. The
            ascendc backend omits it; the pto backend allocates it
            automatically when omitted.

    Returns:
        A TVM intrinsic call that performs the merge sort operation.

    Notes:
        - blockLen (element count) of each source is derived as
          ``buffer_size // 2``. The ascendc backend accepts
          blockLen in [1, 4095]; the pto backend requires equal
          block lengths in [4, 4088].
        - Only float32 is supported; float16 inputs are not supported.
        - Equal scores are ordered stably: sources are consumed in
          src0 → src1 → src2 → src3 order, preserving the order inside
          each source block.
        - Slice sources must be 32-byte aligned. Column-offset slices
          of 2D buffers (e.g. ``buf[0, 8:136]``) are not supported;
          use 1D slices or whole-row slices (e.g. ``buf[0, :]``)
          instead.
    """

    def retrieve_shape(object: Buffer | BufferRegion) -> list[int]:
        if isinstance(object, Buffer):
            return list(object.shape)
        elif isinstance(object, BufferRegion):
            region = object.region
            shape = []
            for r in region:
                shape.append(r.extent)
            return shape
        else:
            raise ValueError(f"Unsupported argument type: {type(object)} for buffer {object}")

    def retrieve_ptr(
        object: Buffer | BufferRegion,
        access_type: str = "r",
    ) -> PrimExpr:
        if isinstance(object, Buffer):
            return object.access_ptr(access_type)
        elif isinstance(object, BufferRegion):
            buffer, region = object.buffer, object.region
            indices = []
            for r in region:
                indices.append(r.min)
            strides = []
            stride = 1
            for s in reversed(buffer.shape):
                strides.insert(0, stride)
                stride *= s
            offset = 0
            for i in range(len(indices)):
                offset += indices[i] * strides[i]
            extent = [x.extent for x in object.region]
            size_extent = math.prod(extent)
            return buffer.access_ptr(access_mask=access_type, offset=offset, extent=size_extent)
        else:
            raise ValueError(f"Unsupported argument type: {type(object)} for buffer {object}")

    src_buffers = [s for s in [src0, src1, src2, src3] if s is not None]
    num_ways = len(src_buffers)

    if num_ways < 2 or num_ways > 4:
        raise ValueError(f"merge_sort requires 2-4 source buffers, got {num_ways}")

    # Calculate blockLen for each source buffer
    # Value-index pair format: 2 floats per element [value, index]
    # blockLen = number of elements = buffer_size / 2
    # Note: Hardware MrgSort has format compatibility issues with this format
    blockLens = []
    for buf in src_buffers:
        buf_size = math.prod(retrieve_shape(buf))
        blockLens.append(buf_size // 2)  # Value-index pair format

    args = (
        [
            f"MergeSort<{_dtype(dst)}>",
            num_ways,
            retrieve_ptr(dst, "w"),
        ]
        + [retrieve_ptr(buf, "r") for buf in src_buffers]
        + blockLens
    )
    return _call_intrin_with_optional_tmp("merge_sort", args, 3, tmp)


def topk(
    dst: Buffer,
    src: Buffer,
    K: PrimExpr,
    actual_num: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs a Top-K extraction by sorting the source data in descending order and writing the output to dst.

    The output is `[val0, idx0, val1, idx1, ...]` where idx is the 0-based
    position in the aligned buffer before sorting. Internally calls Sort on the
    source data, then copies the top K pairs into dst.

    Args:
        dst: Destination buffer for the top K interleaved (value, index) pairs.
             Must have at least aligned_topk elements, where
             aligned_topk = ((2*K + elems_per_block - 1) / elems_per_block) *
             elems_per_block and elems_per_block = 32 / sizeof(dtype).
        src: Source buffer containing the data to find top K from.
             Must have a compile-time static shape. For float32, positions from
             actual_num to aligned_count are padded with -inf in-place; for
             float16, src is not modified (internally cast to float32).
        K: Number of top elements to extract, 1 <= K <= actual_num.
        actual_num: The number of valid elements in src (can be symbolic for
                    dynamic shapes). Positions beyond actual_num are padded
                    with -inf before sorting.
        tmp: Optional complete UB scratch storage. Its scalar dtype is
             reinterpreted by lowering and has no semantic meaning.

    Returns:
        A TVM intrinsic call that performs the TopK operation.
    """
    from tvm.arith import Analyzer

    analyzer = Analyzer()
    max_actual_num = 0

    for dim in src.shape:
        dim_simplified = analyzer.simplify(dim)
        if isinstance(dim_simplified, tir.IntImm):
            max_actual_num += dim_simplified.value
        else:
            raise ValueError(
                f"topk requires src buffer with static shape for buffer sizing. "
                f"Found dynamic dimension: {dim}. Please ensure src buffer has compile-time constant shape."
            )

    repeatTimes = (max_actual_num + 31) // 32
    if isinstance(K, tir.IntImm) and K.value < 1:
        raise ValueError(f"topk requires K >= 1, got {K.value}.")
    if isinstance(actual_num, tir.IntImm):
        if actual_num.value < 1:
            raise ValueError(f"topk requires actual_num >= 1, got {actual_num.value}. actual_num=0 triggers a hardware aicore exception.")
        if isinstance(K, tir.IntImm) and K.value > actual_num.value:
            raise ValueError(f"topk requires K <= actual_num, got K={K.value}, actual_num={actual_num.value}.")
    return _call_intrin_with_optional_tmp(
        "topk",
        [
            f"TopK<{_dtype(dst)}>",
            dst.access_ptr("w"),
            src.access_ptr("r"),
            K,
            repeatTimes,
            actual_num,
            max_actual_num,
        ],
        3,
        tmp,
    )


def gather_mask(
    dst: Buffer,
    src: Buffer,
    src1Pattern: str | Buffer,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs a gather mask operation.

    This intrinsic invokes the underlying implementation to perform a gather mask
    operation based on the source data and the specified count.

    Args:
        dst: The destination buffer where the result will be stored.
        src: The source buffer containing the input data.
        src1Pattern: The data collection mask has two modes: built‑in fixed mode and user‑defined mode.
                     Currently, only fixed mode is supported.
        When the built-in fixed mode is enabled, the data type of src1Pattern is str, including the following 7 modes:
            - "P0101": Extract elements at even indices.
            - "P1010": Extract elements at odd indices.
            - "P0001": Extract the first element from every four elements.
            - "P0010": Extract the second element from every four elements.
            - "P0100": Extract the third element from every four elements.
            - "P1000": Extract the fourth element from every four elements.
            - "P1111": Extract all elements.
        When the custom mode is enabled, the data type of src1Pattern is Buffer.
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Returns:
        A TVM intrinsic call that performs the gather mask operation.
    """

    if isinstance(src1Pattern, Buffer):
        assert src1Pattern.dtype == "uint32", f"src1Pattern dtype must be uint32, got {src1Pattern.dtype}"

        return _call_intrin_with_optional_tmp(
            "gather_mask",
            [
                f"GatherMask<{_dtype(dst)}>",
                dst.access_ptr("w"),
                src.access_ptr("r"),
                src1Pattern.access_ptr("r"),
            ],
            4,
            tmp,
        )
    else:
        return _call_intrin_with_optional_tmp(
            "gather_mask",
            [
                f"GatherMask<{_dtype(dst)}>",
                dst.access_ptr("w"),
                src.access_ptr("r"),
                src1Pattern,
            ],
            4,
            tmp,
        )


def gatherb(
    dst: Buffer,
    src0: Buffer,
    offset: Buffer,
    repeat_time: PrimExpr,
    dst_blk_stride: PrimExpr,
    dst_rep_stride: PrimExpr,
):
    """Performs a GatherB operation.

    This intrinsic invokes the underlying implementation to gather data from the source
    buffer based on the provided offsets and stores it in the destination buffer,
    using the specified strides to control the memory layout.

    Args:
        dst: The destination buffer where the gathered data will be stored.
        src0: The source buffer containing the data table to be gathered from.
        offset: The buffer containing the offsets or indices for gathering.
        repeat_time: The number of repetitions or blocks to process.
        dst_blk_stride: The stride between elements within a block in the destination buffer.
        dst_rep_stride: The stride between repetitions (blocks) in the destination buffer.

    Returns:
        A TVM intrinsic call that performs the GatherB operation.
    """
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_gatherb"),
        f"Gatherb<{_dtype(dst)}>",
        dst.access_ptr("w"),
        src0.access_ptr("r"),
        offset.access_ptr("r"),
        repeat_time,
        dst_blk_stride,
        dst_rep_stride,
    )


def select(
    dst: Buffer | BufferRegion,
    selMask: Buffer,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferLoad | PrimExpr,
    selMode: str,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs an element-wise Select operation based on a mask.

    This intrinsic invokes the underlying Ascend implementation to select elements
    from `src0` or `src1` based on the `selMask` condition and the specified `selMode`,
    storing the result in `dst`.

    Args:
        dst: The destination buffer or buffer region where the result will be stored.
        selMask: The mask buffer that determines which source to select from.
        src0: The first source buffer or buffer region.
        src1: The second source operand. It can be a Buffer (Tensor), a specific
            BufferLoad, or a scalar value (PrimExpr/float).
        selMode: The selection mode string. Must be one of:
            - 'VSEL_CMPMASK_SPR': Select based on compare mask.
            - 'VSEL_TENSOR_SCALAR_MODE': Select between a tensor and a scalar.
            - 'VSEL_TENSOR_TENSOR_MODE': Select between two tensors.
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Returns:
        A TVM intrinsic call that performs the Select operation.
    """

    def retrieve_shape(object: Buffer | BufferRegion) -> list[int]:
        if isinstance(object, Buffer):
            return list(object.shape)
        elif isinstance(object, BufferRegion):
            region = object.region
            shape = []
            for r in region:
                shape.append(r.extent)
            return shape
        else:
            raise ValueError(f"Unsupported argument type: {type(object)} for buffer {object}")

    dst_shape = retrieve_shape(dst)
    src0_shape = retrieve_shape(src0)

    assert dst_shape == src0_shape, "dst and src0 must have the same shape"

    def retrieve_ptr(
        object: Buffer | BufferRegion,
        access_type: str = "r",
    ) -> PrimExpr:
        if isinstance(object, Buffer):
            return object.access_ptr(access_type)
        elif isinstance(object, BufferRegion):
            buffer, region = object.buffer, object.region
            indices = []
            for r in region:
                indices.append(r.min)
            strides = []
            stride = 1
            for s in reversed(buffer.shape):
                strides.insert(0, stride)
                stride *= s
            offset = 0
            for i in range(len(indices)):
                offset += indices[i] * strides[i]
            extent = [x.extent for x in object.region]
            size_extent = math.prod(extent)
            return buffer.access_ptr(access_mask=access_type, offset=offset, extent=size_extent)
        else:
            raise ValueError(f"Unsupported argument type: {type(object)} for buffer {object}")

    dst_ptr = retrieve_ptr(dst, "w")
    src0_ptr = retrieve_ptr(src0, "r")

    sel_mask_ptr = selMask.access_ptr("r")
    src0_extent = src0_shape

    assert selMode in [
        "VSEL_CMPMASK_SPR",
        "VSEL_TENSOR_SCALAR_MODE",
        "VSEL_TENSOR_TENSOR_MODE",
    ]

    size_0 = math.prod(src0_extent)

    if isinstance(src1, BufferLoad):
        assert selMode in ["VSEL_CMPMASK_SPR", "VSEL_TENSOR_TENSOR_MODE"], "selMode must be VSEL_CMPMASK_SPR or VSEL_TENSOR_TENSOR_MODE"

        src1_type = 0
        buffer_1 = src1.buffer
        return _call_intrin_with_optional_tmp(
            "select",
            [
                dst_ptr,
                sel_mask_ptr,
                src0_ptr,
                src1_type,
                buffer_1.access_ptr("r"),
                _scalar_load_offset(src1),
                selMode,
                size_0,
            ],
            3,
            tmp,
        )
    elif isinstance(src1, (PrimExpr, float)):
        assert selMode == "VSEL_TENSOR_SCALAR_MODE", "selMode must be VSEL_TENSOR_SCALAR_MODE"

        src1_type = 1
        return _call_intrin_with_optional_tmp(
            "select",
            [
                dst_ptr,
                sel_mask_ptr,
                src0_ptr,
                src1_type,
                src1,
                selMode,
                size_0,
                _dtype(src0),
                _dtype(selMask),
            ],
            3,
            tmp,
        )
    else:
        assert selMode in ["VSEL_CMPMASK_SPR", "VSEL_TENSOR_TENSOR_MODE"], "selMode must be VSEL_CMPMASK_SPR or VSEL_TENSOR_TENSOR_MODE"

        src1_type = 2
        src1_ptr = src1.access_ptr("r")
        return _call_intrin_with_optional_tmp(
            "select",
            [
                dst_ptr,
                sel_mask_ptr,
                src0_ptr,
                src1_type,
                src1_ptr,
                selMode,
                size_0,
            ],
            3,
            tmp,
        )


def init_sort_buf(buffer: Buffer, num: PrimExpr, rsv: PrimExpr):
    """Initializes a buffer for sorting operations.

    This intrinsic invokes the underlying implementation to initialize the specified
    buffer, which is typically required as an auxiliary or index buffer for
    hardware sorting instructions.

    Args:
        buffer: The buffer to be initialized.
        num: The number of elements to initialize in the buffer.
        rsv: A reserved parameter or specific initialization value required by
            the hardware API.

    Returns:
        A TVM intrinsic call that performs the buffer initialization.
    """
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_init_sort_buf"),
        f"InitSortBuf<{_dtype(buffer)}>",
        buffer.access_ptr("w"),
        rsv,
        num,
    )


@deprecated()
def brcb(dst: Buffer, src: Buffer, repeat_times: PrimExpr, dst_blk_stride: PrimExpr, dst_repeat_stride: PrimExpr):
    """Broadcast repeat copy block intrinsic.

    .. warning::
        **NOT IMPLEMENTED**: The backend code generation (codegen) for this interface
        has **NOT** been implemented yet. **DO NOT USE** this function, as it will
        result in compilation or runtime errors.

    Args:
        dst (Buffer): The destination buffer.
        src (Buffer): The source buffer.
        repeat_times (PrimExpr): The number of times to repeat the operation.
        dst_blk_stride (PrimExpr): The stride between blocks in the destination.
        dst_repeat_stride (PrimExpr): The stride between repetitions in the destination.

    Returns:
        tvm.tir.Call: A TIR external call node representing the operation.
    """

    src_size = math.prod(src.shape)
    assert src_size >= (repeat_times * 8), "src size must be not less then repeat_times * 8"

    src_ptr = src.access_ptr("r")
    dst_ptr = dst.access_ptr("w")

    return T.call_extern("handle", f"tl::ascend::brcb<{_dtype(src)}>", dst_ptr, src_ptr, repeat_times, dst_blk_stride, dst_repeat_stride)


def brcb_experiment(
    dst: Buffer | BufferRegion | BufferLoad,
    src: Buffer | BufferRegion | BufferLoad,
    repeat_times: PrimExpr,
    dst_blk_stride: PrimExpr,
    dst_repeat_stride: PrimExpr,
):
    """Broadcast repeat copy block (BRCB) intrinsic with dual-backend support.

    AscendC backend: emits ``tl::ascend::brcb<dtype>(dst, src, repeat, blk_stride, rep_stride)``.
    PTO backend: emits ``TROWEXPAND(dst, src)`` (ignoring hardware stride params).

    Args:
        dst: Destination buffer. Start address must be 32-byte aligned.
        src: Source buffer. Must contain at least ``repeat_times * 8`` elements.
        repeat_times: Number of iterations. Each iteration fills 8 data blocks.
        dst_blk_stride: Stride between data blocks within one iteration.
        dst_repeat_stride: Stride between iterations for the same data block.

    Returns:
        A TVM intrinsic call for the BRCB operation.
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, _ = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")

    if isinstance(src, BufferRegion):
        src_ptr, src_extent = _handle_buffer_region(src, "r")
    else:
        src_ptr = src.access_ptr("r")
        src_extent = src.shape

    try:
        repeat_times_value = int(repeat_times)
    except (TypeError, ValueError):
        repeat_times_value = None
    if repeat_times_value is not None and all(isinstance(x, (int, IntImm)) for x in src_extent):
        src_size = 1
        for x in src_extent:
            src_size *= int(x) if isinstance(x, IntImm) else x
        assert src_size >= repeat_times_value * 8, "src size must be not less than repeat_times * 8"

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_brcb_experiment"),
        f"brcb<{_dtype(src)}>",
        dst_ptr,
        src_ptr,
        repeat_times,
        dst_blk_stride,
        dst_repeat_stride,
    )


def _validate_binary_op_region(br: BufferRegion, op: str, arg_name: str) -> None:
    """Reject BufferRegions that are not contiguous when flattened.

    ``binary_op`` lowers a region to a single linear vector operation, so a
    column-offset slice such as ``buf[:, 8:40]`` silently loses its per-row
    layout: a 32-byte-aligned offset computes over the wrong elements and an
    unaligned one raises aicore exception 507015. Only regions that select a
    contiguous linear span (whole buffer, whole rows, a single row, or a 1D
    slice) keep the linear semantics.
    """
    try:
        _validate_buffer_region_contiguity(br, require_flat_contiguous=True)
    except ValueError as err:
        raise ValueError(
            f"T.tile.{op} requires {arg_name} to be contiguous when flattened; only "
            f"whole-row / whole-buffer / 1D contiguous regions are supported, and "
            f"column-offset slices produce wrong results or aicore exception 507015. "
            f"Detail: {err}"
        ) from err


def binary_op(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion | BufferLoad | PrimExpr | float,
    op: str,
):
    if isinstance(dst, BufferRegion):
        _validate_binary_op_region(dst, op, "dst")
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")
        dst_extent = dst.shape
    if isinstance(src0, BufferRegion):
        _validate_binary_op_region(src0, op, "src0")
        src0_ptr, src0_extent = _handle_buffer_region(src0, "r")
    else:
        src0_ptr = src0.access_ptr("r")
        src0_extent = src0.shape

    size_0 = math.prod(dst_extent)
    size_1 = math.prod(src0_extent)
    assert size_0 == size_1, "size must be same"
    if isinstance(src1, BufferLoad):
        buffer_1 = src1.buffer
        return T.call_intrin(
            "handle",
            tir.op.Op.get(f"tl.ascend_{op}s"),
            dst_ptr,
            src0_ptr,
            buffer_1.access_ptr("r"),
            _scalar_load_offset(src1),
            size_0,
        )

    elif isinstance(src1, (PrimExpr, float, int)):
        return T.call_intrin("handle", tir.op.Op.get(f"tl.ascend_{op}s"), dst_ptr, src0_ptr, src1, size_0)
    elif isinstance(src1, BufferRegion):
        _validate_binary_op_region(src1, op, "src1")
        src1_ptr, src1_extent = _handle_buffer_region(src1, "r")
        size_2 = math.prod(src1_extent)
        assert size_0 == size_2, "size must be same"

        return T.call_intrin(
            "handle",
            tir.op.Op.get(f"tl.ascend_{op}"),
            dst_ptr,
            src0_ptr,
            src1_ptr,
            size_0,
        )
    else:
        # Guard against dynamic (symbolic) shapes: only validate when both
        # dst's element count and src1's capacity are statically known.
        # Comparing a TIR expression against an int produces a symbolic
        # expression that Python's assert cannot evaluate.
        src1_shape_static = all(isinstance(d, (int, IntImm)) for d in src1.shape)
        if isinstance(size_0, (int, IntImm)) and src1_shape_static:
            assert size_0 <= math.prod(src1.shape), "src1 must have at least dst.size elements"
        return T.call_intrin(
            "handle",
            tir.op.Op.get(f"tl.ascend_{op}"),
            dst_ptr,
            src0_ptr,
            src1.access_ptr("r"),
            size_0,
        )


def add(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion | BufferLoad | PrimExpr):
    """Performs element-wise addition: `dst[i] = src0[i] + src1[i]`.

    Args:
        dst: The destination buffer; it may alias src0 or src1 (in-place).
        src0: The first source, a buffer or a contiguous region of it.
        src1: The second operand: a buffer, a 1D buffer element (BufferLoad), or a scalar.

    Notes:
        - dst and src0 must have equal sizes; all tensor operands must share
          the same dtype, while a scalar src1 is auto-cast to the buffer dtype.
        - Supported dtypes: float16, float32, int16, int32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return binary_op(dst, src0, src1, "add")


def sub(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion | BufferLoad | PrimExpr):
    """Performs element-wise subtraction: `dst[i] = src0[i] - src1[i]`.

    Args:
        dst: The destination buffer; it may alias src0 or src1 (in-place).
        src0: The first source, a buffer or a contiguous region of it.
        src1: The second operand: a buffer, a 1D buffer element (BufferLoad), or a scalar.

    Notes:
        - dst and src0 must have equal sizes; all tensor operands must share
          the same dtype, while a scalar src1 is auto-cast to the buffer dtype.
        - Supported dtypes: float16, float32, int16, int32.
        - A scalar src1 is applied via `AscendC::Adds(dst, src0, -src1)`.
        - A scalar is supported as src1 (right operand) only: subtraction is
          non-commutative, so `scalar - buffer` (e.g. `2.0 - buf`) cannot be
          expressed. AscendC `Subs` supports a scalar on either side (flexible
          scalar); the TileLang frontend does not expose that form yet.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return binary_op(dst, src0, src1, "sub")


def mul(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion | BufferLoad | PrimExpr):
    """Performs element-wise multiplication: `dst[i] = src0[i] * src1[i]`.

    Args:
        dst: The destination buffer; it may alias src0 or src1 (in-place).
        src0: The first source, a buffer or a contiguous region of it.
        src1: The second operand: a buffer, a 1D buffer element (BufferLoad), or a scalar.

    Notes:
        - dst and src0 must have equal sizes; all tensor operands must share
          the same dtype, while a scalar src1 is auto-cast to the buffer dtype.
        - Supported dtypes: float16, float32, int16, int32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return binary_op(dst, src0, src1, "mul")


def div(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion | BufferLoad | PrimExpr):
    """Performs element-wise division: `dst[i] = src0[i] / src1[i]`.

    Args:
        dst: The destination buffer; it may alias src0 or src1 (in-place).
        src0: The first source, a buffer or a contiguous region of it.
        src1: The second operand: a buffer, a 1D buffer element (BufferLoad), or a scalar.

    Notes:
        - dst and src0 must have equal sizes; all tensor operands must share
          the same dtype, while a scalar src1 is auto-cast to the buffer dtype.
        - Only float16 and float32 are supported (hardware constraint);
          integer dtypes are not supported: ascendc fails to compile, and the
          pto backend may compile a scalar/BufferLoad src1 but gives wrong
          results.
        - A scalar src1 is applied via `AscendC::Muls(dst, src0, 1.0f / src1)`,
          so non-power-of-two divisors introduce an extra rounding error.
        - A scalar is supported as src1 (right operand) only: division is
          non-commutative, so `scalar / buffer` (e.g. `2.0 / buf`) cannot be
          expressed. AscendC `Divs` supports a scalar on either side (flexible
          scalar); the TileLang frontend does not expose that form yet.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return binary_op(dst, src0, src1, "div")


def max(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion | BufferLoad | PrimExpr):
    """Performs element-wise maximum: `dst[i] = max(src0[i], src1[i])`.

    Args:
        dst: The destination buffer; it may alias src0 or src1 (in-place).
        src0: The first source, a buffer or a contiguous region of it.
        src1: The second operand: a buffer, a 1D buffer element (BufferLoad), or a scalar.

    Notes:
        - dst and src0 must have equal sizes; all tensor operands must share
          the same dtype, while a scalar src1 is auto-cast to the buffer dtype.
        - Supported dtypes: float16, float32, int16, int32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return binary_op(dst, src0, src1, "max")


def min(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion | BufferLoad | PrimExpr):
    """Performs element-wise minimum: `dst[i] = min(src0[i], src1[i])`.

    Args:
        dst: The destination buffer; it may alias src0 or src1 (in-place).
        src0: The first source, a buffer or a contiguous region of it.
        src1: The second operand: a buffer, a 1D buffer element (BufferLoad), or a scalar.

    Notes:
        - dst and src0 must have equal sizes; all tensor operands must share
          the same dtype, while a scalar src1 is auto-cast to the buffer dtype.
        - Supported dtypes: float16, float32, int16, int32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return binary_op(dst, src0, src1, "min")


def bitwise_and(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion):
    """Performs element-wise bitwise AND: dst = src0 & src1.

    Args:
        dst: The destination buffer.
        src0: The first source buffer.
        src1: The second source operand. Scalar operands are currently unsupported.

    Supported dtypes on A2/A3:
        - Ascend C: int16, uint16.
        - PTO: int8, uint8, int16, uint16.
    """
    return binary_op(dst, src0, src1, "bitwise_and")


def bitwise_or(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, src1: Buffer | BufferRegion):
    """Performs element-wise bitwise OR: dst = src0 | src1.

    Args:
        dst: The destination buffer.
        src0: The first source buffer.
        src1: The second source operand. Scalar operands are currently unsupported.

    Supported dtypes on A2/A3:
        - Ascend C: uint8, int16, uint16.
        - PTO: int8, uint8, int16, uint16.
    """
    return binary_op(dst, src0, src1, "bitwise_or")


def unary_op(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, op: str):
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")
        dst_extent = dst.shape
    if isinstance(src0, BufferRegion):
        src0_ptr, src0_extent = _handle_buffer_region(src0, "r")
    else:
        src0_ptr = src0.access_ptr("r")
        src0_extent = src0.shape

    size_0 = math.prod(dst_extent)
    size_1 = math.prod(src0_extent)
    assert size_0 == size_1, "size must be same"

    # return T.call_extern("handle", f"AscendC::{op}", dst_ptr, src0_ptr, size_0)
    return tir.call_intrin(
        "handle",
        tir.op.Op.get(f"tl.ascend_{op}"),
        dst_ptr,
        src0_ptr,
        size_0,
    )


def exp(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise exponential: `dst[i] = exp(src0[i])`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return unary_op(dst, src0, "exp")


def _as_const_int(expr) -> int | None:
    if isinstance(expr, IntImm):
        return expr.value
    return None


def _storage_root(buf: Buffer) -> Buffer:
    """Follow reinterpretcast sharing chains to the storage root Buffer.

    Values are strong references: a source buffer that is only reachable via
    this table must stay alive for the whole trace so that a sharing chain is
    never severed into a false "independent" verdict. Entries are keyed weakly
    on the destination, so a completed kernel's buffers release the whole
    chain once the outermost key is collected.
    """
    seen = set()
    cur = buf
    while id(cur) not in seen:
        seen.add(id(cur))
        nxt = _reinterpret_cast_sources.get(cur)
        if nxt is None:
            return cur
        cur = nxt
    return cur


def _is_aliased(dst: Buffer | BufferRegion, src: Buffer | BufferRegion) -> bool:
    """Check whether dst and src may overlap in storage.

    Different buffers never alias (the memory planner assigns overlapping
    addresses only to buffers with disjoint live ranges, and both operands are
    live at the call site) -- except when ``T.reinterpretcast`` explicitly
    shares the storage of two buffer objects: in that case the two names are
    the same storage and must be treated as aliased. For regions of the same
    buffer, statically provable disjointness on any dimension (constant
    bounds) means no alias; anything not provable is conservatively treated
    as aliased.
    """
    dst_ub = _underlying_buffer(dst)
    src_ub = _underlying_buffer(src)
    if not dst_ub.same_as(src_ub):
        # Distinct Buffer objects alias when a reinterpretcast chain ties
        # them to the same storage root. Compare by same_as, not object
        # identity: BufferRegion.buffer yields a fresh Python wrapper for the
        # same underlying buffer, and identity would report it independent.
        return _storage_root(dst_ub).same_as(_storage_root(src_ub))
    if isinstance(dst, BufferRegion) and isinstance(src, BufferRegion):
        for r_dst, r_src in zip(dst.region, src.region):
            d_min = _as_const_int(r_dst.min)
            d_ext = _as_const_int(r_dst.extent)
            s_min = _as_const_int(r_src.min)
            s_ext = _as_const_int(r_src.extent)
            if d_min is None or d_ext is None or s_min is None or s_ext is None:
                continue
            if d_min + d_ext <= s_min or s_min + s_ext <= d_min:
                return False
    return True


_alias_tmp_counter = itertools.count()


def _make_alias_free_src(src: Buffer | BufferRegion) -> Buffer:
    """Copy an aliased src into a fresh UB buffer via a vector mul-by-one.

    Tile ops whose lowering needs the original src values after writing dst
    (e.g. silu: x / (1 + exp(-x)) reads x again in the final division) are
    unsafe when dst aliases src. Copying src to a scratch buffer first makes
    the op correct for any aliasing, including partial region overlap. A
    scalar mul is used instead of T.copy because the auto-sync pass may skip
    barriers around copy_ub_to_ub in some op sequences.
    """
    if isinstance(src, BufferRegion):
        shape = [r.extent for r in src.region]
        dtype = src.buffer.dtype
    else:
        shape = list(src.shape)
        dtype = src.dtype
    # A named data var is required: an anonymous alloc_buffer var has an empty
    # name_hint and the Ascend codegen cannot emit a declaration for it. The
    # counter keeps buffer names unique when several aliased ops are traced.
    name = f"silu_alias_tmp_{next(_alias_tmp_counter)}"
    data = tir.Var(name, PointerType(PrimType(dtype), "shared.ub"))
    tmp = T.alloc_buffer(shape, dtype, data=data, scope="shared.ub")
    T.evaluate(mul(tmp, src, 1.0))
    return tmp


def sigmoid(
    dst: Buffer | BufferRegion,
    src: Buffer | BufferRegion,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs element-wise Sigmoid activation: dst[i] = 1 / (1 + exp(-src[i])).

    Args:
        dst: The destination buffer; it may alias src (in-place).
        src: The source, a buffer or a contiguous region of it.
        tmp: Optional explicit UB scratch storage, used by the AscendC backend
            only. It may use any fixed-width scalar dtype; lowering
            reinterprets its storage for the selected backend.

    Notes:
        - dst and src should have equal element counts (no runtime check;
          mismatched sizes produce undefined results).
        - Supported dtypes: float16, float32 (Ascend A2 / A3).
        - Operand addresses must be 32-byte aligned (hardware constraint).
        - ``tmp`` applies to the AscendC backend only: a temporary buffer of
          ``N x sizeof(dtype)`` bytes (N = element count) is auto-allocated
          when not provided; the PTO backend ignores an explicitly passed
          ``tmp`` and allocates its own internal scratch.
        - In-place use (``dst`` is the same buffer as ``src``) is supported on
          both backends: lowering reads ``src`` before writing ``dst``, and
          neither backend modifies ``src`` as a side effect.
        - Special values: sigmoid(0)=0.5, sigmoid(-inf)=0, sigmoid(inf)=1,
          sigmoid(nan)=nan.
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, buffer_extent = _handle_buffer_region(dst, "w")
        size = math.prod(buffer_extent)
    else:
        dst_ptr = dst.access_ptr("w")
        size = math.prod(dst.shape)

    if isinstance(src, BufferRegion):
        src_ptr, _ = _handle_buffer_region(src, "r")
    else:
        src_ptr = src.access_ptr("r")
    return _call_intrin_with_optional_tmp("sigmoid", [dst_ptr, src_ptr, size], 2, tmp)


def silu(dst: Buffer | BufferRegion, src: Buffer | BufferRegion):
    """Performs element-wise SiLU (Swish) activation: dst[i] = src[i] * sigmoid(src[i]).

    SiLU (Sigmoid Linear Unit) is also known as Swish activation function:
    dst[i] = src[i] / (1 + exp(-src[i])).

    Args:
        dst: The destination buffer where the result will be stored.
        src: The source buffer.

    Notes:
        - dst and src should have equal element counts (no runtime check;
          mismatched sizes produce undefined results).
        - Supported dtypes: float16, float32 (Ascend A2 / A3).
        - Operand addresses must be 32-byte aligned (hardware constraint).
        - In-place use (``dst`` is the same buffer as ``src``) is supported:
          the aliased source is transparently copied to a scratch UB buffer
          before the computation, since the final division needs the original
          source values after dst has been overwritten.
        - Neither backend modifies ``src`` as a side effect.
        - Special values follow IEEE semantics: silu(-inf)=nan, silu(inf)=inf,
          silu(nan)=nan.
    """
    if _is_aliased(dst, src):
        src = _make_alias_free_src(src)
    if isinstance(dst, BufferRegion):
        dst_ptr, buffer_extent = _handle_buffer_region(dst, "w")
        size = math.prod(buffer_extent)
    else:
        dst_ptr = dst.access_ptr("w")
        size = math.prod(dst.shape)

    if isinstance(src, BufferRegion):
        src_ptr, _ = _handle_buffer_region(src, "r")
    else:
        src_ptr = src.access_ptr("r")
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_silu"),
        dst_ptr,
        src_ptr,
        size,
    )


def ln(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise natural logarithm: `dst[i] = ln(src0[i])`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return unary_op(dst, src0, "ln")


def abs(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise absolute value: `dst[i] = abs(src0[i])`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return unary_op(dst, src0, "abs")


def reciprocal(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise reciprocal: `dst[i] = 1 / src0[i]`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - AscendC uses a hardware approximation (max relative error ~3e-3);
          PTO computes exactly via division and does not support in-place
          operation (dst aliasing src0).
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return unary_op(dst, src0, "reciprocal")


def sqrt(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise square root: `dst[i] = sqrt(src0[i])`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return unary_op(dst, src0, "sqrt")


def rsqrt(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise reciprocal square root: `dst[i] = 1 / sqrt(src0[i])`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - Uses a hardware approximation on both backends (max relative
          error ~3e-3).
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return unary_op(dst, src0, "rsqrt")


def relu(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise Rectified Linear Unit: `dst[i] = max(0, src0[i])`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return unary_op(dst, src0, "relu")


def bitwise_not(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion):
    """Performs element-wise bitwise NOT (inversion): dst = ~src0.

    Args:
        dst: The destination buffer.
        src0: The source buffer.

    Supported dtypes on A2/A3:
        - Ascend C: int16, uint16.
        - PTO: int8, uint8, int16, uint16.

    Physically contiguous BufferRegion slice operands are supported
    (full-width row ranges, single-row column ranges, and 1D ranges);
    non-contiguous regions (e.g. multi-row column slices such as
    buf[:, a:b]) are not.

    Note (Ascend C): for a full 2-D tile, the current Ascend C implementation
    requires each row's logical byte width to be a multiple of 32. For
    int16/uint16 (2 bytes per element) this means the tile inner dim must be a
    multiple of 16; a tile whose total byte size is 32-aligned but whose rows
    are not (e.g. a (64, 100) int16 tile) may compile and run yet return
    incorrect results. This is the current implementation's support scope,
    not a hardware limitation.
    """
    return unary_op(dst, src0, "bitwise_not")


def scalar_op(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    scalar_value: PrimExpr,
    op_tl: str,
):
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
        size_2 = math.prod(dst_extent)
    else:
        dst_ptr = dst.access_ptr("w")
        size_2 = math.prod(dst.shape)

    if isinstance(src0, BufferRegion):
        src0_ptr, src0_extent = _handle_buffer_region(src0, "r")
        size_0 = math.prod(src0_extent)
    else:
        src0_ptr = src0.access_ptr("r")
        size_0 = math.prod(src0.shape)

    assert size_0 == size_2, "size must be same"

    return tir.call_intrin(
        "handle",
        tir.op.Op.get(f"tl.ascend_{op_tl}"),
        dst_ptr,
        src0_ptr,
        scalar_value,
        size_0,
    )


def leaky_relu(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, scalar_value: PrimExpr):  # type: ignore  # noqa: F821
    """Performs element-wise Leaky ReLU: dst[i] = src0[i] if src0[i] >= 0 else src0[i] * scalar_value.

    Args:
        dst: The destination buffer; it may alias src0 (in-place).
        src0: The source, a buffer or a contiguous region of it.
        scalar_value: The negative slope coefficient.

    Notes:
        - dst and src0 must have equal element counts.
        - Supported dtypes: float16, float32.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    return scalar_op(dst, src0, scalar_value, "leaky_relu")


def axpy(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, scalar_value: PrimExpr):  # noqa: F821
    """Performs element-wise AXPY and updates the destination in place.

    For each element, computes:
    ``dst[i] = scalar_value * src0[i] + dst[i]``.

    Args:
        dst: The destination buffer or buffer region. It acts as both the
            accumulator input and output.
        src0: The source buffer or buffer region.
        scalar_value: The scalar multiplier, converted to the destination
            data type during code generation.

    Note:
        - Supports float16 and float32 on Ascend A2/A3.
        - The destination and source must have the same data type.
        - The destination and source must contain the same number of elements.
        - Operands must reside in Unified Buffer and satisfy its alignment
          requirements.
    """
    return scalar_op(dst, src0, scalar_value, "axpy")


def mul_add_dst(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
):
    """Performs element-wise multiply-add: dst = src0 * src1 + dst.

    This operation performs a fused multiply-add where src0 and src1 are multiplied,
    then added to the existing values in dst, with the result stored back in dst.

    Args:
        dst: The destination buffer (also acts as the accumulator input).
             Must be in UB (Unified Buffer) scope.
        src0: The first source buffer for multiplication.
        src1: The second source buffer for multiplication.

    Returns:
        A TVM intrinsic call that performs the MulAddDst operation.

    Note:
        - Supports data types: half, float (Atlas A2/A3)
        - Also supports: int16_t, uint16_t, int32_t, uint32_t (Atlas 200I/500 A2)
        - dst acts as both input (accumulator) and output
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "rw")
    else:
        dst_ptr = dst.access_ptr("rw")
        dst_extent = dst.shape

    if isinstance(src0, BufferRegion):
        src0_ptr, src0_extent = _handle_buffer_region(src0, "r")
    else:
        src0_ptr = src0.access_ptr("r")
        src0_extent = src0.shape

    if isinstance(src1, BufferRegion):
        src1_ptr, src1_extent = _handle_buffer_region(src1, "r")
    else:
        src1_ptr = src1.access_ptr("r")
        src1_extent = src1.shape

    size_dst = math.prod(dst_extent)
    size_src0 = math.prod(src0_extent)
    size_src1 = math.prod(src1_extent)

    assert size_dst == size_src0 == size_src1, "dst, src0, and src1 must have the same size"

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_mul_add_dst"),
        dst_ptr,
        src0_ptr,
        src1_ptr,
        size_dst,
    )


def bitwise_lshift(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, scalarValue: Buffer | BufferRegion | PrimExpr):  # noqa: F821
    """Performs element-wise bitwise left shift: dst = src0 << scalarValue.

    ``scalarValue`` may be either a scalar shift amount or a per-element
    shift-amount buffer (or a contiguous region of one). The scalar form
    lowers to ``TSHLS`` on the PTO backend and ``AscendC::ShiftLeft`` on the
    AscendC backend. The tensor form (per-element shift amounts) lowers to
    ``TSHL`` on the PTO backend and a device-side per-element loop on the
    AscendC backend (A2/A3 has no native tensor ``ShiftLeft``). Both forms
    support int16/uint16/int32/uint32.

    Args:
        dst: The destination buffer (UB).
        src0: The source buffer (UB).
        scalarValue: The number of bits to shift (scalar), or a per-element
            shift-amount buffer / buffer region. The tensor form must share
            ``src0``'s dtype and shape, and must also live in UB.

    Note:
        Shift amounts must be within ``[0, element-bit-width)`` for
        well-defined results. The tensor form's per-element shift amounts are
        runtime values: the compiler checks dtype and shape only, not the
        value range, and negative or out-of-range (>= bit width) shift amounts
        are not guaranteed to produce defined results.
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")
        dst_extent = dst.shape

    if isinstance(src0, BufferRegion):
        src0_ptr, src0_extent = _handle_buffer_region(src0, "r")
    else:
        src0_ptr = src0.access_ptr("r")
        src0_extent = src0.shape

    size_0 = math.prod(src0_extent)
    size_2 = math.prod(dst_extent)
    assert size_0 == size_2, "size must be same"

    if isinstance(scalarValue, (Buffer, BufferRegion)):
        # Tensor (per-element) shift-amount path. Lowered to PTO TSHL or an
        # AscendC device-side per-element implementation.
        if isinstance(dst, BufferRegion):
            _validate_binary_op_region(dst, "bitwise_lshift", "dst")
        if isinstance(src0, BufferRegion):
            _validate_binary_op_region(src0, "bitwise_lshift", "src0")
        if isinstance(scalarValue, BufferRegion):
            _validate_binary_op_region(scalarValue, "bitwise_lshift", "scalarValue")
            shift_ptr, shift_extent = _handle_buffer_region(scalarValue, "r")
        else:
            shift_ptr = scalarValue.access_ptr("r")
            shift_extent = scalarValue.shape

        assert size_0 == math.prod(shift_extent), "size must be same"
        if not (_shapes_equal(list(dst_extent), list(src0_extent)) and _shapes_equal(list(dst_extent), list(shift_extent))):
            raise ValueError(
                "T.tile.bitwise_lshift with a tensor shift amount requires dst, src0 and scalarValue to have identical shapes."
            )
        dst_dtype = DataType(_underlying_buffer(dst).dtype)
        src0_dtype = DataType(_underlying_buffer(src0).dtype)
        shift_dtype = DataType(_underlying_buffer(scalarValue).dtype)
        if not (dst_dtype == src0_dtype == shift_dtype):
            raise ValueError("T.tile.bitwise_lshift with a tensor shift amount requires dst, src0 and scalarValue to have the same dtype.")
        if dst_dtype not in (DataType("int16"), DataType("uint16"), DataType("int32"), DataType("uint32")):
            # Keep the tensor form consistent with the scalar form (AscendC
            # ShiftLeft and PTO TSHLS): only 16/32-bit signed/unsigned integers.
            # PTO TSHL itself also accepts int8/uint8, but the scalar form does
            # not, so those are rejected here for API consistency.
            raise ValueError(f"T.tile.bitwise_lshift supports int16/uint16/int32/uint32; got {dst_dtype}.")

        return tir.call_intrin(
            "handle",
            tir.op.Op.get("tl.ascend_bitwise_lshift"),
            dst_ptr,
            src0_ptr,
            shift_ptr,
            size_0,
        )

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_bitwise_lshifts"),
        dst_ptr,
        src0_ptr,
        scalarValue,
        size_0,
    )


def bitwise_rshift(dst: Buffer | BufferRegion, src0: Buffer | BufferRegion, scalarValue: PrimExpr):  # noqa: F821
    """Performs element-wise bitwise right shift: dst = src0 >> scalarValue.

    The shift is **arithmetic** for signed types (sign bit preserved) and
    **logical** for unsigned types (high bits filled with 0).

    Supported dtypes on A2/A3: int16, uint16, int32, uint32.

    Args:
        dst: The destination buffer (UB).
        src0: The source buffer (UB), must have the same size and dtype as dst.
        scalarValue: The number of bits to shift (scalar).
    """
    _supported = ("int16", "uint16", "int32", "uint32")
    dst_dtype = _underlying_buffer(dst).dtype
    src0_dtype = _underlying_buffer(src0).dtype
    if dst_dtype not in _supported or src0_dtype not in _supported:
        raise ValueError(
            "tilelang.language.bitwise_rshift supports only int16, uint16, int32, "
            f"uint32 data operands on Ascend A2/A3; got dst={dst_dtype}, src0={src0_dtype}."
        )

    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
        size_2 = math.prod(dst_extent)
    else:
        dst_ptr = dst.access_ptr("w")
        size_2 = math.prod(dst.shape)

    if isinstance(src0, BufferRegion):
        src0_ptr, src0_extent = _handle_buffer_region(src0, "r")
        size_0 = math.prod(src0_extent)
    else:
        src0_ptr = src0.access_ptr("r")
        size_0 = math.prod(src0.shape)

    assert size_0 == size_2, "size must be same"

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_bitwise_rshift"),
        dst_ptr,
        src0_ptr,
        scalarValue,
        size_0,
    )


@deprecated()
def bilinear_interpolation(
    dst: Buffer,
    src0: Buffer,
    src0_offset: Buffer,
    src1: Buffer,
    mask: PrimExpr,
    h_repeat: PrimExpr,
    repeat_mode: bool,
    dst_blk_stride: PrimExpr,
    v_r_offset: PrimExpr,
    v_repeat: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Run the deprecated bilinear API with an optional explicit tmp arena."""
    return _call_intrin_with_optional_tmp(
        "bilinear_interpolation",
        [
            dst.access_ptr("w"),
            src0.access_ptr("r"),
            src0_offset.access_ptr("r"),
            src1.access_ptr("r"),
            mask,
            h_repeat,
            repeat_mode,
            dst_blk_stride,
            v_r_offset,
            v_repeat,
        ],
        10,
        tmp,
    )


def _wholereduce(
    reduce_type: str,
    dst: Buffer,
    src: Buffer,
    mask: PrimExpr,
    repeattimes: PrimExpr,
    dstrepstride: PrimExpr,
    srcblkstride: PrimExpr,
    srcrepstride: PrimExpr,
    reduce_order: str = None,
):
    args = [
        dst.access_ptr("w"),
        src.access_ptr("r"),
        mask,
        repeattimes,
        dstrepstride,
        srcblkstride,
        srcrepstride,
    ]

    if reduce_order is not None:
        args.append(reduce_order)

    return tir.call_intrin("handle", tir.op.Op.get(f"tl.ascend_wholereduce{reduce_type}"), *args)


@deprecated()
def wholereducemax(
    dst: Buffer,
    src: Buffer,
    mask: PrimExpr,
    repeattimes: PrimExpr,
    dstrepstride: PrimExpr,
    srcblkstride: PrimExpr,
    srcrepstride: PrimExpr,
    ReduceOrder: str = "ORDER_VALUE_INDEX",
):
    """
    Warning:Currently, this implementation does not support pto target
    """
    return _wholereduce("max", dst, src, mask, repeattimes, dstrepstride, srcblkstride, srcrepstride, ReduceOrder)


@deprecated()
def wholereducemin(
    dst: Buffer,
    src: Buffer,
    mask: PrimExpr,
    repeattimes: PrimExpr,
    dstrepstride: PrimExpr,
    srcblkstride: PrimExpr,
    srcrepstride: PrimExpr,
    ReduceOrder: str = "ORDER_VALUE_INDEX",
):
    """
    Warning:Currently, this implementation does not support pto target
    """
    return _wholereduce("min", dst, src, mask, repeattimes, dstrepstride, srcblkstride, srcrepstride, ReduceOrder)


@deprecated()
def wholereducesum(
    dst: Buffer, src: Buffer, mask: PrimExpr, repeattimes: PrimExpr, dstrepstride: PrimExpr, srcblkstride: PrimExpr, srcrepstride: PrimExpr
):
    """
    Warning:Currently, this implementation does not support pto target
    """
    return _wholereduce("sum", dst, src, mask, repeattimes, dstrepstride, srcblkstride, srcrepstride)


def sort32(dst: Buffer, src0: Buffer, src1: Buffer):
    """Performs a specific 32-element block sorting operation.

    This intrinsic invokes the underlying implementation to sort data in groups
    of 32 elements.

    Args:
        dst: The destination buffer where the sorted results will be stored.
        src0: The first source buffer containing the data to be sorted.
        src1: The second source buffer (often used for indices or auxiliary data).
    """
    repeatTimes = math.prod(src0.shape) // 32
    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_sort32"),
        dst.access_ptr("w"),
        src0.access_ptr("r"),
        src1.access_ptr("r"),
        repeatTimes,
    )


def createvecindex(dst: Buffer, firstValue: PrimExpr):
    """Generates a vector index sequence.

    This intrinsic fills the destination buffer with a sequence of increasing
    indices starting from `firstValue` (e.g., firstValue, firstValue+1, ...).
    The total element count is derived from ``math.prod(dst.shape)``.

    Args:
        dst: The destination buffer to be filled with indices. Supports
            float32, int16, int32 on both ascendc and pto backends;
            float16 on ascendc only; uint16, uint32 on pto only.
        firstValue: The starting value of the index sequence. Data type
            should match dst's element type.

    Returns:
        tvm.tir.Call: A TIR intrinsic call to `tl.ascend_createvecindex`.
    """
    calCount = math.prod(dst.shape)

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_createvecindex"),
        f"CreateVecIndex<{_dtype(dst)}>",
        dst.access_ptr("w"),
        firstValue,
        calCount,
    )


# snake_case alias for createvecindex
def create_vec_index(dst: Buffer, first_value: PrimExpr):
    """snake_case alias for :func:`createvecindex`."""
    return createvecindex(dst, first_value)


def transpose(dst: Buffer, src: Buffer):
    """Performs a matrix transposition operation.

    This intrinsic invokes the underlying implementation to transpose the source
    buffer into the destination buffer.

    Args:
        dst: The destination buffer, shape [W, H].
        src: The source buffer to be transposed, shape [H, W].

    Note:
        H and W must satisfy 32-byte alignment (i.e., H * sizeof(dtype) and
        W * sizeof(dtype) must be multiples of 32). For B16 (half/int16/uint16)
        and B32 (float/int32/uint32), this means H and W must be multiples of
        16; for int8, multiples of 32. Supports B16 and B32 via hardware
        instruction; int8 and bfloat16 fall back to scalar implementation.
    """
    src_shape = list(src.shape)
    if len(src_shape) < 2:
        raise ValueError(f"transpose requires a 2D source buffer. Got shape: {src_shape}")

    if dst.data == src.data:
        raise ValueError("transpose does not support in-place operation (dst and src must be different buffers).")

    elem_bytes = DataType(src.dtype).bits // 8
    for axis_name, dim in [("H", src_shape[-2]), ("W", src_shape[-1])]:
        if isinstance(dim, tir.IntImm):
            val = dim.value
        elif isinstance(dim, int):
            val = dim
        else:
            raise ValueError(f"transpose requires src buffer with static shape (32-byte aligned). Found dynamic dimension: {dim}.")
        if val * elem_bytes % 32 != 0:
            raise ValueError(
                f"transpose requires both H and W to satisfy 32-byte alignment "
                f"(i.e., {axis_name} * sizeof({src.dtype}) must be a multiple of 32). "
                f"Got src shape {src_shape}, {axis_name} = {val}, sizeof({src.dtype}) = {elem_bytes}, "
                f"{val} * {elem_bytes} = {val * elem_bytes} is not a multiple of 32."
            )

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_transpose"),
        dst.access_ptr("w"),
        src.access_ptr("r"),
    )


def gather(
    dst: Buffer | BufferRegion,
    src: Buffer | BufferRegion,
    src_offset: Buffer | BufferRegion,
    src_base_addr: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """Performs a gather operation.

    This intrinsic gathers elements from the source buffer based on the provided
    offsets and a base address, storing the result in the destination buffer.
    Both ``src_base_addr`` and the values in ``src_offset`` are byte offsets;
    the effective element index is ``(src_base_addr + src_offset[i]) /
    elem_size``. The element count is derived from ``min(dst_size,
    offset_size)``.

    Args:
        dst: The destination buffer where the gathered data will be stored.
            Supports float16, float32, bfloat16, int16, uint16, int32, uint32
            on both ascendc and pto backends.
        src: The source buffer containing the data table. Must have the same
            dtype as dst.
        src_offset: The buffer containing offsets/indices for gathering.
            Must be uint32.
        src_base_addr: The base address offset to be added to the gather indices.
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Returns:
        tvm.tir.Call: A TIR intrinsic call to `tl.ascend_gather`.
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
        dst_size = math.prod(dst_extent)
    else:
        dst_ptr = dst.access_ptr("w")
        dst_size = math.prod(dst.shape)

    if isinstance(src, BufferRegion):
        src_ptr, _ = _handle_buffer_region(src, "r")
    else:
        src_ptr = src.access_ptr("r")

    if isinstance(src_offset, BufferRegion):
        src_offset_ptr, offset_extent = _handle_buffer_region(src_offset, "r")
        offset_size = math.prod(offset_extent)
    else:
        src_offset_ptr = src_offset.access_ptr("r")
        offset_size = math.prod(src_offset.shape)

    size = tir.min(dst_size, offset_size)

    return _call_intrin_with_optional_tmp(
        "gather",
        [dst_ptr, src_ptr, src_offset_ptr, src_base_addr, size],
        5,
        tmp,
    )


@deprecated()
def block_reduce_max(
    dst: Buffer,
    src: Buffer,
    repeat: PrimExpr,
    mask: PrimExpr,
    dstPepStride: PrimExpr,
    srcBlkStride: PrimExpr,
    srcRepStride: PrimExpr,
):
    """Performs a block-level reduction max operation.

    This intrinsic invokes the underlying implementation to find the maximum
    value within data blocks from the source buffer.

    Warning:Currently, this implementation does not support pto target

    Args:
        dst: The destination buffer where the results will be stored.
        src: The source buffer containing the data to be reduced.
        repeat: The number of iterations (repeats) to perform.
        mask: The mask parameter to control valid elements in the operation.
        dstPepStride: The stride between destination elements for consecutive repeats.
        srcBlkStride: The stride between source blocks within a single iteration.
        srcRepStride: The stride between source blocks for consecutive repeats.

    Returns:
        A TVM intrinsic call that performs the block reduce max operation.
    """
    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_block_reduce_max"),
        dst.access_ptr("w"),
        src.access_ptr("r"),
        repeat,
        mask,
        dstPepStride,
        srcBlkStride,
        srcRepStride,
    )


@deprecated()
def block_reduce_min(
    dst: Buffer,
    src: Buffer,
    repeat: PrimExpr,
    mask: PrimExpr,
    dstPepStride: PrimExpr,
    srcBlkStride: PrimExpr,
    srcRepStride: PrimExpr,
):
    """Performs a block-level reduction min operation.

    This intrinsic invokes the underlying implementation to find the minimum
    value within data blocks from the source buffer.

    Warning:Currently,this implementation does not support pto target

    Args:
        dst: The destination buffer where the results will be stored.
        src: The source buffer containing the data to be reduced.
        repeat: The number of iterations (repeats) to perform.
        mask: The mask parameter to control valid elements in the operation.
        dstPepStride: The stride between destination elements for consecutive repeats.
        srcBlkStride: The stride between source blocks within a single iteration.
        srcRepStride: The stride between source blocks for consecutive repeats.

    Returns:
        A TVM intrinsic call that performs the block reduce min operation.
    """
    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_block_reduce_min"),
        dst.access_ptr("w"),
        src.access_ptr("r"),
        repeat,
        mask,
        dstPepStride,
        srcBlkStride,
        srcRepStride,
    )


@deprecated()
def block_reduce_sum(
    dst: Buffer,
    src: Buffer,
    repeat: PrimExpr,
    mask: PrimExpr,
    dstPepStride: PrimExpr,
    srcBlkStride: PrimExpr,
    srcRepStride: PrimExpr,
):
    """Performs a block-level reduction sum operation.

    This intrinsic invokes the underlying implementation to calculate the sum
    of elements within data blocks from the source buffer.

    Warning:Currently,this implementation does not support pto target

    Args:
        dst: The destination buffer where the results will be stored.
        src: The source buffer containing the data to be reduced.
        repeat: The number of iterations (repeats) to perform.
        mask: The mask parameter to control valid elements in the operation.
        dstPepStride: The stride between destination elements for consecutive repeats.
        srcBlkStride: The stride between source blocks within a single iteration.
        srcRepStride: The stride between source blocks for consecutive repeats.

    Returns:
        A TVM intrinsic call that performs the block reduce sum operation.
    """
    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_block_reduce_sum"),
        dst.access_ptr("w"),
        src.access_ptr("r"),
        repeat,
        mask,
        dstPepStride,
        srcBlkStride,
        srcRepStride,
    )


def compare(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion | BufferLoad | PrimExpr,
    mode: str,  # noqa: F821, FA100
):
    """Generic dispatch function for element-wise comparison operations.

    This function compares elements between `src0` and `src1` according to the
    specified `mode` and stores the result in `dst` as bit-packed int8/uint8
    (``dst.bit[i] = (src0[i] <mode> src1[i]) ? 1 : 0``). It supports both
    tensor-tensor and tensor-scalar comparisons.

    Supports float16, float32, and int32 for ``src0``/``src1``. ``dst`` must be
    int8 or uint8. When ``src1`` is a scalar (float or PrimExpr), it is cast to
    ``src0``'s dtype internally. int32 only supports ``mode="EQ"``. The total
    bytes of ``src0`` (element_count × dtype_bytes) must be 256-byte aligned.

    Args:
        dst: The destination buffer (int8/uint8, bit-packed) where the comparison
            results will be stored.
        src0: The first source buffer. Supports float16, float32, int32.
        src1: The second source operand. It can be a Buffer (for element-wise
            tensor comparison) or a BufferLoad/PrimExpr/float (for tensor-scalar
            comparison). When scalar, dtype is cast to match src0.
        mode: The comparison mode string. Supported values:
            - "EQ": Equal to (==)
            - "NE": Not equal to (!=)
            - "GT": Greater than (>)
            - "GE": Greater than or equal to (>=)
            - "LT": Less than (<)
            - "LE": Less than or equal to (<=)

    Returns:
        A TVM intrinsic call that performs the comparison operation.
    """
    assert mode in ["EQ", "NE", "GT", "GE", "LT", "LE"]
    if isinstance(dst, BufferRegion):
        dst_ptr, _ = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")

    if isinstance(src0, BufferRegion):
        src0_ptr, src0_extent = _handle_buffer_region(src0, "r")
        size_0 = math.prod(src0_extent)
    else:
        src0_ptr = src0.access_ptr("r")
        size_0 = math.prod(src0.shape)

    dst_size = size_0

    if isinstance(src1, BufferLoad):
        buffer_1 = src1.buffer
        return T.call_intrin(
            "handle",
            tir.op.Op.get("tl.ascend_compare_scalar"),
            dst_ptr,
            src0_ptr,
            buffer_1.access_ptr("r"),
            _scalar_load_offset(src1),
            mode,
            dst_size,
        )
    elif isinstance(src1, (PrimExpr, float)):
        return T.call_intrin(
            "handle",
            tir.op.Op.get("tl.ascend_compare_scalar"),
            dst_ptr,
            src0_ptr,
            src1,
            mode,
            dst_size,
        )
    elif isinstance(src1, BufferRegion):
        src1_ptr, _ = _handle_buffer_region(src1, "r")
        return T.call_intrin(
            "handle",
            tir.op.Op.get("tl.ascend_compare"),
            dst_ptr,
            src0_ptr,
            src1_ptr,
            mode,
            dst_size,
        )
    else:
        return T.call_intrin(
            "handle",
            tir.op.Op.get("tl.ascend_compare"),
            dst_ptr,
            src0_ptr,
            src1.access_ptr("r"),
            mode,
            dst_size,
        )


def cast(dst: Buffer | BufferRegion, src: Buffer | BufferRegion, mode: str, count: PrimExpr):  # noqa: F821
    """Performs element-wise data type conversion with a specified rounding mode.

    Args:
        dst: The destination buffer where the result will be stored.
        src: The source buffer containing the input data.
        mode: The rounding mode string. Supported values include:
            - "CAST_NONE": No specific rounding.
            - "CAST_RINT": Round to the nearest integer.
            - "CAST_FLOOR": Round down (towards negative infinity).
            - "CAST_CEIL": Round up (towards positive infinity).
            - "CAST_ROUND": Round to the nearest integer, ties away from zero.
            - "CAST_TRUNC": Truncate (round towards zero).
            - "CAST_ODD": Round to the nearest odd integer.
        count: The number of elements to process.

    Returns:
        A TVM intrinsic call that performs the cast operation.
    """
    assert mode in [
        "CAST_NONE",
        "CAST_RINT",
        "CAST_FLOOR",
        "CAST_CEIL",
        "CAST_ROUND",
        "CAST_TRUNC",
        "CAST_ODD",
    ]

    if isinstance(dst, BufferRegion):
        dst_ptr, _ = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")

    if isinstance(src, BufferRegion):
        src_ptr, _ = _handle_buffer_region(src, "r")
    else:
        src_ptr = src.access_ptr("r")

    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_cast"),
        dst_ptr,
        src_ptr,
        mode,
        count,
    )


def sin(
    dst: Buffer | BufferRegion,
    src: Buffer | BufferRegion,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """Performs element-wise sine calculation: ``dst[i] = sin(src[i])``.

    Only supported on the Ascend C backend; the PTO backend rejects it at
    compile time.

    Args:
        dst: The destination buffer or buffer region.
        src: The source, a buffer or a contiguous region of it.
        tmp: Optional explicit UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Notes:
        - dst and src must have equal element counts.
        - Supported dtypes: float16, float32 only (Ascend A2 / A3); integer
          and bfloat16 dtypes fail at compile time.
        - Operand addresses must be 32-byte aligned (hardware constraint).
        - dst and src must not overlap.
        - ``tmp`` is optional; a temporary buffer is auto-allocated when not
          provided.
        - Special values follow IEEE semantics: sin(0)=0, sin(±inf)=nan,
          sin(nan)=nan. Inputs beyond the float16 range ([-65504, 65504])
          give approximation results without range reduction and are not
          guaranteed to match IEEE.
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
        size_2 = math.prod(dst_extent)
    else:
        dst_ptr = dst.access_ptr("w")
        size_2 = math.prod(dst.shape)

    if isinstance(src, BufferRegion):
        src_ptr, src_extent = _handle_buffer_region(src, "r")
        size_0 = math.prod(src_extent)
    else:
        src_ptr = src.access_ptr("r")
        size_0 = math.prod(src.shape)

    assert size_0 == size_2, "size must be same"

    return _call_intrin_with_optional_tmp("sin", [dst_ptr, src_ptr, size_0], 2, tmp)


def cos(
    dst: Buffer | BufferRegion,
    src: Buffer | BufferRegion,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """Performs element-wise cosine calculation: ``dst[i] = cos(src[i])``.

    Only supported on the Ascend C backend; the PTO backend rejects it at
    compile time.

    Args:
        dst: The destination buffer or buffer region.
        src: The source, a buffer or a contiguous region of it.
        tmp: Optional explicit UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Notes:
        - dst and src must have equal element counts.
        - Supported dtypes: float16, float32 only (Ascend A2 / A3); integer
          and bfloat16 dtypes fail at compile time.
        - Operand addresses must be 32-byte aligned (hardware constraint).
        - dst and src must not overlap.
        - ``tmp`` is optional; a temporary buffer is auto-allocated when not
          provided.
        - Special values follow IEEE semantics: cos(0)=1, cos(±inf)=nan,
          cos(nan)=nan. Inputs beyond the float16 range ([-65504, 65504])
          give approximation results without range reduction and are not
          guaranteed to match IEEE.
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_extent = _handle_buffer_region(dst, "w")
        size_2 = math.prod(dst_extent)
    else:
        dst_ptr = dst.access_ptr("w")
        size_2 = math.prod(dst.shape)

    if isinstance(src, BufferRegion):
        src_ptr, src_extent = _handle_buffer_region(src, "r")
        size_0 = math.prod(src_extent)
    else:
        src_ptr = src.access_ptr("r")
        size_0 = math.prod(src.shape)

    assert size_0 == size_2, "size must be same"

    return _call_intrin_with_optional_tmp("cos", [dst_ptr, src_ptr, size_0], 2, tmp)


# def clampMax(dst: Buffer, src: Buffer, tmp: Buffer, scalar_value: PrimExpr, count: PrimExpr):
#
#     return min(dst, src, scalar_value)
#
# def clampMin(dst: Buffer, src: Buffer, tmp: Buffer, scalar_value: PrimExpr, count: PrimExpr):
#
#     return max(dst, src, scalar_value)
#
def pow(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """Performs element-wise power: `dst[i] = src0[i] ** src1[i]`.

    Args:
        dst: The destination buffer; it may alias src0 (in-place) on both
            backends; aliasing src1 is supported on PTO for float16/float32
            and on AscendC for float16/int32.
        src0: The base, a buffer or a contiguous region of it.
        src1: The exponent, a buffer or a contiguous region of it.
        tmp: Optional complete UB scratch storage for the AscendC backend;
            its scalar dtype is reinterpreted by lowering and has no semantic
            meaning. When omitted, workspace is allocated automatically
            (ascendc: ``max(2*S, 1152)`` bytes for float16, ``max(2*S, 768)``
            for float32/int32, where ``S`` is the source byte size).

    Notes:
        - All operands must share the same dtype. Supported dtypes: float16,
          float32, and int32 on AscendC; float16 and float32 on PTO.
        - dst, src0, and src1 must have equal element counts, but the front
          end does not validate this: mismatched sizes run silently on
          ascendc (undefined results) and fail to compile on PTO.
        - On PTO, src0 is modified in place (its logarithm is written back)
          and negative bases, 0^0, or a NaN exponent yield NaN.
        - AscendC does not alter the source values during computation (they
          hold their input values when read; in-place aliasing overwrites
          the aliased buffer with the result as usual), follows IEEE
          semantics for special values, and computes in float32 internally,
          so float32 results are exact while int32 may be off by 1 for
          powers not exactly representable.
        - Operand addresses must be 32-byte aligned (hardware constraint).
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, _ = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")

    if isinstance(src0, BufferRegion):
        src0_ptr, _ = _handle_buffer_region(src0, "r")
    else:
        src0_ptr = src0.access_ptr("r")

    if isinstance(src1, BufferRegion):
        src1_ptr, _ = _handle_buffer_region(src1, "r")
    else:
        src1_ptr = src1.access_ptr("r")

    return _call_intrin_with_optional_tmp("pow", [dst_ptr, src0_ptr, src1_ptr], 3, tmp)


def bitwise_xor(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """Performs element-wise bitwise XOR operation: dst = src0 ^ src1.

    Args:
        dst: The destination buffer where the result will be stored.
        src0: The first source operand buffer.
        src1: The second source operand buffer. Scalar operands are unsupported.
        tmp: Optional one-dimensional UB scratch buffer. When omitted, the
            framework allocates the workspace automatically.

    Supported dtypes (front-end): int8, uint8, int16, uint16, int32, uint32.
    Backend/arch restrictions are enforced by the lowering: AscendC supports
    int16/uint16; PTO A2/A3 supports int8/uint8/int16/uint16; PTO A5 additionally
    supports int32/uint32, but only when ``tl.ascend_memory_planning`` is disabled
    (enabling it currently crashes OptimizeForTarget for int32/uint32).

    Returns:
        A TVM intrinsic call that performs the bitwise XOR operation.
    """
    _supported = ("int8", "uint8", "int16", "uint16", "int32", "uint32")
    # BufferRegion / vectorized accesses may surface a lane-suffixed dtype
    # (e.g. "int16x256"); compare against the scalar element type only.
    dst_dtype = _underlying_buffer(dst).dtype.split("x")[0]
    src0_dtype = _underlying_buffer(src0).dtype.split("x")[0]
    src1_dtype = _underlying_buffer(src1).dtype.split("x")[0]
    if dst_dtype not in _supported or src0_dtype not in _supported or src1_dtype not in _supported:
        raise ValueError(
            "tilelang.language.bitwise_xor: unsupported operand dtype "
            f"(dst={dst_dtype}, src0={src0_dtype}, src1={src1_dtype}); "
            "bitwise_xor requires integer operands (int8/uint8/int16/uint16/int32/uint32)."
        )

    if isinstance(dst, BufferRegion):
        dst_ptr, _ = _handle_buffer_region(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")

    if isinstance(src0, BufferRegion):
        src0_ptr, _ = _handle_buffer_region(src0, "r")
    else:
        src0_ptr = src0.access_ptr("r")

    if isinstance(src1, BufferRegion):
        src1_ptr, _ = _handle_buffer_region(src1, "r")
    else:
        src1_ptr = src1.access_ptr("r")

    return _call_intrin_with_optional_tmp("bitwise_xor", [dst_ptr, src0_ptr, src1_ptr], 3, tmp)


def clamp_max(
    out: Buffer | BufferRegion,
    buffer: Buffer | BufferRegion,
    scalar_value: PrimExpr,
    count: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """_summary_
    Clip tensor elements to no more than scalar_value, replace elements larger than scalar_value with scalar_value,
    keep original values for elements less than or equal to scalar_value

    Args:
        out: The destination buffer where the result will be stored.
        buffer: The first source operand buffer.
        scalar_value: The max scalar value
        count: The size of tensor out
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Returns:
        A TVM intrinsic call that performs the clamp_max operation.
    """
    if isinstance(out, BufferRegion):
        out_ptr, _ = _handle_buffer_region(out, "w")
    else:
        out_ptr = out.access_ptr("w")

    if isinstance(buffer, BufferRegion):
        buffer_ptr, _ = _handle_buffer_region(buffer, "r")
    else:
        buffer_ptr = buffer.access_ptr("r")

    return _call_intrin_with_optional_tmp(
        "clamp_max",
        [
            f"ClampMax<{_dtype(buffer)}>",
            out_ptr,
            buffer_ptr,
            scalar_value,
            count,
        ],
        3,
        tmp,
    )


def clamp_min(
    out: Buffer | BufferRegion,
    buffer: Buffer | BufferRegion,
    scalar_value: PrimExpr,
    count: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """
    Clip tensor elements to no less than v, replace elements smaller than scalar_value with scalar_value,
    keep original values for elements greater than or equal to scalar_value

    Args:
        out: The destination buffer where the result will be stored.
        buffer: The first source operand buffer.
        scalar_value: The min scalar value
        count: The size of tensor out
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Returns:
        A TVM intrinsic call that performs the clamp_min operation.
    """
    if isinstance(out, BufferRegion):
        out_ptr, _ = _handle_buffer_region(out, "w")
    else:
        out_ptr = out.access_ptr("w")

    if isinstance(buffer, BufferRegion):
        buffer_ptr, _ = _handle_buffer_region(buffer, "r")
    else:
        buffer_ptr = buffer.access_ptr("r")

    return _call_intrin_with_optional_tmp(
        "clamp_min",
        [
            f"ClampMin<{_dtype(buffer)}>",
            out_ptr,
            buffer_ptr,
            scalar_value,
            count,
        ],
        3,
        tmp,
    )


def _clamp_bound_arg(val):
    """Convert a clamp bound to the appropriate TIR argument.

    If *val* is a Buffer or BufferRegion, return its read access pointer so
    the codegen can detect a tensor bound (CallNode) vs a scalar bound
    (PrimExpr).  Otherwise return *val* unchanged.
    """
    if isinstance(val, BufferRegion):
        ptr, _ = _handle_buffer_region(val, "r")
        return ptr
    if isinstance(val, Buffer):
        return val.access_ptr("r")
    return val


def clamp(
    out: Buffer | BufferRegion,
    buffer: Buffer | BufferRegion,
    min_val: PrimExpr | Buffer | BufferRegion,
    max_val: PrimExpr | Buffer | BufferRegion,
    count: PrimExpr | None = None,
    *,
    tmp: Buffer | BufferRegion | None = None,
):  # noqa: F821
    """Clamp UB elements to the inclusive ``[min_val, max_val]`` range.

    ``out`` and ``buffer`` may be one- or two-dimensional UB buffers or
    contiguous buffer regions and may be the same object for an in-place
    operation. They must have matching shapes and dtypes. AscendC and PTO
    support float16, float32, int16, and int32. AscendC applies the operation
    to the first ``count`` elements; PTO currently requires ``count`` to equal
    the selected tile extent.

    ``min_val`` and ``max_val`` may be scalar expressions or UB buffers /
    buffer regions of the same dtype and element count as ``buffer``.

    Args:
        out: Destination UB buffer or contiguous buffer region.
        buffer: Source UB buffer or contiguous buffer region.
        min_val: Inclusive lower bound. May be a scalar expression convertible
            to ``buffer.dtype``, or a UB buffer / buffer region.
        max_val: Inclusive upper bound. May be a scalar expression convertible
            to ``buffer.dtype``, or a UB buffer / buffer region.
            This must be greater than or equal to ``min_val``.
        count: Number of leading elements to clamp. When omitted, the total
            element count of ``buffer`` is used. This must not exceed the
            number of accessible source or destination elements.
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.

    Returns:
        tvm.tir.Call: Intrinsic call for the selected Ascend backend.
    """
    if count is None:
        if isinstance(buffer, BufferRegion):
            count = math.prod(r.extent for r in buffer.region)
        else:
            count = math.prod(buffer.shape)
    if isinstance(out, BufferRegion):
        out_ptr, _ = _handle_buffer_region(out, "w")
    else:
        out_ptr = out.access_ptr("w")

    if isinstance(buffer, BufferRegion):
        buffer_ptr, _ = _handle_buffer_region(buffer, "r")
    else:
        buffer_ptr = buffer.access_ptr("r")

    min_arg = _clamp_bound_arg(min_val)
    max_arg = _clamp_bound_arg(max_val)

    return _call_intrin_with_optional_tmp(
        "clamp",
        [
            f"Clamp<{_dtype(buffer)}>",
            out_ptr,
            buffer_ptr,
            min_arg,
            max_arg,
            count,
        ],
        3,
        tmp,
    )


def round(
    out: Buffer | BufferRegion,
    buffer: Buffer | BufferRegion,
    count: PrimExpr | None = None,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Round floating-point elements to integral values using ties-to-even.

    ``out`` and ``buffer`` may be UB buffers or contiguous buffer regions and
    may alias for an in-place operation. They must have matching shapes and
    dtypes. When ``count`` is omitted, the selected regions must be compact and
    contiguous, and their common element count is inferred. AscendC supports
    float16 and float32; PTO currently supports float32 only. AscendC honors an
    explicit ``count`` as the number of leading elements to process, while PTO
    requires ``count`` to equal the selected tile extent.

    Args:
        out: Destination UB buffer or buffer region.
        buffer: Source UB buffer or buffer region.
        count: Optional number of leading elements to round. When omitted, the
            full selected extent is inferred. An explicit value must not exceed
            the number of accessible source or destination elements.
        tmp: Optional explicit UB scratch storage for the supported float16
            path. It must be a one-dimensional, static, contiguous fixed-width
            scalar buffer in ``shared.ub``, or an equivalent 32-byte-aligned
            buffer region. Its dtype is ignored and its storage is reinterpreted
            by byte address. When omitted, lowering allocates
            ``max(source access bytes, 256)`` bytes. Float32 paths use no
            workspace and elide this operand; PTO float16 is not yet supported.

    Returns:
        tvm.tir.Call: Intrinsic call for the selected Ascend backend.
    """
    infer_count = count is None

    def get_access_and_extent(value: Buffer | BufferRegion, mask: str):
        underlying = value.buffer if isinstance(value, BufferRegion) else value
        if infer_count and len(underlying.strides) != 0:
            raise ValueError("T.tile.round cannot infer count for a buffer with explicit strides; pass count explicitly.")
        if isinstance(value, BufferRegion):
            if infer_count:
                _validate_buffer_region_contiguity(value, require_flat_contiguous=True)
            ptr, extent = _handle_buffer_region(value, mask)
            return ptr, math.prod(extent)
        return value.access_ptr(mask), math.prod(value.shape)

    out_ptr, out_extent = get_access_and_extent(out, "w")
    buffer_ptr, buffer_extent = get_access_and_extent(buffer, "r")

    if infer_count:
        if not _const_equal(out_extent, buffer_extent):
            raise ValueError("T.tile.round requires matching source and destination extents when count is omitted; pass count explicitly.")
        count = buffer_extent
    else:
        # Validate the count against the logical extents up front, before any
        # vid-reduction splitting can divide it below a destination size and
        # slip a too-large count through the backend checks. Both sides must
        # be static before comparing: a symbolic PrimExpr must not be coerced
        # through a Python bool.
        count_int = _const_int(count)
        out_extent_int = _const_int(out_extent)
        buffer_extent_int = _const_int(buffer_extent)
        if (
            count_int is not None
            and out_extent_int is not None
            and buffer_extent_int is not None
            and (count_int > out_extent_int or count_int > buffer_extent_int)
        ):
            raise ValueError(
                "T.tile.round count must not exceed the number of accessible "
                f"source or destination elements; got count={count_int} for "
                f"source extent {buffer_extent_int} and destination extent "
                f"{out_extent_int}."
            )

    return _call_intrin_with_optional_tmp("round", [out_ptr, buffer_ptr, count], 2, tmp)


def broadcast(
    dst: Buffer | BufferRegion,
    src: Buffer | BufferRegion,
    axis: int | None = None,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Generates a TIR intrinsic call for the Ascend `Broadcast` operation.

    This function performs a broadcast copy from the source buffer (`src`) to the
    destination buffer (`dst`). It automatically infers the broadcasting axis
    based on the shapes of the input buffers, or uses the explicitly provided axis.
    Supports int8, uint8, int16, uint16, float16, bfloat16, float32, int32,
    uint32. Both ``dst`` and ``src`` must be in UB and have the same dtype.

    Args:
        dst: Destination buffer (must be in UB). Same dtype as ``src``.
        src: Source buffer (must be in UB). Same dtype as ``dst``.
        axis: Broadcasting axis (0 or 1). If None, auto-inferred from shapes.
        tmp: Optional complete target-specific scratch storage. It must be a
            one-dimensional, static, contiguous fixed-width scalar buffer in
            ``shared.ub``, or an equivalent 32-byte-aligned buffer region. Its
            dtype is ignored and lowering reinterprets the storage by byte address.
            Zero extent is allowed when the selected backend needs no
            workspace. PTO broadcast is such a path and omits the operand.

    Returns:
        tvm.tir.Call: Intrinsic call for AscendC Broadcast API.

    Raises:
        ValueError: If shapes are incompatible for broadcasting.
    """
    # --- 1. Extract pointers and shapes ---
    dst_ptr, dst_extent = _handle_buffer_region(dst, "w") if isinstance(dst, BufferRegion) else (dst.access_ptr("w"), dst.shape)
    src_ptr, src_extent = _handle_buffer_region(src, "r") if isinstance(src, BufferRegion) else (src.access_ptr("r"), src.shape)
    dtype = _dtype(src)
    # 3D to 2D conversion
    dst_extent = list(dst_extent)[-2:]
    src_extent = list(src_extent)[-2:]

    dst_dim, src_dim = len(dst_extent), len(src_extent)
    if dst_dim not in [1, 2] or src_dim not in [1, 2]:
        raise ValueError(f"Ascend Broadcast only supports 1D or 2D: dst_dim={dst_dim}, src_dim={src_dim}")

    # --- 2. Normalize 1D src to 2D ---
    if src_dim == 1 and dst_dim == 2:
        if axis == 0 or (axis is None and dst_extent[1] == src_extent[0]):
            src_extent, axis = [1, src_extent[0]], 0
        elif axis == 1 or (axis is None and dst_extent[0] == src_extent[0]):
            src_extent, axis = [src_extent[0], 1], 1
        else:
            raise ValueError(f"Cannot broadcast 1D src {src_extent} to 2D dst {dst_extent}, axis={axis}")
        src_dim = 2

    if src_dim != dst_dim:
        raise ValueError(f"Dimension mismatch: dst_dim={dst_dim} != src_dim={src_dim}")

    # --- 3. Auto-infer axis (2D case) ---
    if axis is None:
        if dst_dim == 2:
            if src_extent[0] == 1 and dst_extent[0] != 1:
                axis = 0
            elif src_extent[1] == 1 and dst_extent[1] != 1:
                axis = 1
            else:
                axis = 0  # No broadcast, default axis=0
        else:
            axis = 0  # 1D case

    # --- 4. Shape validation ---
    if dst_dim == 2:
        if axis not in [0, 1]:
            raise ValueError(f"axis must be 0 or 1, got {axis}")

        if src_extent[axis] == 1:
            # Broadcast case: validate non-broadcast dimension matches
            other_axis = 1 - axis
            if src_extent[other_axis] != dst_extent[other_axis]:
                raise ValueError(
                    f"Broadcast dimension mismatch: src[{other_axis}]={src_extent[other_axis]} "
                    f"!= dst[{other_axis}]={dst_extent[other_axis]}"
                )
        elif src_extent != dst_extent:
            # No broadcast: shapes must match exactly
            raise ValueError(f"Shapes must match when src[{axis}] != 1: src={src_extent}, dst={dst_extent}")
    elif dst_dim == 1:
        # 1D case: axis must be 0
        if axis != 0:
            raise ValueError(f"1D broadcast requires axis=0, got axis={axis}")
        # broadcast requires src[0] == 1, otherwise shapes must match
        if src_extent[0] != 1 and src_extent != dst_extent:
            raise ValueError(f"1D broadcast requires src[0]=1 or shapes must match: src={src_extent}, dst={dst_extent}")

    # --- 5. Generate TIR intrinsic call ---
    args = [
        f"Broadcast<{dtype}, {dst_dim}, {axis}, false>",
        dst_ptr,
        src_ptr,
    ]
    if tmp is not None:
        args.append(_get_tmp_arena_access_ptr("broadcast", tmp))
    args.extend([dst_dim, *dst_extent, *src_extent])

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_broadcast"),
        *args,
    )


def row_expand_mul(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs row-wise broadcast multiply: dst[i, j] = src0[i, j] * src1[i].

    This is a fused row-broadcast and multiply operation backed by the PTO
    TROWEXPANDMUL instruction.  Each element in src1 is broadcast across all
    columns of the corresponding row in src0.

    Args:
        dst: Destination buffer (UB, shape [rows, cols]).
        src0: Source data buffer (UB, shape [rows, cols]).
        src1: Per-row scalars. Accepts 1D [R] or 2D [1, R] (row vector);
              both are treated as R scalars matching dst rows.
        tmp: Optional temporary buffer for internal workspace.

    Returns:
        A TVM intrinsic call for the TROWEXPANDMUL operation.
    """
    if isinstance(dst, BufferRegion):
        dst_ptr, dst_shape = _handle_buffer_region_2d(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")
        dst_shape = list(dst.shape[-2:])

    if isinstance(src0, BufferRegion):
        src0_ptr, src0_shape = _handle_buffer_region_2d(src0, "r")
    else:
        src0_ptr = src0.access_ptr("r")
        src0_shape = list(src0.shape[-2:])

    if isinstance(src1, BufferRegion):
        src1_ptr, src1_nd_extent = _handle_buffer_region(src1, "r")
        src1_full_shape = [src1_nd_extent[-1]] if len(src1_nd_extent) >= 2 else src1_nd_extent
    else:
        src1_ptr = src1.access_ptr("r")
        src1_full_shape = list(src1.shape)

    if len(src1_full_shape) == 1:
        # 1D [R] → R per-row scalars
        src1_len = src1_full_shape[0]
    elif len(src1_full_shape) == 2:
        s0, s1 = src1_full_shape[-2], src1_full_shape[-1]
        if s0 == 1:
            src1_len = s1  # [1, R]
        elif s1 == 1:
            src1_len = s0  # [R, 1]
        else:
            raise ValueError(f"src1 must be 1D [R], [1, R], or [R, 1]; got {src1_full_shape}")
    else:
        raise ValueError(f"src1 must be 1D or 2D, got shape {src1_full_shape}")

    if len(dst_shape) != 2 or len(src0_shape) != 2:
        raise ValueError("row_expand_mul requires 2D buffers for dst and src0.")

    if dst_shape != src0_shape:
        raise ValueError(f"dst and src0 shapes must match: dst={dst_shape}, src0={src0_shape}")

    if src1_len != dst_shape[0]:
        raise ValueError(f"src1 scalar count must match dst rows: src1={src1_len}, dst[0]={dst_shape[0]}")

    dtype = _dtype(src0)
    args = [
        f"RowExpandMul<{dtype}>",
        dst_ptr,
        src0_ptr,
        src1_ptr,
    ]
    if tmp is not None:
        if isinstance(tmp, BufferRegion):
            tmp_ptr, _ = _handle_buffer_region(tmp, "rw")
        else:
            tmp_ptr = tmp.access_ptr("rw")
        args.append(tmp_ptr)

    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_row_expand_mul"),
        *args,
    )


def _buffer_load_to_buffer_region(load: BufferLoad) -> BufferRegion:
    """Convert a contiguous buffer load to an equivalent BufferRegion."""
    buf = load.buffer
    indices = []
    for idx in load.indices:
        if isinstance(idx, Ramp):
            base = idx.base
            stride = idx.stride
            lanes = idx.lanes
            if isinstance(stride, IntImm):
                stride_val = int(stride)
            else:
                stride_val = stride
            if isinstance(base, IntImm):
                base_val = int(base)
            else:
                base_val = base
            extent = (lanes - 1) * stride_val + 1
            indices.append(Range.from_min_extent(base_val, extent))
        elif isinstance(idx, IntImm):
            indices.append(Range.from_min_extent(int(idx), 1))
        else:
            indices.append(Range.from_min_extent(idx, 1))
    return BufferRegion(buf, indices)


def _normalize_buffer_arg(obj: Buffer | BufferRegion | BufferLoad) -> Buffer | BufferRegion:
    """Normalize Buffer / BufferRegion / BufferLoad into Buffer or BufferRegion."""
    if isinstance(obj, BufferLoad):
        return _buffer_load_to_buffer_region(obj)
    return obj


def _underlying_buffer(obj: Buffer | BufferRegion) -> Buffer:
    """Return the Buffer referenced by a Buffer or BufferRegion."""
    return obj.buffer if isinstance(obj, BufferRegion) else obj


def _get_folded_2d_access(
    obj: Buffer | BufferRegion,
    mask: str,
    *,
    require_flat_contiguous: bool = False,
):
    """Return an access pointer and a shape with all leading dimensions folded."""
    if isinstance(obj, BufferRegion):
        return _handle_buffer_region_2d(
            obj,
            mask,
            require_flat_contiguous=require_flat_contiguous,
        )
    return obj.access_ptr(mask), _fold_nd_shape_to_2d(obj.shape)


_ROW_EXPAND_BLOCK_BYTES = 32
_ROW_EXPAND_ROW_BYTES = 256
_ROW_EXPAND_MAX_ROWS = 248
_ROW_EXPAND_SUPPORTED_DTYPES = (DataType("float16"), DataType("float32"))


def _validate_row_expand_access_alignment(
    obj: Buffer | BufferRegion,
    *,
    elems_per_block: int,
    op_name: str,
    arg_name: str,
) -> None:
    """Require an access pointer aligned to one 32-byte vector block."""
    buffer = _underlying_buffer(obj)
    indices = [region.min for region in obj.region] if isinstance(obj, BufferRegion) else [0] * len(buffer.shape)
    element_offset = buffer.offset_of(indices)[0]
    if not _is_provably_divisible(element_offset, elems_per_block):
        requirement = f"a {_ROW_EXPAND_BLOCK_BYTES}-byte-aligned access offset"
        raise ValueError(f"{op_name} requires {requirement} for {arg_name}.")


def _row_expand_physical_stride_blocks(
    obj: Buffer | BufferRegion,
    *,
    elems_per_block: int,
    op_name: str,
    arg_name: str,
) -> int:
    """Validate one data operand's physical row layout."""
    buffer = _underlying_buffer(obj)
    physical_cols = _const_int(buffer.shape[-1]) if len(buffer.shape) > 0 else None
    if physical_cols is None:
        raise ValueError(f"{op_name} requires a static physical last dimension for {arg_name}.")
    if physical_cols % elems_per_block != 0:
        requirement = f"a physical row stride aligned to {_ROW_EXPAND_BLOCK_BYTES} bytes"
        raise ValueError(f"{op_name} requires {requirement} for {arg_name}; got {physical_cols} elements.")

    stride_blocks = physical_cols // elems_per_block
    if not 1 <= stride_blocks <= 255:
        raise ValueError(f"{op_name} requires {arg_name} physical row stride to fit 1..255 blocks; got {stride_blocks}.")

    _validate_row_expand_access_alignment(
        obj,
        elems_per_block=elems_per_block,
        op_name=op_name,
        arg_name=arg_name,
    )
    return stride_blocks


def _row_expand_src1_rows(
    shape,
    *,
    has_tmp: bool,
    elems_per_block: int,
    op_name: str,
):
    """Validate src1's physical layout and return its logical row count."""
    if not has_tmp:
        if len(shape) == 2 and _const_equal(shape[1], elems_per_block):
            return shape[0]
        requirement = f"packed src1 shape [R, {elems_per_block}] when tmp is omitted"
        raise ValueError(f"{op_name} requires {requirement}; got {shape}.")

    if len(shape) == 1:
        return shape[0]
    if len(shape) == 2:
        if _is_const_one(shape[0]):
            return shape[1]
        if _is_const_one(shape[1]):
            return shape[0]
    requirement = "scalar src1 shape [R], [1, R], or [R, 1] when tmp is provided"
    raise ValueError(f"{op_name} requires {requirement}; got {shape}.")


def _row_expand_binop_experiment(
    dst,
    src0,
    src1,
    tmp,
    op_name: str,
    ir_op_name: str,
):
    dst = _normalize_buffer_arg(dst)
    src0 = _normalize_buffer_arg(src0)
    src1 = _normalize_buffer_arg(src1)
    if tmp is not None:
        tmp = _normalize_buffer_arg(tmp)

    dst_ptr, dst_shape = _get_folded_2d_access(dst, "w")
    src0_ptr, src0_shape = _get_folded_2d_access(src0, "r")

    dst_buffer = _underlying_buffer(dst)
    src0_buffer = _underlying_buffer(src0)
    src1_buffer = _underlying_buffer(src1)
    dst_dtype = DataType(dst_buffer.dtype)
    src0_dtype = DataType(src0_buffer.dtype)
    src1_dtype = DataType(src1_buffer.dtype)
    if not (dst_dtype == src0_dtype == src1_dtype):
        mismatch = f"dst={dst_buffer.dtype}, src0={src0_buffer.dtype}, src1={src1_buffer.dtype}"
        raise ValueError(f"{op_name} requires matching operand dtypes: {mismatch}")
    if dst_dtype not in _ROW_EXPAND_SUPPORTED_DTYPES:
        raise ValueError(f"{op_name} supports only float16 and float32 operands; got {dst_buffer.dtype}.")

    if len(dst_shape) != 2 or len(src0_shape) != 2:
        raise ValueError(f"{op_name} requires 2D buffers for dst and src0.")
    if not _shapes_equal(dst_shape, src0_shape):
        raise ValueError(f"dst and src0 shapes must match: dst={dst_shape}, src0={src0_shape}")

    dtype_bits = dst_dtype.bits
    elems_per_block = _ROW_EXPAND_BLOCK_BYTES * 8 // dtype_bits

    expected_cols = _ROW_EXPAND_ROW_BYTES * 8 // dtype_bits
    if not _const_equal(dst_shape[1], expected_cols):
        requirement = f"a {_ROW_EXPAND_ROW_BYTES}-byte last dimension ({expected_cols} {dst_buffer.dtype} elements)"
        raise ValueError(f"{op_name} requires {requirement}, got {dst_shape[1]}.")

    rows = _const_int(dst_shape[0])
    if rows is None or rows < 8 or rows > _ROW_EXPAND_MAX_ROWS or rows % 8 != 0:
        requirement = f"a static row count in 8..{_ROW_EXPAND_MAX_ROWS}, divisible by 8"
        raise ValueError(f"{op_name} requires {requirement}; got {dst_shape[0]}.")

    dst_stride = _row_expand_physical_stride_blocks(
        dst,
        elems_per_block=elems_per_block,
        op_name=op_name,
        arg_name="dst",
    )
    src0_stride = _row_expand_physical_stride_blocks(
        src0,
        elems_per_block=elems_per_block,
        op_name=op_name,
        arg_name="src0",
    )
    if dst_stride != src0_stride:
        mismatch = f"dst={dst_stride}, src0={src0_stride} blocks"
        raise ValueError(f"{op_name} requires matching dst/src0 physical row strides: {mismatch}")

    src1_ptr, src1_shape = _get_folded_2d_access(
        src1,
        "r",
        require_flat_contiguous=True,
    )
    src1_rows = _row_expand_src1_rows(
        src1_shape,
        has_tmp=tmp is not None,
        elems_per_block=elems_per_block,
        op_name=op_name,
    )
    _validate_row_expand_access_alignment(
        src1,
        elems_per_block=elems_per_block,
        op_name=op_name,
        arg_name="src1",
    )
    if not _const_equal(src1_rows, dst_shape[0]):
        mismatch = f"src1={src1_rows}, dst[0]={dst_shape[0]}"
        raise ValueError(f"src1 scalar count must match dst rows: {mismatch}")

    tmp_ptr = None
    if tmp is not None:
        tmp_buffer = _underlying_buffer(tmp)
        if DataType(tmp_buffer.dtype) != dst_dtype:
            mismatch = f"tmp={tmp_buffer.dtype}, operands={dst_buffer.dtype}"
            raise ValueError(f"{op_name} requires matching tmp and operand dtypes: {mismatch}")
        tmp_ptr, tmp_shape = _get_folded_2d_access(
            tmp,
            "rw",
            require_flat_contiguous=True,
        )
        _validate_row_expand_access_alignment(
            tmp,
            elems_per_block=elems_per_block,
            op_name=op_name,
            arg_name="tmp",
        )
        tmp_size = math.prod(tmp_shape)
        expected_tmp_size = dst_shape[0] * elems_per_block
        if not _const_equal(tmp_size, expected_tmp_size):
            requirement = f"tmp must contain {expected_tmp_size} elements"
            raise ValueError(f"{op_name} {requirement}; got {tmp_size}.")

    dtype = _dtype(src0)
    args = [
        f"{op_name}<{dtype}>",
        dst_ptr,
        src0_ptr,
        src1_ptr,
    ]
    if tmp is not None:
        args.append(tmp_ptr)

    return tir.call_intrin(
        "handle",
        tir.op.Op.get(ir_op_name),
        *args,
    )


def row_expand_mul_experiment(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs row-wise broadcast multiply: dst[i,j] = src0[i,j] * src1[i].

    AscendC: brcb(src1→tmp) + mul_mask(dst, src0, tmp).
    PTO: TROWEXPANDMUL_row_vec(dst, src0, src1).

    Contiguous leading dimensions of dst/src0 are folded into 8..248 rows in
    multiples of 8; each row is 256 bytes. Their physical row strides must
    match, and row windows are 32-byte aligned. Without tmp, src1 contains one
    packed 32-byte block per row with the scalar replicated across its lanes.
    With tmp, src1 is scalar-linear and tmp supplies those packed blocks.
    """
    return _row_expand_binop_experiment(
        dst,
        src0,
        src1,
        tmp,
        "RowExpandMulExperiment",
        "tl.ascend_row_expand_mul_experiment",
    )


def row_expand_sub_experiment(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs row-wise broadcast subtract: dst[i,j] = src0[i,j] - src1[i].

    AscendC: brcb(src1→tmp) + sub_mask(dst, src0, tmp).
    PTO: TROWEXPANDSUB_row_vec(dst, src0, src1).

    Contiguous leading dimensions of dst/src0 are folded into 8..248 rows in
    multiples of 8; each row is 256 bytes. Their physical row strides must
    match, and row windows are 32-byte aligned. Without tmp, src1 contains one
    packed 32-byte block per row with the scalar replicated across its lanes.
    With tmp, src1 is scalar-linear and tmp supplies those packed blocks.
    """
    return _row_expand_binop_experiment(
        dst,
        src0,
        src1,
        tmp,
        "RowExpandSubExperiment",
        "tl.ascend_row_expand_sub_experiment",
    )


def row_expand_div_experiment(
    dst: Buffer | BufferRegion,
    src0: Buffer | BufferRegion,
    src1: Buffer | BufferRegion,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs row-wise broadcast divide: dst[i,j] = src0[i,j] / src1[i].

    AscendC: brcb(src1→tmp) + div_mask(dst, src0, tmp).
    PTO: TROWEXPANDDIV_row_vec(dst, src0, src1).

    Contiguous leading dimensions of dst/src0 are folded into 8..248 rows in
    multiples of 8; each row is 256 bytes. Their physical row strides must
    match, and row windows are 32-byte aligned. Without tmp, src1 contains one
    packed 32-byte block per row with the scalar replicated across its lanes.
    With tmp, src1 is scalar-linear and tmp supplies those packed blocks.
    """
    return _row_expand_binop_experiment(
        dst,
        src0,
        src1,
        tmp,
        "RowExpandDivExperiment",
        "tl.ascend_row_expand_div_experiment",
    )


def exp_experiment(dst, src):
    """Strided masked exp over a 64-column (fp32) chunk of a wider N-strided buffer.

    Exps ``dst[i, 0:64] = exp(src[i, 0:64])`` for every row in one call, striding by
    the buffer's physical column count (read from the declaration by
    ExpExperimentCodegen) so it touches just the valid window of an [M, N]-strided
    score buffer without compaction. Callers loop 64-column chunks over the valid
    window (same shape row_expand_sub_experiment expects). Unary mirror of the
    experiment row-ops: emits ``tl::ascend::exp_mask<dtype>(dst, src, ...)``.

    Args:
        dst: Destination [rows, chunk_cols] buffer region (chunk_cols = 64 for fp32).
        src: Source buffer region of matching shape (may equal dst for in-place exp).
    """
    dst = _normalize_buffer_arg(dst)
    src = _normalize_buffer_arg(src)

    if isinstance(dst, BufferRegion):
        dst_ptr, dst_shape = _handle_buffer_region_2d(dst, "w")
    else:
        dst_ptr = dst.access_ptr("w")
        dst_shape = list(dst.shape[-2:])

    if isinstance(src, BufferRegion):
        src_ptr, src_shape = _handle_buffer_region_2d(src, "r")
    else:
        src_ptr = src.access_ptr("r")
        src_shape = list(src.shape[-2:])

    if len(dst_shape) != 2 or len(src_shape) != 2:
        raise ValueError("exp_experiment requires 2D buffers for dst and src.")
    if not _shapes_equal(dst_shape, src_shape):
        raise ValueError(f"dst and src shapes must match: dst={dst_shape}, src={src_shape}")

    dtype = _dtype(src)
    if dtype not in ("float16", "half", "float32", "float"):
        raise ValueError(f"exp_experiment only supports float16 or float32, got {dtype}")
    expected_chunk = 128 if dtype in ("float16", "half") else 64
    if not _const_equal(dst_shape[1], expected_chunk):
        raise ValueError(
            f"exp_experiment requires the chunk size (last dimension) to be exactly {expected_chunk} for {dtype}, but got {dst_shape[1]}."
        )
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_exp_experiment"),
        f"exp_mask<{dtype}>",
        dst_ptr,
        src_ptr,
    )


def sub_experiment(dst: Buffer, src0: Buffer, src1: Buffer, count: PrimExpr):
    """Performs element-wise subtraction(with count function): dst = src0 - src1.

    Args:
        dst: The destination buffer where the result will be stored.
        src0: The base buffer.
        src1: The exponent buffer.
        count: The number of elements to process.
    """

    size_0 = math.prod(src0.shape)
    size_1 = math.prod(src1.shape)
    size_2 = math.prod(dst.shape)
    assert size_0 == size_1 == size_2, "size must be same"

    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_sub_experiment"),
        dst.access_ptr("w"),
        src0.access_ptr("r"),
        src1.access_ptr("r"),
        count,
    )


def abs_experiment(dst: Buffer, src: Buffer, count: PrimExpr):
    """Performs element-wise absolute value(with count function): dst = abs(src0).

    Args:
        dst: The destination buffer where the result will be stored.
        src: The base buffer.
        count: The number of elements to process.
    """

    size_0 = math.prod(src.shape)
    size_2 = math.prod(dst.shape)
    assert size_0 == size_2, "size must be same"

    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_abs_experiment"),
        dst.access_ptr("w"),
        src.access_ptr("r"),
        count,
    )


def mins_experiment(dst: Buffer, src: Buffer, scalarValue: PrimExpr, count: PrimExpr):
    """Performs comparison of each element in the tensor with a scalar.

    Args:
        dst: The destination buffer where the result will be stored.
        src: The base buffer.
        scalarValue: The scalar for comparison.
        count: The number of elements to process.
    """
    size_0 = math.prod(src.shape)
    size_2 = math.prod(dst.shape)
    assert size_0 == size_2, "size must be same"

    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_mins_experiment"),
        dst.access_ptr("w"),
        src.access_ptr("r"),
        scalarValue,
        count,
    )


def reduce_sum_experiment(
    dst: Buffer,
    src: Buffer,
    count: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs summation of all input data.

    Args:
        dst: The destination buffer where the result will be stored.
        src: The base buffer.
        count: The number of elements to process.
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.
    """

    return _call_intrin_with_optional_tmp(
        "reducesum_experiment",
        [dst.access_ptr("w"), src.access_ptr("r"), count],
        2,
        tmp,
    )


def reduce_sum_mask_experiment(
    dst: Buffer,
    src: Buffer,
    mask: PrimExpr,
    repeatTime: PrimExpr,
    srcRepStride: PrimExpr,
    *,
    tmp: Buffer | BufferRegion | None = None,
):
    """Performs summation of all input data(High-dimensional tensor slicing and computation).

    Args:
        dst: The destination buffer where the result will be stored.
        src: The base buffer.
        mask: Used to control the elements participating in the computation within each iteration.
        repeatTime: Number of iterations.
        srcRepStride: The address step size of the source operand between adjacent iterations.
        tmp: Optional complete UB scratch storage. Its scalar dtype is
            reinterpreted by lowering and has no semantic meaning.
    """

    return _call_intrin_with_optional_tmp(
        "reducesum_mask_experiment",
        [dst.access_ptr("w"), src.access_ptr("r"), mask, repeatTime, srcRepStride],
        2,
        tmp,
    )


def gathermask_experiment(
    dst: Buffer, src0: Buffer, src1Pattern: Buffer, reduceMode: bool, mask: PrimExpr, GatherMaskParams: list[int], rsvdCnt: PrimExpr
):
    """Performs a gather mask operation(User-defined mode).

    This intrinsic invokes the underlying implementation to perform a gather mask
    operation based on the source data and the specified count.

    Args:
        dst: The destination buffer where the result will be stored.
        src0: The source buffer containing the input data.
        src1Pattern: Selects elements from the source operand according to the binary values
                     corresponding to the user-defined input Tensor values and writes them to the destination operand.
        reduceMode: Used to select the mask parameter mode:
                    - "False": Normal mode.
                    - "True": Counter mode.
        mask: Used to control the elements participating in the computation within each iteration.
        GatherMaskParams: A data structure that controls the address step size of operands:
                    - "src0BlockStride": Used to set the address step size between different DataBlocks of src0 in the same iteration, in units of DataBlock.
                    - "repeatTime": Number of iterations.
                    - "src0RepeatStride": Used to set the address step size of src0 between adjacent iterations, in units of DataBlock.
                    - "src1RepeatStride": Used to set the address step size of src1 between adjacent iterations, in units of DataBlock.
        rsvdCnt: The count of elements retained after filtering by this instruction, corresponding to the number of valid elements in dstLocal.
    """

    src0BlockStride = GatherMaskParams[0]
    repeatTime = GatherMaskParams[1]
    src0RepeatStride = GatherMaskParams[2]
    src1RepeatStride = GatherMaskParams[3]
    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_gather_mask_experiment"),
        f"GatherMask_experiment<{_dtype(dst)}>",
        dst.access_ptr("w"),
        src0.access_ptr("r"),
        src1Pattern.access_ptr("r"),
        reduceMode,
        mask,
        src0BlockStride,
        repeatTime,
        src0RepeatStride,
        src1RepeatStride,
        rsvdCnt,
    )


def fill_experiment(
    dst: Buffer, value: PrimExpr, mask: list[int], repeatTimes: PrimExpr, dstBlockStride: PrimExpr, dstRepeatStride: PrimExpr
):
    """Fill a buffer or buffer region with a specified value(High-dimensional tensor slicing and computation).

    Args:
        dst: Either a TVM buffer or buffer region to be filled.
        value: The value to fill the buffer with.
        mask: Used to control the elements participating in the computation within each iteration.
        repeatTime: Number of iterations.
        dstBlockStride: Address stride between different DataBlocks for the vector destination operand within a single iteration.
        dstRepeatStride: Address stride of the same DataBlock for the vector destination operand between adjacent iterations.
    """

    mask0 = mask[0]
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_fill_experiment"),
        f"Fill_experiment<{_dtype(dst)}>",
        dst.access_ptr("w"),
        value,
        mask0,
        repeatTimes,
        dstBlockStride,
        dstRepeatStride,
    )


def sum_experiment(dst: Buffer, src: Buffer, sumParams: list[int]):
    """Sum elements along the last dimension (high-level API).

    Args:
        dst: The destination buffer where the result will be stored.
        src: The base buffer.
        outter: Get the sum of elements over the last dimension.
        inner: Represents the number of padded elements along the inner axis of the input data,
               inner * sizeof(T) must be an integer multiple of 32 bytes.
        n: Represents the actual number of elements along the inner axis of the input data.
    """

    outter = sumParams[0]
    inner = sumParams[1]
    n = sumParams[2]
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_sum_experiment"),
        f"Sum_experiment<{_dtype(dst)}>",
        dst.access_ptr("w"),
        src.access_ptr("r"),
        outter,
        inner,
        n,
    )


def datacachecleanandinvalid_experiment(dst: Buffer, CacheLine: str, DcciDst: str):
    return T.call_intrin(
        "handle",
        tir.op.Op.get("tl.ascend_datacachecleanandinvalid_experiment"),
        f"AscendC::DataCacheCleanAndInvalid<{_dtype(dst)}, AscendC::CacheLine::{CacheLine}, AscendC::DcciDst::{DcciDst}>",
        dst.access_ptr("w"),
    )
