// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file tl/op/ascend.cc
 *
 * Define ascend-related operators.
 */

#include "ascend.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <tuple>
#include <vector>

#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/op_attr_types.h>

#include "builtin.h"

namespace tvm {
namespace tl {

using namespace tir;

#define TIR_DEFINE_TL_BUILTIN(OpName)                                          \
  const Op &OpName() {                                                         \
    static const Op &op = Op::Get("tl." #OpName);                              \
    return op;                                                                 \
  }                                                                            \
  TVM_REGISTER_OP("tl." #OpName)                                               \
      .set_attr<TScriptPrinterName>("TScriptPrinterName", #OpName)

AscendCopy::AscendCopy(Array<PrimExpr> args, BufferMap vmap) : args_(args) {
  Array<Range> rgs[2];
  Buffer bf[2];
  Array<PrimExpr> ets[2];
  transposeL1 = 0;
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    ets[i] = region.GetExtents();
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  if (args.size() >= 3) {
    enRelu = args[2].as<Bool>().value();
  }
  if (args.size() >= 4) {
    transposeL1 = args[3].as<Bool>().value();
  }
  if (args.size() >= 5) {
    padValue = args[4];
  } else {
    padValue = Integer(0);
  }
  // Handle tmp parameter: check if it's a valid region (not IntImm(0) marker)
  if (args.size() >= 6) {
    auto tmp_expr = args[5];
    // Check if tmp is a Call (valid region) or IntImm (none marker)
    if (auto *tmp_call = tmp_expr.as<CallNode>()) {
      auto tmp_region = RegionOp(tmp_call->args, vmap);
      this->tmp = tmp_region.GetBuffer();
      this->tmp_range = tmp_region.GetRanges();
      this->tmp_extents = tmp_region.GetExtents();
    }
    // If tmp_expr is IntImm(0), leave tmp as undefined (default)
  }
  // Optional trailing runtime arguments for the kernel-driven cube path. All
  // default to 0, which reproduces the previous behaviour exactly: unitFlag 0
  // is a standalone fixpipe, and realK/realN 0 mean "take the extent from the
  // destination L0 buffer".
  unitFlag = Integer(0);
  realK = Integer(0);
  realN = Integer(0);
  if (args.size() >= 7) {
    unitFlag = args[6];
  }
  if (args.size() >= 8) {
    realK = args[7];
  }
  if (args.size() >= 9) {
    realN = args[8];
  }
  if (args.size() >= 10) {
    // A negative (or -0.0) scale smears 1s into the deq register's control
    // bits (catlass sign-extends the fp32 bits); reject constants early.
    if (const auto *scale_imm = args[9].as<FloatImmNode>()) {
      ICHECK(std::isfinite(scale_imm->value) && !std::signbit(scale_imm->value))
          << "copy scale must be a finite value >= 0 (unsigned-saturating "
             "quantized epilogue)";
    }
    deqScale = args[9];
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);
  std::tie(this->src_extents, this->dst_extents) = std::tie(ets[0], ets[1]);
}

AscendAtomicAdd::AscendAtomicAdd(Array<PrimExpr> args, BufferMap vmap)
    : args_(args) {
  ICHECK_EQ(args.size(), 2U) << "tl.ascend_atomic_add expects dst and src";

  auto dst_call = args[0].as<CallNode>();
  auto src_call = args[1].as<CallNode>();
  ICHECK(dst_call) << "tl.ascend_atomic_add dst must be a tl.region call";
  ICHECK(src_call) << "tl.ascend_atomic_add src must be a tl.region call";

  auto dst_region = RegionOp(dst_call->args, vmap);
  auto src_region = RegionOp(src_call->args, vmap);
  ICHECK(dst_region.GetAccessMask() & 2)
      << "tl.ascend_atomic_add dst region must be writable";
  ICHECK(src_region.GetAccessMask() & 1)
      << "tl.ascend_atomic_add src region must be readable";

  this->dst = dst_region.GetBuffer();
  this->src = src_region.GetBuffer();
  this->dst_range = dst_region.GetRanges();
  this->src_range = src_region.GetRanges();
  this->dst_extents = dst_region.GetExtents();
  this->src_extents = src_region.GetExtents();
}

Stmt AscendCopy::Lower(const LowerArgs &T, arith::Analyzer *analyzer) const {
  auto get_dtype = [](const Buffer &buf) -> std::string {
    auto dtype = buf->dtype;
    if (dtype.is_float16()) {
      return "half";
    } else if (dtype.is_float() && dtype.bits() == 32) {
      return "float";
    } else if (dtype.is_int() && dtype.bits() == 4) {
      return "AscendC::int4b_t";
    } else if (dtype.is_int() && dtype.bits() == 8) {
      return "int8_t";
    } else if (dtype.is_int() && dtype.bits() == 16) {
      return "int16_t";
    } else if (dtype.is_int() && dtype.bits() == 32) {
      return "int";
    } else if (dtype.is_int() && dtype.bits() == 64) {
      return "int64_t";
    } else if (dtype.is_uint() && dtype.bits() == 8) {
      return "uint8_t";
    } else if (dtype.is_uint() && dtype.bits() == 16) {
      return "uint16_t";
    } else if (dtype.is_uint() && dtype.bits() == 32) {
      return "uint32_t";
    } else if (dtype.is_uint() && dtype.bits() == 64) {
      return "uint64_t";
    } else if (dtype.is_bfloat16()) {
      return "bfloat16_t";
    } else if (dtype.is_float8_e4m3fn()) {
      return "float8_e4m3_t";
    } else if (dtype.is_float8_e5m2()) {
      return "float8_e5m2_t";
    }
    LOG(FATAL) << "Unsupported data type: " << dtype;
    return "";
  };

  auto compute_strideN = [](const Buffer &buf,
                            const Array<PrimExpr> &extents) -> PrimExpr {
    // The GM copy is emitted as a 2D DMA: blockCount rows (the second-to-last
    // active dim, i.e. the highest dim below the last whose extent != 1) by
    // blockLen columns (the last dim), with one uniform stride between
    // consecutive rows. That stride is the product of every buffer dim below
    // the row dim, so extent-1 dims sitting under the row dim must be folded
    // into it (e.g. Query[cid, m:m+BM, n2, g*D:(g+1)*D] folds the scalar n2
    // dim into the stride). But when every leading extent is 1 -- a row slice
    // like C2[row, 0:N] -- the row dim is the second-to-last dim itself
    // (blockCount = 1) and the stride is just the last buffer dim: folding the
    // leading dims in would return the whole buffer size as the stride and
    // corrupt the DMA (issue #1263).
    PrimExpr strideN = buf->shape[buf->shape.size() - 1];
    PrimExpr folded = Integer(1);
    bool has_row_dim = false;
    for (int i = static_cast<int>(extents.size()) - 2; i >= 0; --i) {
      auto *extent = extents[i].as<IntImmNode>();
      if (!extent || extent->value != 1) {
        has_row_dim = true;
        break;
      }
      folded = folded * buf->shape[i];
    }
    if (has_row_dim) {
      strideN = strideN * folded;
    }
    return strideN;
  };

  auto compute_blocklen = [](const Buffer &buf,
                             const Array<PrimExpr> &extents) -> PrimExpr {
    PrimExpr res = buf->shape[buf->shape.size() - 2];
    auto ext_size = extents.size();
    if (ext_size > 1 && extents[ext_size - 2]->IsInstance<IntImmNode>() &&
        res->IsInstance<IntImmNode>()) {
      auto extent =
          static_cast<int>(extents[ext_size - 2].as<IntImmNode>()->value);
      auto shape = static_cast<int>(res.as<IntImmNode>()->value);
      res = shape < extent ? res : extents[ext_size - 2];
    }

    return res;
  };

  auto build_indices = [](const Array<Range> &range) -> Array<PrimExpr> {
    Array<PrimExpr> indices;
    for (size_t i = 0; i < range.size(); i++) {
      indices.push_back(range[i]->min);
    }
    return indices;
  };

  auto compute_valid_extent = [](PrimExpr min_val, PrimExpr extent,
                                 PrimExpr shape) -> PrimExpr {
    PrimExpr remaining = shape - min_val;
    if (remaining.dtype().lanes() > 1) {
      return extent;
    }
    return Select(remaining >= extent, extent,
                  Select(remaining > 0, remaining, 0));
  };

  auto find_active_dim_indices =
      [](const Array<PrimExpr> &extents) -> std::vector<int> {
    std::vector<int> active_indices;
    int size = static_cast<int>(extents.size());

    // Traverse from 0 to size-1, find dimensions where extent != 1
    for (int i = 0; i < size; ++i) {
      if (auto *int_imm = extents[i].as<IntImmNode>()) {
        if (int_imm->value != 1) {
          active_indices.push_back(i);
        }
      } else {
        active_indices.push_back(i);
      }
    }

    // The last dimension must always be included in the result
    if (size >= 1 &&
        (active_indices.empty() || active_indices.back() != size - 1)) {
      active_indices.push_back(size - 1);
    }

    // Special: If extents.size() >= 2 and active_indices.size() == 1,
    // insert size-2 at the second-to-last position
    if (size >= 2 && active_indices.size() == 1) {
      active_indices.insert(active_indices.begin(), size - 2);
    }

    return active_indices;
  };

  // A region with more than two active dims (e.g. a 3D block copy) must be
  // flattened into the 2D (rows x cols) DMA rectangle the copy helpers
  // model. Without the fold the leading dims were silently dropped and the
  // DMA copied only the last-2-dims rectangle, leaving most of the
  // destination uninitialized.
  //
  // The flatten is guarded by conditions on the intermediate (row) dims:
  //   1. Every active row dim except the outermost fully AND legally spans
  //      its group (dims up to and including the next active dim): its
  //      extent equals the group span AND its range starts at the group
  //      base (min == 0), so consecutive row starts keep a constant pitch
  //      and the flattened plane is contiguous. The min check matters for
  //      out-of-bounds regions whose extent still equals the full span
  //      (e.g. A[0:16, 1:5, :] over a size-4 dim): extent-only checking
  //      would fold that into a single contiguous DMA whose bursts walk
  //      across the neighboring groups and past the end of the buffer.
  //   2. On the UB side that pitch must equal the last dim. The UB burst
  //      pitch is not a free parameter: it is derived from the dstN/srcN
  //      template, which is built from the last-dim extent/shape. A
  //      singleton dim with shape > 1 between the last row dim and the col
  //      dim (e.g. shape (T, 4, 2, 8) with region [16, 4, 1, 8]: physical
  //      row pitch 2*8 = 16, not 8) therefore makes the fold
  //      unrepresentable -- the DMA would write rows at the wrong offsets.
  //      The GM side needs no such check: its pitch rides the free strideN
  //      argument, which already folds those singleton shapes.
  struct FoldedRegion {
    bool foldable = false;
    // Row count with the outermost dim tail-clamped (runtime expr).
    PrimExpr valid_rows;
    // Full (unclamped) row count of the region, for compile-time templates.
    PrimExpr full_rows;
  };

  auto fold_leading_row_dims = [&](const Buffer &buf,
                                   const Array<Range> &ranges,
                                   const Array<PrimExpr> &extents,
                                   const std::vector<int> &active,
                                   FoldedRegion &res) {
    if (active.size() < 3) {
      return;
    }
    // Active row dims: active[0 .. m-2] (outermost first), col:
    // active[m-1]. A uniform burst pitch requires, for each j in
    // [0, m-3]:
    //   extents[active[j+1]] == prod(buf->shape[active[j]+1 ..
    //   active[j+1]])
    // (the intermediate active dim fully spans its group), and every
    // dim inside the group must start at its base (min == 0) so the
    // folded plane is the contiguous group span and not a shifted
    // window over it.
    for (size_t j = 0; j + 2 < active.size(); ++j) {
      int lead = active[j];
      int mid = active[j + 1];
      PrimExpr group = Integer(1);
      for (int q = lead + 1; q <= mid; ++q) {
        group = group * buf->shape[q];
      }
      if (!analyzer->CanProveEqual(extents[mid], group)) {
        return;
      }
      for (int q = lead + 1; q <= mid; ++q) {
        if (!analyzer->CanProveEqual(ranges[q]->min, 0)) {
          return;
        }
      }
    }
    // Condition 2 above: on the UB side, the dims between the last row
    // dim and the col dim must all be physically trivial (shape 1) --
    // they sit inside the burst pitch, which the last-dim-bound
    // template cannot widen.
    if (buf.scope() == "shared.ub") {
      PrimExpr tail_gap = Integer(1);
      for (int q = active[active.size() - 2] + 1; q < active.back(); ++q) {
        tail_gap = tail_gap * buf->shape[q];
      }
      if (!analyzer->CanProveEqual(tail_gap, 1)) {
        return;
      }
    }
    // The outermost dim may be a tail block (clamp it); the intermediate
    // dims are full, so their extents fold in as-is.
    // Keep the tail clamp explicit: the memory planner can prove its
    // finite bound even after the inner row dimensions are multiplied in.
    PrimExpr remaining = buf->shape[active[0]] - ranges[active[0]]->min;
    PrimExpr rows = Min(Max(remaining, Integer(0)), ranges[active[0]]->extent);
    PrimExpr full_rows = ranges[active[0]]->extent;
    for (size_t j = 1; j + 1 < active.size(); ++j) {
      rows = rows * extents[active[j]];
      full_rows = full_rows * extents[active[j]];
    }
    res.foldable = true;
    res.valid_rows = analyzer->Simplify(rows);
    res.full_rows = analyzer->Simplify(full_rows);
  };

  std::vector<int> src_active = find_active_dim_indices(src_extents);
  std::vector<int> dst_active = find_active_dim_indices(dst_extents);
  FoldedRegion src_fold, dst_fold;
  fold_leading_row_dims(src, src_range, src_extents, src_active, src_fold);
  fold_leading_row_dims(dst, dst_range, dst_extents, dst_active, dst_fold);
  // The fold commits the DMA to the flattened row count on BOTH sides, so
  // it is all-or-nothing: only fold when each side's region folds (the GM
  // side supplies uniformly pitched rows via strideN; the UB side must
  // additionally be tail-gap free). A mismatch -- e.g. a clean GM region
  // landing in a differently shaped UB buffer -- falls back to the
  // unfolded 2D form instead of half-folding.
  bool fold_copy = src_fold.foldable && dst_fold.foldable;

  struct CopyConfig {
    bool needs_strideN = false;
    bool l0c2gm = false;
    bool gm2l1 = false;
    bool l12l0 = false;
    bool print_gm_layout = false;
    bool print_src_layout = false;
    bool print_dst_layout = false;
    bool print_ub = false;
    bool l0_dst_split = false;
    bool virtual_channel = false;
    bool gm2ub = false;
    bool ub2gm = false;
    bool ub2ub = false;
  } config;

  std::stringstream ss;
  ss << "tl::ascend::";
  PrimExpr strideN;

  if (src.scope() == "global" && dst.scope() == "shared.l1") {
    ss << "copy_gm_to_l1";
    config.gm2l1 = true;
  } else if (src.scope() == "shared.l1" && dst.scope() == "wmma.matrix_a") {
    ss << "copy_l1_to_l0a";
    // config.print_src_layout = true;
    config.l12l0 = true;
    config.l0_dst_split = true;
  } else if (src.scope() == "shared.l1" && dst.scope() == "wmma.matrix_b") {
    ss << "copy_l1_to_l0b";
    // config.print_src_layout = true;
    config.l12l0 = true;
    config.l0_dst_split = true;
  } else if (src.scope() == "wmma.accumulator" && dst.scope() == "global") {
    if (deqScale.defined()) {
      ss << "copy_l0c_to_gm_quant";
    } else {
      ss << "copy_l0c_to_gm";
    }
    config.l0c2gm = true;
    config.print_gm_layout = true;
  } else if (src.scope() == "shared.ub" || dst.scope() == "shared.ub") {
    config.print_ub = true;

    if (src.scope() == "global") {
      config.gm2ub = true;
      strideN = compute_strideN(src, src_extents);
      config.needs_strideN = true;

      ss << "copy_gm_to_ub<";
      ss << get_dtype(src) << ", ";
      // The column dim is a COMPILE-TIME template arg. A runtime inner-extent
      // slice (dynamic width, e.g. a softmax's actual window tw_a < buffer
      // width) would put a non-const expr in the template -> invalid C++ ("use
      // of undeclared identifier"). Use the buffer's compile-time shape for the
      // template; the runtime width is already carried by the maskShapeN
      // function arg (validCol_dst). A const extent stays byte-identical (==
      // shape for a full copy, or the const slice width), so every existing
      // caller is unchanged -- only the previously-uncompilable runtime-slice
      // case changes.
      PrimExpr gm2ub_tmpl_n = dst_extents[dst->shape.size() - 1];
      if (!gm2ub_tmpl_n->IsInstance<IntImmNode>()) {
        gm2ub_tmpl_n = dst->shape[dst->shape.size() - 1];
        // The shape fallback must itself be a compile-time constant; a buffer
        // declared with a dynamic inner dim would still emit a non-const
        // template arg (the invalid-C++ case above), so fail early and clearly.
        ICHECK(gm2ub_tmpl_n->IsInstance<IntImmNode>())
            << "copy_gm_to_ub: the inner (column) dimension of the destination "
               "buffer shape must be a compile-time constant, but got "
            << gm2ub_tmpl_n;
      }
      ss << gm2ub_tmpl_n;
      if (dst->shape.size() > 1) {
        // For a folded >2D region the DMA tile is the flattened (rows, cols)
        // plane, so the template row count (the Duplicate pad size and the
        // default maskShapeM) is the folded row product, not the buffer's
        // second-to-last dim. Fall back to the 2D blocklen when the product
        // is not a compile-time constant.
        if (fold_copy && dst_fold.full_rows->IsInstance<IntImmNode>()) {
          ss << ", " << dst_fold.full_rows;
        } else {
          ss << ", " << compute_blocklen(dst, dst_extents);
        }
      }
      ss << ">";
    } else if (dst.scope() == "global") {
      config.ub2gm = true;
      strideN = compute_strideN(dst, dst_extents);
      config.needs_strideN = true;

      ss << "copy_ub_to_gm<";
      ss << get_dtype(dst) << ", ";
      // See copy_gm_to_ub above: a runtime inner-extent must use the buffer's
      // compile-time shape for the template col dim (runtime width is carried
      // by the maskShapeN function arg); const extents are byte-identical.
      PrimExpr ub2gm_tmpl_n = src_extents[src->shape.size() - 1];
      if (!ub2gm_tmpl_n->IsInstance<IntImmNode>()) {
        ub2gm_tmpl_n = src->shape[src->shape.size() - 1];
        // See copy_gm_to_ub: the shape fallback must itself be compile-time.
        ICHECK(ub2gm_tmpl_n->IsInstance<IntImmNode>())
            << "copy_ub_to_gm: the inner (column) dimension of the source "
               "buffer shape must be a compile-time constant, but got "
            << ub2gm_tmpl_n;
      }
      // A folded >2D out-copy is by construction a whole-block DMA tile, so
      // the UB source was loaded by copy_gm_to_ub and its rows sit on the
      // MTE 32B-slot layout, not the compact pitch the helper's flat form
      // (upstream #1795) assumes: reading such a tile as one contiguous
      // slab mixes the slot padding into the data (a fp16 (16, 4, 8) block
      // round-trips with only row 0 intact). Widen the template col dim to
      // the 32B-aligned physical pitch in that case: srcN != maskShapeN
      // then breaks the helper's packed test and routes the copy to the
      // classic multi-burst, whose slot stepping matches the loading DMA.
      // The emitted DMA is byte-identical to the unfolded multi-burst
      // (srcStride stays 0), and 32B-multiple rows are a no-op, so only
      // sub-32B-row folded copies change behavior. Unfolded copies are
      // left to the helper's own packed heuristic: their source may be
      // V-pipe compact (the #1682 family the flat form exists for), which
      // the lowering cannot distinguish from MTE-slot here.
      if (fold_copy) {
        auto *n_imm = ub2gm_tmpl_n.as<IntImmNode>();
        int bits = src->dtype.bits();
        int64_t width_bits = n_imm->value * bits;
        if (width_bits % 256 != 0) {
          int64_t padded_bits = (width_bits + 255) / 256 * 256;
          ub2gm_tmpl_n = Integer(padded_bits / bits);
        }
      }
      ss << ub2gm_tmpl_n;
      if (src->shape.size() > 1) {
        // See copy_gm_to_ub above: a folded >2D region uses the flattened
        // row product as the template row count. (srcM is only the default
        // for the explicitly-passed maskShapeM, so this stays cosmetic for
        // full copies.)
        if (fold_copy && src_fold.full_rows->IsInstance<IntImmNode>()) {
          ss << ", " << src_fold.full_rows;
        } else {
          ss << ", " << compute_blocklen(src, src_extents);
        }
      }
      ss << ">";
    } else if (dst.scope() == "shared.l1") {
      config.virtual_channel = true;
      ss << "copy_ub_to_l1<";
      ss << get_dtype(dst) << ", ";
      ss << src_extents[src->shape.size() - 1];
      if (src->shape.size() > 1) {
        ss << ", " << compute_blocklen(src, src_extents);
      }
      ss << ">";
    } else if (src.scope() == "wmma.accumulator") {
      config.virtual_channel = true;
      ss << "copy_l0c_to_ub<";
      ss << get_dtype(src) << ", " << get_dtype(dst) << ", ";
      ss << "layout::RowMajor, "; // In "ub -> gm -> l1" path, gm is
                                  // always row major
      ss << src->shape[src->shape.size() - 2] << ", "
         << src->shape[src->shape.size() - 1];
      ss << ", " << enRelu << ">";
    } else {
      PrimExpr len = 1;
      for (auto &shape : dst_extents) {
        len *= shape;
      }
      ss << "copy_ub_to_ub<" << get_dtype(dst) << ", " << get_dtype(src) << ", "
         << len << ">";
      config.ub2ub = true;
    }
  } else {
    LOG(FATAL) << "Unsupported scope: src = " << src.scope()
               << ", dst = " << dst.scope();
  }

  // The scale is a Fixpipe-side knob; reject it on any other scope pair
  // rather than silently dropping it.
  if (deqScale.defined() && !config.l0c2gm) {
    LOG(FATAL) << "scale is only supported on wmma.accumulator -> global "
                  "copies, got src = "
               << src.scope() << ", dst = " << dst.scope();
  }

  if (!config.print_ub) {
    ss << "<" << get_dtype(src) << ", ";

    if (config.l0c2gm) {
      ss << get_dtype(dst) << ", ";
    }

    if (config.print_gm_layout) {
      ss << (T.layout_map.count(src) ? T.layout_map[src]->AscendLayoutStr()
                                     : "layout::RowMajor")
         << ", ";
    }

    if (config.print_src_layout) {
      ICHECK(T.layout_map.count(src))
          << "Layout map does not contain source buffer: " << src->name;
      ss << T.layout_map[src]->AscendLayoutStr() << ", ";
    } else if (config.print_dst_layout) {
      ICHECK(T.layout_map.count(dst))
          << "Layout map does not contain destination buffer: " << dst->name;
      ss << T.layout_map[dst]->AscendLayoutStr() << ", ";
    }

    int src_ndim = src->shape.size(), dst_ndim = dst->shape.size();

    if (dst.scope() == "global") {
      ss << src->shape[src_ndim - 2] << ", " << src->shape[src_ndim - 1];
      if (config.l0c2gm) {
        ss << ", " << enRelu;
      }
      ss << ">";
    } else if (src.scope() == "global") {
      ss << dst->shape[dst_ndim - 2] << ", " << dst->shape[dst_ndim - 1] << ">";
    } else {
      ss << src->shape[src_ndim - 2] << ", " << src->shape[src_ndim - 1];
      if (config.l12l0) {
        transposeL1 == 0 ? ss << ", false" << ">" : ss << ", true" << ">";
      }
      // ss << src->shape[src_ndim - 2] << ", " << src->shape[src_ndim - 1] <<
      // ", "
      //    << dst->shape[dst_ndim - 2] << ", " << dst->shape[dst_ndim - 1] <<
      //    ">";
    }
  }

  auto src_indices = build_indices(src_range);
  auto dst_indices = build_indices(dst_range);

  auto src_new_indices = T.layout_map.count(src)
                             ? T.layout_map[src]->Forward(src_indices)
                             : src_indices;
  auto dst_new_indices = T.layout_map.count(dst)
                             ? T.layout_map[dst]->Forward(dst_indices)
                             : dst_indices;

  auto src_new_buffer = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;
  auto dst_new_buffer = T.buffer_remap.count(dst) ? T.buffer_remap[dst] : dst;

  PrimExpr src_len = 1;
  for (auto &shape : src_extents) {
    src_len *= shape;
  }

  PrimExpr dst_len = 1;
  for (auto &shape : dst_extents) {
    dst_len *= shape;
  }

  auto src_ptr = src_new_buffer.access_ptr(
      1, src_new_buffer->dtype, 1,
      src_new_buffer.OffsetOf(src_new_indices).back(), src_len);
  auto dst_ptr = dst_new_buffer.access_ptr(
      2, dst_new_buffer->dtype, 1,
      dst_new_buffer.OffsetOf(dst_new_indices).back(), dst_len);

  PrimExpr tmp_ptr;
  if (tmp.defined()) {
    auto tmp_new_indices =
        T.layout_map.count(tmp)
            ? T.layout_map[tmp]->Forward(build_indices(tmp_range))
            : build_indices(tmp_range);
    auto tmp_new_buffer = T.buffer_remap.count(tmp) ? T.buffer_remap[tmp] : tmp;
    PrimExpr tmp_len = 1;
    for (auto &shape : tmp_extents) {
      tmp_len *= shape;
    }
    tmp_ptr = tmp_new_buffer.access_ptr(
        3, tmp_new_buffer->dtype, 1,
        tmp_new_buffer.OffsetOf(tmp_new_indices).back(), tmp_len);
  }

  PrimExpr validRow_src, validCol_src, validRow_dst, validCol_dst;

  // src: compute validRow and validCol using active dimension indices
  if (src_active.size() >= 2) {
    int row_idx = src_active[src_active.size() - 2];
    int col_idx = src_active.back();
    validRow_src =
        compute_valid_extent(src_range[row_idx]->min,
                             src_range[row_idx]->extent, src->shape[row_idx]);
    validCol_src =
        compute_valid_extent(src_range[col_idx]->min,
                             src_range[col_idx]->extent, src->shape[col_idx]);
    // Fold the leading active dims into the row count (see
    // fold_leading_row_dims); valid_rows already includes the row_idx dim.
    // Gated on fold_copy: both sides must fold, see the comment there.
    if (fold_copy) {
      validRow_src = src_fold.valid_rows;
    }
  } else if (src_active.size() == 1) {
    int col_idx = src_active[0];
    validRow_src = Integer(1);
    validCol_src =
        compute_valid_extent(src_range[col_idx]->min,
                             src_range[col_idx]->extent, src->shape[col_idx]);
  } else {
    validRow_src = 0;
    validCol_src = 0;
  }

  // dst: compute validRow and validCol using active dimension indices
  if (dst_active.size() >= 2) {
    int row_idx = dst_active[dst_active.size() - 2];
    int col_idx = dst_active.back();
    validRow_dst =
        compute_valid_extent(dst_range[row_idx]->min,
                             dst_range[row_idx]->extent, dst->shape[row_idx]);
    validCol_dst =
        compute_valid_extent(dst_range[col_idx]->min,
                             dst_range[col_idx]->extent, dst->shape[col_idx]);
    // Fold the leading active dims into the row count (see
    // fold_leading_row_dims); valid_rows already includes the row_idx dim.
    // Gated on fold_copy: both sides must fold, see the comment there.
    if (fold_copy) {
      validRow_dst = dst_fold.valid_rows;
    }
  } else if (dst_active.size() == 1) {
    int col_idx = dst_active[0];
    validRow_dst = Integer(1);
    validCol_dst =
        compute_valid_extent(dst_range[col_idx]->min,
                             dst_range[col_idx]->extent, dst->shape[col_idx]);
  } else {
    validRow_dst = 0;
    validCol_dst = 0;
  }

  // A one-dimensional UB tile denotes compact logical elements, including
  // when its producer is a GM column DMA. Materialize DMA row slots in
  // separate storage in both directions; otherwise a column load leaves
  // values at 0, 32B, ... while the following computation/store reads 0, 1, ...
  // . Multidimensional UB tiles retain their existing row-slot convention.
  const String target_model =
      T.target->GetAttr<String>("model").value_or(String(""));
  const bool compact_column_store = config.ub2gm && src->shape.size() == 1 &&
                                    dst_active.size() == 2 &&
                                    is_one(dst_extents.back());
  const bool compact_column_load = config.gm2ub && dst->shape.size() == 1 &&
                                   src_active.size() == 2 &&
                                   is_one(src_extents.back());
  if ((compact_column_store || compact_column_load) &&
      !analyzer->CanProve(
          (compact_column_load ? dst_extents[0] : src_extents[0]) <=
          Integer(1))) {
    ICHECK(src->dtype == dst->dtype)
        << "column copy: compact column copies require matching dtypes, got "
        << src->dtype << " -> " << dst->dtype;
  }
  if ((compact_column_store || compact_column_load) &&
      !analyzer->CanProve(
          (compact_column_load ? dst_extents[0] : src_extents[0]) <=
          Integer(1)) &&
      (target_model == "ascendc" || target_model == "auto")) {
    const Buffer &compact = compact_column_load ? dst : src;
    const Buffer &compact_new =
        compact_column_load ? dst_new_buffer : src_new_buffer;
    const PrimExpr compact_extent =
        compact_column_load ? dst_extents[0] : src_extents[0];
    const PrimExpr column_extent = compact_column_load
                                       ? src_extents[src_active[0]]
                                       : dst_extents[dst_active[0]];
    ICHECK(analyzer->CanProve(compact_extent == column_extent))
        << "column copy: a compact 1D UB and a GM column must have "
           "the same logical extent";
    ICHECK(src->dtype == dst->dtype)
        << "column copy: compact column copies require matching dtypes";
    const DataType dtype = src->dtype;
    const bool supported_dtype =
        dtype.lanes() == 1 &&
        ((dtype.bits() == 16 && (dtype.is_int() || dtype.is_uint() ||
                                 dtype.is_float16() || dtype.is_bfloat16())) ||
         (dtype.bits() == 32 &&
          (dtype.is_int() || dtype.is_uint() || dtype.is_float())));
    ICHECK(supported_dtype)
        << "column copy: compact strided column copies support 16-bit and "
           "32-bit integer/floating-point elements, but got "
        << dtype;
    ICHECK(compact_new->shape.size() == 1 &&
           (compact_new->strides.empty() ||
            (compact_new->strides.size() == 1 &&
             analyzer->CanProve(compact_new->strides[0] == Integer(1)))))
        << "column copy: compact column copies require a contiguous 1D UB "
           "layout";
    const auto *capacity = compact->shape[0].as<IntImmNode>();
    ICHECK(capacity && capacity->value > 0)
        << "column copy: compact column copies require a positive static "
           "UB capacity";
    const auto extent_bound = analyzer->const_int_bound(compact_extent);
    int64_t max_rows = std::max<int64_t>(
        1, std::min(capacity->value, extent_bound->max_value));
    ICHECK_LE(max_rows, 4095)
        << "column copy: compact column copies support at most 4095 rows "
           "per tile (the DMA block-count limit)";
    const int64_t row_elements = 256 / dtype.bits();
    Buffer packed =
        decl_buffer({Integer(max_rows), Integer(row_elements)}, dtype,
                    T.FreshBufferName("copy_column_ub"), "shared.ub");
    PrimExpr valid_cols = compact_column_load ? validCol_src : validCol_dst;
    PrimExpr valid_rows = analyzer->Simplify(
        Max(Integer(0),
            Select(valid_cols > Integer(0),
                   compact_column_load ? Min(validRow_src, validCol_dst)
                                       : Min(validRow_dst, validCol_src),
                   Integer(0))));
    Array<PrimExpr> first_args;
    Array<PrimExpr> second_args;
    std::ostringstream copy_name;
    if (compact_column_load) {
      copy_name << "tl::ascend::copy_gm_to_ub<" << get_dtype(src) << ", "
                << row_elements << ", " << max_rows << ">";
      PrimExpr pad_val = padValue;
      if (pad_val.dtype() != dtype) {
        pad_val = Cast(dtype, pad_val);
      }
      first_args = {StringImm(copy_name.str()),
                    src_ptr,
                    packed.access_ptr(2),
                    strideN,
                    valid_rows,
                    valid_cols,
                    pad_val,
                    Integer(max_rows),
                    Integer(row_elements)};
      // Pass an aligned base and a separate logical offset: a slice can begin
      // inside a 32B block, and unpack must preserve the preceding lanes.
      PrimExpr dst_offset = dst_new_buffer.OffsetOf(dst_new_indices).back();
      second_args = {StringImm("tl::ascend::copy_ub_column_unpack<" +
                               get_dtype(dst) + ">"),
                     packed.access_ptr(1), dst_new_buffer.access_ptr(2),
                     analyzer->Simplify(
                         Max(Integer(0), Min(validCol_dst, Integer(max_rows)))),
                     dst_offset};
    } else {
      first_args = {
          StringImm("tl::ascend::copy_ub_column_pack<" + get_dtype(src) + ">"),
          src_ptr, packed.access_ptr(2), valid_rows};
      copy_name << "tl::ascend::copy_ub_to_gm<" << get_dtype(dst) << ", "
                << row_elements << ", " << max_rows << ">";
      second_args = {StringImm(copy_name.str()),
                     packed.access_ptr(1),
                     dst_ptr,
                     strideN,
                     valid_rows,
                     valid_cols,
                     Integer(max_rows),
                     Integer(row_elements)};
    }
    auto sync_all = []() {
      return Evaluate(
          Call(DataType::Handle(), ascend_pipe_barrier(), {StringImm("ALL")}));
    };
    // Also cover manual-sync kernels: wait for DMA before scalar reads,
    // Duplicate before consumers, and the consumer before scratch reuse.
    // DataCopyPad remains an ordinary unconditional helper call; do not mix
    // GM scalar stores and DMA under a runtime branch.
    Stmt body = SeqStmt(
        {sync_all(),
         Evaluate(Call(DataType::Handle(), builtin::call_extern(), first_args)),
         sync_all(),
         Evaluate(
             Call(DataType::Handle(), builtin::call_extern(), second_args)),
         sync_all()});
    return Allocate(packed->data, packed->dtype, packed->shape, const_true(),
                    body);
  }

  // Mixed-dtype GM <-> UB cast-on-copy: hardware MTE2/MTE3 DMA moves raw bytes
  // without type conversion. Stage through a temporary same-dtype UB buffer and
  // cast via copy_ub_to_ub so both AscendC and PTO lower cleanly (#1923).
  if ((config.gm2ub || config.ub2gm) && src->dtype != dst->dtype) {
    auto is_supported_direct_cast = [&target_model](DataType s,
                                                    DataType d) -> bool {
      if (s.lanes() != 1 || d.lanes() != 1) {
        return false;
      }
      const DataType f16 = DataType::Float(16);
      const DataType bf16 = DataType::BFloat(16);
      const DataType f32 = DataType::Float(32);
      const DataType i8 = DataType::Int(8);
      const DataType u8 = DataType::UInt(8);
      const DataType i16 = DataType::Int(16);
      const DataType i32 = DataType::Int(32);
      const DataType i64 = DataType::Int(64);
      if (target_model == "pto" && (s == i64 || d == i64)) {
        return false;
      }
      // Matches dav-c220 hardware vconv pairs (excluding int32->f16 which
      // requires an explicit deq_scale and sub-byte int4).
      return (s == f16 && d == f32) || (s == f32 && d == f16) ||
             (s == bf16 && d == f32) || (s == f32 && d == bf16) ||
             (s == i32 && d == f32) || (s == f32 && d == i32) ||
             (s == i16 && d == f32) || (s == f32 && d == i16) ||
             (s == i64 && d == f32) || (s == f32 && d == i64) ||
             (s == i16 && d == f16) || (s == f16 && d == i16) ||
             (s == i8 && d == f16) || (s == f16 && d == i8) ||
             (s == u8 && d == f16) || (s == f16 && d == u8) ||
             (s == f16 && d == i32) || (s == bf16 && d == i32) ||
             (s == i32 && d == i16) || (s == i32 && d == i64) ||
             (s == i64 && d == i32);
    };
    ICHECK(is_supported_direct_cast(src->dtype, dst->dtype))
        << "cast-on-copy between GM and UB does not support direct cast "
        << src->dtype << " -> " << dst->dtype;

    const Buffer &ub_buf = config.gm2ub ? dst : src;
    const Array<PrimExpr> &ub_extents =
        config.gm2ub ? dst_extents : src_extents;
    const Array<Range> &ub_range = config.gm2ub ? dst_range : src_range;
    const std::vector<int> &ub_active = config.gm2ub ? dst_active : src_active;
    const DataType stage_dtype = config.gm2ub ? src->dtype : dst->dtype;

    const int ub_col_idx = static_cast<int>(ub_buf->shape.size()) - 1;
    PrimExpr stage_cols = ub_extents[ub_col_idx];
    if (!stage_cols->IsInstance<IntImmNode>()) {
      ICHECK(analyzer->CanProve(ub_range[ub_col_idx]->min == Integer(0)))
          << "cast-on-copy: dynamic UB column extent requires zero column "
             "slice offset, got "
          << ub_range[ub_col_idx]->min;
      stage_cols = ub_buf->shape[ub_col_idx];
    }
    ICHECK(stage_cols->IsInstance<IntImmNode>())
        << "cast-on-copy: UB inner dimension must be a compile-time constant, "
           "got "
        << stage_cols;

    PrimExpr stage_rows = Integer(1);
    if (ub_buf->shape.size() > 1) {
      if (fold_copy) {
        const auto &fold_info = config.gm2ub ? dst_fold : src_fold;
        if (fold_info.full_rows->IsInstance<IntImmNode>()) {
          stage_rows = fold_info.full_rows;
        } else {
          ICHECK(false) << "cast-on-copy: folded UB row count must be a "
                           "compile-time constant, got "
                        << fold_info.full_rows;
        }
      } else if (ub_active.size() >= 2) {
        const int row_idx = ub_active[ub_active.size() - 2];
        const int col_idx = ub_active.back();
        for (int d = row_idx + 1; d < col_idx; ++d) {
          ICHECK(is_one(ub_buf->shape[d]))
              << "cast-on-copy: non-unit intermediate UB dimension " << d
              << " with extent " << ub_buf->shape[d] << " is unsupported";
        }
        stage_rows = ub_extents[row_idx];
        if (!stage_rows->IsInstance<IntImmNode>()) {
          ICHECK(analyzer->CanProve(ub_range[row_idx]->min == Integer(0)))
              << "cast-on-copy: dynamic UB row extent requires zero row slice "
                 "offset, got "
              << ub_range[row_idx]->min;
          stage_rows = ub_buf->shape[row_idx];
        }
      }
    }
    ICHECK(stage_rows->IsInstance<IntImmNode>())
        << "cast-on-copy: UB row dimension must be a compile-time constant, "
           "got "
        << stage_rows;

    PrimExpr ub_buf_cols = ub_buf->shape[ub_col_idx];
    ICHECK(ub_buf_cols->IsInstance<IntImmNode>())
        << "cast-on-copy: UB trailing buffer dimension must be a compile-time "
           "constant, got "
        << ub_buf_cols;

    const int64_t stage_cols_val = stage_cols.as<IntImmNode>()->value;
    const int64_t stage_rows_val = stage_rows.as<IntImmNode>()->value;
    const int64_t ub_buf_cols_val = ub_buf_cols.as<IntImmNode>()->value;
    const int64_t stage_bits = stage_dtype.bits() * stage_dtype.lanes();
    const int64_t ub_bits = ub_buf->dtype.bits() * ub_buf->dtype.lanes();

    if (stage_rows_val > 1) {
      if (target_model == "pto") {
        ICHECK(ub_buf_cols_val > 1)
            << "cast-on-copy on PTO does not support multi-row single-column "
               "UB buffers of shape ("
            << stage_rows_val << ", 1)";
      } else {
        ICHECK((ub_buf_cols_val * ub_bits) % 256 == 0)
            << "cast-on-copy on AscendC requires 32-byte aligned UB row width "
               "for multi-row copies, got "
            << ub_buf_cols_val << " elements of " << ub_buf->dtype;
      }
    }

    const Buffer &ub_new_buf = config.gm2ub ? dst_new_buffer : src_new_buffer;
    const Array<PrimExpr> &ub_new_idx =
        config.gm2ub ? dst_new_indices : src_new_indices;
    PrimExpr ub_offset =
        analyzer->Simplify(ub_new_buf.OffsetOf(ub_new_idx).back());
    if (const auto *off_imm = ub_offset.as<IntImmNode>()) {
      if (target_model == "pto" && (ub_buf_cols_val * ub_bits) % 256 != 0) {
        const int64_t col_off = off_imm->value % ub_buf_cols_val;
        ICHECK((col_off * ub_bits) % 256 == 0)
            << "cast-on-copy: UB column slice offset must be 32-byte aligned, "
               "got "
            << col_off << " elements of " << ub_buf->dtype;
      } else {
        ICHECK((off_imm->value * ub_bits) % 256 == 0)
            << "cast-on-copy: UB slice offset must be 32-byte aligned, got "
            << off_imm->value << " elements of " << ub_buf->dtype;
      }
    }

    PrimExpr stage_row_stride = stage_cols;
    if (stage_rows_val > 1 && (stage_cols_val * stage_bits) % 256 != 0) {
      int64_t aligned_bits = ((stage_cols_val * stage_bits + 255) / 256) * 256;
      stage_row_stride = Integer(aligned_bits / stage_bits);
    }

    Array<PrimExpr> stage_shape;
    if (ub_buf->shape.size() > 1) {
      stage_shape = {stage_rows, stage_row_stride};
    } else {
      stage_shape = {stage_cols};
    }
    Buffer stage = decl_buffer(stage_shape, stage_dtype,
                               T.FreshBufferName("copy_cast_ub"), "shared.ub");

    PrimExpr cast_len = analyzer->Simplify(stage_rows * stage_cols);

    auto sync_all = []() {
      return Evaluate(
          Call(DataType::Handle(), ascend_pipe_barrier(), {StringImm("ALL")}));
    };

    Array<PrimExpr> first_args;
    Array<PrimExpr> second_args;
    if (config.gm2ub) {
      std::ostringstream dma_name;
      dma_name << "tl::ascend::copy_gm_to_ub<" << get_dtype(src) << ", "
               << stage_row_stride;
      if (ub_buf->shape.size() > 1) {
        dma_name << ", " << stage_rows;
      }
      dma_name << ">";
      PrimExpr pad_val = padValue;
      if (pad_val->dtype != src->dtype) {
        pad_val = Cast(src->dtype, pad_val);
      }
      first_args = {StringImm(dma_name.str()),
                    src_ptr,
                    stage.access_ptr(2),
                    strideN,
                    validRow_src,
                    validCol_src,
                    pad_val};
      if (ub_buf->shape.size() > 1) {
        first_args.push_back(stage_rows);
      }
      first_args.push_back(stage_cols);

      std::ostringstream cast_name;
      cast_name << "tl::ascend::copy_ub_to_ub<" << get_dtype(dst) << ", "
                << get_dtype(src) << ", " << cast_len << ">";
      second_args = {StringImm(cast_name.str()),
                     stage.access_ptr(1),
                     dst_ptr,
                     stage_rows,
                     stage_cols,
                     stage_row_stride,
                     stage_rows,
                     stage_cols,
                     ub_buf_cols};
    } else {
      std::ostringstream cast_name;
      cast_name << "tl::ascend::copy_ub_to_ub<" << get_dtype(dst) << ", "
                << get_dtype(src) << ", " << cast_len << ">";
      first_args = {StringImm(cast_name.str()),
                    src_ptr,
                    stage.access_ptr(2),
                    stage_rows,
                    stage_cols,
                    ub_buf_cols,
                    stage_rows,
                    stage_cols,
                    stage_row_stride};

      std::ostringstream dma_name;
      dma_name << "tl::ascend::copy_ub_to_gm<" << get_dtype(dst) << ", "
               << stage_row_stride;
      if (ub_buf->shape.size() > 1) {
        dma_name << ", " << stage_rows;
      }
      dma_name << ">";
      second_args = {StringImm(dma_name.str()),
                     stage.access_ptr(1),
                     dst_ptr,
                     strideN,
                     validRow_dst,
                     validCol_dst};
      if (ub_buf->shape.size() > 1) {
        second_args.push_back(stage_rows);
      }
      second_args.push_back(stage_cols);
    }

    Stmt body = SeqStmt(
        {sync_all(),
         Evaluate(Call(DataType::Handle(), builtin::call_extern(), first_args)),
         sync_all(),
         Evaluate(
             Call(DataType::Handle(), builtin::call_extern(), second_args)),
         sync_all()});
    return Allocate(stage->data, stage->dtype, stage->shape, const_true(),
                    body);
  }

  Array<PrimExpr> new_args;
  new_args.push_back(StringImm(ss.str()));
  new_args.push_back(src_ptr);
  new_args.push_back(dst_ptr);

  if (config.needs_strideN) {
    new_args.push_back(strideN);
  }

  if (config.l0_dst_split) {
    int dst_dim = dst->shape.size();
    PrimExpr dm = dst->shape[dst_dim - 2];
    PrimExpr dn = dst->shape[dst_dim - 1];
    // realK overrides the L0 fractal's K extent so it matches the following
    // mma's runtime K. K is the trailing dim for matrix_a ([M, K]) and the
    // leading one for matrix_b ([K, N]). realK == 0 keeps dst->shape, which is
    // byte-identical for every existing L1->L0 copy.
    const auto *rk_imm = realK.as<IntImmNode>();
    if (!(rk_imm && rk_imm->value == 0)) {
      if (dst.scope() == "wmma.matrix_a") {
        dn = realK;
      } else if (dst.scope() == "wmma.matrix_b") {
        dm = realK;
      }
    }
    // realN overrides matrix_b's N extent, the axis realK does not cover.
    const auto *rn_imm = realN.as<IntImmNode>();
    if (!(rn_imm && rn_imm->value == 0) && dst.scope() == "wmma.matrix_b") {
      dn = realN;
    }
    new_args.push_back(dm);
    new_args.push_back(dn);
  }

  if (config.l0c2gm) {
    new_args.push_back(compute_strideN(dst, dst_extents));
    new_args.push_back(validRow_dst);
    new_args.push_back(validCol_dst);
    new_args.push_back(src->shape[src->shape.size() - 2]);
    new_args.push_back(src->shape[src->shape.size() - 1]);
    new_args.push_back(Bool(enRelu)); // Add enable_relu parameter
    // unitFlag goes last, not in call order: this list is shared with the PTO
    // codegen, which reads several of these by position (the pad enum and the
    // relu flag among them). The ascendc codegen picks it up off the end and
    // emits it in the position the C++ helper expects.
    new_args.push_back(unitFlag);
    if (deqScale.defined()) {
      new_args.push_back(deqScale);
    }
  }

  if (config.gm2l1) {
    new_args.push_back(compute_strideN(src, src_extents));
    new_args.push_back(validRow_src);
    new_args.push_back(validCol_src);
    new_args.push_back(dst->shape[dst->shape.size() - 2]);
    new_args.push_back(dst->shape[dst->shape.size() - 1]);
  }

  if (config.gm2ub) {
    new_args.push_back(validRow_src);
    new_args.push_back(validCol_src);
    PrimExpr pad_val = padValue;
    if (pad_val->dtype != dst->dtype) {
      pad_val = Cast(dst->dtype, pad_val);
    }
    new_args.push_back(pad_val);
    // Physical UB tile dims (row pitch). These trail pad_val and are consumed
    // by AscendTailMaskPropagation to model the tail rect; CopyCodegen prints
    // only the first 4 extra args (strideN, validRow, validCol, pad_val).
    // For a folded >2D copy the physical tile as seen by the DMA is the
    // flattened (prod(leading dims), last dim) plane; report that so the
    // tail-mask model stays consistent with the folded validRow.
    if (dst->shape.size() > 1) {
      if (fold_copy) {
        PrimExpr phys_rows = Integer(1);
        for (size_t i = 0; i + 1 < dst->shape.size(); ++i) {
          phys_rows = phys_rows * dst->shape[i];
        }
        new_args.push_back(analyzer->Simplify(phys_rows));
      } else {
        new_args.push_back(dst->shape[dst->shape.size() - 2]);
      }
    }
    new_args.push_back(dst->shape[dst->shape.size() - 1]);
  }

  if (config.ub2gm) {
    new_args.push_back(validRow_dst);
    new_args.push_back(validCol_dst);
    // See the gm2ub block above: a folded >2D copy reports the flattened
    // physical row count so AscendTailMaskPropagation's output hints stay
    // consistent with the folded validRow.
    if (src->shape.size() > 1) {
      if (fold_copy) {
        PrimExpr phys_rows = Integer(1);
        for (size_t i = 0; i + 1 < src->shape.size(); ++i) {
          phys_rows = phys_rows * src->shape[i];
        }
        new_args.push_back(analyzer->Simplify(phys_rows));
      } else {
        new_args.push_back(src->shape[src->shape.size() - 2]);
      }
    }
    new_args.push_back(src->shape[src->shape.size() - 1]);
  }

  if (config.virtual_channel) {
    new_args.push_back(src_extents[src_extents.size() - 1]); // src_N
    if (src_extents.size() >= 2) {
      new_args.push_back(src_extents[src_extents.size() - 2]); // src_M
    } else {
      new_args.push_back(IntImm(DataType::Int(32), 0)); // 1D: no M dim
    }
    new_args.push_back(dst_extents[dst_extents.size() - 2]); // dst_M
    new_args.push_back(dst_extents[dst_extents.size() - 1]); // dst_N
    // Add tmp buffer for UB->L1 copy on A5 (for ND->Nz conversion)
    if (tmp.defined()) {
      new_args.push_back(tmp_ptr);
      new_args.push_back(tmp_extents[tmp_extents.size() - 2]); // tmp_M
      new_args.push_back(tmp_extents[tmp_extents.size() - 1]); // tmp_N
    }
  }

  if (config.ub2ub) {
    PrimExpr src_tile_rows = src_extents.size() >= 2
                                 ? src_extents[src_extents.size() - 2]
                                 : Integer(1);
    PrimExpr src_tile_cols = src_extents[src_extents.size() - 1];
    PrimExpr src_buf_cols = src->shape[src->shape.size() - 1];
    PrimExpr dst_tile_rows = dst_extents.size() >= 2
                                 ? dst_extents[dst_extents.size() - 2]
                                 : Integer(1);
    PrimExpr dst_tile_cols = dst_extents[dst_extents.size() - 1];
    PrimExpr dst_buf_cols = dst->shape[dst->shape.size() - 1];
    new_args.push_back(src_tile_rows);
    new_args.push_back(src_tile_cols);
    new_args.push_back(src_buf_cols);
    new_args.push_back(dst_tile_rows);
    new_args.push_back(dst_tile_cols);
    new_args.push_back(dst_buf_cols);
  }
  // if (config.l12l0) {
  //   ICHECK(src->shape.size() == dst->shape.size());
  //   bool is_extract = false;
  //   auto dst_shape_size = dst->shape.size();
  //   auto src_shape_size = src->shape.size();
  //   for (int i = dst_shape_size - 1; i >= dst_shape_size - 2; i--) {
  //     if (i == -1) {
  //         break;
  //     }
  //     // std::cout << "dst_shape_size -2 = " << dst_shape_size - 2  << ", i =
  //     " << i << ", dst->shape: " << dst->shape[i]
  //     //   << "src->shape: " << src->shape[i] << "\n";
  //     if (src->shape[i].as<IntImmNode>()->value !=
  //     dst->shape[i].as<IntImmNode>()->value) {
  //         is_extract = true;
  //     }
  //     new_args.push_back(src_indices[i]);
  //   }
  //   new_args.push_back(Bool(is_extract));
  //   auto dst_var = dst_ptr.as<CallNode>()->args[1];
  //   std::cout << "newargs in copy to l1: " << new_args << "\n";
  //   std::cout << "src_indices: " << src_indices << "\n";
  // }

  auto new_call = Call(DataType::Handle(), builtin::call_extern(), new_args);
  return Evaluate(new_call);
}

Stmt AscendAtomicAdd::Lower(const LowerArgs &T,
                            arith::Analyzer *analyzer) const {
  auto get_dtype = [](const Buffer &buf) -> std::string {
    auto dtype = buf->dtype;
    if (dtype.is_float16()) {
      return "half";
    } else if (dtype.is_float() && dtype.bits() == 32) {
      return "float";
    } else if (dtype.is_int() && dtype.bits() == 8) {
      return "int8_t";
    } else if (dtype.is_int() && dtype.bits() == 16) {
      return "int16_t";
    } else if (dtype.is_int() && dtype.bits() == 32) {
      return "int";
    } else if (dtype.is_int() && dtype.bits() == 64) {
      return "int64_t";
    } else if (dtype.is_uint() && dtype.bits() == 8) {
      return "uint8_t";
    } else if (dtype.is_uint() && dtype.bits() == 16) {
      return "uint16_t";
    } else if (dtype.is_uint() && dtype.bits() == 32) {
      return "uint32_t";
    } else if (dtype.is_uint() && dtype.bits() == 64) {
      return "uint64_t";
    } else if (dtype.is_bfloat16()) {
      return "bfloat16_t";
    } else if (dtype.is_float8_e4m3fn()) {
      return "float8_e4m3_t";
    } else if (dtype.is_float8_e5m2()) {
      return "float8_e5m2_t";
    }
    LOG(FATAL) << "Unsupported data type for tl.ascend_atomic_add: " << dtype;
    return "";
  };

  auto compute_strideN = [](const Buffer &buf,
                            const Array<PrimExpr> &extents) -> PrimExpr {
    // The GM copy is emitted as a 2D DMA: blockCount rows (the second-to-last
    // active dim, i.e. the highest dim below the last whose extent != 1) by
    // blockLen columns (the last dim), with one uniform stride between
    // consecutive rows. That stride is the product of every buffer dim below
    // the row dim, so extent-1 dims sitting under the row dim must be folded
    // into it (e.g. Query[cid, m:m+BM, n2, g*D:(g+1)*D] folds the scalar n2
    // dim into the stride). But when every leading extent is 1 -- a row slice
    // like C2[row, 0:N] -- the row dim is the second-to-last dim itself
    // (blockCount = 1) and the stride is just the last buffer dim: folding the
    // leading dims in would return the whole buffer size as the stride and
    // corrupt the DMA (issue #1263).
    PrimExpr strideN = buf->shape[buf->shape.size() - 1];
    PrimExpr folded = Integer(1);
    bool has_row_dim = false;
    for (int i = static_cast<int>(extents.size()) - 2; i >= 0; --i) {
      auto *extent = extents[i].as<IntImmNode>();
      if (!extent || extent->value != 1) {
        has_row_dim = true;
        break;
      }
      folded = folded * buf->shape[i];
    }
    if (has_row_dim) {
      strideN = strideN * folded;
    }
    return strideN;
  };

  auto compute_blocklen = [](const Buffer &buf,
                             const Array<PrimExpr> &extents) -> PrimExpr {
    PrimExpr res = buf->shape[buf->shape.size() - 2];
    auto ext_size = extents.size();
    if (ext_size > 1 && extents[ext_size - 2]->IsInstance<IntImmNode>() &&
        res->IsInstance<IntImmNode>()) {
      auto extent =
          static_cast<int>(extents[ext_size - 2].as<IntImmNode>()->value);
      auto shape = static_cast<int>(res.as<IntImmNode>()->value);
      res = shape < extent ? res : extents[ext_size - 2];
    }
    return res;
  };

  auto build_indices = [](const Array<Range> &range) -> Array<PrimExpr> {
    Array<PrimExpr> indices;
    for (size_t i = 0; i < range.size(); i++) {
      indices.push_back(range[i]->min);
    }
    return indices;
  };

  auto compute_valid_extent = [](PrimExpr min_val, PrimExpr extent,
                                 PrimExpr shape) -> PrimExpr {
    PrimExpr remaining = shape - min_val;
    if (remaining.dtype().lanes() > 1) {
      return extent;
    }
    return Select(remaining >= extent, extent,
                  Select(remaining > 0, remaining, 0));
  };

  auto find_active_dim_indices =
      [](const Array<PrimExpr> &extents) -> std::vector<int> {
    std::vector<int> active_indices;
    int size = static_cast<int>(extents.size());
    for (int i = 0; i < size; ++i) {
      if (auto *int_imm = extents[i].as<IntImmNode>()) {
        if (int_imm->value != 1) {
          active_indices.push_back(i);
        }
      } else {
        active_indices.push_back(i);
      }
    }
    if (size >= 1 &&
        (active_indices.empty() || active_indices.back() != size - 1)) {
      active_indices.push_back(size - 1);
    }
    if (size >= 2 && active_indices.size() == 1) {
      active_indices.insert(active_indices.begin(), size - 2);
    }
    return active_indices;
  };

  ICHECK(dst.scope() == "global")
      << "tl.ascend_atomic_add V1 requires global dst, got " << dst.scope();
  ICHECK(src.scope() == "shared.ub" || src.scope() == "wmma.accumulator")
      << "tl.ascend_atomic_add V1 requires UB/shared or L0C/wmma.accumulator "
         "src, got "
      << src.scope();
  ICHECK(src->dtype == dst->dtype)
      << "tl.ascend_atomic_add requires src and dst dtype to match, got src "
      << src->dtype << " and dst " << dst->dtype;
  ICHECK_EQ(src_extents.size(), src->shape.size())
      << "tl.ascend_atomic_add source region rank must match source buffer "
         "rank";
  ICHECK_EQ(dst_extents.size(), dst->shape.size())
      << "tl.ascend_atomic_add destination region rank must match "
         "destination buffer rank";

  std::stringstream ss;
  // Same compile-time-template-arg fix as the GM<->UB copy above (see
  // AscendCopy::Lower): the inner (column) dim is a template arg, so a runtime
  // inner-extent -- e.g. atomic_add(A[rows, 0:n], src_ub[:, 0:n]) with a
  // dynamic n -- would put a non-const expr in the template and emit invalid
  // C++. Use the source buffer's compile-time shape for the template; the
  // runtime column count is carried by validCol_dst below, so the DMA still
  // adds exactly the runtime number of columns. A const extent stays
  // byte-identical, so every existing caller is unchanged.
  PrimExpr atomic_tmpl_n = src_extents[src->shape.size() - 1];
  if (!atomic_tmpl_n->IsInstance<IntImmNode>()) {
    atomic_tmpl_n = src->shape[src->shape.size() - 1];
    ICHECK(atomic_tmpl_n->IsInstance<IntImmNode>())
        << "tl.ascend_atomic_add: the inner (column) dimension of the source "
           "buffer shape must be a compile-time constant, but got "
        << atomic_tmpl_n;
  }
  if (src.scope() == "shared.ub") {
    ss << "tl::ascend::atomic_add_ub_to_gm<";
    ss << get_dtype(dst) << ", " << atomic_tmpl_n;
    if (src->shape.size() > 1) {
      ss << ", " << compute_blocklen(src, src_extents);
    }
    ss << ">";
  } else if (src.scope() == "wmma.accumulator") {
    ss << "tl::ascend::atomic_add_l0c_to_gm<";
    ss << get_dtype(src) << ", " << get_dtype(dst) << ", "
       << (T.layout_map.count(src) ? T.layout_map[src]->AscendLayoutStr()
                                   : "layout::RowMajor");
    if (src->shape.size() > 1) {
      ss << ", " << compute_blocklen(src, src_extents) << ", " << atomic_tmpl_n;
    } else {
      ss << ", 1, " << atomic_tmpl_n;
    }
    ss << ">";
  }

  auto src_indices = build_indices(src_range);
  auto dst_indices = build_indices(dst_range);
  auto src_new_indices = T.layout_map.count(src)
                             ? T.layout_map[src]->Forward(src_indices)
                             : src_indices;
  auto dst_new_indices = T.layout_map.count(dst)
                             ? T.layout_map[dst]->Forward(dst_indices)
                             : dst_indices;

  auto src_new_buffer = T.buffer_remap.count(src) ? T.buffer_remap[src] : src;
  auto dst_new_buffer = T.buffer_remap.count(dst) ? T.buffer_remap[dst] : dst;

  // Scalarize indices: extract base from Ramp expressions to avoid vector lane
  // mismatches when Ramp lanes differ across dimensions (e.g. int32x32 vs
  // int32x64). The Ramp lanes already contribute to the access extent (src_len
  // / dst_len).
  auto scalarize = [](const PrimExpr &idx) -> PrimExpr {
    if (const auto *ramp = idx.as<RampNode>()) {
      return ramp->base;
    }
    return idx;
  };
  auto src_scalar_indices = src_new_indices.Map(scalarize);
  auto dst_scalar_indices = dst_new_indices.Map(scalarize);

  PrimExpr src_len = 1;
  for (auto &shape : src_extents) {
    src_len *= shape;
  }
  // dst_len must also account for lanes in Ramp indices
  PrimExpr dst_len = 1;
  for (size_t i = 0; i < dst_extents.size(); ++i) {
    PrimExpr dim_len = dst_extents[i];
    if (const auto *ramp = dst_new_indices[i].as<RampNode>()) {
      dim_len = dim_len * ramp->lanes;
    }
    dst_len = dst_len * dim_len;
  }

  auto src_offset = src_new_buffer.OffsetOf(src_scalar_indices).back();
  auto dst_offset = dst_new_buffer.OffsetOf(dst_scalar_indices).back();

  auto src_ptr = src_new_buffer.access_ptr(1, src_new_buffer->dtype, 1,
                                           src_offset, src_len);
  auto dst_ptr = dst_new_buffer.access_ptr(2, dst_new_buffer->dtype, 1,
                                           dst_offset, dst_len);

  // Compute effective extents accounting for lanes in Ramp indices,
  // so that find_active_dim_indices correctly identifies the 2D access pattern.
  Array<PrimExpr> effective_dst_extents;
  for (size_t i = 0; i < dst_extents.size(); ++i) {
    PrimExpr eff = dst_extents[i];
    if (const auto *ramp = dst_new_indices[i].as<RampNode>()) {
      // When a dimension was vectorized from extent N to 1 vector with N lanes,
      // the true element count is the Ramp lanes.  When the extent already
      // reflects the total element count (extent == Ramp lanes), keep it as-is.
      if (is_one(dst_extents[i])) {
        eff = ramp->lanes;
      }
    }
    effective_dst_extents.push_back(eff);
  }

  // Identify row/col Ramp dimensions for stride and boundary computation.
  // When vectorized, Ramps with different lane counts (e.g. 32, 64) mark the
  // true 2D access pattern, bypassing scrambled extents.
  auto get_ramp_lanes = [](const PrimExpr &idx) -> int {
    if (const auto *ramp = idx.as<RampNode>()) {
      if (auto *imm = ramp->lanes.as<IntImmNode>()) {
        return static_cast<int>(imm->value);
      }
    }
    return 0;
  };
  int row_ramp_idx = -1, col_ramp_idx = -1;
  for (size_t i = 0; i < dst_new_indices.size(); ++i) {
    int lanes = get_ramp_lanes(dst_new_indices[i]);
    if (lanes > 1) {
      if (row_ramp_idx < 0 ||
          lanes < get_ramp_lanes(dst_new_indices[row_ramp_idx])) {
        col_ramp_idx = row_ramp_idx >= 0 ? row_ramp_idx : col_ramp_idx;
        row_ramp_idx = static_cast<int>(i);
      } else {
        col_ramp_idx = static_cast<int>(i);
      }
    }
  }

  PrimExpr validRow_dst, validCol_dst;
  if (row_ramp_idx >= 0 && col_ramp_idx >= 0) {
    // Use Ramp-identified dimensions for boundary checks
    PrimExpr row_min = dst_scalar_indices[row_ramp_idx];
    PrimExpr col_min = dst_scalar_indices[col_ramp_idx];
    PrimExpr row_extent = effective_dst_extents[row_ramp_idx];
    PrimExpr col_extent = effective_dst_extents[col_ramp_idx];
    validRow_dst =
        compute_valid_extent(row_min, row_extent, dst->shape[row_ramp_idx]);
    validCol_dst =
        compute_valid_extent(col_min, col_extent, dst->shape[col_ramp_idx]);
  } else {
    std::vector<int> dst_active =
        find_active_dim_indices(effective_dst_extents);
    if (dst_active.size() >= 2) {
      int row_idx = dst_active[dst_active.size() - 2];
      int col_idx = dst_active.back();
      PrimExpr row_min = dst_scalar_indices[row_idx];
      PrimExpr col_min = dst_scalar_indices[col_idx];
      PrimExpr row_extent = effective_dst_extents[row_idx];
      PrimExpr col_extent = effective_dst_extents[col_idx];
      validRow_dst =
          compute_valid_extent(row_min, row_extent, dst->shape[row_idx]);
      validCol_dst =
          compute_valid_extent(col_min, col_extent, dst->shape[col_idx]);
    } else if (dst_active.size() == 1) {
      int col_idx = dst_active[0];
      PrimExpr col_min = dst_scalar_indices[col_idx];
      PrimExpr col_extent = effective_dst_extents[col_idx];
      validRow_dst = Integer(1);
      validCol_dst =
          compute_valid_extent(col_min, col_extent, dst->shape[col_idx]);
    } else {
      validRow_dst = Integer(0);
      validCol_dst = Integer(0);
    }
  }

  // Compute strideN: when Ramp dimensions are identified, use buffer shape
  // to compute the inter-row stride. Otherwise fall back to extent-based logic.
  PrimExpr strideN;
  if (row_ramp_idx >= 0 && col_ramp_idx >= 0) {
    strideN = Integer(1);
    for (int i = row_ramp_idx + 1; i < static_cast<int>(dst->shape.size());
         ++i) {
      strideN = strideN * dst->shape[i];
    }
  } else {
    strideN = compute_strideN(dst, dst_extents);
  }

  Array<PrimExpr> new_args;
  new_args.push_back(StringImm(ss.str()));
  new_args.push_back(src_ptr);
  new_args.push_back(dst_ptr);
  new_args.push_back(strideN);
  new_args.push_back(validRow_dst);
  new_args.push_back(validCol_dst);

  auto new_call = Call(DataType::Handle(), builtin::call_extern(), new_args);
  return Evaluate(new_call);
}

LayoutMap AscendCopy::InferLayout(const LayoutInferArgs &T, InferLevel level) {
  LayoutMap results;
  // TODO: add logic to infer layout for AscendCopy
  return results;
}

LayoutMap AscendAtomicAdd::InferLayout(const LayoutInferArgs &T,
                                       InferLevel level) {
  LayoutMap results;
  return results;
}

TIR_REGISTER_TL_OP(AscendCopy, ascend_copy)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(AscendAtomicAdd, ascend_atomic_add)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

const Op &ascend_atomic_add() { return AscendAtomicAdd::Get(); }

TIR_DEFINE_TL_BUILTIN(ascend_add)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sub)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_mul)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_div)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_max)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_min)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bitwise_and)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bitwise_or)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_adds)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_subs)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_muls)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_divs)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_maxs)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_mins)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_compare)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_compare_scalar)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_exp)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_ln).set_num_inputs(3).set_attr<TCallEffectKind>(
    "TCallEffectKind", Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_abs)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_reciprocal)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sqrt)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_rsqrt)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_relu)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bitwise_not)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_select)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_leaky_relu)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_axpy)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_mul_add_dst)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bitwise_lshift)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bitwise_lshifts)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bitwise_rshift)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sin)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_cos)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_transpose)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_createvecindex)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_fill)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_arith_progression)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sort)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_merge_sort)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_topk)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_shmem_put_nbi)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_shmem_get_nbi)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_shmem_ub_put_nbi)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_shmem_ub_get_nbi)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_gather_mask)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_gatherb)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_init_sort_buf)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sort32)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_gather)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_reduce)
    // tag, dst, src, optional tmp, clear, optional physical row
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_block_reduce_max)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_block_reduce_min)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_block_reduce_sum)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_cast)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_set_deq_scale)
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_pow)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bitwise_xor)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_broadcast)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_row_expand_mul)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_wait_cross_flag)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_set_cross_flag)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_wait_flag)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_set_flag)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_pipe_barrier)
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_free_pipe)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sync_all)
    .set_num_inputs(0)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_gemm_v0)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_gemm_v1)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_printf)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_dump_tensor)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_src_code)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_bilinear_interpolation)
    .set_num_inputs(11)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_wholereducemax)
    .set_num_inputs(8)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_wholereducemin)
    .set_num_inputs(8)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_wholereducesum)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_auto_barrier)
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_auto_set_flag)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_auto_wait_flag)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_auto_set_cross_flag)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_auto_wait_cross_flag)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_use_swizzle)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

// -1 = variadic: the 6 required args (name, A, B, C, init, K) plus the optional
// trailing n_actual / unitFlag pair.
TIR_DEFINE_TL_BUILTIN(ascend_mma)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sigmoid)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_silu)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_clamp_max)
    // The public call has one optional workspace operand, removed by
    // InjectTmpBuffer for the managed AscendC path.
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_clamp_min)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_clamp)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_round)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_reinterpretcast)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sub_experiment)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_abs_experiment)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_mins_experiment)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_reducesum_experiment)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_reducesum_mask_experiment)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_gather_mask_experiment)
    .set_num_inputs(11)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_fill_experiment)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_sum_experiment)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_datacachecleanandinvalid_experiment)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_brcb_experiment)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_row_expand_mul_experiment)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_row_expand_sub_experiment)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_row_expand_div_experiment)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_exp_experiment)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_copy_cv_experiment)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_copy_vc_experiment)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

// Internal tail-aware ops (see ascend.h). They carry an AscendC op tag string,
// buffer pointers, and the runtime tail rectangle.
TIR_DEFINE_TL_BUILTIN(ascend_tail_unary)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_tail_binary)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_tail_scalar)
    .set_num_inputs(7)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_tail_reduce)
    .set_num_inputs(8)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

#define TL_ASCEND_SEMANTIC_OP(...)
#define TL_ASCEND_PHYSICAL(selected, selector, dtype_domain, operands,         \
                           payload, emitter, intrinsic)                        \
  TIR_DEFINE_TL_BUILTIN(selected)                                              \
      .set_num_inputs(-1)                                                      \
      .set_attr<TCallEffectKind>("TCallEffectKind",                            \
                                 Integer(CallEffectKind::kOpaque));
#define TL_ASCEND_HELPER(selected, selector, contract)                         \
  TIR_DEFINE_TL_BUILTIN(selected)                                              \
      .set_num_inputs(-1)                                                      \
      .set_attr<TCallEffectKind>("TCallEffectKind",                            \
                                 Integer(CallEffectKind::kOpaque));
#include "ascend_vector_mask_ops.inc"
#undef TL_ASCEND_HELPER
#undef TL_ASCEND_PHYSICAL
#undef TL_ASCEND_SEMANTIC_OP

TIR_DEFINE_TL_BUILTIN(ascend_set_mask_mode)
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_set_mask_payload)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_tail_compare)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_tail_compare_scalar)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_tail_select)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ascend_tail_broadcast)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));
} // namespace tl
} // namespace tvm