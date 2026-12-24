// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file ascend_vid_reduction.cc
 * \brief host specialized for Ascend npu
 */

#include "arith/ir_mutator_with_analyzer.h"
#include "tir/analysis/var_use_def_analysis.h"
#include "tir/transforms/ir_utils.h"

#include <tvm/tir/builtin.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>
#include <tvm/tir/utils.h>

#include "../op/ascend.h"
#include "../op/builtin.h"
#include "./common/ascend_vid_reduction.h"
#include "./common/collector.h"

#include <sstream>
#include <string>
#include <unordered_set>

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;

class AscendVidReduction : public arith::IRMutatorWithAnalyzer {
public:
  static AscendVidReductionPlan Analyze(const PrimFunc &f) {
    arith::Analyzer analyzer;
    AscendVidReduction reduction(&analyzer);

    // Reuse the transformation's allocation and skip decisions, while visiting
    // the original calls so workspace injection can query them by identity.
    class AnalysisVisitor : public StmtExprVisitor {
    public:
      explicit AnalysisVisitor(AscendVidReduction &reduction)
          : reduction_(reduction) {}

      AscendVidReductionPlan plan;

    private:
      void VisitStmt_(const AttrStmtNode *op) final {
        reduction_.ObserveThreadExtent(op);
        StmtExprVisitor::VisitStmt_(op);
      }

      void VisitStmt_(const BlockNode *op) final {
        if (op->name_hint == "root" || reduction_.threads_cnt_ != 2) {
          StmtExprVisitor::VisitStmt_(op);
          return;
        }
        reduction_.AnalyzeBlockBuffers(op->alloc_buffers, op->body);
        for (const Buffer &buffer : op->alloc_buffers) {
          if (reduction_.NeedsVidReduction(buffer)) {
            reduction_.origin_to_new_buffer_[buffer] = buffer;
          }
        }
        VisitStmt(op->body);
      }

      void VisitExpr_(const CallNode *op) final {
        const bool is_reduce = op->op.same_as(tl::ascend_reduce());
        const bool is_broadcast = op->op.same_as(tl::ascend_broadcast());
        if (is_reduce || is_broadcast) {
          AscendVidReductionInfo info;
          if (reduction_.threads_cnt_ == 2) {
            if (is_reduce &&
                reduction_.ExtractBufferFromArg(op->args[2]).defined()) {
              info.source_divisor = 2;
            }
            const auto *workspace = op->args[3].as<CallNode>();
            if (workspace && workspace->op.same_as(builtin::tvm_access_ptr())) {
              if (reduction_.ExtractBufferFromArg(op->args[3]).defined()) {
                info.workspace_divisor = 2;
              }
            } else {
              // Implicit scratch is injected as a one-dimensional UB
              // allocation, so the subsequent pass divides it by two.
              info.workspace_divisor = 2;
            }
          }
          plan.emplace(op, info);
        }
        StmtExprVisitor::VisitExpr_(op);
      }

      AscendVidReduction &reduction_;
    };

    AnalysisVisitor visitor(reduction);
    visitor(f->body);
    return std::move(visitor.plan);
  }

  static PrimFunc Substitute(PrimFunc f, PassContext ctx) {
    arith::Analyzer analyzer;
    AscendVidReduction substituter(&analyzer);

    PrimFuncNode *fptr = f.CopyOnWrite();

    // Apply transformation (buffers_skip_vid_reduction_ collected internally)
    fptr->body = substituter.VisitStmt(f->body);

    // Store skip buffer names as PrimFunc attrs for downstream passes
    // Only set attrs if there are buffers to skip (avoid empty attrs)
    bool has_skip = !substituter.buffers_skip_vid_reduction_.empty();
    bool has_whole = !substituter.buffers_whole_on_vids_.empty();
    if (has_skip || has_whole) {
      Array<String> skip_buffer_names;
      for (const Buffer &buf : substituter.buffers_skip_vid_reduction_) {
        skip_buffer_names.push_back(buf->name);
      }
      Array<String> whole_buffer_names;
      for (const Buffer &buf : substituter.buffers_whole_on_vids_) {
        whole_buffer_names.push_back(buf->name);
      }

      Map<String, ObjectRef> attrs_map;
      if (fptr->attrs.defined()) {
        attrs_map = fptr->attrs->dict;
      }
      if (has_skip) {
        attrs_map.Set("buffers_skip_vid_reduction", skip_buffer_names);
      }
      if (has_whole) {
        attrs_map.Set("buffers_whole_on_vids", whole_buffer_names);
      }
      fptr->attrs = DictAttrs(attrs_map);
    }

    return f;
  }

private:
  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  Var vid_;

  // The vector number takes the value 2 when cid:vid = 1:2 in vid elimination
  // mode
  int threads_cnt_ = 1;

  // Store the original map and the modified map
  std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
      origin_to_new_buffer_;

  // Store GM buffer offset info: GM buffer -> UB buffer
  std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
      gm_buffer_offset_info_;

  // Collect all UB buffers in current Block
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> ub_buffers_;

  // UB buffers that should skip vid reduction (when GM indices contain UB
  // BufferLoad)
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
      buffers_skip_vid_reduction_;

  // UB buffers that skip vid reduction because every VID needs all of them,
  // unlike the index driven buffers above: broadcast sources and the buffers
  // produced or consumed together with them.
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
      buffers_whole_on_vids_;

  // Collect current loop variables and their extents
  std::vector<std::pair<Var, PrimExpr>> current_loops_;

  // Loops nested in the block being analyzed, see ViewFollowsSplitLoop
  std::vector<const ForNode *> block_loops_;

  // Determine if it is a ub buffer
  bool IsUbBuffer(const Buffer &buffer) const {
    if (buffer->data->type_annotation.defined()) {
      if (const auto *ptr_type =
              buffer->data->type_annotation.as<PointerTypeNode>()) {
        return ptr_type->storage_scope == "shared.ub";
      }
    }
    return false;
  }

  // Modify buffer shape
  Buffer ModifyBufferShape(const Buffer &buffer) {
    if (buffer->shape.empty()) {
      return buffer;
    }
    ObjectPtr<BufferNode> new_buffer = make_object<BufferNode>(*buffer.get());

    new_buffer->shape = ModifyExtents(buffer->shape);
    return Buffer(new_buffer);
  }

  Array<PrimExpr> ModifyExtents(const Array<PrimExpr> &extents) {
    if (extents.empty()) {
      return extents;
    }
    Array<PrimExpr> new_extents;

    for (size_t i = 0; i < extents.size(); i++) {
      if (i == 0) {
        // First dimension divided by 2
        PrimExpr first_extent = analyzer_->Simplify(extents[i]);
        if (const IntImmNode *int_imm = first_extent.as<IntImmNode>()) {
          // Handle constants
          int64_t new_value = int_imm->value / 2;
          if (new_value < 1) {
            new_value = 1;
          }
          new_extents.push_back(IntImm(first_extent.dtype(), new_value));
        } else {
          // Complex expression processing
          new_extents.push_back(indexdiv(first_extent, 2));
        }
      } else {
        // Other dimensions remain unchanged
        new_extents.push_back(VisitExpr(extents[i]));
      }
    }
    return new_extents;
  }

  // Check if indices directly contain BufferLoad from UB buffers
  // BufferLoad appears directly in indices, not nested in expressions
  bool IndicesContainUbBufferLoad(
      const Array<PrimExpr> &indices,
      const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &ub_set) {
    for (const PrimExpr &idx : indices) {
      if (const auto *load = idx.as<BufferLoadNode>()) {
        if (ub_set.count(load->buffer) > 0) {
          return true;
        }
      }
    }
    return false;
  }

  // Find loop variable dimension in GM indices (exact match only)
  int FindLoopVarDimInGmIndices(const Array<PrimExpr> &indices,
                                const Var &loop_var) {
    for (size_t i = 0; i < indices.size(); i++) {
      if (const VarNode *v = indices[i].as<VarNode>()) {
        if (v == loop_var.get()) {
          return static_cast<int>(i);
        }
      }
    }
    return -1;
  }

  // Check if GM dimension needs vid offset (loop_extent * threads_cnt <=
  // gm_dim_size)
  bool GmDimNeedsVidOffset(const PrimExpr &gm_dim_size,
                           const PrimExpr &loop_extent) {
    PrimExpr total_extent = loop_extent * threads_cnt_;
    PrimExpr simplified_total = analyzer_->Simplify(total_extent);
    PrimExpr simplified_gm = analyzer_->Simplify(gm_dim_size);

    return analyzer_->CanProve(simplified_total <= simplified_gm);
  }

  class UbBufferCollector : public StmtExprVisitor {
  public:
    std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> ub_buffers;
    std::function<bool(const Buffer &)> is_ub_checker;

    UbBufferCollector(std::function<bool(const Buffer &)> checker)
        : is_ub_checker(checker) {}

    void VisitStmt_(const BlockNode *op) final {
      if (op->alloc_buffers.defined()) {
        for (const Buffer &buffer : op->alloc_buffers) {
          if (is_ub_checker(buffer)) {
            ub_buffers.insert(buffer);
          }
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }
  };

  class AscendCopyAnalyzer : public StmtExprVisitor {
  public:
    const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &ub_buffers;
    std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
        &buffers_skip_vid_reduction;
    std::function<bool(const Buffer &)> is_ub_checker;
    std::function<bool(
        const Array<PrimExpr> &,
        const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &)>
        indices_contain_ub_checker;

    AscendCopyAnalyzer(
        const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &ubs,
        std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &skip_set,
        std::function<bool(const Buffer &)> checker,
        std::function<bool(
            const Array<PrimExpr> &,
            const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &)>
            idx_checker)
        : ub_buffers(ubs), buffers_skip_vid_reduction(skip_set),
          is_ub_checker(checker), indices_contain_ub_checker(idx_checker) {}

    BufferLoad ExtractBufferLoadFromRegion(const Call &region_call) const {
      ICHECK(region_call->args.size() >= 1)
          << "[Error]<ascend_vid_reduction.cc>: tl.region must have at least 1 "
             "arg (BufferLoad)";
      const BufferLoadNode *load_node =
          region_call->args[0].as<BufferLoadNode>();
      ICHECK(load_node != nullptr)
          << "[Error]<ascend_vid_reduction.cc>: BufferLoadNode is nullptr";
      return GetRef<BufferLoad>(load_node);
    }

    void VisitExpr_(const CallNode *op) final {
      const OpNode *call_op = op->op.as<OpNode>();
      if (!call_op || call_op->name != "tl.ascend_copy") {
        StmtExprVisitor::VisitExpr_(op);
        return;
      }

      Call src_region = Downcast<Call>(op->args[0]);
      Call dst_region = Downcast<Call>(op->args[1]);

      // Extract BufferLoad and Buffer from the two regions
      BufferLoad src_load = ExtractBufferLoadFromRegion(src_region);
      BufferLoad dst_load = ExtractBufferLoadFromRegion(dst_region);
      Buffer src_buf = src_load->buffer;
      Buffer dst_buf = dst_load->buffer;

      bool src_is_ub = is_ub_checker(src_buf);
      bool dst_is_ub = is_ub_checker(dst_buf);

      if (src_is_ub && !dst_is_ub) {
        // UB -> target: src is UB
        // Check if target indices contain UB buffer load
        if (indices_contain_ub_checker(dst_load->indices, ub_buffers)) {
          buffers_skip_vid_reduction.insert(src_buf);
        }
      } else if (!src_is_ub && dst_is_ub) {
        // src -> UB: dst is UB
        // Check if src indices contain UB buffer load
        if (indices_contain_ub_checker(src_load->indices, ub_buffers)) {
          buffers_skip_vid_reduction.insert(dst_buf);
        }
      }

      StmtExprVisitor::VisitExpr_(op);
    }
  };

  bool NeedsVidReduction(const Buffer &buffer) const {
    return IsUbBuffer(buffer) && buffers_skip_vid_reduction_.count(buffer) == 0;
  }

  void AnalyzeBlockBuffers(const Array<Buffer> &alloc_buffers,
                           const Stmt &body) {
    // First, collect UB buffers from current Block's alloc_buffers
    for (const Buffer &buffer : alloc_buffers) {
      if (IsUbBuffer(buffer)) {
        ub_buffers_.insert(buffer);
      }
    }

    // Also collect UB buffers from nested Blocks in body
    UbBufferCollector collector(
        [this](const Buffer &b) { return IsUbBuffer(b); });
    collector(body);
    for (const Buffer &buf : collector.ub_buffers) {
      ub_buffers_.insert(buf);
    }

    // Analyze ascend_copy to find buffers that should skip vid reduction
    AscendCopyAnalyzer analyzer(
        ub_buffers_, buffers_skip_vid_reduction_,
        [this](const Buffer &b) { return IsUbBuffer(b); },
        [this](const Array<PrimExpr> &indices,
               const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
                   &ub_set) {
          return IndicesContainUbBufferLoad(indices, ub_set);
        });
    analyzer(body);

    // Loops of this block, kept only while it is analyzed
    block_loops_.clear();
    PreOrderVisit(body, [this](const ObjectRef &node) -> bool {
      if (const auto *loop = node.as<ForNode>()) {
        block_loops_.push_back(loop);
      }
      return true;
    });

    // UB buffers that cannot follow the row split stay whole on every VID.
    // Ops that combine UB buffers element-wise need their operands whole or
    // split alike, so the skip set grows until it stops changing.
    size_t skip_count;
    do {
      skip_count = buffers_skip_vid_reduction_.size();
      PreOrderVisit(body, [this](const ObjectRef &node) -> bool {
        if (const auto *call = node.as<CallNode>()) {
          const auto *call_op = call->op.as<OpNode>();
          if (call_op != nullptr) {
            AnalyzeWholeBufferCall(call_op->name, call);
          }
        } else if (const auto *loop = node.as<ForNode>()) {
          KeepLoopBuffersAlike(loop);
        }
        return true;
      });
    } while (buffers_skip_vid_reduction_.size() != skip_count);
    block_loops_.clear();
  }

  // tl.ascend_broadcast args: [tag, dst_ptr, src_ptr, (tmp_ptr), dst_dim,
  // dst_shape..., src_shape...], tag "Broadcast<dtype, dim, axis, ...>"
  static bool GetBroadcastLayout(const Array<PrimExpr> &args, size_t *offset,
                                 int64_t *dim, int64_t *axis) {
    if (args.size() < 5) {
      return false;
    }
    size_t base = 3;
    if (const auto *call = args[base].as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr())) {
        base++;
      }
    }
    const auto *dim_imm = args[base].as<IntImmNode>();
    const auto *tag = args[0].as<StringImmNode>();
    if (dim_imm == nullptr || tag == nullptr || dim_imm->value < 1 ||
        dim_imm->value > 2) {
      return false;
    }
    if (args.size() != base + 1 + 2 * static_cast<size_t>(dim_imm->value)) {
      return false;
    }
    // Tag fields: dtype, dim, axis, isReuseSource
    std::string text = tag->value;
    size_t start = text.find('<');
    size_t end = text.find('>');
    if (start == std::string::npos || end == std::string::npos) {
      return false;
    }
    std::stringstream ss(text.substr(start + 1, end - start - 1));
    std::vector<std::string> fields;
    std::string field;
    while (std::getline(ss, field, ',')) {
      fields.push_back(field);
    }
    if (fields.size() < 3) {
      return false;
    }
    try {
      *axis = std::stoll(fields[2]);
    } catch (const std::exception &) {
      return false;
    }
    *offset = base + 1;
    *dim = dim_imm->value;
    return true;
  }

  // Whether the leading dimension of a view is the leading axis of its
  // buffer. A 1-D source is padded with a leading dimension only when it is
  // broadcast along axis 0; a view of a higher-rank buffer starts later.
  static bool ViewStartsAtLeadingAxis(const Buffer &buffer, int64_t dim,
                                      int64_t axis) {
    size_t rank = buffer->shape.size();
    if (rank == static_cast<size_t>(dim)) {
      return true;
    }
    return rank < static_cast<size_t>(dim) && axis == 1;
  }

  // Extract the UB buffer referenced by an access_ptr argument, if any
  Buffer ExtractUbBufferFromArg(const PrimExpr &arg) const {
    if (const CallNode *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr())) {
        if (const VarNode *var = call->args[1].as<VarNode>()) {
          for (const Buffer &buffer : ub_buffers_) {
            if (buffer->data.get() == var) {
              return buffer;
            }
          }
        }
      }
    }
    return Buffer();
  }

  // Keep the buffer whole on every VID
  void KeepWhole(const Buffer &buffer) {
    buffers_skip_vid_reduction_.insert(buffer);
    buffers_whole_on_vids_.insert(buffer);
  }

  // Make every buffer whole once one of the triggers is whole
  void KeepOperandsAlike(const Array<Buffer> &triggers,
                         const Array<Buffer> &buffers) {
    for (const Buffer &buffer : triggers) {
      if (buffers_skip_vid_reduction_.count(buffer) > 0) {
        for (const Buffer &operand : buffers) {
          KeepWhole(operand);
        }
        return;
      }
    }
  }

  // Whether the row offset of a view is driven by a loop that is split across
  // the VIDs. Such a loop gives every VID its own first view at a local row
  // offset, so the view must follow the split of its buffer.
  bool ViewFollowsSplitLoop(const PrimExpr &arg) {
    const CallNode *access = arg.as<CallNode>();
    if (access == nullptr || !access->op.same_as(builtin::tvm_access_ptr()) ||
        access->args.size() < 3) {
      return false;
    }
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> vars;
    PostOrderVisit(access->args[2], [&vars](const ObjectRef &node) {
      if (const auto *var = node.as<VarNode>()) {
        vars.insert(GetRef<Var>(var));
      }
    });
    auto is_split = [this](const Buffer &buffer) {
      return IsUbBuffer(buffer) &&
             buffers_skip_vid_reduction_.count(buffer) == 0;
    };
    for (const ForNode *loop : block_loops_) {
      if (vars.count(loop->loop_var) > 0 &&
          LoopVarUsedInUbFirstDim(loop->loop_var, loop->body, is_split,
                                  ub_buffers_)) {
        return true;
      }
    }
    return false;
  }

  void AnalyzeWholeBufferCall(const std::string &op_name, const CallNode *op) {
    if (op_name == "tl.ascend_broadcast") {
      size_t shape_offset;
      int64_t dim, axis;
      if (!GetBroadcastLayout(op->args, &shape_offset, &dim, &axis)) {
        return;
      }
      Buffer dst = ExtractUbBufferFromArg(op->args[1]);
      Buffer src = ExtractUbBufferFromArg(op->args[2]);
      const auto *src_rows = op->args[shape_offset + dim].as<IntImmNode>();
      const auto *dst_rows = op->args[shape_offset].as<IntImmNode>();
      // A single-row source holds one value per column that every row of the
      // destination needs, so each VID must read all of it. The buffer must
      // not extend beyond the leading dimension of the view: a view of a
      // higher-rank buffer starts at a later axis and follows the split of
      // that buffer instead. A row selected by a split loop is local to each
      // VID and must follow the split as well.
      if (src.defined() && src->shape.size() <= static_cast<size_t>(dim) &&
          src_rows && src_rows->value == 1 &&
          !(dst_rows && dst_rows->value == 1) &&
          !ViewFollowsSplitLoop(op->args[2])) {
        KeepWhole(src);
        return;
      }
      Array<Buffer> operands;
      if (dst.defined()) {
        operands.push_back(dst);
      }
      if (src.defined()) {
        operands.push_back(src);
      }
      KeepOperandsAlike(operands, operands);
      return;
    }

    // The scratch of a reduce follows its operands but never drives them
    Array<Buffer> operands, followers;
    if (IsTileOp(op_name) || op_name == "tl.ascend_reduce") {
      for (size_t i = 0; i < op->args.size(); ++i) {
        Buffer buffer = ExtractUbBufferFromArg(op->args[i]);
        if (!buffer.defined()) {
          continue;
        }
        if (op_name == "tl.ascend_reduce" && i == 3) {
          followers.push_back(buffer);
        } else {
          operands.push_back(buffer);
        }
      }
    } else if (op_name == "tl.ascend_copy") {
      for (size_t i = 0; i < 2 && i < op->args.size(); ++i) {
        const auto *region = op->args[i].as<CallNode>();
        const auto *load =
            region ? region->args[0].as<BufferLoadNode>() : nullptr;
        if (load == nullptr || !IsUbBuffer(load->buffer)) {
          return;
        }
        operands.push_back(load->buffer);
      }
    } else {
      return;
    }
    Array<Buffer> buffers = operands;
    buffers.insert(buffers.end(), followers.begin(), followers.end());
    KeepOperandsAlike(operands, buffers);
  }

  // The extent of a loop over rows follows the row split, so every UB buffer
  // it indexes in the first dimension must be split alike
  void KeepLoopBuffersAlike(const ForNode *loop) {
    Array<Buffer> buffers;
    auto collect = [this, &loop, &buffers](const ObjectRef &node) -> bool {
      Buffer buffer;
      Array<PrimExpr> indices;
      if (const auto *load = node.as<BufferLoadNode>()) {
        buffer = load->buffer;
        indices = load->indices;
      } else if (const auto *store = node.as<BufferStoreNode>()) {
        buffer = store->buffer;
        indices = store->indices;
      } else {
        return true;
      }
      if (!indices.empty() && IsUbBuffer(buffer)) {
        if (const auto *var = indices[0].as<VarNode>();
            var && var == loop->loop_var.get()) {
          buffers.push_back(buffer);
        }
      }
      return true;
    };
    PreOrderVisit(loop->body, collect);
    KeepOperandsAlike(buffers, buffers);
  }

  Stmt VisitStmt_(const BlockNode *op) override {
    if (op->name_hint == "root") {
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }
    // Non-vid reduce mode and vid number is 2, no custom processing required
    if (threads_cnt_ != 2) {
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }

    AnalyzeBlockBuffers(op->alloc_buffers, op->body);

    if (op->alloc_buffers.defined()) {
      for (const Buffer &buffer : op->alloc_buffers) {
        if (NeedsVidReduction(buffer)) {
          Buffer new_buffer = ModifyBufferShape(buffer);
          origin_to_new_buffer_[buffer] = new_buffer;
        }
      }
    }

    Stmt new_body = this->VisitStmt(op->body);
    Array<Buffer> new_alloc_buffers;
    if (op->alloc_buffers.defined()) {
      for (const Buffer &buffer : op->alloc_buffers) {
        auto it = origin_to_new_buffer_.find(buffer);
        if (it != origin_to_new_buffer_.end()) {
          new_alloc_buffers.push_back(it->second);
        } else {
          new_alloc_buffers.push_back(buffer);
        }
      }
    }

    ObjectPtr<BlockNode> new_block = make_object<BlockNode>(*op);
    new_block->body = new_body;
    new_block->alloc_buffers = new_alloc_buffers;

    // Modify reads/writes BufferRegion for GM buffers
    Array<BufferRegion> new_reads = ModifyBufferRegions(op->reads);
    Array<BufferRegion> new_writes = ModifyBufferRegions(op->writes);
    if (!new_reads.same_as(op->reads)) {
      new_block->reads = new_reads;
    }
    if (!new_writes.same_as(op->writes)) {
      new_block->writes = new_writes;
    }

    return Stmt(new_block);
  }

  // Modify BufferRegions for GM buffers that have offset info
  Array<BufferRegion> ModifyBufferRegions(const Array<BufferRegion> &regions) {
    Array<BufferRegion> new_regions = regions;
    bool modified = false;

    for (size_t i = 0; i < regions.size(); ++i) {
      const BufferRegion &region = regions[i];
      auto it = gm_buffer_offset_info_.find(region->buffer);
      if (it != gm_buffer_offset_info_.end()) {
        Buffer ub_buf = it->second;
        int ub_dims = ub_buf->shape.size();

        // Get modified UB buffer shape, skip if not found
        auto ub_it = origin_to_new_buffer_.find(ub_buf);
        if (ub_it == origin_to_new_buffer_.end()) {
          continue;
        }
        Buffer modified_ub_buf = ub_it->second;

        // Calculate target dimension (same logic as ascend_copy)
        int gm_dims = region->region.size();
        int target_dim = gm_dims - ub_dims;

        Array<Range> new_ranges = region->region;
        const Range &old_range = new_ranges[target_dim];
        PrimExpr new_min = old_range->min + vid_ * modified_ub_buf->shape[0];
        new_ranges.Set(target_dim,
                       Range::FromMinExtent(new_min, old_range->extent));

        new_regions.Set(i, BufferRegion(region->buffer, new_ranges));
        modified = true;
      }
    }

    return modified ? new_regions : regions;
  }

  BufferLoad ModifyBufferLoadIndices(const BufferLoad &load, size_t ub_dims,
                                     const Buffer &ub_buf) {
    Buffer buf = load->buffer;
    // If it's not a ub buffer, it could be L1/L0C. If it's not a GM buffer, no
    // action is needed.
    if (buf.scope() != "global") {
      return load;
    }
    auto ub_it = origin_to_new_buffer_.find(ub_buf);
    if (ub_it == origin_to_new_buffer_.end()) {
      return load;
    }
    Buffer modified_ub_buf = ub_it->second;

    Array<PrimExpr> new_indices;
    // 1. Recursively process original indices (sub-expressions included)
    for (const PrimExpr &idx : load->indices) {
      new_indices.push_back(VisitExpr(idx));
    }

    // 2. Add vid to the (size - dims)-th dimension
    ICHECK(new_indices.size() >= ub_dims)
        << "[Error]<ascend_vid_reduction.cc>: ub dims may not be more than gm "
           "dims!";
    int target_dim = new_indices.size() - ub_dims;
    new_indices.Set(
        target_dim,
        new_indices[target_dim] +
            vid_ * modified_ub_buf->shape[0] // Insert vid (vector core ID)
    );

    // 3. Refactor BufferLoad
    return BufferLoad(load->buffer, new_indices);
  }

  bool ExtentIsEqualOne(const PrimExpr &extent) {
    PrimExpr simplified_extent = analyzer_->Simplify(extent);
    ICHECK(simplified_extent.defined())
        << "[Error]<ascend_vid_reduction.cc>: Fail to simplify the extent."
        << "Extent: " << extent;
    const IntImmNode *imm = simplified_extent.as<IntImmNode>();
    ICHECK(imm != nullptr) << "[Error]<ascend_vid_reduction.cc>: Extent is not "
                              "IntImm after simplify."
                           << "Extent: " << extent
                           << " Simplified extent: " << simplified_extent;
    return imm->value == 1;
  }

  // Extract buffer from access_ptr call argument
  // Only check origin_to_new_buffer_ keys (original buffers)
  // Note: origin_to_new_buffer_ keys and values share the same data (Var),
  // so we can match by buffer.data
  Buffer ExtractBufferFromArg(const PrimExpr &arg) const {
    if (const CallNode *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr())) {
        // access_ptr args: [access_mask, buffer_data, offset, extent, ...]
        // buffer_data is usually at index 1
        if (call->args.size() >= 2) {
          if (const VarNode *var = call->args[1].as<VarNode>()) {
            // Find buffer by data var in origin_to_new_buffer_ keys (original
            // buffers)
            for (const auto &pair : origin_to_new_buffer_) {
              if (pair.first->data.get() == var) {
                return pair.first; // Return original buffer
              }
            }
          }
        }
      }
    }
    return Buffer();
  }

  // Check if tvm_access_ptr has offset == 0
  bool AccessPtrOffsetIsZero(const PrimExpr &arg) const {
    if (const CallNode *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr())) {
        if (call->args.size() >= 3) {
          PrimExpr offset = call->args[2];
          PrimExpr simplified = analyzer_->Simplify(offset);
          if (const IntImmNode *offset_imm = simplified.as<IntImmNode>()) {
            return offset_imm->value == 0;
          }
        }
      }
    }
    return false;
  }

  // Whether vid reduction actually halved the buffer's first extent.
  // ModifyExtents clamps a first extent of 1 (1 / 2 -> 0 -> 1), leaving the
  // buffer shape unchanged. Such a buffer still holds the full per-AIV
  // data, so sizes derived from it (tile-op count, access_ptr extent) must
  // not be halved again.
  bool BufferShapeWasHalved(const Buffer &origin,
                            const Buffer &modified) const {
    if (origin->shape.empty() || modified->shape.empty()) {
      return false;
    }
    PrimExpr old_first = analyzer_->Simplify(origin->shape[0]);
    PrimExpr new_first = analyzer_->Simplify(modified->shape[0]);
    return !analyzer_->CanProve(old_first == new_first);
  }

  // Whether the vid-reduced buffer registered for `buf` had its shape
  // actually halved (see BufferShapeWasHalved).
  bool RegisteredShapeWasHalved(const Buffer &buf) const {
    auto it = origin_to_new_buffer_.find(buf);
    return it != origin_to_new_buffer_.end() &&
           BufferShapeWasHalved(it->first, it->second);
  }

  // Whether this access_ptr covers the whole original buffer, i.e. its
  // extent equals the product of the original shape. Combined with
  // offset == 0 this means "starts at the buffer beginning and touches all
  // of it"; only such accesses are split across the two AIVs.
  bool AccessPtrCoversWholeBuffer(const CallNode *access,
                                  const Buffer &origin) const {
    if (access->args.size() < 4 || origin->shape.empty()) {
      return false;
    }
    PrimExpr total = IntImm(access->args[3].dtype(), 1);
    for (const PrimExpr &dim : origin->shape) {
      total = total * dim;
    }
    // The pointer extent is expressed in units of the access dtype, while
    // the buffer shape is in units of the buffer dtype (a workspace arena,
    // for example, is a uint8 buffer viewed through a float32 pointer).
    // Compare the two byte counts instead of the element counts.
    PrimExpr extent_bytes =
        access->args[3] *
        IntImm(access->args[3].dtype(), access->args[0].dtype().bytes());
    PrimExpr buffer_bytes =
        total * IntImm(access->args[3].dtype(), origin->dtype.bytes());
    return analyzer_->CanProveEqual(extent_bytes, buffer_bytes);
  }

  // Whether `arg` is a whole-original-buffer access to a buffer whose shape
  // was actually halved. Only these accesses are split across the two AIVs;
  // a zero-offset partial slice (e.g. the first row) is replicated on both
  // AIVs and keeps its full size.
  bool IsWholeHalvedAccess(const PrimExpr &arg) const {
    const CallNode *access = arg.as<CallNode>();
    if (access == nullptr || !access->op.same_as(builtin::tvm_access_ptr()) ||
        access->args.size() < 4) {
      return false;
    }
    Buffer buf = ExtractBufferFromArg(arg);
    if (!buf.defined()) {
      return false;
    }
    auto it = origin_to_new_buffer_.find(buf);
    if (it == origin_to_new_buffer_.end()) {
      return false;
    }
    return BufferShapeWasHalved(it->first, it->second) &&
           AccessPtrOffsetIsZero(arg) &&
           AccessPtrCoversWholeBuffer(access, it->first);
  }

  // Whether the tile op's element count (its last argument) must be halved
  // for the two AIVs. The count is a single range applied to every operand,
  // so it may only be halved when every count-sized operand access is a
  // whole original-buffer access to an actually-halved buffer. A zero-offset
  // partial slice (e.g. the first row of a larger buffer) is replicated on
  // both AIVs and keeps its full size. Auxiliary pointers whose extent
  // differs from the count (workspace slot, scalar source, ...) are ignored.
  bool HasModifiedBuffer(const CallNode *op) const {
    if (op->args.empty()) {
      return false;
    }
    const PrimExpr &count = op->args.back();
    bool found = false;
    for (const PrimExpr &arg : op->args) {
      const CallNode *access = arg.as<CallNode>();
      if (access == nullptr || !access->op.same_as(builtin::tvm_access_ptr()) ||
          access->args.size() < 4) {
        continue;
      }
      if (!analyzer_->CanProveEqual(access->args[3], count)) {
        continue;
      }
      if (!IsWholeHalvedAccess(arg)) {
        return false;
      }
      found = true;
    }
    return found;
  }

  // Check if the operation is a tile op that needs size modification
  // Only include operations whose last argument is size calculated from buffer
  // shape and has size_0 == size_1 assertion
  bool IsTileOp(const std::string &op_name) const {
    static const std::set<std::string> tile_ops = {
        // binary_op: size = math.prod(dst_extent), assert size_0 == size_1
        "tl.ascend_add", "tl.ascend_adds", "tl.ascend_mul", "tl.ascend_muls",
        "tl.ascend_sub", "tl.ascend_subs", "tl.ascend_div", "tl.ascend_divs",
        "tl.ascend_max", "tl.ascend_maxs", "tl.ascend_min", "tl.ascend_mins",
        "tl.ascend_bitwise_and", "tl.ascend_bitwise_or",
        // unary_op: size = math.prod(dst_extent), assert size_0 == size_1
        "tl.ascend_exp", "tl.ascend_ln", "tl.ascend_abs",
        "tl.ascend_reciprocal", "tl.ascend_sqrt", "tl.ascend_rsqrt",
        "tl.ascend_relu", "tl.ascend_bitwise_not",
        // scalar_op: size = math.prod(src0_extent), assert size_0 == size_2
        "tl.ascend_leaky_relu", "tl.ascend_axpy",
        // bitwise_shift: size = math.prod(src0_extent), assert size_0 == size_2
        "tl.ascend_bitwise_lshifts", "tl.ascend_bitwise_rshift",
        // compare: dst_size = math.prod(src0_extent)
        "tl.ascend_compare", "tl.ascend_compare_scalar",
        // sin/cos: size = math.prod(src_extent), assert size_0 == size_2
        "tl.ascend_sin", "tl.ascend_cos", "tl.ascend_fill",
        // cast/mul_add_dst/silu: last arg is the element count, all buffer
        // extents must match (see tilelang/language/ascend_tile.py)
        "tl.ascend_cast", "tl.ascend_mul_add_dst", "tl.ascend_silu",
        // sigmoid/round/clamp: last arg is the element count, buffer extents
        // must match (see tilelang/language/ascend_tile.py)
        "tl.ascend_sigmoid", "tl.ascend_round", "tl.ascend_clamp",
        "tl.ascend_clamp_max", "tl.ascend_clamp_min"};
    return tile_ops.find(op_name) != tile_ops.end();
  }

  // Modify the last argument (size) of tile operations
  PrimExpr ModifyTileOpSize(const CallNode *op) {
    Call tile_call = GetRef<Call>(op);
    Array<PrimExpr> new_args = tile_call->args;

    // Only modify size if the op involves modified buffer
    if (!HasModifiedBuffer(op)) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    size_t last_idx = new_args.size() - 1;
    PrimExpr last_arg = new_args[last_idx];

    PrimExpr simplified = analyzer_->Simplify(last_arg);
    if (const IntImmNode *int_imm = simplified.as<IntImmNode>()) {
      int64_t new_value = int_imm->value / threads_cnt_;
      if (new_value < 1)
        new_value = 1;
      new_args.Set(last_idx, IntImm(last_arg.dtype(), new_value));
    } else {
      new_args.Set(last_idx, VisitExpr(indexdiv(last_arg, threads_cnt_)));
    }

    for (size_t i = 0; i < last_idx; ++i) {
      new_args.Set(i, VisitExpr(new_args[i]));
    }

    return Call(tile_call->dtype, tile_call->op, new_args, tile_call->span);
  }

  BufferLoad ExtractBufferLoadFromRegion(const Call &region_call) const {
    ICHECK(region_call->args.size() >= 1)
        << "[Error]<ascend_vid_reduction.cc>: tl.region must have at least 1 "
           "arg (BufferLoad)";
    const BufferLoadNode *load_node = region_call->args[0].as<BufferLoadNode>();
    ICHECK(load_node != nullptr)
        << "[Error]<ascend_vid_reduction.cc>: BufferLoadNode is nullptr";
    return GetRef<BufferLoad>(load_node);
  }

  // Whether a reduce combines the rows (leading axis) of its source buffer
  static bool ReducesLeadingAxis(const Buffer &src, const std::string &param) {
    if (src->shape.empty()) {
      return false;
    }
    // A buffer with a single row is never split.
    if (const auto *rows = src->shape[0].as<IntImmNode>()) {
      if (rows->value == 1) {
        return false;
      }
    }
    if (src->shape.size() == 1) {
      return true;
    }
    if (src->shape.size() != 2) {
      return false;
    }
    // The tag ends with the reduction axis: "reduce_sum<float, M, N, dim>"
    size_t end = param.rfind('>');
    size_t comma = param.rfind(',');
    size_t axis = param.find_first_not_of(" \t", comma + 1);
    if (end == std::string::npos || comma == std::string::npos || comma > end ||
        axis == std::string::npos || axis >= end) {
      return false;
    }
    return param.compare(axis, end - axis, "0") == 0;
  }

  // Modify tl.ascend_reduce: if buffer is vid-reduced, divide M dimension by 2
  PrimExpr ModifyAscendReduce(const CallNode *op) {
    Call ascend_reduce = GetRef<Call>(op);

    // args[0]: string like "reduce_sum<float, 64, 64, -1>"
    // args[1]: out_ptr (tvm_access_ptr)
    // args[2]: buffer_ptr (tvm_access_ptr)
    // args[3]: tmp_ptr (tvm_access_ptr, optional)

    // Extract buffer from args[2] (tvm_access_ptr)
    Buffer buffer = ExtractBufferFromArg(ascend_reduce->args[2]);

    if (!buffer.defined()) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // Check if buffer is vid-reduced (only check origin_to_new_buffer_ keys)
    bool buffer_is_vid_reduced = origin_to_new_buffer_.count(buffer) > 0;
    if (!buffer_is_vid_reduced) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // Parse string parameter: "reduce_sum<float, 64, 64, -1>"
    if (!op->args[0].as<StringImmNode>()) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    StringImm param_str = Downcast<StringImm>(op->args[0]);
    std::string param = param_str->value;

    // The rows of a vid-reduced buffer are spread over the VIDs, so a
    // reduction along them would only yield a partial result on each VID.
    ICHECK(!ReducesLeadingAxis(buffer, param))
        << "[Error]<ascend_vid_reduction.cc>: threads=" << threads_cnt_
        << " splits the rows of UB buffer \"" << buffer->name
        << "\" across the vector cores, so \"" << param
        << "\" cannot produce a complete result. "
        << (buffer->shape.size() > 1
                ? "Reduce along the last axis instead, or use threads=1."
                : "Use threads=1 for this kernel.");

    // Find <...> part
    size_t start = param.find('<');
    size_t end = param.find('>');
    if (start == std::string::npos || end == std::string::npos) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    std::string content = param.substr(start + 1, end - start - 1);

    // Split by comma: dtype, M, N, dim
    std::vector<std::string> parts;
    std::stringstream ss(content);
    std::string part;
    while (std::getline(ss, part, ',')) {
      parts.push_back(part);
    }

    if (parts.size() < 4) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // parts[0]: dtype (e.g., "float")
    // parts[1]: M (e.g., "64")
    // parts[2]: N (e.g., "64")
    // parts[3]: dim (e.g., "-1")

    std::string dtype = parts[0];
    std::string M_str = parts[1];
    std::string N = parts[2];
    std::string dim = parts[3];

    // Trim leading/trailing spaces
    auto trim = [](std::string s) -> std::string {
      size_t start = s.find_first_not_of(" \t");
      if (start == std::string::npos)
        return std::string("");
      size_t end = s.find_last_not_of(" \t");
      return s.substr(start, end - start + 1);
    };
    dtype = trim(dtype);
    M_str = trim(M_str);
    N = trim(N);
    dim = trim(dim);

    // Try to parse M as integer
    long long M;
    try {
      M = std::stoll(M_str);
    } catch (const std::exception &e) {
      // M is not an integer (e.g., symbolic variable like "v_block")
      // Skip modification for symbolic M
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // Divide M by 2
    long long new_M = M / threads_cnt_;
    if (new_M < 1)
      new_M = 1;

    // Rebuild string: "reduce_sum<float, 32, 64, -1>"
    std::string new_param = param.substr(0, start + 1) + dtype + ", " +
                            std::to_string(new_M) + ", " + N + ", " + dim + ">";

    // Build new Call
    Array<PrimExpr> new_args = ascend_reduce->args;
    new_args.Set(0, StringImm(new_param));
    for (size_t i = 1; i < new_args.size(); ++i) {
      new_args.Set(i, VisitExpr(new_args[i]));
    }

    return Call(ascend_reduce->dtype, ascend_reduce->op, new_args,
                ascend_reduce->span);
  }

  // Divide an extent by the vector count, keeping at least one row
  PrimExpr DivideByThreads(const PrimExpr &extent) {
    PrimExpr simplified = analyzer_->Simplify(extent);
    if (const IntImmNode *int_imm = simplified.as<IntImmNode>()) {
      int64_t new_value = int_imm->value / threads_cnt_;
      if (new_value < 1) {
        new_value = 1;
      }
      return IntImm(extent.dtype(), new_value);
    }
    return indexdiv(extent, threads_cnt_);
  }

  // Modify tl.ascend_broadcast: the shape arguments of a vid-reduced operand
  // must follow its halved first dimension
  PrimExpr ModifyAscendBroadcast(const CallNode *op) {
    Call broadcast = GetRef<Call>(op);
    size_t shape_offset;
    int64_t dim, axis;
    if (!GetBroadcastLayout(broadcast->args, &shape_offset, &dim, &axis)) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    Array<PrimExpr> new_args = broadcast->args;
    // args[1] is dst and args[2] is src, and their shapes follow in that order.
    // Only a view of the whole buffer that starts at its leading axis follows
    // the row split of that buffer; a view of some of its rows is either
    // local to a VID or replicated, and keeps its row count.
    for (size_t i = 0; i < 2; ++i) {
      Buffer buffer = ExtractBufferFromArg(broadcast->args[1 + i]);
      if (buffer.defined() && ViewStartsAtLeadingAxis(buffer, dim, axis) &&
          IsWholeHalvedAccess(broadcast->args[1 + i])) {
        size_t index = shape_offset + i * dim;
        new_args.Set(index, DivideByThreads(new_args[index]));
      }
    }
    for (size_t i = 0; i < new_args.size(); ++i) {
      new_args.Set(i, VisitExpr(new_args[i]));
    }

    return Call(broadcast->dtype, broadcast->op, new_args, broadcast->span);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (threads_cnt_ != 2) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // Handle tvm_access_ptr: modify extent if buffer is in
    // origin_to_new_buffer_
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      const VarNode *buffer_var = op->args[1].as<VarNode>();

      // Check if this buffer is in origin_to_new_buffer_
      Buffer matched_buffer;
      for (const auto &pair : origin_to_new_buffer_) {
        if (pair.first->data.get() == buffer_var) {
          matched_buffer = pair.first;
          break;
        }
      }

      if (matched_buffer.defined()) {
        // Check offset (args[2]): only modify extent when offset == 0
        PrimExpr offset = op->args[2];
        PrimExpr simplified_offset = analyzer_->Simplify(offset);
        bool offset_is_zero = false;
        if (const IntImmNode *offset_imm = simplified_offset.as<IntImmNode>()) {
          offset_is_zero = (offset_imm->value == 0);
        }

        if (!offset_is_zero) {
          // offset != 0: accessing different positions in loop, no need to
          // modify extent
          return IRMutatorWithAnalyzer::VisitExpr_(op);
        }

        // Only halve the extent when this access really covers the whole
        // original buffer of an actually-halved buffer. A zero-offset
        // partial slice (e.g. the first row) is replicated on both AIVs and
        // keeps its full extent, so tile-op sizes stay consistent with the
        // data actually touched by the op.
        if (!RegisteredShapeWasHalved(matched_buffer) ||
            !AccessPtrCoversWholeBuffer(op, matched_buffer)) {
          return IRMutatorWithAnalyzer::VisitExpr_(op);
        }

        // offset == 0: modify extent (args[3]) by dividing by threads_cnt_
        PrimExpr extent = op->args[3];
        PrimExpr simplified = analyzer_->Simplify(extent);
        PrimExpr new_extent;
        if (const IntImmNode *int_imm = simplified.as<IntImmNode>()) {
          int64_t new_value = int_imm->value / threads_cnt_;
          if (new_value < 1)
            new_value = 1;
          new_extent = IntImm(extent.dtype(), new_value);
        } else {
          new_extent = VisitExpr(indexdiv(extent, threads_cnt_));
        }

        Array<PrimExpr> new_args = op->args;
        new_args.Set(3, new_extent);
        return Call(op->dtype, op->op, new_args, op->span);
      }
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    const OpNode *call_op = op->op.as<OpNode>();
    if (!call_op) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    std::string op_name = call_op->name;

    if (IsTileOp(op_name)) {
      return ModifyTileOpSize(op);
    }

    // Handle tl.ascend_reduce: modify M dimension if buffer is vid-reduced
    if (op_name == "tl.ascend_reduce") {
      return ModifyAscendReduce(op);
    }

    if (op_name == "tl.ascend_broadcast") {
      return ModifyAscendBroadcast(op);
    }

    if (op_name != "tl.ascend_copy") {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    Call ascend_copy = GetRef<Call>(op);

    // Extract the two tl.region CallNodes for src and dst
    Call src_region = Downcast<Call>(ascend_copy->args[0]);
    Call dst_region = Downcast<Call>(ascend_copy->args[1]);
    ICHECK(Downcast<Op>(src_region->op)->name == "tl.region")
        << "args[0] must be tl.region";
    ICHECK(Downcast<Op>(dst_region->op)->name == "tl.region")
        << "args[1] must be tl.region";

    // Extract BufferLoad and Buffer from the two regions
    BufferLoad src_load = ExtractBufferLoadFromRegion(src_region);
    BufferLoad dst_load = ExtractBufferLoadFromRegion(dst_region);
    Buffer src_buf = src_load->buffer;
    Buffer dst_buf = dst_load->buffer;

    // Check if there is exactly one UB Buffer
    bool src_is_ub = IsUbBuffer(src_buf);
    bool dst_is_ub = IsUbBuffer(dst_buf);
    bool src_was_vid_reduced = origin_to_new_buffer_.count(src_buf) > 0;
    bool dst_was_vid_reduced = origin_to_new_buffer_.count(dst_buf) > 0;

    // Handle UB -> UB case where both buffers are vid-reduced
    if (src_is_ub && dst_is_ub && src_was_vid_reduced && dst_was_vid_reduced) {
      int src_dims = src_buf->shape.size();
      int dst_dims = dst_buf->shape.size();

      // Refactor src UB Region
      Array<PrimExpr> src_region_args = src_region->args;
      size_t src_target_idx = src_region_args.size() - src_dims;
      for (size_t i = 0; i < src_region_args.size(); i++) {
        if (i == src_target_idx) {
          if (ExtentIsEqualOne(src_region_args[i])) {
            src_region_args.Set(i, VisitExpr(src_region_args[i]));
          } else {
            src_region_args.Set(
                i, VisitExpr(indexdiv(src_region_args[i], threads_cnt_)));
          }
        } else {
          src_region_args.Set(i, VisitExpr(src_region_args[i]));
        }
      }
      Call modified_src_region = Call(src_region->dtype, src_region->op,
                                      src_region_args, src_region->span);

      // Refactor dst UB Region
      Array<PrimExpr> dst_region_args = dst_region->args;
      size_t dst_target_idx = dst_region_args.size() - dst_dims;
      for (size_t i = 0; i < dst_region_args.size(); i++) {
        if (i == dst_target_idx) {
          if (ExtentIsEqualOne(dst_region_args[i])) {
            dst_region_args.Set(i, VisitExpr(dst_region_args[i]));
          } else {
            dst_region_args.Set(
                i, VisitExpr(indexdiv(dst_region_args[i], threads_cnt_)));
          }
        } else {
          dst_region_args.Set(i, VisitExpr(dst_region_args[i]));
        }
      }
      Call modified_dst_region = Call(dst_region->dtype, dst_region->op,
                                      dst_region_args, dst_region->span);

      // Refactor tl.ascend_copy
      Array<PrimExpr> new_copy_args = ascend_copy->args;
      new_copy_args.Set(0, modified_src_region);
      new_copy_args.Set(1, modified_dst_region);
      for (size_t i = 2; i < new_copy_args.size(); ++i) {
        new_copy_args.Set(i, VisitExpr(new_copy_args[i]));
      }

      return Call(ascend_copy->dtype, ascend_copy->op, new_copy_args,
                  ascend_copy->span);
    }

    bool only_one_ub = (src_is_ub && !dst_is_ub) || (!src_is_ub && dst_is_ub);
    if (!only_one_ub) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    // Locate the non-UB region and modify the indices of its
    // BufferLoad
    Buffer ub_buf = src_is_ub ? src_buf : dst_buf;
    Buffer gm_buf = src_is_ub ? dst_buf : src_buf;
    BufferLoad gm_load = src_is_ub ? dst_load : src_load;

    bool ub_was_vid_reduced = origin_to_new_buffer_.count(ub_buf) > 0;

    bool gm_indices_contain_ub_load =
        IndicesContainUbBufferLoad(gm_load->indices, ub_buffers_);

    if (gm_indices_contain_ub_load) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // Handle case where UB was not vid-reduced
    // Check if GM indices contain loop variable and needs vid offset
    if (!ub_was_vid_reduced) {
      if (gm_buf.scope() != "global") {
        return IRMutatorWithAnalyzer::VisitExpr_(op);
      }
      Array<PrimExpr> new_gm_indices = gm_load->indices;
      bool indices_modified = false;

      for (const auto &loop_info : current_loops_) {
        Var loop_var = loop_info.first;
        PrimExpr loop_extent = loop_info.second;

        int dim = FindLoopVarDimInGmIndices(gm_load->indices, loop_var);
        if (dim >= 0 && dim < static_cast<int>(gm_buf->shape.size())) {
          // Check if loop_extent * threads_cnt <= gm_dim_size
          if (GmDimNeedsVidOffset(gm_buf->shape[dim], loop_extent)) {
            PrimExpr offset = vid_ * loop_extent;
            new_gm_indices.Set(dim, new_gm_indices[dim] + offset);
            indices_modified = true;
          }
        }
      }

      if (indices_modified) {
        BufferLoad modified_gm_load = BufferLoad(gm_buf, new_gm_indices);
        gm_buffer_offset_info_[gm_buf] = ub_buf;

        // Refactor GM Region
        Call gm_region = src_is_ub ? dst_region : src_region;
        Array<PrimExpr> gm_region_args = gm_region->args;
        gm_region_args.Set(0, VisitExpr(modified_gm_load));
        for (size_t i = 1; i < gm_region_args.size(); ++i) {
          gm_region_args.Set(i, VisitExpr(gm_region_args[i]));
        }
        Call modified_gm_region = Call(gm_region->dtype, gm_region->op,
                                       gm_region_args, gm_region->span);

        // Refactor UB Region (no changes needed since UB was not vid-reduced)
        Call ub_region = src_is_ub ? src_region : dst_region;
        Array<PrimExpr> ub_region_args = ub_region->args;
        for (size_t i = 0; i < ub_region_args.size(); i++) {
          ub_region_args.Set(i, VisitExpr(ub_region_args[i]));
        }
        Call modified_ub_region = Call(ub_region->dtype, ub_region->op,
                                       ub_region_args, ub_region->span);

        // Refactor tl.ascend_copy
        Array<PrimExpr> new_copy_args = ascend_copy->args;
        if (src_is_ub) {
          new_copy_args.Set(0, modified_ub_region);
          new_copy_args.Set(1, modified_gm_region);
        } else {
          new_copy_args.Set(0, modified_gm_region);
          new_copy_args.Set(1, modified_ub_region);
        }
        for (size_t i = 2; i < new_copy_args.size(); ++i) {
          new_copy_args.Set(i, VisitExpr(new_copy_args[i]));
        }

        return Call(ascend_copy->dtype, ascend_copy->op, new_copy_args,
                    ascend_copy->span);
      }

      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // Divide the extent at target_idx by threads_cnt_ when it is not 1.
    // All other args are just visited.
    //   target_idx = static_cast<size_t>(-1) skip extent reduction entirely
    //   arg0_override (optional) replaces args[0] (typically a modified
    //     BufferLoad) before visiting.
    auto reduce_region_extents = [&](const Call &region, size_t target_idx,
                                     PrimExpr arg0_override =
                                         PrimExpr()) -> Call {
      Array<PrimExpr> args = region->args;
      for (size_t i = 0; i < args.size(); i++) {
        if (i == 0 && arg0_override.defined()) {
          args.Set(i, VisitExpr(arg0_override));
        } else if (i == target_idx && !ExtentIsEqualOne(args[i])) {
          args.Set(i, VisitExpr(indexdiv(args[i], threads_cnt_)));
        } else {
          args.Set(i, VisitExpr(args[i]));
        }
      }
      return Call(region->dtype, region->op, args, region->span);
    };

    int ub_dims = ub_buf->shape.size();
    BufferLoad modified_load =
        ModifyBufferLoadIndices(gm_load, ub_dims, ub_buf);

    // Record GM buffer offset info for later use in BlockNode reads/writes
    gm_buffer_offset_info_[gm_buf] = ub_buf;

    // If it's not a UB buffer, it could be L1/L0C.
    // If it's not a GM buffer, no action is needed.
    Call target_region = src_is_ub ? dst_region : src_region;
    size_t target_idx = (gm_buf.scope() == "global")
                            ? (target_region->args.size() - ub_dims)
                            : static_cast<size_t>(-1);
    Call modified_region =
        reduce_region_extents(target_region, target_idx, modified_load);

    // Refactor UB Region
    Call ub_region = src_is_ub ? src_region : dst_region;
    size_t ub_target_idx = ub_region->args.size() - ub_dims;
    Call modified_ub_region = reduce_region_extents(ub_region, ub_target_idx);

    // Refactor tl.ascend_copy
    Array<PrimExpr> new_copy_args = ascend_copy->args;
    if (src_is_ub) {
      new_copy_args.Set(0, VisitExpr(modified_ub_region)); // replace ub region
      new_copy_args.Set(1, VisitExpr(modified_region)); // replace target region
    } else {
      new_copy_args.Set(0, VisitExpr(modified_region));    // replace src region
      new_copy_args.Set(1, VisitExpr(modified_ub_region)); // replace ub region
    }

    for (size_t i = 2; i < new_copy_args.size(); ++i) {
      new_copy_args.Set(i, VisitExpr(new_copy_args[i]));
    }

    if (new_copy_args.size() > 5) {
      auto tmp_expr = ascend_copy->args[5];
      if (auto *tmp_call = tmp_expr.as<CallNode>();
          tmp_call && Downcast<Op>(tmp_call->op)->name == "tl.region") {
        Call tmp_region = Downcast<Call>(tmp_expr);
        BufferLoad tmp_load = ExtractBufferLoadFromRegion(tmp_region);
        if (IsUbBuffer(tmp_load->buffer) &&
            origin_to_new_buffer_.count(tmp_load->buffer) > 0) {
          int tmp_dims = tmp_load->buffer->shape.size();
          size_t tmp_target_idx = tmp_region->args.size() - tmp_dims;
          Call reduced_tmp = reduce_region_extents(tmp_region, tmp_target_idx);
          new_copy_args.Set(5, VisitExpr(reduced_tmp));
        }
      }
    }

    return Call(ascend_copy->dtype, ascend_copy->op, new_copy_args,
                ascend_copy->span);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto it = origin_to_new_buffer_.find(op->buffer);
    Array<PrimExpr> new_indices;
    for (const PrimExpr &idx : op->indices) {
      new_indices.push_back(VisitExpr(idx));
    }
    if (it != origin_to_new_buffer_.end()) {
      return BufferLoad(it->second, new_indices);
    }
    return BufferLoad(op->buffer, new_indices);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto it = origin_to_new_buffer_.find(op->buffer);
    PrimExpr new_value = VisitExpr(op->value);
    Array<PrimExpr> new_indices;
    for (const PrimExpr &idx : op->indices) {
      new_indices.push_back(VisitExpr(idx));
    }
    if (it != origin_to_new_buffer_.end()) {
      return BufferStore(it->second, new_value, new_indices);
    }
    return BufferStore(op->buffer, new_value, new_indices);
  }

  // Check if loop variable is used in vid-reduced UB buffer's first dimension
  // Analyze ORIGINAL body, check ORIGINAL buffers (keys in
  // origin_to_new_buffer_) Two cases:
  // 1. Loop var directly used as first index in BufferLoad/BufferStore
  // 2. Loop var used in tvm_access_ptr offset where offset/extent = loop_var
  bool LoopVarUsedInVidReducedUbFirstDim(const Var &loop_var,
                                         const Stmt &body) {
    return LoopVarUsedInUbFirstDim(
        loop_var, body,
        [this](const Buffer &buffer) {
          return origin_to_new_buffer_.count(buffer) > 0;
        },
        ub_buffers_);
  }

  // Whether `loop_var` selects rows of a split buffer, directly as the first
  // index of a BufferLoad/BufferStore or through a tvm_access_ptr whose
  // offset / extent equals the loop variable. `buffers` holds the buffers an
  // access_ptr may refer to and `is_split` decides which of them are split.
  bool LoopVarUsedInUbFirstDim(
      const Var &loop_var, const Stmt &body,
      const std::function<bool(const Buffer &)> &is_split,
      const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
          &buffers) {
    class LoopVarAnalyzer : public StmtExprVisitor {
    public:
      Var target_var;
      arith::Analyzer *analyzer;
      std::function<bool(const Buffer &)> is_split;
      const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers;
      bool found = false;

      LoopVarAnalyzer(const Var &var, arith::Analyzer *a,
                      const std::function<bool(const Buffer &)> &split_checker,
                      const std::unordered_set<Buffer, ObjectPtrHash,
                                               ObjectPtrEqual> &buffer_set)
          : target_var(var), analyzer(a), is_split(split_checker),
            buffers(buffer_set) {}

      void VisitExpr_(const BufferLoadNode *op) final {
        if (is_split(op->buffer)) {
          if (!op->indices.empty()) {
            const PrimExpr &first_idx = op->indices[0];
            if (const VarNode *v = first_idx.as<VarNode>()) {
              if (v == target_var.get()) {
                found = true;
                return;
              }
            }
          }
        }
        StmtExprVisitor::VisitExpr_(op);
      }

      void VisitStmt_(const BufferStoreNode *op) final {
        if (is_split(op->buffer)) {
          if (!op->indices.empty()) {
            const PrimExpr &first_idx = op->indices[0];
            if (const VarNode *v = first_idx.as<VarNode>()) {
              if (v == target_var.get()) {
                found = true;
                return;
              }
            }
          }
        }
        StmtExprVisitor::VisitStmt_(op);
      }

      void VisitExpr_(const CallNode *op) final {
        // Handle tvm_access_ptr: check if offset/extent equals loop_var
        if (!op->op.same_as(builtin::tvm_access_ptr()) || op->args.size() < 4) {
          StmtExprVisitor::VisitExpr_(op);
          return;
        }

        // Extract buffer from args[1] (buffer_data)
        const VarNode *buffer_var = op->args[1].as<VarNode>();
        if (!buffer_var) {
          StmtExprVisitor::VisitExpr_(op);
          return;
        }

        // Find the buffer this access refers to
        Buffer buffer;
        for (const Buffer &candidate : buffers) {
          if (candidate->data.get() == buffer_var) {
            buffer = candidate;
            break;
          }
        }

        if (!buffer.defined() || !is_split(buffer)) {
          StmtExprVisitor::VisitExpr_(op);
          return;
        }

        // Get offset and extent from access_ptr
        PrimExpr offset = op->args[2];
        PrimExpr extent = op->args[3];

        PrimExpr simplified_extent = analyzer->Simplify(extent);
        const IntImmNode *extent_imm = simplified_extent.as<IntImmNode>();
        if (!extent_imm || extent_imm->value == 0) {
          StmtExprVisitor::VisitExpr_(op);
          return;
        }

        // Check if offset / extent simplifies to loop_var
        PrimExpr division = analyzer->Simplify(indexdiv(offset, extent));
        const VarNode *v = division.as<VarNode>();
        if (v && v == target_var.get()) {
          found = true;
          return;
        }

        StmtExprVisitor::VisitExpr_(op);
      }
    };

    LoopVarAnalyzer analyzer(loop_var, analyzer_, is_split, buffers);
    analyzer(body);
    return analyzer.found;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    if (threads_cnt_ == 2) {
      // Step 1: Analyze whether vid reduction is needed (analyze original body)
      bool need_reduce =
          LoopVarUsedInVidReducedUbFirstDim(op->loop_var, op->body);

      // Step 2: Calculate the correct extent
      PrimExpr effective_extent = op->extent;
      if (need_reduce) {
        PrimExpr simplified = analyzer_->Simplify(op->extent);
        if (const IntImmNode *int_imm = simplified.as<IntImmNode>()) {
          int64_t new_value = int_imm->value / threads_cnt_;
          if (new_value < 1)
            new_value = 1;
          effective_extent = IntImm(op->extent.dtype(), new_value);
        } else {
          effective_extent = indexdiv(op->extent, threads_cnt_);
        }

        // Step 3: Only add vid-reduced loops to current_loops_
        current_loops_.push_back({op->loop_var, effective_extent});
      }

      // Step 4: Process the loop body
      Stmt new_body = VisitStmt(op->body);

      // Step 5: Pop on exit (if previously pushed)
      if (need_reduce) {
        current_loops_.pop_back();
      }

      // Step 6: Return the new ForNode
      return For(op->loop_var, op->min, effective_extent, op->kind, new_body,
                 op->thread_binding, op->annotations);
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  void ObserveThreadExtent(const AttrStmtNode *op) {
    if (op->attr_key == tvm::tir::attr::thread_extent) {
      if (const IterVarNode *iter_var_node = op->node.as<IterVarNode>()) {
        IterVar iter_var = GetRef<IterVar>(iter_var_node);
        if (iter_var->thread_tag == "threadIdx.x") {
          vid_ = iter_var->var;
          threads_cnt_ = Downcast<IntImm>(op->value)->value;
        }
      }
    }
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    ObserveThreadExtent(op);
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }
};

AscendVidReductionPlan AnalyzeAscendVidReduction(const PrimFunc &func) {
  return AscendVidReduction::Analyze(func);
}

tvm::transform::Pass AscendVidReduction() {
  auto pass_func = [=](PrimFunc f, IRModule m, PassContext ctx) {
    auto new_func = AscendVidReduction::Substitute(std::move(f), ctx);
    return new_func;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendVidReduction", {});
}

// regist host path
TVM_REGISTER_GLOBAL("tl.transform.AscendVidReduction")
    .set_body_typed(AscendVidReduction);

} // namespace tl
} // namespace tvm
