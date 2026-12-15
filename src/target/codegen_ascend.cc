// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file target/codegen.cc
 */

#include "codegen_ascend.h"
#include <tvm/arith/analyzer.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/registry.h>
#include <tvm/tir/index_map.h>
#include <tvm/tir/op.h>

#include <tvm/tir/expr.h>
#include <tvm/tir/stmt_functor.h>

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "utils.h"

#include "../op/ascend.h"
#include "../op/builtin.h"
#include "../transform/common/ascend_vector_mask.h"
#include "../transform/common/attr.h"

#include "arith/pattern_match.h"

namespace tvm {
namespace codegen {

#define ASCEND_A2A3_L0A_SIZE (65536)
#define ASCEND_A2A3_L0B_SIZE (65536)
#define ASCEND_A2A3_L1_SIZE (524032)
#define ASCEND_A2A3_L0C_SIZE (131072)
#define ASCEND_A2A3_UB_SIZE (196352)

#define ASCEND_A5_L0A_SIZE (ASCEND_A2A3_L0A_SIZE)
#define ASCEND_A5_L0B_SIZE (ASCEND_A2A3_L0B_SIZE)
#define ASCEND_A5_L1_SIZE (ASCEND_A2A3_L1_SIZE)
#define ASCEND_A5_L0C_SIZE (262144)
#define ASCEND_A5_UB_SIZE (262144)

std::string getType(const DataType &dtype) {
  if (dtype.is_float16()) {
    return "half";
  } else if (dtype.is_float()) {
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
  }
  LOG(FATAL) << "Unsupported data type: " << dtype;
  return "";
}

DataType GetAccessPtrDtype(const CallNode *access_ptr) {
  if (!access_ptr) {
    LOG(FATAL) << "access_ptr is nullptr";
  }
  if (access_ptr->args.empty()) {
    LOG(FATAL) << "access_ptr has no arguments";
  }
  auto type_arg = access_ptr->args[0];
  if (auto *call = type_arg.as<CallNode>()) {
    return call->dtype;
  } else if (auto *str = type_arg.as<StringImmNode>()) {
    return DataType(runtime::String2DLDataType(str->value));
  } else {
    LOG(FATAL) << "Unexpected type for access_ptr first argument: "
               << type_arg->GetTypeKey();
    return DataType();
  }
}

CodeGenTileLangAscend::CodeGenTileLangAscend(std::string platform) {
  restrict_keyword_ = "GM_ADDR";
  platform_ = platform;
}

void CodeGenTileLangAscend::PrintFuncPrefix(std::ostream &os) {
  os << "extern \"C\" __global__ __aicore__ ";
}

std::string CodeGenTileLangAscend::Finish() {
  if (platform_ == "M300") {
    decl_stream << "#include \"tl_templates/ascend/m300_common.h\"\n";
  } else {
    decl_stream << "#include \"tl_templates/ascend/common.h\"\n";
  }
  decl_stream << "#include \"acl/acl.h\"\n";
  decl_stream << "#include <runtime/rt_ffts.h>\n";
  if (enable_exception_dump_) {
    decl_stream << "#include \"tl_templates/ascend/exception_dump.h\"\n";
  }
  decl_stream << "using namespace Catlass;\n";
  decl_stream << "using uint = unsigned int;\n";
  decl_stream << "using uchar = unsigned char;\n";
  decl_stream << "using ushort = unsigned short;\n";
  decl_stream << "\n";
  std::ostringstream code;
  code << decl_stream.str();
  code << stream.str();
  return code.str();
}

void CodeGenTileLangAscend::VisitStmt_(const tir::ForNode *op) {
  auto flush = false;
  if (flush_out_) {
    flush = true;
    flush_out_ = false;
  }
  if (op->kind == tir::ForKind::kUnrolled) {
    PrintIndent();
    stream << "#pragma unroll\n";
  }
  std::string extent =
      PrintExpr(arith::Analyzer().Simplify(op->extent + op->min));
  PrintIndent();
  std::string vid = AllocVarID(op->loop_var.get());
  std::string start = PrintExpr(op->min);
  stream << "for (";
  PrintType(op->loop_var.dtype(), stream);
  stream << ' ' << vid << " = " << start << "; " << vid << " < " << extent
         << "; ++" << vid << ") {\n";
  int for_scope = BeginScope();
  PrintStmt(op->body);
  this->EndScope(for_scope);
  PrintIndent();
  stream << "}\n";
  if (flush) {
    while (!inst_.empty()) {
      PrintIndent();
      stream << inst_.back();
      inst_.pop_back();
    }
  }
}

void CodeGenTileLangAscend::PrintType(DataType t,
                                      std::ostream &os) { // NOLINT(*)
  int lanes = t.lanes();
  if (t.is_handle()) {
    ICHECK(t.is_scalar()) << "do not yet support vector types";
    os << "void*";
    return;
  }

  if (t.is_void()) {
    os << "void";
    return;
  }

  bool fail = false;
  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      enable_fp16_ = true;
      if (t.is_scalar()) {
        os << "half";
      } else if (lanes <= 8) {
        // Emit CUDA code to access fp16 vector elements.
        //
        // half4 is stored as uint2
        //
        // h4.x is emitted as *(half2*)(&(u2.x)).x
        // h4.y is emitted as *(half2*)(&(u2.x)).y
        // h4.z is emitted as *(half2*)(&(u2.y)).x
        // h4.w is emitted as *(half2*)(&(u2.y)).y
        //
        ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
        os << "uint" << lanes / 2;
      } else {
        fail = true;
      }
      break;
    case 32:
      if (lanes <= 4) {
        os << "float";
      } else if (lanes <= 8) {
        // Emit CUDA code to access fp32 vector elements for 4 < lanes <= 8.
        //
        // float8 is stored as ulonglong4
        //
        // f8.v1 is emitted as *(float2*)(&(ul4.x)).x
        // f8.v2 is emitted as *(float2*)(&(ul4.x)).y
        //
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for float type with lanes > 4";
        os << "ulonglong" << lanes / 2;
      } else {
        fail = true;
      }
      break;
    case 64:
      os << "double";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && (t.is_scalar() || t.bits() == 16))
      return;
    if (!fail && (lanes > 4 && lanes <= 8 && t.bits() == 32))
      return;
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  } else if (t.is_bfloat16()) {
    enable_bf16_ = true;
    if (t.is_scalar()) {
      os << "bfloat16_t";
    } else if (lanes <= 8) {
      ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
      os << "uint" << lanes / 2;
    } else {
      fail = true;
    }
    if (!fail)
      return;
  } else if (t.is_float8()) {
    enable_fp8_ = true;
    if (t.is_scalar()) {
      if (t.is_float8_e4m3fn()) {
        os << "float8_e4m3_t";
      } else if (t.is_float8_e5m2()) {
        os << "float8_e5m2_t";
      } else {
        fail = true;
      }
    } else {
      fail = true;
    }
    if (!fail)
      return;
    return;
  } else if (t == DataType::Bool()) {
    os << "bool";
    return;
  } else if (t.is_vector_bool()) {
    // CUDA does not support bool vectors.
    // Use ushort vectors to represent instead.
    int n = t.lanes();
    if (n <= 4) {
      os << "ushort" << n;
      return;
    }
  } else if (t.is_uint() || t.is_int()) {
    if (t.is_uint()) {
      os << "u";
    }
    switch (t.bits()) {
    case 1: {
      if (t.is_scalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        os << "int8_t";
        return;
      } else if (t.lanes() == 16) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 32) {
        os << "int";
        return;
      } else {
        LOG(FATAL) << "Cannot convert type " << t << " to CUDA type!";
      }
    }
    case 4: {
      if (t.is_scalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 4) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 8) {
        // directly 8 4-bit int in integer.
        os << "int";
        return;
      } else if (t.lanes() == 16) {
        os << "int2";
        return;
      } else if (t.lanes() == 32) {
        os << "int4";
        return;
      } else if (t.lanes() == 64) {
        os << "int8";
        return;
      } else {
        LOG(FATAL) << "Cannot convert type " << t << " to CUDA type!";
      }
    }
    case 8: {
      if (t.lanes() == 4) {
        // directly 4 8 bit int in integer.
        enable_int8_ = true;

        // We use int for int8x4 instead of char4 because using char4 is
        // likely to produce extra instructions to pack four int8 elements
        // into 32-bit data.
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        enable_int8_ = true;
        os << "int2";
        return;
      } else if (t.lanes() == 16) {
        enable_int8_ = true;
        os << "int4";
        return;
      } else if (!t.is_uint() && t.is_scalar()) {
        os << "signed char";
        break;
      } else {
        os << "char";
        break;
      }
    }
    case 16: {
      if (t.is_scalar()) {
        os << "short";
      } else if (t.lanes() <= 4) {
        os << "short" << lanes;
      } else if (t.lanes() <= 8) {
        // Emit CUDA code to access int16 vector elements.
        //
        // short4 is stored as int2
        //
        // s4.x is emitted as *(short2*)(&(i2.x)).x
        // s4.y is emitted as *(short2*)(&(i2.x)).y
        // s4.z is emitted as *(short2*)(&(i2.y)).x
        // s4.w is emitted as *(short2*)(&(i2.y)).y
        //
        ICHECK_EQ(t.lanes() % 2, 0)
            << "only support even lane for shorT type with lanes > 4";
        os << "int" << t.lanes() / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 32: {
      if (t.is_scalar()) {
        os << "int32_t";
      } else if (t.lanes() <= 4) {
        os << "int" << t.lanes();
      } else if (t.lanes() <= 8) {
        // Emit CUDA code to access int32 vector elements for 4 < lanes <= 8.
        //
        // int8 is stored as longlong4
        //
        // i8.v1 is emitted as *(int2*)(&(l4.x)).x
        // i8.v2 is emitted as *(int2*)(&(l4.x)).y
        //
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for int32 type with lanes > 4";
        os << "longlong" << lanes / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 64: {
      if (t.is_scalar()) {
        os << "int64_t";
      } else if (t.lanes() == 2) {
        os << "longlong2";
      } else if (t.lanes() == 3) {
        os << "longlong3";
      } else if (t.lanes() == 4) {
        os << "longlong4";
      }
      return;
    }
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1) {
      return;
    }
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to CUDA type";
}

void CodeGenTileLangAscend::PrintStorageScope(const std::string &scope,
                                              std::ostream &os) { // NOLINT(*)
}

void CodeGenTileLangAscend::VisitExpr_(const FloorDivNode *op,
                                       std::ostream &os) {
  os << "(";
  PrintExpr(op->a, os);
  os << " / ";
  PrintExpr(op->b, os);
  os << ")";
}

void CodeGenTileLangAscend::VisitExpr_(const FloorModNode *op,
                                       std::ostream &os) {
  os << "(";
  PrintExpr(op->a, os);
  os << " % ";
  PrintExpr(op->b, os);
  os << ")";
}

// Emit an INTEGER max/min as a ternary instead of the bare max(a, b) / min(a,
// b) CodeGenC produces: in the Ascend (bisheng/CANN) C++ environment those
// unqualified names are ambiguous for mixed integer widths (e.g. max(int64_t,
// int) from an int64 loop var and an int literal), and a ternary needs no
// overload resolution. We avoid std::max<T> because the generated AscendC
// kernel prelude does not include <algorithm>. Shared by MaxNode (">") and
// MinNode ("<").
void CodeGenTileLangAscend::PrintIntMinMaxTernary(const PrimExpr &a,
                                                  const PrimExpr &b,
                                                  const char *cmp,
                                                  std::ostream &os) {
  os << "(";
  PrintExpr(a, os);
  os << " " << cmp << " ";
  PrintExpr(b, os);
  os << " ? ";
  PrintExpr(a, os);
  os << " : ";
  PrintExpr(b, os);
  os << ")";
}

// Scope to SCALAR integer/uint (lanes == 1) so float and vector max/min keep
// CodeGenC's default (unchanged NaN / vector semantics), keeping the change
// strictly additive for everything else.
void CodeGenTileLangAscend::VisitExpr_(const MaxNode *op, std::ostream &os) {
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.lanes() == 1) {
    PrintIntMinMaxTernary(op->a, op->b, ">", os);
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

void CodeGenTileLangAscend::VisitExpr_(const MinNode *op, std::ostream &os) {
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.lanes() == 1) {
    PrintIntMinMaxTernary(op->a, op->b, "<", os);
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

void CodeGenTileLangAscend::VisitExpr_(const BufferLoadNode *op,
                                       std::ostream &os) {
  auto var_name = var_idmap_[op->buffer->data.get()];
  std::string scope = GetPtrStorageScope(op->buffer->data);
  if (scope == "local.var") {
    os << var_name;
  } else {
    // Flatten every index, not just the innermost one: a scalar access into a
    // multi-dimensional buffer such as table[b, i] otherwise drops the leading
    // dimensions and aliases every row onto row 0. OffsetOf is the identity for
    // a 1-D buffer, so single-dimension accesses are unchanged.
    os << var_name << ".GetValue("
       << PrintExpr(op->buffer.OffsetOf(op->indices).back()) << ")";
  }
}

void CodeGenTileLangAscend::VisitStmt_(const BufferStoreNode *op) {
  auto var_name = var_idmap_[op->buffer->data.get()];
  std::string scope = GetPtrStorageScope(op->buffer->data);
  if (scope == "local.var") {
    std::string value = PrintExpr(op->value);
    this->PrintIndent();
    this->stream << var_name << " = " << value << ";\n";
  } else {
    // See VisitExpr_(BufferLoadNode): flatten across all dimensions.
    std::string index = PrintExpr(op->buffer.OffsetOf(op->indices).back());
    std::string value = PrintExpr(op->value);
    this->PrintIndent();
    this->stream << var_name << ".SetValue(" << index << ", " << value
                 << ");\n";
  }
}

void CodeGenTileLangAscend::VisitExpr_(const CallNode *op, std::ostream &os) {
  if (op->op.same_as(builtin::large_uint_imm())) {
    ICHECK_EQ(op->args.size(), 2U);
    uint64_t low = static_cast<uint32_t>(Downcast<IntImm>(op->args[0])->value);
    uint64_t high = static_cast<uint32_t>(Downcast<IntImm>(op->args[1])->value);
    std::ostringstream literal;
    literal << "0x" << std::hex << ((high << 32U) | low) << "ULL";
    os << literal.str();
  } else if (op->op.same_as(tl::ascend_set_mask_mode()) ||
             op->op.same_as(tl::ascend_set_mask_payload())) {
    ICHECK(current_resource_scope_ == 1)
        << "Compiler-managed Vector-mask setter appeared outside an explicit "
           "AIV resource scope";
    ICHECK(platform_ == "A2" || platform_ == "A3" || platform_ == "M300")
        << "Compiler-managed Vector-mask setters are only valid for the "
           "A2/A3/M300 AscendC path";
    MaskSetterCodegen(op);
  } else if (tl::IsSelectedVectorTerminal(GetRef<Call>(op))) {
    ICHECK(current_resource_scope_ == 1)
        << "Selected Vector terminal appeared outside an explicit AIV "
           "legalization scope: "
        << GetRef<Call>(op);
    ICHECK(platform_ == "A2" || platform_ == "A3" || platform_ == "M300")
        << "Selected Vector terminals are only valid for the A2/A3/M300 "
           "AscendC path";
    Call selected = GetRef<Call>(op);
    EmitSelectedVectorTerminal(tl::SelectedCallView(selected));
  } else if ((platform_ == "A2" || platform_ == "A3" || platform_ == "M300") &&
             tl::RequiresSelectedVectorTerminal(GetRef<Call>(op))) {
    if (current_resource_scope_ == 1) {
      LOG(FATAL) << "Unselected compiler-managed Vector operation reached "
                    "AscendC codegen: "
                 << GetRef<Call>(op);
    }
    LOG(FATAL) << "Compiler-managed Vector operation must be inside an "
                  "explicit T.Scope(\"V\"); enable "
                  "tl.ascend_auto_cv_combine or scope it explicitly: "
               << GetRef<Call>(op);
  } else if (op->op.same_as(tl::ascend_bitwise_lshift())) {
    TensorBitwiseLShiftCodegen(op);
  } else if (op->op.same_as(builtin::call_extern())) {
    std::string op_name = Downcast<StringImm>(op->args[0])->value;
    if (op_name.find("tl::ascend::copy") != std::string::npos ||
        op_name.find("tl::ascend::atomic_add_ub_to_gm") != std::string::npos ||
        op_name.find("tl::ascend::atomic_add_l0c_to_gm") != std::string::npos) {
      CopyCodegen(op);
    } else if (op_name == "npu.fill") {
      this->PrintIndent();
    }
  } else if (op->op.same_as(tl::ascend_datacachecleanandinvalid_experiment())) {
    CreateDatacacheExperimentCodegen(op);
  } else if (EmitVectorHelper(op->op, op)) {
  } else if (op->op.same_as(tl::loop_break())) {
    this->PrintIndent();
    this->stream << "break;\n";
  } else if (op->op.same_as(tl::ascend_set_deq_scale())) {
    SetDeqScaleCodegen(op, "AscendC::SetDeqScale");
  } else if (op->op.same_as(tl::ascend_shmem_get_nbi())) {
    ShmemCodegen(op);
  } else if (op->op.same_as(tl::ascend_shmem_put_nbi())) {
    ShmemCodegen(op);
  } else if (op->op.same_as(tl::ascend_shmem_ub_get_nbi())) {
    ShmemCodegen(op);
  } else if (op->op.same_as(tl::ascend_shmem_ub_put_nbi())) {
    ShmemCodegen(op);
  } else if (op->op.same_as(tl::ascend_row_expand_mul())) {
    RowExpandMulCodegen(op);
  } else if (op->op.same_as(tl::ascend_wait_cross_flag())) {
    PrintOpCall(op, "AscendC::CrossCoreWaitFlag", {0, 0}, {0, 1});
  } else if (op->op.same_as(tl::ascend_set_cross_flag())) {
    SetCrossFlagCodegen(op);
  } else if (op->op.same_as(tl::ascend_wait_flag())) {
    FlagOpCodegen(op, "AscendC::WaitFlag");
  } else if (op->op.same_as(tl::ascend_set_flag())) {
    FlagOpCodegen(op, "AscendC::SetFlag");
  } else if (op->op.same_as(tl::ascend_pipe_barrier())) {
    PipeBarrierCodegen(op);
  } else if (op->op.same_as(tl::ascend_sync_all())) {
    PrintOpCall(op, "AscendC::SyncAll<false>", {0, 0}, {0, 0});
  } else if (op->op.same_as(tl::ascend_gemm_v0())) {
    GemmOpCodegen(op);
  } else if (op->op.same_as(tl::ascend_printf())) {
    PrintfOpCodegen(op, "AscendC::PRINTF");
  } else if (op->op.same_as(tl::ascend_dump_tensor())) {
    DumpTensorCodegen(op);
  } else if (op->op.same_as(tl::ascend_src_code())) {
    SrcCodeCodegen(op);
  } else if (op->op.same_as(tl::ascend_auto_barrier())) {
    AutoBarrierCodegen(op);
  } else if (op->op.same_as(tl::ascend_auto_set_flag())) {
    AutoFlagOpCodegen(op, "SetFlag");
  } else if (op->op.same_as(tl::ascend_auto_wait_flag())) {
    AutoFlagOpCodegen(op, "WaitFlag");
  } else if (op->op.same_as(tl::ascend_auto_set_cross_flag())) {
    AutoSetCrossFlagCodegen(op);
  } else if (op->op.same_as(tl::ascend_auto_wait_cross_flag())) {
    AutoWaitCrossFlagCodegen(op);
  } else if (op->op.same_as(tl::ascend_use_swizzle())) {
    UseSwizzleCodegen(op, os);
  } else if (op->op.same_as(tl::ascend_mma())) {
    MmaCodegen(op);
  } else if (op->op.same_as(tl::ascend_reinterpretcast())) {
    ReinterpretCastCodegen(op);
  } else if (op->op.same_as(tl::ascend_clamp_max())) {
    ClampMaxMinCodegen(op);
  } else if (op->op.same_as(tl::ascend_clamp_min())) {
    ClampMaxMinCodegen(op);
  } else if (op->op.same_as(tl::ascend_clamp())) {
    ClampCodegen(op);
  } else if (op->op.same_as(builtin::if_then_else())) {
    IfThenElseCodegen(op, os);
  } else {
    // tvm::Dump(op);
    CodeGenC::VisitExpr_(op, os);
  }
}

void CodeGenTileLangAscend::VisitStmt_(const AttrStmtNode *op) {
  bool m300_vid_loop = false;
  if (op->attr_key == "threadblock_swizzle_pattern") {
    this->PrintIndent();
    const StringImmNode *pattern = op->value.as<StringImmNode>();
    ICHECK(pattern);
    this->stream << this->block_id_ << " = " << pattern->value << "("
                 << this->block_id_ << ");\n";
    this->VisitStmt(op->body);
    return;
  } else if (op->attr_key == "thread_extent") {
    IterVar iv = Downcast<IterVar>(op->node);
    if (iv->thread_tag == "blockIdx.x" && iv->var->name_hint != "_") {
      this->block_id_ = AllocVarID(iv->var.get());
      this->PrintIndent();
      auto current_block_id = this->block_id_;
      if (this->use_swizzle_) {
        current_block_id = current_block_id + "_";
      }
      if (platform_ == "M300") {
        // dav-m300: launch a single block (blockDim = 1) and iterate the
        // virtual grid inside the kernel.
        this->core_num_ = PrintExpr(op->value);
        this->stream << "for (int " << current_block_id << " = 0; "
                     << current_block_id << " < " << this->core_num_ << "; ++"
                     << current_block_id << ") {\n";
        this->VisitStmt(op->body);
        this->PrintIndent();
        this->stream << "}\n";
        this->core_num_ = "1";
        return;
      }
      this->stream << "auto " << current_block_id
                   << " = AscendC::GetBlockIdx();\n";
      this->PrintIndent();
      this->stream << "if ASCEND_IS_AIV {\n";
      this->PrintIndent();
      if (cv_ratio_ != cv_1_1) {
        this->PrintIndent();
        this->stream << current_block_id << " = " << current_block_id
                     << " / 2;\n";
      }
      this->PrintIndent();
      this->stream << "}\n";

      this->core_num_ = PrintExpr(op->value);
    } else if (iv->thread_tag == "blockIdx.y" && iv->var->name_hint != "_") {
      auto vec_id_ = AllocVarID(iv->var.get());
      this->PrintIndent();
      if (platform_ == "M300") {
        // dav-m300 exposes a single AIV: iterate the virtual sub-blocks.
        this->stream << "for (int " << vec_id_ << " = 0; " << vec_id_ << " < "
                     << PrintExpr(op->value) << "; ++" << vec_id_ << ") {\n";
        m300_vid_loop = true;
      } else {
        this->stream << "auto " << vec_id_ << " = AscendC::GetSubBlockIdx();\n";
      }
    } else if (iv->thread_tag == "threadIdx.x") {
      auto vec_id_ = AllocVarID(iv->var.get());
      this->PrintIndent();
      if (platform_ == "M300") {
        this->stream << "for (int " << vec_id_ << " = 0; " << vec_id_ << " < "
                     << PrintExpr(op->value) << "; ++" << vec_id_ << ") {\n";
        m300_vid_loop = true;
      } else {
        this->stream << "auto " << vec_id_ << " = AscendC::GetSubBlockIdx();\n";
      }
    }
    this->VisitStmt(op->body);
    if (m300_vid_loop) {
      this->PrintIndent();
      this->stream << "}\n";
    }
    return;
  } else if (op->attr_key == "resource_scope") {
    auto resource_id = Downcast<IntImm>(op->value)->value;
    auto resource_name = resource_id == 0 ? "AIC" : "AIV";
    int saved_resource_scope = current_resource_scope_;
    current_resource_scope_ = static_cast<int>(resource_id);

    if (platform_ == "M300") {
      // dav-m300 is a coupled MIX core (g_coreType == MIX): neither
      // ASCEND_IS_AIC nor ASCEND_IS_AIV is taken at runtime, so emit
      // resource_scope bodies straight-line.
      int func_scope = this->BeginScope();
      this->VisitStmt(op->body);
      this->EndScope(func_scope);
      current_resource_scope_ = saved_resource_scope;
      return;
    }

    this->PrintIndent();
    stream << "if ASCEND_IS_" << resource_name << " {\n";
    int func_scope = this->BeginScope();
    this->VisitStmt(op->body);
    this->EndScope(func_scope);
    this->PrintIndent();
    stream << "}\n";
    current_resource_scope_ = saved_resource_scope;
    return;
  }
  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangAscend::VisitStmt_(const AllocateNode *op) {
  ICHECK(!is_zero(op->condition));
  std::string vid = AllocVarID(op->buffer_var.get());
  std::string scope = GetPtrStorageScope(op->buffer_var);
  std::string type = getType(op->dtype);
  const VarNode *buffer = op->buffer_var.as<VarNode>();
  buffer_dtypes_[buffer] = op->dtype;

  auto print_buffer =
      [&](const std::string &pos) {
        this->PrintIndent();

        PrimExpr target_expr;
        bool found_by_name = false;
        std::string target_var_name = op->buffer_var->name_hint;

        for (const auto &pair : address_map_) {
          Var var_key = pair.first;
          if (var_key->name_hint == target_var_name) {
            target_expr = pair.second;
            found_by_name = true;
            break;
          }
        }

        ICHECK(found_by_name)
            << "CodeGenTileLangAscend: Cannot find pre-allocated address for "
               "buffer: "
            << target_var_name
            << ". All buffers must be pre-allocated via address_map_.";

        stream << "auto " << vid << " = " << pos << ".GetWithOffset<" << type
               << ">(" << op->ConstantAllocationSize() << ", "
               << PrintExpr(target_expr) << ");\n";
      };

  if (scope == "wmma.matrix_a") {
    print_buffer("ascend_l0a");
  } else if (scope == "wmma.matrix_b") {
    print_buffer("ascend_l0b");
  } else if (scope == "wmma.accumulator") {
    print_buffer("ascend_l0c");
  } else if (scope == "shared.l1") {
    print_buffer("ascend_l1");
  } else if (scope == "shared.ub") {
    print_buffer("ascend_ub");
  } else if (scope == "shared") {
    LOG(FATAL) << "CodeGenTileLangAscend: buffer '" << op->buffer_var->name_hint
               << "' has unresolved dynamic storage scope \"shared\". "
               << "The InferAllocScope pass should have resolved it to "
               << "\"shared.l1\" or \"shared.ub\". This usually means the "
               << "buffer is not used in any Cube/Vector operation.";
  } else if (scope == "local.var") {
    PrimExpr init = tir::make_const(op->dtype, 0);
    std::string init_type = type;
    auto init_it = op->annotations.find(tl::attr::kLocalVarInit);
    if (init_it != op->annotations.end()) {
      PrimExpr user_init = Downcast<PrimExpr>((*init_it).second);
      if (user_init.dtype().is_bool()) {
        init_type = "bool";
      } else if (!user_init.dtype().is_void() &&
                 user_init.dtype() != op->dtype) {
        user_init = tir::Cast(op->dtype, user_init);
        init_type = getType(user_init.dtype());
      }
      init = user_init;
    }
    this->PrintIndent();
    stream << init_type + " " << vid << " = " << PrintExpr(init) << ";\n";
  }
  this->PrintStmt(op->body);
}

inline void PrintConst(const FloatImmNode *op, std::ostream &os,
                       CodeGenTileLangAscend *p) { // NOLINT(*)
  // Type code is kBFloat
  if (op->dtype.is_bfloat16()) {
    if (std::isinf(op->value)) {
      os << "bfloat16_t(" << (op->value < 0 ? "-" : "") << "CUDART_INF_F)";
    } else {
      os << "bfloat16_t(" << std::scientific << op->value << 'f' << ')';
    }
    return;
  }
  // Type code is kFloat8_e5m2 or kE4M4Float
  if (op->dtype.is_float8() || op->dtype.is_float4()) {
    p->PrintType(op->dtype, os);
    os << '(' << std::scientific << op->value << 'f' << ')';
    return;
  }
  // Type code is kFloat
  switch (op->dtype.bits()) {
  case 64:
  case 32: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << ((op->dtype.bits() == 32) ? "CUDART_INF_F" : "CUDART_INF");
      p->need_math_constants_h_ = true;
    } else if (std::isnan(op->value)) {
      temp << ((op->dtype.bits() == 32) ? "CUDART_NAN_F" : "CUDART_NAN");
      p->need_math_constants_h_ = true;
    } else {
      temp << std::scientific << op->value;
      if (op->dtype.bits() == 32)
        temp << 'f';
    }
    p->MarkConst(temp.str());
    os << temp.str();
    break;
  }
  case 16: {
    // Only fp16 reaches here (bf16 is handled above)
    if (std::isinf(op->value)) {
      os << "half(" << (op->value < 0 ? "-" : "") << "CUDART_INF_F)";
    } else {
      os << "half(";
      FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
      PrintConst(const_f32.get(), os, p);
      os << ')';
    }
    break;
  }
  default:
    LOG(FATAL) << "Bad bit-width for float: " << op->dtype << "\n";
  }
}

void CodeGenTileLangAscend::VisitExpr_(const FloatImmNode *op,
                                       std::ostream &os) { // NOLINT(*)
  PrintConst(op, os, this);
}

void CodeGenTileLangAscend::VisitExpr_(const MulNode *op,
                                       std::ostream &os) { // NOLINT(*)
  // Detect pattern: inf * (-1) -> -inf
  auto is_float_imm_inf = [](const PrimExpr &expr) -> bool {
    if (auto *float_imm = expr.as<FloatImmNode>()) {
      return std::isinf(float_imm->value);
    }
    return false;
  };

  auto is_neg_one = [](const PrimExpr &expr) -> bool {
    if (auto *float_imm = expr.as<FloatImmNode>()) {
      return float_imm->value == -1.0;
    }
    return false;
  };

  // Check if this is inf * (-1) or (-1) * inf pattern
  if ((is_float_imm_inf(op->a) && is_neg_one(op->b)) ||
      (is_float_imm_inf(op->b) && is_neg_one(op->a))) {
    // Generate negated inf directly
    if (auto *float_imm = op->a.as<FloatImmNode>()) {
      FloatImm neg_inf(float_imm->dtype,
                       -std::numeric_limits<double>::infinity());
      PrintConst(neg_inf.get(), os, this);
    } else if (auto *float_imm = op->b.as<FloatImmNode>()) {
      FloatImm neg_inf(float_imm->dtype,
                       -std::numeric_limits<double>::infinity());
      PrintConst(neg_inf.get(), os, this);
    }
    return;
  }

  // Default handling
  CodeGenC::VisitExpr_(op, os);
}

CodeGenTileLangAscend::M300Limits
CodeGenTileLangAscend::M300LimitsFor310B1() const {
  // Conservative A2/A3 baseline bounds; never derived from aic_num/aiv_num.
  M300Limits m;
  m.l0a = ASCEND_A2A3_L0A_SIZE;
  m.l0b = ASCEND_A2A3_L0B_SIZE;
  m.l1 = ASCEND_A2A3_L1_SIZE;
  m.l0c = ASCEND_A2A3_L0C_SIZE;
  m.ub = ASCEND_A2A3_UB_SIZE;
  return m;
}

void CodeGenTileLangAscend::PreFunctionBody(const PrimFunc &f) {
  int func_scope = this->BeginScope();
  this->PrintIndent();
  if (cv_ratio_ == cv_1_1 || platform_ == "M300") {
    stream << "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);\n";
  } else {
    stream << "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n";
  }
  this->PrintIndent();
  stream << "AscendC::TPipe pipe;\n\n";

  ICHECK(this->para_.size() % 3 == 0)
      << "CodeGenTileLangAscend: parameters should be in pairs of (var, "
         "handle, dtype)";
  for (size_t i = 0; i < this->para_.size(); i += 3) {
    this->PrintIndent();
    stream << "AscendC::GlobalTensor<" << this->para_[i + 2] << "> "
           << this->para_[i + 1] << ";\n";
    this->PrintIndent();
    stream << this->para_[i + 1] << ".SetGlobalBuffer((__gm__ "
           << this->para_[i + 2] << "*)" << this->para_[i] << ");\n";
  }
  stream << "\n";

  int l0a_size = 0, l0b_size = 0, l1_size = 0, l0c_size = 0, ub_size = 0;

  if (this->platform_ == "M300") {
    M300Limits m300 = M300LimitsFor310B1();
    l0a_size = m300.l0a;
    l0b_size = m300.l0b;
    l1_size = m300.l1;
    l0c_size = m300.l0c;
    ub_size = m300.ub;
  } else if (this->platform_ == "A5") {
    l0a_size = ASCEND_A5_L0A_SIZE;
    l0b_size = ASCEND_A5_L0B_SIZE;
    l1_size = ASCEND_A5_L1_SIZE;
    l0c_size = ASCEND_A5_L0C_SIZE;
    ub_size = ASCEND_A5_UB_SIZE;
  } else {
    // A2 / A3
    l0a_size = ASCEND_A2A3_L0A_SIZE;
    l0b_size = ASCEND_A2A3_L0B_SIZE;
    l1_size = ASCEND_A2A3_L1_SIZE;
    l0c_size = ASCEND_A2A3_L0C_SIZE;
    ub_size = ASCEND_A2A3_UB_SIZE;
  }

  this->PrintIndent();
  stream << "AscendC::TBuf<AscendC::TPosition::A2> ascend_l0a;\n";
  this->PrintIndent();
  stream << "pipe.InitBuffer(ascend_l0a, " << l0a_size << ");\n";
  this->PrintIndent();
  stream << "AscendC::TBuf<AscendC::TPosition::B2> ascend_l0b;\n";
  this->PrintIndent();
  stream << "pipe.InitBuffer(ascend_l0b, " << l0b_size << ");\n";

  this->PrintIndent();
  stream << "AscendC::TBuf<AscendC::TPosition::A1> ascend_l1; "
            "pipe.InitBuffer(ascend_l1, "
         << l1_size << ");\n";
  this->PrintIndent();
  stream << "AscendC::TBuf<AscendC::TPosition::CO1> ascend_l0c; "
            "pipe.InitBuffer(ascend_l0c, "
         << l0c_size << ");\n";
  this->PrintIndent();
  stream << "AscendC::TBuf<AscendC::TPosition::VECCALC> ascend_ub; "
            "pipe.InitBuffer(ascend_ub, "
         << ub_size << ");\n";

  this->PrintIndent();
  stream << "pipe.Destroy();\n";
  this->EndScope(func_scope);
}

void CodeGenTileLangAscend::VisitExpr_(const SelectNode *op, std::ostream &os) {
  auto condition = PrintExpr(op->condition);
  auto true_value = PrintExpr(op->true_value);
  auto false_value = PrintExpr(op->false_value);

  os << "(" << condition << " ? "
     << "" << true_value << " : " << false_value << ")";
}

void ProcessHostInput(std::ostream &os, std::vector<std::string> &arg_names,
                      std::vector<const tir::VarNode *> &shape_vars) {
  for (auto shape_var : shape_vars) {
    os << ", "
       << "int64_t " << shape_var->name_hint;
    arg_names.push_back(shape_var->name_hint);
  }
}

void CodeGenTileLangAscend::CallTilingInput(
    std::ostream &os, std::string func_name,
    std::vector<std::string> &tiling_args,
    std::vector<const tir::VarNode *> &shape_vars) {
  for (auto &tiling_arg : tiling_args) {
    this->PrintIndent();
    os << "int64_t " << tiling_arg << ";\n";
  }
  this->PrintIndent();
  os << func_name << "_tiling(";
  size_t index = 0;
  for (auto shape_var : shape_vars) {
    os << shape_var->name_hint;
    if (index != shape_vars.size() - 1) {
      os << ", ";
    }
    index++;
  }
  index = 0;
  if (tiling_args.size() != 0) {
    os << ", ";
  }
  for (auto tiling_arg : tiling_args) {
    os << tiling_arg;
    if (index != tiling_args.size() - 1) {
      os << ", ";
    }
    index++;
  }
  os << ");\n";
}

void CodeGenTileLangAscend::ProcessTilingInput(
    std::ostream &os, std::string func_name,
    std::vector<std::string> &tiling_args,
    std::vector<const tir::VarNode *> &shape_vars) {
  std::string name = "void " + func_name + "_tiling(";
  os << name;
  for (size_t i = 0; i < shape_vars.size(); ++i) {
    os << "int64_t " << shape_vars[i]->name_hint;
    if (i != shape_vars.size() - 1) {
      os << ", ";
    }
  }
  if (tiling_map_.size() != 0 && shape_vars.size() != 0) {
    os << ", ";
  }
  size_t index = 0;
  for (auto &pair : tiling_map_) {
    os << "int64_t &" << pair.first;
    if (index != tiling_map_.size() - 1) {
      os << ", ";
    }
    tiling_args.push_back(pair.first->name_hint);
    index++;
  }
  os << ") {\n";
  int func_scope = this->BeginScope();
  for (auto &key : var_sequence_) {
    if (tiling_map_.find(key) != tiling_map_.end()) {
      auto value = tiling_map_[key];
      this->PrintIndent();
      os << key << " = ";
      PrintExpr(arith::Analyzer().Simplify(value), os);
      os << ";\n";
    }
  }
  this->EndScope(func_scope);
  os << "}\n\n";
}

void CodeGenTileLangAscend::PrintHostFunc(
    const PrimFunc &f, const std::string &name, std::ostringstream &os,
    std::string &core, std::vector<const tir::VarNode *> &shape_vars) {
  // TODO: implement dynamic shape version
  std::vector<std::string> tiling_args;
  std::string tiling_func_name = name;
  ProcessTilingInput(os, tiling_func_name, tiling_args, shape_vars);
  os << "extern \"C\" void call(";
  std::vector<std::string> arg_names;
  for (size_t i = 0; i < f->params.size(); ++i) {
    auto v = f->params[i];
    if (i != 0) {
      os << ", ";
    }
    arg_names.push_back(v->name_hint);
    if (v.dtype().is_handle()) {
      os << "uint8_t* " << v->name_hint;
    } else {
      os << getType(v.dtype()) << " " << v->name_hint;
    }
  }
  ProcessHostInput(os, arg_names, shape_vars);
  os << ", aclrtStream stream) {\n  ";

  os << "uint32_t fftsLen{0};\n  ";
  os << "uint64_t fftsAddr{0};\n  ";
  os << "rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);\n";
  int func_scope = this->BeginScope();
  CallTilingInput(os, tiling_func_name, tiling_args, shape_vars);

  if (enable_exception_dump_) {
    os << "tilelang_register_exception_dump_callback();\n";
    os << "ParamSizeInfo paramSizeInfo;\n";
    os << "paramSizeInfo.magic = TILE_LANG_PARAM_INFO_MAGIC;\n";
    os << "snprintf(paramSizeInfo.kernel_name, "
          "sizeof(paramSizeInfo.kernel_name), \""
       << name << "\");\n";
    {
      size_t tensor_idx = 0;
      for (size_t i = 0; i < f->params.size(); ++i) {
        auto v = f->params[i];
        if (v.dtype().is_handle() &&
            f->buffer_map.find(v) != f->buffer_map.end()) {
          tir::Buffer buffer = f->buffer_map[v];
          os << "paramSizeInfo.sizes[" << tensor_idx << "] = (size_t)(";
          if (buffer->shape.size() == 0) {
            os << "1";
          }
          for (size_t j = 0; j < buffer->shape.size(); j++) {
            if (j > 0) {
              os << " * ";
            }
            os << "(";
            this->PrintExpr(buffer->shape[j], os);
            os << ")";
          }
          size_t elem_bytes = (buffer->dtype.bits() + 7) / 8;
          os << ") * " << elem_bytes << ";\n";
          os << "paramSizeInfo.addr[" << tensor_idx << "] = (uint64_t)"
             << v->name_hint << ";\n";
          os << "paramSizeInfo.dataTypes[" << tensor_idx
             << "] = " << tvm::tl::TVMDataTypeToACL(buffer->dtype) << ";\n";
          tensor_idx++;
        }
      }
      os << "paramSizeInfo.count = " << tensor_idx << ";\n";
    }
  }

  this->PrintIndent();

  os << name << "<<<" << core << ", nullptr, stream>>>(";
  for (auto &arg_name : arg_names) {
    os << arg_name;
    if (arg_name != arg_names.back()) {
      os << ", ";
    }
  }
  if (!tiling_args.empty()) {
    os << ", ";
  }
  for (auto &tiling_data : tiling_args) {
    os << tiling_data;
    if (tiling_data != tiling_args.back()) {
      os << ", ";
    }
  }
  if (enable_exception_dump_) {
    os << ", fftsAddr, paramSizeInfo);\n";
  } else {
    os << ", fftsAddr);\n";
  }
  os << "}\n";
  this->EndScope(func_scope);
  std::string content = os.str();
}

// int4 is nibble-packed (two elements per byte, low nibble = even element):
// every buffer dimension that serves as a contiguous (packed) run must be
// even, or GM addressing (SetAddr divides element offsets by 2) and DMA byte
// lengths (floor division in EleNumToBytes) silently truncate the last
// element of each odd-width run. Reject odd contiguous dimensions at compile
// time; dynamic (non-constant) dims cannot be checked statically.
static void ValidateInt4BufferPacking(const PrimFunc &f) {
  auto check_last_dim = [](const DataType &dtype, const Array<PrimExpr> &shape,
                           const std::string &name) {
    if (dtype != DataType::Int(4) || shape.empty()) {
      return;
    }
    const PrimExpr &last = shape.back();
    if (const auto *imm = last.as<IntImmNode>()) {
      ICHECK(imm->value % 2 == 0)
          << "int4 buffer '" << name << "' has an odd contiguous dimension ("
          << imm->value
          << "): int4 is nibble-packed (two elements per byte), "
             "so an odd row width has no byte-aligned layout -- GM addressing "
             "and DMA lengths would silently drop the last element of every "
             "row. Use an even width (gemm additionally requires multiples "
             "of 64).";
    }
  };
  for (const auto &entry : f->buffer_map) {
    check_last_dim(entry.second->dtype, entry.second->shape,
                   entry.second->name);
  }
  PostOrderVisit(f->body, [&](const ObjectRef &node) {
    if (const auto *alloc = node.as<AllocateNode>()) {
      check_last_dim(alloc->dtype, alloc->extents,
                     alloc->buffer_var->name_hint);
    }
  });
}

void CodeGenTileLangAscend::AddFunction(const GlobalVar &gvar,
                                        const PrimFunc &f) {
  // If the function has already been forward-declared, this is a
  // no-op.
  CodeGenC::DeclareFunction(gvar, f);
  // clear previous generated state.
  this->InitFuncState(f);
  current_resource_scope_ = -1;
  buffer_dtypes_.clear();
  for (const auto &entry : f->buffer_map) {
    buffer_dtypes_[entry.second->data.get()] = entry.second->dtype;
  }
  ValidateInt4BufferPacking(f);

  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);

  address_map_ = f->GetAttr<Map<Var, PrimExpr>>("address_map")
                     .value_or(Map<Var, PrimExpr>());
  use_swizzle_ = f->GetAttr<Bool>("use_swizzle").value_or(Bool(false));
  enable_exception_dump_ =
      tvm::transform::PassContext::Current()
          ->GetConfig<Bool>(tvm::tl::kAscendExceptionDump, Bool(false))
          .value();
  tiling_map_ = f->GetAttr<Map<Var, PrimExpr>>("tiling_map")
                    .value_or(Map<Var, PrimExpr>());
  var_sequence_ = f->GetAttr<Array<Var>>("var_sequence").value_or(Array<Var>());
  buffer_shapes_ =
      f->GetAttr<Map<Var, Array<PrimExpr>>>(tvm::tl::kLogicBufferShapes)
          .value_or(Map<Var, Array<PrimExpr>>());
  ICHECK(global_symbol.defined())
      << "CodeGenC: Expect PrimFunc to have the global_symbol attribute";
  bool no_alias = f->HasNonzeroAttr(tir::attr::kNoAlias);

  auto cv_ratio_opt = f->GetAttr<StringImm>("npu_cv_ratio");
  if (cv_ratio_opt.defined()) {
    cv_ratio_ = cv_ratio_opt.value().as<StringImmNode>()->value;
  }

  this->PrintFuncPrefix(stream);
  CodeGenC::PrintType(f->ret_type, stream);
  auto func_name = static_cast<std::string>(global_symbol.value()) + "_kernel";
  this->stream << " " << func_name << "(";

  std::vector<const tir::VarNode *> shape_vars;
  for (size_t i = 0; i < f->params.size(); ++i) {
    tir::Var v = f->params[i];
    std::string vid = AllocVarID(v.get());
    if (f->buffer_map.find(v) != f->buffer_map.end()) {
      tir::Buffer buffer = f->buffer_map[v];
      for (size_t j = 0; j < buffer->shape.size(); j++) {
        auto shape_var = buffer->shape[j].as<VarNode>();
        if ((std::find(shape_vars.begin(), shape_vars.end(), shape_var) ==
             shape_vars.end()) &&
            shape_var != 0) {
          (void)AllocVarID(shape_var);
          shape_vars.push_back(shape_var);
        }
      }
    }

    if (i != 0)
      stream << ", ";
    if (v.dtype().is_handle()) {
      auto real_v = f->buffer_map[v]->data;
      this->para_.push_back(vid);
      // vid = AllocVarID(real_v.get());
      this->para_.push_back(AllocVarID(real_v.get()));
      this->para_.push_back(getType(f->buffer_map[v]->dtype));
      PrintRestrict(v, stream);

      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end()) {
        PrintStorageScope(it->second, stream);
      }

      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
          RegisterHandleType(v.get(), prim->dtype);
        }
      }

    } else {
      CodeGenC::PrintType(GetType(v), stream);
    }
    stream << " " << vid;
  }
  size_t index = 0;
  if (shape_vars.size() != 0 && f->params.size() != 0) {
    stream << ", ";
  }
  for (auto shape_var : shape_vars) {
    stream << "int64_t"
           << " " << GetVarID(shape_var);
    if (index != shape_vars.size() - 1) {
      stream << ", ";
    }
    index++;
  }
  index = 0;
  if (tiling_map_.size() != 0 &&
      (shape_vars.size() != 0 || f->params.size() != 0)) {
    stream << ", ";
  }
  for (const auto &pair : tiling_map_) {
    auto tiling_varnode = pair.first.get();
    if (var_idmap_.count(tiling_varnode) == 0) {
      (void)AllocVarID(tiling_varnode);
    }
    stream << "int64_t " << GetVarID(pair.first.get());
    if (index != tiling_map_.size() - 1) {
      stream << ", ";
    }
    index++;
  }

  if (enable_exception_dump_) {
    stream << ", uint64_t fftsAddr, ParamSizeInfo paramSizeInfo) {\n";
  } else {
    stream << ", uint64_t fftsAddr) {\n";
  }

  this->PreFunctionBody(f);
  int func_scope = this->BeginScope();
  this->PrintStmt(f->body);
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";

  PrintHostFunc(f, func_name, stream, this->core_num_, shape_vars);
  std::string content = stream.str();
}

std::string
CodeGenTileLangAscend::PrintBufferOffset(const CallNode *call_arg_node,
                                         bool has_offset) {
  auto _var = call_arg_node->args[1].as<VarNode>();
  auto _var_offset = PrintExpr(call_arg_node->args[2]);
  auto _var_name = var_idmap_[_var];
  if (_var_name == "") {
    _var_name = _var->name_hint;
  }
  // AscendStorageRewrite is allowed to reuse UB storage across buffers with
  // different element types.  The access_ptr retains the consumer's logical
  // dtype, while the single emitted LocalTensor has the allocation's dtype.
  // Reinterpret before indexing so both the C++ type and offset units follow
  // the access_ptr contract (not the aliased allocation's element type).
  const DataType access_dtype = GetAccessPtrDtype(call_arg_node);
  auto dtype_it = buffer_dtypes_.find(_var);
  if (dtype_it != buffer_dtypes_.end() && dtype_it->second != access_dtype) {
    _var_name += ".ReinterpretCast<" + getType(access_dtype) + ">()";
  }
  if (has_offset) {
    return _var_name + "[" + _var_offset + "]";
  }
  return _var_name;
}

std::string
CodeGenTileLangAscend::PrintScalarBufferIndex(const CallNode *access_ptr,
                                              const PrimExpr &dense_offset) {
  // The scalar index carried by a buffer operand is the dense logical offset
  // computed by the frontend. The physical position depends on the FINAL
  // storage scope, which is only known here, after AscendInferBufferScope and
  // Flatten2DBuffer: shared.ub rows are padded to a 32-byte boundary
  // (kLogicBufferShapes records {M, N_aligned, valid_M, valid_N}), so rows
  // beyond the first live at row * N_aligned. Upgrade against that layout
  // here -- the same address rule the write side (DataCopyPad's 32-byte row
  // granularity) applies. Other scopes keep the dense offset.
  PrimExpr index = dense_offset;
  Var buffer_var = Downcast<Var>(access_ptr->args[1]);
  if (GetPtrStorageScope(buffer_var) == "shared.ub" &&
      buffer_shapes_.count(buffer_var)) {
    Array<PrimExpr> shape = buffer_shapes_.at(buffer_var);
    if (shape.size() == 4) {
      const auto *valid_n = shape[3].as<IntImmNode>();
      const auto *aligned_n = shape[1].as<IntImmNode>();
      if (valid_n != nullptr && aligned_n != nullptr &&
          aligned_n->value != valid_n->value) {
        if (const auto *dense = dense_offset.as<IntImmNode>()) {
          int64_t row = dense->value / valid_n->value;
          index = Integer(static_cast<int64_t>(
              dense->value + row * (aligned_n->value - valid_n->value)));
        } else {
          index = dense_offset +
                  truncdiv(dense_offset, shape[3]) * (shape[1] - shape[3]);
        }
      }
    }
  }
  return PrintExpr(index);
}

void CodeGenTileLangAscend::AddDeclStream(std::ostringstream &ss,
                                          const std::string &str) {
  std::string content = ss.str();
  if (content.find(str) == std::string::npos) {
    ss << str;
  }
}

void CodeGenTileLangAscend::PrintOpCall(const CallNode *op,
                                        const std::string &op_name,
                                        std::pair<int, int> buffer_range,
                                        std::pair<int, int> expr_range) {
  std::vector<std::string> args;

  for (int i = buffer_range.first; i < buffer_range.second; ++i) {
    args.push_back(PrintBufferOffset(op->args[i].as<CallNode>(), true));
  }

  for (int i = expr_range.first; i < expr_range.second; ++i) {
    args.push_back(PrintExpr(op->args[i]));
  }

  this->PrintIndent();
  this->stream << op_name << "(";
  for (size_t i = 0; i < args.size(); ++i) {
    this->stream << args[i];
    if (i != args.size() - 1) {
      this->stream << ", ";
    }
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscend::PrintConstArray(const CallNode *op, int start_idx,
                                            int len, const std::string &dtype) {
  PrintConstArray(op->args, start_idx, len, dtype);
}

void CodeGenTileLangAscend::PrintConstArray(const Array<PrimExpr> &args,
                                            int start_idx, int len,
                                            const std::string &dtype) {
  this->stream << "(" << dtype << "[]){";
  for (int i = 0; i < len; ++i) {
    this->stream << PrintExpr(args[start_idx + i]);
    if (i < len - 1) {
      this->stream << ", ";
    }
  }
  this->stream << "}";
}

std::vector<std::string>
CodeGenTileLangAscend::CollectBufferArgs(const CallNode *op, int begin, int end,
                                         bool has_offset) {
  return CollectBufferArgs(op->args, begin, end, has_offset);
}

std::vector<std::string>
CodeGenTileLangAscend::CollectBufferArgs(const Array<PrimExpr> &exprs,
                                         int begin, int end, bool has_offset) {
  std::vector<std::string> args;
  args.reserve(end - begin);
  for (int i = begin; i < end; ++i) {
    args.push_back(PrintBufferOffset(exprs[i].as<CallNode>(), has_offset));
  }
  return args;
}

std::string CodeGenTileLangAscend::CoerceScalarArg(const PrimExpr &arg,
                                                   DataType dtype) {
  std::string value = PrintExpr(arg);
  if (arg.dtype() != dtype) {
    value = getType(dtype) + "(" + value + ")";
  }
  return value;
}

void CodeGenTileLangAscend::EmitVectorCall(
    const std::string &op_name, const std::vector<std::string> &args) {
  std::vector<std::string> emit_args = args;
  std::string emit_name = op_name;
  if (platform_ == "M300" && emit_args.size() >= 3) {
    const size_t n = emit_args.size();
    const bool mask_triple =
        emit_args[n - 3] == "AscendC::MASK_PLACEHOLDER" &&
        emit_args[n - 1].find("RepeatParams(") != std::string::npos;
    if (mask_triple) {
      const std::string &params = emit_args[n - 1];
      ICHECK(params == "AscendC::BinaryRepeatParams()" ||
             params == "AscendC::UnaryRepeatParams()")
          << "dav-m300: custom repeat params are not supported (got '" << params
          << "'); the calCount overload cannot carry strides";
      int dtype_bytes = 0;
      if (emit_name.find("<float") != std::string::npos) {
        dtype_bytes = 4;
      } else if (emit_name.find("<half") != std::string::npos ||
                 emit_name.find("<bfloat16") != std::string::npos) {
        dtype_bytes = 2;
      } else if (emit_name.find("<int32") != std::string::npos ||
                 emit_name.find("<uint32") != std::string::npos) {
        dtype_bytes = 4;
      } else if (emit_name.find("<int16") != std::string::npos ||
                 emit_name.find("<uint16") != std::string::npos) {
        dtype_bytes = 2;
      } else if (emit_name.find("<int8") != std::string::npos ||
                 emit_name.find("<uint8") != std::string::npos) {
        dtype_bytes = 1;
      } else if (emit_name.find("<int") != std::string::npos ||
                 emit_name.find("<uint") != std::string::npos) {
        dtype_bytes = 4;
      }
      ICHECK(dtype_bytes != 0)
          << "dav-m300: cannot infer the element size from '" << emit_name
          << "'";
      auto parse_count = [](const std::string &text) -> long {
        size_t hex = text.find("0x");
        if (hex != std::string::npos) {
          size_t b = hex + 2;
          size_t e = text.find_first_not_of("0123456789abcdefABCDEF", b);
          if (e == std::string::npos) {
            e = text.size();
          }
          ICHECK(e > b) << "dav-m300: cannot parse a hex count from '" << text
                        << "'";
          return std::stol(text.substr(b, e - b), nullptr, 16);
        }
        size_t start = 0;
        size_t paren = text.rfind(')');
        if (paren != std::string::npos) {
          start = paren + 1;
        }
        size_t b = text.find_first_of("0123456789", start);
        ICHECK(b != std::string::npos)
            << "dav-m300: cannot parse a count from '" << text << "'";
        size_t e = text.find_first_not_of("0123456789", b);
        if (e == std::string::npos) {
          e = text.size();
        }
        return std::stol(text.substr(b, e - b));
      };
      long count = 0;
      if (m300_mask_mode_ == 1) {
        ICHECK(!m300_calcount_.empty())
            << "dav-m300: counter-mode Vector call without a mask payload";
        count = parse_count(m300_calcount_);
        m300_calcount_.clear();
      } else if (m300_mask_mode_ == 0) {
        ICHECK(m300_normal_full_)
            << "dav-m300: NORMAL-mode Vector call without a full mask";
        ICHECK(dtype_bytes >= 2 &&
               (dtype_bytes == 4 || m300_normal_hi_all_ones_))
            << "dav-m300: partial NORMAL vector mask is not representable as a "
               "single calCount for "
            << dtype_bytes << "-byte elements";
        count = parse_count(emit_args[n - 2]) * (256 / dtype_bytes);
      } else {
        LOG(FATAL) << "dav-m300: Vector call without a mask mode";
      }
      ICHECK(count > 0 && (count * dtype_bytes) % 256 == 0)
          << "dav-m300: calCount " << count << " x " << dtype_bytes
          << " bytes is not a multiple of 256 bytes";
      emit_args.pop_back();
      emit_args.pop_back();
      emit_args.pop_back();
      emit_args.push_back(std::to_string(count));
      const std::string suffix = ", false>";
      if (emit_name.size() >= suffix.size() &&
          emit_name.compare(emit_name.size() - suffix.size(), suffix.size(),
                            suffix) == 0) {
        emit_name = emit_name.substr(0, emit_name.size() - suffix.size()) + ">";
      }
    }
  }
  this->PrintIndent();
  this->stream << emit_name << "(";
  for (size_t i = 0; i < emit_args.size(); ++i) {
    this->stream << emit_args[i];
    if (i + 1 != emit_args.size()) {
      this->stream << ", ";
    }
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscend::IfThenElseCodegen(const CallNode *op,
                                              std::ostream &os) {
  std::string result = name_supply_->FreshName("condval");
  std::string cond = PrintExpr(op->args[0]);
  this->PrintIndent();
  PrintType(op->dtype, this->stream);
  this->stream << " " << result << ";\n";
  this->PrintIndent();
  if (cond[0] == '(' && cond[cond.length() - 1] == ')') {
    this->stream << "if " << cond << " {\n";
  } else {
    this->stream << "if (" << cond << ") {\n";
  }
  {
    int then_scope = this->BeginScope();
    std::string true_val = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << result << " = " << true_val << ";\n";
    this->EndScope(then_scope);
    this->PrintIndent();
    this->stream << "} else {\n";
  }
  {
    int else_scope = this->BeginScope();
    std::string false_val = PrintExpr(op->args[2]);
    this->PrintIndent();
    this->stream << result << " = " << false_val << ";\n";
    this->EndScope(else_scope);
    this->PrintIndent();
    this->stream << "}\n";
  }
  os << result;
}

void CodeGenTileLangAscend::SelectCodegen(const CallNode *op,
                                          const std::string &op_name) {
  std::string op_name_temp = op_name;
  std::vector<std::string> var_names;
  int para_idx = 0;
  // For para0:dst, para1:selMask, para2:src0
  for (int i = 0; i <= 2; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>());
    var_names.push_back(var_name);
  }

  // For para3:src1_type
  int src1_type = std::stoi(PrintExpr(op->args[3]));
  if (src1_type == 0) {
    if (op->args[4].as<CallNode>()) {
      auto var_name4 = PrintBufferOffset(op->args[4].as<CallNode>(), false);
      this->PrintIndent();
      this->stream << "AscendC::PipeBarrier<PIPE_ALL>();\n";
      this->PrintIndent();
      this->stream << "auto " << var_name4 << "_scalar = " << var_name4
                   << ".GetValue(" << PrintExpr(op->args[4]) << ");\n";
      var_names.push_back(var_name4 + "_scalar");
    }

    auto var_name5 = Downcast<StringImm>(op->args[5])->value;
    var_names.push_back("AscendC::SELMODE::" + var_name5);

    auto var_name6 = PrintExpr(op->args[6]);
    var_names.push_back(var_name6);
  } else if (src1_type == 1) {
    auto src0_dtype = Downcast<StringImm>(op->args[7])->value;
    auto mask_dtype = Downcast<StringImm>(op->args[8])->value;

    op_name_temp += "<" + src0_dtype + ", " + mask_dtype + ">";

    auto var_name4 = PrintExpr(op->args[4]);
    var_names.push_back("static_cast<" + src0_dtype + ">(" + var_name4 + ")");

    auto var_name5 = Downcast<StringImm>(op->args[5])->value;
    var_names.push_back("AscendC::SELMODE::" + var_name5);

    auto var_name6 = PrintExpr(op->args[6]);
    var_names.push_back(var_name6);
  } else if (src1_type == 2) {
    auto var_name4 = PrintBufferOffset(op->args[4].as<CallNode>());
    var_names.push_back(var_name4);

    auto var_name5 = Downcast<StringImm>(op->args[5])->value;
    var_names.push_back("AscendC::SELMODE::" + var_name5);

    auto var_name6 = PrintExpr(op->args[6]);
    var_names.push_back(var_name6);
  }

  this->stream << op_name_temp << "(";
  for (int i = 0; i < var_names.size(); i++) {
    this->stream << var_names[i];
    if (i != var_names.size() - 1) {
      this->stream << ", ";
    }
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscend::TrigOpCodegen(const CallNode *op,
                                          const std::string &op_name) {
  int len = op->args.size();
  PrintOpCall(op, op_name, {0, len - 1}, {len - 1, len});
}

void CodeGenTileLangAscend::TensorBitwiseLShiftCodegen(const CallNode *op) {
  // args: dst(0) src0(1) shift(2) size(3). A2/A3 has no native tensor
  // AscendC::ShiftLeft, so emit a per-element scalar loop over the valid
  // region, addressing each UB tile with its physical row stride.
  DataType dtype = GetAccessPtrDtype(op->args[1].as<CallNode>());
  std::string type_str = getType(dtype);

  auto get_stride_and_cols = [&](const CallNode *access) {
    Var var = Downcast<Var>(access->args[1]);
    int32_t stride = 0;
    int32_t cols = 0;
    ICHECK(buffer_shapes_.count(var))
        << "Buffer shape not found: " << var->name_hint;
    const Array<PrimExpr> &shape = buffer_shapes_.at(var);
    // Flattened UB shape is {M, N_aligned, valid_M, valid_N}.
    ICHECK_GE(shape.size(), 4U);
    ICHECK(shape[1]->IsInstance<IntImmNode>());
    ICHECK(shape[3]->IsInstance<IntImmNode>());
    stride = static_cast<int32_t>(shape[1].as<IntImmNode>()->value);
    cols = static_cast<int32_t>(shape[3].as<IntImmNode>()->value);
    ICHECK_GT(stride, 0) << "physical row stride must be positive";
    ICHECK_GT(cols, 0) << "valid column count must be positive";
    return std::make_pair(stride, cols);
  };

  auto dst_info = get_stride_and_cols(op->args[0].as<CallNode>());
  auto src0_info = get_stride_and_cols(op->args[1].as<CallNode>());
  auto shift_info = get_stride_and_cols(op->args[2].as<CallNode>());

  int32_t extent = 0;
  if (const auto *extent_imm = op->args[3].as<IntImmNode>()) {
    extent = static_cast<int32_t>(extent_imm->value);
  } else {
    ICHECK(false) << "T.tile.bitwise_lshift tensor form requires a static "
                     "element count";
  }
  const int32_t valid_col = dst_info.second;
  ICHECK_GT(extent, 0) << "tensor bitwise_lshift extent must be positive";
  // Contiguous BufferRegions reach here as whole rows, a single row, or a 1D
  // slice, so the valid shape is recovered from extent and valid_col.
  int32_t rows = extent > valid_col ? extent / valid_col : 1;
  int32_t cols = extent > valid_col ? valid_col : extent;

  std::string dst_name = PrintBufferOffset(op->args[0].as<CallNode>(), true);
  std::string src0_name = PrintBufferOffset(op->args[1].as<CallNode>(), true);
  std::string shift_name = PrintBufferOffset(op->args[2].as<CallNode>(), true);

  this->PrintIndent();
  this->stream << "AscendC::PipeBarrier<PIPE_ALL>();\n";
  this->PrintIndent();
  this->stream << "tl::ascend::tile_bitwise_lshift_tensor<" << type_str << ">("
               << dst_name << ", " << src0_name << ", " << shift_name << ", "
               << rows << ", " << cols << ", " << dst_info.first << ", "
               << src0_info.first << ", " << shift_info.first << ");\n";
  this->PrintIndent();
  this->stream << "AscendC::PipeBarrier<PIPE_ALL>();\n";
}

void CodeGenTileLangAscend::TransposeCodegen(const CallNode *op,
                                             const std::string &op_name) {
  DataType dtype = GetAccessPtrDtype(op->args[1].as<CallNode>());

  auto *src_access_ptr = op->args[1].as<CallNode>();
  Var src_var = Downcast<Var>(src_access_ptr->args[1]);

  int M = 16;
  int N = 16;
  if (buffer_shapes_.count(src_var)) {
    auto shape = buffer_shapes_.at(src_var);
    if (shape.size() >= 2) {
      if (shape[0].as<IntImmNode>() && shape[1].as<IntImmNode>()) {
        int r = static_cast<int>(shape[0].as<IntImmNode>()->value);
        int c = static_cast<int>(shape[1].as<IntImmNode>()->value);
        if (r > 0 && c > 0) {
          M = r;
          N = c;
        }
      }
    }
  }

  std::vector<std::string> args;
  for (int i = 0; i < 2; ++i) {
    args.push_back(PrintBufferOffset(op->args[i].as<CallNode>(), true));
  }

  this->PrintIndent();
  this->stream << "tl::ascend::transpose<" << getType(dtype) << ", " << M
               << ", " << N << ">(";
  for (size_t i = 0; i < args.size(); ++i) {
    this->stream << args[i];
    if (i != args.size() - 1) {
      this->stream << ", ";
    }
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscend::CreateVecIndexCodegen(const CallNode *op,
                                                  const std::string &op_name) {
  std::string func_name = "AscendC::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, func_name, {1, 2}, {2, op->args.size()});
}

void CodeGenTileLangAscend::ArithProgressionCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, op_name, {1, 2}, {2, 5});
}

void CodeGenTileLangAscend::SortCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  int len = op->args.size();
  PrintOpCall(op, op_name, {1, len - 2}, {len - 2, len});
}

void CodeGenTileLangAscend::MergeSortCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;

  int num_ways = Downcast<IntImm>(op->args[1])->value;

  // args: [func_name, num_ways, dst, src0, src1, ..., blockLen0,
  // blockLen1, ...]
  int buffer_start = 2;
  int buffer_end = 3 + num_ways; // dst(1) + sources(num_ways)
  int scalar_start = buffer_end;
  int scalar_end = scalar_start + num_ways;
  PrintOpCall(op, op_name, {buffer_start, buffer_end},
              {scalar_start, scalar_end});
}

void CodeGenTileLangAscend::TopKCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  int len = op->args.size();
  // args: [name, dst, src, tmp, K, repeatTimes, actual_num, max_actual_num
  // (optional)] buffers: args[1..3] (dst, src, tmp), scalars: args[4..6] (K,
  // repeatTimes, actual_num) Note: max_actual_num (args[7]) is only needed for
  // PTO dynamic-shape path.
  //       For non-PTO target, Sort natively supports dynamic shapes via runtime
  //       actualCount. We ignore max_actual_num here.
  PrintOpCall(op, op_name, {1, 4}, {4, 7}); // Only pass first 6 scalars
}

void CodeGenTileLangAscend::ShmemCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  int len = op->args.size();
  PrintOpCall(op, op_name, {1, 3}, {3, len});
}

void CodeGenTileLangAscend::GatherMaskCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  int len = op->args.size();
  if (op->args[len - 1].as<CallNode>()) {
    std::string op_name =
        "tl::ascend::Gather"; // The custom mode of GatherMask is actually
                              // implemented using Gather at the underlying
                              // level.
    PrintOpCall(op, op_name, {1, len}, {0, 0});
  } else {
    std::string src1Pattern = Downcast<StringImm>(op->args[len - 1])->value;
    int pattern;
    if (src1Pattern == "P0101") {
      pattern = 1;
    } else if (src1Pattern == "P1010") {
      pattern = 2;
    } else if (src1Pattern == "P0001") {
      pattern = 3;
    } else if (src1Pattern == "P0010") {
      pattern = 4;
    } else if (src1Pattern == "P0100") {
      pattern = 5;
    } else if (src1Pattern == "P1000") {
      pattern = 6;
    } else if (src1Pattern == "P1111") {
      pattern = 7;
    }
    std::vector<std::string> args;
    for (int i = 1; i < len - 1; ++i) {
      args.push_back(PrintBufferOffset(op->args[i].as<CallNode>(), true));
    }

    this->PrintIndent();
    this->stream << op_name << "(";
    for (size_t i = 0; i < args.size(); ++i) {
      this->stream << args[i];
      if (i != args.size() - 1) {
        this->stream << ", ";
      }
    }
    this->stream << ", " << pattern << ");\n";
  }
}

void CodeGenTileLangAscend::GatherbCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, op_name, {1, 4}, {4, 7});
}

void CodeGenTileLangAscend::InitSortBufCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, op_name, {1, 2}, {2, 3});
}

void CodeGenTileLangAscend::CompareCodegen(const CallNode *op,
                                           const std::string &op_name) {
  std::vector<std::string> var_names;
  for (int i = 0; i < op->args.size() - 2; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>());
    var_names.push_back(var_name);
  }
  this->PrintIndent();
  this->stream << op_name << "(";
  for (int i = 0; i < var_names.size(); i++) {
    this->stream << var_names[i];
    if (i != var_names.size() - 1) {
      this->stream << ", ";
    }
  }
  std::string count_str = PrintExpr(op->args[op->args.size() - 1]);

  // Check 256-byte alignment required by Ascend NPU
  DataType src_dtype = GetAccessPtrDtype(op->args[1].as<CallNode>());
  int element_bytes = src_dtype.bytes();
  uint64_t count = std::stoull(count_str);
  uint64_t total_bytes = count * element_bytes;

  ICHECK(total_bytes % 256 == 0)
      << "Compare alignment error: count=" << count
      << ", element_bytes=" << element_bytes << ", total_bytes=" << total_bytes
      << " bytes is not 256-byte aligned. ";

  this->stream << ", "
               << "AscendC::CMPMODE::" +
                      Downcast<StringImm>(op->args[op->args.size() - 2])->value
               << ", " << PrintExpr(op->args[op->args.size() - 1]) << ");\n";
}

void CodeGenTileLangAscend::CompareScalarCodegen(const CallNode *op,
                                                 const std::string &op_name) {
  std::vector<std::string> var_names;
  int para_idx = 0;
  for (int i = 0; i <= 1; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>());
    var_names.push_back(var_name);
  }

  para_idx = 2;
  if (op->args[para_idx].as<CallNode>()) {
    auto var_name = PrintBufferOffset(op->args[para_idx].as<CallNode>(), false);
    this->PrintIndent();
    this->stream << "AscendC::PipeBarrier<PIPE_ALL>();\n";
    this->PrintIndent();
    this->stream << "auto " << var_name << "_scalar = " << var_name
                 << ".GetValue("
                 << PrintScalarBufferIndex(op->args[para_idx].as<CallNode>(),
                                           op->args[para_idx + 1])
                 << ");\n";
    var_names.push_back(var_name + "_scalar");
    para_idx++;
  } else {
    DataType src_dtype = GetAccessPtrDtype(op->args[1].as<CallNode>());
    DataType scalar_dtype = op->args[para_idx].dtype();
    std::string scalar_value = PrintExpr(op->args[para_idx]);
    if (scalar_dtype != src_dtype) {
      std::string target_type = getType(src_dtype);
      scalar_value = target_type + "(" + scalar_value + ")";
    }
    var_names.push_back(scalar_value);
  }
  para_idx++;

  auto var_name_mode =
      "AscendC::CMPMODE::" + Downcast<StringImm>(op->args[para_idx])->value;
  var_names.push_back(var_name_mode);
  para_idx++;

  auto var_name_size = PrintExpr(op->args[para_idx]);

  // Check 256-byte alignment required by Ascend NPU
  DataType src_dtype = GetAccessPtrDtype(op->args[1].as<CallNode>());
  int element_bytes = src_dtype.bytes();
  uint64_t size = std::stoull(var_name_size);
  uint64_t total_bytes = size * element_bytes;
  ICHECK(total_bytes % 256 == 0)
      << "CompareScalar alignment error: size=" << size
      << ", element_bytes=" << element_bytes << ", total_bytes=" << total_bytes
      << " byte is not 256-byte aligned. ";

  var_names.push_back(var_name_size);

  this->PrintIndent();
  this->stream << op_name << "(";
  for (int i = 0; i < var_names.size(); i++) {
    this->stream << var_names[i];
    if (i != var_names.size() - 1) {
      this->stream << ", ";
    }
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscend::Sort32Codegen(const CallNode *op,
                                          const std::string &op_name) {
  std::vector<std::string> var_names;
  for (int i = 0; i < op->args.size() - 1; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>());
    var_names.push_back(var_name);
  }
  this->PrintIndent();
  this->stream << op_name << "(";
  for (int i = 0; i < var_names.size(); i++) {
    this->stream << var_names[i];
    if (i != var_names.size() - 1) {
      this->stream << ", ";
    }
  }
  this->stream << ", " << PrintExpr(op->args[op->args.size() - 1]) << ");\n";
}

void CodeGenTileLangAscend::GatherCodegen(const CallNode *op,
                                          const std::string &op_name) {
  this->PrintIndent();
  auto var_name_1 = PrintBufferOffset(op->args[0].as<CallNode>());
  auto var_name_2 = PrintBufferOffset(op->args[1].as<CallNode>());
  auto var_name_3 = PrintBufferOffset(op->args[2].as<CallNode>());

  this->stream << op_name << "(" << var_name_1 << ", " << var_name_2 << ", "
               << var_name_3 << ", " << PrintExpr(op->args[3]) << ", "
               << PrintExpr(op->args[4]) << ");\n";
}

void CodeGenTileLangAscend::ReduceOpCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;

  bool is_reduce_sum = (op_name.find("reduce_sum") != std::string::npos);
  int buffer_arg_end = static_cast<int>(op->args.size());
  // Optional trailing physical row width, emitted only when the logical width
  // is narrower than the row the data sits in (a sliced region, or a real_shape
  // narrower than the buffer). It follows `clear`, so peel it off first.
  int64_t physical_row = 0;
  if (buffer_arg_end > 0 && !op->args[buffer_arg_end - 1].dtype().is_bool()) {
    if (const auto *row_imm = op->args[buffer_arg_end - 1].as<IntImmNode>()) {
      physical_row = row_imm->value;
      buffer_arg_end--;
    }
  }
  bool clear = true;
  if (buffer_arg_end > 0 && op->args[buffer_arg_end - 1].dtype().is_bool()) {
    clear = !is_zero(op->args[buffer_arg_end - 1]);
    buffer_arg_end--;
  }
  std::string clear_str = clear ? "true" : "false";

  std::vector<std::string> var_names;
  for (int i = 1; i < buffer_arg_end; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>());
    var_names.push_back(var_name);
  }

  this->PrintIndent();

  if (op->op.same_as(tl::ascend_reduce_fp32_v2())) {
    const std::string tag = Downcast<StringImm>(op->args[0])->value;
    const size_t left = tag.find('<');
    const size_t right = tag.rfind('>');
    ICHECK(left != std::string::npos && right != std::string::npos &&
           left < right)
        << "Malformed Ascend reduce tag: " << tag;
    std::vector<std::string> params;
    std::stringstream parser(tag.substr(left + 1, right - left - 1));
    std::string param;
    while (std::getline(parser, param, ',')) {
      const size_t begin = param.find_first_not_of(" \t");
      const size_t end = param.find_last_not_of(" \t");
      ICHECK(begin != std::string::npos) << "Empty Ascend reduce parameter";
      params.push_back(param.substr(begin, end - begin + 1));
    }
    ICHECK_EQ(params.size(), 4U);
    ICHECK(params[0] == "float" && params[3] == "-1")
        << "Reduce2D v2 terminal requires fp32 row reduction";
    ICHECK_EQ(var_names.size(), 3U)
        << "fp32 Reduce2D requires compiler-provided scratch";
    const int64_t m = std::stoll(params[1]);
    const int64_t n = std::stoll(params[2]);
    if (physical_row == 0) {
      physical_row = n;
    }
    ICHECK_GE(physical_row, n);
    ICHECK(m == 1 || physical_row % 8 == 0)
        << "fp32 Reduce2D physical row must be 32-byte aligned when M > 1";
    const std::string kind_name = tag.substr(0, left);
    ICHECK(kind_name == "reduce_sum" || kind_name == "reduce_max" ||
           kind_name == "reduce_min");
    const char *kind = kind_name == "reduce_sum"   ? "kSum"
                       : kind_name == "reduce_max" ? "kMax"
                                                   : "kMin";
    this->stream << "tl::ascend::reduce_2d<float, reduce2d_v2::Reduce2DKind::"
                 << kind << ", " << clear_str << ", " << params[1] << ", " << n
                 << ", -1, " << physical_row << ", "
                 << (platform_ == "A3" ? "true" : "false") << ">(";
    this->stream << var_names[0] << ", " << var_names[1] << ", " << var_names[2]
                 << ");\n";
    return;
  }

  // Narrow row-reduce: the logical width is only part of a wider physical row,
  // so the source cannot be walked as one contiguous M x N block. Route to the
  // WholeReduce* helpers, which take an explicit per-repeat source stride.
  if (physical_row > 0) {
    size_t tpos1 = op_name.find("<");
    size_t tpos2 = op_name.rfind(">");
    std::string tparams = op_name.substr(tpos1 + 1, tpos2 - tpos1 - 1);
    size_t c1 = tparams.find(",");
    size_t c2 = tparams.find(",", c1 + 1);
    size_t c3 = tparams.find(",", c2 + 1);
    auto trim = [](std::string s) {
      size_t b = s.find_first_not_of(" \t");
      if (b == std::string::npos)
        return std::string("");
      return s.substr(b, s.find_last_not_of(" \t") - b + 1);
    };
    std::string ndtype = trim(tparams.substr(0, c1));
    // The front end only attaches a physical row width once it has resolved the
    // logical extents to constants, so these parse. Guard anyway: a symbolic
    // extent reaching here would otherwise throw out of std::stoll and take the
    // compiler down with it.
    int64_t nm = 0, nn = 0, ndim = 0;
    try {
      nm = std::stoll(trim(tparams.substr(c1 + 1, c2 - c1 - 1)));
      nn = std::stoll(trim(tparams.substr(c2 + 1, c3 - c2 - 1)));
      ndim = std::stoll(trim(tparams.substr(c3 + 1)));
    } catch (const std::exception &) {
      LOG(FATAL) << "narrow reduce needs compile-time extents, but could not "
                    "parse the template parameters: "
                 << tparams;
    }

    // Enumerated rather than defaulted: guessing 4 bytes for an unrecognised
    // type would silently scale the stride wrong instead of failing.
    int64_t elem_bytes = 0;
    if (ndtype == "float" || ndtype == "int32_t" || ndtype == "uint32_t") {
      elem_bytes = 4;
    } else if (ndtype == "half" || ndtype == "bfloat16_t" ||
               ndtype == "int16_t" || ndtype == "uint16_t") {
      elem_bytes = 2;
    } else if (ndtype == "int8_t" || ndtype == "uint8_t" ||
               ndtype == "float8_e4m3_t" || ndtype == "float8_e5m2_t") {
      elem_bytes = 1;
    }
    ICHECK(elem_bytes > 0)
        << "narrow reduce does not know the element size of '" << ndtype << "'";
    ICHECK(ndim == -1) << "narrow reduce is only implemented for a row reduce "
                          "(dim == -1); got dim "
                       << ndim << " over a logical width of " << nn
                       << " inside a physical row of " << physical_row;
    ICHECK(nn * elem_bytes <= 256)
        << "narrow reduce needs the logical width to fit one vector repeat "
           "(256 "
           "bytes); got "
        << nn << " elements of " << elem_bytes << " bytes. Split the range and "
        << "combine the partial results.";
    ICHECK(clear) << "narrow reduce cannot merge into the destination "
                     "(clear == false); reduce into a scratch and combine.";

    std::string narrow = "reduce_max_narrow";
    if (is_reduce_sum) {
      narrow = "reduce_sum_narrow";
    } else if (op_name.find("reduce_min") != std::string::npos) {
      narrow = "reduce_min_narrow";
    }
    // srcRepStride steps one physical row, counted in 32-byte blocks, so the
    // row has to be a whole number of them -- otherwise the division truncates
    // and the reduce walks a stride that is short (or zero).
    ICHECK((physical_row * elem_bytes) % 32 == 0)
        << "narrow reduce needs the physical row (" << physical_row
        << " elements of " << elem_bytes
        << " bytes) to be a multiple of the 32-byte block";
    int64_t src_rep_stride = physical_row * elem_bytes / 32;
    this->stream << "tl::ascend::" << narrow << "<" << ndtype << ">("
                 << var_names[0] << ", " << var_names[1] << ", " << nn << ", "
                 << nm << ", " << src_rep_stride << ");\n";
    return;
  }

  if (is_reduce_sum) {
    size_t pos1 = op_name.find("<");
    size_t pos2 = op_name.find(">");
    std::string template_params = op_name.substr(pos1 + 1, pos2 - pos1 - 1);

    size_t comma1 = template_params.find(",");
    size_t comma2 = template_params.find(",", comma1 + 1);
    size_t comma3 = template_params.find(",", comma2 + 1);

    std::string dtype = template_params.substr(0, comma1);
    std::string m_str = template_params.substr(comma1 + 1, comma2 - comma1 - 1);
    std::string n_str = template_params.substr(comma2 + 1, comma3 - comma2 - 1);
    std::string dim_str = template_params.substr(comma3 + 1);

    int64_t m_val = 0, n_val = 0, dim_val = 0;
    try {
      m_val = std::stoll(m_str);
      n_val = std::stoll(n_str);
      dim_val = std::stoll(dim_str);
    } catch (...) {
    }

    if (dtype == "half") {
      // CANN ReduceSum<half> is rejected by a static_assert, and the historic
      // WholeReduceSum<half> workaround is wrong for column reductions (its
      // srcRepStride unit is a 32-byte block and cannot express a 2-byte step,
      // issue #1683) and loses precision on random data (f16 accumulator,
      // issue #754). Widen to float32 instead: Cast -> ReduceSum<float> ->
      // Cast. The widened source, the float32 partial destination and the
      // CANN scratch live in three disjoint segments of the injected reduce
      // workspace, and clear=false keeps the template's dst merge semantics.
      ICHECK(var_names.size() >= 3)
          << "half reduce_sum expects an injected workspace operand";
      // The workspace name may carry an element offset ("tmp_ub[0]"); strip
      // it to build a valid C++ identifier for the typed view.
      const std::string &tmp_name = var_names[2];
      std::string tmp_base;
      for (char c : tmp_name) {
        if (c == '[' || c == ']') {
          tmp_base += '_';
        } else if (isalnum(c) || c == '_') {
          tmp_base += c;
        }
      }
      // A kernel may hold several half reduce_sum calls over one merged
      // workspace; keep every widening view name unique (#1683 review).
      std::string tmp_view =
          tmp_base + "_f32_" + std::to_string(this->reduce_widen_counter_++);
      const int64_t total = m_val * n_val;
      const int64_t result_len = (dim_val == 0) ? n_val : m_val;
      // Workspace layout (bytes): [source | result | CANN scratch]. The
      // scratch must not overlap the source or the result, so it only
      // starts after both aligned segments; its size is covered by the
      // workspace heuristic in allocate_tmp_buffer.cc.
      const int64_t src_f32_bytes = ((total * 4 + 31) / 32) * 32;
      const int64_t result_f32_bytes = ((result_len * 4 + 31) / 32) * 32;
      const int64_t dst_f32_off = src_f32_bytes / 4;
      const int64_t scratch_off_bytes = src_f32_bytes + result_f32_bytes;

      this->stream << "AscendC::LocalTensor<float> " << tmp_view << " = "
                   << tmp_name << ".ReinterpretCast<float>();\n";
      this->PrintIndent();
      this->stream << "AscendC::Cast(" << tmp_view << ", " << var_names[1]
                   << ", AscendC::RoundMode::CAST_NONE, " << total << ");\n";
      // clear=false merges the reduced value into the destination's current
      // contents. The template's merge path backs up and restores its float32
      // destination, so seed that destination with the widened old value
      // first; otherwise the merge would restore workspace garbage.
      if (!clear) {
        this->PrintIndent();
        this->stream << "AscendC::Cast(" << tmp_view << "[" << dst_f32_off
                     << "], " << var_names[0]
                     << ", AscendC::RoundMode::CAST_NONE, " << result_len
                     << ");\n";
      }
      this->PrintIndent();
      // The sharedTmpBuffer operand is byte-typed, so index it by the byte
      // offset of the scratch segment instead of reusing the workspace
      // start, which would alias the widened source.
      this->stream << "tl::ascend::reduce_sum<float, " << m_str << ", " << n_str
                   << ", " << dim_str << ">(" << tmp_view << "[" << dst_f32_off
                   << "], " << tmp_view << ", " << tmp_name << "["
                   << scratch_off_bytes << "], " << clear_str << ");\n";
      this->PrintIndent();
      this->stream << "AscendC::Cast(" << var_names[0] << ", " << tmp_view
                   << "[" << dst_f32_off
                   << "], "
                      "AscendC::RoundMode::CAST_RINT, "
                   << result_len << ");\n";
    } else {
      std::string new_op_name = "tl::ascend::reduce_sum<" + dtype + ", " +
                                m_str + ", " + n_str + ", " + dim_str + ">";
      this->stream << new_op_name << "(";
      for (int i = 0; i < var_names.size(); i++) {
        this->stream << var_names[i];
        if (i != var_names.size() - 1) {
          this->stream << ", ";
        }
      }
      if (!var_names.empty()) {
        this->stream << ", ";
      }
      this->stream << clear_str << ");\n";
    }
  } else {
    this->stream << op_name << "(";
    for (int i = 0; i < var_names.size(); i++) {
      this->stream << var_names[i];
      if (i != var_names.size() - 1) {
        this->stream << ", ";
      }
    }
    if (!var_names.empty()) {
      this->stream << ", ";
    }
    this->stream << clear_str << ");\n";
  }
}

void CodeGenTileLangAscend::SetDeqScaleCodegen(const CallNode *op,
                                               const std::string &op_name) {
  this->PrintIndent();

  this->stream << op_name << "(";
  this->stream << PrintExpr(op->args[0]);

  this->stream << ");\n";
}

void CodeGenTileLangAscend::PowerOpCodegen(const CallNode *op,
                                           const std::string &op_name) {
  PrintOpCall(op, op_name, {0, op->args.size()}, {0, 0});
}

void CodeGenTileLangAscend::RowExpandMulCodegen(const CallNode *op) {
  LOG(FATAL) << "TROWEXPANDMUL is only supported in the PTO codegen path.";
}

void CodeGenTileLangAscend::EmitSelectedRawRowExpand(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &args = view.semantic_args();
  const std::string mask_op_name = view.variant().intrinsic;
  // args[0] = op name string, args[1] = dst, args[2] = src0,
  // args[3] = src1, args[4] = optional broadcast workspace.
  //
  // With tmp, src1 is a scalar-linear [R] stream that brcb expands into
  // [R, elems_per_block]. Without tmp, src1 already contains those blocks.
  DataType dtype = GetAccessPtrDtype(args[1].as<CallNode>());
  std::string type_str = getType(dtype);
  int elems_per_block = 32 / (dtype.bits() / 8);

  // Query dst buffer shape for rows/cols.
  // buffer_shapes_ stores flattened shape where shape[-1] = physical cols.
  // rep_stride = physical_cols / elems_per_block (for hardware addressing).
  // repeat_time = extent / (8 * elems_per_block) — each repeat processes
  // 8 blocks = 8 * elems_per_block elements (= one logical row when slice
  // width == 8 * elems_per_block).
  auto *dst_access = args[1].as<CallNode>();
  Var dst_var = Downcast<Var>(dst_access->args[1]);
  int cols = 0;
  if (buffer_shapes_.count(dst_var)) {
    auto shape = buffer_shapes_.at(dst_var);
    if (shape.size() >= 1 && shape[shape.size() - 1].as<IntImmNode>()) {
      cols = static_cast<int>(shape[shape.size() - 1].as<IntImmNode>()->value);
    }
  }
  ICHECK_EQ(cols % elems_per_block, 0)
      << "Selected row-expand terminal: physical columns=" << cols
      << " must be divisible by " << elems_per_block;
  int rep_stride = cols / elems_per_block;
  ICHECK(rep_stride > 0 && rep_stride <= 255)
      << "Selected row-expand terminal: repeat stride=" << rep_stride
      << " must fit uint8_t";
  int repeat_time = 0;
  if (auto *extent_imm = dst_access->args[3].as<IntImmNode>()) {
    int extent = static_cast<int>(extent_imm->value);
    int elems_per_repeat = 8 * elems_per_block;
    ICHECK(extent > 0 && extent % elems_per_repeat == 0)
        << "Selected row-expand terminal: extent=" << extent
        << " must be a positive multiple of " << elems_per_repeat;
    repeat_time = extent / elems_per_repeat;
  } else {
    ICHECK(false) << "Selected row-expand terminal: dynamic extent not "
                     "supported";
  }
  int rows = repeat_time;
  ICHECK(rows % 8 == 0)
      << "Selected row-expand terminal: rows=" << rows
      << " must be a multiple of 8 (BRCB processes 8 scalars per repeat)";
  ICHECK_LE(rows, 255) << "Selected row-expand terminal: rows=" << rows
                       << " must fit uint8_t";
  int brcb_repeat = rows / 8;
  ICHECK(rows > 0 && cols > 0)
      << "Selected row-expand terminal: failed to derive rows/cols";

  const char *mask1 = (dtype.bits() == 16) ? "0xFFFFFFFFFFFFFFFF" : "0";

  std::string dst_name = PrintBufferOffset(args[1].as<CallNode>(), true);
  std::string src0_name = PrintBufferOffset(args[2].as<CallNode>(), true);
  std::string src1_name = PrintBufferOffset(args[3].as<CallNode>(), true);

  // If tmp is provided, use it as broadcast buffer: brcb + {op}_mask
  if (args.size() >= 5) {
    std::string tmp_name = PrintBufferOffset(args[4].as<CallNode>(), true);
    // Step 1: brcb src1 → tmp (broadcast scalars to [rows, elems_per_block])
    this->PrintIndent();
    this->stream << "tl::ascend::brcb<" << type_str << ">(" << tmp_name << ", "
                 << src1_name << ", " << brcb_repeat << ", 1, 8);\n";
    // Step 2: pipe_barrier to ensure brcb completes before mask op
    this->PrintIndent();
    this->stream << "AscendC::PipeBarrier<PIPE_V>();\n";
    // Step 3: {op}_mask(dst, src0, tmp) with all-ones mask
    this->PrintIndent();
    this->stream << "tl::ascend::" << mask_op_name << "<" << type_str << ">("
                 << dst_name << ", " << src0_name << ", " << tmp_name
                 << ", 0xFFFFFFFFFFFFFFFF, " << mask1 << ", " << repeat_time
                 << ", 1, 1, 0, " << rep_stride << ", " << rep_stride
                 << ", 1);\n";
  } else {
    // No tmp: assume src1 is already a broadcast buffer
    this->PrintIndent();
    this->stream << "tl::ascend::" << mask_op_name << "<" << type_str << ">("
                 << dst_name << ", " << src0_name << ", " << src1_name
                 << ", 0xFFFFFFFFFFFFFFFF, " << mask1 << ", " << repeat_time
                 << ", 1, 1, 0, " << rep_stride << ", " << rep_stride
                 << ", 1);\n";
  }
}

void CodeGenTileLangAscend::EmitSelectedRawExpExperiment(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &args = view.semantic_args();
  // args[0] = op name string, args[1] = dst, args[2] = src.
  // Unary mirror of RowExpandBinOpExperimentCodegen: exp the `mask` valid
  // columns of each row in place, striding by the buffer's physical column
  // count so one call covers all rows of a 64-column (fp32) chunk of a wider
  // N-strided score buffer. rep_stride = physical_cols / elems_per_block;
  // repeat_time = extent / (8 * elems_per_block) = one repeat per row when the
  // slice is a 64-col chunk.
  DataType dtype = GetAccessPtrDtype(args[1].as<CallNode>());
  std::string type_str = getType(dtype);
  int64_t elems_per_block = 256 / dtype.bits();

  auto *dst_access = args[1].as<CallNode>();
  Var dst_var = Downcast<Var>(dst_access->args[1]);
  int64_t cols = 0;
  if (buffer_shapes_.count(dst_var)) {
    auto shape = buffer_shapes_.at(dst_var);
    if (shape.size() >= 1 && shape[shape.size() - 1].as<IntImmNode>()) {
      cols = shape[shape.size() - 1].as<IntImmNode>()->value;
    }
  }
  int64_t rep_stride = cols / elems_per_block;
  int64_t repeat_time = 0;
  if (auto *extent_imm = dst_access->args[3].as<IntImmNode>()) {
    int64_t extent = extent_imm->value;
    int64_t elems_per_repeat = 8 * elems_per_block;
    ICHECK(extent > 0 && extent % elems_per_repeat == 0)
        << "Selected exp-experiment terminal: extent=" << extent
        << " must be a positive multiple of " << elems_per_repeat;
    repeat_time = extent / elems_per_repeat;
  } else {
    ICHECK(false)
        << "Selected exp-experiment terminal: dynamic extent not supported";
  }
  ICHECK(repeat_time > 0 && cols > 0)
      << "Selected exp-experiment terminal: failed to derive repeat_time/cols";
  ICHECK(cols % elems_per_block == 0)
      << "Selected exp-experiment terminal: physical columns " << cols
      << " must be a multiple of elems_per_block " << elems_per_block;
  ICHECK_LE(repeat_time, 255)
      << "Selected exp-experiment terminal: repeat_time=" << repeat_time
      << " must fit uint8_t";
  ICHECK(rep_stride > 0 && rep_stride <= 255)
      << "Selected exp-experiment terminal: repeat stride=" << rep_stride
      << " must fit uint8_t";

  uint64_t mask1 = (dtype.bits() == 16) ? 0xFFFFFFFFFFFFFFFF : 0;

  std::string dst_name = PrintBufferOffset(args[1].as<CallNode>(), true);
  std::string src_name = PrintBufferOffset(args[2].as<CallNode>(), true);

  this->PrintIndent();
  this->stream << "tl::ascend::" << view.variant().intrinsic << "<" << type_str
               << ">(" << dst_name << ", " << src_name
               << ", 0xFFFFFFFFFFFFFFFF, " << mask1 << ", " << repeat_time
               << ", 1, 1, " << rep_stride << ", " << rep_stride << ");\n";
}

void CodeGenTileLangAscend::BroadcastOpCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  const bool has_tmp = op->args[3].as<CallNode>() != nullptr;
  const size_t dim_index = has_tmp ? 4 : 3;
  int dim = op->args[dim_index].as<IntImmNode>()->value;

  this->PrintIndent();
  this->stream << op_name << "(";
  // 1. Dst Buffer
  this->stream << PrintBufferOffset(op->args[1].as<CallNode>()) << ",";
  // 2. Src Buffer
  this->stream << PrintBufferOffset(op->args[2].as<CallNode>()) << ",";
  if (has_tmp) {
    this->stream << PrintBufferOffset(op->args[3].as<CallNode>()) << ",";
  }
  // Dst Shape Array
  PrintConstArray(op, dim_index + 1, dim);
  this->stream << ", ";
  // Src Shape Array
  PrintConstArray(op, dim_index + 1 + dim, dim);
  this->stream << ");\n";
}

void CodeGenTileLangAscend::TailUnaryOpCodegen(const CallNode *op) {
  // args: tag(0) dst(1) src(2) validRow(3) validCol(4) physCol(5)
  std::string tag = Downcast<StringImm>(op->args[0])->value;
  std::string dtype = getType(GetAccessPtrDtype(op->args[1].as<CallNode>()));
  std::string dst = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string src = PrintBufferOffset(op->args[2].as<CallNode>());
  // Bind valid-region expressions first: they may contain nested Select/min
  // that the base codegen lowers to let-binding statements (condval_N).  These
  // statements must be emitted to the stream *before* the call line so they
  // land in statement position, not inside the argument list.
  std::string vrow = PrintExpr(op->args[3]);
  std::string vcol = PrintExpr(op->args[4]);
  std::string pcol = PrintExpr(op->args[5]);
  this->PrintIndent();
  this->stream << "tl::ascend::tail_unary<" << dtype
               << ">(tl::ascend::TailVecUnOp::" << tag << ", " << dst << ", "
               << src << ", " << vrow << ", " << vcol << ", " << pcol << ");\n";
}

void CodeGenTileLangAscend::TailBinaryOpCodegen(const CallNode *op) {
  // args: tag(0) dst(1) src0(2) src1(3) validRow(4) validCol(5) physCol(6)
  std::string tag = Downcast<StringImm>(op->args[0])->value;
  std::string dtype = getType(GetAccessPtrDtype(op->args[1].as<CallNode>()));
  std::string dst = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string src0 = PrintBufferOffset(op->args[2].as<CallNode>());
  std::string src1 = PrintBufferOffset(op->args[3].as<CallNode>());
  // Bind valid-region expressions first (see TailUnaryOpCodegen).
  std::string vrow = PrintExpr(op->args[4]);
  std::string vcol = PrintExpr(op->args[5]);
  std::string pcol = PrintExpr(op->args[6]);
  this->PrintIndent();
  this->stream << "tl::ascend::tail_binary<" << dtype
               << ">(tl::ascend::TailVecBinOp::" << tag << ", " << dst << ", "
               << src0 << ", " << src1 << ", " << vrow << ", " << vcol << ", "
               << pcol << ");\n";
}

void CodeGenTileLangAscend::TailScalarOpCodegen(const CallNode *op) {
  // args: tag(0) dst(1) src(2) scalar(3) validRow(4) validCol(5) physCol(6)
  std::string tag = Downcast<StringImm>(op->args[0])->value;
  std::string dtype = getType(GetAccessPtrDtype(op->args[1].as<CallNode>()));
  std::string dst = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string src = PrintBufferOffset(op->args[2].as<CallNode>());
  std::string scalar = dtype + "(" + PrintExpr(op->args[3]) + ")";
  // Bind valid-region expressions first (see TailUnaryOpCodegen).
  std::string vrow = PrintExpr(op->args[4]);
  std::string vcol = PrintExpr(op->args[5]);
  std::string pcol = PrintExpr(op->args[6]);
  this->PrintIndent();
  this->stream << "tl::ascend::tail_scalar<" << dtype
               << ">(tl::ascend::TailVecScalarOp::" << tag << ", " << dst
               << ", " << src << ", " << scalar << ", " << vrow << ", " << vcol
               << ", " << pcol << ");\n";
}

void CodeGenTileLangAscend::TailReduceOpCodegen(const CallNode *op) {
  // args: kind(0) out(1) src(2) dim(3) validRow(4) validCol(5)
  //       physCol(6) clear(7)
  ICHECK_EQ(op->args.size(), 8U);
  std::string kind = Downcast<StringImm>(op->args[0])->value; // reduce_sum/...
  std::string dtype = getType(GetAccessPtrDtype(op->args[1].as<CallNode>()));
  std::string out = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string src = PrintBufferOffset(op->args[2].as<CallNode>());
  // Bind valid-region expressions first (see TailUnaryOpCodegen).
  std::string dim_str = PrintExpr(op->args[3]);
  std::string vrow = PrintExpr(op->args[4]);
  std::string vcol = PrintExpr(op->args[5]);
  std::string pcol = PrintExpr(op->args[6]);
  std::string clear_str = is_zero(op->args[7]) ? "false" : "true";
  this->PrintIndent();
  this->stream << "tl::ascend::tail_" << kind << "<" << dtype << ">(" << out
               << ", " << src << ", " << dim_str << ", " << vrow << ", " << vcol
               << ", " << pcol << ", " << clear_str << ");\n";
}

void CodeGenTileLangAscend::TailCompareOpCodegen(const CallNode *op,
                                                 bool scalar) {
  // args: dst(0) src0(1) src1/scalar(2) mode(3) validRow(4) validCol(5)
  //       physRow(6) physCol(7) storageCol(8)
  ICHECK_EQ(op->args.size(), 9U);
  std::string dtype = getType(GetAccessPtrDtype(op->args[1].as<CallNode>()));
  std::string dst = PrintBufferOffset(op->args[0].as<CallNode>());
  std::string src0 = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string src1 = scalar ? dtype + "(" + PrintExpr(op->args[2]) + ")"
                            : PrintBufferOffset(op->args[2].as<CallNode>());
  std::string mode = Downcast<StringImm>(op->args[3])->value;
  std::string vrow = PrintExpr(op->args[4]);
  std::string vcol = PrintExpr(op->args[5]);
  std::string prow = PrintExpr(op->args[6]);
  std::string pcol = PrintExpr(op->args[7]);
  std::string scol = PrintExpr(op->args[8]);
  this->PrintIndent();
  this->stream << "tl::ascend::tail_compare" << (scalar ? "_scalar" : "") << "<"
               << dtype << ">(" << dst << ", " << src0 << ", " << src1
               << ", AscendC::CMPMODE::" << mode << ", " << vrow << ", " << vcol
               << ", " << prow << ", " << pcol << ", " << scol << ");\n";
}

void CodeGenTileLangAscend::TailSelectOpCodegen(const CallNode *op) {
  // args: kind(0) dst(1) mask(2) src0(3) tmp(4) src1Type(5) src1(6)
  //       mode(7) validRow(8) validCol(9) physRow(10) physCol(11)
  //       storageCol(12)
  ICHECK_EQ(op->args.size(), 13U);
  std::string kind = Downcast<StringImm>(op->args[0])->value;
  std::string dtype = getType(GetAccessPtrDtype(op->args[1].as<CallNode>()));
  std::string dst = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string mask = PrintBufferOffset(op->args[2].as<CallNode>());
  std::string src0 = PrintBufferOffset(op->args[3].as<CallNode>());
  std::string src1 = kind == "Scalar"
                         ? dtype + "(" + PrintExpr(op->args[6]) + ")"
                         : PrintBufferOffset(op->args[6].as<CallNode>());
  std::string mode = Downcast<StringImm>(op->args[7])->value;
  std::string vrow = PrintExpr(op->args[8]);
  std::string vcol = PrintExpr(op->args[9]);
  std::string prow = PrintExpr(op->args[10]);
  std::string pcol = PrintExpr(op->args[11]);
  std::string scol = PrintExpr(op->args[12]);
  this->PrintIndent();
  this->stream << "tl::ascend::tail_select"
               << (kind == "Scalar" ? "_scalar" : "") << "<" << dtype << ">("
               << dst << ", " << mask << ", " << src0 << ", " << src1
               << ", AscendC::SELMODE::" << mode << ", " << vrow << ", " << vcol
               << ", " << prow << ", " << pcol << ", " << scol << ");\n";
}

void CodeGenTileLangAscend::TailBroadcastOpCodegen(const CallNode *op) {
  // Original 2D broadcast args (with optional tmp), followed by four
  // output/input valid-rectangle expressions.
  ICHECK(op->args.size() == 12U || op->args.size() == 13U);
  const bool has_tmp = op->args[3].as<CallNode>() != nullptr;
  const size_t dim_index = has_tmp ? 4 : 3;
  const size_t shape_index = dim_index + 1;
  const size_t tail_index = op->args.size() - 4;
  int axis = is_one(op->args[shape_index + 3]) ? 1 : 0;
  std::string dtype = getType(GetAccessPtrDtype(op->args[1].as<CallNode>()));
  std::string dst = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string src = PrintBufferOffset(op->args[2].as<CallNode>());
  std::string vrow = PrintExpr(op->args[tail_index]);
  std::string vcol = PrintExpr(op->args[tail_index + 1]);
  std::string src_vrow = PrintExpr(op->args[tail_index + 2]);
  std::string src_vcol = PrintExpr(op->args[tail_index + 3]);
  std::string dst_pcol = PrintExpr(op->args[shape_index + 1]);
  std::string src_pcol = PrintExpr(op->args[shape_index + 3]);
  this->PrintIndent();
  this->stream << "tl::ascend::tail_broadcast<" << dtype << ">(" << dst << ", "
               << src << ", " << axis << ", " << vrow << ", " << vcol << ", "
               << src_vrow << ", " << src_vcol << ", " << dst_pcol << ", "
               << src_pcol << ");\n";
}

void CodeGenTileLangAscend::SetCrossFlagCodegen(const CallNode *op) {
  std::string pipe = Downcast<StringImm>(op->args[0])->value;
  int mode = op->args[2].as<IntImmNode>()->value;
  std::string op_name = "AscendC::CrossCoreSetFlag<0x";
  op_name.append(std::to_string(mode));
  op_name.append(", PIPE_");
  op_name.append(pipe);
  op_name.append(">");

  PrintOpCall(op, op_name, {0, 0}, {1, op->args.size() - 1});
}

void CodeGenTileLangAscend::FlagOpCodegen(const CallNode *op,
                                          std::string op_name) {
  std::string src = Downcast<StringImm>(op->args[0])->value;
  std::string dst = Downcast<StringImm>(op->args[1])->value;

  op_name += "<AscendC::HardEvent::" + src + "_" + dst + ">";
  PrintOpCall(op, op_name, {0, 0}, {2, op->args.size()});
}

void CodeGenTileLangAscend::PipeBarrierCodegen(const CallNode *op) {
  std::string pipe = Downcast<StringImm>(op->args[0])->value;

  std::string op_name = "AscendC::PipeBarrier<PIPE_" + pipe + ">";

  PrintOpCall(op, op_name, {0, 0}, {0, 0});
}

void CodeGenTileLangAscend::GemmOpCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;

  this->PrintIndent();
  auto a_var = op->args[1].as<CallNode>()->args[1].as<VarNode>();
  auto b_var = op->args[2].as<CallNode>()->args[1].as<VarNode>();
  auto c_var = op->args[3].as<CallNode>()->args[1].as<VarNode>();

  auto a_offset = PrintExpr(op->args[1].as<CallNode>()->args[2]);
  auto b_offset = PrintExpr(op->args[2].as<CallNode>()->args[2]);
  auto c_offset = PrintExpr(op->args[3].as<CallNode>()->args[2]);

  auto a_name = var_idmap_[a_var];
  auto b_name = var_idmap_[b_var];
  auto c_name = var_idmap_[c_var];

  this->stream << op_name << "(" << a_name << "[" << a_offset << "], " << b_name
               << "[" << b_offset << "], " << c_name << "[" << c_offset
               << "], ascend_l0a, ascend_l0b, " << PrintExpr(op->args[4])
               << ", " << PrintExpr(op->args[5]) << ");\n";
}

void CodeGenTileLangAscend::PrintfOpCodegen(const CallNode *op,
                                            const std::string &op_name) {
  this->PrintIndent();
  this->stream << op_name << "(";
  for (size_t i = 0; i < op->args.size(); ++i) {
    if (i > 0) {
      this->stream << ", ";
    }
    if (auto *arg = op->args[i].as<CallNode>()) {
      if (arg->op.same_as(builtin::tvm_access_ptr())) {
        this->stream << PrintBufferOffset(arg, false) << ".GetPhyAddr()";
      } else {
        std::cout
            << "CallNode with builtin::tvm_access_ptr is requested, but got "
            << op->args[i] << ".\n";
      }
    } else {
      this->stream << PrintExpr(op->args[i]);
    }
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscend::DumpTensorCodegen(const CallNode *op) {
  AddDeclStream(decl_stream, "#include \"tl_templates/ascend/printf.h\"\n");
  this->PrintIndent();
  this->stream << "tl::ascend::DumpTensor"
               << "(";

  // 0. Bufferָ��
  this->stream << PrintBufferOffset(op->args[0].as<CallNode>()) << ",";
  // 1. desc
  this->stream << PrintExpr(op->args[1]) << ", ";
  // 2. dump_size
  this->stream << PrintExpr(op->args[2]) << ", ";
  // 3. dim (len(shape_info))
  this->stream << PrintExpr(op->args[3]) << ", ";

  // 4. shapeInfo����ָ��
  if (op->args.size() > 4) {
    this->stream << "(uint32_t[]){";
    for (int i = 4; i < op->args.size(); ++i) {
      if (i > 4) {
        this->stream << ", ";
      }
      this->stream << PrintExpr(op->args[i]);
    }
    this->stream << "}";
  } else {
    this->stream << "nullptr";
  }

  this->stream << ");\n";
}

void CodeGenTileLangAscend::SrcCodeCodegen(const CallNode *op) {
  auto *str = op->args[0].as<StringImmNode>();
  ICHECK(str) << "T._src_code() expects a string literal argument";
  std::string code = str->value;
  std::istringstream iss(code);
  std::string line;
  while (std::getline(iss, line)) {
    this->PrintIndent();
    this->stream << line << "\n";
  }
}

void CodeGenTileLangAscend::BilinearInterpolationCodegen(const CallNode *op) {
  std::string op_name = "AscendC::BilinearInterpolation";
  this->PrintIndent();
  auto var_name = PrintBufferOffset(op->args[0].as<CallNode>());
  auto var_name_1 = PrintBufferOffset(op->args[1].as<CallNode>());
  auto var_name_2 = PrintBufferOffset(op->args[2].as<CallNode>());
  auto var_name_3 = PrintBufferOffset(op->args[3].as<CallNode>());
  auto var_name_4 = PrintBufferOffset(op->args[10].as<CallNode>());
  this->stream << op_name << "(" << var_name << ", " << var_name_1 << ", "
               << var_name_2 << ", " << var_name_3 << ", "
               << PrintExpr(op->args[4]) << ", " << PrintExpr(op->args[5])
               << ", " << PrintExpr(op->args[6]) << ", "
               << PrintExpr(op->args[7]) << ", " << PrintExpr(op->args[8])
               << ", " << PrintExpr(op->args[9]) << ", " << var_name_4
               << ");\n";
}

void CodeGenTileLangAscend::AutoBarrierCodegen(const CallNode *op) {
  this->PrintIndent();
  std::string pipeline = "PIPE_ALL";
  if (op->args.size() >= 1) {
    if (auto pipeline_imm = op->args[0].as<StringImmNode>()) {
      pipeline = pipeline_imm->value;
    }
  }
  this->stream << "AscendC::PipeBarrier<" << pipeline << ">();\n";
}

void CodeGenTileLangAscend::AutoFlagOpCodegen(const CallNode *op,
                                              std::string op_name) {
  this->PrintIndent();
  auto event_type = Downcast<StringImm>(op->args[0])->value;
  auto event_id = PrintExpr(op->args[1]);
  this->stream << "AscendC::" << op_name
               << "<AscendC::HardEvent::" << event_type << ">(" << event_id
               << ");\n";
}

void CodeGenTileLangAscend::AutoSetCrossFlagCodegen(const CallNode *op) {
  this->PrintIndent();
  auto model_id = op->args[0].as<IntImmNode>()->value;
  auto pipe = op->args[1].as<StringImmNode>()->value;
  auto flag_id = op->args[2].as<IntImmNode>()->value;
  this->stream << "AscendC::CrossCoreSetFlag<" << model_id << ", PIPE_" << pipe
               << ">(" << flag_id << ");\n";
}

void CodeGenTileLangAscend::AutoWaitCrossFlagCodegen(const CallNode *op) {
  this->PrintIndent();
  auto flag_id = op->args[0].as<IntImmNode>()->value;
  this->stream << "AscendC::CrossCoreWaitFlag(" << flag_id << ");\n";
}

void CodeGenTileLangAscend::UseSwizzleCodegen(const CallNode *op,
                                              std::ostream &os) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  std::string expr = PrintExpr(op->args[1]);
  os << op_name << "(" << expr << ")";
}

void CodeGenTileLangAscend::MmaCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  auto a_var = op->args[1].as<CallNode>()->args[1].as<VarNode>();
  auto b_var = op->args[2].as<CallNode>()->args[1].as<VarNode>();
  auto c_var = op->args[3].as<CallNode>()->args[1].as<VarNode>();

  auto a_offset = PrintExpr(op->args[1].as<CallNode>()->args[2]);
  auto b_offset = PrintExpr(op->args[2].as<CallNode>()->args[2]);
  auto c_offset = PrintExpr(op->args[3].as<CallNode>()->args[2]);

  auto a_name = var_idmap_[a_var];
  auto b_name = var_idmap_[b_var];
  auto c_name = var_idmap_[c_var];

  this->PrintIndent();
  this->stream << op_name << "(" << a_name << "[" << a_offset << "]," << b_name
               << "[" << b_offset << "]," << c_name << "[" << c_offset << "], "
               << PrintExpr(op->args[4]) << ", " << PrintExpr(op->args[5]);
  // Optional trailing args (n_actual, unitFlag). Absent for the legacy 6-arg
  // form, where the template supplies n_actual = N and unitFlag = 0.
  for (size_t i = 6; i < op->args.size(); ++i) {
    this->stream << ", " << PrintExpr(op->args[i]);
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscend::CopyCodegen(const CallNode *op) {
  std::string op_name = Downcast<StringImm>(op->args[0])->value;
  auto src_var_id = PrintBufferOffset(op->args[1].as<CallNode>(), false);
  auto dst_var_id = PrintBufferOffset(op->args[2].as<CallNode>(), false);

  auto src_offset_expr = op->args[1].as<CallNode>()->args[2];
  auto dst_offset_expr = op->args[2].as<CallNode>()->args[2];
  // AscendLowerParallelToVector may produce Ramp offsets (e.g. vid * stride).
  // AscendC GlobalTensor/LocalTensor operator[] expects a scalar start offset;
  // per-element strides within a tile are handled by DataCopyExtParams / DMA.
  if (const auto *ramp = src_offset_expr.as<RampNode>()) {
    src_offset_expr = ramp->base;
  }
  if (const auto *ramp = dst_offset_expr.as<RampNode>()) {
    dst_offset_expr = ramp->base;
  }
  auto src_offset = PrintExpr(src_offset_expr);
  auto dst_offset = PrintExpr(dst_offset_expr);

  const bool channel_fixpipe =
      op_name.rfind("tl::ascend::copy_l0c_to_gm_per_channel_fp16<", 0) == 0;
  const bool scalar_fixpipe =
      op_name.rfind("tl::ascend::copy_l0c_to_gm_per_tensor_fp16<", 0) == 0;

  static const std::unordered_map<std::string, int> kCopyOpExtraArgs = {
      {"copy_l0c_to_gm", 3},        {"copy_gm_to_l1", 3},
      {"copy_l1_to_l0a", 2},        {"copy_l1_to_l0b", 2},
      {"copy_gm_to_ub", 4},         {"copy_ub_to_gm", 3},
      {"atomic_add_ub_to_gm", 3},   {"atomic_add_l0c_to_gm", 3},
      {"copy_ub_to_ub", 6},         {"copy_ub_column_pack", 1},
      {"copy_ub_column_unpack", 2}, {"copy_fixpipe_scale_to_l1", 0}};

  bool found = false;
  int extra_args = 0;

  for (const auto &pair : kCopyOpExtraArgs) {
    if (op_name.find(pair.first) != std::string::npos) {
      found = true;
      extra_args = pair.second;
      break;
    }
  }

  if (found) {
    // The count above is the most a call can carry. Not every producer supplies
    // all of them -- passes that rewrite a copy in place (AscendWorkspace-
    // Reduction turning copy_l0c_to_ub into copy_l0c_to_gm, say) build their
    // own argument list and stop at the ones they care about. Every trailing
    // parameter has a C++ default that reproduces the old behaviour, so emit
    // what is actually there rather than indexing past the end.
    int available = static_cast<int>(op->args.size()) - 3;
    if (extra_args > available) {
      extra_args = available;
    }
    if (channel_fixpipe) {
      ICHECK_EQ(available, 2)
          << "Channel Fixpipe expects a stride and an L1 scale tile";
    }
    std::string scalar_literal;
    if (scalar_fixpipe) {
      // The optional final operand is the total reduction K, including all
      // accumulated tiles. Legacy calls use the supported worst case K=1024.
      ICHECK(available == 2 || available == 3);
      const auto *k = available == 3 ? op->args[5].as<IntImmNode>() : nullptr;
      ICHECK(available == 2 || (k && k->value > 0 && k->value <= 1024))
          << "scalar Fixpipe requires a static reduction K in [1, 1024]";
      const auto *scale = op->args[4].as<FloatImmNode>();
      int exponent = 0;
      ICHECK(scale && scale->value > 0 &&
             scale->value == static_cast<float>(scale->value) &&
             std::frexp(scale->value, &exponent) == 0.5)
          << "scalar Fixpipe scale must be a static positive power of two "
             "representable in FP32";
      ICHECK_LE(16384.0 * (k ? k->value : 1024) * scale->value, 65504.0)
          << "scalar Fixpipe result may exceed the FP16 range";
      scalar_literal = "0x1p" + std::to_string(exponent - 1) + "f";
      extra_args = 2;
    }
    std::vector<std::string> var_names;
    for (int i = 0; i < extra_args; ++i) {
      const auto &expr = op->args[3 + i];
      if (scalar_fixpipe && i == 1) {
        var_names.push_back(scalar_literal);
      } else if (channel_fixpipe && i == 1) {
        const auto *access = expr.as<CallNode>();
        ICHECK(access && access->op.same_as(builtin::tvm_access_ptr()))
            << "Channel Fixpipe expects an L1 scale access pointer";
        var_names.push_back(PrintBufferOffset(access, true));
      } else {
        var_names.push_back(PrintExpr(expr));
      }
    }

    this->PrintIndent();
    this->stream << op_name << "(" << dst_var_id << "[" << dst_offset << "], "
                 << src_var_id << "[" << src_offset << "]";

    for (int i = 0; i < extra_args; ++i) {
      this->stream << ", " << var_names[i];
    }

    // copy_gm_to_l1: append a `need_clear` flag so the helper zero-inits
    // the full L1 tile for the primary copy (dst offset 0). Sub-region copies
    // (non-zero dst offset, e.g. the second DMA of a splice / vertical-merge
    // pattern) must skip the clear, otherwise they clobber data already
    // written into the same NZ tile. dst_offset_expr is the scalar start offset
    // of the destination tile; when it is 0 this DMA targets the tile base and
    // is the natural owner of the tail-padding clear.
    //
    // Pipeline multi-versioned L1 buffers are the exception: each version is
    // an INDEPENDENT full tile whose base sits at k * tile_elements within the
    // versioned allocation, so a version-base copy must own the clear of its
    // own tile (the zero-init covers exactly fractalExtent(dstM, dstN)
    // elements from the view base and cannot leak into a neighbouring
    // version). Distinguish the two structurally:
    //   - a version copy covers FULL rows (realTailM == template dstM) and its
    //     dst offset is a whole multiple of the tile element count
    //     (dstM * realTailN, covering both constant prologue offsets and the
    //     runtime `k * tile` pipelined body);
    //   - a splice sub-region copy covers a strict row subset
    //     (realTailM < dstM) at an offset inside one tile, and must not clear.
    // PR review: without this, every non-zero version skips the clear and a
    // K-tail Mmad accumulates stale data from the previous iteration.
    if (op_name.find("copy_gm_to_l1") != std::string::npos) {
      bool need_clear = is_zero(dst_offset_expr);
      if (!need_clear) {
        // Parse the template dims from the op name: "copy_gm_to_l1<T, dstM,
        // dstN>". dstM (rows) decides whether this is a full-row copy; dstM *
        // dstN is the whole-tile element count used for the version-base
        // divisibility test (both are compile-time, unlike the runtime
        // realTailN which a K-tail pipeline body copy varies).
        int dst_m = 0, dst_n = 0;
        size_t tmpl_pos = op_name.find('<');
        if (tmpl_pos != std::string::npos) {
          std::stringstream ss(op_name.substr(tmpl_pos + 1));
          std::string dtype_token, m_token, n_token;
          if (std::getline(ss, dtype_token, ',') &&
              std::getline(ss, m_token, ',') &&
              std::getline(ss, n_token, '>')) {
            dst_m = std::atoi(m_token.c_str());
            dst_n = std::atoi(n_token.c_str());
          }
        }
        const Array<PrimExpr> &call_args = op->args;
        // args[4] = realTailM (this copy's destination row count).
        const auto *tail_m_imm =
            call_args.size() > 4 ? call_args[4].as<IntImmNode>() : nullptr;
        if (dst_m > 0 && dst_n > 0 && tail_m_imm != nullptr) {
          // The tailM==0 default means "full tile" (the helper remaps 0 to
          // dstM), so a full-row copy is tail_m == 0 || tail_m == dst_m.
          const int64_t tail_m =
              tail_m_imm->value == 0 ? dst_m : tail_m_imm->value;
          const int64_t tile_elems =
              static_cast<int64_t>(dst_m) * static_cast<int64_t>(dst_n);
          if (tail_m == dst_m && tile_elems > 0) {
            // Prove offset % tile_elems == 0 symbolically: covers both the
            // constant case (version prologue: 1*tile_elems) and the pipelined
            // body (k * tile_elems with k runtime).
            arith::Analyzer analyzer;
            need_clear = analyzer.CanProve(
                truncmod(dst_offset_expr,
                         make_const(dst_offset_expr.dtype(), tile_elems)) == 0);
          }
        }
      }
      this->stream << ", " << (need_clear ? "true" : "false");
    }

    // copy_l0c_to_gm's unitFlag rides at the end of the argument list rather
    // than in call order: the list is shared with the PTO codegen, which reads
    // the entries in between by position. Emit it where the C++ helper expects
    // it. A producer that predates it leaves the template default of 0, which
    // is a standalone fixpipe.
    constexpr int kL0cToGmArgc = 10;
    if (op_name.find("copy_l0c_to_gm") != std::string::npos &&
        static_cast<int>(op->args.size()) >= kL0cToGmArgc) {
      this->stream << ", " << PrintExpr(op->args[kL0cToGmArgc - 1]);
    }
    // copy_l0c_to_gm_quant carries the scale behind unitFlag.
    constexpr int kL0cToGmQuantArgc = 11;
    if (op_name.find("copy_l0c_to_gm_quant") != std::string::npos &&
        static_cast<int>(op->args.size()) >= kL0cToGmQuantArgc) {
      // PrintExpr's default precision cannot round-trip an fp32 literal, and
      // a lost mantissa bit moves the value across fixpipe rounding
      // boundaries. Emit with 9 significant digits, which always round-trips.
      const auto *scale_imm =
          op->args[kL0cToGmQuantArgc - 1].as<FloatImmNode>();
      ICHECK(scale_imm != nullptr)
          << "copy_l0c_to_gm_quant expects a constant scale";
      ICHECK(std::isfinite(scale_imm->value)) << "copy scale must be finite";
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.9g", scale_imm->value);
      std::string literal(buf);
      // %.9g drops the decimal point for integral values; "1f" is not a
      // valid C++ float literal, so restore it.
      if (literal.find('.') == std::string::npos &&
          literal.find('e') == std::string::npos) {
        literal += ".0";
      }
      this->stream << ", " << literal << "f";
    }

    this->stream << ");\n";
  } else {
    this->PrintIndent();
    this->stream << "not implemented yet\n";
  }
}

void CodeGenTileLangAscend::SigmoidCodegen(const CallNode *op,
                                           const std::string &op_name) {
  std::vector<std::string> var_names;
  for (int i = 0; i < op->args.size() - 1; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>());
    var_names.push_back(var_name);
  }
  this->PrintIndent();
  this->stream << op_name << "(";
  for (int i = 0; i < var_names.size(); i++) {
    this->stream << var_names[i];
    if (i != var_names.size() - 1) {
      this->stream << ", ";
    }
  }
  this->stream << ", " << PrintExpr(op->args[op->args.size() - 1]) << ");\n";
}

void CodeGenTileLangAscend::RoundCodegen(const CallNode *op,
                                         const std::string &op_name) {
  this->PrintIndent();
  auto var_name_0 = PrintBufferOffset(op->args[0].as<CallNode>());
  auto var_name_1 = PrintBufferOffset(op->args[1].as<CallNode>());
  if (op->args[2].as<CallNode>()) {
    auto var_name_2 = PrintBufferOffset(op->args[2].as<CallNode>());
    this->stream << op_name << "(" << var_name_0 << ", " << var_name_1 << ", "
                 << var_name_2 << ", " << PrintExpr(op->args[3]) << ");\n";
  } else {
    this->stream << "AscendC::Cast(" << var_name_0 << ", " << var_name_1
                 << ", AscendC::RoundMode::CAST_RINT, "
                 << PrintExpr(op->args[2]) << ");\n";
  }
}

void CodeGenTileLangAscend::MulAddDstCodegen(const CallNode *op) {
  // AscendC::MulAddDst(dst, src0, src1, count)
  // dst = src0 * src1 + dst (fused multiply-add)
  auto dst = PrintBufferOffset(op->args[0].as<CallNode>());
  auto src0 = PrintBufferOffset(op->args[1].as<CallNode>());
  auto src1 = PrintBufferOffset(op->args[2].as<CallNode>());
  auto count = PrintExpr(op->args[3]);

  this->PrintIndent();
  this->stream << "AscendC::MulAddDst(" << dst << ", " << src0 << ", " << src1
               << ", " << count << ");\n";
}

void CodeGenTileLangAscend::ClampMaxMinCodegen(const CallNode *op) {
  ICHECK_EQ(op->args.size(), 5U);
  const std::string kind = Downcast<StringImm>(op->args[0])->value;
  const DataType dst_dtype = GetAccessPtrDtype(op->args[1].as<CallNode>());
  const DataType src_dtype = GetAccessPtrDtype(op->args[2].as<CallNode>());
  ICHECK_EQ(dst_dtype, src_dtype)
      << "Clamp operand dtype mismatch: " << dst_dtype << " vs " << src_dtype;
  this->PrintIndent();
  auto var_name_1 = PrintBufferOffset(op->args[1].as<CallNode>());
  auto var_name_2 = PrintBufferOffset(op->args[2].as<CallNode>());
  const std::string op_name = kind.find("ClampMax") != std::string::npos
                                  ? "AscendC::Mins"
                                  : "AscendC::Maxs";
  this->stream << op_name << "<" << getType(src_dtype) << ">(" << var_name_1
               << ", " << var_name_2 << ", " << PrintExpr(op->args[3]) << ", "
               << PrintExpr(op->args[4]) << ");\n";
}

void CodeGenTileLangAscend::ClampCodegen(const CallNode *op) {
  ICHECK_EQ(op->args.size(), 6U);
  const DataType dst_dtype = GetAccessPtrDtype(op->args[1].as<CallNode>());
  const DataType src_dtype = GetAccessPtrDtype(op->args[2].as<CallNode>());
  ICHECK_EQ(dst_dtype, src_dtype)
      << "Clamp operand dtype mismatch: " << dst_dtype << " vs " << src_dtype;
  const std::string type = getType(src_dtype);
  auto var_name_1 = PrintBufferOffset(op->args[1].as<CallNode>());
  auto var_name_2 = PrintBufferOffset(op->args[2].as<CallNode>());

  const bool min_is_tensor = op->args[3].as<CallNode>() != nullptr;
  const bool max_is_tensor = op->args[4].as<CallNode>() != nullptr;

  if (min_is_tensor) {
    auto min_tile = PrintBufferOffset(op->args[3].as<CallNode>());
    this->PrintIndent();
    this->stream << "AscendC::Max<" << type << ">(" << var_name_1 << ", "
                 << var_name_2 << ", " << min_tile << ", "
                 << PrintExpr(op->args[5]) << ");\n";
  } else {
    this->PrintIndent();
    this->stream << "AscendC::Maxs<" << type << ">(" << var_name_1 << ", "
                 << var_name_2 << ", " << PrintExpr(op->args[3]) << ", "
                 << PrintExpr(op->args[5]) << ");\n";
  }

  if (max_is_tensor) {
    auto max_tile = PrintBufferOffset(op->args[4].as<CallNode>());
    this->PrintIndent();
    this->stream << "AscendC::Min<" << type << ">(" << var_name_1 << ", "
                 << var_name_1 << ", " << max_tile << ", "
                 << PrintExpr(op->args[5]) << ");\n";
  } else {
    this->PrintIndent();
    this->stream << "AscendC::Mins<" << type << ">(" << var_name_1 << ", "
                 << var_name_1 << ", " << PrintExpr(op->args[4]) << ", "
                 << PrintExpr(op->args[5]) << ");\n";
  }
}

void CodeGenTileLangAscend::ReinterpretCastCodegen(const CallNode *op) {
  std::vector<std::string> var_names;
  for (int i = 0; i < 2; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>(), false);
    var_names.push_back(var_name);
  }
  this->PrintIndent();
  this->stream << "AscendC::LocalTensor"
               << "<" << Downcast<StringImm>(op->args[2])->value << "> "
               << var_names[0] << " = " << var_names[1] << "."
               << "ReinterpretCast"
               << "<" << Downcast<StringImm>(op->args[2])->value << ">"
               << "();\n";
}

void CodeGenTileLangAscend::CreateSubExperimentCodegen(
    const CallNode *op, const std::string &op_name) {
  PrintOpCall(op, op_name, {0, 3}, {3, op->args.size()});
}

void CodeGenTileLangAscend::CreateAbsExperimentCodegen(
    const CallNode *op, const std::string &op_name) {
  PrintOpCall(op, op_name, {0, 2}, {2, op->args.size()});
}

void CodeGenTileLangAscend::CreateMinsExperimentCodegen(
    const CallNode *op, const std::string &op_name) {
  PrintOpCall(op, op_name, {0, 2}, {2, op->args.size()});
}

void CodeGenTileLangAscend::CreateReduceSumExperimentCodegen(
    const CallNode *op, const std::string &op_name) {
  PrintOpCall(op, op_name, {0, 3}, {3, op->args.size()});
}

void CodeGenTileLangAscend::GatherMaskExperimentCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, op_name, {1, 4}, {4, op->args.size()});
}

void CodeGenTileLangAscend::FillExperimentCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, op_name, {1, 2}, {2, op->args.size()});
}

void CodeGenTileLangAscend::SumExperimentCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, op_name, {1, 3}, {3, op->args.size()});
}

void CodeGenTileLangAscend::CreateDatacacheExperimentCodegen(
    const CallNode *op) {
  std::string op_name = Downcast<StringImm>(op->args[0])->value;
  this->PrintIndent();
  this->stream << op_name << "(";
  this->stream << PrintBufferOffset(op->args[1].as<CallNode>());
  this->stream << ");\n";
}

void CodeGenTileLangAscend::BrcbExperimentCodegen(const CallNode *op) {
  std::string op_name =
      "tl::ascend::" + Downcast<StringImm>(op->args[0])->value;
  PrintOpCall(op, op_name, {1, 3}, {3, 6});
}

bool CodeGenTileLangAscend::EmitVectorHelper(const ObjectRef &semantic_op,
                                             const CallNode *op) {
  if (semantic_op.same_as(builtin::call_extern())) {
    CopyCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_sort32())) {
    Sort32Codegen(op, "AscendC::Sort32");
  } else if (semantic_op.same_as(tl::ascend_compare())) {
    CompareCodegen(op, "AscendC::Compare");
  } else if (semantic_op.same_as(tl::ascend_compare_scalar())) {
    CompareScalarCodegen(op, "AscendC::CompareScalar");
  } else if (semantic_op.same_as(tl::ascend_bitwise_and())) {
    PrintOpCall(op, "AscendC::And", {0, 3}, {3, 4});
  } else if (semantic_op.same_as(tl::ascend_bitwise_or())) {
    PrintOpCall(op, "AscendC::Or", {0, 3}, {3, 4});
  } else if (semantic_op.same_as(tl::ascend_gather())) {
    GatherCodegen(op, "AscendC::Gather");
  } else if (semantic_op.same_as(tl::ascend_reduce())) {
    ReduceOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_mul_add_dst())) {
    MulAddDstCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_sin())) {
    TrigOpCodegen(op, "AscendC::Sin");
  } else if (semantic_op.same_as(tl::ascend_cos())) {
    TrigOpCodegen(op, "AscendC::Cos");
  } else if (semantic_op.same_as(tl::ascend_transpose())) {
    TransposeCodegen(op, "AscendC::Transpose");
  } else if (semantic_op.same_as(tl::ascend_createvecindex())) {
    CreateVecIndexCodegen(op, "AscendC::CreateVecIndex");
  } else if (semantic_op.same_as(tl::ascend_arith_progression())) {
    ArithProgressionCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_sort())) {
    SortCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_merge_sort())) {
    MergeSortCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_topk())) {
    TopKCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_gather_mask())) {
    GatherMaskCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_gatherb())) {
    GatherbCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_select())) {
    SelectCodegen(op, "AscendC::Select");
  } else if (semantic_op.same_as(tl::ascend_init_sort_buf())) {
    InitSortBufCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_pow())) {
    PowerOpCodegen(op, "AscendC::Power");
  } else if (semantic_op.same_as(tl::ascend_bitwise_xor())) {
    PrintOpCall(op, "AscendC::Xor", {0, op->args.size()}, {0, 0});
  } else if (semantic_op.same_as(tl::ascend_broadcast())) {
    BroadcastOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_tail_unary())) {
    TailUnaryOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_tail_binary())) {
    TailBinaryOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_tail_scalar())) {
    TailScalarOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_tail_reduce())) {
    TailReduceOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_tail_compare())) {
    TailCompareOpCodegen(op, false);
  } else if (semantic_op.same_as(tl::ascend_tail_compare_scalar())) {
    TailCompareOpCodegen(op, true);
  } else if (semantic_op.same_as(tl::ascend_tail_select())) {
    TailSelectOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_tail_broadcast())) {
    TailBroadcastOpCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_bilinear_interpolation())) {
    BilinearInterpolationCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_sigmoid())) {
    SigmoidCodegen(op, "AscendC::Sigmoid");
  } else if (semantic_op.same_as(tl::ascend_silu())) {
    SigmoidCodegen(op, "AscendC::Silu");
  } else if (semantic_op.same_as(tl::ascend_round())) {
    RoundCodegen(op, "AscendC::Round");
  } else if (semantic_op.same_as(tl::ascend_sub_experiment())) {
    CreateSubExperimentCodegen(op, "AscendC::Sub");
  } else if (semantic_op.same_as(tl::ascend_abs_experiment())) {
    CreateAbsExperimentCodegen(op, "AscendC::Abs");
  } else if (semantic_op.same_as(tl::ascend_mins_experiment())) {
    CreateMinsExperimentCodegen(op, "AscendC::Mins");
  } else if (semantic_op.same_as(tl::ascend_reducesum_experiment()) ||
             semantic_op.same_as(tl::ascend_reducesum_mask_experiment())) {
    CreateReduceSumExperimentCodegen(op, "AscendC::ReduceSum");
  } else if (semantic_op.same_as(tl::ascend_gather_mask_experiment())) {
    GatherMaskExperimentCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_fill_experiment())) {
    FillExperimentCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_sum_experiment())) {
    SumExperimentCodegen(op);
  } else if (semantic_op.same_as(tl::ascend_brcb_experiment())) {
    BrcbExperimentCodegen(op);
  } else {
    return false;
  }
  return true;
}

void CodeGenTileLangAscend::EmitSelectedVectorTerminal(
    const tl::SelectedCallView &view) {
  switch (view.variant().emitter) {
  case tl::EmitterFamily::kHelper: {
    Call helper_call(view.call()->dtype, view.call()->op, view.semantic_args(),
                     view.call()->span);
    ICHECK(EmitVectorHelper(view.semantic_spec().base, helper_call.get()))
        << "No helper emitter for selected terminal " << view.variant().name;
    return;
  }
  case tl::EmitterFamily::kRawBinary:
    return EmitSelectedRawBinary(view);
  case tl::EmitterFamily::kRawUnary:
    return EmitSelectedRawUnary(view);
  case tl::EmitterFamily::kRawScalar:
  case tl::EmitterFamily::kRawShift:
  case tl::EmitterFamily::kRawSubs:
  case tl::EmitterFamily::kRawDivs:
  case tl::EmitterFamily::kRawAxpy:
    return EmitSelectedRawScalar(view);
  case tl::EmitterFamily::kRawReduce:
    return EmitSelectedRawReduce(view);
  case tl::EmitterFamily::kRawBlockReduce:
    return EmitSelectedRawBlockReduce(view);
  case tl::EmitterFamily::kRawWholeReduce:
    return EmitSelectedRawWholeReduce(view);
  case tl::EmitterFamily::kRawCast:
  case tl::EmitterFamily::kRawRound:
    return EmitSelectedRawCast(view);
  case tl::EmitterFamily::kRawBroadcast:
    return EmitSelectedRawBroadcast(view);
  case tl::EmitterFamily::kRawFill:
    return EmitSelectedRawFill(view);
  case tl::EmitterFamily::kRawClampMaxMin:
  case tl::EmitterFamily::kRawClamp:
    return EmitSelectedRawClamp(view);
  case tl::EmitterFamily::kRawRowExpand:
    return EmitSelectedRawRowExpand(view);
  case tl::EmitterFamily::kRawExpExperiment:
    return EmitSelectedRawExpExperiment(view);
  }
  LOG(FATAL) << "Unknown selected Vector emitter family";
}

void CodeGenTileLangAscend::EmitSelectedRawBinary(
    const tl::SelectedCallView &view) {
  DataType dtype = view.vector_dtype();
  std::vector<std::string> args = CollectBufferArgs(view.semantic_args(), 0, 3);
  args.push_back("AscendC::MASK_PLACEHOLDER");
  args.push_back(PrintExpr(view.repeat_time()));
  args.push_back("AscendC::BinaryRepeatParams()");
  EmitVectorCall(std::string(view.variant().intrinsic) + "<" + getType(dtype) +
                     ", false>",
                 args);
}

void CodeGenTileLangAscend::EmitSelectedRawUnary(
    const tl::SelectedCallView &view) {
  DataType dtype = view.vector_dtype();
  std::vector<std::string> args = CollectBufferArgs(view.semantic_args(), 0, 2);
  args.push_back("AscendC::MASK_PLACEHOLDER");
  args.push_back(PrintExpr(view.repeat_time()));
  args.push_back("AscendC::UnaryRepeatParams()");
  EmitVectorCall(std::string(view.variant().intrinsic) + "<" + getType(dtype) +
                     ", false>",
                 args);
}

void CodeGenTileLangAscend::EmitSelectedRawScalar(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &semantic_args = view.semantic_args();
  DataType dtype = view.vector_dtype();
  DataType scalar_dtype = dtype;
  if (view.variant().emitter == tl::EmitterFamily::kRawAxpy) {
    scalar_dtype = GetAccessPtrDtype(semantic_args[1].as<CallNode>());
  }
  std::vector<std::string> args = CollectBufferArgs(semantic_args, 0, 2);
  std::string scalar;
  this->PrintIndent();
  this->stream << "{\n";
  const auto *access = semantic_args[2].as<CallNode>();
  const bool scalar_access =
      access && access->op.same_as(builtin::tvm_access_ptr());
  const bool transformed_scalar =
      view.variant().emitter == tl::EmitterFamily::kRawSubs ||
      view.variant().emitter == tl::EmitterFamily::kRawDivs;
  const bool promote_scalar_access =
      scalar_access && transformed_scalar &&
      (dtype.is_float16() || dtype == DataType::Float(32));
  if (scalar_access) {
    if (!promote_scalar_access) {
      ICHECK_EQ(scalar_dtype, GetAccessPtrDtype(access));
    }
    std::string buffer = PrintBufferOffset(access, false);
    this->PrintIndent();
    this->stream << "AscendC::PipeBarrier<PIPE_ALL>();\n";
    scalar = buffer + "_scalar";
    this->PrintIndent();
    this->stream << "auto " << scalar << " = " << buffer << ".GetValue("
                 << PrintScalarBufferIndex(
                        access, semantic_args[semantic_args.size() - 2])
                 << ");\n";
  } else if (transformed_scalar) {
    // Negate or take the reciprocal before converting the scalar's type.
    scalar = PrintExpr(semantic_args[2]);
  } else {
    scalar = CoerceScalarArg(semantic_args[2], scalar_dtype);
  }
  if (view.variant().emitter == tl::EmitterFamily::kRawSubs) {
    std::string value =
        promote_scalar_access ? "(float)(" + scalar + ")" : "(" + scalar + ")";
    scalar = getType(dtype) + "(-(" + value + "))";
  } else if (view.variant().emitter == tl::EmitterFamily::kRawDivs) {
    std::string divisor =
        scalar_access ? "(float)(" + scalar + ")" : "(" + scalar + ")";
    std::string reciprocal = "1.0f / " + divisor;
    scalar = dtype.is_float16() ? "half(" + reciprocal + ")" : reciprocal;
  }
  args.push_back(scalar);
  args.push_back("AscendC::MASK_PLACEHOLDER");
  args.push_back(PrintExpr(view.repeat_time()));
  std::string repeat_params = "AscendC::UnaryRepeatParams()";
  if (view.variant().emitter == tl::EmitterFamily::kRawAxpy &&
      dtype.bytes() > scalar_dtype.bytes()) {
    // dav-c220 vaxpy advances a half source by four DataBlocks while the
    // float destination advances by eight.  This is the same physical ABI
    // used by the CANN count-form wrapper, but without its mask side effects.
    repeat_params = "AscendC::UnaryRepeatParams(1, 1, 8, 4)";
  }
  args.push_back(repeat_params);
  std::string intrinsic = view.variant().intrinsic;
  std::string templates = getType(dtype) + ", false";
  if (view.variant().emitter == tl::EmitterFamily::kRawAxpy) {
    templates = getType(dtype) + ", " + getType(scalar_dtype) + ", false";
  }
  EmitVectorCall(intrinsic + "<" + templates + ">", args);
  this->PrintIndent();
  this->stream << "}\n";
}

void CodeGenTileLangAscend::EmitSelectedRawReduce(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &args = view.semantic_args();
  std::string tagged = "tl::ascend::" + Downcast<StringImm>(args[0])->value;
  std::vector<std::string> buffers;
  for (size_t i = 1; i < args.size(); ++i) {
    if (args[i].as<CallNode>()) {
      buffers.push_back(PrintBufferOffset(args[i].as<CallNode>()));
    }
  }
  ICHECK_GE(buffers.size(), 2U);
  size_t begin = tagged.find('<');
  size_t end = tagged.rfind('>');
  ICHECK(begin < end);
  std::string params = tagged.substr(begin + 1, end - begin - 1);
  std::vector<std::string> pieces;
  std::stringstream parser(params);
  std::string piece;
  while (std::getline(parser, piece, ',')) {
    size_t first = piece.find_first_not_of(" \t");
    size_t last = piece.find_last_not_of(" \t");
    pieces.push_back(first == std::string::npos
                         ? ""
                         : piece.substr(first, last - first + 1));
  }
  ICHECK_EQ(pieces.size(), 4U);
  int64_t m = std::stoll(pieces[1]);
  int64_t n = std::stoll(pieces[2]);
  int64_t dim = std::stoll(pieces[3]);
  ICHECK(view.variant().selector == tl::SelectorRecipe::kReduceNarrow);
  const auto *physical = args.back().as<IntImmNode>();
  ICHECK(physical != nullptr);
  int64_t bytes =
      pieces[0] == "float" || pieces[0] == "int32_t" || pieces[0] == "uint32_t"
          ? 4
          : (pieces[0] == "half" || pieces[0] == "bfloat16_t" ||
                     pieces[0] == "int16_t" || pieces[0] == "uint16_t"
                 ? 2
                 : 1);
  ICHECK_EQ(dim, -1);
  ICHECK_EQ((physical->value * bytes) % 32, 0);
  std::string helper =
      tagged.find("reduce_sum") != std::string::npos   ? "reduce_sum_narrow"
      : tagged.find("reduce_min") != std::string::npos ? "reduce_min_narrow"
                                                       : "reduce_max_narrow";
  this->PrintIndent();
  this->stream << "tl::ascend::" << helper << "<" << pieces[0] << ", false>("
               << buffers[0] << ", " << buffers[1] << ", " << n << ", " << m
               << ", " << physical->value * bytes / 32 << ");\n";
}

void CodeGenTileLangAscend::EmitSelectedRawBlockReduce(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &semantic_args = view.semantic_args();
  std::vector<std::string> args = CollectBufferArgs(semantic_args, 0, 2);
  for (size_t i = 2; i < semantic_args.size(); ++i) {
    args.push_back(PrintExpr(semantic_args[i]));
  }
  DataType dtype = GetAccessPtrDtype(semantic_args[1].as<CallNode>());
  EmitVectorCall(std::string(view.variant().intrinsic) + "<" + getType(dtype) +
                     ", false>",
                 args);
}

void CodeGenTileLangAscend::EmitSelectedRawWholeReduce(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &semantic_args = view.semantic_args();
  std::vector<std::string> args = CollectBufferArgs(semantic_args, 0, 2);
  bool has_order =
      !view.semantic_spec().base.same_as(tl::ascend_wholereducesum());
  size_t end = has_order ? semantic_args.size() - 1 : semantic_args.size();
  for (size_t i = 2; i < end; ++i) {
    args.push_back(PrintExpr(semantic_args[i]));
  }
  if (has_order) {
    args.push_back("AscendC::ReduceOrder::" +
                   Downcast<StringImm>(semantic_args.back())->value);
  }
  DataType dtype = GetAccessPtrDtype(semantic_args[1].as<CallNode>());
  EmitVectorCall(std::string(view.variant().intrinsic) + "<" + getType(dtype) +
                     ", false>",
                 args);
}

void CodeGenTileLangAscend::EmitSelectedRawCast(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &semantic_args = view.semantic_args();
  DataType dst = GetAccessPtrDtype(semantic_args[0].as<CallNode>());
  DataType src = GetAccessPtrDtype(semantic_args[1].as<CallNode>());
  ICHECK(dst.bits() > 0 && src.bits() > 0);
  int dst_stride = 8;
  int src_stride = 8;
  if (dst.bits() > src.bits()) {
    ICHECK_EQ((8 * src.bits()) % dst.bits(), 0);
    src_stride = 8 * src.bits() / dst.bits();
  } else if (src.bits() > dst.bits()) {
    ICHECK_EQ((8 * dst.bits()) % src.bits(), 0);
    dst_stride = 8 * dst.bits() / src.bits();
  }
  ICHECK_GT(dst_stride, 0);
  ICHECK_GT(src_stride, 0);
  std::string mode = view.variant().emitter == tl::EmitterFamily::kRawRound
                         ? "CAST_RINT"
                         : Downcast<StringImm>(semantic_args[2])->value;
  std::vector<std::string> args = CollectBufferArgs(semantic_args, 0, 2);
  args.push_back("AscendC::RoundMode::" + mode);
  args.push_back("AscendC::MASK_PLACEHOLDER");
  args.push_back("1");
  args.push_back("AscendC::UnaryRepeatParams(1, 1, " +
                 std::to_string(dst_stride) + ", " +
                 std::to_string(src_stride) + ")");
  EmitVectorCall(
      "AscendC::Cast<" + getType(dst) + ", " + getType(src) + ", false>", args);
}

void CodeGenTileLangAscend::EmitSelectedRawBroadcast(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &args = view.semantic_args();
  std::string name = "tl::ascend::" + Downcast<StringImm>(args[0])->value;
  ICHECK(!name.empty() && name.back() == '>');
  name.insert(name.size() - 1, ", false");
  ICHECK(args[3].as<IntImmNode>());
  int dim = Downcast<IntImm>(args[3])->value;
  this->PrintIndent();
  this->stream << name << "(" << PrintBufferOffset(args[1].as<CallNode>())
               << "," << PrintBufferOffset(args[2].as<CallNode>()) << ",";
  PrintConstArray(args, 4, dim);
  this->stream << ", ";
  PrintConstArray(args, 4 + dim, dim);
  this->stream << ");\n";
}

void CodeGenTileLangAscend::EmitSelectedRawFill(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &semantic_args = view.semantic_args();
  DataType dtype = GetAccessPtrDtype(semantic_args[1].as<CallNode>());
  std::vector<std::string> args;
  args.push_back(PrintBufferOffset(semantic_args[1].as<CallNode>()));
  args.push_back(PrintExpr(semantic_args[2]));
  args.push_back("AscendC::MASK_PLACEHOLDER");
  args.push_back("1");
  args.push_back("1");
  args.push_back("8");
  EmitVectorCall("AscendC::Duplicate<" + getType(dtype) + ", false>", args);
}

void CodeGenTileLangAscend::EmitSelectedRawClamp(
    const tl::SelectedCallView &view) {
  const Array<PrimExpr> &args = view.semantic_args();
  DataType dtype = GetAccessPtrDtype(args[1].as<CallNode>());
  std::string type = getType(dtype);
  std::string dst = PrintBufferOffset(args[1].as<CallNode>());
  std::string src = PrintBufferOffset(args[2].as<CallNode>());

  // Tensor bounds: emit tile-to-tile Max/Min (from PR #1620).
  // Scalar bounds continue to the mask-managed scalar path below.
  const bool min_is_tensor = args[3].as<CallNode>() != nullptr;
  const bool max_is_tensor = args[4].as<CallNode>() != nullptr;
  if (min_is_tensor || max_is_tensor) {
    std::string count = (args.size() > 5) ? PrintExpr(args[5]) : "";
    if (min_is_tensor) {
      std::string min_tile = PrintBufferOffset(args[3].as<CallNode>());
      this->PrintIndent();
      this->stream << "AscendC::Max<" << type << ">(" << dst << ", " << src
                   << ", " << min_tile << ", " << count << ");\n";
    } else {
      this->PrintIndent();
      this->stream << "AscendC::Maxs<" << type << ">(" << dst << ", " << src
                   << ", " << PrintExpr(args[3]) << ", " << count << ");\n";
    }
    if (max_is_tensor) {
      std::string max_tile = PrintBufferOffset(args[4].as<CallNode>());
      this->PrintIndent();
      this->stream << "AscendC::Min<" << type << ">(" << dst << ", " << dst
                   << ", " << max_tile << ", " << count << ");\n";
    } else {
      this->PrintIndent();
      this->stream << "AscendC::Mins<" << type << ">(" << dst << ", " << dst
                   << ", " << PrintExpr(args[4]) << ", " << count << ");\n";
    }
    return;
  }

  auto emit = [&](const std::string &api, const std::string &input,
                  const PrimExpr &scalar) {
    std::vector<std::string> args{dst,
                                  input,
                                  PrintExpr(scalar),
                                  "AscendC::MASK_PLACEHOLDER",
                                  "1",
                                  "AscendC::UnaryRepeatParams()"};
    EmitVectorCall(api + "<" + type + ", false>", args);
  };
  if (view.variant().emitter == tl::EmitterFamily::kRawClampMaxMin) {
    emit(view.variant().intrinsic, src, args[3]);
    return;
  }
  emit("AscendC::Maxs", src, args[3]);
  emit("AscendC::Mins", dst, args[4]);
}

void CodeGenTileLangAscend::MaskSetterCodegen(const CallNode *op) {
  if (platform_ == "M300") {
    if (op->op.same_as(tl::ascend_set_mask_mode())) {
      const auto *mode = op->args[0].as<IntImmNode>();
      ICHECK(mode) << "dav-m300: mask mode must be a constant";
      m300_mask_mode_ = static_cast<int>(mode->value);
      m300_calcount_.clear();
      m300_normal_full_ = false;
      m300_normal_hi_all_ones_ = false;
      return;
    }
    ICHECK(op->op.same_as(tl::ascend_set_mask_payload()));
    std::string lo = PrintExpr(op->args[0]);
    std::string hi = op->args.size() > 1 ? PrintExpr(op->args[1]) : "0";
    const std::string kAllOnes = "0xffffffffffffffffULL";
    if (m300_mask_mode_ == 1) {
      ICHECK(m300_calcount_.empty())
          << "dav-m300: two counter payloads before a Vector call; "
             "the count for the next call is ambiguous";
      PrimExpr payload = op->args[0];
      while (const auto *cast = payload.as<CastNode>()) {
        payload = cast->value;
      }
      m300_calcount_ = PrintExpr(payload);
    } else if (m300_mask_mode_ == 0) {
      const bool hi_ok = hi == kAllOnes || hi == "(uint64_t)0" || hi == "0" ||
                         hi == "0ULL" || hi == "(uint64_t)0ULL";
      ICHECK(lo == kAllOnes && hi_ok)
          << "dav-m300: partial NORMAL vector mask is not representable as a "
             "single calCount (lo="
          << lo << ", hi=" << hi << ")";
      m300_normal_full_ = true;
      m300_normal_hi_all_ones_ = (hi == kAllOnes);
    } else {
      LOG(FATAL) << "dav-m300: mask payload without a preceding mask mode";
    }
    return;
  }
  if (op->op.same_as(tl::ascend_set_mask_mode())) {
    ICHECK_EQ(op->args.size(), 1U);
    const auto *mode = op->args[0].as<IntImmNode>();
    ICHECK(mode && (mode->value == 0 || mode->value == 1));
    this->PrintIndent();
    this->stream << (mode->value == 0 ? "AscendC::SetMaskNorm();\n"
                                      : "AscendC::SetMaskCount();\n");
    return;
  }
  ICHECK(op->op.same_as(tl::ascend_set_mask_payload()));
  ICHECK_EQ(op->args.size(), 2U);
  auto print_payload = [&](const PrimExpr &value) {
    const auto *imm = value.as<IntImmNode>();
    if (imm && imm->dtype.is_uint() && imm->dtype.bits() == 64 &&
        imm->value < 0) {
      std::ostringstream out;
      out << "0x" << std::hex << static_cast<uint64_t>(imm->value) << "ULL";
      return out.str();
    }
    const auto *call = value.as<CallNode>();
    if (call && call->op.same_as(tir::builtin::large_uint_imm())) {
      ICHECK_EQ(call->args.size(), 2U);
      uint64_t low = Downcast<IntImm>(call->args[0])->value;
      uint64_t high = Downcast<IntImm>(call->args[1])->value;
      std::ostringstream out;
      out << "0x" << std::hex << ((high << 32U) | low) << "ULL";
      return out.str();
    }
    return PrintExpr(value);
  };
  // Expressions may emit prerequisite statements before yielding their value.
  const std::string high = print_payload(op->args[1]);
  const std::string low = print_payload(op->args[0]);
  this->PrintIndent();
  this->stream << "AscendC::SetVectorMask<uint8_t>(" << high << ", " << low
               << ");\n";
}

} // namespace codegen
} // namespace tvm
