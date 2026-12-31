// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file target/codegen_ascend_pto.cc
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/container/string.h>
#include <tvm/runtime/registry.h>
#include <tvm/tir/expr_functor.h>
#include <tvm/tir/index_map.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../op/ascend.h"
#include "../op/builtin.h"
#include "../transform/common/attr.h"
#include "arith/pattern_match.h"
#include "codegen_ascend_pto.h"
#include "utils.h"

namespace tvm {
namespace codegen {
const std::string kAscendPtoScope = "tl::ascend_pto::";

using ShapeInfo = CodeGenTileLangAscendPto::ShapeInfo;

using BufferInfo = CodeGenTileLangAscendPto::BufferInfo;

namespace {

class ShapeVarCollector : public tir::ExprVisitor {
public:
  std::vector<const tir::VarNode *> vars;

  void VisitExpr_(const tir::VarNode *op) override { vars.push_back(op); }
};
} // namespace

// ---------------------------------------------------------------------------
// Hardware / platform constants
// ---------------------------------------------------------------------------
constexpr int kUbAlignmentBytes = 32;
constexpr int kAlignment16Bytes = 16;
constexpr int kUbAlignmentMask = kUbAlignmentBytes - 1;
// UB capacity ceiling for codegen-internal scratch. The memory planner caps
// user buffers at 196352 B (ASCEND_SHARED_MEM_SIZE); internal scratch is
// layered on top of the planned buffers and must not push the total end
// address past the hardware-verified 192 KiB envelope.
constexpr int64_t kUbCapacityBytes = 196608;
constexpr int kVectorRepeatBytes = 256;
constexpr int kEleNumPerC0 = 16;
constexpr int kDefaultL0SliceSize = 128;
constexpr int kL0CSliceElements = 256;
constexpr int kSortBlockSize = 32;
constexpr int kTransposeTileSize = 16;
constexpr int kTransposeScratchAddr = 2048;
constexpr int kA5CubeFlagOffset = 16;
constexpr int kFftsBaseConfig = 1;
constexpr int kFftsModeShift = 4;
constexpr int kFftsFlagShift = 8;
constexpr int kSelectTensorSrc = 2;
constexpr int kSelectScalarSrc = 1;
constexpr int kMaxDimsForStride = 5;

namespace {

bool ParseConstBoolArg(const PrimExpr &expr, bool default_value = true) {
  if (!expr.defined() || !expr.dtype().is_bool()) {
    return default_value;
  }
  return !is_zero(expr);
}

std::string GetReduceMergeOpName(CodeGenTileLangAscendPto::ReduceKind kind) {
  switch (kind) {
  case CodeGenTileLangAscendPto::ReduceKind::SUM:
    return "TADD";
  case CodeGenTileLangAscendPto::ReduceKind::MAX:
    return "TMAX";
  case CodeGenTileLangAscendPto::ReduceKind::MIN:
    return "TMIN";
  }
  LOG(FATAL) << "Unsupported reduce kind";
  return "";
}

} // namespace

// Returns floor(log2(x)). Asserts x is a power of 2.
static int Log2AssertPowerOf2(int x) {
  int r = 0;
  while (x > 1) {
    ICHECK_EQ(x & 1, 0) << "log2 expects power-of-2 input, got: " << x;
    x >>= 1;
    ++r;
  }
  return r;
}

static std::string getType(const DataType &dtype) {
  if (dtype.is_float16())
    return "half";
  if (dtype.is_float())
    return "float";
  if (dtype.is_bfloat16())
    return "bfloat16_t";
  if (dtype.is_float8_e4m3fn())
    return "float8_e4m3_t";
  if (dtype.is_float8_e5m2())
    return "float8_e5m2_t";
  if (dtype.is_float8_e4m3fn())
    return "float8_e4m3_t";
  if (dtype.is_float8_e5m2())
    return "float8_e5m2_t";

  if (dtype.is_int()) {
    switch (dtype.bits()) {
    case 4:
      return "int4b_t";
    case 8:
      return "int8_t";
    case 16:
      return "int16_t";
    case 32:
      return "int";
    case 64:
      return "int64_t";
    }
  }

  if (dtype.is_uint()) {
    switch (dtype.bits()) {
    case 8:
      return "uint8_t";
    case 16:
      return "uint16_t";
    case 32:
      return "uint32_t";
    case 64:
      return "uint64_t";
    }
  }

  LOG(FATAL) << "Unsupported data type: " << dtype;
  return "";
}

static std::pair<int32_t, int32_t>
GetShapeFromBufferInfo(const BufferInfo &info) {
  auto &shape = info.shape;
  if (shape.size() == 1)
    return {1, Downcast<IntImm>(shape[0])->value};
  return {Downcast<IntImm>(shape[0])->value, Downcast<IntImm>(shape[1])->value};
}

static DataType GetAccessPtrDtypePto(const CallNode *access_ptr) {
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

int32_t GetTypeLen(std::string type) {
  int32_t typeSize = 1;
  if (type == "float") {
    typeSize = 4;
  } else if (type == "bfloat16_t") {
    typeSize = 2;
  } else if (type == "half") {
    typeSize = 2;
  } else if (type == "int8_t" || type == "uint8_t" || type == "float8_e4m3_t" ||
             type == "float8_e5m2_t") {
    typeSize = 1;
  } else if (type == "int16_t" || type == "uint16_t") {
    typeSize = 2;
  } else if (type == "int" || type == "uint32_t") {
    typeSize = 4;
  } else if (type == "int4b_t") {
    LOG(FATAL) << "int4 is not supported by the pto target: the pto-isa "
                  "instruction set currently lacks the int4 instructions "
                  "(mad_s4 for W4A4 matmul, vconv_f162s4 / vconv_s42f16 for "
                  "quantization), see "
                  "https://gitcode.com/cann/pto-isa/issues/115. Use the "
                  "default ascendc target for int4 kernels.";
  } else {
    ICHECK(false) << "Unsupported datatype";
  }
  return typeSize;
}

int GetValidShape(int shape, const std::string &dtype) {
  int dtype_len = GetTypeLen(dtype);
  int shape_mod = shape * dtype_len % kUbAlignmentBytes;
  if (shape_mod == 0) {
    return shape;
  }
  return shape + (kUbAlignmentBytes - shape_mod) / dtype_len;
}

int GetValid16BytesShape(int shape) {
  int shape_mod = shape % kAlignment16Bytes;
  if (shape_mod == 0) {
    return shape;
  }
  return shape + (kAlignment16Bytes - shape_mod);
}

int GetRowReduceTmpCol(int valid_col, const std::string &dtype) {
  int dtype_len = GetTypeLen(dtype);
  int elem_per_repeat = kVectorRepeatBytes / dtype_len;
  int tmp_col = valid_col <= elem_per_repeat
                    ? 1
                    : std::max(valid_col / 2, elem_per_repeat);
  return GetValidShape(tmp_col, dtype);
}

std::string CodeGenTileLangAscendPto::GetVarId(const Var &var) const {
  auto it = var_idmap_.find(var.get());
  return (it != var_idmap_.end() && !it->second.empty())
             ? it->second
             : std::string(var->name_hint);
}

BufferInfo CodeGenTileLangAscendPto::GetBufferInfo(const PrimExpr &arg) const {
  auto *access_ptr = arg.as<CallNode>();
  ICHECK(access_ptr)
      << "Argument is not a CallNode representing a buffer access.";

  BufferInfo info;
  info.access_ptr = access_ptr;
  info.var = Downcast<Var>(access_ptr->args[1]);
  info.id = GetVarId(info.var);
  info.offset = access_ptr->args[2];
  info.dtype = access_ptr->args[0].as<CallNode>()->dtype;
  ICHECK(buffer_shapess_.count(info.var))
      << "Buffer shape not found for: " << info.var->name_hint;
  info.shape = buffer_shapess_.at(info.var);
  return info;
}

std::string
CodeGenTileLangAscendPto::GetTempVarName(const std::string &temp_name) {
  return temp_name + "_" + "temp" + "_" +
         std::to_string(counters_[temp_name]++);
}

void CodeGenTileLangAscendPto::CreateUbVariableND(const std::string &temp_name,
                                                  const ShapeInfo &shape_info) {
  this->PrintIndent();
  this->stream << kAscendPtoScope << "TileUbDataND<" << shape_info.type << ", "
               << shape_info.slice_row << ", " << shape_info.slice_col << ", "
               << shape_info.slice_valid_row << ", "
               << shape_info.slice_valid_col << "> " << temp_name << ";\n";

  this->PrintIndent();
  this->stream << "TASSIGN(" << temp_name << ", " << shape_info.first_addr
               << " + " << shape_info.offset << " * "
               << GetTypeLen(shape_info.type) << ");\n";
}

void CodeGenTileLangAscendPto::CreateUbVariableDN(const std::string &temp_name,
                                                  const ShapeInfo &shape_info) {
  this->PrintIndent();
  this->stream << kAscendPtoScope << "TileUbDataDN<" << shape_info.type << ", "
               << shape_info.slice_col << ", " << shape_info.slice_row << ", "
               << shape_info.slice_valid_col << ", "
               << shape_info.slice_valid_row << "> " << temp_name << ";\n";

  this->PrintIndent();
  this->stream << "TASSIGN(" << temp_name << ", " << shape_info.first_addr
               << " + " << shape_info.offset << " * "
               << GetTypeLen(shape_info.type) << ");\n";
}

std::string CodeGenTileLangAscendPto::CreateUbVariableDynamic(
    const ShapeInfo &shape_info, const std::string &valid_row,
    const std::string &valid_col) {
  std::string temp = GetTempVarName(shape_info.ub_name);
  this->PrintIndent();
  this->stream << kAscendPtoScope << "TileUbDataND<" << shape_info.type << ", "
               << shape_info.row << ", " << shape_info.col
               << ", pto::DYNAMIC, pto::DYNAMIC> " << temp << "(" << valid_row
               << ", " << valid_col << ");\n";
  this->PrintIndent();
  this->stream << "TASSIGN(" << temp << ", " << shape_info.first_addr << " + "
               << shape_info.offset << " * " << GetTypeLen(shape_info.type)
               << ");\n";
  return temp;
}

std::string
CodeGenTileLangAscendPto::ResolveUbSliceName(const ShapeInfo &info) {
  if (!info.is_slice)
    return info.ub_name;
  std::string temp = GetTempVarName(info.ub_name);
  CreateUbVariableND(temp, info);
  return temp;
}

std::string
CodeGenTileLangAscendPto::ResolveCubeSliceName(const ShapeInfo &info,
                                               const std::string &tile_name) {
  if (!info.is_slice)
    return info.ub_name;
  std::string temp = GetTempVarName(info.ub_name);
  CreateCubeVariable(temp, info, tile_name);
  return temp;
}

void CodeGenTileLangAscendPto::CreateCubeVariable(
    const std::string &temp_name, const ShapeInfo &shape_info,
    const std::string &tile_name) {
  int32_t slice_row = shape_info.slice_row;
  int32_t slice_col = shape_info.slice_col;

  this->PrintIndent();
  this->stream << tile_name << "<" << shape_info.type << ", " << slice_row
               << ", " << slice_col << ", " << slice_row << ", " << slice_col
               << "> " << temp_name << ";\n";

  this->PrintIndent();
  this->stream << "TASSIGN(" << temp_name << ", " << shape_info.first_addr
               << " + " << shape_info.offset << " * "
               << GetTypeLen(shape_info.type) << ");\n";
}

ShapeInfo CodeGenTileLangAscendPto::GetSliceInfo(const CallNode *op) {
  ICHECK(op);
  ICHECK(op->op.same_as(builtin::tvm_access_ptr()));

  Var buffer_var = Downcast<Var>(op->args[1]);

  ICHECK(buffer_shapess_.count(buffer_var))
      << "Buffer shape not found: " << buffer_var->name_hint;
  auto shape = buffer_shapess_.at(buffer_var);

  int32_t row = 1;
  int32_t col = 1;
  int32_t valid_row = 1;
  int32_t valid_col = 1;
  if (shape.size() == 1) {
    row = 1;
    col = shape[0].as<IntImmNode>()->value;
  } else if (shape.size() == 2 && shape[0].as<IntImmNode>()->value == 0) {
    row = 1;
    col = shape[1].as<IntImmNode>()->value;
  } else if (shape.size() == 2 && shape[1].as<IntImmNode>()->value == 0) {
    row = 1;
    col = shape[0].as<IntImmNode>()->value;
  } else {
    ICHECK(shape[0]->IsInstance<IntImmNode>()) << "Shape[0] is not IntImm!";
    ICHECK(shape[1]->IsInstance<IntImmNode>()) << "Shape[1] is not IntImm!";
    row = shape[0].as<IntImmNode>()->value;
    col = shape[1].as<IntImmNode>()->value;
  }

  if (shape.size() == 4) {
    // 4-element shape from Flatten2DPass: {M, N_aligned, valid_M, valid_N}
    ICHECK(shape[2]->IsInstance<IntImmNode>()) << "Shape[2] is not IntImm!";
    ICHECK(shape[3]->IsInstance<IntImmNode>()) << "Shape[3] is not IntImm!";
    valid_row = shape[2].as<IntImmNode>()->value;
    valid_col = shape[3].as<IntImmNode>()->value;
  } else {
    valid_row = row;
    valid_col = col;
  }

  const auto *extent_imm = op->args[3].as<IntImmNode>();
  bool has_dynamic_extent = (extent_imm == nullptr);
  int32_t extent = extent_imm ? static_cast<int32_t>(extent_imm->value)
                              : static_cast<int32_t>(row * col);
  // Use valid_col (logical column width) for slice dimension computation,
  // not col (which may be alignment-padded by Flatten2DPass).
  int32_t slice_valid_row = (extent / valid_col) > 1 ? (extent / valid_col) : 1;
  int32_t slice_valid_col = extent > valid_col ? valid_col : extent;

  ICHECK(buffer_address_map_.count(buffer_var))
      << "Buffer address not found: " << buffer_var->name_hint;
  auto src_addr = buffer_address_map_.at(buffer_var);
  // PTO pads the UB rows to 32 bytes, so the physical row pitch (col) can
  // exceed the logical one (valid_col). Buffer-region offsets arrive in
  // logical row-major coordinates (row * valid_col + col); translate them
  // to the physical pitch so a slice starting past row zero lands on the
  // right physical row.
  PrimExpr offset_expr = op->args[2];
  // The offset coordinates use the buffer's row pitch: an explicit-stride
  // buffer carries its own pitch (already the physical one when it matches
  // the padded col), while a compact buffer uses the logical inner extent.
  // Translate only when the coordinate pitch differs from the physical one:
  // this also covers an explicit stride wider than the padded col on an
  // otherwise aligned shape, where col == valid_col but the offsets still
  // need remapping.
  PrimExpr pitch = Integer(valid_col);
  auto stride_it = buffer_row_strides_.find(buffer_var);
  if (stride_it != buffer_row_strides_.end()) {
    pitch = (*stride_it).second;
  }
  if (shape.size() == 4) {
    arith::Analyzer analyzer;
    if (!analyzer.CanProve(pitch == col)) {
      offset_expr =
          analyzer.Simplify(floordiv(offset_expr, pitch) * Integer(col) +
                            floormod(offset_expr, pitch));
    }
  }
  auto offset = PrintExpr(offset_expr);

  auto type = getType(op->args[0].dtype());

  // Use valid dimensions for is_slice comparison, since extent reflects
  // the logical (unpadded) access size.
  const DataType access_dtype = op->args[0].dtype();
  const auto dtype_it = buffer_dtypes_.find(buffer_var.get());
  const bool is_retyped =
      dtype_it != buffer_dtypes_.end() && dtype_it->second != access_dtype;
  bool is_slice;
  if (has_dynamic_extent) {
    is_slice = true;
  } else if (shape.size() == 1) {
    is_slice = is_retyped || extent != valid_col;
  } else {
    is_slice = is_retyped || extent != valid_row * valid_col;
  }

  int32_t slice_row = slice_valid_row;
  int32_t slice_col = GetValidShape(slice_valid_col, type);

  auto ub_name = var_idmap_[op->args[1].as<VarNode>()];
  return ShapeInfo{
      row,    col,      slice_row, slice_col, slice_valid_row, slice_valid_col,
      extent, src_addr, offset,    type,      ub_name,         is_slice};
}

ShapeInfo
CodeGenTileLangAscendPto::GetCompareMaskInfo(const CallNode *dst_call,
                                             const ShapeInfo &src_info) {
  ICHECK(dst_call);
  ICHECK(dst_call->op.same_as(builtin::tvm_access_ptr()));

  Var buffer_var = Downcast<Var>(dst_call->args[1]);
  ICHECK(buffer_shapess_.count(buffer_var))
      << "Buffer shape not found: " << buffer_var->name_hint;
  auto shape = buffer_shapess_.at(buffer_var);

  ICHECK(shape.size() == 4)
      << "Expected a 4D PTO mask shape [M, N, Valid_M, Valid_N], but got "
      << shape.size() << "D for " << buffer_var->name_hint;
  ICHECK(shape[0]->IsInstance<IntImmNode>());
  ICHECK(shape[1]->IsInstance<IntImmNode>());
  ICHECK(shape[2]->IsInstance<IntImmNode>());
  ICHECK(shape[3]->IsInstance<IntImmNode>());

  int32_t row = shape[0].as<IntImmNode>()->value;
  int32_t col = shape[1].as<IntImmNode>()->value;
  int32_t valid_col = shape[3].as<IntImmNode>()->value;

  // Memory planning may reuse a wider tensor buffer for the packed uint8
  // predicate.  In that case buffer_shapess_ describes the backing storage
  // (for example [4, 64] half) rather than the logical mask ([4, 8] uint8).
  // Recover the mask width from its access extent so PTO sees the same
  // 32-byte-aligned row stride as it would for a standalone mask allocation.
  const DataType access_dtype = dst_call->args[0].dtype();
  const auto dtype_it = buffer_dtypes_.find(buffer_var.get());
  const bool is_retyped =
      dtype_it != buffer_dtypes_.end() && dtype_it->second != access_dtype;
  if (is_retyped) {
    const auto *extent_imm = dst_call->args[3].as<IntImmNode>();
    row = src_info.row;
    ICHECK_GT(row, 0);
    if (extent_imm) {
      ICHECK_EQ(extent_imm->value % row, 0)
          << "Compare mask extent must be divisible by its row count";
      valid_col = static_cast<int32_t>(extent_imm->value / row);
    } else {
      valid_col = (src_info.col + 7) / 8;
    }
    col = GetValidShape(valid_col, getType(access_dtype));
  }

  int32_t slice_valid_row = src_info.slice_valid_row;
  int32_t slice_valid_col =
      std::min(valid_col, (src_info.slice_valid_col + 7) / 8);
  int32_t slice_row = slice_valid_row;
  int32_t slice_col = col;

  ICHECK(buffer_address_map_.count(buffer_var))
      << "Buffer address not found: " << buffer_var->name_hint;
  auto src_addr = buffer_address_map_.at(buffer_var);
  auto offset = PrintExpr(dst_call->args[2]);
  auto type = getType(dst_call->args[0].dtype());
  auto ub_name = var_idmap_[dst_call->args[1].as<VarNode>()];

  return ShapeInfo{row,
                   col,
                   slice_row,
                   slice_col,
                   slice_valid_row,
                   slice_valid_col,
                   src_info.extent,
                   src_addr,
                   offset,
                   type,
                   ub_name,
                   true};
}

CodeGenTileLangAscendPto::CodeGenTileLangAscendPto(std::string platform) {
  // restrict_keyword_ = "__gm__ uint8_t *";
  platform_ = platform;
}

void CodeGenTileLangAscendPto::PrintFuncPrefix(std::ostream &os) {
  // os << "extern \"C\" CATLASS_GLOBAL\n";
}

std::string CodeGenTileLangAscendPto::Finish() {
  if (this->platform_ == "A5") {
    decl_stream << "#define PTO_PLATFORM_A5\n";
  }
  decl_stream << "#include \"tl_templates/pto/common.h\"\n";
  decl_stream << "#include <pto/pto-inst.hpp>\n";
  decl_stream << "#include \"acl/acl.h\"\n";
  decl_stream << "#include <runtime/rt_ffts.h>\n";
  if (enable_exception_dump_) {
    decl_stream << "#include \"tl_templates/ascend/exception_dump.h\"\n";
  }

  if (has_dump_tensor_) {
    decl_stream << "#include \"tl_templates/pto/printf.h\"\n";
  }

  decl_stream << "using namespace pto;\n";
  decl_stream << "\n";
  std::ostringstream code;
  code << decl_stream.str();
  code << stream.str();
  return code.str();
}

void CodeGenTileLangAscendPto::VisitStmt_(const tir::ForNode *op) {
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
  std::string vid = AllocVarID(op->loop_var.get());
  std::string start = PrintExpr(op->min);
  for_num_map_[vid] = extent;
  stream << "\n  for (";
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

void CodeGenTileLangAscendPto::PrintType(DataType t,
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
  } else if (t == DataType::Bool()) {
    os << "bool";
    return;
  } else if (t.is_vector_bool()) {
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
        LOG(FATAL) << "Cannot convert type " << t << " to NPU type!";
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
        LOG(FATAL) << "Cannot convert type " << t << " to NPU type!";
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
  LOG(FATAL) << "Cannot convert type " << t << " to NPU type";
}

void CodeGenTileLangAscendPto::PrintStorageScope(
    const std::string &scope,
    std::ostream &os) { // NOLINT(*)
}

void CodeGenTileLangAscendPto::VisitExpr_(const FloorDivNode *op,
                                          std::ostream &os) {
  os << "(";
  PrintExpr(op->a, os);
  os << " / ";
  PrintExpr(op->b, os);
  os << ")";
}

void CodeGenTileLangAscendPto::VisitExpr_(const FloorModNode *op,
                                          std::ostream &os) {
  os << "(";
  PrintExpr(op->a, os);
  os << " % ";
  PrintExpr(op->b, os);
  os << ")";
}

void CodeGenTileLangAscendPto::VisitExpr_(const BufferLoadNode *op,
                                          std::ostream &os) {
  auto var_name = var_idmap_[op->buffer->data.get()];
  std::string scope = op->buffer.scope();
  if (scope == "" || scope == "global") {
    os << "*(" << var_name << "_handle + " << PrintExpr(op->indices.back())
       << ")";
  } else if (scope == "local.var") {
    os << var_name;
  } else {
    os << var_name << ".GetValue(" << PrintExpr(op->indices.back()) << ")";
  }
}

void CodeGenTileLangAscendPto::VisitStmt_(const BufferStoreNode *op) {
  auto var_name = var_idmap_[op->buffer->data.get()];
  std::string scope = op->buffer.scope();
  if (scope == "" || scope == "global") {
    std::string index = PrintExpr(op->indices.back());
    std::string value = PrintExpr(op->value);
    this->PrintIndent();
    this->stream << "*(" << var_name << "_handle + " << index << ") = " << value
                 << ";\n";
  } else if (scope == "local.var") {
    std::string value = PrintExpr(op->value);
    this->PrintIndent();
    this->stream << var_name << " = " << value << ";\n";
  } else {
    std::string index = PrintExpr(op->indices.back());
    std::string value = PrintExpr(op->value);
    this->PrintIndent();
    this->stream << var_name << ".SetValue(" << index << ", " << value
                 << ");\n";
  }
}

std::map<std::string, std::string>
extractTemplateParams(const std::string &input) {
  std::map<std::string, std::string> result;
  size_t start = input.find('<');
  size_t end = input.rfind('>');

  if (start == std::string::npos || end == std::string::npos || start >= end) {
    return result;
  }
  std::string inner = input.substr(start + 1, end - start - 1);
  std::vector<std::string> params;
  std::stringstream ss(inner);
  std::string param;
  while (std::getline(ss, param, ',')) {
    param.erase(0, param.find_first_not_of(" \t"));
    param.erase(param.find_last_not_of(" \t") + 1);
    params.push_back(param);
  }
  std::vector<std::string> paramNames = {
      "data_type_input", "data_type_output", "M",      "N", "K",
      "transpose_A",     "transpose_B",      "kL0Size"};
  for (size_t i = 0; i < params.size() && i < paramNames.size(); ++i) {
    result[paramNames[i]] = params[i];
  }
  for (size_t i = paramNames.size(); i < params.size(); ++i) {
    result["extra_param_" + std::to_string(i - paramNames.size() + 1)] =
        params[i];
  }
  return result;
}

void CodeGenTileLangAscendPto::VisitExpr_(const CallNode *op,
                                          std::ostream &os) {
  // --- top-level builtins ---
  if (op->op.same_as(builtin::call_extern())) {
    CallExternCodegen(op);
  } else if (op->op.same_as(tl::loop_break())) {
    this->PrintIndent();
    this->stream << "break;\n";
  } else if (op->op.same_as(tl::ascend_gemm_v0())) {
    GemmV0Codegen(op);
  } else if (op->op.same_as(tl::ascend_free_pipe())) {
    FreePipeCodegen(op);
  } else if (op->op.same_as(tl::ascend_fill())) {
    FillCodegen(op);

    // --- unary vector ops ---
  } else if (op->op.same_as(tl::ascend_exp())) {
    UnaryVecOpCodegen(op, "TEXP");
  } else if (op->op.same_as(tl::ascend_ln())) {
    UnaryVecOpCodegen(op, "TLOG");
  } else if (op->op.same_as(tl::ascend_abs())) {
    UnaryVecOpCodegen(op, "TABS");
  } else if (op->op.same_as(tl::ascend_reciprocal())) {
    UnaryVecOpCodegen(op, "TRECIP");
  } else if (op->op.same_as(tl::ascend_sqrt())) {
    UnaryVecOpCodegen(op, "TSQRT");
  } else if (op->op.same_as(tl::ascend_rsqrt())) {
    UnaryVecOpCodegen(op, "TRSQRT");
  } else if (op->op.same_as(tl::ascend_relu())) {
    UnaryVecOpCodegen(op, "TRELU");
  } else if (op->op.same_as(tl::ascend_bitwise_not())) {
    UnaryVecOpCodegen(op, "TNOT");

    // --- scalar-arg ops ---
  } else if (op->op.same_as(tl::ascend_leaky_relu())) {
    ScalarOpCodegen(op, "TLRELU");
  } else if (op->op.same_as(tl::ascend_axpy())) {
    AxpyCodegen(op);
  } else if (op->op.same_as(tl::ascend_reduce())) {
    ReduceOpCodegen(op);

    // --- binary vector ops ---
  } else if (op->op.same_as(tl::ascend_add())) {
    BinaryVecOpCodegen(op, "TADD");
  } else if (op->op.same_as(tl::ascend_sub())) {
    BinaryVecOpCodegen(op, "TSUB");
  } else if (op->op.same_as(tl::ascend_mul())) {
    BinaryVecOpCodegen(op, "TMUL");
  } else if (op->op.same_as(tl::ascend_div())) {
    BinaryVecOpCodegen(op, "TDIV");
  } else if (op->op.same_as(tl::ascend_max())) {
    BinaryVecOpCodegen(op, "TMAX");
  } else if (op->op.same_as(tl::ascend_min())) {
    BinaryVecOpCodegen(op, "TMIN");
  } else if (op->op.same_as(tl::ascend_bitwise_and())) {
    BinaryVecOpCodegen(op, "tand");
  } else if (op->op.same_as(tl::ascend_bitwise_or())) {
    BinaryVecOpCodegen(op, "tor");

    // --- binary vector-scalar ops ---
  } else if (op->op.same_as(tl::ascend_adds())) {
    BinaryVecOpsCodegen(op, "TADDS");
  } else if (op->op.same_as(tl::ascend_subs())) {
    BinaryVecOpsCodegen(op, "TSUBS");
  } else if (op->op.same_as(tl::ascend_muls())) {
    BinaryVecOpsCodegen(op, "TMULS");
  } else if (op->op.same_as(tl::ascend_divs())) {
    BinaryVecOpsCodegen(op, "TDIVS");
  } else if (op->op.same_as(tl::ascend_maxs())) {
    BinaryVecOpsCodegen(op, "TMAXS");
  } else if (op->op.same_as(tl::ascend_mins())) {
    BinaryVecOpsCodegen(op, "TMINS");

    // --- tail-aware vector ops (AscendTailMaskPropagation) ---
  } else if (op->op.same_as(tl::ascend_tail_unary())) {
    TailUnaryOpCodegen(op);
  } else if (op->op.same_as(tl::ascend_tail_binary())) {
    TailBinaryOpCodegen(op);
  } else if (op->op.same_as(tl::ascend_tail_scalar())) {
    TailScalarOpCodegen(op);
  } else if (op->op.same_as(tl::ascend_tail_reduce())) {
    TailReduceOpCodegen(op);
  } else if (op->op.same_as(tl::ascend_tail_compare())) {
    TailCompareOpCodegen(op, false);
  } else if (op->op.same_as(tl::ascend_tail_compare_scalar())) {
    TailCompareOpCodegen(op, true);
  } else if (op->op.same_as(tl::ascend_tail_select())) {
    TailSelectOpCodegen(op);
  } else if (op->op.same_as(tl::ascend_tail_broadcast())) {
    TailBroadcastOpCodegen(op);

    // --- sync / barrier ---
  } else if (op->op.same_as(tl::ascend_sync_all())) {
    SyncAllCodegen(op);
  } else if (op->op.same_as(tl::ascend_pipe_barrier())) {
    PipeBarrierCodegen(op);
  } else if (op->op.same_as(tl::ascend_set_flag())) {
    SetAndWaitFlagCodegen(op, "set_flag");
  } else if (op->op.same_as(tl::ascend_wait_flag())) {
    SetAndWaitFlagCodegen(op, "wait_flag");
  } else if (op->op.same_as(tl::ascend_set_cross_flag())) {
    SetCrossFlagCodegen(op);
  } else if (op->op.same_as(tl::ascend_wait_cross_flag())) {
    WaitCrossFlagCodegen(op);
  } else if (op->op.same_as(tl::ascend_auto_set_flag())) {
    AutoFlagOpCodegen(op, "set_flag");
  } else if (op->op.same_as(tl::ascend_auto_wait_flag())) {
    AutoFlagOpCodegen(op, "wait_flag");
  } else if (op->op.same_as(tl::ascend_auto_set_cross_flag())) {
    AutoSetCrossFlagCodegen(op);
  } else if (op->op.same_as(tl::ascend_auto_wait_cross_flag())) {
    WaitCrossFlagCodegen(op);
  } else if (op->op.same_as(tl::ascend_auto_barrier())) {
    AutoBarrierCodegen(op);

    // --- clamp ---
  } else if (op->op.same_as(tl::ascend_clamp_max())) {
    BinaryVecClampMaxMinOpsCodegen(op, "TMINS");
  } else if (op->op.same_as(tl::ascend_clamp_min())) {
    BinaryVecClampMaxMinOpsCodegen(op, "TMAXS");
  } else if (op->op.same_as(tl::ascend_clamp())) {
    BinaryVecClampOpsCodegen(op, "TCLAMP");

    // --- activation ---
  } else if (op->op.same_as(tl::ascend_sigmoid())) {
    SigmoidCodegen(op, "TSIGMOID");
  } else if (op->op.same_as(tl::ascend_silu())) {
    SiluCodegen(op);
  } else if (op->op.same_as(tl::ascend_mul_add_dst())) {
    MulAddDstCodegen(op);

    // --- gather / select ---
  } else if (op->op.same_as(tl::ascend_gather_mask())) {
    GatherMaskCodegen(op, "TGATHER");
  } else if (op->op.same_as(tl::ascend_gatherb())) {
    GatherbCodegen(op, "TGATHERB");
  } else if (op->op.same_as(tl::ascend_gather())) {
    GatherCodegen(op, "TGATHER");

    // --- cast ---
  } else if (op->op.same_as(tl::ascend_round())) {
    RoundCodegen(op);
  } else if (op->op.same_as(tl::ascend_cast())) {
    static const std::unordered_map<std::string, std::string> kCastRoundModes =
        {
            {"CAST_NONE", "RoundMode::CAST_NONE"},
            {"CAST_RINT", "RoundMode::CAST_RINT"},
            {"CAST_FLOOR", "RoundMode::CAST_FLOOR"},
            {"CAST_CEIL", "RoundMode::CAST_CEIL"},
            {"CAST_ROUND", "RoundMode::CAST_ROUND"},
            {"CAST_TRUNC", "RoundMode::CAST_TRUNC"},
            {"CAST_ODD", "RoundMode::CAST_ODD"},
        };
    std::string cast_type = op->args[2].as<StringImmNode>()->value;
    CastCodegen(op, kCastRoundModes.at(cast_type));
  } else if (op->op.same_as(tl::ascend_reinterpretcast())) {
    ReinterpretCastCodegen(op);

    // --- index / create ---
  } else if (op->op.same_as(tl::ascend_createvecindex())) {
    CreateVecIndexCodegen(op, "TCI");
  } else if (op->op.same_as(tl::ascend_arith_progression())) {
    ArithProgressionCodegen(op, "TCI");

    // --- pow ---
  } else if (op->op.same_as(tl::ascend_pow())) {
    PowCodegen(op);

    // --- sort / top-k ---
  } else if (op->op.same_as(tl::ascend_sort32())) {
    Sort32Codegen(op, "TSORT32");
  } else if (op->op.same_as(tl::ascend_sort())) {
    SortCodegen(op);
  } else if (op->op.same_as(tl::ascend_topk())) {
    TopKCodegen(op);
  } else if (op->op.same_as(tl::ascend_merge_sort())) {
    MergeSortCodegen(op, "TMRGSORT");

    // --- transpose / compare / shift ---
  } else if (op->op.same_as(tl::ascend_transpose())) {
    TransposeCodegen(op, "TTRANS");
  } else if (op->op.same_as(tl::ascend_bitwise_xor())) {
    XorCodegen(op, "TXOR");
  } else if (op->op.same_as(tl::ascend_compare())) {
    CompareCodegen(op, "TCMP");
  } else if (op->op.same_as(tl::ascend_compare_scalar())) {
    CompareScalarCodegen(op, "TCMPS");
  } else if (op->op.same_as(tl::ascend_bitwise_lshifts())) {
    TshCodegen(op, "TSHLS");
  } else if (op->op.same_as(tl::ascend_bitwise_lshift())) {
    BinaryVecOpCodegen(op, "TSHL");
  } else if (op->op.same_as(tl::ascend_bitwise_rshift())) {
    TshCodegen(op, "TSHRS");
  } else if (op->op.same_as(tl::ascend_arith_progression())) {
    ArithProgressionCodegen(op, "TCI");
  } else if (op->op.same_as(tl::ascend_row_expand_mul())) {
    RowExpandMulCodegen(op);
  } else if (op->op.same_as(tl::ascend_row_expand_mul_experiment())) {
    RowExpandMulExperimentCodegen(op);
  } else if (op->op.same_as(tl::ascend_row_expand_sub_experiment())) {
    RowExpandSubExperimentCodegen(op);
  } else if (op->op.same_as(tl::ascend_row_expand_div_experiment())) {
    RowExpandDivExperimentCodegen(op);
  } else if (op->op.same_as(tl::ascend_brcb_experiment())) {
    BrcbExperimentCodegen(op);

    // --- broadcast / select ---
  } else if (op->op.same_as(tl::ascend_broadcast())) {
    BroadcastOpCodegen(op);
  } else if (op->op.same_as(tl::ascend_select())) {
    SelectCodegen(op);

    // --- debug / print ---
  } else if (op->op.same_as(tl::ascend_dump_tensor())) {
    DumpTensorCodegen(op, "TPRINT");
  } else if (op->op.same_as(tl::ascend_src_code())) {
    SrcCodeCodegen(op);
  } else if (op->op.same_as(tl::ascend_printf())) {
    PrintfOpCodegen(op, "cce::printf");

    // --- dequant / mma ---
  } else if (op->op.same_as(tl::ascend_set_deq_scale())) {
    SetDeqScaleCodegen(op);
  } else if (op->op.same_as(tl::ascend_mma())) {
    MmaCodegen(op);
  } else if (op->op.same_as(tl::ascend_use_swizzle())) {
    os << PrintExpr(op->args[1]);
  } else if (op->op.same_as(tl::ascend_copy_cv_experiment())) {
    CopyCVExperimentCodegen(op);
  } else if (op->op.same_as(tl::ascend_copy_vc_experiment())) {
    CopyVCExperimentCodegen(op);
  } else if (op->op.same_as(builtin::if_then_else())) {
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
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

std::string CodeGenTileLangAscendPto::PrintBufferOffset(const CallNode *op) {
  auto _var = op->args[1].as<VarNode>();
  std::string _var_name = var_idmap_[_var];
  return _var_name;
}

std::string
CodeGenTileLangAscendPto::PrintScalarBufferRead(const CallNode *access_ptr,
                                                const PrimExpr &dense_offset) {
  // A scalar operand resolved from a buffer arrives as (access_ptr, dense
  // logical offset). The physical element position depends on the FINAL
  // storage scope, which is only known here, after AscendInferBufferScope and
  // Flatten2DBuffer: global memory keeps the dense layout, while shared.ub
  // rows are padded to a 32-byte boundary (kLogicBufferShapes records
  // {M, N_aligned, valid_M, valid_N}). Upgrade the dense offset against that
  // layout so the scalar read addresses the same element the DMA copy wrote,
  // and emit a domain-appropriate read expression.
  Var buffer_var = Downcast<Var>(access_ptr->args[1]);
  std::string var_name = var_idmap_[buffer_var.get()];
  std::string scope = GetPtrStorageScope(buffer_var);
  if (scope == "global") {
    // GM tensors are declared as "<name>_handle" (see AddFunction); global
    // memory is dense, so index the raw pointer directly.
    return "*(" + var_name + "_handle + " + PrintExpr(dense_offset) + ")";
  }
  PrimExpr physical = dense_offset;
  if (scope == "shared.ub" && buffer_shapess_.count(buffer_var)) {
    Array<PrimExpr> shape = buffer_shapess_.at(buffer_var);
    if (shape.size() == 4) {
      const auto *valid_n = shape[3].as<IntImmNode>();
      const auto *aligned_n = shape[1].as<IntImmNode>();
      if (valid_n != nullptr && aligned_n != nullptr &&
          aligned_n->value != valid_n->value) {
        if (const auto *dense = dense_offset.as<IntImmNode>()) {
          int64_t row = dense->value / valid_n->value;
          physical = Integer(static_cast<int64_t>(
              dense->value + row * (aligned_n->value - valid_n->value)));
        } else {
          physical = dense_offset +
                     truncdiv(dense_offset, shape[3]) * (shape[1] - shape[3]);
        }
      }
    }
  }
  return var_name + ".GetValue(" + PrintExpr(physical) + ")";
}

// merge shape's lower dimensions based on srcN
Array<PrimExpr> MergeShapeBySrcN(const Array<PrimExpr> &shape,
                                 const PrimExpr &srcN,
                                 tvm::arith::Analyzer *analyzer) {
  Array<PrimExpr> merged_shape;
  int count = 0;
  const auto *srcN_imm = analyzer->Simplify(srcN).as<IntImmNode>();
  if (srcN_imm && !shape.empty()) {
    int64_t srcN_val = srcN_imm->value;
    int64_t tmp_val = srcN_val;
    // Divide from the lowest dimension, calculate how many dimensions srcN
    // covers
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      const auto *dim_imm = analyzer->Simplify(shape[i]).as<IntImmNode>();
      if (dim_imm && tmp_val > 1) {
        count++;
        tmp_val /= dim_imm->value;
        if (tmp_val == 1) {
          break; // Perfectly divided, stop merging
        }
      } else {
        break; // Encountered dynamic dimension or cannot divide evenly, stop
               // merging
      }
    }
    // If successfully merged more than 1 dimension and perfectly divided
    // (tmp_val == 1)
    if (count > 1 && tmp_val == 1) {
      for (size_t i = 0; i < shape.size() - count; ++i) {
        merged_shape.push_back(shape[i]);
      }
      // Use the merged continuous dimension as the new lowest dimension
      merged_shape.push_back(srcN);
    } else {
      // Cannot merge or no need to merge, keep original state
      merged_shape = shape;
    }
  } else {
    // srcN is dynamic expression or shape is empty, keep original state
    merged_shape = shape;
  }
  return merged_shape;
}

Array<PrimExpr> ComputeStrides(const Array<PrimExpr> &shape, PrimExpr srcN) {
  tvm::arith::Analyzer analyzer;

  Array<PrimExpr> merged_shape = MergeShapeBySrcN(shape, srcN, &analyzer);

  int ndim = static_cast<int>(merged_shape.size());
  int out_dims = std::max(kMaxDimsForStride, ndim + 1);
  std::vector<PrimExpr> strides_vec(out_dims, Integer(1));

  PrimExpr current_stride = Integer(1);
  int stride_idx = out_dims - 1;

  // Calculate stride from the last dimension, write to strides_vec end
  for (int i = ndim - 1; i >= 0; --i, stride_idx--) {
    strides_vec[stride_idx] = current_stride;
    current_stride = analyzer.Simplify(current_stride * merged_shape[i]);
  }
  strides_vec[stride_idx] = current_stride;

  // Convert to TVM Array and return
  Array<PrimExpr> strides;
  for (const auto &s : strides_vec) {
    strides.push_back(s);
  }
  return strides;
}

std::tuple<bool, std::string, std::string>
FormatStrides(CodeGenTileLangAscendPto *codegen, const Array<PrimExpr> &shape,
              const Array<PrimExpr> &strides) {
  bool is_dynamic = false;
  std::stringstream stride_ss;
  std::stringstream ctor_args_ss;
  bool first_ctor_arg = true;

  // =====================================================================
  // Generate stride template and constructor arguments from stride values
  // For each stride position: if dynamic (-1), also output as ctor argument
  // =====================================================================
  size_t total_strides = strides.size();
  size_t start_idx =
      total_strides > kMaxDimsForStride ? total_strides - kMaxDimsForStride : 0;

  for (size_t i = start_idx; i < total_strides; ++i) {
    if (const auto *int_imm = strides[i].as<IntImmNode>()) {
      stride_ss << int_imm->value;
    } else {
      stride_ss << "-1"; // Has PrimExpr variable, set to -1
      is_dynamic = true;
      // Output the stride expression as constructor argument
      if (!first_ctor_arg) {
        ctor_args_ss << ", ";
      }
      ctor_args_ss << codegen->PrintExpr(strides[i]);
      first_ctor_arg = false;
    }
    if (i + 1 < total_strides) {
      stride_ss << ", ";
    }
  }

  return {is_dynamic, stride_ss.str(), ctor_args_ss.str()};
}

std::string CodeGenTileLangAscendPto::GetPadEnum(const PrimExpr value) {
  if (!value.defined()) {
    return "pto::PadValue::Null";
  }
  if (const auto *int_value = value.as<IntImmNode>()) {
    if (int_value->value == 0) {
      return "pto::PadValue::Zero";
    }
  }
  if (const auto *float_value = value.as<FloatImmNode>()) {
    if (float_value->value == 0.0) {
      return "pto::PadValue::Zero";
    }
  }

  std::string value_str = PrintExpr(value);

  std::string pad_value_enum = "pto::PadValue::Null";
  if (value_str.find("-CUDART_INF") != std::string::npos ||
      value_str.find("-inf") != std::string::npos ||
      value_str.find("-INFINITY") != std::string::npos ||
      value_str == "-std::numeric_limits<float>::infinity()") {
    pad_value_enum = "pto::PadValue::Min";
  } else if (value_str.find("CUDART_INF") != std::string::npos ||
             value_str.find("+inf") != std::string::npos ||
             value_str.find("INFINITY") != std::string::npos ||
             value_str == "std::numeric_limits<float>::infinity()") {
    pad_value_enum = "pto::PadValue::Max";
  } else if (value_str == "0" || value_str == "0.0" || value_str == "0.0f") {
    pad_value_enum = "pto::PadValue::Zero";
  }

  return pad_value_enum;
}

void CodeGenTileLangAscendPto::GMCopyCall(const CallNode *call,
                                          std::string op_name) {
  static const std::unordered_map<std::string, bool> kIsGmToLocalOp = {
      {"copy_gm_to_ub", true},         {"copy_ub_to_gm", false},
      {"copy_gm_to_l1", true},         {"copy_l0c_to_gm", false},
      {"atomic_add_l0c_to_gm", false}, {"atomic_add_ub_to_gm", false}};

  ICHECK(kIsGmToLocalOp.count(op_name))
      << "Unsupported GM copy op: " << op_name;
  bool is_load = kIsGmToLocalOp.at(op_name);

  BufferInfo src_info = GetBufferInfo(call->args[1]);
  BufferInfo dst_info = GetBufferInfo(call->args[2]);

  const auto &gm_info = is_load ? src_info : dst_info;
  const auto &local_info = is_load ? dst_info : src_info;

  ShapeInfo slice_info = GetSliceInfo(local_info.access_ptr);
  // Use buffer's full shape for GM tensor bounds (>= valid dims)
  int32_t shape4 =
      slice_info.is_slice ? slice_info.slice_valid_row : slice_info.row;
  int32_t shape5 =
      slice_info.is_slice ? slice_info.slice_valid_col : slice_info.col;
  std::string shape_tmpl =
      "1, 1, 1, " + std::to_string(shape4) + ", " + std::to_string(shape5);

  auto strides = ComputeStrides(gm_info.shape, call->args[3]);
  auto [is_dynamic, stride_tmpl, stride_param] =
      FormatStrides(this, gm_info.shape, strides);

  // Always use dynamic version for unified codegen
  (void)is_dynamic; // stride dynamic-ness no longer affects dispatch
  op_name += "_dynamic";
  // Pre-evaluate all potentially dynamic arguments before emitting the
  // function call. Expressions derived from T.if_then_else or other
  // dynamic values may contain LetStmt bindings that would otherwise be
  // emitted inline inside the argument list, producing malformed C++.
  auto gm_offset_string = PrintExpr(gm_info.offset);
  std::string local_addr_str =
      PrintExpr(buffer_address_map_.at(local_info.var));
  // The local (UB) side must use the same logical-to-physical row-pitch
  // translation as the compute ops (GetSliceInfo): a sliced GM/UB copy into
  // or out of a padded row must address the physical row, or it disagrees
  // with a fill / round / cast addressing the same logical slice.
  std::string local_offset_str = slice_info.offset;
  std::string valid_rows_str = PrintExpr(call->args[4]);
  std::string valid_cols_str = PrintExpr(call->args[5]);
  this->PrintIndent();
  stream << kAscendPtoScope << op_name << "<" << getType(gm_info.dtype) << ", "
         << getType(local_info.dtype) << ", " << shape_tmpl << ", "
         << stride_tmpl << ", ";
  // Use buffer's full shape (row/col) for UB tile to ensure correct
  // physical stride. The valid dims (call->args[4/5]) control how much
  // data is actually transferred. Fixes column-slice DMA stride mismatch.
  // For sliced accesses, disable padding: TFILLPAD_INPLACE would write
  // zeros to the full tile's non-valid region (cols beyond the slice),
  // corrupting adjacent column data or crossing buffer boundaries.
  if (op_name.rfind("copy_gm_to_ub", 0) == 0) {
    // Use buffer's full shape (row/col) for UB tile physical dimensions
    // to ensure correct physical row stride for column slices.
    stream << slice_info.row << "," << slice_info.col << ",";

    // For sliced accesses, disable padding. TFILLPAD_INPLACE would write
    // zeros to the full tile's non-valid region, corrupting adjacent column
    // data or crossing buffer boundaries.
    if (slice_info.is_slice) {
      stream << "pto::PadValue::Null";
    } else {
      stream << GetPadEnum(call->args.size() > 6 ? call->args[6] : PrimExpr());
    }
  } else if (op_name.rfind("copy_ub_to_gm", 0) == 0 ||
             op_name.find("atomic_add_ub_to_gm") != std::string::npos) {
    // Use buffer's full shape for UB tile physical dimensions
    stream << slice_info.row << ", " << slice_info.col;
  } else {
    // copy_l0c_to_gm / copy_gm_to_l1 / atomic_add_l0c_to_gm use valid size
    stream << slice_info.slice_valid_row << ", " << slice_info.slice_valid_col;
    // Add enable_relu template parameter for copy_l0c_to_gm and
    // atomic_add_l0c_to_gm
    if (op_name.find("copy_l0c_to_gm") != std::string::npos ||
        op_name.find("atomic_add_l0c_to_gm") != std::string::npos) {
      // args[8] contains the enable_relu boolean value (added in
      // src/op/ascend.cc:438)
      bool en_relu_value = false;
      if (call->args.size() > 8) {
        auto *en_relu_imm = call->args[8].as<IntImmNode>();
        if (en_relu_imm) {
          en_relu_value = (en_relu_imm->value != 0);
        }
      }
      stream << ", " << (en_relu_value ? "true" : "false");
    }
  }
  stream << ">(";

  // gm addr
  stream << copy_base_addr_map_.at(gm_info.id) << " + " << gm_offset_string;

  stream << ", pto::Shape<" << shape_tmpl << ">()"
         << ", pto::Stride<" << stride_tmpl << ">(" << stride_param << ")";

  stream << ", " << local_addr_str << ", " << local_offset_str << ", "
         << valid_rows_str << ", " << valid_cols_str << ");\n";
}

void CodeGenTileLangAscendPto::CopyUBToUBNzCodegen(const CallNode *call) {
  std::string func_call = Downcast<StringImm>(call->args[0])->value;
  size_t pos = func_call.find("tl::ascend::");
  if (pos != std::string::npos) {
    func_call.replace(pos, 12, kAscendPtoScope);
  }

  BufferInfo src_info = GetBufferInfo(call->args[1]);
  BufferInfo dst_info = GetBufferInfo(call->args[2]);

  ShapeInfo src_shape_info = GetSliceInfo(src_info.access_ptr);
  ShapeInfo dst_shape_info = GetSliceInfo(dst_info.access_ptr);

  std::string src_name = src_info.id;
  std::string dst_name = dst_info.id;
  if (src_shape_info.is_slice) {
    src_name = GetTempVarName(src_shape_info.ub_name);
    CreateUbVariableND(src_name, src_shape_info);
  }
  if (dst_shape_info.is_slice) {
    dst_name = GetTempVarName(dst_shape_info.ub_name);
    CreateUbVariableND(dst_name, dst_shape_info);
  }

  this->PrintIndent();
  this->stream << func_call << "(" << src_name << ", " << dst_name << ");\n";
}

void CodeGenTileLangAscendPto::CopyUBToUBCodegen(const CallNode *call) {
  BufferInfo src_info = GetBufferInfo(call->args[1]);
  BufferInfo dst_info = GetBufferInfo(call->args[2]);

  bool is_cast = src_info.dtype != dst_info.dtype;
  std::string api_name = is_cast ? "TCVT" : "TMOV";

  if (call->args.size() > 6) {
    auto src_tile_rows = Downcast<IntImm>(call->args[3])->value;
    auto src_tile_cols = Downcast<IntImm>(call->args[4])->value;
    auto src_buf_cols = Downcast<IntImm>(call->args[5])->value;
    auto dst_tile_rows = Downcast<IntImm>(call->args[6])->value;
    auto dst_tile_cols = Downcast<IntImm>(call->args[7])->value;
    auto dst_buf_cols = Downcast<IntImm>(call->args[8])->value;

    bool src_strided = (src_tile_cols != src_buf_cols);
    bool dst_strided = (dst_tile_cols != dst_buf_cols);

    ShapeInfo src_shape_info = GetSliceInfo(src_info.access_ptr);
    ShapeInfo dst_shape_info = GetSliceInfo(dst_info.access_ptr);

    if (!src_strided && !dst_strided) {
      // Use the GetSliceInfo results (derived from buffer_shapess_, which
      // reflects the swapped/aligned physical layout) directly instead of
      // overriding slice fields with the tile parameters from call->args.

      std::string src_name = ResolveUbSliceName(src_shape_info);
      std::string dst_name = ResolveUbSliceName(dst_shape_info);

      this->PrintIndent();
      this->stream << api_name << "(" << dst_name << ", " << src_name;
      if (is_cast) {
        this->stream << ", pto::RoundMode::CAST_NONE";
      }
      this->stream << ");\n";
    } else {
      auto src_type = getType(src_info.dtype);
      auto dst_type = getType(dst_info.dtype);
      int32_t tile_cols = src_tile_cols;
      int32_t tile_rows = src_tile_rows;
      int32_t src_aligned_cols = GetValidShape(tile_cols, src_type);
      int32_t dst_aligned_cols = GetValidShape(tile_cols, dst_type);

      // The strided walker advances every row by src_buf_cols / dst_buf_cols
      // elements; those and the start offsets must be the physical padded
      // pitch, or a strided copy from/to a padded row disagrees with the
      // compute ops (fill/round/cast) that address the physical row.
      std::string src_offset_str = src_shape_info.offset;
      std::string dst_offset_str = dst_shape_info.offset;
      int32_t src_phys_cols = src_shape_info.col;
      int32_t dst_phys_cols = dst_shape_info.col;
      auto src_addr = buffer_address_map_.at(src_info.var);
      auto dst_addr = buffer_address_map_.at(dst_info.var);

      this->PrintIndent();
      this->stream << kAscendPtoScope << "copy_ub_to_ub_strided<" << src_type
                   << ", " << dst_type << ", " << tile_rows << ", " << tile_cols
                   << ", " << src_aligned_cols << ", " << dst_aligned_cols
                   << ">(" << PrintExpr(src_addr) << ", " << PrintExpr(dst_addr)
                   << ", " << src_phys_cols << ", " << dst_phys_cols << ", "
                   << src_offset_str << ", " << dst_offset_str << ");\n";
    }
  } else {
    ShapeInfo src_shape_info = GetSliceInfo(src_info.access_ptr);
    ShapeInfo dst_shape_info = GetSliceInfo(dst_info.access_ptr);

    std::string src_name = ResolveUbSliceName(src_shape_info);
    std::string dst_name = ResolveUbSliceName(dst_shape_info);

    this->PrintIndent();
    this->stream << api_name << "(" << dst_name << ", " << src_name;
    if (is_cast) {
      this->stream << ", pto::RoundMode::CAST_NONE";
    }
    this->stream << ");\n";
  }
}

// Returns the largest divisor of src_row that is >= min_row and < src_row.
// Falls back to min_row if no suitable divisor is found.
static int32_t FindBestTileRowB(int32_t src_row, int32_t min_row) {
  int32_t best = min_row;
  for (int32_t d = 2; d * d <= src_row; ++d) {
    if (src_row % d == 0) {
      int32_t cand1 = src_row / d;
      int32_t cand2 = d;
      if (cand1 < src_row && cand1 >= min_row && cand1 > best)
        best = cand1;
      if (cand2 < src_row && cand2 >= min_row && cand2 > best)
        best = cand2;
    }
  }
  return best;
}

void CodeGenTileLangAscendPto::CopyL1ToL0Codegen(const CallNode *call,
                                                 bool is_a) {
  BufferInfo src_info = GetBufferInfo(call->args[1]);
  BufferInfo dst_info = GetBufferInfo(call->args[2]);

  std::string api_name = is_a ? "copy_l1_to_l0a" : "copy_l1_to_l0b";
  std::string tile_name = is_a ? "TileMatL0A" : "TileMatL0B";

  ShapeInfo src_shape_info = GetSliceInfo(src_info.access_ptr);
  ShapeInfo dst_shape_info = GetSliceInfo(dst_info.access_ptr);

  std::string op_name = Downcast<StringImm>(call->args[0])->value;
  bool transpose = (op_name.find(", true>") != std::string::npos);

  int32_t tile_col = src_shape_info.col;
  // For sliced L1 buffers (e.g. a 3D buffer sliced into chunks), use the
  // valid row count of the current slice instead of the physical row count
  // declared by the buffer. Otherwise FindBestTileRowB may return a tile_row
  // larger than the L0B/L0A capacity, causing an out-of-bounds copy.
  int32_t src_row = src_shape_info.is_slice ? src_shape_info.slice_valid_row
                                            : src_shape_info.row;
  int32_t tile_row = is_a ? dst_shape_info.slice_row
                          : FindBestTileRowB(src_row, dst_shape_info.slice_row);

  int32_t tile_size = tile_row * tile_col;

  // zN layout: compute logical (row, col) from flat offset
  PrimExpr inner_offset = floormod(src_info.offset, tile_size);
  PrimExpr logical_K = is_a ? floordiv(inner_offset, tile_row)
                            : floordiv(inner_offset, kEleNumPerC0);
  PrimExpr index_row = is_a ? 0 : logical_K;
  PrimExpr index_col = is_a ? logical_K : 0;

  PrimExpr outer_tile_idx = floordiv(src_info.offset, tile_size);

  auto src_name = src_shape_info.ub_name;
  auto dst_name = dst_shape_info.ub_name;

  if (src_shape_info.is_slice) {
    std::string src_temp_name = GetTempVarName(src_shape_info.ub_name);
    this->PrintIndent();
    this->stream << kAscendPtoScope << "TileMatL1<" << src_shape_info.type
                 << ", " << tile_row << ", " << tile_col << ", " << tile_row
                 << ", " << tile_col << "> " << src_temp_name << ";\n";
    PrimExpr tile_base_offset = outer_tile_idx * tile_size;
    this->PrintIndent();
    this->stream << "TASSIGN(" << src_temp_name << ", "
                 << src_shape_info.first_addr << " + "
                 << PrintExpr(tile_base_offset) << " * "
                 << GetTypeLen(src_shape_info.type) << ");\n";
    src_name = src_temp_name;
  }

  if (transpose) {
    std::string src_temp_name = GetTempVarName(src_shape_info.ub_name + "_zn");
    this->PrintIndent();
    this->stream << kAscendPtoScope << "TileMatL1ZN<" << dst_shape_info.type
                 << ", " << tile_col << ", " << src_row << ", " << tile_col
                 << ", " << src_row << "> " << src_temp_name << ";\n";
    this->PrintIndent();
    this->stream << "TASSIGN(" << src_temp_name << ", "
                 << src_shape_info.first_addr << " + " << src_shape_info.offset
                 << " * " << GetTypeLen(dst_shape_info.type) << ");\n";
    src_name = src_temp_name;
  }

  dst_name = ResolveCubeSliceName(dst_shape_info, kAscendPtoScope + tile_name);

  this->PrintIndent();
  this->stream << kAscendPtoScope << api_name << "<" << src_shape_info.type
               << ", " << dst_shape_info.slice_row << ", "
               << dst_shape_info.slice_col;
  if (transpose) {
    this->stream << ", " << tile_col << ", " << src_row << ", true";
  } else {
    this->stream << ", " << tile_row << ", " << tile_col;
  }
  this->stream << ">";

  this->stream << "(" << dst_name << ", " << src_name << ", "
               << PrintExpr(index_row) << ", " << PrintExpr(index_col)
               << ");\n";
}

static std::string DirTypeToStr(int dir_type) {
  return (dir_type == 2) ? "V2C" : "C2V";
}

static std::string GetPipeTypeName(const std::string &pipe_id, int dir_type) {
  std::string dir_str = DirTypeToStr(dir_type);
  size_t last_underscore = pipe_id.rfind('_');
  std::string type_name = pipe_id.substr(0, last_underscore + 1) + dir_str;
  type_name[0] = 'P';
  return type_name;
}

static std::string SplitAxisToEnumStr(int split_axis) {
  switch (split_axis) {
  case 0:
    return "TILE_NO_SPLIT";
  case 2:
    return "TILE_LEFT_RIGHT";
  default:
    return "TILE_UP_DOWN";
  }
}

static std::string
WorkspaceHandleExpr(const CodeGenTileLangAscendPto::PipeInfo &info,
                    const std::string &block_id) {
  if (info.workspace_name.empty()) {
    return "nullptr";
  }
  // Byte offset: each core gets its own slice of slot_size * slot_num bytes
  return "(__gm__ void*)((__gm__ uint8_t*)" + info.workspace_name +
         "_handle + " + block_id + " * " + std::to_string(info.slot_size) +
         " * " + std::to_string(info.slot_num) + ")";
}

void CodeGenTileLangAscendPto::CopyPipeCodegen(const CallNode *op,
                                               bool is_producer) {
  std::string op_name = Downcast<StringImm>(op->args[0])->value;
  BufferInfo src_info = GetBufferInfo(op->args[1]);
  BufferInfo dst_info = GetBufferInfo(op->args[2]);

  int flag_id = Downcast<IntImm>(op->args[3])->value;
  ICHECK(pipe_registry_.count(flag_id)) << "Flag not found: " << flag_id;
  const auto &pipe_info = pipe_registry_.at(flag_id);
  std::string pipe_id = pipe_info.pipe_id;

  ShapeInfo src_shape_info = GetSliceInfo(src_info.access_ptr);
  ShapeInfo dst_shape_info = GetSliceInfo(dst_info.access_ptr);

  std::string src_name = src_shape_info.ub_name;
  std::string dst_name = dst_shape_info.ub_name;

  if (src_shape_info.is_slice) {
    src_name = GetTempVarName(src_shape_info.ub_name);
    CreateUbVariableND(src_name, src_shape_info);
  }
  if (dst_shape_info.is_slice) {
    dst_name = GetTempVarName(dst_shape_info.ub_name);
    CreateUbVariableND(dst_name, dst_shape_info);
  }

  int split_axis_val = pipe_info.split_axis;

  std::string func_call = op_name;
  size_t pos = func_call.find("tl::ascend::");
  if (pos != std::string::npos) {
    func_call.replace(pos, 12, kAscendPtoScope);
  }

  this->PrintIndent();
  bool has_tmp = is_producer && pipe_info.has_tmp && op->args.size() > 4 &&
                 op->args[4].as<CallNode>();
  if (has_tmp) {
    BufferInfo tmp_info = GetBufferInfo(op->args[4]);
    ShapeInfo tmp_shape_info = GetSliceInfo(tmp_info.access_ptr);
    std::string tmp_name = tmp_shape_info.ub_name;
    if (tmp_shape_info.is_slice) {
      tmp_name = GetTempVarName(tmp_shape_info.ub_name);
      CreateUbVariableND(tmp_name, tmp_shape_info);
    }
    this->stream << func_call << "<"
                 << "pto::TileSplitAxis::" << SplitAxisToEnumStr(split_axis_val)
                 << ">(" << pipe_id << ", " << src_name << ", " << tmp_name
                 << ");\n";
  } else if (is_producer) {
    this->stream << func_call << "<"
                 << "pto::TileSplitAxis::" << SplitAxisToEnumStr(split_axis_val)
                 << ">(" << pipe_id << ", " << src_name << ");\n";
  } else {
    this->stream << func_call << "<"
                 << "pto::TileSplitAxis::" << SplitAxisToEnumStr(split_axis_val)
                 << ">(" << pipe_id << ", " << dst_name << ");\n";
  }
}

void CodeGenTileLangAscendPto::FreePipeCodegen(const CallNode *op) {
  int flag_id = Downcast<IntImm>(op->args[1])->value;
  ICHECK(pipe_registry_.count(flag_id))
      << "Flag not found in free_pipe: " << flag_id;
  const auto &pipe_info = pipe_registry_.at(flag_id);
  std::string pipe_id = pipe_info.pipe_id;
  int split_axis_val = pipe_info.split_axis;

  this->PrintIndent();
  this->stream << kAscendPtoScope << "free_pipe<"
               << "pto::TileSplitAxis::" << SplitAxisToEnumStr(split_axis_val)
               << ">(" << pipe_id << ");\n";
}

void CodeGenTileLangAscendPto::PreScanPipes(const PrimFunc &f) {
  // Local state for pre-scan (don't modify member state since
  // PrintStmt will re-populate buffer_address_map_ and address_offset_).
  Map<String, PrimExpr> local_address_offset;
  Map<Var, PrimExpr> local_buffer_address_map;

  // Build address_map_name_hint once from the function attribute
  Map<String, PrimExpr> address_map_name_hint;
  for (const auto &[var, address] : address_map_) {
    address_map_name_hint.Set(var->name_hint, address);
  }

  // Populate pipe metadata from PrimFunc attr
  if (auto opt =
          f->GetAttr<Map<IntImm, Map<String, ObjectRef>>>("pipe_infos")) {
    auto pipe_infos = opt.value();
    for (const auto &[flag_id_key, fields] : pipe_infos) {
      int flag_id = flag_id_key->value;
      PipeInfo info;
      info.flag_id = flag_id;
      info.dir_type = Downcast<IntImm>(fields.at("dir_type"))->value;
      info.slot_size = Downcast<IntImm>(fields.at("slot_size"))->value;
      info.slot_num = Downcast<IntImm>(fields.at("slot_num"))->value;
      info.pipe_id = Downcast<String>(fields.at("pipe_id"));
      info.op_name = Downcast<String>(fields.at("op_name"));
      info.dtype_str = Downcast<String>(fields.at("dtype_str"));
      info.src_M_val = Downcast<IntImm>(fields.at("src_M_val"))->value;
      info.src_N_val = Downcast<IntImm>(fields.at("src_N_val"))->value;
      info.dst_M_val = Downcast<IntImm>(fields.at("dst_M_val"))->value;
      info.dst_N_val = Downcast<IntImm>(fields.at("dst_N_val"))->value;
      info.split_axis = Downcast<IntImm>(fields.at("split_axis"))->value;
      info.workspace_name = Downcast<String>(fields.at("workspace_name"));
      info.has_tmp = Downcast<IntImm>(fields.at("has_tmp"))->value != 0;
      info.tmp_M_val = Downcast<IntImm>(fields.at("tmp_M_val"))->value;
      info.tmp_N_val = Downcast<IntImm>(fields.at("tmp_N_val"))->value;

      info.pipe_type_name = GetPipeTypeName(info.pipe_id, info.dir_type);
      info.dir_full = "pto::Direction::DIR_" + DirTypeToStr(info.dir_type);

      pipe_registry_[info.flag_id] = info;
    }
  }

  tir::PreOrderVisit(f->body, [&](const ObjectRef &node) -> bool {
    if (auto *allocate = node.as<AllocateNode>()) {
      std::string scope = GetPtrStorageScope(allocate->buffer_var);

      // Skip local variables
      if (scope == "local.var") {
        return true;
      }

      // Resolve buffer base address (same logic as VisitStmt_ AllocateNode)
      PrimExpr target_address;
      if (address_map_name_hint.count(allocate->buffer_var->name_hint)) {
        target_address =
            address_map_name_hint.at(allocate->buffer_var->name_hint);
      } else {
        PrimExpr current_offset =
            local_address_offset.Get(String(scope)).value_or(Integer(0));
        target_address = current_offset;
        int64_t alloc_bytes =
            allocate->ConstantAllocationSize() * allocate->dtype.bytes();
        local_address_offset.Set(String(scope),
                                 current_offset + Integer(alloc_bytes));
      }
      local_buffer_address_map.Set(allocate->buffer_var, target_address);
      return true;
    } else if (auto *call = node.as<CallNode>()) {
      if (call->op.same_as(builtin::call_extern())) {
        auto *op_name_node = call->args[0].as<StringImmNode>();
        if (op_name_node) {
          std::string name = op_name_node->value;
          if (name.find("copy_pipe_to_l1") != std::string::npos ||
              name.find("copy_pipe_to_ub") != std::string::npos ||
              name.find("copy_pipe_to_ub_V") != std::string::npos) {
            int flag_id = Downcast<IntImm>(call->args[3])->value;

            auto it = pipe_registry_.find(flag_id);
            if (it != pipe_registry_.end() && it->second.c2v_buf.empty()) {
              auto &pinfo = it->second;
              BufferInfo dst_info = GetBufferInfo(call->args[2]);
              std::string dst_base =
                  PrintExpr(local_buffer_address_map.at(dst_info.var));

              if (pinfo.dir_type == 1) {
                pinfo.c2v_buf = dst_base;
                pinfo.v2c_buf = "0";
              } else {
                pinfo.c2v_buf = "0";
                pinfo.v2c_buf = dst_base;
              }
            }
          }
        }
      }
      return true;
    }
    return true;
  });
}

void CodeGenTileLangAscendPto::CopyCVExperimentCodegen(const CallNode *op) {
  BufferInfo src_info = GetBufferInfo(op->args[0]);
  BufferInfo dst_info = GetBufferInfo(op->args[1]);
  int mode = Downcast<IntImm>(op->args[2])->value;
  std::string src_name = PrintBufferOffset(op->args[0].as<CallNode>());
  std::string dst_name = PrintBufferOffset(op->args[1].as<CallNode>());
  this->PrintIndent();
  stream << kAscendPtoScope << "copy_cv_experiment<" << mode << ">(" << dst_name
         << ", " << src_name << ");\n";
}

void CodeGenTileLangAscendPto::CopyVCExperimentCodegen(const CallNode *op) {
  BufferInfo tmp_info = GetBufferInfo(op->args[2]);
  int mode = Downcast<IntImm>(op->args[5])->value;
  std::string src_name = PrintBufferOffset(op->args[0].as<CallNode>());
  std::string dst_name = PrintBufferOffset(op->args[1].as<CallNode>());
  std::string tmp_name = PrintBufferOffset(op->args[2].as<CallNode>());
  std::string index_row = PrintExpr(op->args[3]);
  std::string index_col = PrintExpr(op->args[4]);
  this->PrintIndent();
  stream << kAscendPtoScope << "copy_vc_experiment<" << mode << ">(" << dst_name
         << ", " << src_name << ", " << tmp_name << ", " << index_row << ", "
         << index_col << ");\n";
}

void CodeGenTileLangAscendPto::CallExternCodegen(const CallNode *op) {
  std::string op_name = Downcast<StringImm>(op->args[0])->value;

  if (op_name.find("tl::ascend::copy_gm_to_ub") != std::string::npos) {
    GMCopyCall(op, "copy_gm_to_ub");
  } else if (op_name.find("tl::ascend::copy_ub_to_gm") != std::string::npos) {
    GMCopyCall(op, "copy_ub_to_gm");
  } else if (op_name.rfind("tl::ascend::copy_gm_to_l1_faq<", 0) == 0 ||
             op_name.rfind("tl::ascend::copy_fixpipe_scale_to_l1<", 0) == 0 ||
             op_name.rfind("tl::ascend::copy_l0c_to_gm_per_tensor_fp16<", 0) ==
                 0 ||
             op_name.rfind("tl::ascend::copy_l0c_to_gm_per_channel_fp16<", 0) ==
                 0) {
    LOG(FATAL) << op_name << " requires the AscendC backend";
  } else if (op_name.find("tl::ascend::copy_gm_to_l1") != std::string::npos) {
    GMCopyCall(op, "copy_gm_to_l1");
  } else if (op_name.find("tl::ascend::copy_l0c_to_gm_quant") !=
             std::string::npos) {
    // The quantized epilogue has no pto implementation; the prefix match
    // below would silently drop the scale and emit a plain store.
    LOG(FATAL) << "copy_l0c_to_gm_quant (T.copy scale=) is not supported by "
                  "the pto target; use the ascendc target";
  } else if (op_name.find("tl::ascend::copy_l0c_to_gm") != std::string::npos) {
    GMCopyCall(op, "copy_l0c_to_gm");
  } else if (op_name.find("tl::ascend::copy_ub_to_ub_Nz") !=
             std::string::npos) {
    CopyUBToUBNzCodegen(op);
  } else if (op_name.find("tl::ascend::copy_ub_to_ub") != std::string::npos) {
    CopyUBToUBCodegen(op);
  } else if (op_name.find("tl::ascend::copy_l1_to_l0a") != std::string::npos) {
    CopyL1ToL0Codegen(op, true);
  } else if (op_name.find("tl::ascend::copy_l1_to_l0b") != std::string::npos) {
    CopyL1ToL0Codegen(op, false);
  } else if (op_name.find("tl::ascend::atomic_add_l0c_to_gm") !=
             std::string::npos) {
    GMCopyCall(op, "atomic_add_l0c_to_gm");
  } else if (op_name.find("tl::ascend::atomic_add_ub_to_gm") !=
             std::string::npos) {
    GMCopyCall(op, "atomic_add_ub_to_gm");
  } else if (op_name.find("tl::ascend::copy_ub_to_pipe") != std::string::npos) {
    CopyPipeCodegen(op, true);
  } else if (op_name.find("tl::ascend::copy_pipe_to_l1") != std::string::npos) {
    CopyPipeCodegen(op, false);
  } else if (op_name.find("tl::ascend::copy_l0c_to_pipe") !=
             std::string::npos) {
    CopyPipeCodegen(op, true);
  } else if (op_name.find("tl::ascend::copy_pipe_to_ub_V") !=
             std::string::npos) {
    CopyPipeCodegen(op, false);
  } else if (op_name.find("tl::ascend::copy_pipe_to_ub") != std::string::npos) {
    CopyPipeCodegen(op, false);
  }
}

void CodeGenTileLangAscendPto::GemmV0Codegen(const CallNode *op) {
  std::string template_args = Downcast<StringImm>(op->args[0])->value;

  ShapeInfo a_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo b_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo c_info = GetSliceInfo(op->args[3].as<CallNode>());

  std::map<std::string, std::string> params =
      extractTemplateParams(template_args);
  uint32_t M = std::stoi(params["M"]);
  uint32_t N = std::stoi(params["N"]);
  uint32_t K = std::stoi(params["K"]);
  bool transpose_A = (params["transpose_A"] == "true");
  bool transpose_B = (params["transpose_B"] == "true");
  uint32_t kL0Size = params.count("kL0Size") ? std::stoi(params["kL0Size"])
                                             : kDefaultL0SliceSize;
  uint32_t kL0split = (K + kL0Size - 1) / kL0Size;
  uint32_t kL0Tail = K - (kL0split - 1) * kL0Size;

  auto override_slice = [](ShapeInfo &info, int32_t slice_row,
                           int32_t slice_col) {
    if (info.slice_row != slice_row || info.slice_col != slice_col) {
      info.slice_row = slice_row;
      info.slice_col = slice_col;
      info.slice_valid_row = slice_row;
      info.slice_valid_col = slice_col;
      info.is_slice = true;
    }
  };

  int32_t a_row = transpose_A ? K : M;
  int32_t a_col = transpose_A ? M : K;
  int32_t b_row = transpose_B ? N : K;
  int32_t b_col = transpose_B ? K : N;
  override_slice(a_info, a_row, a_col);
  override_slice(b_info, b_row, b_col);
  override_slice(c_info, M, N);

  std::string a_name =
      ResolveCubeSliceName(a_info, kAscendPtoScope + "TileMatL1");
  std::string b_name =
      ResolveCubeSliceName(b_info, kAscendPtoScope + "TileMatL1");
  std::string c_name = ResolveCubeSliceName(c_info, "pto::TileAcc");

  this->PrintIndent();
  std::string data_type_input = params["data_type_input"];
  this->stream << kAscendPtoScope << "gemm_v0"
               << "<" << params["data_type_input"] << ", "
               << params["data_type_output"] << ", " << GetValid16BytesShape(M)
               << ", " << GetValid16BytesShape(N) << ", "
               << GetValidShape(K, data_type_input) << ", " << M << ", " << N
               << ", " << K << ", " << kL0Tail << ", " << kL0Size << ", "
               << params["transpose_A"] << ", " << params["transpose_B"] << ">"
               << "(";
  this->stream << a_name << ", " << b_name << ", " << c_name << ", "
               << PrintExpr(op->args[4]) << ");\n";
}

void CodeGenTileLangAscendPto::SyncAllCodegen(const CallNode *op) {
  this->PrintIndent();
  if (this->current_resource_scope_ == "CUBE") {
    this->stream << kAscendPtoScope << "sync_all_aic();\n";
  } else if (this->current_resource_scope_ == "VEC") {
    this->stream << kAscendPtoScope << "sync_all_aiv();\n";
  } else {
    this->stream << kAscendPtoScope << "sync_all();\n";
  }
}

void CodeGenTileLangAscendPto::PipeBarrierCodegen(const CallNode *op) {
  std::string pipe = Downcast<StringImm>(op->args[0])->value;
  if (this->platform_ == "A5" && pipe == "V") {
    return;
  }
  this->PrintIndent();
  this->stream << "pipe_barrier(PIPE_" << pipe << ");\n";
}

void CodeGenTileLangAscendPto::SetAndWaitFlagCodegen(
    const CallNode *op, const std::string &op_name) {
  std::string src = Downcast<StringImm>(op->args[0])->value;
  std::string dst = Downcast<StringImm>(op->args[1])->value;
  std::string event_id = PrintExpr(op->args[2]);
  this->PrintIndent();
  this->stream << kAscendPtoScope << op_name << "_pipeline<PIPE_" << src << ", "
               << "PIPE_" << dst << "> (" << event_id << ");\n";
}

void CodeGenTileLangAscendPto::HandleA5Flag(const std::string &op,
                                            const std::string &pipe, int flag) {
  if (this->current_resource_scope_ == "CUBE") {
    this->PrintIndent();
    this->stream << op << "("
                 << "PIPE_" << pipe << ", " << flag << ");\n";
    this->PrintIndent();
    this->stream << op << "("
                 << "PIPE_" << pipe << ", " << flag + kA5CubeFlagOffset
                 << ");\n";
  } else if (this->current_resource_scope_ == "VEC") {
    this->PrintIndent();
    this->stream << op << "("
                 << "PIPE_" << pipe << ", " << flag << ");\n";
  } else {
    LOG(WARNING) << op << " called outside of known scope (CUBE/VEC)!";
  }
}

void CodeGenTileLangAscendPto::SetCrossFlagCodegen(const CallNode *op) {
  std::string pipe = Downcast<StringImm>(op->args[0])->value;
  std::string flag = PrintExpr(op->args[1]);
  std::string mode = PrintExpr(op->args[2]);

  if (this->platform_ == "A5") {
    if (this->current_resource_scope_ == "CUBE") {
      this->PrintIndent();
      this->stream << kAscendPtoScope << "set_intra_block_cube<PIPE_" << pipe
                   << ">(" << flag << ");\n";
    } else if (this->current_resource_scope_ == "VEC") {
      this->PrintIndent();
      this->stream << kAscendPtoScope << "set_intra_block_vec<PIPE_" << pipe
                   << ">(" << flag << ");\n";
    } else {
      LOG(WARNING)
          << "set_cross_flag called outside of known scope (CUBE/VEC)!";
    }
  } else {
    this->PrintIndent();
    this->stream << kAscendPtoScope << "set_cross_flag<PIPE_" << pipe << ">("
                 << flag << ", " << mode << ");\n";
  }
}

void CodeGenTileLangAscendPto::AutoSetCrossFlagCodegen(const CallNode *op) {
  auto pipe = op->args[1].as<StringImmNode>()->value;
  auto flag = op->args[2].as<IntImmNode>()->value;
  if (this->platform_ == "A5") {
    HandleA5Flag("set_intra_block", pipe, flag);
  } else {
    auto mode = op->args[0].as<IntImmNode>()->value;
    int config =
        kFftsBaseConfig | (mode << kFftsModeShift) | (flag << kFftsFlagShift);
    this->PrintIndent();
    this->stream << "ffts_cross_core_sync"
                 << "("
                 << "PIPE_" << pipe << ", " << config << ");\n";
  }
}

void CodeGenTileLangAscendPto::WaitCrossFlagCodegen(const CallNode *op) {
  std::string pipe = Downcast<StringImm>(op->args[1])->value;
  std::string flag = PrintExpr(op->args[0]);

  if (this->platform_ == "A5") {
    if (pipe.empty()) {
      if (this->current_resource_scope_ == "CUBE") {
        pipe = "MTE1";
      } else if (this->current_resource_scope_ == "VEC") {
        pipe = "V";
      } else {
        LOG(WARNING) << "Cannot infer default pipe for wait_intra_block in "
                        "unknown scope";
      }
    }
  }

  if (this->platform_ == "A5") {
    if (this->current_resource_scope_ == "CUBE") {
      this->PrintIndent();
      this->stream << kAscendPtoScope << "wait_intra_block_cube<PIPE_" << pipe
                   << ">(" << flag << ");\n";
    } else if (this->current_resource_scope_ == "VEC") {
      this->PrintIndent();
      this->stream << kAscendPtoScope << "wait_intra_block_vec<PIPE_" << pipe
                   << ">(" << flag << ");\n";
    } else {
      LOG(WARNING)
          << "wait_cross_flag called outside of known scope (CUBE/VEC)!";
    }
  } else {
    this->PrintIndent();
    this->stream << kAscendPtoScope << "wait_cross_flag(" << flag << ");\n";
  }
}

void CodeGenTileLangAscendPto::FillCodegen(const CallNode *op) {
  this->PrintIndent();
  this->stream << "set_flag(PIPE_V, PIPE_S, EVENT_ID0);\n";
  this->PrintIndent();
  this->stream << "wait_flag(PIPE_V, PIPE_S, EVENT_ID0);\n";

  const CallNode *dst_access = op->args[1].as<CallNode>();
  ShapeInfo dst_shape_info = GetSliceInfo(dst_access);

  // A runtime-dynamic slice length (e.g. T.tile.fill(buf[0, 0:idx], v))
  // cannot be baked into the tile's static valid dims. For such an access
  // GetSliceInfo falls back to the full tile shape, which makes TEXPANDS
  // over-fill: it fills the descriptor's *valid* region (there is no
  // separate count argument). TEXPANDS fills a [valid_row, valid_col]
  // rectangle (valid_col elements per row, row stride = buffer col), so a
  // single rectangle cannot represent a contiguous run whose length is not a
  // multiple of col: floor-dividing drops the tail (ext=48, col=32 -> only 32
  // filled, 16 dropped). Split into full rows + a partial tail row, each
  // guarded at runtime, so exactly ext elements are filled.
  if (dst_access->args[3].as<IntImmNode>() == nullptr) {
    const std::string type = dst_shape_info.type;
    const std::string col = std::to_string(dst_shape_info.col);
    const std::string ext = "(" + PrintExpr(dst_access->args[3]) + ")";
    const std::string full_rows = "(" + ext + " / " + col + ")";
    const std::string tail = "(" + ext + " % " + col + ")";
    const std::string value = PrintExpr(op->args[2]);
    const int type_len = GetTypeLen(type);
    const std::string row_temp = GetTempVarName(dst_shape_info.ub_name);
    const std::string tail_temp = GetTempVarName(dst_shape_info.ub_name);

    // Full rows: [full_rows, col] starting at the base offset.
    this->PrintIndent();
    this->stream << "if (" << full_rows << " > 0) {\n";
    {
      int scope = this->BeginScope();
      this->PrintIndent();
      this->stream << kAscendPtoScope << "TileUbDataND<" << type << ", "
                   << dst_shape_info.slice_row << ", "
                   << dst_shape_info.slice_col
                   << ", pto::DYNAMIC, pto::DYNAMIC> " << row_temp << "("
                   << full_rows << ", " << col << ");\n";
      this->PrintIndent();
      this->stream << "TASSIGN(" << row_temp << ", "
                   << dst_shape_info.first_addr << " + "
                   << dst_shape_info.offset << " * " << type_len << ");\n";
      this->PrintIndent();
      this->stream << "TEXPANDS(" << row_temp << ", " << value << ");\n";
      this->EndScope(scope);
    }
    this->PrintIndent();
    this->stream << "}\n";

    // Partial tail row: [1, tail] starting full_rows * col elements past base.
    this->PrintIndent();
    this->stream << "if (" << tail << " != 0) {\n";
    {
      int scope = this->BeginScope();
      this->PrintIndent();
      this->stream << kAscendPtoScope << "TileUbDataND<" << type << ", "
                   << dst_shape_info.slice_row << ", "
                   << dst_shape_info.slice_col
                   << ", pto::DYNAMIC, pto::DYNAMIC> " << tail_temp << "(1, "
                   << tail << ");\n";
      this->PrintIndent();
      this->stream << "TASSIGN(" << tail_temp << ", "
                   << dst_shape_info.first_addr << " + ("
                   << dst_shape_info.offset << " + " << full_rows << " * "
                   << col << ") * " << type_len << ");\n";
      this->PrintIndent();
      this->stream << "TEXPANDS(" << tail_temp << ", " << value << ");\n";
      this->EndScope(scope);
    }
    this->PrintIndent();
    this->stream << "}\n";
    return;
  }

  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << "TEXPANDS"
               << "(" << dst_name << ", " << PrintExpr(op->args[2]) << ");\n";
}

void CodeGenTileLangAscendPto::CreateVecIndexCodegen(
    const CallNode *op, const std::string &op_name) {
  BufferInfo dst_info = GetBufferInfo(op->args[1]);
  ShapeInfo dst_slice_info = GetSliceInfo(op->args[1].as<CallNode>());
  std::string first_value = PrintExpr(op->args[2]);

  const auto &M = dst_info.shape[0];
  const auto &N = dst_info.shape[1];
  auto total_elems = M * N;

  this->PrintIndent();
  this->stream << kAscendPtoScope << "tci"
               << "<" << getType(dst_info.dtype) << ", 1, "
               << PrintExpr(total_elems) << ">"
               << "(" << PrintExpr(dst_slice_info.first_addr) << ", "
               << dst_slice_info.offset << ", "
               << GetTypeLen(dst_slice_info.type) << ", " << first_value
               << ");\n";
}

void CodeGenTileLangAscendPto::GatherbCodegen(const CallNode *op,
                                              const std::string &op_name) {
  this->PrintIndent();
  std::string dst_name = PrintExpr(op->args[1].as<CallNode>()->args[1]);
  std::string src_name = PrintExpr(op->args[2].as<CallNode>()->args[1]);
  std::string idx_name = PrintExpr(op->args[3].as<CallNode>()->args[1]);
  this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
               << idx_name << ");\n";
}

void CodeGenTileLangAscendPto::GatherCodegen(const CallNode *op,
                                             const std::string &op_name) {
  // tl.ascend_gather args after InjectTmpBuffer (PTO):
  //   [0] dst access_ptr
  //   [1] src access_ptr
  //   [2] offset access_ptr (global byte offsets, uint32)
  //   [3] src_base_addr  (ignored here, assumed 0)
  //   [4] size           (ignored here, derived from buffer shape)
  //   [5] tmp access_ptr (a uint32 view over the unified byte arena; its dtype
  //                       must match indices per TGather.hpp static_assert)
  //
  // PTO has no per-element byte-offset gather like AscendC::Gather. TGATHERB
  // is block gather (8 elements per offset). TGATHER is per-element gather
  // and indexes src as a flat buffer (verified empirically: with per-row
  // converted indices only row 0 was correct, ~3.7% match in the rotated
  // half, exactly 1/32 rows).
  //
  // The user-provided offset buffer is already a global byte offset (e.g.,
  // examples/pos_embedding/rope_mask.py builds it as element_idx * 4). To
  // match TGATHER's expectation of element indices, we only need to divide
  // by elem_size in place:
  //   mask >>= log2(elem_size)
  // After this, TGATHER produces dst[i, j] = src_flat[mask[i, j]], which is
  // the per-element semantic AscendC::Gather provides on the ascend target.
  // The mask buffer is overwritten (assumed dead after the gather).
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo idx_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  std::string dst_name = ResolveUbSliceName(dst_shape_info);
  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string idx_name = ResolveUbSliceName(idx_shape_info);
  ShapeInfo tmp_shape_info = GetSliceInfo(op->args[5].as<CallNode>());
  std::string tmp_name = ResolveUbSliceName(tmp_shape_info);

  BufferInfo dst_info = GetBufferInfo(op->args[0]);
  int elem_size = dst_info.dtype.bytes();
  int shift_div = Log2AssertPowerOf2(elem_size);

  // mask /= elem_size  (byte offset -> element offset; TGATHER reads indices
  // as element indices into src_flat)
  if (shift_div > 0) {
    this->PrintIndent();
    this->stream << "TSHRS(" << idx_name << ", " << idx_name << ", "
                 << shift_div << ");\n";
  }

  this->PrintIndent();
  this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
               << idx_name << ", " << tmp_name << ");\n";
}

void CodeGenTileLangAscendPto::GatherMaskCodegen(const CallNode *op,
                                                 const std::string &op_name) {
  BufferInfo dst_info = GetBufferInfo(op->args[1]);
  BufferInfo src_info = GetBufferInfo(op->args[2]);
  if (op->args[3].as<CallNode>()) {
    ShapeInfo dst_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
    ShapeInfo src_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
    ShapeInfo idx_shape_info = GetSliceInfo(op->args[3].as<CallNode>());
    ShapeInfo tmp_shape_info = GetSliceInfo(op->args[4].as<CallNode>());
    std::string dst_name = ResolveUbSliceName(dst_shape_info);
    std::string src_name = ResolveUbSliceName(src_shape_info);
    std::string idx_name = ResolveUbSliceName(idx_shape_info);
    std::string temp_name = ResolveUbSliceName(tmp_shape_info);
    this->PrintIndent();
    this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
                 << idx_name << ", " << temp_name << ");\n";
  } else {
    std::string src1Pattern = Downcast<StringImm>(op->args[3])->value;
    this->PrintIndent();
    this->stream << op_name << "<" << kAscendPtoScope << "TileUbDataND<"
                 << getType(dst_info.dtype) << ", " << dst_info.shape[0] << ", "
                 << dst_info.shape[1] << ", " << dst_info.shape[2] << ", "
                 << dst_info.shape[3] << ">, " << kAscendPtoScope
                 << "TileUbDataND<" << getType(src_info.dtype) << ", "
                 << src_info.shape[0] << ", " << src_info.shape[1] << ", "
                 << src_info.shape[2] << ", " << src_info.shape[3] << ">, "
                 << "MaskPattern::" << src1Pattern << ">(" << dst_info.id
                 << ", " << src_info.id << ");\n";
  }
}

void CodeGenTileLangAscendPto::PowCodegen(const CallNode *op) {
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src1_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());

  bool use_slice = src0_shape_info.is_slice || src1_shape_info.is_slice ||
                   dst_shape_info.is_slice;
  int32_t tpl_row = use_slice ? dst_shape_info.slice_row : dst_shape_info.row;
  int32_t tpl_col = use_slice ? dst_shape_info.slice_col : dst_shape_info.col;

  std::string src0_name = ResolveUbSliceName(src0_shape_info);
  std::string src1_name = ResolveUbSliceName(src1_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << kAscendPtoScope << "pow<" << dst_shape_info.type << ", "
               << tpl_row << ", " << tpl_col << ">(" << dst_name << ", "
               << src0_name << ", " << src1_name << ");\n";
}

void CodeGenTileLangAscendPto::Sort32Codegen(const CallNode *op,
                                             const std::string &op_name) {
  this->PrintIndent();
  std::string dst_name = PrintExpr(op->args[0].as<CallNode>()->args[1]);
  std::string src_name = PrintExpr(op->args[1].as<CallNode>()->args[1]);
  std::string idx_name = PrintExpr(op->args[2].as<CallNode>()->args[1]);
  this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
               << idx_name << ");\n";
}

void CodeGenTileLangAscendPto::MergeSortCodegen(const CallNode *op,
                                                const std::string &op_name) {
  // args: [func_name, num_ways, dst, tmp, src0, src1, ..., blockLens...]
  // TMRGSORT API: TMRGSORT(dst, executedNumList, tmp, src0, src1, ...)
  // tmp buffer is passed from caller, executedNumList is managed internally by
  // pto/common.h MergeSort wrapper args: [func_name, num_ways, dst, tmp, src0,
  // src1, ..., blockLens...]
  ICHECK(op->args.size() >= 4) << "MergeSort requires at least 4 arguments";

  int num_ways = Downcast<IntImm>(op->args[1])->value;
  ICHECK(op->args.size() >= static_cast<size_t>(4 + num_ways))
      << "MergeSort requires at least " << (4 + num_ways) << " arguments for "
      << num_ways << "-way merge, but got " << op->args.size();

  this->PrintIndent();

  // Get dst buffer info using GetSliceInfo (like other codegen functions)
  auto dst_call = op->args[2].as<CallNode>();
  ICHECK(dst_call != nullptr) << "MergeSort args[2] (dst) is not a CallNode";
  ICHECK(dst_call->op.same_as(builtin::tvm_access_ptr()))
      << "MergeSort args[2] (dst) is not a tvm_access_ptr";
  ShapeInfo dst_shape_info = GetSliceInfo(dst_call);
  std::string dst_name = dst_shape_info.ub_name;
  std::string dst_type = dst_shape_info.type;
  int32_t dst_col = dst_shape_info.slice_col;
  if (dst_shape_info.is_slice) {
    dst_name = GetTempVarName(dst_shape_info.ub_name);
    CreateUbVariableND(dst_name, dst_shape_info);
  }

  // Get tmp buffer info
  auto tmp_call = op->args[3].as<CallNode>();
  ICHECK(tmp_call != nullptr) << "MergeSort args[3] (tmp) is not a CallNode";
  ICHECK(tmp_call->op.same_as(builtin::tvm_access_ptr()))
      << "MergeSort args[3] (tmp) is not a tvm_access_ptr";
  ShapeInfo tmp_shape_info = GetSliceInfo(tmp_call);
  std::string tmp_name = tmp_shape_info.ub_name;
  if (tmp_shape_info.is_slice) {
    tmp_name = GetTempVarName(tmp_shape_info.ub_name);
    CreateUbVariableND(tmp_name, tmp_shape_info);
  }

  // Get src buffer info (starting from args[4])
  std::vector<std::string> src_names;
  int32_t src_col = 0;
  for (int i = 0; i < num_ways; ++i) {
    auto src_call = op->args[4 + i].as<CallNode>();
    ICHECK(src_call != nullptr)
        << "MergeSort args[" << (4 + i) << "] (src" << i
        << ") is not a CallNode, arg type: " << op->args[4 + i]->GetTypeKey();
    ICHECK(src_call->op.same_as(builtin::tvm_access_ptr()))
        << "MergeSort args[" << (4 + i) << "] (src" << i
        << ") is not a tvm_access_ptr";
    ShapeInfo src_shape_info = GetSliceInfo(src_call);
    std::string src_name = src_shape_info.ub_name;
    if (src_shape_info.is_slice) {
      src_name = GetTempVarName(src_shape_info.ub_name);
      CreateUbVariableND(src_name, src_shape_info);
    }
    src_names.push_back(src_name);
    if (i == 0) {
      src_col = src_shape_info.slice_col;
    }
  }

  // Generate call: MergeSort<type, SrcCols, DstCols>(dst, tmp, src0, src1, ...)
  // This uses the wrapper in pto/common.h which internally calls TMRGSORT
  this->PrintIndent();
  this->stream << kAscendPtoScope << "MergeSort<" << dst_type << ", " << src_col
               << ", " << dst_col << ">(" << dst_name << ", " << tmp_name;
  for (const auto &src_name : src_names) {
    this->stream << ", " << src_name;
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscendPto::SortCodegen(const CallNode *op) {
  // After tmp injection, args layout:
  //   [0] func_name (e.g. "Sort<float>")
  //   [1] dst access_ptr   -- 2*alignedCount user_T elements
  //   [2] src access_ptr   -- alignedCount user_T elements (may be mutated)
  //   [3] tmp access_ptr   -- internal workspace allocated by
  //   allocate_tmp_buffer [4] repeatTimes (constant) [5] actual_num (constant)
  ICHECK(op->args.size() == 6)
      << "ascend_sort expects 6 args after tmp injection, got "
      << op->args.size();

  auto dst_call = op->args[1].as<CallNode>();
  auto src_call = op->args[2].as<CallNode>();
  auto tmp_call = op->args[3].as<CallNode>();
  ICHECK(dst_call && dst_call->op.same_as(builtin::tvm_access_ptr()));
  ICHECK(src_call && src_call->op.same_as(builtin::tvm_access_ptr()));
  ICHECK(tmp_call && tmp_call->op.same_as(builtin::tvm_access_ptr()));

  int32_t repeat_times = Downcast<IntImm>(op->args[4])->value;
  int32_t actual_num = Downcast<IntImm>(op->args[5])->value;

  EmitSortAlgorithm(dst_call, src_call, tmp_call, repeat_times, actual_num,
                    /*top_k=*/-1);
}

void CodeGenTileLangAscendPto::TopKCodegen(const CallNode *op) {
  // After tmp injection, args layout (new API with dynamic shape support):
  //   [0] func_name (e.g. "TopK<float>")
  //   [1] dst access_ptr   -- 2*K user_T elements (UB-rounded)
  //   [2] src access_ptr   -- alignedCount user_T elements
  //   [3] tmp access_ptr   -- internal workspace
  //   [4] K (constant)
  //   [5] repeatTimes (constant, computed from max_actual_num)
  //   [6] actual_num (may be symbolic for dynamic shapes)
  //   [7] max_actual_num (compile-time constant for buffer sizing)

  bool is_dynamic = false;
  PrimExpr actual_num_expr;
  int32_t actual_num_const = 0;

  // Try to detect if actual_num (args[6]) is a compile-time constant
  if (auto *int_imm = op->args[6].as<IntImmNode>()) {
    actual_num_const = int_imm->value;
    is_dynamic = false;
  } else {
    // Symbolic expression - use dynamic version
    is_dynamic = true;
    actual_num_expr = op->args[6];
  }

  auto dst_call = op->args[1].as<CallNode>();
  auto src_call = op->args[2].as<CallNode>();
  auto tmp_call = op->args[3].as<CallNode>();
  ICHECK(dst_call && dst_call->op.same_as(builtin::tvm_access_ptr()));
  ICHECK(src_call && src_call->op.same_as(builtin::tvm_access_ptr()));
  ICHECK(tmp_call && tmp_call->op.same_as(builtin::tvm_access_ptr()));

  int32_t k = Downcast<IntImm>(op->args[4])->value;
  int32_t repeat_times = Downcast<IntImm>(op->args[5])->value;
  int32_t max_actual_num = Downcast<IntImm>(op->args[7])->value;
  ICHECK(k > 0) << "TopK requires K > 0, got " << k;

  if (is_dynamic) {
    EmitSortAlgorithmDynamic(dst_call, src_call, tmp_call, repeat_times,
                             max_actual_num, actual_num_expr, /*top_k=*/k);
  } else {
    EmitSortAlgorithm(dst_call, src_call, tmp_call, repeat_times,
                      actual_num_const,
                      /*top_k=*/k);
  }
}

// =============================================================================
// Sort/TopK pipeline: thin codegen wrapper
// =============================================================================
//
// The full algorithm (pad, sort32, merge tree, finalize) lives in
// pto/common.h as the device template tl::ascend_pto::Sort/SortDynamic.
// This codegen just forwards parsed parameters and emits a single template
// call.

void CodeGenTileLangAscendPto::EmitSortAlgorithm(const CallNode *dst_call,
                                                 const CallNode *src_call,
                                                 const CallNode *tmp_call,
                                                 int32_t repeat_times,
                                                 int32_t actual_num,
                                                 int32_t top_k) {
  int32_t aligned_count = repeat_times * kSortBlockSize;

  DataType dtype = src_call->args[0].dtype();
  bool is_half = dtype.is_float() && dtype.bits() == 16;
  bool is_float = dtype.is_float() && dtype.bits() == 32;
  ICHECK(is_half || is_float)
      << "PTO Sort/TopK supports float32 / float16 input, got " << dtype;
  std::string user_T = is_half ? "half" : "float";
  int32_t user_T_bytes = is_half ? 2 : 4;

  Var dst_var = Downcast<Var>(dst_call->args[1]);
  Var src_var = Downcast<Var>(src_call->args[1]);
  Var tmp_var = Downcast<Var>(tmp_call->args[1]);
  ICHECK(buffer_address_map_.count(dst_var))
      << "Buffer address not found for dst: " << dst_var->name_hint;
  ICHECK(buffer_address_map_.count(src_var))
      << "Buffer address not found for src: " << src_var->name_hint;
  ICHECK(buffer_address_map_.count(tmp_var))
      << "Buffer address not found for tmp: " << tmp_var->name_hint;

  // Emit "<base> + ((offset) * elem_bytes)" as a runtime byte address.
  auto byte_addr = [this](Var var, PrimExpr offset, int32_t elem_bytes) {
    std::string base = PrintExpr(buffer_address_map_.at(var));
    std::string off = PrintExpr(offset);
    return base + " + ((" + off + ") * " + std::to_string(elem_bytes) + ")";
  };

  std::string dst_addr = byte_addr(dst_var, dst_call->args[2], user_T_bytes);
  std::string src_addr = byte_addr(src_var, src_call->args[2], user_T_bytes);
  const int32_t tmp_bytes = tmp_call->args[0].dtype().bytes();
  std::string tmp_addr = byte_addr(tmp_var, tmp_call->args[2], tmp_bytes);

  this->PrintIndent();
  this->stream << kAscendPtoScope << "Sort<" << user_T << ", " << aligned_count
               << ", " << actual_num << ", " << top_k << ">(" << dst_addr
               << ", " << src_addr << ", " << tmp_addr << ");\n";
}

// Dynamic-shape version: emits SortDynamic with runtime actual_num expression.
void CodeGenTileLangAscendPto::EmitSortAlgorithmDynamic(
    const CallNode *dst_call, const CallNode *src_call,
    const CallNode *tmp_call, int32_t repeat_times, int32_t max_actual_num,
    PrimExpr actual_num_expr, int32_t top_k) {
  int32_t aligned_count = repeat_times * kSortBlockSize;

  DataType dtype = src_call->args[0].dtype();
  bool is_half = dtype.is_float() && dtype.bits() == 16;
  bool is_float = dtype.is_float() && dtype.bits() == 32;
  ICHECK(is_half || is_float)
      << "PTO SortDynamic supports float32 / float16 input, got " << dtype;
  std::string user_T = is_half ? "half" : "float";
  int32_t user_T_bytes = is_half ? 2 : 4;

  Var dst_var = Downcast<Var>(dst_call->args[1]);
  Var src_var = Downcast<Var>(src_call->args[1]);
  Var tmp_var = Downcast<Var>(tmp_call->args[1]);
  ICHECK(buffer_address_map_.count(dst_var))
      << "Buffer address not found for dst: " << dst_var->name_hint;
  ICHECK(buffer_address_map_.count(src_var))
      << "Buffer address not found for src: " << src_var->name_hint;
  ICHECK(buffer_address_map_.count(tmp_var))
      << "Buffer address not found for tmp: " << tmp_var->name_hint;

  auto byte_addr = [this](Var var, PrimExpr offset, int32_t elem_bytes) {
    std::string base = PrintExpr(buffer_address_map_.at(var));
    std::string off = PrintExpr(offset);
    return base + " + ((" + off + ") * " + std::to_string(elem_bytes) + ")";
  };

  std::string dst_addr = byte_addr(dst_var, dst_call->args[2], user_T_bytes);
  std::string src_addr = byte_addr(src_var, src_call->args[2], user_T_bytes);
  const int32_t tmp_bytes = tmp_call->args[0].dtype().bytes();
  std::string tmp_addr = byte_addr(tmp_var, tmp_call->args[2], tmp_bytes);

  std::string actual_num_str = PrintExpr(actual_num_expr);

  this->PrintIndent();
  this->stream << kAscendPtoScope << "SortDynamic<" << user_T << ", "
               << aligned_count << ", " << top_k << ">(" << dst_addr << ", "
               << src_addr << ", " << tmp_addr << ", " << actual_num_str
               << ");\n";
}

void CodeGenTileLangAscendPto::TransposeCodegen(const CallNode *op,
                                                const std::string &op_name) {
  ShapeInfo src_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_info = GetSliceInfo(op->args[0].as<CallNode>());

  std::string src_name =
      src_info.is_slice ? ResolveUbSliceName(src_info) : src_info.ub_name;
  std::string dst_name =
      dst_info.is_slice ? ResolveUbSliceName(dst_info) : dst_info.ub_name;

  int32_t M = src_info.row;
  int32_t N = src_info.col;
  int32_t elem_bytes = GetTypeLen(src_info.type);
  std::string type = src_info.type;

  int32_t dst_tile_w = (M * elem_bytes + kUbAlignmentBytes - 1) /
                       kUbAlignmentBytes * kUbAlignmentBytes / elem_bytes;
  int32_t y_tile_size_elem = (elem_bytes == 1) ? 32 : 16;
  int32_t tmp_tile_w =
      (dst_tile_w + y_tile_size_elem - 1) / y_tile_size_elem * y_tile_size_elem;

  std::string tmp_addr_str = std::to_string(max_ub_addr_);

  // Update max_ub_addr_ after allocating temporary buffer
  int64_t tmp_buffer_size = N * tmp_tile_w * elem_bytes;
  max_ub_addr_ += tmp_buffer_size;
  // Align to 32-byte boundary
  max_ub_addr_ = ((max_ub_addr_ + kUbAlignmentBytes - 1) / kUbAlignmentBytes) *
                 kUbAlignmentBytes;

  this->PrintIndent();
  this->stream << "{\n";
  this->PrintIndent();
  this->stream << "  " << kAscendPtoScope << "TileUbDataND<" << type << ", "
               << N << ", " << tmp_tile_w << ", " << N << ", " << tmp_tile_w
               << "> __ttrans_tmp;\n";
  this->PrintIndent();
  this->stream << "  pto::TASSIGN(__ttrans_tmp, " << tmp_addr_str << ");\n";
  this->PrintIndent();
  this->stream << "  pto::TTRANS(" << dst_name << ", " << src_name
               << ", __ttrans_tmp);\n";
  this->PrintIndent();
  this->stream << "}\n";
}

void CodeGenTileLangAscendPto::XorCodegen(const CallNode *op,
                                          const std::string &op_name) {
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src1_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  ShapeInfo tmp_shape_info = GetSliceInfo(op->args[3].as<CallNode>());

  // The workspace is a typed view over a one-dimensional byte arena, but the
  // PTO tile descriptor must retain the operation's two-dimensional layout.
  // Keep the workspace address/type from its access pointer and inherit only
  // the physical and valid shape from the destination tile.
  tmp_shape_info.row = dst_shape_info.row;
  tmp_shape_info.col = dst_shape_info.col;
  tmp_shape_info.slice_row = dst_shape_info.slice_row;
  tmp_shape_info.slice_col = dst_shape_info.slice_col;
  tmp_shape_info.slice_valid_row = dst_shape_info.slice_valid_row;
  tmp_shape_info.slice_valid_col = dst_shape_info.slice_valid_col;
  tmp_shape_info.extent = dst_shape_info.extent;
  // The inherited 2D shape always needs a freshly built 2D view: the raw
  // workspace is a 1D arena, and for a same-width dtype (e.g. uint8) the
  // access is not retyped, so GetSliceInfo reports is_slice=false and
  // ResolveUbSliceName would return the 1D tile descriptor, which TXOR then
  // reads out of bounds.
  tmp_shape_info.is_slice = true;
  std::string tmp_name = ResolveUbSliceName(tmp_shape_info);

  std::string src0_name = ResolveUbSliceName(src0_shape_info);
  std::string src1_name = ResolveUbSliceName(src1_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << op_name << "(" << dst_name << ", " << src0_name << ", "
               << src1_name << ", " << tmp_name << ");\n";
}

void CodeGenTileLangAscendPto::CompareCodegen(const CallNode *op,
                                              const std::string &op_name) {
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src1_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo dst_shape_info =
      GetCompareMaskInfo(op->args[0].as<CallNode>(), src0_shape_info);
  auto mode = Downcast<StringImm>(op->args[3])->value;

  std::string src0_name = ResolveUbSliceName(src0_shape_info);
  std::string src1_name = ResolveUbSliceName(src1_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << kAscendPtoScope << "compare(" << dst_name << ", " << src0_name
               << ", " << src1_name << ", "
               << "CmpMode::" << mode << ");\n";
}

void CodeGenTileLangAscendPto::CompareScalarCodegen(
    const CallNode *op, const std::string &op_name) {
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info =
      GetCompareMaskInfo(op->args[0].as<CallNode>(), src0_shape_info);
  // The scalar operand comes either as an immediate expression (args[2],
  // mode at args[3]) or as a buffer pointer plus element index (args[2] is a
  // tvm_access_ptr, index at args[3], mode at args[4]).
  const auto *scalar_buf = op->args[2].as<CallNode>();
  const bool is_buffer_scalar =
      scalar_buf != nullptr &&
      scalar_buf->op.same_as(builtin::tvm_access_ptr());
  std::string src1_name;
  int mode_idx = 3;
  if (is_buffer_scalar) {
    std::string temp_name =
        GetTempVarName(PrintBufferOffset(scalar_buf) + "_scalar");
    // GetValue is a scalar-pipe read of memory written by the vector/MTE
    // pipes, so a cross-pipe sync is required. Use pipe_barrier instead of an
    // event flag pair: a hardcoded EVENT_ID on the V->S channel could collide
    // with user-level T.set_flag/T.wait_flag in the kernel (event IDs are
    // documented as free to use within a pipe pair). Mirrors the AscendC
    // backend's CompareScalarCodegen (codegen_ascend.cc).
    this->PrintIndent();
    this->stream << "pipe_barrier(PIPE_ALL);\n";
    this->PrintIndent();
    this->stream << "auto " << temp_name << " = "
                 << PrintScalarBufferRead(scalar_buf, op->args[3]) << ";\n";
    src1_name = temp_name;
    mode_idx = 4;
  } else {
    src1_name = PrintExpr(op->args[2]);
  }
  auto mode = Downcast<StringImm>(op->args[mode_idx])->value;

  DataType src_dtype = GetAccessPtrDtypePto(op->args[1].as<CallNode>());
  DataType scalar_dtype =
      is_buffer_scalar ? GetAccessPtrDtypePto(scalar_buf) : op->args[2].dtype();
  if (scalar_dtype != src_dtype) {
    src1_name = getType(src_dtype) + "(" + src1_name + ")";
  }

  std::string src0_name = ResolveUbSliceName(src0_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << kAscendPtoScope << "compare_scalar(" << dst_name << ", "
               << src0_name << ", " << src1_name << ", "
               << "CmpMode::" << mode << ");\n";
}

void CodeGenTileLangAscendPto::TshCodegen(const CallNode *op,
                                          const std::string &op_name) {
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  auto src1_name = PrintExpr(op->args[2]);

  DataType src_dtype = GetAccessPtrDtypePto(op->args[1].as<CallNode>());
  DataType scalar_dtype = op->args[2].dtype();
  if (scalar_dtype != src_dtype) {
    src1_name = getType(src_dtype) + "(" + src1_name + ")";
  }

  std::string src_name = ResolveUbSliceName(src0_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
               << src1_name << ");\n";
}

void CodeGenTileLangAscendPto::ArithProgressionCodegen(
    const CallNode *op, const std::string &op_name) {
  this->PrintIndent();
  std::string buffer_name = PrintExpr(op->args[1].as<CallNode>()->args[1]);
  std::string template_str = Downcast<StringImm>(op->args[0])->value;
  size_t start = template_str.find('<');
  size_t end = template_str.find('>');
  std::string dtype = template_str.substr(start + 1, end - start - 1);
  std::string first_value = PrintExpr(op->args[2]);
  std::string diff_value = PrintExpr(op->args[3]);
  int descending = 0;
  if (const auto *diff_int = op->args[3].as<IntImmNode>()) {
    if (diff_int->value < 0) {
      descending = 1;
    }
  }
  this->stream << "TCI<decltype(" << buffer_name << "), " << dtype
               << ", /*descending=*/" << descending << ">(" << buffer_name
               << ", " << first_value << ");\n";
}

void CodeGenTileLangAscendPto::PrintfOpCodegen(const CallNode *op,
                                               const std::string &op_name) {
  this->PrintIndent();
  this->stream << op_name << "(";
  for (size_t i = 0; i < op->args.size(); ++i) {
    if (i > 0) {
      this->stream << ", ";
    }
    this->stream << PrintExpr(op->args[i]);
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscendPto::DumpTensorCodegen(const CallNode *op,
                                                 const std::string &op_name) {
  has_dump_tensor_ = true;
  this->PrintIndent();
  this->stream << "tl::ascend_pto::DumpTensor(";

  // arg 0: buffer pointer or tile reference
  // For GM buffers: var_idmap_ returns e.g. "A_handle" but C++ param is "A".
  // copy_base_addr_map_ maps handle_name → buf_name for GM buffers.
  auto call = op->args[0].as<CallNode>();
  ICHECK(call) << "Expected CallNode for DumpTensor argument 0";
  std::string buf_name = PrintBufferOffset(call);
  auto it = copy_base_addr_map_.find(String(buf_name));
  if (it != copy_base_addr_map_.end()) {
    buf_name = static_cast<std::string>((*it).second);
  }
  this->stream << buf_name << ", ";

  // arg 1: desc
  this->stream << PrintExpr(op->args[1]) << ", ";

  // arg 2: dumpSize
  this->stream << PrintExpr(op->args[2]) << ", ";

  // arg 3: dim (number of shape dimensions)
  this->stream << PrintExpr(op->args[3]) << ", ";

  // arg 4: shapeInfo[] array
  if (op->args.size() > 4) {
    this->stream << "(uint32_t[]){";
    for (size_t i = 4; i < op->args.size(); ++i) {
      if (i > 4)
        this->stream << ", ";
      this->stream << PrintExpr(op->args[i]);
    }
    this->stream << "}";
  } else {
    this->stream << "nullptr";
  }

  this->stream << ");\n";
}

void CodeGenTileLangAscendPto::SrcCodeCodegen(const CallNode *op) {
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

void CodeGenTileLangAscendPto::SetDeqScaleCodegen(const CallNode *op) {
  this->PrintIndent();
  this->stream << "set_deqscale(static_cast<half>(";
  this->stream << PrintExpr(op->args[0]);
  this->stream << "));\n";
}

void CodeGenTileLangAscendPto::BinaryVecOpCodegen(const CallNode *op,
                                                  const std::string &op_name) {
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src1_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());

  std::string ns_prefix =
      (op_name == "tand" || op_name == "tor") ? kAscendPtoScope : "";

  std::string src0_name = ResolveUbSliceName(src0_shape_info);
  std::string src1_name = ResolveUbSliceName(src1_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << ns_prefix << op_name << "(" << dst_name << ", " << src0_name
               << ", " << src1_name << ");\n";
}

std::string extractBroadCastAxis(const std::string &input) {
  std::string axis;
  size_t start = input.find('<');
  if (start == std::string::npos) {
    return axis;
  }
  size_t end = input.find('>', start);
  if (end == std::string::npos) {
    return axis;
  }
  std::string templatePart = input.substr(start + 1, end - start - 1);
  templatePart.erase(std::remove(templatePart.begin(), templatePart.end(), ' '),
                     templatePart.end());
  std::vector<std::string> parts;
  std::stringstream ss(templatePart);
  std::string token;
  while (std::getline(ss, token, ',')) {
    parts.push_back(token);
  }
  return parts[2];
}

void CodeGenTileLangAscendPto::CodegenRowBroadcast(const ShapeInfo &dst,
                                                   const ShapeInfo &src) {
  std::string dst_name = dst.ub_name;
  std::string src_name = src.ub_name;

  // src: ND -> DN
  src_name = GetTempVarName(src.ub_name);
  CreateUbVariableDN(src_name, src);

  if (dst.is_slice) {
    dst_name = GetTempVarName(dst.ub_name);
    CreateUbVariableND(dst_name, dst);
  }

  this->PrintIndent();
  this->stream << "TROWEXPAND"
               << "(" << dst_name << ", " << src_name << ");\n";
}

void CodeGenTileLangAscendPto::CodegenColBroadcast(const ShapeInfo &dst,
                                                   const ShapeInfo &src) {
  std::string dst_name = dst.ub_name;
  std::string src_name = src.ub_name;

  if (dst.is_slice) {
    dst_name = GetTempVarName(dst.ub_name);
    CreateUbVariableND(dst_name, dst);
  }

  if (src.is_slice) {
    src_name = GetTempVarName(src.ub_name);
    CreateUbVariableND(src_name, src);
  }

  this->PrintIndent();
  this->stream << "TCOLEXPAND"
               << "(" << dst_name << ", " << src_name << ");\n";
}

void CodeGenTileLangAscendPto::RowExpandMulCodegen(const CallNode *op) {
  RowExpandBinOpExperimentCodegenPto(op, "TROWEXPANDMUL_row_vec");
}

void CodeGenTileLangAscendPto::RowExpandBinOpExperimentCodegenPto(
    const CallNode *op, const std::string &pto_op_name) {
  ShapeInfo dst = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src0 = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo src1 = GetSliceInfo(op->args[3].as<CallNode>());

  bool has_tmp = (op->args.size() >= 5);
  ShapeInfo tmp;
  if (has_tmp) {
    tmp = GetSliceInfo(op->args[4].as<CallNode>());
  }

  auto fix_nd_2d = [&](ShapeInfo &info, const CallNode *access_ptr) {
    if (!info.is_slice)
      return;
    Var buf_var = Downcast<Var>(access_ptr->args[1]);
    auto shape = buffer_shapess_.at(buf_var);
    if (shape.size() >= 3) {
      int32_t phys_col = shape.back().as<IntImmNode>()->value;
      int dtype_bits = info.type == "float" ? 32 : 16;
      int elems_per_block = 32 / (dtype_bits / 8);
      int elems_per_repeat = 8 * elems_per_block;
      int32_t valid_row = info.extent / elems_per_repeat;
      int32_t valid_col = elems_per_repeat;
      info.slice_valid_col = valid_col;
      info.slice_valid_row = valid_row;
      info.slice_col = GetValidShape(phys_col, info.type);
      info.slice_row = valid_row;
    }
  };
  fix_nd_2d(dst, op->args[1].as<CallNode>());
  fix_nd_2d(src0, op->args[2].as<CallNode>());

  auto fix_src1_nd = [&](ShapeInfo &info, const CallNode *access_ptr) {
    if (!info.is_slice)
      return;
    Var buf_var = Downcast<Var>(access_ptr->args[1]);
    auto shape = buffer_shapess_.at(buf_var);
    if (shape.size() >= 3) {
      info.slice_valid_col = shape.back().as<IntImmNode>()->value;
    }
  };
  fix_src1_nd(src1, op->args[3].as<CallNode>());

  std::string src1_name = src1.ub_name;
  if (src1.is_slice) {
    src1_name = GetTempVarName(src1.ub_name);
    ShapeInfo src1_aligned = src1;
    src1_aligned.slice_valid_col = src1.slice_col;
    CreateUbVariableND(src1_name, src1_aligned);
  }

  std::string dst_name = dst.ub_name;
  if (dst.is_slice) {
    dst_name = GetTempVarName(dst.ub_name);
    CreateUbVariableND(dst_name, dst);
  }

  std::string src0_name = src0.ub_name;
  if (src0.is_slice) {
    src0_name = GetTempVarName(src0.ub_name);
    CreateUbVariableND(src0_name, src0);
  }

  this->PrintIndent();
  this->stream << kAscendPtoScope << pto_op_name << "(" << dst_name << ", "
               << src0_name << ", " << src1_name << ", "
               << PrintExpr(src1.first_addr) << ", " << src1.offset;
  if (has_tmp) {
    this->stream << ", " << tmp.ub_name;
  }
  this->stream << ");\n";
}

void CodeGenTileLangAscendPto::RowExpandMulExperimentCodegen(
    const CallNode *op) {
  RowExpandBinOpExperimentCodegenPto(op, "TROWEXPANDMUL_row_vec");
}

void CodeGenTileLangAscendPto::RowExpandSubExperimentCodegen(
    const CallNode *op) {
  RowExpandBinOpExperimentCodegenPto(op, "TROWEXPANDSUB_row_vec");
}

void CodeGenTileLangAscendPto::RowExpandDivExperimentCodegen(
    const CallNode *op) {
  RowExpandBinOpExperimentCodegenPto(op, "TROWEXPANDDIV_row_vec");
}

void CodeGenTileLangAscendPto::BrcbExperimentCodegen(const CallNode *op) {
  // PTO: brcb = row broadcast → TROWEXPAND.
  // brcb semantics: dst[i,:] = src[i] (each scalar broadcast across a row).
  // TROWEXPAND: dst[i,j] = src[i,0] — identical when src is a column vector.
  // Convert src to DN (ColMajor [N,1]) so TROWEXPAND reads src[i,0] per row.
  // args[0] = op name string, args[1] = dst, args[2] = src.
  ShapeInfo dst_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src_info = GetSliceInfo(op->args[2].as<CallNode>());

  CodegenRowBroadcast(dst_info, src_info);
}

void CodeGenTileLangAscendPto::BroadcastOpCodegen(const CallNode *op) {
  std::string template_args = PrintExpr(op->args[0]);

  ShapeInfo dst_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src_shape_info = GetSliceInfo(op->args[2].as<CallNode>());

  // Parse axis from template args
  std::string axis = extractBroadCastAxis(template_args);

  if (axis == "1") {
    CodegenRowBroadcast(dst_shape_info, src_shape_info);
  } else {
    CodegenColBroadcast(dst_shape_info, src_shape_info);
  }
}

std::string getValueOrProcess(const std::map<std::string, std::string> &myMap,
                              const std::string &key) {
  auto it = myMap.find(key);
  if (it != myMap.end()) {
    return it->second;
  } else {
    std::string bestMatchValue = "";
    size_t bestMatchLength = 0;
    for (const auto &pair : myMap) {
      size_t pos = key.find(pair.first);
      if (pos != std::string::npos) {
        if (pair.first.length() > bestMatchLength) {
          bestMatchLength = pair.first.length();
          bestMatchValue = pair.second;
        }
      }
    }
    return bestMatchValue;
  }
}

bool IsComplexExpression(const PrimExpr &expr) {
  if (expr.as<tir::AddNode>()) {
    return true;
  }
  if (expr.as<tir::SubNode>()) {
    return true;
  }
  if (expr.as<tir::MulNode>()) {
    return true;
  }
  if (expr.as<tir::DivNode>()) {
    return true;
  }

  if (expr.as<tir::ModNode>() || expr.as<tir::FloorDivNode>() ||
      expr.as<tir::FloorModNode>() || expr.as<tir::MaxNode>() ||
      expr.as<tir::MinNode>()) {
    return true;
  }
  return false;
}

void CodeGenTileLangAscendPto::BinaryVecOpsCodegen(const CallNode *op,
                                                   const std::string &op_name) {
  std::vector<std::string> var_names;
  for (int i = 0; i < (int)op->args.size() - 2; i++) {
    auto var_name = PrintBufferOffset(op->args[i].as<CallNode>());
    var_names.push_back(var_name);
  }

  DataType dtype0 = GetAccessPtrDtypePto(op->args[0].as<CallNode>());
  bool is_half = dtype0.is_float16();
  bool is_subs = (op_name == "TSUBS");
  bool is_divs = (op_name == "TDIVS");
  std::string operation =
      (is_subs || is_divs) ? (is_subs ? "TADDS" : "TMULS") : op_name;
  std::string index = PrintExpr(op->args[op->args.size() - 2]);

  auto apply_scalar_for_half = [&](const std::string &expr) -> std::string {
    if (is_subs) {
      return is_half ? "half(-(float)" + expr + ")" : "-" + expr;
    } else if (is_divs) {
      return is_half ? "half(1.0f / (float)" + expr + ")" : "1.0f / " + expr;
    }
    return expr;
  };

  auto buffer = op->args[2].as<CallNode>();

  if (!buffer) {
    std::string scalar_expr = index;
    if (IsComplexExpression(op->args[op->args.size() - 2])) {
      std::string temp_name = GetTempVarName("complex_scalar");
      this->PrintIndent();
      this->stream << "set_flag(PIPE_V, PIPE_S, EVENT_ID0);\n";
      this->PrintIndent();
      this->stream << "wait_flag(PIPE_V, PIPE_S, EVENT_ID0);\n";
      this->PrintIndent();
      this->stream << "auto " << temp_name << " = " << index << ";\n";
      scalar_expr = temp_name;
    }

    std::string scalar = apply_scalar_for_half(scalar_expr);

    auto src_call = op->args[1].as<CallNode>();
    auto dst_call = op->args[0].as<CallNode>();
    if (src_call && dst_call) {
      ShapeInfo src_info = GetSliceInfo(src_call);
      ShapeInfo dst_info = GetSliceInfo(dst_call);
      if (src_info.is_slice || dst_info.is_slice) {
        std::string src_name = ResolveUbSliceName(src_info);
        std::string dst_name = ResolveUbSliceName(dst_info);
        this->PrintIndent();
        this->stream << operation << "(" << dst_name << ", " << src_name << ", "
                     << scalar << ");\n";
        return;
      }
    }
    this->PrintIndent();
    this->stream << operation << "(";
    for (const auto &name : var_names) {
      this->stream << name << ", ";
    }
    this->stream << scalar << ");\n";
    return;
  }

  std::string buf_offset = PrintBufferOffset(buffer);
  std::string temp_name = GetTempVarName(buf_offset + "_scalar");

  // Same cross-pipe sync rationale as CompareScalarCodegen: pipe_barrier
  // instead of a hardcoded event flag pair, which could collide with
  // user-level set_flag/wait_flag on the same (V, S) channel.
  this->PrintIndent();
  this->stream << "pipe_barrier(PIPE_ALL);\n";
  this->PrintIndent();
  this->stream << "auto " << temp_name << " = "
               << PrintScalarBufferRead(buffer, op->args[op->args.size() - 2])
               << ";\n";

  std::string applied_scalar = apply_scalar_for_half(temp_name);

  ShapeInfo src_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_info = GetSliceInfo(op->args[0].as<CallNode>());
  std::string src_name = ResolveUbSliceName(src_info);
  std::string dst_name = ResolveUbSliceName(dst_info);
  this->PrintIndent();
  this->stream << operation << "(" << dst_name << ", " << src_name << ", "
               << applied_scalar << ");\n";
}

void CodeGenTileLangAscendPto::UnaryVecOpCodegen(const CallNode *op,
                                                 const std::string &op_name) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << op_name << "(" << dst_name << ", " << src_name << ");\n";
}

void CodeGenTileLangAscendPto::TailUnaryOpCodegen(const CallNode *op) {
  // args: tag(0) dst(1) src(2) validRow(3) validCol(4) physCol(5)
  static const std::unordered_map<std::string, std::string> kUnaryIntr = {
      {"Exp", "TEXP"},          {"Ln", "TLOG"},    {"Abs", "TABS"},
      {"Reciprocal", "TRECIP"}, {"Sqrt", "TSQRT"}, {"Rsqrt", "TRSQRT"},
      {"Relu", "TRELU"}};
  const auto *tag_imm = op->args[0].as<StringImmNode>();
  ICHECK(tag_imm) << "tail_unary: tag must be a string";
  auto it = kUnaryIntr.find(tag_imm->value);
  ICHECK(it != kUnaryIntr.end())
      << "Unsupported tail_unary tag: " << tag_imm->value;

  std::string vrow = PrintExpr(op->args[3]);
  std::string vcol = PrintExpr(op->args[4]);
  ShapeInfo dst_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src_info = GetSliceInfo(op->args[2].as<CallNode>());
  std::string dst = CreateUbVariableDynamic(dst_info, vrow, vcol);
  std::string src = CreateUbVariableDynamic(src_info, vrow, vcol);

  this->PrintIndent();
  this->stream << it->second << "(" << dst << ", " << src << ");\n";
}

void CodeGenTileLangAscendPto::TailBinaryOpCodegen(const CallNode *op) {
  // args: tag(0) dst(1) src0(2) src1(3) validRow(4) validCol(5) physCol(6)
  static const std::unordered_map<std::string, std::string> kBinaryIntr = {
      {"Add", "TADD"}, {"Sub", "TSUB"}, {"Mul", "TMUL"},
      {"Div", "TDIV"}, {"Max", "TMAX"}, {"Min", "TMIN"}};
  const auto *tag_imm = op->args[0].as<StringImmNode>();
  ICHECK(tag_imm) << "tail_binary: tag must be a string";
  auto it = kBinaryIntr.find(tag_imm->value);
  ICHECK(it != kBinaryIntr.end())
      << "Unsupported tail_binary tag: " << tag_imm->value;

  std::string vrow = PrintExpr(op->args[4]);
  std::string vcol = PrintExpr(op->args[5]);
  ShapeInfo dst_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src0_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo src1_info = GetSliceInfo(op->args[3].as<CallNode>());
  std::string dst = CreateUbVariableDynamic(dst_info, vrow, vcol);
  std::string src0 = CreateUbVariableDynamic(src0_info, vrow, vcol);
  std::string src1 = CreateUbVariableDynamic(src1_info, vrow, vcol);

  this->PrintIndent();
  this->stream << it->second << "(" << dst << ", " << src0 << ", " << src1
               << ");\n";
}

void CodeGenTileLangAscendPto::TailScalarOpCodegen(const CallNode *op) {
  // args: tag(0) dst(1) src(2) scalar(3) validRow(4) validCol(5) physCol(6)
  // subs/divs are never rewritten by the pass, so only Adds/Muls/Maxs/Mins.
  static const std::unordered_map<std::string, std::string> kScalarIntr = {
      {"Adds", "TADDS"},
      {"Muls", "TMULS"},
      {"Maxs", "TMAXS"},
      {"Mins", "TMINS"}};
  const auto *tag_imm = op->args[0].as<StringImmNode>();
  ICHECK(tag_imm) << "tail_scalar: tag must be a string";
  auto it = kScalarIntr.find(tag_imm->value);
  ICHECK(it != kScalarIntr.end())
      << "Unsupported tail_scalar tag: " << tag_imm->value;

  std::string vrow = PrintExpr(op->args[4]);
  std::string vcol = PrintExpr(op->args[5]);
  ShapeInfo dst_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src_info = GetSliceInfo(op->args[2].as<CallNode>());
  std::string dst = CreateUbVariableDynamic(dst_info, vrow, vcol);
  std::string src = CreateUbVariableDynamic(src_info, vrow, vcol);

  DataType dtype0 = GetAccessPtrDtypePto(op->args[1].as<CallNode>());
  std::string scalar = PrintExpr(op->args[3]);
  if (op->args[3].dtype() != dtype0) {
    if (dtype0.is_float16()) {
      scalar = "float(" + scalar + ")";
    } else {
      scalar = dst_info.type + "(" + scalar + ")";
    }
  }

  this->PrintIndent();
  this->stream << it->second << "(" << dst << ", " << src << ", " << scalar
               << ");\n";
}

void CodeGenTileLangAscendPto::TailReduceOpCodegen(const CallNode *op) {
  // args: kind(0) out(1) src(2) [tmp(3)] dim(3/4) validRow(4/5)
  //       validCol(5/6) physCol(6/7) clear(7/8)
  ICHECK(op->args.size() == 8U || op->args.size() == 9U)
      << "tail_reduce expects 8 or 9 arguments";
  const bool has_tmp = op->args.size() == 9U;
  const size_t dim_index = has_tmp ? 4 : 3;
  const size_t valid_row_index = dim_index + 1;
  const size_t valid_col_index = dim_index + 2;
  const size_t clear_index = dim_index + 4;
  const auto *kind_imm = op->args[0].as<StringImmNode>();
  ICHECK(kind_imm) << "tail_reduce: kind must be a string";
  ICHECK(is_zero(op->args[dim_index]))
      << "PTO tail_reduce supports only column-wise (axis 0) reduction";
  ICHECK(!is_zero(op->args[clear_index]))
      << "PTO tail_reduce supports only clear=true";

  ReduceKind kind = ReduceKind::SUM;
  if (kind_imm->value == "reduce_sum") {
    kind = ReduceKind::SUM;
  } else if (kind_imm->value == "reduce_max") {
    kind = ReduceKind::MAX;
  } else if (kind_imm->value == "reduce_min") {
    kind = ReduceKind::MIN;
  } else {
    LOG(FATAL) << "Unsupported PTO tail_reduce kind: " << kind_imm->value;
  }

  // Bind runtime valid-region expressions before emitting any tile views.
  std::string valid_row = PrintExpr(op->args[valid_row_index]);
  std::string valid_col = PrintExpr(op->args[valid_col_index]);
  ShapeInfo dst_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src_info = GetSliceInfo(op->args[2].as<CallNode>());
  ICHECK_EQ(dst_info.type, src_info.type)
      << "PTO tail_reduce input and output dtypes must match";
  ICHECK_GT(src_info.row, 0);
  ICHECK_GT(src_info.col, 0);

  // The destination access may be a [1, N] slice of a larger allocation.
  // Normalize its tile view to the axis-0 reduce result shape while preserving
  // the slice address and offset computed by GetSliceInfo.
  ShapeInfo reduce_dst_info = dst_info;
  reduce_dst_info.row = 1;
  reduce_dst_info.col = src_info.col;
  reduce_dst_info.slice_row = 1;
  reduce_dst_info.slice_col = src_info.col;
  reduce_dst_info.slice_valid_row = 1;
  reduce_dst_info.slice_valid_col = src_info.col;
  reduce_dst_info.extent = src_info.col;
  reduce_dst_info.is_slice = true;

  std::string dst = CreateUbVariableDynamic(reduce_dst_info, "1", valid_col);
  std::string src = CreateUbVariableDynamic(src_info, valid_row, valid_col);
  std::string op_name = GetReduceOpName(kind, ReduceDirection::COL);

  this->PrintIndent();
  this->stream << op_name << "(" << dst << ", " << src << ");\n";
}

void CodeGenTileLangAscendPto::TailCompareOpCodegen(const CallNode *op,
                                                    bool scalar) {
  // args: dst(0) src0(1) src1/scalar(2) mode(3) validRow(4) validCol(5)
  //       physRow(6) physCol(7) storageCol(8)
  ICHECK_EQ(op->args.size(), 9U);
  std::string valid_row = PrintExpr(op->args[4]);
  std::string valid_col = PrintExpr(op->args[5]);
  std::string packed_col = "((" + valid_col + " + 7) / 8)";
  ShapeInfo src0_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo mask_info =
      GetCompareMaskInfo(op->args[0].as<CallNode>(), src0_info);
  std::string dst = CreateUbVariableDynamic(mask_info, valid_row, packed_col);
  std::string src0 = CreateUbVariableDynamic(src0_info, valid_row, valid_col);
  std::string mode = Downcast<StringImm>(op->args[3])->value;

  if (scalar) {
    DataType src_dtype = GetAccessPtrDtypePto(op->args[1].as<CallNode>());
    std::string scalar_value = PrintExpr(op->args[2]);
    if (op->args[2].dtype() != src_dtype)
      scalar_value = getType(src_dtype) + "(" + scalar_value + ")";
    this->PrintIndent();
    this->stream << kAscendPtoScope << "compare_scalar(" << dst << ", " << src0
                 << ", " << scalar_value << ", CmpMode::" << mode << ");\n";
  } else {
    ShapeInfo src1_info = GetSliceInfo(op->args[2].as<CallNode>());
    std::string src1 = CreateUbVariableDynamic(src1_info, valid_row, valid_col);
    this->PrintIndent();
    this->stream << kAscendPtoScope << "compare(" << dst << ", " << src0 << ", "
                 << src1 << ", CmpMode::" << mode << ");\n";
  }
  this->PrintIndent();
  this->stream << kAscendPtoScope << "clear_compare_tail_bits(" << dst << ", "
               << valid_row << ", " << valid_col << ");\n";
}

void CodeGenTileLangAscendPto::TailSelectOpCodegen(const CallNode *op) {
  // args: kind(0) dst(1) mask(2) src0(3) tmp(4) src1Type(5) src1(6)
  //       mode(7) validRow(8) validCol(9) physRow(10) physCol(11)
  //       storageCol(12)
  ICHECK_EQ(op->args.size(), 13U);
  std::string kind = Downcast<StringImm>(op->args[0])->value;
  std::string valid_row = PrintExpr(op->args[8]);
  std::string valid_col = PrintExpr(op->args[9]);
  std::string packed_col = "((" + valid_col + " + 7) / 8)";
  ShapeInfo dst_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src0_info = GetSliceInfo(op->args[3].as<CallNode>());
  ShapeInfo mask_info =
      GetCompareMaskInfo(op->args[2].as<CallNode>(), src0_info);
  std::string dst = CreateUbVariableDynamic(dst_info, valid_row, valid_col);
  std::string mask = CreateUbVariableDynamic(mask_info, valid_row, packed_col);
  std::string src0 = CreateUbVariableDynamic(src0_info, valid_row, valid_col);
  std::string tmp = PrintBufferOffset(op->args[4].as<CallNode>());
  if (kind == "Tensor") {
    ShapeInfo src1_info = GetSliceInfo(op->args[6].as<CallNode>());
    std::string src1 = CreateUbVariableDynamic(src1_info, valid_row, valid_col);
    this->PrintIndent();
    this->stream << "TSEL(" << dst << ", " << mask << ", " << src0 << ", "
                 << src1 << ", " << tmp << ");\n";
  } else {
    DataType dtype = GetAccessPtrDtypePto(op->args[3].as<CallNode>());
    std::string scalar = PrintExpr(op->args[6]);
    if (op->args[6].dtype() != dtype)
      scalar = getType(dtype) + "(" + scalar + ")";
    this->PrintIndent();
    this->stream << "TSELS(" << dst << ", " << mask << ", " << src0 << ", "
                 << tmp << ", " << scalar << ");\n";
  }
}

void CodeGenTileLangAscendPto::TailBroadcastOpCodegen(const CallNode *op) {
  // Original 2D broadcast args (with optional tmp), followed by four
  // output/input valid-rectangle expressions.
  ICHECK(op->args.size() == 12U || op->args.size() == 13U);
  const bool has_tmp = op->args[3].as<CallNode>() != nullptr;
  const size_t dim_index = has_tmp ? 4 : 3;
  const size_t shape_index = dim_index + 1;
  const size_t tail_index = op->args.size() - 4;
  bool row_broadcast = is_one(op->args[shape_index + 3]);
  ShapeInfo dst_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src_info = GetSliceInfo(op->args[2].as<CallNode>());
  std::string valid_row = PrintExpr(op->args[tail_index]);
  std::string valid_col = PrintExpr(op->args[tail_index + 1]);
  std::string src_valid_row = PrintExpr(op->args[tail_index + 2]);
  std::string src_valid_col = PrintExpr(op->args[tail_index + 3]);
  std::string dst = CreateUbVariableDynamic(dst_info, valid_row, valid_col);
  std::string src = GetTempVarName(src_info.ub_name);
  this->PrintIndent();
  if (row_broadcast) {
    // A narrow GM->UB TLOAD places each logical source row in its own 32-byte
    // block. Preserve that physical row pitch instead of reinterpreting the
    // allocation as a packed DN column.
    std::string src_rows = PrintExpr(op->args[shape_index + 2]);
    this->stream << kAscendPtoScope << "TileUbDataND<" << src_info.type << ", "
                 << src_rows << ", " << src_info.col << ", pto::DYNAMIC, 1> "
                 << src << "(" << src_valid_row << ");\n";
  } else {
    this->stream << kAscendPtoScope << "TileUbDataND<" << src_info.type << ", "
                 << src_info.row << ", " << src_info.col
                 << ", 1, pto::DYNAMIC> " << src << "(" << src_valid_col
                 << ");\n";
  }
  this->PrintIndent();
  this->stream << "TASSIGN(" << src << ", " << src_info.first_addr << " + "
               << src_info.offset << " * " << GetTypeLen(src_info.type)
               << ");\n";
  this->PrintIndent();
  this->stream << (row_broadcast ? "TROWEXPAND(" : "TCOLEXPAND(") << dst << ", "
               << src << ");\n";
}

void CodeGenTileLangAscendPto::ScalarOpCodegen(const CallNode *op,
                                               const std::string &op_name) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
               << PrintExpr(op->args[2]) << ");\n";
}

void CodeGenTileLangAscendPto::AxpyCodegen(const CallNode *op) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  auto scalar = PrintExpr(op->args[2]);

  DataType dtype0 = GetAccessPtrDtypePto(op->args[0].as<CallNode>());
  DataType scalar_dtype = op->args[2].dtype();
  if (scalar_dtype != dtype0) {
    if (dtype0.is_float16()) {
      scalar = "float(" + scalar + ")";
    } else {
      scalar = dst_shape_info.type + "(" + scalar + ")";
    }
  }

  bool use_slice = src_shape_info.is_slice || dst_shape_info.is_slice;
  std::string tpl_type = use_slice ? src_shape_info.type : dst_shape_info.type;
  int32_t tpl_row = use_slice ? src_shape_info.slice_row : dst_shape_info.row;
  int32_t tpl_col = use_slice ? src_shape_info.slice_col : dst_shape_info.col;

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << kAscendPtoScope << "axpy<" << tpl_type << ", " << tpl_row
               << ", " << tpl_col << ">(" << dst_name << ", " << src_name
               << ", " << scalar << ");\n";
}

void CodeGenTileLangAscendPto::BinaryVecClampMaxMinOpsCodegen(
    const CallNode *op, const std::string &op_name) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[1].as<CallNode>());

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  constexpr size_t kScalarIndex = 3;
  if (op->args[kScalarIndex].as<CallNode>()) {
    this->PrintIndent();
    auto var_name = PrintBufferOffset(op->args[kScalarIndex].as<CallNode>());
    std::string scalar_name = var_name + "_scalar";
    std::string index = PrintExpr(op->args[op->args.size() - 2]);
    this->stream << "auto " << scalar_name << "= " << var_name << ".GetValue("
                 << index << ");\n";
    this->PrintIndent();
    this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
                 << scalar_name << ");\n";
  } else {
    auto scalar = PrintExpr(op->args[op->args.size() - 2]);
    this->PrintIndent();
    this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
                 << scalar << ");\n";
  }
}

void CodeGenTileLangAscendPto::BinaryVecClampOpsCodegen(
    const CallNode *op, const std::string &op_name) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[1].as<CallNode>());

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  const bool min_is_tensor = op->args[op->args.size() - 3].as<CallNode>();
  const bool max_is_tensor = op->args[op->args.size() - 2].as<CallNode>();

  // --- Lower bound: max(src, min_val) ---
  if (min_is_tensor) {
    // Tile-to-tile TMAX — no broadcast needed.
    ShapeInfo min_shape_info =
        GetSliceInfo(op->args[op->args.size() - 3].as<CallNode>());
    std::string min_name = ResolveUbSliceName(min_shape_info);
    this->PrintIndent();
    this->stream << "TMAX(" << dst_name << ", " << src_name << ", " << min_name
                 << ");\n";
  } else {
    // Scalar lower bound: A2/A3 PTO TMAXS is not effective at runtime.
    // Materialize via TEXPANDS into an internal temp tile, then TMAX.
    auto scalar_min = PrintExpr(op->args[op->args.size() - 3]);
    bool use_slice = dst_shape_info.is_slice || src_shape_info.is_slice;
    int32_t row = use_slice ? dst_shape_info.slice_row : dst_shape_info.row;
    int32_t col = use_slice ? dst_shape_info.slice_col : dst_shape_info.col;
    std::string min_name =
        GetTempVarName(dst_shape_info.ub_name) + "_clamp_min";

    int32_t elem_bytes = GetTypeLen(dst_shape_info.type);
    int64_t tmp_buffer_size = static_cast<int64_t>(row) * col * elem_bytes;
    int64_t tmp_addr = max_ub_addr_;
    max_ub_addr_ += tmp_buffer_size;
    max_ub_addr_ =
        ((max_ub_addr_ + kUbAlignmentBytes - 1) / kUbAlignmentBytes) *
        kUbAlignmentBytes;

    this->PrintIndent();
    this->stream << kAscendPtoScope << "TileUbDataND<" << dst_shape_info.type
                 << ", " << row << ", " << col << "> " << min_name << ";\n";
    this->PrintIndent();
    this->stream << "TASSIGN(" << min_name << ", " << tmp_addr << ");\n";
    this->PrintIndent();
    this->stream << "TEXPANDS(" << min_name << ", " << scalar_min << ");\n";
    this->PrintIndent();
    this->stream << "TL_PIPE_V_BARRIER();\n";
    this->PrintIndent();
    this->stream << "TMAX(" << dst_name << ", " << src_name << ", " << min_name
                 << ");\n";
  }

  this->PrintIndent();
  this->stream << "TL_PIPE_V_BARRIER();\n";

  // --- Upper bound: min(dst, max_val) ---
  if (max_is_tensor) {
    ShapeInfo max_shape_info =
        GetSliceInfo(op->args[op->args.size() - 2].as<CallNode>());
    std::string max_name = ResolveUbSliceName(max_shape_info);
    this->PrintIndent();
    this->stream << "TMIN(" << dst_name << ", " << dst_name << ", " << max_name
                 << ");\n";
  } else {
    auto scalar_max = PrintExpr(op->args[op->args.size() - 2]);
    this->PrintIndent();
    this->stream << "TMINS(" << dst_name << ", " << dst_name << ", "
                 << scalar_max << ");\n";
  }
}
int64_t
CodeGenTileLangAscendPto::AllocActivationScratch(int64_t size_bytes,
                                                 const std::string &op_name) {
  // Reuse the shared slot when the request fits; activation scratch is only
  // live within a single op call, so successive calls never overlap.
  if (activation_scratch_size_ >= size_bytes) {
    return activation_scratch_addr_;
  }
  int64_t addr = max_ub_addr_;
  int64_t end = ((addr + size_bytes + kUbAlignmentMask) / kUbAlignmentBytes) *
                kUbAlignmentBytes;
  ICHECK(end <= kUbCapacityBytes)
      << "CodeGenTileLangAscendPto: " << op_name << " needs a " << size_bytes
      << "B internal scratch at UB offset " << addr
      << ", which exceeds the UB capacity " << kUbCapacityBytes
      << "B (planned buffers end at " << addr
      << "B). Reduce the tile size or the number of activation ops in this "
         "kernel.";
  activation_scratch_addr_ = addr;
  activation_scratch_size_ = size_bytes;
  max_ub_addr_ = end;
  return addr;
}

void CodeGenTileLangAscendPto::SigmoidCodegen(const CallNode *op,
                                              const std::string &op_name) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());

  bool use_slice = src_shape_info.is_slice || dst_shape_info.is_slice;
  int32_t tpl_row = use_slice ? dst_shape_info.slice_row : dst_shape_info.row;
  int32_t tpl_col = use_slice ? dst_shape_info.slice_col : dst_shape_info.col;

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);
  std::string tmp_name =
      GetTempVarName(dst_shape_info.ub_name) + "_sigmoid_tmp";

  int32_t elem_bytes = GetTypeLen(dst_shape_info.type);
  int64_t tmp_buffer_size = tpl_row * tpl_col * elem_bytes;
  // Shared, reusable scratch slot (see AllocActivationScratch).
  int64_t tmp_addr = AllocActivationScratch(tmp_buffer_size, op_name);

  this->PrintIndent();
  this->stream << "tl::ascend_pto::TileUbDataND<" << dst_shape_info.type << ", "
               << tpl_row << ", " << tpl_col << "> " << tmp_name << ";\n";
  this->PrintIndent();
  this->stream << "TASSIGN(" << tmp_name << ", " << tmp_addr << ");\n";
  this->PrintIndent();
  this->stream << kAscendPtoScope << op_name << "<" << dst_shape_info.type
               << ", " << tpl_row << ", " << tpl_col << ">(" << dst_name << ", "
               << src_name << ", " << tmp_name << ");\n";
}

void CodeGenTileLangAscendPto::SiluCodegen(const CallNode *op) {
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());

  bool use_slice = dst_shape_info.is_slice || src_shape_info.is_slice;
  int32_t row = use_slice ? dst_shape_info.slice_row : dst_shape_info.row;
  int32_t col = use_slice ? dst_shape_info.slice_col : dst_shape_info.col;

  std::string dst_name = ResolveUbSliceName(dst_shape_info);
  std::string src_name = ResolveUbSliceName(src_shape_info);

  // Storage overlap decides the path, not buffer names: T.reinterpretcast
  // gives two differently-named buffers the same address. Only take the
  // tmp-free fast path when the two accesses are provably disjoint: distinct
  // integer-constant addresses (the planner never overlaps simultaneously
  // live buffers). Equal, symbolic, or non-provably-disjoint addresses keep
  // the source-preserving scratch sequence.
  bool provably_disjoint = false;
  const auto *dst_addr = dst_shape_info.first_addr.as<IntImmNode>();
  const auto *src_addr = src_shape_info.first_addr.as<IntImmNode>();
  if (dst_addr != nullptr && src_addr != nullptr) {
    provably_disjoint = dst_addr->value != src_addr->value;
  }
  if (!provably_disjoint) {
    std::string tmp_name = GetTempVarName(dst_shape_info.ub_name) + "_silu_tmp";
    int32_t elem_bytes = GetTypeLen(dst_shape_info.type);
    int64_t tmp_buffer_size = row * col * elem_bytes;
    int64_t tmp_addr = AllocActivationScratch(tmp_buffer_size, "silu");

    this->PrintIndent();
    this->stream << "tl::ascend_pto::TileUbDataND<" << dst_shape_info.type
                 << ", " << row << ", " << col << "> " << tmp_name << ";\n";
    this->PrintIndent();
    this->stream << "TASSIGN(" << tmp_name << ", " << tmp_addr << ");\n";
    this->PrintIndent();
    this->stream << kAscendPtoScope << "TSILU<" << dst_shape_info.type << ", "
                 << row << ", " << col << ">(" << dst_name << ", " << src_name
                 << ", " << tmp_name << ");\n";
  } else {
    this->PrintIndent();
    this->stream << kAscendPtoScope << "TSiluNoAlias<" << dst_shape_info.type
                 << ", " << row << ", " << col << ">(" << dst_name << ", "
                 << src_name << ");\n";
  }
}

void CodeGenTileLangAscendPto::MulAddDstCodegen(const CallNode *op) {
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src1_shape_info = GetSliceInfo(op->args[2].as<CallNode>());

  bool use_slice = dst_shape_info.is_slice || src0_shape_info.is_slice ||
                   src1_shape_info.is_slice;
  int32_t row = use_slice ? dst_shape_info.slice_row : dst_shape_info.row;
  int32_t col = use_slice ? dst_shape_info.slice_col : dst_shape_info.col;

  std::string dst_name = ResolveUbSliceName(dst_shape_info);
  std::string src0_name = ResolveUbSliceName(src0_shape_info);
  std::string src1_name = ResolveUbSliceName(src1_shape_info);
  std::string tmp_name =
      GetTempVarName(dst_shape_info.ub_name) + "_muladddst_tmp";

  // Update max_ub_addr_ after allocating temporary buffer
  int32_t elem_bytes = GetTypeLen(dst_shape_info.type);
  int64_t tmp_buffer_size = row * col * elem_bytes;
  int64_t tmp_addr = max_ub_addr_; // Save original address before alignment
  max_ub_addr_ += tmp_buffer_size;
  // Align to 32-byte boundary
  max_ub_addr_ = ((max_ub_addr_ + kUbAlignmentBytes - 1) / kUbAlignmentBytes) *
                 kUbAlignmentBytes;

  this->PrintIndent();
  this->stream << "tl::ascend_pto::TileUbDataND<" << dst_shape_info.type << ", "
               << row << ", " << col << "> " << tmp_name << ";\n";
  this->PrintIndent();
  this->stream << "TASSIGN(" << tmp_name << ", " << tmp_addr << ");\n";
  this->PrintIndent();
  this->stream << kAscendPtoScope << "MulAddDst<" << dst_shape_info.type << ", "
               << row << ", " << col << ">(" << dst_name << ", " << src0_name
               << ", " << src1_name << ", " << tmp_name << ");\n";
}

void CodeGenTileLangAscendPto::CastCodegen(const CallNode *op,
                                           const std::string &op_type) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << "TCVT(" << dst_name << ", " << src_name << ", " << op_type
               << ");\n";
}

// Round is lowered through a single same-dtype TCVT. Two constraints follow
// from that lowering and are validated here instead of being silently
// violated:
//   1. Only float32 is accepted. A same-dtype float16 TCVT has no verified
//      semantics on hardware and previously produced garbage output.
//   2. count must equal the destination tile extent. TCVT carries no scalar
//      count operand, so a partial count cannot be represented and used to
//      be dropped silently.
void CodeGenTileLangAscendPto::RoundCodegen(const CallNode *op) {
  // Call layout is [dst, src, count] or [dst, src, tmp, count] when an
  // explicit tmp arena survives lowering (frontend inserts tmp at position
  // 2, see _call_intrin_with_optional_tmp).
  const auto *arg2_call = op->args[2].as<CallNode>();
  const bool has_tmp =
      arg2_call != nullptr && arg2_call->op.same_as(builtin::tvm_access_ptr());
  const PrimExpr count = has_tmp ? op->args[3] : op->args[2];

  const DataType dtype = GetAccessPtrDtypePto(op->args[1].as<CallNode>());
  ICHECK(dtype.is_float() && dtype.bits() == 32)
      << "PTO round only supports float32: same-dtype float16 TCVT has no "
      << "verified lowering, got " << dtype;

  const ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  const auto *count_imm = count.as<IntImmNode>();
  ICHECK(count_imm != nullptr)
      << "PTO round requires a static count, got dynamic expression: " << count;
  ICHECK_EQ(count_imm->value, dst_shape_info.extent)
      << "PTO round requires count == destination tile extent ("
      << dst_shape_info.extent << "), got " << count_imm->value
      << ": a single TCVT always processes the full tile. Use a destination "
      << "slice or the ascendc backend for partial-count round.";

  CastCodegen(op, "RoundMode::CAST_RINT");
}

void CodeGenTileLangAscendPto::ReinterpretCastCodegen(const CallNode *op) {
  ShapeInfo src_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());

  std::string src_name = ResolveUbSliceName(src_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  this->stream << "TRESHAPE(" << dst_name << ", " << src_name << ");\n";

  Var dst_var = Downcast<Var>(op->args[0].as<CallNode>()->args[1]);
  Var src_var = Downcast<Var>(op->args[1].as<CallNode>()->args[1]);
  if (buffer_address_map_.count(src_var)) {
    buffer_address_map_.Set(dst_var, buffer_address_map_.at(src_var));
  }
}

std::tuple<int, int, int, bool>
ExtractTemplateParamsForSliceBuffer(const std::string &op_name) {
  int second_param = 0;
  int third_param = 0;
  int forth_param = 0;
  size_t left = op_name.find('<');
  size_t right = op_name.find('>');

  if (left == std::string::npos || right == std::string::npos ||
      left >= right) {
    return std::make_tuple(second_param, third_param, forth_param, false);
  }

  std::string params_str = op_name.substr(left + 1, right - left - 1);
  std::vector<std::string> params;
  size_t start = 0;
  size_t comma = 0;
  while ((comma = params_str.find(',', start)) != std::string::npos) {
    std::string param = params_str.substr(start, comma - start);
    param.erase(0, param.find_first_not_of(" \t"));
    param.erase(param.find_last_not_of(" \t") + 1);
    params.push_back(param);
    start = comma + 1;
  }

  std::string last_param = params_str.substr(start);
  last_param.erase(0, last_param.find_first_not_of(" \t"));
  last_param.erase(last_param.find_last_not_of(" \t") + 1);
  params.push_back(last_param);

  if (params.size() >= 4) {
    try {
      second_param = std::stoi(params[1]);
      third_param = std::stoi(params[2]);
      forth_param = std::stoi(params[3]);
      return std::make_tuple(second_param, third_param, forth_param, true);
    } catch (const std::exception &e) {
      return std::make_tuple(second_param, third_param, forth_param, false);
    }
  } else {
    ICHECK(false) << "reduce params less than 4.";
  }
  return std::make_tuple(second_param, third_param, forth_param, false);
}

CodeGenTileLangAscendPto::ReduceOpInfo
CodeGenTileLangAscendPto::ParseReduceOpInfo(const std::string &op_name) {
  auto [slice_row, slice_col, direction_val, success] =
      ExtractTemplateParamsForSliceBuffer(op_name);

  ICHECK(success) << "ExtractTemplateParams failed";
  ICHECK(direction_val == -1 || direction_val == 0)
      << "Only row-wise (-1) or column-wise (0) reduce supported";

  ReduceOpInfo info;
  info.buffer_slice_row = slice_row;
  info.buffer_slice_col = slice_col;
  info.direction =
      (direction_val == -1) ? ReduceDirection::ROW : ReduceDirection::COL;

  if (op_name.find("reduce_sum") != std::string::npos) {
    info.kind = ReduceKind::SUM;
  } else if (op_name.find("reduce_max") != std::string::npos) {
    info.kind = ReduceKind::MAX;
  } else if (op_name.find("reduce_min") != std::string::npos) {
    info.kind = ReduceKind::MIN;
  } else {
    ICHECK(false) << "Unsupported reduce type: " << op_name;
  }

  return info;
}

std::string
CodeGenTileLangAscendPto::GetReduceOpName(ReduceKind kind,
                                          ReduceDirection direction) {
  static const std::unordered_map<
      ReduceKind, std::unordered_map<ReduceDirection, std::string>>
      kOpNames = {
          {ReduceKind::SUM,
           {{ReduceDirection::ROW, "TROWSUM"},
            {ReduceDirection::COL, "TCOLSUM"}}},
          {ReduceKind::MAX,
           {{ReduceDirection::ROW, "TROWMAX"},
            {ReduceDirection::COL, "TCOLMAX"}}},
          {ReduceKind::MIN,
           {{ReduceDirection::ROW, "TROWMIN"},
            {ReduceDirection::COL, "TCOLMIN"}}},
      };
  return kOpNames.at(kind).at(direction);
}

CodeGenTileLangAscendPto::ShapeInfo
CodeGenTileLangAscendPto::ReinterpretShapeInfo(const ShapeInfo &info,
                                               const std::string &type) {
  ShapeInfo result = info;
  const int old_type_bytes = GetTypeLen(info.type);
  const int new_type_bytes = GetTypeLen(type);
  const int64_t extent_bytes =
      static_cast<int64_t>(info.extent) * old_type_bytes;
  ICHECK_EQ(extent_bytes % new_type_bytes, 0)
      << "Tmp extent cannot be reinterpreted without changing its byte range.";
  result.extent = extent_bytes / new_type_bytes;

  if (old_type_bytes < new_type_bytes) {
    ICHECK_EQ(new_type_bytes % old_type_bytes, 0);
    result.offset = "(" + info.offset + " / " +
                    std::to_string(new_type_bytes / old_type_bytes) + ")";
  } else if (old_type_bytes > new_type_bytes) {
    ICHECK_EQ(old_type_bytes % new_type_bytes, 0);
    result.offset = "(" + info.offset + " * " +
                    std::to_string(old_type_bytes / new_type_bytes) + ")";
  }
  result.type = type;
  return result;
}

void CodeGenTileLangAscendPto::CodegenRowReduce(const ReduceOpInfo &op_info,
                                                const ShapeInfo &dst,
                                                const ShapeInfo &src,
                                                const ShapeInfo &tmp) {
  std::string op_name = GetReduceOpName(op_info.kind, ReduceDirection::ROW);
  std::string dst_name = dst.ub_name;
  std::string src_name = src.ub_name;

  // dst: ND -> DN
  dst_name = GetTempVarName(dst.ub_name);
  CreateUbVariableDN(dst_name, dst);

  if (src.is_slice) {
    src_name = GetTempVarName(src.ub_name);
    CreateUbVariableND(src_name, src);
  }

  ICHECK(dst.type == src.type)
      << "Row reduce input dtype must be consistent with the output dtype.";

  std::string temp_name = tmp.ub_name;
  if (src.type != tmp.type || tmp.is_slice) {
    temp_name = GetTempVarName(temp_name);
    int tmp_col = GetRowReduceTmpCol(src.slice_valid_col, src.type);
    ShapeInfo tmp_cast = ReinterpretShapeInfo(tmp, src.type);
    tmp_cast.row = src.slice_valid_row;
    tmp_cast.col = tmp_col;
    tmp_cast.slice_row = src.slice_valid_row;
    tmp_cast.slice_col = tmp_col;
    tmp_cast.slice_valid_row = src.slice_valid_row;
    tmp_cast.slice_valid_col = tmp_col;
    tmp_cast.is_slice = true;
    CreateUbVariableND(temp_name, tmp_cast);
  }

  // A float16 sum reduces natively in f16 precision (TROWSUM on half tiles),
  // which shows a visible accumulation error on random data (issue #754).
  // Widen to float32 instead -- TCVT -> TROWSUM<float> -> TCVT -- so the
  // reduction accumulates in float32 and rounds once at the end. The widened
  // source, the TROWSUM scratch and the float32 partial destination are
  // views over the injected workspace; its sizing rule covers the float32
  // layout for half inputs (EstimatePTOReduceWorkspaceBytes).
  if (op_info.kind == ReduceKind::SUM && src.type == "half") {
    const int32_t rows = src.slice_valid_row;
    const int32_t cols = src.slice_valid_col;

    // PTO tiles require the contiguous dimension to be 32-byte aligned:
    // a row-major (ND) tile aligns its column count, a column-major (DN)
    // tile its row count. The widened source therefore keeps the logical
    // column count only in its valid shape and pads the physical one.
    const int32_t src_phys_cols = GetValidShape(cols, "float");
    const int32_t src_f32_elems = rows * src_phys_cols;
    // TROWSUM scratch: same sizing rule as the native path, in float32
    // (already 32-byte aligned by GetRowReduceTmpCol).
    const int32_t tmp_f32_cols = GetRowReduceTmpCol(cols, "float");
    const int32_t tmp_f32_elems = rows * tmp_f32_cols;
    // The DN destination carries the row count in the DN template's Cols
    // slot, so the physical row count must itself stay 32-byte aligned.
    const int32_t dst_phys_rows = GetValidShape(rows, "float");
    // Workspace layout (float32 elements): [source | scratch | destination].
    const int32_t dst_f32_off = src_f32_elems + tmp_f32_elems;

    // Reinterpret the byte-typed workspace as float32; ReinterpretShapeInfo
    // converts both the extent and the offset to float32 element units.
    ShapeInfo ws = ReinterpretShapeInfo(tmp, "float");
    std::string f32_src_name = GetTempVarName(tmp.ub_name + "_f32_src");
    std::string f32_scratch_name = GetTempVarName(tmp.ub_name + "_f32_scratch");
    std::string f32_dst_name = GetTempVarName(tmp.ub_name + "_f32_dst");

    auto emit_subtile = [&](const std::string &name, int32_t off, int32_t nrows,
                            int32_t phys_cols, int32_t valid_cols,
                            bool is_dst = false) {
      ShapeInfo view = ws;
      view.ub_name = name;
      view.row = nrows;
      view.col = phys_cols;
      view.slice_row = nrows;
      view.slice_col = phys_cols;
      view.slice_valid_row = nrows;
      view.slice_valid_col = valid_cols;
      view.is_slice = false;
      if (off != 0) {
        view.offset = "(" + ws.offset + " + " + std::to_string(off) + ")";
      }
      if (is_dst) {
        // TROWSUM writes a DN (column-major) destination: ShapeInfo keeps
        // row=1 x col=phys_rows so the emitted DN template carries the row
        // count in its Cols slot, matching the native float32 row-reduce
        // layout. The valid row count stays logical.
        CreateUbVariableDN(name, view);
      } else {
        CreateUbVariableND(name, view);
      }
    };

    emit_subtile(f32_src_name, 0, rows, src_phys_cols, cols);
    emit_subtile(f32_scratch_name, src_f32_elems, rows, tmp_f32_cols,
                 tmp_f32_cols);
    emit_subtile(f32_dst_name, dst_f32_off, 1, dst_phys_rows, rows, true);

    this->PrintIndent();
    this->stream << "TCVT(" << f32_src_name << ", " << src_name
                 << ", RoundMode::CAST_NONE);\n";
    this->PrintIndent();
    this->stream << "TROWSUM(" << f32_dst_name << ", " << f32_src_name << ", "
                 << f32_scratch_name << ");\n";
    // The final narrow cast reads the DN float32 destination; writing into
    // a row-major (ND) half tile keeps both TCVT operands on supported
    // same-layout combinations (a DN-to-DN TCVT is not a verified path).
    // A sliced or synthetic destination (clear=False tmp output) has no
    // predeclared tile of its own, so declare an offset-carrying ND view
    // and narrow into that instead of the backing-buffer start.
    std::string narrow_dst_name = dst.ub_name;
    if (dst.is_slice) {
      narrow_dst_name = GetTempVarName(dst.ub_name + "_narrow");
      CreateUbVariableND(narrow_dst_name, dst);
    }
    this->PrintIndent();
    this->stream << "TCVT(" << narrow_dst_name << ", " << f32_dst_name
                 << ", RoundMode::CAST_RINT);\n";
    return;
  }

  this->PrintIndent();
  this->stream << op_name << "(" << dst_name << ", " << src_name << ", "
               << temp_name << ");\n";
}

void CodeGenTileLangAscendPto::CodegenColReduce(const ReduceOpInfo &op_info,
                                                const ShapeInfo &dst,
                                                const ShapeInfo &src,
                                                const ShapeInfo &tmp,
                                                bool has_tmp) {
  std::string op_name = GetReduceOpName(op_info.kind, ReduceDirection::COL);

  std::string dst_name = dst.ub_name;
  std::string src_name = src.ub_name;

  if (dst.is_slice) {
    dst_name = GetTempVarName(dst.ub_name);
    CreateUbVariableND(dst_name, dst);
  }

  if (src.is_slice) {
    src_name = GetTempVarName(src.ub_name);
    CreateUbVariableND(src_name, src);
  }

  // A float16 column sum reduces natively in f16 precision (TCOLSUM on half
  // tiles), which shows a visible accumulation error on random data (issue
  // #754). Widen to float32 instead -- TCVT -> TCOLSUM<float> -> TCVT --
  // with the widened source and the float32 partial destination as views
  // over an injected workspace.
  if (op_info.kind == ReduceKind::SUM && src.type == "half") {
    ICHECK(has_tmp) << "PTO float16 column reduce_sum expects an injected "
                       "workspace for the float32 widening";
    const int32_t rows = src.slice_valid_row;
    const int32_t cols = src.slice_valid_col;

    // PTO tiles require the contiguous dimension to be 32-byte aligned, so
    // the widened source pads its physical column count and keeps the
    // logical count in the valid shape only.
    const int32_t src_phys_cols = GetValidShape(cols, "float");
    const int32_t src_f32_elems = rows * src_phys_cols;
    // TCOLSUM writes a row-major destination whose column count must stay
    // 32-byte aligned in float32.
    const int32_t dst_f32_cols = GetValidShape(cols, "float");

    ShapeInfo ws = ReinterpretShapeInfo(tmp, "float");
    std::string f32_src_name = GetTempVarName(tmp.ub_name + "_f32_src");
    std::string f32_dst_name = GetTempVarName(tmp.ub_name + "_f32_dst");

    auto emit_col_subtile = [&](const std::string &name, int32_t off,
                                int32_t nrows, int32_t phys_cols,
                                int32_t valid_cols) {
      ShapeInfo view = ws;
      view.ub_name = name;
      view.row = nrows;
      view.col = phys_cols;
      view.slice_row = nrows;
      view.slice_col = phys_cols;
      view.slice_valid_row = nrows;
      view.slice_valid_col = valid_cols;
      view.is_slice = false;
      if (off != 0) {
        view.offset = "(" + ws.offset + " + " + std::to_string(off) + ")";
      }
      CreateUbVariableND(name, view);
    };

    emit_col_subtile(f32_src_name, 0, rows, src_phys_cols, cols);
    emit_col_subtile(f32_dst_name, src_f32_elems, 1, dst_f32_cols, cols);

    this->PrintIndent();
    this->stream << "TCVT(" << f32_src_name << ", " << src_name
                 << ", RoundMode::CAST_NONE);\n";
    this->PrintIndent();
    this->stream << "TCOLSUM(" << f32_dst_name << ", " << f32_src_name
                 << ");\n";
    // The narrow cast reads the row-major float32 destination into the ND
    // half tile; a DN-to-DN TCVT is not a verified path. A sliced or
    // synthetic destination (clear=False tmp output) has no predeclared
    // tile, but the slice view declared above (dst_name) carries its
    // offset, so narrow into that.
    this->PrintIndent();
    this->stream << "TCVT(" << dst_name << ", " << f32_dst_name
                 << ", RoundMode::CAST_RINT);\n";
    return;
  }

  this->PrintIndent();
  this->stream << op_name << "(" << dst_name << ", " << src_name << ");\n";
}

std::string CodeGenTileLangAscendPto::ResolveColReduceTmpName(
    const ShapeInfo &dst, const ShapeInfo &src, const ShapeInfo &tmp) {
  // TCOLSUM requires src, dst and tmp to expose the same element type. The
  // injected scratch buffer is commonly byte-typed, so bind an aligned typed
  // view over the same storage when needed.
  ICHECK_EQ(dst.type, src.type)
      << "Reduce_sum input dtype must be consistent with the output dtype.";
  if (dst.type == tmp.type && !tmp.is_slice)
    return tmp.ub_name;

  std::string temp_name = GetTempVarName(tmp.ub_name);
  ShapeInfo tmp_cast = ReinterpretShapeInfo(tmp, dst.type);
  int tmp_col = tmp_cast.extent;
  tmp_col = GetValidShape(tmp_col, dst.type);
  tmp_cast.row = 1;
  tmp_cast.col = tmp_col;
  tmp_cast.slice_row = 1;
  tmp_cast.slice_col = tmp_col;
  tmp_cast.slice_valid_row = 1;
  tmp_cast.slice_valid_col = tmp_col;
  tmp_cast.is_slice = true;
  CreateUbVariableND(temp_name, tmp_cast);
  return temp_name;
}

void CodeGenTileLangAscendPto::ReduceOpCodegen(const CallNode *op) {
  std::string op_name_str = Downcast<StringImm>(op->args[0])->value;

  ReduceOpInfo op_info = ParseReduceOpInfo(op_name_str);
  // A narrow reduce may carry a trailing physical row width after `clear`. PTO
  // tiles keep a strided view, so the width is not needed here -- just skip
  // past it to find `clear`.
  int clear_idx = static_cast<int>(op->args.size()) - 1;
  if (clear_idx > 0 && !op->args[clear_idx].dtype().is_bool() &&
      op->args[clear_idx].as<IntImmNode>()) {
    clear_idx--;
  }
  bool clear = ParseConstBoolArg(op->args[clear_idx], true);
  ShapeInfo dst = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo src = GetSliceInfo(op->args[2].as<CallNode>());
  bool is_slice = src.slice_valid_row != op_info.buffer_slice_row ||
                  src.slice_valid_col != op_info.buffer_slice_col;
  // Slice inputs carry the physical UB window, while the encoded reduce op
  // captures the logical real_shape. Override only the logical valid shape;
  // the BufferRegion address must remain unchanged.
  if (is_slice) {
    src.slice_valid_row = op_info.buffer_slice_row;
    src.slice_valid_col = op_info.buffer_slice_col;
    src.is_slice = true;
  }

  auto emit_merge = [&](const ShapeInfo &reduce_dst) {
    std::string dst_name = dst.ub_name;
    if (dst.is_slice) {
      dst_name = GetTempVarName(dst.ub_name);
      CreateUbVariableND(dst_name, dst);
    }

    std::string reduce_dst_name = GetTempVarName(reduce_dst.ub_name);
    CreateUbVariableND(reduce_dst_name, reduce_dst);

    // The merge reads what the reduce just wrote into the tmp output view.
    // A same-pipe V dependency is not ordered on its own (the native paths
    // only worked by accident through barriers buried inside TROWSUM), so
    // fence the pipe before the merge instruction reads the view.
    this->PrintIndent();
    this->stream << "pipe_barrier(PIPE_V);\n";
    this->PrintIndent();
    this->stream << GetReduceMergeOpName(op_info.kind) << "(" << dst_name
                 << ", " << dst_name << ", " << reduce_dst_name << ");\n";
  };

  auto build_reduce_tmp_dst = [&](const ShapeInfo &tmp_dst_raw) {
    ShapeInfo tmp_dst = dst;
    ShapeInfo typed_raw = ReinterpretShapeInfo(tmp_dst_raw, dst.type);
    tmp_dst.first_addr = typed_raw.first_addr;
    tmp_dst.offset = typed_raw.offset;
    tmp_dst.extent = typed_raw.extent;
    tmp_dst.type = typed_raw.type;
    tmp_dst.ub_name = GetTempVarName(dst.ub_name + "_reduce_out");
    // This buffer is a synthetic raw-byte tmp allocation rather than a
    // predeclared UB tile object, so PTO always needs an explicit view before
    // using it as a reduce destination.
    tmp_dst.is_slice = true;
    return tmp_dst;
  };

  if (!clear) {
    const bool is_row = op_info.direction == ReduceDirection::ROW;
    // tmp operand layout: [main tmp?] [output tmp]. A row reduce always
    // carries a main tmp (TROWSUM scratch), and a float16 column sum has
    // one injected for the float32 widening as well, so the output view
    // only sits at args[3] when no main view precedes it.
    const size_t tmp_count = clear_idx - 3;
    const size_t output_tmp_index = tmp_count >= 2 ? 4 : 3;
    ICHECK_GT(clear_idx, output_tmp_index)
        << "PTO reduce(clear=False) expects an injected temporary output "
           "buffer.";
    ShapeInfo tmp_dst_raw =
        GetSliceInfo(op->args[output_tmp_index].as<CallNode>());
    ShapeInfo tmp_dst = build_reduce_tmp_dst(tmp_dst_raw);
    if (is_row) {
      ICHECK(op->args[3].as<CallNode>())
          << "PTO row reduce expects a main tmp buffer.";
      ShapeInfo tmp = GetSliceInfo(op->args[3].as<CallNode>());
      CodegenRowReduce(op_info, tmp_dst, src, tmp);
    } else if (tmp_count >= 2) {
      // A float16 column sum: args[3] is the widening main workspace and
      // args[4] the clear=False output view.
      ShapeInfo main_tmp = GetSliceInfo(op->args[3].as<CallNode>());
      CodegenColReduce(op_info, tmp_dst, src, main_tmp, true);
    } else {
      CodegenColReduce(op_info, tmp_dst, src, src, false);
    }
    emit_merge(tmp_dst);
    return;
  }

  if (op_info.direction == ReduceDirection::ROW) {
    ICHECK_GT(clear_idx, 3) << "PTO row reduce expects a main tmp buffer.";
    ShapeInfo tmp = GetSliceInfo(op->args[3].as<CallNode>());
    if (is_slice) {
      dst.slice_valid_col = op_info.buffer_slice_row;
    }
    CodegenRowReduce(op_info, dst, src, tmp);
  } else {
    if (is_slice) {
      dst.slice_valid_col = op_info.buffer_slice_col;
    }
    // A float16 column sum has an injected workspace (float32 widening);
    // every other column reduce is workspace-free.
    const bool col_has_tmp =
        (clear_idx > 3) && op->args[3].as<CallNode>() &&
        op->args[3].as<CallNode>()->op.same_as(builtin::tvm_access_ptr());
    ShapeInfo col_tmp = src;
    if (col_has_tmp) {
      col_tmp = GetSliceInfo(op->args[3].as<CallNode>());
    }
    CodegenColReduce(op_info, dst, src, col_tmp, col_has_tmp);
  }
}

void CodeGenTileLangAscendPto::VisitStmt_(const AttrStmtNode *op) {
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
      this->stream << "auto " << current_block_id << " = get_block_idx();\n";
      this->PrintIndent();
      stream << "set_ffts_base_addr(ffts_Addr);\n\n";

      // Emit TPipe declarations AFTER ffts is initialized
      // (TPipe constructor calls ffts_cross_core_sync which requires FFTS)
      this->PrintPipeDeclarations(current_block_id);

      this->core_num_ = PrintExpr(op->value);
    } else if (iv->thread_tag == "blockIdx.y" && iv->var->name_hint != "_") {
      this->vec_id_ = AllocVarID(iv->var.get());
      this->PrintIndent();
      auto current_vec_id = this->vec_id_;
      this->stream << "auto " << current_vec_id << " = get_subblockid();\n";
    } else if (iv->thread_tag == "threadIdx.x") {
      this->vec_id_ = AllocVarID(iv->var.get());
      this->PrintIndent();
      auto current_vec_id = this->vec_id_;
      this->stream << "auto " << current_vec_id << " = get_subblockid();\n";
    }
    this->VisitStmt(op->body);
    return;
  } else if (op->attr_key == "resource_scope") { // other core
    auto resource_id = Downcast<IntImm>(op->value)->value;
    auto resource_name = resource_id == 0 ? "CUBE" : "VEC";
    std::string arch_name = (this->platform_ == "A5") ? "C310" : "C220";

    stream << "#if defined(__DAV_" << arch_name << "_" << resource_name
           << "__)\n";
    if (resource_name == "VEC") {
      this->PrintIndent();
      stream << "  set_mask_norm();\n";
      this->PrintIndent();
      stream << "  set_vector_mask(-1, -1);\n";
    }

    std::string old_scope = this->current_resource_scope_;
    this->current_resource_scope_ = resource_name;

    int func_scope = this->BeginScope();
    this->VisitStmt(op->body);
    this->EndScope(func_scope);
    stream << "#endif\n";

    this->current_resource_scope_ = old_scope;
    return;
  }
  CodeGenC::VisitStmt_(op);
}

const std::unordered_map<std::string, std::string> scope_to_tile = {
    {"wmma.matrix_a", kAscendPtoScope + "TileMatL0A"},
    {"wmma.matrix_b", kAscendPtoScope + "TileMatL0B"},
    {"wmma.accumulator", "TileAcc"},
    {"shared.l1", kAscendPtoScope + "TileMatL1"},
    {"shared.ub", kAscendPtoScope + "TileUbDataND"},
};

void CodeGenTileLangAscendPto::AllocateLocalVar(const AllocateNode *op,
                                                std::string &vid,
                                                std::string dtype) {
  PrimExpr init = tir::make_const(op->dtype, 0);

  auto init_it = op->annotations.find(tl::attr::kLocalVarInit);
  if (init_it != op->annotations.end()) {
    PrimExpr user_init = Downcast<PrimExpr>((*init_it).second);
    if (user_init.dtype().is_bool()) {
      dtype = "bool";
    } else if (!user_init.dtype().is_void() && user_init.dtype() != op->dtype) {
      user_init = tir::Cast(op->dtype, user_init);
      dtype = getType(user_init.dtype());
    }
    init = user_init;
  }
  this->PrintIndent();
  stream << dtype + " " << vid << " = " << PrintExpr(init) << ";\n";
}

void CodeGenTileLangAscendPto::VisitStmt_(const AllocateNode *op) {
  ICHECK(!is_zero(op->condition)) << "Allocation condition must not be zero.";

  // 1. Extract basic allocation info
  std::string vid = AllocVarID(op->buffer_var.get()); // var_name
  std::string type = getType(op->dtype);
  std::string scope = GetPtrStorageScope(op->buffer_var);
  buffer_dtypes_[op->buffer_var.get()] = op->dtype;

  // 2. Determine the corresponding PTO Tile class name
  // handle T.var
  if (scope == "local.var") {
    AllocateLocalVar(op, vid, type);

    this->PrintStmt(op->body);
    return;
  }

  ICHECK(scope_to_tile.count(scope))
      << "Unsupported storage scope for PTO allocation: " << scope
      << ", variable: " << op->buffer_var->name_hint;
  std::string op_name = scope_to_tile.at(scope);

  // 3. Retrieve and validate the 4D physical layout [M, N, Valid_M, Valid_N]
  ICHECK(buffer_shapess_.count(op->buffer_var))
      << "Buffer shape not found for variable: " << op->buffer_var->name_hint;
  const auto &shape = buffer_shapess_.at(op->buffer_var);

  ICHECK(shape.size() == 4)
      << "Expected a 4D shape [M, N, Valid_M, Valid_N] for PTO, but got "
      << shape.size() << "D for " << op->buffer_var->name_hint;
  const auto &M = shape[0];
  const auto &N = shape[1];
  const auto &valid_M = shape[2];
  const auto &valid_N = shape[3];

  // Print the Tile object declaration
  this->PrintIndent();
  stream << op_name << "<" << type << ", " << M << ", " << N << ", " << valid_M
         << ", " << valid_N << "> " << vid << ";\n";

  // address_map, use name_hint as key
  Map<String, PrimExpr> address_map_name_hint;
  for (const auto &[var, address] : address_map_) {
    address_map_name_hint.Set(var->name_hint, address);
  }

  // 4. Resolve the target physical memory address
  PrimExpr target_address;
  if (address_map_name_hint.count(op->buffer_var->name_hint)) {
    target_address = address_map_name_hint.at(op->buffer_var->name_hint);
  } else {
    PrimExpr current_offset =
        address_offset_.Get(String(scope)).value_or(Integer(0));
    target_address = current_offset;

    int64_t alloc_bytes = op->ConstantAllocationSize() * op->dtype.bytes();
    address_offset_.Set(String(scope), current_offset + Integer(alloc_bytes));
  }
  buffer_address_map_.Set(op->buffer_var, target_address);

  // Track max UB end address for internal scratch buffer allocation
  if (scope == "shared.ub") {
    if (auto *addr_int = target_address.as<IntImmNode>()) {
      int64_t size = op->ConstantAllocationSize() * op->dtype.bytes();
      int64_t end_addr = addr_int->value + size;
      end_addr = ((end_addr + kUbAlignmentMask) / kUbAlignmentBytes) *
                 kUbAlignmentBytes;
      if (end_addr > max_ub_addr_)
        max_ub_addr_ = end_addr;
    }
  }

  // Print the address assignment (TASSIGN)
  this->PrintIndent();
  stream << "TASSIGN(" << vid << ", " << PrintExpr(target_address) << ");\n";

  this->PrintStmt(op->body);
}

inline void PrintConst(const FloatImmNode *op, std::ostream &os,
                       CodeGenTileLangAscendPto *p) { // NOLINT(*)
  // Type code is kBFloat
  if (op->dtype.is_bfloat16()) {
    os << "bfloat16_t";
    os << '(' << std::scientific << op->value << 'f' << ')';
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
    os << "half" << '(';
    FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    break;
  }
  default:
    LOG(FATAL) << "Bad bit-width for float: " << op->dtype << "\n";
  }
}

void CodeGenTileLangAscendPto::VisitExpr_(const FloatImmNode *op,
                                          std::ostream &os) { // NOLINT(*)
  PrintConst(op, os, this);
}

void CodeGenTileLangAscendPto::PreFunctionBody(const PrimFunc &f) {
  int func_scope = this->BeginScope();
  // this->PrintIndent();

  ICHECK(this->para_.size() % 3 == 0)
      << "CodeGenTileLangAscendPto: parameters should be in pairs of (var, "
         "handle, dtype, shape0, shape1)";

  for (size_t i = 0; i < this->para_.size(); i += 3) {
    copy_base_addr_map_.Set(String(this->para_[i + 1]), String(this->para_[i]));
  }

  this->EndScope(func_scope);
}

void CodeGenTileLangAscendPto::VisitExpr_(const SelectNode *op,
                                          std::ostream &os) {
  auto condition = PrintExpr(op->condition);
  auto true_value = PrintExpr(op->true_value);
  auto false_value = PrintExpr(op->false_value);

  os << "(" << condition << " ? "
     << "" << true_value << " : " << false_value << ")";
}

static void ProcessHostInput(std::ostream &os,
                             std::vector<std::string> &arg_names,
                             std::vector<const tir::VarNode *> &shape_vars,
                             bool add_args = true) {
  for (auto shape_var : shape_vars) {
    os << ", "
       << "int64_t " << shape_var->name_hint;
    if (add_args) {
      arg_names.push_back(shape_var->name_hint);
    }
  }
}

void CodeGenTileLangAscendPto::CallTilingInput(
    std::ostream &os, std::string func_name,
    std::vector<std::string> &tiling_args,
    std::vector<const tir::VarNode *> &shape_vars) {}

void CodeGenTileLangAscendPto::ProcessTilingInput(
    std::ostream &os, std::string func_name,
    std::vector<std::string> &tiling_args,
    std::vector<const tir::VarNode *> &shape_vars) {}

void CodeGenTileLangAscendPto::PrintHostFunc(
    const PrimFunc &f, const std::string &name, std::ostringstream &os,
    std::string &core, std::vector<const tir::VarNode *> &shape_vars) {
  std::vector<std::string> tiling_args; // reserved for future tiling support
  std::vector<std::string> arg_names;
  for (size_t i = 0; i < f->params.size(); ++i) {
    auto v = f->params[i];
    arg_names.push_back(v->name_hint);
  }
  for (auto shape_var : shape_vars) {
    arg_names.push_back(shape_var->name_hint);
  }

  // call kernel directly (no launch_kernel wrapper)
  os << "extern \"C\" void call(";
  for (size_t i = 0; i < f->params.size(); ++i) { // params
    auto v = f->params[i];
    if (i != 0) {
      os << ", ";
    }
    if (v.dtype() == DataType::Handle()) {
      os << "uint8_t *" << v->name_hint;
    } else {
      os << getType(v.dtype()) << " " << v->name_hint;
    }
  }
  ProcessHostInput(os, arg_names, shape_vars, false);
  int func_scope = this->BeginScope();
  os << ", void *stream)\n{\n  ";
  os << "  uint32_t fftsLen{0};\n  ";
  os << "  uint64_t fftsAddr{0};\n  ";
  os << "  rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);\n";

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
        if (v.dtype() == DataType::Handle() &&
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
  os << "  " << name << "<<<" << core << ", nullptr, stream>>>(";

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
    os << ", fftsAddr, paramSizeInfo);\n}\n";
  } else {
    os << ", fftsAddr);\n}\n";
  }
  this->EndScope(func_scope);
}

void CodeGenTileLangAscendPto::AddFunction(const GlobalVar &gvar,
                                           const PrimFunc &f) {
  CodeGenC::DeclareFunction(gvar, f);
  // clear previous generated state.
  this->InitFuncState(f);
  buffer_dtypes_.clear();
  for (const auto &entry : f->buffer_map) {
    buffer_dtypes_[entry.second->data.get()] = entry.second->dtype;
  }

  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);

  address_map_ = f->GetAttr<Map<Var, PrimExpr>>("address_map")
                     .value_or(Map<Var, PrimExpr>());
  use_swizzle_ = f->GetAttr<Bool>("use_swizzle").value_or(Bool(false));
  enable_exception_dump_ =
      tvm::transform::PassContext::Current()
          ->GetConfig<Bool>(tvm::tl::kAscendExceptionDump, Bool(false))
          .value();
  // tiling_map_ = f->GetAttr<Map<Var,
  // PrimExpr>>("tiling_map").value_or(Map<Var, PrimExpr>());
  buffer_shapess_ =
      f->GetAttr<Map<Var, Array<PrimExpr>>>(tvm::tl::kLogicBufferShapes)
          .value_or(Map<Var, Array<PrimExpr>>());
  buffer_row_strides_ =
      f->GetAttr<Map<Var, PrimExpr>>(tvm::tl::kLogicRowStrides)
          .value_or(Map<Var, PrimExpr>());
  buffer_versions_ = f->GetAttr<Map<Var, PrimExpr>>("buffer_versions")
                         .value_or(Map<Var, PrimExpr>());
  var_sequence_ = f->GetAttr<Array<Var>>("var_sequence").value_or(Array<Var>());
  ICHECK(global_symbol.defined())
      << "CodeGenC: Expect PrimFunc to have the global_symbol attribute";
  this->PrintFuncPrefix(stream);
  this->stream << "extern \"C\" __global__ AICORE ";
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
        ShapeVarCollector collector;
        collector(buffer->shape[j]);
        for (auto shape_var : collector.vars) {
          if (std::find(shape_vars.begin(), shape_vars.end(), shape_var) ==
              shape_vars.end()) {
            (void)AllocVarID(shape_var);
            shape_vars.push_back(shape_var);
          }
        }
      }
    }

    if (i != 0)
      stream << ", ";
    if (v.dtype().is_handle()) {
      auto real_v = f->buffer_map[v]->data;
      this->para_.push_back(vid);
      this->para_.push_back(AllocVarID(real_v.get()));
      this->para_.push_back(getType(f->buffer_map[v]->dtype));
      Array<String> copy_tmp_shape = {};
      String shape_type = "static";
      for (size_t k = 0; k < f->buffer_map[v]->shape.size(); k++) {
        std::string shape_info = PrintExpr(f->buffer_map[v]->shape[k]);
        copy_tmp_shape.push_back(shape_info);
        if (shape_info[0] < '1' || shape_info[0] > '9')
          shape_type = "dynamic";
      }
      global_tensor gt = {shape_type, String(getType(f->buffer_map[v]->dtype)),
                          copy_tmp_shape};
      global_tensor_template[String(vid)] = gt;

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
      stream << " " << vid;
    }
    if (v.dtype() == DataType::Handle()) {
      stream << "__gm__ uint8_t *" << vid << "_raw";
    }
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

  if (enable_exception_dump_) {
    stream << ", uint64_t ffts_Addr, ParamSizeInfo paramSizeInfo) {\n";
    stream << "  (void)paramSizeInfo;\n";
  } else {
    stream << ", uint64_t ffts_Addr) {\n";
  }
  for (size_t i = 0; i < f->params.size(); ++i) {
    tir::Var v = f->params[i];
    if (v.dtype() == DataType::Handle()) {
      std::string vid = GetVarID(v.get());
      stream << "  __gm__ " << getType(f->buffer_map[v]->dtype) << " *" << vid
             << " = reinterpret_cast<__gm__ "
             << getType(f->buffer_map[v]->dtype) << " *>(" << vid << "_raw);\n";
    }
  }
  this->PreFunctionBody(f);
  int func_scope = this->BeginScope();

  this->PreScanPipes(f);

  this->PrintStmt(f->body);
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";

  PrintHostFunc(f, func_name, stream, this->core_num_, shape_vars);
}

void CodeGenTileLangAscendPto::PrintPipeDeclarations(
    const std::string &block_id) {
  if (!pipe_registry_.empty()) {
    for (const auto &[flag_id, info] : pipe_registry_) {
      this->PrintIndent();
      this->stream << "using " << info.pipe_type_name << " = TPipe<"
                   << info.flag_id << ", " << info.dir_full << ", "
                   << info.slot_size << ", " << info.slot_num << ">;\n";
      this->PrintIndent();
      this->stream << info.pipe_type_name << " " << info.pipe_id << "("
                   << WorkspaceHandleExpr(info, block_id) << ", "
                   << info.c2v_buf << ", " << info.v2c_buf << ");\n";
    }
  }
}

void CodeGenTileLangAscendPto::AutoBarrierCodegen(const CallNode *op) {
  this->PrintIndent();
  std::string pipeline = "PIPE_ALL";
  if (op->args.size() >= 1) {
    if (auto pipeline_imm = op->args[0].as<StringImmNode>()) {
      pipeline = pipeline_imm->value;
    }
  }
  this->stream << "pipe_barrier(" << pipeline << ");\n";
}

void CodeGenTileLangAscendPto::AutoFlagOpCodegen(const CallNode *op,
                                                 std::string op_name) {
  this->PrintIndent();

  std::string event_type;
  if (auto pipeline_imm = op->args[0].as<StringImmNode>()) {
    event_type = pipeline_imm->value;
  } else {
    LOG(FATAL) << "Expected StringImm for event_type";
    return;
  }

  size_t pos = event_type.find('_');

  if (pos == 0 || pos == event_type.length() - 1) {
    LOG(FATAL) << "Invalid event_type format: " << event_type;
    return;
  }
  std::string src = event_type.substr(0, pos);
  std::string dst = event_type.substr(pos + 1);

  auto event_id = PrintExpr(op->args[1]);
  this->stream << op_name << "(PIPE_" << src << ", "
               << "PIPE_" << dst << ", "
               << "EVENT_ID" << event_id << ");\n";
}

void CodeGenTileLangAscendPto::SelectCodegen(const CallNode *op) {
  ShapeInfo src0_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo dst_shape_info = GetSliceInfo(op->args[0].as<CallNode>());
  ShapeInfo mask_shape_info =
      GetCompareMaskInfo(op->args[1].as<CallNode>(), src0_shape_info);

  std::string mask_name = ResolveUbSliceName(mask_shape_info);
  ShapeInfo temp_shape_info = GetSliceInfo(op->args[3].as<CallNode>());
  std::string temp_name = ResolveUbSliceName(temp_shape_info);
  std::string src1_name;
  std::string op_name;

  int src1_type = std::stoi(PrintExpr(op->args[4]));
  if (src1_type == kSelectTensorSrc) {
    ShapeInfo src1_shape_info = GetSliceInfo(op->args[5].as<CallNode>());
    src1_name = ResolveUbSliceName(src1_shape_info);
    op_name = "TSEL";
  } else if (src1_type == kSelectScalarSrc) {
    src1_name = PrintExpr(op->args[5]);
    op_name = "TSELS";
  } else {
    LOG(FATAL) << "CodeGenAscendPto: Select currently only supports "
                  "tensor mode (2) or scalar mode (1). "
               << "Got type=" << src1_type;
  }

  std::string src0_name = ResolveUbSliceName(src0_shape_info);
  std::string dst_name = ResolveUbSliceName(dst_shape_info);

  this->PrintIndent();
  if (op_name == "TSEL") {
    this->stream << op_name << "(" << dst_name << ", " << mask_name << ", "
                 << src0_name << ", " << src1_name << ", " << temp_name
                 << ");\n";
  } else {
    this->stream << op_name << "(" << dst_name << ", " << mask_name << ", "
                 << src0_name << ", " << temp_name << ", " << src1_name
                 << ");\n";
  }
}

void CodeGenTileLangAscendPto::MmaCodegen(const CallNode *op) {
  auto k = PrintExpr(op->args[5]);

  // mma<..., M, N> -> mma<..., M, N, K>
  std::string s = Downcast<StringImm>(op->args[0])->value;
  auto pos = s.rfind('>');
  if (pos != std::string::npos) {
    s.insert(pos, ", " + k);
  }
  std::string op_name = kAscendPtoScope + s;

  ShapeInfo a_shape_info = GetSliceInfo(op->args[1].as<CallNode>());
  ShapeInfo b_shape_info = GetSliceInfo(op->args[2].as<CallNode>());
  ShapeInfo c_shape_info = GetSliceInfo(op->args[3].as<CallNode>());

  std::string a_name =
      ResolveCubeSliceName(a_shape_info, kAscendPtoScope + "TileMatL0A");
  std::string b_name =
      ResolveCubeSliceName(b_shape_info, kAscendPtoScope + "TileMatL0B");
  std::string c_name = ResolveCubeSliceName(c_shape_info, "TileAcc");

  this->PrintIndent();
  this->stream << op_name << "(" << a_name << ", " << b_name << ", " << c_name
               << ", " << PrintExpr(op->args[4]) << ");\n";
}

} // namespace codegen
} // namespace tvm
