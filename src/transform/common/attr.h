// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file attr.h
 * \brief Check attributes of the IR
 */

namespace tvm {
namespace tl {

constexpr const char *MainBlockName = "tilelang_root";

constexpr const char *tilelang_is_cpu_kernel_frame =
    "tilelang.is_cpu_kernel_frame";

constexpr const char *tilelang_is_npu_kernel_frame =
    "tilelang.is_npu_kernel_frame";

constexpr const char *tilelang_is_npu_kernel_frame_dev_mode =
    "tilelang.is_npu_kernel_frame_dev_mode";

constexpr const char *cv_1_1 = "cv_1_1";

constexpr const char *cv_1_2 = "cv_1_2";

constexpr const char *kInitialBufferShapes = "initial_buffer_shapes";

constexpr const char *kLogicBufferShapes = "logic_buffer_shapes";

// Per-buffer row stride of the access-offset coordinates (the explicit
// buffer stride over the row dim, empty for the default compact layout).
// Recorded before any lowering and carried to the codegen so the
// logical-to-physical row-pitch translation can be applied exactly once.
constexpr const char *kInitialRowStrides = "initial_row_strides";

constexpr const char *kLogicRowStrides = "logic_row_strides";

} // namespace tl
} // namespace tvm
