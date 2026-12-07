// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.
//
// m300_common.h - Vector/DMA templates for dav-m300 (Ascend 310B).
// Keeps the 310B path independent of Catlass (Arch::AtlasA2) and shmem so it
// compiles under `bisheng --cce-aicore-arch=dav-m300 -xcce`.
#pragma once

#include <runtime/rt_ffts.h>

#include <type_traits>

#include "acl/acl.h"
#include "kernel_operator.h"

using namespace AscendC;

// Stub namespace for `using namespace Catlass;` emitted by
// CodeGenTileLangAscend::Finish().
namespace Catlass {}

#define CUDART_INF_F (1.0f / 0.0f)

namespace tl::ascend {

template <typename T>
constexpr bool IsDuplicateSupported_v =
    std::is_same_v<T, int16_t> || std::is_same_v<T, uint16_t> ||
    std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t> ||
    std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> ||
    std::is_same_v<T, float>;

template <typename T, uint32_t dstN, uint32_t dstM = 1>
__aicore__ void copy_gm_to_ub(LocalTensor<T> dstTensor,
                              GlobalTensor<T> srcTensor, uint32_t realSrcN = 1,
                              uint32_t maskShapeM = dstM,
                              uint32_t maskShapeN = dstN, T padValue = T(0)) {
  bool isPad = true;
  uint32_t rightPadding = 1;
  if (maskShapeN == dstN || (maskShapeN * sizeof(T)) % 32 == 0) {
    isPad = false;
    rightPadding = 0;
  }
  if (maskShapeM != dstM || maskShapeN != dstN) {
    if constexpr (IsDuplicateSupported_v<T>) {
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      SetFlag<HardEvent::MTE3_V>(0);
      WaitFlag<HardEvent::MTE3_V>(0);
      AscendC::Duplicate<T>(dstTensor, padValue, dstM * dstN);
      SetFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::V_MTE2>(0);
    }
  }
  AscendC::DataCopyExtParams dataCopyParams(
      maskShapeM, maskShapeN * sizeof(T), (realSrcN - maskShapeN) * sizeof(T),
      (dstN - maskShapeN) * sizeof(T) / 32, 0);
  AscendC::DataCopyPadExtParams<T> padParams(isPad, 0, rightPadding, padValue);
  AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams, padParams);
}

template <typename T, uint32_t srcN, uint32_t srcM = 1>
__aicore__ void copy_ub_to_gm(GlobalTensor<T> dstTensor,
                              LocalTensor<T> srcTensor, uint32_t realdstN = 1,
                              uint32_t maskShapeM = srcM,
                              uint32_t maskShapeN = srcN) {
  constexpr uint32_t kBlockBytes = 32;
  const uint32_t blockLen = maskShapeN * sizeof(T);
  const uint32_t srcPitch = srcN * sizeof(T);
  const uint32_t dstPitch = realdstN * sizeof(T);
  if (blockLen == 0 || maskShapeM == 0) {
    return;
  }
  const bool packed = srcN == maskShapeN && realdstN == maskShapeN;
  const uint64_t total = static_cast<uint64_t>(maskShapeM) * blockLen;
  const bool flat = packed && total <= 65535;
  uint32_t blockCount = maskShapeM;
  uint32_t burstLen = blockLen;
  uint32_t srcStride = (srcPitch - blockLen) / kBlockBytes;
  uint32_t dstStride = dstPitch - blockLen;
  if (flat) {
    blockCount = 1;
    burstLen = static_cast<uint32_t>(total);
    srcStride = 0;
    dstStride = 0;
  }
  AscendC::DataCopyExtParams dataCopyParams(blockCount, burstLen, srcStride,
                                            dstStride, 0);
  AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams);
}

template <typename T1, typename T2, uint32_t len>
__aicore__ inline void copy_ub_to_ub(LocalTensor<T1> dstTensor,
                                     LocalTensor<T2> srcTensor) {
  if constexpr (std::is_same_v<T1, T2>) {
    AscendC::DataCopy(dstTensor, srcTensor, len);
  } else {
    AscendC::Cast(dstTensor, srcTensor, AscendC::RoundMode::CAST_NONE, len);
  }
}

template <typename T1, typename T2, uint32_t len>
__aicore__ inline void
copy_ub_to_ub(LocalTensor<T1> dstTensor, LocalTensor<T2> srcTensor,
              uint32_t src_rows, uint32_t src_cols, uint32_t src_stride,
              uint32_t dst_rows, uint32_t dst_cols, uint32_t dst_stride) {
  (void)dst_rows;
  (void)dst_cols;
  if (src_cols == src_stride && dst_cols == dst_stride) {
    copy_ub_to_ub<T1, T2, len>(dstTensor, srcTensor);
  } else {
    for (uint32_t i = 0; i < src_rows; i++) {
      if constexpr (std::is_same_v<T1, T2>) {
        AscendC::DataCopy(dstTensor[i * dst_stride], srcTensor[i * src_stride],
                          src_cols);
      } else {
        AscendC::Cast(dstTensor[i * dst_stride], srcTensor[i * src_stride],
                      AscendC::RoundMode::CAST_NONE, src_cols);
      }
    }
  }
}

} // namespace tl::ascend
