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

// Native Duplicate types from the dav-m300 CANN 8.3.RC1 implementation.
template <typename T>
constexpr bool IsDuplicateSupported_v =
    std::is_same_v<T, int16_t> || std::is_same_v<T, uint16_t> ||
    std::is_same_v<T, half> || std::is_same_v<T, int32_t> ||
    std::is_same_v<T, uint32_t> || std::is_same_v<T, float>;

// DataCopyPad accepts at most 4095 bursts. On 310B1 a single transfer with
// 4096 or 4097 bursts moved zero rows or one row, respectively.
constexpr uint32_t MAX_DMA_ROWS = 4095;

template <AscendC::HardEvent event>
__aicore__ inline void m300_event_barrier() {
  auto *pipe = GetTPipePtr();
  auto id = pipe->AllocEventID<event>();
  AscendC::SetFlag<event>(id);
  AscendC::WaitFlag<event>(id);
  pipe->ReleaseEventID<event>(id);
}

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
    // AscendCopy::Lower requires a full tile for other element types.
    if constexpr (IsDuplicateSupported_v<T>) {
      // A previous DMA may still be reading or writing this UB allocation.
      m300_event_barrier<HardEvent::MTE2_V>();
      m300_event_barrier<HardEvent::MTE3_V>();
      AscendC::Duplicate<T>(dstTensor, padValue, dstM * dstN);
      m300_event_barrier<HardEvent::V_MTE2>();
    }
  }
  if (maskShapeM == 0 || maskShapeN == 0) {
    return;
  }
  AscendC::DataCopyPadExtParams<T> padParams(isPad, 0, rightPadding, padValue);
  const uint32_t blockLen = maskShapeN * sizeof(T);
  const uint32_t dstStride = (dstN - maskShapeN) * sizeof(T) / 32;
  // MTE2 places each UB row in whole 32B blocks; advance UB batch offset by
  // physical 32B row pitch so subsequent batches land on exact row boundaries.
  const uint64_t dstRowElements =
      ((static_cast<uint64_t>(blockLen) + 31) / 32 + dstStride) *
      (32 / sizeof(T));
  uint32_t remaining = maskShapeM;
  uint64_t dstOffset = 0;
  uint64_t srcOffset = 0;
  while (remaining > 0) {
    uint32_t rows = remaining > MAX_DMA_ROWS ? MAX_DMA_ROWS : remaining;
    AscendC::DataCopyExtParams dataCopyParams(
        rows, blockLen, (realSrcN - maskShapeN) * sizeof(T), dstStride, 0);
    AscendC::DataCopyPad(dstTensor[dstOffset], srcTensor[srcOffset],
                         dataCopyParams, padParams);
    dstOffset += static_cast<uint64_t>(rows) * dstRowElements;
    srcOffset += static_cast<uint64_t>(rows) * realSrcN;
    remaining -= rows;
  }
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
  uint32_t remaining = maskShapeM;
  uint32_t srcOffset = 0;
  uint64_t dstOffset = 0;
  while (remaining > 0) {
    uint32_t rows;
    uint32_t blockCount;
    uint32_t burstLen;
    uint32_t srcStride;
    uint32_t dstStride;
    if (flat) {
      rows = maskShapeM;
      blockCount = 1;
      burstLen = static_cast<uint32_t>(total);
      srcStride = 0;
      dstStride = 0;
    } else {
      rows = remaining > MAX_DMA_ROWS ? MAX_DMA_ROWS : remaining;
      blockCount = rows;
      burstLen = blockLen;
      srcStride = (srcPitch - blockLen) / kBlockBytes;
      dstStride = dstPitch - blockLen;
    }
    AscendC::DataCopyExtParams dataCopyParams(blockCount, burstLen, srcStride,
                                              dstStride, 0);
    AscendC::DataCopyPad(dstTensor[dstOffset], srcTensor[srcOffset],
                         dataCopyParams);
    const uint32_t srcRowElements =
        ((blockLen + kBlockBytes - 1) / kBlockBytes + srcStride) *
        (kBlockBytes / sizeof(T));
    srcOffset += rows * srcRowElements;
    dstOffset += static_cast<uint64_t>(rows) * realdstN;
    remaining -= rows;
  }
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
