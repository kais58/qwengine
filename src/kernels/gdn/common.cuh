// Modified for qwengine from cinference:src/ops/linear_attention/gated_delta_net/common.cuh @ 383e5db. See NOTICE.
#pragma once

// Gated DeltaNet geometry shared by the GDN kernels. Generic CUDA primitives live under
// kernels/common.

#include "kernels/common/bf16_vector.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels::gdn {

inline constexpr std::int32_t kStateDim  = 128;
inline constexpr std::int32_t kChunkSize = 64;

// qwengine full (tp_size = 1) geometry (Qwen4-35B-A3B): 16 Q/K heads, 32 value heads, head dim
// 128; value head h reads Q/K head h / 2.
inline constexpr std::int32_t kQkHeadCount    = 16;
inline constexpr std::int32_t kValueHeadCount = 32;

// Compile-time TP-sharded geometry (TpSize in {1, 2}): group = kVHeads / kQkHeads = 2 in both.
template <int TpSize>
struct TpGeometry {
    static_assert(TpSize == 1 || TpSize == 2, "GDN TpGeometry supports TpSize in {1, 2}");
    static constexpr int kTpSize            = TpSize;
    static constexpr std::int32_t kQkHeads  = gdn_dims::kQkHeads / TpSize;    // 16 or 8
    static constexpr std::int32_t kVHeads   = gdn_dims::kValueHeads / TpSize; // 32 or 16
    static constexpr std::int32_t kGroup    = kVHeads / kQkHeads;             // 2
    static constexpr std::int32_t kKeyDim   = kQkHeads * kStateDim;           // 2048 or 1024
    static constexpr std::int32_t kValueDim = kVHeads * kStateDim;            // 4096 or 2048
    static constexpr std::int32_t kConvC    = 2 * kKeyDim + kValueDim;        // 8192 or 4096
    static constexpr std::int32_t kQkvzLd   = kConvC + kValueDim;             // 12288 or 6144
    static constexpr std::int32_t kAbLd     = 2 * kVHeads;                    // 64 or 32
    static constexpr std::size_t kRecurrentLayerElems =
        static_cast<std::size_t>(kVHeads) * kStateDim * kStateDim;            // 524288 or 262144
    static constexpr std::size_t kConvLayerElems =
        static_cast<std::size_t>(gdn_dims::kConvHistory) * kConvC;            // 24576 or 12288
};

} // namespace qwengine::kernels::gdn
