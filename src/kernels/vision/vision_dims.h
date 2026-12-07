#pragma once

// Fixed dimensions and special token IDs for the Qwen4-VL ViT vision encoder (model.visual.*).
// Pure host/device C++ header (no CUDA includes) so both host text frontend and CUDA vision
// targets can share one definition without colliding with qwengine::dims.
#include "core/model_dims.h"

#include <cstdint>

namespace qwengine::vision_dims {

inline constexpr int32_t kVisionStartToken    = 248053;
inline constexpr int32_t kVisionEndToken      = 248054;
inline constexpr int32_t kImagePadToken       = 248056;
inline constexpr int32_t kVideoPadToken       = 248057;
inline constexpr int32_t kVisionDepth         = 27;
inline constexpr int32_t kVisionHidden        = 1152;
inline constexpr int32_t kVisionInter         = 4304;
inline constexpr int32_t kVisionHeads         = 16;
inline constexpr int32_t kVisionHeadDim       = 72;   // 1152 / 16
inline constexpr int32_t kVisionQkvRows       = 3 * kVisionHidden;  // 3456
inline constexpr int32_t kVisionInChannels    = 3;
inline constexpr int32_t kVisionPatchSize     = 16;
inline constexpr int32_t kVisionTemporalPatch = 2;
inline constexpr int32_t kVisionSpatialMerge  = 2;
inline constexpr int32_t kVisionMergeUnit     = kVisionSpatialMerge * kVisionSpatialMerge;  // 4
inline constexpr int32_t kVisionPatchDim =
    kVisionInChannels * kVisionTemporalPatch * kVisionPatchSize * kVisionPatchSize;  // 1536
inline constexpr int32_t kVisionPosEmbed    = 2304;  // 48 * 48
inline constexpr int32_t kVisionGridSide    = 48;
inline constexpr int32_t kVisionMergerDim   = kVisionHidden * kVisionMergeUnit;  // 4608
inline constexpr int32_t kVisionOutHidden   = dims::kHidden;  // 2048
inline constexpr float kVisionLayerNormEps  = 1e-6f;
inline constexpr float kVisionRopeTheta     = 10000.0f;
inline constexpr int32_t kVisionMinPixels   = 65536;     // preprocessor_config shortest_edge
inline constexpr int32_t kVisionMaxPixels   = 16777216;  // preprocessor_config longest_edge

}  // namespace qwengine::vision_dims
