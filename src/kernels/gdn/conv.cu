// Modified for qwengine from cinference:src/ops/launcher/causal_conv1d.cu @ 383e5db. See NOTICE.

#include "kernels/gdn/causal_conv1d.cuh"
#include "kernels/gdn/gdn.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace qwengine::kernels {
namespace {

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_common(const __nv_bfloat16* qkvz, const float* conv_w, const __nv_bfloat16* conv_out,
                    const char* op) {
    require(aligned(qkvz, 4) && aligned(conv_w, 16) && aligned(conv_out, 4), op,
            "invalid tensor pointer");
}

void require_pool_common(const GdnStatePool& pool, std::int32_t layer, const char* op) {
    require(aligned(pool.conv, 4) && pool.slots > 0, op, "invalid state pool");
    require(pool.tp_size == 1 || pool.tp_size == 2, op, "tp_size must be 1 or 2");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require_pool_common(pool, layer, op);
    require(aligned(control, 16), op, "invalid control pointer");
}

constexpr int kThreads       = 256;
constexpr int kDecodeThreads = 64;

template <int TpSize>
void launch_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                        std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                        cudaStream_t stream) {
    using G = gdn::TpGeometry<TpSize>;
    CUDA_CHECK(pdl_launch(gdn::conv_decode_kernel<TpSize>, dim3(G::kConvC / kDecodeThreads),
                          dim3(kDecodeThreads), 0, stream, qkvz, conv_w, pool.conv, layer, control,
                          conv_out));
}

template <int TpSize>
void launch_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                                const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                                const std::int32_t* active_slots, __nv_bfloat16* conv_out,
                                cudaStream_t stream) {
    using G = gdn::TpGeometry<TpSize>;
    CUDA_CHECK(pdl_launch(gdn::conv_decode_batched_kernel<TpSize>,
                          dim3(G::kConvC / kDecodeThreads, static_cast<unsigned>(B)),
                          dim3(kDecodeThreads), 0, stream, qkvz, conv_w, pool.conv, layer,
                          active_slots, conv_out));
}

template <int TpSize>
void launch_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                        std::int32_t layer, const GdnStepControl* control,
                        const GdnRecords& records, std::int32_t tokens, __nv_bfloat16* conv_out,
                        cudaStream_t stream) {
    using G = gdn::TpGeometry<TpSize>;
    const dim3 grid(G::kConvC / kDecodeThreads);
    const dim3 block(kDecodeThreads);
    auto launch = [&](auto tag) {
        constexpr int ExactT = decltype(tag)::value;
        CUDA_CHECK(pdl_launch(gdn::conv_record_kernel<TpSize, ExactT>, grid, block, 0, stream, qkvz,
                              conv_w, static_cast<const __nv_bfloat16*>(pool.conv), layer, control,
                              records.conv, conv_out, tokens));
    };
    switch (tokens) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: launch(std::integral_constant<int, 0>{}); break;
    }
}

template <int TpSize>
void launch_conv_record_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                                const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                                std::int32_t T_per_seq, const std::int32_t* active_slots,
                                const GdnRecords& records, __nv_bfloat16* conv_out,
                                cudaStream_t stream) {
    using G = gdn::TpGeometry<TpSize>;
    const dim3 grid(G::kConvC / kDecodeThreads, static_cast<unsigned>(B));
    const dim3 block(kDecodeThreads);
    auto launch = [&](auto tag) {
        constexpr int ExactT = decltype(tag)::value;
        CUDA_CHECK(pdl_launch(gdn::conv_record_batched_kernel<TpSize, ExactT>, grid, block, 0,
                              stream, qkvz, conv_w, static_cast<const __nv_bfloat16*>(pool.conv),
                              layer, active_slots, records.conv, conv_out, T_per_seq));
    };
    switch (T_per_seq) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: launch(std::integral_constant<int, 0>{}); break;
    }
}

template <int TpSize>
void launch_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                         const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                         __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream) {
    using G = gdn::TpGeometry<TpSize>;
    constexpr const char* kOp = "gdn_conv_prefill";
    if (tokens >= 16 && aligned(qkvz, 8) && aligned(state_in, 8) && aligned(conv_out, 8) &&
        (G::kConvC % 4) == 0 && (G::kQkvzLd % 4) == 0) {
        constexpr int kTokTile = 32;
        constexpr unsigned gx  = static_cast<unsigned>((G::kConvC / 4 + kThreads - 1) / kThreads);
        const unsigned gy      = static_cast<unsigned>((tokens + kTokTile - 1) / kTokTile);
        gdn::conv_prefill_vec4_kernel<TpSize, kTokTile><<<dim3(gx, gy), kThreads, 0, stream>>>(
            qkvz, conv_w, state_in, conv_out, tokens);
    } else {
        constexpr std::int64_t pair_blocks = (G::kConvC / 2 + kThreads - 1) / kThreads;
        const std::int64_t blocks          = pair_blocks * tokens;
        require(blocks <= 0x7fffffff, kOp, "grid too large");
        gdn::conv_prefill_kernel<TpSize><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            qkvz, conv_w, state_in, conv_out, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
    gdn::conv_prefill_state_kernel<TpSize><<<G::kConvC / kThreads, kThreads, 0, stream>>>(
        qkvz, state_in, state_out, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void gdn_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    if (pool.tp_size == 1) {
        launch_conv_decode<1>(qkvz, conv_w, pool, layer, control, conv_out, stream);
    } else {
        launch_conv_decode<2>(qkvz, conv_w, pool, layer, control, conv_out, stream);
    }
}

void gdn_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                             const std::int32_t* active_slots, __nv_bfloat16* conv_out,
                             cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode_batched";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool_common(pool, layer, kOp);
    require(B >= 1, kOp, "B must be positive");
    require(aligned(active_slots, 4), kOp, "invalid active_slots pointer");
    if (pool.tp_size == 1) {
        launch_conv_decode_batched<1>(qkvz, conv_w, pool, layer, B, active_slots, conv_out, stream);
    } else {
        launch_conv_decode_batched<2>(qkvz, conv_w, pool, layer, B, active_slots, conv_out, stream);
    }
}

void gdn_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, __nv_bfloat16* conv_out, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_record";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    require(aligned(records.conv, 4), kOp, "invalid conv record");
    require(records.tp_size == pool.tp_size, kOp, "records tp_size mismatch");
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    if (pool.tp_size == 1) {
        launch_conv_record<1>(qkvz, conv_w, pool, layer, control, records, tokens, conv_out,
                              stream);
    } else {
        launch_conv_record<2>(qkvz, conv_w, pool, layer, control, records, tokens, conv_out,
                              stream);
    }
}

void gdn_conv_record_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                             std::int32_t T_per_seq, const std::int32_t* active_slots,
                             const GdnRecords& records, __nv_bfloat16* conv_out,
                             cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_record_batched";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool_common(pool, layer, kOp);
    require(B >= 1, kOp, "B must be positive");
    require(aligned(active_slots, 4), kOp, "invalid active_slots pointer");
    require(aligned(records.conv, 4), kOp, "invalid conv record");
    require(records.tp_size == pool.tp_size, kOp, "records tp_size mismatch");
    require(records.batch_size >= B, kOp, "records batch_size too small");
    require(T_per_seq >= 1 && T_per_seq <= gdn_dims::kMaxRecordWidth, kOp,
            "T_per_seq must be 1..16");
    if (pool.tp_size == 1) {
        launch_conv_record_batched<1>(qkvz, conv_w, pool, layer, B, T_per_seq, active_slots,
                                      records, conv_out, stream);
    } else {
        launch_conv_record_batched<2>(qkvz, conv_w, pool, layer, B, T_per_seq, active_slots,
                                      records, conv_out, stream);
    }
}

void gdn_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream,
                      std::int32_t tp_size) {
    constexpr const char* kOp = "gdn_conv_prefill";
    require_common(qkvz, conv_w, conv_out, kOp);
    require(aligned(state_in, 4) && aligned(state_out, 4), kOp, "invalid state pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    require(tp_size == 1 || tp_size == 2, kOp, "tp_size must be 1 or 2");
    if (tp_size == 1) {
        launch_conv_prefill<1>(qkvz, conv_w, state_in, state_out, conv_out, tokens, stream);
    } else {
        launch_conv_prefill<2>(qkvz, conv_w, state_in, state_out, conv_out, tokens, stream);
    }
}

} // namespace qwengine::kernels
