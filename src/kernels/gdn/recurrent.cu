// Modified for qwengine from cinference:src/ops/linear_attention/gated_delta_net/recurrent.cu and
// cinference:src/ops/linear_attention/gated_delta_net/replay.cpp @ 383e5db. See NOTICE.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

using gdn::StagedMode;
using gdn::StagedParams;

constexpr dim3 kBlock(kWarpSize, gdn::kNumWarps, 1);

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_pool_common(const GdnStatePool& pool, std::int32_t layer, const char* op) {
    require(aligned(pool.recurrent, 16) && pool.slots > 0, op, "invalid state pool");
    require(pool.tp_size == 1 || pool.tp_size == 2, op, "tp_size must be 1 or 2");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require_pool_common(pool, layer, op);
    require(aligned(control, 16), op, "control must be a 16-byte aligned device pointer");
}

void require_records(const GdnRecords& records, std::int32_t tp_size, std::int32_t min_batch,
                     const char* op) {
    require(aligned(records.conv, 16) && aligned(records.key, 16) && aligned(records.value, 16) &&
                aligned(records.gate, 16),
            op, "invalid record storage");
    require(records.tp_size == tp_size, op, "records tp_size mismatch");
    require(records.batch_size >= min_batch, op, "records batch_size too small");
}

StagedParams source_params_common(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdnStatePool& pool, std::int32_t layer,
                                  __nv_bfloat16* core, std::int32_t width, const char* op) {
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 2), op,
            "invalid tensor pointer");
    const std::int32_t key_dim = gdn_dims::key_dim(pool.tp_size);
    const std::int32_t conv_c  = gdn_dims::conv_channels(pool.tp_size);
    StagedParams p{};
    p.q          = conv_out;
    p.k          = conv_out + key_dim;
    p.v          = conv_out + 2 * key_dim;
    p.qkv_ld     = conv_c;
    p.g          = g;
    p.beta       = beta;
    p.recurrent  = pool.recurrent;
    p.out        = core;
    p.layer      = layer;
    p.width      = width;
    p.batch_size = 1;
    return p;
}

__global__ void gdn_swap_slots_kernel(GdnStepControl* control) {
    const std::int32_t source  = control->source_slot;
    control->source_slot      = control->destination_slot;
    control->destination_slot = source;
}

// Single vectorized kernel for FP32 <-> BF16 recurrent checkpoint + BF16 conv state copy across
// all 30 GDN layers. Processes 8 elements per thread per iteration (32B FP32 <-> 16B BF16).
template <bool Save>
__global__ void __launch_bounds__(256)
    gdn_checkpoint_bf16_kernel(float* __restrict__ active_rec,
                               __nv_bfloat16* __restrict__ active_conv,
                               __nv_bfloat16* __restrict__ ckpt_rec,
                               __nv_bfloat16* __restrict__ ckpt_conv,
                               std::int64_t rec_vec8, std::int64_t conv_vec8) {
    const std::int64_t total  = rec_vec8 + conv_vec8;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        if (idx < rec_vec8) {
            const std::int64_t elem = idx * 8;
            if constexpr (Save) {
                const float4 f0 = load_vec<float4>(active_rec + elem);
                const float4 f1 = load_vec<float4>(active_rec + elem + 4);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(f0.x, f0.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(f0.z, f0.w);
                const __nv_bfloat162 p2 = __floats2bfloat162_rn(f1.x, f1.y);
                const __nv_bfloat162 p3 = __floats2bfloat162_rn(f1.z, f1.w);
                uint4 packed;
                packed.x = *reinterpret_cast<const std::uint32_t*>(&p0);
                packed.y = *reinterpret_cast<const std::uint32_t*>(&p1);
                packed.z = *reinterpret_cast<const std::uint32_t*>(&p2);
                packed.w = *reinterpret_cast<const std::uint32_t*>(&p3);
                store_vec(ckpt_rec + elem, packed);
            } else {
                const uint4 packed = load_vec<uint4>(ckpt_rec + elem);
                const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
                const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
                const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.z));
                const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.w));
                store_vec(active_rec + elem, make_float4(a0.x, a0.y, a1.x, a1.y));
                store_vec(active_rec + elem + 4, make_float4(a2.x, a2.y, a3.x, a3.y));
            }
        } else {
            const std::int64_t elem = (idx - rec_vec8) * 8;
            if constexpr (Save) {
                store_vec(ckpt_conv + elem, load_vec<uint4>(active_conv + elem));
            } else {
                store_vec(active_conv + elem, load_vec<uint4>(ckpt_conv + elem));
            }
        }
    }
}

template <int TpSize, StagedMode Mode, bool Batched>
void launch_staged(const dim3& grid, const StagedParams& p, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<TpSize, Mode, Batched>, grid, kBlock, 0, stream, p));
}

template <bool Save>
void launch_checkpoint_bf16(const GdnStatePool& active_pool, std::int32_t active_slot,
                            const GdnCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                            cudaStream_t stream, std::int32_t layer_begin, const char* op) {
    require(active_pool.tp_size == 1 || active_pool.tp_size == 2, op, "tp_size must be 1 or 2");
    require(aligned(active_pool.recurrent, 16) && aligned(active_pool.conv, 16) &&
                active_pool.slots > 0,
            op, "invalid active state pool");
    require(aligned(ckpt_pool.recurrent_bf16, 16) && aligned(ckpt_pool.conv_bf16, 16) &&
                ckpt_pool.num_slots > 0,
            op, "invalid checkpoint pool");
    require(active_slot >= 0 && active_slot < active_pool.slots, op, "active_slot out of range");
    require(ckpt_slot >= 0 && ckpt_slot < ckpt_pool.num_slots, op, "ckpt_slot out of range");
    require(ckpt_pool.num_layers > 0 && layer_begin >= 0 &&
                layer_begin + ckpt_pool.num_layers <= gdn_dims::kLayers,
            op, "invalid checkpoint layer slice");
    const std::int32_t expected_vh = gdn_dims::value_heads(active_pool.tp_size);
    const std::int32_t expected_cc = gdn_dims::conv_channels(active_pool.tp_size);
    require(ckpt_pool.v_heads == expected_vh && ckpt_pool.conv_channels == expected_cc, op,
            "checkpoint pool geometry mismatch");

    const std::size_t rec_layer_elems  = gdn_dims::recurrent_layer_elems(active_pool.tp_size);
    const std::size_t conv_layer_elems = gdn_dims::conv_layer_elems(active_pool.tp_size);
    const std::size_t slice_rec_elems =
        static_cast<std::size_t>(ckpt_pool.num_layers) * rec_layer_elems;
    const std::size_t slice_conv_elems =
        static_cast<std::size_t>(ckpt_pool.num_layers) * conv_layer_elems;
    const std::int64_t rec_vec8  = static_cast<std::int64_t>(slice_rec_elems / 8);
    const std::int64_t conv_vec8 = static_cast<std::int64_t>(slice_conv_elems / 8);
    const std::int64_t total     = rec_vec8 + conv_vec8;
    constexpr int kCkptThreads   = 256;
    const unsigned grid =
        static_cast<unsigned>(std::min<std::int64_t>((total + kCkptThreads - 1) / kCkptThreads,
                                                     2048));
    const std::size_t active_layer_idx =
        static_cast<std::size_t>(active_slot) * static_cast<std::size_t>(gdn_dims::kLayers) +
        static_cast<std::size_t>(layer_begin);
    float* active_rec          = active_pool.recurrent + active_layer_idx * rec_layer_elems;
    __nv_bfloat16* active_conv = active_pool.conv + active_layer_idx * conv_layer_elems;
    __nv_bfloat16* ckpt_rec =
        ckpt_pool.recurrent_bf16 + static_cast<std::size_t>(ckpt_slot) * slice_rec_elems;
    __nv_bfloat16* ckpt_conv =
        ckpt_pool.conv_bf16 + static_cast<std::size_t>(ckpt_slot) * slice_conv_elems;
    gdn_checkpoint_bf16_kernel<Save><<<grid, kCkptThreads, 0, stream>>>(
        active_rec, active_conv, ckpt_rec, ckpt_conv, rec_vec8, conv_vec8);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void gdn_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, __nv_bfloat16* core,
                          cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_decode";
    require_pool(pool, layer, control, kOp);
    StagedParams p = source_params_common(conv_out, g, beta, pool, layer, core, 1, kOp);
    p.control      = control;
    const dim3 grid(static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)), 1,
                    gdn::kStateTiles);
    if (pool.tp_size == 1) {
        launch_staged<1, StagedMode::Decode, false>(grid, p, stream);
    } else {
        launch_staged<2, StagedMode::Decode, false>(grid, p, stream);
    }
}

void gdn_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                                  const std::int32_t* active_slots, __nv_bfloat16* core,
                                  cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_decode_batched";
    require_pool_common(pool, layer, kOp);
    require(B >= 1, kOp, "B must be positive");
    require(aligned(active_slots, 4), kOp, "invalid active_slots pointer");
    StagedParams p = source_params_common(conv_out, g, beta, pool, layer, core, 1, kOp);
    p.active_slots = active_slots;
    p.batch_size   = B;
    const dim3 grid(gdn::kStateTiles, static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)),
                    static_cast<unsigned>(B));
    if (pool.tp_size == 1) {
        launch_staged<1, StagedMode::Decode, true>(grid, p, stream);
    } else {
        launch_staged<2, StagedMode::Decode, true>(grid, p, stream);
    }
}

void gdn_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, __nv_bfloat16* core, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_record";
    require_pool(pool, layer, control, kOp);
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    require_records(records, pool.tp_size, 1, kOp);
    StagedParams p = source_params_common(conv_out, g, beta, pool, layer, core, tokens, kOp);
    p.control      = control;
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    const dim3 grid(static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)), 1,
                    gdn::kStateTiles);
    if (pool.tp_size == 1) {
        launch_staged<1, StagedMode::Record, false>(grid, p, stream);
    } else {
        launch_staged<2, StagedMode::Record, false>(grid, p, stream);
    }
}

void gdn_recurrent_record_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                                  std::int32_t T_per_seq, const std::int32_t* active_slots,
                                  const GdnRecords& records, __nv_bfloat16* core,
                                  cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_record_batched";
    require_pool_common(pool, layer, kOp);
    require(B >= 1, kOp, "B must be positive");
    require(aligned(active_slots, 4), kOp, "invalid active_slots pointer");
    require(T_per_seq >= 1 && T_per_seq <= gdn_dims::kMaxRecordWidth, kOp,
            "T_per_seq must be 1..16");
    require_records(records, pool.tp_size, B, kOp);
    StagedParams p = source_params_common(conv_out, g, beta, pool, layer, core, T_per_seq, kOp);
    p.active_slots = active_slots;
    p.batch_size   = B;
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    const dim3 grid(gdn::kStateTiles, static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)),
                    static_cast<unsigned>(B));
    if (pool.tp_size == 1) {
        launch_staged<1, StagedMode::Record, true>(grid, p, stream);
    } else {
        launch_staged<2, StagedMode::Record, true>(grid, p, stream);
    }
}

void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, cudaStream_t stream, std::int32_t ctas,
              std::int32_t layer_begin, std::int32_t layer_end) {
    constexpr const char* kOp = "gdn_fold";
    require_pool(pool, 0, control, kOp);
    require(aligned(pool.conv, 16), kOp, "invalid conv state pool");
    require_records(records, pool.tp_size, 1, kOp);
    require(width >= 1 && width <= gdn_dims::kMaxRecordWidth, kOp, "width must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    require(layer_begin >= 0 && layer_begin <= layer_end && layer_end <= gdn_dims::kLayers, kOp,
            "invalid layer range");
    if (layer_begin == layer_end) return;
    StagedParams p{};
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.conv_record  = records.conv;
    p.recurrent    = pool.recurrent;
    p.conv_state   = pool.conv;
    p.control      = control;
    p.layer        = layer_begin;
    p.layer_end    = layer_end;
    p.width        = width;
    p.batch_size   = 1;
    const int n_layers = layer_end - layer_begin;
    const dim3 grid = ctas > 0
                          ? dim3(static_cast<unsigned>(ctas))
                          : dim3(static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)), 1,
                                 static_cast<unsigned>(n_layers * gdn::kStateTiles));
    if (pool.tp_size == 1) {
        launch_staged<1, StagedMode::Fold, false>(grid, p, stream);
    } else {
        launch_staged<2, StagedMode::Fold, false>(grid, p, stream);
    }
}

void gdn_fold_batched(const GdnStatePool& pool, const GdnRecords& records, std::int32_t B,
                      std::int32_t T_per_seq, const std::int32_t* active_slots,
                      const std::int32_t* commit_counts, cudaStream_t stream, std::int32_t ctas,
                      std::int32_t layer_begin, std::int32_t layer_end,
                      const std::int32_t* dst_slots) {
    constexpr const char* kOp = "gdn_fold_batched";
    require_pool_common(pool, 0, kOp);
    require(aligned(pool.conv, 16), kOp, "invalid conv state pool");
    require(B >= 1, kOp, "B must be positive");
    require(aligned(active_slots, 4) && aligned(commit_counts, 4), kOp,
            "invalid active_slots or commit_counts pointer");
    require(dst_slots == nullptr || aligned(dst_slots, 4), kOp, "invalid dst_slots pointer");
    require_records(records, pool.tp_size, B, kOp);
    require(T_per_seq >= 1 && T_per_seq <= gdn_dims::kMaxRecordWidth, kOp,
            "T_per_seq must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    require(layer_begin >= 0 && layer_begin <= layer_end && layer_end <= gdn_dims::kLayers, kOp,
            "invalid layer range");
    if (layer_begin == layer_end) return;
    StagedParams p{};
    p.key_record    = records.key;
    p.value_record  = records.value;
    p.gate_record   = reinterpret_cast<uint2*>(records.gate);
    p.conv_record   = records.conv;
    p.recurrent     = pool.recurrent;
    p.conv_state    = pool.conv;
    p.active_slots  = active_slots;
    p.dst_slots     = dst_slots;
    p.commit_counts = commit_counts;
    p.layer         = layer_begin;
    p.layer_end     = layer_end;
    p.width         = T_per_seq;
    p.batch_size    = B;
    const int n_layers = layer_end - layer_begin;
    const dim3 grid = ctas > 0
                          ? dim3(static_cast<unsigned>(ctas))
                          : dim3(static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)),
                                 static_cast<unsigned>(n_layers), static_cast<unsigned>(B));
    if (pool.tp_size == 1) {
        CUDA_CHECK(pdl_launch(gdn::gdn_fold_head_batched_kernel<1>, grid, kBlock, 0, stream, p));
    } else {
        CUDA_CHECK(pdl_launch(gdn::gdn_fold_head_batched_kernel<2>, grid, kBlock, 0, stream, p));
    }
}

void gdn_swap_slots(GdnStepControl* control, cudaStream_t stream) {
    require(aligned(control, 16), "gdn_swap_slots", "invalid control pointer");
    gdn_swap_slots_kernel<<<1, 1, 0, stream>>>(control);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_checkpoint_save_bf16(const GdnStatePool& active_pool, std::int32_t active_slot,
                              const GdnCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                              cudaStream_t stream, std::int32_t layer_begin) {
    launch_checkpoint_bf16<true>(active_pool, active_slot, ckpt_pool, ckpt_slot, stream,
                                 layer_begin, "gdn_checkpoint_save_bf16");
}

void gdn_checkpoint_restore_bf16(const GdnCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                                 const GdnStatePool& active_pool, std::int32_t active_slot,
                                 cudaStream_t stream, std::int32_t layer_begin) {
    launch_checkpoint_bf16<false>(active_pool, active_slot, ckpt_pool, ckpt_slot, stream,
                                  layer_begin, "gdn_checkpoint_restore_bf16");
}

void gdn_recurrent_record_tree(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                               const GdnStatePool& pool, std::int32_t layer,
                               const SpecTreeDesc* tree_dev, const GdnRecords& records,
                               std::int32_t M, __nv_bfloat16* core, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_record_tree";
    require_pool_common(pool, layer, kOp);
    require(aligned(tree_dev, 16), kOp, "invalid tree_dev pointer");
    require(M >= 1 && M <= gdn_dims::kMaxRecordWidth, kOp, "M must be 1..16");
    require_records(records, pool.tp_size, 1, kOp);
    StagedParams p = source_params_common(conv_out, g, beta, pool, layer, core, M, kOp);
    p.tree         = tree_dev;
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    const dim3 grid(static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)), 1,
                    gdn::kStateTiles);
    if (pool.tp_size == 1) {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_record_tree_kernel<1>, grid, kBlock, 0, stream, p));
    } else {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_record_tree_kernel<2>, grid, kBlock, 0, stream, p));
    }
}

void gdn_fold_tree(const GdnStatePool& pool, const GdnRecords& records,
                   const SpecTreeCommit* commit_dev, std::int32_t width, cudaStream_t stream,
                   std::int32_t ctas, std::int32_t layer_begin, std::int32_t layer_end) {
    constexpr const char* kOp = "gdn_fold_tree";
    require_pool_common(pool, 0, kOp);
    require(aligned(pool.conv, 16), kOp, "invalid conv state pool");
    require(aligned(commit_dev, 16), kOp, "invalid commit_dev pointer");
    require_records(records, pool.tp_size, 1, kOp);
    require(width >= 1 && width <= gdn_dims::kMaxRecordWidth, kOp, "width must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    require(layer_begin >= 0 && layer_begin <= layer_end && layer_end <= gdn_dims::kLayers, kOp,
            "invalid layer range");
    if (layer_begin == layer_end) return;
    StagedParams p{};
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.conv_record  = records.conv;
    p.recurrent    = pool.recurrent;
    p.conv_state   = pool.conv;
    p.tree_commit  = commit_dev;
    p.layer        = layer_begin;
    p.layer_end    = layer_end;
    p.width        = width;
    p.batch_size   = 1;
    const int n_layers = layer_end - layer_begin;
    const dim3 grid = ctas > 0
                          ? dim3(static_cast<unsigned>(ctas))
                          : dim3(static_cast<unsigned>(gdn_dims::value_heads(pool.tp_size)), 1,
                                 static_cast<unsigned>(n_layers * gdn::kStateTiles));
    if (pool.tp_size == 1) {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_fold_tree_kernel<1>, grid, kBlock, 0, stream, p));
    } else {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_fold_tree_kernel<2>, grid, kBlock, 0, stream, p));
    }
}

} // namespace qwengine::kernels
