// Modified for qwengine from cinference:src/ops/kv_cache/append/k8v4_kernel.cuh @ 383e5db. See NOTICE.
// qwengine: single sequence (identity page table), per-token positions, two KV heads, V read in
// place from the fused qkv projection, plus a BF16 cache with a plain copy append.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/hadamard_d256.cuh"
#include "kernels/qsa/nvfp4_group16_codec.cuh"
#include "kernels/qsa/paged_kv_address.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr int kWarps = 8;
constexpr std::size_t kPlaneAlign = 256;

constexpr std::size_t align_plane_up(std::size_t bytes) {
    return (bytes + kPlaneAlign - 1) & ~(kPlaneAlign - 1);
}

void require_kv_heads(int32_t kv_heads, const char* op) {
    if (kv_heads != 1 && kv_heads != 2) {
        throw std::invalid_argument(std::string(op) + ": kv_heads must be 1 or 2");
    }
}

__device__ __forceinline__ const std::int32_t* seq_block_table_for(
    const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
    std::int32_t tokens_per_seq, int token) {
    if (block_tables == nullptr || max_pages_per_seq <= 0 || tokens_per_seq <= 0) {
        return block_tables;
    }
    const int seq = token / tokens_per_seq;
    return block_tables + static_cast<std::int64_t>(seq) * max_pages_per_seq;
}

// Row-256 E4M3 codec with an FP16 per-(token, head) scale, after the fixed FP32 normalized
// Hadamard rotation: K of K8V4 and K8V8, and V of K8V8.
template <typename Geometry>
__device__ __forceinline__ void append_fp8_row(const __nv_bfloat16* __restrict__ row,
                                               std::uint8_t* __restrict__ codes,
                                               __half* __restrict__ scales, int kv_head,
                                               int physical_page, int page_offset, int lane) {
    float values[8];
    float local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(row[lane + 32 * r]);
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (float value : values) local_absmax = fmaxf(local_absmax, fabsf(value));
    const auto quant = kv_cache_fp8_quant_params(warp_max(local_absmax));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        codes[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_offset)] =
            kv_cache_fp8_quant_code(values[r], quant.inverse_scale);
    }
    if (lane == 0) {
        scales[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)] =
            quant.scale;
    }
}

// Asymmetric K8V4 row: K uses the row-256 E4M3 codec, V the group-16 packed E2M1 codec; both
// operands receive the fixed FP32 normalized Hadamard rotation first.
template <typename Geometry>
__device__ __forceinline__ void append_k8v4_row(const __nv_bfloat16* __restrict__ k_row,
                                                const __nv_bfloat16* __restrict__ v_row,
                                                std::uint8_t* __restrict__ cache_k,
                                                std::uint8_t* __restrict__ cache_v,
                                                __half* __restrict__ scale_k,
                                                std::uint8_t* __restrict__ scale_v, int kv_head,
                                                int physical_page, int page_offset, int lane,
                                                float* scratch) {
    append_fp8_row<Geometry>(k_row, cache_k, scale_k, kv_head, physical_page, page_offset, lane);
    float values[8];

#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(v_row[lane + 32 * r]);
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[lane + 32 * r] = values[r];
    __syncwarp();
    if (lane < kKVCacheNvfp4Groups) {
        const auto quantized = kv_cache_nvfp4_quantize_group16(scratch + lane * kKVCacheNvfp4Group);
        const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
            physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
        store_vec(cache_v + code_offset, make_uint2(quantized.codes_lo, quantized.codes_hi));
        scale_v[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane, page_offset)] =
            quantized.scale;
    }
}

// Programmatic dependents (pdl.cuh): K and V are read after pdl_wait() through coherent loads.
template <int KvHeads, bool StoreByTokenIdx = false>
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_k8v4_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ block_tables,
                                   std::int32_t max_pages_per_seq, std::int32_t tokens_per_seq,
                                   std::uint8_t* __restrict__ cache_k,
                                   std::uint8_t* __restrict__ cache_v,
                                   __half* __restrict__ scale_k,
                                   std::uint8_t* __restrict__ scale_v, std::int32_t tokens) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    __shared__ float scratch[kWarps][qsa::kHeadDim];
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * Geometry::kKvHeads) return;
    const int kv_head  = unit % Geometry::kKvHeads;
    const int token    = unit / Geometry::kKvHeads;
    const int position = positions[token];
    if (position < 0) return;
    const std::int32_t* bt = seq_block_table_for(block_tables, max_pages_per_seq, tokens_per_seq, token);
    const int page         = StoreByTokenIdx ? 0 : paged_kv_physical_page(position, bt);
    const int offset       = StoreByTokenIdx ? token : (position & kPagedKVPageMask);
    pdl_wait();
    append_k8v4_row<Geometry>(
        pdl_coherent(k) +
            (static_cast<std::int64_t>(token) * Geometry::kKvHeads + kv_head) * qsa::kHeadDim,
        pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim,
        cache_k, cache_v, scale_k, scale_v, kv_head, page, offset, lane,
        scratch[warp]);
}

// K8V8: K and V both use the row-256 E4M3 codec (one warp per (token, KV head)).
template <int KvHeads>
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_k8v8_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ block_tables,
                                   std::int32_t max_pages_per_seq, std::int32_t tokens_per_seq,
                                   std::uint8_t* __restrict__ cache_k,
                                   std::uint8_t* __restrict__ cache_v,
                                   __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                                   std::int32_t tokens) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * Geometry::kKvHeads) return;
    const int kv_head  = unit % Geometry::kKvHeads;
    const int token    = unit / Geometry::kKvHeads;
    const int position = positions[token];
    if (position < 0) return;
    const std::int32_t* bt = seq_block_table_for(block_tables, max_pages_per_seq, tokens_per_seq, token);
    const int page         = paged_kv_physical_page(position, bt);
    const int offset       = position & kPagedKVPageMask;
    pdl_wait();
    append_fp8_row<Geometry>(
        pdl_coherent(k) +
            (static_cast<std::int64_t>(token) * Geometry::kKvHeads + kv_head) * qsa::kHeadDim,
        cache_k, scale_k, kv_head, page, offset, lane);
    append_fp8_row<Geometry>(
        pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim,
        cache_v, scale_v, kv_head, page, offset, lane);
}

// One warp copies one (token, KV head) row of K and of V: 512 bytes each, 16 bytes per lane.
template <int KvHeads, bool StoreByTokenIdx = false>
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_bf16_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ block_tables,
                                   std::int32_t max_pages_per_seq, std::int32_t tokens_per_seq,
                                   __nv_bfloat16* __restrict__ cache_k,
                                   __nv_bfloat16* __restrict__ cache_v, std::int32_t tokens) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * Geometry::kKvHeads) return;
    const int kv_head  = unit % Geometry::kKvHeads;
    const int token    = unit / Geometry::kKvHeads;
    const int position = positions[token];
    if (position < 0) return;
    const std::int32_t* bt = seq_block_table_for(block_tables, max_pages_per_seq, tokens_per_seq, token);
    const std::int64_t dst = StoreByTokenIdx
                                 ? paged_kv_element_offset<qsa::kHeadDim, Geometry::kKvHeads>(
                                       0, kv_head, token, lane * 8)
                                 : paged_kv_position_offset<qsa::kHeadDim, Geometry::kKvHeads>(
                                       kv_head, position, lane * 8, bt);
    pdl_wait();
    const __nv_bfloat16* k_row =
        pdl_coherent(k) +
        (static_cast<std::int64_t>(token) * Geometry::kKvHeads + kv_head) * qsa::kHeadDim;
    const __nv_bfloat16* v_row =
        pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim;
    store_vec(cache_k + dst, load_vec<int4>(k_row + lane * 8));
    store_vec(cache_v + dst, load_vec<int4>(v_row + lane * 8));
}

// Fused Q/K RMSNorm + RoPE + K8V8 KV-cache append: one warp (1 CTA) per unit,
// (kHeads + 2*kKvHeads) units per token (20 for KvHeads=2, 10 for KvHeads=1).
constexpr int kFusedHeadPairs   = qsa::kHeadDim / 2;  // 128
constexpr int kFusedRotaryPairs = 16;

template <int KvHeads, bool StoreByTokenIdx = false>
__global__ __launch_bounds__(32, 8) void qsa_qk_norm_rope_kv_append_k8v8_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ q_weight,
    const float* __restrict__ k_weight, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_tables, std::int32_t max_pages_per_seq,
    std::int32_t tokens_per_seq, const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld,
    const std::int32_t* __restrict__ rope_delta_dev, __nv_bfloat162* __restrict__ q_out,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, __half* __restrict__ scale_v) {
    using Geometry                    = qsa::TpGeometry<KvHeads>;
    constexpr int kFusedUnitsPerToken = Geometry::kHeads + 2 * Geometry::kKvHeads;
    __shared__ __nv_bfloat162 s_k[kFusedHeadPairs];
    pdl_trigger();
    const int lane  = static_cast<int>(threadIdx.x);
    const int unit  = static_cast<int>(blockIdx.x);
    const int token = unit / kFusedUnitsPerToken;
    const int sub   = unit - token * kFusedUnitsPerToken;

    if (sub >= Geometry::kHeads + Geometry::kKvHeads) {
        // V head: directly quantize and store V from qkv into cache_v.
        const int kv_head  = sub - (Geometry::kHeads + Geometry::kKvHeads);
        const int position = pdl_load_settled(&positions[token]);
        if (position < 0) return;
        const std::int32_t* bt =
            seq_block_table_for(block_tables, max_pages_per_seq, tokens_per_seq, token);
        const int page   = StoreByTokenIdx ? 0 : paged_kv_physical_page(position, bt);
        const int offset = StoreByTokenIdx ? token : (position & kPagedKVPageMask);
        pdl_wait();
        const __nv_bfloat16* v_row = pdl_coherent(qkv) +
                                     static_cast<std::int64_t>(token) * Geometry::kQkvLd +
                                     Geometry::kValueCol + kv_head * qsa::kHeadDim;
        append_fp8_row<Geometry>(v_row, cache_v, scale_v, kv_head, page, offset, lane);
        return;
    }

    const bool query = sub < Geometry::kHeads;
    const auto* weight = reinterpret_cast<const float2*>(query ? q_weight : k_weight);
    float2 weights[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) weights[step] = weight[lane + step * kWarpSize];
    const std::int32_t position = pdl_load_settled(&positions[token]);
    if (position < 0) return;
    const int frequency = 2 * (lane & (kFusedRotaryPairs - 1));
    float s0, c0, s1, c1;
    std::int32_t rope_delta = 0;
    if (rope_delta_dev != nullptr) {
        rope_delta = tokens_per_seq > 0 ? pdl_load_settled(&rope_delta_dev[token / tokens_per_seq])
                                        : pdl_load_settled(rope_delta_dev);
    }
    qsa_rope_sincos(qsa_rope_position(position, token, frequency, mrope_pos, mrope_ld, rope_delta),
                    frequency, &s0, &c0);
    qsa_rope_sincos(
        qsa_rope_position(position, token, frequency + 1, mrope_pos, mrope_ld, rope_delta),
        frequency + 1, &s1, &c1);
    pdl_wait();
    const std::int64_t in_offset =
        static_cast<std::int64_t>(token) * Geometry::kQkvLd +
        (query ? sub * 2 * qsa::kHeadDim
               : Geometry::kKeyCol + (sub - Geometry::kHeads) * qsa::kHeadDim);
    const auto* x = reinterpret_cast<const __nv_bfloat162*>(pdl_coherent(qkv) + in_offset);
    float2 values[4];
    float sum = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int pair = lane + step * kWarpSize;
        values[step]   = __bfloat1622float2(x[pair]);
        sum = __fadd_rn(sum, __fmaf_rn(values[step].x, values[step].x,
                                       __fmul_rn(values[step].y, values[step].y)));
    }
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kHeadDim) + qsa::kEps);

    __nv_bfloat162 out[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        out[step] = __floats2bfloat162_rn(values[step].x * inv * weights[step].x,
                                          values[step].y * inv * weights[step].y);
    }
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kFusedRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kFusedRotaryPairs));
    const bool first_half = lane < kFusedRotaryPairs;
    const float2 rotated_x =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 rotated_y =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rotated_x.x, rotated_y.x)
                        : __floats2bfloat162_rn(rotated_x.y, rotated_y.y);

    if (query) {
        __nv_bfloat162* dst =
            q_out + (static_cast<std::int64_t>(token) * Geometry::kHeads + sub) * kFusedHeadPairs;
#pragma unroll
        for (int step = 0; step < 4; ++step) dst[lane + step * kWarpSize] = out[step];
    } else {
        const int kv_head = sub - Geometry::kHeads;
        const std::int32_t* bt =
            seq_block_table_for(block_tables, max_pages_per_seq, tokens_per_seq, token);
#pragma unroll
        for (int step = 0; step < 4; ++step) s_k[lane + step * kWarpSize] = out[step];
        __syncwarp();
        const int page   = StoreByTokenIdx ? 0 : paged_kv_physical_page(position, bt);
        const int offset = StoreByTokenIdx ? token : (position & kPagedKVPageMask);
        append_fp8_row<Geometry>(reinterpret_cast<const __nv_bfloat16*>(s_k), cache_k, scale_k,
                                 kv_head, page, offset, lane);
    }
}

template <int KvHeads>
__global__ __launch_bounds__(32, 8) void qsa_qk_norm_rope_kv_append_k8v8_packed_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ q_weight,
    const float* __restrict__ k_weight, const std::int32_t* __restrict__ positions,
    QsaPackedSeqTable table, __nv_bfloat162* __restrict__ q_out,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, __half* __restrict__ scale_v) {
    using Geometry                    = qsa::TpGeometry<KvHeads>;
    constexpr int kFusedUnitsPerToken = Geometry::kHeads + 2 * Geometry::kKvHeads;
    __shared__ __nv_bfloat162 s_k[kFusedHeadPairs];
    pdl_trigger();
    const int seq = static_cast<int>(blockIdx.y);
    if (seq >= table.num_seqs) return;
    const QsaPackedSeqDesc desc = table.seqs[seq];
    const int lane              = static_cast<int>(threadIdx.x);
    const int unit              = static_cast<int>(blockIdx.x);
    const int local_tok         = unit / kFusedUnitsPerToken;
    if (local_tok >= desc.length) return;
    const int sub               = unit - local_tok * kFusedUnitsPerToken;
    const int global_tok        = desc.offset + local_tok;
    const std::int32_t* bt      = desc.block_table;

    if (sub >= Geometry::kHeads + Geometry::kKvHeads) {
        const int kv_head  = sub - (Geometry::kHeads + Geometry::kKvHeads);
        const int position = pdl_load_settled(&positions[global_tok]);
        if (position < 0) return;
        const int page   = paged_kv_physical_page(position, bt);
        const int offset = position & kPagedKVPageMask;
        pdl_wait();
        const __nv_bfloat16* v_row = pdl_coherent(qkv) +
                                     static_cast<std::int64_t>(global_tok) * Geometry::kQkvLd +
                                     Geometry::kValueCol + kv_head * qsa::kHeadDim;
        append_fp8_row<Geometry>(v_row, cache_v, scale_v, kv_head, page, offset, lane);
        return;
    }

    const bool query   = sub < Geometry::kHeads;
    const auto* weight = reinterpret_cast<const float2*>(query ? q_weight : k_weight);
    float2 weights[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) weights[step] = weight[lane + step * kWarpSize];
    const std::int32_t position = pdl_load_settled(&positions[global_tok]);
    if (position < 0) return;
    const int frequency = 2 * (lane & (kFusedRotaryPairs - 1));
    float s0, c0, s1, c1;
    qsa_rope_sincos(position, frequency, &s0, &c0);
    qsa_rope_sincos(position, frequency + 1, &s1, &c1);
    pdl_wait();
    const std::int64_t in_offset =
        static_cast<std::int64_t>(global_tok) * Geometry::kQkvLd +
        (query ? sub * 2 * qsa::kHeadDim
               : Geometry::kKeyCol + (sub - Geometry::kHeads) * qsa::kHeadDim);
    const auto* x = reinterpret_cast<const __nv_bfloat162*>(pdl_coherent(qkv) + in_offset);
    float2 values[4];
    float sum = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int pair = lane + step * kWarpSize;
        values[step]   = __bfloat1622float2(x[pair]);
        sum = __fadd_rn(sum, __fmaf_rn(values[step].x, values[step].x,
                                       __fmul_rn(values[step].y, values[step].y)));
    }
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kHeadDim) + qsa::kEps);

    __nv_bfloat162 out[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        out[step] = __floats2bfloat162_rn(values[step].x * inv * weights[step].x,
                                          values[step].y * inv * weights[step].y);
    }
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kFusedRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kFusedRotaryPairs));
    const bool first_half = lane < kFusedRotaryPairs;
    const float2 rotated_x =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 rotated_y =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rotated_x.x, rotated_y.x)
                        : __floats2bfloat162_rn(rotated_x.y, rotated_y.y);

    if (query) {
        __nv_bfloat162* dst =
            q_out + (static_cast<std::int64_t>(global_tok) * Geometry::kHeads + sub) *
                        kFusedHeadPairs;
#pragma unroll
        for (int step = 0; step < 4; ++step) dst[lane + step * kWarpSize] = out[step];
    } else {
        const int kv_head = sub - Geometry::kHeads;
#pragma unroll
        for (int step = 0; step < 4; ++step) s_k[lane + step * kWarpSize] = out[step];
        __syncwarp();
        append_fp8_row<Geometry>(reinterpret_cast<const __nv_bfloat16*>(s_k), cache_k, scale_k,
                                 kv_head, paged_kv_physical_page(position, bt),
                                 position & kPagedKVPageMask, lane);
    }
}

std::size_t pages_for(std::int32_t capacity_tokens) {
    if (capacity_tokens < 0) throw std::invalid_argument("qsa kv: negative capacity");
    return static_cast<std::size_t>((capacity_tokens + kQsaKvPageTokens - 1) / kQsaKvPageTokens);
}

template <int KvHeads>
void launch_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      int64_t v_ld, const int32_t* positions, const int32_t* block_tables,
                      int32_t max_pages_per_seq, int32_t tokens_per_seq, int32_t tokens,
                      cudaStream_t stream) {
    using Geometry  = qsa::TpGeometry<KvHeads>;
    const int units = tokens * Geometry::kKvHeads;
    const int grid  = (units + kWarps - 1) / kWarps;
    if (cache.format == QsaKvFormat::K8V4) {
        CUDA_CHECK(pdl_launch(qsa_kv_append_k8v4_kernel<KvHeads>, dim3(static_cast<unsigned>(grid)),
                              dim3(kWarps * 32), 0, stream, k, v, std::int64_t(v_ld), positions,
                              block_tables, max_pages_per_seq, tokens_per_seq,
                              static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v),
                              static_cast<__half*>(cache.k_scale),
                              static_cast<std::uint8_t*>(cache.v_scale), tokens));
    } else if (cache.format == QsaKvFormat::K8V8) {
        CUDA_CHECK(pdl_launch(qsa_kv_append_k8v8_kernel<KvHeads>, dim3(static_cast<unsigned>(grid)),
                              dim3(kWarps * 32), 0, stream, k, v, std::int64_t(v_ld), positions,
                              block_tables, max_pages_per_seq, tokens_per_seq,
                              static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v),
                              static_cast<__half*>(cache.k_scale),
                              static_cast<__half*>(cache.v_scale), tokens));
    } else {
        CUDA_CHECK(pdl_launch(qsa_kv_append_bf16_kernel<KvHeads>, dim3(static_cast<unsigned>(grid)),
                              dim3(kWarps * 32), 0, stream, k, v, std::int64_t(v_ld), positions,
                              block_tables, max_pages_per_seq, tokens_per_seq,
                              static_cast<__nv_bfloat16*>(cache.k),
                              static_cast<__nv_bfloat16*>(cache.v), tokens));
    }
}

template <int KvHeads>
void launch_fused_append_k8v8(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                              const float* q_norm, const float* k_norm, const int32_t* positions,
                              const int32_t* block_tables, int32_t max_pages_per_seq,
                              int32_t tokens_per_seq, int32_t tokens, const int32_t* mrope_pos,
                              int32_t mrope_ld, const int32_t* rope_delta_dev,
                              __nv_bfloat16* q_out, cudaStream_t stream) {
    using Geometry                    = qsa::TpGeometry<KvHeads>;
    constexpr int kFusedUnitsPerToken = Geometry::kHeads + 2 * Geometry::kKvHeads;
    CUDA_CHECK(pdl_launch(qsa_qk_norm_rope_kv_append_k8v8_kernel<KvHeads>,
                          dim3(static_cast<unsigned>(tokens * kFusedUnitsPerToken)), dim3(32), 0,
                          stream, qkv, q_norm, k_norm, positions, block_tables, max_pages_per_seq,
                          tokens_per_seq, mrope_pos, mrope_ld, rope_delta_dev,
                          reinterpret_cast<__nv_bfloat162*>(q_out),
                          static_cast<std::uint8_t*>(cache.k),
                          static_cast<std::uint8_t*>(cache.v),
                          static_cast<__half*>(cache.k_scale),
                          static_cast<__half*>(cache.v_scale)));
}

template <int KvHeads>
void launch_fused_append_k8v8_packed(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                     const float* q_norm, const float* k_norm,
                                     const int32_t* positions, const QsaPackedSeqTable& table,
                                     int32_t max_tk, __nv_bfloat16* q_out, cudaStream_t stream) {
    using Geometry                    = qsa::TpGeometry<KvHeads>;
    constexpr int kFusedUnitsPerToken = Geometry::kHeads + 2 * Geometry::kKvHeads;
    const dim3 grid(static_cast<unsigned>(max_tk * kFusedUnitsPerToken),
                    static_cast<unsigned>(table.num_seqs));
    CUDA_CHECK(pdl_launch(qsa_qk_norm_rope_kv_append_k8v8_packed_kernel<KvHeads>, grid, dim3(32), 0,
                          stream, qkv, q_norm, k_norm, positions, table,
                          reinterpret_cast<__nv_bfloat162*>(q_out),
                          static_cast<std::uint8_t*>(cache.k),
                          static_cast<std::uint8_t*>(cache.v),
                          static_cast<__half*>(cache.k_scale),
                          static_cast<__half*>(cache.v_scale)));
}

}  // namespace

size_t qsa_kv_bytes_per_token(QsaKvFormat format, int32_t kv_heads) {
    require_kv_heads(kv_heads, "qsa_kv_bytes_per_token");
    const std::size_t h = static_cast<std::size_t>(kv_heads);
    switch (format) {
    case QsaKvFormat::K8V4: return h * 402u;  // per head: K 256 + 2 B scale, V 128 + 16 scales
    case QsaKvFormat::K8V8: return h * 516u;  // per head: K 256 + 2 B scale, V 256 + 2 B scale
    case QsaKvFormat::BF16: return h * 2u * 256u * 2u;
    }
    throw std::invalid_argument("qsa kv: unknown format");
}

std::array<QsaKvPlane, 4> qsa_kv_planes(QsaKvFormat format, int32_t capacity_tokens,
                                        int32_t kv_heads) {
    require_kv_heads(kv_heads, "qsa_kv_planes");
    const std::size_t heads_tokens =
        pages_for(capacity_tokens) * kQsaKvPageTokens * static_cast<std::size_t>(kv_heads);
    // Bytes per (token, head) of k, k_scale, v, v_scale.
    std::array<std::size_t, 4> unit{};
    if (format == QsaKvFormat::K8V4) unit = {256, 2, 128, 16};
    else if (format == QsaKvFormat::K8V8) unit = {256, 2, 256, 2};
    else unit = {qsa::kHeadDim * 2, qsa::kHeadDim * 2, 0, 0};
    std::array<QsaKvPlane, 4> planes{};
    std::size_t offset = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const std::size_t raw_bytes = heads_tokens * unit[i];
        planes[i]                   = {offset, raw_bytes};
        // Round each plane offset up to 256B so kv_heads == 1 with odd pages never misaligns
        // subsequent planes to 128B.
        offset += align_plane_up(raw_bytes);
    }
    return planes;
}

size_t qsa_kv_layer_bytes(QsaKvFormat format, int32_t capacity_tokens, int32_t kv_heads) {
    const auto planes = qsa_kv_planes(format, capacity_tokens, kv_heads);
    const auto& last  = planes[3];
    return align_plane_up(last.offset + last.bytes);
}

QsaKvCache qsa_kv_cache_view(QsaKvFormat format, void* base, int32_t capacity_tokens,
                             int32_t kv_heads) {
    require_kv_heads(kv_heads, "qsa_kv_cache_view");
    const std::size_t pages = pages_for(capacity_tokens);
    const auto planes       = qsa_kv_planes(format, capacity_tokens, kv_heads);
    auto* bytes             = static_cast<std::uint8_t*>(base);
    QsaKvCache cache;
    cache.format          = format;
    cache.capacity_tokens = static_cast<int32_t>(pages * kQsaKvPageTokens);
    cache.kv_heads        = kv_heads;
    cache.num_pages       = static_cast<int32_t>(pages);
    cache.k               = bytes + planes[0].offset;
    if (format == QsaKvFormat::BF16) {
        cache.v       = bytes + planes[1].offset;
        cache.k_scale = nullptr;
        cache.v_scale = nullptr;
    } else {
        cache.k_scale = bytes + planes[1].offset;
        cache.v       = bytes + planes[2].offset;
        cache.v_scale = bytes + planes[3].offset;
    }
    return cache;
}

void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   int64_t v_ld, const int32_t* positions, int32_t tokens, cudaStream_t stream,
                   const int32_t* block_table) {
    if (tokens <= 0) return;
    require_kv_heads(cache.kv_heads, "qsa_kv_append");
    if (cache.kv_heads == 2) {
        launch_kv_append<2>(cache, k, v, v_ld, positions, block_table, 0, 0, tokens, stream);
    } else {
        launch_kv_append<1>(cache, k, v, v_ld, positions, block_table, 0, 0, tokens, stream);
    }
}

void qsa_kv_append_batched(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int64_t v_ld, const int32_t* positions, const int32_t* block_tables,
                           int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                           cudaStream_t stream) {
    if (B <= 0 || T_per_seq <= 0) return;
    require_kv_heads(cache.kv_heads, "qsa_kv_append_batched");
    const int32_t total_tokens = B * T_per_seq;
    if (cache.kv_heads == 2) {
        launch_kv_append<2>(cache, k, v, v_ld, positions, block_tables, max_pages_per_seq,
                            T_per_seq, total_tokens, stream);
    } else {
        launch_kv_append<1>(cache, k, v, v_ld, positions, block_tables, max_pages_per_seq,
                            T_per_seq, total_tokens, stream);
    }
}

void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm, const int32_t* positions,
                                int32_t tokens, __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                cudaStream_t stream, const int32_t* block_table,
                                const int32_t* mrope_pos, int32_t mrope_ld,
                                const int32_t* rope_delta_dev) {
    if (tokens <= 0) return;
    require_kv_heads(cache.kv_heads, "qsa_qk_norm_rope_kv_append");
    if (cache.format == QsaKvFormat::K8V8) {
        if (cache.kv_heads == 2) {
            launch_fused_append_k8v8<2>(cache, qkv, q_norm, k_norm, positions, block_table, 0, 0,
                                        tokens, mrope_pos, mrope_ld, rope_delta_dev, q_out, stream);
        } else {
            launch_fused_append_k8v8<1>(cache, qkv, q_norm, k_norm, positions, block_table, 0, 0,
                                        tokens, mrope_pos, mrope_ld, rope_delta_dev, q_out, stream);
        }
        return;
    }
    const int64_t value_col = cache.kv_heads == 2 ? qsa::TpGeometry<2>::kValueCol
                                                  : qsa::TpGeometry<1>::kValueCol;
    const int64_t qkv_ld    = cache.kv_heads == 2 ? qsa::TpGeometry<2>::kQkvLd
                                                  : qsa::TpGeometry<1>::kQkvLd;
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, tokens, q_out, k_scratch, stream,
                     cache.kv_heads, mrope_pos, mrope_ld, rope_delta_dev);
    qsa_kv_append(cache, k_scratch, qkv + value_col, qkv_ld, positions, tokens, stream,
                  block_table);
}

void qsa_qk_norm_rope_kv_append_batched(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                        const float* q_norm, const float* k_norm,
                                        const int32_t* positions, const int32_t* block_tables,
                                        int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                                        __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                        cudaStream_t stream, const int32_t* rope_deltas) {
    if (B <= 0 || T_per_seq <= 0) return;
    require_kv_heads(cache.kv_heads, "qsa_qk_norm_rope_kv_append_batched");
    const int32_t total_tokens = B * T_per_seq;
    if (cache.format == QsaKvFormat::K8V8) {
        if (cache.kv_heads == 2) {
            launch_fused_append_k8v8<2>(cache, qkv, q_norm, k_norm, positions, block_tables,
                                        max_pages_per_seq, T_per_seq, total_tokens, nullptr, 0,
                                        rope_deltas, q_out, stream);
        } else {
            launch_fused_append_k8v8<1>(cache, qkv, q_norm, k_norm, positions, block_tables,
                                        max_pages_per_seq, T_per_seq, total_tokens, nullptr, 0,
                                        rope_deltas, q_out, stream);
        }
        return;
    }
    const int64_t value_col = cache.kv_heads == 2 ? qsa::TpGeometry<2>::kValueCol
                                                  : qsa::TpGeometry<1>::kValueCol;
    const int64_t qkv_ld    = cache.kv_heads == 2 ? qsa::TpGeometry<2>::kQkvLd
                                                  : qsa::TpGeometry<1>::kQkvLd;
    if (rope_deltas == nullptr) {
        qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, total_tokens, q_out, k_scratch, stream,
                         cache.kv_heads);
    } else {
        for (int32_t b = 0; b < B; ++b) {
            const int32_t off = b * T_per_seq;
            const int64_t q_off =
                static_cast<int64_t>(off) * (cache.kv_heads * qsa::kGroup) * qsa::kHeadDim;
            const int64_t k_off = static_cast<int64_t>(off) * cache.kv_heads * qsa::kHeadDim;
            qsa_qk_norm_rope(qkv + static_cast<int64_t>(off) * qkv_ld, q_norm, k_norm,
                             positions + off, T_per_seq, q_out + q_off, k_scratch + k_off, stream,
                             cache.kv_heads, nullptr, 0, rope_deltas + b);
        }
    }
    qsa_kv_append_batched(cache, k_scratch, qkv + value_col, qkv_ld, positions, block_tables,
                          max_pages_per_seq, B, T_per_seq, stream);
}

void qsa_qk_norm_rope_kv_append_packed(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                       const float* q_norm, const float* k_norm,
                                       const int32_t* positions, const QsaPackedSeqTable& table,
                                       __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                       cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    if (table.num_seqs > kQsaMaxPackedSeqs) {
        throw std::invalid_argument(
            "qsa_qk_norm_rope_kv_append_packed: num_seqs exceeds kQsaMaxPackedSeqs");
    }
    require_kv_heads(cache.kv_heads, "qsa_qk_norm_rope_kv_append_packed");
    int32_t max_tk = 0;
    for (int32_t si = 0; si < table.num_seqs; ++si) {
        if (table.seqs[si].length > max_tk) max_tk = table.seqs[si].length;
    }
    if (max_tk <= 0) return;
    if (cache.format == QsaKvFormat::K8V8) {
        if (cache.kv_heads == 2) {
            launch_fused_append_k8v8_packed<2>(cache, qkv, q_norm, k_norm, positions, table, max_tk,
                                               q_out, stream);
        } else {
            launch_fused_append_k8v8_packed<1>(cache, qkv, q_norm, k_norm, positions, table, max_tk,
                                               q_out, stream);
        }
        return;
    }
    const int64_t qkv_ld = cache.kv_heads == 2 ? qsa::TpGeometry<2>::kQkvLd
                                               : qsa::TpGeometry<1>::kQkvLd;
    const int64_t q_ld   = static_cast<int64_t>(cache.kv_heads * qsa::kGroup) * qsa::kHeadDim;
    for (int32_t si = 0; si < table.num_seqs; ++si) {
        const auto& desc = table.seqs[si];
        if (desc.length <= 0) continue;
        qsa_qk_norm_rope_kv_append(cache, qkv + static_cast<int64_t>(desc.offset) * qkv_ld, q_norm,
                                   k_norm, positions + desc.offset, desc.length,
                                   q_out + static_cast<int64_t>(desc.offset) * q_ld, k_scratch,
                                   stream, desc.block_table);
    }
}

namespace {

template <QsaKvFormat Format, int KvHeads>
__global__ __launch_bounds__(128) void qsa_tree_commit_kernel(
    QsaTreeCommitTable table, const SpecTreeCommit* __restrict__ commit,
    const std::int32_t* __restrict__ block_table) {
    using Geometry  = qsa::TpGeometry<KvHeads>;
    const int layer = static_cast<int>(blockIdx.x);
    const int step  = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    if (layer >= table.num_layers) return;
    const int count = min(max(commit->count, 0), kSpecTreeMaxDepth);
    if (step >= count) return;
    const int slot = commit->active_slot;
    if (slot < 0) return;

    const int u        = commit->path[step];
    const int p0       = commit->pos0;
    const int pos      = p0 + step;
    const int dst_page = paged_kv_physical_page(pos, block_table);
    const int dst_off  = pos & kPagedKVPageMask;

    // 1. Copy KV row (page 0, off u) -> (dst_page, dst_off) for all local kv_heads.
    for (int h = 0; h < Geometry::kKvHeads; ++h) {
        if constexpr (Format == QsaKvFormat::K8V8) {
            // 256 bytes = 16 x uint4 (tid 0..15 for K, 16..31 for V).
            if (tid < 16) {
                const int col = tid * 16;
                const auto* sk = static_cast<const std::uint8_t*>(table.src_k[layer]);
                auto* dk       = static_cast<std::uint8_t*>(table.dst_k[layer]);
                store_vec(dk + kv_cache_fp8_code_index<Geometry>(dst_page, h, col, dst_off),
                          load_vec<int4>(sk + kv_cache_fp8_code_index<Geometry>(0, h, col, u)));
            } else if (tid < 32) {
                const int col = (tid - 16) * 16;
                const auto* sv = static_cast<const std::uint8_t*>(table.src_v[layer]);
                auto* dv       = static_cast<std::uint8_t*>(table.dst_v[layer]);
                store_vec(dv + kv_cache_fp8_code_index<Geometry>(dst_page, h, col, dst_off),
                          load_vec<int4>(sv + kv_cache_fp8_code_index<Geometry>(0, h, col, u)));
            }
            if (tid == 0) {
                const auto* sks = static_cast<const __half*>(table.src_ks[layer]);
                auto* dks       = static_cast<__half*>(table.dst_ks[layer]);
                dks[kv_cache_fp8_scale_index<Geometry>(dst_page, h, dst_off)] =
                    sks[kv_cache_fp8_scale_index<Geometry>(0, h, u)];
                const auto* svs = static_cast<const __half*>(table.src_vs[layer]);
                auto* dvs       = static_cast<__half*>(table.dst_vs[layer]);
                dvs[kv_cache_fp8_scale_index<Geometry>(dst_page, h, dst_off)] =
                    svs[kv_cache_fp8_scale_index<Geometry>(0, h, u)];
            }
        } else if constexpr (Format == QsaKvFormat::K8V4) {
            if (tid < 16) {
                const int col = tid * 16;
                const auto* sk = static_cast<const std::uint8_t*>(table.src_k[layer]);
                auto* dk       = static_cast<std::uint8_t*>(table.dst_k[layer]);
                store_vec(dk + kv_cache_fp8_code_index<Geometry>(dst_page, h, col, dst_off),
                          load_vec<int4>(sk + kv_cache_fp8_code_index<Geometry>(0, h, col, u)));
            } else if (tid < 24) {
                const int col = (tid - 16) * 32;  // 16 bytes = 32 packed nibbles
                const auto* sv = static_cast<const std::uint8_t*>(table.src_v[layer]);
                auto* dv       = static_cast<std::uint8_t*>(table.dst_v[layer]);
                store_vec(dv + kv_cache_nvfp4_code_index<Geometry>(dst_page, h, col, dst_off),
                          load_vec<int4>(sv + kv_cache_nvfp4_code_index<Geometry>(0, h, col, u)));
            } else if (tid == 24) {
                const auto* svs = static_cast<const std::uint8_t*>(table.src_vs[layer]);
                auto* dvs       = static_cast<std::uint8_t*>(table.dst_vs[layer]);
                store_vec(dvs + kv_cache_nvfp4_scale_index<Geometry>(dst_page, h, 0, dst_off),
                          load_vec<int4>(svs + kv_cache_nvfp4_scale_index<Geometry>(0, h, 0, u)));
            }
            if (tid == 0) {
                const auto* sks = static_cast<const __half*>(table.src_ks[layer]);
                auto* dks       = static_cast<__half*>(table.dst_ks[layer]);
                dks[kv_cache_fp8_scale_index<Geometry>(dst_page, h, dst_off)] =
                    sks[kv_cache_fp8_scale_index<Geometry>(0, h, u)];
            }
        } else {
            // BF16: 512 bytes = 32 x int4 for K (tid 0..31) and 32 x int4 for V (tid 32..63).
            if (tid < 32) {
                const int col = tid * 8;
                const auto* sk = static_cast<const __nv_bfloat16*>(table.src_k[layer]);
                auto* dk       = static_cast<__nv_bfloat16*>(table.dst_k[layer]);
                store_vec(dk + paged_kv_element_offset<qsa::kHeadDim, Geometry::kKvHeads>(
                                   dst_page, h, dst_off, col),
                          load_vec<int4>(sk + paged_kv_element_offset<qsa::kHeadDim, Geometry::kKvHeads>(
                                                  0, h, u, col)));
            } else if (tid < 64) {
                const int col = (tid - 32) * 8;
                const auto* sv = static_cast<const __nv_bfloat16*>(table.src_v[layer]);
                auto* dv       = static_cast<__nv_bfloat16*>(table.dst_v[layer]);
                store_vec(dv + paged_kv_element_offset<qsa::kHeadDim, Geometry::kKvHeads>(
                                   dst_page, h, dst_off, col),
                          load_vec<int4>(sv + paged_kv_element_offset<qsa::kHeadDim, Geometry::kKvHeads>(
                                                  0, h, u, col)));
            }
        }
    }

    // 2. Copy raw indexer key (128 BF16 = 16 x int4) into per-slot ring at pos % 16.
    if (tid >= 64 && tid < 80 && table.dst_ring_pool[layer] != nullptr &&
        table.src_idx_raw[layer] != nullptr) {
        const int chunk = tid - 64;
        const __nv_bfloat16* sr =
            table.src_idx_raw[layer] + static_cast<std::int64_t>(u) * qsa::kIdxDim + chunk * 8;
        __nv_bfloat16* dr = table.dst_ring_pool[layer] +
                            (static_cast<std::int64_t>(slot) * qsa::kRing + (pos % qsa::kRing)) *
                                qsa::kIdxDim +
                            chunk * 8;
        store_vec(dr, load_vec<int4>(sr));
    }

    // 3. If pos completes a 4-token block (pos % 4 == 3), copy branch-local block key -> block_keys.
    if (tid >= 80 && tid < 96 && (pos & (qsa::kBlock - 1)) == (qsa::kBlock - 1) &&
        table.dst_block_keys[layer] != nullptr && table.src_idx_blk[layer] != nullptr) {
        const int blk      = pos / qsa::kBlock;
        const int bi       = blk - (p0 / qsa::kBlock);
        const int chunk    = tid - 80;
        const int phys_blk = paged_indexer_physical_block(blk, block_table);
        const __nv_bfloat16* sb =
            table.src_idx_blk[layer] +
            (static_cast<std::int64_t>(u) * 2 + bi) * qsa::kIdxDim + chunk * 8;
        __nv_bfloat16* db =
            table.dst_block_keys[layer] + static_cast<std::int64_t>(phys_blk) * qsa::kIdxDim +
            chunk * 8;
        store_vec(db, load_vec<int4>(sb));
    }
}

template <int KvHeads>
void launch_tree_commit(const QsaTreeCommitTable& table, QsaKvFormat format,
                        const SpecTreeCommit* commit_dev, const int32_t* block_table_dev,
                        cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(table.num_layers), static_cast<unsigned>(kSpecTreeMaxDepth));
    if (format == QsaKvFormat::K8V8) {
        qsa_tree_commit_kernel<QsaKvFormat::K8V8, KvHeads><<<grid, 128, 0, stream>>>(
            table, commit_dev, block_table_dev);
    } else if (format == QsaKvFormat::K8V4) {
        qsa_tree_commit_kernel<QsaKvFormat::K8V4, KvHeads><<<grid, 128, 0, stream>>>(
            table, commit_dev, block_table_dev);
    } else {
        qsa_tree_commit_kernel<QsaKvFormat::BF16, KvHeads><<<grid, 128, 0, stream>>>(
            table, commit_dev, block_table_dev);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

size_t qsa_tree_scratch_bytes(QsaKvFormat format, int32_t kv_heads) {
    require_kv_heads(kv_heads, "qsa_tree_scratch_bytes");
    const std::size_t kv_one = qsa_kv_layer_bytes(format, kQsaKvPageTokens, kv_heads);
    const std::size_t raw_one =
        align_plane_up(static_cast<std::size_t>(kSpecTreeMaxNodes) * qsa::kIdxDim * sizeof(__nv_bfloat16));
    const std::size_t blk_one =
        align_plane_up(static_cast<std::size_t>(kSpecTreeMaxNodes) * 2 * qsa::kIdxDim * sizeof(__nv_bfloat16));
    return static_cast<std::size_t>(kQsaTreeLayers) * (kv_one + raw_one + blk_one);
}

QsaTreeScratch qsa_tree_scratch_bind(QsaKvFormat format, int32_t kv_heads, void* base,
                                     size_t bytes) {
    require_kv_heads(kv_heads, "qsa_tree_scratch_bind");
    const std::size_t need = qsa_tree_scratch_bytes(format, kv_heads);
    if (base == nullptr || bytes < need) {
        throw std::invalid_argument("qsa_tree_scratch_bind: buffer too small");
    }
    const std::size_t kv_one = qsa_kv_layer_bytes(format, kQsaKvPageTokens, kv_heads);
    const std::size_t raw_one =
        align_plane_up(static_cast<std::size_t>(kSpecTreeMaxNodes) * qsa::kIdxDim * sizeof(__nv_bfloat16));
    const std::size_t blk_one =
        align_plane_up(static_cast<std::size_t>(kSpecTreeMaxNodes) * 2 * qsa::kIdxDim * sizeof(__nv_bfloat16));
    auto* p = static_cast<std::uint8_t*>(base);
    QsaTreeScratch sc;
    for (int32_t l = 0; l < kQsaTreeLayers; ++l) {
        sc.kv[l] = qsa_kv_cache_view(format, p, kQsaKvPageTokens, kv_heads);
        p += kv_one;
        sc.idx_raw[l] = reinterpret_cast<__nv_bfloat16*>(p);
        p += raw_one;
        sc.idx_blk[l] = reinterpret_cast<__nv_bfloat16*>(p);
        p += blk_one;
    }
    return sc;
}

void qsa_qk_norm_rope_tree_append(const QsaKvCache& tree_kv, const __nv_bfloat16* qkv,
                                  const float* q_norm, const float* k_norm,
                                  const int32_t* positions, int32_t M, __nv_bfloat16* q_out,
                                  __nv_bfloat16* k_scratch, cudaStream_t stream,
                                  const int32_t* rope_delta_dev) {
    if (M <= 0) return;
    require_kv_heads(tree_kv.kv_heads, "qsa_qk_norm_rope_tree_append");
    if (tree_kv.format == QsaKvFormat::K8V8) {
        if (tree_kv.kv_heads == 2) {
            constexpr int kUnits = qsa::TpGeometry<2>::kHeads + 2 * qsa::TpGeometry<2>::kKvHeads;
            CUDA_CHECK(pdl_launch(qsa_qk_norm_rope_kv_append_k8v8_kernel<2, true>,
                                  dim3(static_cast<unsigned>(M * kUnits)), dim3(32), 0, stream, qkv,
                                  q_norm, k_norm, positions, static_cast<const int32_t*>(nullptr),
                                  0, 0, static_cast<const int32_t*>(nullptr), 0, rope_delta_dev,
                                  reinterpret_cast<__nv_bfloat162*>(q_out),
                                  static_cast<std::uint8_t*>(tree_kv.k),
                                  static_cast<std::uint8_t*>(tree_kv.v),
                                  static_cast<__half*>(tree_kv.k_scale),
                                  static_cast<__half*>(tree_kv.v_scale)));
        } else {
            constexpr int kUnits = qsa::TpGeometry<1>::kHeads + 2 * qsa::TpGeometry<1>::kKvHeads;
            CUDA_CHECK(pdl_launch(qsa_qk_norm_rope_kv_append_k8v8_kernel<1, true>,
                                  dim3(static_cast<unsigned>(M * kUnits)), dim3(32), 0, stream, qkv,
                                  q_norm, k_norm, positions, static_cast<const int32_t*>(nullptr),
                                  0, 0, static_cast<const int32_t*>(nullptr), 0, rope_delta_dev,
                                  reinterpret_cast<__nv_bfloat162*>(q_out),
                                  static_cast<std::uint8_t*>(tree_kv.k),
                                  static_cast<std::uint8_t*>(tree_kv.v),
                                  static_cast<__half*>(tree_kv.k_scale),
                                  static_cast<__half*>(tree_kv.v_scale)));
        }
        return;
    }
    const int64_t value_col = tree_kv.kv_heads == 2 ? qsa::TpGeometry<2>::kValueCol
                                                    : qsa::TpGeometry<1>::kValueCol;
    const int64_t qkv_ld    = tree_kv.kv_heads == 2 ? qsa::TpGeometry<2>::kQkvLd
                                                    : qsa::TpGeometry<1>::kQkvLd;
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, M, q_out, k_scratch, stream, tree_kv.kv_heads,
                     nullptr, 0, rope_delta_dev);
    const int blocks = (M * tree_kv.kv_heads + kWarps - 1) / kWarps;
    if (tree_kv.format == QsaKvFormat::K8V4) {
        if (tree_kv.kv_heads == 2) {
            CUDA_CHECK(pdl_launch(qsa_kv_append_k8v4_kernel<2, true>,
                                  dim3(static_cast<unsigned>(blocks)), dim3(kWarps * 32), 0, stream,
                                  k_scratch, qkv + value_col, qkv_ld, positions,
                                  static_cast<const int32_t*>(nullptr), 0, 0,
                                  static_cast<std::uint8_t*>(tree_kv.k),
                                  static_cast<std::uint8_t*>(tree_kv.v),
                                  static_cast<__half*>(tree_kv.k_scale),
                                  static_cast<std::uint8_t*>(tree_kv.v_scale), M));
        } else {
            CUDA_CHECK(pdl_launch(qsa_kv_append_k8v4_kernel<1, true>,
                                  dim3(static_cast<unsigned>(blocks)), dim3(kWarps * 32), 0, stream,
                                  k_scratch, qkv + value_col, qkv_ld, positions,
                                  static_cast<const int32_t*>(nullptr), 0, 0,
                                  static_cast<std::uint8_t*>(tree_kv.k),
                                  static_cast<std::uint8_t*>(tree_kv.v),
                                  static_cast<__half*>(tree_kv.k_scale),
                                  static_cast<std::uint8_t*>(tree_kv.v_scale), M));
        }
    } else {
        if (tree_kv.kv_heads == 2) {
            CUDA_CHECK(pdl_launch(qsa_kv_append_bf16_kernel<2, true>,
                                  dim3(static_cast<unsigned>(blocks)), dim3(kWarps * 32), 0, stream,
                                  k_scratch, qkv + value_col, qkv_ld, positions,
                                  static_cast<const int32_t*>(nullptr), 0, 0,
                                  static_cast<__nv_bfloat16*>(tree_kv.k),
                                  static_cast<__nv_bfloat16*>(tree_kv.v), M));
        } else {
            CUDA_CHECK(pdl_launch(qsa_kv_append_bf16_kernel<1, true>,
                                  dim3(static_cast<unsigned>(blocks)), dim3(kWarps * 32), 0, stream,
                                  k_scratch, qkv + value_col, qkv_ld, positions,
                                  static_cast<const int32_t*>(nullptr), 0, 0,
                                  static_cast<__nv_bfloat16*>(tree_kv.k),
                                  static_cast<__nv_bfloat16*>(tree_kv.v), M));
        }
    }
}

void qsa_tree_commit(const QsaTreeCommitTable& table, QsaKvFormat format, int32_t kv_heads,
                     const SpecTreeCommit* commit_dev, const int32_t* block_table_dev,
                     cudaStream_t stream) {
    if (table.num_layers <= 0) return;
    require_kv_heads(kv_heads, "qsa_tree_commit");
    if (kv_heads == 2) {
        launch_tree_commit<2>(table, format, commit_dev, block_table_dev, stream);
    } else {
        launch_tree_commit<1>(table, format, commit_dev, block_table_dev, stream);
    }
}

}  // namespace qwengine::kernels
