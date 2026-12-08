// Modified for qwengine from cinference:src/ops/linear_attention/gated_delta_net/recurrent.cuh @ 383e5db. See NOTICE.
//
// qwengine changes: single sequence, fixed 16/48 head geometry, strided q/k/v views into the conv
// output, device-resident slot/commit control, and one staged kernel shared by the T=1 decode,
// the verify record and the fold so that their arithmetic is identical by construction. Every
// multiply-add in the recurrence is an explicit fmaf, so no path depends on compiler contraction.

#pragma once

#include "kernels/common/pdl.cuh"
#include "kernels/gdn/common.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::gdn {

inline constexpr int kDvPerWarp = 4;
inline constexpr int kNumWarps  = 4;
inline constexpr int kBlockDv   = kNumWarps * kDvPerWarp;
inline constexpr int kQkPerLane = kStateDim / kWarpSize;
inline constexpr int kStateTiles = kStateDim / kBlockDv;
inline constexpr int kGroup      = kValueHeadCount / kQkHeadCount;
inline constexpr int kMaxWidth   = gdn_dims::kMaxRecordWidth;

inline constexpr float kQkL2NormEps = 1.0e-6f;
inline constexpr float kOutputScale = 0.08838834764831845f; // 1/sqrt(128)

static_assert(kStateDim % kWarpSize == 0);
static_assert(kQkPerLane == 4);
static_assert(kStateTiles == 8);
static_assert(kGroup == 2);

using gdn_dims::kConvChannels;
using gdn_dims::kLayers;

struct RawQkLane {
    Bf16x4Pack bits;
    float value[kQkPerLane];
};

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const __nv_bfloat16* base,
                                                      std::uint32_t dqk_base) {
    RawQkLane out;
    out.bits        = load_vec<Bf16x4Pack>(base + dqk_base);
    const float2 lo = bf16x2_to_float2(out.bits.pair[0]);
    const float2 hi = bf16x2_to_float2(out.bits.pair[1]);
    out.value[0]    = lo.x;
    out.value[1]    = lo.y;
    out.value[2]    = hi.x;
    out.value[3]    = hi.y;
    return out;
}

// Lane partial of a 128-wide head's sum of squares.
__device__ __forceinline__ float lane_sumsq(const float (&value)[kQkPerLane]) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) { sum = fmaf(value[i], value[i], sum); }
    return sum;
}

// Normalization scale of one head, formed on lane 0 and broadcast (all paths use this form).
__device__ __forceinline__ float head_l2_scale(float lane_partial, int lane) {
    const float sum = warp_reduce_sum(lane_partial);
    float inv       = lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
    return __shfl_sync(kFullWarpMask, inv, 0);
}

__device__ __forceinline__ void row_partials(const float (&state)[kDvPerWarp][kQkPerLane],
                                             const float (&vec)[kQkPerLane],
                                             float (&partial)[kDvPerWarp]) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        partial[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { partial[r] = fmaf(state[r][c], vec[c], partial[r]); }
    }
}

// Sums the lane partials of a warp's four state rows with the pairwise tree of four warp_sum
// butterflies (offsets 16, 8, 4, 2, 1), exchanging only the rows a lane keeps: two rows at offset
// 16, one at offset 8, then one row to the end. Floating-point addition is commutative, so each
// row sum equals its warp_sum result bit for bit, with six shuffles instead of twenty. Returns the
// sum of row (lane >> 3) & 3, which lanes 8r..8r+7 hold for row r.
__device__ __forceinline__ float gdn_row_sums(const float (&partial)[kDvPerWarp], int lane) {
    static_assert(kDvPerWarp == 4 && kWarpSize == 32);
    const bool upper16 = (lane & 16) != 0;
    const float pair0  = (upper16 ? partial[2] : partial[0]) +
                         __shfl_xor_sync(kFullWarpMask, upper16 ? partial[0] : partial[2], 16);
    const float pair1  = (upper16 ? partial[3] : partial[1]) +
                         __shfl_xor_sync(kFullWarpMask, upper16 ? partial[1] : partial[3], 16);
    const bool upper8  = (lane & 8) != 0;
    float sum =
        (upper8 ? pair1 : pair0) + __shfl_xor_sync(kFullWarpMask, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
    return sum;
}

__device__ __forceinline__ float gdn_delta(float beta, float value, float alpha, float projection) {
    return beta * fmaf(-alpha, projection, value);
}

__device__ __forceinline__ float gdn_update(float alpha, float state, float delta, float key) {
    return fmaf(delta, key, alpha * state);
}

__device__ __forceinline__ void load_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                                                const float* head_base, std::uint32_t dv_base,
                                                std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_vec(state[r], load_vec<float4>(head_base +
                                             static_cast<std::int64_t>(dv_base + r) * kStateDim +
                                             dqk_base));
    }
}

__device__ __forceinline__ void load_state_tile_cg(float (&state)[kDvPerWarp][kQkPerLane],
                                                   const float* head_base, std::uint32_t dv_base,
                                                   std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float* ptr = head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base;
        asm volatile("ld.global.cg.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                     : "=f"(state[r][0]), "=f"(state[r][1]), "=f"(state[r][2]), "=f"(state[r][3])
                     : "l"(ptr));
    }
}

__device__ __forceinline__ void load_state_tile_cs(float (&state)[kDvPerWarp][kQkPerLane],
                                                   const float* head_base, std::uint32_t dv_base,
                                                   std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float* ptr = head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base;
        asm volatile("ld.global.cs.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                     : "=f"(state[r][0]), "=f"(state[r][1]), "=f"(state[r][2]), "=f"(state[r][3])
                     : "l"(ptr));
    }
}

__device__ __forceinline__ void store_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                 float* head_base, std::uint32_t dv_base,
                                                 std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_vec(head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base,
                  load_vec<float4>(state[r]));
    }
}

__device__ __forceinline__ void store_state_tile_cs(const float (&state)[kDvPerWarp][kQkPerLane],
                                                    float* head_base, std::uint32_t dv_base,
                                                    std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        float* ptr = head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base;
        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                     :
                     : "l"(ptr), "f"(state[r][0]), "f"(state[r][1]), "f"(state[r][2]),
                       "f"(state[r][3]));
    }
}

template <int TpSize = 1>
__device__ __forceinline__ std::int64_t state_layer_offset(std::int32_t slot, std::int32_t layer) {
    return (static_cast<std::int64_t>(slot) * kLayers + layer) *
           static_cast<std::int64_t>(TpGeometry<TpSize>::kRecurrentLayerElems);
}

template <int TpSize = 1>
__device__ __forceinline__ std::int64_t conv_layer_offset(std::int32_t slot, std::int32_t layer) {
    return (static_cast<std::int64_t>(slot) * kLayers + layer) *
           static_cast<std::int64_t>(TpGeometry<TpSize>::kConvLayerElems);
}

// Record column of (batch_idx, layer, token) in every record plane.
__device__ __forceinline__ std::int64_t record_column(std::int32_t batch_idx, std::int32_t layer,
                                                      std::int32_t token) {
    return (static_cast<std::int64_t>(batch_idx) * kLayers + layer) * kMaxWidth + token;
}

// ---------------------------------------------------------------------------------------------
// Staged form (decode T=1, verify record T<=16, fold). One CTA owns one value head and a 16-row
// state tile (4 warps x 4 rows, each lane 4 key columns). The CTA copies its whole raw block into
// shared memory with independent asynchronous copies, forms each Q/K column's normalization scale
// once, and runs the per-token transition from shared memory.

enum class StagedMode { Decode, Record, Fold };

struct StagedParams {
    // Decode/Record sources: q/k/v views with a shared row stride, g/beta [T][v_heads].
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    std::int64_t qkv_ld;
    const float* g;
    const float* beta;
    // Records (written by Record, read by Fold).
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    const __nv_bfloat16* conv_record;
    // State pool.
    float* recurrent;
    __nv_bfloat16* conv_state;
    const GdnStepControl* control;
    const std::int32_t* active_slots;  // [B] for batched modes (nullptr for single-seq)
    const std::int32_t* dst_slots;     // [B] optional for batched fold (nullptr => active_slots)
    const std::int32_t* commit_counts; // [B] for batched fold
    const SpecTreeDesc* tree;          // tree record mode
    const SpecTreeCommit* tree_commit; // tree fold mode
    __nv_bfloat16* out;
    std::int32_t layer; // Decode/Record (or Fold layer_begin)
    std::int32_t width;
    std::int32_t layer_end;  // Fold exclusive upper bound (default kLayers)
    std::int32_t batch_size; // B (1 for single-seq)
};

// Fold: conv history of the committed prefix, tail3(source history ‖ record[0:commit]).
template <int TpSize>
__device__ __forceinline__ void fold_conv_history(const StagedParams& p, std::int32_t batch_idx,
                                                  std::int32_t layer, std::int32_t tile_block,
                                                  int tid, std::int32_t src_slot,
                                                  std::int32_t dst_slot, std::int32_t commit) {
    using G = TpGeometry<TpSize>;
    if (tile_block >= G::kConvC / 128) { return; }
    const std::int32_t channel = tile_block * 128 + tid;
    const __nv_bfloat16* source =
        p.conv_state + conv_layer_offset<TpSize>(src_slot, layer) + channel;
    __nv_bfloat16* destination =
        p.conv_state + conv_layer_offset<TpSize>(dst_slot, layer) + channel;
    const __nv_bfloat16* record =
        p.conv_record + record_column(batch_idx, layer, 0) * G::kConvC + channel;
    const auto tap = [&](std::int32_t token) {
        return record[static_cast<std::int64_t>(token) * G::kConvC];
    };
    __nv_bfloat16 h0;
    __nv_bfloat16 h1;
    __nv_bfloat16 h2;
    if (commit == 0) {
        h0 = source[0];
        h1 = source[G::kConvC];
        h2 = source[2 * G::kConvC];
    } else if (commit == 1) {
        h0 = source[G::kConvC];
        h1 = source[2 * G::kConvC];
        h2 = tap(0);
    } else if (commit == 2) {
        h0 = source[2 * G::kConvC];
        h1 = tap(0);
        h2 = tap(1);
    } else {
        h0 = tap(commit - 3);
        h1 = tap(commit - 2);
        h2 = tap(commit - 1);
    }
    destination[0]             = h0;
    destination[G::kConvC]     = h1;
    destination[2 * G::kConvC] = h2;
}

// Zero-smem, zero-barrier T=1 decode path: prefetches the recurrent state tile before pdl_wait()
// (overlapping gdn_conv + gdn_gating), then runs bit-exact FP32 recurrence in registers.
template <int TpSize, bool Batched>
__device__ __forceinline__ void staged_decode_fast(const StagedParams& p, int tile,
                                                   std::int32_t batch_idx) {
    using G = TpGeometry<TpSize>;
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % G::kVHeads);
    const std::int32_t state_tile  = tile / G::kVHeads;
    const std::uint32_t qk_head    = value_head / G::kGroup;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    pdl_trigger();
    const std::int32_t src_slot =
        Batched ? pdl_load_settled(&p.active_slots[batch_idx])
                : pdl_load_settled(&p.control->source_slot);
    if constexpr (Batched) {
        if (src_slot < 0) {
            pdl_wait();
            return;
        }
    }
    float* const state_ptr =
        p.recurrent + state_layer_offset<TpSize>(src_slot, p.layer) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    if constexpr (Batched) {
        if (p.batch_size >= 4) {
            load_state_tile_cs(state, state_ptr, dv_base, dqk_base);
        } else {
            load_state_tile_cg(state, state_ptr, dv_base, dqk_base);
        }
    } else {
        load_state_tile_cg(state, state_ptr, dv_base, dqk_base);
    }
    pdl_wait();

    const std::int64_t tok_qkv = Batched ? (static_cast<std::int64_t>(batch_idx) * p.qkv_ld) : 0;
    const std::int64_t tok_g   = Batched ? (static_cast<std::int64_t>(batch_idx) * G::kVHeads) : 0;
    const std::int64_t tok_out =
        Batched ? (static_cast<std::int64_t>(batch_idx) * G::kValueDim) : 0;

    const __nv_bfloat16* const k_ptr =
        pdl_coherent(p.k) + tok_qkv + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const q_ptr =
        pdl_coherent(p.q) + tok_qkv + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const v_ptr =
        pdl_coherent(p.v) + tok_qkv + static_cast<std::int64_t>(value_head) * kStateDim;
    const RawQkLane key_lane   = load_raw_qk_lane(k_ptr, dqk_base);
    const float key_factor     = head_l2_scale(lane_sumsq(key_lane.value), lane);
    const RawQkLane query_lane = load_raw_qk_lane(q_ptr, dqk_base);
    const float query_factor   = head_l2_scale(lane_sumsq(query_lane.value), lane);
    const float alpha          = expf(pdl_coherent(p.g)[tok_g + value_head]);
    const float beta           = pdl_coherent(p.beta)[tok_g + value_head];

    float key[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }

    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
    float partial[kDvPerWarp];
    row_partials(state, key, partial);
    const float projection  = gdn_row_sums(partial, lane);
    const float v_r         = __bfloat162float(v_ptr[dv_base + owned_row]);
    const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
        }
    }

    float query[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { query[c] = query_lane.value[c] * query_factor; }
    row_partials(state, query, partial);
    const float attn_val = gdn_row_sums(partial, lane);
    if ((lane & 7) == 0) {
        p.out[tok_out + static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
            __float2bfloat16(attn_val * kOutputScale);
    }
    if constexpr (Batched) {
        if (p.batch_size >= 4) {
            store_state_tile_cs(state, state_ptr, dv_base, dqk_base);
        } else {
            store_state_tile(state, state_ptr, dv_base, dqk_base);
        }
    } else {
        store_state_tile(state, state_ptr, dv_base, dqk_base);
    }
}

// Verify record path: prefetches the recurrent state tile before pdl_wait() (overlapping
// gdn_conv_record + gdn_gating), stages all tokens via cp_async into smem (avoiding L1 thrash on
// coherent strided views), and uses #pragma unroll 1 to keep register pressure low for PDL overlap.
template <int TpSize, bool Batched>
__device__ __forceinline__ void staged_record_fast(const StagedParams& p, int tile,
                                                   std::int32_t batch_idx) {
    using G = TpGeometry<TpSize>;
    constexpr int kThreads        = kWarpSize * kNumWarps;
    constexpr int kPacksPerColumn = kStateDim / 8;

    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWarpSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % G::kVHeads);
    const std::int32_t state_tile  = tile / G::kVHeads;
    const std::uint32_t qk_head    = value_head / G::kGroup;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    __shared__ __align__(16) __nv_bfloat16 key_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 query_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 value_raw[kMaxWidth][kBlockDv];
    __shared__ float key_scale[kMaxWidth];
    __shared__ float query_scale[kMaxWidth];
    __shared__ float decay[kMaxWidth];
    __shared__ __align__(8) uint2 gate_raw[kMaxWidth];

    pdl_trigger();
    const std::int32_t src_slot =
        Batched ? pdl_load_settled(&p.active_slots[batch_idx])
                : pdl_load_settled(&p.control->source_slot);
    if constexpr (Batched) {
        if (src_slot < 0) {
            pdl_wait();
            return;
        }
    }
    const float* const state_read =
        p.recurrent + state_layer_offset<TpSize>(src_slot, p.layer) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    if constexpr (Batched) {
        if (p.batch_size >= 4) {
            load_state_tile_cs(state, state_read, dv_base, dqk_base);
        } else {
            load_state_tile_cg(state, state_read, dv_base, dqk_base);
        }
    } else {
        load_state_tile_cg(state, state_read, dv_base, dqk_base);
    }
    pdl_wait();

    const std::int32_t valid = p.width;
    const std::int64_t tok0  = Batched ? (static_cast<std::int64_t>(batch_idx) * valid) : 0;

    const __nv_bfloat16* const key_base =
        pdl_coherent(p.k) + tok0 * p.qkv_ld + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const query_base =
        pdl_coherent(p.q) + tok0 * p.qkv_ld + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const value_base =
        pdl_coherent(p.v) + tok0 * p.qkv_ld + static_cast<std::int64_t>(value_head) * kStateDim;
    const float* const g_ptr    = pdl_coherent(p.g) + tok0 * G::kVHeads;
    const float* const beta_ptr = pdl_coherent(p.beta) + tok0 * G::kVHeads;
    __nv_bfloat16* const out_seq = p.out + tok0 * G::kValueDim;

    for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
        const int token = task / kPacksPerColumn;
        const int pack  = task - token * kPacksPerColumn;
        cp_async<16>(&key_raw[token][pack * 8], key_base + token * p.qkv_ld + pack * 8);
        cp_async<16>(&query_raw[token][pack * 8], query_base + token * p.qkv_ld + pack * 8);
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        cp_async<16>(&value_raw[token][pack * 8],
                     value_base + token * p.qkv_ld + tile_dv + pack * 8);
    }
    for (int token = thread; token < valid; token += kThreads) {
        const std::int64_t offset = static_cast<std::int64_t>(token) * G::kVHeads + value_head;
        cp_async<4>(&gate_raw[token].x, g_ptr + offset);
        cp_async<4>(&gate_raw[token].y, beta_ptr + offset);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    for (int token = warp; token < valid; token += kNumWarps) {
        const RawQkLane key   = load_raw_qk_lane(key_raw[token], dqk_base);
        const float ks        = head_l2_scale(lane_sumsq(key.value), lane);
        const RawQkLane query = load_raw_qk_lane(query_raw[token], dqk_base);
        const float qs        = head_l2_scale(lane_sumsq(query.value), lane);
        if (lane == 0) {
            key_scale[token]   = ks;
            query_scale[token] = qs;
            decay[token]       = expf(__uint_as_float(gate_raw[token].x));
        }
    }

    if (state_tile == 0 && (value_head & 1u) == 0u) {
        for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
            const int token = task / kPacksPerColumn;
            const int pack  = task - token * kPacksPerColumn;
            __nv_bfloat16* destination =
                p.key_record + record_column(batch_idx, p.layer, token) * G::kKeyDim +
                static_cast<std::int64_t>(qk_head) * kStateDim;
            store_vec(destination + pack * 8, load_vec<uint4>(&key_raw[token][pack * 8]));
        }
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        __nv_bfloat16* destination =
            p.value_record + record_column(batch_idx, p.layer, token) * G::kValueDim +
            static_cast<std::int64_t>(value_head) * kStateDim;
        store_vec(destination + tile_dv + pack * 8, load_vec<uint4>(&value_raw[token][pack * 8]));
    }
    if (state_tile == 0) {
        for (int token = thread; token < valid; token += kThreads) {
            p.gate_record[record_column(batch_idx, p.layer, token) * G::kVHeads + value_head] =
                gate_raw[token];
        }
    }
    __syncthreads();

    const int local_dv  = warp * kDvPerWarp;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
#pragma unroll 1
    for (std::int32_t token = 0; token < valid; ++token) {
        const RawQkLane key_lane = load_raw_qk_lane(key_raw[token], dqk_base);
        const float key_factor   = key_scale[token];
        float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }
        const float alpha = decay[token];
        const float beta  = __uint_as_float(gate_raw[token].y);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float v_r         = __bfloat162float(value_raw[token][local_dv + owned_row]);
        const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        const RawQkLane query_lane = load_raw_qk_lane(query_raw[token], dqk_base);
        const float query_factor   = query_scale[token];
        float query[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { query[c] = query_lane.value[c] * query_factor; }
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            out_seq[static_cast<std::int64_t>(token) * G::kValueDim +
                    static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
}

// Zero-smem, zero-barrier background fold tile: minimal SM footprint so bg_stream interferes less
// with concurrent drafting.
template <int TpSize>
__device__ __forceinline__ void staged_fold_fast(const StagedParams& p, std::int32_t batch_idx,
                                                 std::int32_t src_slot, std::int32_t dst_slot,
                                                 std::int32_t valid, int tile) {
    using G = TpGeometry<TpSize>;
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWarpSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % G::kVHeads);
    const std::int32_t z           = tile / G::kVHeads;
    const std::uint32_t qk_head    = value_head / G::kGroup;
    const std::int32_t layer       = z / kStateTiles;
    const std::int32_t state_tile  = z % kStateTiles;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    if (src_slot < 0 || dst_slot < 0) return;
    if (valid <= 0 && src_slot == dst_slot) return;

    const float* const state_read =
        p.recurrent + state_layer_offset<TpSize>(src_slot, layer) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile_cs(state, state_read, dv_base, dqk_base);

    const __nv_bfloat16* const key_base =
        p.key_record + record_column(batch_idx, layer, 0) * G::kKeyDim +
        static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const value_base =
        p.value_record + record_column(batch_idx, layer, 0) * G::kValueDim +
        static_cast<std::int64_t>(value_head) * kStateDim;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

#pragma unroll 1
    for (std::int32_t token = 0; token < valid; ++token) {
        const RawQkLane key_lane =
            load_raw_qk_lane(key_base + static_cast<std::int64_t>(token) * G::kKeyDim, dqk_base);
        const float key_factor = head_l2_scale(lane_sumsq(key_lane.value), lane);
        const uint2 gate =
            p.gate_record[record_column(batch_idx, layer, token) * G::kVHeads + value_head];
        const float alpha = expf(__uint_as_float(gate.x));
        const float beta  = __uint_as_float(gate.y);
        const float v_r   = __bfloat162float(
            value_base[static_cast<std::int64_t>(token) * G::kValueDim + dv_base + owned_row]);

        float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }
        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }
    }

    store_state_tile_cs(state,
                        p.recurrent + state_layer_offset<TpSize>(dst_slot, layer) + head_offset,
                        dv_base, dqk_base);
    fold_conv_history<TpSize>(p, batch_idx, layer,
                              static_cast<std::int32_t>(value_head) * kStateTiles + state_tile,
                              thread, src_slot, dst_slot, valid);
}

// Contiguous full-head fold: one CTA owns all 8 state tiles (64 KiB contiguous) of one
// (batch, layer, value_head), normalizing keys & computing expf(g) ONCE into smem (8x less
// redundant key/gate traffic) and double-buffering the 8 tile loads/stores with streaming
// ld.global.cs.L2::256B + st.global.cs for open-page LPDDR5x bursts and zero L2 thrash.
template <int TpSize>
__device__ __forceinline__ void staged_fold_head_fast(const StagedParams& p, std::int32_t batch_idx,
                                                      std::int32_t src_slot, std::int32_t dst_slot,
                                                      std::int32_t valid, std::int32_t layer,
                                                      std::uint32_t value_head) {
    using G = TpGeometry<TpSize>;
    static_assert(G::kConvC / 128 == 2 * G::kVHeads, "conv channels per value head mismatch");
    if (src_slot < 0 || dst_slot < 0) return;
    if (valid <= 0 && src_slot == dst_slot) return;

    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWarpSize + lane;
    const std::uint32_t qk_head    = value_head / G::kGroup;
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    __shared__ __align__(16) float s_key[kMaxWidth][kStateDim];
    __shared__ float s_alpha[kMaxWidth];
    __shared__ float s_beta[kMaxWidth];

    const __nv_bfloat16* const key_base =
        p.key_record + record_column(batch_idx, layer, 0) * G::kKeyDim +
        static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const value_base =
        p.value_record + record_column(batch_idx, layer, 0) * G::kValueDim +
        static_cast<std::int64_t>(value_head) * kStateDim;

    for (std::int32_t token = warp; token < valid; token += kNumWarps) {
        const RawQkLane key_lane =
            load_raw_qk_lane(key_base + static_cast<std::int64_t>(token) * G::kKeyDim, dqk_base);
        const float key_factor = head_l2_scale(lane_sumsq(key_lane.value), lane);
        __align__(16) float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }
        store_vec(&s_key[token][dqk_base], load_vec<float4>(key));
        if (lane == 0) {
            const uint2 gate =
                p.gate_record[record_column(batch_idx, layer, token) * G::kVHeads + value_head];
            s_alpha[token] = expf(__uint_as_float(gate.x));
            s_beta[token]  = __uint_as_float(gate.y);
        }
    }

    const float* const state_read =
        p.recurrent + state_layer_offset<TpSize>(src_slot, layer) + head_offset;
    float* const state_write =
        p.recurrent + state_layer_offset<TpSize>(dst_slot, layer) + head_offset;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

    __align__(16) float cur_state[kDvPerWarp][kQkPerLane];
    __align__(16) float nxt_state[kDvPerWarp][kQkPerLane];
    load_state_tile_cs(cur_state, state_read, static_cast<std::uint32_t>(warp * kDvPerWarp),
                       dqk_base);
    __syncthreads();

#pragma unroll 1
    for (int st = 0; st < kStateTiles; ++st) {
        const std::uint32_t dv_base = static_cast<std::uint32_t>(st * kBlockDv + warp * kDvPerWarp);
        if (st + 1 < kStateTiles) {
            load_state_tile_cs(nxt_state, state_read,
                               static_cast<std::uint32_t>((st + 1) * kBlockDv + warp * kDvPerWarp),
                               dqk_base);
        }
#pragma unroll 1
        for (std::int32_t token = 0; token < valid; ++token) {
            __align__(16) float key[kQkPerLane];
            store_vec(key, load_vec<float4>(&s_key[token][dqk_base]));
            const float alpha = s_alpha[token];
            const float beta  = s_beta[token];
            const float v_r   = __bfloat162float(
                value_base[static_cast<std::int64_t>(token) * G::kValueDim + dv_base + owned_row]);
            float partial[kDvPerWarp];
            row_partials(cur_state, key, partial);
            const float projection  = gdn_row_sums(partial, lane);
            const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
            for (int r = 0; r < kDvPerWarp; ++r) {
                const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
                for (int c = 0; c < kQkPerLane; ++c) {
                    cur_state[r][c] = gdn_update(alpha, cur_state[r][c], delta, key[c]);
                }
            }
        }
        store_state_tile_cs(cur_state, state_write, dv_base, dqk_base);
        if (st + 1 < kStateTiles) {
#pragma unroll
            for (int r = 0; r < kDvPerWarp; ++r) {
#pragma unroll
                for (int c = 0; c < kQkPerLane; ++c) { cur_state[r][c] = nxt_state[r][c]; }
            }
        }
    }

    fold_conv_history<TpSize>(p, batch_idx, layer, static_cast<std::int32_t>(value_head) * 2,
                              thread, src_slot, dst_slot, valid);
    fold_conv_history<TpSize>(p, batch_idx, layer, static_cast<std::int32_t>(value_head) * 2 + 1,
                              thread, src_slot, dst_slot, valid);
    // Guard persistent-CTA reuse of shared s_key/s_alpha/s_beta across head iterations.
    __syncthreads();
}

template <int TpSize>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 4)
    gdn_fold_head_batched_kernel(const __grid_constant__ StagedParams p) {
    using G = TpGeometry<TpSize>;
    pdl_trigger();
    pdl_wait();
    StagedParams cp  = p;
    cp.active_slots  = pdl_coherent(cp.active_slots);
    cp.dst_slots     = pdl_coherent(cp.dst_slots);
    cp.commit_counts = pdl_coherent(cp.commit_counts);
    cp.key_record    = pdl_coherent(cp.key_record);
    cp.value_record  = pdl_coherent(cp.value_record);
    cp.gate_record   = pdl_coherent(cp.gate_record);
    cp.conv_record   = pdl_coherent(cp.conv_record);
    const int n_layers = cp.layer_end - cp.layer;
    if (gridDim.y > 1 || gridDim.z > 1) {
        const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
        const std::int32_t layer       = cp.layer + static_cast<std::int32_t>(blockIdx.y);
        const std::int32_t b           = static_cast<std::int32_t>(blockIdx.z);
        const std::int32_t src_slot    = cp.active_slots[b];
        const std::int32_t dst_slot    = cp.dst_slots ? cp.dst_slots[b] : src_slot;
        const std::int32_t valid       = min(max(cp.commit_counts[b], 0), cp.width);
        staged_fold_head_fast<TpSize>(cp, b, src_slot, dst_slot, valid, layer, value_head);
        return;
    }
    const int heads_per_seq = n_layers * G::kVHeads;
    const int total_heads   = cp.batch_size * heads_per_seq;
    const int ctas          = static_cast<int>(gridDim.x);
    for (int gh = static_cast<int>(blockIdx.x); gh < total_heads; gh += ctas) {
        const std::int32_t b           = gh / heads_per_seq;
        const int rem                  = gh - b * heads_per_seq;
        const std::int32_t layer       = cp.layer + (rem / G::kVHeads);
        const std::uint32_t value_head = static_cast<std::uint32_t>(rem % G::kVHeads);
        const std::int32_t src_slot    = cp.active_slots[b];
        const std::int32_t dst_slot    = cp.dst_slots ? cp.dst_slots[b] : src_slot;
        const std::int32_t valid       = min(max(cp.commit_counts[b], 0), cp.width);
        staged_fold_head_fast<TpSize>(cp, b, src_slot, dst_slot, valid, layer, value_head);
    }
}

// Decode and record launch one CTA per tile; batched grids put state_tile on blockIdx.x so all 8
// tiles of each 64 KiB contiguous head co-launch onto SMs for DRAM row hits and L2 key sharing.
template <int TpSize, StagedMode Mode, bool Batched = false>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 4)
    gdn_staged_kernel(const __grid_constant__ StagedParams p) {
    using G = TpGeometry<TpSize>;
    if constexpr (Mode == StagedMode::Decode) {
        const int tile = Batched
                             ? static_cast<int>(blockIdx.x * G::kVHeads + blockIdx.y)
                             : static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        const std::int32_t batch = Batched ? static_cast<std::int32_t>(blockIdx.z) : 0;
        staged_decode_fast<TpSize, Batched>(p, tile, batch);
        return;
    }
    if constexpr (Mode == StagedMode::Record) {
        const int tile = Batched
                             ? static_cast<int>(blockIdx.x * G::kVHeads + blockIdx.y)
                             : static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        const std::int32_t batch = Batched ? static_cast<std::int32_t>(blockIdx.z) : 0;
        staged_record_fast<TpSize, Batched>(p, tile, batch);
        return;
    }
    constexpr int kTilesPerLayer = G::kVHeads * kStateTiles;
    const int tile_begin         = p.layer * kTilesPerLayer;
    const int tile_end           = p.layer_end * kTilesPerLayer;
    pdl_trigger();
    pdl_wait();
    if constexpr (!Batched) {
        const GdnStepControl control = *p.control;
        const std::int32_t valid     = min(max(control.commit, 0), p.width);
        const int ctas               = static_cast<int>(gridDim.x * gridDim.z);
        for (int tile = tile_begin + static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
             tile < tile_end; tile += ctas) {
            staged_fold_fast<TpSize>(p, 0, control.source_slot, control.destination_slot, valid,
                                     tile);
        }
    } else {
        const int tiles_per_seq = tile_end - tile_begin;
        if (gridDim.y > 1) {
            const std::int32_t b        = static_cast<std::int32_t>(blockIdx.y);
            const std::int32_t src_slot = p.active_slots[b];
            const std::int32_t dst_slot = p.dst_slots ? p.dst_slots[b] : src_slot;
            const std::int32_t valid    = min(max(p.commit_counts[b], 0), p.width);
            const int ctas              = static_cast<int>(gridDim.x * gridDim.z);
            for (int tile = tile_begin + static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
                 tile < tile_end; tile += ctas) {
                staged_fold_fast<TpSize>(p, b, src_slot, dst_slot, valid, tile);
            }
        } else {
            const int total_tiles = p.batch_size * tiles_per_seq;
            const int ctas        = static_cast<int>(gridDim.x * gridDim.z);
            for (int gt = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x); gt < total_tiles;
                 gt += ctas) {
                const std::int32_t b        = gt / tiles_per_seq;
                const int tile              = tile_begin + (gt - b * tiles_per_seq);
                const std::int32_t src_slot = p.active_slots[b];
                const std::int32_t dst_slot = p.dst_slots ? p.dst_slots[b] : src_slot;
                const std::int32_t valid    = min(max(p.commit_counts[b], 0), p.width);
                staged_fold_fast<TpSize>(p, b, src_slot, dst_slot, valid, tile);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Speculative tree GDN record & fold kernels (1x DRAM state load + <=3 thread-private SMEM
// checkpoints = 24 KiB, total SMEM ~29 KiB -> 3 CTAs/SM on GB10).

template <int TpSize>
__device__ __forceinline__ void staged_record_tree_fast(const StagedParams& p, int tile) {
    using G = TpGeometry<TpSize>;
    constexpr int kThreads        = kWarpSize * kNumWarps;
    constexpr int kPacksPerColumn = kStateDim / 8;

    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWarpSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % G::kVHeads);
    const std::int32_t state_tile  = tile / G::kVHeads;
    const std::uint32_t qk_head    = value_head / G::kGroup;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    __shared__ __align__(16) __nv_bfloat16 key_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 value_raw[kMaxWidth][kBlockDv];
    __shared__ float key_scale[kMaxWidth];
    __shared__ float decay[kMaxWidth];
    __shared__ __align__(8) uint2 gate_raw[kMaxWidth];
    // 3 x 16 x 128 x 4B = 24 KiB thread-private state checkpoints (zero bank conflicts on float4).
    __shared__ __align__(16) float ckpt[kSpecTreeMaxCheckpoints][kNumWarps][kDvPerWarp][kWarpSize][kQkPerLane];
    __shared__ std::int8_t s_dfs_order[kSpecTreeMaxNodes];
    __shared__ std::int8_t s_dfs_load[kSpecTreeMaxNodes];
    __shared__ std::int8_t s_dfs_save[kSpecTreeMaxNodes];
    __shared__ std::int32_t s_num_nodes;

    pdl_trigger();
    const std::int32_t src_slot = pdl_load_settled(&p.tree->active_slot);
    if (src_slot < 0) {
        pdl_wait();
        return;
    }
    const float* const state_read =
        p.recurrent + state_layer_offset<TpSize>(src_slot, p.layer) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile_cg(state, state_read, dv_base, dqk_base);
    pdl_wait();

    const SpecTreeDesc* tree = pdl_coherent(p.tree);
    const std::int32_t valid = p.width;
    if (thread == 0) {
        s_num_nodes = min(max(tree->num_nodes, 1), valid);
    }
    if (thread < valid) {
        s_dfs_order[thread] = tree->dfs_order[thread];
        s_dfs_load[thread]  = tree->dfs_load_slot[thread];
        s_dfs_save[thread]  = tree->dfs_save_slot[thread];
    }

    const __nv_bfloat16* const key_base =
        pdl_coherent(p.k) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const query_base =
        pdl_coherent(p.q) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const value_base =
        pdl_coherent(p.v) + static_cast<std::int64_t>(value_head) * kStateDim;
    const float* const g_ptr    = pdl_coherent(p.g);
    const float* const beta_ptr = pdl_coherent(p.beta);

    for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
        const int token = task / kPacksPerColumn;
        const int pack  = task - token * kPacksPerColumn;
        cp_async<16>(&key_raw[token][pack * 8], key_base + token * p.qkv_ld + pack * 8);
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        cp_async<16>(&value_raw[token][pack * 8],
                     value_base + token * p.qkv_ld + tile_dv + pack * 8);
    }
    for (int token = thread; token < valid; token += kThreads) {
        const std::int64_t offset = static_cast<std::int64_t>(token) * G::kVHeads + value_head;
        cp_async<4>(&gate_raw[token].x, g_ptr + offset);
        cp_async<4>(&gate_raw[token].y, beta_ptr + offset);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int num_nodes = s_num_nodes;
    for (int token = warp; token < num_nodes; token += kNumWarps) {
        const RawQkLane key = load_raw_qk_lane(key_raw[token], dqk_base);
        const float ks      = head_l2_scale(lane_sumsq(key.value), lane);
        if (lane == 0) {
            key_scale[token] = ks;
            decay[token]     = expf(__uint_as_float(gate_raw[token].x));
        }
    }

    if (state_tile == 0 && (value_head & 1u) == 0u) {
        for (int task = thread; task < num_nodes * kPacksPerColumn; task += kThreads) {
            const int token = task / kPacksPerColumn;
            const int pack  = task - token * kPacksPerColumn;
            __nv_bfloat16* destination =
                p.key_record + record_column(0, p.layer, token) * G::kKeyDim +
                static_cast<std::int64_t>(qk_head) * kStateDim;
            store_vec(destination + pack * 8, load_vec<uint4>(&key_raw[token][pack * 8]));
        }
    }
    for (int task = thread; task < num_nodes * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        __nv_bfloat16* destination =
            p.value_record + record_column(0, p.layer, token) * G::kValueDim +
            static_cast<std::int64_t>(value_head) * kStateDim;
        store_vec(destination + tile_dv + pack * 8, load_vec<uint4>(&value_raw[token][pack * 8]));
    }
    if (state_tile == 0) {
        for (int token = thread; token < num_nodes; token += kThreads) {
            p.gate_record[record_column(0, p.layer, token) * G::kVHeads + value_head] =
                gate_raw[token];
        }
    }
    __syncthreads();

    const int local_dv  = warp * kDvPerWarp;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

#pragma unroll 1
    for (int step = 0; step < num_nodes; ++step) {
        const int token   = static_cast<int>(s_dfs_order[step]);
        const int ld_slot = static_cast<int>(s_dfs_load[step]);
        const int sv_slot = static_cast<int>(s_dfs_save[step]);

        if (ld_slot >= 0) {
#pragma unroll
            for (int r = 0; r < kDvPerWarp; ++r) {
                store_vec(state[r], load_vec<float4>(ckpt[ld_slot][warp][r][lane]));
            }
        }

        const RawQkLane key_lane = load_raw_qk_lane(key_raw[token], dqk_base);
        const float key_factor   = key_scale[token];
        float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }
        const float alpha = decay[token];
        const float beta  = __uint_as_float(gate_raw[token].y);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float v_r         = __bfloat162float(value_raw[token][local_dv + owned_row]);
        const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        if (sv_slot >= 0) {
#pragma unroll
            for (int r = 0; r < kDvPerWarp; ++r) {
                store_vec(ckpt[sv_slot][warp][r][lane], load_vec<float4>(state[r]));
            }
        }

        const RawQkLane query_lane =
            load_raw_qk_lane(query_base + static_cast<std::int64_t>(token) * p.qkv_ld, dqk_base);
        const float query_factor = head_l2_scale(lane_sumsq(query_lane.value), lane);
        float query[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { query[c] = query_lane.value[c] * query_factor; }
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * G::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
    if ((lane & 7) == 0) {
        for (int token = num_nodes; token < valid; ++token) {
            p.out[static_cast<std::int64_t>(token) * G::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __ushort_as_bfloat16(0);
        }
    }
}

template <int TpSize>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 3)
    gdn_staged_record_tree_kernel(const __grid_constant__ StagedParams p) {
    const int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
    staged_record_tree_fast<TpSize>(p, tile);
}

template <int TpSize>
__device__ __forceinline__ void fold_conv_history_tree(const StagedParams& p, std::int32_t layer,
                                                       std::int32_t tile_block, int tid,
                                                       std::int32_t slot,
                                                       const SpecTreeCommit& cm) {
    using G = TpGeometry<TpSize>;
    if (tile_block >= G::kConvC / 128) { return; }
    const std::int32_t channel = tile_block * 128 + tid;
    __nv_bfloat16* state_ptr =
        p.conv_state + conv_layer_offset<TpSize>(slot, layer) + channel;
    const __nv_bfloat16* record =
        p.conv_record + record_column(0, layer, 0) * G::kConvC + channel;
    const int commit = min(max(cm.count, 0), kSpecTreeMaxDepth);
    const auto tap   = [&](int step) {
        return record[static_cast<std::int64_t>(cm.path[step]) * G::kConvC];
    };
    __nv_bfloat16 h0, h1, h2;
    if (commit == 0) {
        h0 = state_ptr[0];
        h1 = state_ptr[G::kConvC];
        h2 = state_ptr[2 * G::kConvC];
    } else if (commit == 1) {
        h0 = state_ptr[G::kConvC];
        h1 = state_ptr[2 * G::kConvC];
        h2 = tap(0);
    } else if (commit == 2) {
        h0 = state_ptr[2 * G::kConvC];
        h1 = tap(0);
        h2 = tap(1);
    } else {
        h0 = tap(commit - 3);
        h1 = tap(commit - 2);
        h2 = tap(commit - 1);
    }
    state_ptr[0]             = h0;
    state_ptr[G::kConvC]     = h1;
    state_ptr[2 * G::kConvC] = h2;
}

template <int TpSize>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 4)
    gdn_staged_fold_tree_kernel(const __grid_constant__ StagedParams p) {
    using G                      = TpGeometry<TpSize>;
    constexpr int kTilesPerLayer = G::kVHeads * kStateTiles;
    const int tile_begin         = p.layer * kTilesPerLayer;
    const int tile_end           = p.layer_end * kTilesPerLayer;
    pdl_trigger();
    pdl_wait();
    const SpecTreeCommit cm = *pdl_coherent(p.tree_commit);
    const std::int32_t slot = cm.active_slot;
    const std::int32_t cnt  = min(max(cm.count, 0), kSpecTreeMaxDepth);
    if (slot < 0 || cnt <= 0) return;

    const int lane      = static_cast<int>(threadIdx.x);
    const int warp      = static_cast<int>(threadIdx.y);
    const int thread    = warp * kWarpSize + lane;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
    const int ctas      = static_cast<int>(gridDim.x * gridDim.z);

    for (int tile = tile_begin + static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
         tile < tile_end; tile += ctas) {
        const std::uint32_t value_head = static_cast<std::uint32_t>(tile % G::kVHeads);
        const std::int32_t z           = tile / G::kVHeads;
        const std::uint32_t qk_head    = value_head / G::kGroup;
        const std::int32_t layer       = z / kStateTiles;
        const std::int32_t state_tile  = z % kStateTiles;
        const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
        const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
        const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
        const std::int64_t head_offset =
            static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

        float* const state_ptr = p.recurrent + state_layer_offset<TpSize>(slot, layer) + head_offset;
        __align__(16) float state[kDvPerWarp][kQkPerLane];
        load_state_tile_cg(state, state_ptr, dv_base, dqk_base);

        const __nv_bfloat16* const key_base =
            p.key_record + record_column(0, layer, 0) * G::kKeyDim +
            static_cast<std::int64_t>(qk_head) * kStateDim;
        const __nv_bfloat16* const value_base =
            p.value_record + record_column(0, layer, 0) * G::kValueDim +
            static_cast<std::int64_t>(value_head) * kStateDim;

#pragma unroll 1
        for (int step = 0; step < cnt; ++step) {
            const int token = cm.path[step];
            const RawQkLane key_lane =
                load_raw_qk_lane(key_base + static_cast<std::int64_t>(token) * G::kKeyDim, dqk_base);
            const float key_factor = head_l2_scale(lane_sumsq(key_lane.value), lane);
            const uint2 gate =
                p.gate_record[record_column(0, layer, token) * G::kVHeads + value_head];
            const float alpha = expf(__uint_as_float(gate.x));
            const float beta  = __uint_as_float(gate.y);
            const float v_r   = __bfloat162float(
                value_base[static_cast<std::int64_t>(token) * G::kValueDim + dv_base + owned_row]);

            float key[kQkPerLane];
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }
            float partial[kDvPerWarp];
            row_partials(state, key, partial);
            const float projection  = gdn_row_sums(partial, lane);
            const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
            for (int r = 0; r < kDvPerWarp; ++r) {
                const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
                for (int c = 0; c < kQkPerLane; ++c) {
                    state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
                }
            }
        }
        store_state_tile(state, state_ptr, dv_base, dqk_base);
        fold_conv_history_tree<TpSize>(
            p, layer, static_cast<std::int32_t>(value_head) * kStateTiles + state_tile, thread, slot,
            cm);
    }
}

} // namespace qwengine::kernels::gdn
