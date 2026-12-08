// QSA indexer: query/block-key preparation with a raw-key ring, block scoring (bf16 MMA) and
// exact top-512 block selection (radix select, ties -> lower block id).
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/paged_kv_address.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

// ---------------------------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------------------------
constexpr int kPrepareWarps        = 8;
constexpr int kSingleCtaMaxTokens  = 16;
constexpr int kIdxRotaryPairs      = 16;                // lanes 0..15: dims 0..31; 16..31: 32..63

// RMSNorm (eps 1e-6, FP32 multiplier) of one 128-wide row held as pairs (lane, lane + 32), BF16
// rounding, then NeoX RoPE of dims [0, 64) (the step-0 pairs) at `position`, BF16 rounding.
__device__ __forceinline__ void idx_norm_rope_row(float2 (&x)[2], const float2* weight,
                                                  std::int32_t position, int mrope_idx,
                                                  const std::int32_t* __restrict__ mrope_pos,
                                                  std::int32_t mrope_ld, std::int32_t rope_delta,
                                                  int lane, __nv_bfloat162 (&out)[2]) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s) sum = __fadd_rn(sum, __fmaf_rn(x[s].x, x[s].x, __fmul_rn(x[s].y, x[s].y)));
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kIdxDim) + qsa::kEps);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const float2 w = weight[lane + 32 * s];
        out[s]         = __floats2bfloat162_rn(x[s].x * inv * w.x, x[s].y * inv * w.y);
    }
    const int frequency = 2 * (lane & (kIdxRotaryPairs - 1));
    float s0, c0, s1, c1;
    qsa_rope_sincos(
        qsa_rope_position(position, mrope_idx, frequency, mrope_pos, mrope_ld, rope_delta),
        frequency, &s0, &c0);
    qsa_rope_sincos(
        qsa_rope_position(position, mrope_idx, frequency + 1, mrope_pos, mrope_ld, rope_delta),
        frequency + 1, &s1, &c1);
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kIdxRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kIdxRotaryPairs));
    const bool first_half = lane < kIdxRotaryPairs;
    const float2 rx =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 ry =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rx.x, ry.x) : __floats2bfloat162_rn(rx.y, ry.y);
}

// Row `row` of the prepare work list: rows [0, 4T) are query rows (token-major, head-minor), rows
// [4T, 4T + blocks) are the batch's completed blocks starting at block p0 / 4.
__device__ __forceinline__ void prepare_row(int row, const __nv_bfloat16* __restrict__ idx,
                                            std::int32_t p0, std::int32_t tokens,
                                            const std::int32_t* __restrict__ mrope_pos,
                                            std::int32_t mrope_ld, std::int32_t rope_delta,
                                            const float2* __restrict__ q_norm,
                                            const float2* __restrict__ k_norm,
                                            const __nv_bfloat16* __restrict__ ring,
                                            __nv_bfloat16* __restrict__ block_keys,
                                            __nv_bfloat16* __restrict__ q_idx,
                                            const std::int32_t* __restrict__ block_table,
                                            int lane) {
    const int query_rows = tokens * qsa::kIdxHeads;
    if (row < query_rows) {
        const int token = row / qsa::kIdxHeads;
        const int head  = row % qsa::kIdxHeads;
        const auto* src = reinterpret_cast<const __nv_bfloat162*>(
            idx + static_cast<std::int64_t>(token) * qsa::kIdxLd + head * qsa::kIdxDim);
        float2 x[2] = {__bfloat1622float2(src[lane]), __bfloat1622float2(src[lane + 32])};
        __nv_bfloat162 out[2];
        idx_norm_rope_row(x, q_norm, p0 + token, token, mrope_pos, mrope_ld, rope_delta, lane, out);
        auto* dst = reinterpret_cast<__nv_bfloat162*>(q_idx + static_cast<std::int64_t>(row) *
                                                                  qsa::kIdxDim);
        dst[lane]      = out[0];
        dst[lane + 32] = out[1];
        return;
    }
    const int block     = p0 / qsa::kBlock + (row - query_rows);
    const int block_end = (p0 + tokens) / qsa::kBlock;
    if (block >= block_end) return;
    float2 sum[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
#pragma unroll
    for (int j = 0; j < qsa::kBlock; ++j) {
        const int position = block * qsa::kBlock + j;
        const __nv_bfloat16* raw =
            position >= p0 ? idx + static_cast<std::int64_t>(position - p0) * qsa::kIdxLd +
                                 qsa::kIdxHeads * qsa::kIdxDim
                           : ring + (position % qsa::kRing) * qsa::kIdxDim;
        const auto* raw2 = reinterpret_cast<const __nv_bfloat162*>(raw);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float2 v = __bfloat1622float2(raw2[lane + 32 * s]);
            sum[s].x       = __fadd_rn(sum[s].x, v.x);
            sum[s].y       = __fadd_rn(sum[s].y, v.y);
        }
    }
    // mean in FP32, rounded to BF16 (HF: key_groups.float().mean(1).to(bf16)).
    float2 x[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        x[s] = __bfloat1622float2(__floats2bfloat162_rn(sum[s].x * 0.25f, sum[s].y * 0.25f));
    }
    __nv_bfloat162 out[2];
    const int blk_pos       = block * qsa::kBlock;
    const int blk_mrope_idx = (blk_pos >= p0) ? (blk_pos - p0) : tokens;
    idx_norm_rope_row(x, k_norm, blk_pos, blk_mrope_idx, mrope_pos, mrope_ld, rope_delta, lane,
                      out);
    const std::int32_t phys_block = paged_indexer_physical_block(block, block_table);
    auto* dst = reinterpret_cast<__nv_bfloat162*>(block_keys +
                                                  static_cast<std::int64_t>(phys_block) * qsa::kIdxDim);
    dst[lane]      = out[0];
    dst[lane + 32] = out[1];
}

// Ring update: slot p % 16 <- raw key of p for the batch's last min(T, 16) positions.
// 16 threads copy one 256-byte row.
__device__ __forceinline__ void ring_update(const __nv_bfloat16* __restrict__ idx, std::int32_t p0,
                                            std::int32_t tokens, __nv_bfloat16* __restrict__ ring,
                                            int thread, int threads) {
    const int first = max(0, tokens - qsa::kRing);
    const int units = (tokens - first) * 16;
    for (int u = thread; u < units; u += threads) {
        const int token = first + u / 16;
        const int chunk = u % 16;
        const int4 value = load_vec<int4>(idx + static_cast<std::int64_t>(token) * qsa::kIdxLd +
                                          qsa::kIdxHeads * qsa::kIdxDim + chunk * 8);
        store_vec(ring + ((p0 + token) % qsa::kRing) * qsa::kIdxDim + chunk * 8, value);
    }
}

// SingleCta: one CTA processes every row, then (after a barrier that orders the ring reads before
// the writes) updates the ring. Otherwise every CTA processes kPrepareWarps rows and the ring is
// updated by indexer_ring_update_kernel afterwards. Programmatic dependents (pdl.cuh): they wait
// before touching anything, and read idx through coherent loads.
template <bool SingleCta>
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld,
    const std::int32_t* __restrict__ rope_delta_dev, const float2* __restrict__ q_norm,
    const float2* __restrict__ k_norm, __nv_bfloat16* __restrict__ ring,
    __nv_bfloat16* __restrict__ block_keys, __nv_bfloat16* __restrict__ q_idx,
    const std::int32_t* __restrict__ block_table) {
    pdl_trigger();
    pdl_wait();
    idx                           = pdl_coherent(idx);
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p0         = positions[0];
    if (p0 < 0) return;
    const std::int32_t rope_delta = rope_delta_dev != nullptr ? *rope_delta_dev : 0;
    const int rows = tokens * qsa::kIdxHeads + (p0 + tokens) / qsa::kBlock - p0 / qsa::kBlock;
    if constexpr (SingleCta) {
        for (int row = warp; row < rows; row += kPrepareWarps) {
            prepare_row(row, idx, p0, tokens, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                        block_keys, q_idx, block_table, lane);
        }
        __syncthreads();
        ring_update(idx, p0, tokens, ring, static_cast<int>(threadIdx.x), kPrepareWarps * 32);
    } else {
        const int row = static_cast<int>(blockIdx.x) * kPrepareWarps + warp;
        if (row < rows) {
            prepare_row(row, idx, p0, tokens, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                        block_keys, q_idx, block_table, lane);
        }
    }
}

__global__ __launch_bounds__(256) void indexer_ring_update_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, __nv_bfloat16* __restrict__ ring) {
    pdl_trigger();
    pdl_wait();
    const std::int32_t p0 = positions[0];
    if (p0 < 0) return;
    ring_update(pdl_coherent(idx), p0, tokens, ring, static_cast<int>(threadIdx.x), 256);
}

// Batched prepare: blockIdx.y = sequence b.
template <bool SingleCta>
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_batched_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ active_slots, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t T_per_seq,
    const std::int32_t* __restrict__ rope_deltas, const float2* __restrict__ q_norm,
    const float2* __restrict__ k_norm, __nv_bfloat16* __restrict__ indexer_rings,
    __nv_bfloat16* __restrict__ block_keys, __nv_bfloat16* __restrict__ q_idx) {
    pdl_trigger();
    pdl_wait();
    idx                 = pdl_coherent(idx);
    const int b         = static_cast<int>(blockIdx.y);
    const int slot      = active_slots != nullptr ? active_slots[b] : b;
    if (slot < 0) return;
    const std::int32_t p0 = positions[static_cast<std::int64_t>(b) * T_per_seq];
    if (p0 < 0) return;
    const std::int32_t rope_delta = rope_deltas != nullptr ? rope_deltas[b] : 0;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* seq_idx = idx + static_cast<std::int64_t>(b) * T_per_seq * qsa::kIdxLd;
    __nv_bfloat16* seq_q_idx =
        q_idx + static_cast<std::int64_t>(b) * T_per_seq * qsa::kIdxHeads * qsa::kIdxDim;
    __nv_bfloat16* seq_ring =
        indexer_rings + static_cast<std::int64_t>(slot) * qsa::kRing * qsa::kIdxDim;
    const std::int32_t* seq_bt =
        (block_tables != nullptr && max_pages_per_seq > 0)
            ? (block_tables + static_cast<std::int64_t>(b) * max_pages_per_seq)
            : block_tables;
    const int rows = T_per_seq * qsa::kIdxHeads + (p0 + T_per_seq) / qsa::kBlock - p0 / qsa::kBlock;

    if constexpr (SingleCta) {
        for (int row = warp; row < rows; row += kPrepareWarps) {
            prepare_row(row, seq_idx, p0, T_per_seq, nullptr, 0, rope_delta, q_norm, k_norm,
                        seq_ring, block_keys, seq_q_idx, seq_bt, lane);
        }
        __syncthreads();
        ring_update(seq_idx, p0, T_per_seq, seq_ring, static_cast<int>(threadIdx.x),
                    kPrepareWarps * 32);
    } else {
        const int row = static_cast<int>(blockIdx.x) * kPrepareWarps + warp;
        if (row < rows) {
            prepare_row(row, seq_idx, p0, T_per_seq, nullptr, 0, rope_delta, q_norm, k_norm,
                        seq_ring, block_keys, seq_q_idx, seq_bt, lane);
        }
    }
}

__global__ __launch_bounds__(256) void indexer_ring_update_batched_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ active_slots, std::int32_t T_per_seq,
    __nv_bfloat16* __restrict__ indexer_rings) {
    pdl_trigger();
    pdl_wait();
    const int b    = static_cast<int>(blockIdx.x);
    const int slot = active_slots != nullptr ? active_slots[b] : b;
    if (slot < 0) return;
    const std::int32_t p0 = positions[static_cast<std::int64_t>(b) * T_per_seq];
    if (p0 < 0) return;
    const __nv_bfloat16* seq_idx =
        pdl_coherent(idx) + static_cast<std::int64_t>(b) * T_per_seq * qsa::kIdxLd;
    __nv_bfloat16* seq_ring =
        indexer_rings + static_cast<std::int64_t>(slot) * qsa::kRing * qsa::kIdxDim;
    ring_update(seq_idx, p0, T_per_seq, seq_ring, static_cast<int>(threadIdx.x), 256);
}

template <bool SingleCta>
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_packed_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    QsaPackedSeqTable table, const float2* __restrict__ q_norm, const float2* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ indexer_rings, __nv_bfloat16* __restrict__ block_keys,
    __nv_bfloat16* __restrict__ q_idx) {
    pdl_trigger();
    pdl_wait();
    idx           = pdl_coherent(idx);
    const int seq = static_cast<int>(blockIdx.y);
    if (seq >= table.num_seqs) return;
    const QsaPackedSeqDesc desc = table.seqs[seq];
    if (desc.length <= 0 || desc.active_slot < 0) return;
    const std::int32_t p0 = positions[desc.offset];
    if (p0 < 0) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* seq_idx = idx + static_cast<std::int64_t>(desc.offset) * qsa::kIdxLd;
    __nv_bfloat16* seq_q_idx =
        q_idx + static_cast<std::int64_t>(desc.offset) * qsa::kIdxHeads * qsa::kIdxDim;
    __nv_bfloat16* seq_ring =
        indexer_rings + static_cast<std::int64_t>(desc.active_slot) * qsa::kRing * qsa::kIdxDim;
    const std::int32_t* seq_bt = desc.block_table;
    const int rows =
        desc.length * qsa::kIdxHeads + (p0 + desc.length) / qsa::kBlock - p0 / qsa::kBlock;

    if constexpr (SingleCta) {
        for (int row = warp; row < rows; row += kPrepareWarps) {
            prepare_row(row, seq_idx, p0, desc.length, nullptr, 0, 0, q_norm, k_norm, seq_ring,
                        block_keys, seq_q_idx, seq_bt, lane);
        }
        __syncthreads();
        ring_update(seq_idx, p0, desc.length, seq_ring, static_cast<int>(threadIdx.x),
                    kPrepareWarps * 32);
    } else {
        const int row = static_cast<int>(blockIdx.x) * kPrepareWarps + warp;
        if (row < rows) {
            prepare_row(row, seq_idx, p0, desc.length, nullptr, 0, 0, q_norm, k_norm, seq_ring,
                        block_keys, seq_q_idx, seq_bt, lane);
        }
    }
}

__global__ __launch_bounds__(256) void indexer_ring_update_packed_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    QsaPackedSeqTable table, __nv_bfloat16* __restrict__ indexer_rings) {
    pdl_trigger();
    pdl_wait();
    const int seq = static_cast<int>(blockIdx.x);
    if (seq >= table.num_seqs) return;
    const QsaPackedSeqDesc desc = table.seqs[seq];
    if (desc.length <= 0 || desc.active_slot < 0) return;
    const std::int32_t p0 = positions[desc.offset];
    if (p0 < 0) return;
    const __nv_bfloat16* seq_idx =
        pdl_coherent(idx) + static_cast<std::int64_t>(desc.offset) * qsa::kIdxLd;
    __nv_bfloat16* seq_ring =
        indexer_rings + static_cast<std::int64_t>(desc.active_slot) * qsa::kRing * qsa::kIdxDim;
    ring_update(seq_idx, p0, desc.length, seq_ring, static_cast<int>(threadIdx.x), 256);
}

// ---------------------------------------------------------------------------------------------
// Score: scores[t][b] = sum_h relu(q[t][h] . k[b]) / sqrt(128), FP32 from bf16 m16n8k16 MMA.
// One CTA = 4 or 8 warps = 16 or 32 query tokens (warp w: tokens 4w..4w+3, its 16 MMA rows are the 16
// contiguous q_idx rows token*4 + head) x `tiles_per_cta` tiles of 64 blocks, double buffered.
// ---------------------------------------------------------------------------------------------
constexpr int kScoreWarpsSmall  = 4;
constexpr int kScoreTokensSmall = kScoreWarpsSmall * 4;  // 16 (decode/verify)
constexpr int kScoreWarpsLarge  = 8;
constexpr int kScoreTokensLarge = kScoreWarpsLarge * 4;  // 32 (prefill: 2x block_keys SMEM reuse)
constexpr int kScoreTileBlocks  = 64;
constexpr int kScoreStride      = qsa::kIdxDim + 8;  // halves; 272-byte rows avoid ldmatrix conflicts
constexpr int kQueryChunk       = 256;

// Scores workspace row stride: padded to 4 floats so the select kernel can load float4.
constexpr int score_ld(int max_blocks) { return (max_blocks + 3) & ~3; }

template <int ScoreWarps>
__device__ __forceinline__ void score_load_tile(__nv_bfloat16* tile,
                                                const __nv_bfloat16* __restrict__ block_keys,
                                                const std::int32_t* __restrict__ block_table,
                                                int tile_begin, int valid_blocks, int thread) {
    constexpr int kChunks = kScoreTileBlocks * qsa::kIdxDim / 8;  // 16-byte chunks
#pragma unroll
    for (int i = 0; i < kChunks / (ScoreWarps * 32); ++i) {
        const int chunk = thread + i * ScoreWarps * 32;
        const int row   = chunk / (qsa::kIdxDim / 8);
        const int col   = (chunk % (qsa::kIdxDim / 8)) * 8;
        const int block = tile_begin + row;
        const bool ok   = block < valid_blocks;
        const int phys_block = ok ? paged_indexer_physical_block(block, block_table) : 0;
        const __nv_bfloat16* src =
            block_keys + static_cast<std::int64_t>(phys_block) * qsa::kIdxDim + col;
        cp_async_zfill<16, Cache::cg>(tile + row * kScoreStride + col, src, ok ? 16 : 0);
    }
}

template <int ScoreWarps, bool MaxScanPos = false>
__global__ __launch_bounds__(ScoreWarps * 32) void indexer_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_table,
    std::int32_t tokens, std::int32_t max_blocks, std::int32_t tiles_per_cta,
    float* __restrict__ scores, std::int32_t ld) {
    constexpr int kScoreTokens = ScoreWarps * 4;
    __shared__ alignas(16) __nv_bfloat16 tiles[2][kScoreTileBlocks * kScoreStride];
    pdl_trigger();
    pdl_wait();
    q_idx                = pdl_coherent(q_idx);
    block_keys           = pdl_coherent(block_keys);
    const int thread     = static_cast<int>(threadIdx.x);
    const int warp       = thread >> 5;
    const int lane       = thread & 31;
    const int token_base = static_cast<int>(blockIdx.y) * kScoreTokens;

    // Highest block count among this CTA's queries; all-dense CTAs have nothing to score.
    const int tok_end = min(tokens, token_base + kScoreTokens);
    int last_pos      = -1;
    if constexpr (MaxScanPos) {
        for (int t = token_base; t < tok_end; ++t) {
            const int pt = positions[t];
            if (pt > last_pos) last_pos = pt;
        }
    } else {
        last_pos = positions[tok_end - 1];
    }
    if (last_pos < 0) return;
    const int nb_max     = min(max_blocks, (last_pos + 1) / qsa::kBlock);
    if (nb_max <= qsa::kTopBlocks) return;
    const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int tile_last  = min(tile_first + tiles_per_cta, (nb_max + kScoreTileBlocks - 1) /
                                                                kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    // A fragments (16 rows x 128) straight from global: rows token*4 + head are contiguous.
    const int warp_token   = token_base + warp * 4;
    const bool warp_active = warp_token < tokens;
    const int g = lane >> 2;
    const int c = lane & 3;
    unsigned a[8][4];
    {
        const int row0   = warp_token * qsa::kIdxHeads + g;
        const int row1   = row0 + 8;
        const bool ok0   = row0 < tokens * qsa::kIdxHeads;
        const bool ok1   = row1 < tokens * qsa::kIdxHeads;
        const auto* q0   = reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(row0) * qsa::kIdxDim);
        const auto* q1   = reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(row1) * qsa::kIdxDim);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int col = ks * 8 + c;  // in bf16 pairs
            a[ks][0] = ok0 ? q0[col] : 0u;
            a[ks][1] = ok1 ? q1[col] : 0u;
            a[ks][2] = ok0 ? q0[col + 4] : 0u;
            a[ks][3] = ok1 ? q1[col + 4] : 0u;
        }
    }

    score_load_tile<ScoreWarps>(tiles[0], block_keys, block_table, tile_first * kScoreTileBlocks,
                                nb_max, thread);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) {
            score_load_tile<ScoreWarps>(tiles[stage ^ 1], block_keys, block_table,
                                        (tile + 1) * kScoreTileBlocks, nb_max, thread);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (warp_active) {
            const __nv_bfloat16* t = tiles[stage];
#pragma unroll
            for (int np = 0; np < kScoreTileBlocks / 16; ++np) {  // pairs of n-tiles
                float acc[2][4] = {};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int key = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int col = ks * 16 + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(t + key * kScoreStride + col));
                    mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a[ks][0], a[ks][1],
                             a[ks][2], a[ks][3], b0, b1);
                    mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a[ks][0], a[ks][1],
                             a[ks][2], a[ks][3], b2, b3);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = fmaxf(acc[h][i], 0.0f);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 4);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 8);
                    }
                    if ((lane & 12) == 0) {
                        const int block = tile * kScoreTileBlocks + np * 16 + h * 8 + 2 * c;
                        const int t0    = warp_token + (lane >> 4);
                        const int t1    = t0 + 2;
                        if (block < nb_max) {  // nb_max is even-safe: guard each column
                            const bool two = block + 1 < nb_max;
                            if (t0 < tokens) {
                                float* dst = scores + static_cast<std::int64_t>(t0) * ld + block;
                                if (two) *reinterpret_cast<float2*>(dst) = make_float2(v[0], v[1]);
                                else dst[0] = v[0];
                            }
                            if (t1 < tokens) {
                                float* dst = scores + static_cast<std::int64_t>(t1) * ld + block;
                                if (two) *reinterpret_cast<float2*>(dst) = make_float2(v[2], v[3]);
                                else dst[0] = v[2];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Batched score kernel: each CTA owns one (sequence, sub-chunk of <= kScoreTokens) and reads
// block_keys through that sequence's block_table so all T_per_seq queries share SMEM tiles.
template <int ScoreWarps>
__global__ __launch_bounds__(ScoreWarps * 32) void indexer_score_batched_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t T_per_seq, std::int32_t max_blocks,
    std::int32_t tiles_per_cta, float* __restrict__ scores, std::int32_t ld) {
    constexpr int kScoreTokens = ScoreWarps * 4;
    __shared__ alignas(16) __nv_bfloat16 tiles[2][kScoreTileBlocks * kScoreStride];
    pdl_trigger();
    pdl_wait();
    q_idx                        = pdl_coherent(q_idx);
    block_keys                   = pdl_coherent(block_keys);
    const int thread             = static_cast<int>(threadIdx.x);
    const int warp               = thread >> 5;
    const int lane               = thread & 31;
    const int sub_chunks_per_seq = (T_per_seq + kScoreTokens - 1) / kScoreTokens;
    const int seq                = static_cast<int>(blockIdx.y) / sub_chunks_per_seq;
    const int sub                = static_cast<int>(blockIdx.y) - seq * sub_chunks_per_seq;
    const int token_base         = sub * kScoreTokens;

    const std::int32_t* seq_pos = positions + static_cast<std::int64_t>(seq) * T_per_seq;
    const int last_token        = min(T_per_seq, token_base + kScoreTokens) - 1;
    const int last_pos          = seq_pos[last_token];
    if (last_pos < 0) return;
    const int nb_max     = min(max_blocks, (last_pos + 1) / qsa::kBlock);
    if (nb_max <= qsa::kTopBlocks) return;
    const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int tile_last  = min(tile_first + tiles_per_cta, (nb_max + kScoreTileBlocks - 1) /
                                                                kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    const std::int32_t* seq_bt =
        (block_tables != nullptr && max_pages_per_seq > 0)
            ? (block_tables + static_cast<std::int64_t>(seq) * max_pages_per_seq)
            : block_tables;
    const __nv_bfloat16* q_seq =
        q_idx + static_cast<std::int64_t>(seq) * T_per_seq * qsa::kIdxHeads * qsa::kIdxDim;
    float* scores_seq = scores + static_cast<std::int64_t>(seq) * T_per_seq * ld;

    const int warp_token   = token_base + warp * 4;
    const bool warp_active = warp_token < T_per_seq;
    const int g = lane >> 2;
    const int c = lane & 3;
    unsigned a[8][4];
    {
        const int row0 = warp_token * qsa::kIdxHeads + g;
        const int row1 = row0 + 8;
        const bool ok0 = row0 < T_per_seq * qsa::kIdxHeads;
        const bool ok1 = row1 < T_per_seq * qsa::kIdxHeads;
        const auto* q0 =
            reinterpret_cast<const unsigned*>(q_seq + static_cast<std::int64_t>(row0) * qsa::kIdxDim);
        const auto* q1 =
            reinterpret_cast<const unsigned*>(q_seq + static_cast<std::int64_t>(row1) * qsa::kIdxDim);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int col = ks * 8 + c;
            a[ks][0] = ok0 ? q0[col] : 0u;
            a[ks][1] = ok1 ? q1[col] : 0u;
            a[ks][2] = ok0 ? q0[col + 4] : 0u;
            a[ks][3] = ok1 ? q1[col + 4] : 0u;
        }
    }

    score_load_tile<ScoreWarps>(tiles[0], block_keys, seq_bt, tile_first * kScoreTileBlocks, nb_max,
                                thread);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) {
            score_load_tile<ScoreWarps>(tiles[stage ^ 1], block_keys, seq_bt,
                                        (tile + 1) * kScoreTileBlocks, nb_max, thread);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (warp_active) {
            const __nv_bfloat16* t = tiles[stage];
#pragma unroll
            for (int np = 0; np < kScoreTileBlocks / 16; ++np) {
                float acc[2][4] = {};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int key = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int col = ks * 16 + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(t + key * kScoreStride + col));
                    mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a[ks][0], a[ks][1],
                             a[ks][2], a[ks][3], b0, b1);
                    mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a[ks][0], a[ks][1],
                             a[ks][2], a[ks][3], b2, b3);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = fmaxf(acc[h][i], 0.0f);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 4);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 8);
                    }
                    if ((lane & 12) == 0) {
                        const int block = tile * kScoreTileBlocks + np * 16 + h * 8 + 2 * c;
                        const int t0    = warp_token + (lane >> 4);
                        const int t1    = t0 + 2;
                        if (block < nb_max) {
                            const bool two = block + 1 < nb_max;
                            if (t0 < T_per_seq) {
                                float* dst = scores_seq + static_cast<std::int64_t>(t0) * ld + block;
                                if (two) *reinterpret_cast<float2*>(dst) = make_float2(v[0], v[1]);
                                else dst[0] = v[0];
                            }
                            if (t1 < T_per_seq) {
                                float* dst = scores_seq + static_cast<std::int64_t>(t1) * ld + block;
                                if (two) *reinterpret_cast<float2*>(dst) = make_float2(v[2], v[3]);
                                else dst[0] = v[2];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// Select: one CTA per query; exact top-512 of the (score, -block id) keys, emitted ascending.
// A single CTA walking ~25K scores several times is instruction bound, so the common path touches
// every score once: 512 evenly spaced samples give a conservative threshold t (the r-th largest
// sample, r sized so ~2x512 scores are expected at or above it), one pass compacts the scores >= t
// into shared memory, and the exact radix select, tie-break and ordering run on those candidates.
// Whenever at least 512 scores are >= t the top 512 are all candidates, so the result is exact;
// if fewer than 512 land there, a warp's 256-slot segment overflows, or nb > 81920 (contexts above
// 320K), the CTA falls back to a radix select over all scores with an order-preserving emission.
// ---------------------------------------------------------------------------------------------
constexpr int kSelectThreads = 512;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kCandidates    = 4096;
constexpr int kSelectBatch   = 8;  // independent loads in flight per thread

constexpr int kWarpCandidates = kCandidates / kSelectWarps;  // per-warp compaction segment
// Reuse `sample` (dead after threshold selection) to extend the bitmap to 81,920 blocks (327,680
// tokens) with zero additional shared memory (44,240 B total).
constexpr int kBitmapWords    = 2560;  // ascending emission via a block bitmap: nb <= 81920

struct SelectShared {
    int histogram[256];
    int digit[3];
    std::uint32_t cand_key[kCandidates];  // warp w fills [w*256, w*256 + warp_count[w])
    int cand_id[kCandidates];
    union {
        std::uint32_t sample[kSelectThreads];
        unsigned bitmap[kBitmapWords];
    };
    int warp_count[kSelectWarps + 1];
    int warp_gt[kSelectWarps];
    int warp_eq[kSelectWarps];
};

// Result of an MSB-first radix select for the `want`-th largest of n keys: keys whose masked value
// exceeds `prefix` are above it; `want` of the `bucket` keys whose masked value equals `prefix`
// complete the top set (want == bucket when the bucket is taken whole and the select stopped early).
struct RadixResult {
    std::uint32_t prefix;
    std::uint32_t mask;
    int want;
    int bucket;
};

// `visit(fn)` must call fn(key, valid) for every key assigned to the calling thread, the same
// number of times on every lane of a warp (the histogram update uses warp collectives).
template <class Visit>
__device__ RadixResult radix_select(int want, Visit visit, SelectShared& sh) {
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    RadixResult r{0u, 0u, want, 0};
    for (int i = thread; i < 256; i += kSelectThreads) sh.histogram[i] = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        visit([&](std::uint32_t key, bool valid) {
            const bool match      = valid && (key & r.mask) == r.prefix;
            const unsigned active = __ballot_sync(kFullWarpMask, match);
            if (match) {
                const int digit      = static_cast<int>((key >> shift) & 255u);
                const unsigned peers = __match_any_sync(active, digit);
                if ((__ffs(peers) - 1) == lane) atomicAdd(&sh.histogram[digit], __popc(peers));
            }
        });
        __syncthreads();
        // Warp 0 finds the digit holding the want-th largest key (lane l owns digits 255-8l ..
        // 248-8l, so its exclusive prefix counts the keys in larger digits) and clears the
        // histogram for the next pass.
        if (thread < 32) {
            int h[8];
            int local = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                h[b] = sh.histogram[255 - (lane * 8 + b)];
                local += h[b];
            }
            int inclusive = local;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
                if (lane >= offset) inclusive += v;
            }
            int greater = inclusive - local;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (greater < r.want && greater + h[b] >= r.want) {
                    sh.digit[0] = 255 - (lane * 8 + b);
                    sh.digit[1] = greater;
                    sh.digit[2] = h[b];
                }
                greater += h[b];
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) sh.histogram[255 - (lane * 8 + b)] = 0;
        }
        __syncthreads();
        const int digit = sh.digit[0];
        r.want -= sh.digit[1];
        r.bucket = sh.digit[2];
        r.prefix |= static_cast<std::uint32_t>(digit) << shift;
        r.mask |= 255u << shift;
        if (r.bucket == r.want) break;  // the whole bucket is taken
    }
    return r;
}

__global__ __launch_bounds__(kSelectThreads) void indexer_select_kernel(
    const float* __restrict__ scores, std::int32_t max_blocks, std::int32_t ld,
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected,
    std::int32_t* __restrict__ counts) {
    static_assert(kBitmapWords % kSelectThreads == 0, "bitmap words divisible by thread count");
    __shared__ SelectShared sh;
    pdl_trigger();
    pdl_wait();
    scores           = pdl_coherent(scores);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    const int warp   = thread >> 5;
    const int token = static_cast<int>(blockIdx.x);
    const int pos   = positions[token];
    if (pos < 0) {
        if (thread == 0) counts[token] = 0;
        return;
    }
    const int nb      = min(max_blocks, (pos + 1) / qsa::kBlock);
    std::int32_t* out = selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks;
    if (nb <= qsa::kTopBlocks) {
        for (int i = thread; i < nb; i += kSelectThreads) out[i] = i;
        if (thread == 0) counts[token] = nb;
        return;
    }
    if (thread == 0) counts[token] = qsa::kTopBlocks;
    const float* row  = scores + static_cast<std::int64_t>(token) * ld;  // 16-byte aligned rows
    auto global_key   = [&](int i) -> std::uint32_t { return ordered_score_bits(row[i]); };
    const unsigned lower_lanes = (1u << lane) - 1u;

    // ---- Threshold from samples (every score is a candidate when they all fit).
    std::uint32_t threshold = 0;
    if (nb > kCandidates) {
        sh.sample[thread] = global_key(static_cast<int>((static_cast<std::int64_t>(thread) * nb) / kSelectThreads));
        __syncthreads();
        const int rank = min(kSelectThreads, static_cast<int>((2LL * qsa::kTopBlocks * kSelectThreads + nb - 1) / nb) + 8);
        threshold = radix_select(rank, [&](auto&& fn) { fn(sh.sample[thread], true); }, sh).prefix;
    }

    // ---- Compact the candidates (key >= threshold) into per-warp segments: no shared atomics.
    // Downstream readers bound every warp segment by `warp_count[w]`, so unused slots need no clear.
    // Rows are padded to a multiple of 4 floats: lane loads 4 consecutive scores per access.
    int warp_found = 0;
    const int vectors = (nb + 3) / 4;
    for (int base = warp * 32; base < vectors; base += kSelectThreads * kSelectBatch) {
        float4 v[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi = base + j * kSelectThreads + lane;
            v[j]         = vi < vectors ? load_vec<float4>(row + 4 * vi) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi       = base + j * kSelectThreads + lane;
            const float e[4]   = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i            = 4 * vi + k;
                const std::uint32_t kv = ordered_score_bits(e[k]);
                const bool take        = i < nb && kv >= threshold;
                const unsigned bits    = __ballot_sync(kFullWarpMask, take);
                const int slot         = warp_found + __popc(bits & lower_lanes);
                if (take && slot < kWarpCandidates) {
                    sh.cand_key[warp * kWarpCandidates + slot] = kv;
                    sh.cand_id[warp * kWarpCandidates + slot]  = i;
                }
                warp_found += __popc(bits);
            }
        }
    }
    if (lane == 0) sh.warp_count[warp] = warp_found;
    __syncthreads();
    int candidates = 0;
    bool overflow  = false;
    for (int w = 0; w < kSelectWarps; ++w) {
        candidates += sh.warp_count[w];
        overflow |= sh.warp_count[w] > kWarpCandidates;
    }

    if (candidates >= qsa::kTopBlocks && !overflow && nb <= kBitmapWords * 32) {
        // Each warp histograms its own segment's valid candidates.
        const int own = sh.warp_count[warp];
        const RadixResult r = radix_select(
            qsa::kTopBlocks,
            [&](auto&& fn) {
                for (int base = 0; base < own; base += 32) {
                    const int i = base + lane;
                    fn(i < own ? sh.cand_key[warp * kWarpCandidates + i] : 0u, i < own);
                }
            },
            sh);
        const int nb_words = (nb + 31) >> 5;
        for (int i = thread; i < nb_words; i += kSelectThreads) sh.bitmap[i] = 0u;
        __syncthreads();
        for (int j = lane; j < own; j += 32) {
            const int c             = warp * kWarpCandidates + j;
            const std::uint32_t key = sh.cand_key[c] & r.mask;
            bool take               = key > r.prefix;
            if (key == r.prefix) {
                if (r.want == r.bucket) {
                    take = true;
                } else {  // exact score ties: the lowest block ids win
                    const int id = sh.cand_id[c];
                    int rank     = 0;
                    for (int w = 0; w < kSelectWarps; ++w) {
                        const int base = w * kWarpCandidates;
                        const int wc   = sh.warp_count[w];
                        for (int o = 0; o < wc; ++o) {
                            rank += (sh.cand_key[base + o] & r.mask) == r.prefix &&
                                    sh.cand_id[base + o] < id;
                        }
                    }
                    take = rank < r.want;
                }
            }
            if (take) atomicOr(&sh.bitmap[sh.cand_id[c] >> 5], 1u << (sh.cand_id[c] & 31));
        }
        __syncthreads();
        // Ascending emission: thread t owns bitmap words [Wt, Wt + W); an exclusive scan of the
        // per-thread bit counts gives each thread its first output slot.
        constexpr int kWordsPerThread = kBitmapWords / kSelectThreads;
        unsigned words[kWordsPerThread];
        int bits = 0;
        const int wbase = thread * kWordsPerThread;
#pragma unroll
        for (int k = 0; k < kWordsPerThread; ++k) {
            const int wi = wbase + k;
            words[k]     = wi < nb_words ? sh.bitmap[wi] : 0u;
            bits += __popc(words[k]);
        }
        int inclusive = bits;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
            if (lane >= offset) inclusive += v;
        }
        if (lane == 31) sh.warp_count[warp] = inclusive;
        __syncthreads();
        int slot = inclusive - bits;
        for (int w = 0; w < warp; ++w) slot += sh.warp_count[w];
#pragma unroll
        for (int k = 0; k < kWordsPerThread; ++k) {
            unsigned word = words[k];
            while (word != 0u) {
                const int b = __ffs(word) - 1;
                out[slot++] = (thread * kWordsPerThread + k) * 32 + b;
                word &= word - 1u;
            }
        }
        return;
    }

    // ---- Fallback: radix select over every score, then an order-preserving emission. Warp w owns
    // the contiguous range [w*segment, (w+1)*segment); per-warp totals give each warp its output
    // offset and equal-rank base, then warps emit with ballots only.
    const RadixResult r = radix_select(
        qsa::kTopBlocks,
        [&](auto&& fn) {
            for (int base = 0; base < nb; base += kSelectThreads * kSelectBatch) {
                std::uint32_t keys[kSelectBatch];
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) {
                    const int i = base + j * kSelectThreads + thread;
                    keys[j]     = i < nb ? global_key(i) : 0u;
                }
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) fn(keys[j], base + j * kSelectThreads + thread < nb);
            }
        },
        sh);
    const int segment = (((nb + kSelectWarps - 1) / kSelectWarps) + 31) & ~31;
    const int begin   = warp * segment;
    const int end     = min(nb, begin + segment);
    int gt = 0, eq = 0;
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        std::uint32_t keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (global_key(i) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            gt += __popc(__ballot_sync(kFullWarpMask, i < end && keys[j] > r.prefix));
            eq += __popc(__ballot_sync(kFullWarpMask, i < end && keys[j] == r.prefix));
        }
    }
    if (lane == 0) {
        sh.warp_gt[warp] = gt;
        sh.warp_eq[warp] = eq;
    }
    __syncthreads();
    int eq_rank = 0, slot = 0;
    for (int w = 0; w < warp; ++w) {
        slot += sh.warp_gt[w] + min(sh.warp_eq[w], max(0, r.want - eq_rank));
        eq_rank += sh.warp_eq[w];
    }
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        std::uint32_t keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (global_key(i) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i              = base + 32 * j + lane;
            const bool is_eq         = i < end && keys[j] == r.prefix;
            const unsigned eq_bits   = __ballot_sync(kFullWarpMask, is_eq);
            const bool take          = i < end && (keys[j] > r.prefix ||
                                          (is_eq && eq_rank + __popc(eq_bits & lower_lanes) < r.want));
            const unsigned take_bits = __ballot_sync(kFullWarpMask, take);
            if (take) out[slot + __popc(take_bits & lower_lanes)] = i;
            eq_rank += __popc(eq_bits);
            slot += __popc(take_bits);
        }
    }
}

}  // namespace

size_t indexer_state_bytes(int32_t capacity_tokens) {
    const std::size_t blocks = static_cast<std::size_t>(capacity_tokens) / qsa::kBlock;
    return (qsa::kRing + blocks) * qsa::kIdxDim * sizeof(__nv_bfloat16);
}

void indexer_prepare(const __nv_bfloat16* idx, const int32_t* positions, int32_t tokens,
                     const float* q_norm, const float* k_norm, __nv_bfloat16* ring,
                     __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, cudaStream_t stream,
                     const int32_t* block_table, const int32_t* mrope_pos, int32_t mrope_ld,
                     const int32_t* rope_delta_dev) {
    if (tokens <= 0) return;
    const auto* qn = reinterpret_cast<const float2*>(q_norm);
    const auto* kn = reinterpret_cast<const float2*>(k_norm);
    if (tokens <= kSingleCtaMaxTokens) {
        CUDA_CHECK(pdl_launch(indexer_prepare_kernel<true>, dim3(1), dim3(kPrepareWarps * 32), 0,
                              stream, idx, positions, tokens, mrope_pos, mrope_ld, rope_delta_dev,
                              qn, kn, ring, block_keys, q_idx, block_table));
    } else {
        const int max_rows = tokens * qsa::kIdxHeads + tokens / qsa::kBlock + 1;
        const int grid     = (max_rows + kPrepareWarps - 1) / kPrepareWarps;
        CUDA_CHECK(pdl_launch(indexer_prepare_kernel<false>, dim3(static_cast<unsigned>(grid)),
                              dim3(kPrepareWarps * 32), 0, stream, idx, positions, tokens,
                              mrope_pos, mrope_ld, rope_delta_dev, qn, kn, ring, block_keys, q_idx,
                              block_table));
        CUDA_CHECK(pdl_launch(indexer_ring_update_kernel, dim3(1), dim3(256), 0, stream, idx,
                              positions, tokens, ring));
    }
    CUDA_CHECK(cudaGetLastError());
}

void indexer_prepare_batched(const __nv_bfloat16* idx, const int32_t* positions,
                             const int32_t* active_slots, const int32_t* block_tables,
                             int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                             const float* q_norm, const float* k_norm,
                             __nv_bfloat16* indexer_rings, __nv_bfloat16* block_keys,
                             __nv_bfloat16* q_idx, cudaStream_t stream,
                             const int32_t* rope_deltas) {
    if (B <= 0 || T_per_seq <= 0) return;
    const auto* qn = reinterpret_cast<const float2*>(q_norm);
    const auto* kn = reinterpret_cast<const float2*>(k_norm);
    if (T_per_seq <= kSingleCtaMaxTokens) {
        CUDA_CHECK(pdl_launch(indexer_prepare_batched_kernel<true>,
                              dim3(1u, static_cast<unsigned>(B)), dim3(kPrepareWarps * 32), 0,
                              stream, idx, positions, active_slots, block_tables, max_pages_per_seq,
                              T_per_seq, rope_deltas, qn, kn, indexer_rings, block_keys, q_idx));
    } else {
        const int max_rows = T_per_seq * qsa::kIdxHeads + T_per_seq / qsa::kBlock + 1;
        const int grid_x   = (max_rows + kPrepareWarps - 1) / kPrepareWarps;
        CUDA_CHECK(pdl_launch(indexer_prepare_batched_kernel<false>,
                              dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(B)),
                              dim3(kPrepareWarps * 32), 0, stream, idx, positions, active_slots,
                              block_tables, max_pages_per_seq, T_per_seq, rope_deltas, qn, kn,
                              indexer_rings, block_keys, q_idx));
        CUDA_CHECK(pdl_launch(indexer_ring_update_batched_kernel, dim3(static_cast<unsigned>(B)),
                              dim3(256), 0, stream, idx, positions, active_slots, T_per_seq,
                              indexer_rings));
    }
    CUDA_CHECK(cudaGetLastError());
}

void indexer_prepare_packed(const __nv_bfloat16* idx, const int32_t* positions,
                            const QsaPackedSeqTable& table, const float* q_norm,
                            const float* k_norm, __nv_bfloat16* indexer_rings,
                            __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    if (table.num_seqs > kQsaMaxPackedSeqs) {
        throw std::invalid_argument("indexer_prepare_packed: num_seqs exceeds kQsaMaxPackedSeqs");
    }
    int max_tk   = 0;
    int max_rows = 0;
    for (int32_t si = 0; si < table.num_seqs; ++si) {
        const auto& desc = table.seqs[si];
        if (desc.length <= 0) continue;
        max_tk = std::max(max_tk, desc.length);
        const int blocks_exact =
            desc.start_pos >= 0
                ? ((desc.start_pos + desc.length) / qsa::kBlock - desc.start_pos / qsa::kBlock)
                : 0;
        const int blocks_bound = desc.length / qsa::kBlock + 1;
        const int rows_k       = desc.length * qsa::kIdxHeads + std::max(blocks_exact, blocks_bound);
        max_rows               = std::max(max_rows, rows_k);
    }
    if (max_tk <= 0) return;
    const auto* qn = reinterpret_cast<const float2*>(q_norm);
    const auto* kn = reinterpret_cast<const float2*>(k_norm);
    if (max_tk <= kSingleCtaMaxTokens) {
        CUDA_CHECK(pdl_launch(indexer_prepare_packed_kernel<true>,
                              dim3(1u, static_cast<unsigned>(table.num_seqs)),
                              dim3(kPrepareWarps * 32), 0, stream, idx, positions, table, qn, kn,
                              indexer_rings, block_keys, q_idx));
    } else {
        const int grid_x = (max_rows + kPrepareWarps - 1) / kPrepareWarps;
        CUDA_CHECK(pdl_launch(indexer_prepare_packed_kernel<false>,
                              dim3(static_cast<unsigned>(grid_x),
                                   static_cast<unsigned>(table.num_seqs)),
                              dim3(kPrepareWarps * 32), 0, stream, idx, positions, table, qn, kn,
                              indexer_rings, block_keys, q_idx));
        CUDA_CHECK(pdl_launch(indexer_ring_update_packed_kernel,
                              dim3(static_cast<unsigned>(table.num_seqs)), dim3(256), 0, stream,
                              idx, positions, table, indexer_rings));
    }
    CUDA_CHECK(cudaGetLastError());
}

size_t indexer_score_workspace_bytes(int32_t tokens, int32_t max_blocks) {
    const std::size_t rows = static_cast<std::size_t>(std::min(tokens, kQueryChunk));
    return rows * static_cast<std::size_t>(score_ld(std::max(max_blocks, 0))) * sizeof(float);
}

void indexer_score_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                        const int32_t* positions, int32_t tokens, int32_t max_blocks,
                        void* workspace, size_t workspace_bytes, int32_t* selected,
                        int32_t* counts, cudaStream_t stream, const int32_t* block_table) {
    if (tokens <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_topk: negative max_blocks");
    const bool need_scores = max_blocks > qsa::kTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_workspace_bytes(tokens, max_blocks)) {
        throw std::invalid_argument("indexer_score_topk: workspace too small");
    }
    auto* scores          = static_cast<float*>(workspace);
    const int ld          = score_ld(max_blocks);
    const int total_tiles = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    for (int begin = 0; begin < tokens; begin += kQueryChunk) {
        const int chunk = std::min(kQueryChunk, tokens - begin);
        if (need_scores) {
            const auto* q_ptr = static_cast<const __nv_bfloat16*>(
                q_idx + static_cast<std::int64_t>(begin) * qsa::kIdxHeads * qsa::kIdxDim);
            if (chunk <= kScoreTokensSmall) {
                const int tiles_per_cta = total_tiles > 2048 ? 4 : 2;
                const dim3 grid(
                    static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                    static_cast<unsigned>((chunk + kScoreTokensSmall - 1) / kScoreTokensSmall));
                CUDA_CHECK(pdl_launch(indexer_score_kernel<kScoreWarpsSmall>, grid,
                                      dim3(kScoreWarpsSmall * 32), 0, stream, q_ptr, block_keys,
                                      positions + begin, block_table, chunk, max_blocks,
                                      tiles_per_cta, scores, ld));
            } else {
                const int tiles_per_cta = total_tiles <= 128 ? 2 : (total_tiles <= 256 ? 4 : 8);
                const dim3 grid(
                    static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                    static_cast<unsigned>((chunk + kScoreTokensLarge - 1) / kScoreTokensLarge));
                CUDA_CHECK(pdl_launch(indexer_score_kernel<kScoreWarpsLarge>, grid,
                                      dim3(kScoreWarpsLarge * 32), 0, stream, q_ptr, block_keys,
                                      positions + begin, block_table, chunk, max_blocks,
                                      tiles_per_cta, scores, ld));
            }
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(static_cast<unsigned>(chunk)),
                              dim3(kSelectThreads), 0, stream, static_cast<const float*>(scores),
                              max_blocks, ld, positions + begin,
                              selected + static_cast<std::int64_t>(begin) * qsa::kTopBlocks,
                              counts + begin));
        CUDA_CHECK(cudaGetLastError());
    }
}

void indexer_score_topk_batched(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                                const int32_t* positions, const int32_t* block_tables,
                                int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                                int32_t max_blocks, void* workspace, size_t workspace_bytes,
                                int32_t* selected, int32_t* counts, cudaStream_t stream) {
    if (B <= 0 || T_per_seq <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_topk_batched: negative max_blocks");
    const int32_t total_tokens = B * T_per_seq;
    const bool need_scores     = max_blocks > qsa::kTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_workspace_bytes(total_tokens, max_blocks)) {
        throw std::invalid_argument("indexer_score_topk_batched: workspace too small");
    }
    if (T_per_seq > kQueryChunk) {
        for (int32_t b = 0; b < B; ++b) {
            const int32_t tok_off = b * T_per_seq;
            const int32_t* seq_bt =
                (block_tables != nullptr && max_pages_per_seq > 0)
                    ? (block_tables + static_cast<std::int64_t>(b) * max_pages_per_seq)
                    : block_tables;
            indexer_score_topk(
                q_idx + static_cast<std::int64_t>(tok_off) * qsa::kIdxHeads * qsa::kIdxDim,
                block_keys, positions + tok_off, T_per_seq, max_blocks, workspace, workspace_bytes,
                selected + static_cast<std::int64_t>(tok_off) * qsa::kTopBlocks, counts + tok_off,
                stream, seq_bt);
        }
        return;
    }

    auto* scores             = static_cast<float*>(workspace);
    const int ld             = score_ld(max_blocks);
    const int total_tiles    = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    const int seqs_per_chunk = std::max(1, kQueryChunk / T_per_seq);

    for (int seq_begin = 0; seq_begin < B; seq_begin += seqs_per_chunk) {
        const int b_chunk   = std::min(seqs_per_chunk, B - seq_begin);
        const int tok_begin = seq_begin * T_per_seq;
        const int tok_chunk = b_chunk * T_per_seq;
        const int32_t* chunk_bt =
            (block_tables != nullptr && max_pages_per_seq > 0)
                ? (block_tables + static_cast<std::int64_t>(seq_begin) * max_pages_per_seq)
                : block_tables;
        if (need_scores) {
            const auto* q_ptr = static_cast<const __nv_bfloat16*>(
                q_idx + static_cast<std::int64_t>(tok_begin) * qsa::kIdxHeads * qsa::kIdxDim);
            const int sub_chunks_per_seq = (T_per_seq + kScoreTokensSmall - 1) / kScoreTokensSmall;
            const int tiles_per_cta =
                (b_chunk >= 8 && total_tiles > 1024) ? 16 : (total_tiles > 2048 ? 4 : 2);
            const dim3 grid(
                static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                static_cast<unsigned>(b_chunk * sub_chunks_per_seq));
            CUDA_CHECK(pdl_launch(indexer_score_batched_kernel<kScoreWarpsSmall>, grid,
                                  dim3(kScoreWarpsSmall * 32), 0, stream, q_ptr, block_keys,
                                  positions + tok_begin, chunk_bt, max_pages_per_seq, T_per_seq,
                                  max_blocks, tiles_per_cta, scores, ld));
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(static_cast<unsigned>(tok_chunk)),
                              dim3(kSelectThreads), 0, stream, static_cast<const float*>(scores),
                              max_blocks, ld, positions + tok_begin,
                              selected + static_cast<std::int64_t>(tok_begin) * qsa::kTopBlocks,
                              counts + tok_begin));
        CUDA_CHECK(cudaGetLastError());
    }
}

namespace {

// Single-CTA tree indexer prepare (M <= kSpecTreeMaxNodes = 16):
//   - computes q_idx[u][0..3] at pos = tree->pos0 + tree->depth[u]
//   - saves raw keys idx[u][512..639] into tree_idx_raw[u]
//   - computes up to 2 branch-local completed block keys tree_idx_blk[u][0..1]
//   - NEVER mutates ring_pool or block_keys (zero race across tree branches).
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_tree_kernel(
    const __nv_bfloat16* __restrict__ idx, const SpecTreeDesc* __restrict__ tree, std::int32_t M,
    const std::int32_t* __restrict__ rope_delta_dev, const float2* __restrict__ q_norm,
    const float2* __restrict__ k_norm, const __nv_bfloat16* __restrict__ ring_pool,
    __nv_bfloat16* __restrict__ tree_idx_raw, __nv_bfloat16* __restrict__ tree_idx_blk,
    __nv_bfloat16* __restrict__ q_idx) {
    pdl_trigger();
    pdl_wait();
    idx  = pdl_coherent(idx);
    tree = pdl_coherent(tree);
    const int slot = tree->active_slot;
    const int p0   = tree->pos0;
    if (slot < 0 || p0 < 0) return;
    const int n          = min(tree->num_nodes, M);
    const int rope_delta = rope_delta_dev != nullptr ? *rope_delta_dev : 0;
    const int thread     = static_cast<int>(threadIdx.x);
    const int warp       = thread >> 5;
    const int lane       = thread & 31;

    const __nv_bfloat16* seq_ring =
        ring_pool + static_cast<std::int64_t>(slot) * qsa::kRing * qsa::kIdxDim;

    // 1. Copy raw indexer keys [0..n) -> tree_idx_raw (16 int4 chunks per node).
    const int raw_units = n * 16;
    for (int u_chunk = thread; u_chunk < raw_units; u_chunk += kPrepareWarps * 32) {
        const int u     = u_chunk >> 4;
        const int chunk = u_chunk & 15;
        const int4 val  = load_vec<int4>(idx + static_cast<std::int64_t>(u) * qsa::kIdxLd +
                                         qsa::kIdxHeads * qsa::kIdxDim + chunk * 8);
        store_vec(tree_idx_raw + static_cast<std::int64_t>(u) * qsa::kIdxDim + chunk * 8, val);
    }

    // 2. Query rows [0, n * 4) + branch-local completed block rows [n * 4, n * 4 + n * 2).
    const int q_rows     = n * qsa::kIdxHeads;
    const int total_rows = q_rows + n * 2;
    const int b_base     = p0 / qsa::kBlock;
    for (int row = warp; row < total_rows; row += kPrepareWarps) {
        if (row < q_rows) {
            const int u    = row / qsa::kIdxHeads;
            const int head = row % qsa::kIdxHeads;
            const int pos  = p0 + tree->depth[u];
            const auto* src = reinterpret_cast<const __nv_bfloat162*>(
                idx + static_cast<std::int64_t>(u) * qsa::kIdxLd + head * qsa::kIdxDim);
            float2 x[2] = {__bfloat1622float2(src[lane]), __bfloat1622float2(src[lane + 32])};
            __nv_bfloat162 out[2];
            idx_norm_rope_row(x, q_norm, pos, u, nullptr, 0, rope_delta, lane, out);
            auto* dst = reinterpret_cast<__nv_bfloat162*>(
                q_idx + static_cast<std::int64_t>(row) * qsa::kIdxDim);
            dst[lane]      = out[0];
            dst[lane + 32] = out[1];
        } else {
            const int br  = row - q_rows;
            const int u   = br >> 1;
            const int bi  = br & 1;
            const int blk = b_base + bi;
            const int pos = p0 + tree->depth[u];
            if (pos < blk * qsa::kBlock + (qsa::kBlock - 1)) continue;
            float2 sum[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
#pragma unroll
            for (int j = 0; j < qsa::kBlock; ++j) {
                const int kp = blk * qsa::kBlock + j;
                const __nv_bfloat16* raw =
                    (kp >= p0) ? (idx + static_cast<std::int64_t>(tree->ancestors[u][kp - p0]) *
                                            qsa::kIdxLd +
                                  qsa::kIdxHeads * qsa::kIdxDim)
                               : (seq_ring + (kp % qsa::kRing) * qsa::kIdxDim);
                const auto* raw2 = reinterpret_cast<const __nv_bfloat162*>(raw);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const float2 v = __bfloat1622float2(raw2[lane + 32 * s]);
                    sum[s].x       = __fadd_rn(sum[s].x, v.x);
                    sum[s].y       = __fadd_rn(sum[s].y, v.y);
                }
            }
            float2 x[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                x[s] = __bfloat1622float2(__floats2bfloat162_rn(sum[s].x * 0.25f, sum[s].y * 0.25f));
            }
            __nv_bfloat162 out[2];
            idx_norm_rope_row(x, k_norm, blk * qsa::kBlock, u, nullptr, 0, rope_delta, lane, out);
            auto* dst = reinterpret_cast<__nv_bfloat162*>(
                tree_idx_blk + static_cast<std::int64_t>(u * 2 + bi) * qsa::kIdxDim);
            dst[lane]      = out[0];
            dst[lane + 32] = out[1];
        }
    }
}

// Patches the 1..2 branch-local completed blocks [p0/4, p0/4 + 1] into `scores[u][blk]` with
// exact FP32 sum_h relu(q_idx[u][h] . tree_idx_blk[u][bi]) before top-512 selection.
__global__ __launch_bounds__(128) void indexer_score_tree_patch_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ tree_idx_blk,
    const SpecTreeDesc* __restrict__ tree, std::int32_t max_blocks, float* __restrict__ scores,
    std::int32_t ld) {
    const int u  = static_cast<int>(blockIdx.x);
    const int bi = static_cast<int>(blockIdx.y);
    const int h  = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int ln = static_cast<int>(threadIdx.x) & 31;
    if (u >= tree->num_nodes || tree->pos0 < 0) return;
    const int pos = tree->pos0 + tree->depth[u];
    const int nb  = min(max_blocks, (pos + 1) / qsa::kBlock);
    if (nb <= qsa::kTopBlocks) return;
    const int blk = (tree->pos0 / qsa::kBlock) + bi;
    if (blk >= nb) return;

    const auto* qp = reinterpret_cast<const __nv_bfloat162*>(
        q_idx + static_cast<std::int64_t>(u * qsa::kIdxHeads + h) * qsa::kIdxDim);
    const auto* kp = reinterpret_cast<const __nv_bfloat162*>(
        tree_idx_blk + static_cast<std::int64_t>(u * 2 + bi) * qsa::kIdxDim);
    const float2 q0 = __bfloat1622float2(qp[ln]);
    const float2 q1 = __bfloat1622float2(qp[ln + 32]);
    const float2 k0 = __bfloat1622float2(kp[ln]);
    const float2 k1 = __bfloat1622float2(kp[ln + 32]);
    float acc       = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
    acc             = warp_sum(acc);

    __shared__ float head_relu[qsa::kIdxHeads];
    if (ln == 0) head_relu[h] = fmaxf(acc, 0.0f);
    __syncthreads();
    if (threadIdx.x == 0) {
        scores[static_cast<std::int64_t>(u) * ld + blk] =
            head_relu[0] + head_relu[1] + head_relu[2] + head_relu[3];
    }
}

}  // namespace

void indexer_prepare_tree(const __nv_bfloat16* idx, const SpecTreeDesc* tree_dev, int32_t M,
                          const float* q_norm, const float* k_norm,
                          const __nv_bfloat16* ring_pool, __nv_bfloat16* tree_idx_raw,
                          __nv_bfloat16* tree_idx_blk, __nv_bfloat16* q_idx, cudaStream_t stream,
                          const int32_t* rope_delta_dev) {
    if (M <= 0) return;
    const auto* qn = reinterpret_cast<const float2*>(q_norm);
    const auto* kn = reinterpret_cast<const float2*>(k_norm);
    CUDA_CHECK(pdl_launch(indexer_prepare_tree_kernel, dim3(1u), dim3(kPrepareWarps * 32), 0,
                          stream, idx, tree_dev, M, rope_delta_dev, qn, kn, ring_pool,
                          tree_idx_raw, tree_idx_blk, q_idx));
    CUDA_CHECK(cudaGetLastError());
}

void indexer_score_topk_tree(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                             const __nv_bfloat16* tree_idx_blk, const int32_t* positions,
                             const SpecTreeDesc* tree_dev, int32_t M, int32_t max_blocks,
                             void* workspace, size_t workspace_bytes, int32_t* selected,
                             int32_t* counts, cudaStream_t stream, const int32_t* block_table) {
    if (M <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_topk_tree: negative max_blocks");
    const bool need_scores = max_blocks > qsa::kTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_workspace_bytes(M, max_blocks)) {
        throw std::invalid_argument("indexer_score_topk_tree: workspace too small");
    }
    auto* scores          = static_cast<float*>(workspace);
    const int ld          = score_ld(max_blocks);
    const int total_tiles = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    if (need_scores) {
        const int tiles_per_cta = total_tiles > 2048 ? 4 : 2;
        const dim3 grid(static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                        static_cast<unsigned>((M + kScoreTokensSmall - 1) / kScoreTokensSmall));
        CUDA_CHECK(pdl_launch(indexer_score_kernel<kScoreWarpsSmall, true>, grid,
                              dim3(kScoreWarpsSmall * 32), 0, stream, q_idx, block_keys, positions,
                              block_table, M, max_blocks, tiles_per_cta, scores, ld));
        indexer_score_tree_patch_kernel<<<dim3(static_cast<unsigned>(M), 2u), 128, 0, stream>>>(
            q_idx, tree_idx_blk, tree_dev, max_blocks, scores, ld);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(static_cast<unsigned>(M)),
                          dim3(kSelectThreads), 0, stream, static_cast<const float*>(scores),
                          max_blocks, ld, positions, selected, counts));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
