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
    constexpr int kChunks = kScoreTileBlocks * qsa::kIdxDim / 8;  // 1024 16-byte chunks
    constexpr int kIters  = kChunks / (ScoreWarps * 32);
    if constexpr (ScoreWarps == 8) {
        // 256 threads = 16 blocks x 16 chunks/block: iteration i maps 1:1 to KV page (tile_begin>>4)+i.
        const int row_in_page = thread >> 4;
        const int col         = (thread & 15) * 8;
        const int page_base   = tile_begin >> kPagedIndexerBlocksPerPageShift;
#pragma unroll
        for (int i = 0; i < kIters; ++i) {
            const int row        = i * 16 + row_in_page;
            const int block      = tile_begin + row;
            const bool ok        = block < valid_blocks;
            const int phys_page  = (ok && block_table != nullptr) ? block_table[page_base + i]
                                                                  : (page_base + i);
            const int phys_block = ok ? ((phys_page << kPagedIndexerBlocksPerPageShift) | row_in_page) : 0;
            const __nv_bfloat16* src =
                block_keys + static_cast<std::int64_t>(phys_block) * qsa::kIdxDim + col;
            cp_async_zfill<16, Cache::cg>(tile + row * kScoreStride + col, src, ok ? 16 : 0);
        }
    } else {
        // 128 threads = 8 blocks x 16 chunks/block: two consecutive iterations share one KV page.
        const int row_in_half = thread >> 4;
        const int col         = (thread & 15) * 8;
        const int page_base   = tile_begin >> kPagedIndexerBlocksPerPageShift;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int lpage     = page_base + p;
            const int phys_page = (block_table != nullptr && (lpage << 4) < valid_blocks)
                                      ? block_table[lpage]
                                      : lpage;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row_in_page = half * 8 + row_in_half;
                const int row         = p * 16 + row_in_page;
                const int block       = tile_begin + row;
                const bool ok         = block < valid_blocks;
                const int phys_block =
                    ok ? ((phys_page << kPagedIndexerBlocksPerPageShift) | row_in_page) : 0;
                const __nv_bfloat16* src =
                    block_keys + static_cast<std::int64_t>(phys_block) * qsa::kIdxDim + col;
                cp_async_zfill<16, Cache::cg>(tile + row * kScoreStride + col, src, ok ? 16 : 0);
            }
        }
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
// Select & Fused Score+Compact: exact top-512 of (score, -block_id), emitted in ascending id order.
// ---------------------------------------------------------------------------------------------
constexpr int kSelectThreads  = 512;
constexpr int kSelectWarps    = kSelectThreads / 32;
constexpr int kCandidates     = 4096;
constexpr int kSelectBatch    = 8;  // independent loads in flight per thread
constexpr int kWarpCandidates = kCandidates / kSelectWarps;  // per-warp compaction segment

// 512-element bitonic sort in shared memory (ascending). Requires >= 256 threads in the CTA.
__device__ __forceinline__ void bitonic_sort_512(std::int32_t* arr, int thread) {
    for (int size = 2; size <= qsa::kTopBlocks; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (thread < (qsa::kTopBlocks >> 1)) {
                const int pos        = 2 * thread - (thread & (stride - 1));
                const int partner    = pos ^ stride;
                const bool ascending = (pos & size) == 0;
                const std::int32_t a = arr[pos];
                const std::int32_t b = arr[partner];
                if ((a > b) == ascending) {
                    arr[pos]     = b;
                    arr[partner] = a;
                }
            }
            __syncthreads();
        }
    }
}

struct SelectShared {
    int histogram[256];
    int digit[3];
    int emit_count;
    std::uint32_t cand_key[kCandidates];  // warp w fills [w*256, w*256 + warp_count[w])
    int cand_id[kCandidates];
    union {
        std::uint32_t sample[kSelectThreads];
        std::int32_t out_ids[qsa::kTopBlocks];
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
template <int Threads, bool BreakEarly = true, int StartShift = 24, class Shared, class Visit>
__device__ RadixResult radix_select(int want, Visit visit, Shared& sh) {
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    RadixResult r{0u, 0u, want, 0};
    for (int i = thread; i < 256; i += Threads) sh.histogram[i] = 0;
    __syncthreads();
    for (int shift = StartShift; shift >= 0; shift -= 8) {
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
        if constexpr (BreakEarly) {
            if (r.bucket == r.want) break;  // the whole bucket is taken
        }
    }
    return r;
}

__global__ __launch_bounds__(kSelectThreads) void indexer_select_kernel(
    const float* __restrict__ scores, std::int32_t max_blocks, std::int32_t ld,
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected,
    std::int32_t* __restrict__ counts) {
    __shared__ SelectShared sh;
    pdl_trigger();
    pdl_wait();
    scores           = pdl_coherent(scores);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    const int warp   = thread >> 5;
    const int token  = static_cast<int>(blockIdx.x);
    const int pos    = positions[token];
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
    const float* row           = scores + static_cast<std::int64_t>(token) * ld;  // 16-byte aligned
    auto global_key            = [&](int i) -> std::uint32_t { return ordered_score_bits(row[i]); };
    const unsigned lower_lanes = (1u << lane) - 1u;

    // ---- Threshold from samples (every score is a candidate when they all fit).
    std::uint32_t threshold = 0;
    if (nb > kCandidates) {
        sh.sample[thread] =
            global_key(static_cast<int>((static_cast<std::int64_t>(thread) * nb) / kSelectThreads));
        __syncthreads();
        const int rank = min(
            kSelectThreads,
            static_cast<int>((2LL * qsa::kTopBlocks * kSelectThreads + nb - 1) / nb) + 8);
        threshold =
            radix_select<kSelectThreads, false>(rank, [&](auto&& fn) { fn(sh.sample[thread], true); }, sh)
                .prefix;
    }

    // ---- Compact the candidates (key >= threshold) into per-warp segments: no shared atomics.
    int warp_found    = 0;
    const int vectors = (nb + 3) / 4;
    for (int base = warp * 32; base < vectors; base += kSelectThreads * kSelectBatch) {
        float4 v[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi = base + j * kSelectThreads + lane;
            v[j]         = vi < vectors ? load_vec<float4>(row + 4 * vi)
                                        : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi     = base + j * kSelectThreads + lane;
            const float e[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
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

    if (candidates >= qsa::kTopBlocks && !overflow) {
        // Each warp histograms its own segment's valid candidates.
        const int own       = sh.warp_count[warp];
        const int seg       = warp * kWarpCandidates;
        const RadixResult r = radix_select<kSelectThreads>(
            qsa::kTopBlocks,
            [&](auto&& fn) {
                for (int base = 0; base < own; base += 32) {
                    const int i = base + lane;
                    fn(i < own ? sh.cand_key[seg + i] : 0u, i < own);
                }
            },
            sh);
        // O(N) exact tie-break via inverted block id (all candidate ids are distinct).
        std::uint32_t tie_inv_prefix = 0u;
        std::uint32_t tie_inv_mask   = 0u;
        if (r.want < r.bucket) {
            const RadixResult tr = radix_select<kSelectThreads>(
                r.want,
                [&](auto&& fn) {
                    for (int base = 0; base < own; base += 32) {
                        const int i      = base + lane;
                        const bool match = (i < own) && ((sh.cand_key[seg + i] & r.mask) == r.prefix);
                        const std::uint32_t inv_id =
                            match ? ~static_cast<std::uint32_t>(sh.cand_id[seg + i]) : 0u;
                        fn(inv_id, match);
                    }
                },
                sh);
            tie_inv_prefix = tr.prefix;
            tie_inv_mask   = tr.mask;
        }
        if (thread == 0) sh.emit_count = 0;
        __syncthreads();
        for (int base = 0; base < own; base += 32) {
            const int j    = base + lane;
            bool take      = false;
            int id         = 0;
            if (j < own) {
                const int c             = seg + j;
                const std::uint32_t key = sh.cand_key[c] & r.mask;
                id                      = sh.cand_id[c];
                if (key > r.prefix) {
                    take = true;
                } else if (key == r.prefix) {
                    if (r.want == r.bucket) {
                        take = true;
                    } else {
                        const std::uint32_t inv_id = ~static_cast<std::uint32_t>(id);
                        take                       = (inv_id & tie_inv_mask) >= tie_inv_prefix;
                    }
                }
            }
            const unsigned bits = __ballot_sync(kFullWarpMask, take);
            if (bits != 0u) {
                int wbase = 0;
                if (lane == 0) wbase = atomicAdd(&sh.emit_count, __popc(bits));
                wbase = __shfl_sync(kFullWarpMask, wbase, 0);
                if (take) sh.out_ids[wbase + __popc(bits & lower_lanes)] = id;
            }
        }
        __syncthreads();
        bitonic_sort_512(sh.out_ids, thread);
        out[thread] = sh.out_ids[thread];
        return;
    }

    // ---- Fallback: radix select over every score, then an order-preserving emission.
    const RadixResult r = radix_select<kSelectThreads>(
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
                for (int j = 0; j < kSelectBatch; ++j) {
                    fn(keys[j], base + j * kSelectThreads + thread < nb);
                }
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

// ---------------------------------------------------------------------------------------------
// Fused Prefill Indexer (sample threshold -> L2-tiled score+compact -> SMEM select -> zero-sync
// exact fallback). Eliminates the O(T * nb) global score matrix DRAM round-trip and L2 thrashing.
// ---------------------------------------------------------------------------------------------
constexpr int kCompactWarps       = 8;
constexpr int kCompactThreads     = kCompactWarps * 32;  // 256
constexpr int kMaxSampleCount     = 2048;
constexpr int kCompactCandSmem    = 4096;
constexpr int kCompactCandCapBig  = 6144;
constexpr int kCompactCandCapStd  = 4096;

__device__ __forceinline__ int resolve_sample_domain(const std::int32_t* __restrict__ positions,
                                                     int tokens, int max_blocks) {
    const int last_pos = positions[tokens - 1];
    if (last_pos < 0) return max_blocks;
    return min(max_blocks, (last_pos + 1) / qsa::kBlock);
}

__device__ __forceinline__ int sample_block_id(int s_idx, int nb_domain, int s_eff) {
    const std::int64_t lo  = (static_cast<std::int64_t>(s_idx) * nb_domain) / s_eff;
    const std::int64_t hi  = (static_cast<std::int64_t>(s_idx + 1) * nb_domain) / s_eff;
    const std::int64_t len = hi - lo;
    if (len <= 1) return static_cast<int>(lo);
    const std::uint32_t h = static_cast<std::uint32_t>(s_idx) * 2654435761u;
    return static_cast<int>(lo + static_cast<std::int64_t>((h >> 16) % static_cast<std::uint32_t>(len)));
}

__device__ __forceinline__ void score_load_sample_tile(__nv_bfloat16* tile,
                                                       const __nv_bfloat16* __restrict__ block_keys,
                                                       const std::int32_t* __restrict__ block_table,
                                                       int tile_begin, int nb_domain, int s_eff,
                                                       int thread) {
    const int row_in_group = thread >> 4;  // 0..15
    const int col          = (thread & 15) * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row    = i * 16 + row_in_group;
        const int s_idx  = tile_begin + row;
        const bool ok    = s_idx < s_eff;
        const int block  = ok ? sample_block_id(s_idx, nb_domain, s_eff) : 0;
        const int pblock = ok ? paged_indexer_physical_block(block, block_table) : 0;
        const __nv_bfloat16* src =
            block_keys + static_cast<std::int64_t>(pblock) * qsa::kIdxDim + col;
        cp_async_zfill<16, Cache::cg>(tile + row * kScoreStride + col, src, ok ? 16 : 0);
    }
}

// Load 4 tokens (16 rows x 128 bf16) into BF16 m16n8k16 A-fragments (bit-exact with baseline).
__device__ __forceinline__ void load_q_frag_bf16(const __nv_bfloat16* __restrict__ q_idx, int wt,
                                                 int tokens, int lane, unsigned (&a)[8][4]) {
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int row0 = wt * qsa::kIdxHeads + g;
    const int row1 = row0 + 8;
    const bool ok0 = row0 < tokens * qsa::kIdxHeads;
    const bool ok1 = row1 < tokens * qsa::kIdxHeads;
    const auto* q0 = reinterpret_cast<const unsigned*>(
        q_idx + static_cast<std::int64_t>(row0) * qsa::kIdxDim);
    const auto* q1 = reinterpret_cast<const unsigned*>(
        q_idx + static_cast<std::int64_t>(row1) * qsa::kIdxDim);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col = ks * 8 + c;
        a[ks][0]      = ok0 ? q0[col] : 0u;
        a[ks][1]      = ok1 ? q1[col] : 0u;
        a[ks][2]      = ok0 ? q0[col + 4] : 0u;
        a[ks][3]      = ok1 ? q1[col + 4] : 0u;
    }
}

// Stage 1a: Score `num_samples` stratified blocks for every query token using bit-exact BF16 MMA.
// Writes ordered uint32 score bits into sample_scores[chunk][num_samples].
// Grid: x = M_ctas (32 tokens/CTA), y = sample_slices.
__global__ __launch_bounds__(kCompactThreads, 2) void indexer_sample_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_table,
    std::int32_t tokens, std::int32_t max_blocks, std::int32_t num_samples,
    std::int32_t tiles_per_cta, std::uint32_t* __restrict__ sample_scores) {
    __shared__ alignas(16) __nv_bfloat16 tiles[2][kScoreTileBlocks * kScoreStride];
    pdl_trigger();
    pdl_wait();
    q_idx      = pdl_coherent(q_idx);
    block_keys = pdl_coherent(block_keys);

    const int nb_domain = resolve_sample_domain(positions, tokens, max_blocks);
    if (nb_domain <= qsa::kTopBlocks) return;
    const int s_eff      = min(num_samples, nb_domain);
    const int tile_first = static_cast<int>(blockIdx.y) * tiles_per_cta;
    const int tile_last =
        min(tile_first + tiles_per_cta, (s_eff + kScoreTileBlocks - 1) / kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    const int thread     = static_cast<int>(threadIdx.x);
    const int warp       = thread >> 5;
    const int lane       = thread & 31;
    const int token_base = static_cast<int>(blockIdx.x) * kScoreTokensLarge;
    const int warp_token = token_base + warp * 4;
    const bool active    = warp_token < tokens;
    const int c          = lane & 3;

    unsigned a[8][4];
    load_q_frag_bf16(q_idx, warp_token, tokens, lane, a);

    score_load_sample_tile(tiles[0], block_keys, block_table, tile_first * kScoreTileBlocks,
                           nb_domain, s_eff, thread);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) {
            score_load_sample_tile(tiles[stage ^ 1], block_keys, block_table,
                                   (tile + 1) * kScoreTileBlocks, nb_domain, s_eff, thread);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (active) {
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
                        const int s_idx = tile * kScoreTileBlocks + np * 16 + h * 8 + 2 * c;
                        const int t0    = warp_token + (lane >> 4);
                        const int t1    = t0 + 2;
                        if (s_idx < s_eff) {
                            const bool two = s_idx + 1 < s_eff;
                            if (t0 < tokens) {
                                std::uint32_t* dst = sample_scores +
                                                     static_cast<std::int64_t>(t0) * num_samples +
                                                     s_idx;
                                dst[0] = ordered_score_bits(v[0]);
                                if (two) dst[1] = ordered_score_bits(v[1]);
                            }
                            if (t1 < tokens) {
                                std::uint32_t* dst = sample_scores +
                                                     static_cast<std::int64_t>(t1) * num_samples +
                                                     s_idx;
                                dst[0] = ordered_score_bits(v[2]);
                                if (two) dst[1] = ordered_score_bits(v[3]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

struct ThresholdShared {
    int histogram[256];
    int digit[3];
    int valid_count;
    std::uint32_t keys[kMaxSampleCount];
};

// Stage 1b: Pick exact Chernoff-safe 32-bit threshold tau[tok] using radix select.
__global__ __launch_bounds__(kCompactThreads) void indexer_pick_threshold_kernel(
    const std::uint32_t* __restrict__ sample_scores, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, std::int32_t max_blocks, std::int32_t num_samples,
    std::uint32_t* __restrict__ tau, std::int32_t* __restrict__ cand_counts,
    std::int32_t* __restrict__ fallback_count) {
    __shared__ ThresholdShared sh;
    pdl_trigger();
    pdl_wait();
    const int thread = static_cast<int>(threadIdx.x);
    const int tok    = static_cast<int>(blockIdx.x);
    if (tok == 0 && thread == 0) *fallback_count = 0;
    if (thread == 0) cand_counts[tok] = 0;

    const int pos = positions[tok];
    if (pos < 0) {
        if (thread == 0) tau[tok] = 0xffffffffu;
        return;
    }
    const int nb_t = min(max_blocks, (pos + 1) / qsa::kBlock);
    if (nb_t <= qsa::kTopBlocks) {
        if (thread == 0) tau[tok] = 0xffffffffu;
        return;
    }
    const int nb_domain = resolve_sample_domain(positions, tokens, max_blocks);
    if (nb_t > nb_domain || nb_domain <= qsa::kTopBlocks) {
        if (thread == 0) tau[tok] = 0u;
        return;
    }
    const int s_eff = min(num_samples, nb_domain);
    const std::uint32_t* row =
        pdl_coherent(sample_scores) + static_cast<std::int64_t>(tok) * num_samples;
    if (thread == 0) sh.valid_count = 0;
    __syncthreads();

    int local_valid = 0;
    for (int i = thread; i < s_eff; i += kCompactThreads) {
        const int blk = sample_block_id(i, nb_domain, s_eff);
        const bool ok = blk < nb_t;
        if (ok) ++local_valid;
        sh.keys[i] = ok ? row[i] : 0u;
    }
    const int warp_valid = warp_sum(local_valid);
    if ((thread & 31) == 0 && warp_valid > 0) atomicAdd(&sh.valid_count, warp_valid);
    __syncthreads();

    const int s_valid = sh.valid_count;
    if (s_valid < 64) {
        if (thread == 0) tau[tok] = 0u;
        return;
    }
    const int rank = min(
        s_valid,
        max(1, static_cast<int>((5LL * qsa::kTopBlocks * s_valid + 2LL * nb_t - 1) / (2LL * nb_t)) +
                   8));
    const int sv_round  = (s_valid + kCompactThreads - 1) & ~(kCompactThreads - 1);
    const RadixResult r = radix_select<kCompactThreads, false, 24>(
        rank,
        [&](auto&& fn) {
            for (int i = thread; i < sv_round; i += kCompactThreads) {
                const bool ok = i < s_valid;
                fn(ok ? sh.keys[i] : 0u, ok);
            }
        },
        sh);
    if (thread == 0) tau[tok] = r.prefix;
}

// Stage 2: L2-tiled single-pass bit-exact BF16 MMA scoring + inline threshold filter +
// warp-aggregated compaction into cand_buf.
// Grid: x = M_ctas (L2 reuse across all queries), y = N_slices.
template <int MRepeats>
__global__ __launch_bounds__(kCompactThreads, 2) void indexer_score_compact_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_table,
    const std::uint32_t* __restrict__ tau, std::int32_t tokens, std::int32_t max_blocks,
    std::int32_t tiles_per_slice, std::int32_t cand_cap, std::uint64_t* __restrict__ cand_buf,
    std::int32_t* __restrict__ cand_counts) {
    constexpr int kTokPerWarp = 4 * MRepeats;
    constexpr int kTokPerCta  = kCompactWarps * kTokPerWarp;
    __shared__ alignas(16) __nv_bfloat16 tiles[2][kScoreTileBlocks * kScoreStride];
    pdl_trigger();
    pdl_wait();
    q_idx      = pdl_coherent(q_idx);
    block_keys = pdl_coherent(block_keys);
    tau        = pdl_coherent(tau);

    const int thread     = static_cast<int>(threadIdx.x);
    const int warp       = thread >> 5;
    const int lane       = thread & 31;
    const int token_base = static_cast<int>(blockIdx.x) * kTokPerCta;
    const int last_token = min(tokens, token_base + kTokPerCta) - 1;
    if (last_token < token_base) return;
    const int last_pos = positions[last_token];
    if (last_pos < 0) return;
    const int nb_max = min(max_blocks, (last_pos + 1) / qsa::kBlock);
    if (nb_max <= qsa::kTopBlocks) return;

    const int tile_first = static_cast<int>(blockIdx.y) * tiles_per_slice;
    const int tile_last =
        min(tile_first + tiles_per_slice, (nb_max + kScoreTileBlocks - 1) / kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    const int c             = lane & 3;
    const int sub           = (lane >> 2) & 3;
    const int blk_lane_off  = 2 * c + (sub & 1);
    const unsigned grp_sh   = static_cast<unsigned>(lane & ~7);
    const unsigned grp_mask = 0xffu << grp_sh;
    const unsigned grp_low  = (1u << (lane & 7)) - 1u;

    unsigned a[MRepeats][8][4];
    const int my_tok0 = token_base + warp * kTokPerWarp + (lane >> 4) + (sub & 2);
    int my_nb[MRepeats];
    std::uint32_t my_tau[MRepeats];
    int my_eq_emitted[MRepeats];
    bool warp_active = false;

#pragma unroll
    for (int m = 0; m < MRepeats; ++m) {
        const int wt = token_base + warp * kTokPerWarp + m * 4;
        if (wt < tokens) warp_active = true;
        load_q_frag_bf16(q_idx, wt, tokens, lane, a[m]);
        const int tok    = my_tok0 + m * 4;
        my_eq_emitted[m] = 0;
        if (tok < tokens) {
            const int p  = positions[tok];
            const int nb = (p >= 0) ? min(max_blocks, (p + 1) / qsa::kBlock) : 0;
            my_nb[m]     = (nb > qsa::kTopBlocks) ? nb : 0;
            my_tau[m]    = (nb > qsa::kTopBlocks) ? tau[tok] : 0xffffffffu;
        } else {
            my_nb[m]  = 0;
            my_tau[m] = 0xffffffffu;
        }
    }

    score_load_tile<kCompactWarps>(tiles[0], block_keys, block_table,
                                   tile_first * kScoreTileBlocks, nb_max, thread);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) {
            score_load_tile<kCompactWarps>(tiles[stage ^ 1], block_keys, block_table,
                                           (tile + 1) * kScoreTileBlocks, nb_max, thread);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (warp_active) {
            const __nv_bfloat16* t = tiles[stage];
#pragma unroll
            for (int np = 0; np < kScoreTileBlocks / 16; ++np) {
                float acc[MRepeats][2][4] = {};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int key = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int col = ks * 16 + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(t + key * kScoreStride + col));
#pragma unroll
                    for (int m = 0; m < MRepeats; ++m) {
                        mma_bf16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                                 a[m][ks][0], a[m][ks][1], a[m][ks][2], a[m][ks][3], b0, b1);
                        mma_bf16(acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3],
                                 a[m][ks][0], a[m][ks][1], a[m][ks][2], a[m][ks][3], b2, b3);
                    }
                }
#pragma unroll
                for (int m = 0; m < MRepeats; ++m) {
                    const int tok = my_tok0 + m * 4;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float v[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            v[i] = fmaxf(acc[m][h][i], 0.0f);
                            v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 4);
                            v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 8);
                        }
                        const float my_sc =
                            (sub == 0) ? v[0] : ((sub == 1) ? v[1] : ((sub == 2) ? v[2] : v[3]));
                        const std::uint32_t my_bit = ordered_score_bits(my_sc);
                        const int my_blk =
                            tile * kScoreTileBlocks + np * 16 + h * 8 + blk_lane_off;
                        const bool valid   = my_blk < my_nb[m];
                        const bool is_gt   = valid && (my_bit > my_tau[m]);
                        const bool is_eq   = valid && (my_bit == my_tau[m]);
                        const bool raw_hit =
                            is_gt || (is_eq && my_eq_emitted[m] < qsa::kTopBlocks);
                        const unsigned hit_mask = __ballot_sync(kFullWarpMask, raw_hit);
                        if (hit_mask != 0u) {
                            const unsigned eq_mask = __ballot_sync(kFullWarpMask, is_eq);
                            if (eq_mask != 0u) {
                                my_eq_emitted[m] += __popc((eq_mask >> grp_sh) & 0xffu);
                            }
                            const unsigned grp_hits = (hit_mask >> grp_sh) & 0xffu;
                            if (grp_hits != 0u) {
                                const int cnt    = __popc(grp_hits);
                                const int leader = static_cast<int>(grp_sh) + __ffs(grp_hits) - 1;
                                int base_slot    = 0;
                                if (lane == leader) {
                                    base_slot = atomicAdd(&cand_counts[tok], cnt);
                                }
                                base_slot = __shfl_sync(grp_mask, base_slot, leader);
                                if (raw_hit) {
                                    const int slot = base_slot + __popc(grp_hits & grp_low);
                                    if (slot < cand_cap) {
                                        cand_buf[static_cast<std::int64_t>(tok) * cand_cap + slot] =
                                            (static_cast<std::uint64_t>(my_bit) << 32) |
                                            static_cast<std::uint32_t>(my_blk);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

struct SelectCompactShared {
    int histogram[256];
    int digit[3];
    int emit_count;
    std::uint32_t cand_key[kCompactCandSmem];
    std::int32_t cand_id[kCompactCandSmem];
    std::int32_t out_ids[qsa::kTopBlocks];
};

// Stage 3: SMEM radix select on exact 32-bit score keys + O(N) lowest-id tie-break + bitonic sort.
__global__ __launch_bounds__(kCompactThreads, 2) void indexer_select_compact_kernel(
    const std::uint64_t* __restrict__ cand_buf, const std::int32_t* __restrict__ cand_counts,
    const std::int32_t* __restrict__ positions, std::int32_t max_blocks, std::int32_t cand_cap,
    std::int32_t* __restrict__ selected, std::int32_t* __restrict__ counts,
    std::int32_t* __restrict__ fallback_list, std::int32_t* __restrict__ fallback_count) {
    __shared__ SelectCompactShared sh;
    pdl_trigger();
    pdl_wait();
    cand_buf    = pdl_coherent(cand_buf);
    cand_counts = pdl_coherent(cand_counts);

    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    const int tok    = static_cast<int>(blockIdx.x);
    const int pos    = positions[tok];
    if (pos < 0) {
        if (thread == 0) counts[tok] = 0;
        return;
    }
    const int nb      = min(max_blocks, (pos + 1) / qsa::kBlock);
    std::int32_t* out = selected + static_cast<std::int64_t>(tok) * qsa::kTopBlocks;
    if (nb <= qsa::kTopBlocks) {
        for (int i = thread; i < nb; i += kCompactThreads) out[i] = i;
        if (thread == 0) counts[tok] = nb;
        return;
    }
    if (thread == 0) counts[tok] = qsa::kTopBlocks;

    const int n_cand = cand_counts[tok];
    if (n_cand < qsa::kTopBlocks || n_cand > cand_cap) {
        if (thread == 0) {
            const int fi      = atomicAdd(fallback_count, 1);
            fallback_list[fi] = tok;
        }
        return;
    }

    const std::uint64_t* row   = cand_buf + static_cast<std::int64_t>(tok) * cand_cap;
    const unsigned lower_lanes = (1u << lane) - 1u;
    const int n_round          = (n_cand + kCompactThreads - 1) & ~(kCompactThreads - 1);

    if (n_cand <= kCompactCandSmem) {
        for (int i = thread; i < n_cand; i += kCompactThreads) {
            const std::uint64_t entry = row[i];
            sh.cand_key[i]            = static_cast<std::uint32_t>(entry >> 32);
            sh.cand_id[i]             = static_cast<std::int32_t>(entry & 0xffffffffu);
        }
        __syncthreads();
        const RadixResult r = radix_select<kCompactThreads, true, 24>(
            qsa::kTopBlocks,
            [&](auto&& fn) {
                for (int i = thread; i < n_round; i += kCompactThreads) {
                    const bool ok = i < n_cand;
                    fn(ok ? sh.cand_key[i] : 0u, ok);
                }
            },
            sh);
        std::uint32_t tie_inv_prefix = 0u;
        std::uint32_t tie_inv_mask   = 0u;
        if (r.want < r.bucket) {
            const RadixResult tr = radix_select<kCompactThreads, true, 24>(
                r.want,
                [&](auto&& fn) {
                    for (int i = thread; i < n_round; i += kCompactThreads) {
                        const bool match =
                            (i < n_cand) && ((sh.cand_key[i] & r.mask) == r.prefix);
                        const std::uint32_t inv_id =
                            match ? ~static_cast<std::uint32_t>(sh.cand_id[i]) : 0u;
                        fn(inv_id, match);
                    }
                },
                sh);
            tie_inv_prefix = tr.prefix;
            tie_inv_mask   = tr.mask;
        }
        if (thread == 0) sh.emit_count = 0;
        __syncthreads();
        for (int i = thread; i < n_round; i += kCompactThreads) {
            bool take = false;
            int id    = 0;
            if (i < n_cand) {
                const std::uint32_t key = sh.cand_key[i] & r.mask;
                id                      = sh.cand_id[i];
                if (key > r.prefix) {
                    take = true;
                } else if (key == r.prefix) {
                    if (r.want == r.bucket) {
                        take = true;
                    } else {
                        const std::uint32_t inv_id = ~static_cast<std::uint32_t>(id);
                        take                       = (inv_id & tie_inv_mask) >= tie_inv_prefix;
                    }
                }
            }
            const unsigned bits = __ballot_sync(kFullWarpMask, take);
            if (bits != 0u) {
                int wbase = 0;
                if (lane == 0) wbase = atomicAdd(&sh.emit_count, __popc(bits));
                wbase = __shfl_sync(kFullWarpMask, wbase, 0);
                if (take) sh.out_ids[wbase + __popc(bits & lower_lanes)] = id;
            }
        }
    } else {
        const RadixResult r = radix_select<kCompactThreads, true, 24>(
            qsa::kTopBlocks,
            [&](auto&& fn) {
                for (int i = thread; i < n_round; i += kCompactThreads) {
                    const bool ok = i < n_cand;
                    fn(ok ? static_cast<std::uint32_t>(row[i] >> 32) : 0u, ok);
                }
            },
            sh);
        std::uint32_t tie_inv_prefix = 0u;
        std::uint32_t tie_inv_mask   = 0u;
        if (r.want < r.bucket) {
            const RadixResult tr = radix_select<kCompactThreads, true, 24>(
                r.want,
                [&](auto&& fn) {
                    for (int i = thread; i < n_round; i += kCompactThreads) {
                        bool match           = false;
                        std::uint32_t inv_id = 0u;
                        if (i < n_cand) {
                            const std::uint64_t e = row[i];
                            const std::uint32_t k = static_cast<std::uint32_t>(e >> 32);
                            if ((k & r.mask) == r.prefix) {
                                match  = true;
                                inv_id = ~static_cast<std::uint32_t>(e & 0xffffffffu);
                            }
                        }
                        fn(inv_id, match);
                    }
                },
                sh);
            tie_inv_prefix = tr.prefix;
            tie_inv_mask   = tr.mask;
        }
        if (thread == 0) sh.emit_count = 0;
        __syncthreads();
        for (int i = thread; i < n_round; i += kCompactThreads) {
            bool take = false;
            int id    = 0;
            if (i < n_cand) {
                const std::uint64_t e   = row[i];
                const std::uint32_t key = static_cast<std::uint32_t>(e >> 32) & r.mask;
                id                      = static_cast<std::int32_t>(e & 0xffffffffu);
                if (key > r.prefix) {
                    take = true;
                } else if (key == r.prefix) {
                    if (r.want == r.bucket) {
                        take = true;
                    } else {
                        const std::uint32_t inv_id = ~static_cast<std::uint32_t>(id);
                        take                       = (inv_id & tie_inv_mask) >= tie_inv_prefix;
                    }
                }
            }
            const unsigned bits = __ballot_sync(kFullWarpMask, take);
            if (bits != 0u) {
                int wbase = 0;
                if (lane == 0) wbase = atomicAdd(&sh.emit_count, __popc(bits));
                wbase = __shfl_sync(kFullWarpMask, wbase, 0);
                if (take) sh.out_ids[wbase + __popc(bits & lower_lanes)] = id;
            }
        }
    }

    __syncthreads();
    bitonic_sort_512(sh.out_ids, thread);
    out[thread]                   = sh.out_ids[thread];
    out[thread + kCompactThreads] = sh.out_ids[thread + kCompactThreads];
}

struct FallbackExactShared {
    union {
        alignas(16) __nv_bfloat16 tiles[2][kScoreTileBlocks * kScoreStride];
        struct {
            int histogram[256];
            int digit[3];
            int warp_gt[kCompactWarps];
            int warp_eq[kCompactWarps];
        } sel;
    };
};

// Stage 4: Zero-host-sync exact fallback using identical BF16 MMA + radix select.
__global__ __launch_bounds__(kCompactThreads) void indexer_fallback_exact_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_table,
    std::int32_t max_blocks, std::int32_t ld, const std::int32_t* __restrict__ fallback_list,
    const std::int32_t* __restrict__ fallback_count, std::uint32_t* __restrict__ scratch_scores,
    std::int32_t* __restrict__ selected) {
    const int fb_total = *fallback_count;
    if (fb_total == 0) return;

    __shared__ FallbackExactShared sh;
    const int thread           = static_cast<int>(threadIdx.x);
    const int warp             = thread >> 5;
    const int lane             = thread & 31;
    const int g                = lane >> 2;
    const int c                = lane & 3;
    const unsigned lower_lanes = (1u << lane) - 1u;
    std::uint32_t* row         = scratch_scores + static_cast<std::int64_t>(blockIdx.x) * ld;

    for (int fi = static_cast<int>(blockIdx.x); fi < fb_total; fi += static_cast<int>(gridDim.x)) {
        const int tok = fallback_list[fi];
        const int pos = positions[tok];
        const int nb  = min(max_blocks, (pos + 1) / qsa::kBlock);
        if (nb <= qsa::kTopBlocks) continue;

        unsigned a[8][4];
        {
            const bool ok0 = g < qsa::kIdxHeads;
            const auto* q0 = reinterpret_cast<const unsigned*>(
                q_idx + static_cast<std::int64_t>(tok * qsa::kIdxHeads + g) * qsa::kIdxDim);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int col = ks * 8 + c;
                a[ks][0]      = ok0 ? q0[col] : 0u;
                a[ks][1]      = 0u;
                a[ks][2]      = ok0 ? q0[col + 4] : 0u;
                a[ks][3]      = 0u;
            }
        }

        const int total_tiles = (nb + kScoreTileBlocks - 1) / kScoreTileBlocks;
        score_load_tile<kCompactWarps>(sh.tiles[0], block_keys, block_table, 0, nb, thread);
        cp_commit();
        for (int tile = 0; tile < total_tiles; ++tile) {
            const int stage = tile & 1;
            if (tile + 1 < total_tiles) {
                score_load_tile<kCompactWarps>(sh.tiles[stage ^ 1], block_keys, block_table,
                                               (tile + 1) * kScoreTileBlocks, nb, thread);
            }
            cp_commit();
            cp_wait<1>();
            __syncthreads();
            const __nv_bfloat16* t = sh.tiles[stage];
            float acc[4]           = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int key = warp * 8 + (lane & 7);
                const int col = ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(t + key * kScoreStride + col));
                mma_bf16(acc[0], acc[1], acc[2], acc[3], a[ks][0], a[ks][1], a[ks][2], a[ks][3], b0,
                         b1);
            }
            float v0 = fmaxf(acc[0], 0.0f);
            float v1 = fmaxf(acc[1], 0.0f);
            v0 += __shfl_xor_sync(kFullWarpMask, v0, 4);
            v0 += __shfl_xor_sync(kFullWarpMask, v0, 8);
            v1 += __shfl_xor_sync(kFullWarpMask, v1, 4);
            v1 += __shfl_xor_sync(kFullWarpMask, v1, 8);
            if (lane < 4) {
                const int blk = tile * kScoreTileBlocks + warp * 8 + 2 * c;
                if (blk < nb) row[blk] = ordered_score_bits(v0);
                if (blk + 1 < nb) row[blk + 1] = ordered_score_bits(v1);
            }
            __syncthreads();
        }

        const int nb_round  = (nb + kCompactThreads - 1) & ~(kCompactThreads - 1);
        const RadixResult r = radix_select<kCompactThreads, true, 24>(
            qsa::kTopBlocks,
            [&](auto&& fn) {
                for (int i = thread; i < nb_round; i += kCompactThreads) {
                    const bool ok = i < nb;
                    fn(ok ? row[i] : 0u, ok);
                }
            },
            sh.sel);
        const int segment = (((nb + kCompactWarps - 1) / kCompactWarps) + 31) & ~31;
        const int begin   = warp * segment;
        const int end     = min(nb, begin + segment);
        int gt = 0, eq = 0;
        for (int base = begin; base < end; base += 32) {
            const int i           = base + lane;
            const std::uint32_t k = i < end ? (row[i] & r.mask) : 0u;
            gt += __popc(__ballot_sync(kFullWarpMask, i < end && k > r.prefix));
            eq += __popc(__ballot_sync(kFullWarpMask, i < end && k == r.prefix));
        }
        if (lane == 0) {
            sh.sel.warp_gt[warp] = gt;
            sh.sel.warp_eq[warp] = eq;
        }
        __syncthreads();
        int eq_rank = 0, slot = 0;
        for (int w = 0; w < warp; ++w) {
            slot += sh.sel.warp_gt[w] + min(sh.sel.warp_eq[w], max(0, r.want - eq_rank));
            eq_rank += sh.sel.warp_eq[w];
        }
        std::int32_t* out = selected + static_cast<std::int64_t>(tok) * qsa::kTopBlocks;
        for (int base = begin; base < end; base += 32) {
            const int i              = base + lane;
            const std::uint32_t k    = i < end ? (row[i] & r.mask) : 0u;
            const bool is_eq         = i < end && k == r.prefix;
            const unsigned eq_bits   = __ballot_sync(kFullWarpMask, is_eq);
            const bool take          = i < end && (k > r.prefix ||
                                          (is_eq && eq_rank + __popc(eq_bits & lower_lanes) < r.want));
            const unsigned take_bits = __ballot_sync(kFullWarpMask, take);
            if (take) out[slot + __popc(take_bits & lower_lanes)] = i;
            eq_rank += __popc(eq_bits);
            slot += __popc(take_bits);
        }
        __syncthreads();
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
    const int ld          = score_ld(max_blocks);
    const int total_tiles = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;

    // Fused prefill path: avoids materializing O(T * nb) global FP32 score matrix and tiles
    // block_keys across L2-resident N-slices shared by all query CTAs.
    if (need_scores && tokens >= 32 && max_blocks > kCandidates) {
        auto align256 = [](std::size_t x) -> std::size_t { return (x + 255u) & ~std::size_t(255u); };
        const int target_chunk = std::min(tokens, 2048);
        const std::size_t max_hdr_bytes =
            align256(static_cast<std::size_t>(target_chunk) * sizeof(std::uint32_t)) +
            align256(static_cast<std::size_t>(target_chunk) * sizeof(std::int32_t)) +
            align256(static_cast<std::size_t>(target_chunk) * sizeof(std::int32_t)) + 256u;
        if (workspace_bytes > max_hdr_bytes) {
            const std::size_t avail_bytes = workspace_bytes - max_hdr_bytes;
            const int cand_cap =
                (avail_bytes >= static_cast<std::size_t>(target_chunk) * kCompactCandCapBig *
                                    sizeof(std::uint64_t))
                    ? kCompactCandCapBig
                    : kCompactCandCapStd;
            const std::size_t per_tok_bytes =
                static_cast<std::size_t>(cand_cap) * sizeof(std::uint64_t);
            int fused_chunk =
                static_cast<int>(std::min<std::size_t>(target_chunk, avail_bytes / per_tok_bytes));
            if (fused_chunk >= 64) {
                if (fused_chunk < tokens) fused_chunk = (fused_chunk / 64) * 64;
                const int num_samples =
                    max_blocks <= 16384 ? 512 : (max_blocks <= 65536 ? 1024 : 2048);
                const int sample_tiles = (num_samples + kScoreTileBlocks - 1) / kScoreTileBlocks;
                const int max_fb_ctas  = static_cast<int>(
                    avail_bytes / (static_cast<std::size_t>(ld) * sizeof(float)));

                auto* base = static_cast<std::uint8_t*>(workspace);
                for (int begin = 0; begin < tokens; begin += fused_chunk) {
                    const int chunk = std::min(fused_chunk, tokens - begin);
                    const auto* q_ptr = static_cast<const __nv_bfloat16*>(
                        q_idx + static_cast<std::int64_t>(begin) * qsa::kIdxHeads * qsa::kIdxDim);
                    std::size_t off = 0;
                    auto* tau_ptr   = reinterpret_cast<std::uint32_t*>(base + off);
                    off += align256(static_cast<std::size_t>(chunk) * sizeof(std::uint32_t));
                    auto* cnt_ptr = reinterpret_cast<std::int32_t*>(base + off);
                    off += align256(static_cast<std::size_t>(chunk) * sizeof(std::int32_t));
                    auto* fb_list = reinterpret_cast<std::int32_t*>(base + off);
                    off += align256(static_cast<std::size_t>(chunk) * sizeof(std::int32_t));
                    auto* fb_cnt = reinterpret_cast<std::int32_t*>(base + off);
                    off += 256u;
                    auto* cand_ptr = reinterpret_cast<std::uint64_t*>(base + off);

                    // Stage 1a: sample scoring into cand_ptr (aliased as uint32_t[chunk][num_samples]).
                    {
                        const int m_ctas = (chunk + kScoreTokensLarge - 1) / kScoreTokensLarge;
                        const int s_slices = std::min(sample_tiles, std::max(1, 96 / std::max(1, m_ctas)));
                        const int s_tiles_per_cta = (sample_tiles + s_slices - 1) / s_slices;
                        const dim3 grid(static_cast<unsigned>(m_ctas),
                                        static_cast<unsigned>((sample_tiles + s_tiles_per_cta - 1) /
                                                              s_tiles_per_cta));
                        CUDA_CHECK(pdl_launch(
                            indexer_sample_score_kernel, grid, dim3(kCompactThreads), 0, stream,
                            q_ptr, block_keys, positions + begin, block_table, chunk, max_blocks,
                            num_samples, s_tiles_per_cta,
                            reinterpret_cast<std::uint32_t*>(cand_ptr)));
                    }

                    // Stage 1b: pick per-token threshold tau[tok] & clear cand_counts/fallback_count.
                    CUDA_CHECK(pdl_launch(
                        indexer_pick_threshold_kernel, dim3(static_cast<unsigned>(chunk)),
                        dim3(kCompactThreads), 0, stream,
                        reinterpret_cast<const std::uint32_t*>(cand_ptr), positions + begin, chunk,
                        max_blocks, num_samples, tau_ptr, cnt_ptr, fb_cnt));

                    // Stage 2: L2-tiled score + inline register filter + warp-aggregated compaction.
                    const bool use_m2 = chunk >= 512;
                    const int tok_per_cta = use_m2 ? (kCompactWarps * 8) : (kCompactWarps * 4);
                    const int m_ctas      = (chunk + tok_per_cta - 1) / tok_per_cta;
                    // Cap slices so worst-case all-tied (== tau) emissions stay inside cand_cap
                    // while keeping each active wave's block_keys footprint inside 24 MiB L2.
                    const int max_slices = (cand_cap == kCompactCandCapBig) ? 9 : 6;
                    int target_slices    = std::max(1, (total_tiles + 383) / 384);
                    const int min_wave_slices = std::max(1, (96 + m_ctas - 1) / m_ctas);
                    target_slices        = std::max(target_slices, min_wave_slices);
                    // Snap to a multiple of min_wave_slices when helpful to avoid tail waves.
                    if (use_m2 && m_ctas == 32) {
                        if (total_tiles <= 512) target_slices = 3;
                        else if (total_tiles <= 2048) target_slices = 6;
                        else target_slices = max_slices;
                    }
                    const int n_slices       = std::min({total_tiles, max_slices, target_slices});
                    const int tiles_per_slice = (total_tiles + n_slices - 1) / n_slices;
                    const dim3 grid_sc(static_cast<unsigned>(m_ctas),
                                       static_cast<unsigned>((total_tiles + tiles_per_slice - 1) /
                                                             tiles_per_slice));
                    if (use_m2) {
                        CUDA_CHECK(pdl_launch(indexer_score_compact_kernel<2>, grid_sc,
                                              dim3(kCompactThreads), 0, stream, q_ptr, block_keys,
                                              positions + begin, block_table, tau_ptr, chunk,
                                              max_blocks, tiles_per_slice, cand_cap, cand_ptr,
                                              cnt_ptr));
                    } else {
                        CUDA_CHECK(pdl_launch(indexer_score_compact_kernel<1>, grid_sc,
                                              dim3(kCompactThreads), 0, stream, q_ptr, block_keys,
                                              positions + begin, block_table, tau_ptr, chunk,
                                              max_blocks, tiles_per_slice, cand_cap, cand_ptr,
                                              cnt_ptr));
                    }

                    // Stage 3: SMEM radix select + O(N) tie-break + 512-element bitonic sort.
                    CUDA_CHECK(pdl_launch(
                        indexer_select_compact_kernel, dim3(static_cast<unsigned>(chunk)),
                        dim3(kCompactThreads), 0, stream, cand_ptr, cnt_ptr, positions + begin,
                        max_blocks, cand_cap,
                        selected + static_cast<std::int64_t>(begin) * qsa::kTopBlocks,
                        counts + begin, fb_list, fb_cnt));

                    // Stage 4: zero-host-sync exact fallback (exits immediately when *fb_cnt == 0).
                    const int fb_ctas = std::min({chunk, std::max(1, max_fb_ctas), 64});
                    indexer_fallback_exact_kernel<<<dim3(static_cast<unsigned>(fb_ctas)),
                                                    dim3(kCompactThreads), 0, stream>>>(
                        q_ptr, block_keys, positions + begin, block_table, max_blocks, ld, fb_list,
                        fb_cnt, reinterpret_cast<std::uint32_t*>(cand_ptr),
                        selected + static_cast<std::int64_t>(begin) * qsa::kTopBlocks);
                    CUDA_CHECK(cudaGetLastError());
                }
                return;
            }
        }
    }

    // Dense path for decode, short contexts (max_blocks <= 4096), or tiny workspaces.
    auto* scores = static_cast<float*>(workspace);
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
