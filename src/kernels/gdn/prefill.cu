// GDN prefill recurrence: chunked (WY) form over the leading T - T%64 tokens using L2-resident
// macro-stripes, shared Q/K-head preparation, FP32 WY forward substitution, FP32 register-resident
// recurrent state S, and pipelined cp.async + BF16 Tensor Core MMA (FP32 accumulate); exact
// per-token FP32 recurrence handles the <64-token tail.
//
// Per chunk of 64 tokens and value head h (Q/K head h / kGroup), with G_t = sum_{s<=t} g_s:
//   L[i][j]   = beta_i e^{G_i-G_j} (k_i . k_j)          (i > j)
//   Aqk[i][j] = e^{G_i-G_j} (q_i . k_j)                 (i >= j)
//   (I + L) [U | W] = [beta v | beta e^{G} k]           (exact FP32 forward substitution)
//   v_new     = U - W S^T
//   o_t       = scale * (e^{G_t} (q_t S^T) + sum_{s<=t} Aqk[t][s] v_new_s)
//   S         = S e^{G_63} + sum_t (v_new_t e^{G_63-G_t}) k_t^T
// with S stored [v][k] in FP32 and q, k L2-normalized in FP32.

#include "kernels/gdn/causal_conv1d.cuh"
#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"

#include <cooperative_groups.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace gdn {

// ---------------------------------------------------------------------------------------------
// Direct per-token form for the prefill tail and short prefills (any width, eager). q/k are the
// raw BF16 columns of the conv output and are L2-normalized in-kernel.

struct DirectParams {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    std::int64_t qk_ld;
    const __nv_bfloat16* v;
    std::int64_t v_ld;
    const float* g;
    const float* beta;
    const float* state_read;
    float* state_write;
    __nv_bfloat16* out;
    std::int32_t width;
};

__device__ __forceinline__ void load_normalized_lane(float (&key)[kQkPerLane],
                                                     const __nv_bfloat16* base,
                                                     std::uint32_t dqk_base, int lane) {
    const RawQkLane raw = load_raw_qk_lane(base, dqk_base);
    const float scale   = head_l2_scale(lane_sumsq(raw.value), lane);
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = raw.value[c] * scale; }
}

template <int TpSize = 1>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdn_direct_kernel(const __grid_constant__ DirectParams p) {
    using G                        = TpGeometry<TpSize>;
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = blockIdx.x;
    const std::uint32_t qk_head    = value_head / G::kGroup;
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
    const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const int owned_row            = (lane >> 3) & (kDvPerWarp - 1);

    __align__(16) float state[kDvPerWarp][kQkPerLane];
    if (p.state_read != nullptr) {
        load_state_tile(state, p.state_read + head_offset, dv_base, dqk_base);
    } else {
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { state[r][c] = 0.0f; }
        }
    }

    for (std::int32_t token = 0; token < p.width; ++token) {
        float key[kQkPerLane];
        load_normalized_lane(key, p.k + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        const std::int64_t gate = static_cast<std::int64_t>(token) * G::kVHeads + value_head;
        const float alpha       = expf(p.g[gate]);
        const float beta        = p.beta[gate];
        const float v_r = __bfloat162float(p.v[token * p.v_ld + value_head * kStateDim + dv_base +
                                               owned_row]);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float owned_delta = gdn_delta(beta, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        float query[kQkPerLane];
        load_normalized_lane(query, p.q + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * G::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
    store_state_tile(state, p.state_write + head_offset, dv_base, dqk_base);
}

struct PackedTailDesc {
    std::int32_t token_off   = 0;
    std::int32_t width       = 0;
    std::int32_t active_slot = 0;
    std::int32_t read_zero   = 0;
};

struct DirectPackedParams {
    const __nv_bfloat16* conv_out;
    const float* g;
    const float* beta;
    float* pool_recurrent;
    __nv_bfloat16* out;
    std::int32_t layer;
    std::int32_t num_seqs;
    PackedTailDesc seqs[kGdnMaxPackedSeqs];
};

template <int TpSize = 1>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdn_direct_packed_kernel(const __grid_constant__ DirectPackedParams p) {
    using G                        = TpGeometry<TpSize>;
    const std::int32_t ti          = static_cast<std::int32_t>(blockIdx.y);
    if (ti >= p.num_seqs) { return; }
    const PackedTailDesc desc      = p.seqs[ti];
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = blockIdx.x;
    const std::uint32_t qk_head    = value_head / G::kGroup;
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const int owned_row            = (lane >> 3) & (kDvPerWarp - 1);

    float* const state_ptr =
        p.pool_recurrent + state_layer_offset<TpSize>(desc.active_slot, p.layer) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    if (desc.read_zero == 0) {
        load_state_tile(state, state_ptr, dv_base, dqk_base);
    } else {
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { state[r][c] = 0.0f; }
        }
    }

    const std::int64_t tok0          = desc.token_off;
    const __nv_bfloat16* const q     = p.conv_out + tok0 * G::kConvC;
    const __nv_bfloat16* const k     = q + G::kKeyDim;
    const __nv_bfloat16* const v     = k + G::kKeyDim;
    const float* const g_seq         = p.g + tok0 * G::kVHeads;
    const float* const beta_seq      = p.beta + tok0 * G::kVHeads;
    __nv_bfloat16* const out_seq     = p.out + tok0 * G::kValueDim;

    for (std::int32_t token = 0; token < desc.width; ++token) {
        float key[kQkPerLane];
        load_normalized_lane(key, k + static_cast<std::int64_t>(token) * G::kConvC +
                                      qk_head * kStateDim,
                             dqk_base, lane);
        const std::int64_t gate = static_cast<std::int64_t>(token) * G::kVHeads + value_head;
        const float alpha       = expf(g_seq[gate]);
        const float beta        = beta_seq[gate];
        const float v_r =
            __bfloat162float(v[static_cast<std::int64_t>(token) * G::kConvC +
                               value_head * kStateDim + dv_base + owned_row]);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float owned_delta = gdn_delta(beta, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        float query[kQkPerLane];
        load_normalized_lane(query, q + static_cast<std::int64_t>(token) * G::kConvC +
                                        qk_head * kStateDim,
                             dqk_base, lane);
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            out_seq[static_cast<std::int64_t>(token) * G::kValueDim +
                    static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
    store_state_tile(state, state_ptr, dv_base, dqk_base);
}

} // namespace gdn

namespace {

using namespace gdn_dims;

constexpr int kBT           = 64;   // chunk tokens
constexpr int kD            = 128;  // head dim
constexpr int kPadD         = kD + 8;   // 136 bf16 = 272 B (16B aligned, conflict-free ldmatrix)
constexpr int kPadA         = kBT + 8;  // 72 bf16 = 144 B
constexpr int kVTile        = 32;       // value rows per scan CTA -> 32*4 = 128 CTAs (1 wave on 170 SMs)
constexpr int kPadV         = kVTile + 8;  // 40 bf16 = 80 B
constexpr int kThreads      = 256;
// 16 chunks = 1024 tokens -> ~28.3 MiB (TP=1) or ~14.1 MiB (TP=2), fitting inside L2 cache
// between prepare and scan (32 chunks on TP=2 spills GB10's 24 MiB L2 and measured slower).
constexpr int kStripeChunks  = 16;
constexpr int kStripeTokens  = kStripeChunks * kBT;
constexpr std::size_t kAlign = 256;

static_assert(kValueHeads % kQkHeads == 0);
static_assert(kD % kVTile == 0);
static_assert(kBT == 64 && kD == 128);

void require_op(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

void require(bool condition, const char* message) { require_op(condition, "gdn_prefill", message); }

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

__device__ __forceinline__ std::uint32_t pack_bf2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ float2 unpack_bf2(std::uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

// Contiguous per-(chunk, head) workspace layout for cache-friendly DMA inside each macro-stripe.
struct ChunkBuffers {
    __nv_bfloat16* qn;   // [C][kQkHeads][64][128]
    __nv_bfloat16* kn;   // [C][kQkHeads][64][128]
    __nv_bfloat16* U;    // [C][kValueHeads][64][128]
    __nv_bfloat16* W;    // [C][kValueHeads][64][128]
    __nv_bfloat16* aqk;  // [C][kValueHeads][64][64]
    float* eg;           // [C][kValueHeads][64]
    float* ekd;          // [C][kValueHeads][64]
    float* dlast;        // [C][kValueHeads]
};

struct PrefillLayout {
    gdn::LayoutRegion qn, kn, U, W, aqk, eg, ekd, dlast;
    std::size_t total = 0;
};

PrefillLayout plan_prefill_chunks(std::int32_t chunks, std::int32_t tp_size) {
    require(tp_size == 1 || tp_size == 2, "tp_size must be 1 or 2");
    PrefillLayout layout{};
    if (chunks <= 0) { return layout; }
    const std::size_t c   = static_cast<std::size_t>(chunks);
    const std::size_t qkh = static_cast<std::size_t>(qk_heads(tp_size));
    const std::size_t vh  = static_cast<std::size_t>(value_heads(tp_size));
    gdn::LayoutBuilder b;
    layout.qn    = b.add(c * qkh * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN qn");
    layout.kn    = b.add(c * qkh * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN kn");
    layout.U     = b.add(c * vh * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN U");
    layout.W     = b.add(c * vh * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN W");
    layout.aqk   = b.add(c * vh * kBT * kBT * sizeof(__nv_bfloat16), kAlign, "GDN Aqk");
    layout.eg    = b.add(c * vh * kBT * sizeof(float), kAlign, "GDN e^G");
    layout.ekd   = b.add(c * vh * kBT * sizeof(float), kAlign, "GDN key decay");
    layout.dlast = b.add(c * vh * sizeof(float), kAlign, "GDN chunk decay");
    layout.total = b.finish(kAlign, "GDN prefill workspace");
    return layout;
}

// 4-float-aligned packed strictly-lower-triangular offset for row r (0 <= j < r < 64):
// row k (k >= 1) occupies ((k + 3) & ~3) floats so every row starts on a 16-byte boundary
// for LDS.128 in forward substitution, and both kGroup=2 heads fit inside Qs (16896 <= 17408 B).
__host__ __device__ constexpr int l_tri_row_off(int r) {
    if (r <= 0) { return 0; }
    const int m   = r - 1;
    const int q   = m >> 2;
    const int rem = m & 3;
    return 4 * (q + 1) * (2 * q + rem);
}
constexpr int kLTriElems = l_tri_row_off(kBT);  // 2112 floats = 8448 B (256B aligned)

PrefillLayout plan_prefill(std::int32_t tokens, std::int32_t tp_size) {
    require(tp_size == 1 || tp_size == 2, "tp_size must be 1 or 2");
    const std::int32_t full = std::min(tokens / kChunk * kChunk, kStripeTokens);
    return plan_prefill_chunks(full / kChunk, tp_size);
}

struct PackedChunkMap {
    std::int32_t token_off[kStripeChunks];
    std::int32_t num_chunks = 0;
};

struct PackedScanSeqDesc {
    std::int32_t chunk_begin = 0;
    std::int32_t chunks      = 0;
    std::int32_t token_off   = 0;
    std::int32_t active_slot = 0;
    std::int32_t read_zero   = 0;
};

struct PackedScanBatch {
    PackedScanSeqDesc seqs[kStripeChunks];
    std::int32_t num_seqs = 0;
};

// Stage 1, one CTA per (chunk, Q/K head): fuses Q/K L2-norm, computes K K^T and Q K^T once via
// BF16 Tensor Core MMA (FP32 accumulate), materializes packed lower-triangular L[kGroup] and
// ws.aqk[kGroup] up front (killing kk/qk's 32 regs before WY), then solves WY (exact FP32 forward
// substitution) for all kGroup value heads sharing that Q/K head. L reuses Qs shared memory.
struct PrepareSmem {
    static constexpr int kGroup      = kValueHeads / kQkHeads;                 // 2
    static constexpr int kKsBytes    = kBT * kPadD * sizeof(__nv_bfloat16);    // 17408 B
    static constexpr int kQsBytes    = kBT * kPadD * sizeof(__nv_bfloat16);    // 17408 B
    static constexpr int kVecBytes   = kGroup * kBT * sizeof(float);           // 512 B
    static constexpr int kOffKs      = 0;
    static constexpr int kOffQs      = kOffKs + kKsBytes;                      // 17408
    static constexpr int kOffG       = kOffQs + kQsBytes;                      // 34816
    static constexpr int kOffBt      = kOffG + kVecBytes;                      // 35328
    static constexpr int kOffBtEg    = kOffBt + kVecBytes;                     // 35840
    static constexpr int kTotalBytes = kOffBtEg + kVecBytes;                   // 36352 B (2 CTAs/SM)
};
static_assert(kLTriElems == 2112);
static_assert(kLTriElems * PrepareSmem::kGroup * static_cast<int>(sizeof(float)) <=
              PrepareSmem::kQsBytes);
static_assert(PrepareSmem::kTotalBytes <= 48 * 1024);

template <int TpSize>
__global__ void __launch_bounds__(kThreads, 2)
    chunk_prepare_kernel(const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
                         const float* __restrict__ beta, ChunkBuffers ws) {
    using G = gdn::TpGeometry<TpSize>;
    static_assert(G::kGroup == PrepareSmem::kGroup);
    static_assert(G::kGroup * kBT <= kThreads);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const Ks   = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffKs);
    auto* const Qs   = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffQs);
    auto* const L    = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffQs);
    auto* const Gp   = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffG);
    auto* const Bt   = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBt);
    auto* const BtEg = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBtEg);

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int chunk       = static_cast<int>(blockIdx.x);
    const int qh          = static_cast<int>(blockIdx.y);
    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

    __nv_bfloat16* const kn_dst =
        ws.kn + (static_cast<std::int64_t>(chunk) * G::kQkHeads + qh) * (kBT * kD);
    __nv_bfloat16* const qn_dst =
        ws.qn + (static_cast<std::int64_t>(chunk) * G::kQkHeads + qh) * (kBT * kD);

    // Fused L2-normalization of k (rows 0..63) and q (rows 64..127) -> SMEM + contiguous ws.
    const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
    for (int row = warp; row < 2 * kBT; row += 8) {
        const bool is_q          = row >= kBT;
        const int r              = is_q ? row - kBT : row;
        const std::int64_t off   = (t0 + r) * G::kConvC + (is_q ? 0 : G::kKeyDim) + qh * kD;
        const gdn::RawQkLane raw = gdn::load_raw_qk_lane(conv_out + off, d);
        const float scale        = gdn::head_l2_scale(gdn::lane_sumsq(raw.value), lane);
        const uint2 packed       = make_uint2(pack_bf2(raw.value[0] * scale, raw.value[1] * scale),
                                              pack_bf2(raw.value[2] * scale, raw.value[3] * scale));
        store_vec((is_q ? Qs : Ks) + r * kPadD + d, packed);
        store_vec((is_q ? qn_dst : kn_dst) + r * kD + d, packed);
    }
    __syncthreads();

    // K K^T and Q K^T via BF16 m16n8k16 MMA (FP32 accumulate), followed immediately by
    // materializing L[0..kGroup-1] and ws.aqk[0..kGroup-1] so kk[4][4] & qk[4][4] (32 regs)
    // are dead before the 64-element FP32 WY forward substitution.
    {
        // 8 warps = 4 row-warps (16 rows each) x 2 col-warps (32 cols each = 4 n-tiles of 8).
        const int wt = warp >> 1;
        const int wc = warp & 1;
        const int mg = lane >> 2;
        const int mc = lane & 3;
        float kk[4][4] = {};
        float qk[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int a_row = wt * 16 + (lane & 15);
            const int a_col = ks * 16 + (lane >> 4) * 8;
            unsigned ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
            ldmatrix_x4(ak0, ak1, ak2, ak3, smem_addr(Ks + a_row * kPadD + a_col));
            ldmatrix_x4(aq0, aq1, aq2, aq3, smem_addr(Qs + a_row * kPadD + a_col));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int b_row = wc * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(Ks + b_row * kPadD + b_col));
                mma_bf16(kk[2 * np][0], kk[2 * np][1], kk[2 * np][2], kk[2 * np][3],
                         ak0, ak1, ak2, ak3, b0, b1);
                mma_bf16(kk[2 * np + 1][0], kk[2 * np + 1][1], kk[2 * np + 1][2], kk[2 * np + 1][3],
                         ak0, ak1, ak2, ak3, b2, b3);
                mma_bf16(qk[2 * np][0], qk[2 * np][1], qk[2 * np][2], qk[2 * np][3],
                         aq0, aq1, aq2, aq3, b0, b1);
                mma_bf16(qk[2 * np + 1][0], qk[2 * np + 1][1], qk[2 * np + 1][2], qk[2 * np + 1][3],
                         aq0, aq1, aq2, aq3, b2, b3);
            }
        }
        __syncthreads();  // Qs is now free and aliased by packed L[0..kGroup-1].

        // Load beta & g and run 2-warp inclusive prefix sum over Gp[gh][0..63] for all kGroup
        // heads in parallel (4 warps active, 2 barriers total).
        if (tid < G::kGroup * kBT) {
            const int gh_p = tid / kBT;
            const int t_p  = tid & (kBT - 1);
            const int h_p  = qh * G::kGroup + gh_p;
            Bt[gh_p * kBT + t_p] = beta[(t0 + t_p) * G::kVHeads + h_p];
            float gv = g[(t0 + t_p) * G::kVHeads + h_p];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off) { gv += prev; }
            }
            Gp[gh_p * kBT + t_p] = gv;
        }
        __syncthreads();
        if (tid < G::kGroup * kBT && (warp & 1) == 1) {
            const int gh_p = tid / kBT;
            const int t_p  = tid & (kBT - 1);
            Gp[gh_p * kBT + t_p] += Gp[gh_p * kBT + 31];
        }
        __syncthreads();
        if (tid < G::kGroup * kBT) {
            const int gh_p           = tid / kBT;
            const int t_p            = tid & (kBT - 1);
            const int h_p            = qh * G::kGroup + gh_p;
            const std::int64_t ch_p  = static_cast<std::int64_t>(chunk) * G::kVHeads + h_p;
            const float gv           = Gp[gh_p * kBT + t_p];
            const float glast        = Gp[gh_p * kBT + kBT - 1];
            const float eg           = expf(gv);
            BtEg[gh_p * kBT + t_p]   = Bt[gh_p * kBT + t_p] * eg;
            ws.eg[ch_p * kBT + t_p]  = eg;
            ws.ekd[ch_p * kBT + t_p] = expf(glast - gv);
            if (t_p == 0) { ws.dlast[ch_p] = expf(glast); }
        }

        // Materialize packed strictly-lower-triangular L[gh] (FP32) and ws.aqk[chunk][h] (BF16).
        const int r0     = wt * 16 + mg;
        const int r1     = r0 + 8;
        const int r0_off = l_tri_row_off(r0);
        const int r1_off = l_tri_row_off(r1);
#pragma unroll
        for (int gh = 0; gh < G::kGroup; ++gh) {
            const int h                  = qh * G::kGroup + gh;
            const std::int64_t ch        = static_cast<std::int64_t>(chunk) * G::kVHeads + h;
            const float* const Gp_h      = Gp + gh * kBT;
            const float* const Bt_h      = Bt + gh * kBT;
            float* const L_h             = L + gh * kLTriElems;
            __nv_bfloat16* const aqk_dst = ws.aqk + ch * (kBT * kBT);
            const float gr0 = Gp_h[r0], gr1 = Gp_h[r1];
            const float br0 = Bt_h[r0], br1 = Bt_h[r1];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j0    = wc * 32 + nt * 8 + 2 * mc;
                const int j1    = j0 + 1;
                const float gj0 = Gp_h[j0], gj1 = Gp_h[j1];
                const float d00 = r0 >= j0 ? __expf(gr0 - gj0) : 0.0f;
                const float d01 = r0 >= j1 ? __expf(gr0 - gj1) : 0.0f;
                const float d10 = r1 >= j0 ? __expf(gr1 - gj0) : 0.0f;
                const float d11 = r1 >= j1 ? __expf(gr1 - gj1) : 0.0f;
                if (r0 > j0) { L_h[r0_off + j0] = br0 * kk[nt][0] * d00; }
                if (r0 > j1) { L_h[r0_off + j1] = br0 * kk[nt][1] * d01; }
                if (r1 > j0) { L_h[r1_off + j0] = br1 * kk[nt][2] * d10; }
                if (r1 > j1) { L_h[r1_off + j1] = br1 * kk[nt][3] * d11; }
                store_vec(aqk_dst + r0 * kBT + j0,
                          pack_bf2(r0 >= j0 ? qk[nt][0] * d00 : 0.0f,
                                   r0 >= j1 ? qk[nt][1] * d01 : 0.0f));
                store_vec(aqk_dst + r1 * kBT + j0,
                          pack_bf2(r1 >= j0 ? qk[nt][2] * d10 : 0.0f,
                                   r1 >= j1 ? qk[nt][3] * d11 : 0.0f));
            }
        }
    }
    __syncthreads();  // L[0..kGroup-1] and BtEg[0..kGroup-1] visible; kk & qk are dead.

    // Exact FP32 forward substitution: columns 0..127 solve U, 128..255 solve W.
    // All SMEM tables are read-only now, so no inter-head barrier is needed.
    const bool is_u               = tid < kD;
    const int col                 = tid & (kD - 1);
    const int h0                  = qh * G::kGroup;
    const std::int64_t ch0        = static_cast<std::int64_t>(chunk) * G::kVHeads + h0;
    const __nv_bfloat16* const Ks_col = Ks + col;
    const __nv_bfloat16* vcol =
        conv_out + t0 * G::kConvC + 2 * G::kKeyDim + static_cast<std::int64_t>(h0) * kD + col;
    __nv_bfloat16* dst = (is_u ? ws.U : ws.W) + ch0 * (kBT * kD) + col;

#pragma unroll 1
    for (int gh = 0; gh < G::kGroup; ++gh) {
        const float* const Bt_h   = Bt + gh * kBT;
        const float* const BtEg_h = BtEg + gh * kBT;
        const float* const L_h    = L + gh * kLTriElems;

        float x[kBT];
        if (is_u) {
#pragma unroll
            for (int i = 0; i < kBT; i += 4) {
                const float4 bt = load_vec<float4>(Bt_h + i);
                x[i + 0] = bt.x * __bfloat162float(vcol[static_cast<std::int64_t>(i + 0) * G::kConvC]);
                x[i + 1] = bt.y * __bfloat162float(vcol[static_cast<std::int64_t>(i + 1) * G::kConvC]);
                x[i + 2] = bt.z * __bfloat162float(vcol[static_cast<std::int64_t>(i + 2) * G::kConvC]);
                x[i + 3] = bt.w * __bfloat162float(vcol[static_cast<std::int64_t>(i + 3) * G::kConvC]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kBT; i += 4) {
                const float4 bteg = load_vec<float4>(BtEg_h + i);
                x[i + 0] = bteg.x * __bfloat162float(Ks_col[(i + 0) * kPadD]);
                x[i + 1] = bteg.y * __bfloat162float(Ks_col[(i + 1) * kPadD]);
                x[i + 2] = bteg.z * __bfloat162float(Ks_col[(i + 2) * kPadD]);
                x[i + 3] = bteg.w * __bfloat162float(Ks_col[(i + 3) * kPadD]);
            }
        }

#pragma unroll
        for (int i = 1; i < kBT; ++i) {
            float acc                = x[i];
            const float* const L_row = L_h + l_tri_row_off(i);
#pragma unroll
            for (int j = 0; j < (i & ~3); j += 4) {
                const float4 lv = load_vec<float4>(L_row + j);
                acc = fmaf(-lv.x, x[j + 0], acc);
                acc = fmaf(-lv.y, x[j + 1], acc);
                acc = fmaf(-lv.z, x[j + 2], acc);
                acc = fmaf(-lv.w, x[j + 3], acc);
            }
#pragma unroll
            for (int j = (i & ~3); j < i; ++j) {
                acc = fmaf(-L_row[j], x[j], acc);
            }
            x[i] = acc;
        }

#pragma unroll
        for (int i = 0; i < kBT; ++i) { dst[i * kD] = __float2bfloat16_rn(x[i]); }

        vcol += kD;
        dst += kBT * kD;
    }
}

template <int TpSize>
__global__ void __launch_bounds__(kThreads, 2)
    chunk_prepare_packed_kernel(const __nv_bfloat16* __restrict__ conv_out,
                                const float* __restrict__ g, const float* __restrict__ beta,
                                ChunkBuffers ws, PackedChunkMap cmap) {
    using G = gdn::TpGeometry<TpSize>;
    static_assert(G::kGroup == PrepareSmem::kGroup);
    static_assert(G::kGroup * kBT <= kThreads);
    const int chunk = static_cast<int>(blockIdx.x);
    if (chunk >= cmap.num_chunks) { return; }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const Ks   = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffKs);
    auto* const Qs   = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffQs);
    auto* const L    = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffQs);
    auto* const Gp   = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffG);
    auto* const Bt   = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBt);
    auto* const BtEg = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBtEg);

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int qh          = static_cast<int>(blockIdx.y);
    const std::int64_t t0 = static_cast<std::int64_t>(cmap.token_off[chunk]);

    __nv_bfloat16* const kn_dst =
        ws.kn + (static_cast<std::int64_t>(chunk) * G::kQkHeads + qh) * (kBT * kD);
    __nv_bfloat16* const qn_dst =
        ws.qn + (static_cast<std::int64_t>(chunk) * G::kQkHeads + qh) * (kBT * kD);

    const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
    for (int row = warp; row < 2 * kBT; row += 8) {
        const bool is_q          = row >= kBT;
        const int r              = is_q ? row - kBT : row;
        const std::int64_t off   = (t0 + r) * G::kConvC + (is_q ? 0 : G::kKeyDim) + qh * kD;
        const gdn::RawQkLane raw = gdn::load_raw_qk_lane(conv_out + off, d);
        const float scale        = gdn::head_l2_scale(gdn::lane_sumsq(raw.value), lane);
        const uint2 packed       = make_uint2(pack_bf2(raw.value[0] * scale, raw.value[1] * scale),
                                              pack_bf2(raw.value[2] * scale, raw.value[3] * scale));
        store_vec((is_q ? Qs : Ks) + r * kPadD + d, packed);
        store_vec((is_q ? qn_dst : kn_dst) + r * kD + d, packed);
    }
    __syncthreads();

    {
        const int wt = warp >> 1;
        const int wc = warp & 1;
        const int mg = lane >> 2;
        const int mc = lane & 3;
        float kk[4][4] = {};
        float qk[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int a_row = wt * 16 + (lane & 15);
            const int a_col = ks * 16 + (lane >> 4) * 8;
            unsigned ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
            ldmatrix_x4(ak0, ak1, ak2, ak3, smem_addr(Ks + a_row * kPadD + a_col));
            ldmatrix_x4(aq0, aq1, aq2, aq3, smem_addr(Qs + a_row * kPadD + a_col));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int b_row = wc * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(Ks + b_row * kPadD + b_col));
                mma_bf16(kk[2 * np][0], kk[2 * np][1], kk[2 * np][2], kk[2 * np][3],
                         ak0, ak1, ak2, ak3, b0, b1);
                mma_bf16(kk[2 * np + 1][0], kk[2 * np + 1][1], kk[2 * np + 1][2], kk[2 * np + 1][3],
                         ak0, ak1, ak2, ak3, b2, b3);
                mma_bf16(qk[2 * np][0], qk[2 * np][1], qk[2 * np][2], qk[2 * np][3],
                         aq0, aq1, aq2, aq3, b0, b1);
                mma_bf16(qk[2 * np + 1][0], qk[2 * np + 1][1], qk[2 * np + 1][2], qk[2 * np + 1][3],
                         aq0, aq1, aq2, aq3, b2, b3);
            }
        }
        __syncthreads();  // Qs is now free and aliased by packed L[0..kGroup-1].

        if (tid < G::kGroup * kBT) {
            const int gh_p = tid / kBT;
            const int t_p  = tid & (kBT - 1);
            const int h_p  = qh * G::kGroup + gh_p;
            Bt[gh_p * kBT + t_p] = beta[(t0 + t_p) * G::kVHeads + h_p];
            float gv = g[(t0 + t_p) * G::kVHeads + h_p];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off) { gv += prev; }
            }
            Gp[gh_p * kBT + t_p] = gv;
        }
        __syncthreads();
        if (tid < G::kGroup * kBT && (warp & 1) == 1) {
            const int gh_p = tid / kBT;
            const int t_p  = tid & (kBT - 1);
            Gp[gh_p * kBT + t_p] += Gp[gh_p * kBT + 31];
        }
        __syncthreads();
        if (tid < G::kGroup * kBT) {
            const int gh_p           = tid / kBT;
            const int t_p            = tid & (kBT - 1);
            const int h_p            = qh * G::kGroup + gh_p;
            const std::int64_t ch_p  = static_cast<std::int64_t>(chunk) * G::kVHeads + h_p;
            const float gv           = Gp[gh_p * kBT + t_p];
            const float glast        = Gp[gh_p * kBT + kBT - 1];
            const float eg           = expf(gv);
            BtEg[gh_p * kBT + t_p]   = Bt[gh_p * kBT + t_p] * eg;
            ws.eg[ch_p * kBT + t_p]  = eg;
            ws.ekd[ch_p * kBT + t_p] = expf(glast - gv);
            if (t_p == 0) { ws.dlast[ch_p] = expf(glast); }
        }

        const int r0     = wt * 16 + mg;
        const int r1     = r0 + 8;
        const int r0_off = l_tri_row_off(r0);
        const int r1_off = l_tri_row_off(r1);
#pragma unroll
        for (int gh = 0; gh < G::kGroup; ++gh) {
            const int h                  = qh * G::kGroup + gh;
            const std::int64_t ch        = static_cast<std::int64_t>(chunk) * G::kVHeads + h;
            const float* const Gp_h      = Gp + gh * kBT;
            const float* const Bt_h      = Bt + gh * kBT;
            float* const L_h             = L + gh * kLTriElems;
            __nv_bfloat16* const aqk_dst = ws.aqk + ch * (kBT * kBT);
            const float gr0 = Gp_h[r0], gr1 = Gp_h[r1];
            const float br0 = Bt_h[r0], br1 = Bt_h[r1];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j0    = wc * 32 + nt * 8 + 2 * mc;
                const int j1    = j0 + 1;
                const float gj0 = Gp_h[j0], gj1 = Gp_h[j1];
                const float d00 = r0 >= j0 ? __expf(gr0 - gj0) : 0.0f;
                const float d01 = r0 >= j1 ? __expf(gr0 - gj1) : 0.0f;
                const float d10 = r1 >= j0 ? __expf(gr1 - gj0) : 0.0f;
                const float d11 = r1 >= j1 ? __expf(gr1 - gj1) : 0.0f;
                if (r0 > j0) { L_h[r0_off + j0] = br0 * kk[nt][0] * d00; }
                if (r0 > j1) { L_h[r0_off + j1] = br0 * kk[nt][1] * d01; }
                if (r1 > j0) { L_h[r1_off + j0] = br1 * kk[nt][2] * d10; }
                if (r1 > j1) { L_h[r1_off + j1] = br1 * kk[nt][3] * d11; }
                store_vec(aqk_dst + r0 * kBT + j0,
                          pack_bf2(r0 >= j0 ? qk[nt][0] * d00 : 0.0f,
                                   r0 >= j1 ? qk[nt][1] * d01 : 0.0f));
                store_vec(aqk_dst + r1 * kBT + j0,
                          pack_bf2(r1 >= j0 ? qk[nt][2] * d10 : 0.0f,
                                   r1 >= j1 ? qk[nt][3] * d11 : 0.0f));
            }
        }
    }
    __syncthreads();  // L[0..kGroup-1] and BtEg[0..kGroup-1] visible; kk & qk are dead.

    const bool is_u                   = tid < kD;
    const int col                     = tid & (kD - 1);
    const int h0                      = qh * G::kGroup;
    const std::int64_t ch0            = static_cast<std::int64_t>(chunk) * G::kVHeads + h0;
    const __nv_bfloat16* const Ks_col = Ks + col;
    const __nv_bfloat16* vcol =
        conv_out + t0 * G::kConvC + 2 * G::kKeyDim + static_cast<std::int64_t>(h0) * kD + col;
    __nv_bfloat16* dst = (is_u ? ws.U : ws.W) + ch0 * (kBT * kD) + col;

#pragma unroll 1
    for (int gh = 0; gh < G::kGroup; ++gh) {
        const float* const Bt_h   = Bt + gh * kBT;
        const float* const BtEg_h = BtEg + gh * kBT;
        const float* const L_h    = L + gh * kLTriElems;

        float x[kBT];
        if (is_u) {
#pragma unroll
            for (int i = 0; i < kBT; i += 4) {
                const float4 bt = load_vec<float4>(Bt_h + i);
                x[i + 0] = bt.x * __bfloat162float(vcol[static_cast<std::int64_t>(i + 0) * G::kConvC]);
                x[i + 1] = bt.y * __bfloat162float(vcol[static_cast<std::int64_t>(i + 1) * G::kConvC]);
                x[i + 2] = bt.z * __bfloat162float(vcol[static_cast<std::int64_t>(i + 2) * G::kConvC]);
                x[i + 3] = bt.w * __bfloat162float(vcol[static_cast<std::int64_t>(i + 3) * G::kConvC]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kBT; i += 4) {
                const float4 bteg = load_vec<float4>(BtEg_h + i);
                x[i + 0] = bteg.x * __bfloat162float(Ks_col[(i + 0) * kPadD]);
                x[i + 1] = bteg.y * __bfloat162float(Ks_col[(i + 1) * kPadD]);
                x[i + 2] = bteg.z * __bfloat162float(Ks_col[(i + 2) * kPadD]);
                x[i + 3] = bteg.w * __bfloat162float(Ks_col[(i + 3) * kPadD]);
            }
        }

#pragma unroll
        for (int i = 1; i < kBT; ++i) {
            float acc                = x[i];
            const float* const L_row = L_h + l_tri_row_off(i);
#pragma unroll
            for (int j = 0; j < (i & ~3); j += 4) {
                const float4 lv = load_vec<float4>(L_row + j);
                acc = fmaf(-lv.x, x[j + 0], acc);
                acc = fmaf(-lv.y, x[j + 1], acc);
                acc = fmaf(-lv.z, x[j + 2], acc);
                acc = fmaf(-lv.w, x[j + 3], acc);
            }
#pragma unroll
            for (int j = (i & ~3); j < i; ++j) {
                acc = fmaf(-L_row[j], x[j], acc);
            }
            x[i] = acc;
        }

#pragma unroll
        for (int i = 0; i < kBT; ++i) { dst[i * kD] = __float2bfloat16_rn(x[i]); }

        vcol += kD;
        dst += kBT * kD;
    }
}

// Stage 2, one CTA per (value head, 32-row value tile) = 64 CTAs at TP=2 (1 wave on 48 SMs at
// 2 CTAs/SM) or 128 CTAs at TP=1, sequential over chunks inside a stripe. Recurrent state
// S[32][128] lives in FP32 registers (16 regs/thread) across the whole stripe; W, Q, K share
// single-buffered buf0 (dropping SMEM from 63488 B to 46080 B <= 48 KiB for 2 CTAs/SM) while
// Aqk and K copies overlap with Phases (a) and (b2).
struct ScanSmem {
    static constexpr int kSBytes     = kVTile * kPadD * sizeof(__nv_bfloat16);  // 8704 B
    static constexpr int kBufBytes   = kBT * kPadD * sizeof(__nv_bfloat16);     // 17408 B
    static constexpr int kABytes     = kBT * kPadA * sizeof(__nv_bfloat16);     // 9216 B
    static constexpr int kVnBytes    = kBT * kPadV * sizeof(__nv_bfloat16);     // 5120 B
    static constexpr int kOffS       = 0;
    static constexpr int kOffBuf0    = kOffS + kSBytes;
    static constexpr int kOffA       = kOffBuf0 + kBufBytes;
    static constexpr int kOffVn      = kOffA + kABytes;
    static constexpr int kOffVnDec   = kOffVn + kVnBytes;
    static constexpr int kOffEg      = kOffVnDec + kVnBytes;
    static constexpr int kOffEkd     = kOffEg + kBT * sizeof(float);
    static constexpr int kTotalBytes = kOffEkd + kBT * sizeof(float);           // 46080 B (2 CTAs/SM)
};
static_assert(ScanSmem::kTotalBytes == 46080);
static_assert(ScanSmem::kTotalBytes <= 48 * 1024);

__device__ __forceinline__ void cp_tile_64x128(__nv_bfloat16* dst,
                                               const __nv_bfloat16* __restrict__ src, int tid) {
    // 64 * 16 = 1024 chunks of 16 bytes (8 bf16) -> 4 chunks per thread.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * kThreads;
        const int r   = idx >> 4;
        const int c8  = (idx & 15) << 3;
        cp_async<16, Cache::ca>(dst + r * kPadD + c8, src + r * kD + c8);
    }
}

__device__ __forceinline__ void cp_tile_64x64(__nv_bfloat16* dst,
                                              const __nv_bfloat16* __restrict__ src, int tid) {
    // 64 * 8 = 512 chunks of 16 bytes (8 bf16) -> 2 chunks per thread.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * kThreads;
        const int r   = idx >> 3;
        const int c8  = (idx & 7) << 3;
        cp_async<16, Cache::ca>(dst + r * kPadA + c8, src + r * kBT + c8);
    }
}

template <int TpSize>
__global__ void __launch_bounds__(kThreads, 2)
    chunk_scan_kernel(const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                      ChunkBuffers ws, int chunks) {
    using G = gdn::TpGeometry<TpSize>;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const S_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffS);
    auto* const buf0   = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf0);
    auto* const A_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffA);
    auto* const Vn     = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVn);
    auto* const Vn_dec = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVnDec);
    auto* const eg     = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEg);
    auto* const ekd    = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEkd);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    const int h    = static_cast<int>(blockIdx.x);
    const int qh   = h / G::kGroup;
    const int v0   = static_cast<int>(blockIdx.y) * kVTile;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    // Warp mapping for S[32][128] (Phase c): 2 V-warps (16 rows) x 4 K-warps (32 cols = 4 n-tiles).
    const int wv = warp >> 2;
    const int wk = warp & 3;
    // Warp mapping for Phases a/b: 4 T-warps (16 tokens) x 2 V-warps (16 V-rows = 2 n-tiles).
    const int wt  = warp >> 1;
    const int wvp = warp & 1;

    float s_reg[4][4];
    if (state_in != nullptr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0     = wv * 16 + mg;
            const int sr1     = sr0 + 8;
            const int sc      = wk * 32 + nt * 8 + 2 * mc;
            const float2 v_lo = load_vec<float2>(state_in + state_base + sr0 * kD + sc);
            const float2 v_hi = load_vec<float2>(state_in + state_base + sr1 * kD + sc);
            s_reg[nt][0]      = v_lo.x;
            s_reg[nt][1]      = v_lo.y;
            s_reg[nt][2]      = v_hi.x;
            s_reg[nt][3]      = v_hi.y;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = 0.0f;
            s_reg[nt][1] = 0.0f;
            s_reg[nt][2] = 0.0f;
            s_reg[nt][3] = 0.0f;
        }
    }

    // Kick off chunk 0 W load into buf0 (1 in-flight cp.async group on loop entry).
    cp_tile_64x128(buf0, ws.W + static_cast<std::int64_t>(h) * (kBT * kD), tid);
    cp_commit();

    const int tr0 = wt * 16 + mg;
    const int tr1 = tr0 + 8;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t ch  = static_cast<std::int64_t>(chunk) * G::kVHeads + h;
        const std::int64_t cqh = static_cast<std::int64_t>(chunk) * G::kQkHeads + qh;
        const std::int64_t t0  = static_cast<std::int64_t>(chunk) * kBT;

        // Overlap S FP32->BF16 packing, eg/ekd loads, and Aqk prefetch with W[chunk] copy.
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0 = wv * 16 + mg;
            const int sr1 = sr0 + 8;
            const int sc  = wk * 32 + nt * 8 + 2 * mc;
            store_vec(S_bf16 + sr0 * kPadD + sc, pack_bf2(s_reg[nt][0], s_reg[nt][1]));
            store_vec(S_bf16 + sr1 * kPadD + sc, pack_bf2(s_reg[nt][2], s_reg[nt][3]));
        }
        if (tid < kBT) {
            eg[tid]  = ws.eg[ch * kBT + tid];
            ekd[tid] = ws.ekd[ch * kBT + tid];
        }

        // Prefetch Aqk[chunk] -> A_bf16 (queue: [W, Aqk]) while running Phase (a).
        cp_tile_64x64(A_bf16, ws.aqk + ch * (kBT * kBT), tid);
        cp_commit();

        cp_wait<1>();
        __syncthreads();  // W[chunk] ready in buf0; S_bf16, eg, ekd visible (Aqk still in flight).

        // (a) v_new = U - W S^T. Also write ekd-scaled Vn_dec so K streams unscaled in Phase (c).
        {
            float acc[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(buf0 + (wt * 16 + (lane & 15)) * kPadD + ks * 16 + (lane >> 4) * 8));
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(S_bf16 + (wvp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kPadD +
                                      ks * 16 + ((lane >> 3) & 1) * 8));
                mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
            }
            const __nv_bfloat16* const u_base = ws.U + ch * (kBT * kD) + v0;
            const float kd0 = ekd[tr0];
            const float kd1 = ekd[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc    = wvp * 16 + nt * 8 + 2 * mc;
                const float2 u0 = unpack_bf2(load_vec<std::uint32_t>(u_base + tr0 * kD + vc));
                const float2 u1 = unpack_bf2(load_vec<std::uint32_t>(u_base + tr1 * kD + vc));
                const float vn00 = u0.x - acc[nt][0];
                const float vn01 = u0.y - acc[nt][1];
                const float vn10 = u1.x - acc[nt][2];
                const float vn11 = u1.y - acc[nt][3];
                store_vec(Vn + tr0 * kPadV + vc, pack_bf2(vn00, vn01));
                store_vec(Vn + tr1 * kPadV + vc, pack_bf2(vn10, vn11));
                store_vec(Vn_dec + tr0 * kPadV + vc, pack_bf2(vn00 * kd0, vn01 * kd0));
                store_vec(Vn_dec + tr1 * kPadV + vc, pack_bf2(vn10 * kd1, vn11 * kd1));
            }
        }
        __syncthreads();  // Done reading buf0 (W); Vn/Vn_dec visible.

        // Load Q[chunk] -> buf0 (queue: [Aqk, Q]) and wait for both Aqk and Q.
        cp_tile_64x128(buf0, ws.qn + cqh * (kBT * kD), tid);
        cp_commit();

        cp_wait<0>();
        __syncthreads();  // Q[chunk] ready in buf0; Aqk[chunk] ready in A_bf16 (queue empty).

        // (b) o_t = scale * (e^{G_t} * (q_t S^T) + sum_{s<=t} Aqk[t][s] v_new_s).
        {
            // (b1) q_t S^T (reads buf0 = Q and S_bf16).
            float o[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(buf0 + (wt * 16 + (lane & 15)) * kPadD + ks * 16 + (lane >> 4) * 8));
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(S_bf16 + (wvp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kPadD +
                                      ks * 16 + ((lane >> 3) & 1) * 8));
                mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
            }
            __syncthreads();  // Done reading buf0 (Q).

            // Immediately overlap K[chunk] -> buf0 (queue: [K]) with eg scale, Phase (b2),
            // output store, and S decay.
            cp_tile_64x128(buf0, ws.kn + cqh * (kBT * kD), tid);
            cp_commit();

            const float eg0 = eg[tr0];
            const float eg1 = eg[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o[nt][0] *= eg0;
                o[nt][1] *= eg0;
                o[nt][2] *= eg1;
                o[nt][3] *= eg1;
            }
            // (b2) Causal skip: Aqk is lower-triangular so token warp wt only reads blocks 0..wt.
            for (int ks = 0; ks <= wt; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(A_bf16 + (wt * 16 + (lane & 15)) * kPadA + ks * 16 + (lane >> 4) * 8));
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(Vn + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadV +
                                        wvp * 16 + (lane >> 4) * 8));
                mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
            }
            const std::int64_t h_col = static_cast<std::int64_t>(h) * kD + v0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc = wvp * 16 + nt * 8 + 2 * mc;
                store_vec(out + (t0 + tr0) * G::kValueDim + h_col + vc,
                          pack_bf2(o[nt][0] * gdn::kOutputScale, o[nt][1] * gdn::kOutputScale));
                store_vec(out + (t0 + tr1) * G::kValueDim + h_col + vc,
                          pack_bf2(o[nt][2] * gdn::kOutputScale, o[nt][3] * gdn::kOutputScale));
            }
        }

        const float dl = ws.dlast[ch];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] *= dl;
            s_reg[nt][1] *= dl;
            s_reg[nt][2] *= dl;
            s_reg[nt][3] *= dl;
        }

        cp_wait<0>();
        __syncthreads();  // K[chunk] ready in buf0 (queue empty).

        // (c) S = S e^{G_63} + Vn_dec^T K in FP32 registers.
#pragma unroll
        for (int ks = 0; ks < kBT / 16; ++ks) {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4_t(a0, a1, a2, a3,
                          smem_addr(Vn_dec + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * kPadV +
                                    wv * 16 + ((lane >> 3) & 1) * 8));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(buf0 + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadD +
                                        wk * 32 + np * 16 + (lane >> 4) * 8));
                mma_bf16(s_reg[2 * np][0], s_reg[2 * np][1], s_reg[2 * np][2], s_reg[2 * np][3],
                         a0, a1, a2, a3, b0, b1);
                mma_bf16(s_reg[2 * np + 1][0], s_reg[2 * np + 1][1], s_reg[2 * np + 1][2],
                         s_reg[2 * np + 1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();  // Done reading buf0 (K) and Vn_dec.
        if (chunk + 1 < chunks) {
            const std::int64_t next_ch = static_cast<std::int64_t>(chunk + 1) * G::kVHeads + h;
            cp_tile_64x128(buf0, ws.W + next_ch * (kBT * kD), tid);
            cp_commit();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int sr0 = wv * 16 + mg;
        const int sr1 = sr0 + 8;
        const int sc  = wk * 32 + nt * 8 + 2 * mc;
        store_vec(state_out + state_base + sr0 * kD + sc, make_float2(s_reg[nt][0], s_reg[nt][1]));
        store_vec(state_out + state_base + sr1 * kD + sc, make_float2(s_reg[nt][2], s_reg[nt][3]));
    }
}

template <int TpSize>
__global__ void __launch_bounds__(kThreads, 2)
    chunk_scan_packed_kernel(float* pool_recurrent, std::int32_t layer,
                             __nv_bfloat16* __restrict__ out, ChunkBuffers ws,
                             PackedScanBatch batch) {
    using G = gdn::TpGeometry<TpSize>;
    const int bi = static_cast<int>(blockIdx.z);
    if (bi >= batch.num_seqs) { return; }
    const PackedScanSeqDesc desc = batch.seqs[bi];

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const S_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffS);
    auto* const buf0   = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf0);
    auto* const A_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffA);
    auto* const Vn     = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVn);
    auto* const Vn_dec = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVnDec);
    auto* const eg     = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEg);
    auto* const ekd    = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEkd);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    const int h    = static_cast<int>(blockIdx.x);
    const int qh   = h / G::kGroup;
    const int v0   = static_cast<int>(blockIdx.y) * kVTile;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    float* const state_out =
        pool_recurrent + gdn::state_layer_offset<TpSize>(desc.active_slot, layer);
    const float* const state_in    = desc.read_zero != 0 ? nullptr : state_out;
    __nv_bfloat16* const seq_out   = out + static_cast<std::int64_t>(desc.token_off) * G::kValueDim;

    const int wv  = warp >> 2;
    const int wk  = warp & 3;
    const int wt  = warp >> 1;
    const int wvp = warp & 1;

    float s_reg[4][4];
    if (state_in != nullptr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0     = wv * 16 + mg;
            const int sr1     = sr0 + 8;
            const int sc      = wk * 32 + nt * 8 + 2 * mc;
            const float2 v_lo = load_vec<float2>(state_in + state_base + sr0 * kD + sc);
            const float2 v_hi = load_vec<float2>(state_in + state_base + sr1 * kD + sc);
            s_reg[nt][0]      = v_lo.x;
            s_reg[nt][1]      = v_lo.y;
            s_reg[nt][2]      = v_hi.x;
            s_reg[nt][3]      = v_hi.y;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = 0.0f;
            s_reg[nt][1] = 0.0f;
            s_reg[nt][2] = 0.0f;
            s_reg[nt][3] = 0.0f;
        }
    }

    const std::int64_t first_ch = static_cast<std::int64_t>(desc.chunk_begin) * G::kVHeads + h;
    cp_tile_64x128(buf0, ws.W + first_ch * (kBT * kD), tid);
    cp_commit();

    const int tr0 = wt * 16 + mg;
    const int tr1 = tr0 + 8;

    for (int lc = 0; lc < desc.chunks; ++lc) {
        const int ws_chunk     = desc.chunk_begin + lc;
        const std::int64_t ch  = static_cast<std::int64_t>(ws_chunk) * G::kVHeads + h;
        const std::int64_t cqh = static_cast<std::int64_t>(ws_chunk) * G::kQkHeads + qh;
        const std::int64_t t0  = static_cast<std::int64_t>(lc) * kBT;

        // Overlap S FP32->BF16 packing, eg/ekd loads, and Aqk prefetch with W[ws_chunk] copy.
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0 = wv * 16 + mg;
            const int sr1 = sr0 + 8;
            const int sc  = wk * 32 + nt * 8 + 2 * mc;
            store_vec(S_bf16 + sr0 * kPadD + sc, pack_bf2(s_reg[nt][0], s_reg[nt][1]));
            store_vec(S_bf16 + sr1 * kPadD + sc, pack_bf2(s_reg[nt][2], s_reg[nt][3]));
        }
        if (tid < kBT) {
            eg[tid]  = ws.eg[ch * kBT + tid];
            ekd[tid] = ws.ekd[ch * kBT + tid];
        }

        cp_tile_64x64(A_bf16, ws.aqk + ch * (kBT * kBT), tid);
        cp_commit();

        cp_wait<1>();
        __syncthreads();  // W[ws_chunk] ready in buf0; S_bf16, eg, ekd visible (Aqk in flight).

        // (a) v_new = U - W S^T.
        {
            float acc[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(buf0 + (wt * 16 + (lane & 15)) * kPadD + ks * 16 +
                                      (lane >> 4) * 8));
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(S_bf16 + (wvp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kPadD +
                                      ks * 16 + ((lane >> 3) & 1) * 8));
                mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
            }
            const __nv_bfloat16* const u_base = ws.U + ch * (kBT * kD) + v0;
            const float kd0                   = ekd[tr0];
            const float kd1                   = ekd[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc     = wvp * 16 + nt * 8 + 2 * mc;
                const float2 u0  = unpack_bf2(load_vec<std::uint32_t>(u_base + tr0 * kD + vc));
                const float2 u1  = unpack_bf2(load_vec<std::uint32_t>(u_base + tr1 * kD + vc));
                const float vn00 = u0.x - acc[nt][0];
                const float vn01 = u0.y - acc[nt][1];
                const float vn10 = u1.x - acc[nt][2];
                const float vn11 = u1.y - acc[nt][3];
                store_vec(Vn + tr0 * kPadV + vc, pack_bf2(vn00, vn01));
                store_vec(Vn + tr1 * kPadV + vc, pack_bf2(vn10, vn11));
                store_vec(Vn_dec + tr0 * kPadV + vc, pack_bf2(vn00 * kd0, vn01 * kd0));
                store_vec(Vn_dec + tr1 * kPadV + vc, pack_bf2(vn10 * kd1, vn11 * kd1));
            }
        }
        __syncthreads();  // Done reading buf0 (W); Vn/Vn_dec visible.

        // Load Q[ws_chunk] -> buf0 (queue: [Aqk, Q]) and wait for both Aqk and Q.
        cp_tile_64x128(buf0, ws.qn + cqh * (kBT * kD), tid);
        cp_commit();

        cp_wait<0>();
        __syncthreads();  // Q ready in buf0; Aqk ready in A_bf16 (queue empty).

        // (b) o_t = scale * (e^{G_t} * (q_t S^T) + sum_{s<=t} Aqk[t][s] v_new_s).
        {
            float o[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(buf0 + (wt * 16 + (lane & 15)) * kPadD + ks * 16 +
                                      (lane >> 4) * 8));
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(S_bf16 + (wvp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kPadD +
                                      ks * 16 + ((lane >> 3) & 1) * 8));
                mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
            }
            __syncthreads();  // Done reading buf0 (Q).

            // Immediately overlap K[ws_chunk] -> buf0 (queue: [K]) with eg scale, Phase (b2),
            // output store, and S decay.
            cp_tile_64x128(buf0, ws.kn + cqh * (kBT * kD), tid);
            cp_commit();

            const float eg0 = eg[tr0];
            const float eg1 = eg[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o[nt][0] *= eg0;
                o[nt][1] *= eg0;
                o[nt][2] *= eg1;
                o[nt][3] *= eg1;
            }
            for (int ks = 0; ks <= wt; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(A_bf16 + (wt * 16 + (lane & 15)) * kPadA + ks * 16 +
                                      (lane >> 4) * 8));
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(Vn + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadV +
                                        wvp * 16 + (lane >> 4) * 8));
                mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
            }
            const std::int64_t h_col = static_cast<std::int64_t>(h) * kD + v0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc = wvp * 16 + nt * 8 + 2 * mc;
                store_vec(seq_out + (t0 + tr0) * G::kValueDim + h_col + vc,
                          pack_bf2(o[nt][0] * gdn::kOutputScale, o[nt][1] * gdn::kOutputScale));
                store_vec(seq_out + (t0 + tr1) * G::kValueDim + h_col + vc,
                          pack_bf2(o[nt][2] * gdn::kOutputScale, o[nt][3] * gdn::kOutputScale));
            }
        }

        const float dl = ws.dlast[ch];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] *= dl;
            s_reg[nt][1] *= dl;
            s_reg[nt][2] *= dl;
            s_reg[nt][3] *= dl;
        }

        cp_wait<0>();
        __syncthreads();  // K ready in buf0 (queue empty).

        // (c) S = S e^{G_63} + Vn_dec^T K in FP32 registers.
#pragma unroll
        for (int ks = 0; ks < kBT / 16; ++ks) {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4_t(a0, a1, a2, a3,
                          smem_addr(Vn_dec + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * kPadV +
                                    wv * 16 + ((lane >> 3) & 1) * 8));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(buf0 + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadD +
                                        wk * 32 + np * 16 + (lane >> 4) * 8));
                mma_bf16(s_reg[2 * np][0], s_reg[2 * np][1], s_reg[2 * np][2], s_reg[2 * np][3],
                         a0, a1, a2, a3, b0, b1);
                mma_bf16(s_reg[2 * np + 1][0], s_reg[2 * np + 1][1], s_reg[2 * np + 1][2],
                         s_reg[2 * np + 1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();  // Done reading buf0 (K) and Vn_dec.
        if (lc + 1 < desc.chunks) {
            const std::int64_t next_ch = static_cast<std::int64_t>(ws_chunk + 1) * G::kVHeads + h;
            cp_tile_64x128(buf0, ws.W + next_ch * (kBT * kD), tid);
            cp_commit();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int sr0 = wv * 16 + mg;
        const int sr1 = sr0 + 8;
        const int sc  = wk * 32 + nt * 8 + 2 * mc;
        store_vec(state_out + state_base + sr0 * kD + sc, make_float2(s_reg[nt][0], s_reg[nt][1]));
        store_vec(state_out + state_base + sr1 * kD + sc, make_float2(s_reg[nt][2], s_reg[nt][3]));
    }
}

template <int TpSize>
void launch_gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                        const float* state_in, float* state_out, __nv_bfloat16* core,
                        std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                        cudaStream_t stream) {
    using G = gdn::TpGeometry<TpSize>;
    const std::int32_t full = tokens / kChunk * kChunk;
    const std::int32_t tail = tokens - full;

    if (full > 0) {
        const PrefillLayout layout = plan_prefill(full, TpSize);
        require(workspace_bytes >= layout.total, "workspace too small");
        ChunkBuffers ws{};
        ws.qn    = static_cast<__nv_bfloat16*>(layout.qn.bind(workspace, workspace_bytes));
        ws.kn    = static_cast<__nv_bfloat16*>(layout.kn.bind(workspace, workspace_bytes));
        ws.U     = static_cast<__nv_bfloat16*>(layout.U.bind(workspace, workspace_bytes));
        ws.W     = static_cast<__nv_bfloat16*>(layout.W.bind(workspace, workspace_bytes));
        ws.aqk   = static_cast<__nv_bfloat16*>(layout.aqk.bind(workspace, workspace_bytes));
        ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
        ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
        ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));

        const float* cur_state = state_in;
        for (std::int32_t off = 0; off < full; off += kStripeTokens) {
            const std::int32_t stripe = std::min(kStripeTokens, full - off);
            const int chunks          = stripe / kChunk;
            chunk_prepare_kernel<TpSize><<<dim3(static_cast<unsigned>(chunks), G::kQkHeads),
                                           kThreads, PrepareSmem::kTotalBytes, stream>>>(
                conv_out + static_cast<std::int64_t>(off) * G::kConvC,
                g + static_cast<std::int64_t>(off) * G::kVHeads,
                beta + static_cast<std::int64_t>(off) * G::kVHeads, ws);
            CUDA_CHECK(cudaGetLastError());

            chunk_scan_kernel<TpSize><<<dim3(G::kVHeads, kD / kVTile), kThreads,
                                        ScanSmem::kTotalBytes, stream>>>(
                cur_state, state_out, core + static_cast<std::int64_t>(off) * G::kValueDim, ws,
                chunks);
            CUDA_CHECK(cudaGetLastError());
            cur_state = state_out;
        }
    }

    if (tail > 0) {
        const std::int64_t off = full;
        gdn::DirectParams p{};
        p.q           = conv_out + off * G::kConvC;
        p.k           = p.q + G::kKeyDim;
        p.qk_ld       = G::kConvC;
        p.v           = p.k + G::kKeyDim;
        p.v_ld        = G::kConvC;
        p.g           = g + off * G::kVHeads;
        p.beta        = beta + off * G::kVHeads;
        p.state_read  = full > 0 ? state_out : state_in;
        p.state_write = state_out;
        p.out         = core + off * G::kValueDim;
        p.width       = tail;
        gdn::gdn_direct_kernel<TpSize><<<dim3(G::kVHeads, 1, kHeadDim / gdn::kBlockDv),
                                         dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int TpSize>
void launch_gdn_prefill_packed(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                               const GdnStatePool& pool, std::int32_t layer,
                               const GdnPackedSeqTable& table, __nv_bfloat16* core,
                               void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    using G = gdn::TpGeometry<TpSize>;
    constexpr const char* kOp = "gdn_prefill_packed";

    std::int32_t chunks_total[kGdnMaxPackedSeqs]{};
    std::int32_t chunks_done[kGdnMaxPackedSeqs]{};
    bool has_written_state[kGdnMaxPackedSeqs]{};
    std::int32_t total_chunks_all = 0;
    for (std::int32_t si = 0; si < table.num_seqs; ++si) {
        chunks_total[si] = table.seqs[si].length / kChunk;
        total_chunks_all += chunks_total[si];
    }

    if (total_chunks_all > 0) {
        std::int32_t max_ws_chunks = 0;
        const std::int32_t limit   = std::min(total_chunks_all, kStripeChunks);
        for (std::int32_t c = limit; c >= 1; --c) {
            if (plan_prefill_chunks(c, TpSize).total <= workspace_bytes) {
                max_ws_chunks = c;
                break;
            }
        }
        require_op(max_ws_chunks >= 1, kOp, "workspace too small");

        const PrefillLayout layout = plan_prefill_chunks(max_ws_chunks, TpSize);
        ChunkBuffers ws{};
        ws.qn    = static_cast<__nv_bfloat16*>(layout.qn.bind(workspace, workspace_bytes));
        ws.kn    = static_cast<__nv_bfloat16*>(layout.kn.bind(workspace, workspace_bytes));
        ws.U     = static_cast<__nv_bfloat16*>(layout.U.bind(workspace, workspace_bytes));
        ws.W     = static_cast<__nv_bfloat16*>(layout.W.bind(workspace, workspace_bytes));
        ws.aqk   = static_cast<__nv_bfloat16*>(layout.aqk.bind(workspace, workspace_bytes));
        ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
        ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
        ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));

        std::int32_t cursor = 0;
        while (cursor < table.num_seqs) {
            while (cursor < table.num_seqs && chunks_done[cursor] >= chunks_total[cursor]) {
                ++cursor;
            }
            if (cursor >= table.num_seqs) { break; }

            PackedChunkMap cmap{};
            PackedScanBatch batch{};
            std::int32_t remaining = max_ws_chunks;
            for (std::int32_t si = cursor; si < table.num_seqs && remaining > 0; ++si) {
                const std::int32_t left = chunks_total[si] - chunks_done[si];
                if (left <= 0) { continue; }
                const std::int32_t take        = std::min(left, remaining);
                const GdnPackedSeqDesc& seq    = table.seqs[si];
                const std::int32_t seq_tok_off = seq.offset + chunks_done[si] * kChunk;
                PackedScanSeqDesc& dst         = batch.seqs[batch.num_seqs++];
                dst.chunk_begin                = cmap.num_chunks;
                dst.chunks                     = take;
                dst.token_off                  = seq_tok_off;
                dst.active_slot                = seq.active_slot;
                dst.read_zero                  = (!has_written_state[si] && seq.cold_start != 0) ? 1 : 0;
                for (std::int32_t c = 0; c < take; ++c) {
                    cmap.token_off[cmap.num_chunks++] = seq_tok_off + c * kChunk;
                }
                chunks_done[si] += take;
                has_written_state[si] = true;
                remaining -= take;
            }

            chunk_prepare_packed_kernel<TpSize>
                <<<dim3(static_cast<unsigned>(cmap.num_chunks), G::kQkHeads), kThreads,
                   PrepareSmem::kTotalBytes, stream>>>(conv_out, g, beta, ws, cmap);
            CUDA_CHECK(cudaGetLastError());

            chunk_scan_packed_kernel<TpSize>
                <<<dim3(G::kVHeads, kD / kVTile, static_cast<unsigned>(batch.num_seqs)), kThreads,
                   ScanSmem::kTotalBytes, stream>>>(pool.recurrent, layer, core, ws, batch);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    gdn::DirectPackedParams tp{};
    tp.conv_out       = conv_out;
    tp.g              = g;
    tp.beta           = beta;
    tp.pool_recurrent = pool.recurrent;
    tp.out            = core;
    tp.layer          = layer;
    tp.num_seqs       = 0;
    for (std::int32_t si = 0; si < table.num_seqs; ++si) {
        const GdnPackedSeqDesc& seq = table.seqs[si];
        const std::int32_t full_k   = chunks_total[si] * kChunk;
        const std::int32_t tail_k   = seq.length - full_k;
        if (tail_k <= 0) { continue; }
        gdn::PackedTailDesc& dst = tp.seqs[tp.num_seqs++];
        dst.token_off            = seq.offset + full_k;
        dst.width                = tail_k;
        dst.active_slot          = seq.active_slot;
        dst.read_zero            = (full_k == 0 && seq.cold_start != 0) ? 1 : 0;
    }
    if (tp.num_seqs > 0) {
        gdn::gdn_direct_packed_kernel<TpSize>
            <<<dim3(G::kVHeads, static_cast<unsigned>(tp.num_seqs), kHeadDim / gdn::kBlockDv),
               dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(tp);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens, std::int32_t tp_size) {
    require(tokens >= 1, "tokens must be positive");
    return plan_prefill(tokens, tp_size).total;
}

void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream, std::int32_t tp_size) {
    require(tokens >= 1, "tokens must be positive");
    require(tp_size == 1 || tp_size == 2, "tp_size must be 1 or 2");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) &&
                (state_in == nullptr || aligned(state_in, 16)) && aligned(state_out, 16) &&
                aligned(core, 16),
            "invalid tensor pointer");
    if (tp_size == 1) {
        launch_gdn_prefill<1>(conv_out, g, beta, state_in, state_out, core, tokens, workspace,
                              workspace_bytes, stream);
    } else {
        launch_gdn_prefill<2>(conv_out, g, beta, state_in, state_out, core, tokens, workspace,
                              workspace_bytes, stream);
    }
}

void gdn_prefill_packed(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                        const GdnStatePool& pool, std::int32_t layer,
                        const GdnPackedSeqTable& table, __nv_bfloat16* core,
                        void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (table.num_seqs <= 0) { return; }
    constexpr const char* kOp = "gdn_prefill_packed";
    require_op(table.num_seqs <= kGdnMaxPackedSeqs, kOp, "too many packed sequences");
    require_op(pool.tp_size == 1 || pool.tp_size == 2, kOp, "tp_size must be 1 or 2");
    require_op(aligned(pool.recurrent, 16) && pool.slots > 0, kOp, "invalid state pool");
    require_op(layer >= 0 && layer < gdn_dims::kLayers, kOp, "layer out of range");
    require_op(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 16), kOp,
               "invalid tensor pointer");
    for (std::int32_t si = 0; si < table.num_seqs; ++si) {
        const GdnPackedSeqDesc& seq = table.seqs[si];
        require_op(seq.offset >= 0 && seq.length >= 1, kOp, "invalid sequence range");
        require_op(seq.active_slot >= 0 && seq.active_slot < pool.slots, kOp,
                   "active_slot out of range");
    }
    if (pool.tp_size == 1) {
        launch_gdn_prefill_packed<1>(conv_out, g, beta, pool, layer, table, core, workspace,
                                     workspace_bytes, stream);
    } else {
        launch_gdn_prefill_packed<2>(conv_out, g, beta, pool, layer, table, core, workspace,
                                     workspace_bytes, stream);
    }
}

// ---------------------------------------------------------------------------------------------
// Fused GDN prefill: conv1d + SiLU + gating + L2-norm + WY prepare + BK=64 ping-pong scan +
// 4-CTA cluster out_norm (+ optional block-64 E4M3 quantization for w.out).
namespace {

namespace cg = cooperative_groups;

constexpr float kGdnInvFp8Max    = 1.0F / 448.0F;
constexpr float kGdnHolderFactor = 448.0F / 60000.0F;

__device__ __forceinline__ int swz64_c8(int row, int c8) { return c8 ^ (row & 7); }

__device__ __forceinline__ void cp_tile_64x64_swz(__nv_bfloat16* dst,
                                                  const __nv_bfloat16* __restrict__ src,
                                                  int src_ld, int tid) {
    // 64 rows x 8 segments (16B = 8 bf16) = 512 chunks -> 2 chunks/thread.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx  = tid + i * kThreads;
        const int r    = idx >> 3;
        const int c8   = idx & 7;
        const int pc8  = swz64_c8(r, c8);
        cp_async<16, Cache::ca>(dst + r * 64 + pc8 * 8,
                                src + static_cast<std::int64_t>(r) * src_ld + c8 * 8);
    }
}

// Stage 1 fused: causal_conv1d + SiLU (shift-register directly from qkvz) + gating (from ab) +
// L2-norm + K K^T / Q K^T MMA + WY solve -> contiguous L2-resident stripe workspace.
__device__ __forceinline__ float sig_tanh_gdn(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float softplus_fast_gdn(float x) {
    if (x > 20.0f) return x;
    if (x < -15.0f) return __expf(x);
    return __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float conv4_silu_tanh(float4 w, __nv_bfloat16 x0, __nv_bfloat16 x1,
                                                 __nv_bfloat16 x2, __nv_bfloat16 x3) {
    float acc = w.x * __bfloat162float(x0);
    acc       = fmaf(w.y, __bfloat162float(x1), acc);
    acc       = fmaf(w.z, __bfloat162float(x2), acc);
    acc       = fmaf(w.w, __bfloat162float(x3), acc);
    return acc * sig_tanh_gdn(acc);
}

template <int TpSize>
__global__ void __launch_bounds__(kThreads, 2) chunk_prepare_fused_kernel(
    const __nv_bfloat16* __restrict__ qkvz, const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state_in, const float* __restrict__ ab,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, std::int32_t tok_base,
    ChunkBuffers ws) {
    using G = gdn::TpGeometry<TpSize>;
    static_assert(G::kGroup == PrepareSmem::kGroup);
    static_assert(G::kGroup * kBT <= kThreads);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const Ks   = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffKs);
    auto* const Qs   = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffQs);
    auto* const L    = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffQs);
    auto* const Gp   = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffG);
    auto* const Bt   = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBt);
    auto* const BtEg = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBtEg);

    const int tid           = static_cast<int>(threadIdx.x);
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int chunk         = static_cast<int>(blockIdx.x);
    const int qh            = static_cast<int>(blockIdx.y);
    const std::int64_t g_t0 = static_cast<std::int64_t>(tok_base) + static_cast<std::int64_t>(chunk) * kBT;

    __nv_bfloat16* const kn_dst =
        ws.kn + (static_cast<std::int64_t>(chunk) * G::kQkHeads + qh) * (kBT * kD);
    __nv_bfloat16* const qn_dst =
        ws.qn + (static_cast<std::int64_t>(chunk) * G::kQkHeads + qh) * (kBT * kD);

    // 1. Fused shift-register causal_conv1d + SiLU + L2-norm for K (warps 0..3) and Q (warps 4..7).
    // Each warp owns 16 consecutive tokens so each qkvz element is loaded ~1.18x (coalesced 256B).
    {
        const bool is_q          = warp >= 4;
        const int r_begin        = (warp & 3) * 16;
        const int d              = lane * 4;
        const std::int64_t c0    = (is_q ? 0 : G::kKeyDim) + static_cast<std::int64_t>(qh) * kD + d;
        const float4 w0          = gdn::conv_weight(conv_w, c0 + 0);
        const float4 w1          = gdn::conv_weight(conv_w, c0 + 1);
        const float4 w2          = gdn::conv_weight(conv_w, c0 + 2);
        const float4 w3          = gdn::conv_weight(conv_w, c0 + 3);
        auto load4 = [&](std::int64_t gpos) -> uint2 {
            if (gpos < 0) {
                return conv_state_in != nullptr
                           ? load_vec<uint2>(conv_state_in + (gpos + 3) * G::kConvC + c0)
                           : make_uint2(0u, 0u);
            }
            return load_vec<uint2>(qkvz + gpos * G::kQkvzLd + c0);
        };
        auto lo_bf = [](std::uint32_t u) {
            return __ushort_as_bfloat16(static_cast<std::uint16_t>(u));
        };
        auto hi_bf = [](std::uint32_t u) {
            return __ushort_as_bfloat16(static_cast<std::uint16_t>(u >> 16));
        };

        uint2 s0 = load4(g_t0 + r_begin - 3);
        uint2 s1 = load4(g_t0 + r_begin - 2);
        uint2 s2 = load4(g_t0 + r_begin - 1);
        __nv_bfloat16* const smem_dst = is_q ? Qs : Ks;
        __nv_bfloat16* const gmem_dst = is_q ? qn_dst : kn_dst;

#pragma unroll 1
        for (int r = r_begin; r < r_begin + 16; ++r) {
            const uint2 x3 = load_vec<uint2>(qkvz + (g_t0 + r) * G::kQkvzLd + c0);
            const float c_r0 = conv4_silu_tanh(w0, lo_bf(s0.x), lo_bf(s1.x), lo_bf(s2.x), lo_bf(x3.x));
            const float c_r1 = conv4_silu_tanh(w1, hi_bf(s0.x), hi_bf(s1.x), hi_bf(s2.x), hi_bf(x3.x));
            const float c_r2 = conv4_silu_tanh(w2, lo_bf(s0.y), lo_bf(s1.y), lo_bf(s2.y), lo_bf(x3.y));
            const float c_r3 = conv4_silu_tanh(w3, hi_bf(s0.y), hi_bf(s1.y), hi_bf(s2.y), hi_bf(x3.y));
            // Match unfused BF16 conv_out rounding bit-for-bit before L2 norm.
            const float2 b01 = __bfloat1622float2(__floats2bfloat162_rn(c_r0, c_r1));
            const float2 b23 = __bfloat1622float2(__floats2bfloat162_rn(c_r2, c_r3));
            const float raw_val[4] = {b01.x, b01.y, b23.x, b23.y};
            const float scale      = gdn::head_l2_scale(gdn::lane_sumsq(raw_val), lane);
            const uint2 packed     = make_uint2(pack_bf2(raw_val[0] * scale, raw_val[1] * scale),
                                                pack_bf2(raw_val[2] * scale, raw_val[3] * scale));
            store_vec(smem_dst + r * kPadD + d, packed);
            store_vec(gmem_dst + r * kD + d, packed);
            s0 = s1;
            s1 = s2;
            s2 = x3;
        }
    }
    __syncthreads();

    // 2. K K^T and Q K^T MMA + fused gating (from ab) + L / Aqk materialization.
    {
        const int wt = warp >> 1;
        const int wc = warp & 1;
        const int mg = lane >> 2;
        const int mc = lane & 3;
        float kk[4][4] = {};
        float qk[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int a_row = wt * 16 + (lane & 15);
            const int a_col = ks * 16 + (lane >> 4) * 8;
            unsigned ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
            ldmatrix_x4(ak0, ak1, ak2, ak3, smem_addr(Ks + a_row * kPadD + a_col));
            ldmatrix_x4(aq0, aq1, aq2, aq3, smem_addr(Qs + a_row * kPadD + a_col));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int b_row = wc * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int b_col = ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(Ks + b_row * kPadD + b_col));
                mma_bf16(kk[2 * np][0], kk[2 * np][1], kk[2 * np][2], kk[2 * np][3],
                         ak0, ak1, ak2, ak3, b0, b1);
                mma_bf16(kk[2 * np + 1][0], kk[2 * np + 1][1], kk[2 * np + 1][2], kk[2 * np + 1][3],
                         ak0, ak1, ak2, ak3, b2, b3);
                mma_bf16(qk[2 * np][0], qk[2 * np][1], qk[2 * np][2], qk[2 * np][3],
                         aq0, aq1, aq2, aq3, b0, b1);
                mma_bf16(qk[2 * np + 1][0], qk[2 * np + 1][1], qk[2 * np + 1][2], qk[2 * np + 1][3],
                         aq0, aq1, aq2, aq3, b2, b3);
            }
        }
        __syncthreads();  // Qs is now free and aliased by packed L[0..kGroup-1].

        // Fused gating directly from ab[g_t0 + t_p] + 2-warp inclusive prefix sum.
        if (tid < G::kGroup * kBT) {
            const int gh_p        = tid / kBT;
            const int t_p         = tid & (kBT - 1);
            const int h_p         = qh * G::kGroup + gh_p;
            const float* ab_row   = ab + (g_t0 + t_p) * G::kAbLd;
            const float av        = ab_row[h_p];
            const float bv        = ab_row[G::kVHeads + h_p];
            Bt[gh_p * kBT + t_p]  = sig_tanh_gdn(bv);
            float gv              = -__expf(A_log[h_p]) * softplus_fast_gdn(av + dt_bias[h_p]);
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off) { gv += prev; }
            }
            Gp[gh_p * kBT + t_p] = gv;
        }
        __syncthreads();
        if (tid < G::kGroup * kBT && (warp & 1) == 1) {
            const int gh_p = tid / kBT;
            const int t_p  = tid & (kBT - 1);
            Gp[gh_p * kBT + t_p] += Gp[gh_p * kBT + 31];
        }
        __syncthreads();
        if (tid < G::kGroup * kBT) {
            const int gh_p          = tid / kBT;
            const int t_p           = tid & (kBT - 1);
            const int h_p           = qh * G::kGroup + gh_p;
            const std::int64_t ch_p = static_cast<std::int64_t>(chunk) * G::kVHeads + h_p;
            const float gv          = Gp[gh_p * kBT + t_p];
            const float glast       = Gp[gh_p * kBT + kBT - 1];
            const float eg          = __expf(gv);
            BtEg[gh_p * kBT + t_p]  = Bt[gh_p * kBT + t_p] * eg;
            ws.eg[ch_p * kBT + t_p]  = eg;
            ws.ekd[ch_p * kBT + t_p] = __expf(glast - gv);
            if (t_p == 0) { ws.dlast[ch_p] = __expf(glast); }
        }

        const int r0     = wt * 16 + mg;
        const int r1     = r0 + 8;
        const int r0_off = l_tri_row_off(r0);
        const int r1_off = l_tri_row_off(r1);
#pragma unroll
        for (int gh = 0; gh < G::kGroup; ++gh) {
            const int h                  = qh * G::kGroup + gh;
            const std::int64_t ch        = static_cast<std::int64_t>(chunk) * G::kVHeads + h;
            const float* const Gp_h      = Gp + gh * kBT;
            const float* const Bt_h      = Bt + gh * kBT;
            float* const L_h             = L + gh * kLTriElems;
            __nv_bfloat16* const aqk_dst = ws.aqk + ch * (kBT * kBT);
            const float gr0 = Gp_h[r0], gr1 = Gp_h[r1];
            const float br0 = Bt_h[r0], br1 = Bt_h[r1];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j0    = wc * 32 + nt * 8 + 2 * mc;
                const int j1    = j0 + 1;
                const float gj0 = Gp_h[j0], gj1 = Gp_h[j1];
                const float d00 = r0 >= j0 ? __expf(gr0 - gj0) : 0.0f;
                const float d01 = r0 >= j1 ? __expf(gr0 - gj1) : 0.0f;
                const float d10 = r1 >= j0 ? __expf(gr1 - gj0) : 0.0f;
                const float d11 = r1 >= j1 ? __expf(gr1 - gj1) : 0.0f;
                if (r0 > j0) { L_h[r0_off + j0] = br0 * kk[nt][0] * d00; }
                if (r0 > j1) { L_h[r0_off + j1] = br0 * kk[nt][1] * d01; }
                if (r1 > j0) { L_h[r1_off + j0] = br1 * kk[nt][2] * d10; }
                if (r1 > j1) { L_h[r1_off + j1] = br1 * kk[nt][3] * d11; }
                store_vec(aqk_dst + r0 * kBT + j0,
                          pack_bf2(r0 >= j0 ? qk[nt][0] * d00 : 0.0f,
                                   r0 >= j1 ? qk[nt][1] * d01 : 0.0f));
                store_vec(aqk_dst + r1 * kBT + j0,
                          pack_bf2(r1 >= j0 ? qk[nt][2] * d10 : 0.0f,
                                   r1 >= j1 ? qk[nt][3] * d11 : 0.0f));
            }
        }
    }
    __syncthreads();

    // 3. Exact FP32 forward substitution with fused V shift-register conv1d + SiLU!
    const bool is_u                   = tid < kD;
    const int col                     = tid & (kD - 1);
    const int h0                      = qh * G::kGroup;
    const std::int64_t ch0            = static_cast<std::int64_t>(chunk) * G::kVHeads + h0;
    const __nv_bfloat16* const Ks_col = Ks + col;
    __nv_bfloat16* dst                = (is_u ? ws.U : ws.W) + ch0 * (kBT * kD) + col;

#pragma unroll 1
    for (int gh = 0; gh < G::kGroup; ++gh) {
        const float* const Bt_h   = Bt + gh * kBT;
        const float* const BtEg_h = BtEg + gh * kBT;
        const float* const L_h    = L + gh * kLTriElems;

        float x[kBT];
        if (is_u) {
            const std::int64_t c = 2 * G::kKeyDim + static_cast<std::int64_t>(h0 + gh) * kD + col;
            const float4 wv      = gdn::conv_weight(conv_w, c);
            auto load_v = [&](std::int64_t gpos) -> __nv_bfloat16 {
                if (gpos < 0) {
                    return conv_state_in != nullptr ? conv_state_in[(gpos + 3) * G::kConvC + c]
                                                    : __ushort_as_bfloat16(0);
                }
                return qkvz[gpos * G::kQkvzLd + c];
            };
            __nv_bfloat16 vs0 = load_v(g_t0 - 3);
            __nv_bfloat16 vs1 = load_v(g_t0 - 2);
            __nv_bfloat16 vs2 = load_v(g_t0 - 1);
            const __nv_bfloat16* v_ptr = qkvz + g_t0 * G::kQkvzLd + c;
#pragma unroll
            for (int i = 0; i < kBT; ++i) {
                const __nv_bfloat16 vx3 = v_ptr[static_cast<std::int64_t>(i) * G::kQkvzLd];
                const float cv =
                    __bfloat162float(__float2bfloat16_rn(conv4_silu_tanh(wv, vs0, vs1, vs2, vx3)));
                x[i] = Bt_h[i] * cv;
                vs0  = vs1;
                vs1  = vs2;
                vs2  = vx3;
            }
        } else {
#pragma unroll
            for (int i = 0; i < kBT; i += 4) {
                const float4 bteg = load_vec<float4>(BtEg_h + i);
                x[i + 0] = bteg.x * __bfloat162float(Ks_col[(i + 0) * kPadD]);
                x[i + 1] = bteg.y * __bfloat162float(Ks_col[(i + 1) * kPadD]);
                x[i + 2] = bteg.z * __bfloat162float(Ks_col[(i + 2) * kPadD]);
                x[i + 3] = bteg.w * __bfloat162float(Ks_col[(i + 3) * kPadD]);
            }
        }

#pragma unroll
        for (int i = 1; i < kBT; ++i) {
            float acc                = x[i];
            const float* const L_row = L_h + l_tri_row_off(i);
#pragma unroll
            for (int j = 0; j < (i & ~3); j += 4) {
                const float4 lv = load_vec<float4>(L_row + j);
                acc = fmaf(-lv.x, x[j + 0], acc);
                acc = fmaf(-lv.y, x[j + 1], acc);
                acc = fmaf(-lv.z, x[j + 2], acc);
                acc = fmaf(-lv.w, x[j + 3], acc);
            }
#pragma unroll
            for (int j = (i & ~3); j < i; ++j) {
                acc = fmaf(-L_row[j], x[j], acc);
            }
            x[i] = acc;
        }

#pragma unroll
        for (int i = 0; i < kBT; ++i) { dst[i * kD] = __float2bfloat16_rn(x[i]); }
        dst += kBT * kD;
    }
}

// Stage 2 fused: 4-CTA cluster (h, vtile=0..3) with BK=64 swizzled ping-pong buf[2],
// zero exposed cp.async stalls, fused cluster gdn_out_norm (+ optional block-64 E4M3 quant),
// and safe rank-0 L2 discard of dead ws.W/U/aqk lines!
struct ScanFusedSmem {
    static constexpr int kSBytes       = 2 * kVTile * 64 * sizeof(__nv_bfloat16);  // 8192 B
    static constexpr int kBufBytes     = 2 * kBT * 64 * sizeof(__nv_bfloat16);     // 16384 B
    static constexpr int kABytes       = kBT * 64 * sizeof(__nv_bfloat16);         // 8192 B
    static constexpr int kVnBytes      = kBT * kPadV * sizeof(__nv_bfloat16);      // 5120 B
    static constexpr int kOffS         = 0;
    static constexpr int kOffBuf       = kOffS + kSBytes;                          // 8192
    static constexpr int kOffA         = kOffBuf + kBufBytes;                      // 24576
    static constexpr int kOffVn        = kOffA + kABytes;                          // 32768
    static constexpr int kOffVnDec     = kOffVn + kVnBytes;                        // 37888
    static constexpr int kOffEg        = kOffVnDec + kVnBytes;                     // 43008
    static constexpr int kOffEkd       = kOffEg + kBT * sizeof(float);             // 43264
    static constexpr int kOffSsLocal   = kOffEkd + kBT * sizeof(float);            // 43520 (512 B)
    static constexpr int kOffCtaSs     = kOffSsLocal + 2 * kBT * sizeof(float);    // 44032 (1024 B)
    static constexpr int kOffInvRms    = kOffCtaSs + 4 * kBT * sizeof(float);      // 45056 (256 B)
    static constexpr int kOffCtaQMax   = kOffInvRms + kBT * sizeof(float);         // 45312 (512 B)
    static constexpr int kOffCtaQL1    = kOffCtaQMax + 2 * kBT * sizeof(float);    // 45824 (512 B)
    static constexpr int kTotalBytes   = kOffCtaQL1 + 2 * kBT * sizeof(float);     // 46336 B (<= 48 KiB!)
};
static_assert(ScanFusedSmem::kTotalBytes == 46336);
static_assert(ScanFusedSmem::kTotalBytes <= 48 * 1024);

template <int TpSize, bool WriteBf16, bool WriteQuant>
__global__ void __cluster_dims__(1, 4, 1) __launch_bounds__(kThreads, 2)
    chunk_scan_fused_kernel(const float* state_in, float* state_out,
                            const __nv_bfloat16* __restrict__ z_full,
                            const float* __restrict__ norm_w,
                            __nv_bfloat16* __restrict__ out_bf16,
                            std::uint8_t* __restrict__ q_codes, float* __restrict__ q_scales,
                            ChunkBuffers ws, int chunks, std::int32_t tok_base,
                            std::int32_t total_tokens) {
    using G                   = gdn::TpGeometry<TpSize>;
    cg::cluster_group cluster = cg::this_cluster();

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const S_lo       = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanFusedSmem::kOffS);
    auto* const S_hi       = S_lo + kVTile * 64;
    auto* const c_stage    = S_lo;  // [64][32] BF16 = 4096 B, strictly CTA-local after Phase (b1)
    auto* const buf0       = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanFusedSmem::kOffBuf);
    auto* const buf1       = buf0 + kBT * 64;
    auto* const A_bf16     = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanFusedSmem::kOffA);
    auto* const Vn         = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanFusedSmem::kOffVn);
    auto* const Vn_dec     = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanFusedSmem::kOffVnDec);
    auto* const eg         = reinterpret_cast<float*>(smem_raw + ScanFusedSmem::kOffEg);
    auto* const ekd        = reinterpret_cast<float*>(smem_raw + ScanFusedSmem::kOffEkd);
    auto* const s_ss_local = reinterpret_cast<float*>(smem_raw + ScanFusedSmem::kOffSsLocal);
    auto* const s_cta_ss   = reinterpret_cast<float*>(smem_raw + ScanFusedSmem::kOffCtaSs);
    auto* const s_inv_rms  = reinterpret_cast<float*>(smem_raw + ScanFusedSmem::kOffInvRms);
    auto* const s_cta_qmax = reinterpret_cast<float*>(smem_raw + ScanFusedSmem::kOffCtaQMax);
    auto* const s_cta_ql1  = reinterpret_cast<float*>(smem_raw + ScanFusedSmem::kOffCtaQL1);

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int mg    = lane >> 2;
    const int mc    = lane & 3;
    const int h     = static_cast<int>(blockIdx.x);
    const int qh    = h / G::kGroup;
    const int vtile = static_cast<int>(cluster.block_rank());
    const int v0    = vtile * kVTile;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    const int wv  = warp >> 2;
    const int wk  = warp & 3;
    const int wt  = warp >> 1;
    const int wvp = warp & 1;

    // Preload the 8 norm weights this thread uses in the fused out_norm epilogue.
    const int ep_t  = tid >> 2;          // 0..63
    const int ep_g8 = tid & 3;           // 0..3
    const int ep_d0 = ep_g8 * 8;         // 0, 8, 16, 24
    const float4 nw0 = load_vec<float4>(norm_w + v0 + ep_d0);
    const float4 nw1 = load_vec<float4>(norm_w + v0 + ep_d0 + 4);
    const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};

    // Ensure all 4 CTAs in cluster are live before any remote DSMEM store.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    float s_reg[4][4];
    if (state_in != nullptr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0     = wv * 16 + mg;
            const int sr1     = sr0 + 8;
            const int sc      = wk * 32 + nt * 8 + 2 * mc;
            const float2 v_lo = load_vec<float2>(state_in + state_base + sr0 * kD + sc);
            const float2 v_hi = load_vec<float2>(state_in + state_base + sr1 * kD + sc);
            s_reg[nt][0]      = v_lo.x;
            s_reg[nt][1]      = v_lo.y;
            s_reg[nt][2]      = v_hi.x;
            s_reg[nt][3]      = v_hi.y;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = 0.0f;
            s_reg[nt][1] = 0.0f;
            s_reg[nt][2] = 0.0f;
            s_reg[nt][3] = 0.0f;
        }
    }

    // Kick off chunk 0 W_lo -> buf0 (queue: [W_lo]).
    cp_tile_64x64_swz(buf0, ws.W + static_cast<std::int64_t>(h) * (kBT * kD), kD, tid);
    cp_commit();
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");

    const int tr0 = wt * 16 + mg;
    const int tr1 = tr0 + 8;

    auto run_mma_64 = [&](const __nv_bfloat16* a_tile, const __nv_bfloat16* s_half,
                          float (&acc)[2][4]) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int a_row  = wt * 16 + (lane & 15);
            const int a_pc8  = swz64_c8(a_row, ks * 2 + (lane >> 4));
            const int b_row  = wvp * 16 + (lane & 7) + ((lane >> 4) << 3);
            const int b_pc8  = swz64_c8(b_row, ks * 2 + ((lane >> 3) & 1));
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, smem_addr(a_tile + a_row * 64 + a_pc8 * 8));
            ldmatrix_x4(b0, b1, b2, b3, smem_addr(s_half + b_row * 64 + b_pc8 * 8));
            mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
            mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
        }
    };

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t ch  = static_cast<std::int64_t>(chunk) * G::kVHeads + h;
        const std::int64_t cqh = static_cast<std::int64_t>(chunk) * G::kQkHeads + qh;
        const std::int64_t t0  = static_cast<std::int64_t>(chunk) * kBT;

        // Pack S into swizzled S_lo (wk=0,1) and S_hi (wk=2,3) while W_lo arrives.
        __nv_bfloat16* const s_half_dst = (wk < 2) ? S_lo : S_hi;
        const int wk_sub                = wk & 1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0     = wv * 16 + mg;
            const int sr1     = sr0 + 8;
            const int sc_sub  = wk_sub * 32 + nt * 8 + 2 * mc;
            const int c8      = sc_sub >> 3;
            const int in8     = sc_sub & 7;
            store_vec(s_half_dst + sr0 * 64 + swz64_c8(sr0, c8) * 8 + in8,
                      pack_bf2(s_reg[nt][0], s_reg[nt][1]));
            store_vec(s_half_dst + sr1 * 64 + swz64_c8(sr1, c8) * 8 + in8,
                      pack_bf2(s_reg[nt][2], s_reg[nt][3]));
        }
        if (tid < kBT) {
            eg[tid]  = ws.eg[ch * kBT + tid];
            ekd[tid] = ws.ekd[ch * kBT + tid];
        }

        // Prefetch W_hi -> buf1 and Aqk -> A_bf16 (queue: [W_lo, W_hi, Aqk]).
        cp_tile_64x64_swz(buf1, ws.W + ch * (kBT * kD) + 64, kD, tid);
        cp_commit();
        cp_tile_64x64_swz(A_bf16, ws.aqk + ch * (kBT * kBT), kBT, tid);
        cp_commit();

        cp_wait<2>();
        __syncthreads();  // W_lo ready in buf0; S_lo/S_hi, eg, ekd visible.

        // (a) v_new = U - W S^T (split into W_lo and W_hi ping-pong!).
        {
            float acc[2][4] = {};
            run_mma_64(buf0, S_lo, acc);

            cp_wait<1>();
            __syncthreads();  // W_hi ready in buf1; done reading buf0.

            // Overlap Q_lo -> buf0 with W_hi MMA + U subtraction! (queue: [Aqk, Q_lo])
            cp_tile_64x64_swz(buf0, ws.qn + cqh * (kBT * kD), kD, tid);
            cp_commit();

            run_mma_64(buf1, S_hi, acc);

            const __nv_bfloat16* const u_base = ws.U + ch * (kBT * kD) + v0;
            const float kd0                   = ekd[tr0];
            const float kd1                   = ekd[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc     = wvp * 16 + nt * 8 + 2 * mc;
                const float2 u0  = unpack_bf2(load_vec<std::uint32_t>(u_base + tr0 * kD + vc));
                const float2 u1  = unpack_bf2(load_vec<std::uint32_t>(u_base + tr1 * kD + vc));
                const float vn00 = u0.x - acc[nt][0];
                const float vn01 = u0.y - acc[nt][1];
                const float vn10 = u1.x - acc[nt][2];
                const float vn11 = u1.y - acc[nt][3];
                store_vec(Vn + tr0 * kPadV + vc, pack_bf2(vn00, vn01));
                store_vec(Vn + tr1 * kPadV + vc, pack_bf2(vn10, vn11));
                store_vec(Vn_dec + tr0 * kPadV + vc, pack_bf2(vn00 * kd0, vn01 * kd0));
                store_vec(Vn_dec + tr1 * kPadV + vc, pack_bf2(vn10 * kd1, vn11 * kd1));
            }
        }

        cp_wait<0>();
        __syncthreads();  // Aqk ready in A_bf16; Q_lo ready in buf0; Vn/Vn_dec visible; buf1 free!

        // Overlap Q_hi -> buf1 with Q_lo MMA! (queue: [Q_hi])
        cp_tile_64x64_swz(buf1, ws.qn + cqh * (kBT * kD) + 64, kD, tid);
        cp_commit();

        // (b) o_t = scale * (e^{G_t} * (q_t S^T) + sum_{s<=t} Aqk[t][s] v_new_s)
        {
            float o[2][4] = {};
            run_mma_64(buf0, S_lo, o);

            cp_wait<0>();
            __syncthreads();  // Q_hi ready in buf1; done reading buf0!

            // Overlap K_lo -> buf0 with Q_hi MMA! (queue: [K_lo])
            cp_tile_64x64_swz(buf0, ws.kn + cqh * (kBT * kD), kD, tid);
            cp_commit();

            run_mma_64(buf1, S_hi, o);
            __syncthreads();  // Done reading buf1 AND S_lo/S_hi (S_lo now free for c_stage!).

            // Overlap K_hi -> buf1 with Phase (b2) + fused out_norm + S decay! (queue: [K_lo, K_hi])
            cp_tile_64x64_swz(buf1, ws.kn + cqh * (kBT * kD) + 64, kD, tid);
            cp_commit();

            const float eg0 = eg[tr0];
            const float eg1 = eg[tr1];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o[nt][0] *= eg0;
                o[nt][1] *= eg0;
                o[nt][2] *= eg1;
                o[nt][3] *= eg1;
            }
            for (int ks = 0; ks <= wt; ++ks) {
                const int a_row = wt * 16 + (lane & 15);
                const int a_pc8 = swz64_c8(a_row, ks * 2 + (lane >> 4));
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3, smem_addr(A_bf16 + a_row * 64 + a_pc8 * 8));
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(Vn + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadV +
                                        wvp * 16 + (lane >> 4) * 8));
                mma_bf16(o[0][0], o[0][1], o[0][2], o[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[1][0], o[1][1], o[1][2], o[1][3], a0, a1, a2, a3, b2, b3);
            }

            // Stage BF16 core outputs into c_stage[64][32] and compute 16-dim partial sum-of-sq.
            float ss0 = 0.0f;
            float ss1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc         = wvp * 16 + nt * 8 + 2 * mc;
                const std::uint32_t p0 = pack_bf2(o[nt][0] * gdn::kOutputScale,
                                                  o[nt][1] * gdn::kOutputScale);
                const std::uint32_t p1 = pack_bf2(o[nt][2] * gdn::kOutputScale,
                                                  o[nt][3] * gdn::kOutputScale);
                store_vec(c_stage + tr0 * kVTile + vc, p0);
                store_vec(c_stage + tr1 * kVTile + vc, p1);
                const float2 f0 = unpack_bf2(p0);
                const float2 f1 = unpack_bf2(p1);
                ss0 = fmaf(f0.x, f0.x, ss0);
                ss0 = fmaf(f0.y, f0.y, ss0);
                ss1 = fmaf(f1.x, f1.x, ss1);
                ss1 = fmaf(f1.y, f1.y, ss1);
            }
            // Reduce across the 4 mc lanes (covering 16 value dims for this warp).
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2, 4);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1, 4);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2, 4);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1, 4);
            if (mc == 0) {
                s_ss_local[wvp * kBT + tr0] = ss0;
                s_ss_local[wvp * kBT + tr1] = ss1;
            }
        }
        __syncthreads();

        // Cluster-fused gdn_out_norm (+ optional block-64 E4M3 quantization)!
        if (tid < kBT) {
            const float ss32 = s_ss_local[tid] + s_ss_local[kBT + tid];
            *cluster.map_shared_rank(s_cta_ss + vtile * kBT + tid, 0) = ss32;
        }
        cluster.sync();

        if (vtile == 0) {
            if (tid < kBT) {
                const float tot = s_cta_ss[0 * kBT + tid] + s_cta_ss[1 * kBT + tid] +
                                  s_cta_ss[2 * kBT + tid] + s_cta_ss[3 * kBT + tid];
                const float inv = rsqrtf(tot * (1.0f / static_cast<float>(kD)) + 1.0e-6f);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    *cluster.map_shared_rank(s_inv_rms + tid, r) = inv;
                }
            }
            // All 4 ranks have finished reading ws.W[ch], ws.U[ch], ws.aqk[ch]; discard dead lines!
            const __nv_bfloat16* w_base = ws.W + ch * (kBT * kD);
            const __nv_bfloat16* u_base = ws.U + ch * (kBT * kD);
            const __nv_bfloat16* a_base = ws.aqk + ch * (kBT * kBT);
            if (tid < 128) {
                discard_l2_line(w_base + tid * 64);
                discard_l2_line(u_base + tid * 64);
            } else if (tid < 192) {
                discard_l2_line(a_base + (tid - 128) * 64);
            }
        }
        cluster.sync();

        // Each thread handles 8 contiguous dims of token ep_t (64 tokens x 4 groups = 256 threads).
        {
            const std::int64_t g_tok = static_cast<std::int64_t>(tok_base) + t0 + ep_t;
            const float inv          = s_inv_rms[ep_t];
            const uint4 c_raw        = load_vec<uint4>(c_stage + ep_t * kVTile + ep_d0);
            const uint4 z_raw        = load_vec<uint4>(
                z_full + g_tok * G::kQkvzLd + static_cast<std::int64_t>(h) * kD + v0 + ep_d0);
            const float2 c0 = unpack_bf2(c_raw.x), c1 = unpack_bf2(c_raw.y);
            const float2 c2 = unpack_bf2(c_raw.z), c3 = unpack_bf2(c_raw.w);
            const float2 z0 = unpack_bf2(z_raw.x), z1 = unpack_bf2(z_raw.y);
            const float2 z2 = unpack_bf2(z_raw.z), z3 = unpack_bf2(z_raw.w);

            auto gated = [&](float cv, float wd, float zv) -> float {
                const float n = __bfloat162float(__float2bfloat16_rn(cv * inv));
                return n * wd * sig_tanh_gdn(zv);
            };
            const std::uint32_t out_p0 = pack_bf2(gated(c0.x, nw[0], z0.x), gated(c0.y, nw[1], z0.y));
            const std::uint32_t out_p1 = pack_bf2(gated(c1.x, nw[2], z1.x), gated(c1.y, nw[3], z1.y));
            const std::uint32_t out_p2 = pack_bf2(gated(c2.x, nw[4], z2.x), gated(c2.y, nw[5], z2.y));
            const std::uint32_t out_p3 = pack_bf2(gated(c3.x, nw[6], z3.x), gated(c3.y, nw[7], z3.y));

            const std::int64_t out_off =
                g_tok * G::kValueDim + static_cast<std::int64_t>(h) * kD + v0 + ep_d0;
            if constexpr (WriteBf16) {
                store_vec(out_bf16 + out_off, make_uint4(out_p0, out_p1, out_p2, out_p3));
            }
            if constexpr (WriteQuant) {
                const float2 o0 = unpack_bf2(out_p0), o1 = unpack_bf2(out_p1);
                const float2 o2 = unpack_bf2(out_p2), o3 = unpack_bf2(out_p3);
                const float a0x = fabsf(o0.x), a0y = fabsf(o0.y);
                const float a1x = fabsf(o1.x), a1y = fabsf(o1.y);
                const float a2x = fabsf(o2.x), a2y = fabsf(o2.y);
                const float a3x = fabsf(o3.x), a3y = fabsf(o3.y);
                float mx32 = fmaxf(fmaxf(fmaxf(a0x, a0y), fmaxf(a1x, a1y)),
                                   fmaxf(fmaxf(a2x, a2y), fmaxf(a3x, a3y)));
                float l132 = ((a0x + a0y) + (a1x + a1y)) + ((a2x + a2y) + (a3x + a3y));
                mx32       = fmaxf(mx32, __shfl_xor_sync(0xffffffffu, mx32, 2, 4));
                mx32       = fmaxf(mx32, __shfl_xor_sync(0xffffffffu, mx32, 1, 4));
                l132 += __shfl_xor_sync(0xffffffffu, l132, 2, 4);
                l132 += __shfl_xor_sync(0xffffffffu, l132, 1, 4);

                const int partner = vtile ^ 1;
                const int half_id = vtile & 1;
                if (ep_g8 == 0) {
                    s_cta_qmax[half_id * kBT + ep_t] = mx32;
                    s_cta_ql1[half_id * kBT + ep_t]  = l132;
                    *cluster.map_shared_rank(s_cta_qmax + half_id * kBT + ep_t, partner) = mx32;
                    *cluster.map_shared_rank(s_cta_ql1 + half_id * kBT + ep_t, partner)  = l132;
                }
                cluster.sync();
                if (half_id == 0 && ep_g8 == 0 &&
                    ((reinterpret_cast<std::uintptr_t>(z_full) & 127u) == 0u)) {
                    discard_l2_line(z_full + g_tok * G::kQkvzLd + static_cast<std::int64_t>(h) * kD +
                                    v0);
                }

                const float mx64 = fmaxf(s_cta_qmax[ep_t], s_cta_qmax[kBT + ep_t]);
                const float l164 = s_cta_ql1[ep_t] + s_cta_ql1[kBT + ep_t];
                const float sc   = mx64 > 0.0F ? fmaxf(mx64 * kGdnInvFp8Max, l164 * kGdnHolderFactor) : 0.0F;
                const float invs = sc > 0.0F ? 1.0F / sc : 0.0F;
                const std::uint16_t q0 = __nv_cvt_float2_to_fp8x2(
                    make_float2(o0.x * invs, o0.y * invs), __NV_SATFINITE, __NV_E4M3);
                const std::uint16_t q1 = __nv_cvt_float2_to_fp8x2(
                    make_float2(o1.x * invs, o1.y * invs), __NV_SATFINITE, __NV_E4M3);
                const std::uint16_t q2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(o2.x * invs, o2.y * invs), __NV_SATFINITE, __NV_E4M3);
                const std::uint16_t q3 = __nv_cvt_float2_to_fp8x2(
                    make_float2(o3.x * invs, o3.y * invs), __NV_SATFINITE, __NV_E4M3);
                store_vec(q_codes + out_off,
                          make_uint2(static_cast<std::uint32_t>(q0) |
                                         (static_cast<std::uint32_t>(q1) << 16),
                                     static_cast<std::uint32_t>(q2) |
                                         (static_cast<std::uint32_t>(q3) << 16)));
                if (half_id == 0 && ep_g8 == 0) {
                    const std::int64_t kb = static_cast<std::int64_t>(h) * 2 + (vtile >> 1);
                    q_scales[kb * total_tokens + g_tok] = sc;
                }
            }
        }

        const float dl = ws.dlast[ch];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] *= dl;
            s_reg[nt][1] *= dl;
            s_reg[nt][2] *= dl;
            s_reg[nt][3] *= dl;
        }

        cp_wait<0>();
        __syncthreads();  // K_lo ready in buf0, K_hi ready in buf1!

        // (c) S = S e^{G_63} + Vn_dec^T K in FP32 registers (wk=0,1 read buf0; wk=2,3 read buf1).
        const __nv_bfloat16* const k_half_src = (wk < 2) ? buf0 : buf1;
#pragma unroll
        for (int ks = 0; ks < kBT / 16; ++ks) {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4_t(a0, a1, a2, a3,
                          smem_addr(Vn_dec + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * kPadV +
                                    wv * 16 + ((lane >> 3) & 1) * 8));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int b_row = ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                const int b_c8  = (wk_sub * 32 + np * 16 + (lane >> 4) * 8) >> 3;
                const int b_pc8 = swz64_c8(b_row, b_c8);
                unsigned b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(k_half_src + b_row * 64 + b_pc8 * 8));
                mma_bf16(s_reg[2 * np][0], s_reg[2 * np][1], s_reg[2 * np][2], s_reg[2 * np][3],
                         a0, a1, a2, a3, b0, b1);
                mma_bf16(s_reg[2 * np + 1][0], s_reg[2 * np + 1][1], s_reg[2 * np + 1][2],
                         s_reg[2 * np + 1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();  // Done reading buf0/buf1 (K) and Vn_dec.
        if (chunk + 1 < chunks) {
            const std::int64_t next_ch = static_cast<std::int64_t>(chunk + 1) * G::kVHeads + h;
            cp_tile_64x64_swz(buf0, ws.W + next_ch * (kBT * kD), kD, tid);
            cp_commit();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int sr0 = wv * 16 + mg;
        const int sr1 = sr0 + 8;
        const int sc  = wk * 32 + nt * 8 + 2 * mc;
        store_vec(state_out + state_base + sr0 * kD + sc, make_float2(s_reg[nt][0], s_reg[nt][1]));
        store_vec(state_out + state_base + sr1 * kD + sc, make_float2(s_reg[nt][2], s_reg[nt][3]));
    }
}

template <int TpSize>
void launch_gdn_prefill_fused(const __nv_bfloat16* qkvz, const float* conv_w, const float* ab,
                              const float* A_log, const float* dt_bias, const float* norm_w,
                              const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_state_out,
                              const float* rec_state_in, float* rec_state_out,
                              const GdnPrefillFusedOut& out, std::int32_t tokens,
                              __nv_bfloat16* tail_conv_scratch, float* tail_g_scratch,
                              float* tail_beta_scratch, __nv_bfloat16* tail_core_scratch,
                              void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    using G                 = gdn::TpGeometry<TpSize>;
    const std::int32_t full = tokens / kChunk * kChunk;
    const std::int32_t tail = tokens - full;
    const bool want_bf16    = (out.normed_bf16 != nullptr);
    const bool want_quant   = (out.q_codes != nullptr);

    if (full > 0) {
        const PrefillLayout layout = plan_prefill(full, TpSize);
        require_op(workspace_bytes >= layout.total, "gdn_prefill_fused", "workspace too small");
        ChunkBuffers ws{};
        ws.qn    = static_cast<__nv_bfloat16*>(layout.qn.bind(workspace, workspace_bytes));
        ws.kn    = static_cast<__nv_bfloat16*>(layout.kn.bind(workspace, workspace_bytes));
        ws.U     = static_cast<__nv_bfloat16*>(layout.U.bind(workspace, workspace_bytes));
        ws.W     = static_cast<__nv_bfloat16*>(layout.W.bind(workspace, workspace_bytes));
        ws.aqk   = static_cast<__nv_bfloat16*>(layout.aqk.bind(workspace, workspace_bytes));
        ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
        ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
        ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));

        const float* cur_rec        = rec_state_in;
        const __nv_bfloat16* z_full = qkvz + G::kConvC;
        for (std::int32_t off = 0; off < full; off += kStripeTokens) {
            const std::int32_t stripe = std::min(kStripeTokens, full - off);
            const int chunks          = stripe / kChunk;
            chunk_prepare_fused_kernel<TpSize>
                <<<dim3(static_cast<unsigned>(chunks), G::kQkHeads), kThreads,
                   PrepareSmem::kTotalBytes, stream>>>(
                    qkvz, conv_w, conv_state_in, ab, A_log, dt_bias, off, ws);
            CUDA_CHECK(cudaGetLastError());

            auto launch_scan = [&]<bool WB, bool WQ>() {
                chunk_scan_fused_kernel<TpSize, WB, WQ>
                    <<<dim3(G::kVHeads, kD / kVTile), kThreads, ScanFusedSmem::kTotalBytes,
                       stream>>>(cur_rec, rec_state_out, z_full, norm_w, out.normed_bf16,
                                 out.q_codes, out.q_scales, ws, chunks, off, tokens);
            };
            if (want_bf16 && want_quant) launch_scan.template operator()<true, true>();
            else if (want_quant) launch_scan.template operator()<false, true>();
            else launch_scan.template operator()<true, false>();
            CUDA_CHECK(cudaGetLastError());
            cur_rec = rec_state_out;
        }
    }

    if (tail == 0) {
        // Update trailing 3 conv history rows from qkvz[tokens-3..tokens-1] (zero race with stripe 0).
        gdn::conv_prefill_state_kernel<TpSize><<<G::kConvC / kThreads, kThreads, 0, stream>>>(
            qkvz, conv_state_in, conv_state_out, tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Handle <64-token tail (and tokens < 64).
    const __nv_bfloat16* tail_conv_state = conv_state_in;
    if (full > 0) {
        gdn::conv_prefill_state_kernel<TpSize><<<G::kConvC / kThreads, kThreads, 0, stream>>>(
            qkvz, conv_state_in, conv_state_out, full);
        CUDA_CHECK(cudaGetLastError());
        tail_conv_state = conv_state_out;
    }
    const __nv_bfloat16* tail_qkvz = qkvz + static_cast<std::int64_t>(full) * G::kQkvzLd;
    gdn_conv_prefill(tail_qkvz, conv_w, tail_conv_state, conv_state_out, tail_conv_scratch, tail,
                     stream, TpSize);
    gdn_gating(ab + static_cast<std::int64_t>(full) * G::kAbLd, A_log, dt_bias, tail_g_scratch,
               tail_beta_scratch, tail, stream, TpSize);

    gdn::DirectParams p{};
    p.q           = tail_conv_scratch;
    p.k           = p.q + G::kKeyDim;
    p.qk_ld       = G::kConvC;
    p.v           = p.k + G::kKeyDim;
    p.v_ld        = G::kConvC;
    p.g           = tail_g_scratch;
    p.beta        = tail_beta_scratch;
    p.state_read  = full > 0 ? rec_state_out : rec_state_in;
    p.state_write = rec_state_out;
    p.out         = tail_core_scratch;
    p.width       = tail;
    gdn::gdn_direct_kernel<TpSize><<<dim3(G::kVHeads, 1, kHeadDim / gdn::kBlockDv),
                                     dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());

    gdn_out_norm(tail_core_scratch, tail_qkvz + G::kConvC, G::kQkvzLd, norm_w,
                 out.normed_bf16 + static_cast<std::int64_t>(full) * G::kValueDim, tail, stream,
                 TpSize);
}

}  // namespace

void gdn_prefill_fused(const __nv_bfloat16* qkvz, const float* conv_w, const float* ab,
                       const float* A_log, const float* dt_bias, const float* norm_w,
                       const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_state_out,
                       const float* rec_state_in, float* rec_state_out,
                       const GdnPrefillFusedOut& out, std::int32_t tokens,
                       __nv_bfloat16* tail_conv_scratch, float* tail_g_scratch,
                       float* tail_beta_scratch, __nv_bfloat16* tail_core_scratch,
                       void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                       std::int32_t tp_size) {
    constexpr const char* kOp = "gdn_prefill_fused";
    require_op(tokens >= 1, kOp, "tokens must be positive");
    require_op(tp_size == 1 || tp_size == 2, kOp, "tp_size must be 1 or 2");
    require_op(aligned(qkvz, 16) && aligned(conv_w, 16) && aligned(ab, 4) && aligned(A_log, 4) &&
                   aligned(dt_bias, 4) && aligned(norm_w, 16) && aligned(conv_state_out, 8) &&
                   (conv_state_in == nullptr || aligned(conv_state_in, 8)) &&
                   (rec_state_in == nullptr || aligned(rec_state_in, 16)) &&
                   aligned(rec_state_out, 16),
               kOp, "invalid tensor pointer");
    const bool want_bf16  = (out.normed_bf16 != nullptr);
    const bool want_quant = (out.q_codes != nullptr);
    require_op(want_bf16 || want_quant, kOp, "must request normed_bf16 and/or q_codes");
    if (want_bf16) require_op(aligned(out.normed_bf16, 16), kOp, "normed_bf16 misaligned");
    if (want_quant) {
        require_op((tokens % kChunk) == 0, kOp, "prequantized output requires tokens % 64 == 0");
        require_op(aligned(out.q_codes, 16) && aligned(out.q_scales, 4), kOp,
                   "q_codes/q_scales misaligned");
    }
    if ((tokens % kChunk) != 0) {
        require_op(want_bf16 && tail_conv_scratch != nullptr && tail_g_scratch != nullptr &&
                       tail_beta_scratch != nullptr && tail_core_scratch != nullptr,
                   kOp, "tail requires normed_bf16 and tail scratch buffers");
    }
    if (tp_size == 1) {
        launch_gdn_prefill_fused<1>(qkvz, conv_w, ab, A_log, dt_bias, norm_w, conv_state_in,
                                    conv_state_out, rec_state_in, rec_state_out, out, tokens,
                                    tail_conv_scratch, tail_g_scratch, tail_beta_scratch,
                                    tail_core_scratch, workspace, workspace_bytes, stream);
    } else {
        launch_gdn_prefill_fused<2>(qkvz, conv_w, ab, A_log, dt_bias, norm_w, conv_state_in,
                                    conv_state_out, rec_state_in, rec_state_out, out, tokens,
                                    tail_conv_scratch, tail_g_scratch, tail_beta_scratch,
                                    tail_core_scratch, workspace, workspace_bytes, stream);
    }
}

} // namespace qwengine::kernels
