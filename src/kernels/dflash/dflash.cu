#include "kernels/dflash/dflash.h"
#include "kernels/common/mma.cuh"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/head/sampling_device.cuh"

#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

// D=128 full-head 1-D RoPE inverse frequencies for theta=1e7: 1 / 1e7^(2*i/128).
__device__ __constant__ double kDflashRopeInvFreq[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
};

__device__ __forceinline__ void rope_sincos(std::int32_t pos, int pair, float& sine,
                                            float& cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double angle         = static_cast<double>(pos) * kDflashRopeInvFreq[pair];
    const double turns         = angle * kInvTwoPi;
    const float reduced        = static_cast<float>(angle - nearbyint(turns) * kTwoPi);
    sincosf(reduced, &sine, &cosine);
}

__device__ __forceinline__ float df_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* warp_smem) {
    v              = df_warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_smem[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? warp_smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    return __shfl_sync(0xffffffffu, tot, 0);
}

// ---------------------------------------------------------------------------
// 1. Target tap capture: mix[row_offset + out_t][0..2047] -> feat[out_t][slot*2048..]

__global__ void dflash_capture_tap_kernel(const __nv_bfloat16* __restrict__ mix,
                                          std::int32_t row_offset, std::int32_t slot,
                                          __nv_bfloat16* __restrict__ feat_out) {
    const int out_t = static_cast<int>(blockIdx.x);
    const int in_t  = row_offset + out_t;
    const int tid   = static_cast<int>(threadIdx.x);  // 0..255, 8 BF16/thread = 2048
    const auto* src = reinterpret_cast<const uint4*>(
        mix + static_cast<std::int64_t>(in_t) * kDflashHidden);
    auto* dst = reinterpret_cast<uint4*>(
        feat_out + static_cast<std::int64_t>(out_t) * (kDflashNumTaps * kDflashHidden) +
        static_cast<std::int64_t>(slot) * kDflashHidden);
    dst[tid] = src[tid];
}

// ---------------------------------------------------------------------------
// 2. Plain BF16 RMSNorm over [T][2048]

__global__ void dflash_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ w, float eps,
                                           __nv_bfloat16* __restrict__ out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 -> 8 BF16 per thread
    __shared__ float smem[8];

    pdl_trigger();
    const uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
    pdl_wait();
    const __nv_bfloat16* const x_coh = pdl_coherent(x);

    const uint4 xv = reinterpret_cast<const uint4*>(
        x_coh + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

// ---------------------------------------------------------------------------
// 3. Context KV ring write: K plain head RMSNorm + NeoX 1D RoPE + V copy

__global__ void dflash_context_kv_write_kernel(const __nv_bfloat16* __restrict__ kv_raw,
                                               const __nv_bfloat16* __restrict__ k_norm_w,
                                               const std::int32_t* __restrict__ pos0_dev,
                                               const std::int32_t* __restrict__ valid_count_dev,
                                               std::int32_t pos0_host, std::int32_t ring_mask,
                                               float eps, __nv_bfloat16* __restrict__ k_ring,
                                               __nv_bfloat16* __restrict__ v_ring) {
    const int t = static_cast<int>(blockIdx.x);
    if (valid_count_dev && t >= *valid_count_dev) return;

    const std::int32_t pos  = (pos0_dev ? *pos0_dev : pos0_host) + t;
    const std::int32_t slot = pos & ring_mask;
    const int head          = static_cast<int>(blockIdx.y);  // 0,1 = K heads; 2,3 = V heads
    const int tid           = static_cast<int>(threadIdx.x); // 0..63 (2 warps = 64 pairs)

    const __nv_bfloat16* row = kv_raw + static_cast<std::int64_t>(t) * (2 * kDflashKvDim);
    if (head >= kDflashKvHeads) {
        const int vh          = head - kDflashKvHeads;
        const __nv_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                             vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const __nv_bfloat16* src = row + head * kDflashHeadDim;
    const float x0           = __bfloat162float(src[tid]);
    const float x1           = __bfloat162float(src[tid + 64]);
    float ss                 = warp_sum(x0 * x0 + x1 * x1);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float total_ss = warp_ss[0] + warp_ss[1];
    const float rstd     = rsqrtf(total_ss * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(k_norm_w[tid]);
    const float n1 = x1 * rstd * __bfloat162float(k_norm_w[tid + 64]);
    float s, c;
    rope_sincos(pos, tid, s, c);

    __nv_bfloat16* dst = k_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                         head * kDflashHeadDim;
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// ---------------------------------------------------------------------------
// 4. Fused block embed + layer-0 input_layernorm + frontier update

__global__ void dflash_embed_block_kernel(const __nv_bfloat16* __restrict__ embed_table,
                                          const std::int32_t* __restrict__ anchor_dev,
                                          std::int32_t mask_token_id,
                                          const __nv_bfloat16* __restrict__ ln0_w, float eps,
                                          __nv_bfloat16* __restrict__ x_out,
                                          __nv_bfloat16* __restrict__ norm0_out,
                                          const std::int32_t* __restrict__ pos0_dev,
                                          const std::int32_t* __restrict__ add_count_dev,
                                          std::int32_t* __restrict__ frontier_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t == 0 && tid == 0 && frontier_out != nullptr) {
        const std::int32_t p0  = pos0_dev ? *pos0_dev : 0;
        const std::int32_t add = add_count_dev ? *add_count_dev : 0;
        *frontier_out          = p0 + add;
    }

    __shared__ float smem[8];
    const std::int32_t tok = (t == 0) ? *anchor_dev : mask_token_id;
    const uint4 xv         = reinterpret_cast<const uint4*>(
        embed_table + static_cast<std::int64_t>(tok) * kDflashHidden)[tid];
    reinterpret_cast<uint4*>(x_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = xv;

    const uint4 wv = reinterpret_cast<const uint4*>(ln0_w)[tid];
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(norm0_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

// ---------------------------------------------------------------------------
// 5. Dynamic grouped 2-tap convolution: prepare & fused finish+add+RMSNorm

__global__ void dflash_conv_prepare_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ proj_out,
                                           const __nv_bfloat16* __restrict__ base_kernel,
                                           __nv_bfloat16* __restrict__ y_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255, 8 contiguous channels in group g
    const int g   = tid >> 1;                       // group_size = 16 -> 2 threads per group

    const __nv_bfloat16* proj_row = proj_out + static_cast<std::int64_t>(t) * 512;
    const float d0                = __bfloat162float(proj_row[0 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[1 * kDflashConvGroups + g]);

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 0 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 1 * kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(
        x + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const __nv_bfloat16*>(&x0v);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(
            x + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
    }

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        ob[i] = __float2bfloat16(acc);
    }
    reinterpret_cast<uint4*>(y_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

__global__ void dflash_conv_finish_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ norm_w, std::int32_t norm_start_row, float eps,
    __nv_bfloat16* __restrict__ norm_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int g   = tid >> 1;
    __shared__ float smem[8];

    const __nv_bfloat16* proj_row = proj_out + static_cast<std::int64_t>(t) * 512;
    const float d0                = __bfloat162float(proj_row[2 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[3 * kDflashConvGroups + g]);

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 2 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 3 * kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(
        sub_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const uint4 rv = reinterpret_cast<const uint4*>(
        residual_inout + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const __nv_bfloat16*>(&x0v);
    const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(
            sub_out + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
    }

    float svals[8];
    float ss = 0.0f;
    uint4 rnewv;
    auto* rnewb = reinterpret_cast<__nv_bfloat16*>(&rnewv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        // Round conv output to BF16 before residual add to match SGLang reference.
        const float conv_bf16 = __bfloat162float(__float2bfloat16(acc));
        const float sum       = conv_bf16 + __bfloat162float(rb[i]);
        const __nv_bfloat16 sb = __float2bfloat16(sum);
        rnewb[i]              = sb;
        // Match plain RMSNorm reading the BF16 residual tensor.
        svals[i]              = __bfloat162float(sb);
        ss += svals[i] * svals[i];
    }
    reinterpret_cast<uint4*>(residual_inout + static_cast<std::int64_t>(t) * kDflashHidden)[tid] =
        rnewv;

    if (t < norm_start_row) return;
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    const uint4 wv   = reinterpret_cast<const uint4*>(norm_w)[tid];
    const auto* wb   = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 nov;
    auto* nob = reinterpret_cast<__nv_bfloat16*>(&nov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nob[i] = __float2bfloat16(svals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(
        norm_out + static_cast<std::int64_t>(t - norm_start_row) * kDflashHidden)[tid] = nov;
}

// ---------------------------------------------------------------------------
// 6. Block Q/K head RMSNorm + NeoX 1D RoPE + V split

__global__ void dflash_qk_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                                           const __nv_bfloat16* __restrict__ q_norm_w,
                                           const __nv_bfloat16* __restrict__ k_norm_w,
                                           const std::int32_t* __restrict__ frontier_dev, float eps,
                                           __nv_bfloat16* __restrict__ q_out,
                                           __nv_bfloat16* __restrict__ k_out,
                                           __nv_bfloat16* __restrict__ v_out) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);  // 0..15: Q, 16..17: K, 18..19: V
    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const __nv_bfloat16* row =
        qkv + static_cast<std::int64_t>(t) * (kDflashHidden + 2 * kDflashKvDim);

    if (head >= kDflashQHeads + kDflashKvHeads) {
        const int vh             = head - (kDflashQHeads + kDflashKvHeads);
        const __nv_bfloat16* src = row + kDflashHidden + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_out + static_cast<std::int64_t>(t) * kDflashKvDim +
                             vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const bool is_q          = head < kDflashQHeads;
    const __nv_bfloat16* src = is_q ? (row + head * kDflashHeadDim)
                                    : (row + kDflashHidden + (head - kDflashQHeads) * kDflashHeadDim);
    const __nv_bfloat16* nw  = is_q ? q_norm_w : k_norm_w;

    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 64]);
    float ss       = warp_sum(x0 * x0 + x1 * x1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(nw[tid]);
    const float n1 = x1 * rstd * __bfloat162float(nw[tid + 64]);
    float s, c;
    rope_sincos(*frontier_dev + t, tid, s, c);

    __nv_bfloat16* dst =
        is_q ? (q_out + static_cast<std::int64_t>(t) * kDflashHidden + head * kDflashHeadDim)
             : (k_out + static_cast<std::int64_t>(t) * kDflashKvDim +
                (head - kDflashQHeads) * kDflashHeadDim);
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// ---------------------------------------------------------------------------
// 7. Split-K Causal Sliding-Window GQA Attention (16 Q / 2 KV, GQA=8, D=128)
// Tensor-Core (BF16 m16n8k16) split-K sliding-window attention for DFlash2.
// Grid: (kDflashAttnSplits=32, kDflashKvHeads=2, 2) = 128 CTAs (1 wave on 170 SMs).
// Block: 2 warps (64 threads); warp w owns 2 block queries (q_half*4 + 2w, +2w+1) x all 8 GQA
// query heads = 16 contiguous MMA rows kept in registers. S->P maps directly from the m16n8k16
// D-fragment to the A-fragment in registers with zero SMEM round-trip for Q, S, P, or O.

constexpr int kAttnTileKeys   = 16;
constexpr int kAttnSmemStride = kDflashHeadDim + 8;  // 272 B rows avoid ldmatrix bank conflicts

__device__ __forceinline__ void df_cp_async16_z(void* smem_dst, const void* gmem_src, int bytes) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(addr), "l"(gmem_src), "r"(bytes));
}

__device__ __forceinline__ float df_exp2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned df_pack_bf2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

__launch_bounds__(64, 4) __global__
    void dflash_swa_split_kernel(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k_block,
                                 const __nv_bfloat16* __restrict__ v_block,
                                 const __nv_bfloat16* __restrict__ k_ring,
                                 const __nv_bfloat16* __restrict__ v_ring,
                                 const std::int32_t* __restrict__ frontier_dev, std::int32_t B,
                                 std::int32_t sliding_window, std::int32_t ring_mask,
                                 bool is_causal, float* __restrict__ split_ws) {
    const int split_id = static_cast<int>(blockIdx.x);   // 0..31
    const int kv_h     = static_cast<int>(blockIdx.y);   // 0..1
    const int q_half   = static_cast<int>(blockIdx.z);   // 0..1 (4 block queries per CTA)
    const int tid      = static_cast<int>(threadIdx.x);  // 0..63
    const int warp     = tid >> 5;                       // 0..1 (2 block queries x 8 Q heads = 16 rows)
    const int lane     = tid & 31;
    const int g        = lane >> 2;  // 0..7 (Q head within kv_h group)
    const int c        = lane & 3;   // 0..3 (pair index)

    const int q_base = q_half * 4;
    if (q_base >= B) return;
    const int q0 = q_base + warp * 2;
    const int q1 = q0 + 1;
    const bool has_q0 = q0 < B;
    const bool has_q1 = q1 < B;
    const int qh = kv_h * 8 + g;

    const std::int32_t frontier = *frontier_dev;
    const std::int32_t lo_all   = max(0, frontier - (sliding_window - 1));
    const std::int32_t hi_all   = frontier + B - 1;
    const std::int32_t total_k  = hi_all - lo_all + 1;
    const std::int32_t per      = (total_k + kDflashAttnSplits - 1) / kDflashAttnSplits;
    const std::int32_t k_begin  = lo_all + split_id * per;
    const std::int32_t k_end    = min(hi_all + 1, k_begin + per);

    auto out_ptr = [&](int qi) -> float* {
        return split_ws +
               ((static_cast<std::int64_t>(qi) * kDflashQHeads + qh) * kDflashAttnSplits +
                split_id) *
                   kDflashAttnSplitStride;
    };

    if (k_begin >= k_end) {
        if (c == 0) {
            if (has_q0) {
                float* p0 = out_ptr(q0);
                p0[kDflashHeadDim]     = -INFINITY;
                p0[kDflashHeadDim + 1] = 0.0f;
            }
            if (has_q1) {
                float* p1 = out_ptr(q1);
                p1[kDflashHeadDim]     = -INFINITY;
                p1[kDflashHeadDim + 1] = 0.0f;
            }
        }
        return;
    }

    // Load 16 Q rows (rows 0..7 = q0, rows 8..15 = q1) directly into m16n8k16 A-fragments.
    unsigned qa[8][4];
    const auto* qp0 = has_q0
        ? reinterpret_cast<const unsigned*>(
              q + (static_cast<std::int64_t>(q0) * kDflashQHeads + qh) * kDflashHeadDim)
        : nullptr;
    const auto* qp1 = has_q1
        ? reinterpret_cast<const unsigned*>(
              q + (static_cast<std::int64_t>(q1) * kDflashQHeads + qh) * kDflashHeadDim)
        : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col = ks * 8 + c;  // in bf16x2 words
        qa[ks][0] = has_q0 ? qp0[col] : 0u;
        qa[ks][1] = has_q1 ? qp1[col] : 0u;
        qa[ks][2] = has_q0 ? qp0[col + 4] : 0u;
        qa[ks][3] = has_q1 ? qp1[col + 4] : 0u;
    }

    const std::int32_t pq0 = frontier + q0;
    const std::int32_t pq1 = frontier + q1;
    const std::int32_t lo0 = max(0, pq0 - (sliding_window - 1));
    const std::int32_t hi0 = is_causal ? pq0 : (frontier + B - 1);
    const std::int32_t lo1 = max(0, pq1 - (sliding_window - 1));
    const std::int32_t hi1 = is_causal ? pq1 : (frontier + B - 1);

    constexpr float kScaleLog2 = 0.08838834764831844f * 1.4426950408889634f;
    constexpr float kLn2       = 0.6931471805599453f;

    float o[16][4] = {};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ alignas(16) __nv_bfloat16 s_k[2][kAttnTileKeys * kAttnSmemStride];
    __shared__ alignas(16) __nv_bfloat16 s_v[2][kAttnTileKeys * kAttnSmemStride];

    const int load_r0  = tid >> 4;        // 0..3
    const int load_dim = (tid & 15) * 8;  // 0, 8, ..., 120
    auto issue_tile = [&](int stage, std::int32_t p0) {
        const int count = min(kAttnTileKeys, k_end - p0);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int tk = load_r0 + it * 4;
            const bool ok = tk < count;
            const std::int32_t p = p0 + (ok ? tk : 0);
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            if (p < frontier) {
                const std::int32_t slot = p & ring_mask;
                kp = k_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
                vp = v_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
            } else {
                const std::int32_t b = p - frontier;
                kp = k_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
                vp = v_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
            }
            df_cp_async16_z(s_k[stage] + tk * kAttnSmemStride + load_dim, kp, ok ? 16 : 0);
            df_cp_async16_z(s_v[stage] + tk * kAttnSmemStride + load_dim, vp, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int num_tiles = (k_end - k_begin + kAttnTileKeys - 1) / kAttnTileKeys;
    issue_tile(0, k_begin);
    for (int t = 0; t < num_tiles; ++t) {
        const int stage       = t & 1;
        const std::int32_t p0 = k_begin + t * kAttnTileKeys;
        if (t + 1 < num_tiles) {
            issue_tile(stage ^ 1, p0 + kAttnTileKeys);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (has_q0) {
            const __nv_bfloat16* sk = s_k[stage];
            const __nv_bfloat16* sv = s_v[stage];

            // QK^T: [16 x 128] * [16 x 128]^T -> [16 x 16] via 16 bf16 m16n8k16 MMAs.
            float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
            float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
            const int k_row = (lane & 7) + ((lane >> 4) << 3);
            const int k_sub = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + k_row * kAttnSmemStride + ks * 16 + k_sub));
                mma_bf16(s00, s01, s02, s03, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                mma_bf16(s10, s11, s12, s13, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
            }

            // Mask causal + sliding window + tile end; apply scale * log2(e).
            const int count = min(kAttnTileKeys, k_end - p0);
            const int k0a = 2 * c, k0b = 2 * c + 1;
            const int k1a = 8 + 2 * c, k1b = 9 + 2 * c;
            const int p0a = p0 + k0a, p0b = p0 + k0b;
            const int p1a = p0 + k1a, p1b = p0 + k1b;
            auto mask_s = [&](float v, int k_off, int pos, int lo, int hi) {
                return (k_off < count && pos >= lo && pos <= hi) ? (v * kScaleLog2) : -INFINITY;
            };
            s00 = mask_s(s00, k0a, p0a, lo0, hi0);
            s01 = mask_s(s01, k0b, p0b, lo0, hi0);
            s10 = mask_s(s10, k1a, p1a, lo0, hi0);
            s11 = mask_s(s11, k1b, p1b, lo0, hi0);
            s02 = has_q1 ? mask_s(s02, k0a, p0a, lo1, hi1) : -INFINITY;
            s03 = has_q1 ? mask_s(s03, k0b, p0b, lo1, hi1) : -INFINITY;
            s12 = has_q1 ? mask_s(s12, k1a, p1a, lo1, hi1) : -INFINITY;
            s13 = has_q1 ? mask_s(s13, k1b, p1b, lo1, hi1) : -INFINITY;

            // In-register 4-lane row softmax (zero SMEM, 2 shuffles per row).
            float tm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1, 4));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2, 4));
            const float mn0 = fmaxf(m0, tm0);
            const float a0  = (m0 == -INFINITY) ? 0.0f : df_exp2(m0 - mn0);
            const float p00 = (s00 == -INFINITY) ? 0.0f : df_exp2(s00 - mn0);
            const float p01 = (s01 == -INFINITY) ? 0.0f : df_exp2(s01 - mn0);
            const float p10 = (s10 == -INFINITY) ? 0.0f : df_exp2(s10 - mn0);
            const float p11 = (s11 == -INFINITY) ? 0.0f : df_exp2(s11 - mn0);
            float ws0 = (p00 + p01) + (p10 + p11);
            ws0 += __shfl_xor_sync(0xffffffffu, ws0, 1, 4);
            ws0 += __shfl_xor_sync(0xffffffffu, ws0, 2, 4);
            l0 = fmaf(l0, a0, ws0);
            m0 = mn0;

            float tm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1, 4));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2, 4));
            const float mn1 = fmaxf(m1, tm1);
            const float a1  = (m1 == -INFINITY) ? 0.0f : df_exp2(m1 - mn1);
            const float p02 = (s02 == -INFINITY) ? 0.0f : df_exp2(s02 - mn1);
            const float p03 = (s03 == -INFINITY) ? 0.0f : df_exp2(s03 - mn1);
            const float p12 = (s12 == -INFINITY) ? 0.0f : df_exp2(s12 - mn1);
            const float p13 = (s13 == -INFINITY) ? 0.0f : df_exp2(s13 - mn1);
            float ws1 = (p02 + p03) + (p12 + p13);
            ws1 += __shfl_xor_sync(0xffffffffu, ws1, 1, 4);
            ws1 += __shfl_xor_sync(0xffffffffu, ws1, 2, 4);
            l1 = fmaf(l1, a1, ws1);
            m1 = mn1;

            // Pack P straight into m16n8k16 A-fragment layout (matches D-fragment layout exactly).
            const unsigned pa0 = df_pack_bf2(p00, p01);
            const unsigned pa1 = df_pack_bf2(p02, p03);
            const unsigned pa2 = df_pack_bf2(p10, p11);
            const unsigned pa3 = df_pack_bf2(p12, p13);

            const int vk = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int vd_sub = (lane >> 4) << 3;
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                o[2 * np][0] *= a0;     o[2 * np][1] *= a0;
                o[2 * np][2] *= a1;     o[2 * np][3] *= a1;
                o[2 * np + 1][0] *= a0; o[2 * np + 1][1] *= a0;
                o[2 * np + 1][2] *= a1; o[2 * np + 1][3] *= a1;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(sv + vk * kAttnSmemStride + np * 16 + vd_sub));
                mma_bf16(o[2 * np][0], o[2 * np][1], o[2 * np][2], o[2 * np][3],
                         pa0, pa1, pa2, pa3, b0, b1);
                mma_bf16(o[2 * np + 1][0], o[2 * np + 1][1], o[2 * np + 1][2], o[2 * np + 1][3],
                         pa0, pa1, pa2, pa3, b2, b3);
            }
        }
        __syncthreads();
    }

    if (has_q0) {
        float* p0 = out_ptr(q0);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(p0 + nt * 8 + 2 * c) = make_float2(o[nt][0], o[nt][1]);
        }
        if (c == 0) {
            p0[kDflashHeadDim]     = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2);
            p0[kDflashHeadDim + 1] = l0;
        }
    }
    if (has_q1) {
        float* p1 = out_ptr(q1);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(p1 + nt * 8 + 2 * c) = make_float2(o[nt][2], o[nt][3]);
        }
        if (c == 0) {
            p1[kDflashHeadDim]     = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2);
            p1[kDflashHeadDim + 1] = l1;
        }
    }
}

__launch_bounds__(128, 4) __global__
    void dflash_swa_merge_kernel(const float* __restrict__ split_ws,
                                 __nv_bfloat16* __restrict__ attn_out,
                                 std::int32_t num_splits = kDflashAttnSplits) {
    static_assert(kDflashAttnSplits == 32);
    __shared__ float s_w[kDflashAttnSplits];
    __shared__ unsigned s_active;
    __shared__ float s_inv_l;
    __shared__ float4 s_part[3][32];  // warps 1..3 reduce into warp 0

    const int qh    = static_cast<int>(blockIdx.x);       // 0..15
    const int q_idx = static_cast<int>(blockIdx.y);       // 0..B-1
    const int tid   = static_cast<int>(threadIdx.x);      // 0..127
    const int warp  = tid >> 5;                           // 0..3 (8 splits per warp)
    const int lane  = tid & 31;                           // 0..31 (4 dims per lane)

    pdl_trigger();
    pdl_wait();
    split_ws = pdl_coherent(split_ws);

    const float* base =
        split_ws + (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) * num_splits *
                       kDflashAttnSplitStride;

    if (warp == 0) {
        const bool valid_s = (lane < num_splits);
        const float* my_p  = base + (valid_s ? lane : 0) * kDflashAttnSplitStride;
        const float my_m   = valid_s ? my_p[kDflashHeadDim] : -INFINITY;
        const float my_l   = valid_s ? my_p[kDflashHeadDim + 1] : 0.0f;
        const float m_max  = warp_max(my_l > 0.0f ? my_m : -INFINITY);
        const float my_w   = (my_l > 0.0f) ? __expf(my_m - m_max) : 0.0f;
        const float l_tot  = df_warp_sum(my_l * my_w);
        const unsigned am  = __ballot_sync(0xffffffffu, my_l > 0.0f);
        s_w[lane]          = my_w;
        if (lane == 0) {
            s_active = am;
            s_inv_l  = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned m = (s_active >> (warp * 8)) & 0xffu;
    const int s0 = warp * 8;
    while (m) {
        const int bit = __ffs(m) - 1;
        m &= m - 1;
        const int s    = s0 + bit;
        const float w  = s_w[s];
        const float4 v = *reinterpret_cast<const float4*>(base + s * kDflashAttnSplitStride + lane * 4);
        acc0 = fmaf(v.x, w, acc0);
        acc1 = fmaf(v.y, w, acc1);
        acc2 = fmaf(v.z, w, acc2);
        acc3 = fmaf(v.w, w, acc3);
    }

    if (warp > 0) {
        s_part[warp - 1][lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float4 pv = s_part[p][lane];
            acc0 += pv.x;
            acc1 += pv.y;
            acc2 += pv.z;
            acc3 += pv.w;
        }
        const float inv_l = s_inv_l;
        uint2 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        ob[0]    = __float2bfloat16(acc0 * inv_l);
        ob[1]    = __float2bfloat16(acc1 * inv_l);
        ob[2]    = __float2bfloat16(acc2 * inv_l);
        ob[3]    = __float2bfloat16(acc3 * inv_l);
        *reinterpret_cast<uint2*>(
            attn_out + (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) * kDflashHeadDim +
            lane * 4) = ov;
    }
}

// ---------------------------------------------------------------------------
// 8. Exact 2-stage top-16 extraction via 32-lane descending bitonic merge

__device__ __forceinline__ unsigned long long warp_sort32_desc(unsigned long long v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

// Merge 16 incoming keys (held in lanes 0..15) into sorted top16 (held in lanes 0..15).
__device__ __forceinline__ unsigned long long warp_merge_top16(unsigned long long top16,
                                                               unsigned long long in16, int lane) {
    const unsigned long long from_lo = __shfl_xor_sync(0xffffffffu, in16, 16);
    const unsigned long long v       = (lane < 16) ? top16 : from_lo;
    return warp_sort32_desc(v, lane);
}

__launch_bounds__(256) __global__
    void dflash_topk16_stage1_kernel(const float* __restrict__ logits, std::int32_t vocab,
                                     std::int32_t num_tiles,
                                     unsigned long long* __restrict__ tile_ws) {
    const int tile = static_cast<int>(blockIdx.x);        // 0..num_tiles-1
    const int row  = static_cast<int>(blockIdx.y);        // 0..rows-1
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;

    pdl_trigger();
    pdl_wait();
    logits = pdl_coherent(logits);

    const float* row_ptr = logits + static_cast<std::int64_t>(row) * vocab;
    const int tile_len   = (((vocab + num_tiles - 1) / num_tiles) + 3) & ~3;
    const int t_begin    = tile * tile_len;
    const int t_end      = min(vocab, t_begin + tile_len);

    unsigned long long top16  = 0ull;  // lanes 0..15 hold sorted top-16
    unsigned long long thresh = 0ull;
    float thresh_f            = -INFINITY;

    const bool vec_ok =
        ((vocab & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u);
    if (vec_ok) {
        for (int base = t_begin + warp * 128; base < t_end; base += 1024) {
            const int v0      = base + lane * 4;
            const bool active = (v0 < t_end);
            const float4 fv   = active ? *reinterpret_cast<const float4*>(row_ptr + v0)
                                       : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const bool hit =
                active && ((thresh == 0ull) ||
                           !(fv.x < thresh_f && fv.y < thresh_f && fv.z < thresh_f &&
                             fv.w < thresh_f));
            if (__any_sync(0xffffffffu, hit)) {
                const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const unsigned long long key =
                        active ? score_id_order_key(vals[c], v0 + c) : 0ull;
                    const unsigned int bmask = __ballot_sync(0xffffffffu, key > thresh);
                    if (bmask != 0u) {
                        if (bmask & 0xFFFFu) top16 = warp_merge_top16(top16, key, lane);
                        const unsigned long long hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
                        const unsigned long long t2     = __shfl_sync(0xffffffffu, top16, 15);
                        if ((__ballot_sync(0xffffffffu, hi_key > t2) & 0xFFFFu) != 0u) {
                            top16 = warp_merge_top16(top16, hi_key, lane);
                        }
                        thresh   = __shfl_sync(0xffffffffu, top16, 15);
                        thresh_f = (thresh == 0ull) ? -INFINITY : score_from_order_key(thresh);
                    }
                }
            }
        }
    } else {
        for (int base = t_begin + warp * 32; base < t_end; base += 256) {
            const int v                  = base + lane;
            const unsigned long long key = (v < t_end) ? score_id_order_key(row_ptr[v], v) : 0ull;
            const unsigned int bmask     = __ballot_sync(0xffffffffu, key > thresh);
            if (bmask != 0u) {
                if (bmask & 0xFFFFu) top16 = warp_merge_top16(top16, key, lane);
                const unsigned long long hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
                const unsigned long long t2     = __shfl_sync(0xffffffffu, top16, 15);
                if ((__ballot_sync(0xffffffffu, hi_key > t2) & 0xFFFFu) != 0u) {
                    top16 = warp_merge_top16(top16, hi_key, lane);
                }
                thresh = __shfl_sync(0xffffffffu, top16, 15);
            }
        }
    }

    // Reduce 8 warps' top-16 into 1 tile top-16 in shared memory.
    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged                        = warp_merge_top16(merged, cand, lane);
        }
        if (lane < 16) {
            tile_ws[(static_cast<std::int64_t>(row) * num_tiles + tile) * kDflashSelectorTopK +
                    lane] = merged;
        }
    }
}

__launch_bounds__(256) __global__
    void dflash_topk16_stage2_kernel(const unsigned long long* __restrict__ tile_ws,
                                     std::int32_t num_tiles,
                                     const std::int32_t* __restrict__ id_map,
                                     const float* __restrict__ supp_logits,
                                     const std::int32_t* __restrict__ supp_ids,
                                     const std::int32_t* __restrict__ supp_count_dev,
                                     float* __restrict__ out_vals,
                                     std::int32_t* __restrict__ out_ids) {
    const int row  = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;

    pdl_trigger();
    pdl_wait();
    tile_ws        = pdl_coherent(tile_ws);
    supp_logits    = pdl_coherent(supp_logits);
    supp_ids       = pdl_coherent(supp_ids);
    supp_count_dev = pdl_coherent(supp_count_dev);

    const unsigned long long* row_tiles =
        tile_ws + static_cast<std::int64_t>(row) * num_tiles * kDflashSelectorTopK;

    unsigned long long top16 = 0ull;
    for (int t = warp; t < num_tiles; t += 8) {
        const unsigned long long cand =
            (lane < 16) ? row_tiles[t * kDflashSelectorTopK + lane] : 0ull;
        top16 = warp_merge_top16(top16, cand, lane);
    }

    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    unsigned long long merged = 0ull;
    if (warp == 0) {
        merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged                        = warp_merge_top16(merged, cand, lane);
        }
        if (id_map && lane < 16 && merged != 0ull) {
            const int local_id = id_from_order_key(merged);
            const float score  = score_from_order_key(merged);
            merged             = score_id_order_key(score, id_map[local_id]);
        }
        if (id_map) {
            // Re-sort in global token-id tie-break order in case id_map is non-monotonic.
            merged = warp_merge_top16(merged, 0ull, lane);
        }
    }

    if (supp_logits != nullptr && supp_ids != nullptr && supp_count_dev != nullptr) {
        const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
        if (n_supp > 0) {
            const float* srow          = supp_logits + static_cast<std::int64_t>(row) * kDflashMaxSupplement;
            unsigned long long stop16  = 0ull;
            for (int base = warp * 32; base < n_supp; base += 256) {
                const int j = base + lane;
                const unsigned long long key =
                    (j < n_supp) ? score_id_order_key(srow[j], supp_ids[j]) : 0ull;
                const unsigned long long thresh = __shfl_sync(0xffffffffu, stop16, 15);
                if (__any_sync(0xffffffffu, key > thresh)) {
                    const bool any_lo = (__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u;
                    if (any_lo) stop16 = warp_merge_top16(stop16, key, lane);
                    const unsigned long long hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
                    const unsigned long long thresh2 = __shfl_sync(0xffffffffu, stop16, 15);
                    const bool any_hi =
                        (__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u;
                    if (any_hi) stop16 = warp_merge_top16(stop16, hi_key, lane);
                }
            }
            __syncthreads();
            if (lane < 16) smem[warp][lane] = stop16;
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
                    merged                        = warp_merge_top16(merged, cand, lane);
                }
            }
        }
    }

    if (warp == 0 && lane < 16) {
        out_vals[row * kDflashSelectorTopK + lane] = score_from_order_key(merged);
        out_ids[row * kDflashSelectorTopK + lane]  = id_from_order_key(merged);
    }
}

// ---------------------------------------------------------------------------
// 8b. Supplement row scorer (<= 512 out-of-draft-vocab rows of full lm_head)

template <int MaxRows>
__launch_bounds__(128) __global__
    void dflash_score_supplement_fp8_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t rows,
                                            const std::uint8_t* __restrict__ lm_codes,
                                            const __nv_bfloat16* __restrict__ lm_scales,
                                            const std::int32_t* __restrict__ supp_ids,
                                            const std::int32_t* __restrict__ supp_count_dev,
                                            float* __restrict__ supp_logits) {
    const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int r      = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= n_supp) return;

    const int row_base   = static_cast<int>(blockIdx.y) * MaxRows;
    const int chunk_rows = min(MaxRows, rows - row_base);
    if (chunk_rows <= 0) return;

    const std::int32_t tok   = supp_ids[r];
    const std::uint8_t* wrow = lm_codes + static_cast<std::int64_t>(tok) * kDflashHidden;
    const float scale        = __bfloat162float(lm_scales[tok]);

    float acc[MaxRows];
#pragma unroll
    for (int s = 0; s < MaxRows; ++s) acc[s] = 0.0f;

    // K = 2048 = 4 chunks * 32 lanes * 16 elements/lane.
    for (int c = 0; c < 4; ++c) {
        const int col                = (c * 32 + lane) * 16;
        const uint4 wq               = *reinterpret_cast<const uint4*>(wrow + col);
        const std::uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8x2_e4m3 lo, hi;
            lo.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
            hi.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
            const float2 a = static_cast<float2>(lo);
            const float2 b = static_cast<float2>(hi);
            wf[4 * i + 0]  = a.x;
            wf[4 * i + 1]  = a.y;
            wf[4 * i + 2]  = b.x;
            wf[4 * i + 3]  = b.y;
        }
#pragma unroll
        for (int s = 0; s < MaxRows; ++s) {
            if (s < chunk_rows) {
                const __nv_bfloat16* xp =
                    x + static_cast<std::int64_t>(row_base + s) * kDflashHidden + col;
                const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
                const auto* xb0 = reinterpret_cast<const __nv_bfloat16*>(&xv0);
                const auto* xb1 = reinterpret_cast<const __nv_bfloat16*>(&xv1);
                float a         = acc[s];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], __bfloat162float(xb0[j]), a);
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[8 + j], __bfloat162float(xb1[j]), a);
                acc[s] = a;
            }
        }
    }

    static_assert(MaxRows == 7 || MaxRows == 8);
    const float s0 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
    const float s1 =
        warp_sum4(acc[4], acc[5], acc[6], (MaxRows == 8) ? acc[7] : 0.0f, lane);
    if ((lane & 7) == 0) {
        const int g = lane >> 3;  // 0..3
        if (g < chunk_rows) {
            supp_logits[static_cast<std::int64_t>(row_base + g) * kDflashMaxSupplement + r] =
                s0 * scale;
        }
        if (g < (MaxRows - 4) && (4 + g) < chunk_rows) {
            supp_logits[static_cast<std::int64_t>(row_base + 4 + g) * kDflashMaxSupplement + r] =
                s1 * scale;
        }
    }
}

__launch_bounds__(128) __global__
    void dflash_score_supplement_bf16_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t rows,
                                             const __nv_bfloat16* __restrict__ lm_weight,
                                             const std::int32_t* __restrict__ supp_ids,
                                             const std::int32_t* __restrict__ supp_count_dev,
                                             float* __restrict__ supp_logits) {
    const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int r      = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= n_supp) return;

    const int row_base   = static_cast<int>(blockIdx.y) * 8;
    const int row_end    = min(rows, row_base + 8);
    const std::int32_t tok    = supp_ids[r];
    const __nv_bfloat16* wrow = lm_weight + static_cast<std::int64_t>(tok) * kDflashHidden;
    for (int s = row_base; s < row_end; ++s) {
        const __nv_bfloat16* xrow = x + static_cast<std::int64_t>(s) * kDflashHidden;
        float acc                 = 0.0f;
        for (int col = lane * 8; col < kDflashHidden; col += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wrow + col);
            const uint4 xv = *reinterpret_cast<const uint4*>(xrow + col);
            const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        const float tot = df_warp_sum(acc);
        if (lane == 0) {
            supp_logits[static_cast<std::int64_t>(s) * kDflashMaxSupplement + r] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Lazy Sequential DFlash2 Candidate Selector Walk (1 CTA, 256 threads)

__launch_bounds__(256) __global__ void dflash_select_candidates_kernel(
    const float* __restrict__ topk_vals, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ g_proj, const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb, const std::int32_t* __restrict__ anchor_dev,
    const std::int32_t* __restrict__ frontier_dev, const std::uint32_t* __restrict__ seq_dev,
    const SamplingConfig* __restrict__ cfg_ptr, std::int32_t slots,
    std::int32_t* __restrict__ drafts_out, DraftDistribution* __restrict__ dists_out,
    std::int32_t slot_base) {
    static_assert(kDflashSelectorTopK == 16 && kDflashSelectorRank == 256);
    const int r    = static_cast<int>(threadIdx.x);
    const int warp = r >> 5;
    const int lane = r & 31;

    __shared__ alignas(16) float s_pg[kDflashSelectorRank];
    __shared__ float scores[kDflashSelectorTopK];
    __shared__ std::int32_t s_pred;
    __shared__ std::int32_t s_cids[kDflashSelectorTopK];

    const SamplingConfig cfg    = *cfg_ptr;
    const bool greedy           = !(cfg.temperature > 0.0f);
    const std::int32_t frontier = *frontier_dev;
    const std::uint32_t seq     = seq_dev ? *seq_dev : 0u;

    if (r == 0) s_pred = *anchor_dev;
    __syncthreads();

    for (int i = 0; i < slots; ++i) {
        const std::int32_t pred = s_pred;
        if (r < kDflashSelectorTopK) {
            s_cids[r] = topk_ids[i * kDflashSelectorTopK + r];
        }
        s_pg[r] = __bfloat162float(
                      pred_cb[static_cast<std::int64_t>(pred) * kDflashSelectorRank + r]) *
                  g_proj[i * kDflashSelectorRank + r];
        __syncthreads();

        const float4 pg0 = *reinterpret_cast<const float4*>(s_pg + lane * 8);
        const float4 pg1 = *reinterpret_cast<const float4*>(s_pg + lane * 8 + 4);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c            = warp * 2 + k;
            const std::int32_t cid = s_cids[c];
            const uint4 sv         = *reinterpret_cast<const uint4*>(
                succ_cb + static_cast<std::int64_t>(cid) * kDflashSelectorRank + lane * 8);
            const auto* sb  = reinterpret_cast<const __nv_bfloat162*>(&sv);
            const float2 f0 = __bfloat1622float2(sb[0]);
            const float2 f1 = __bfloat1622float2(sb[1]);
            const float2 f2 = __bfloat1622float2(sb[2]);
            const float2 f3 = __bfloat1622float2(sb[3]);
            float acc       = pg0.x * f0.x;
            acc             = fmaf(pg0.y, f0.y, acc);
            acc             = fmaf(pg0.z, f1.x, acc);
            acc             = fmaf(pg0.w, f1.y, acc);
            acc             = fmaf(pg1.x, f2.x, acc);
            acc             = fmaf(pg1.y, f2.y, acc);
            acc             = fmaf(pg1.z, f3.x, acc);
            acc             = fmaf(pg1.w, f3.y, acc);
            const float dot = df_warp_sum(acc);
            if (lane == 0) {
                scores[c] = topk_vals[i * kDflashSelectorTopK + c] + dot;
            }
        }
        __syncthreads();

        if (r == 0) {
            int best = 0;
            if (greedy) {
                float best_s = scores[0];
                for (int c = 1; c < kDflashSelectorTopK; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        best   = c;
                    }
                }
                if (dists_out) dists_out[i].n = 0;
            } else {
                const int slot = min(slot_base + i, 7);
                float probs[kDflashSelectorTopK];
                const float u =
                    sampling_uniform(cfg.seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                best = draft_shaped_sample<kDflashSelectorTopK>(
                    scores, cfg.temperature, cfg.draft_temp_scale[slot], cfg.draft_cut[slot], u,
                    probs);
                if (dists_out) {
                    dists_out[i].n = kDflashSelectorTopK;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        dists_out[i].ids[c]   = s_cids[c];
                        dists_out[i].probs[c] = probs[c];
                    }
                }
            }
            const std::int32_t chosen = s_cids[best];
            drafts_out[i]             = chosen;
            s_pred                    = chosen;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 10. Batched Multi-Sequence DFlash2 Kernels (num_seqs >= 1, block_size <= 8)

__global__ void dflash_context_kv_write_batched_kernel(
    const __nv_bfloat16* __restrict__ kv_raw, const __nv_bfloat16* __restrict__ k_norm_w,
    const std::int32_t* __restrict__ active_slots, const std::int32_t* __restrict__ pos0_dev,
    const std::int32_t* __restrict__ valid_count_dev, std::int32_t T_per_seq,
    std::int32_t ring_cap, std::int32_t ring_mask, float eps,
    __nv_bfloat16* __restrict__ k_ring_pool, __nv_bfloat16* __restrict__ v_ring_pool) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);  // 0,1 = K; 2,3 = V
    const int seq  = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x); // 0..63

    pdl_trigger();
    pdl_wait();
    kv_raw          = pdl_coherent(kv_raw);
    active_slots    = pdl_coherent(active_slots);
    pos0_dev        = pdl_coherent(pos0_dev);
    valid_count_dev = pdl_coherent(valid_count_dev);

    const std::int32_t slot_idx = active_slots != nullptr ? active_slots[seq] : seq;
    if (slot_idx < 0) return;
    if (valid_count_dev != nullptr && t >= valid_count_dev[seq]) return;
    const std::int32_t p0 = pos0_dev[seq];
    if (p0 < 0) return;

    const std::int32_t pos       = p0 + t;
    const std::int32_t ring_slot = pos & ring_mask;
    const std::int64_t ring_base =
        static_cast<std::int64_t>(slot_idx) * ring_cap * kDflashKvDim +
        static_cast<std::int64_t>(ring_slot) * kDflashKvDim;
    const __nv_bfloat16* row =
        kv_raw + (static_cast<std::int64_t>(seq) * T_per_seq + t) * (2 * kDflashKvDim);

    if (head >= kDflashKvHeads) {
        const int vh             = head - kDflashKvHeads;
        const __nv_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_ring_pool + ring_base + vh * kDflashHeadDim;
        dst[tid]                 = src[tid];
        dst[tid + 64]            = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const __nv_bfloat16* src = row + head * kDflashHeadDim;
    const float x0           = __bfloat162float(src[tid]);
    const float x1           = __bfloat162float(src[tid + 64]);
    const float ss           = warp_sum(x0 * x0 + x1 * x1);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(k_norm_w[tid]);
    const float n1 = x1 * rstd * __bfloat162float(k_norm_w[tid + 64]);
    float s, c;
    rope_sincos(pos, tid, s, c);

    __nv_bfloat16* dst = k_ring_pool + ring_base + head * kDflashHeadDim;
    dst[tid]           = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64]      = __float2bfloat16(n1 * c + n0 * s);
}

__global__ void dflash_context_kv_write_packed_kernel(
    const __nv_bfloat16* __restrict__ kv_raw, const __nv_bfloat16* __restrict__ k_norm_w,
    DflashPackedSeqTable table, std::int32_t ring_cap, std::int32_t ring_mask, float eps,
    __nv_bfloat16* __restrict__ k_ring_pool, __nv_bfloat16* __restrict__ v_ring_pool) {
    const int head = static_cast<int>(blockIdx.y);  // 0,1 = K; 2,3 = V
    const int seq  = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    if (seq >= table.num_seqs) return;
    const DflashPackedSeqDesc desc = table.seqs[seq];
    if (desc.active_slot < 0 || desc.start_pos < 0 || desc.length <= 0) return;

    const int t_start = desc.length > ring_cap ? (desc.length - ring_cap) : 0;
    const int t       = t_start + static_cast<int>(blockIdx.x);
    if (t >= desc.length) return;

    const std::int32_t pos       = desc.start_pos + t;
    const std::int32_t ring_slot = pos & ring_mask;
    const std::int64_t ring_base =
        static_cast<std::int64_t>(desc.active_slot) * ring_cap * kDflashKvDim +
        static_cast<std::int64_t>(ring_slot) * kDflashKvDim;
    const __nv_bfloat16* row =
        kv_raw + static_cast<std::int64_t>(desc.offset + t) * (2 * kDflashKvDim);

    if (head >= kDflashKvHeads) {
        const int vh             = head - kDflashKvHeads;
        const __nv_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_ring_pool + ring_base + vh * kDflashHeadDim;
        dst[tid]                 = src[tid];
        dst[tid + 64]            = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const __nv_bfloat16* src = row + head * kDflashHeadDim;
    const float x0           = __bfloat162float(src[tid]);
    const float x1           = __bfloat162float(src[tid + 64]);
    const float ss           = warp_sum(x0 * x0 + x1 * x1);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(k_norm_w[tid]);
    const float n1 = x1 * rstd * __bfloat162float(k_norm_w[tid + 64]);
    float s, c;
    rope_sincos(pos, tid, s, c);

    __nv_bfloat16* dst = k_ring_pool + ring_base + head * kDflashHeadDim;
    dst[tid]           = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64]      = __float2bfloat16(n1 * c + n0 * s);
}

__global__ void dflash_embed_block_batched_kernel(
    const __nv_bfloat16* __restrict__ embed_table, const std::int32_t* __restrict__ anchor_dev,
    std::int32_t mask_token_id, const __nv_bfloat16* __restrict__ ln0_w, std::int32_t block_size,
    float eps, __nv_bfloat16* __restrict__ x_out, __nv_bfloat16* __restrict__ norm0_out,
    const std::int32_t* __restrict__ pos0_dev, const std::int32_t* __restrict__ add_count_dev,
    std::int32_t* __restrict__ frontier_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int seq = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    pdl_trigger();
    const uint4 wv = reinterpret_cast<const uint4*>(ln0_w)[tid];
    pdl_wait();
    anchor_dev    = pdl_coherent(anchor_dev);
    pos0_dev      = pdl_coherent(pos0_dev);
    add_count_dev = pdl_coherent(add_count_dev);

    if (t == 0 && tid == 0 && frontier_out != nullptr) {
        const std::int32_t p0  = pos0_dev ? pos0_dev[seq] : 0;
        const std::int32_t add = add_count_dev ? add_count_dev[seq] : 0;
        frontier_out[seq]      = p0 >= 0 ? (p0 + add) : -1;
    }

    __shared__ float smem[8];
    const std::int32_t anc = anchor_dev[seq];
    const std::int32_t tok = (t == 0 && anc >= 0) ? anc : mask_token_id;
    const std::int64_t row = static_cast<std::int64_t>(seq) * block_size + t;

    const uint4 xv =
        reinterpret_cast<const uint4*>(embed_table + static_cast<std::int64_t>(tok) * kDflashHidden)[tid];
    reinterpret_cast<uint4*>(x_out + row * kDflashHidden)[tid] = xv;

    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(norm0_out + row * kDflashHidden)[tid] = ov;
}

__global__ void dflash_conv_prepare_batched_kernel(const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ proj_out,
                                                   const __nv_bfloat16* __restrict__ base_kernel,
                                                   std::int32_t block_size,
                                                   __nv_bfloat16* __restrict__ y_out) {
    const int t            = static_cast<int>(blockIdx.x);
    const int seq          = static_cast<int>(blockIdx.y);
    const int tid          = static_cast<int>(threadIdx.x);
    const int g            = tid >> 1;
    const std::int64_t row = static_cast<std::int64_t>(seq) * block_size + t;

    pdl_trigger();
    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 0 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 1 * kDflashHidden)[tid];
    pdl_wait();
    x        = pdl_coherent(x);
    proj_out = pdl_coherent(proj_out);

    const __nv_bfloat16* proj_row = proj_out + row * 512;
    const float d0                = __bfloat162float(proj_row[0 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[1 * kDflashConvGroups + g]);

    const uint4 x0v = reinterpret_cast<const uint4*>(x + row * kDflashHidden)[tid];
    const auto* b0  = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1  = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0  = reinterpret_cast<const __nv_bfloat16*>(&x0v);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(x + (row - 1) * kDflashHidden)[tid];
    }

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        ob[i] = __float2bfloat16(acc);
    }
    reinterpret_cast<uint4*>(y_out + row * kDflashHidden)[tid] = ov;
}

__global__ void dflash_conv_finish_add_rmsnorm_batched_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ norm_w, std::int32_t block_size,
    std::int32_t norm_start_row, std::int32_t norm_end_row, float eps,
    __nv_bfloat16* __restrict__ norm_out) {
    const int t            = static_cast<int>(blockIdx.x);
    const int seq          = static_cast<int>(blockIdx.y);
    const int tid          = static_cast<int>(threadIdx.x);
    const int g            = tid >> 1;
    const std::int64_t row = static_cast<std::int64_t>(seq) * block_size + t;
    __shared__ float smem[8];

    pdl_trigger();
    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 2 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 3 * kDflashHidden)[tid];
    pdl_wait();
    sub_out        = pdl_coherent(sub_out);
    proj_out       = pdl_coherent(proj_out);
    residual_inout = pdl_coherent(residual_inout);

    const __nv_bfloat16* proj_row = proj_out + row * 512;
    const float d0                = __bfloat162float(proj_row[2 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[3 * kDflashConvGroups + g]);

    const uint4 x0v = reinterpret_cast<const uint4*>(sub_out + row * kDflashHidden)[tid];
    const uint4 rv  = reinterpret_cast<const uint4*>(residual_inout + row * kDflashHidden)[tid];
    const auto* b0  = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1  = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0  = reinterpret_cast<const __nv_bfloat16*>(&x0v);
    const auto* rb  = reinterpret_cast<const __nv_bfloat16*>(&rv);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(sub_out + (row - 1) * kDflashHidden)[tid];
    }

    float svals[8];
    float ss = 0.0f;
    uint4 rnewv;
    auto* rnewb = reinterpret_cast<__nv_bfloat16*>(&rnewv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        const float conv_bf16  = __bfloat162float(__float2bfloat16(acc));
        const float sum        = conv_bf16 + __bfloat162float(rb[i]);
        const __nv_bfloat16 sb = __float2bfloat16(sum);
        rnewb[i]               = sb;
        svals[i]               = __bfloat162float(sb);
        ss += svals[i] * svals[i];
    }
    reinterpret_cast<uint4*>(residual_inout + row * kDflashHidden)[tid] = rnewv;

    if (norm_out == nullptr || norm_w == nullptr || t < norm_start_row || t >= norm_end_row) {
        return;
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    const uint4 wv   = reinterpret_cast<const uint4*>(norm_w)[tid];
    const auto* wb   = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 nov;
    auto* nob = reinterpret_cast<__nv_bfloat16*>(&nov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nob[i] = __float2bfloat16(svals[i] * rstd * __bfloat162float(wb[i]));
    }
    const std::int64_t norm_rows_per_seq = norm_end_row - norm_start_row;
    const std::int64_t out_row =
        static_cast<std::int64_t>(seq) * norm_rows_per_seq + (t - norm_start_row);
    reinterpret_cast<uint4*>(norm_out + out_row * kDflashHidden)[tid] = nov;
}

__global__ void dflash_qk_norm_rope_batched_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, const std::int32_t* __restrict__ frontier_dev,
    std::int32_t block_size, float eps, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out) {
    const int t            = static_cast<int>(blockIdx.x);
    const int head         = static_cast<int>(blockIdx.y);
    const int seq          = static_cast<int>(blockIdx.z);
    const int tid          = static_cast<int>(threadIdx.x);
    const std::int64_t row = static_cast<std::int64_t>(seq) * block_size + t;

    pdl_trigger();
    pdl_wait();
    qkv          = pdl_coherent(qkv);
    frontier_dev = pdl_coherent(frontier_dev);

    const __nv_bfloat16* qkv_row = qkv + row * (kDflashHidden + 2 * kDflashKvDim);

    if (head >= kDflashQHeads + kDflashKvHeads) {
        const int vh             = head - (kDflashQHeads + kDflashKvHeads);
        const __nv_bfloat16* src = qkv_row + kDflashHidden + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_out + row * kDflashKvDim + vh * kDflashHeadDim;
        dst[tid]                 = src[tid];
        dst[tid + 64]            = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const bool is_q          = head < kDflashQHeads;
    const __nv_bfloat16* src = is_q ? (qkv_row + head * kDflashHeadDim)
                                    : (qkv_row + kDflashHidden +
                                       (head - kDflashQHeads) * kDflashHeadDim);
    const __nv_bfloat16* nw  = is_q ? q_norm_w : k_norm_w;

    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 64]);
    const float ss = warp_sum(x0 * x0 + x1 * x1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(nw[tid]);
    const float n1 = x1 * rstd * __bfloat162float(nw[tid + 64]);
    float s, c;
    const std::int32_t frontier = max(0, frontier_dev[seq]);
    rope_sincos(frontier + t, tid, s, c);

    __nv_bfloat16* dst =
        is_q ? (q_out + row * kDflashHidden + head * kDflashHeadDim)
             : (k_out + row * kDflashKvDim + (head - kDflashQHeads) * kDflashHeadDim);
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

template <bool DirectOut>
__launch_bounds__(64, 4) __global__
    void dflash_swa_split_batched_kernel(
        const __nv_bfloat16* __restrict__ q_all, const __nv_bfloat16* __restrict__ k_block_all,
        const __nv_bfloat16* __restrict__ v_block_all,
        const __nv_bfloat16* __restrict__ k_ring_pool,
        const __nv_bfloat16* __restrict__ v_ring_pool,
        const std::int32_t* __restrict__ active_slots,
        const std::int32_t* __restrict__ frontier_dev, std::int32_t block_size,
        std::int32_t q_halves, std::int32_t num_splits, std::int32_t sliding_window,
        std::int32_t ring_cap, std::int32_t ring_mask, bool is_causal,
        float* __restrict__ split_ws_all, __nv_bfloat16* __restrict__ attn_out_all) {
    const int split_id = DirectOut ? 0 : static_cast<int>(blockIdx.x);
    const int kv_h     = static_cast<int>(blockIdx.y);
    const int seq      = static_cast<int>(blockIdx.z) / q_halves;
    const int q_half   = static_cast<int>(blockIdx.z) - seq * q_halves;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int c        = lane & 3;

    pdl_trigger();
    pdl_wait();
    q_all        = pdl_coherent(q_all);
    k_block_all  = pdl_coherent(k_block_all);
    v_block_all  = pdl_coherent(v_block_all);
    k_ring_pool  = pdl_coherent(k_ring_pool);
    v_ring_pool  = pdl_coherent(v_ring_pool);
    active_slots = pdl_coherent(active_slots);
    frontier_dev = pdl_coherent(frontier_dev);

    const int q_base = q_half * 4;
    if (q_base >= block_size) return;
    const int q0      = q_base + warp * 2;
    const int q1      = q0 + 1;
    const bool has_q0 = q0 < block_size;
    const bool has_q1 = q1 < block_size;
    const int qh      = kv_h * 8 + g;

    float* const split_ws =
        DirectOut ? nullptr
                  : (split_ws_all + static_cast<std::int64_t>(seq) * block_size * kDflashQHeads *
                                        num_splits * kDflashAttnSplitStride);
    auto out_ptr = [&](int qi) -> float* {
        return split_ws +
               ((static_cast<std::int64_t>(qi) * kDflashQHeads + qh) * num_splits + split_id) *
                   kDflashAttnSplitStride;
    };
    auto direct_zero = [&]() {
        if (has_q0) {
            auto* d0 = attn_out_all +
                       ((static_cast<std::int64_t>(seq) * block_size + q0) * kDflashQHeads + qh) *
                           kDflashHeadDim;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<unsigned*>(d0 + nt * 8 + 2 * c) = 0u;
            }
        }
        if (has_q1) {
            auto* d1 = attn_out_all +
                       ((static_cast<std::int64_t>(seq) * block_size + q1) * kDflashQHeads + qh) *
                           kDflashHeadDim;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<unsigned*>(d1 + nt * 8 + 2 * c) = 0u;
            }
        }
    };

    const std::int32_t slot_idx = active_slots != nullptr ? active_slots[seq] : seq;
    const std::int32_t frontier = slot_idx >= 0 ? frontier_dev[seq] : -1;
    if (slot_idx < 0 || frontier < 0) {
        if constexpr (DirectOut) {
            direct_zero();
        } else if (c == 0) {
            if (has_q0) {
                float* p0              = out_ptr(q0);
                p0[kDflashHeadDim]     = -INFINITY;
                p0[kDflashHeadDim + 1] = 0.0f;
            }
            if (has_q1) {
                float* p1              = out_ptr(q1);
                p1[kDflashHeadDim]     = -INFINITY;
                p1[kDflashHeadDim + 1] = 0.0f;
            }
        }
        return;
    }

    const std::int32_t lo_all  = max(0, frontier - (sliding_window - 1));
    const std::int32_t hi_all  = frontier + block_size - 1;
    const std::int32_t total_k = hi_all - lo_all + 1;
    const std::int32_t k_begin =
        DirectOut ? lo_all : (lo_all + split_id * ((total_k + num_splits - 1) / num_splits));
    const std::int32_t k_end =
        DirectOut ? (hi_all + 1)
                  : min(hi_all + 1, k_begin + ((total_k + num_splits - 1) / num_splits));

    if (k_begin >= k_end) {
        if constexpr (DirectOut) {
            direct_zero();
        } else if (c == 0) {
            if (has_q0) {
                float* p0              = out_ptr(q0);
                p0[kDflashHeadDim]     = -INFINITY;
                p0[kDflashHeadDim + 1] = 0.0f;
            }
            if (has_q1) {
                float* p1              = out_ptr(q1);
                p1[kDflashHeadDim]     = -INFINITY;
                p1[kDflashHeadDim + 1] = 0.0f;
            }
        }
        return;
    }

    const __nv_bfloat16* const q =
        q_all + static_cast<std::int64_t>(seq) * block_size * kDflashQHeads * kDflashHeadDim;
    const __nv_bfloat16* const k_block =
        k_block_all + static_cast<std::int64_t>(seq) * block_size * kDflashKvDim;
    const __nv_bfloat16* const v_block =
        v_block_all + static_cast<std::int64_t>(seq) * block_size * kDflashKvDim;
    const __nv_bfloat16* const k_ring =
        k_ring_pool + static_cast<std::int64_t>(slot_idx) * ring_cap * kDflashKvDim;
    const __nv_bfloat16* const v_ring =
        v_ring_pool + static_cast<std::int64_t>(slot_idx) * ring_cap * kDflashKvDim;

    unsigned qa[8][4];
    const auto* qp0 = has_q0
        ? reinterpret_cast<const unsigned*>(
              q + (static_cast<std::int64_t>(q0) * kDflashQHeads + qh) * kDflashHeadDim)
        : nullptr;
    const auto* qp1 = has_q1
        ? reinterpret_cast<const unsigned*>(
              q + (static_cast<std::int64_t>(q1) * kDflashQHeads + qh) * kDflashHeadDim)
        : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col = ks * 8 + c;
        qa[ks][0]     = has_q0 ? qp0[col] : 0u;
        qa[ks][1]     = has_q1 ? qp1[col] : 0u;
        qa[ks][2]     = has_q0 ? qp0[col + 4] : 0u;
        qa[ks][3]     = has_q1 ? qp1[col + 4] : 0u;
    }

    const std::int32_t pq0 = frontier + q0;
    const std::int32_t pq1 = frontier + q1;
    const std::int32_t lo0 = max(0, pq0 - (sliding_window - 1));
    const std::int32_t hi0 = is_causal ? pq0 : (frontier + block_size - 1);
    const std::int32_t lo1 = max(0, pq1 - (sliding_window - 1));
    const std::int32_t hi1 = is_causal ? pq1 : (frontier + block_size - 1);

    constexpr float kScaleLog2 = 0.08838834764831844f * 1.4426950408889634f;
    constexpr float kLn2       = 0.6931471805599453f;

    float o[16][4] = {};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ alignas(16) __nv_bfloat16 s_k[2][kAttnTileKeys * kAttnSmemStride];
    __shared__ alignas(16) __nv_bfloat16 s_v[2][kAttnTileKeys * kAttnSmemStride];

    const int load_r0  = tid >> 4;
    const int load_dim = (tid & 15) * 8;
    auto issue_tile = [&](int stage, std::int32_t p0) {
        const int count = min(kAttnTileKeys, k_end - p0);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int tk         = load_r0 + it * 4;
            const bool ok        = tk < count;
            const std::int32_t p = p0 + (ok ? tk : 0);
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            if (p < frontier) {
                const std::int32_t rslot = p & ring_mask;
                kp = k_ring + static_cast<std::int64_t>(rslot) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
                vp = v_ring + static_cast<std::int64_t>(rslot) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
            } else {
                const std::int32_t b = p - frontier;
                kp = k_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
                vp = v_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
            }
            df_cp_async16_z(s_k[stage] + tk * kAttnSmemStride + load_dim, kp, ok ? 16 : 0);
            df_cp_async16_z(s_v[stage] + tk * kAttnSmemStride + load_dim, vp, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int num_tiles = (k_end - k_begin + kAttnTileKeys - 1) / kAttnTileKeys;
    issue_tile(0, k_begin);
    for (int t = 0; t < num_tiles; ++t) {
        const int stage       = t & 1;
        const std::int32_t p0 = k_begin + t * kAttnTileKeys;
        if (t + 1 < num_tiles) {
            issue_tile(stage ^ 1, p0 + kAttnTileKeys);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (has_q0) {
            const __nv_bfloat16* sk = s_k[stage];
            const __nv_bfloat16* sv = s_v[stage];

            float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
            float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
            const int k_row = (lane & 7) + ((lane >> 4) << 3);
            const int k_sub = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + k_row * kAttnSmemStride + ks * 16 + k_sub));
                mma_bf16(s00, s01, s02, s03, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                mma_bf16(s10, s11, s12, s13, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
            }

            const int count = min(kAttnTileKeys, k_end - p0);
            const int k0a = 2 * c, k0b = 2 * c + 1;
            const int k1a = 8 + 2 * c, k1b = 9 + 2 * c;
            const int p0a = p0 + k0a, p0b = p0 + k0b;
            const int p1a = p0 + k1a, p1b = p0 + k1b;
            auto mask_s = [&](float v, int k_off, int pos, int lo, int hi) {
                return (k_off < count && pos >= lo && pos <= hi) ? (v * kScaleLog2) : -INFINITY;
            };
            s00 = mask_s(s00, k0a, p0a, lo0, hi0);
            s01 = mask_s(s01, k0b, p0b, lo0, hi0);
            s10 = mask_s(s10, k1a, p1a, lo0, hi0);
            s11 = mask_s(s11, k1b, p1b, lo0, hi0);
            s02 = has_q1 ? mask_s(s02, k0a, p0a, lo1, hi1) : -INFINITY;
            s03 = has_q1 ? mask_s(s03, k0b, p0b, lo1, hi1) : -INFINITY;
            s12 = has_q1 ? mask_s(s12, k1a, p1a, lo1, hi1) : -INFINITY;
            s13 = has_q1 ? mask_s(s13, k1b, p1b, lo1, hi1) : -INFINITY;

            float tm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1, 4));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2, 4));
            const float mn0 = fmaxf(m0, tm0);
            const float a0  = (m0 == -INFINITY) ? 0.0f : df_exp2(m0 - mn0);
            const float p00 = (s00 == -INFINITY) ? 0.0f : df_exp2(s00 - mn0);
            const float p01 = (s01 == -INFINITY) ? 0.0f : df_exp2(s01 - mn0);
            const float p10 = (s10 == -INFINITY) ? 0.0f : df_exp2(s10 - mn0);
            const float p11 = (s11 == -INFINITY) ? 0.0f : df_exp2(s11 - mn0);
            float ws0 = (p00 + p01) + (p10 + p11);
            ws0 += __shfl_xor_sync(0xffffffffu, ws0, 1, 4);
            ws0 += __shfl_xor_sync(0xffffffffu, ws0, 2, 4);
            l0 = fmaf(l0, a0, ws0);
            m0 = mn0;

            float tm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1, 4));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2, 4));
            const float mn1 = fmaxf(m1, tm1);
            const float a1  = (m1 == -INFINITY) ? 0.0f : df_exp2(m1 - mn1);
            const float p02 = (s02 == -INFINITY) ? 0.0f : df_exp2(s02 - mn1);
            const float p03 = (s03 == -INFINITY) ? 0.0f : df_exp2(s03 - mn1);
            const float p12 = (s12 == -INFINITY) ? 0.0f : df_exp2(s12 - mn1);
            const float p13 = (s13 == -INFINITY) ? 0.0f : df_exp2(s13 - mn1);
            float ws1 = (p02 + p03) + (p12 + p13);
            ws1 += __shfl_xor_sync(0xffffffffu, ws1, 1, 4);
            ws1 += __shfl_xor_sync(0xffffffffu, ws1, 2, 4);
            l1 = fmaf(l1, a1, ws1);
            m1 = mn1;

            const unsigned pa0 = df_pack_bf2(p00, p01);
            const unsigned pa1 = df_pack_bf2(p02, p03);
            const unsigned pa2 = df_pack_bf2(p10, p11);
            const unsigned pa3 = df_pack_bf2(p12, p13);

            const int vk     = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int vd_sub = (lane >> 4) << 3;
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                o[2 * np][0] *= a0;     o[2 * np][1] *= a0;
                o[2 * np][2] *= a1;     o[2 * np][3] *= a1;
                o[2 * np + 1][0] *= a0; o[2 * np + 1][1] *= a0;
                o[2 * np + 1][2] *= a1; o[2 * np + 1][3] *= a1;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(sv + vk * kAttnSmemStride + np * 16 + vd_sub));
                mma_bf16(o[2 * np][0], o[2 * np][1], o[2 * np][2], o[2 * np][3],
                         pa0, pa1, pa2, pa3, b0, b1);
                mma_bf16(o[2 * np + 1][0], o[2 * np + 1][1], o[2 * np + 1][2], o[2 * np + 1][3],
                         pa0, pa1, pa2, pa3, b2, b3);
            }
        }
        __syncthreads();
    }

    if constexpr (DirectOut) {
        if (has_q0) {
            const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            auto* d0 = attn_out_all +
                       ((static_cast<std::int64_t>(seq) * block_size + q0) * kDflashQHeads + qh) *
                           kDflashHeadDim;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<unsigned*>(d0 + nt * 8 + 2 * c) =
                    df_pack_bf2(o[nt][0] * inv_l0, o[nt][1] * inv_l0);
            }
        }
        if (has_q1) {
            const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            auto* d1 = attn_out_all +
                       ((static_cast<std::int64_t>(seq) * block_size + q1) * kDflashQHeads + qh) *
                           kDflashHeadDim;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<unsigned*>(d1 + nt * 8 + 2 * c) =
                    df_pack_bf2(o[nt][2] * inv_l1, o[nt][3] * inv_l1);
            }
        }
    } else {
        if (has_q0) {
            float* p0 = out_ptr(q0);
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(p0 + nt * 8 + 2 * c) = make_float2(o[nt][0], o[nt][1]);
            }
            if (c == 0) {
                p0[kDflashHeadDim]     = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2);
                p0[kDflashHeadDim + 1] = l0;
            }
        }
        if (has_q1) {
            float* p1 = out_ptr(q1);
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(p1 + nt * 8 + 2 * c) = make_float2(o[nt][2], o[nt][3]);
            }
            if (c == 0) {
                p1[kDflashHeadDim]     = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2);
                p1[kDflashHeadDim + 1] = l1;
            }
        }
    }
}

__launch_bounds__(256) __global__ void dflash_select_candidates_batched_kernel(
    const float* __restrict__ topk_vals_all, const std::int32_t* __restrict__ topk_ids_all,
    const float* __restrict__ g_proj_all, const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb, const std::int32_t* __restrict__ anchor_dev,
    const std::int32_t* __restrict__ frontier_dev, const std::uint32_t* __restrict__ seq_dev,
    const SamplingConfig* __restrict__ cfg_ptr, bool per_seq_config, std::int32_t slots,
    std::int32_t out_stride, std::int32_t* __restrict__ drafts_out_all,
    DraftDistribution* __restrict__ dists_out_all, std::int32_t slot_base) {
    static_assert(kDflashSelectorTopK == 16 && kDflashSelectorRank == 256);
    const int seq  = static_cast<int>(blockIdx.x);
    const int r    = static_cast<int>(threadIdx.x);
    const int warp = r >> 5;
    const int lane = r & 31;

    pdl_trigger();
    pdl_wait();
    topk_vals_all = pdl_coherent(topk_vals_all);
    topk_ids_all  = pdl_coherent(topk_ids_all);
    g_proj_all    = pdl_coherent(g_proj_all);
    anchor_dev    = pdl_coherent(anchor_dev);
    frontier_dev  = pdl_coherent(frontier_dev);
    seq_dev       = pdl_coherent(seq_dev);
    cfg_ptr       = pdl_coherent(cfg_ptr);

    const std::int64_t row_off   = static_cast<std::int64_t>(seq) * slots;
    const std::int64_t out_off   = static_cast<std::int64_t>(seq) * out_stride;
    const float* topk_vals       = topk_vals_all + row_off * kDflashSelectorTopK;
    const std::int32_t* topk_ids = topk_ids_all + row_off * kDflashSelectorTopK;
    const float* g_proj          = g_proj_all + row_off * kDflashSelectorRank;
    std::int32_t* drafts_out     = drafts_out_all + out_off;
    DraftDistribution* dists_out = dists_out_all ? (dists_out_all + out_off) : nullptr;

    const std::int32_t anc      = anchor_dev[seq];
    const std::int32_t frontier = frontier_dev[seq];
    if (anc < 0 || frontier < 0) {
        if (r == 0) {
            if (out_stride > slots) {
                for (int i = slots; i < out_stride; ++i) drafts_out[i] = 0;
            }
            if (dists_out != nullptr) {
                for (int i = 0; i < out_stride; ++i) dists_out[i].n = 0;
            }
        }
        return;
    }

    __shared__ alignas(16) float s_pg[kDflashSelectorRank];
    __shared__ float scores[kDflashSelectorTopK];
    __shared__ std::int32_t s_pred;
    __shared__ std::int32_t s_cids[kDflashSelectorTopK];

    const SamplingConfig cfg = per_seq_config ? cfg_ptr[seq] : cfg_ptr[0];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const std::uint32_t seqn = seq_dev ? seq_dev[seq] : 0u;

    if (r == 0) s_pred = anc;
    __syncthreads();

    for (int i = 0; i < slots; ++i) {
        const std::int32_t pred = s_pred;
        if (r < kDflashSelectorTopK) {
            s_cids[r] = topk_ids[i * kDflashSelectorTopK + r];
        }
        s_pg[r] = __bfloat162float(
                      pred_cb[static_cast<std::int64_t>(pred) * kDflashSelectorRank + r]) *
                  g_proj[i * kDflashSelectorRank + r];
        __syncthreads();

        const float4 pg0 = *reinterpret_cast<const float4*>(s_pg + lane * 8);
        const float4 pg1 = *reinterpret_cast<const float4*>(s_pg + lane * 8 + 4);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c            = warp * 2 + k;
            const std::int32_t cid = s_cids[c];
            const uint4 sv         = *reinterpret_cast<const uint4*>(
                succ_cb + static_cast<std::int64_t>(cid) * kDflashSelectorRank + lane * 8);
            const auto* sb  = reinterpret_cast<const __nv_bfloat162*>(&sv);
            const float2 f0 = __bfloat1622float2(sb[0]);
            const float2 f1 = __bfloat1622float2(sb[1]);
            const float2 f2 = __bfloat1622float2(sb[2]);
            const float2 f3 = __bfloat1622float2(sb[3]);
            float acc       = pg0.x * f0.x;
            acc             = fmaf(pg0.y, f0.y, acc);
            acc             = fmaf(pg0.z, f1.x, acc);
            acc             = fmaf(pg0.w, f1.y, acc);
            acc             = fmaf(pg1.x, f2.x, acc);
            acc             = fmaf(pg1.y, f2.y, acc);
            acc             = fmaf(pg1.z, f3.x, acc);
            acc             = fmaf(pg1.w, f3.y, acc);
            const float dot = df_warp_sum(acc);
            if (lane == 0) {
                scores[c] = topk_vals[i * kDflashSelectorTopK + c] + dot;
            }
        }
        __syncthreads();

        if (r == 0) {
            int best = 0;
            if (greedy) {
                float best_s = scores[0];
                for (int c = 1; c < kDflashSelectorTopK; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        best   = c;
                    }
                }
                if (dists_out) dists_out[i].n = 0;
            } else {
                const int slot = min(slot_base + i, 7);
                float probs[kDflashSelectorTopK];
                const float u =
                    sampling_uniform(cfg.seed, frontier + 1 + i, kSamplePurposeDraft, seqn);
                best = draft_shaped_sample<kDflashSelectorTopK>(
                    scores, cfg.temperature, cfg.draft_temp_scale[slot], cfg.draft_cut[slot], u,
                    probs);
                if (dists_out) {
                    dists_out[i].n = kDflashSelectorTopK;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        dists_out[i].ids[c]   = s_cids[c];
                        dists_out[i].probs[c] = probs[c];
                    }
                }
            }
            const std::int32_t chosen = s_cids[best];
            drafts_out[i]             = chosen;
            s_pred                    = chosen;
        }
        __syncthreads();
    }

    if (r == 0 && out_stride > slots) {
        for (int i = slots; i < out_stride; ++i) {
            drafts_out[i] = 0;
            if (dists_out != nullptr) dists_out[i].n = 0;
        }
    }
}

__device__ __forceinline__ void tree_softmax_shaped(const float* scores, float temp, float cut,
                                                    float* probs) {
    float max_s = scores[0];
    for (int c = 1; c < kDflashSelectorTopK; ++c) max_s = fmaxf(max_s, scores[c]);
    const float inv_t = 1.0f / fmaxf(temp, 1e-4f);
    float z           = 0.0f;
    for (int c = 0; c < kDflashSelectorTopK; ++c) {
        probs[c] = expf((scores[c] - max_s) * inv_t);
        z += probs[c];
    }
    const float inv_z = 1.0f / fmaxf(z, 1e-30f);
    for (int c = 0; c < kDflashSelectorTopK; ++c) probs[c] *= inv_z;
    if (cut < 1.0f) {
        bool keep[kDflashSelectorTopK] = {};
        float mass                     = 0.0f;
        for (int k = 0; k < kDflashSelectorTopK && mass < cut; ++k) {
            int best = -1;
            for (int c = 0; c < kDflashSelectorTopK; ++c) {
                if (!keep[c] && (best < 0 || probs[c] > probs[best])) best = c;
            }
            if (best < 0) break;
            keep[best] = true;
            mass += probs[best];
        }
        const float inv_m = 1.0f / fmaxf(mass, 1e-30f);
        for (int c = 0; c < kDflashSelectorTopK; ++c) probs[c] = keep[c] ? (probs[c] * inv_m) : 0.0f;
    }
}

__launch_bounds__(256) __global__ void dflash_select_tree_kernel(
    const float* __restrict__ topk_vals_all, const std::int32_t* __restrict__ topk_ids_all,
    const float* __restrict__ g_proj_all, const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb, const std::int32_t* __restrict__ anchor_dev,
    const std::int32_t* __restrict__ frontier_dev, const std::uint32_t* __restrict__ seq_dev,
    const SamplingConfig* __restrict__ cfg_ptr, bool per_seq_config, std::int32_t slots,
    std::int32_t max_nodes, float greedy_tree_temp, float sampled_temp_scale_override,
    float sampled_cut_override, SpecTreeDesc* __restrict__ trees_out_all,
    DraftDistribution* __restrict__ node_dists_out_all,
    std::int32_t* __restrict__ spine_drafts_out_all) {
    static_assert(kDflashSelectorTopK == 16 && kDflashSelectorRank == 256);
    const int seq  = static_cast<int>(blockIdx.x);
    const int r    = static_cast<int>(threadIdx.x);
    const int warp = r >> 5;
    const int lane = r & 31;

    const std::int64_t row_off    = static_cast<std::int64_t>(seq) * slots;
    const float* topk_vals        = topk_vals_all + row_off * kDflashSelectorTopK;
    const std::int32_t* topk_ids  = topk_ids_all + row_off * kDflashSelectorTopK;
    const float* g_proj           = g_proj_all + row_off * kDflashSelectorRank;
    SpecTreeDesc* tree_out        = trees_out_all + seq;
    DraftDistribution* node_dists = node_dists_out_all
                                        ? (node_dists_out_all +
                                           static_cast<std::int64_t>(seq) * kSpecTreeMaxNodes)
                                        : nullptr;
    std::int32_t* spine_drafts =
        spine_drafts_out_all ? (spine_drafts_out_all + static_cast<std::int64_t>(seq) * kDflashDraftSlots)
                             : nullptr;

    __shared__ SpecTreeDesc s_tree;
    __shared__ alignas(16) float s_pg[kDflashSelectorRank];
    __shared__ float s_scores[kDflashSelectorTopK];
    __shared__ std::int32_t s_cids[kDflashSelectorTopK];
    __shared__ float s_q_base[kSpecTreeMaxNodes][kDflashSelectorTopK];
    __shared__ float s_q_rem[kSpecTreeMaxNodes][kDflashSelectorTopK];
    __shared__ std::int32_t s_cand_ids[kSpecTreeMaxNodes][kDflashSelectorTopK];
    __shared__ float s_reach[kSpecTreeMaxNodes];
    __shared__ float s_reject_prob[kSpecTreeMaxNodes];
    __shared__ std::int32_t s_expanded[kSpecTreeMaxNodes];
    __shared__ std::int32_t s_expand_node;
    __shared__ std::int32_t s_expand_slot;
    __shared__ std::int32_t s_expand_pred;

    const std::int32_t anc      = anchor_dev[seq];
    const std::int32_t frontier = frontier_dev[seq];
    const SamplingConfig cfg    = per_seq_config ? cfg_ptr[seq] : cfg_ptr[0];
    const bool greedy           = !(cfg.temperature > 0.0f);
    const std::uint32_t seqn    = seq_dev ? seq_dev[seq] : 0u;

    if (anc < 0 || frontier < 0) {
        if (r == 0) {
            spec_tree_init_root(s_tree, 0);
            if (node_dists != nullptr) {
                for (int u = 0; u < kSpecTreeMaxNodes; ++u) node_dists[u].n = 0;
            }
            if (spine_drafts != nullptr) {
                for (int i = 0; i < kDflashDraftSlots; ++i) spine_drafts[i] = 0;
            }
        }
        __syncthreads();
        const int words = static_cast<int>(sizeof(SpecTreeDesc) / sizeof(std::uint32_t));
        auto* dst_w     = reinterpret_cast<std::uint32_t*>(tree_out);
        const auto* src_w = reinterpret_cast<const std::uint32_t*>(&s_tree);
        for (int i = r; i < words; i += 256) dst_w[i] = src_w[i];
        return;
    }

    int eff_max_nodes = max_nodes;
    if (eff_max_nodes < 1) eff_max_nodes = 1;
    if (eff_max_nodes > kSpecTreeMaxNodes) eff_max_nodes = kSpecTreeMaxNodes;
    int eff_slots = slots;
    if (eff_slots < 0) eff_slots = 0;
    if (eff_slots > kDflashDraftSlots) eff_slots = kDflashDraftSlots;

    if (r == 0) {
        spec_tree_init_root(s_tree, anc);
        for (int u = 0; u < kSpecTreeMaxNodes; ++u) {
            s_reach[u]       = 0.0f;
            s_reject_prob[u] = 1.0f;
            s_expanded[u]    = 0;
            if (node_dists != nullptr) node_dists[u].n = 0;
        }
        s_reach[0]       = 1.0f;
        s_reject_prob[0] = 1.0f;
        if (eff_max_nodes > 1 && eff_slots > 0) {
            s_expand_node = 0;
            s_expand_slot = 0;
            s_expand_pred = anc;
        } else {
            s_expand_node = -1;
        }
    }
    __syncthreads();

    while (s_expand_node >= 0) {
        const int u          = s_expand_node;
        const int slot       = s_expand_slot;
        const std::int32_t pred = s_expand_pred;

        if (r < kDflashSelectorTopK) {
            s_cids[r] = topk_ids[slot * kDflashSelectorTopK + r];
        }
        s_pg[r] = __bfloat162float(
                      pred_cb[static_cast<std::int64_t>(pred) * kDflashSelectorRank + r]) *
                  g_proj[slot * kDflashSelectorRank + r];
        __syncthreads();

        const float4 pg0 = *reinterpret_cast<const float4*>(s_pg + lane * 8);
        const float4 pg1 = *reinterpret_cast<const float4*>(s_pg + lane * 8 + 4);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c            = warp * 2 + k;
            const std::int32_t cid = s_cids[c];
            const uint4 sv         = *reinterpret_cast<const uint4*>(
                succ_cb + static_cast<std::int64_t>(cid) * kDflashSelectorRank + lane * 8);
            const auto* sb  = reinterpret_cast<const __nv_bfloat162*>(&sv);
            const float2 f0 = __bfloat1622float2(sb[0]);
            const float2 f1 = __bfloat1622float2(sb[1]);
            const float2 f2 = __bfloat1622float2(sb[2]);
            const float2 f3 = __bfloat1622float2(sb[3]);
            float acc       = pg0.x * f0.x;
            acc             = fmaf(pg0.y, f0.y, acc);
            acc             = fmaf(pg0.z, f1.x, acc);
            acc             = fmaf(pg0.w, f1.y, acc);
            acc             = fmaf(pg1.x, f2.x, acc);
            acc             = fmaf(pg1.y, f2.y, acc);
            acc             = fmaf(pg1.z, f3.x, acc);
            acc             = fmaf(pg1.w, f3.y, acc);
            const float dot = df_warp_sum(acc);
            if (lane == 0) {
                s_scores[c] = topk_vals[slot * kDflashSelectorTopK + c] + dot;
            }
        }
        __syncthreads();

        if (r == 0) {
            float probs[kDflashSelectorTopK];
            if (greedy) {
                tree_softmax_shaped(s_scores, greedy_tree_temp, 1.0f, probs);
                s_tree.dist_slot[u] = -1;
            } else {
                const int s_clamped = min(slot, 7);
                const float scale = (sampled_temp_scale_override > 0.0f)
                                        ? sampled_temp_scale_override
                                        : cfg.draft_temp_scale[s_clamped];
                const float cut   = (sampled_cut_override > 0.0f)
                                        ? sampled_cut_override
                                        : cfg.draft_cut[s_clamped];
                tree_softmax_shaped(s_scores, cfg.temperature * scale, cut, probs);
                if (node_dists != nullptr) {
                    node_dists[u].n = kDflashSelectorTopK;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        node_dists[u].ids[c]   = s_cids[c];
                        node_dists[u].probs[c] = probs[c];
                    }
                    s_tree.dist_slot[u] = static_cast<std::int8_t>(u);
                } else {
                    s_tree.dist_slot[u] = -1;
                }
            }
            for (int c = 0; c < kDflashSelectorTopK; ++c) {
                s_cand_ids[u][c] = s_cids[c];
                s_q_base[u][c]   = probs[c];
                s_q_rem[u][c]    = probs[c];
            }
            s_expanded[u] = 1;
            s_expand_node = -1;

            // Greedily add highest-priority child(ren) until budget is met or a new internal node
            // needs parallel bilinear expansion.
            while (s_tree.num_nodes < eff_max_nodes) {
                int best_p          = -1;
                float best_prio     = 0.0f;
                float best_alpha_m  = 0.0f;
                for (int v = 0; v < s_tree.num_nodes; ++v) {
                    if (!s_expanded[v]) continue;
                    if (s_tree.depth[v] >= eff_slots) continue;
                    if (s_tree.num_children[v] >= kSpecTreeMaxChildren) continue;
                    float delta   = 0.0f;
                    float alpha_m = 0.0f;
                    if (greedy) {
                        for (int c = 0; c < kDflashSelectorTopK; ++c) {
                            if (s_q_rem[v][c] > delta) delta = s_q_rem[v][c];
                        }
                        alpha_m = delta;
                    } else {
                        // Strictly causal without-replacement SpecInfer priority (never peeks at
                        // next draw): estimates Leviathan acceptance from Herfindahl concentration
                        // H(q_rem / rem_mass) and discounts fallback siblings by s_reject_prob[v].
                        float rem_mass = 0.0f;
                        float rem_sq   = 0.0f;
                        for (int c = 0; c < kDflashSelectorTopK; ++c) {
                            const float qv = s_q_rem[v][c];
                            if (qv > 0.0f) {
                                rem_mass += qv;
                                rem_sq += qv * qv;
                            }
                        }
                        if (rem_mass > 1e-4f) {
                            const float h_rem = rem_sq / (rem_mass * rem_mass);
                            float a = 0.15f + 0.75f * sqrtf(h_rem);
                            if (a < 0.25f) a = 0.25f;
                            if (a > 0.94f) a = 0.94f;
                            if (s_tree.num_children[v] > 0) {
                                a = fminf(0.52f, rem_mass * a);
                            }
                            alpha_m = a;
                            delta   = s_reject_prob[v] * alpha_m;
                        }
                    }
                    const float prio = s_reach[v] * delta;
                    if (prio > best_prio) {
                        best_prio    = prio;
                        best_p       = v;
                        best_alpha_m = alpha_m;
                    }
                }
                if (best_p < 0 || best_prio <= 1e-7f) break;

                // Commit to adding 1 child to best_p and draw its token.
                int chosen_c = -1;
                if (greedy) {
                    float best_q = -1.0f;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        if (s_q_rem[best_p][c] > best_q) {
                            best_q   = s_q_rem[best_p][c];
                            chosen_c = c;
                        }
                    }
                } else {
                    float rem_mass = 0.0f;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) rem_mass += s_q_rem[best_p][c];
                    const std::uint32_t mix_seq =
                        seqn ^ (static_cast<std::uint32_t>(best_p) * 2654435761u +
                                static_cast<std::uint32_t>(s_tree.num_children[best_p]) * 40503u);
                    const float u_rand = sampling_uniform(
                        cfg.seed, frontier + 1 + s_tree.depth[best_p], kSamplePurposeDraft, mix_seq);
                    const float goal = u_rand * rem_mass;
                    float cdf        = 0.0f;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        if (!(s_q_rem[best_p][c] > 0.0f)) continue;
                        chosen_c = c;
                        cdf += s_q_rem[best_p][c];
                        if (goal < cdf) break;
                    }
                }
                if (chosen_c < 0) break;

                const float chosen_q       = s_q_base[best_p][chosen_c];
                const std::int32_t tok_id  = s_cand_ids[best_p][chosen_c];
                s_q_rem[best_p][chosen_c]  = 0.0f;  // without replacement

                const int nid = s_tree.num_nodes++;
                s_tree.tokens[nid] = tok_id;
                s_tree.parent[nid] = best_p;
                s_tree.depth[nid]  = s_tree.depth[best_p] + 1;
                const int ci       = s_tree.num_children[best_p]++;
                s_tree.children[best_p][ci]            = nid;
                s_tree.child_is_point_mass[best_p][ci] = greedy ? 1u : 0u;
                s_tree.dist_slot[nid]                  = -1;
                if (greedy) {
                    s_reach[nid] = s_reach[best_p] * chosen_q;
                } else {
                    s_reach[nid] = best_prio;
                    s_reject_prob[best_p] *= (1.0f - best_alpha_m);
                }
                s_reject_prob[nid] = 1.0f;

                const float gain_add         = greedy ? s_reach[nid] : best_prio;
                s_tree.expected_gain[nid]    = s_tree.expected_gain[nid - 1] + gain_add;
                for (int m = nid + 1; m < kSpecTreeMaxNodes; ++m) {
                    s_tree.expected_gain[m] = s_tree.expected_gain[nid];
                }

                if (s_tree.num_nodes < eff_max_nodes && s_tree.depth[nid] < eff_slots) {
                    s_expand_node = nid;
                    s_expand_slot = s_tree.depth[nid];
                    s_expand_pred = tok_id;
                    break;
                }
            }
        }
        __syncthreads();
    }

    if (r == 0) {
        spec_tree_finalize(s_tree);
        if (spine_drafts != nullptr) {
            int cur = 0;
            for (int i = 0; i < kDflashDraftSlots; ++i) {
                if (s_tree.num_children[cur] > 0) {
                    cur             = s_tree.children[cur][0];
                    spine_drafts[i] = s_tree.tokens[cur];
                } else {
                    spine_drafts[i] = 0;
                }
            }
        }
    }
    __syncthreads();

    const int words   = static_cast<int>(sizeof(SpecTreeDesc) / sizeof(std::uint32_t));
    auto* dst_w       = reinterpret_cast<std::uint32_t*>(tree_out);
    const auto* src_w = reinterpret_cast<const std::uint32_t*>(&s_tree);
    for (int i = r; i < words; i += 256) dst_w[i] = src_w[i];
}

}  // namespace

void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream) {
    const std::int32_t count = T - row_offset;
    if (count <= 0) return;
    dflash_capture_tap_kernel<<<dim3(unsigned(count)), 256, 0, stream>>>(mix, row_offset, slot,
                                                                         feat_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(dflash_rmsnorm_bf16_kernel, dim3(unsigned(T)), dim3(256), 0, stream, x, w,
                          eps, out));
}

void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                             cudaStream_t stream) {
    if (T <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write: ring_cap must be power of 2");
    }
    dflash_context_kv_write_kernel<<<dim3(unsigned(T), 2 * kDflashKvHeads), 64, 0, stream>>>(
        kv_raw, k_norm_w, pos0_dev, valid_count_dev, pos0_host, ring_cap - 1, eps, k_ring, v_ring);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, cudaStream_t stream) {
    dflash_embed_block_kernel<<<dim3(unsigned(B)), 256, 0, stream>>>(
        embed_table, anchor_dev, mask_token_id, ln0_w, eps, x_out, norm0_out, pos0_dev,
        add_count_dev, frontier_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream) {
    dflash_conv_prepare_kernel<<<dim3(unsigned(B)), 256, 0, stream>>>(x, proj_out, base_kernel,
                                                                      y_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream) {
    dflash_conv_finish_add_rmsnorm_kernel<<<dim3(unsigned(B)), 256, 0, stream>>>(
        sub_out, proj_out, base_kernel, residual_inout, norm_w, norm_start_row, eps, norm_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream) {
    dflash_qk_norm_rope_kernel<<<dim3(unsigned(B), kDflashQHeads + 2 * kDflashKvHeads), 64, 0,
                                 stream>>>(qkv, q_norm_w, k_norm_w, frontier_dev, eps, q_out,
                                           k_out, v_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream) {
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_swa_attention: ring_cap must be power of 2");
    }
    dflash_swa_split_kernel<<<dim3(kDflashAttnSplits, kDflashKvHeads, 2), 64, 0, stream>>>(
        q, k_block, v_block, k_ring, v_ring, frontier_dev, B, sliding_window, ring_cap - 1,
        is_causal, split_ws);
    CUDA_CHECK(cudaGetLastError());
    dflash_swa_merge_kernel<<<dim3(kDflashQHeads, unsigned(B)), 128, 0, stream>>>(split_ws,
                                                                                 attn_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);  // 128 CTAs x 4 warps = 512
    if (rows <= 7) {
        dflash_score_supplement_fp8_kernel<7><<<dim3(kBlocks, 1u), 128, 0, stream>>>(
            x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev, supp_logits);
    } else {
        const unsigned y_blocks = static_cast<unsigned>((rows + 7) / 8);
        dflash_score_supplement_fp8_kernel<8><<<dim3(kBlocks, y_blocks), 128, 0, stream>>>(
            x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev, supp_logits);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_score_supplement_bf16(const __nv_bfloat16* x, std::int32_t rows,
                                  const __nv_bfloat16* lm_weight, const std::int32_t* supp_ids,
                                  const std::int32_t* supp_count_dev, float* supp_logits,
                                  cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);
    const unsigned y_blocks    = static_cast<unsigned>((rows + 7) / 8);
    dflash_score_supplement_bf16_kernel<<<dim3(kBlocks, y_blocks), 128, 0, stream>>>(
        x, rows, lm_weight, supp_ids, supp_count_dev, supp_logits);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, cudaStream_t stream, const float* supp_logits,
                   const std::int32_t* supp_ids, const std::int32_t* supp_count_dev) {
    if (rows <= 0 || vocab <= 0) return;
    const std::int32_t by_rows = (256 + rows - 1) / rows;
    const std::int32_t min_t   = (vocab >= 131072) ? 16 : 4;
    const std::int32_t max_v   = (vocab + 255) / 256;
    std::int32_t num_tiles     = by_rows < min_t ? min_t : by_rows;
    if (num_tiles > kDflashTopkTiles) num_tiles = kDflashTopkTiles;
    if (num_tiles > max_v) num_tiles = max_v;
    if (num_tiles < 1) num_tiles = 1;
    CUDA_CHECK(pdl_launch(dflash_topk16_stage1_kernel, dim3(unsigned(num_tiles), unsigned(rows)),
                          dim3(256), 0, stream, logits, vocab, num_tiles, tile_ws));
    CUDA_CHECK(pdl_launch(dflash_topk16_stage2_kernel, dim3(unsigned(rows)), dim3(256), 0, stream,
                          tile_ws, num_tiles, id_map, supp_logits, supp_ids, supp_count_dev,
                          out_vals, out_ids));
}

void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream, std::int32_t slot_base) {
    dflash_select_candidates_kernel<<<1, 256, 0, stream>>>(
        topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, config,
        slots, drafts_out, dists_out, slot_base);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_context_kv_write_batched(
    const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
    const std::int32_t* active_slots, const std::int32_t* pos0_dev,
    const std::int32_t* valid_count_dev, std::int32_t num_seqs, std::int32_t T_per_seq,
    std::int32_t ring_cap, float eps, __nv_bfloat16* k_ring_pool, __nv_bfloat16* v_ring_pool,
    cudaStream_t stream) {
    if (num_seqs <= 0 || T_per_seq <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write_batched: ring_cap must be power of 2");
    }
    CUDA_CHECK(pdl_launch(dflash_context_kv_write_batched_kernel,
                          dim3(unsigned(T_per_seq), 2 * kDflashKvHeads, unsigned(num_seqs)),
                          dim3(64), 0, stream, kv_raw, k_norm_w, active_slots, pos0_dev,
                          valid_count_dev, T_per_seq, ring_cap, ring_cap - 1, eps, k_ring_pool,
                          v_ring_pool));
}

void dflash_embed_block_batched(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                                std::int32_t mask_token_id, const __nv_bfloat16* ln0_w,
                                std::int32_t num_seqs, std::int32_t block_size, float eps,
                                __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                                const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                                std::int32_t* frontier_out, cudaStream_t stream) {
    if (num_seqs <= 0 || block_size <= 0) return;
    CUDA_CHECK(pdl_launch(dflash_embed_block_batched_kernel,
                          dim3(unsigned(block_size), unsigned(num_seqs)), dim3(256), 0, stream,
                          embed_table, anchor_dev, mask_token_id, ln0_w, block_size, eps, x_out,
                          norm0_out, pos0_dev, add_count_dev, frontier_out));
}

void dflash_conv_prepare_batched(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                                 const __nv_bfloat16* base_kernel, std::int32_t num_seqs,
                                 std::int32_t block_size, __nv_bfloat16* y_out,
                                 cudaStream_t stream) {
    if (num_seqs <= 0 || block_size <= 0) return;
    CUDA_CHECK(pdl_launch(dflash_conv_prepare_batched_kernel,
                          dim3(unsigned(block_size), unsigned(num_seqs)), dim3(256), 0, stream, x,
                          proj_out, base_kernel, block_size, y_out));
}

void dflash_conv_finish_add_rmsnorm_batched(
    const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
    const __nv_bfloat16* base_kernel, __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
    std::int32_t num_seqs, std::int32_t block_size, std::int32_t norm_start_row, float eps,
    __nv_bfloat16* norm_out, cudaStream_t stream, std::int32_t norm_end_row) {
    if (num_seqs <= 0 || block_size <= 0) return;
    const std::int32_t end_row =
        (norm_end_row > 0 && norm_end_row <= block_size) ? norm_end_row : block_size;
    CUDA_CHECK(pdl_launch(dflash_conv_finish_add_rmsnorm_batched_kernel,
                          dim3(unsigned(block_size), unsigned(num_seqs)), dim3(256), 0, stream,
                          sub_out, proj_out, base_kernel, residual_inout, norm_w, block_size,
                          norm_start_row, end_row, eps, norm_out));
}

void dflash_qk_norm_rope_batched(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                 const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                                 std::int32_t num_seqs, std::int32_t block_size, float eps,
                                 __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                                 cudaStream_t stream) {
    if (num_seqs <= 0 || block_size <= 0) return;
    CUDA_CHECK(pdl_launch(
        dflash_qk_norm_rope_batched_kernel,
        dim3(unsigned(block_size), kDflashQHeads + 2 * kDflashKvHeads, unsigned(num_seqs)),
        dim3(64), 0, stream, qkv, q_norm_w, k_norm_w, frontier_dev, block_size, eps, q_out, k_out,
        v_out));
}

void dflash_swa_attention_batched(
    const __nv_bfloat16* q, const __nv_bfloat16* k_block, const __nv_bfloat16* v_block,
    const __nv_bfloat16* k_ring_pool, const __nv_bfloat16* v_ring_pool,
    const std::int32_t* active_slots, const std::int32_t* frontier_dev, std::int32_t num_seqs,
    std::int32_t block_size, std::int32_t sliding_window, std::int32_t ring_cap, bool is_causal,
    __nv_bfloat16* attn_out, float* split_ws, cudaStream_t stream) {
    if (num_seqs <= 0 || block_size <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_swa_attention_batched: ring_cap must be power of 2");
    }
    const std::int32_t q_halves  = (block_size + 3) / 4;
    const std::int32_t base_ctas = kDflashKvHeads * num_seqs * q_halves;
    std::int32_t num_splits      = 1;
    if (base_ctas < 48) {
        num_splits = kDflashAttnSplits;
        while (num_splits > 1 && base_ctas * num_splits > 192) {
            num_splits >>= 1;
        }
    }
    if (num_splits == 1) {
        CUDA_CHECK(pdl_launch(dflash_swa_split_batched_kernel<true>,
                              dim3(1u, kDflashKvHeads, unsigned(num_seqs * q_halves)), dim3(64), 0,
                              stream, q, k_block, v_block, k_ring_pool, v_ring_pool, active_slots,
                              frontier_dev, block_size, q_halves, 1, sliding_window, ring_cap,
                              ring_cap - 1, is_causal, static_cast<float*>(nullptr), attn_out));
    } else {
        CUDA_CHECK(pdl_launch(dflash_swa_split_batched_kernel<false>,
                              dim3(unsigned(num_splits), kDflashKvHeads,
                                   unsigned(num_seqs * q_halves)),
                              dim3(64), 0, stream, q, k_block, v_block, k_ring_pool, v_ring_pool,
                              active_slots, frontier_dev, block_size, q_halves, num_splits,
                              sliding_window, ring_cap, ring_cap - 1, is_causal, split_ws,
                              static_cast<__nv_bfloat16*>(nullptr)));
        CUDA_CHECK(pdl_launch(dflash_swa_merge_kernel,
                              dim3(kDflashQHeads, unsigned(num_seqs * block_size)), dim3(128), 0,
                              stream, static_cast<const float*>(split_ws), attn_out, num_splits));
    }
}

void dflash_select_candidates_batched(
    const float* topk_vals, const std::int32_t* topk_ids, const float* g_proj,
    const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
    const std::int32_t* frontier_dev, const std::uint32_t* seq_dev, const SamplingConfig* configs,
    std::int32_t num_seqs, std::int32_t slots, std::int32_t* drafts_out,
    DraftDistribution* dists_out, cudaStream_t stream, std::int32_t slot_base,
    bool per_seq_config, std::int32_t out_stride) {
    if (num_seqs <= 0 || slots <= 0) return;
    const std::int32_t eff_out_stride = out_stride >= slots ? out_stride : slots;
    CUDA_CHECK(pdl_launch(dflash_select_candidates_batched_kernel, dim3(unsigned(num_seqs)),
                          dim3(256), 0, stream, topk_vals, topk_ids, g_proj, pred_cb, succ_cb,
                          anchor_dev, frontier_dev, seq_dev, configs, per_seq_config, slots,
                          eff_out_stride, drafts_out, dists_out, slot_base));
}

void dflash_context_kv_write_packed(
    const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
    const DflashPackedSeqTable& table, std::int32_t ring_cap, float eps,
    __nv_bfloat16* k_ring_pool, __nv_bfloat16* v_ring_pool, cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    if (table.num_seqs > kDflashMaxPackedSeqs) {
        throw std::invalid_argument(
            "dflash_context_kv_write_packed: num_seqs exceeds kDflashMaxPackedSeqs");
    }
    if (ring_cap <= 0 || (ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write_packed: ring_cap must be power of 2");
    }
    std::int32_t max_write = 0;
    for (std::int32_t si = 0; si < table.num_seqs; ++si) {
        const std::int32_t len = table.seqs[si].length;
        const std::int32_t w   = len > ring_cap ? ring_cap : len;
        if (w > max_write) max_write = w;
    }
    if (max_write <= 0) return;
    dflash_context_kv_write_packed_kernel<<<
        dim3(unsigned(max_write), 2 * kDflashKvHeads, unsigned(table.num_seqs)), 64, 0, stream>>>(
        kv_raw, k_norm_w, table, ring_cap, ring_cap - 1, eps, k_ring_pool, v_ring_pool);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_select_tree(
    const float* topk_vals, const std::int32_t* topk_ids, const float* g_proj,
    const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
    const std::int32_t* frontier_dev, const std::uint32_t* seq_dev, const SamplingConfig* configs,
    std::int32_t num_seqs, std::int32_t slots, std::int32_t max_nodes, float greedy_tree_temp,
    float sampled_temp_scale_override, float sampled_cut_override, SpecTreeDesc* trees_out,
    DraftDistribution* node_dists_out, std::int32_t* spine_drafts_out, cudaStream_t stream,
    bool per_seq_config) {
    if (num_seqs <= 0) return;
    dflash_select_tree_kernel<<<dim3(unsigned(num_seqs)), 256, 0, stream>>>(
        topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, configs,
        per_seq_config, slots, max_nodes, greedy_tree_temp, sampled_temp_scale_override,
        sampled_cut_override, trees_out, node_dists_out, spine_drafts_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
