#include "kernels/gr/gr.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;   // 2560
constexpr int kStreams = dims::kStreams;  // 4
constexpr int kWidth   = kHidden * kStreams;
constexpr int kVector  = 8;                     // dims per thread per stream
constexpr int kThreads = kHidden / kVector;     // 320
constexpr int kWarps   = kThreads / 32;         // 10
static_assert(kHidden % (kVector * 32) == 0);

// Sums four per-thread values over the CTA; every thread receives the totals.
__device__ __forceinline__ float4 block_sum4(float4 v, float4* scratch) {
    v.x = warp_sum(v.x);
    v.y = warp_sum(v.y);
    v.z = warp_sum(v.z);
    v.w = warp_sum(v.w);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float4 s = scratch[w];
        total.x += s.x;
        total.y += s.y;
        total.z += s.z;
        total.w += s.w;
    }
    __syncthreads();
    return total;
}

template <bool Inject>
__global__ __launch_bounds__(kThreads) void gr_norm_kernel(const float* __restrict__ x,
                                                           const float* __restrict__ hc_norm,
                                                           const __nv_bfloat16* __restrict__ inject,
                                                           __nv_bfloat16* __restrict__ xn,
                                                           float* __restrict__ inj) {
    __shared__ float4 scratch[kWarps];
    const int token = static_cast<int>(blockIdx.x);
    const int d0    = static_cast<int>(threadIdx.x) * kVector;
    const float* xt = x + static_cast<std::int64_t>(token) * kWidth;

    float v[kStreams][kVector];
    float ss[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 a = load_vec<float4>(xt + s * kHidden + d0);
        const float4 b = load_vec<float4>(xt + s * kHidden + d0 + 4);
        v[s][0] = a.x, v[s][1] = a.y, v[s][2] = a.z, v[s][3] = a.w;
        v[s][4] = b.x, v[s][5] = b.y, v[s][6] = b.z, v[s][7] = b.w;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kVector; ++i) acc = fmaf(v[s][i], v[s][i], acc);
        ss[s] = acc;
    }
    const float4 sums = block_sum4(make_float4(ss[0], ss[1], ss[2], ss[3]), scratch);
    const float rs[kStreams] = {rsqrtf(sums.x / kHidden + dims::kRmsEps),
                                rsqrtf(sums.y / kHidden + dims::kRmsEps),
                                rsqrtf(sums.z / kHidden + dims::kRmsEps),
                                rsqrtf(sums.w / kHidden + dims::kRmsEps)};

    __nv_bfloat16* xnt = xn + static_cast<std::int64_t>(token) * kWidth;
    float rounded[kStreams][kVector];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 ha = load_vec<float4>(hc_norm + s * kHidden + d0);
        const float4 hb = load_vec<float4>(hc_norm + s * kHidden + d0 + 4);
        const float h[kVector] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        std::uint32_t packed[kVector / 2];
#pragma unroll
        for (int i = 0; i < kVector; i += 2) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(v[s][i] * rs[s] * h[i]);
            const __nv_bfloat16 hi = __float2bfloat16_rn(v[s][i + 1] * rs[s] * h[i + 1]);
            rounded[s][i]          = __bfloat162float(lo);
            rounded[s][i + 1]      = __bfloat162float(hi);
            packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                            (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
        store_vec(xnt + s * kHidden + d0, make_uint4(packed[0], packed[1], packed[2], packed[3]));
    }

    if constexpr (Inject) {
        float dot[kStreams] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint4 w = load_vec<uint4>(inject + static_cast<std::int64_t>(r) * kWidth +
                                                s * kHidden + d0);
                const float2 w0 = bf16x2_bits_to_float2(w.x);
                const float2 w1 = bf16x2_bits_to_float2(w.y);
                const float2 w2 = bf16x2_bits_to_float2(w.z);
                const float2 w3 = bf16x2_bits_to_float2(w.w);
                const float wf[kVector] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
#pragma unroll
                for (int i = 0; i < kVector; ++i) dot[r] = fmaf(wf[i], rounded[s][i], dot[r]);
            }
        }
        const float4 total = block_sum4(make_float4(dot[0], dot[1], dot[2], dot[3]), scratch);
        if (threadIdx.x == 0) {
            store_vec(inj + static_cast<std::int64_t>(token) * kStreams,
                      make_float4(2.f * sigmoid(total.x * 0.25f), 2.f * sigmoid(total.y * 0.25f),
                                  2.f * sigmoid(total.z * 0.25f), 2.f * sigmoid(total.w * 0.25f)));
        }
    }
}

// ------------------------------------------------------------------ fused norm + GR down
namespace cg = cooperative_groups;

constexpr int kDownRows      = dims::kGrLowRank;        // 256
constexpr int kRLd           = dims::kGrLowRankPadded;  // 256
constexpr int kFuseWarps     = dims::kHidden / 256;     // 8 K sub-slices of 256 inside a stream
constexpr int kFuseThreads   = kFuseWarps * 32;         // 256
constexpr int kFuseValues    = 8;                       // per lane: one 8-byte FP8 code pack
constexpr int kFuseSlice     = 32 * kFuseValues;        // 256 values per warp
constexpr int kFuseRows      = 8;                       // default down rows per cluster
constexpr int kFuseChunk     = 4;                   // max tokens per register chunk
constexpr int kFuseMaxTokens = kGrNormDownMaxTokens;
static_assert(kFuseWarps * kFuseSlice == kHidden);

__device__ __forceinline__ uint2 load_codes_cg(const std::uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.cg.L2::256B.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// E4M3 x8 (little-endian bytes) -> FP32, exact.
__device__ __forceinline__ void decode_e4m3x8(uint2 q, float (&w)[kFuseValues]) {
    const std::uint32_t words[2] = {q.x, q.y};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo), b = static_cast<float2>(hi);
        w[4 * i] = a.x, w[4 * i + 1] = a.y, w[4 * i + 2] = b.x, w[4 * i + 3] = b.y;
    }
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[kFuseValues]) {
    const float4 a = load_vec<float4>(p), b = load_vec<float4>(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

// Lane dot of eight weights with eight BF16-rounded FP32 activations.
__device__ __forceinline__ float dot8_f32(const float (&w)[kFuseValues],
                                          const float (&x)[kFuseValues]) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < kFuseValues; ++i) a = fmaf(w[i], x[i], a);
    return a;
}

// Lane dot of eight weights with eight packed BF16 activations.
__device__ __forceinline__ float dot8(const float (&w)[kFuseValues], const uint4& xb) {
    const std::uint32_t words[4] = {xb.x, xb.y, xb.z, xb.w};
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = bf16x2_bits_to_float2(words[i]);
        a = fmaf(w[2 * i], f.x, a);
        a = fmaf(w[2 * i + 1], f.y, a);
    }
    return a;
}

// Cluster rank s = stream s. Warp w / lane l own the eight values at s*2560 + w*256 + l*8 of every
// row; every lane keeps the FuseRows rows' code packs in registers for all tokens.
template <bool Inject, int Chunk, int FuseRows = kFuseRows, bool Exact = (Chunk < kFuseChunk)>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(kFuseThreads)
gr_norm_down_kernel(const float* __restrict__ x, int tokens, const float* __restrict__ hc_norm,
                    const __nv_bfloat16* __restrict__ inject, const std::uint8_t* __restrict__ codes,
                    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ xn,
                    float* __restrict__ inj, __nv_bfloat16* __restrict__ r) {
    if constexpr (Exact) tokens = Chunk;
    cg::cluster_group cluster = cg::this_cluster();
    const int s      = static_cast<int>(cluster.block_rank());
    const int group  = static_cast<int>(blockIdx.x) / 4;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int d0     = warp * kFuseSlice + lane * kFuseValues;  // offset inside stream s
    const int k0     = s * kHidden + d0;                         // offset inside a 10240 row
    const bool owner = group == 0;  // cluster 0 also writes Xn and reduces inj
    constexpr int kRowsAll = FuseRows + 4;
    constexpr int kScratchTokens = Exact ? Chunk : kFuseMaxTokens;

    __shared__ float s_ss[kFuseWarps][kScratchTokens];
    __shared__ float s_part[kFuseWarps][kRowsAll][Chunk];
    __shared__ float s_cta[4][kRowsAll][kScratchTokens];  // rank 0 only: stream partials

    // Every CTA writes its partials into rank 0's shared memory, which therefore must be running:
    // arrive now, wait right before the first remote store (normally long satisfied by then).
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Weights first: they do not depend on X (and are requested before pdl_wait()), as are the
    // inject rows (cluster 0) and the row scales of the epilogue (rank 0, thread i < FuseRows *
    // tokens finishes row i / tokens).
    uint2 wq[FuseRows];
#pragma unroll
    for (int j = 0; j < FuseRows; ++j)
        wq[j] = load_codes_cg(codes + static_cast<std::int64_t>(group * FuseRows + j) * kWidth + k0);
    float h[kFuseValues];
    load_f32x8(hc_norm + k0, h);
    uint4 iw[4] = {};
    if (Inject && owner) {
#pragma unroll
        for (int q = 0; q < 4; ++q) iw[q] = load_vec<uint4>(inject + static_cast<std::int64_t>(q) * kWidth + k0);
    }
    static_assert(FuseRows * kFuseMaxTokens <= kFuseThreads, "one epilogue item per thread");
    const float row_scale = __bfloat162float(
        scales[group * FuseRows + min(static_cast<int>(threadIdx.x) / tokens, FuseRows - 1)]);
    pdl_wait();
    // Trigger gr_up right after our predecessor finishes so gr_up prefetches over Pass 1+2 without
    // 3-way co-scheduling against moe_down / outproj.
    pdl_trigger();

    // Pass 1: per-token sum of squares of stream s (lane chain, warp butterfly, warps in order).
    // For Chunk <= 5, all tokens fit in float xv[Chunk][8] registers for pass 2; for Chunk >= 6,
    // keep tokens 0..3 in xv[4][8] and pack all Chunk normalized tokens into uint4 xb[Chunk]
    // (32 regs for Chunk=8 instead of 64) so FuseRows=8 runs at half the clusters and L2 X traffic.
    constexpr bool kPackExact = Exact && (Chunk >= 6);
    constexpr int kXvSlots    = kPackExact ? 4 : Chunk;
    float xv[kXvSlots][kFuseValues];
    const float* const xs = pdl_coherent(x);
    auto x_at = [&](int t) {
        return xs + (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;
    };
    auto lane_ss = [&](const float (&v)[kFuseValues]) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < kFuseValues; ++i) ss = fmaf(v[i], v[i], ss);
        return ss;
    };
    auto sum_squares = [&](int t, const float (&v)[kFuseValues]) {
        const float ss = warp_sum(lane_ss(v));
        if (lane == 0) s_ss[warp][t] = ss;
    };
#pragma unroll
    for (int u = 0; u < kXvSlots; ++u) {
        if (Exact || u < tokens) load_f32x8(x_at(u), xv[u]);
    }
    if constexpr (Chunk >= 3 && Chunk <= 8) {
        float ss4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int u = 0; u < (Chunk < 4 ? Chunk : 4); ++u)
            ss4[u] = (Exact || u < tokens) ? lane_ss(xv[u]) : 0.f;
        const float s4 = warp_sum4(ss4[0], ss4[1], ss4[2], ss4[3], lane);
        if ((lane & 7) == 0 && (lane >> 3) < tokens) s_ss[warp][lane >> 3] = s4;
        if constexpr (Chunk == 5) {
            if (Exact || 4 < tokens) sum_squares(4, xv[4]);
        } else if constexpr (Chunk >= 6) {
            float ss8[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 4; u < Chunk; ++u) {
                float v[kFuseValues];
                load_f32x8(x_at(u), v);
                ss8[u - 4] = lane_ss(v);
            }
            const float s8 = warp_sum4(ss8[0], ss8[1], ss8[2], ss8[3], lane);
            if ((lane & 7) == 0 && (4 + (lane >> 3)) < tokens) s_ss[warp][4 + (lane >> 3)] = s8;
        }
    } else {
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            if (Exact || u < tokens) sum_squares(u, xv[u]);
        }
    }
    if constexpr (!Exact) {
        for (int t = Chunk; t < tokens; ++t) {
            float v[kFuseValues];
            load_f32x8(x_at(t), v);
            sum_squares(t, v);
        }
    }
    __syncthreads();

    if constexpr (kPackExact) {
        // Exact packed-BF16 fast path for T=6..8 with FuseRows=8: pack normalized BF16 into
        // uint4 xb[Chunk] (32 regs for T=8), letting h[] and xv[] die before the 8-row dot loop.
        uint4 xb[Chunk];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                packed[i / 2] = pack_bf16x2(xv[u][i] * rs * h[i], xv[u][i + 1] * rs * h[i + 1]);
            }
            xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            if (owner) store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0, xb[u]);
        }
#pragma unroll
        for (int u = 4; u < Chunk; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            float v[kFuseValues];
            load_f32x8(x_at(u), v);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                packed[i / 2] = pack_bf16x2(v[i] * rs * h[i], v[i + 1] * rs * h[i + 1]);
            }
            xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            if (owner) store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0, xb[u]);
        }
#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float w[kFuseValues];
            decode_e4m3x8(wq[j], w);
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
            const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
            if ((lane & 7) == 0) s_part[warp][j][lane >> 3] = s4;
            const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                       Chunk >= 8 ? a[7] : 0.f, lane);
            if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                s_part[warp][j][4 + (lane >> 3)] = s8;
        }
        if (Inject && owner) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 iwq              = iw[q];
                const std::uint32_t words[4] = {iwq.x, iwq.y, iwq.z, iwq.w};
                float w[kFuseValues];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = bf16x2_bits_to_float2(words[i]);
                    w[2 * i] = f.x, w[2 * i + 1] = f.y;
                }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0) s_part[warp][FuseRows + q][lane >> 3] = s4;
                const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                           Chunk >= 8 ? a[7] : 0.f, lane);
                if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                    s_part[warp][FuseRows + q][4 + (lane >> 3)] = s8;
            }
        }
        __syncthreads();
        const int rows_here = (Inject && owner) ? kRowsAll : FuseRows;
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
            const int j = static_cast<int>(threadIdx.x) / Chunk;
            const int u = static_cast<int>(threadIdx.x) % Chunk;
            float v     = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
            *cluster.map_shared_rank(&s_cta[s][j][u], 0) = v;
        }
    } else if constexpr (Exact) {
        // Exact single-chunk fast path: overwrite xv[u] in-place with BF16-rounded floats so h[]
        // dies immediately and dot8_f32 avoids repeated BF16 unpack instructions across FuseRows.
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                const std::uint32_t p2 = pack_bf16x2(xv[u][i] * rs * h[i], xv[u][i + 1] * rs * h[i + 1]);
                packed[i / 2]          = p2;
                const float2 f         = bf16x2_bits_to_float2(p2);
                xv[u][i]               = f.x;
                xv[u][i + 1]           = f.y;
            }
            if (owner) {
                store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0,
                          make_uint4(packed[0], packed[1], packed[2], packed[3]));
            }
        }
#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float w[kFuseValues];
            decode_e4m3x8(wq[j], w);
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8_f32(w, xv[u]);
            if constexpr (Chunk >= 3 && Chunk <= 8) {
                const float s4 = warp_sum4(a[0], a[1], a[2], Chunk >= 4 ? a[3] : 0.f, lane);
                if ((lane & 7) == 0 && (lane >> 3) < (Chunk < 4 ? Chunk : 4))
                    s_part[warp][j][lane >> 3] = s4;
                if constexpr (Chunk == 5) {
                    const float s5 = warp_sum(a[4]);
                    if (lane == 0) s_part[warp][j][4] = s5;
                } else if constexpr (Chunk >= 6) {
                    const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                               Chunk >= 8 ? a[7] : 0.f, lane);
                    if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                        s_part[warp][j][4 + (lane >> 3)] = s8;
                }
            } else {
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = warp_sum(a[u]);
                if (lane == 0) {
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) s_part[warp][j][u] = a[u];
                }
            }
        }
        if (Inject && owner) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 iwq              = iw[q];
                const std::uint32_t words[4] = {iwq.x, iwq.y, iwq.z, iwq.w};
                float w[kFuseValues];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = bf16x2_bits_to_float2(words[i]);
                    w[2 * i] = f.x, w[2 * i + 1] = f.y;
                }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8_f32(w, xv[u]);
                if constexpr (Chunk >= 3 && Chunk <= 8) {
                    const float s4 = warp_sum4(a[0], a[1], a[2], Chunk >= 4 ? a[3] : 0.f, lane);
                    if ((lane & 7) == 0 && (lane >> 3) < (Chunk < 4 ? Chunk : 4))
                        s_part[warp][FuseRows + q][lane >> 3] = s4;
                    if constexpr (Chunk == 5) {
                        const float s5 = warp_sum(a[4]);
                        if (lane == 0) s_part[warp][FuseRows + q][4] = s5;
                    } else if constexpr (Chunk >= 6) {
                        const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                                   Chunk >= 8 ? a[7] : 0.f, lane);
                        if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                            s_part[warp][FuseRows + q][4 + (lane >> 3)] = s8;
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) a[u] = warp_sum(a[u]);
                    if (lane == 0) {
#pragma unroll
                        for (int u = 0; u < Chunk; ++u) s_part[warp][FuseRows + q][u] = a[u];
                    }
                }
            }
        }
        __syncthreads();
        const int rows_here = (Inject && owner) ? kRowsAll : FuseRows;
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
            const int j = static_cast<int>(threadIdx.x) / Chunk;
            const int u = static_cast<int>(threadIdx.x) % Chunk;
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
            *cluster.map_shared_rank(&s_cta[s][j][u], 0) = v;
        }
    } else {
        // Multi-chunk path for tokens in [5, 16].
        for (int t0 = 0; t0 < tokens; t0 += Chunk) {
            const int nt = min(Chunk, tokens - t0);
            uint4 xb[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) {
                xb[u] = make_uint4(0, 0, 0, 0);
                if (u >= nt) continue;
                const int t = t0 + u;
                float sum = 0.f;
#pragma unroll
                for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][t];
                const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
                float v[kFuseValues];
                if (t0 == 0) {
#pragma unroll
                    for (int i = 0; i < kFuseValues; ++i) v[i] = xv[u][i];
                } else {
                    load_f32x8(x_at(t), v);
                }
                std::uint32_t packed[kFuseValues / 2];
#pragma unroll
                for (int i = 0; i < kFuseValues; i += 2) {
                    packed[i / 2] = pack_bf16x2(v[i] * rs * h[i], v[i + 1] * rs * h[i + 1]);
                }
                xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                if (owner) store_vec(xn + static_cast<std::int64_t>(t) * kWidth + k0, xb[u]);
            }
#pragma unroll
            for (int j = 0; j < FuseRows; ++j) {
                float w[kFuseValues];
                decode_e4m3x8(wq[j], w);
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0) s_part[warp][j][lane >> 3] = s4;
            }
            if (Inject && owner) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 iwq              = iw[q];
                    const std::uint32_t words[4] = {iwq.x, iwq.y, iwq.z, iwq.w};
                    float w[kFuseValues];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = bf16x2_bits_to_float2(words[i]);
                        w[2 * i] = f.x, w[2 * i + 1] = f.y;
                    }
                    float a[Chunk];
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                    const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                    if ((lane & 7) == 0) s_part[warp][FuseRows + q][lane >> 3] = s4;
                }
            }
            __syncthreads();
            const int rows_here = (Inject && owner) ? kRowsAll : FuseRows;
            if (t0 == 0) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
            if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
                const int j = static_cast<int>(threadIdx.x) / Chunk;
                const int u = static_cast<int>(threadIdx.x) % Chunk;
                if (u < nt) {
                    float v = 0.f;
#pragma unroll
                    for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
                    *cluster.map_shared_rank(&s_cta[s][j][t0 + u], 0) = v;
                }
            }
            __syncthreads();
        }
    }

    // Rank 0 sums the four stream partials (streams in order) and runs the epilogues; the other
    // CTAs may exit once their stores are released.
    cluster.sync();
    if (s != 0) return;
    for (int i = static_cast<int>(threadIdx.x); i < FuseRows * tokens; i += kFuseThreads) {
        const int j = i / tokens, t = i % tokens;
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) v += s_cta[q][j][t];
        const int row = group * FuseRows + j;
        v *= row_scale;
        r[static_cast<std::int64_t>(t) * kRLd + row] = __float2bfloat16_rn(silu(v * 0.25f));
    }
    if (Inject && owner) {
        for (int i = static_cast<int>(threadIdx.x); i < 4 * tokens; i += kFuseThreads) {
            const int q = i / tokens, t = i % tokens;
            float v = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) v += s_cta[c][FuseRows + q][t];
            inj[static_cast<std::int64_t>(t) * kStreams + q] = 2.f * sigmoid(v * 0.25f);
        }
    }
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15) == 0; }

} // namespace

void gr_norm(const float* X, std::int32_t tokens, const float* hc_norm,
             const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj, cudaStream_t stream) {
    if (tokens <= 0) throw std::invalid_argument("gr_norm: tokens must be positive");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm: pointers must be 16-byte aligned");
    }
    if (inject != nullptr) {
        gr_norm_kernel<true><<<tokens, kThreads, 0, stream>>>(X, hc_norm, inject, Xn, inj);
    } else {
        gr_norm_kernel<false><<<tokens, kThreads, 0, stream>>>(X, hc_norm, nullptr, Xn, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
template <bool Inject, int Chunk, int FuseRows = kFuseRows, bool Exact = (Chunk < kFuseChunk)>
void launch_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                      const __nv_bfloat16* inject, const std::uint8_t* codes,
                      const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj, __nv_bfloat16* r,
                      cudaStream_t stream) {
    constexpr int kClusters = kDownRows / FuseRows;
    CUDA_CHECK(pdl_launch(gr_norm_down_kernel<Inject, Chunk, FuseRows, Exact>, dim3(kClusters * 4),
                          dim3(kFuseThreads), 0, stream, X, int(tokens), hc_norm, inject, codes,
                          scales, Xn, inj, r));
}

template <bool Inject>
void dispatch_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                        const __nv_bfloat16* inject, const std::uint8_t* codes,
                        const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj,
                        __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens == 1) {
        launch_norm_down<Inject, 1, 4, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 2) {
        launch_norm_down<Inject, 2, 4, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 3) {
        launch_norm_down<Inject, 3, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 4) {
        launch_norm_down<Inject, 4, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 5) {
        launch_norm_down<Inject, 5, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 6) {
        launch_norm_down<Inject, 6, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 7) {
        launch_norm_down<Inject, 7, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else if (tokens == 8) {
        launch_norm_down<Inject, 8, 8, true>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                             stream);
    } else {
        launch_norm_down<Inject, kFuseChunk, 8, false>(X, tokens, hc_norm, inject, codes, scales,
                                                       Xn, inj, r, stream);
    }
}
} // namespace

void gr_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                  const __nv_bfloat16* inject, const std::uint8_t* down_codes,
                  const __nv_bfloat16* down_scales, __nv_bfloat16* Xn, float* inj,
                  __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens <= 0 || tokens > kGrNormDownMaxTokens)
        throw std::invalid_argument("gr_norm_down: tokens must be in [1, 16]");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || down_codes == nullptr ||
        down_scales == nullptr || r == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm_down: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) || !aligned16(down_codes) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm_down: pointers must be 16-byte aligned");
    }
    if (inject != nullptr) {
        dispatch_norm_down<true>(X, tokens, hc_norm, inject, down_codes, down_scales, Xn, inj, r,
                                 stream);
    } else {
        dispatch_norm_down<false>(X, tokens, hc_norm, nullptr, down_codes, down_scales, Xn,
                                  nullptr, r, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ prefill fused GR kernels

namespace {

constexpr float kGrInvFp8Max    = 1.0F / 448.0F;
constexpr float kGrHolderFactor = 448.0F / 60000.0F;
constexpr int kGrDownSplitK     = 3;

__device__ __forceinline__ float4 ld_cs_f4_gr(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mma_fp8_e4m3_f16acc_zero_gr(unsigned& d0, unsigned& d1,
                                                            unsigned a0, unsigned a1,
                                                            unsigned a2, unsigned a3,
                                                            unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0U));
}

__device__ __forceinline__ void mma_fp8_e4m3_f16acc_gr(unsigned& d0, unsigned& d1,
                                                       unsigned a0, unsigned a1,
                                                       unsigned a2, unsigned a3,
                                                       unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int BK>
__device__ __forceinline__ int gr_mma_swizzle_byte(int row, int logical_byte) {
    const int seg  = logical_byte >> 4;
    const int in16 = logical_byte & 15;
    if constexpr (BK == 64) {
        // 64B row = 16 banks; adjacent rows alternate halves, so (row >> 1) & 3 gives 0-conflict
        // access across all 8 rows of ldmatrix and all 4 segments of cp.async.
        return ((seg ^ ((row >> 1) & 3)) << 4) | in16;
    } else {
        constexpr int kSegs = BK / 16;
        return ((seg ^ (row & (kSegs - 1))) << 4) | in16;
    }
}

__device__ __forceinline__ uint2 quantize_block64_8elems(const float (&v)[8], int tid,
                                                         float& scale_out) {
    const float a0 = fabsf(v[0]), a1 = fabsf(v[1]);
    const float a2 = fabsf(v[2]), a3 = fabsf(v[3]);
    const float a4 = fabsf(v[4]), a5 = fabsf(v[5]);
    const float a6 = fabsf(v[6]), a7 = fabsf(v[7]);
    float maximum = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                          fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
    float l1      = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    const unsigned qmask = 0xffu << (static_cast<unsigned>(tid) & 24u);
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(qmask, maximum, off, 8));
        l1 += __shfl_xor_sync(qmask, l1, off, 8);
    }
    const float scale   = maximum > 0.0F ? fmaxf(maximum * kGrInvFp8Max, l1 * kGrHolderFactor) : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    scale_out           = scale;
    const std::uint16_t p0 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inverse, v[1] * inverse), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p1 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inverse, v[3] * inverse), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p2 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4] * inverse, v[5] * inverse), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p3 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[6] * inverse, v[7] * inverse), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
                      static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
}

__device__ __forceinline__ float sig_tanh_gr(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

// 0.25 * sigmoid(2 * half_x) = 0.125 + 0.125 * tanh(half_x) (2 instructions, 1 MUFU).
__device__ __forceinline__ float sig_quarter_from_half_gr(float half_x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(half_x));
    return fmaf(0.125f, t, 0.125f);
}

__device__ __forceinline__ float silu_quarter_tanh_gr(float v) {
    const float q = 0.25f * v;
    return q * sig_tanh_gr(q);
}

// Stream-by-stream gr_norm + block-64 E4M3 quantization (streaming loads on X).
template <bool Inject>
__global__ __launch_bounds__(kThreads) void gr_norm_quant_kernel(
    const float* __restrict__ x, const float* __restrict__ hc_norm,
    const __nv_bfloat16* __restrict__ inject, __nv_bfloat16* __restrict__ xn,
    float* __restrict__ inj, std::uint8_t* __restrict__ xn_q_codes,
    float* __restrict__ xn_q_scales, std::int32_t tokens) {
    __shared__ float s_sq[kStreams][kWarps];
    __shared__ float4 s_dot[Inject ? kWarps : 1];

    const std::int64_t t  = static_cast<std::int64_t>(blockIdx.x);
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const std::int64_t d0 = static_cast<std::int64_t>(tid) * kVector;

    const float* xt    = x + t * kWidth;
    __nv_bfloat16* xnt = xn + t * kWidth;
    std::uint8_t* xqt  = xn_q_codes + t * kWidth;
    [[maybe_unused]] float dot[kStreams] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const std::int64_t soff = static_cast<std::int64_t>(s) * kHidden + d0;
        const auto* x4          = reinterpret_cast<const float4*>(xt + soff);
        const float4 a          = ld_cs_f4_gr(x4);
        const float4 b          = ld_cs_f4_gr(x4 + 1);
        const float v[8]        = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};

        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
        sq = warp_sum(sq);
        if (lane == 0) s_sq[s][warp] = sq;
        __syncthreads();

        float total_sq = 0.f;
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) total_sq += s_sq[s][ww];
        const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + dims::kRmsEps);

        const float4 ha  = load_vec<float4>(hc_norm + soff);
        const float4 hb  = load_vec<float4>(hc_norm + soff + 4);
        const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};

        std::uint32_t packed[4];
        float rounded[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(v[i] * inv_rms * h[i]);
            const __nv_bfloat16 hi = __float2bfloat16_rn(v[i + 1] * inv_rms * h[i + 1]);
            rounded[i]             = __bfloat162float(lo);
            rounded[i + 1]         = __bfloat162float(hi);
            packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                            (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
        store_vec(xnt + soff, make_uint4(packed[0], packed[1], packed[2], packed[3]));

        float q_scale = 0.0f;
        const uint2 q_packed = quantize_block64_8elems(rounded, tid, q_scale);
        store_vec(xqt + soff, q_packed);
        if ((tid & 7) == 0) {
            const std::int64_t kb = static_cast<std::int64_t>(s) * (kHidden / 64) + (tid >> 3);
            xn_q_scales[kb * tokens + t] = q_scale;
        }

        if constexpr (Inject) {
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 iw  = load_vec<uint4>(inject + static_cast<std::int64_t>(r) * kWidth + soff);
                const float2 w0 = bf16x2_bits_to_float2(iw.x);
                const float2 w1 = bf16x2_bits_to_float2(iw.y);
                const float2 w2 = bf16x2_bits_to_float2(iw.z);
                const float2 w3 = bf16x2_bits_to_float2(iw.w);
                const float wf[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
#pragma unroll
                for (int i = 0; i < 8; ++i) dot[r] = fmaf(wf[i], rounded[i], dot[r]);
            }
        }
    }

    if constexpr (Inject) {
        const float d0_w = warp_sum(dot[0]);
        const float d1_w = warp_sum(dot[1]);
        const float d2_w = warp_sum(dot[2]);
        const float d3_w = warp_sum(dot[3]);
        if (lane == 0) s_dot[warp] = make_float4(d0_w, d1_w, d2_w, d3_w);
        __syncthreads();
        if (tid == 0) {
            float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww) {
                const float4 p = s_dot[ww];
                total.x += p.x;
                total.y += p.y;
                total.z += p.z;
                total.w += p.w;
            }
            store_vec(inj + t * kStreams,
                      make_float4(2.f * sigmoid(total.x * 0.25f), 2.f * sigmoid(total.y * 0.25f),
                                  2.f * sigmoid(total.z * 0.25f), 2.f * sigmoid(total.w * 0.25f)));
        }
    }
}

// ------------------------------------------------------------------ gr_down_a8_quant (BN=256)
// Single-read over Xn_q_codes: each CTA owns BM=16 tokens x ALL BN=256 output rows (8 warps =
// 1x8, BK=64, S=2 -> 34 KiB SMEM, 2 CTAs/SM). With SplitK=3 at T=512 -> 96 CTAs = 2x48 SMs!
// Because splits start/end on even 64B K-tiles (128B L2 lines) and BN=256 covers all rows, no
// other CTA ever reads the same Xn_q line, so DiscardXnQ safely discards Xn_q from L2!
template <int SplitK, bool FullTokens, bool DiscardXnQ>
__global__ __launch_bounds__(256, 2) void gr_down_a8_bn256_kernel(
    const std::uint8_t* __restrict__ xn_q_codes, const float* __restrict__ xn_q_scales,
    const std::uint8_t* __restrict__ down_codes, const __nv_bfloat16* __restrict__ down_scales,
    std::int32_t tokens, float* __restrict__ partials, std::uint8_t* __restrict__ r_q_codes,
    float* __restrict__ r_q_scales) {
    constexpr int BM      = 16;
    constexpr int BN      = 256;
    constexpr int BK      = 64;
    constexpr int S       = 2;
    constexpr int THREADS = 256;
    constexpr int TILES_K = kWidth / BK;  // 128
    constexpr int PAIRS_K = TILES_K / 2;  // 64 (each pair = 128B L2 cache line)
    static_assert(kDownRows == BN && kWidth == 8192);

    __shared__ __align__(16) unsigned char shared_raw[S * (BM + BN) * BK];
    auto* act_smem = reinterpret_cast<std::uint8_t*>(shared_raw);
    auto* wgt_smem = act_smem + S * BM * BK;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int token_tiles = (tokens + BM - 1) / BM;
    const int sk         = (SplitK > 1) ? (static_cast<int>(blockIdx.x) / token_tiles) : 0;
    const int token_tile = (SplitK > 1) ? (static_cast<int>(blockIdx.x) - sk * token_tiles)
                                        : static_cast<int>(blockIdx.x);
    const int token_begin = token_tile * BM;

    const int pair_begin   = (SplitK > 1) ? (PAIRS_K * sk) / SplitK : 0;
    const int pair_end     = (SplitK > 1) ? (PAIRS_K * (sk + 1)) / SplitK : PAIRS_K;
    const int k_tile_begin = pair_begin * 2;
    const int k_tile_end   = pair_end * 2;

    auto stage_inputs = [&](int stage, int k_tile) {
        const int k_begin = k_tile * BK;
        auto* act_stage   = act_smem + stage * BM * BK;
        auto* wgt_stage   = wgt_smem + stage * BN * BK;
        // A: 16 rows x 4 segments = 64 tasks (first 64 threads)
        if (tid < BM * 4) {
            const int row           = tid >> 2;
            const int seg           = tid & 3;
            const int logical_byte  = seg * 16;
            const int physical_byte = gr_mma_swizzle_byte<BK>(row, logical_byte);
            const int tok           = token_begin + row;
            if constexpr (FullTokens) {
                cp_async<16, Cache::cg>(
                    act_stage + row * BK + physical_byte,
                    xn_q_codes + static_cast<std::int64_t>(tok) * kWidth + k_begin + logical_byte);
            } else {
                const bool valid = tok < tokens;
                cp_async_zfill<16, Cache::cg>(
                    act_stage + row * BK + physical_byte,
                    xn_q_codes + static_cast<std::int64_t>(valid ? tok : 0) * kWidth + k_begin +
                        logical_byte,
                    valid ? 16 : 0);
            }
        }
        // B: 256 rows x 4 segments = 1024 tasks (4 per thread)
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int task          = tid + it * THREADS;
            const int row           = task >> 2;
            const int seg           = task & 3;
            const int logical_byte  = seg * 16;
            const int physical_byte = gr_mma_swizzle_byte<BK>(row, logical_byte);
            cp_async<16, Cache::cg>(
                wgt_stage + row * BK + physical_byte,
                down_codes + static_cast<std::int64_t>(row) * kWidth + k_begin + logical_byte);
        }
    };

#pragma unroll
    for (int st = 0; st < S; ++st) {
        stage_inputs(st, k_tile_begin + st);
        cp_commit();
    }

    float acc[4][4]       = {};
    const int a_matrix    = lane >> 3;
    const int a_row       = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_col_base  = (a_matrix >> 1) * 16;
    const int b_row_off   = (lane & 7) + ((lane >> 4) << 3);
    const int b_col_base  = ((lane >> 3) & 1) * 16;
    const int acc_tok     = lane >> 2;
    const int tok0_global = token_begin + acc_tok;
    const int tok1_global = tok0_global + 8;

#pragma unroll 1
    for (int k_tile = k_tile_begin; k_tile < k_tile_end; ++k_tile) {
        const int stage = (k_tile - k_tile_begin) & 1;
        if (k_tile + S <= k_tile_end) {
            cp_wait<S - 1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        if constexpr (DiscardXnQ) {
            if (((k_tile - k_tile_begin) & 1) == 1 && tid < BM) {
                const int tok = token_begin + tid;
                if (FullTokens || tok < tokens) {
                    discard_l2_line(xn_q_codes + static_cast<std::int64_t>(tok) * kWidth +
                                    static_cast<std::int64_t>(k_tile - 1) * BK);
                }
            }
        }

        const float* sc_row = xn_q_scales + static_cast<std::int64_t>(k_tile) * tokens;
        const float s0 = (FullTokens || tok0_global < tokens) ? __ldg(sc_row + tok0_global) : 0.0F;
        const float s1 = (FullTokens || tok1_global < tokens) ? __ldg(sc_row + tok1_global) : 0.0F;

        unsigned tile_acc[4][2];
        // k_step = 0 (2x ldmatrix_x4 for B instead of 4x ldmatrix_x2)
        {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        smem_addr(act_smem + stage * BM * BK + a_row * BK +
                                  gr_mma_swizzle_byte<BK>(a_row, a_col_base)));
#pragma unroll
            for (int mp = 0; mp < 2; ++mp) {
                const int br = warp * 32 + mp * 16 + b_row_off;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(wgt_smem + stage * BN * BK + br * BK +
                                      gr_mma_swizzle_byte<BK>(br, b_col_base)));
                mma_fp8_e4m3_f16acc_zero_gr(tile_acc[2 * mp][0], tile_acc[2 * mp][1], a0, a1, a2,
                                            a3, b0, b1);
                mma_fp8_e4m3_f16acc_zero_gr(tile_acc[2 * mp + 1][0], tile_acc[2 * mp + 1][1], a0,
                                            a1, a2, a3, b2, b3);
            }
        }
        // k_step = 1
        {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        smem_addr(act_smem + stage * BM * BK + a_row * BK +
                                  gr_mma_swizzle_byte<BK>(a_row, 32 + a_col_base)));
#pragma unroll
            for (int mp = 0; mp < 2; ++mp) {
                const int br = warp * 32 + mp * 16 + b_row_off;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(wgt_smem + stage * BN * BK + br * BK +
                                      gr_mma_swizzle_byte<BK>(br, 32 + b_col_base)));
                mma_fp8_e4m3_f16acc_gr(tile_acc[2 * mp][0], tile_acc[2 * mp][1], a0, a1, a2, a3, b0,
                                       b1);
                mma_fp8_e4m3_f16acc_gr(tile_acc[2 * mp + 1][0], tile_acc[2 * mp + 1][1], a0, a1, a2,
                                       a3, b2, b3);
            }
        }
#pragma unroll
        for (int mr = 0; mr < 4; ++mr) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_acc[mr][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_acc[mr][1]));
            acc[mr][0]      = fmaf(f0.x, s0, acc[mr][0]);
            acc[mr][1]      = fmaf(f0.y, s0, acc[mr][1]);
            acc[mr][2]      = fmaf(f1.x, s1, acc[mr][2]);
            acc[mr][3]      = fmaf(f1.y, s1, acc[mr][3]);
        }

        __syncthreads();
        const int next_k = k_tile + S;
        if (next_k < k_tile_end) {
            stage_inputs(stage, next_k);
            cp_commit();
        }
    }

    constexpr int kOutStride = BN + 4;  // 260 floats -> 16 * 260 * 4 = 16640 B <= 34816 B
    auto* s_out              = reinterpret_cast<float*>(shared_raw);
    const int acc_col_off    = 2 * (lane & 3);
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int col0 = warp * 32 + mr * 8 + acc_col_off;
        if constexpr (SplitK == 1) {
            const float2 ws = bf16x2_bits_to_float2(load_vec<std::uint32_t>(down_scales + col0));
            store_vec(s_out + acc_tok * kOutStride + col0,
                      make_float2(acc[mr][0] * ws.x, acc[mr][1] * ws.y));
            store_vec(s_out + (acc_tok + 8) * kOutStride + col0,
                      make_float2(acc[mr][2] * ws.x, acc[mr][3] * ws.y));
        } else {
            store_vec(s_out + acc_tok * kOutStride + col0, make_float2(acc[mr][0], acc[mr][1]));
            store_vec(s_out + (acc_tok + 8) * kOutStride + col0,
                      make_float2(acc[mr][2], acc[mr][3]));
        }
    }
    __syncthreads();

    if constexpr (SplitK == 1) {
        // 256 threads = 32 quarter-warps; 16 tokens x 4 kb-blocks = 64 blocks -> 2 iterations.
        const int qlane = tid & 7;
        const int qw    = tid >> 3;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int blk = it * 32 + qw;
            const int tl  = blk >> 2;
            const int kb  = blk & 3;
            const int tok = token_begin + tl;
            if (!FullTokens && tok >= tokens) continue;
            const float* src = s_out + tl * kOutStride + kb * 64 + qlane * 8;
            const float4 v0  = load_vec<float4>(src);
            const float4 v1  = load_vec<float4>(src + 4);
            float rv[8]      = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                rv[i] = __bfloat162float(__float2bfloat16_rn(silu_quarter_tanh_gr(rv[i])));
            }
            float q_scale = 0.0f;
            const uint2 qp = quantize_block64_8elems(rv, tid, q_scale);
            store_vec(r_q_codes + static_cast<std::int64_t>(tok) * BN + kb * 64 + qlane * 8, qp);
            if (qlane == 0) { r_q_scales[static_cast<std::int64_t>(kb) * tokens + tok] = q_scale; }
        }
    } else {
        // Store 16 x 256 FP32 partials (1024 float4s -> 4 float4s/thread).
        float* dst_base = partials + static_cast<std::int64_t>(sk) * tokens * BN;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int task = tid + it * THREADS;
            const int tl   = task >> 6;          // 0..15
            const int col4 = (task & 63) << 2;   // 0..252
            const int tok  = token_begin + tl;
            if (FullTokens || tok < tokens) {
                store_vec(dst_base + static_cast<std::int64_t>(tok) * BN + col4,
                          load_vec<float4>(s_out + tl * kOutStride + col4));
            }
        }
    }
}

template <int SplitK>
__global__ __launch_bounds__(128) void gr_down_splitk_reduce_quant_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ down_scales,
    std::int32_t tokens, std::uint8_t* __restrict__ r_q_codes, float* __restrict__ r_q_scales) {
    // 128 threads = 4 tokens x 32 threads (4 quarter-warps = 4 kb blocks x 8 lanes x 8 elems = 256).
    constexpr int BN     = kDownRows;
    const int tid        = static_cast<int>(threadIdx.x);
    const int tok_local  = tid >> 5;
    const int lane       = tid & 31;
    const int tok        = static_cast<int>(blockIdx.x) * 4 + tok_local;
    if (tok >= tokens) return;

    const int kb    = lane >> 3;
    const int qlane = lane & 7;
    const int col0  = kb * 64 + qlane * 8;

    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int sk = 0; sk < SplitK; ++sk) {
        const float* p = partials + (static_cast<std::int64_t>(sk) * tokens + tok) * BN + col0;
        const float4 a = load_vec<float4>(p);
        const float4 b = load_vec<float4>(p + 4);
        s0.x += a.x; s0.y += a.y; s0.z += a.z; s0.w += a.w;
        s1.x += b.x; s1.y += b.y; s1.z += b.z; s1.w += b.w;
    }

    const uint4 wraw  = load_vec<uint4>(down_scales + col0);
    const float2 w0   = bf16x2_bits_to_float2(wraw.x);
    const float2 w1   = bf16x2_bits_to_float2(wraw.y);
    const float2 w2   = bf16x2_bits_to_float2(wraw.z);
    const float2 w3   = bf16x2_bits_to_float2(wraw.w);
    float rv[8]       = {s0.x * w0.x, s0.y * w0.y, s0.z * w1.x, s0.w * w1.y,
                         s1.x * w2.x, s1.y * w2.y, s1.z * w3.x, s1.w * w3.y};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rv[i] = __bfloat162float(__float2bfloat16_rn(silu_quarter_tanh_gr(rv[i])));
    }
    float q_scale = 0.0f;
    const uint2 qp = quantize_block64_8elems(rv, tid, q_scale);
    store_vec(r_q_codes + static_cast<std::int64_t>(tok) * BN + col0, qp);
    if (qlane == 0) { r_q_scales[static_cast<std::int64_t>(kb) * tokens + tok] = q_scale; }

    // Discard dead SplitK partial lines from L2 (each 4 lanes = 32 floats = 128B L2 line).
    __syncwarp();
    if ((lane & 3) == 0) {
#pragma unroll
        for (int sk = 0; sk < SplitK; ++sk) {
            discard_l2_line(partials + (static_cast<std::int64_t>(sk) * tokens + tok) * BN + col0);
        }
    }
}

// ------------------------------------------------------------------ gr_up_mix_a8 (BN=256)
// BM=32, BN=256 (64 dims = 128B L2 cache line per stream!), BK=64, S=2 -> 36 KiB SMEM, 2 CTAs/SM.
// 8 warps = 2 token warps x 4 row warps. Reuses SMEM as stream-major s_out[32][4][68] for zero-
// conflict LDS.128 epilogue + 128B-coalesced Xn loads & mix stores + optional L2 discard of Xn!
template <bool FullTokens, bool DiscardXn, bool RowFast>
__global__ __launch_bounds__(256, 2) void gr_up_mix_a8_kernel(
    const std::uint8_t* __restrict__ r_q_codes, const float* __restrict__ r_q_scales,
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    const __nv_bfloat16* __restrict__ xn, __nv_bfloat16* __restrict__ mix, std::int32_t tokens) {
    constexpr int BM       = 32;
    constexpr int BN       = 256;
    constexpr int BK       = 64;
    constexpr int S        = 2;
    constexpr int THREADS  = 256;
    constexpr int TILES_K  = kDownRows / BK;  // 4
    constexpr int ROW_TILES = kWidth / BN;    // 32
    constexpr int DIMS_CTA = BN / 4;          // 64 dims = 128B per stream!

    __shared__ __align__(16) unsigned char shared_raw[S * (BM + BN) * BK];
    auto* act_smem = reinterpret_cast<std::uint8_t*>(shared_raw);
    auto* wgt_smem = act_smem + S * BM * BK;

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int warp_tok    = warp >> 2;  // 0..1
    const int warp_row    = warp & 3;   // 0..3
    const int token_tiles = (tokens + BM - 1) / BM;
    int row_tile          = 0;
    int token_tile        = 0;
    if constexpr (RowFast) {
        token_tile = static_cast<int>(blockIdx.x) / ROW_TILES;
        row_tile   = static_cast<int>(blockIdx.x) - token_tile * ROW_TILES;
    } else {
        row_tile   = static_cast<int>(blockIdx.x) / token_tiles;
        token_tile = static_cast<int>(blockIdx.x) - row_tile * token_tiles;
    }
    const int row_begin   = row_tile * BN;
    const int d_base      = row_tile * DIMS_CTA;
    const int token_begin = token_tile * BM;

    auto stage_inputs = [&](int stage, int k_tile) {
        const int k_begin = k_tile * BK;
        auto* act_stage   = act_smem + stage * BM * BK;
        auto* wgt_stage   = wgt_smem + stage * BN * BK;
        // A: 32 * 4 = 128 tasks (first 128 threads)
        if (tid < BM * 4) {
            const int row           = tid >> 2;
            const int seg           = tid & 3;
            const int logical_byte  = seg * 16;
            const int physical_byte = gr_mma_swizzle_byte<BK>(row, logical_byte);
            const int tok           = token_begin + row;
            if constexpr (FullTokens) {
                cp_async<16, Cache::ca>(
                    act_stage + row * BK + physical_byte,
                    r_q_codes + static_cast<std::int64_t>(tok) * kDownRows + k_begin + logical_byte);
            } else {
                const bool valid = tok < tokens;
                cp_async_zfill<16, Cache::ca>(
                    act_stage + row * BK + physical_byte,
                    r_q_codes + static_cast<std::int64_t>(valid ? tok : 0) * kDownRows + k_begin +
                        logical_byte,
                    valid ? 16 : 0);
            }
        }
        // B: 256 * 4 = 1024 tasks (4 per thread)
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int task          = tid + it * THREADS;
            const int row           = task >> 2;
            const int seg           = task & 3;
            const int logical_byte  = seg * 16;
            const int physical_byte = gr_mma_swizzle_byte<BK>(row, logical_byte);
            cp_async<16, Cache::cg>(
                wgt_stage + row * BK + physical_byte,
                up_codes + static_cast<std::int64_t>(row_begin + row) * kDownRows + k_begin +
                    logical_byte);
        }
    };

#pragma unroll
    for (int st = 0; st < S; ++st) {
        stage_inputs(st, st);
        cp_commit();
    }

    float acc[8][4]       = {};
    const int a_matrix    = lane >> 3;
    const int a_row       = warp_tok * 16 + (lane & 7) + ((a_matrix & 1) << 3);
    const int a_col_base  = (a_matrix >> 1) * 16;
    const int b_row_off   = (lane & 7) + ((lane >> 4) << 3);
    const int b_col_base  = ((lane >> 3) & 1) * 16;
    const int acc_tok     = lane >> 2;
    const int tok0_global = token_begin + warp_tok * 16 + acc_tok;
    const int tok1_global = tok0_global + 8;

#pragma unroll
    for (int k_tile = 0; k_tile < TILES_K; ++k_tile) {
        const int stage = k_tile & 1;
        if (k_tile + S <= TILES_K) {
            cp_wait<S - 1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const float* sc_row = r_q_scales + static_cast<std::int64_t>(k_tile) * tokens;
        const float s0 = (FullTokens || tok0_global < tokens) ? __ldg(sc_row + tok0_global) : 0.0F;
        const float s1 = (FullTokens || tok1_global < tokens) ? __ldg(sc_row + tok1_global) : 0.0F;

        unsigned tile_acc[8][2];
        // k_step = 0 (4x ldmatrix_x4 for B instead of 8x ldmatrix_x2)
        {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        smem_addr(act_smem + stage * BM * BK + a_row * BK +
                                  gr_mma_swizzle_byte<BK>(a_row, a_col_base)));
#pragma unroll
            for (int mp = 0; mp < 4; ++mp) {
                const int br = warp_row * 64 + mp * 16 + b_row_off;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(wgt_smem + stage * BN * BK + br * BK +
                                      gr_mma_swizzle_byte<BK>(br, b_col_base)));
                mma_fp8_e4m3_f16acc_zero_gr(tile_acc[2 * mp][0], tile_acc[2 * mp][1], a0, a1, a2,
                                            a3, b0, b1);
                mma_fp8_e4m3_f16acc_zero_gr(tile_acc[2 * mp + 1][0], tile_acc[2 * mp + 1][1], a0,
                                            a1, a2, a3, b2, b3);
            }
        }
        // k_step = 1
        {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        smem_addr(act_smem + stage * BM * BK + a_row * BK +
                                  gr_mma_swizzle_byte<BK>(a_row, 32 + a_col_base)));
#pragma unroll
            for (int mp = 0; mp < 4; ++mp) {
                const int br = warp_row * 64 + mp * 16 + b_row_off;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(wgt_smem + stage * BN * BK + br * BK +
                                      gr_mma_swizzle_byte<BK>(br, 32 + b_col_base)));
                mma_fp8_e4m3_f16acc_gr(tile_acc[2 * mp][0], tile_acc[2 * mp][1], a0, a1, a2, a3, b0,
                                       b1);
                mma_fp8_e4m3_f16acc_gr(tile_acc[2 * mp + 1][0], tile_acc[2 * mp + 1][1], a0, a1, a2,
                                       a3, b2, b3);
            }
        }
#pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_acc[mr][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_acc[mr][1]));
            acc[mr][0]      = fmaf(f0.x, s0, acc[mr][0]);
            acc[mr][1]      = fmaf(f0.y, s0, acc[mr][1]);
            acc[mr][2]      = fmaf(f1.x, s1, acc[mr][2]);
            acc[mr][3]      = fmaf(f1.y, s1, acc[mr][3]);
        }

        __syncthreads();
        const int next_k = k_tile + S;
        if (next_k < TILES_K) {
            stage_inputs(stage, next_k);
            cp_commit();
        }
    }

    // Reuse SMEM as stream-major s_out[BM=32][4][68] holding 0.5 * gate (feeds MUFU.TANH directly).
    constexpr int kDimStride = DIMS_CTA + 4;  // 68 floats
    static_assert(BM * 4 * kDimStride * static_cast<int>(sizeof(float)) <= S * (BM + BN) * BK);
    auto* s_out = reinterpret_cast<float*>(shared_raw);

    const int tl0         = warp_tok * 16 + acc_tok;
    const int tl1         = tl0 + 8;
    const int acc_col_off = 2 * (lane & 3);
#pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int local_row0  = warp_row * 64 + mr * 8 + acc_col_off;  // even
        const int dim         = local_row0 >> 2;                       // 0..63
        const int s0          = local_row0 & 3;                        // 0 or 2
        const int s1          = s0 + 1;                                // 1 or 3
        const float2 ws =
            bf16x2_bits_to_float2(load_vec<std::uint32_t>(up_scales + row_begin + local_row0));
        const float hwsx = 0.5f * ws.x;
        const float hwsy = 0.5f * ws.y;
        s_out[(tl0 * 4 + s0) * kDimStride + dim] = acc[mr][0] * hwsx;
        s_out[(tl0 * 4 + s1) * kDimStride + dim] = acc[mr][1] * hwsy;
        s_out[(tl1 * 4 + s0) * kDimStride + dim] = acc[mr][2] * hwsx;
        s_out[(tl1 * 4 + s1) * kDimStride + dim] = acc[mr][3] * hwsy;
    }
    __syncthreads();

    // Epilogue: 16 half-warps x 2 iters = 32 tokens. Issue Xn loads first so L2 latency overlaps
    // the 16 hardware MUFU.TANH evaluations (0.125 + 0.125 * tanh(0.5 * g)).
    const int hw      = tid >> 4;        // 0..15
    const int hl      = tid & 15;        // 0..15
    const int d_local = hl * 4;          // 0..60
    const int d_glob  = d_base + d_local;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int tl  = it * 16 + hw;
        const int tok = token_begin + tl;
        if (FullTokens || tok < tokens) {
            const __nv_bfloat16* xnt = xn + static_cast<std::int64_t>(tok) * kWidth;
            const uint2 x0 = load_vec<uint2>(xnt + 0 * kHidden + d_glob);
            const uint2 x1 = load_vec<uint2>(xnt + 1 * kHidden + d_glob);
            const uint2 x2 = load_vec<uint2>(xnt + 2 * kHidden + d_glob);
            const uint2 x3 = load_vec<uint2>(xnt + 3 * kHidden + d_glob);

            const float* sb = s_out + (tl * 4) * kDimStride + d_local;
            const float4 g0 = load_vec<float4>(sb + 0 * kDimStride);
            const float4 g1 = load_vec<float4>(sb + 1 * kDimStride);
            const float4 g2 = load_vec<float4>(sb + 2 * kDimStride);
            const float4 g3 = load_vec<float4>(sb + 3 * kDimStride);

            const float w0x = sig_quarter_from_half_gr(g0.x);
            const float w1x = sig_quarter_from_half_gr(g1.x);
            const float w2x = sig_quarter_from_half_gr(g2.x);
            const float w3x = sig_quarter_from_half_gr(g3.x);
            const float w0y = sig_quarter_from_half_gr(g0.y);
            const float w1y = sig_quarter_from_half_gr(g1.y);
            const float w2y = sig_quarter_from_half_gr(g2.y);
            const float w3y = sig_quarter_from_half_gr(g3.y);
            const float w0z = sig_quarter_from_half_gr(g0.z);
            const float w1z = sig_quarter_from_half_gr(g1.z);
            const float w2z = sig_quarter_from_half_gr(g2.z);
            const float w3z = sig_quarter_from_half_gr(g3.z);
            const float w0w = sig_quarter_from_half_gr(g0.w);
            const float w1w = sig_quarter_from_half_gr(g1.w);
            const float w2w = sig_quarter_from_half_gr(g2.w);
            const float w3w = sig_quarter_from_half_gr(g3.w);

            const float2 x0a = bf16x2_bits_to_float2(x0.x);
            const float2 x0b = bf16x2_bits_to_float2(x0.y);
            const float2 x1a = bf16x2_bits_to_float2(x1.x);
            const float2 x1b = bf16x2_bits_to_float2(x1.y);
            const float2 x2a = bf16x2_bits_to_float2(x2.x);
            const float2 x2b = bf16x2_bits_to_float2(x2.y);
            const float2 x3a = bf16x2_bits_to_float2(x3.x);
            const float2 x3b = bf16x2_bits_to_float2(x3.y);

            float m0 = w0x * x0a.x;
            m0       = fmaf(w1x, x1a.x, m0);
            m0       = fmaf(w2x, x2a.x, m0);
            m0       = fmaf(w3x, x3a.x, m0);

            float m1 = w0y * x0a.y;
            m1       = fmaf(w1y, x1a.y, m1);
            m1       = fmaf(w2y, x2a.y, m1);
            m1       = fmaf(w3y, x3a.y, m1);

            float m2 = w0z * x0b.x;
            m2       = fmaf(w1z, x1b.x, m2);
            m2       = fmaf(w2z, x2b.x, m2);
            m2       = fmaf(w3z, x3b.x, m2);

            float m3 = w0w * x0b.y;
            m3       = fmaf(w1w, x1b.y, m3);
            m3       = fmaf(w2w, x2b.y, m3);
            m3       = fmaf(w3w, x3b.y, m3);

            store_vec(mix + static_cast<std::int64_t>(tok) * kHidden + d_glob,
                      make_uint2(pack_bf16x2(m0, m1), pack_bf16x2(m2, m3)));

            if constexpr (DiscardXn) {
                // STG above depends on all four Xn loads, so after half-warp sync every lane in
                // this half-warp has completed reading its 128B line before hl==0 discards it.
                __syncwarp((tid & 16) ? 0xffff0000u : 0x0000ffffu);
                if (hl == 0) {
                    discard_l2_line(xnt + 0 * kHidden + d_base);
                    discard_l2_line(xnt + 1 * kHidden + d_base);
                    discard_l2_line(xnt + 2 * kHidden + d_base);
                    discard_l2_line(xnt + 3 * kHidden + d_base);
                }
            }
        }
    }
}

constexpr std::size_t align256_gr(std::size_t v) { return (v + 255u) & ~std::size_t(255u); }

}  // namespace

void gr_norm_quant(const float* X, std::int32_t tokens, const float* hc_norm,
                   const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj,
                   std::uint8_t* xn_q_codes, float* xn_q_scales, cudaStream_t stream) {
    if (tokens <= 0) throw std::invalid_argument("gr_norm_quant: tokens must be positive");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || xn_q_codes == nullptr ||
        xn_q_scales == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm_quant: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) || !aligned16(xn_q_codes) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm_quant: pointers must be 16-byte aligned");
    }
    if (inject != nullptr) {
        gr_norm_quant_kernel<true><<<static_cast<unsigned>(tokens), kThreads, 0, stream>>>(
            X, hc_norm, inject, Xn, inj, xn_q_codes, xn_q_scales, tokens);
    } else {
        gr_norm_quant_kernel<false><<<static_cast<unsigned>(tokens), kThreads, 0, stream>>>(
            X, hc_norm, nullptr, Xn, nullptr, xn_q_codes, xn_q_scales, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t gr_down_a8_scratch_bytes(std::int32_t tokens) {
    if (tokens <= 0) return 0;
    // SplitK partials only needed when T <= 768 (3 * T * 256 * 4 B = 1.5 MiB at T=512).
    if (tokens <= 768) {
        return align256_gr(static_cast<std::size_t>(kGrDownSplitK) *
                           static_cast<std::size_t>(tokens) * kDownRows * sizeof(float));
    }
    return 0;
}

void gr_down_a8_quant(const std::uint8_t* xn_q_codes, const float* xn_q_scales, std::int32_t tokens,
                      const std::uint8_t* down_codes, const __nv_bfloat16* down_scales,
                      std::uint8_t* r_q_codes, float* r_q_scales, void* scratch,
                      std::size_t scratch_bytes, cudaStream_t stream, bool discard_xn_q) {
    if (tokens <= 0) throw std::invalid_argument("gr_down_a8_quant: tokens must be positive");
    if (xn_q_codes == nullptr || xn_q_scales == nullptr || down_codes == nullptr ||
        down_scales == nullptr || r_q_codes == nullptr || r_q_scales == nullptr) {
        throw std::invalid_argument("gr_down_a8_quant: null pointer");
    }
    if (!aligned16(xn_q_codes) || !aligned16(down_codes) || !aligned16(r_q_codes)) {
        throw std::invalid_argument("gr_down_a8_quant: pointers must be 16-byte aligned");
    }
    const bool can_discard =
        discard_xn_q && ((reinterpret_cast<std::uintptr_t>(xn_q_codes) & 127u) == 0u);
    const int token_tiles = (tokens + 15) / 16;
    const bool use_splitk = (tokens <= 768) && (scratch != nullptr) &&
                            (scratch_bytes >= gr_down_a8_scratch_bytes(tokens));
    const bool full_toks  = ((tokens % 16) == 0);
    auto launch_bn256 = [&]<int SplitK, bool Full, bool Discard>() {
        const unsigned grid = static_cast<unsigned>(SplitK * token_tiles);
        gr_down_a8_bn256_kernel<SplitK, Full, Discard><<<grid, 256, 0, stream>>>(
            xn_q_codes, xn_q_scales, down_codes, down_scales, tokens,
            SplitK > 1 ? static_cast<float*>(scratch) : nullptr, r_q_codes, r_q_scales);
        if constexpr (SplitK > 1) {
            const unsigned rgrid = static_cast<unsigned>((tokens + 3) / 4);
            gr_down_splitk_reduce_quant_kernel<SplitK><<<rgrid, 128, 0, stream>>>(
                static_cast<const float*>(scratch), down_scales, tokens, r_q_codes, r_q_scales);
        }
    };
    if (use_splitk) {
        if (full_toks) {
            if (can_discard) launch_bn256.template operator()<kGrDownSplitK, true, true>();
            else launch_bn256.template operator()<kGrDownSplitK, true, false>();
        } else {
            if (can_discard) launch_bn256.template operator()<kGrDownSplitK, false, true>();
            else launch_bn256.template operator()<kGrDownSplitK, false, false>();
        }
    } else {
        if (full_toks) {
            if (can_discard) launch_bn256.template operator()<1, true, true>();
            else launch_bn256.template operator()<1, true, false>();
        } else {
            if (can_discard) launch_bn256.template operator()<1, false, true>();
            else launch_bn256.template operator()<1, false, false>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void gr_up_mix_a8(const std::uint8_t* r_q_codes, const float* r_q_scales, std::int32_t tokens,
                  const std::uint8_t* up_codes, const __nv_bfloat16* up_scales,
                  const __nv_bfloat16* Xn, __nv_bfloat16* mix, cudaStream_t stream,
                  bool discard_xn) {
    if (tokens <= 0) throw std::invalid_argument("gr_up_mix_a8: tokens must be positive");
    if (r_q_codes == nullptr || r_q_scales == nullptr || up_codes == nullptr ||
        up_scales == nullptr || Xn == nullptr || mix == nullptr) {
        throw std::invalid_argument("gr_up_mix_a8: null pointer");
    }
    if (!aligned16(r_q_codes) || !aligned16(up_codes) || !aligned16(Xn) || !aligned16(mix)) {
        throw std::invalid_argument("gr_up_mix_a8: pointers must be 16-byte aligned");
    }
    const bool can_discard =
        discard_xn && ((reinterpret_cast<std::uintptr_t>(Xn) & 127u) == 0u);
    const bool full_toks   = ((tokens % 32) == 0);
    const int token_tiles  = (tokens + 31) / 32;
    const unsigned grid    = static_cast<unsigned>(32 * token_tiles);

    if (full_toks) {
        if (can_discard) {
            gr_up_mix_a8_kernel<true, true, true><<<grid, 256, 0, stream>>>(
                r_q_codes, r_q_scales, up_codes, up_scales, Xn, mix, tokens);
        } else {
            gr_up_mix_a8_kernel<true, false, true><<<grid, 256, 0, stream>>>(
                r_q_codes, r_q_scales, up_codes, up_scales, Xn, mix, tokens);
        }
    } else {
        if (can_discard) {
            gr_up_mix_a8_kernel<false, true, true><<<grid, 256, 0, stream>>>(
                r_q_codes, r_q_scales, up_codes, up_scales, Xn, mix, tokens);
        } else {
            gr_up_mix_a8_kernel<false, false, true><<<grid, 256, 0, stream>>>(
                r_q_codes, r_q_scales, up_codes, up_scales, Xn, mix, tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t gr_read_a8_scratch_bytes(std::int32_t tokens) {
    if (tokens <= 0) return 0;
    const std::size_t r_codes  = align256_gr(static_cast<std::size_t>(tokens) * kDownRows);
    const std::size_t r_scales = align256_gr(static_cast<std::size_t>(tokens) * 4u * sizeof(float));
    return r_codes + r_scales + gr_down_a8_scratch_bytes(tokens);
}

void gr_read_a8_prequantized(const std::uint8_t* xn_q_codes, const float* xn_q_scales,
                             const __nv_bfloat16* Xn, std::int32_t tokens,
                             const std::uint8_t* down_codes, const __nv_bfloat16* down_scales,
                             const std::uint8_t* up_codes, const __nv_bfloat16* up_scales,
                             __nv_bfloat16* mix, void* scratch, std::size_t scratch_bytes,
                             cudaStream_t stream, bool discard_xn_q, bool discard_xn) {
    const std::size_t r_codes_bytes  = align256_gr(static_cast<std::size_t>(tokens) * kDownRows);
    const std::size_t r_scales_bytes = align256_gr(static_cast<std::size_t>(tokens) * 4u * sizeof(float));
    const std::size_t min_need       = r_codes_bytes + r_scales_bytes;
    if (scratch == nullptr || scratch_bytes < min_need) {
        throw std::invalid_argument("gr_read_a8_prequantized: scratch buffer too small");
    }
    auto* base       = static_cast<std::uint8_t*>(scratch);
    auto* r_q_codes  = base;
    auto* r_q_scales = reinterpret_cast<float*>(base + r_codes_bytes);
    void* down_ws    = (scratch_bytes > min_need) ? (base + min_need) : nullptr;
    const std::size_t down_ws_bytes = scratch_bytes - min_need;

    gr_down_a8_quant(xn_q_codes, xn_q_scales, tokens, down_codes, down_scales, r_q_codes,
                     r_q_scales, down_ws, down_ws_bytes, stream, discard_xn_q);
    gr_up_mix_a8(r_q_codes, r_q_scales, tokens, up_codes, up_scales, Xn, mix, stream, discard_xn);
}

} // namespace qwengine::kernels
