// PLE kernels for Qwen4-35B-A3B: FP8 E4M3 n-gram row dequantization, the gated value / dilated
// conv mixer, and the conv-state fold used by speculative rollback.
#include "kernels/ple/ple.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using dims::kHidden;
using dims::kPleConvState;
using dims::kStreamHidden;

inline constexpr int kTokenRawBytes  = dims::kPleHeads * dims::kPleRowBytes;  // 16 * 128 = 2048
inline constexpr int kDequantThreads = kHidden / 8;                           // 256
inline constexpr float kPleInvFp8Max = 1.0F / 448.0F;
inline constexpr float kPleHolderFac = 448.0F / 60000.0F;
static_assert(kTokenRawBytes == kHidden);
static_assert(dims::kPleHeadDim * dims::kPleHeads == kHidden);

__device__ __forceinline__ uint2 load_relaxed_sys_u2(const void* p) {
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4_ple(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float4 ld_cs_f4_ple(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void st_cs_f4_ple(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n"
                 :
                 : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint2 ple_quantize_block64_8elems(const float (&v)[8], int tid,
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
    const float scale   = maximum > 0.0F ? fmaxf(maximum * kPleInvFp8Max, l1 * kPleHolderFac) : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    scale_out           = scale;
    const std::uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inverse, v[1] * inverse),
                                                      __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inverse, v[3] * inverse),
                                                      __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(v[4] * inverse, v[5] * inverse),
                                                      __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(v[6] * inverse, v[7] * inverse),
                                                      __NV_SATFINITE, __NV_E4M3);
    return make_uint2(static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
                      static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
}

// One CTA per token: 256 threads x 8 FP8 elements = 2048 BF16 outputs (+ optional block-64 E4M3).
template <bool QuantA8>
__launch_bounds__(kDequantThreads) __global__ void ple_dequant_fp8_kernel(
    const std::uint8_t* rows, float scale, __nv_bfloat16* E, std::uint8_t* e_q_codes,
    float* e_q_scales, std::int32_t T) {
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint8_t* src = rows + static_cast<std::int64_t>(t) * kTokenRawBytes + tid * 8;
    const uint2 q           = load_relaxed_sys_u2(src);
    pdl_wait();

    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
    [[maybe_unused]] float rounded[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2] = __float2bfloat16_rn(b.x * scale);
        out[4 * i + 3] = __float2bfloat16_rn(b.y * scale);
        if constexpr (QuantA8) {
            rounded[4 * i + 0] = __bfloat162float(out[4 * i + 0]);
            rounded[4 * i + 1] = __bfloat162float(out[4 * i + 1]);
            rounded[4 * i + 2] = __bfloat162float(out[4 * i + 2]);
            rounded[4 * i + 3] = __bfloat162float(out[4 * i + 3]);
        }
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
    if constexpr (QuantA8) {
        float q_sc = 0.0f;
        const uint2 qp = ple_quantize_block64_8elems(rounded, tid, q_sc);
        store_vec(e_q_codes + static_cast<std::int64_t>(t) * kHidden + tid * 8, qp);
        if ((tid & 7) == 0) {
            e_q_scales[static_cast<std::int64_t>(tid >> 3) * T + t] = q_sc;
        }
    } else {
        (void)e_q_codes;
        (void)e_q_scales;
        (void)T;
    }
}

// One CTA per token: 256 threads = 16 heads x 16 threads/head (each thread loads 8 FP8 bytes =
// 128 B coalesced per half-warp directly from VRAM-resident PLE table and writes 8 BF16 outputs).
template <bool QuantA8>
__launch_bounds__(kDequantThreads) __global__ void ple_gather_dequant_fp8_kernel(
    PleDeviceTable table, const std::int32_t* __restrict__ tokens,
    const std::int32_t* __restrict__ history_dev, std::int32_t prev1_host, std::int32_t prev2_host,
    __nv_bfloat16* __restrict__ E, std::uint8_t* __restrict__ e_q_codes,
    float* __restrict__ e_q_scales, std::int32_t T) {
    pdl_wait();
    pdl_trigger();
    tokens = pdl_coherent(tokens);
    if (history_dev != nullptr) { history_dev = pdl_coherent(history_dev); }

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid >> 4;  // 0..15
    const int sub  = tid & 15;  // 0..15 (8 bytes per thread -> 128 B row)

    const std::int32_t p1 = history_dev != nullptr ? history_dev[0] : prev1_host;
    const std::int32_t p2 = history_dev != nullptr ? history_dev[1] : prev2_host;

    const std::int32_t x0     = tokens[t];
    const std::int32_t h1     = (t == 0) ? p1 : tokens[t - 1];
    const std::int32_t h2_raw = (t == 0) ? p2 : (t == 1 ? p1 : tokens[t - 2]);
    const std::int32_t h2     = (h1 == table.eos) ? table.eos : h2_raw;

    const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * table.multipliers[0]) ^
                                (static_cast<std::int64_t>(h1) * table.multipliers[1]);
    const std::int64_t mixed  = (head < 8)
                                    ? mixed2
                                    : (mixed2 ^ (static_cast<std::int64_t>(h2) * table.multipliers[2]));
    const std::uint64_t row =
        static_cast<std::uint64_t>(mixed % table.head_sizes[head] + table.head_offsets[head]);

    const std::uint8_t* src =
        table.data + row * static_cast<std::uint64_t>(dims::kPleRowBytes) + sub * 8;
    const uint2 q = *reinterpret_cast<const uint2*>(src);

    const float scale            = table.weight_scale;
    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
    [[maybe_unused]] float rounded[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2] = __float2bfloat16_rn(b.x * scale);
        out[4 * i + 3] = __float2bfloat16_rn(b.y * scale);
        if constexpr (QuantA8) {
            rounded[4 * i + 0] = __bfloat162float(out[4 * i + 0]);
            rounded[4 * i + 1] = __bfloat162float(out[4 * i + 1]);
            rounded[4 * i + 2] = __bfloat162float(out[4 * i + 2]);
            rounded[4 * i + 3] = __bfloat162float(out[4 * i + 3]);
        }
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
    if constexpr (QuantA8) {
        float q_sc = 0.0f;
        const uint2 qp = ple_quantize_block64_8elems(rounded, tid, q_sc);
        store_vec(e_q_codes + static_cast<std::int64_t>(t) * kHidden + tid * 8, qp);
        if ((tid & 7) == 0) {
            e_q_scales[static_cast<std::int64_t>(tid >> 3) * T + t] = q_sc;
        }
    } else {
        (void)e_q_codes;
        (void)e_q_scales;
        (void)T;
    }
}

// Batched n-gram hash + gather + BF16 dequant: grid = (T_per_seq, B), block = 256.
__launch_bounds__(kDequantThreads) __global__ void ple_gather_dequant_fp8_batched_kernel(
    PleDeviceTable table, const std::int32_t* __restrict__ tokens, std::int32_t T_per_seq,
    const std::int32_t* __restrict__ history_dev, const std::int32_t* __restrict__ active_slots,
    __nv_bfloat16* __restrict__ E) {
    pdl_wait();
    pdl_trigger();
    tokens      = pdl_coherent(tokens);
    history_dev = pdl_coherent(history_dev);
    if (active_slots != nullptr) { active_slots = pdl_coherent(active_slots); }

    const int t        = static_cast<int>(blockIdx.x);
    const int b        = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x);
    const int head     = tid >> 4;
    const int sub      = tid & 15;
    const std::int64_t out_row = static_cast<std::int64_t>(b) * T_per_seq + t;

    const std::int32_t hist_slot = active_slots != nullptr ? active_slots[b] : b;
    if (hist_slot < 0) {
        *reinterpret_cast<uint4*>(E + out_row * kHidden + tid * 8) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const std::int32_t* seq_hist   = history_dev + static_cast<std::int64_t>(hist_slot) * 2;
    const std::int32_t* seq_tokens = tokens + static_cast<std::int64_t>(b) * T_per_seq;
    const std::int32_t p1          = seq_hist[0];
    const std::int32_t p2          = seq_hist[1];

    const std::int32_t x0     = seq_tokens[t];
    const std::int32_t h1     = (t == 0) ? p1 : seq_tokens[t - 1];
    const std::int32_t h2_raw = (t == 0) ? p2 : (t == 1 ? p1 : seq_tokens[t - 2]);
    const std::int32_t h2     = (h1 == table.eos) ? table.eos : h2_raw;

    const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * table.multipliers[0]) ^
                                (static_cast<std::int64_t>(h1) * table.multipliers[1]);
    const std::int64_t mixed =
        (head < 8) ? mixed2 : (mixed2 ^ (static_cast<std::int64_t>(h2) * table.multipliers[2]));
    const std::uint64_t row =
        static_cast<std::uint64_t>(mixed % table.head_sizes[head] + table.head_offsets[head]);

    const std::uint8_t* src =
        table.data + row * static_cast<std::uint64_t>(dims::kPleRowBytes) + sub * 8;
    const uint2 q = *reinterpret_cast<const uint2*>(src);

    const float scale            = table.weight_scale;
    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b2 = static_cast<float2>(hi);
        out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2] = __float2bfloat16_rn(b2.x * scale);
        out[4 * i + 3] = __float2bfloat16_rn(b2.y * scale);
    }
    *reinterpret_cast<uint4*>(E + out_row * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// Packed multi-sequence n-gram hash + gather + BF16 dequant: grid = (max_Tk, num_seqs), block = 256.
__launch_bounds__(kDequantThreads) __global__ void ple_gather_dequant_fp8_packed_kernel(
    PleDeviceTable table, const std::int32_t* __restrict__ tokens, PlePackedSeqTable seqs,
    __nv_bfloat16* __restrict__ E) {
    pdl_wait();
    pdl_trigger();
    tokens = pdl_coherent(tokens);

    const int t   = static_cast<int>(blockIdx.x);
    const int si  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (si >= seqs.num_seqs) { return; }
    const PlePackedSeqDesc desc = seqs.seqs[si];
    if (t >= desc.length) { return; }

    const int head             = tid >> 4;
    const int sub              = tid & 15;
    const std::int64_t out_row = static_cast<std::int64_t>(desc.offset) + t;

    const std::int32_t* seq_tokens = tokens + desc.offset;
    const std::int32_t p1          = desc.prev1;
    const std::int32_t p2          = desc.prev2;

    const std::int32_t x0     = seq_tokens[t];
    const std::int32_t h1     = (t == 0) ? p1 : seq_tokens[t - 1];
    const std::int32_t h2_raw = (t == 0) ? p2 : (t == 1 ? p1 : seq_tokens[t - 2]);
    const std::int32_t h2     = (h1 == table.eos) ? table.eos : h2_raw;

    const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * table.multipliers[0]) ^
                                (static_cast<std::int64_t>(h1) * table.multipliers[1]);
    const std::int64_t mixed =
        (head < 8) ? mixed2 : (mixed2 ^ (static_cast<std::int64_t>(h2) * table.multipliers[2]));
    const std::uint64_t row =
        static_cast<std::uint64_t>(mixed % table.head_sizes[head] + table.head_offsets[head]);

    const std::uint8_t* src =
        table.data + row * static_cast<std::uint64_t>(dims::kPleRowBytes) + sub * 8;
    const uint2 q = *reinterpret_cast<const uint2*>(src);

    const float scale            = table.weight_scale;
    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x          = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x          = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a  = static_cast<float2>(lo);
        const float2 b2 = static_cast<float2>(hi);
        out[4 * i + 0]  = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1]  = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2]  = __float2bfloat16_rn(b2.x * scale);
        out[4 * i + 3]  = __float2bfloat16_rn(b2.y * scale);
    }
    *reinterpret_cast<uint4*>(E + out_row * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// Tree n-gram hash + gather + BF16 dequant: grid = M, block = 256.
__launch_bounds__(kDequantThreads) __global__ void ple_gather_dequant_fp8_tree_kernel(
    PleDeviceTable table, const SpecTreeDesc* __restrict__ tree,
    const std::int32_t* __restrict__ history_dev_pool, __nv_bfloat16* __restrict__ E) {
    pdl_wait();
    pdl_trigger();
    tree             = pdl_coherent(tree);
    history_dev_pool = pdl_coherent(history_dev_pool);

    const int u    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid >> 4;
    const int sub  = tid & 15;

    const std::int32_t slot = tree->active_slot;
    if (slot < 0 || u >= tree->num_nodes) {
        *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(u) * kHidden + tid * 8) =
            make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const std::int32_t* seq_hist = history_dev_pool + static_cast<std::int64_t>(slot) * 2;
    const std::int32_t p1        = seq_hist[0];
    const std::int32_t p2        = seq_hist[1];

    const std::int32_t x0     = tree->tokens[u];
    const int par1            = (u == 0) ? -1 : tree->parent[u];
    const std::int32_t h1     = (par1 < 0) ? p1 : tree->tokens[par1];
    const int par2            = (par1 <= 0) ? -1 : tree->parent[par1];
    const std::int32_t h2_raw = (par1 < 0) ? p2 : ((par2 < 0) ? p1 : tree->tokens[par2]);
    const std::int32_t h2     = (h1 == table.eos) ? table.eos : h2_raw;

    const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * table.multipliers[0]) ^
                                (static_cast<std::int64_t>(h1) * table.multipliers[1]);
    const std::int64_t mixed =
        (head < 8) ? mixed2 : (mixed2 ^ (static_cast<std::int64_t>(h2) * table.multipliers[2]));
    const std::uint64_t row =
        static_cast<std::uint64_t>(mixed % table.head_sizes[head] + table.head_offsets[head]);

    const std::uint8_t* src =
        table.data + row * static_cast<std::uint64_t>(dims::kPleRowBytes) + sub * 8;
    const uint2 q = *reinterpret_cast<const uint2*>(src);

    const float scale            = table.weight_scale;
    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x          = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x          = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a  = static_cast<float2>(lo);
        const float2 b2 = static_cast<float2>(hi);
        out[4 * i + 0]  = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1]  = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2]  = __float2bfloat16_rn(b2.x * scale);
        out[4 * i + 3]  = __float2bfloat16_rn(b2.y * scale);
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(u) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// ---------------------------------------------------------------- ple_mix

inline constexpr int kMixThreads   = 256;
inline constexpr int kMixPerThread = kHidden / kMixThreads;  // 8
static_assert(kMixPerThread * kMixThreads == kHidden);

// Deterministic block sum (fixed shuffle tree, warps summed in order); result in every thread.
__device__ __forceinline__ float ple_block_sum(float v, float* red) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, offset); }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = v; }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kMixThreads / 32; ++w) { s += red[w]; }
    return s;
}

// Deterministic block sum2 (fixed shuffle tree, warps summed in order); result in every thread.
__device__ __forceinline__ float2 ple_block_sum2(float a, float b, float2* red) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, offset);
        b += __shfl_xor_sync(0xffffffffu, b, offset);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = make_float2(a, b); }
    __syncthreads();
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int w = 0; w < kMixThreads / 32; ++w) {
        const float2 r = red[w];
        sa += r.x;
        sb += r.y;
    }
    return make_float2(sa, sb);
}

__device__ __forceinline__ float silu_tanh_ple(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return x * fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Phase 1, one CTA per (stream s, token t): vectorized uint4/float4 Kn, Qn, gate, GV and c.
template <bool DiscardK>
__launch_bounds__(kMixThreads) __global__
    void ple_gate_kernel(const float* __restrict__ X, const __nv_bfloat16* __restrict__ K,
                         const __nv_bfloat16* __restrict__ V, PleMixWeights w,
                         __nv_bfloat16* __restrict__ c_record, float* __restrict__ gate_sig) {
    __shared__ float2 red2[kMixThreads / 32];
    __shared__ float red[kMixThreads / 32];
    pdl_wait();
    pdl_trigger();
    X             = pdl_coherent(X);
    K             = pdl_coherent(K);
    V             = pdl_coherent(V);
    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * kMixPerThread;  // 8 contiguous dims per thread (16B/32B aligned)
    const std::int64_t group = static_cast<std::int64_t>(t) * kStreamHidden + s * kHidden;
    const float* nk          = w.norm_key + s * kHidden + d0;
    const float* nq          = w.norm_query + s * kHidden + d0;
    const float* nc          = w.norm_conv + s * kHidden + d0;

    const uint4 k_raw  = ld_cs_u4_ple(K + group + d0);
    const float2 k01   = bf16x2_bits_to_float2(k_raw.x);
    const float2 k23   = bf16x2_bits_to_float2(k_raw.y);
    const float2 k45   = bf16x2_bits_to_float2(k_raw.z);
    const float2 k67   = bf16x2_bits_to_float2(k_raw.w);
    const float kv[8]  = {k01.x, k01.y, k23.x, k23.y, k45.x, k45.y, k67.x, k67.y};

    const float4 xa    = load_vec<float4>(X + group + d0);
    const float4 xb    = load_vec<float4>(X + group + d0 + 4);
    const float xv[8]  = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};

    float sk = 0.0f, sx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sk = fmaf(kv[i], kv[i], sk);
        sx = fmaf(xv[i], xv[i], sx);
    }
    const float2 sums = ple_block_sum2(sk, sx, red2);
    if constexpr (DiscardK) {
        // ple_block_sum2 synchronized all 256 threads after loading K into registers.
        if (tid < 32) { discard_l2_line(K + group + tid * 64); }
    }
    const float rk = rsqrtf(sums.x / static_cast<float>(kHidden) + dims::kRmsEps);
    const float rx = rsqrtf(sums.y / static_cast<float>(kHidden) + dims::kRmsEps);

    const float4 nka  = load_vec<float4>(nk);
    const float4 nkb  = load_vec<float4>(nk + 4);
    const float4 nqa  = load_vec<float4>(nq);
    const float4 nqb  = load_vec<float4>(nq + 4);
    const float nk_v[8] = {nka.x, nka.y, nka.z, nka.w, nkb.x, nkb.y, nkb.z, nkb.w};
    const float nq_v[8] = {nqa.x, nqa.y, nqa.z, nqa.w, nqb.x, nqb.y, nqb.z, nqb.w};

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float kn = round_bf16(kv[i] * rk * nk_v[i]);
        const float qn = round_bf16(xv[i] * rx * nq_v[i]);
        dot = fmaf(kn, qn, dot);
    }
    dot = ple_block_sum(dot, red);

    float g = dot / 45.254833995939045f;  // sqrt(2048)
    g       = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sig = 1.0f / (1.0f + expf(-g));

    const uint4 v_raw  = load_vec<uint4>(V + static_cast<std::int64_t>(t) * kHidden + d0);
    const float2 v01   = bf16x2_bits_to_float2(v_raw.x);
    const float2 v23   = bf16x2_bits_to_float2(v_raw.y);
    const float2 v45   = bf16x2_bits_to_float2(v_raw.z);
    const float2 v67   = bf16x2_bits_to_float2(v_raw.w);
    const float vv[8]  = {v01.x, v01.y, v23.x, v23.y, v45.x, v45.y, v67.x, v67.y};
    float gv[8];
    float sg = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        gv[i] = round_bf16(sig * vv[i]);
        sg    = fmaf(gv[i], gv[i], sg);
    }
    sg             = ple_block_sum(sg, red);
    const float rc = rsqrtf(sg / static_cast<float>(kHidden) + dims::kRmsEps);

    const float4 nca    = load_vec<float4>(nc);
    const float4 ncb    = load_vec<float4>(nc + 4);
    const float nc_v[8] = {nca.x, nca.y, nca.z, nca.w, ncb.x, ncb.y, ncb.z, ncb.w};
    const uint4 c_out   = make_uint4(
        pack_bf16x2(gv[0] * rc * nc_v[0], gv[1] * rc * nc_v[1]),
        pack_bf16x2(gv[2] * rc * nc_v[2], gv[3] * rc * nc_v[3]),
        pack_bf16x2(gv[4] * rc * nc_v[4], gv[5] * rc * nc_v[5]),
        pack_bf16x2(gv[6] * rc * nc_v[6], gv[7] * rc * nc_v[7]));
    store_vec(c_record + group + d0, c_out);
    if (tid == 0) { gate_sig[t * dims::kStreams + s] = sig; }
}

inline constexpr int kConvThreads    = 256;
inline constexpr int kChunksPerToken = kStreamHidden / 8;  // 1024

__device__ __forceinline__ void bf16x8_to_float(const uint4& packed, float (&out)[8]) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

// Phase 2, one thread per (token, 8 channels): GV + silu(dilated conv over c), added to X.
__launch_bounds__(kConvThreads) __global__
    void ple_conv_kernel(float* X, const __nv_bfloat16* V, const float* conv_weight,
                         const __nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                         const float* gate_sig, std::int32_t T) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(T) * kChunksPerToken) { return; }
    const int t     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
    const int ch0   = chunk * 8;
    const int s     = ch0 / kHidden;
    const int d0    = ch0 - s * kHidden;

    const float sig = gate_sig[t * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(*reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(t) * kHidden + d0),
                    v);

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps; ++j) {
        const int p              = t - kPleConvState + j * dims::kPleConvDilation;
        const __nv_bfloat16* src = p >= 0
                                       ? c_record + static_cast<std::int64_t>(p) * kStreamHidden
                                       : conv_state + (kPleConvState + p) * kStreamHidden;
        bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
    }

    float* x         = X + static_cast<std::int64_t>(t) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
    float delta[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = silu_tanh_ple(acc);
        delta[e]        = gv + act;
    }
    float4 x0 = load_vec<float4>(x);
    float4 x1 = load_vec<float4>(x + 4);
    x0.x += delta[0]; x0.y += delta[1]; x0.z += delta[2]; x0.w += delta[3];
    x1.x += delta[4]; x1.y += delta[5]; x1.z += delta[6]; x1.w += delta[7];
    store_vec(x, x0);
    store_vec(x + 4, x1);
}

// Fused Phase 2 + Layer-1 attn_gr norm + inject + optional block-64 E4M3 quantization!
// Grid: T CTAs (1 CTA per token), Block: 256 threads (8 warps, 8 contiguous dims/thread).
template <bool QuantA8>
__launch_bounds__(kMixThreads) __global__ void ple_conv_gr_norm_quant_kernel(
    float* __restrict__ X, const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ conv_weight, const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ c_record, const float* __restrict__ gate_sig,
    const float* __restrict__ hc_norm, const __nv_bfloat16* __restrict__ inject,
    __nv_bfloat16* __restrict__ Xn, float* __restrict__ inj_out,
    std::uint8_t* __restrict__ xn_q_codes, float* __restrict__ xn_q_scales, std::int32_t T) {
    constexpr int kWarps = kMixThreads / 32;  // 8
    __shared__ float s_sq[dims::kStreams][kWarps];
    __shared__ float4 s_dot[kWarps];

    const int t          = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int d0         = tid * 8;
    const float4 sig4    = load_vec<float4>(gate_sig + static_cast<std::int64_t>(t) * dims::kStreams);
    const float sigs[4]  = {sig4.x, sig4.y, sig4.z, sig4.w};

    // Load V[t][d0..d0+7] ONCE across all 4 streams.
    float v[8];
    bf16x8_to_float(load_vec<uint4>(V + static_cast<std::int64_t>(t) * kHidden + d0), v);

    float* xt          = X + static_cast<std::int64_t>(t) * kStreamHidden;
    __nv_bfloat16* xnt = Xn + static_cast<std::int64_t>(t) * kStreamHidden;
    std::uint8_t* xqt  = QuantA8 ? (xn_q_codes + static_cast<std::int64_t>(t) * kStreamHidden) : nullptr;
    float dot[4]       = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        const int ch0   = s * kHidden + d0;
        const float sig = sigs[s];
        float taps[dims::kPleConvTaps][8];
#pragma unroll
        for (int j = 0; j < dims::kPleConvTaps; ++j) {
            const int p              = t - kPleConvState + j * dims::kPleConvDilation;
            const __nv_bfloat16* src = p >= 0
                                           ? c_record + static_cast<std::int64_t>(p) * kStreamHidden
                                           : conv_state + (kPleConvState + p) * kStreamHidden;
            bf16x8_to_float(load_vec<uint4>(src + ch0), taps[j]);
        }

        auto* x4         = reinterpret_cast<float4*>(xt + ch0);
        const float4 xa  = ld_cs_f4_ple(x4);
        const float4 xb  = ld_cs_f4_ple(x4 + 1);
        float xn_v[8]    = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float4 wt = wv[e];
            float acc       = 0.0f;
            acc             = fmaf(wt.x, taps[0][e], acc);
            acc             = fmaf(wt.y, taps[1][e], acc);
            acc             = fmaf(wt.z, taps[2][e], acc);
            acc             = fmaf(wt.w, taps[3][e], acc);
            const float gv  = round_bf16(sig * v[e]);
            const float act = silu_tanh_ple(acc);
            xn_v[e] += gv + act;
        }
        st_cs_f4_ple(x4, make_float4(xn_v[0], xn_v[1], xn_v[2], xn_v[3]));
        st_cs_f4_ple(x4 + 1, make_float4(xn_v[4], xn_v[5], xn_v[6], xn_v[7]));

        // Fused Layer-1 attn_gr RMSNorm + BF16 Xn + optional block-64 E4M3 quant + inject dot!
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sq = fmaf(xn_v[e], xn_v[e], sq);
        sq = warp_sum(sq);
        if (lane == 0) s_sq[s][warp] = sq;
        __syncthreads();

        float total_sq = 0.0f;
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) total_sq += s_sq[s][ww];
        const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + dims::kRmsEps);

        const float4 ha  = load_vec<float4>(hc_norm + ch0);
        const float4 hb  = load_vec<float4>(hc_norm + ch0 + 4);
        const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        std::uint32_t packed[4];
        float rounded[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(xn_v[i] * inv_rms * h[i]);
            const __nv_bfloat16 hi = __float2bfloat16_rn(xn_v[i + 1] * inv_rms * h[i + 1]);
            rounded[i]             = __bfloat162float(lo);
            rounded[i + 1]         = __bfloat162float(hi);
            packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                            (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
        store_vec(xnt + ch0, make_uint4(packed[0], packed[1], packed[2], packed[3]));

        if constexpr (QuantA8) {
            float q_sc = 0.0f;
            const uint2 qp = ple_quantize_block64_8elems(rounded, tid, q_sc);
            store_vec(xqt + ch0, qp);
            if ((tid & 7) == 0) {
                const std::int64_t kb = static_cast<std::int64_t>(s) * (kHidden / 64) + (tid >> 3);
                xn_q_scales[kb * T + t] = q_sc;
            }
        }

#pragma unroll
        for (int r = 0; r < dims::kStreams; ++r) {
            const uint4 iw = load_vec<uint4>(inject + static_cast<std::int64_t>(r) * kStreamHidden + ch0);
            const float2 w0 = bf16x2_bits_to_float2(iw.x);
            const float2 w1 = bf16x2_bits_to_float2(iw.y);
            const float2 w2 = bf16x2_bits_to_float2(iw.z);
            const float2 w3 = bf16x2_bits_to_float2(iw.w);
            const float wf[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
#pragma unroll
            for (int e = 0; e < 8; ++e) dot[r] = fmaf(wf[e], rounded[e], dot[r]);
        }
    }

    const float d0_w = warp_sum(dot[0]);
    const float d1_w = warp_sum(dot[1]);
    const float d2_w = warp_sum(dot[2]);
    const float d3_w = warp_sum(dot[3]);
    if (lane == 0) s_dot[warp] = make_float4(d0_w, d1_w, d2_w, d3_w);
    __syncthreads();
    if (tid == 0) {
        float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) {
            const float4 p = s_dot[ww];
            total.x += p.x; total.y += p.y; total.z += p.z; total.w += p.w;
        }
        store_vec(inj_out + static_cast<std::int64_t>(t) * dims::kStreams,
                  make_float4(2.0f * sigmoid(total.x * 0.25f), 2.0f * sigmoid(total.y * 0.25f),
                              2.0f * sigmoid(total.z * 0.25f), 2.0f * sigmoid(total.w * 0.25f)));
    }
}

// Batched Phase 2: one thread per (global_token, 8 channels), reading per-slot conv_state.
__launch_bounds__(kConvThreads) __global__
    void ple_conv_batched_kernel(float* X, const __nv_bfloat16* V, const float* conv_weight,
                                 const __nv_bfloat16* conv_state_pool,
                                 const __nv_bfloat16* c_record, const float* gate_sig,
                                 const std::int32_t* active_slots, std::int32_t B,
                                 std::int32_t T_per_seq) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    if (active_slots != nullptr) { active_slots = pdl_coherent(active_slots); }
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t total_T = B * T_per_seq;
    if (idx >= static_cast<std::int64_t>(total_T) * kChunksPerToken) { return; }
    const int gt    = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(gt) * kChunksPerToken);
    const int b     = gt / T_per_seq;
    const int t     = gt - b * T_per_seq;
    const int slot  = active_slots != nullptr ? active_slots[b] : b;
    if (slot < 0) { return; }

    const int ch0 = chunk * 8;
    const int s   = ch0 / kHidden;
    const int d0  = ch0 - s * kHidden;

    const float sig = gate_sig[gt * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(
        *reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(gt) * kHidden + d0), v);

    const __nv_bfloat16* seq_conv_state =
        conv_state_pool + static_cast<std::int64_t>(slot) * kPleConvState * kStreamHidden;
    const __nv_bfloat16* seq_c_record =
        c_record + static_cast<std::int64_t>(b) * T_per_seq * kStreamHidden;

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps; ++j) {
        const int p              = t - kPleConvState + j * dims::kPleConvDilation;
        const __nv_bfloat16* src = p >= 0
                                       ? seq_c_record + static_cast<std::int64_t>(p) * kStreamHidden
                                       : seq_conv_state + (kPleConvState + p) * kStreamHidden;
        bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
    }

    float* x         = X + static_cast<std::int64_t>(gt) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = acc / (1.0f + expf(-acc));
        x[e] += gv + act;
    }
}

// Packed multi-sequence Phase 2: blockIdx.y = sequence index, reading per-slot conv_state (or zero
// on cold_start != 0).
__launch_bounds__(kConvThreads) __global__
    void ple_conv_packed_kernel(float* X, const __nv_bfloat16* V, const float* conv_weight,
                                const __nv_bfloat16* conv_state_pool,
                                const __nv_bfloat16* c_record, const float* gate_sig,
                                PlePackedSeqTable seqs) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    const int si = static_cast<int>(blockIdx.y);
    if (si >= seqs.num_seqs) { return; }
    const PlePackedSeqDesc desc = seqs.seqs[si];
    if (desc.active_slot < 0) { return; }
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(desc.length) * kChunksPerToken) { return; }
    const int t     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
    const int gt    = desc.offset + t;
    const int ch0   = chunk * 8;
    const int s     = ch0 / kHidden;
    const int d0    = ch0 - s * kHidden;

    const float sig = gate_sig[gt * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(
        *reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(gt) * kHidden + d0), v);

    const __nv_bfloat16* seq_conv_state =
        desc.cold_start != 0
            ? nullptr
            : (conv_state_pool +
               static_cast<std::int64_t>(desc.active_slot) * kPleConvState * kStreamHidden);
    const __nv_bfloat16* seq_c_record =
        c_record + static_cast<std::int64_t>(desc.offset) * kStreamHidden;

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps; ++j) {
        const int p = t - kPleConvState + j * dims::kPleConvDilation;
        if (p >= 0) {
            bf16x8_to_float(*reinterpret_cast<const uint4*>(
                                seq_c_record + static_cast<std::int64_t>(p) * kStreamHidden + ch0),
                            taps[j]);
        } else if (seq_conv_state != nullptr) {
            bf16x8_to_float(
                *reinterpret_cast<const uint4*>(seq_conv_state + (kPleConvState + p) * kStreamHidden +
                                                ch0),
                taps[j]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) { taps[j][e] = 0.0f; }
        }
    }

    float* x         = X + static_cast<std::int64_t>(gt) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = acc / (1.0f + expf(-acc));
        x[e] += gv + act;
    }
}

template <bool kDeviceCount>
__global__ void ple_fold_kernel(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                                const std::int32_t* n_commit, std::int32_t n_scalar,
                                std::int32_t max_commit) {
    pdl_wait();
    pdl_trigger();
    c_record = pdl_coherent(c_record);
    if constexpr (kDeviceCount) n_commit = pdl_coherent(n_commit);
    const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk >= kChunksPerToken) { return; }
    int n = kDeviceCount ? *n_commit : n_scalar;
    n     = n < 0 ? 0 : (n > max_commit ? max_commit : n);
    if (n == 0) { return; }
    const int ch0 = chunk * 8;
#pragma unroll
    for (int i = 0; i < kPleConvState; ++i) {
        const int j     = n + i;
        const uint4 val = j < kPleConvState
                              ? *reinterpret_cast<const uint4*>(conv_state + j * kStreamHidden + ch0)
                              : *reinterpret_cast<const uint4*>(
                                    c_record + static_cast<std::int64_t>(j - kPleConvState) *
                                                   kStreamHidden +
                                    ch0);
        *reinterpret_cast<uint4*>(conv_state + i * kStreamHidden + ch0) = val;
    }
}

template <bool kDeviceCount>
__global__ void ple_fold_batched_kernel(__nv_bfloat16* conv_state_pool,
                                        const __nv_bfloat16* c_record,
                                        const std::int32_t* active_slots,
                                        const std::int32_t* n_commits, std::int32_t n_scalar,
                                        std::int32_t T_per_seq, std::int32_t max_commit) {
    pdl_wait();
    pdl_trigger();
    c_record = pdl_coherent(c_record);
    if (active_slots != nullptr) active_slots = pdl_coherent(active_slots);
    if constexpr (kDeviceCount) n_commits = pdl_coherent(n_commits);
    const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk >= kChunksPerToken) { return; }
    const int b    = static_cast<int>(blockIdx.y);
    const int slot = active_slots != nullptr ? active_slots[b] : b;
    if (slot < 0) { return; }
    int n = kDeviceCount ? n_commits[b] : n_scalar;
    n     = n < 0 ? 0 : (n > max_commit ? max_commit : n);
    if (n == 0) { return; }

    __nv_bfloat16* conv_state =
        conv_state_pool + static_cast<std::int64_t>(slot) * kPleConvState * kStreamHidden;
    const __nv_bfloat16* seq_c_record =
        c_record + static_cast<std::int64_t>(b) * T_per_seq * kStreamHidden;
    const int ch0 = chunk * 8;
#pragma unroll
    for (int i = 0; i < kPleConvState; ++i) {
        const int j     = n + i;
        const uint4 val = j < kPleConvState
                              ? *reinterpret_cast<const uint4*>(conv_state + j * kStreamHidden + ch0)
                              : *reinterpret_cast<const uint4*>(
                                    seq_c_record + static_cast<std::int64_t>(j - kPleConvState) *
                                                       kStreamHidden +
                                    ch0);
        *reinterpret_cast<uint4*>(conv_state + i * kStreamHidden + ch0) = val;
    }
}

// Packed multi-sequence Phase 3: commit trailing 9 conv_state rows per sequence (respecting
// cold_start != 0 when length < 9).
__global__ void ple_fold_packed_kernel(__nv_bfloat16* conv_state_pool,
                                       const __nv_bfloat16* c_record, PlePackedSeqTable seqs) {
    pdl_wait();
    pdl_trigger();
    c_record        = pdl_coherent(c_record);
    const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk >= kChunksPerToken) { return; }
    const int si = static_cast<int>(blockIdx.y);
    if (si >= seqs.num_seqs) { return; }
    const PlePackedSeqDesc desc = seqs.seqs[si];
    if (desc.active_slot < 0 || desc.length <= 0) { return; }

    __nv_bfloat16* conv_state =
        conv_state_pool +
        static_cast<std::int64_t>(desc.active_slot) * kPleConvState * kStreamHidden;
    const __nv_bfloat16* seq_c_record =
        c_record + static_cast<std::int64_t>(desc.offset) * kStreamHidden;
    const int ch0 = chunk * 8;
    const int n   = desc.length;
#pragma unroll
    for (int i = 0; i < kPleConvState; ++i) {
        const int j = n + i;
        uint4 val;
        if (j < kPleConvState) {
            val = desc.cold_start != 0
                      ? make_uint4(0u, 0u, 0u, 0u)
                      : *reinterpret_cast<const uint4*>(conv_state + j * kStreamHidden + ch0);
        } else {
            val = *reinterpret_cast<const uint4*>(
                seq_c_record + static_cast<std::int64_t>(j - kPleConvState) * kStreamHidden + ch0);
        }
        *reinterpret_cast<uint4*>(conv_state + i * kStreamHidden + ch0) = val;
    }
}

__launch_bounds__(kConvThreads) __global__ void ple_conv_tree_kernel(
    float* X, const __nv_bfloat16* V, const float* conv_weight,
    const __nv_bfloat16* conv_state_pool, const __nv_bfloat16* c_record, const float* gate_sig,
    const SpecTreeDesc* __restrict__ tree, std::int32_t M) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    tree     = pdl_coherent(tree);

    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(M) * kChunksPerToken) { return; }
    const int u     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(u) * kChunksPerToken);
    const int slot  = tree->active_slot;
    if (slot < 0 || u >= tree->num_nodes) { return; }

    const int ch0 = chunk * 8;
    const int s   = ch0 / kHidden;
    const int d0  = ch0 - s * kHidden;

    const float sig = gate_sig[u * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(
        *reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(u) * kHidden + d0), v);

    const __nv_bfloat16* seq_conv_state =
        conv_state_pool + static_cast<std::int64_t>(slot) * kPleConvState * kStreamHidden;
    const int depth = tree->depth[u];

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps; ++j) {
        const int p = depth - kPleConvState + j * dims::kPleConvDilation;
        const __nv_bfloat16* src =
            p >= 0 ? (c_record + static_cast<std::int64_t>(tree->ancestors[u][p]) * kStreamHidden)
                   : (seq_conv_state + (kPleConvState + p) * kStreamHidden);
        bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
    }

    float* x         = X + static_cast<std::int64_t>(u) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = acc / (1.0f + expf(-acc));
        x[e] += gv + act;
    }
}

__global__ void ple_fold_tree_kernel(__nv_bfloat16* conv_state_pool, const __nv_bfloat16* c_record,
                                     const SpecTreeCommit* __restrict__ commit) {
    pdl_wait();
    pdl_trigger();
    c_record        = pdl_coherent(c_record);
    commit          = pdl_coherent(commit);
    const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk >= kChunksPerToken) { return; }
    const int slot = commit->active_slot;
    if (slot < 0) { return; }
    int n = commit->count;
    n     = n < 0 ? 0 : (n > kSpecTreeMaxDepth ? kSpecTreeMaxDepth : n);
    if (n == 0) { return; }

    __nv_bfloat16* conv_state =
        conv_state_pool + static_cast<std::int64_t>(slot) * kPleConvState * kStreamHidden;
    const int ch0 = chunk * 8;
    uint4 out_vals[kPleConvState];
#pragma unroll
    for (int i = 0; i < kPleConvState; ++i) {
        const int j = n + i;
        if (j < kPleConvState) {
            out_vals[i] = *reinterpret_cast<const uint4*>(conv_state + j * kStreamHidden + ch0);
        } else {
            const int node = commit->path[j - kPleConvState];
            out_vals[i]    = *reinterpret_cast<const uint4*>(
                c_record + static_cast<std::int64_t>(node) * kStreamHidden + ch0);
        }
    }
#pragma unroll
    for (int i = 0; i < kPleConvState; ++i) {
        *reinterpret_cast<uint4*>(conv_state + i * kStreamHidden + ch0) = out_vals[i];
    }
}

// Single vectorized kernel copying PLE conv state [9][8192] + QSA indexer rings [L][16][128].
template <bool Save>
__launch_bounds__(256) __global__ void ple_checkpoint_copy_kernel(
    __nv_bfloat16* active_conv, __nv_bfloat16* active_rings, __nv_bfloat16* ckpt_conv,
    __nv_bfloat16* ckpt_rings, std::int32_t active_slot, std::int32_t qsa_layers,
    std::int32_t active_ring_max_slots) {
    constexpr std::int64_t kConvVec8      = static_cast<std::int64_t>(kPleConvStateElems / 8);
    constexpr std::int64_t kRingLayerVec8 = static_cast<std::int64_t>(kPleIndexerRingElemsLayer / 8);
    const std::int64_t ring_vec8 =
        (active_rings != nullptr && ckpt_rings != nullptr) ? (qsa_layers * kRingLayerVec8) : 0;
    const std::int64_t total_vec8 = kConvVec8 + ring_vec8;
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) { return; }

    if (idx < kConvVec8) {
        const std::int64_t off = idx * 8;
        if constexpr (Save) {
            *reinterpret_cast<uint4*>(ckpt_conv + off) =
                *reinterpret_cast<const uint4*>(active_conv + off);
        } else {
            *reinterpret_cast<uint4*>(active_conv + off) =
                *reinterpret_cast<const uint4*>(ckpt_conv + off);
        }
    } else {
        const std::int64_t ridx  = idx - kConvVec8;
        const std::int64_t layer = ridx / kRingLayerVec8;
        const std::int64_t elem  = (ridx - layer * kRingLayerVec8) * 8;
        const std::int64_t ckpt_off =
            layer * static_cast<std::int64_t>(kPleIndexerRingElemsLayer) + elem;
        const std::int64_t active_off =
            active_ring_max_slots > 0
                ? ((layer * active_ring_max_slots + active_slot) *
                       static_cast<std::int64_t>(kPleIndexerRingElemsLayer) +
                   elem)
                : ((static_cast<std::int64_t>(active_slot) * qsa_layers + layer) *
                       static_cast<std::int64_t>(kPleIndexerRingElemsLayer) +
                   elem);
        if constexpr (Save) {
            *reinterpret_cast<uint4*>(ckpt_rings + ckpt_off) =
                *reinterpret_cast<const uint4*>(active_rings + active_off);
        } else {
            *reinterpret_cast<uint4*>(active_rings + active_off) =
                *reinterpret_cast<const uint4*>(ckpt_rings + ckpt_off);
        }
    }
}

inline constexpr int kFoldThreads = 128;

} // namespace

void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                 cudaStream_t stream, std::uint8_t* e_q_codes, float* e_q_scales) {
    if (T == 0) { return; }
    if (reinterpret_cast<std::uintptr_t>(rows) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_dequant: rows and E must be 16-byte aligned");
    }
    if (e_q_codes != nullptr) {
        if (e_q_scales == nullptr || reinterpret_cast<std::uintptr_t>(e_q_codes) % 16 != 0) {
            throw std::invalid_argument("ple_dequant: invalid e_q_codes/e_q_scales");
        }
        CUDA_CHECK(pdl_launch(ple_dequant_fp8_kernel<true>, dim3(static_cast<unsigned int>(T)),
                              dim3(kDequantThreads), 0, stream, rows, weight_scale, E, e_q_codes,
                              e_q_scales, T));
    } else {
        CUDA_CHECK(pdl_launch(ple_dequant_fp8_kernel<false>, dim3(static_cast<unsigned int>(T)),
                              dim3(kDequantThreads), 0, stream, rows, weight_scale, E,
                              static_cast<std::uint8_t*>(nullptr), static_cast<float*>(nullptr),
                              T));
    }
    CUDA_CHECK(cudaGetLastError());
}

void ple_gather_dequant(const PleDeviceTable& table, const std::int32_t* tokens, std::int32_t T,
                        const std::int32_t* history_dev, std::int32_t prev1_host,
                        std::int32_t prev2_host, __nv_bfloat16* E, cudaStream_t stream,
                        std::uint8_t* e_q_codes, float* e_q_scales) {
    if (T == 0) { return; }
    if (table.data == nullptr || tokens == nullptr || E == nullptr) {
        throw std::invalid_argument("ple_gather_dequant: null table, tokens, or E");
    }
    if (reinterpret_cast<std::uintptr_t>(table.data) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_gather_dequant: table.data and E must be 16-byte aligned");
    }
    if (e_q_codes != nullptr) {
        if (e_q_scales == nullptr || reinterpret_cast<std::uintptr_t>(e_q_codes) % 16 != 0) {
            throw std::invalid_argument("ple_gather_dequant: invalid e_q_codes/e_q_scales");
        }
        CUDA_CHECK(pdl_launch(ple_gather_dequant_fp8_kernel<true>,
                              dim3(static_cast<unsigned int>(T)), dim3(kDequantThreads), 0, stream,
                              table, tokens, history_dev, prev1_host, prev2_host, E, e_q_codes,
                              e_q_scales, T));
    } else {
        CUDA_CHECK(pdl_launch(ple_gather_dequant_fp8_kernel<false>,
                              dim3(static_cast<unsigned int>(T)), dim3(kDequantThreads), 0, stream,
                              table, tokens, history_dev, prev1_host, prev2_host, E,
                              static_cast<std::uint8_t*>(nullptr), static_cast<float*>(nullptr),
                              T));
    }
    CUDA_CHECK(cudaGetLastError());
}

void ple_gather_dequant_batched(const PleDeviceTable& table, const std::int32_t* tokens,
                                std::int32_t B, std::int32_t T_per_seq,
                                const std::int32_t* history_dev, __nv_bfloat16* E,
                                cudaStream_t stream, const std::int32_t* active_slots) {
    if (B <= 0 || T_per_seq <= 0) { return; }
    if (table.data == nullptr || tokens == nullptr || history_dev == nullptr || E == nullptr) {
        throw std::invalid_argument(
            "ple_gather_dequant_batched: null table, tokens, history_dev, or E");
    }
    if (reinterpret_cast<std::uintptr_t>(table.data) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument(
            "ple_gather_dequant_batched: table.data and E must be 16-byte aligned");
    }
    CUDA_CHECK(pdl_launch(ple_gather_dequant_fp8_batched_kernel,
                          dim3(static_cast<unsigned int>(T_per_seq), static_cast<unsigned int>(B)),
                          dim3(kDequantThreads), 0, stream, table, tokens, T_per_seq, history_dev,
                          active_slots, E));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t ple_mix_workspace_bytes(std::int32_t T) {
    return align_up<256>(static_cast<std::size_t>(T) * dims::kStreams * sizeof(float));
}

void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_record, std::int32_t T,
             bool commit_state, void* workspace, std::size_t workspace_bytes,
             cudaStream_t stream, bool discard_k) {
    if (T == 0) { return; }
    if (T < 0 || T > 65535) { throw std::invalid_argument("ple_mix: T must be in [0, 65535]"); }
    if (!commit_state && T > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix: record-only (decode/verify) mode needs T <= kMaxStepTokens");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(T)) {
        throw std::invalid_argument("ple_mix: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    const bool can_discard_k =
        discard_k && ((reinterpret_cast<std::uintptr_t>(K) & 127u) == 0u);
    if (can_discard_k) {
        CUDA_CHECK(pdl_launch(ple_gate_kernel<true>, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                              dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                              c_record, gate_sig));
    } else {
        CUDA_CHECK(pdl_launch(ple_gate_kernel<false>, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                              dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                              c_record, gate_sig));
    }
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(T) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(ple_conv_kernel,
                          dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads))),
                          dim3(kConvThreads), 0, stream, X, V, w.conv_weight,
                          static_cast<const __nv_bfloat16*>(conv_state),
                          static_cast<const __nv_bfloat16*>(c_record),
                          static_cast<const float*>(gate_sig), T));
    CUDA_CHECK(cudaGetLastError());
    if (commit_state) {
        CUDA_CHECK(pdl_launch(ple_fold_kernel<false>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                              dim3(kFoldThreads), 0, stream, conv_state,
                              static_cast<const __nv_bfloat16*>(c_record),
                              static_cast<const std::int32_t*>(nullptr), T, T));
        CUDA_CHECK(cudaGetLastError());
    }
}

void ple_mix_gr_norm(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* conv_state, __nv_bfloat16* c_record,
                     std::int32_t T, const PleNextGrNormParams& next_gr, void* workspace,
                     std::size_t workspace_bytes, cudaStream_t stream, bool discard_k) {
    if (T == 0) { return; }
    if (T < 0 || T > 65535) { throw std::invalid_argument("ple_mix_gr_norm: T must be in [0, 65535]"); }
    if (workspace_bytes < ple_mix_workspace_bytes(T)) {
        throw std::invalid_argument("ple_mix_gr_norm: workspace too small");
    }
    if (next_gr.hc_norm == nullptr || next_gr.inject == nullptr || next_gr.Xn == nullptr ||
        next_gr.inj_out == nullptr) {
        throw std::invalid_argument("ple_mix_gr_norm: null next_gr pointer");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    const bool can_discard_k =
        discard_k && ((reinterpret_cast<std::uintptr_t>(K) & 127u) == 0u);
    if (can_discard_k) {
        CUDA_CHECK(pdl_launch(ple_gate_kernel<true>, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                              dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                              c_record, gate_sig));
    } else {
        CUDA_CHECK(pdl_launch(ple_gate_kernel<false>, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                              dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                              c_record, gate_sig));
    }
    CUDA_CHECK(cudaGetLastError());

    if (next_gr.xn_q_codes != nullptr) {
        if (next_gr.xn_q_scales == nullptr) {
            throw std::invalid_argument("ple_mix_gr_norm: null xn_q_scales");
        }
        ple_conv_gr_norm_quant_kernel<true><<<static_cast<unsigned int>(T), kMixThreads, 0, stream>>>(
            X, V, w.conv_weight, conv_state, c_record, gate_sig, next_gr.hc_norm, next_gr.inject,
            next_gr.Xn, next_gr.inj_out, next_gr.xn_q_codes, next_gr.xn_q_scales, T);
    } else {
        ple_conv_gr_norm_quant_kernel<false><<<static_cast<unsigned int>(T), kMixThreads, 0, stream>>>(
            X, V, w.conv_weight, conv_state, c_record, gate_sig, next_gr.hc_norm, next_gr.inject,
            next_gr.Xn, next_gr.inj_out, nullptr, nullptr, T);
    }
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(pdl_launch(ple_fold_kernel<false>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                          dim3(kFoldThreads), 0, stream, conv_state,
                          static_cast<const __nv_bfloat16*>(c_record),
                          static_cast<const std::int32_t*>(nullptr), T, T));
    CUDA_CHECK(cudaGetLastError());
}

void ple_mix_batched(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* conv_state_pool,
                     __nv_bfloat16* c_record, const std::int32_t* active_slots, std::int32_t B,
                     std::int32_t T_per_seq, bool commit_state, void* workspace,
                     std::size_t workspace_bytes, cudaStream_t stream) {
    if (B <= 0 || T_per_seq <= 0) { return; }
    const std::int32_t total_T = B * T_per_seq;
    if (total_T > 65535) {
        throw std::invalid_argument("ple_mix_batched: B * T_per_seq must be <= 65535");
    }
    if (!commit_state && T_per_seq > dims::kMaxStepTokens) {
        throw std::invalid_argument(
            "ple_mix_batched: record-only mode needs T_per_seq <= kMaxStepTokens");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(total_T)) {
        throw std::invalid_argument("ple_mix_batched: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel<false>, dim3(dims::kStreams, static_cast<unsigned int>(total_T)),
                          dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                          c_record, gate_sig));
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(total_T) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(ple_conv_batched_kernel,
                          dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads))),
                          dim3(kConvThreads), 0, stream, X, V, w.conv_weight,
                          static_cast<const __nv_bfloat16*>(conv_state_pool),
                          static_cast<const __nv_bfloat16*>(c_record),
                          static_cast<const float*>(gate_sig), active_slots, B, T_per_seq));
    CUDA_CHECK(cudaGetLastError());
    if (commit_state) {
        CUDA_CHECK(pdl_launch(ple_fold_batched_kernel<false>,
                              dim3(static_cast<unsigned int>(div_up(kChunksPerToken, kFoldThreads)),
                                   static_cast<unsigned int>(B)),
                              dim3(kFoldThreads), 0, stream, conv_state_pool,
                              static_cast<const __nv_bfloat16*>(c_record), active_slots,
                              static_cast<const std::int32_t*>(nullptr), T_per_seq, T_per_seq,
                              T_per_seq));
        CUDA_CHECK(cudaGetLastError());
    }
}

void ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(ple_fold_kernel<true>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                          dim3(kFoldThreads), 0, stream, conv_state, c_record, n_commit, 0,
                          max_commit));
    CUDA_CHECK(cudaGetLastError());
}

void ple_fold_batched(__nv_bfloat16* conv_state_pool, const __nv_bfloat16* c_record,
                      const std::int32_t* active_slots, const std::int32_t* n_commits,
                      std::int32_t B, std::int32_t T_per_seq, cudaStream_t stream,
                      std::int32_t max_commit) {
    if (B <= 0 || T_per_seq <= 0) { return; }
    const std::int32_t effective_max = max_commit > 0 ? max_commit : T_per_seq;
    CUDA_CHECK(pdl_launch(ple_fold_batched_kernel<true>,
                          dim3(static_cast<unsigned int>(div_up(kChunksPerToken, kFoldThreads)),
                               static_cast<unsigned int>(B)),
                          dim3(kFoldThreads), 0, stream, conv_state_pool, c_record, active_slots,
                          n_commits, 0, T_per_seq, effective_max));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t ple_checkpoint_pool_bytes(std::int32_t num_slots, std::int32_t qsa_layers) {
    if (num_slots <= 0 || qsa_layers < 0) {
        throw std::invalid_argument("ple_checkpoint_pool_bytes: invalid num_slots or qsa_layers");
    }
    const std::size_t conv_bytes = align_up<256>(
        static_cast<std::size_t>(num_slots) * kPleConvStateElems * sizeof(__nv_bfloat16));
    const std::size_t ring_bytes = align_up<256>(
        static_cast<std::size_t>(num_slots) * static_cast<std::size_t>(qsa_layers) *
        kPleIndexerRingElemsLayer * sizeof(__nv_bfloat16));
    return conv_bytes + ring_bytes;
}

PleCheckpointPool ple_checkpoint_pool_bind(void* backing, std::size_t backing_bytes,
                                           std::int32_t num_slots, std::int32_t qsa_layers) {
    const std::size_t need = ple_checkpoint_pool_bytes(num_slots, qsa_layers);
    if (backing == nullptr || reinterpret_cast<std::uintptr_t>(backing) % 256 != 0) {
        throw std::invalid_argument("ple_checkpoint_pool_bind: backing must be 256-byte aligned");
    }
    if (backing_bytes < need) {
        throw std::out_of_range("ple_checkpoint_pool_bind: backing buffer too small");
    }
    const std::size_t conv_bytes = align_up<256>(
        static_cast<std::size_t>(num_slots) * kPleConvStateElems * sizeof(__nv_bfloat16));
    auto* bytes = static_cast<std::uint8_t*>(backing);
    PleCheckpointPool pool;
    pool.ple_conv_bf16 = reinterpret_cast<__nv_bfloat16*>(bytes);
    pool.indexer_rings_bf16 =
        qsa_layers > 0 ? reinterpret_cast<__nv_bfloat16*>(bytes + conv_bytes) : nullptr;
    pool.num_slots  = num_slots;
    pool.qsa_layers = qsa_layers;
    return pool;
}

void ple_checkpoint_save(const __nv_bfloat16* active_ple_conv_pool,
                         const __nv_bfloat16* active_indexer_rings, std::int32_t active_slot,
                         const PleCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                         cudaStream_t stream, std::int32_t active_ring_max_slots) {
    if (active_ple_conv_pool == nullptr || ckpt_pool.ple_conv_bf16 == nullptr) {
        throw std::invalid_argument("ple_checkpoint_save: null conv pool pointer");
    }
    if (active_slot < 0 || ckpt_slot < 0 || ckpt_slot >= ckpt_pool.num_slots) {
        throw std::out_of_range("ple_checkpoint_save: slot out of range");
    }
    const std::int64_t conv_vec8 = static_cast<std::int64_t>(kPleConvStateElems / 8);
    const std::int64_t ring_vec8 =
        (active_indexer_rings != nullptr && ckpt_pool.indexer_rings_bf16 != nullptr)
            ? static_cast<std::int64_t>(ckpt_pool.qsa_layers) *
                  static_cast<std::int64_t>(kPleIndexerRingElemsLayer / 8)
            : 0;
    const std::int64_t total_vec8 = conv_vec8 + ring_vec8;
    const unsigned grid           = static_cast<unsigned>(div_up<std::int64_t>(total_vec8, 256));
    auto* active_conv = const_cast<__nv_bfloat16*>(
        active_ple_conv_pool + static_cast<std::size_t>(active_slot) * kPleConvStateElems);
    auto* active_rings = const_cast<__nv_bfloat16*>(active_indexer_rings);
    auto* ckpt_conv    = ckpt_pool.ple_conv_bf16 +
                         static_cast<std::size_t>(ckpt_slot) * kPleConvStateElems;
    auto* ckpt_rings   = ckpt_pool.indexer_rings_bf16 != nullptr
                             ? (ckpt_pool.indexer_rings_bf16 +
                                static_cast<std::size_t>(ckpt_slot) *
                                    static_cast<std::size_t>(ckpt_pool.qsa_layers) *
                                    kPleIndexerRingElemsLayer)
                             : nullptr;
    ple_checkpoint_copy_kernel<true><<<grid, 256, 0, stream>>>(
        active_conv, active_rings, ckpt_conv, ckpt_rings, active_slot, ckpt_pool.qsa_layers,
        active_ring_max_slots);
    CUDA_CHECK(cudaGetLastError());
}

void ple_checkpoint_restore(const PleCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                            __nv_bfloat16* active_ple_conv_pool,
                            __nv_bfloat16* active_indexer_rings, std::int32_t active_slot,
                            cudaStream_t stream, std::int32_t active_ring_max_slots) {
    if (active_ple_conv_pool == nullptr || ckpt_pool.ple_conv_bf16 == nullptr) {
        throw std::invalid_argument("ple_checkpoint_restore: null conv pool pointer");
    }
    if (active_slot < 0 || ckpt_slot < 0 || ckpt_slot >= ckpt_pool.num_slots) {
        throw std::out_of_range("ple_checkpoint_restore: slot out of range");
    }
    const std::int64_t conv_vec8 = static_cast<std::int64_t>(kPleConvStateElems / 8);
    const std::int64_t ring_vec8 =
        (active_indexer_rings != nullptr && ckpt_pool.indexer_rings_bf16 != nullptr)
            ? static_cast<std::int64_t>(ckpt_pool.qsa_layers) *
                  static_cast<std::int64_t>(kPleIndexerRingElemsLayer / 8)
            : 0;
    const std::int64_t total_vec8 = conv_vec8 + ring_vec8;
    const unsigned grid           = static_cast<unsigned>(div_up<std::int64_t>(total_vec8, 256));
    auto* active_conv = active_ple_conv_pool +
                        static_cast<std::size_t>(active_slot) * kPleConvStateElems;
    auto* ckpt_conv   = ckpt_pool.ple_conv_bf16 +
                        static_cast<std::size_t>(ckpt_slot) * kPleConvStateElems;
    auto* ckpt_rings  = ckpt_pool.indexer_rings_bf16 != nullptr
                            ? (ckpt_pool.indexer_rings_bf16 +
                               static_cast<std::size_t>(ckpt_slot) *
                                   static_cast<std::size_t>(ckpt_pool.qsa_layers) *
                                   kPleIndexerRingElemsLayer)
                            : nullptr;
    ple_checkpoint_copy_kernel<false><<<grid, 256, 0, stream>>>(
        active_conv, active_indexer_rings, ckpt_conv, ckpt_rings, active_slot,
        ckpt_pool.qsa_layers, active_ring_max_slots);
    CUDA_CHECK(cudaGetLastError());
}

void ple_gather_dequant_packed(const PleDeviceTable& table, const std::int32_t* tokens,
                               const PlePackedSeqTable& seqs, __nv_bfloat16* E,
                               cudaStream_t stream) {
    if (seqs.num_seqs <= 0) { return; }
    if (seqs.num_seqs > kPleMaxPackedSeqs) {
        throw std::invalid_argument(
            "ple_gather_dequant_packed: num_seqs exceeds kPleMaxPackedSeqs");
    }
    if (table.data == nullptr || tokens == nullptr || E == nullptr) {
        throw std::invalid_argument("ple_gather_dequant_packed: null table, tokens, or E");
    }
    if (reinterpret_cast<std::uintptr_t>(table.data) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument(
            "ple_gather_dequant_packed: table.data and E must be 16-byte aligned");
    }
    std::int32_t max_tk = 0;
    for (std::int32_t si = 0; si < seqs.num_seqs; ++si) {
        if (seqs.seqs[si].offset < 0 || seqs.seqs[si].length < 0) {
            throw std::invalid_argument("ple_gather_dequant_packed: invalid sequence range");
        }
        if (seqs.seqs[si].length > max_tk) { max_tk = seqs.seqs[si].length; }
    }
    if (max_tk <= 0) { return; }
    CUDA_CHECK(pdl_launch(ple_gather_dequant_fp8_packed_kernel,
                          dim3(static_cast<unsigned int>(max_tk),
                               static_cast<unsigned int>(seqs.num_seqs)),
                          dim3(kDequantThreads), 0, stream, table, tokens, seqs, E));
    CUDA_CHECK(cudaGetLastError());
}

void ple_mix_packed(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                    const PleMixWeights& w, __nv_bfloat16* conv_state_pool,
                    __nv_bfloat16* c_record, const PlePackedSeqTable& seqs, void* workspace,
                    std::size_t workspace_bytes, cudaStream_t stream) {
    if (seqs.num_seqs <= 0) { return; }
    if (seqs.num_seqs > kPleMaxPackedSeqs) {
        throw std::invalid_argument("ple_mix_packed: num_seqs exceeds kPleMaxPackedSeqs");
    }
    std::int32_t total_T = 0;
    std::int32_t max_tk  = 0;
    for (std::int32_t si = 0; si < seqs.num_seqs; ++si) {
        const PlePackedSeqDesc& desc = seqs.seqs[si];
        if (desc.offset < 0 || desc.length < 0) {
            throw std::invalid_argument("ple_mix_packed: invalid sequence range");
        }
        if (desc.offset + desc.length > total_T) { total_T = desc.offset + desc.length; }
        if (desc.length > max_tk) { max_tk = desc.length; }
    }
    if (total_T == 0 || max_tk == 0) { return; }
    if (total_T > 65535) {
        throw std::invalid_argument("ple_mix_packed: total tokens must be <= 65535");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(total_T)) {
        throw std::invalid_argument("ple_mix_packed: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel<false>, dim3(dims::kStreams, static_cast<unsigned int>(total_T)),
                          dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                          c_record, gate_sig));
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(max_tk) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(
        ple_conv_packed_kernel,
        dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads)),
             static_cast<unsigned int>(seqs.num_seqs)),
        dim3(kConvThreads), 0, stream, X, V, w.conv_weight,
        static_cast<const __nv_bfloat16*>(conv_state_pool),
        static_cast<const __nv_bfloat16*>(c_record), static_cast<const float*>(gate_sig), seqs));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(pdl_launch(ple_fold_packed_kernel,
                          dim3(static_cast<unsigned int>(div_up(kChunksPerToken, kFoldThreads)),
                               static_cast<unsigned int>(seqs.num_seqs)),
                          dim3(kFoldThreads), 0, stream, conv_state_pool,
                          static_cast<const __nv_bfloat16*>(c_record), seqs));
    CUDA_CHECK(cudaGetLastError());
}

void ple_gather_dequant_tree(const PleDeviceTable& table, const SpecTreeDesc* tree_dev,
                             std::int32_t M, const std::int32_t* history_dev_pool,
                             __nv_bfloat16* E, cudaStream_t stream) {
    if (M <= 0) { return; }
    if (table.data == nullptr || tree_dev == nullptr || history_dev_pool == nullptr ||
        E == nullptr) {
        throw std::invalid_argument("ple_gather_dequant_tree: null pointer");
    }
    CUDA_CHECK(pdl_launch(ple_gather_dequant_fp8_tree_kernel, dim3(static_cast<unsigned int>(M)),
                          dim3(kDequantThreads), 0, stream, table, tree_dev, history_dev_pool, E));
    CUDA_CHECK(cudaGetLastError());
}

void ple_mix_tree(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
                  __nv_bfloat16* conv_state_pool, __nv_bfloat16* c_record,
                  const SpecTreeDesc* tree_dev, std::int32_t M, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream) {
    if (M <= 0) { return; }
    if (workspace_bytes < ple_mix_workspace_bytes(M)) {
        throw std::invalid_argument("ple_mix_tree: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel<false>, dim3(dims::kStreams, static_cast<unsigned int>(M)),
                          dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                          c_record, gate_sig));
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(M) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(ple_conv_tree_kernel,
                          dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads))),
                          dim3(kConvThreads), 0, stream, X, V, w.conv_weight,
                          static_cast<const __nv_bfloat16*>(conv_state_pool),
                          static_cast<const __nv_bfloat16*>(c_record),
                          static_cast<const float*>(gate_sig), tree_dev, M));
    CUDA_CHECK(cudaGetLastError());
}

void ple_fold_tree(__nv_bfloat16* conv_state_pool, const __nv_bfloat16* c_record,
                   const SpecTreeCommit* commit_dev, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(ple_fold_tree_kernel, dim3(div_up(kChunksPerToken, kFoldThreads)),
                          dim3(kFoldThreads), 0, stream, conv_state_pool, c_record, commit_dev));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
