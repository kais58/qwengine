// PLE kernels for Qwen4-35B-A3B: FP8 E4M3 n-gram row dequantization, the gated value / dilated
// conv mixer, and the conv-state fold used by speculative rollback.
#include "kernels/ple/ple.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"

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

// One CTA per token: 256 threads x 8 FP8 elements = 2048 BF16 outputs.
__launch_bounds__(kDequantThreads) __global__
    void ple_dequant_fp8_kernel(const std::uint8_t* rows, float scale, __nv_bfloat16* E) {
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint8_t* src = rows + static_cast<std::int64_t>(t) * kTokenRawBytes + tid * 8;
    const uint2 q           = load_relaxed_sys_u2(src);
    pdl_wait();

    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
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
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// One CTA per token: 256 threads = 16 heads x 16 threads/head (each thread loads 8 FP8 bytes =
// 128 B coalesced per half-warp directly from VRAM-resident PLE table and writes 8 BF16 outputs).
__launch_bounds__(kDequantThreads) __global__ void ple_gather_dequant_fp8_kernel(
    PleDeviceTable table, const std::int32_t* __restrict__ tokens,
    const std::int32_t* __restrict__ history_dev, std::int32_t prev1_host, std::int32_t prev2_host,
    __nv_bfloat16* __restrict__ E) {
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
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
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

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Phase 1, one CTA per (stream s, token t): Kn, Qn, the gate, GV and c of one 2048 group.
__launch_bounds__(kMixThreads) __global__
    void ple_gate_kernel(const float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                         PleMixWeights w, __nv_bfloat16* c_record, float* gate_sig) {
    __shared__ float red[kMixThreads / 32];
    pdl_wait();
    pdl_trigger();
    X             = pdl_coherent(X);
    K             = pdl_coherent(K);
    V             = pdl_coherent(V);
    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    // K, X and c share the [T][8192] = [T][4][2048] indexing.
    const std::int64_t group = static_cast<std::int64_t>(t) * kStreamHidden + s * kHidden;
    const float* nk          = w.norm_key + s * kHidden;
    const float* nq          = w.norm_query + s * kHidden;
    const float* nc          = w.norm_conv + s * kHidden;

    float kv[kMixPerThread], xv[kMixPerThread];
    float sk = 0.0f, sx = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        kv[i]       = __bfloat162float(K[group + d]);
        xv[i]       = X[group + d];
        sk += kv[i] * kv[i];
        sx += xv[i] * xv[i];
    }
    sk             = ple_block_sum(sk, red);
    sx             = ple_block_sum(sx, red);
    const float rk = 1.0f / sqrtf(sk / static_cast<float>(kHidden) + dims::kRmsEps);
    const float rx = 1.0f / sqrtf(sx / static_cast<float>(kHidden) + dims::kRmsEps);

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d    = tid + i * kMixThreads;
        const float kn = round_bf16(kv[i] * rk * nk[d]);
        const float qn = round_bf16(xv[i] * rx * nq[d]);
        dot += kn * qn;
    }
    dot = ple_block_sum(dot, red);

    float g = dot / 45.254833995939045f;  // sqrt(2048)
    g       = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sig = 1.0f / (1.0f + expf(-g));

    const __nv_bfloat16* v = V + static_cast<std::int64_t>(t) * kHidden;
    float gv[kMixPerThread];
    float sg = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        gv[i]       = round_bf16(sig * __bfloat162float(v[d]));
        sg += gv[i] * gv[i];
    }
    sg             = ple_block_sum(sg, red);
    const float rc = 1.0f / sqrtf(sg / static_cast<float>(kHidden) + dims::kRmsEps);
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d         = tid + i * kMixThreads;
        c_record[group + d] = __float2bfloat16_rn(gv[i] * rc * nc[d]);
    }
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
                 cudaStream_t stream) {
    if (T == 0) { return; }
    if (reinterpret_cast<std::uintptr_t>(rows) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_dequant: rows and E must be 16-byte aligned");
    }
    CUDA_CHECK(pdl_launch(ple_dequant_fp8_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kDequantThreads), 0, stream, rows, weight_scale, E));
    CUDA_CHECK(cudaGetLastError());
}

void ple_gather_dequant(const PleDeviceTable& table, const std::int32_t* tokens, std::int32_t T,
                        const std::int32_t* history_dev, std::int32_t prev1_host,
                        std::int32_t prev2_host, __nv_bfloat16* E, cudaStream_t stream) {
    if (T == 0) { return; }
    if (table.data == nullptr || tokens == nullptr || E == nullptr) {
        throw std::invalid_argument("ple_gather_dequant: null table, tokens, or E");
    }
    if (reinterpret_cast<std::uintptr_t>(table.data) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_gather_dequant: table.data and E must be 16-byte aligned");
    }
    CUDA_CHECK(pdl_launch(ple_gather_dequant_fp8_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kDequantThreads), 0, stream, table, tokens, history_dev, prev1_host,
                          prev2_host, E));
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
             cudaStream_t stream) {
    if (T == 0) { return; }
    if (T < 0 || T > 65535) { throw std::invalid_argument("ple_mix: T must be in [0, 65535]"); }
    if (!commit_state && T > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix: record-only (decode/verify) mode needs T <= kMaxStepTokens");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(T)) {
        throw std::invalid_argument("ple_mix: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                          dim3(kMixThreads), 0, stream, static_cast<const float*>(X), K, V, w,
                          c_record, gate_sig));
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
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(total_T)),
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
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(total_T)),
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
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(M)),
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
