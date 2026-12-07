// NVFP4 GPU-resident MoE decode/verify kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/moe/moe.cu (Apache-2.0) for Qwen4-35B-A3B:
//   H = 2048, I = 512, E = 256, TOPK = 8, MAXM = 8.
//   Separate gate_factor / up_factor per expert via lane row-parity (g & 1).
//   Standard SwiGLU (silu(gate) * up) and fused y_shared + 4-stream GR residual write.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr int H = dims::kHidden;            // 2048
constexpr int kMaxInter = dims::kExpertInter;  // 512 (TP=2 uses 256)
constexpr int E = dims::kExperts;           // 256
constexpr int TOPK = dims::kTopK;           // 8
constexpr int MAXM = dims::kMaxStepTokens;  // 8 (single-group fast path)
constexpr int kMaxDecodeM = kMoeDecodeMaxTokens;  // 24 (multi-group decode path)
constexpr int TILE = 16;                    // weight rows per block
constexpr int UP_WARPS = 4;                 // 4 warps x 4 strided pipelined 128-col chunks = H
constexpr int UP_ITERS = (H / 128) / UP_WARPS;
constexpr int DOWN_PAR = 4;                 // 4 experts in flight per round

static_assert(H == 2048 && kMaxInter == 512 && E == 256 && TOPK == 8 && MAXM == 8 &&
              kMaxDecodeM == 24);

constexpr l2::Evict WEIGHT_L2 = l2::Evict::first;

__device__ __forceinline__ uint4 ld_stream(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ std::uint16_t ld_scale2(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    }
    return v;
}

__device__ __forceinline__ uint4 ld_dep(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ int ld_dep(const int* p) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ld_dep(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

struct ChunkNvfp4 {
    uint4 q;           // 32 E2M1 codes (even element in low nibble)
    std::uint16_t s;   // 2 E4M3 block scales (16 elements each)
};

__device__ __forceinline__ ChunkNvfp4 load_chunk(const std::uint8_t* codes,
                                                 const std::uint8_t* scales, int c,
                                                 std::uint64_t pol) {
    ChunkNvfp4 ch;
    ch.q = ld_stream(codes + 16 * c, pol);
    ch.s = ld_scale2(scales + 2 * c, pol);
    return ch;
}

// On CUDA >= 13.1, cvt.rn.bf16x2.e2m1x2 decodes NVFP4 directly into BF16x2 for bf16 MMA.
// On CUDA < 13.1 (e.g. GB10 sm_121a with nvcc 13.0.88), cvt.rn.f16x2.e2m1x2 is native while
// bf16x2.e2m1x2 is absent; converting activations bf16->f16 once per tile and running native
// f16x2 weight decode + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 keeps exact FP32
// accumulation and exact representation (BF16 in [2^-14, 65504] and E2M1*E4M3 in [2^-10, 2688]
// are both 0-ULP exact in FP16) while eliminating 6 extra ALU instructions per 2 weights.
// Runtime toggle QWENGINE_MOE_FP16_MMA=0/1 overrides the default for A/B profiling.
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)
constexpr bool kDefaultMoeDecodeFp16Mma = false;
#else
constexpr bool kDefaultMoeDecodeFp16Mma = true;
#endif

bool moe_decode_use_fp16_mma() {
    static const bool enabled = [] {
        const char* env = std::getenv("QWENGINE_MOE_FP16_MMA");
        if (env == nullptr || env[0] == '\0') return kDefaultMoeDecodeFp16Mma;
        return env[0] != '0';
    }();
    return enabled;
}

__device__ __forceinline__ std::uint32_t f16x2_from_e4m3x2(std::uint16_t v) {
    std::uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ void f16x2_from_e2m1x4(std::uint32_t w, std::uint32_t (&f)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
}

__device__ __forceinline__ std::uint32_t bf16x2_to_f16x2_sat(std::uint32_t bf2) {
    const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
    // Clamp safely to finite FP16 range so extreme synthetic activations never produce Inf/NaN.
    const __half2 hv = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                                         fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
    return *reinterpret_cast<const std::uint32_t*>(&hv);
}

__device__ __forceinline__ void bf16x2_from_e2m1x4(std::uint32_t w, std::uint32_t (&b)[4]) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
#else
    std::uint32_t f[4];
    f16x2_from_e2m1x4(w, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 v =
            __float22bfloat162_rn(__half22float2(*reinterpret_cast<const __half2*>(&f[i])));
        b[i] = *reinterpret_cast<const std::uint32_t*>(&v);
    }
#endif
}

// Native Blackwell NVFP4 -> FP16x2 (CUDA 13.0) or BF16x2 (CUDA >= 13.1) decode without per-element
// global factor (hoisted to epilogue): E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, exact.
template <bool Fp16Mma>
__device__ __forceinline__ void decode_nvfp4(const ChunkNvfp4& ch, std::uint32_t (&o)[16]) {
    if constexpr (Fp16Mma) {
        const std::uint32_t s2 = f16x2_from_e4m3x2(ch.s);
        const __half2 sh2      = *reinterpret_cast<const __half2*>(&s2);
        const __half2 slo      = __low2half2(sh2);
        const __half2 shi      = __high2half2(sh2);
        const std::uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            std::uint32_t h[4];
            f16x2_from_e2m1x4(words[w], h);
            const __half2 sc = w < 2 ? slo : shi;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), sc);
                o[4 * w + b]     = *reinterpret_cast<const std::uint32_t*>(&cs);
            }
        }
    } else {
        const std::uint32_t s2   = f16x2_from_e4m3x2(ch.s);
        const float2 sf          = __half22float2(*reinterpret_cast<const __half2*>(&s2));
        const __nv_bfloat162 slo = __float2bfloat162_rn(sf.x);
        const __nv_bfloat162 shi = __float2bfloat162_rn(sf.y);
        const std::uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            std::uint32_t h[4];
            bf16x2_from_e2m1x4(words[w], h);
            const __nv_bfloat162 sc = w < 2 ? slo : shi;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const __nv_bfloat162 cs =
                    __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h[b]), sc);
                o[4 * w + b] = *reinterpret_cast<const std::uint32_t*>(&cs);
            }
        }
    }
}

template <bool Fp16Mma>
__device__ __forceinline__ void mma_decode_tile(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                                std::uint32_t a2, std::uint32_t a3,
                                                std::uint32_t b0, std::uint32_t b1) {
    if constexpr (Fp16Mma) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

struct Frag {
    ChunkNvfp4 r0, r1;
    std::uint32_t x[16];
};

template <int K>
__device__ __forceinline__ void load_w(Frag& f, const std::uint8_t* codes,
                                       const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2, SB = K / 16;
    f.r0 = load_chunk(codes, scales, c, pol);
    f.r1 = load_chunk(codes + 8 * CB, scales + 8 * SB, c, pol);
}

template <bool Fp16Mma>
__device__ __forceinline__ void load_x(Frag& f, const __nv_bfloat16* xrow, int c) {
    if (xrow) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = ld_dep(xp + 16 * v);
            if constexpr (Fp16Mma) {
                f.x[4 * v]     = bf16x2_to_f16x2_sat(q.x);
                f.x[4 * v + 1] = bf16x2_to_f16x2_sat(q.y);
                f.x[4 * v + 2] = bf16x2_to_f16x2_sat(q.z);
                f.x[4 * v + 3] = bf16x2_to_f16x2_sat(q.w);
            } else {
                f.x[4 * v] = q.x, f.x[4 * v + 1] = q.y, f.x[4 * v + 2] = q.z, f.x[4 * v + 3] = q.w;
            }
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0;
    }
}

// pdl_wait / pdl_trigger / pdl_coherent / pdl_load_settled come from kernels/common/pdl.cuh.

template <bool Fp16Mma>
__device__ __forceinline__ void mma_frag(const Frag& f, float (&d)[4]) {
    std::uint32_t a[16], b[16];
    decode_nvfp4<Fp16Mma>(f.r0, a);
    decode_nvfp4<Fp16Mma>(f.r1, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mma_decode_tile<Fp16Mma>(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], f.x[2 * i],
                                 f.x[2 * i + 1]);
    }
}

struct WeightFrag {
    ChunkNvfp4 r0, r1;
};

template <int K>
__device__ __forceinline__ void load_w_only(WeightFrag& f, const std::uint8_t* codes,
                                            const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2, SB = K / 16;
    f.r0 = load_chunk(codes, scales, c, pol);
    f.r1 = load_chunk(codes + 8 * CB, scales + 8 * SB, c, pol);
}

template <bool Fp16Mma>
__device__ __forceinline__ void load_x_vec(std::uint32_t (&xv)[16], const __nv_bfloat16* xrow,
                                           int c) {
    if (xrow) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = ld_dep(xp + 16 * v);
            if constexpr (Fp16Mma) {
                xv[4 * v]     = bf16x2_to_f16x2_sat(q.x);
                xv[4 * v + 1] = bf16x2_to_f16x2_sat(q.y);
                xv[4 * v + 2] = bf16x2_to_f16x2_sat(q.z);
                xv[4 * v + 3] = bf16x2_to_f16x2_sat(q.w);
            } else {
                xv[4 * v]     = q.x;
                xv[4 * v + 1] = q.y;
                xv[4 * v + 2] = q.z;
                xv[4 * v + 3] = q.w;
            }
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) xv[v] = 0;
    }
}

template <bool Fp16Mma>
__device__ __forceinline__ void mma_decoded(const std::uint32_t (&a)[16],
                                            const std::uint32_t (&b)[16],
                                            const std::uint32_t (&xv)[16], float (&d)[4]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mma_decode_tile<Fp16Mma>(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                 xv[2 * i + 1]);
    }
}

__device__ __forceinline__ std::uint64_t slot_mask(int e, int lo, int hi) {
    const std::uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
    const std::uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
    return std::uint64_t(m0) | (std::uint64_t(m1) << 32);
}

// --------------------------------------------------------------------------------------- router
// One warp per token: FP32 softmax over 256 logits, top-8 (ties -> lower id), renormalize.

__global__ __launch_bounds__(32) void moe_route_decode_kernel(const float* __restrict__ logits,
                                                              std::int32_t ld, std::int32_t M,
                                                              std::int32_t* __restrict__ idx,
                                                              float* __restrict__ wts) {
    // moe_up_decode waits on pdl_wait() before touching idx, so triggering early lets its CTAs
    // schedule onto SMs while router_gemv completes and softmax/top-8 runs.
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    pdl_wait();
    if (t >= M) return;
    const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + i * 32];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
    const float inv_sum = 1.0f / psum;

    std::uint64_t keys[8];
    std::uint64_t my_best = 0ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float prob = p[i] * inv_sum;
        const std::uint64_t key = score_id_order_key(prob, lane + i * 32);
        keys[i] = key;
        if (key > my_best) my_best = key;
    }

    int sel_e[TOPK];
    float sel_w[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        std::uint64_t win = my_best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, win, o);
            if (other > win) win = other;
        }
        sel_e[k] = id_from_order_key(win);
        sel_w[k] = score_from_order_key(win);
        if (my_best == win) {
            std::uint64_t next = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            idx[t * TOPK + k] = sel_e[k];
            wts[t * TOPK + k] = sel_w[k] * inv_w;
        }
    }
}

// --------------------------------------------------------------------------------------- moe_up

template <int I, bool Fp16Mma>
__global__ void __launch_bounds__(UP_WARPS * 32, UP_WARPS == 4 ? 6 : (UP_WARPS == 8 ? 4 : 2))
moe_up_decode_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx,
                     const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ ws,
                     const float* __restrict__ gate_factor, const float* __restrict__ up_factor,
                     int M, __nv_bfloat16* __restrict__ out) {
    static_assert(I == 512 || I == 256);
    constexpr int K = H, R = 2 * I;
    constexpr int CB = K / 2, SB = K / 16;
    __shared__ float red[UP_WARPS][32][4];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x, slot = blockIdx.y;
    const int nslots = M * TOPK;
    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e = ld_dep(idx + slot);
    const std::uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
    const __nv_bfloat16* xrow = on ? x + static_cast<std::size_t>(g) * K : nullptr;
    const float factor = (g & 1) ? up_factor[e] : gate_factor[e];
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    const std::uint8_t* wrow = w + row * CB;
    const std::uint8_t* wsrow = ws + row * SB;

    Frag nxt;
    load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    load_x<Fp16Mma>(nxt, xrow, 4 * warp + t);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const Frag cur = nxt;
        if (it + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
            load_w<K>(nxt, wrow, wsrow, cn, wpol);
            load_x<Fp16Mma>(nxt, xrow, cn);
        }
        mma_frag<Fp16Mma>(cur, d);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] *= factor;
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * (TILE / 2) + (g >> 1);
            const int p1 = p0 + 4;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            std::uint32_t km0 = n0 < M ? std::uint32_t(mask >> (8 * n0)) & 0xffu : 0u;
            if (km0) {
                const __nv_bfloat16 a0 = __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                const __nv_bfloat16 a2 = __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                while (km0) {
                    const int k = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n0) * TOPK + k) * I;
                    out[base + p0] = a0;
                    out[base + p1] = a2;
                }
            }
            std::uint32_t km1 = n1 < M ? std::uint32_t(mask >> (8 * n1)) & 0xffu : 0u;
            if (km1) {
                const __nv_bfloat16 a1 = __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                const __nv_bfloat16 a3 = __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                while (km1) {
                    const int k = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n1) * TOPK + k) * I;
                    out[base + p0] = a1;
                    out[base + p1] = a3;
                }
            }
        }
    }
}

// Multi-group moe_up for 9 <= M <= 24 (MaxM = 16 -> 2 groups, MaxM = 24 -> 3 groups of 8 tokens).
// Deduplicates active experts across all M*8 slots and loads + decodes each unique expert's w13
// NVFP4 weights exactly ONCE per K-iteration, reusing them across all active token groups.
template <int MaxM, int I, bool Fp16Mma>
__global__ void __launch_bounds__(UP_WARPS * 32, 4)
moe_up_decode_multi_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx,
                           const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ ws,
                           const float* __restrict__ gate_factor,
                           const float* __restrict__ up_factor, int M,
                           __nv_bfloat16* __restrict__ out) {
    static_assert(MaxM == 16 || MaxM == 24);
    static_assert(I == 512 || I == 256);
    constexpr int GROUPS = MaxM / 8;
    constexpr int K = H, R = 2 * I;
    constexpr int CB = K / 2, SB = K / 16;
    __shared__ float red[UP_WARPS][32][4];

    const int lane   = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g      = lane >> 2, t = lane & 3;
    const int tile   = blockIdx.x, slot = blockIdx.y;
    const int nslots = M * TOPK;
    pdl_wait();
    pdl_trigger();
    const int e = ld_dep(idx + slot);

    std::uint64_t mask[GROUPS];
    int first_slot = -1;
#pragma unroll
    for (int grp = 0; grp < GROUPS; ++grp) {
        const int base_s = grp * 64;
        const int lo     = (base_s + lane < nslots) ? ld_dep(idx + base_s + lane) : -1;
        const int hi     = (base_s + lane + 32 < nslots) ? ld_dep(idx + base_s + lane + 32) : -1;
        mask[grp]        = slot_mask(e, lo, hi);
        if (first_slot < 0 && mask[grp] != 0ull) {
            first_slot = base_s + (__ffsll(static_cast<long long>(mask[grp])) - 1);
        }
    }
    if (first_slot != slot) return;

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const __nv_bfloat16* xrows[GROUPS];
#pragma unroll
    for (int grp = 0; grp < GROUPS; ++grp) {
        const int tok = grp * 8 + g;
        const bool on = tok < M && ((mask[grp] >> (8 * g)) & 0xffu);
        xrows[grp]    = on ? (x + static_cast<std::size_t>(tok) * K) : nullptr;
    }
    const float factor         = (g & 1) ? up_factor[e] : gate_factor[e];
    const std::uint64_t wpol   = l2::policy<WEIGHT_L2>();
    const std::uint8_t* wrow   = w + row * CB;
    const std::uint8_t* wsrow  = ws + row * SB;

    WeightFrag nxt_w;
    load_w_only<K>(nxt_w, wrow, wsrow, 4 * warp + t, wpol);
    float d[GROUPS][4];
#pragma unroll
    for (int grp = 0; grp < GROUPS; ++grp) {
        d[grp][0] = 0.f;
        d[grp][1] = 0.f;
        d[grp][2] = 0.f;
        d[grp][3] = 0.f;
    }

#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const int c_cur        = 4 * (warp + it * UP_WARPS) + t;
        const WeightFrag cur_w = nxt_w;
        if (it + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
            load_w_only<K>(nxt_w, wrow, wsrow, cn, wpol);
        }
        std::uint32_t a[16], b[16];
        decode_nvfp4<Fp16Mma>(cur_w.r0, a);
        decode_nvfp4<Fp16Mma>(cur_w.r1, b);
#pragma unroll
        for (int grp = 0; grp < GROUPS; ++grp) {
            if (mask[grp] != 0ull) {
                std::uint32_t xv[16];
                load_x_vec<Fp16Mma>(xv, xrows[grp], c_cur);
                mma_decoded<Fp16Mma>(a, b, xv, d[grp]);
            }
        }
    }

    // Reuse red[UP_WARPS][32][4] sequentially across active token groups (mask[grp] is uniform).
#pragma unroll
    for (int grp = 0; grp < GROUPS; ++grp) {
        if (mask[grp] == 0ull) continue;
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[grp][v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= factor;
            const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
            const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
            const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
            const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
            if ((g & 1) == 0) {
                const int p0       = tile * (TILE / 2) + (g >> 1);
                const int p1       = p0 + 4;
                const int n0_local = 2 * t;
                const int n1_local = 2 * t + 1;
                const int n0       = grp * 8 + n0_local;
                const int n1       = grp * 8 + n1_local;
                std::uint32_t km0 =
                    n0 < M ? std::uint32_t(mask[grp] >> (8 * n0_local)) & 0xffu : 0u;
                if (km0) {
                    const __nv_bfloat16 a0 = __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                    const __nv_bfloat16 a2 = __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                    while (km0) {
                        const int k = __ffs(km0) - 1;
                        km0 &= km0 - 1;
                        const std::size_t base = (static_cast<std::size_t>(n0) * TOPK + k) * I;
                        out[base + p0]         = a0;
                        out[base + p1]         = a2;
                    }
                }
                std::uint32_t km1 =
                    n1 < M ? std::uint32_t(mask[grp] >> (8 * n1_local)) & 0xffu : 0u;
                if (km1) {
                    const __nv_bfloat16 a1 = __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                    const __nv_bfloat16 a3 = __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                    while (km1) {
                        const int k = __ffs(km1) - 1;
                        km1 &= km1 - 1;
                        const std::size_t base = (static_cast<std::size_t>(n1) * TOPK + k) * I;
                        out[base + p0]         = a1;
                        out[base + p1]         = a3;
                    }
                }
            }
        }
        if (grp + 1 < GROUPS) __syncthreads();
    }
}

// ------------------------------------------------------------------------------------- moe_down

template <int MaxM, int I, bool PartialBf16, bool Fp16Mma>
__global__ void __launch_bounds__((I / 128) * DOWN_PAR * 32)
moe_down_combine_decode_kernel(const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx,
                               const float* __restrict__ wts, const std::uint8_t* __restrict__ w,
                               const std::uint8_t* __restrict__ ws,
                               const float* __restrict__ wfactor, int M,
                               const float* __restrict__ y_shared, const float* __restrict__ inj,
                               float* __restrict__ X, __nv_bfloat16* __restrict__ y_partial_out) {
    static_assert(I == 512 || I == 256);
    constexpr int K = I, R = H;
    constexpr int CB = K / 2, SB = K / 16;
    static_assert((CB % 16) == 0 && (SB % 4) == 0);
    constexpr int DOWN_GROUPS = I / 128;
    constexpr int DOWN_WARPS  = DOWN_GROUPS * DOWN_PAR;
    constexpr int kPartStages = 2;
    constexpr int kYbufStride = TILE + 2;  // 18 floats -> 8*18=144=16 mod 32 -> zero bank conflicts on epilogue reads
    __shared__ float part[kPartStages][DOWN_WARPS][32][4];
    __shared__ float ybuf[MaxM][TOPK][kYbufStride];
    __shared__ int uexp[TOPK * MaxM];
    __shared__ unsigned long long umask[TOPK * MaxM];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        // idx is read ahead of pdl_wait() so W2 weights prefetch over moe_up; gpu-scope loads
        // bypass stale L1 lines from the previous layer (see pdl.cuh).
        const int lo = lane < nslots ? pdl_load_settled(idx + lane) : -1;
        const int hi = (MaxM > 4 && lane + 32 < nslots) ? pdl_load_settled(idx + lane + 32) : -1;
        std::uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        for (; remaining; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const std::uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) uexp[u] = e, umask[u] = mask;
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U = nuniq;
    const int p = warp / DOWN_GROUPS, c = 4 * (warp % DOWN_GROUPS) + t;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const std::uint32_t kmask = g < M ? std::uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return kmask ? act + (static_cast<std::size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    auto load = [&](int u, Frag& f) {
        const int e = uexp[u];
        const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
        load_w<K>(f, w + row * CB, ws + row * SB, c, wpol);
    };

    Frag nxt;
    if (p < U) load(p, nxt);
    pdl_wait();
    if constexpr (!PartialBf16) {
        // Next layer's gr_norm_down only reads immutable weights before its own pdl_wait();
        // triggering here overlaps its 2.5 MB weight prefetch with our entire W2 reduction loop.
        pdl_trigger();
    }
    if (p < U) load_x<Fp16Mma>(nxt, xrow(p), c);

    // Preload epilogue inputs (y_shared, and inj/X[0..3] when not PartialBf16) behind the W2 loop.
    float pre_ys = 0.f, pre_i0 = 0.f, pre_i1 = 0.f, pre_i2 = 0.f, pre_i3 = 0.f;
    float pre_x0 = 0.f, pre_x1 = 0.f, pre_x2 = 0.f, pre_x3 = 0.f;
    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1);
        const int n = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        if (y_shared != nullptr) {
            pre_ys = ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
        }
        if constexpr (!PartialBf16) {
            const float* injp = inj + static_cast<std::size_t>(n) * 4;
            pre_i0 = ld_dep(injp + 0);
            pre_i1 = ld_dep(injp + 1);
            pre_i2 = ld_dep(injp + 2);
            pre_i3 = ld_dep(injp + 3);
            const float* xbase =
                pdl_coherent(X) + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
            pre_x0 = xbase[0 * H];
            pre_x1 = xbase[1 * H];
            pre_x2 = xbase[2 * H];
            pre_x3 = xbase[3 * H];
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int st = kPartStages > 1 ? stage : 0;
        const Frag cur = nxt;
        const int u = base + p;
        if (u + DOWN_PAR < U) load(u + DOWN_PAR, nxt), load_x<Fp16Mma>(nxt, xrow(u + DOWN_PAR), c);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag<Fp16Mma>(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5;
            const int uu = base + pp;
            const float wf = wfactor[uexp[uu]];
            const std::uint64_t um = umask[uu];
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= wf;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            if (n0 < MaxM) {
                std::uint32_t km0 = std::uint32_t(um >> (8 * n0)) & 0xffu;
                while (km0) {
                    const int k = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    ybuf[n0][k][g]     = s[0];
                    ybuf[n0][k][g + 8] = s[2];
                }
            }
            if (n1 < MaxM) {
                std::uint32_t km1 = std::uint32_t(um >> (8 * n1)) & 0xffu;
                while (km1) {
                    const int k = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    ybuf[n1][k][g]     = s[1];
                    ybuf[n1][k][g + 8] = s[3];
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1);
        const int n = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = n * TOPK + k;
            acc = fmaf(ld_dep(wts + sl), ybuf[n][k][r], acc);
        }
        if (y_shared != nullptr) acc += pre_ys;
        if constexpr (PartialBf16) {
            y_partial_out[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
        } else {
            float* xbase = X + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
            xbase[0 * H] = fmaf(pre_i0, acc, pre_x0);
            xbase[1 * H] = fmaf(pre_i1, acc, pre_x1);
            xbase[2 * H] = fmaf(pre_i2, acc, pre_x2);
            xbase[3 * H] = fmaf(pre_i3, acc, pre_x3);
        }
    }
}

// Multi-group moe_down_combine for 9 <= M <= 24 (MaxM = 16 -> 2 groups, MaxM = 24 -> 3 groups).
// Loads and decodes each unique active expert's w2 NVFP4 weights ONCE and applies them across all
// active 8-token groups into ybuf[MaxM][TOPK][TILE + 2], then combines all M tokens in epilogue.
template <int MaxM, int I, bool PartialBf16, bool Fp16Mma>
__global__ void __launch_bounds__((I / 128) * DOWN_PAR * 32)
moe_down_combine_decode_multi_kernel(const __nv_bfloat16* __restrict__ act,
                                     const int* __restrict__ idx, const float* __restrict__ wts,
                                     const std::uint8_t* __restrict__ w,
                                     const std::uint8_t* __restrict__ ws,
                                     const float* __restrict__ wfactor, int M,
                                     const float* __restrict__ y_shared,
                                     const float* __restrict__ inj, float* __restrict__ X,
                                     __nv_bfloat16* __restrict__ y_partial_out) {
    static_assert(MaxM == 16 || MaxM == 24);
    static_assert(I == 512 || I == 256);
    constexpr int GROUPS = MaxM / 8;
    constexpr int K = I, R = H;
    constexpr int CB = K / 2, SB = K / 16;
    static_assert((CB % 16) == 0 && (SB % 4) == 0);
    constexpr int DOWN_GROUPS  = I / 128;
    constexpr int DOWN_WARPS   = DOWN_GROUPS * DOWN_PAR;
    constexpr int kThreads     = DOWN_WARPS * 32;
    constexpr int kPartStages  = 2;
    constexpr int kYbufStride  = TILE + 2;
    constexpr int kMaxEpiItems = (TILE * MaxM + kThreads - 1) / kThreads;

    __shared__ unsigned long long umask[TOPK * MaxM][GROUPS];
    __shared__ float part[kPartStages][DOWN_WARPS][32][4];
    __shared__ float ybuf[MaxM][TOPK][kYbufStride];
    __shared__ int uexp[TOPK * MaxM];
    __shared__ int nuniq;

    const int lane   = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g      = lane >> 2, t = lane & 3;
    const int tile   = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        int lo[GROUPS], hi[GROUPS];
        std::uint64_t remaining[GROUPS];
#pragma unroll
        for (int grp = 0; grp < GROUPS; ++grp) {
            const int base_s = grp * 64;
            lo[grp] = (base_s + lane < nslots) ? pdl_load_settled(idx + base_s + lane) : -1;
            hi[grp] =
                (base_s + lane + 32 < nslots) ? pdl_load_settled(idx + base_s + lane + 32) : -1;
            const int cnt = nslots - base_s;
            if (cnt >= 64) {
                remaining[grp] = ~0ull;
            } else if (cnt > 0) {
                remaining[grp] = (1ull << cnt) - 1ull;
            } else {
                remaining[grp] = 0ull;
            }
        }

        int u = 0;
        for (;;) {
            int pick_grp = -1;
#pragma unroll
            for (int grp = 0; grp < GROUPS; ++grp) {
                if (pick_grp < 0 && remaining[grp] != 0ull) pick_grp = grp;
            }
            if (pick_grp < 0) break;

            std::uint64_t rem_pick = 0ull;
#pragma unroll
            for (int grp = 0; grp < GROUPS; ++grp) {
                if (grp == pick_grp) rem_pick = remaining[grp];
            }
            const int s = __ffsll(static_cast<long long>(rem_pick)) - 1;
            int src_val = -1;
#pragma unroll
            for (int grp = 0; grp < GROUPS; ++grp) {
                if (grp == pick_grp) src_val = (s < 32) ? lo[grp] : hi[grp];
            }
            const int e = __shfl_sync(0xffffffffu, src_val, s & 31);
#pragma unroll
            for (int grp = 0; grp < GROUPS; ++grp) {
                const std::uint64_t m = slot_mask(e, lo[grp], hi[grp]);
                remaining[grp] &= ~m;
                if (lane == 0) umask[u][grp] = m;
            }
            if (lane == 0) uexp[u] = e;
            ++u;
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U = nuniq;
    const int p = warp / DOWN_GROUPS, c = 4 * (warp % DOWN_GROUPS) + t;
    auto xrow = [&](int u, int grp) -> const __nv_bfloat16* {
        const int tok = grp * 8 + g;
        const std::uint32_t kmask =
            tok < M ? (std::uint32_t(umask[u][grp] >> (8 * g)) & 0xffu) : 0u;
        return kmask ? act + (static_cast<std::size_t>(tok) * TOPK + (__ffs(kmask) - 1)) * K
                     : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    auto load_w_u = [&](int u, WeightFrag& wf) {
        const int e           = uexp[u];
        const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
        load_w_only<K>(wf, w + row * CB, ws + row * SB, c, wpol);
    };

    WeightFrag nxt_w;
    if (p < U) load_w_u(p, nxt_w);
    pdl_wait();
    if constexpr (!PartialBf16) {
        pdl_trigger();
    }

    // Preload epilogue inputs (up to kMaxEpiItems per thread; kMaxEpiItems == 2 for I=256, M>16).
    float pre_ys[kMaxEpiItems];
    [[maybe_unused]] float pre_i0[kMaxEpiItems], pre_i1[kMaxEpiItems], pre_i2[kMaxEpiItems],
        pre_i3[kMaxEpiItems];
    [[maybe_unused]] float pre_x0[kMaxEpiItems], pre_x1[kMaxEpiItems], pre_x2[kMaxEpiItems],
        pre_x3[kMaxEpiItems];
#pragma unroll
    for (int ei = 0; ei < kMaxEpiItems; ++ei) {
        pre_ys[ei] = 0.f;
        if constexpr (!PartialBf16) {
            pre_i0[ei] = 0.f;
            pre_i1[ei] = 0.f;
            pre_i2[ei] = 0.f;
            pre_i3[ei] = 0.f;
            pre_x0[ei] = 0.f;
            pre_x1[ei] = 0.f;
            pre_x2[ei] = 0.f;
            pre_x3[ei] = 0.f;
        }
        const int item = static_cast<int>(threadIdx.x) + ei * kThreads;
        if (item < TILE * M) {
            const int r  = item & (TILE - 1);
            const int n  = item / TILE;
            const int ch = tile * TILE + r;
            if (y_shared != nullptr) {
                pre_ys[ei] = ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
            }
            if constexpr (!PartialBf16) {
                const float* injp = inj + static_cast<std::size_t>(n) * 4;
                pre_i0[ei]        = ld_dep(injp + 0);
                pre_i1[ei]        = ld_dep(injp + 1);
                pre_i2[ei]        = ld_dep(injp + 2);
                pre_i3[ei]        = ld_dep(injp + 3);
                const float* xbase =
                    pdl_coherent(X) + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
                pre_x0[ei] = xbase[0 * H];
                pre_x1[ei] = xbase[1 * H];
                pre_x2[ei] = xbase[2 * H];
                pre_x3[ei] = xbase[3 * H];
            }
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const WeightFrag cur_w = nxt_w;
        const int u            = base + p;
        if (u + DOWN_PAR < U) load_w_u(u + DOWN_PAR, nxt_w);

        std::uint32_t a[16], b[16];
        if (u < U) {
            decode_nvfp4<Fp16Mma>(cur_w.r0, a);
            decode_nvfp4<Fp16Mma>(cur_w.r1, b);
        }

#pragma unroll
        for (int grp = 0; grp < GROUPS; ++grp) {
            bool any_active = false;
#pragma unroll
            for (int pp = 0; pp < DOWN_PAR; ++pp) {
                if (base + pp < U && umask[base + pp][grp] != 0ull) any_active = true;
            }
            if (!any_active) continue;

            const int st = stage;
            if (u < U && umask[u][grp] != 0ull) {
                std::uint32_t xv[16];
                load_x_vec<Fp16Mma>(xv, xrow(u, grp), c);
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                mma_decoded<Fp16Mma>(a, b, xv, d);
#pragma unroll
                for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
            }
            __syncthreads();
            if (threadIdx.x < DOWN_PAR * 32) {
                const int pp = threadIdx.x >> 5;
                const int uu = base + pp;
                if (uu < U && umask[uu][grp] != 0ull) {
                    const float wf         = wfactor[uexp[uu]];
                    const std::uint64_t um = umask[uu][grp];
                    float s[4]             = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                        for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
#pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] *= wf;
                    const int n0_local = 2 * t;
                    const int n1_local = 2 * t + 1;
                    const int n0       = grp * 8 + n0_local;
                    const int n1       = grp * 8 + n1_local;
                    if (n0 < M) {
                        std::uint32_t km0 = std::uint32_t(um >> (8 * n0_local)) & 0xffu;
                        while (km0) {
                            const int k = __ffs(km0) - 1;
                            km0 &= km0 - 1;
                            ybuf[n0][k][g]     = s[0];
                            ybuf[n0][k][g + 8] = s[2];
                        }
                    }
                    if (n1 < M) {
                        std::uint32_t km1 = std::uint32_t(um >> (8 * n1_local)) & 0xffu;
                        while (km1) {
                            const int k = __ffs(km1) - 1;
                            km1 &= km1 - 1;
                            ybuf[n1][k][g]     = s[1];
                            ybuf[n1][k][g + 8] = s[3];
                        }
                    }
                }
            }
            stage ^= 1;
        }
    }
    __syncthreads();

#pragma unroll
    for (int ei = 0; ei < kMaxEpiItems; ++ei) {
        const int item = static_cast<int>(threadIdx.x) + ei * kThreads;
        if (item < TILE * M) {
            const int r  = item & (TILE - 1);
            const int n  = item / TILE;
            const int ch = tile * TILE + r;
            float acc    = 0.f;
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const int sl = n * TOPK + k;
                acc          = fmaf(ld_dep(wts + sl), ybuf[n][k][r], acc);
            }
            if (y_shared != nullptr) acc += pre_ys[ei];
            if constexpr (PartialBf16) {
                y_partial_out[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
            } else {
                float* xbase = X + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
                xbase[0 * H] = fmaf(pre_i0[ei], acc, pre_x0[ei]);
                xbase[1 * H] = fmaf(pre_i1[ei], acc, pre_x1[ei]);
                xbase[2 * H] = fmaf(pre_i2[ei], acc, pre_x2[ei]);
                xbase[3 * H] = fmaf(pre_i3[ei], acc, pre_x3[ei]);
            }
        }
    }
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

template <typename... Params, typename... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, int threads, bool pdl, cudaStream_t stream,
                Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

}  // namespace

std::size_t moe_decode_workspace_bytes(std::int32_t max_m) {
    require(max_m >= 1 && max_m <= kMaxDecodeM,
            "moe_decode_workspace_bytes: max_m must be in 1..24");
    const std::size_t m = static_cast<std::size_t>(max_m);
    std::size_t off     = 0;
    off                 = align_up<256>(off + sizeof(std::int32_t) * m * TOPK);
    off                 = align_up<256>(off + sizeof(float) * m * TOPK);
    off                 = align_up<256>(off + sizeof(__nv_bfloat16) * m * TOPK * kMaxInter);
    return off;
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base, std::int32_t max_m) {
    require(max_m >= 1 && max_m <= kMaxDecodeM,
            "make_moe_decode_workspace: max_m must be in 1..24");
    const std::size_t m = static_cast<std::size_t>(max_m);
    auto* p             = static_cast<std::uint8_t*>(base);
    MoeDecodeWorkspace ws{};
    std::size_t off = 0;
    ws.idx          = reinterpret_cast<std::int32_t*>(p + off);
    off             = align_up<256>(off + sizeof(std::int32_t) * m * TOPK);
    ws.wts          = reinterpret_cast<float*>(p + off);
    off             = align_up<256>(off + sizeof(float) * m * TOPK);
    ws.act          = reinterpret_cast<__nv_bfloat16*>(p + off);
    return ws;
}

void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream) {
    require(M >= 1 && M <= kMaxDecodeM, "moe_route_decode: M must be in 1..24");
    require(router_logits && idx && wts, "moe_route_decode: null pointer");
    require(router_ld >= E, "moe_route_decode: router_ld < 256");
    launch_pdl(moe_route_decode_kernel, dim3(static_cast<unsigned>(M)), 32, /*pdl=*/true, stream,
               router_logits, router_ld, M, idx, wts);
}

template <int I, bool Fp16Mma>
void dispatch_up_decode_impl(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                             const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl,
                             cudaStream_t stream) {
    const dim3 grid(2 * I / TILE, M * TOPK);
    if (M <= MAXM) {
        launch_pdl(moe_up_decode_kernel<I, Fp16Mma>, grid, UP_WARPS * 32, pdl, stream, x, idx,
                   experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor,
                   int(M), act);
    } else if (M <= 16) {
        launch_pdl(moe_up_decode_multi_kernel<16, I, Fp16Mma>, grid, UP_WARPS * 32, pdl, stream, x,
                   idx, experts.w13, experts.w13_scale, experts.w13_gate_factor,
                   experts.w13_up_factor, int(M), act);
    } else {
        launch_pdl(moe_up_decode_multi_kernel<24, I, Fp16Mma>, grid, UP_WARPS * 32, pdl, stream, x,
                   idx, experts.w13, experts.w13_scale, experts.w13_gate_factor,
                   experts.w13_up_factor, int(M), act);
    }
}

template <int I>
void dispatch_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                        const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl,
                        cudaStream_t stream) {
    if (moe_decode_use_fp16_mma()) {
        dispatch_up_decode_impl<I, true>(x, M, idx, experts, act, pdl, stream);
    } else {
        dispatch_up_decode_impl<I, false>(x, M, idx, experts, act, pdl, stream);
    }
}

void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= kMaxDecodeM, "moe_up_decode: M must be in 1..24");
    require(x && idx && experts.w13 && experts.w13_scale && experts.w13_gate_factor &&
                experts.w13_up_factor && act,
            "moe_up_decode: null pointer");
    require(experts.inter_dim == 512 || experts.inter_dim == 256,
            "moe_up_decode: inter_dim must be 512 or 256");
    if (experts.inter_dim == 512) {
        dispatch_up_decode<512>(x, M, idx, experts, act, pdl, stream);
    } else {
        dispatch_up_decode<256>(x, M, idx, experts, act, pdl, stream);
    }
}

template <int I, bool PartialBf16, bool Fp16Mma>
void dispatch_down_combine_impl(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                const float* wts, const Nvfp4Experts& experts,
                                const float* y_shared, const float* inj, float* X,
                                __nv_bfloat16* y_partial_out, bool pdl, cudaStream_t stream) {
    constexpr int kThreads = (I / 128) * DOWN_PAR * 32;
    if (M <= 4) {
        launch_pdl(moe_down_combine_decode_kernel<4, I, PartialBf16, Fp16Mma>, dim3(H / TILE),
                   kThreads, pdl, stream, act, idx, wts, experts.w2, experts.w2_scale,
                   experts.w2_factor, int(M), y_shared, inj, X, y_partial_out);
    } else if (M <= MAXM) {
        launch_pdl(moe_down_combine_decode_kernel<MAXM, I, PartialBf16, Fp16Mma>, dim3(H / TILE),
                   kThreads, pdl, stream, act, idx, wts, experts.w2, experts.w2_scale,
                   experts.w2_factor, int(M), y_shared, inj, X, y_partial_out);
    } else if (M <= 16) {
        launch_pdl(moe_down_combine_decode_multi_kernel<16, I, PartialBf16, Fp16Mma>,
                   dim3(H / TILE), kThreads, pdl, stream, act, idx, wts, experts.w2,
                   experts.w2_scale, experts.w2_factor, int(M), y_shared, inj, X, y_partial_out);
    } else {
        launch_pdl(moe_down_combine_decode_multi_kernel<24, I, PartialBf16, Fp16Mma>,
                   dim3(H / TILE), kThreads, pdl, stream, act, idx, wts, experts.w2,
                   experts.w2_scale, experts.w2_factor, int(M), y_shared, inj, X, y_partial_out);
    }
}

template <int I, bool PartialBf16>
void dispatch_down_combine(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                           const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                           const float* inj, float* X, __nv_bfloat16* y_partial_out, bool pdl,
                           cudaStream_t stream) {
    if (moe_decode_use_fp16_mma()) {
        dispatch_down_combine_impl<I, PartialBf16, true>(act, M, idx, wts, experts, y_shared, inj,
                                                         X, y_partial_out, pdl, stream);
    } else {
        dispatch_down_combine_impl<I, PartialBf16, false>(act, M, idx, wts, experts, y_shared, inj,
                                                          X, y_partial_out, pdl, stream);
    }
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= kMaxDecodeM, "moe_down_combine_decode: M must be in 1..24");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor && inj && X,
            "moe_down_combine_decode: null pointer");
    require(experts.inter_dim == 512 || experts.inter_dim == 256,
            "moe_down_combine_decode: inter_dim must be 512 or 256");
    if (experts.inter_dim == 512) {
        dispatch_down_combine<512, false>(act, M, idx, wts, experts, y_shared, inj, X, nullptr, pdl,
                                          stream);
    } else {
        dispatch_down_combine<256, false>(act, M, idx, wts, experts, y_shared, inj, X, nullptr, pdl,
                                          stream);
    }
}

void moe_down_combine_decode_partial(const __nv_bfloat16* act, std::int32_t M,
                                     const std::int32_t* idx, const float* wts,
                                     const Nvfp4Experts& experts, const float* y_shared,
                                     __nv_bfloat16* y_partial_out, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= kMaxDecodeM, "moe_down_combine_decode_partial: M must be in 1..24");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor &&
                y_partial_out,
            "moe_down_combine_decode_partial: null pointer");
    require(experts.inter_dim == 512 || experts.inter_dim == 256,
            "moe_down_combine_decode_partial: inter_dim must be 512 or 256");
    // Always disable PDL when writing y_partial_out before an AllReduce/RDMA sync.
    (void)pdl;
    if (experts.inter_dim == 512) {
        dispatch_down_combine<512, true>(act, M, idx, wts, experts, y_shared, nullptr, nullptr,
                                         y_partial_out, /*pdl=*/false, stream);
    } else {
        dispatch_down_combine<256, true>(act, M, idx, wts, experts, y_shared, nullptr, nullptr,
                                         y_partial_out, /*pdl=*/false, stream);
    }
}

}  // namespace qwengine::kernels
